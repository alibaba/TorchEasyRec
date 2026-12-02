# Copyright (c) 2026, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#    http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import importlib.util
import os
import shutil
import unittest
from types import SimpleNamespace
from typing import Optional, Sequence
from unittest import mock

import torch
from parameterized import parameterized
from torch import nn

from tzrec.datasets.utils import Batch
from tzrec.models.genrec_causal_lm_model import (
    GenRecCausalLMModel,
    generate_codes,
)
from tzrec.prompt.assembler import (
    CU_SEQLENS,
    INPUT_IDS,
    MAX_SEQLEN,
    RESPONSE_LENGTHS,
    PromptAssembler,
)
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig
from tzrec.protos.module_pb2 import MCoreConfig
from tzrec.utils.test_util import (
    GENREC_ANSWER_CODES,
    GENREC_HIST_CODES,
    GENREC_LONG_HIST_CODES,
    create_genrec_test_model,
    create_genrec_test_prompt,
    flash_attn_unavailable,
    init_single_rank_nccl_pg,
    make_test_dir,
    mark_ci_scope,
    mcore_unavailable,
    nv_gpu_unavailable,
    parameterized_name_func,
)


class _CapturingLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.kwargs = {}

    def forward(self, **kwargs):
        self.kwargs = kwargs
        embeds = kwargs["inputs_embeds"]
        count = kwargs["logits_to_keep"].numel()
        return SimpleNamespace(
            logits=torch.zeros(1, count, 5, dtype=embeds.dtype, device=embeds.device)
        )


class _DifferentiableLM(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, **kwargs):
        hidden = kwargs["inputs_embeds"].index_select(1, kwargs["logits_to_keep"])
        return SimpleNamespace(logits=self.lm_head(hidden))


def _stub_model(lm: Optional[nn.Module] = None) -> GenRecCausalLMModel:
    """A model with just the attributes the causal forward reads, over a stub LM.

    Defaults to the varlen kernel: these cases are about the packed layout,
    which is the branch only that kernel takes.
    """
    model = GenRecCausalLMModel.__new__(GenRecCausalLMModel)
    nn.Module.__init__(model)
    model.lm = _CapturingLM() if lm is None else lm
    model._mcore = None
    model._attn_kernel = "flash_attention_2"
    return model


def _varlen_batch(
    cu_seqlens: Sequence[int] = (0, 5, 12),
    max_seqlen: int = 7,
    response_lengths: Sequence[int] = (3, 2),
    first_input_id: int = 100,
) -> Batch:
    """The four varlen keys ``_forward`` reads, over ``cu_seqlens[-1]`` tokens.

    ``PromptAssembler`` emits ``cu_seqlens`` as int32; int64 here is what
    makes ``_varlen_logits``' cast to int32 do visible work.
    """
    return Batch(
        additional_infos={
            CU_SEQLENS: torch.tensor(cu_seqlens),
            INPUT_IDS: torch.arange(first_input_id, first_input_id + cu_seqlens[-1]),
            MAX_SEQLEN: torch.tensor(max_seqlen),
            RESPONSE_LENGTHS: torch.tensor(response_lengths),
        }
    )


class PackedForwardTest(unittest.TestCase):
    def test_passes_varlen_metadata_and_scores_only_supervised_pairs(self) -> None:
        model = _stub_model()
        embeds = torch.arange(72, dtype=torch.float32).reshape(12, 6)
        batch = _varlen_batch()

        predictions = model._causal_response_forward(embeds, batch)

        kwargs = model.lm.kwargs
        self.assertEqual(kwargs["inputs_embeds"].shape, (1, 12, 6))
        self.assertIsNone(kwargs["attention_mask"])
        self.assertEqual(
            kwargs["position_ids"].tolist(),
            [[0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6]],
        )
        # one score per label, and never the unused position after the last one
        self.assertEqual(kwargs["logits_to_keep"].tolist(), [1, 2, 3, 9, 10])
        self.assertEqual(kwargs["cu_seq_lens_q"].dtype, torch.int32)
        torch.testing.assert_close(kwargs["cu_seq_lens_q"], kwargs["cu_seq_lens_k"])
        self.assertEqual(kwargs["max_length_q"], 7)
        self.assertEqual(kwargs["max_length_k"], 7)
        self.assertIs(kwargs["use_cache"], False)
        self.assertEqual(predictions["logits"].shape, (5, 5))
        self.assertEqual(predictions["labels"].tolist(), [102, 103, 104, 110, 111])

    def test_a_row_the_assembler_zeroed_supervises_nothing(self) -> None:
        """A prompt-less row reaches here with ``response_lengths`` at zero.

        Every label is derived from its own row's response span, so a zeroed
        row contributes no label and cannot borrow the row before it.
        """
        model = _stub_model()
        batch = _varlen_batch(
            cu_seqlens=(0, 3, 12),
            max_seqlen=9,
            response_lengths=(0, 3),
        )

        predictions = model._causal_response_forward(torch.zeros(12, 6), batch)

        self.assertEqual(model.lm.kwargs["logits_to_keep"].tolist(), [8, 9, 10])
        self.assertEqual(predictions["labels"].tolist(), [109, 110, 111])

    def test_loss_and_gradients_cover_only_valid_response_pairs(self) -> None:
        model = _stub_model(_DifferentiableLM(hidden_size=6, vocab_size=32))
        embeds = torch.randn(
            12, 6, generator=torch.Generator().manual_seed(1), requires_grad=True
        )
        batch = _varlen_batch(first_input_id=4)

        predictions = model._causal_response_forward(embeds, batch)
        loss = model.loss(predictions, batch)["ce_loss"]
        expected = nn.functional.cross_entropy(
            predictions["logits"], torch.tensor([6, 7, 8, 14, 15])
        )
        torch.testing.assert_close(loss, expected)

        loss.backward()
        self.assertIsNotNone(embeds.grad)
        grad_norms = embeds.grad.abs().sum(dim=1)
        supervised = torch.tensor([1, 2, 3, 9, 10])
        self.assertTrue(bool(torch.all(grad_norms[supervised] > 0)))
        unsupervised = torch.ones(12, dtype=torch.bool)
        unsupervised[supervised] = False
        torch.testing.assert_close(
            grad_norms[unsupervised], torch.zeros(7), atol=0, rtol=0
        )


class GenerateCodesTest(unittest.TestCase):
    def test_undoes_both_shifts(self) -> None:
        # base_vocab_size 100, codebook [4, 4, 4]
        bands = [(100, 103), (104, 107), (108, 111)]
        local_codes = torch.tensor([[0, 1, 3], [3, 0, 2], [1, 3, 0], [2, 2, 1]])
        tokens = local_codes + torch.tensor([lo for lo, _ in bands])
        lm = nn.Identity()
        lm.config = SimpleNamespace(_attn_implementation="sdpa")
        with mock.patch(
            "tzrec.models.genrec_causal_lm_model.dynamic_beam_search",
            return_value=tokens,
        ) as beam_search:
            codes = generate_codes(
                lm,
                torch.zeros(5, 4),
                torch.tensor([0, 2, 5]),
                3,
                [2, 3, 4],
                bands,
            )
        self.assertEqual(
            codes.tolist(),
            local_codes.reshape(2, 2, -1).tolist(),
        )
        searched_lm, padded, mask, widths, searched_bands = beam_search.call_args.args
        self.assertIs(searched_lm, lm)
        self.assertEqual(padded.shape, (2, 3, 4))
        self.assertEqual(mask.tolist(), [[0, 1, 1], [1, 1, 1]])
        self.assertEqual(widths, [2, 3, 4])
        self.assertEqual(searched_bands, bands)


class GenRecCausalLMModelTest(unittest.TestCase):
    """The decode schedule and the training forward, both subclass-owned."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.compiled_prompt, _ = create_genrec_test_prompt(self.test_dir)

    def _beam_model(
        self,
        beam_widths=(2, 2, 2),
    ) -> GenRecCausalLMModel:
        model = GenRecCausalLMModel.__new__(GenRecCausalLMModel)
        nn.Module.__init__(model)
        model._prompt = self.compiled_prompt
        common = GenRecModelConfig()
        common.beam_widths.extend(beam_widths)
        model._read_beam_config(common)
        return model

    @parameterized.expand(
        [
            [[2, 3, 4], [2, 3, 4]],
            [[2, 3, 100], [2, 3, 12]],
            [[6, 12, 100], [4, 12, 48]],
            [[2, 2, 100], [2, 2, 8]],
        ],
        name_func=parameterized_name_func,
    )
    def test_beam_widths_are_capped_once_at_init(self, beam_widths, expected) -> None:
        model = self._beam_model(beam_widths=beam_widths)
        self.assertEqual(model._capped_widths, expected)
        space = self.compiled_prompt.sid_space
        self.assertEqual(model._bands, list(zip(space.band_lo, space.band_hi)))

    def test_requires_a_beam_schedule(self) -> None:
        with self.assertRaisesRegex(ValueError, "beam_widths is required"):
            self._beam_model(beam_widths=())

    def test_rejects_a_schedule_that_does_not_match_the_codebook(self) -> None:
        with self.assertRaisesRegex(ValueError, "entries but the codebook has"):
            self._beam_model(beam_widths=(2, 2))

    @parameterized.expand([[(2, 0, 2)], [(2, 2, 0)]], name_func=parameterized_name_func)
    def test_rejects_a_non_positive_beam_width(self, beam_widths) -> None:
        with self.assertRaisesRegex(ValueError, "must be >= 1"):
            self._beam_model(beam_widths=beam_widths)


# a second answer, and a rewrite of GENREC_HIST_CODES that keeps its width
_OTHERGENREC_ANSWER_CODES = [2, 7, 8]
_REWRITTENGENREC_HIST_CODES = [3, 7, 11]


def _packed_batch(compiled_prompt, hist_rows, answer_rows) -> Batch:
    """Several rows in one batch, packed the way the collator packs them."""
    batch = Batch()
    batch.additional_infos.update(
        PromptAssembler(compiled_prompt.prompt_plan, compiled_prompt.sid_space)(
            {
                "hist.values": torch.tensor(
                    [code for row in hist_rows for code in row]
                ),
                "hist.lengths": torch.tensor([len(row) for row in hist_rows]),
                "answer.values": torch.tensor(
                    [code for row in answer_rows for code in row]
                ),
                "answer.lengths": torch.tensor([len(row) for row in answer_rows]),
            }
        )
    )
    return batch


# the two rows every layout case runs: different histories, different answers
_TWO_ROWS = (
    [GENREC_HIST_CODES, GENREC_LONG_HIST_CODES],
    [GENREC_ANSWER_CODES, _OTHERGENREC_ANSWER_CODES],
)


class LayoutInvarianceTest(unittest.TestCase):
    """Neither batching nor the kernel may change what a row scores.

    Three invariants, one fixture. Row isolation: a row must not attend into the
    row before it, which the kernels avoid by different means -- the varlen
    kernel is handed ``cu_seq_lens``, every other kernel left-padded rows.
    Rewriting row 0 to different codes of the same width leaves row 1 at the
    same offsets, so its logits have to stay bit identical either way. Layout
    equivalence: the two arms must then agree with each other, which comparing
    each against its own solo runs never establishes. Target isolation: a row
    carrying several SIDs must score each target as its own row would.
    """

    def setUp(self) -> None:
        self.test_dir = make_test_dir()

    def _eval_model(
        self,
        model_type: str,
        attn_kernel: str,
        device: torch.device,
        lm_parameter_dtype: "GenRecModelConfig.ParamDtype",
    ):
        """The same backbone from the same seed, under one kernel."""
        model, compiled_prompt = create_genrec_test_model(
            self.test_dir,
            model_type=model_type,
            attn_kernel=attn_kernel,
            lm_parameter_dtype=lm_parameter_dtype,
            init_seed=0,
        )
        return model.to(device).eval(), compiled_prompt

    def test_layout_of_two_targets_one_target_and_none(self) -> None:
        model, _ = self._eval_model(
            "qwen2", "sdpa", torch.device("cpu"), GenRecModelConfig.FP32
        )
        # rows: 2-token prompt + 2 SIDs, 4-token prompt + 1 SID, 3-token prompt
        layout = model._build_multi_target_sid_layout(
            torch.tensor([0, 8, 15, 18], dtype=torch.int32),
            torch.tensor([6, 3, 0]),
            num_tokens=18,
        )
        self.assertEqual(
            layout.position_ids.tolist(),
            [0, 1, 2, 3, 4, 2, 3, 4] + [0, 1, 2, 3, 4, 5, 6] + [0, 1, 2],
        )
        self.assertEqual(
            layout.token_targets.tolist(),
            [-1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, -1, 2, 2, 2, -1, -1, -1],
        )
        self.assertEqual(layout.max_seqlen, 8)
        self.assertEqual(
            layout.label_indices.tolist(), [[2, 3, 4], [5, 6, 7], [12, 13, 14]]
        )
        # a target's first level is scored from the last prompt token
        self.assertEqual(
            layout.score_indices.tolist(), [[1, 2, 3], [1, 5, 6], [11, 12, 13]]
        )
        self.assertEqual(layout.target_weights.tolist(), [0.5, 0.5, 1.0])
        # a row's first target shares its prefix segment; later ones copy keys
        self.assertEqual(layout.cu_seqlens_q.tolist(), [0, 5, 8, 15, 18])
        self.assertEqual(layout.cu_seqlens_k.tolist(), [0, 5, 10, 17, 20])
        self.assertEqual(
            layout.kv_indices.tolist(),
            [0, 1, 2, 3, 4, 0, 1, 5, 6, 7] + list(range(8, 15)) + [15, 16, 17],
        )
        # the FA2 segments, causal from the last key, must give exactly this:
        # same row, causal, and the key is prompt or in the query's target
        rows = torch.repeat_interleave(torch.arange(3), torch.tensor([8, 7, 3]))
        query, key = torch.arange(18)[:, None], torch.arange(18)[None, :]
        targets = layout.token_targets
        expected = (
            (rows[query] == rows[key])
            & (key <= query)
            & ((targets[key] < 0) | (targets[key] == targets[query]))
        )
        from_segments = torch.zeros(18, 18, dtype=torch.bool)
        cu_q = layout.cu_seqlens_q.tolist()
        cu_k = layout.cu_seqlens_k.tolist()
        for segment in range(len(cu_q) - 1):
            keys = layout.kv_indices[cu_k[segment] : cu_k[segment + 1]]
            queries = cu_q[segment + 1] - cu_q[segment]
            for row in range(queries):
                visible = keys[: keys.numel() - queries + row + 1]
                from_segments[cu_q[segment] + row, visible] = True
        torch.testing.assert_close(from_segments, expected)

    def test_all_incomplete_responses_are_rejected(self) -> None:
        model, compiled = self._eval_model(
            "qwen2", "sdpa", torch.device("cpu"), GenRecModelConfig.FP32
        )
        batch = _packed_batch(compiled, [GENREC_HIST_CODES], [GENREC_ANSWER_CODES[:2]])
        with self.assertRaisesRegex(ValueError, "No valid SID targets remain"):
            model.predict(batch)

    def _assert_rows_match_solo_runs(
        self,
        model_type: str,
        attn_kernel: str,
        device: torch.device,
        lm_parameter_dtype: "GenRecModelConfig.ParamDtype",
    ) -> None:
        """Run the isolation invariant under one kernel."""
        model, compiled_prompt = self._eval_model(
            model_type, attn_kernel, device, lm_parameter_dtype
        )
        hist_rows, answer_rows = _TWO_ROWS
        hist_rows = hist_rows + [hist_rows[0]]
        answer_rows = answer_rows + [GENREC_ANSWER_CODES[:2]]
        packed_batch = _packed_batch(compiled_prompt, hist_rows, answer_rows).to(device)

        packed = model.predict(packed_batch)
        # a single target per row keeps the scalar weight, and the incomplete
        # third row contributes no supervised pair at all
        self.assertEqual(packed["loss_weights"].ndim, 0)
        self.assertEqual(packed["logits"].shape[0], 6)
        with torch.no_grad():
            solos = [
                model.predict(
                    _packed_batch(compiled_prompt, [hist], [answer]).to(device)
                )
                for hist, answer in zip(hist_rows[:2], answer_rows[:2])
            ]
            changed = model.predict(
                _packed_batch(
                    compiled_prompt,
                    [_REWRITTENGENREC_HIST_CODES] + hist_rows[1:],
                    answer_rows,
                ).to(device)
            )

        torch.testing.assert_close(
            packed["logits"],
            torch.cat([result["logits"] for result in solos]),
            atol=1e-2,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            packed["labels"], torch.cat([result["labels"] for result in solos])
        )
        torch.testing.assert_close(
            packed["logits"][3:], changed["logits"][3:], atol=0, rtol=0
        )

        loss = model.loss(packed, packed_batch)["ce_loss"]
        self.assertTrue(bool(torch.isfinite(loss)))
        torch.testing.assert_close(
            loss,
            nn.functional.cross_entropy(packed["logits"].float(), packed["labels"]),
        )
        loss.backward()
        grad = model.lm.get_input_embeddings().weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(bool(torch.isfinite(grad).all()))
        self.assertGreater(float(grad.abs().sum()), 0)

    @parameterized.expand([["qwen2"], ["qwen3"]], name_func=parameterized_name_func)
    def test_sdpa_rows_match_solo_runs(self, model_type: str) -> None:
        self._assert_rows_match_solo_runs(
            model_type,
            "sdpa",
            torch.device("cpu"),
            GenRecModelConfig.FP32,
        )

    # mark_ci_scope must sit below expand: expand returns None, so tagging
    # above it raises at import
    @parameterized.expand([["qwen2"], ["qwen3"]], name_func=parameterized_name_func)
    @unittest.skipIf(*nv_gpu_unavailable)
    @unittest.skipIf(*flash_attn_unavailable)
    @mark_ci_scope("gpu")
    def test_flash_rows_match_solo_runs(self, model_type: str) -> None:
        self._assert_rows_match_solo_runs(
            model_type,
            "flash_attention_2",
            torch.device("cuda"),
            # the flash kernel takes fp16/bf16 only, and this carries no autocast
            GenRecModelConfig.BF16,
        )

    @parameterized.expand([["qwen2"], ["qwen3"]], name_func=parameterized_name_func)
    @unittest.skipIf(*nv_gpu_unavailable)
    @unittest.skipIf(*flash_attn_unavailable)
    @mark_ci_scope("gpu")
    def test_the_packed_and_padded_arms_agree(self, model_type: str) -> None:
        """The kernel is a speed choice, so it must not change the result.

        The two cases above each compare a kernel against solo runs of itself,
        which pins neither arm to the other. Both run BF16 here because the
        flash kernel takes no fp32.
        """
        device = torch.device("cuda")
        outputs = []
        for attn_kernel in (
            "sdpa",
            "flash_attention_2",
        ):
            model, compiled_prompt = self._eval_model(
                model_type, attn_kernel, device, GenRecModelConfig.BF16
            )
            batch = _packed_batch(compiled_prompt, *_TWO_ROWS).to(device)
            with torch.no_grad():
                outputs.append(model.predict(batch))

        padded, packed = outputs
        # both arms score the same supervised pairs; only the logits path differs
        torch.testing.assert_close(packed["labels"], padded["labels"])
        torch.testing.assert_close(
            packed["logits"], padded["logits"], atol=1e-2, rtol=1e-2
        )

    def _assert_targets_match_independent_rows(
        self,
        model_type: str,
        attn_kernel: str,
        device: torch.device,
        lm_parameter_dtype: "GenRecModelConfig.ParamDtype",
    ) -> None:
        """Run the multi-target invariant under one kernel.

        Row 0 carries two SIDs and row 1 one. Each target must score as its own
        row would, with a row's loss split evenly over its targets, and must not
        see its sibling.
        """
        tolerance = (
            {"atol": 3e-5, "rtol": 3e-4}
            if lm_parameter_dtype == GenRecModelConfig.FP32
            else {"atol": 8e-3, "rtol": 3e-2}
        )
        model, compiled_prompt = self._eval_model(
            model_type, attn_kernel, device, lm_parameter_dtype
        )
        hist_rows, _ = _TWO_ROWS
        expanded = _packed_batch(
            compiled_prompt,
            [hist_rows[0], hist_rows[0], hist_rows[1]],
            [GENREC_ANSWER_CODES, _OTHERGENREC_ANSWER_CODES, GENREC_ANSWER_CODES],
        ).to(device)
        reference = model.predict(expanded)
        reference_losses = (
            nn.functional.cross_entropy(
                reference["logits"].float(),
                reference["labels"],
                reduction="none",
            )
            .view(3, -1)
            .mean(-1)
        )
        reference_loss = (
            (reference_losses[0] + reference_losses[1]) / 2 + reference_losses[2]
        ) / 2
        reference_loss.backward()
        gradients = {
            name: parameter.grad.clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        model.zero_grad(set_to_none=True)

        def grouped(first_row_answer):
            return _packed_batch(
                compiled_prompt,
                [hist_rows[0]] + hist_rows,
                [GENREC_ANSWER_CODES + [2], first_row_answer, GENREC_ANSWER_CODES],
            ).to(device)

        batch = grouped(GENREC_ANSWER_CODES + _OTHERGENREC_ANSWER_CODES)
        predictions = model.predict(batch)
        self.assertEqual(model.lm.config._attn_implementation, attn_kernel)
        # two targets in the first row weigh half, the single target weighs one
        self.assertEqual(predictions["loss_weights"].tolist(), [0.5] * 6 + [1.0] * 3)
        loss = model.loss(predictions, batch)["ce_loss"]
        torch.testing.assert_close(
            predictions["logits"], reference["logits"], **tolerance
        )
        torch.testing.assert_close(predictions["labels"], reference["labels"])
        torch.testing.assert_close(loss, reference_loss, **tolerance)
        loss.backward()
        for name, parameter in model.named_parameters():
            if name in gradients:
                torch.testing.assert_close(
                    parameter.grad, gradients[name], msg=name, **tolerance
                )

        baseline = predictions["logits"].detach()
        rewritten = model.predict(
            grouped(_REWRITTENGENREC_HIST_CODES + _OTHERGENREC_ANSWER_CODES)
        )
        torch.testing.assert_close(
            rewritten["logits"][3:], baseline[3:], atol=0, rtol=0
        )

    @parameterized.expand([["qwen2"], ["qwen3"]], name_func=parameterized_name_func)
    def test_sdpa_targets_match_independent_rows(self, model_type: str) -> None:
        self._assert_targets_match_independent_rows(
            model_type, "sdpa", torch.device("cpu"), GenRecModelConfig.FP32
        )

    @parameterized.expand([["qwen2"], ["qwen3"]], name_func=parameterized_name_func)
    @unittest.skipIf(*nv_gpu_unavailable)
    @unittest.skipIf(*flash_attn_unavailable)
    @mark_ci_scope("gpu")
    def test_flash_targets_match_independent_rows(self, model_type: str) -> None:
        # the varlen kernel keeps every batch packed, so nothing may pad
        with mock.patch(
            "tzrec.modules.shared_prefix_attention.left_pad",
            side_effect=AssertionError("padded backbone"),
        ):
            self._assert_targets_match_independent_rows(
                model_type,
                "flash_attention_2",
                torch.device("cuda"),
                GenRecModelConfig.BF16,
            )


_MCORE_PARITY_CASES = [
    ("qwen2", False, "SID_CODES", False, "flash_attention_2", False, None),
    ("qwen2", True, "SID_CODES", True, "flash_attention_2", True, None),
    ("qwen2", False, "TOKEN_IDS", True, "flash_attention_2", False, None),
    ("qwen3", True, "SID_CODES", True, "flash_attention_2", True, None),
    ("qwen2", True, "SID_CODES", False, "flash_attention_3", False, None),
    ("qwen3", False, "TOKEN_IDS", True, "flash_attention_3", True, None),
    ("qwen2", True, "SID_CODES", True, "flash_attention_2", False, "dynamic"),
    ("qwen2", True, "SID_CODES", True, "flash_attention_2", False, "yarn"),
]


@unittest.skipIf(*nv_gpu_unavailable)
@unittest.skipIf(*flash_attn_unavailable)
@unittest.skipIf(*mcore_unavailable)
@mark_ci_scope("gpu")
class MCoreCausalLMTest(unittest.TestCase):
    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        init_single_rank_nccl_pg(self, self.test_dir)
        self.addCleanup(shutil.rmtree, self.test_dir, True)

    def _mcore_model(self, attn_kernel="flash_attention_2", **kwargs):
        if (
            attn_kernel == "flash_attention_3"
            and importlib.util.find_spec("flash_attn_3") is None
        ):
            self.skipTest("FlashAttention-3 is required")
        return create_genrec_test_model(
            self.test_dir,
            lm_backend=GenRecModelConfig.MEGATRON_CORE,
            attn_kernel=attn_kernel,
            **kwargs,
        )

    @staticmethod
    def _export_mcore_grads(mcore):
        saved = {n: p.data.clone() for n, p in mcore.lm.named_parameters()}
        with torch.no_grad():
            for p in mcore.lm.parameters():
                if p.grad is not None:
                    p.data.copy_(p.grad)
            grads = mcore._mcore.export_hf_weights()
            for n, p in mcore.lm.named_parameters():
                p.data.copy_(saved[n])
        return grads

    @parameterized.expand(_MCORE_PARITY_CASES, name_func=parameterized_name_func)
    def test_logits_loss_and_gradients_match_hf_fa2(
        self,
        model_type,
        multi_target,
        response_type,
        apply_rope_fusion,
        attn_kernel,
        bias_dropout_fusion,
        rope_type,
    ) -> None:
        response_kwargs = (
            {"response_type": "TOKEN_IDS", "response_max_length": 8}
            if response_type == "TOKEN_IDS"
            else {}
        )
        hf, compiled = create_genrec_test_model(
            self.test_dir,
            attn_kernel="flash_attention_2",
            init_seed=0,
            model_type=model_type,
            **response_kwargs,
        )
        mcore, _ = self._mcore_model(
            attn_kernel=attn_kernel,
            model_type=model_type,
            mcore=MCoreConfig(
                apply_rope_fusion=apply_rope_fusion,
                bias_dropout_fusion=bias_dropout_fusion,
            ),
            **response_kwargs,
        )
        if rope_type:
            config = copy.deepcopy(hf.lm.config)
            config.max_position_embeddings = 4
            config.rope_parameters = {
                **config.rope_parameters,
                "rope_type": rope_type,
                "factor": 4.0,
            }
            if rope_type == "yarn":
                config.rope_parameters["original_max_position_embeddings"] = 4
            rotary = type(mcore.lm.rotary_emb)
            hf.lm.model.rotary_emb = rotary(config)
            mcore.lm.rotary_emb = rotary(config)
        hf_dir = os.path.join(self.test_dir, "hf_weights")
        hf.lm.save_pretrained(hf_dir)
        assert mcore._mcore is not None
        mcore._mcore.bridge.load_hf_weights([mcore.lm], hf_path=hf_dir)
        hf, mcore = hf.cuda().eval(), mcore.cuda().eval()
        if response_type == "TOKEN_IDS":
            answers = [[3], [1, 6, 11, 2]]
        else:
            answers = [GENREC_ANSWER_CODES, _OTHERGENREC_ANSWER_CODES]
            if multi_target:
                answers[0] = GENREC_ANSWER_CODES + _OTHERGENREC_ANSWER_CODES
        batch = _packed_batch(compiled, _TWO_ROWS[0], answers).to(torch.device("cuda"))
        results = []
        for model in (hf, mcore):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predictions = model.predict(batch)
                loss = model.loss(predictions, batch)["ce_loss"]
            loss.backward()
            results.append((predictions, loss))
        torch.testing.assert_close(
            results[0][0]["logits"], results[1][0]["logits"], atol=8e-3, rtol=3e-2
        )
        torch.testing.assert_close(results[0][0]["labels"], results[1][0]["labels"])
        torch.testing.assert_close(results[0][1], results[1][1], atol=3e-3, rtol=3e-3)
        gradients = self._export_mcore_grads(mcore)
        for key, parameter in hf.lm.named_parameters():
            self.assertIsNotNone(gradients[key], key)
            torch.testing.assert_close(
                gradients[key], parameter.grad.cpu(), atol=5e-3, rtol=5e-2, msg=key
            )
        reference = torch.cat([p.grad.cpu().flatten() for p in hf.lm.parameters()])
        actual = torch.cat(
            [gradients[k].flatten() for k, _ in hf.lm.named_parameters()]
        )
        self.assertLess(((actual - reference).norm() / reference.norm()).item(), 0.05)


class TokenResponseTest(unittest.TestCase):
    """A token response is scored packed, at exactly its supervised pairs.

    The default tokenizer has six word ids and the codebook adds twelve SID
    atoms, so [0, 18) is the content vocabulary. A six-token answer is also two
    three-level SIDs, which the causal pass must train as one sequence.
    """

    def setUp(self) -> None:
        self.test_dir = make_test_dir()

    def _model(self, model_type, attn_kernel, device, lm_parameter_dtype):
        model, compiled_prompt = create_genrec_test_model(
            self.test_dir,
            model_type=model_type,
            attn_kernel=attn_kernel,
            lm_parameter_dtype=lm_parameter_dtype,
            init_seed=0,
            response_type="TOKEN_IDS",
            response_max_length=8,
        )
        return model.to(device).eval(), compiled_prompt

    def _assert_loss_matches_hf(
        self,
        model_type: str,
        attn_kernel: str,
        device: torch.device,
        lm_parameter_dtype: "GenRecModelConfig.ParamDtype",
        tolerance: dict,
    ) -> None:
        model, compiled_prompt = self._model(
            model_type, attn_kernel, device, lm_parameter_dtype
        )
        hist_rows = [[0, 5, 10], [0, 5, 10], [0, 5, 10], [0, 5, 10, 3, 4, 9]]
        # an empty response, a single token, one SID, and two SIDs
        answer_rows = [[], [3], [1, 6, 11], [7, 12, 17, 8, 13, 14]]
        batch = _packed_batch(compiled_prompt, hist_rows, answer_rows).to(device)
        infos = batch.additional_infos
        total = sum(len(answer) for answer in answer_rows)

        # a packed kernel must not pad: every row arrives already joined
        if attn_kernel == "flash_attention_2":
            with mock.patch(
                "tzrec.modules.shared_prefix_attention.left_pad",
                side_effect=AssertionError("padded backbone"),
            ):
                predictions = model.predict(batch)
        else:
            predictions = model.predict(batch)
        # only supervised pairs get logits, never (batch, max_response, vocab)
        self.assertEqual(
            predictions["labels"].tolist(),
            [token for answer in answer_rows for token in answer],
        )
        self.assertEqual(
            tuple(predictions["logits"].shape),
            (total, model.lm.config.vocab_size),
        )
        loss = model.loss(predictions, batch)["ce_loss"]
        loss.backward()
        gradients = {
            name: parameter.grad.clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        model.zero_grad(set_to_none=True)

        reference_loss = torch.zeros((), dtype=torch.float64, device=device)
        for row, answer in enumerate(answer_rows):
            if not answer:
                continue
            start, end = int(infos[CU_SEQLENS][row]), int(infos[CU_SEQLENS][row + 1])
            ids = infos[INPUT_IDS][start:end]
            labels = torch.full_like(ids, -100)
            labels[-len(answer) :] = torch.tensor(answer, device=device)
            # the same full-sequence causal pass, shifting inside the backend
            row_loss = model.lm(
                input_ids=ids.unsqueeze(0), labels=labels.unsqueeze(0)
            ).loss
            reference_loss = reference_loss + row_loss.detach().double() * len(answer)
            (row_loss * len(answer)).backward()

        torch.testing.assert_close(
            loss, (reference_loss / total).to(loss.dtype), **tolerance
        )
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                torch.testing.assert_close(
                    parameter.grad / total, gradients[name], msg=name, **tolerance
                )

        # rewriting row 0 must not move the rows behind it
        with torch.no_grad():
            changed = model.predict(
                _packed_batch(
                    compiled_prompt, [[3, 4, 9]] + hist_rows[1:], answer_rows
                ).to(device)
            )
        torch.testing.assert_close(
            changed["logits"], predictions["logits"], atol=0, rtol=0
        )

    @parameterized.expand([["qwen2"], ["qwen3"]], name_func=parameterized_name_func)
    def test_sdpa_loss_and_gradients_match_hf(self, model_type: str) -> None:
        self._assert_loss_matches_hf(
            model_type,
            "sdpa",
            torch.device("cpu"),
            GenRecModelConfig.FP32,
            {"atol": 1e-5, "rtol": 1e-4},
        )

    @parameterized.expand([["qwen2"], ["qwen3"]], name_func=parameterized_name_func)
    @unittest.skipIf(*nv_gpu_unavailable)
    @unittest.skipIf(*flash_attn_unavailable)
    @mark_ci_scope("gpu")
    def test_flash_loss_and_gradients_match_hf(self, model_type: str) -> None:
        self._assert_loss_matches_hf(
            model_type,
            "flash_attention_2",
            torch.device("cuda"),
            GenRecModelConfig.BF16,
            {"atol": 5e-3, "rtol": 3e-2},
        )

    def test_inference_is_refused(self) -> None:
        model, _ = create_genrec_test_model(
            self.test_dir,
            response_type="TOKEN_IDS",
            response_max_length=8,
        )
        with self.assertRaisesRegex(ValueError, "inference is not implemented"):
            model.set_is_inference(True)
        # training and eval still construct and run with the flag off
        model.set_is_inference(False)
        self.assertFalse(model.is_inference)


if __name__ == "__main__":
    unittest.main()
