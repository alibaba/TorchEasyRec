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
from transformers.loss.loss_utils import ForCausalLMLoss

from tzrec.datasets.utils import Batch
from tzrec.models.genrec_causal_lm_model import (
    GenRecCausalLMModel,
    _left_pad,
    _padded_sdpa_attention,
    generate_codes,
)
from tzrec.modules.mcore.backbone import (
    _build_hf_rotary_embedding,
    validate_mcore_config,
)
from tzrec.modules.mcore.shared_prefix_attention import packed_rotary_angles
from tzrec.prompt.assembler import (
    CU_SEQLENS,
    INPUT_IDS,
    MAX_SEQLEN,
    RESPONSE_LENGTHS,
    PromptAssembler,
)
from tzrec.protos.models.genrec_model_pb2 import (
    GenRecCausalLMModel as CausalLMConfig,
)
from tzrec.protos.models.genrec_model_pb2 import (
    GenRecModelConfig,
)
from tzrec.protos.module_pb2 import MCoreConfig
from tzrec.utils.test_util import (
    GENREC_ANSWER_CODES,
    GENREC_HIST_CODES,
    GENREC_LONG_HIST_CODES,
    create_genrec_test_model,
    create_genrec_test_prompt,
    create_tiny_causal_lm,
    flash_attn_unavailable,
    make_test_dir,
    mark_ci_scope,
    nv_gpu_unavailable,
    parameterized_name_func,
)


class PaddedForwardTest(unittest.TestCase):
    """The layout every kernel but the varlen one is given."""

    def test_a_padded_width_under_the_window_is_rejected(self) -> None:
        """``logits_to_keep`` would return fewer columns than there are labels."""
        model = _stub_model()
        model._attn_kernel = "sdpa"
        batch = _varlen_batch(
            cu_seqlens=(0, 3, 6),
            max_seqlen=3,
            response_lengths=(2, 2),
        )

        with self.assertRaisesRegex(ValueError, "no sample reaches the supervised"):
            model._forward(torch.zeros(6, 6), batch)

    def test_packs_rows_of_different_lengths(self) -> None:
        embeds = torch.arange(18, dtype=torch.float32).reshape(9, 2)
        padded, mask = _left_pad(embeds, torch.tensor([0, 4, 9]), 7)

        self.assertEqual(padded.shape, (2, 7, 2))
        self.assertEqual(
            mask.tolist(),
            [[0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1]],
        )
        torch.testing.assert_close(padded[0, 3:], embeds[:4])
        torch.testing.assert_close(padded[1, 2:], embeds[4:])
        torch.testing.assert_close(padded[0, :3], torch.zeros(3, 2))
        torch.testing.assert_close(padded[1, :2], torch.zeros(2, 2))
        torch.testing.assert_close(padded[:, -1], torch.stack([embeds[3], embeds[8]]))

    def test_padded_sdpa_attention_disables_cudnn(self) -> None:
        with mock.patch(
            "tzrec.models.genrec_causal_lm_model.sdpa_attention_forward",
            side_effect=lambda *args, **kwargs: torch.backends.cuda.cudnn_sdp_enabled(),
        ):
            self.assertFalse(_padded_sdpa_attention())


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
        self.loss_function = ForCausalLMLoss

    def forward(self, **kwargs):
        hidden = kwargs["inputs_embeds"].index_select(1, kwargs["logits_to_keep"])
        return SimpleNamespace(logits=self.lm_head(hidden))


def _stub_model(lm: Optional[nn.Module] = None) -> GenRecCausalLMModel:
    """A model with just the attributes ``_forward`` reads, over a stub LM.

    Defaults to the varlen kernel: these cases are about the packed layout,
    which is the branch only that kernel takes.
    """
    model = GenRecCausalLMModel.__new__(GenRecCausalLMModel)
    nn.Module.__init__(model)
    model.lm = _CapturingLM() if lm is None else lm
    model._attn_kernel = "flash_attention_2"
    model._ignore_index = -7
    model._prompt = SimpleNamespace(prompt_plan=SimpleNamespace(logits_suffix_len=4))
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
    def test_passes_varlen_metadata_and_builds_per_row_labels(self) -> None:
        model = _stub_model()
        embeds = torch.arange(72, dtype=torch.float32).reshape(12, 6)
        batch = _varlen_batch()

        logits, labels = model._forward(embeds, batch)

        kwargs = model.lm.kwargs
        self.assertEqual(kwargs["inputs_embeds"].shape, (1, 12, 6))
        self.assertIsNone(kwargs["attention_mask"])
        self.assertEqual(
            kwargs["position_ids"].tolist(),
            [[0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6]],
        )
        self.assertEqual(kwargs["logits_to_keep"].tolist(), [1, 2, 3, 4, 8, 9, 10, 11])
        self.assertEqual(kwargs["cu_seq_lens_q"].dtype, torch.int32)
        torch.testing.assert_close(kwargs["cu_seq_lens_q"], kwargs["cu_seq_lens_k"])
        self.assertEqual(kwargs["max_length_q"], 7)
        self.assertEqual(kwargs["max_length_k"], 7)
        self.assertIs(kwargs["use_cache"], False)
        self.assertEqual(logits.shape, (2, 4, 5))
        self.assertEqual(
            labels.tolist(),
            [[-7, 102, 103, 104], [-7, -7, 110, 111]],
        )

    def test_a_row_the_assembler_zeroed_supervises_nothing(self) -> None:
        """A prompt-less row reaches here with ``response_lengths`` at zero.

        ``PromptAssembler`` zeroes it rather than failing the batch, so every
        column of that row's window has to mask out -- including the ones whose
        ``keep`` indices fall in the row before it.
        """
        model = _stub_model()
        batch = _varlen_batch(
            cu_seqlens=(0, 3, 12),
            max_seqlen=9,
            response_lengths=(0, 3),
        )

        _, labels = model._forward(torch.zeros(12, 6), batch)

        self.assertEqual(labels[0].tolist(), [-7, -7, -7, -7])
        self.assertEqual(labels[1].tolist(), [-7, 109, 110, 111])

    def test_loss_and_gradients_cover_only_valid_response_pairs(self) -> None:
        model = _stub_model(_DifferentiableLM(hidden_size=6, vocab_size=32))
        embeds = torch.randn(
            12, 6, generator=torch.Generator().manual_seed(1), requires_grad=True
        )
        batch = _varlen_batch(first_input_id=4)

        logits, labels = model._forward(embeds, batch)
        loss = model.loss({"logits": logits, "labels": labels}, batch)["ce_loss"]
        expected = nn.functional.cross_entropy(
            torch.cat((logits[0, :3], logits[1, 1:3])),
            torch.tensor([6, 7, 8, 14, 15]),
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
        layout = model._build_multi_target_layout(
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
        self.assertEqual(packed["target_weights"].tolist(), [1.0, 1.0, 0.0])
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
            packed["logits"][:2],
            torch.cat([result["logits"] for result in solos]),
            atol=1e-2,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            packed["labels"][:2], torch.cat([result["labels"] for result in solos])
        )
        torch.testing.assert_close(
            packed["logits"][1], changed["logits"][1], atol=0, rtol=0
        )

        loss = model.loss(packed, packed_batch)["ce_loss"]
        self.assertTrue(bool(torch.isfinite(loss)))
        torch.testing.assert_close(
            loss,
            ForCausalLMLoss(
                packed["logits"],
                labels=packed["labels"],
                vocab_size=model.lm.config.vocab_size,
                ignore_index=model._ignore_index,
            ),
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
        # the same absolute window either way, so the labels are built once and
        # only the logits path differs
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
        # a single-target window starts at the token before the response
        reference_logits = reference["logits"][:, :-1]
        reference_labels = reference["labels"][:, 1:]
        losses = (
            nn.functional.cross_entropy(
                reference_logits.float().flatten(0, 1),
                reference_labels.flatten(),
                reduction="none",
            )
            .view(3, -1)
            .mean(-1)
        )
        reference_loss = ((losses[0] + losses[1]) / 2 + losses[2]) / 2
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
        loss = model.loss(predictions, batch)["ce_loss"]
        torch.testing.assert_close(predictions["logits"], reference_logits, **tolerance)
        torch.testing.assert_close(predictions["labels"], reference_labels)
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
            rewritten["logits"][1:], baseline[1:], atol=0, rtol=0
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
            "tzrec.models.genrec_causal_lm_model._left_pad",
            side_effect=AssertionError("padded backbone"),
        ):
            self._assert_targets_match_independent_rows(
                model_type,
                "flash_attention_2",
                torch.device("cuda"),
                GenRecModelConfig.BF16,
            )


class MCoreConfigTest(unittest.TestCase):
    """CPU-only checks for MCore config switching and rotary angle helpers."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, self.test_dir, True)

    def test_mcore_options_ignored_under_hf_and_validated_under_mcore(self) -> None:
        with mock.patch("tzrec.modules.mcore.backbone.logger") as mock_logger:
            model, _ = create_genrec_test_model(
                self.test_dir,
                mcore=MCoreConfig(mlp_fp8=True, apply_rope_fusion=True),
            )
            self.assertFalse(model._use_mcore)
            mock_logger.warning.assert_called_once()
            mock_logger.reset_mock()
            validate_mcore_config(MCoreConfig(), use_mcore=False, attn_kernel="sdpa")
            mock_logger.warning.assert_not_called()

        with self.assertRaisesRegex(
            ValueError, "flash_attention_2 or flash_attention_3"
        ):
            validate_mcore_config(MCoreConfig(), use_mcore=True, attn_kernel="sdpa")
        validate_mcore_config(
            MCoreConfig(fused_norm=True),
            use_mcore=True,
            attn_kernel="flash_attention_3",
        )

    def test_hf_rotary_and_packed_angles_for_qwen2_and_qwen3(self) -> None:
        for model_type in ("qwen2", "qwen3"):
            lm = create_tiny_causal_lm(64, model_type=model_type)
            rotary = _build_hf_rotary_embedding(lm.config)
            self.assertEqual(type(rotary), type(lm.model.rotary_emb))
            x = torch.zeros(5, lm.config.hidden_size)
            angles = packed_rotary_angles(rotary, x, torch.arange(5))
            head_dim = lm.config.hidden_size // lm.config.num_attention_heads
            self.assertEqual(angles.shape, (5, 1, 1, head_dim))


_MCORE_KERNEL_CASES = [
    (False, "flash_attention_2", False),
    (False, "flash_attention_3", False),
    (True, "flash_attention_2", False),
    (True, "flash_attention_3", False),
    (True, "flash_attention_3", True),
]


@unittest.skipIf(*nv_gpu_unavailable)
@unittest.skipIf(*flash_attn_unavailable)
@unittest.skipUnless(
    importlib.util.find_spec("megatron") is not None
    and importlib.util.find_spec("megatron.bridge") is not None
    and importlib.util.find_spec("transformer_engine") is not None,
    "MCore, Megatron-Bridge and Transformer Engine are required",
)
@mark_ci_scope("gpu")
class MCoreCausalLMTest(unittest.TestCase):
    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(
                "nccl",
                rank=0,
                world_size=1,
                init_method="file://"
                + os.path.abspath(os.path.join(self.test_dir, "pg")),
            )
            self.addCleanup(torch.distributed.destroy_process_group)
        self.addCleanup(shutil.rmtree, self.test_dir, True)

    def _mcore_model(self, attn_kernel="flash_attention_2", **kwargs):
        if (
            attn_kernel == "flash_attention_3"
            and importlib.util.find_spec("flash_attn_3") is None
        ):
            self.skipTest("FlashAttention-3 is required")
        return create_genrec_test_model(
            self.test_dir,
            lm_backend=CausalLMConfig.MEGATRON_CORE,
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
            grads = dict(
                mcore._mcore_bridge.export_hf_weights(
                    [mcore.lm], cpu=True, show_progress=False
                )
            )
            for n, p in mcore.lm.named_parameters():
                p.data.copy_(saved[n])
        return grads

    @parameterized.expand(
        [
            [multi_target, response, model_type, *kernel_case]
            for model_type in ("qwen2", "qwen3")
            for kernel_case in _MCORE_KERNEL_CASES
            for multi_target, response in (
                (False, "{{answer}}"),
                (True, "{{answer}}"),
                (False, "{{answer}} ."),
            )
        ]
        + [
            [True, "{{answer}}", "qwen2", True, "flash_attention_3", False, rope_type]
            for rope_type in ("dynamic", "yarn")
        ],
        name_func=parameterized_name_func,
    )
    def test_logits_loss_and_gradients_match_hf_fa2(
        self,
        multi_target,
        response,
        model_type,
        apply_rope_fusion,
        attn_kernel,
        fused_norm_residual,
        rope_type=None,
    ) -> None:
        hf, compiled = create_genrec_test_model(
            self.test_dir,
            response=response,
            attn_kernel="flash_attention_2",
            init_seed=0,
            model_type=model_type,
        )
        mcore, _ = self._mcore_model(
            response=response,
            attn_kernel=attn_kernel,
            model_type=model_type,
            mcore=MCoreConfig(
                apply_rope_fusion=apply_rope_fusion,
                fused_norm=fused_norm_residual,
                bias_dropout_fusion=fused_norm_residual,
            ),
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
        mcore.load_hf_state_dict(hf.lm.state_dict())
        hf, mcore = hf.cuda().eval(), mcore.cuda().eval()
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
        reference_logits = results[0][0]["logits"]
        reference_labels = results[0][0]["labels"]
        if not multi_target and response == "{{answer}}":
            reference_logits = reference_logits[:, :-1]
            reference_labels = reference_labels[:, 1:]
        torch.testing.assert_close(
            reference_logits, results[1][0]["logits"], atol=8e-3, rtol=3e-2
        )
        torch.testing.assert_close(reference_labels, results[1][0]["labels"])
        torch.testing.assert_close(results[0][1], results[1][1], atol=3e-3, rtol=3e-3)
        gradients = self._export_mcore_grads(mcore)
        for key, parameter in hf.lm.named_parameters():
            self.assertIsNotNone(gradients[key], key)
            torch.testing.assert_close(
                gradients[key], parameter.grad.cpu(), atol=2e-3, rtol=5e-2, msg=key
            )
        reference = torch.cat([p.grad.cpu().flatten() for p in hf.lm.parameters()])
        actual = torch.cat(
            [gradients[k].flatten() for k, _ in hf.lm.named_parameters()]
        )
        self.assertLess(((actual - reference).norm() / reference.norm()).item(), 0.05)

    @parameterized.expand(
        [[*case, False] for case in _MCORE_KERNEL_CASES]
        + [
            [True, "flash_attention_2", False, True],
            [True, "flash_attention_3", True, True],
        ],
        name_func=parameterized_name_func,
    )
    def test_sparse_projection_and_decoder_update_together(
        self, apply_rope_fusion, attn_kernel, fused_norm_residual, mlp_fp8
    ) -> None:
        from tzrec.models.genrec_model_test import _hist, _projected, _projected_batch
        from tzrec.models.model import TrainWrapper
        from tzrec.utils.state_dict_util import init_parameters

        model, compiled = self._mcore_model(
            feature_configs=[_hist(), _projected("prof", 8)],
            prompt="History : {{hist}} . Predict {{prof}} :",
            attn_kernel=attn_kernel,
            mcore=MCoreConfig(
                apply_rope_fusion=apply_rope_fusion,
                fused_norm=fused_norm_residual,
                bias_dropout_fusion=fused_norm_residual,
                mlp_fp8=mlp_fp8,
            ),
        )
        init_parameters(model, torch.device("cpu"))
        model.init_from_pretrained()
        model = model.cuda().train()
        torch.fx.symbolic_trace(TrainWrapper(model))
        batch = _projected_batch(compiled).to(torch.device("cuda"))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        before = {
            key: value.detach().clone() for key, value in model.named_parameters()
        }
        for _ in range(2):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.loss(model.predict(batch), batch)["ce_loss"] / 2
            loss.backward()
        optimizer.step()
        for prefix in ("embedding_group.", "projections.", "lm.decoder."):
            parameters = [
                (key, value)
                for key, value in model.named_parameters()
                if key.startswith(prefix)
            ]
            self.assertTrue(parameters, prefix)
            self.assertTrue(
                any(
                    value.grad is not None and value.grad.norm() > 0
                    for _, value in parameters
                ),
                prefix,
            )
            self.assertTrue(
                any(not torch.equal(value, before[key]) for key, value in parameters),
                prefix,
            )

    @parameterized.expand([["qwen2"], ["qwen3"]], name_func=parameterized_name_func)
    def test_fp8_updated_weights_export_and_reload(self, model_type) -> None:
        model, compiled = self._mcore_model(
            model_type=model_type,
            mcore=MCoreConfig(mlp_fp8=True),
        )
        model = model.cuda().train()
        batch = _packed_batch(
            compiled,
            _TWO_ROWS[0],
            [GENREC_ANSWER_CODES + _OTHERGENREC_ANSWER_CODES, GENREC_ANSWER_CODES],
        ).to(torch.device("cuda"))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(2):
            optimizer.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.loss(model.predict(batch), batch)["ce_loss"]
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            optimizer.step()
        exported = dict(
            model._mcore_bridge.export_hf_weights(
                [model.lm], cpu=True, show_progress=False
            )
        )
        self.assertTrue(
            all(value.dtype == torch.float32 for value in exported.values())
        )
        restored, _ = self._mcore_model(
            model_type=model_type,
            mcore=MCoreConfig(mlp_fp8=True),
        )
        restored.load_hf_state_dict(exported)
        restored = restored.cuda().eval()
        for key, parameter in model.lm.named_parameters():
            torch.testing.assert_close(
                parameter, restored.lm.get_parameter(key), atol=0, rtol=0
            )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            actual = model.eval().predict(batch)["logits"]
            expected = restored.predict(batch)["logits"]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
