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

import os
import unittest
from typing import Tuple
from unittest import mock

import torch
import torch.fx
import torch.nn.functional as F
from parameterized import parameterized
from torch import nn
from torchrec import KeyedJaggedTensor
from torchrec.optim.clipping import GradientClipping, GradientClippingOptimizer
from torchrec.optim.keyed import KeyedOptimizerWrapper
from transformers import AutoModelForCausalLM

from tzrec.datasets.utils import BASE_DATA_GROUP, Batch
from tzrec.main import _create_model
from tzrec.models.genrec_model import (
    SLOT_EMBEDS,
    GenRecFrontEnd,
    _SplitVocabEmbedding,
    _SplitVocabLinear,
    project_slots,
)
from tzrec.models.model import BaseModel, ScriptWrapper, TrainWrapper
from tzrec.modules.genrec.backbone.base_backbone import PARAM_DTYPE as _PARAM_DTYPE
from tzrec.optim.ema import DenseEMA, EMAOptimizer
from tzrec.prompt.assembler import (
    HOLE_POSITIONS,
    HOLE_SLOT_COUNTS,
    INPUT_IDS,
    RESPONSE_LENGTHS,
    PromptAssembler,
    validate_response_tokens,
)
from tzrec.prompt.hole_keys import HOLE_KEYS, HoleKeyBuilder
from tzrec.protos import feature_pb2
from tzrec.protos.model_pb2 import ModelConfig
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig, MCoreConfig
from tzrec.protos.prompt_pb2 import PromptSlot
from tzrec.utils.fx_util import symbolic_trace
from tzrec.utils.state_dict_util import init_parameters
from tzrec.utils.test_util import (
    GENREC_ANSWER_CODES,
    GENREC_HIST_CODES,
    GENREC_LONG_HIST_CODES,
    create_genrec_test_model,
    flash_attn_unavailable,
    init_single_rank_nccl_pg,
    make_test_dir,
    mark_ci_scope,
    mcore_unavailable,
    nv_gpu_unavailable,
    parameterized_name_func,
)


def _hist() -> feature_pb2.FeatureConfig:
    return feature_pb2.FeatureConfig(
        sequence_raw_feature=feature_pb2.RawFeature(
            feature_name="hist", expression="user:hist"
        )
    )


def _projected(name: str, dim: int) -> feature_pb2.FeatureConfig:
    return feature_pb2.FeatureConfig(
        sequence_id_feature=feature_pb2.IdFeature(
            feature_name=name,
            expression=f"user:{name}",
            num_buckets=32,
            embedding_dim=dim,
            sequence_length=2,
        )
    )


def _batch(compiled_prompt, parsed, sparse=None) -> Batch:
    batch = Batch(sparse_features={BASE_DATA_GROUP: sparse} if sparse else {})
    batch.additional_infos.update(
        PromptAssembler(compiled_prompt.prompt_plan, compiled_prompt.sid_space)(parsed)
    )
    return batch


def _projected_batch(compiled_prompt) -> Batch:
    return _batch(
        compiled_prompt,
        {
            "hist.values": torch.tensor(GENREC_HIST_CODES).reshape(-1, 1),
            "hist.lengths": torch.tensor([3]),
            "answer.values": torch.tensor(GENREC_ANSWER_CODES),
            "answer.lengths": torch.tensor([3]),
            "prof.values": torch.tensor([5, 9]),
            "prof.lengths": torch.tensor([2]),
        },
        sparse=KeyedJaggedTensor.from_lengths_sync(
            keys=["prof"], values=torch.tensor([5, 9]), lengths=torch.tensor([2])
        ),
    )


def _token_batch(compiled_prompt) -> Batch:
    """Two rows of pre-tokenized prompt ids with token responses."""
    return _batch(
        compiled_prompt,
        {
            "prompt_ids.values": torch.tensor([3, 4, 5, 6, 7]),
            "prompt_ids.lengths": torch.tensor([3, 2]),
            "answer.values": torch.tensor([1, 2, 3]),
            "answer.lengths": torch.tensor([2, 1]),
        },
    )


class BaseGenRecModelTest(unittest.TestCase):
    """Shared causal-LM behavior, reached through its concrete subclass."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.model, self.compiled_prompt = create_genrec_test_model(self.test_dir)

    def test_rejects_a_model_built_without_a_prompt(self) -> None:
        model_config = ModelConfig()
        model_config.genrec_causal_lm_model.hf_model_name_or_path = os.path.join(
            self.test_dir, "backbone"
        )
        with self.assertRaisesRegex(ValueError, "needs a compiled prompt"):
            _create_model(model_config, [], ["answer"], compiled_prompt=None)

    @parameterized.expand(
        [
            ["sdpa"],
            ["flash_attention_2"],
        ],
        name_func=parameterized_name_func,
    )
    def test_builds_backbone_with_the_configured_kernel_and_dtype(
        self, attn_kernel: str
    ) -> None:
        # from_config is mocked, so this pins the kwargs init_backbone sends
        # without building a second backbone; setUp still builds a real one.
        stand_in = AutoModelForCausalLM.from_pretrained(
            os.path.join(self.test_dir, "backbone")
        )

        with (
            mock.patch.object(stand_in, "to", wraps=stand_in.to) as to_mock,
            mock.patch.object(
                AutoModelForCausalLM, "from_config", return_value=stand_in
            ) as from_config,
        ):
            create_genrec_test_model(
                self.test_dir,
                lm_parameter_dtype=GenRecModelConfig.BF16,
                attn_kernel=attn_kernel,
            )

        # the fixture backbone is built through from_config too, so this
        # reads the last call, which is init_backbone's
        args, kwargs = from_config.call_args
        self.assertEqual(len(args), 1)
        self.assertEqual(args[0].model_type, "qwen2")
        self.assertEqual(
            kwargs,
            {
                "attn_implementation": attn_kernel,
                "torch_dtype": torch.bfloat16,
            },
        )
        to_mock.assert_not_called()

    def test_shared_projection_name_requires_matching_widths(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot share a module"):
            create_genrec_test_model(
                self.test_dir,
                feature_configs=[_hist(), _projected("pa", 8), _projected("pb", 16)],
                prompt="History : {{hist}} . {{pa}} {{pb}} Predict :",
                slots=[
                    PromptSlot(
                        name="pa", feature_names=["pa"], projection_name="shared"
                    ),
                    PromptSlot(
                        name="pb", feature_names=["pb"], projection_name="shared"
                    ),
                ],
            )

    def _projected_model(self, **kwargs) -> Tuple[BaseModel, Batch]:
        """A model with one projected ``prof`` slot, materialized, and its batch."""
        model, compiled_prompt = create_genrec_test_model(
            self.test_dir,
            feature_configs=[_hist(), _projected("prof", 8)],
            prompt="History : {{hist}} . Predict {{prof}} :",
            **kwargs,
        )
        # the embedding table is built on meta until something materializes it
        init_parameters(model, device=torch.device("cpu"))
        return model, _projected_batch(compiled_prompt)

    def test_projected_slot_overwrites_sentinels_and_backpropagates(self) -> None:
        model, batch = self._projected_model()

        embeds = model.build_input(batch)
        raw = model.lm.get_input_embeddings()(batch.additional_infos[INPUT_IDS])
        holes = batch.additional_infos[HOLE_POSITIONS]
        self.assertGreater(holes.numel(), 0)

        changed = ~torch.isclose(embeds, raw).all(dim=-1)
        self.assertEqual(sorted(changed.nonzero().flatten().tolist()), holes.tolist())

        embeds[holes].sum().backward()
        proj = next(iter(model.projections.values()))
        self.assertIsNotNone(proj.head.weight.grad)

    @parameterized.expand(
        [[GenRecModelConfig.BF16], [GenRecModelConfig.FP16]],
        name_func=parameterized_name_func,
    )
    def test_projected_slot_follows_a_narrow_lm_dtype(self, lm_parameter_dtype) -> None:
        model, batch = self._projected_model(lm_parameter_dtype=lm_parameter_dtype)

        embeds = model.build_input(batch)
        self.assertIs(embeds.dtype, _PARAM_DTYPE[lm_parameter_dtype])

        predictions = model.predict(batch)
        loss = model.loss(predictions, batch)["ce_loss"]
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        # the projection keeps fp32 masters, so only the spliced values convert
        proj = next(iter(model.projections.values()))
        self.assertIs(proj.head.weight.dtype, torch.float32)
        self.assertGreater(float(proj.head.weight.grad.abs().sum()), 0.0)

    def test_projected_slot_trains_with_fp32_masters_and_bf16_autocast(self) -> None:
        model, compiled_prompt = create_genrec_test_model(
            self.test_dir,
            feature_configs=[_hist(), _projected("prof", 8)],
            prompt="History : {{hist}} . Predict {{prof}} :",
        )
        init_parameters(model, device=torch.device("cpu"))
        batch = _projected_batch(compiled_prompt)

        wrapper = TrainWrapper(
            model, device=torch.device("cpu"), mixed_precision="BF16"
        )
        loss, _ = wrapper(batch)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()

        lm_weight = model.lm.model.layers[0].self_attn.q_proj.weight
        self.assertIs(lm_weight.dtype, torch.float32)
        self.assertIsNotNone(lm_weight.grad)
        self.assertTrue(bool(torch.isfinite(lm_weight.grad).all()))
        proj_weight = next(iter(model.projections.values())).head.weight
        self.assertIs(proj_weight.dtype, torch.float32)
        self.assertIsNotNone(proj_weight.grad)
        self.assertTrue(bool(torch.isfinite(proj_weight.grad).all()))

    def test_metric_averages_the_loss_across_batches(self) -> None:
        self.model.init_metric()
        for value in (1.0, 3.0):
            self.model.update_metric({}, Batch(), {"ce_loss": torch.tensor(value)})

        self.assertAlmostEqual(
            self.model._metric_modules["ce_loss"].compute().item(), 2.0, places=5
        )

    def test_init_from_pretrained_replaces_the_empty_weights(self) -> None:
        base_vocab_size = self.compiled_prompt.sid_space.base_vocab_size
        embeddings = self.model.lm.get_input_embeddings()
        before = embeddings.weight[:base_vocab_size].clone()
        self.model.init_from_pretrained()
        after = embeddings.weight[:base_vocab_size]

        # the checkpoint rows land verbatim; only the appended SID rows are new
        reference = AutoModelForCausalLM.from_pretrained(
            os.path.join(self.test_dir, "backbone")
        )
        expected = reference.get_input_embeddings().weight[:base_vocab_size]
        self.assertFalse(torch.allclose(before, expected))
        torch.testing.assert_close(after, expected)

    def test_model_resizes_to_target_vocab_size(self) -> None:
        rows = self.model.lm.get_input_embeddings().weight.shape[0]
        self.assertEqual(rows, self.compiled_prompt.sid_space.target_vocab_size)
        self.assertGreater(rows, self.compiled_prompt.sid_space.band_hi[-1])

    def test_training_forward_survives_fx_tracing(self) -> None:
        torch.fx.symbolic_trace(TrainWrapper(self.model))

    def test_multi_target_loss_gives_each_row_equal_weight(self) -> None:
        vocab_size = self.model.lm.config.vocab_size
        logits = torch.zeros(9, vocab_size, requires_grad=True)
        predictions = {
            "logits": logits,
            "labels": torch.ones(9, dtype=torch.int64),
            # a two-target row weighs half per token; a one-target row weighs one
            "loss_weights": torch.tensor([0.5] * 6 + [1.0] * 3),
        }
        loss = self.model.loss(predictions, Batch())["ce_loss"]
        torch.testing.assert_close(loss, torch.tensor(float(vocab_size)).log())
        loss.backward()
        torch.testing.assert_close(logits.grad[0], logits.grad[5])
        torch.testing.assert_close(2 * logits.grad[0], logits.grad[6])

    @parameterized.expand(
        [["sdpa"], ["flash_attention_2"]], name_func=parameterized_name_func
    )
    @unittest.skipIf(*nv_gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_shared_prefix_projection_gradients_match_expansion(self, backend) -> None:
        flash = backend == "flash_attention_2"
        if flash and flash_attn_unavailable[0]:
            self.skipTest(flash_attn_unavailable[1])
        model, _ = self._projected_model(attn_kernel=backend, init_seed=0)
        model = model.cuda().eval()
        compiled = model._prompt

        def make_batch(targets):
            rows = len(targets)
            return _batch(
                compiled,
                {
                    "hist.values": torch.tensor(GENREC_HIST_CODES * rows).reshape(
                        -1, 1
                    ),
                    "hist.lengths": torch.tensor([len(GENREC_HIST_CODES)] * rows),
                    "answer.values": torch.tensor([v for row in targets for v in row]),
                    "answer.lengths": torch.tensor([len(row) for row in targets]),
                    "prof.values": torch.tensor([5, 9] * rows),
                    "prof.lengths": torch.tensor([2] * rows),
                },
                sparse=KeyedJaggedTensor.from_lengths_sync(
                    keys=["prof"],
                    values=torch.tensor([5, 9] * rows),
                    lengths=torch.tensor([2] * rows),
                ),
            ).to(torch.device("cuda"))

        other_target = [2, 7, 8]
        expanded = make_batch([GENREC_ANSWER_CODES, other_target])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=flash):
            model.loss(model.predict(expanded), expanded)["ce_loss"].backward()
        gradients = {
            name: parameter.grad.clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        model.zero_grad(set_to_none=True)
        shared = make_batch([GENREC_ANSWER_CODES + other_target])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=flash):
            model.loss(model.predict(shared), shared)["ce_loss"].backward()
        self.assertTrue(any("projections" in name for name in gradients))
        self.assertTrue(any("embedding_group" in name for name in gradients))
        for name, parameter in model.named_parameters():
            if name in gradients:
                torch.testing.assert_close(
                    parameter.grad,
                    gradients[name],
                    atol=5e-3 if flash else 3e-5,
                    rtol=3e-2 if flash else 3e-4,
                    msg=name,
                )

    @unittest.skipIf(*nv_gpu_unavailable)
    @unittest.skipIf(*flash_attn_unavailable)
    @unittest.skipIf(*mcore_unavailable)
    @mark_ci_scope("gpu")
    def test_cross_backend_restore_mcore_and_hf_round_trip(self) -> None:
        from torchrec.optim.keyed import CombinedOptimizer, KeyedOptimizerWrapper

        from tzrec.optim.ema import DenseEMA
        from tzrec.utils.checkpoint_util import restore_model, save_model

        init_single_rank_nccl_pg(self)

        def _build(backend):
            model, _ = self._projected_model(
                lm_backend=backend,
                attn_kernel="flash_attention_2",
                tie_word_embeddings=True,
                mcore=MCoreConfig(apply_rope_fusion=True, bias_dropout_fusion=True),
            )
            return model.cuda()

        def _opt_ema(wrapped):
            params = dict(wrapped.named_parameters())
            return (
                CombinedOptimizer(
                    [
                        KeyedOptimizerWrapper(
                            params, lambda p: torch.optim.Adam(p, lr=1e-2)
                        )
                    ]
                ),
                DenseEMA(params, decay=0.5),
            )

        def _loss(model):
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                return model.loss(model.predict(batch), batch)["ce_loss"]

        def _step(model, opt, ema):
            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model.loss(model.predict(batch), batch)["ce_loss"].backward()
            opt.step()
            ema.update()

        mcore = _build(GenRecModelConfig.MEGATRON_CORE)
        batch = _projected_batch(mcore._prompt).to(torch.device("cuda"))
        mcore.init_from_pretrained()
        mcore_wrapped = TrainWrapper(mcore)
        mcore_opt, mcore_ema = _opt_ema(mcore_wrapped)
        for _ in range(2):
            _step(mcore, mcore_opt, mcore_ema)

        mcore_ckpt = os.path.join(self.test_dir, "mcore_ckpt")
        hf_ckpt = os.path.join(self.test_dir, "hf_ckpt")
        with (
            mock.patch("tzrec.utils.checkpoint_util.has_dynamicemb", False),
            mock.patch(
                "tzrec.utils.checkpoint_util._DEFAULT_DCP_MAX_CHUNK_BYTES", 1024
            ),
        ):
            save_model(mcore_ckpt, mcore_wrapped, mcore_opt, dense_ema=mcore_ema)

            # 1. MCore DCP -> HF (with stale peek_batch optimizer state & EMA).
            hf = _build(GenRecModelConfig.HUGGING_FACE)
            hf_wrapped = TrainWrapper(hf)
            hf_opt, hf_ema = _opt_ema(hf_wrapped)
            _step(hf, hf_opt, hf_ema)
            restore_model(mcore_ckpt, hf_wrapped, hf_opt, dense_ema=hf_ema)

            for name, p in mcore.named_parameters():
                if not name.startswith("lm."):
                    torch.testing.assert_close(
                        hf.get_parameter(name), p, atol=0, rtol=0
                    )
            torch.testing.assert_close(_loss(hf), _loss(mcore), atol=5e-3, rtol=1e-2)
            inner_opt = hf_opt.optimizers[0][1]._optimizer
            self.assertTrue(all(p not in inner_opt.state for p in hf.lm.parameters()))
            proj_p = next(iter(hf.projections.parameters()))
            self.assertEqual(int(inner_opt.state[proj_p]["step"].item()), 2)
            self.assertEqual(int(hf_ema.n_averaged.item()), 0)

            # 2. MCore dense_ema/ -> HF (use_dense_ema=True).
            hf_ema_eval = _build(GenRecModelConfig.HUGGING_FACE)
            restore_model(mcore_ckpt, TrainWrapper(hf_ema_eval), use_dense_ema=True)
            with mcore_ema.average_parameters():
                torch.testing.assert_close(
                    next(iter(hf_ema_eval.projections.parameters())),
                    next(iter(mcore.projections.parameters())),
                    atol=0,
                    rtol=0,
                )
                torch.testing.assert_close(
                    _loss(hf_ema_eval), _loss(mcore), atol=5e-3, rtol=1e-2
                )

            # 3. HF DCP -> MCore round trip.
            save_model(hf_ckpt, hf_wrapped)
            mcore2 = _build(GenRecModelConfig.MEGATRON_CORE)
            restore_model(hf_ckpt, TrainWrapper(mcore2))
            torch.testing.assert_close(
                dict(mcore2.named_parameters()),
                dict(mcore.named_parameters()),
                atol=1e-6,
                rtol=1e-6,
            )
            torch.testing.assert_close(
                _loss(mcore2), _loss(mcore), atol=1e-5, rtol=1e-5
            )


class GenRecFrontEndTest(unittest.TestCase):
    """The served half of the model, under the same wrapper every export uses."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.model, self.compiled_prompt = create_genrec_test_model(
            self.test_dir,
            feature_configs=[_hist(), _projected("beh", 8)],
            prompt="History : {{hist}} . {{beh}} Predict :",
        )
        init_parameters(self.model, device=torch.device("cpu"))
        # the parsed dict as the data parser emits it: a dense sequence of codes
        # and a sparse behaviour sequence
        self.data = {
            "hist.values": torch.tensor(
                GENREC_LONG_HIST_CODES, dtype=torch.float32
            ).reshape(-1, 1),
            "hist.lengths": torch.tensor([6]),
            "beh.values": torch.tensor([3, 9]),
            "beh.lengths": torch.tensor([2]),
        }
        self.wrapped = ScriptWrapper(GenRecFrontEnd(self.model))

    def test_front_end_refuses_a_token_response(self) -> None:
        """The served artifact has no token-response decode path."""
        model, _ = create_genrec_test_model(
            self.test_dir,
            response_type="TOKEN_IDS",
            response_max_length=8,
        )
        with self.assertRaisesRegex(ValueError, "token response export"):
            GenRecFrontEnd(model)

    def test_front_end_returns_the_walk_and_the_projected_slots(self) -> None:
        out = self.wrapped(self.data)
        compiled = self.compiled_prompt
        walk = PromptAssembler(
            compiled.prompt_plan, compiled.sid_space, include_response=False
        )(self.data)
        for key in (INPUT_IDS, HOLE_POSITIONS):
            self.assertTrue(torch.equal(out[key], walk[key]), key)
        self.assertTrue(
            torch.equal(out[HOLE_KEYS], HoleKeyBuilder(compiled.prompt_plan)(self.data))
        )
        batch = self.wrapped.get_batch(self.data)
        expected = project_slots(
            self.model.embedding_group,
            compiled.prompt_plan,
            self.model._slot_projections,
            batch,
            int(self.model.lm.config.hidden_size),
        )
        self.assertTrue(torch.allclose(out[SLOT_EMBEDS], expected))
        self.assertEqual(tuple(out[SLOT_EMBEDS].shape), (2, 32))

    def test_front_end_joins_several_projected_slots_in_order(self) -> None:
        """Two slots: ``slot_embeds`` is their projections, occurrence by occurrence."""
        model, compiled = create_genrec_test_model(
            self.test_dir,
            feature_configs=[_hist(), _projected("beh", 8), _projected("ctx", 8)],
            prompt="History : {{hist}} . {{beh}} then {{ctx}} Predict :",
        )
        init_parameters(model, device=torch.device("cpu"))
        wrapped = ScriptWrapper(GenRecFrontEnd(model))
        data = dict(self.data)
        data["ctx.values"] = torch.tensor([1, 4, 7])
        data["ctx.lengths"] = torch.tensor([3])

        out = wrapped(data)
        counts = out[HOLE_SLOT_COUNTS]
        self.assertEqual(counts.tolist(), [2, 3])
        grouped = model.embedding_group(wrapped.get_batch(data))
        spans = torch.split(out[SLOT_EMBEDS], counts.tolist())
        for seg, proj, span in zip(
            compiled.prompt_plan.projected_slots, model._slot_projections, spans
        ):
            expected = proj(grouped[seg.name + seg.output_key]).reshape(-1, 32)
            self.assertTrue(torch.allclose(span, expected), seg.name)

    def test_front_end_shares_the_checkpoint_names_and_not_the_lm(self) -> None:
        names = set(self.wrapped.state_dict())
        self.assertTrue(any(n.startswith("model.embedding_group.") for n in names))
        self.assertTrue(any(n.startswith("model.projections.") for n in names))
        self.assertFalse(any(".lm." in n for n in names))

    def test_front_end_traces_and_scripts(self) -> None:
        """The assembler is an FX leaf, so the export's trace-then-script works."""
        eager = self.wrapped(self.data)
        scripted = torch.jit.script(symbolic_trace(self.wrapped))
        out = scripted(self.data)
        for key, value in eager.items():
            if value.is_floating_point():
                self.assertTrue(torch.allclose(out[key], value), key)
            else:
                self.assertTrue(torch.equal(out[key], value), key)


class NewTokensOnlyTest(unittest.TestCase):
    """NEW_TOKENS_ONLY splits the vocabulary into frozen and trainable rows."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()

    def _token_model(
        self,
        tie_word_embeddings: bool = False,
        lm_train_mode: int = GenRecModelConfig.NEW_TOKENS_ONLY,
    ):
        return create_genrec_test_model(
            self.test_dir,
            feature_configs=[
                feature_pb2.FeatureConfig(
                    sequence_id_feature=feature_pb2.IdFeature(
                        feature_name="prompt_ids",
                        expression="user:prompt_ids",
                        sequence_length=8,
                    )
                )
            ],
            prompt="History : {{prompt_ids}} . Predict :",
            slots=[
                PromptSlot(
                    name="prompt_ids",
                    feature_names=["prompt_ids"],
                    input_type="TOKEN_IDS",
                )
            ],
            response_type="TOKEN_IDS",
            response_max_length=8,
            tie_word_embeddings=tie_word_embeddings,
            lm_train_mode=lm_train_mode,
        )

    @parameterized.expand([[False], [True]], name_func=parameterized_name_func)
    def test_only_new_rows_are_trainable(self, tie_word_embeddings: bool) -> None:
        model, compiled = self._token_model(tie_word_embeddings)
        input_emb = model.lm.get_input_embeddings()
        output_head = model.lm.get_output_embeddings()
        base_vocab_size = compiled.sid_space.base_vocab_size

        self.assertIsInstance(input_emb, _SplitVocabEmbedding)
        self.assertIsInstance(output_head, _SplitVocabLinear)
        self.assertEqual(input_emb.base_weight.shape[0], base_vocab_size)
        self.assertFalse(input_emb.base_weight.requires_grad)
        self.assertTrue(input_emb.new_weight.requires_grad)
        if tie_word_embeddings:
            self.assertIs(output_head._tied[0], input_emb)
            self.assertFalse(hasattr(output_head, "base_weight"))
        else:
            self.assertFalse(output_head.base_weight.requires_grad)
            self.assertTrue(output_head.new_weight.requires_grad)

        trainable = {
            id(param) for param in model.lm.parameters() if param.requires_grad
        }
        expected = {id(input_emb.new_weight)}
        if not tie_word_embeddings:
            expected.add(id(output_head.new_weight))
        self.assertEqual(trainable, expected)
        for name, param in model.lm.named_parameters():
            if id(param) not in expected:
                self.assertFalse(param.requires_grad, name)

    def test_full_mode_does_not_split(self) -> None:
        model, _ = self._token_model(lm_train_mode=GenRecModelConfig.FULL)

        self.assertIsInstance(model.lm.get_input_embeddings(), nn.Embedding)
        self.assertTrue(all(param.requires_grad for param in model.lm.parameters()))

    def test_init_from_pretrained_loads_a_tied_backbone(self) -> None:
        model, compiled = self._token_model(tie_word_embeddings=True)
        model.init_from_pretrained()
        reference = AutoModelForCausalLM.from_pretrained(
            os.path.join(self.test_dir, "backbone")
        )
        reference.resize_token_embeddings(
            compiled.sid_space.target_vocab_size, mean_resizing=True
        )

        input_emb = model.lm.get_input_embeddings()
        torch.testing.assert_close(
            torch.cat((input_emb.base_weight, input_emb.new_weight)),
            reference.get_input_embeddings().weight,
        )

    def test_new_tokens_forward_survives_fx_tracing(self) -> None:
        model, _ = self._token_model(tie_word_embeddings=True)

        torch.fx.symbolic_trace(TrainWrapper(model))

    def test_tied_rows_stay_shared_after_a_dtype_move(self) -> None:
        model, _ = self._token_model(tie_word_embeddings=True)
        input_emb = model.lm.get_input_embeddings()
        output_head = model.lm.get_output_embeddings()

        # DMP moves each submodule's own parameters; the unregistered tuple
        # must keep resolving to the same storage
        for module in model.lm.modules():
            module.to(dtype=torch.float16)

        self.assertIs(output_head._tied[0], input_emb)
        self.assertIs(output_head._weights()[0], input_emb.base_weight)
        self.assertIs(output_head._weights()[1], input_emb.new_weight)
        self.assertIs(input_emb.base_weight.dtype, torch.float16)

    def test_split_embedding_matches_an_embedding(self) -> None:
        torch.manual_seed(0)
        embedding = nn.Embedding(10, 4, padding_idx=7)
        split = _SplitVocabEmbedding(embedding, 6)
        ids = torch.tensor([[0, 2, 5, 6, 9, 7], [7, 6, 0, 9, 5, 2]])

        torch.testing.assert_close(split(ids), embedding(ids))
        split(ids).sum().backward()
        embedding(ids).sum().backward()

        torch.testing.assert_close(split.new_weight.grad, embedding.weight.grad[6:])
        self.assertIsNone(split.base_weight.grad)

    def test_split_linear_matches_a_linear(self) -> None:
        torch.manual_seed(0)
        linear = nn.Linear(4, 10, bias=True)
        split = _SplitVocabLinear(linear, 6)
        x = torch.randn(3, 4)

        torch.testing.assert_close(split(x), linear(x))
        split(x).sum().backward()
        linear(x).sum().backward()

        torch.testing.assert_close(split.new_weight.grad, linear.weight.grad[6:])
        torch.testing.assert_close(split.new_bias.grad, linear.bias.grad[6:])
        self.assertIsNone(split.base_weight.grad)
        self.assertIsNone(split.base_bias.grad)

    def test_tied_linear_reads_the_split_embedding(self) -> None:
        torch.manual_seed(0)
        split_emb = _SplitVocabEmbedding(nn.Embedding(10, 4), 6)
        split_head = _SplitVocabLinear(
            nn.Linear(4, 10, bias=False), 6, tied_embedding=split_emb
        )
        x = torch.randn(3, 4)

        expected = torch.cat(
            (
                F.linear(x, split_emb.base_weight),
                F.linear(x, split_emb.new_weight),
            ),
            dim=-1,
        )
        torch.testing.assert_close(split_head(x), expected)
        self.assertIs(split_head._weights()[0], split_emb.base_weight)

    @parameterized.expand([[False], [True]], name_func=parameterized_name_func)
    def test_state_dict_keeps_the_standard_layout(
        self, tie_word_embeddings: bool
    ) -> None:
        split_model, _ = self._token_model(tie_word_embeddings)
        full_model, _ = self._token_model(
            tie_word_embeddings, lm_train_mode=GenRecModelConfig.FULL
        )
        split_state = split_model.lm.state_dict()
        full_state = full_model.lm.state_dict()

        self.assertEqual(set(split_state), set(full_state))
        for key, tensor in full_state.items():
            self.assertEqual(tuple(split_state[key].shape), tuple(tensor.shape), key)

        full_model.lm.load_state_dict(split_state)
        for key, tensor in split_state.items():
            torch.testing.assert_close(full_model.lm.state_dict()[key], tensor, msg=key)
        split_model.lm.load_state_dict(full_model.lm.state_dict())
        for key, tensor in split_state.items():
            torch.testing.assert_close(
                split_model.lm.state_dict()[key], tensor, msg=key
            )

        embed_key = next(
            key for key in split_state if key.endswith("embed_tokens.weight")
        )
        missing = dict(split_state)
        del missing[embed_key]
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            split_model.lm.load_state_dict(missing)
        broken = dict(split_state)
        broken[embed_key] = torch.zeros(3, 3)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            split_model.lm.load_state_dict(broken)

    def test_split_modules_report_unexpected_state_keys(self) -> None:
        embedding = _SplitVocabEmbedding(nn.Embedding(10, 4), 6)
        holder = nn.Module()
        holder.add_module("embed", embedding)
        state = {
            f"embed.{key}": value
            for key, value in nn.Embedding(10, 4).state_dict().items()
        }
        for extra in ("base_weight", "new_weight", "other"):
            broken = {**state, f"embed.{extra}": torch.zeros(4, 4)}
            with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
                holder.load_state_dict(broken, strict=True)
            holder.load_state_dict(broken, strict=False)

        linear = _SplitVocabLinear(nn.Linear(4, 10, bias=False), 6)
        broken = {**nn.Linear(4, 10, bias=False).state_dict(), "bias": torch.zeros(10)}
        with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
            linear.load_state_dict(broken, strict=True)

    def test_one_step_keeps_the_frozen_rows(self) -> None:
        model, compiled = self._token_model()
        base_vocab_size = compiled.sid_space.base_vocab_size
        batch = _token_batch(compiled)

        loss = model.loss(model.predict(batch), batch)["ce_loss"]
        loss.backward()

        for name, param in model.lm.named_parameters():
            if name.endswith("new_weight"):
                self.assertIsNotNone(param.grad, name)
            else:
                self.assertIsNone(param.grad, name)

        trainable = {
            name: param
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        before = {key: tensor.clone() for key, tensor in model.lm.state_dict().items()}
        optimizer = KeyedOptimizerWrapper(
            trainable,
            lambda params: torch.optim.AdamW(params, lr=0.1, weight_decay=0.5),
        )
        clipped = GradientClippingOptimizer(
            optimizer,
            clipping=GradientClipping.NORM,
            max_gradient=1.0,
            norm_type=2.0,
        )
        ema = DenseEMA(trainable, decay=0.8)
        EMAOptimizer(clipped, ema).step()

        after = model.lm.state_dict()
        vocab_keys = [
            key
            for key in before
            if key.endswith(("embed_tokens.weight", "lm_head.weight"))
        ]
        self.assertGreaterEqual(len(vocab_keys), 1)
        for key in vocab_keys:
            original = before[key]
            torch.testing.assert_close(
                after[key][:base_vocab_size], original[:base_vocab_size]
            )
            self.assertFalse(
                torch.allclose(after[key][base_vocab_size:], original[base_vocab_size:])
            )


class PreTokenizedInputTest(unittest.TestCase):
    """A pre-tokenized prompt slot reaches training but not inference."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()

    def _model(self):
        return create_genrec_test_model(
            self.test_dir,
            feature_configs=[
                feature_pb2.FeatureConfig(
                    sequence_id_feature=feature_pb2.IdFeature(
                        feature_name="prompt_ids",
                        expression="user:prompt_ids",
                        sequence_length=8,
                    )
                )
            ],
            prompt="History : {{prompt_ids}} . Predict :",
            slots=[
                PromptSlot(
                    name="prompt_ids",
                    feature_names=["prompt_ids"],
                    input_type="TOKEN_IDS",
                )
            ],
        )

    def test_inference_is_refused(self) -> None:
        model, _ = self._model()
        with self.assertRaisesRegex(ValueError, "pre-tokenized prompt inference"):
            model.set_is_inference(True)
        # training and evaluation still construct and run with the flag off
        model.set_is_inference(False)
        self.assertFalse(model.is_inference)

    def test_front_end_export_is_refused(self) -> None:
        model, _ = self._model()
        with self.assertRaisesRegex(ValueError, "pre-tokenized prompt export"):
            GenRecFrontEnd(model)


class FeatureResponseTrainingTest(unittest.TestCase):
    """Five CPT tasks share one feature-driven response and train together."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()

    def _model(self):
        tok_path = os.path.join(self.test_dir, "tok.json")

        def _tokenize(name: str) -> feature_pb2.FeatureConfig:
            return feature_pb2.FeatureConfig(
                tokenize_feature=feature_pb2.TokenizeFeature(
                    feature_name=name,
                    expression=f"user:{name}",
                    tokens_as_sequence=True,
                    sequence_length=8,
                    vocab_file=tok_path,
                )
            )

        model, compiled = create_genrec_test_model(
            self.test_dir,
            feature_configs=[
                _tokenize("prefix_text"),
                feature_pb2.FeatureConfig(
                    sequence_feature=feature_pb2.SequenceFeature(
                        sequence_name="hist",
                        sequence_length=4,
                        sequence_delim=";",
                        features=[
                            feature_pb2.SeqFeatureConfig(
                                id_feature=feature_pb2.IdFeature(
                                    feature_name="sid",
                                    expression="item:sid_codes",
                                    separator=",",
                                    value_dim=3,
                                    num_buckets=12,
                                )
                            )
                        ],
                    )
                ),
                _tokenize("suffix_text"),
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="answer_sid",
                        expression="user:answer_sid",
                        separator=",",
                        value_dim=3,
                        num_buckets=12,
                    )
                ),
                _tokenize("answer_text"),
            ],
            prompt="{{prefix_text}}{{hist__sid}}{{suffix_text}}",
            response="{{answer_sid}}{{answer_text}}",
        )
        init_parameters(model, device=torch.device("cpu"))
        return model, compiled

    def _batch(self, compiled):
        a, b, c = [1, 6, 11], [2, 7, 8], [0, 4, 10]
        history = [[*a], [*b]] * 3
        parsed = {
            "prefix_text.values": torch.tensor([0, 1, 0, 0, 3], dtype=torch.int64),
            "prefix_text.lengths": torch.tensor([2, 0, 1, 0, 2], dtype=torch.int64),
            "hist__sid.values": torch.tensor(
                [code for item in history for code in item], dtype=torch.int64
            ),
            "hist__sid.lengths": torch.tensor([0, 2, 2, 2, 0], dtype=torch.int64),
            "hist__sid.key_lengths": torch.tensor([3] * 6, dtype=torch.int32),
            "suffix_text.values": torch.tensor([2, 0, 3, 0, 1, 2], dtype=torch.int64),
            "suffix_text.lengths": torch.tensor([0, 0, 2, 2, 2], dtype=torch.int64),
            "answer_sid.values": torch.tensor([*a, *b, *c], dtype=torch.int64),
            "answer_sid.lengths": torch.tensor([3, 0, 3, 0, 3], dtype=torch.int64),
            "answer_text.values": torch.tensor([0, 0, 3], dtype=torch.int64),
            "answer_text.lengths": torch.tensor([0, 1, 0, 2, 0], dtype=torch.int64),
        }
        validate_response_tokens(parsed, compiled.prompt_plan, compiled.sid_space)
        batch = Batch()
        batch.additional_infos.update(
            PromptAssembler(compiled.prompt_plan, compiled.sid_space)(parsed)
        )
        return batch

    def test_five_tasks_forward_and_backward(self) -> None:
        model, compiled = self._model()
        batch = self._batch(compiled)

        self.assertEqual(
            batch.additional_infos[RESPONSE_LENGTHS].tolist(), [3, 1, 3, 2, 3]
        )
        predicts = model.predict(batch)
        self.assertEqual(set(predicts), {"logits", "labels"})
        self.assertEqual(predicts["labels"].numel(), 12)
        loss = model.loss(predicts, batch)["ce_loss"]
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(
            any(parameter.grad is not None for parameter in model.lm.parameters())
        )

    def test_feature_response_refuses_inference(self) -> None:
        model, _ = self._model()
        with self.assertRaisesRegex(ValueError, "token response inference"):
            model.set_is_inference(True)


if __name__ == "__main__":
    unittest.main()
