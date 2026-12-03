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
import shutil
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from parameterized import parameterized
from torch import nn

from tzrec.modules.mcore_backbone import MCoreBackbone, _build_hf_rotary_embedding
from tzrec.utils.test_util import (
    create_tiny_causal_lm,
    flash_attn_unavailable,
    init_single_rank_nccl_pg,
    make_test_dir,
    mark_ci_scope,
    mcore_unavailable,
    nv_gpu_unavailable,
    parameterized_name_func,
)


class MCoreBackboneCpuTest(unittest.TestCase):
    """CPU unit tests for MCore kernel guard, rotary builder, and export helper."""

    def test_rejects_unsupported_attn_kernel(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "flash_attention_2 or flash_attention_3"
        ):
            MCoreBackbone("unused", target_vocab_size=64, attn_kernel="sdpa")

    def test_build_hf_rotary_embedding_matches_hf_models(self) -> None:
        for model_type in ("qwen2", "qwen3"):
            lm = create_tiny_causal_lm(64, model_type=model_type)
            self.assertEqual(
                type(_build_hf_rotary_embedding(lm.config)), type(lm.model.rotary_emb)
            )

    def test_export_hf_from_loader_filters_extra_state_and_assigns(self) -> None:
        cfg = create_tiny_causal_lm(64).config
        stub = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, device="meta")
        expected = torch.randn(cfg.vocab_size, cfg.hidden_size)
        seen_shapes = {}

        def _fake_init(self_obj, **kwargs) -> None:
            self.assertTrue(kwargs.get("for_export_meta"))
            self_obj._tie_word_embeddings = False
            self_obj.model = stub
            self_obj.bridge = SimpleNamespace(
                export_hf_weights=lambda models, **_: iter(
                    {"w": models[0].weight}.items()
                )
            )

        with (
            mock.patch(
                "tzrec.modules.mcore_backbone.dist.is_initialized", return_value=False
            ),
            mock.patch("tzrec.modules.mcore_backbone.dist.init_process_group") as init,
            mock.patch.object(
                stub,
                "state_dict",
                return_value={"weight": stub.weight, "decoder.0._extra_state": None},
            ),
            mock.patch.object(MCoreBackbone, "__init__", _fake_init),
        ):
            exported = MCoreBackbone.export_hf_from_loader(
                hf_config=cfg,
                load_state=lambda s: seen_shapes.update(s) or {"weight": expected},
            )

        init.assert_called_once()
        self.assertEqual(seen_shapes, {"weight": (cfg.vocab_size, cfg.hidden_size)})
        torch.testing.assert_close(exported["w"], expected, atol=0, rtol=0)

    def test_export_hf_from_loader_rebinds_tied_output_layer(self) -> None:
        cfg = create_tiny_causal_lm(64, tie_word_embeddings=True).config
        stub = nn.Module()
        stub.embedding = nn.Module()
        stub.embedding.word_embeddings = nn.Embedding(
            cfg.vocab_size, cfg.hidden_size, device="meta"
        )
        stub.output_layer = nn.Linear(
            cfg.hidden_size, cfg.vocab_size, bias=False, device="meta"
        )
        expected = torch.randn(cfg.vocab_size, cfg.hidden_size)
        seen_shapes = {}

        def _fake_init(self_obj, **kwargs) -> None:
            self_obj._tie_word_embeddings = True
            self_obj.model = stub
            self_obj.bridge = SimpleNamespace(
                export_hf_weights=lambda models, **_: iter(
                    {
                        "embed": models[0].embedding.word_embeddings.weight,
                        "head": models[0].output_layer.weight,
                    }.items()
                )
            )

        with (
            mock.patch(
                "tzrec.modules.mcore_backbone.dist.is_initialized", return_value=True
            ),
            mock.patch.object(MCoreBackbone, "__init__", _fake_init),
        ):
            exported = MCoreBackbone.export_hf_from_loader(
                hf_config=cfg,
                load_state=lambda s: (
                    seen_shapes.update(s)
                    or {"embedding.word_embeddings.weight": expected}
                ),
            )

        self.assertEqual(
            seen_shapes,
            {"embedding.word_embeddings.weight": (cfg.vocab_size, cfg.hidden_size)},
        )
        self.assertIs(exported["head"], exported["embed"])
        torch.testing.assert_close(exported["head"], expected, atol=0, rtol=0)


@unittest.skipIf(*nv_gpu_unavailable)
@unittest.skipIf(*flash_attn_unavailable)
@unittest.skipIf(*mcore_unavailable)
@mark_ci_scope("gpu")
class MCoreBackboneGpuTest(unittest.TestCase):
    """GPU tests for MCoreBackbone pretrained loading, forward, and HF weight bridge."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, self.test_dir, True)
        init_single_rank_nccl_pg(self, self.test_dir)

    @parameterized.expand([["qwen2"], ["qwen3"]], name_func=parameterized_name_func)
    def test_load_pretrained_update_and_hf_round_trip(self, model_type: str) -> None:
        source = os.path.join(self.test_dir, f"hf_{model_type}")
        create_tiny_causal_lm(64, model_type=model_type).save_pretrained(source)

        backbone = MCoreBackbone(source, target_vocab_size=80)
        backbone.load_hf_pretrained(source, target_vocab_size=80)
        backbone.model = backbone.model.cuda().train()

        device = torch.device("cuda")
        ids = torch.tensor([1, 5, 70, 2, 7, 12, 71, 79], device=device)
        pos = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4], device=device)
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device=device)

        def _forward(b: MCoreBackbone) -> torch.Tensor:
            return b.lm_head(b.forward_decoder(b.input_embeddings()(ids), pos, cu, 5))

        opt = torch.optim.Adam(backbone.model.parameters(), lr=1e-3)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = _forward(backbone).float().square().mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        opt.step()

        exported = backbone.export_hf_weights()
        self.assertTrue(
            all(
                v.dtype == torch.float32 and v.device.type == "cpu"
                for v in exported.values()
            )
        )

        restored = MCoreBackbone(source, target_vocab_size=80)
        restored.load_hf_state_dict(exported)
        restored.model = restored.model.cuda().eval()
        backbone.model.eval()
        for key, param in backbone.model.named_parameters():
            torch.testing.assert_close(
                param, restored.model.get_parameter(key), atol=0, rtol=0
            )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            torch.testing.assert_close(
                _forward(backbone), _forward(restored), atol=0, rtol=0
            )


if __name__ == "__main__":
    unittest.main()
