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
from unittest import mock

import torch
from parameterized import parameterized
from safetensors.torch import save_file
from torch import nn
from transformers import AutoModelForCausalLM

from tzrec.modules.genrec.backbone import mcore as mcore_backbone
from tzrec.modules.genrec.backbone.mcore import (
    MCoreBackboneOps,
    _build_hf_rotary_embedding,
    packed_rotary_angles,
)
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
    """CPU unit tests for MCore config guards, RoPE alignment, and meta export."""

    def test_rejects_unsupported_attn_kernel_and_fa3_dropout(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "flash_attention_2 or flash_attention_3"
        ):
            MCoreBackboneOps(torch.float32, attn_kernel="sdpa")

        cfg = create_tiny_causal_lm(64).config
        cfg.attention_dropout = 0.1
        with self.assertRaisesRegex(ValueError, "attention_dropout=0"):
            mcore_backbone.build_mcore_model(
                cfg, target_vocab_size=64, attn_kernel="flash_attention_3"
            )

    @parameterized.expand(
        [["default"], ["dynamic"], ["yarn"]], name_func=parameterized_name_func
    )
    def test_packed_rotary_angles_match_hf(self, rope_type: str) -> None:
        lm = create_tiny_causal_lm(64)
        config = lm.config
        config.max_position_embeddings = 4
        config.rope_parameters = {
            **config.rope_parameters,
            "rope_type": rope_type,
            "factor": 4.0,
            "original_max_position_embeddings": 4,
        }
        rotary = _build_hf_rotary_embedding(config)
        reference = type(lm.model.rotary_emb)(config)
        # Shared targets restart positions; dynamic RoPE also resets on short inputs.
        for positions in (torch.tensor([0, 1, 2, 0, 1, 2, 3, 4, 5]), torch.arange(2)):
            x = torch.zeros(len(positions), config.hidden_size)
            angles = packed_rotary_angles(rotary, x, positions)[:, 0, 0]
            cos, sin = reference(x, positions.unsqueeze(0))
            torch.testing.assert_close(angles.cos() * rotary.attention_scaling, cos[0])
            torch.testing.assert_close(angles.sin() * rotary.attention_scaling, sin[0])

    def test_export_hf_from_loader(self) -> None:
        cfg = create_tiny_causal_lm(64, tie_word_embeddings=True).config
        stub = nn.Module()
        stub.hf_config = cfg
        stub.embedding = nn.Module()
        stub.embedding.word_embeddings = nn.Embedding(
            cfg.vocab_size, cfg.hidden_size, device="meta"
        )
        stub.output_layer = nn.Linear(
            cfg.hidden_size, cfg.vocab_size, bias=False, device="meta"
        )
        expected = torch.randn(cfg.vocab_size, cfg.hidden_size)
        load_state = mock.Mock(
            return_value={"embedding.word_embeddings.weight": expected}
        )

        with (
            mock.patch.object(
                mcore_backbone.dist, "is_initialized", return_value=False
            ),
            mock.patch.object(mcore_backbone.dist, "init_process_group") as init,
            mock.patch.object(
                stub,
                "state_dict",
                return_value={**stub.state_dict(), "decoder._extra_state": None},
            ),
            mock.patch.object(
                mcore_backbone, "build_mcore_model", return_value=stub
            ) as build,
            mock.patch.object(
                mcore_backbone,
                "export_hf_weights",
                side_effect=lambda model: {
                    "embed": model.embedding.word_embeddings.weight,
                    "head": model.output_layer.weight,
                },
            ),
        ):
            exported = mcore_backbone.export_hf_from_loader(
                hf_config=cfg,
                load_state=load_state,
            )

        init.assert_called_once()
        self.assertTrue(build.call_args.kwargs["for_export_meta"])
        load_state.assert_called_once_with(
            {"embedding.word_embeddings.weight": (cfg.vocab_size, cfg.hidden_size)},
        )
        self.assertIs(exported["head"], exported["embed"])
        torch.testing.assert_close(exported["head"], expected, atol=0, rtol=0)


@unittest.skipIf(*nv_gpu_unavailable)
@unittest.skipIf(*flash_attn_unavailable)
@unittest.skipIf(*mcore_unavailable)
@mark_ci_scope("gpu")
class MCoreBackboneGpuTest(unittest.TestCase):
    """GPU tests for native MCore loading, forward, and HF weight conversion."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, self.test_dir, True)
        init_single_rank_nccl_pg(self, self.test_dir)

    def test_load_pretrained_update_and_hf_round_trip(self) -> None:
        from megatron.core.transformer.transformer_config import TransformerConfig

        source = os.path.join(self.test_dir, "hf_weights")
        create_tiny_causal_lm(64, model_type="qwen3").save_pretrained(source)

        ops = MCoreBackboneOps(torch.float32, attn_kernel="flash_attention_2")
        backbone = ops.build(source, target_vocab_size=80)
        self.assertIsInstance(backbone.config, TransformerConfig)
        self.assertEqual(ops.hf_config(backbone).vocab_size, 80)
        ops.load_pretrained(backbone, source)
        backbone = backbone.cuda().train()

        device = torch.device("cuda")
        ids = torch.tensor([1, 5, 70, 2, 7, 12, 71, 79], device=device)
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device=device)
        keep = torch.arange(ids.numel(), device=device)

        def _forward(model: nn.Module) -> torch.Tensor:
            return ops.causal_logits(
                model, ops.input_embeddings(model)(ids), cu, 5, keep
            )

        opt = torch.optim.Adam(backbone.parameters(), lr=1e-3)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = _forward(backbone).float().square().mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        opt.step()

        exported = mcore_backbone.export_hf_weights(backbone)
        self.assertTrue(
            all(
                v.dtype == torch.float32 and v.device.type == "cpu"
                for v in exported.values()
            )
        )

        export_dir = os.path.join(self.test_dir, "hf_export")
        ops.hf_config(backbone).save_pretrained(export_dir)
        save_file(
            {k: v.contiguous() for k, v in exported.items()},
            os.path.join(export_dir, "model.safetensors"),
            metadata={"format": "pt"},
        )
        hf_model, loading_info = AutoModelForCausalLM.from_pretrained(
            export_dir,
            attn_implementation="eager",
            torch_dtype=torch.float32,
            output_loading_info=True,
        )
        self.assertFalse(loading_info["missing_keys"])
        self.assertFalse(loading_info["unexpected_keys"])
        torch.testing.assert_close(hf_model.state_dict(), exported, atol=0, rtol=0)

        restored = ops.build(source, target_vocab_size=80)
        ops.load_hf_state(restored, exported)
        restored = restored.cuda().eval()
        backbone.eval()
        for key, param in backbone.named_parameters():
            torch.testing.assert_close(
                param, restored.get_parameter(key), atol=0, rtol=0
            )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            torch.testing.assert_close(
                _forward(backbone), _forward(restored), atol=0, rtol=0
            )


if __name__ == "__main__":
    unittest.main()
