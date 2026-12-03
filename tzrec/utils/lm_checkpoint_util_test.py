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
from torch import nn
from torch.distributed.checkpoint import save
from torchrec.optim.keyed import CombinedOptimizer, KeyedOptimizerWrapper

from tzrec.optim.optimizer import TZRecOptimizer
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig
from tzrec.utils import lm_checkpoint_util
from tzrec.utils.lm_checkpoint_util import CrossBackendLMRestore, LMCheckpoint
from tzrec.utils.test_util import create_tiny_causal_lm, make_test_dir


class LMCheckpointUtilTest(unittest.TestCase):
    """CPU unit tests for LMCheckpoint and CrossBackendLMRestore planning."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, self.test_dir, True)
        self.lm = create_tiny_causal_lm(64, tie_word_embeddings=True)

    def test_detect_dcp_lm_backend(self) -> None:
        hf_keys = {"model.lm." + k for k in self.lm.state_dict()}
        cases = [
            (hf_keys, GenRecModelConfig.HUGGING_FACE),
            # DenseEMA omits tied lm_head.weight.
            (hf_keys - {"model.lm.lm_head.weight"}, GenRecModelConfig.HUGGING_FACE),
            (
                {
                    "model.lm.embedding.word_embeddings.weight",
                    "model.lm.decoder.final_layernorm.weight",
                    "model.embedding_group.table.weight",
                },
                GenRecModelConfig.MEGATRON_CORE,
            ),
            ({"model.embedding_group.table.weight"}, None),
            (
                {
                    "model.lm.embedding.word_embeddings.weight",
                    "other.lm.decoder.final_layernorm.weight",
                },
                None,
            ),
        ]
        with mock.patch.object(lm_checkpoint_util, "_storage_setup") as storage_setup:
            metadata = storage_setup.return_value.read_metadata.return_value
            for keys, expected in cases:
                with self.subTest(keys=keys):
                    metadata.state_dict_metadata = dict.fromkeys(keys)
                    self.assertEqual(
                        LMCheckpoint("unused", self.lm.config).backend, expected
                    )

    def test_load_hf_handles_dense_ema_without_tied_head(self) -> None:
        wrapped = nn.ModuleDict({"model": nn.ModuleDict({"lm": self.lm})})
        ema_dir = os.path.join(self.test_dir, "dense_ema")
        # named_parameters() deduplicates tied lm_head.weight just like DenseEMA.
        save(dict(wrapped.named_parameters()), checkpoint_id=ema_dir)
        loaded = LMCheckpoint(ema_dir, self.lm.config).load_hf()
        self.assertNotIn("lm_head.weight", loaded)
        self.assertIn("model.embed_tokens.weight", loaded)
        torch.testing.assert_close(
            loaded, dict(self.lm.named_parameters()), atol=0, rtol=0
        )

    def test_same_backend_plan_skips_meta_model_and_falls_back_when_ema_missing(
        self,
    ) -> None:
        inner = nn.Module()
        inner.lm = self.lm
        ops = SimpleNamespace(
            backend=GenRecModelConfig.HUGGING_FACE, hf_config=lambda m: m.config
        )
        inner.cross_backend_restore_target = (ops, self.lm)
        wrapped = nn.ModuleDict({"model": inner})

        hf_keys = {"model.lm.model.embed_tokens.weight": None}
        mcore_keys = {
            "model.lm.embedding.word_embeddings.weight": None,
            "model.lm.decoder.final_layernorm.weight": None,
        }
        with (
            mock.patch.object(lm_checkpoint_util, "_read_metadata") as read_meta,
            mock.patch.object(lm_checkpoint_util, "LMCheckpoint") as lm_ckpt_cls,
        ):
            # Same-backend restore returns None without constructing LMCheckpoint.
            read_meta.return_value = hf_keys
            self.assertIsNone(
                CrossBackendLMRestore.plan(wrapped, "model_dir", "missing_ema", True)
            )
            lm_ckpt_cls.assert_not_called()

            # Cross-backend with missing dense_ema/ falls back to model_dir.
            read_meta.return_value = mcore_keys
            plan = CrossBackendLMRestore.plan(
                wrapped, "model_dir", os.path.join(self.test_dir, "no_ema"), True
            )
            self.assertIsNotNone(plan)
            lm_ckpt_cls.assert_called_once_with("model_dir", self.lm.config)

    def test_reset_lm_optimizer_state_preserves_other_parameters(self) -> None:
        params = {
            name: nn.Parameter(torch.ones(2)) for name in ("lm", "projection", "sparse")
        }
        dense = KeyedOptimizerWrapper(
            {k: params[k] for k in ("lm", "projection")}, torch.optim.Adam
        )
        sparse = KeyedOptimizerWrapper(
            {"sparse": params["sparse"]}, torch.optim.Adagrad
        )
        optimizer = TZRecOptimizer(
            CombinedOptimizer([CombinedOptimizer([dense]), sparse])
        )
        for parameter in params.values():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        before = {
            name: opt.state[p]["step"].clone()
            for name, opt, p in (
                ("projection", dense, params["projection"]),
                ("sparse", sparse, params["sparse"]),
            )
        }

        lm_checkpoint_util._reset_lm_optimizer_state(optimizer, {params["lm"]})
        self.assertNotIn(params["lm"], dense.state)
        torch.testing.assert_close(
            dense.state[params["projection"]]["step"], before["projection"]
        )
        torch.testing.assert_close(
            sparse.state[params["sparse"]]["step"], before["sparse"]
        )
        optimizer.step()
        self.assertEqual(dense.state[params["lm"]]["step"].item(), 1)
        self.assertEqual(dense.state[params["projection"]]["step"].item(), 2)

    def test_is_mcore_checkpoint(self) -> None:
        self.assertFalse(
            lm_checkpoint_util.is_mcore_checkpoint(
                os.path.join(self.test_dir, "missing")
            )
        )
        model_dir = os.path.join(self.test_dir, "model")
        os.makedirs(model_dir, exist_ok=True)
        with mock.patch.object(lm_checkpoint_util, "_read_metadata") as read_meta:
            read_meta.return_value = {
                "model.lm.embedding.word_embeddings.weight": None,
                "model.lm.decoder.final_layernorm.weight": None,
            }
            self.assertTrue(lm_checkpoint_util.is_mcore_checkpoint(self.test_dir))
            read_meta.return_value = {"model.lm.model.embed_tokens.weight": None}
            self.assertFalse(lm_checkpoint_util.is_mcore_checkpoint(self.test_dir))


if __name__ == "__main__":
    unittest.main()
