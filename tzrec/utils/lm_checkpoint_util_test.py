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
from tzrec.utils import checkpoint_util, lm_checkpoint_util
from tzrec.utils.lm_checkpoint_util import (
    CrossBackendLMRestorer,
    LMCheckpointReader,
    detect_lm_backend,
)
from tzrec.utils.test_util import create_tiny_causal_lm, make_test_dir


class LMCheckpointUtilTest(unittest.TestCase):
    """LM checkpoint detection, conversion and optimizer handling."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, self.test_dir, True)
        self.lm = create_tiny_causal_lm(64, tie_word_embeddings=True)
        self.model = nn.ModuleDict({"lm": self.lm})
        self.adapter = SimpleNamespace(backend=GenRecModelConfig.HUGGING_FACE)
        self.model.cross_backend_restore_target = self.adapter, self.lm

    def test_detect_dcp_lm_backend(self) -> None:
        hf = self.model.state_dict()
        mcore = {
            "lm.embedding.word_embeddings.weight": None,
            "lm.decoder.final_layernorm.weight": None,
        }
        self.assertEqual(detect_lm_backend(hf), GenRecModelConfig.HUGGING_FACE)
        self.assertEqual(detect_lm_backend(mcore), GenRecModelConfig.MEGATRON_CORE)
        self.assertIsNone(detect_lm_backend({**hf, **mcore}))
        self.assertIsNone(detect_lm_backend({"other.weight": None}))

    def test_load_hf_handles_dense_ema_without_tied_head(self) -> None:
        wrapped = nn.ModuleDict({"model": nn.ModuleDict({"lm": self.lm})})
        ema_dir = os.path.join(self.test_dir, "dense_ema")
        # named_parameters() deduplicates tied lm_head.weight just like DenseEMA.
        save(dict(wrapped.named_parameters()), checkpoint_id=ema_dir)
        loaded = LMCheckpointReader(ema_dir).load_hf(self.lm.config)
        self.assertNotIn("lm_head.weight", loaded)
        self.assertIn("model.embed_tokens.weight", loaded)
        torch.testing.assert_close(
            loaded, dict(self.lm.named_parameters()), atol=0, rtol=0
        )

    def test_partial_restore_and_unknown_lm(self) -> None:
        with mock.patch.object(lm_checkpoint_util, "_read_metadata") as read:
            read.return_value = {"projection.weight": None}
            create = CrossBackendLMRestorer.create_if_needed
            self.assertIsNone(create(self.model, "model", "", False, {}))
            read.return_value = {"lm.model.embed_tokens.weight": None}
            self.assertIsNone(create(self.model, "model", "", False, {}))
            read.return_value = {"lm.old.weight": None}
            remap = {"lm.model.embed_tokens.weight": "lm.old.weight"}
            self.assertIsNone(create(self.model, "model", "", False, remap))
            with self.assertRaisesRegex(RuntimeError, "Unknown LM backend"):
                create(self.model, "model", "", False, {})

    def test_cross_backend_scopes_keys_and_reuses_metadata(self) -> None:
        keys = {
            "lm.embedding.word_embeddings.weight": None,
            "lm.decoder.final_layernorm.weight": None,
            "other.lm.embedding.word_embeddings.weight": None,
        }
        with mock.patch.object(
            lm_checkpoint_util, "_read_metadata", return_value=keys
        ) as read:
            create = CrossBackendLMRestorer.create_if_needed
            restorer = create(self.model, "model", "missing_ema", True, {"proj": "old"})
            self.assertIsNotNone(restorer)
            read.assert_called_once_with("model")
            with self.assertRaisesRegex(ValueError, "LM key remapping"):
                create(self.model, "model", "", False, {"lm.x": "old"})

    def test_cross_backend_rejects_pending_gradients(self) -> None:
        dense = KeyedOptimizerWrapper(
            dict(self.model.named_parameters()), torch.optim.Adam
        )
        optimizer = TZRecOptimizer(dense, gradient_accumulation_steps=2)
        next(self.lm.parameters()).sum().backward()
        optimizer.step()
        with mock.patch.object(checkpoint_util, "has_dynamicemb", False):
            checkpoint_util.save_model(self.test_dir, self.model, optimizer)
        self.adapter.backend = GenRecModelConfig.MEGATRON_CORE
        with (
            mock.patch.object(CrossBackendLMRestorer, "restore_lm"),
            self.assertRaisesRegex(ValueError, "pending gradients"),
        ):
            checkpoint_util.restore_model(self.test_dir, self.model, optimizer)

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
