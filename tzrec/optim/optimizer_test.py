# Copyright (c) 2025, Alibaba Group;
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

import torch
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import (
    ComputeDevice,
    EmbeddingLocation,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    SplitTableBatchedEmbeddingBagsCodegen,
)
from parameterized import param, parameterized
from torch.distributed.checkpoint import load, save
from torchrec.optim import KeyedOptimizerWrapper

from tzrec.optim.optimizer import TZRecOptimizer, set_sparse_init_accumulator_value
from tzrec.utils.test_util import make_test_dir, parameterized_name_func


class TZRecOptimizerTest(unittest.TestCase):
    def test_optimizer(self):
        param_1 = torch.tensor([1.0, 2.0], requires_grad=True)
        keyed_optimizer = KeyedOptimizerWrapper(
            {"param_1": param_1}, lambda params: torch.optim.SGD(params, lr=0.001)
        )
        optimizer = TZRecOptimizer(keyed_optimizer)
        param_1.grad = torch.tensor([1.0, 2.0])
        optimizer.zero_grad()
        self.assertEqual(param_1.grad, None)
        param_1.grad = torch.tensor([1.0, 2.0])
        optimizer.step()
        torch.testing.assert_close(param_1, torch.tensor([0.9990, 1.9980]))

    def test_optimizer_with_ga(self):
        param_1 = torch.tensor([1.0, 2.0], requires_grad=True)
        keyed_optimizer = KeyedOptimizerWrapper(
            {"param_1": param_1}, lambda params: torch.optim.SGD(params, lr=0.001)
        )
        optimizer = TZRecOptimizer(keyed_optimizer, gradient_accumulation_steps=2)
        param_1.grad = torch.tensor([1.0, 2.0])
        optimizer.zero_grad()
        self.assertEqual(param_1.grad, None)

        param_1.grad = torch.tensor([1.0, 2.0])
        optimizer.step()  # do not update
        torch.testing.assert_close(param_1, torch.tensor([1.0, 2.0]))
        optimizer.zero_grad()  # do not zero_grad
        torch.testing.assert_close(param_1.grad, torch.tensor([1.0, 2.0]))

        param_1.grad += torch.tensor([1.0, 2.0])
        optimizer.step()
        torch.testing.assert_close(param_1, torch.tensor([0.9980, 1.9960]))
        optimizer.zero_grad()
        torch.testing.assert_close(param_1.grad, None)

    @parameterized.expand(
        [("first", 1), ("later", 3), ("boundary", 4)], name_func=parameterized_name_func
    )
    def test_resume_accumulation(self, name, stop):
        def build(weight):
            param = torch.nn.Parameter(weight.clone())
            inner = KeyedOptimizerWrapper(
                {"weight": param}, lambda ps: torch.optim.AdamW(ps, lr=0.02)
            )
            scaler = torch.amp.GradScaler("cpu", init_scale=4.0, growth_interval=1)
            return (
                param,
                TZRecOptimizer(
                    inner,
                    scaler,
                    gradient_accumulation_steps=2,
                    dense_optimizers=(inner,),
                ),
                scaler,
            )

        def train(param, optimizer, scaler, start, end):
            for i in range(start, end):
                optimizer.zero_grad()
                scaler.scale((param * (i + 1)).sum() / 2).backward()
                optimizer.step()

        root = make_test_dir()
        self.addCleanup(shutil.rmtree, root)
        path = os.path.join(root, "optimizer")
        param, optimizer, scaler = build(torch.ones(1))
        train(param, optimizer, scaler, 0, stop)
        save(optimizer.state_dict(), checkpoint_id=path, no_dist=True)
        resumed, opt, new_scaler = build(param.detach())
        state = opt.state_dict_for_load(path)
        load(state, checkpoint_id=path, no_dist=True)
        opt.load_state_dict(state)
        train(param, optimizer, scaler, stop, 6)
        train(resumed, opt, new_scaler, stop, 6)
        torch.testing.assert_close(resumed, param, rtol=0, atol=0)
        self.assertEqual(new_scaler.state_dict(), scaler.state_dict())


class SparseInitAccumulatorValueTest(unittest.TestCase):
    """The apply_split_helper patch that fills FBGEMM's accumulator state."""

    _NUM_EMBEDDINGS = 16
    _EMBEDDING_DIM = 8

    def tearDown(self):
        set_sparse_init_accumulator_value(0.0)

    def _build_tbe(self, optimizer, value, prefix="momentum1"):
        set_sparse_init_accumulator_value(value, prefix)
        return SplitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                (
                    self._NUM_EMBEDDINGS,
                    self._EMBEDDING_DIM,
                    EmbeddingLocation.HOST,
                    ComputeDevice.CPU,
                )
            ],
            optimizer=optimizer,
            learning_rate=0.01,
        )

    @parameterized.expand(
        [
            param(
                "adagrad",
                optimizer=EmbOptimType.EXACT_ADAGRAD,
                # adagrad keeps one accumulator per embedding element.
                state_numel=_NUM_EMBEDDINGS * _EMBEDDING_DIM,
            ),
            param(
                "rowwise_adagrad",
                optimizer=EmbOptimType.EXACT_ROWWISE_ADAGRAD,
                state_numel=_NUM_EMBEDDINGS,
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_momentum1_init_value(self, name, optimizer, state_numel):
        emb = self._build_tbe(optimizer, 0.1)
        self.assertEqual(emb.momentum1_host.numel(), state_numel)
        torch.testing.assert_close(emb.momentum1_host, torch.full((state_numel,), 0.1))
        # Only momentum1 is filled, the embedding weights keep their own init.
        torch.testing.assert_close(
            emb.weights_host.detach(),
            torch.zeros(self._NUM_EMBEDDINGS * self._EMBEDDING_DIM),
        )

        emb = self._build_tbe(optimizer, 0.0)
        torch.testing.assert_close(emb.momentum1_host, torch.zeros(state_numel))

    @unittest.skipUnless(
        hasattr(EmbOptimType, "FTRL"), "fbgemm_gpu has no FTRL embedding kernel."
    )
    def test_ftrl_momentum2_init_value(self):
        state_numel = self._NUM_EMBEDDINGS * self._EMBEDDING_DIM
        emb = self._build_tbe(EmbOptimType.FTRL, 0.1, "momentum2")
        # FTRL keeps its accumulator in momentum2; momentum1 is `linear`.
        torch.testing.assert_close(emb.momentum2_host, torch.full((state_numel,), 0.1))
        torch.testing.assert_close(emb.momentum1_host, torch.zeros(state_numel))


if __name__ == "__main__":
    unittest.main()
