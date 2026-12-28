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
from unittest import mock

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
from torch.distributed.checkpoint import save
from torchrec.optim import KeyedOptimizerWrapper

from tzrec.optim.ema import DenseEMA
from tzrec.optim.optimizer import TZRecOptimizer, set_sparse_init_accumulator_value
from tzrec.utils import checkpoint_util
from tzrec.utils.test_util import make_test_dir, mark_ci_scope, parameterized_name_func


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

    @staticmethod
    def _build(steps=2, amp=True, width=1):
        model = torch.nn.Linear(width, 1, bias=False)
        inner = KeyedOptimizerWrapper(
            dict(model.named_parameters()),
            lambda ps: torch.optim.AdamW(ps, lr=0.02),
        )
        scaler = torch.amp.GradScaler(
            "cpu", enabled=amp, init_scale=4.0, growth_interval=1
        )
        optimizer = TZRecOptimizer(
            inner,
            scaler if amp else None,
            gradient_accumulation_steps=steps,
            dense_optimizers=(inner,),
        )
        return model, optimizer, scaler

    @staticmethod
    def _train(model, optimizer, scaler, start, end):
        for i in range(start, end):
            optimizer.zero_grad()
            loss = model(torch.tensor([[float(i + 1)]])).sum()
            scaler.scale(
                loss / max(1, optimizer._gradient_accumulation_steps)
            ).backward()
            optimizer.step()

    @parameterized.expand(
        [("first", 1), ("later", 3), ("boundary", 4)], name_func=parameterized_name_func
    )
    def test_resume_accumulation(self, name, stop):
        root = make_test_dir()
        self.addCleanup(shutil.rmtree, root)
        model, optimizer, scaler = self._build()
        self._train(model, optimizer, scaler, 0, stop)
        resumed, opt, new_scaler = self._build()
        with mock.patch.object(checkpoint_util, "has_dynamicemb", False):
            checkpoint_util.save_model(root, model, optimizer)
            checkpoint_util.restore_model(root, resumed, opt)
        self._train(model, optimizer, scaler, stop, 6)
        self._train(resumed, opt, new_scaler, stop, 6)
        torch.testing.assert_close(resumed.weight, model.weight, rtol=0, atol=0)
        self.assertEqual(new_scaler.state_dict(), scaler.state_dict())

    @parameterized.expand(
        [
            ("change_steps", 4, True, True),
            ("disable_accumulation", 0, True, True),
            ("enable_scaler", 2, False, True),
            ("disable_scaler", 2, True, False),
        ],
        name_func=parameterized_name_func,
    )
    def test_resume_settings_change(self, name, steps, source_amp, target_amp):
        root = make_test_dir()
        self.addCleanup(shutil.rmtree, root)
        model, optimizer, scaler = self._build(amp=source_amp)
        with mock.patch.object(checkpoint_util, "has_dynamicemb", False):
            self._train(model, optimizer, scaler, 0, 1)
            checkpoint_util.save_model(root, model, optimizer)
            resumed, opt, _ = self._build(steps, target_amp)
            with self.assertRaisesRegex(ValueError, "pending gradients"):
                checkpoint_util.restore_model(root, resumed, opt)

            self._train(model, optimizer, scaler, 1, 2)
            checkpoint_util.save_model(root, model, optimizer)
            resumed, opt, _ = self._build(steps, target_amp)
            checkpoint_util.restore_model(root, resumed, opt)
            self.assertEqual(opt._step, 0)
            self.assertIsNone(resumed.weight.grad)

    def test_resume_legacy_optimizer(self):
        root = make_test_dir()
        self.addCleanup(shutil.rmtree, root)
        model, optimizer, scaler = self._build(steps=1, amp=False)
        self._train(model, optimizer, scaler, 0, 1)
        resumed, opt, new_scaler = self._build()
        initial_scale = new_scaler.state_dict()
        with mock.patch.object(checkpoint_util, "has_dynamicemb", False):
            checkpoint_util.save_model(root, model, optimizer._optimizer)
            checkpoint_util.restore_model(root, resumed, opt)
        torch.testing.assert_close(
            opt.state[resumed.weight], optimizer.state[model.weight]
        )
        self.assertEqual(opt._step, 0)
        self.assertIsNone(resumed.weight.grad)
        self.assertEqual(new_scaler.state_dict(), initial_scale)

    @parameterized.expand(
        [
            ("larger_target", (1, 1), "weight"),
            ("smaller_target", (1, 3), "weight"),
            ("renamed", (2, 1), "old.weight"),
            ("non_tensor", None, "weight"),
        ],
        name_func=parameterized_name_func,
    )
    def test_reject_invalid_pending_gradient(self, name, shape, source):
        root = make_test_dir()
        self.addCleanup(shutil.rmtree, root)
        grad = torch.ones(shape) if shape else 1
        save(
            {"accumulation": {"position": 1, "grads": {source: grad}}},
            checkpoint_id=root,
            no_dist=True,
        )
        _, optimizer, _ = self._build(width=2)
        fqn = f"accumulation.grads.{source}"
        mapping = {"accumulation.grads.weight": fqn} if source != "weight" else {}
        error = "Gradient shape mismatch" if shape else "Expected a tensor"
        with self.assertRaisesRegex(ValueError, error) as exc:
            optimizer.prepare_state_dict_for_load(root, mapping)
        self.assertIn(fqn, str(exc.exception))

    @parameterized.expand(
        [("first_window", 1), ("completed", 2), ("pending", 3)],
        name_func=parameterized_name_func,
    )
    def test_restore_mapped_optimizer_state(self, name, stop):
        def build(names):
            model = torch.nn.ModuleDict(
                {key: torch.nn.Linear(1, 1, bias=False) for key in names}
            )
            inner = KeyedOptimizerWrapper(
                dict(model.named_parameters()),
                lambda ps: torch.optim.AdamW(ps, lr=0.02),
            )
            optimizer = TZRecOptimizer(
                inner, gradient_accumulation_steps=2, dense_optimizers=(inner,)
            )
            return model, optimizer

        def train(model, optimizer, step):
            optimizer.zero_grad()
            loss = sum(
                layer.weight.square().sum() * (step + 1) for layer in model.values()
            )
            (loss / 2).backward()
            optimizer.step()

        root = make_test_dir()
        self.addCleanup(shutil.rmtree, root)
        model, optimizer = build(["old", "kept", "shadowed"])
        for step in range(stop):
            train(model, optimizer, step)
        resumed, restored = build(["new", "kept", "added", "weights_only", "shadowed"])
        mapping = os.path.join(root, "mapping.txt")
        with open(mapping, "w") as f:
            f.write("new.weight old.weight\nweights_only.weight old.weight\n")
            for slot in ("step", "exp_avg", "exp_avg_sq"):
                f.write(f"state.new.weight.{slot} state.old.weight.{slot}\n")
                f.write(f"state.shadowed.weight.{slot} state.absent.weight.{slot}\n")
            f.write("accumulation.grads.new.weight accumulation.grads.old.weight\n")
            f.write(
                "accumulation.grads.shadowed.weight accumulation.grads.absent.weight\n"
            )

        ema = DenseEMA(dict(model.named_parameters()), decay=0.5)
        restored_ema = DenseEMA(dict(resumed.named_parameters()), decay=0.5)
        with mock.patch.object(checkpoint_util, "has_dynamicemb", False):
            checkpoint_util.save_model(root, model, optimizer, dense_ema=ema)
            with mock.patch("tzrec.utils.checkpoint_util.open", wraps=open) as opened:
                checkpoint_util.restore_model(
                    root, resumed, restored, mapping, dense_ema=restored_ema
                )
        self.assertEqual(sum(c.args[0] == mapping for c in opened.call_args_list), 1)
        torch.testing.assert_close(
            restored_ema.state_dict()["new.weight"], ema.state_dict()["old.weight"]
        )
        torch.testing.assert_close(resumed["weights_only"].weight, model["old"].weight)
        for key in ("added", "weights_only", "shadowed"):
            self.assertNotIn(resumed[key].weight, restored.state)
            self.assertIsNone(resumed[key].weight.grad)
        for current, source in (("new", "old"), ("kept", "kept")):
            param, original = resumed[current].weight, model[source].weight
            torch.testing.assert_close(
                restored.state.get(param), optimizer.state.get(original)
            )
            torch.testing.assert_close(param.grad, original.grad if stop % 2 else None)
        for step in range(stop, 4):
            train(model, optimizer, step)
            train(resumed, restored, step)
        torch.testing.assert_close(
            resumed["new"].weight, model["old"].weight, rtol=0, atol=0
        )
        torch.testing.assert_close(
            restored.state[resumed["new"].weight], optimizer.state[model["old"].weight]
        )
        self.assertEqual(
            restored.state[resumed["added"].weight]["step"].item(), 2 - stop // 2
        )


class SparseInitAccumulatorValueTest(unittest.TestCase):
    """The apply_split_helper patch that fills FBGEMM's accumulator state."""

    _NUM_EMBEDDINGS = 16
    _EMBEDDING_DIM = 8

    def tearDown(self):
        set_sparse_init_accumulator_value(0.0)

    @mark_ci_scope("gpu")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cpu_weight_initialization_keeps_accumulator_on_device(self):
        set_sparse_init_accumulator_value(0.1)
        emb = SplitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                (
                    self._NUM_EMBEDDINGS,
                    self._EMBEDDING_DIM,
                    EmbeddingLocation.DEVICE,
                    ComputeDevice.CUDA,
                )
            ],
            optimizer=EmbOptimType.EXACT_ADAGRAD,
            learning_rate=0.01,
            weight_init_on_cpu=True,
        )
        self.assertEqual(emb.weights_dev.device.type, "cpu")
        self.assertTrue(emb.weights_offsets.is_cuda)
        self.assertTrue(emb.momentum1_dev.is_cuda)
        torch.testing.assert_close(
            emb.momentum1_dev, torch.full_like(emb.momentum1_dev, 0.1)
        )

        device = torch.device("cuda", torch.cuda.current_device())
        accumulator = emb.momentum1_dev.clone()
        weights = torch.arange(
            self._NUM_EMBEDDINGS * self._EMBEDDING_DIM, dtype=torch.float32
        )
        emb.weights_dev.copy_(weights)
        emb.to(device)
        self.assertEqual(emb.weights_dev.device, device)
        self.assertEqual(emb.momentum1_dev.device, device)
        torch.testing.assert_close(emb.momentum1_dev, accumulator)

        output = emb(
            torch.tensor([1, 3], device=device),
            torch.tensor([0, 1, 2], device=device),
        )
        expected = weights.view(self._NUM_EMBEDDINGS, self._EMBEDDING_DIM)[[1, 3]]
        torch.testing.assert_close(output, expected.to(device))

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
