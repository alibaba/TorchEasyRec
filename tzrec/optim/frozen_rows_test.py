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

import unittest

import torch
from torch import nn
from torch.amp import GradScaler
from torchrec.optim.clipping import GradientClipping, GradientClippingOptimizer
from torchrec.optim.keyed import KeyedOptimizerWrapper

from tzrec.optim.ema import DenseEMA, EMAOptimizer
from tzrec.optim.frozen_rows import FrozenRowOptimizer
from tzrec.optim.optimizer import TZRecOptimizer

_NUM_FROZEN = 5


def _weight() -> nn.Parameter:
    return nn.Parameter(torch.linspace(-1.0, 1.0, 24).reshape(8, 3))


def _adamw(
    weight: nn.Parameter, lr: float = 0.1, weight_decay: float = 0.0
) -> KeyedOptimizerWrapper:
    return KeyedOptimizerWrapper(
        {"weight": weight},
        lambda params: torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay),
    )


class FrozenRowOptimizerTest(unittest.TestCase):
    def test_weight_decay_does_not_move_protected_rows(self) -> None:
        weight = _weight()
        before = weight.detach().clone()
        optimizer = FrozenRowOptimizer(
            _adamw(weight, weight_decay=0.5), [(weight, _NUM_FROZEN)]
        )
        weight.grad = torch.ones_like(weight)

        optimizer.step()

        torch.testing.assert_close(weight[:_NUM_FROZEN], before[:_NUM_FROZEN])
        self.assertFalse(torch.allclose(weight[_NUM_FROZEN:], before[_NUM_FROZEN:]))
        # the protected gradient is dropped before the step, not carried over
        self.assertEqual(int(weight.grad[:_NUM_FROZEN].abs().sum()), 0)

    def test_accumulation_hook_drops_protected_gradient_rows(self) -> None:
        weight = _weight()
        FrozenRowOptimizer(_adamw(weight), [(weight, _NUM_FROZEN)])

        weight.sum().backward()

        self.assertEqual(int(weight.grad[:_NUM_FROZEN].abs().sum()), 0)
        self.assertGreater(float(weight.grad[_NUM_FROZEN:].abs().sum()), 0.0)

    def test_clipping_sees_only_the_trainable_rows(self) -> None:
        weight = _weight()
        before = weight.detach().clone()
        inner = KeyedOptimizerWrapper(
            {"weight": weight},
            lambda params: torch.optim.SGD(params, lr=1.0),
        )
        clipped = GradientClippingOptimizer(
            inner,
            clipping=GradientClipping.NORM,
            max_gradient=1.0,
            norm_type=2.0,
        )
        optimizer = FrozenRowOptimizer(clipped, [(weight, _NUM_FROZEN)])
        weight.grad = torch.cat(
            [
                torch.full((_NUM_FROZEN, 3), 1000.0),
                torch.ones(weight.shape[0] - _NUM_FROZEN, 3),
            ]
        )

        optimizer.step()

        torch.testing.assert_close(weight[:_NUM_FROZEN], before[:_NUM_FROZEN])
        # the norm covers the three trainable rows only, each of norm 1
        torch.testing.assert_close(
            weight[_NUM_FROZEN:], before[_NUM_FROZEN:] - 1.0 / 3.0
        )

    def test_ema_copies_the_restored_rows(self) -> None:
        weight = _weight()
        before = weight.detach().clone()
        dense_ema = DenseEMA({"weight": weight}, decay=0.8)
        optimizer = EMAOptimizer(
            FrozenRowOptimizer(
                _adamw(weight, weight_decay=0.5), [(weight, _NUM_FROZEN)]
            ),
            dense_ema,
        )
        weight.grad = torch.ones_like(weight)

        optimizer.step()

        averaged = dense_ema.state_dict()["weight"]
        torch.testing.assert_close(averaged[:_NUM_FROZEN], before[:_NUM_FROZEN])

    def test_refresh_snapshots_follows_a_restore(self) -> None:
        weight = _weight()
        optimizer = FrozenRowOptimizer(
            _adamw(weight, weight_decay=0.5), [(weight, _NUM_FROZEN)]
        )
        with torch.no_grad():
            weight[:_NUM_FROZEN] += 10.0
        optimizer.refresh_snapshots()
        restored = weight.detach().clone()
        weight.grad = torch.ones_like(weight)

        optimizer.step()

        torch.testing.assert_close(weight[:_NUM_FROZEN], restored[:_NUM_FROZEN])

    def test_gradient_accumulation_steps_protect_rows(self) -> None:
        weight = _weight()
        before = weight.detach().clone()
        frozen = FrozenRowOptimizer(
            _adamw(weight, weight_decay=0.5), [(weight, _NUM_FROZEN)]
        )
        optimizer = TZRecOptimizer(frozen, gradient_accumulation_steps=2)
        weight.grad = torch.ones_like(weight)

        optimizer.step()
        torch.testing.assert_close(weight, before)
        optimizer.step()
        torch.testing.assert_close(weight[:_NUM_FROZEN], before[:_NUM_FROZEN])
        self.assertFalse(torch.allclose(weight[_NUM_FROZEN:], before[_NUM_FROZEN:]))

    def test_grad_scaler_step_keeps_protected_rows(self) -> None:
        weight = _weight()
        before = weight.detach().clone()
        scaler = GradScaler(device="cpu")
        frozen = FrozenRowOptimizer(
            _adamw(weight, weight_decay=0.5), [(weight, _NUM_FROZEN)]
        )
        optimizer = TZRecOptimizer(frozen, grad_scaler=scaler)

        scaler.scale(weight.float().sum()).backward()
        optimizer.step()

        torch.testing.assert_close(weight[:_NUM_FROZEN], before[:_NUM_FROZEN])
        self.assertFalse(torch.allclose(weight[_NUM_FROZEN:], before[_NUM_FROZEN:]))

    def test_duplicate_rows_are_protected_once(self) -> None:
        weight = _weight()
        before = weight.detach().clone()
        optimizer = FrozenRowOptimizer(
            _adamw(weight, weight_decay=0.5),
            [(weight, _NUM_FROZEN), (weight, _NUM_FROZEN)],
        )
        weight.grad = torch.ones_like(weight)

        optimizer.step()

        torch.testing.assert_close(weight[:_NUM_FROZEN], before[:_NUM_FROZEN])


if __name__ == "__main__":
    unittest.main()
