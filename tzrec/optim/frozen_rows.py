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

"""An optimizer wrapper that keeps a prefix of each weight's rows fixed."""

import functools
from typing import Any, List, Sequence, Tuple

import torch
from torch import nn
from torchrec.optim import KeyedOptimizer, OptimizerWrapper


def _zero_frozen_rows(param: nn.Parameter, num_rows: int) -> None:
    """Drop the gradient of the rows that must not move.

    Args:
        param: the parameter whose accumulated gradient is updated.
        num_rows: number of leading rows to zero.
    """
    if param.grad is not None:
        param.grad[:num_rows].zero_()


class FrozenRowOptimizer(OptimizerWrapper):
    """Keep a prefix of each protected weight's rows unchanged.

    Wraps the optimizer that would otherwise update the whole weight. Frozen-row
    gradients are dropped before the wrapped step, so they neither enter
    gradient clipping's norm nor accumulate Adam moments, and the protected
    rows are restored from a snapshot afterwards, cancelling decoupled weight
    decay. Snapshots are taken at construction and must be refreshed after a
    checkpoint restore.

    Args:
        optimizer: the optimizer to wrap.
        frozen_rows: ``(weight, number of leading rows to keep)`` pairs.
    """

    def __init__(
        self,
        optimizer: KeyedOptimizer,
        frozen_rows: Sequence[Tuple[nn.Parameter, int]],
    ) -> None:
        super().__init__(optimizer)
        # tuple: (weight, snapshot of its leading rows, snapshot row count)
        self._frozen_rows: List[Tuple[nn.Parameter, torch.Tensor, int]] = []
        seen = set()
        for param, num_rows in frozen_rows:
            if id(param) in seen:
                continue
            if not 0 <= num_rows <= param.shape[0]:
                raise ValueError(
                    f"FrozenRowOptimizer: cannot freeze {num_rows} rows of a "
                    f"parameter with {param.shape[0]} rows."
                )
            seen.add(id(param))
            if num_rows == 0:
                continue
            self._frozen_rows.append(
                (param, param[:num_rows].detach().clone(), num_rows)
            )
            param.register_post_accumulate_grad_hook(
                functools.partial(_zero_frozen_rows, num_rows=num_rows)
            )

    def refresh_snapshots(self) -> None:
        """Re-capture the protected rows, after a checkpoint restore."""
        with torch.no_grad():
            for param, snapshot, num_rows in self._frozen_rows:
                snapshot.copy_(param[:num_rows])

    def step(self, closure: Any = None) -> None:
        """Zero the protected gradients, step, then restore those rows."""
        with torch.no_grad():
            for param, _, num_rows in self._frozen_rows:
                if param.grad is not None:
                    param.grad[:num_rows].zero_()
        self._optimizer.step(closure=closure)
        with torch.no_grad():
            for param, snapshot, num_rows in self._frozen_rows:
                param[:num_rows].copy_(snapshot)
