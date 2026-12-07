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

import torch
from torch import Tensor, nn


class PiecewiseLinear(nn.Module):
    """Interpolate between FP32 probability knots and clip to the endpoint values."""

    x_thresholds: Tensor
    y_thresholds: Tensor

    def __init__(self, x_thresholds: Tensor, y_thresholds: Tensor) -> None:
        super().__init__()
        for knots in (x_thresholds, y_thresholds):
            if (
                knots.ndim != 1
                or not knots.numel()
                or not torch.all((knots >= 0) & (knots <= 1))
            ):
                raise ValueError(
                    "Knots must be nonempty vectors of finite probabilities."
                )
        x = x_thresholds.detach().float().contiguous().clone()
        y = y_thresholds.detach().float().contiguous().clone()
        if x.shape != y.shape:
            raise ValueError("x and y knots must have the same length.")
        if not torch.all(x[1:] > x[:-1]) or not torch.all(y[1:] >= y[:-1]):
            raise ValueError(
                "FP32 x knots must increase and y knots must not decrease."
            )
        self.register_buffer("x_thresholds", x)
        self.register_buffer("y_thresholds", y)
        self.num_knots = x.numel()

    def forward(self, predictions: Tensor) -> Tensor:
        """Preserve the prediction shape and NaNs, and return FP32 probabilities."""
        p = predictions.float()
        y = self.y_thresholds
        if self.num_knots == 1:
            result = torch.zeros_like(p) + y[0]
        else:
            x = self.x_thresholds
            q = torch.clamp(p, min=x[0], max=x[-1])
            hi = torch.searchsorted(x, q.contiguous(), right=True)
            hi = hi.clamp(1, self.num_knots - 1)
            lo = hi - 1
            fraction = (q - x[lo]) / (x[hi] - x[lo])
            result = y[lo] + fraction * (y[hi] - y[lo])
        return torch.where(torch.isnan(p), p, result)
