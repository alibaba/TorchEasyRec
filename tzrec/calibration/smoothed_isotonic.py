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

from typing import Any, Dict, List, Tuple

import torch
from torch import Tensor, nn

from tzrec.calibration.calibrator import BaseCalibrator
from tzrec.calibration.distributed import sum_statistics
from tzrec.modules.piecewise_linear import PiecewiseLinear
from tzrec.protos.calibration_pb2 import SmoothedIsotonicCalibration
from tzrec.utils.logging_util import logger


class SmoothedIsotonicCalibrator(BaseCalibrator):
    """Fit count-weighted isotonic blocks to a fixed-width probability histogram."""

    def __init__(self, config: SmoothedIsotonicCalibration) -> None:
        self._num_bins = config.num_bins
        if self._num_bins < 1:
            raise ValueError("num_bins must be positive.")
        self._counts = torch.zeros(self._num_bins, dtype=torch.int64)
        self._sum_p = torch.zeros(self._num_bins, dtype=torch.float64)
        self._sum_y = torch.zeros(self._num_bins, dtype=torch.int64)

    def update(self, predictions: Tensor, labels: Tensor) -> None:
        """Accumulate counts and sums in the supplied sample space."""
        bins = (
            (predictions.double() * self._num_bins).long().clamp_max(self._num_bins - 1)
        )
        self._counts.index_add_(0, bins, torch.ones_like(bins))
        self._sum_p.index_add_(0, bins, predictions.double())
        self._sum_y.index_add_(0, bins, labels.long())

    def compute(self) -> Dict[str, Any]:
        """Merge adjacent blocks until their empirical rates strictly increase."""
        counts, sum_p, sum_y = map(
            sum_statistics, (self._counts, self._sum_p, self._sum_y)
        )
        nonempty = counts > 0
        blocks: List[Tuple[int, float, int]] = []
        for n, p, y in zip(
            counts[nonempty].tolist(),
            sum_p[nonempty].tolist(),
            sum_y[nonempty].tolist(),
        ):
            blocks.append((n, p, y))
            while len(blocks) > 1:
                ln, lp, ly = blocks[-2]
                rn, rp, ry = blocks[-1]
                if ly * rn < ry * ln:
                    break
                blocks[-2:] = [(ln + rn, lp + rp, ly + ry)]
        if not blocks:
            raise ValueError("No eligible samples for calibration.")
        logger.info(
            "Smoothed isotonic fit: samples=%d nonempty_bins=%d knots=%d",
            int(counts.sum()),
            int(nonempty.sum()),
            len(blocks),
        )
        return {
            "x_thresholds": [p / n for n, p, _ in blocks],
            "y_thresholds": [y / n for n, _, y in blocks],
            "interpolation": "linear",
            "out_of_bounds": "clip",
        }

    @classmethod
    def build_module(cls, params: Dict[str, Any]) -> nn.Module:
        """Validate and restore the version 1 isotonic transform."""
        if (
            params.get("interpolation") != "linear"
            or params.get("out_of_bounds") != "clip"
        ):
            raise ValueError("Expected linear interpolation with clipped endpoints.")
        knots = []
        for key in ("x_thresholds", "y_thresholds"):
            values = params.get(key)
            if not isinstance(values, list) or not all(
                type(value) in (int, float) for value in values
            ):
                raise ValueError(f"{key} must be a list of numbers.")
            knots.append(torch.tensor(values, dtype=torch.float64))
        return PiecewiseLinear(*knots)
