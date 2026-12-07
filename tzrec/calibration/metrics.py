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

from typing import Dict, Optional

import torch
from torch import Tensor

from tzrec.calibration.distributed import sum_statistics

_ECE_BINS = 20


class CalibrationMetrics:
    """Accumulate probability metrics and equal-width ECE with bounded state."""

    def __init__(self) -> None:
        self._bins = torch.zeros(3, _ECE_BINS, dtype=torch.float64)
        self._losses = torch.zeros(2, dtype=torch.float64)

    def update(self, probabilities: Tensor, labels: Tensor) -> None:
        """Accumulate one batch of raw or calibrated probabilities."""
        p, y = probabilities.double(), labels.double()
        bins = (p * _ECE_BINS).long().clamp_max(_ECE_BINS - 1)
        self._bins[0] += torch.bincount(bins, minlength=_ECE_BINS)
        self._bins[1].index_add_(0, bins, p)
        self._bins[2].index_add_(0, bins, y)
        q = p.clamp(1e-7, 1 - 1e-7)
        self._losses[0] += (p - y).square().sum()
        self._losses[1] -= (y * q.log() + (1 - y) * (-q).log1p()).sum()

    def compute(self) -> Dict[str, Optional[float]]:
        """Return globally weighted metrics, with null PCOC for all-zero labels."""
        counts, pred_sums, label_sums = sum_statistics(self._bins)
        brier, logloss = sum_statistics(self._losses).tolist()
        count = int(counts.sum())
        if not count:
            raise ValueError("No eligible samples in the calibration holdout.")
        pred, label = float(pred_sums.sum()), float(label_sums.sum())
        return {
            "sample_count": count,
            "mean_prediction": pred / count,
            "mean_label": label / count,
            "pcoc": pred / label if label else None,
            "ece": float((pred_sums - label_sums).abs().sum()) / count,
            "brier_score": brier / count,
            "logloss": logloss / count,
        }
