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

from typing import Any, List, Optional

import torch
from torchmetrics import Metric

from tzrec.utils.logging_util import logger


def sampling_xauc(
    preds: torch.Tensor,
    targets: torch.Tensor,
    n: int,
    n_sample_pairs: int,
) -> torch.Tensor:
    """Sample pairs and calculate their ordering agreement."""
    total_pairs = n * (n - 1) // 2
    n_sample_pairs = min(n_sample_pairs, total_pairs)

    sampled_flat = torch.randint(0, total_pairs, (n_sample_pairs,), device=preds.device)
    sampled_flat_float = sampled_flat.to(torch.float64)
    i = torch.floor((-1 + torch.sqrt(1 + 8 * sampled_flat_float)) / 2).long()
    base = i * (i + 1) // 2
    idx_i = sampled_flat - base
    idx_j = i + 1

    preds_i = preds[idx_i]
    preds_j = preds[idx_j]
    targets_i = targets[idx_i]
    targets_j = targets[idx_j]

    correct = ((targets_i - targets_j) * (preds_i - preds_j) > 0).float()
    return correct.mean()


def in_batch_xauc(
    batch_preds: torch.Tensor, batch_targets: torch.Tensor
) -> torch.Tensor:
    """Compute pairwise ordering agreement within a single batch."""
    batch_preds = batch_preds.reshape(-1)
    batch_targets = batch_targets.reshape(-1)
    b = batch_preds.shape[0]
    if b < 2:
        return batch_preds.new_tensor(float("nan"), dtype=torch.float32)
    all_pairs = torch.triu_indices(b, b, offset=1, device=batch_preds.device).t()
    idx_i = all_pairs[:, 0]
    idx_j = all_pairs[:, 1]

    preds_i = batch_preds[idx_i]
    preds_j = batch_preds[idx_j]
    targets_i = batch_targets[idx_i]
    targets_j = batch_targets[idx_j]

    correct = ((targets_i - targets_j) * (preds_i - preds_j) > 0).float()
    return correct.mean()


class XAUC(Metric):
    """XAUC metric for short video rec.

    XAUC is O(n^2) complexity, downsampling is necessary in practice. Set
    proper sample_ratio or max_pairs args when use.

    Ref:
        https://arxiv.org/pdf/2206.06003
        https://arxiv.org/pdf/2408.07759
        https://arxiv.org/pdf/2401.07521

    Args:
        sample_ratio(float): The ratio of downsampling pairs. Maximum number
            of pairs is n*(n-1)/2, where n is the number of eval samples.
            Actual number of pairs is n*(n-1)/2 * ratio. Reduce the
            ratio when eval set is large(which is common) and memory is
            limited. Default value 1e-3.
        max_pairs(optional int): The maximum number of pairs to sample. If
            specified, sample_ratio is ignored. Default None.
        in_batch(bool): Get sample pairs within a batch. When True,
            sampling is done per batch, xauc is calculated batch-wise and
            averaged over all valid batches across ranks, sample_ratio is
            ignored. Batches with fewer than two samples are skipped, and
            compute returns NaN when no batch was valid. Otherwise, xauc is
            calculated on the whole eval set. Pls note that in_batch
            is typically memory efficient and faster, but may have bias.
            Better to shuffle your eval dataset before doing in_batch xauc.
            Default value False.

    """

    requires_dummy_update = True

    batch_xauc_sum: torch.Tensor
    batch_xauc_count: torch.Tensor
    eval_preds: List[torch.Tensor]
    eval_targets: List[torch.Tensor]
    total_sample_count: torch.Tensor

    def __init__(
        self,
        sample_ratio: float = 1e-3,
        max_pairs: Optional[int] = None,
        in_batch: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        assert sample_ratio > 0 and sample_ratio <= 1.0, (
            "sample_ratio must be between (0, 1]"
        )
        self.sample_ratio = sample_ratio
        self.max_pairs = int(max_pairs) if max_pairs else None
        self.in_batch = in_batch

        if in_batch:
            self.add_state(
                "batch_xauc_sum",
                default=torch.tensor(0.0, dtype=torch.float64),
                dist_reduce_fx="sum",
            )
            self.add_state(
                "batch_xauc_count",
                default=torch.tensor(0, dtype=torch.int64),
                dist_reduce_fx="sum",
            )
        else:
            self.add_state("eval_preds", default=[], dist_reduce_fx="cat")
            self.add_state("eval_targets", default=[], dist_reduce_fx="cat")
            self.add_state(
                "total_sample_count", default=torch.tensor(0), dist_reduce_fx="sum"
            )

    # pyre-ignore [14]
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Update the metric.

        Args:
            preds (Tensor): a float 1d-tensor of predictions.
            targets (Tensor): a integer 1d-tensor of target.
        """
        if self.in_batch:
            if preds.numel() < 2:
                return
            batch_xauc = in_batch_xauc(preds, targets)
            self.batch_xauc_sum += batch_xauc.detach().to(
                device=self.batch_xauc_sum.device, dtype=torch.float64
            )
            self.batch_xauc_count += 1
        else:
            self.eval_preds.append(preds)
            self.eval_targets.append(targets)
            # pyre-ignore [16, 29]
            self.total_sample_count += torch.tensor(preds.shape[0])

    def compute(self) -> torch.Tensor:
        """Compute the metric."""
        logger.info("xauc computing...")
        if self.in_batch:
            if self.batch_xauc_count == 0:
                return self.batch_xauc_sum.new_tensor(float("nan"), dtype=torch.float32)
            return (self.batch_xauc_sum / self.batch_xauc_count).to(torch.float32)
        else:
            preds = (
                torch.concat(self.eval_preds)  # pyre-ignore [6]
                if isinstance(self.eval_preds, list)
                else self.eval_preds
            )

            target = (
                torch.concat(self.eval_targets)  # pyre-ignore [6]
                if isinstance(self.eval_targets, list)
                else self.eval_targets
            )

            n = int(self.total_sample_count)  # pyre-ignore [6]
            if self.max_pairs:
                assert self.max_pairs < n * (n - 1) // 2, "max_pairs is larger"
                "than maximum possible pairs, please check your setting."
                n_sample_pairs = self.max_pairs
            else:
                n_sample_pairs = int(n * (n - 1) // 2 * self.sample_ratio)

            # pyre-ignore [6]
            xauc = sampling_xauc(preds, target, n, n_sample_pairs)
            return xauc
