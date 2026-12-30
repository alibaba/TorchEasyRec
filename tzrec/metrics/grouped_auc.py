# Copyright (c) 2024, Alibaba Group;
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
from typing import Any, Tuple

import torch
from torch import distributed as dist
from torchmetrics import Metric


def _compute_group_aucs(
    preds: torch.Tensor,
    target: torch.Tensor,
    grouping_key: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute the AUC and sample count of every group holding both labels.

    Tied predictions share their average rank, so each group AUC is the
    Mann-Whitney U statistic of that group without a per-group loop.

    Args:
        preds (Tensor): a 1d-tensor of finite predictions.
        target (Tensor): a 1d-tensor of binary labels, 0 or 1.
        grouping_key (Tensor): a 1d-tensor of int64 group ids.

    Returns:
        Tuple: the float64 AUC and the int64 sample count of each valid group.
    """
    device = preds.device
    if preds.numel() == 0:
        return (
            torch.empty(0, dtype=torch.float64, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
        )

    preds = preds.to(torch.float64)
    target = target.to(torch.float64)
    order = torch.argsort(preds, stable=True)
    order = order[torch.argsort(grouping_key[order], stable=True)]
    preds, target, grouping_key = preds[order], target[order], grouping_key[order]

    _, counts = torch.unique_consecutive(grouping_key, return_counts=True)
    group_index = torch.repeat_interleave(
        torch.arange(counts.numel(), device=device), counts
    )
    group_starts = counts.cumsum(0) - counts

    tie_starts = torch.ones(preds.numel(), dtype=torch.bool, device=device)
    tie_starts[1:] = (grouping_key[1:] != grouping_key[:-1]) | (preds[1:] != preds[:-1])
    starts = tie_starts.nonzero().flatten()
    ends = torch.cat([starts[1:], torch.tensor([preds.numel()], device=device)])
    average_ranks = (starts.to(torch.float64) + ends + 1) / 2
    ranks = torch.repeat_interleave(average_ranks, ends - starts)
    ranks -= group_starts[group_index].to(torch.float64)

    positives = torch.zeros(counts.numel(), dtype=torch.float64, device=device)
    positives.scatter_add_(0, group_index, target)
    rank_sums = torch.zeros_like(positives)
    rank_sums.scatter_add_(0, group_index, ranks * target)
    negatives = counts.to(torch.float64) - positives

    valid = (positives > 0) & (negatives > 0)
    positives, negatives = positives[valid], negatives[valid]
    aucs = (rank_sums[valid] - positives * (positives + 1) / 2) / (
        positives * negatives
    )
    return aucs, counts[valid]


class GroupedAUC(Metric):
    """Grouped AUC, optionally weighted by group sample count.

    Args:
        weighted (bool): weight each valid group by its sample count instead of
            counting every group equally. Default False.
    """

    requires_dummy_update = True

    def __init__(self, weighted: bool = False, **kwargs: Any) -> None:
        super().__init__(sync_on_compute=False, **kwargs)
        self.weighted = weighted
        self.add_state("preds", default=[], dist_reduce_fx=None)
        self.add_state("target", default=[], dist_reduce_fx=None)
        self.add_state("grouping_key", default=[], dist_reduce_fx=None)
        self._world_size = int(os.environ.get("WORLD_SIZE", 1))
        self._rank = int(os.environ.get("RANK", 0))

    def _check_inputs(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """Reject non-binary labels and non-finite predictions on every rank."""
        error = None
        if target.numel():
            if not bool(((target == 0) | (target == 1)).all()):
                error = "GroupedAUC labels must be 0 or 1"
            elif not bool(torch.isfinite(preds).all()):
                error = "GroupedAUC predictions must be finite"
        if dist.is_initialized() and self._world_size > 1:
            # Ranks that keep routing while a peer raises would block in the
            # collectives below, so every rank has to learn about invalid input.
            flag = torch.tensor(
                [1 if error else 0], dtype=torch.int64, device=preds.device
            )
            dist.all_reduce(flag)
            if bool(flag.item()) and error is None:
                error = "GroupedAUC received invalid input on another rank"
        if error is not None:
            raise ValueError(error)

    # pyre-ignore [14]
    def update(
        self, preds: torch.Tensor, target: torch.Tensor, grouping_key: torch.Tensor
    ) -> None:
        """Update the metric.

        Args:
            preds (Tensor): a float 1d-tensor of finite predictions.
            target (Tensor): a 1d-tensor of binary labels, 0 or 1.
            grouping_key (Tensor): a integer 1d-tensor with group id.

        Raises:
            ValueError: if a label is not 0 or 1, or a prediction is not finite.
        """
        self._check_inputs(preds, target)
        if dist.is_initialized() and self._world_size > 1:
            dest_ranks = grouping_key % self._world_size

            preds_list = []
            target_list = []
            grouping_key_list = []
            for i in range(self._world_size):
                mask = dest_ranks == i
                preds_list.append(preds[mask])
                target_list.append(target[mask])
                grouping_key_list.append(grouping_key[mask])

            input_splits = torch.tensor(
                [t.size(0) for t in preds_list], dtype=torch.int64, device=preds.device
            )
            output_splits = torch.empty_like(input_splits)
            work = dist.all_to_all_single(output_splits, input_splits, async_op=True)

            input_preds_t = torch.cat(preds_list)
            input_target_t = torch.cat(target_list)
            input_grouping_key_t = torch.cat(grouping_key_list)
            work.wait()

            outputs = []
            works = []
            for input_t in [input_preds_t, input_target_t, input_grouping_key_t]:
                output_t = torch.empty(
                    int(output_splits.sum().item()),
                    dtype=input_t.dtype,
                    device=input_t.device,
                )
                works.append(
                    dist.all_to_all_single(
                        output_t,
                        input_t,
                        output_split_sizes=output_splits.tolist(),
                        input_split_sizes=input_splits.tolist(),
                        async_op=True,
                    )
                )
                outputs.append(output_t)
            for work in works:
                work.wait()

            self.preds.append(outputs[0])
            self.target.append(outputs[1])
            self.grouping_key.append(outputs[2])
        else:
            self.preds.append(preds)
            self.target.append(target)
            self.grouping_key.append(grouping_key)

    def compute(self) -> torch.Tensor:
        """Compute the metric."""
        preds = torch.cat(self.preds)
        target = torch.cat(self.target)
        grouping_key = torch.cat(self.grouping_key)

        aucs, counts = _compute_group_aucs(preds, target, grouping_key)
        if self.weighted:
            numerator = (aucs * counts.to(torch.float64)).sum()
            denominator = counts.sum(dtype=torch.float64)
        else:
            numerator = aucs.sum()
            denominator = torch.tensor(
                aucs.numel(), dtype=torch.float64, device=preds.device
            )

        # [sum of weighted group AUCs, sum of weights]
        stats = torch.stack([numerator, denominator])
        if dist.is_initialized() and self._world_size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)

        return (stats[0] / stats[1]).to(torch.float32)
