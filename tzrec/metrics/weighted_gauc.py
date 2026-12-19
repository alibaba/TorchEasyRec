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

from typing import Any, List

import torch
from torch import distributed as dist
from torchmetrics import Metric


class WeightedGAUC(Metric):
    """Exact group AUC weighted by each valid group's sample count.

    Samples are detached and retained on CPU until compute. Distributed compute
    routes each complete group to one rank, then reduces the weighted totals.
    Groups containing only one label are excluded from both totals.
    """

    preds: List[torch.Tensor]
    target: List[torch.Tensor]
    grouping_key: List[torch.Tensor]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(sync_on_compute=False, **kwargs)
        self.add_state("preds", default=[], dist_reduce_fx=None)
        self.add_state("target", default=[], dist_reduce_fx=None)
        self.add_state("grouping_key", default=[], dist_reduce_fx=None)
        self.valid_groups = torch.tensor(0, dtype=torch.int64)
        self.valid_samples = torch.tensor(0, dtype=torch.int64)

    def update(
        self, preds: torch.Tensor, target: torch.Tensor, grouping_key: torch.Tensor
    ) -> None:
        """Accumulate one batch without distributed communication.

        Args:
            preds (Tensor): Binary probabilities, one per sample.
            target (Tensor): Binary labels, one per sample.
            grouping_key (Tensor): Integer group IDs, one per sample.
        """
        self.preds.append(preds.detach().reshape(-1).to("cpu", torch.float64))
        self.target.append(target.detach().reshape(-1).to("cpu", torch.int64))
        self.grouping_key.append(
            grouping_key.detach().reshape(-1).to("cpu", torch.int64)
        )

    def _merge_groups(
        self, values: List[torch.Tensor], device: torch.device
    ) -> List[torch.Tensor]:
        """Route samples to group owners at the end of the accumulation scope."""
        world_size = dist.get_world_size()
        destinations = values[2].remainder(world_size)
        order = torch.argsort(destinations)
        input_splits = torch.bincount(destinations, minlength=world_size).to(device)
        output_splits = torch.empty_like(input_splits)
        dist.all_to_all_single(output_splits, input_splits)
        send_sizes, recv_sizes = input_splits.tolist(), output_splits.tolist()
        outputs = []
        for value in values:
            output = torch.empty(sum(recv_sizes), dtype=value.dtype, device=device)
            dist.all_to_all_single(
                output,
                value[order].to(device),
                output_split_sizes=recv_sizes,
                input_split_sizes=send_sizes,
            )
            outputs.append(output.cpu())
        return outputs

    def _local_totals(
        self, preds: torch.Tensor, target: torch.Tensor, grouping_key: torch.Tensor
    ) -> torch.Tensor:
        """Compute weighted AUC sum, valid sample count and valid group count."""
        if preds.numel() == 0:
            return torch.zeros(3, dtype=torch.float64)
        order = torch.argsort(preds, stable=True)
        order = order[torch.argsort(grouping_key[order], stable=True)]
        preds, target, grouping_key = preds[order], target[order], grouping_key[order]
        _, counts = torch.unique_consecutive(grouping_key, return_counts=True)
        group_index = torch.repeat_interleave(torch.arange(len(counts)), counts)
        group_starts = counts.cumsum(0) - counts

        tie_starts = torch.ones(preds.numel(), dtype=torch.bool)
        tie_starts[1:] = (grouping_key[1:] != grouping_key[:-1]) | (
            preds[1:] != preds[:-1]
        )
        starts = tie_starts.nonzero().flatten()
        ends = torch.cat([starts[1:], torch.tensor([preds.numel()])])
        average_ranks = (starts.to(torch.float64) + ends + 1) / 2
        ranks = torch.repeat_interleave(average_ranks, ends - starts)
        ranks -= group_starts[group_index]
        positives = torch.zeros(len(counts), dtype=torch.float64)
        positives.scatter_add_(0, group_index, target.to(torch.float64))
        rank_sums = torch.zeros_like(positives)
        rank_sums.scatter_add_(0, group_index, ranks * target)
        negatives = counts - positives
        valid = (positives > 0) & (negatives > 0)
        positives, negatives = positives[valid], negatives[valid]
        aucs = (rank_sums[valid] - positives * (positives + 1) / 2) / (
            positives * negatives
        )
        weights = counts[valid]
        return torch.stack([(aucs * weights).sum(), weights.sum(), valid.sum()])

    def compute(self) -> torch.Tensor:
        """Merge complete groups and return NaN when no group has both labels."""
        values = [
            torch.cat(self.preds)
            if self.preds
            else torch.empty(0, dtype=torch.float64),
            torch.cat(self.target)
            if self.target
            else torch.empty(0, dtype=torch.int64),
            torch.cat(self.grouping_key)
            if self.grouping_key
            else torch.empty(0, dtype=torch.int64),
        ]
        distributed = dist.is_initialized() and dist.get_world_size() > 1
        device = torch.device("cpu")
        if distributed:
            if dist.get_backend() == "nccl":
                device = torch.device("cuda", torch.cuda.current_device())
            values = self._merge_groups(values, device)
        totals = self._local_totals(*values).to(device)
        if distributed:
            dist.all_reduce(totals)
        self.valid_groups = totals[2].to(self.device, torch.int64)
        self.valid_samples = totals[1].to(self.device, torch.int64)
        return (totals[0] / totals[1]).to(self.device, torch.float32)

    def reset(self) -> None:
        """Release samples and counts before the next epoch or evaluation."""
        super().reset()
        self.valid_groups = torch.tensor(0, dtype=torch.int64, device=self.device)
        self.valid_samples = torch.tensor(0, dtype=torch.int64, device=self.device)
