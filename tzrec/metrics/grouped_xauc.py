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

from typing import Any, List, Tuple, Union

import torch
from torch import distributed as dist
from torchmetrics import Metric

from tzrec.metrics.xauc import sampling_xauc


def _route_group_samples(
    preds: torch.Tensor,
    target: torch.Tensor,
    grouping_key: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Route samples to the rank owning their group via all-to-all exchanges.

    Every rank must call this with tensors of the same dtype per field, empty
    ranks included, because the exchanges are collectives.

    Args:
        preds (Tensor): a 1d-tensor of predictions, one row per sample.
        target (Tensor): a 1d-tensor of labels, one row per sample.
        grouping_key (Tensor): a 1d-tensor of group ids, one row per sample.
        device (device): the device used for the collectives.

    Returns:
        Tuple: the routed predictions, labels and group keys, all on CPU.
    """
    world_size = dist.get_world_size()
    destinations = grouping_key.remainder(world_size)
    order = torch.argsort(destinations)
    input_splits = torch.bincount(destinations, minlength=world_size).to(device)
    output_splits = torch.empty_like(input_splits)
    dist.all_to_all_single(output_splits, input_splits)
    send_sizes, recv_sizes = input_splits.tolist(), output_splits.tolist()

    routed = []
    for value in (preds, target, grouping_key):
        output = torch.empty(sum(recv_sizes), dtype=value.dtype, device=device)
        dist.all_to_all_single(
            output,
            value[order].to(device),
            output_split_sizes=recv_sizes,
            input_split_sizes=send_sizes,
        )
        routed.append(output.cpu())
    return routed[0], routed[1], routed[2]


class GroupedXAUC(Metric):
    """Sampled pairwise ordering accuracy grouped by a sparse feature.

    Samples are detached and retained on CPU until compute, as float64 for
    predictions and labels and int64 for group keys, so pair ordering is never
    decided by a narrowed value. Distributed compute routes each complete group
    to one rank via a single all-to-all exchange, then reduces the
    sample-count-weighted totals. Groups with a single sample contribute to
    neither total, and compute returns NaN when no group qualifies.

    Args:
        max_pairs_per_group (int): The maximum number of pairs sampled per
            group, capped by the number of pairs the group has. Default 100.
    """

    requires_dummy_update = True

    preds: List[torch.Tensor]
    target: List[torch.Tensor]
    grouping_key: List[torch.Tensor]

    def __init__(
        self, max_pairs_per_group: Union[int, str] = 100, **kwargs: Any
    ) -> None:
        super().__init__(sync_on_compute=False, **kwargs)
        max_pairs_per_group = int(max_pairs_per_group)
        if max_pairs_per_group <= 0:
            raise ValueError("max_pairs_per_group must be greater than 0")
        self.max_pairs_per_group = max_pairs_per_group
        self.add_state("preds", default=[], dist_reduce_fx=None)
        self.add_state("target", default=[], dist_reduce_fx=None)
        self.add_state("grouping_key", default=[], dist_reduce_fx=None)

    # pyre-ignore [14]
    def update(
        self, preds: torch.Tensor, target: torch.Tensor, grouping_key: torch.Tensor
    ) -> None:
        """Accumulate one batch on CPU without communication.

        Args:
            preds (Tensor): a float 1d-tensor of predictions.
            target (Tensor): a numeric 1d-tensor of labels.
            grouping_key (Tensor): an integer 1d-tensor of group ids.
        """
        self.preds.append(preds.detach().reshape(-1).to("cpu", torch.float64))
        self.target.append(target.detach().reshape(-1).to("cpu", torch.float64))
        self.grouping_key.append(
            grouping_key.detach().reshape(-1).to("cpu", torch.int64)
        )

    def _local_stats(
        self,
        preds: torch.Tensor,
        target: torch.Tensor,
        grouping_key: torch.Tensor,
    ) -> torch.Tensor:
        """Compute weighted XAUC numerator and sample count on local groups."""
        stats = torch.zeros(2, dtype=torch.float64)
        if preds.numel() == 0:
            return stats

        sorted_grouping_key, indices = torch.sort(grouping_key)
        sorted_preds = preds[indices]
        sorted_target = target[indices]
        _, counts = torch.unique_consecutive(sorted_grouping_key, return_counts=True)

        offset = 0
        for count in counts.tolist():
            if count > 1:
                group_preds = sorted_preds[offset : offset + count]
                group_target = sorted_target[offset : offset + count]
                group_xauc = sampling_xauc(
                    group_preds,
                    group_target,
                    count,
                    self.max_pairs_per_group,
                )
                stats[0] += group_xauc.to(torch.float64) * count
                stats[1] += count
            offset += count
        return stats

    def compute(self) -> torch.Tensor:
        """Compute sample-count-weighted GroupedXAUC across all ranks."""
        preds = (
            torch.cat(self.preds) if self.preds else torch.empty(0, dtype=torch.float64)
        )
        target = (
            torch.cat(self.target)
            if self.target
            else torch.empty(0, dtype=torch.float64)
        )
        grouping_key = (
            torch.cat(self.grouping_key)
            if self.grouping_key
            else torch.empty(0, dtype=torch.int64)
        )
        distributed = dist.is_initialized() and dist.get_world_size() > 1
        device = torch.device("cpu")
        if distributed:
            if dist.get_backend() == "nccl":
                device = torch.device("cuda", torch.cuda.current_device())
            preds, target, grouping_key = _route_group_samples(
                preds, target, grouping_key, device
            )

        stats = self._local_stats(preds, target, grouping_key).to(device)
        if distributed:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)

        if stats[1] == 0:
            return torch.tensor(float("nan"), dtype=torch.float32, device=self.device)
        return (stats[0] / stats[1]).to(self.device, torch.float32)
