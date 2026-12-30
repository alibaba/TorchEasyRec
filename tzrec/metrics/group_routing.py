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

from typing import List, Tuple

import torch
from torch import distributed as dist


def route_group_samples(
    grouping_key: torch.Tensor,
    values: List[torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Route samples to the rank owning their group via one all-to-all exchange.

    Every rank must call this with tensors of the same dtype per value, empty
    ranks included, because the exchange is a collective.

    Args:
        grouping_key (Tensor): a 1d-tensor of group ids, one per sample.
        values (list): tensors aligned with grouping_key, one row per sample.
        device (device): the device used for the collectives.

    Returns:
        Tuple: the routed grouping key and the routed values, all on CPU.
    """
    world_size = dist.get_world_size()
    destinations = grouping_key.remainder(world_size)
    order = torch.argsort(destinations)
    input_splits = torch.bincount(destinations, minlength=world_size).to(device)
    output_splits = torch.empty_like(input_splits)
    dist.all_to_all_single(output_splits, input_splits)
    send_sizes, recv_sizes = input_splits.tolist(), output_splits.tolist()

    routed = []
    for value in [*values, grouping_key]:
        output = torch.empty(sum(recv_sizes), dtype=value.dtype, device=device)
        dist.all_to_all_single(
            output,
            value[order].to(device),
            output_split_sizes=recv_sizes,
            input_split_sizes=send_sizes,
        )
        routed.append(output.cpu())
    return routed[-1], routed[:-1]
