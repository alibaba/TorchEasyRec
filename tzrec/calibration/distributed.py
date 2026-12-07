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

from typing import Any

import torch.distributed as dist
from torch import Tensor


def sum_statistics(local: Tensor) -> Tensor:
    """Sum fixed-size CPU statistics on the current process group."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return local
    result = local.clone()
    if dist.get_backend() == "nccl":
        result = result.cuda()
    dist.all_reduce(result)
    return result.cpu()


def broadcast_from_rank_zero(value: Any) -> Any:
    """Return rank zero's small Python payload on each rank."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return value
    payload = [value]
    dist.broadcast_object_list(payload, src=0)
    return payload[0]
