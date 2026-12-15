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

from typing import List, Optional

import torch
from torch import nn
from torchrec import KeyedJaggedTensor


@torch.fx.wrap
def _bag_inputs(
    plain: Optional[KeyedJaggedTensor],
    weighted: Optional[KeyedJaggedTensor],
    plain_count: int,
    weighted_count: int,
    mean_indices: List[int],
) -> KeyedJaggedTensor:
    """Join only the non-sequence prefixes, using host-side sizes to slice IDs."""
    keys: List[str] = []
    sizes: List[int] = []
    values: List[torch.Tensor] = []
    lengths: List[torch.Tensor] = []
    weights: List[torch.Tensor] = []
    if plain is not None and plain_count:
        sizes = plain.length_per_key()[:plain_count]
        keys = plain.keys()[:plain_count]
        ids = plain.values()[: sum(sizes)]
        lens = plain.lengths()[: plain_count * plain.stride()]
        values.append(ids)
        lengths.append(lens)
        if weighted_count or mean_indices:
            if mean_indices:
                per_bag = torch.ones_like(lens, dtype=torch.float32).view(
                    plain_count, -1
                )
                for idx in mean_indices:
                    per_bag[idx] = (
                        lens.view(plain_count, -1)[idx]
                        .float()
                        .clamp_min(1)
                        .reciprocal()
                    )
                weights.append(
                    torch.repeat_interleave(
                        per_bag.flatten(), lens.long(), output_size=ids.numel()
                    )
                )
            else:
                weights.append(torch.ones_like(ids, dtype=torch.float32))
    if weighted is not None and weighted_count:
        counts = weighted.length_per_key()[:weighted_count]
        n = sum(counts)
        sizes += counts
        keys += weighted.keys()[:weighted_count]
        lengths.append(weighted.lengths()[: weighted_count * weighted.stride()])
        values.append(weighted.values()[:n])
        weights.append(weighted.weights()[:n])
    return KeyedJaggedTensor(
        keys=keys,
        values=values[0] if len(values) == 1 else torch.cat(values),
        lengths=lengths[0] if len(lengths) == 1 else torch.cat(lengths),
        weights=(weights[0] if len(weights) == 1 else torch.cat(weights))
        if weights
        else None,
        length_per_key=sizes,
    )


@torch.fx.wrap
def _ec_inputs(
    plain: Optional[KeyedJaggedTensor],
    weighted: KeyedJaggedTensor,
) -> KeyedJaggedTensor:
    """Keep per-ID weights on the originating rank when distributing EC inputs."""
    keys = weighted.keys()
    sizes = weighted.length_per_key()
    values = weighted.values()
    lengths = weighted.lengths()
    if plain is not None:
        keys = plain.keys() + keys
        sizes = plain.length_per_key() + sizes
        values = torch.cat([plain.values(), values])
        lengths = torch.cat([plain.lengths(), lengths])
    return KeyedJaggedTensor(
        keys=keys,
        values=values,
        lengths=lengths,
        stride=weighted.stride(),
        length_per_key=sizes,
    )


class SparseEBCInputPostproc(nn.Module):
    """Assemble mixed weighted bags on the TorchRec input distribution stream."""

    def __init__(
        self, plain_count: int, weighted_count: int, mean_indices: List[int]
    ) -> None:
        super().__init__()
        self.plain_count = plain_count
        self.weighted_count = weighted_count
        self.mean_indices = mean_indices

    def forward(
        self, plain: Optional[KeyedJaggedTensor], weighted: Optional[KeyedJaggedTensor]
    ) -> KeyedJaggedTensor:
        """Prepare IDs and per-sample weights without touching sequence tails."""
        return _bag_inputs(
            plain, weighted, self.plain_count, self.weighted_count, self.mean_indices
        )


class SparseECInputPostproc(nn.Module):
    """Prepare the unweighted lookup shared by EC tables and dimensions."""

    def forward(
        self, plain: Optional[KeyedJaggedTensor], weighted: KeyedJaggedTensor
    ) -> KeyedJaggedTensor:
        """Concatenate IDs and lengths without transferring pooling weights."""
        return _ec_inputs(plain, weighted)
