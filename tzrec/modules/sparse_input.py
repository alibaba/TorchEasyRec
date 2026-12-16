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
    """Use length_per_key to select the non-sequence features for the EBC."""
    keys: List[str] = []
    length_per_key: List[int] = []
    values: List[torch.Tensor] = []
    lengths: List[torch.Tensor] = []
    weights: List[torch.Tensor] = []
    if plain is not None and plain_count:
        length_per_key = plain.length_per_key()[:plain_count]
        keys = plain.keys()[:plain_count]
        unweighted_values = plain.values()[: sum(length_per_key)]
        unweighted_lengths = plain.lengths()[: plain_count * plain.stride()]
        values.append(unweighted_values)
        lengths.append(unweighted_lengths)
        if weighted_count or mean_indices:
            if mean_indices:
                per_bag = torch.ones_like(unweighted_lengths, dtype=torch.float32).view(
                    plain_count, -1
                )
                for idx in mean_indices:
                    per_bag[idx] = (
                        unweighted_lengths.view(plain_count, -1)[idx]
                        .float()
                        .clamp_min(1)
                        .reciprocal()
                    )
                weights.append(
                    torch.repeat_interleave(
                        per_bag.flatten(),
                        unweighted_lengths.long(),
                        output_size=unweighted_values.numel(),
                    )
                )
            else:
                weights.append(torch.ones_like(unweighted_values, dtype=torch.float32))
    if weighted is not None and weighted_count:
        weighted_length_per_key = weighted.length_per_key()[:weighted_count]
        num_weighted_values = sum(weighted_length_per_key)
        length_per_key += weighted_length_per_key
        keys += weighted.keys()[:weighted_count]
        lengths.append(weighted.lengths()[: weighted_count * weighted.stride()])
        values.append(weighted.values()[:num_weighted_values])
        weights.append(weighted.weights()[:num_weighted_values])
    return KeyedJaggedTensor(
        keys=keys,
        values=values[0] if len(values) == 1 else torch.cat(values),
        lengths=lengths[0] if len(lengths) == 1 else torch.cat(lengths),
        weights=(weights[0] if len(weights) == 1 else torch.cat(weights))
        if weights
        else None,
        length_per_key=length_per_key,
    )


@torch.fx.wrap
def _ec_inputs(
    plain: Optional[KeyedJaggedTensor],
    weighted: KeyedJaggedTensor,
) -> KeyedJaggedTensor:
    """Keep per-ID weights on the originating rank when distributing EC inputs."""
    keys = weighted.keys()
    length_per_key = weighted.length_per_key()
    values = weighted.values()
    lengths = weighted.lengths()
    if plain is not None:
        keys = plain.keys() + keys
        length_per_key = plain.length_per_key() + length_per_key
        values = torch.cat([plain.values(), values])
        lengths = torch.cat([plain.lengths(), lengths])
    return KeyedJaggedTensor(
        keys=keys,
        values=values,
        lengths=lengths,
        stride=weighted.stride(),
        length_per_key=length_per_key,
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
        """Prepare IDs and per-sample weights for non-sequence features."""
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


def has_sparse_input_postproc(model: nn.Module) -> bool:
    """Enable TorchRec postprocessing only for models that assemble sparse inputs."""
    return any(
        isinstance(module, (SparseEBCInputPostproc, SparseECInputPostproc))
        for module in model.modules()
    )
