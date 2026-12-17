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
def _build_ebc_kjt(
    unweighted_kjt: Optional[KeyedJaggedTensor],
    weighted_kjt: Optional[KeyedJaggedTensor],
    num_unweighted_features: int,
    num_weighted_features: int,
    mean_pooling_indices: List[int],
) -> KeyedJaggedTensor:
    """Build the EBC input from the non-sequence features of both KJTs.

    Args:
        unweighted_kjt: Sparse features without per-ID weights.
        weighted_kjt: Sparse features with per-ID weights.
        num_unweighted_features: Number of non-sequence keys in unweighted_kjt.
        num_weighted_features: Number of non-sequence keys in weighted_kjt.
        mean_pooling_indices: Indices of unweighted features that need MEAN
            pooling compensation in a weighted EBC.

    Returns:
        A KJT with non-sequence IDs, lengths and optional per-ID weights.
    """
    keys: List[str] = []
    length_per_key: List[int] = []
    values: List[torch.Tensor] = []
    lengths: List[torch.Tensor] = []
    weights: List[torch.Tensor] = []
    if unweighted_kjt is not None and num_unweighted_features:
        length_per_key = unweighted_kjt.length_per_key()[:num_unweighted_features]
        keys = unweighted_kjt.keys()[:num_unweighted_features]
        unweighted_values = unweighted_kjt.values()[: sum(length_per_key)]
        unweighted_lengths = unweighted_kjt.lengths()[
            : num_unweighted_features * unweighted_kjt.stride()
        ]
        values.append(unweighted_values)
        lengths.append(unweighted_lengths)
        if num_weighted_features or mean_pooling_indices:
            if mean_pooling_indices:
                # A weighted EBC uses SUM, so scale MEAN bags before expanding to IDs.
                bag_weights = torch.ones_like(
                    unweighted_lengths, dtype=torch.float32
                ).view(num_unweighted_features, -1)
                for feature_idx in mean_pooling_indices:
                    bag_weights[feature_idx] = (
                        unweighted_lengths.view(num_unweighted_features, -1)[
                            feature_idx
                        ]
                        .float()
                        .clamp_min(1)
                        .reciprocal()
                    )
                weights.append(
                    torch.repeat_interleave(
                        bag_weights.flatten(),
                        unweighted_lengths.long(),
                        output_size=unweighted_values.numel(),
                    )
                )
            else:
                weights.append(torch.ones_like(unweighted_values, dtype=torch.float32))
    if weighted_kjt is not None and num_weighted_features:
        weighted_length_per_key = weighted_kjt.length_per_key()[:num_weighted_features]
        num_weighted_values = sum(weighted_length_per_key)
        length_per_key += weighted_length_per_key
        keys += weighted_kjt.keys()[:num_weighted_features]
        lengths.append(
            weighted_kjt.lengths()[: num_weighted_features * weighted_kjt.stride()]
        )
        values.append(weighted_kjt.values()[:num_weighted_values])
        weights.append(weighted_kjt.weights()[:num_weighted_values])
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
def _build_ec_kjt(
    unweighted_kjt: Optional[KeyedJaggedTensor],
    weighted_kjt: KeyedJaggedTensor,
) -> KeyedJaggedTensor:
    """Combine IDs and lengths for EC lookup without distributing weights.

    The originating rank keeps the original weights for sequence pooling.
    """
    keys = weighted_kjt.keys()
    length_per_key = weighted_kjt.length_per_key()
    values = weighted_kjt.values()
    lengths = weighted_kjt.lengths()
    if unweighted_kjt is not None:
        keys = unweighted_kjt.keys() + keys
        length_per_key = unweighted_kjt.length_per_key() + length_per_key
        values = torch.cat([unweighted_kjt.values(), values])
        lengths = torch.cat([unweighted_kjt.lengths(), lengths])
    return KeyedJaggedTensor(
        keys=keys,
        values=values,
        lengths=lengths,
        stride=weighted_kjt.stride(),
        length_per_key=length_per_key,
    )


class EBCInputPostproc(nn.Module):
    """Prepare EBC inputs on the TorchRec input distribution stream."""

    def __init__(
        self,
        num_unweighted_features: int,
        num_weighted_features: int,
        mean_pooling_indices: List[int],
    ) -> None:
        super().__init__()
        self.num_unweighted_features = num_unweighted_features
        self.num_weighted_features = num_weighted_features
        self.mean_pooling_indices = mean_pooling_indices

    def forward(
        self,
        unweighted_kjt: Optional[KeyedJaggedTensor],
        weighted_kjt: Optional[KeyedJaggedTensor],
    ) -> KeyedJaggedTensor:
        """Build the EBC input for the configured non-sequence features."""
        return _build_ebc_kjt(
            unweighted_kjt,
            weighted_kjt,
            self.num_unweighted_features,
            self.num_weighted_features,
            self.mean_pooling_indices,
        )


class ECInputPostproc(nn.Module):
    """Prepare the unweighted lookup shared by EC tables and dimensions."""

    def forward(
        self,
        unweighted_kjt: Optional[KeyedJaggedTensor],
        weighted_kjt: KeyedJaggedTensor,
    ) -> KeyedJaggedTensor:
        """Concatenate IDs and lengths without transferring pooling weights."""
        return _build_ec_kjt(unweighted_kjt, weighted_kjt)


def has_sparse_input_postproc(model: nn.Module) -> bool:
    """Return whether the model contains an EBC or EC input postprocessor."""
    return any(
        isinstance(module, (EBCInputPostproc, ECInputPostproc))
        for module in model.modules()
    )
