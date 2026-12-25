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

"""Split-vocabulary embedding and projection for NEW_TOKENS_ONLY training.

Old vocabulary rows live in frozen parameters and only appended rows train,
while checkpoint state keeps one standard HF weight tensor.
"""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def _split_parameter(
    state_dict: Dict[str, Any],
    key: str,
    expected_shape: Tuple[int, ...],
    base: nn.Parameter,
    new: nn.Parameter,
    strict: bool,
    missing_keys: List[str],
    error_msgs: List[str],
) -> None:
    """Copy one checkpoint tensor into its frozen base and trainable new halves."""
    tensor = state_dict.pop(key, None)
    if tensor is None:
        if strict:
            missing_keys.append(key)
        return
    if tuple(tensor.shape) != expected_shape:
        error_msgs.append(
            f"size mismatch for {key}: copying a param with shape "
            f"{tuple(tensor.shape)} from checkpoint, the shape in current model "
            f"is {expected_shape}."
        )
        return
    with torch.no_grad():
        split = base.shape[0]
        base.copy_(tensor[:split])
        new.copy_(tensor[split:])


class _SplitVocabEmbedding(nn.Module):
    """An embedding whose old and new vocabulary rows are separate parameters.

    Only ``new_weight`` asks for gradients, so DDP, the optimizer and its state
    never see the frozen base rows. The module still serializes as one standard
    ``weight`` tensor, keeping the checkpoint HF-compatible.

    Args:
        embedding: the embedding to split.
        base_vocab_size: rows kept in ``base_weight``.
    """

    def __init__(self, embedding: nn.Embedding, base_vocab_size: int) -> None:
        super().__init__()
        if (
            embedding.max_norm is not None
            or embedding.scale_grad_by_freq
            or embedding.sparse
        ):
            raise ValueError(
                "_SplitVocabEmbedding needs a plain embedding, got max_norm="
                f"{embedding.max_norm}, scale_grad_by_freq="
                f"{embedding.scale_grad_by_freq}, sparse={embedding.sparse}."
            )
        if not 0 < base_vocab_size < embedding.num_embeddings:
            raise ValueError(
                f"_SplitVocabEmbedding: base_vocab_size {base_vocab_size} must "
                f"be inside (0, {embedding.num_embeddings})."
            )
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        self.padding_idx = embedding.padding_idx
        self._base = base_vocab_size
        weight = embedding.weight
        self.base_weight = nn.Parameter(
            weight[:base_vocab_size].detach().clone(), requires_grad=False
        )
        self.new_weight = nn.Parameter(
            weight[base_vocab_size:].detach().clone(), requires_grad=True
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed ids through the half that owns each row."""
        base_ids = input_ids.clamp(max=self._base - 1)
        new_ids = (input_ids - self._base).clamp(min=0)
        new_padding_idx = None
        if self.padding_idx is not None and self.padding_idx >= self._base:
            new_padding_idx = self.padding_idx - self._base
        base_out = F.embedding(base_ids, self.base_weight)
        new_out = F.embedding(new_ids, self.new_weight, padding_idx=new_padding_idx)
        return torch.where((input_ids >= self._base).unsqueeze(-1), new_out, base_out)

    def _save_to_state_dict(
        self, destination: Dict[str, Any], prefix: str, keep_vars: bool
    ) -> None:
        weight = torch.cat((self.base_weight, self.new_weight), dim=0)
        destination[prefix + "weight"] = weight if keep_vars else weight.detach()

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        _split_parameter(
            state_dict,
            prefix + "weight",
            (self.num_embeddings, self.embedding_dim),
            self.base_weight,
            self.new_weight,
            strict,
            missing_keys,
            error_msgs,
        )
        if strict:
            unexpected_keys.extend(key for key in state_dict if key.startswith(prefix))


class _SplitVocabLinear(nn.Module):
    """A vocabulary projection whose old and new rows are separate parameters.

    A tied projection reads the split input embedding through an unregistered
    tuple, so it adds no duplicate parameter while the two still share storage
    after a device or dtype move.

    Args:
        linear: the output projection to split.
        base_vocab_size: rows kept in ``base_weight``.
        tied_embedding: the split input embedding whose weights this projection
            shares, or None when the two are untied.
    """

    def __init__(
        self,
        linear: nn.Linear,
        base_vocab_size: int,
        tied_embedding: Optional[_SplitVocabEmbedding] = None,
    ) -> None:
        super().__init__()
        if not 0 < base_vocab_size < linear.out_features:
            raise ValueError(
                f"_SplitVocabLinear: base_vocab_size {base_vocab_size} must be "
                f"inside (0, {linear.out_features})."
            )
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self._base = base_vocab_size
        # a tuple keeps the shared embedding out of _modules, so DMP moves the
        # parameters once and state_dict/optimizer do not see them twice
        self._tied = (tied_embedding,) if tied_embedding is not None else None
        if tied_embedding is None:
            self.base_weight = nn.Parameter(
                linear.weight[:base_vocab_size].detach().clone(),
                requires_grad=False,
            )
            self.new_weight = nn.Parameter(
                linear.weight[base_vocab_size:].detach().clone(),
                requires_grad=True,
            )
        self.base_bias: Optional[nn.Parameter] = None
        self.new_bias: Optional[nn.Parameter] = None
        if linear.bias is not None:
            self.base_bias = nn.Parameter(
                linear.bias[:base_vocab_size].detach().clone(),
                requires_grad=False,
            )
            self.new_bias = nn.Parameter(
                linear.bias[base_vocab_size:].detach().clone(),
                requires_grad=True,
            )
        else:
            self.bias = None

    def _weights(self) -> Tuple[nn.Parameter, nn.Parameter]:
        """The base and new weight halves, shared when the projection is tied."""
        if self._tied is not None:
            embedding = self._tied[0]
            return embedding.base_weight, embedding.new_weight
        return self.base_weight, self.new_weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project through both halves and concatenate the logits."""
        base_weight, new_weight = self._weights()
        base_logits = F.linear(x, base_weight, self.base_bias)
        new_logits = F.linear(x, new_weight, self.new_bias)
        return torch.cat((base_logits, new_logits), dim=-1)

    def _save_to_state_dict(
        self, destination: Dict[str, Any], prefix: str, keep_vars: bool
    ) -> None:
        base_weight, new_weight = self._weights()
        weight = torch.cat((base_weight, new_weight), dim=0)
        destination[prefix + "weight"] = weight if keep_vars else weight.detach()
        if self.base_bias is not None:
            assert self.new_bias is not None
            bias = torch.cat((self.base_bias, self.new_bias), dim=0)
            destination[prefix + "bias"] = bias if keep_vars else bias.detach()

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        base_weight, new_weight = self._weights()
        _split_parameter(
            state_dict,
            prefix + "weight",
            (self.out_features, self.in_features),
            base_weight,
            new_weight,
            strict,
            missing_keys,
            error_msgs,
        )
        if self.base_bias is not None:
            assert self.new_bias is not None
            _split_parameter(
                state_dict,
                prefix + "bias",
                (self.out_features,),
                self.base_bias,
                self.new_bias,
                strict,
                missing_keys,
                error_msgs,
            )
        if strict:
            unexpected_keys.extend(key for key in state_dict if key.startswith(prefix))
