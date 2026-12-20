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

"""Backend-agnostic shared-prefix layout, padding, and varlen FlashAttention."""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch

from tzrec.ops import is_ppu_arch


@dataclass
class SharedPrefixLayout:
    """Training-only SID branches that share each row's packed prompt prefix.

    Tokens keep the assembler's packed order. Every target is one attention
    segment whose keys are its row's prefix followed by its own tokens, so
    causal attention aligned to the last key isolates targets. A row's first
    segment also holds its prefix queries, so only later targets copy keys.

    Args:
        row_cu_seqlens: original packed row boundaries before target splitting.
        position_ids: packed positions, restarting after the prefix per target.
        cu_seqlens_q: int32 query boundaries of the segments.
        cu_seqlens_k: int32 key boundaries of the same segments.
        kv_indices: packed token behind every segment key/value.
        max_seqlen: upper bound of any segment's query or key length.
        label_indices: packed indices of target tokens, shaped (targets, levels).
        score_indices: packed indices whose logits predict those labels.
        target_weights: inverse target count of each target's row.
        token_targets: target index of every packed token, -1 in a prefix.
    """

    row_cu_seqlens: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    kv_indices: torch.Tensor
    max_seqlen: int
    label_indices: torch.Tensor
    score_indices: torch.Tensor
    target_weights: torch.Tensor
    token_targets: torch.Tensor


def build_shared_prefix_layout(
    cu_seqlens: torch.Tensor,
    response_lengths: torch.Tensor,
    num_tokens: int,
    num_levels: int,
) -> SharedPrefixLayout:
    """Split each packed row into its shared prefix and independent SID targets."""
    device = cu_seqlens.device
    cu_seqlens = cu_seqlens.to(torch.int64)
    row_lengths = torch.diff(cu_seqlens)
    prefix_lengths = row_lengths - response_lengths
    target_counts = response_lengths // num_levels
    # the first target shares its row's prefix segment
    segment_counts = target_counts.clamp(min=1)
    # one host read sizes every repeat below
    num_targets, num_segments, num_keys, max_seqlen = torch.stack(
        (
            target_counts.sum(),
            segment_counts.sum(),
            (prefix_lengths * segment_counts + response_lengths).sum(),
            row_lengths.max(),
        )
    ).tolist()
    row_ids = torch.arange(row_lengths.numel(), device=device)

    segment_ids = torch.arange(num_segments, device=device)
    segment_rows = torch.repeat_interleave(
        row_ids, segment_counts, output_size=num_segments
    )
    # i for a row's i-th target; segment 0 also holds the prefix
    segment_ranks = (
        segment_ids - (segment_counts.cumsum(0) - segment_counts)[segment_rows]
    )
    segment_prefix_lengths = prefix_lengths[segment_rows]
    key_lengths = segment_prefix_lengths + num_levels * (
        target_counts[segment_rows] > 0
    )
    query_lengths = torch.where(segment_ranks > 0, num_levels, key_lengths)
    cu_seqlens_q = torch.nn.functional.pad(query_lengths.cumsum(0), (1, 0))
    cu_seqlens_k = torch.nn.functional.pad(key_lengths.cumsum(0), (1, 0))

    token_segments = torch.repeat_interleave(
        segment_ids, query_lengths, output_size=num_tokens
    )
    # a query's position counts the keys before it in its segment
    position_ids = (
        torch.arange(num_tokens, device=device)
        - (cu_seqlens_q[:-1] + query_lengths - key_lengths)[token_segments]
    )
    segment_targets = (target_counts.cumsum(0) - target_counts)[
        segment_rows
    ] + segment_ranks
    token_targets = torch.where(
        position_ids < segment_prefix_lengths[token_segments],
        -1,
        segment_targets[token_segments],
    )

    key_segments = torch.repeat_interleave(
        segment_ids, key_lengths, output_size=num_keys
    )
    key_offsets = torch.arange(num_keys, device=device) - cu_seqlens_k[key_segments]
    key_rows = segment_rows[key_segments]
    # past the prefix, a target's own keys skip the row's earlier targets
    kv_indices = (
        cu_seqlens[key_rows]
        + key_offsets
        + (key_offsets >= prefix_lengths[key_rows])
        * segment_ranks[key_segments]
        * num_levels
    )

    target_rows = torch.repeat_interleave(
        row_ids, target_counts, output_size=num_targets
    )
    # rows without targets still own a prefix segment
    target_segments = (
        torch.arange(num_targets, device=device)
        + (target_counts == 0).cumsum(0)[target_rows]
    )
    # a target's tokens close its segment
    label_indices = cu_seqlens_q[target_segments + 1, None] - torch.arange(
        num_levels, 0, -1, device=device
    )
    score_indices = label_indices - 1
    score_indices[:, 0] = cu_seqlens[target_rows] + prefix_lengths[target_rows] - 1

    return SharedPrefixLayout(
        row_cu_seqlens=cu_seqlens,
        position_ids=position_ids,
        cu_seqlens_q=cu_seqlens_q.to(torch.int32),
        cu_seqlens_k=cu_seqlens_k.to(torch.int32),
        kv_indices=kv_indices,
        max_seqlen=max_seqlen,
        label_indices=label_indices,
        score_indices=score_indices,
        target_weights=target_counts[target_rows].float().reciprocal(),
        token_targets=token_targets,
    )


def packed_position_ids(cu_seqlens: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Compute per-token 0-based positions within each packed row."""
    row_starts = torch.repeat_interleave(
        cu_seqlens[:-1], torch.diff(cu_seqlens), output_size=num_tokens
    )
    return torch.arange(num_tokens, device=cu_seqlens.device) - row_starts


def left_pad(
    embeds: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad packed rows into a rectangle, newest token last."""
    starts = cu_seqlens[:-1]
    lengths = cu_seqlens[1:] - starts
    batch_size = lengths.numel()
    hidden = embeds.shape[-1]

    columns = torch.arange(max_seqlen, device=embeds.device)
    mask = columns[None, :] >= (max_seqlen - lengths)[:, None]

    padded = embeds.new_zeros((batch_size, max_seqlen, hidden))
    # mask selects row-major, which is how embeds and input_ids are packed
    padded[mask] = embeds
    return padded, mask.long()


def shared_prefix_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    attn_kernel: str = "flash_attention_2",
    kv_indices: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """Packed FA2/FA3 causal attention with optional shared-prefix K/V gather."""
    if kv_indices is not None:
        key = key.index_select(0, kv_indices)
        value = value.index_select(0, kv_indices)

    if attn_kernel == "flash_attention_3":
        if is_ppu_arch():
            from flash_attn_interface import flash_attn_varlen_func
        else:
            from flash_attn_3.flash_attn_interface import flash_attn_varlen_func

        options: Dict[str, Any] = {"num_splits": 1}
    else:
        from flash_attn import flash_attn_varlen_func

        options = {"dropout_p": dropout_p}
    if softmax_scale is not None:
        options["softmax_scale"] = softmax_scale

    # rotary embedding may promote q/k to fp32; v keeps the projection dtype
    return flash_attn_varlen_func(
        query.to(value.dtype),
        key.to(value.dtype),
        value,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        causal=True,
        **options,
    )
