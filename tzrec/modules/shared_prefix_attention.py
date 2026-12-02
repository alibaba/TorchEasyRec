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

"""Shared-prefix packed attention, left padding, and HF/MCore adapters."""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_rope_utils import dynamic_rope_update


@dataclass
class SharedPrefixLayout:
    """Training-only SID branches that share each row's packed prompt prefix.

    Tokens keep the assembler's packed order. Every target is one attention
    segment whose keys are its row's prefix followed by its own tokens, so
    causal attention aligned to the last key isolates targets. A row's first
    segment also holds its prefix queries, so only later targets copy keys.

    Args:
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

    position_ids: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    kv_indices: torch.Tensor
    max_seqlen: int
    label_indices: torch.Tensor
    score_indices: torch.Tensor
    target_weights: torch.Tensor
    token_targets: torch.Tensor


def left_pad(
    embeds: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad packed rows into a rectangle, newest token last.

    Args:
        embeds: packed embeddings, ``(total_tokens, hidden)``.
        cu_seqlens: row boundaries, ``(rows + 1,)``.
        max_seqlen: the widest row.

    Returns:
        Padded embeddings and attention mask.
    """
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


class SharedPrefixFlashAttention(torch.nn.Module):
    """Packed FA2/FA3 causal attention with optional shared-prefix K/V gather.

    Args:
        attn_kernel: flash attention backend, ``"flash_attention_2"`` or
            ``"flash_attention_3"``.
        dropout_p: attention dropout probability used during training for FA2;
            FA3 requires ``0.0``.
    """

    def __init__(
        self,
        attn_kernel: str = "flash_attention_2",
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        if attn_kernel == "flash_attention_3" and dropout_p != 0:
            raise ValueError("FlashAttention-3 requires attention_dropout=0.")
        self.attn_kernel = attn_kernel
        self.dropout_p = dropout_p

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        *,
        kv_indices: Optional[torch.Tensor] = None,
        dropout_p: Optional[float] = None,
        softmax_scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Run varlen causal FlashAttention, gathering shared-prefix K/V if needed."""
        if kv_indices is not None and kv_indices.numel() != key.size(0):
            key = key.index_select(0, kv_indices)
            value = value.index_select(0, kv_indices)

        if self.attn_kernel == "flash_attention_3":
            from flash_attn_3.flash_attn_interface import flash_attn_varlen_func

            options: Dict[str, Any] = {"num_splits": 1}
        else:
            from flash_attn import flash_attn_varlen_func

            effective_dropout = (
                (self.dropout_p if self.training else 0.0)
                if dropout_p is None
                else dropout_p
            )
            options = {"dropout_p": effective_dropout}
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


SHARED_PREFIX_ATTENTION = "genrec_shared_prefix_fa2"
PADDED_SDPA_ATTENTION = "genrec_padded_sdpa"
_HF_SHARED_PREFIX_FA2 = SharedPrefixFlashAttention("flash_attention_2")


def _hf_shared_prefix_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Any,
    scaling: Optional[float] = None,
    dropout: float = 0.0,
    *,
    multi_target_layout: SharedPrefixLayout,
    **kwargs: Any,
) -> Tuple[torch.Tensor, None]:
    """Run one FA2 varlen call over the prefix and target segments for HF.

    Every target segment reads its row's prefix keys before its own, so the
    causal mask, aligned to the last key, hides the row's other targets.

    Args:
        module: the calling attention module; unused.
        query: packed queries shaped (1, query heads, total tokens, head dim).
        key: packed keys, retaining the backbone's grouped KV heads.
        value: packed values with the same layout as keys.
        attention_mask: required by the HF attention interface; always None
            here, the segments carry the visibility.
        scaling: backbone attention scale.
        dropout: attention dropout probability, 0 outside training.
        multi_target_layout: batch-local segments and key gather indices.
        **kwargs: unused backbone attention options.

    Returns:
        Packed attention output and no attention weights.
    """
    del module, attention_mask, kwargs
    layout = multi_target_layout
    output = _HF_SHARED_PREFIX_FA2(
        query[0].transpose(0, 1),
        key[0].transpose(0, 1),
        value[0].transpose(0, 1),
        cu_seqlens_q=layout.cu_seqlens_q,
        cu_seqlens_k=layout.cu_seqlens_k,
        max_seqlen_q=layout.max_seqlen,
        max_seqlen_k=layout.max_seqlen,
        kv_indices=layout.kv_indices,
        dropout_p=dropout,
        softmax_scale=scaling,
    )
    return output.unsqueeze(0), None


def _padded_sdpa_attention(*args: Any, **kwargs: Any) -> Tuple[torch.Tensor, None]:
    """Run HF's SDPA attention without cuDNN for a left-padded multi-target batch.

    cuDNN's masked SDPA backward returns NaN dq at lengths that are odd
    multiples of 64 (torch 2.14, cuDNN 9.24).

    Args:
        *args: HF attention interface arguments.
        **kwargs: HF attention interface options.

    Returns:
        Attention output and no attention weights.
    """
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        return sdpa_attention_forward(*args, **kwargs)


AttentionInterface.register(SHARED_PREFIX_ATTENTION, _hf_shared_prefix_attention)
AttentionInterface.register(PADDED_SDPA_ATTENTION, _padded_sdpa_attention)


@torch.no_grad()
@dynamic_rope_update
def packed_rotary_angles(
    rotary: Any, x: torch.Tensor, position_ids: torch.Tensor
) -> torch.Tensor:
    """Build MCore SBHD angles from HF rotary frequencies in unique-token order."""
    angles = position_ids.reshape(-1, 1).float() * rotary.inv_freq.to(x.device).float()
    return torch.cat((angles, angles), dim=-1)[:, None, None, :]


class MCoreSharedPrefixFlashAttention(torch.nn.Module):
    """Packed FA2/FA3 attention inside an MCore layer with shared-prefix K/V gather.

    Rotates unique packed tokens via MCore's fused/unfused RoPE before delegating
    K/V gather and varlen FlashAttention to ``SharedPrefixFlashAttention``.
    """

    def __init__(
        self,
        config: Any,
        attn_kernel: str = "flash_attention_2",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.config = config
        self.cp_group = kwargs["pg_collection"].cp
        self.attention = SharedPrefixFlashAttention(
            attn_kernel=attn_kernel,
            dropout_p=config.attention_dropout,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Any,
        *,
        packed_seq_params: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Rotate unique tokens before gathering each target's prefix K/V."""
        from megatron.core.models.common.embeddings.rope_utils import (
            apply_rotary_pos_emb as mcore_apply_rope,
        )

        del attention_mask, kwargs
        params = packed_seq_params
        # K/V boundaries describe expanded targets; rotate unique tokens first.
        rope_args = (params.genrec_angles, self.config)
        query = mcore_apply_rope(
            query.unsqueeze(1),
            *rope_args,
            mscale=params.genrec_mscale,
            cp_group=self.cp_group,
        ).squeeze(1)
        key = mcore_apply_rope(
            key.unsqueeze(1),
            *rope_args,
            mscale=params.genrec_mscale,
            cp_group=self.cp_group,
        ).squeeze(1)

        layout: Optional[SharedPrefixLayout] = params.genrec_layout
        return self.attention(
            query,
            key,
            value,
            cu_seqlens_q=params.cu_seqlens_q,
            cu_seqlens_k=params.cu_seqlens_kv,
            max_seqlen_q=params.max_seqlen_q,
            max_seqlen_k=params.max_seqlen_kv,
            kv_indices=None if layout is None else layout.kv_indices,
        )
