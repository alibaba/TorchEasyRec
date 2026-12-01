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

"""Packed shared-prefix FlashAttention and RoPE utilities for MCore GenRec."""

from typing import Any

import torch
from transformers.modeling_rope_utils import dynamic_rope_update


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

    Rotates unique packed tokens via MCore's fused/unfused RoPE before expanding
    K/V across shared-prefix multi-target segments.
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
        self.dropout = config.attention_dropout
        self.attn_kernel = attn_kernel
        if attn_kernel == "flash_attention_3" and self.dropout != 0:
            raise ValueError("FlashAttention-3 requires attention_dropout=0.")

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

        layout = params.genrec_layout
        if layout is not None and layout.kv_indices.numel() != key.size(0):
            key = key.index_select(0, layout.kv_indices)
            value = value.index_select(0, layout.kv_indices)

        if self.attn_kernel == "flash_attention_3":
            from flash_attn_3.flash_attn_interface import flash_attn_varlen_func

            options = {"num_splits": 1}
        else:
            from flash_attn import flash_attn_varlen_func

            options = {"dropout_p": self.dropout if self.training else 0.0}

        return flash_attn_varlen_func(
            query.to(value.dtype),
            key.to(value.dtype),
            value,
            cu_seqlens_q=params.cu_seqlens_q,
            cu_seqlens_k=params.cu_seqlens_kv,
            max_seqlen_q=params.max_seqlen_q,
            max_seqlen_k=params.max_seqlen_kv,
            causal=True,
            **options,
        )
