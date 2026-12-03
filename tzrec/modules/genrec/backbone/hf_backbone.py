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

"""HuggingFace backbone strategies, attention adapters, and export metadata."""

import inspect
from typing import Any, Dict, Optional, Tuple, cast

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import (
    AttentionInterface,
    AutoConfig,
    AutoModelForCausalLM,
    GenerationConfig,
    PretrainedConfig,
)
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from tzrec.modules.genrec import shared_prefix_attention
from tzrec.modules.genrec.backbone.base_backbone import BackboneOps
from tzrec.modules.genrec.shared_prefix_attention import (
    SharedPrefixLayout,
    packed_position_ids,
    shared_prefix_flash_attention,
)
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig
from tzrec.utils.logging_util import logger

SHARED_PREFIX_ATTENTION = "genrec_shared_prefix_fa2"
PADDED_SDPA_ATTENTION = "genrec_padded_sdpa"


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
    """Run one FA2 varlen call over shared-prefix and target segments for HF."""
    del module, attention_mask, kwargs
    layout = multi_target_layout
    output = shared_prefix_flash_attention(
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
    """
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        return sdpa_attention_forward(*args, **kwargs)


AttentionInterface.register(SHARED_PREFIX_ATTENTION, _hf_shared_prefix_attention)
AttentionInterface.register(PADDED_SDPA_ATTENTION, _padded_sdpa_attention)


def hf_meta_skeleton(config: PretrainedConfig) -> Any:
    """Instantiate a zero-storage HF causal LM skeleton on ``meta``."""
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(config)


def load_hf_export_meta(
    path: str, target_vocab_size: int, param_dtype: torch.dtype
) -> Tuple[PretrainedConfig, GenerationConfig]:
    """Load resized HF config and generation defaults without allocating weights."""
    config = AutoConfig.from_pretrained(path)
    config.vocab_size = target_vocab_size
    config.dtype = param_dtype
    return config, GenerationConfig.from_model_config(config)


class HFBackboneOps(BackboneOps):
    """Shared lifecycle implementation for HuggingFace causal LMs."""

    backend = GenRecModelConfig.HUGGING_FACE

    def __init__(self, param_dtype: torch.dtype, attn_kernel: str) -> None:
        if attn_kernel == "flash_attention_3":
            raise ValueError(
                "HUGGING_FACE does not support flash_attention_3; "
                "use flash_attention_2 or sdpa."
            )
        self._param_dtype = param_dtype
        self._attn_kernel = attn_kernel

    def build(self, path: str, target_vocab_size: int) -> nn.Module:
        """Instantiate an HF causal LM from config and resize its vocabulary."""
        config = AutoConfig.from_pretrained(path)
        lm = AutoModelForCausalLM.from_config(
            config,
            attn_implementation=self._attn_kernel,
            torch_dtype=self._param_dtype,
        )
        self._check_interfaces(lm, path)
        lm.resize_token_embeddings(target_vocab_size, mean_resizing=False)
        return lm

    @staticmethod
    def _check_interfaces(lm: nn.Module, path: str) -> None:
        missing = [
            f"config.{name}"
            for name in ("vocab_size", "hidden_size")
            if not hasattr(lm.config, name)
        ]
        if "logits_to_keep" not in inspect.signature(type(lm).forward).parameters:
            missing.append("forward(logits_to_keep)")
        if missing:
            raise ValueError(
                f"GenRec: {path} builds {type(lm).__name__}, "
                f"which is missing {sorted(missing)}."
            )

    def hf_config(self, lm: nn.Module) -> PretrainedConfig:
        """Return ``lm.config``."""
        return cast(PretrainedConfig, lm.config)

    def input_embeddings(self, lm: nn.Module) -> nn.Module:
        """Return HF's input embedding module."""
        return cast(nn.Module, lm.get_input_embeddings())

    def hf_backbone(self, lm: nn.Module) -> nn.Module:
        """Return ``lm`` directly for HF generation."""
        return lm

    def load_pretrained(self, lm: nn.Module, source: str) -> None:
        """Load pretrained HF weights with mean-resized SID embeddings."""
        logger.info(f"loading pretrained weights from [{source}].")
        pretrained = AutoModelForCausalLM.from_pretrained(source)
        pretrained.resize_token_embeddings(
            int(lm.config.vocab_size), mean_resizing=True
        )
        lm.load_state_dict(pretrained.state_dict())
        del pretrained

    def load_hf_state(self, lm: nn.Module, state: Dict[str, torch.Tensor]) -> None:
        """Load a CPU HF state dict into ``lm``, filling tied heads if absent."""
        loaded = dict(state)
        if getattr(lm.config, "tie_word_embeddings", False):
            tied = getattr(lm, "_tied_weights_keys", None) or {}
            for key in tied:
                src = (
                    tied[key] if isinstance(tied, dict) else "model.embed_tokens.weight"
                )
                loaded.setdefault(key, loaded[src])
        lm.load_state_dict(loaded, strict=True)

    @staticmethod
    def _forward_base_with_attention(
        lm: nn.Module,
        attention: str,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        layout: SharedPrefixLayout,
    ) -> torch.Tensor:
        previous_attention = lm.config._attn_implementation
        lm.set_attn_implementation(attention)
        try:
            return lm.base_model(
                inputs_embeds=inputs_embeds,
                attention_mask={"full_attention": attention_mask},
                position_ids=position_ids,
                use_cache=False,
                multi_target_layout=layout,
            ).last_hidden_state
        finally:
            lm.set_attn_implementation(previous_attention)


class HFVarlenBackboneOps(HFBackboneOps):
    """Packed FlashAttention-2 strategy for HuggingFace backbones."""

    def __init__(self, param_dtype: torch.dtype) -> None:
        super().__init__(param_dtype, "flash_attention_2")

    def causal_logits(
        self,
        lm: nn.Module,
        embeds: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        keep: torch.Tensor,
    ) -> torch.Tensor:
        """Run native HF packed FA2 forward and score ``keep`` positions."""
        position_ids = packed_position_ids(cu_seqlens, embeds.shape[0]).unsqueeze(0)
        flash_cu = cu_seqlens.to(torch.int32)
        outputs = lm(
            inputs_embeds=embeds.unsqueeze(0),
            attention_mask=None,
            position_ids=position_ids,
            use_cache=False,
            logits_to_keep=keep.reshape(-1),
            cu_seq_lens_q=flash_cu,
            cu_seq_lens_k=flash_cu,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
        )
        return outputs.logits.reshape(*keep.shape, -1)

    def shared_prefix_logits(
        self,
        lm: nn.Module,
        embeds: torch.Tensor,
        cu_seqlens: torch.Tensor,
        layout: SharedPrefixLayout,
    ) -> torch.Tensor:
        """Run packed FA2 shared-prefix forward and score target positions."""
        del cu_seqlens
        if getattr(lm.config, "use_sliding_window", False) or getattr(
            lm.config, "attn_logit_softcapping", None
        ):
            raise ValueError(
                "HF flash_attention_2 shared-prefix multi-target does not support "
                "sliding-window attention or attn_logit_softcapping."
            )
        hidden = self._forward_base_with_attention(
            lm,
            SHARED_PREFIX_ATTENTION,
            inputs_embeds=embeds.unsqueeze(0),
            position_ids=layout.position_ids.unsqueeze(0),
            attention_mask=None,
            layout=layout,
        )[0]
        return lm.get_output_embeddings()(hidden[layout.score_indices.flatten()])


class HFPaddedBackboneOps(HFBackboneOps):
    """Left-padded SDPA / eager strategy for HuggingFace backbones."""

    def causal_logits(
        self,
        lm: nn.Module,
        embeds: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        keep: torch.Tensor,
    ) -> torch.Tensor:
        """Run left-padded HF forward and score ``keep`` positions."""
        padded, mask = shared_prefix_attention.left_pad(embeds, cu_seqlens, max_seqlen)
        position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        hidden = lm.base_model(
            inputs_embeds=padded,
            attention_mask=mask,
            position_ids=position_ids,
            use_cache=False,
        ).last_hidden_state[mask.bool()]
        return lm.get_output_embeddings()(hidden[keep])

    def shared_prefix_logits(
        self,
        lm: nn.Module,
        embeds: torch.Tensor,
        cu_seqlens: torch.Tensor,
        layout: SharedPrefixLayout,
    ) -> torch.Tensor:
        """Run left-padded 4D-masked HF forward and score target positions."""
        inputs_embeds, padding_mask = shared_prefix_attention.left_pad(
            embeds, cu_seqlens, layout.max_seqlen
        )
        token_mask = padding_mask.bool()
        position_ids = torch.zeros_like(padding_mask)
        position_ids[token_mask] = layout.position_ids
        # -2 marks left padding, which causality keeps attending to itself
        targets = torch.full_like(padding_mask, -2)
        targets[token_mask] = layout.token_targets
        key_targets = targets[:, None, :]
        attention_mask = (
            ((key_targets == -1) | (key_targets == targets[:, :, None]))
            .tril()
            .unsqueeze(1)
        )
        hidden = self._forward_base_with_attention(
            lm,
            PADDED_SDPA_ATTENTION,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            layout=layout,
        )[token_mask]
        return lm.get_output_embeddings()(hidden[layout.score_indices.flatten()])
