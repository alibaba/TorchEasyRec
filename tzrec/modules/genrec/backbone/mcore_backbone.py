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

"""Megatron-Core backbone strategy, packed attention, and HF weight bridge."""

import copy
import functools
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, Union, cast

import torch
from safetensors.torch import save_file
from torch import distributed as dist
from torch import nn
from transformers import AutoConfig, PretrainedConfig
from transformers.modeling_rope_utils import dynamic_rope_update

from tzrec.modules.genrec.backbone.base_backbone import BackboneOps
from tzrec.modules.genrec.backbone.hf_backbone import hf_meta_skeleton
from tzrec.modules.genrec.shared_prefix_attention import (
    SharedPrefixLayout,
    packed_position_ids,
    shared_prefix_flash_attention,
)
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig, MCoreConfig
from tzrec.utils.logging_util import logger

_MCORE_ATTN_KERNELS = ("flash_attention_2", "flash_attention_3")


@functools.lru_cache(maxsize=1)
def _genrec_packed_seq_params_cls() -> Any:
    """Build a ``PackedSeqParams`` subclass lazily to keep megatron optional."""
    from megatron.core.packed_seq_params import PackedSeqParams

    @dataclass
    class GenRecPackedSeqParams(PackedSeqParams):
        genrec_angles: Optional[torch.Tensor] = None
        genrec_mscale: float = 1.0
        genrec_layout: Optional[SharedPrefixLayout] = None

    return GenRecPackedSeqParams


@torch.no_grad()
@dynamic_rope_update
def packed_rotary_angles(
    rotary: Any, x: torch.Tensor, position_ids: torch.Tensor
) -> torch.Tensor:
    """Build MCore SBHD angles from HF rotary frequencies in unique-token order."""
    angles = position_ids.reshape(-1, 1).float() * rotary.inv_freq.to(x.device).float()
    return torch.cat((angles, angles), dim=-1)[:, None, None, :]


class MCoreSharedPrefixFlashAttention(torch.nn.Module):
    """Packed FA2/FA3 attention inside an MCore layer with shared-prefix K/V gather."""

    def __init__(
        self,
        config: Any,
        attn_kernel: str = "flash_attention_2",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        from megatron.core.models.common.embeddings.rope_utils import (
            apply_rotary_pos_emb as mcore_apply_rope,
        )

        self.config = config
        self.attn_kernel = attn_kernel
        self.cp_group = kwargs["pg_collection"].cp
        self._apply_rope = mcore_apply_rope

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
        del attention_mask, kwargs
        params = packed_seq_params
        # K/V boundaries describe expanded targets; rotate unique tokens first.
        rope_args = (params.genrec_angles, self.config)
        query = self._apply_rope(
            query.unsqueeze(1),
            *rope_args,
            mscale=params.genrec_mscale,
            cp_group=self.cp_group,
        ).squeeze(1)
        key = self._apply_rope(
            key.unsqueeze(1),
            *rope_args,
            mscale=params.genrec_mscale,
            cp_group=self.cp_group,
        ).squeeze(1)

        layout: Optional[SharedPrefixLayout] = params.genrec_layout
        return shared_prefix_flash_attention(
            query,
            key,
            value,
            cu_seqlens_q=params.cu_seqlens_q,
            cu_seqlens_k=params.cu_seqlens_kv,
            max_seqlen_q=params.max_seqlen_q,
            max_seqlen_k=params.max_seqlen_kv,
            attn_kernel=self.attn_kernel,
            kv_indices=None if layout is None else layout.kv_indices,
            dropout_p=self.config.attention_dropout if self.training else 0.0,
        )


def _build_layer_spec(base_spec_fn: Any, cfg: Any, attn_kernel: str) -> Any:
    """Replace only ``core_attention`` in Megatron-Bridge's default LayerSpec."""
    from megatron.core.transformer.spec_utils import ModuleSpec

    spec = base_spec_fn(cfg) if callable(base_spec_fn) else copy.deepcopy(base_spec_fn)
    spec.submodules.self_attention.submodules.core_attention = ModuleSpec(
        module=MCoreSharedPrefixFlashAttention,
        params={"attn_kernel": attn_kernel},
    )
    return spec


def _build_hf_rotary_embedding(hf_config: PretrainedConfig) -> torch.nn.Module:
    """Build the matching HF rotary embedding module for any causal LM config."""
    return type(hf_meta_skeleton(hf_config).model.rotary_emb)(config=hf_config)


def ensure_single_rank_mpu() -> None:
    """Initialize global Megatron parallel state to TP=PP=1 if uninitialized."""
    from megatron.core import parallel_state as mpu

    if not mpu.model_parallel_is_initialized():
        mpu.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
        )


def build_mcore_model(
    hf_config_or_path: Union[str, PretrainedConfig],
    target_vocab_size: int,
    param_dtype: torch.dtype = torch.float32,
    attn_kernel: str = "flash_attention_2",
    mcore_cfg: Optional[MCoreConfig] = None,
    for_export_meta: bool = False,
) -> torch.nn.Module:
    """Build a native MCore model with GenRec packed attention via Megatron-Bridge."""
    if attn_kernel not in _MCORE_ATTN_KERNELS:
        raise ValueError(
            "MEGATRON_CORE requires flash_attention_2 or flash_attention_3."
        )
    resolved_config = (
        copy.deepcopy(hf_config_or_path)
        if isinstance(hf_config_or_path, PretrainedConfig)
        else AutoConfig.from_pretrained(hf_config_or_path)
    )
    if getattr(resolved_config, "use_sliding_window", False):
        raise ValueError("MEGATRON_CORE does not support sliding-window attention.")
    if (
        attn_kernel == "flash_attention_3"
        and getattr(resolved_config, "attention_dropout", 0.0) != 0
    ):
        raise ValueError("FlashAttention-3 requires attention_dropout=0.")

    from megatron.bridge import AutoBridge
    from megatron.core.process_groups_config import ProcessGroupCollection

    mcore_cfg = mcore_cfg or MCoreConfig()
    resolved_config.vocab_size = target_vocab_size

    bridge = AutoBridge.from_hf_config(resolved_config)
    provider = bridge.to_megatron_provider(load_weights=False)
    base_spec_fn = provider.transformer_layer_spec
    provider.apply_overrides_and_finalize(
        dtype=param_dtype,
        overrides={
            "vocab_size": target_vocab_size,
            "should_pad_vocab": False,
            "make_vocab_size_divisible_by": 1,
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "context_parallel_size": 1,
            "use_cpu_initialization": not for_export_meta,
            "perform_initialization": not for_export_meta,
            "gradient_accumulation_fusion": False,
            "bias_activation_fusion": True,
            "bias_dropout_fusion": mcore_cfg.bias_dropout_fusion,
            "apply_rope_fusion": mcore_cfg.apply_rope_fusion,
            "init_model_with_meta_device": for_export_meta,
            "transformer_layer_spec": lambda cfg: _build_layer_spec(
                base_spec_fn, cfg, attn_kernel=attn_kernel
            ),
        },
    )

    ensure_single_rank_mpu()
    provider._pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    mcore_model: Any = provider.provide(pre_process=True, post_process=True)
    # Bridge reads model.config as the native MCore TransformerConfig.
    mcore_model.hf_config = resolved_config
    # Attach rotary_emb as a submodule so model.to(device)/DMP moves inv_freq.
    if not for_export_meta:
        mcore_model.rotary_emb = _build_hf_rotary_embedding(resolved_config)

    return mcore_model


def _resize_vocab_embeddings(
    hf_config: PretrainedConfig,
    hf_weight: torch.Tensor,
    target_vocab_size: int,
) -> torch.Tensor:
    """Mean-resize an HF embedding table using transformers' embedding resizer."""
    skeleton = hf_meta_skeleton(hf_config)
    emb = torch.nn.Embedding.from_pretrained(hf_weight)
    return skeleton._get_resized_embeddings(
        emb, new_num_tokens=target_vocab_size, mean_resizing=True
    ).weight


def load_hf_pretrained(model: torch.nn.Module, source: str) -> None:
    """Stream HF pretrained weights into MCore with SID vocab resizing."""
    from megatron.bridge import AutoBridge
    from megatron.bridge.models.hf_pretrained import PreTrainedCausalLM

    bridge = AutoBridge.from_hf_config(model.hf_config)
    target_vocab_size = int(model.hf_config.vocab_size)

    if int(AutoConfig.from_pretrained(source).vocab_size) == target_vocab_size:
        bridge.load_hf_weights([model], hf_path=source)
        return

    bridge.load_hf_weights(
        [model],
        hf_path=source,
        allowed_mismatched_params=[
            "embedding.word_embeddings.weight",
            "output_layer.weight",
        ],
    )
    hf_state = PreTrainedCausalLM.from_pretrained(source).state
    vocab_targets = [
        ("model.embed_tokens.weight", model.embedding.word_embeddings.weight)
    ]
    if not model.hf_config.tie_word_embeddings:
        vocab_targets.append(("lm_head.weight", model.output_layer.weight))
    with torch.no_grad():
        for hf_key, dst in vocab_targets:
            resized = _resize_vocab_embeddings(
                model.hf_config, hf_state[hf_key], target_vocab_size
            )
            dst.copy_(resized.to(device=dst.device, dtype=dst.dtype))


def load_hf_state_dict(model: torch.nn.Module, state: Dict[str, torch.Tensor]) -> None:
    """Load an in-memory CPU HF state dict into MCore via Megatron-Bridge.

    Megatron-Bridge reads HF weights from a directory path, so this stages one
    temporary safetensors file on rank 0 (costing ~1x model size in ``/tmp``).
    """
    with tempfile.TemporaryDirectory(prefix="tzrec_hf_state_") as tmp_dir:
        model.hf_config.save_pretrained(tmp_dir)
        contiguous = {k: v.detach().cpu().contiguous() for k, v in state.items()}
        save_file(contiguous, os.path.join(tmp_dir, "model.safetensors"))
        load_hf_pretrained(model, tmp_dir)


def export_hf_weights(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Export current MCore parameters as a CPU HF state dict via Bridge."""
    from megatron.bridge import AutoBridge

    bridge = AutoBridge.from_hf_config(model.hf_config)
    return dict(bridge.export_hf_weights([model], cpu=True, show_progress=False))


def export_hf_from_loader(
    hf_config: PretrainedConfig,
    load_state: Callable[[Dict[str, Tuple[int, ...]]], Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Load MCore weights onto a meta skeleton and export them as HF tensors."""
    if not dist.is_initialized():
        dist.init_process_group(
            backend="gloo", store=dist.HashStore(), rank=0, world_size=1
        )
    model = build_mcore_model(
        hf_config_or_path=hf_config,
        target_vocab_size=int(hf_config.vocab_size),
        for_export_meta=True,
    )
    target_shapes = {
        key: tuple(value.shape)
        for key, value in model.state_dict().items()
        if not key.endswith("_extra_state") and isinstance(value, torch.Tensor)
    }
    # DenseEMA deduplicates tied parameters, so skip the tied output head
    # and re-bind it to word_embeddings after assign-loading.
    if model.hf_config.tie_word_embeddings:
        target_shapes.pop("output_layer.weight", None)
    mapped = load_state(target_shapes)
    model.load_state_dict(mapped, strict=False, assign=True)
    if model.hf_config.tie_word_embeddings:
        model.output_layer.weight = model.embedding.word_embeddings.weight
    return export_hf_weights(model)


class MCoreBackboneOps(BackboneOps):
    """Megatron-Core packed varlen strategy."""

    backend = GenRecModelConfig.MEGATRON_CORE

    def __init__(
        self,
        param_dtype: torch.dtype,
        attn_kernel: str,
        mcore_cfg: Optional[MCoreConfig] = None,
    ) -> None:
        if attn_kernel not in _MCORE_ATTN_KERNELS:
            raise ValueError(
                "MEGATRON_CORE requires flash_attention_2 or flash_attention_3."
            )
        self._param_dtype = param_dtype
        self._attn_kernel = attn_kernel
        self._mcore_cfg = mcore_cfg

    def build(self, path: str, target_vocab_size: int) -> nn.Module:
        """Instantiate an MCore model via Megatron-Bridge."""
        return build_mcore_model(
            hf_config_or_path=path,
            target_vocab_size=target_vocab_size,
            param_dtype=self._param_dtype,
            attn_kernel=self._attn_kernel,
            mcore_cfg=self._mcore_cfg,
        )

    def hf_config(self, lm: nn.Module) -> PretrainedConfig:
        """Return the attached HF config."""
        return cast(PretrainedConfig, lm.hf_config)

    def input_embeddings(self, lm: nn.Module) -> nn.Module:
        """Return MCore's token embedding lookup table."""
        return cast(nn.Module, lm.embedding.word_embeddings)

    @staticmethod
    def _forward_packed(
        lm: nn.Module,
        embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen: int,
        keep: torch.Tensor,
        layout: Optional[SharedPrefixLayout] = None,
    ) -> torch.Tensor:
        rotary = lm.rotary_emb
        params = _genrec_packed_seq_params_cls()(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_k,
            max_seqlen_q=max_seqlen,
            max_seqlen_kv=max_seqlen,
            genrec_angles=packed_rotary_angles(rotary, embeds, position_ids),
            genrec_mscale=rotary.attention_scaling,
            genrec_layout=layout,
        )
        hidden = lm.decoder(
            hidden_states=embeds.unsqueeze(1),
            attention_mask=None,
            packed_seq_params=params,
        )[:, 0]
        weight = (
            lm.shared_embedding_or_output_weight()
            if lm.hf_config.tie_word_embeddings
            else None
        )
        return lm.output_layer(hidden[keep], weight=weight)[0]

    def causal_logits(
        self,
        lm: nn.Module,
        embeds: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        keep: torch.Tensor,
    ) -> torch.Tensor:
        """Run packed MCore causal forward and score ``keep`` positions."""
        position_ids = packed_position_ids(cu_seqlens, embeds.shape[0])
        flash_cu = cu_seqlens.to(torch.int32)
        return self._forward_packed(
            lm, embeds, position_ids, flash_cu, flash_cu, max_seqlen, keep
        )

    def shared_prefix_logits(
        self,
        lm: nn.Module,
        embeds: torch.Tensor,
        cu_seqlens: torch.Tensor,
        layout: SharedPrefixLayout,
    ) -> torch.Tensor:
        """Run packed MCore shared-prefix forward and score target positions."""
        del cu_seqlens
        return self._forward_packed(
            lm,
            embeds,
            layout.position_ids,
            layout.cu_seqlens_q,
            layout.cu_seqlens_k,
            layout.max_seqlen,
            layout.score_indices.flatten(),
            layout=layout,
        )

    def load_pretrained(self, lm: nn.Module, source: str) -> None:
        """Stream pretrained HF weights into ``lm`` with resized SID embeddings."""
        logger.info(
            f"streaming pretrained weights from [{source}] into MCore backbone."
        )
        load_hf_pretrained(lm, source)

    def load_hf_state(self, lm: nn.Module, state: Dict[str, torch.Tensor]) -> None:
        """Load an in-memory CPU HF state dict into ``lm`` via Megatron-Bridge."""
        load_hf_state_dict(lm, state)
