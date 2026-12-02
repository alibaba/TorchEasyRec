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

"""Megatron-Bridge backbone controller and HF weight bridge for GenRec."""

import copy
import os
import tempfile
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

import torch
from safetensors.torch import save_file
from torch import distributed as dist
from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig

from tzrec.modules.shared_prefix_attention import (
    MCoreSharedPrefixFlashAttention,
    SharedPrefixLayout,
    packed_rotary_angles,
)
from tzrec.protos.module_pb2 import MCoreConfig
from tzrec.utils.logging_util import logger


def _build_layer_spec(base_spec_fn: Any, cfg: Any, attn_kernel: str) -> Any:
    """Replace only ``core_attention`` in Megatron-Bridge's default LayerSpec."""
    from megatron.core.transformer.spec_utils import ModuleSpec

    spec = base_spec_fn(cfg) if callable(base_spec_fn) else copy.deepcopy(base_spec_fn)
    spec.submodules.self_attention.submodules.core_attention = ModuleSpec(
        module=MCoreSharedPrefixFlashAttention,
        params={"attn_kernel": attn_kernel},
    )
    return spec


def _ensure_single_rank_mpu() -> bool:
    """Initialize global Megatron parallel state to TP=PP=1 if missing or stale."""
    from megatron.core import parallel_state as mpu

    if mpu.model_parallel_is_initialized():
        try:
            dist.get_rank(group=mpu.get_pipeline_model_parallel_group())
            return False
        except ValueError:
            mpu.destroy_model_parallel()
    mpu.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
    )
    return True


@contextmanager
def _export_parallel_context() -> Iterator[None]:
    """Ensure distributed + Megatron parallel state exists for standalone export."""
    created_pg = not dist.is_initialized()
    if created_pg:
        dist.init_process_group(
            backend="gloo", store=dist.HashStore(), rank=0, world_size=1
        )
    created_mpu = _ensure_single_rank_mpu()
    try:
        yield
    finally:
        if created_mpu:
            from megatron.core import parallel_state as mpu

            if mpu.model_parallel_is_initialized():
                mpu.destroy_model_parallel()
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def _meta_hf_model(hf_config: PretrainedConfig) -> Any:
    """Instantiate a zero-storage HF model skeleton on the ``meta`` device."""
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(hf_config)


def _build_hf_rotary_embedding(hf_config: PretrainedConfig) -> torch.nn.Module:
    """Build the matching HF rotary embedding module for any causal LM config."""
    return type(_meta_hf_model(hf_config).model.rotary_emb)(config=hf_config)


class MCoreBackbone:
    """Megatron-Bridge backed MCore model controller and HF weight bridge.

    Kept as a plain controller (not an ``nn.Module``) so attaching ``self.model``
    directly to ``BaseGenRecModel.lm`` preserves DCP parameter key prefixes.
    """

    @staticmethod
    def validate_config(mcore_cfg: MCoreConfig, attn_kernel: str) -> None:
        """Validate MCore compute options and attention kernel."""
        if attn_kernel not in ("flash_attention_2", "flash_attention_3"):
            raise ValueError(
                "MEGATRON_CORE requires flash_attention_2 or flash_attention_3."
            )
        if mcore_cfg.fused_norm:
            logger.info(
                "MEGATRON_CORE uses native Transformer Engine fused RMSNorm + Linear "
                "(TELayerNormColumnParallelLinear / TENorm) by default."
            )

    @classmethod
    def export_hf_from_loader(
        cls,
        hf_config: PretrainedConfig,
        load_state: Callable[[Dict[str, Tuple[int, ...]]], Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Load MCore weights onto a meta skeleton and export them as HF tensors."""
        with _export_parallel_context():
            mcore = cls(
                target_vocab_size=int(hf_config.vocab_size),
                hf_config=hf_config,
                for_export_meta=True,
            )
            target_shapes = {
                key: tuple(value.shape)
                for key, value in mcore.model.state_dict().items()
                if not key.endswith("_extra_state") and isinstance(value, torch.Tensor)
            }
            mapped = load_state(target_shapes)
            mcore.model.load_state_dict(mapped, strict=False, assign=True)
            return mcore.export_hf_weights()

    def __init__(
        self,
        target_vocab_size: int,
        param_dtype: torch.dtype = torch.float32,
        attn_kernel: str = "flash_attention_2",
        mcore_cfg: Optional[MCoreConfig] = None,
        hf_model_name_or_path: Optional[str] = None,
        hf_config: Optional[PretrainedConfig] = None,
        for_export_meta: bool = False,
    ) -> None:
        from megatron.bridge import AutoBridge
        from megatron.core.process_groups_config import ProcessGroupCollection

        mcore_cfg = mcore_cfg or MCoreConfig()
        self.validate_config(mcore_cfg, attn_kernel)
        if hf_config is None:
            if not hf_model_name_or_path:
                raise ValueError(
                    "Either hf_model_name_or_path or hf_config must be provided."
                )
            resolved_config = AutoConfig.from_pretrained(hf_model_name_or_path)
        else:
            resolved_config = copy.deepcopy(hf_config)

        if getattr(resolved_config, "use_sliding_window", False):
            raise ValueError("MEGATRON_CORE does not support sliding-window attention.")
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

        _ensure_single_rank_mpu()
        provider._pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        mcore_model: Any = provider.provide(pre_process=True, post_process=True)
        mcore_model.config = resolved_config
        if not for_export_meta:
            mcore_model.rotary_emb = _build_hf_rotary_embedding(resolved_config)

        self.bridge: Any = bridge
        self.model: Any = mcore_model

    def input_embeddings(self) -> torch.nn.Module:
        """Return MCore's token embedding lookup table."""
        return self.model.embedding.word_embeddings

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Run MCore's output_layer, unpacking ``(logits, bias)`` tuples."""
        out = self.model.output_layer(hidden)
        return out[0] if isinstance(out, tuple) else out

    def forward_decoder(
        self,
        embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        layout: Optional[SharedPrefixLayout] = None,
    ) -> torch.Tensor:
        """Run MCore's decoder over packed positions and optional layout."""
        from megatron.core.packed_seq_params import PackedSeqParams

        params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens if layout is None else layout.cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens if layout is None else layout.cu_seqlens_k,
            max_seqlen_q=max_seqlen,
            max_seqlen_kv=max_seqlen,
        )
        rotary = self.model.rotary_emb
        params.genrec_angles = packed_rotary_angles(rotary, embeds, position_ids)
        params.genrec_mscale = rotary.attention_scaling
        params.genrec_layout = layout
        return self.model.decoder(
            hidden_states=embeds.unsqueeze(1),
            attention_mask=None,
            packed_seq_params=params,
        )[:, 0]

    def load_hf_pretrained(self, source: str, target_vocab_size: int) -> None:
        """Stream HF pretrained weights into MCore with SID vocab resizing."""
        from megatron.bridge.models.hf_pretrained import PreTrainedCausalLM

        if int(AutoConfig.from_pretrained(source).vocab_size) == target_vocab_size:
            self.bridge.load_hf_weights([self.model], hf_path=source)
            return

        self.bridge.load_hf_weights(
            [self.model],
            hf_path=source,
            allowed_mismatched_params=[
                "embedding.word_embeddings.weight",
                "output_layer.weight",
            ],
        )
        hf_state = PreTrainedCausalLM.from_pretrained(source).state
        skeleton = _meta_hf_model(self.model.config)
        vocab_targets = [
            ("model.embed_tokens.weight", self.model.embedding.word_embeddings.weight)
        ]
        if not getattr(self.model.config, "tie_word_embeddings", False):
            vocab_targets.append(("lm_head.weight", self.model.output_layer.weight))
        with torch.no_grad():
            for hf_key, dst in vocab_targets:
                if hf_key not in hf_state:
                    if hf_key == "lm_head.weight":
                        continue
                    raise KeyError(f"{hf_key} not found in HF weights at [{source}].")
                emb = torch.nn.Embedding.from_pretrained(hf_state[hf_key])
                resized = skeleton._get_resized_embeddings(
                    emb, new_num_tokens=target_vocab_size, mean_resizing=True
                ).weight
                dst.copy_(resized.to(device=dst.device, dtype=dst.dtype))

    def load_hf_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        """Load an in-memory HF state dict into MCore via Megatron-Bridge."""
        with tempfile.TemporaryDirectory(prefix="tzrec_hf_state_") as tmp_dir:
            self.model.config.save_pretrained(tmp_dir)
            contiguous = {k: v.detach().cpu().contiguous() for k, v in state.items()}
            save_file(contiguous, os.path.join(tmp_dir, "model.safetensors"))
            self.bridge.load_hf_weights([self.model], hf_path=tmp_dir)

    def export_hf_weights(self) -> Dict[str, torch.Tensor]:
        """Export current MCore parameters as a CPU HF state dict via Bridge."""
        return dict(
            self.bridge.export_hf_weights([self.model], cpu=True, show_progress=False)
        )
