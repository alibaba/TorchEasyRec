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

"""Megatron-Bridge backbone construction and weight loading for GenRec."""

import copy
import os
import tempfile
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, Tuple

import torch
from safetensors.torch import save_file
from torch import distributed as dist
from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig

from tzrec.models.genrec_model import _PARAM_DTYPE
from tzrec.modules.mcore.shared_prefix_attention import (
    MCoreSharedPrefixFlashAttention,
)
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig
from tzrec.protos.module_pb2 import MCoreConfig
from tzrec.utils.logging_util import logger


def validate_mcore_config(
    mcore_cfg: MCoreConfig,
    use_mcore: bool,
    attn_kernel: str,
) -> None:
    """Validate MCore options with ``lm_backend`` as the top-level switch."""
    if not use_mcore:
        if any(bool(v) for _, v in mcore_cfg.ListFields()):
            logger.warning(
                "lm_backend is HUGGING_FACE; ignoring mcore compute options."
            )
        return
    if attn_kernel not in ("flash_attention_2", "flash_attention_3"):
        raise ValueError(
            "MEGATRON_CORE requires flash_attention_2 or flash_attention_3."
        )
    if mcore_cfg.fused_norm:
        logger.info(
            "MEGATRON_CORE uses native Transformer Engine fused RMSNorm + Linear "
            "(TELayerNormColumnParallelLinear / TENorm) by default."
        )


def _enable_mlp_fp8(mlp: torch.nn.Module) -> None:
    """Use current-scaling FP8 for both linear operations in a dense MCore MLP."""
    from transformer_engine.common.recipe import Float8CurrentScaling, Format
    from transformer_engine.pytorch import fp8_autocast

    recipe = Float8CurrentScaling(fp8_format=Format.E4M3)
    original_forward = mlp.forward

    def fp8_forward(value: torch.Tensor, **kwargs: Any) -> Tuple[torch.Tensor, Any]:
        rows = value.size(0)
        padding = -rows % 16
        if padding:
            value = torch.nn.functional.pad(value, (0, 0, 0, 0, 0, padding))
        with fp8_autocast(enabled=True, fp8_recipe=recipe):
            output, bias = original_forward(value, **kwargs)
        if padding:
            output = output[:rows]
        return output, bias

    mlp.forward = fp8_forward


def _build_layer_spec(base_spec_fn: Any, cfg: Any, attn_kernel: str) -> Any:
    """Replace only ``core_attention`` in Megatron-Bridge's default LayerSpec."""
    from megatron.core.transformer.spec_utils import ModuleSpec

    spec = (
        base_spec_fn(cfg)
        if callable(base_spec_fn)
        else copy.deepcopy(base_spec_fn)
    )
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
def mcore_export_parallel_context() -> Iterator[None]:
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


def build_mcore_backbone(
    target_vocab_size: int,
    lm_parameter_dtype: int = GenRecModelConfig.FP32,
    attn_kernel: str = "flash_attention_2",
    mcore_cfg: Optional[MCoreConfig] = None,
    hf_model_name_or_path: Optional[str] = None,
    hf_config: Optional[PretrainedConfig] = None,
    for_export_meta: bool = False,
) -> Tuple[torch.nn.Module, Any]:
    """Build a standard MCore backbone via Megatron-Bridge with GenRec attention.

    Returns:
        ``(mcore_model, bridge)`` where ``mcore_model`` has ``.config`` (and
        ``.rotary_emb`` when not on ``meta``) attached.
    """
    from megatron.bridge import AutoBridge
    from megatron.core.process_groups_config import ProcessGroupCollection

    mcore_cfg = mcore_cfg or MCoreConfig()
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
        dtype=_PARAM_DTYPE[lm_parameter_dtype],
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
            "disable_parameter_transpose_cache": mcore_cfg.mlp_fp8,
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

    if not for_export_meta and mcore_cfg.mlp_fp8:
        for layer in mcore_model.decoder.layers:
            _enable_mlp_fp8(layer.mlp)

    mcore_model.config = resolved_config
    if not for_export_meta:
        mcore_model.rotary_emb = _build_hf_rotary_embedding(resolved_config)
    return mcore_model, bridge


def load_hf_pretrained_into_mcore(
    mcore_model: torch.nn.Module,
    bridge: Any,
    source: str,
    target_vocab_size: int,
) -> None:
    """Stream HF pretrained weights into an MCore model with SID vocab resizing."""
    from megatron.bridge.models.hf_pretrained import PreTrainedCausalLM

    if int(AutoConfig.from_pretrained(source).vocab_size) == target_vocab_size:
        bridge.load_hf_weights([mcore_model], hf_path=source)
        return

    bridge.load_hf_weights(
        [mcore_model],
        hf_path=source,
        allowed_mismatched_params=[
            "embedding.word_embeddings.weight",
            "output_layer.weight",
        ],
    )
    hf_state = PreTrainedCausalLM.from_pretrained(source).state
    skeleton = _meta_hf_model(mcore_model.config)
    vocab_targets = [
        ("model.embed_tokens.weight", mcore_model.embedding.word_embeddings.weight)
    ]
    if not getattr(mcore_model.config, "tie_word_embeddings", False):
        vocab_targets.append(("lm_head.weight", mcore_model.output_layer.weight))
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


def load_hf_state_dict_into_mcore(
    mcore_model: torch.nn.Module,
    bridge: Any,
    state: Dict[str, torch.Tensor],
) -> None:
    """Load an in-memory HF state dict into an MCore model via Megatron-Bridge."""
    with tempfile.TemporaryDirectory(prefix="tzrec_hf_state_") as tmp_dir:
        mcore_model.config.save_pretrained(tmp_dir)
        contiguous = {k: v.detach().cpu().contiguous() for k, v in state.items()}
        save_file(contiguous, os.path.join(tmp_dir, "model.safetensors"))
        bridge.load_hf_weights([mcore_model], hf_path=tmp_dir)
