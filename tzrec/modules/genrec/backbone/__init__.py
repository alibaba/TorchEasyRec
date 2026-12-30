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

"""Factory for GenRec backbone adapters with lazy backend imports."""

from importlib.util import find_spec

from tzrec.modules.genrec.backbone.base_backbone import PARAM_DTYPE, BackboneAdapter
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig
from tzrec.utils.logging_util import logger


def resolve_inference_attn_kernel(attn_kernel: str) -> str:
    """Select an HF decoding kernel for the configured training kernel."""
    if attn_kernel == "flash_attention_3":
        attn_kernel = "flash_attention_2" if find_spec("flash_attn") else "sdpa"
        logger.warning(f"flash_attention_3 is MCore-only, decoding with {attn_kernel}.")
    return attn_kernel


def create_backbone_adapter(
    common: GenRecModelConfig, *, is_inference: bool = False
) -> BackboneAdapter:
    """Use HF for decoding and the configured backend for training and evaluation."""
    param_dtype = PARAM_DTYPE[common.lm_parameter_dtype]
    backend = common.lm_backend
    attn_kernel = common.attn_kernel
    if is_inference:
        backend = GenRecModelConfig.HUGGING_FACE
        attn_kernel = resolve_inference_attn_kernel(attn_kernel)

    if backend == GenRecModelConfig.MEGATRON_CORE:
        from tzrec.modules.genrec.backbone.mcore_backbone import MCoreBackboneAdapter

        return MCoreBackboneAdapter(param_dtype, attn_kernel, common.mcore)

    from tzrec.modules.genrec.backbone.hf_backbone import (
        HFPaddedBackboneAdapter,
        HFVarlenBackboneAdapter,
    )

    if attn_kernel == "flash_attention_2":
        return HFVarlenBackboneAdapter(param_dtype, attn_kernel)
    return HFPaddedBackboneAdapter(param_dtype, attn_kernel)
