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

from tzrec.modules.genrec.backbone.base_backbone import PARAM_DTYPE, BackboneAdapter
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig


def create_backbone_adapter(common: GenRecModelConfig) -> BackboneAdapter:
    """Build the ``BackboneAdapter`` matching ``common``."""
    param_dtype = PARAM_DTYPE[common.lm_parameter_dtype]
    if common.lm_backend == GenRecModelConfig.MEGATRON_CORE:
        from tzrec.modules.genrec.backbone.mcore_backbone import MCoreBackboneAdapter

        return MCoreBackboneAdapter(param_dtype, common.attn_kernel, common.mcore)

    from tzrec.modules.genrec.backbone.hf_backbone import (
        HFPaddedBackboneAdapter,
        HFVarlenBackboneAdapter,
    )

    if common.attn_kernel == "flash_attention_2":
        return HFVarlenBackboneAdapter(param_dtype, common.attn_kernel)
    return HFPaddedBackboneAdapter(param_dtype, common.attn_kernel)
