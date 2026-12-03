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

"""Abstract backbone strategy interface for GenRec causal-LM backends."""

import abc
from typing import Dict

import torch
from torch import nn
from transformers import PretrainedConfig

from tzrec.modules.genrec.shared_prefix_attention import SharedPrefixLayout
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig

PARAM_DTYPE: Dict[int, torch.dtype] = {
    GenRecModelConfig.FP32: torch.float32,
    GenRecModelConfig.BF16: torch.bfloat16,
    GenRecModelConfig.FP16: torch.float16,
}


class BackboneOps(abc.ABC):
    """Stateless strategy encapsulating HF / MCore backbone differences.

    Kept outside ``nn.Module`` so ``BaseGenRecModel.lm`` keeps its raw DCP
    state-dict key prefixes unchanged across checkpoints.
    """

    backend: "GenRecModelConfig.LMBackend"

    @abc.abstractmethod
    def build(self, path: str, target_vocab_size: int) -> nn.Module:
        """Instantiate the backbone module and resize its vocabulary."""

    @abc.abstractmethod
    def hf_config(self, lm: nn.Module) -> PretrainedConfig:
        """Return the HF config used for weight conversion and export."""

    @abc.abstractmethod
    def input_embeddings(self, lm: nn.Module) -> nn.Module:
        """Return the token embedding lookup table."""

    @abc.abstractmethod
    def causal_logits(
        self,
        lm: nn.Module,
        embeds: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        keep: torch.Tensor,
    ) -> torch.Tensor:
        """Run single-target/token causal forward and score ``keep`` positions."""

    @abc.abstractmethod
    def shared_prefix_logits(
        self,
        lm: nn.Module,
        embeds: torch.Tensor,
        cu_seqlens: torch.Tensor,
        layout: SharedPrefixLayout,
    ) -> torch.Tensor:
        """Run shared-prefix multi-target forward and score target positions."""

    @abc.abstractmethod
    def load_pretrained(self, lm: nn.Module, source: str) -> None:
        """Load HF pretrained weights on a cold start with SID vocab resizing."""

    @abc.abstractmethod
    def load_hf_state(self, lm: nn.Module, state: Dict[str, torch.Tensor]) -> None:
        """Load an in-memory CPU HF state dict into ``lm``."""

    def hf_backbone(self, lm: nn.Module) -> nn.Module:
        """Return the HF module for generation, or raise if not HF-backed."""
        del lm
        backend_name = GenRecModelConfig.LMBackend.Name(self.backend)
        raise ValueError(f"Export {backend_name} weights to HF before generation.")
