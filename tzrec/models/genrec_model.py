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

"""Shared causal-LM plumbing for generative recommendation models.

Builds the causal LM, resizes its vocabulary, wires slot projections and scores
the response window; a family subclass owns its forward and decode path.
``GenRecFrontEnd`` is the served half, the assembled prompt and the projected
slots, exported like any tzrec model beside the LM's HuggingFace weights.
"""

import inspect
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import torch
import torchmetrics
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from tzrec.acc import utils as acc_utils
from tzrec.datasets.utils import Batch
from tzrec.features.feature import BaseFeature
from tzrec.models.model import BaseModel
from tzrec.modules import shared_prefix_attention
from tzrec.modules.embedding import EmbeddingGroup
from tzrec.modules.prompt_projection import PromptProjection
from tzrec.modules.shared_prefix_attention import (
    PADDED_SDPA_ATTENTION,
    SHARED_PREFIX_ATTENTION,
    SharedPrefixLayout,
)
from tzrec.prompt.assembler import (
    CU_SEQLENS,
    HOLE_POSITIONS,
    HOLE_SLOT_COUNTS,
    INPUT_IDS,
)
from tzrec.prompt.hole_keys import HOLE_KEYS
from tzrec.prompt.types import CompiledPrompt, PromptPlan
from tzrec.protos.model_pb2 import FeatureGroupConfig, ModelConfig
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig
from tzrec.utils import env_util
from tzrec.utils.logging_util import logger

if TYPE_CHECKING:
    from tzrec.modules.mcore_backbone import MCoreBackbone

SLOT_EMBEDS = "slot_embeds"

_PARAM_DTYPE: Dict[int, torch.dtype] = {
    GenRecModelConfig.FP32: torch.float32,
    GenRecModelConfig.BF16: torch.bfloat16,
    GenRecModelConfig.FP16: torch.float16,
}

_REQUIRED_LM_ATTRS: Tuple[str, ...] = (
    "loss_function",
    "get_input_embeddings",
    "resize_token_embeddings",
)


@torch.fx.wrap
def _fx_wrapped_genrec_loss(
    model: "BaseGenRecModel", predictions: Dict[str, torch.Tensor]
) -> torch.Tensor:
    """Keep the shape-dependent SID target loss outside symbolic tracing.

    Args:
        model: model owning the LM loss and ignore index.
        predictions: logits and labels, plus per-target row weights for a SID
            response.

    Returns:
        Scalar cross entropy, averaging targets within each row first.
    """
    if "target_weights" not in predictions:
        return model.causal_lm_loss(
            logits=predictions["logits"],
            labels=predictions["labels"],
            vocab_size=model.lm.config.vocab_size,
            ignore_index=model._ignore_index,
        )
    logits, labels = predictions["logits"], predictions["labels"]
    if labels.shape[-1] != model._prompt.sid_space.num_levels:
        # a single-target window starts at the token before the response
        logits, labels = logits[:, :-1], labels[:, 1:]
    target_loss = (
        nn.functional.cross_entropy(
            logits.float().flatten(0, 1),
            labels.flatten(),
            ignore_index=model._ignore_index,
            reduction="none",
        )
        .view_as(labels)
        .mean(dim=-1)
    )
    weights = predictions["target_weights"]
    return (target_loss * weights).sum() / weights.sum()


class BaseGenRecModel(BaseModel):
    """A causal-LM backbone (HF or MCore) driven by a compiled prompt.

    Args:
        model_config: the model oneof.
        features: every created feature.
        labels: data_config label fields.
        sample_weights: optional sample weight fields.
        compiled_prompt: the compiled prompt; required.
        frontend_only: build only front-end weights and HF export metadata.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        features: List[BaseFeature],
        labels: List[str],
        sample_weights: Optional[List[str]] = None,
        compiled_prompt: Optional[CompiledPrompt] = None,
        frontend_only: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_config, features, labels, sample_weights, **kwargs)
        if compiled_prompt is None:
            raise ValueError(
                f"{type(self).__name__} needs a compiled prompt; call "
                f"compile_prompt(pipeline_config.prompt_config, features) and "
                f"pass it to _create_model."
            )
        if compiled_prompt.prompt_plan.logits_suffix_len is None:
            raise ValueError(
                f"{type(self).__name__}: the response is unbounded, so the "
                f"supervised window cannot be sized and predict would retain a "
                f"full (batch, length, vocab) logits tensor."
            )
        self._prompt = compiled_prompt
        cfg = self._model_config

        self._ignore_index = int(cfg.common.ignore_index)
        self.lm: nn.Module
        self._attn_kernel: str
        # the forward picks its layout from this: only the varlen kernel reads
        # cu_seq_lens, so every other kernel has to be handed padded rows
        self._attn_kernel = cfg.common.attn_kernel
        self._mcore: Optional["MCoreBackbone"] = None
        backbone_path = cfg.hf_model_name_or_path
        parameter_dtype = cfg.common.lm_parameter_dtype
        if frontend_only:
            # Preserve HF generation defaults without allocating backbone weights.
            with torch.device("meta"):
                self._init_hf_backbone(backbone_path, parameter_dtype, "eager")
        else:
            self.init_backbone(backbone_path, parameter_dtype, self._attn_kernel)
        self.init_input()

    def init_input(self) -> None:
        """Build the projected-slot embedding groups and projection modules."""
        self.embedding_group = EmbeddingGroup(
            self._features, list(self._prompt.projection_plan.feature_groups)
        )
        self.init_projections()

    def _init_hf_backbone(
        self,
        hf_model_name_or_path: str,
        lm_parameter_dtype: int,
        attn_kernel: str,
    ) -> None:
        """Assign an HF ``self.lm`` from config and resize its vocabulary."""
        config = AutoConfig.from_pretrained(hf_model_name_or_path)
        self.lm = AutoModelForCausalLM.from_config(
            config,
            attn_implementation=attn_kernel,
            torch_dtype=_PARAM_DTYPE[lm_parameter_dtype],
        )
        self._check_backbone_interfaces(hf_model_name_or_path)
        self.lm.resize_token_embeddings(
            self._prompt.sid_space.target_vocab_size, mean_resizing=False
        )

    @property
    def is_mcore_backend(self) -> bool:
        """Whether ``lm_backend`` is configured as ``MEGATRON_CORE``."""
        return self._model_config.common.lm_backend == GenRecModelConfig.MEGATRON_CORE

    def init_backbone(
        self,
        hf_model_name_or_path: str,
        lm_parameter_dtype: int,
        attn_kernel: str,
    ) -> None:
        """Assign ``self.lm`` from config, using HF or MCore per ``lm_backend``.

        Args:
            hf_model_name_or_path: hub id or local directory naming the
                architecture and cold-start weights.
            lm_parameter_dtype: dtype of the LM parameters.
            attn_kernel: attention implementation; MCore supports FA2 and FA3.
        """
        if not self.is_mcore_backend:
            self._init_hf_backbone(
                hf_model_name_or_path, lm_parameter_dtype, attn_kernel
            )
            return
        from tzrec.modules.mcore_backbone import MCoreBackbone

        self._mcore = MCoreBackbone(
            hf_config_or_path=hf_model_name_or_path,
            target_vocab_size=self._prompt.sid_space.target_vocab_size,
            param_dtype=_PARAM_DTYPE[lm_parameter_dtype],
            attn_kernel=attn_kernel,
            mcore_cfg=self._model_config.common.mcore,
        )
        self.lm = self._mcore.model

    @property
    def uses_varlen_attention(self) -> bool:
        """Whether the active backend consumes packed ``cu_seqlens`` directly."""
        return self._mcore is not None or self._attn_kernel == "flash_attention_2"

    @property
    def prefers_shared_prefix_layout(self) -> bool:
        """Whether single-target SID batches also use packed shared-prefix layout."""
        return self._mcore is not None

    def input_embeddings(self) -> nn.Module:
        """Return the backbone's token embedding lookup."""
        if self._mcore is not None:
            return self._mcore.input_embeddings()
        return self.lm.get_input_embeddings()

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project hidden states to vocabulary logits for the active backend."""
        if self._mcore is not None:
            return self._mcore.lm_head(hidden)
        return self.lm.get_output_embeddings()(hidden)

    def causal_lm_loss(self, **kwargs: Any) -> torch.Tensor:
        """Score a shifted text response using the backbone's loss function."""
        if self._mcore is not None:
            from transformers.loss.loss_utils import ForCausalLMLoss

            return ForCausalLMLoss(**kwargs)
        return self.lm.loss_function(**kwargs)

    def load_hf_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        """Load resized HF backbone weights into the active backend."""
        if self._mcore is not None:
            self._mcore.load_hf_state_dict(state)
            return
        self.lm.load_state_dict(state)

    def _forward_hf_shared_prefix(
        self,
        embeds: torch.Tensor,
        cu_seqlens: torch.Tensor,
        layout: SharedPrefixLayout,
    ) -> torch.Tensor:
        """Run HF's base decoder over shared-prefix multi-target segments."""
        if self._attn_kernel == "flash_attention_2":
            attention, attention_mask = SHARED_PREFIX_ATTENTION, None
            inputs_embeds = embeds.unsqueeze(0)
            position_ids = layout.position_ids.unsqueeze(0)
            token_mask = None
        else:
            attention = PADDED_SDPA_ATTENTION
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
        previous_attention = self.lm.config._attn_implementation
        self.lm.set_attn_implementation(attention)
        hidden = self.lm.base_model(
            inputs_embeds=inputs_embeds,
            attention_mask={"full_attention": attention_mask},
            position_ids=position_ids,
            use_cache=False,
            multi_target_layout=layout,
        ).last_hidden_state
        self.lm.set_attn_implementation(previous_attention)
        return hidden[0] if token_mask is None else hidden[token_mask]

    def forward_packed_logits(
        self,
        embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        keep: torch.Tensor,
    ) -> torch.Tensor:
        """Run packed varlen forward on HF or MCore and project ``keep`` positions."""
        if self._mcore is not None:
            hidden = self._mcore.forward_decoder(
                embeds, position_ids, cu_seqlens, max_seqlen
            )
            return self._mcore.lm_head(hidden[keep])
        outputs = self.lm(
            inputs_embeds=embeds.unsqueeze(0),
            attention_mask=None,
            position_ids=position_ids,
            use_cache=False,
            logits_to_keep=keep.reshape(-1),
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
        )
        return outputs.logits.reshape(keep.shape[0], keep.shape[1], -1)

    def forward_shared_prefix_logits(
        self,
        embeds: torch.Tensor,
        cu_seqlens: torch.Tensor,
        layout: SharedPrefixLayout,
    ) -> torch.Tensor:
        """Score packed shared-prefix target positions with the active backend."""
        if self._mcore is not None:
            hidden = self._mcore.forward_decoder(
                embeds,
                layout.position_ids,
                cu_seqlens,
                layout.max_seqlen,
                layout,
            )
            return self._mcore.lm_head(hidden[layout.score_indices])
        hidden = self._forward_hf_shared_prefix(embeds, cu_seqlens, layout)
        return self.lm_head(hidden[layout.score_indices])

    def _check_backbone_interfaces(self, hf_model_name_or_path: str) -> None:
        """Reject a backbone this model cannot drive.

        Args:
            hf_model_name_or_path: what named the architecture, for the message.

        Raises:
            ValueError: the backbone lacks an interface the forward or the
                banded decode needs.
        """
        missing = [name for name in _REQUIRED_LM_ATTRS if not hasattr(self.lm, name)]
        for name in ("vocab_size", "hidden_size"):
            if not hasattr(self.lm.config, name):
                missing.append(f"config.{name}")
        if "logits_to_keep" not in inspect.signature(type(self.lm).forward).parameters:
            missing.append("forward(logits_to_keep)")
        if missing:
            raise ValueError(
                f"{type(self).__name__}: {hf_model_name_or_path} builds "
                f"{type(self.lm).__name__}, which is missing {sorted(missing)}."
            )

    def init_projections(self) -> None:
        """One module per resolved id, aligned with ``prompt_plan.projected_slots``.

        Slots sharing a ``projection_name`` share a module by reference, so
        they must agree on ``group_total_dim``.
        """
        prompt_plan = self._prompt.prompt_plan
        projection_plan = self._prompt.projection_plan
        hidden_size = int(self.lm.config.hidden_size)

        modules_by_id: Dict[str, PromptProjection] = {}
        in_dims: Dict[str, int] = {}
        aligned_modules: List[PromptProjection] = []
        for seg in prompt_plan.projected_slots:
            module_id = projection_plan.slot_to_module[seg.slot_id]
            in_dim = self.embedding_group.group_total_dim(seg.name + seg.output_key)
            if module_id not in modules_by_id:
                modules_by_id[module_id] = PromptProjection(
                    projection_plan.projections[module_id], in_dim, hidden_size
                )
                in_dims[module_id] = in_dim
            elif in_dims[module_id] != in_dim:
                raise ValueError(
                    f"prompt slots sharing projection_name [{module_id}] have "
                    f"different group dims ({in_dims[module_id]} vs "
                    f"{in_dim}); they cannot share a module."
                )
            aligned_modules.append(modules_by_id[module_id])
        self.projections = nn.ModuleDict(modules_by_id)
        self._slot_projections = aligned_modules

    def hf_backbone(self) -> nn.Module:
        """The HF module decode, export, and checkpointing reach for."""
        if self._mcore is not None:
            raise ValueError("Export MEGATRON_CORE weights to HF before generation.")
        return self.lm

    def build_input(self, batch: Batch) -> torch.Tensor:
        """Build packed LM input embeddings and fill projected positions.

        Args:
            batch: carries the packed prompt in ``additional_infos``.

        Returns:
            ``(total_tokens, hidden_size)``.
        """
        ids = batch.additional_infos[INPUT_IDS]
        embeds = self.input_embeddings()(ids)
        if not self._prompt.prompt_plan.projected_slots:
            return embeds
        projected = project_slots(
            self.embedding_group,
            self._prompt.prompt_plan,
            self._slot_projections,
            batch,
            embeds.shape[-1],
        )
        # out of place: embeds carries grad from the embedding lookup
        return embeds.index_copy(
            0, batch.additional_infos[HOLE_POSITIONS], projected.to(embeds.dtype)
        )

    def init_loss(self) -> None:
        """No-op: the backbone owns the causal-LM loss."""
        return

    def loss(
        self, predictions: Dict[str, torch.Tensor], batch: Batch
    ) -> Dict[str, torch.Tensor]:
        """Score single responses or average independent SID losses per parent.

        Args:
            predictions: logits, labels and optional multi-target parent metadata.
            batch: the batch, unused.

        Returns:
            The named loss.
        """
        return {"ce_loss": _fx_wrapped_genrec_loss(self, predictions)}

    def init_metric(self) -> None:
        """Register a mean-CE metric for the eval loop."""
        self._metric_modules["ce_loss"] = torchmetrics.MeanMetric()

    def update_metric(
        self,
        predictions: Dict[str, torch.Tensor],
        batch: Batch,
        losses: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        """Update the mean-CE metric with this batch's loss.

        Args:
            predictions: what ``predict`` returned, unused.
            batch: the batch, unused.
            losses: the named losses the eval loop already computed.
        """
        if losses is not None:
            self._metric_modules["ce_loss"].update(losses["ce_loss"].detach())

    def update_train_metric(
        self, predictions: Dict[str, torch.Tensor], batch: Batch
    ) -> None:
        """No-op: nothing beyond the logged CE.

        Args:
            predictions: what ``predict`` returned.
            batch: the batch, unused.
        """
        return

    def init_from_pretrained(self) -> None:
        """Load HF weights once, on a cold start only."""
        source = self._model_config.hf_model_name_or_path
        if self._mcore is not None:
            logger.info(
                f"streaming pretrained weights from [{source}] into MCore backbone."
            )
            self._mcore.load_hf_pretrained(
                source=source,
                target_vocab_size=self._prompt.sid_space.target_vocab_size,
            )
            return
        logger.info(f"loading pretrained weights from [{source}].")
        pretrained = AutoModelForCausalLM.from_pretrained(source)
        pretrained.resize_token_embeddings(
            self._prompt.sid_space.target_vocab_size, mean_resizing=True
        )
        self.lm.load_state_dict(pretrained.state_dict())
        del pretrained


def project_slots(
    embedding_group: EmbeddingGroup,
    prompt_plan: PromptPlan,
    slot_projections: Sequence[nn.Module],
    batch: Batch,
    hidden_size: int,
) -> torch.Tensor:
    """Look every projected slot up and project it into the LM input space.

    Args:
        embedding_group: the model's prompt groups.
        prompt_plan: fixes the slot order.
        slot_projections: one module per projected slot, in the same order.
        batch: the batch to look up.
        hidden_size: the LM hidden size.

    Returns:
        ``(total_holes, hidden_size)`` in the order the assembler records holes:
        projected occurrence first, then sample.
    """
    grouped = embedding_group(batch)
    parts = [
        proj(grouped[seg.name + seg.output_key]).reshape(-1, hidden_size)
        for seg, proj in zip(prompt_plan.projected_slots, slot_projections)
    ]
    return parts[0] if len(parts) == 1 else torch.cat(parts)


class GenRecFrontEnd(nn.Module):
    """The served half of a genrec model, exported like any tzrec model.

    It shares the model's embedding group and projections, so under the
    inference wrapper their state-dict names are the checkpoint's and the LM is
    never loaded at export. ``predict`` returns the assembled prompt and the
    projected slot embeddings; an LLM engine gathers the LM's own table, scatters
    ``slot_embeds`` at ``hole_positions`` and decodes.

    The walk and the ``hole_keys`` fold both read the parsed feature dict, so
    under distributed embedding the dense stage must still receive every slot
    member's raw ``.values`` / ``.lengths`` / ``.key_lengths`` beside the
    looked-up embeddings.

    Args:
        model: the genrec model to serve.
    """

    def __init__(self, model: BaseGenRecModel) -> None:
        super().__init__()
        if (
            (acc_utils.is_aot() and not acc_utils.use_distributed_embedding())
            or acc_utils.is_trt()
            or env_util.use_rtp()
        ):
            raise ValueError(
                "the genrec front-end is exported with TorchScript or distributed "
                "AOT only: its prompt walk has data-dependent shapes, which "
                "non-distributed AOT, TRT and RTP export cannot capture. Set "
                "USE_DISTRIBUTED_EMBEDDING=1 for AOT, or unset ENABLE_AOT / "
                "ENABLE_TRT / USE_RTP."
            )
        self.embedding_group = model.embedding_group
        self.projections = model.projections
        self._slot_projections = list(model._slot_projections)
        self._prompt = model._prompt
        self._features = list(model.features)
        self._hidden_size = int(model.lm.config.hidden_size)

    @property
    def features(self) -> List[BaseFeature]:
        """The features the served prompt reads."""
        return self._features

    @property
    def feature_groups(self) -> List[FeatureGroupConfig]:
        """The groups derived for the projected slots."""
        return list(self._prompt.projection_plan.feature_groups)

    @property
    def compiled_prompt(self) -> CompiledPrompt:
        """The prompt the inference wrapper assembles before ``predict``."""
        return self._prompt

    def predict(self, batch: Batch) -> Dict[str, torch.Tensor]:
        """Return the assembled streams and the projected slot embeddings.

        Args:
            batch: carries the assembled prompt in ``additional_infos``.

        Returns:
            The serving contract's outputs.
        """
        infos = batch.additional_infos
        out = {
            INPUT_IDS: infos[INPUT_IDS],
            CU_SEQLENS: infos[CU_SEQLENS],
            HOLE_POSITIONS: infos[HOLE_POSITIONS],
            HOLE_KEYS: infos[HOLE_KEYS],
            HOLE_SLOT_COUNTS: infos[HOLE_SLOT_COUNTS],
        }
        if self._prompt.prompt_plan.projected_slots:
            out[SLOT_EMBEDS] = project_slots(
                self.embedding_group,
                self._prompt.prompt_plan,
                self._slot_projections,
                batch,
                self._hidden_size,
            )
        else:
            out[SLOT_EMBEDS] = torch.zeros(
                0, 0, dtype=torch.float32, device=infos[INPUT_IDS].device
            )
        return out
