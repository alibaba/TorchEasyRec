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
the response; a family subclass owns its forward and decode path.
``GenRecFrontEnd`` is the served half, the assembled prompt and the projected
slots, exported like any tzrec model beside the LM's HuggingFace weights.
"""

import inspect
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import torchmetrics
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from tzrec.acc import utils as acc_utils
from tzrec.datasets.utils import Batch
from tzrec.features.feature import BaseFeature
from tzrec.models.model import BaseModel
from tzrec.modules.embedding import EmbeddingGroup
from tzrec.modules.prompt_projection import PromptProjection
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

SLOT_EMBEDS = "slot_embeds"

_PARAM_DTYPE: Dict[int, torch.dtype] = {
    GenRecModelConfig.FP32: torch.float32,
    GenRecModelConfig.BF16: torch.bfloat16,
    GenRecModelConfig.FP16: torch.float16,
}

_REQUIRED_LM_ATTRS: Tuple[str, ...] = (
    "get_input_embeddings",
    "get_output_embeddings",
    "resize_token_embeddings",
)


@torch.fx.wrap
def _fx_wrapped_genrec_loss(
    predictions: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Keep the response loss outside symbolic tracing.

    Every forward returns the same aligned pair: one (pairs, vocab) score and
    one label per supervised token. A SID response with several targets per row
    also carries the per-token weight of its target.

    Args:
        predictions: logits, labels and optional per-token loss weights.

    Returns:
        Scalar cross entropy over the supervised tokens.
    """
    logits, labels = predictions["logits"], predictions["labels"]
    if "loss_weights" not in predictions:
        return nn.functional.cross_entropy(logits.float(), labels, reduction="mean")
    weights = predictions["loss_weights"]
    if weights.ndim == 0:
        return nn.functional.cross_entropy(logits.float(), labels, reduction="mean")
    loss = nn.functional.cross_entropy(logits.float(), labels, reduction="none")
    return (loss * weights).sum() / weights.sum()


def _split_parameter(
    state_dict: Dict[str, Any],
    key: str,
    expected_shape: Tuple[int, ...],
    base: nn.Parameter,
    new: nn.Parameter,
    strict: bool,
    missing_keys: List[str],
    error_msgs: List[str],
) -> None:
    """Copy one checkpoint tensor into its frozen base and trainable new halves."""
    tensor = state_dict.pop(key, None)
    if tensor is None:
        if strict:
            missing_keys.append(key)
        return
    if tuple(tensor.shape) != expected_shape:
        error_msgs.append(
            f"size mismatch for {key}: copying a param with shape "
            f"{tuple(tensor.shape)} from checkpoint, the shape in current model "
            f"is {expected_shape}."
        )
        return
    with torch.no_grad():
        split = base.shape[0]
        base.copy_(tensor[:split])
        new.copy_(tensor[split:])


class _SplitVocabEmbedding(nn.Module):
    """An embedding whose old and new vocabulary rows are separate parameters.

    Only ``new_weight`` asks for gradients, so DDP, the optimizer and its state
    never see the frozen base rows. The module still serializes as one standard
    ``weight`` tensor, keeping the checkpoint HF-compatible.

    Args:
        embedding: the embedding to split.
        base_vocab_size: rows kept in ``base_weight``.
    """

    def __init__(self, embedding: nn.Embedding, base_vocab_size: int) -> None:
        super().__init__()
        if (
            embedding.max_norm is not None
            or embedding.scale_grad_by_freq
            or embedding.sparse
        ):
            raise ValueError(
                "_SplitVocabEmbedding needs a plain embedding, got max_norm="
                f"{embedding.max_norm}, scale_grad_by_freq="
                f"{embedding.scale_grad_by_freq}, sparse={embedding.sparse}."
            )
        if not 0 < base_vocab_size < embedding.num_embeddings:
            raise ValueError(
                f"_SplitVocabEmbedding: base_vocab_size {base_vocab_size} must "
                f"be inside (0, {embedding.num_embeddings})."
            )
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        self.padding_idx = embedding.padding_idx
        self._base = base_vocab_size
        weight = embedding.weight
        self.base_weight = nn.Parameter(
            weight[:base_vocab_size].detach().clone(), requires_grad=False
        )
        self.new_weight = nn.Parameter(
            weight[base_vocab_size:].detach().clone(), requires_grad=True
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed ids through the half that owns each row."""
        base_ids = input_ids.clamp(max=self._base - 1)
        new_ids = (input_ids - self._base).clamp(min=0)
        new_padding_idx = None
        if self.padding_idx is not None and self.padding_idx >= self._base:
            new_padding_idx = self.padding_idx - self._base
        base_out = F.embedding(base_ids, self.base_weight)
        new_out = F.embedding(new_ids, self.new_weight, padding_idx=new_padding_idx)
        return torch.where((input_ids >= self._base).unsqueeze(-1), new_out, base_out)

    def _save_to_state_dict(
        self, destination: Dict[str, Any], prefix: str, keep_vars: bool
    ) -> None:
        weight = torch.cat((self.base_weight, self.new_weight), dim=0)
        destination[prefix + "weight"] = weight if keep_vars else weight.detach()

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        _split_parameter(
            state_dict,
            prefix + "weight",
            (self.num_embeddings, self.embedding_dim),
            self.base_weight,
            self.new_weight,
            strict,
            missing_keys,
            error_msgs,
        )


class _SplitVocabLinear(nn.Module):
    """A vocabulary projection whose old and new rows are separate parameters.

    A tied projection reads the split input embedding through an unregistered
    tuple, so it adds no duplicate parameter while the two still share storage
    after a device or dtype move.

    Args:
        linear: the output projection to split.
        base_vocab_size: rows kept in ``base_weight``.
        tied_embedding: the split input embedding whose weights this projection
            shares, or None when the two are untied.
    """

    def __init__(
        self,
        linear: nn.Linear,
        base_vocab_size: int,
        tied_embedding: Optional[_SplitVocabEmbedding] = None,
    ) -> None:
        super().__init__()
        if not 0 < base_vocab_size < linear.out_features:
            raise ValueError(
                f"_SplitVocabLinear: base_vocab_size {base_vocab_size} must be "
                f"inside (0, {linear.out_features})."
            )
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self._base = base_vocab_size
        # a tuple keeps the shared embedding out of _modules, so DMP moves the
        # parameters once and state_dict/optimizer do not see them twice
        self._tied = (tied_embedding,) if tied_embedding is not None else None
        if tied_embedding is None:
            self.base_weight = nn.Parameter(
                linear.weight[:base_vocab_size].detach().clone(),
                requires_grad=False,
            )
            self.new_weight = nn.Parameter(
                linear.weight[base_vocab_size:].detach().clone(),
                requires_grad=True,
            )
        self.base_bias: Optional[nn.Parameter] = None
        self.new_bias: Optional[nn.Parameter] = None
        if linear.bias is not None:
            self.base_bias = nn.Parameter(
                linear.bias[:base_vocab_size].detach().clone(),
                requires_grad=False,
            )
            self.new_bias = nn.Parameter(
                linear.bias[base_vocab_size:].detach().clone(),
                requires_grad=True,
            )
        else:
            self.bias = None

    def _weights(self) -> Tuple[nn.Parameter, nn.Parameter]:
        """The base and new weight halves, shared when the projection is tied."""
        if self._tied is not None:
            embedding = self._tied[0]
            return embedding.base_weight, embedding.new_weight
        return self.base_weight, self.new_weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project through both halves and concatenate the logits."""
        base_weight, new_weight = self._weights()
        base_logits = F.linear(x, base_weight, self.base_bias)
        new_logits = F.linear(x, new_weight, self.new_bias)
        return torch.cat((base_logits, new_logits), dim=-1)

    def _save_to_state_dict(
        self, destination: Dict[str, Any], prefix: str, keep_vars: bool
    ) -> None:
        base_weight, new_weight = self._weights()
        weight = torch.cat((base_weight, new_weight), dim=0)
        destination[prefix + "weight"] = weight if keep_vars else weight.detach()
        if self.base_bias is not None:
            assert self.new_bias is not None
            bias = torch.cat((self.base_bias, self.new_bias), dim=0)
            destination[prefix + "bias"] = bias if keep_vars else bias.detach()

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        base_weight, new_weight = self._weights()
        _split_parameter(
            state_dict,
            prefix + "weight",
            (self.out_features, self.in_features),
            base_weight,
            new_weight,
            strict,
            missing_keys,
            error_msgs,
        )
        if self.base_bias is not None:
            assert self.new_bias is not None
            _split_parameter(
                state_dict,
                prefix + "bias",
                (self.out_features,),
                self.base_bias,
                self.new_bias,
                strict,
                missing_keys,
                error_msgs,
            )


class BaseGenRecModel(BaseModel):
    """An HF backbone driven by a compiled prompt.

    Args:
        model_config: the model oneof.
        features: every created feature.
        labels: data_config label fields.
        sample_weights: optional sample weight fields.
        compiled_prompt: the compiled prompt; required.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        features: List[BaseFeature],
        labels: List[str],
        sample_weights: Optional[List[str]] = None,
        compiled_prompt: Optional[CompiledPrompt] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_config, features, labels, sample_weights, **kwargs)
        if compiled_prompt is None:
            raise ValueError(
                f"{type(self).__name__} needs a compiled prompt; call "
                f"compile_prompt(pipeline_config.prompt_config, features) and "
                f"pass it to _create_model."
            )
        self._prompt = compiled_prompt
        cfg = self._model_config

        self.lm: nn.Module
        self._attn_kernel: str
        # the forward picks its layout from this: only the varlen kernel reads
        # cu_seq_lens, so every other kernel has to be handed padded rows
        self._attn_kernel = cfg.common.attn_kernel
        self.init_backbone(
            cfg.hf_model_name_or_path,
            cfg.common.lm_parameter_dtype,
            cfg.common.attn_kernel,
        )
        # Every run replaces this initialization from pretrained or DCP weights.
        self.lm.resize_token_embeddings(
            compiled_prompt.sid_space.target_vocab_size, mean_resizing=False
        )
        self._apply_lm_train_mode()
        self.init_input()

    def init_input(self) -> None:
        """Build the projected-slot embedding groups and projection modules."""
        self.embedding_group = EmbeddingGroup(
            self._features, list(self._prompt.projection_plan.feature_groups)
        )
        self.init_projections()

    def init_backbone(
        self,
        hf_model_name_or_path: str,
        lm_parameter_dtype: int,
        attn_kernel: str,
    ) -> None:
        """Assign ``self.lm`` from config, so HF weights load only on cold start.

        Args:
            hf_model_name_or_path: hub id or local directory naming the
                architecture and cold-start weights.
            lm_parameter_dtype: dtype of the LM parameters.
            attn_kernel: transformers attn_implementation name.
        """
        config = AutoConfig.from_pretrained(hf_model_name_or_path)
        self.lm = AutoModelForCausalLM.from_config(
            config,
            attn_implementation=attn_kernel,
            torch_dtype=_PARAM_DTYPE[lm_parameter_dtype],
        )
        self._check_backbone_interfaces(hf_model_name_or_path)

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
        """The HF module export and checkpointing reach for."""
        return self.lm

    def build_input(self, batch: Batch) -> torch.Tensor:
        """Build packed LM input embeddings and fill projected positions.

        Args:
            batch: carries the packed prompt in ``additional_infos``.

        Returns:
            ``(total_tokens, hidden_size)``.
        """
        ids = batch.additional_infos[INPUT_IDS]
        embeds = self.lm.get_input_embeddings()(ids)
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
        return {"ce_loss": _fx_wrapped_genrec_loss(predictions)}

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
        logger.info(f"loading pretrained weights from [{source}].")
        pretrained = AutoModelForCausalLM.from_pretrained(source)
        pretrained.resize_token_embeddings(
            self._prompt.sid_space.target_vocab_size, mean_resizing=True
        )
        self.lm.load_state_dict(pretrained.state_dict())
        del pretrained

    def _apply_lm_train_mode(self) -> None:
        """Split the vocabulary projections under NEW_TOKENS_ONLY.

        The base rows become a frozen parameter and the appended rows a
        trainable one, so only the new rows get gradients, DDP buckets and
        optimizer state.
        """
        if self._model_config.common.lm_train_mode != GenRecModelConfig.NEW_TOKENS_ONLY:
            return
        for setter in ("set_input_embeddings", "set_output_embeddings"):
            if not hasattr(self.lm, setter):
                raise ValueError(
                    f"{type(self).__name__}: {type(self.lm).__name__} has no "
                    f"{setter}, which NEW_TOKENS_ONLY needs to split the "
                    f"vocabulary."
                )
        input_embeddings = self.lm.get_input_embeddings()
        output_embeddings = self.lm.get_output_embeddings()
        tied = (
            output_embeddings is not None
            and output_embeddings.weight is input_embeddings.weight
        )
        base_vocab_size = int(self._prompt.sid_space.base_vocab_size)
        self.lm.requires_grad_(False)
        split_input = _SplitVocabEmbedding(input_embeddings, base_vocab_size)
        self.lm.set_input_embeddings(split_input)
        if output_embeddings is not None:
            split_output = _SplitVocabLinear(
                output_embeddings,
                base_vocab_size,
                tied_embedding=split_input if tied else None,
            )
            self.lm.set_output_embeddings(split_output)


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
        model._prompt.prompt_plan.check_sid_serving("export")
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
