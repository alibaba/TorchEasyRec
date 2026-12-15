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

"""Decoder-only training with HF or MCore, and decode over an HF causal LM.

This subclass asks the backbone for the hidden states of exactly the supervised
positions, so a full (batch, length, vocab) logits tensor is never materialized,
and it decodes by prefilling once and stepping a self-attention cache.

The MCore branch reuses packed FlashAttention and supervised positions.
For HF, ``init_backbone`` checks the interfaces both paths need. A backbone whose
forward has no ``logits_to_keep``, or which returns a legacy tuple cache, is
not supported; Qwen2.5/Qwen3 are what CI covers.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from tzrec.datasets.utils import Batch
from tzrec.features.feature import BaseFeature
from tzrec.models.genrec_model import BaseGenRecModel
from tzrec.modules.beam_cache import create_beam_cache
from tzrec.modules.dynamic_beam import capped_beam_widths, dynamic_beam_search
from tzrec.modules.genrec import shared_prefix_attention
from tzrec.modules.genrec.shared_prefix_attention import build_shared_prefix_layout
from tzrec.prompt.assembler import (
    CU_SEQLENS,
    INPUT_IDS,
    MAX_SEQLEN,
    RESPONSE_LENGTHS,
)
from tzrec.prompt.types import CompiledPrompt, ResponseType, SlotSeg
from tzrec.protos.model_pb2 import ModelConfig
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig


class GenRecCausalLMModel(BaseGenRecModel):
    """A causal LM driven by a compiled prompt and the selected compute backend.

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
        super().__init__(
            model_config,
            features,
            labels,
            sample_weights,
            compiled_prompt=compiled_prompt,
            **kwargs,
        )
        common = self._model_config.common
        self._generated_sids_key = common.generated_sids_key
        self._read_beam_config(common)
        self._response_type = self._prompt.prompt_plan.response_type

    def _read_beam_config(self, common: GenRecModelConfig) -> None:
        """Parse the decode knobs; the schedule must match the codebook.

        Args:
            common: the shared model config.
        """
        space = self._prompt.sid_space
        self._bands: List[Tuple[int, int]] = list(zip(space.band_lo, space.band_hi))
        self._capped_widths = resolve_beam_config(common, space.codebook)

    def set_is_inference(self, is_inference: bool) -> None:
        """Refuse inference for a token response or a pre-tokenized prompt slot.

        Args:
            is_inference: whether the model is entering inference.

        Raises:
            ValueError: a TOKEN_IDS response or an input_type TOKEN_IDS body
                slot is set to inference. Every export and predict entry point
                flips this flag before wrapping, so the refusal lands before
                any artifact is written.
        """
        if is_inference and self._response_type is not ResponseType.SID_CODES:
            raise ValueError(
                "token response inference is not implemented; a response_type "
                "TOKEN_IDS model supports training and evaluation only."
            )
        if is_inference and any(
            isinstance(seg, SlotSeg) and seg.is_token_ids
            for seg in self._prompt.prompt_plan.segments
        ):
            raise ValueError(
                "pre-tokenized prompt inference is not implemented; an "
                "input_type TOKEN_IDS model supports training and evaluation only."
            )
        super().set_is_inference(is_inference)

    def predict(self, batch: Batch) -> Dict[str, torch.Tensor]:
        """Run teacher-forced loss or inference decode over the assembled stream.

        Args:
            batch: carries the packed prompt in ``additional_infos``.

        Returns:
            The aligned logits and labels when training, the decoded SIDs
            otherwise.
        """
        # outside the leaf on both paths, so the pipeline can prefetch it
        embeds = self.build_input(batch)
        if self.is_inference:
            return {self._generated_sids_key: _fx_wrapped_generate(self, embeds, batch)}
        predictions = _fx_wrapped_forward(self, embeds, batch)
        keys = ("logits", "labels")
        if self._response_type is ResponseType.SID_CODES:
            keys += ("loss_weights",)
        return {key: predictions[key] for key in keys}

    def _sid_response_forward(
        self, embeds: torch.Tensor, batch: Batch
    ) -> Dict[str, torch.Tensor]:
        """Score a SID response, single or multi-target per row.

        A row whose response length is not a multiple of the codebook levels
        holds no complete SID, so it is dropped here before either path runs.

        Args:
            embeds: packed embeddings of the whole assembled prompt.
            batch: carries the row boundaries and response lengths.

        Returns:
            One score and label per supervised SID token, plus the token's loss
            weight: the scalar one for a single target per row, else the row's
            reciprocal target count.

        Raises:
            ValueError: no valid SID target remains in the batch.
        """
        num_levels = self._prompt.sid_space.num_levels
        lengths = batch.additional_infos[RESPONSE_LENGTHS]
        lengths = lengths.masked_fill(lengths % num_levels != 0, 0)
        batch.additional_infos[RESPONSE_LENGTHS] = lengths
        max_length = int(lengths.max())
        if max_length == 0:
            raise ValueError("No valid SID targets remain in this batch.")
        if max_length > num_levels:
            return self._multi_target_sid_forward(embeds, batch)
        predictions = self._causal_response_forward(embeds, batch)
        return {
            "logits": predictions["logits"],
            "labels": predictions["labels"],
            "loss_weights": predictions["logits"].new_ones(()),
        }

    def _multi_target_sid_forward(
        self, embeds: torch.Tensor, batch: Batch
    ) -> Dict[str, torch.Tensor]:
        """Score independent SID branches over one prompt per row.

        FA2 keeps the batch packed; other kernels run left-padded SDPA whose
        per-row mask hides each target from its siblings. Every target token
        carries its row's reciprocal target count, so rows weigh equally
        however many targets they hold.

        Args:
            embeds: packed embeddings, retaining one prefix per row.
            batch: existing assembler row boundaries and response lengths.

        Returns:
            One score and label per supervised SID token, and the token's loss
            weight.
        """
        infos = batch.additional_infos
        num_levels = self._prompt.sid_space.num_levels
        layout = build_shared_prefix_layout(
            infos[CU_SEQLENS],
            infos[RESPONSE_LENGTHS],
            embeds.shape[0],
            num_levels,
        )
        return {
            "logits": self._backbone_adapter.shared_prefix_logits(
                self.lm, embeds, layout
            ),
            "labels": infos[INPUT_IDS][layout.label_indices.flatten()],
            "loss_weights": layout.target_weights.repeat_interleave(num_levels),
        }

    def _causal_response_forward(
        self, embeds: torch.Tensor, batch: Batch
    ) -> Dict[str, torch.Tensor]:
        """Score a response tail as one autoregressive token sequence.

        This serves both a token response and a single-target SID response:
        every label is supervised by the packed position before it, so the LM
        head runs on exactly those positions and logits never grow to
        ``(batch, max_response, vocab)``.

        Args:
            embeds: packed embeddings of the whole assembled prompt.
            batch: carries the row boundaries, response lengths and labels.

        Returns:
            ``(total_response, vocab)`` logits and ``(total_response,)`` labels.

        Raises:
            ValueError: no row in the batch carries a response token.
        """
        infos = batch.additional_infos
        cu_seqlens = infos[CU_SEQLENS]
        response_lengths = infos[RESPONSE_LENGTHS]
        # one host read sizes the varlen call and the index math below
        max_seqlen, total_response = torch.stack(
            (infos[MAX_SEQLEN], response_lengths.sum())
        ).tolist()
        if total_response == 0:
            raise ValueError("No response tokens remain in this batch.")
        # each label is the response token at its packed index and each score
        # is the packed position before it, which the assembler guarantees
        # exists for every row whose response length survived
        resp_starts = cu_seqlens[1:] - response_lengths
        cum_response = response_lengths.cumsum(0) - response_lengths
        row_ids = torch.repeat_interleave(
            torch.arange(response_lengths.numel(), device=embeds.device),
            response_lengths,
            output_size=total_response,
        )
        within = (
            torch.arange(total_response, device=embeds.device) - cum_response[row_ids]
        )
        label_indices = resp_starts[row_ids] + within
        score_indices = label_indices - 1

        logits = self._backbone_adapter.causal_logits(
            self.lm, embeds, cu_seqlens, max_seqlen, score_indices
        )
        return {
            "logits": logits,
            "labels": infos[INPUT_IDS][label_indices],
        }

    def _generate(self, embeds: torch.Tensor, batch: Batch) -> torch.Tensor:
        """Beam-search the SID answer.

        Args:
            embeds: the assembled prompt embeddings, packed.
            batch: carries the packed prompt and the padded width.

        Returns:
            ``(B, self._capped_widths[-1], num_levels)`` local codes, best first.
        """
        infos = batch.additional_infos
        return generate_codes(
            self._backbone_adapter.hf_backbone(self.lm),
            embeds,
            infos[CU_SEQLENS],
            int(infos[MAX_SEQLEN]),
            self._capped_widths,
            self._bands,
        )


def resolve_beam_config(
    common: GenRecModelConfig, codebook: Sequence[int]
) -> List[int]:
    """Validate the decode knobs against the codebook and cap the beam widths.

    Args:
        common: the shared model config.
        codebook: vocabulary size per SID level.

    Returns:
        The capped global width per SID level.
    """
    beam_widths = list(common.beam_widths)
    if not beam_widths:
        raise ValueError(
            "beam_widths is required; give one width per SID level, e.g. "
            "[50, 50, 50] or [100, 200, 400]."
        )
    if len(beam_widths) != len(codebook):
        raise ValueError(
            f"beam_widths has {len(beam_widths)} entries but the codebook has "
            f"{len(codebook)} levels; give one width per level."
        )
    if any(width < 1 for width in beam_widths):
        raise ValueError(f"beam_widths must be >= 1, got {beam_widths}.")
    return capped_beam_widths(beam_widths, codebook)


def generate_codes(
    lm: torch.nn.Module,
    embeds: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    capped_widths: Sequence[int],
    bands: Sequence[Tuple[int, int]],
) -> torch.Tensor:
    """Beam-search the SID answer of packed prompts.

    Args:
        lm: an HF causal LM implementing the Cache protocol.
        embeds: the assembled prompt embeddings, packed.
        cu_seqlens: row boundaries, ``(rows + 1,)``.
        max_seqlen: the widest row.
        capped_widths: beam width per SID level, already capped.
        bands: inclusive ``(lo, hi)`` token-id edge per SID level.

    Returns:
        ``(rows, capped_widths[-1], num_levels)`` local codes, best first.
    """
    padded, mask = shared_prefix_attention.left_pad(embeds, cu_seqlens, max_seqlen)
    tokens = dynamic_beam_search(
        lm,
        padded,
        mask,
        capped_widths,
        bands,
        initial_cache=create_beam_cache(lm),
    )
    # a band starts at base_vocab_size + level_offset, so this undoes both shifts
    codes = tokens - tokens.new_tensor([lo for lo, _ in bands])
    codes = codes.view(padded.shape[0], -1, len(bands))
    return codes


@torch.fx.wrap
def _fx_wrapped_forward(
    model: "GenRecCausalLMModel", embeds: torch.Tensor, batch: Batch
) -> Dict[str, torch.Tensor]:
    """Hide the response forward and its routing from FX.

    ``TrainPipelineSparseDist`` symbolically traces the model whenever a
    sharded module exists, and the forward reads ``max_seqlen`` as a host int.
    The response type fixes the route, not the batch: a token response scores
    its packed tail, a SID response masks incomplete targets and then picks the
    single- or multi-target path.

    Args:
        model: the model whose response to score.
        embeds: the assembled prompt embeddings, packed.
        batch: the batch being scored.

    Returns:
        Aligned logits and labels, plus per-token loss weights for a SID
        response.

    Raises:
        ValueError: a token response carries no supervised token, or no valid
            SID target remains after masking incomplete responses.
    """
    if model._response_type is ResponseType.TOKEN_IDS:
        return model._causal_response_forward(embeds, batch)
    return model._sid_response_forward(embeds, batch)


@torch.fx.wrap
def _fx_wrapped_generate(
    model: "GenRecCausalLMModel", embeds: torch.Tensor, batch: Batch
) -> torch.Tensor:
    """Hide the decode loop from FX.

    ``PredictPipelineSparseDist`` FX-traces the model, and beam decode reads
    host ints and branches on them. Wrapping an inner helper only moves the
    failure to the next such read, so the whole loop is one leaf.

    Args:
        model: the model whose decode loop to run.
        embeds: the assembled prompt embeddings, packed.
        batch: the batch to decode.

    Returns:
        The decoded local codes.
    """
    return model._generate(embeds, batch)
