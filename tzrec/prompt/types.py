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

"""Products of ``compile_prompt``.

This namespace disambiguates ``plan.ResolvedSidSpace``, the resolved token space, from
``prompt_pb2.SidSpace``, the four knobs a user declares. Nothing here stores a
physical dimension: the model resolves those at ``__init__``.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Optional, Tuple, Union

from tokenizers import Tokenizer

from tzrec.protos.model_pb2 import FeatureGroupConfig, FeatureGroupType
from tzrec.protos.prompt_pb2 import PromptProjection


class FillMode(Enum):
    """How a slot's value reaches the LM input space."""

    INLINE = "inline"
    PROJECTED = "projected"


class WidthKind(Enum):
    """Whether a segment's position count is known, bounded, or neither."""

    STATIC = "static"
    BOUNDED = "bounded"
    UNBOUNDED = "unbounded"


class ResponseType(Enum):
    """How the response labels reach the LM token space."""

    SID_CODES = "sid_codes"
    TOKEN_IDS = "token_ids"


@dataclass(frozen=True)
class Width:
    """Position count of a slot.

    Args:
        kind: STATIC when the count is exact, BOUNDED when only a ceiling is
            known, UNBOUNDED when neither.
        num_positions: the exact count or the ceiling; None when UNBOUNDED.
    """

    kind: WidthKind
    num_positions: Optional[int] = None

    def __post_init__(self) -> None:
        """Reject a count that contradicts the kind."""
        if self.kind is WidthKind.UNBOUNDED:
            if self.num_positions is not None:
                raise ValueError("UNBOUNDED width cannot carry a count.")
        elif self.num_positions is None or self.num_positions < 0:
            raise ValueError(
                f"{self.kind.name} width needs a count >= 0, got {self.num_positions}."
            )


@dataclass(frozen=True)
class ResolvedSidSpace:
    """The resolved SID token space, read by the data layer, model and serving.

    Three coordinate systems and the constants that convert between them: a
    local code in ``[0, codebook[l])``, a flat index ``level_offsets[l] + code``
    which is what the data carries, and an LM token id ``base_vocab_size + flat``
    which is what ``lm_head`` generates.

    Args:
        codebook: per-level vocabulary sizes.
        num_levels: codes per item; also the answer width.
        base_vocab_size: tokenizer size before the SID tokens were appended.
        level_offsets: ``cumsum(codebook) - codebook``.
        band_lo: inclusive lower token-id bound of each level.
        band_hi: inclusive upper token-id bound of each level.
        target_vocab_size: embedding rows after padding, what the LM resizes to.
        sentinel_token_id: id reserved for projected positions, None when no
            slot is projected.
        eos_token_id: end-of-sequence id of the extended tokenizer.
        pad_token_id: padding id of the extended tokenizer.
        token_format: how the SID tokens were named, ``{i}`` the flat index.
        bundle_uuid: the SID bundle ``sid_space.manifest_path`` names, None
            when no manifest was named.
    """

    codebook: Tuple[int, ...]
    num_levels: int
    base_vocab_size: int
    level_offsets: Tuple[int, ...]
    band_lo: Tuple[int, ...]
    band_hi: Tuple[int, ...]
    target_vocab_size: int
    sentinel_token_id: Optional[int]
    eos_token_id: int
    pad_token_id: int
    token_format: str
    bundle_uuid: Optional[str]

    @property
    def content_vocab_size(self) -> int:
        """Token ids below this bound are content: base words plus SID atoms."""
        return self.base_vocab_size + sum(self.codebook)


@dataclass(frozen=True)
class Static:
    """A run of literal template tokens.

    Args:
        token_ids: the tokenized run.
    """

    token_ids: Tuple[int, ...]


@dataclass(frozen=True)
class SlotSeg:
    """One ``{{name}}`` position in the assembled stream.

    Args:
        slot_id: stable identifier assigned to the distinct prompt slot.
        name: the placeholder name; also the derived group name.
        feature_names: member feature names.
        group_type: DEEP or JAGGED_SEQUENCE.
        output_key: "" for DEEP, ".sequence" otherwise.
        fill: INLINE writes token ids, PROJECTED writes sentinels and a hole.
        width: position count of this slot.
        id_shift: added to INLINE values to reach LM token ids; 0 for tokenizer
            word ids, PROJECTED and TOKEN_IDS, ``base_vocab_size`` for offset
            SID codes.
        is_token_ids: a pre-tokenized input slot whose INLINE values are
            already final LM token ids.
        reverse_items: render a newest-first history in chronological order.
    """

    slot_id: int
    name: str
    feature_names: Tuple[str, ...]
    group_type: "FeatureGroupType.ValueType"
    output_key: str
    fill: FillMode
    width: Width
    id_shift: int
    is_token_ids: bool = False
    reverse_items: bool = False


Segment = Union[Static, SlotSeg]


@dataclass(frozen=True)
class PromptPlan:
    """The walk order the assembler follows, plus the ceilings derived from it.

    Args:
        segments: prompt body, in emission order.
        response_segments: supervised tail, in emission order.
        max_length: compile-time ceiling; compile refuses a plan whose
            proven maximum exceeds it. Rows are not measured at runtime.
        max_total_length: proven ceiling when every slot is bounded, else None.
        max_holes: per-row projected-position ceiling, not a runtime shape.
        static_prefix_len: leading positions that are request-invariant.
        projected_slots: PROJECTED occurrences in emission order, which is also
            ascending hole position; nothing may reorder them by slot id or by
            shared module, because the serving scatter is positional.
        response_type: whether the response carries offset SID codes or final
            LM token ids; a response built from INLINE features is supervised
            as a token sequence and uses TOKEN_IDS internally.
        response_from_features: whether the response reads INLINE features from
            ``feature_configs`` rather than ``data_config.label_fields``.
    """

    segments: Tuple[Segment, ...]
    response_segments: Tuple[Segment, ...]
    max_length: int
    max_total_length: Optional[int]
    max_holes: int
    static_prefix_len: int
    projected_slots: Tuple[SlotSeg, ...]
    response_type: ResponseType = ResponseType.SID_CODES
    response_from_features: bool = False

    def check_sid_serving(self, action: str) -> None:
        """Reject a plan that has no path through SID decoding.

        Args:
            action: what the caller is about to do, e.g. ``"inference"``.

        Raises:
            ValueError: the response is a token sequence or a body slot carries
                pre-tokenized ids; neither has a serving path.
        """
        if self.response_type is not ResponseType.SID_CODES:
            raise ValueError(
                f"token response {action} is not implemented; a response_type "
                f"TOKEN_IDS model supports training and evaluation only."
            )
        if any(isinstance(seg, SlotSeg) and seg.is_token_ids for seg in self.segments):
            raise ValueError(
                f"pre-tokenized prompt {action} is not implemented; an "
                f"input_type TOKEN_IDS model supports training and evaluation only."
            )


@dataclass(frozen=True)
class ProjectionPlan:
    """Projection topology. Model-only, never persisted.

    Args:
        projections: resolved module id to its configuration.
        slot_to_module: slot id to the module id it uses, so slots sharing a
            ``projection_name`` resolve to one module.
        feature_groups: one derived group per PROJECTED slot. Derived rather
            than declared: a prompt group is never shared with a model tower,
            and four of FeatureGroupConfig's six fields are meaningless here.
    """

    projections: Mapping[str, PromptProjection]
    slot_to_module: Mapping[int, str]
    feature_groups: Tuple[FeatureGroupConfig, ...] = ()


@dataclass(frozen=True)
class CompiledPrompt:
    """Everything ``compile_prompt`` produces.

    Args:
        sid_space: the resolved SID token space.
        prompt_plan: assembler walk order and ceilings.
        projection_plan: projection topology.
        tokenizer: the base tokenizer extended with the SID atoms and the
            sentinel; only export writes it out.
    """

    sid_space: ResolvedSidSpace
    prompt_plan: PromptPlan
    projection_plan: ProjectionPlan
    tokenizer: Tokenizer
