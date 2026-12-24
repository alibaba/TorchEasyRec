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

"""The prompt assembler: one walk shared by eager, TorchScript, and export.

The collator runs it after parsing and the exported front-end runs the same
module at serving. ``PromptPlan`` unrolls into constant lists at construction,
leaving jagged integer arithmetic with no data-dependent host scalars (such as
``int(tensor.sum())``) or control flow, so both ``torch.jit.script`` and
``torch.export`` / AOTInductor can capture it cleanly.
The walk is prompt structure only; ``hole_keys.py`` folds the prefix-cache
identity of each hole beside it.
"""

from typing import Dict, Final, List, Optional, Tuple

import torch
from torch import nn

from tzrec.prompt.types import (
    FillMode,
    PromptPlan,
    ResolvedSidSpace,
    SlotSeg,
    Static,
)
from tzrec.protos.model_pb2 import FeatureGroupType

INPUT_IDS = "input_ids"
CU_SEQLENS = "cu_seqlens"
HOLE_POSITIONS = "hole_positions"
HOLE_SLOT_COUNTS = "hole_slot_counts"
RESPONSE_LENGTHS = "response_lengths"
MAX_SEQLEN = "max_seqlen"
# every stream the walk emits; a caller under FX tracing indexes these rather
# than iterating the result, which is one opaque proxy there
OUTPUT_KEYS = (
    INPUT_IDS,
    CU_SEQLENS,
    HOLE_POSITIONS,
    HOLE_SLOT_COUNTS,
    RESPONSE_LENGTHS,
    MAX_SEQLEN,
)


def _exclusive_cumsum(values: torch.Tensor) -> torch.Tensor:
    """Exclusive prefix sum along dim 0."""
    return torch.cumsum(values, dim=0) - values


def _row_ids(lengths: torch.Tensor, output_size: Optional[int] = None) -> torch.Tensor:
    """Row index of every element in a jagged buffer described by lengths."""
    return torch.repeat_interleave(
        torch.arange(lengths.numel(), dtype=torch.int64, device=lengths.device),
        lengths,
        output_size=output_size,
    )


def _within_row_index(
    lengths: torch.Tensor, output_size: Optional[int] = None
) -> torch.Tensor:
    """Position of every element inside its own row."""
    starts = _exclusive_cumsum(lengths)
    repeated_starts = torch.repeat_interleave(starts, lengths, output_size=output_size)
    return (torch.cumsum(torch.ones_like(repeated_starts), dim=0) - 1) - repeated_starts


def batch_device(batch: Dict[str, torch.Tensor]) -> torch.device:
    """Device the batch already lives on, so nothing is built on the wrong one."""
    for value in batch.values():
        return value.device
    return torch.device("cpu")


def _inline_row_counts(
    batch: Dict[str, torch.Tensor], name: str, lengths: torch.Tensor
) -> torch.Tensor:
    """Per-row token counts of an INLINE feature, collapsing item key lengths."""
    key = name + ".key_lengths"
    if key not in batch:
        return lengths.to(torch.int64)
    key_lengths = batch[key].to(torch.int64).reshape(-1)
    counts = torch.zeros(lengths.numel(), dtype=torch.int64, device=lengths.device)
    return counts.index_add_(
        0,
        _row_ids(lengths.to(torch.int64), output_size=key_lengths.numel()),
        key_lengths,
    )


def _validate_token_column(
    batch: Dict[str, torch.Tensor],
    seg: SlotSeg,
    sid_space: ResolvedSidSpace,
    subject: str,
    limit_name: str,
    feature: bool = False,
) -> None:
    """Reject one token-id column the model cannot score."""
    name = seg.feature_names[0]
    if name + ".values" not in batch or name + ".lengths" not in batch:
        raise ValueError(f"{subject} must be a list<int> column of LM token ids.")
    # a body TOKEN_IDS slot is value_dim 1 and a token response is a jagged
    # label, so the parser's multi-value key_lengths is never needed here
    lengths, values = batch[name + ".lengths"], batch[name + ".values"]
    if values.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError(
            f"{subject} carries {values.dtype} token ids; it must be an integer "
            f"list<int> column."
        )
    row_counts = _inline_row_counts(batch, name, lengths) if feature else lengths
    max_length = int(row_counts.max()) if row_counts.numel() else 0
    limit = seg.width.num_positions
    if limit is not None and max_length > limit:
        raise ValueError(
            f"{subject} has a row of {max_length} tokens but {limit_name} is {limit}."
        )
    shift = int(seg.id_shift) if feature else 0
    if feature and shift > 0:
        num_levels = sid_space.num_levels
        invalid = row_counts[(row_counts > 0) & (row_counts % num_levels != 0)]
        if invalid.numel():
            bad_lengths = sorted(set(int(length) for length in invalid.tolist()))
            raise ValueError(
                f"{subject} has rows of {bad_lengths} tokens; a SID response "
                f"must be empty or a multiple of {num_levels} levels."
            )
    if values.numel():
        raw_lo, raw_hi = int(values.min()), int(values.max())
        lo = raw_lo if raw_lo < 0 else raw_lo + shift
        hi = raw_hi + shift
        content_vocab_size = sid_space.content_vocab_size
        if raw_lo < 0 or lo < 0 or hi >= content_vocab_size:
            raise ValueError(
                f"{subject} carries token ids in [{lo}, {hi}], outside the "
                f"content vocabulary [0, {content_vocab_size}); a token id may "
                f"name a base word or a SID atom, not vocab padding "
                f"rows or the projected-position sentinel."
            )


def validate_response_tokens(
    batch: Dict[str, torch.Tensor],
    prompt_plan: PromptPlan,
    sid_space: ResolvedSidSpace,
) -> None:
    """Reject token responses the model cannot score.

    Runs on the host in the collator, outside the exported graph: token labels
    are arbitrary data, so neither their length nor their ids can be proven by
    the plan. SID label responses are left alone; the codebook fixes them.

    Args:
        batch: the parsed batch, keyed ``{label}.values`` / ``.lengths``.
        prompt_plan: the compiled plan naming the response slots.
        sid_space: the resolved token space the labels must fall inside.

    Raises:
        ValueError: a response is not a sequence column, is longer than its
            declared ceiling, or carries a token id that is not content.
    """
    for seg in prompt_plan.response_segments:
        if not isinstance(seg, SlotSeg):
            continue
        name = seg.feature_names[0]
        if seg.is_token_ids:
            _validate_token_column(
                batch, seg, sid_space, f"response [{name}]", "response_max_length"
            )
        elif not seg.from_label_field:
            _validate_token_column(
                batch,
                seg,
                sid_space,
                f"response [{name}]",
                "response width",
                feature=True,
            )


def validate_prompt_tokens(
    batch: Dict[str, torch.Tensor],
    prompt_plan: PromptPlan,
    sid_space: ResolvedSidSpace,
) -> None:
    """Reject pre-tokenized prompt ids the model cannot score.

    Runs on the host in the collator, outside the exported graph. A body slot
    with ``input_type TOKEN_IDS`` carries arbitrary pre-tokenized ids, so
    neither its length nor its ids can be proven by the plan. SID code columns
    are left alone; the codebook fixes them.

    Args:
        batch: the parsed batch, keyed ``{feature}.values`` / ``.lengths``.
        prompt_plan: the compiled plan naming the token-id slots.
        sid_space: the resolved token space the ids must fall inside.

    Raises:
        ValueError: a token-id column is not a sequence, is longer than its
            declared ceiling, or carries an id that is not content.
    """
    for seg in prompt_plan.segments:
        if isinstance(seg, SlotSeg) and seg.is_token_ids:
            name = seg.feature_names[0]
            _validate_token_column(
                batch, seg, sid_space, f"prompt slot [{name}]", "sequence_length"
            )


def _destinations(
    seg_start: torch.Tensor,
    seg_len: torch.Tensor,
    output_size: int,
    reverse: bool = False,
    item_widths: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Map items to packed positions, keeping the tokens of each item in order.

    ``item_widths`` gives the token count of each item across all rows.
    Without widths, each item occupies one position.
    """
    if reverse:
        base = seg_start + torch.cumsum(seg_len, dim=0)
    else:
        base = seg_start - _exclusive_cumsum(seg_len)
    base = torch.repeat_interleave(base, seg_len, output_size=output_size)
    positions = torch.arange(output_size, dtype=torch.int64, device=seg_len.device)
    if not reverse:
        return base + positions
    if item_widths is None:
        return base - 1 - positions

    # For item [start, end), write token i at (base - end) + (i - start).
    ends = torch.cumsum(item_widths, dim=0)
    starts = ends - item_widths
    item_offsets = torch.repeat_interleave(
        ends + starts, item_widths, output_size=output_size
    )
    return base - item_offsets + positions


class PromptAssembler(nn.Module):
    """Walks a compiled plan to build one batch's packed token stream.

    The collator calls it eagerly on the host; export compiles the same module
    via TorchScript or ``torch.export`` / AOTInductor into the serving
    front-end, avoiding data-dependent host scalars. It trusts the parsed
    batch: the data contract belongs to the parser and to the request.

    Args:
        prompt_plan: the compiled walk order and its constants.
        sid_space: the resolved SID token space.
        include_response: whether to read and emit the supervised tail.
    """

    # TorchScript resolves a Final class attribute as a constant; a
    # module-level one it cannot see at all
    KIND_STATIC: Final[int] = 0
    KIND_INLINE: Final[int] = 1
    KIND_PROJECTED: Final[int] = 2

    kinds: List[int]
    static_tokens: List[List[int]]
    hole_slots: List[int]
    is_sequences: List[bool]
    reverse_items: List[bool]
    member_names: List[List[str]]
    id_shifts: List[int]

    def __init__(
        self,
        prompt_plan: PromptPlan,
        sid_space: ResolvedSidSpace,
        include_response: bool = True,
    ) -> None:
        super().__init__()
        segments = tuple(prompt_plan.segments)
        self.num_body = len(segments)
        if include_response:
            segments = segments + tuple(prompt_plan.response_segments)

        # compile reserves a sentinel whenever a slot is PROJECTED, so -1 is
        # never written
        self.sentinel = -1
        if sid_space.sentinel_token_id is not None:
            self.sentinel = int(sid_space.sentinel_token_id)

        self.kinds = []
        self.static_tokens = []
        self.hole_slots = []
        self.is_sequences = []
        self.reverse_items = []
        self.member_names = []
        self.id_shifts = []
        # the first slot member sizes the batch; an all-static plan reads the
        # batch_size the parser passes along
        self.anchor = ""
        # holes are grouped by projected occurrence in emission order, which is
        # the order of ``projected_slots``, of the front-end's projections and
        # of ``hole_keys``
        occurrences = 0
        for seg in segments:
            if isinstance(seg, Static):
                self._append(
                    self.KIND_STATIC, [int(t) for t in seg.token_ids], -1, False, [], 0
                )
                continue
            assert isinstance(seg, SlotSeg)
            if not self.anchor:
                self.anchor = seg.feature_names[0]
            is_sequence = seg.group_type == FeatureGroupType.JAGGED_SEQUENCE
            if seg.fill is FillMode.INLINE:
                self._append(
                    self.KIND_INLINE,
                    [],
                    -1,
                    is_sequence,
                    [seg.feature_names[0]],
                    int(seg.id_shift),
                    reverse_items=seg.reverse_items,
                )
            else:
                self._append(
                    self.KIND_PROJECTED,
                    [],
                    occurrences,
                    is_sequence,
                    list(seg.feature_names),
                    0,
                    reverse_items=seg.reverse_items,
                )
                occurrences += 1

        self.num_segments = len(self.kinds)
        self.num_hole_slots = occurrences

    def _append(
        self,
        kind: int,
        tokens: List[int],
        hole_slot: int,
        is_sequence: bool,
        members: List[str],
        id_shift: int,
        reverse_items: bool = False,
    ) -> None:
        """Record one unrolled segment's constants."""
        self.kinds.append(kind)
        self.static_tokens.append(tokens)
        self.hole_slots.append(hole_slot)
        self.is_sequences.append(is_sequence)
        self.reverse_items.append(reverse_items)
        self.member_names.append(members)
        self.id_shifts.append(id_shift)

    def _batch_size(self, batch: Dict[str, torch.Tensor]) -> int:
        """Row count, from the anchor member.

        A sequence or a multi-value member carries ``lengths``, one per row; a
        dense member has one row per sample and no lengths.
        """
        if self.anchor == "":
            if "batch_size" in batch:
                return int(batch["batch_size"])
            return 0
        key = self.anchor + ".lengths"
        if key in batch:
            return batch[key].numel()
        return batch[self.anchor + ".values"].size(0)

    def _inline_counts(
        self, batch: Dict[str, torch.Tensor], index: int, batch_size: int
    ) -> torch.Tensor:
        """Token count each row contributes for one INLINE segment.

        For a multi-value sequence -- which is what a SID history is -- the row
        holds ``lengths`` items and each item holds ``key_lengths`` codes, so the
        count is a segmented sum rather than ``lengths`` itself.
        """
        member = self.member_names[index][0]
        lengths = batch[member + ".lengths"].to(torch.int64)
        key = member + ".key_lengths"
        if key in batch:
            key_lengths = batch[key].to(torch.int64).reshape(-1)
            counts = torch.zeros(batch_size, dtype=torch.int64, device=lengths.device)
            # Relies on parser contract: sum(lengths) == key_lengths.numel().
            lengths = counts.index_add_(
                0, _row_ids(lengths, output_size=key_lengths.numel()), key_lengths
            )
        return lengths

    def _segment(
        self,
        batch: Dict[str, torch.Tensor],
        index: int,
        batch_size: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-row length and row-major values of one segment."""
        kind = self.kinds[index]

        if kind == self.KIND_STATIC:
            run = torch.tensor(
                self.static_tokens[index], dtype=torch.int64, device=device
            )
            width = run.numel()
            seg_len = torch.full((batch_size,), width, dtype=torch.int64, device=device)
            return seg_len, run.unsqueeze(0).expand(batch_size, width).reshape(-1)

        member = self.member_names[index][0]
        if kind == self.KIND_INLINE:
            # offset SID codes need the base-vocab shift; tokenizer word ids none
            counts = self._inline_counts(batch, index, batch_size)
            values = batch[member + ".values"].to(torch.int64).reshape(-1)
            return counts, values + self.id_shifts[index]

        if self.is_sequences[index]:
            seg_len = batch[member + ".lengths"].to(torch.int64)
            sentinels = torch.repeat_interleave(
                torch.full(
                    (batch_size,),
                    self.sentinel,
                    dtype=torch.int64,
                    device=seg_len.device,
                ),
                seg_len,
            )
            return seg_len, sentinels
        seg_len = torch.ones(batch_size, dtype=torch.int64, device=device)
        sentinels = torch.full(
            (batch_size,), self.sentinel, dtype=torch.int64, device=device
        )
        return seg_len, sentinels

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Assemble one batch.

        Args:
            batch: the parsed feature dict, keyed ``{feature}.values`` /
                ``.lengths`` / ``.key_lengths`` as the data parser emits it.

        Returns:
            ``input_ids``, ``cu_seqlens``, ``hole_positions``,
            ``hole_slot_counts``, ``response_lengths`` and ``max_seqlen``. Holes
            are grouped by projected occurrence in emission order, then by
            sample; the front-end's ``slot_embeds`` and ``hole_keys`` follow the
            same order.
        """
        batch_size = self._batch_size(batch)
        device = batch_device(batch)

        seg_lens: List[torch.Tensor] = []
        seg_values: List[torch.Tensor] = []
        for i in range(self.num_segments):
            length, values = self._segment(batch, i, batch_size, device)
            seg_lens.append(length)
            seg_values.append(values)

        stacked = torch.stack(seg_lens, dim=0)
        row_total = torch.sum(stacked, dim=0)
        row_start = _exclusive_cumsum(row_total)
        seg_offsets = torch.cumsum(stacked, dim=0) - stacked

        # one entry per projected occurrence, and an empty stream under
        # Pattern I, where the concatenation below would otherwise have
        # nothing to join
        hole_parts: List[torch.Tensor] = [
            torch.zeros(0, dtype=torch.int64, device=device)
        ]
        for _ in range(self.num_hole_slots):
            hole_parts.append(torch.zeros(0, dtype=torch.int64, device=device))

        response_lengths = torch.zeros(batch_size, dtype=torch.int64, device=device)
        dests: List[torch.Tensor] = []
        for i in range(self.num_segments):
            widths: Optional[torch.Tensor] = None
            if self.reverse_items[i] and self.kinds[i] == self.KIND_INLINE:
                key = self.member_names[i][0] + ".key_lengths"
                if key in batch:
                    widths = batch[key].reshape(-1)
            dest = _destinations(
                row_start + seg_offsets[i],
                seg_lens[i],
                output_size=seg_values[i].numel(),
                reverse=self.reverse_items[i],
                item_widths=widths,
            )
            dests.append(dest)
            slot = self.hole_slots[i]
            if slot >= 0:
                hole_parts[slot + 1] = dest
            if i >= self.num_body:
                response_lengths = response_lengths + seg_lens[i]
        flat_dests = torch.cat(dests, dim=0)
        flat_values = torch.cat(seg_values, dim=0)
        out = torch.zeros_like(flat_values)
        out.index_copy_(0, flat_dests, flat_values)

        if self.num_segments > self.num_body:
            # the first response token is predicted by the one before it, so a
            # row that is nothing but its response supervises nothing
            response_lengths = response_lengths * (row_total > response_lengths)
            if not bool((response_lengths > 0).any()):
                raise ValueError(
                    "PromptAssembler: nothing in this batch can be supervised "
                    "-- every sample either carries no response or no token "
                    "before it. Give the template static text, or drop the "
                    "samples whose prompt features are all empty."
                )

        hole_positions = torch.cat(hole_parts, dim=0)
        # how many of those holes each projected occurrence owns, so a host can
        # cut the flat streams back into per-slot spans without the plan
        slot_counts = torch.zeros(self.num_hole_slots, dtype=torch.int64, device=device)
        for slot in range(self.num_hole_slots):
            slot_counts[slot] = hole_parts[slot + 1].numel()

        cu_seqlens = torch.cat(
            [
                torch.zeros(1, dtype=torch.int64, device=device),
                torch.cumsum(row_total, dim=0),
            ]
        )
        if batch_size > 0:
            max_seqlen = torch.max(row_total)
        else:
            max_seqlen = torch.zeros((), dtype=torch.int64, device=device)
        # literals rather than the module constants above: TorchScript cannot
        # see a module-level global. ``assembler_test`` pins the two together.
        return {
            "input_ids": out,
            "cu_seqlens": cu_seqlens.to(torch.int32),
            "hole_positions": hole_positions,
            "hole_slot_counts": slot_counts,
            "response_lengths": response_lengths,
            "max_seqlen": max_seqlen,
        }
