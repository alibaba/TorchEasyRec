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

import unittest

import numpy as np
import torch

from tzrec.prompt.assembler import (
    CU_SEQLENS,
    HOLE_POSITIONS,
    HOLE_SLOT_COUNTS,
    INPUT_IDS,
    MAX_SEQLEN,
    RESPONSE_LENGTHS,
    PromptAssembler,
    validate_response_tokens,
)
from tzrec.prompt.types import (
    FillMode,
    PromptPlan,
    ResolvedSidSpace,
    ResponseType,
    SlotSeg,
    Static,
    Width,
    WidthKind,
)
from tzrec.protos.model_pb2 import FeatureGroupType

_BASE_VOCAB_SIZE = 1000
_SENTINEL = 1099


_CODEBOOK = (4, 4, 4)
_NUM_LEVELS = len(_CODEBOOK)


def _sid_space(codebook=_CODEBOOK) -> ResolvedSidSpace:
    offsets, running = [], 0
    for size in codebook:
        offsets.append(running)
        running += size
    return ResolvedSidSpace(
        codebook=tuple(codebook),
        num_levels=len(codebook),
        base_vocab_size=_BASE_VOCAB_SIZE,
        level_offsets=tuple(offsets),
        band_lo=tuple(_BASE_VOCAB_SIZE + o for o in offsets),
        band_hi=tuple(_BASE_VOCAB_SIZE + o + s - 1 for o, s in zip(offsets, codebook)),
        target_vocab_size=1152,
        sentinel_token_id=_SENTINEL,
        eos_token_id=2,
        pad_token_id=3,
        token_format="<|sid_{i}|>",
        bundle_uuid=None,
    )


def _slot(
    name,
    fill,
    width_n=None,
    feature_names=None,
    group_type=FeatureGroupType.JAGGED_SEQUENCE,
    slot_id=0,
    id_shift=None,
    reverse_items=False,
) -> SlotSeg:
    if id_shift is None:
        id_shift = _BASE_VOCAB_SIZE if fill is FillMode.INLINE else 0
    return SlotSeg(
        slot_id=slot_id,
        name=name,
        feature_names=tuple(feature_names) if feature_names is not None else (name,),
        group_type=group_type,
        output_key=".sequence"
        if group_type == FeatureGroupType.JAGGED_SEQUENCE
        else "",
        fill=fill,
        width=Width(WidthKind.BOUNDED, width_n)
        if width_n
        else Width(WidthKind.STATIC, _NUM_LEVELS),
        id_shift=id_shift,
        reverse_items=reverse_items,
    )


def _plan(
    segments,
    response=(),
    response_type=ResponseType.SID_CODES,
    response_from_features=False,
) -> PromptPlan:
    projected = tuple(
        s
        for s in segments + tuple(response)
        if isinstance(s, SlotSeg) and s.fill is FillMode.PROJECTED
    )
    return PromptPlan(
        segments=tuple(segments),
        response_segments=tuple(response),
        max_length=0,
        max_total_length=None,
        max_holes=0,
        static_prefix_len=0,
        projected_slots=projected,
        response_type=response_type,
        response_from_features=response_from_features,
    )


def _asm(segments, response=(), sid_space=None) -> PromptAssembler:
    """An assembler over one ad-hoc plan."""
    return PromptAssembler(
        _plan(segments, response=response),
        _sid_space() if sid_space is None else sid_space,
    )


def _parsed(inline=None, projected=None) -> dict:
    """Build parsed features the way DataParser emits them.

    Args:
        inline: INLINE slot name to its per-sample value arrays.
        projected: PROJECTED slot name to its per-sample position counts.
    """
    out = {}
    for name, rows in (inline or {}).items():
        out[f"{name}.values"] = torch.as_tensor(
            np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
        )
        out[f"{name}.lengths"] = torch.tensor([len(row) for row in rows])
    for name, lengths in (projected or {}).items():
        out[f"{name}.lengths"] = torch.tensor(lengths)
    return out


class PromptAssemblerTest(unittest.TestCase):
    def test_inline_sid_gets_the_base_vocab_shift(self) -> None:
        asm = _asm((Static((7, 8)), _slot("hist", FillMode.INLINE)))
        # offset codes for one item: level 0 -> 1, level 1 -> 4+2, level 2 -> 8+3
        out = asm(_parsed({"hist": [np.array([1, 6, 11])]}))

        self.assertEqual(
            out[INPUT_IDS].tolist(),
            [
                7,
                8,
                _BASE_VOCAB_SIZE + 1,
                _BASE_VOCAB_SIZE + 6,
                _BASE_VOCAB_SIZE + 11,
            ],
        )
        self.assertEqual(out[CU_SEQLENS].tolist(), [0, 5])
        self.assertEqual(out[HOLE_POSITIONS].numel(), 0)
        self.assertEqual(int(out[MAX_SEQLEN]), 5)

    def test_projected_emits_sentinels_and_records_holes(self) -> None:
        asm = _asm((Static((7,)), _slot("prof", FillMode.PROJECTED, 4)))
        out = asm(
            _parsed(projected={"prof": [2, 3]})
            | {"prof.values": torch.tensor([1, 2, 3, 4, 5])}
        )

        # sample 0: [7, S, S]   sample 1: [7, S, S, S]
        self.assertEqual(
            out[INPUT_IDS].tolist(),
            [7, _SENTINEL, _SENTINEL, 7, _SENTINEL, _SENTINEL, _SENTINEL],
        )
        self.assertEqual(out[CU_SEQLENS].tolist(), [0, 3, 7])
        # absolute indices into the flat buffer, which is what index_copy needs
        self.assertEqual(out[HOLE_POSITIONS].tolist(), [1, 2, 4, 5, 6])
        self.assertEqual(out[HOLE_SLOT_COUNTS].tolist(), [5])
        holes = out[HOLE_POSITIONS]
        self.assertTrue(bool(torch.all(out[INPUT_IDS][holes] == _SENTINEL)))
        self.assertEqual(int(torch.sum(out[INPUT_IDS] == _SENTINEL)), 5)
        self.assertEqual(int(out[MAX_SEQLEN]), 4)

    def test_holes_are_grouped_by_projected_occurrence_then_sample(self) -> None:
        plan = _plan(
            (
                _slot("a", FillMode.PROJECTED, 2),
                Static((7,)),
                _slot("b", FillMode.PROJECTED, 2),
                _slot("a", FillMode.PROJECTED, 2),
            )
        )
        asm = PromptAssembler(plan, _sid_space())
        out = asm(
            _parsed(projected={"a": [1, 2], "b": [2, 1]})
            | {"a.values": torch.tensor([1, 2, 3]), "b.values": torch.tensor([4, 5, 6])}
        )

        self.assertEqual(out[CU_SEQLENS].tolist(), [0, 5, 11])
        self.assertEqual(out[HOLE_POSITIONS].tolist(), [0, 5, 6, 2, 3, 8, 4, 9, 10])
        self.assertEqual(out[HOLE_SLOT_COUNTS].tolist(), [3, 3, 3])

    def test_response_is_optional_and_its_length_is_recorded(self) -> None:
        plan = _plan(
            (Static((7,)), _slot("hist", FillMode.INLINE)),
            response=(Static((9,)), _slot("answer", FillMode.INLINE)),
        )
        parsed = _parsed(
            {"hist": [np.array([1, 6, 11])], "answer": [np.array([0, 4, 8])]}
        )
        out = PromptAssembler(plan, _sid_space())(parsed)

        self.assertEqual(
            out[INPUT_IDS].tolist(),
            [
                7,
                _BASE_VOCAB_SIZE + 1,
                _BASE_VOCAB_SIZE + 6,
                _BASE_VOCAB_SIZE + 11,
                9,
                _BASE_VOCAB_SIZE,
                _BASE_VOCAB_SIZE + 4,
                _BASE_VOCAB_SIZE + 8,
            ],
        )
        self.assertEqual(out[RESPONSE_LENGTHS].tolist(), [4])

        prompt_only = PromptAssembler(plan, _sid_space(), include_response=False)(
            _parsed({"hist": [np.array([1, 6, 11])]})
        )
        self.assertEqual(
            prompt_only[INPUT_IDS].tolist(),
            [7, _BASE_VOCAB_SIZE + 1, _BASE_VOCAB_SIZE + 6, _BASE_VOCAB_SIZE + 11],
        )
        self.assertEqual(prompt_only[RESPONSE_LENGTHS].tolist(), [0])

    def test_a_row_with_no_prompt_body_supervises_nothing(self) -> None:
        """Its first response token has no token before it to be predicted by.

        The row stays in the packed stream -- dropping it would desync the
        batch's features from its ids -- so the walk zeroes its response length
        instead, which masks the row's response downstream.
        """
        asm = _asm(
            (_slot("hist", FillMode.INLINE),),
            response=(_slot("answer", FillMode.INLINE),),
        )
        out = asm(
            _parsed(
                {
                    "hist": [np.array([1, 6, 11]), np.array([], dtype=np.int64)],
                    "answer": [np.array([2, 7, 10]), np.array([1, 6, 11])],
                }
            )
        )

        self.assertEqual(torch.diff(out[CU_SEQLENS]).tolist(), [6, 3])
        self.assertEqual(out[RESPONSE_LENGTHS].tolist(), [3, 0])
        self.assertEqual(out[INPUT_IDS].numel(), 9)

    def test_a_batch_that_supervises_nothing_is_refused(self) -> None:
        """Masking every row would leave the loss averaging over no tokens."""
        asm = _asm(
            (_slot("hist", FillMode.INLINE),),
            response=(_slot("answer", FillMode.INLINE),),
        )
        with self.assertRaisesRegex(ValueError, "nothing in this batch"):
            asm(
                _parsed(
                    {
                        "hist": [np.array([], dtype=np.int64)],
                        "answer": [np.array([1, 6, 11])],
                    }
                )
            )

    def test_a_multi_value_history_walks_like_the_flat_layout(self) -> None:
        """Items with key_lengths and one code per position are one stream."""
        asm = _asm((Static((7,)), _slot("hist", FillMode.INLINE)))
        flat = asm(
            _parsed({"hist": [np.array([1, 6, 11, 2, 7, 10]), np.array([0, 4, 8])]})
        )
        items = asm(
            {
                "hist.values": torch.tensor([1, 6, 11, 2, 7, 10, 0, 4, 8]),
                "hist.lengths": torch.tensor([2, 1]),
                "hist.key_lengths": torch.tensor([3, 3, 3]),
            }
        )
        for key in (INPUT_IDS, CU_SEQLENS, HOLE_POSITIONS, MAX_SEQLEN):
            self.assertTrue(torch.equal(flat[key], items[key]), key)

    def test_reverse_sids_and_variable_width_item_text(self) -> None:
        sid = _slot("sid", FillMode.INLINE, reverse_items=True)
        text = _slot("text", FillMode.INLINE, id_shift=0, reverse_items=True)
        asm = _asm((sid, text))
        out = asm(
            {
                "sid.values": torch.tensor([3, 4, 9, 0, 5, 10, 1, 6, 11]),
                "sid.lengths": torch.tensor([2, 1]),
                "sid.key_lengths": torch.tensor([3, 3, 3]),
                "text.values": torch.tensor([7, 8, 9, 5, 6]),
                "text.lengths": torch.tensor([2, 1]),
                "text.key_lengths": torch.tensor([2, 1, 2]),
            }
        )
        self.assertEqual(
            out[INPUT_IDS].tolist(),
            [1000, 1005, 1010, 1003, 1004, 1009, 9, 7, 8, 1001, 1006, 1011, 5, 6],
        )

    def test_column_shaped_values_are_flattened(self) -> None:
        # the data parser emits (total, value_dim) for a dense sequence feature
        asm = _asm((_slot("hist", FillMode.INLINE),))
        out = asm(
            {
                "hist.values": torch.tensor([[1], [6], [11], [0], [4], [8]]),
                "hist.lengths": torch.tensor([3, 3]),
            }
        )
        self.assertEqual(out[CU_SEQLENS].tolist(), [0, 3, 6])
        self.assertEqual(out[INPUT_IDS].tolist()[0], _BASE_VOCAB_SIZE + 1)
        self.assertEqual(int(out[MAX_SEQLEN]), 3)

    def test_the_first_slot_member_sizes_the_batch(self) -> None:
        """A dense anchor counts rows; a jagged anchor counts lengths."""
        dense = _asm(
            (
                Static((7,)),
                _slot("vec", FillMode.PROJECTED, group_type=FeatureGroupType.DEEP),
            )
        )
        out = dense({"vec.values": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])})
        self.assertEqual(out[CU_SEQLENS].tolist(), [0, 2, 4, 6])
        jagged = _asm((Static((7,)), _slot("beh", FillMode.PROJECTED, 4)))
        out = jagged(
            _parsed(projected={"beh": [1, 2]}) | {"beh.values": torch.tensor([1, 2, 3])}
        )
        self.assertEqual(out[CU_SEQLENS].tolist(), [0, 2, 5])

    def test_deep_projected_members_emit_one_hole_per_sample(self) -> None:
        plan = _plan(
            (
                _slot(
                    "profile",
                    FillMode.PROJECTED,
                    feature_names=("dense", "sparse"),
                    group_type=FeatureGroupType.DEEP,
                ),
            )
        )
        asm = PromptAssembler(plan, _sid_space())
        out = asm(
            {
                "dense.values": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                "sparse.values": torch.tensor([5, 6, 7]),
                "sparse.lengths": torch.tensor([2, 1]),
            }
        )

        self.assertEqual(out[INPUT_IDS].tolist(), [_SENTINEL, _SENTINEL])
        self.assertEqual(out[CU_SEQLENS].tolist(), [0, 1, 2])
        self.assertEqual(out[HOLE_POSITIONS].tolist(), [0, 1])

    def test_output_keys_match_the_module_constants(self) -> None:
        """``forward`` writes literals; they must equal the exported names."""
        module = PromptAssembler(_plan((Static((7,)),)), _sid_space())
        out = module({"batch_size": torch.tensor(2)})
        self.assertEqual(
            set(out.keys()),
            {
                INPUT_IDS,
                CU_SEQLENS,
                HOLE_POSITIONS,
                HOLE_SLOT_COUNTS,
                RESPONSE_LENGTHS,
                MAX_SEQLEN,
            },
        )
        self.assertEqual(out[INPUT_IDS].tolist(), [7, 7])

    def test_text_and_sid_inline_slots_shift_independently(self) -> None:
        """Tokenizer word ids are LM ids already; only SID codes are shifted."""
        asm = _asm(
            (
                Static((7,)),
                _slot("title", FillMode.INLINE, 8, id_shift=0),
                _slot("hist", FillMode.INLINE),
            )
        )
        out = asm(
            _parsed({"title": [np.array([3, 5])], "hist": [np.array([1, 6, 11])]})
        )
        self.assertEqual(
            out[INPUT_IDS].tolist(),
            [
                7,
                3,
                5,
                _BASE_VOCAB_SIZE + 1,
                _BASE_VOCAB_SIZE + 6,
                _BASE_VOCAB_SIZE + 11,
            ],
        )
        self.assertEqual(out[CU_SEQLENS].tolist(), [0, 6])

    def test_scripting_preserves_every_output(self) -> None:
        """The artifact and the collator's module are the same function."""
        plan = _plan(
            (
                Static((7,)),
                _slot("title", FillMode.INLINE, 8, id_shift=0),
                _slot("hist", FillMode.INLINE),
                _slot("beh", FillMode.PROJECTED, 4),
            ),
            response=(_slot("answer", FillMode.INLINE),),
        )
        module = PromptAssembler(plan, _sid_space())
        batch = {
            "title.values": torch.tensor([3, 5, 2]),
            "title.lengths": torch.tensor([2, 1]),
            "hist.values": torch.tensor([1, 6, 11, 2, 7, 10]),
            "hist.lengths": torch.tensor([1, 1]),
            "hist.key_lengths": torch.tensor([3, 3]),
            "beh.values": torch.tensor([7, 8, 9, 21, 22]),
            "beh.lengths": torch.tensor([3, 2]),
            "answer.values": torch.tensor([3, 7, 11, 0, 4, 8]),
            "answer.lengths": torch.tensor([3, 3]),
        }
        eager = module(batch)
        scripted = torch.jit.script(module)
        for key, value in scripted(batch).items():
            self.assertTrue(torch.equal(eager[key], value), key)

    def test_feature_response_shifts_sid_and_text_independently(self) -> None:
        plan = _plan(
            (Static((7,)), _slot("hist", FillMode.INLINE)),
            response=(
                _slot(
                    "answer_sid",
                    FillMode.INLINE,
                    3,
                    group_type=FeatureGroupType.DEEP,
                ),
                Static((9,)),
                _slot("answer_text", FillMode.INLINE, 8, id_shift=0),
            ),
        )
        parsed = _parsed(
            {
                "hist": [np.array([1, 6, 11])],
                "answer_sid": [np.array([2, 7, 10])],
                "answer_text": [np.array([3, 5])],
            }
        )
        module = PromptAssembler(plan, _sid_space())
        out = module(parsed)
        self.assertEqual(
            out[INPUT_IDS].tolist(),
            [
                7,
                _BASE_VOCAB_SIZE + 1,
                _BASE_VOCAB_SIZE + 6,
                _BASE_VOCAB_SIZE + 11,
                _BASE_VOCAB_SIZE + 2,
                _BASE_VOCAB_SIZE + 7,
                _BASE_VOCAB_SIZE + 10,
                9,
                3,
                5,
            ],
        )
        self.assertEqual(out[RESPONSE_LENGTHS].tolist(), [6])
        scripted = torch.jit.script(module)
        for key, value in scripted(parsed).items():
            self.assertTrue(torch.equal(out[key], value), key)


class FeatureResponseValidationTest(unittest.TestCase):
    """Feature responses are validated with their id shift and SID width."""

    def _plan(self, sid_width: int = 3) -> PromptPlan:
        return _plan(
            (Static((7,)), _slot("hist", FillMode.INLINE)),
            response=(
                _slot(
                    "answer_sid",
                    FillMode.INLINE,
                    sid_width,
                    group_type=FeatureGroupType.DEEP,
                ),
                _slot("answer_text", FillMode.INLINE, 8, id_shift=0),
            ),
            response_type=ResponseType.TOKEN_IDS,
            response_from_features=True,
        )

    def _batch(self, **overrides) -> dict:
        batch = {
            "answer_sid.values": torch.tensor([1, 6, 11], dtype=torch.int64),
            "answer_sid.lengths": torch.tensor([3], dtype=torch.int64),
            "answer_text.values": torch.tensor([2, 0], dtype=torch.int64),
            "answer_text.lengths": torch.tensor([2], dtype=torch.int64),
        }
        batch.update(overrides)
        return batch

    def test_valid_feature_response_passes(self) -> None:
        validate_response_tokens(self._batch(), self._plan(), _sid_space())

    def test_feature_response_over_slot_width_is_rejected(self) -> None:
        batch = self._batch(
            **{"answer_sid.lengths": torch.tensor([3], dtype=torch.int64)}
        )
        with self.assertRaisesRegex(ValueError, "response width is 2"):
            validate_response_tokens(batch, self._plan(sid_width=2), _sid_space())

    def test_feature_response_sid_length_must_be_multiple_of_levels(self) -> None:
        batch = self._batch(
            **{
                "answer_sid.values": torch.tensor([1, 6], dtype=torch.int64),
                "answer_sid.lengths": torch.tensor([2], dtype=torch.int64),
            }
        )
        with self.assertRaisesRegex(ValueError, "multiple of 3 levels"):
            validate_response_tokens(batch, self._plan(sid_width=6), _sid_space())

    def test_feature_response_sid_uses_key_lengths_for_row_lengths(self) -> None:
        plan = _plan(
            (Static((7,)), _slot("hist", FillMode.INLINE)),
            response=(_slot("answer_hist", FillMode.INLINE, 12),),
            response_type=ResponseType.TOKEN_IDS,
            response_from_features=True,
        )
        batch = {
            "answer_hist.values": torch.tensor([1, 6, 11, 0, 4], dtype=torch.int64),
            "answer_hist.lengths": torch.tensor([2], dtype=torch.int64),
            "answer_hist.key_lengths": torch.tensor([3, 2], dtype=torch.int32),
        }
        with self.assertRaisesRegex(ValueError, "multiple of 3 levels"):
            validate_response_tokens(batch, plan, _sid_space())

    @torch.no_grad()
    def test_feature_response_out_of_content_vocab_is_rejected(self) -> None:
        for values in ([12, 1, 6], [-1, 1, 6]):
            with self.subTest(values=values):
                batch = self._batch(
                    **{"answer_sid.values": torch.tensor(values, dtype=torch.int64)}
                )
                with self.assertRaisesRegex(
                    ValueError, "outside the content vocabulary"
                ):
                    validate_response_tokens(batch, self._plan(), _sid_space())

    def test_label_sid_response_still_skips_token_validation(self) -> None:
        plan = _plan(
            (Static((7,)),),
            response=(_slot("answer", FillMode.INLINE, id_shift=_BASE_VOCAB_SIZE),),
        )
        batch = {
            "answer.values": torch.tensor([99], dtype=torch.int64),
            "answer.lengths": torch.tensor([1], dtype=torch.int64),
        }
        validate_response_tokens(batch, plan, _sid_space())


if __name__ == "__main__":
    unittest.main()
