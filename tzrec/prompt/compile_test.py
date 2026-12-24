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

import json
import os
import shutil
import unittest

import pyarrow as pa
import torch
from google.protobuf import text_format
from parameterized import parameterized
from tokenizers import Tokenizer

from tzrec.datasets.data_parser import DataParser
from tzrec.features.feature import FgMode, create_features
from tzrec.prompt.assembler import (
    CU_SEQLENS,
    HOLE_POSITIONS,
    INPUT_IDS,
    PromptAssembler,
)
from tzrec.prompt.compile import compile_prompt, save_tokenizer_dir
from tzrec.prompt.types import (
    FillMode,
    ResponseType,
    SlotSeg,
    Static,
    WidthKind,
)
from tzrec.protos import feature_pb2
from tzrec.protos.prompt_pb2 import PromptConfig
from tzrec.utils.test_util import (
    create_genrec_test_tokenizer,
    make_test_dir,
    parameterized_name_func,
)

_WORDS = ["History", "Profile", "Predict", ":", ".", "Histor0", "<unk>", "<|im_end|>"]


_HIST = 'sequence_raw_feature { feature_name: "hist" expression: "user:hist" }'
_PROF = (
    'sequence_id_feature { feature_name: "prof" expression: "user:prof" '
    "num_buckets: 768 embedding_dim: 16 sequence_length: 4 }"
)
_AGE = (
    'id_feature { feature_name: "age" expression: "user:age" num_buckets: 8 '
    "embedding_dim: 8 }"
)
_SID = (
    'sequence_id_feature { feature_name: "sid" expression: "user:sid" '
    "value_dim: 3 sequence_length: 4 }"
)
_PROMPT_IDS = (
    'sequence_id_feature { feature_name: "prompt_ids" '
    'expression: "user:prompt_ids" sequence_length: 8 }'
)
_GROUPED_SID = """sequence_feature {
     sequence_name: "clk" sequence_length: 16 sequence_delim: ";"
     features { id_feature { feature_name: "sid" expression: "item:sid"
                value_dim: 3 } }
   }"""
_ANSWER_SID = (
    'id_feature { feature_name: "answer_sid" expression: "user:answer_sid" '
    'separator: "," value_dim: 3 num_buckets: 12 }'
)


def _tokenize_named(name: str, vocab_file: str) -> str:
    return (
        f'tokenize_feature {{ feature_name: "{name}" expression: "user:{name}" '
        f"tokens_as_sequence: true sequence_length: 8 "
        f'vocab_file: "{vocab_file}" }}'
    )


def _tokenize(vocab_file: str = "", embedding_dim: int = 0) -> str:
    text = (
        'tokenize_feature { feature_name: "title" expression: "user:title" '
        "tokens_as_sequence: true sequence_length: 8"
    )
    if vocab_file:
        text += f' vocab_file: "{vocab_file}"'
    if embedding_dim:
        text += f" embedding_dim: {embedding_dim}"
    return text + " }"


def _feature(text: str, fg_mode: FgMode = FgMode.FG_NONE):
    config = feature_pb2.FeatureConfig()
    text_format.Merge(text, config)
    return create_features([config], fg_mode=fg_mode)[0]


class CompilePromptTest(unittest.TestCase):
    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.tok_path = create_genrec_test_tokenizer(
            os.path.join(self.test_dir, "tok.json"), _WORDS
        )

    def _config(self, **kwargs) -> PromptConfig:
        kwargs.setdefault("response", "{{answer}}")
        cfg = PromptConfig(tokenizer_path=self.tok_path, **kwargs)
        return cfg

    def _compile(self, cfg, features):
        return compile_prompt(cfg, features, ["answer"])

    def test_sid_space_resolves_offsets_and_bands(self) -> None:
        cfg = self._config(prompt="History : {{hist}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        compiled = self._compile(cfg, [_feature(_HIST)])
        space = compiled.sid_space

        base_vocab_size = space.base_vocab_size
        self.assertEqual(space.num_levels, 3)
        self.assertEqual(sum(space.codebook), 12)
        self.assertEqual(space.level_offsets, (0, 4, 8))
        self.assertEqual(
            space.band_lo,
            (base_vocab_size, base_vocab_size + 4, base_vocab_size + 8),
        )
        self.assertEqual(
            space.band_hi,
            (base_vocab_size + 3, base_vocab_size + 7, base_vocab_size + 11),
        )
        # no slot projects, so no sentinel is materialized
        self.assertIsNone(space.sentinel_token_id)
        self.assertEqual(space.target_vocab_size % 128, 0)

    def test_inline_needs_no_group_projected_gets_one(self) -> None:
        cfg = self._config(prompt="History : {{hist}} . Profile : {{prof}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        compiled = self._compile(cfg, [_feature(_HIST), _feature(_PROF)])

        by_name = {
            s.name: s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg)
        }
        self.assertIs(by_name["hist"].fill, FillMode.INLINE)
        self.assertIs(by_name["prof"].fill, FillMode.PROJECTED)
        # only the projected slot produces a group, and so a hole
        self.assertEqual(
            [s.name for s in compiled.prompt_plan.projected_slots], ["prof"]
        )
        groups = compiled.projection_plan.feature_groups
        self.assertEqual([g.group_name for g in groups], ["prof"])
        self.assertEqual(list(groups[0].feature_names), ["prof"])
        self.assertEqual(compiled.prompt_plan.max_holes, 4)
        self.assertIsNotNone(compiled.sid_space.sentinel_token_id)
        self.assertEqual(by_name["hist"].id_shift, compiled.sid_space.base_vocab_size)
        self.assertEqual(by_name["prof"].id_shift, 0)

    def test_newest_first_histories_match_chronological_prompts(self) -> None:
        cfg = self._config(
            prompt="{{title}} History : {{sid}} {{prof}} {{sid}} {{age}}"
        )
        cfg.sid_space.codebook.extend([4, 4, 4])
        features = [
            _feature(text) for text in (_tokenize(self.tok_path), _SID, _PROF, _AGE)
        ]
        lengths = torch.tensor([2, 0, 1], dtype=torch.int32)
        data = {
            "title.values": torch.tensor([3, 2, 1, 0]),
            "title.lengths": torch.tensor([2, 1, 1]),
            "sid.values": torch.tensor([0, 5, 10, 3, 4, 9, 1, 6, 11]),
            "sid.lengths": lengths,
            "sid.key_lengths": torch.tensor([3, 3, 3], dtype=torch.int32),
            "prof.lengths": lengths,
            "age.values": torch.tensor([1, 2, 3]),
            "answer.values": torch.tensor([1, 5, 9, 2, 6, 10, 3, 7, 11, 0, 4, 8]),
            "answer.lengths": torch.tensor([6, 3, 3]),
        }
        ascending = self._compile(cfg, features)
        expected = PromptAssembler(ascending.prompt_plan, ascending.sid_space)(data)
        for name in ("sid", "prof"):
            cfg.slots.add(name=name, feature_names=[name], reverse_items=True)
        descending = self._compile(cfg, features)
        assemble = PromptAssembler(descending.prompt_plan, descending.sid_space)
        data["sid.values"] = torch.tensor([3, 4, 9, 0, 5, 10, 1, 6, 11])
        # Projections and cache keys stay paired in input order, so only the
        # first two holes of the history slot exchange destinations.
        expected[HOLE_POSITIONS] = expected[HOLE_POSITIONS][[1, 0, 2, 3, 4, 5]]
        torch.testing.assert_close(assemble(data), expected)
        torch.testing.assert_close(torch.jit.script(assemble)(data), expected)

    def test_reverse_sid_and_item_id_together(self) -> None:
        cfg = self._config(prompt="{{sid}}{{item_id}}")
        for name in ("sid", "item_id"):
            cfg.slots.add(name=name, feature_names=[name], reverse_items=True)
        cfg.sid_space.codebook.extend([4, 4, 4])
        item_id = _feature(
            'sequence_id_feature { feature_name: "item_id" expression: "user:item_id" '
            "num_buckets: 128 embedding_dim: 8 sequence_length: 4 }"
        )
        features = [_feature(_SID), item_id]
        compiled = self._compile(cfg, features)
        assemble = PromptAssembler(
            compiled.prompt_plan, compiled.sid_space, include_response=False
        )
        data = DataParser(features=features).parse(
            {
                "sid": pa.array(
                    [[[2, 6, 10], [1, 5, 9], [0, 4, 8]], [], [[3, 7, 11], [0, 4, 8]]]
                ),
                "item_id": pa.array([[102, 101, 100], [], [103, 100]]),
            }
        )
        out = assemble(data)
        torch.testing.assert_close(torch.jit.script(assemble)(data), out)
        self.assertEqual(out[CU_SEQLENS].tolist(), [0, 12, 12, 20])
        # Materialize each projected position with its item ID.
        packed = out[INPUT_IDS] - compiled.sid_space.base_vocab_size
        packed.index_copy_(0, out[HOLE_POSITIONS], data["item_id.values"])
        self.assertEqual(
            packed.tolist(),
            [0, 4, 8, 1, 5, 9, 2, 6, 10, 100, 101, 102, 0, 4, 8, 3, 7, 11, 100, 103],
        )

    def test_reverse_single_value_history_without_key_lengths(self) -> None:
        cfg = self._config(prompt="{{hist}}")
        cfg.slots.add(name="hist", feature_names=["hist"], reverse_items=True)
        cfg.sid_space.codebook.extend([4, 4, 4])
        features = [_feature(_HIST)]
        compiled = self._compile(cfg, features)
        assemble = PromptAssembler(
            compiled.prompt_plan, compiled.sid_space, include_response=False
        )
        data = DataParser(features=features).parse(
            {"hist": pa.array([[6, 5, 4, 3, 2, 1], [], [8, 7], [9]])}
        )
        self.assertNotIn("hist.key_lengths", data)
        out = assemble(data)
        self.assertEqual(out[CU_SEQLENS].tolist(), [0, 6, 6, 8, 9])
        values = out[INPUT_IDS] - compiled.sid_space.base_vocab_size
        self.assertEqual(values.tolist(), [1, 2, 3, 4, 5, 6, 7, 8, 9])
        torch.testing.assert_close(torch.jit.script(assemble)(data), out)

    def test_only_the_selected_history_is_reversed(self) -> None:
        cfg = self._config(prompt="{{recent}}{{hist}}")
        cfg.slots.add(name="recent", feature_names=["sid"], reverse_items=True)
        cfg.sid_space.codebook.extend([4, 4, 4])
        features = [_feature(_SID), _feature(_HIST)]
        compiled = self._compile(cfg, features)
        assemble = PromptAssembler(
            compiled.prompt_plan, compiled.sid_space, include_response=False
        )
        data = DataParser(features=features).parse(
            {"sid": pa.array([[[1, 5, 9], [0, 4, 8]]]), "hist": pa.array([[2, 3]])}
        )
        values = assemble(data)[INPUT_IDS] - compiled.sid_space.base_vocab_size
        self.assertEqual(values.tolist(), [0, 4, 8, 1, 5, 9, 2, 3])

    @parameterized.expand([["age"], ["answer"]], name_func=parameterized_name_func)
    def test_reverse_items_requires_a_body_sequence(self, name) -> None:
        cfg = self._config(prompt="{{age}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.slots.add(name=name, feature_names=[name], reverse_items=True)
        with self.assertRaisesRegex(ValueError, "reverse_items requires a sequence"):
            self._compile(cfg, [_feature(_AGE)])

    def test_slots_of_one_sequence_require_matching_reverse_items(self) -> None:
        fc = feature_pb2.FeatureConfig()
        text_format.Merge(_GROUPED_SID, fc)
        text_format.Merge(
            'id_feature { feature_name: "item_id" expression: "item:id" '
            "num_buckets: 128 embedding_dim: 8 }",
            fc.sequence_feature.features.add(),
        )
        features = create_features([fc], fg_mode=FgMode.FG_NONE)
        cfg = self._config(prompt="{{clk__sid}}{{items}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.slots.add(name="items", feature_names=["clk__item_id"], reverse_items=True)
        with self.assertRaisesRegex(
            ValueError, r"share sequence \[clk\].*reverse_items"
        ):
            self._compile(cfg, features)
        cfg.slots.add(name="clk__sid", feature_names=["clk__sid"], reverse_items=True)
        compiled = self._compile(cfg, features)
        self.assertTrue(
            all(
                seg.reverse_items
                for seg in compiled.prompt_plan.segments
                if isinstance(seg, SlotSeg)
            )
        )

    def test_tokenize_without_embedding_is_inline_with_no_shift(self) -> None:
        cfg = self._config(prompt="Title : {{title}} History : {{hist}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        compiled = self._compile(
            cfg, [_feature(_tokenize(self.tok_path)), _feature(_HIST)]
        )

        by_name = {
            s.name: s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg)
        }
        self.assertIs(by_name["title"].fill, FillMode.INLINE)
        # word ids of the prompt tokenizer are LM ids already
        self.assertEqual(by_name["title"].id_shift, 0)
        self.assertEqual(by_name["hist"].id_shift, compiled.sid_space.base_vocab_size)
        self.assertEqual(len(compiled.projection_plan.feature_groups), 0)
        self.assertIsNone(compiled.sid_space.sentinel_token_id)

    def test_sequence_tokenize_without_embedding_is_inline_with_no_shift(self) -> None:
        """The standalone sequence entry carries the same TokenizeFeature payload."""
        text = (
            'sequence_tokenize_feature { feature_name: "title" '
            'expression: "user:title" sequence_length: 2 '
            f'vocab_file: "{self.tok_path}" }}'
        )
        cfg = self._config(prompt="Title : {{title}}")
        cfg.sid_space.codebook.extend([4])
        compiled = self._compile(cfg, [_feature(text)])
        seg = next(s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg))
        self.assertIs(seg.fill, FillMode.INLINE)
        self.assertEqual(seg.id_shift, 0)
        # each text is any number of tokens, so no cap on items bounds the slot
        self.assertIs(seg.width.kind, WidthKind.UNBOUNDED)

    def test_tokenize_with_embedding_is_projected(self) -> None:
        cfg = self._config(prompt="Title : {{title}}")
        cfg.sid_space.codebook.extend([4])
        compiled = self._compile(cfg, [_feature(_tokenize(self.tok_path, 8))])
        seg = next(s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg))
        self.assertIs(seg.fill, FillMode.PROJECTED)
        self.assertEqual(seg.id_shift, 0)

    def test_non_sequence_passthrough_tokenize_is_inline(self) -> None:
        text = (
            'tokenize_feature { feature_name: "tokens" expression: "user:tokens" '
            f'sequence_length: 8 vocab_file: "{self.tok_path}" }}'
        )
        cfg = self._config(prompt="Tokens : {{tokens}}")
        cfg.sid_space.codebook.extend([4])
        compiled = self._compile(cfg, [_feature(text)])
        seg = next(s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg))
        self.assertIs(seg.fill, FillMode.INLINE)
        self.assertEqual(seg.id_shift, 0)
        self.assertIs(seg.width.kind, WidthKind.BOUNDED)
        self.assertEqual(seg.width.num_positions, 8)

    def test_non_sequence_passthrough_id_feature_is_inline(self) -> None:
        cfg = self._config(prompt="Answer : {{answer_sid}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        compiled = self._compile(cfg, [_feature(_ANSWER_SID)])
        seg = next(s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg))
        self.assertIs(seg.fill, FillMode.INLINE)
        self.assertIs(seg.width.kind, WidthKind.BOUNDED)
        self.assertEqual(seg.width.num_positions, 3)
        self.assertEqual(seg.id_shift, compiled.sid_space.base_vocab_size)

    def test_sid_id_feature_without_embedding_is_inline(self) -> None:
        cfg = self._config(prompt="History : {{sid}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        compiled = self._compile(cfg, [_feature(_SID)])
        seg = next(s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg))
        self.assertIs(seg.fill, FillMode.INLINE)
        self.assertEqual(seg.id_shift, compiled.sid_space.base_vocab_size)
        # width counts positions: sequence_length items of one code per level
        self.assertIs(seg.width.kind, WidthKind.BOUNDED)
        self.assertEqual(seg.width.num_positions, 12)

    def test_grouped_sid_id_feature_is_inline(self) -> None:
        fc = feature_pb2.FeatureConfig()
        text_format.Merge(_GROUPED_SID, fc)
        grouped = create_features([fc], fg_mode=FgMode.FG_NONE)
        cfg = self._config(prompt="History : {{clk__sid}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        compiled = self._compile(cfg, grouped)
        seg = next(s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg))
        self.assertIs(seg.fill, FillMode.INLINE)
        self.assertEqual(seg.id_shift, compiled.sid_space.base_vocab_size)
        self.assertEqual(seg.width.num_positions, 48)

    def test_inline_id_feature_needs_one_code_per_level(self) -> None:
        cfg = self._config(prompt="History : {{sid}}")
        cfg.sid_space.codebook.extend([4, 4])
        with self.assertRaisesRegex(ValueError, "value_dim: 2"):
            self._compile(cfg, [_feature(_SID)])

    def test_inline_id_feature_may_not_declare_an_id_space(self) -> None:
        text = _SID.replace("value_dim: 3", "value_dim: 3 num_buckets: 32")
        cfg = self._config(prompt="History : {{sid}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        with self.assertRaisesRegex(ValueError, "num_buckets"):
            self._compile(cfg, [_feature(text)])

    @parameterized.expand(
        [[FgMode.FG_NORMAL], [FgMode.FG_DAG]], name_func=parameterized_name_func
    )
    def test_inline_id_feature_may_bucketize_over_the_code_space(self, fg_mode) -> None:
        # FG needs a bucketize config to run the feature at all
        fc = feature_pb2.FeatureConfig()
        text_format.Merge(
            _GROUPED_SID.replace("value_dim: 3", "value_dim: 3 num_buckets: 12"), fc
        )
        grouped = create_features([fc], fg_mode=fg_mode)
        cfg = self._config(prompt="History : {{clk__sid}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        compiled = self._compile(cfg, grouped)
        seg = next(s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg))
        self.assertIs(seg.fill, FillMode.INLINE)

        data = DataParser(features=grouped).parse(
            input_data={
                "clk__sid": pa.array(
                    [[[0, 5, 11], [3, 4, 8]], [[1, 7, 9]]],
                    type=pa.list_(pa.list_(pa.int64())),
                )
            }
        )
        # every offset code comes out as it went in
        torch.testing.assert_close(
            data["clk__sid.values"],
            torch.tensor([0, 5, 11, 3, 4, 8, 1, 7, 9], dtype=torch.int64),
        )
        torch.testing.assert_close(
            data["clk__sid.lengths"], torch.tensor([2, 1], dtype=torch.int32)
        )
        torch.testing.assert_close(
            data["clk__sid.key_lengths"], torch.tensor([3, 3, 3], dtype=torch.int32)
        )

    def test_unreadable_vocab_file_is_a_config_error(self) -> None:
        cfg = self._config(prompt="Title : {{title}}")
        cfg.sid_space.codebook.extend([4])
        missing = os.path.join(self.test_dir, "missing.json")
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            self._compile(cfg, [_feature(_tokenize(missing))])

    def test_tokenize_vocab_must_match_the_prompt_tokenizer(self) -> None:
        other = create_genrec_test_tokenizer(
            os.path.join(self.test_dir, "other.json"), ["a", "b"]
        )
        cfg = self._config(prompt="Title : {{title}}")
        cfg.sid_space.codebook.extend([4])
        with self.assertRaisesRegex(ValueError, "differs from prompt_config"):
            self._compile(cfg, [_feature(_tokenize(other))])
        # a byte-identical copy elsewhere is the same vocabulary
        copy = os.path.join(self.test_dir, "copy.json")
        shutil.copy(self.tok_path, copy)
        compiled = self._compile(cfg, [_feature(_tokenize(copy))])
        seg = next(s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg))
        self.assertIs(seg.fill, FillMode.INLINE)

    def test_tokenize_without_vocab_does_not_get_created(self) -> None:
        with self.assertRaisesRegex(ValueError, "load_pipeline_config"):
            _feature(_tokenize())

    def test_static_runs_are_woven_between_slots(self) -> None:
        cfg = self._config(prompt="History : {{hist}} . Predict :")
        cfg.sid_space.codebook.extend([4])
        compiled = self._compile(cfg, [_feature(_HIST)])
        kinds = [
            "static" if isinstance(s, Static) else s.name
            for s in compiled.prompt_plan.segments
        ]
        self.assertEqual(kinds, ["static", "hist", "static"])
        # the leading run is request-invariant; "History :" is two tokens
        self.assertEqual(compiled.prompt_plan.static_prefix_len, 2)

    def test_scalar_slot_is_one_deep_position(self) -> None:
        cfg = self._config(prompt="Profile : {{age}}")
        cfg.sid_space.codebook.extend([4])
        compiled = self._compile(cfg, [_feature(_AGE)])
        seg = next(s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg))
        self.assertIs(seg.fill, FillMode.PROJECTED)
        self.assertEqual(seg.output_key, "")
        self.assertIs(seg.width.kind, WidthKind.STATIC)
        self.assertEqual(seg.width.num_positions, 1)

    def test_manifest_mismatch_is_fatal(self) -> None:
        manifest = os.path.join(self.test_dir, "manifest.json")
        with open(manifest, "w") as f:
            json.dump({"codebook": [8, 8, 8], "bundle_uuid": "b-1"}, f)
        cfg = self._config(prompt="History : {{hist}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.sid_space.manifest_path = manifest
        with self.assertRaisesRegex(ValueError, "does not match the manifest"):
            self._compile(cfg, [_feature(_HIST)])

    def test_manifest_match_compiles(self) -> None:
        manifest = os.path.join(self.test_dir, "manifest.json")
        with open(manifest, "w") as f:
            json.dump({"codebook": [4, 4, 4], "bundle_uuid": "b-1"}, f)
        cfg = self._config(prompt="History : {{hist}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.sid_space.manifest_path = manifest
        space = self._compile(cfg, [_feature(_HIST)]).sid_space
        self.assertEqual(space.num_levels, 3)
        # the bundle the codebook was checked against, for serving to check too
        self.assertEqual(space.bundle_uuid, "b-1")

    def test_manifest_without_bundle_uuid_is_fatal(self) -> None:
        manifest = os.path.join(self.test_dir, "manifest.json")
        for extra in ({}, {"bundle_uuid": None}, {"bundle_uuid": ""}):
            with open(manifest, "w") as f:
                json.dump({"codebook": [4, 4, 4], **extra}, f)
            cfg = self._config(prompt="History : {{hist}}")
            cfg.sid_space.codebook.extend([4, 4, 4])
            cfg.sid_space.manifest_path = manifest
            with self.assertRaisesRegex(ValueError, "has no bundle_uuid"):
                self._compile(cfg, [_feature(_HIST)])

    def test_sid_space_records_how_it_was_rendered(self) -> None:
        cfg = self._config(prompt="History : {{hist}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        compiled = self._compile(cfg, [_feature(_HIST)])
        space = compiled.sid_space
        self.assertIsNone(space.bundle_uuid)
        # token_format names the tokens that start at base_vocab_size
        self.assertEqual(
            compiled.tokenizer.token_to_id(space.token_format.replace("{i}", "0")),
            space.base_vocab_size,
        )

    def test_rejects_a_mixed_kind_slot(self) -> None:
        cfg = self._config(prompt="X : {{both}}")
        cfg.sid_space.codebook.extend([4])
        slot = cfg.slots.add(name="both")
        slot.feature_names.extend(["hist", "age"])
        with self.assertRaisesRegex(ValueError, "mixes sequence and scalar"):
            self._compile(cfg, [_feature(_HIST), _feature(_AGE)])

    def test_rejects_unknown_feature_and_unreferenced_slot(self) -> None:
        cfg = self._config(prompt="X : {{hist}}")
        cfg.sid_space.codebook.extend([4])
        slot = cfg.slots.add(name="hist")
        slot.feature_names.append("nope")
        with self.assertRaisesRegex(ValueError, "not in\n?\\s*feature_configs"):
            self._compile(cfg, [_feature(_HIST)])

        cfg2 = self._config(prompt="X : {{hist}}")
        cfg2.sid_space.codebook.extend([4])
        cfg2.slots.add(name="ghost").feature_names.append("hist")
        with self.assertRaisesRegex(ValueError, "never referenced"):
            self._compile(cfg2, [_feature(_HIST)])

    def test_rejects_a_projection_on_an_inline_slot(self) -> None:
        cfg = self._config(prompt="X : {{hist}}")
        cfg.sid_space.codebook.extend([4])
        slot = cfg.slots.add(name="hist")
        slot.feature_names.append("hist")
        slot.projection.bias = True
        with self.assertRaisesRegex(ValueError, "is INLINE"):
            self._compile(cfg, [_feature(_HIST)])

    def test_sid_tokens_absent_from_the_base_tokenizer(self) -> None:
        cfg = self._config(prompt="X : {{hist}}")
        cfg.sid_space.codebook.extend([4])
        # renders Histor0..Histor3, and Histor0 is already in the base vocab
        cfg.sid_space.token_format = "Histor{i}"
        with self.assertRaisesRegex(ValueError, "already in the base tokenizer"):
            self._compile(cfg, [_feature(_HIST)])

    def test_a_training_compile_persists_nothing(self) -> None:
        cfg = self._config(prompt="History : {{hist}}")
        cfg.sid_space.codebook.extend([4, 4])
        before = sorted(os.listdir(self.test_dir))

        compile_prompt(cfg, [_feature(_HIST)], ["answer"])

        self.assertEqual(sorted(os.listdir(self.test_dir)), before)

    def test_extended_tokenizer_is_written(self) -> None:
        cfg = self._config(prompt="History : {{hist}}")
        cfg.sid_space.codebook.extend([4, 4])
        out = os.path.join(self.test_dir, "export")
        save_tokenizer_dir(compile_prompt(cfg, [_feature(_HIST)], ["answer"]), out)
        written = os.path.join(out, "tokenizer.json")
        self.assertTrue(os.path.exists(written))
        # the SID tokens round-trip, which is what serving reloads
        reloaded = Tokenizer.from_file(written)
        self.assertIsNotNone(reloaded.token_to_id("<|sid_0|>"))
        self.assertIsNotNone(reloaded.token_to_id("<|sid_7|>"))

    def test_answer_width_comes_from_the_codebook(self) -> None:
        cfg = self._config(prompt="History : {{hist}}", response="{{answer}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        compiled = self._compile(cfg, [_feature(_HIST)])

        seg = next(
            s for s in compiled.prompt_plan.response_segments if isinstance(s, SlotSeg)
        )
        # the answer is one SID item, so its width needs no sequence_length
        self.assertIs(seg.width.kind, WidthKind.STATIC)
        self.assertEqual(seg.width.num_positions, 3)
        self.assertIs(compiled.prompt_plan.response_type, ResponseType.SID_CODES)
        self.assertEqual(seg.id_shift, compiled.sid_space.base_vocab_size)

    @parameterized.expand(
        [
            ["static_text", "Answer: {{answer}}"],
            ["two_occurrences", "{{answer}} {{answer}}"],
        ],
        name_func=parameterized_name_func,
    )
    def test_sid_response_must_be_one_slot(self, _name: str, response: str) -> None:
        cfg = self._config(prompt="History : {{hist}}", response=response)
        cfg.sid_space.codebook.extend([4, 4, 4])
        with self.assertRaisesRegex(ValueError, "exactly one label-slot"):
            self._compile(cfg, [_feature(_HIST)])

    def test_token_response_is_bounded_by_its_declared_ceiling(self) -> None:
        cfg = self._config(prompt="History : {{prof}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.response_type = "TOKEN_IDS"
        cfg.response_max_length = 256
        compiled = self._compile(cfg, [_feature(_PROF)])

        seg = next(
            s for s in compiled.prompt_plan.response_segments if isinstance(s, SlotSeg)
        )
        self.assertIs(compiled.prompt_plan.response_type, ResponseType.TOKEN_IDS)
        self.assertIs(seg.width.kind, WidthKind.BOUNDED)
        self.assertEqual(seg.width.num_positions, 256)
        # the response carries final LM token ids, like a TOKEN_IDS body slot
        self.assertTrue(seg.is_token_ids)
        # token ids are LM ids already; only offset SID codes are shifted
        self.assertEqual(seg.id_shift, 0)

    def test_token_response_allows_static_text(self) -> None:
        cfg = self._config(prompt="History : {{hist}}", response="Answer: {{answer}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.response_type = "TOKEN_IDS"
        cfg.response_max_length = 8
        compiled = self._compile(cfg, [_feature(_HIST)])
        # a token response supervises the whole tail, static text included
        self.assertTrue(
            any(isinstance(s, Static) for s in compiled.prompt_plan.response_segments)
        )

    @parameterized.expand(
        [
            ["token_without_ceiling", "TOKEN_IDS", 0, "response_max_length > 0"],
            ["sid_with_token_ceiling", "SID_CODES", 8, "only meaningful"],
            ["unknown_type", "SID", 0, "must be SID_CODES or TOKEN_IDS"],
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_response_config_is_rejected(
        self, _name: str, response_type: str, response_max_length: int, error: str
    ) -> None:
        cfg = self._config(prompt="History : {{prof}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.response_type = response_type
        cfg.response_max_length = response_max_length
        with self.assertRaisesRegex(ValueError, error):
            self._compile(cfg, [_feature(_PROF)])

    def test_token_response_counts_against_max_length(self) -> None:
        cfg = self._config(prompt="History : {{prof}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.response_type = "TOKEN_IDS"
        cfg.response_max_length = 256
        cfg.max_length = 100
        with self.assertRaisesRegex(ValueError, "can reach"):
            self._compile(cfg, [_feature(_PROF)])

    def test_response_feature_must_be_inline(self) -> None:
        cfg = self._config(prompt="History : {{hist}}", response="{{prof}}")
        cfg.sid_space.codebook.extend([4, 4, 4])

        with self.assertRaisesRegex(ValueError, r"\[prof\] must be INLINE"):
            self._compile(cfg, [_feature(_HIST), _feature(_PROF)])

    def test_response_names_must_exist(self) -> None:
        cfg = self._config(prompt="History : {{hist}}", response="{{ghost}}")
        cfg.sid_space.codebook.extend([4, 4, 4])

        with self.assertRaisesRegex(
            ValueError, r"\[ghost\] names \['ghost'\], which are not in"
        ):
            self._compile(cfg, [_feature(_HIST)])

    def test_response_from_inline_features_is_token_sequence(self) -> None:
        features = [
            _feature(_tokenize_named("title", self.tok_path)),
            _feature(_ANSWER_SID),
            _feature(_tokenize_named("answer_text", self.tok_path)),
        ]
        cfg = self._config(
            prompt="Title : {{title}}", response="{{answer_sid}}{{answer_text}}"
        )
        cfg.sid_space.codebook.extend([4, 4, 4])
        compiled = self._compile(cfg, features)
        plan = compiled.prompt_plan

        self.assertIs(plan.response_type, ResponseType.TOKEN_IDS)
        response_slots = [s for s in plan.response_segments if isinstance(s, SlotSeg)]
        self.assertEqual(
            [s.name for s in response_slots], ["answer_sid", "answer_text"]
        )
        self.assertTrue(all(s.fill is FillMode.INLINE for s in response_slots))
        self.assertTrue(all(not s.from_label_field for s in response_slots))
        self.assertEqual(response_slots[0].id_shift, compiled.sid_space.base_vocab_size)
        self.assertEqual(response_slots[0].width.num_positions, 3)
        self.assertEqual(response_slots[1].id_shift, 0)
        self.assertEqual(response_slots[1].width.num_positions, 8)
        static_tokens = sum(
            len(s.token_ids)
            for s in plan.segments + plan.response_segments
            if isinstance(s, Static)
        )
        self.assertEqual(plan.max_total_length, static_tokens + 8 + 3 + 8)
        self.assertEqual(len(compiled.projection_plan.feature_groups), 0)
        self.assertIsNone(compiled.sid_space.sentinel_token_id)

    def test_response_from_features_counts_static_text(self) -> None:
        features = [
            _feature(_tokenize_named("title", self.tok_path)),
            _feature(_ANSWER_SID),
        ]
        cfg = self._config(
            prompt="History : {{title}}", response="{{answer_sid}} History"
        )
        cfg.sid_space.codebook.extend([4, 4, 4])
        compiled = self._compile(cfg, features)
        static_runs = [
            s for s in compiled.prompt_plan.response_segments if isinstance(s, Static)
        ]
        self.assertEqual(len(static_runs), 1)
        self.assertEqual(static_runs[0].token_ids, (0,))

    def test_response_rejects_mixing_labels_and_features(self) -> None:
        cfg = self._config(
            prompt="History : {{hist}}",
            response="{{answer}}{{answer_sid}}",
        )
        cfg.sid_space.codebook.extend([4, 4, 4])
        with self.assertRaisesRegex(ValueError, "cannot mix"):
            self._compile(cfg, [_feature(_HIST), _feature(_ANSWER_SID)])

    def test_response_feature_rejects_reverse_items(self) -> None:
        cfg = self._config(prompt="History : {{hist}}", response="{{answer_sid}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.slots.add(
            name="answer_sid", feature_names=["answer_sid"], reverse_items=True
        )
        with self.assertRaisesRegex(ValueError, "reverse_items requires a sequence"):
            self._compile(cfg, [_feature(_HIST), _feature(_ANSWER_SID)])

    def test_response_feature_rejects_response_max_length(self) -> None:
        cfg = self._config(prompt="History : {{hist}}", response="{{answer_sid}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.response_max_length = 8
        with self.assertRaisesRegex(ValueError, "response_max_length applies only"):
            self._compile(cfg, [_feature(_HIST), _feature(_ANSWER_SID)])

    def test_response_slot_takes_exactly_one_label_field(self) -> None:
        cfg = self._config(prompt="History : {{hist}}", response="{{answer}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        slot = cfg.slots.add(name="answer")
        slot.feature_names.extend(["sid_a", "sid_b"])

        with self.assertRaisesRegex(ValueError, "is one label field"):
            compile_prompt(cfg, [_feature(_HIST)], ["sid_a", "sid_b"])

    def test_response_slot_may_not_declare_a_projection(self) -> None:
        cfg = self._config(prompt="History : {{hist}}", response="{{answer}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        slot = cfg.slots.add(name="answer")
        slot.feature_names.append("answer")
        slot.projection.SetInParent()

        with self.assertRaisesRegex(ValueError, "drop its projection"):
            self._compile(cfg, [_feature(_HIST)])

    def test_missing_sid_space_is_rejected(self) -> None:
        # the response width is codebook-derived, so sid_space must exist
        cfg = self._config(prompt="History : {{hist}}", response="{{answer}}")
        cfg.ClearField("sid_space")
        with self.assertRaisesRegex(ValueError, "sid_space is required"):
            self._compile(cfg, [_feature(_HIST)])

    def test_token_format_without_a_placeholder_is_rejected(self) -> None:
        # without {i} every token renders alike: one row, not sum(codebook)
        cfg = self._config(prompt="History : {{hist}}", response="{{answer}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.sid_space.token_format = "<|sid|>"
        with self.assertRaisesRegex(ValueError, "has no '{i}' placeholder"):
            self._compile(cfg, [_feature(_HIST)])

    def test_token_ids_slot_is_inline_without_shift(self) -> None:
        cfg = self._config(prompt="History : {{prompt_ids}} . Predict :")
        cfg.sid_space.codebook.extend([4, 4, 4])
        slot = cfg.slots.add(name="prompt_ids")
        slot.feature_names.append("prompt_ids")
        slot.input_type = "TOKEN_IDS"
        compiled = self._compile(cfg, [_feature(_PROMPT_IDS)])

        seg = next(s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg))
        self.assertIs(seg.fill, FillMode.INLINE)
        self.assertTrue(seg.is_token_ids)
        # token ids are final LM ids already
        self.assertEqual(seg.id_shift, 0)
        self.assertIs(seg.width.kind, WidthKind.BOUNDED)
        self.assertEqual(seg.width.num_positions, 8)

    def test_sid_codes_is_the_default_input_type(self) -> None:
        cfg = self._config(prompt="History : {{sid}} . Predict :")
        cfg.sid_space.codebook.extend([4, 4, 4])
        compiled = self._compile(cfg, [_feature(_SID)])

        seg = next(s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg))
        self.assertFalse(seg.is_token_ids)
        # an implicit slot carries the SID_CODES default, so codes are shifted
        self.assertEqual(seg.id_shift, compiled.sid_space.base_vocab_size)

    @parameterized.expand(
        [
            ["not_a_sequence", _AGE, "age", ["age"], r"not\s+INLINE"],
            [
                "embedded",
                _PROMPT_IDS.replace(
                    "sequence_length: 8", "embedding_dim: 16 sequence_length: 8"
                ),
                "prompt_ids",
                ["prompt_ids"],
                r"not\s+INLINE",
            ],
            [
                "two_features",
                _PROMPT_IDS,
                "prompt_ids",
                ["prompt_ids", "hist"],
                r"not\s+INLINE",
            ],
            [
                "value_dim",
                _PROMPT_IDS.replace("sequence_length: 8", "value_dim: 2"),
                "prompt_ids",
                ["prompt_ids"],
                "value_dim must be 1",
            ],
            [
                "no_ceiling",
                _PROMPT_IDS.replace("sequence_length: 8", "sequence_length: 0"),
                "prompt_ids",
                ["prompt_ids"],
                "positive sequence_length",
            ],
            [
                "bucketized",
                _PROMPT_IDS.replace(
                    "sequence_length: 8", "num_buckets: 8 sequence_length: 8"
                ),
                "prompt_ids",
                ["prompt_ids"],
                "an id space",
            ],
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_token_ids_member_is_rejected(
        self,
        _name: str,
        feature_text: str,
        slot_name: str,
        slot_feature_names: list,
        error: str,
    ) -> None:
        feature_texts = [feature_text]
        if "hist" in slot_feature_names:
            feature_texts.append(_HIST)
        features = [_feature(text) for text in feature_texts]
        cfg = self._config(prompt="History : {{" + slot_name + "}} . Predict :")
        cfg.sid_space.codebook.extend([4, 4, 4])
        slot = cfg.slots.add(name=slot_name)
        slot.feature_names.extend(slot_feature_names)
        slot.input_type = "TOKEN_IDS"
        with self.assertRaisesRegex(ValueError, error):
            self._compile(cfg, features)

    def test_token_ids_slot_needs_fg_none(self) -> None:
        text = _PROMPT_IDS.replace(
            "sequence_length: 8", "num_buckets: 8 sequence_length: 8"
        )
        cfg = self._config(prompt="History : {{prompt_ids}} . Predict :")
        cfg.sid_space.codebook.extend([4, 4, 4])
        slot = cfg.slots.add(name="prompt_ids")
        slot.feature_names.append("prompt_ids")
        slot.input_type = "TOKEN_IDS"
        with self.assertRaisesRegex(ValueError, "supported only with FG_NONE"):
            self._compile(cfg, [_feature(text, FgMode.FG_NORMAL)])

    def test_token_ids_slot_must_be_a_sequence_id_feature(self) -> None:
        cfg = self._config(prompt="History : {{title}} . Predict :")
        cfg.sid_space.codebook.extend([4, 4, 4])
        slot = cfg.slots.add(name="title")
        slot.feature_names.append("title")
        slot.input_type = "TOKEN_IDS"
        with self.assertRaisesRegex(ValueError, "tokenize_feature"):
            self._compile(cfg, [_feature(_tokenize(self.tok_path))])

    def test_explicit_sid_codes_on_a_projected_slot_is_rejected(self) -> None:
        cfg = self._config(prompt="History : {{prof}} . Predict :")
        cfg.sid_space.codebook.extend([4, 4, 4])
        slot = cfg.slots.add(name="prof")
        slot.feature_names.append("prof")
        slot.input_type = "SID_CODES"
        with self.assertRaisesRegex(ValueError, "only meaningful on an INLINE slot"):
            self._compile(cfg, [_feature(_PROF)])

    def test_explicit_sid_codes_on_a_tokenize_slot_is_rejected(self) -> None:
        cfg = self._config(prompt="History : {{title}} . Predict :")
        cfg.sid_space.codebook.extend([4, 4, 4])
        slot = cfg.slots.add(name="title")
        slot.feature_names.append("title")
        slot.input_type = "SID_CODES"
        with self.assertRaisesRegex(ValueError, "tokenize_feature"):
            self._compile(cfg, [_feature(_tokenize(self.tok_path))])

    def test_explicit_input_type_on_a_response_slot_is_rejected(self) -> None:
        cfg = self._config(prompt="History : {{hist}}", response="{{answer}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        slot = cfg.slots.add(name="answer")
        slot.feature_names.append("answer")
        slot.input_type = "SID_CODES"
        with self.assertRaisesRegex(
            ValueError, "governed by prompt_config.response_type"
        ):
            self._compile(cfg, [_feature(_HIST)])

    def test_token_ids_is_rejected_on_a_response_slot(self) -> None:
        cfg = self._config(prompt="History : {{hist}}", response="{{answer}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        slot = cfg.slots.add(name="answer")
        slot.feature_names.append("answer")
        slot.input_type = "TOKEN_IDS"
        with self.assertRaisesRegex(
            ValueError, "governed by prompt_config.response_type"
        ):
            self._compile(cfg, [_feature(_HIST)])

    def test_unknown_input_type_is_rejected(self) -> None:
        cfg = self._config(prompt="History : {{prompt_ids}} . Predict :")
        cfg.sid_space.codebook.extend([4, 4, 4])
        slot = cfg.slots.add(name="prompt_ids")
        slot.feature_names.append("prompt_ids")
        slot.input_type = "SID"
        with self.assertRaisesRegex(ValueError, "must be SID_CODES or TOKEN_IDS"):
            self._compile(cfg, [_feature(_PROMPT_IDS)])

    def test_a_custom_token_format_with_a_placeholder_compiles(self) -> None:
        cfg = self._config(prompt="History : {{hist}}", response="{{answer}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.sid_space.token_format = "C{i}"
        compiled = self._compile(cfg, [_feature(_HIST)])

        space = compiled.sid_space
        self.assertEqual(space.band_hi[-1] - space.band_lo[0] + 1, 12)
        # what the export records must name the tokens actually rendered
        self.assertEqual(space.token_format, "C{i}")

    def test_missing_response_is_rejected(self) -> None:
        # no response leaves the batch without a supervised token
        cfg = self._config(prompt="History : {{hist}}", response="")
        cfg.sid_space.codebook.extend([4, 4, 4])
        cfg.ClearField("response")
        with self.assertRaisesRegex(ValueError, "response is required"):
            self._compile(cfg, [_feature(_HIST)])

    def test_static_prompt_body_without_slot_is_rejected(self) -> None:
        cfg = self._config(prompt="Predict :", response="{{answer}}")
        cfg.sid_space.codebook.extend([4, 4, 4])
        with self.assertRaisesRegex(
            ValueError, "must contain at least one feature slot"
        ):
            self._compile(cfg, [_feature(_HIST)])

    def test_a_grouped_feature_inherits_the_group_cap(self) -> None:
        # a SequenceFeature member never sets its own sequence_length; the cap
        # comes from the group, so reading .config here would say UNBOUNDED
        fc = feature_pb2.FeatureConfig()
        text_format.Merge(
            """sequence_feature {
                 sequence_name: "clk" sequence_length: 16 sequence_delim: ";"
                 features { id_feature { feature_name: "h" expression: "item:h"
                            num_buckets: 8 embedding_dim: 4 } }
               }""",
            fc,
        )
        grouped = create_features([fc], fg_mode=FgMode.FG_NONE)
        self.assertFalse(grouped[0].config.HasField("sequence_length"))

        cfg = self._config(prompt="History : {{clk__h}}")
        cfg.sid_space.codebook.extend([4])
        compiled = self._compile(cfg, grouped)

        seg = next(s for s in compiled.prompt_plan.segments if isinstance(s, SlotSeg))
        self.assertIs(seg.width.kind, WidthKind.BOUNDED)
        self.assertEqual(seg.width.num_positions, 16)


if __name__ == "__main__":
    unittest.main()
