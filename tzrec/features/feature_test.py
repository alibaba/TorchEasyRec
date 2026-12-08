# Copyright (c) 2024, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#    http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import hashlib
import os
import shutil
import unittest
from collections import OrderedDict
from unittest import mock

import numpy as np
import pyarrow as pa
import pyfg
from google.protobuf import struct_pb2
from parameterized import param, parameterized

from tzrec.features import (
    combo_feature,
    id_feature,
    lookup_feature,
    match_feature,
    raw_feature,
)
from tzrec.features import feature as feature_lib
from tzrec.features.feature import FgMode
from tzrec.protos import feature_pb2
from tzrec.utils import dynamicemb_util
from tzrec.utils.test_util import (
    make_test_dir,
    mark_ci_scope,
    parameterized_name_func,
)

_VOCAB_CONTENT = "a 1\nb 2\n"
_VOCAB_ASSET_NAME = f"custom_vocab_{hashlib.md5(_VOCAB_CONTENT.encode()).hexdigest()}"


class FeatureTest(unittest.TestCase):
    def setUp(self):
        self.test_dir = None

    def tearDown(self):
        if self.test_dir and os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    @parameterized.expand(
        [
            [
                pa.array(["1;2;3", "", None, "4"]),
                [1, 2, 3, 4],
                [3, 0, 0, 1],
                None,
                None,
                None,
            ],
            [
                pa.array([["1", "2", "3"], [], None, ["4"]]),
                [1, 2, 3, 4],
                [3, 0, 0, 1],
                None,
                False,
                None,
            ],
            [pa.array([1, 2, None, 4]), [1, 2, 4], [1, 1, 0, 1], None, None, None],
            [
                pa.array(["1;2;3", "", None, "4"]),
                [1, 2, 3, 0, 0, 4],
                [3, 1, 1, 1],
                [0],
                False,
                None,
            ],
            [
                pa.array([["1", "2", "3"], [], None, ["4"]]),
                [1, 2, 3, 0, 0, 4],
                [3, 1, 1, 1],
                [0],
                False,
                None,
            ],
            [pa.array([1, 2, None, 4]), [1, 2, 0, 4], [1, 1, 1, 1], [0], None, None],
            [
                pa.array(["1:0.1;2:0.2;3:0.3", "", None, "4:0.4"]),
                [1, 2, 3, 4],
                [3, 0, 0, 1],
                None,
                True,
                [0.1, 0.2, 0.3, 0.4],
            ],
            [
                pa.array([["1:0.1", "2:0.2", "3:0.3"], [], None, ["4:0.4"]]),
                [1, 2, 3, 4],
                [3, 0, 0, 1],
                None,
                True,
                [0.1, 0.2, 0.3, 0.4],
            ],
            [
                pa.array(
                    [{1: 0.1}, {2: 0.2}, None, {4: 0.4}],
                    type=pa.map_(pa.int64(), pa.float32()),
                ),
                [1, 2, 4],
                [1, 1, 0, 1],
                None,
                True,
                [0.1, 0.2, 0.4],
            ],
            [
                pa.array(["1:0.1;2:0.2;3:0.3", "", None, "4:0.4"]),
                [1, 2, 3, 0, 0, 4],
                [3, 1, 1, 1],
                [0],
                True,
                [0.1, 0.2, 0.3, 1.0, 1.0, 0.4],
            ],
            [
                pa.array([["1:0.1", "2:0.2", "3:0.3"], [], None, ["4:0.4"]]),
                [1, 2, 3, 0, 0, 4],
                [3, 1, 1, 1],
                [0],
                True,
                [0.1, 0.2, 0.3, 1.0, 1.0, 0.4],
            ],
            [
                pa.array(
                    [{1: 0.1}, {2: 0.2}, None, {4: 0.4}],
                    type=pa.map_(pa.int64(), pa.float32()),
                ),
                [1, 2, 0, 4],
                [1, 1, 1, 1],
                [0],
                True,
                [0.1, 0.2, 1.0, 0.4],
            ],
        ]
    )
    def test_parse_fg_encoded_sparse_feature_impl(
        self,
        input_feat,
        expected_values,
        expected_lengths,
        default_value,
        is_weighted,
        expected_weights,
    ):
        feat = input_feat
        tag_data = feature_lib._parse_fg_encoded_sparse_feature_impl(
            "tag",
            feat,
            default_value=default_value,
            multival_sep=";",
            is_weighted=is_weighted,
            use_weight=bool(is_weighted),
        )
        np.testing.assert_allclose(tag_data.values, np.array(expected_values))
        np.testing.assert_allclose(tag_data.lengths, np.array(expected_lengths))
        if is_weighted:
            assert tag_data.weights is not None
            np.testing.assert_allclose(tag_data.weights, np.array(expected_weights))

    @parameterized.expand(
        [
            param(
                "str",
                input_feat=pa.array(["1:0.1;2:0.2;3:0.3", "", None, "4:0.4"]),
                expected_values=[1, 2, 3, 4],
                expected_lengths=[3, 0, 0, 1],
                is_weighted=True,
            ),
            param(
                "list",
                input_feat=pa.array([["1:0.1", "2:0.2", "3:0.3"], [], None, ["4:0.4"]]),
                expected_values=[1, 2, 3, 4],
                expected_lengths=[3, 0, 0, 1],
                is_weighted=True,
            ),
            param(
                "map",
                input_feat=pa.array(
                    [{1: 0.1}, {2: 0.2}, None, {4: 0.4}],
                    type=pa.map_(pa.int64(), pa.float32()),
                ),
                expected_values=[1, 2, 4],
                expected_lengths=[1, 1, 0, 1],
                is_weighted=True,
            ),
            param(
                "map_wo_weighted",
                input_feat=pa.array(
                    [{1: 0.1}, {2: 0.2}, None, {4: 0.4}],
                    type=pa.map_(pa.int64(), pa.float32()),
                ),
                expected_values=[1, 2, 4],
                expected_lengths=[1, 1, 0, 1],
                is_weighted=False,
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_parse_fg_encoded_sparse_feature_impl_wo_weight(
        self, name, input_feat, expected_values, expected_lengths, is_weighted
    ):
        tag_data = feature_lib._parse_fg_encoded_sparse_feature_impl(
            "tag",
            input_feat,
            multival_sep=";",
            is_weighted=is_weighted,
            use_weight=False,
        )
        np.testing.assert_allclose(tag_data.values, np.array(expected_values))
        np.testing.assert_allclose(tag_data.lengths, np.array(expected_lengths))
        self.assertIsNone(tag_data.weights)

    @parameterized.expand(
        [
            [
                ["1:2", "0:0", "3:1", None],
                [[1.0, 2.0], [0.0, 0.0], [3.0, 1.0], [0.0, 0.0]],
                [0, 0],
            ],
            [
                [["1", "2"], ["0", "0"], ["3", "1"], None],
                [[1.0, 2.0], [0.0, 0.0], [3.0, 1.0], [0.0, 0.0]],
                [0, 0],
            ],
            [[1, 3, 5, None], [[1.0], [3.0], [5.0], [0.0]], [0]],
            [
                [25304793, 16777217, 16777215, None],
                [[25304792], [16777216], [16777215], [0.0]],
                [0],
            ],
            [
                ["1:2", "0:0", "3:1", "0:0"],
                [[1.0, 2.0], [0.0, 0.0], [3.0, 1.0], [0.0, 0.0]],
                None,
            ],
            [
                [["1", "2"], ["0", "0"], ["3", "1"], ["0", "0"]],
                [[1.0, 2.0], [0.0, 0.0], [3.0, 1.0], [0.0, 0.0]],
                None,
            ],
            [[1, 3, 5, 0], [[1.0], [3.0], [5.0], [0.0]], None],
        ]
    )
    def test_parse_fg_encoded_dense_feature_impl(
        self, input_feat, expected_values, default_value
    ):
        feat = pa.array(input_feat)
        dense_data = feature_lib._parse_fg_encoded_dense_feature_impl(
            name="dense", feat=feat, multival_sep=":", default_value=default_value
        )
        self.assertTrue(np.all(dense_data.values == np.array(expected_values)))

    def test_create_features(self):
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="cat_a")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="int_a")
            ),
            feature_pb2.FeatureConfig(
                combo_feature=feature_pb2.ComboFeature(feature_name="combo_c")
            ),
            feature_pb2.FeatureConfig(
                lookup_feature=feature_pb2.LookupFeature(feature_name="lookup_d")
            ),
            feature_pb2.FeatureConfig(
                match_feature=feature_pb2.MatchFeature(feature_name="match_e")
            ),
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="click_seq",
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            id_feature=feature_pb2.IdFeature(feature_name="cat_a")
                        ),
                        feature_pb2.SeqFeatureConfig(
                            raw_feature=feature_pb2.RawFeature(feature_name="int_a")
                        ),
                    ],
                )
            ),
        ]
        features = feature_lib.create_features(feature_cfgs)
        self.assertTrue(isinstance(features[0], id_feature.IdFeature))
        self.assertTrue(isinstance(features[1], raw_feature.RawFeature))
        self.assertTrue(isinstance(features[2], combo_feature.ComboFeature))
        self.assertTrue(isinstance(features[3], lookup_feature.LookupFeature))
        self.assertTrue(isinstance(features[4], match_feature.MatchFeature))
        self.assertTrue(isinstance(features[5], id_feature.IdFeature))
        self.assertTrue(isinstance(features[6], raw_feature.RawFeature))

    def _create_test_feature_cfgs(self):
        return [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="cat_a", expression="item:cat_a", num_buckets=100
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="int_a", expression="item:int_a", boundaries=[1, 2, 3]
                )
            ),
            feature_pb2.FeatureConfig(
                combo_feature=feature_pb2.ComboFeature(
                    feature_name="combo_c",
                    expression=["user:combo_uc", "item:combo_ic"],
                    hash_bucket_size=1000,
                )
            ),
            feature_pb2.FeatureConfig(
                lookup_feature=feature_pb2.LookupFeature(
                    feature_name="lookup_d",
                    map="user:map_d",
                    key="item:key_d",
                    vocab_list=["a", "b", "c"],
                )
            ),
            feature_pb2.FeatureConfig(
                match_feature=feature_pb2.MatchFeature(
                    feature_name="match_e",
                    nested_map="user:nested_map",
                    pkey="item:key_e",
                    skey="item:key_f",
                    vocab_dict={"e": 2, "f": 3, "g": 4},
                )
            ),
            feature_pb2.FeatureConfig(
                expr_feature=feature_pb2.ExprFeature(
                    feature_name="expr_f",
                    expression="int_g+int_h",
                    variables=["item:int_g", "item:int_h"],
                    boundaries=[4, 5, 6],
                )
            ),
            feature_pb2.FeatureConfig(
                tokenize_feature=feature_pb2.TokenizeFeature(
                    feature_name="token_g",
                    expression="item:token_g",
                    vocab_file="data/test/tokenizer.json",
                )
            ),
            feature_pb2.FeatureConfig(
                sequence_id_feature=feature_pb2.IdFeature(
                    feature_name="click_seq_cat_simple",
                    expression="item:click_seq_cat_simple",
                    sequence_length=50,
                    sequence_delim=";",
                    vocab_file="data/test/id_vocab_list_0",
                    default_bucketize_value=0,
                )
            ),
            feature_pb2.FeatureConfig(
                sequence_raw_feature=feature_pb2.RawFeature(
                    feature_name="click_seq_int_simple",
                    expression="user:click_seq_int_simple",
                    sequence_length=50,
                    sequence_delim=";",
                )
            ),
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="click_seq",
                    sequence_length=50,
                    sequence_delim=";",
                    sequence_pk="user:click_seq",
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="cat_a",
                                expression="item:cat_a",
                                hash_bucket_size=10,
                            )
                        ),
                        feature_pb2.SeqFeatureConfig(
                            raw_feature=feature_pb2.RawFeature(
                                feature_name="int_a",
                                expression="item:int_a",
                                boundaries=[7, 8, 9],
                            )
                        ),
                    ],
                )
            ),
        ]

    @parameterized.expand(
        [(False, False), (True, False), (False, True), (True, True)],
        name_func=parameterized_name_func,
    )
    def test_sequence_entity_round_trip(self, remove_bucketizer, for_odps):
        feature_cfgs = []
        entities = [None, "item", "app"]
        for i, entity in enumerate(entities):
            config = self._create_test_feature_cfgs()[-1]
            sequence = config.sequence_feature
            sequence.sequence_name = f"click_seq_{i}"
            sequence.sequence_pk = f"user:click_seq_{i}"
            if entity is not None:
                sequence.sequence_entity = entity
            feature_cfgs.append(config)

        features = feature_lib.create_features(feature_cfgs)
        self.assertEqual(
            [feature.sequence_entity for feature in features],
            [entity for entity in entities for _ in range(2)],
        )
        fg_json = feature_lib.create_fg_json(
            features, remove_bucketizer=remove_bucketizer, for_odps=for_odps
        )
        self.assertEqual(len(fg_json["features"]), len(entities))
        for group, entity in zip(fg_json["features"], entities):
            self.assertEqual("sequence_entity" in group, entity is not None)
            self.assertEqual(group.get("sequence_entity"), entity)
            self.assertEqual(len(group["features"]), 2)
            for sub_feature in group["features"]:
                self.assertNotIn("sequence_entity", sub_feature)
                self.assertTrue(sub_feature["expression"].startswith("item:"))
        restored = feature_lib.create_feature_configs(features)
        self.assertEqual(restored, feature_cfgs)
        self.assertFalse(restored[0].sequence_feature.HasField("sequence_entity"))

    @parameterized.expand(
        [(FgMode.FG_NORMAL,), (FgMode.FG_DAG,)],
        name_func=parameterized_name_func,
    )
    def test_sequence_entity_fg_parse(self, fg_mode):
        from tzrec.datasets.data_parser import DataParser

        config = feature_pb2.FeatureConfig(
            sequence_feature=feature_pb2.SequenceFeature(
                sequence_name="click_seq",
                sequence_length=2,
                sequence_delim=";",
                sequence_entity="app",
                features=[
                    feature_pb2.SeqFeatureConfig(
                        id_feature=feature_pb2.IdFeature(
                            feature_name="id",
                            expression="item:id",
                            num_buckets=100,
                            embedding_dim=8,
                        )
                    )
                ],
            )
        )
        features = feature_lib.create_features([config], fg_mode=fg_mode)
        parser = DataParser(features)
        self.assertEqual(parser.feature_input_names, {"click_seq__id"})
        handler = (
            features[0]._fg_op if fg_mode == FgMode.FG_NORMAL else parser._fg_handler
        )
        self.assertEqual(handler.sequence_feature_entities(), {"click_seq": "app"})
        parsed = parser.parse({"click_seq__id": pa.array(["1;2;3", "4"])})
        np.testing.assert_array_equal(parsed["click_seq__id.values"], [1, 2, 4])
        np.testing.assert_array_equal(parsed["click_seq__id.lengths"], [2, 1])

    def test_sequence_entity_empty(self):
        config = self._create_test_feature_cfgs()[-1]
        config.sequence_feature.sequence_entity = ""
        with self.assertRaisesRegex(ValueError, "sequence_entity.*must be non-empty"):
            feature_lib.create_features([config])

    @parameterized.expand(
        [
            (mode, remove, odps)
            for mode in (
                FgMode.FG_DAG,
                FgMode.FG_NORMAL,
                FgMode.FG_NONE,
                FgMode.FG_BUCKETIZE,
            )
            for remove, odps in ((False, False), (True, False), (False, True))
        ],
        name_func=parameterized_name_func,
    )
    def test_hard_search_round_trip(self, fg_mode, remove_bucketizer, for_odps):
        configs = []
        for name, key in (("legacy", None), ("hist", "item:cate_id")):
            config = self._create_test_feature_cfgs()[-1]
            group = config.sequence_feature
            group.sequence_name = name
            group.sequence_pk = f"user:{name}"
            if key is not None:
                group.hard_search_key = key
            configs.append(config)
        features = feature_lib.create_features(configs, fg_mode=fg_mode)
        self.assertEqual(feature_lib.create_feature_configs(features), configs)
        fg_json = feature_lib.create_fg_json(
            features, remove_bucketizer=remove_bucketizer, for_odps=for_odps
        )
        self.assertNotIn("hard_search_key", fg_json["features"][0])
        self.assertEqual(fg_json["features"][1]["hard_search_key"], "item:cate_id")
        handler = pyfg.FgArrowHandler(feature_lib.create_fg_json(features), 1)
        self.assertNotIn("cate_id", handler.item_inputs())
        for group in fg_json["features"]:
            for sub_feature in group["features"]:
                self.assertNotIn("hard_search_key", sub_feature)
        for feature in features:
            expected = feature.sequence_name == "hist"
            self.assertEqual(feature.is_hard_search_feat, expected)
            self.assertEqual(feature.is_user_feat, not expected)
            if expected:
                feature.is_user_feat = True
                self.assertFalse(feature.is_user_feat)

    @parameterized.expand([(False,), (True,)], name_func=parameterized_name_func)
    def test_input_free_custom_feature_with_hard_search(self, hard_search):
        group = feature_pb2.SequenceFeature(
            sequence_name="hist",
            sequence_length=3,
            sequence_delim=";",
            features=[
                feature_pb2.SeqFeatureConfig(
                    raw_feature=feature_pb2.RawFeature(
                        feature_name="value", expression="item:value"
                    )
                )
            ],
        )
        if hard_search:
            group.hard_search_key = "item:cate"
        configs = [
            feature_pb2.FeatureConfig(
                custom_feature=feature_pb2.CustomFeature(
                    feature_name="constant",
                    operator_name="SeqExpr",
                    operator_lib_file="pyfg/lib/libseq_expr.so",
                    operator_params=struct_pb2.Struct(
                        fields={"formula": struct_pb2.Value(string_value="7")}
                    ),
                    default_value="7",
                )
            ),
            feature_pb2.FeatureConfig(sequence_feature=group),
        ]
        features = feature_lib.create_features(configs, fg_mode=FgMode.FG_DAG)
        self.assertFalse(features[0].is_hard_search_feat)
        self.assertEqual(features[1].is_hard_search_feat, hard_search)
        handler = pyfg.FgArrowHandler(feature_lib.create_fg_json(features), 1)
        try:
            self.assertEqual(handler.get_inputs("constant"), set())
            output, status = handler.process_arrow(
                {"hist__value": pa.array(["2;3", "4"])}
            )
            self.assertTrue(status.ok(), status.message())
            np.testing.assert_allclose(output["constant"].dense_values, [[7.0]])
            np.testing.assert_allclose(
                output["hist__value"].dense_values, [[2.0], [3.0], [4.0]]
            )
            np.testing.assert_array_equal(output["hist__value"].np_lengths, [2, 1])
        finally:
            handler.reset_executor()

    @parameterized.expand(
        [(mode,) for mode in (FgMode.FG_DAG, FgMode.FG_NORMAL, FgMode.FG_NONE)],
        name_func=parameterized_name_func,
    )
    def test_hard_search_rejects_rtp(self, fg_mode):
        config = self._create_test_feature_cfgs()[-1]
        with mock.patch.dict(
            os.environ, {"USE_RTP": "1", "USE_FARM_HASH_TO_BUCKETIZE": "true"}
        ):
            features = feature_lib.create_features([config], fg_mode=fg_mode)
            self.assertEqual(features[0].name, "click_seq_cat_a")
            self.assertFalse(features[0].is_hard_search_feat)
            config.sequence_feature.hard_search_key = "item:cate"
            with self.assertRaisesRegex(ValueError, "hard_search_key.*USE_RTP=1"):
                feature_lib.create_features([config], fg_mode=fg_mode)

    @parameterized.expand(
        [
            ("",),
            ("user:cate",),
            ("item:",),
            ("item:a:b",),
            ("item:cate ",),
            (" item:cate",),
            ("item:ca\tte",),
        ],
        name_func=parameterized_name_func,
    )
    def test_hard_search_invalid_key(self, key):
        config = self._create_test_feature_cfgs()[-1]
        config.sequence_feature.hard_search_key = key
        with self.assertRaisesRegex(ValueError, "hard_search_key.*item:<field>"):
            feature_lib.create_features([config])

    @parameterized.expand([(False,), (True,)], name_func=parameterized_name_func)
    def test_sequence_length_validation(self, hard_search):
        config = self._create_test_feature_cfgs()[-1]
        if hard_search:
            config.sequence_feature.hard_search_key = "item:cate"
        config.sequence_feature.sequence_delim = "|"
        config.sequence_feature.sequence_length = 0
        if hard_search:
            with self.assertRaisesRegex(
                ValueError, "hard_search_key.*requires a positive sequence_length"
            ):
                feature_lib.create_features([config])
        else:
            features = feature_lib.create_features([config])
            self.assertEqual(features[0].sequence_delim, "|")
            self.assertEqual(features[0].sequence_length, 0)

        config.sequence_feature.sequence_length = 2**31
        with self.assertRaisesRegex(
            ValueError, "requires a nonnegative int32 sequence_length"
        ):
            feature_lib.create_features([config])

        ungrouped = feature_pb2.FeatureConfig(
            sequence_id_feature=feature_pb2.IdFeature(
                feature_name="seq_id",
                expression="user:seq_id",
                sequence_length=2**31,
                num_buckets=10,
                embedding_dim=4,
            )
        )
        with self.assertRaisesRegex(
            ValueError, "Sequence feature seq_id requires a nonnegative int32"
        ):
            feature_lib.create_features([ungrouped])

        with self.assertRaisesRegex(
            ValueError, "hard_search_key is only supported on a sequence group"
        ):
            id_feature.IdFeature(
                self._create_test_feature_cfgs()[0], hard_search_key="item:cate"
            )

    def test_hard_search_empty_group(self):
        config = self._create_test_feature_cfgs()[-1]
        config.sequence_feature.hard_search_key = "item:cate"
        config.sequence_feature.ClearField("features")
        with self.assertRaisesRegex(ValueError, "requires sub-features"):
            feature_lib.create_features([config])

    def test_hard_search_rejects_nonsequence_raw_input(self):
        config = feature_pb2.FeatureConfig(
            sequence_feature=feature_pb2.SequenceFeature(
                sequence_name="hist",
                sequence_length=3,
                sequence_delim=";",
                hard_search_key="item:cate",
                features=[
                    feature_pb2.SeqFeatureConfig(
                        lookup_feature=feature_pb2.LookupFeature(
                            feature_name="lookup",
                            map="user:shared_map",
                            key="item:raw_id",
                            num_buckets=100,
                            embedding_dim=4,
                        )
                    )
                ],
            )
        )
        with self.assertRaisesRegex(
            RuntimeError, "must use the sequence prefix: shared_map"
        ):
            feature_lib.create_features([config], fg_mode=FgMode.FG_DAG)

    @parameterized.expand([(False,), (True,)], name_func=parameterized_name_func)
    def test_hard_search_pk_collision(self, shared_pk):
        config = self._create_test_feature_cfgs()[-1]
        group = config.sequence_feature
        group.hard_search_key = "item:cate"
        configs = [config]
        if shared_pk:
            other = self._create_test_feature_cfgs()[-1]
            other.sequence_feature.sequence_name = "other"
            other.sequence_feature.sequence_pk = group.sequence_pk
            configs.append(other)
        else:
            group.sequence_pk = f"user:{group.sequence_name}__cat_a"
        with self.assertRaisesRegex(ValueError, "conflicting sequence_pk"):
            feature_lib.create_features(configs, fg_mode=FgMode.FG_DAG)

    @parameterized.expand(
        [(FgMode.FG_DAG,), (FgMode.FG_NONE,), (FgMode.FG_BUCKETIZE,)],
        name_func=parameterized_name_func,
    )
    def test_hard_search_dependency_classification(self, fg_mode):
        configs = self._create_test_dag_feature_cfgs(grouped=True, stub_type=True)
        group = configs[0].sequence_feature
        group.hard_search_key = "item:cate"
        group.features[0].id_feature.expression = "user:raw_id"
        configs.extend(
            [
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="last",
                        expression="feature:middle",
                        num_buckets=1000,
                        embedding_dim=4,
                    )
                ),
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="middle",
                        expression="feature:click_seq__cat_a",
                        num_buckets=1000,
                        embedding_dim=4,
                    )
                ),
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="direct",
                        expression="user:click_seq__raw_id",
                        num_buckets=1000,
                        embedding_dim=4,
                    )
                ),
                feature_pb2.FeatureConfig(
                    lookup_feature=feature_pb2.LookupFeature(
                        feature_name="lookup",
                        map="user:shared_map",
                        key="feature:middle",
                        num_buckets=1000,
                        embedding_dim=4,
                    )
                ),
                feature_pb2.FeatureConfig(
                    lookup_feature=feature_pb2.LookupFeature(
                        feature_name="user_lookup",
                        map="user:shared_map",
                        key="user:key",
                        num_buckets=1000,
                        embedding_dim=4,
                    )
                ),
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="user_token",
                        expression="user:shared_token",
                        num_buckets=1000,
                        embedding_dim=4,
                    )
                ),
            ]
        )
        features = feature_lib.create_features(configs, fg_mode=fg_mode)
        handler = pyfg.FgArrowHandler(feature_lib.create_fg_json(features), 1)
        raw_inputs = feature_lib.get_hard_search_inputs(features, handler)
        self.assertEqual(raw_inputs, {"click_seq__raw_id", "click_seq__cat_b"})
        user_names = {"user_lookup", "user_token"}
        for feature in features:
            self.assertEqual(feature.is_user_feat, feature.name in user_names)
            self.assertEqual(
                feature.is_hard_search_feat, feature.name not in user_names
            )

    @parameterized.expand(
        [
            ("user:shared_map", True),
            ("item:shared_map", False),
            ("context:shared_map", False),
            ("feature:other__cat_a", False),
        ],
        name_func=parameterized_name_func,
    )
    def test_hard_search_input_tile_dependency_domains(self, map_input, valid):
        configs = self._create_test_dag_feature_cfgs(grouped=True, stub_type=True)
        configs[0].sequence_feature.hard_search_key = "item:cate"
        other = feature_pb2.FeatureConfig()
        other.CopyFrom(configs[0])
        other.sequence_feature.sequence_name = "other"
        other.sequence_feature.sequence_pk = "user:other"
        del other.sequence_feature.features[1:]
        configs.append(other)
        configs.append(
            feature_pb2.FeatureConfig(
                lookup_feature=feature_pb2.LookupFeature(
                    feature_name="derived",
                    map=map_input,
                    key="feature:click_seq__cat_a",
                    embedding_dim=4,
                    num_buckets=100,
                )
            )
        )
        features = feature_lib.create_features(configs, fg_mode=FgMode.FG_DAG)
        with mock.patch.dict(os.environ, HARD_SEARCH_INPUT_TILE="1", INPUT_TILE="3"):
            if valid:
                sources = feature_lib.get_hard_search_input_tile_features(features)
                self.assertEqual(sources["derived"], "click_seq")
                self.assertEqual(sources["other__cat_a"], "other")
            else:
                with self.assertRaisesRegex(ValueError, "one hard-search sequence"):
                    feature_lib.get_hard_search_input_tile_features(features)
        with mock.patch.dict(os.environ, HARD_SEARCH_INPUT_TILE="0"):
            self.assertEqual(
                feature_lib.get_hard_search_input_tile_features(features), {}
            )

    @parameterized.expand(
        [(False,), (True,)],
        name_func=parameterized_name_func,
    )
    def test_grouped_sequence_is_user_feat_with_non_sequence_inputs(self, with_dag):
        sub_features = [
            feature_pb2.SeqFeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="iid",
                    expression="item:iid",
                    embedding_dim=8,
                    num_buckets=100,
                )
            ),
            feature_pb2.SeqFeatureConfig(
                expr_feature=feature_pb2.ExprFeature(
                    feature_name="ts_diff",
                    expression="sample_time - event_time",
                    variables=["user:sample_time", "user:event_time"],
                    sequence_fields=["event_time"],
                )
            ),
            feature_pb2.SeqFeatureConfig(
                expr_feature=feature_pb2.ExprFeature(
                    feature_name="is_same_cate",
                    expression="cate == tgt_cate",
                    variables=["item:cate", "item:tgt_cate"],
                    sequence_fields=["cate"],
                    fg_value_type="int64",
                    stub_type=with_dag,
                )
            ),
            feature_pb2.SeqFeatureConfig(
                expr_feature=feature_pb2.ExprFeature(
                    feature_name="ctx_diff",
                    expression="req_time - event_time",
                    variables=["context:req_time", "user:event_time"],
                    sequence_fields=["event_time"],
                )
            ),
            feature_pb2.SeqFeatureConfig(
                lookup_feature=feature_pb2.LookupFeature(
                    feature_name="lookup_u",
                    map="user:kv_dict",
                    key="item:prop",
                )
            ),
        ]
        if with_dag:
            sub_features.extend(
                [
                    feature_pb2.SeqFeatureConfig(
                        expr_feature=feature_pb2.ExprFeature(
                            feature_name="user_mask",
                            expression="sample_time > event_time",
                            variables=["user:sample_time", "user:event_time"],
                            sequence_fields=["event_time"],
                            fg_value_type="int64",
                            stub_type=True,
                        )
                    ),
                    feature_pb2.SeqFeatureConfig(
                        bool_mask_feature=feature_pb2.BoolMaskFeature(
                            feature_name="masked_iid",
                            expression=[
                                "item:iid",
                                "feature:click_seq__is_same_cate",
                            ],
                            embedding_dim=8,
                            num_buckets=100,
                        )
                    ),
                    feature_pb2.SeqFeatureConfig(
                        bool_mask_feature=feature_pb2.BoolMaskFeature(
                            feature_name="user_masked_iid",
                            expression=[
                                "item:iid",
                                "feature:click_seq__user_mask",
                            ],
                            embedding_dim=8,
                            num_buckets=100,
                        )
                    ),
                ]
            )
        configs = [
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="click_seq",
                    sequence_length=10,
                    sequence_delim=";",
                    features=sub_features,
                )
            )
        ]
        features = feature_lib.create_features(configs, fg_mode=FgMode.FG_DAG)
        by_name = {f.name: f for f in features}
        self.assertTrue(by_name["click_seq__iid"].is_user_feat)
        self.assertTrue(by_name["click_seq__ts_diff"].is_user_feat)
        self.assertTrue(by_name["click_seq__lookup_u"].is_user_feat)
        self.assertFalse(by_name["click_seq__is_same_cate"].is_user_feat)
        self.assertFalse(by_name["click_seq__ctx_diff"].is_user_feat)
        if with_dag:
            self.assertFalse(by_name["click_seq__masked_iid"].is_user_feat)
            self.assertTrue(by_name["click_seq__user_mask"].is_user_feat)
            self.assertTrue(by_name["click_seq__user_masked_iid"].is_user_feat)

    def test_hard_search_match_feature_wildcard_all(self):
        configs = [
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="click_seq",
                    sequence_length=10,
                    sequence_delim=";",
                    sequence_pk="user:click_seq_pk",
                    hard_search_key="item:cate",
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            match_feature=feature_pb2.MatchFeature(
                                feature_name="matched",
                                nested_map="item:kv",
                                pkey="ALL",
                                skey="item:iid",
                                default_value="0",
                            )
                        )
                    ],
                )
            )
        ]
        features = feature_lib.create_features(configs, fg_mode=FgMode.FG_DAG)
        self.assertEqual(len(features), 1)
        self.assertTrue(features[0].is_hard_search_feat)
        self.assertFalse(features[0].is_user_feat)
        handler = pyfg.FgArrowHandler(feature_lib.create_fg_json(features), 1)
        try:
            self.assertNotIn("ALL", handler.context_inputs())
            self.assertEqual(
                handler.get_inputs("click_seq__matched"),
                {"item__click_seq__kv", "item__click_seq__iid"},
            )
            self.assertEqual(
                feature_lib.get_hard_search_inputs(features, handler),
                {"click_seq__kv", "click_seq__iid"},
            )
        finally:
            handler.reset_executor()

    @parameterized.expand([[False], [True]])
    def test_create_fg_json(self, with_asset_dir=False):
        asset_dir = None
        token_file = "data/test/tokenizer.json"
        vocab_file = "data/test/id_vocab_list_0"
        if with_asset_dir:
            self.test_dir = make_test_dir()
            asset_dir = self.test_dir
            token_file = "tokenizer_b2faab7921bbfb593973632993ca4c85.json"
            vocab_file = "id_vocab_list_0_583794bd44eb2c6d83336c71258521e8"
        feature_cfgs = self._create_test_feature_cfgs()
        features = feature_lib.create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        fg_json = feature_lib.create_fg_json(features, asset_dir=asset_dir)
        self.maxDiff = None
        self.assertEqual(
            fg_json,
            {
                "features": [
                    {
                        "feature_type": "id_feature",
                        "feature_name": "cat_a",
                        "default_value": "",
                        "expression": "item:cat_a",
                        "value_type": "string",
                        "need_prefix": False,
                        "value_dim": 0,
                        "num_buckets": 100,
                    },
                    {
                        "feature_type": "raw_feature",
                        "feature_name": "int_a",
                        "default_value": "0",
                        "expression": "item:int_a",
                        "value_type": "float",
                        "boundaries": [1.0, 2.0, 3.0],
                    },
                    {
                        "feature_type": "combo_feature",
                        "feature_name": "combo_c",
                        "default_value": "",
                        "expression": ["user:combo_uc", "item:combo_ic"],
                        "value_type": "string",
                        "need_prefix": False,
                        "value_dim": 0,
                        "hash_bucket_size": 1000,
                    },
                    {
                        "feature_type": "lookup_feature",
                        "feature_name": "lookup_d",
                        "map": "user:map_d",
                        "key": "item:key_d",
                        "default_value": "0",
                        "value_type": "string",
                        "needDiscrete": True,
                        "needKey": False,
                        "combiner": "",
                        "value_dim": 1,
                        "vocab_list": ["0", "<OOV>", "a", "b", "c"],
                        "default_bucketize_value": 1,
                    },
                    {
                        "feature_type": "match_feature",
                        "feature_name": "match_e",
                        "user": "user:nested_map",
                        "category": "item:key_e",
                        "item": "item:key_f",
                        "matchType": "hit",
                        "default_value": "0",
                        "value_type": "string",
                        "needDiscrete": True,
                        "show_category": False,
                        "show_item": False,
                        "value_dim": 1,
                        "vocab_dict": OrderedDict(
                            [("e", 2), ("f", 3), ("g", 4), ("0", 0)]
                        ),
                        "default_bucketize_value": 1,
                    },
                    {
                        "feature_name": "expr_f",
                        "feature_type": "expr_feature",
                        "expression": "int_g+int_h",
                        "variables": ["item:int_g", "item:int_h"],
                        "default_value": "0",
                        "value_type": "float",
                        "boundaries": [4.0, 5.0, 6.0],
                    },
                    {
                        "feature_name": "token_g",
                        "feature_type": "tokenize_feature",
                        "expression": "item:token_g",
                        "output_type": "word_id",
                        "tokenizer_type": "bpe",
                        "vocab_file": token_file,
                        "default_value": "",
                    },
                    {
                        "feature_name": "click_seq_cat_simple",
                        "feature_type": "sequence_id_feature",
                        "sequence_delim": ";",
                        "sequence_length": 50,
                        "expression": "item:click_seq_cat_simple",
                        "default_value": "0",
                        "need_prefix": False,
                        "value_type": "string",
                        "value_dim": 1,
                        "vocab_file": vocab_file,
                        "default_bucketize_value": 0,
                    },
                    {
                        "feature_name": "click_seq_int_simple",
                        "feature_type": "sequence_raw_feature",
                        "sequence_delim": ";",
                        "sequence_length": 50,
                        "expression": "user:click_seq_int_simple",
                        "default_value": "0",
                        "value_type": "float",
                    },
                    {
                        "sequence_name": "click_seq",
                        "sequence_length": 50,
                        "sequence_delim": ";",
                        "sequence_pk": "user:click_seq",
                        "features": [
                            {
                                "feature_type": "id_feature",
                                "feature_name": "cat_a",
                                "default_value": "0",
                                "expression": "item:cat_a",
                                "value_type": "string",
                                "need_prefix": False,
                                "value_dim": 1,
                                "hash_bucket_size": 10,
                            },
                            {
                                "feature_type": "raw_feature",
                                "feature_name": "int_a",
                                "default_value": "0",
                                "expression": "item:int_a",
                                "value_type": "float",
                                "boundaries": [7.0, 8.0, 9.0],
                            },
                        ],
                    },
                ]
            },
        )
        if with_asset_dir:
            assert asset_dir is not None
            self.assertTrue(os.path.exists(os.path.join(asset_dir, token_file)))

    @parameterized.expand([[False], [True]])
    def test_create_fg_json_remove_bucketizer(self, with_asset_dir=False):
        asset_dir = None
        token_file = "data/test/tokenizer.json"
        if with_asset_dir:
            self.test_dir = make_test_dir()
            asset_dir = self.test_dir
            token_file = "tokenizer_b2faab7921bbfb593973632993ca4c85.json"
        feature_cfgs = self._create_test_feature_cfgs()
        features = feature_lib.create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        fg_json = feature_lib.create_fg_json(
            features, asset_dir=asset_dir, remove_bucketizer=True
        )
        self.maxDiff = None
        self.assertEqual(
            fg_json,
            {
                "features": [
                    {
                        "feature_type": "id_feature",
                        "feature_name": "cat_a",
                        "default_value": "",
                        "expression": "item:cat_a",
                        "value_type": "string",
                        "need_prefix": False,
                        "value_dim": 0,
                    },
                    {
                        "feature_type": "raw_feature",
                        "feature_name": "int_a",
                        "default_value": "0",
                        "expression": "item:int_a",
                        "value_type": "float",
                    },
                    {
                        "feature_type": "combo_feature",
                        "feature_name": "combo_c",
                        "default_value": "",
                        "expression": ["user:combo_uc", "item:combo_ic"],
                        "value_type": "string",
                        "need_prefix": False,
                        "value_dim": 0,
                    },
                    {
                        "feature_type": "lookup_feature",
                        "feature_name": "lookup_d",
                        "map": "user:map_d",
                        "key": "item:key_d",
                        "default_value": "0",
                        "value_type": "string",
                        "needDiscrete": True,
                        "needKey": False,
                        "combiner": "",
                        "value_dim": 1,
                        "default_bucketize_value": 1,
                    },
                    {
                        "feature_type": "match_feature",
                        "feature_name": "match_e",
                        "user": "user:nested_map",
                        "category": "item:key_e",
                        "item": "item:key_f",
                        "matchType": "hit",
                        "default_value": "0",
                        "value_type": "string",
                        "needDiscrete": True,
                        "show_category": False,
                        "show_item": False,
                        "value_dim": 1,
                        "default_bucketize_value": 1,
                    },
                    {
                        "feature_name": "expr_f",
                        "feature_type": "expr_feature",
                        "expression": "int_g+int_h",
                        "variables": ["item:int_g", "item:int_h"],
                        "default_value": "0",
                        "value_type": "float",
                    },
                    {
                        "feature_name": "token_g",
                        "feature_type": "tokenize_feature",
                        "expression": "item:token_g",
                        "output_type": "word_id",
                        "tokenizer_type": "bpe",
                        "vocab_file": token_file,
                        "default_value": "",
                    },
                    {
                        "feature_name": "click_seq_cat_simple",
                        "feature_type": "sequence_id_feature",
                        "sequence_delim": ";",
                        "sequence_length": 50,
                        "expression": "item:click_seq_cat_simple",
                        "default_value": "0",
                        "need_prefix": False,
                        "value_type": "string",
                        "value_dim": 1,
                        "default_bucketize_value": 0,
                    },
                    {
                        "feature_name": "click_seq_int_simple",
                        "feature_type": "sequence_raw_feature",
                        "sequence_delim": ";",
                        "sequence_length": 50,
                        "expression": "user:click_seq_int_simple",
                        "default_value": "0",
                        "value_type": "float",
                    },
                    {
                        "sequence_name": "click_seq",
                        "sequence_length": 50,
                        "sequence_delim": ";",
                        "sequence_pk": "user:click_seq",
                        "features": [
                            {
                                "feature_type": "id_feature",
                                "feature_name": "cat_a",
                                "default_value": "0",
                                "expression": "item:cat_a",
                                "value_type": "string",
                                "need_prefix": False,
                                "value_dim": 1,
                            },
                            {
                                "feature_type": "raw_feature",
                                "feature_name": "int_a",
                                "default_value": "0",
                                "expression": "item:int_a",
                                "value_type": "float",
                            },
                        ],
                    },
                ]
            },
        )
        if with_asset_dir:
            assert asset_dir is not None
            self.assertTrue(os.path.exists(os.path.join(asset_dir, token_file)))

    def _create_test_dag_feature_cfgs(self, grouped, stub_type):
        cat_a = feature_pb2.IdFeature(
            feature_name="cat_a",
            expression="item:cat_a",
            embedding_dim=16,
            num_buckets=100,
        )
        if stub_type:
            cat_a.stub_type = True
        combo_b = feature_pb2.ComboFeature(
            feature_name="combo_b",
            expression=[
                "feature:click_seq__cat_a" if grouped else "feature:cat_a",
                "item:cat_b",
            ],
            embedding_dim=16,
            hash_bucket_size=1000,
        )
        if grouped:
            return [
                feature_pb2.FeatureConfig(
                    sequence_feature=feature_pb2.SequenceFeature(
                        sequence_name="click_seq",
                        sequence_length=50,
                        sequence_delim=";",
                        features=[
                            feature_pb2.SeqFeatureConfig(id_feature=cat_a),
                            feature_pb2.SeqFeatureConfig(combo_feature=combo_b),
                        ],
                    )
                )
            ]
        return [
            feature_pb2.FeatureConfig(id_feature=cat_a),
            feature_pb2.FeatureConfig(combo_feature=combo_b),
        ]

    @parameterized.expand(
        [
            param("flat", grouped=False),
            param("grouped_sequence", grouped=True),
        ],
        name_func=parameterized_name_func,
    )
    def test_create_fg_json_remove_bucketizer_with_stub_feature(self, _, grouped):
        feature_cfgs = self._create_test_dag_feature_cfgs(grouped, stub_type=True)
        features = feature_lib.create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        fg_json = feature_lib.create_fg_json(features, remove_bucketizer=True)

        fg_cfgs = fg_json["features"]
        if grouped:
            fg_cfgs = fg_cfgs[0]["features"]
        self.assertEqual(fg_cfgs[0]["num_buckets"], 100)
        self.assertEqual(fg_cfgs[0]["stub_type"], True)
        self.assertNotIn("hash_bucket_size", fg_cfgs[1])

    @parameterized.expand(
        [
            param("flat", grouped=False),
            param("grouped_sequence", grouped=True),
        ],
        name_func=parameterized_name_func,
    )
    def test_create_fg_json_remove_bucketizer_with_referenced_feature(self, _, grouped):
        feature_cfgs = self._create_test_dag_feature_cfgs(grouped, stub_type=False)
        features = feature_lib.create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        with self.assertRaisesRegex(ValueError, "is used by other features"):
            feature_lib.create_fg_json(features, remove_bucketizer=True)

        fg_json = feature_lib.create_fg_json(features)
        fg_cfgs = fg_json["features"]
        if grouped:
            fg_cfgs = fg_cfgs[0]["features"]
        self.assertEqual(fg_cfgs[0]["num_buckets"], 100)

    def test_create_fg_json_remove_bucketizer_without_bucketizer(self):
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="raw_a", expression="item:raw_a"
                )
            ),
            feature_pb2.FeatureConfig(
                combo_feature=feature_pb2.ComboFeature(
                    feature_name="combo_b",
                    expression=["feature:raw_a", "item:cat_b"],
                    embedding_dim=16,
                    hash_bucket_size=1000,
                )
            ),
        ]
        features = feature_lib.create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        fg_json = feature_lib.create_fg_json(features, remove_bucketizer=True)

        fg_cfgs = fg_json["features"]
        self.assertEqual(fg_cfgs[0]["feature_name"], "raw_a")
        self.assertNotIn("hash_bucket_size", fg_cfgs[1])

    def test_create_fg_json_remove_bucketizer_with_stub_mulval_lookup(self):
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                lookup_feature=feature_pb2.LookupFeature(
                    feature_name="lookup_a",
                    map="user:map_a",
                    key="item:key_a",
                    embedding_dim=16,
                    value_dim=2,
                    boundaries=[1.0, 2.0],
                    stub_type=True,
                )
            ),
            feature_pb2.FeatureConfig(
                expr_feature=feature_pb2.ExprFeature(
                    feature_name="expr_b",
                    expression="lookup_a*10",
                    variables=["feature:lookup_a"],
                )
            ),
        ]
        features = feature_lib.create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        fg_json = feature_lib.create_fg_json(features, remove_bucketizer=True)

        fg_cfgs = fg_json["features"]
        self.assertEqual(fg_cfgs[1]["feature_name"], "lookup_a")
        self.assertEqual(fg_cfgs[1]["boundaries"], [1.0, 2.0])

    def test_create_fg_json_remove_bucketizer_with_sequence_tokenize(self):
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                sequence_tokenize_feature=feature_pb2.TokenizeFeature(
                    feature_name="token_a",
                    expression="item:txt_a",
                    embedding_dim=16,
                    vocab_file="data/test/tokenizer.json",
                    sequence_length=50,
                    sequence_delim=";",
                )
            ),
            feature_pb2.FeatureConfig(
                combo_feature=feature_pb2.ComboFeature(
                    feature_name="combo_b",
                    expression=["feature:token_a", "item:cat_b"],
                    embedding_dim=16,
                    hash_bucket_size=1000,
                )
            ),
        ]
        features = feature_lib.create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        fg_json = feature_lib.create_fg_json(features, remove_bucketizer=True)

        fg_cfgs = fg_json["features"]
        self.assertEqual(fg_cfgs[0]["feature_type"], "sequence_tokenize_feature")
        self.assertEqual(fg_cfgs[0]["vocab_file"], "data/test/tokenizer.json")
        self.assertNotIn("hash_bucket_size", fg_cfgs[1])

    @parameterized.expand([[False], [True]])
    def test_create_feauture_configs(self, with_asset_dir=False):
        feature_cfgs = self._create_test_feature_cfgs()
        features = feature_lib.create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)

        asset_dir = None
        token_file = "data/test/tokenizer.json"
        vocab_file = "data/test/id_vocab_list_0"
        if with_asset_dir:
            self.test_dir = make_test_dir()
            asset_dir = self.test_dir
            token_file = "tokenizer_b2faab7921bbfb593973632993ca4c85.json"
            vocab_file = "id_vocab_list_0_583794bd44eb2c6d83336c71258521e8"

        again_feature_cfgs = feature_lib.create_feature_configs(
            features, asset_dir=asset_dir
        )

        if with_asset_dir:
            assert asset_dir is not None
            feature_cfgs[6].tokenize_feature.vocab_file = token_file
            feature_cfgs[6].tokenize_feature.asset_dir = asset_dir
            feature_cfgs[7].sequence_id_feature.vocab_file = vocab_file
            feature_cfgs[7].sequence_id_feature.asset_dir = asset_dir
            self.assertTrue(os.path.exists(os.path.join(asset_dir, token_file)))
        self.assertEqual(repr(feature_cfgs), repr(again_feature_cfgs))

    @parameterized.expand(
        [
            [FgMode.FG_NORMAL],
            [FgMode.FG_DAG],
            [FgMode.FG_NONE],
            [FgMode.FG_BUCKETIZE],
        ]
    )
    def test_sequence_input_names(self, fg_mode):
        """Sequence-input detection across feature types and fg_modes.

        One full config covers each ``_is_sequence_input`` branch:
        non-sequence feature, top-level ``sequence_id_feature``, grouped
        single-input sub, grouped multi-input sub with explicit
        ``sequence_fields`` excluding the non-sequence ``map`` input.

        FG_NORMAL / FG_DAG return prefixed side-input names;
        FG_NONE / FG_BUCKETIZE return ``[self.name]``.
        """
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="cat_a",
                    expression="item:cat_a",
                    num_buckets=100,
                )
            ),
            feature_pb2.FeatureConfig(
                sequence_id_feature=feature_pb2.IdFeature(
                    feature_name="seq_a",
                    expression="item:seq_a",
                    sequence_length=10,
                    sequence_delim=";",
                    num_buckets=100,
                )
            ),
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="click_seq",
                    sequence_length=10,
                    sequence_delim=";",
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="cat_b",
                                expression="item:cat_b",
                                num_buckets=100,
                            )
                        ),
                        feature_pb2.SeqFeatureConfig(
                            lookup_feature=feature_pb2.LookupFeature(
                                feature_name="lookup_c",
                                map="item:cat_map",
                                key="item:cat_key",
                                sequence_fields=["cat_key"],
                                num_buckets=10,
                                embedding_dim=8,
                            )
                        ),
                    ],
                )
            ),
        ]
        features = feature_lib.create_features(feature_cfgs, fg_mode=fg_mode)
        by_name = {f.name: f for f in features}
        self.assertEqual(
            set(by_name),
            {"cat_a", "seq_a", "click_seq__cat_b", "click_seq__lookup_c"},
        )

        # Non-sequence: always empty regardless of fg_mode.
        self.assertEqual(by_name["cat_a"].sequence_input_names, [])

        if fg_mode in (FgMode.FG_NONE, FgMode.FG_BUCKETIZE):
            # Pre-encoded mode: the entire self.name column is the sequence.
            self.assertEqual(by_name["seq_a"].sequence_input_names, ["seq_a"])
            self.assertEqual(
                by_name["click_seq__cat_b"].sequence_input_names,
                ["click_seq__cat_b"],
            )
            self.assertEqual(
                by_name["click_seq__lookup_c"].sequence_input_names,
                ["click_seq__lookup_c"],
            )
        else:
            # FG_DAG / FG_NORMAL: prefix applied to true sequence inputs only.
            # top-level single-input -> [raw_name] (no group prefix).
            self.assertEqual(by_name["seq_a"].sequence_input_names, ["seq_a"])
            # grouped single-input item-side -> ["click_seq__cat_b"].
            self.assertEqual(
                by_name["click_seq__cat_b"].sequence_input_names,
                ["click_seq__cat_b"],
            )
            # grouped multi-input with explicit sequence_fields=["cat_key"]:
            # cat_map is item-side but excluded; cat_key is the only sequence
            # input and gets the group prefix.
            self.assertEqual(
                by_name["click_seq__lookup_c"].inputs,
                ["cat_map", "click_seq__cat_key"],
            )
            self.assertEqual(
                by_name["click_seq__lookup_c"].sequence_input_names,
                ["click_seq__cat_key"],
            )

    def _create_custom_features(self, with_cxx11abi0_file=True):
        """An official operator lib and a user compiled one written into test_dir."""
        self.test_dir = test_dir = make_test_dir()
        lib_file = os.path.join(test_dir, "libcustom.so")
        with open(lib_file, "wb") as f:
            f.write(b"custom operator lib")
        abi0_lib_file = os.path.join(test_dir, "libcustom_abi0.so")
        with open(abi0_lib_file, "wb") as f:
            f.write(b"custom operator lib cxx11abi0")
        vocab_file = os.path.join(test_dir, "custom_vocab")
        with open(vocab_file, "w") as f:
            f.write(_VOCAB_CONTENT)
        custom_cfg = feature_pb2.CustomFeature(
            feature_name="custom_b",
            operator_name="MyOp",
            operator_lib_file=lib_file,
            expression=["user:query"],
        )
        if with_cxx11abi0_file:
            custom_cfg.operator_lib_cxx11abi0_file = abi0_lib_file
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                custom_feature=feature_pb2.CustomFeature(
                    feature_name="custom_a",
                    operator_name="EditDistance",
                    operator_lib_file="pyfg/lib/libedit_distance.so",
                    expression=["user:query", "item:title"],
                    vocab_file=vocab_file,
                    default_bucketize_value=1,
                )
            ),
            feature_pb2.FeatureConfig(custom_feature=custom_cfg),
        ]
        features = feature_lib.create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        asset_dir = os.path.join(test_dir, "fg_output")
        os.makedirs(asset_dir)
        return features, asset_dir

    def test_create_fg_json_with_custom_feature(self):
        features, asset_dir = self._create_custom_features()
        fg_feats = feature_lib.create_fg_json(features, asset_dir=asset_dir)["features"]
        official_lib = fg_feats[0]["operator_lib_file"]
        custom_lib = fg_feats[1]["operator_lib_file"]
        self.assertTrue(official_lib.startswith("libedit_distance_"))
        self.assertEqual(
            custom_lib,
            f"libcustom_{hashlib.md5(b'custom operator lib').hexdigest()}.so",
        )
        self.assertEqual(fg_feats[0]["vocab_file"], _VOCAB_ASSET_NAME)
        self.assertEqual(
            sorted(os.listdir(asset_dir)),
            sorted([official_lib, custom_lib, _VOCAB_ASSET_NAME]),
        )

    def test_create_fg_json_for_odps(self):
        features, asset_dir = self._create_custom_features()
        fg_feats = feature_lib.create_fg_json(
            features, asset_dir=asset_dir, for_odps=True
        )["features"]
        # odps fg ships the official operator lib itself, keep its path as is.
        self.assertEqual(
            fg_feats[0]["operator_lib_file"], "pyfg/lib/libedit_distance.so"
        )
        abi0_hash = hashlib.md5(b"custom operator lib cxx11abi0").hexdigest()
        self.assertEqual(
            fg_feats[1]["operator_lib_file"], f"libcustom_abi0_{abi0_hash}.so"
        )
        # the vocab file of an official operator feature is still uploaded.
        self.assertEqual(fg_feats[0]["vocab_file"], _VOCAB_ASSET_NAME)
        self.assertEqual(
            sorted(os.listdir(asset_dir)),
            sorted([f"libcustom_abi0_{abi0_hash}.so", _VOCAB_ASSET_NAME]),
        )

    def test_create_fg_json_for_odps_without_cxx11abi0_file(self):
        features, asset_dir = self._create_custom_features(with_cxx11abi0_file=False)
        with self.assertRaisesRegex(ValueError, "operator_lib_cxx11abi0_file"):
            feature_lib.create_fg_json(features, asset_dir=asset_dir, for_odps=True)

    @staticmethod
    def _id_feature(pooling_factor=None, unique_id_factor=None, **dynamicemb):
        feat_cfg = feature_pb2.FeatureConfig(
            id_feature=feature_pb2.IdFeature(
                feature_name="cat_a", embedding_dim=8, num_buckets=100
            )
        )
        for k, v in dynamicemb.items():
            setattr(feat_cfg.id_feature.dynamicemb, k, v)
        constraints = feat_cfg.id_feature.embedding_constraints
        if pooling_factor is not None:
            constraints.pooling_factor = pooling_factor
        if unique_id_factor is not None:
            constraints.unique_id_factor = unique_id_factor
        return id_feature.IdFeature(feat_cfg)

    @parameterized.expand(
        [
            param("configured", pooling_factor=3.5, unique_id_factor=7.0),
            param("below_one", pooling_factor=0.5, unique_id_factor=0.25),
        ],
        name_func=parameterized_name_func,
    )
    def test_feature_statistics_populate_constraints(
        self, name, pooling_factor=None, unique_id_factor=None
    ):
        feature = self._id_feature(
            pooling_factor=pooling_factor, unique_id_factor=unique_id_factor
        )
        const = feature.parameter_constraints(feature.emb_bag_config)
        self.assertEqual(const.pooling_factors, [pooling_factor])
        self.assertEqual(const.unique_id_factor, unique_id_factor)
        self.assertEqual(const.feature_names, ["cat_a"])

    def test_a_feature_without_constraints_has_none(self):
        feature = self._id_feature()
        self.assertIsNone(feature.parameter_constraints(feature.emb_bag_config))

    @unittest.skipUnless(
        dynamicemb_util.has_dynamicemb, "dynamicemb is not installed; skipping."
    )
    @mark_ci_scope("gpu")
    def test_dynamicemb_takes_factors_from_embedding_constraints(self):
        feature = self._id_feature(
            pooling_factor=36.3, unique_id_factor=41.0, max_capacity=100_000
        )
        const = feature.parameter_constraints(feature.emb_bag_config)
        self.assertTrue(const.use_dynamicemb)
        self.assertAlmostEqual(const.pooling_factors[0], 36.3, places=5)
        self.assertAlmostEqual(const.unique_id_factor, 41.0, places=3)
        self.assertEqual(const.feature_names, ["cat_a"])

    @unittest.skipUnless(
        dynamicemb_util.has_dynamicemb, "dynamicemb is not installed; skipping."
    )
    @mark_ci_scope("gpu")
    def test_dynamicemb_without_factors_keeps_the_defaults(self):
        feature = self._id_feature(max_capacity=100_000)
        const = feature.parameter_constraints(feature.emb_bag_config)
        self.assertTrue(const.use_dynamicemb)
        self.assertEqual(const.pooling_factors, [1.0])
        self.assertIsNone(getattr(const, "unique_id_factor", None))

    @unittest.skipUnless(
        dynamicemb_util.has_dynamicemb, "dynamicemb is not installed; skipping."
    )
    @mark_ci_scope("gpu")
    def test_dynamicemb_rejects_other_embedding_constraints(self):
        feature = self._id_feature(max_capacity=100_000)
        feature.config.embedding_constraints.sharding_types.append("table_wise")
        with self.assertRaisesRegex(
            ValueError, "only pooling_factor and unique_id_factor"
        ):
            feature.parameter_constraints(feature.emb_bag_config)


class ProjectGroupedSequenceFeatureToScalarTest(unittest.TestCase):
    def _build_grouped(self, seq_sub_cfg):
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="cand_seq",
                    sequence_delim="|",
                    sequence_length=100,
                    features=[seq_sub_cfg],
                )
            ),
        ]
        return feature_lib.create_features(feature_cfgs)

    def test_projection_materializes_defaults_and_passes_through_create_features(self):
        # id_feature: default_value / value_dim materialization + create_features.
        id_sub_cfg = feature_pb2.SeqFeatureConfig(
            id_feature=feature_pb2.IdFeature(
                feature_name="video_id",
                expression="item:video_id",
                embedding_dim=32,
                num_buckets=10000000,
            )
        )
        features = self._build_grouped(id_sub_cfg)
        self.assertEqual(len(features), 1)
        sub_feature = features[0]
        self.assertTrue(sub_feature.is_grouped_sequence)
        # Sequence-effective defaults on the source.
        self.assertEqual(sub_feature.default_value, "0")
        self.assertEqual(sub_feature.value_dim, 1)

        scalar_cfg = feature_lib.project_grouped_sequence_feature_to_scalar(sub_feature)
        self.assertEqual(scalar_cfg.WhichOneof("feature"), "id_feature")
        # Materialized onto the scalar proto.
        self.assertEqual(scalar_cfg.id_feature.default_value, "0")
        self.assertTrue(scalar_cfg.id_feature.HasField("value_dim"))
        self.assertEqual(scalar_cfg.id_feature.value_dim, 1)
        # Source proto not mutated.
        self.assertEqual(sub_feature.feature_config.id_feature.default_value, "")
        self.assertFalse(sub_feature.feature_config.id_feature.HasField("value_dim"))

        # create_features rebuilds it as a top-level scalar feature.
        scalar_features = feature_lib.create_features([scalar_cfg])
        self.assertEqual(len(scalar_features), 1)
        scalar = scalar_features[0]
        self.assertEqual(scalar.name, "video_id")
        self.assertFalse(scalar.is_grouped_sequence)
        self.assertEqual(scalar.value_dim, 1)

        # raw_feature: confirms the helper isn't hard-coded to id_feature.
        raw_sub_cfg = feature_pb2.SeqFeatureConfig(
            raw_feature=feature_pb2.RawFeature(
                feature_name="watch_time", expression="user:watch_time"
            )
        )
        raw_features = self._build_grouped(raw_sub_cfg)
        raw_scalar_cfg = feature_lib.project_grouped_sequence_feature_to_scalar(
            raw_features[0]
        )
        self.assertEqual(raw_scalar_cfg.WhichOneof("feature"), "raw_feature")

    def test_projection_rejects_non_grouped_feature(self):
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="user_id")
            ),
        ]
        features = feature_lib.create_features(feature_cfgs)
        with self.assertRaisesRegex(ValueError, "is_grouped_sequence=False"):
            feature_lib.project_grouped_sequence_feature_to_scalar(features[0])


if __name__ == "__main__":
    unittest.main()
