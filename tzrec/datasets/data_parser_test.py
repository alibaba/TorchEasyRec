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


import os
import unittest

import pyarrow as pa
import pyfg
import torch
from parameterized import param, parameterized
from torchrec.sparse.jagged_tensor import (
    JaggedTensor,
    KeyedJaggedTensor,
    KeyedTensor,
    jt_is_equal,
    kjt_is_equal,
)

from tzrec.datasets.data_parser import DataParser
from tzrec.datasets.utils import BASE_DATA_GROUP
from tzrec.features.feature import FgMode, create_features, create_fg_json
from tzrec.protos import feature_pb2
from tzrec.utils.test_util import parameterized_name_func


class DataParserTest(unittest.TestCase):
    @parameterized.expand(
        [
            param("encoded", mode=FgMode.FG_NONE),
            param("dag", mode=FgMode.FG_DAG),
            param("normal", mode=FgMode.FG_NORMAL),
            param("bucketize", mode=FgMode.FG_BUCKETIZE),
        ],
        name_func=parameterized_name_func,
    )
    def test_weighted_sequence_id_with_map(self, _name, mode):
        config = feature_pb2.FeatureConfig(
            sequence_feature=feature_pb2.SequenceFeature(
                sequence_name="seq",
                sequence_length=4,
                sequence_delim=";",
                features=[
                    feature_pb2.SeqFeatureConfig(
                        id_feature=feature_pb2.IdFeature(
                            feature_name="tags",
                            expression="context:tags",
                            num_buckets=100,
                            value_dim=0,
                            embedding_dim=8,
                            weighted=True,
                            use_weight=True,
                            pooling="mean",
                        )
                    )
                ],
            )
        )
        parser = DataParser(
            create_features([config], fg_mode=mode), labels=["y"], sample_weights=["w"]
        )
        inputs = {
            "seq__tags": pa.array(
                [[{99: 1.0}], [{1: 1.0, 2: 3.0}, {}, {3: 2.0}], [], [{}]],
                type=pa.list_(pa.map_(pa.int64(), pa.float32())),
            ).slice(1),
            "y": pa.array([[1, 0], [], [1]]),
            "w": pa.array([[0.25, 0.5], [], [1.0]]),
        }
        batch = parser.to_batch(parser.parse(inputs))
        self.assertEqual(list(batch.sparse_features), ["__BASE___weighted"])
        weighted_kjt = batch.sparse_features["__BASE___weighted"]
        seq_mulval_length_kjt = batch.sequence_mulval_lengths["__BASE__"]
        if mode in (FgMode.FG_NONE, FgMode.FG_BUCKETIZE):
            lengths, key_lengths, seq_lengths = [3, 0, 0], [2, 0, 1, 0], [3, 0, 1]
        else:
            lengths, key_lengths, seq_lengths = [3, 1, 0], [2, 0, 1, 1, 0], [3, 1, 1]
        num_defaults = sum(lengths) - 3
        index = weighted_kjt.values().argsort()
        self.assertEqual(
            weighted_kjt.values()[index].tolist(), [0] * num_defaults + [1, 2, 3]
        )
        torch.testing.assert_close(
            weighted_kjt.weights()[index],
            torch.tensor([0.0] * num_defaults + [0.25, 0.75, 1.0]),
        )
        self.assertEqual(weighted_kjt.lengths().tolist(), lengths)
        self.assertEqual(seq_mulval_length_kjt.values().tolist(), key_lengths)
        self.assertEqual(seq_mulval_length_kjt.lengths().tolist(), seq_lengths)
        torch.testing.assert_close(
            batch.sample_weights["w"], torch.tensor([0.25, 0.5, 1.0])
        )
        inputs["w"] = pa.array([[0.25], [0.5], [1.0]])
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            parser.parse(inputs)

    def test_weighted_mean_with_zero_sequence_steps(self):
        seq = feature_pb2.SequenceFeature(sequence_name="s", sequence_length=3)
        for key, dim in (("tags", 0), ("id", 1)):
            seq.features.add().id_feature.CopyFrom(
                feature_pb2.IdFeature(
                    feature_name=key,
                    embedding_dim=4,
                    num_buckets=16,
                    value_dim=dim,
                    weighted=True,
                    use_weight=True,
                    pooling="mean",
                )
            )
        parser = DataParser(
            create_features([feature_pb2.FeatureConfig(sequence_feature=seq)])
        )
        empty = pa.array([[], []], type=pa.list_(pa.map_(pa.int64(), pa.float32())))
        data = parser.parse({"s__tags": empty, "s__id": empty})
        batch = parser.to_batch(data)
        weighted = batch.sparse_features[BASE_DATA_GROUP + "_weighted"]
        self.assertEqual(weighted.lengths().tolist(), [0, 0, 0, 0])
        self.assertEqual(weighted.weights().numel(), 0)
        self.assertEqual(
            batch.sequence_mulval_lengths[BASE_DATA_GROUP].values().numel(), 0
        )

    @parameterized.expand(
        [
            param("implicit", default="", weight=None),
            param("explicit", default="7", weight=None),
            param("unit", default="7", weight=1.0),
            param("fractional", default="7", weight=0.5),
        ],
        name_func=parameterized_name_func,
    )
    def test_mixed_sequence_default_alignment(self, name, default, weight):
        seq = feature_pb2.SequenceFeature(
            sequence_name="s", sequence_length=3, sequence_delim=";"
        )
        for key, kwargs in [
            ("plain", {}),
            ("single", {}),
            ("paired", {"weight_expression": "context:w", "use_weight": True}),
            ("tags", {"weighted": True, "use_weight": True}),
        ]:
            if kwargs.get("use_weight") and weight is not None:
                kwargs["default_weight"] = weight
            seq.features.add().id_feature.CopyFrom(
                feature_pb2.IdFeature(
                    feature_name=key,
                    expression="context:" + key,
                    embedding_dim=8,
                    num_buckets=100,
                    value_dim=1 if key == "single" else 0,
                    separator="|",
                    default_value=default,
                    **kwargs,
                )
            )
        configs = [feature_pb2.FeatureConfig(sequence_feature=seq)]
        raw = {
            "s__plain": [[], ["8", "", "9", "99"], [""], ["7"]],
            "s__paired": [[], ["8|8", "", "9", "99"], [""], ["7"]],
            "s__w": [[], ["1|2", "", "0.5", "42"], [""], ["2"]],
            "s__tags": [[], [{8: 3.0}, {}, {9: 0.5}, {99: 42.0}], [{}], [{7: 2.0}]],
        }
        raw["s__single"] = raw["s__plain"]
        map_type = pa.list_(pa.map_(pa.int64(), pa.float32()))
        inputs = {
            k: pa.array(v, type=map_type if k == "s__tags" else None)
            for k, v in raw.items()
        }
        features = create_features(configs, fg_mode=FgMode.FG_DAG)
        offline = pyfg.FgHandler(create_fg_json(features, remove_bucketizer=True), 1)
        encoded, status = offline(raw)
        self.assertTrue(status.ok(), status.message())
        for key in ("s__tags", "s__paired"):
            encoded[key] = pa.array(
                encoded[key], type=pa.list_(pa.map_(pa.string(), pa.float32()))
            )
        for key in ("s__plain", "s__single"):
            encoded[key] = pa.array(encoded[key])
        default_id = int(default or "0")
        fill_weight = weight if weight is not None else 0.0
        for mode in (FgMode.FG_DAG, FgMode.FG_NORMAL, FgMode.FG_BUCKETIZE):
            with self.subTest(mode=mode):
                parser = DataParser(create_features(configs, fg_mode=mode))
                data = parser.parse(
                    dict(encoded if mode == FgMode.FG_BUCKETIZE else inputs)
                )
                batch = parser.to_batch(data)
                for key in ("s__plain", "s__paired", "s__tags"):
                    self.assertEqual(data[key + ".lengths"].tolist(), [1, 3, 1, 1])
                    self.assertEqual(
                        batch.sequence_mulval_lengths[BASE_DATA_GROUP][key]
                        .lengths()
                        .tolist(),
                        [1, 3, 1, 1],
                    )
                for key in ("s__plain", "s__paired"):
                    self.assertEqual(data[key + ".key_lengths"].tolist(), [1] * 6)
                    self.assertEqual(
                        data[key + ".values"].tolist(),
                        [default_id, 8, default_id, 9, default_id, 7],
                    )
                self.assertEqual(
                    data["s__tags.key_lengths"].tolist(), [1, 1, 0, 1, 0, 1]
                )
                self.assertEqual(data["s__tags.values"].tolist(), [default_id, 8, 9, 7])
                self.assertEqual(
                    data["s__tags.weights"].tolist(), [fill_weight, 3, 0.5, 2]
                )
                torch.testing.assert_close(
                    data["s__single.lengths"], data["s__plain.lengths"]
                )
                torch.testing.assert_close(
                    data["s__single.values"], data["s__plain.values"]
                )
                self.assertNotIn("s__single.key_lengths", data)
                self.assertNotIn("s__plain.weights", data)
                self.assertEqual(
                    data["s__paired.weights"].tolist(),
                    [fill_weight, 3, fill_weight, 0.5, fill_weight, 2],
                )

    def tearDown(self):
        os.environ.pop("INPUT_TILE", None)
        os.environ.pop("INPUT_TILE_3_ONLINE", None)
        os.environ.pop("HARD_SEARCH_INPUT_TILE", None)

    @parameterized.expand(
        [
            (mode, tile)
            for mode in (FgMode.FG_NONE, FgMode.FG_NORMAL, FgMode.FG_DAG)
            for tile in ("0", "2", "3")
        ],
        name_func=parameterized_name_func,
    )
    def test_passthrough_roundtrip(self, mode, tile):
        os.environ["INPUT_TILE"] = tile
        seq = feature_pb2.SequenceFeature(sequence_name="events", sequence_length=8)
        for name in ("sid", "tags"):
            feature = seq.features.add().id_feature
            feature.feature_name = name
            feature.expression = "item:" + name
            feature.num_buckets = 100
            feature.value_dim = 2
            if name == "tags":
                feature.embedding_dim = 8
        configs = [
            feature_pb2.FeatureConfig(sequence_feature=seq),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="session",
                    expression="item:session",
                    num_buckets=2**63 - 1,
                    value_dim=1,
                )
            ),
        ]
        parser = DataParser(create_features(configs, fg_mode=mode))
        data = parser.parse(
            {
                "events__sid": pa.array([[[1, 2], [3]], [[4, 5]]]),
                "events__tags": pa.array([[[6], [7, 8]], [[9]]]),
                "session": pa.array([2**53 + 1, 2**53 + 2]),
            }
        )
        batch = parser.to_batch(data).to(torch.device("cpu"))
        suffix = "_user" if tile == "3" else ""
        self.assertEqual(
            batch.sparse_features[BASE_DATA_GROUP + suffix].keys(), ["events__tags"]
        )
        self.assertEqual(
            batch.sequence_mulval_lengths[
                BASE_DATA_GROUP + "_passthrough" + suffix
            ].keys(),
            ["events__sid"],
        )
        result = batch.to_dict(sparse_dtype=torch.int32)
        self.assertEqual(result["events__tags.values"].dtype, torch.int32)
        for name in ("session", "events__sid"):
            key = name + ".values"
            self.assertEqual(result[key].dtype, torch.int64)
            torch.testing.assert_close(result[key], data[key])
        self.assertEqual(result["events__sid.lengths"].tolist(), [2, 1])
        self.assertEqual(result["events__sid.key_lengths"].tolist(), [2, 1, 2])

    def test_passthrough_grouped_sid_empty_rows_have_zero_length(self):
        seq = feature_pb2.SequenceFeature(
            sequence_name="hist",
            sequence_length=4,
            sequence_delim=";",
            features=[
                feature_pb2.SeqFeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="sid",
                        expression="item:sid_codes",
                        separator=",",
                        value_dim=3,
                        num_buckets=24,
                    )
                )
            ],
        )
        config = feature_pb2.FeatureConfig(sequence_feature=seq)
        nested = pa.array(
            [[[1, 5, 9], [0, 4, 8]], [], None],
            type=pa.list_(pa.list_(pa.int64())),
        )
        for mode, input_name in (
            (FgMode.FG_NONE, "hist__sid"),
            (FgMode.FG_NORMAL, "hist__sid_codes"),
            (FgMode.FG_DAG, "hist__sid_codes"),
        ):
            with self.subTest(mode=mode):
                parser = DataParser(create_features([config], fg_mode=mode))
                data = parser.parse({input_name: nested})
                self.assertEqual(data["hist__sid.values"].tolist(), [1, 5, 9, 0, 4, 8])
                self.assertEqual(data["hist__sid.lengths"].tolist(), [2, 0, 0])
                self.assertEqual(data["hist__sid.key_lengths"].tolist(), [3, 3])

        for mode in (FgMode.FG_NORMAL, FgMode.FG_DAG):
            with self.subTest(mode=mode, input="string"):
                parser = DataParser(create_features([config], fg_mode=mode))
                data = parser.parse(
                    {
                        "hist__sid_codes": pa.array(
                            ["1,5,9;0,4,8", "", None], type=pa.string()
                        )
                    }
                )
                self.assertEqual(data["hist__sid.values"].tolist(), [1, 5, 9, 0, 4, 8])
                self.assertEqual(data["hist__sid.lengths"].tolist(), [2, 0, 0])
                self.assertEqual(data["hist__sid.key_lengths"].tolist(), [3, 3])

    def test_nofg(self):
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="cat_a", embedding_dim=16, num_buckets=100
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="tag_b", embedding_dim=8, num_buckets=1000
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="int_a")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="int_b", value_dim=2)
            ),
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="click_seq",
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="cat_a",
                                embedding_dim=16,
                                num_buckets=100,
                            )
                        ),
                        feature_pb2.SeqFeatureConfig(
                            raw_feature=feature_pb2.RawFeature(
                                feature_name="int_a", fg_encoded_default_value="0"
                            )
                        ),
                    ],
                )
            ),
        ]
        features = create_features(feature_cfgs)

        data_parser = DataParser(features=features, labels=["label"])

        data = data_parser.parse(
            input_data={
                "cat_a": pa.array([1, 2, 3]),
                "tag_b": pa.array(["4\x035", "", "6"]),
                "int_a": pa.array([7, 8, 9], pa.float32()),
                "int_b": pa.array(["27\x0337", "28\x0338", "29\x0339"]),
                "click_seq__cat_a": pa.array(["10;11;12", "13", ""]),
                "click_seq__int_a": pa.array(["14;15;16", "17", ""]),
                "label": pa.array([0, 0, 1], pa.int32()),
            }
        )

        expected_cat_a_values = torch.tensor([1, 2, 3], dtype=torch.int64)
        expected_cat_a_lengths = torch.tensor([1, 1, 1], dtype=torch.int32)
        expected_tag_b_values = torch.tensor([4, 5, 6], dtype=torch.int64)
        expected_tag_b_lengths = torch.tensor([2, 0, 1], dtype=torch.int32)
        expected_int_a_values = torch.tensor([[7], [8], [9]], dtype=torch.float32)
        expected_int_b_values = torch.tensor(
            [[27, 37], [28, 38], [29, 39]], dtype=torch.float32
        )
        expected_seq_cat_a_values = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
        expected_seq_cat_a_seq_lengths = torch.tensor([3, 1, 0], dtype=torch.int32)
        expected_seq_int_a_values = torch.tensor(
            [[14], [15], [16], [17], [0]], dtype=torch.float32
        )
        expected_seq_int_a_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_label = torch.tensor([0, 0, 1], dtype=torch.int64)
        torch.testing.assert_close(data["cat_a.values"], expected_cat_a_values)
        torch.testing.assert_close(data["cat_a.lengths"], expected_cat_a_lengths)
        torch.testing.assert_close(data["tag_b.values"], expected_tag_b_values)
        torch.testing.assert_close(data["tag_b.lengths"], expected_tag_b_lengths)
        torch.testing.assert_close(data["int_a.values"], expected_int_a_values)
        torch.testing.assert_close(data["int_b.values"], expected_int_b_values)
        torch.testing.assert_close(
            data["click_seq__cat_a.values"], expected_seq_cat_a_values
        )
        torch.testing.assert_close(
            data["click_seq__cat_a.lengths"], expected_seq_cat_a_seq_lengths
        )
        torch.testing.assert_close(
            data["click_seq__int_a.values"], expected_seq_int_a_values
        )
        torch.testing.assert_close(
            data["click_seq__int_a.lengths"], expected_seq_int_a_seq_lengths
        )
        torch.testing.assert_close(data["label"], expected_label)

        expected_dense_feat = KeyedTensor(
            keys=["int_a", "int_b"],
            length_per_key=[1, 2],
            values=torch.tensor(
                [[7, 27, 37], [8, 28, 38], [9, 29, 39]], dtype=torch.float32
            ),
        )
        expected_sparse_feat = KeyedJaggedTensor.from_lengths_sync(
            keys=["cat_a", "tag_b", "click_seq__cat_a"],
            values=torch.tensor([1, 2, 3, 4, 5, 6, 10, 11, 12, 13]),
            lengths=torch.tensor([1, 1, 1, 2, 0, 1, 3, 1, 0], dtype=torch.int32),
        )
        expected_seq_dense_feat = JaggedTensor(
            values=torch.tensor([[14], [15], [16], [17], [0]], dtype=torch.float32),
            lengths=torch.tensor([3, 1, 1], dtype=torch.int32),
        )
        batch = data_parser.to_batch(data)
        torch.testing.assert_close(
            batch.dense_features["__BASE__"].values(), expected_dense_feat.values()
        )
        self.assertTrue(
            kjt_is_equal(batch.sparse_features["__BASE__"], expected_sparse_feat)
        )
        self.assertTrue(
            jt_is_equal(
                batch.sequence_dense_features["click_seq__int_a"],
                expected_seq_dense_feat,
            )
        )
        torch.testing.assert_close(batch.labels["label"], expected_label)

    def test_list_label(self):
        """A label stored as a list column is parsed into a jagged label."""
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="cat_a", embedding_dim=16, num_buckets=100
                )
            ),
        ]
        features = create_features(feature_cfgs)

        data_parser = DataParser(features=features, labels=["label", "list_label"])

        data = data_parser.parse(
            input_data={
                "cat_a": pa.array([1, 2, 3]),
                "label": pa.array([0, 0, 1], pa.int32()),
                "list_label": pa.array([[4], [5], [6]], pa.list_(pa.int32())),
            }
        )
        batch = data_parser.to_batch(data)

        torch.testing.assert_close(
            batch.labels["label"], torch.tensor([0, 0, 1], dtype=torch.int64)
        )
        self.assertNotIn("list_label", batch.labels)
        torch.testing.assert_close(
            batch.jagged_labels["list_label"].values(),
            torch.tensor([4, 5, 6], dtype=torch.int64),
        )

    def test_list_labels_with_sample_weights(self):
        feature = feature_pb2.FeatureConfig(
            id_feature=feature_pb2.IdFeature(
                feature_name="id", embedding_dim=4, num_buckets=16
            )
        )
        parser = DataParser(
            create_features([feature]),
            labels=["click", "score"],
            sample_weights=["item_weight", "sample_weight"],
        )
        inputs = {
            "id": pa.array([1, 2, 3]),
            "click": pa.array([[1, 0], [], [1]], type=pa.list_(pa.int32())),
            "score": pa.array([[0.5, 1.5], [], [2.5]], type=pa.list_(pa.float64())),
            "item_weight": pa.array([[9.0], [0.25, 0.5], [], [1.0]]).slice(1),
            "sample_weight": pa.array([0.5, 0.25, 1.0]),
        }
        batch = parser.to_batch(parser.parse(inputs))
        for name, values in [
            ("click", torch.tensor([1, 0, 1], dtype=torch.int64)),
            ("score", torch.tensor([0.5, 1.5, 2.5], dtype=torch.float32)),
        ]:
            label = batch.jagged_labels[name]
            self.assertEqual(label.lengths().tolist(), [2, 0, 1])
            torch.testing.assert_close(label.values(), values)
        torch.testing.assert_close(
            batch.sample_weights["item_weight"], torch.tensor([0.25, 0.5, 1.0])
        )
        torch.testing.assert_close(
            batch.sample_weights["sample_weight"], torch.tensor([0.5, 0.25, 1.0])
        )

    def test_sample_weight_does_not_constrain_other_tasks(self):
        feature = feature_pb2.FeatureConfig(
            id_feature=feature_pb2.IdFeature(
                feature_name="id", embedding_dim=4, num_buckets=16
            )
        )
        parser = DataParser(
            create_features([feature]), labels=["click", "score"], sample_weights=["w"]
        )
        batch = parser.to_batch(
            parser.parse(
                {
                    "id": pa.array([1, 2]),
                    "click": pa.array([[1, 0], [1]]),
                    "score": pa.array([[1.0], []]),
                    "w": pa.array([[0.25, 0.5], [1.0]]),
                }
            )
        )
        self.assertEqual(batch.jagged_labels["click"].lengths().tolist(), [2, 1])
        self.assertEqual(batch.jagged_labels["score"].lengths().tolist(), [1, 0])
        self.assertEqual(batch.sample_weights["w"].tolist(), [0.25, 0.5, 1.0])

    def test_fg_encoded_mixed_sequence_slice(self):
        seq = feature_pb2.SequenceFeature(sequence_name="s", sequence_length=3)
        for name, dim in [("id", 1), ("tags", 0), ("weighted", 0)]:
            seq.features.add().id_feature.CopyFrom(
                feature_pb2.IdFeature(
                    feature_name=name,
                    embedding_dim=4,
                    num_buckets=16,
                    value_dim=dim,
                    weighted=name == "weighted",
                    use_weight=name == "weighted",
                )
            )
        for name, dim in [("score", 1), ("vec", 2)]:
            seq.features.add().raw_feature.CopyFrom(
                feature_pb2.RawFeature(feature_name=name, value_dim=dim)
            )
        parser = DataParser(
            create_features([feature_pb2.FeatureConfig(sequence_feature=seq)])
        )
        inputs = {
            "s__id": pa.array([[9], [1, 2], [], [3], [9]]),
            "s__tags": pa.array([[[9]], [[1], []], [], [[3]], [[9]]]),
            "s__weighted": pa.array(
                [[{9: 1.0}], [{1: 0.5}, {}], [], [{3: 1.0}], [{9: 1.0}]],
                type=pa.list_(pa.map_(pa.int64(), pa.float32())),
            ),
            "s__score": pa.array(
                [[9], [1, 2], [], [3], [9]], type=pa.list_(pa.float32())
            ),
            "s__vec": pa.array(
                [[[9, 9]], [[1, 1], [2, 2]], [], [[3, 3]], [[9, 9]]],
                type=pa.list_(pa.list_(pa.float32())),
            ),
        }
        for offset in (0, 1):
            sliced = parser.parse({k: v.slice(offset, 3) for k, v in inputs.items()})
            compact = parser.parse(
                {k: v.take(list(range(offset, offset + 3))) for k, v in inputs.items()}
            )
            torch.testing.assert_close(sliced, compact)

    def test_fg_encoded_id_with_weight(self):
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="cat_a",
                    embedding_dim=16,
                    num_buckets=100,
                    weighted=True,
                    use_weight=True,
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="cat_a1",
                    embedding_dim=16,
                    num_buckets=100,
                    weighted=True,
                    use_weight=True,
                    fg_encoded_default_value="0",
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="tag_b",
                    embedding_dim=8,
                    num_buckets=1000,
                    weighted=True,
                    use_weight=True,
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="tag_b1",
                    embedding_dim=8,
                    num_buckets=1000,
                    weighted=True,
                    use_weight=True,
                    fg_encoded_default_value="0",
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="int_a")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="int_b", value_dim=2)
            ),
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="click_seq",
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="cat_a", embedding_dim=16, num_buckets=100
                            )
                        ),
                        feature_pb2.SeqFeatureConfig(
                            raw_feature=feature_pb2.RawFeature(
                                feature_name="int_a", fg_encoded_default_value="0"
                            )
                        ),
                    ],
                )
            ),
        ]
        features = create_features(feature_cfgs)

        data_parser = DataParser(features=features, labels=["label"])

        data = data_parser.parse(
            input_data={
                "cat_a": pa.array(
                    [{1: 2.0}, {2: 1.0}, {3: 3.5}],
                    type=pa.map_(pa.int64(), pa.float32()),
                ),
                "cat_a1": pa.array(
                    [{1: 2.0}, None, {3: 3.5}], type=pa.map_(pa.int64(), pa.float32())
                ),
                "tag_b": pa.array(["4:2.3\x035:2.4", "", "6:2.5"]),
                "tag_b1": pa.array(["4:2.3\x035:2.4", "", "6:2.5"]),
                "int_a": pa.array([7, 8, 9], pa.float32()),
                "int_b": pa.array(["27\x0337", "28\x0338", "29\x0339"]),
                "click_seq__cat_a": pa.array(["10;11;12", "13", ""]),
                "click_seq__int_a": pa.array(["14;15;16", "17", ""]),
                "label": pa.array([0, 0, 1], pa.int32()),
            }
        )

        expected_cat_a_values = torch.tensor([1, 2, 3], dtype=torch.int64)
        expected_cat_a_lengths = torch.tensor([1, 1, 1], dtype=torch.int32)
        expected_cat_a_weights = torch.tensor([2.0, 1.0, 3.5], dtype=torch.float32)
        expected_cat_a1_values = torch.tensor([1, 0, 3], dtype=torch.int64)
        expected_cat_a1_lengths = torch.tensor([1, 1, 1], dtype=torch.int32)
        expected_cat_a1_weights = torch.tensor([2.0, 0.0, 3.5], dtype=torch.float32)
        expected_tag_b_values = torch.tensor([4, 5, 6], dtype=torch.int64)
        expected_tag_b_lengths = torch.tensor([2, 0, 1], dtype=torch.int32)
        expected_tag_b_weights = torch.tensor([2.3, 2.4, 2.5], dtype=torch.float32)
        expected_tag_b1_values = torch.tensor([4, 5, 0, 6], dtype=torch.int64)
        expected_tag_b1_lengths = torch.tensor([2, 1, 1], dtype=torch.int32)
        expected_tag_b1_weights = torch.tensor(
            [2.3, 2.4, 0.0, 2.5], dtype=torch.float32
        )
        expected_int_a_values = torch.tensor([[7], [8], [9]], dtype=torch.float32)
        expected_int_b_values = torch.tensor(
            [[27, 37], [28, 38], [29, 39]], dtype=torch.float32
        )
        expected_seq_cat_a_values = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
        expected_seq_cat_a_seq_lengths = torch.tensor([3, 1, 0], dtype=torch.int32)
        expected_seq_int_a_values = torch.tensor(
            [[14], [15], [16], [17], [0]], dtype=torch.float32
        )
        expected_seq_int_a_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_label = torch.tensor([0, 0, 1], dtype=torch.int64)
        torch.testing.assert_close(data["cat_a.values"], expected_cat_a_values)
        torch.testing.assert_close(data["cat_a.lengths"], expected_cat_a_lengths)
        torch.testing.assert_close(data["cat_a.weights"], expected_cat_a_weights)
        torch.testing.assert_close(data["cat_a1.values"], expected_cat_a1_values)
        torch.testing.assert_close(data["cat_a1.lengths"], expected_cat_a1_lengths)
        torch.testing.assert_close(data["cat_a1.weights"], expected_cat_a1_weights)
        torch.testing.assert_close(data["tag_b.values"], expected_tag_b_values)
        torch.testing.assert_close(data["tag_b.lengths"], expected_tag_b_lengths)
        torch.testing.assert_close(data["tag_b.weights"], expected_tag_b_weights)
        torch.testing.assert_close(data["tag_b1.values"], expected_tag_b1_values)
        torch.testing.assert_close(data["tag_b1.lengths"], expected_tag_b1_lengths)
        torch.testing.assert_close(data["tag_b1.weights"], expected_tag_b1_weights)
        torch.testing.assert_close(data["int_a.values"], expected_int_a_values)
        torch.testing.assert_close(data["int_b.values"], expected_int_b_values)
        torch.testing.assert_close(
            data["click_seq__cat_a.values"], expected_seq_cat_a_values
        )
        torch.testing.assert_close(
            data["click_seq__cat_a.lengths"], expected_seq_cat_a_seq_lengths
        )
        torch.testing.assert_close(
            data["click_seq__int_a.values"], expected_seq_int_a_values
        )
        torch.testing.assert_close(
            data["click_seq__int_a.lengths"], expected_seq_int_a_seq_lengths
        )
        torch.testing.assert_close(data["label"], expected_label)

        expected_dense_feat = KeyedTensor(
            keys=["int_a", "int_b"],
            length_per_key=[1, 2],
            values=torch.tensor(
                [[7, 27, 37], [8, 28, 38], [9, 29, 39]], dtype=torch.float32
            ),
        )
        expected_sparse_feat = KeyedJaggedTensor.from_lengths_sync(
            keys=["cat_a", "cat_a1", "tag_b", "tag_b1", "click_seq__cat_a"],
            values=torch.tensor(
                [1, 2, 3, 1, 0, 3, 4, 5, 6, 4, 5, 0, 6, 10, 11, 12, 13]
            ),
            lengths=torch.tensor(
                [1, 1, 1, 1, 1, 1, 2, 0, 1, 2, 1, 1, 3, 1, 0], dtype=torch.int32
            ),
            weights=torch.tensor(
                [
                    2.0,
                    1.0,
                    3.5,
                    2.0,
                    0.0,
                    3.5,
                    2.3,
                    2.4,
                    2.5,
                    2.3,
                    2.4,
                    0.0,
                    2.5,
                    1,
                    1,
                    1,
                    1,
                ],
                dtype=torch.float32,
            ),
        )
        expected_seq_dense_feat = JaggedTensor(
            values=torch.tensor([[14], [15], [16], [17], [0]], dtype=torch.float32),
            lengths=torch.tensor([3, 1, 1], dtype=torch.int32),
        )
        batch = data_parser.to_batch(data)
        torch.testing.assert_close(
            batch.dense_features["__BASE__"].values(), expected_dense_feat.values()
        )
        self.assertTrue(
            kjt_is_equal(batch.sparse_features["__BASE__"], expected_sparse_feat)
        )
        self.assertTrue(
            jt_is_equal(
                batch.sequence_dense_features["click_seq__int_a"],
                expected_seq_dense_feat,
            )
        )
        torch.testing.assert_close(batch.labels["label"], expected_label)

    def _create_test_fg_feature_cfgs(
        self,
        tag_b_weighted=False,
        tag_b_seq=False,
        with_const=False,
        with_stub_feat=False,
        tag_b_use_weight=True,
        tag_b_pooling="sum",
    ):
        seq_sub_feas = [
            feature_pb2.SeqFeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="f_cat_a",
                    expression="item:cat_a",
                    embedding_dim=16,
                    num_buckets=100,
                )
            ),
            feature_pb2.SeqFeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="f_int_a", expression="item:int_a"
                )
            ),
        ]
        if tag_b_seq:
            seq_sub_feas.append(
                feature_pb2.SeqFeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="f_tag_b",
                        expression="item:tag_b",
                        embedding_dim=8,
                        num_buckets=1000,
                        value_dim=0,
                    )
                ),
            )
        if with_stub_feat:
            seq_sub_feas.append(
                feature_pb2.SeqFeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="f_cat_a_stub",
                        expression="item:cat_a",
                        stub_type=True,
                    )
                )
            )
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="f_cat_a",
                    expression="item:cat_a",
                    embedding_dim=16,
                    num_buckets=100,
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="f_tag_b",
                    expression="user:tag_b",
                    embedding_dim=8,
                    num_buckets=1000,
                    weighted=tag_b_weighted,
                    use_weight=tag_b_use_weight,
                    pooling=tag_b_pooling,
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="f_int_a", expression="user:int_a"
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="f_int_b", expression="item:int_b", value_dim=2
                )
            ),
            feature_pb2.FeatureConfig(
                lookup_feature=feature_pb2.LookupFeature(
                    feature_name="f_lookup_a", map="user:map_a", key="item:cat_a"
                )
            ),
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="click_seq",
                    features=seq_sub_feas,
                )
            ),
        ]
        if with_const:
            feature_cfgs.append(
                feature_pb2.FeatureConfig(
                    lookup_feature=feature_pb2.LookupFeature(
                        feature_name="f_lookup_b", map="user:map_a", key="const:1"
                    )
                ),
            )
        if with_stub_feat:
            feature_cfgs.append(
                feature_pb2.FeatureConfig(
                    combo_feature=feature_pb2.ComboFeature(
                        feature_name="f_combo_a",
                        expression=["feature:click_seq__f_cat_a_stub", "item:cat_a"],
                        hash_bucket_size=100,
                    )
                ),
            )
        return feature_cfgs

    @parameterized.expand(
        [
            [FgMode.FG_NORMAL, False, False],
            [FgMode.FG_DAG, False, False],
            [FgMode.FG_NORMAL, True, False],
            [FgMode.FG_DAG, True, False],
            [FgMode.FG_NORMAL, False, True],
            [FgMode.FG_DAG, False, True],
        ]
    )
    def test_fg(self, fg_mode, weigted_id, complex_type=False):
        feature_cfgs = self._create_test_fg_feature_cfgs(
            tag_b_weighted=weigted_id, tag_b_seq=True
        )
        features = create_features(feature_cfgs, fg_mode=fg_mode)
        data_parser = DataParser(features=features, labels=["label"])
        self.assertEqual(
            sorted(list(data_parser.feature_input_names)),
            [
                "cat_a",
                "click_seq__cat_a",
                "click_seq__int_a",
                "click_seq__tag_b",
                "int_a",
                "int_b",
                "map_a",
                "tag_b",
            ],
        )
        if complex_type:
            input_data = {
                "cat_a": pa.array([1, 2, 3]),
                "tag_b": pa.array(
                    [{4: 0.1, 5: 0.2}, {}, {6: 0.3}],
                    type=pa.map_(pa.int64(), pa.float32()),
                )
                if weigted_id
                else pa.array([[4, 5], [], [6]], type=pa.list_(pa.int64())),
                "int_a": pa.array([7, 8, 9], pa.float32()),
                "int_b": pa.array(
                    [[27, 37], [28, 38], [29, 39]], type=pa.list_(pa.float32())
                ),
                "map_a": pa.array(
                    [{"1": 0.1, "3": 0.2}, {}, {"1": 0.1, "3": 0.2}],
                    type=pa.map_(pa.string(), pa.float32()),
                ),
                "click_seq__cat_a": pa.array(
                    [[10, 11, 12], [13], []], type=pa.list_(pa.int64())
                ),
                "click_seq__int_a": pa.array(
                    [[14, 15, 16], [17], []], type=pa.list_(pa.float32())
                ),
                "click_seq__tag_b": pa.array(
                    [[["17", "18"], ["19"], ["20", "21"]], [["22"]], [[]]],
                    type=pa.list_(pa.list_(pa.string())),
                ),
                "label": pa.array([0, 0, 1], pa.int32()),
                "__SAMPLE_MASK__": pa.array([True, False, False]),
            }
        else:
            input_data = {
                "cat_a": pa.array([1, 2, 3]),
                "tag_b": pa.array(["4:0.1\x1d5:0.2", "", "6:0.3"])
                if weigted_id
                else pa.array(["4\x1d5", "", "6"]),
                "int_a": pa.array([7, 8, 9], pa.float32()),
                "int_b": pa.array(["27\x1d37", "28\x1d38", "29\x1d39"]),
                "map_a": pa.array(["1:0.1\x1d3:0.2", "", "1:0.1\x1d3:0.2"]),
                "click_seq__cat_a": pa.array(["10;11;12", "13", ""]),
                "click_seq__int_a": pa.array(["14;15;16", "17", ""]),
                "click_seq__tag_b": pa.array(["17\x1d18;19;20\x1d21", "22", ""]),
                "label": pa.array([0, 0, 1], pa.int32()),
                "__SAMPLE_MASK__": pa.array([True, False, False]),
            }

        data = data_parser.parse(input_data=input_data)

        expected_cat_a_values = torch.tensor([1, 2, 3], dtype=torch.int64)
        expected_cat_a_lengths = torch.tensor([1, 1, 1], dtype=torch.int32)
        expected_tag_b_values = torch.tensor([4, 5, 6], dtype=torch.int64)
        expected_tag_b_lengths = torch.tensor([2, 0, 1], dtype=torch.int32)
        expected_tag_b_weights = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
        expected_int_a_values = torch.tensor([[7], [8], [9]], dtype=torch.float32)
        expected_int_b_values = torch.tensor(
            [[27, 37], [28, 38], [29, 39]], dtype=torch.float32
        )
        expected_lookup_a_values = torch.tensor(
            [[0.1], [0.0], [0.2]], dtype=torch.float32
        )
        expected_seq_cat_a_values = torch.tensor([10, 11, 12, 13, 0], dtype=torch.int64)
        expected_seq_cat_a_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_seq_int_a_values = torch.tensor(
            [[14], [15], [16], [17], [0]], dtype=torch.float32
        )
        expected_seq_int_a_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_seq_tag_b_values = torch.tensor(
            [17, 18, 19, 20, 21, 22, 0], dtype=torch.int64
        )
        expected_seq_tag_b_key_lengths = torch.tensor(
            [2, 1, 2, 1, 1], dtype=torch.int32
        )
        expected_seq_tag_b_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_label = torch.tensor([0, 0, 1], dtype=torch.int64)
        torch.testing.assert_close(data["f_cat_a.values"], expected_cat_a_values)
        torch.testing.assert_close(data["f_cat_a.lengths"], expected_cat_a_lengths)
        torch.testing.assert_close(data["f_tag_b.lengths"], expected_tag_b_lengths)
        if weigted_id:
            tag_b_idx = torch.argsort(data["f_tag_b.values"][:2])
            tag_b_values = torch.cat(
                [data["f_tag_b.values"][tag_b_idx], data["f_tag_b.values"][2:]]
            )
            tag_b_weights = torch.cat(
                [data["f_tag_b.weights"][tag_b_idx], data["f_tag_b.weights"][2:]]
            )
            torch.testing.assert_close(tag_b_values, expected_tag_b_values)
            torch.testing.assert_close(tag_b_weights, expected_tag_b_weights)
        else:
            torch.testing.assert_close(data["f_tag_b.values"], expected_tag_b_values)
        torch.testing.assert_close(data["f_int_a.values"], expected_int_a_values)
        torch.testing.assert_close(data["f_int_b.values"], expected_int_b_values)
        torch.testing.assert_close(data["f_lookup_a.values"], expected_lookup_a_values)
        torch.testing.assert_close(
            data["click_seq__f_cat_a.values"], expected_seq_cat_a_values
        )
        torch.testing.assert_close(
            data["click_seq__f_cat_a.lengths"], expected_seq_cat_a_seq_lengths
        )
        torch.testing.assert_close(
            data["click_seq__f_int_a.values"], expected_seq_int_a_values
        )
        torch.testing.assert_close(
            data["click_seq__f_int_a.lengths"], expected_seq_int_a_seq_lengths
        )
        torch.testing.assert_close(
            data["click_seq__f_tag_b.values"], expected_seq_tag_b_values
        )
        torch.testing.assert_close(
            data["click_seq__f_tag_b.key_lengths"], expected_seq_tag_b_key_lengths
        )
        torch.testing.assert_close(
            data["click_seq__f_tag_b.lengths"], expected_seq_tag_b_seq_lengths
        )
        torch.testing.assert_close(data["label"], expected_label)

        batch = data_parser.to_batch(data)

        expected_dense_feat = KeyedTensor(
            keys=["f_int_a", "f_int_b", "f_lookup_a"],
            length_per_key=[1, 2, 1],
            values=torch.tensor(
                [[7, 27, 37, 0.1], [8, 28, 38, 0.0], [9, 29, 39, 0.2]],
                dtype=torch.float32,
            ),
        )
        if weigted_id:
            expected_sparse_feat = KeyedJaggedTensor.from_lengths_sync(
                keys=["f_cat_a", "f_tag_b", "click_seq__f_cat_a", "click_seq__f_tag_b"],
                values=torch.tensor(
                    [1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 0, 17, 18, 19, 20, 21, 22, 0]
                ),
                lengths=torch.tensor(
                    [1, 1, 1, 2, 0, 1, 3, 1, 1, 5, 1, 1], dtype=torch.int32
                ),
                weights=torch.tensor(
                    [
                        1.0,
                        1.0,
                        1.0,
                        0.1,
                        0.2,
                        0.3,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                    ]
                ),
            )
            sparse_feat = batch.sparse_features["__BASE__"]
            sparse_feat_values = sparse_feat.values()
            sparse_feat_weights = sparse_feat.weights()
            tag_b_idx = torch.argsort(sparse_feat.values()[3:5]) + 3
            sparse_feat_values = torch.cat(
                [
                    sparse_feat_values[:3],
                    sparse_feat_values[tag_b_idx],
                    sparse_feat_values[5:],
                ]
            )
            sparse_feat_weights = torch.cat(
                [
                    sparse_feat_weights[:3],
                    sparse_feat_weights[tag_b_idx],
                    sparse_feat_weights[5:],
                ]
            )
            sparse_feat = KeyedJaggedTensor(
                keys=sparse_feat.keys(),
                values=sparse_feat_values,
                lengths=sparse_feat.lengths(),
                weights=sparse_feat_weights,
            )
            self.assertTrue(kjt_is_equal(sparse_feat, expected_sparse_feat))
        else:
            expected_sparse_feat = KeyedJaggedTensor.from_lengths_sync(
                keys=["f_cat_a", "f_tag_b", "click_seq__f_cat_a", "click_seq__f_tag_b"],
                values=torch.tensor(
                    [1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 0, 17, 18, 19, 20, 21, 22, 0]
                ),
                lengths=torch.tensor(
                    [1, 1, 1, 2, 0, 1, 3, 1, 1, 5, 1, 1], dtype=torch.int32
                ),
            )
            self.assertTrue(
                kjt_is_equal(batch.sparse_features["__BASE__"], expected_sparse_feat)
            )
        expected_seq_mulval_lengths_user = KeyedJaggedTensor.from_lengths_sync(
            keys=["click_seq__f_tag_b"],
            values=torch.tensor([2, 1, 2, 1, 1], dtype=torch.int32),
            lengths=torch.tensor([3, 1, 1], dtype=torch.int32),
        )
        expected_seq_dense_feat = JaggedTensor(
            values=torch.tensor([[14], [15], [16], [17], [0]], dtype=torch.float32),
            lengths=torch.tensor([3, 1, 1], dtype=torch.int32),
        )

        torch.testing.assert_close(
            batch.dense_features["__BASE__"].values(), expected_dense_feat.values()
        )

        self.assertTrue(
            kjt_is_equal(
                batch.sequence_mulval_lengths["__BASE__"],
                expected_seq_mulval_lengths_user,
            )
        )
        self.assertTrue(
            jt_is_equal(
                batch.sequence_dense_features["click_seq__f_int_a"],
                expected_seq_dense_feat,
            )
        )
        torch.testing.assert_close(batch.labels["label"], expected_label)

    @parameterized.expand(
        [param("sum", pooling="sum"), param("mean", pooling="mean")],
        name_func=parameterized_name_func,
    )
    def test_fg_dag_id_with_weight_expression(self, name, pooling):
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="tag",
                    expression="item:tag_ids",
                    weight_expression="item:tag_weights",
                    use_weight=True,
                    embedding_dim=8,
                    num_buckets=100,
                    pooling=pooling,
                )
            ),
        ]
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        data_parser = DataParser(features=features)
        data = data_parser.parse(
            input_data={
                "tag_ids": pa.array([[1, 2], None, [3]]),
                "tag_weights": pa.array([[1.0, 3.0], [9.0], [2.0]]),
            }
        )
        # ids within a row come out of a hash map, so align the first row by id
        idx = torch.cat([torch.argsort(data["tag.values"][:2]), torch.tensor([2])])
        torch.testing.assert_close(data["tag.values"][idx], torch.tensor([1, 2, 3]))
        torch.testing.assert_close(
            data["tag.lengths"], torch.tensor([2, 0, 1], dtype=torch.int32)
        )
        torch.testing.assert_close(
            data["tag.weights"][idx], torch.tensor([1.0, 3.0, 2.0])
        )

        batch = data_parser.to_batch(data)
        expected_weights = [0.25, 0.75, 1.0] if pooling == "mean" else [1.0, 3.0, 2.0]
        torch.testing.assert_close(
            batch.sparse_features["__BASE__"].weights()[idx],
            torch.tensor(expected_weights),
        )

    def test_fg_encoded_weighted_id_mean_pooling(self):
        # mean pooling in a weighted data group is carried by the per-sample
        # weights, normalized to sum to one per bag, so that pooling stays a
        # plain weighted sum in every lookup kernel.
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="tag_a",
                    embedding_dim=8,
                    num_buckets=100,
                    weighted=True,
                    use_weight=True,
                    pooling="mean",
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="tag_b",
                    embedding_dim=8,
                    num_buckets=100,
                    pooling="mean",
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="tag_c",
                    embedding_dim=8,
                    num_buckets=100,
                )
            ),
        ]
        features = create_features(feature_cfgs)
        data_parser = DataParser(features=features)
        data = data_parser.parse(
            input_data={
                # the last row has an all-zero weight bag, its weight sum is
                # guarded to one so that normalization does not divide by zero
                "tag_a": pa.array(["1:1.0\x032:3.0", "", "3:2.0", "4:0.0\x035:0.0"]),
                "tag_b": pa.array(["1\x032", "", "3", "4"]),
                "tag_c": pa.array(["1\x032", "", "3", "4"]),
            }
        )
        # raw weights are kept in the parsed inputs, normalization is in to_batch
        torch.testing.assert_close(
            data["tag_a.weights"], torch.tensor([1.0, 3.0, 2.0, 0.0, 0.0])
        )

        batch = data_parser.to_batch(data)
        weights = batch.sparse_features["__BASE__"].weights()
        # tag_a: weighted mean -> w / sum(w); tag_b: plain mean -> 1 / length;
        # tag_c: sum pooling -> untouched ones
        torch.testing.assert_close(
            weights,
            torch.tensor(
                # fmt: off
                [
                    0.25,
                    0.75,
                    1.0,
                    0.0,
                    0.0,  # tag_a  w / sum(w), 0/0 -> 0
                    0.5,
                    0.5,
                    1.0,
                    1.0,  # tag_b  1 / length
                    1.0,
                    1.0,
                    1.0,
                    1.0,  # tag_c  untouched ones
                ],
                # fmt: on
            ),
        )

    def _weighted_input_tile_features(self):
        """A weighted mean, a plain mean and a sum feature, user/user/item side."""
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="u_w",
                    expression="user:u_w",
                    embedding_dim=8,
                    num_buckets=100,
                    weighted=True,
                    use_weight=True,
                    pooling="mean",
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="u_m",
                    expression="user:u_m",
                    embedding_dim=8,
                    num_buckets=100,
                    pooling="mean",
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="i_s",
                    expression="item:i_s",
                    embedding_dim=8,
                    num_buckets=100,
                )
            ),
        ]
        return create_features(feature_cfgs)

    @staticmethod
    def _weighted_input_tile_input_data():
        # the same user in every row, so tiling row 0 is equivalent to the batch
        return {
            "u_w": pa.array(["4:1.0\x035:3.0"] * 3),
            "u_m": pa.array(["1\x032\x033"] * 3),
            "i_s": pa.array(["7", "8", "9"]),
        }

    @parameterized.expand(
        [
            param("tile", tile="2", force_no_tile=False),
            param("no_tile", tile="2", force_no_tile=True),
            param("tile_emb", tile="3", force_no_tile=False),
        ],
        name_func=parameterized_name_func,
    )
    def test_weighted_sequence_id_mean_pooling_input_tile(
        self, name, tile, force_no_tile
    ):
        os.environ["INPUT_TILE"] = tile
        os.environ["INPUT_TILE_3_ONLINE"] = "1"
        seq = feature_pb2.SequenceFeature(
            sequence_name="seq", sequence_length=4, sequence_delim=";"
        )
        for key, dim in [("tags", 0), ("id", 1)]:
            seq.features.add().id_feature.CopyFrom(
                feature_pb2.IdFeature(
                    feature_name=key,
                    expression="item:" + key,
                    num_buckets=100,
                    embedding_dim=8,
                    value_dim=dim,
                    pooling="mean",
                    weighted=True,
                    use_weight=True,
                )
            )
        features = create_features([feature_pb2.FeatureConfig(sequence_feature=seq)])
        parser = DataParser(features + self._weighted_input_tile_features())
        data = {
            "batch_size": torch.tensor(3),
            "seq__tags.values": torch.tensor([1, 2, 3]),
            "seq__tags.weights": torch.tensor([1.0, 3.0, 2.0]),
            "seq__tags.lengths": torch.tensor([3], dtype=torch.int32),
            "seq__tags.key_lengths": torch.tensor([2, 0, 1], dtype=torch.int32),
            "seq__id.values": torch.tensor([4, 5, 6]),
            "seq__id.weights": torch.tensor([2.0, 0.0, -1.0]),
            "seq__id.lengths": torch.tensor([3], dtype=torch.int32),
            "u_w.values": torch.tensor([7]),
            "u_w.weights": torch.tensor([2.0]),
            "u_w.lengths": torch.tensor([1], dtype=torch.int32),
            "u_m.values": torch.tensor([8]),
            "u_m.lengths": torch.tensor([1], dtype=torch.int32),
            "i_s.values": torch.tensor([9, 10, 11]),
            "i_s.lengths": torch.ones(3, dtype=torch.int32),
        }
        batch = parser.to_batch(data, force_no_tile=force_no_tile)
        repeat = 3 if tile == "2" and not force_no_tile else 1
        suffix = "" if repeat == 3 else "_user"
        weighted_kjt = batch.sparse_features["__BASE___weighted" + suffix]
        self.assertEqual(weighted_kjt.keys(), ["u_w", "seq__tags", "seq__id"])
        self.assertEqual(weighted_kjt.stride(), repeat)
        torch.testing.assert_close(
            weighted_kjt.weights(),
            torch.tensor(
                [1.0] * repeat + [0.25, 0.75, 1.0] * repeat + [1.0, 0.0, 1.0] * repeat
            ),
        )
        seq_mulval_length_kjt = batch.sequence_mulval_lengths["__BASE__" + suffix]
        self.assertEqual(seq_mulval_length_kjt.keys(), ["seq__tags"])
        self.assertEqual(seq_mulval_length_kjt.lengths().tolist(), [3] * repeat)
        self.assertEqual(seq_mulval_length_kjt.values().tolist(), [2, 0, 1] * repeat)

    def test_weighted_id_mean_pooling_input_tile(self):
        # INPUT_TILE=2: user weights are normalized on the untiled bag and only
        # then tiled, so each tiled copy keeps weights summing to one.
        os.environ["INPUT_TILE"] = "2"
        os.environ["INPUT_TILE_3_ONLINE"] = "1"
        data_parser = DataParser(features=self._weighted_input_tile_features())
        data = data_parser.parse(input_data=self._weighted_input_tile_input_data())
        batch = data_parser.to_batch(data)

        sparse_feature = batch.sparse_features["__BASE__"]
        self.assertEqual(sparse_feature.keys(), ["u_w", "u_m", "i_s"])
        torch.testing.assert_close(
            sparse_feature.weights(),
            torch.tensor(
                # fmt: off
                [
                    0.25,
                    0.75,
                    0.25,
                    0.75,
                    0.25,
                    0.75,  # u_w  w / sum(w), tiled
                    1 / 3,
                    1 / 3,
                    1 / 3,
                    1 / 3,
                    1 / 3,
                    1 / 3,
                    1 / 3,
                    1 / 3,
                    1 / 3,  # u_m  1 / length, tiled
                    1.0,
                    1.0,
                    1.0,  # i_s  untouched ones
                ],
                # fmt: on
            ),
        )

    def test_weighted_id_mean_pooling_input_tile_emb(self):
        # INPUT_TILE=3: user features stay at batch_size=1 in their own kjt, the
        # weights are split across the user and the item collection.
        os.environ["INPUT_TILE"] = "3"
        os.environ["INPUT_TILE_3_ONLINE"] = "1"
        data_parser = DataParser(features=self._weighted_input_tile_features())
        data = data_parser.parse(input_data=self._weighted_input_tile_input_data())
        batch = data_parser.to_batch(data)

        user_feature = batch.sparse_features["__BASE___user"]
        self.assertEqual(user_feature.keys(), ["u_w", "u_m"])
        torch.testing.assert_close(
            user_feature.weights(),
            torch.tensor([0.25, 0.75, 1 / 3, 1 / 3, 1 / 3]),
        )
        item_feature = batch.sparse_features["__BASE__"]
        self.assertEqual(item_feature.keys(), ["i_s"])
        torch.testing.assert_close(
            item_feature.weights(), torch.tensor([1.0, 1.0, 1.0])
        )

    @parameterized.expand(
        [
            param("fg_normal", fg_mode=FgMode.FG_NORMAL),
            param("fg_dag", fg_mode=FgMode.FG_DAG),
            param("fg_none", fg_mode=FgMode.FG_NONE),
        ],
        name_func=parameterized_name_func,
    )
    def test_fg_weighted_id_without_use_weight(self, name, fg_mode):
        feature_cfgs = self._create_test_fg_feature_cfgs(
            tag_b_weighted=True, tag_b_use_weight=False
        )
        features = create_features(feature_cfgs, fg_mode=fg_mode)
        data_parser = DataParser(features=features)
        self.assertEqual(len(data_parser.has_weight_keys["__BASE__"]), 0)

        if fg_mode == FgMode.FG_NONE:
            input_data = {
                "f_cat_a": pa.array(["1", "2", "3"]),
                "f_tag_b": pa.array(["4:0.1\x035:0.2", "", "6:0.3"]),
                "f_int_a": pa.array([7, 8, 9], pa.float32()),
                "f_int_b": pa.array(["27\x0337", "28\x0338", "29\x0339"]),
                "f_lookup_a": pa.array([0.1, 0.0, 0.2], pa.float32()),
                "click_seq__f_cat_a": pa.array(["10;11;12", "13", ""]),
                "click_seq__f_int_a": pa.array(["14;15;16", "17", ""]),
            }
        else:
            input_data = {
                "cat_a": pa.array([1, 2, 3]),
                "tag_b": pa.array(["4:0.1\x1d5:0.2", "", "6:0.3"]),
                "int_a": pa.array([7, 8, 9], pa.float32()),
                "int_b": pa.array(["27\x1d37", "28\x1d38", "29\x1d39"]),
                "map_a": pa.array(["1:0.1\x1d3:0.2", "", "1:0.1\x1d3:0.2"]),
                "click_seq__cat_a": pa.array(["10;11;12", "13", ""]),
                "click_seq__int_a": pa.array(["14;15;16", "17", ""]),
            }

        data = data_parser.parse(input_data=input_data)
        self.assertNotIn("f_tag_b.weights", data)
        torch.testing.assert_close(
            data["f_tag_b.lengths"], torch.tensor([2, 0, 1], dtype=torch.int32)
        )
        torch.testing.assert_close(
            torch.sort(data["f_tag_b.values"][:2]).values,
            torch.tensor([4, 5], dtype=torch.int64),
        )

        batch = data_parser.to_batch(data)
        self.assertIsNone(batch.sparse_features["__BASE__"].weights_or_none())

    def test_fg_with_const(self):
        feature_cfgs = self._create_test_fg_feature_cfgs(
            tag_b_seq=True, with_const=True
        )
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        data_parser = DataParser(features=features, labels=["label"])
        self.assertEqual(
            sorted(list(data_parser.feature_input_names)),
            [
                "cat_a",
                "click_seq__cat_a",
                "click_seq__int_a",
                "click_seq__tag_b",
                "int_a",
                "int_b",
                "map_a",
                "tag_b",
            ],
        )

        data = data_parser.parse(
            input_data={
                "cat_a": pa.array([1, 2, 3]),
                "tag_b": pa.array(["4\x1d5", "", "6"]),
                "int_a": pa.array([7, 8, 9], pa.float32()),
                "int_b": pa.array(["27\x1d37", "28\x1d38", "29\x1d39"]),
                "map_a": pa.array(["1:0.1\x1d3:0.2", "", "1:0.1\x1d3:0.2"]),
                "click_seq__cat_a": pa.array(["10;11;12", "13", ""]),
                "click_seq__int_a": pa.array(["14;15;16", "17", ""]),
                "click_seq__tag_b": pa.array(["17\x1d18;19;20\x1d21", "22", ""]),
                "label": pa.array([0, 0, 1], pa.int32()),
                "__SAMPLE_MASK__": pa.array([True, False, False]),
            }
        )
        batch = data_parser.to_batch(data)

        expected_label = torch.tensor([0, 0, 1], dtype=torch.int64)
        expected_dense_feat = KeyedTensor(
            keys=["f_int_a", "f_int_b", "f_lookup_a", "f_lookup_b"],
            length_per_key=[1, 2, 1],
            values=torch.tensor(
                [[7, 27, 37, 0.1, 0.1], [8, 28, 38, 0.0, 0.0], [9, 29, 39, 0.2, 0.1]],
                dtype=torch.float32,
            ),
        )
        expected_sparse_feat = KeyedJaggedTensor.from_lengths_sync(
            keys=["f_cat_a", "f_tag_b", "click_seq__f_cat_a", "click_seq__f_tag_b"],
            values=torch.tensor(
                [1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 0, 17, 18, 19, 20, 21, 22, 0]
            ),
            lengths=torch.tensor(
                [1, 1, 1, 2, 0, 1, 3, 1, 1, 5, 1, 1], dtype=torch.int32
            ),
        )
        self.assertTrue(
            kjt_is_equal(batch.sparse_features["__BASE__"], expected_sparse_feat)
        )
        expected_seq_mulval_lengths_user = KeyedJaggedTensor.from_lengths_sync(
            keys=["click_seq__f_tag_b"],
            values=torch.tensor([2, 1, 2, 1, 1], dtype=torch.int32),
            lengths=torch.tensor([3, 1, 1], dtype=torch.int32),
        )
        expected_seq_dense_feat = JaggedTensor(
            values=torch.tensor([[14], [15], [16], [17], [0]], dtype=torch.float32),
            lengths=torch.tensor([3, 1, 1], dtype=torch.int32),
        )

        torch.testing.assert_close(
            batch.dense_features["__BASE__"].values(), expected_dense_feat.values()
        )

        self.assertTrue(
            kjt_is_equal(
                batch.sequence_mulval_lengths["__BASE__"],
                expected_seq_mulval_lengths_user,
            )
        )
        self.assertTrue(
            jt_is_equal(
                batch.sequence_dense_features["click_seq__f_int_a"],
                expected_seq_dense_feat,
            )
        )
        torch.testing.assert_close(batch.labels["label"], expected_label)

    def test_fg_with_stub_feature(self):
        feature_cfgs = self._create_test_fg_feature_cfgs(
            tag_b_seq=True, with_stub_feat=True
        )
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        data_parser = DataParser(features=features, labels=["label"])
        self.assertEqual(
            sorted(list(data_parser.feature_input_names)),
            [
                "cat_a",
                "click_seq__cat_a",
                "click_seq__int_a",
                "click_seq__tag_b",
                "int_a",
                "int_b",
                "map_a",
                "tag_b",
            ],
        )

        data = data_parser.parse(
            input_data={
                "cat_a": pa.array([1, 2, 3]),
                "tag_b": pa.array(["4\x1d5", "", "6"]),
                "int_a": pa.array([7, 8, 9], pa.float32()),
                "int_b": pa.array(["27\x1d37", "28\x1d38", "29\x1d39"]),
                "map_a": pa.array(["1:0.1\x1d3:0.2", "", "1:0.1\x1d3:0.2"]),
                "click_seq__cat_a": pa.array(["10;11;12", "13", ""]),
                "click_seq__int_a": pa.array(["14;15;16", "17", ""]),
                "click_seq__tag_b": pa.array(["17\x1d18;19;20\x1d21", "22", ""]),
                "label": pa.array([0, 0, 1], pa.int32()),
                "__SAMPLE_MASK__": pa.array([True, False, False]),
            }
        )
        batch = data_parser.to_batch(data)

        expected_label = torch.tensor([0, 0, 1], dtype=torch.int64)
        expected_dense_feat = KeyedTensor(
            keys=["f_int_a", "f_int_b", "f_lookup_a"],
            length_per_key=[1, 2, 1],
            values=torch.tensor(
                [[7, 27, 37, 0.1], [8, 28, 38, 0.0], [9, 29, 39, 0.2]],
                dtype=torch.float32,
            ),
        )
        expected_sparse_feat = KeyedJaggedTensor.from_lengths_sync(
            keys=[
                "f_cat_a",
                "f_tag_b",
                "click_seq__f_cat_a",
                "click_seq__f_tag_b",
                "f_combo_a",
            ],
            values=torch.tensor(
                [
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                    10,
                    11,
                    12,
                    13,
                    0,
                    17,
                    18,
                    19,
                    20,
                    21,
                    22,
                    0,
                    93,
                    23,
                    25,
                    38,
                    12,
                ]
            ),
            lengths=torch.tensor(
                [1, 1, 1, 2, 0, 1, 3, 1, 1, 5, 1, 1, 3, 1, 1], dtype=torch.int32
            ),
        )
        self.assertTrue(
            kjt_is_equal(batch.sparse_features["__BASE__"], expected_sparse_feat)
        )
        expected_seq_mulval_lengths_user = KeyedJaggedTensor.from_lengths_sync(
            keys=["click_seq__f_tag_b"],
            values=torch.tensor([2, 1, 2, 1, 1], dtype=torch.int32),
            lengths=torch.tensor([3, 1, 1], dtype=torch.int32),
        )
        expected_seq_dense_feat = JaggedTensor(
            values=torch.tensor([[14], [15], [16], [17], [0]], dtype=torch.float32),
            lengths=torch.tensor([3, 1, 1], dtype=torch.int32),
        )
        torch.testing.assert_close(
            batch.dense_features["__BASE__"].values(), expected_dense_feat.values()
        )

        self.assertTrue(
            kjt_is_equal(
                batch.sequence_mulval_lengths["__BASE__"],
                expected_seq_mulval_lengths_user,
            )
        )
        self.assertTrue(
            jt_is_equal(
                batch.sequence_dense_features["click_seq__f_int_a"],
                expected_seq_dense_feat,
            )
        )
        torch.testing.assert_close(batch.labels["label"], expected_label)

    @parameterized.expand(
        [
            param("fg_dag", fg_mode=FgMode.FG_DAG),
            param("fg_bucketize", fg_mode=FgMode.FG_BUCKETIZE),
        ],
        name_func=parameterized_name_func,
    )
    def test_fg_seq_bool_mask_with_expr_mask(self, _, fg_mode):
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="click_seq",
                    sequence_length=10,
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            expr_feature=feature_pb2.ExprFeature(
                                feature_name="is_same_cate",
                                expression="cate == tgt_cate",
                                variables=["item:cate", "item:tgt_cate"],
                                sequence_fields=["cate"],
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
                                embedding_dim=16,
                                num_buckets=1000,
                            )
                        ),
                    ],
                )
            )
        ]
        features = create_features(feature_cfgs, fg_mode=fg_mode)
        data_parser = DataParser(features=features)
        self.assertEqual(data_parser.sparse_keys["__BASE__"], ["click_seq__masked_iid"])
        if fg_mode == FgMode.FG_DAG:
            expected_input_names = ["click_seq__cate", "click_seq__iid", "tgt_cate"]
            input_data = {
                "click_seq__cate": pa.array(["1;2;3;2", "1;1", "2"]),
                "click_seq__iid": pa.array(["11;12;13;14", "21;22", "31"]),
                "tgt_cate": pa.array([2, 1, 2]),
            }
        else:
            # fg does not output the mask, it is a dag intermediate result, we
            # only need the masked ids before bucketize.
            expected_input_names = ["click_seq__masked_iid"]
            input_data = {
                "click_seq__masked_iid": pa.array([["12", "14"], ["21", "22"], ["31"]])
            }
        self.assertEqual(
            sorted(list(data_parser.feature_input_names)), expected_input_names
        )

        data = data_parser.parse(input_data=input_data)
        batch = data_parser.to_batch(data)

        expected_sparse_feat = KeyedJaggedTensor.from_lengths_sync(
            keys=["click_seq__masked_iid"],
            values=torch.tensor([12, 14, 21, 22, 31]),
            lengths=torch.tensor([2, 2, 1], dtype=torch.int32),
        )
        self.assertTrue(
            kjt_is_equal(batch.sparse_features["__BASE__"], expected_sparse_feat)
        )

    def test_fg_seq_non_sequence_inputs_input_tile_3_online(self):
        os.environ["INPUT_TILE"] = "3"
        os.environ["INPUT_TILE_3_ONLINE"] = "1"
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="tgt_cate_feat",
                    expression="item:tgt_cate",
                    embedding_dim=8,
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
                                embedding_dim=16,
                                num_buckets=1000,
                            )
                        ),
                    ],
                )
            ),
        ]
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        data_parser = DataParser(features=features)
        self.assertEqual(
            data_parser.user_inputs & data_parser.feature_input_names,
            {
                "sample_time",
                "click_seq__event_time",
                "click_seq__cate",
                "click_seq__iid",
            },
        )
        self.assertNotIn("tgt_cate", data_parser.user_inputs)
        self.assertEqual(data_parser.user_feats, {"click_seq__ts_diff"})

        input_data = {
            "sample_time": pa.array([1000, 1000, 1000], type=pa.int64()),
            "click_seq__event_time": pa.array(["900;950;990"] * 3),
            "click_seq__cate": pa.array(["1;2;3;2"] * 3),
            "click_seq__iid": pa.array(["11;12;13;14"] * 3),
            "tgt_cate": pa.array([2, 1, 3], type=pa.int64()),
        }
        data = data_parser.parse(input_data=input_data)
        batch = data_parser.to_batch(data)

        # User-side sequence feature is kept at bs=1 under INPUT_TILE_3_ONLINE=1.
        self.assertTrue(
            jt_is_equal(
                batch.sequence_dense_features["click_seq__ts_diff"],
                JaggedTensor(
                    values=torch.tensor([[100.0], [50.0], [10.0]]),
                    lengths=torch.tensor([3], dtype=torch.int32),
                ),
            )
        )
        # Candidate-dependent sequence feature and shared candidate item feature
        # preserve per-candidate bs=3 values instead of truncating to candidate 0.
        expected_sparse_feat = KeyedJaggedTensor.from_lengths_sync(
            keys=["tgt_cate_feat", "click_seq__masked_iid"],
            values=torch.tensor([2, 1, 3, 12, 14, 11, 13]),
            lengths=torch.tensor([1, 1, 1, 2, 1, 1], dtype=torch.int32),
        )
        self.assertTrue(
            kjt_is_equal(batch.sparse_features["__BASE__"], expected_sparse_feat)
        )

    def test_fg_match_feature_wildcard_all_input_tile(self):
        os.environ["INPUT_TILE"] = "3"
        os.environ["INPUT_TILE_3_ONLINE"] = "1"
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                match_feature=feature_pb2.MatchFeature(
                    feature_name="top_match",
                    nested_map="user:top_kv",
                    pkey="ALL",
                    skey="item:top_item",
                    default_value="0",
                    num_buckets=10,
                    embedding_dim=8,
                )
            ),
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="click_seq",
                    sequence_length=10,
                    sequence_delim=";",
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            match_feature=feature_pb2.MatchFeature(
                                feature_name="seq_match",
                                nested_map="user:u_kv",
                                pkey="ALL",
                                skey="item:m_item",
                                default_value="0",
                                num_buckets=10,
                                embedding_dim=8,
                            )
                        )
                    ],
                )
            ),
        ]
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        data_parser = DataParser(features=features)
        self.assertNotIn("ALL", data_parser.feature_input_names)
        self.assertEqual(
            data_parser.feature_input_names,
            {"top_kv", "top_item", "u_kv", "click_seq__m_item"},
        )
        self.assertEqual(
            data_parser.user_inputs & data_parser.feature_input_names,
            {"top_kv", "u_kv", "click_seq__m_item"},
        )
        self.assertEqual(data_parser.user_feats, {"click_seq__seq_match"})

        input_data = {
            "top_kv": pa.array(["c1^a:1,b:2"] * 2),
            "top_item": pa.array(["a", "b"]),
            "u_kv": pa.array(["c1^i1:3"] * 2),
            "click_seq__m_item": pa.array(["i1;i2"] * 2),
        }
        data = data_parser.parse(input_data=input_data)
        batch = data_parser.to_batch(data)
        batch_dict = batch.to_dict()

        torch.testing.assert_close(batch_dict["top_match.values"], torch.tensor([1, 2]))
        torch.testing.assert_close(
            batch_dict["top_match.lengths"], torch.tensor([1, 1], dtype=torch.int32)
        )
        torch.testing.assert_close(
            batch_dict["click_seq__seq_match.values"], torch.tensor([3, 0])
        )
        torch.testing.assert_close(
            batch_dict["click_seq__seq_match.lengths"],
            torch.tensor([2], dtype=torch.int32),
        )

    def test_fg_bucketize_only(self):
        feature_cfgs = self._create_test_fg_feature_cfgs(tag_b_seq=True)
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_BUCKETIZE)
        data_parser = DataParser(features=features, labels=["label"])
        self.assertEqual(
            sorted(list(data_parser.feature_input_names)),
            [
                "click_seq__f_cat_a",
                "click_seq__f_int_a",
                "click_seq__f_tag_b",
                "f_cat_a",
                "f_int_a",
                "f_int_b",
                "f_lookup_a",
                "f_tag_b",
            ],
        )

        data = data_parser.parse(
            input_data={
                "f_cat_a": pa.array([["1"], ["2"], ["3"]]),
                "f_tag_b": pa.array([["4", "5"], [], ["6"]]),
                "f_int_a": pa.array([7, 8, 9], pa.float32()),
                "f_int_b": pa.array(
                    [[27, 37], [28, 38], [29, 39]], type=pa.list_(pa.float32())
                ),
                "f_lookup_a": pa.array([0.1, 0.0, 0.2], type=pa.float32()),
                "click_seq__f_cat_a": pa.array([["10", "11", "12"], ["13"], ["0"]]),
                "click_seq__f_int_a": pa.array(
                    [[14, 15, 16], [17], [0]], type=pa.list_(pa.float32())
                ),
                "click_seq__f_tag_b": pa.array(
                    [[["17", "18"], ["19"], ["20", "21"]], [["22"]], [["0"]]]
                ),
                "label": pa.array([0, 0, 1], pa.int32()),
            }
        )

        expected_cat_a_values = torch.tensor([1, 2, 3], dtype=torch.int64)
        expected_cat_a_lengths = torch.tensor([1, 1, 1], dtype=torch.int32)
        expected_tag_b_values = torch.tensor([4, 5, 6], dtype=torch.int64)
        expected_tag_b_lengths = torch.tensor([2, 0, 1], dtype=torch.int32)
        expected_int_a_values = torch.tensor([[7], [8], [9]], dtype=torch.float32)
        expected_int_b_values = torch.tensor(
            [[27, 37], [28, 38], [29, 39]], dtype=torch.float32
        )
        expected_lookup_a_values = torch.tensor(
            [[0.1], [0.0], [0.2]], dtype=torch.float32
        )
        expected_seq_cat_a_values = torch.tensor([10, 11, 12, 13, 0], dtype=torch.int64)
        expected_seq_cat_a_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_seq_int_a_values = torch.tensor(
            [[14], [15], [16], [17], [0]], dtype=torch.float32
        )
        expected_seq_int_a_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_seq_tag_b_values = torch.tensor(
            [17, 18, 19, 20, 21, 22, 0], dtype=torch.int64
        )
        expected_seq_tag_b_key_lengths = torch.tensor(
            [2, 1, 2, 1, 1], dtype=torch.int32
        )
        expected_seq_tag_b_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_label = torch.tensor([0, 0, 1], dtype=torch.int64)
        torch.testing.assert_close(data["f_cat_a.values"], expected_cat_a_values)
        torch.testing.assert_close(data["f_cat_a.lengths"], expected_cat_a_lengths)
        torch.testing.assert_close(data["f_tag_b.values"], expected_tag_b_values)
        torch.testing.assert_close(data["f_tag_b.lengths"], expected_tag_b_lengths)
        torch.testing.assert_close(data["f_int_a.values"], expected_int_a_values)
        torch.testing.assert_close(data["f_int_b.values"], expected_int_b_values)
        torch.testing.assert_close(data["f_lookup_a.values"], expected_lookup_a_values)
        torch.testing.assert_close(
            data["click_seq__f_cat_a.values"], expected_seq_cat_a_values
        )
        torch.testing.assert_close(
            data["click_seq__f_cat_a.lengths"], expected_seq_cat_a_seq_lengths
        )
        torch.testing.assert_close(
            data["click_seq__f_int_a.values"], expected_seq_int_a_values
        )
        torch.testing.assert_close(
            data["click_seq__f_int_a.lengths"], expected_seq_int_a_seq_lengths
        )
        torch.testing.assert_close(
            data["click_seq__f_tag_b.values"], expected_seq_tag_b_values
        )
        torch.testing.assert_close(
            data["click_seq__f_tag_b.key_lengths"], expected_seq_tag_b_key_lengths
        )
        torch.testing.assert_close(
            data["click_seq__f_tag_b.lengths"], expected_seq_tag_b_seq_lengths
        )
        torch.testing.assert_close(data["label"], expected_label)

    def test_fg_bucketize_only_with_stub_feat(self):
        feature_cfgs = self._create_test_fg_feature_cfgs(with_stub_feat=True)
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_BUCKETIZE)
        data_parser = DataParser(features=features, labels=["label"])
        self.assertEqual(
            sorted(list(data_parser.feature_input_names)),
            [
                "click_seq__f_cat_a",
                "click_seq__f_int_a",
                "f_cat_a",
                "f_combo_a",
                "f_int_a",
                "f_int_b",
                "f_lookup_a",
                "f_tag_b",
            ],
        )

    @parameterized.expand(
        [
            [
                {
                    "f_cat_a": pa.array([1, 2, 3]),
                    "f_tag_b": pa.array(["4\x035", "", "6"]),
                    "f_int_a": pa.array([7, 8, 9], pa.float32()),
                    "f_int_b": pa.array(["27\x0337", "28\x0338", "29\x0339"]),
                    "f_lookup_a": pa.array([0.1, 0.0, 0.2]),
                    "click_seq__f_cat_a": pa.array(["10;11;12", "13", "0"]),
                    "click_seq__f_int_a": pa.array(["14;15;16", "17", "0"]),
                    "click_seq__f_tag_b": pa.array(["17\x0318;19;20\x0321", "22", "0"]),
                    "label": pa.array([0, 0, 1], pa.int32()),
                },
                FgMode.FG_NONE,
            ],
            [
                {
                    "cat_a": pa.array([1, 2, 3]),
                    "tag_b": pa.array(["4\x1d5", "", "6"]),
                    "int_a": pa.array([7, 8, 9], pa.float32()),
                    "int_b": pa.array(["27\x1d37", "28\x1d38", "29\x1d39"]),
                    "map_a": pa.array(["1:0.1\x1d3:0.2", "", "1:0.1\x1d3:0.2"]),
                    "click_seq__cat_a": pa.array(["10;11;12", "13", ""]),
                    "click_seq__int_a": pa.array(["14;15;16", "17", ""]),
                    "click_seq__tag_b": pa.array(["17\x1d18;19;20\x1d21", "22", ""]),
                    "label": pa.array([0, 0, 1], pa.int32()),
                },
                FgMode.FG_DAG,
            ],
        ]
    )
    def test_input_tile(self, input_data, fg_mode):
        os.environ["INPUT_TILE"] = "2"
        feature_cfgs = self._create_test_fg_feature_cfgs(tag_b_seq=True)
        features = create_features(feature_cfgs, fg_mode=fg_mode)

        data_parser = DataParser(features=features, labels=["label"])

        data = data_parser.parse(input_data=input_data)

        expected_cat_a_values = torch.tensor([1, 2, 3], dtype=torch.int64)
        expected_cat_a_lengths = torch.tensor([1, 1, 1], dtype=torch.int32)
        expected_tag_b_values = torch.tensor([4, 5, 6], dtype=torch.int64)
        expected_tag_b_lengths = torch.tensor([2, 0, 1], dtype=torch.int32)
        expected_int_a_values = torch.tensor([[7], [8], [9]], dtype=torch.float32)
        expected_int_b_values = torch.tensor(
            [[27, 37], [28, 38], [29, 39]], dtype=torch.float32
        )
        expected_lookup_a_values = torch.tensor(
            [[0.1], [0.0], [0.2]], dtype=torch.float32
        )
        expected_seq_cat_a_values = torch.tensor([10, 11, 12, 13, 0], dtype=torch.int64)
        expected_seq_cat_a_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_seq_int_a_values = torch.tensor(
            [[14], [15], [16], [17], [0]], dtype=torch.float32
        )
        expected_seq_int_a_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_seq_tag_b_values = torch.tensor(
            [17, 18, 19, 20, 21, 22, 0], dtype=torch.int64
        )
        expected_seq_tag_b_key_lengths = torch.tensor(
            [2, 1, 2, 1, 1], dtype=torch.int32
        )
        expected_seq_tag_b_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_label = torch.tensor([0, 0, 1], dtype=torch.int64)
        torch.testing.assert_close(data["f_cat_a.values"], expected_cat_a_values)
        torch.testing.assert_close(data["f_cat_a.lengths"], expected_cat_a_lengths)
        torch.testing.assert_close(data["f_tag_b.values"], expected_tag_b_values)
        torch.testing.assert_close(data["f_tag_b.lengths"], expected_tag_b_lengths)
        torch.testing.assert_close(data["f_int_a.values"], expected_int_a_values)
        torch.testing.assert_close(data["f_int_b.values"], expected_int_b_values)
        torch.testing.assert_close(data["f_lookup_a.values"], expected_lookup_a_values)
        torch.testing.assert_close(
            data["click_seq__f_cat_a.values"], expected_seq_cat_a_values
        )
        torch.testing.assert_close(
            data["click_seq__f_cat_a.lengths"], expected_seq_cat_a_seq_lengths
        )
        torch.testing.assert_close(
            data["click_seq__f_int_a.values"], expected_seq_int_a_values
        )
        torch.testing.assert_close(
            data["click_seq__f_int_a.lengths"], expected_seq_int_a_seq_lengths
        )
        torch.testing.assert_close(
            data["click_seq__f_tag_b.values"], expected_seq_tag_b_values
        )
        torch.testing.assert_close(
            data["click_seq__f_tag_b.key_lengths"], expected_seq_tag_b_key_lengths
        )
        torch.testing.assert_close(
            data["click_seq__f_tag_b.lengths"], expected_seq_tag_b_seq_lengths
        )
        torch.testing.assert_close(data["label"], expected_label)

        expected_dense_feat_user = KeyedTensor(
            keys=["f_int_a"],
            length_per_key=[1],
            values=torch.tensor(
                [[7], [8], [9]],
                dtype=torch.float32,
            ),
        )
        expected_dense_feat = KeyedTensor(
            keys=["f_int_b", "f_lookup_a"],
            length_per_key=[2, 1],
            values=torch.tensor(
                [[27, 37, 0.1], [28, 38, 0.0], [29, 39, 0.2]],
                dtype=torch.float32,
            ),
        )
        expected_sparse_feat = KeyedJaggedTensor.from_lengths_sync(
            keys=["f_cat_a", "f_tag_b", "click_seq__f_cat_a", "click_seq__f_tag_b"],
            values=torch.tensor(
                [
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                    10,
                    11,
                    12,
                    13,
                    0,
                    17,
                    18,
                    19,
                    20,
                    21,
                    22,
                    0,
                ]
            ),
            lengths=torch.tensor(
                [1, 1, 1, 2, 0, 1, 3, 1, 1, 5, 1, 1], dtype=torch.int32
            ),
        )
        expected_seq_mulval_lengths = KeyedJaggedTensor.from_lengths_sync(
            keys=["click_seq__f_tag_b"],
            values=torch.tensor([2, 1, 2, 1, 1], dtype=torch.int32),
            lengths=torch.tensor([3, 1, 1], dtype=torch.int32),
        )
        expected_seq_dense_feat = JaggedTensor(
            values=torch.tensor([[14], [15], [16], [17], [0]], dtype=torch.float32),
            lengths=torch.tensor([3, 1, 1], dtype=torch.int32),
        )
        batch = data_parser.to_batch(data)
        torch.testing.assert_close(
            batch.dense_features["__BASE__"].values(), expected_dense_feat.values()
        )
        torch.testing.assert_close(
            batch.dense_features["__BASE___user"].values(),
            expected_dense_feat_user.values(),
        )
        self.assertTrue(
            kjt_is_equal(batch.sparse_features["__BASE__"], expected_sparse_feat)
        )
        self.assertTrue(
            kjt_is_equal(
                batch.sequence_mulval_lengths["__BASE__"], expected_seq_mulval_lengths
            )
        )
        self.assertTrue(
            jt_is_equal(
                batch.sequence_dense_features["click_seq__f_int_a"],
                expected_seq_dense_feat,
            )
        )
        torch.testing.assert_close(batch.labels["label"], expected_label)

    @parameterized.expand(
        [
            [
                {
                    "f_cat_a": pa.array([1, 2, 3]),
                    "f_tag_b": pa.array(["4\x035", "", "6"]),
                    "f_int_a": pa.array([7, 8, 9], pa.float32()),
                    "f_int_b": pa.array(["27\x0337", "28\x0338", "29\x0339"]),
                    "f_lookup_a": pa.array([0.1, 0.0, 0.2]),
                    "click_seq__f_cat_a": pa.array(["10;11;12", "13", "0"]),
                    "click_seq__f_int_a": pa.array(["14;15;16", "17", "0"]),
                    "click_seq__f_tag_b": pa.array(["17\x0318;19;20\x0321", "22", "0"]),
                    "label": pa.array([0, 0, 1], pa.int32()),
                },
                FgMode.FG_NONE,
            ],
            [
                {
                    "cat_a": pa.array([1, 2, 3]),
                    "tag_b": pa.array(["4\x1d5", "", "6"]),
                    "int_a": pa.array([7, 8, 9], pa.float32()),
                    "int_b": pa.array(["27\x1d37", "28\x1d38", "29\x1d39"]),
                    "map_a": pa.array(["1:0.1\x1d3:0.2", "", "1:0.1\x1d3:0.2"]),
                    "click_seq__cat_a": pa.array(["10;11;12", "13", ""]),
                    "click_seq__int_a": pa.array(["14;15;16", "17", ""]),
                    "click_seq__tag_b": pa.array(["17\x1d18;19;20\x1d21", "22", ""]),
                    "label": pa.array([0, 0, 1], pa.int32()),
                },
                FgMode.FG_DAG,
            ],
        ]
    )
    def test_input_tile_emb(self, input_data, fg_mode):
        os.environ["INPUT_TILE"] = "3"
        feature_cfgs = self._create_test_fg_feature_cfgs(tag_b_seq=True)
        features = create_features(feature_cfgs, fg_mode=fg_mode)

        data_parser = DataParser(features=features, labels=["label"])

        data = data_parser.parse(input_data=input_data)

        expected_cat_a_values = torch.tensor([1, 2, 3], dtype=torch.int64)
        expected_cat_a_lengths = torch.tensor([1, 1, 1], dtype=torch.int32)
        expected_tag_b_values = torch.tensor([4, 5, 6], dtype=torch.int64)
        expected_tag_b_lengths = torch.tensor([2, 0, 1], dtype=torch.int32)
        expected_int_a_values = torch.tensor([[7], [8], [9]], dtype=torch.float32)
        expected_int_b_values = torch.tensor(
            [[27, 37], [28, 38], [29, 39]], dtype=torch.float32
        )
        expected_lookup_a_values = torch.tensor(
            [[0.1], [0.0], [0.2]], dtype=torch.float32
        )
        expected_seq_cat_a_values = torch.tensor([10, 11, 12, 13, 0], dtype=torch.int64)
        expected_seq_cat_a_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_seq_int_a_values = torch.tensor(
            [[14], [15], [16], [17], [0]], dtype=torch.float32
        )
        expected_seq_int_a_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_seq_tag_b_values = torch.tensor(
            [17, 18, 19, 20, 21, 22, 0], dtype=torch.int64
        )
        expected_seq_tag_b_key_lengths = torch.tensor(
            [2, 1, 2, 1, 1], dtype=torch.int32
        )
        expected_seq_tag_b_seq_lengths = torch.tensor([3, 1, 1], dtype=torch.int32)
        expected_label = torch.tensor([0, 0, 1], dtype=torch.int64)
        torch.testing.assert_close(data["f_cat_a.values"], expected_cat_a_values)
        torch.testing.assert_close(data["f_cat_a.lengths"], expected_cat_a_lengths)
        torch.testing.assert_close(data["f_tag_b.values"], expected_tag_b_values)
        torch.testing.assert_close(data["f_tag_b.lengths"], expected_tag_b_lengths)
        torch.testing.assert_close(data["f_int_a.values"], expected_int_a_values)
        torch.testing.assert_close(data["f_int_b.values"], expected_int_b_values)
        torch.testing.assert_close(data["f_lookup_a.values"], expected_lookup_a_values)
        torch.testing.assert_close(
            data["click_seq__f_cat_a.values"], expected_seq_cat_a_values
        )
        torch.testing.assert_close(
            data["click_seq__f_cat_a.lengths"], expected_seq_cat_a_seq_lengths
        )
        torch.testing.assert_close(
            data["click_seq__f_int_a.values"], expected_seq_int_a_values
        )
        torch.testing.assert_close(
            data["click_seq__f_int_a.lengths"], expected_seq_int_a_seq_lengths
        )
        torch.testing.assert_close(
            data["click_seq__f_tag_b.values"], expected_seq_tag_b_values
        )
        torch.testing.assert_close(
            data["click_seq__f_tag_b.key_lengths"], expected_seq_tag_b_key_lengths
        )
        torch.testing.assert_close(
            data["click_seq__f_tag_b.lengths"], expected_seq_tag_b_seq_lengths
        )
        torch.testing.assert_close(data["label"], expected_label)

        expected_dense_feat_user = KeyedTensor(
            keys=["f_int_a"],
            length_per_key=[1],
            values=torch.tensor(
                [[7], [8], [9]],
                dtype=torch.float32,
            ),
        )
        expected_dense_feat = KeyedTensor(
            keys=["f_int_b", "f_lookup_a"],
            length_per_key=[2, 1],
            values=torch.tensor(
                [[27, 37, 0.1], [28, 38, 0.0], [29, 39, 0.2]],
                dtype=torch.float32,
            ),
        )
        expected_sparse_feat = KeyedJaggedTensor.from_lengths_sync(
            keys=["f_cat_a"],
            values=torch.tensor([1, 2, 3]),
            lengths=torch.tensor([1, 1, 1], dtype=torch.int32),
        )
        expected_seq_mulval_lengths_user = KeyedJaggedTensor.from_lengths_sync(
            keys=["click_seq__f_tag_b"],
            values=torch.tensor([2, 1, 2, 1, 1], dtype=torch.int32),
            lengths=torch.tensor([3, 1, 1], dtype=torch.int32),
        )
        expected_sparse_feat_user = KeyedJaggedTensor.from_lengths_sync(
            keys=["f_tag_b", "click_seq__f_cat_a", "click_seq__f_tag_b"],
            values=torch.tensor(
                [4, 5, 6, 10, 11, 12, 13, 0, 17, 18, 19, 20, 21, 22, 0]
            ),
            lengths=torch.tensor([2, 0, 1, 3, 1, 1, 5, 1, 1], dtype=torch.int32),
        )

        expected_seq_dense_feat = JaggedTensor(
            values=torch.tensor([[14], [15], [16], [17], [0]], dtype=torch.float32),
            lengths=torch.tensor([3, 1, 1], dtype=torch.int32),
        )
        batch = data_parser.to_batch(data)

        torch.testing.assert_close(
            batch.dense_features["__BASE__"].values(), expected_dense_feat.values()
        )
        torch.testing.assert_close(
            batch.dense_features["__BASE___user"].values(),
            expected_dense_feat_user.values(),
        )

        self.assertTrue(
            kjt_is_equal(batch.sparse_features["__BASE__"], expected_sparse_feat)
        )
        self.assertTrue(
            kjt_is_equal(
                batch.sequence_mulval_lengths["__BASE___user"],
                expected_seq_mulval_lengths_user,
            )
        )
        self.assertTrue(
            kjt_is_equal(
                batch.sparse_features["__BASE___user"], expected_sparse_feat_user
            )
        )
        self.assertTrue(
            jt_is_equal(
                batch.sequence_dense_features["click_seq__f_int_a"],
                expected_seq_dense_feat,
            )
        )
        torch.testing.assert_close(batch.labels["label"], expected_label)

    @parameterized.expand(
        [
            (fg_mode, tile, online, hard_search_input_tile)
            for fg_mode in (
                FgMode.FG_DAG,
                FgMode.FG_NORMAL,
                FgMode.FG_NONE,
                FgMode.FG_BUCKETIZE,
            )
            for tile in ("2", "3")
            for online in (False, True)
            for hard_search_input_tile in (False, True)
        ],
        name_func=parameterized_name_func,
    )
    def test_parse_hard_search_input_tile(
        self, fg_mode, tile, online, hard_search_input_tile
    ):
        os.environ["HARD_SEARCH_INPUT_TILE"] = "1" if hard_search_input_tile else "0"
        os.environ["INPUT_TILE"] = tile
        os.environ["INPUT_TILE_3_ONLINE"] = "1" if online else "0"
        feature_cfgs = self._create_test_fg_feature_cfgs(tag_b_seq=True)
        user_seq = feature_pb2.FeatureConfig()
        user_seq.CopyFrom(feature_cfgs[-1])
        user_seq.sequence_feature.sequence_name = "user_seq"
        feature_cfgs[-1].sequence_feature.hard_search_key = "item:cat_a"
        feature_cfgs[-1].sequence_feature.sequence_length = 3
        feature_cfgs.append(user_seq)
        data_parser = DataParser(create_features(feature_cfgs, fg_mode=fg_mode))
        input_data = {
            "f_tag_b": pa.array([["4", "5"], [], ["6"]]),
            "f_cat_a": pa.array([["1"], ["2"], ["3"]]),
            "f_int_a": pa.array([7, 8, 9], pa.float32()),
            "f_int_b": pa.array([[27, 37], [28, 38], [29, 39]], pa.list_(pa.float32())),
            "f_lookup_a": pa.array([0.1, 0.0, 0.2], pa.float32()),
            "click_seq__f_cat_a": pa.array([["10", "11", "12"], ["13"], ["0"]]),
            "click_seq__f_int_a": pa.array(
                [[14, 15, 16], [17], [0]], pa.list_(pa.float32())
            ),
            "click_seq__f_tag_b": pa.array(
                [[["17", "18"], ["19"], ["20", "21"]], [["22"]], [["0"]]]
            ),
            "user_seq__f_cat_a": pa.array([["30", "31"], ["32"], ["33", "34", "35"]]),
            "user_seq__f_int_a": pa.array(
                [[40, 41], [42], [43, 44, 45]], pa.list_(pa.float32())
            ),
            "user_seq__f_tag_b": pa.array(
                [[["50", "51"], ["52"]], [["53"]], [["54"], ["55", "56"], ["57"]]]
            ),
        }
        if online:
            input_data["f_tag_b"] = input_data["f_tag_b"].take([0])
        if fg_mode in (FgMode.FG_DAG, FgMode.FG_NORMAL):
            input_data = {
                name.replace("__f_", "__").removeprefix("f_"): value
                for name, value in input_data.items()
                if name != "f_lookup_a"
            }
            input_data["map_a"] = pa.array(["1:0.1\x1d3:0.2", "", "1:0.1\x1d3:0.2"])
            self.assertEqual(
                data_parser.user_inputs & data_parser.feature_input_names,
                {
                    "tag_b",
                    "int_a",
                    "map_a",
                    "user_seq__cat_a",
                    "user_seq__int_a",
                    "user_seq__tag_b",
                },
            )
        self.assertEqual(
            data_parser.user_feats,
            {
                "f_tag_b",
                "f_int_a",
                "user_seq__f_cat_a",
                "user_seq__f_int_a",
                "user_seq__f_tag_b",
            },
        )

        data = data_parser.parse(input_data)
        batch = data_parser.to_batch(data)

        expected = {
            "f_cat_a.values": torch.tensor([1, 2, 3]),
            "f_cat_a.lengths": torch.tensor([1, 1, 1], dtype=torch.int32),
            "f_tag_b.values": torch.tensor([4, 5] if online else [4, 5, 6]),
            "f_tag_b.lengths": torch.tensor(
                [2] if online else [2, 0, 1], dtype=torch.int32
            ),
            "f_int_a.values": torch.tensor(
                [[7]] if online else [[7], [8], [9]], dtype=torch.float32
            ),
            "f_int_b.values": torch.tensor(
                [[27, 37], [28, 38], [29, 39]], dtype=torch.float32
            ),
            "f_lookup_a.values": torch.tensor(
                [[0.1], [0.0], [0.2]], dtype=torch.float32
            ),
            "click_seq__f_cat_a.values": torch.tensor([10, 11, 12, 13, 0]),
            "click_seq__f_cat_a.lengths": torch.tensor([3, 1, 1], dtype=torch.int32),
            "click_seq__f_int_a.values": torch.tensor(
                [[14], [15], [16], [17], [0]], dtype=torch.float32
            ),
            "click_seq__f_int_a.lengths": torch.tensor([3, 1, 1], dtype=torch.int32),
            "click_seq__f_tag_b.values": torch.tensor([17, 18, 19, 20, 21, 22, 0]),
            "click_seq__f_tag_b.lengths": torch.tensor([3, 1, 1], dtype=torch.int32),
            "click_seq__f_tag_b.key_lengths": torch.tensor(
                [2, 1, 2, 1, 1], dtype=torch.int32
            ),
            "user_seq__f_cat_a.values": torch.tensor(
                [30, 31] if online else [30, 31, 32, 33, 34, 35]
            ),
            "user_seq__f_cat_a.lengths": torch.tensor(
                [2] if online else [2, 1, 3], dtype=torch.int32
            ),
            "user_seq__f_int_a.values": torch.tensor(
                [[40], [41]] if online else [[40], [41], [42], [43], [44], [45]],
                dtype=torch.float32,
            ),
            "user_seq__f_int_a.lengths": torch.tensor(
                [2] if online else [2, 1, 3], dtype=torch.int32
            ),
            "user_seq__f_tag_b.values": torch.tensor(
                [50, 51, 52] if online else [50, 51, 52, 53, 54, 55, 56, 57]
            ),
            "user_seq__f_tag_b.lengths": torch.tensor(
                [2] if online else [2, 1, 3], dtype=torch.int32
            ),
            "user_seq__f_tag_b.key_lengths": torch.tensor(
                [2, 1] if online else [2, 1, 1, 1, 2, 1], dtype=torch.int32
            ),
            "batch_size": torch.tensor(3 if online else 1),
        }
        if hard_search_input_tile:
            expected["click_seq__inverse_indices"] = torch.arange(3)
        self.assertEqual(set(data), set(expected))
        for name, value in expected.items():
            with self.subTest(tensor=name):
                torch.testing.assert_close(data[name], value)
        self.assertEqual(batch.tile_size, 3 if online else 1)
        self.assertEqual(set(batch.dense_features), {"__BASE__", "__BASE___user"})
        self.assertEqual(
            batch.dense_features["__BASE__"].keys(), ["f_int_b", "f_lookup_a"]
        )
        torch.testing.assert_close(
            batch.dense_features["__BASE__"].values(),
            torch.tensor([[27, 37, 0.1], [28, 38, 0.0], [29, 39, 0.2]]),
        )
        self.assertEqual(batch.dense_features["__BASE___user"].keys(), ["f_int_a"])
        torch.testing.assert_close(
            batch.dense_features["__BASE___user"].values(), expected["f_int_a.values"]
        )
        sparse_groups = {
            "__BASE__": ["f_cat_a", "click_seq__f_cat_a", "click_seq__f_tag_b"],
            "__BASE___user": ["f_tag_b", "user_seq__f_cat_a", "user_seq__f_tag_b"],
        }
        if tile == "2":
            sparse_groups = {"__BASE__": data_parser.sparse_keys["__BASE__"]}
        self.assertEqual(set(batch.sparse_features), set(sparse_groups))
        for group, keys in sparse_groups.items():
            self.assertEqual(batch.sparse_features[group].keys(), keys)
            self.assertEqual(
                batch.sparse_features[group].stride(),
                1 if online and group.endswith("_user") else 3,
            )
            for key in keys:
                repeat = (
                    3 if tile == "2" and online and key in data_parser.user_feats else 1
                )
                lengths = expected[f"{key}.lengths"]
                if key.endswith("__f_tag_b"):
                    lengths = torch.tensor(
                        [5, 1, 1]
                        if key.startswith("click_seq")
                        else ([3] if online else [3, 1, 4]),
                        dtype=torch.int32,
                    )
                with self.subTest(group=group, feature=key):
                    torch.testing.assert_close(
                        batch.sparse_features[group][key].values(),
                        expected[f"{key}.values"].repeat(repeat),
                    )
                    torch.testing.assert_close(
                        batch.sparse_features[group][key].lengths(),
                        lengths.repeat(repeat),
                    )
        self.assertEqual(set(batch.sequence_mulval_lengths), set(sparse_groups))
        for group, keys in sparse_groups.items():
            mulval_keys = [key for key in keys if key.endswith("__f_tag_b")]
            self.assertEqual(batch.sequence_mulval_lengths[group].keys(), mulval_keys)
            for key in mulval_keys:
                repeat = (
                    3 if tile == "2" and online and key.startswith("user_seq") else 1
                )
                torch.testing.assert_close(
                    batch.sequence_mulval_lengths[group][key].values(),
                    expected[f"{key}.key_lengths"].repeat(repeat),
                )
                torch.testing.assert_close(
                    batch.sequence_mulval_lengths[group][key].lengths(),
                    expected[f"{key}.lengths"].repeat(repeat),
                )
        self.assertEqual(
            set(batch.sequence_dense_features),
            {"click_seq__f_int_a", "user_seq__f_int_a"},
        )
        for key, sequence in batch.sequence_dense_features.items():
            torch.testing.assert_close(sequence.values(), expected[f"{key}.values"])
            torch.testing.assert_close(sequence.lengths(), expected[f"{key}.lengths"])

    @parameterized.expand(
        [
            (fg_mode, tile)
            for fg_mode in (FgMode.FG_DAG, FgMode.FG_NONE, FgMode.FG_BUCKETIZE)
            for tile in ("2", "3")
        ],
        name_func=parameterized_name_func,
    )
    def test_parse_hard_search_derived_dependencies(self, fg_mode, tile):
        os.environ["INPUT_TILE"] = tile
        os.environ["INPUT_TILE_3_ONLINE"] = "1"
        feature_cfgs = self._create_test_fg_feature_cfgs()
        group = feature_cfgs[-1].sequence_feature
        group.hard_search_key = "item:cat_a"
        group.sequence_length = 3
        group.features[0].id_feature.expression = "user:raw_id"
        feature_cfgs.extend(
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name=name,
                    expression=expression,
                    num_buckets=1000,
                    embedding_dim=4,
                    separator=";" if name == "direct" else "\x1d",
                )
            )
            for name, expression in (
                ("last", "feature:middle"),
                ("middle", "feature:direct"),
                ("direct", "user:click_seq__raw_id"),
                ("user_token", "user:shared_token"),
            )
        )
        feature_cfgs.extend(
            feature_pb2.FeatureConfig(
                lookup_feature=feature_pb2.LookupFeature(
                    feature_name=name,
                    map="user:shared_map",
                    key=key,
                    num_buckets=1000,
                    embedding_dim=4,
                )
            )
            for name, key in (
                ("lookup", "feature:middle"),
                ("user_lookup", "user:shared_key"),
            )
        )
        data_parser = DataParser(create_features(feature_cfgs, fg_mode=fg_mode))
        if fg_mode == FgMode.FG_DAG:
            input_data = {
                "shared_token": pa.array(["60"]),
                "cat_a": pa.array([1, 2, 3]),
                "tag_b": pa.array(["4\x1d5", "6", "7"]),
                "int_a": pa.array([7, 8, 9], pa.float32()),
                "int_b": pa.array(["27\x1d37", "28\x1d38", "29\x1d39"]),
                "map_a": pa.array(["1:0.1\x1d3:0.2"] * 3),
                "click_seq__raw_id": pa.array(["10;11;12", "13", "0"]),
                "click_seq__int_a": pa.array(["14;15;16", "17", "0"]),
                "shared_map": pa.array(
                    [
                        "10:110\x1d11:111\x1d12:112\x1d13:113\x1d0:100\x1d1:70",
                        "13:213\x1d2:80",
                        "0:200\x1d3:90",
                    ]
                ),
                "shared_key": pa.array([1, 2, 3]),
            }
            self.assertNotIn("click_seq__raw_id", data_parser.user_inputs)
            self.assertTrue(
                {"shared_map", "shared_key", "shared_token"} <= data_parser.user_inputs
            )
        else:
            input_data = {
                "user_token": pa.array([["60"]]),
                "f_cat_a": pa.array([["1"], ["2"], ["3"]]),
                "f_tag_b": pa.array([["4", "5"], ["6"], ["7"]]),
                "f_int_a": pa.array([7, 8, 9], pa.float32()),
                "f_int_b": pa.array(
                    [[27, 37], [28, 38], [29, 39]], pa.list_(pa.float32())
                ),
                "f_lookup_a": pa.array([0.1, 0.0, 0.2], pa.float32()),
                "click_seq__f_cat_a": pa.array([["10", "11", "12"], ["13"], ["0"]]),
                "click_seq__f_int_a": pa.array(
                    [[14, 15, 16], [17], [0]], pa.list_(pa.float32())
                ),
                "user_lookup": pa.array([["70"], ["80"], ["90"]]),
                "lookup": pa.array([["110", "111", "112"], ["113"], ["100"]]),
            }
            for name in ("last", "middle", "direct"):
                input_data[name] = pa.array([["10", "11", "12"], ["13"], ["0"]])
        self.assertEqual(
            data_parser.user_feats, {"f_tag_b", "f_int_a", "user_lookup", "user_token"}
        )

        data = data_parser.parse(input_data)
        batch = data_parser.to_batch(data)

        torch.testing.assert_close(data["batch_size"], torch.tensor(3))
        self.assertEqual(batch.tile_size, 3)
        candidate_values = {
            "click_seq__f_cat_a": [10, 11, 12, 13, 0],
            "direct": [10, 11, 12, 13, 0],
            "middle": [10, 11, 12, 13, 0],
            "last": [10, 11, 12, 13, 0],
            "lookup": [110, 111, 112, 113, 100],
        }
        for name, values in candidate_values.items():
            with self.subTest(feature=name):
                torch.testing.assert_close(data[f"{name}.values"], torch.tensor(values))
                torch.testing.assert_close(
                    data[f"{name}.lengths"], torch.tensor([3, 1, 1], dtype=torch.int32)
                )
                torch.testing.assert_close(
                    batch.sparse_features["__BASE__"][name].values(),
                    torch.tensor(values),
                )
                torch.testing.assert_close(
                    batch.sparse_features["__BASE__"][name].lengths(),
                    torch.tensor([3, 1, 1], dtype=torch.int32),
                )
        user_group = "__BASE___user" if tile == "3" else "__BASE__"
        expected_groups = {"__BASE__", "__BASE___user"} if tile == "3" else {"__BASE__"}
        self.assertEqual(set(batch.sparse_features), expected_groups)
        self.assertEqual(batch.sparse_features["__BASE__"].stride(), 3)
        if tile == "3":
            self.assertEqual(batch.sparse_features[user_group].stride(), 1)
            self.assertEqual(
                batch.sparse_features[user_group].keys(),
                ["f_tag_b", "user_token", "user_lookup"],
            )
            self.assertEqual(
                set(batch.sparse_features["__BASE__"].keys()),
                {"f_cat_a", *candidate_values},
            )
        repeat = 1 if tile == "3" else 3
        for name, values in (
            ("f_tag_b", [4, 5]),
            ("user_token", [60]),
            ("user_lookup", [70]),
        ):
            torch.testing.assert_close(data[f"{name}.values"], torch.tensor(values))
            torch.testing.assert_close(
                data[f"{name}.lengths"], torch.tensor([len(values)], dtype=torch.int32)
            )
            torch.testing.assert_close(
                batch.sparse_features[user_group][name].values(),
                torch.tensor(values).repeat(repeat),
            )
            torch.testing.assert_close(
                batch.sparse_features[user_group][name].lengths(),
                torch.tensor([len(values)], dtype=torch.int32).repeat(repeat),
            )
        torch.testing.assert_close(
            batch.dense_features["__BASE___user"].values(), torch.tensor([[7.0]])
        )

    def test_dump_parsed_inputs(self):
        feature_cfgs = self._create_test_fg_feature_cfgs(
            tag_b_weighted=True, tag_b_seq=True
        )
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        data_parser = DataParser(features=features, labels=["label"])

        input_data = {
            "cat_a": pa.array([1, 2, 3]),
            "tag_b": pa.array(["4:0.1\x1d5:0.2", "", "6:0.3"]),
            "int_a": pa.array([7, 8, 9], pa.float32()),
            "int_b": pa.array(["27\x1d37", "28\x1d38", "29\x1d39"]),
            "map_a": pa.array(["1:0.1\x1d3:0.2", "", "1:0.1\x1d3:0.2"]),
            "click_seq__cat_a": pa.array(["10;11;12", "13", ""]),
            "click_seq__int_a": pa.array(["14;15;16", "17", ""]),
            "click_seq__tag_b": pa.array(["17\x1d18;19;20\x1d21", "22", ""]),
            "label": pa.array([0, 0, 1], pa.int32()),
            "__SAMPLE_MASK__": pa.array([True, False, False]),
        }
        data = data_parser.parse(input_data=input_data)
        dump_str = data_parser.dump_parsed_inputs(data)
        self.assertEqual(
            dump_str,
            pa.array(
                [
                    "f_cat_a:1 | f_tag_b:4:0.1,5:0.2 | f_int_a:7.0 | f_int_b:27.0,37.0 | f_lookup_a:0.1 | click_seq__f_cat_a:10;11;12 | click_seq__f_int_a:14.0;15.0;16.0 | click_seq__f_tag_b:17,18;19;20,21",  # NOQA
                    "f_cat_a:2 | f_tag_b: | f_int_a:8.0 | f_int_b:28.0,38.0 | f_lookup_a:0.0 | click_seq__f_cat_a:13 | click_seq__f_int_a:17.0 | click_seq__f_tag_b:22",  # NOQA
                    "f_cat_a:3 | f_tag_b:6:0.3 | f_int_a:9.0 | f_int_b:29.0,39.0 | f_lookup_a:0.2 | click_seq__f_cat_a:0 | click_seq__f_int_a:0.0 | click_seq__f_tag_b:0",  # NOQA
                ]
            ),
        )


if __name__ == "__main__":
    unittest.main()
