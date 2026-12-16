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


import math
import os
import tempfile
import unittest
from collections import OrderedDict
from typing import Any, Dict, Iterator, List, Optional
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from graphlearn.python.nn.pytorch.data import utils
from parameterized import param, parameterized
from pyarrow import parquet
from torch.utils.data import DataLoader

from tzrec.constant import Mode
from tzrec.datasets.dataset import BaseDataset, BaseReader, create_dataloader
from tzrec.datasets.parquet_dataset import ParquetDataset
from tzrec.datasets.sample_preprocessor import BaseSamplePreprocessor
from tzrec.datasets.utils import (
    BASE_DATA_GROUP,
    CAND_POS_LENGTHS,
    CKPT_ROW_IDX,
    CKPT_SOURCE_ID,
    DATA_TIMESTAMP,
    HARD_NEG_INDICES,
    NEG_DATA_GROUP,
)
from tzrec.features.feature import BaseFeature, create_features
from tzrec.prompt.assembler import CU_SEQLENS, INPUT_IDS, RESPONSE_LENGTHS
from tzrec.protos import data_pb2, feature_pb2, sampler_pb2
from tzrec.tests.utils import stop_sample
from tzrec.utils.test_util import (
    ci_resources,
    create_genrec_test_prompt,
    make_test_dir,
    parameterized_name_func,
)


class _DeriveColumns(BaseSamplePreprocessor):
    def transform(self, columns):
        if set(columns) != set(self.params["visible"]):
            raise ValueError(f"Unexpected columns {list(columns)}")
        source = columns["value"]
        added = {"doubled": pc.multiply(source, 2)}
        if self.mode != Mode.PREDICT:
            added["label"] = pc.cast(pc.greater(source, 1), pa.int64())
            added["weight"] = pc.cast(source, pa.float32())
        if self.params.get("hard_negatives"):
            added[HARD_NEG_INDICES] = pa.array([[i, 0] for i in range(len(source))])
        return added


class DatasetPreprocessorTest(unittest.TestCase):
    def setUp(self):
        directory = make_test_dir()
        self.path = os.path.join(directory, "*.parquet")
        for i in range(2):
            values = [2 * i + 1, 2 * i + 2]
            table = pa.table({"value": values, "id": values, "unused": values})
            parquet.write_table(table, os.path.join(directory, f"{i}.parquet"))
        self.config = data_pb2.DataConfig(
            dataset_type=data_pb2.ParquetDataset,
            batch_size=2,
            num_workers=0,
            fg_mode=data_pb2.FG_NONE,
            label_fields=["label"],
            sample_weight_fields=["weight"],
        )
        self.config.input_fields.add(input_name="value", input_type=data_pb2.INT64)
        self.plugin = self.config.sample_preprocessor
        self.plugin.class_path = f"{__name__}._DeriveColumns"
        self.plugin.input_columns.append("value")
        self.plugin.output_columns.extend(["doubled", "label", "weight"])
        self.plugin.params.update({"visible": ["value"]})
        self.features = create_features(
            [
                feature_pb2.FeatureConfig(
                    raw_feature=feature_pb2.RawFeature(feature_name="doubled")
                )
            ]
        )

    def _dataset(self, mode=Mode.TRAIN, reserved=None):
        return ParquetDataset(
            self.config, self.features, self.path, mode=mode, reserved_columns=reserved
        )

    @parameterized.expand(
        [(Mode.TRAIN, 0), (Mode.EVAL, 2)], name_func=parameterized_name_func
    )
    def test_generated_supervision(self, mode, workers):
        self.config.num_workers = workers
        loader = create_dataloader(self.config, self.features, self.path, mode=mode)
        self.assertEqual(loader.dataset._selected_input_names, {"value"})
        seen = []
        for batch in loader.get_iterator():
            x = batch.to_dict()["doubled.values"].reshape(-1).tolist()
            weights = batch.sample_weights["weight"].tolist()
            self.assertEqual(x, [2 * v for v in weights])
            self.assertEqual(
                batch.labels["label"].tolist(), [int(v > 1) for v in weights]
            )
            seen.extend(weights)
        self.assertEqual(sorted(seen), [1, 2, 3, 4])

    def test_sample_shuffle(self):
        self.config.shuffle = True
        self.config.shuffle_mode = "SAMPLE_WINDOW"
        self.config.shuffle_buffer_size = 2
        loader = create_dataloader(self.config, self.features, self.path)
        iterator = loader.get_iterator()
        seen = []
        try:
            for batch in iterator:
                values = batch.to_dict()["doubled.values"].reshape(-1).tolist()
                self.assertEqual(
                    values, [2 * v for v in batch.sample_weights["weight"].tolist()]
                )
                seen.extend(values)
        finally:
            stop_sample(loader, iterator)
        self.assertEqual(sorted(seen), [2, 4, 6, 8])

    @parameterized.expand(
        [
            (["id", "doubled"], ["id", "doubled"], ["value"]),
            (["ALL_COLUMNS"], ["value", "id", "unused"], ["value"]),
            (["ALL_EFFECTIVE_COLUMNS", "id"], ["doubled", "id"], ["value", "id"]),
        ],
        name_func=parameterized_name_func,
    )
    def test_predict(self, reserved, expected, visible):
        self.plugin.output_columns[:] = ["doubled"]
        if len(visible) > 1:
            self.plugin.ClearField("input_columns")
            self.plugin.params.update({"visible": visible})
        batch = next(iter(self._dataset(Mode.PREDICT, reserved)))
        self.assertFalse(batch.labels)
        self.assertFalse(batch.sample_weights)
        result = batch.reserves.get().to_pydict()
        self.assertCountEqual(result.keys(), expected)
        self.assertEqual(
            batch.to_dict()["doubled.values"].reshape(-1).tolist(),
            [2 * v for v in result["id"]],
        )

    def test_before_sampling_and_after_metadata(self):
        self.config.hard_negative_sampler.item_id_field = "doubled"
        self.plugin.output_columns.append(HARD_NEG_INDICES)
        self.plugin.params.update({"hard_negatives": True})
        dataset = self._dataset()
        dataset._bind_preprocessor()
        dataset._sampler = mock.Mock()
        dataset._sampler.get.return_value = {}
        batch = dataset._build_batch(
            {
                "value": pa.array([1, 2]),
                CKPT_SOURCE_ID: pa.array(["src", "src"]),
                CKPT_ROW_IDX: pa.array([3, 4]),
                DATA_TIMESTAMP: pa.array([10, 12]),
            }
        )
        sampled = dataset._sampler.get.call_args.args[0]
        self.assertEqual(sampled["doubled"].to_pylist(), [2, 4])
        self.assertEqual(sampled[HARD_NEG_INDICES].to_pylist(), [[0, 0], [1, 0]])
        self.assertEqual(
            batch.additional_infos[HARD_NEG_INDICES].tolist(), [[0, 0], [1, 0]]
        )
        self.assertNotIn(DATA_TIMESTAMP, sampled)
        self.assertEqual(batch.data_timestamp, 12)
        self.assertEqual(batch.checkpoint_info, {"src": 4})

    @parameterized.expand(
        [
            ("input_columns", "unused"),
            ("input_columns", "absent"),
            ("input_columns", "value"),
            ("output_columns", "value"),
            ("output_columns", "doubled"),
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_columns(self, field, name):
        getattr(self.plugin, field).append(name)
        with self.assertRaisesRegex(ValueError, name):
            create_dataloader(self.config, self.features, self.path)

    def test_missing_source(self):
        self.config.input_fields.add(input_name="missing")
        with self.assertRaisesRegex(ValueError, "missing"):
            next(iter(self._dataset()))

    def test_all_columns_protects_unselected_source(self):
        self.plugin.output_columns.append("unused")
        with self.assertRaisesRegex(ValueError, "unused"):
            next(iter(self._dataset(Mode.PREDICT, ["ALL_COLUMNS"])))

    def test_generated_sampler_attribute(self):
        self.config.num_workers = 1
        sampler = self.config.negative_sampler
        sampler.input_path = os.path.join(os.path.dirname(self.path), "items.tsv")
        with open(sampler.input_path, "w") as items:
            items.write("id:int64\tweight:float\tattrs:string\n")
            for i in range(10, 60):
                items.write(f"{i}\t1\t{i}\n")
        sampler.item_id_field = "doubled"
        sampler.attr_fields.append("doubled")
        sampler.num_sample = 2
        sampler.num_eval_sample = 2
        loader = create_dataloader(
            self.config, self.features, self.path, mode=Mode.EVAL
        )
        batches = list(loader.get_iterator())
        self.assertEqual(len(batches), 2)
        for batch in batches:
            values = batch.to_dict()["doubled.values"].reshape(-1).tolist()
            self.assertEqual(
                values[:2], [2 * w for w in batch.sample_weights["weight"].tolist()]
            )
            self.assertEqual(len(values), 4)
            self.assertTrue(all(10 <= x < 60 for x in values[2:]))

    @mock.patch("tzrec.datasets.sampler.gl.Graph")
    def test_tdm_uses_implicit_generated_item_id(self, graph):
        sampler = self.config.tdm_sampler
        sampler.item_id_field = "doubled"
        sampler.attr_fields.append("value")
        sampler.layer_num_sample.extend([0, 1, 1])
        dataset = self._dataset()
        dataset._bind_preprocessor()
        dataset.launch_sampler_cluster(
            cluster={"server": "localhost", "client_count": 1}
        )
        with mock.patch.object(dataset._sampler, "get") as get:
            get.return_value = (
                {"doubled": pa.array([3, 5])},
                {"doubled": pa.array([7, 9])},
            )
            batch = dataset._build_batch({"value": pa.array([1, 2])})
        self.assertIn("doubled", dataset._sampler._valid_attr_names)
        self.assertEqual(dataset._sampler._attr_types[1], pa.int64())
        self.assertEqual(
            batch.to_dict()["doubled.values"].reshape(-1).tolist(), [2, 4, 3, 5, 7, 9]
        )

    def test_plugin_error_context(self):
        self.plugin.class_path = "builtins.dict"
        with self.assertRaisesRegex(
            RuntimeError, "builtins.dict.*TRAIN.*worker="
        ) as ctx:
            next(iter(self._dataset()))
        self.assertIsInstance(ctx.exception.__cause__, TypeError)


class _TestReader(BaseReader):
    def __init__(
        self,
        input_path: str,
        batch_size: int,
        selected_cols: Optional[List[str]] = None,
        input_fields: Optional[List[pa.Field]] = None,
        sample_cost_field: Optional[str] = None,
        batch_cost_size: Optional[int] = None,
    ) -> None:
        super().__init__(
            input_path,
            batch_size,
            selected_cols,
            sample_cost_field=sample_cost_field,
            batch_cost_size=batch_cost_size,
        )
        self.input_fields = input_fields or []

    def _reader(self) -> Iterator[pa.RecordBatch]:
        for _ in range(100):
            input_data = OrderedDict()
            for f in self.input_fields:
                if f.type == pa.int32():
                    data = np.random.randint(
                        100, size=(self._batch_size,), dtype=np.int32
                    )
                elif f.type == pa.int64():
                    data = np.random.randint(
                        100, size=(self._batch_size,), dtype=np.int64
                    )
                elif f.type == pa.float32():
                    data = np.random.rand(self._batch_size).astype(np.float32)
                elif f.type == pa.float64():
                    data = np.random.rand(self._batch_size)
                elif f.type == pa.string():
                    data = np.random.randint(100, size=(self._batch_size,)).astype(
                        np.str_
                    )
                elif f.type == pa.string():
                    data = np.random.randint(100, size=(self._batch_size,)).astype(
                        np.str_
                    )
                elif pa.types.is_list(f.type):
                    if f.type.value_type == pa.string():
                        data = [
                            [str(np.random.randint(100)) for _ in range(2)]
                            for _ in range(self._batch_size)
                        ]
                    elif f.type.value_type == pa.int64():
                        data = [
                            [int(np.random.randint(100)) for _ in range(2)]
                            for _ in range(self._batch_size)
                        ]
                    elif f.type.value_type == pa.int32():
                        data = [
                            [int(np.random.randint(100)) for _ in range(2)]
                            for _ in range(self._batch_size)
                        ]
                    elif f.type.value_type == pa.float32():
                        data = [
                            [float(np.random.rand()) for _ in range(2)]
                            for _ in range(self._batch_size)
                        ]
                    elif f.type.value_type == pa.float64():
                        data = [
                            [float(np.random.rand()) for _ in range(2)]
                            for _ in range(self._batch_size)
                        ]
                    else:
                        raise ValueError(f"Unsupported list type: {f.type}")

                elif pa.types.is_list(f.type) and pa.types.is_list(f.type.value_type):
                    if f.type.value_type.value_type == pa.string():
                        data = [
                            [
                                [str(np.random.randint(100)) for _ in range(2)],
                                [str(np.random.randint(100)) for _ in range(2)],
                            ]
                            for _ in range(self._batch_size)
                        ]
                    else:
                        raise ValueError(f"Unsupported nested list type: {f.type}")
                else:
                    raise ValueError(f"Unknown input_type {f.type}")

                input_data[f.name] = pa.array(data)

            if self._sample_cost_field is not None and len(self._sample_cost_field) > 0:
                input_data[self._sample_cost_field] = pa.array(
                    list(range(self._batch_size)), type=pa.int64()
                )
            yield pa.RecordBatch.from_arrays(
                list(input_data.values()), names=list(input_data.keys())
            )

    def to_batches(
        self, worker_id: int = 0, num_workers: int = 1, world_size: Optional[int] = None
    ) -> Iterator[Dict[str, pa.Array]]:
        yield from self._arrow_reader_iter(self._reader())


class _TestDataset(BaseDataset):
    def __init__(
        self,
        data_config: data_pb2.DataConfig,
        features: List[BaseFeature],
        input_path: str,
        input_fields: Optional[List[pa.Field]] = None,
        sample_cost_field: Optional[str] = None,
        batch_cost_size: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(data_config, features, input_path, **kwargs)
        self._input_fields = input_fields
        self._reader = _TestReader(
            input_path,
            self._batch_size,
            list(self._selected_input_names),
            self.input_fields,
            sample_cost_field=sample_cost_field,
            batch_cost_size=batch_cost_size,
        )


@ci_resources(split="case", timeout=600)
class DatasetTest(unittest.TestCase):
    def setUp(self):
        self._temp_files = []

    def tearDown(self):
        os.environ.pop("INPUT_TILE", None)
        for f in self._temp_files:
            f.close()
        utils.SERVER_LAUNCHED = False
        del utils.STATS_DICT
        utils.STATS_DICT = []

    def test_sample_shuffle_requires_reader_support(self):
        reader = _TestReader("", 4)
        with self.assertRaisesRegex(NotImplementedError, "_TestReader"):
            reader.create_read_plan(0, 1, 1)

    @parameterized.expand(
        [
            ("SAMPLE_BOGUS", True, "shuffle_mode must be one of"),
            ("SAMPLE_ROLLING", False, "shuffle=true"),
        ]
    )
    def test_sample_shuffle_config_validation(self, shuffle_mode, shuffle, error):
        data_config = data_pb2.DataConfig(
            batch_size=4,
            dataset_type=data_pb2.DatasetType.ParquetDataset,
            shuffle=shuffle,
            shuffle_mode=shuffle_mode,
        )
        with self.assertRaisesRegex(ValueError, error):
            create_dataloader(data_config, [], "", mode=Mode.TRAIN)

    @parameterized.expand([[False], [True]])
    def test_dataset(self, need_shuffle):
        input_fields = [
            pa.field(name="int_a", type=pa.int64()),
            pa.field(name="float_b", type=pa.float64()),
            pa.field(name="str_c", type=pa.string()),
            pa.field(name="label", type=pa.int32()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="int_a", embedding_dim=8)
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="str_c", embedding_dim=8)
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_b")
            ),
        ]
        features = create_features(feature_cfgs)

        dataloader = DataLoader(
            dataset=_TestDataset(
                data_config=data_pb2.DataConfig(
                    batch_size=4,
                    dataset_type=data_pb2.DatasetType.OdpsDataset,
                    fg_mode=data_pb2.FgMode.FG_NONE,
                    label_fields=["label"],
                    shuffle=need_shuffle,
                ),
                features=features,
                input_path="",
                input_fields=input_fields,
                mode=Mode.TRAIN,
            ),
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator = iter(dataloader)
        batch = next(iterator)
        self.assertEqual(batch.dense_features[BASE_DATA_GROUP].keys(), ["float_b"])
        self.assertEqual(batch.dense_features[BASE_DATA_GROUP].values().size(), (4, 1))
        self.assertEqual(
            batch.sparse_features[BASE_DATA_GROUP].keys(), ["int_a", "str_c"]
        )
        self.assertEqual(batch.sparse_features[BASE_DATA_GROUP].values().size(), (8,))
        self.assertEqual(batch.sparse_features[BASE_DATA_GROUP].lengths().size(), (8,))
        self.assertEqual(batch.labels["label"].size(), (4,))

    def _build_batch_with_columns(self, extra_columns):
        input_fields = [
            pa.field(name="int_a", type=pa.int64()),
            pa.field(name="float_b", type=pa.float64()),
            pa.field(name="label", type=pa.int32()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="int_a")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_b")
            ),
        ]
        dataset = _TestDataset(
            data_config=data_pb2.DataConfig(
                batch_size=4,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=data_pb2.FgMode.FG_NONE,
                label_fields=["label"],
            ),
            features=create_features(feature_cfgs),
            input_path="",
            input_fields=input_fields,
            mode=Mode.TRAIN,
        )
        input_data = OrderedDict(
            [
                ("int_a", pa.array([1, 2, 3, 4], type=pa.int64())),
                ("float_b", pa.array([1.0, 2.0, 3.0, 4.0], type=pa.float64())),
                ("label", pa.array([0, 1, 0, 1], type=pa.int32())),
            ]
        )
        input_data.update(extra_columns)
        return dataset._build_batch(input_data)

    @parameterized.expand(
        [
            # column is event-time in seconds (the reader normalizes); surface the
            # max valid (>= 0) value, ignoring the -1 "no timestamp" sentinel
            param(
                "max_valid",
                columns={
                    DATA_TIMESTAMP: pa.array(
                        [1717000000.0, 1717000002.0, -1.0, 1717000001.0],
                        type=pa.float64(),
                    )
                },
                expected=1717000002.0,
            ),
            # no __data_timestamp__ column (e.g. non-kafka source) -> -1.0 sentinel
            param("absent", columns={}, expected=-1.0),
            # all -1 (topic without timestamps) -> -1.0 sentinel
            param(
                "all_invalid",
                columns={
                    DATA_TIMESTAMP: pa.array(
                        [-1.0, -1.0, -1.0, -1.0], type=pa.float64()
                    )
                },
                expected=-1.0,
            ),
        ]
    )
    def test_build_batch_data_timestamp(self, _name, columns, expected):
        batch = self._build_batch_with_columns(columns)
        self.assertEqual(batch.data_timestamp, expected)

    @parameterized.expand(
        [
            [False, Mode.EVAL, False],
            [True, Mode.EVAL, False],
            [False, Mode.PREDICT, False],
            [True, Mode.PREDICT, False],
            [False, Mode.PREDICT, True],
            [True, Mode.PREDICT, True],
        ]
    )
    def test_dataset_with_sampler(self, force_base_data_group, mode, input_tile):
        if input_tile:
            os.environ["INPUT_TILE"] = "2"
        f = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(f)
        f.write("id:int64\tweight:float\tattrs:string\n")
        for i in range(100):
            f.write(f"{i}\t{1}\t{i}:{i + 1000}:{i + 2000}\n")
        f.flush()

        input_fields = [
            pa.field(name="int_a", type=pa.int64()),
            pa.field(name="float_b", type=pa.float64()),
            pa.field(name="str_c", type=pa.string()),
            pa.field(name="int_d", type=pa.int64()),
            pa.field(name="float_d", type=pa.float64()),
            pa.field(name="label", type=pa.int32()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="int_a",
                    expression="item:int_a",
                    num_buckets=2000,
                    embedding_dim=8,
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="str_c",
                    expression="item:str_c",
                    num_buckets=3000,
                    embedding_dim=8,
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="float_b", expression="item:float_b"
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="int_d",
                    expression="user:int_d",
                    num_buckets=1000,
                    embedding_dim=8,
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="float_d", expression="user:float_d"
                )
            ),
        ]
        features = create_features(
            feature_cfgs,
            neg_fields=["int_a", "float_b", "str_c"],
            force_base_data_group=force_base_data_group,
        )

        dataset = _TestDataset(
            data_config=data_pb2.DataConfig(
                batch_size=4,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=data_pb2.FgMode.FG_NORMAL,
                label_fields=["label"],
                negative_sampler=sampler_pb2.NegativeSampler(
                    input_path=f.name,
                    num_sample=8,
                    attr_fields=["int_a", "float_b", "str_c"],
                    item_id_field="int_a",
                ),
                force_base_data_group=force_base_data_group,
            ),
            features=features,
            input_path="",
            input_fields=input_fields,
            mode=mode,
        )
        dataset.launch_sampler_cluster(2)
        dataloader = DataLoader(
            dataset=dataset,
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator = iter(dataloader)
        batch = next(iterator)
        if input_tile:
            if not force_base_data_group:
                self.assertEqual(
                    batch.dense_features[BASE_DATA_GROUP + "_user"].keys(), ["float_d"]
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP + "_user"].keys(), ["int_d"]
                )
                self.assertEqual(
                    batch.dense_features[NEG_DATA_GROUP].keys(), ["float_b"]
                )
                self.assertEqual(
                    batch.sparse_features[NEG_DATA_GROUP].keys(), ["int_a", "str_c"]
                )
            else:
                self.assertEqual(
                    batch.dense_features[BASE_DATA_GROUP + "_user"].keys(), ["float_d"]
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP + "_user"].keys(), ["int_d"]
                )
                self.assertEqual(
                    batch.dense_features[BASE_DATA_GROUP].keys(), ["float_b"]
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].keys(), ["int_a", "str_c"]
                )
        else:
            if not force_base_data_group:
                self.assertEqual(
                    batch.dense_features[BASE_DATA_GROUP].keys(), ["float_d"]
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].keys(), ["int_d"]
                )
                self.assertEqual(
                    batch.dense_features[NEG_DATA_GROUP].keys(), ["float_b"]
                )
                self.assertEqual(
                    batch.sparse_features[NEG_DATA_GROUP].keys(), ["int_a", "str_c"]
                )
            else:
                self.assertEqual(
                    batch.dense_features[BASE_DATA_GROUP].keys(), ["float_b", "float_d"]
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].keys(),
                    ["int_a", "str_c", "int_d"],
                )

        if mode == Mode.EVAL:
            if not force_base_data_group:
                self.assertEqual(
                    batch.dense_features[BASE_DATA_GROUP].values().size(), (4, 1)
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].values().size(), (4,)
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].lengths().size(), (4,)
                )
                self.assertEqual(
                    batch.dense_features[NEG_DATA_GROUP].values().size(), (12, 1)
                )
                self.assertEqual(
                    batch.sparse_features[NEG_DATA_GROUP].values().size(), (24,)
                )
                self.assertEqual(
                    batch.sparse_features[NEG_DATA_GROUP].lengths().size(), (24,)
                )
            else:
                self.assertEqual(
                    batch.dense_features[BASE_DATA_GROUP].values().size(), (12, 2)
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].values().size(), (28,)
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].lengths().size(), (36,)
                )
            self.assertEqual(batch.labels["label"].size(), (4,))
        elif input_tile:
            if not force_base_data_group:
                self.assertEqual(
                    batch.dense_features[BASE_DATA_GROUP + "_user"].values().size(),
                    (4, 1),
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP + "_user"].values().size(),
                    (4,),
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP + "_user"].lengths().size(),
                    (4,),
                )
                self.assertEqual(
                    batch.dense_features[NEG_DATA_GROUP].values().size(), (4, 1)
                )
                self.assertEqual(
                    batch.sparse_features[NEG_DATA_GROUP].values().size(), (8,)
                )
                self.assertEqual(
                    batch.sparse_features[NEG_DATA_GROUP].lengths().size(), (8,)
                )
            else:
                self.assertEqual(
                    batch.dense_features[BASE_DATA_GROUP + "_user"].values().size(),
                    (4, 1),
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP + "_user"].values().size(),
                    (4,),
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP + "_user"].lengths().size(),
                    (4,),
                )
                self.assertEqual(
                    batch.dense_features[BASE_DATA_GROUP].values().size(), (4, 1)
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].values().size(), (8,)
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].lengths().size(), (8,)
                )
        else:
            if not force_base_data_group:
                self.assertEqual(
                    batch.dense_features[BASE_DATA_GROUP].values().size(), (4, 1)
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].values().size(), (4,)
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].lengths().size(), (4,)
                )
                self.assertEqual(
                    batch.dense_features[NEG_DATA_GROUP].values().size(), (4, 1)
                )
                self.assertEqual(
                    batch.sparse_features[NEG_DATA_GROUP].values().size(), (8,)
                )
                self.assertEqual(
                    batch.sparse_features[NEG_DATA_GROUP].lengths().size(), (8,)
                )
            else:
                self.assertEqual(
                    batch.dense_features[BASE_DATA_GROUP].values().size(), (4, 2)
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].values().size(), (12,)
                )
                self.assertEqual(
                    batch.sparse_features[BASE_DATA_GROUP].lengths().size(), (12,)
                )

    @parameterized.expand(
        [
            [Mode.TRAIN],
            [Mode.EVAL],
        ]
    )
    def test_dataset_with_sampler_list_item_id(self, mode):
        """E2E: list-typed item_id positives through a real NegativeSampler.

        Schema declares `cand_seq__item_id` (grouped sequence sub-feature
        flattened name) as `pa.list_(pa.int64())` (multi-positive column).
        Exercises `build_sampler_input`'s list-pass-through + flatten,
        the dynamic-`expand_factor` path in the sampler, and
        `combine_negs_to_candidate_sequence`'s list-typed-negs
        normalization. Parameterized over Mode.TRAIN / Mode.EVAL so the
        eval-mode `num_eval_sample` path is also covered.
        """
        f = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(f)
        f.write("id:int64\tweight:float\tattrs:string\n")
        for i in range(100):
            f.write(f"{i}\t{1}\t{i}\n")
        f.flush()

        input_fields = [
            pa.field(name="cand_seq__item_id", type=pa.list_(pa.int64())),
            pa.field(name="label", type=pa.int32()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="cand_seq",
                    sequence_length=10,
                    sequence_delim=";",
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="item_id",
                                expression="item:item_id",
                                num_buckets=200,
                                embedding_dim=8,
                            )
                        ),
                    ],
                )
            ),
        ]
        features = create_features(
            feature_cfgs,
            neg_fields=["item_id"],
            force_base_data_group=True,
        )

        dataset = _TestDataset(
            data_config=data_pb2.DataConfig(
                batch_size=4,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=data_pb2.FgMode.FG_NORMAL,
                label_fields=["label"],
                negative_sampler=sampler_pb2.NegativeSampler(
                    input_path=f.name,
                    num_sample=8,
                    num_eval_sample=4,
                    attr_fields=["item_id"],  # bare; gets rewritten
                    item_id_field="cand_seq__item_id",  # qualified
                ),
                force_base_data_group=True,
            ),
            features=features,
            input_path="",
            input_fields=input_fields,
            mode=mode,
        )
        dataset.launch_sampler_cluster(2)

        # Multi-positive mode (item_id is sequence-positive in train):
        # launch_sampler_cluster strips the outer list so the sampler emits
        # scalar item_id negs, not 1-elem lists via the multival_sep round-trip.
        item_id_idx = dataset._sampler._attr_names.index("cand_seq__item_id")
        self.assertEqual(dataset._sampler._attr_types[item_id_idx], pa.int64())

        dataloader = DataLoader(
            dataset=dataset,
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator = iter(dataloader)
        batch = next(iterator)

        # _TestReader yields 2 list elements per row; batch_size = 4 -> K_i = 2.
        pos_lengths = batch.additional_infos[CAND_POS_LENGTHS]
        self.assertEqual(pos_lengths.tolist(), [2, 2, 2, 2])

    @parameterized.expand(
        [
            [Mode.TRAIN],
            [Mode.EVAL],
        ]
    )
    def test_dataset_with_hard_negative_sampler_list_item_id(self, mode):
        """E2E: HardNegativeSampler with list-typed item_id (Q != B contract).

        Locks the contract documented in sampler.py:660 -- after
        `build_sampler_input` flattens multi-positive queries,
        `HARD_NEG_INDICES[:, 0]` indexes into the flat Q-length src_ids,
        not the original B-length batch rows.
        """
        # Item file: ids 0..99 + canonical attrs.
        item_f = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(item_f)
        item_f.write("id:int64\tweight:float\tattrs:string\n")
        for i in range(100):
            item_f.write(f"{i}\t{1}\t{i}\n")
        item_f.flush()

        # User file: ids 0..99.
        user_f = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(user_f)
        user_f.write("id:int64\tweight:float\n")
        for i in range(100):
            user_f.write(f"{i}\t{1}\n")
        user_f.flush()

        # Hard-neg edges: every user u has 2 hard-neg items so any
        # sampled src_id returns at least one hard-neg row.
        hard_neg_f = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(hard_neg_f)
        hard_neg_f.write("userid:int64\titemid:int64\tweight:float\n")
        for u in range(100):
            for offset in (50, 51):
                hard_neg_f.write(f"{u}\t{(u + offset) % 100}\t{1}\n")
        hard_neg_f.flush()

        input_fields = [
            pa.field(name="user_id", type=pa.int64()),
            pa.field(name="cand_seq__item_id", type=pa.list_(pa.int64())),
            pa.field(name="label", type=pa.int32()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="user_id",
                    expression="user:user_id",
                    num_buckets=200,
                    embedding_dim=8,
                )
            ),
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="cand_seq",
                    sequence_length=10,
                    sequence_delim=";",
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="item_id",
                                expression="item:item_id",
                                num_buckets=200,
                                embedding_dim=8,
                            )
                        ),
                    ],
                )
            ),
        ]
        features = create_features(
            feature_cfgs,
            neg_fields=["item_id"],
            force_base_data_group=True,
        )

        dataset = _TestDataset(
            data_config=data_pb2.DataConfig(
                batch_size=4,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=data_pb2.FgMode.FG_NORMAL,
                label_fields=["label"],
                hard_negative_sampler=sampler_pb2.HardNegativeSampler(
                    user_input_path=user_f.name,
                    item_input_path=item_f.name,
                    hard_neg_edge_input_path=hard_neg_f.name,
                    num_sample=8,
                    num_eval_sample=4,
                    num_hard_sample=2,
                    attr_fields=["item_id"],  # bare; gets rewritten
                    item_id_field="cand_seq__item_id",  # qualified
                    user_id_field="user_id",
                ),
                force_base_data_group=True,
            ),
            features=features,
            input_path="",
            input_fields=input_fields,
            mode=mode,
        )
        dataset.launch_sampler_cluster(2)

        # Multi-positive mode: outer list stripped so sampler emits scalar negs.
        item_id_idx = dataset._sampler._attr_names.index("cand_seq__item_id")
        self.assertEqual(dataset._sampler._attr_types[item_id_idx], pa.int64())

        dataloader = DataLoader(
            dataset=dataset,
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator = iter(dataloader)
        batch = next(iterator)

        # _TestReader yields K_i = 2 per row; batch_size = 4 -> Q = 8.
        pos_lengths = batch.additional_infos[CAND_POS_LENGTHS]
        self.assertEqual(pos_lengths.tolist(), [2, 2, 2, 2])

        # HARD_NEG_INDICES[:, 0] indexes into the flat Q=8 src_ids (post-flatten),
        # not the B=4 batch rows. Seed gives every flat position a hard-neg edge.
        hard_neg_indices = batch.additional_infos[HARD_NEG_INDICES]
        self.assertEqual(set(hard_neg_indices[:, 0].tolist()), {0, 1, 2, 3, 4, 5, 6, 7})

    def test_launch_sampler_cluster_grouped_sequence_strip_and_rewrite(self):
        """Prefix-rewrite + outer-list strip across multiple sub-feature types."""
        f = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(f)
        f.write("id:int64\tweight:float\tattrs:string\n")
        for i in range(100):
            f.write(f"{i}\t1.0\t{i}:{i + 1000}:0.5\n")
        f.flush()

        input_fields = [
            pa.field(name="click_seq__item_id", type=pa.list_(pa.int64())),
            pa.field(name="click_seq__cat_id", type=pa.list_(pa.int64())),
            pa.field(name="click_seq__duration", type=pa.list_(pa.float32())),
            pa.field(name="label", type=pa.int32()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="click_seq",
                    sequence_length=10,
                    sequence_delim=";",
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="item_id",
                                expression="item:item_id",
                                num_buckets=200,
                                embedding_dim=8,
                            )
                        ),
                        feature_pb2.SeqFeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="cat_id",
                                expression="item:cat_id",
                                num_buckets=10,
                                embedding_dim=8,
                            )
                        ),
                        feature_pb2.SeqFeatureConfig(
                            raw_feature=feature_pb2.RawFeature(
                                feature_name="duration",
                                expression="item:duration",
                            )
                        ),
                    ],
                )
            ),
        ]
        features = create_features(
            feature_cfgs,
            fg_mode=data_pb2.FgMode.FG_NORMAL,
            neg_fields=["item_id", "cat_id", "duration"],
            force_base_data_group=True,
        )
        dataset = _TestDataset(
            data_config=data_pb2.DataConfig(
                batch_size=4,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=data_pb2.FgMode.FG_NORMAL,
                label_fields=["label"],
                negative_sampler=sampler_pb2.NegativeSampler(
                    input_path=f.name,
                    num_sample=4,
                    # bare names; prefix-rewritten at launch
                    attr_fields=["item_id", "cat_id", "duration"],
                    item_id_field="click_seq__item_id",
                ),
                force_base_data_group=True,
            ),
            features=features,
            input_path="",
            input_fields=input_fields,
            mode=Mode.TRAIN,
        )
        self.assertEqual(dataset._sampler_seq_delim, ";")
        self.assertEqual(dataset._sampler_seq_prefix, "click_seq__")

        dataset.launch_sampler_cluster(2)
        # Deep-copy guard: data_config not mutated by the rewrite.
        self.assertEqual(
            list(dataset._data_config.negative_sampler.attr_fields),
            ["item_id", "cat_id", "duration"],
        )
        # Each bare entry prefix-rewritten and outer-list stripped.
        for qualified, expected_type in [
            ("click_seq__item_id", pa.int64()),
            ("click_seq__cat_id", pa.int64()),
            ("click_seq__duration", pa.float32()),
        ]:
            idx = dataset._sampler._attr_names.index(qualified)
            self.assertEqual(dataset._sampler._attr_types[idx], expected_type)

    def test_dataset_with_sample_mask(self):
        input_fields = [
            pa.field(name="int_a", type=pa.int64()),
            pa.field(name="float_b", type=pa.float64()),
            pa.field(name="str_c", type=pa.string()),
            pa.field(name="label", type=pa.int32()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="int_a", use_mask=True, fg_encoded_default_value=""
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="str_c")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_b")
            ),
        ]
        features = create_features(feature_cfgs)

        dataloader = DataLoader(
            dataset=_TestDataset(
                data_config=data_pb2.DataConfig(
                    batch_size=32,
                    dataset_type=data_pb2.DatasetType.OdpsDataset,
                    fg_mode=data_pb2.FgMode.FG_NONE,
                    label_fields=["label"],
                    sample_mask_prob=0.4,
                ),
                features=features,
                input_path="",
                mode=Mode.TRAIN,
                input_fields=input_fields,
            ),
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator = iter(dataloader)
        batch = next(iterator)
        data_dict = batch.to_dict()
        self.assertLess(len(data_dict["int_a.values"]), 32)
        self.assertEqual(len(data_dict["float_b.values"]), 32)

    def test_dataset_with_neg_sample_mask(self):
        f = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(f)
        f.write("id:int64\tweight:float\tattrs:string\n")
        for i in range(100):
            f.write(f"{i}\t{1}\t{i}:{i + 1000}:{i + 2000}\n")
        f.flush()

        input_fields = [
            pa.field(name="item_id", type=pa.int64()),
            pa.field(name="int_a", type=pa.int64()),
            pa.field(name="float_b", type=pa.float64()),
            pa.field(name="str_c", type=pa.string()),
            pa.field(name="int_d", type=pa.int64()),
            pa.field(name="float_d", type=pa.float64()),
            pa.field(name="label", type=pa.int32()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="int_a")
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="str_c", use_mask=True, fg_encoded_default_value=""
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_b")
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="int_d")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_d")
            ),
        ]
        features = create_features(
            feature_cfgs, neg_fields=["int_a", "float_b", "str_c"]
        )

        dataset = _TestDataset(
            data_config=data_pb2.DataConfig(
                batch_size=32,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=data_pb2.FgMode.FG_NONE,
                label_fields=["label"],
                negative_sample_mask_prob=0.4,
                negative_sampler=sampler_pb2.NegativeSampler(
                    input_path=f.name,
                    num_sample=32,
                    attr_fields=["int_a", "float_b", "str_c"],
                    item_id_field="item_id",
                ),
            ),
            features=features,
            input_path="",
            mode=Mode.TRAIN,
            input_fields=input_fields,
        )
        self.assertEqual(
            sorted(list(dataset._selected_input_names)),
            ["float_b", "float_d", "int_a", "int_d", "item_id", "label", "str_c"],
        )
        dataset.launch_sampler_cluster(2)
        dataloader = DataLoader(
            dataset=dataset,
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator = iter(dataloader)
        batch = next(iterator)
        data_dict = batch.to_dict()
        self.assertLess(len(data_dict["str_c.values"]), 64)
        self.assertGreater(len(data_dict["str_c.values"]), 32)
        self.assertEqual(len(data_dict["float_b.values"]), 64)

    @parameterized.expand([[True], [False]])
    def test_dataset_predict_mode(self, debug_level):
        input_fields = [
            pa.field(name="int_a", type=pa.int64()),
            pa.field(name="float_b", type=pa.float64()),
            pa.field(name="str_c", type=pa.string()),
            pa.field(name="label", type=pa.int32()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="int_a")
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="str_c")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_b")
            ),
        ]
        features = create_features(feature_cfgs)

        dataloader = DataLoader(
            dataset=_TestDataset(
                data_config=data_pb2.DataConfig(
                    batch_size=4,
                    dataset_type=data_pb2.DatasetType.OdpsDataset,
                    fg_mode=data_pb2.FgMode.FG_NONE,
                    label_fields=[],
                ),
                features=features,
                input_path="",
                reserved_columns=["label"],
                mode=Mode.PREDICT,
                input_fields=input_fields,
                debug_level=debug_level,
            ),
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator = iter(dataloader)
        batch = next(iterator)
        if debug_level > 0:
            self.assertEqual(
                list(batch.reserves.get().column_names), ["label", "__features__"]
            )
        else:
            self.assertEqual(list(batch.reserves.get().column_names), ["label"])

    def test_dataset_predict_all_effective_columns(self):
        input_fields = [
            pa.field(name="int_a", type=pa.int64()),
            pa.field(name="float_b", type=pa.float64()),
            pa.field(name="item_id", type=pa.int64()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="int_a")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_b")
            ),
        ]
        dataset = _TestDataset(
            data_config=data_pb2.DataConfig(
                batch_size=4,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=data_pb2.FgMode.FG_NONE,
            ),
            features=create_features(feature_cfgs),
            input_path="",
            reserved_columns=["ALL_EFFECTIVE_COLUMNS", "item_id"],
            mode=Mode.PREDICT,
            input_fields=input_fields,
        )

        self.assertEqual(dataset._selected_input_names, {"int_a", "float_b", "item_id"})
        batch = next(iter(dataset))
        self.assertEqual(
            list(batch.reserves.get().column_names), ["int_a", "float_b", "item_id"]
        )

    def test_dataset_with_tdm_sampler_and_remain_ratio(self):
        node = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(node)
        node.write("id:int64\tweight:float\tattrs:string\n")
        for i in range(63):
            node.write(f"{i}\t{1}\t{int(math.log(i + 1, 2))}:{i}:{i + 1000}:{i * 2}\n")
        node.flush()

        def _ancestor(code):
            ancs = []
            while True:
                code = int((code - 1) / 2)
                if code <= 0:
                    break
                ancs.append(code)
            return ancs

        edge = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(edge)
        edge.write("src_id:int64\tdst_id:int\tweight:float\n")
        for i in range(31, 63):
            for ancestor in _ancestor(i):
                edge.write(f"{i}\t{ancestor}\t{1.0}\n")
        edge.flush()

        def _childern(code):
            return [2 * code + 1, 2 * code + 2]

        predict_edge = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(predict_edge)
        predict_edge.write("src_id:int64\tdst_id:int\tweight:float\n")
        for i in range(7, 15):
            predict_edge.write(f"0\t{i}\t{1}\n")
        for i in range(7, 31):
            for child in _childern(i):
                predict_edge.write(f"{i}\t{child}\t{1}\n")
        predict_edge.flush()

        input_fields = [
            pa.field(name="int_a", type=pa.int64()),
            pa.field(name="float_b", type=pa.float64()),
            pa.field(name="str_c", type=pa.string()),
            pa.field(name="int_d", type=pa.int64()),
            pa.field(name="float_d", type=pa.float64()),
            pa.field(name="label", type=pa.int32()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="int_a", embedding_dim=8)
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="str_c", embedding_dim=8)
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_b")
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="int_d", embedding_dim=8)
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_d")
            ),
        ]
        features = create_features(feature_cfgs)

        dataset = _TestDataset(
            data_config=data_pb2.DataConfig(
                batch_size=4,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=data_pb2.FgMode.FG_NONE,
                label_fields=["label"],
                tdm_sampler=sampler_pb2.TDMSampler(
                    item_input_path=node.name,
                    edge_input_path=edge.name,
                    predict_edge_input_path=predict_edge.name,
                    attr_fields=["tree_level", "int_a", "float_b", "str_c"],
                    item_id_field="int_a",
                    layer_num_sample=[0, 1, 1, 1, 1, 5],
                    field_delimiter=",",
                    remain_ratio=0.4,
                    probability_type="UNIFORM",
                ),
            ),
            features=features,
            input_path="",
            input_fields=input_fields,
        )

        dataset.launch_sampler_cluster(2)
        dataloader = DataLoader(
            dataset=dataset,
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )

        iterator = iter(dataloader)
        batch = next(iterator)
        self.assertEqual(
            batch.dense_features[BASE_DATA_GROUP].keys(), ["float_b", "float_d"]
        )
        self.assertEqual(batch.dense_features[BASE_DATA_GROUP].values().size(), (40, 2))
        self.assertEqual(
            batch.sparse_features[BASE_DATA_GROUP].keys(),
            ["int_a", "str_c", "int_d"],
        )
        self.assertEqual(batch.sparse_features[BASE_DATA_GROUP].values().size(), (120,))
        self.assertEqual(
            batch.sparse_features[BASE_DATA_GROUP].lengths().size(), (120,)
        )
        self.assertEqual(batch.labels["label"].size(), (40,))

    def test_dataset_with_tdm_sample_mask(self):
        node = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(node)
        node.write("id:int64\tweight:float\tattrs:string\n")
        for i in range(63):
            node.write(f"{i}\t{1}\t{int(math.log(i + 1, 2))}:{i}:{i + 1000}:{i * 2}\n")
        node.flush()

        def _ancestor(code):
            ancs = []
            while True:
                code = int((code - 1) / 2)
                if code <= 0:
                    break
                ancs.append(code)
            return ancs

        edge = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(edge)
        edge.write("src_id:int64\tdst_id:int\tweight:float\n")
        for i in range(31, 63):
            for ancestor in _ancestor(i):
                edge.write(f"{i}\t{ancestor}\t{1.0}\n")
        edge.flush()

        def _childern(code):
            return [2 * code + 1, 2 * code + 2]

        predict_edge = tempfile.NamedTemporaryFile("w")
        self._temp_files.append(predict_edge)
        predict_edge.write("src_id:int64\tdst_id:int\tweight:float\n")
        for i in range(7, 15):
            predict_edge.write(f"0\t{i}\t{1}\n")
        for i in range(7, 31):
            for child in _childern(i):
                predict_edge.write(f"{i}\t{child}\t{1}\n")
        predict_edge.flush()

        input_fields = [
            pa.field(name="int_a", type=pa.int64()),
            pa.field(name="float_b", type=pa.float64()),
            pa.field(name="str_c", type=pa.string()),
            pa.field(name="int_d", type=pa.int64()),
            pa.field(name="float_d", type=pa.float64()),
            pa.field(name="label", type=pa.int32()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="int_a", use_mask=True, fg_encoded_default_value=""
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="str_c")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_b")
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="int_d")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_d")
            ),
        ]
        features = create_features(feature_cfgs)

        dataset = _TestDataset(
            data_config=data_pb2.DataConfig(
                batch_size=4,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=data_pb2.FgMode.FG_NONE,
                label_fields=["label"],
                sample_mask_prob=0.8,
                negative_sample_mask_prob=0.3,
                tdm_sampler=sampler_pb2.TDMSampler(
                    item_input_path=node.name,
                    edge_input_path=edge.name,
                    predict_edge_input_path=predict_edge.name,
                    attr_fields=["tree_level", "int_a", "float_b", "str_c"],
                    item_id_field="int_a",
                    layer_num_sample=[0, 1, 1, 1, 1, 5],
                    field_delimiter=",",
                    remain_ratio=0.4,
                    probability_type="UNIFORM",
                ),
            ),
            features=features,
            input_path="",
            mode=Mode.TRAIN,
            input_fields=input_fields,
        )

        dataset.launch_sampler_cluster(2)
        dataloader = DataLoader(
            dataset=dataset,
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )

        iterator = iter(dataloader)
        batch = next(iterator)
        data_dict = batch.to_dict()
        # After expand_tdm_sample, every feature has length 40
        # (batch_size=4 expanded by TDM sampling to 40 rows). float_b has
        # no use_mask so it is never masked. int_a has use_mask=True so the
        # high sample_mask_prob / negative_sample_mask_prob should null out
        # most rows, shrinking its values length well below 40.
        self.assertEqual(len(data_dict["float_b.values"]), 40)
        self.assertLess(len(data_dict["int_a.values"]), 40)

    def test_dataset_with_list_type_not_null(self):
        input_fields = [
            pa.field(name="int_a", type=pa.int64()),
            pa.field(name="float_b", type=pa.float64()),
            pa.field(name="str_c", type=pa.string()),
            pa.field(name="label", type=pa.int32()),
            pa.field(name="list_str_d", type=pa.list_(pa.string()), nullable=False),
            pa.field(
                name="list_list_str_e",
                type=pa.list_(pa.field("list_str_e", pa.string(), nullable=False)),
                nullable=False,
            ),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="int_a")
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="str_c")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_b")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="list_str_d")
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="list_list_str_e")
            ),
        ]
        features = create_features(feature_cfgs)

        dataloader = DataLoader(
            dataset=_TestDataset(
                data_config=data_pb2.DataConfig(
                    batch_size=4,
                    dataset_type=data_pb2.DatasetType.OdpsDataset,
                    fg_encoded=True,
                    label_fields=["label"],
                ),
                features=features,
                input_path="",
                input_fields=input_fields,
            ),
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator = iter(dataloader)
        batch = next(iterator)
        self.assertIn("list_str_d", batch.dense_features[BASE_DATA_GROUP].keys())
        self.assertEqual(
            batch.dense_features[BASE_DATA_GROUP]["list_str_d"].size(), (4, 1)
        )
        self.assertIn("list_list_str_e", batch.dense_features[BASE_DATA_GROUP].keys())
        self.assertEqual(
            batch.dense_features[BASE_DATA_GROUP]["list_list_str_e"].size(), (4, 1)
        )

    def test_dataset_with_batch_cost(self):
        input_fields = [
            pa.field(name="int_a", type=pa.int64()),
            pa.field(name="float_b", type=pa.float64()),
            pa.field(name="str_c", type=pa.string()),
            pa.field(name="label", type=pa.int32()),
        ]
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="int_a", embedding_dim=8)
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(feature_name="str_c", embedding_dim=8)
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(feature_name="float_b")
            ),
        ]
        features = create_features(feature_cfgs)

        dataloader = DataLoader(
            dataset=_TestDataset(
                data_config=data_pb2.DataConfig(
                    batch_size=4,
                    dataset_type=data_pb2.DatasetType.OdpsDataset,
                    fg_mode=data_pb2.FgMode.FG_NONE,
                    label_fields=["label"],
                ),
                features=features,
                input_path="",
                input_fields=input_fields,
                mode=Mode.TRAIN,
                sample_cost_field="sample_cost",
                batch_cost_size=4,
            ),
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator = iter(dataloader)
        batch = next(iterator)
        self.assertEqual(batch.sparse_features[BASE_DATA_GROUP].lengths().size(), (6,))


class PromptResponseValidationTest(unittest.TestCase):
    """Token responses are bounded by the collator, before the assembler."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.compiled_prompt, self.features = create_genrec_test_prompt(
            self.test_dir,
            response_type="TOKEN_IDS",
            response_max_length=4,
        )

    def _build_batch(self, answers: pa.Array, compiled_prompt=None):
        dataset = _TestDataset(
            data_config=data_pb2.DataConfig(
                batch_size=len(answers),
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=data_pb2.FgMode.FG_NONE,
                label_fields=["answer"],
            ),
            features=self.features,
            input_path="",
            input_fields=[],
            mode=Mode.TRAIN,
            compiled_prompt=compiled_prompt or self.compiled_prompt,
        )
        return dataset._build_batch(
            {
                "hist": pa.array([[0.0]] * len(answers), type=pa.list_(pa.float32())),
                "answer": answers,
            }
        )

    def test_a_valid_token_response_reaches_the_assembler(self) -> None:
        batch = self._build_batch(
            pa.array([[1, 6, 11], [2]], type=pa.list_(pa.int64()))
        )
        # base word ids and SID atoms are both content
        self.assertEqual(batch.additional_infos[RESPONSE_LENGTHS].tolist(), [3, 1])
        # token ids pass through without the SID base-vocab shift
        ids = batch.additional_infos[INPUT_IDS].tolist()
        ends = batch.additional_infos[CU_SEQLENS].tolist()[1:]
        self.assertEqual(
            [ids[end - n : end] for end, n in zip(ends, [3, 1])],
            [[1, 6, 11], [2]],
        )

    @parameterized.expand(
        [
            [
                "over_ceiling",
                pa.array([[1, 2, 3, 4, 5]], type=pa.list_(pa.int64())),
                "response_max_length is 4",
            ],
            [
                "negative_id",
                pa.array([[-1]], type=pa.list_(pa.int64())),
                "outside the content vocabulary",
            ],
            # content_vocab_size is 6 base words + 12 SID atoms
            [
                "past_content_vocab",
                pa.array([[18]], type=pa.list_(pa.int64())),
                "outside the content vocabulary",
            ],
            ["scalar_label", pa.array([1], type=pa.int64()), "list<int> label column"],
            # these would round to content ids, so truncation must be refused
            [
                "float_label",
                pa.array([[1.0, 6.0]], type=pa.list_(pa.float64())),
                "float32 token ids",
            ],
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_token_response_is_rejected(
        self, _name: str, answers: pa.Array, error: str
    ) -> None:
        with self.assertRaisesRegex(ValueError, error):
            self._build_batch(answers)

    def test_a_sid_response_skips_token_validation(self) -> None:
        compiled, _ = create_genrec_test_prompt(self.test_dir)
        # arbitrary ids are fine: the SID band is a compile-time contract
        batch = self._build_batch(
            pa.array([[99]], type=pa.list_(pa.int64())), compiled_prompt=compiled
        )
        self.assertEqual(batch.additional_infos[RESPONSE_LENGTHS].tolist(), [1])


if __name__ == "__main__":
    unittest.main()
