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
import sys
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from graphlearn.python.nn.pytorch.data import utils
from grpc_tools import protoc
from parameterized import param, parameterized
from pyarrow import parquet
from torch.utils.data import DataLoader

from tzrec.constant import Mode
from tzrec.datasets.dataset import BaseDataset, BaseReader, create_dataloader
from tzrec.datasets.parquet_dataset import ParquetDataset
from tzrec.datasets.preprocessor.sample_preprocessor import (
    BaseSamplePreprocessor,
    PreprocessorRunner,
)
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
from tzrec.prompt.compile import compile_prompt
from tzrec.protos import data_pb2, feature_pb2, sampler_pb2
from tzrec.protos.prompt_pb2 import PromptConfig, PromptSlot
from tzrec.tests.utils import stop_sample
from tzrec.utils import checkpoint_util
from tzrec.utils.config_util import load_pipeline_config
from tzrec.utils.test_util import (
    GENREC_ANSWER_CODES,
    ci_resources,
    create_genrec_test_prompt,
    create_genrec_test_tokenizer,
    make_test_dir,
    parameterized_name_func,
)


class _DeriveColumns(BaseSamplePreprocessor):
    def transform(self, columns):
        self.inputs = columns
        x = columns["value"]
        result = dict(columns)
        result["item"] = pc.multiply(x, self.config.factor if self.config else 2)
        if self.mode != Mode.PREDICT:
            result["label"] = pc.greater(x, 1).cast(pa.int64())
            result["weight"] = x.cast(pa.float32())
        return result


class _RepeatRows(_DeriveColumns):
    def transform(self, columns):
        counts = columns["value"].to_numpy()
        indices = pa.array(np.repeat(np.arange(len(counts)), counts))
        return {k: pc.take(v, indices) for k, v in super().transform(columns).items()}


class DatasetPreprocessorTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(make_test_dir())
        path = str(self.root / "data.parquet")
        values = [1, 2, 3, 4]
        table = pa.table({"value": values, "id": values, "unused": values})
        parquet.write_table(table, path)
        self.data = data_pb2.DataConfig(
            dataset_type=data_pb2.ParquetDataset,
            batch_size=2,
            num_workers=0,
            label_fields=["label"],
            sample_weight_fields=["weight"],
        )
        self.data.input_fields.add(input_name="value", input_type=data_pb2.INT64)
        self.plugin = self.data.sample_preprocessor
        self.plugin.class_path = f"{__name__}._DeriveColumns"
        self.plugin.output_columns.extend(["item", "label", "weight"])
        feature = feature_pb2.FeatureConfig()
        feature.raw_feature.feature_name = "item"
        self.features = create_features([feature])
        self.dataset_args = (self.data, self.features, path)

    def _stop_sampler_server(self, sampler):
        server = sampler._server_proc
        if server is not None:
            # The watchdog treats an intentional termination as a server failure.
            sampler._server_watchdog_stop.set()
            server.terminate()
            server.join(timeout=5)
            self.assertFalse(server.is_alive())

    def _check_batches(self, mode, negatives=0):
        loader = create_dataloader(*self.dataset_args, mode=mode)
        if loader.dataset._sampler is not None:
            self.addCleanup(self._stop_sampler_server, loader.dataset._sampler)
        batches = loader.get_iterator()
        if self.data.shuffle:
            self.addCleanup(stop_sample, loader, batches)
        elif loader.num_workers:
            self.addCleanup(batches._shutdown_workers)
        self.assertEqual(loader.dataset._selected_input_names, {"value"})
        seen = []
        for batch in batches:
            if mode == Mode.TRAIN:
                self.assertIn(f"{self.dataset_args[2]}:0", batch.checkpoint_info)
            weights = batch.sample_weights["weight"].tolist()
            labels = batch.labels["label"].tolist()
            items = batch.to_dict()["item.values"].flatten().tolist()
            self.assertEqual(labels, [int(x > 1) for x in weights])
            n = len(weights)
            self.assertEqual(items[:n], [2 * x for x in weights])
            self.assertEqual(len(items), n + negatives)
            self.assertTrue(all(10 <= x < 60 for x in items[n:]))
            seen.extend(weights)
        self.assertCountEqual(seen, [1, 2, 3, 4])

    @parameterized.expand([(False,), (True,)], name_func=parameterized_name_func)
    def test_train(self, shuffle):
        if shuffle:
            self.data.shuffle = True
            self.data.shuffle_mode = "SAMPLE_WINDOW"
            self.data.shuffle_buffer_size = 2
        self._check_batches(Mode.TRAIN)

    @parameterized.expand(
        [("BATCH",), ("SAMPLE_WINDOW",), ("SAMPLE_ROLLING",)],
        name_func=parameterized_name_func,
    )
    def test_batch_transformed_rows(self, shuffle_mode):
        self.data.shuffle = shuffle_mode != "BATCH"
        if self.data.shuffle:
            self.data.num_workers = 2
        self.data.shuffle_mode = shuffle_mode
        self.data.shuffle_buffer_size = 2
        self.plugin.class_path = f"{__name__}._RepeatRows"
        # Three source chunks produce one, zero and four rows.
        parquet.write_table(
            pa.table({"value": [1, 0, 0, 0, 3, 1]}), self.dataset_args[2]
        )
        loader = create_dataloader(*self.dataset_args, mode=Mode.TRAIN)
        for epoch in range(2):
            batches = loader.get_iterator()
            if epoch == 0 and self.data.shuffle:
                self.addCleanup(stop_sample, loader, batches)
            weights = [b.sample_weights["weight"].tolist() for b in batches]
            self.assertCountEqual([len(w) for w in weights], [2, 2, 1])
            self.assertCountEqual(sum(weights, []), [1, 3, 3, 3, 1])

    def test_resume_preserving_preprocessor(self):
        dataset = ParquetDataset(*self.dataset_args, mode=Mode.TRAIN)
        first = next(iter(dataset))
        self.assertEqual(first.checkpoint_info, {f"{self.dataset_args[2]}:0": 1})
        loader = create_dataloader(
            *self.dataset_args, mode=Mode.TRAIN, checkpoint_state=first.checkpoint_info
        )
        (remaining,) = loader.get_iterator()
        self.assertEqual(remaining.sample_weights["weight"].tolist(), [3, 4])

    @parameterized.expand(
        [
            ([1, 0, 1, 0, 1, 1], [1, 1], 3),
            ([2, 1, 1, 1], [2, 2], 1),
            ([0, 0, 1, 1, 1, 1], [1, 1], 3),
        ],
        name_func=parameterized_name_func,
    )
    def test_resume_after_filter_or_expansion(self, values, weights, last_row):
        self.plugin.class_path = f"{__name__}._RepeatRows"
        parquet.write_table(pa.table({"value": values}), self.dataset_args[2])
        dataset = ParquetDataset(*self.dataset_args, mode=Mode.TRAIN)
        first = next(iter(dataset))
        self.assertEqual(first.sample_weights["weight"].tolist(), weights)
        self.assertEqual(first.checkpoint_info, {f"{self.dataset_args[2]}:0": last_row})
        checkpoint_util.save_dataloader_state(str(self.root), first.checkpoint_info)
        state = checkpoint_util.restore_dataloader_state(str(self.root))
        loader = create_dataloader(
            *self.dataset_args, mode=Mode.TRAIN, checkpoint_state=state
        )
        (remaining,) = loader.get_iterator()
        self.assertEqual(remaining.sample_weights["weight"].tolist(), [1, 1])

    def test_same_length_reordering_keeps_source_positions(self):
        dataset = ParquetDataset(*self.dataset_args, mode=Mode.TRAIN)
        result = {
            "item": pa.array([4, 2]),
            "label": pa.array([1, 0]),
            "weight": pa.array([2, 1], pa.float32()),
        }
        with mock.patch.object(_DeriveColumns, "transform", return_value=result):
            first = next(iter(dataset))
        self.assertEqual(first.sample_weights["weight"].tolist(), [2, 1])
        self.assertEqual(first.checkpoint_info, {f"{self.dataset_args[2]}:0": 1})

    def test_drop_remainder_after_transform(self):
        self.data.batch_size = 4
        self.data.drop_remainder = True
        self.plugin.class_path = f"{__name__}._RepeatRows"
        parquet.write_table(
            pa.table({"value": [1, 1, 1, 0, 1, 1]}), self.dataset_args[2]
        )
        (batch,) = ParquetDataset(*self.dataset_args, mode=Mode.TRAIN)
        self.assertEqual(batch.sample_weights["weight"].tolist(), [1] * 4)

    def test_odps_v1_rejects_preprocessor(self):
        self.data.dataset_type = data_pb2.OdpsDatasetV1
        with self.assertRaisesRegex(ValueError, "OdpsDatasetV1.*sample_preprocessor"):
            create_dataloader(*self.dataset_args, mode=Mode.TRAIN)

    def test_generated_cost(self):
        self.data.sample_cost_field = "weight"
        self.data.batch_cost_size = 5
        self.data.batch_size = 4
        batches = ParquetDataset(*self.dataset_args, mode=Mode.TRAIN)
        weights = [b.sample_weights["weight"].tolist() for b in batches]
        self.assertEqual(weights, [[1, 2], [3], [4]])
        self.data.batch_cost_size = 2
        with self.assertRaisesRegex(ValueError, "batch_cost_size"):
            list(ParquetDataset(*self.dataset_args, mode=Mode.TRAIN))

    def test_skip_empty_chunks(self):
        self.data.batch_size = 1
        batches = iter(ParquetDataset(*self.dataset_args, mode=Mode.TRAIN))
        empty = {name: pa.array([], pa.int64()) for name in self.plugin.output_columns}
        kept = {
            "item": pa.array([7]),
            "label": pa.array([1]),
            "weight": pa.array([0.5]),
        }
        with (
            mock.patch.object(
                _DeriveColumns, "transform", side_effect=[empty, empty, kept, empty]
            ),
            mock.patch(
                "tzrec.datasets.preprocessor.sample_preprocessor.logger.warning"
            ) as warning,
        ):
            (batch,) = batches
        self.assertEqual(warning.call_count, 2)
        self.assertEqual(batch.to_dict()["item.values"].flatten().tolist(), [7])
        self.assertEqual(batch.sample_weights["weight"].tolist(), [0.5])

    def test_eval_with_generated_sampler_attribute(self):
        self.data.num_workers = 1
        sampler = self.data.negative_sampler
        items = self.root / "items.tsv"
        rows = "".join(f"{i}\t1\t{i}\n" for i in range(10, 60))
        items.write_text("id:int64\tweight:float\tattrs:string\n" + rows)
        sampler.input_path = str(items)
        sampler.item_id_field = "item"
        sampler.attr_fields.append("item")
        sampler.num_sample = sampler.num_eval_sample = 2
        self._check_batches(Mode.EVAL, negatives=2)

    @parameterized.expand(
        [
            (["id", "item"], ["id", "item"]),
            (["ALL_COLUMNS"], ["value", "id", "unused"]),
            (["ALL_EFFECTIVE_COLUMNS", "id"], ["item", "id"]),
        ],
        name_func=parameterized_name_func,
    )
    def test_predict(self, reserved, expected):
        self.plugin.output_columns[:] = ["item"]
        dataset = ParquetDataset(
            *self.dataset_args, reserved_columns=reserved, mode=Mode.PREDICT
        )
        self.assertIsNone(dataset._reader._preprocessor._plugin)

        def expand(plugin, columns):
            indices = pa.array([1, 0, 1])
            data = {k: pc.take(v, indices) for k, v in columns.items()}
            data["item"] = pc.multiply(data["value"], 2)
            return data

        with mock.patch.object(_DeriveColumns, "transform", expand):
            batches = list(dataset)
        ids = []
        for batch in batches:
            self.assertFalse(batch.labels or batch.sample_weights)
            result = batch.reserves.get().to_pydict()
            self.assertCountEqual(result, expected)
            self.assertEqual(len(result["id"]), 2)
            ids.extend(result["id"])
            items = batch.to_dict()["item.values"].flatten().tolist()
            self.assertEqual(items, [2 * x for x in result["id"]])
        self.assertEqual(ids, [2, 1, 2, 4, 3, 4])

    @parameterized.expand(
        [
            ("value",),
            ("item",),
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_columns(self, name):
        self.plugin.output_columns.append(name)
        with self.assertRaisesRegex(ValueError, name):
            ParquetDataset(*self.dataset_args)

    def test_lazy_reuse_and_passthrough(self):
        runner = PreprocessorRunner(self.plugin, Mode.TRAIN, {"other"})
        source = {"value": pa.array([1, None]), "other": pa.array(["a", "b"])}
        self.assertIsNone(runner._plugin)
        result = runner.apply(source)
        plugin = runner._plugin
        self.assertIsNone(plugin.config)
        self.assertIs(plugin.inputs["value"], source["value"])
        with self.assertRaises(TypeError):
            plugin.inputs["value"] = source["other"]
        self.assertIs(result["other"], source["other"])
        self.assertEqual(result["item"].to_pylist(), [2, None])
        self.assertIsNone(runner.apply({k: v.slice(0, 0) for k, v in source.items()}))
        self.assertIs(plugin, runner._plugin)

    def test_filter_without_new_columns(self):
        self.plugin.ClearField("output_columns")
        runner = PreprocessorRunner(self.plugin, Mode.TRAIN, {"id"})
        source = {"value": pa.array([0, 1]), "id": pa.array([1, 2])}
        with mock.patch.object(
            _DeriveColumns, "transform", return_value={"id": pa.array([20])}
        ):
            result = runner.apply(source)
        self.assertEqual(result, {"id": pa.array([20])})

    @parameterized.expand(
        [
            (None, TypeError),
            ({}, ValueError),
            ({"other": pa.array([1])}, ValueError),
            ({"item": [1]}, TypeError),
            ({"item": pa.array([1, 2]), "other": pa.array([1])}, ValueError),
            ({"item": pa.array([1.0])}, TypeError),
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_result(self, result, error):
        self.plugin.output_columns[:] = ["item"]
        runner = PreprocessorRunner(self.plugin, Mode.PREDICT, set())
        batch = {"value": pa.array([1])}
        runner.apply(batch)
        with mock.patch.object(_DeriveColumns, "transform", return_value=result):
            with self.assertRaises(error):
                runner.apply(batch)
        self.assertNotIn("item", batch)

    def test_plugin_error_context(self):
        self.plugin.class_path = "builtins.dict"
        dataset = ParquetDataset(*self.dataset_args, mode=Mode.TRAIN)
        with self.assertRaisesRegex(RuntimeError, "builtins.dict.*TRAIN.*worker="):
            next(iter(dataset))

    @parameterized.expand([("config",), ("json",)], name_func=parameterized_name_func)
    def test_external_config(self, ext):
        module = f"scale_{ext}"
        proto = self.root / f"{module}.proto"
        proto.write_text(
            f'syntax = "proto2"; package {module};\n'
            "message Scale { optional int64 factor = 1; }"
        )
        args = ["protoc", f"-I{self.root}", f"--python_out={self.root}", str(proto)]
        self.assertEqual(protoc.main(args), 0)
        (self.root / f"{module}.py").write_text(
            f"import {module}_pb2\nfrom {__name__} import _DeriveColumns"
        )
        path = self.root / f"pipeline.{ext}"
        cls = f"{module}._DeriveColumns"
        url = f"type.googleapis.com/{module}.Scale"
        if ext == "json":
            text = """{"dataConfig":{"samplePreprocessor":{
              "classPath":"%s", "outputColumns":["item"],
              "config":{"@type":"%s", "factor":3}}}}"""
        else:
            text = """data_config { sample_preprocessor {
              class_path: "%s" output_columns: "item" config { [%s] { factor: 3 } }
            } }"""
        path.write_text(text % (cls, url))
        with mock.patch.object(sys, "path", [str(self.root), *sys.path]):
            plugin = load_pipeline_config(str(path)).data_config.sample_preprocessor
            runner = PreprocessorRunner(plugin, Mode.PREDICT, set())
            result = runner.apply({"value": pa.array([2])})
            self.assertEqual(result["item"].to_pylist(), [6])

    @mock.patch("tzrec.datasets.sampler.gl.Graph")
    def test_tdm_generated_item_id(self, graph):
        sampler = self.data.tdm_sampler
        sampler.item_id_field = "item"
        sampler.attr_fields.append("value")
        sampler.layer_num_sample.extend([0, 1, 1])
        dataset = ParquetDataset(*self.dataset_args, mode=Mode.TRAIN)
        dataset.launch_sampler_cluster(
            cluster={"server": "localhost", "client_count": 1}
        )
        with mock.patch.object(dataset._sampler, "get") as get:
            get.return_value = ({"item": pa.array([3, 5])}, {"item": pa.array([7, 9])})
            result = next(iter(dataset))
        self.assertNotIn(CKPT_SOURCE_ID, dataset._reader._preprocessor._plugin.inputs)
        self.assertNotIn(CKPT_ROW_IDX, dataset._reader._preprocessor._plugin.inputs)
        self.assertEqual(result.checkpoint_info, {f"{self.dataset_args[2]}:0": 1})
        self.assertEqual(dataset._sampler._attr_types[1], pa.int64())
        items = result.to_dict()["item.values"].flatten().tolist()
        self.assertEqual(items, [2, 4, 3, 5, 7, 9])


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
            ["scalar_label", pa.array([1], type=pa.int64()), "list<int> column"],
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


class PromptTokenValidationTest(unittest.TestCase):
    """Pre-tokenized prompt slots are bounded by the collator."""

    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.compiled_prompt, self.features = create_genrec_test_prompt(
            self.test_dir,
            feature_configs=[
                feature_pb2.FeatureConfig(
                    sequence_id_feature=feature_pb2.IdFeature(
                        feature_name="prompt_ids",
                        expression="user:prompt_ids",
                        sequence_length=8,
                    )
                )
            ],
            prompt="History : {{prompt_ids}} . Predict :",
            slots=[
                PromptSlot(
                    name="prompt_ids",
                    feature_names=["prompt_ids"],
                    input_type="TOKEN_IDS",
                )
            ],
        )

    def _dataset(self, batch_size: int, mode: Mode = Mode.TRAIN) -> _TestDataset:
        return _TestDataset(
            data_config=data_pb2.DataConfig(
                batch_size=batch_size,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=data_pb2.FgMode.FG_NONE,
                label_fields=["answer"] if mode != Mode.PREDICT else [],
            ),
            features=self.features,
            input_path="",
            input_fields=[],
            mode=mode,
            compiled_prompt=self.compiled_prompt,
        )

    def _build_batch(self, prompt_ids: pa.Array, mode: Mode = Mode.TRAIN):
        input_data = {"prompt_ids": prompt_ids}
        if mode != Mode.PREDICT:
            input_data["answer"] = pa.array(
                [GENREC_ANSWER_CODES] * len(prompt_ids), type=pa.list_(pa.int64())
            )
        return self._dataset(len(prompt_ids), mode)._build_batch(input_data)

    def test_pre_tokenized_ids_pass_through_unshifted(self) -> None:
        batch = self._build_batch(
            pa.array([[0, 5, 10, 17], [1]], type=pa.list_(pa.int64()))
        )
        ids = batch.additional_infos[INPUT_IDS].tolist()
        ends = batch.additional_infos[CU_SEQLENS].tolist()[1:]
        prefix = self.compiled_prompt.prompt_plan.static_prefix_len
        # SID atoms and base word ids are both content and untouched
        self.assertEqual(ids[prefix : prefix + 4], [0, 5, 10, 17])
        self.assertEqual(ids[ends[0] + prefix], 1)

    @parameterized.expand(
        [
            [
                "over_ceiling",
                pa.array([[1, 2, 3, 4, 5, 6, 7, 8, 9]], type=pa.list_(pa.int64())),
                "sequence_length is 8",
            ],
            [
                "negative_id",
                pa.array([[-1]], type=pa.list_(pa.int64())),
                "outside the content vocabulary",
            ],
            # content_vocab_size is 6 base words + 12 SID atoms
            [
                "padding_id",
                pa.array([[18]], type=pa.list_(pa.int64())),
                "outside the content vocabulary",
            ],
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_prompt_tokens_are_rejected(
        self, _name: str, prompt_ids: pa.Array, error: str
    ) -> None:
        with self.assertRaisesRegex(ValueError, error):
            self._build_batch(prompt_ids)

    def test_predict_validates_prompt_tokens_without_a_response(self) -> None:
        batch = self._build_batch(
            pa.array([[3, 4]], type=pa.list_(pa.int64())), mode=Mode.PREDICT
        )
        self.assertGreater(batch.additional_infos[INPUT_IDS].numel(), 0)
        with self.assertRaisesRegex(ValueError, "sequence_length is 8"):
            self._build_batch(
                pa.array([[1] * 9], type=pa.list_(pa.int64())), mode=Mode.PREDICT
            )


class MixedTaskFeatureResponseTest(unittest.TestCase):
    """One FG_DAG template assembles five CPT tasks without extra tokenization."""

    _WORDS = [
        "History",
        "Profile",
        "Predict",
        ":",
        ".",
        "Histor0",
        "<unk>",
        "<|im_end|>",
    ]

    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.tok_path = create_genrec_test_tokenizer(
            os.path.join(self.test_dir, "tok.json"), self._WORDS
        )

        def _tokenize(name: str) -> feature_pb2.FeatureConfig:
            return feature_pb2.FeatureConfig(
                tokenize_feature=feature_pb2.TokenizeFeature(
                    feature_name=name,
                    expression=f"user:{name}",
                    tokens_as_sequence=True,
                    sequence_length=8,
                    vocab_file=self.tok_path,
                )
            )

        self.features = create_features(
            [
                _tokenize("prefix_text"),
                feature_pb2.FeatureConfig(
                    sequence_feature=feature_pb2.SequenceFeature(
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
                                    num_buckets=12,
                                )
                            )
                        ],
                    )
                ),
                _tokenize("suffix_text"),
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="answer_sid",
                        expression="user:answer_sid",
                        separator=",",
                        value_dim=3,
                        num_buckets=12,
                    )
                ),
                _tokenize("answer_text"),
            ],
            fg_mode=data_pb2.FgMode.FG_DAG,
        )
        prompt_config = PromptConfig(
            tokenizer_path=self.tok_path,
            prompt="{{prefix_text}}{{hist__sid}}{{suffix_text}}",
            response="{{answer_sid}}{{answer_text}}",
        )
        prompt_config.sid_space.codebook.extend([4, 4, 4])
        self.compiled_prompt = compile_prompt(prompt_config, self.features, [])

    def _rows(self) -> Dict[str, pa.Array]:
        a, b, c = [1, 6, 11], [2, 7, 8], [0, 4, 10]
        return {
            "prefix_text": pa.array(
                ["Predict History", "", "Predict", "", "History ."],
                type=pa.string(),
            ),
            "hist__sid_codes": pa.array(
                [[], [[*a], [*b]], [[*a], [*b]], [[*a], [*b]], []],
                type=pa.list_(pa.list_(pa.int64())),
            ),
            "suffix_text": pa.array(
                ["", "", "History :", "Predict :", "Predict :"], type=pa.string()
            ),
            "answer_sid": pa.array([a, [], b, [], c], type=pa.list_(pa.int64())),
            "answer_text": pa.array(
                ["", "History", "", "History .", ""], type=pa.string()
            ),
        }

    def _build_batch(self, rows: Dict[str, pa.Array]) -> Any:
        dataset = _TestDataset(
            data_config=data_pb2.DataConfig(
                batch_size=len(rows["prefix_text"]),
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=data_pb2.FgMode.FG_DAG,
                label_fields=[],
            ),
            features=self.features,
            input_path="",
            input_fields=[],
            mode=Mode.TRAIN,
            compiled_prompt=self.compiled_prompt,
        )
        return dataset._build_batch(rows)

    def test_five_tasks_assemble_in_one_batch(self) -> None:
        batch = self._build_batch(self._rows())
        self.assertEqual(
            batch.additional_infos[RESPONSE_LENGTHS].tolist(), [3, 1, 3, 2, 3]
        )
        base = self.compiled_prompt.sid_space.base_vocab_size
        ids = batch.additional_infos[INPUT_IDS]
        ends = batch.additional_infos[CU_SEQLENS].tolist()[1:]
        lengths = batch.additional_infos[RESPONSE_LENGTHS].tolist()
        tails = [ids[end - n : end].tolist() for end, n in zip(ends, lengths)]
        self.assertEqual(
            tails,
            [
                [base + 1, base + 6, base + 11],
                [0],
                [base + 2, base + 7, base + 8],
                [0, 4],
                [base, base + 4, base + 10],
            ],
        )

    def test_response_rejects_an_incomplete_sid(self) -> None:
        rows = self._rows()
        rows["answer_sid"] = pa.array(
            [[1, 6], [], [2, 7, 8], [], [0, 4, 10]], type=pa.list_(pa.int64())
        )
        with self.assertRaisesRegex(ValueError, "multiple of 3 levels"):
            self._build_batch(rows)


if __name__ == "__main__":
    unittest.main()
