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

import sys
import unittest
from pathlib import Path
from unittest import mock

import pyarrow as pa
import pyarrow.compute as pc
from google.protobuf.wrappers_pb2 import Int64Value
from grpc_tools import protoc
from parameterized import parameterized

from tzrec.constant import Mode
from tzrec.datasets.sample_preprocessor import (
    BaseSamplePreprocessor,
    PreprocessorRunner,
)
from tzrec.protos import data_pb2
from tzrec.utils.config_util import load_pipeline_config
from tzrec.utils.test_util import make_test_dir, parameterized_name_func


class OffsetPlugin(BaseSamplePreprocessor):
    def transform(self, columns):
        if tuple(columns) != ("value",):
            raise RuntimeError("unexpected input")
        return {"offset": pc.add(columns["value"], self.config.value)}


class PreprocessorRunnerTest(unittest.TestCase):
    def setUp(self):
        config = data_pb2.SamplePreprocessor(
            class_path=f"{__name__}.OffsetPlugin",
            input_columns=["value"],
            output_columns=["offset"],
        )
        config.config.Pack(Int64Value(value=2))
        self.runner = PreprocessorRunner(config, Mode.TRAIN, config.input_columns)
        self.batch = {
            "value": pa.array([0, 1, None, 3]).slice(1, 2),
            "other": pa.array(["a", "b"]),
        }

    def test_lazy_reuse_and_passthrough(self):
        self.assertIsNone(self.runner._plugin)
        merged = self.runner.apply(self.batch)
        plugin = self.runner._plugin
        self.assertIs(plugin.mode, Mode.TRAIN)
        self.assertIsInstance(plugin.config, Int64Value)
        self.assertEqual(merged["offset"].to_pylist(), [3, None])
        self.assertNotIn("offset", self.batch)
        for name, array in self.batch.items():
            self.assertIs(merged[name], array)
        for size in (1, 0):
            batch = {k: v.slice(0, size) for k, v in self.batch.items()}
            self.assertEqual(len(self.runner.apply(batch)["offset"]), size)
            self.assertIs(self.runner._plugin, plugin)

    def test_without_config(self):
        config = data_pb2.SamplePreprocessor(class_path=f"{__name__}.OffsetPlugin")
        runner = PreprocessorRunner(config, Mode.EVAL, ["value"])
        self.assertIsNone(runner._get_plugin().config)

    @parameterized.expand([("config",), ("json",)], name_func=parameterized_name_func)
    def test_load_external_config(self, extension):
        root = Path(make_test_dir())
        module = f"offset_{extension}"
        proto = root / f"{module}.proto"
        proto.write_text(
            f'syntax = "proto2"; package {module};\n'
            "message OffsetConfig { optional int64 value = 1; }\n"
        )
        self.assertEqual(
            protoc.main(["protoc", f"-I{root}", f"--python_out={root}", str(proto)]), 0
        )
        (root / f"{module}.py").write_text(
            f"import {module}_pb2\nfrom {__name__} import OffsetPlugin\n"
        )
        path = root / f"pipeline.{extension}"
        type_url = f"type.googleapis.com/{module}.OffsetConfig"
        if extension == "json":
            path.write_text(
                '{"dataConfig":{"samplePreprocessor":{'
                f'"classPath":"{module}.OffsetPlugin","outputColumns":["offset"],'
                f'"config":{{"@type":"{type_url}","value":"7"}}'
                "}}}"
            )
        else:
            path.write_text(
                "data_config { sample_preprocessor { "
                f'class_path: "{module}.OffsetPlugin" output_columns: "offset" '
                f"config {{ [{type_url}] {{ value: 7 }} }} "
                "} }"
            )
        with mock.patch.object(sys, "path", [str(root), *sys.path]):
            config = load_pipeline_config(str(path)).data_config.sample_preprocessor
            runner = PreprocessorRunner(config, Mode.TRAIN, ["value"])
            self.assertEqual(runner.apply(self.batch)["offset"].to_pylist(), [8, None])

    def test_inputs_are_read_only(self):
        with mock.patch.object(OffsetPlugin, "transform") as transform:
            transform.return_value = {"offset": self.batch["value"]}
            self.runner.apply(self.batch)
            view = transform.call_args.args[0]
            self.assertIs(view["value"], self.batch["value"])
            with self.assertRaises(TypeError):
                view["value"] = self.batch["other"]

    @parameterized.expand(
        [
            ("not_dict", None, TypeError),
            ("missing", {}, ValueError),
            ("extra", {"offset": pa.array([1, 2]), "other": pa.array([])}, ValueError),
            ("not_array", {"offset": [1, 2]}, TypeError),
            ("row_count", {"offset": pa.array([1])}, ValueError),
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_result(self, name, result, error):
        with mock.patch.object(OffsetPlugin, "transform", return_value=result):
            with self.assertRaises(error):
                self.runner.apply(self.batch)
        self.assertNotIn("offset", self.batch)

    def test_type_drift(self):
        self.runner.apply(self.batch)
        with mock.patch.object(
            OffsetPlugin, "transform", return_value={"offset": pa.array([1.0, 2.0])}
        ):
            with self.assertRaisesRegex(TypeError, "offset"):
                self.runner.apply(self.batch)

    def test_invalid_plugin(self):
        self.runner.class_path = "builtins.dict"
        with self.assertRaisesRegex(TypeError, "BaseSamplePreprocessor"):
            self.runner.apply(self.batch)


if __name__ == "__main__":
    unittest.main()
