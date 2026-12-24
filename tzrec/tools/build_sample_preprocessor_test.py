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

import importlib
import os
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

import pyarrow as pa

from tzrec.tools.build_sample_preprocessor import build
from tzrec.utils.test_util import make_test_dir


class BuildSamplePreprocessorTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "A C++17 compiler is required")
    @mock.patch.dict(os.environ, {"CXX": "env c++"})
    def test_build_and_run(self):
        root = Path(make_test_dir())
        self.addCleanup(shutil.rmtree, root)
        source = root / "rename.cc"
        source.write_text(
            """#include <tzrec/datasets/preprocessor/sample_preprocessor.h>
#ifndef NDEBUG
#error Expected a release build
#endif
arrow::Status Transform(const tzrec::Columns& input, std::string source,
                        std::string target, tzrec::Columns& output) {
  output[target] = input.at(source);
  return arrow::Status::OK();
}
"""
        )
        name = "_test_rename_columns"
        build(source, name)
        with mock.patch.object(sys, "path", [str(root), *sys.path]):
            extension = importlib.import_module(name)
        self.addCleanup(sys.modules.pop, name, None)

        values = pa.array([1, None, 3])
        result = extension.transform({"x": values}, "x", "y")
        self.assertTrue(result["y"].equals(values))
        self.assertEqual(result["y"].buffers()[1].address, values.buffers()[1].address)
