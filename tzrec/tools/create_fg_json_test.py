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

import runpy
import unittest
from unittest.mock import patch

from tzrec.protos.pipeline_pb2 import EasyRecConfig


class CreateFgJsonTest(unittest.TestCase):
    def test_debug_skips_training_buffers(self):
        config = EasyRecConfig()
        config.data_config.sparse_id_buffer_size_mib = 64
        with (
            patch("sys.argv", ["create_fg_json", "--debug"]),
            patch("tzrec.utils.config_util.load_pipeline_config", return_value=config),
            patch("tzrec.main._create_features", return_value=[]),
            patch("tzrec.main.create_dataloader") as loader,
            patch("tzrec.features.feature.create_fg_json", return_value={}),
        ):
            loader.return_value.get_iterator.return_value = iter([None])
            runpy.run_module("tzrec.tools.create_fg_json", run_name="__main__")
        loader.assert_called_once()
        self.assertEqual(loader.call_args.args[0].sparse_id_buffer_size_mib, 0)
