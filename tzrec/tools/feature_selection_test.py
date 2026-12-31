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

import os
import shutil
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from parameterized import parameterized
from torch import nn
from torch.distributed.checkpoint import save

from tzrec.modules.variational_dropout import VariationalDropout
from tzrec.protos import model_pb2
from tzrec.tools import feature_selection
from tzrec.utils import config_util
from tzrec.utils.test_util import make_test_dir, parameterized_name_func


class FeatureSelectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config_path = (
            "tzrec/tests/configs/dbmtl_has_sequence_variational_dropout_mock.config"
        )
        self.test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, self.test_dir)
        self.checkpoint = os.path.join(self.test_dir, "model.ckpt-7", "model")
        self.output_dir = os.path.join(self.test_dir, "output")
        self.output_config = os.path.join(
            self.output_dir, os.path.basename(self.config_path)
        )
        process_group = patch.object(feature_selection, "init_process_group")
        process_group.start()
        self.addCleanup(process_group.stop)

    @parameterized.expand([[True], [False]], name_func=parameterized_name_func)
    def test_standard_group(self, analysis_only) -> None:
        config = config_util.load_pipeline_config(self.config_path)
        config.model_config.feature_groups.add(
            group_name="single", group_type=model_pb2.DEEP, feature_names=["id_4"]
        )
        config.model_config.feature_groups.add(
            group_name="history",
            group_type=model_pb2.JAGGED_SEQUENCE,
            feature_names=["click_50_seq__id_2", "click_50_seq__id_3"],
        )
        config.model_dir = self.test_dir
        config_path = os.path.join(self.test_dir, os.path.basename(self.config_path))
        config_util.save_message(config, config_path)
        logits = torch.arange(10, dtype=torch.float32)
        save(
            {"model.group_variational_dropouts.deep.feature_p": logits},
            checkpoint_id=self.checkpoint,
        )
        fs = feature_selection.VariationalDropoutFS(
            config_path,
            None,
            self.output_dir,
            topk=1,
            analysis_only=analysis_only,
        )
        fs.process()
        report = pd.read_csv(
            os.path.join(self.output_dir, "feature_dropout_ratio_deep.csv")
        )
        self.assertEqual(report.columns.tolist(), ["feature_name", "mean_drop_p"])
        self.assertEqual(report.iloc[0].feature_name, "id_1")
        self.assertEqual(report.iloc[0].mean_drop_p, 0.5)
        self.assertEqual(len(report), 10)
        if analysis_only:
            self.assertFalse(os.path.exists(self.output_config))
        else:
            config = config_util.load_pipeline_config(self.output_config)
            self.assertEqual(
                list(config.model_config.feature_groups[0].feature_names), ["id_1"]
            )
            self.assertFalse(config.model_config.HasField("variational_dropout"))
            retained = {f.id_feature.feature_name for f in config.feature_configs}
            self.assertIn("id_4", retained)
            self.assertNotIn("id_5", retained)

    @parameterized.expand(
        [("history", False), ("deep", False), ("history", True)],
        name_func=parameterized_name_func,
    )
    def test_custom_modules(self, group_name, duplicate) -> None:
        config = config_util.load_pipeline_config(self.config_path)
        model = nn.Module()
        model.features = feature_selection._create_features(
            list(config.feature_configs), config.data_config
        )
        model.left = VariationalDropout({"a": 2, "b": 3}, group_name)
        state = {"model.left.feature_p": torch.tensor([1.0, 0.0])}
        if duplicate:
            model.right = VariationalDropout({"a": 4}, group_name)
            state["model.right.feature_p"] = torch.tensor([0.0])
        save(state, checkpoint_id=self.checkpoint)
        fs = feature_selection.VariationalDropoutFS(
            self.config_path, self.test_dir, self.output_dir, topk=1
        )
        with patch.object(feature_selection, "_create_model", return_value=model):
            fs.process()
        self.assertFalse(os.path.exists(self.output_config))
        report = pd.read_csv(os.path.join(self.output_dir, "feature_importance.csv"))
        if not duplicate:
            self.assertEqual(report.module_name.tolist(), ["model.left"] * 2)
            self.assertEqual(report.group_name.tolist(), [group_name] * 2)
            self.assertEqual(report.feature_name.tolist(), ["b", "a"])
            group_report = os.path.join(
                self.output_dir, f"feature_dropout_ratio_{group_name}.csv"
            )
            group_features = pd.read_csv(group_report).feature_name.tolist()
            self.assertEqual(group_features, ["b", "a"])
            return
        self.assertEqual(
            report.module_name.tolist(), ["model.left", "model.right", "model.left"]
        )
        self.assertEqual(report.group_name.tolist(), [group_name] * 3)
        self.assertEqual(report.feature_name.tolist(), ["b", "a", "a"])
        self.assertEqual(report.feature_dim.tolist(), [3, 4, 2])
        self.assertEqual(report.group_rank.tolist(), [1, 1, 2])
        self.assertEqual(report.global_rank.tolist(), [1, 1, 3])
        for path in ["model.left", "model.right"]:
            self.assertTrue(
                os.path.exists(
                    os.path.join(self.output_dir, f"feature_dropout_ratio_{path}.csv")
                )
            )


if __name__ == "__main__":
    unittest.main()
