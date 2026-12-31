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
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pyarrow as pa
import requests
import torch.multiprocessing as mp
from odps import ODPS
from odps.apis.storage_api import SessionRequest, SessionStatus
from odps.errors import ODPSError
from parameterized import param, parameterized
from torch import distributed as dist
from torch.utils.data import DataLoader

from tzrec.constant import Mode
from tzrec.datasets import odps_dataset
from tzrec.datasets.dataset import BaseReader, create_dataloader
from tzrec.datasets.odps_dataset import OdpsDataset, OdpsWriter, _create_odps_account
from tzrec.datasets.preprocessor.sample_preprocessor import BaseSamplePreprocessor
from tzrec.datasets.utils import CKPT_ROW_IDX, CKPT_SOURCE_ID, calc_remaining_intervals
from tzrec.features.feature import FgMode, create_features
from tzrec.protos import data_pb2, feature_pb2, sampler_pb2
from tzrec.protos.train_pb2 import PartitionCheckpoint
from tzrec.tests import utils
from tzrec.utils import test_util
from tzrec.utils.checkpoint_util import update_dataloder_state
from tzrec.utils.misc_util import get_free_port, random_name
from tzrec.utils.test_util import ci_resources


def _odps_test_configured(*, with_schema: bool = False) -> bool:
    """Check whether credentials and a project are configured for an ODPS test."""
    config_file = os.environ.get("ODPS_CONFIG_FILE_PATH")
    if config_file and not with_schema:
        return True

    project_var = (
        "CI_ODPS_SCHEMA_PROJECT_NAME" if with_schema else "CI_ODPS_PROJECT_NAME"
    )
    return bool(
        os.environ.get(project_var)
        and (
            config_file
            or os.environ.get("ALIBABA_CLOUD_ECS_METADATA")
            or os.environ.get("ALIBABA_CLOUD_CREDENTIALS_URI")
        )
    )


# Spawn ODPS workers so they cannot inherit the parent SDK connection pool.
def _reader_worker(rank, port, world_size, path, quota, feature_cfgs, queue):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo")
    try:
        dataset = OdpsDataset(
            data_config=data_pb2.DataConfig(
                batch_size=8196,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=FgMode.FG_DAG,
                label_fields=["label"],
                is_orderby_partition=True,
                odps_data_quota_name=quota,
                num_workers=2,
            ),
            features=create_features(feature_cfgs, fg_mode=FgMode.FG_DAG),
            input_path=path,
        )
        reader = dataset._reader
        session_ids = [x.session_id for x in list(reader._input_to_sess.values())[0]]
        queue.put(
            (
                rank,
                session_ids,
                [reader._sess_row_counts[x] for x in session_ids],
            )
        )
    finally:
        dist.destroy_process_group()


class _PartitionLabel(BaseSamplePreprocessor):
    def transform(self, columns):
        return {"id": columns["id"], "label": columns["dt"].cast(pa.int64())}


@ci_resources(split="case", timeout=600)
class OdpsDatasetTest(unittest.TestCase):
    def setUp(self):
        self.o = None
        self.test_project = os.environ.get("CI_ODPS_PROJECT_NAME", None)
        self.test_schema_project = os.environ.get("CI_ODPS_SCHEMA_PROJECT_NAME", None)
        self.test_quota = os.environ.get("ODPS_DATA_QUOTA_NAME", "")
        if "ODPS_CONFIG_FILE_PATH" in os.environ:
            with open(os.environ["ODPS_CONFIG_FILE_PATH"], "r") as f:
                for line in f.readlines():
                    values = line.split("=", 1)
                    if len(values) == 2 and values[0] == "project_name":
                        self.test_project = values[1].strip()
        self.test_suffix = random_name()

    def tearDown(self):
        if self.o is not None:
            self.o.delete_table(f"test_odps_dataset_{self.test_suffix}", if_exists=True)
            self.o.delete_table(f"test_odps_sampler_{self.test_suffix}", if_exists=True)
        self.o = None
        os.environ.pop("USE_HASH_NODE_ID", None)

    def _create_test_table_and_feature_cfgs(self, has_lookup=True):
        self.o.delete_table(f"test_odps_dataset_{self.test_suffix}", if_exists=True)
        t = self.o.create_table(
            f"test_odps_dataset_{self.test_suffix}",
            (
                "unused string, id_a string, tag_b string, raw_c bigint, raw_d double, "
                "raw_e int, raw_f float, raw_g array<float>, map_h map<string,bigint>, "
                "label bigint",
                "dt string",
            ),
            if_not_exists=True,
            hints={"odps.sql.type.system.odps2": "true"},
        )
        for dt in ["20240319", "20240320"]:
            with t.open_writer(partition=f"dt={dt}", create_partition=True) as writer:
                writer.write(
                    [
                        [
                            "unused",
                            "1",
                            "\x1d".join(["2\x1d3"] * 10000),
                            4,
                            5.0,
                            3,
                            4.0,
                            [1.0, 2.0, 3.0],
                            {"1": 1, "2": 2},
                            0,
                        ]
                    ]
                    * 10000
                )
        feature_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="id_a", expression="item:id_a", num_buckets=100000
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="tag_b", expression="user:tag_b", num_buckets=10
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="raw_c", expression="item:raw_c"
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="raw_d", expression="item:raw_d"
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="raw_e", expression="user:raw_e"
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="raw_f", expression="user:raw_f"
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="raw_g", expression="user:raw_g", value_dim=3
                ),
            ),
        ]
        if has_lookup:
            feature_cfgs.append(
                feature_pb2.FeatureConfig(
                    lookup_feature=feature_pb2.LookupFeature(
                        feature_name="lookup_h", map="user:map_h", key="item:id_a"
                    ),
                )
            )
        return feature_cfgs

    def _test_odps_dataset(self, is_orderby_partition=False, schema=None):
        account, odps_endpoint = _create_odps_account()
        project = self.test_project
        tb_prefix = ""
        if schema is not None:
            project = self.test_schema_project
            tb_prefix = f"{schema}."
        self.o = ODPS(
            account=account, project=project, endpoint=odps_endpoint, schema=schema
        )
        feature_cfgs = self._create_test_table_and_feature_cfgs()
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)

        dataset = OdpsDataset(
            data_config=data_pb2.DataConfig(
                batch_size=8196,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=FgMode.FG_DAG,
                label_fields=["label"],
                is_orderby_partition=is_orderby_partition,
                odps_data_quota_name=self.test_quota,
            ),
            features=features,
            input_path=f"odps://{project}/tables/{tb_prefix}test_odps_dataset_{self.test_suffix}/dt=20240319&dt=20240320",
        )
        self.assertEqual(len(dataset.input_fields), 9)
        self.assertEqual(
            len(list(dataset._reader._input_to_sess.values())[0]),
            2 if is_orderby_partition else 1,
        )
        if is_orderby_partition:
            with self.assertLogs("tzrec", level="INFO") as logs:
                next(iter(dataset))
            self.assertIn(
                f"Reading test_odps_dataset_{self.test_suffix}/dt=20240319 (1/2)",
                "\n".join(logs.output),
            )
        dataloader = DataLoader(
            dataset=dataset,
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator = iter(dataloader)
        for _ in range(2):
            data = next(iterator)
            data_dict = data.to_dict()
            self.assertEqual(
                sorted(data_dict.keys()),
                [
                    "id_a.lengths",
                    "id_a.values",
                    "label",
                    "lookup_h.values",
                    "raw_c.values",
                    "raw_d.values",
                    "raw_e.values",
                    "raw_f.values",
                    "raw_g.values",
                    "tag_b.lengths",
                    "tag_b.values",
                ],
            )
            self.assertEqual(len(data_dict["id_a.lengths"]), 8196)

    @unittest.skipUnless(_odps_test_configured(), "odps config not found")
    def test_partition_column_for_preprocessor(self):
        account, endpoint = _create_odps_account()
        self.o = ODPS(account=account, project=self.test_project, endpoint=endpoint)
        name = f"test_odps_dataset_{self.test_suffix}"
        table = self.o.create_table(name, ("id bigint", "dt string"))
        for item, dt in [(1, "20240319"), (2, "20240320")]:
            with table.open_writer(partition=f"dt={dt}", create_partition=True) as w:
                w.write([[item]])

        config = data_pb2.DataConfig(
            dataset_type=data_pb2.OdpsDataset,
            batch_size=2,
            label_fields=["label"],
            odps_data_quota_name=self.test_quota,
            is_orderby_partition=False,
        )
        config.input_fields.add(input_name="dt", input_type=data_pb2.STRING)
        config.sample_preprocessor.class_path = f"{__name__}._PartitionLabel"
        config.sample_preprocessor.output_columns.append("label")
        feature = feature_pb2.FeatureConfig()
        feature.raw_feature.feature_name = "id"
        dataset = OdpsDataset(
            config,
            create_features([feature]),
            f"odps://{self.test_project}/tables/{name}/dt=20240319&dt=20240320",
            auto_keep_alive=False,
        )
        self.assertEqual([f.name for f in dataset.input_fields], ["id", "dt"])
        batch = next(dataset._reader.to_batches())
        self.assertCountEqual(
            zip(batch["id"].to_pylist(), batch["label"].to_pylist()),
            [(1, 20240319), (2, 20240320)],
        )

    @unittest.skipUnless(_odps_test_configured(), "odps config not found")
    def test_odps_dataset_sample_shuffle_epochs(self):
        account, odps_endpoint = _create_odps_account()
        self.o = ODPS(
            account=account, project=self.test_project, endpoint=odps_endpoint
        )
        feature_cfgs = self._create_test_table_and_feature_cfgs()
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        cfg = utils.sample_data_config(
            data_pb2.DatasetType.OdpsDataset,
            "SAMPLE_ROLLING",
            num_workers=2,
            batch_size=1024,
            fg_mode=FgMode.FG_DAG,
            odps_data_quota_name=self.test_quota,
        )
        path = (
            f"odps://{self.test_project}/tables/"
            f"test_odps_dataset_{self.test_suffix}/dt=20240319&dt=20240320"
        )
        dataloader = create_dataloader(cfg, features, path, mode=Mode.TRAIN)
        iterator = None
        state = {}
        checkpoint_state = {}
        try:
            iterator = dataloader.get_iterator()
            sizes = []
            for batch in iterator:
                sizes.append(len(batch.labels["label"]))
                self.assertIsNotNone(batch.checkpoint_info)
                update_dataloder_state(state, batch.checkpoint_info)
                if len(sizes) == 2:
                    checkpoint_state = state.copy()
            self.assertEqual(sorted(sizes), [544] + [1024] * 19)
            self.assertTrue(state)
        finally:
            utils.stop_sample(dataloader, iterator)

        self.assertTrue(checkpoint_state)
        prefixes = {key.rsplit(":", 1)[0] for key in state}
        self.assertEqual(len(prefixes), 1)
        prefix = prefixes.pop()
        remaining = calc_remaining_intervals(checkpoint_state, prefix, 20000)
        remaining_rows = sum(end - begin for begin, end in remaining)
        self.assertGreater(remaining_rows, 0)
        self.assertLess(remaining_rows, 20000)
        dataloader = create_dataloader(
            cfg, features, path, mode=Mode.TRAIN, checkpoint_state=checkpoint_state
        )
        iterator = None
        try:
            iterator = dataloader.get_iterator()
            resumed_sizes, _, resumed_state = utils.drain_sample(iterator)
            self.assertEqual(sum(resumed_sizes), remaining_rows)
            self.assertTrue(resumed_state)
            for key in resumed_state:
                self.assertTrue(key.startswith(prefix + ":"))
                start = int(key.rsplit(":", 1)[1])
                self.assertTrue(
                    any(begin <= start < end for begin, end in remaining),
                    f"resumed read at {key} is outside {remaining}",
                )

            # the next pass ignores the consumed checkpoint and reads it all
            iterator = dataloader.get_iterator()
            sizes, _, _ = utils.drain_sample(iterator)
            self.assertEqual(sorted(sizes), [544] + [1024] * 19)
        finally:
            utils.stop_sample(dataloader, iterator)

    @parameterized.expand([[False], [True]])
    @unittest.skipUnless(_odps_test_configured(), "odps config not found")
    def test_odps_dataset(self, is_orderby_partition=False):
        self._test_odps_dataset(is_orderby_partition=is_orderby_partition)

    @unittest.skipUnless(
        _odps_test_configured(with_schema=True), "schema odps project not found"
    )
    def test_odps_dataset_has_schema(self):
        self._test_odps_dataset(is_orderby_partition=False, schema="rec")

    @unittest.skipUnless(_odps_test_configured(), "odps config not found")
    def test_odps_dataset_init_session_multi_rank(self):
        account, odps_endpoint = _create_odps_account()
        self.o = ODPS(
            account=account, project=self.test_project, endpoint=odps_endpoint
        )
        feature_cfgs = self._create_test_table_and_feature_cfgs()
        t = self.o.get_table(f"test_odps_dataset_{self.test_suffix}")
        # distinct partition sizes pin the session order
        for dt, num_rows in [("20240321", 5000), ("20240322", 3000)]:
            with t.open_writer(partition=f"dt={dt}", create_partition=True) as writer:
                writer.write(
                    [["unused", "1", "2", 4, 5.0, 3, 4.0, [1.0], {}, 0]] * num_rows
                )

        world_size = 2
        queue = mp.get_context("spawn").Queue()
        path = (
            f"odps://{self.test_project}/tables/test_odps_dataset_{self.test_suffix}"
            "/dt=20240319&dt=20240321&dt=20240322"
        )
        mp.spawn(
            _reader_worker,
            args=(
                get_free_port(),
                world_size,
                path,
                self.test_quota,
                feature_cfgs,
                queue,
            ),
            nprocs=world_size,
        )
        results = sorted(queue.get(timeout=10) for _ in range(world_size))

        self.assertEqual(results[0][1:], results[1][1:])
        self.assertEqual(len(set(results[0][1])), 3)
        self.assertEqual(results[0][2], [10000, 5000, 3000])

    @unittest.skipUnless(_odps_test_configured(), "odps config not found")
    def test_odps_dataset_checkpoint_metadata(self):
        """Test that checkpoint_info is present and has correct format."""
        account, odps_endpoint = _create_odps_account()
        project = self.test_project
        self.o = ODPS(account=account, project=project, endpoint=odps_endpoint)
        feature_cfgs = self._create_test_table_and_feature_cfgs()
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        input_path = (
            f"odps://{project}/tables/test_odps_dataset_{self.test_suffix}/dt=20240319"
        )

        dataset = OdpsDataset(
            data_config=data_pb2.DataConfig(
                batch_size=1024,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=FgMode.FG_DAG,
                label_fields=["label"],
                odps_data_quota_name=self.test_quota,
            ),
            features=features,
            input_path=input_path,
        )
        dataloader = DataLoader(
            dataset=dataset,
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator = iter(dataloader)
        batch = next(iterator)

        # Verify checkpoint_info is present and has correct format
        self.assertIsNotNone(batch.checkpoint_info)
        self.assertIsInstance(batch.checkpoint_info, dict)

        # Checkpoint keys are "{input_path}#{sess_idx}#{session_id}:{start}"
        for key, value in batch.checkpoint_info.items():
            self.assertIn(":", key)
            self.assertIn("#", key)
            parts = key.rsplit(":", 1)
            self.assertEqual(len(parts), 2)
            # start should be numeric
            self.assertTrue(parts[1].isdigit())
            input_path, sess_idx, session_id = parts[0].split("#")
            self.assertGreater(len(input_path), 0)
            self.assertTrue(sess_idx.isdigit())
            self.assertGreater(len(session_id), 0)
            # Value should be a non-negative integer
            self.assertIsInstance(value, int)
            self.assertGreaterEqual(value, 0)

    @unittest.skipUnless(_odps_test_configured(), "odps config not found")
    def test_odps_dataset_checkpoint_resume(self):
        """Test checkpoint resume functionality."""
        account, odps_endpoint = _create_odps_account()
        project = self.test_project
        self.o = ODPS(account=account, project=project, endpoint=odps_endpoint)
        feature_cfgs = self._create_test_table_and_feature_cfgs()
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        input_path = (
            f"odps://{project}/tables/test_odps_dataset_{self.test_suffix}/dt=20240319"
        )

        # First, read some batches and capture checkpoint info
        dataset1 = OdpsDataset(
            data_config=data_pb2.DataConfig(
                batch_size=1024,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=FgMode.FG_DAG,
                label_fields=["label"],
                odps_data_quota_name=self.test_quota,
            ),
            features=features,
            input_path=input_path,
        )
        dataloader1 = DataLoader(
            dataset=dataset1,
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator1 = iter(dataloader1)

        # Read first batch and capture checkpoint
        checkpoint_state_acc = {}
        batch1 = next(iterator1)
        first_checkpoint_state = batch1.checkpoint_info.copy()
        update_dataloder_state(checkpoint_state_acc, first_checkpoint_state)
        self.assertIsNotNone(first_checkpoint_state)
        self.assertGreater(len(first_checkpoint_state), 0)

        # Read more batches
        for _ in range(3):
            batch1 = next(iterator1)
            update_dataloder_state(checkpoint_state_acc, batch1.checkpoint_info.copy())
        del iterator1
        del dataloader1

        # Now create a new dataset with checkpoint state set
        dataset2 = OdpsDataset(
            data_config=data_pb2.DataConfig(
                batch_size=1024,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=FgMode.FG_DAG,
                label_fields=["label"],
                odps_data_quota_name=self.test_quota,
            ),
            features=features,
            input_path=input_path,
        )
        dataloader2 = DataLoader(
            dataset=dataset2,
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        # Set first batch checkpoint state to resume from saved offsets
        dataloader2.dataset.load_state_dict(first_checkpoint_state)
        iterator2 = iter(dataloader2)

        # Read batch from resumed dataset
        batch2 = next(iterator2)

        # The resumed batch should have offsets greater than the checkpoint
        for key, new_offset in batch2.checkpoint_info.items():
            if key in first_checkpoint_state:
                # New offset should be greater than first checkpoint offset
                self.assertGreater(new_offset, first_checkpoint_state[key])
            if key in checkpoint_state_acc:
                # New offset should be less than or equal to acc checkpoint offset
                self.assertLessEqual(new_offset, checkpoint_state_acc[key])

    @unittest.skipUnless(_odps_test_configured(), "odps config not found")
    def test_odps_dataset_checkpoint_resume_orderby_partition(self):
        """Test checkpoint resume with is_orderby_partition=True."""
        account, odps_endpoint = _create_odps_account()
        project = self.test_project
        self.o = ODPS(account=account, project=project, endpoint=odps_endpoint)
        feature_cfgs = self._create_test_table_and_feature_cfgs()
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        # Use both partitions: dt=20240319 & dt=20240320
        input_path = (
            f"odps://{project}/tables/test_odps_dataset_{self.test_suffix}/"
            "dt=20240319&dt=20240320"
        )

        # First dataset with is_orderby_partition=True
        dataset1 = OdpsDataset(
            data_config=data_pb2.DataConfig(
                batch_size=1024,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=FgMode.FG_DAG,
                label_fields=["label"],
                is_orderby_partition=True,
                odps_data_quota_name=self.test_quota,
                min_batch_size=2,
            ),
            features=features,
            input_path=input_path,
        )
        # Verify 2 sessions created (one per partition)
        sess_list = list(dataset1._reader._input_to_sess.values())[0]
        self.assertEqual(len(sess_list), 2)

        dataloader1 = DataLoader(
            dataset=dataset1,
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator1 = iter(dataloader1)

        # Read only 1 batch (partial consumption of first partition only)
        batch1 = next(iterator1)
        first_checkpoint_state = batch1.checkpoint_info.copy()
        self.assertIsNotNone(first_checkpoint_state)
        del iterator1
        del dataloader1

        # Create new dataset and restore from checkpoint
        dataset2 = OdpsDataset(
            data_config=data_pb2.DataConfig(
                batch_size=1024,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=FgMode.FG_DAG,
                label_fields=["label"],
                is_orderby_partition=True,
                odps_data_quota_name=self.test_quota,
            ),
            features=features,
            input_path=input_path,
        )
        # Load checkpoint state (only has first partition session)
        dataset2.load_state_dict(first_checkpoint_state)

        # Verify sessions are preserved: checkpoint session + new session for
        # unconsumed partition
        restored_sess_list = list(dataset2._reader._input_to_sess.values())[0]
        self.assertEqual(
            len(restored_sess_list),
            2,
            "Should have 2 sessions: 1 restored + 1 for unconsumed partition",
        )
        self.assertEqual(
            restored_sess_list[0].session_id,
            list(first_checkpoint_state.keys())[0].rsplit("#", 1)[1].split(":")[0],
        )

    @unittest.skipUnless(_odps_test_configured(), "odps config not found")
    def test_odps_dataset_checkpoint_resume_empty_partition(self):
        """Test checkpoint resume keeps sessions at their partition position."""
        account, odps_endpoint = _create_odps_account()
        project = self.test_project
        self.o = ODPS(account=account, project=project, endpoint=odps_endpoint)
        feature_cfgs = self._create_test_table_and_feature_cfgs()
        features = create_features(feature_cfgs, fg_mode=FgMode.FG_DAG)
        table_name = f"test_odps_dataset_{self.test_suffix}"
        # an empty partition between two 10000-row partitions never yields a
        # checkpoint key, so the consumed sessions are not a prefix of the list
        self.o.get_table(table_name).create_partition("dt=20240318")
        input_path = (
            f"odps://{project}/tables/{table_name}/dt=20240319&dt=20240318&dt=20240320"
        )
        data_config = data_pb2.DataConfig(
            batch_size=1024,
            dataset_type=data_pb2.DatasetType.OdpsDataset,
            fg_mode=FgMode.FG_DAG,
            label_fields=["label"],
            is_orderby_partition=True,
            odps_data_quota_name=self.test_quota,
        )

        dataset1 = OdpsDataset(
            data_config=data_config, features=features, input_path=input_path
        )
        self.assertEqual(len(list(dataset1._reader._input_to_sess.values())[0]), 3)
        dataloader1 = DataLoader(
            dataset=dataset1,
            batch_size=None,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda x: x,
        )
        iterator1 = iter(dataloader1)

        # consume into the last partition
        checkpoint_state = {}
        num_consumed = 0
        for _ in range(20):
            batch = next(iterator1)
            update_dataloder_state(checkpoint_state, batch.checkpoint_info.copy())
            num_consumed += len(batch.labels["label"])
            if any("#2#" in key for key in checkpoint_state):
                break
        self.assertTrue(any("#2#" in key for key in checkpoint_state))
        self.assertFalse(any("#1#" in key for key in checkpoint_state))
        del iterator1
        del dataloader1

        dataset2 = OdpsDataset(
            data_config=data_config, features=features, input_path=input_path
        )
        fresh_sess_list = list(dataset2._reader._input_to_sess.values())[0]
        dataset2.load_state_dict(checkpoint_state)

        ckpt_sess_ids = {
            int(key.rsplit("#", 2)[1]): key.rsplit("#", 1)[1].split(":")[0]
            for key in checkpoint_state
        }
        restored_sess_list = list(dataset2._reader._input_to_sess.values())[0]
        self.assertEqual(len(restored_sess_list), 3)
        self.assertEqual(restored_sess_list[0].session_id, ckpt_sess_ids[0])
        self.assertEqual(
            restored_sess_list[1].session_id, fresh_sess_list[1].session_id
        )
        self.assertEqual(restored_sess_list[2].session_id, ckpt_sess_ids[2])

        # the remaining rows are read exactly once
        num_remaining = sum(len(batch.labels["label"]) for batch in dataset2)
        self.assertEqual(num_consumed + num_remaining, 20000)

    def _test_odps_dataset_with_sampler(self, id_type="bigint", schema=None):
        account, odps_endpoint = _create_odps_account()
        project = self.test_project
        tb_prefix = ""
        if schema is not None:
            project = self.test_schema_project
            tb_prefix = f"{schema}."
        self.o = ODPS(
            account=account, project=project, endpoint=odps_endpoint, schema=schema
        )
        if id_type == "string":
            os.environ["USE_HASH_NODE_ID"] = "1"
        feature_cfgs = self._create_test_table_and_feature_cfgs(has_lookup=False)

        self.o.delete_table(f"test_odps_sampler_{self.test_suffix}", if_exists=True)
        t = self.o.create_table(
            f"test_odps_sampler_{self.test_suffix}",
            (
                f"id {id_type}, weight double, features string",
                "dt string, alpha string",
            ),
            if_not_exists=True,
            hints={"odps.sql.type.system.odps2": "true"},
        )
        with t.open_writer(
            partition="dt=20240319,alpha=1", create_partition=True
        ) as writer:
            writer.write([[i, 1.0, f"{i}:4:5.0"] for i in range(10000)])

        features = create_features(
            feature_cfgs, fg_mode=FgMode.FG_DAG, neg_fields=["id_a", "raw_c", "raw_d"]
        )
        dataset = OdpsDataset(
            data_config=data_pb2.DataConfig(
                batch_size=8196,
                dataset_type=data_pb2.DatasetType.OdpsDataset,
                fg_mode=FgMode.FG_DAG,
                label_fields=["label"],
                odps_data_quota_name=self.test_quota,
                negative_sampler=sampler_pb2.NegativeSampler(
                    input_path=f"odps://{project}/tables/{tb_prefix}test_odps_sampler_{self.test_suffix}/dt=20240319/alpha=1",
                    num_sample=100,
                    attr_fields=["id_a", "raw_c", "raw_d"],
                    item_id_field="id_a",
                ),
            ),
            features=features,
            input_path=f"odps://{project}/tables/{tb_prefix}test_odps_dataset_{self.test_suffix}/dt=20240319&dt=20240320",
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
        for _ in range(2):
            data = next(iterator)
            data_dict = data.to_dict()
            self.assertEqual(
                sorted(data_dict.keys()),
                [
                    "id_a.lengths",
                    "id_a.values",
                    "label",
                    "raw_c.values",
                    "raw_d.values",
                    "raw_e.values",
                    "raw_f.values",
                    "raw_g.values",
                    "tag_b.lengths",
                    "tag_b.values",
                ],
            )
            self.assertEqual(len(data_dict["id_a.lengths"]), 8296)
            self.assertEqual(len(data_dict["raw_c.values"]), 8296)
            self.assertEqual(len(data_dict["raw_e.values"]), 8196)

    @parameterized.expand([["bigint"], ["string"], ["int"]])
    @unittest.skipUnless(_odps_test_configured(), "odps config not found")
    def test_odps_dataset_with_sampler(self, id_type="bigint"):
        self._test_odps_dataset_with_sampler(id_type=id_type)

    @unittest.skipUnless(
        _odps_test_configured(with_schema=True), "schema odps project not found"
    )
    def test_odps_dataset_with_sampler_has_schema(self):
        self._test_odps_dataset_with_sampler(id_type="bigint", schema="rec")


def _spawn_writers(world_size, writer_world_size, path, quota):
    # A multi-rank Gloo subgroup requires every rank to enter new_group.
    if writer_world_size not in (1, world_size):
        raise ValueError("ODPS tests require one writer or all ranks")
    mp.spawn(
        _writer_worker,
        args=(get_free_port(), world_size, writer_world_size, path, quota),
        nprocs=world_size,
    )


def _writer_worker(rank, port, world_size, writer_world_size, path, quota):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo")
    try:
        if rank >= writer_world_size:
            return
        writer = OdpsWriter(path, quota_name=quota, world_size=writer_world_size)
        for _ in range(rank, 10, writer_world_size):
            writer.write(
                {
                    "int_a": pa.array(np.random.randint(0, 100, 128)),
                    "float_b": pa.array(np.random.random(128)),
                }
            )
        writer.close()
    finally:
        dist.destroy_process_group()


@ci_resources(split="case", timeout=600)
class OdpsWriterTest(unittest.TestCase):
    def setUp(self):
        self.o = None
        self.test_project = os.environ.get("CI_ODPS_PROJECT_NAME", None)
        self.test_schema_project = os.environ.get("CI_ODPS_SCHEMA_PROJECT_NAME", None)
        self.test_quota = os.environ.get("ODPS_DATA_QUOTA_NAME", "")
        if "ODPS_CONFIG_FILE_PATH" in os.environ:
            with open(os.environ["ODPS_CONFIG_FILE_PATH"], "r") as f:
                for line in f.readlines():
                    values = line.split("=", 1)
                    if len(values) == 2 and values[0] == "project_name":
                        self.test_project = values[1].strip()
        self.test_suffix = random_name()

    def tearDown(self):
        if self.o is not None:
            self.o.delete_table(f"test_odps_dataset_{self.test_suffix}", if_exists=True)
        self.o = None

    def test_partial_writer_group_rejected_before_spawn(self):
        with (
            mock.patch.object(mp, "spawn") as spawn,
            self.assertRaisesRegex(ValueError, "one writer or all ranks"),
        ):
            _spawn_writers(4, 2, "unused", "unused")
        spawn.assert_not_called()

    @parameterized.expand(
        [["", 2, 2], ["/dt=20240401", 2, 2], ["/dt=20240401", 2, 1]],
        name_func=test_util.parameterized_name_func,
    )
    @unittest.skipUnless(_odps_test_configured(), "odps config not found")
    def test_odps_writer(self, partition_spec, default_world_size, writer_world_size):
        account, odps_endpoint = _create_odps_account()
        self.o = ODPS(
            account=account,
            project=self.test_project,
            endpoint=odps_endpoint,
        )

        path = (
            f"odps://{self.test_project}/tables/test_odps_dataset_"
            f"{self.test_suffix}{partition_spec}"
        )
        _spawn_writers(default_world_size, writer_world_size, path, self.test_quota)

        t = self.o.get_table(f"test_odps_dataset_{self.test_suffix}")
        if partition_spec:
            partition = ",".join(partition_spec.strip("/").split("/"))
        else:
            partition = None
        with t.open_reader(partition=partition) as reader:
            self.assertEqual(reader.count, 1280)

    @unittest.skipUnless(
        _odps_test_configured(with_schema=True), "schema odps project not found"
    )
    def test_odps_writer_has_schema(self):
        partition_spec = "/dt=20240401"
        default_world_size = 2
        writer_world_size = 2
        account, odps_endpoint = _create_odps_account()
        self.o = ODPS(
            account=account,
            project=self.test_schema_project,
            endpoint=odps_endpoint,
        )
        schema = "rec"
        if not self.o.exist_schema(schema):
            self.o.create_schema(schema)
        self.o = ODPS(
            account=account,
            project=self.test_schema_project,
            endpoint=odps_endpoint,
            schema=schema,
        )

        path = (
            f"odps://{self.test_schema_project}/tables/{schema}.test_odps_dataset_"
            f"{self.test_suffix}{partition_spec}"
        )
        _spawn_writers(default_world_size, writer_world_size, path, self.test_quota)

        t = self.o.get_table(f"test_odps_dataset_{self.test_suffix}")
        if partition_spec:
            partition = ",".join(partition_spec.strip("/").split("/"))
        else:
            partition = None
        with t.open_reader(partition=partition) as reader:
            self.assertEqual(reader.count, 1280)


class _FailingStorageClient:
    """Stub storage-api client whose calls raise a connection-reset error."""

    table = SimpleNamespace(full_table_name="test_project.test_table")
    _quota_name = "test_quota"
    _rest_endpoint = "http://service.odps.test"

    def _raise(self):
        raise requests.exceptions.ConnectionError(
            "Connection aborted.",
            ConnectionResetError(104, "Connection reset by peer"),
        )

    def read_rows_arrow(self, read_req):
        self._raise()

    def get_read_session(self, sess_req):
        self._raise()


class _RetryingStorageClient:
    """Stub whose read_rows_arrow raises ODPSError `fail_times` times, then succeeds."""

    table = SimpleNamespace(full_table_name="test_project.test_table")
    _quota_name = "test_quota"
    _rest_endpoint = "http://service.odps.test"

    def __init__(self, fail_times):
        self._fail_times = fail_times
        self.calls = 0
        self.sentinel = object()

    def read_rows_arrow(self, read_req):
        self.calls += 1
        if self.calls <= self._fail_times:
            raise ODPSError("synthetic ODPS error", request_id="REQ-XYZ")
        return self.sentinel


class _StubScanClient:
    def __init__(self, status=SessionStatus.NORMAL):
        self.status = status

    def get_read_session(self, sess_req):
        return SimpleNamespace(
            session_status=self.status, record_count=100, data_schema=None
        )


@ci_resources(split="case", timeout=600)
class OdpsDatasetConfigTest(unittest.TestCase):
    """data_config fields reach the reader, without odps access."""

    @parameterized.expand(
        [
            ("all", ["ALL_COLUMNS"], False, ["dt", "region"], {"id": [1, 2]}),
            ("plugin", ["ALL_COLUMNS"], True, ["dt", "region"], {"id": [1, 2]}),
            ("explicit", ["dt"], False, ["dt"], {"dt": ["20240319", "20240320"]}),
        ],
        name_func=test_util.parameterized_name_func,
    )
    def test_predict_partition_columns(
        self, _name, reserved, use_plugin, partitions, expected
    ):
        config = data_pb2.DataConfig(dataset_type=data_pb2.OdpsDataset, batch_size=2)
        if use_plugin:
            config.input_fields.add(input_name="dt", input_type=data_pb2.STRING)
            config.sample_preprocessor.class_path = f"{__name__}._PartitionLabel"
            config.sample_preprocessor.output_columns.append("label")
        feature = feature_pb2.FeatureConfig()
        feature.raw_feature.feature_name = "id"
        client = mock.Mock()
        client.table.schema.simple_columns = [SimpleNamespace(name="id", type="bigint")]
        client.table.schema.partitions = [
            SimpleNamespace(name="dt", type="string"),
            SimpleNamespace(name="region", type="string"),
        ]
        client.create_read_session.return_value = SimpleNamespace(session_id="s1")
        client.get_read_session.return_value = SimpleNamespace(
            session_status=SessionStatus.NORMAL, record_count=2
        )
        raw = pa.record_batch(
            {"id": [1, 2], "dt": ["20240319", "20240320"], "region": ["a", "b"]}
        ).select(["id", *partitions])
        with (
            mock.patch.object(
                odps_dataset, "_create_odps_account", return_value=(None, "endpoint")
            ),
            mock.patch.object(
                odps_dataset, "_create_storage_client", return_value=(None, client)
            ),
            mock.patch.object(odps_dataset, "_reader_iter", return_value=[raw]),
        ):
            dataset = OdpsDataset(
                config,
                create_features([feature]),
                "odps://p/tables/t",
                mode=Mode.PREDICT,
                reserved_columns=reserved,
                auto_keep_alive=False,
                session_manifest="",
            )
            request = client.create_read_session.call_args.args[0]
            self.assertEqual(request.required_data_columns, ["id"])
            self.assertEqual(request.required_partition_columns, partitions)
            self.assertEqual(next(iter(dataset)).reserves.get().to_pydict(), expected)

    @parameterized.expand(
        [
            param("train", mode=Mode.TRAIN, expected_shuffle=True),
            param("eval", mode=Mode.EVAL, expected_shuffle=False),
        ]
    )
    def test_shuffle_config_reaches_reader(self, _name, mode, expected_shuffle):
        data_config = data_pb2.DataConfig(
            batch_size=4,
            dataset_type=data_pb2.DatasetType.OdpsDataset,
            fg_mode=data_pb2.FgMode.FG_NONE,
            label_fields=["label"],
            shuffle=True,
            shuffle_buffer_size=64,
        )
        features = create_features(
            [
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(feature_name="id_a")
                )
            ]
        )
        with mock.patch.object(odps_dataset, "OdpsReader") as m_reader:
            OdpsDataset(
                data_config=data_config,
                features=features,
                input_path="odps://test_project/tables/test_table/dt=20240319",
                mode=mode,
            )
        self.assertEqual(m_reader.call_args.kwargs["shuffle"], expected_shuffle)
        self.assertEqual(m_reader.call_args.kwargs["shuffle_buffer_size"], 64)

    def test_session_manifest_env_reaches_reader(self):
        data_config = data_pb2.DataConfig(
            batch_size=4,
            dataset_type=data_pb2.DatasetType.OdpsDataset,
            fg_mode=data_pb2.FgMode.FG_NONE,
            label_fields=["label"],
        )
        features = create_features(
            [
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(feature_name="id_a")
                )
            ]
        )
        with (
            mock.patch.object(odps_dataset, "OdpsReader") as m_reader,
            mock.patch.dict(
                os.environ, {"TZREC_ODPS_TRAIN_SESSION_MANIFEST": "/manifest.json"}
            ),
        ):
            OdpsDataset(
                data_config=data_config,
                features=features,
                input_path="odps://test_project/tables/test_table/dt=20240319",
                mode=Mode.TRAIN,
            )
        self.assertEqual(
            m_reader.call_args.kwargs["session_manifest"], "/manifest.json"
        )


class OdpsSegmentTest(unittest.TestCase):
    path = (
        "odps://p/tables/t/dt=20250102/hh=00&dt=20250101/hh=23"
        "&dt=20250102/hh=01&dt=20250103/hh=00,"
        "odps://p/tables/other/dt=20250101/hh=23"
    )

    def _reader(self, path):
        reader = odps_dataset.OdpsReader.__new__(odps_dataset.OdpsReader)
        BaseReader.__init__(reader, path, 4, shuffle=True, equalize_rank_steps=True)
        reader._pg = None
        reader._is_orderby_partition = True
        reader._input_to_sess = {}
        reader._sess_row_counts = {}
        reader._input_to_cli = {}
        reader._compression = None
        for table in path.split(","):
            reader._input_to_cli[table] = None
            sessions = []
            for _ in reader._partition_groups(table):
                sid = str(len(reader._sess_row_counts))
                sessions.append(SessionRequest(session_id=sid))
                reader._sess_row_counts[sid] = 1 if sid == "2" else 5
            reader._input_to_sess[table] = sessions
        return reader

    days = ["dt=20250101", "dt=20250102", "dt=20250103"]
    hours = [
        "dt=20250101/hh=23",
        "dt=20250102/hh=00",
        "dt=20250102/hh=01",
        "dt=20250103/hh=00",
    ]

    @parameterized.expand(
        [
            ("day", 0, ["dt"], 1, None, days, [[1, 4], [0, 2], [3]]),
            ("workers", 2, ["dt"], 1, None, days, [[1, 4], [0, 2], [3]]),
            ("interval", 2, ["dt"], 2, None, days[1:], [[1, 4, 0, 2], [3]]),
            ("resume", 2, ["dt"], 1, days[0], days[1:], [[0, 2], [3]]),
            ("hour", 2, ["dt", "hh"], 1, None, hours, [[1, 4], [0], [2], [3]]),
            ("hour_resume", 2, ["dt", "hh"], 1, hours[1], hours[2:], [[2], [3]]),
            ("all", 2, ["dt"], 5, None, days[-1:], [[1, 4, 0, 2, 3]]),
        ],
        name_func=test_util.parameterized_name_func,
    )
    def test_segment_passes(self, name, workers, keys, interval, resume, ends, groups):
        reader = self._reader(self.path)
        config = data_pb2.DataConfig(
            dataset_type=data_pb2.OdpsDataset,
            is_orderby_partition=True,
            num_workers=workers,
            batch_size=4,
            label_fields=["label"],
            pin_memory=False,
        )
        feature = feature_pb2.FeatureConfig()
        feature.raw_feature.feature_name = "id"

        def read(client, request, size, compression, start, end, source_id):
            sid = int(request.session_id)
            values = list(range(sid * 10 + start, sid * 10 + end))
            yield pa.record_batch({"id": values, "label": values})

        with (
            mock.patch.object(odps_dataset, "OdpsReader", return_value=reader),
            mock.patch.object(odps_dataset, "_reader_iter", read),
        ):
            loader = create_dataloader(
                config,
                create_features([feature]),
                self.path,
                partition_config=PartitionCheckpoint(
                    partition_keys=keys, interval=interval
                ),
                checkpoint_state={"completed_partition": resume} if resume else None,
            )
            self.assertEqual(reader.segments, ends)
            for group in groups:
                rows = []
                for batch in loader.get_iterator():
                    rows.extend(batch.labels["label"].tolist())
                self.assertCountEqual(
                    rows,
                    [
                        sid * 10 + i
                        for sid in group
                        for i in range(reader._sess_row_counts[str(sid)])
                    ],
                )

    @parameterized.expand(
        [
            ("date", "dt=20250229", ["dt"], 1),
            ("missing", "dt=20250101", ["dt", "hh"], 1),
            ("hour", "dt=20250101/hh=24", ["dt", "hh"], 1),
            ("duplicate", "dt=20250101&dt=20250101", ["dt"], 1),
            ("unpartitioned", "", ["dt"], 1),
            ("zero", "dt=20250101", ["dt"], 0),
            ("hour_only", "dt=20250101/hh=00", ["hh"], 1),
        ],
        name_func=test_util.parameterized_name_func,
    )
    def test_invalid_plan(self, name, specs, keys, interval):
        reader = self._reader("odps://p/tables/t/" + specs)
        with self.assertRaises(ValueError):
            reader.configure_segments(keys, interval)

    @parameterized.expand(
        [
            ("shuffle", {"shuffle_mode": "SAMPLE_ROLLING", "shuffle": True}),
            ("cost", {"batch_cost_size": 8}),
            ("filter", {"sample_preprocessor": {"preserves_row_count": False}}),
        ],
        name_func=test_util.parameterized_name_func,
    )
    def test_reject_incompatible_batching(self, name, overrides):
        with self.assertRaisesRegex(ValueError, "Partition checkpoints"):
            create_dataloader(
                data_pb2.DataConfig(**overrides),
                [],
                self.path,
                partition_config=PartitionCheckpoint(partition_keys=["dt"], interval=1),
            )

    def test_requires_ordered_sessions(self):
        reader = self._reader(self.path)
        reader._is_orderby_partition = False
        with self.assertRaisesRegex(ValueError, "is_orderby_partition"):
            reader.configure_segments(["dt"], 1)

    def test_resume_requires_segment_boundary(self):
        reader = self._reader(self.path)
        reader.configure_segments(["dt"], 2)
        with self.assertRaisesRegex(ValueError, "segment end"):
            reader.load_state_dict({"completed_partition": "dt=20250101"})


class OdpsSamplePlanTest(unittest.TestCase):
    """The rank plan is built from sessions without contacting odps."""

    input_paths = ["odps://p/tables/t/dt=1", "odps://p/tables/t2/dt=2"]

    def _reader(self):
        reader = odps_dataset.OdpsReader.__new__(odps_dataset.OdpsReader)
        reader._input_path = ",".join(self.input_paths)
        reader._input_to_sess = {
            self.input_paths[0]: [
                SessionRequest(session_id="s0"),
                SessionRequest(session_id="s1"),
            ],
            self.input_paths[1]: [SessionRequest(session_id="s2")],
        }
        reader._sess_row_counts = {"s0": 100, "s1": 50, "s2": 30}
        reader._batch_size = 8
        reader._is_orderby_partition = False
        reader._equalize_rank_steps = True
        reader._min_batch_size = 0
        reader._preprocessor = None
        reader._checkpoint_state = None
        reader._schema = pa.schema(
            [pa.field("id", pa.int64()), pa.field("label", pa.int64())]
        )
        reader._quota_name = "pay-as-you-go"
        reader._compression = odps_dataset.Compression.LZ4_FRAME
        return reader

    @parameterized.expand(
        [
            param("normal", world_size=2, num_readers=2),
            param("more_readers", world_size=1, num_readers=4),
            param("resume", world_size=2, num_readers=2, consumed={0: 39, 1: 9, 2: 19}),
        ],
        name_func=test_util.parameterized_name_func,
    )
    def test_plan(self, _name, world_size, num_readers, consumed=None):
        reader = self._reader()
        sources = reader._sources()
        if consumed:
            reader._checkpoint_state = {
                f"{sources[index][0]}:0": value for index, value in consumed.items()
            }
        expected = set()
        for index, (prefix, rows, _, _, _) in enumerate(sources):
            expected |= {
                (prefix, pos)
                for pos in range(consumed[index] + 1 if consumed else 0, rows)
            }
        plans = [
            reader.create_read_plan(rank, world_size, num_readers)
            for rank in range(world_size)
        ]
        self.assertEqual(sum(p.planned_rows or 0 for p in plans), len(expected))
        covered = set()
        for plan in plans:
            self.assertTrue(plan.is_finite)
            self.assertEqual(
                plan.schema.names, ["id", "label", CKPT_SOURCE_ID, CKPT_ROW_IDX]
            )
            assert plan.planned_rows is not None
            self.assertEqual(
                divmod(plan.planned_rows, reader._batch_size),
                divmod(len(expected) // world_size, reader._batch_size),
            )
            rows = 0
            for task in plan.tasks:
                self.assertLess(task.reader_id, num_readers)
                self.assertIn("session_id", task.kwargs)
                prefix = task.kwargs["source_prefix"]
                for start, end in task.kwargs["intervals"]:
                    rows += end - start
                    positions = {(prefix, pos) for pos in range(start, end)}
                    self.assertTrue(covered.isdisjoint(positions))
                    covered |= positions
            self.assertEqual(rows, plan.planned_rows)
        self.assertEqual(covered, expected)
        if num_readers > 2:
            self.assertGreater(len(plans[0].tasks), 1)


class OdpsReaderClientCacheTest(unittest.TestCase):
    def tearDown(self):
        odps_dataset._ODPS_CLIENTS.clear()
        odps_dataset._ODPS_ACCOUNT = None

    def test_separates_table_identities(self):
        clients = [object(), object(), object()]
        with (
            mock.patch.object(
                odps_dataset,
                "_create_odps_account",
                return_value=(object(), "endpoint"),
            ) as m_account,
            mock.patch.object(
                odps_dataset,
                "_create_storage_client",
                side_effect=[(object(), client) for client in clients],
            ) as m_client,
        ):
            project_a = odps_dataset._get_odps_client("odps://p/tables/t/dt=1", "q")
            project_b = odps_dataset._get_odps_client("odps://p2/tables/t/dt=1", "q")
            schema_b = odps_dataset._get_odps_client("odps://p/tables/s2.t/dt=1", "q")
            project_a_again = odps_dataset._get_odps_client(
                "odps://p/tables/t/dt=2", "q"
            )
        self.assertIs(project_a, project_a_again)
        self.assertEqual(len({id(project_a), id(project_b), id(schema_b)}), 3)
        m_account.assert_called_once()
        self.assertEqual(m_client.call_count, 3)

    def test_init_client_separates_project_tables(self):
        def init_client(input_paths, returns):
            reader = odps_dataset.OdpsReader.__new__(odps_dataset.OdpsReader)
            reader._input_path = input_paths
            reader._account = "account"
            reader._odps_endpoint = "endpoint"
            reader._quota_name = "quota"
            reader._proj_to_o = {}
            reader._input_to_cli = {}
            with mock.patch.object(
                odps_dataset, "_create_storage_client", side_effect=returns
            ) as m_client:
                reader._init_client()
            return reader, m_client

        clients = [object(), object(), object()]
        reader, m_client = init_client(
            "odps://p1/tables/t/dt=1,odps://p2/tables/t/dt=1,odps://p1/tables/s.t/dt=1",
            [(object(), client) for client in clients],
        )
        self.assertEqual(m_client.call_count, 3)
        self.assertEqual(
            [id(reader._input_to_cli[p]) for p in reader._input_path.split(",")],
            [id(client) for client in clients],
        )

        client = object()
        reader, m_client = init_client(
            "odps://p/tables/t/dt=1,odps://p/tables/t/dt=2", [(object(), client)]
        )
        self.assertEqual(m_client.call_count, 1)
        self.assertIs(
            reader._input_to_cli["odps://p/tables/t/dt=1"],
            reader._input_to_cli["odps://p/tables/t/dt=2"],
        )


@ci_resources(split="case", timeout=600)
class OdpsRestoreSessionsTest(unittest.TestCase):
    input_path = "odps://p/tables/t/dt=1&dt=2&dt=3"

    def _reader(self):
        reader = odps_dataset.OdpsReader.__new__(odps_dataset.OdpsReader)
        reader._input_to_sess = {
            self.input_path: [SessionRequest(session_id=f"new{i}") for i in range(3)]
        }
        reader._session_manifest = None
        reader._input_to_cli = {self.input_path: _StubScanClient()}
        reader._sess_row_counts = {"new0": 100, "new1": 0, "new2": 100}
        reader._sess_id_to_cli = {}
        return reader

    def test_restore_keeps_partition_position(self):
        reader = self._reader()
        reader._restore_sessions(
            {
                f"{self.input_path}#2#old2:0": 39,
                f"{self.input_path}#0#old0:50": 99,
                f"{self.input_path}#0#old0:0": 49,
                "__data_ts_watermark__": 5,
            }
        )
        self.assertEqual(
            [x.session_id for x in reader._input_to_sess[self.input_path]],
            ["old0", "new1", "old2"],
        )
        self.assertEqual(reader._sess_row_counts["old2"], 100)
        # restored sessions join the refresh daemon like fresh ones
        self.assertEqual(set(reader._sess_id_to_cli), {"old0", "old2"})

    def test_restore_skips_unknown_input_path(self):
        reader = self._reader()
        with mock.patch.object(odps_dataset, "logger") as m_logger:
            reader._restore_sessions(
                {"odps://p/tables/other/dt=1#0#old0:0": 9, "/data/a#b.parquet:0": 9}
            )
        self.assertEqual(m_logger.warning.call_count, 2)
        self.assertEqual(
            [x.session_id for x in reader._input_to_sess[self.input_path]],
            ["new0", "new1", "new2"],
        )

    def test_restore_rejects_key_without_session_index(self):
        reader = self._reader()
        with self.assertRaisesRegex(RuntimeError, "older TorchEasyRec version"):
            reader._restore_sessions({f"{self.input_path}#old0:0": 9})

    def test_restore_rejects_session_index_out_of_range(self):
        reader = self._reader()
        with self.assertRaisesRegex(RuntimeError, "only 3 partition sessions"):
            reader._restore_sessions({f"{self.input_path}#3#old3:0": 9})

    def test_restore_rejects_expired_session(self):
        reader = self._reader()
        reader._input_to_cli[self.input_path] = _StubScanClient(
            status=SessionStatus.EXPIRED
        )
        with self.assertRaisesRegex(RuntimeError, "has expired"):
            reader._restore_sessions({f"{self.input_path}#0#old0:0": 49})
        self.assertNotIn("old0", reader._sess_id_to_cli)
        self.assertNotIn("old0", reader._sess_row_counts)
        self.assertEqual(
            [x.session_id for x in reader._input_to_sess[self.input_path]],
            ["new0", "new1", "new2"],
        )


@ci_resources(split="case", timeout=600)
class OdpsStorageErrorLogTest(unittest.TestCase):
    def test_read_rows_arrow_logs_session_and_reraises(self):
        client = _FailingStorageClient()
        read_req = SimpleNamespace(
            session_id="sess-read-123",
            row_index=0,
            row_count=10,
            max_batch_rows=100,
        )
        with mock.patch.object(odps_dataset, "logger") as m_logger:
            with self.assertRaises(requests.exceptions.ConnectionError):
                odps_dataset._read_rows_arrow_with_retry(client, read_req)
        m_logger.error.assert_called_once()
        logged = m_logger.error.call_args[0][0]
        self.assertIn("sess-read-123", logged)
        self.assertIn("test_project.test_table", logged)

    def test_get_read_session_logs_session_and_reraises(self):
        client = _FailingStorageClient()
        sess_req = SimpleNamespace(session_id="sess-scan-456")
        with mock.patch.object(odps_dataset, "logger") as m_logger:
            with self.assertRaises(requests.exceptions.ConnectionError):
                odps_dataset._get_session_record_count(client, sess_req)
        m_logger.error.assert_called_once()
        logged = m_logger.error.call_args[0][0]
        self.assertIn("sess-scan-456", logged)

    def test_read_rows_arrow_retries_odps_error_then_succeeds(self):
        client = _RetryingStorageClient(fail_times=2)
        read_req = SimpleNamespace(
            session_id="sess-retry-1",
            row_index=0,
            row_count=10,
            max_batch_rows=100,
        )
        with mock.patch.object(odps_dataset.time, "sleep"):
            with mock.patch.object(odps_dataset, "logger") as m_logger:
                reader = odps_dataset._read_rows_arrow_with_retry(client, read_req)
        self.assertIs(reader, client.sentinel)
        self.assertEqual(client.calls, 3)  # 2 failures + 1 success
        self.assertEqual(m_logger.warning.call_count, 2)
        m_logger.error.assert_not_called()

    def test_read_rows_arrow_odps_error_exhausts_retries_and_raises(self):
        client = _RetryingStorageClient(fail_times=99)
        read_req = SimpleNamespace(
            session_id="sess-retry-2",
            row_index=5,
            row_count=10,
            max_batch_rows=100,
        )
        with mock.patch.object(odps_dataset.time, "sleep"):
            with mock.patch.object(odps_dataset, "logger") as m_logger:
                with self.assertRaises(ODPSError):
                    odps_dataset._read_rows_arrow_with_retry(client, read_req)
        self.assertEqual(client.calls, 4)  # initial + 3 retries
        self.assertEqual(m_logger.warning.call_count, 3)
        m_logger.error.assert_called_once()
        logged = m_logger.error.call_args[0][0]
        self.assertIn("after 3 retries", logged)
        self.assertIn("sess-retry-2", logged)


if __name__ == "__main__":
    unittest.main()
