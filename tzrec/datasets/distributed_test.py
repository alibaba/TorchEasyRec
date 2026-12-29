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
import time
import unittest
from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from unittest import mock

import pyarrow as pa
import torch
import torch.multiprocessing as mp
from odps.apis.storage_api import SessionStatus
from parameterized import parameterized
from pyarrow import parquet
from torch import distributed as dist

from tzrec.acc import utils as acc_utils
from tzrec.datasets.csv_dataset import CsvReader
from tzrec.datasets.kafka_dataset import KafkaReader
from tzrec.datasets.odps_dataset import OdpsReader
from tzrec.datasets.parquet_dataset import ParquetDataset, ParquetReader
from tzrec.datasets.sampler import _bootstrap
from tzrec.datasets.utils import Batch
from tzrec.features.feature import create_features
from tzrec.protos import data_pb2, feature_pb2
from tzrec.utils import dist_util
from tzrec.utils.test_util import (
    ci_resources,
    make_test_dir,
    mark_ci_scope,
    parameterized_name_func,
)


def _check_readers(test_dir, pg):
    case = unittest.TestCase()
    consumer = mock.Mock()
    consumer.list_topics.return_value = SimpleNamespace(
        topics={
            "topic": SimpleNamespace(
                error=None,
                partitions={
                    0: SimpleNamespace(leader=1),
                    1: SimpleNamespace(leader=0),
                },
            )
        }
    )
    with mock.patch("tzrec.datasets.kafka_dataset.Consumer", return_value=consumer):
        reader = KafkaReader(
            "kafka://broker:9092/topic?group.id=g1",
            1,
            input_fields=[pa.field("x", pa.int64())],
            kafka_partition_round_robin=True,
        )
    case.assertTrue(reader._kafka_partition_round_robin)
    case.assertEqual(reader._round_robin_partition_order, [1, 0])
    if pg is None or dist.get_rank(pg) == 0:
        consumer.list_topics.assert_called_once()
    else:
        consumer.list_topics.assert_not_called()

    parquet_reader = ParquetReader(os.path.join(test_dir, "*.parquet"), 1)
    case.assertIs(parquet_reader._pg, pg)
    case.assertEqual(sum(parquet_reader._num_rows), 4)
    csv_reader = CsvReader(os.path.join(test_dir, "*.csv"), 1)
    case.assertEqual(len(csv_reader._input_files), 1)

    odps_path = "odps://project/tables/table"
    odps_client = mock.Mock()
    odps_client.table.schema.simple_columns = [SimpleNamespace(name="x", type="bigint")]
    odps_client.table.schema.partitions = []
    odps_client.get_read_session.return_value = SimpleNamespace(
        session_id="session",
        session_status=SessionStatus.NORMAL,
        record_count=4,
        expiration_time=123,
        data_schema=SimpleNamespace(
            data_columns=[SimpleNamespace(name="x")], partition_columns=[]
        ),
    )

    def init_client(reader):
        reader._input_to_cli[odps_path] = odps_client

    with (
        mock.patch(
            "tzrec.datasets.odps_dataset._create_odps_account", return_value=(None, "")
        ),
        mock.patch.object(OdpsReader, "_init_client", init_client),
        mock.patch(
            "tzrec.datasets.odps_dataset._create_read_session",
            return_value=("session", 4),
        ) as create_session,
        mock.patch("tzrec.datasets.odps_dataset._keep_sessions_alive"),
    ):
        odps_reader = OdpsReader(odps_path, 1)
        manifest = os.path.join(test_dir, "odps-sessions.json")
        rank_zero = pg is None or dist.get_rank(pg) == 0
        if rank_zero:
            with open(manifest, "w", encoding="utf-8") as f:
                json.dump(odps_reader.session_manifest(), f)
        create_session.reset_mock()
        OdpsReader(odps_path, 1, session_manifest=manifest)
        create_session.assert_not_called()
        if rank_zero:
            odps_client.get_read_session.assert_called_once()
        else:
            odps_client.get_read_session.assert_not_called()
        with case.assertRaisesRegex(
            FileNotFoundError if pg is None else RuntimeError, "missing.json"
        ):
            OdpsReader(odps_path, 1, session_manifest=manifest + ".missing.json")
    case.assertIs(odps_reader._pg, pg)
    case.assertEqual(odps_reader._sess_row_counts, {"session": 4})


def _dataset_worker(rank, backend, timeout_seconds, test_dir):
    os.environ.update(WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank))
    if backend == "nccl":
        torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}" if backend == "nccl" else "cpu")
    case = unittest.TestCase()
    if timeout_seconds is None:
        os.environ.pop("PROCESS_GROUP_TIMEOUT_SECONDS", None)
        expected_timeout = None
    else:
        os.environ["PROCESS_GROUP_TIMEOUT_SECONDS"] = str(timeout_seconds)
        expected_timeout = timedelta(seconds=timeout_seconds)
    # Reinitialize to check that the cache never returns a destroyed group.
    previous_pg = None
    for generation in range(2):
        try:
            with (
                mock.patch.object(
                    torch.cuda, "is_available", return_value=backend == "nccl"
                ),
                mock.patch.object(
                    dist,
                    "init_process_group",
                    wraps=partial(
                        dist.init_process_group,
                        init_method=f"file://{test_dir}/store-{generation}",
                        rank=rank,
                        world_size=2,
                    ),
                ) as init_group,
                mock.patch.object(dist, "new_group", wraps=dist.new_group) as new_group,
            ):
                actual_device, actual_backend = dist_util.init_process_group()
                case.assertEqual(actual_device, device)
                case.assertEqual(actual_backend, backend)
                init_group.assert_called_once_with(
                    backend=backend, timeout=expected_timeout
                )
                new_group.assert_called_once_with(
                    ranks=[0, 1], backend="gloo", timeout=expected_timeout
                )
                pg = dist_util.get_dataset_process_group()
                case.assertEqual(new_group.call_count, 1)
            case.assertIsNot(pg, dist.group.WORLD)
            case.assertIsNot(pg, previous_pg)
            case.assertEqual(dist.get_backend(pg), "gloo")
            case.assertIs(pg, dist_util.get_dataset_process_group())
            previous_pg = pg

            with (
                mock.patch.object(
                    dist,
                    "new_group",
                    side_effect=AssertionError("reader recreated dataset group"),
                ),
                mock.patch.object(
                    dist, "broadcast_object_list", wraps=dist.broadcast_object_list
                ) as broadcast,
                mock.patch.object(
                    dist, "all_gather_object", wraps=dist.all_gather_object
                ) as gather,
                mock.patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
            ):
                _check_readers(test_dir, pg)
                _bootstrap(1, rank, 0)
                for collective in (broadcast, gather, reduce):
                    case.assertTrue(collective.called)
                    for call in collective.call_args_list:
                        case.assertIs(call.kwargs["group"], pg)

            # Rank 1 has an extra batch. Both pipelines stop after rank 0's third.
            model = SimpleNamespace(module=torch.nn.Identity(), device=device)
            for pipeline in (
                dist_util.create_train_pipeline(
                    model, check_all_workers_data_status=True
                ),
                dist_util.TrainPipelineSparseDist(
                    model.module, None, device, check_all_workers_data_status=True
                ),
            ):
                batches = [Batch(data_timestamp=i) for i in range(3 + rank)]
                source = iter(batches)
                for batch in batches[:3]:
                    case.assertIs(pipeline._next_batch(source), batch)
                case.assertIsNone(pipeline._next_batch(source))
                case.assertTrue(pipeline.input_drained)

            if rank == 0:
                warmup_features = create_features(
                    [
                        feature_pb2.FeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="x", num_buckets=8, embedding_dim=4
                            )
                        )
                    ]
                )
                for warmup_ctx in (
                    mock.patch.dict(os.environ, {"WORLD_SIZE": "1"}),
                    acc_utils.export_env_scope(world_size=1, rank=0),
                ):
                    with (
                        warmup_ctx,
                        mock.patch.object(dist, "new_group") as new_group,
                        mock.patch.object(dist, "broadcast_object_list") as broadcast,
                        mock.patch.object(dist, "all_gather_object") as gather,
                        mock.patch.object(dist, "all_reduce") as reduce,
                    ):
                        case.assertIsNone(dist_util.get_dataset_process_group())
                        _check_readers(test_dir, None)
                        _bootstrap(1, 0, 0)
                        warmup_ds = ParquetDataset(
                            data_pb2.DataConfig(batch_size=1),
                            warmup_features,
                            os.path.join(test_dir, "*.parquet"),
                        )
                        case.assertEqual(warmup_ds.get_worker_info(), (0, 1, 1))
                        for collective in (new_group, broadcast, gather, reduce):
                            collective.assert_not_called()
                    case.assertEqual(warmup_ds.get_worker_info(), (0, 1, 1))

            # Rank 1 waits here while rank 0 builds the local warm-up readers.
            value = torch.tensor([rank + 1], device=device)
            dist.all_reduce(value)
            case.assertEqual(value.item(), 3)
            case.assertIs(dist_util.get_dataset_process_group(), pg)
        finally:
            dist.destroy_process_group()


@ci_resources(slots=2)
@mark_ci_scope("gpu")
class DatasetProcessGroupTest(unittest.TestCase):
    @parameterized.expand(
        [["gloo", None], ["gloo", 45], ["nccl", None], ["nccl", 45]],
        name_func=parameterized_name_func,
    )
    def test_readers_and_rank_zero_warmup(self, backend, timeout_seconds):
        if backend == "nccl" and torch.cuda.device_count() < 2:
            self.skipTest("requires two CUDA devices")
        test_dir = os.path.abspath(make_test_dir())
        context = None
        try:
            parquet.write_table(
                pa.table({"x": [1, 2, 3, 4]}), os.path.join(test_dir, "data.parquet")
            )
            with open(os.path.join(test_dir, "data.csv"), "w") as f:
                f.write("x\n1\n2\n")
            context = mp.spawn(
                _dataset_worker,
                args=(backend, timeout_seconds, test_dir),
                nprocs=2,
                join=False,
            )
            deadline = time.monotonic() + 120
            while not context.join(timeout=1):
                if time.monotonic() > deadline:
                    self.fail("dataset communication timed out")
        finally:
            if context is not None:
                for process in context.processes:
                    if process.is_alive():
                        process.terminate()
                    process.join(timeout=5)
            shutil.rmtree(test_dir)


if __name__ == "__main__":
    unittest.main()
