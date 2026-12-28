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
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import torch

from tzrec.constant import Mode
from tzrec.datasets import loader_buffers
from tzrec.datasets.data_parser import DataParser
from tzrec.datasets.loader_buffers import SparseBufferPool, configure_affinity
from tzrec.datasets.utils import BASE_DATA_GROUP
from tzrec.features.feature import FgMode, create_features
from tzrec.protos import feature_pb2


class LoaderBuffersTest(unittest.TestCase):
    def test_automatic_affinity(self):
        # Device order differs from NUMA node order. The job sees a partial CPU set.
        topology = {
            "/sys/bus/pci/devices/0000:1a:00.0/numa_node": "1",
            "/sys/bus/pci/devices/0000:07:00.0/numa_node": "0",
            "/sys/devices/system/node/node1/cpulist": "4-7,12-15\n",
            "/sys/devices/system/cpu/cpu15/topology/thread_siblings_list": "7,15",
        }
        env = {"TZREC_AUTO_AFFINITY": "1", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "2"}
        devices = [
            SimpleNamespace(pci_domain_id=0, pci_bus_id=bus, pci_device_id=0)
            for bus in (26, 7)
        ]
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_properties", side_effect=devices),
            patch.object(Path, "read_text", lambda path: topology[str(path)]),
            patch.object(os, "sched_getaffinity", return_value={0, 4, 6, 7, 12, 15}),
            patch.object(loader_buffers, "_bind_threads") as bind,
        ):
            initialize = configure_affinity()
            bind.assert_called_once_with({7, 15})
            initialize(0)
            bind.assert_called_with({4, 6, 12}, 0)

    def test_automatic_affinity_fallback(self):
        with (
            patch.dict(os.environ, {"TZREC_AUTO_AFFINITY": "1"}, clear=True),
            patch.object(torch.cuda, "device_count", return_value=1),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(loader_buffers, "_device_node", return_value=0),
            patch.object(Path, "read_text", return_value="0-3") as read,
            patch.object(os, "sched_getaffinity", return_value={2}),
            patch.object(loader_buffers, "_bind_threads") as bind,
        ):
            self.assertIsNone(configure_affinity())
            read.side_effect = FileNotFoundError()
            self.assertIsNone(configure_affinity())
            bind.assert_not_called()
            os.environ["TZREC_TRAIN_CPUS"] = "2"
            with self.assertRaises(ValueError):
                configure_affinity()

    def test_cpu_lists(self):
        with patch.dict(os.environ, {"LOCAL_RANK": "1"}, clear=True):
            self.assertIsNone(configure_affinity())
            self.assertIsNone(SparseBufferPool.from_env(0, 0, False))
            os.environ["TZREC_AUTO_AFFINITY"] = "1"
            os.environ["TZREC_TRAIN_CPUS"] = "0;2,3"
            os.environ["TZREC_WORKER_CPUS"] = "1;4-5"
            with (
                patch.object(os, "sched_getaffinity", return_value=set(range(6))),
                patch.object(loader_buffers, "_bind_threads") as bind,
            ):
                initialize = configure_affinity()
                bind.assert_called_once_with({2, 3})
                initialize(0)
                bind.assert_called_with({4, 5}, 0)
                os.environ["TZREC_WORKER_CPUS"] = "2"
                with self.assertRaises(ValueError):
                    configure_affinity()
                os.environ["TZREC_WORKER_CPUS"] = "6"
                with self.assertRaises(ValueError):
                    configure_affinity()

    def test_preflight(self):
        with patch.dict(os.environ, {"TZREC_SPARSE_BUFFER_MIB": "32"}):
            with self.assertRaises(ValueError):
                SparseBufferPool.from_env(2, 2, False)
            with (
                patch.object(torch.accelerator, "is_available", return_value=True),
                patch.object(
                    loader_buffers.mp, "get_start_method", return_value="fork"
                ),
                patch.object(loader_buffers.shutil, "disk_usage") as usage,
            ):
                usage.return_value.free = 1
                with self.assertRaisesRegex(ValueError, "/dev/shm"):
                    SparseBufferPool.from_env(2, 2, True)

    def test_unsupported_inputs(self):
        pool = SparseBufferPool(1, 2, 64)
        for ids in (torch.arange(4), torch.ones(10), torch.arange(10)[::2]):
            self.assertIs(pool.stage("group", ids), ids)
        self.assertIsNone(pool.pending)

    def test_worker_isolation_and_overflow(self):
        pool = SparseBufferPool(2, 1, 64)
        worker = SimpleNamespace(id=0)
        with (
            patch.object(loader_buffers, "get_worker_info", return_value=worker),
            patch.object(loader_buffers, "_MIN_BYTES", 8),
        ):
            ids = torch.arange(9)
            self.assertIs(pool.stage("group", ids), ids)
            self.assertIsNone(pool.pending)
            first = pool.stage("group", ids[:8])
            self.assertTrue(first.is_shared())
            torch.testing.assert_close(first, ids[:8])
            pool.pending = None
            self.assertIsNone(pool.reserve("group", 8, torch.int64))
            worker.id = 1
            self.assertIsNotNone(pool.reserve("group", 8, torch.int64))

    def test_sparse_batch_lifetime(self):
        configs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name=k,
                    expression="user:" + k,
                    num_buckets=100,
                    embedding_dim=4,
                )
            )
            for k in ("a", "b")
        ]
        parser = DataParser(
            create_features(configs, fg_mode=FgMode.FG_DAG),
            labels=["y"],
            mode=Mode.TRAIN,
        )
        inputs = {"a": pa.array([1, 3]), "b": pa.array([2, 4]), "y": pa.array([0, 1])}
        baseline = parser.to_batch(parser.parse(dict(inputs)))
        pool = SparseBufferPool(1, 1, 64)
        parser.sparse_pool = pool
        with (
            patch.object(loader_buffers, "_MIN_BYTES", 1),
            patch.object(
                loader_buffers, "get_worker_info", return_value=SimpleNamespace(id=0)
            ),
        ):
            batch = parser.to_batch(parser.parse(dict(inputs)))
            lease = pool.collate(batch)
            expected = baseline.sparse_features[BASE_DATA_GROUP]
            actual = batch.sparse_features[BASE_DATA_GROUP]
            self.assertEqual(actual.keys(), expected.keys())
            torch.testing.assert_close(actual.lengths(), expected.lengths())
            torch.testing.assert_close(actual.values(), expected.values())
            self.assertTrue(actual.values().is_shared())
            with patch.object(batch, "pin_memory", return_value=batch):
                with self.assertRaisesRegex(RuntimeError, "independent"):
                    lease.pin_memory()
            self.assertIsNone(pool.reserve("other", 4, torch.int64))
            with (
                patch.object(torch.Tensor, "pin_memory", torch.Tensor.clone),
                patch.object(torch.Tensor, "is_pinned", return_value=True),
            ):
                pinned = lease.pin_memory()
                next_ids = pool.reserve("other", 4, torch.int64)
                self.assertEqual(next_ids.data_ptr(), actual.values().data_ptr())
                next_ids.zero_()
                with self.assertRaisesRegex(RuntimeError, "Stale"):
                    lease.pin_memory()
            torch.testing.assert_close(
                pinned.sparse_features[BASE_DATA_GROUP].values(), expected.values()
            )
            torch.testing.assert_close(pinned.labels["y"], baseline.labels["y"])
