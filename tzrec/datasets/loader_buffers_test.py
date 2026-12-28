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
from unittest.mock import Mock, patch

import pyarrow as pa
import torch
from parameterized import parameterized
from torch.utils.data import DataLoader, IterableDataset

from tzrec.constant import Mode
from tzrec.datasets import dataset, loader_buffers, sample_shuffle, sampler
from tzrec.datasets.data_parser import DataParser
from tzrec.datasets.loader_buffers import SparseBufferPool, configure_affinity
from tzrec.datasets.utils import BASE_DATA_GROUP, Batch
from tzrec.features.feature import FgMode, create_features
from tzrec.protos import data_pb2, feature_pb2
from tzrec.utils.test_util import (
    gpu_unavailable,
    mark_ci_scope,
    parameterized_name_func,
)


def _id_parser(passthrough=False):
    feature = feature_pb2.FeatureConfig()
    feature.id_feature.feature_name = "item"
    feature.id_feature.expression = "item:item"
    feature.id_feature.num_buckets = 100
    feature.id_feature.value_dim = 1
    if not passthrough:
        feature.id_feature.embedding_dim = 4
    return DataParser(
        create_features([feature], fg_mode=FgMode.FG_NONE), mode=Mode.TRAIN
    )


class _SparseBatches(IterableDataset):
    def __init__(self, pool, count=2):
        self.count = count
        self.parser = _id_parser()
        self.parser.sparse_pool = pool

    def __iter__(self):
        for i in range(1, self.count + 1):
            yield self.parser.to_batch(
                {"item.values": torch.tensor([i]), "item.lengths": torch.tensor([1])}
            )


class LoaderBuffersTest(unittest.TestCase):
    def test_forked_worker(self):
        pool = SparseBufferPool(1, 1, 64)
        loader = DataLoader(
            _SparseBatches(pool),
            batch_size=None,
            num_workers=1,
            multiprocessing_context="fork",
            collate_fn=pool.collate,
            pin_memory=False,
            timeout=30,
        )
        # With no pinning thread the first lease remains outstanding.
        with patch.object(loader_buffers, "_MIN_BYTES", 1):
            first, second = list(loader)
        self.assertIsInstance(first, loader_buffers._SharedBatch)
        self.assertIsInstance(second, Batch)
        self.assertEqual(
            first.batch.sparse_features[BASE_DATA_GROUP].values().item(), 1
        )
        self.assertEqual(second.sparse_features[BASE_DATA_GROUP].values().item(), 2)

    @mark_ci_scope("gpu")
    @unittest.skipIf(*gpu_unavailable)
    def test_pinning_thread_reuses_slot(self):
        pool = SparseBufferPool(1, 1, 64)
        loader = DataLoader(
            _SparseBatches(pool, count=3),
            batch_size=None,
            num_workers=1,
            prefetch_factor=1,
            multiprocessing_context="fork",
            collate_fn=pool.collate,
            pin_memory=True,
            timeout=30,
        )
        with patch.object(loader_buffers, "_MIN_BYTES", 1):
            batches = list(loader)
        self.assertEqual(len(batches), 3)
        self.assertEqual(list(pool.state), [-3])
        self.assertEqual(pool.buffers[0].dtype, torch.uint8)
        self.assertEqual(pool.buffers[0].numel(), pool.capacity)
        for i, batch in enumerate(batches, 1):
            self.assertIsInstance(batch, Batch)
            ids = batch.sparse_features[BASE_DATA_GROUP].values()
            self.assertTrue(ids.is_pinned())
            self.assertEqual(ids.item(), i)

    def test_service_affinity_before_startup(self):
        bind = Mock()
        graph = Mock()
        graph.init.side_effect = lambda **kw: bind.assert_called_once_with(0)
        sampler._run_gl_server(graph, {}, 0, worker_init_fn=bind)
        graph.init.assert_called_once()
        bind.reset_mock()
        with patch.object(sample_shuffle, "Coordinator") as coordinator:
            coordinator.return_value.run.side_effect = lambda: (
                bind.assert_called_once_with(0)
            )
            sample_shuffle._coordinator_entry(worker_init_fn=bind)
            coordinator.assert_called_once_with()
            coordinator.return_value.run.assert_called_once()

    def test_loader_wiring(self):
        config = data_pb2.DataConfig(
            dataset_type=data_pb2.ParquetDataset,
            num_workers=3,
            prefetch_factor=2,
            pin_memory=True,
        )
        pool = SparseBufferPool(1, 2, 32 << 20)
        with (
            patch.object(dataset.BaseDataset, "create_class") as factory,
            patch.object(dataset, "DataLoader") as loader,
            patch.object(dataset, "sample_shuffle_enabled", return_value=True),
            patch.object(dataset, "SampleShuffleHandle") as shuffle,
            patch.object(SparseBufferPool, "from_env", return_value=pool) as create,
            patch.object(dataset, "configure_affinity") as affinity,
            patch.object(dataset.acc_utils, "get_world_size", return_value=1),
        ):
            instance = factory.return_value.return_value
            instance._reader.num_files.return_value = 1
            with self.assertLogs("tzrec", level="INFO") as logs:
                dataset.create_dataloader(config, [], "", mode=Mode.TRAIN)
            self.assertIn("slots_per_worker=2 slot_mib=32", " ".join(logs.output))
            self.assertIs(instance._data_parser.sparse_pool, pool)
            train = loader.call_args.kwargs
            self.assertEqual(train["collate_fn"], pool.collate)
            self.assertIs(train["worker_init_fn"], affinity.return_value)
            instance.launch_sampler_cluster.assert_called_once_with(
                num_client_per_rank=2, worker_init_fn=affinity.return_value
            )
            shuffle.return_value.start.assert_called_once_with(
                worker_init_fn=affinity.return_value
            )
            dataset.create_dataloader(
                config,
                [],
                "",
                mode=Mode.EVAL,
                eval_worker_init_fn=train["worker_init_fn"],
            )
            evaluation = loader.call_args.kwargs
            self.assertIs(evaluation["worker_init_fn"], train["worker_init_fn"])
            self.assertIs(evaluation["collate_fn"](self), self)
            dataset.create_dataloader(config, [], "", mode=Mode.EVAL)
            self.assertNotIn("worker_init_fn", loader.call_args.kwargs)
            create.assert_called_once_with(1, 2, True)
            affinity.assert_called_once_with()
            with patch.object(dataset.acc_utils, "is_input_tile", return_value=True):
                dataset.create_dataloader(config, [], "", mode=Mode.TRAIN)
                create.assert_called_once()
                self.assertIs(loader.call_args.kwargs["collate_fn"](self), self)

    def test_passthrough_skips_pool(self):
        parser = _id_parser(passthrough=True)
        pool = SparseBufferPool(1, 1, 64)
        parser.sparse_pool = pool
        ids = torch.tensor([1, 2])
        with (
            patch.object(loader_buffers, "_MIN_BYTES", 1),
            patch.object(
                loader_buffers, "get_worker_info", return_value=SimpleNamespace(id=0)
            ),
        ):
            batch = parser.to_batch(
                {"item.values": ids, "item.lengths": torch.tensor([1, 1])}
            )
            self.assertIs(pool.collate(batch), batch)
        torch.testing.assert_close(
            batch.passthrough_features[BASE_DATA_GROUP].values(), ids
        )

    @parameterized.expand(
        [("weighted",), ("suffix",), ("tile",), ("tile_emb",)],
        name_func=parameterized_name_func,
    )
    def test_skip_ineligible_group(self, case):
        parser = _id_parser()
        parser.sparse_pool = SparseBufferPool(1, 1, 64)
        parser._is_input_tile_enabled = case == "tile"
        parser._is_input_tile_emb_enabled = case == "tile_emb"
        suffix = "_user" if case == "suffix" else ""
        keys = ["item", "weighted"] if case == "weighted" else ["item"]
        weights = [torch.ones(1)] if case == "weighted" else []
        with patch.object(parser.sparse_pool, "stage") as stage:
            parser._pack_sparse_features(
                BASE_DATA_GROUP,
                keys,
                [torch.tensor([1])] * len(keys),
                [torch.tensor([1])] * len(keys),
                weights,
                suffix,
            )
            stage.assert_not_called()

    def test_changed_before_handoff(self):
        pool = SparseBufferPool(1, 1, 64)
        parser = _id_parser()
        parser.sparse_pool = pool
        with (
            patch.object(loader_buffers, "_MIN_BYTES", 1),
            patch.object(
                loader_buffers, "get_worker_info", return_value=SimpleNamespace(id=0)
            ),
        ):
            batch = parser.to_batch(
                {"item.values": torch.tensor([1]), "item.lengths": torch.tensor([1])}
            )
            group = batch.sparse_features[BASE_DATA_GROUP]
            with patch.object(group, "values", return_value=group.values().clone()):
                with self.assertRaisesRegex(RuntimeError, "changed before handoff"):
                    pool.collate(batch)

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

    def test_unknown_device_node(self):
        device = SimpleNamespace(pci_domain_id=0, pci_bus_id=7, pci_device_id=0)
        with (
            patch.object(torch.cuda, "get_device_properties", return_value=device),
            patch.object(Path, "read_text", side_effect=["-1", "0", "-1", "0-1"]),
        ):
            self.assertEqual(loader_buffers._device_node(0), 0)
            with self.assertRaisesRegex(ValueError, "Unknown device NUMA"):
                loader_buffers._device_node(0)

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

    def test_reject_range_before_expansion(self):
        with patch.object(loader_buffers, "range", create=True) as expand:
            with self.assertRaisesRegex(ValueError, "CPU range"):
                loader_buffers._rank_cpus("0-2147483647", {0, 1})
            expand.assert_not_called()

    def test_preflight(self):
        env = {"TZREC_SPARSE_BUFFER_MIB": "32", "LOCAL_WORLD_SIZE": "2"}
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ValueError):
                SparseBufferPool.from_env(2, 2, False)
            with (
                patch.object(torch.accelerator, "is_available", return_value=True),
                patch.object(
                    loader_buffers.mp, "get_start_method", return_value="fork"
                ),
                patch.object(loader_buffers.shutil, "disk_usage") as usage,
            ):
                usage.return_value.free = 256 << 20
                self.assertIsNotNone(SparseBufferPool.from_env(2, 2, True))
                usage.return_value.free -= 1
                with self.assertRaisesRegex(ValueError, "/dev/shm"):
                    SparseBufferPool.from_env(2, 2, True)
                os.environ["LOCAL_WORLD_SIZE"] = "0"
                with self.assertRaisesRegex(ValueError, "LOCAL_WORLD_SIZE"):
                    SparseBufferPool.from_env(2, 2, True)
                del os.environ["LOCAL_WORLD_SIZE"]
                with self.assertLogs("tzrec", level="WARNING") as logs:
                    self.assertIsNotNone(SparseBufferPool.from_env(2, 2, True))
                self.assertIn("LOCAL_WORLD_SIZE", logs.output[0])
                os.environ["WORLD_SIZE"] = "2"
                with self.assertRaisesRegex(ValueError, "LOCAL_WORLD_SIZE"):
                    SparseBufferPool.from_env(2, 2, True)

    def test_unsupported_inputs(self):
        pool = SparseBufferPool(1, 2, 64)
        ids = torch.arange(8)
        with (
            patch.object(loader_buffers, "_MIN_BYTES", 8),
            patch.object(
                loader_buffers, "get_worker_info", return_value=SimpleNamespace(id=0)
            ),
        ):
            for unsupported in (ids.view(2, 4), ids[::2], ids.float()):
                self.assertIs(pool.stage("group", unsupported), unsupported)
                self.assertIsNone(pool.pending)
            self.assertTrue(pool.stage("group", ids).is_shared())
            self.assertIs(pool.stage("other", ids), ids)
            self.assertEqual(list(pool.state), [1, 0])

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
            with self.assertLogs("tzrec", level="INFO") as logs:
                self.assertIsNone(pool.reserve("group", 8, torch.int64))
                self.assertIsNone(pool.reserve("group", 8, torch.int64))
            self.assertEqual(len(logs.output), 1)
            self.assertIn("no free slot", logs.output[0])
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
                # The parent has no worker-side slot entry on first receipt.
                del pool.buffers[lease.slot]
                pinned = lease.pin_memory()
                next_ids = pool.reserve("other", 8, torch.int64)
                self.assertEqual(next_ids.numel(), 8)
                self.assertEqual(next_ids.data_ptr(), actual.values().data_ptr())
                next_ids.zero_()
                with self.assertRaisesRegex(RuntimeError, "Stale"):
                    lease.pin_memory()
            torch.testing.assert_close(
                pinned.sparse_features[BASE_DATA_GROUP].values(), expected.values()
            )
            torch.testing.assert_close(pinned.labels["y"], baseline.labels["y"])
