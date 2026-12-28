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

import builtins
import dataclasses
import os
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest import mock

import torch
from parameterized import parameterized
from torch import distributed as dist
from torch import nn
from torch.distributed.checkpoint import save

from tzrec.protos import train_pb2
from tzrec.utils import checkpoint_util, dist_util, rocksdb_util
from tzrec.utils.test_util import make_test_dir, mark_ci_scope, parameterized_name_func


def _backend_config():
    from tzrec_ext.rocksdb import BackendConfig

    return BackendConfig(32 << 20, 32 << 20, 1 << 20, 64 << 20, io_threads=2)


def _save_distributed_checkpoint(rank, root):
    os.environ["RANK"] = str(rank)
    dist.init_process_group(
        "gloo", init_method=f"file://{root}/init", rank=rank, world_size=2
    )
    runtime = rocksdb_util.RocksDBRuntime(
        train_pb2.RocksDBConfig(root_dir=root), root, "train"
    )
    # Only rank 1 owns a RocksDB table.
    if rank:
        runtime.groups = [mock.Mock()]
        runtime.session = mock.Mock()
        runtime.session.io_phase.return_value = nullcontext()
        runtime.session.parallel_checkpoint_export.return_value = nullcontext()
    manager = checkpoint_util.CheckpointManager(root, rocksdb=runtime)
    model = nn.Linear(1, 1)
    case = unittest.TestCase()
    try:
        with mock.patch.object(checkpoint_util, "has_dynamicemb", False):
            manager.save(1, model)
            with case.assertRaisesRegex(RuntimeError, "model.ckpt-1"):
                manager.save(1, model)
        target = Path(root) / "model.ckpt-2"
        with case.assertRaisesRegex(RuntimeError, "write failed"):
            with runtime.checkpoint_save_scope(str(target)):
                (target / str(rank)).touch()
                raise RuntimeError("write failed")
    finally:
        manager.close()
        dist.destroy_process_group()


class RocksDBRuntimeTest(unittest.TestCase):
    """Lifecycle of the per-process RocksDB runtime."""

    def setUp(self):
        try:
            import tzrec_ext.rocksdb  # noqa: F401
        except ImportError:
            self.skipTest("tzrec_ext.rocksdb is not installed")
        self.test_dir = make_test_dir()
        self.train_config = train_pb2.TrainConfig(
            rocksdb_config=train_pb2.RocksDBConfig(
                root_dir=os.path.join(self.test_dir, "db")
            )
        )

    def test_missing_wheel_warns_and_stays_in_memory(self):
        # The factory owns the availability policy: a missing top-level
        # tzrec-ext wheel leaves every table in GPU/host memory.
        real_import = builtins.__import__

        def _no_tzrec_ext(name, *args, **kwargs):
            if name == "tzrec_ext":
                raise ModuleNotFoundError(name=name)
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=_no_tzrec_ext):
            self.assertIsNone(
                rocksdb_util.create_rocksdb_runtime(
                    self.train_config.rocksdb_config, "model", "eval"
                )
            )

    def test_bind_opens_one_session_per_rank(self):
        try:
            from tzrec_ext.rocksdb.storage import RocksDBStorageFactory
        except ModuleNotFoundError as e:
            # ``storage`` imports dynamicemb at module level, and only the
            # GPU requirement variants install it; the facade the class
            # guard checks stays importable without it.
            self.skipTest(f"tzrec_ext.rocksdb.storage needs {e.name}")

        config = _backend_config()
        options = [
            SimpleNamespace(external_storage=RocksDBStorageFactory(config, f"m.{n}"))
            for n in "ab"
        ]
        plan = SimpleNamespace(
            plan={
                "m": {
                    n: SimpleNamespace(dynamicemb_options=o)
                    for n, o in zip("ab", options)
                }
            }
        )
        rt = rocksdb_util.create_rocksdb_runtime(
            self.train_config.rocksdb_config, "model", "eval"
        )
        try:
            rt.bind(plan)
            self.assertEqual(rt.session.config, config)
            self.assertTrue(
                rt.session.work_dir.startswith(os.path.realpath(rt.rank_dir))
            )
            for o in options:
                self.assertIs(o.external_storage.session, rt.session)
            rt.bind(plan)  # the same plan again keeps the session
            other = dataclasses.replace(config, block_cache_bytes=1)
            options[0].external_storage = RocksDBStorageFactory(other, "m.a")
            with self.assertRaisesRegex(RuntimeError, "config"):
                rt.bind(plan)
        finally:
            rt.close()

    def test_close_releases_the_working_db_on_errors(self):
        from tzrec_ext.rocksdb import RocksDBSession

        rt = rocksdb_util.create_rocksdb_runtime(
            self.train_config.rocksdb_config, "model", "eval"
        )
        with self.assertRaisesRegex(ValueError, "boom"):
            try:
                rt.session = RocksDBSession(_backend_config(), rt._new_work_dir())
                self.assertTrue(rt.session.get_or_create_namespace_ids(["t"]))
                work = rt.session.work_dir
                self.assertTrue(os.path.isdir(work))
                raise ValueError("boom")
            finally:
                rt.close()
        self.assertIsNone(rt.session)
        self.assertFalse(os.path.exists(work))

    def test_train_preserves_other_working_dbs(self):
        from tzrec_ext.rocksdb import RocksDBSession

        rt = rocksdb_util.RocksDBRuntime(
            self.train_config.rocksdb_config, "model", "eval"
        )
        existing = ["eval-1-2", "train-1-2"]
        for name in existing:
            os.makedirs(os.path.join(rt.rank_dir, name))
        rt = rocksdb_util.RocksDBRuntime(
            self.train_config.rocksdb_config, "model", "train"
        )
        try:
            self.assertEqual(sorted(os.listdir(rt.rank_dir)), existing)
            rt.session = RocksDBSession(_backend_config(), rt._new_work_dir())
            self.assertTrue(rt.session.get_or_create_namespace_ids(["t"]))
            work = rt.session.work_dir
            self.assertTrue(os.path.isdir(work))
        finally:
            rt.close()
        self.assertFalse(os.path.exists(work))
        self.assertEqual(sorted(os.listdir(rt.rank_dir)), existing)

    @parameterized.expand(
        [("train",), ("eval",), ("predict_checkpoint",), ("export",)],
        name_func=parameterized_name_func,
    )
    def test_parallel_checkpoint_without_optimizer(self, mode):
        config = self.train_config.rocksdb_config
        runtime = rocksdb_util.RocksDBRuntime(config, self.test_dir, mode)
        self.assertFalse(runtime.use_parallel_checkpoint())
        runtime.groups = [mock.Mock()]
        runtime.session = mock.Mock()
        runtime.session.parallel_checkpoint_load.return_value = nullcontext()
        manager = checkpoint_util.CheckpointManager(self.test_dir, rocksdb=runtime)
        self.addCleanup(manager.close)
        with mock.patch.object(checkpoint_util, "restore_model"):
            manager.restore("model.ckpt-1", nn.Linear(1, 1))
            config.enable_parallel_checkpoint = False
            manager.restore("model.ckpt-2", nn.Linear(1, 1))
        runtime.session.parallel_checkpoint_load.assert_called_once_with()

    def test_distributed_checkpoint_directory(self):
        torch.multiprocessing.spawn(
            _save_distributed_checkpoint,
            args=(os.path.abspath(self.test_dir),),
            nprocs=2,
        )
        root = Path(self.test_dir)
        self.assertTrue((root / "model.ckpt-1" / "_SUCCESS").exists())
        self.assertCountEqual(os.listdir(root / "model.ckpt-2"), ["0", "1"])

    def test_parallel_checkpoint_publication_and_restore(self):
        config = self.train_config.rocksdb_config
        runtime = rocksdb_util.RocksDBRuntime(config, self.test_dir, "train")
        os.makedirs(runtime.rank_dir)
        runtime.session = mock.Mock()
        runtime.session.io_phase.return_value = nullcontext()
        runtime.session.parallel_checkpoint_export.return_value = nullcontext()
        runtime.groups = [mock.Mock(spec=["flush"])]
        events = []

        @contextmanager
        def load_scope():
            events.append("enter")
            yield
            events.append("exit")

        runtime.session.parallel_checkpoint_load.side_effect = load_scope
        manager = checkpoint_util.CheckpointManager(self.test_dir, rocksdb=runtime)
        self.addCleanup(manager.close)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        target = Path(self.test_dir) / "model.ckpt-7"
        with mock.patch.object(checkpoint_util, "has_dynamicemb", False):
            path = manager.save(7, model, optimizer)
            self.assertEqual(Path(path), target)
            self.assertTrue((target / "_SUCCESS").is_file())
            self.assertTrue((target / "model" / ".metadata").is_file())
            expected = model.weight.detach().clone()
            with torch.no_grad():
                model.weight.zero_()
            model.register_load_state_dict_post_hook(lambda *_: events.append("load"))
            manager.restore(path, model, optimizer)
            self.assertEqual(events, ["enter", "load", "exit"])
            torch.testing.assert_close(model.weight, expected)
        runtime.session.parallel_checkpoint_export.assert_called_once_with()
        runtime.session.parallel_checkpoint_load.assert_called_once()
        self.assertEqual(os.listdir(runtime.rank_dir), [])
        failed = target.parent / "model.ckpt-8"
        with mock.patch.object(
            checkpoint_util, "save_model", side_effect=OSError("write failed")
        ) as save:
            with self.assertRaisesRegex(OSError, "write failed"):
                manager.save(8, model, optimizer)
            self.assertEqual(Path(save.call_args.args[0]), failed)
        self.assertFalse(failed.exists())
        writer = mock.MagicMock()
        writer.__exit__.side_effect = RuntimeError("worker failed")
        runtime.session.parallel_checkpoint_export.return_value = writer
        with (
            mock.patch.object(checkpoint_util, "save_model"),
            self.assertRaisesRegex(RuntimeError, "worker failed"),
        ):
            manager.save(8, model, optimizer)
        self.assertFalse(failed.exists())
        runtime.groups[0].flush()
        runtime.groups[0].flush.assert_called_once()
        with self.assertRaises(FileExistsError):
            manager.save(7, model, optimizer)
        self.assertTrue((target / "_SUCCESS").exists())
        self.assertEqual(os.listdir(runtime.rank_dir), [])

    def test_parallel_checkpoint_skips_only_managed_flushes(self):
        config = self.train_config.rocksdb_config
        runtime = rocksdb_util.RocksDBRuntime(config, self.test_dir, "train")
        managed, other = mock.Mock(), mock.Mock()
        runtime.groups = [managed]
        runtime.session = mock.Mock()
        runtime.session.io_phase.return_value = nullcontext()
        runtime.session.parallel_checkpoint_export.return_value = nullcontext()
        manager = checkpoint_util.CheckpointManager(self.test_dir, rocksdb=runtime)
        self.addCleanup(manager.close)

        def flush(*_, **kwargs):
            managed.flush()
            other.flush()

        model = nn.Linear(1, 1)
        model.register_state_dict_pre_hook(flush)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        with (
            mock.patch.object(checkpoint_util, "_save_dcp"),
            mock.patch.object(checkpoint_util, "has_dynamicemb", True),
            mock.patch.object(
                checkpoint_util, "get_dynamicemb_modules", return_value=[managed, other]
            ),
            mock.patch.dict(
                "sys.modules",
                {"dynamicemb.dump_load": SimpleNamespace(DynamicEmbDump=flush)},
            ),
        ):
            config.enable_parallel_checkpoint = False
            manager.save(1, model, optimizer)
            self.assertEqual(managed.flush.call_count, 2)
            config.ClearField("enable_parallel_checkpoint")
            manager.save(2, model)
            manager.save(3, model, optimizer)
            self.assertEqual(managed.flush.call_count, 2)
            self.assertEqual(other.flush.call_count, 6)
            managed.flush()
            self.assertEqual(managed.flush.call_count, 3)

    def test_checkpoint_save_scope_uses_the_bound_background_io_rate(self):
        from tzrec_ext.rocksdb import RocksDBSession

        rt = rocksdb_util.RocksDBRuntime(
            self.train_config.rocksdb_config, self.test_dir, "train"
        )
        self.addCleanup(rt.close)
        manager = checkpoint_util.CheckpointManager(self.test_dir, rocksdb=rt)
        self.addCleanup(manager.close)
        model = nn.Linear(1, 1)

        with mock.patch("tzrec.utils.checkpoint_util.save_model"):
            unbound_checkpoint = manager.save(1, model)
        self.assertTrue(os.path.isfile(os.path.join(unbound_checkpoint, "_SUCCESS")))

        config = dataclasses.replace(
            _backend_config(),
            background_io_base_rate_mib_per_sec=96,
            background_io_max_rate_mib_per_sec=512,
        )
        session = RocksDBSession(config, os.path.join(self.test_dir, "working"))
        rt.session = session
        db = session.db
        self.assertEqual(db.background_io_rate, 96 << 20)

        def save_model(*_):
            self.assertEqual(db.background_io_rate, 512 << 20)
            self.assertEqual(session.writeback_source, "checkpoint")

        with mock.patch(
            "tzrec.utils.checkpoint_util.save_model", side_effect=save_model
        ):
            bound_checkpoint = manager.save(2, model)
        self.assertTrue(os.path.isfile(os.path.join(bound_checkpoint, "_SUCCESS")))
        self.assertEqual(db.background_io_rate, 96 << 20)
        self.assertEqual(session.writeback_source, "train")

    @mark_ci_scope("gpu")
    @unittest.skipUnless(checkpoint_util.has_dynamicemb, "DynamicEmb is required.")
    def test_checkpoint_restore_scope_replaces_the_db_only_for_dynamicemb(self):
        from tzrec_ext.rocksdb import RocksDBSession

        rt = rocksdb_util.RocksDBRuntime(
            self.train_config.rocksdb_config, self.test_dir, "train"
        )
        self.addCleanup(rt.close)
        session = RocksDBSession(
            _backend_config(), os.path.join(self.test_dir, "warmup")
        )
        rt.session = session
        group = mock.Mock()
        rt.groups = [group]
        warmup_namespaces = session.get_or_create_namespace_ids(["warmup"])
        old_db = session.db
        manager = checkpoint_util.CheckpointManager(self.test_dir, rocksdb=rt)
        self.addCleanup(manager.close)

        checkpoint_dir = os.path.join(self.test_dir, "model.ckpt-1")
        model = nn.Linear(1, 1)
        save(model.state_dict(), checkpoint_id=os.path.join(checkpoint_dir, "model"))

        def load_dynamicemb(*_, **__):
            group.reset_cache_states.assert_called_once_with()
            group.tables.reset_for_new_working_db.assert_called_once_with()
            self.assertEqual(session.all_namespaces(), {})
            self.assertTrue(old_db.closed)

        with mock.patch(
            "dynamicemb.dump_load.DynamicEmbLoad", side_effect=load_dynamicemb
        ) as load_embeddings:
            manager.restore(checkpoint_dir, model)
            self.assertEqual(session.all_namespaces(), warmup_namespaces)
            group.reset_cache_states.assert_not_called()
            load_embeddings.assert_not_called()

            os.makedirs(os.path.join(checkpoint_dir, "dynamicemb"))
            manager.restore(checkpoint_dir, model)
            load_embeddings.assert_called_once()

    @mark_ci_scope("gpu")
    @unittest.skipUnless(checkpoint_util.has_dynamicemb, "DynamicEmb is required.")
    def test_attach_requires_nine_rocksdb_cache(self):
        from dynamicemb.state.storage_layout import (
            CachePolicy,
            StorageLayout,
            StorageTier,
        )
        from tzrec_ext.rocksdb.storage import RocksDBStorage, RocksDBStorageFactory

        rt = rocksdb_util.RocksDBRuntime(
            self.train_config.rocksdb_config, self.test_dir, "train"
        )
        self.addCleanup(rt.close)
        opt = SimpleNamespace(
            external_storage=RocksDBStorageFactory(_backend_config(), "m.t")
        )
        storage = mock.create_autospec(RocksDBStorage, instance=True)
        storage.namespaces = ["m.t"]
        storage.namespace_ids = [1]

        bad_cases = [
            (
                SimpleNamespace(),
                object(),
                StorageLayout(StorageTier.HBM | StorageTier.EXTERNAL, CachePolicy.NINE),
            ),
            (
                storage,
                None,
                StorageLayout(StorageTier.EXTERNAL, None),
            ),
            (
                storage,
                object(),
                StorageLayout(
                    StorageTier.HBM | StorageTier.DDR | StorageTier.EXTERNAL,
                    CachePolicy.INCLUSIVE,
                ),
            ),
        ]
        for tables, cache, layout in bad_cases:
            fake_mod = SimpleNamespace(
                _dynamicemb_options=[opt],
                table_names=["t"],
                tables=tables,
                cache=cache,
                _storage_layout=layout,
            )
            with (
                mock.patch(
                    "dynamicemb.dump_load.get_dynamic_emb_module",
                    return_value=[fake_mod],
                ),
                self.assertRaisesRegex(RuntimeError, "NINE GPU cache"),
            ):
                rt.attach(nn.Linear(1, 1))

        good_cache = object()
        good_mod = SimpleNamespace(
            _dynamicemb_options=[opt],
            table_names=["t"],
            tables=storage,
            cache=good_cache,
            _storage_layout=StorageLayout(
                StorageTier.HBM | StorageTier.EXTERNAL, CachePolicy.NINE
            ),
        )
        with mock.patch(
            "dynamicemb.dump_load.get_dynamic_emb_module",
            return_value=[good_mod],
        ):
            rt.attach(nn.Linear(1, 1))
        storage.bind_cache.assert_called_once_with(good_cache)
        self.assertEqual(rt.groups, [good_mod])

    def test_resolve_prefetch_targets_and_submit(self):
        from torch.nn.parallel import DistributedDataParallel
        from torchrec.distributed.train_pipeline.runtime_forwards import (
            PipelinedForward,
        )

        self.assertTrue(train_pb2.RocksDBConfig(root_dir="/tmp").enable_prefetch)
        self.assertFalse(
            train_pb2.RocksDBConfig(
                root_dir="/tmp", enable_prefetch=False
            ).enable_prefetch
        )

        runtime = rocksdb_util.RocksDBRuntime(
            self.train_config.rocksdb_config, self.test_dir, "train"
        )
        feat_offsets_1 = torch.tensor([0, 1], dtype=torch.int64)
        feat_offsets_2 = torch.tensor([0, 2], dtype=torch.int64)
        rocksdb_group_1 = SimpleNamespace(
            tables=mock.Mock(), feature_offsets=feat_offsets_1, training=True
        )
        rocksdb_group_2 = SimpleNamespace(
            tables=mock.Mock(), feature_offsets=feat_offsets_2, training=False
        )
        other_group = SimpleNamespace(tables=mock.Mock())
        runtime.groups = [rocksdb_group_1, rocksdb_group_2]

        split_fn = mock.Mock(side_effect=lambda kjt: [kjt[0], kjt[1], kjt[2], kjt[3]])

        inner_lookup = SimpleNamespace(
            _group_features=split_fn,
            _emb_modules=[
                SimpleNamespace(emb_module=other_group),
                SimpleNamespace(emb_module=rocksdb_group_1),
                SimpleNamespace(emb_module=rocksdb_group_2),
                SimpleNamespace(emb_module=rocksdb_group_1),
            ],
            grouped_configs=[
                SimpleNamespace(has_feature_processor=False),
                SimpleNamespace(has_feature_processor=False),
                SimpleNamespace(has_feature_processor=False),
                SimpleNamespace(has_feature_processor=True),
            ],
        )
        ddp_lookup = mock.Mock(spec=DistributedDataParallel)
        ddp_lookup.module = inner_lookup

        pipelined_fwd = mock.Mock(spec=PipelinedForward)
        pipelined_fwd.name = "ebc"
        pipelined_module = SimpleNamespace(forward=pipelined_fwd, _lookups=[ddp_lookup])
        plain_module = SimpleNamespace(forward=lambda x: x, _lookups=[inner_lookup])

        targets = runtime.resolve_prefetch_targets([pipelined_module, plain_module])
        self.assertEqual(list(targets.keys()), ["ebc"])
        self.assertEqual(len(targets["ebc"]), 2)
        self.assertEqual(
            [(t.lookup_index, t.emb_index) for t in targets["ebc"]],
            [(0, 1), (0, 2)],
        )
        self.assertIs(targets["ebc"][0].group, rocksdb_group_1)
        self.assertIs(targets["ebc"][1].group, rocksdb_group_2)

        with self.assertLogs(rocksdb_util.logger, level="WARNING"):
            self.assertEqual(runtime.resolve_prefetch_targets([plain_module]), {})

        fake_values_1 = torch.tensor([1, 2], dtype=torch.int64)
        fake_offsets_1 = torch.tensor([0, 2], dtype=torch.int64)
        fake_kjt_1 = SimpleNamespace(
            values=lambda: fake_values_1,
            offsets=lambda: fake_offsets_1,
        )
        fake_values_2 = torch.tensor([3, 4], dtype=torch.int64)
        fake_offsets_2 = torch.tensor([0, 2], dtype=torch.int64)
        fake_kjt_2 = SimpleNamespace(
            values=lambda: fake_values_2,
            offsets=lambda: fake_offsets_2,
        )
        runtime.submit_prefetch(
            "batch-1", [["f0", fake_kjt_1, fake_kjt_2, "f3"]], targets["ebc"]
        )
        split_fn.assert_called_once()
        rocksdb_group_1.tables.submit_prefetch.assert_called_once_with(
            "batch-1", fake_values_1, fake_offsets_1, feat_offsets_1, with_opt=True
        )
        rocksdb_group_2.tables.submit_prefetch.assert_called_once_with(
            "batch-1", fake_values_2, fake_offsets_2, feat_offsets_2, with_opt=False
        )

    def test_create_train_pipeline_rocksdb_prefetch_gating_and_forward(self):
        from contextlib import nullcontext

        from torchrec.distributed.types import NoWait, ShardedModule

        sharded = mock.Mock(spec=ShardedModule)
        model = SimpleNamespace(
            module=sharded,
            device=torch.device("cuda:0"),
            training=True,
        )
        optimizer = mock.Mock()
        session = SimpleNamespace(
            prefetch_scope=mock.MagicMock(),
            drain_prefetch=mock.Mock(),
        )
        runtime = SimpleNamespace(
            config=train_pb2.RocksDBConfig(root_dir="/tmp", enable_prefetch=True),
            session=session,
            resolve_prefetch_targets=mock.Mock(return_value={"m0": ["t0"]}),
            submit_prefetch=mock.Mock(),
        )

        # Enabled for train, eval (optimizer=None), and predict on CUDA.
        with mock.patch("torch.cuda.Stream", return_value=mock.Mock()):
            pipeline = dist_util.create_train_pipeline(
                model, optimizer, rocksdb=runtime
            )
            pipeline_2 = dist_util.create_train_pipeline(
                model, optimizer, rocksdb=runtime
            )
            self.assertIsInstance(pipeline, dist_util.TrainPipelineSparseDist)
            self.assertIs(pipeline._rocksdb, runtime)
            self.assertGreater(
                pipeline_2._prefetch_pipeline_id, pipeline._prefetch_pipeline_id
            )
            self.assertIs(
                dist_util.create_train_pipeline(model, None, rocksdb=runtime)._rocksdb,
                runtime,
            )
            self.assertIs(
                dist_util.PredictPipelineSparseDist(
                    model, None, model.device, rocksdb=runtime
                )._rocksdb,
                runtime,
            )

            # Disabled when enable_prefetch=False or on CPU.
            disabled_runtime = SimpleNamespace(
                config=train_pb2.RocksDBConfig(root_dir="/tmp", enable_prefetch=False),
                session=session,
            )
            self.assertIsNone(
                dist_util.create_train_pipeline(
                    model, optimizer, rocksdb=disabled_runtime
                )._rocksdb
            )
            self.assertIsNone(
                dist_util.PredictPipelineSparseDist(
                    model, None, model.device, rocksdb=disabled_runtime
                )._rocksdb
            )
        cpu_model = SimpleNamespace(module=sharded, device=torch.device("cpu"))
        self.assertIsNone(
            dist_util.create_train_pipeline(
                cpu_model, optimizer, rocksdb=runtime
            )._rocksdb
        )
        self.assertIsNone(
            dist_util.PredictPipelineSparseDist(
                cpu_model, None, torch.device("cpu"), rocksdb=runtime
            )._rocksdb
        )

        # Forward runs wait_sparse_data_dist on next_context (even in eval mode),
        # waits only mapped RocksDB modules with stream handoff, leaves non-RocksDB
        # requests lazy, and wraps current forward in prefetch_scope(contexts[0]).
        events = []
        request_0 = mock.Mock()
        inputs_0 = mock.Mock()
        request_0.wait.side_effect = lambda: (events.append("wait:m0"), inputs_0)[1]
        request_1 = mock.Mock()
        splits_awaitable = mock.Mock()
        splits_awaitable.wait.side_effect = lambda: (
            events.append("splits_wait"),
            [request_0, request_1],
        )[1]

        @rocksdb_util.contextmanager
        def scope(batch_key):
            events.append(("enter", batch_key))
            try:
                yield
            finally:
                events.append(("exit", batch_key))

        session.prefetch_scope = scope
        runtime.submit_prefetch.side_effect = lambda batch_key, inputs, targets: (
            events.append(("submit", batch_key, inputs, targets))
        )
        fwd_fn = mock.Mock(
            side_effect=lambda b: (events.append(("fwd", b)), (torch.tensor(0.0), b))[1]
        )
        model.training = False
        with mock.patch("torch.cuda.Stream", return_value=mock.Mock()):
            pipe = dist_util.TrainPipelineSparseDist(
                model,
                optimizer,
                torch.device("cuda:0"),
                custom_model_fwd=fwd_fn,
                rocksdb=runtime,
            )
        pipe._pipelined_modules = []
        pipe.contexts = [
            SimpleNamespace(index=10, input_dist_tensors_requests={}),
            SimpleNamespace(
                index=11,
                input_dist_tensors_requests={},
                fused_splits_awaitables=[(["m0", "m1"], splits_awaitable)],
                input_dist_splits_requests={"k": "v"},
            ),
        ]
        data_dist_stream = mock.Mock()
        cur_stream = mock.Mock()
        pipe._data_dist_stream = data_dist_stream
        pipe._stream_context = mock.Mock(side_effect=lambda s: nullcontext())
        with mock.patch("torch.cuda.current_stream", return_value=cur_stream):
            pipe._forward_with_rocksdb_prefetch("batch10")
        self.assertEqual(pipe.contexts[1].fused_splits_awaitables, [])
        self.assertEqual(pipe.contexts[1].input_dist_splits_requests, {})
        self.assertIsInstance(
            pipe.contexts[1].input_dist_tensors_requests["m0"], NoWait
        )
        self.assertIs(pipe.contexts[1].input_dist_tensors_requests["m1"], request_1)
        request_1.wait.assert_not_called()
        cur_stream.wait_stream.assert_called_once_with(data_dist_stream)
        inputs_0.record_stream.assert_called_once_with(cur_stream)
        pipe._stream_context.assert_called_with(data_dist_stream)
        pid = pipe._prefetch_pipeline_id
        self.assertEqual(
            events,
            [
                "splits_wait",
                "wait:m0",
                ("submit", (pid, 11), inputs_0, ["t0"]),
                ("enter", (pid, 10)),
                ("fwd", "batch10"),
                ("exit", (pid, 10)),
            ],
        )

    @mark_ci_scope("gpu")
    @unittest.skipUnless(
        torch.cuda.is_available() and checkpoint_util.has_dynamicemb,
        "CUDA and DynamicEmb are required.",
    )
    def test_rocksdb_prefetch_gpu_training_parity(self):
        import torch.distributed as dist
        from dynamicemb import (
            DynamicEmbInitializerArgs,
            DynamicEmbInitializerMode,
            DynamicEmbScoreStrategy,
            DynamicEmbTableOptions,
        )
        from dynamicemb.planner import DynamicEmbParameterSharding
        from dynamicemb.shard import DynamicEmbeddingBagCollectionSharder
        from torchrec.distributed.embedding_types import EmbeddingComputeKernel
        from torchrec.distributed.planner import (
            EmbeddingShardingPlanner,
            Topology,
        )
        from torchrec.distributed.planner.types import ParameterConstraints
        from torchrec.distributed.types import (
            ModuleSharder,
            ShardingEnv,
            ShardingType,
        )
        from torchrec.modules.embedding_configs import EmbeddingBagConfig
        from torchrec.modules.embedding_modules import EmbeddingBagCollection
        from torchrec.optim.apply_optimizer_in_backward import (
            apply_optimizer_in_backward,
        )
        from torchrec.optim.keyed import CombinedOptimizer, KeyedOptimizerWrapper
        from torchrec.optim.optimizers import SGD, in_backward_optimizer_filter
        from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
        from torchrec.streamable import Pipelineable
        from tzrec_ext.rocksdb.storage import RocksDBStorageFactory

        device = torch.device("cuda:0")
        started_pg = False
        if not dist.is_initialized():
            dist.init_process_group(
                "gloo", store=dist.HashStore(), rank=0, world_size=1
            )
            started_pg = True

        class _ToyBatch(Pipelineable):
            def __init__(self, kjt: KeyedJaggedTensor, labels: torch.Tensor):
                self.kjt = kjt
                self.labels = labels

            def to(self, device: torch.device, non_blocking: bool = False):
                return _ToyBatch(
                    self.kjt.to(device, non_blocking=non_blocking),
                    self.labels.to(device, non_blocking=non_blocking),
                )

            def pin_memory(self):
                return _ToyBatch(self.kjt.pin_memory(), self.labels.pin_memory())

            def record_stream(self, stream: torch.Stream) -> None:
                self.kjt.record_stream(stream)
                self.labels.record_stream(stream)

        class _ToyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.ebc = EmbeddingBagCollection(
                    tables=[
                        EmbeddingBagConfig(
                            name="t0",
                            embedding_dim=8,
                            num_embeddings=8192,
                            feature_names=["f0"],
                        )
                    ],
                    device=torch.device("meta"),
                )
                self.head = nn.Linear(8, 1)

            def forward(self, batch: _ToyBatch):
                pooled = self.ebc(batch.kjt)["f0"]
                pred = self.head(pooled).squeeze(-1)
                loss = ((pred - batch.labels) ** 2).mean()
                return loss, (loss, pred)

        def _run(enable_prefetch: bool):
            torch.manual_seed(1234)
            torch.cuda.manual_seed_all(1234)
            run_dir = os.path.join(self.test_dir, f"prefetch_{int(enable_prefetch)}")
            rocksdb_cfg = train_pb2.RocksDBConfig(
                root_dir=os.path.join(run_dir, "db"),
                async_writeback=True,
                enable_row_cache=True,
                row_cache_admit_prob=1.0,
                enable_prefetch=enable_prefetch,
            )
            runtime = rocksdb_util.RocksDBRuntime(rocksdb_cfg, run_dir, "train")
            try:
                model = _ToyModel()
                apply_optimizer_in_backward(
                    SGD, list(model.ebc.parameters()), {"lr": 0.1}
                )
                backend_cfg = dataclasses.replace(
                    _backend_config(),
                    async_writeback=True,
                    row_cache_admit_prob=1.0,
                )
                table_options = DynamicEmbTableOptions(
                    dim=8,
                    max_capacity=2048,
                    index_type=torch.int64,
                    embedding_dtype=torch.float32,
                    device_id=0,
                    score_strategy=DynamicEmbScoreStrategy.STEP,
                    caching=True,
                    local_hbm_for_values=1 << 8,
                    initializer_args=DynamicEmbInitializerArgs(
                        mode=DynamicEmbInitializerMode.CONSTANT, value=0.25
                    ),
                    external_storage=RocksDBStorageFactory(
                        backend_cfg, "ebc.t0", row_cache_bytes=64 << 10
                    ),
                )
                sharder = DynamicEmbeddingBagCollectionSharder(
                    fused_params={"learning_rate": 0.1}
                )
                planner = EmbeddingShardingPlanner(
                    topology=Topology(world_size=1, compute_device="cuda"),
                    constraints={
                        "t0": ParameterConstraints(
                            sharding_types=[ShardingType.ROW_WISE.value],
                            compute_kernels=["fused"],
                        )
                    },
                )
                plan = planner.collective_plan(
                    model, [cast(ModuleSharder[nn.Module], sharder)], dist.group.WORLD
                )
                orig = plan.plan["ebc"]["t0"]
                plan.plan["ebc"]["t0"] = DynamicEmbParameterSharding(
                    sharding_spec=orig.sharding_spec,
                    sharding_type=orig.sharding_type,
                    ranks=orig.ranks,
                    compute_kernel=EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value,
                    dynamicemb_options=table_options,
                )
                runtime.bind(plan)
                dmp = dist_util.DistributedModelParallel(
                    model,
                    env=ShardingEnv.from_process_group(dist.group.WORLD),
                    device=device,
                    plan=plan,
                    sharders=[cast(ModuleSharder[nn.Module], sharder)],
                )
                runtime.attach(dmp)
                # Pre-seed distinct cold rows in RocksDB and touch >4096 keys
                # across 8 steps so prefetch serves persisted values while
                # triggering real GPU cache writeback and RocksDB eviction.
                storage = runtime.groups[0].tables
                seed_count = 1024
                seed_keys = torch.arange(
                    0, seed_count, dtype=torch.int64, device=device
                )
                seed_table_ids = torch.zeros_like(seed_keys)
                seed_values = torch.linspace(
                    0.1,
                    1.6,
                    seed_count * storage.max_value_dim(),
                    device=device,
                ).view(seed_count, storage.max_value_dim())
                seed_scores = torch.ones_like(seed_keys)
                storage.insert(seed_keys, seed_table_ids, seed_values, seed_scores)
                runtime.session.db.drain_writes()

                dense_params = dict(
                    in_backward_optimizer_filter(dmp.named_parameters())
                )
                dense_opt = KeyedOptimizerWrapper(
                    dense_params, lambda p: torch.optim.SGD(p, lr=0.1)
                )
                opt = CombinedOptimizer([dmp.fused_optimizer, dense_opt])

                batches = []
                batch_keys = 1024
                for step in range(8):
                    values = torch.tensor(
                        [(step * 800 + j) % 6400 for j in range(batch_keys)],
                        dtype=torch.int64,
                    )
                    kjt = KeyedJaggedTensor.from_lengths_sync(
                        keys=["f0"],
                        values=values,
                        lengths=torch.ones(batch_keys, dtype=torch.int64),
                    )
                    labels = torch.linspace(0.0, 1.0, batch_keys)
                    batches.append(_ToyBatch(kjt, labels))

                losses = []
                pipeline = dist_util.create_train_pipeline(dmp, opt, rocksdb=runtime)
                batch_iter = iter(batches)
                while True:
                    try:
                        loss, _ = pipeline.progress(batch_iter)
                    except StopIteration:
                        break
                    runtime.evict()
                    losses.append(float(loss.detach().cpu()))
                runtime.session.drain_prefetch()
                train_counters = dict(runtime.session.metrics.counters)
                head_weight = dmp.module.head.weight.detach().cpu().clone()

                # Exercise eval and predict pipelines (CopyMode.EMBEDDING,
                # with_opt=False) over cold + hot keys on the same model.
                dmp.eval()
                eval_batches = batches[:4]
                eval_preds = []
                with torch.no_grad():
                    eval_pipe = dist_util.create_train_pipeline(
                        dmp, None, rocksdb=runtime
                    )
                    eval_iter = iter(eval_batches)
                    while True:
                        try:
                            _, pred = eval_pipe.progress(eval_iter)
                        except StopIteration:
                            break
                        eval_preds.append(pred.detach().cpu())
                after_eval_calls = runtime.session.metrics.counters.get(
                    "prefetch_submit_calls", 0
                )

                predict_preds = []
                with torch.no_grad():
                    pred_pipe = dist_util.PredictPipelineSparseDist(
                        dmp, None, device, execute_all_batches=True, rocksdb=runtime
                    )
                    pred_iter = iter(eval_batches)
                    while True:
                        try:
                            _, pred = pred_pipe.progress(pred_iter)
                        except StopIteration:
                            break
                        predict_preds.append(pred.detach().cpu())
                after_predict_calls = runtime.session.metrics.counters.get(
                    "prefetch_submit_calls", 0
                )
                return (
                    losses,
                    head_weight,
                    train_counters,
                    eval_preds,
                    after_eval_calls,
                    predict_preds,
                    after_predict_calls,
                )
            finally:
                runtime.close()

        try:
            (
                losses_off,
                weights_off,
                counters_off,
                eval_off,
                eval_calls_off,
                pred_off,
                pred_calls_off,
            ) = _run(False)
            (
                losses_on,
                weights_on,
                counters_on,
                eval_on,
                eval_calls_on,
                pred_on,
                pred_calls_on,
            ) = _run(True)
            train_calls_on = counters_on.get("prefetch_submit_calls", 0)
            self.assertEqual(counters_off.get("prefetch_submit_calls", 0), 0)
            self.assertEqual(eval_calls_off, 0)
            self.assertEqual(pred_calls_off, 0)
            self.assertEqual(train_calls_on, 7)
            self.assertEqual(eval_calls_on - train_calls_on, 3)
            self.assertEqual(pred_calls_on - eval_calls_on, 3)
            self.assertGreater(counters_on.get("train_insert_calls", 0), 1)
            self.assertGreater(counters_on.get("maintenance_deleted", 0), 0)
            self.assertEqual(len(losses_off), 8)
            self.assertEqual(len(losses_on), 8)
            for a, b in zip(losses_off, losses_on):
                self.assertAlmostEqual(a, b, places=6)
            torch.testing.assert_close(weights_on, weights_off, atol=0.0, rtol=0.0)
            self.assertEqual(len(eval_off), 4)
            self.assertEqual(len(eval_on), 4)
            for a, b in zip(eval_off, eval_on):
                torch.testing.assert_close(b, a, atol=0.0, rtol=0.0)
            self.assertEqual(len(pred_off), 4)
            self.assertEqual(len(pred_on), 4)
            for a, b in zip(pred_off, pred_on):
                torch.testing.assert_close(b, a, atol=0.0, rtol=0.0)
        finally:
            if started_pg:
                dist.destroy_process_group()


class SharedStorageTest(unittest.TestCase):
    """Shared resources reserved per rank for RocksDB planning."""

    def setUp(self):
        try:
            import tzrec_ext.rocksdb  # noqa: F401
        except ImportError:
            self.skipTest("tzrec_ext.rocksdb is not installed")

    def test_shared_storage(self):
        from tzrec_ext.rocksdb import disk_overheads

        shared = rocksdb_util.shared_storage(local_world_size=1)
        backend = rocksdb_util.backend_config(1, import_budget_bytes=0)
        self.assertTrue(backend.async_writeback)
        self.assertEqual(backend.score_cache_bytes, 1 << 30)
        self.assertEqual(shared.hbm, 0)
        # 1 GiB block + 1 GiB memtable + 256M staging + 256M async + 768M score.
        self.assertEqual(shared.ddr, 13 * (1 << 28))
        self.assertEqual(shared.ssd, disk_overheads(backend))
        minimal_cfg = train_pb2.RocksDBConfig(
            root_dir="/tmp", async_writeback=False, score_cache_bytes_per_rank=0
        )
        minimal_backend = rocksdb_util.backend_config(
            1, import_budget_bytes=0, config=minimal_cfg
        )
        self.assertFalse(minimal_backend.async_writeback)
        self.assertEqual(minimal_backend.score_cache_bytes, 0)
        minimal_ddr = rocksdb_util.shared_storage(1, minimal_cfg).ddr
        self.assertEqual(minimal_ddr, 9 * (1 << 28))
        tuned = train_pb2.RocksDBConfig(
            root_dir="/tmp",
            num_db_shards_per_rank=2,
            async_writeback=True,
            score_cache_bytes_per_rank=3000,
            score_cache_bucket_capacity=12,
            write_buffer_bytes_per_rank=2 << 30,
            block_cache_data_bytes_per_rank=3 << 30,
        )
        tuned_storage = rocksdb_util.shared_storage(1, tuned)
        # Each DB has 1500 bytes of score budget, fitting four 12-entry buckets.
        self.assertEqual(
            tuned_storage.ddr,
            minimal_ddr + (3 << 30) + (512 << 20) + 2 * 4 * 12 * 24,
        )
        tuned.ClearField("write_buffer_bytes_per_rank")
        self.assertGreater(
            tuned_storage.ssd,
            rocksdb_util.shared_storage(1, tuned).ssd,
        )

    @parameterized.expand(
        [("master_default", 32, None, 16), ("shard_floor", 8, 8, 8)],
        name_func=parameterized_name_func,
    )
    def test_default_backend_io_threads(self, _, cpus, num_shards, expected):
        config = (
            train_pb2.RocksDBConfig(root_dir="/tmp", num_db_shards_per_rank=num_shards)
            if num_shards is not None
            else None
        )
        with mock.patch("os.sched_getaffinity", return_value=set(range(cpus))):
            backend = rocksdb_util.backend_config(
                2,
                import_budget_bytes=64 << 20,
                config=config,
            )
        self.assertEqual(backend.io_threads, expected)

    def test_io_config_sets_rank_budget_and_increases_per_database_ssd_reserve(self):
        config = train_pb2.RocksDBConfig(
            root_dir="/tmp",
            num_db_shards_per_rank=4,
            io_threads_per_rank=24,
            sst_block_size_bytes=2048,
            block_align=True,
            use_direct_reads=True,
            direct_read_alignment_bytes=512,
            background_io_base_rate_per_rank_mib_per_sec=96,
            background_io_max_rate_per_rank_mib_per_sec=512,
        )
        with mock.patch("os.sched_getaffinity", return_value=set(range(16))):
            backend = rocksdb_util.backend_config(
                1,
                import_budget_bytes=64 << 20,
                config=config,
            )
            override_backend = rocksdb_util.backend_config(
                1,
                import_budget_bytes=64 << 20,
                config=train_pb2.RocksDBConfig(
                    root_dir="/tmp",
                    num_db_shards_per_rank=4,
                    max_background_jobs_per_rank=24,
                ),
            )
            sharded = rocksdb_util.shared_storage(1, config)
            baseline = rocksdb_util.shared_storage(1)
        self.assertEqual(backend.max_background_jobs, 16)
        self.assertEqual(override_backend.max_background_jobs, 24)
        self.assertEqual(backend.io_threads, 24)
        self.assertEqual(backend.num_db_shards, 4)
        self.assertEqual(backend.sst_block_size_bytes, 2048)
        self.assertTrue(backend.block_align)
        self.assertTrue(backend.use_direct_reads)
        self.assertEqual(backend.direct_read_alignment_bytes, 512)
        self.assertEqual(backend.background_io_base_rate_mib_per_sec, 96)
        self.assertEqual(backend.background_io_max_rate_mib_per_sec, 512)
        self.assertTrue(backend.async_writeback)
        self.assertEqual(
            sharded.ddr,
            baseline.ddr + 3 * rocksdb_util.STAGING_BUFFER_BYTES,
        )
        self.assertGreater(sharded.ssd, baseline.ssd)

    @parameterized.expand(
        [
            ("zero_sst_block_size", {"sst_block_size_bytes": 0}, "SST block size"),
            (
                "zero_write_buffer",
                {"write_buffer_bytes_per_rank": 0},
                "write_buffer_bytes_per_rank",
            ),
            (
                "negative_admit_prob",
                {"row_cache_admit_prob": -0.1},
                "row_cache_admit_prob",
            ),
            (
                "admit_prob_above_one",
                {"row_cache_admit_prob": 1.1},
                "row_cache_admit_prob",
            ),
            (
                "too_few_background_jobs",
                {"num_db_shards_per_rank": 4, "max_background_jobs_per_rank": 7},
                "max_background_jobs",
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_shared_storage_rejects_invalid_settings(self, _, settings, error):
        config = train_pb2.RocksDBConfig(root_dir="/tmp", **settings)
        with self.assertRaisesRegex(ValueError, error):
            rocksdb_util.shared_storage(1, config)

    def test_configure_backend_separates_row_cache_from_block_and_import_budgets(self):
        try:
            from tzrec_ext.rocksdb.storage import RocksDBStorageFactory
        except ModuleNotFoundError as e:
            self.skipTest(f"tzrec_ext.rocksdb.storage needs {e.name}")

        gib = 1 << 30
        config = train_pb2.RocksDBConfig(
            root_dir="/tmp",
            enable_row_cache=True,
            row_cache_admit_prob=0.125,
            write_buffer_bytes_per_rank=2 * gib,
            block_cache_data_bytes_per_rank=gib,
        )
        # Rank 0 & 1 share 32 GiB DDR: plain takes 4 GiB, sparse.a has 0.25 GiB
        # metadata + 2 GiB row cache per rank, sparse.b has 0.5 GiB metadata +
        # 3 GiB row cache per rank.
        selected = [
            SimpleNamespace(
                fqn="plain",
                cache_load_factor=0.1,
                dynamicemb_options=SimpleNamespace(external_storage=None),
                shards=[
                    SimpleNamespace(rank=0, storage=SimpleNamespace(ddr=2 * gib)),
                    SimpleNamespace(rank=1, storage=SimpleNamespace(ddr=2 * gib)),
                ],
            ),
            SimpleNamespace(
                fqn="sparse.a",
                cache_load_factor=0.1,
                dynamicemb_options=SimpleNamespace(
                    external_storage=RocksDBStorageFactory(
                        _backend_config(), "sparse.a", row_cache_bytes=2 * gib
                    )
                ),
                dynamicemb_storage=SimpleNamespace(row_cache_bytes=2 * gib),
                shards=[
                    SimpleNamespace(
                        rank=0, storage=SimpleNamespace(ddr=2 * gib + gib // 4)
                    ),
                    SimpleNamespace(
                        rank=1, storage=SimpleNamespace(ddr=2 * gib + gib // 4)
                    ),
                ],
            ),
            SimpleNamespace(
                fqn="sparse.b",
                cache_load_factor=0.1,
                dynamicemb_options=SimpleNamespace(
                    external_storage=RocksDBStorageFactory(
                        _backend_config(), "sparse.b", row_cache_bytes=3 * gib
                    )
                ),
                dynamicemb_storage=SimpleNamespace(row_cache_bytes=3 * gib),
                shards=[
                    SimpleNamespace(
                        rank=0, storage=SimpleNamespace(ddr=3 * gib + gib // 2)
                    ),
                    SimpleNamespace(
                        rank=1, storage=SimpleNamespace(ddr=3 * gib + gib // 2)
                    ),
                ],
            ),
        ]
        configured = rocksdb_util.configure_backend(
            selected,
            ddr_caps=(16 * gib, 16 * gib),
            local_world_size=2,
            config=config,
        )
        for option, expected_rc in zip(configured[1:], (2 * gib, 3 * gib)):
            factory = option.dynamicemb_options.external_storage
            self.assertEqual(factory.row_cache_bytes, expected_rc)
            self.assertEqual(factory.backend_config.row_cache_admit_prob, 0.125)
            # block_cache_bytes receives only metadata (0.75 GiB), never row_cache.
            self.assertEqual(
                factory.backend_config.block_cache_bytes, gib + 3 * gib // 4
            )
            # Import budget deducts plain (4 GiB) + row caches (10 GiB) ->
            # 18 GiB / 2 - 0.25 GiB.
            self.assertEqual(
                factory.backend_config.import_budget_bytes, 9 * gib - gib // 4
            )

        bad = [
            SimpleNamespace(
                fqn="sparse.bad",
                cache_load_factor=0.1,
                dynamicemb_options=SimpleNamespace(
                    external_storage=RocksDBStorageFactory(
                        _backend_config(), "sparse.bad", row_cache_bytes=2 * gib
                    )
                ),
                dynamicemb_storage=SimpleNamespace(row_cache_bytes=2 * gib),
                shards=[SimpleNamespace(rank=0, storage=SimpleNamespace(ddr=gib))],
            )
        ]
        with self.assertRaisesRegex(ValueError, "exceeds shard DDR estimate"):
            rocksdb_util.configure_backend(
                bad, ddr_caps=(16 * gib,), local_world_size=1, config=config
            )

    @parameterized.expand(
        [
            ("uneven", [3, 7], 43, 3),
            ("borrowed_rank", [20, 0], 23, 0),
            ("two_nodes", [20, 0, 1, 1], 23, 3),
        ],
        name_func=parameterized_name_func,
    )
    def test_configure_backend_budgets(
        self, name, builtin_gib, import_quarters, data_cache_gib
    ):
        try:
            from tzrec_ext.rocksdb.storage import RocksDBStorageFactory
        except ModuleNotFoundError as e:
            self.skipTest(f"tzrec_ext.rocksdb.storage needs {e.name}")

        gib = 1 << 30
        config = train_pb2.RocksDBConfig(
            root_dir="/tmp",
            num_db_shards_per_rank=2,
            async_writeback=True,
            score_cache_bytes_per_rank=3000,
            score_cache_bucket_capacity=12,
            write_buffer_bytes_per_rank=2 * gib,
            block_cache_data_bytes_per_rank=data_cache_gib * gib,
        )
        selected = [
            SimpleNamespace(
                fqn=name,
                cache_load_factor=0.1,
                dynamicemb_options=SimpleNamespace(
                    external_storage=(
                        RocksDBStorageFactory(_backend_config(), name)
                        if name != "plain"
                        else None
                    )
                ),
                shards=[
                    SimpleNamespace(rank=rank, storage=SimpleNamespace(ddr=ddr))
                    for rank, ddr in enumerate(ddr_bytes)
                ],
            )
            for name, ddr_bytes in (
                ("plain", [value * gib for value in builtin_gib]),
                ("sparse.a", [gib // 4, gib // 2] * (len(builtin_gib) // 2)),
                ("sparse.b", [3 * gib // 4, gib] * (len(builtin_gib) // 2)),
            )
        ]
        configured = rocksdb_util.configure_backend(
            selected,
            ddr_caps=(16 * gib,) * len(builtin_gib),
            local_world_size=2,
            config=config,
        )
        self.assertIsNone(configured[0].dynamicemb_options.external_storage)
        for option in configured[1:]:
            factory = option.dynamicemb_options.external_storage
            self.assertEqual(factory.table_namespace, option.fqn)
            self.assertEqual(factory.backend_config.num_db_shards, 2)
            self.assertTrue(factory.backend_config.async_writeback)
            self.assertEqual(factory.backend_config.score_cache_bytes, 3000)
            self.assertEqual(factory.backend_config.score_cache_bucket_capacity, 12)
            self.assertEqual(factory.backend_config.write_buffer_bytes, 2 * gib)
            self.assertEqual(factory.backend_config.staging_buffer_bytes, gib // 4)
            self.assertEqual(
                factory.backend_config.block_cache_bytes,
                data_cache_gib * gib + 3 * gib // 2,
            )
            expected_ratio = min(
                0.9, max(0.5, (3 * gib // 2) / factory.backend_config.block_cache_bytes)
            )
            self.assertAlmostEqual(
                factory.backend_config.block_cache_high_pri_pool_ratio,
                expected_ratio,
            )
            self.assertEqual(
                factory.backend_config.import_budget_bytes, import_quarters * gib // 4
            )

    @parameterized.expand(
        [
            ("zero_cache", 0, 0, 0.5),
            ("data_heavy_floor", 8, 2, 0.5),
            ("metadata_dominant", 8, 24, 0.75),
            ("metadata_heavy_cap", 1, 20, 0.9),
        ],
        name_func=parameterized_name_func,
    )
    def test_backend_config_auto_high_pri_pool_ratio(
        self, _, data_gib, metadata_gib, expected_ratio
    ):
        gib = 1 << 30
        config = train_pb2.RocksDBConfig(
            root_dir="/tmp",
            block_cache_data_bytes_per_rank=data_gib * gib,
        )
        backend = rocksdb_util.backend_config(
            1,
            import_budget_bytes=0,
            metadata_bytes_per_rank=metadata_gib * gib,
            config=config,
        )
        self.assertAlmostEqual(backend.block_cache_high_pri_pool_ratio, expected_ratio)


if __name__ == "__main__":
    unittest.main()
