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

"""Tests for the shared sharded-model runtime."""

import unittest
from unittest import mock

import torch
from parameterized import param, parameterized
from torchrec.distributed.types import CacheParams, ParameterSharding, ShardingPlan
from torchrec.modules.embedding_modules import EmbeddingCollection

from tzrec.protos.pipeline_pb2 import EasyRecConfig
from tzrec.utils.runtime import ShardedModelRuntime, _configure_prefetch
from tzrec.utils.test_util import parameterized_name_func


def _pipeline_config(
    *, model_dir: str = "/tmp/tzrec_runtime_model", constraints: bool = False
) -> EasyRecConfig:
    config = EasyRecConfig(model_dir=model_dir, train_input_path="train")
    config.train_config.num_steps = 1
    if constraints:
        config.train_config.global_embedding_constraints.sharding_types.append(
            "table_wise"
        )
    return config


class ShardedModelRuntimeTest(unittest.TestCase):
    """The runtime owns the job's manager and forwards the sharding setup."""

    def test_prefetch_uses_one_schedule_for_mixed_tables(self) -> None:
        cached = ParameterSharding(
            "row_wise", "fused_uvm_caching", cache_params=CacheParams(load_factor=0.25)
        )
        plain = ParameterSharding("row_wise", "fused")
        ssd = ParameterSharding("row_wise", "key_value")
        tables = {"cached": cached, "plain": plain, "ssd": ssd}
        plan = ShardingPlan({"ebc": tables})
        model = torch.nn.Module()
        model.ebc = torch.nn.Module()
        _configure_prefetch(plan, model)
        self.assertIsNone(cached.cache_params.prefetch_pipeline)
        del tables["ssd"]
        _configure_prefetch(plan, model)
        self.assertTrue(cached.cache_params.prefetch_pipeline)
        self.assertEqual(cached.cache_params.load_factor, 0.25)
        self.assertIsNone(plain.cache_params)
        model.ebc = EmbeddingCollection(tables=[])
        _configure_prefetch(plan, model)
        self.assertTrue(plain.cache_params.prefetch_pipeline)

    def test_rocksdb_disables_prefetch_for_all_tables(self):
        from types import SimpleNamespace

        try:
            from tzrec_ext.rocksdb.storage import RocksDBStorageFactory
        except ModuleNotFoundError:
            self.skipTest("requires tzrec-ext RocksDB")
        cached = ParameterSharding("row_wise", "fused_uvm_caching")
        rocks = ParameterSharding("row_wise", "customized_kernel")
        rocks.dynamicemb_options = SimpleNamespace(
            caching=True, external_storage=RocksDBStorageFactory(None, "rocks")
        )
        model = torch.nn.Module()
        model.ebc = torch.nn.Module()
        _configure_prefetch(
            ShardingPlan({"ebc": {"cached": cached, "rocks": rocks}}), model
        )
        self.assertIsNone(cached.cache_params)
        self.assertIsNone(rocks.cache_params)

    def test_train_mode_keeps_retention_and_export_settings(self) -> None:
        config = _pipeline_config()
        config.train_config.keep_checkpoint_max = 3
        manager = mock.Mock()
        with mock.patch(
            "tzrec.utils.runtime.CheckpointManager", return_value=manager
        ) as manager_cls:
            with ShardedModelRuntime.open(config, mode="train") as runtime:
                manager_cls.assert_called_once_with(
                    config.model_dir,
                    rocksdb=None,
                    keep_checkpoint_max=3,
                    export_config=config.export_config,
                )
                self.assertIs(runtime.checkpoints, manager)
        manager.close.assert_called_once()

    @parameterized.expand(
        [("eval",), ("predict_checkpoint",)], name_func=parameterized_name_func
    )
    def test_non_train_modes_use_read_only_manager(self, mode: str) -> None:
        config = _pipeline_config()
        manager = mock.Mock()
        with mock.patch(
            "tzrec.utils.runtime.CheckpointManager", return_value=manager
        ) as manager_cls:
            with ShardedModelRuntime.open(config, mode=mode) as runtime:
                manager_cls.assert_called_once_with(config.model_dir, rocksdb=None)
                self.assertIs(runtime.checkpoints, manager)
        manager.close.assert_called_once()

    def test_open_closes_manager_on_setup_error(self) -> None:
        manager = mock.Mock()
        with mock.patch("tzrec.utils.runtime.CheckpointManager", return_value=manager):
            with self.assertRaisesRegex(RuntimeError, "setup boom"):
                with ShardedModelRuntime.open(_pipeline_config(), mode="eval"):
                    raise RuntimeError("setup boom")
        manager.close.assert_called_once()

    @parameterized.expand(
        [
            param("with_constraints_with_plan", constraints=True, with_plan=True),
            param("with_constraints_without_plan", constraints=True, with_plan=False),
            param("without_constraints_with_plan", constraints=False, with_plan=True),
            param(
                "without_constraints_without_plan",
                constraints=False,
                with_plan=False,
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_shard_forwards_constraints_and_saved_plan_path(
        self, _name: str, constraints: bool, with_plan: bool
    ) -> None:
        """shard() forwards open()'s constraints and the plan path to the planner.

        A mocked planner proves only what shard() forwards, not that a saved
        plan was actually reused; shard() returns the constructed DMP.
        """
        config = _pipeline_config(constraints=constraints)
        expected_constraints = (
            config.train_config.global_embedding_constraints if constraints else None
        )
        checkpoint_path = "/m/model.ckpt-9" if with_plan else None
        dmp = mock.Mock()
        with (
            mock.patch("tzrec.utils.runtime.CheckpointManager"),
            mock.patch(
                "tzrec.utils.runtime.create_planner", return_value=mock.Mock()
            ) as create_planner,
            mock.patch("tzrec.utils.runtime.get_default_sharders", return_value=[]),
            mock.patch(
                "tzrec.utils.runtime.DistributedModelParallel", return_value=dmp
            ),
        ):
            with ShardedModelRuntime.open(config, mode="train") as runtime:
                self.assertIs(
                    runtime.shard(
                        mock.Mock(),
                        device=torch.device("cpu"),
                        batch_size=8,
                        checkpoint_path=checkpoint_path,
                    ),
                    dmp,
                )
        self.assertEqual(
            create_planner.call_args.kwargs["global_constraints_cfg"],
            expected_constraints,
        )
        self.assertEqual(
            create_planner.call_args.kwargs["ckpt_plan_path"],
            "/m/model.ckpt-9/plan" if with_plan else None,
        )

    def test_shard_forwards_rtp_initialization_settings(self) -> None:
        """shard() preserves RTP's settings and the DMP defaults."""
        runtime = ShardedModelRuntime(mock.Mock(), None)
        dmp = mock.Mock()
        with (
            mock.patch("tzrec.utils.runtime.create_planner", return_value=mock.Mock()),
            mock.patch("tzrec.utils.runtime.get_default_sharders", return_value=[]),
            mock.patch(
                "tzrec.utils.runtime.DistributedModelParallel", return_value=dmp
            ) as dmp_cls,
            mock.patch("tzrec.utils.runtime.logger"),
        ):
            runtime.shard(
                mock.Mock(),
                device=torch.device("cpu"),
                batch_size=8,
                checkpoint_path=None,
                init_parameters=False,
                init_data_parallel=False,
            )
            runtime.shard(
                mock.Mock(),
                device=torch.device("cpu"),
                batch_size=8,
                checkpoint_path=None,
            )
        self.assertFalse(dmp_cls.call_args_list[0].kwargs["init_parameters"])
        self.assertFalse(dmp_cls.call_args_list[0].kwargs["init_data_parallel"])
        self.assertTrue(dmp_cls.call_args_list[1].kwargs["init_parameters"])
        self.assertTrue(dmp_cls.call_args_list[1].kwargs["init_data_parallel"])

    def test_open_shares_backend_with_the_manager_and_closes_in_order(self) -> None:
        config = _pipeline_config()
        config.train_config.rocksdb_config.root_dir = "/tmp/tzrec_rocksdb"
        backend, manager = mock.Mock(), mock.Mock()
        order = []
        manager.close.side_effect = lambda: order.append("manager")
        backend.close.side_effect = lambda: order.append("backend")
        with (
            mock.patch(
                "tzrec.utils.runtime.CheckpointManager", return_value=manager
            ) as manager_cls,
            mock.patch(
                "tzrec.utils.rocksdb_util.create_rocksdb_runtime",
                return_value=backend,
            ) as factory,
        ):
            with ShardedModelRuntime.open(config, mode="eval") as runtime:
                factory.assert_called_once_with(
                    config.train_config.rocksdb_config, config.model_dir, "eval"
                )
                manager_cls.assert_called_once_with(config.model_dir, rocksdb=backend)
                self.assertIs(runtime.rocksdb, backend)
                self.assertEqual(order, [])
            self.assertEqual(order, ["manager", "backend"])

    def test_open_closes_both_resources_on_setup_error(self) -> None:
        config = _pipeline_config()
        config.train_config.rocksdb_config.root_dir = "/tmp/tzrec_rocksdb"
        backend, manager = mock.Mock(), mock.Mock()
        order = []
        manager.close.side_effect = lambda: order.append("manager")
        backend.close.side_effect = lambda: order.append("backend")
        with (
            mock.patch("tzrec.utils.runtime.CheckpointManager", return_value=manager),
            mock.patch(
                "tzrec.utils.rocksdb_util.create_rocksdb_runtime",
                return_value=backend,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "setup boom"):
                with ShardedModelRuntime.open(config, mode="eval"):
                    raise RuntimeError("setup boom")
        self.assertEqual(order, ["manager", "backend"])

    def test_open_closes_the_backend_when_the_manager_cannot_construct(self) -> None:
        config = _pipeline_config()
        config.train_config.rocksdb_config.root_dir = "/tmp/tzrec_rocksdb"
        backend = mock.Mock()
        with (
            mock.patch(
                "tzrec.utils.runtime.CheckpointManager",
                side_effect=RuntimeError("no manager"),
            ),
            mock.patch(
                "tzrec.utils.rocksdb_util.create_rocksdb_runtime",
                return_value=backend,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "no manager"):
                with ShardedModelRuntime.open(config, mode="eval"):
                    pass
        backend.close.assert_called_once()

    def test_shard_binds_then_attaches_and_enforces_via_the_backend(self) -> None:
        backend = mock.Mock()
        runtime = ShardedModelRuntime(mock.Mock(), None, rocksdb=backend)
        planner, dmp = mock.Mock(), mock.Mock()
        order = []
        backend.bind.side_effect = lambda plan: order.append("bind")
        with (
            mock.patch("tzrec.utils.runtime.create_planner", return_value=planner),
            mock.patch("tzrec.utils.runtime.get_default_sharders", return_value=[]),
            mock.patch("tzrec.utils.runtime.DistributedModelParallel") as dmp_cls,
            mock.patch("tzrec.utils.runtime.logger"),
        ):
            dmp_cls.side_effect = lambda *args, **kwargs: order.append("dmp") or dmp
            self.assertIs(
                runtime.shard(
                    mock.Mock(),
                    device=torch.device("cpu"),
                    batch_size=8,
                    checkpoint_path=None,
                ),
                dmp,
            )
        self.assertEqual(order, ["bind", "dmp"])
        backend.bind.assert_called_once_with(planner.collective_plan.return_value)
        backend.attach.assert_called_once_with(dmp)
        for step in (0, 99):
            runtime.maintain(global_step=step)
        backend.refresh_background_io_rate.assert_not_called()
        runtime.maintain(global_step=100)
        backend.refresh_background_io_rate.assert_called_once()
        self.assertEqual(backend.evict.call_count, 3)

    def test_shard_and_maintain_without_backend(self) -> None:
        runtime = ShardedModelRuntime(mock.Mock(), None)
        with (
            mock.patch("tzrec.utils.runtime.create_planner", return_value=mock.Mock()),
            mock.patch("tzrec.utils.runtime.get_default_sharders", return_value=[]),
            mock.patch(
                "tzrec.utils.runtime.DistributedModelParallel", return_value=mock.Mock()
            ),
            mock.patch("tzrec.utils.runtime.logger"),
        ):
            runtime.shard(
                mock.Mock(),
                device=torch.device("cpu"),
                batch_size=8,
                checkpoint_path=None,
            )
            runtime.maintain(global_step=1)


if __name__ == "__main__":
    unittest.main()
