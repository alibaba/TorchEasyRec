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

import math
import os
import unittest
import warnings
from functools import partial
from types import SimpleNamespace
from unittest import mock

import torch
from parameterized import param, parameterized
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.types import CacheParams, ShardingType
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.optim import optimizers, rowwise_adagrad

from tzrec.optim.optimizer import FTRL, has_fbgemm_ftrl
from tzrec.protos import feature_pb2, train_pb2
from tzrec.utils import dynamicemb_util, rocksdb_util
from tzrec.utils.dynamicemb_util import DynamicEmbTableStorage
from tzrec.utils.test_util import (
    make_test_dir,
    mark_ci_scope,
    parameterized_name_func,
)


class DynamicEmbModuleTest(unittest.TestCase):
    def test_get_modules_without_dynamicemb(self):
        with (
            mock.patch.object(dynamicemb_util, "has_dynamicemb", False),
            mock.patch.dict("sys.modules", {"dynamicemb.dump_load": None}),
        ):
            self.assertEqual(
                dynamicemb_util.get_dynamicemb_modules(torch.nn.Module()), []
            )

    @mark_ci_scope("gpu")
    @unittest.skipUnless(dynamicemb_util.has_dynamicemb, "DynamicEmb is required.")
    def test_get_modules_from_lookups(self):
        from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2

        tables = [mock.Mock(spec=BatchedDynamicEmbeddingTablesV2) for _ in range(2)]
        model = torch.nn.Module()
        model._lookups = tables
        self.assertEqual(dynamicemb_util.get_dynamicemb_modules(model), tables)

        with mock.patch(
            "dynamicemb.dump_load.get_dynamic_emb_module",
            side_effect=RuntimeError("discovery failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "discovery failed"):
                dynamicemb_util.get_dynamicemb_modules(model)

    def test_nested_flush_scope(self):
        class Table(torch.nn.Module):
            def flush(self):
                return True

        selected, other = Table(), Table()
        with dynamicemb_util.skip_dynamicemb_flush([]):
            self.assertTrue(selected.flush())
        with dynamicemb_util.skip_dynamicemb_flush([selected, selected]):
            self.assertIsNone(selected.flush())
            self.assertTrue(other.flush())
            with self.assertRaisesRegex(RuntimeError, "snapshot failed"):
                with dynamicemb_util.skip_dynamicemb_flush([selected, other]):
                    self.assertIsNone(other.flush())
                    raise RuntimeError("snapshot failed")
            self.assertIsNone(selected.flush())
            self.assertTrue(other.flush())
        self.assertTrue(selected.flush())
        self.assertNotIn("flush", vars(selected))

    @mark_ci_scope("gpu")
    @unittest.skipUnless(
        dynamicemb_util.has_dynamicemb and torch.cuda.is_available(),
        "DynamicEmb and CUDA are required.",
    )
    def test_skip_flush_on_sharded_embedding_bag_collection(self):
        import torch.distributed as dist
        from dynamicemb import DynamicEmbTableOptions
        from dynamicemb.planner import DynamicEmbParameterSharding
        from dynamicemb.shard import DynamicEmbeddingBagCollectionSharder
        from torchrec.distributed.sharding_plan import (
            construct_module_sharding_plan,
            row_wise,
        )
        from torchrec.distributed.types import ShardingEnv
        from torchrec.modules.embedding_modules import EmbeddingBagCollection

        if not dist.is_initialized():
            dist.init_process_group(
                "gloo", store=dist.HashStore(), rank=0, world_size=1
            )
            self.addCleanup(dist.destroy_process_group)

        table = EmbeddingBagConfig(
            num_embeddings=8192, embedding_dim=8, name="t", feature_names=["f"]
        )
        ebc = EmbeddingBagCollection(tables=[table], device=torch.device("meta"))
        sharder = DynamicEmbeddingBagCollectionSharder()
        plan = construct_module_sharding_plan(
            ebc,
            {
                "t": row_wise(
                    compute_kernel=EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value
                )
            },
            sharder=sharder,
            local_size=1,
        )
        options = DynamicEmbTableOptions(
            dim=table.embedding_dim,
            max_capacity=table.num_embeddings,
            embedding_dtype=torch.float32,
            index_type=torch.int64,
            caching=True,
            local_hbm_for_values=1024 * table.embedding_dim * torch.float32.itemsize,
        )
        plan["t"] = DynamicEmbParameterSharding.with_options(plan["t"], options)
        model = sharder.shard(
            ebc,
            plan,
            ShardingEnv.from_process_group(dist.group.WORLD),
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        modules = dynamicemb_util.get_dynamicemb_modules(model)
        (module,) = modules
        self.assertIsNotNone(module.cache)
        with mock.patch.object(module, "flush", wraps=module.flush) as flush:
            model.state_dict()
            flush.assert_called_once_with()
            with dynamicemb_util.skip_dynamicemb_flush(modules):
                model.state_dict()
            self.assertEqual(flush.call_count, 1)
            model.state_dict()
            self.assertEqual(flush.call_count, 2)
            with self.assertRaisesRegex(RuntimeError, "snapshot failed"):
                with dynamicemb_util.skip_dynamicemb_flush(modules):
                    model.state_dict()
                    raise RuntimeError("snapshot failed")
            self.assertEqual(flush.call_count, 2)
            model.state_dict()
            self.assertEqual(flush.call_count, 3)


def _table_options(rows, dim, **config):
    return dynamicemb_util.build_dynamicemb_constraints(
        feature_pb2.DynamicEmbedding(max_capacity=rows, **config),
        EmbeddingBagConfig(
            num_embeddings=rows,
            embedding_dim=dim,
            name="dyn_table",
            feature_names=["user_id"],
        ),
    ).dynamicemb_options


@unittest.skipUnless(
    dynamicemb_util.has_dynamicemb, "dynamicemb is not installed; skipping."
)
@mark_ci_scope("gpu")
class ShardPerfContextPatchTest(unittest.TestCase):
    """Compatibility tests for the dynamicemb perf-context patch."""

    def test_forwards_version_specific_sharder_argument(self):
        sharding_option = mock.Mock()
        sharding_option.dynamicemb_options = None
        sharding_option.cache_params = object()
        expected = object()
        original = mock.Mock(return_value=expected)
        common_kwargs = {
            "config": object(),
            "shard_sizes": object(),
            "sharding_option": sharding_option,
            "topology": object(),
            "constraints": object(),
        }

        with mock.patch.object(
            dynamicemb_util, "_orig_build_shard_perf_contexts", original
        ):
            for argument_name in ("sharder", "sharder_data"):
                with self.subTest(argument_name=argument_name):
                    sharder = object()
                    result = dynamicemb_util.ShardPerfContext.build_shard_perf_contexts(
                        **common_kwargs, **{argument_name: sharder}
                    )

                    self.assertIs(result, expected)
                    self.assertEqual(original.call_count, 1)
                    self.assertIs(original.call_args.kwargs[argument_name], sharder)
                    original.reset_mock()


class OptimizerMultiplerTest(unittest.TestCase):
    """Per-element optimizer state width used to size dynamicemb values."""

    @parameterized.expand(
        [
            param("untrained", optimizer_class=None, expected=0.0),
            param("sgd", optimizer_class=optimizers.SGD, expected=0),
            param("adam", optimizer_class=optimizers.Adam, expected=2),
            param(
                "rowwise_adagrad",
                optimizer_class=rowwise_adagrad.RowWiseAdagrad,
                expected=4 / 16,
            ),
            param(
                "rowwise_adagrad_fp16",
                optimizer_class=rowwise_adagrad.RowWiseAdagrad,
                dtype=torch.float16,
                expected=8 / 16,
            ),
            param("ftrl", optimizer_class=FTRL, expected=2.0),
        ],
        name_func=parameterized_name_func,
    )
    def test_multipler(self, _name, optimizer_class, expected, dtype=torch.float32):
        self.assertAlmostEqual(
            dynamicemb_util._get_optimizer_multipler(
                optimizer_class, torch.Size([1024, 16]), dtype
            ),
            expected,
        )

    @unittest.skipUnless(
        has_fbgemm_ftrl(), "fbgemm_gpu / torchrec have no FTRL embedding kernel."
    )
    def test_trec_ftrl_multiplier(self):
        """Torchrec's FTRL keeps two elementwise states, like Adam.

        The multiplier comes from the TorchEasyRec torchrec build's
        ``shard_estimators``; this pins that contract -- a torchrec rebuild
        dropping it would silently halve dynamicemb HBM planning.
        """
        from torchrec import optim as trec_optim

        self.assertAlmostEqual(
            dynamicemb_util._get_optimizer_multipler(
                trec_optim.FTRL, torch.Size([1024, 16]), torch.float32
            ),
            2.0,
        )


@unittest.skipUnless(
    dynamicemb_util.has_dynamicemb and has_fbgemm_ftrl(),
    "dynamicemb or the FBGEMM FTRL embedding kernel is not installed; skipping.",
)
@mark_ci_scope("gpu")
class DynamicEmbFTRLFusedParamsTest(unittest.TestCase):
    """torchrec's fused FTRL is rewritten into dynamicemb's on dynamicemb tables."""

    _KWARGS = {
        "lr": 0.01,
        "ftrl_learning_rate_power": -0.4,
        "ftrl_beta": 1.0,
        "ftrl_l1_reg": 0.01,
        "ftrl_l2_reg": 0.02,
    }

    def test_trec_ftrl(self):
        from dynamicemb import DynamicEmbOptimType
        from torchrec import optim as trec_optim

        params = dynamicemb_util._dynamicemb_ftrl_fused_params(
            trec_optim.FTRL, dict(self._KWARGS)
        )
        self.assertEqual(
            params,
            {
                "optimizer": DynamicEmbOptimType.FTRL,
                "learning_rate_power": -0.4,
                "l1_reg": 0.01,
                "l2_reg": 0.02,
            },
        )

    @parameterized.expand(
        [
            param("untrained", optimizer_class=None),
            param("adam", optimizer_class=optimizers.Adam),
            param("placeholder_ftrl", optimizer_class=FTRL),
        ],
        name_func=parameterized_name_func,
    )
    def test_other_optimizer(self, _name, optimizer_class):
        self.assertEqual(
            dynamicemb_util._dynamicemb_ftrl_fused_params(
                optimizer_class, dict(self._KWARGS)
            ),
            {},
        )


@unittest.skipUnless(
    dynamicemb_util.has_dynamicemb, "dynamicemb is not installed; skipping."
)
@mark_ci_scope("gpu")
class AdmissionStrategyTest(unittest.TestCase):
    """Map the admission oneof to a DynamicEmb strategy."""

    NUM_EMBEDDINGS = 1024
    EMBEDDING_DIM = 8

    @parameterized.expand(
        [("unset", None), ("explicit", 0.25), ("all_hbm", 1.0)],
        name_func=parameterized_name_func,
    )
    def test_cache_load_factor_sets_cache_params(self, _name, cache_load_factor):
        dynamicemb_cfg = feature_pb2.DynamicEmbedding(max_capacity=self.NUM_EMBEDDINGS)
        if cache_load_factor is not None:
            dynamicemb_cfg.cache_load_factor = cache_load_factor
        constraints = dynamicemb_util.build_dynamicemb_constraints(
            dynamicemb_cfg,
            EmbeddingBagConfig(
                name="dyn_table",
                num_embeddings=self.NUM_EMBEDDINGS,
                embedding_dim=self.EMBEDDING_DIM,
                feature_names=["user_id"],
            ),
        )
        if cache_load_factor is None:
            self.assertIsNone(constraints.cache_params)
        else:
            self.assertIsInstance(constraints.cache_params, CacheParams)
            self.assertEqual(constraints.cache_params.load_factor, cache_load_factor)

    def _options(self, **admission_strategy):
        return _table_options(
            self.NUM_EMBEDDINGS, self.EMBEDDING_DIM, **admission_strategy
        )

    def test_frequency_strategy_owns_its_counter(self):
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "2"}):
            options = self._options(
                frequency_admission_strategy=(
                    feature_pb2.DynamicEmbFrequencyAdmissionStrategy(
                        threshold=5,
                        counter_capacity=2048,
                        counter_bucket_capacity=512,
                    )
                )
            )
        admit_strategy = options.admit_strategy
        self.assertIsInstance(
            admit_strategy, dynamicemb_util.FrequencyAdmissionStrategy
        )
        self.assertEqual(admit_strategy.threshold, 5)
        self.assertEqual(
            admit_strategy.counter.capacity,
            dynamicemb_util.align_to_table_size(1024),
        )
        self.assertEqual(admit_strategy.counter.bucket_capacity, 512)

    def test_counter_capacity_defaults_to_num_embeddings(self):
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "1"}):
            options = self._options(
                frequency_admission_strategy=(
                    feature_pb2.DynamicEmbFrequencyAdmissionStrategy(threshold=1)
                )
            )
        self.assertEqual(
            options.admit_strategy.counter.capacity,
            dynamicemb_util.align_to_table_size(self.NUM_EMBEDDINGS),
        )

    def test_deprecated_admission_counter_stays_unset(self):
        # The counter now belongs to the strategy; setting the table option
        # instead is deprecated upstream and raises DeprecationWarning.
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            options = self._options(
                frequency_admission_strategy=(
                    feature_pb2.DynamicEmbFrequencyAdmissionStrategy(threshold=1)
                )
            )
        self.assertIsNone(options.admission_counter)

    def test_probabilistic_strategy_carries_its_probability(self):
        options = self._options(
            probabilistic_admission_strategy=(
                feature_pb2.DynamicEmbProbabilisticAdmissionStrategy(probability=0.25)
            )
        )
        admit_strategy = options.admit_strategy
        self.assertIsInstance(
            admit_strategy, dynamicemb_util.ProbabilisticAdmissionStrategy
        )
        self.assertEqual(admit_strategy.probability, 0.25)

    @parameterized.expand(
        [
            param(
                "frequency",
                field="frequency_admission_strategy",
                strategy=partial(
                    feature_pb2.DynamicEmbFrequencyAdmissionStrategy, threshold=1
                ),
            ),
            param(
                "probabilistic",
                field="probabilistic_admission_strategy",
                strategy=partial(
                    feature_pb2.DynamicEmbProbabilisticAdmissionStrategy,
                    probability=0.25,
                ),
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_non_admitted_initializer(self, _name, field, strategy):
        options = self._options(**{field: strategy()})
        initializer_args = options.admit_strategy.initializer_args
        self.assertEqual(
            initializer_args.mode, dynamicemb_util.DynamicEmbInitializerMode.CONSTANT
        )
        self.assertEqual(initializer_args.value, 0.0)

        options = self._options(
            **{
                field: strategy(
                    initializer_args=feature_pb2.DynamicEmbInitializerArgs(
                        mode="CONSTANT", value=0.5
                    )
                )
            }
        )
        self.assertEqual(options.admit_strategy.initializer_args.value, 0.5)

    def test_identical_configs_share_a_fused_table(self):
        strategy = feature_pb2.DynamicEmbProbabilisticAdmissionStrategy(
            probability=0.25
        )
        first = self._options(probabilistic_admission_strategy=strategy)
        second = self._options(probabilistic_admission_strategy=strategy)
        frequency = self._options(
            frequency_admission_strategy=(
                feature_pb2.DynamicEmbFrequencyAdmissionStrategy(threshold=1)
            )
        )
        self.assertEqual(first.get_grouped_key(), second.get_grouped_key())
        self.assertNotEqual(first.get_grouped_key(), frequency.get_grouped_key())


@unittest.skipUnless(
    dynamicemb_util.has_dynamicemb, "dynamicemb is not installed; skipping."
)
@mark_ci_scope("gpu")
class DynamicEmbCapacityTest(unittest.TestCase):
    """Capacity estimates and shard alignment for planner-built options."""

    def test_normal_cache_residency_excludes_overflow(self):
        from dynamicemb import DynamicEmbScoreStrategy, DynamicEmbTableOptions

        tensor = torch.empty(4096, 32, device="meta")
        opt = DynamicEmbTableOptions(
            max_capacity=4096,
            caching=True,
            bucket_capacity=128,
            score_strategy=DynamicEmbScoreStrategy.TIMESTAMP,
        )
        m = DynamicEmbTableStorage.from_options(tensor, opt, ratio=0.1)
        self.assertEqual((m.resident_rows, m.backing_rows), (1024, 4096))
        self.assertEqual(m.local_hbm_for_values, int(0.1 * 4096 * 32 * 4))
        # HBM: 524288 value bytes including overflow, plus 155792 key-map bytes
        # (fixed-capacity evicting backing storage uses direct slot indexing).
        self.assertEqual(
            (m.storage.hbm, m.storage.ddr, m.storage.ssd),
            (680080, 524288, 0),
        )
        opt.score_strategy = (
            DynamicEmbScoreStrategy.TIMESTAMP,
            DynamicEmbScoreStrategy.LFU,
        )
        compound = DynamicEmbTableStorage.from_options(tensor, opt, ratio=0.1)
        # Only the backing table stores the extra score word.
        self.assertEqual(compound.storage.hbm - m.storage.hbm, 4096 * 8)
        opt.score_strategy = DynamicEmbScoreStrategy.TIMESTAMP
        opt.init_capacity = 1024
        growable = DynamicEmbTableStorage.from_options(tensor, opt, ratio=0.1)
        # Growable backing storage adds 8 bytes per slot plus 16 bytes for row tracking.
        self.assertEqual(growable.storage.hbm - m.storage.hbm, 4096 * 8 + 16)

    def test_zero_budget_reserves_standalone_key_map(self):
        from dynamicemb import DynamicEmbScoreStrategy, DynamicEmbTableOptions

        rows = 8192
        tensor = torch.empty(rows, 8, dtype=torch.float32, device="meta")
        options = DynamicEmbTableOptions(
            max_capacity=rows,
            bucket_capacity=128,
            caching=False,
            score_strategy=DynamicEmbScoreStrategy.STEP,
        )
        estimate = DynamicEmbTableStorage.from_options(tensor, options, ratio=0)
        # Fixed-capacity standalone key map (139520 bytes) is smaller than the
        # fused HYBRID key maps (156932 bytes), plus one HBM value bucket.
        self.assertEqual(estimate.storage.hbm, 156_932 + 1024 * 8 * 4)
        options.init_capacity = rows // 2
        growable = DynamicEmbTableStorage.from_options(tensor, options, ratio=0)
        # Growable standalone key map (205072 bytes) exceeds the HYBRID key maps.
        self.assertEqual(growable.storage.hbm, 205_072 + 1024 * 8 * 4)

    def test_invalid_placements(self):
        from dynamicemb import DynamicEmbTableOptions

        tensor = torch.empty(128, 16, device="meta")
        opt = DynamicEmbTableOptions(max_capacity=128)
        for caching, ratio in [
            (False, -1),
            (False, float("nan")),
            (True, 0),
            (True, 1),
        ]:
            opt.caching = caching
            with (
                self.subTest(caching=caching, ratio=ratio),
                self.assertRaises(ValueError),
            ):
                DynamicEmbTableStorage.from_options(tensor, opt, ratio=ratio)

    @parameterized.expand(
        [
            ("single", 250, 1, 128, 1, 256, 128, 128),
            ("four_ranks", 1000, 4, 128, 512, 256, 128, 256),
            ("three_ranks", 100003, 3, 256, 512, 33536, 256, 512),
            ("one_bucket", 1000, 4, 2**63 - 1, 1, 256, 256, 256),
        ],
        name_func=parameterized_name_func,
    )
    def test_normalized_row_capacity(
        self, _, rows, ranks, bucket, initial, local, width, init
    ):
        table = EmbeddingBagConfig(num_embeddings=rows, embedding_dim=16)
        cfg = feature_pb2.DynamicEmbedding(
            max_capacity=rows, bucket_capacity=bucket, init_capacity_per_rank=initial
        )
        with mock.patch.dict(os.environ, {"WORLD_SIZE": str(ranks)}):
            opt = dynamicemb_util.build_dynamicemb_constraints(
                cfg, table
            ).dynamicemb_options
        self.assertEqual(table.num_embeddings, local * ranks)
        self.assertEqual(
            (opt.max_capacity, opt.bucket_capacity, opt.init_capacity),
            (local, width, init),
        )


@unittest.skipUnless(
    dynamicemb_util.has_dynamicemb, "dynamicemb is not installed; skipping."
)
@mark_ci_scope("gpu")
class DynamicEmbGroupingTest(unittest.TestCase):
    def test_group_tables_separates_caching_but_not_value_budgets(self):
        """TorchRec fuses different value budgets but separates caching tables."""
        from torchrec.distributed.embedding_sharding import (
            ShardedEmbeddingTable,
            group_tables,
        )
        from torchrec.modules.embedding_configs import PoolingType

        def table(name, budget=0, caching=False):
            options = _table_options(1024, 16, score_strategy="STEP")
            options.dim = 16
            options.max_capacity = 1024
            options.embedding_dtype = torch.float32
            options.index_type = torch.int64
            options.caching = caching
            options.local_hbm_for_values = budget
            return ShardedEmbeddingTable(
                num_embeddings=1024,
                embedding_dim=16,
                name=name,
                feature_names=[name],
                pooling=PoolingType.SUM,
                compute_kernel=EmbeddingComputeKernel.CUSTOMIZED_KERNEL,
                local_rows=1024,
                local_cols=16,
                fused_params={"dynamicemb_options": options},
            )

        tables_per_rank = [
            [
                table("t_zero"),
                table("t_partial", budget=4096),
                table("t_full", budget=65536),
                table("t_cache", budget=4096, caching=True),
            ]
        ]
        grouped = group_tables(tables_per_rank)[0]
        names = sorted(
            tuple(sorted(t.name for t in g.embedding_tables)) for g in grouped
        )
        self.assertEqual(
            names,
            [("t_cache",), ("t_full", "t_partial", "t_zero")],
        )

    def test_group_tables_separates_growable_from_fixed_evicting(self):
        """Growable evicting tables split from fixed peers; NO_EVICTION stays fused."""
        from torchrec.distributed.embedding_sharding import (
            ShardedEmbeddingTable,
            group_tables,
        )
        from torchrec.distributed.types import ShardingType
        from torchrec.modules.embedding_configs import PoolingType

        def table(name, init_capacity=None, score_strategy="STEP"):
            options = _table_options(1024, 16, score_strategy=score_strategy)
            options.dim = 16
            options.max_capacity = 1024
            options.init_capacity = init_capacity
            options.embedding_dtype = torch.float32
            options.index_type = torch.int64
            sharding = dynamicemb_util.TZRecDynamicEmbParameterSharding(
                sharding_spec=None,
                sharding_type=ShardingType.ROW_WISE.value,
                ranks=[0],
                compute_kernel=EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value,
                dynamicemb_options=options,
            )
            return ShardedEmbeddingTable(
                num_embeddings=1024,
                embedding_dim=16,
                name=name,
                feature_names=[name],
                pooling=PoolingType.SUM,
                compute_kernel=EmbeddingComputeKernel.CUSTOMIZED_KERNEL,
                local_rows=1024,
                local_cols=16,
                fused_params=sharding.get_additional_fused_params(),
            )

        tables_per_rank = [
            [
                table("fixed_unset"),
                table("fixed_equal", init_capacity=1024),
                table("grow_a", init_capacity=256),
                table("grow_b", init_capacity=512),
                table("no_evict_unset", score_strategy="NO_EVICTION"),
                table("no_evict_grow", init_capacity=256, score_strategy="NO_EVICTION"),
            ]
        ]
        grouped = group_tables(tables_per_rank)[0]
        names = sorted(
            tuple(sorted(t.name for t in g.embedding_tables)) for g in grouped
        )
        self.assertEqual(
            names,
            [
                ("fixed_equal", "fixed_unset"),
                ("grow_a", "grow_b"),
                ("no_evict_grow", "no_evict_unset"),
            ],
        )
        for g in grouped:
            self.assertNotIn("_batch_key", g.fused_params or {})


@unittest.skipUnless(
    dynamicemb_util.has_dynamicemb and torch.cuda.is_available(),
    "requires dynamicemb on CUDA",
)
@mark_ci_scope("gpu")
class DynamicEmbRuntimeStorageTest(unittest.TestCase):
    """Compare planner estimates with native CUDA table and counter allocations."""

    @parameterized.expand(
        [
            ("cache_lfu", "CACHING", "LFU"),
            ("rocksdb", "CACHING", "LFU"),
            ("rocksdb_half", "CACHING", "LFU"),
            ("overflow", "CACHING", "LFU"),
            ("hybrid", "HYBRID", "TIMESTAMP"),
            ("flat_row", "HBM_ONLY", "NO_EVICTION"),
            ("host_only", "HOST_ONLY", "STEP"),
            ("customized", "CACHING", "CUSTOMIZED"),
        ],
        name_func=parameterized_name_func,
    )
    def test_publish_reads_live_rows_without_touching_scores(
        self, name, layout, strategy
    ):
        from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
        from dynamicemb.state.key_index_ops import (
            _find_keys,
            _insert_key_values,
        )
        from fbgemm_gpu.split_embedding_configs import EmbOptimType

        opt = _table_options(8192, 8, score_strategy=strategy)
        dtype = torch.float16 if name == "rocksdb_half" else torch.float32
        is_rocksdb = name.startswith("rocksdb")
        opt.dim, opt.embedding_dtype, opt.index_type = 8, dtype, torch.int64
        opt.init_capacity = opt.max_capacity
        opt.caching = layout == "CACHING"
        opt.local_hbm_for_values = (
            {"HOST_ONLY": 0, "HBM_ONLY": 8192, "CACHING": 1024, "HYBRID": 1024}[layout]
            * 8
            * dtype.itemsize
        )
        if is_rocksdb:
            try:
                from tzrec_ext.rocksdb import BackendConfig, RocksDBSession
                from tzrec_ext.rocksdb.storage import RocksDBStorageFactory
            except ModuleNotFoundError as exc:
                if exc.name not in ("tzrec_ext", "tzrec_ext.rocksdb"):
                    raise
                self.skipTest("tzrec_ext.rocksdb is not installed")

            config = BackendConfig(32 << 20, 32 << 20, 1 << 20, 64 << 20, io_threads=2)
            session = RocksDBSession(config, make_test_dir())
            self.addCleanup(session.close)
            opt.external_storage = RocksDBStorageFactory(config, "t", session)
        module = BatchedDynamicEmbeddingTablesV2(
            table_options=[opt],
            table_names=["t"],
            feature_table_map=[0],
            device=torch.device("cuda", torch.cuda.current_device()),
            optimizer=EmbOptimType.EXACT_SGD,
        )
        keys = torch.tensor([-73, 2**62 + 18, 91], device="cuda")
        tids = torch.zeros_like(keys)
        a, b = torch.ones(2, 8, device="cuda", dtype=dtype).chunk(2)
        b = b * 2
        if is_rocksdb:
            module.tables.bind_cache(module.cache)
        else:
            module.tables.set_score(3)
        if layout == "CACHING":
            module.cache.set_score(3)
            module.tables.insert(
                keys[:2], tids[:2], torch.cat([b, b]), torch.ones_like(keys[:2])
            )
            cache = module.cache
            cap = cache.key_index_map.per_table_capacity_[0]
            if name == "overflow":
                padding = torch.arange(10000, 10000 + cap, device="cuda")
                pt = torch.zeros_like(padding)
                occupied = cache.insert_and_evict(padding, pt)[0]
                cache.increment_counter(occupied, pt)
            slots = cache.insert_and_evict(keys[:1], tids[:1])[0]
            if name == "overflow":
                self.assertGreaterEqual(slots.item(), cap)
            cache._state.buffers.store_from_padded(slots, tids[:1], a)
            states = [cache._state]
            if not is_rocksdb:
                states.append(module.tables._state)
        elif layout == "HYBRID":
            states = [module.tables._hbm, module.tables._host]
            _insert_key_values(states[0], keys[:1], tids[:1], a)
            _insert_key_values(states[1], keys[1:2], tids[1:2], b)
        else:
            states = [module.tables._state]
            _insert_key_values(states[0], keys[:2], tids[:2], torch.cat([a, b]))
        for state in states:
            state.training = True
            state.score = 17

        def scores(state):
            _, _, _, _, _, found, score, _ = _find_keys(
                state, keys, tids, const_lookup=True
            )
            return score[found]

        before = [scores(state) for state in states]
        # Query order differs from tier order; keys must stay paired with values.
        query = keys[torch.tensor([1, 0, 2], device=keys.device)]
        chunks, missing = dynamicemb_util.lookup_embeddings_for_publish(
            module, query, 0
        )
        self.assertEqual(missing.device.type, "cpu")
        for chunk_keys, chunk_values in chunks:
            self.assertEqual(chunk_keys.device.type, "cpu")
            self.assertEqual(chunk_values.device.type, "cpu")
        hit_keys = torch.cat([chunk_keys for chunk_keys, _ in chunks])
        values = torch.cat([chunk_values for _, chunk_values in chunks])
        expected = {keys[0].item(): a.cpu()[0], keys[1].item(): b.cpu()[0]}
        self.assertEqual(hit_keys.numel(), len(expected))
        self.assertEqual(set(hit_keys.tolist()), set(expected))
        self.assertEqual(missing.tolist(), [keys[2].item()])
        for key, value in zip(hit_keys.tolist(), values):
            torch.testing.assert_close(value, expected[key])
        if is_rocksdb:
            original_find = module.tables.find

            def cpu_find(query_keys, table_ids, mode):
                self.assertEqual(query_keys.device.type, "cpu")
                self.assertEqual(table_ids.device.type, "cpu")
                return original_find(query_keys, table_ids, mode)

            with mock.patch.object(module.tables, "find", side_effect=cpu_find):
                chunks, misses = dynamicemb_util.lookup_embeddings_for_publish(
                    module, keys[1:], 0
                )
                db_keys, backing = chunks[0]
                self.assertEqual(db_keys.tolist(), [keys[1].item()])
                self.assertEqual(misses.tolist(), [keys[2].item()])
                torch.testing.assert_close(backing, b.cpu())
            cached_slots = _find_keys(
                module.cache._state, keys[:1], tids[:1], const_lookup=True
            )[7]
            module.cache._state.buffers.store_from_padded(cached_slots, tids[:1], a * 3)
            expected_keys = keys[:1].cpu().tolist()
            expected_cached = torch.full((1, 8), 3, dtype=dtype).tolist()
            original_load = module.cache._state.buffers.load_to_padded

            def delayed_load(*args, **kwargs):
                block = original_load(*args, **kwargs)
                torch.cuda._sleep(20_000_000)
                return block

            with (
                mock.patch.object(module.tables, "find", side_effect=AssertionError),
                mock.patch.object(
                    module.cache._state.buffers,
                    "load_to_padded",
                    side_effect=delayed_load,
                ),
            ):
                chunks, misses = dynamicemb_util.lookup_embeddings_for_publish(
                    module, keys[:1], 0
                )
                cpu_keys, cached = chunks[0]
                self.assertEqual(cpu_keys.tolist(), expected_keys)
                self.assertEqual(cached.tolist(), expected_cached)
                self.assertFalse(misses.numel())
            for empty_query in (keys[2:], keys[:0]):
                chunks, misses = dynamicemb_util.lookup_embeddings_for_publish(
                    module, empty_query, 0
                )
                self.assertEqual(chunks, [])
                torch.testing.assert_close(misses, empty_query.cpu())
        for state, previous in zip(states, before):
            torch.testing.assert_close(scores(state), previous)
        if layout == "CACHING":
            # Reading the newer cache row did not overwrite the backing copy.
            chunks, _ = dynamicemb_util.lookup_embeddings_for_publish(
                SimpleNamespace(cache=None, tables=module.tables),
                keys[:1],
                0,
            )
            torch.testing.assert_close(chunks[0][1], b.cpu())

    @parameterized.expand(
        [("builtin",), ("rocksdb",)], name_func=parameterized_name_func
    )
    def test_publish_reads_fused_tables_with_different_dimensions(self, backend):
        from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
        from fbgemm_gpu.split_embedding_configs import EmbOptimType

        options = []
        for dim in (8, 16):
            opt = _table_options(8192, dim, score_strategy="STEP")
            opt.dim = dim
            opt.embedding_dtype = torch.float32
            opt.index_type = torch.int64
            opt.init_capacity = opt.max_capacity
            opt.caching = True
            opt.local_hbm_for_values = 1024 * dim * 4
            options.append(opt)
        if backend == "rocksdb":
            try:
                from tzrec_ext.rocksdb import BackendConfig, RocksDBSession
                from tzrec_ext.rocksdb.storage import RocksDBStorageFactory
            except ModuleNotFoundError as exc:
                if exc.name not in ("tzrec_ext", "tzrec_ext.rocksdb"):
                    raise
                self.skipTest("tzrec_ext.rocksdb is not installed")
            config = BackendConfig(32 << 20, 32 << 20, 1 << 20, 64 << 20, io_threads=2)
            session = RocksDBSession(config, make_test_dir())
            self.addCleanup(session.close)
            for table_id, opt in enumerate(options):
                opt.external_storage = RocksDBStorageFactory(
                    config, f"t{table_id}", session
                )
        module = BatchedDynamicEmbeddingTablesV2(
            table_options=options,
            table_names=["t0", "t1"],
            feature_table_map=[0, 1],
            device=torch.device("cuda", torch.cuda.current_device()),
            optimizer=EmbOptimType.EXACT_SGD,
        )
        if backend == "rocksdb":
            module.tables.bind_cache(module.cache)
        else:
            module.tables.set_score(3)
        module.cache.set_score(3)
        keys = torch.tensor([11, 23], device="cuda")
        for table_id in (0, 1):
            tids = torch.full_like(keys, table_id)
            values = torch.full((2, 16), 10 * table_id + 1.0, device="cuda")
            module.tables.insert(keys, tids, values, torch.ones_like(keys))
            slots = module.cache.insert_and_evict(keys[:1], tids[:1])[0]
            module.cache._state.buffers.store_from_padded(
                slots, tids[:1], values[:1] + 100
            )
        query = torch.tensor([23, 11, 91], device="cuda")
        for table_id, dim in ((1, 16), (0, 8)):
            chunks, missing = dynamicemb_util.lookup_embeddings_for_publish(
                module, query, table_id
            )
            rows = {
                key: value.tolist()
                for chunk_keys, chunk_values in chunks
                for key, value in zip(chunk_keys.tolist(), chunk_values)
            }
            self.assertEqual(
                rows,
                {
                    11: [10 * table_id + 101.0] * dim,
                    23: [10 * table_id + 1.0] * dim,
                },
            )
            self.assertEqual(missing.tolist(), [91])

    def _shard_storages(self, dynamicemb_options):
        rows = dynamicemb_options.max_capacity
        tensor = torch.empty(2 * rows, 8)
        return dynamicemb_util.dynamicemb_calculate_shard_storages(
            sharder_data=None,
            sharding_type=ShardingType.ROW_WISE.value,
            tensor=tensor,
            compute_device="cuda",
            compute_kernel=EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value,
            shard_sizes=[[rows, 8]] * 2,
            batch_sizes=[16],
            world_size=2,
            local_world_size=2,
            input_lengths=[1.0],
            num_poolings=[1.0],
            dynamicemb_storage=DynamicEmbTableStorage.from_options(
                tensor, dynamicemb_options, ratio=1.0
            ),
            is_pooled=True,
            input_data_type_size=4,
            output_data_type_size=4,
            dynamicemb_options=dynamicemb_options,
        )

    @parameterized.expand(
        [("aligned", 2048, 1024), ("unaligned", 1026, 65)],
        name_func=parameterized_name_func,
    )
    @mock.patch.dict(os.environ, {"WORLD_SIZE": "2"})
    def test_counter_hbm_lands_only_for_frequency_admission(self, _, capacity, width):
        from dynamicemb.embedding_admission import MultiTableKVCounter

        no_admission = self._shard_storages(_table_options(1024, 8))
        probabilistic = self._shard_storages(
            _table_options(
                1024,
                8,
                probabilistic_admission_strategy=(
                    feature_pb2.DynamicEmbProbabilisticAdmissionStrategy(
                        probability=0.25
                    )
                ),
            )
        )
        strategy = feature_pb2.DynamicEmbFrequencyAdmissionStrategy(
            threshold=1, counter_capacity=capacity, counter_bucket_capacity=width
        )
        frequency_options = _table_options(
            1024, 8, frequency_admission_strategy=strategy
        )
        frequency = self._shard_storages(frequency_options)
        table = MultiTableKVCounter(
            [frequency_options.admit_strategy.counter], torch.device("cuda")
        ).table_
        # The pinned runtime's memory_usage() omits its reference counters.
        counter_hbm = (
            table.table_storage_.nbytes
            + table.bucket_sizes.nbytes
            + table._ref_counter.nbytes
        )
        for base, prob, freq in zip(no_admission, probabilistic, frequency):
            self.assertEqual(prob.hbm, base.hbm)
            self.assertEqual(freq.hbm - base.hbm, counter_hbm)

    @staticmethod
    def _allocated(module):
        from dynamicemb.state.storage_layout import StorageTier

        storage = module._storage
        layout = module._storage_layout
        if layout.caching:
            hbm, host = module._cache._state, storage._state
        elif layout.tiers == StorageTier.HBM | StorageTier.DDR:
            hbm, host = storage._hbm, storage._host
        elif layout.tiers == StorageTier.DDR:
            hbm, host = None, storage._state
        else:
            assert layout.tiers == StorageTier.HBM
            hbm, host = storage._state, None
        values = [
            sum(state.buffers.num_bytes(t) for t in range(state.buffers.num_tables))
            if state
            else 0
            for state in (hbm, host)
        ]
        index = 0
        for state in (hbm, host):
            if state is not None:
                km = state.key_index_map
                index += sum(
                    t.nbytes
                    for t in (
                        km.table_storage_,
                        km.bucket_sizes,
                        km._ref_counter,
                        km.overflow_table_storage_,
                        km.overflow_bucket_sizes,
                        km.overflow_output_offsets_,
                        km.rows_,
                        km.row_counters_,
                        km.row_limits_,
                    )
                    if t is not None
                )
        return (*values, index)

    @parameterized.expand(
        [
            ("cache", "CACHING", (0.1,)),
            ("cache_compound", "CACHING", (0.1,), "SGD", ("TIMESTAMP", "LFU")),
            ("cache_no_eviction", "CACHING", (0.25,), "SGD", "NO_EVICTION"),
            (
                "cache_fixed_explicit",
                "CACHING",
                (0.1,),
                "SGD",
                "STEP",
                100003,
                128,
                "max",
            ),
            ("cache_growable", "CACHING", (0.1,), "SGD", "STEP", 100003, 128, 4096),
            ("hybrid_near_full", "HYBRID", (0.9999,)),
            ("hybrid_wide_bucket", "HYBRID", (0.02,), "SGD", "STEP", 100003, 256),
            ("ftrl", "HYBRID", (0.25,), "FTRL"),
            ("rowwise", "HYBRID", (0.25,), "ROWWISE"),
            ("zero_group", "HOST_ONLY", (0, 0)),
            ("full_group", "HBM_ONLY", (1, 1)),
            ("full_ftrl_many_buckets", "HBM_ONLY", (1,), "FTRL", "STEP", 65536, 16),
            ("full_rowwise", "HBM_ONLY", (1,), "ROWWISE"),
            ("no_eviction", "HBM_ONLY", (1,), "SGD", "NO_EVICTION"),
            ("host_no_eviction", "HOST_ONLY", (0,), "SGD", "NO_EVICTION"),
            ("mixed_budgets", "HYBRID", (0, 0.25, 1)),
            ("no_alignment_surplus", "HYBRID", (0, 1), "SGD", "STEP", 4000),
        ],
        name_func=parameterized_name_func,
    )
    def test_native_allocations(
        self,
        _,
        layout,
        ratios,
        optim="SGD",
        score="STEP",
        rows=100003,
        width=128,
        init_capacity=None,
    ):
        from dynamicemb import DynamicEmbScoreStrategy
        from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
        from dynamicemb.optimizer import DynamicEmbOptimType
        from dynamicemb.state.storage_layout import CachePolicy, StorageTier
        from fbgemm_gpu.split_embedding_configs import EmbOptimType

        optimizer = {
            "SGD": EmbOptimType.EXACT_SGD,
            "ROWWISE": EmbOptimType.EXACT_ROWWISE_ADAGRAD,
            "FTRL": DynamicEmbOptimType.FTRL,
        }[optim]
        options, estimates = [], []
        for i, ratio in enumerate(ratios):
            dim = 2048 if i else (63 if optim == "ROWWISE" else 64)
            capacity = 897 if i else rows
            state_dim = {"SGD": 0, "ROWWISE": 4, "FTRL": 2 * dim}[optim]
            table = EmbeddingBagConfig(num_embeddings=capacity, embedding_dim=dim)
            cfg = feature_pb2.DynamicEmbedding(
                max_capacity=capacity,
                bucket_capacity=width,
                score_strategy=score[0] if isinstance(score, tuple) else score,
            )
            with mock.patch.dict(os.environ, {"WORLD_SIZE": "1"}):
                opt = dynamicemb_util.build_dynamicemb_constraints(
                    cfg, table
                ).dynamicemb_options
            if isinstance(score, tuple):
                opt.score_strategy = tuple(
                    DynamicEmbScoreStrategy[name] for name in score
                )
            opt.dim, opt.embedding_dtype, opt.index_type = (
                dim,
                torch.float32,
                torch.int64,
            )
            if init_capacity == "max":
                opt.init_capacity = opt.max_capacity
            elif init_capacity is not None:
                opt.init_capacity = init_capacity
            opt.caching = layout == "CACHING"
            tensor = torch.empty(table.num_embeddings, dim, device="meta")
            tensor._optimizer_classes = [
                {
                    "SGD": optimizers.SGD,
                    "ROWWISE": rowwise_adagrad.RowWiseAdagrad,
                    "FTRL": FTRL,
                }[optim]
            ]
            m = DynamicEmbTableStorage.from_options(tensor, opt, ratio=ratio)
            opt.local_hbm_for_values = m.local_hbm_for_values
            self.assertEqual(
                opt.local_hbm_for_values,
                int(ratio * opt.max_capacity * (dim + state_dim) * 4),
            )
            options.append(opt)
            estimates.append((m.storage.hbm, m.storage.ddr))

        def build(opts):
            return BatchedDynamicEmbeddingTablesV2(
                table_options=opts,
                table_names=[f"t{i}" for i in range(len(opts))],
                feature_table_map=list(range(len(opts))),
                device=torch.device("cuda", torch.cuda.current_device()),
                optimizer=optimizer,
            )

        any_growable = any(
            opt.init_capacity is not None and opt.init_capacity != opt.max_capacity
            for opt in options
        )
        module = build(options)
        tiers = {
            "CACHING": StorageTier.HBM | StorageTier.DDR,
            "HYBRID": StorageTier.HBM | StorageTier.DDR,
            "HBM_ONLY": StorageTier.HBM,
            "HOST_ONLY": StorageTier.DDR,
        }
        self.assertEqual(module._storage_layout.tiers, tiers[layout])
        self.assertEqual(
            module._storage_layout.cache_policy,
            CachePolicy.INCLUSIVE if layout == "CACHING" else None,
        )
        if layout in ("CACHING", "HBM_ONLY", "HOST_ONLY"):
            expect_rows = score == "NO_EVICTION" or any_growable
            self.assertEqual(
                module._storage._state.key_index_map.use_rows_, expect_rows
            )
        actual = self._allocated(module)
        # values and key-map metadata both land on HBM, so compare the total
        # HBM allocation against the estimated table HBM cost, and the host
        # values against the estimated DDR cost
        actual_totals = (actual[0] + actual[2], actual[1])
        expected = tuple(map(sum, zip(*estimates)))
        if not any_growable and (
            layout == "CACHING"
            or score == "NO_EVICTION"
            or all(0 < ratio < 1 for ratio in ratios)
        ):
            self.assertEqual(actual_totals, expected)
        else:
            for used, reserved in zip(actual_totals, expected):
                self.assertLessEqual(used, reserved)
        if ratios == (0, 1):
            self.assertEqual(self._allocated(build(options[::-1])), actual)


def _has_rocksdb() -> bool:
    try:
        import tzrec_ext.rocksdb  # noqa: F401
    except ImportError:
        return False
    return dynamicemb_util.has_dynamicemb


@unittest.skipUnless(_has_rocksdb(), "tzrec_ext.rocksdb is not installed; skipping.")
@mark_ci_scope("gpu")
class RocksDBTableTest(unittest.TestCase):
    """Constraints and storage estimates of tables the planner may offload."""

    NUM_EMBEDDINGS = 1 << 20
    EMBEDDING_DIM = 16

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required.")
    def test_publish_after_rocksdb_maintenance(self):
        from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
        from dynamicemb.dynamicemb_config import EvictedItemMode
        from fbgemm_gpu.split_embedding_configs import EmbOptimType
        from tzrec_ext.rocksdb import BackendConfig, RocksDBSession
        from tzrec_ext.rocksdb.storage import RocksDBStorageFactory

        root = make_test_dir()
        runtime = rocksdb_util.RocksDBRuntime(
            train_pb2.RocksDBConfig(root_dir=root), root, "train"
        )
        self.addCleanup(runtime.close)
        config = BackendConfig(32 << 20, 32 << 20, 1 << 20, 64 << 20, io_threads=2)
        session = RocksDBSession(config, os.path.join(root, "db"))
        self.addCleanup(session.close)
        opt = _table_options(8, 8, score_strategy="STEP")
        opt.dim, opt.embedding_dtype, opt.index_type = 8, torch.float32, torch.int64
        opt.caching, opt.local_hbm_for_values = True, 64
        opt.evicted_item_mode = EvictedItemMode.RETAIN_KEY
        opt.external_storage = RocksDBStorageFactory(config, "t", session)
        module = BatchedDynamicEmbeddingTablesV2(
            table_options=[opt],
            table_names=["t"],
            feature_table_map=[0],
            optimizer=EmbOptimType.EXACT_SGD,
        )
        runtime.attach(module)
        key = torch.tensor([7], device="cuda")
        offsets = torch.tensor([0, 1], device="cuda")
        module(key, offsets).sum().backward()
        module.flush()
        before, _ = dynamicemb_util.lookup_embeddings_for_publish(module, key, 0)
        # Two low-score DB records will be reclaimed; key 7 also lives in cache.
        ids = torch.arange(100, 101 + opt.max_capacity, device="cuda")
        scores = torch.full_like(ids, 1000)
        scores[0] = 0
        module.tables.insert(
            ids,
            torch.zeros_like(ids),
            torch.ones(ids.numel(), 8, device="cuda"),
            scores,
        )
        runtime.evict()
        evicted = module.pop_evicted_keys()["t"].to(device="cuda", dtype=torch.int64)
        self.assertEqual(sorted(evicted.tolist()), [7, 100])
        chunks, missing = dynamicemb_util.lookup_embeddings_for_publish(
            module, evicted, 0
        )
        self.assertEqual(missing.tolist(), [100])
        self.assertEqual(chunks[0][0].tolist(), [7])
        torch.testing.assert_close(chunks[0][1], before[0][1])

    @mock.patch.dict(os.environ, {"WORLD_SIZE": "2"})
    def test_storage_estimate(self):
        from tzrec_ext.rocksdb import (
            BackendConfig,
            index_entry_bytes,
            logical_row_bytes,
            metadata_cache_bytes,
        )
        from tzrec_ext.rocksdb.storage import RocksDBStorageFactory

        rows, ratio = self.NUM_EMBEDDINGS // 2, 0.01
        tensor = torch.empty(self.NUM_EMBEDDINGS, self.EMBEDDING_DIM)
        options = _table_options(
            self.NUM_EMBEDDINGS, self.EMBEDDING_DIM, score_strategy="STEP"
        )
        options.caching = True
        host_memory = DynamicEmbTableStorage.from_options(tensor, options, ratio=ratio)
        options.external_storage = RocksDBStorageFactory(BackendConfig(0, 0, 0, 0), "")
        memory = DynamicEmbTableStorage.from_options(tensor, options, ratio=ratio)
        storages = dynamicemb_util.dynamicemb_calculate_shard_storages(
            sharder_data=None,
            sharding_type=ShardingType.ROW_WISE.value,
            tensor=tensor,
            compute_device="cuda",
            compute_kernel=EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value,
            shard_sizes=[[rows, self.EMBEDDING_DIM]] * 2,
            batch_sizes=[16],
            world_size=2,
            local_world_size=2,
            input_lengths=[1.0],
            num_poolings=[1.0],
            is_pooled=True,
            input_data_type_size=4,
            output_data_type_size=4,
            dynamicemb_options=options,
            dynamicemb_storage=memory,
        )
        row_bytes = logical_row_bytes(self.EMBEDDING_DIM, 0, 4)
        index_bytes = index_entry_bytes()
        meta = metadata_cache_bytes(rows, row_bytes)
        writeback = memory.resident_rows * row_bytes
        live_bytes = math.ceil(
            rocksdb_util.SST_FACTOR * rows * (row_bytes + index_bytes)
        )
        self.assertEqual(memory.storage.ddr, meta)
        self.assertEqual(memory.storage.ssd, live_bytes + writeback)
        self.assertEqual(memory.row_cache_bytes, 0)
        self.assertEqual(memory.row_cache_ratio, 0.0)
        for storage in storages:
            # The GPU cache tier alone on HBM -- its values and key maps,
            # without the backing table's map, which stays in the database
            # -- the block cache's share on DDR, the table's growth on SSD.
            self.assertGreaterEqual(storage.hbm, memory.storage.hbm)
            self.assertLess(storage.hbm, host_memory.storage.hbm)
            self.assertEqual(storage.ddr, meta)
            self.assertEqual(storage.ssd, live_bytes + writeback)

        from tzrec_ext.rocksdb import row_cache_capacity_bytes, value_record_bytes

        val_bytes = value_record_bytes(self.EMBEDDING_DIM, 0, 4)
        requested_rc = rows * val_bytes // 5
        expected_rc = row_cache_capacity_bytes(requested_rc, val_bytes, True)
        options.external_storage = RocksDBStorageFactory(
            BackendConfig(0, 0, 0, 0), "", row_cache_bytes=requested_rc
        )
        with_rc = DynamicEmbTableStorage.from_options(tensor, options, ratio=ratio)
        self.assertEqual(with_rc.row_cache_bytes, expected_rc)
        self.assertAlmostEqual(
            with_rc.row_cache_ratio, expected_rc / (rows * val_bytes)
        )
        self.assertEqual(with_rc.storage.ddr, meta + expected_rc)
        self.assertEqual(with_rc.storage.hbm, memory.storage.hbm)
        self.assertEqual(with_rc.storage.ssd, memory.storage.ssd)
        options.external_storage = RocksDBStorageFactory(BackendConfig(0, 0, 0, 0), "")
        by_ratio = DynamicEmbTableStorage.from_options(
            tensor, options, ratio=ratio, row_cache_ratio=0.2
        )
        self.assertEqual(by_ratio, with_rc)
        aligned = DynamicEmbTableStorage.from_options(
            tensor,
            options,
            ratio=ratio,
            rocksdb_block_size=1024,
            rocksdb_block_align=True,
        )
        self.assertEqual(
            aligned.storage.ddr,
            metadata_cache_bytes(rows, row_bytes, block_size=1024, block_align=True),
        )
        self.assertNotEqual(
            aligned.storage.ddr,
            metadata_cache_bytes(rows, row_bytes, block_size=1024),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required.")
    def test_fused_cache_matches_the_plan(self):
        # Tables of different widths planned at different ratios (and distinct
        # host row-cache budgets) still fuse, and every table keeps the GPU
        # and host cache capacities its own planned budget buys.
        from dynamicemb import (
            DynamicEmbPoolingMode,
            DynamicEmbScoreStrategy,
            DynamicEmbTableOptions,
            EmbOptimType,
        )
        from dynamicemb.batched_dynamicemb_tables import (
            BatchedDynamicEmbeddingTablesV2,
        )
        from dynamicemb.state.storage_layout import (
            CachePolicy,
            StorageLayout,
            StorageTier,
        )
        from tzrec_ext.rocksdb import BackendConfig, RocksDBSession
        from tzrec_ext.rocksdb.storage import RocksDBStorageFactory

        test_dir = make_test_dir()
        config = BackendConfig(32 << 20, 32 << 20, 1 << 20, 64 << 20, io_threads=2)
        session = RocksDBSession(config, os.path.join(test_dir, "db"))
        ratios, tables = [0.01, 0.04], [(300_000, 16), (700_000, 48)]
        rc_requests = [1 << 18, 1 << 19]
        options, estimates, expected_hbm_bytes, expected_rc_bytes = [], [], 0, 0
        for i, ((rows, dim), ratio, rc_req) in enumerate(
            zip(tables, ratios, rc_requests)
        ):
            option = DynamicEmbTableOptions(
                dim=dim,
                max_capacity=rows,
                index_type=torch.int64,
                embedding_dtype=torch.float32,
                device_id=0,
                caching=True,
                score_strategy=DynamicEmbScoreStrategy.STEP,
                external_storage=RocksDBStorageFactory(
                    config, f"m.t{i}", session, row_cache_bytes=rc_req
                ),
            )
            # An Adam table carries 2 x dim optimizer state per row.
            tensor = torch.empty(rows, dim)
            tensor._optimizer_classes = [optimizers.Adam]
            memory = DynamicEmbTableStorage.from_options(tensor, option, ratio=ratio)
            option.local_hbm_for_values = memory.local_hbm_for_values
            options.append(option)
            estimates.append(memory.resident_rows)
            expected_hbm_bytes += memory.storage.hbm
            expected_rc_bytes += memory.row_cache_bytes
        self.assertEqual(options[0], options[1])
        module = BatchedDynamicEmbeddingTablesV2(
            table_options=options,
            table_names=["t0", "t1"],
            feature_table_map=[0, 1],
            pooling_mode=DynamicEmbPoolingMode.SUM,
            optimizer=EmbOptimType.ADAM,
        )
        try:
            self.assertEqual(
                module._storage_layout,
                StorageLayout(StorageTier.HBM | StorageTier.EXTERNAL, CachePolicy.NINE),
            )
            self.assertEqual(
                list(module.cache._state.key_index_map.per_table_capacity_),
                estimates,
            )
            cache_state = module.cache._state
            km = cache_state.key_index_map
            actual_hbm_bytes = sum(
                cache_state.buffers.num_bytes(t)
                for t in range(cache_state.buffers.num_tables)
            ) + sum(
                t.nbytes
                for t in (
                    km.table_storage_,
                    km.bucket_sizes,
                    km._ref_counter,
                    km.overflow_table_storage_,
                    km.overflow_bucket_sizes,
                    km.overflow_output_offsets_,
                )
                if t is not None
            )
            self.assertEqual(actual_hbm_bytes, expected_hbm_bytes)
            # Touch both tables and flush so both lazy row caches allocate.
            module.tables.bind_cache(module.cache)
            indices = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
            offsets = torch.tensor([0, 1, 2], dtype=torch.int64, device="cuda")
            module(indices, offsets).sum().backward()
            module.flush()
            self.assertEqual(session.stats()["row_cache"]["bytes"], expected_rc_bytes)
        finally:
            session.close()

    def test_harmonic_effective_bandwidth_three_tier_ordering(self):
        try:
            from tzrec_ext.rocksdb import BackendConfig
            from tzrec_ext.rocksdb.storage import RocksDBStorageFactory
        except ModuleNotFoundError as e:
            self.skipTest(f"tzrec_ext.rocksdb.storage needs {e.name}")

        from types import SimpleNamespace

        from dynamicemb import DynamicEmbTableOptions
        from torchrec.distributed.planner.types import Shard, Storage, Topology

        topology = Topology(
            world_size=1,
            compute_device="cuda",
            hbm_mem_bw=1000.0,
            hbm_to_ddr_mem_bw=40.0,
            ssd_mem_bw=1.2,
        )
        rows = 100_000

        def _make_option(
            *, caching, ratio, row_cache_ratio=0.0, rocksdb=False, stats=None
        ):
            external_storage = (
                RocksDBStorageFactory(BackendConfig(0, 0, 0, 0), "t")
                if rocksdb
                else None
            )
            dynamicemb_options = DynamicEmbTableOptions(
                max_capacity=rows,
                caching=caching,
                external_storage=external_storage,
            )
            table_storage = DynamicEmbTableStorage(
                resident_rows=int(rows * ratio),
                backing_rows=rows,
                local_hbm_for_values=0,
                storage=Storage(0, 0, 0),
                row_cache_bytes=int(row_cache_ratio * rows * 64),
                row_cache_ratio=row_cache_ratio,
            )
            return SimpleNamespace(
                dynamicemb_options=dynamicemb_options,
                cache_params=SimpleNamespace(stats=stats) if stats else None,
                cache_load_factor=ratio,
                dynamicemb_storage=table_storage,
                shards=[Shard(size=[rows, 8], offset=[0, 0])],
            )

        hbm_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            _make_option(caching=False, ratio=1.0), topology
        )
        host_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            _make_option(caching=False, ratio=0.0), topology
        )
        hybrid_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            _make_option(caching=False, ratio=0.5), topology
        )
        ddr_cache_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            _make_option(caching=True, ratio=0.1), topology
        )
        rocksdb_row_cache_0_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            _make_option(caching=True, ratio=0.1, row_cache_ratio=0.0, rocksdb=True),
            topology,
        )
        rocksdb_row_cache_20_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            _make_option(caching=True, ratio=0.1, row_cache_ratio=0.2, rocksdb=True),
            topology,
        )
        rocksdb_row_cache_60_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            _make_option(caching=True, ratio=0.1, row_cache_ratio=0.6, rocksdb=True),
            topology,
        )

        hybrid_low_ratio_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            _make_option(caching=False, ratio=0.1), topology
        )
        ddr_cache_deduplicated_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            SimpleNamespace(
                **_make_option(caching=True, ratio=0.1).__dict__,
                dynamicemb_lookup_scale=0.5,
            ),
            topology,
        )
        rocksdb_deduplicated_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            SimpleNamespace(
                **_make_option(
                    caching=True, ratio=0.1, row_cache_ratio=0.2, rocksdb=True
                ).__dict__,
                dynamicemb_lookup_scale=0.5,
            ),
            topology,
        )
        rocksdb_default_prior_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            _make_option(caching=True, ratio=0.1, row_cache_ratio=0.1, rocksdb=True),
            topology,
        )
        rocksdb_explicit_prior_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            SimpleNamespace(
                **_make_option(
                    caching=True, ratio=0.1, row_cache_ratio=0.1, rocksdb=True
                ).__dict__,
                rocksdb_capacity_prior=1.0,
            ),
            topology,
        )
        rocksdb_high_gpu_cache_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            SimpleNamespace(
                **_make_option(
                    caching=True, ratio=0.5, row_cache_ratio=0.1, rocksdb=True
                ).__dict__,
                rocksdb_capacity_prior=2.0,
            ),
            topology,
        )
        rocksdb_low_gpu_cache_bw = dynamicemb_util._dynamicemb_effective_bandwidth(
            SimpleNamespace(
                **_make_option(
                    caching=True, ratio=0.1, row_cache_ratio=0.1, rocksdb=True
                ).__dict__,
                rocksdb_capacity_prior=2.0,
            ),
            topology,
        )

        self.assertAlmostEqual(hbm_bw, 100.0)
        self.assertAlmostEqual(host_bw, 12.0)
        self.assertGreater(hbm_bw, ddr_cache_deduplicated_bw)
        self.assertGreater(ddr_cache_deduplicated_bw, ddr_cache_bw)
        self.assertGreater(rocksdb_deduplicated_bw, rocksdb_row_cache_20_bw)
        self.assertAlmostEqual(rocksdb_default_prior_bw, rocksdb_explicit_prior_bw)
        self.assertGreater(hybrid_bw, host_bw)
        self.assertLess(hybrid_low_ratio_bw, host_bw)
        self.assertGreater(ddr_cache_bw, rocksdb_row_cache_60_bw)
        self.assertGreater(rocksdb_row_cache_60_bw, rocksdb_row_cache_20_bw)
        self.assertGreater(rocksdb_row_cache_20_bw, rocksdb_row_cache_0_bw)
        # Compaction cost scales smoothly with combined GPU cache + row cache.
        self.assertGreater(rocksdb_high_gpu_cache_bw, rocksdb_low_gpu_cache_bw)
        # Diminishing marginal latency reduction per unit row cache ratio.
        latency_0 = 1.0 / rocksdb_row_cache_0_bw
        latency_20 = 1.0 / rocksdb_row_cache_20_bw
        latency_60 = 1.0 / rocksdb_row_cache_60_bw
        self.assertGreater(
            (latency_0 - latency_20) / 0.2, (latency_20 - latency_60) / 0.4
        )

    def test_populate_dynamicemb_perf_scales(self):
        from types import SimpleNamespace

        from torchrec.distributed.planner.types import (
            ParameterConstraints,
            Shard,
            Storage,
        )
        from tzrec_ext.rocksdb import value_record_bytes
        from tzrec_ext.rocksdb.storage import RocksDBStorageFactory

        def _make_rocksdb_option(
            table_fqn,
            name,
            rows,
            embedding_dim,
            pooling_factor,
            row_cache_bytes,
            row_cache_ratio,
            optimizer_class=None,
        ):
            tensor = torch.empty(rows, embedding_dim, device="meta")
            if optimizer_class is not None:
                tensor._optimizer_classes = [optimizer_class]
            return SimpleNamespace(
                fqn=table_fqn,
                name=name,
                tensor=tensor,
                input_lengths=[pooling_factor],
                shards=[Shard(size=[rows, embedding_dim], offset=[0, 0])],
                dynamicemb_options=SimpleNamespace(
                    caching=True,
                    max_capacity=rows,
                    external_storage=RocksDBStorageFactory(
                        None, table_fqn, row_cache_bytes=row_cache_bytes
                    ),
                ),
                dynamicemb_storage=DynamicEmbTableStorage(
                    resident_rows=10,
                    backing_rows=rows,
                    local_hbm_for_values=1,
                    storage=Storage(hbm=1, ddr=1 + row_cache_bytes, ssd=1),
                    row_cache_bytes=row_cache_bytes,
                    row_cache_ratio=row_cache_ratio,
                ),
            )

        # Without unique ID factor: attaches traffic-conserving capacity prior
        # (table_value_bytes / weighted_mean_capacity) including optimizer
        # state bytes, and leaves dynamicemb_lookup_scale unset.
        options_without_unique_id_factor = [
            _make_rocksdb_option("m.large", "large", 1000, 16, 1.0, 0, 0.0, FTRL),
            _make_rocksdb_option("m.large", "large", 1000, 16, 1.0, 1000, 0.25, FTRL),
            _make_rocksdb_option("m.small", "small", 100, 16, 10.0, 0, 0.0),
            _make_rocksdb_option("m.small", "small", 100, 16, 10.0, 100, 0.25),
        ]
        dynamicemb_util._populate_dynamicemb_perf_scales(
            options_without_unique_id_factor
        )
        self.assertFalse(
            hasattr(options_without_unique_id_factor[0], "dynamicemb_lookup_scale")
        )
        large_table_prior = options_without_unique_id_factor[0].rocksdb_capacity_prior
        small_table_prior = options_without_unique_id_factor[2].rocksdb_capacity_prior
        expected_ratio = (1000 * value_record_bytes(16, 32, 4)) / (
            100 * value_record_bytes(16, 0, 4)
        )
        self.assertAlmostEqual(large_table_prior / small_table_prior, expected_ratio)
        self.assertAlmostEqual(
            1.0 * large_table_prior + 10.0 * small_table_prior, 1.0 + 10.0
        )

        # With unique ID factor on all participating RocksDB tables (even when
        # a built-in DDR caching table lacks unique ID factor), sets
        # dynamicemb_lookup_scale (including unique_id_factor > pooling_factor
        # clamped to 1.0 and measured unique_id_factor == 0.0) and leaves
        # rocksdb_capacity_prior unset (defaults to 1.0).
        builtin_ddr_option = SimpleNamespace(
            fqn="m.ddr_only",
            name="ddr_only",
            tensor=torch.empty(100, 16, device="meta"),
            input_lengths=[2.0],
            shards=[Shard(size=[100, 16], offset=[0, 0])],
            dynamicemb_options=SimpleNamespace(caching=True, external_storage=None),
        )
        options_with_unique_id_factor = [
            _make_rocksdb_option("m.large", "large", 1000, 16, 10.0, 0, 0.0),
            _make_rocksdb_option("m.large", "large", 1000, 16, 10.0, 1000, 0.25),
            _make_rocksdb_option("m.small", "small", 100, 16, 5.0, 0, 0.0),
            _make_rocksdb_option("m.small", "small", 100, 16, 5.0, 100, 0.25),
            _make_rocksdb_option("m.empty", "empty", 100, 16, 1.0, 0, 0.0),
            _make_rocksdb_option("m.empty", "empty", 100, 16, 1.0, 100, 0.25),
            builtin_ddr_option,
        ]
        large_table_constraints = ParameterConstraints()
        large_table_constraints.unique_id_factor = 4.0
        small_table_constraints = ParameterConstraints()
        small_table_constraints.unique_id_factor = 8.0
        empty_table_constraints = ParameterConstraints()
        empty_table_constraints.unique_id_factor = 0.0
        dynamicemb_util._populate_dynamicemb_perf_scales(
            options_with_unique_id_factor,
            constraints={
                "m.large": large_table_constraints,
                "m.small": small_table_constraints,
                "m.empty": empty_table_constraints,
            },
        )
        self.assertAlmostEqual(
            options_with_unique_id_factor[0].dynamicemb_lookup_scale, 0.4
        )
        self.assertAlmostEqual(
            options_with_unique_id_factor[2].dynamicemb_lookup_scale, 1.0
        )
        self.assertAlmostEqual(
            options_with_unique_id_factor[4].dynamicemb_lookup_scale, 0.0
        )
        self.assertFalse(hasattr(builtin_ddr_option, "dynamicemb_lookup_scale"))
        for option in options_with_unique_id_factor:
            self.assertFalse(hasattr(option, "rocksdb_capacity_prior"))

        # Partial unique ID factor across participating RocksDB tables triggers
        # the fallback capacity prior while retaining measured lookup scales.
        options_with_partial_unique_id_factor = [
            _make_rocksdb_option("m.large", "large", 1000, 16, 10.0, 0, 0.0),
            _make_rocksdb_option("m.large", "large", 1000, 16, 10.0, 1000, 0.25),
            _make_rocksdb_option("m.small", "small", 100, 16, 4.0, 0, 0.0),
            _make_rocksdb_option("m.small", "small", 100, 16, 4.0, 100, 0.25),
        ]
        dynamicemb_util._populate_dynamicemb_perf_scales(
            options_with_partial_unique_id_factor,
            constraints={"m.large": large_table_constraints},
        )
        self.assertAlmostEqual(
            options_with_partial_unique_id_factor[0].dynamicemb_lookup_scale, 0.4
        )
        self.assertFalse(
            hasattr(options_with_partial_unique_id_factor[2], "dynamicemb_lookup_scale")
        )
        partial_large_prior = options_with_partial_unique_id_factor[
            0
        ].rocksdb_capacity_prior
        partial_small_prior = options_with_partial_unique_id_factor[
            2
        ].rocksdb_capacity_prior
        self.assertAlmostEqual(partial_large_prior / partial_small_prior, 10.0)
        # Effective lookup traffic is 0.4 * 10.0 = 4.0 for large and 4.0 for small.
        self.assertAlmostEqual(
            4.0 * partial_large_prior + 4.0 * partial_small_prior, 8.0
        )


if __name__ == "__main__":
    unittest.main()
