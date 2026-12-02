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
from pathlib import Path
from unittest import mock

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from parameterized import parameterized
from torch import nn
from torchrec.distributed.sharding_plan import construct_module_sharding_plan, row_wise
from torchrec.distributed.types import PipelineType, ShardingPlan
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

from tzrec.protos import feature_pb2, train_pb2
from tzrec.utils import dynamicemb_util
from tzrec.utils.delta_embedding_dump import DeltaEmbeddingDumper
from tzrec.utils.dist_util import PrefetchTrainPipelineSparseDist, create_train_pipeline
from tzrec.utils.rocksdb_util import RocksDBRuntime
from tzrec.utils.runtime import ShardedModelRuntime
from tzrec.utils.test_util import make_test_dir, mark_ci_scope, parameterized_name_func

if dynamicemb_util.has_dynamicemb:
    # The wheel captures the default process group when this module is imported.
    from dynamicemb.dump_load import get_dynamic_emb_module


class _BagModel(nn.Module):
    def __init__(self, table, device):
        super().__init__()
        self.ebc = EmbeddingBagCollection([table], device=torch.device("meta"))
        self.scale = nn.Parameter(torch.ones((), device=device))

    def forward(self, features):
        pred = self.ebc(features).values() * self.scale
        return pred.mean(), pred.detach()


@mark_ci_scope("gpu")
@unittest.skipUnless(
    torch.cuda.is_available() and dynamicemb_util.has_dynamicemb,
    "requires CUDA and DynamicEmb",
)
class PrefetchPipelineTest(unittest.TestCase):
    def setUp(self):
        self.root = make_test_dir()
        self.addCleanup(shutil.rmtree, self.root)
        self.device = torch.device("cuda", torch.cuda.current_device())
        dist.init_process_group(
            "nccl",
            init_method="file://" + os.path.abspath(os.path.join(self.root, "pg")),
            rank=0,
            world_size=1,
        )
        self.addCleanup(dist.destroy_process_group)

    def _shard(self, model, tables, prefetch, backend=None):
        runtime = ShardedModelRuntime(mock.Mock(), None, rocksdb=backend)
        with mock.patch("tzrec.utils.runtime.create_planner") as planner:
            planner.return_value.collective_plan.return_value = ShardingPlan(
                {"ebc": tables}
            )
            dmp = runtime.shard(
                model,
                device=self.device,
                batch_size=1,
                checkpoint_path=None,
                pipeline_type=PipelineType.TRAIN_PREFETCH_SPARSE_DIST
                if prefetch
                else PipelineType.NONE,
            )
        pipeline = create_train_pipeline(dmp, torch.optim.SGD([model.scale], lr=0.001))
        self.assertEqual(
            isinstance(pipeline, PrefetchTrainPipelineSparseDist), prefetch
        )
        return runtime, dmp, pipeline

    def test_uvm_eval_releases_locks(self):
        from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
            SplitTableBatchedEmbeddingBagsCodegen,
        )

        table = EmbeddingBagConfig(
            name="t", feature_names=["feature"], num_embeddings=4096, embedding_dim=8
        )
        model = _BagModel(table, self.device)
        tables = construct_module_sharding_plan(
            model.ebc,
            {"t": row_wise(compute_kernel="fused_uvm_caching")},
            local_size=1,
            world_size=1,
            device_type="cuda",
        )
        runtime, dmp, pipeline = self._shard(model, tables, True)
        (cache,) = [
            m
            for lookup in model.ebc._lookups
            for m in lookup.modules()
            if isinstance(m, SplitTableBatchedEmbeddingBagsCodegen)
        ]
        batch = KeyedJaggedTensor.from_lengths_sync(
            keys=["feature"],
            values=torch.arange(32),
            lengths=torch.tensor([32]),
        )
        iterator = iter([batch, batch])
        pipeline.progress(iterator)
        runtime.maintain(global_step=0)
        with pipeline.pause_for_eval(), torch.no_grad():
            dmp.eval()
            evaluation = create_train_pipeline(dmp)
            evaluation.progress(iter([batch]))
            evaluation.detach()
            self.assertEqual(cache.lxu_cache_locking_counter.count_nonzero(), 0)
            dmp.train()
        pipeline.progress(iterator)
        self.assertTrue(pipeline.input_drained)
        self.assertTrue(cache.lock_cache_line)
        self.assertEqual(cache.lxu_cache_locking_counter.count_nonzero(), 0)

    @parameterized.expand(
        [("memory", False), ("rocksdb", True)], name_func=parameterized_name_func
    )
    def test_prefetch_matches_sparse_dist(self, name, use_rocksdb):
        from dynamicemb import DynamicEmbOptimType
        from dynamicemb.dynamicemb_config import EvictedItemMode

        device = self.device
        batches = [
            KeyedJaggedTensor.from_lengths_sync(
                keys=["feature"],
                values=torch.cat([torch.arange(32), torch.arange(192) + 32 + i * 192]),
                lengths=torch.tensor([224]),
            )
            for i in range(6)
        ]
        batches.append(
            KeyedJaggedTensor.from_lengths_sync(
                keys=["feature"],
                values=torch.arange(8192),
                lengths=torch.tensor([8192]),
            )
        )

        def run(prefetch):
            table = EmbeddingBagConfig(
                name="t",
                feature_names=["feature"],
                num_embeddings=4096,
                embedding_dim=8,
            )
            options = dynamicemb_util.build_dynamicemb_constraints(
                feature_pb2.DynamicEmbedding(
                    max_capacity=4096,
                    score_strategy="STEP",
                    initializer_args=feature_pb2.DynamicEmbInitializerArgs(
                        mode="CONSTANT", value=0.01
                    ),
                ),
                table,
            ).dynamicemb_options
            options.caching = True
            options.local_hbm_for_values = 512 * 8 * 3 * 4
            options.dim = 8
            options.embedding_dtype = torch.float32
            options.index_type = torch.int64
            backend = None
            if use_rocksdb:
                try:
                    from tzrec_ext.rocksdb import BackendConfig
                    from tzrec_ext.rocksdb.storage import RocksDBStorageFactory
                except ModuleNotFoundError:
                    self.skipTest("requires tzrec-ext RocksDB")
                config = BackendConfig(
                    32 << 20, 32 << 20, 1 << 20, 64 << 20, io_threads=2
                )
                options.evicted_item_mode = EvictedItemMode.RETAIN_KEY
                options.external_storage = RocksDBStorageFactory(config, "t")
                backend = RocksDBRuntime(
                    train_pb2.RocksDBConfig(root_dir=self.root), self.root, "train"
                )
                self.addCleanup(backend.close)
            model = _BagModel(table, device)
            tables = construct_module_sharding_plan(
                model.ebc,
                {"t": row_wise(compute_kernel="customized_kernel")},
                local_size=1,
                world_size=1,
                device_type="cuda",
            )
            t = dynamicemb_util.TZRecDynamicEmbParameterSharding.with_options(
                tables["t"], options
            )
            t.ftrl_fused_params = {"optimizer": DynamicEmbOptimType.FTRL}
            tables["t"] = t
            runtime, dmp, pipeline = self._shard(model, tables, prefetch, backend)
            (module,) = get_dynamic_emb_module(dmp)
            if use_rocksdb:
                cold = torch.arange(
                    100000, 100000 + options.max_capacity + 1, device=device
                )
                zeros = torch.zeros_like(cold)
                module.tables.insert(
                    cold, zeros, torch.zeros(cold.numel(), 24, device=device), zeros
                )
            initial_score = module._scores["t"]
            iterator = iter(batches)
            outputs = []
            streams = []
            output_dir = Path(self.root) / ("prefetch" if prefetch else "default")
            dumper = DeltaEmbeddingDumper(
                dmp,
                train_pb2.DeltaEmbeddingDumpConfig(
                    paired_dump_interval_steps=3, dump_evicted_tombstones=use_rocksdb
                ),
                str(output_dir),
                device,
                rocksdb=backend,
            )
            self.addCleanup(dumper.close)
            original = module.prefetch

            def record_prefetch(*args, **kwargs):
                streams.append(torch.cuda.current_stream(device))
                return original(*args, **kwargs)

            with mock.patch.object(module, "prefetch", side_effect=record_prefetch):
                for step in range(6):
                    outputs.append(pipeline.progress(iterator).cpu())
                    runtime.maintain(global_step=step)
                    dumper.maybe_dump(step)
                    if step == 3:
                        module.dump(str(output_dir / "ckpt"), optim=True)
                        self.assertEqual(module._scores["t"], initial_score + step + 1)
                    if prefetch and step in (0, 2, 4):
                        pipeline.prefetch_next()
                        pipeline.prefetch_next()
                        self.assertEqual(len(module._prefetch_states), 1)
                dumper.final_dump(5)
                self.assertEqual(len(streams), 6)
                self.assertTrue(
                    all(
                        (s != torch.cuda.current_stream(device)) == prefetch
                        for s in streams
                    )
                )
                self.assertFalse(module._prefetch_states)
                self.assertEqual(
                    torch.count_nonzero(module.cache._state.key_index_map._ref_counter),
                    0,
                )
                module.flush()
                rows = list(
                    module.tables.export_keys_values(torch.device("cpu"), 4096, 0)
                )
                keys, values, optim, scores = (torch.cat(parts) for parts in zip(*rows))
                order = keys.argsort()
                self.assertEqual(int((keys < 100000).sum()), 32 + 6 * 192)
                if prefetch and use_rocksdb:
                    with self.assertRaisesRegex(RuntimeError, "GPU cache holds"):
                        pipeline.prefetch_next()
                return outputs, [data[order] for data in (keys, values, optim, scores)]

        expected = run(False)
        actual = run(True)
        torch.testing.assert_close(actual, expected)
        for step, trained_rows in [(3, 32 + 4 * 192), (5, 32 + 2 * 192)]:
            shards = [
                pq.read_table(
                    Path(self.root)
                    / mode
                    / "delta_embedding_dump"
                    / f"delta_embedding_step_{step}.parquet"
                ).sort_by("key_id")
                for mode in ("default", "prefetch")
            ]
            sources = shards[0]["source"].to_pylist()
            deleted = sources.count("dynamicemb_evicted")
            if use_rocksdb and step == 3:
                self.assertGreater(deleted, 0)
            self.assertEqual(shards[0].num_rows - deleted, trained_rows)
            self.assertTrue(shards[0].equals(shards[1]))
