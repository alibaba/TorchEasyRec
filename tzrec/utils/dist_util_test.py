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
from torchrec.distributed.test_utils.multi_process import MultiProcessTestBase
from torchrec.distributed.types import PipelineType, ShardingPlan
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.optim import KeyedOptimizerWrapper
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

from tzrec.optim.optimizer import TZRecOptimizer
from tzrec.protos import feature_pb2, train_pb2
from tzrec.utils import checkpoint_util, dynamicemb_util
from tzrec.utils.delta_embedding_dump import DeltaEmbeddingDumper
from tzrec.utils.dist_util import PrefetchTrainPipelineSparseDist, create_train_pipeline
from tzrec.utils.runtime import ShardedModelRuntime
from tzrec.utils.test_util import (
    ci_resources,
    make_test_dir,
    mark_ci_scope,
    parameterized_name_func,
)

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


def _shard(model, tables, prefetch, steps=1, scaler=None, check_all=False):
    runtime = ShardedModelRuntime(mock.Mock(), None)
    with mock.patch("tzrec.utils.runtime.create_planner") as planner:
        planner.return_value.collective_plan.return_value = ShardingPlan(
            {"ebc": tables}
        )
        dmp = runtime.shard(
            model,
            device=model.scale.device,
            batch_size=1,
            checkpoint_path=None,
            pipeline_type=PipelineType.TRAIN_PREFETCH_SPARSE_DIST
            if prefetch
            else PipelineType.NONE,
        )
    opt = KeyedOptimizerWrapper(
        {"scale": model.scale}, lambda ps: torch.optim.SGD(ps, lr=0.001)
    )
    optimizer = TZRecOptimizer(
        opt, grad_scaler=scaler, gradient_accumulation_steps=steps
    )
    pipeline = create_train_pipeline(
        dmp, optimizer, check_all_workers_data_status=check_all
    )
    assert isinstance(pipeline, PrefetchTrainPipelineSparseDist) == prefetch
    return dmp, pipeline


def _uvm_pipeline(device):
    from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
        SplitTableBatchedEmbeddingBagsCodegen,
    )

    table = EmbeddingBagConfig(
        name="t", feature_names=["feature"], num_embeddings=4096, embedding_dim=8
    )
    model = _BagModel(table, device)
    size = dist.get_world_size()
    tables = construct_module_sharding_plan(
        model.ebc,
        {"t": row_wise(compute_kernel="fused_uvm_caching")},
        world_size=size,
        local_size=size,
        device_type="cuda",
    )
    dmp, pipeline = _shard(model, tables, True, check_all=size > 1)
    (cache,) = (
        m
        for lookup in model.ebc._lookups
        for m in lookup.modules()
        if isinstance(m, SplitTableBatchedEmbeddingBagsCodegen)
    )
    return dmp, pipeline, cache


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

    def test_uvm_eval_releases_locks(self):
        dmp, pipeline, cache = _uvm_pipeline(self.device)
        batches = [_batch(range(i, i + 32)) for i in (0, 16, 64)]
        iterator = iter(batches)
        pipeline.progress(iterator)
        ckpt = os.path.join(self.root, "ckpt")
        checkpoint_util.save_model(ckpt, dmp, pipeline._optimizer)
        pins = cache.lxu_cache_locking_counter.clone()
        self.assertGreater(pins.count_nonzero().item(), 0)
        locked_keys = cache.lxu_cache_state[pins > 0].clone()
        (queued,) = cache.lxu_cache_locations_list
        with pipeline.pause_for_eval(), torch.no_grad():
            dmp.eval()
            evaluation = create_train_pipeline(dmp)
            evaluation.progress(iter([_batch(range(4096))]))
            evaluation.detach()
            torch.testing.assert_close(cache.lxu_cache_locking_counter, pins)
            torch.testing.assert_close(cache.lxu_cache_state[pins > 0], locked_keys)
            dmp.train()
        self.assertIs(cache.lxu_cache_locations_list[0], queued)
        expected = pipeline.progress(iterator)
        pipeline.finish()
        self.assertFalse(cache.timesteps_prefetched)
        self.assertFalse(cache.lxu_cache_locations_list)
        self.assertTrue(cache.lock_cache_line)
        self.assertEqual(cache.lxu_cache_locking_counter.count_nonzero(), 0)

        restored, resumed, cache = _uvm_pipeline(self.device)
        checkpoint_util.restore_model(ckpt, restored, resumed._optimizer)
        self.assertFalse(cache.lxu_cache_locations_list)
        self.assertEqual(cache.lxu_cache_locking_counter.count_nonzero(), 0)
        torch.testing.assert_close(resumed.progress(iter(batches[1:2])), expected)
        resumed.finish()

    def _dynamic_pipeline(self, prefetch, steps=1, scaler=None):
        from dynamicemb import DynamicEmbOptimType

        table = EmbeddingBagConfig(
            name="t", feature_names=["feature"], num_embeddings=4096, embedding_dim=8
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
        options.local_hbm_for_values = 128 * 8 * 3 * 4
        options.dim, options.embedding_dtype, options.index_type = (
            8,
            torch.float32,
            torch.int64,
        )
        model = _BagModel(table, self.device)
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
        dmp, pipeline = _shard(model, tables, prefetch, steps, scaler)
        (module,) = get_dynamic_emb_module(dmp)
        return model, module, dmp, pipeline

    @parameterized.expand(
        [("ordinary", 1, False), ("scaled_accumulation", 2, True)],
        name_func=parameterized_name_func,
    )
    def test_deterministic_updates(self, name, steps, amp):
        batches = [_batch([1, 2, 3])] * 6

        def run(prefetch):
            scaler = torch.amp.GradScaler("cuda", init_scale=8.0) if amp else None
            model, module, _, pipeline = self._dynamic_pipeline(prefetch, steps, scaler)
            iterator = iter(batches)
            outputs = [pipeline.progress(iterator).cpu() for _ in batches]
            self.assertTrue(pipeline.input_drained)
            self.assertFalse(module._prefetch_states)
            self.assertEqual(
                module.cache._state.key_index_map._ref_counter.count_nonzero(), 0
            )
            module.flush()
            ((keys, values, opt, _),) = module.tables.export_keys_values(
                torch.device("cpu"), 4096, 0
            )
            order = keys.argsort()
            return outputs, model.scale.detach().cpu(), values[order], opt[order]

        torch.testing.assert_close(run(True), run(False))

    def test_lookahead_lifetime_and_publication(self):
        model, module, dmp, pipeline = self._dynamic_pipeline(True)
        dumper = DeltaEmbeddingDumper(
            dmp,
            train_pb2.DeltaEmbeddingDumpConfig(paired_dump_interval_steps=1),
            self.root,
            self.device,
        )
        self.addCleanup(dumper.close)
        events = []
        original = module.prefetch

        def record(*args, **kwargs):
            self.assertNotEqual(
                torch.cuda.current_stream(), torch.cuda.default_stream()
            )
            events.append("prefetch")
            return original(*args, **kwargs)

        with (
            mock.patch.object(module, "prefetch", side_effect=record),
            model.scale.register_hook(lambda _: events.append("backward")),
        ):
            iterator = iter([_batch([0, i]) for i in range(1, 5)])
            pipeline.progress(iterator)
            self.assertEqual(events, ["prefetch", "prefetch", "backward"])
            dumper.maybe_dump(0)
            pipeline.progress(iterator)
            (pending,) = module._prefetch_states
            dumper.maybe_dump(1)
            rows = pq.read_table(
                Path(self.root)
                / "delta_embedding_dump"
                / "delta_embedding_step_1.parquet"
            )
            self.assertEqual(set(rows["key_id"].to_pylist()), {0, 1, 2})
            module.dump(os.path.join(self.root, "ckpt"), optim=True)
            with pipeline.pause_for_eval(), torch.no_grad():
                dmp.eval()
                evaluation = create_train_pipeline(dmp)
                evaluation.progress(iter([_batch([32, 33])]))
                evaluation.detach()
                dmp.train()
            self.assertIs(module._prefetch_states[0], pending)
            pipeline.progress(iterator)
            self.assertEqual(events.count("backward"), 3)
            pipeline.finish()
        self.assertFalse(module._prefetch_states)
        self.assertEqual(
            module.cache._state.key_index_map._ref_counter.count_nonzero(), 0
        )

    def test_refused_lookahead(self):
        _, _, _, pipeline = self._dynamic_pipeline(True)
        with self.assertRaisesRegex(RuntimeError, "cache could not place.*pinned"):
            pipeline.progress(iter([_batch([0]), _batch(range(8192))]))


def _batch(keys):
    return KeyedJaggedTensor.from_lengths_sync(
        keys=["feature"],
        values=torch.tensor(list(keys)),
        lengths=torch.tensor([len(keys)]),
    )


def _uneven_input(rank, world_size):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=device)
    try:
        _, pipeline, _ = _uvm_pipeline(device)
        iterator = iter([_batch([rank, i]) for i in range(3 + rank)])
        count = 0
        while True:
            try:
                pipeline.progress(iterator)
            except StopIteration:
                break
            count += 1
        assert count == 3 and pipeline.input_drained
        pipeline.finish()
    finally:
        dist.destroy_process_group()


@ci_resources(slots=2)
class DistributedPrefetchTest(MultiProcessTestBase):
    @mark_ci_scope("gpu")
    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two GPUs")
    def test_unequal_rank_lengths(self):
        self._run_multi_process_test(callable=_uneven_input, world_size=2)
