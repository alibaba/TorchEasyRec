# Copyright (c) 2025, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#    http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import glob
import os
import shutil
import tempfile
import threading
import time
import unittest
from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Dict, List
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from fbgemm_gpu.split_embedding_configs import EmbOptimType as OptimType
from parameterized import parameterized
from torch import nn
from torch.distributed._shard.metadata import ShardMetadata
from torch.distributed._shard.sharding_spec import EnumerableShardingSpec
from torch.distributed.tensor import DTensor
from torchrec import JaggedTensor, KeyedJaggedTensor
from torchrec.distributed import DistributedModelParallel, ShardingEnv
from torchrec.distributed.embedding import EmbeddingCollectionSharder
from torchrec.distributed.embedding_lookup import GroupedPooledEmbeddingsLookup
from torchrec.distributed.embedding_types import (
    EmbeddingComputeKernel,
    GroupedEmbeddingConfig,
    ShardedEmbeddingTable,
)
from torchrec.distributed.embeddingbag import (
    EmbeddingBagCollectionSharder,
    ShardedEmbeddingBagCollection,
)
from torchrec.distributed.mc_embeddingbag import (
    ManagedCollisionEmbeddingBagCollectionSharder,
)
from torchrec.distributed.planner import (
    EmbeddingShardingPlanner,
    ParameterConstraints,
    Topology,
)
from torchrec.distributed.sharding_plan import (
    construct_module_sharding_plan,
    row_wise,
)
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.distributed.types import (
    ParameterSharding,
    ShardingPlan,
    ShardingType,
)
from torchrec.modules.embedding_configs import (
    EmbeddingBagConfig,
    EmbeddingConfig,
    PoolingType,
)
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.modules.mc_embedding_modules import (
    ManagedCollisionEmbeddingBagCollection,
)
from torchrec.modules.mc_modules import (
    LFU_EvictionPolicy,
    ManagedCollisionCollection,
    MCHManagedCollisionModule,
)
from torchrec.types import DataType

from tzrec.protos import feature_pb2
from tzrec.protos.train_pb2 import (
    DeltaEmbeddingDumpConfig,
    DeltaEmbeddingQuantType,
    FeatureStoreConfig,
)
from tzrec.tests import utils as test_utils
from tzrec.utils import config_util
from tzrec.utils.dynamicemb_util import (
    _validate_eval_initializer_for_tombstones,
    build_dynamicemb_constraints,
    has_dynamicemb,
    set_auto_retain_evicted_keys,
)
from tzrec.utils.online_learning.delta_embedding_dump import (
    _CONSUMER,
    _DEFAULT_MAX_INFLIGHT_BYTES,
    DeltaEmbeddingDumper,
    DumpDecision,
    ModelDeltaTracker,
    _chunk_rows_for_dim,
    _dynamicemb_pop_evicted_keys_supported,
    _local_table_weight,
    _table_shard_info_from_config,
    _TableShardInfo,
    _TableWeight,
    _validate_table_shard_info,
    validate_delta_embedding_dump_config,
)
from tzrec.utils.online_learning.delta_embedding_sink import (
    _DELTA_DUMP_QUANT_SCHEMA,
    _DELTA_DUMP_SCHEMA,
    DeltaChunk,
    DeltaChunkSink,
    ParquetDeltaSink,
)
from tzrec.utils.online_learning.feature_store_util import (
    FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
    FEATURE_STORE_EMBEDDING_TYPE_UINT8,
    FeatureStoreUploadError,
    FeatureStoreWriter,
)
from tzrec.utils.online_learning.feature_store_util_test import (
    _FakeClientFactory,
    _FakeCredentialsClient,
    _FakeView,
    _feature_store_config,
)
from tzrec.utils.quant_util import (
    DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS,
    dequantize_quint8_rowwise_f16,
    distributed_quantize_embeddings,
)
from tzrec.utils.test_util import (
    ci_resources,
    gpu_unavailable,
    make_test_dir,
    mark_ci_scope,
    parameterized_name_func,
)
from tzrec.utils.zch_util import register_post_zch_event_tracker_fn

_SHARDED_TABLE_NAME = "table_1"
_SHARDED_FEATURE_NAME = "feature_1"
_SHARDED_NUM_EMBEDDINGS = 16
_SHARDED_EMBEDDING_DIM = 4
_SHARDED_INPUT_IDS = [0, 2, 8, 9, 15]
_SHARED_TABLE_NAME = "shared_table"
_SHARED_EBC_FEATURE_NAME = "deep_feature"
_SHARED_EC_FEATURE_NAME = "sequence_feature"
_SHARED_EBC_INPUT_IDS = [1, 2]
_SHARED_EC_INPUT_IDS = [5, 6]
_SHARED_EBC_EMBEDDING_DIM = 4
_SHARED_EC_EMBEDDING_DIM = 8


def _init_stub_dumper(
    dumper: DeltaEmbeddingDumper,
    *,
    rank: int = 0,
    world_size: int = 1,
    quant_type: int = DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_NONE,
    max_inflight_bytes: int = _DEFAULT_MAX_INFLIGHT_BYTES,
    max_pending_steps: int = 32,
    shutdown_timeout_secs: float = 600,
    sinks: List[DeltaChunkSink] | None = None,
) -> DeltaEmbeddingDumper:
    """Initialize synchronization/queue fields on a stub dumper test double."""
    dumper._rank = rank
    dumper._world_size = world_size
    dumper._quant_type = quant_type
    dumper._rocksdb = None
    dumper._feature_store_sink = None
    dumper._dump_evicted_tombstones = False
    dumper._decision_group = None
    dumper._paired_interval_steps = None
    dumper._sparse_interval_steps = None
    dumper._paired_interval_secs = None
    dumper._sparse_interval_secs = None
    dumper._next_paired_time = None
    dumper._next_sparse_time = None
    dumper._last_dump_step = None
    dumper._warned_no_retain_tables = set()
    dumper._zch_modules = {}
    dumper._condition = threading.Condition()
    dumper._cancel_event = threading.Event()
    dumper._queue = deque()
    dumper._max_inflight_bytes = max_inflight_bytes
    dumper._max_pending_steps = max_pending_steps
    dumper._shutdown_timeout_secs = shutdown_timeout_secs
    dumper._inflight_steps = 0
    dumper._inflight_bytes = 0
    dumper._active_producer_step = None
    dumper._closing = False
    dumper._closed = False
    dumper._worker = None
    dumper._error = None
    dumper._completed_step = 0
    dumper._completed_probes = []
    dumper._sinks = list(sinks) if sinks is not None else []
    return dumper


def _wait_for_idle(dumper: DeltaEmbeddingDumper, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    with dumper._condition:
        while dumper._inflight_steps > 0 and dumper._error is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError("dumper worker did not become idle")
            dumper._condition.wait(min(0.05, remaining))


class _RecordingSink(DeltaChunkSink):
    def __init__(self, dumper: DeltaEmbeddingDumper):
        self._dumper = dumper
        self.chunks: List[DeltaChunk] = []
        self.steps: List[int] = []
        self.events: List[tuple] = []
        self._current_step: int | None = None

    def begin_step(self, global_step: int) -> None:
        self._current_step = global_step
        self.events.append(("begin", global_step))

    def write_chunk(self, chunk: DeltaChunk) -> None:
        assert self._current_step is not None
        self.steps.append(self._current_step)
        self.chunks.append(chunk)
        self.events.append(("write", self._current_step, chunk.num_rows))

    def end_step(self) -> None:
        self.events.append(("end", self._current_step))
        self._current_step = None

    def abort_step(self) -> None:
        self.events.append(("abort", self._current_step))
        self._current_step = None

    def to_parquet_table(self) -> pa.Table:
        is_quantized = (
            self._dumper._quant_type
            == DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8
        )
        if not self.chunks:
            schema = _DELTA_DUMP_QUANT_SCHEMA if is_quantized else _DELTA_DUMP_SCHEMA
            return schema.empty_table()
        with tempfile.TemporaryDirectory() as tmp_dir:
            sink = ParquetDeltaSink(
                output_dir=tmp_dir,
                file_prefix="recorded",
                rank=self._dumper._rank,
                world_size=self._dumper._world_size,
                quantized=is_quantized,
            )
            step = self.steps[0]
            sink.begin_step(step)
            for chunk in self.chunks:
                sink.write_chunk(chunk)
            sink.end_step()
            return pq.read_table(sink.output_path(step))


def _drain_stub_chunks(dumper: DeltaEmbeddingDumper, step: int) -> _RecordingSink:
    """Capture chunks queued on a stub dumper through the real worker."""
    sink = _RecordingSink(dumper)
    dumper._sinks = [sink]
    dumper.start()
    dumper._begin_step(step)
    return sink


try:
    from dynamicemb.dynamicemb_config import EvictedItemMode

    _HAS_EVICTED_ITEM_MODE = True
except ImportError:
    EvictedItemMode = None
    _HAS_EVICTED_ITEM_MODE = False


class _DeltaDumpEBCModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=_SHARDED_TABLE_NAME,
                    num_embeddings=_SHARDED_NUM_EMBEDDINGS,
                    embedding_dim=_SHARDED_EMBEDDING_DIM,
                    feature_names=[_SHARDED_FEATURE_NAME],
                    pooling=PoolingType.SUM,
                )
            ],
            device=torch.device("meta"),
        )

    def forward(self, features: KeyedJaggedTensor) -> torch.Tensor:
        return self.ebc(features).values()


class _SharedTableECAndEBCModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=_SHARED_TABLE_NAME,
                    num_embeddings=_SHARDED_NUM_EMBEDDINGS,
                    embedding_dim=_SHARED_EBC_EMBEDDING_DIM,
                    feature_names=[_SHARED_EBC_FEATURE_NAME],
                    pooling=PoolingType.SUM,
                )
            ],
            device=torch.device("meta"),
        )
        self.ec = EmbeddingCollection(
            tables=[
                EmbeddingConfig(
                    name=_SHARED_TABLE_NAME,
                    num_embeddings=_SHARDED_NUM_EMBEDDINGS,
                    embedding_dim=_SHARED_EC_EMBEDDING_DIM,
                    feature_names=[_SHARED_EC_FEATURE_NAME],
                )
            ],
            device=torch.device("meta"),
        )

    def forward(self, features: KeyedJaggedTensor) -> torch.Tensor:
        pooled = self.ebc(features).values().sum()
        sequence = self.ec(features)[_SHARED_EC_FEATURE_NAME].values().sum()
        return pooled + sequence


class _FakeDynamicTables:
    def __init__(self, founds=None, values=None, rows=None) -> None:
        self.ids = None
        self.table_ids = None
        self._rows = rows
        self._founds = founds if founds is not None else [True, False, True]
        self._values = (
            values
            if values is not None
            else [[1.0, 2.0, 20.0], [3.0, 4.0, 40.0], [5.0, 6.0, 60.0]]
        )

    def find(self, ids, table_ids, copy_mode):
        ids = ids.detach().clone()
        self.ids = ids if self.ids is None else torch.cat([self.ids, ids])
        table_ids = table_ids.detach().clone()
        self.table_ids = (
            table_ids
            if self.table_ids is None
            else torch.cat([self.table_ids, table_ids])
        )
        if self._rows is not None:
            dim = len(next(iter(self._rows.values())))
            founds = torch.tensor(
                [int(key.item()) in self._rows for key in ids], device=ids.device
            )
            values = torch.tensor(
                [self._rows.get(int(key.item()), [0.0] * dim) for key in ids],
                device=ids.device,
            )
            return None, None, None, None, None, founds, None, values
        founds = torch.tensor(self._founds, device=ids.device)
        values = torch.tensor(self._values, device=ids.device)
        return None, None, None, None, None, founds, None, values


def _fake_publish_lookup(module, keys, table_id):
    result = module.tables.find(keys, torch.full_like(keys, table_id), "EMBEDDING")
    found = result[5]
    dim = module._dynamicemb_options[table_id].dim
    chunks = [(keys[found].cpu(), result[7][found, :dim].cpu())] if found.any() else []
    return chunks, keys[~found].cpu()


def _build_sharded_delta_dump_model(rank: int, world_size: int, ctx):
    torch.manual_seed(2026)
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    model = _DeltaDumpEBCModel()
    constraints = {
        _SHARDED_TABLE_NAME: ParameterConstraints(
            sharding_types=[ShardingType.ROW_WISE.value],
            compute_kernels=[EmbeddingComputeKernel.FUSED.value],
            feature_names=[_SHARDED_FEATURE_NAME],
            pooling_factors=[1.0],
        )
    }
    planner = EmbeddingShardingPlanner(
        topology=Topology(world_size, "cuda"),
        constraints=constraints,
    )
    sharders = [
        EmbeddingBagCollectionSharder(
            fused_params={"optimizer": OptimType.EXACT_ROWWISE_ADAGRAD}
        )
    ]
    plan = planner.collective_plan(model, sharders, ctx.pg)
    return DistributedModelParallel(
        module=model,
        device=device,
        env=ShardingEnv.from_process_group(ctx.pg),
        plan=plan,
        sharders=sharders,
    )


def _sharded_features(rank: int) -> KeyedJaggedTensor:
    device = torch.device(f"cuda:{rank}")
    return KeyedJaggedTensor.from_offsets_sync(
        keys=[_SHARDED_FEATURE_NAME],
        values=torch.tensor(_SHARDED_INPUT_IDS, device=device, dtype=torch.int64),
        offsets=torch.tensor([0, len(_SHARDED_INPUT_IDS)], device=device),
    )


def _shared_table_features(rank: int) -> KeyedJaggedTensor:
    device = torch.device(f"cuda:{rank}")
    values = _SHARED_EBC_INPUT_IDS + _SHARED_EC_INPUT_IDS
    return KeyedJaggedTensor.from_offsets_sync(
        keys=[_SHARED_EBC_FEATURE_NAME, _SHARED_EC_FEATURE_NAME],
        values=torch.tensor(values, device=device, dtype=torch.int64),
        offsets=torch.tensor(
            [0, len(_SHARED_EBC_INPUT_IDS), len(values)],
            device=device,
            dtype=torch.int64,
        ),
    )


def _assert_sharded_dump_file(rank: int, output_path: str, dumper) -> None:
    testcase = unittest.TestCase()
    testcase.assertTrue(os.path.exists(output_path))
    table = pq.read_table(output_path)
    testcase.assertEqual(table.schema, _DELTA_DUMP_SCHEMA)
    testcase.assertEqual(table["rank"].to_pylist(), [rank] * table.num_rows)
    testcase.assertEqual(table["world_size"].to_pylist(), [2] * table.num_rows)
    testcase.assertEqual(
        set(table["feature_name"].to_pylist()), {_SHARDED_FEATURE_NAME}
    )
    testcase.assertEqual(set(table["source"].to_pylist()), {"model_delta_tracker"})

    table_weight = dumper._collect_table_weights()[
        f"ebc.embedding_bags.{_SHARDED_TABLE_NAME}"
    ]
    expected_key_ids = [
        key_id
        for key_id in _SHARDED_INPUT_IDS
        if table_weight.shard_info.row_offset
        <= key_id
        < table_weight.shard_info.row_offset + table_weight.shard_info.local_rows
    ]
    actual_key_ids = table["key_id"].to_pylist()
    testcase.assertEqual(sorted(actual_key_ids), expected_key_ids)
    testcase.assertTrue(
        all(key_id >= table_weight.shard_info.row_offset for key_id in actual_key_ids)
    )

    actual_ids = torch.tensor(actual_key_ids, dtype=torch.int64)
    sort_order = torch.argsort(actual_ids)
    local_ids = actual_ids[sort_order] - table_weight.shard_info.row_offset
    actual_embeddings = torch.tensor(
        table["embedding"].to_pylist(), dtype=torch.float32
    )
    expected_embeddings = table_weight.tensor[local_ids.to(table_weight.tensor.device)]
    torch.testing.assert_close(
        actual_embeddings[sort_order],
        expected_embeddings.detach().cpu().to(torch.float32),
    )


def _run_sharded_delta_embedding_dump(rank: int, world_size: int, output_dir: str):
    with MultiProcessContext(rank=rank, world_size=world_size, backend="nccl") as ctx:
        model = _build_sharded_delta_dump_model(rank, world_size, ctx)
        dumper = DeltaEmbeddingDumper(
            model,
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_steps=1,
                output_dir=output_dir,
                file_prefix="delta",
            ),
            output_dir,
            torch.device(f"cuda:{rank}"),
        )
        dumper.start()
        output = model(_sharded_features(rank))
        output.sum().backward()
        dumper.dump(50)
        dumper.close()
        output_path = dumper._sinks[0].output_path(50)
        _assert_sharded_dump_file(rank, output_path, dumper)
        torch.distributed.barrier()


def _run_shared_table_fqn_delta_embedding_dump(
    rank: int, world_size: int, output_dir: str
):
    with MultiProcessContext(rank=rank, world_size=world_size, backend="nccl") as ctx:
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        model = _SharedTableECAndEBCModel()
        sharders = [
            EmbeddingBagCollectionSharder(),
            EmbeddingCollectionSharder(),
        ]
        planner = EmbeddingShardingPlanner(
            topology=Topology(world_size, "cuda"),
        )
        plan = planner.collective_plan(model, sharders, ctx.pg)
        sharded_model = DistributedModelParallel(
            module=model,
            device=device,
            env=ShardingEnv.from_process_group(ctx.pg),
            plan=plan,
            sharders=sharders,
        )
        dumper = DeltaEmbeddingDumper(
            sharded_model,
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_steps=1,
                output_dir=output_dir,
                file_prefix="delta",
            ),
            output_dir,
            device,
        )

        dumper.start()
        sharded_model(_shared_table_features(rank)).backward()
        dumper.dump(1)
        dumper.close()
        output_path = dumper._sinks[0].output_path(1)
        testcase = unittest.TestCase()
        table = pq.read_table(output_path)

        ebc_fqn = f"ebc.embedding_bags.{_SHARED_TABLE_NAME}"
        ec_fqn = f"ec.embeddings.{_SHARED_TABLE_NAME}"
        testcase.assertEqual(set(table["table_fqn"].to_pylist()), {ebc_fqn, ec_fqn})
        testcase.assertEqual(
            set(dumper._tracker.fqn_to_feature_names),
            {ebc_fqn, ec_fqn},
        )
        table_weights = dumper._collect_table_weights()
        testcase.assertEqual(set(table_weights), {ebc_fqn, ec_fqn})
        testcase.assertEqual(set(dumper._table_shard_infos), {ebc_fqn, ec_fqn})
        testcase.assertEqual(
            dumper._table_shard_infos[ebc_fqn].global_cols,
            _SHARED_EBC_EMBEDDING_DIM,
        )
        testcase.assertEqual(
            dumper._table_shard_infos[ec_fqn].global_cols,
            _SHARED_EC_EMBEDDING_DIM,
        )

        expected_ids = {
            ebc_fqn: _SHARED_EBC_INPUT_IDS,
            ec_fqn: _SHARED_EC_INPUT_IDS,
        }
        expected_features = {
            ebc_fqn: _SHARED_EBC_FEATURE_NAME,
            ec_fqn: _SHARED_EC_FEATURE_NAME,
        }
        for table_fqn in (ebc_fqn, ec_fqn):
            owner_rows = table.filter(pa.compute.equal(table["table_fqn"], table_fqn))
            key_ids = owner_rows["key_id"].to_pylist()
            testcase.assertEqual(key_ids, expected_ids[table_fqn])
            testcase.assertEqual(
                set(owner_rows["feature_name"].to_pylist()),
                {expected_features[table_fqn]},
            )
            expected_embeddings = (
                table_weights[table_fqn]
                .tensor[torch.tensor(key_ids, device=device)]
                .detach()
                .cpu()
                .to(torch.float32)
                .tolist()
            )
            testcase.assertEqual(
                owner_rows["embedding"].to_pylist(),
                expected_embeddings,
            )


_SHARED_FEATURE_NAME = "shared_feature"
_SHARED_FEATURE_BASE_TABLE_NAME = "shared_feature_base_table"
_SHARED_FEATURE_DEEP_TABLE_NAME = "shared_feature_deep_table"
_SHARED_FEATURE_NUM_EMBEDDINGS = 8
_SHARED_FEATURE_EMBEDDING_DIM = 4
_SHARED_FEATURE_IDS = [3, 1, 2, 3]


class _SharedFeatureEBCModel(nn.Module):
    """One feature feeding two tables of a single EBC.

    Mirrors a feature used by several feature groups with different
    embedding_name_suffix values: torchrec duplicates the feature once per
    table at input dist, and under table-wise sharding the two tables land
    on different ranks, so each rank's lookup belongs to its hosted table.
    """

    def __init__(self) -> None:
        super().__init__()
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=_SHARED_FEATURE_BASE_TABLE_NAME,
                    num_embeddings=_SHARED_FEATURE_NUM_EMBEDDINGS,
                    embedding_dim=_SHARED_FEATURE_EMBEDDING_DIM,
                    feature_names=[_SHARED_FEATURE_NAME],
                    pooling=PoolingType.SUM,
                ),
                EmbeddingBagConfig(
                    name=_SHARED_FEATURE_DEEP_TABLE_NAME,
                    num_embeddings=_SHARED_FEATURE_NUM_EMBEDDINGS,
                    embedding_dim=_SHARED_FEATURE_EMBEDDING_DIM,
                    feature_names=[_SHARED_FEATURE_NAME],
                    pooling=PoolingType.SUM,
                ),
            ],
            device=torch.device("meta"),
        )

    def forward(self, features: KeyedJaggedTensor) -> torch.Tensor:
        return self.ebc(features).values().sum()


def _shared_feature_kjt(rank: int) -> KeyedJaggedTensor:
    device = torch.device(f"cuda:{rank}")
    return KeyedJaggedTensor.from_offsets_sync(
        keys=[_SHARED_FEATURE_NAME],
        values=torch.tensor(_SHARED_FEATURE_IDS, device=device, dtype=torch.int64),
        offsets=torch.tensor([0, len(_SHARED_FEATURE_IDS)], device=device),
    )


def _run_shared_feature_delta_embedding_dump(
    rank: int,
    world_size: int,
    output_dir: str,
    sharding_type: str = ShardingType.TABLE_WISE.value,
):
    with MultiProcessContext(rank=rank, world_size=world_size, backend="nccl") as ctx:
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        model = _SharedFeatureEBCModel()
        constraints = {
            table_name: ParameterConstraints(
                sharding_types=[sharding_type],
                compute_kernels=[EmbeddingComputeKernel.FUSED.value],
                feature_names=[_SHARED_FEATURE_NAME],
                pooling_factors=[1.0],
            )
            for table_name in (
                _SHARED_FEATURE_BASE_TABLE_NAME,
                _SHARED_FEATURE_DEEP_TABLE_NAME,
            )
        }
        planner = EmbeddingShardingPlanner(
            topology=Topology(world_size, "cuda"),
            constraints=constraints,
        )
        sharders = [EmbeddingBagCollectionSharder()]
        plan = planner.collective_plan(model, sharders, ctx.pg)
        sharded_model = DistributedModelParallel(
            module=model,
            device=device,
            env=ShardingEnv.from_process_group(ctx.pg),
            plan=plan,
            sharders=sharders,
        )
        dumper = DeltaEmbeddingDumper(
            sharded_model,
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_steps=1,
                output_dir=output_dir,
                file_prefix="delta",
            ),
            output_dir,
            device,
        )
        testcase = unittest.TestCase()
        if world_size == 1:
            lookups = dumper._tracker.tracked_modules["ebc"]._lookups
            testcase.assertEqual(len(lookups), 1)
            testcase.assertEqual(len(lookups[0].grouped_configs), 1)
            testcase.assertEqual(
                set(lookups[0].grouped_configs[0].table_names()),
                {_SHARED_FEATURE_BASE_TABLE_NAME, _SHARED_FEATURE_DEEP_TABLE_NAME},
            )

        dumper.start()
        sharded_model(_shared_feature_kjt(rank)).backward()
        dumper.dump(1)
        dumper.close()
        output_path = dumper._sinks[0].output_path(1)
        table = pq.read_table(output_path)
        expected_fqns = {
            table_name: f"ebc.embedding_bags.{table_name}"
            for table_name in (
                _SHARED_FEATURE_BASE_TABLE_NAME,
                _SHARED_FEATURE_DEEP_TABLE_NAME,
            )
        }
        hosted_fqns = {
            table_fqn
            for table_name, table_fqn in expected_fqns.items()
            if rank in plan.plan["ebc"][table_name].ranks
        }
        testcase.assertEqual(len(hosted_fqns), 2 if world_size == 1 else 1)
        testcase.assertEqual(
            set(dumper._tracker.fqn_to_feature_names), set(expected_fqns.values())
        )
        testcase.assertEqual(set(table["table_fqn"].to_pylist()), hosted_fqns)
        table_weights = dumper._collect_table_weights()
        testcase.assertEqual(set(table_weights), hosted_fqns)
        expected_ids = sorted(set(_SHARED_FEATURE_IDS))
        for table_fqn in hosted_fqns:
            owner_rows = table.filter(pa.compute.equal(table["table_fqn"], table_fqn))
            testcase.assertEqual(owner_rows["key_id"].to_pylist(), expected_ids)
            testcase.assertEqual(
                set(owner_rows["feature_name"].to_pylist()), {_SHARED_FEATURE_NAME}
            )
            expected_embeddings = (
                table_weights[table_fqn]
                .tensor[torch.tensor(expected_ids, device=device)]
                .detach()
                .cpu()
                .to(torch.float32)
                .tolist()
            )
            testcase.assertEqual(
                owner_rows["embedding"].to_pylist(),
                expected_embeddings,
            )
        torch.distributed.barrier()


_ZCH_TABLE_NAME = "zch_table"
_ZCH_FEATURE_NAME = "zch_feat"
_ZCH_SIZE = 8
_ZCH_EMBEDDING_DIM = 4
_ZCH_INPUT_IDS = [123456, 789012, 555555]


class _DeltaDumpZchEBCModel(nn.Module):
    def __init__(self, eviction_policy=None, eviction_interval: int = 2) -> None:
        super().__init__()
        tables = [
            EmbeddingBagConfig(
                name=_ZCH_TABLE_NAME,
                num_embeddings=_ZCH_SIZE,
                embedding_dim=_ZCH_EMBEDDING_DIM,
                feature_names=[_ZCH_FEATURE_NAME],
                pooling=PoolingType.SUM,
            )
        ]
        self._mc_ebc = ManagedCollisionEmbeddingBagCollection(
            EmbeddingBagCollection(tables=tables, device=torch.device("meta")),
            ManagedCollisionCollection(
                {
                    _ZCH_TABLE_NAME: MCHManagedCollisionModule(
                        zch_size=_ZCH_SIZE,
                        device=torch.device("meta"),
                        eviction_policy=eviction_policy or LFU_EvictionPolicy(),
                        eviction_interval=eviction_interval,
                    )
                },
                tables,
            ),
        )

    def forward(self, features: KeyedJaggedTensor) -> torch.Tensor:
        # The sharded MC-EBC returns (embeddings, remapped_features_or_None).
        return self._mc_ebc(features)[0].values()


def _build_sharded_zch_delta_dump_model(
    rank: int,
    world_size: int,
    ctx,
    eviction_policy=None,
    eviction_interval: int = 2,
):
    torch.manual_seed(2026)
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    model = _DeltaDumpZchEBCModel(
        eviction_policy=eviction_policy, eviction_interval=eviction_interval
    )
    sharder = ManagedCollisionEmbeddingBagCollectionSharder(
        ebc_sharder=EmbeddingBagCollectionSharder(
            fused_params={"optimizer": OptimType.EXACT_ROWWISE_ADAGRAD}
        )
    )
    module_sharding_plan = construct_module_sharding_plan(
        model._mc_ebc,
        per_param_sharding={
            _ZCH_TABLE_NAME: row_wise(compute_kernel=EmbeddingComputeKernel.FUSED.value)
        },
        world_size=world_size,
        device_type="cuda",
        sharder=sharder,
    )
    return DistributedModelParallel(
        module=model,
        device=device,
        env=ShardingEnv.from_process_group(ctx.pg),
        plan=ShardingPlan({"_mc_ebc": module_sharding_plan}),
        sharders=[sharder],
    )


def _run_zch_delta_embedding_dump(rank: int, world_size: int, output_dir: str):
    testcase = unittest.TestCase()
    with MultiProcessContext(rank=rank, world_size=world_size, backend="nccl") as ctx:
        device = torch.device(f"cuda:{rank}")
        model = _build_sharded_zch_delta_dump_model(rank, world_size, ctx)
        # tzrec's patched mc-ebc input_dist lazy-initializes on the first
        # forward gated on this flag; tzrec's train wrapper sets it, but this
        # test builds the DMP module directly.
        model.module._mc_ebc._embedding_module._has_uninitialized_input_dist = True
        dumper = DeltaEmbeddingDumper(
            model,
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_steps=10,
                output_dir=output_dir,
                file_prefix="delta",
            ),
            output_dir,
            device,
        )
        testcase.assertEqual(
            set(dumper._zch_modules),
            {f"_mc_ebc._embedding_module.embedding_bags.{_ZCH_TABLE_NAME}"},
        )
        features = KeyedJaggedTensor.from_offsets_sync(
            keys=[_ZCH_FEATURE_NAME],
            values=torch.tensor(_ZCH_INPUT_IDS, device=device, dtype=torch.int64),
            offsets=torch.tensor([0, len(_ZCH_INPUT_IDS)], device=device),
        )
        # The tracker records the wrapper-input raw ids on every forward; the
        # second forward's coalesce admits them and the admission hook records
        # them again. maybe_dump advances the tracker step without dumping
        # (interval 10 > 3 steps), mirroring the training loop's forward/dump
        # cadence.
        dumper.start()
        for step in range(1, 4):
            model(features).sum().backward()
            dumper.maybe_dump(step)
        # The per-forward post-odist callback keeps every completed batch
        # compacted; the trailing batch is compacted only by the next forward
        # or the dump's get_unique.
        testcase.assertEqual(
            dumper._tracker.curr_compact_index,
            dumper._tracker.curr_batch_idx - 1,
        )
        dumper.dump(50)
        dumper.close()
        output_path = dumper._sinks[0].output_path(50)

        table = pq.read_table(output_path)
        testcase.assertEqual(table.schema, _DELTA_DUMP_SCHEMA)
        key_ids = sorted(table["key_id"].to_pylist())
        testcase.assertTrue(set(key_ids).issubset(set(_ZCH_INPUT_IDS)))
        # Recompute the expected rows straight from the ZCH buffers with the
        # same forward searchsorted mapping the dump uses.
        table_fqn = f"_mc_ebc._embedding_module.embedding_bags.{_ZCH_TABLE_NAME}"
        mch = dumper._zch_modules[table_fqn]
        weight = dumper._collect_table_weights()[table_fqn].tensor.to(device)
        raw_ids = torch.tensor(key_ids, device=device, dtype=torch.int64)
        slots = torch.searchsorted(mch._mch_sorted_raw_ids, raw_ids)
        rows = mch._mch_remapped_ids_mapping[slots] - mch._output_global_offset
        expected = weight[rows.long()].detach().cpu().to(torch.float32)
        order = torch.argsort(raw_ids).cpu()
        actual = torch.tensor(
            table["embedding"].to_pylist(), dtype=torch.float32
        ).reshape(-1, _ZCH_EMBEDDING_DIM)
        torch.testing.assert_close(actual[order], expected)

        # Row-wise sharding splits the ZCH slots across ranks, so every input
        # id is dumped by exactly one rank; the union of shards covers all.
        torch.distributed.barrier()
        dumped_ids: set = set()
        for shard in glob.glob(os.path.join(output_dir, "step_50", "*.parquet")):
            dumped_ids.update(pq.read_table(shard)["key_id"].to_pylist())
        testcase.assertEqual(dumped_ids, set(_ZCH_INPUT_IDS))
        torch.distributed.barrier()


# ZCH_SIZE=8 leaves 7 usable rows (the last row is the fallback row), so
# exactly one batch of 7 ids fills the table. LFU admission breaks count
# ties by ascending raw id, so the low X ids win slots over the Y ids and
# the B ids (count 2) evict the X ids (count 1) deterministically.
_ZCH_LIFECYCLE_IDS_X = [11, 12, 13, 14, 15, 16, 17]
_ZCH_LIFECYCLE_IDS_Y = [21, 22, 23, 24, 25, 26, 27]
_ZCH_LIFECYCLE_IDS_B = [31, 32, 33, 34, 35, 36, 37]


def _zch_kjt(rank: int, ids: List[int]) -> KeyedJaggedTensor:
    device = torch.device(f"cuda:{rank}")
    return KeyedJaggedTensor.from_offsets_sync(
        keys=[_ZCH_FEATURE_NAME],
        values=torch.tensor(ids, device=device, dtype=torch.int64),
        offsets=torch.tensor([0, len(ids)], device=device),
    )


def _read_dump_keys(output_dir: str, step: int) -> Dict[int, torch.Tensor]:
    # Single-rank dumps use the flat <prefix>_step_<N>.parquet layout.
    table = pq.read_table(os.path.join(output_dir, f"delta_step_{step}.parquet"))
    return {
        int(key_id): torch.tensor(embedding, dtype=torch.float32)
        for key_id, embedding in zip(
            table["key_id"].to_pylist(), table["embedding"].to_pylist()
        )
    }


def _run_zch_lifecycle_delta_embedding_dump(
    rank: int, world_size: int, output_dir: str
):
    """Drive one admission cycle and one eviction cycle through the dump.

    With eviction_interval=2 the coalesce runs on even forwards. Step 1 looks
    up X (hits the fallback row, only profiled); step 2 looks up Y, whose
    coalesce admits X (same count, lower ids win) but not Y, so dump 1 must
    publish X with its trained rows although it was never looked up after
    admission, and Y with the fallback row the model serves it.
    Steps 3-4 look up B twice; the step-4 coalesce evicts X (count 1 < B's
    count 2) and admits B, so dump 2 must publish B's trained rows and X's
    fallback row.
    """
    testcase = unittest.TestCase()
    testcase.assertEqual(world_size, 1)
    with MultiProcessContext(rank=rank, world_size=world_size, backend="nccl") as ctx:
        device = torch.device(f"cuda:{rank}")
        model = _build_sharded_zch_delta_dump_model(rank, world_size, ctx)
        model.module._mc_ebc._embedding_module._has_uninitialized_input_dist = True
        dumper = DeltaEmbeddingDumper(
            model,
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_steps=10,
                output_dir=output_dir,
                file_prefix="delta",
            ),
            output_dir,
            device,
        )
        table_fqn = f"_mc_ebc._embedding_module.embedding_bags.{_ZCH_TABLE_NAME}"
        mch = dumper._zch_modules[table_fqn]

        def held_rows(ids: List[int]) -> torch.Tensor:
            weight = dumper._collect_table_weights()[table_fqn].tensor.to(device)
            raw_ids = torch.tensor(ids, device=device, dtype=torch.int64)
            slots = torch.searchsorted(mch._mch_sorted_raw_ids, raw_ids)
            rows = mch._mch_remapped_ids_mapping[slots] - mch._output_global_offset
            return weight[rows.long()].detach().cpu().to(torch.float32)

        def fallback_rows(count: int) -> torch.Tensor:
            weight = dumper._collect_table_weights()[table_fqn].tensor.to(device)
            row = weight[mch._zch_size - 1].detach().cpu().to(torch.float32)
            return row.expand(count, -1)

        dumper.start()
        for step, ids in ((1, _ZCH_LIFECYCLE_IDS_X), (2, _ZCH_LIFECYCLE_IDS_Y)):
            model(_zch_kjt(rank, ids)).sum().backward()
            dumper.maybe_dump(step)
        dumper.dump(10)
        _wait_for_idle(dumper)
        keys_dump1 = _read_dump_keys(output_dir, 10)
        testcase.assertEqual(
            set(keys_dump1), set(_ZCH_LIFECYCLE_IDS_X + _ZCH_LIFECYCLE_IDS_Y)
        )
        torch.testing.assert_close(
            torch.stack([keys_dump1[key_id] for key_id in _ZCH_LIFECYCLE_IDS_X]),
            held_rows(_ZCH_LIFECYCLE_IDS_X),
        )
        torch.testing.assert_close(
            torch.stack([keys_dump1[key_id] for key_id in _ZCH_LIFECYCLE_IDS_Y]),
            fallback_rows(len(_ZCH_LIFECYCLE_IDS_Y)),
        )

        for step, ids in ((3, _ZCH_LIFECYCLE_IDS_B), (4, _ZCH_LIFECYCLE_IDS_B)):
            model(_zch_kjt(rank, ids)).sum().backward()
            dumper.maybe_dump(step)
        dumper.dump(20)
        dumper.close()
        keys_dump2 = _read_dump_keys(output_dir, 20)
        testcase.assertEqual(
            set(keys_dump2), set(_ZCH_LIFECYCLE_IDS_X + _ZCH_LIFECYCLE_IDS_B)
        )
        torch.testing.assert_close(
            torch.stack([keys_dump2[key_id] for key_id in _ZCH_LIFECYCLE_IDS_X]),
            fallback_rows(len(_ZCH_LIFECYCLE_IDS_X)),
        )
        torch.testing.assert_close(
            torch.stack([keys_dump2[key_id] for key_id in _ZCH_LIFECYCLE_IDS_B]),
            held_rows(_ZCH_LIFECYCLE_IDS_B),
        )
        torch.distributed.barrier()


class ModelDeltaTrackerPlainLookupTest(unittest.TestCase):
    def setUp(self):
        self.emb_module = nn.Module()
        self.config = GroupedEmbeddingConfig(
            data_type=DataType.FP32,
            pooling=PoolingType.SUM,
            is_weighted=False,
            has_feature_processor=False,
            compute_kernel=EmbeddingComputeKernel.FUSED,
            embedding_tables=[
                ShardedEmbeddingTable(
                    name=table_name,
                    num_embeddings=16,
                    embedding_dim=4,
                    local_rows=16,
                    local_cols=4,
                    feature_names=feature_names,
                )
                for table_name, feature_names in (
                    ("first", ["shared", "extra"]),
                    ("second", ["shared"]),
                )
            ],
        )
        self.lookup = mock.Mock(spec=GroupedPooledEmbeddingsLookup)
        self.lookup.grouped_configs = [self.config]
        self.lookup._emb_modules = [self.emb_module]
        self.lookup.optim_state_tracker_fn = None
        self.module = mock.Mock(spec=ShardedEmbeddingBagCollection)
        self.module._module_fqn = "ebc"
        self.module._table_name_to_config = {
            table.name: table for table in self.config.embedding_tables
        }
        self.module._lookups = [self.lookup]
        self.model = mock.Mock(spec=nn.Module)
        self.model.named_modules.return_value = [("ebc", self.module)]
        self.features = KeyedJaggedTensor.from_lengths_sync(
            keys=["shared", "extra", "shared"],
            values=torch.tensor([1, 2, 7, 3, 4]),
            lengths=torch.tensor([2, 1, 2]),
        )

    def test_plain_lookup_groups_ids_by_table(self):
        tracker = ModelDeltaTracker(self.model)
        tracker.curr_batch_idx = 3
        tracker.store = mock.Mock()

        tracker.record_plain_lookup(self.features, torch.empty(0), self.emb_module)

        self.lookup.register_optim_state_tracker_fn.assert_called_once_with(
            tracker.record_plain_lookup
        )
        self.assertEqual(tracker.store.append.call_count, 2)
        first, second = tracker.store.append.call_args_list
        self.assertEqual(first.kwargs["fqn"], "ebc.embedding_bags.first")
        self.assertEqual(second.kwargs["fqn"], "ebc.embedding_bags.second")
        torch.testing.assert_close(first.kwargs["ids"], torch.tensor([1, 2, 7]))
        torch.testing.assert_close(second.kwargs["ids"], torch.tensor([3, 4]))
        for call in (first, second):
            self.assertEqual(call.kwargs["batch_idx"], 3)
            self.assertIsNone(call.kwargs["states"])

    @parameterized.expand(
        [
            ("reordered", ["extra", "shared", "shared"]),
            ("renamed", ["shared", "other", "shared"]),
            ("missing", ["shared", "extra"]),
        ],
        name_func=parameterized_name_func,
    )
    def test_plain_lookup_rejects_mismatched_keys(self, _, keys):
        tracker = ModelDeltaTracker(self.model)
        tracker.store = mock.Mock()
        features = KeyedJaggedTensor.from_lengths_sync(
            keys=keys,
            values=torch.arange(len(keys)),
            lengths=torch.ones(len(keys), dtype=torch.int64),
        )

        with self.assertRaisesRegex(ValueError, "feature keys .*expected"):
            tracker.record_plain_lookup(features, torch.empty(0), self.emb_module)

        tracker.store.append.assert_not_called()

    def test_plain_lookup_rejects_unbound_module(self):
        tracker = ModelDeltaTracker(self.model)
        tracker.store = mock.Mock()

        with self.assertRaisesRegex(ValueError, "Unrecognized embedding lookup module"):
            tracker.record_plain_lookup(self.features, torch.empty(0), nn.Module())

        tracker.store.append.assert_not_called()

    @parameterized.expand([(0, 1), (1, 0)], name_func=parameterized_name_func)
    def test_init_rejects_config_lookup_module_count_mismatch(
        self, configs, lookup_modules
    ):
        self.lookup.grouped_configs = [self.config] * configs
        self.lookup._emb_modules = [self.emb_module] * lookup_modules

        with self.assertRaisesRegex(
            ValueError, "ebc has .*embedding lookup modules but .*configs"
        ):
            ModelDeltaTracker(self.model)

        self.lookup.register_optim_state_tracker_fn.assert_not_called()

    def test_init_warns_when_replacing_plain_lookup_tracker(self):
        first_tracker = ModelDeltaTracker(self.model)
        self.lookup.optim_state_tracker_fn = first_tracker.record_plain_lookup

        with self.assertLogs(level="WARNING") as logs:
            second_tracker = ModelDeltaTracker(self.model)

        self.assertIn(
            "Replacing an existing plain lookup tracker under ebc", logs.output[0]
        )
        self.lookup.register_optim_state_tracker_fn.assert_called_with(
            second_tracker.record_plain_lookup
        )

    @parameterized.expand([(2,), (3,)], name_func=parameterized_name_func)
    def test_init_rejects_shared_managed_collision_feature(self, table_count):
        self.module._table_name_to_config = {
            f"table_{i}": EmbeddingBagConfig(
                name=f"table_{i}",
                num_embeddings=16,
                embedding_dim=4,
                feature_names=["shared"],
            )
            for i in range(table_count)
        }
        wrapper = mock.Mock(spec=nn.Module)
        wrapper.register_post_lookup_tracker_fn = mock.Mock()
        zch_tables = [
            SimpleNamespace(
                inner=self.module,
                wrapper=wrapper,
                table_name=table_name,
                mc_module=mock.Mock(spec=MCHManagedCollisionModule),
            )
            for table_name in self.module._table_name_to_config
        ]

        with (
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.iter_zch_tables",
                return_value=zch_tables,
            ),
            self.assertRaisesRegex(
                ValueError,
                "feature 'shared' shared by managed collision tables "
                "ebc.embedding_bags.table_0 and ebc.embedding_bags.table_1",
            ),
        ):
            ModelDeltaTracker(self.model)

        wrapper.register_post_lookup_tracker_fn.assert_not_called()
        self.lookup.register_optim_state_tracker_fn.assert_not_called()

    def test_pause_tracking_suppresses_plain_lookups_and_resumes_after_error(self):
        tracker = ModelDeltaTracker(self.model)
        tracker.store = mock.Mock()
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._tracker = tracker

        with self.assertRaisesRegex(RuntimeError, "paused forward failed"):
            with dumper.pause_tracking():
                with dumper.pause_tracking():
                    tracker.record_plain_lookup(
                        self.features, torch.empty(0), self.emb_module
                    )
                tracker.record_plain_lookup(
                    self.features, torch.empty(0), self.emb_module
                )
                raise RuntimeError("paused forward failed")

        tracker.store.append.assert_not_called()
        self.assertEqual(tracker.pause_depth, 0)
        tracker.record_plain_lookup(self.features, torch.empty(0), self.emb_module)
        self.assertEqual(tracker.store.append.call_count, 2)


class DeltaEmbeddingDumpValidationTest(unittest.TestCase):
    def test_missing_config_skips_runtime_validation(self):
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "2"}):
            validate_delta_embedding_dump_config(None, torch.device("cpu"))

    def test_present_config_allows_multi_gpu_cuda_device(self):
        config = DeltaEmbeddingDumpConfig(paired_dump_interval_steps=10)
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "2"}):
            validate_delta_embedding_dump_config(config, torch.device("cuda:0"))

    def test_present_config_requires_cuda_device(self):
        config = DeltaEmbeddingDumpConfig(paired_dump_interval_steps=10)
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "1"}):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                validate_delta_embedding_dump_config(config, torch.device("cpu"))

    def test_present_config_requires_positive_interval(self):
        config = DeltaEmbeddingDumpConfig(paired_dump_interval_steps=0)
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "1"}):
            with self.assertRaisesRegex(ValueError, "paired_dump_interval_steps"):
                validate_delta_embedding_dump_config(config, torch.device("cuda:0"))

    def test_present_config_accepts_minutes_interval(self):
        config = DeltaEmbeddingDumpConfig(paired_dump_interval_minutes=5)
        validate_delta_embedding_dump_config(config, torch.device("cuda:0"))

    def test_present_config_requires_positive_minutes_interval(self):
        config = DeltaEmbeddingDumpConfig(paired_dump_interval_minutes=0)
        with self.assertRaisesRegex(ValueError, "paired_dump_interval_minutes"):
            validate_delta_embedding_dump_config(config, torch.device("cuda:0"))

    def test_present_config_requires_explicit_paired_interval(self):
        config = DeltaEmbeddingDumpConfig()
        with self.assertRaisesRegex(ValueError, "exactly one of"):
            validate_delta_embedding_dump_config(config, torch.device("cuda:0"))

    def test_sparse_interval_requires_same_dimension_paired_interval(self):
        for config in (
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_minutes=5, sparse_dump_interval_steps=10
            ),
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_steps=100, sparse_dump_interval_minutes=5
            ),
        ):
            with self.assertRaisesRegex(ValueError, "do not mix"):
                validate_delta_embedding_dump_config(config, torch.device("cuda:0"))

    def test_sparse_interval_must_be_strictly_smaller_than_paired(self):
        for config in (
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_steps=10, sparse_dump_interval_steps=10
            ),
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_steps=10, sparse_dump_interval_steps=20
            ),
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_minutes=5, sparse_dump_interval_minutes=5
            ),
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_minutes=5, sparse_dump_interval_minutes=0
            ),
        ):
            with self.assertRaisesRegex(ValueError, "sparse_dump_interval"):
                validate_delta_embedding_dump_config(config, torch.device("cuda:0"))

    def test_sparse_interval_smaller_than_paired_is_accepted(self):
        for config in (
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_steps=10, sparse_dump_interval_steps=4
            ),
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_minutes=5, sparse_dump_interval_minutes=1
            ),
        ):
            validate_delta_embedding_dump_config(config, torch.device("cuda:0"))

    def test_init_validates_cuda_device(self):
        config = DeltaEmbeddingDumpConfig(paired_dump_interval_steps=10)
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaisesRegex(ValueError, "CUDA"):
                DeltaEmbeddingDumper(
                    torch.nn.Module(),
                    config,
                    tmp_dir,
                    torch.device("cpu"),
                )

    _USER_EMB_TABLE_FQN = "model.ebc.embedding_bags.user_emb"

    @staticmethod
    def _fake_sharded_ebc(emb_dim):
        module = torch.nn.Module()
        module._table_name_to_config = {
            "user_emb": EmbeddingBagConfig(
                name="user_emb",
                num_embeddings=64,
                embedding_dim=emb_dim,
                feature_names=["user_id"],
            )
        }
        module._lookups = []
        module.module_sharding_plan = {}
        return module

    @contextmanager
    def _patched_init_dependencies(self, tracked_module):
        tracker = mock.MagicMock()
        tracker.tracked_modules = {"model.ebc": tracked_module}
        tracker.zch_modules = {}
        tracker.fqn_to_feature_names = {self._USER_EMB_TABLE_FQN: ["user_id"]}
        with (
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.ModelDeltaTracker",
                return_value=tracker,
            ),
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump._embedding_table_fqn",
                side_effect=lambda module_fqn, _module, table_name: (
                    f"{module_fqn}.embedding_bags.{table_name}"
                ),
            ),
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.FeatureStoreDeltaSink"
            ) as sink_cls,
        ):
            yield sink_cls

    @staticmethod
    def _feature_store_delta_config(quant_type):
        return DeltaEmbeddingDumpConfig(
            paired_dump_interval_steps=10,
            quant_type=quant_type,
            feature_store_config=FeatureStoreConfig(
                region="cn-test",
                project_name="project_a",
                feature_view_name="shared_embeddings",
                version="model_a@export_1",
            ),
        )

    def test_init_int8_selects_quant_schema_and_wires_uint8_uploader(self):
        config = self._feature_store_delta_config(
            DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8
        )
        with self._patched_init_dependencies(
            self._fake_sharded_ebc(emb_dim=8)
        ) as uploader_cls:
            with tempfile.TemporaryDirectory() as tmp_dir:
                dumper = DeltaEmbeddingDumper(
                    torch.nn.Module(),
                    config,
                    tmp_dir,
                    torch.device("cuda"),
                )
                # FeatureStore-only mode does not pre-create a local dump dir.
                self.assertFalse(
                    os.path.exists(os.path.join(tmp_dir, "delta_embedding_dump"))
                )
        self.assertFalse(hasattr(dumper, "_schema"))
        self.assertFalse(hasattr(dumper, "_config"))
        self.assertFalse(hasattr(dumper, "_aborting"))
        self.assertFalse(hasattr(dumper, "_started"))
        self.assertIs(dumper._feature_store_sink, uploader_cls.return_value)
        self.assertEqual(dumper._sinks, [uploader_cls.return_value])
        uploader_cls.assert_called_once()
        kwargs = uploader_cls.call_args.kwargs
        # QUint8RowwiseF16 appends a 4-byte fp16 scale/offset trailer per row.
        self.assertEqual(kwargs["embedding_dimensions"], {self._USER_EMB_TABLE_FQN: 12})
        self.assertEqual(
            kwargs["embedding_field_type"], FEATURE_STORE_EMBEDDING_TYPE_UINT8
        )

        # Dual-write mode creates a quantized ParquetDeltaSink alongside FS.
        config.retain_local_dump = True
        with self._patched_init_dependencies(self._fake_sharded_ebc(emb_dim=8)):
            with tempfile.TemporaryDirectory() as tmp_dir:
                dual_dumper = DeltaEmbeddingDumper(
                    torch.nn.Module(),
                    config,
                    tmp_dir,
                    torch.device("cuda"),
                )
        self.assertIsInstance(dual_dumper._sinks[0], ParquetDeltaSink)
        self.assertIs(dual_dumper._sinks[0]._schema, _DELTA_DUMP_QUANT_SCHEMA)

    def test_init_int8_rejects_odd_embedding_dim(self):
        config = self._feature_store_delta_config(
            DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8
        )
        with self._patched_init_dependencies(
            self._fake_sharded_ebc(emb_dim=3)
        ) as uploader_cls:
            with self.assertRaisesRegex(ValueError, "requires even embedding_dim"):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    DeltaEmbeddingDumper(
                        torch.nn.Module(),
                        config,
                        tmp_dir,
                        torch.device("cuda"),
                    )
        uploader_cls.assert_not_called()

    def test_init_default_quant_wires_float_uploader_without_overhead(self):
        config = self._feature_store_delta_config(
            DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_NONE
        )
        with self._patched_init_dependencies(
            self._fake_sharded_ebc(emb_dim=8)
        ) as uploader_cls:
            with tempfile.TemporaryDirectory() as tmp_dir:
                DeltaEmbeddingDumper(
                    torch.nn.Module(),
                    config,
                    tmp_dir,
                    torch.device("cuda"),
                )
        uploader_cls.assert_called_once()
        kwargs = uploader_cls.call_args.kwargs
        self.assertEqual(kwargs["embedding_dimensions"], {self._USER_EMB_TABLE_FQN: 8})
        self.assertEqual(
            kwargs["embedding_field_type"], FEATURE_STORE_EMBEDDING_TYPE_FLOAT
        )

    def test_init_int8_rejects_unresolved_shard_info(self):
        # A table present only in module_sharding_plan with no usable
        # sharding_spec resolves to global_cols=0; zero is even, so without
        # the guard the uploader would register dimension 4 and fail only in
        # its background thread.
        module = torch.nn.Module()
        module._table_name_to_config = {}
        module._lookups = []
        module.module_sharding_plan = {
            "user_emb": ParameterSharding(
                sharding_type=ShardingType.ROW_WISE.value,
                compute_kernel=EmbeddingComputeKernel.FUSED.value,
                ranks=None,
                sharding_spec=None,
            )
        }
        config = self._feature_store_delta_config(
            DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8
        )
        with self._patched_init_dependencies(module) as uploader_cls:
            with self.assertRaisesRegex(ValueError, "cannot resolve embedding_dim"):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    DeltaEmbeddingDumper(
                        torch.nn.Module(),
                        config,
                        tmp_dir,
                        torch.device("cuda"),
                    )
        uploader_cls.assert_not_called()

    @staticmethod
    def _make_mch(zch_size=4, eviction_interval=2):
        return MCHManagedCollisionModule(
            zch_size=zch_size,
            device=torch.device("cpu"),
            eviction_policy=LFU_EvictionPolicy(),
            eviction_interval=eviction_interval,
        )

    def _make_zch_tracker(self):
        tracker = object.__new__(ModelDeltaTracker)
        tracker.zch_modules = {}
        tracker._zch_fqn_by_mc_module = {}
        return tracker

    def test_tracker_binds_zch_table_to_mch_module(self):
        tracker = self._make_zch_tracker()
        mch = self._make_mch()
        table_fqn = "mc_ebc._embedding_module.embedding_bags.user_emb"
        tracker._track_zch_table(table_fqn, "user_emb", {"user_emb": mch})
        self.assertEqual(tracker.zch_modules, {table_fqn: mch})
        self.assertEqual(tracker._zch_fqn_by_mc_module, {id(mch): table_fqn})

    def test_tracker_fails_on_table_without_managed_collision_module(self):
        # The lookups of a managed collision wrapper are recorded as raw ids
        # for every one of its tables, so a table the collection does not cover
        # would be dumped plain and emit remapped rows as serving keys.
        tracker = self._make_zch_tracker()
        with self.assertRaisesRegex(ValueError, "stray_emb"):
            tracker._track_zch_table(
                "mc_ebc._embedding_module.embedding_bags.stray_emb",
                "stray_emb",
                {"user_emb": self._make_mch()},
            )

    def test_tracker_fails_on_non_mch_managed_collision_module(self):
        tracker = self._make_zch_tracker()
        with self.assertRaisesRegex(ValueError, "user_emb"):
            tracker._track_zch_table(
                "mc_ebc._embedding_module.embedding_bags.user_emb",
                "user_emb",
                {"user_emb": torch.nn.Module()},
            )

    def test_row_wise_shard_info_uses_row_offset(self):
        table_config = ShardedEmbeddingTable(
            local_rows=16,
            local_cols=8,
            num_embeddings=64,
            embedding_dim=8,
            name="user_emb",
            local_metadata=ShardMetadata(
                shard_offsets=[32, 0],
                shard_sizes=[16, 8],
                placement="rank:1/cuda:1",
            ),
        )
        shard_info = _table_shard_info_from_config(table_config)
        _validate_table_shard_info("user_emb", shard_info)
        self.assertEqual(shard_info.row_offset, 32)
        self.assertEqual(shard_info.global_cols, 8)

    def test_column_wise_shard_info_fails_fast(self):
        table_config = ShardedEmbeddingTable(
            local_rows=64,
            local_cols=4,
            num_embeddings=64,
            embedding_dim=8,
            name="user_emb",
            local_metadata=ShardMetadata(
                shard_offsets=[0, 4],
                shard_sizes=[64, 4],
                placement="rank:0/cuda:0",
            ),
        )
        shard_info = _table_shard_info_from_config(table_config)
        with self.assertRaisesRegex(ValueError, "column-wise"):
            _validate_table_shard_info("user_emb", shard_info)

    def test_dump_rows_include_rank_metadata(self):
        dumper = _init_stub_dumper(
            object.__new__(DeltaEmbeddingDumper),
            rank=1,
            world_size=4,
            quant_type=DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_NONE,
        )
        sink = _drain_stub_chunks(dumper, step=10)
        num_rows = dumper._enqueue_table_chunk(
            global_step=10,
            feature_name="user_id",
            table_fqn="model.ebc.user_emb",
            key_ids=torch.tensor([42]),
            embeddings=torch.tensor([[1.0, 2.0]]),
            source="model_delta_tracker",
        )
        dumper._end_step(10)
        dumper.close()
        self.assertEqual(num_rows, 1)
        self.assertEqual(len(sink.chunks), 1)
        table = sink.to_parquet_table()
        self.assertEqual(table.schema, _DELTA_DUMP_SCHEMA)
        self.assertEqual(table["rank"].to_pylist(), [1])
        self.assertEqual(table["world_size"].to_pylist(), [4])
        self.assertEqual(table["key_id"].to_pylist(), [42])
        self.assertEqual(table["embedding"].to_pylist(), [[1.0, 2.0]])

    def test_quant_dump_produces_uint8_schema_and_content(self):
        dumper = _init_stub_dumper(
            object.__new__(DeltaEmbeddingDumper),
            quant_type=DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8,
        )
        embeddings = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        sink = _drain_stub_chunks(dumper, step=5)
        num_rows = dumper._enqueue_table_chunk(
            global_step=5,
            feature_name="user_id",
            table_fqn="model.ebc.user_emb",
            key_ids=torch.tensor([7, 8]),
            embeddings=embeddings,
            source="model_delta_tracker",
        )
        dumper._end_step(5)
        dumper.close()
        self.assertEqual(num_rows, 2)
        # Worker quantizes once before forwarding to sinks.
        self.assertEqual(sink.chunks[0].embeddings.dtype, np.uint8)
        table = sink.to_parquet_table()
        self.assertEqual(table.schema, _DELTA_DUMP_QUANT_SCHEMA)
        self.assertEqual(table["embedding"].type, pa.list_(pa.uint8()))
        emb_lists = table["embedding"].to_pylist()
        self.assertEqual(len(emb_lists), 2)
        for row in emb_lists:
            self.assertEqual(len(row), 6)
            self.assertTrue(all(isinstance(v, int) and 0 <= v <= 255 for v in row))

        expected = distributed_quantize_embeddings(
            embeddings,
            2,
            "user_id",
            DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS[0],
        )
        actual = np.array(emb_lists, dtype=np.uint8)
        np.testing.assert_array_equal(actual, expected)

    def test_static_table_lookup_chunks_large_tables_by_batch_limit(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        dumper._tracker = SimpleNamespace(
            fqn_to_feature_names={"model.ebc.user_emb": ["user_id"]},
            get_unique=lambda _c: {
                "model.ebc.user_emb": SimpleNamespace(
                    ids=torch.tensor([4, 2, 0, 3, 1, 2], dtype=torch.int64)
                )
            },
        )
        weight = torch.arange(10, dtype=torch.float32).reshape(5, 2)
        table_weights = {
            "model.ebc.user_emb": _TableWeight(
                tensor=weight,
                shard_info=_TableShardInfo(
                    row_offset=0,
                    local_rows=5,
                    global_rows=5,
                    local_cols=2,
                    global_cols=2,
                ),
            )
        }
        sink = _drain_stub_chunks(dumper, step=7)
        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump._FIND_BATCH_ROWS", 2
        ):
            num_rows = dumper._append_model_delta_rows(
                global_step=7,
                table_weights=table_weights,
                dynamic_modules={},
                dump_evicted_tombstones=False,
            )
        dumper._end_step(7)
        dumper.close()
        self.assertEqual(num_rows, 5)
        self.assertEqual([c.num_rows for c in sink.chunks], [2, 2, 1])
        table = sink.to_parquet_table()
        self.assertEqual(table["key_id"].to_pylist(), [0, 1, 2, 3, 4])
        # Byte cap shrinks chunk size on wide embeddings.
        self.assertEqual(_chunk_rows_for_dim(16, 262144), 262144)
        self.assertEqual(_chunk_rows_for_dim(512, 262144), 32768)

    def test_default_quant_type_is_none(self):
        cfg = DeltaEmbeddingDumpConfig()
        self.assertEqual(
            cfg.quant_type, DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_NONE
        )

    def test_final_dump_writes_deferred_boundary_only_once(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        dumper._paired_interval_steps = 50
        dumper._tracker = mock.Mock()
        with mock.patch.object(dumper, "dump") as dump_mock:
            self.assertIsNone(dumper.final_dump(0))
            self.assertEqual(dumper.maybe_dump(50, allow_dump=False), DumpDecision.NONE)
            dumper._tracker.step.assert_called_once()
            dump_mock.assert_not_called()
            self.assertEqual(dumper.final_dump(50), 50)
            self.assertEqual(dumper.final_dump(50), 50)
            dump_mock.assert_called_once_with(50)

    def test_final_dump_syncs_step_across_ranks_before_flush(self):
        # A lagging rank reaches final_dump at a boundary step (50) while the
        # furthest rank stopped at 73. Without syncing, the lagging rank would
        # skip and write no shard, leaving step_73/ ragged. The MAX all_reduce
        # lifts every rank to 73 so all take the same dump-into-step_73 path.
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper), world_size=2)
        dumper._paired_interval_steps = 50

        def fake_all_reduce(tensor, op=None):
            self.assertIs(op, torch.distributed.ReduceOp.MAX)
            tensor.fill_(73)

        with (
            mock.patch.object(dumper, "dump") as dump_mock,
            mock.patch("torch.distributed.is_available", return_value=True),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch(
                "torch.tensor",
                side_effect=lambda *a, **k: torch.zeros(1, dtype=torch.long),
            ),
            mock.patch("torch.distributed.all_reduce", side_effect=fake_all_reduce),
        ):
            self.assertEqual(dumper.final_dump(50), 73)
        dump_mock.assert_called_once_with(73)

    def test_final_dump_skips_step_already_dumped_by_time_interval(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        dumper._paired_interval_secs = 60.0
        dumper._last_dump_step = 73
        with mock.patch.object(dumper, "dump") as dump_mock:
            self.assertEqual(dumper.final_dump(73), 73)
        dump_mock.assert_not_called()

    def test_maybe_dump_uses_checkpoint_aligned_global_step(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        dumper._paired_interval_steps = 50
        dumper._tracker = mock.MagicMock()
        with mock.patch.object(dumper, "dump") as dump_mock:
            self.assertFalse(dumper.maybe_dump(49))
            dump_mock.assert_not_called()
            self.assertTrue(dumper.maybe_dump(50))
            dump_mock.assert_called_once_with(50)
            self.assertFalse(dumper.maybe_dump(99))
            dump_mock.assert_called_once_with(50)
            self.assertTrue(dumper.maybe_dump(100))
            self.assertEqual(
                [call.args[0] for call in dump_mock.call_args_list],
                [50, 100],
            )
        self.assertEqual(dumper._tracker.step.call_count, 4)

    def test_steps_cadence_sparse_only_between_paired_boundaries(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        dumper._paired_interval_steps = 10
        dumper._sparse_interval_steps = 4
        dumper._tracker = mock.MagicMock()
        expected = [
            (0, DumpDecision.NONE),
            (4, DumpDecision.SPARSE_ONLY),
            (7, DumpDecision.NONE),
            (8, DumpDecision.SPARSE_ONLY),
            (10, DumpDecision.PAIRED),
            (12, DumpDecision.SPARSE_ONLY),
            # 20 hits both grids; the paired cadence wins the tie and the step
            # dumps once.
            (20, DumpDecision.PAIRED),
        ]
        with mock.patch.object(dumper, "dump") as dump_mock:
            for step, level in expected:
                self.assertEqual(dumper.maybe_dump(step), level, f"step={step}")
                if level != DumpDecision.NONE:
                    dump_mock.assert_called_with(step)
        self.assertEqual(
            [call.args[0] for call in dump_mock.call_args_list],
            [step for step, level in expected if level != DumpDecision.NONE],
        )
        self.assertEqual(dumper._tracker.step.call_count, len(expected))

    @parameterized.expand(
        [
            (1, 60.0, DumpDecision.PAIRED),
            (1, 120.0, DumpDecision.SPARSE_ONLY),
            (2, 60.0, DumpDecision.PAIRED),
            (2, 120.0, DumpDecision.SPARSE_ONLY),
        ],
        name_func=parameterized_name_func,
    )
    def test_timed_dump_defers_expired_deadline_at_step_zero(
        self, world_size, paired_deadline, expected_decision
    ):
        dumper = _init_stub_dumper(
            object.__new__(DeltaEmbeddingDumper), world_size=world_size
        )
        dumper._paired_interval_secs = 60.0
        dumper._sparse_interval_secs = 30.0
        dumper._next_paired_time = paired_deadline
        dumper._next_sparse_time = 30.0
        dumper._decision_group = object() if world_size > 1 else None
        dumper._tracker = mock.MagicMock()
        with (
            mock.patch.object(dumper, "dump") as dump_mock,
            mock.patch("torch.distributed.broadcast") as broadcast_mock,
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.time.monotonic",
                return_value=100.0,
            ),
        ):
            self.assertEqual(dumper.maybe_dump(0), DumpDecision.NONE)
            dump_mock.assert_not_called()
            dumper._tracker.step.assert_called_once_with()
            self.assertIsNone(dumper._last_dump_step)
            self.assertEqual(dumper._next_paired_time, paired_deadline)
            self.assertEqual(dumper._next_sparse_time, 30.0)

            self.assertEqual(dumper.maybe_dump(1), expected_decision)
            dump_mock.assert_called_once_with(1)

        self.assertEqual(dumper._tracker.step.call_count, 2)
        self.assertEqual(dumper._last_dump_step, 1)
        self.assertEqual(dumper._next_paired_time, 120.0)
        self.assertEqual(dumper._next_sparse_time, 120.0)
        if world_size > 1:
            self.assertEqual(
                [int(call.args[0].item()) for call in broadcast_mock.call_args_list],
                [DumpDecision.NONE, expected_decision],
            )
        else:
            broadcast_mock.assert_not_called()

    def test_maybe_dump_uses_elapsed_time_with_fixed_rate_schedule(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        dumper._paired_interval_secs = 60.0
        dumper._next_paired_time = 160.0
        dumper._tracker = mock.MagicMock()
        with (
            mock.patch.object(dumper, "dump") as dump_mock,
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.time.monotonic",
                side_effect=[159.0, 160.0, 162.0, 221.0, 222.0, 223.0],
            ),
        ):
            self.assertFalse(dumper.maybe_dump(10))
            self.assertTrue(dumper.maybe_dump(11))
            self.assertTrue(dumper.maybe_dump(12))
            self.assertFalse(dumper.maybe_dump(13))

        self.assertEqual(
            [call.args[0] for call in dump_mock.call_args_list],
            [11, 12],
        )
        # Deadlines advance at a fixed rate from the armed schedule
        # (160 -> 220 -> 280), not from each dump's completion time.
        self.assertEqual(dumper._next_paired_time, 280.0)
        self.assertEqual(dumper._last_dump_step, 12)
        self.assertEqual(dumper._tracker.step.call_count, 4)

    def test_timed_single_rank_dump_decides_locally_without_collectives(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        dumper._paired_interval_secs = 60.0
        dumper._next_paired_time = 160.0
        dumper._tracker = mock.MagicMock()
        with (
            mock.patch.object(dumper, "dump") as dump_mock,
            mock.patch("torch.distributed.broadcast") as broadcast_mock,
            mock.patch("torch.distributed.all_reduce") as all_reduce_mock,
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.time.monotonic",
                side_effect=[159.0, 160.5, 161.0],
            ),
        ):
            self.assertFalse(dumper.maybe_dump(10))
            dump_mock.assert_not_called()
            self.assertTrue(dumper.maybe_dump(11))

        broadcast_mock.assert_not_called()
        all_reduce_mock.assert_not_called()
        dump_mock.assert_called_once_with(11)
        self.assertEqual(dumper._last_dump_step, 11)
        self.assertEqual(dumper._next_paired_time, 220.0)
        self.assertEqual(dumper._tracker.step.call_count, 2)

    def test_timed_maybe_dump_propagates_local_dump_failure(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        dumper._paired_interval_secs = 60.0
        dumper._next_paired_time = 0.0
        dumper._tracker = mock.MagicMock()
        dump_error = RuntimeError("local dump failed")
        with (
            mock.patch.object(dumper, "dump", side_effect=dump_error) as dump_mock,
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.time.monotonic",
                return_value=1.0,
            ),
        ):
            with self.assertRaises(RuntimeError) as context:
                dumper.maybe_dump(10)

        self.assertIs(context.exception, dump_error)
        dump_mock.assert_called_once_with(10)
        self.assertIsNone(dumper._last_dump_step)
        self.assertEqual(dumper._tracker.step.call_count, 0)

    def test_timed_dump_skips_missed_deadlines_without_burst(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper), world_size=2)
        dumper._paired_interval_secs = 60.0
        dumper._next_paired_time = 0.0
        dumper._decision_group = object()
        dumper._tracker = mock.MagicMock()
        with (
            mock.patch.object(dumper, "dump") as dump_mock,
            # A no-op broadcast leaves rank zero's own decision in the tensor.
            mock.patch("torch.distributed.broadcast") as broadcast_mock,
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.time.monotonic",
                return_value=100.0,
            ),
        ):
            self.assertTrue(dumper.maybe_dump(10))
            self.assertFalse(dumper.maybe_dump(11))
            self.assertFalse(dumper.maybe_dump(12))

        dump_mock.assert_called_once_with(10)
        # Rank zero owns the deadline sequence; deadlines 0 and 60 already
        # elapsed at the dump, so skip past them instead of firing a burst.
        self.assertEqual(dumper._next_paired_time, 120.0)
        self.assertEqual(broadcast_mock.call_count, 3)
        self.assertEqual(dumper._tracker.step.call_count, 3)

    def test_timed_dual_clocks_fire_independently_at_fixed_rate(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        dumper._paired_interval_secs = 600.0
        dumper._sparse_interval_secs = 180.0
        dumper._next_paired_time = 1000.0
        dumper._next_sparse_time = 820.0
        dumper._tracker = mock.MagicMock()
        with (
            mock.patch.object(dumper, "dump") as dump_mock,
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.time.monotonic",
                # decision/reschedule pairs: (819), (820, 821), (1001, 1002).
                side_effect=[819.0, 820.0, 821.0, 1001.0, 1002.0],
            ),
        ):
            self.assertEqual(dumper.maybe_dump(10), DumpDecision.NONE)
            self.assertEqual(dumper.maybe_dump(11), DumpDecision.SPARSE_ONLY)
            # Both grids are due at t=1001; paired wins and retires both.
            self.assertEqual(dumper.maybe_dump(12), DumpDecision.PAIRED)
        self.assertEqual([call.args[0] for call in dump_mock.call_args_list], [11, 12])
        self.assertEqual(dumper._next_sparse_time, 1180.0)
        self.assertEqual(dumper._next_paired_time, 1600.0)

    def test_start_initializes_minutes_interval_from_training_start(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        dumper._paired_interval_secs = 120.0
        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump.time.monotonic",
            return_value=100.0,
        ):
            dumper.start()
        try:
            self.assertEqual(dumper._next_paired_time, 220.0)
        finally:
            dumper.close()

    def test_start_arms_both_timed_deadlines_from_training_start(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        dumper._paired_interval_secs = 600.0
        dumper._sparse_interval_secs = 120.0
        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump.time.monotonic",
            return_value=100.0,
        ):
            dumper.start()
        try:
            self.assertEqual(dumper._next_paired_time, 700.0)
            self.assertEqual(dumper._next_sparse_time, 220.0)
        finally:
            dumper.close()

    def test_start_arms_timed_deadline_only_on_rank_zero_of_decision_group(self):
        for rank, expected in ((0, 220.0), (1, None)):
            dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper), rank=rank)
            dumper._paired_interval_secs = 120.0
            dumper._decision_group = object()
            with mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.time.monotonic",
                return_value=100.0,
            ):
                dumper.start()
            try:
                self.assertEqual(dumper._next_paired_time, expected)
            finally:
                dumper.close()

    def test_init_timed_multi_rank_requires_initialized_process_group(self):
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "2"}),
            mock.patch("torch.distributed.is_initialized", return_value=False),
        ):
            with self.assertRaisesRegex(RuntimeError, "initialized"):
                DeltaEmbeddingDumper(
                    torch.nn.Module(),
                    DeltaEmbeddingDumpConfig(paired_dump_interval_minutes=2),
                    tmp_dir,
                    torch.device("cuda"),
                )

    def test_init_timed_multi_rank_creates_gloo_decision_group(self):
        tracker = mock.MagicMock()
        tracker.fqn_to_feature_names = {}
        tracker.tracked_modules = {}
        decision_group = object()
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.ModelDeltaTracker",
                return_value=tracker,
            ),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_rank", return_value=0),
            mock.patch("torch.distributed.get_world_size", return_value=2),
            mock.patch(
                "torch.distributed.new_group", return_value=decision_group
            ) as new_group_mock,
        ):
            dumper = DeltaEmbeddingDumper(
                torch.nn.Module(),
                DeltaEmbeddingDumpConfig(paired_dump_interval_minutes=2),
                tmp_dir,
                torch.device("cuda"),
            )
        self.assertIs(dumper._decision_group, decision_group)
        new_group_mock.assert_called_once_with(backend="gloo")

    def test_init_steps_interval_skips_decision_group(self):
        tracker = mock.MagicMock()
        tracker.fqn_to_feature_names = {}
        tracker.tracked_modules = {}
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "2"}),
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.ModelDeltaTracker",
                return_value=tracker,
            ),
            mock.patch("torch.distributed.new_group") as new_group_mock,
        ):
            dumper = DeltaEmbeddingDumper(
                torch.nn.Module(),
                DeltaEmbeddingDumpConfig(paired_dump_interval_steps=10),
                tmp_dir,
                torch.device("cuda"),
            )
        self.assertIsNone(dumper._decision_group)
        new_group_mock.assert_not_called()

    def test_timed_multi_rank_decision_broadcasts_from_rank_zero(self):
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._paired_interval_steps = None
        dumper._sparse_interval_steps = None
        dumper._paired_interval_secs = 60.0
        dumper._sparse_interval_secs = None
        dumper._next_paired_time = 100.0
        dumper._next_sparse_time = None
        dumper._rank = 0
        dumper._world_size = 2
        decision_group = object()
        dumper._decision_group = decision_group
        broadcast_calls = []

        def fake_broadcast(tensor, src=None, group=None):
            broadcast_calls.append((tensor.clone(), src, group))

        with (
            mock.patch("torch.distributed.broadcast", side_effect=fake_broadcast),
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.time.monotonic",
                side_effect=[99.0, 100.0],
            ),
        ):
            self.assertFalse(dumper._dump_decision(10))
            self.assertTrue(dumper._dump_decision(11))

        self.assertEqual(len(broadcast_calls), 2)
        for tensor, src, group in broadcast_calls:
            self.assertEqual(tensor.dtype, torch.uint8)
            self.assertEqual(tensor.numel(), 1)
            self.assertEqual(tensor.device.type, "cpu")
            self.assertEqual(src, 0)
            self.assertIs(group, decision_group)
        # NONE and PAIRED travel as their int levels over the uint8 broadcast.
        self.assertEqual(
            [int(t.item()) for t, _, _ in broadcast_calls],
            [DumpDecision.NONE, DumpDecision.PAIRED],
        )

    def test_timed_multi_rank_nonzero_rank_follows_broadcast_decision(self):
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._paired_interval_steps = None
        dumper._sparse_interval_steps = None
        dumper._paired_interval_secs = 60.0
        dumper._sparse_interval_secs = None
        # Non-zero ranks never arm a deadline; the broadcast alone decides.
        dumper._next_paired_time = None
        dumper._next_sparse_time = None
        dumper._rank = 1
        dumper._world_size = 2
        dumper._decision_group = object()

        def fake_broadcast(tensor, src=None, group=None):
            tensor.fill_(int(DumpDecision.SPARSE_ONLY))

        with mock.patch("torch.distributed.broadcast", side_effect=fake_broadcast):
            self.assertEqual(dumper._dump_decision(10), DumpDecision.SPARSE_ONLY)

    def test_tracker_uses_auto_compact(self):
        tracker = mock.MagicMock()
        tracker.fqn_to_feature_names = {}
        tracker.tracked_modules = {}
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.ModelDeltaTracker",
                return_value=tracker,
            ) as tracker_cls,
        ):
            DeltaEmbeddingDumper(
                torch.nn.Module(),
                DeltaEmbeddingDumpConfig(paired_dump_interval_steps=10),
                tmp_dir,
                torch.device("cuda"),
            )

        self.assertTrue(tracker_cls.call_args.kwargs["auto_compact"])

    def test_minutes_interval_is_converted_to_seconds(self):
        tracker = mock.MagicMock()
        tracker.fqn_to_feature_names = {}
        tracker.tracked_modules = {}
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.ModelDeltaTracker",
                return_value=tracker,
            ),
        ):
            dumper = DeltaEmbeddingDumper(
                torch.nn.Module(),
                DeltaEmbeddingDumpConfig(paired_dump_interval_minutes=2),
                tmp_dir,
                torch.device("cuda"),
            )

        self.assertIsNone(dumper._paired_interval_steps)
        self.assertEqual(dumper._paired_interval_secs, 120.0)

    def test_sparse_intervals_are_read_from_matching_dimension(self):
        tracker = mock.MagicMock()
        tracker.fqn_to_feature_names = {}
        tracker.tracked_modules = {}
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.ModelDeltaTracker",
                return_value=tracker,
            ),
        ):
            timed = DeltaEmbeddingDumper(
                torch.nn.Module(),
                DeltaEmbeddingDumpConfig(
                    paired_dump_interval_minutes=10, sparse_dump_interval_minutes=2
                ),
                tmp_dir,
                torch.device("cuda"),
            )
            stepped = DeltaEmbeddingDumper(
                torch.nn.Module(),
                DeltaEmbeddingDumpConfig(
                    paired_dump_interval_steps=100, sparse_dump_interval_steps=25
                ),
                tmp_dir,
                torch.device("cuda"),
            )
        self.assertEqual(timed._sparse_interval_secs, 120.0)
        self.assertIsNone(timed._sparse_interval_steps)
        self.assertEqual(stepped._sparse_interval_steps, 25)
        self.assertIsNone(stepped._sparse_interval_secs)
        self.assertIsNone(stepped._next_sparse_time)

    def test_zch_lookup_records_same_table_name_by_owner_fqn(self):
        tracker = object.__new__(ModelDeltaTracker)
        tracker.pause_depth = 0
        ebc_module = torch.nn.Module()
        ec_module = torch.nn.Module()
        ebc_fqn = "model.ebc.embedding_bags.shared"
        ec_fqn = "model.ec.embeddings.shared"
        tracker._feature_to_fqn_by_module = {
            ebc_module: {"deep_feature": ebc_fqn},
            ec_module: {"sequence_feature": ec_fqn},
        }
        tracker.fqn_to_feature_names = {
            ebc_fqn: ["deep_feature"],
            ec_fqn: ["sequence_feature"],
        }
        tracker.curr_batch_idx = 3
        tracker.store = mock.MagicMock()

        ebc_features = KeyedJaggedTensor.from_offsets_sync(
            keys=["deep_feature"],
            values=torch.tensor([1, 2]),
            offsets=torch.tensor([0, 2]),
        )
        ec_features = KeyedJaggedTensor.from_offsets_sync(
            keys=["sequence_feature"],
            values=torch.tensor([5, 6]),
            offsets=torch.tensor([0, 2]),
        )
        tracker.record_zch_lookup(ebc_features, torch.empty(0), ebc_module)
        tracker.record_zch_lookup(ec_features, torch.empty(0), ec_module)

        self.assertEqual(tracker.store.append.call_count, 2)
        ebc_call, ec_call = tracker.store.append.call_args_list
        self.assertEqual(ebc_call.kwargs["fqn"], ebc_fqn)
        torch.testing.assert_close(
            ebc_call.kwargs["ids"], torch.tensor(_SHARED_EBC_INPUT_IDS)
        )
        self.assertEqual(ec_call.kwargs["fqn"], ec_fqn)
        torch.testing.assert_close(
            ec_call.kwargs["ids"], torch.tensor(_SHARED_EC_INPUT_IDS)
        )
        self.assertEqual(
            tracker.fqn_to_feature_names,
            {
                ebc_fqn: ["deep_feature"],
                ec_fqn: ["sequence_feature"],
            },
        )

    def test_model_delta_tracker_advances_consumer_cursor_and_deletes_read_ids(self):
        tracker = object.__new__(ModelDeltaTracker)
        tracker._delete_on_read = True
        tracker.per_consumer_batch_idx = {"delta": -1}
        tracker.curr_batch_idx = 0
        tracker.store = mock.MagicMock()
        tracker.store.per_fqn_lookups = {
            "model.ebc.embedding_bags.shared": [
                SimpleNamespace(
                    batch_idx=0,
                    ids=torch.tensor([1, 2]),
                    states=None,
                )
            ]
        }

        rows = tracker.get_unique("delta")

        torch.testing.assert_close(
            rows["model.ebc.embedding_bags.shared"].ids,
            torch.tensor([1, 2]),
        )
        tracker.store.compact.assert_called_once_with(-1, 1)
        tracker.store.delete.assert_called_once_with(up_to_idx=1)
        self.assertEqual(tracker.per_consumer_batch_idx["delta"], 1)

        tracker.step()
        tracker.store.reset_mock()
        rows = tracker.get_unique("delta")
        self.assertEqual(rows, {})
        tracker.store.compact.assert_called_once_with(1, 2)
        tracker.store.delete.assert_called_once_with(up_to_idx=2)
        self.assertEqual(tracker.per_consumer_batch_idx["delta"], 2)

    def test_model_delta_tracker_skips_empty_table_in_later_interval(self):
        tracker = ModelDeltaTracker(
            torch.nn.Module(),
            consumers=["delta"],
            delete_on_read=True,
        )
        table_fqn = "model.ebc.embedding_bags.shared"
        tracker.store.append(
            batch_idx=0,
            fqn=table_fqn,
            ids=torch.tensor([2, 1, 2]),
            states=None,
        )

        first_rows = tracker.get_unique("delta")
        torch.testing.assert_close(
            first_rows[table_fqn].ids,
            torch.tensor([1, 2]),
        )
        self.assertEqual(tracker.store.per_fqn_lookups[table_fqn], [])

        tracker.step()
        second_rows = tracker.get_unique("delta")

        self.assertEqual(second_rows, {})
        self.assertEqual(tracker.per_consumer_batch_idx["delta"], 2)

    def test_model_delta_tracker_auto_compacts_once_per_batch(self):
        tracker = object.__new__(ModelDeltaTracker)
        tracker.pause_depth = 0
        tracker.per_consumer_batch_idx = {"delta": -1}
        tracker.curr_batch_idx = 2
        tracker.curr_compact_index = 0
        tracker.store = mock.MagicMock()

        tracker.trigger_compaction()
        tracker.trigger_compaction()

        tracker.store.compact.assert_called_once_with(-1, 2)
        self.assertEqual(tracker.curr_compact_index, 2)

    def test_model_delta_tracker_clears_single_consumer(self):
        tracker = object.__new__(ModelDeltaTracker)
        tracker.per_consumer_batch_idx = {"delta": -1}
        tracker.store = mock.MagicMock()

        tracker.clear("delta")

        tracker.store.delete.assert_called_once_with()

    def test_collect_table_weights_uses_owner_fqn_keys(self):
        ebc_module = torch.nn.Module()
        ec_module = torch.nn.Module()
        ebc_lookup = mock.Mock(spec=GroupedPooledEmbeddingsLookup)
        ebc_lookup.named_parameters_by_table.return_value = [
            ("shared", torch.tensor([[1.0, 2.0]]))
        ]
        ec_lookup = mock.Mock(spec=GroupedPooledEmbeddingsLookup)
        ec_lookup.named_parameters_by_table.return_value = [
            ("shared", torch.tensor([[3.0, 4.0]]))
        ]
        ebc_module._lookups = [
            ebc_lookup,
        ]
        ec_module._lookups = [
            ec_lookup,
        ]
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._table_shard_infos = {}
        dumper._tracker = SimpleNamespace(
            tracked_modules={
                "model.ebc": ebc_module,
                "model.ec": ec_module,
            }
        )

        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump._embedding_table_fqn",
            side_effect=lambda module_fqn, _module, table_name: (
                f"{module_fqn}.{table_name}"
            ),
        ):
            table_weights = dumper._collect_table_weights()

        self.assertEqual(
            set(table_weights),
            {"model.ebc.shared", "model.ec.shared"},
        )
        torch.testing.assert_close(
            table_weights["model.ebc.shared"].tensor,
            torch.tensor([[1.0, 2.0]]),
        )
        torch.testing.assert_close(
            table_weights["model.ec.shared"].tensor,
            torch.tensor([[3.0, 4.0]]),
        )

    def test_collect_table_weights_rejects_unsupported_lookup(self):
        sharded_module = torch.nn.Module()
        sharded_module._lookups = [torch.nn.Identity()]
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._table_shard_infos = {}
        dumper._tracker = SimpleNamespace(tracked_modules={"model.ebc": sharded_module})

        with self.assertRaisesRegex(TypeError, "Unsupported embedding lookup"):
            dumper._collect_table_weights()

    def test_local_table_weight_rejects_unsupported_weight(self):
        with self.assertRaisesRegex(TypeError, "Unsupported embedding table value"):
            _local_table_weight(object())

    def test_local_table_weight_materializes_dtensor(self):
        local_tensor = torch.tensor([[1.0, 2.0]])
        dtensor = mock.Mock(spec=DTensor)
        dtensor.to_local.return_value = local_tensor

        table_weight = _local_table_weight(dtensor)

        self.assertIs(table_weight.tensor, local_tensor)
        self.assertEqual(table_weight.shard_info.local_rows, 1)
        self.assertEqual(table_weight.shard_info.local_cols, 2)

    @unittest.skipUnless(has_dynamicemb, "dynamicemb is not installed; skipping.")
    @mark_ci_scope("gpu")
    def test_collect_dynamic_modules_uses_owner_fqn_keys(self):
        ebc_module = torch.nn.Module()
        ec_module = torch.nn.Module()
        ebc_dynamic_module = SimpleNamespace(table_names=["shared"])
        ec_dynamic_module = SimpleNamespace(table_names=["shared"])
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._tracker = SimpleNamespace(
            tracked_modules={
                "model.ebc": ebc_module,
                "model.ec": ec_module,
            }
        )

        with (
            mock.patch(
                "dynamicemb.dump_load.get_dynamic_emb_module",
                side_effect=lambda module: (
                    [ebc_dynamic_module]
                    if module is ebc_module
                    else [ec_dynamic_module]
                ),
            ),
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump._embedding_table_fqn",
                side_effect=lambda module_fqn, _module, table_name: (
                    f"{module_fqn}.{table_name}"
                ),
            ),
        ):
            dynamic_modules = dumper._collect_dynamic_modules()

        self.assertEqual(
            set(dynamic_modules),
            {"model.ebc.shared", "model.ec.shared"},
        )
        self.assertIs(dynamic_modules["model.ebc.shared"], ebc_dynamic_module)
        self.assertIs(dynamic_modules["model.ec.shared"], ec_dynamic_module)

    def test_multi_gpu_output_path_uses_step_underscore_dir(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            sink = ParquetDeltaSink(
                output_dir=tmp_dir,
                file_prefix="delta_embedding",
                rank=1,
                world_size=2,
            )
            output_path = sink.output_path(50)
            self.assertEqual(
                output_path,
                os.path.join(
                    tmp_dir,
                    "step_50",
                    "delta_embedding_step_50_rank_1_of_2.parquet",
                ),
            )
            self.assertNotIn("step=50", output_path)
            # Computing the path does not eagerly create step_50 on disk.
            self.assertFalse(os.path.exists(os.path.join(tmp_dir, "step_50")))

    def test_multi_gpu_dump_writes_empty_shard_when_rank_has_no_delta(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            parquet_sink = ParquetDeltaSink(
                output_dir=tmp_dir,
                file_prefix="delta_embedding",
                rank=1,
                world_size=2,
            )
            dumper = _init_stub_dumper(
                object.__new__(DeltaEmbeddingDumper),
                rank=1,
                world_size=2,
                sinks=[parquet_sink],
            )
            dumper.start()
            with (
                mock.patch.object(dumper, "_collect_table_weights", return_value={}),
                mock.patch.object(dumper, "_collect_dynamic_modules", return_value={}),
                mock.patch.object(dumper, "_append_model_delta_rows", return_value=0),
            ):
                self.assertIsNone(dumper.dump(50))
            dumper.close()
            output_path = parquet_sink.output_path(50)
            table = pq.read_table(output_path)

        self.assertEqual(
            output_path,
            os.path.join(
                tmp_dir,
                "step_50",
                "delta_embedding_step_50_rank_1_of_2.parquet",
            ),
        )
        self.assertEqual(table.schema, _DELTA_DUMP_SCHEMA)
        self.assertEqual(table.num_rows, 0)

    def test_single_gpu_dump_skips_file_when_rank_has_no_delta(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            parquet_sink = ParquetDeltaSink(
                output_dir=tmp_dir,
                file_prefix="delta_embedding",
                rank=0,
                world_size=1,
            )
            dumper = _init_stub_dumper(
                object.__new__(DeltaEmbeddingDumper),
                sinks=[parquet_sink],
            )
            dumper.start()
            with (
                mock.patch.object(dumper, "_collect_table_weights", return_value={}),
                mock.patch.object(dumper, "_collect_dynamic_modules", return_value={}),
                mock.patch.object(dumper, "_append_model_delta_rows", return_value=0),
            ):
                self.assertIsNone(dumper.dump(50))
            dumper.close()
            self.assertFalse(os.path.exists(parquet_sink.output_path(50)))

    def test_completed_upload_state_is_none_in_local_mode(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            parquet_sink = ParquetDeltaSink(
                output_dir=tmp_dir,
                file_prefix="delta_embedding",
                rank=0,
                world_size=1,
            )
            dumper = _init_stub_dumper(
                object.__new__(DeltaEmbeddingDumper),
                sinks=[parquet_sink],
            )
            dumper.start()
            self.assertIsNone(dumper.completed_upload_state())
            with (
                mock.patch.object(dumper, "_collect_table_weights", return_value={}),
                mock.patch.object(dumper, "_collect_dynamic_modules", return_value={}),
                mock.patch.object(dumper, "_append_model_delta_rows", return_value=0),
            ):
                self.assertIsNone(dumper.dump(50))
            dumper.close()
        # A local write is not an upload: no watermark can gate a dense publish.
        self.assertIsNone(dumper.completed_upload_state())

    def test_completed_upload_state_returns_committed_watermark_and_probes(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        probe = {
            "pk": "model.ebc.embedding_bags.user_emb",
            "sk": 7,
            "crc32": "0a1b2c3d",
            "encoding": "fp32",
        }
        dumper._feature_store_sink = mock.MagicMock()
        dumper._completed_step = 42
        dumper._completed_probes = [probe]
        step, probes = dumper.completed_upload_state()
        self.assertEqual((step, probes), (42, [probe]))
        # Returned list is a defensive copy.
        probes.clear()
        self.assertEqual(dumper.completed_upload_state(), (42, [probe]))

    def test_dump_streams_empty_step_to_sink_when_no_delta_rows(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        sink = _RecordingSink(dumper)
        dumper._sinks = [sink]
        dumper.start()
        with (
            mock.patch.object(dumper, "_collect_table_weights", return_value={}),
            mock.patch.object(dumper, "_collect_dynamic_modules", return_value={}),
            mock.patch.object(dumper, "_append_model_delta_rows", return_value=0),
        ):
            self.assertIsNone(dumper.dump(50))
        dumper.close()
        self.assertEqual(sink.events, [("begin", 50), ("end", 50)])

    def test_dump_transitions_to_terminal_failure_when_lookup_raises(self):
        dumper = _init_stub_dumper(object.__new__(DeltaEmbeddingDumper))
        sink = _RecordingSink(dumper)
        dumper._sinks = [sink]
        dumper.start()
        with (
            mock.patch.object(dumper, "_collect_table_weights", return_value={}),
            mock.patch.object(dumper, "_collect_dynamic_modules", return_value={}),
            mock.patch.object(
                dumper,
                "_append_model_delta_rows",
                side_effect=RuntimeError("lookup failed"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "lookup failed"):
                dumper.dump(50)
        dumper.close(raise_on_error=False, drain=False)
        with self.assertRaisesRegex(RuntimeError, "lookup failed"):
            dumper.check_error()
        self.assertEqual(sink.events, [])

    def test_pause_tracking_suppresses_zch_lookup_recording(self):
        tracker = object.__new__(ModelDeltaTracker)
        tracker.pause_depth = 0
        tracker.curr_batch_idx = 0
        tracker.curr_compact_index = -1
        tracker.per_consumer_batch_idx = {"consumer": -1}
        appended = []
        tracker.store = SimpleNamespace(
            append=lambda batch_idx, fqn, ids, states: appended.append(fqn),
            compact=lambda start_idx, end_idx: appended.append("compact"),
        )
        module = torch.nn.Module()
        tracker._feature_to_fqn_by_module = {module: {"user_id": "user_emb"}}
        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=["user_id"],
            values=torch.tensor([1], dtype=torch.int64),
            lengths=torch.tensor([1], dtype=torch.int64),
        )
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._tracker = tracker

        tracker.record_zch_lookup(kjt, torch.empty(0), module)
        tracker.trigger_compaction()
        self.assertEqual(appended, ["user_emb", "compact"])

        with dumper.pause_tracking():
            tracker.record_zch_lookup(kjt, torch.empty(0), module)
            tracker.trigger_compaction()
        self.assertEqual(appended, ["user_emb", "compact"])

        tracker.curr_batch_idx = 1
        tracker.record_zch_lookup(kjt, torch.empty(0), module)
        self.assertEqual(appended, ["user_emb", "compact", "user_emb"])

    def test_collect_table_shard_infos_prefers_grouped_embedding_metadata(self):
        grouped_config = GroupedEmbeddingConfig(
            data_type=DataType.FP32,
            pooling=PoolingType.SUM,
            is_weighted=False,
            has_feature_processor=False,
            compute_kernel=EmbeddingComputeKernel.FUSED,
            embedding_tables=[
                ShardedEmbeddingTable(
                    name="user_emb",
                    local_rows=16,
                    local_cols=8,
                    num_embeddings=64,
                    embedding_dim=8,
                    local_metadata=ShardMetadata(
                        shard_offsets=[32, 0],
                        shard_sizes=[16, 8],
                        placement="rank:1/cuda:1",
                    ),
                )
            ],
        )
        grouped_lookup = mock.Mock(spec=GroupedPooledEmbeddingsLookup)
        grouped_lookup.grouped_configs = [grouped_config]
        owner_module = torch.nn.Module()
        owner_module._table_name_to_config = {
            "user_emb": EmbeddingBagConfig(
                name="user_emb",
                num_embeddings=64,
                embedding_dim=8,
                feature_names=["user_id"],
            )
        }
        owner_module.module_sharding_plan = {}
        owner_module._lookups = [grouped_lookup]
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._tracker = SimpleNamespace(tracked_modules={"model.ebc": owner_module})
        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump._embedding_table_fqn",
            side_effect=lambda module_fqn, _module, table_name: (
                f"{module_fqn}.{table_name}"
            ),
        ):
            shard_infos = dumper._collect_table_shard_infos()
        table_fqn = "model.ebc.user_emb"
        self.assertTrue(shard_infos[table_fqn].has_shard_metadata)
        self.assertEqual(shard_infos[table_fqn].row_offset, 32)

    def test_collect_table_shard_infos_falls_back_to_sharding_plan(self):
        sharded_module = torch.nn.Module()
        sharded_module._table_name_to_config = {
            "adgroup_id_emb": EmbeddingBagConfig(
                name="adgroup_id_emb",
                num_embeddings=64,
                embedding_dim=8,
                feature_names=["adgroup_id"],
            )
        }
        sharded_module.module_sharding_plan = {
            "adgroup_id_emb": ParameterSharding(
                sharding_type=ShardingType.ROW_WISE.value,
                compute_kernel=EmbeddingComputeKernel.FUSED.value,
                ranks=None,
                sharding_spec=EnumerableShardingSpec(
                    [
                        ShardMetadata(
                            shard_offsets=[0, 0],
                            shard_sizes=[32, 8],
                            placement="rank:0/cuda:0",
                        ),
                        ShardMetadata(
                            shard_offsets=[32, 0],
                            shard_sizes=[32, 8],
                            placement="rank:1/cuda:1",
                        ),
                    ]
                ),
            )
        }
        sharded_module._lookups = []
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._rank = 0
        dumper._tracker = SimpleNamespace(tracked_modules={"model.ebc": sharded_module})
        table_fqn = "model.ebc.adgroup_id_emb"
        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump._embedding_table_fqn",
            side_effect=lambda module_fqn, _module, table_name: (
                f"{module_fqn}.{table_name}"
            ),
        ):
            shard_infos = dumper._collect_table_shard_infos()
        self.assertTrue(shard_infos[table_fqn].has_shard_metadata)
        self.assertEqual(shard_infos[table_fqn].row_offset, 0)

        dumper._rank = 1
        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump._embedding_table_fqn",
            side_effect=lambda module_fqn, _module, table_name: (
                f"{module_fqn}.{table_name}"
            ),
        ):
            shard_infos = dumper._collect_table_shard_infos()
        self.assertTrue(shard_infos[table_fqn].has_shard_metadata)
        self.assertEqual(shard_infos[table_fqn].row_offset, 32)

    def test_row_wise_lookup_outputs_global_key_ids(self):
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._world_size = 2
        dumper._zch_modules = {}
        weight = torch.tensor([[0.0, 0.1], [1.0, 1.1], [2.0, 2.1], [3.0, 3.1]])
        table_fqn = "model.ebc.embedding_bags.user_emb"
        embeddings, key_ids = dumper._lookup_embeddings(
            table_fqn,
            torch.tensor([0, 2]),
            table_weights={
                table_fqn: _TableWeight(
                    tensor=weight,
                    shard_info=_TableShardInfo(
                        row_offset=32,
                        local_rows=4,
                        local_cols=2,
                        global_rows=64,
                        global_cols=2,
                        has_shard_metadata=True,
                    ),
                )
            },
        )
        torch.testing.assert_close(embeddings, weight[[0, 2]])
        torch.testing.assert_close(key_ids, torch.tensor([32, 34]))

    def test_lookup_fails_on_ids_outside_table_rows(self):
        # A looked-up id outside the table's rows means the feature's id space
        # does not match the table, so the rows the model trained on are not
        # the ones it will serve.
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._world_size = 2
        dumper._zch_modules = {}
        weight = torch.tensor([[0.0, 0.1], [1.0, 1.1], [2.0, 2.1], [3.0, 3.1]])
        table_fqn = "model.ebc.embedding_bags.user_emb"
        with self.assertRaisesRegex(ValueError, "outside its local row range"):
            dumper._lookup_embeddings(
                table_fqn,
                torch.tensor([0, 2, 99, -1]),
                table_weights={
                    table_fqn: _TableWeight(
                        tensor=weight,
                        shard_info=_TableShardInfo(
                            row_offset=32,
                            local_rows=4,
                            local_cols=2,
                            global_rows=64,
                            global_cols=2,
                            has_shard_metadata=True,
                        ),
                    )
                },
            )

    def test_zch_lookup_binds_held_ids_to_their_rows(self):
        dumper, mch, weight, table_fqn, table_weights = self._build_zch_event_dumper(
            # slots 0/1 hold raw ids 101/105, slots 2/3 are empty (slot 3 is
            # the fallback row served for unmatched ids); the slot -> row
            # mapping is permuted so the slot resolution matters.
            raw_ids_per_slot=[101, 105, None, None],
            mapping=[0, 2, 1, 3],
            offset=0,
        )
        embeddings, key_ids = self._lookup_zch(
            dumper, table_fqn, table_weights, [90, 101, 105, 200]
        )
        self.assertEqual(key_ids.tolist(), [90, 101, 105, 200])
        fallback = weight[mch._zch_size - 1].tolist()
        self.assertEqual(
            embeddings.tolist(),
            [fallback, weight[0].tolist(), weight[2].tolist(), fallback],
        )

    def test_zch_lookup_fails_on_row_outside_local_shard(self):
        dumper, mch, weight, table_fqn, table_weights = self._build_zch_event_dumper(
            raw_ids_per_slot=[101, 102, 103, 104],
            mapping=[0, 1, 99, 3],
            offset=0,
        )
        with self.assertRaisesRegex(ValueError, "outside the local shard"):
            self._lookup_zch(dumper, table_fqn, table_weights, [103])

    def _build_zch_event_dumper(self, raw_ids_per_slot, mapping, offset, zch_size=4):
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._world_size = 1
        dumper._rank = 0
        mch = self._make_mch(zch_size=zch_size)
        mch._mch_sorted_raw_ids.copy_(
            torch.tensor(
                [
                    int(x) if x is not None else torch.iinfo(torch.int64).max
                    for x in raw_ids_per_slot
                ],
                dtype=torch.int64,
            )
        )
        mch._mch_remapped_ids_mapping.copy_(
            torch.tensor(mapping, dtype=torch.int64) + offset
        )
        mch._output_global_offset = offset
        weight = torch.arange(
            zch_size * _SHARED_EBC_EMBEDDING_DIM, dtype=torch.float32
        ).reshape(zch_size, _SHARED_EBC_EMBEDDING_DIM)
        table_fqn = "model.mc_ebc._embedding_module.embedding_bags.zch_tbl"
        dumper._zch_modules = {table_fqn: mch}
        dumper._tracker = SimpleNamespace(fqn_to_feature_names={table_fqn: ["feat"]})
        table_weights = {
            table_fqn: _TableWeight(
                tensor=weight,
                shard_info=_TableShardInfo(
                    row_offset=offset,
                    local_rows=zch_size,
                    local_cols=_SHARED_EBC_EMBEDDING_DIM,
                    global_rows=zch_size,
                    global_cols=_SHARED_EBC_EMBEDDING_DIM,
                    has_shard_metadata=True,
                ),
            )
        }
        return dumper, mch, weight, table_fqn, table_weights

    def _lookup_zch(self, dumper, table_fqn, table_weights, ids):
        return dumper._lookup_embeddings(
            table_fqn,
            torch.tensor(ids, dtype=torch.int64),
            table_weights=table_weights,
        )

    def test_zch_delta_publishes_touched_held_id_with_row(self):
        dumper, mch, weight, table_fqn, table_weights = self._build_zch_event_dumper(
            raw_ids_per_slot=[101, 102, None, None],
            mapping=[0, 1, 2, 3],
            offset=0,
        )
        # 102 reached the tracker store through the admission event without a
        # post-admission lookup; the dump publishes its currently bound row.
        embeddings, key_ids = self._lookup_zch(dumper, table_fqn, table_weights, [102])
        self.assertEqual(key_ids.tolist(), [102])
        self.assertEqual(embeddings.tolist(), [weight[1].tolist()])

    def test_zch_delta_publishes_evicted_ids_with_fallback_row(self):
        dumper, mch, weight, table_fqn, table_weights = self._build_zch_event_dumper(
            raw_ids_per_slot=[102, None, None, None],
            mapping=[1, 0, 2, 3],
            offset=0,
        )
        # 101 was evicted, so the dump must overwrite its stale FeatureStore
        # entry with the fallback row the model now serves for it.
        embeddings, key_ids = self._lookup_zch(dumper, table_fqn, table_weights, [101])
        self.assertEqual(key_ids.tolist(), [101])
        self.assertEqual(embeddings.tolist(), [weight[mch._zch_size - 1].tolist()])

    def test_zch_delta_republishes_readmitted_id_with_new_row(self):
        dumper, mch, weight, table_fqn, table_weights = self._build_zch_event_dumper(
            raw_ids_per_slot=[101, None, None, None],
            mapping=[1, 0, 2, 3],
            offset=0,
        )
        # 101 was evicted and re-admitted between two dumps, so it is held
        # again on a row whose embedding was reset on eviction; the dump
        # republishes that new row rather than the fallback correction.
        embeddings, key_ids = self._lookup_zch(dumper, table_fqn, table_weights, [101])
        self.assertEqual(key_ids.tolist(), [101])
        self.assertEqual(embeddings.tolist(), [weight[1].tolist()])

    def test_zch_delta_publishes_never_admitted_id_with_fallback_row(self):
        dumper, mch, weight, table_fqn, table_weights = self._build_zch_event_dumper(
            raw_ids_per_slot=[101, None, None, None],
            mapping=[0, 1, 2, 3],
            offset=0,
        )
        # 200 was looked up but never admitted, so the model serves it the
        # shared fallback row and the dump publishes exactly that.
        embeddings, key_ids = self._lookup_zch(dumper, table_fqn, table_weights, [200])
        self.assertEqual(key_ids.tolist(), [200])
        self.assertEqual(embeddings.tolist(), [weight[mch._zch_size - 1].tolist()])

    def _make_zch_event_tracker(self):
        tracker = object.__new__(ModelDeltaTracker)
        tracker.pause_depth = 0
        tracker.curr_batch_idx = 0
        appended = []
        tracker.store = SimpleNamespace(
            append=lambda batch_idx, fqn, ids, states: appended.append(
                (batch_idx, fqn, sorted(ids.tolist()))
            )
        )
        # eviction_interval=1 coalesces the profiled history on every forward.
        mch = self._make_mch(eviction_interval=1)
        table_fqn = "model.mc_ebc._embedding_module.embedding_bags.zch_tbl"
        tracker.zch_modules = {table_fqn: mch}
        tracker._zch_fqn_by_mc_module = {id(mch): table_fqn}
        register_post_zch_event_tracker_fn(mch, tracker.record_zch_event)
        return tracker, mch, table_fqn, appended

    @staticmethod
    def _profile_zch_ids(mch, ids):
        mch.profile(
            {
                "feat": JaggedTensor(
                    values=torch.tensor(ids, dtype=torch.int64),
                    lengths=torch.tensor([len(ids)], dtype=torch.int64),
                )
            }
        )

    def test_zch_event_records_admitted_and_evicted_ids(self):
        tracker, mch, table_fqn, appended = self._make_zch_event_tracker()
        # zch_size=4 leaves 3 usable slots. Counts 10:2/11:1 fill two free
        # slots, 20:2 the last one; 30:3 then outscores 11 (LFU count 1) and
        # evicts it, so 11 and 30 are recorded together.
        self._profile_zch_ids(mch, [10, 10, 11])
        self._profile_zch_ids(mch, [20, 20])
        self._profile_zch_ids(mch, [30, 30, 30])
        self.assertEqual(
            appended,
            [
                (0, table_fqn, [10, 11]),
                (0, table_fqn, [20]),
                (0, table_fqn, [11, 30]),
            ],
        )

    def test_zch_event_records_while_paused(self):
        tracker, mch, table_fqn, appended = self._make_zch_event_tracker()
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._tracker = tracker
        self._profile_zch_ids(mch, [10, 10, 11])
        with dumper.pause_tracking():
            self._profile_zch_ids(mch, [40, 40, 40, 40])
        # A non-training forward still mutates the table, and an eviction
        # dropped here would never be published at all.
        self.assertEqual(appended, [(0, table_fqn, [10, 11]), (0, table_fqn, [40])])
        self.assertIn(40, mch._mch_sorted_raw_ids.tolist())

    def test_zch_event_fails_on_unknown_module(self):
        tracker, mch, _, _ = self._make_zch_event_tracker()
        with self.assertRaisesRegex(ValueError, "Unrecognized zch module"):
            tracker.record_zch_event(
                torch.nn.Module(),
                torch.tensor([1], dtype=torch.int64),
                torch.tensor([2], dtype=torch.int64),
            )

    def test_lookup_handles_empty_ids(self):
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._world_size = 2
        dumper._zch_modules = {}
        weight = torch.tensor([[0.0, 0.1], [1.0, 1.1], [2.0, 2.1], [3.0, 3.1]])
        table_fqn = "model.ebc.embedding_bags.user_emb"
        embeddings, key_ids = dumper._lookup_embeddings(
            table_fqn,
            torch.tensor([], dtype=torch.long),
            table_weights={
                table_fqn: _TableWeight(
                    tensor=weight,
                    shard_info=_TableShardInfo(
                        row_offset=32,
                        local_rows=4,
                        local_cols=2,
                        global_rows=64,
                        global_cols=2,
                        has_shard_metadata=True,
                    ),
                )
            },
        )
        self.assertEqual(embeddings.shape, (0, 2))
        self.assertEqual(key_ids.shape, (0,))

    def test_row_wise_lookup_requires_shard_metadata(self):
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._world_size = 2
        dumper._zch_modules = {}
        table_fqn = "model.ebc.embedding_bags.user_emb"
        with self.assertRaisesRegex(ValueError, "shard metadata"):
            dumper._lookup_embeddings(
                table_fqn,
                torch.tensor([0]),
                table_weights={
                    table_fqn: _TableWeight(
                        tensor=torch.zeros(4, 2),
                        shard_info=_TableShardInfo(
                            local_rows=4,
                            local_cols=2,
                            global_rows=64,
                            global_cols=2,
                        ),
                    )
                },
            )

    @parameterized.expand(
        [
            ("single_chunk", False, False),
            ("tier_chunks", True, False),
            ("quantized_tier_chunks", True, True),
        ],
        name_func=parameterized_name_func,
    )
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for dynamicemb.")
    @mark_ci_scope("gpu")
    def test_append_dynamic_rows_publishes_found_rows_only(
        self, name, split, quantized
    ):
        torch.cuda.set_device(0)
        dumper = self._eviction_dumper(
            DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8 if quantized else None
        )
        fake_tables = _FakeDynamicTables()
        dynamic_module = SimpleNamespace(
            table_names=["dyn_table"],
            tables=fake_tables,
            flush=mock.MagicMock(),
            _dynamicemb_options=[SimpleNamespace(dim=2)],
        )
        sink = _drain_stub_chunks(dumper, step=5)

        def lookup(module, keys, table_id):
            chunks, missing = _fake_publish_lookup(module, keys, table_id)
            if split:
                hit_ids, values = chunks[0]
                chunks = [(hit_ids[1:], values[1:]), (hit_ids[:1], values[:1])]
            return chunks, missing

        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump.lookup_embeddings_for_publish",
            side_effect=lookup,
        ):
            num_rows = dumper._append_dynamic_rows(
                global_step=5,
                fqn=self._DYN_TABLE_FQN,
                dynamic_module=dynamic_module,
                tracker_ids=torch.tensor([103, 101, 102, 101], device="cuda"),
                dump_evicted_tombstones=False,
            )
        dumper._end_step(5)
        dumper.close()

        self.assertEqual(num_rows, 2)
        self.assertEqual(fake_tables.ids.device.type, "cuda")
        dynamic_module.flush.assert_not_called()
        torch.testing.assert_close(fake_tables.ids.cpu(), torch.tensor([101, 102, 103]))
        torch.testing.assert_close(fake_tables.table_ids.cpu(), torch.tensor([0, 0, 0]))
        table = sink.to_parquet_table()
        embeddings = table["embedding"].to_pylist()
        if quantized:
            embeddings = dequantize_quint8_rowwise_f16(
                np.asarray(embeddings, dtype=np.uint8), emb_dim=2
            ).tolist()
        rows = dict(zip(table["key_id"].to_pylist(), embeddings))
        self.assertEqual(set(rows), {101, 103})
        np.testing.assert_allclose(rows[101], [1.0, 2.0], atol=1e-3)
        np.testing.assert_allclose(rows[103], [5.0, 6.0], atol=1e-3)
        self.assertEqual(
            table["source"].to_pylist(),
            ["model_delta_tracker", "model_delta_tracker"],
        )

    _DYN_TABLE_FQN = "model.ec.embeddings.dyn_table"

    def _eviction_dumper(self, quant_type=None):
        dumper = _init_stub_dumper(
            object.__new__(DeltaEmbeddingDumper),
            quant_type=quant_type or DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_NONE,
        )
        dumper._tracker = SimpleNamespace(
            fqn_to_feature_names={self._DYN_TABLE_FQN: ["user_id"]}
        )
        return dumper

    @unittest.skipUnless(
        torch.cuda.is_available() and _HAS_EVICTED_ITEM_MODE, "requires DynamicEmb CUDA"
    )
    @mark_ci_scope("gpu")
    def test_final_dump_includes_evictions_before_checkpoint(self):
        from dynamicemb import DynamicEmbScoreStrategy, DynamicEmbTableOptions
        from dynamicemb.batched_dynamicemb_tables import (
            BatchedDynamicEmbeddingTablesV2,
            encode_checkpoint_file_path,
        )
        from dynamicemb.state.key_index_ops import _find_keys
        from fbgemm_gpu.split_embedding_configs import EmbOptimType

        device = torch.device("cuda", torch.cuda.current_device())
        options = DynamicEmbTableOptions(
            dim=8,
            max_capacity=2048,
            init_capacity=2048,
            index_type=torch.int64,
            embedding_dtype=torch.float32,
            device_id=device.index,
            score_strategy=DynamicEmbScoreStrategy.STEP,
            caching=True,
            local_hbm_for_values=1024 * 8 * 4,
            evicted_item_mode=EvictedItemMode.RETAIN_KEY,
        )
        name = "dyn_table"
        module = BatchedDynamicEmbeddingTablesV2(
            table_options=[options],
            table_names=[name],
            feature_table_map=[0],
            device=device,
            optimizer=EmbOptimType.EXACT_SGD,
        )
        candidates = torch.arange(4096, device=device)
        tids = torch.zeros_like(candidates)
        module.tables.set_score(1)
        module.tables.insert(
            candidates,
            tids,
            torch.ones(4096, 8, device=device),
            torch.ones_like(candidates),
        )
        found = _find_keys(module.tables._state, candidates, tids, const_lookup=True)[5]
        old = set(candidates[found].tolist())
        module.pop_evicted_keys()

        fresh = torch.arange(10000, 10512, device=device)
        fresh_tids = torch.zeros_like(fresh)
        values = torch.full((512, 8), 3.0, device=device)
        module.tables.set_score(3)
        module.tables.insert(fresh, fresh_tids, values, torch.full_like(fresh, 3))
        module.cache.set_score(3)
        slots = module.cache.insert_and_evict(fresh, fresh_tids)[0]
        module.cache._state.buffers.store_from_padded(slots, fresh_tids, values)
        output_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, output_dir)
        dumper = DeltaEmbeddingDumper(
            module,
            DeltaEmbeddingDumpConfig(
                output_dir=output_dir,
                dump_evicted_tombstones=True,
                paired_dump_interval_steps=1,
            ),
            output_dir,
            device,
        )
        dumper.start()
        dumper._tracker.store.append(
            batch_idx=dumper._tracker.curr_batch_idx,
            fqn=self._DYN_TABLE_FQN,
            ids=fresh,
            states=None,
        )
        self.assertEqual(dumper.maybe_dump(1, allow_dump=False), DumpDecision.NONE)
        module.dump(output_dir)
        snapshot = set(
            np.fromfile(
                encode_checkpoint_file_path(output_dir, name, 0, 1, "keys"),
                dtype=np.int64,
            ).tolist()
        )
        deleted = old - snapshot
        self.assertEqual(len(deleted), 512)
        with mock.patch.object(
            dumper,
            "_collect_dynamic_modules",
            return_value={self._DYN_TABLE_FQN: module},
        ):
            self.assertEqual(dumper.final_dump(1), 1)
        dumper.close()
        (path,) = glob.glob(os.path.join(output_dir, "*.parquet"))
        rows = pq.read_table(path).to_pylist()
        self.assertEqual(len(rows), len(deleted) + fresh.numel())
        self.assertEqual(
            {r["key_id"] for r in rows if r["source"] == "dynamicemb_evicted"}, deleted
        )
        self.assertEqual(
            {r["key_id"] for r in rows if r["source"] == "model_delta_tracker"},
            snapshot - old,
        )

    def _eviction_module(self, evicted_keys, founds=None, values=None, rows=None):
        table_name = self._DYN_TABLE_FQN.rsplit(".", maxsplit=1)[-1]
        return SimpleNamespace(
            table_names=[table_name],
            _dynamicemb_options=[SimpleNamespace(dim=2)],
            tables=_FakeDynamicTables(founds=founds, values=values, rows=rows),
            flush=mock.MagicMock(),
            pop_evicted_keys=mock.MagicMock(
                return_value={table_name: torch.tensor(evicted_keys, dtype=torch.int64)}
            ),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for dynamicemb.")
    @mark_ci_scope("gpu")
    def test_append_dynamic_rows_tombstones_evicted_keys(self):
        torch.cuda.set_device(0)
        dumper = self._eviction_dumper()
        dynamic_module = self._eviction_module(
            [7, 9],
            founds=[False, False],
            values=[[0.0, 0.0], [0.0, 0.0]],
        )
        sink = _drain_stub_chunks(dumper, step=5)
        dumper._tracker.get_unique = lambda consumer: {}

        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump.lookup_embeddings_for_publish",
            side_effect=_fake_publish_lookup,
        ):
            num_rows = dumper._append_model_delta_rows(
                global_step=5,
                table_weights={},
                dynamic_modules={self._DYN_TABLE_FQN: dynamic_module},
                dump_evicted_tombstones=True,
            )
        dumper._end_step(5)
        dumper.close()

        self.assertEqual(num_rows, 2)
        self.assertEqual(dynamic_module.tables.ids.device.type, "cuda")
        dynamic_module.flush.assert_not_called()
        dynamic_module.pop_evicted_keys.assert_called_once_with(["dyn_table"])
        table = sink.to_parquet_table()
        self.assertEqual(table["key_id"].to_pylist(), [7, 9])
        self.assertEqual(table["embedding"].to_pylist(), [[0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(
            table["source"].to_pylist(), ["dynamicemb_evicted", "dynamicemb_evicted"]
        )
        self.assertEqual(table["feature_name"].to_pylist(), ["user_id", "user_id"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for dynamicemb.")
    @mark_ci_scope("gpu")
    def test_append_dynamic_rows_publishes_fresh_row_for_reinserted_key(self):
        # A reinserted zero-valued key remains a real row, not a tombstone.
        torch.cuda.set_device(0)
        dumper = self._eviction_dumper()
        dynamic_module = self._eviction_module(
            [9, 8, 7, 10, 7],
            rows={7: [0.0, 0.0, 0.0], 9: [5.0, 6.0, 0.0]},
        )
        sink = _drain_stub_chunks(dumper, step=5)

        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump.lookup_embeddings_for_publish",
            side_effect=_fake_publish_lookup,
        ):
            num_rows = dumper._append_dynamic_rows(
                global_step=5,
                fqn=self._DYN_TABLE_FQN,
                dynamic_module=dynamic_module,
                tracker_ids=torch.tensor([7, 9], device="cuda"),
                dump_evicted_tombstones=True,
            )
        dumper._end_step(5)
        dumper.close()

        self.assertEqual(num_rows, 4)
        table = sink.to_parquet_table()
        rows = dict(
            zip(
                table["key_id"].to_pylist(),
                zip(table["embedding"].to_pylist(), table["source"].to_pylist()),
            )
        )
        self.assertEqual(
            rows,
            {
                7: ([0.0, 0.0], "model_delta_tracker"),
                9: ([5.0, 6.0], "model_delta_tracker"),
                8: ([0.0, 0.0], "dynamicemb_evicted"),
                10: ([0.0, 0.0], "dynamicemb_evicted"),
            },
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for dynamicemb.")
    @mark_ci_scope("gpu")
    def test_append_dynamic_rows_tombstones_tracked_then_evicted_key(self):
        # 102 was tracked but find() misses it because it was evicted after
        # the touch; the merged lookup tombstones it directly.
        torch.cuda.set_device(0)
        dumper = self._eviction_dumper()
        dynamic_module = self._eviction_module(
            [102],
            founds=[True, False, True],
            values=[[1.0, 2.0, 0.0], [3.0, 4.0, 0.0], [5.0, 6.0, 0.0]],
        )
        sink = _drain_stub_chunks(dumper, step=5)

        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump.lookup_embeddings_for_publish",
            side_effect=_fake_publish_lookup,
        ):
            num_rows = dumper._append_dynamic_rows(
                global_step=5,
                fqn=self._DYN_TABLE_FQN,
                dynamic_module=dynamic_module,
                tracker_ids=torch.tensor([101, 102, 103], device="cuda"),
                dump_evicted_tombstones=True,
            )
        dumper._end_step(5)
        dumper.close()

        self.assertEqual(num_rows, 3)
        table = sink.to_parquet_table()
        self.assertEqual(table["key_id"].to_pylist(), [101, 103, 102])
        self.assertEqual(
            table["source"].to_pylist(),
            ["model_delta_tracker", "model_delta_tracker", "dynamicemb_evicted"],
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for dynamicemb.")
    @mark_ci_scope("gpu")
    def test_append_dynamic_rows_batches_tracked_and_evicted_keys(self):
        torch.cuda.set_device(0)
        dumper = self._eviction_dumper()
        dynamic_module = self._eviction_module(
            [200, 102, 102, -7, 2**62],
            rows={101: [1.0, 2.0, 0.0], 200: [5.0, 6.0, 0.0]},
        )
        sink = _drain_stub_chunks(dumper, step=5)

        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump.lookup_embeddings_for_publish",
            side_effect=_fake_publish_lookup,
        ):
            with mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump._FIND_BATCH_ROWS", 2
            ):
                with mock.patch(
                    "tzrec.utils.online_learning.delta_embedding_dump.logger"
                ) as log:
                    num_rows = dumper._append_dynamic_rows(
                        global_step=5,
                        fqn=self._DYN_TABLE_FQN,
                        dynamic_module=dynamic_module,
                        tracker_ids=torch.tensor(
                            [-8, 101, 102, 103, 2**62 + 1, 101], device="cuda"
                        ),
                        dump_evicted_tombstones=True,
                    )
        dumper._end_step(5)
        dumper.close()

        looked_up = dynamic_module.tables.ids.cpu().tolist()
        self.assertEqual(
            sorted(looked_up), [-8, -7, 101, 102, 103, 200, 2**62, 2**62 + 1]
        )
        self.assertEqual(num_rows, 5)
        table = sink.to_parquet_table()
        rows = dict(
            zip(
                table["key_id"].to_pylist(),
                zip(table["embedding"].to_pylist(), table["source"].to_pylist()),
            )
        )
        self.assertEqual(
            rows,
            {
                101: ([1.0, 2.0], "model_delta_tracker"),
                200: ([5.0, 6.0], "model_delta_tracker"),
                -7: ([0.0, 0.0], "dynamicemb_evicted"),
                102: ([0.0, 0.0], "dynamicemb_evicted"),
                2**62: ([0.0, 0.0], "dynamicemb_evicted"),
            },
        )
        log.warning.assert_called_once_with(
            "Skip %s missing dynamic embedding ids for table %s.",
            3,
            self._DYN_TABLE_FQN,
        )

    def test_pop_evicted_key_ids_warns_on_discard_and_old_builds(self):
        dumper = self._eviction_dumper()
        discard_module = SimpleNamespace(
            pop_evicted_keys=mock.MagicMock(return_value={})
        )
        empty_module = SimpleNamespace(
            pop_evicted_keys=mock.MagicMock(
                return_value={"empty_table": torch.tensor([], dtype=torch.int64)}
            )
        )
        old_module = SimpleNamespace()  # dynamicemb without pop_evicted_keys
        modules = {
            "model.ec.embeddings.discard_table": discard_module,
            "model.ec.embeddings.empty_table": empty_module,
            "model.ec.embeddings.old_table": old_module,
        }

        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump.logger"
        ) as log:
            popped = {
                fqn: dumper._pop_evicted_key_ids(
                    fqn, module, fqn.rsplit(".", maxsplit=1)[-1]
                )
                for fqn, module in modules.items()
            }

        self.assertIsNone(popped["model.ec.embeddings.discard_table"])
        self.assertIsNone(popped["model.ec.embeddings.old_table"])
        self.assertIsNotNone(popped["model.ec.embeddings.empty_table"])
        self.assertEqual(popped["model.ec.embeddings.empty_table"].numel(), 0)
        # DISCARD tables and pop-less builds warn once each; an empty eviction
        # buffer is silent.
        self.assertEqual(log.warning.call_count, 2)
        warned = " ".join(str(call) for call in log.warning.call_args_list)
        self.assertIn("model.ec.embeddings.discard_table", warned)
        self.assertIn("model.ec.embeddings.old_table", warned)
        self.assertNotIn("model.ec.embeddings.empty_table", warned)
        # The one-time warnings do not repeat on the next dump.
        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump.logger"
        ) as log:
            for fqn, module in modules.items():
                dumper._pop_evicted_key_ids(
                    fqn, module, fqn.rsplit(".", maxsplit=1)[-1]
                )
        log.warning.assert_not_called()

    def test_append_tombstone_chunks_quant_bytes_pin_tombstone_format(self):
        # A zero row through INT8 quantization is exactly [codes=0,0][fp16
        # scale 1.0 little-endian 0x00,0x3C=60][fp16 offset 0.0] -- the byte
        # contract the processor's tombstone detector is pinned to (the raw
        # bytes are NOT all zero).
        dumper = self._eviction_dumper(
            DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8
        )
        sink = _drain_stub_chunks(dumper, step=5)

        num_rows = dumper._append_tombstone_chunks(
            global_step=5,
            fqn=self._DYN_TABLE_FQN,
            tombstone_ids=torch.tensor([11], dtype=torch.int64),
            emb_dim=2,
        )
        dumper._end_step(5)
        dumper.close()

        self.assertEqual(num_rows, 1)
        table = sink.to_parquet_table()
        rows = table["embedding"].to_pylist()
        self.assertEqual(rows, [[0, 0, 0, 60, 0, 0]])
        decoded = dequantize_quint8_rowwise_f16(
            np.asarray(rows, dtype=np.uint8), emb_dim=2
        )
        np.testing.assert_array_equal(decoded, np.zeros((1, 2), dtype=np.float32))
        # Bitwise +0.0, not -0.0: NvEmbeddings dequantizes to fp16 0x0000.
        self.assertFalse(np.signbit(decoded).any())

    def test_append_tombstone_chunks_chunks_large_evictions(self):
        # Evictions beyond the chunk size split into ordered chunks whose
        # producer-side FP32 embeddings all alias one chunk-sized zero buffer.
        dumper = self._eviction_dumper()
        tombstone_ids = torch.tensor(list(range(10)), dtype=torch.int64)
        sink = _drain_stub_chunks(dumper, step=5)

        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump._TOMBSTONE_CHUNK_ROWS", 3
        ):
            num_rows = dumper._append_tombstone_chunks(
                global_step=5,
                fqn=self._DYN_TABLE_FQN,
                tombstone_ids=tombstone_ids,
                emb_dim=2,
            )
        dumper._end_step(5)
        dumper.close()

        self.assertEqual(num_rows, 10)
        # 3 + 3 + 3 + 1 rows: chunk boundaries at the constant, order kept.
        self.assertEqual([chunk.num_rows for chunk in sink.chunks], [3, 3, 3, 1])
        table = sink.to_parquet_table()
        self.assertEqual(table["key_id"].to_pylist(), list(range(10)))
        self.assertEqual(table["embedding"].to_pylist(), [[0.0, 0.0]] * 10)
        addresses = [chunk.embeddings.ctypes.data for chunk in sink.chunks]
        self.assertEqual(len(set(addresses)), 1)

    def test_append_tombstone_chunks_int8_caches_single_quantized_zero_row(self):
        # Producer stays FP32 (shared zero buffer); worker caches one quantized
        # zero row per embedding dim and materializes a contiguous uint8 chunk
        # shared by all sinks.
        dumper = self._eviction_dumper(
            DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8
        )
        tombstone_ids = torch.tensor(list(range(10)), dtype=torch.int64)
        sink_a = _RecordingSink(dumper)
        sink_b = _RecordingSink(dumper)
        dumper._sinks = [sink_a, sink_b]
        dumper.start()
        dumper._begin_step(5)

        with (
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump._TOMBSTONE_CHUNK_ROWS",
                3,
            ),
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.distributed_quantize_embeddings",
                wraps=distributed_quantize_embeddings,
            ) as quant_mock,
        ):
            num_rows = dumper._append_tombstone_chunks(
                global_step=5,
                fqn=self._DYN_TABLE_FQN,
                tombstone_ids=tombstone_ids,
                emb_dim=2,
            )
            dumper._end_step(5)
            dumper.close()

        self.assertEqual(num_rows, 10)
        # Quantized only ONCE for the single cached zero row across 4 chunks.
        self.assertEqual(quant_mock.call_count, 1)
        self.assertEqual([chunk.num_rows for chunk in sink_a.chunks], [3, 3, 3, 1])
        for chunk_a, chunk_b in zip(sink_a.chunks, sink_b.chunks):
            self.assertIs(chunk_a.embeddings, chunk_b.embeddings)
            self.assertTrue(chunk_a.embeddings.flags["C_CONTIGUOUS"])
        expected = distributed_quantize_embeddings(
            np.zeros((10, 2), dtype=np.float32),
            2,
            "user_id",
            DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS[0],
        )
        table = sink_a.to_parquet_table()
        self.assertEqual(table["key_id"].to_pylist(), list(range(10)))
        np.testing.assert_array_equal(
            np.asarray(table["embedding"].to_pylist(), dtype=np.uint8), expected
        )

    def test_clear_discards_retained_evicted_keys(self):
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._dump_evicted_tombstones = True
        tracker = SimpleNamespace(clear=mock.MagicMock())
        dumper._tracker = tracker
        dynamic_module = SimpleNamespace(
            table_names=["dyn_a", "dyn_b"],
            pop_evicted_keys=mock.MagicMock(return_value={}),
        )
        old_module = SimpleNamespace(table_names=["old_table"])
        with mock.patch.object(
            dumper,
            "_collect_dynamic_modules",
            return_value={
                "model.ec.embeddings.dyn_a": dynamic_module,
                "model.ec.embeddings.dyn_b": dynamic_module,
                "model.ec.embeddings.old_table": old_module,
            },
        ):
            dumper.clear()

        tracker.clear.assert_called_once_with(_CONSUMER)
        # One module hosts several tables; pop() drains them all, once.
        dynamic_module.pop_evicted_keys.assert_called_once_with()

    def test_clear_without_tombstones_keeps_eviction_buffer(self):
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._dump_evicted_tombstones = False
        dumper._tracker = SimpleNamespace(clear=mock.MagicMock())
        dynamic_module = SimpleNamespace(
            table_names=["dyn_table"],
            pop_evicted_keys=mock.MagicMock(return_value={}),
        )
        with mock.patch.object(
            dumper,
            "_collect_dynamic_modules",
            return_value={"model.ec.embeddings.dyn_table": dynamic_module},
        ):
            dumper.clear()

        dumper._tracker.clear.assert_called_once_with(_CONSUMER)
        dynamic_module.pop_evicted_keys.assert_not_called()


class DynamicembTombstoneEvalInitializerTest(unittest.TestCase):
    def setUp(self):
        set_auto_retain_evicted_keys(False)
        self.addCleanup(set_auto_retain_evicted_keys, False)

    def _cfg(self, **init_kwargs):
        cfg = feature_pb2.DynamicEmbedding(max_capacity=1024)
        if init_kwargs:
            cfg.eval_initializer_args.CopyFrom(
                feature_pb2.DynamicEmbInitializerArgs(**init_kwargs)
            )
        return cfg

    def test_unset_eval_initializer_is_allowed(self):
        set_auto_retain_evicted_keys(True)
        _validate_eval_initializer_for_tombstones(self._cfg(), "dyn_table")

    def test_constant_zero_eval_initializer_is_allowed(self):
        set_auto_retain_evicted_keys(True)
        _validate_eval_initializer_for_tombstones(
            self._cfg(mode="CONSTANT"), "dyn_table"
        )
        _validate_eval_initializer_for_tombstones(
            self._cfg(mode="CONSTANT", value=0.0), "dyn_table"
        )

    def test_nonzero_constant_eval_initializer_rejected(self):
        set_auto_retain_evicted_keys(True)
        with self.assertRaisesRegex(ValueError, "dyn_table"):
            _validate_eval_initializer_for_tombstones(
                self._cfg(mode="CONSTANT", value=0.5), "dyn_table"
            )

    def test_nonconstant_eval_initializer_rejected(self):
        set_auto_retain_evicted_keys(True)
        with self.assertRaisesRegex(ValueError, "mode=NORMAL"):
            _validate_eval_initializer_for_tombstones(
                self._cfg(mode="NORMAL"), "dyn_table"
            )

    def test_validation_inactive_when_tombstones_off(self):
        _validate_eval_initializer_for_tombstones(
            self._cfg(mode="CONSTANT", value=0.5), "dyn_table"
        )


@unittest.skipUnless(
    has_dynamicemb and _HAS_EVICTED_ITEM_MODE,
    "dynamicemb without EvictedItemMode is not installed; skipping.",
)
@mark_ci_scope("gpu")
class DynamicembUtilAutoRetainTest(unittest.TestCase):
    def setUp(self):
        set_auto_retain_evicted_keys(False)
        self.addCleanup(set_auto_retain_evicted_keys, False)
        self.dynamicemb_cfg = feature_pb2.DynamicEmbedding(max_capacity=1024)
        self.emb_config = EmbeddingBagConfig(
            name="dyn_table",
            num_embeddings=1024,
            embedding_dim=8,
            feature_names=["user_id"],
        )

    def test_auto_retain_arms_evicted_item_mode(self):
        set_auto_retain_evicted_keys(True)

        constraints = build_dynamicemb_constraints(self.dynamicemb_cfg, self.emb_config)

        self.assertEqual(
            constraints.dynamicemb_options.evicted_item_mode,
            EvictedItemMode.RETAIN_KEY,
        )

    def test_auto_retain_off_keeps_discard_mode(self):
        constraints = build_dynamicemb_constraints(self.dynamicemb_cfg, self.emb_config)

        self.assertEqual(
            constraints.dynamicemb_options.evicted_item_mode,
            EvictedItemMode.DISCARD,
        )

    def test_auto_retain_rejects_nonzero_eval_initializer(self):
        set_auto_retain_evicted_keys(True)
        self.dynamicemb_cfg.eval_initializer_args.CopyFrom(
            feature_pb2.DynamicEmbInitializerArgs(mode="CONSTANT", value=0.5)
        )

        with self.assertRaisesRegex(ValueError, "dump_evicted_tombstones"):
            build_dynamicemb_constraints(self.dynamicemb_cfg, self.emb_config)


@ci_resources(slots=2)
class DeltaEmbeddingDumpShardedIntegrationTest(MultiProcessTestBase):
    def __init__(self, methodName="runTest") -> None:
        super().__init__(methodName)
        self.world_size = 2

    @unittest.skipIf(torch.cuda.device_count() < 2, "test requires 2+ GPUs")
    @mark_ci_scope("gpu")
    def test_row_wise_sharded_dump_writes_global_key_ids(self):
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch.dict(
                os.environ,
                {
                    "NCCL_DEBUG": "WARN",
                    "FORCED_NCCL_DEBUG": "WARN",
                    "NCCL_DEBUG_SUBSYS": "",
                },
            ),
        ):
            self._run_multi_process_test(
                callable=_run_sharded_delta_embedding_dump,
                world_size=self.world_size,
                output_dir=tmp_dir,
            )
            for rank in range(self.world_size):
                self.assertTrue(
                    os.path.exists(
                        os.path.join(
                            tmp_dir,
                            "step_50",
                            f"delta_step_50_rank_{rank}_of_{self.world_size}.parquet",
                        )
                    )
                )

    @unittest.skipIf(torch.cuda.device_count() < 2, "test requires 2+ GPUs")
    @mark_ci_scope("gpu")
    def test_zch_sharded_dump_writes_raw_ids(self):
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch.dict(
                os.environ,
                {
                    "NCCL_DEBUG": "WARN",
                    "FORCED_NCCL_DEBUG": "WARN",
                    "NCCL_DEBUG_SUBSYS": "",
                },
            ),
        ):
            self._run_multi_process_test(
                callable=_run_zch_delta_embedding_dump,
                world_size=self.world_size,
                output_dir=tmp_dir,
            )
            for rank in range(self.world_size):
                self.assertTrue(
                    os.path.exists(
                        os.path.join(
                            tmp_dir,
                            "step_50",
                            f"delta_step_50_rank_{rank}_of_{self.world_size}.parquet",
                        )
                    )
                )

    @unittest.skipIf(torch.cuda.device_count() < 1, "test requires a GPU")
    @mark_ci_scope("gpu")
    def test_zch_lifecycle_dump_publishes_admitted_and_evicted_ids(self):
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch.dict(
                os.environ,
                {
                    "NCCL_DEBUG": "WARN",
                    "FORCED_NCCL_DEBUG": "WARN",
                    "NCCL_DEBUG_SUBSYS": "",
                },
            ),
        ):
            self._run_multi_process_test(
                callable=_run_zch_lifecycle_delta_embedding_dump,
                world_size=1,
                output_dir=tmp_dir,
            )

    @unittest.skipIf(torch.cuda.device_count() < 1, "test requires a GPU")
    @mark_ci_scope("gpu")
    def test_shared_table_name_tracks_ec_and_ebc_fqns_independently(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            self._run_multi_process_test(
                callable=_run_shared_table_fqn_delta_embedding_dump,
                world_size=1,
                output_dir=tmp_dir,
            )

    @unittest.skipIf(torch.cuda.device_count() < 2, "test requires 2+ GPUs")
    @mark_ci_scope("gpu")
    def test_shared_feature_tw_tables_dump_under_hosting_ranks(self):
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch.dict(
                os.environ,
                {
                    "NCCL_DEBUG": "WARN",
                    "FORCED_NCCL_DEBUG": "WARN",
                    "NCCL_DEBUG_SUBSYS": "",
                },
            ),
        ):
            self._run_multi_process_test(
                callable=_run_shared_feature_delta_embedding_dump,
                world_size=self.world_size,
                output_dir=tmp_dir,
            )

    @unittest.skipIf(torch.cuda.device_count() < 1, "test requires a GPU")
    @mark_ci_scope("gpu")
    def test_shared_feature_tables_dump_from_one_lookup_module(self):
        tmp_dir = make_test_dir(prefix="tzrec_delta_shared_feature_")
        self.addCleanup(shutil.rmtree, tmp_dir)
        self._run_multi_process_test(
            callable=_run_shared_feature_delta_embedding_dump,
            world_size=1,
            output_dir=tmp_dir,
            sharding_type=ShardingType.ROW_WISE.value,
        )


@ci_resources(slots=2)
class DeltaEmbeddingDumpDynamicembIntegrationTest(unittest.TestCase):
    """End-to-end multi-process delta dump over a sharded dynamicemb model.

    Runs the real tzrec train pipeline (torchrun, row-wise sharded dynamicemb
    tables) with delta dump enabled, so the dynamic lookup path
    (cache-first read-only lookup) is exercised under genuine multi-rank
    sharding rather than a single-process fake table.
    """

    def setUp(self):
        self.success = False
        self.test_dir = make_test_dir(prefix="tzrec_delta_dyn_")

    def tearDown(self):
        if self.success and os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    @unittest.skipIf(
        gpu_unavailable[0] or not has_dynamicemb,
        "dynamicemb or GPU not available.",
    )
    @mark_ci_scope("gpu")
    def test_dynamicemb_multi_gpu_delta_dump_writes_uniform_shards(self):
        world_size = int(os.getenv("TEST_NPROC_PER_NODE", "2"))
        config_path = "tzrec/tests/configs/multi_tower_din_fg_dynamicemb_mock.config"
        # Prepare mock data against the config's original (large) id space
        # before shrinking max_capacity: a dynamicemb feature's mock ids are
        # drawn from [0, num_embeddings) and num_embeddings == max_capacity,
        # so data generated after the shrink could never overflow the tables.
        prepared_config = test_utils.load_config_for_test(
            config_path, self.test_dir, user_id="user_id", item_id="item_id"
        )
        pipeline_config = config_util.load_pipeline_config(config_path)
        pipeline_config.train_input_path = prepared_config.train_input_path
        pipeline_config.eval_input_path = prepared_config.eval_input_path
        pipeline_config.data_config.num_workers = 2
        # Admit every id immediately so the find() lookup returns embeddings
        # for the touched ids (default frequency admission would hide them),
        # and shrink the dynamic tables far below the prepared id space so
        # they overflow and evict keys deterministically.
        for feature_config in pipeline_config.feature_configs:
            feature_type = feature_config.WhichOneof("feature")
            if feature_type is None:
                continue
            feature = getattr(feature_config, feature_type)
            if "dynamicemb" not in feature.DESCRIPTOR.fields_by_name:
                continue
            if feature.HasField("dynamicemb"):
                admission = feature.dynamicemb.WhichOneof("admission_strategy")
                if admission is not None:
                    feature.dynamicemb.ClearField(admission)
                feature.dynamicemb.max_capacity = 1024

        dump_dir = os.path.abspath(os.path.join(self.test_dir, "delta_dump"))
        dump_cfg = pipeline_config.train_config.delta_embedding_dump_config
        dump_cfg.paired_dump_interval_steps = 1
        dump_cfg.output_dir = dump_dir
        dump_cfg.file_prefix = "delta_embedding"
        new_config_path = os.path.join(self.test_dir, "new_pipeline.config")
        config_util.save_message(pipeline_config, new_config_path)

        self.success = test_utils.test_train_eval(
            new_config_path,
            self.test_dir,
            user_id="user_id",
            item_id="item_id",
        )
        self.assertTrue(self.success)

        step_dirs = sorted(glob.glob(os.path.join(dump_dir, "step_*")))
        self.assertTrue(step_dirs, f"no delta dump produced under {dump_dir}")

        dumped_real_rows = False
        dumped_tombstone_rows = False
        for step_dir in step_dirs:
            shards = sorted(glob.glob(os.path.join(step_dir, "*.parquet")))
            # Every rank writes a shard even with no delta, so each step dir
            # holds exactly world_size shards (no ragged shard set).
            self.assertEqual(
                len(shards),
                world_size,
                f"{step_dir} has {len(shards)} shards, expected {world_size}",
            )
            for shard in shards:
                table = pq.read_table(shard)
                self.assertEqual(table.schema, _DELTA_DUMP_SCHEMA)
                if table.num_rows == 0:
                    continue
                self.assertEqual(set(table["world_size"].to_pylist()), {world_size})
                table_fqns = table["table_fqn"].to_pylist()
                key_ids = table["key_id"].to_pylist()
                sources = table["source"].to_pylist()
                embeddings = table["embedding"].to_pylist()
                self.assertLessEqual(
                    set(sources), {"model_delta_tracker", "dynamicemb_evicted"}
                )
                # dynamic lookup must return a real embedding vector per id.
                self.assertTrue(all(len(emb) > 0 for emb in embeddings))
                real_keys = {
                    (fqn, key)
                    for fqn, key, source in zip(table_fqns, key_ids, sources)
                    if source == "model_delta_tracker"
                }
                if real_keys:
                    dumped_real_rows = True
                for fqn, key, source, emb in zip(
                    table_fqns, key_ids, sources, embeddings
                ):
                    if source != "dynamicemb_evicted":
                        continue
                    dumped_tombstone_rows = True
                    # A tombstone is an all-zero row for a key this dump did
                    # not also publish as a real row (reinserted keys win).
                    self.assertEqual(emb, [0.0] * len(emb))
                    self.assertNotIn((fqn, key), real_keys)

        # If no rank ever dumped a real row, the cache-first lookup path was
        # not actually exercised and the test would be vacuous.
        self.assertTrue(
            dumped_real_rows,
            "no dynamic delta rows dumped; cache-first lookup path not exercised",
        )
        # The shrunken max_capacity forces evictions during training; they
        # must reach the shards as tombstones or the pop_evicted_keys drain
        # was never exercised. Old dynamicemb builds lack pop_evicted_keys
        # and degrade to a warning, so only assert where it exists.
        if _dynamicemb_pop_evicted_keys_supported():
            self.assertTrue(
                dumped_tombstone_rows,
                "no evicted-key tombstones dumped; pop_evicted_keys path not exercised",
            )


@ci_resources(slots=2)
class DeltaEmbeddingDumpZchIntegrationTest(unittest.TestCase):
    """End-to-end multi-process delta dump over a sharded ZCH model.

    Runs the real tzrec train pipeline (torchrun, row-wise sharded ZCH
    tables) with delta dump enabled, so the ZCH raw-id tracking path (the
    wrapper-input recording and the admit/evict event hooks) is exercised
    under genuine multi-rank sharding.
    """

    def setUp(self):
        self.success = False
        self.test_dir = make_test_dir(prefix="tzrec_delta_zch_")

    def tearDown(self):
        if self.success and os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    @unittest.skipIf(*gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_zch_multi_gpu_delta_dump_writes_raw_ids(self):
        world_size = int(os.getenv("TEST_NPROC_PER_NODE", "2"))
        pipeline_config = config_util.load_pipeline_config(
            "tzrec/tests/configs/multi_tower_din_zch_fg_mock.config"
        )
        dump_dir = os.path.abspath(os.path.join(self.test_dir, "delta_dump"))
        dump_cfg = pipeline_config.train_config.delta_embedding_dump_config
        dump_cfg.paired_dump_interval_steps = 1
        dump_cfg.output_dir = dump_dir
        dump_cfg.file_prefix = "delta_embedding"
        new_config_path = os.path.join(self.test_dir, "new_pipeline.config")
        config_util.save_message(pipeline_config, new_config_path)

        self.success = test_utils.test_train_eval(
            new_config_path,
            self.test_dir,
            user_id="user_id",
            item_id="item_id",
        )
        self.assertTrue(self.success)

        # FG_DAG mode hashes raw ids through a 2^63-1 bucket before ZCH
        # admission, so the dump's key_ids are FG-hashed values far larger
        # than any per-table zch_size; a remapped local row (the wrong key)
        # would fall in [0, zch_size), so key_id >= zch_size proves the dump
        # published the raw id, not a remapped row.
        zch_sizes: Dict[str, int] = {}
        for fc in pipeline_config.feature_configs:
            if fc.HasField("id_feature") and fc.id_feature.HasField("zch"):
                zch_sizes[fc.id_feature.feature_name] = fc.id_feature.zch.zch_size

        step_dirs = sorted(glob.glob(os.path.join(dump_dir, "step_*")))
        self.assertTrue(step_dirs, f"no delta dump produced under {dump_dir}")

        dumped_zch_rows = False
        for step_dir in step_dirs:
            shards = sorted(glob.glob(os.path.join(step_dir, "*.parquet")))
            self.assertEqual(
                len(shards),
                world_size,
                f"{step_dir} has {len(shards)} shards, expected {world_size}",
            )
            for shard in shards:
                table = pq.read_table(shard)
                self.assertEqual(table.schema, _DELTA_DUMP_SCHEMA)
                for feature_name, key_id, emb in zip(
                    table["feature_name"].to_pylist(),
                    table["key_id"].to_pylist(),
                    table["embedding"].to_pylist(),
                ):
                    if feature_name not in ("user_id", "item_id"):
                        continue
                    dumped_zch_rows = True
                    self.assertEqual(len(emb), 16)
                    self.assertGreaterEqual(key_id, 0)
                    self.assertGreaterEqual(
                        key_id,
                        zch_sizes.get(feature_name, 0),
                        f"key_id {key_id} for {feature_name} is within the "
                        f"remapped row range [0, {zch_sizes.get(feature_name, 0)});"
                        " expected a raw FG-hashed id.",
                    )

        self.assertTrue(
            dumped_zch_rows,
            "no ZCH delta rows dumped; the ZCH lookup path was not exercised",
        )


class DeltaEmbeddingDumperAsyncTest(unittest.TestCase):
    """Focused tests for unified async worker, backpressure, and failure semantics."""

    def setUp(self):
        self._test_dir = make_test_dir("delta_async_")
        self.addCleanup(shutil.rmtree, self._test_dir, True)
        self._cred_patch = mock.patch.object(
            FeatureStoreWriter,
            "_create_credentials_client",
            return_value=_FakeCredentialsClient(),
        )
        self._cred_patch.start()
        self.addCleanup(self._cred_patch.stop)

    @staticmethod
    def _build_static_dumper(
        tmp_dir: str,
        *,
        emb_dim: int = 4,
        quant_type: int = DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_NONE,
        feature_store_config: FeatureStoreConfig | None = None,
        retain_local_dump: bool = False,
        max_inflight_bytes: int = _DEFAULT_MAX_INFLIGHT_BYTES,
        max_pending_steps: int | None = None,
        shutdown_timeout_secs: int | None = None,
        rocksdb: object = None,
        sinks: List[DeltaChunkSink] | None = None,
        view: _FakeView | None = None,
        rank: int = 0,
        world_size: int = 1,
    ) -> tuple[DeltaEmbeddingDumper, Dict[str, _TableWeight]]:
        fqn = "model.ebc.embedding_bags.user_emb"
        module = torch.nn.Module()
        module._table_name_to_config = {
            "user_emb": EmbeddingBagConfig(
                name="user_emb",
                num_embeddings=64,
                embedding_dim=emb_dim,
                feature_names=["user_id"],
            )
        }
        module._lookups = []
        module.module_sharding_plan = {}
        tracker = mock.MagicMock()
        tracker.tracked_modules = {"model.ebc": module}
        tracker.zch_modules = {}
        tracker.fqn_to_feature_names = {fqn: ["user_id"]}

        cfg = DeltaEmbeddingDumpConfig(
            paired_dump_interval_steps=1,
            output_dir=tmp_dir,
            file_prefix="delta",
            quant_type=quant_type,
            retain_local_dump=retain_local_dump,
        )
        if max_pending_steps is not None:
            cfg.max_pending_steps = max_pending_steps
        if shutdown_timeout_secs is not None:
            cfg.shutdown_timeout_secs = shutdown_timeout_secs
        if feature_store_config is not None:
            cfg.feature_store_config.CopyFrom(feature_store_config)

        with (
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.ModelDeltaTracker",
                return_value=tracker,
            ),
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump._embedding_table_fqn",
                side_effect=lambda mod_fqn, _mod, t_name: (
                    f"{mod_fqn}.embedding_bags.{t_name}"
                ),
            ),
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump._distributed_rank_world_size",
                return_value=(rank, world_size),
            ),
        ):
            dumper = DeltaEmbeddingDumper(
                torch.nn.Module(),
                cfg,
                tmp_dir,
                torch.device("cuda"),
                rocksdb=rocksdb,
                max_inflight_bytes=max_inflight_bytes,
            )
        if sinks is not None:
            dumper._sinks = list(sinks)
            dumper._feature_store_sink = None
        if dumper._feature_store_sink is not None and view is not None:
            factory = _FakeClientFactory(view)
            dumper._feature_store_sink._writer._create_client = lambda *a, **k: (
                factory()
            )
        weight = torch.arange(64 * emb_dim, dtype=torch.float32).reshape(64, emb_dim)
        table_weights = {
            fqn: _TableWeight(
                tensor=weight,
                shard_info=_TableShardInfo(
                    row_offset=0,
                    local_rows=64,
                    global_rows=64,
                    local_cols=emb_dim,
                    global_cols=emb_dim,
                ),
            )
        }
        return dumper, table_weights

    def test_parquet_only_async_multistep_fifo_and_drain(self):
        dumper, table_weights = self._build_static_dumper(self._test_dir, emb_dim=4)
        parquet_sink = dumper._sinks[0]
        self.assertIsInstance(parquet_sink, ParquetDeltaSink)
        fqn = "model.ebc.embedding_bags.user_emb"
        dumper._tracker.get_unique.side_effect = [
            {fqn: SimpleNamespace(ids=torch.tensor([1, 2], dtype=torch.int64))},
            {fqn: SimpleNamespace(ids=torch.tensor([3], dtype=torch.int64))},
            {},
        ]
        dumper.start()
        with (
            mock.patch.object(
                dumper, "_collect_table_weights", return_value=table_weights
            ),
            mock.patch.object(dumper, "_collect_dynamic_modules", return_value={}),
        ):
            self.assertIsNone(dumper.dump(1))
            self.assertIsNone(dumper.dump(2))
            self.assertIsNone(dumper.dump(3))
        dumper.close()

        self.assertEqual(dumper._inflight_bytes, 0)
        self.assertEqual(dumper._inflight_steps, 0)
        self.assertIsNone(dumper.completed_upload_state())
        self.assertEqual(
            pq.read_table(parquet_sink.output_path(1))["key_id"].to_pylist(), [1, 2]
        )
        self.assertEqual(
            pq.read_table(parquet_sink.output_path(2))["key_id"].to_pylist(), [3]
        )
        # Single-rank empty step skips file creation.
        self.assertFalse(os.path.exists(parquet_sink.output_path(3)))

    def test_dual_write_int8_quantizes_once_and_commits_watermark(self):
        view = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8)
        fs_cfg = _feature_store_config(upload_batch_size=10)
        dumper, table_weights = self._build_static_dumper(
            self._test_dir,
            emb_dim=4,
            quant_type=DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8,
            feature_store_config=fs_cfg,
            retain_local_dump=True,
            view=view,
        )
        parquet_sink = dumper._sinks[0]
        fqn = "model.ebc.embedding_bags.user_emb"
        dumper._tracker.get_unique.side_effect = [
            {fqn: SimpleNamespace(ids=torch.tensor([1, 2], dtype=torch.int64))},
            {},
        ]
        dumper.start()
        with (
            mock.patch.object(
                dumper, "_collect_table_weights", return_value=table_weights
            ),
            mock.patch.object(dumper, "_collect_dynamic_modules", return_value={}),
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.distributed_quantize_embeddings",
                wraps=distributed_quantize_embeddings,
            ) as quant_mock,
        ):
            dumper.dump(10)
            dumper.dump(20)
            dumper.close()

        # Single shared worker quantizes once for both Parquet and FeatureStore.
        self.assertEqual(quant_mock.call_count, 1)
        self.assertEqual(dumper._inflight_bytes, 0)
        parquet_table = pq.read_table(parquet_sink.output_path(10))
        self.assertEqual(parquet_table.schema, _DELTA_DUMP_QUANT_SCHEMA)
        fs_rows = view.calls[0]["data"]
        np.testing.assert_array_equal(
            np.asarray(parquet_table["embedding"].to_pylist(), dtype=np.uint8),
            np.asarray([r["embedding"] for r in fs_rows], dtype=np.uint8),
        )
        # Empty step 20 advances watermark while preserving step 10 probes.
        step, probes = dumper.completed_upload_state()
        self.assertEqual(step, 20)
        self.assertEqual(len(probes), 2)
        self.assertEqual(probes[0]["encoding"], "int8")
        self.assertEqual(view.closed, [True])

    def test_parquet_only_background_error_propagates_to_trainer(self):
        dumper, table_weights = self._build_static_dumper(self._test_dir, emb_dim=4)
        parquet_sink = dumper._sinks[0]
        fqn = "model.ebc.embedding_bags.user_emb"
        dumper._tracker.get_unique.return_value = {
            fqn: SimpleNamespace(ids=torch.tensor([1], dtype=torch.int64))
        }
        dumper.start()
        sync_fn = "fdatasync" if hasattr(os, "fdatasync") else "fsync"
        with (
            mock.patch.object(
                dumper, "_collect_table_weights", return_value=table_weights
            ),
            mock.patch.object(dumper, "_collect_dynamic_modules", return_value={}),
            mock.patch.object(os, sync_fn, side_effect=OSError("disk full")),
        ):
            dumper.dump(1)
            dumper._worker.join(timeout=5.0)

        with self.assertRaisesRegex(OSError, "disk full"):
            dumper.maybe_dump(2)
        with self.assertRaisesRegex(OSError, "disk full"):
            dumper.final_dump(2)
        with self.assertRaisesRegex(OSError, "disk full"):
            dumper.close(raise_on_error=True)
        self.assertFalse(os.path.exists(parquet_sink.output_path(1)))
        self.assertEqual(dumper._inflight_bytes, 0)

    def test_dual_write_parquet_end_step_error_does_not_advance_watermark(self):
        view = _FakeView()
        fs_cfg = _feature_store_config(upload_batch_size=10)
        dumper, table_weights = self._build_static_dumper(
            self._test_dir,
            emb_dim=4,
            feature_store_config=fs_cfg,
            retain_local_dump=True,
            view=view,
        )
        fqn = "model.ebc.embedding_bags.user_emb"
        dumper._tracker.get_unique.return_value = {
            fqn: SimpleNamespace(ids=torch.tensor([1], dtype=torch.int64))
        }
        dumper.start()
        sync_fn = "fdatasync" if hasattr(os, "fdatasync") else "fsync"
        with (
            mock.patch.object(
                dumper, "_collect_table_weights", return_value=table_weights
            ),
            mock.patch.object(dumper, "_collect_dynamic_modules", return_value={}),
            mock.patch.object(os, sync_fn, side_effect=OSError("sync failed")),
        ):
            dumper.dump(1)
            dumper._worker.join(timeout=5.0)
        # Watermark stays at 0 because local Parquet failed in end_step.
        self.assertEqual(dumper.completed_upload_state(), (0, []))
        with self.assertRaisesRegex(OSError, "sync failed"):
            dumper.close()

    def test_incomplete_step_producer_failure_aborts_active_worker_step(self):
        dumper, _ = self._build_static_dumper(self._test_dir, emb_dim=4)
        chunk1_written = threading.Event()
        real_parquet = dumper._sinks[0]
        orig_write = real_parquet.write_chunk

        def signaling_write(chunk):
            orig_write(chunk)
            chunk1_written.set()

        real_parquet.write_chunk = signaling_write
        dumper.start()

        def partial_append(**kwargs):
            dumper._enqueue_table_chunk(
                global_step=kwargs["global_step"],
                feature_name="user_id",
                table_fqn="model.ebc.user_emb",
                key_ids=torch.tensor([1], dtype=torch.int64),
                embeddings=torch.tensor([[1.0, 2.0]], dtype=torch.float32),
                source="model_delta_tracker",
            )
            self.assertTrue(chunk1_written.wait(timeout=5.0))
            raise RuntimeError("table 2 lookup boom")

        with (
            mock.patch.object(dumper, "_collect_table_weights", return_value={}),
            mock.patch.object(dumper, "_collect_dynamic_modules", return_value={}),
            mock.patch.object(
                dumper, "_append_model_delta_rows", side_effect=partial_append
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "table 2 lookup boom"):
                dumper.dump(5)

        dumper._worker.join(timeout=5.0)
        self.assertFalse(dumper._worker.is_alive())
        # Temp file was aborted and removed; no committed parquet exists.
        self.assertEqual(os.listdir(self._test_dir), [])
        self.assertEqual(dumper._inflight_bytes, 0)
        # Terminal failure rejects subsequent dumps with the original error.
        with self.assertRaisesRegex(RuntimeError, "table 2 lookup boom"):
            dumper.dump(6)
        dumper.close(raise_on_error=False, drain=False)

    def test_backpressure_exact_fp32_accounting_active_chunk_oversized_and_wakeup(self):
        # One chunk of 4 rows x 4 float32 = 4*8 + 4*16 = 96 bytes (FP32).
        # Under INT8, quantized payload would be 4*8 + 4*8 = 64 bytes, so budget
        # accounting must still release the original 96 bytes!
        chunk_nbytes = 4 * 8 + 4 * 16
        sink_entered = threading.Event()
        sink_release = threading.Event()
        fail_sink = threading.Event()
        observed_inflight_during_sink: List[int] = []

        class _GatedSink(DeltaChunkSink):
            def begin_step(self, global_step: int) -> None:
                del global_step

            def write_chunk(self, chunk: DeltaChunk) -> None:
                del chunk
                with dumper._condition:
                    observed_inflight_during_sink.append(dumper._inflight_bytes)
                sink_entered.set()
                sink_release.wait(timeout=5.0)
                if fail_sink.is_set():
                    raise RuntimeError("worker sink failed")

            def end_step(self) -> None:
                pass

            def abort_step(self) -> None:
                pass

        dumper, _ = self._build_static_dumper(
            self._test_dir,
            emb_dim=4,
            quant_type=DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8,
            max_inflight_bytes=chunk_nbytes,
            sinks=[_GatedSink()],
        )
        dumper.start()
        dumper._begin_step(1)

        # Oversized chunk (192 > 96) is admitted when inflight_bytes == 0.
        big_keys = np.arange(8, dtype=np.int64)
        big_emb = np.ones((8, 4), dtype=np.float32)
        big_chunk = DeltaChunk(
            feature_name="user_id",
            table_fqn="model.ebc.user_emb",
            source="model_delta_tracker",
            key_ids=big_keys,
            embeddings=big_emb,
        )
        dumper._enqueue_chunk(1, big_chunk)
        self.assertTrue(sink_entered.wait(timeout=5.0))
        # Active chunk inside sink still occupies its original FP32 byte budget.
        self.assertEqual(observed_inflight_during_sink, [big_chunk.nbytes])

        # Second chunk blocks because active chunk occupies budget > max.
        small_chunk = DeltaChunk(
            feature_name="user_id",
            table_fqn="model.ebc.user_emb",
            source="model_delta_tracker",
            key_ids=np.arange(4, dtype=np.int64),
            embeddings=np.ones((4, 4), dtype=np.float32),
        )
        enqueue_error: List[BaseException] = []
        producer_done = threading.Event()
        producer_waiting = threading.Event()
        wait_calls: List[tuple] = []
        orig_wait = dumper._condition.wait

        def recording_wait(*args, **kwargs):
            wait_calls.append((args, kwargs))
            producer_waiting.set()
            return orig_wait(*args, **kwargs)

        def blocked_enqueue():
            try:
                dumper._enqueue_chunk(1, small_chunk)
            except BaseException as exc:
                enqueue_error.append(exc)
            finally:
                producer_done.set()

        with mock.patch.object(dumper._condition, "wait", side_effect=recording_wait):
            t = threading.Thread(target=blocked_enqueue)
            t.start()
            self.assertTrue(producer_waiting.wait(timeout=5.0))
            # Acquiring the lock after recording_wait proves the producer has
            # entered orig_wait() and released the condition lock.
            with dumper._condition:
                self.assertFalse(producer_done.is_set())

            # Failing the worker wakes the blocked producer with the worker error.
            fail_sink.set()
            sink_release.set()
            self.assertTrue(producer_done.wait(timeout=5.0))
            t.join(timeout=5.0)
            dumper._worker.join(timeout=5.0)

        self.assertEqual(wait_calls, [((), {})])
        self.assertEqual(len(enqueue_error), 1)
        self.assertIsInstance(enqueue_error[0], RuntimeError)
        self.assertIn("worker sink failed", str(enqueue_error[0]))
        self.assertEqual(dumper._inflight_bytes, 0)
        dumper.close(raise_on_error=False, drain=False)

    def test_close_timeout_cancels_worker_and_raises(self):
        entered = threading.Event()
        release = threading.Event()

        class _SlowSink(DeltaChunkSink):
            def begin_step(self, global_step: int) -> None:
                del global_step

            def write_chunk(self, chunk: DeltaChunk) -> None:
                del chunk
                entered.set()
                release.wait(timeout=5.0)

            def end_step(self) -> None:
                pass

            def abort_step(self) -> None:
                pass

        dumper, _ = self._build_static_dumper(
            self._test_dir,
            sinks=[_SlowSink()],
        )
        dumper.start()
        dumper._begin_step(1)
        dumper._enqueue_chunk(
            1,
            DeltaChunk(
                feature_name="u",
                table_fqn="t",
                source="model_delta_tracker",
                key_ids=np.array([1], dtype=np.int64),
                embeddings=np.ones((1, 2), dtype=np.float32),
            ),
        )
        dumper._end_step(1)
        self.assertTrue(entered.wait(timeout=5.0))
        dumper._shutdown_timeout_secs = 0.05
        try:
            with self.assertRaisesRegex(TimeoutError, "shutdown timeout"):
                dumper.close(raise_on_error=True, drain=True)
            self.assertTrue(dumper._cancel_event.is_set())
        finally:
            release.set()
            dumper._worker.join(timeout=5.0)

    def test_stable_cpu_snapshot_isolates_oversized_backing_storage(self):
        dumper, _ = self._build_static_dumper(self._test_dir)
        sink = _drain_stub_chunks(dumper, step=1)
        backing_keys = torch.arange(1000, dtype=torch.int64)
        backing_emb = torch.arange(2000, dtype=torch.float32).reshape(1000, 2)
        key_slice = backing_keys[:2]
        emb_slice = backing_emb[:2]
        dumper._enqueue_table_chunk(
            global_step=1,
            feature_name="u",
            table_fqn="t",
            key_ids=key_slice,
            embeddings=emb_slice,
            source="model_delta_tracker",
        )
        # Mutating the original backing tensors must not affect the queued chunk.
        backing_keys[:2] = 999
        backing_emb[:2] = -1.0
        dumper._end_step(1)
        dumper.close()
        self.assertEqual(sink.chunks[0].key_ids.tolist(), [0, 1])
        self.assertEqual(sink.chunks[0].embeddings.tolist(), [[0.0, 1.0], [2.0, 3.0]])

    def test_large_tombstone_eviction_stress_int8(self):
        total_rows = 200_000
        emb_dim = 8
        expected_row = distributed_quantize_embeddings(
            np.zeros((1, emb_dim), dtype=np.float32),
            emb_dim,
            "user_id",
            DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS[0],
        )[0]
        seen_rows = 0

        class _CheckingSink(DeltaChunkSink):
            def begin_step(self, global_step: int) -> None:
                del global_step

            def write_chunk(self, chunk: DeltaChunk) -> None:
                nonlocal seen_rows
                self.assert_chunk(chunk)
                seen_rows += chunk.num_rows

            def assert_chunk(self, chunk: DeltaChunk) -> None:
                if chunk.embeddings.dtype != np.uint8:
                    raise AssertionError(chunk.embeddings.dtype)
                if not np.array_equal(chunk.embeddings[0], expected_row):
                    raise AssertionError("row mismatch")
                if not np.array_equal(chunk.embeddings[-1], expected_row):
                    raise AssertionError("last row mismatch")

            def end_step(self) -> None:
                pass

            def abort_step(self) -> None:
                pass

        dumper, _ = self._build_static_dumper(
            self._test_dir,
            emb_dim=emb_dim,
            quant_type=DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8,
            sinks=[_CheckingSink()],
        )
        dumper._tracker.fqn_to_feature_names = {"model.ebc.dyn": ["user_id"]}
        dumper.start()
        dumper._begin_step(1)
        with mock.patch(
            "tzrec.utils.online_learning.delta_embedding_dump.distributed_quantize_embeddings",
            wraps=distributed_quantize_embeddings,
        ) as quant_mock:
            num_rows = dumper._append_tombstone_chunks(
                global_step=1,
                fqn="model.ebc.dyn",
                tombstone_ids=torch.arange(total_rows, dtype=torch.int64),
                emb_dim=emb_dim,
            )
            dumper._end_step(1)
            dumper.close()
        self.assertEqual(num_rows, total_rows)
        self.assertEqual(seen_rows, total_rows)
        self.assertEqual(quant_mock.call_count, 1)
        self.assertEqual(dumper._inflight_bytes, 0)

    def test_rocksdb_io_phase_wraps_only_lookup_and_excludes_queue_submission(self):
        phases: List[str] = []
        lookup_phases: List[List[str]] = []
        enqueue_phases: List[List[str]] = []

        @contextmanager
        def io_phase(phase):
            phases.append(phase)
            try:
                yield
            finally:
                phases.pop()

        dumper, _ = self._build_static_dumper(
            self._test_dir,
            rocksdb=SimpleNamespace(io_phase=io_phase),
        )
        dumper._tracker.fqn_to_feature_names = {
            "model.ec.embeddings.dyn_table": ["user_id"]
        }
        sink = _drain_stub_chunks(dumper, step=5)
        orig_enqueue = dumper._enqueue_chunk

        def recording_enqueue(step, chunk):
            enqueue_phases.append(list(phases))
            orig_enqueue(step, chunk)

        dumper._enqueue_chunk = recording_enqueue

        # Module hosts dim=8 and dim=64 tables: alloc_dim=64 bounds chunk rows.
        dynamic_module = SimpleNamespace(
            table_names=["dyn_table", "wide_table"],
            _dynamicemb_options=[SimpleNamespace(dim=8), SimpleNamespace(dim=64)],
        )
        chunk_sizes: List[int] = []

        def fake_lookup(_module, batch_ids, _table_id):
            lookup_phases.append(list(phases))
            chunk_sizes.append(int(batch_ids.numel()))
            emb = torch.ones((batch_ids.numel(), 8), dtype=torch.float32)
            return [(batch_ids.cpu(), emb)], torch.empty(0, dtype=torch.int64)

        with (
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump.lookup_embeddings_for_publish",
                side_effect=fake_lookup,
            ),
            mock.patch(
                "tzrec.utils.online_learning.delta_embedding_dump._MAX_LOOKUP_CHUNK_BYTES",
                512,
            ),
        ):
            # alloc_dim=64 -> 256 B/row -> 512 // 256 = 2 rows/chunk (not 16 for dim=8).
            num_rows = dumper._append_dynamic_rows(
                global_step=5,
                fqn="model.ec.embeddings.dyn_table",
                dynamic_module=dynamic_module,
                tracker_ids=torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64),
                dump_evicted_tombstones=False,
            )
        dumper._end_step(5)
        dumper.close()

        self.assertEqual(num_rows, 5)
        self.assertEqual(chunk_sizes, [2, 2, 1])
        self.assertEqual(lookup_phases, [["publish_lookup"]] * 3)
        # Queue submission (and any backpressure wait) strictly outside io_phase.
        self.assertEqual(enqueue_phases, [[], [], []])
        self.assertEqual(phases, [])
        self.assertEqual(sum(c.num_rows for c in sink.chunks), 5)

    def test_feature_store_writer_close_error_surfaces_on_normal_drain(self):
        view = _FakeView(close_error=RuntimeError("sdk close failed"))
        fs_cfg = _feature_store_config(upload_batch_size=10)
        dumper, table_weights = self._build_static_dumper(
            self._test_dir,
            emb_dim=4,
            feature_store_config=fs_cfg,
            retain_local_dump=False,
            view=view,
        )
        fqn = "model.ebc.embedding_bags.user_emb"
        dumper._tracker.get_unique.return_value = {
            fqn: SimpleNamespace(ids=torch.tensor([1], dtype=torch.int64))
        }
        dumper.start()
        with (
            mock.patch.object(
                dumper, "_collect_table_weights", return_value=table_weights
            ),
            mock.patch.object(dumper, "_collect_dynamic_modules", return_value={}),
        ):
            dumper.dump(1)
        with self.assertRaisesRegex(FeatureStoreUploadError, "writer close failed"):
            dumper.close(raise_on_error=True, drain=True)

    def test_async_config_precedence_compatibility_and_modes(self):
        from google.protobuf import text_format

        from tzrec.utils.logging_util import logger as tzrec_logger

        def _make_dumper(cfg: DeltaEmbeddingDumpConfig) -> DeltaEmbeddingDumper:
            fqn = "model.ebc.embedding_bags.user_emb"
            module = torch.nn.Module()
            module._table_name_to_config = {
                "user_emb": EmbeddingBagConfig(
                    name="user_emb",
                    num_embeddings=64,
                    embedding_dim=4,
                    feature_names=["user_id"],
                )
            }
            module._lookups = []
            module.module_sharding_plan = {}
            tracker = mock.MagicMock()
            tracker.tracked_modules = {"model.ebc": module}
            tracker.zch_modules = {}
            tracker.fqn_to_feature_names = {fqn: ["user_id"]}
            with (
                mock.patch(
                    "tzrec.utils.online_learning.delta_embedding_dump.ModelDeltaTracker",
                    return_value=tracker,
                ),
                mock.patch(
                    "tzrec.utils.online_learning.delta_embedding_dump._embedding_table_fqn",
                    side_effect=lambda mod_fqn, _mod, t_name: (
                        f"{mod_fqn}.embedding_bags.{t_name}"
                    ),
                ),
            ):
                return DeltaEmbeddingDumper(
                    torch.nn.Module(),
                    cfg,
                    self._test_dir,
                    torch.device("cuda"),
                )

        # 1. Neither new nor legacy set -> proto defaults (32, 600).
        dumper_default = _make_dumper(
            DeltaEmbeddingDumpConfig(paired_dump_interval_steps=1)
        )
        self.assertEqual(dumper_default._max_pending_steps, 32)
        self.assertEqual(dumper_default._shutdown_timeout_secs, 600)
        self.assertFalse(hasattr(dumper_default, "_poll_interval_secs"))

        # 2. Parquet-only mode accepts new fields directly.
        dumper_parquet = _make_dumper(
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_steps=1,
                max_pending_steps=6,
                shutdown_timeout_secs=90,
            )
        )
        self.assertEqual(dumper_parquet._max_pending_steps, 6)
        self.assertEqual(dumper_parquet._shutdown_timeout_secs, 90)
        self.assertIsNone(dumper_parquet._feature_store_sink)

        # 3. Legacy FeatureStoreConfig fields alone take effect (including
        # loading a legacy textproto carrying all three old fields).
        legacy_cfg = DeltaEmbeddingDumpConfig()
        text_format.Parse(
            """
            paired_dump_interval_steps: 10
            feature_store_config {
                region: "cn-test"
                project_name: "project_a"
                feature_view_name: "shared_embeddings"
                version: "model_a@export_1"
                shutdown_timeout_secs: 120
                max_pending_steps: 14
                poll_interval_secs: 3
            }
            """,
            legacy_cfg,
        )
        dumper_legacy = _make_dumper(legacy_cfg)
        self.assertEqual(dumper_legacy._max_pending_steps, 14)
        self.assertEqual(dumper_legacy._shutdown_timeout_secs, 120)
        self.assertFalse(hasattr(dumper_legacy._feature_store_sink, "settings"))

        # 4. Both set (different values) -> new fields win and log concise info
        # without emitting deprecation warnings; same logic for FS-only & dual.
        for retain_local in (False, True):
            both_cfg = DeltaEmbeddingDumpConfig(
                paired_dump_interval_steps=10,
                retain_local_dump=retain_local,
                max_pending_steps=12,
                shutdown_timeout_secs=180,
                feature_store_config=_feature_store_config(
                    max_pending_steps=4,
                    shutdown_timeout_secs=30,
                ),
            )
            with (
                mock.patch.object(tzrec_logger, "info") as info_mock,
                mock.patch.object(tzrec_logger, "warning") as warn_mock,
            ):
                dumper_both = _make_dumper(both_cfg)
            self.assertEqual(dumper_both._max_pending_steps, 12)
            self.assertEqual(dumper_both._shutdown_timeout_secs, 180)
            warn_mock.assert_not_called()
            logged = [
                call.args[0] % call.args[1:]
                for call in info_mock.call_args_list
                if "Both delta_embedding_dump_config." in call.args[0]
            ]
            self.assertEqual(len(logged), 2)
            self.assertIn("max_pending_steps (12)", logged[0])
            self.assertIn("using 12", logged[0])
            self.assertIn("shutdown_timeout_secs (180)", logged[1])
            self.assertIn("using 180", logged[1])

        # 5. Explicit new value equal to proto default still overrides legacy.
        default_override_cfg = DeltaEmbeddingDumpConfig(
            paired_dump_interval_steps=10,
            max_pending_steps=32,
            shutdown_timeout_secs=600,
            feature_store_config=_feature_store_config(
                max_pending_steps=5,
                shutdown_timeout_secs=45,
            ),
        )
        dumper_override = _make_dumper(default_override_cfg)
        self.assertEqual(dumper_override._max_pending_steps, 32)
        self.assertEqual(dumper_override._shutdown_timeout_secs, 600)

        # 6. Each field resolves independently across new and legacy configs.
        mixed_cfg = DeltaEmbeddingDumpConfig(
            paired_dump_interval_steps=10,
            max_pending_steps=9,
            feature_store_config=_feature_store_config(shutdown_timeout_secs=75),
        )
        dumper_mixed = _make_dumper(mixed_cfg)
        self.assertEqual(dumper_mixed._max_pending_steps, 9)
        self.assertEqual(dumper_mixed._shutdown_timeout_secs, 75)

        # 7. Invalid effective values raise with the exact active config field,
        # while a valid new override suppresses an invalid legacy value.
        with self.assertRaisesRegex(
            ValueError, r"delta_embedding_dump_config\.max_pending_steps must be > 0"
        ):
            validate_delta_embedding_dump_config(
                DeltaEmbeddingDumpConfig(
                    paired_dump_interval_steps=10, max_pending_steps=0
                ),
                torch.device("cuda:0"),
            )
        with self.assertRaisesRegex(
            ValueError,
            r"delta_embedding_dump_config\.shutdown_timeout_secs must be > 0",
        ):
            validate_delta_embedding_dump_config(
                DeltaEmbeddingDumpConfig(
                    paired_dump_interval_steps=10, shutdown_timeout_secs=0
                ),
                torch.device("cuda:0"),
            )
        with self.assertRaisesRegex(
            ValueError,
            r"delta_embedding_dump_config\.feature_store_config\."
            r"max_pending_steps must be > 0",
        ):
            validate_delta_embedding_dump_config(
                DeltaEmbeddingDumpConfig(
                    paired_dump_interval_steps=10,
                    feature_store_config=_feature_store_config(max_pending_steps=0),
                ),
                torch.device("cuda:0"),
            )
        with self.assertRaisesRegex(
            ValueError,
            r"delta_embedding_dump_config\.feature_store_config\."
            r"shutdown_timeout_secs must be > 0",
        ):
            validate_delta_embedding_dump_config(
                DeltaEmbeddingDumpConfig(
                    paired_dump_interval_steps=10,
                    feature_store_config=_feature_store_config(shutdown_timeout_secs=0),
                ),
                torch.device("cuda:0"),
            )
        validate_delta_embedding_dump_config(
            DeltaEmbeddingDumpConfig(
                paired_dump_interval_steps=10,
                max_pending_steps=16,
                shutdown_timeout_secs=60,
                feature_store_config=_feature_store_config(
                    max_pending_steps=0,
                    shutdown_timeout_secs=0,
                ),
            ),
            torch.device("cuda:0"),
        )

    def test_event_driven_step_backpressure_and_worker_failure_before_slow_abort(self):
        # Prove two properties deterministically with Events (zero sleep):
        # 1. Step-level backpressure in _begin_step wakes via Condition.wait()
        #    without polling when a step completes.
        # 2. On worker failure, terminal failure latches and wakes a blocked
        #    producer BEFORE a slow sink.abort_step() finishes, so the producer
        #    cannot enqueue another chunk or hang behind cleanup.
        step1_entered = threading.Event()
        step1_release = threading.Event()
        step2_entered = threading.Event()
        step2_fail = threading.Event()
        abort_entered = threading.Event()
        abort_release = threading.Event()

        class _GatedStepSink(DeltaChunkSink):
            def begin_step(self, global_step: int) -> None:
                self._step = global_step

            def write_chunk(self, chunk: DeltaChunk) -> None:
                del chunk
                if self._step == 1:
                    step1_entered.set()
                    step1_release.wait(timeout=5.0)
                elif self._step == 2:
                    step2_entered.set()
                    step2_fail.wait(timeout=5.0)
                    raise RuntimeError("step 2 boom")

            def end_step(self) -> None:
                pass

            def abort_step(self) -> None:
                abort_entered.set()
                abort_release.wait(timeout=5.0)

        dumper, _ = self._build_static_dumper(
            self._test_dir,
            max_pending_steps=1,
            sinks=[_GatedStepSink()],
        )
        dumper.start()

        chunk = DeltaChunk(
            feature_name="user_id",
            table_fqn="model.ebc.user_emb",
            source="model_delta_tracker",
            key_ids=np.array([1], dtype=np.int64),
            embeddings=np.ones((1, 2), dtype=np.float32),
        )
        dumper._begin_step(1)
        dumper._enqueue_chunk(1, chunk)
        dumper._end_step(1)
        self.assertTrue(step1_entered.wait(timeout=5.0))

        # Step 2 must block in _begin_step on event-driven Condition.wait().
        step2_waiting = threading.Event()
        step2_admitted = threading.Event()
        step3_waiting = threading.Event()
        step3_done = threading.Event()
        step3_errors: List[BaseException] = []
        wait_args: List[tuple] = []
        orig_wait = dumper._condition.wait

        def tracking_wait(*args, **kwargs):
            wait_args.append((args, kwargs))
            tname = threading.current_thread().name
            if tname == "test-producer-step2":
                step2_waiting.set()
            elif tname == "test-producer-step3":
                step3_waiting.set()
            return orig_wait(*args, **kwargs)

        def submit_step2():
            dumper._begin_step(2)
            step2_admitted.set()
            dumper._enqueue_chunk(2, chunk)
            dumper._end_step(2)

        def submit_step3():
            try:
                dumper._begin_step(3)
            except BaseException as exc:
                step3_errors.append(exc)
            finally:
                step3_done.set()

        with mock.patch.object(dumper._condition, "wait", side_effect=tracking_wait):
            t2 = threading.Thread(target=submit_step2, name="test-producer-step2")
            t2.start()
            self.assertTrue(step2_waiting.wait(timeout=5.0))
            with dumper._condition:
                self.assertFalse(step2_admitted.is_set())

            # Completing step 1 wakes step 2 immediately.
            step1_release.set()
            self.assertTrue(step2_admitted.wait(timeout=5.0))
            t2.join(timeout=5.0)
            self.assertTrue(step2_entered.wait(timeout=5.0))

            # Step 3 blocks on max_pending_steps=1 while step 2 is active.
            t3 = threading.Thread(target=submit_step3, name="test-producer-step3")
            t3.start()
            self.assertTrue(step3_waiting.wait(timeout=5.0))
            with dumper._condition:
                self.assertFalse(step3_done.is_set())

            # Fail step 2 while keeping abort_step() blocked. Producer must wake
            # up with "step 2 boom" BEFORE abort_release is set.
            step2_fail.set()
            self.assertTrue(abort_entered.wait(timeout=5.0))
            self.assertTrue(step3_done.wait(timeout=5.0))
            t3.join(timeout=5.0)
            self.assertEqual(len(step3_errors), 1)
            self.assertIn("step 2 boom", str(step3_errors[0]))
            self.assertEqual(dumper._inflight_bytes, 0)

            abort_release.set()
            dumper._worker.join(timeout=5.0)

        self.assertTrue(all(args == () and kwargs == {} for args, kwargs in wait_args))
        dumper.close(raise_on_error=False, drain=False)

    def test_event_driven_idle_worker_wakes_on_drain_producer_failure_and_cancel(self):
        # Idle worker sleeping in _next_queue_item wakes immediately via
        # Condition.wait() (no polling timeout) on normal drain, producer
        # failure, and abnormal cancellation.
        def _run_case(mode: str) -> None:
            dumper, _ = self._build_static_dumper(self._test_dir, sinks=[])
            worker_waiting = threading.Event()
            wait_args: List[tuple] = []
            orig_wait = dumper._condition.wait

            def tracking_wait(*args, **kwargs):
                wait_args.append((args, kwargs))
                worker_waiting.set()
                return orig_wait(*args, **kwargs)

            with mock.patch.object(
                dumper._condition, "wait", side_effect=tracking_wait
            ):
                dumper.start()
                self.assertTrue(worker_waiting.wait(timeout=5.0))
                with dumper._condition:
                    self.assertTrue(dumper._worker.is_alive())
                if mode == "normal_drain":
                    dumper.close(raise_on_error=True, drain=True)
                elif mode == "producer_failure":
                    dumper._begin_step(1)
                    dumper._fail_from_producer(RuntimeError("producer failed"))
                    dumper._worker.join(timeout=5.0)
                else:
                    dumper.close(raise_on_error=False, drain=False)
                    dumper._worker.join(timeout=5.0)
                self.assertFalse(dumper._worker.is_alive())
            self.assertEqual(wait_args, [((), {})])
            dumper.close(raise_on_error=False, drain=False)

        for mode in ("normal_drain", "producer_failure", "cancel_close"):
            with self.subTest(mode=mode):
                _run_case(mode)

    def test_event_driven_cancel_wakes_blocked_producer(self):
        sink_entered = threading.Event()
        sink_release = threading.Event()

        class _BlockingSink(DeltaChunkSink):
            def begin_step(self, global_step: int) -> None:
                del global_step

            def write_chunk(self, chunk: DeltaChunk) -> None:
                del chunk
                sink_entered.set()
                sink_release.wait(timeout=5.0)

            def end_step(self) -> None:
                pass

            def abort_step(self) -> None:
                pass

        dumper, _ = self._build_static_dumper(
            self._test_dir,
            max_pending_steps=1,
            sinks=[_BlockingSink()],
        )
        dumper.start()
        chunk = DeltaChunk(
            feature_name="user_id",
            table_fqn="model.ebc.user_emb",
            source="model_delta_tracker",
            key_ids=np.array([1], dtype=np.int64),
            embeddings=np.ones((1, 2), dtype=np.float32),
        )
        dumper._begin_step(1)
        dumper._enqueue_chunk(1, chunk)
        dumper._end_step(1)
        self.assertTrue(sink_entered.wait(timeout=5.0))

        producer_waiting = threading.Event()
        producer_done = threading.Event()
        producer_errors: List[BaseException] = []
        orig_wait = dumper._condition.wait

        def tracking_wait(*args, **kwargs):
            producer_waiting.set()
            return orig_wait(*args, **kwargs)

        def blocked_step2():
            try:
                dumper._begin_step(2)
            except BaseException as exc:
                producer_errors.append(exc)
            finally:
                producer_done.set()

        with mock.patch.object(dumper._condition, "wait", side_effect=tracking_wait):
            t = threading.Thread(target=blocked_step2)
            t.start()
            self.assertTrue(producer_waiting.wait(timeout=5.0))
            with dumper._condition:
                self.assertFalse(producer_done.is_set())

            dumper.close(raise_on_error=False, drain=False)
            self.assertTrue(producer_done.wait(timeout=5.0))
            t.join(timeout=5.0)

        self.assertEqual(len(producer_errors), 1)
        self.assertIsInstance(producer_errors[0], RuntimeError)
        self.assertIn("closing or aborted", str(producer_errors[0]))
        sink_release.set()
        dumper._worker.join(timeout=5.0)

    def test_start_close_restart_and_cancel_between_sinks(self):
        # 1. start() is idempotent, close() prevents restart, and repeat close()
        #    is idempotent.
        dumper, _ = self._build_static_dumper(self._test_dir, sinks=[])
        dumper.start()
        worker = dumper._worker
        dumper.start()
        self.assertIs(dumper._worker, worker)
        dumper.close()
        dumper.close()
        with self.assertRaisesRegex(RuntimeError, "already closed"):
            dumper.start()

        # 2. Failed start() leaves worker unset so close() cleans up cleanly.
        bad_view = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8)
        bad_dumper, _ = self._build_static_dumper(
            self._test_dir,
            feature_store_config=_feature_store_config(),
            view=bad_view,
        )
        with self.assertRaisesRegex(RuntimeError, "embedding type mismatch"):
            bad_dumper.start()
        self.assertIsNone(bad_dumper._worker)
        bad_dumper.close()
        with self.assertRaisesRegex(RuntimeError, "already closed"):
            bad_dumper.start()

        # 3. Cancellation between sinks in dual-write skips the second sink,
        #    aborts the first sink, and releases active chunk bytes cleanly.
        sink1_entered = threading.Event()
        sink1_release = threading.Event()
        sink1_aborted = threading.Event()
        sink2_writes: List[int] = []

        class _FirstSink(DeltaChunkSink):
            def begin_step(self, global_step: int) -> None:
                del global_step

            def write_chunk(self, chunk: DeltaChunk) -> None:
                del chunk
                sink1_entered.set()
                sink1_release.wait(timeout=5.0)

            def end_step(self) -> None:
                pass

            def abort_step(self) -> None:
                sink1_aborted.set()

        class _SecondSink(DeltaChunkSink):
            def begin_step(self, global_step: int) -> None:
                del global_step

            def write_chunk(self, chunk: DeltaChunk) -> None:
                sink2_writes.append(chunk.num_rows)

            def end_step(self) -> None:
                pass

            def abort_step(self) -> None:
                pass

        dual, _ = self._build_static_dumper(
            self._test_dir,
            sinks=[_FirstSink(), _SecondSink()],
        )
        dual.start()
        dual._begin_step(1)
        dual._enqueue_chunk(
            1,
            DeltaChunk(
                feature_name="user_id",
                table_fqn="model.ebc.user_emb",
                source="model_delta_tracker",
                key_ids=np.array([1], dtype=np.int64),
                embeddings=np.ones((1, 4), dtype=np.float32),
            ),
        )
        dual._end_step(1)
        self.assertTrue(sink1_entered.wait(timeout=5.0))
        dual.close(raise_on_error=False, drain=False)
        sink1_release.set()
        dual._worker.join(timeout=5.0)
        self.assertEqual(sink2_writes, [])
        self.assertTrue(sink1_aborted.is_set())
        self.assertEqual(dual._inflight_bytes, 0)


if __name__ == "__main__":
    unittest.main()
