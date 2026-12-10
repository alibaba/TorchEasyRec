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

"""Asynchronous delta embedding tracking, lookup, and sink orchestration."""

import os
import threading
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import IntEnum
from typing import (
    TYPE_CHECKING,
    Any,
    Deque,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    Union,
    cast,
)

import numpy as np
import torch
from torch import nn
from torch.distributed._shard.metadata import ShardMetadata
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed._shard.sharding_spec import EnumerableShardingSpec
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel
from torchrec.distributed.embedding import ShardedEmbeddingCollection
from torchrec.distributed.embedding_lookup import (
    GroupedEmbeddingsLookup,
    GroupedPooledEmbeddingsLookup,
)
from torchrec.distributed.embedding_types import ShardedEmbeddingTable
from torchrec.distributed.embeddingbag import ShardedEmbeddingBagCollection
from torchrec.distributed.model_tracker.delta_store import DeltaStoreTrec
from torchrec.distributed.model_tracker.types import UniqueRows, UpdateMode
from torchrec.distributed.types import ParameterSharding
from torchrec.modules.embedding_configs import BaseEmbeddingConfig
from torchrec.modules.mc_modules import MCHManagedCollisionModule
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

from tzrec.protos.train_pb2 import DeltaEmbeddingDumpConfig, DeltaEmbeddingQuantType
from tzrec.utils.dynamicemb_util import lookup_embeddings_for_publish
from tzrec.utils.logging_util import logger
from tzrec.utils.online_learning.delta_embedding_sink import (
    _DELTA_DUMP_QUANT_SCHEMA,
    _DELTA_DUMP_SCHEMA,
    DeltaChunk,
    DeltaChunkSink,
    FeatureStoreDeltaSink,
    ParquetDeltaSink,
)
from tzrec.utils.online_learning.feature_store_util import (
    FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
    FEATURE_STORE_EMBEDDING_TYPE_UINT8,
    FeatureStoreUploadAborted,
)
from tzrec.utils.quant_util import (
    DISTRIBUTED_SPARSE_QUANT_SCALE_OFFSET_BYTES,
    DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS,
    distributed_quantize_embeddings,
)
from tzrec.utils.zch_util import (
    ZCH_EMPTY_SLOT,
    iter_zch_tables,
    register_post_zch_event_tracker_fn,
)

if TYPE_CHECKING:
    from tzrec.utils.rocksdb_util import RocksDBRuntime

_CONSUMER = "delta_embedding_dump"

# Single-producer, single-worker FIFO queue item: (global_step, chunk) carries
# one FP32 table slice; (global_step, None) marks the end of global_step (empty
# steps emit only the None sentinel so sinks still run begin_step + end_step).
_QueueItem = Tuple[int, Optional[DeltaChunk]]

# Rows per tombstone chunk: chunks alias one zero buffer of this size so an
# eviction drain never materializes a single huge zero matrix.
_TOMBSTONE_CHUNK_ROWS = 65536
# 262,144 rows comes from low-dim DynamicEmb lookup throughput microbenchmarks;
# 64 MiB is an engineering guardrail that caps target embedding payload bytes
# on wide tables (keys and transient lookup buffers sit outside this cap).
_FIND_BATCH_ROWS = 262144
_MAX_LOOKUP_CHUNK_BYTES = 64 * 1024 * 1024

# Conservative per-rank logical FP32 payload budget (engineering default, not a
# hard process RSS limit: lookup/D2H, quantization, Arrow/Parquet, and SDK IPC
# buffers sit outside this budget).
_DEFAULT_MAX_INFLIGHT_BYTES = 512 * 1024 * 1024

_ShardedEmbeddingModule = Union[
    ShardedEmbeddingCollection, ShardedEmbeddingBagCollection
]
_EmbeddingLookup = Union[GroupedEmbeddingsLookup, GroupedPooledEmbeddingsLookup]


class DumpDecision(IntEnum):
    """Rank-uniform per-step dump decision returned by ``maybe_dump``.

    The int values travel through the timed-cadence uint8 broadcast, so they
    are part of the multi-rank contract.
    """

    NONE = 0
    # Delta dump + FeatureStore upload only (sparse_dump_interval_* cadence).
    SPARSE_ONLY = 1
    # Delta dump + upload + same-step dense export (paired_dump_interval_*).
    PAIRED = 2


def _chunk_rows_for_dim(emb_dim: int, max_rows: int = _FIND_BATCH_ROWS) -> int:
    """Return a row chunk size bounded by both ``max_rows`` and byte ceiling."""
    row_bytes = max(int(emb_dim), 1) * 4
    return max(1, min(int(max_rows), _MAX_LOOKUP_CHUNK_BYTES // row_bytes))


@dataclass(frozen=True)
class _TableShardInfo:
    row_offset: int = 0
    column_offset: int = 0
    local_rows: int = 0
    local_cols: int = 0
    global_rows: int = 0
    global_cols: int = 0
    has_shard_metadata: bool = False


@dataclass(frozen=True)
class _TableWeight:
    tensor: torch.Tensor
    shard_info: _TableShardInfo


def _distributed_rank_world_size() -> Tuple[int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
    return rank, world_size


def _resolve_dump_config(
    config: DeltaEmbeddingDumpConfig,
    field_name: str,
    *,
    log_override: bool = False,
) -> int:
    """Resolve a positive async dump setting with legacy FeatureStore fallback.

    Precedence is explicit ``delta_embedding_dump_config.<field_name>`` over
    explicit ``feature_store_config.<field_name>`` over the
    ``DeltaEmbeddingDumpConfig`` proto default.

    Args:
        config: Delta embedding dump configuration proto.
        field_name: Name of the positive integer proto field to resolve.
        log_override: When True, log the effective value if both new and legacy
            fields are explicitly set with different values.

    Returns:
        Validated positive integer value.
    """
    has_new = config.HasField(field_name)
    has_legacy = config.HasField(
        "feature_store_config"
    ) and config.feature_store_config.HasField(field_name)
    if has_new:
        value = int(getattr(config, field_name))
        source = f"delta_embedding_dump_config.{field_name}"
        if has_legacy and log_override:
            legacy_value = int(getattr(config.feature_store_config, field_name))
            if value != legacy_value:
                logger.info(
                    "Both delta_embedding_dump_config.%s (%d) and "
                    "feature_store_config.%s (%d) are set; using %d",
                    field_name,
                    value,
                    field_name,
                    legacy_value,
                    value,
                )
    elif has_legacy:
        value = int(getattr(config.feature_store_config, field_name))
        source = f"delta_embedding_dump_config.feature_store_config.{field_name}"
    else:
        value = int(getattr(config, field_name))
        source = f"delta_embedding_dump_config.{field_name}"

    if value <= 0:
        raise ValueError(f"{source} must be > 0, got {value}.")
    return value


def validate_delta_embedding_dump_config(
    config: Optional[DeltaEmbeddingDumpConfig], device: torch.device
) -> None:
    """Validate runtime constraints for delta embedding dump.

    Args:
        config: Delta embedding dump configuration, or None to skip validation.
        device: Training device to validate (must be CUDA).
    """
    if config is None:
        return
    if device.type != "cuda":
        raise ValueError(
            "delta_embedding_dump_config only supports CUDA training, "
            f"but got device={device}."
        )
    paired_minutes = config.HasField("paired_dump_interval_minutes")
    paired_steps = config.HasField("paired_dump_interval_steps")
    if paired_minutes == paired_steps:
        raise ValueError(
            "delta_embedding_dump_config must configure exactly one of "
            "paired_dump_interval_steps and paired_dump_interval_minutes."
        )
    if paired_minutes and config.paired_dump_interval_minutes <= 0:
        raise ValueError(
            "delta_embedding_dump_config.paired_dump_interval_minutes must be > 0."
        )
    if paired_steps and config.paired_dump_interval_steps <= 0:
        raise ValueError(
            "delta_embedding_dump_config.paired_dump_interval_steps must be > 0."
        )
    # The fine cadence must share the paired cadence's dimension and be
    # strictly faster, so a sparse-only dump always lands between paired ones.
    for unit, paired in (("steps", paired_steps), ("minutes", paired_minutes)):
        sparse_field = f"sparse_dump_interval_{unit}"
        if not config.HasField(sparse_field):
            continue
        if not paired:
            raise ValueError(
                f"delta_embedding_dump_config.{sparse_field} requires "
                f"paired_dump_interval_{unit}; do not mix steps and minutes "
                "cadences."
            )
        paired_value = getattr(config, f"paired_dump_interval_{unit}")
        sparse_value = getattr(config, sparse_field)
        if not 0 < sparse_value < paired_value:
            raise ValueError(
                f"delta_embedding_dump_config.{sparse_field} must be > 0 and "
                f"< paired_dump_interval_{unit} ({paired_value}), but got "
                f"{sparse_value}."
            )
    _resolve_dump_config(config, "max_pending_steps")
    _resolve_dump_config(config, "shutdown_timeout_secs")


def _feature_name(feature_names: Iterable[str]) -> str:
    names = list(feature_names)
    if len(names) == 1:
        return names[0]
    return ",".join(names)


def _dynamicemb_pop_evicted_keys_supported() -> bool:
    """Return whether dynamicemb tables can report their evicted keys.

    Only used to skip tombstone test coverage on dynamicemb builds without
    eviction retention; ``dump`` itself degrades to a warning there instead
    of failing fast, because the tombstone switch defaults to on.
    """
    try:
        from dynamicemb.batched_dynamicemb_tables import (
            BatchedDynamicEmbeddingTablesV2,
        )
    except ImportError:
        return False
    return hasattr(BatchedDynamicEmbeddingTablesV2, "pop_evicted_keys")


def _metadata_shard_info(metadata: Optional[ShardMetadata]) -> _TableShardInfo:
    if metadata is None:
        return _TableShardInfo()
    offsets = metadata.shard_offsets
    sizes = metadata.shard_sizes
    return _TableShardInfo(
        row_offset=int(offsets[0]) if len(offsets) > 0 else 0,
        column_offset=int(offsets[1]) if len(offsets) > 1 else 0,
        local_rows=int(sizes[0]) if len(sizes) > 0 else 0,
        local_cols=int(sizes[1]) if len(sizes) > 1 else 0,
        has_shard_metadata=True,
    )


def _table_shard_info_from_parameter_sharding(
    parameter_sharding: ParameterSharding, rank: int
) -> _TableShardInfo:
    sharding_spec = parameter_sharding.sharding_spec
    if (
        not isinstance(sharding_spec, EnumerableShardingSpec)
        or not sharding_spec.shards
    ):
        return _TableShardInfo()

    ranks = parameter_sharding.ranks
    for idx, shard in enumerate(sharding_spec.shards):
        placement_rank = shard.placement.rank() if shard.placement is not None else None
        if placement_rank == rank:
            return _metadata_shard_info(shard)
        if ranks is not None and idx < len(ranks) and ranks[idx] == rank:
            return _metadata_shard_info(shard)

    if ranks is None and 0 <= rank < len(sharding_spec.shards):
        return _metadata_shard_info(sharding_spec.shards[rank])
    return _TableShardInfo()


def _merge_shard_info(
    primary: _TableShardInfo, fallback: _TableShardInfo
) -> _TableShardInfo:
    primary_has_offsets = primary.has_shard_metadata
    return _TableShardInfo(
        row_offset=primary.row_offset if primary_has_offsets else fallback.row_offset,
        column_offset=(
            primary.column_offset if primary_has_offsets else fallback.column_offset
        ),
        local_rows=primary.local_rows or fallback.local_rows,
        local_cols=primary.local_cols or fallback.local_cols,
        global_rows=primary.global_rows or fallback.global_rows,
        global_cols=primary.global_cols or fallback.global_cols,
        has_shard_metadata=primary.has_shard_metadata or fallback.has_shard_metadata,
    )


def _table_shard_info_from_config(
    table_config: BaseEmbeddingConfig,
) -> _TableShardInfo:
    local_rows = 0
    local_cols = 0
    local_metadata = None
    if isinstance(table_config, ShardedEmbeddingTable):
        local_rows = table_config.local_rows
        local_cols = table_config.local_cols
        local_metadata = table_config.local_metadata
    metadata_info = _metadata_shard_info(local_metadata)
    config_info = _TableShardInfo(
        local_rows=local_rows,
        local_cols=local_cols,
        global_rows=table_config.num_embeddings,
        global_cols=table_config.embedding_dim,
    )
    return _merge_shard_info(config_info, metadata_info)


def _table_shard_info_from_tensor(
    tensor: torch.Tensor, shard_info: Optional[_TableShardInfo] = None
) -> _TableShardInfo:
    tensor_info = _TableShardInfo(
        local_rows=tensor.size(0) if tensor.dim() > 0 else 0,
        local_cols=tensor.size(1) if tensor.dim() > 1 else 0,
        global_rows=tensor.size(0) if tensor.dim() > 0 else 0,
        global_cols=tensor.size(1) if tensor.dim() > 1 else 0,
    )
    if shard_info is None:
        return tensor_info
    return _merge_shard_info(shard_info, tensor_info)


def _validate_table_shard_info(table_name: str, shard_info: _TableShardInfo) -> None:
    if shard_info.column_offset != 0 or (
        shard_info.local_cols > 0
        and shard_info.global_cols > 0
        and shard_info.local_cols != shard_info.global_cols
    ):
        raise ValueError(
            "delta_embedding_dump_config does not support column-wise "
            "embedding sharding. Please use table-wise, row-wise, or "
            f"data-parallel sharding for table {table_name}. "
            f"local_cols={shard_info.local_cols}, "
            f"global_cols={shard_info.global_cols}, "
            f"column_offset={shard_info.column_offset}."
        )


def _shard_info_quality(shard_info: _TableShardInfo) -> Tuple[bool, bool, bool, bool]:
    return (
        shard_info.has_shard_metadata,
        shard_info.row_offset != 0,
        shard_info.global_rows > 0 and shard_info.global_cols > 0,
        shard_info.local_rows > 0 and shard_info.local_cols > 0,
    )


def _merge_table_shard_info(
    existing: Optional[_TableShardInfo], new_info: _TableShardInfo
) -> _TableShardInfo:
    if existing is None:
        return new_info
    if _shard_info_quality(new_info) >= _shard_info_quality(existing):
        return _merge_shard_info(new_info, existing)
    return _merge_shard_info(existing, new_info)


def _local_table_weight(
    value: Union[ShardedTensor, DTensor, torch.Tensor],
    shard_info: Optional[_TableShardInfo] = None,
) -> _TableWeight:
    if isinstance(value, ShardedTensor):
        shards = value.local_shards()
        if len(shards) != 1:
            raise ValueError(
                "delta embedding dump only supports one local shard per table."
            )
        info = _merge_shard_info(
            shard_info or _TableShardInfo(),
            _metadata_shard_info(shards[0].metadata),
        )
        info = _table_shard_info_from_tensor(shards[0].tensor, info)
        return _TableWeight(tensor=shards[0].tensor, shard_info=info)
    if isinstance(value, DTensor):
        local_value = value.to_local()
        info = _table_shard_info_from_tensor(local_value, shard_info)
        return _TableWeight(tensor=local_value, shard_info=info)
    if isinstance(value, torch.Tensor):
        info = _table_shard_info_from_tensor(value, shard_info)
        return _TableWeight(tensor=value, shard_info=info)
    raise TypeError(f"Unsupported embedding table value type: {type(value)}")


def _embedding_lookups(
    module: _ShardedEmbeddingModule,
) -> Iterator[_EmbeddingLookup]:
    """Yield the supported grouped lookups owned by a sharded sparse module."""
    for lookup in module._lookups:
        while isinstance(lookup, DistributedDataParallel):
            lookup = lookup.module
        if not isinstance(
            lookup, (GroupedEmbeddingsLookup, GroupedPooledEmbeddingsLookup)
        ):
            raise TypeError(
                f"Unsupported embedding lookup for delta embedding dump: {type(lookup)}"
            )
        yield lookup


def _embedding_table_fqn(
    module_fqn: str, module: _ShardedEmbeddingModule, table_name: str
) -> str:
    """Build a state-dict-style table FQN for a sharded sparse module.

    Args:
        module_fqn: FQN of the owning sharded embedding collection.
        module: Owning sharded embedding collection.
        table_name: Raw table name within the collection.

    Returns:
        Owner-qualified table FQN.
    """
    if isinstance(module, ShardedEmbeddingBagCollection):
        table_segment = "embedding_bags"
    elif isinstance(module, ShardedEmbeddingCollection):
        table_segment = "embeddings"
    else:
        raise TypeError(f"Unsupported tracked embedding module: {type(module)}")
    return ".".join(filter(None, (module_fqn, table_segment, table_name)))


class ModelDeltaTracker:
    """Track touched embedding IDs by owner-qualified table FQN.

    Plain collections are tracked per embedding lookup module: each callback
    receives its own GroupedEmbeddingConfig's feature slice, whose key order
    matches the config's flattened (table, feature) order, so a feature
    shared by several tables is attributed positionally to each table it
    was looked up in. Same-named tables in different sharded modules stay
    independent through the owning module's FQN. A ZCH table is tracked
    through its managed collision wrapper, which sees raw ids rather than
    the remapped rows its inner collection sees, and its ZCH modules also
    report admits and evicts.

    Args:
        model: Sharded model whose sparse lookups should be tracked.
        consumers: Independent consumers of the tracked ID stream.
        delete_on_read: Whether to delete IDs after all consumers read them.
        auto_compact: Whether to compact tracked IDs during communication.
    """

    DEFAULT_CONSUMER = "default"

    def __init__(
        self,
        model: nn.Module,
        consumers: Optional[List[str]] = None,
        delete_on_read: bool = True,
        auto_compact: bool = False,
    ) -> None:
        consumer_names = consumers or [self.DEFAULT_CONSUMER]
        self._delete_on_read = delete_on_read
        self.per_consumer_batch_idx = {consumer: -1 for consumer in consumer_names}
        self.curr_batch_idx = 0
        self.curr_compact_index = 0
        self.tracked_modules: Dict[str, _ShardedEmbeddingModule] = {}
        self.fqn_to_feature_names: Dict[str, List[str]] = {}
        self.pause_depth = 0
        self.zch_modules: Dict[str, MCHManagedCollisionModule] = {}
        self._zch_fqn_by_mc_module: Dict[int, str] = {}
        self._feature_to_fqn_by_module: Dict[nn.Module, Dict[str, str]] = {}
        self._lookup_bindings: Dict[int, Tuple[List[str], List[str]]] = {}
        self.store = DeltaStoreTrec(UpdateMode.NONE)

        lookup_modules: List[nn.Module] = []
        mc_modules_by_inner: Dict[int, Tuple[nn.Module, Dict[str, nn.Module]]] = {}
        for zch_table in iter_zch_tables(model):
            _, tables = mc_modules_by_inner.setdefault(
                id(zch_table.inner), (zch_table.wrapper, {})
            )
            tables[zch_table.table_name] = zch_table.mc_module

        for named_fqn, module in model.named_modules():
            if not isinstance(
                module, (ShardedEmbeddingCollection, ShardedEmbeddingBagCollection)
            ):
                continue

            module_fqn = module._module_fqn
            if not module_fqn:
                module_fqn = self._clean_module_fqn(named_fqn)
            self.tracked_modules[module_fqn] = module
            wrapper, mc_modules = mc_modules_by_inner.get(id(module), (module, {}))
            is_zch = wrapper is not module
            lookup_modules.append(wrapper)

            feature_to_fqn: Dict[str, str] = {}
            for table_name, config in module._table_name_to_config.items():
                table_fqn = _embedding_table_fqn(module_fqn, module, table_name)
                if table_fqn in self.fqn_to_feature_names:
                    raise ValueError(f"Duplicate embedding table FQN: {table_fqn}")
                feature_names = list(config.feature_names)
                self.fqn_to_feature_names[table_fqn] = feature_names
                if is_zch:
                    for feature_name in feature_names:
                        if feature_name in feature_to_fqn:
                            raise ValueError(
                                "delta_embedding_dump_config does not support "
                                f"feature {feature_name!r} shared by managed "
                                "collision tables "
                                f"{feature_to_fqn[feature_name]} and {table_fqn}; "
                                "raw IDs cannot be attributed to a unique table."
                            )
                        feature_to_fqn[feature_name] = table_fqn
                    self._track_zch_table(table_fqn, table_name, mc_modules)
            if is_zch:
                self._feature_to_fqn_by_module[wrapper] = feature_to_fqn
            else:
                self._register_plain_lookup_trackers(module_fqn, module)

        for wrapper in lookup_modules:
            if wrapper in self._feature_to_fqn_by_module:
                wrapper.register_post_lookup_tracker_fn(self.record_zch_lookup)
            if auto_compact:
                wrapper.register_post_odist_tracker_fn(self.trigger_compaction)
        for mc_module in self.zch_modules.values():
            register_post_zch_event_tracker_fn(mc_module, self.record_zch_event)

    @contextmanager
    def pause_tracking(self) -> Iterator[None]:
        """Stop recording lookups for non-training forward passes.

        Admissions and evictions stay recorded: a paused forward still mutates
        the ZCH tables it runs through, and a dropped one is never published.
        """
        self.pause_depth += 1
        try:
            yield
        finally:
            self.pause_depth -= 1

    def _register_plain_lookup_trackers(
        self, module_fqn: str, module: _ShardedEmbeddingModule
    ) -> None:
        """Bind each embedding lookup module's feature positions to its tables' FQNs.

        Each plain lookup callback receives one GroupedEmbeddingConfig's
        feature slice, whose key order matches the config's flattened
        (table, feature) order -- a feature shared by several tables appears
        once per table, so positional attribution keeps each copy with its
        own table. A feature-name map cannot do this: it would collapse a
        shared feature onto one table and attribute the other tables'
        lookups to it, which crashes the dump on ranks that do not host
        that table.

        Args:
            module_fqn: FQN of the owning sharded embedding collection.
            module: Sharded embedding collection whose lookups to bind.

        Raises:
            ValueError: if the lookup's configs and embedding lookup modules
                differ in count.
        """
        for lookup in _embedding_lookups(module):
            if len(lookup.grouped_configs) != len(lookup._emb_modules):
                raise ValueError(
                    f"Embedding lookup under {module_fqn} has "
                    f"{len(lookup._emb_modules)} embedding lookup modules but "
                    f"{len(lookup.grouped_configs)} grouped configs."
                )
            for config, emb_op in zip(lookup.grouped_configs, lookup._emb_modules):
                self._lookup_bindings[id(emb_op)] = (
                    config.feature_names(),
                    [
                        _embedding_table_fqn(module_fqn, module, table.name)
                        for table in config.embedding_tables
                        for _ in table.feature_names
                    ],
                )
            if lookup.optim_state_tracker_fn is not None:
                logger.warning(
                    "Replacing an existing plain lookup tracker under %s; "
                    "the previous tracker will no longer receive lookups.",
                    module_fqn,
                )
            lookup.register_optim_state_tracker_fn(self.record_plain_lookup)

    def record_plain_lookup(
        self,
        kjt: KeyedJaggedTensor,
        states: torch.Tensor,
        emb_module: Optional[nn.Module] = None,
    ) -> None:
        """Record IDs against the tables served by a plain embedding lookup module.

        Args:
            kjt: The embedding lookup module's feature slice, with keys in its
                config's flattened (table, feature) order.
            states: Lookup output, unused in ID-only tracking mode.
            emb_module: Embedding lookup module that performed the lookup.

        Raises:
            ValueError: if the embedding lookup module was not bound at tracker
                init, or its feature slice disagrees with the bound table positions.
        """
        if self.pause_depth > 0:
            return
        binding = self._lookup_bindings.get(id(emb_module))
        if binding is None:
            raise ValueError(
                "Unrecognized embedding lookup module for FQN delta tracking: "
                f"{emb_module}"
            )
        expected_keys, table_fqns = binding
        if kjt.keys() != expected_keys:
            raise ValueError(
                f"Embedding lookup module {type(emb_module).__name__} looked up "
                f"feature keys {kjt.keys()}, expected {expected_keys} "
                "in table-feature order."
            )
        lengths = kjt.length_per_key()
        if torch.is_tensor(lengths):
            lengths = lengths.tolist()
        ids_by_fqn: Dict[str, List[torch.Tensor]] = {}
        for table_fqn, ids in zip(table_fqns, torch.split(kjt.values(), lengths)):
            ids_by_fqn.setdefault(table_fqn, []).append(ids)
        for table_fqn, ids in ids_by_fqn.items():
            self.store.append(
                batch_idx=self.curr_batch_idx,
                fqn=table_fqn,
                ids=torch.cat(ids),
                states=None,
            )

    def _track_zch_table(
        self, table_fqn: str, table_name: str, mc_modules: Dict[str, nn.Module]
    ) -> None:
        """Bind one table of a managed collision wrapper to its ZCH module.

        Args:
            table_fqn: Tracked FQN of the table.
            table_name: Raw table name within the collection.
            mc_modules: Managed collision modules of the owning wrapper.

        Raises:
            ValueError: if the table is not remapped by an MCH module. Its
                lookups are recorded as raw ids either way, so dumping it as a
                plain table would emit remapped rows as serving keys.
        """
        mc_module = mc_modules.get(table_name)
        if not isinstance(mc_module, MCHManagedCollisionModule):
            raise ValueError(
                f"ZCH table {table_fqn} is remapped by {type(mc_module).__name__}, "
                "but only MCHManagedCollisionModule is supported; dumping it as a "
                "plain table would emit its remapped rows as serving keys."
            )
        self.zch_modules[table_fqn] = mc_module
        self._zch_fqn_by_mc_module[id(mc_module)] = table_fqn

    @staticmethod
    def _clean_module_fqn(fqn: str) -> str:
        """Strip wrapper prefixes from a sharded module FQN."""
        for prefix in (
            "_dmp_wrapped_module.module.",
            "_dmp_wrapped_module.",
            "module.",
        ):
            if fqn.startswith(prefix):
                return fqn[len(prefix) :]
        return fqn

    def record_zch_lookup(
        self,
        kjt: KeyedJaggedTensor,
        states: torch.Tensor,
        emb_module: Optional[nn.Module] = None,
        raw_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Record raw IDs of a managed collision wrapper's lookup by table FQN.

        Only managed collision wrappers fire this callback: their inner
        lookups see remapped rows, so the wrapper-level raw-id stream is the
        only usable one for ZCH tables. Plain collections use
        :meth:`record_plain_lookup`, which resolves shared features
        to the table each lookup actually served.

        Args:
            kjt: Sparse features used by the lookup.
            states: Lookup output, unused in ID-only tracking mode.
            emb_module: Managed collision wrapper that performed the lookup.
            raw_ids: Optional unprocessed IDs, unused by delta embedding dump.

        Raises:
            ValueError: if the owning module is missing or was not bound at init.
        """
        if self.pause_depth > 0:
            return
        if emb_module is None:
            raise ValueError("Embedding module is required for FQN delta tracking.")
        feature_to_fqn = self._feature_to_fqn_by_module.get(emb_module)
        if feature_to_fqn is None:
            raise ValueError(
                f"Unrecognized embedding module for FQN delta tracking: {emb_module}"
            )

        ids_by_fqn: Dict[str, List[torch.Tensor]] = {}
        for feature_name in kjt.keys():
            table_fqn = feature_to_fqn[feature_name]
            ids_by_fqn.setdefault(table_fqn, []).append(kjt[feature_name].values())
        for table_fqn, ids in ids_by_fqn.items():
            self.store.append(
                batch_idx=self.curr_batch_idx,
                fqn=table_fqn,
                ids=torch.cat(ids),
                states=None,
            )

    def record_zch_event(
        self,
        mc_module: nn.Module,
        evicted_raw_ids: torch.Tensor,
        admitted_raw_ids: torch.Tensor,
    ) -> None:
        """Record the raw IDs a ZCH table admitted and evicted this round.

        Both join the touched IDs of the table they belong to: the dump
        publishes the row the model now serves for an ID, which is its trained
        row while it is held and the shared fallback row once it is not, so
        neither needs to be told apart from a lookup afterwards.

        Args:
            mc_module: ZCH module that admitted and evicted the IDs.
            evicted_raw_ids: Raw IDs that lost their row.
            admitted_raw_ids: Raw IDs that gained one.

        Raises:
            ValueError: if the module is not a tracked ZCH module.
        """
        table_fqn = self._zch_fqn_by_mc_module.get(id(mc_module))
        if table_fqn is None:
            raise ValueError(
                f"Unrecognized zch module for FQN delta tracking: {mc_module}"
            )
        # A free slot being filled reports the empty-slot delimiter, not an id.
        evicted_raw_ids = evicted_raw_ids[evicted_raw_ids != ZCH_EMPTY_SLOT]
        ids = [t for t in (admitted_raw_ids, evicted_raw_ids) if t.numel() > 0]
        if ids:
            self.store.append(
                batch_idx=self.curr_batch_idx,
                fqn=table_fqn,
                ids=torch.cat(ids),
                states=None,
            )

    def get_unique_ids(self, consumer: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """Return unique touched IDs keyed by table FQN.

        Args:
            consumer: Consumer whose unread IDs should be returned.

        Returns:
            Unique touched IDs keyed by table FQN.
        """
        return {
            fqn: rows.ids for fqn, rows in self.get_unique(consumer=consumer).items()
        }

    def get_unique(
        self,
        consumer: Optional[str] = None,
        top_percentage: Optional[float] = 1.0,
        per_table_percentage: Optional[Dict[str, Tuple[float, str]]] = None,
        sorted_by_indices: Optional[bool] = True,
    ) -> Dict[str, UniqueRows]:
        """Return unread unique touched IDs keyed by table FQN.

        Args:
            consumer: Consumer whose unread IDs should be returned.
            top_percentage: Unused compatibility argument.
            per_table_percentage: Unused compatibility argument.
            sorted_by_indices: Unused compatibility argument.

        Returns:
            Unique touched rows keyed by table FQN.
        """
        consumer = consumer or self.DEFAULT_CONSUMER
        assert consumer in self.per_consumer_batch_idx, (
            f"consumer {consumer} not present in {self.per_consumer_batch_idx.values()}"
        )

        index_end = self.curr_batch_idx + 1
        index_start = max(self.per_consumer_batch_idx.values())
        if index_start < index_end:
            self.store.compact(index_start, index_end)

        tracker_rows: Dict[str, UniqueRows] = {}
        from_idx = self.per_consumer_batch_idx[consumer]
        for fqn, lookups in self.store.per_fqn_lookups.items():
            compact_ids = [
                lookup.ids for lookup in lookups if lookup.batch_idx >= from_idx
            ]
            if not compact_ids:
                continue
            tracker_rows[fqn] = UniqueRows(
                ids=torch.cat(compact_ids).unique(),
                states=None,
            )

        self.per_consumer_batch_idx[consumer] = index_end
        if self._delete_on_read:
            self.store.delete(up_to_idx=min(self.per_consumer_batch_idx.values()))
        return tracker_rows

    def step(self) -> None:
        """Advance the current tracking batch."""
        self.curr_batch_idx += 1

    def trigger_compaction(self) -> None:
        """Compact newly recorded IDs once per completed batch."""
        if self.pause_depth > 0:
            return
        if self.curr_compact_index >= self.curr_batch_idx:
            return
        start_idx = max(self.per_consumer_batch_idx.values())
        end_idx = self.curr_batch_idx
        if start_idx < end_idx:
            self.store.compact(start_idx, end_idx)
            self.curr_compact_index = end_idx

    def clear(self, consumer: Optional[str] = None) -> None:
        """Clear tracked IDs using TorchRec's consumer semantics.

        Args:
            consumer: Consumer to clear, or None to clear the whole store.
        """
        if consumer is None:
            self.store.delete()
            return
        assert consumer in self.per_consumer_batch_idx, (
            f"consumer {consumer} not found in {self.per_consumer_batch_idx.values()}"
        )
        if len(self.per_consumer_batch_idx) == 1:
            self.store.delete()


class DeltaEmbeddingDumper:
    """Dump touched embedding ids and latest embedding rows asynchronously.

    Each rank owns a single shared background worker and one bounded FIFO queue
    that drives all configured sinks (local Parquet and/or FeatureStore). The
    training thread runs delta lookup and D2H to produce FP32 ``DeltaChunk``
    snapshots, while the background worker performs shared INT8 quantization
    (when enabled) and synchronous sink writes/uploads.

    Any producer or worker failure transitions this rank to terminal failure:
    queued chunks are dropped, blocked producers wake up, active sinks abort
    uncommitted local state, and the first error propagates to the training
    thread. Because ``DeltaTracker`` and evicted-key buffers have already been
    consumed, failed steps are never skipped.

    Args:
        model: The model containing embedding tables to track.
        config: Configuration for delta embedding dump behavior.
        model_dir: Base directory for model outputs; used as default output location.
        device: Training device; validated to be CUDA.
        rocksdb: Optional rank-local backend borrowed from the model runtime.
        max_inflight_bytes: Per-rank logical FP32 payload budget across queued
            and currently processed chunks.
    """

    def __init__(
        self,
        model: nn.Module,
        config: DeltaEmbeddingDumpConfig,
        model_dir: str,
        device: torch.device,
        *,
        rocksdb: Optional["RocksDBRuntime"] = None,
        max_inflight_bytes: int = _DEFAULT_MAX_INFLIGHT_BYTES,
    ) -> None:
        validate_delta_embedding_dump_config(config, device)
        if max_inflight_bytes <= 0:
            raise ValueError("max_inflight_bytes must be > 0")
        self._model = model
        self._rocksdb = rocksdb
        self._config = config
        self._quant_type = config.quant_type
        self._dump_evicted_tombstones = bool(config.dump_evicted_tombstones)
        self._schema = (
            _DELTA_DUMP_QUANT_SCHEMA
            if self._quant_type == DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8
            else _DELTA_DUMP_SCHEMA
        )
        self._paired_interval_steps: Optional[int] = None
        self._paired_interval_secs: Optional[float] = None
        self._sparse_interval_steps: Optional[int] = None
        self._sparse_interval_secs: Optional[float] = None
        if config.HasField("paired_dump_interval_minutes"):
            self._paired_interval_secs = float(config.paired_dump_interval_minutes * 60)
            if config.HasField("sparse_dump_interval_minutes"):
                self._sparse_interval_secs = float(
                    config.sparse_dump_interval_minutes * 60
                )
        else:
            self._paired_interval_steps = int(config.paired_dump_interval_steps)
            if config.HasField("sparse_dump_interval_steps"):
                self._sparse_interval_steps = int(config.sparse_dump_interval_steps)
        self._next_paired_time: Optional[float] = None
        self._next_sparse_time: Optional[float] = None
        self._last_dump_step: Optional[int] = None
        self._output_dir = config.output_dir or os.path.join(
            model_dir, "delta_embedding_dump"
        )
        self._file_prefix = config.file_prefix or "delta_embedding"
        self._rank, self._world_size = _distributed_rank_world_size()
        self._decision_group: Optional[torch.distributed.ProcessGroup] = None
        if self._paired_interval_secs is not None and self._world_size > 1:
            if not (
                torch.distributed.is_available() and torch.distributed.is_initialized()
            ):
                raise RuntimeError(
                    "delta_embedding_dump_config.paired_dump_interval_minutes "
                    "requires an initialized torch.distributed process group "
                    "when world_size > 1 to broadcast the rank-zero dump "
                    "decision."
                )
            self._decision_group = cast(
                Optional[torch.distributed.ProcessGroup],
                torch.distributed.new_group(backend="gloo"),
            )
        self._feature_store_enabled = config.HasField("feature_store_config")
        self._retain_local_dump = config.retain_local_dump
        os.makedirs(self._output_dir, exist_ok=True)

        self._tracker = ModelDeltaTracker(
            model,
            consumers=[_CONSUMER],
            delete_on_read=True,
            auto_compact=True,
        )
        self._zch_modules = self._tracker.zch_modules
        self._warned_no_retain_tables: Set[str] = set()
        self._table_shard_infos = self._collect_table_shard_infos()
        self._validate_supported_table_sharding(self._table_shard_infos)
        if self._quant_type == DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8:
            for fqn, info in self._table_shard_infos.items():
                if info.global_cols <= 0:
                    # Unresolved shard info yields global_cols=0, which the
                    # even check below cannot reject.
                    raise ValueError(
                        "delta_embedding_dump_config.quant_type=INT8 cannot "
                        f"resolve embedding_dim for table '{fqn}' (shard info "
                        "unresolved); refusing to register a FeatureStore "
                        "view with an invalid dimension."
                    )
                if info.global_cols % 2 != 0:
                    raise ValueError(
                        "delta_embedding_dump_config.quant_type=INT8 requires even "
                        f"embedding_dim, but table '{fqn}' has emb_dim="
                        f"{info.global_cols}. QUint8RowwiseF16 format requires "
                        f"row_bytes=emb_dim+"
                        f"{DISTRIBUTED_SPARSE_QUANT_SCALE_OFFSET_BYTES} to be even."
                    )

        self._condition = threading.Condition()
        self._cancel_event = threading.Event()
        self._queue: Deque[_QueueItem] = deque()
        self._max_inflight_bytes = int(max_inflight_bytes)
        self._max_pending_steps = _resolve_dump_config(
            config, "max_pending_steps", log_override=True
        )
        self._shutdown_timeout_secs = _resolve_dump_config(
            config, "shutdown_timeout_secs", log_override=True
        )
        self._inflight_steps = 0
        self._inflight_bytes = 0
        self._active_producer_step: Optional[int] = None
        self._started = False
        self._closing = False
        self._aborting = False
        self._closed = False
        self._worker: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None
        self._completed_step = 0
        self._completed_probes: List[Dict[str, Any]] = []

        self._feature_store_sink: Optional[FeatureStoreDeltaSink] = None
        self._sinks: List[DeltaChunkSink] = self._build_sinks()

        unit = "minutes" if self._paired_interval_secs is not None else "steps"
        paired_value = (
            config.paired_dump_interval_minutes
            if unit == "minutes"
            else config.paired_dump_interval_steps
        )
        sparse_field = f"sparse_dump_interval_{unit}"
        sparse_value = (
            getattr(config, sparse_field) if config.HasField(sparse_field) else None
        )
        logger.info(
            "Delta embedding dump enabled: paired_interval_%s=%s "
            "sparse_interval_%s=%s output_dir=%s "
            "rank=%s/%s tables=%s feature_store_upload=%s quant_type=%s",
            unit,
            paired_value,
            unit,
            sparse_value,
            self._output_dir,
            self._rank,
            self._world_size,
            sorted(self._tracker.fqn_to_feature_names),
            self._feature_store_enabled,
            DeltaEmbeddingQuantType.Name(self._quant_type),
        )

    def _build_sinks(self) -> List[DeltaChunkSink]:
        """Construct the ordered list of synchronous sinks for the worker."""
        sinks: List[DeltaChunkSink] = []
        write_local = not self._feature_store_enabled or self._retain_local_dump
        if write_local:
            sinks.append(
                ParquetDeltaSink(
                    output_path_fn=self._output_path,
                    rank=self._rank,
                    world_size=self._world_size,
                    schema=self._schema,
                )
            )
        if self._feature_store_enabled:
            # QUint8RowwiseF16 rows are uint8 values plus a 4-byte fp16
            # scale/offset trailer, so quantized dumps need ARRAY<UINT8> views.
            is_quantized = (
                self._quant_type == DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8
            )
            quant_overhead = (
                DISTRIBUTED_SPARSE_QUANT_SCALE_OFFSET_BYTES if is_quantized else 0
            )
            embedding_dimensions = {
                fqn: int(info.global_cols) + quant_overhead
                for fqn, info in self._table_shard_infos.items()
            }
            fs_sink = FeatureStoreDeltaSink(
                self._config.feature_store_config,
                embedding_dimensions=embedding_dimensions,
                embedding_field_type=(
                    FEATURE_STORE_EMBEDDING_TYPE_UINT8
                    if is_quantized
                    else FEATURE_STORE_EMBEDDING_TYPE_FLOAT
                ),
                rank=self._rank,
                world_size=self._world_size,
                manage_remote_view=self._rank == 0,
                cancel_event=self._cancel_event,
            )
            self._feature_store_sink = fs_sink
            sinks.append(fs_sink)
        return sinks

    def clear(self) -> None:
        """Clear tracked sparse ids, usually after restore-time dummy steps.

        The restored state is the baseline the serving side already holds, so
        events recorded during the dummy forwards must not show up in the next
        dump; retained evicted keys are popped and discarded for the same
        reason.
        """
        self._tracker.clear(_CONSUMER)
        if not self._dump_evicted_tombstones:
            return
        popped_module_ids: Set[int] = set()
        for dynamic_module in self._collect_dynamic_modules().values():
            # One module hosts several tables; a single pop drains them all.
            if id(dynamic_module) in popped_module_ids:
                continue
            popped_module_ids.add(id(dynamic_module))
            pop_fn = getattr(dynamic_module, "pop_evicted_keys", None)
            if pop_fn is not None:
                pop_fn()

    @contextmanager
    def pause_tracking(self) -> Iterator[None]:
        """Temporarily skip delta tracking for non-training forward passes."""
        with self._tracker.pause_tracking():
            yield

    def start(self) -> None:
        """Run startup rendezvous, launch the shared worker, and arm timers.

        FeatureView provisioning, rank-zero rendezvous, and the distributed
        barrier execute on the training thread before the background worker
        starts. Under the multi-rank timed cadence only rank zero arms a
        deadline, because it alone evaluates the clock and broadcasts the
        per-step dump decision to the other ranks.
        """
        with self._condition:
            if self._started:
                return
            if self._closed:
                raise RuntimeError("DeltaEmbeddingDumper is already closed")
            self._raise_if_failed_locked()

        if self._feature_store_sink is not None:
            self._feature_store_sink.open_for_training()

        # All sinks share one background worker: production normally runs a
        # single sink, while dual-write (retain_local_dump=True) is archival;
        # one worker avoids duplicate queues/ledgers and shares quantization.
        worker = threading.Thread(
            target=self._run_worker,
            name="tzrec-delta-embedding-dumper",
            daemon=True,
        )
        try:
            worker.start()
        except BaseException:
            if self._feature_store_sink is not None:
                self._feature_store_sink.close_writer(suppress_errors=True)
            raise

        with self._condition:
            self._worker = worker
            self._started = True

        if self._paired_interval_secs is not None and (
            self._decision_group is None or self._rank == 0
        ):
            now = time.monotonic()
            self._next_paired_time = now + self._paired_interval_secs
            if self._sparse_interval_secs is not None:
                self._next_sparse_time = now + self._sparse_interval_secs

    def close(self, raise_on_error: bool = True, drain: bool = True) -> None:
        """Close the shared worker; abnormal shutdown skips draining.

        Normal shutdown (``drain=True``) waits up to ``shutdown_timeout_secs``
        for all submitted steps to commit before returning. Abnormal shutdown
        (``drain=False``) stops accepting work, drops queued chunks, and signals
        cancellation immediately without touching worker-owned sink handles from
        the training thread.
        """
        with self._condition:
            if self._closed:
                if raise_on_error:
                    self._raise_if_failed_locked()
                return
            if not self._started:
                self._closed = True
                if raise_on_error:
                    self._raise_if_failed_locked()
                return
            self._closing = True
            if not drain:
                self._aborting = True
                self._cancel_event.set()
                self._clear_queue_locked()
            self._condition.notify_all()
            worker = self._worker

        if drain and worker is not None:
            worker.join(timeout=self._shutdown_timeout_secs)
            if worker.is_alive():
                timeout_error = TimeoutError(
                    "DeltaEmbeddingDumper did not drain before shutdown timeout"
                )
                with self._condition:
                    if self._error is None:
                        self._error = timeout_error
                    self._aborting = True
                    self._cancel_event.set()
                    self._clear_queue_locked()
                    self._condition.notify_all()

        with self._condition:
            self._closed = True
            if raise_on_error:
                self._raise_if_failed_locked()

    def check_error(self) -> None:
        """Surface any background dump or upload failure to the training thread."""
        with self._condition:
            self._raise_if_failed_locked()

    def completed_upload_state(self) -> Optional[Tuple[int, List[Dict[str, Any]]]]:
        """Snapshot this rank's completed FeatureStore upload watermark.

        The watermark tracks FIFO step completion for the dense/sparse joint
        publish gate; it is NOT a remote transactional commit marker (already
        written FeatureStore rows may become visible immediately). On failure
        the watermark stops advancing.

        Returns:
            The last FIFO-completed submitted step and its sampled probe rows,
            or None in local-file mode, where nothing is uploaded and so no
            sparse publication watermark exists.
        """
        if self._feature_store_sink is None:
            return None
        with self._condition:
            return self._completed_step, list(self._completed_probes)

    def _raise_if_failed_locked(self) -> None:
        if self._error is not None:
            raise self._error

    def _ensure_accepting_locked(self) -> None:
        self._raise_if_failed_locked()
        if not self._started:
            raise RuntimeError(
                "DeltaEmbeddingDumper.start() must be called before dump()"
            )
        if self._closing or self._closed or self._aborting:
            raise RuntimeError("cannot submit to a closing or aborted dumper")

    def _clear_queue_locked(self) -> None:
        """Drop all unpopped queue items while keeping byte accounting exact."""
        dropped_bytes = 0
        while self._queue:
            _, queued_chunk = self._queue.popleft()
            if queued_chunk is not None:
                dropped_bytes += queued_chunk.nbytes
        self._inflight_bytes -= dropped_bytes
        assert self._inflight_bytes >= 0

    def _begin_step(self, global_step: int) -> None:
        """Admit ``global_step`` with step backpressure before reading deltas."""
        with self._condition:
            self._ensure_accepting_locked()
            if self._active_producer_step is not None:
                raise RuntimeError(
                    f"cannot begin delta step {global_step} while step "
                    f"{self._active_producer_step} is active"
                )
            while self._inflight_steps >= self._max_pending_steps:
                self._condition.wait()
                self._ensure_accepting_locked()
            self._inflight_steps += 1
            self._active_producer_step = global_step

    def _enqueue_chunk(self, global_step: int, chunk: DeltaChunk) -> None:
        """Enqueue one FP32 ``DeltaChunk`` under the per-rank payload budget."""
        if chunk.num_rows == 0:
            return
        chunk_bytes = chunk.nbytes
        with self._condition:
            self._ensure_accepting_locked()
            if self._active_producer_step != global_step:
                raise RuntimeError(
                    f"enqueue chunk step {global_step} does not match active step "
                    f"{self._active_producer_step}"
                )
            # Admit a single oversized chunk only when nothing else is in flight
            # so forward progress is guaranteed without unbounded queueing.
            while (
                self._inflight_bytes > 0
                and self._inflight_bytes + chunk_bytes > self._max_inflight_bytes
            ):
                self._condition.wait()
                self._ensure_accepting_locked()
            self._inflight_bytes += chunk_bytes
            self._queue.append((global_step, chunk))
            self._condition.notify_all()

    def _end_step(self, global_step: int) -> None:
        """Enqueue the step-end sentinel ``(global_step, None)``."""
        with self._condition:
            self._ensure_accepting_locked()
            if self._active_producer_step != global_step:
                raise RuntimeError(
                    f"end step {global_step} does not match active step "
                    f"{self._active_producer_step}"
                )
            self._active_producer_step = None
            self._queue.append((global_step, None))
            self._condition.notify_all()

    def _fail_from_producer(self, exc: BaseException) -> None:
        """Transition to terminal failure after a producer-side error.

        DeltaTracker and evicted keys have already been consumed for the active
        step, so skipping the step is unsafe; drop queued items and signal the
        worker to abort active sinks and exit.
        """
        with self._condition:
            self._active_producer_step = None
            if self._error is None:
                self._error = exc
            self._aborting = True
            self._cancel_event.set()
            self._clear_queue_locked()
            self._condition.notify_all()

    def _next_queue_item(self) -> Optional[_QueueItem]:
        """Pop the next FIFO item, or return None when draining/aborting ends."""
        with self._condition:
            while True:
                if self._aborting:
                    return None
                if self._queue:
                    return self._queue.popleft()
                if self._closing:
                    return None
                self._condition.wait()

    def _release_chunk_bytes(self, nbytes: int) -> None:
        """Release original FP32 chunk budget after all sinks finish with it."""
        with self._condition:
            self._inflight_bytes -= nbytes
            assert self._inflight_bytes >= 0
            self._condition.notify_all()

    def _complete_step(self, global_step: int) -> None:
        """Commit FIFO completion and FeatureStore watermark under the lock."""
        fs_state: Optional[Tuple[int, List[Dict[str, Any]]]] = None
        if self._feature_store_sink is not None:
            fs_state = self._feature_store_sink.last_step_probes()
        with self._condition:
            self._inflight_steps -= 1
            assert self._inflight_steps >= 0
            if not self._aborting and self._error is None and fs_state is not None:
                step_rows, step_probes = fs_state
                self._completed_step = global_step
                if step_rows > 0:
                    # 0-row steps keep previous probes as freshest evidence.
                    self._completed_probes = step_probes
            self._condition.notify_all()

    def _record_worker_error(
        self,
        failed_step: Optional[int],
        exc: BaseException,
        *,
        active_chunk_nbytes: int = 0,
    ) -> None:
        """Latch the first worker error, cancel queued work, and wake producer."""
        with self._condition:
            if self._error is None:
                self._error = exc
            self._aborting = True
            self._cancel_event.set()
            self._clear_queue_locked()
            if active_chunk_nbytes > 0:
                self._inflight_bytes -= active_chunk_nbytes
                assert self._inflight_bytes >= 0
            self._condition.notify_all()
        step_ctx = f" at global_step={failed_step}" if failed_step is not None else ""
        logger.error(
            "Delta embedding dump worker failed%s: %s",
            step_ctx,
            exc,
            exc_info=True,
        )

    def _record_close_error(self, exc: BaseException) -> None:
        """Surface a FeatureStore writer close failure on normal shutdown."""
        with self._condition:
            if self._error is None and not self._aborting:
                self._error = exc
                self._condition.notify_all()
                return
        logger.error(
            "Failed to close FeatureStore SDK writer cleanly (%s)",
            type(exc.__cause__ or exc).__name__,
        )

    def _maybe_quantize_chunk(
        self, chunk: DeltaChunk, quantized_zero_rows: Dict[int, np.ndarray]
    ) -> DeltaChunk:
        """Quantize an FP32 chunk once in the background worker for all sinks.

        Centralizing quantization here keeps CPU quantization off the training
        thread and avoids repeating it in dual-write mode. Tombstone rows cache
        a single quantized zero row per embedding dimension and materialize one
        contiguous uint8 array shared across sinks.
        """
        if self._quant_type != DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8:
            return chunk
        emb_dim = int(chunk.embeddings.shape[1])
        if chunk.source == "dynamicemb_evicted":
            zero_row = quantized_zero_rows.get(emb_dim)
            if zero_row is None:
                zero_row = distributed_quantize_embeddings(
                    np.zeros((1, emb_dim), dtype=np.float32),
                    emb_dim,
                    chunk.feature_name,
                    DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS[0],
                )
                quantized_zero_rows[emb_dim] = zero_row
            quantized = np.repeat(zero_row, chunk.num_rows, axis=0)
        else:
            quantized = distributed_quantize_embeddings(
                chunk.embeddings,
                emb_dim,
                chunk.feature_name,
                DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS[0],
            )
        return DeltaChunk(
            feature_name=chunk.feature_name,
            table_fqn=chunk.table_fqn,
            source=chunk.source,
            key_ids=chunk.key_ids,
            embeddings=quantized,
        )

    def _run_worker(self) -> None:
        """Consume FIFO queue items, quantize once, and drive all sinks."""
        current_step: Optional[int] = None
        active_chunk_nbytes = 0
        quantized_zero_rows: Dict[int, np.ndarray] = {}
        item: Optional[_QueueItem] = None
        chunk: Optional[DeltaChunk] = None
        processed: Optional[DeltaChunk] = None

        def _abort_active_sinks() -> None:
            nonlocal current_step
            if current_step is None:
                return
            for sink in self._sinks:
                try:
                    sink.abort_step()
                except BaseException:
                    logger.exception(
                        "Failed to abort delta sink %s for step %s",
                        type(sink).__name__,
                        current_step,
                    )
            current_step = None

        try:
            while True:
                item = self._next_queue_item()
                if item is None:
                    _abort_active_sinks()
                    return

                global_step, chunk = item
                if chunk is not None:
                    active_chunk_nbytes = chunk.nbytes
                if current_step is None:
                    current_step = global_step
                    for sink in self._sinks:
                        sink.begin_step(global_step)
                elif current_step != global_step:
                    raise RuntimeError(
                        f"out-of-order delta queue item for step {global_step} "
                        f"while step {current_step} is active"
                    )

                if chunk is None:
                    for sink in self._sinks:
                        sink.end_step()
                    self._complete_step(global_step)
                    current_step = None
                    item = None
                else:
                    processed = self._maybe_quantize_chunk(chunk, quantized_zero_rows)
                    if processed is not chunk:
                        chunk = None
                    for sink in self._sinks:
                        sink.write_chunk(processed)
                    # Drop local chunk references before releasing its payload
                    # budget so the backing storage is eligible for GC first.
                    processed = None
                    chunk = None
                    item = None
                    self._release_chunk_bytes(active_chunk_nbytes)
                    active_chunk_nbytes = 0
        except FeatureStoreUploadAborted as exc:
            processed = None
            chunk = None
            item = None
            with self._condition:
                was_aborting = self._aborting
                if active_chunk_nbytes > 0:
                    self._inflight_bytes -= active_chunk_nbytes
                    assert self._inflight_bytes >= 0
                    active_chunk_nbytes = 0
                if not was_aborting:
                    if self._error is None:
                        self._error = exc
                    self._aborting = True
                    self._cancel_event.set()
                    self._clear_queue_locked()
                self._condition.notify_all()
            _abort_active_sinks()
            return
        except BaseException as exc:
            failed_step = current_step
            processed = None
            chunk = None
            item = None
            # Latch terminal failure and release queued/active bytes atomically
            # before waking blocked producers or running potentially blocking
            # sink cleanup, so a producer cannot enqueue into a failing worker.
            self._record_worker_error(
                failed_step, exc, active_chunk_nbytes=active_chunk_nbytes
            )
            active_chunk_nbytes = 0
            _abort_active_sinks()
        finally:
            if self._feature_store_sink is not None:
                # Worker exclusively closes the SDK writer so training and
                # worker threads never touch the SDK handle concurrently.
                try:
                    self._feature_store_sink.close_writer(suppress_errors=False)
                except BaseException as exc:
                    self._record_close_error(exc)

    def maybe_dump(self, global_step: int, *, allow_dump: bool = True) -> DumpDecision:
        """Dump on the configured step or time interval and advance tracker state.

        Args:
            global_step: Current training step.
            allow_dump: If False, advance the tracker but retain IDs for final_dump.
                All ranks must agree when using timed publication.

        Returns:
            This step's rank-uniform decision level; the caller drives the
            same-step dense export from ``DumpDecision.PAIRED``.
        """
        self.check_error()
        decision = self._dump_decision(global_step) if allow_dump else DumpDecision.NONE
        if decision != DumpDecision.NONE:
            self.dump(global_step)
            self._last_dump_step = global_step
            if self._paired_interval_secs is not None and (
                self._next_paired_time is not None or self._next_sparse_time is not None
            ):
                # Fixed-rate rescheduling of each clock that has come due:
                # only rank zero owns the deadline sequence (other ranks
                # follow its broadcast decision); missed deadlines are skipped
                # instead of fired as a burst. A paired firing also retires a
                # due sparse deadline so the two grids never double-dump.
                now = time.monotonic()
                if (
                    decision == DumpDecision.PAIRED
                    and self._next_paired_time is not None
                    and self._paired_interval_secs is not None
                ):
                    while self._next_paired_time <= now:
                        self._next_paired_time += self._paired_interval_secs
                if (
                    self._next_sparse_time is not None
                    and self._sparse_interval_secs is not None
                ):
                    while self._next_sparse_time <= now:
                        self._next_sparse_time += self._sparse_interval_secs
        self._tracker.step()
        return decision

    def _dump_decision(self, global_step: int) -> DumpDecision:
        """Return the rank-uniform decision on what this step dumps.

        The steps cadence and the single-rank timed cadence are decided
        locally. The multi-rank timed cadence broadcasts rank zero's clock
        decision over the gloo decision group so a deadline landing astride
        a step boundary can never split ranks. The per-step broadcast assumes
        lockstep stepping, i.e. streaming inputs for the timed cadence, and
        that no rank drops out mid-step: ``maybe_dump`` surfaces a rank-local
        background failure before entering it, so the failing rank raises while
        the others block here until the process group is torn down.

        Args:
            global_step: Current training step.

        Returns:
            This step's decision level; identical on all ranks.
        """
        if self._decision_group is None:
            return self._local_dump_decision(global_step)
        decision = torch.tensor(
            [
                int(self._local_dump_decision(global_step))
                if self._rank == 0
                else DumpDecision.NONE
            ],
            dtype=torch.uint8,
        )
        torch.distributed.broadcast(decision, src=0, group=self._decision_group)
        return DumpDecision(int(decision.item()))

    def _local_dump_decision(self, global_step: int) -> DumpDecision:
        """Return this step's decision level; the paired cadence wins ties."""
        if global_step <= 0:
            return DumpDecision.NONE
        if self._paired_interval_steps is not None:
            if global_step % self._paired_interval_steps == 0:
                return DumpDecision.PAIRED
            if (
                self._sparse_interval_steps is not None
                and global_step % self._sparse_interval_steps == 0
            ):
                return DumpDecision.SPARSE_ONLY
            return DumpDecision.NONE
        now = time.monotonic()
        if self._next_paired_time is not None and now >= self._next_paired_time:
            return DumpDecision.PAIRED
        if self._next_sparse_time is not None and now >= self._next_sparse_time:
            return DumpDecision.SPARSE_ONLY
        return DumpDecision.NONE

    def final_dump(self, global_step: int) -> Optional[int]:
        """Flush the trailing partial interval at the end of training.

        Repeating a completed dump could overwrite its shard with an empty one
        because the tracker cursor has advanced. A deferred step still needs a dump.

        Args:
            global_step: Current training step.

        Returns:
            The rank-synced step whose delta is on record -- flushed here or
            already dumped by ``maybe_dump`` -- for the caller to pair the
            final dense export with; the exporter's per-step dedupe skips a
            paired boundary that already exported. None when there is no
            positive step to publish.
        """
        self.check_error()
        if global_step <= 0:
            logger.info("Skipping delta embedding dump at step %s.", global_step)
            return None
        global_step = self._sync_final_step(global_step)
        if global_step != self._last_dump_step:
            self.dump(global_step)
            self._last_dump_step = global_step
        return global_step

    def _sync_final_step(self, global_step: int) -> int:
        """Align the final step across ranks before the trailing flush.

        Ranks can finish at different local steps. Use the largest step so all
        ranks target the same shard directory and check that step against
        their last completed dump.
        """
        if self._world_size <= 1:
            return global_step
        if not (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        ):
            return global_step
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        step_tensor = torch.tensor(global_step, dtype=torch.long, device=device)
        torch.distributed.all_reduce(step_tensor, op=torch.distributed.ReduceOp.MAX)
        return int(step_tensor.item())

    def dump(self, global_step: int) -> None:
        """Enqueue currently tracked sparse ids and embeddings for background dump.

        Returning from ``dump`` means all chunks for ``global_step`` have been
        snapshotted on CPU and submitted to the background worker; local files
        or remote uploads complete asynchronously unless drained by ``close()``.

        Args:
            global_step: Current training step.
        """
        global_step = int(global_step)
        if global_step <= 0:
            raise ValueError("delta embedding dump global_step must be > 0")
        # Enforce step backpressure before consuming DeltaTracker/evicted state.
        self._begin_step(global_step)
        try:
            table_weights = self._collect_table_weights()
            dynamic_modules = self._collect_dynamic_modules()
            num_rows = self._append_model_delta_rows(
                global_step=global_step,
                table_weights=table_weights,
                dynamic_modules=dynamic_modules,
                dump_evicted_tombstones=self._dump_evicted_tombstones,
            )
            self._end_step(global_step)
        except BaseException as exc:
            self._fail_from_producer(exc)
            raise
        if num_rows == 0:
            logger.debug("Submitted empty delta embedding step %s.", global_step)
        else:
            logger.debug(
                "Submitted %s delta embedding rows at step %s.",
                num_rows,
                global_step,
            )

    def _output_path(self, global_step: int) -> str:
        if self._world_size == 1:
            return os.path.join(
                self._output_dir, f"{self._file_prefix}_step_{global_step}.parquet"
            )
        step_dir = os.path.join(self._output_dir, f"step_{global_step}")
        os.makedirs(step_dir, exist_ok=True)
        return os.path.join(
            step_dir,
            (
                f"{self._file_prefix}_step_{global_step}_rank_{self._rank}"
                f"_of_{self._world_size}.parquet"
            ),
        )

    def _append_model_delta_rows(
        self,
        global_step: int,
        table_weights: Dict[str, _TableWeight],
        dynamic_modules: Dict[str, nn.Module],
        dump_evicted_tombstones: bool = False,
    ) -> int:
        """Stream real rows for touched ids and tombstones for evicted keys.

        Dynamic tables query tracked and evicted keys without duplicates:
        found keys publish their current embeddings, missing evicted keys publish
        zero tombstones, and missing keys that were never admitted are skipped
        with a warning. One lookup resolves both orderings within a dump
        interval -- an evicted-then-reinserted key publishes exactly its
        fresh row, an insert-then-evict key exactly one tombstone. Row-wise
        sharding keeps rank-local shards disjoint, so no cross-rank
        collective is needed.

        Args:
            global_step: Current training step.
            table_weights: Local weight shards keyed by table FQN.
            dynamic_modules: Dynamic embedding modules keyed by table FQN.
            dump_evicted_tombstones: When True, dynamic tables drain their
                evicted-key buffers and publish tombstones; tables without
                tracker rows are still visited so the buffers are drained.

        Returns:
            Number of rows submitted.
        """
        num_rows = 0
        unique_rows_by_fqn = self._tracker.get_unique(_CONSUMER)
        fqns = list(unique_rows_by_fqn)
        if dump_evicted_tombstones:
            fqns += [fqn for fqn in dynamic_modules if fqn not in unique_rows_by_fqn]
        for fqn in fqns:
            unique_rows = unique_rows_by_fqn.get(fqn)
            dynamic_module = dynamic_modules.get(fqn)
            if dynamic_module is not None:
                tracker_ids = (
                    unique_rows.ids
                    if unique_rows is not None
                    else torch.empty(0, dtype=torch.int64, device="cuda")
                )
                num_rows += self._append_dynamic_rows(
                    global_step=global_step,
                    fqn=fqn,
                    dynamic_module=dynamic_module,
                    tracker_ids=tracker_ids,
                    dump_evicted_tombstones=dump_evicted_tombstones,
                )
                continue
            if unique_rows is None or unique_rows.ids.numel() == 0:
                continue
            ids = unique_rows.ids.unique(sorted=True)
            table_weight = table_weights.get(fqn)
            if table_weight is None:
                raise KeyError(f"Embedding table {fqn} not found in sharded model.")
            emb_dim = (
                int(table_weight.tensor.size(1)) if table_weight.tensor.dim() > 1 else 1
            )
            chunk_rows = _chunk_rows_for_dim(emb_dim, _FIND_BATCH_ROWS)
            feature_name = _feature_name(
                self._tracker.fqn_to_feature_names.get(fqn, [])
            )
            for start in range(0, ids.numel(), chunk_rows):
                batch_ids = ids[start : start + chunk_rows]
                embeddings, key_ids = self._lookup_embeddings(
                    fqn, batch_ids, table_weights
                )
                num_rows += self._enqueue_table_chunk(
                    global_step=global_step,
                    feature_name=feature_name,
                    table_fqn=fqn,
                    key_ids=key_ids,
                    embeddings=embeddings,
                    source="model_delta_tracker",
                )
        return num_rows

    def _lookup_embeddings(
        self,
        fqn: str,
        ids: torch.Tensor,
        table_weights: Dict[str, _TableWeight],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if fqn not in table_weights:
            raise KeyError(f"Embedding table {fqn} not found in sharded model.")
        table_weight = table_weights[fqn]
        weight = table_weight.tensor
        ids = ids.to(weight.device, dtype=torch.long)
        if ids.numel() == 0:
            return (
                torch.empty(
                    0, weight.size(1), device=weight.device, dtype=weight.dtype
                ),
                torch.empty(0, device=weight.device, dtype=torch.int64),
            )
        zch_module = self._zch_modules.get(fqn)
        if zch_module is not None:
            return self._lookup_zch_embeddings(zch_module, fqn, weight, ids)
        # ZCH keys are raw ids, so only the plain path converts local rows to
        # global key ids and needs the shard offset.
        self._validate_row_shard_metadata(fqn, table_weight.shard_info)
        invalid_mask = (ids < 0) | (ids >= weight.size(0))
        if bool(invalid_mask.any().item()):
            raise ValueError(
                f"Embedding table {fqn} was looked up with "
                f"{int(invalid_mask.sum().item())} ids outside its local row "
                f"range [0, {weight.size(0)}), e.g. "
                f"{ids[invalid_mask][:8].tolist()}; the feature's id space does "
                "not match the table it is embedded in."
            )
        key_ids = ids + table_weight.shard_info.row_offset
        return weight[ids].detach(), key_ids

    def _lookup_zch_embeddings(
        self,
        zch_module: MCHManagedCollisionModule,
        fqn: str,
        weight: torch.Tensor,
        raw_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Publish the row a ZCH table currently serves for each raw id.

        Held ids resolve through the MCH module's own matcher, the one
        ``remap()`` is built on, and the rest get the shared fallback row. That
        fallback row keeps training, so an evicted id's value drifts until
        re-admission republishes its own row.

        Args:
            zch_module: ZCH module owning the table shard's id to row mapping.
            fqn: tracked table FQN, for error messages.
            weight: the table's local weight shard.
            raw_ids: unique raw ids to publish.

        Returns:
            The embedding row published for each id, and the ids themselves as
            serving keys.

        Raises:
            ValueError: if a held id's row falls outside the local shard row
                range, e.g. a resharded checkpoint whose offsets no longer
                match this shard. Without this check a negative row would
                index the weight from the end and an oversized row would hit
                a device-side assert.
        """
        sorted_raw_ids = zch_module._mch_sorted_raw_ids.to(weight.device)
        held_mask, matched = zch_module._match_indices(sorted_raw_ids, raw_ids)
        rows = (
            zch_module._mch_remapped_ids_mapping.to(weight.device)[matched]
            - zch_module._output_global_offset
        )
        out_of_range = (rows < 0) | (rows >= weight.size(0))
        if bool(out_of_range.any().item()):
            raise ValueError(
                f"ZCH table {fqn} remapped rows fall outside the local shard "
                f"row range [0, {weight.size(0)}); the checkpoint's ZCH "
                "sharding does not match this shard."
            )
        embeddings = (
            weight[zch_module._zch_size - 1]
            .detach()
            .expand(raw_ids.numel(), weight.size(1))
            .clone()
        )
        embeddings[held_mask] = weight[rows].detach()
        return embeddings, raw_ids

    def _pop_evicted_key_ids(
        self, fqn: str, dynamic_module: nn.Module, table_name: str
    ) -> Optional[torch.Tensor]:
        """Pop this dump's evicted keys for one dynamic table.

        Args:
            fqn: Dynamic table FQN, for warnings.
            dynamic_module: Dynamic embedding module hosting the table.
            table_name: Table name within the module.

        Returns:
            The evicted key ids (read-and-clear semantics), or None when
            the build or the table cannot retain evicted keys.
        """
        pop_fn = getattr(dynamic_module, "pop_evicted_keys", None)
        if pop_fn is None:
            self._warn_no_retain_table_once(
                fqn, "this dynamicemb build has no pop_evicted_keys"
            )
            return None
        evicted = pop_fn([table_name]).get(table_name)
        if evicted is None:
            self._warn_no_retain_table_once(
                fqn, "the table does not retain evicted keys (DISCARD mode)"
            )
            return None
        return evicted.detach()

    def _append_dynamic_rows(
        self,
        global_step: int,
        fqn: str,
        dynamic_module: nn.Module,
        tracker_ids: torch.Tensor,
        dump_evicted_tombstones: bool,
    ) -> int:
        """Stream each lookup tier's real rows and the table's tombstones.

        When eviction ids are present, merge and deduplicate both sets on the
        CPU and upload one lookup batch at a time. Otherwise tracker ids stay
        on the GPU.

        Publish the current embedding for hits and a zero tombstone for missing
        evicted keys. Skip other misses and report their count.

        Args:
            global_step: Current training step.
            fqn: Dynamic table FQN.
            dynamic_module: Dynamic embedding module hosting the table.
            tracker_ids: GPU touched ids recorded by the tracker for this table.
            dump_evicted_tombstones: Whether to drain this table's evicted
                keys and publish tombstones for the missing ones.

        Returns:
            Number of rows submitted.
        """
        table_name = fqn.rsplit(".", maxsplit=1)[-1]
        table_id = cast(List[str], dynamic_module.table_names).index(table_name)
        options = cast(List[Any], dynamic_module._dynamicemb_options)
        emb_dim = int(options[table_id].dim)
        # BatchedDynamicEmbeddingTablesV2 allocates padded temporary lookup
        # buffers at width max_D across all tables in the module (both GPU
        # load_to_padded and RocksDBStorage.find), so bound chunk rows by the
        # module's actual padded allocation width.
        alloc_dim = max(emb_dim, max(int(opt.dim) for opt in options))
        ids = tracker_ids.to(dtype=torch.int64)
        evicted_ids: Optional[torch.Tensor] = None
        if dump_evicted_tombstones:
            evicted = self._pop_evicted_key_ids(fqn, dynamic_module, table_name)
            if evicted is not None and evicted.numel() > 0:
                evicted_ids = evicted.to(dtype=torch.int64).unique(sorted=True)
                ids = torch.cat([ids.cpu(), evicted_ids])
        ids = ids.unique(sorted=True)
        feature_name = _feature_name(self._tracker.fqn_to_feature_names.get(fqn, []))
        chunk_rows = _chunk_rows_for_dim(alloc_dim, _FIND_BATCH_ROWS)
        num_rows = 0
        num_never_admitted = 0
        for start in range(0, ids.numel(), chunk_rows):
            batch_ids = ids[start : start + chunk_rows].to(tracker_ids.device)
            # Keep publish_lookup strictly around the DynamicEmb/RocksDB lookup
            # so queue backpressure waits never hold RocksDB's publish I/O
            # phase open (microbenchmarked at ~0.7-3.6 ms over 564 chunks).
            with (
                self._rocksdb.io_phase("publish_lookup")
                if self._rocksdb is not None
                else nullcontext()
            ):
                hit_chunks, missing_ids = lookup_embeddings_for_publish(
                    dynamic_module, batch_ids, table_id
                )
            if evicted_ids is not None:
                positions = torch.searchsorted(evicted_ids, missing_ids).clamp_max(
                    evicted_ids.numel() - 1
                )
                missing_evicted = evicted_ids[positions] == missing_ids
                tombstone_ids = missing_ids[missing_evicted]
                num_never_admitted += int((~missing_evicted).sum())
            else:
                tombstone_ids = missing_ids.new_empty(0)
                num_never_admitted += missing_ids.numel()
            for hit_ids, values_cpu in hit_chunks:
                num_rows += self._enqueue_table_chunk(
                    global_step=global_step,
                    feature_name=feature_name,
                    table_fqn=fqn,
                    key_ids=hit_ids,
                    embeddings=values_cpu,
                    source="model_delta_tracker",
                )
            num_rows += self._append_tombstone_chunks(
                global_step=global_step,
                fqn=fqn,
                tombstone_ids=tombstone_ids,
                emb_dim=emb_dim,
            )
        if num_never_admitted > 0:
            logger.warning(
                "Skip %s missing dynamic embedding ids for table %s.",
                num_never_admitted,
                fqn,
            )
        return num_rows

    def _warn_no_retain_table_once(self, table_fqn: str, reason: str) -> None:
        """Warn once per table why its evicted keys cannot be tombstoned."""
        if table_fqn in self._warned_no_retain_tables:
            return
        self._warned_no_retain_tables.add(table_fqn)
        logger.warning(
            "Delta embedding dump cannot tombstone evicted keys for table "
            f"{table_fqn}: {reason}; stale FeatureStore rows for its evicted "
            "keys will never be reclaimed."
        )

    def _append_tombstone_chunks(
        self,
        global_step: int,
        fqn: str,
        tombstone_ids: torch.Tensor,
        emb_dim: int,
    ) -> int:
        """Enqueue zero-row FP32 tombstones for evicted keys in bounded chunks.

        One read-only FP32 zero buffer backs every chunk in this drain so large
        evictions never materialize one giant zero matrix; INT8 quantization is
        deferred to the shared background worker.

        Args:
            global_step: Current training step.
            fqn: Dynamic table FQN.
            tombstone_ids: Evicted key ids to tombstone.
            emb_dim: The table's embedding dimension.

        Returns:
            Number of tombstone rows submitted.
        """
        if tombstone_ids.numel() == 0:
            return 0
        feature_name = _feature_name(self._tracker.fqn_to_feature_names.get(fqn, []))
        chunk_rows = min(
            _chunk_rows_for_dim(emb_dim, _TOMBSTONE_CHUNK_ROWS),
            tombstone_ids.numel(),
        )
        zero_rows = np.zeros((chunk_rows, emb_dim), dtype=np.float32)
        zero_rows.setflags(write=False)
        tombstone_ids_np = np.ascontiguousarray(
            tombstone_ids.detach().cpu().to(torch.int64).numpy()
        )
        num_rows = 0
        for start in range(0, tombstone_ids_np.shape[0], chunk_rows):
            key_chunk = tombstone_ids_np[start : start + chunk_rows]
            if tombstone_ids_np.shape[0] > chunk_rows:
                # Copy slices on multi-chunk evictions so completed chunks can
                # release their key memory independently.
                key_chunk = key_chunk.copy()
            chunk = DeltaChunk(
                feature_name=feature_name,
                table_fqn=fqn,
                source="dynamicemb_evicted",
                key_ids=key_chunk,
                embeddings=zero_rows[: key_chunk.shape[0]],
            )
            self._enqueue_chunk(global_step, chunk)
            num_rows += chunk.num_rows
        return num_rows

    def _collect_table_shard_infos(self) -> Dict[str, _TableShardInfo]:
        table_shard_infos: Dict[str, _TableShardInfo] = {}
        for module_fqn, module in self._tracker.tracked_modules.items():
            for table_name, table_config in module._table_name_to_config.items():
                table_fqn = _embedding_table_fqn(module_fqn, module, table_name)
                table_shard_infos[table_fqn] = _merge_table_shard_info(
                    table_shard_infos.get(table_fqn),
                    _table_shard_info_from_config(table_config),
                )
            for lookup in _embedding_lookups(module):
                for grouped_config in lookup.grouped_configs:
                    for table_config in grouped_config.embedding_tables:
                        table_name = table_config.name
                        if not table_name:
                            continue
                        table_fqn = _embedding_table_fqn(module_fqn, module, table_name)
                        table_shard_infos[table_fqn] = _merge_table_shard_info(
                            table_shard_infos.get(table_fqn),
                            _table_shard_info_from_config(table_config),
                        )
            for table_name, parameter_sharding in module.module_sharding_plan.items():
                table_fqn = _embedding_table_fqn(module_fqn, module, table_name)
                table_shard_infos[table_fqn] = _merge_table_shard_info(
                    table_shard_infos.get(table_fqn),
                    _table_shard_info_from_parameter_sharding(
                        parameter_sharding, self._rank
                    ),
                )
        return table_shard_infos

    def _validate_supported_table_sharding(
        self, table_shard_infos: Dict[str, _TableShardInfo]
    ) -> None:
        for table_fqn, shard_info in table_shard_infos.items():
            _validate_table_shard_info(table_fqn, shard_info)

    def _validate_row_shard_metadata(
        self, table_fqn: str, shard_info: _TableShardInfo
    ) -> None:
        if (
            self._world_size > 1
            and shard_info.local_rows > 0
            and shard_info.global_rows > 0
            and shard_info.local_rows < shard_info.global_rows
            and not shard_info.has_shard_metadata
        ):
            raise ValueError(
                "delta_embedding_dump_config cannot convert local row ids to "
                f"global key ids for row-wise sharded table {table_fqn}, because "
                "TorchRec shard metadata is missing."
            )

    def _collect_table_weights(self) -> Dict[str, _TableWeight]:
        table_weights: Dict[str, _TableWeight] = {}
        table_shard_infos = self._table_shard_infos
        for module_fqn, module in self._tracker.tracked_modules.items():
            for lookup in _embedding_lookups(module):
                for table_name, table_value in lookup.named_parameters_by_table():
                    table_fqn = _embedding_table_fqn(module_fqn, module, table_name)
                    table_weights[table_fqn] = _local_table_weight(
                        table_value,
                        table_shard_infos.get(table_fqn),
                    )
        return table_weights

    def _collect_dynamic_modules(self) -> Dict[str, nn.Module]:
        try:
            from dynamicemb.dump_load import get_dynamic_emb_module
        except ImportError:
            return {}
        modules: Dict[str, nn.Module] = {}
        for module_fqn, module in self._tracker.tracked_modules.items():
            for dynamic_module in get_dynamic_emb_module(module):
                for table_name in cast(List[str], dynamic_module.table_names):
                    table_fqn = _embedding_table_fqn(module_fqn, module, table_name)
                    modules[table_fqn] = dynamic_module
        return modules

    def _enqueue_table_chunk(
        self,
        global_step: int,
        feature_name: str,
        table_fqn: str,
        key_ids: torch.Tensor,
        embeddings: torch.Tensor,
        source: str,
    ) -> int:
        # Lookup tiers return either independent CPU buffers or (on RocksDB
        # when emb_dim < max_D) a non-contiguous slice of a wider padded block;
        # .contiguous() stays zero-copy for tight owned CPU tensors and compacts
        # wider slices so the oversized backing allocation is freed immediately.
        key_ids_cpu = key_ids.detach().cpu().to(torch.int64).contiguous()
        if (
            key_ids_cpu.untyped_storage().nbytes()
            > key_ids_cpu.numel() * key_ids_cpu.element_size()
        ):
            key_ids_cpu = key_ids_cpu.clone()
        embeddings_cpu = embeddings.detach().cpu().to(torch.float32).contiguous()
        if (
            embeddings_cpu.untyped_storage().nbytes()
            > embeddings_cpu.numel() * embeddings_cpu.element_size()
        ):
            embeddings_cpu = embeddings_cpu.clone()
        if embeddings_cpu.dim() != 2:
            raise ValueError(
                "delta embedding dump expects a 2-D embedding tensor, "
                f"but got shape={tuple(embeddings_cpu.shape)}."
            )
        num_rows = int(key_ids_cpu.numel())
        if num_rows == 0:
            return 0
        if embeddings_cpu.size(0) != num_rows:
            raise ValueError(
                "delta embedding dump key ids and embeddings row count mismatch: "
                f"key_ids={num_rows}, embeddings={embeddings_cpu.size(0)}."
            )
        chunk = DeltaChunk(
            feature_name=feature_name,
            table_fqn=table_fqn,
            source=source,
            key_ids=key_ids_cpu.numpy(),
            embeddings=embeddings_cpu.numpy(),
        )
        self._enqueue_chunk(global_step, chunk)
        return num_rows
