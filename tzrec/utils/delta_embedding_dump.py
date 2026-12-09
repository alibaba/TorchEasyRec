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

import os
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import IntEnum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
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
import pyarrow as pa
import pyarrow.parquet as pq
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
from tzrec.utils.feature_store_uploader import (
    FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
    FEATURE_STORE_EMBEDDING_TYPE_UINT8,
    DeltaChunkSink,
    FeatureStoreDeltaUploader,
    RawDeltaChunk,
    quantize_delta_embeddings,
)
from tzrec.utils.logging_util import logger
from tzrec.utils.quant_util import DISTRIBUTED_SPARSE_QUANT_SCALE_OFFSET_BYTES
from tzrec.utils.zch_util import (
    ZCH_EMPTY_SLOT,
    iter_zch_tables,
    register_post_zch_event_tracker_fn,
)

if TYPE_CHECKING:
    from tzrec.utils.rocksdb_util import RocksDBRuntime

_CONSUMER = "delta_embedding_dump"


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


# Rows per tombstone chunk: chunks alias one zero buffer of this size so an
# eviction drain never materializes a single huge zero matrix.
_TOMBSTONE_CHUNK_ROWS = 65536
# Rows and byte ceiling per lookup batch: raises DynamicEmb/static publish
# throughput while bounding transient GPU/CPU buffers and preventing int32
# Arrow ListArray offset overflow on wide tables.
_FIND_BATCH_ROWS = 262144
_MAX_LOOKUP_CHUNK_BYTES = 64 * 1024 * 1024
_PARQUET_DICT_COLUMNS = (
    "global_step",
    "rank",
    "world_size",
    "feature_name",
    "table_fqn",
    "source",
)
_PARQUET_PAGE_CACHE_FLUSH_BYTES = 128 * 1024 * 1024
_ShardedEmbeddingModule = Union[
    ShardedEmbeddingCollection, ShardedEmbeddingBagCollection
]
_EmbeddingLookup = Union[GroupedEmbeddingsLookup, GroupedPooledEmbeddingsLookup]
_DELTA_DUMP_SCHEMA = pa.schema(
    [
        ("global_step", pa.int64()),
        ("rank", pa.int32()),
        ("world_size", pa.int32()),
        ("feature_name", pa.string()),
        ("table_fqn", pa.string()),
        ("key_id", pa.int64()),
        ("embedding", pa.list_(pa.float32())),
        ("source", pa.string()),
    ]
)
_DELTA_DUMP_QUANT_SCHEMA = pa.schema(
    [
        ("global_step", pa.int64()),
        ("rank", pa.int32()),
        ("world_size", pa.int32()),
        ("feature_name", pa.string()),
        ("table_fqn", pa.string()),
        ("key_id", pa.int64()),
        ("embedding", pa.list_(pa.uint8())),
        ("source", pa.string()),
    ]
)
_PARQUET_STATISTICS_COLUMNS = tuple(
    name for name in _DELTA_DUMP_SCHEMA.names if name != "embedding"
)


def _chunk_rows_for_dim(emb_dim: int, max_rows: int = _FIND_BATCH_ROWS) -> int:
    """Return a row chunk size bounded by both ``max_rows`` and byte ceiling."""
    row_bytes = max(int(emb_dim), 1) * 4
    return max(1, min(int(max_rows), _MAX_LOOKUP_CHUNK_BYTES // row_bytes))


def _release_file_page_cache(fd: int, offset: int, length: int, *, wait: bool) -> None:
    """Flush and optionally drop OS page cache for a written file range."""
    try:
        if hasattr(os, "sync_file_range"):
            flags = os.SYNC_FILE_RANGE_WRITE
            if wait:
                flags |= os.SYNC_FILE_RANGE_WAIT_BEFORE | os.SYNC_FILE_RANGE_WAIT_AFTER
            os.sync_file_range(fd, offset, length, flags)
        if wait and hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def _encoded_parquet_schema(schema: pa.Schema) -> pa.Schema:
    """Build the dictionary-encoded Parquet writer schema for constant columns."""
    dict_set = set(_PARQUET_DICT_COLUMNS)
    return pa.schema(
        [
            field.with_type(pa.dictionary(pa.int8(), field.type))
            if field.name in dict_set
            else field
            for field in schema
        ]
    )


class ParquetDeltaSink:
    """Streaming local Parquet sink with compact encoding and bounded page cache.

    Constant metadata columns are written as ``DictionaryArray`` backed by a
    shared zero-index buffer with ``store_schema=False`` so readers observe the
    exact logical schema (``_DELTA_DUMP_SCHEMA`` / ``_DELTA_DUMP_QUANT_SCHEMA``)
    while cutting Parquet encoding time and output size.
    """

    def __init__(
        self,
        output_path_fn: Callable[[int], str],
        rank: int,
        world_size: int,
        schema: pa.Schema,
        quant_type: int,
    ) -> None:
        self._output_path_fn = output_path_fn
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._schema = schema
        self._encoded_schema = _encoded_parquet_schema(schema)
        self._quant_type = quant_type
        self._zero_codes: Optional[pa.Array] = None
        self._active_step: Optional[int] = None
        self._output_path: Optional[str] = None
        self._tmp_path: Optional[str] = None
        self._file_obj: Optional[Any] = None
        self._writer: Optional[pq.ParquetWriter] = None
        self._flushed_offset = 0
        self._dropped_offset = 0

    def begin_step(self, global_step: int) -> None:
        """Prepare per-step state; the temp file is opened lazily on first write."""
        self._active_step = int(global_step)
        self._output_path = None
        self._tmp_path = None
        self._file_obj = None
        self._writer = None
        self._flushed_offset = 0
        self._dropped_offset = 0

    def _open_writer(self, global_step: int) -> pq.ParquetWriter:
        if self._writer is not None:
            return self._writer
        output_path = self._output_path_fn(global_step)
        parent_dir = os.path.dirname(output_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        tmp_path = f"{output_path}.rank{self._rank}.tmp"
        self._output_path = output_path
        self._tmp_path = tmp_path
        file_obj = open(tmp_path, "wb", buffering=0)
        try:
            writer = pq.ParquetWriter(
                file_obj,
                self._encoded_schema,
                use_dictionary=list(_PARQUET_DICT_COLUMNS),
                write_statistics=list(_PARQUET_STATISTICS_COLUMNS),
                compression="snappy",
                store_schema=False,
            )
        except BaseException:
            file_obj.close()
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            self._tmp_path = None
            raise
        self._file_obj = file_obj
        self._writer = writer
        return writer

    def _zero_index_slice(self, num_rows: int) -> pa.Array:
        if self._zero_codes is None or len(self._zero_codes) < num_rows:
            self._zero_codes = pa.array(np.zeros(num_rows, dtype=np.int8))
        return self._zero_codes.slice(0, num_rows)

    def _chunk_to_table(self, global_step: int, chunk: RawDeltaChunk) -> pa.Table:
        embeddings = chunk.embeddings
        if (
            self._quant_type == DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8
            and not chunk.pre_quantized
        ):
            embeddings = quantize_delta_embeddings(
                embeddings, chunk.feature_name, chunk.table_fqn
            )
        value_type = (
            pa.uint8()
            if self._quant_type == DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8
            else pa.float32()
        )
        num_rows = int(chunk.key_ids.shape[0])
        emb_dim = int(embeddings.shape[1])
        idx = self._zero_index_slice(num_rows)
        labels = (
            global_step,
            self._rank,
            self._world_size,
            chunk.feature_name,
            chunk.table_fqn,
            chunk.source,
        )
        constants = [
            pa.DictionaryArray.from_arrays(
                idx, pa.array([value], type=self._schema.field(name).type)
            )
            for name, value in zip(_PARQUET_DICT_COLUMNS, labels)
        ]
        if emb_dim == 0:
            offsets = np.zeros(num_rows + 1, dtype=np.int32)
        else:
            offsets = np.arange(0, (num_rows + 1) * emb_dim, emb_dim, dtype=np.int32)
        emb_values = pa.array(
            np.ascontiguousarray(embeddings).reshape(-1), type=value_type
        )
        embedding_col = pa.ListArray.from_arrays(
            pa.array(offsets, type=pa.int32()), emb_values
        )
        key_col = pa.array(np.ascontiguousarray(chunk.key_ids), type=pa.int64())
        return pa.Table.from_arrays(
            [*constants[:5], key_col, embedding_col, constants[5]],
            schema=self._encoded_schema,
        )

    def emit_chunk(self, global_step: int, chunk: RawDeltaChunk) -> None:
        """Encode and stream one ``RawDeltaChunk`` as a Parquet row group."""
        if chunk.num_rows == 0:
            return
        writer = self._open_writer(global_step)
        writer.write_table(self._chunk_to_table(global_step, chunk))
        if self._file_obj is not None:
            pos = int(self._file_obj.tell())
            if pos - self._flushed_offset >= _PARQUET_PAGE_CACHE_FLUSH_BYTES:
                fd = self._file_obj.fileno()
                if self._flushed_offset > self._dropped_offset:
                    _release_file_page_cache(
                        fd,
                        self._dropped_offset,
                        self._flushed_offset - self._dropped_offset,
                        wait=True,
                    )
                    self._dropped_offset = self._flushed_offset
                _release_file_page_cache(
                    fd,
                    self._flushed_offset,
                    pos - self._flushed_offset,
                    wait=False,
                )
                self._flushed_offset = pos

    def end_step(self, global_step: int, num_rows: int) -> Optional[str]:
        """Flush, drop output page cache, and atomically commit the shard file."""
        del num_rows
        try:
            if self._writer is None:
                if self._world_size <= 1:
                    self._active_step = None
                    return None
                writer = self._open_writer(global_step)
                writer.write_table(self._encoded_schema.empty_table())
            assert self._writer is not None
            assert self._tmp_path is not None
            assert self._output_path is not None
            self._writer.close()
            self._writer = None
            if self._file_obj is not None:
                self._file_obj.flush()
                fd = self._file_obj.fileno()
                try:
                    os.fdatasync(fd)
                    if hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                self._file_obj.close()
                self._file_obj = None
            output_path = self._output_path
            os.replace(self._tmp_path, output_path)
            self._tmp_path = None
            self._output_path = None
            self._active_step = None
            return output_path
        except BaseException:
            self.abort_step(global_step)
            raise

    def abort_step(self, global_step: int) -> None:
        """Close any open handles and delete the incomplete temporary shard."""
        del global_step
        if self._writer is not None:
            try:
                self._writer.close()
            except BaseException:
                pass
            self._writer = None
        if self._file_obj is not None:
            try:
                self._file_obj.close()
            except BaseException:
                pass
            self._file_obj = None
        if self._tmp_path is not None and os.path.exists(self._tmp_path):
            try:
                os.remove(self._tmp_path)
            except OSError:
                pass
        self._tmp_path = None
        self._output_path = None
        self._active_step = None

    def check_error(self) -> None:
        """No-op for synchronous local writes."""

    def close(self, raise_on_error: bool = True, drain: bool = True) -> None:
        """Clean up any unclosed temporary shard."""
        del raise_on_error, drain
        if self._active_step is not None:
            self.abort_step(self._active_step)


class TeeDeltaSink:
    """Fan-out sink writing locally and uploading to FeatureStore.

    Under INT8 quantization each chunk is quantized once and shared by both
    downstream sinks.
    """

    def __init__(
        self,
        local_sink: ParquetDeltaSink,
        remote_sink: DeltaChunkSink,
        quant_type: int,
    ) -> None:
        self._local_sink = local_sink
        self._remote_sink = remote_sink
        self._quant_type = quant_type

    def begin_step(self, global_step: int) -> None:
        """Start remote step first so back-pressure runs before opening local files."""
        self._remote_sink.begin_step(global_step)
        try:
            self._local_sink.begin_step(global_step)
        except BaseException:
            self._remote_sink.abort_step(global_step)
            raise

    def emit_chunk(self, global_step: int, chunk: RawDeltaChunk) -> None:
        """Quantize once when INT8 is enabled and forward to both sinks."""
        if chunk.num_rows == 0:
            return
        if (
            self._quant_type == DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8
            and not chunk.pre_quantized
        ):
            quantized = quantize_delta_embeddings(
                chunk.embeddings, chunk.feature_name, chunk.table_fqn
            )
            chunk = RawDeltaChunk(
                feature_name=chunk.feature_name,
                table_fqn=chunk.table_fqn,
                source=chunk.source,
                key_ids=chunk.key_ids,
                embeddings=quantized,
                pre_quantized=True,
            )
        self._local_sink.emit_chunk(global_step, chunk)
        self._remote_sink.emit_chunk(global_step, chunk)

    def end_step(self, global_step: int, num_rows: int) -> Optional[str]:
        """Commit local Parquet and finalize the remote FeatureStore step."""
        output_path = self._local_sink.end_step(global_step, num_rows)
        self._remote_sink.end_step(global_step, num_rows)
        return output_path

    def abort_step(self, global_step: int) -> None:
        """Abort both sinks cleanly."""
        try:
            self._local_sink.abort_step(global_step)
        finally:
            self._remote_sink.abort_step(global_step)

    def check_error(self) -> None:
        """Surface remote background upload errors."""
        self._remote_sink.check_error()

    def close(self, raise_on_error: bool = True, drain: bool = True) -> None:
        """Close local and remote sinks."""
        try:
            self._local_sink.close(raise_on_error=raise_on_error, drain=drain)
        finally:
            self._remote_sink.close(raise_on_error=raise_on_error, drain=drain)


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
    """Dump touched embedding ids and latest embedding rows during training.

    Args:
        model: The model containing embedding tables to track.
        config: Configuration for delta embedding dump behavior.
        model_dir: Base directory for model outputs; used as default output location.
        device: Training device; validated to be CUDA.
        rocksdb: Optional rank-local backend borrowed from the model runtime.
    """

    def __init__(
        self,
        model: nn.Module,
        config: DeltaEmbeddingDumpConfig,
        model_dir: str,
        device: torch.device,
        *,
        rocksdb: Optional["RocksDBRuntime"] = None,
    ) -> None:
        validate_delta_embedding_dump_config(config, device)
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
        self._uploader: Optional[FeatureStoreDeltaUploader] = None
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
            self._uploader = FeatureStoreDeltaUploader(
                config.feature_store_config,
                embedding_dimensions=embedding_dimensions,
                embedding_field_type=(
                    FEATURE_STORE_EMBEDDING_TYPE_UINT8
                    if is_quantized
                    else FEATURE_STORE_EMBEDDING_TYPE_FLOAT
                ),
                rank=self._rank,
                world_size=self._world_size,
                manage_remote_view=self._rank == 0,
            )
        self._sink: DeltaChunkSink = self._build_sink()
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
        """Start timed cadence and per-rank FeatureStore publication.

        The rank-zero view rendezvous (create the DynamicEmbedding view,
        barrier, then non-primary ranks open it) lives in
        :meth:`FeatureStoreDeltaUploader.start`; this method only delegates and
        arms the timed cadence. Under the multi-rank timed cadence only rank
        zero arms a deadline, because it alone evaluates the clock and
        broadcasts the per-step dump decision to the other ranks.
        """
        if self._uploader is not None:
            self._uploader.start()
        if self._paired_interval_secs is not None and (
            self._decision_group is None or self._rank == 0
        ):
            now = time.monotonic()
            self._next_paired_time = now + self._paired_interval_secs
            if self._sparse_interval_secs is not None:
                self._next_sparse_time = now + self._sparse_interval_secs

    def _build_sink(self) -> DeltaChunkSink:
        """Build the streaming output sink for local Parquet and/or FeatureStore."""
        write_local = not self._feature_store_enabled or self._retain_local_dump
        local_sink = (
            ParquetDeltaSink(
                output_path_fn=self._output_path,
                rank=self._rank,
                world_size=self._world_size,
                schema=self._schema,
                quant_type=self._quant_type,
            )
            if write_local
            else None
        )
        if local_sink is not None and self._uploader is not None:
            return TeeDeltaSink(local_sink, self._uploader, self._quant_type)
        if self._uploader is not None:
            return self._uploader
        assert local_sink is not None
        return local_sink

    def _active_sink(self) -> DeltaChunkSink:
        """Return the active streaming sink, lazily constructed for test doubles."""
        sink = getattr(self, "_sink", None)
        if sink is not None:
            return sink
        return self._build_sink()

    def close(self, raise_on_error: bool = True, drain: bool = True) -> None:
        """Close this rank's sink; abnormal shutdown can skip draining."""
        sink = getattr(self, "_sink", None)
        if sink is not None:
            sink.close(raise_on_error=raise_on_error, drain=drain)
        elif self._uploader is not None:
            self._uploader.close(raise_on_error=raise_on_error, drain=drain)

    def completed_upload_state(self) -> Optional[Tuple[int, List[Dict[str, Any]]]]:
        """Snapshot this rank's completed FeatureStore upload watermark.

        Returns:
            The last FIFO-completed submitted step and its sampled probe rows,
            or None in local-file mode, where nothing is uploaded and so no
            sparse publication watermark exists.
        """
        if self._uploader is None:
            return None
        return self._uploader.completed_upload()

    def _feature_store_upload_error(self) -> Optional[BaseException]:
        """Collect this rank's uploader error without changing control flow."""
        if not self._feature_store_enabled:
            return None
        if self._uploader is not None:
            try:
                self._uploader.check_error()
            except BaseException as exc:
                return exc
        return None

    def _check_feature_store_upload_error(self) -> None:
        """Surface this rank's background upload failure to the trainer."""
        error = self._feature_store_upload_error()
        if error is not None:
            raise error.with_traceback(error.__traceback__)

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
        self._check_feature_store_upload_error()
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
        upload failure before entering it, so the failing rank raises while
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

    def dump(self, global_step: int) -> Optional[str]:
        """Stream currently tracked sparse ids and embeddings to configured sinks.

        Args:
            global_step: Current training step.

        Returns:
            Path to the dumped parquet file, or None if no local file was written.
        """
        global_step = int(global_step)
        if global_step <= 0:
            raise ValueError("delta embedding dump global_step must be > 0")
        table_weights = self._collect_table_weights()
        dynamic_modules = self._collect_dynamic_modules()
        sink = self._active_sink()
        # Start the sink before entering publish_lookup so any back-pressure
        # wait does not hold RocksDB's publish I/O phase open.
        sink.begin_step(global_step)
        try:
            with (
                self._rocksdb.io_phase("publish_lookup")
                if self._rocksdb is not None
                else nullcontext()
            ):
                num_rows = self._append_model_delta_rows(
                    sink,
                    global_step=global_step,
                    table_weights=table_weights,
                    dynamic_modules=dynamic_modules,
                    dump_evicted_tombstones=self._dump_evicted_tombstones,
                )
        except BaseException:
            sink.abort_step(global_step)
            raise
        output_path = sink.end_step(global_step, num_rows)
        if num_rows == 0:
            if output_path is None:
                logger.debug("No delta embedding rows to dump at step %s.", global_step)
            else:
                logger.debug(
                    "Dumped empty delta embedding shard to %s at step %s.",
                    output_path,
                    global_step,
                )
        elif output_path is None:
            logger.debug(
                "Submitted %s delta embedding rows for FeatureStore upload at step %s.",
                num_rows,
                global_step,
            )
        else:
            logger.debug("Dumped %s delta embedding rows to %s.", num_rows, output_path)
        return output_path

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
        sink: DeltaChunkSink,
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
            sink: Streaming chunk sink receiving per-table ``RawDeltaChunk``s.
            global_step: Current training step.
            table_weights: Local weight shards keyed by table FQN.
            dynamic_modules: Dynamic embedding modules keyed by table FQN.
            dump_evicted_tombstones: When True, dynamic tables drain their
                evicted-key buffers and publish tombstones; tables without
                tracker rows are still visited so the buffers are drained.

        Returns:
            Number of rows emitted.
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
                    sink,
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
                num_rows += self._emit_table_chunk(
                    sink,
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
        sink: DeltaChunkSink,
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
            sink: Streaming chunk sink receiving per-table ``RawDeltaChunk``s.
            global_step: Current training step.
            fqn: Dynamic table FQN.
            dynamic_module: Dynamic embedding module hosting the table.
            tracker_ids: GPU touched ids recorded by the tracker for this table.
            dump_evicted_tombstones: Whether to drain this table's evicted
                keys and publish tombstones for the missing ones.

        Returns:
            Number of rows emitted.
        """
        table_name = fqn.rsplit(".", maxsplit=1)[-1]
        table_id = cast(List[str], dynamic_module.table_names).index(table_name)
        # pyre-ignore [29]
        emb_dim = dynamic_module._dynamicemb_options[table_id].dim
        ids = tracker_ids.to(dtype=torch.int64)
        evicted_ids: Optional[torch.Tensor] = None
        if dump_evicted_tombstones:
            evicted = self._pop_evicted_key_ids(fqn, dynamic_module, table_name)
            if evicted is not None and evicted.numel() > 0:
                evicted_ids = evicted.to(dtype=torch.int64).unique(sorted=True)
                ids = torch.cat([ids.cpu(), evicted_ids])
        ids = ids.unique(sorted=True)
        feature_name = _feature_name(self._tracker.fqn_to_feature_names.get(fqn, []))
        chunk_rows = _chunk_rows_for_dim(emb_dim, _FIND_BATCH_ROWS)
        num_rows = 0
        num_never_admitted = 0
        for start in range(0, ids.numel(), chunk_rows):
            batch_ids = ids[start : start + chunk_rows].to(tracker_ids.device)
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
                num_rows += self._emit_table_chunk(
                    sink,
                    global_step=global_step,
                    feature_name=feature_name,
                    table_fqn=fqn,
                    key_ids=hit_ids,
                    embeddings=values_cpu,
                    source="model_delta_tracker",
                )
            num_rows += self._append_tombstone_chunks(
                sink,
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
        sink: DeltaChunkSink,
        global_step: int,
        fqn: str,
        tombstone_ids: torch.Tensor,
        emb_dim: int,
    ) -> int:
        """Emit zero-row tombstones for evicted keys in bounded chunks.

        One zero buffer backs every chunk: each emitted ``RawDeltaChunk`` holds
        a zero-copy row-slice view of this storage, so retained tombstone zeros
        stay one chunk-sized buffer regardless of eviction volume. Under INT8
        quantization the zero buffer is quantized once up front and shared the
        same way.

        Args:
            sink: Streaming chunk sink receiving per-table ``RawDeltaChunk``s.
            global_step: Current training step.
            fqn: Dynamic table FQN.
            tombstone_ids: Evicted key ids to tombstone.
            emb_dim: The table's embedding dimension.

        Returns:
            Number of tombstone rows emitted.
        """
        if tombstone_ids.numel() == 0:
            return 0
        feature_name = _feature_name(self._tracker.fqn_to_feature_names.get(fqn, []))
        chunk_rows = min(
            _chunk_rows_for_dim(emb_dim, _TOMBSTONE_CHUNK_ROWS),
            tombstone_ids.numel(),
        )
        zero_rows = np.zeros((chunk_rows, emb_dim), dtype=np.float32)
        pre_quantized = False
        if self._quant_type == DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8:
            zero_rows = quantize_delta_embeddings(zero_rows, feature_name, fqn)
            pre_quantized = True
        tombstone_ids_np = np.ascontiguousarray(
            tombstone_ids.detach().cpu().to(torch.int64).numpy()
        )
        num_rows = 0
        for start in range(0, tombstone_ids_np.shape[0], chunk_rows):
            key_chunk = tombstone_ids_np[start : start + chunk_rows]
            chunk = RawDeltaChunk(
                feature_name=feature_name,
                table_fqn=fqn,
                source="dynamicemb_evicted",
                key_ids=key_chunk,
                embeddings=zero_rows[: key_chunk.shape[0]],
                pre_quantized=pre_quantized,
            )
            sink.emit_chunk(global_step, chunk)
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

    def _emit_table_chunk(
        self,
        sink: DeltaChunkSink,
        global_step: int,
        feature_name: str,
        table_fqn: str,
        key_ids: torch.Tensor,
        embeddings: torch.Tensor,
        source: str,
        pre_quantized: bool = False,
    ) -> int:
        key_ids_cpu = key_ids.detach().cpu().to(torch.int64).contiguous()
        if pre_quantized:
            embeddings_cpu = embeddings.detach().cpu().contiguous()
        else:
            embeddings_cpu = embeddings.detach().cpu().to(torch.float32).contiguous()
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
        chunk = RawDeltaChunk(
            feature_name=feature_name,
            table_fqn=table_fqn,
            source=source,
            key_ids=key_ids_cpu.numpy(),
            embeddings=embeddings_cpu.numpy(),
            pre_quantized=pre_quantized,
        )
        sink.emit_chunk(global_step, chunk)
        return num_rows
