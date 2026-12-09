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

"""Synchronous streaming sinks for delta embedding dumps."""

import os
import threading
import time
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tzrec.protos.train_pb2 import FeatureStoreConfig
from tzrec.utils.logging_util import logger
from tzrec.utils.online_learning.feature_store_util import (
    FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
    FEATURE_STORE_EMBEDDING_TYPE_UINT8,
    FEATURE_STORE_WRITE_MODE,
    FeatureStoreUploadError,
    FeatureStoreUploadSettings,
    FeatureStoreWriter,
)

_FEATURE_STORE_PROGRESS_LOG_INTERVAL_BATCHES = 100
_PROBE_SAMPLE_COUNT = 4

_PARQUET_DICT_COLUMNS = (
    "global_step",
    "rank",
    "world_size",
    "feature_name",
    "table_fqn",
    "source",
)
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


@dataclass(frozen=True)
class DeltaChunk:
    """Compact CPU payload for one homogeneous table slice.

    Data contract:
    - Every row belongs to one logical embedding table (``table_fqn``) with
      uniform embedding width.
    - ``key_ids`` is a 1-D int64 CPU NumPy array; ``embeddings`` is a 2-D CPU
      NumPy array (FP32 when enqueued by the producer; FP32 or QUint8 UINT8
      when passed to sinks after shared worker quantization).
    - ``frozen=True`` prevents field rebinding, not array mutation: once
      enqueued, the producer must not mutate or reuse the backing buffers.
    """

    feature_name: str
    table_fqn: str
    source: str
    key_ids: np.ndarray
    embeddings: np.ndarray

    @property
    def num_rows(self) -> int:
        """Return the number of rows in this chunk."""
        return int(self.key_ids.shape[0])

    @property
    def nbytes(self) -> int:
        """Return the raw CPU byte footprint of keys and embeddings."""
        return int(self.key_ids.nbytes + self.embeddings.nbytes)


class DeltaChunkSink(ABC):
    """Synchronous streaming sink interface driven by ``DeltaEmbeddingDumper``."""

    @abstractmethod
    def begin_step(self, global_step: int) -> None:
        """Prepare per-step state before chunks are written."""

    @abstractmethod
    def write_chunk(self, chunk: DeltaChunk) -> None:
        """Consume one homogeneous table chunk for the active step."""

    @abstractmethod
    def end_step(self) -> None:
        """Commit the active step after all chunks have been written."""

    @abstractmethod
    def abort_step(self) -> None:
        """Clean up uncommitted local state after a failure or cancellation.

        Does not roll back data already sent to remote storage and must safely
        handle partially initialized step state.
        """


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


class ParquetDeltaSink(DeltaChunkSink):
    """Synchronous local Parquet sink with compact encoding and cache release.

    Constant metadata columns are written as ``DictionaryArray`` backed by a
    shared zero-index buffer, dictionary encoding is disabled on high-cardinality
    ``key_id``/``embedding`` columns, statistics are omitted on ``embedding``,
    and ``store_schema=False`` preserves the exact logical schema
    (``_DELTA_DUMP_SCHEMA`` or ``_DELTA_DUMP_QUANT_SCHEMA``) on readback.
    """

    def __init__(
        self,
        output_path_fn: Callable[[int], str],
        rank: int,
        world_size: int,
        schema: pa.Schema,
    ) -> None:
        self._output_path_fn = output_path_fn
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._schema = schema
        self._encoded_schema = _encoded_parquet_schema(schema)
        self._value_type: pa.DataType = schema.field("embedding").type.value_type
        self._expected_dtype = np.dtype(
            np.uint8 if pa.types.is_uint8(self._value_type) else np.float32
        )
        self._zero_codes: Optional[pa.Array] = None
        self._active_step: Optional[int] = None
        self._output_path: Optional[str] = None
        self._tmp_path: Optional[str] = None
        self._file_obj: Optional[Any] = None
        self._writer: Optional[pq.ParquetWriter] = None

    def begin_step(self, global_step: int) -> None:
        """Prepare per-step state; the temp file is opened lazily on first write."""
        self._active_step = int(global_step)
        self._output_path = None
        self._tmp_path = None
        self._file_obj = None
        self._writer = None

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
            # Constant columns share a single-entry dictionary; key_id and
            # embedding skip dictionary/stats overhead while store_schema=False
            # keeps readers seeing the logical non-dictionary Parquet schema.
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

    def _chunk_to_table(self, global_step: int, chunk: DeltaChunk) -> pa.Table:
        embeddings = chunk.embeddings
        if embeddings.dtype != self._expected_dtype:
            raise ValueError(
                f"ParquetDeltaSink dtype mismatch for {chunk.table_fqn!r}: "
                f"expected={self._expected_dtype}, actual={embeddings.dtype}"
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
            np.ascontiguousarray(embeddings).reshape(-1), type=self._value_type
        )
        embedding_col = pa.ListArray.from_arrays(
            pa.array(offsets, type=pa.int32()), emb_values
        )
        key_col = pa.array(np.ascontiguousarray(chunk.key_ids), type=pa.int64())
        return pa.Table.from_arrays(
            [*constants[:5], key_col, embedding_col, constants[5]],
            schema=self._encoded_schema,
        )

    def write_chunk(self, chunk: DeltaChunk) -> None:
        """Encode and stream one ``DeltaChunk`` as a Parquet row group."""
        if chunk.num_rows == 0:
            return
        if self._active_step is None:
            raise RuntimeError("ParquetDeltaSink.begin_step() must precede write_chunk")
        writer = self._open_writer(self._active_step)
        writer.write_table(self._chunk_to_table(self._active_step, chunk))

    def end_step(self) -> None:
        """Flush, release file page cache, and atomically rename the shard.

        Only the end-of-file sync and advisory cache release are performed:
        write-once delta shards otherwise compete with RocksDB hot SST pages in
        the OS page cache, while sliding mid-write drops regressed NAS replay
        throughput. All real I/O errors propagate; only ``posix_fadvise`` is
        best-effort. Atomic rename prevents exposing partial files (without
        adding a parent-directory fsync transaction).
        """
        if self._active_step is None:
            return
        global_step = self._active_step
        try:
            if self._writer is None:
                if self._world_size <= 1:
                    self._active_step = None
                    return
                writer = self._open_writer(global_step)
                writer.write_table(self._encoded_schema.empty_table())
            assert self._writer is not None
            assert self._file_obj is not None
            assert self._tmp_path is not None
            assert self._output_path is not None

            writer = self._writer
            self._writer = None
            writer.close()

            file_obj = self._file_obj
            file_obj.flush()
            fd = file_obj.fileno()
            if hasattr(os, "fdatasync"):
                os.fdatasync(fd)
            else:
                os.fsync(fd)
            if hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    # Advisory cache release is best-effort across filesystems.
                    pass
            self._file_obj = None
            file_obj.close()

            os.replace(self._tmp_path, self._output_path)
            self._tmp_path = None
            self._output_path = None
            self._active_step = None
        except BaseException:
            self.abort_step()
            raise

    def abort_step(self) -> None:
        """Close any open handles and remove the uncommitted temporary shard."""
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


class FeatureStoreDeltaSink(DeltaChunkSink):
    """Synchronous per-rank FeatureStore delta sink driven by the dumper worker.

    Each chunk is uploaded independently via :meth:`FeatureStoreWriter.write_chunk`
    using ``MERGE`` mode and bounded SDK worker windows. Probe rows (exact wire
    PK/SK, CRC32 of uploaded value bytes, encoding) are collected per step for
    the downstream dense/sparse publish gate.
    """

    def __init__(
        self,
        config: FeatureStoreConfig,
        embedding_dimensions: Mapping[str, int],
        embedding_field_type: str = FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
        rank: int = 0,
        world_size: int = 1,
        manage_remote_view: bool = True,
        clock_ms: Optional[Callable[[], int]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        self._writer = FeatureStoreWriter(
            config,
            embedding_dimensions,
            embedding_field_type,
            manage_remote_view=manage_remote_view,
            clock_ms=clock_ms,
        )
        self._settings = self._writer.settings
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._manage_remote_view = bool(manage_remote_view)
        self._embedding_field_type = embedding_field_type
        self._cancel_event = cancel_event
        self._active_step: Optional[int] = None
        self._step_rows = 0
        self._step_batches = 0
        self._step_started_at = 0.0
        self._next_progress_batch = _FEATURE_STORE_PROGRESS_LOG_INTERVAL_BATCHES
        self._logged_first_window = False
        self._primary_probes: List[Dict[str, Any]] = []
        self._fallback_probes: List[Dict[str, Any]] = []
        self._seen_probe_pks: Set[str] = set()
        self._last_step_rows = 0
        self._last_step_probes: List[Dict[str, Any]] = []

    @property
    def settings(self) -> FeatureStoreUploadSettings:
        """Return validated FeatureStore upload settings."""
        return self._settings

    def open_for_training(self) -> None:
        """Run the rank-zero view rendezvous and open the SDK handle on startup.

        Executed on the training thread during ``DeltaEmbeddingDumper.start()``
        before the worker thread starts so control-plane creation and the
        distributed barrier stay in lockstep across ranks.
        """
        start_error: Optional[BaseException] = None
        if self._manage_remote_view:
            try:
                self._writer.open()
            except BaseException as exc:
                self.close_writer(suppress_errors=True)
                start_error = exc
        if self._world_size > 1:
            import torch.distributed as dist

            if not (dist.is_available() and dist.is_initialized()):
                raise RuntimeError(
                    "distributed FeatureStore delta dump requires an "
                    "initialized process group"
                )
            dist.barrier()
        if start_error is not None:
            raise start_error.with_traceback(start_error.__traceback__)
        try:
            self._writer.open()
        except BaseException:
            self.close_writer(suppress_errors=True)
            raise
        logger.info(
            "FeatureStore delta sink opened: project=%s feature_view=%s "
            "version=%s rank=%s",
            self._settings.project_name,
            self._settings.feature_view_name,
            self._settings.version,
            self._rank,
        )

    def close_writer(self, suppress_errors: bool = False) -> None:
        """Close the owned SDK handle (called on worker exit or startup error)."""
        try:
            self._writer.close()
        except FeatureStoreUploadError as exc:
            if not suppress_errors:
                raise
            logger.error(
                "Failed to close FeatureStore SDK writer cleanly (%s)",
                type(exc.__cause__).__name__,
            )

    def begin_step(self, global_step: int) -> None:
        """Reset per-step counters and probe accumulators for ``global_step``."""
        self._active_step = int(global_step)
        self._step_rows = 0
        self._step_batches = 0
        self._step_started_at = time.monotonic()
        self._next_progress_batch = _FEATURE_STORE_PROGRESS_LOG_INTERVAL_BATCHES
        self._logged_first_window = False
        self._primary_probes.clear()
        self._fallback_probes.clear()
        self._seen_probe_pks.clear()

    def _on_window_flushed(self, num_rows: int, num_batches: int) -> None:
        del num_rows
        self._step_batches += num_batches
        if (
            not self._logged_first_window
            or self._step_batches >= self._next_progress_batch
        ):
            log_progress = logger.info if self._logged_first_window else logger.debug
            log_progress(
                "FeatureStore delta upload progress: step=%s "
                "batches=%s elapsed_secs=%.1f",
                self._active_step,
                self._step_batches,
                time.monotonic() - self._step_started_at,
            )
            self._logged_first_window = True
            while self._next_progress_batch <= self._step_batches:
                self._next_progress_batch += (
                    _FEATURE_STORE_PROGRESS_LOG_INTERVAL_BATCHES
                )

    def write_chunk(self, chunk: DeltaChunk) -> None:
        """Validate, upload, flush, and sample probes for one ``DeltaChunk``."""
        if chunk.num_rows == 0:
            return
        if self._active_step is None:
            raise RuntimeError(
                "FeatureStoreDeltaSink.begin_step() must precede write_chunk"
            )
        remapped_fqn = self._writer.write_chunk(
            chunk.table_fqn,
            chunk.key_ids,
            chunk.embeddings,
            write_mode=FEATURE_STORE_WRITE_MODE,
            max_in_flight_batches=None,
            refresh_ts_on_retry=True,
            cancel_event=self._cancel_event,
            on_window_flushed=self._on_window_flushed,
            context=f" delta step={self._active_step}",
        )
        self._collect_chunk_probes(
            remapped_fqn,
            chunk.key_ids,
            chunk.embeddings,
            chunk.source,
        )
        self._step_rows += chunk.num_rows

    def end_step(self) -> None:
        """Finalize step probes and log completion for the active step."""
        if self._active_step is None:
            return
        step = self._active_step
        self._last_step_rows = self._step_rows
        self._last_step_probes = (self._primary_probes + self._fallback_probes)[
            :_PROBE_SAMPLE_COUNT
        ]
        if self._step_rows > 0:
            logger.info(
                "FeatureStore delta upload completed: step=%s "
                "batches=%s elapsed_secs=%.1f",
                step,
                self._step_batches,
                time.monotonic() - self._step_started_at,
            )
        self._active_step = None

    def abort_step(self) -> None:
        """Discard uncommitted per-step state without remote rollback."""
        self._active_step = None
        self._step_rows = 0
        self._step_batches = 0
        self._primary_probes.clear()
        self._fallback_probes.clear()
        self._seen_probe_pks.clear()

    def last_step_probes(self) -> Tuple[int, List[Dict[str, Any]]]:
        """Return ``(num_rows, probes)`` from the most recently ended step."""
        return self._last_step_rows, list(self._last_step_probes)

    def _collect_chunk_probes(
        self,
        remapped_fqn: str,
        key_ids: np.ndarray,
        embeddings: np.ndarray,
        source: str,
    ) -> None:
        """Sample up to ``_PROBE_SAMPLE_COUNT`` non-tombstone probe rows."""
        if (
            source == "dynamicemb_evicted"
            or key_ids.shape[0] == 0
            or len(self._primary_probes) >= _PROBE_SAMPLE_COUNT
        ):
            return
        encoding = (
            "int8"
            if self._embedding_field_type == FEATURE_STORE_EMBEDDING_TYPE_UINT8
            else "fp32"
        )
        start_idx = 0
        if remapped_fqn not in self._seen_probe_pks:
            self._seen_probe_pks.add(remapped_fqn)
            self._primary_probes.append(
                {
                    "pk": remapped_fqn,
                    "sk": int(key_ids[0]),
                    "crc32": "%08x" % zlib.crc32(embeddings[0].tobytes()),
                    "encoding": encoding,
                }
            )
            start_idx = 1
        needed = (
            _PROBE_SAMPLE_COUNT - len(self._primary_probes) - len(self._fallback_probes)
        )
        for i in range(
            start_idx, min(int(key_ids.shape[0]), start_idx + max(0, needed))
        ):
            self._fallback_probes.append(
                {
                    "pk": remapped_fqn,
                    "sk": int(key_ids[i]),
                    "crc32": "%08x" % zlib.crc32(embeddings[i].tobytes()),
                    "encoding": encoding,
                }
            )
