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

"""Shared FeatureStore writing and distinct full/delta upload lifecycles."""

import os
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    Union,
    cast,
)

import numpy as np
import pyarrow as pa

from tzrec.protos.train_pb2 import FeatureStoreConfig
from tzrec.utils.checkpoint_util import remap_input_tile_user_key
from tzrec.utils.logging_util import logger
from tzrec.utils.quant_util import (
    DISTRIBUTED_SPARSE_QUANT_SCALE_OFFSET_BYTES,
    DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS,
    distributed_quantize_embeddings,
)
from tzrec.utils.sparse_embedding_contract import SPARSE_EMBEDDING_INVALID_KEY

FEATURE_STORE_PK_FIELD = "embedding_name"
FEATURE_STORE_SK_FIELD = "key_id"
FEATURE_STORE_VALUE_FIELD = "embedding"
FEATURE_STORE_WRITE_MODE = "MERGE"
FEATURE_STORE_SDK_BATCH_SIZE = 1000
FEATURE_STORE_UPLOAD_FORMAT_DEFAULT = "ARROW"
FEATURE_STORE_UPLOAD_FORMATS = ("ARROW", "JSON")
FEATURE_STORE_SHARD_HASH_MODES = ("pk", "pk_sk")
FEATURE_STORE_EMBEDDING_TYPE_FLOAT = "ARRAY<FLOAT>"
FEATURE_STORE_EMBEDDING_TYPE_UINT8 = "ARRAY<UINT8>"
FEATURE_STORE_EMBEDDING_TYPES = (
    FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
    FEATURE_STORE_EMBEDDING_TYPE_UINT8,
)

# Default FeatureStore entity used when a DynamicEmbedding FeatureView has to be
# created. The entity is provisioned on demand by the rank-zero uploader, so
# users never configure it; the join_id only needs to be a stable non-empty key.
FEATURE_STORE_DEFAULT_ENTITY_NAME = "default_dynemb_entity"
FEATURE_STORE_DEFAULT_ENTITY_JOIN_ID = "default_dynemb_join_id"

_FEATURE_STORE_PROGRESS_LOG_INTERVAL_BATCHES = 100
_PROBE_SAMPLE_COUNT = 4
_MAX_BATCH_BYTES = 8 * 1024 * 1024
_BATCH_OVERHEAD_BYTES = 4096
_DEFAULT_MAX_INFLIGHT_BYTES = 2 * 1024 * 1024 * 1024


@dataclass(frozen=True)
class RawDeltaChunk:
    """Compact CPU payload for one homogeneous table slice before sink encoding."""

    feature_name: str
    table_fqn: str
    source: str
    key_ids: np.ndarray
    embeddings: np.ndarray
    pre_quantized: bool = False

    @property
    def num_rows(self) -> int:
        """Return the number of rows in this chunk."""
        return int(self.key_ids.shape[0])

    @property
    def nbytes(self) -> int:
        """Return the raw CPU byte footprint of keys and embeddings."""
        return int(self.key_ids.nbytes + self.embeddings.nbytes)


class DeltaChunkSink(Protocol):
    """Streaming sink interface consumed by ``DeltaEmbeddingDumper``."""

    def begin_step(self, global_step: int) -> None:
        """Start a new dump step before chunks are emitted."""

    def emit_chunk(self, global_step: int, chunk: RawDeltaChunk) -> None:
        """Accept one homogeneous table chunk for ``global_step``."""

    def end_step(self, global_step: int, num_rows: int) -> Optional[str]:
        """Finalize ``global_step`` and return any local output path."""

    def abort_step(self, global_step: int) -> None:
        """Discard an incomplete step after a producer-side error."""

    def check_error(self) -> None:
        """Raise any asynchronous background sink error."""

    def close(self, raise_on_error: bool = True, drain: bool = True) -> None:
        """Release sink resources, optionally draining pending work."""


def quantize_delta_embeddings(
    embeddings: np.ndarray,
    feature_name: str,
    table_fqn: str,
) -> np.ndarray:
    """Quantize a 2-D FP32 delta embedding chunk to QUint8RowwiseF16.

    Args:
        embeddings: Two-dimensional float32 array of shape ``(rows, emb_dim)``.
        feature_name: Feature name label used in error messages.
        table_fqn: Table FQN used in error messages.

    Returns:
        Quantized two-dimensional uint8 array including scale/offset trailer.
    """
    emb_dim = int(embeddings.shape[1])
    try:
        return distributed_quantize_embeddings(
            embeddings,
            emb_dim,
            feature_name,
            DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS[0],
        )
    except ValueError as e:
        # quant_util errors address the distributed-export DIST_QUANT
        # switch; delta dump quantization is toggled by quant_type.
        raise ValueError(
            "Delta embedding dump INT8 quantization failed for "
            f"feature '{feature_name}' (table '{table_fqn}'): {e}. "
            "Disable delta dump quantization by setting "
            "delta_embedding_dump_config.quant_type to "
            "DELTA_EMBEDDING_QUANT_NONE."
        ) from e


@dataclass(frozen=True)
class _BeginStep:
    global_step: int


@dataclass(frozen=True)
class _RawChunkItem:
    global_step: int
    chunk: RawDeltaChunk


@dataclass(frozen=True)
class _EndStep:
    global_step: int
    num_rows: int


@dataclass(frozen=True)
class _AbortStep:
    global_step: int


@dataclass(frozen=True)
class _TableStep:
    global_step: int
    table: pa.Table


_QueueItem = Union[_BeginStep, _RawChunkItem, _EndStep, _AbortStep, _TableStep]


@dataclass(frozen=True)
class _WindowSubBatch:
    remapped_fqn: str
    key_ids: np.ndarray
    embeddings: np.ndarray
    release_bytes: int


@dataclass(frozen=True)
class _EmbeddingBatch:
    """Decoded view of one embedding RecordBatch shared by both upload paths.

    PK values are pre-remapped (INPUT_TILE=3 user-side keys -> non-user twin
    keys); the raw table_fqn is retained only for contract/dimension checks.
    """

    num_rows: int
    remapped_fqns: List[str]
    key_ids: np.ndarray
    embedding_column: pa.Array
    flat_embeddings: np.ndarray
    offsets: np.ndarray


class FeatureStoreUploadError(RuntimeError):
    """Safe, credential-free error propagated from a FeatureStore upload."""


class _UploadAborted(RuntimeError):
    """Internal control flow for abnormal, non-draining shutdown."""


@dataclass(frozen=True)
class FeatureStoreUploadSettings:
    """Validated immutable settings copied from the runtime protobuf."""

    region: str
    endpoint: str
    project_name: str
    feature_view_name: str
    feature_view_ttl_secs: int
    feature_view_shard_count: int
    feature_view_replication_count: int
    feature_view_shard_hash_mode: str
    version: str
    upload_batch_size: int
    max_workers: int
    max_retries: int
    retry_backoff_secs: int
    shutdown_timeout_secs: int
    max_pending_steps: int
    poll_interval_secs: int
    upload_format: str
    test_mode: bool

    @classmethod
    def from_proto(cls, config: FeatureStoreConfig) -> "FeatureStoreUploadSettings":
        """Validate configuration without resolving credentials."""
        initialization_errors = config.FindInitializationErrors()
        if initialization_errors:
            raise ValueError(
                "feature_store_config is missing required fields: "
                + ", ".join(initialization_errors)
            )
        region = config.region or os.environ.get("ALIBABA_CLOUD_REGION", "")
        endpoint = config.endpoint

        if not region:
            raise ValueError(
                "feature_store_config.region must not be empty "
                "(it may come from ALIBABA_CLOUD_REGION)"
            )
        project_name = config.project_name.strip()
        feature_view_name = config.feature_view_name.strip()
        version = config.version.strip()
        if not project_name:
            raise ValueError("feature_store_config.project_name must not be empty")
        if not feature_view_name:
            raise ValueError("feature_store_config.feature_view_name must not be empty")
        if not version or version == "default":
            raise ValueError(
                "feature_store_config.version must be an explicit non-default version"
            )

        positive_values = {
            "feature_view_ttl_secs": int(config.feature_view_ttl_secs),
            "upload_batch_size": int(config.upload_batch_size),
            "max_workers": int(config.max_workers),
            "max_retries": int(config.max_retries),
            "shutdown_timeout_secs": int(config.shutdown_timeout_secs),
            "max_pending_steps": int(config.max_pending_steps),
            "poll_interval_secs": int(config.poll_interval_secs),
        }
        for name, value in positive_values.items():
            if value <= 0:
                raise ValueError(f"feature_store_config.{name} must be > 0")
        feature_view_shard_count = int(config.feature_view_shard_count)
        if not 1 <= feature_view_shard_count <= 20:
            raise ValueError(
                "feature_store_config.feature_view_shard_count must be in [1, 20]"
            )
        feature_view_replication_count = int(config.feature_view_replication_count)
        if not 1 <= feature_view_replication_count <= 3:
            raise ValueError(
                "feature_store_config.feature_view_replication_count must be in [1, 3]"
            )
        feature_view_shard_hash_mode = (
            config.feature_view_shard_hash_mode.strip().lower()
        )
        if feature_view_shard_hash_mode not in FEATURE_STORE_SHARD_HASH_MODES:
            raise ValueError(
                "feature_store_config.feature_view_shard_hash_mode must be one of "
                f"{FEATURE_STORE_SHARD_HASH_MODES}, got "
                f"{feature_view_shard_hash_mode!r}"
            )
        if positive_values["upload_batch_size"] > FEATURE_STORE_SDK_BATCH_SIZE:
            raise ValueError(
                "feature_store_config.upload_batch_size must be <= "
                f"{FEATURE_STORE_SDK_BATCH_SIZE} so one publish timestamp maps to "
                "exactly one FeatureStore SDK HTTP batch"
            )

        upload_format = (
            (config.upload_format or FEATURE_STORE_UPLOAD_FORMAT_DEFAULT)
            .strip()
            .upper()
        )
        if upload_format not in FEATURE_STORE_UPLOAD_FORMATS:
            raise ValueError(
                "feature_store_config.upload_format must be one of "
                f"{FEATURE_STORE_UPLOAD_FORMATS}, got {upload_format!r}"
            )
        return cls(
            region=region,
            endpoint=endpoint,
            project_name=project_name,
            feature_view_name=feature_view_name,
            feature_view_ttl_secs=positive_values["feature_view_ttl_secs"],
            feature_view_shard_count=feature_view_shard_count,
            feature_view_replication_count=feature_view_replication_count,
            feature_view_shard_hash_mode=feature_view_shard_hash_mode,
            version=version,
            upload_batch_size=positive_values["upload_batch_size"],
            max_workers=positive_values["max_workers"],
            max_retries=positive_values["max_retries"],
            retry_backoff_secs=int(config.retry_backoff_secs),
            shutdown_timeout_secs=positive_values["shutdown_timeout_secs"],
            max_pending_steps=positive_values["max_pending_steps"],
            poll_interval_secs=positive_values["poll_interval_secs"],
            upload_format=upload_format,
            test_mode=bool(config.test_mode),
        )


class FeatureStoreWriter:
    """Own one SDK writer and validate batches shared by full and delta uploads.

    Callers own retry boundaries, timestamps used for each attempt, and upload
    lifecycles. Closing drains the SDK handle; reopening keeps the timestamp
    allocator monotonic for the lifetime of this writer.
    """

    def __init__(
        self,
        config: FeatureStoreConfig,
        embedding_dimensions: Mapping[str, int],
        embedding_field_type: str = FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
        manage_remote_view: bool = True,
        clock_ms: Optional[Callable[[], int]] = None,
    ) -> None:
        """Prepare an independent SDK handle using stored embedding dimensions.

        Dimensions include any quantization trailer bytes. Each uploader owns
        its writer and serializes access to the SDK handle.
        """
        self.settings = FeatureStoreUploadSettings.from_proto(config)
        self._manage_remote_view = bool(manage_remote_view)
        self._embedding_dimensions = {
            str(name): int(dimension)
            for name, dimension in embedding_dimensions.items()
        }
        if embedding_field_type not in FEATURE_STORE_EMBEDDING_TYPES:
            raise ValueError(
                "embedding_field_type must be one of "
                f"{FEATURE_STORE_EMBEDDING_TYPES}, got {embedding_field_type!r}"
            )
        self._embedding_field_type = embedding_field_type
        self._credentials_client = self._create_credentials_client()
        self._clock_ms = clock_ms or (lambda: time.time_ns() // 1_000_000)
        self._last_publish_ts = 0
        self._view = None
        self.max_workers = 1
        self._cached_pk: Optional[Tuple[str, int, pa.Array]] = None
        self._cached_offsets: Optional[Tuple[int, int, pa.Array]] = None

    def allocate_timestamp_range(self, batch_count: int) -> Tuple[int, int]:
        """Allocate a rank-locally monotonic timestamp range (in-memory only).

        Per-rank monotonicity is sufficient for Next-Ts incremental readers:
        sharding is fixed for the lifetime of the process, so every key is
        always republished by the same rank with a strictly newer timestamp.
        """
        reserved = max(batch_count, 1)
        range_start = max(int(self._clock_ms()), self._last_publish_ts + 1, 1)
        range_end = range_start + reserved - 1
        self._last_publish_ts = range_end
        return range_start, range_end

    def submit_batch(
        self,
        batch: pa.RecordBatch,
        ts: int,
        write_mode: str,
    ) -> int:
        """Validate, build, and submit one batch; return submitted rows (0 skip).

        Dispatches on upload_format: ARROW streams a columnar RecordBatch through
        write_features_arrow(); JSON falls back to the per-row write_features()
        payload. Both reuse validate_batch so invariants are identical.
        """
        self.open()
        view = self._view
        if self.settings.upload_format == FEATURE_STORE_UPLOAD_FORMAT_DEFAULT:
            wire_batch, num_rows = self._validate_and_build_arrow_batch(batch)
            if num_rows == 0:
                return 0
            view.write_features_arrow(
                batch=wire_batch,
                version=self.settings.version,
                write_mode=write_mode,
                ts=ts,
            )
        else:
            payload = self._validate_and_build_payload(batch)
            num_rows = len(payload)
            if num_rows == 0:
                return 0
            view.write_features(
                data=payload,
                version=self.settings.version,
                write_mode=write_mode,
                ts=ts,
            )
        return num_rows

    def validate_raw_chunk(
        self,
        table_fqn: str,
        key_ids: np.ndarray,
        embeddings: np.ndarray,
    ) -> str:
        """Validate one homogeneous single-table chunk and return its remapped PK.

        Enforces the exact same contract invariants as :meth:`validate_batch`
        once per table chunk instead of per 1,000-row RecordBatch.

        Args:
            table_fqn: Raw table FQN from the sparse model contract.
            key_ids: One-dimensional int64 serving keys.
            embeddings: Two-dimensional float32 or uint8 embedding matrix.

        Returns:
            Remapped FeatureStore PK string for ``table_fqn``.

        Raises:
            ValueError: On empty or unknown ``table_fqn``, invalid dtype/shape,
                reserved ``key_id=-1``, NaN/Inf embeddings, or dimension mismatch.
        """
        if not table_fqn:
            raise ValueError("embedding batch table_fqn must not be empty")
        if table_fqn not in self._embedding_dimensions:
            raise ValueError(
                "embedding batch table_fqn is absent from model contract: "
                f"{table_fqn!r}"
            )
        if key_ids.ndim != 1 or key_ids.dtype != np.dtype(np.int64):
            raise ValueError("embedding batch key_ids must be 1-D int64")
        if embeddings.ndim != 2 or embeddings.shape[0] != key_ids.shape[0]:
            raise ValueError(
                "embedding batch key_ids and embeddings row count mismatch: "
                f"key_ids={key_ids.shape[0]}, embeddings={embeddings.shape}"
            )
        expected_dtype = np.dtype(
            np.uint8
            if self._embedding_field_type == FEATURE_STORE_EMBEDDING_TYPE_UINT8
            else np.float32
        )
        if embeddings.dtype != expected_dtype:
            raise ValueError(
                f"embedding batch dtype mismatch for {table_fqn!r}: "
                f"expected={expected_dtype}, actual={embeddings.dtype}"
            )
        expected_dim = self._embedding_dimensions[table_fqn]
        actual_dim = int(embeddings.shape[1])
        if actual_dim != expected_dim:
            raise ValueError(
                f"delta embedding dimension mismatch for {table_fqn!r}: "
                f"expected={expected_dim}, actual={actual_dim}"
            )
        if key_ids.shape[0] > 0:
            if bool((key_ids == SPARSE_EMBEDDING_INVALID_KEY).any()):
                raise ValueError(
                    "embedding batch key_id=-1 is reserved as the Processor/"
                    "NvEmbeddings invalid-key sentinel"
                )
            if np.issubdtype(embeddings.dtype, np.floating) and not bool(
                np.isfinite(embeddings).all()
            ):
                raise ValueError("embedding batch contains NaN or Inf")
        return remap_input_tile_user_key(table_fqn)

    def submit_raw_subbatch(
        self,
        remapped_fqn: str,
        key_ids: np.ndarray,
        embeddings: np.ndarray,
        ts: int,
        write_mode: str,
    ) -> int:
        """Build and submit one pre-validated homogeneous sub-batch.

        Args:
            remapped_fqn: Remapped PK string returned by :meth:`validate_raw_chunk`.
            key_ids: Slice of 1-D int64 keys for this HTTP batch.
            embeddings: Slice of 2-D float32/uint8 embeddings for this HTTP batch.
            ts: Monotonic publish timestamp for this HTTP batch.
            write_mode: FeatureStore write mode (e.g. ``MERGE``).

        Returns:
            Number of rows submitted (0 if empty).
        """
        num_rows = int(key_ids.shape[0])
        if num_rows == 0:
            return 0
        self.open()
        view = self._view
        if self.settings.upload_format == FEATURE_STORE_UPLOAD_FORMAT_DEFAULT:
            dim = int(embeddings.shape[1])
            cached_pk = self._cached_pk
            if (
                cached_pk is None
                or cached_pk[0] != remapped_fqn
                or cached_pk[1] < num_rows
            ):
                alloc_rows = max(num_rows, self.settings.upload_batch_size)
                pk_arr = pa.array([remapped_fqn] * alloc_rows, type=pa.string())
                cached_pk = (remapped_fqn, alloc_rows, pk_arr)
                self._cached_pk = cached_pk
            pk_column = cached_pk[2].slice(0, num_rows)

            cached_offsets = self._cached_offsets
            if (
                cached_offsets is None
                or cached_offsets[0] != dim
                or cached_offsets[1] < num_rows
            ):
                alloc_rows = max(num_rows, self.settings.upload_batch_size)
                off_arr = pa.array(
                    np.arange(alloc_rows + 1, dtype=np.int32) * dim,
                    type=pa.int32(),
                )
                cached_offsets = (dim, alloc_rows, off_arr)
                self._cached_offsets = cached_offsets
            offsets = cached_offsets[2].slice(0, num_rows + 1)

            value_type = (
                pa.uint8()
                if self._embedding_field_type == FEATURE_STORE_EMBEDDING_TYPE_UINT8
                else pa.float32()
            )
            flat_values = pa.array(
                np.ascontiguousarray(embeddings).reshape(-1), type=value_type
            )
            embedding_column = pa.ListArray.from_arrays(offsets, flat_values)
            sk_column = pa.array(np.ascontiguousarray(key_ids), type=pa.int64())
            wire_batch = pa.RecordBatch.from_arrays(
                [pk_column, sk_column, embedding_column],
                names=[
                    FEATURE_STORE_PK_FIELD,
                    FEATURE_STORE_SK_FIELD,
                    FEATURE_STORE_VALUE_FIELD,
                ],
            )
            view.write_features_arrow(
                batch=wire_batch,
                version=self.settings.version,
                write_mode=write_mode,
                ts=ts,
            )
        else:
            payload = [
                {
                    FEATURE_STORE_PK_FIELD: remapped_fqn,
                    FEATURE_STORE_SK_FIELD: int(key_ids[i]),
                    FEATURE_STORE_VALUE_FIELD: embeddings[i].copy(),
                }
                for i in range(num_rows)
            ]
            view.write_features(
                data=payload,
                version=self.settings.version,
                write_mode=write_mode,
                ts=ts,
            )
        return num_rows

    def validate_batch(self, batch: pa.RecordBatch) -> _EmbeddingBatch:
        """Validate one embedding batch and decode it for payload construction.

        Enforces the table_fqn / key_id / embedding / dimension invariants shared
        by the JSON and Arrow upload paths. PK values are pre-remapped here
        (INPUT_TILE=3 user-side keys -> non-user twin keys); dimension checks key
        against the raw table_fqn, which is how the model contract is indexed.

        Args:
            batch: Embedding rows with table_fqn, key_id, and embedding columns.

        Returns:
            Decoded _EmbeddingBatch; num_rows==0 when the batch carries no rows.

        Raises:
            ValueError: On empty table_fqn, contract mismatch, reserved
                key_id=-1, NaN/Inf embeddings, or dimension mismatch.
        """
        num_rows = batch.num_rows
        if num_rows == 0:
            return _EmbeddingBatch(
                num_rows=0,
                remapped_fqns=[],
                key_ids=np.empty(0, dtype=np.int64),
                embedding_column=batch.column("embedding"),
                flat_embeddings=np.empty(0, dtype=np.float32),
                offsets=np.array([0], dtype=np.int32),
            )
        table_fqns = batch.column("table_fqn").to_pylist()
        for table_fqn in set(table_fqns):
            if not table_fqn:
                raise ValueError("embedding batch table_fqn must not be empty")
            if table_fqn not in self._embedding_dimensions:
                raise ValueError(
                    "embedding batch table_fqn is absent from model contract: "
                    f"{table_fqn!r}"
                )

        key_ids = batch.column("key_id").to_numpy(zero_copy_only=False)
        if bool((key_ids == SPARSE_EMBEDDING_INVALID_KEY).any()):
            raise ValueError(
                "embedding batch key_id=-1 is reserved as the Processor/"
                "NvEmbeddings invalid-key sentinel"
            )

        embedding_column = cast(pa.ListArray, batch.column("embedding"))
        offsets = embedding_column.offsets.to_numpy()
        flat_embeddings = embedding_column.values.to_numpy(zero_copy_only=False)
        # A sliced ListArray shares the whole chunk's child buffer, so scanning
        # flat_embeddings in full would re-scan the chunk on every batch. Bound
        # the NaN/Inf check to this batch's value range [offsets[0], offsets[-1]).
        value_start = int(offsets[0])
        value_end = int(offsets[-1])
        if not bool(np.isfinite(flat_embeddings[value_start:value_end]).all()):
            raise ValueError("embedding batch contains NaN or Inf")
        lengths = np.diff(offsets)
        expected_dims = np.array(
            [self._embedding_dimensions[fqn] for fqn in table_fqns],
            dtype=lengths.dtype,
        )
        bad_rows = np.flatnonzero(lengths != expected_dims)
        if bad_rows.size > 0:
            row = int(bad_rows[0])
            raise ValueError(
                f"delta embedding dimension mismatch for {table_fqns[row]!r}: "
                f"expected={int(expected_dims[row])}, "
                f"actual={int(lengths[row])}"
            )

        remap_cache = {fqn: remap_input_tile_user_key(fqn) for fqn in set(table_fqns)}
        remapped_fqns = [remap_cache[fqn] for fqn in table_fqns]
        return _EmbeddingBatch(
            num_rows=num_rows,
            remapped_fqns=remapped_fqns,
            key_ids=key_ids,
            embedding_column=embedding_column,
            flat_embeddings=flat_embeddings,
            offsets=offsets,
        )

    def _validate_and_build_payload(
        self,
        batch: pa.RecordBatch,
    ) -> List[Dict[str, Any]]:
        """Validate one embedding batch and build the JSON SDK payload."""
        delta = self.validate_batch(batch)
        if delta.num_rows == 0:
            return []
        return [
            {
                FEATURE_STORE_PK_FIELD: delta.remapped_fqns[i],
                FEATURE_STORE_SK_FIELD: int(delta.key_ids[i]),
                FEATURE_STORE_VALUE_FIELD: delta.flat_embeddings[
                    int(delta.offsets[i]) : int(delta.offsets[i + 1])
                ].copy(),
            }
            for i in range(delta.num_rows)
        ]

    def _validate_and_build_arrow_batch(
        self,
        batch: pa.RecordBatch,
    ) -> Tuple[Optional[pa.RecordBatch], int]:
        """Validate one embedding batch and build the Arrow IPC wire batch.

        Returns a RecordBatch with the configured PK/SK/embedding field names so
        the SDK remaps them to its wire (pk/sk/embedding) columns. The embedding
        column is reused zero-copy; only the string PK column and the int64 SK
        column are rebuilt, avoiding the JSON path's per-row embedding deep-copy.
        """
        delta = self.validate_batch(batch)
        if delta.num_rows == 0:
            return None, 0
        pk_column = pa.array(delta.remapped_fqns, type=pa.string())
        sk_column = pa.array(delta.key_ids, type=pa.int64())
        wire_batch = pa.RecordBatch.from_arrays(
            [pk_column, sk_column, delta.embedding_column],
            names=[
                FEATURE_STORE_PK_FIELD,
                FEATURE_STORE_SK_FIELD,
                FEATURE_STORE_VALUE_FIELD,
            ],
        )
        return wire_batch, delta.num_rows

    @staticmethod
    def _create_credentials_client() -> Any:
        """Create the Alibaba Cloud credential provider (default chain)."""
        try:
            from alibabacloud_credentials.client import Client as CredClient
        except ImportError as exc:
            raise RuntimeError(
                "alibabacloud_credentials is required when feature_store_config "
                "is set; install it via: pip install alibabacloud_credentials"
            ) from exc
        return CredClient()

    def _create_client(self) -> Any:
        """Construct a FeatureStoreClient with refreshed credentials.

        Single seam for credential resolution and client construction; tests
        patch this method to inject a fake client.
        """
        try:
            from feature_store_py import FeatureStoreClient
        except ImportError as exc:
            raise RuntimeError(
                "feature_store_py is required when feature_store_config is set"
            ) from exc
        credential = self._credentials_client.get_credential()
        return FeatureStoreClient(
            access_key_id=credential.access_key_id,
            access_key_secret=credential.access_key_secret,
            region=self.settings.region or None,
            endpoint=self.settings.endpoint or None,
            security_token=credential.security_token or None,
            featuredb_username=os.environ.get("FEATUREDB_USERNAME") or None,
            featuredb_password=os.environ.get("FEATUREDB_PASSWORD") or None,
            test_mode=self.settings.test_mode,
        )

    def open(self) -> None:
        """Open or create the view and validate its schema and SDK limits."""
        if self._view is not None:
            return
        client = self._create_client()
        project = client.get_project(self.settings.project_name)
        if project is None:
            raise RuntimeError("configured FeatureStore project was not found")
        try:
            view = self._get_or_create_view(project)
        except TypeError as exc:
            raise RuntimeError(
                "failed to open or create configured DynamicEmbedding FeatureView: "
                "ensure feature_store_py supports max_workers, "
                "embedding_field_type, and shard_hash_mode; use "
                "feature_store_py >= 2.2.12 as pinned in requirements/runtime.txt"
            ) from exc
        self._view = view
        actual_fields = (view.pk_field, view.sk_field, view.embedding_field)
        expected_fields = (
            FEATURE_STORE_PK_FIELD,
            FEATURE_STORE_SK_FIELD,
            FEATURE_STORE_VALUE_FIELD,
        )
        if actual_fields != expected_fields:
            raise RuntimeError(
                "DynamicEmbedding FeatureView schema mismatch: "
                f"expected={expected_fields}, actual={actual_fields}"
            )
        actual_field_type = getattr(view, "embedding_field_type", None)
        if not actual_field_type:
            # An untyped handle predates UINT8 support and is float by definition.
            if self._embedding_field_type != FEATURE_STORE_EMBEDDING_TYPE_FLOAT:
                raise RuntimeError(
                    "DynamicEmbedding FeatureView embedding type mismatch: "
                    f"existing view {self.settings.feature_view_name!r} reports "
                    "no embedding_field_type (a legacy float view, or a "
                    "feature_store_py without typed-embedding support), but the "
                    f"current upload requires {self._embedding_field_type!r}; "
                    "use FLOAT embeddings, or "
                    "recreate the feature view with feature_store_py >= 2.2.12"
                )
        elif actual_field_type != self._embedding_field_type:
            raise RuntimeError(
                "DynamicEmbedding FeatureView embedding type mismatch: existing "
                f"view {self.settings.feature_view_name!r} uses "
                f"{actual_field_type!r}, but the current upload "
                f"requires {self._embedding_field_type!r}; delete the feature "
                "view and let the uploader recreate it, or adjust "
                "the upload embedding type to match"
            )
        sdk_batch_size = getattr(view, "_batch_size", FEATURE_STORE_SDK_BATCH_SIZE)
        if (
            type(sdk_batch_size) is not int
            or sdk_batch_size < self.settings.upload_batch_size
        ):
            raise RuntimeError(
                "FeatureStore SDK batch_size is smaller than the configured outer "
                "batch; one publish timestamp could span multiple HTTP requests"
            )
        sdk_max_workers = getattr(view, "_max_workers", 1)
        if type(sdk_max_workers) is not int or sdk_max_workers <= 0:
            raise RuntimeError("FeatureStore SDK max_workers must be a positive int")
        self.max_workers = sdk_max_workers

    def _get_or_create_view(self, project: Any) -> Any:
        """Return the configured DynamicEmbedding view, creating it if absent.

        Only the primary (rank-zero) uploader creates the view; other ranks open
        a handle to the view that the primary published before they started.
        Schema compatibility is checked once on the data-plane writer in
        ``open``; creation-time provisioning (TTL/shard/replication/
        shard-hash-mode) does not affect upload compatibility and is not
        re-validated here.
        """
        if not self._manage_remote_view:
            view = project.get_dynamic_embedding_feature_view(
                self.settings.feature_view_name,
                max_workers=self.settings.max_workers,
            )
            if view is None:
                view = self._wait_for_dynamic_embedding_view(project)
            if view is None:
                raise RuntimeError(
                    "configured DynamicEmbedding FeatureView was not found; "
                    "the rank-zero uploader must create it before other ranks "
                    "start"
                )
            self._view = view
            return view
        provisioned = False
        view = project.get_dynamic_embedding_feature_view(
            self.settings.feature_view_name,
            max_workers=self.settings.max_workers,
        )
        if view is None:
            create_error: Optional[Exception] = None
            try:
                entity_name = self._get_or_create_entity(project)
                view = project.create_dynamic_embedding_feature_view(
                    name=self.settings.feature_view_name,
                    entity=entity_name,
                    pk_field_name=FEATURE_STORE_PK_FIELD,
                    sk_field_name=FEATURE_STORE_SK_FIELD,
                    embedding_field_name=FEATURE_STORE_VALUE_FIELD,
                    pk_field_type="STRING",
                    sk_field_type="INT64",
                    ttl=self.settings.feature_view_ttl_secs,
                    shard_count=self.settings.feature_view_shard_count,
                    replication_count=self.settings.feature_view_replication_count,
                    max_workers=self.settings.max_workers,
                    embedding_field_type=self._embedding_field_type,
                    shard_hash_mode=self.settings.feature_view_shard_hash_mode,
                )
                provisioned = True
            except TypeError:
                raise
            except Exception as exc:
                create_error = exc
                view = self._wait_for_dynamic_embedding_view(project)
            if view is None:
                error = RuntimeError(
                    "failed to create configured DynamicEmbedding FeatureView"
                )
                if create_error is not None:
                    raise error from create_error
                raise error
            self._view = view
        if provisioned:
            logger.info(
                "Created DynamicEmbedding FeatureView: project=%s entity=%s "
                "view=%s embedding_field_type=%s shard_hash_mode=%s",
                self.settings.project_name,
                FEATURE_STORE_DEFAULT_ENTITY_NAME,
                self.settings.feature_view_name,
                self._embedding_field_type,
                self.settings.feature_view_shard_hash_mode,
            )
        return view

    def _get_or_create_entity(self, project: Any) -> str:
        """Return the default DynamicEmbedding entity name, creating it if absent.

        Only the rank-zero uploader runs this, immediately before it creates the
        view, so there is no cross-rank race; a concurrent external creator is
        handled by re-getting the entity if the create call fails.
        """
        if project.get_entity(FEATURE_STORE_DEFAULT_ENTITY_NAME) is not None:
            return FEATURE_STORE_DEFAULT_ENTITY_NAME
        try:
            project.create_entity(
                FEATURE_STORE_DEFAULT_ENTITY_NAME,
                FEATURE_STORE_DEFAULT_ENTITY_JOIN_ID,
            )
        except Exception as exc:
            if project.get_entity(FEATURE_STORE_DEFAULT_ENTITY_NAME) is None:
                raise RuntimeError(
                    "failed to create default DynamicEmbedding entity "
                    f"{FEATURE_STORE_DEFAULT_ENTITY_NAME!r}"
                ) from exc
        logger.info(
            "Created FeatureStore entity: project=%s entity=%s",
            self.settings.project_name,
            FEATURE_STORE_DEFAULT_ENTITY_NAME,
        )
        return FEATURE_STORE_DEFAULT_ENTITY_NAME

    def _wait_for_dynamic_embedding_view(self, project: Any) -> Any:
        """Bounded re-get after a concurrent or partially completed create."""
        last_error: Optional[Exception] = None
        for attempt in range(1, self.settings.max_retries + 1):
            try:
                view = project.get_dynamic_embedding_feature_view(
                    self.settings.feature_view_name,
                    max_workers=self.settings.max_workers,
                )
            except TypeError:
                raise
            except Exception as exc:
                last_error = exc
            else:
                if view is not None:
                    return view
            if (
                attempt < self.settings.max_retries
                and self.settings.retry_backoff_secs > 0
            ):
                time.sleep(self.settings.retry_backoff_secs * attempt)
        if last_error is not None:
            raise RuntimeError(
                "DynamicEmbedding FeatureView did not become ready after creation"
            ) from last_error
        return None

    @staticmethod
    def _validate_flush_summary(
        summary: Any, expected_records: int, expected_batches: int
    ) -> None:
        """Require every submitted batch and record to complete successfully."""
        required = {
            "total_batches",
            "failed_batches",
            "total_records",
            "success_records",
            "failed_records",
        }
        if not isinstance(summary, dict) or not required.issubset(summary):
            raise RuntimeError("FeatureStore write_flush returned an invalid summary")
        if (
            int(summary["total_batches"]) != expected_batches
            or int(summary["failed_batches"]) != 0
            or int(summary["failed_records"]) != 0
            or int(summary["success_records"]) != int(summary["total_records"])
            or int(summary["total_records"]) != expected_records
        ):
            raise RuntimeError("FeatureStore write_flush reported incomplete writes")

    def flush(self, expected_records: int, expected_batches: int) -> None:
        """Drain submitted batches and verify their completion counts."""
        self.open()
        self._validate_flush_summary(
            self._view.write_flush(), expected_records, expected_batches
        )

    def close(self) -> None:
        """Drain and release the SDK handle, surfacing cleanup failures."""
        view = self._view
        self._view = None
        if view is not None:
            try:
                view.close(wait=True)
            except BaseException as exc:
                raise FeatureStoreUploadError(
                    "FeatureStore SDK writer close failed"
                ) from exc


class FeatureStoreDeltaUploader:
    """Ephemeral per-rank uploader for in-memory delta-embedding tables.

    Best-effort upload for the current live process only. No cross-restart
    recovery, no durable state, no replay. A process crash means restart from
    the latest checkpoint and pending deltas are discarded.

    Every rank owns one uploader and streams only its local shard rows, so no
    cross-rank aggregation or deduplication is needed: table-wise and row-wise
    sharding give each (embedding_name, key_id) a unique owner rank, while
    data-parallel replicas issue identical idempotent MERGE writes. Publish
    timestamps are allocated per rank and only need per-rank monotonicity,
    because a key's owner rank is fixed for the lifetime of the process.

    For the joint dense/sparse publish gate the worker keeps a FIFO completion
    watermark: ``completed_upload()`` snapshots the last fully completed
    submitted step (0-row steps advance it without any upload) plus up to
    ``_PROBE_SAMPLE_COUNT`` probe rows (exact wire pk/sk, crc32 of the uploaded
    value bytes, encoding) that verify read-side visibility downstream.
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
        max_inflight_bytes: int = _DEFAULT_MAX_INFLIGHT_BYTES,
    ) -> None:
        """Initialize the uploader with validated settings and in-memory state."""
        if max_inflight_bytes <= 0:
            raise ValueError("max_inflight_bytes must be > 0")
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
        self._max_inflight_bytes = int(max_inflight_bytes)
        self._condition = threading.Condition()
        self._queue: Deque[_QueueItem] = deque()
        self._inflight_steps = 0
        self._inflight_bytes = 0
        self._active_producer_step: Optional[int] = None
        self._started = False
        self._closing = False
        self._aborting = False
        self._closed = False
        self._worker: Optional[threading.Thread] = None
        self._error: Optional[FeatureStoreUploadError] = None
        self._completed_step: int = 0
        self._completed_probes: List[Dict[str, Any]] = []

    def start(self) -> None:
        """Start the worker after the rank-zero view rendezvous.

        Rank zero creates and validates the DynamicEmbedding view first; every
        rank then barriers so non-primary ranks open the already-published view
        without control-plane races. A rank-zero startup failure still joins the
        barrier before re-raising so every rank issues the same collective order.
        The worker thread is started before ``_started``/``_worker`` are
        committed, so a failed thread start leaves no advertised worker and
        releases the opened SDK handle instead of leaking it with nobody to
        drain the queue.
        """
        with self._condition:
            if self._started:
                return
            if self._closed:
                raise RuntimeError("FeatureStoreDeltaUploader is already closed")
            self._raise_if_failed_locked()
            start_error: Optional[BaseException] = None
            if self._manage_remote_view:
                try:
                    self._writer.open()
                except BaseException as exc:
                    self._close_writer(suppress_errors=True)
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
                self._close_writer(suppress_errors=True)
                raise
            # Committed under the condition lock so close()/submit() cannot
            # observe a half-started uploader.
            worker = threading.Thread(
                target=self._run,
                name="tzrec-feature-store-delta-uploader",
                daemon=True,
            )
            try:
                worker.start()
            except BaseException:
                self._close_writer(suppress_errors=True)
                raise
            self._worker = worker
            self._started = True
        logger.info(
            "FeatureStore delta uploader started: project=%s feature_view=%s "
            "version=%s rank=%s",
            self._settings.project_name,
            self._settings.feature_view_name,
            self._settings.version,
            self._rank,
        )

    def _ensure_accepting_locked(self) -> None:
        """Validate uploader state under ``self._condition`` before queueing."""
        self._raise_if_failed_locked()
        if not self._started:
            raise RuntimeError(
                "FeatureStoreDeltaUploader.start() must be called before submit()"
            )
        if self._closing or self._closed:
            raise RuntimeError("cannot submit to a closing FeatureStore uploader")

    def begin_step(self, global_step: int) -> None:
        """Start streaming chunks for ``global_step`` with step back-pressure."""
        global_step = int(global_step)
        if global_step <= 0:
            raise ValueError("FeatureStore delta global_step must be > 0")
        with self._condition:
            self._ensure_accepting_locked()
            if self._active_producer_step is not None:
                raise RuntimeError(
                    "cannot begin FeatureStore delta step "
                    f"{global_step} while step {self._active_producer_step} is active"
                )
            while self._inflight_steps >= self._settings.max_pending_steps:
                self._condition.wait(self._settings.poll_interval_secs)
                self._ensure_accepting_locked()
            self._inflight_steps += 1
            self._active_producer_step = global_step
            self._queue.append(_BeginStep(global_step))
            self._condition.notify_all()

    def emit_chunk(self, global_step: int, chunk: RawDeltaChunk) -> None:
        """Enqueue one homogeneous table chunk with bounded-byte back-pressure."""
        if chunk.num_rows == 0:
            return
        global_step = int(global_step)
        chunk_bytes = chunk.nbytes
        with self._condition:
            self._ensure_accepting_locked()
            if self._active_producer_step != global_step:
                raise RuntimeError(
                    f"emit_chunk step {global_step} does not match active step "
                    f"{self._active_producer_step}"
                )
            # Admit an oversized chunk when nothing is in flight so a single
            # large chunk can never deadlock the producer.
            while (
                self._inflight_bytes > 0
                and self._inflight_bytes + chunk_bytes > self._max_inflight_bytes
            ):
                self._condition.wait(self._settings.poll_interval_secs)
                self._ensure_accepting_locked()
            self._inflight_bytes += chunk_bytes
            self._queue.append(_RawChunkItem(global_step, chunk))
            self._condition.notify_all()

    def end_step(self, global_step: int, num_rows: int) -> Optional[str]:
        """Finish streaming chunks for ``global_step`` so the worker can commit."""
        global_step = int(global_step)
        with self._condition:
            self._ensure_accepting_locked()
            if self._active_producer_step != global_step:
                raise RuntimeError(
                    f"end_step {global_step} does not match active step "
                    f"{self._active_producer_step}"
                )
            self._active_producer_step = None
            self._queue.append(_EndStep(global_step, int(num_rows)))
            self._condition.notify_all()
        return None

    def abort_step(self, global_step: int) -> None:
        """Discard an in-progress streamed step after a producer-side error."""
        global_step = int(global_step)
        with self._condition:
            if self._active_producer_step != global_step:
                return
            self._active_producer_step = None
            retained: Deque[_QueueItem] = deque()
            removed_begin = False
            freed_bytes = 0
            for item in self._queue:
                if isinstance(item, _BeginStep) and item.global_step == global_step:
                    removed_begin = True
                elif (
                    isinstance(item, _RawChunkItem) and item.global_step == global_step
                ):
                    freed_bytes += item.chunk.nbytes
                else:
                    retained.append(item)
            self._queue = retained
            if freed_bytes:
                self._inflight_bytes = max(0, self._inflight_bytes - freed_bytes)
            if removed_begin:
                self._inflight_steps = max(0, self._inflight_steps - 1)
            elif self._started and not self._closed:
                self._queue.append(_AbortStep(global_step))
            self._condition.notify_all()

    def submit(self, global_step: int, table: pa.Table) -> None:
        """Enqueue one step's in-memory delta table with back-pressure."""
        global_step = int(global_step)
        if global_step <= 0:
            raise ValueError("FeatureStore delta global_step must be > 0")
        with self._condition:
            self._ensure_accepting_locked()
            if self._active_producer_step is not None:
                raise RuntimeError(
                    f"cannot submit step {global_step} while streamed step "
                    f"{self._active_producer_step} is active"
                )
            while self._inflight_steps >= self._settings.max_pending_steps:
                self._condition.wait(self._settings.poll_interval_secs)
                self._ensure_accepting_locked()
            self._inflight_steps += 1
            self._queue.append(_TableStep(global_step, table))
            self._condition.notify_all()

    def check_error(self) -> None:
        """Surface a background failure at a safe training-thread boundary."""
        with self._condition:
            self._raise_if_failed_locked()

    def completed_upload(self) -> Tuple[int, List[Dict[str, Any]]]:
        """Snapshot the FIFO upload watermark for the joint publish gate.

        Returns:
            Tuple of (last FIFO-completed submitted global_step, probe dicts
            sampled during the freshest non-empty completed upload); (0, [])
            before any submitted step completes.
        """
        with self._condition:
            return self._completed_step, list(self._completed_probes)

    def close(self, raise_on_error: bool = True, drain: bool = True) -> None:
        """Close the worker, draining only during a normal training shutdown."""
        with self._condition:
            if self._closed:
                if raise_on_error:
                    self._raise_if_failed_locked()
                return
            if not self._started:
                self._closed = True
                return
            self._closing = True
            self._aborting = not drain
            self._condition.notify_all()
            worker = self._worker

        if drain and worker is not None:
            worker.join(timeout=self._settings.shutdown_timeout_secs)
            if worker.is_alive():
                timeout_error = FeatureStoreUploadError(
                    "FeatureStore uploader did not drain before shutdown timeout"
                )
                with self._condition:
                    if self._error is None:
                        self._error = timeout_error
                    self._aborting = True
                    self._condition.notify_all()

        with self._condition:
            self._closed = True
            if raise_on_error:
                self._raise_if_failed_locked()

    def _run(self) -> None:
        current_step: Optional[int] = None
        stream_rows = 0
        stream_batches = 0
        stream_started_at = 0.0
        stream_next_progress = _FEATURE_STORE_PROGRESS_LOG_INTERVAL_BATCHES
        stream_logged_first = False
        primary_probes: List[Dict[str, Any]] = []
        fallback_probes: List[Dict[str, Any]] = []
        seen_probe_pks: set[str] = set()
        window: List[_WindowSubBatch] = []
        window_bytes = 0

        def _release_inflight_bytes(nbytes: int) -> None:
            if nbytes <= 0:
                return
            with self._condition:
                self._inflight_bytes = max(0, self._inflight_bytes - nbytes)
                self._condition.notify_all()

        def _flush_stream_window(is_step_end: bool = False) -> None:
            nonlocal stream_batches, stream_next_progress, stream_logged_first
            nonlocal window_bytes
            if not window:
                return
            assert current_step is not None
            self._flush_window_with_retries(current_step, window)
            stream_batches += len(window)
            flushed_bytes = window_bytes
            window.clear()
            window_bytes = 0
            _release_inflight_bytes(flushed_bytes)
            if (
                not stream_logged_first
                or stream_batches >= stream_next_progress
                or is_step_end
            ):
                log_progress = logger.info if stream_logged_first else logger.debug
                log_progress(
                    "FeatureStore delta upload progress: step=%s "
                    "batches=%s elapsed_secs=%.1f",
                    current_step,
                    stream_batches,
                    time.monotonic() - stream_started_at,
                )
                stream_logged_first = True
                while stream_next_progress <= stream_batches:
                    stream_next_progress += _FEATURE_STORE_PROGRESS_LOG_INTERVAL_BATCHES

        try:
            while True:
                item: Optional[_QueueItem] = None
                with self._condition:
                    if self._aborting:
                        return
                    if not self._queue:
                        if window:
                            # Flush partial window before waiting so a producer
                            # blocked on max_inflight_bytes can never deadlock.
                            pass
                        elif self._closing:
                            return
                        else:
                            self._condition.wait(self._settings.poll_interval_secs)
                            continue
                    else:
                        item = self._queue.popleft()

                if item is None:
                    _flush_stream_window(is_step_end=False)
                    continue

                if isinstance(item, _BeginStep):
                    current_step = item.global_step
                    stream_rows = 0
                    stream_batches = 0
                    stream_started_at = time.monotonic()
                    stream_next_progress = _FEATURE_STORE_PROGRESS_LOG_INTERVAL_BATCHES
                    stream_logged_first = False
                    primary_probes.clear()
                    fallback_probes.clear()
                    seen_probe_pks.clear()
                    window.clear()
                    window_bytes = 0
                    self._writer.open()
                    continue

                if isinstance(item, _RawChunkItem):
                    chunk = item.chunk
                    embeddings = chunk.embeddings
                    if (
                        self._embedding_field_type == FEATURE_STORE_EMBEDDING_TYPE_UINT8
                        and not chunk.pre_quantized
                    ):
                        embeddings = quantize_delta_embeddings(
                            embeddings, chunk.feature_name, chunk.table_fqn
                        )
                    remapped_fqn = self._writer.validate_raw_chunk(
                        chunk.table_fqn, chunk.key_ids, embeddings
                    )
                    self._collect_raw_chunk_probes(
                        remapped_fqn,
                        chunk.key_ids,
                        embeddings,
                        chunk.source,
                        primary_probes,
                        fallback_probes,
                        seen_probe_pks,
                    )
                    num_rows = chunk.num_rows
                    stream_rows += num_rows
                    batch_size = self._settings.upload_batch_size
                    max_in_flight = self._writer.max_workers
                    total_bytes = chunk.nbytes
                    assigned_bytes = 0
                    for start in range(0, num_rows, batch_size):
                        stop = min(start + batch_size, num_rows)
                        if stop == num_rows:
                            slice_bytes = total_bytes - assigned_bytes
                        else:
                            slice_bytes = (total_bytes * (stop - start)) // num_rows
                            assigned_bytes += slice_bytes
                        window.append(
                            _WindowSubBatch(
                                remapped_fqn=remapped_fqn,
                                key_ids=chunk.key_ids[start:stop],
                                embeddings=embeddings[start:stop],
                                release_bytes=slice_bytes,
                            )
                        )
                        window_bytes += slice_bytes
                        if len(window) >= max_in_flight:
                            _flush_stream_window(is_step_end=False)
                    continue

                if isinstance(item, _EndStep):
                    _flush_stream_window(is_step_end=True)
                    probes = (primary_probes + fallback_probes)[:_PROBE_SAMPLE_COUNT]
                    with self._condition:
                        self._completed_step = item.global_step
                        if stream_rows > 0:
                            # 0-row steps keep previous probes as freshest evidence.
                            self._completed_probes = probes
                        self._inflight_steps = max(0, self._inflight_steps - 1)
                        self._condition.notify_all()
                    if stream_rows > 0:
                        logger.info(
                            "FeatureStore delta upload completed: step=%s "
                            "batches=%s elapsed_secs=%.1f",
                            item.global_step,
                            stream_batches,
                            time.monotonic() - stream_started_at,
                        )
                    current_step = None
                    continue

                if isinstance(item, _AbortStep):
                    discarded_bytes = window_bytes
                    window.clear()
                    window_bytes = 0
                    with self._condition:
                        self._inflight_bytes = max(
                            0, self._inflight_bytes - discarded_bytes
                        )
                        self._inflight_steps = max(0, self._inflight_steps - 1)
                        self._condition.notify_all()
                    current_step = None
                    continue

                # Backwards-compatible whole-table step path from submit().
                current_step = item.global_step
                table = item.table
                if table.num_rows == 0:
                    with self._condition:
                        self._completed_step = current_step
                        self._inflight_steps = max(0, self._inflight_steps - 1)
                        self._condition.notify_all()
                    current_step = None
                    continue

                probes = self._upload_with_retries(current_step, table)
                with self._condition:
                    self._completed_step = current_step
                    self._completed_probes = probes
                    self._inflight_steps = max(0, self._inflight_steps - 1)
                    self._condition.notify_all()
                current_step = None
        except _UploadAborted:
            return
        except BaseException as exc:
            step_context = (
                f" at global_step={current_step}" if current_step is not None else ""
            )
            error = FeatureStoreUploadError(
                f"FeatureStore delta upload failed{step_context}: {exc}"
            )
            with self._condition:
                if self._error is None:
                    self._error = error
                self._condition.notify_all()
            logger.error(
                "FeatureStore delta upload failed%s: %s",
                step_context,
                exc,
                exc_info=True,
            )
        finally:
            self._close_writer(suppress_errors=True)

    def _flush_window_with_retries(
        self, global_step: int, window: List[_WindowSubBatch]
    ) -> None:
        """Upload and flush one bounded window of sub-batches with retries."""
        for attempt in range(1, self._settings.max_retries + 1):
            self._raise_if_aborting()
            window_batches = 0
            window_records = 0
            try:
                self._writer.open()
                range_start, _ = self._writer.allocate_timestamp_range(len(window))
                for idx, sub in enumerate(window):
                    self._raise_if_aborting()
                    num_rows = self._writer.submit_raw_subbatch(
                        sub.remapped_fqn,
                        sub.key_ids,
                        sub.embeddings,
                        range_start + idx,
                        write_mode=FEATURE_STORE_WRITE_MODE,
                    )
                    if num_rows == 0:
                        continue
                    window_batches += 1
                    window_records += num_rows
                if window_batches > 0:
                    self._writer.flush(
                        expected_records=window_records,
                        expected_batches=window_batches,
                    )
                return
            except _UploadAborted:
                raise
            except BaseException as exc:
                self._close_writer(suppress_errors=True)
                if attempt >= self._settings.max_retries:
                    raise
                logger.warning(
                    "FeatureStore delta upload attempt %s/%s failed for step %s "
                    "(%s); retrying after backoff",
                    attempt,
                    self._settings.max_retries,
                    global_step,
                    exc,
                )
                if self._settings.retry_backoff_secs > 0:
                    time.sleep(self._settings.retry_backoff_secs * attempt)
        raise AssertionError("unreachable FeatureStore retry state")

    def _collect_raw_chunk_probes(
        self,
        remapped_fqn: str,
        key_ids: np.ndarray,
        embeddings: np.ndarray,
        source: str,
        primary_probes: List[Dict[str, Any]],
        fallback_probes: List[Dict[str, Any]],
        seen_pks: set[str],
    ) -> None:
        """Sample up to ``_PROBE_SAMPLE_COUNT`` non-tombstone probe rows."""
        if (
            source == "dynamicemb_evicted"
            or key_ids.shape[0] == 0
            or len(primary_probes) >= _PROBE_SAMPLE_COUNT
        ):
            return
        encoding = (
            "int8"
            if self._embedding_field_type == FEATURE_STORE_EMBEDDING_TYPE_UINT8
            else "fp32"
        )
        start_idx = 0
        if remapped_fqn not in seen_pks:
            seen_pks.add(remapped_fqn)
            primary_probes.append(
                {
                    "pk": remapped_fqn,
                    "sk": int(key_ids[0]),
                    "crc32": "%08x" % zlib.crc32(embeddings[0].tobytes()),
                    "encoding": encoding,
                }
            )
            start_idx = 1
        needed = _PROBE_SAMPLE_COUNT - len(primary_probes) - len(fallback_probes)
        for i in range(
            start_idx, min(int(key_ids.shape[0]), start_idx + max(0, needed))
        ):
            fallback_probes.append(
                {
                    "pk": remapped_fqn,
                    "sk": int(key_ids[i]),
                    "crc32": "%08x" % zlib.crc32(embeddings[i].tobytes()),
                    "encoding": encoding,
                }
            )

    def _raise_if_failed_locked(self) -> None:
        if self._error is not None:
            raise self._error

    def _raise_if_aborting(self) -> None:
        with self._condition:
            if self._aborting:
                raise _UploadAborted()

    def _upload_with_retries(
        self, global_step: int, table: pa.Table
    ) -> List[Dict[str, Any]]:
        """Upload one step with bounded retries; return its sampled probes."""
        for attempt in range(1, self._settings.max_retries + 1):
            self._raise_if_aborting()
            try:
                return self._stream_upload(global_step, table)
            except _UploadAborted:
                raise
            except BaseException as exc:
                self._close_writer(suppress_errors=True)
                if attempt >= self._settings.max_retries:
                    raise
                logger.warning(
                    "FeatureStore delta upload attempt %s/%s failed for step %s "
                    "(%s); retrying after backoff",
                    attempt,
                    self._settings.max_retries,
                    global_step,
                    exc,
                )
                if self._settings.retry_backoff_secs > 0:
                    time.sleep(self._settings.retry_backoff_secs * attempt)
        raise AssertionError("unreachable FeatureStore retry state")

    def _stream_upload(self, global_step: int, table: pa.Table) -> List[Dict[str, Any]]:
        """Stream the in-memory delta table directly to the FeatureStore SDK.

        Returns:
            Probe rows sampled from the uploaded batches, capped at
            ``_PROBE_SAMPLE_COUNT``.
        """
        self._writer.open()
        max_in_flight = self._writer.max_workers

        # Materialize the actual batch list so the ts range covers every batch
        # the SDK will see. to_batches() splits each physical chunk independently,
        # so ceil(total_rows / batch_size) undercounts multi-chunk (multi-FQN)
        # tables and lets consecutive steps' timestamps collide.
        batches = list(table.to_batches(max_chunksize=self._settings.upload_batch_size))
        total_batches = len(batches) or 1
        ts_range = self._writer.allocate_timestamp_range(total_batches)
        range_start = ts_range[0]

        completed_batches = 0
        window_batches = 0
        window_records = 0
        started_at = time.monotonic()
        next_progress_batch = _FEATURE_STORE_PROGRESS_LOG_INTERVAL_BATCHES
        logged_first_window = False

        logger.debug(
            "FeatureStore delta upload started: step=%s rank=%s version=%s "
            "batches=%s ts_range=%s-%s",
            global_step,
            self._rank,
            self._settings.version,
            total_batches,
            ts_range[0],
            ts_range[1],
        )

        probes: List[Dict[str, Any]] = []
        try:
            for batch in batches:
                self._raise_if_aborting()
                if len(probes) < _PROBE_SAMPLE_COUNT:
                    self._collect_probes(batch, probes)
                num_rows = self._writer.submit_batch(
                    batch,
                    range_start + completed_batches,
                    write_mode=FEATURE_STORE_WRITE_MODE,
                )
                if num_rows == 0:
                    continue
                completed_batches += 1
                window_batches += 1
                window_records += num_rows

                if window_batches < max_in_flight and completed_batches < total_batches:
                    continue
                self._writer.flush(
                    expected_records=window_records,
                    expected_batches=window_batches,
                )
                if (
                    not logged_first_window
                    or completed_batches >= next_progress_batch
                    or completed_batches == total_batches
                ):
                    log_progress = logger.info if logged_first_window else logger.debug
                    log_progress(
                        "FeatureStore delta upload progress: step=%s "
                        "batches=%s/%s elapsed_secs=%.1f",
                        global_step,
                        completed_batches,
                        total_batches,
                        time.monotonic() - started_at,
                    )
                    logged_first_window = True
                    while next_progress_batch <= completed_batches:
                        next_progress_batch += (
                            _FEATURE_STORE_PROGRESS_LOG_INTERVAL_BATCHES
                        )
                window_batches = 0
                window_records = 0

            if window_batches > 0:
                self._writer.flush(
                    expected_records=window_records,
                    expected_batches=window_batches,
                )
        except BaseException:
            try:
                self._writer.flush(window_records, window_batches)
            except BaseException:
                pass
            raise

        logger.info(
            "FeatureStore delta upload completed: step=%s batches=%s elapsed_secs=%.1f",
            global_step,
            completed_batches,
            time.monotonic() - started_at,
        )
        return probes

    def _collect_probes(
        self, batch: pa.RecordBatch, probes: List[Dict[str, Any]]
    ) -> None:
        """Sample probe rows from one delta batch about to be uploaded.

        Probes are read-side visibility evidence for the joint dense/sparse
        publish gate, so they are collected after validation/remap: pk/sk equal
        the exact wire key and the crc32 covers the exact uploaded value bytes.
        Rows whose source is a dynamicemb_evicted tombstone are skipped,
        distinct pks are preferred, and selection is deterministic (first
        qualifying rows). Re-validates at most the first few batches (until
        ``probes`` reaches ``_PROBE_SAMPLE_COUNT``), which is bounded.

        Args:
            batch: One delta RecordBatch from the in-memory delta table.
            probes: Probe accumulator extended in place, capped at
                ``_PROBE_SAMPLE_COUNT`` across batches.
        """
        delta = self._writer.validate_batch(batch)
        if delta.num_rows == 0:
            return
        # Wire-only pk/sk/embedding batches carry no delta dump source column.
        sources = (
            batch.column("source").to_pylist()
            if "source" in batch.schema.names
            else None
        )
        qualifying = [
            i
            for i in range(delta.num_rows)
            if sources is None or sources[i] != "dynamicemb_evicted"
        ]
        seen_pks = {probe["pk"] for probe in probes}
        chosen: List[int] = []
        for i in qualifying:
            if len(probes) + len(chosen) >= _PROBE_SAMPLE_COUNT:
                break
            pk = delta.remapped_fqns[i]
            if pk in seen_pks:
                continue
            seen_pks.add(pk)
            chosen.append(i)
        taken = set(chosen)
        for i in qualifying:
            if len(probes) + len(chosen) >= _PROBE_SAMPLE_COUNT:
                break
            if i not in taken:
                chosen.append(i)
        encoding = (
            "int8"
            if self._embedding_field_type == FEATURE_STORE_EMBEDDING_TYPE_UINT8
            else "fp32"
        )
        for i in sorted(chosen):
            value_bytes = delta.flat_embeddings[
                int(delta.offsets[i]) : int(delta.offsets[i + 1])
            ].tobytes()
            probes.append(
                {
                    "pk": delta.remapped_fqns[i],
                    "sk": int(delta.key_ids[i]),
                    "crc32": "%08x" % zlib.crc32(value_bytes),
                    "encoding": encoding,
                }
            )

    def _close_writer(self, suppress_errors: bool = False) -> None:
        """Close the SDK handle and retain cleanup errors for the training thread."""
        try:
            self._writer.close()
        except FeatureStoreUploadError as exc:
            if not suppress_errors:
                raise
            with self._condition:
                if self._error is None:
                    self._error = exc
                self._condition.notify_all()
            logger.error(
                "Failed to close FeatureStore SDK writer cleanly (%s)",
                type(exc.__cause__).__name__,
            )


class FeatureStoreFullUploader:
    """Write bounded chunks, retrying only the current full-upload window.

    A dedicated FeatureStoreWriter owns the SDK connection. Each
    ``write`` drains before returning, releasing all references to the source
    chunk. Retried windows reuse their values and timestamps within the explicit
    unpublished version. This uploader does not activate the version.
    """

    def __init__(
        self,
        config: FeatureStoreConfig,
        embedding_dimensions: Mapping[str, int],
        embedding_field_type: str = FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
        max_in_flight_batches: int = 16,
    ) -> None:
        """Initialize the writer using logical, unquantized embedding dimensions.

        Raises:
            ValueError: Upload settings, table names, or dimensions are invalid.
        """
        if max_in_flight_batches <= 0:
            raise ValueError("upload_max_in_flight_batches must be > 0")
        dimensions = {str(name): int(dim) for name, dim in embedding_dimensions.items()}
        if any(not name or dim <= 0 for name, dim in dimensions.items()):
            raise ValueError("embedding names must be nonempty and dimensions positive")
        self._quantized = embedding_field_type == FEATURE_STORE_EMBEDDING_TYPE_UINT8
        self._dimensions = {
            name: dim
            + (DISTRIBUTED_SPARSE_QUANT_SCALE_OFFSET_BYTES if self._quantized else 0)
            for name, dim in dimensions.items()
        }
        self._writer = FeatureStoreWriter(
            config,
            self._dimensions,
            embedding_field_type=embedding_field_type,
        )
        self._max_in_flight_batches = max_in_flight_batches
        self._window: List[Tuple[pa.RecordBatch, int]] = []
        self._started = False
        self._closed = False
        self._error: Optional[FeatureStoreUploadError] = None
        self._uploaded_records = 0
        self._total_records = 0
        self._last_progress_time = time.monotonic()

    def start(self, total_records: int) -> None:
        """Prepare the remote view and report the number of dynemb rows to upload.

        Args:
            total_records: Total native dynemb rows in the checkpoint export.

        Raises:
            RuntimeError: The uploader is closed or the remote schema is invalid.
        """
        if self._closed:
            raise RuntimeError("FeatureStoreFullUploader is already closed")
        if self._started:
            return
        try:
            self._writer.open()
        except BaseException:
            self._close_writer(suppress_errors=True)
            raise
        self._started = True
        self._total_records = total_records
        self._last_progress_time = time.monotonic()
        logger.info(
            "Dynemb upload to FeatureStore started: version=%s total_records=%s",
            self._writer.settings.version,
            self._total_records,
        )

    def write(self, embedding_name: str, keys: np.ndarray, values: np.ndarray) -> None:
        """Upload one bounded chunk, waiting before its arrays can be released.

        Args:
            embedding_name: Table FQN from the sparse export contract.
            keys: One-dimensional int64 raw feature IDs.
            values: FP32 rows, or UINT8 rows including four scale/offset bytes.

        Raises:
            RuntimeError: The uploader is not started or has been closed.
            ValueError: Input rows violate the table contract or byte budget.
            FeatureStoreUploadError: The upload window cannot be drained.
        """
        if self._error is not None:
            raise self._error
        if not self._started or self._closed:
            raise RuntimeError("FeatureStoreFullUploader must be started and open")
        if embedding_name not in self._dimensions:
            raise ValueError(
                f"embedding name is absent from model contract: {embedding_name!r}"
            )
        if keys.ndim != 1 or keys.dtype != np.dtype(np.int64):
            raise ValueError("export keys must be a one-dimensional int64 array")
        dimension = self._dimensions[embedding_name]
        if values.ndim != 2 or values.shape != (len(keys), dimension):
            raise ValueError(
                f"export embedding dimension mismatch for {embedding_name!r}: "
                f"expected=({len(keys)}, {dimension}), actual={values.shape}"
            )
        expected_dtype = np.dtype(np.uint8 if self._quantized else np.float32)
        if values.dtype != expected_dtype:
            raise ValueError(f"export embedding dtype must be {expected_dtype}")

        name_bytes = len(embedding_name.encode("utf-8"))
        if self._writer.settings.upload_format == FEATURE_STORE_UPLOAD_FORMAT_DEFAULT:
            row_bytes = dimension * expected_dtype.itemsize + name_bytes + 32
        else:
            row_bytes = dimension * 32 + name_bytes * 6 + 256
        rows_per_batch = min(
            self._writer.settings.upload_batch_size,
            (_MAX_BATCH_BYTES - _BATCH_OVERHEAD_BYTES) // row_bytes,
        )
        if rows_per_batch <= 0:
            raise ValueError(
                f"one embedding row for {embedding_name!r} exceeds the "
                f"FeatureStore upload byte budget ({_MAX_BATCH_BYTES} bytes)"
            )

        arrow_type = pa.uint8() if self._quantized else pa.float32()
        batch_rows = min(rows_per_batch, len(keys))
        table_fqns = pa.array([embedding_name] * batch_rows, type=pa.string())
        offsets = pa.array(np.arange(batch_rows + 1, dtype=np.int32) * dimension)
        try:
            for start in range(0, len(keys), rows_per_batch):
                stop = min(start + rows_per_batch, len(keys))
                count = stop - start
                embeddings = pa.ListArray.from_arrays(
                    offsets.slice(0, count + 1),
                    pa.array(values[start:stop].reshape(-1), type=arrow_type),
                )
                batch = pa.RecordBatch.from_arrays(
                    [
                        table_fqns.slice(0, count),
                        pa.array(keys[start:stop], type=pa.int64()),
                        embeddings,
                    ],
                    names=["table_fqn", "key_id", "embedding"],
                )
                timestamp, _ = self._writer.allocate_timestamp_range(1)
                self._window.append((batch, timestamp))
                if len(self._window) >= self._max_in_flight_batches:
                    self.flush()
            self.flush()
        except BaseException:
            self._window.clear()
            raise

    def flush(self) -> None:
        """Drain the current window, replaying only it after a failed attempt."""
        if self._error is not None:
            raise self._error
        if not self._window:
            return
        settings = self._writer.settings
        expected_records = sum(batch.num_rows for batch, _ in self._window)
        for attempt in range(1, settings.max_retries + 1):
            try:
                for batch, timestamp in self._window:
                    self._writer.submit_batch(batch, timestamp, write_mode="OVERWRITE")
                self._writer.flush(
                    expected_records=expected_records,
                    expected_batches=len(self._window),
                )
                self._uploaded_records += expected_records
                self._window.clear()
                now = time.monotonic()
                if now - self._last_progress_time >= 30:
                    logger.info(
                        "Dynemb upload to FeatureStore progress: "
                        "version=%s records=%s/%s progress=%.2f%%",
                        settings.version,
                        self._uploaded_records,
                        self._total_records,
                        100.0 * self._uploaded_records / self._total_records
                        if self._total_records
                        else 100.0,
                    )
                    self._last_progress_time = now
                return
            except ValueError:
                raise
            except Exception as exc:
                try:
                    self._close_writer()
                except Exception as close_exc:
                    logger.error(
                        "Failed to drain FeatureStore full export writer (%s)",
                        type(close_exc).__name__,
                    )
                    self._error = FeatureStoreUploadError(
                        "FeatureStore full export could not drain the failed writer"
                    )
                    raise self._error from exc
                if attempt >= settings.max_retries:
                    self._error = FeatureStoreUploadError(
                        "FeatureStore full export failed after "
                        f"{attempt} attempts for the current upload window"
                    )
                    raise self._error from exc
                logger.warning(
                    "Dynemb upload to FeatureStore window attempt %s/%s failed (%s); "
                    "retrying after backoff",
                    attempt,
                    settings.max_retries,
                    type(exc).__name__,
                )
                if settings.retry_backoff_secs:
                    time.sleep(settings.retry_backoff_secs * attempt)

    def close(self, raise_on_error: bool = True) -> None:
        """Drain and close, optionally preserving an existing export exception."""
        if self._closed:
            if raise_on_error and self._error is not None:
                raise self._error
            return
        flush_failed = False
        try:
            if raise_on_error:
                self.flush()
        except BaseException:
            flush_failed = True
            raise
        finally:
            self._window.clear()
            self._closed = True
            self._close_writer(suppress_errors=flush_failed or not raise_on_error)
        if raise_on_error and self._started:
            logger.info(
                "Dynemb upload to FeatureStore completed: "
                "version=%s records=%s/%s progress=%.2f%%",
                self._writer.settings.version,
                self._uploaded_records,
                self._total_records,
                100.0 * self._uploaded_records / self._total_records
                if self._total_records
                else 100.0,
            )

    def _close_writer(self, suppress_errors: bool = False) -> None:
        """Close the SDK handle without replacing an active export exception."""
        try:
            self._writer.close()
        except FeatureStoreUploadError as exc:
            if not suppress_errors:
                raise
            logger.error(
                "Failed to close FeatureStore SDK writer cleanly (%s)",
                type(exc.__cause__).__name__,
            )
