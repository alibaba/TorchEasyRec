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

"""Shared FeatureStore writer and full-checkpoint uploader."""

import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Optional, Tuple

import numpy as np
import pyarrow as pa

from tzrec.protos.train_pb2 import FeatureStoreConfig
from tzrec.utils.checkpoint_util import remap_input_tile_user_key
from tzrec.utils.logging_util import logger
from tzrec.utils.quant_util import DISTRIBUTED_SPARSE_QUANT_SCALE_OFFSET_BYTES
from tzrec.utils.sparse_embedding_contract import SPARSE_EMBEDDING_INVALID_KEY

FEATURE_STORE_PK_FIELD = "embedding_name"
FEATURE_STORE_SK_FIELD = "key_id"
FEATURE_STORE_VALUE_FIELD = "embedding"
FEATURE_STORE_WRITE_MODE = "MERGE"
FEATURE_STORE_FULL_WRITE_MODE = "MERGE"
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

# Engineering byte guardrails per HTTP request so wide embeddings or verbose
# JSON payloads stay well within FeatureDB request size limits.
_MAX_BATCH_BYTES = 8 * 1024 * 1024
_BATCH_OVERHEAD_BYTES = 4096
_FEATURE_STORE_MIN_SDK_VERSION = "2.2.17.dev1"


class FeatureStoreUploadError(RuntimeError):
    """Safe, credential-free error propagated from a FeatureStore upload."""


class FeatureStoreUploadAborted(RuntimeError):
    """Control-flow exception raised when an upload is cancelled."""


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
            upload_format=upload_format,
            test_mode=bool(config.test_mode),
        )


class FeatureStoreWriter:
    """Own one SDK handle and upload homogeneous single-table chunks.

    Both full checkpoint export (``MERGE`` with ``initial_load=True`` on Arrow
    and one shared timestamp) and incremental delta upload (``MERGE``) share
    :meth:`write_chunk`, keeping validation, wire encoding, byte-budget
    batching, bounded window flushing, and drain-safe retries in one place.
    Closing drains the SDK handle; reopening preserves the in-memory monotonic
    timestamp allocator for the lifetime of this writer.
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

        Dimensions include any quantization trailer bytes. Each caller owns its
        writer and serializes access to the SDK handle.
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
        self._view: Any = None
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

    def write_chunk(
        self,
        table_fqn: str,
        key_ids: np.ndarray,
        embeddings: np.ndarray,
        *,
        write_mode: str,
        max_in_flight_batches: Optional[int] = None,
        refresh_ts_on_retry: bool = False,
        fixed_ts: Optional[int] = None,
        initial_load: bool = False,
        cancel_event: Optional[threading.Event] = None,
        on_window_flushed: Optional[Callable[[int, int], None]] = None,
        context: str = "",
    ) -> str:
        """Validate and synchronously upload one homogeneous table chunk.

        Each chunk runs its own batching, bounded window flush, and window
        retry loop instead of packing across chunks. Keeping windows inside one
        chunk avoids cross-chunk buffer ownership and partial-window flush state
        at a modest network cost (~8.2% simulated network increase at default
        ``max_workers=4``).

        Args:
            table_fqn: Raw table FQN from the sparse model contract.
            key_ids: One-dimensional int64 serving keys.
            embeddings: Two-dimensional float32 or uint8 embedding matrix.
            write_mode: FeatureStore write mode (``OVERWRITE`` or ``MERGE``).
            max_in_flight_batches: Maximum HTTP batches submitted before each
                ``write_flush()`` barrier; defaults to the opened SDK handle's
                ``max_workers`` when ``None``.
            refresh_ts_on_retry: When False, retries reuse the window's original
                timestamps within the unpublished version. When True (delta
                ``MERGE``), each retry allocates a strictly newer monotonic
                timestamp range.
            fixed_ts: Optional explicit positive millisecond timestamp shared
                by every submitted batch (including retries). Cannot be combined
                with ``refresh_ts_on_retry=True``.
            initial_load: When True, forward ``initial_load=True`` on Arrow
                writes for faster bulk version initialization.
            cancel_event: Optional event signalling non-draining cancellation.
            on_window_flushed: Optional callback ``(num_rows, num_batches)``
                invoked after each window flushes successfully.
            context: Optional short suffix included in retry/error logs.

        Returns:
            Remapped FeatureStore PK string for ``table_fqn``.

        Raises:
            ValueError: On contract, shape, dtype, dimension, sentinel key,
                NaN/Inf, invalid timestamp configuration, or per-row
                byte-budget violations.
            FeatureStoreUploadAborted: When ``cancel_event`` is set.
            FeatureStoreUploadError: When a window fails after retries or
                cannot drain the failed SDK handle before retry.
        """
        if max_in_flight_batches is not None and max_in_flight_batches <= 0:
            raise ValueError("max_in_flight_batches must be > 0")
        if fixed_ts is not None:
            if type(fixed_ts) is not int or fixed_ts <= 0:
                raise ValueError("fixed_ts must be a positive int")
            if refresh_ts_on_retry:
                raise ValueError("fixed_ts cannot be combined with refresh_ts_on_retry")
        remapped_fqn = self._validate_chunk(table_fqn, key_ids, embeddings)
        num_rows = int(key_ids.shape[0])
        if num_rows == 0:
            return remapped_fqn

        self._check_cancelled(cancel_event)
        self.open()
        window_limit = (
            max_in_flight_batches
            if max_in_flight_batches is not None
            else self.max_workers
        )
        rows_per_batch = self._rows_per_batch(
            table_fqn, remapped_fqn, int(embeddings.shape[1]), embeddings.dtype.itemsize
        )
        window_rows = rows_per_batch * window_limit
        for win_start in range(0, num_rows, window_rows):
            win_stop = min(win_start + window_rows, num_rows)
            batch_ranges = [
                (b_start, min(b_start + rows_per_batch, win_stop))
                for b_start in range(win_start, win_stop, rows_per_batch)
            ]
            self._write_window_with_retries(
                remapped_fqn=remapped_fqn,
                key_ids=key_ids,
                embeddings=embeddings,
                batch_ranges=batch_ranges,
                write_mode=write_mode,
                refresh_ts_on_retry=refresh_ts_on_retry,
                fixed_ts=fixed_ts,
                initial_load=initial_load,
                cancel_event=cancel_event,
                context=context,
            )
            if on_window_flushed is not None:
                on_window_flushed(win_stop - win_start, len(batch_ranges))
        return remapped_fqn

    def _validate_chunk(
        self,
        table_fqn: str,
        key_ids: np.ndarray,
        embeddings: np.ndarray,
    ) -> str:
        """Validate one homogeneous table chunk and return its remapped PK."""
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
                f"embedding dimension mismatch for {table_fqn!r}: "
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

    def _rows_per_batch(
        self, table_fqn: str, remapped_fqn: str, dim: int, itemsize: int
    ) -> int:
        """Bound HTTP batch rows by config and payload byte budget.

        ``open()`` guarantees the SDK batch size is at least
        ``upload_batch_size``, so capping at ``upload_batch_size`` also
        respects the SDK limit.
        """
        name_bytes = len(remapped_fqn.encode("utf-8"))
        if self.settings.upload_format == FEATURE_STORE_UPLOAD_FORMAT_DEFAULT:
            row_bytes = dim * itemsize + name_bytes + 32
        else:
            row_bytes = dim * 32 + name_bytes * 6 + 256
        rows_per_batch = min(
            self.settings.upload_batch_size,
            (_MAX_BATCH_BYTES - _BATCH_OVERHEAD_BYTES) // row_bytes,
        )
        if rows_per_batch <= 0:
            raise ValueError(
                f"one embedding row for {table_fqn!r} exceeds the "
                f"FeatureStore upload byte budget ({_MAX_BATCH_BYTES} bytes)"
            )
        return rows_per_batch

    def _submit_batch(
        self,
        remapped_fqn: str,
        key_ids: np.ndarray,
        embeddings: np.ndarray,
        ts: int,
        write_mode: str,
        initial_load: bool = False,
    ) -> None:
        """Encode and submit one pre-validated homogeneous HTTP batch.

        In ``feature_store_py`` 2.2.17.dev1, both ``write_features_arrow()``
        (IPC bytes, supporting ``initial_load=True``) and ``write_features()``
        (Python lists, without ``initial_load``) serialize synchronously before
        enqueuing HTTP work, so caller buffers are never retained past this
        call.
        """
        num_rows = int(key_ids.shape[0])
        if num_rows == 0:
            return
        view = self._view
        assert view is not None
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
            if initial_load:
                try:
                    view.write_features_arrow(
                        batch=wire_batch,
                        version=self.settings.version,
                        write_mode=write_mode,
                        ts=ts,
                        initial_load=True,
                    )
                except TypeError as exc:
                    raise TypeError(
                        "failed to submit Arrow batch with initial_load=True: "
                        "ensure feature_store_py supports initial_load; use "
                        f"feature_store_py >= {_FEATURE_STORE_MIN_SDK_VERSION} "
                        "as pinned in requirements/runtime.txt"
                    ) from exc
            else:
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

    def _write_window_with_retries(
        self,
        *,
        remapped_fqn: str,
        key_ids: np.ndarray,
        embeddings: np.ndarray,
        batch_ranges: List[Tuple[int, int]],
        write_mode: str,
        refresh_ts_on_retry: bool,
        fixed_ts: Optional[int],
        initial_load: bool,
        cancel_event: Optional[threading.Event],
        context: str,
    ) -> None:
        """Submit, flush, and retry one bounded HTTP window.

        The FeatureStore SDK's internal HTTP ``ThreadPoolExecutor`` queue and
        futures list are unbounded, so flushing every bounded window caps
        in-flight serialized IPC payloads and outstanding HTTP requests.
        """
        expected_batches = len(batch_ranges)
        expected_records = sum(stop - start for start, stop in batch_ranges)
        # Full initial loads reuse one fixed_ts across all batches/retries;
        # non-refreshed window retries reuse the window's original timestamps;
        # delta MERGE retries allocate fresh monotonic timestamps so later
        # attempts win Next-Ts ordering.
        fixed_range_start: Optional[int] = None
        if fixed_ts is None and not refresh_ts_on_retry:
            fixed_range_start, _ = self.allocate_timestamp_range(expected_batches)

        for attempt in range(1, self.settings.max_retries + 1):
            self._check_cancelled(cancel_event)
            try:
                self.open()
                range_start = 0
                if fixed_ts is None:
                    if fixed_range_start is not None:
                        range_start = fixed_range_start
                    else:
                        range_start, _ = self.allocate_timestamp_range(expected_batches)
                for idx, (b_start, b_stop) in enumerate(batch_ranges):
                    self._check_cancelled(cancel_event)
                    batch_ts = fixed_ts if fixed_ts is not None else range_start + idx
                    self._submit_batch(
                        remapped_fqn,
                        key_ids[b_start:b_stop],
                        embeddings[b_start:b_stop],
                        batch_ts,
                        write_mode=write_mode,
                        initial_load=initial_load,
                    )
                self.flush(
                    expected_records=expected_records,
                    expected_batches=expected_batches,
                )
                return
            except (FeatureStoreUploadAborted, ValueError, TypeError):
                raise
            except Exception as exc:
                # Drain all in-flight SDK requests before retrying so stale
                # HTTP threads from the failed attempt cannot race with the
                # replay or later windows. Abort immediately if drain fails.
                try:
                    self.close()
                except Exception as close_exc:
                    drain_cause = close_exc.__cause__ or close_exc
                    logger.error(
                        "Failed to drain FeatureStore writer%s before retry (%s)",
                        context,
                        type(drain_cause).__name__,
                    )
                    raise FeatureStoreUploadError(
                        f"FeatureStore upload{context} could not drain the failed "
                        f"writer (upload error: {type(exc).__name__}: {exc}; "
                        f"drain error: {type(drain_cause).__name__}: {drain_cause})"
                    ) from exc

                self._check_cancelled(cancel_event)
                if attempt >= self.settings.max_retries:
                    raise FeatureStoreUploadError(
                        f"FeatureStore upload{context} failed after "
                        f"{attempt} attempts for the current upload window: {exc}"
                    ) from exc

                logger.warning(
                    "FeatureStore upload%s window attempt %s/%s failed (%s); "
                    "retrying after backoff",
                    context,
                    attempt,
                    self.settings.max_retries,
                    type(exc).__name__,
                )
                backoff = self.settings.retry_backoff_secs * attempt
                if backoff > 0:
                    if cancel_event is not None:
                        if cancel_event.wait(timeout=backoff):
                            raise FeatureStoreUploadAborted() from None
                    else:
                        time.sleep(backoff)
        raise AssertionError("unreachable FeatureStore retry state")

    @staticmethod
    def _check_cancelled(cancel_event: Optional[threading.Event]) -> None:
        """Raise ``FeatureStoreUploadAborted`` if ``cancel_event`` is set."""
        if cancel_event is not None and cancel_event.is_set():
            raise FeatureStoreUploadAborted()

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
                f"feature_store_py >= {_FEATURE_STORE_MIN_SDK_VERSION} "
                "as pinned in requirements/runtime.txt"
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
                    "use FLOAT embeddings, or recreate the feature view with "
                    f"feature_store_py >= {_FEATURE_STORE_MIN_SDK_VERSION}"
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


class FeatureStoreFullUploader:
    """Write bounded chunks, retrying only the current full-upload window.

    A dedicated :class:`FeatureStoreWriter` owns the SDK connection. Each
    :meth:`write` drains before returning, releasing all references to the
    source chunk. All batches share one initial timestamp allocated at
    :meth:`start` and use MERGE writes (with ``initial_load=True`` on the Arrow
    path); retried windows reuse their values and timestamp within the explicit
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
        quantized = embedding_field_type == FEATURE_STORE_EMBEDDING_TYPE_UINT8
        stored_dimensions = {
            name: dim
            + (DISTRIBUTED_SPARSE_QUANT_SCALE_OFFSET_BYTES if quantized else 0)
            for name, dim in dimensions.items()
        }
        self._writer = FeatureStoreWriter(
            config,
            stored_dimensions,
            embedding_field_type=embedding_field_type,
        )
        self._max_in_flight_batches = max_in_flight_batches
        self._initial_ts: int = 0
        self._started = False
        self._closed = False
        self._error: Optional[FeatureStoreUploadError] = None
        self._uploaded_records = 0
        self._total_records = 0
        self._last_progress_time = time.monotonic()

    def start(self, total_records: int) -> None:
        """Prepare the remote view and report the number of sparse rows to upload.

        Args:
            total_records: Total sparse embedding rows in the checkpoint export.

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
        self._initial_ts, _ = self._writer.allocate_timestamp_range(1)
        self._started = True
        self._total_records = total_records
        self._last_progress_time = time.monotonic()
        logger.info(
            "Sparse embedding upload to FeatureStore started: "
            "version=%s total_records=%s",
            self._writer.settings.version,
            self._total_records,
        )

    def _on_window_flushed(self, num_rows: int, num_batches: int) -> None:
        """Accumulate uploaded record counts and log throttled progress."""
        del num_batches
        self._uploaded_records += num_rows
        now = time.monotonic()
        if now - self._last_progress_time >= 30:
            logger.info(
                "Sparse embedding upload to FeatureStore progress: "
                "version=%s records=%s/%s progress=%.2f%%",
                self._writer.settings.version,
                self._uploaded_records,
                self._total_records,
                100.0 * self._uploaded_records / self._total_records
                if self._total_records
                else 100.0,
            )
            self._last_progress_time = now

    def write(self, embedding_name: str, keys: np.ndarray, values: np.ndarray) -> None:
        """Upload one bounded chunk, draining all windows before returning.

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
        try:
            self._writer.write_chunk(
                embedding_name,
                keys,
                values,
                write_mode=FEATURE_STORE_FULL_WRITE_MODE,
                max_in_flight_batches=self._max_in_flight_batches,
                refresh_ts_on_retry=False,
                fixed_ts=self._initial_ts,
                initial_load=True,
                on_window_flushed=self._on_window_flushed,
                context=" full export",
            )
        except FeatureStoreUploadError as exc:
            self._error = exc
            raise

    def close(self, raise_on_error: bool = True) -> None:
        """Close the SDK writer, optionally preserving an existing export error."""
        if self._closed:
            if raise_on_error and self._error is not None:
                raise self._error
            return
        self._closed = True
        has_error = self._error is not None
        self._close_writer(suppress_errors=has_error or not raise_on_error)
        if raise_on_error and self._error is not None:
            raise self._error
        if raise_on_error and self._started:
            logger.info(
                "Sparse embedding upload to FeatureStore completed: "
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
