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
import sys
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np
import pyarrow as pa
from google.protobuf.descriptor import FieldDescriptor
from parameterized import parameterized

from tzrec.protos.train_pb2 import FeatureStoreConfig
from tzrec.utils import feature_store_util, quant_util
from tzrec.utils.dynamic_embedding_export import get_dynamic_embedding_export
from tzrec.utils.feature_store_util import (
    FEATURE_STORE_DEFAULT_ENTITY_JOIN_ID,
    FEATURE_STORE_DEFAULT_ENTITY_NAME,
    FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
    FEATURE_STORE_EMBEDDING_TYPE_UINT8,
    FEATURE_STORE_FULL_WRITE_MODE,
    FEATURE_STORE_WRITE_MODE,
    FeatureStoreFullUploader,
    FeatureStoreUploadAborted,
    FeatureStoreUploadError,
    FeatureStoreUploadSettings,
    FeatureStoreWriter,
)
from tzrec.utils.npz_util import savez_streaming
from tzrec.utils.test_util import make_test_dir, parameterized_name_func

_TABLE_NAME = "model.ebc.embedding_bags.user_emb"


def _feature_store_config(**overrides) -> FeatureStoreConfig:
    config = FeatureStoreConfig(
        region="cn-test",
        project_name="project_a",
        feature_view_name="shared_embeddings",
        version="model_a@export_1",
        upload_batch_size=2,
        max_retries=1,
        retry_backoff_secs=0,
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


class _FakeView:
    pk_field = "embedding_name"
    sk_field = "key_id"
    embedding_field = "embedding"

    def __init__(
        self,
        summaries=None,
        close_error=None,
        max_workers=4,
        batch_size=1000,
        embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
    ):
        self.calls = []
        self.arrow_calls = []
        self.closed = []
        self.flush_calls = []
        self.embedding_field_type = embedding_field_type
        self._summaries = list(summaries or [])
        self._close_error = close_error
        self._batch_size = batch_size
        self._max_workers = max_workers
        self._pending_sizes = []

    def write_features(self, **kwargs):
        self.calls.append(kwargs)
        self._pending_sizes.append(len(kwargs["data"]))

    def write_features_arrow(
        self, *, batch, version, write_mode, ts, initial_load=False
    ):
        self.arrow_calls.append(
            {
                "batch": batch,
                "version": version,
                "write_mode": write_mode,
                "ts": ts,
                "initial_load": initial_load,
            }
        )
        dtype = (
            np.uint8
            if self.embedding_field_type == FEATURE_STORE_EMBEDDING_TYPE_UINT8
            else np.float32
        )
        data = [
            {
                self.pk_field: pk,
                self.sk_field: int(sk),
                self.embedding_field: np.asarray(emb, dtype=dtype),
            }
            for pk, sk, emb in zip(
                batch.column(self.pk_field).to_pylist(),
                batch.column(self.sk_field).to_pylist(),
                batch.column(self.embedding_field).to_pylist(),
            )
        ]
        self.calls.append(
            {"data": data, "version": version, "write_mode": write_mode, "ts": ts}
        )
        self._pending_sizes.append(len(data))

    def write_flush(self):
        pending_sizes = self._pending_sizes
        self._pending_sizes = []
        self.flush_calls.append(pending_sizes)
        if self._summaries:
            return self._summaries.pop(0)
        total_records = sum(pending_sizes)
        return {
            "total_batches": len(pending_sizes),
            "failed_batches": 0,
            "total_records": total_records,
            "success_records": total_records,
            "failed_records": 0,
            "errors": [],
        }

    def close(self, wait=True):
        self.closed.append(wait)
        if self._close_error is not None:
            raise self._close_error


class _FakeEntity:
    def __init__(self, name):
        self.feature_entity_name = name


class _FakeProject:
    def __init__(
        self,
        view,
        *,
        created_view=None,
        create_error=None,
        view_after_create_error=None,
        entity="existing_entity",
        entity_create_error=None,
    ):
        self._view = view
        self._created_view = created_view
        self._create_error = create_error
        self._view_after_create_error = view_after_create_error
        self._entity = entity
        self._entity_create_error = entity_create_error
        self.dynamic_get_calls = []
        self.create_calls = []
        self.entity_get_calls = []
        self.entity_create_calls = []

    def get_dynamic_embedding_feature_view(self, name, max_workers=None):
        self.dynamic_get_calls.append((name, max_workers))
        if self._view is not None:
            self._view._max_workers = max_workers
        return self._view

    def create_dynamic_embedding_feature_view(self, **kwargs):
        self.create_calls.append(kwargs)
        if self._create_error is not None:
            self._view = self._view_after_create_error
            raise self._create_error
        self._view = self._created_view or _FakeView()
        self._view._max_workers = kwargs.get("max_workers")
        self._view.embedding_field_type = kwargs.get(
            "embedding_field_type", FEATURE_STORE_EMBEDDING_TYPE_FLOAT
        )
        return self._view

    def get_entity(self, name):
        self.entity_get_calls.append(name)
        return self._entity

    def create_entity(self, name, join_id, parent_feature_entity_name=None):
        del parent_feature_entity_name
        self.entity_create_calls.append((name, join_id))
        if self._entity_create_error is not None:
            raise self._entity_create_error
        self._entity = _FakeEntity(name)
        return self._entity


class _FakeCredential:
    access_key_id = "fake-ak"
    access_key_secret = "fake-sk"
    security_token = "fake-sts"


class _FakeCredentialsClient:
    def get_credential(self):
        return _FakeCredential()


class _FakeClient:
    def __init__(self, project, kwargs):
        self._project = project
        self.kwargs = kwargs

    def get_project(self, name):
        del name
        return self._project


class _FakeClientFactory:
    def __init__(self, view, **project_kwargs):
        self.view = view
        self.calls = []
        self.project = _FakeProject(view, **project_kwargs)

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeClient(self.project, kwargs)


class _SequencedClientFactory:
    def __init__(self, views):
        self._projects = [_FakeProject(view) for view in views]
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeClient(self._projects.pop(0), kwargs)


class FeatureStoreWriterTest(unittest.TestCase):
    def setUp(self):
        self._cred_patch = mock.patch.object(
            FeatureStoreWriter,
            "_create_credentials_client",
            return_value=_FakeCredentialsClient(),
        )
        self._cred_patch.start()
        self.addCleanup(self._cred_patch.stop)

    def _writer(self, config=None, client_factory=None, **kwargs):
        kwargs.setdefault("embedding_dimensions", {_TABLE_NAME: 2})
        writer = FeatureStoreWriter(config or _feature_store_config(), **kwargs)
        if client_factory is not None:
            writer._create_client = lambda *a, **k: client_factory()
        self.addCleanup(writer.close)
        return writer

    def test_proto_groups_required_fields_before_optional_fields(self):
        required_fields = [
            "region",
            "project_name",
            "feature_view_name",
            "version",
        ]
        optional_fields = [
            "endpoint",
            "upload_batch_size",
            "max_retries",
            "retry_backoff_secs",
            "shutdown_timeout_secs",
            "max_pending_steps",
            "poll_interval_secs",
            "feature_view_ttl_secs",
            "feature_view_shard_count",
            "feature_view_replication_count",
            "upload_format",
            "test_mode",
            "max_workers",
            "feature_view_shard_hash_mode",
        ]
        fields = list(FeatureStoreConfig.DESCRIPTOR.fields)

        self.assertEqual(
            [field.name for field in fields], required_fields + optional_fields
        )
        self.assertTrue(
            all(
                field.label == FieldDescriptor.LABEL_REQUIRED
                for field in fields[: len(required_fields)]
            )
        )
        self.assertTrue(
            all(
                field.label == FieldDescriptor.LABEL_OPTIONAL
                for field in fields[len(required_fields) :]
            )
        )
        for field_name in required_fields:
            with self.subTest(field_name=field_name):
                config = _feature_store_config()
                config.ClearField(field_name)
                with self.assertRaisesRegex(ValueError, field_name):
                    FeatureStoreUploadSettings.from_proto(config)

    def test_config_validation_and_region_fallback(self):
        config = _feature_store_config(region="")
        with mock.patch.dict(os.environ, {"ALIBABA_CLOUD_REGION": "cn-env"}):
            settings = FeatureStoreUploadSettings.from_proto(config)
        self.assertEqual(settings.region, "cn-env")
        self.assertEqual(settings.upload_format, "ARROW")
        self.assertEqual(settings.feature_view_shard_hash_mode, "pk_sk")
        # Legacy worker fields on FeatureStoreConfig remain accepted.
        legacy_settings = FeatureStoreUploadSettings.from_proto(
            _feature_store_config(
                shutdown_timeout_secs=120, max_pending_steps=16, poll_interval_secs=2
            )
        )
        self.assertEqual(legacy_settings.project_name, "project_a")

        with self.assertRaisesRegex(ValueError, "explicit non-default version"):
            FeatureStoreUploadSettings.from_proto(
                _feature_store_config(version="default")
            )
        with self.assertRaisesRegex(ValueError, "max_workers must be > 0"):
            FeatureStoreUploadSettings.from_proto(_feature_store_config(max_workers=0))
        with self.assertRaisesRegex(ValueError, "must be <= 1000"):
            FeatureStoreUploadSettings.from_proto(
                _feature_store_config(upload_batch_size=1001)
            )
        with self.assertRaisesRegex(ValueError, "upload_format must be one of"):
            FeatureStoreUploadSettings.from_proto(
                _feature_store_config(upload_format="CSV")
            )
        with self.assertRaisesRegex(
            ValueError, "feature_view_shard_hash_mode must be one of"
        ):
            FeatureStoreUploadSettings.from_proto(
                _feature_store_config(feature_view_shard_hash_mode="invalid")
            )

    def test_create_client_forwards_only_credential_kwargs(self):
        recorded = {}

        class _RecordingClient:
            def __init__(self, **kwargs):
                recorded.update(kwargs)

        fake_module = types.ModuleType("feature_store_py")
        fake_module.FeatureStoreClient = _RecordingClient
        with mock.patch.dict(sys.modules, {"feature_store_py": fake_module}):
            writer = self._writer()
            client = writer._create_client()
        self.assertIsInstance(client, _RecordingClient)
        self.assertEqual(
            set(recorded),
            {
                "access_key_id",
                "access_key_secret",
                "region",
                "endpoint",
                "security_token",
                "featuredb_username",
                "featuredb_password",
                "test_mode",
            },
        )

    def test_open_creates_missing_view_and_default_entity(self):
        created_view = _FakeView()
        factory = _FakeClientFactory(None, created_view=created_view, entity=None)
        writer = self._writer(
            _feature_store_config(max_workers=8), client_factory=factory
        )
        writer.open()
        writer.close()

        self.assertEqual(
            factory.project.entity_create_calls,
            [
                (
                    FEATURE_STORE_DEFAULT_ENTITY_NAME,
                    FEATURE_STORE_DEFAULT_ENTITY_JOIN_ID,
                )
            ],
        )
        self.assertEqual(
            factory.project.create_calls,
            [
                {
                    "name": "shared_embeddings",
                    "entity": FEATURE_STORE_DEFAULT_ENTITY_NAME,
                    "pk_field_name": feature_store_util.FEATURE_STORE_PK_FIELD,
                    "sk_field_name": feature_store_util.FEATURE_STORE_SK_FIELD,
                    "embedding_field_name": (
                        feature_store_util.FEATURE_STORE_VALUE_FIELD
                    ),
                    "pk_field_type": "STRING",
                    "sk_field_type": "INT64",
                    "ttl": 1296000,
                    "shard_count": 20,
                    "replication_count": 1,
                    "max_workers": 8,
                    "embedding_field_type": FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
                    "shard_hash_mode": "pk_sk",
                }
            ],
        )
        self.assertEqual(created_view.closed, [True])

    def test_open_validates_schema_embedding_type_and_sdk_limits(self):
        view = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT)
        writer = self._writer(
            client_factory=_FakeClientFactory(view),
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
        )
        with self.assertRaisesRegex(RuntimeError, "embedding type mismatch"):
            writer.open()

        untyped = _FakeView(embedding_field_type=None)
        writer_ok = self._writer(client_factory=_FakeClientFactory(untyped))
        writer_ok.open()
        writer_ok.close()
        writer_untyped_uint8 = self._writer(
            client_factory=_FakeClientFactory(untyped),
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
        )
        with self.assertRaisesRegex(RuntimeError, "embedding type mismatch"):
            writer_untyped_uint8.open()

        small_batch_view = _FakeView(batch_size=1)
        writer_small = self._writer(
            _feature_store_config(upload_batch_size=2),
            client_factory=_FakeClientFactory(small_batch_view),
        )
        with self.assertRaisesRegex(RuntimeError, "SDK batch_size is smaller"):
            writer_small.open()

    @parameterized.expand(
        [("embedding_field_type",), ("max_workers",), ("shard_hash_mode",)],
        name_func=parameterized_name_func,
    )
    def test_create_type_error_reports_feature_store_py_version(self, keyword):
        factory = _FakeClientFactory(
            None,
            create_error=TypeError(
                "create_dynamic_embedding_feature_view() got an unexpected "
                f"keyword argument '{keyword}'"
            ),
        )
        writer = self._writer(client_factory=factory)
        with self.assertRaisesRegex(RuntimeError, r"feature_store_py.*2\.2\.17\.dev1"):
            writer.open()

    def test_open_non_primary_rank_and_wait_exhaustion(self):
        # Non-primary rank opens existing view without creating.
        existing = _FakeView()
        factory = _FakeClientFactory(existing)
        writer = self._writer(client_factory=factory, manage_remote_view=False)
        writer.open()
        writer.close()
        self.assertEqual(factory.project.create_calls, [])

        # Non-primary rank still enforces embedding_field_type.
        wrong_type = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT)
        writer_bad = self._writer(
            client_factory=_FakeClientFactory(wrong_type),
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
            manage_remote_view=False,
        )
        with self.assertRaisesRegex(RuntimeError, "embedding type mismatch"):
            writer_bad.open()

        # Non-primary rank fails when view remains absent after bounded waits.
        missing_factory = _FakeClientFactory(None)
        writer_missing = self._writer(
            _feature_store_config(max_retries=2, retry_backoff_secs=0),
            client_factory=missing_factory,
            manage_remote_view=False,
        )
        with self.assertRaisesRegex(RuntimeError, "rank-zero uploader must create it"):
            writer_missing.open()
        self.assertEqual(missing_factory.project.create_calls, [])
        self.assertEqual(len(missing_factory.project.dynamic_get_calls), 3)

        # Wait helper chains the underlying SDK error when retries are exhausted.
        err_factory = _FakeClientFactory(None, create_error=RuntimeError("race"))
        err_factory.project.get_dynamic_embedding_feature_view = mock.Mock(
            side_effect=[
                None,
                RuntimeError("sdk poll failed"),
                RuntimeError("still down"),
            ]
        )
        writer_wait = self._writer(
            _feature_store_config(max_retries=2, retry_backoff_secs=0),
            client_factory=err_factory,
        )
        with self.assertRaisesRegex(
            RuntimeError, "did not become ready after creation"
        ) as ctx:
            writer_wait.open()
        self.assertIsInstance(ctx.exception.__cause__, RuntimeError)
        self.assertIn("still down", str(ctx.exception.__cause__))

    def test_open_recovers_from_concurrent_view_creation(self):
        concurrent_view = _FakeView()
        factory = _FakeClientFactory(
            None,
            create_error=RuntimeError("already exists"),
            view_after_create_error=concurrent_view,
        )
        writer = self._writer(
            _feature_store_config(max_workers=6), client_factory=factory
        )
        writer.open()
        self.assertEqual(writer.max_workers, 6)
        writer.close()
        self.assertEqual(concurrent_view.closed, [True])

    @parameterized.expand(
        [("ARROW",), ("JSON",)],
        name_func=parameterized_name_func,
    )
    def test_write_chunk_remaps_pk_and_uploads_arrow_or_json(self, upload_format):
        user_table = "model.ebc_user.embedding_bags.user_emb"
        view = _FakeView()
        writer = self._writer(
            _feature_store_config(upload_format=upload_format, upload_batch_size=2),
            client_factory=_FakeClientFactory(view),
            embedding_dimensions={user_table: 2},
        )
        keys = np.array([-7, 0, 2**60 + 1], dtype=np.int64)
        values = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)

        remapped = writer.write_chunk(
            user_table,
            keys,
            values,
            write_mode=FEATURE_STORE_WRITE_MODE,
            max_in_flight_batches=2,
        )
        self.assertEqual(remapped, _TABLE_NAME)
        self.assertEqual(view.flush_calls, [[2, 1]])
        rows = [row for call in view.calls for row in call["data"]]
        self.assertEqual([r["embedding_name"] for r in rows], [_TABLE_NAME] * 3)
        np.testing.assert_array_equal([r["key_id"] for r in rows], keys)
        np.testing.assert_array_equal([r["embedding"] for r in rows], values)
        if upload_format == "ARROW":
            self.assertEqual(len(view.arrow_calls), 2)
            self.assertEqual({c["initial_load"] for c in view.arrow_calls}, {False})
        else:
            self.assertEqual(view.arrow_calls, [])

    def test_write_chunk_byte_budget_splits_and_rejects_oversized_row(self):
        view = _FakeView()
        writer = self._writer(
            _feature_store_config(upload_batch_size=100),
            client_factory=_FakeClientFactory(view),
            embedding_dimensions={_TABLE_NAME: 512, "wide": 2048},
        )
        with mock.patch.object(feature_store_util, "_MAX_BATCH_BYTES", 8192):
            writer.write_chunk(
                _TABLE_NAME,
                np.arange(3, dtype=np.int64),
                np.zeros((3, 512), dtype=np.float32),
                write_mode=FEATURE_STORE_WRITE_MODE,
                max_in_flight_batches=2,
            )
            with self.assertRaisesRegex(ValueError, "one embedding row"):
                writer.write_chunk(
                    "wide",
                    np.array([1], dtype=np.int64),
                    np.zeros((1, 2048), dtype=np.float32),
                    write_mode=FEATURE_STORE_FULL_WRITE_MODE,
                    max_in_flight_batches=2,
                )
        self.assertEqual(view.flush_calls, [[1, 1], [1]])

    @parameterized.expand(
        [
            ("delta_refreshes_ts", FEATURE_STORE_WRITE_MODE, True),
            ("full_reuses_ts", FEATURE_STORE_FULL_WRITE_MODE, False),
        ],
        name_func=parameterized_name_func,
    )
    def test_write_chunk_retry_skips_prior_windows_and_handles_timestamps(
        self, _name, write_mode, refresh_ts
    ):
        first, second = _FakeView(), _FakeView()
        orig_flush = first.write_flush

        def fail_second_window():
            summary = orig_flush()
            if len(first.flush_calls) == 2:
                summary["failed_records"] = 1
                summary["success_records"] -= 1
            return summary

        first.write_flush = fail_second_window
        # Constant clock also verifies strict monotonic ts lower-bound increments.
        writer = self._writer(
            _feature_store_config(
                upload_batch_size=1, max_retries=2, retry_backoff_secs=0
            ),
            client_factory=_SequencedClientFactory([first, second]),
            clock_ms=lambda: 1000,
        )
        writer.write_chunk(
            _TABLE_NAME,
            np.arange(5, dtype=np.int64),
            np.ones((5, 2), dtype=np.float32),
            write_mode=write_mode,
            max_in_flight_batches=2,
            refresh_ts_on_retry=refresh_ts,
        )

        # Window 0 (keys 0, 1) succeeded on first view and is not replayed.
        self.assertEqual([c["data"][0]["key_id"] for c in second.calls], [2, 3, 4])
        self.assertEqual(first.closed, [True])
        first_win1_ts = [c["ts"] for c in first.calls[2:4]]
        retry_win1_ts = [c["ts"] for c in second.calls[:2]]
        self.assertEqual(first_win1_ts, [1002, 1003])
        if refresh_ts:
            self.assertGreater(retry_win1_ts[0], first_win1_ts[-1])
        else:
            self.assertEqual(retry_win1_ts, first_win1_ts)

    def test_write_chunk_drain_failure_aborts_immediately_without_retry(self):
        upload_err = RuntimeError("flush failed")
        first = _FakeView(close_error=RuntimeError("drain hung"))
        first.write_flush = mock.Mock(side_effect=upload_err)
        factory = _SequencedClientFactory([first, _FakeView()])
        writer = self._writer(
            _feature_store_config(max_retries=3, retry_backoff_secs=0),
            client_factory=factory,
        )
        with self.assertRaisesRegex(
            FeatureStoreUploadError, "could not drain.*flush failed.*drain hung"
        ) as ctx:
            writer.write_chunk(
                _TABLE_NAME,
                np.array([1], dtype=np.int64),
                np.ones((1, 2), dtype=np.float32),
                write_mode=FEATURE_STORE_WRITE_MODE,
                max_in_flight_batches=2,
                refresh_ts_on_retry=True,
            )
        self.assertIs(ctx.exception.__cause__, upload_err)
        self.assertEqual(len(factory.calls), 1)
        self.assertEqual(first.closed, [True])

    def test_write_chunk_cancel_event_interrupts_retry_backoff(self):
        first = _FakeView(summaries=[{}])
        second = _FakeView()
        factory = _SequencedClientFactory([first, second])
        writer = self._writer(
            _feature_store_config(max_retries=3, retry_backoff_secs=60),
            client_factory=factory,
        )
        cancel_event = threading.Event()

        def trigger_cancel():
            cancel_event.set()

        timer = threading.Timer(0.05, trigger_cancel)
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaises(FeatureStoreUploadAborted):
            writer.write_chunk(
                _TABLE_NAME,
                np.array([1], dtype=np.int64),
                np.ones((1, 2), dtype=np.float32),
                write_mode=FEATURE_STORE_WRITE_MODE,
                max_in_flight_batches=2,
                refresh_ts_on_retry=True,
                cancel_event=cancel_event,
            )
        self.assertEqual(len(factory.calls), 1)

    def test_write_chunk_validation_errors_are_not_retried(self):
        factory = _FakeClientFactory(_FakeView())
        writer = self._writer(
            _feature_store_config(max_retries=3), client_factory=factory
        )
        ok_keys = np.array([1], np.int64)
        ok_vals = np.ones((1, 2), np.float32)
        cases = [
            ("", ok_keys, ok_vals),
            ("unknown", ok_keys, ok_vals),
            (_TABLE_NAME, np.array([1], np.int32), ok_vals),
            (_TABLE_NAME, ok_keys, np.ones((1, 2), np.float64)),
            (_TABLE_NAME, ok_keys, np.ones((1, 3), np.float32)),
            (_TABLE_NAME, np.array([-1], np.int64), ok_vals),
            (_TABLE_NAME, ok_keys, np.array([[np.nan, 0.0]], np.float32)),
            (_TABLE_NAME, ok_keys, np.array([[np.inf, 0.0]], np.float32)),
        ]
        for fqn, keys, values in cases:
            with self.assertRaises(ValueError):
                writer.write_chunk(
                    fqn,
                    keys,
                    values,
                    write_mode=FEATURE_STORE_WRITE_MODE,
                    max_in_flight_batches=2,
                )
        self.assertEqual(factory.calls, [])

    def test_write_chunk_fixed_ts_validation_and_retry_reuse(self):
        first, second = _FakeView(summaries=[{}]), _FakeView()
        writer = self._writer(
            _feature_store_config(
                upload_batch_size=1, max_retries=2, retry_backoff_secs=0
            ),
            client_factory=_SequencedClientFactory([first, second]),
        )
        ok_keys = np.array([1, 2], dtype=np.int64)
        ok_vals = np.ones((2, 2), dtype=np.float32)

        for bad_ts in (0, -5, True):
            with self.assertRaisesRegex(ValueError, "fixed_ts must be a positive int"):
                writer.write_chunk(
                    _TABLE_NAME,
                    ok_keys,
                    ok_vals,
                    write_mode=FEATURE_STORE_FULL_WRITE_MODE,
                    fixed_ts=bad_ts,
                )
        with self.assertRaisesRegex(ValueError, "fixed_ts cannot be combined"):
            writer.write_chunk(
                _TABLE_NAME,
                ok_keys,
                ok_vals,
                write_mode=FEATURE_STORE_FULL_WRITE_MODE,
                refresh_ts_on_retry=True,
                fixed_ts=123456,
            )

        writer.write_chunk(
            _TABLE_NAME,
            ok_keys,
            ok_vals,
            write_mode=FEATURE_STORE_FULL_WRITE_MODE,
            max_in_flight_batches=2,
            fixed_ts=123456,
            initial_load=True,
        )
        all_calls = first.arrow_calls + second.arrow_calls
        self.assertEqual(len(first.arrow_calls), 2)
        self.assertEqual(len(second.arrow_calls), 2)
        self.assertEqual({c["ts"] for c in all_calls}, {123456})
        self.assertEqual({c["write_mode"] for c in all_calls}, {"MERGE"})
        self.assertEqual({c["initial_load"] for c in all_calls}, {True})


class FeatureStoreFullUploaderTest(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(FeatureStoreWriter, "_create_credentials_client")
        patch.start()
        self.addCleanup(patch.stop)

    def _uploader(self, views, dimensions=None, **kwargs):
        config = FeatureStoreConfig(
            region="cn-test",
            project_name="project_a",
            feature_view_name="embeddings",
            version="export_1",
            upload_batch_size=kwargs.pop("upload_batch_size", 1000),
            max_retries=kwargs.pop("max_retries", 1),
            retry_backoff_secs=kwargs.pop("retry_backoff_secs", 0),
            upload_format=kwargs.pop("upload_format", "ARROW"),
        )
        uploader = FeatureStoreFullUploader(
            config, dimensions or {_TABLE_NAME: 2}, **kwargs
        )
        uploader._writer._create_client = mock.Mock(
            side_effect=[_FakeClient(_FakeProject(view), {}) for view in views]
        )
        self.addCleanup(uploader.close, raise_on_error=False)
        return uploader

    @parameterized.expand([("ARROW",), ("JSON",)], name_func=parameterized_name_func)
    def test_splits_rows_and_drains_chunk_via_shared_writer(self, upload_format):
        view = _FakeView()
        uploader = self._uploader(
            [view], max_in_flight_batches=2, upload_format=upload_format
        )
        keys = np.arange(2501, dtype=np.int64)
        values = np.arange(5002, dtype=np.float32).reshape(-1, 2)
        uploader.start(total_records=len(keys))
        with mock.patch.object(
            uploader._writer,
            "write_chunk",
            wraps=uploader._writer.write_chunk,
        ) as write_chunk:
            uploader.write(_TABLE_NAME, keys, values)
        self.assertEqual(write_chunk.call_count, 1)
        self.assertEqual(view.flush_calls, [[1000, 1000], [501]])
        rows = [row for call in view.calls for row in call["data"]]
        np.testing.assert_array_equal([row["key_id"] for row in rows], keys)
        np.testing.assert_array_equal([row["embedding"] for row in rows], values)
        self.assertEqual({call["write_mode"] for call in view.calls}, {"MERGE"})
        self.assertEqual({call["version"] for call in view.calls}, {"export_1"})
        timestamps = {call["ts"] for call in view.calls}
        self.assertEqual(len(timestamps), 1)
        self.assertGreater(next(iter(timestamps)), 0)
        if upload_format == "ARROW":
            self.assertEqual(
                {call["initial_load"] for call in view.arrow_calls}, {True}
            )
        else:
            self.assertEqual(view.arrow_calls, [])
            self.assertTrue(all("initial_load" not in call for call in view.calls))
        uploader.close()
        self.assertEqual(view.closed, [True])

    def test_uint8_preserves_bytes_and_remaps_table(self):
        table_name = "model.ebc_user.embedding_bags.user_emb"
        view = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8)
        uploader = self._uploader(
            [view],
            dimensions={table_name: 2},
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
        )
        values = np.array([[0, 255, 12, 128, 254, 17]], dtype=np.uint8)
        uploader.start(total_records=1)
        uploader.write(table_name, np.array([7], dtype=np.int64), values)
        batch = view.arrow_calls[0]["batch"]
        self.assertEqual(batch.column("embedding").type, pa.list_(pa.uint8()))
        np.testing.assert_array_equal(batch.column("embedding").to_pylist(), values)
        self.assertEqual(batch.column("embedding_name").to_pylist(), [_TABLE_NAME])

    def test_quantized_checkpoint_upload_matches_npz(self):
        test_dir = make_test_dir("quantized_export_upload_")
        self.addCleanup(shutil.rmtree, test_dir)
        directory = os.path.join(test_dir, "dynamicemb", "model.ebc")
        os.makedirs(directory)
        keys = np.array([-7, 2**60 + 1, 0], dtype=np.int64)
        values = np.array([[-2.0, 2.0], [-1.0, 1.0], [0.25, 0.75]], dtype=np.float32)
        for rank, rows in enumerate((slice(0, 2), slice(2, 3))):
            for field, array in (
                ("keys", keys),
                ("values", values),
                ("scores", np.arange(3, dtype=np.int64)),
            ):
                array[rows].tofile(
                    os.path.join(
                        directory, f"user_emb_emb_{field}.rank_{rank}.world_size_2"
                    )
                )
        view = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8)
        uploader = self._uploader(
            [view], embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8
        )
        arrays, metadata = get_dynamic_embedding_export(
            test_dir,
            {_TABLE_NAME: 2},
            read_chunk_bytes=16,
            quant_format="QUint8RowwiseF16",
            on_values=uploader.write,
        )
        uploader.start(total_records=metadata[_TABLE_NAME]["shape"][0])
        npz_path = os.path.join(test_dir, "export.npz")
        savez_streaming(npz_path, arrays)
        uploader.close()
        self.assertEqual(len(view.arrow_calls), 3)
        self.assertEqual({call["write_mode"] for call in view.arrow_calls}, {"MERGE"})
        self.assertEqual({call["initial_load"] for call in view.arrow_calls}, {True})
        self.assertEqual(len({call["ts"] for call in view.arrow_calls}), 1)
        uploaded_keys = [
            key
            for call in view.arrow_calls
            for key in call["batch"].column("key_id").to_pylist()
        ]
        uploaded_values = np.array(
            [
                row
                for call in view.arrow_calls
                for row in call["batch"].column("embedding").to_pylist()
            ],
            dtype=np.uint8,
        )
        with np.load(npz_path) as exported:
            np.testing.assert_array_equal(
                uploaded_keys, exported[f"{_TABLE_NAME}.keys"]
            )
            np.testing.assert_array_equal(
                uploaded_values, exported[f"{_TABLE_NAME}.values"]
            )
        np.testing.assert_allclose(
            quant_util.dequantize_quint8_rowwise_f16(uploaded_values, emb_dim=2),
            values,
            atol=5e-3,
        )
        self.assertEqual(uploader._uploaded_records, 3)

    def test_empty_chunk_does_not_submit(self):
        view = _FakeView()
        uploader = self._uploader([view])
        uploader.start(total_records=0)
        uploader.write(
            _TABLE_NAME, np.empty(0, dtype=np.int64), np.empty((0, 2), dtype=np.float32)
        )
        with self.assertLogs("tzrec", level="INFO") as logs:
            uploader.close()
        self.assertIn("records=0/0 progress=100.00%", logs.output[-1])
        self.assertEqual(view.calls, [])
        self.assertEqual(view.flush_calls, [])

    def test_progress_reports_total_rows_and_percentage(self):
        view = _FakeView()
        with (
            mock.patch.object(
                feature_store_util.time, "monotonic", return_value=0
            ) as clock,
            self.assertLogs("tzrec", level="INFO") as logs,
        ):
            uploader = self._uploader([view])
            uploader.start(total_records=5)
            for now, keys in ((31, [0, 1]), (32, [2, 3]), (62, [4])):
                clock.return_value = now
                uploader.write(
                    _TABLE_NAME,
                    np.array(keys, dtype=np.int64),
                    np.ones((len(keys), 2), dtype=np.float32),
                )
            uploader.close()
        messages = [record.getMessage() for record in logs.records]
        self.assertEqual(
            messages,
            [
                "Sparse embedding upload to FeatureStore started: "
                "version=export_1 total_records=5",
                "Sparse embedding upload to FeatureStore progress: "
                "version=export_1 records=2/5 progress=40.00%",
                "Sparse embedding upload to FeatureStore progress: "
                "version=export_1 records=5/5 progress=100.00%",
                "Sparse embedding upload to FeatureStore completed: "
                "version=export_1 records=5/5 progress=100.00%",
            ],
        )

    def test_incomplete_summary_propagates_on_write_and_close(self):
        views = [_FakeView(summaries=[{}]), _FakeView(summaries=[{}])]
        uploader = self._uploader(views, max_retries=2)
        uploader.start(total_records=1)
        with self.assertRaisesRegex(FeatureStoreUploadError, "2 attempts"):
            uploader.write(
                _TABLE_NAME,
                np.array([1], dtype=np.int64),
                np.ones((1, 2), dtype=np.float32),
            )
        self.assertEqual(uploader._writer._create_client.call_count, 2)
        with self.assertRaises(FeatureStoreUploadError):
            uploader.close()
        uploader.close(raise_on_error=False)

    def test_close_preserves_latched_error_when_sdk_close_fails(self):
        view = _FakeView(close_error=RuntimeError("close failed"))
        uploader = self._uploader([view])
        uploader.start(total_records=1)
        latched_error = FeatureStoreUploadError("original upload failure")
        uploader._error = latched_error
        with self.assertRaises(FeatureStoreUploadError) as error:
            uploader.close()
        self.assertIs(error.exception, latched_error)
        self.assertTrue(uploader._closed)
        self.assertEqual(view.closed, [True])

    def test_close_surfaces_sdk_failure_after_successful_flush(self):
        view = _FakeView(close_error=RuntimeError("close failed"))
        uploader = self._uploader([view])
        uploader.start(total_records=1)
        with self.assertRaisesRegex(FeatureStoreUploadError, "writer close failed"):
            uploader.close()

    def test_blocking_flush_applies_backpressure(self):
        view = _FakeView()
        uploader = self._uploader([view], upload_batch_size=1, max_in_flight_batches=2)
        flush = view.write_flush
        entered = threading.Event()
        release = threading.Event()

        def blocking_flush():
            entered.set()
            if not release.wait(timeout=10):
                raise RuntimeError("test did not release flush")
            return flush()

        view.write_flush = blocking_flush
        uploader.start(total_records=5)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                uploader.write,
                _TABLE_NAME,
                np.arange(5, dtype=np.int64),
                np.ones((5, 2), dtype=np.float32),
            )
            try:
                self.assertTrue(entered.wait(timeout=10))
                self.assertFalse(future.done())
                self.assertEqual(len(view.calls), 2)
            finally:
                release.set()
            future.result(timeout=10)
        self.assertEqual(view.flush_calls, [[1, 1], [1, 1], [1]])

    @parameterized.expand(
        [
            ("zero_window", {_TABLE_NAME: 2}, 0, "max_in_flight_batches"),
            ("negative_window", {_TABLE_NAME: 2}, -1, "max_in_flight_batches"),
            ("empty_name", {"": 2}, 1, "names must be nonempty"),
            ("zero_dimension", {_TABLE_NAME: 0}, 1, "dimensions positive"),
            ("negative_dimension", {_TABLE_NAME: -1}, 1, "dimensions positive"),
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_constructor_contract(self, _name, dimensions, window, error):
        with self.assertRaisesRegex(ValueError, error):
            self._uploader(
                [_FakeView()], dimensions=dimensions, max_in_flight_batches=window
            )

    @parameterized.expand(
        [
            (
                "write_before_start",
                False,
                False,
                "write",
                RuntimeError,
                "started and open",
            ),
            (
                "write_after_close",
                True,
                True,
                "write",
                RuntimeError,
                "started and open",
            ),
            ("start_after_close", True, True, "start", RuntimeError, "already closed"),
            ("unknown_table", True, False, "unknown", ValueError, "absent from model"),
        ],
        name_func=parameterized_name_func,
    )
    def test_lifecycle_guards(self, _name, start, close, operation, error_type, error):
        view = _FakeView()
        uploader = self._uploader([view])
        if start:
            uploader.start(total_records=1)
        if close:
            uploader.close()
        with self.assertRaisesRegex(error_type, error):
            if operation == "start":
                uploader.start(total_records=1)
            else:
                uploader.write(
                    "unknown" if operation == "unknown" else _TABLE_NAME,
                    np.array([1], dtype=np.int64),
                    np.ones((1, 2), dtype=np.float32),
                )
        self.assertEqual(view.calls, [])

    def test_retry_backoff_scales_with_attempt(self):
        views = [_FakeView(summaries=[{}]), _FakeView(summaries=[{}]), _FakeView()]
        uploader = self._uploader(views, max_retries=3, retry_backoff_secs=1)
        uploader.start(total_records=1)
        with mock.patch.object(feature_store_util.time, "sleep") as sleep:
            uploader.write(
                _TABLE_NAME,
                np.array([1], dtype=np.int64),
                np.ones((1, 2), dtype=np.float32),
            )
        self.assertEqual(sleep.call_args_list, [mock.call(1), mock.call(2)])
        self.assertEqual(uploader._uploaded_records, 1)
        self.assertEqual(uploader._writer._create_client.call_count, 3)

    def test_full_uploader_never_activates_version(self):
        view = _FakeView()
        view.activate_version = mock.Mock()
        uploader = self._uploader([view])
        uploader.start(total_records=1)
        uploader.write(
            _TABLE_NAME,
            np.array([1], dtype=np.int64),
            np.ones((1, 2), dtype=np.float32),
        )
        uploader.close()
        view.activate_version.assert_not_called()

    def test_all_chunks_and_tables_share_one_initial_timestamp(self):
        other_table = "model.ebc.embedding_bags.item_emb"
        view = _FakeView()
        uploader = self._uploader(
            [view],
            dimensions={_TABLE_NAME: 2, other_table: 2},
            upload_batch_size=2,
            max_in_flight_batches=2,
        )
        ticks = iter([1000, 2000, 3000, 4000, 5000])
        uploader._writer._clock_ms = lambda: next(ticks)
        uploader.start(total_records=6)
        uploader.write(
            _TABLE_NAME,
            np.array([1, 2, 3], dtype=np.int64),
            np.ones((3, 2), dtype=np.float32),
        )
        uploader.write(
            _TABLE_NAME,
            np.array([4], dtype=np.int64),
            np.ones((1, 2), dtype=np.float32),
        )
        uploader.write(
            other_table,
            np.array([10, 11], dtype=np.int64),
            np.ones((2, 2), dtype=np.float32),
        )
        uploader.close()

        self.assertEqual(len(view.arrow_calls), 4)
        self.assertEqual({call["ts"] for call in view.arrow_calls}, {1000})
        self.assertEqual({call["write_mode"] for call in view.arrow_calls}, {"MERGE"})
        self.assertEqual({call["initial_load"] for call in view.arrow_calls}, {True})

    def test_initial_load_type_error_fails_fast_with_sdk_version(self):
        def legacy_write_features_arrow(*, batch, version, write_mode, ts):
            del batch, version, write_mode, ts

        views = [_FakeView(), _FakeView()]
        for view in views:
            view.write_features_arrow = legacy_write_features_arrow
        uploader = self._uploader(views, max_retries=3, retry_backoff_secs=1)
        uploader.start(total_records=1)
        with mock.patch.object(feature_store_util.time, "sleep") as sleep:
            with self.assertRaisesRegex(
                TypeError, r"initial_load.*feature_store_py >= 2\.2\.17\.dev1"
            ) as ctx:
                uploader.write(
                    _TABLE_NAME,
                    np.array([1], dtype=np.int64),
                    np.ones((1, 2), dtype=np.float32),
                )

        self.assertIsInstance(ctx.exception.__cause__, TypeError)
        self.assertEqual(uploader._writer._create_client.call_count, 1)
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
