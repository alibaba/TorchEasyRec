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
import shutil
import sys
import threading
import time
import types
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np
import pyarrow as pa
from google.protobuf.descriptor import FieldDescriptor
from parameterized import parameterized

from tzrec.protos.train_pb2 import FeatureStoreConfig
from tzrec.utils import feature_store_uploader, quant_util
from tzrec.utils.delta_embedding_dump import (
    _DELTA_DUMP_QUANT_SCHEMA,
    _DELTA_DUMP_SCHEMA,
)
from tzrec.utils.dynamic_embedding_export import get_dynamic_embedding_export
from tzrec.utils.feature_store_uploader import (
    FEATURE_STORE_DEFAULT_ENTITY_JOIN_ID,
    FEATURE_STORE_DEFAULT_ENTITY_NAME,
    FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
    FEATURE_STORE_EMBEDDING_TYPE_UINT8,
    FeatureStoreDeltaUploader,
    FeatureStoreFullUploader,
    FeatureStoreUploadError,
    FeatureStoreUploadSettings,
    FeatureStoreWriter,
    RawDeltaChunk,
)
from tzrec.utils.npz_util import savez_streaming
from tzrec.utils.test_util import make_test_dir, parameterized_name_func


def _feature_store_config(**overrides) -> FeatureStoreConfig:
    config = FeatureStoreConfig(
        region="cn-test",
        project_name="project_a",
        feature_view_name="shared_embeddings",
        version="model_a@export_1",
        upload_batch_size=2,
        max_retries=1,
        retry_backoff_secs=0,
        shutdown_timeout_secs=5,
        max_pending_steps=8,
        poll_interval_secs=1,
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


def _row(
    step: int,
    rank: int,
    key_id: int,
    values,
    name: str = "user_emb",
    world_size: int = 1,
):
    return {
        "global_step": step,
        "rank": rank,
        "world_size": world_size,
        "feature_name": "user_id",
        "table_fqn": f"model.ebc.embedding_bags.{name}",
        "key_id": key_id,
        "embedding": values,
        "source": "model_delta_tracker",
    }


def _delta_table(rows) -> pa.Table:
    if rows:
        return pa.Table.from_pylist(rows, schema=_DELTA_DUMP_SCHEMA)
    return _DELTA_DUMP_SCHEMA.empty_table()


def _wait_for_completed_step(uploader, step, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if uploader.completed_upload()[0] >= step:
            return
        time.sleep(0.01)
    raise AssertionError(f"upload watermark did not reach step {step}")


class _FakeView:
    pk_field = "embedding_name"
    sk_field = "key_id"
    embedding_field = "embedding"

    def __init__(
        self,
        summaries=None,
        close_error=None,
        max_workers=4,
        embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
    ):
        self.calls = []
        self.arrow_calls = []
        self.closed = []
        self.flush_calls = []
        self.embedding_field_type = embedding_field_type
        self._summaries = list(summaries or [])
        self._close_error = close_error
        self._batch_size = 1000
        self._max_workers = max_workers
        self._pending_sizes = []

    def write_features(self, **kwargs):
        self.calls.append(kwargs)
        self._pending_sizes.append(len(kwargs["data"]))

    def write_features_arrow(self, *, batch, version, write_mode, ts):
        # Decode the Arrow wire batch into the same {data, version, write_mode,
        # ts} call shape as write_features, so the existing JSON-path assertions
        # also exercise the default Arrow path unchanged. The raw batch is kept
        # on arrow_calls for column-type / column-name assertions.
        self.arrow_calls.append(
            {"batch": batch, "version": version, "write_mode": write_mode, "ts": ts}
        )
        data = [
            {
                self.pk_field: pk,
                self.sk_field: int(sk),
                self.embedding_field: np.asarray(emb, dtype=np.float32),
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


class _BlockingView(_FakeView):
    def __init__(self):
        super().__init__()
        self.flush_started = threading.Event()
        self.release_flush = threading.Event()
        self.close_finished = threading.Event()

    def write_flush(self):
        self.flush_started.set()
        self.release_flush.wait(timeout=5)
        return super().write_flush()

    def close(self, wait=True):
        super().close(wait=wait)
        self.close_finished.set()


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
        # The created handle carries the created embedding_field_type.
        self._view.embedding_field_type = kwargs.get(
            "embedding_field_type", FEATURE_STORE_EMBEDDING_TYPE_FLOAT
        )
        return self._view

    def get_entity(self, name):
        self.entity_get_calls.append(name)
        return self._entity

    def create_entity(self, name, join_id, parent_feature_entity_name=None):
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


class FeatureStoreDeltaUploaderTest(unittest.TestCase):
    def setUp(self):
        self._cred_patch = mock.patch.object(
            FeatureStoreWriter,
            "_create_credentials_client",
            return_value=_FakeCredentialsClient(),
        )
        self._cred_patch.start()
        self.addCleanup(self._cred_patch.stop)

    def _uploader(self, config=None, **kwargs):
        client_factory = kwargs.pop("client_factory", None)
        kwargs.setdefault(
            "embedding_dimensions", {"model.ebc.embedding_bags.user_emb": 2}
        )
        uploader = FeatureStoreDeltaUploader(
            config or _feature_store_config(), **kwargs
        )
        if client_factory is not None:
            # The production ctor no longer accepts a client factory; install the
            # test's fake on the _create_client instance seam so each uploader
            # keeps its own fake project/view wiring and construction counts.
            uploader._writer._create_client = lambda *a, **k: client_factory()
        return uploader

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
        self.assertEqual(
            [field.number for field in fields],
            [1, 2, 3] + list(range(5, 16)) + [18, 19, 20, 21],
        )
        for field_name in required_fields:
            with self.subTest(field_name=field_name):
                config = _feature_store_config()
                config.ClearField(field_name)
                self.assertFalse(config.IsInitialized())
                self.assertIn(field_name, config.FindInitializationErrors())
                with self.assertRaisesRegex(ValueError, field_name):
                    FeatureStoreUploadSettings.from_proto(config)

    def test_version_is_required_and_must_be_explicit(self):
        config = _feature_store_config()
        config.ClearField("version")

        self.assertFalse(config.IsInitialized())
        self.assertIn("version", config.FindInitializationErrors())
        with self.assertRaisesRegex(ValueError, "required fields.*version"):
            FeatureStoreUploadSettings.from_proto(config)

        with self.assertRaisesRegex(ValueError, "explicit non-default version"):
            FeatureStoreUploadSettings.from_proto(
                _feature_store_config(version="default")
            )

    def test_region_fallback_and_config_validation(self):
        config = _feature_store_config(region="")
        with mock.patch.dict(os.environ, {"ALIBABA_CLOUD_REGION": "cn-env"}):
            settings = FeatureStoreUploadSettings.from_proto(config)
        self.assertEqual(settings.region, "cn-env")
        self.assertEqual(settings.max_workers, 4)
        self.assertEqual(settings.feature_view_shard_hash_mode, "pk_sk")

        with self.assertRaisesRegex(ValueError, "max_workers must be > 0"):
            FeatureStoreUploadSettings.from_proto(_feature_store_config(max_workers=0))
        with self.assertRaisesRegex(ValueError, "must be <= 1000"):
            FeatureStoreUploadSettings.from_proto(
                _feature_store_config(upload_batch_size=1001)
            )
        with self.assertRaisesRegex(ValueError, "shard_count must be in"):
            FeatureStoreUploadSettings.from_proto(
                _feature_store_config(feature_view_shard_count=21)
            )
        with self.assertRaisesRegex(ValueError, "replication_count must be in"):
            FeatureStoreUploadSettings.from_proto(
                _feature_store_config(feature_view_replication_count=4)
            )

    def test_start_reuses_existing_dynamic_embedding_feature_view(self):
        view = _FakeView()
        factory = _FakeClientFactory(view)
        uploader = self._uploader(client_factory=factory)

        uploader.start()
        uploader.close()

        self.assertEqual(factory.project.dynamic_get_calls, [("shared_embeddings", 4)])
        self.assertEqual(factory.project.create_calls, [])
        self.assertEqual(view.closed, [True])

    def test_create_client_forwards_only_credential_kwargs(self):
        """_create_client forwards the fixed credential allowlist, no extras."""
        recorded = {}

        class _RecordingClient:
            def __init__(self, **kwargs):
                recorded.update(kwargs)

        fake_module = types.ModuleType("feature_store_py")
        fake_module.FeatureStoreClient = _RecordingClient
        with mock.patch.dict(sys.modules, {"feature_store_py": fake_module}):
            uploader = self._uploader()
            client = uploader._writer._create_client()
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

    def test_start_creates_missing_dynamic_embedding_feature_view(self):
        created_view = _FakeView()
        factory = _FakeClientFactory(None, created_view=created_view)
        uploader = self._uploader(
            _feature_store_config(max_workers=8), client_factory=factory
        )

        uploader.start()
        uploader.close()

        self.assertEqual(factory.project.dynamic_get_calls, [("shared_embeddings", 8)])
        self.assertEqual(
            factory.project.create_calls,
            [
                {
                    "name": "shared_embeddings",
                    "entity": FEATURE_STORE_DEFAULT_ENTITY_NAME,
                    "pk_field_name": "embedding_name",
                    "sk_field_name": "key_id",
                    "embedding_field_name": "embedding",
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
        self.assertEqual(factory.project.entity_create_calls, [])
        self.assertEqual(created_view.closed, [True])

    @parameterized.expand(
        [
            ("pk", "pk"),
            ("PK", "pk"),
            (" pk_sk ", "pk_sk"),
        ],
        name_func=parameterized_name_func,
    )
    def test_normalizes_feature_view_shard_hash_mode(
        self, configured_mode, expected_mode
    ):
        config = _feature_store_config(feature_view_shard_hash_mode=configured_mode)
        settings = FeatureStoreUploadSettings.from_proto(config)
        self.assertEqual(settings.feature_view_shard_hash_mode, expected_mode)

        created_view = _FakeView()
        factory = _FakeClientFactory(None, created_view=created_view)
        uploader = self._uploader(config, client_factory=factory)
        uploader.start()
        uploader.close()

        self.assertEqual(
            factory.project.create_calls[0]["shard_hash_mode"], expected_mode
        )
        self.assertEqual(created_view.closed, [True])

    @parameterized.expand(
        [("",), ("   ",), ("sk",), ("invalid",)],
        name_func=parameterized_name_func,
    )
    def test_rejects_invalid_feature_view_shard_hash_mode(self, invalid_mode):
        config = _feature_store_config(feature_view_shard_hash_mode=invalid_mode)
        with self.assertRaisesRegex(
            ValueError, "feature_view_shard_hash_mode must be one of"
        ):
            FeatureStoreUploadSettings.from_proto(config)

    def test_start_creates_quantized_view_with_uint8_embedding_type(self):
        created_view = _FakeView()
        factory = _FakeClientFactory(None, created_view=created_view)
        uploader = self._uploader(
            client_factory=factory,
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
        )

        uploader.start()
        uploader.close()

        self.assertEqual(
            factory.project.create_calls[0]["embedding_field_type"],
            FEATURE_STORE_EMBEDDING_TYPE_UINT8,
        )
        self.assertEqual(
            created_view.embedding_field_type, FEATURE_STORE_EMBEDDING_TYPE_UINT8
        )
        self.assertEqual(created_view.closed, [True])

    def test_quantized_uint8_batch_keeps_wire_type_on_arrow_path(self):
        view = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8)
        factory = _FakeClientFactory(view)
        uploader = self._uploader(
            client_factory=factory,
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
            embedding_dimensions={"model.ebc.embedding_bags.user_emb": 6},
        )
        table = pa.Table.from_pylist(
            [_row(10, 0, 7, [1, 2, 3, 250, 251, 252])],
            schema=_DELTA_DUMP_QUANT_SCHEMA,
        )

        uploader.start()
        uploader.submit(10, table)
        uploader.close()

        wire_batch = view.arrow_calls[0]["batch"]
        self.assertEqual(
            wire_batch.schema.field("embedding").type, pa.list_(pa.uint8())
        )
        self.assertEqual(
            view.calls[0]["data"][0]["embedding"].tolist(),
            [1, 2, 3, 250, 251, 252],
        )

    def test_start_fails_when_existing_view_embedding_type_mismatches(self):
        view = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT)
        factory = _FakeClientFactory(view)
        uploader = self._uploader(
            client_factory=factory,
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
        )

        with self.assertRaisesRegex(RuntimeError, "embedding type mismatch"):
            uploader.start()

        self.assertEqual(factory.project.create_calls, [])
        self.assertEqual(view.closed, [True])

    def test_legacy_untyped_view_accepts_float_dump(self):
        # A view handle that reports no embedding_field_type (legacy view or old
        # SDK) is float by definition, so the default FLOAT dump must proceed.
        for untyped in (None, ""):
            with self.subTest(embedding_field_type=untyped):
                view = _FakeView(embedding_field_type=untyped)
                factory = _FakeClientFactory(view)
                uploader = self._uploader(client_factory=factory)

                uploader.start()
                uploader.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0])]))
                uploader.close()

                self.assertEqual(factory.project.create_calls, [])
                self.assertEqual(len(view.calls), 1)
                self.assertEqual(view.closed, [True])

    def test_legacy_untyped_view_rejects_uint8_dump(self):
        # A UINT8 dump must not write into an untyped legacy (float) view.
        for untyped in (None, ""):
            with self.subTest(embedding_field_type=untyped):
                view = _FakeView(embedding_field_type=untyped)
                factory = _FakeClientFactory(view)
                uploader = self._uploader(
                    client_factory=factory,
                    embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
                )

                with self.assertRaisesRegex(
                    RuntimeError,
                    r"embedding type mismatch.*feature_store_py >= 2\.2\.12",
                ):
                    uploader.start()

                self.assertEqual(factory.project.create_calls, [])
                self.assertEqual(view.closed, [True])

    def test_non_primary_start_fails_on_existing_view_embedding_type_mismatch(self):
        view = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8)
        factory = _FakeClientFactory(view)
        uploader = self._uploader(
            rank=1,
            manage_remote_view=False,
            client_factory=factory,
        )

        with self.assertRaisesRegex(RuntimeError, "embedding type mismatch"):
            uploader.start()

        self.assertEqual(view.closed, [True])

    def test_rejects_unknown_embedding_field_type(self):
        with self.assertRaisesRegex(ValueError, "embedding_field_type"):
            self._uploader(embedding_field_type="ARRAY<FP16>")

    def test_start_recovers_from_concurrent_feature_view_creation(self):
        concurrent_view = _FakeView()
        factory = _FakeClientFactory(
            None,
            create_error=RuntimeError("already exists"),
            view_after_create_error=concurrent_view,
        )
        uploader = self._uploader(
            _feature_store_config(max_workers=8), client_factory=factory
        )

        uploader.start()
        uploader.close()

        self.assertEqual(len(factory.project.create_calls), 1)
        self.assertEqual(
            factory.project.dynamic_get_calls,
            [("shared_embeddings", 8), ("shared_embeddings", 8)],
        )
        self.assertEqual(concurrent_view.closed, [True])
        self.assertEqual(uploader._writer.max_workers, 8)

    def test_start_closes_new_feature_view_with_incompatible_schema(self):
        created_view = _FakeView()
        created_view.pk_field = "wrong_pk"
        factory = _FakeClientFactory(None, created_view=created_view)
        uploader = self._uploader(client_factory=factory)

        with self.assertRaisesRegex(RuntimeError, "schema mismatch"):
            uploader.start()

        self.assertEqual(len(factory.project.create_calls), 1)
        self.assertEqual(created_view.closed, [True])

    def test_start_creates_missing_view_without_version_precheck(self):
        created_view = _FakeView()
        factory = _FakeClientFactory(None, created_view=created_view)
        uploader = self._uploader(client_factory=factory)

        uploader.start()
        uploader.close()

        self.assertEqual(len(factory.project.create_calls), 1)
        self.assertEqual(created_view.closed, [True])

    def test_start_raises_when_view_creation_fails_and_view_never_appears(self):
        factory = _FakeClientFactory(None, create_error=ValueError("boom"))
        uploader = self._uploader(client_factory=factory)

        with self.assertRaisesRegex(
            RuntimeError, "failed to create configured DynamicEmbedding FeatureView"
        ):
            uploader.start()

        self.assertEqual(len(factory.project.create_calls), 1)
        self.assertEqual(factory.project.entity_create_calls, [])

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
        uploader = self._uploader(client_factory=factory)

        with self.assertRaisesRegex(RuntimeError, r"feature_store_py.*2\.2\.12") as ctx:
            uploader.start()

        self.assertIn(keyword, str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, TypeError)
        self.assertEqual(factory.project.dynamic_get_calls, [("shared_embeddings", 4)])
        self.assertEqual(len(factory.project.create_calls), 1)

    @parameterized.expand(
        [(True, False), (False, False), (True, True), (False, True)],
        name_func=parameterized_name_func,
    )
    def test_get_type_error_reports_feature_store_py_version(
        self, manage_remote_view, during_wait
    ):
        factory = _FakeClientFactory(None, create_error=RuntimeError("already exists"))
        uploader = self._uploader(
            _feature_store_config(max_retries=3, retry_backoff_secs=1),
            manage_remote_view=manage_remote_view,
            client_factory=factory,
        )
        error = TypeError(
            "get_dynamic_embedding_feature_view() got an unexpected "
            "keyword argument 'max_workers'"
        )
        with (
            mock.patch.object(
                factory.project,
                "get_dynamic_embedding_feature_view",
                side_effect=[None] + [error] * 3 if during_wait else error,
            ) as get_view,
            mock.patch("tzrec.utils.feature_store_uploader.time.sleep") as sleep,
        ):
            with self.assertRaisesRegex(
                RuntimeError, r"feature_store_py.*2\.2\.12"
            ) as ctx:
                uploader.start()

        self.assertIn("max_workers", str(ctx.exception))
        self.assertIs(ctx.exception.__cause__, error)
        self.assertEqual(get_view.call_count, 2 if during_wait else 1)
        sleep.assert_not_called()

    def test_start_creates_default_entity_when_it_does_not_exist(self):
        created_view = _FakeView()
        factory = _FakeClientFactory(None, created_view=created_view, entity=None)
        uploader = self._uploader(client_factory=factory)

        uploader.start()
        uploader.close()

        self.assertEqual(
            factory.project.entity_get_calls, [FEATURE_STORE_DEFAULT_ENTITY_NAME]
        )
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
            factory.project.create_calls[0]["entity"],
            FEATURE_STORE_DEFAULT_ENTITY_NAME,
        )
        self.assertEqual(created_view.closed, [True])

    def test_start_recovers_from_concurrent_default_entity_creation(self):
        created_view = _FakeView()
        factory = _FakeClientFactory(
            None,
            created_view=created_view,
            entity=None,
            entity_create_error=RuntimeError("entity already exists"),
        )
        # A concurrent creator wins the race: the first get_entity sees no entity,
        # create_entity then fails, and the entity is visible on the retry.
        entity_results = [None, _FakeEntity(FEATURE_STORE_DEFAULT_ENTITY_NAME)]

        def get_entity(name):
            factory.project.entity_get_calls.append(name)
            return entity_results.pop(0)

        factory.project.get_entity = get_entity
        uploader = self._uploader(client_factory=factory)

        uploader.start()
        uploader.close()

        self.assertEqual(
            factory.project.entity_create_calls,
            [
                (
                    FEATURE_STORE_DEFAULT_ENTITY_NAME,
                    FEATURE_STORE_DEFAULT_ENTITY_JOIN_ID,
                )
            ],
        )
        self.assertEqual(len(factory.project.create_calls), 1)
        self.assertEqual(created_view.closed, [True])

    def test_non_primary_uploader_opens_view_without_create_or_metadata_checks(self):
        view = _FakeView()
        factory = _FakeClientFactory(view)
        uploader = self._uploader(
            _feature_store_config(max_workers=8),
            rank=1,
            manage_remote_view=False,
            client_factory=factory,
            clock_ms=lambda: 100,
        )

        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 1, 7, [1.0, 2.0])]))
        uploader.close()

        self.assertEqual(factory.project.dynamic_get_calls, [("shared_embeddings", 8)])
        self.assertEqual(factory.project.create_calls, [])
        self.assertEqual(uploader._writer.max_workers, 8)
        self.assertEqual(len(view.calls), 1)
        self.assertEqual(view.calls[0]["data"][0]["key_id"], 7)

    def test_non_primary_uploader_fails_when_view_is_missing(self):
        factory = _FakeClientFactory(None)
        uploader = self._uploader(
            rank=1,
            manage_remote_view=False,
            client_factory=factory,
        )

        with self.assertRaisesRegex(RuntimeError, "rank-zero uploader must create"):
            uploader.start()

        self.assertEqual(factory.project.create_calls, [])

    def test_submit_requires_started_uploader(self):
        uploader = self._uploader(client_factory=_FakeClientFactory(_FakeView()))
        with self.assertRaisesRegex(RuntimeError, "start.*before submit"):
            uploader.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0])]))
        uploader.close()

    def test_complete_step_uploads_merge_with_stable_version_and_ts(self):
        view = _FakeView()
        factory = _FakeClientFactory(view)
        uploader = self._uploader(
            client_factory=factory,
            clock_ms=lambda: 123456,
        )
        uploader.start()
        uploader.submit(
            10,
            _delta_table(
                [
                    _row(10, 0, 1, [1.0, 2.0]),
                    _row(10, 0, 2, [3.0, 4.0]),
                    _row(10, 0, 3, [0.0, 0.0]),
                ]
            ),
        )
        uploader.close()

        self.assertEqual(len(view.calls), 2)
        self.assertEqual([len(call["data"]) for call in view.calls], [2, 1])
        self.assertEqual(view.flush_calls, [[2, 1]])
        self.assertEqual({call["version"] for call in view.calls}, {"model_a@export_1"})
        self.assertEqual({call["write_mode"] for call in view.calls}, {"MERGE"})
        self.assertEqual([call["ts"] for call in view.calls], [123456, 123457])
        self.assertEqual(view.calls[1]["data"][0]["embedding"].tolist(), [0.0, 0.0])
        self.assertEqual(view.closed, [True])

    @parameterized.expand(
        [
            (None, [[1, 1, 1, 1], [1]]),
            (1, [[1], [1], [1], [1], [1]]),
            (2, [[1, 1], [1, 1], [1]]),
            (8, [[1, 1, 1, 1, 1]]),
        ],
        name_func=parameterized_name_func,
    )
    def test_upload_uses_bounded_sdk_worker_windows(
        self, max_workers, expected_windows
    ):
        view = _FakeView()
        factory = _FakeClientFactory(view)
        config = _feature_store_config(upload_batch_size=1)
        if max_workers is not None:
            config.max_workers = max_workers
        uploader = self._uploader(
            config,
            client_factory=factory,
            clock_ms=lambda: 100,
        )

        uploader.start()
        uploader.submit(
            10, _delta_table([_row(10, 0, key, [1.0, 2.0]) for key in range(1, 6)])
        )
        uploader.close()

        self.assertEqual(
            factory.project.dynamic_get_calls,
            [("shared_embeddings", config.max_workers)],
        )
        self.assertEqual([call["ts"] for call in view.calls], [100, 101, 102, 103, 104])
        self.assertEqual(view.flush_calls, expected_windows)

    def test_first_positive_dump_step_is_not_filtered(self):
        view = _FakeView()
        uploader = self._uploader(
            client_factory=_FakeClientFactory(view),
            clock_ms=lambda: 100,
        )

        uploader.start()
        uploader.submit(1, _delta_table([_row(1, 0, 1, [1.0, 2.0])]))
        uploader.close()

        self.assertEqual(len(view.calls), 1)
        self.assertEqual(view.calls[0]["ts"], 100)
        self.assertEqual(view.calls[0]["version"], "model_a@export_1")

    def test_submit_rejects_step_zero(self):
        uploader = self._uploader(client_factory=_FakeClientFactory(_FakeView()))

        uploader.start()
        try:
            with self.assertRaisesRegex(ValueError, "global_step must be > 0"):
                uploader.submit(0, _delta_table([]))
        finally:
            uploader.close()

    def test_flush_failure_raises_error(self):
        failed_summary = {
            "total_batches": 2,
            "failed_batches": 1,
            "total_records": 3,
            "success_records": 2,
            "failed_records": 1,
            "errors": ["failed future"],
        }
        view = _FakeView([failed_summary])
        uploader = self._uploader(
            _feature_store_config(max_retries=1),
            client_factory=_FakeClientFactory(view),
        )
        uploader.start()
        uploader.submit(
            10,
            _delta_table(
                [
                    _row(10, 0, 1, [1.0, 2.0]),
                    _row(10, 0, 2, [3.0, 4.0]),
                    _row(10, 0, 3, [5.0, 6.0]),
                ]
            ),
        )
        with self.assertRaises(FeatureStoreUploadError):
            uploader.close()
        self.assertEqual(view.flush_calls, [[2, 1], []])

    def test_retry_uses_fresh_view_and_newer_timestamp_range(self):
        failed_summary = {
            "total_batches": 1,
            "failed_batches": 1,
            "total_records": 1,
            "success_records": 0,
            "failed_records": 1,
            "errors": ["failed future"],
        }
        first_view = _FakeView([failed_summary])
        second_view = _FakeView()
        factory = _SequencedClientFactory([first_view, second_view])
        uploader = self._uploader(
            _feature_store_config(max_retries=2),
            client_factory=factory,
            clock_ms=lambda: 777,
        )
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0])]))
        uploader.close()

        self.assertEqual(len(factory.calls), 2)
        self.assertEqual(first_view.closed, [True])
        self.assertEqual(second_view.closed, [True])
        all_calls = first_view.calls + second_view.calls
        self.assertEqual({call["version"] for call in all_calls}, {"model_a@export_1"})
        self.assertEqual([call["ts"] for call in all_calls], [777, 778])

    def test_merge_does_not_require_preprovisioned_version(self):
        view = _FakeView()
        uploader = self._uploader(client_factory=_FakeClientFactory(view))
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0])]))
        uploader.close()

        self.assertEqual(len(view.calls), 1)
        self.assertEqual(view.calls[0]["write_mode"], "MERGE")

    def test_non_draining_close_stops_without_commit(self):
        view = _BlockingView()
        uploader = self._uploader(
            _feature_store_config(upload_batch_size=1),
            client_factory=_FakeClientFactory(view),
        )
        uploader.start()
        uploader.submit(
            10, _delta_table([_row(10, 0, key, [1.0, 2.0]) for key in range(1, 10)])
        )
        self.assertTrue(view.flush_started.wait(timeout=5))
        uploader.close(raise_on_error=False, drain=False)
        view.release_flush.set()
        self.assertTrue(view.close_finished.wait(timeout=5))
        self.assertTrue(len(view.calls) < 9)

    def test_thread_start_failure_releases_sdk_writer(self):
        """A failed worker thread start must not leak the opened SDK handle.

        The uploader stays unstarted (no advertised worker) so a later close()
        cannot join an unstarted thread, and the just-opened view handle is
        released locally.
        """
        view = _FakeView()
        uploader = self._uploader(client_factory=_FakeClientFactory(view))

        with mock.patch.object(
            threading.Thread,
            "start",
            side_effect=RuntimeError("cannot start worker"),
        ):
            with self.assertRaisesRegex(RuntimeError, "cannot start worker"):
                uploader.start()

        self.assertIsNone(uploader._worker)
        self.assertFalse(uploader._started)
        self.assertEqual(view.closed, [True])
        # a never-started uploader closes without joining anything
        uploader.close(raise_on_error=False)
        self.assertTrue(uploader._closed)

    def test_signed_int64_key_is_preserved(self):
        large_key = (1 << 63) - 1
        view = _FakeView()
        uploader = self._uploader(client_factory=_FakeClientFactory(view))
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, large_key, [1.0, 2.0])]))
        uploader.close()

        self.assertEqual(view.calls[0]["data"][0]["key_id"], large_key)

    def test_reserved_invalid_key_is_rejected(self):
        view = _FakeView()
        uploader = self._uploader(
            _feature_store_config(max_retries=1),
            client_factory=_FakeClientFactory(view),
        )
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, -1, [1.0, 2.0])]))
        with self.assertRaises(FeatureStoreUploadError):
            uploader.close()
        self.assertEqual(view.calls, [])

    def test_empty_table_upload_writes_nothing(self):
        view = _FakeView()
        uploader = self._uploader(client_factory=_FakeClientFactory(view))
        uploader.start()
        uploader.submit(10, _delta_table([]))
        uploader.close()

        self.assertEqual(view.calls, [])

    def test_dimension_and_finite_value_validation(self):
        view = _FakeView()
        uploader = self._uploader(
            _feature_store_config(max_retries=1),
            client_factory=_FakeClientFactory(view),
        )
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0, 3.0])]))
        with self.assertRaises(FeatureStoreUploadError):
            uploader.close()
        self.assertEqual(view.calls, [])

        view = _FakeView()
        uploader = self._uploader(
            _feature_store_config(max_retries=1),
            client_factory=_FakeClientFactory(view),
        )
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, 1, [float("nan"), 2.0])]))
        with self.assertRaises(FeatureStoreUploadError):
            uploader.close()
        self.assertEqual(view.calls, [])

        # Inf is also rejected (np.isfinite covers both; a regression to
        # np.isnan would let Inf embeddings through undetected).
        view = _FakeView()
        uploader = self._uploader(
            _feature_store_config(max_retries=1),
            client_factory=_FakeClientFactory(view),
        )
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, 1, [float("inf"), 2.0])]))
        with self.assertRaises(FeatureStoreUploadError):
            uploader.close()
        self.assertEqual(view.calls, [])

    def test_in_memory_timestamp_monotonicity_across_steps(self):
        view = _FakeView()
        uploader = self._uploader(
            client_factory=_FakeClientFactory(view),
            clock_ms=lambda: 100,
        )
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0])]))
        uploader.submit(20, _delta_table([_row(20, 0, 2, [3.0, 4.0])]))
        uploader.close()

        ts_values = [call["ts"] for call in view.calls]
        self.assertEqual(ts_values, [100, 101])

    def test_in_memory_timestamp_monotonicity_across_retries(self):
        failed_summary = {
            "total_batches": 1,
            "failed_batches": 1,
            "total_records": 1,
            "success_records": 0,
            "failed_records": 1,
        }
        first_view = _FakeView([failed_summary])
        second_view = _FakeView()
        factory = _SequencedClientFactory([first_view, second_view])
        uploader = self._uploader(
            _feature_store_config(max_retries=2),
            client_factory=factory,
            clock_ms=lambda: 500,
        )
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0])]))
        uploader.close()

        self.assertEqual([call["ts"] for call in first_view.calls], [500])
        self.assertEqual([call["ts"] for call in second_view.calls], [501])

    def test_data_parallel_ranks_upload_duplicate_keys_independently(self):
        rank0_view = _FakeView()
        rank1_view = _FakeView()
        rank0 = self._uploader(
            client_factory=_FakeClientFactory(rank0_view),
            clock_ms=lambda: 100,
        )
        rank1 = self._uploader(
            rank=1,
            manage_remote_view=False,
            client_factory=_FakeClientFactory(rank1_view),
            clock_ms=lambda: 100,
        )
        rank0.start()
        rank1.start()
        rank0.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0], world_size=2)]))
        rank1.submit(10, _delta_table([_row(10, 1, 1, [1.0, 2.0], world_size=2)]))
        rank0.close()
        rank1.close()

        rank0_keys = [
            item["key_id"] for call in rank0_view.calls for item in call["data"]
        ]
        rank1_keys = [
            item["key_id"] for call in rank1_view.calls for item in call["data"]
        ]
        self.assertEqual(rank0_keys, [1])
        self.assertEqual(rank1_keys, [1])
        self.assertEqual({call["write_mode"] for call in rank0_view.calls}, {"MERGE"})
        self.assertEqual({call["write_mode"] for call in rank1_view.calls}, {"MERGE"})

    def test_close_error_surfaces_via_check_error(self):
        view = _FakeView()
        uploader = self._uploader(
            _feature_store_config(max_retries=1),
            client_factory=_FakeClientFactory(view),
        )
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, -1, [1.0, 2.0])]))
        with self.assertRaises(FeatureStoreUploadError):
            uploader.close()
        with self.assertRaises(FeatureStoreUploadError):
            uploader.check_error()

    def test_default_upload_format_is_arrow(self):
        # An unset upload_format inherits the proto default ARROW.
        settings = FeatureStoreUploadSettings.from_proto(_feature_store_config())
        self.assertEqual(settings.upload_format, "ARROW")

    def test_rejects_unknown_upload_format(self):
        config = _feature_store_config()
        config.upload_format = "protobuf"
        with self.assertRaisesRegex(ValueError, "upload_format must be one of"):
            FeatureStoreUploadSettings.from_proto(config)

    def test_json_path_routes_through_write_features(self):
        # Explicit JSON keeps the legacy per-row write_features payload path.
        view = _FakeView()
        factory = _FakeClientFactory(view)
        uploader = self._uploader(
            _feature_store_config(upload_format="JSON"),
            client_factory=factory,
            clock_ms=lambda: 123456,
        )
        uploader.start()
        uploader.submit(
            10,
            _delta_table(
                [
                    _row(10, 0, 1, [1.0, 2.0]),
                    _row(10, 0, 2, [3.0, 4.0]),
                    _row(10, 0, 3, [0.0, 0.0]),
                ]
            ),
        )
        uploader.close()

        self.assertEqual(view.arrow_calls, [])
        self.assertEqual(len(view.calls), 2)
        self.assertEqual([len(call["data"]) for call in view.calls], [2, 1])
        self.assertEqual(view.flush_calls, [[2, 1]])
        self.assertEqual({call["version"] for call in view.calls}, {"model_a@export_1"})
        self.assertEqual({call["write_mode"] for call in view.calls}, {"MERGE"})
        self.assertEqual([call["ts"] for call in view.calls], [123456, 123457])
        self.assertEqual(view.calls[0]["data"][0]["key_id"], 1)
        self.assertEqual(
            view.calls[0]["data"][0]["embedding_name"],
            "model.ebc.embedding_bags.user_emb",
        )
        self.assertTrue(
            np.array_equal(
                view.calls[0]["data"][0]["embedding"],
                np.array([1.0, 2.0], dtype=np.float32),
            )
        )
        # The sliced second batch exercises the offset-indexed embedding slice.
        self.assertTrue(
            np.array_equal(
                view.calls[1]["data"][0]["embedding"],
                np.array([0.0, 0.0], dtype=np.float32),
            )
        )
        self.assertEqual(view.closed, [True])

    def test_arrow_path_builds_wire_batch_columns(self):
        # Default ARROW path builds a wire RecordBatch whose configured field
        # names the SDK remaps to its pk/sk/embedding wire columns.
        view = _FakeView()
        factory = _FakeClientFactory(view)
        uploader = self._uploader(
            _feature_store_config(upload_batch_size=2),
            client_factory=factory,
            clock_ms=lambda: 100,
        )
        uploader.start()
        uploader.submit(
            10,
            _delta_table(
                [
                    _row(10, 0, 1, [1.0, 2.0]),
                    _row(10, 0, 2, [3.0, 4.0]),
                    _row(10, 0, 3, [5.0, 6.0]),
                ]
            ),
        )
        uploader.close()

        self.assertEqual(len(view.arrow_calls), 2)
        self.assertEqual([c["ts"] for c in view.arrow_calls], [100, 101])
        self.assertEqual({c["version"] for c in view.arrow_calls}, {"model_a@export_1"})
        self.assertEqual({c["write_mode"] for c in view.arrow_calls}, {"MERGE"})

        batch0 = view.arrow_calls[0]["batch"]
        self.assertEqual(batch0.schema.names, ["embedding_name", "key_id", "embedding"])
        self.assertEqual(batch0.num_rows, 2)
        # PK is the remapped table_fqn (string); SK stays int64 (the SDK casts to
        # the string wire type); embedding is list<float32> reused zero-copy.
        self.assertEqual(batch0.column("embedding_name").type, pa.string())
        self.assertEqual(batch0.column("key_id").type, pa.int64())
        self.assertEqual(batch0.column("embedding").type, pa.list_(pa.float32()))
        self.assertEqual(
            batch0.column("embedding_name").to_pylist(),
            ["model.ebc.embedding_bags.user_emb"] * 2,
        )
        self.assertEqual(batch0.column("key_id").to_pylist(), [1, 2])
        self.assertEqual(
            batch0.column("embedding").to_pylist(),
            [[1.0, 2.0], [3.0, 4.0]],
        )
        self.assertEqual(view.closed, [True])

    def test_multi_chunk_table_keeps_timestamps_monotonic_across_steps(self):
        # A multi-FQN delta table concatenates one chunk per FQN; to_batches()
        # splits each chunk independently, so the ts range must cover every
        # actual batch or a stuck clock reuses a prior step's timestamps and
        # Next-Ts incremental readers miss updates.
        view = _FakeView()
        factory = _FakeClientFactory(view)
        uploader = self._uploader(
            _feature_store_config(upload_batch_size=1000),
            client_factory=factory,
            clock_ms=lambda: 100,
            embedding_dimensions={
                "model.ebc.embedding_bags.user_emb": 2,
                "model.ebc.embedding_bags.item_emb": 2,
            },
        )
        uploader.start()
        rows_a = [_row(10, 0, k, [1.0, 2.0]) for k in range(5)]
        rows_b = [_row(10, 0, k, [3.0, 4.0], name="item_emb") for k in range(5)]
        table = pa.concat_tables([_delta_table(rows_a), _delta_table(rows_b)])
        uploader.submit(10, table)
        uploader.submit(20, table)
        uploader.close()

        ts_values = [call["ts"] for call in view.calls]
        # Two chunks -> two batches per step; the stuck clock forces step 2 to
        # start strictly after step 1's last ts (101), i.e. 102.
        self.assertEqual(ts_values, [100, 101, 102, 103])
        self.assertEqual([len(call["data"]) for call in view.calls], [5, 5, 5, 5])
        self.assertEqual(view.closed, [True])

    def test_mixed_fqn_dimensions_validated_per_row(self):
        # _validate_delta_batch keys the expected dimension per row, so a batch
        # carrying multiple FQNs with different dimensions must not be
        # mis-flagged as a dimension mismatch.
        view = _FakeView()
        factory = _FakeClientFactory(view)
        uploader = self._uploader(
            _feature_store_config(upload_batch_size=1000),
            client_factory=factory,
            clock_ms=lambda: 100,
            embedding_dimensions={
                "model.ebc.embedding_bags.user_emb": 2,
                "model.ebc.embedding_bags.item_emb": 3,
            },
        )
        uploader.start()
        uploader.submit(
            10,
            _delta_table(
                [
                    _row(10, 0, 1, [1.0, 2.0]),
                    _row(10, 0, 2, [3.0, 4.0, 5.0], name="item_emb"),
                ]
            ),
        )
        uploader.close()

        self.assertEqual(len(view.calls), 1)
        self.assertEqual(len(view.calls[0]["data"]), 2)
        self.assertEqual(
            view.calls[0]["data"][0]["embedding_name"],
            "model.ebc.embedding_bags.user_emb",
        )
        self.assertEqual(
            view.calls[0]["data"][1]["embedding_name"],
            "model.ebc.embedding_bags.item_emb",
        )
        self.assertTrue(
            np.array_equal(
                view.calls[0]["data"][0]["embedding"],
                np.array([1.0, 2.0], dtype=np.float32),
            )
        )
        self.assertTrue(
            np.array_equal(
                view.calls[0]["data"][1]["embedding"],
                np.array([3.0, 4.0, 5.0], dtype=np.float32),
            )
        )
        self.assertEqual(view.closed, [True])

    def test_completed_upload_advances_only_after_successful_upload(self):
        view = _BlockingView()
        uploader = self._uploader(
            client_factory=_FakeClientFactory(view),
            clock_ms=lambda: 100,
        )
        uploader.start()
        self.assertEqual(uploader.completed_upload(), (0, []))
        uploader.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0])]))
        uploader.submit(20, _delta_table([_row(20, 0, 2, [3.0, 4.0])]))
        self.assertTrue(view.flush_started.wait(timeout=5))
        # Step 10 is mid-flight (writes issued, flush blocked): no completion.
        self.assertEqual(uploader.completed_upload(), (0, []))
        view.release_flush.set()
        uploader.close()

        step, probes = uploader.completed_upload()
        self.assertEqual(step, 20)
        self.assertEqual([probe["sk"] for probe in probes], [2])

    def test_completed_upload_watermark_and_probes_follow_fifo_steps(self):
        view = _FakeView()
        uploader = self._uploader(client_factory=_FakeClientFactory(view))
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0])]))
        _wait_for_completed_step(uploader, 10)
        step, probes = uploader.completed_upload()
        self.assertEqual(step, 10)
        self.assertEqual([probe["sk"] for probe in probes], [1])

        uploader.submit(20, _delta_table([_row(20, 0, 2, [3.0, 4.0])]))
        uploader.close()
        step, probes = uploader.completed_upload()
        self.assertEqual(step, 20)
        self.assertEqual([probe["sk"] for probe in probes], [2])

    def test_watermark_advances_after_retry_succeeds(self):
        failed_summary = {
            "total_batches": 1,
            "failed_batches": 1,
            "total_records": 1,
            "success_records": 0,
            "failed_records": 1,
        }
        first_view = _FakeView([failed_summary])
        second_view = _FakeView()
        factory = _SequencedClientFactory([first_view, second_view])
        uploader = self._uploader(
            _feature_store_config(max_retries=2),
            client_factory=factory,
        )
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0])]))
        uploader.close()

        step, probes = uploader.completed_upload()
        self.assertEqual(step, 10)
        self.assertEqual([probe["sk"] for probe in probes], [1])

    def test_failed_upload_does_not_advance_watermark(self):
        failed_summary = {
            "total_batches": 1,
            "failed_batches": 1,
            "total_records": 1,
            "success_records": 0,
            "failed_records": 1,
        }
        view = _FakeView([failed_summary])
        uploader = self._uploader(
            _feature_store_config(max_retries=1),
            client_factory=_FakeClientFactory(view),
        )
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0])]))
        with self.assertRaises(FeatureStoreUploadError):
            uploader.close()

        self.assertEqual(uploader.completed_upload(), (0, []))

    def test_empty_table_advances_watermark_without_view_writes(self):
        view = _FakeView()
        uploader = self._uploader(client_factory=_FakeClientFactory(view))
        uploader.start()
        uploader.submit(10, _delta_table([]))
        uploader.close()

        self.assertEqual(uploader.completed_upload(), (10, []))
        self.assertEqual(view.calls, [])
        self.assertEqual(view.flush_calls, [])

    def test_empty_table_keeps_prior_probes(self):
        view = _FakeView()
        uploader = self._uploader(client_factory=_FakeClientFactory(view))
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, 7, [1.0, 2.0])]))
        uploader.submit(20, _delta_table([]))
        uploader.close()

        step, probes = uploader.completed_upload()
        self.assertEqual(step, 20)
        self.assertEqual([probe["sk"] for probe in probes], [7])
        self.assertEqual(len(view.calls), 1)

    def test_probes_match_wire_keys_and_crc32_fp32(self):
        view = _FakeView()
        uploader = self._uploader(client_factory=_FakeClientFactory(view))
        uploader.start()
        uploader.submit(
            10,
            _delta_table([_row(10, 0, 1, [1.0, 2.0]), _row(10, 0, 2, [3.0, 4.0])]),
        )
        uploader.close()

        _, probes = uploader.completed_upload()
        self.assertEqual(len(probes), 2)
        uploaded = {
            (item["embedding_name"], item["key_id"]): item["embedding"]
            for call in view.calls
            for item in call["data"]
        }
        for probe in probes:
            self.assertEqual(probe["encoding"], "fp32")
            wire_bytes = uploaded[(probe["pk"], probe["sk"])].tobytes()
            self.assertEqual(probe["crc32"], "%08x" % zlib.crc32(wire_bytes))

    def test_probes_uint8_encoding_and_crc32(self):
        view = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8)
        uploader = self._uploader(
            client_factory=_FakeClientFactory(view),
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
            embedding_dimensions={"model.ebc.embedding_bags.user_emb": 6},
        )
        table = pa.Table.from_pylist(
            [_row(10, 0, 7, [1, 2, 3, 250, 251, 252])],
            schema=_DELTA_DUMP_QUANT_SCHEMA,
        )
        uploader.start()
        uploader.submit(10, table)
        uploader.close()

        _, probes = uploader.completed_upload()
        self.assertEqual(len(probes), 1)
        self.assertEqual(probes[0]["pk"], "model.ebc.embedding_bags.user_emb")
        self.assertEqual(probes[0]["sk"], 7)
        self.assertEqual(probes[0]["encoding"], "int8")
        expected_bytes = np.array([1, 2, 3, 250, 251, 252], dtype=np.uint8).tobytes()
        self.assertEqual(probes[0]["crc32"], "%08x" % zlib.crc32(expected_bytes))

    def test_probes_capped_at_four_first_qualifying_rows(self):
        view = _FakeView()
        uploader = self._uploader(client_factory=_FakeClientFactory(view))
        uploader.start()
        uploader.submit(
            10,
            _delta_table([_row(10, 0, key, [1.0, 2.0]) for key in range(1, 7)]),
        )
        uploader.close()

        _, probes = uploader.completed_upload()
        self.assertEqual([probe["sk"] for probe in probes], [1, 2, 3, 4])

    def test_probes_skip_tombstone_rows_but_still_upload_them(self):
        view = _FakeView()
        uploader = self._uploader(client_factory=_FakeClientFactory(view))
        tombstone = _row(10, 0, 1, [0.0, 0.0])
        tombstone["source"] = "dynamicemb_evicted"
        uploader.start()
        uploader.submit(10, _delta_table([tombstone, _row(10, 0, 2, [1.0, 2.0])]))
        uploader.close()

        _, probes = uploader.completed_upload()
        self.assertEqual([probe["sk"] for probe in probes], [2])
        uploaded_keys = [item["key_id"] for call in view.calls for item in call["data"]]
        self.assertEqual(uploaded_keys, [1, 2])

    def test_probes_prefer_distinct_pks(self):
        view = _FakeView()
        uploader = self._uploader(
            _feature_store_config(upload_batch_size=1000),
            client_factory=_FakeClientFactory(view),
            embedding_dimensions={
                "model.ebc.embedding_bags.user_emb": 2,
                "model.ebc.embedding_bags.item_emb": 2,
            },
        )
        rows = [_row(10, 0, key, [1.0, 2.0]) for key in range(1, 6)]
        rows.append(_row(10, 0, 6, [3.0, 4.0], name="item_emb"))
        uploader.start()
        uploader.submit(10, _delta_table(rows))
        uploader.close()

        _, probes = uploader.completed_upload()
        self.assertEqual([probe["sk"] for probe in probes], [1, 2, 3, 6])
        self.assertEqual(
            [probe["pk"] for probe in probes],
            ["model.ebc.embedding_bags.user_emb"] * 3
            + ["model.ebc.embedding_bags.item_emb"],
        )

    def test_probes_tolerate_wire_only_batches_without_source_column(self):
        view = _FakeView()
        uploader = self._uploader(client_factory=_FakeClientFactory(view))
        table = pa.table(
            {
                "table_fqn": pa.array(
                    ["model.ebc.embedding_bags.user_emb"], type=pa.string()
                ),
                "key_id": pa.array([5], type=pa.int64()),
                "embedding": pa.array([[1.0, 2.0]], type=pa.list_(pa.float32())),
            }
        )
        uploader.start()
        uploader.submit(10, table)
        uploader.close()

        step, probes = uploader.completed_upload()
        self.assertEqual(step, 10)
        self.assertEqual([probe["sk"] for probe in probes], [5])

    def test_completed_upload_returns_copied_probe_list(self):
        view = _FakeView()
        uploader = self._uploader(client_factory=_FakeClientFactory(view))
        uploader.start()
        uploader.submit(10, _delta_table([_row(10, 0, 1, [1.0, 2.0])]))
        uploader.close()

        _, probes = uploader.completed_upload()
        probes.clear()
        _, fresh = uploader.completed_upload()
        self.assertEqual([probe["sk"] for probe in fresh], [1])

    @parameterized.expand(
        [("arrow", "ARROW"), ("json", "JSON")],
        name_func=parameterized_name_func,
    )
    def test_stream_chunks_uploads_with_remap_and_probes(self, _, upload_format):
        user_fqn = "model.ebc_user.embedding_bags.u_emb"
        item_fqn = "model.ebc.embedding_bags.item_emb"
        view = _FakeView(max_workers=4)
        uploader = self._uploader(
            _feature_store_config(upload_format=upload_format, upload_batch_size=2),
            client_factory=_FakeClientFactory(view),
            embedding_dimensions={user_fqn: 2, item_fqn: 2},
            clock_ms=lambda: 1000,
        )
        uploader.start()
        uploader.begin_step(10)
        # Tombstone chunk is uploaded but skipped for probe sampling.
        uploader.emit_chunk(
            10,
            RawDeltaChunk(
                feature_name="item_id",
                table_fqn=item_fqn,
                source="dynamicemb_evicted",
                key_ids=np.array([99], dtype=np.int64),
                embeddings=np.array([[0.0, 0.0]], dtype=np.float32),
            ),
        )
        uploader.emit_chunk(
            10,
            RawDeltaChunk(
                feature_name="user_id",
                table_fqn=user_fqn,
                source="model_delta_tracker",
                key_ids=np.array([1, 2, 3], dtype=np.int64),
                embeddings=np.array(
                    [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32
                ),
            ),
        )
        uploader.emit_chunk(
            10,
            RawDeltaChunk(
                feature_name="item_id",
                table_fqn=item_fqn,
                source="model_delta_tracker",
                key_ids=np.array([10, 11], dtype=np.int64),
                embeddings=np.array([[7.0, 8.0], [9.0, 10.0]], dtype=np.float32),
            ),
        )
        uploader.end_step(10, 6)
        # Subsequent 0-row step advances watermark while keeping prior probes.
        uploader.begin_step(20)
        uploader.end_step(20, 0)
        uploader.close()

        step, probes = uploader.completed_upload()
        self.assertEqual(step, 20)
        self.assertEqual(len(probes), 4)
        remapped_user_fqn = "model.ebc.embedding_bags.u_emb"
        self.assertEqual(probes[0]["pk"], remapped_user_fqn)
        self.assertEqual(probes[0]["sk"], 1)
        self.assertEqual(probes[1]["pk"], item_fqn)
        self.assertEqual(probes[1]["sk"], 10)
        self.assertTrue(all(p["sk"] != 99 for p in probes))
        uploaded_keys = [item["key_id"] for call in view.calls for item in call["data"]]
        self.assertEqual(uploaded_keys, [99, 1, 2, 3, 10, 11])
        self.assertEqual([call["ts"] for call in view.calls], [1000, 1001, 1002, 1003])

    def test_stream_chunks_background_int8_quantization_and_prequantized(self):
        view = _FakeView(
            max_workers=2,
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
        )
        uploader = self._uploader(
            _feature_store_config(upload_format="ARROW", upload_batch_size=2),
            client_factory=_FakeClientFactory(view),
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
            embedding_dimensions={"model.ebc.embedding_bags.user_emb": 6},
        )
        fp32_rows = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        expected_uint8 = quant_util.distributed_quantize_embeddings(
            fp32_rows,
            2,
            "user_id",
            quant_util.DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS[0],
        )
        tombstone_uint8 = np.array([[0, 0, 0, 60, 0, 0]], dtype=np.uint8)
        uploader.start()
        uploader.begin_step(10)
        uploader.emit_chunk(
            10,
            RawDeltaChunk(
                feature_name="user_id",
                table_fqn="model.ebc.embedding_bags.user_emb",
                source="model_delta_tracker",
                key_ids=np.array([1, 2], dtype=np.int64),
                embeddings=fp32_rows,
                pre_quantized=False,
            ),
        )
        uploader.emit_chunk(
            10,
            RawDeltaChunk(
                feature_name="user_id",
                table_fqn="model.ebc.embedding_bags.user_emb",
                source="dynamicemb_evicted",
                key_ids=np.array([3], dtype=np.int64),
                embeddings=tombstone_uint8,
                pre_quantized=True,
            ),
        )
        uploader.end_step(10, 3)
        uploader.close()

        self.assertEqual(len(view.arrow_calls), 2)
        batch0 = view.arrow_calls[0]["batch"]
        batch1 = view.arrow_calls[1]["batch"]
        self.assertEqual(batch0.column("embedding").type, pa.list_(pa.uint8()))
        np.testing.assert_array_equal(
            np.array(batch0.column("embedding").to_pylist(), np.uint8),
            expected_uint8,
        )
        np.testing.assert_array_equal(
            np.array(batch1.column("embedding").to_pylist(), np.uint8),
            tombstone_uint8,
        )
        _, probes = uploader.completed_upload()
        self.assertEqual(len(probes), 2)
        self.assertEqual(probes[0]["encoding"], "int8")
        self.assertEqual(
            probes[0]["crc32"], "%08x" % zlib.crc32(expected_uint8[0].tobytes())
        )

    def test_stream_chunks_flush_window_packs_small_tables_and_retries_only_failed(
        self,
    ):
        # 4 tables x 1 row each with max_workers=2 -> 2 flush windows (2 batches each).
        # Window 1 succeeds; Window 2 fails once and retries with newer monotonic ts,
        # without re-uploading Window 1.
        ok_win = {
            "total_batches": 2,
            "failed_batches": 0,
            "total_records": 2,
            "success_records": 2,
            "failed_records": 0,
        }
        bad_win = {
            "total_batches": 2,
            "failed_batches": 1,
            "total_records": 2,
            "success_records": 1,
            "failed_records": 1,
        }
        first_view = _FakeView([ok_win, bad_win], max_workers=2)
        second_view = _FakeView([ok_win], max_workers=2)
        dims = {f"model.ebc.t_{i}": 2 for i in range(4)}
        uploader = self._uploader(
            _feature_store_config(upload_batch_size=10, max_workers=2, max_retries=2),
            client_factory=_SequencedClientFactory([first_view, second_view]),
            embedding_dimensions=dims,
            clock_ms=lambda: 500,
        )
        uploader.start()
        uploader.begin_step(10)
        for i in range(4):
            uploader.emit_chunk(
                10,
                RawDeltaChunk(
                    feature_name=f"f_{i}",
                    table_fqn=f"model.ebc.t_{i}",
                    source="model_delta_tracker",
                    key_ids=np.array([i + 1], dtype=np.int64),
                    embeddings=np.array([[float(i), float(i + 1)]], dtype=np.float32),
                ),
            )
        uploader.end_step(10, 4)
        uploader.close()

        # First view received window 1 (keys 1,2, ts 500,501) and window 2
        # (keys 3,4, ts 502,503).
        self.assertEqual([c["ts"] for c in first_view.calls], [500, 501, 502, 503])
        self.assertEqual(
            [c["data"][0]["key_id"] for c in first_view.calls], [1, 2, 3, 4]
        )
        # Retry re-uploaded ONLY window 2 (keys 3,4) with strictly newer ts [504, 505].
        self.assertEqual([c["ts"] for c in second_view.calls], [504, 505])
        self.assertEqual([c["data"][0]["key_id"] for c in second_view.calls], [3, 4])
        self.assertEqual(uploader.completed_upload()[0], 10)

    def test_stream_chunks_max_inflight_bytes_backpressure_oversized_and_error_wakeup(
        self,
    ):
        # 1. Oversized single chunk > max_inflight_bytes still makes forward progress,
        # and partial window flushes before wait so producer never deadlocks.
        gate = threading.Event()
        entered_flush = threading.Event()

        class _GatedView(_FakeView):
            def write_flush(self):
                entered_flush.set()
                gate.wait(timeout=5.0)
                return super().write_flush()

        view = _GatedView(max_workers=4)
        # One 2-row float32 chunk is 2*8 + 2*2*4 = 32 bytes; set cap to 32 bytes.
        uploader = self._uploader(
            _feature_store_config(upload_batch_size=2, max_workers=4),
            client_factory=_FakeClientFactory(view),
            max_inflight_bytes=32,
        )
        uploader.start()
        uploader.begin_step(10)
        # Oversized chunk (64 bytes > 32 bytes) is admitted immediately when
        # inflight == 0.
        big_chunk = RawDeltaChunk(
            feature_name="user_id",
            table_fqn="model.ebc.embedding_bags.user_emb",
            source="model_delta_tracker",
            key_ids=np.array([1, 2, 3, 4], dtype=np.int64),
            embeddings=np.ones((4, 2), dtype=np.float32),
        )
        small_chunk = RawDeltaChunk(
            feature_name="user_id",
            table_fqn="model.ebc.embedding_bags.user_emb",
            source="model_delta_tracker",
            key_ids=np.array([5, 6], dtype=np.int64),
            embeddings=np.ones((2, 2), dtype=np.float32),
        )
        uploader.emit_chunk(10, big_chunk)
        self.assertTrue(entered_flush.wait(timeout=2.0))
        # Producer must block on second chunk while big_chunk is still in flight.
        emit_done = threading.Event()

        def emit_second():
            uploader.emit_chunk(10, small_chunk)
            emit_done.set()

        t = threading.Thread(target=emit_second)
        t.start()
        self.assertFalse(emit_done.wait(timeout=0.05))
        gate.set()
        t.join(timeout=5.0)
        self.assertTrue(emit_done.is_set())
        uploader.end_step(10, 6)
        uploader.close()
        self.assertEqual(uploader.completed_upload()[0], 10)

        # 2. Worker error immediately wakes a producer blocked on max_inflight_bytes.
        fail_view = _FakeView(max_workers=4)
        fail_uploader = self._uploader(
            _feature_store_config(max_retries=1, poll_interval_secs=5),
            client_factory=_FakeClientFactory(fail_view),
            max_inflight_bytes=16,
        )
        fail_uploader.start()
        fail_uploader.begin_step(10)
        bad_chunk = RawDeltaChunk(
            feature_name="user_id",
            table_fqn="model.ebc.embedding_bags.user_emb",
            source="model_delta_tracker",
            key_ids=np.array([-1, 2], dtype=np.int64),
            embeddings=np.ones((2, 2), dtype=np.float32),
        )
        fail_uploader.emit_chunk(10, bad_chunk)
        started = time.monotonic()
        with self.assertRaises(FeatureStoreUploadError):
            while True:
                fail_uploader.emit_chunk(10, small_chunk)
                time.sleep(0.01)
                if time.monotonic() - started > 3.0:
                    self.fail("Producer did not wake on worker error")
        self.assertLess(time.monotonic() - started, 2.0)
        fail_uploader.close(raise_on_error=False, drain=False)

    def test_stream_abort_step_drops_inflight_without_advancing_watermark(self):
        view = _FakeView(max_workers=4)
        uploader = self._uploader(
            _feature_store_config(upload_batch_size=2, max_workers=4),
            client_factory=_FakeClientFactory(view),
        )
        uploader.start()
        uploader.begin_step(10)
        uploader.emit_chunk(
            10,
            RawDeltaChunk(
                feature_name="user_id",
                table_fqn="model.ebc.embedding_bags.user_emb",
                source="model_delta_tracker",
                key_ids=np.array([1], dtype=np.int64),
                embeddings=np.array([[1.0, 2.0]], dtype=np.float32),
            ),
        )
        uploader.abort_step(10)
        # Subsequent step still succeeds and advances watermark cleanly.
        uploader.begin_step(20)
        uploader.emit_chunk(
            20,
            RawDeltaChunk(
                feature_name="user_id",
                table_fqn="model.ebc.embedding_bags.user_emb",
                source="model_delta_tracker",
                key_ids=np.array([2], dtype=np.int64),
                embeddings=np.array([[3.0, 4.0]], dtype=np.float32),
            ),
        )
        uploader.end_step(20, 1)
        uploader.close()
        self.assertEqual(uploader.completed_upload()[0], 20)

    def test_validate_raw_chunk_rejects_invalid_inputs(self):
        writer = FeatureStoreWriter(
            _feature_store_config(),
            embedding_dimensions={"model.ebc.user_emb": 2},
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
        )
        good_keys = np.array([1, 2], dtype=np.int64)
        good_emb = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            writer.validate_raw_chunk("", good_keys, good_emb)
        with self.assertRaisesRegex(ValueError, "absent from model contract"):
            writer.validate_raw_chunk("model.ebc.unknown", good_keys, good_emb)
        with self.assertRaisesRegex(ValueError, "key_id=-1"):
            writer.validate_raw_chunk(
                "model.ebc.user_emb", np.array([1, -1], dtype=np.int64), good_emb
            )
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            writer.validate_raw_chunk(
                "model.ebc.user_emb",
                good_keys,
                np.array([[float("nan"), 2.0], [3.0, 4.0]], dtype=np.float32),
            )
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            writer.validate_raw_chunk(
                "model.ebc.user_emb",
                good_keys,
                np.array([[float("inf"), 2.0], [3.0, 4.0]], dtype=np.float32),
            )
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            writer.validate_raw_chunk(
                "model.ebc.user_emb",
                good_keys,
                np.ones((2, 3), dtype=np.float32),
            )
        with self.assertRaisesRegex(ValueError, "dtype mismatch"):
            writer.validate_raw_chunk(
                "model.ebc.user_emb",
                good_keys,
                np.ones((2, 2), dtype=np.uint8),
            )


_TABLE_NAME = "model.ebc.embedding_bags.user_emb"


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
    def test_splits_rows_and_drains_chunk(self, upload_format):
        view = _FakeView()
        uploader = self._uploader(
            [view], max_in_flight_batches=2, upload_format=upload_format
        )
        keys = np.arange(2501, dtype=np.int64)
        values = np.arange(5002, dtype=np.float32).reshape(-1, 2)
        uploader.start(total_records=len(keys))
        with mock.patch.object(
            uploader._writer,
            "validate_batch",
            wraps=uploader._writer.validate_batch,
        ) as validate:
            uploader.write(_TABLE_NAME, keys, values)
        self.assertEqual(validate.call_count, 3)
        self.assertEqual(view.flush_calls, [[1000, 1000], [501]])
        self.assertEqual(uploader._window, [])
        rows = [row for call in view.calls for row in call["data"]]
        np.testing.assert_array_equal([row["key_id"] for row in rows], keys)
        np.testing.assert_array_equal([row["embedding"] for row in rows], values)
        self.assertEqual({call["write_mode"] for call in view.calls}, {"OVERWRITE"})
        self.assertEqual({call["version"] for call in view.calls}, {"export_1"})
        uploader.close()
        self.assertEqual(view.closed, [True])

    def test_byte_budget_splits_wide_rows(self):
        view = _FakeView()
        uploader = self._uploader(
            [view], dimensions={_TABLE_NAME: 512}, max_in_flight_batches=2
        )
        uploader.start(total_records=3)
        with mock.patch.object(feature_store_uploader, "_MAX_BATCH_BYTES", 8192):
            uploader.write(
                _TABLE_NAME,
                np.arange(3, dtype=np.int64),
                np.zeros((3, 512), dtype=np.float32),
            )
        self.assertEqual(view.flush_calls, [[1, 1], [1]])

    def test_row_exceeding_byte_budget_is_rejected(self):
        view = _FakeView()
        uploader = self._uploader([view], dimensions={_TABLE_NAME: 2048})
        uploader.start(total_records=1)
        with mock.patch.object(feature_store_uploader, "_MAX_BATCH_BYTES", 8192):
            with self.assertRaisesRegex(ValueError, "one embedding row"):
                uploader.write(
                    _TABLE_NAME,
                    np.arange(1, dtype=np.int64),
                    np.zeros((1, 2048), dtype=np.float32),
                )
        self.assertEqual(view.calls, [])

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
        for call in view.arrow_calls:
            self.assertEqual(
                call["batch"].column("embedding").type, pa.list_(pa.uint8())
            )
            self.assertEqual(call["write_mode"], "OVERWRITE")
            self.assertEqual(call["version"], "export_1")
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
        np.testing.assert_array_equal(uploaded_keys, keys)
        self.assertEqual(uploaded_values.shape, (3, 6))
        np.testing.assert_allclose(
            quant_util.dequantize_quint8_rowwise_f16(uploaded_values, emb_dim=2),
            values,
            atol=5e-3,
        )
        self.assertEqual(uploader._uploaded_records, 3)

    @parameterized.expand(
        [
            (
                np.array([-1], dtype=np.int64),
                np.ones((1, 2), dtype=np.float32),
                "reserved",
            ),
            (
                np.array([1], dtype=np.int64),
                np.array([[np.nan, 0]], dtype=np.float32),
                "NaN",
            ),
            (
                np.array([1], dtype=np.int64),
                np.ones((1, 3), dtype=np.float32),
                "dimension",
            ),
            (np.array([1], dtype=np.int32), np.ones((1, 2), dtype=np.float32), "int64"),
            (np.array([1], dtype=np.int64), np.ones((1, 2), dtype=np.float64), "dtype"),
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_rows_are_not_submitted(self, keys, values, error):
        view = _FakeView()
        uploader = self._uploader([view])
        uploader.start(total_records=len(keys))
        with self.assertRaisesRegex(ValueError, error):
            uploader.write(_TABLE_NAME, keys, values)
        self.assertEqual(view.calls, [])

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
                feature_store_uploader.time, "monotonic", return_value=0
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
                "Dynemb upload to FeatureStore started: "
                "version=export_1 total_records=5",
                "Dynemb upload to FeatureStore progress: "
                "version=export_1 records=2/5 progress=40.00%",
                "Dynemb upload to FeatureStore progress: "
                "version=export_1 records=5/5 progress=100.00%",
                "Dynemb upload to FeatureStore completed: "
                "version=export_1 records=5/5 progress=100.00%",
            ],
        )

    def test_retry_replays_only_failed_window_after_draining(self):
        first = _FakeView()
        second = _FakeView()
        flush = first.write_flush

        def fail_second_window():
            summary = flush()
            if len(first.flush_calls) == 2:
                summary["success_records"] -= 1
                summary["failed_records"] += 1
            return summary

        first.write_flush = fail_second_window
        uploader = self._uploader(
            [first, second], upload_batch_size=1, max_in_flight_batches=2, max_retries=2
        )
        create_client = uploader._writer._create_client

        def get_client():
            if create_client.call_count:
                self.assertEqual(first.closed, [True])
            return create_client()

        uploader._writer._create_client = get_client
        uploader.start(total_records=5)
        uploader.write(
            _TABLE_NAME, np.arange(5, dtype=np.int64), np.ones((5, 2), dtype=np.float32)
        )
        self.assertEqual(
            [call["data"][0]["key_id"] for call in second.calls], [2, 3, 4]
        )
        self.assertEqual(
            [call["ts"] for call in first.calls[2:]],
            [call["ts"] for call in second.calls[:2]],
        )
        self.assertEqual(first.flush_calls, [[1, 1], [1, 1]])
        self.assertEqual(second.flush_calls, [[1, 1], [1]])
        with self.assertLogs("tzrec", level="INFO") as logs:
            uploader.close()
        self.assertIn("records=5/5 progress=100.00%", logs.output[-1])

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

    def test_close_failure_stops_retries(self):
        upload_error = RuntimeError("upload failed")
        first = _FakeView(close_error=RuntimeError("close failed"))
        first.write_flush = mock.Mock(side_effect=upload_error)
        uploader = self._uploader([first, _FakeView()], max_retries=2)
        uploader.start(total_records=1)
        with self.assertRaisesRegex(
            FeatureStoreUploadError, "could not drain"
        ) as error:
            uploader.write(
                _TABLE_NAME,
                np.array([1], dtype=np.int64),
                np.ones((1, 2), dtype=np.float32),
            )
        self.assertEqual(uploader._writer._create_client.call_count, 1)
        self.assertIs(error.exception.__cause__, upload_error)

    @parameterized.expand(
        [("upload", FeatureStoreUploadError), ("validation", ValueError)],
        name_func=parameterized_name_func,
    )
    def test_close_preserves_flush_error_when_sdk_close_fails(self, _name, error_type):
        view = _FakeView(close_error=RuntimeError("close failed"))
        uploader = self._uploader([view])
        uploader.start(total_records=1)
        flush_error = error_type("original flush failure")
        with (
            mock.patch.object(uploader, "flush", side_effect=flush_error),
            self.assertRaises(error_type) as error,
        ):
            uploader.close()
        self.assertIs(error.exception, flush_error)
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

    def test_start_checks_schema_before_data(self):
        view = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8)
        uploader = self._uploader([view])
        with self.assertRaisesRegex(RuntimeError, "type mismatch"):
            uploader.start(total_records=1)
        self.assertEqual(view.closed, [True])
        self.assertEqual(view.calls, [])
        with self.assertNoLogs("tzrec", level="INFO"):
            uploader.close()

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
        with mock.patch.object(feature_store_uploader.time, "sleep") as sleep:
            uploader.write(
                _TABLE_NAME,
                np.array([1], dtype=np.int64),
                np.ones((1, 2), dtype=np.float32),
            )
        self.assertEqual(sleep.call_args_list, [mock.call(1), mock.call(2)])
        self.assertEqual(uploader._uploaded_records, 1)
        self.assertEqual(uploader._writer._create_client.call_count, 3)

    @parameterized.expand(
        [("default", None, "pk_sk"), ("explicit_pk", "pk", "pk")],
        name_func=parameterized_name_func,
    )
    def test_start_creates_missing_view_with_shard_hash_mode(
        self, _name, configured_mode, expected_mode
    ):
        created_view = _FakeView()
        factory = _FakeClientFactory(None, created_view=created_view)
        config = FeatureStoreConfig(
            region="cn-test",
            project_name="project_a",
            feature_view_name="embeddings",
            version="export_1",
        )
        if configured_mode is not None:
            config.feature_view_shard_hash_mode = configured_mode
        uploader = FeatureStoreFullUploader(config, {_TABLE_NAME: 2})
        uploader._writer._create_client = lambda *a, **k: factory()
        self.addCleanup(uploader.close, raise_on_error=False)

        uploader.start(total_records=1)
        uploader.close()

        self.assertEqual(
            factory.project.create_calls[0]["shard_hash_mode"], expected_mode
        )
        self.assertEqual(created_view.closed, [True])


if __name__ == "__main__":
    unittest.main()
