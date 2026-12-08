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

import json
import os
import shutil
import socket
import unittest
from typing import Any, Dict, List, Optional, Sequence
from unittest import mock

import numpy as np
import pyarrow as pa
import torch
from parameterized import parameterized

from tzrec.protos import pipeline_pb2, train_pb2
from tzrec.utils import config_util, fsview_dump_util, npz_util, quant_util
from tzrec.utils.feature_store_uploader import (
    FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
    FEATURE_STORE_EMBEDDING_TYPE_UINT8,
)
from tzrec.utils.fsview_dump_util import (
    CURRENT_JSON,
    META_JSON,
    READY_FILE,
    SPARSE_FS_DUMP_DIR,
    VERSIONS_DIR,
    dump_fsview,
)
from tzrec.utils.test_util import make_test_dir, parameterized_name_func


class _FakeEKKVStream:
    def __init__(
        self,
        batches: Sequence[pa.RecordBatch],
        next_ts: int,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self._batches = list(batches)
        self._idx = 0
        self._next_ts = next_ts
        self._complete = False
        self._response = (
            mock.Mock(headers=dict(headers)) if headers is not None else None
        )

    def __enter__(self) -> "_FakeEKKVStream":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return False

    def __iter__(self) -> "_FakeEKKVStream":
        return self

    def __next__(self) -> pa.RecordBatch:
        if self._idx >= len(self._batches):
            self._complete = True
            raise StopIteration
        batch = self._batches[self._idx]
        self._idx += 1
        return batch

    @property
    def next_ts(self) -> int:
        if not self._complete:
            raise RuntimeError("next_ts requested before EOF")
        return self._next_ts


class _FakeDynamicEmbeddingView:
    def __init__(
        self,
        shards: Dict[int, List[pa.RecordBatch]],
        embedding_field_type: str = FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
        additional_fields: Optional[Dict[str, str]] = None,
        next_ts_override: Optional[int] = None,
        server_now_ms: Optional[int] = None,
    ) -> None:
        self._shards = shards
        self.pk_field = "embedding_name"
        self.sk_field = "key_id"
        self.embedding_field = "embedding"
        self.embedding_field_type = embedding_field_type
        self.additional_fields = dict(additional_fields or {})
        self.next_ts_override = next_ts_override
        self.server_now_ms = server_now_ms
        self.calls: List[Dict[str, Any]] = []

    def get_shard_count(self) -> int:
        return len(self._shards)

    def iterate_features(
        self,
        ts: int,
        version: str = "default",
        end_ts: Optional[int] = None,
        shard_id: Optional[int] = None,
        output_fields: Optional[List[str]] = None,
    ) -> _FakeEKKVStream:
        if ts > 0 and shard_id is None and end_ts is None:
            server_ts = (
                self.server_now_ms
                if self.server_now_ms is not None
                else max(1, fsview_dump_util.time.time_ns() // 1_000_000)
            )
            return _FakeEKKVStream([], server_ts)
        assert ts == 0
        assert shard_id is not None
        self.calls.append(
            {
                "ts": ts,
                "version": version,
                "end_ts": end_ts,
                "shard_id": shard_id,
                "output_fields": list(output_fields) if output_fields else None,
            }
        )
        batches = self._shards[shard_id]
        if output_fields is not None:
            batches = [
                pa.RecordBatch.from_arrays(
                    [b.column(name) for name in output_fields],
                    names=output_fields,
                )
                for b in batches
            ]
        next_ts = (
            self.next_ts_override
            if self.next_ts_override is not None
            else int(end_ts or 0)
        )
        return _FakeEKKVStream(batches, next_ts)


def _write_pipeline_config(
    path: str,
    version: str = "ol_v1",
    quant_type: int = train_pb2.DELTA_EMBEDDING_QUANT_NONE,
    with_fs: bool = True,
) -> None:
    cfg = pipeline_pb2.EasyRecConfig()
    cfg.train_input_path = "dummy"
    cfg.eval_input_path = "dummy"
    cfg.model_dir = os.path.dirname(path)
    cfg.train_config.sparse_optimizer.adam_optimizer.lr = 0.001
    cfg.train_config.dense_optimizer.adam_optimizer.lr = 0.001
    if with_fs:
        delta = cfg.train_config.delta_embedding_dump_config
        delta.paired_dump_interval_steps = 100
        delta.quant_type = quant_type
        fs = delta.feature_store_config
        fs.region = "cn-test"
        fs.project_name = "proj_test"
        fs.feature_view_name = "fv_test"
        fs.version = version
        fs.max_workers = 2
    config_util.save_message(cfg, path)


def _make_arrow_batch(
    pks: List[str],
    sks: List[int],
    embeddings: np.ndarray,
    scores: Optional[List[Optional[int]]] = None,
    score_field: str = "score",
) -> pa.RecordBatch:
    n, dim = embeddings.shape
    val_type = pa.uint8() if embeddings.dtype == np.uint8 else pa.float32()
    emb_col = pa.ListArray.from_arrays(
        pa.array(np.arange(0, (n + 1) * dim, dim, dtype=np.int32)),
        pa.array(embeddings.reshape(-1), type=val_type),
    )
    arrays: List[pa.Array] = [
        pa.array(pks, type=pa.string()),
        pa.array([str(k) for k in sks], type=pa.string()),
        emb_col,
    ]
    names = ["embedding_name", "key_id", "embedding"]
    if scores is not None:
        arrays.append(pa.array(scores, type=pa.int64()))
        names.append(score_field)
    return pa.RecordBatch.from_arrays(arrays, names=names)


def _create_fp32_baseline(model_dir: str, include_zch_default: bool = False) -> None:
    sparse_dir = os.path.join(model_dir, "sparse")
    os.makedirs(sparse_dir, exist_ok=True)
    static_w = np.arange(16, dtype=np.float32).reshape(4, 4)
    npz_util.savez_streaming(
        os.path.join(sparse_dir, "sparse_embeddings-00-of-01.npz"),
        {"ebc.embedding_bags.stat_tbl": static_w},
    )

    dyn_a_0 = {
        "keys": np.array([1, 2, 3], dtype=np.int64),
        "values": np.array(
            [[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0]],
            dtype=np.float32,
        ),
        "scores": np.array([10, 20, 30], dtype=np.int64),
    }
    dyn_a_1 = {
        "keys": np.array([4, 5], dtype=np.int64),
        "values": np.array(
            [[4.0, 4.0, 4.0, 4.0], [5.0, 5.0, 5.0, 5.0]], dtype=np.float32
        ),
        "scores": np.array([40, 50], dtype=np.int64),
    }
    dyn_b_0 = {
        "keys": np.array([100], dtype=np.int64),
        "values": np.array([[100.0, 100.0]], dtype=np.float32),
        "scores": np.array([7], dtype=np.int64),
    }
    dyn_b_1 = {
        "keys": np.empty(0, dtype=np.int64),
        "values": np.empty((0, 2), dtype=np.float32),
        "scores": np.empty(0, dtype=np.int64),
    }
    part0: Dict[str, Any] = {
        "ebc.embedding_bags.dyn_a.keys": dyn_a_0["keys"],
        "ebc.embedding_bags.dyn_a.values": dyn_a_0["values"],
        "ebc.embedding_bags.dyn_a.scores": dyn_a_0["scores"],
        "ec.embeddings.dyn_b.keys": dyn_b_0["keys"],
        "ec.embeddings.dyn_b.values": dyn_b_0["values"],
        "ec.embeddings.dyn_b.scores": dyn_b_0["scores"],
    }
    if include_zch_default:
        part0["ec.embeddings.dyn_b.default_value"] = np.array(
            [[9.0, 9.0]], dtype=np.float32
        )
    part1: Dict[str, Any] = {
        "ebc.embedding_bags.dyn_a.keys": dyn_a_1["keys"],
        "ebc.embedding_bags.dyn_a.values": dyn_a_1["values"],
        "ebc.embedding_bags.dyn_a.scores": dyn_a_1["scores"],
        "ec.embeddings.dyn_b.keys": dyn_b_1["keys"],
        "ec.embeddings.dyn_b.values": dyn_b_1["values"],
        "ec.embeddings.dyn_b.scores": dyn_b_1["scores"],
    }
    npz_util.savez_streaming(
        os.path.join(sparse_dir, "sparse_dynamic_embedding-00-of-02.npz"), part0
    )
    npz_util.savez_streaming(
        os.path.join(sparse_dir, "sparse_dynamic_embedding-01-of-02.npz"), part1
    )

    emb_meta: Dict[str, Any] = {
        "ebc.embedding_bags.stat_tbl": {
            "feat_name_impl": ["stat_f__ebc"],
            "dense": False,
            "is_dynamic": False,
            "dimension": 4,
            "dtype": "float32",
            "memory": 64,
            "shape": [4, 4],
        },
        "ebc.embedding_bags.dyn_a": {
            "feat_name_impl": ["dyn_a_f__ebc"],
            "dense": False,
            "is_dynamic": True,
            "dimension": 4,
            "dtype": "float32",
            "memory": 80,
            "shape": [5, 4],
            "key_dtype": "int64",
            "score_dtype": "int64",
            "key_name": "ebc.embedding_bags.dyn_a.keys",
            "value_name": "ebc.embedding_bags.dyn_a.values",
            "score_name": "ebc.embedding_bags.dyn_a.scores",
        },
        "ec.embeddings.dyn_b": {
            "feat_name_impl": ["dyn_b_f__ec"],
            "dense": False,
            "is_dynamic": True,
            "dimension": 2,
            "dtype": "float32",
            "memory": 8,
            "shape": [1, 2],
            "key_dtype": "int64",
            "score_dtype": "int64",
            "key_name": "ec.embeddings.dyn_b.keys",
            "value_name": "ec.embeddings.dyn_b.values",
            "score_name": "ec.embeddings.dyn_b.scores",
        },
    }
    if include_zch_default:
        emb_meta["ec.embeddings.dyn_b"]["default_value_name"] = (
            "ec.embeddings.dyn_b.default_value"
        )
    feat_meta = {
        "stat_f__ebc": {
            "embedding_name": "ebc.embedding_bags.stat_tbl",
            "pooling": "SUM",
            "use_weight": False,
        },
        "dyn_a_f__ebc": {
            "embedding_name": "ebc.embedding_bags.dyn_a",
            "pooling": "MEAN",
            "use_weight": False,
        },
        "dyn_b_f__ec": {
            "embedding_name": "ec.embeddings.dyn_b",
            "pooling": "NONE",
            "use_weight": False,
        },
    }
    for name in ("sparse_embedding.json", "sparse_embeddings-00-of-01.json"):
        with open(os.path.join(sparse_dir, name), "w") as f:
            json.dump(emb_meta, f, indent=4)
    with open(os.path.join(sparse_dir, "sparse_features.json"), "w") as f:
        json.dump(feat_meta, f, indent=4)


def _collect_dynamic_entries(
    version_dir: str,
) -> Dict[str, Dict[str, np.ndarray]]:
    npz_paths = sorted(
        os.path.join(version_dir, name)
        for name in os.listdir(version_dir)
        if name.startswith("sparse_dynamic_embedding-") and name.endswith(".npz")
    )
    out: Dict[str, Dict[str, List[np.ndarray]]] = {}
    for path in npz_paths:
        with np.load(path) as data:
            for key in data.files:
                if key.endswith(".default_value"):
                    continue
                table, suffix = key.rsplit(".", maxsplit=1)
                out.setdefault(table, {}).setdefault(suffix, []).append(data[key])
    merged: Dict[str, Dict[str, np.ndarray]] = {}
    for table, parts in out.items():
        merged[table] = {
            suffix: np.concatenate(arrs, axis=0) for suffix, arrs in parts.items()
        }
    return merged


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _LocalBackedRemoteFS:
    def _map(self, uri: str) -> str:
        rel = uri[len(self.prefix) :]
        return os.path.join(self.root, rel)

    def __init__(
        self, root: str, prefix: str, record_dir: Optional[str] = None
    ) -> None:
        self.root = root
        self.prefix = prefix
        self.record_dir = record_dir

    def exists(self, uri: str) -> bool:
        return os.path.exists(self._map(uri))

    def ls(self, uri: str, detail: bool = False) -> List[str]:
        p = self._map(uri)
        return [f"{uri.rstrip('/')}/{name}" for name in sorted(os.listdir(p))]

    def makedirs(self, uri: str, exist_ok: bool = False) -> None:
        os.makedirs(self._map(uri), exist_ok=exist_ok)

    def open(self, uri: str, mode: str = "rb") -> Any:
        p = self._map(uri)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if self.record_dir and "w" in mode:
            rank = os.environ.get("RANK", "0")
            rec_path = os.path.join(self.record_dir, f"rank_{rank}.log")
            with open(rec_path, "a") as rf:
                rf.write(os.path.basename(p) + "\n")
        return open(p, mode)

    def rm(self, uri: str, recursive: bool = False) -> None:
        p = self._map(uri)
        if recursive and os.path.isdir(p):
            shutil.rmtree(p)
        else:
            os.remove(p)


def _run_distributed_oss_worker(
    rank: int,
    world_size: int,
    port: int,
    config_path: str,
    oss_root: str,
    oss_model_uri: str,
    record_dir: str,
) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    fake_fs = _LocalBackedRemoteFS(oss_root, "oss://par-bucket/", record_dir=record_dir)

    def _fake_url_to_fs(path: str) -> Any:
        if isinstance(path, str) and path.startswith("oss://par-bucket/"):
            return fake_fs, path
        return None, path

    shards = {
        0: [
            _make_arrow_batch(
                ["ebc.embedding_bags.stat_tbl", "ebc.embedding_bags.dyn_a"],
                [1, 2],
                np.array([[9.0, 9.0, 9.0, 9.0], [22.0, 22.0, 22.0, 22.0]], np.float32),
                scores=[None, 220],
            )
        ],
        1: [
            _make_arrow_batch(
                ["ebc.embedding_bags.dyn_a"],
                [9],
                np.array([[99.0, 99.0, 99.0, 99.0]], np.float32),
                scores=[990],
            )
        ],
    }
    view = _FakeDynamicEmbeddingView(
        shards,
        embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
        additional_fields={"score": "INT64"},
        server_now_ms=654_000,
    )
    with (
        mock.patch.object(
            fsview_dump_util.filesystem_util, "url_to_fs", side_effect=_fake_url_to_fs
        ),
        mock.patch.object(
            fsview_dump_util, "_open_feature_view", return_value=(view, "score")
        ),
    ):
        dump_fsview(config_path, oss_model_uri, keep_versions=1)


def _run_distributed_overlap_worker(
    rank: int,
    world_size: int,
    port: int,
    config_path: str,
    model_dir: str,
    tmpdir_path: str,
) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["TMPDIR"] = tmpdir_path
    shards = {
        0: [
            _make_arrow_batch(
                ["ebc.embedding_bags.stat_tbl", "ebc.embedding_bags.dyn_a"],
                [1, 2],
                np.array([[9.0, 9.0, 9.0, 9.0], [21.0, 21.0, 21.0, 21.0]], np.float32),
                scores=[None, 210],
            ),
            _make_arrow_batch(
                ["ec.embeddings.dyn_b"],
                [100],
                np.array([[0.0, 0.0]], np.float32),
                scores=[0],
            ),
        ],
        1: [
            _make_arrow_batch(
                ["ebc.embedding_bags.dyn_a", "ebc.embedding_bags.dyn_a"],
                [2, 4],
                np.array([[22.0, 22.0, 22.0, 22.0], [0.0, 0.0, 0.0, 0.0]], np.float32),
                scores=[220, 0],
            ),
            _make_arrow_batch(
                ["ec.embeddings.dyn_b"],
                [200],
                np.array([[200.0, 200.0]], np.float32),
                scores=[20],
            ),
        ],
        2: [
            _make_arrow_batch(
                ["ebc.embedding_bags.dyn_a"],
                [9],
                np.array([[99.0, 99.0, 99.0, 99.0]], np.float32),
                scores=[990],
            )
        ],
    }
    view = _FakeDynamicEmbeddingView(
        shards,
        embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
        additional_fields={"score": "INT64"},
        server_now_ms=777_777,
    )
    with mock.patch.object(
        fsview_dump_util, "_open_feature_view", return_value=(view, "score")
    ):
        dump_fsview(config_path, model_dir, keep_versions=0)


def _run_distributed_worker(
    rank: int,
    world_size: int,
    port: int,
    config_path: str,
    model_dir: str,
) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    # Build identical fake view inside each spawned process.
    shards = {
        0: [
            _make_arrow_batch(
                ["ebc.embedding_bags.stat_tbl", "ebc.embedding_bags.dyn_a"],
                [1, 2],
                np.array([[9.0, 9.0, 9.0, 9.0], [22.0, 22.0, 22.0, 22.0]], np.float32),
                scores=[None, 220],
            )
        ],
        1: [
            _make_arrow_batch(
                [
                    "ebc.embedding_bags.stat_tbl",
                    "ebc.embedding_bags.dyn_a",
                    "ebc.embedding_bags.dyn_a",
                ],
                [2, 4, 9],
                np.array(
                    [
                        [7.0, 7.0, 7.0, 7.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [99.0, 99.0, 99.0, 99.0],
                    ],
                    np.float32,
                ),
                scores=[None, 0, 990],
            )
        ],
        2: [
            _make_arrow_batch(
                ["ebc.embedding_bags.stat_tbl"],
                [3],
                np.array([[0.0, 0.0, 0.0, 0.0]], np.float32),
                scores=[None],
            )
        ],
    }
    view = _FakeDynamicEmbeddingView(
        shards,
        embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
        additional_fields={"score": "INT64"},
    )
    with (
        mock.patch.object(
            fsview_dump_util, "_open_feature_view", return_value=(view, "score")
        ),
        mock.patch(
            "tzrec.utils.fsview_dump_util.time.time_ns", return_value=5_000_000_000
        ),
    ):
        dump_fsview(config_path, model_dir, keep_versions=0)


class FsviewDumpUtilTest(unittest.TestCase):
    def setUp(self) -> None:
        self.test_dir = make_test_dir("fsview_dump_")

    def tearDown(self) -> None:
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_fp32_zero_shuffle_merge_with_score_and_zch(self) -> None:
        model_dir = os.path.join(self.test_dir, "model")
        config_path = os.path.join(self.test_dir, "pipeline.config")
        _create_fp32_baseline(model_dir, include_zch_default=True)
        _write_pipeline_config(config_path)

        # M=2 baseline dynamic shards, S=3 FeatureDB shards -> P=3 output shards.
        shards = {
            0: [
                _make_arrow_batch(
                    [
                        "ebc.embedding_bags.stat_tbl",
                        "ebc.embedding_bags.dyn_a",
                        "ebc.embedding_bags.dyn_a",
                    ],
                    [1, 2, 2],
                    np.array(
                        [
                            [11.0, 11.0, 11.0, 11.0],
                            [21.0, 21.0, 21.0, 21.0],
                            [22.0, 22.0, 22.0, 22.0],
                        ],
                        dtype=np.float32,
                    ),
                    scores=[None, 200, 205],
                )
            ],
            1: [
                _make_arrow_batch(
                    ["ebc.embedding_bags.dyn_a", "ebc.embedding_bags.dyn_a"],
                    # key 3 is deleted by tombstone; key 10 is newly inserted.
                    [3, 10],
                    np.array(
                        [
                            [0.0, 0.0, 0.0, 0.0],
                            [10.0, 10.0, 10.0, 10.0],
                        ],
                        dtype=np.float32,
                    ),
                    scores=[999, 101],
                ),
                # Static table all-zero update is NOT treated as tombstone.
                _make_arrow_batch(
                    ["ebc.embedding_bags.stat_tbl"],
                    [3],
                    np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                    scores=[None],
                ),
            ],
            2: [
                _make_arrow_batch(
                    ["ec.embeddings.dyn_b"],
                    [200],
                    np.array([[200.0, 201.0]], dtype=np.float32),
                    scores=[None],
                )
            ],
        }
        view = _FakeDynamicEmbeddingView(
            shards,
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
            additional_fields={"score": "INT64"},
        )

        with (
            mock.patch.object(
                fsview_dump_util, "_open_feature_view", return_value=(view, "score")
            ),
            mock.patch(
                "tzrec.utils.fsview_dump_util.time.time_ns",
                return_value=1_764_000_000_123_000_000,
            ),
        ):
            payload = dump_fsview(config_path, model_dir)

        assert payload is not None
        self.assertEqual(payload["end_ts"], 1_764_000_000_123)
        self.assertEqual(payload["fs_version"], "ol_v1")
        self.assertTrue(payload["has_score"])
        self.assertEqual({c["shard_id"] for c in view.calls}, {0, 1, 2})
        for call in view.calls:
            self.assertEqual(call["ts"], 0)
            self.assertEqual(call["version"], "ol_v1")
            self.assertEqual(call["end_ts"], 1_764_000_000_123)
            self.assertEqual(
                call["output_fields"],
                ["embedding_name", "key_id", "embedding", "score"],
            )

        dump_root = os.path.join(model_dir, SPARSE_FS_DUMP_DIR)
        version_dir = os.path.join(dump_root, VERSIONS_DIR, payload["version"])
        self.assertTrue(os.path.isfile(os.path.join(version_dir, READY_FILE)))

        with open(os.path.join(dump_root, CURRENT_JSON)) as f:
            self.assertEqual(json.load(f), payload)
        with open(os.path.join(version_dir, META_JSON)) as f:
            meta = json.load(f)
            self.assertEqual(meta["start_ts"], 0)
            self.assertEqual(meta["end_ts"], 1_764_000_000_123)
            self.assertEqual(meta["num_dynamic_parts"], 3)
            self.assertEqual(meta["shard_count"], 3)

        # Every output shard must contain the full key/value/score entry set.
        expected_parts = [
            "sparse_dynamic_embedding-00-of-03.npz",
            "sparse_dynamic_embedding-01-of-03.npz",
            "sparse_dynamic_embedding-02-of-03.npz",
        ]
        for fname in expected_parts:
            with np.load(os.path.join(version_dir, fname)) as data:
                for tbl in ("ebc.embedding_bags.dyn_a", "ec.embeddings.dyn_b"):
                    self.assertIn(f"{tbl}.keys", data.files)
                    self.assertIn(f"{tbl}.values", data.files)
                    self.assertIn(f"{tbl}.scores", data.files)
                if fname.endswith("00-of-03.npz"):
                    np.testing.assert_allclose(
                        data["ec.embeddings.dyn_b.default_value"],
                        np.array([[9.0, 9.0]], dtype=np.float32),
                    )

        # Static table: row 0 & 2 preserved, row 1 overwritten, row 3 zeroed.
        with np.load(os.path.join(version_dir, "sparse_embeddings-00-of-01.npz")) as st:
            stat = st["ebc.embedding_bags.stat_tbl"]
            expected_stat = np.arange(16, dtype=np.float32).reshape(4, 4)
            expected_stat[1] = 11.0
            expected_stat[3] = 0.0
            np.testing.assert_allclose(stat, expected_stat)

        # dyn_a has keys {1, 4, 5 (base), 2 (updated), 10 (new)}; key 3 deleted.
        merged_dyn = _collect_dynamic_entries(version_dir)
        dyn_a_rows = {
            int(k): (v, int(s))
            for k, v, s in zip(
                merged_dyn["ebc.embedding_bags.dyn_a"]["keys"],
                merged_dyn["ebc.embedding_bags.dyn_a"]["values"],
                merged_dyn["ebc.embedding_bags.dyn_a"]["scores"],
            )
        }
        self.assertEqual(set(dyn_a_rows.keys()), {1, 2, 4, 5, 10})
        self.assertEqual(dyn_a_rows[1][1], 10)
        self.assertEqual(dyn_a_rows[2][1], 205)
        np.testing.assert_allclose(dyn_a_rows[2][0], [22.0, 22.0, 22.0, 22.0])
        self.assertEqual(dyn_a_rows[4][1], 40)
        self.assertEqual(dyn_a_rows[10][1], 101)

        dyn_b_rows = {
            int(k): (v, int(s))
            for k, v, s in zip(
                merged_dyn["ec.embeddings.dyn_b"]["keys"],
                merged_dyn["ec.embeddings.dyn_b"]["values"],
                merged_dyn["ec.embeddings.dyn_b"]["scores"],
            )
        }
        self.assertEqual(set(dyn_b_rows.keys()), {100, 200})
        self.assertEqual(dyn_b_rows[100][1], 7)
        self.assertEqual(dyn_b_rows[200][1], 0)

        # Updated metadata reflects merged counts (dyn_a: 5, dyn_b: 2).
        with open(os.path.join(version_dir, "sparse_embedding.json")) as f:
            emb_meta = json.load(f)
        self.assertEqual(emb_meta["ebc.embedding_bags.dyn_a"]["shape"], [5, 4])
        self.assertEqual(emb_meta["ebc.embedding_bags.dyn_a"]["memory"], 5 * 16)
        self.assertEqual(emb_meta["ec.embeddings.dyn_b"]["shape"], [2, 2])
        self.assertEqual(emb_meta["ec.embeddings.dyn_b"]["memory"], 2 * 8)

    def test_quantized_int8_and_extreme_int64_scores(self) -> None:
        model_dir = os.path.join(self.test_dir, "model_q")
        sparse_dir = os.path.join(model_dir, "sparse")
        os.makedirs(sparse_dir, exist_ok=True)
        config_path = os.path.join(self.test_dir, "pipeline.config")
        _write_pipeline_config(
            config_path,
            version="ol_q",
            quant_type=train_pb2.DELTA_EMBEDDING_QUANT_INT8,
        )

        # Dim=4 -> row_bytes = 8 (4 uint8 codes + 2 fp16 scale + 2 fp16 offset).
        base_vals = quant_util.distributed_quantize_embeddings(
            np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], np.float32),
            emb_dim=4,
            emb_name="ebc.embedding_bags.dyn_q",
            quant_format=quant_util.DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS[0],
        )
        npz_util.savez_streaming(
            os.path.join(sparse_dir, "sparse_embeddings-00-of-01.npz"), {}
        )
        npz_util.savez_streaming(
            os.path.join(sparse_dir, "sparse_dynamic_embedding-00-of-01.npz"),
            {
                "ebc.embedding_bags.dyn_q.keys": np.array([10, 20], dtype=np.int64),
                "ebc.embedding_bags.dyn_q.values": base_vals,
                "ebc.embedding_bags.dyn_q.scores": np.array([11, 22], dtype=np.int64),
            },
        )
        emb_meta = {
            "ebc.embedding_bags.dyn_q": {
                "feat_name_impl": ["q_f__ebc"],
                "dense": False,
                "is_dynamic": True,
                "dimension": 4,
                "dtype": "QUint8RowwiseF16",
                "storage_dtype": "uint8",
                "storage_shape": [2, 8],
                "row_bytes": 8,
                "memory": 16,
                "shape": [2, 4],
                "quant": {
                    "enabled": True,
                    "format": "QUint8RowwiseF16",
                    "scale_offset_dtype": "float16",
                    "output_dtype": "float16",
                },
                "key_dtype": "int64",
                "score_dtype": "int64",
                "key_name": "ebc.embedding_bags.dyn_q.keys",
                "value_name": "ebc.embedding_bags.dyn_q.values",
                "score_name": "ebc.embedding_bags.dyn_q.scores",
            }
        }
        for name in ("sparse_embedding.json", "sparse_embeddings-00-of-01.json"):
            with open(os.path.join(sparse_dir, name), "w") as f:
                json.dump(emb_meta, f)
        with open(os.path.join(sparse_dir, "sparse_features.json"), "w") as f:
            json.dump(
                {
                    "q_f__ebc": {
                        "embedding_name": "ebc.embedding_bags.dyn_q",
                        "pooling": "SUM",
                        "use_weight": False,
                    }
                },
                f,
            )

        def _make_q_row(codes: List[int], scale: float, offset: float) -> np.ndarray:
            arr = np.empty(8, dtype=np.uint8)
            arr[:4] = np.array(codes, dtype=np.uint8)
            arr[4:6] = np.array([scale], dtype=np.float16).view(np.uint8)
            arr[6:8] = np.array([offset], dtype=np.float16).view(np.uint8)
            return arr

        # key 10: quantized tombstone (codes=0, offset=0, scale=1.0 -> deleted).
        # key 30: codes=0, offset=0.5 -> NOT tombstone, kept with max int64 score.
        # key 40: valid quantized row with min int64 score.
        # key 50: valid quantized row with null score (-> 0).
        q_rows = np.stack(
            [
                _make_q_row([0, 0, 0, 0], 1.0, 0.0),
                _make_q_row([0, 0, 0, 0], 1.0, 0.5),
                _make_q_row([1, 2, 3, 4], 0.25, -1.0),
                _make_q_row([5, 6, 7, 8], 0.5, 0.0),
            ],
            axis=0,
        )
        max_i64 = 2**63 - 1
        min_i64 = -(2**63)
        view = _FakeDynamicEmbeddingView(
            {
                0: [
                    _make_arrow_batch(
                        ["ebc.embedding_bags.dyn_q"] * 4,
                        [10, 30, 40, 50],
                        q_rows,
                        scores=[123, max_i64, min_i64, None],
                    )
                ]
            },
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
            additional_fields={"score": "INT64"},
        )
        with (
            mock.patch.object(
                fsview_dump_util, "_open_feature_view", return_value=(view, "score")
            ),
            mock.patch(
                "tzrec.utils.fsview_dump_util.time.time_ns", return_value=2_000_000_000
            ),
        ):
            payload = dump_fsview(config_path, model_dir)

        assert payload is not None
        version_dir = os.path.join(
            model_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, payload["version"]
        )
        merged = _collect_dynamic_entries(version_dir)["ebc.embedding_bags.dyn_q"]
        by_key = {
            int(k): (v, int(s))
            for k, v, s in zip(merged["keys"], merged["values"], merged["scores"])
        }
        # Exact bit-level preservation of extreme int64 scores (no float64 rounding).
        self.assertEqual(set(by_key.keys()), {20, 30, 40, 50})
        self.assertEqual(by_key[20][1], 22)
        self.assertEqual(by_key[30][1], max_i64)
        self.assertEqual(by_key[40][1], min_i64)
        self.assertEqual(by_key[50][1], 0)
        np.testing.assert_array_equal(by_key[30][0], q_rows[1])

        with open(os.path.join(version_dir, "sparse_embedding.json")) as f:
            meta = json.load(f)["ebc.embedding_bags.dyn_q"]
        self.assertEqual(meta["shape"], [4, 4])
        self.assertEqual(meta["storage_shape"], [4, 8])
        self.assertEqual(meta["memory"], 32)
        self.assertEqual(meta["row_bytes"], 8)

    def test_legacy_view_without_score_and_retention(self) -> None:
        model_dir = os.path.join(self.test_dir, "model_legacy")
        config_path = os.path.join(self.test_dir, "pipeline.config")
        _create_fp32_baseline(model_dir)
        _write_pipeline_config(config_path)

        server_ts_iter = iter([1000, 2000, 3000])
        view = _FakeDynamicEmbeddingView(
            {
                0: [
                    _make_arrow_batch(
                        ["ebc.embedding_bags.dyn_a"],
                        [77],
                        np.array([[7.0, 7.0, 7.0, 7.0]], np.float32),
                    )
                ]
            },
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
            additional_fields={},
        )
        orig_iter = view.iterate_features

        def _seq_iterate(ts: int, *args: Any, **kwargs: Any) -> _FakeEKKVStream:
            if (
                ts > 0
                and kwargs.get("shard_id") is None
                and kwargs.get("end_ts") is None
            ):
                return _FakeEKKVStream([], next(server_ts_iter))
            return orig_iter(ts, *args, **kwargs)

        view.iterate_features = _seq_iterate  # type: ignore[method-assign]
        with mock.patch.object(
            fsview_dump_util, "_open_feature_view", return_value=(view, None)
        ):
            p1 = dump_fsview(config_path, model_dir, keep_versions=2)
            p2 = dump_fsview(config_path, model_dir, keep_versions=2)
            p3 = dump_fsview(config_path, model_dir, keep_versions=2)

        assert p1 is not None and p2 is not None and p3 is not None
        self.assertLess(p1["version"], p2["version"])
        self.assertLess(p2["version"], p3["version"])
        self.assertFalse(p3["has_score"])
        self.assertEqual(
            view.calls[0]["output_fields"],
            ["embedding_name", "key_id", "embedding"],
        )

        versions_root = os.path.join(model_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR)
        remaining = sorted(os.listdir(versions_root))
        self.assertEqual(remaining, [p2["version"], p3["version"]])

        merged = _collect_dynamic_entries(os.path.join(versions_root, p3["version"]))
        scores_by_key = {
            int(k): int(s)
            for k, s in zip(
                merged["ebc.embedding_bags.dyn_a"]["keys"],
                merged["ebc.embedding_bags.dyn_a"]["scores"],
            )
        }
        # Baseline scores preserved; newly pulled key outranks max baseline score (50).
        self.assertEqual(scores_by_key[1], 10)
        self.assertEqual(scores_by_key[77], 51)

    def test_fp16_baseline_server_clock_skew_and_incomplete_retention(self) -> None:
        model_dir = os.path.join(self.test_dir, "model_fp16")
        sparse_dir = os.path.join(model_dir, "sparse")
        os.makedirs(sparse_dir, exist_ok=True)
        config_path = os.path.join(self.test_dir, "pipeline.config")
        _write_pipeline_config(config_path)

        npz_util.savez_streaming(
            os.path.join(sparse_dir, "sparse_embeddings-00-of-01.npz"),
            {
                "ebc.embedding_bags.stat_fp16": np.array(
                    [[1.0, 2.0], [3.0, 4.0]], dtype=np.float16
                )
            },
        )
        npz_util.savez_streaming(
            os.path.join(sparse_dir, "sparse_dynamic_embedding-00-of-01.npz"),
            {
                "ebc.embedding_bags.dyn_fp16.keys": np.array([10, 20], dtype=np.int64),
                "ebc.embedding_bags.dyn_fp16.values": np.array(
                    [[1.5, 2.5], [3.5, 4.5]], dtype=np.float16
                ),
                "ebc.embedding_bags.dyn_fp16.scores": np.array([5, 8], dtype=np.int64),
            },
        )
        emb_meta = {
            "ebc.embedding_bags.stat_fp16": {
                "feat_name_impl": ["sf__ebc"],
                "dense": False,
                "is_dynamic": False,
                "dimension": 2,
                "dtype": "float16",
                "memory": 8,
                "shape": [2, 2],
            },
            "ebc.embedding_bags.dyn_fp16": {
                "feat_name_impl": ["df__ebc"],
                "dense": False,
                "is_dynamic": True,
                "dimension": 2,
                "dtype": "float16",
                "memory": 8,
                "shape": [2, 2],
                "key_dtype": "int64",
                "score_dtype": "int64",
                "key_name": "ebc.embedding_bags.dyn_fp16.keys",
                "value_name": "ebc.embedding_bags.dyn_fp16.values",
                "score_name": "ebc.embedding_bags.dyn_fp16.scores",
            },
        }
        for name in ("sparse_embedding.json", "sparse_embeddings-00-of-01.json"):
            with open(os.path.join(sparse_dir, name), "w") as f:
                json.dump(emb_meta, f)
        with open(os.path.join(sparse_dir, "sparse_features.json"), "w") as f:
            json.dump(
                {
                    "sf__ebc": {"embedding_name": "ebc.embedding_bags.stat_fp16"},
                    "df__ebc": {"embedding_name": "ebc.embedding_bags.dyn_fp16"},
                },
                f,
            )

        # Subnormal FP32 (1e-8) underflows to 0.0 in FP16, yet must NOT be treated
        # as a deletion tombstone; key 10 ([0.0, 0.0] in FP32) IS a tombstone.
        shards = {
            0: [
                _make_arrow_batch(
                    [
                        "ebc.embedding_bags.stat_fp16",
                        "ebc.embedding_bags.dyn_fp16",
                        "ebc.embedding_bags.dyn_fp16",
                    ],
                    [1, 10, 30],
                    np.array(
                        [[6.5, 7.5], [0.0, 0.0], [1e-8, 0.0]],
                        dtype=np.float32,
                    ),
                )
            ]
        }
        # Client clock is 45s AHEAD of FeatureDB server clock (100_000 ms).
        view = _FakeDynamicEmbeddingView(shards, server_now_ms=100_000)
        with (
            mock.patch.object(
                fsview_dump_util, "_open_feature_view", return_value=(view, None)
            ),
            mock.patch(
                "tzrec.utils.fsview_dump_util.time.time_ns",
                return_value=145_000_000_000,
            ),
        ):
            p1 = dump_fsview(config_path, model_dir, keep_versions=1)

        assert p1 is not None
        self.assertEqual(p1["end_ts"], 100_000)
        v1_dir = os.path.join(
            model_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, p1["version"]
        )
        with np.load(os.path.join(v1_dir, "sparse_embeddings-00-of-01.npz")) as st:
            arr = st["ebc.embedding_bags.stat_fp16"]
            self.assertEqual(arr.dtype, np.float16)
            np.testing.assert_allclose(arr[1], [6.5, 7.5])
        merged = _collect_dynamic_entries(v1_dir)["ebc.embedding_bags.dyn_fp16"]
        self.assertEqual(merged["values"].dtype, np.float16)
        self.assertEqual(set(merged["keys"].tolist()), {20, 30})
        with open(os.path.join(v1_dir, "sparse_embedding.json")) as f:
            dmeta = json.load(f)["ebc.embedding_bags.dyn_fp16"]
        self.assertEqual(dmeta["memory"], 2 * 4)

        # Plant incomplete directories (one actively written, one truly stale) plus
        # fresh/stale/own-PID temp files; pruning must keep READY v1, active dir,
        # fresh temps, and own-PID temps, while dropping stale artifacts.
        versions_root = os.path.join(model_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR)
        active_incomplete = os.path.join(versions_root, "20990101000001")
        stale_incomplete = os.path.join(versions_root, "20990101000002")
        for dpath in (active_incomplete, stale_incomplete):
            os.makedirs(dpath, exist_ok=True)
        with open(os.path.join(active_incomplete, "inflight.npz"), "w") as f:
            f.write("writing")
        os.utime(active_incomplete, (1_000_000, 1_000_000))
        os.utime(stale_incomplete, (1_000_000, 1_000_000))
        fresh_tmp = os.path.join(versions_root, "inflight.part.123")
        stale_tmp = os.path.join(versions_root, "old.tmp.99999999")
        own_tmp = os.path.join(versions_root, f"own.tmp.{os.getpid()}")
        for path in (fresh_tmp, stale_tmp, own_tmp):
            with open(path, "w") as f:
                f.write("tmp")
        os.utime(stale_tmp, (1_000_000, 1_000_000))
        os.utime(own_tmp, (1_000_000, 1_000_000))
        fsview_dump_util._prune_old_versions(
            os.path.join(model_dir, SPARSE_FS_DUMP_DIR),
            versions_root,
            keep_versions=1,
            active_version="other_version",
            stale_incomplete_secs=3600,
        )
        self.assertTrue(os.path.isdir(v1_dir))
        self.assertTrue(os.path.isdir(active_incomplete))
        self.assertFalse(os.path.exists(stale_incomplete))
        self.assertTrue(os.path.exists(fresh_tmp))
        self.assertTrue(os.path.exists(own_tmp))
        self.assertFalse(os.path.exists(stale_tmp))

    @parameterized.expand(
        [
            ("bad_next_ts", {"next_ts_override": 999}, "next_ts"),
            ("unknown_pk", {"pk": "unknown.table"}, "unknown table"),
            ("reserved_key", {"sk": -1}, "reserved key"),
            ("nan_value", {"val": float("nan")}, "NaN or Inf"),
        ],
        name_func=parameterized_name_func,
    )
    def test_fail_closed_does_not_publish_current_json(
        self, _name: str, case_cfg: Dict[str, Any], err_regex: str
    ) -> None:
        model_dir = os.path.join(self.test_dir, "model_fail")
        config_path = os.path.join(self.test_dir, "pipeline.config")
        _create_fp32_baseline(model_dir)
        _write_pipeline_config(config_path)

        val = case_cfg.get("val", 1.0)
        batch = _make_arrow_batch(
            [case_cfg.get("pk", "ebc.embedding_bags.dyn_a")],
            [case_cfg.get("sk", 10)],
            np.array([[val, 1.0, 1.0, 1.0]], dtype=np.float32),
        )
        view = _FakeDynamicEmbeddingView(
            {0: [batch]},
            next_ts_override=case_cfg.get("next_ts_override"),
        )
        with (
            mock.patch.object(
                fsview_dump_util, "_open_feature_view", return_value=(view, None)
            ),
            mock.patch(
                "tzrec.utils.fsview_dump_util.time.time_ns", return_value=5_000_000_000
            ),
            self.assertRaisesRegex(Exception, err_regex),
        ):
            dump_fsview(config_path, model_dir)

        self.assertFalse(
            os.path.exists(os.path.join(model_dir, SPARSE_FS_DUMP_DIR, CURRENT_JSON))
        )

    def test_multi_rank_gloo_dump(self) -> None:
        model_dir = os.path.join(self.test_dir, "model_dist")
        config_path = os.path.join(self.test_dir, "pipeline.config")
        _create_fp32_baseline(model_dir)
        _write_pipeline_config(config_path)

        port = _find_free_port()
        torch.multiprocessing.spawn(
            _run_distributed_worker,
            args=(2, port, config_path, model_dir),
            nprocs=2,
            join=True,
        )

        dump_root = os.path.join(model_dir, SPARSE_FS_DUMP_DIR)
        with open(os.path.join(dump_root, CURRENT_JSON)) as f:
            current = json.load(f)
        self.assertEqual(current["end_ts"], 5000)
        version_dir = os.path.join(dump_root, VERSIONS_DIR, current["version"])
        self.assertTrue(os.path.isfile(os.path.join(version_dir, READY_FILE)))

        with np.load(os.path.join(version_dir, "sparse_embeddings-00-of-01.npz")) as st:
            stat = st["ebc.embedding_bags.stat_tbl"]
            np.testing.assert_allclose(stat[1], [9.0, 9.0, 9.0, 9.0])
            np.testing.assert_allclose(stat[2], [7.0, 7.0, 7.0, 7.0])
            np.testing.assert_allclose(stat[3], [0.0, 0.0, 0.0, 0.0])

        merged = _collect_dynamic_entries(version_dir)
        dyn_a = {
            int(k): int(s)
            for k, s in zip(
                merged["ebc.embedding_bags.dyn_a"]["keys"],
                merged["ebc.embedding_bags.dyn_a"]["scores"],
            )
        }
        # key 4 tombstoned on rank 1 -> dropped from baseline; key 9 added.
        self.assertEqual(set(dyn_a.keys()), {1, 2, 3, 5, 9})
        self.assertEqual(dyn_a[2], 220)
        self.assertEqual(dyn_a[9], 990)

    def test_oss_uri_staging_and_remote_publish(self) -> None:
        remote_backing = os.path.join(self.test_dir, "fake_oss_bucket", "exp_model")
        _create_fp32_baseline(remote_backing)
        remote_cfg_dir = os.path.join(self.test_dir, "fake_oss_cfg")
        os.makedirs(remote_cfg_dir, exist_ok=True)
        local_cfg = os.path.join(remote_cfg_dir, "pipeline.config")
        _write_pipeline_config(local_cfg)

        class _LocalBackedRemoteFS:
            def _map(self, uri: str) -> str:
                assert uri.startswith("oss://test-bucket/")
                rel = uri[len("oss://test-bucket/") :]
                return os.path.join(self.root, rel)

            def __init__(self, root: str) -> None:
                self.root = root

            def exists(self, uri: str) -> bool:
                return os.path.exists(self._map(uri))

            def ls(self, uri: str, detail: bool = False) -> List[str]:
                p = self._map(uri)
                return [f"{uri.rstrip('/')}/{name}" for name in sorted(os.listdir(p))]

            def makedirs(self, uri: str, exist_ok: bool = False) -> None:
                os.makedirs(self._map(uri), exist_ok=exist_ok)

            def open(self, uri: str, mode: str = "rb") -> Any:
                p = self._map(uri)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                return open(p, mode)

            def rm(self, uri: str, recursive: bool = False) -> None:
                p = self._map(uri)
                if recursive and os.path.isdir(p):
                    shutil.rmtree(p)
                else:
                    os.remove(p)

        fake_fs = _LocalBackedRemoteFS(self.test_dir)

        def _fake_url_to_fs(path: str) -> Any:
            if isinstance(path, str) and path.startswith("oss://"):
                return fake_fs, path
            return None, path

        view = _FakeDynamicEmbeddingView(
            {
                0: [
                    _make_arrow_batch(
                        ["ebc.embedding_bags.dyn_a"],
                        [88],
                        np.array([[8.0, 8.0, 8.0, 8.0]], dtype=np.float32),
                        scores=[880],
                    )
                ]
            },
            additional_fields={"score": "INT64"},
            server_now_ms=777_000,
        )
        with (
            mock.patch.object(
                fsview_dump_util.filesystem_util,
                "url_to_fs",
                side_effect=_fake_url_to_fs,
            ),
            mock.patch.object(
                fsview_dump_util, "_open_feature_view", return_value=(view, "score")
            ),
        ):
            payload = dump_fsview(
                "oss://test-bucket/fake_oss_cfg/pipeline.config",
                "oss://test-bucket/fake_oss_bucket/exp_model",
                keep_versions=1,
            )

        assert payload is not None
        self.assertEqual(payload["end_ts"], 777_000)
        remote_ver_dir = os.path.join(
            remote_backing, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, payload["version"]
        )
        self.assertTrue(os.path.isfile(os.path.join(remote_ver_dir, READY_FILE)))
        with open(os.path.join(remote_backing, SPARSE_FS_DUMP_DIR, CURRENT_JSON)) as f:
            self.assertEqual(json.load(f)["version"], payload["version"])

        # A second oss:// dump allocates a strictly newer version and prunes the first.
        view2 = _FakeDynamicEmbeddingView(
            {
                0: [
                    _make_arrow_batch(
                        ["ebc.embedding_bags.dyn_a"],
                        [89],
                        np.array([[9.0, 9.0, 9.0, 9.0]], dtype=np.float32),
                        scores=[890],
                    )
                ]
            },
            additional_fields={"score": "INT64"},
            server_now_ms=778_000,
        )
        with (
            mock.patch.object(
                fsview_dump_util.filesystem_util,
                "url_to_fs",
                side_effect=_fake_url_to_fs,
            ),
            mock.patch.object(
                fsview_dump_util, "_open_feature_view", return_value=(view2, "score")
            ),
        ):
            payload2 = dump_fsview(
                "oss://test-bucket/fake_oss_cfg/pipeline.config",
                "oss://test-bucket/fake_oss_bucket/exp_model",
                keep_versions=1,
            )
        assert payload2 is not None
        self.assertGreater(payload2["version"], payload["version"])
        self.assertFalse(os.path.exists(remote_ver_dir))
        remote_ver_dir2 = os.path.join(
            remote_backing, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, payload2["version"]
        )
        self.assertTrue(os.path.isfile(os.path.join(remote_ver_dir2, READY_FILE)))

        # Multi-node remote URI model_dir must be rejected upfront.
        with (
            mock.patch.object(
                fsview_dump_util.filesystem_util,
                "url_to_fs",
                side_effect=_fake_url_to_fs,
            ),
            mock.patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "1"}),
            self.assertRaisesRegex(ValueError, "Multi-node dump_fsview"),
        ):
            with fsview_dump_util._resolve_working_model_dir(
                "oss://test-bucket/fake_oss_bucket/exp_model",
                rank=0,
                world_size=2,
                keep_versions=1,
            ):
                pass

    def _write_full_model_pipeline_config(
        self,
        path: str,
        quant_type: int = train_pb2.DELTA_EMBEDDING_QUANT_NONE,
    ) -> None:
        from google.protobuf import text_format

        cfg_text = """
        train_input_path: "dummy"
        eval_input_path: "dummy"
        data_config {
            batch_size: 4
            dataset_type: ParquetDataset
            fg_mode: FG_NORMAL
            label_fields: "clk"
        }
        train_config {
            sparse_optimizer {
                adam_optimizer { lr: 0.001 }
                constant_learning_rate {}
            }
            dense_optimizer {
                adam_optimizer { lr: 0.001 }
                constant_learning_rate {}
            }
            num_epochs: 1
            delta_embedding_dump_config {
                paired_dump_interval_steps: 100
                feature_store_config {
                    region: "cn-test"
                    project_name: "proj_test"
                    feature_view_name: "fv_test"
                    version: "ol_full_v1"
                    max_workers: 2
                }
            }
        }
        feature_configs {
            id_feature {
                feature_name: "user_stat"
                expression: "user:user_stat"
                embedding_name: "stat_tbl"
                num_buckets: 4
                embedding_dim: 4
                pooling: "sum"
            }
        }
        feature_configs {
            id_feature {
                feature_name: "item_dyn"
                expression: "item:item_dyn"
                embedding_name: "dyn_a"
                embedding_dim: 4
                pooling: "mean"
                weighted: true
                use_weight: true
                dynamicemb {
                    max_capacity: 1024
                }
            }
        }
        feature_configs {
            sequence_feature {
                sequence_name: "click_seq"
                sequence_length: 5
                sequence_delim: ";"
                features {
                    id_feature {
                        feature_name: "seq_cat"
                        expression: "user:seq_cat"
                        embedding_name: "dyn_seq"
                        embedding_dim: 2
                        dynamicemb {
                            max_capacity: 1024
                        }
                    }
                }
            }
        }
        model_config {
            feature_groups {
                group_name: "all"
                feature_names: "user_stat"
                feature_names: "item_dyn"
                group_type: DEEP
                sequence_groups {
                    group_name: "seq"
                    feature_names: "click_seq__seq_cat"
                }
                sequence_encoders {
                    pooling_encoder { input: "seq" }
                }
            }
            multi_tower {
                towers {
                    input: "all"
                    mlp { hidden_units: [8] }
                }
                final { hidden_units: [4] }
            }
            metrics { auc {} }
            losses { binary_cross_entropy {} }
        }
        """
        cfg = pipeline_pb2.EasyRecConfig()
        text_format.Parse(cfg_text, cfg)
        cfg.model_dir = os.path.dirname(path)
        cfg.train_config.delta_embedding_dump_config.quant_type = quant_type
        config_util.save_message(cfg, path)

    def test_direct_dump_without_baseline_sparse_dir_and_evicted_keys(self) -> None:
        model_dir = os.path.join(self.test_dir, "model_no_sparse")
        os.makedirs(model_dir, exist_ok=True)
        config_path = os.path.join(self.test_dir, "pipeline_full.config")
        self._write_full_model_pipeline_config(config_path)

        # Exported model_dir has model_acc.json & dense_meta.json, NO sparse/ dir!
        with open(os.path.join(model_dir, "model_acc.json"), "w") as f:
            json.dump(
                {"SPARSE_INT64": "1", "INPUT_TILE": "3", "DISTRIBUTED_EMBEDDING": "1"},
                f,
            )
        with open(os.path.join(model_dir, "dense_meta.json"), "w") as f:
            json.dump(
                {
                    "all__ebc": ["item_dyn__ebc"],
                    "all__ebc_user": ["user_stat__ebc"],
                    "seq.sequence__ec": ["click_seq__seq_cat__ec"],
                },
                f,
            )
        self.assertFalse(os.path.exists(os.path.join(model_dir, "sparse")))

        stat_fqn = (
            "model.embedding_group.emb_impls.__BASE__.ebc.embedding_bags.stat_tbl"
        )
        dyn_a_fqn = "model.embedding_group.emb_impls.__BASE__.ebc.embedding_bags.dyn_a"
        dyn_seq_fqn = (
            "model.embedding_group.seq_emb_impls.__BASE__.ec_dict.2.embeddings.dyn_seq"
        )

        shards = {
            0: [
                # Initial full upload + updates + eviction tombstones:
                # - key 1: untouched ([1,1,1,1], score=10)
                # - key 2: updated ([2,2,2,2] -> [22,22,22,22], score=220)
                # - key 3: inserted ([3,3,3,3]) then evicted ([0,0,0,0]) -> DROPPED
                _make_arrow_batch(
                    [stat_fqn, dyn_a_fqn, dyn_a_fqn, dyn_a_fqn],
                    [1, 1, 2, 3],
                    np.array(
                        [
                            [11.0, 11.0, 11.0, 11.0],
                            [1.0, 1.0, 1.0, 1.0],
                            [2.0, 2.0, 2.0, 2.0],
                            [3.0, 3.0, 3.0, 3.0],
                        ],
                        dtype=np.float32,
                    ),
                    scores=[None, 10, 20, 30],
                ),
                _make_arrow_batch(
                    [dyn_a_fqn, dyn_a_fqn],
                    [2, 3],
                    np.array(
                        [[22.0, 22.0, 22.0, 22.0], [0.0, 0.0, 0.0, 0.0]],
                        dtype=np.float32,
                    ),
                    scores=[220, 0],
                ),
            ],
            1: [
                # - key 4: inserted -> evicted (tombstone) -> re-inserted -> KEPT
                # - dyn_seq key 99: inserted -> evicted -> table has 0 surviving keys!
                # - stat_tbl key 3: all-zero static row -> KEPT as 0.0
                _make_arrow_batch(
                    [dyn_a_fqn, dyn_a_fqn, dyn_a_fqn],
                    [4, 4, 4],
                    np.array(
                        [
                            [4.0, 4.0, 4.0, 4.0],
                            [0.0, 0.0, 0.0, 0.0],
                            [44.0, 44.0, 44.0, 44.0],
                        ],
                        dtype=np.float32,
                    ),
                    scores=[40, 0, 440],
                ),
                _make_arrow_batch(
                    [dyn_seq_fqn, dyn_seq_fqn],
                    [99, 99],
                    np.array([[9.0, 9.0], [0.0, 0.0]], dtype=np.float32),
                    scores=[90, 0],
                ),
                _make_arrow_batch(
                    [stat_fqn],
                    [3],
                    np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                    scores=[None],
                ),
            ],
        }
        view = _FakeDynamicEmbeddingView(
            shards,
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
            additional_fields={"score": "INT64"},
            server_now_ms=888_000,
        )
        with mock.patch.object(
            fsview_dump_util, "_open_feature_view", return_value=(view, "score")
        ):
            payload = dump_fsview(config_path, model_dir)

        assert payload is not None
        self.assertEqual(payload["end_ts"], 888_000)
        vdir = os.path.join(
            model_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, payload["version"]
        )
        with open(os.path.join(vdir, META_JSON)) as f:
            dmeta = json.load(f)
        self.assertFalse(dmeta["has_baseline_sparse"])
        self.assertEqual(dmeta["num_dynamic_parts"], 2)

        with open(os.path.join(vdir, "sparse_embedding.json")) as f:
            emb_meta = json.load(f)
        with open(os.path.join(vdir, "sparse_features.json")) as f:
            feat_meta = json.load(f)

        self.assertEqual(
            feat_meta["item_dyn__ebc"],
            {"embedding_name": dyn_a_fqn, "pooling": "MEAN", "use_weight": True},
        )
        self.assertEqual(
            feat_meta["user_stat__ebc"],
            {"embedding_name": stat_fqn, "pooling": "SUM", "use_weight": False},
        )
        self.assertEqual(
            feat_meta["click_seq__seq_cat__ec"],
            {"embedding_name": dyn_seq_fqn, "pooling": "NONE", "use_weight": False},
        )
        self.assertEqual(emb_meta[dyn_a_fqn]["shape"], [3, 4])
        self.assertEqual(emb_meta[dyn_a_fqn]["memory"], 3 * 16)
        self.assertEqual(emb_meta[dyn_seq_fqn]["shape"], [0, 2])
        self.assertEqual(emb_meta[dyn_seq_fqn]["memory"], 0)

        merged_dyn = _collect_dynamic_entries(vdir)
        dyn_a_rows = {
            int(k): (v, int(s))
            for k, v, s in zip(
                merged_dyn[dyn_a_fqn]["keys"],
                merged_dyn[dyn_a_fqn]["values"],
                merged_dyn[dyn_a_fqn]["scores"],
            )
        }
        # Key 3 (evicted) must be absent; key 4 (evicted then re-inserted) kept!
        self.assertEqual(set(dyn_a_rows.keys()), {1, 2, 4})
        np.testing.assert_allclose(dyn_a_rows[2][0], [22.0, 22.0, 22.0, 22.0])
        self.assertEqual(dyn_a_rows[2][1], 220)
        np.testing.assert_allclose(dyn_a_rows[4][0], [44.0, 44.0, 44.0, 44.0])
        self.assertEqual(dyn_a_rows[4][1], 440)
        self.assertEqual(len(merged_dyn[dyn_seq_fqn]["keys"]), 0)

        with np.load(os.path.join(vdir, "sparse_embeddings-00-of-01.npz")) as st:
            stat = st[stat_fqn]
            expected_stat = np.zeros((4, 4), dtype=np.float32)
            expected_stat[1] = 11.0
            np.testing.assert_allclose(stat, expected_stat)

    def test_direct_dump_quantized_oss_no_sparse_and_corrupt_partial_guard(
        self,
    ) -> None:
        remote_backing = os.path.join(
            self.test_dir, "fake_oss_q", "exp_model_no_sparse"
        )
        os.makedirs(remote_backing, exist_ok=True)
        with open(os.path.join(remote_backing, "model_acc.json"), "w") as f:
            json.dump(
                {
                    "SPARSE_INT64": "1",
                    "INPUT_TILE": "3",
                    "DISTRIBUTED_EMBEDDING": "1",
                    "DIST_QUANT": "INT8",
                },
                f,
            )
        cfg_path = os.path.join(self.test_dir, "pipeline_q_full.config")
        self._write_full_model_pipeline_config(
            cfg_path, quant_type=train_pb2.DELTA_EMBEDDING_QUANT_INT8
        )

        class _LocalBackedRemoteFS:
            def _map(self, uri: str) -> str:
                assert uri.startswith("oss://q-bucket/")
                return os.path.join(self.root, uri[len("oss://q-bucket/") :])

            def __init__(self, root: str) -> None:
                self.root = root

            def exists(self, uri: str) -> bool:
                return os.path.exists(self._map(uri))

            def ls(self, uri: str, detail: bool = False) -> List[str]:
                p = self._map(uri)
                return [f"{uri.rstrip('/')}/{name}" for name in sorted(os.listdir(p))]

            def makedirs(self, uri: str, exist_ok: bool = False) -> None:
                os.makedirs(self._map(uri), exist_ok=exist_ok)

            def open(self, uri: str, mode: str = "rb") -> Any:
                p = self._map(uri)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                return open(p, mode)

            def rm(self, uri: str, recursive: bool = False) -> None:
                p = self._map(uri)
                if recursive and os.path.isdir(p):
                    shutil.rmtree(p)
                else:
                    os.remove(p)

        fake_fs = _LocalBackedRemoteFS(self.test_dir)

        def _fake_url_to_fs(path: str) -> Any:
            if isinstance(path, str) and path.startswith("oss://"):
                return fake_fs, path
            return None, path

        def _make_q_row(codes: List[int], scale: float, offset: float) -> np.ndarray:
            dim = len(codes)
            arr = np.empty(dim + 4, dtype=np.uint8)
            arr[:dim] = np.array(codes, dtype=np.uint8)
            arr[dim : dim + 2] = np.array([scale], dtype=np.float16).view(np.uint8)
            arr[dim + 2 : dim + 4] = np.array([offset], dtype=np.float16).view(np.uint8)
            return arr

        dyn_a_fqn = "model.embedding_group.emb_impls.__BASE__.ebc.embedding_bags.dyn_a"
        # key 10 inserted then quantized-tombstoned -> evicted!
        # key 20 codes=0, offset=0.25 -> live!
        q_rows = np.stack(
            [
                _make_q_row([1, 2, 3, 4], 0.5, -1.0),
                _make_q_row([0, 0, 0, 0], 1.0, 0.0),
                _make_q_row([0, 0, 0, 0], 1.0, 0.25),
            ],
            axis=0,
        )
        view = _FakeDynamicEmbeddingView(
            {0: [_make_arrow_batch([dyn_a_fqn] * 3, [10, 10, 20], q_rows)]},
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
            additional_fields={},
            server_now_ms=999_000,
        )
        with (
            mock.patch.object(
                fsview_dump_util.filesystem_util,
                "url_to_fs",
                side_effect=_fake_url_to_fs,
            ),
            mock.patch.object(
                fsview_dump_util, "_open_feature_view", return_value=(view, None)
            ),
        ):
            payload = dump_fsview(
                cfg_path,
                "oss://q-bucket/fake_oss_q/exp_model_no_sparse",
            )

        assert payload is not None
        remote_vdir = os.path.join(
            remote_backing, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, payload["version"]
        )
        merged = _collect_dynamic_entries(remote_vdir)[dyn_a_fqn]
        self.assertEqual(merged["keys"].tolist(), [20])
        self.assertEqual(merged["scores"].tolist(), [1])
        np.testing.assert_array_equal(merged["values"][0], q_rows[2])
        with open(os.path.join(remote_vdir, "sparse_embedding.json")) as f:
            q_meta = json.load(f)[dyn_a_fqn]
        self.assertEqual(q_meta["shape"], [1, 4])
        self.assertEqual(q_meta["storage_shape"], [1, 8])
        self.assertEqual(q_meta["memory"], 8)

        # Partial/corrupt baseline (static NPZ exists, dynamic NPZ missing) must fail!
        corrupt_dir = os.path.join(self.test_dir, "model_corrupt_partial")
        _create_fp32_baseline(corrupt_dir)
        for name in os.listdir(os.path.join(corrupt_dir, "sparse")):
            if name.startswith("sparse_dynamic_embedding-"):
                os.remove(os.path.join(corrupt_dir, "sparse", name))
        plain_cfg = os.path.join(self.test_dir, "pipeline_plain.config")
        _write_pipeline_config(plain_cfg)
        with self.assertRaisesRegex(
            FileNotFoundError, "sparse_dynamic_embedding-\\*\\.npz"
        ):
            dump_fsview(plain_cfg, corrupt_dir)

    def test_fail_closed_preserves_existing_published_version_and_cleans_leftover(
        self,
    ) -> None:
        model_dir = os.path.join(self.test_dir, "model_fail_preserve")
        config_path = os.path.join(self.test_dir, "pipeline.config")
        _create_fp32_baseline(model_dir)
        _write_pipeline_config(config_path)

        good_view = _FakeDynamicEmbeddingView(
            {
                0: [
                    _make_arrow_batch(
                        ["ebc.embedding_bags.dyn_a"],
                        [10],
                        np.array([[10.0, 10.0, 10.0, 10.0]], dtype=np.float32),
                        scores=[100],
                    )
                ]
            },
            additional_fields={"score": "INT64"},
            server_now_ms=10_000,
        )
        with mock.patch.object(
            fsview_dump_util, "_open_feature_view", return_value=(good_view, "score")
        ):
            first = dump_fsview(config_path, model_dir)
        assert first is not None

        current_path = os.path.join(model_dir, SPARSE_FS_DUMP_DIR, CURRENT_JSON)
        versions_root = os.path.join(model_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR)
        with open(current_path, "rb") as f:
            prev_current_bytes = f.read()

        bad_view = _FakeDynamicEmbeddingView(
            {
                0: [
                    _make_arrow_batch(
                        ["ebc.embedding_bags.dyn_a"],
                        [11],
                        np.array([[float("nan"), 1.0, 1.0, 1.0]], dtype=np.float32),
                        scores=[101],
                    )
                ]
            },
            additional_fields={"score": "INT64"},
            server_now_ms=20_000,
        )
        with (
            mock.patch.object(
                fsview_dump_util, "_open_feature_view", return_value=(bad_view, "score")
            ),
            self.assertRaisesRegex(ValueError, "NaN or Inf"),
        ):
            dump_fsview(config_path, model_dir)

        with open(current_path, "rb") as f:
            self.assertEqual(f.read(), prev_current_bytes)
        self.assertEqual(os.listdir(versions_root), [first["version"]])

    def test_multi_chunk_compaction_and_static_streaming_merge(self) -> None:
        model_dir = os.path.join(self.test_dir, "model_multichunk")
        sparse_dir = os.path.join(model_dir, "sparse")
        os.makedirs(sparse_dir, exist_ok=True)
        config_path = os.path.join(self.test_dir, "pipeline.config")
        _write_pipeline_config(config_path)

        num_static = 90
        base_static = np.arange(num_static * 4, dtype=np.float32).reshape(num_static, 4)
        npz_util.savez_streaming(
            os.path.join(sparse_dir, "sparse_embeddings-00-of-01.npz"),
            {"ebc.embedding_bags.stat_tbl": base_static},
        )
        base_dyn_keys = np.arange(1, 121, dtype=np.int64)
        base_dyn_vals = np.repeat(base_dyn_keys[:, None].astype(np.float32), 4, axis=1)
        base_dyn_scores = base_dyn_keys * 10
        npz_util.savez_streaming(
            os.path.join(sparse_dir, "sparse_dynamic_embedding-00-of-01.npz"),
            {
                "ebc.embedding_bags.dyn_a.keys": base_dyn_keys,
                "ebc.embedding_bags.dyn_a.values": base_dyn_vals,
                "ebc.embedding_bags.dyn_a.scores": base_dyn_scores,
            },
        )
        emb_meta = {
            "ebc.embedding_bags.stat_tbl": {
                "feat_name_impl": ["sf__ebc"],
                "dense": False,
                "is_dynamic": False,
                "dimension": 4,
                "dtype": "float32",
                "memory": num_static * 16,
                "shape": [num_static, 4],
            },
            "ebc.embedding_bags.dyn_a": {
                "feat_name_impl": ["df__ebc"],
                "dense": False,
                "is_dynamic": True,
                "dimension": 4,
                "dtype": "float32",
                "memory": len(base_dyn_keys) * 16,
                "shape": [len(base_dyn_keys), 4],
                "key_dtype": "int64",
                "score_dtype": "int64",
                "key_name": "ebc.embedding_bags.dyn_a.keys",
                "value_name": "ebc.embedding_bags.dyn_a.values",
                "score_name": "ebc.embedding_bags.dyn_a.scores",
            },
        }
        for fname in ("sparse_embedding.json", "sparse_embeddings-00-of-01.json"):
            with open(os.path.join(sparse_dir, fname), "w") as f:
                json.dump(emb_meta, f)
        with open(os.path.join(sparse_dir, "sparse_features.json"), "w") as f:
            json.dump(
                {
                    "sf__ebc": {"embedding_name": "ebc.embedding_bags.stat_tbl"},
                    "df__ebc": {"embedding_name": "ebc.embedding_bags.dyn_a"},
                },
                f,
            )

        # Build interleaved multi-table updates spanning many 256-byte chunks:
        # - Static keys 0..89 step 3 updated twice (second write wins).
        # - Dynamic keys 1..40 overwritten twice, 41..70 tombstoned, 200..249 inserted.
        pks: List[str] = []
        sks: List[int] = []
        vals: List[List[float]] = []
        scores: List[Optional[int]] = []
        expected_static = base_static.copy()
        for k in range(0, num_static, 3):
            pks.append("ebc.embedding_bags.stat_tbl")
            sks.append(k)
            vals.append([float(k + 1000)] * 4)
            scores.append(None)
            pks.append("ebc.embedding_bags.stat_tbl")
            sks.append(k)
            vals.append([float(k + 2000)] * 4)
            scores.append(None)
            expected_static[k] = float(k + 2000)

        for k in range(1, 41):
            pks.append("ebc.embedding_bags.dyn_a")
            sks.append(k)
            vals.append([float(-k)] * 4)
            scores.append(k)
            pks.append("ebc.embedding_bags.dyn_a")
            sks.append(k)
            vals.append([float(k + 500)] * 4)
            scores.append(k + 5000)
        for k in range(41, 71):
            pks.append("ebc.embedding_bags.dyn_a")
            sks.append(k)
            vals.append([0.0, 0.0, 0.0, 0.0])
            scores.append(0)
        for k in range(200, 250):
            pks.append("ebc.embedding_bags.dyn_a")
            sks.append(k)
            vals.append([float(k)] * 4)
            scores.append(k * 2)

        batch = _make_arrow_batch(
            pks, sks, np.array(vals, dtype=np.float32), scores=scores
        )
        view = _FakeDynamicEmbeddingView(
            {0: [batch]},
            additional_fields={"score": "INT64"},
            server_now_ms=555_000,
        )
        with (
            mock.patch.object(fsview_dump_util, "_BYTES_PER_MIB", 256),
            mock.patch.object(
                fsview_dump_util, "_open_feature_view", return_value=(view, "score")
            ),
        ):
            payload = dump_fsview(config_path, model_dir, read_chunk_size_mb=1)

        assert payload is not None
        vdir = os.path.join(
            model_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, payload["version"]
        )
        with np.load(os.path.join(vdir, "sparse_embeddings-00-of-01.npz")) as st:
            np.testing.assert_allclose(
                st["ebc.embedding_bags.stat_tbl"], expected_static
            )

        merged = _collect_dynamic_entries(vdir)["ebc.embedding_bags.dyn_a"]
        rows = {
            int(k): (v, int(s))
            for k, v, s in zip(merged["keys"], merged["values"], merged["scores"])
        }
        expected_keys = set(range(1, 41)) | set(range(71, 121)) | set(range(200, 250))
        self.assertEqual(set(rows.keys()), expected_keys)
        for k in range(1, 41):
            np.testing.assert_allclose(rows[k][0], [float(k + 500)] * 4)
            self.assertEqual(rows[k][1], k + 5000)
        for k in range(71, 121):
            np.testing.assert_allclose(rows[k][0], [float(k)] * 4)
            self.assertEqual(rows[k][1], k * 10)
        for k in range(200, 250):
            np.testing.assert_allclose(rows[k][0], [float(k)] * 4)
            self.assertEqual(rows[k][1], k * 2)

    def test_resolve_server_end_ts_retry_echo_and_exhaustion(self) -> None:
        class _ProbeView:
            def __init__(
                self,
                responses: Sequence[Any],
                headers: Optional[Dict[str, str]] = None,
            ) -> None:
                self._responses = list(responses)
                self._headers = headers
                self.probe_ts_calls: List[int] = []

            def iterate_features(
                self, ts: int, version: str, output_fields: List[str]
            ) -> _FakeEKKVStream:
                self.probe_ts_calls.append(ts)
                resp = self._responses.pop(0)
                if isinstance(resp, Exception):
                    raise resp
                return _FakeEKKVStream(
                    [],
                    ts if resp == "echo" else int(resp),
                    headers=self._headers,
                )

        client_ns = 1_764_000_000_000_000_000
        # Echo on first probe, authoritative server timestamp on second probe.
        echo_then_ok = _ProbeView(["echo", 1_763_999_980_000])
        with mock.patch(
            "tzrec.utils.fsview_dump_util.time.time_ns", return_value=client_ns
        ):
            ts = fsview_dump_util._resolve_server_end_ts(
                echo_then_ok, "ol_v1", ["embedding_name", "key_id", "embedding"]
            )
        self.assertEqual(ts, 1_763_999_980_000)
        self.assertEqual(len(echo_then_ok.probe_ts_calls), 2)

        # Transient error on first probe, success on second probe.
        err_then_ok = _ProbeView([RuntimeError("transient"), 1_763_999_970_000])
        with mock.patch(
            "tzrec.utils.fsview_dump_util.time.time_ns", return_value=client_ns
        ):
            ts2 = fsview_dump_util._resolve_server_end_ts(
                err_then_ok, "ol_v1", ["embedding_name", "key_id", "embedding"]
            )
        self.assertEqual(ts2, 1_763_999_970_000)

        # All three probes echo probe_ts with HTTP Date header -> use server Date.
        echo_with_date = _ProbeView(
            ["echo", "echo", "echo"],
            headers={"Date": "Thu, 03 Dec 2026 09:07:23 GMT"},
        )
        with mock.patch(
            "tzrec.utils.fsview_dump_util.time.time_ns", return_value=client_ns
        ):
            ts3 = fsview_dump_util._resolve_server_end_ts(
                echo_with_date, "ol_v1", ["embedding_name", "key_id", "embedding"]
            )
        self.assertEqual(ts3, 1_796_288_843_000)

        # All three probes echo probe_ts without Date header -> fail closed.
        all_echo = _ProbeView(["echo", "echo", "echo"])
        with (
            mock.patch(
                "tzrec.utils.fsview_dump_util.time.time_ns", return_value=client_ns
            ),
            self.assertRaisesRegex(RuntimeError, "echoed probe_ts"),
        ):
            fsview_dump_util._resolve_server_end_ts(
                all_echo, "ol_v1", ["embedding_name", "key_id", "embedding"]
            )

    def test_input_validation_and_truncated_static_file_errors(self) -> None:
        model_dir = os.path.join(self.test_dir, "model_val_err")
        config_path = os.path.join(self.test_dir, "pipeline.config")
        _create_fp32_baseline(model_dir)
        _write_pipeline_config(config_path)

        cases = [
            (
                "static_out_of_range",
                _make_arrow_batch(
                    ["ebc.embedding_bags.stat_tbl"],
                    [99],
                    np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),
                ),
                "out-of-range key_id",
            ),
            (
                "null_pk",
                pa.RecordBatch.from_arrays(
                    [
                        pa.array([None], type=pa.string()),
                        pa.array([1], type=pa.int64()),
                        pa.array([[1.0, 2.0, 3.0, 4.0]], type=pa.list_(pa.float32())),
                    ],
                    names=["embedding_name", "key_id", "embedding"],
                ),
                "null primary_key",
            ),
            (
                "null_sk",
                pa.RecordBatch.from_arrays(
                    [
                        pa.array(["ebc.embedding_bags.dyn_a"], type=pa.string()),
                        pa.array([None], type=pa.int64()),
                        pa.array([[1.0, 2.0, 3.0, 4.0]], type=pa.list_(pa.float32())),
                    ],
                    names=["embedding_name", "key_id", "embedding"],
                ),
                "null sub_key",
            ),
            (
                "width_mismatch",
                _make_arrow_batch(
                    ["ebc.embedding_bags.dyn_a"],
                    [10],
                    np.array([[1.0, 2.0]], dtype=np.float32),
                ),
                "width mismatch",
            ),
        ]
        for case_name, batch, err_regex in cases:
            with self.subTest(case=case_name):
                view = _FakeDynamicEmbeddingView({0: [batch]}, server_now_ms=5000)
                with (
                    mock.patch.object(
                        fsview_dump_util,
                        "_open_feature_view",
                        return_value=(view, None),
                    ),
                    self.assertRaisesRegex(ValueError, err_regex),
                ):
                    dump_fsview(config_path, model_dir)

        # Truncated raw static values spill file must raise naming the file path.
        shard_dir = os.path.join(self.test_dir, "trunc_static")
        os.makedirs(shard_dir, exist_ok=True)
        np.array([0, 1], dtype=np.int64).tofile(os.path.join(shard_dir, "0.keys"))
        val_path = os.path.join(shard_dir, "0.values")
        with open(val_path, "wb") as f:
            f.write(b"\x00" * 10)
        spec = fsview_dump_util._TableSpec(
            index=0,
            name="ebc.embedding_bags.stat_tbl",
            is_dynamic=False,
            dimension=4,
            row_cols=4,
            row_bytes=16,
            storage_dtype=np.dtype(np.float32),
            num_embeddings=4,
            key_name="",
            value_name="",
            score_name="",
            default_value_name="",
            quantized=False,
        )
        with self.assertRaisesRegex(ValueError, "0\\.values"):
            fsview_dump_util._read_static_shard_updates(shard_dir, spec, chunk_rows=1)

    def test_direct_dump_without_dynamicemb_installed(self) -> None:
        from tzrec.utils import dynamicemb_util

        model_dir = os.path.join(self.test_dir, "model_cpu_no_dynemb")
        os.makedirs(model_dir, exist_ok=True)
        config_path = os.path.join(self.test_dir, "pipeline_cpu.config")
        self._write_full_model_pipeline_config(config_path)

        dyn_a_fqn = "model.embedding_group.emb_impls.__BASE__.ebc.embedding_bags.dyn_a"
        view = _FakeDynamicEmbeddingView(
            {
                0: [
                    _make_arrow_batch(
                        [dyn_a_fqn],
                        [7],
                        np.array([[7.0, 7.0, 7.0, 7.0]], dtype=np.float32),
                        scores=[70],
                    )
                ]
            },
            additional_fields={"score": "INT64"},
            server_now_ms=123_000,
        )
        with (
            mock.patch.object(dynamicemb_util, "has_dynamicemb", False),
            mock.patch.object(
                fsview_dump_util, "_open_feature_view", return_value=(view, "score")
            ),
        ):
            payload = dump_fsview(config_path, model_dir)
        assert payload is not None
        vdir = os.path.join(
            model_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, payload["version"]
        )
        merged = _collect_dynamic_entries(vdir)[dyn_a_fqn]
        self.assertEqual(merged["keys"].tolist(), [7])
        self.assertEqual(merged["scores"].tolist(), [70])

    def test_resolve_score_field(self) -> None:
        self.assertIsNone(fsview_dump_util._resolve_score_field({}, "test_fv"))
        self.assertIsNone(
            fsview_dump_util._resolve_score_field({"other": "STRING"}, "test_fv")
        )
        self.assertEqual(
            fsview_dump_util._resolve_score_field({"score": "INT64"}, "test_fv"),
            "score",
        )
        self.assertEqual(
            fsview_dump_util._resolve_score_field({"scores": "INT64"}, "test_fv"),
            "scores",
        )
        with self.assertRaisesRegex(RuntimeError, r"'score'.*'INT64'"):
            fsview_dump_util._resolve_score_field({"score": "FLOAT"}, "test_fv")
        with self.assertRaisesRegex(RuntimeError, r"'scores'.*'INT64'"):
            fsview_dump_util._resolve_score_field({"scores": "STRING"}, "test_fv")
        with self.assertRaisesRegex(RuntimeError, "multiple score fields"):
            fsview_dump_util._resolve_score_field(
                {"score": "INT64", "scores": "INT64"}, "test_fv"
            )

    def test_dump_with_scores_alias_field(self) -> None:
        model_dir = os.path.join(self.test_dir, "model_scores_alias")
        config_path = os.path.join(self.test_dir, "pipeline.config")
        _create_fp32_baseline(model_dir)
        _write_pipeline_config(config_path)

        view = _FakeDynamicEmbeddingView(
            {
                0: [
                    _make_arrow_batch(
                        ["ebc.embedding_bags.dyn_a", "ebc.embedding_bags.dyn_a"],
                        [2, 9],
                        np.array(
                            [[22.0, 22.0, 22.0, 22.0], [99.0, 99.0, 99.0, 99.0]],
                            dtype=np.float32,
                        ),
                        scores=[220, 990],
                        score_field="scores",
                    )
                ]
            },
            additional_fields={"scores": "INT64"},
            server_now_ms=234_000,
        )
        resolved = fsview_dump_util._resolve_score_field(
            view.additional_fields, "test_fv"
        )
        self.assertEqual(resolved, "scores")

        with mock.patch.object(
            fsview_dump_util, "_open_feature_view", return_value=(view, resolved)
        ):
            payload = dump_fsview(config_path, model_dir)

        assert payload is not None
        self.assertTrue(payload["has_score"])
        self.assertEqual(
            view.calls[0]["output_fields"],
            ["embedding_name", "key_id", "embedding", "scores"],
        )

        vdir = os.path.join(
            model_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, payload["version"]
        )
        with open(os.path.join(vdir, META_JSON)) as f:
            self.assertTrue(json.load(f)["has_score"])

        merged = _collect_dynamic_entries(vdir)["ebc.embedding_bags.dyn_a"]
        by_key = {int(k): int(s) for k, s in zip(merged["keys"], merged["scores"])}
        self.assertEqual(
            by_key,
            {1: 10, 2: 220, 3: 30, 4: 40, 5: 50, 9: 990},
        )

    def test_clone_view_preserves_distinct_loading_client_and_closes_sessions(
        self,
    ) -> None:
        from feature_store_py.fs_dynamic_embedding_feature_view import (
            DynamicEmbeddingFeatureView,
        )
        from feature_store_py.utils.featuredb_utils import FeatureDBClient

        main_client = FeatureDBClient(endpoint="http://main-fdb:8080", token="t_main")
        load_client = FeatureDBClient(
            endpoint="http://privatelink-fdb:8080", token="t_load"
        )
        base_view = DynamicEmbeddingFeatureView(
            feature_view_id="1",
            feature_view_name="fv_pl",
            database_name="db",
            schema_name="sc",
            table_name="tbl",
            featuredb_client=main_client,
            pk_field="embedding_name",
            sk_field="key_id",
            embedding_field="embedding",
            additional_fields={"score": "INT64"},
            featuredb_loading_client=load_client,
        )
        try:
            with fsview_dump_util._WorkerViewPool(base_view, 900) as pool:
                cloned = pool.get()
                self.assertIsNot(cloned._featuredb_client, main_client)
                self.assertIsNot(cloned._featuredb_loading_client, load_client)
                self.assertIsNot(
                    cloned._featuredb_loading_client, cloned._featuredb_client
                )
                self.assertEqual(
                    cloned._featuredb_client._endpoint, "http://main-fdb:8080"
                )
                self.assertEqual(
                    cloned._featuredb_loading_client._endpoint,
                    "http://privatelink-fdb:8080",
                )
                self.assertEqual(cloned._featuredb_loading_client._timeout, 900)
                self.assertEqual(len(pool._sessions), 2)
        finally:
            fsview_dump_util._close_view_session(base_view)

    def test_direct_dump_streams_without_live_spill_and_checks_truncation(self) -> None:
        model_dir = os.path.join(self.test_dir, "model_direct_stream")
        os.makedirs(model_dir, exist_ok=True)
        config_path = os.path.join(self.test_dir, "pipeline_stream.config")
        self._write_full_model_pipeline_config(config_path)

        dyn_a_fqn = "model.embedding_group.emb_impls.__BASE__.ebc.embedding_bags.dyn_a"
        dyn_seq_fqn = (
            "model.embedding_group.seq_emb_impls.__BASE__.ec_dict.2.embeddings.dyn_seq"
        )
        # Span multiple 64-byte chunks with interleaved overwrites and tombstones.
        shards = {
            0: [
                _make_arrow_batch(
                    [dyn_a_fqn] * 6,
                    [1, 2, 3, 2, 3, 4],
                    np.array(
                        [
                            [1.0, 1.0, 1.0, 1.0],
                            [2.0, 2.0, 2.0, 2.0],
                            [3.0, 3.0, 3.0, 3.0],
                            [22.0, 22.0, 22.0, 22.0],
                            [0.0, 0.0, 0.0, 0.0],
                            [44.0, 44.0, 44.0, 44.0],
                        ],
                        dtype=np.float32,
                    ),
                ),
                _make_arrow_batch(
                    [dyn_seq_fqn, dyn_seq_fqn],
                    [7, 7],
                    np.array([[7.0, 7.0], [0.0, 0.0]], dtype=np.float32),
                ),
            ],
        }
        view = _FakeDynamicEmbeddingView(
            shards,
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
            additional_fields={},
            server_now_ms=444_000,
        )
        with (
            mock.patch.object(fsview_dump_util, "_BYTES_PER_MIB", 64),
            mock.patch.object(
                fsview_dump_util,
                "_compact_dynamic_shard",
                side_effect=AssertionError("should not compact into live spill files"),
            ),
            mock.patch.object(
                fsview_dump_util, "_open_feature_view", return_value=(view, None)
            ),
        ):
            payload = dump_fsview(config_path, model_dir, read_chunk_size_mb=1)

        assert payload is not None
        vdir = os.path.join(
            model_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, payload["version"]
        )
        merged = _collect_dynamic_entries(vdir)
        by_key = {
            int(k): (v, int(s))
            for k, v, s in zip(
                merged[dyn_a_fqn]["keys"],
                merged[dyn_a_fqn]["values"],
                merged[dyn_a_fqn]["scores"],
            )
        }
        self.assertEqual(set(by_key.keys()), {1, 2, 4})
        np.testing.assert_allclose(by_key[2][0], [22.0, 22.0, 22.0, 22.0])
        self.assertEqual(by_key[2][1], 1)
        self.assertEqual(len(merged[dyn_seq_fqn]["keys"]), 0)

        # Truncated raw values file must raise before finalizing the NPZ.
        trunc_dir = os.path.join(self.test_dir, "trunc_direct_dyn")
        os.makedirs(trunc_dir, exist_ok=True)
        np.array([10, 11], dtype=np.int64).tofile(os.path.join(trunc_dir, "0.keys"))
        np.array([0, 0], dtype=np.uint8).tofile(os.path.join(trunc_dir, "0.tombs"))
        with open(os.path.join(trunc_dir, "0.values"), "wb") as f:
            f.write(b"\x00" * 8)
        dyn_spec = fsview_dump_util._TableSpec(
            index=0,
            name="dyn",
            is_dynamic=True,
            dimension=4,
            row_cols=4,
            row_bytes=16,
            storage_dtype=np.dtype(np.float32),
            num_embeddings=0,
            key_name="dyn.keys",
            value_name="dyn.values",
            score_name="dyn.scores",
            default_value_name="",
            quantized=False,
        )
        with self.assertRaisesRegex(ValueError, "Truncated raw values"):
            list(
                fsview_dump_util._iter_direct_dynamic_shard_entries(
                    trunc_dir, [dyn_spec], False, {}, 64, {}
                )
            )

    def test_dump_npz_skips_part_rename_for_both_modes(self) -> None:
        dyn_a_fqn = "model.embedding_group.emb_impls.__BASE__.ebc.embedding_bags.dyn_a"

        # Case 1: direct mode (no baseline sparse/).
        direct_dir = os.path.join(self.test_dir, "model_no_rename_direct")
        os.makedirs(direct_dir, exist_ok=True)
        direct_cfg = os.path.join(self.test_dir, "pipeline_no_rename_direct.config")
        self._write_full_model_pipeline_config(direct_cfg)
        direct_view = _FakeDynamicEmbeddingView(
            {
                0: [
                    _make_arrow_batch(
                        [dyn_a_fqn],
                        [1],
                        np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),
                        scores=[10],
                    )
                ]
            },
            additional_fields={"score": "INT64"},
            server_now_ms=101_000,
        )

        # Case 2: baseline merge mode.
        merge_dir = os.path.join(self.test_dir, "model_no_rename_merge")
        merge_cfg = os.path.join(self.test_dir, "pipeline_no_rename_merge.config")
        _create_fp32_baseline(merge_dir)
        _write_pipeline_config(merge_cfg)
        merge_view = _FakeDynamicEmbeddingView(
            {
                0: [
                    _make_arrow_batch(
                        ["ebc.embedding_bags.dyn_a"],
                        [9],
                        np.array([[9.0, 9.0, 9.0, 9.0]], dtype=np.float32),
                        scores=[90],
                    )
                ]
            },
            additional_fields={"score": "INT64"},
            server_now_ms=102_000,
        )

        atomic_flags: List[Any] = []
        replace_dsts: List[str] = []
        orig_savez = npz_util.savez_streaming
        orig_replace = os.replace

        def spy_savez(path: str, arrays: Any, **kwargs: Any) -> None:
            atomic_flags.append(kwargs.get("atomic"))
            return orig_savez(path, arrays, **kwargs)

        def spy_replace(src: Any, dst: Any) -> None:
            replace_dsts.append(os.fspath(dst))
            return orig_replace(src, dst)

        for cfg, mdir, view in (
            (direct_cfg, direct_dir, direct_view),
            (merge_cfg, merge_dir, merge_view),
        ):
            atomic_flags.clear()
            replace_dsts.clear()
            with (
                mock.patch.object(npz_util, "savez_streaming", side_effect=spy_savez),
                mock.patch("os.replace", side_effect=spy_replace),
                mock.patch.object(
                    fsview_dump_util, "_open_feature_view", return_value=(view, "score")
                ),
            ):
                dump_fsview(cfg, mdir)

            self.assertTrue(atomic_flags)
            self.assertTrue(all(flag is False for flag in atomic_flags))
            self.assertFalse(any(dst.endswith(".npz") for dst in replace_dsts))

    def test_multi_rank_oss_parallel_publish(self) -> None:
        oss_model_backing = os.path.join(self.test_dir, "par_oss_model")
        _create_fp32_baseline(oss_model_backing)
        cfg_dir = os.path.join(self.test_dir, "par_oss_cfg")
        os.makedirs(cfg_dir, exist_ok=True)
        config_path = os.path.join(cfg_dir, "pipeline.config")
        _write_pipeline_config(config_path)
        record_dir = os.path.join(self.test_dir, "oss_upload_records")
        os.makedirs(record_dir, exist_ok=True)

        port = _find_free_port()
        torch.multiprocessing.spawn(
            _run_distributed_oss_worker,
            args=(
                2,
                port,
                config_path,
                self.test_dir,
                "oss://par-bucket/par_oss_model",
                record_dir,
            ),
            nprocs=2,
            join=True,
        )

        # Both ranks must participate in uploading version artifacts before READY.
        with open(os.path.join(record_dir, "rank_0.log")) as f0:
            r0_files = [line.strip() for line in f0 if line.strip()]
        with open(os.path.join(record_dir, "rank_1.log")) as f1:
            r1_files = [line.strip() for line in f1 if line.strip()]
        self.assertGreater(len(r1_files), 0)
        self.assertIn(READY_FILE, r0_files)
        self.assertIn(CURRENT_JSON, r0_files)
        self.assertNotIn(READY_FILE, r1_files)

        dump_root = os.path.join(oss_model_backing, SPARSE_FS_DUMP_DIR)
        with open(os.path.join(dump_root, CURRENT_JSON)) as f:
            cur = json.load(f)
        self.assertEqual(cur["end_ts"], 654_000)
        vdir = os.path.join(dump_root, VERSIONS_DIR, cur["version"])
        self.assertTrue(os.path.isfile(os.path.join(vdir, READY_FILE)))
        merged = _collect_dynamic_entries(vdir)
        by_key = {
            int(k): int(s)
            for k, s in zip(
                merged["ebc.embedding_bags.dyn_a"]["keys"],
                merged["ebc.embedding_bags.dyn_a"]["scores"],
            )
        }
        self.assertEqual(by_key, {1: 10, 2: 220, 3: 30, 4: 40, 5: 50, 9: 990})

    def test_multi_rank_baseline_merge_parity_and_mmap_cleanup(self) -> None:
        single_dir = os.path.join(self.test_dir, "model_single_parity")
        dist_dir = os.path.join(self.test_dir, "model_dist_parity")
        _create_fp32_baseline(single_dir)
        _create_fp32_baseline(dist_dir)
        cfg_single = os.path.join(self.test_dir, "pipeline_single_parity.config")
        cfg_dist = os.path.join(self.test_dir, "pipeline_dist_parity.config")
        _write_pipeline_config(cfg_single)
        _write_pipeline_config(cfg_dist)

        custom_tmp = os.path.join(self.test_dir, "custom_tmp")
        os.makedirs(custom_tmp, exist_ok=True)
        port = _find_free_port()

        # Run single-rank baseline merge on the exact same shard fixtures.
        _run_distributed_overlap_worker(0, 1, port, cfg_single, single_dir, custom_tmp)
        self.assertEqual(os.listdir(custom_tmp), [])

        # Run 2-rank baseline merge with shared mmap delta_keys.
        port2 = _find_free_port()
        torch.multiprocessing.spawn(
            _run_distributed_overlap_worker,
            args=(2, port2, cfg_dist, dist_dir, custom_tmp),
            nprocs=2,
            join=True,
        )
        self.assertEqual(os.listdir(custom_tmp), [])

        with open(os.path.join(single_dir, SPARSE_FS_DUMP_DIR, CURRENT_JSON)) as fs:
            cur_s = json.load(fs)
        with open(os.path.join(dist_dir, SPARSE_FS_DUMP_DIR, CURRENT_JSON)) as fd:
            cur_d = json.load(fd)
        v_s = os.path.join(
            single_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, cur_s["version"]
        )
        v_d = os.path.join(dist_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, cur_d["version"])

        dyn_s = _collect_dynamic_entries(v_s)
        dyn_d = _collect_dynamic_entries(v_d)
        self.assertEqual(set(dyn_s.keys()), set(dyn_d.keys()))
        for table in dyn_s:
            map_s = {
                int(k): (v, int(sc))
                for k, v, sc in zip(
                    dyn_s[table]["keys"], dyn_s[table]["values"], dyn_s[table]["scores"]
                )
            }
            map_d = {
                int(k): (v, int(sc))
                for k, v, sc in zip(
                    dyn_d[table]["keys"], dyn_d[table]["values"], dyn_d[table]["scores"]
                )
            }
            self.assertEqual(set(map_s.keys()), set(map_d.keys()))
            for k in map_s:
                np.testing.assert_allclose(map_s[k][0], map_d[k][0])
                self.assertEqual(map_s[k][1], map_d[k][1])

        # Key 2 updated in shards 0 and 1 across ranks -> shard 1 wins ([22..], 220).
        dyn_a_map = {
            int(k): int(sc)
            for k, sc in zip(
                dyn_d["ebc.embedding_bags.dyn_a"]["keys"],
                dyn_d["ebc.embedding_bags.dyn_a"]["scores"],
            )
        }
        self.assertEqual(dyn_a_map, {1: 10, 2: 220, 3: 30, 5: 50, 9: 990})
        dyn_b_map = {
            int(k): int(sc)
            for k, sc in zip(
                dyn_d["ec.embeddings.dyn_b"]["keys"],
                dyn_d["ec.embeddings.dyn_b"]["scores"],
            )
        }
        self.assertEqual(dyn_b_map, {200: 20})


if __name__ == "__main__":
    unittest.main()
