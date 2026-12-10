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
import zlib
from unittest import mock

import numpy as np
import pyarrow.parquet as pq

from tzrec.utils.online_learning.delta_embedding_sink import (
    _DELTA_DUMP_QUANT_SCHEMA,
    _DELTA_DUMP_SCHEMA,
    _PARQUET_DICT_COLUMNS,
    DeltaChunk,
    DeltaChunkSink,
    FeatureStoreDeltaSink,
    ParquetDeltaSink,
)
from tzrec.utils.online_learning.feature_store_util import (
    FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
    FEATURE_STORE_EMBEDDING_TYPE_UINT8,
    FeatureStoreWriter,
)
from tzrec.utils.online_learning.feature_store_util_test import (
    _FakeClientFactory,
    _FakeCredentialsClient,
    _FakeView,
    _feature_store_config,
)
from tzrec.utils.test_util import make_test_dir

_TABLE_A = "model.ebc.embedding_bags.table_a"
_TABLE_B = "model.ebc.embedding_bags.table_b"
_USER_TABLE = "model.ebc_user.embedding_bags.user_emb"
_REMAPPED_USER = "model.ebc.embedding_bags.user_emb"


class ParquetDeltaSinkTest(unittest.TestCase):
    def setUp(self):
        self._test_dir = make_test_dir("parquet_delta_sink_")
        self.addCleanup(shutil.rmtree, self._test_dir, True)

    def test_fp32_readback_schema_dict_and_stats_config(self):
        sink = ParquetDeltaSink(
            output_dir=self._test_dir,
            file_prefix="delta",
            rank=0,
            world_size=1,
        )
        self.assertIsInstance(sink, DeltaChunkSink)
        sink.begin_step(5)
        sink.write_chunk(
            DeltaChunk(
                feature_name="f_a",
                table_fqn=_TABLE_A,
                source="model_delta_tracker",
                key_ids=np.array([10, 20], dtype=np.int64),
                embeddings=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            )
        )
        sink.end_step()

        output_path = sink.output_path(5)
        self.assertEqual(
            output_path, os.path.join(self._test_dir, "delta_step_5.parquet")
        )
        self.assertTrue(os.path.exists(output_path))
        self.assertFalse(os.path.exists(f"{output_path}.rank0.tmp"))

        table = pq.read_table(output_path)
        self.assertEqual(table.schema, _DELTA_DUMP_SCHEMA)
        self.assertEqual(table.column("global_step").to_pylist(), [5, 5])
        self.assertEqual(table.column("key_id").to_pylist(), [10, 20])
        self.assertEqual(
            table.column("embedding").to_pylist(), [[1.0, 2.0], [3.0, 4.0]]
        )

        metadata = pq.ParquetFile(output_path).metadata
        self.assertEqual(metadata.num_row_groups, 1)
        rg = metadata.row_group(0)
        for col_idx in range(rg.num_columns):
            col = rg.column(col_idx)
            root_name = col.path_in_schema.split(".")[0]
            if root_name in _PARQUET_DICT_COLUMNS:
                self.assertTrue(col.has_dictionary_page)
            else:
                self.assertFalse(col.has_dictionary_page)
            if root_name == "embedding":
                self.assertFalse(col.is_stats_set)

    def test_uint8_readback_preserves_quant_schema_and_bytes(self):
        sink = ParquetDeltaSink(
            output_dir=self._test_dir,
            file_prefix="delta",
            rank=1,
            world_size=2,
            quantized=True,
        )
        payload = np.array([[0, 255, 12, 34, 56, 78]], dtype=np.uint8)
        sink.begin_step(7)
        sink.write_chunk(
            DeltaChunk(
                feature_name="f_q",
                table_fqn=_TABLE_A,
                source="model_delta_tracker",
                key_ids=np.array([42], dtype=np.int64),
                embeddings=payload,
            )
        )
        sink.end_step()

        output_path = sink.output_path(7)
        self.assertEqual(
            output_path,
            os.path.join(self._test_dir, "step_7", "delta_step_7_rank_1_of_2.parquet"),
        )
        table = pq.read_table(output_path)
        self.assertEqual(table.schema, _DELTA_DUMP_QUANT_SCHEMA)
        self.assertEqual(table.column("rank").to_pylist(), [1])
        self.assertEqual(table.column("world_size").to_pylist(), [2])
        self.assertEqual(table.column("embedding").to_pylist(), payload.tolist())

    def test_empty_single_rank_skips_file_and_multi_rank_writes_empty_shard(self):
        single = ParquetDeltaSink(
            output_dir=self._test_dir,
            file_prefix="delta",
            rank=0,
            world_size=1,
        )
        single.begin_step(1)
        single.end_step()
        self.assertFalse(os.path.exists(single.output_path(1)))

        multi = ParquetDeltaSink(
            output_dir=self._test_dir,
            file_prefix="delta",
            rank=1,
            world_size=2,
            quantized=True,
        )
        multi.begin_step(2)
        multi.end_step()
        table = pq.read_table(multi.output_path(2))
        self.assertEqual(table.schema, _DELTA_DUMP_QUANT_SCHEMA)
        self.assertEqual(table.num_rows, 0)

    def test_fdatasync_error_propagates_and_cleans_tmp_file(self):
        sink = ParquetDeltaSink(
            output_dir=self._test_dir,
            file_prefix="delta",
            rank=0,
            world_size=1,
        )
        sink.begin_step(3)
        sink.write_chunk(
            DeltaChunk(
                feature_name="f_a",
                table_fqn=_TABLE_A,
                source="model_delta_tracker",
                key_ids=np.array([1], dtype=np.int64),
                embeddings=np.array([[1.0, 2.0]], dtype=np.float32),
            )
        )
        sync_fn = "fdatasync" if hasattr(os, "fdatasync") else "fsync"
        with mock.patch.object(os, sync_fn, side_effect=OSError("disk I/O error")):
            with self.assertRaisesRegex(OSError, "disk I/O error"):
                sink.end_step()
        self.assertFalse(os.path.exists(sink.output_path(3)))
        self.assertFalse(os.path.exists(f"{sink.output_path(3)}.rank0.tmp"))

    def test_posix_fadvise_error_is_best_effort(self):
        if not hasattr(os, "posix_fadvise"):
            self.skipTest("posix_fadvise unavailable on this platform")
        sink = ParquetDeltaSink(
            output_dir=self._test_dir,
            file_prefix="delta",
            rank=0,
            world_size=1,
        )
        sink.begin_step(4)
        sink.write_chunk(
            DeltaChunk(
                feature_name="f_a",
                table_fqn=_TABLE_A,
                source="model_delta_tracker",
                key_ids=np.array([1], dtype=np.int64),
                embeddings=np.array([[1.0, 2.0]], dtype=np.float32),
            )
        )
        with mock.patch.object(
            os, "posix_fadvise", side_effect=OSError("unsupported on fs")
        ) as fadvise:
            sink.end_step()
        fadvise.assert_called_once()
        self.assertTrue(os.path.exists(sink.output_path(4)))

    def test_abort_step_handles_partial_and_uninitialized_state(self):
        sink = ParquetDeltaSink(
            output_dir=self._test_dir,
            file_prefix="delta",
            rank=0,
            world_size=1,
        )
        # Safe before begin_step.
        sink.abort_step()
        # Safe after begin_step before any chunk opens a file.
        sink.begin_step(6)
        sink.abort_step()
        # Cleans temporary file after a chunk was written.
        sink.begin_step(6)
        sink.write_chunk(
            DeltaChunk(
                feature_name="f_a",
                table_fqn=_TABLE_A,
                source="model_delta_tracker",
                key_ids=np.array([1], dtype=np.int64),
                embeddings=np.array([[1.0, 2.0]], dtype=np.float32),
            )
        )
        self.assertTrue(os.path.exists(f"{sink.output_path(6)}.rank0.tmp"))
        # Re-entering begin_step while a step is active must fail instead of
        # silently dropping the open writer/file handle.
        with self.assertRaisesRegex(RuntimeError, "still active"):
            sink.begin_step(7)
        sink.abort_step()
        self.assertFalse(os.path.exists(f"{sink.output_path(6)}.rank0.tmp"))
        self.assertFalse(os.path.exists(sink.output_path(6)))


class FeatureStoreDeltaSinkTest(unittest.TestCase):
    def setUp(self):
        self._cred_patch = mock.patch.object(
            FeatureStoreWriter,
            "_create_credentials_client",
            return_value=_FakeCredentialsClient(),
        )
        self._cred_patch.start()
        self.addCleanup(self._cred_patch.stop)

    def _sink(
        self,
        view,
        *,
        config=None,
        embedding_dimensions=None,
        embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
        **kwargs,
    ):
        factory = _FakeClientFactory(view)
        sink = FeatureStoreDeltaSink(
            config or _feature_store_config(upload_batch_size=2, max_workers=4),
            embedding_dimensions=embedding_dimensions
            or {_TABLE_A: 2, _TABLE_B: 2, _USER_TABLE: 2},
            embedding_field_type=embedding_field_type,
            **kwargs,
        )
        sink._writer._create_client = lambda *a, **k: factory()
        self.addCleanup(sink.close_writer, suppress_errors=True)
        return sink, factory

    def test_write_chunk_flushes_independently_and_collects_remapped_probes(self):
        view = _FakeView()
        sink, _ = self._sink(view)
        self.assertIsInstance(sink, DeltaChunkSink)
        sink.open_for_training()

        emb_user = np.array([[1.5, -2.5], [3.0, 4.0]], dtype=np.float32)
        emb_tomb = np.zeros((2, 2), dtype=np.float32)
        emb_b = np.array([[5.0, 6.0]], dtype=np.float32)

        sink.begin_step(10)
        # Tombstone chunk is uploaded but excluded from probes.
        sink.write_chunk(
            DeltaChunk(
                feature_name="f_a",
                table_fqn=_TABLE_A,
                source="dynamicemb_evicted",
                key_ids=np.array([100, 101], dtype=np.int64),
                embeddings=emb_tomb,
            )
        )
        sink.write_chunk(
            DeltaChunk(
                feature_name="user_id",
                table_fqn=_USER_TABLE,
                source="model_delta_tracker",
                key_ids=np.array([7, 8], dtype=np.int64),
                embeddings=emb_user,
            )
        )
        sink.write_chunk(
            DeltaChunk(
                feature_name="f_b",
                table_fqn=_TABLE_B,
                source="model_delta_tracker",
                key_ids=np.array([9], dtype=np.int64),
                embeddings=emb_b,
            )
        )
        sink.end_step()

        # Each chunk flushes independently (no cross-chunk window packing).
        self.assertEqual(view.flush_calls, [[2], [2], [1]])
        probes = sink.step_probes()
        self.assertEqual(
            probes,
            [
                {
                    "pk": _REMAPPED_USER,
                    "sk": 7,
                    "crc32": "%08x" % zlib.crc32(emb_user[0].tobytes()),
                    "encoding": "fp32",
                },
                {
                    "pk": _TABLE_B,
                    "sk": 9,
                    "crc32": "%08x" % zlib.crc32(emb_b[0].tobytes()),
                    "encoding": "fp32",
                },
                {
                    "pk": _REMAPPED_USER,
                    "sk": 8,
                    "crc32": "%08x" % zlib.crc32(emb_user[1].tobytes()),
                    "encoding": "fp32",
                },
            ],
        )

    def test_uint8_probes_report_int8_encoding_and_raw_crc32(self):
        view = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8)
        sink, _ = self._sink(
            view,
            embedding_dimensions={_TABLE_A: 6},
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8,
        )
        sink.open_for_training()
        payload = np.array([[10, 20, 30, 40, 50, 60]], dtype=np.uint8)
        sink.begin_step(11)
        sink.write_chunk(
            DeltaChunk(
                feature_name="f_a",
                table_fqn=_TABLE_A,
                source="model_delta_tracker",
                key_ids=np.array([99], dtype=np.int64),
                embeddings=payload,
            )
        )
        sink.end_step()
        self.assertEqual(
            sink.step_probes(),
            [
                {
                    "pk": _TABLE_A,
                    "sk": 99,
                    "crc32": "%08x" % zlib.crc32(payload[0].tobytes()),
                    "encoding": "int8",
                }
            ],
        )

    def test_empty_and_tombstone_only_steps_distinguish_none_vs_empty_probes(self):
        view = _FakeView()
        sink, _ = self._sink(view)
        sink.open_for_training()
        sink.begin_step(12)
        with self.assertRaisesRegex(RuntimeError, "still active"):
            sink.begin_step(13)
        sink.end_step()
        self.assertEqual(view.calls, [])
        self.assertEqual(view.flush_calls, [])
        # Empty (0-row) step returns None so caller preserves prior probes.
        self.assertIsNone(sink.step_probes())

        # Non-empty tombstone-only step returns [] (not None).
        sink.begin_step(13)
        sink.write_chunk(
            DeltaChunk(
                feature_name="f_a",
                table_fqn=_TABLE_A,
                source="dynamicemb_evicted",
                key_ids=np.array([100], dtype=np.int64),
                embeddings=np.zeros((1, 2), dtype=np.float32),
            )
        )
        sink.end_step()
        self.assertEqual(sink.step_probes(), [])

    def test_open_for_training_runs_rank_zero_barrier_on_failure(self):
        view = _FakeView(embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_UINT8)
        sink, _ = self._sink(
            view,
            rank=0,
            world_size=2,
            manage_remote_view=True,
            embedding_field_type=FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
        )
        with (
            mock.patch("torch.distributed.is_available", return_value=True),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.barrier") as barrier,
        ):
            with self.assertRaisesRegex(RuntimeError, "embedding type mismatch"):
                sink.open_for_training()
        barrier.assert_called_once()
        self.assertEqual(view.closed, [True])


if __name__ == "__main__":
    unittest.main()
