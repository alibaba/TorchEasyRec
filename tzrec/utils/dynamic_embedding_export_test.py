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

import io
import os
import shutil
import unittest
from unittest import mock

import numpy as np
from parameterized import parameterized

from tzrec.utils import dynamic_embedding_export, quant_util
from tzrec.utils.dynamic_embedding_export import (
    get_dynamic_embedding_export,
    get_sharded_dynamic_embedding_export,
    prepare_dynamic_embedding_upload,
)
from tzrec.utils.npz_util import savez_streaming
from tzrec.utils.test_util import make_test_dir, parameterized_name_func


class DynamicEmbeddingExportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.test_dir = make_test_dir("dynamic_embedding_export_")
        self.addCleanup(shutil.rmtree, self.test_dir)
        self.module = "model.model.embedding_group.emb_impls.group.ebc"
        self.table = "model.embedding_group.emb_impls.group.ebc.embedding_bags.table"

    def _write_shard(
        self,
        rank: int,
        keys: np.ndarray,
        values: np.ndarray,
        world_size: int = 1,
        module: str = "",
    ) -> str:
        directory = os.path.join(self.test_dir, "dynamicemb", module or self.module)
        os.makedirs(directory, exist_ok=True)
        for name, array in (
            ("keys", keys.astype(np.int64)),
            ("values", values.astype(np.float32)),
            ("scores", (keys + 100).astype(np.int64)),
        ):
            array.tofile(
                os.path.join(
                    directory, f"table_emb_{name}.rank_{rank}.world_size_{world_size}"
                )
            )
        return directory

    @parameterized.expand(
        [("fp32", ""), ("int8", "QUint8RowwiseF16")],
        name_func=parameterized_name_func,
    )
    def test_npz_and_callback_match_across_shards(self, name, quant_format) -> None:
        keys = np.arange(6, dtype=np.int64)
        values = np.arange(12, dtype=np.float32).reshape(6, 2) - 4
        self._write_shard(1, keys[3:], values[3:], world_size=2)
        directory = self._write_shard(0, keys[:3], values[:3], world_size=2)
        for field in ("emb_opt_values", "counter_keys", "counter_frequencies"):
            with open(
                os.path.join(directory, f"table_{field}.rank_0.world_size_2"), "wb"
            ):
                pass
        callback = mock.Mock()
        with mock.patch("builtins.open", side_effect=AssertionError("Payload read")):
            arrays, metadata = get_dynamic_embedding_export(
                self.test_dir,
                {self.table: 2},
                32,
                quant_format=quant_format,
                on_values=callback,
            )
        self.assertEqual(metadata[self.table]["shape"], [6, 2])
        self.assertEqual(metadata[self.table]["key_name"], f"{self.table}.keys")
        self.assertEqual(metadata[self.table]["score_dtype"], "int64")
        callback.assert_not_called()
        path = os.path.join(self.test_dir, "export.npz")
        savez_streaming(path, arrays)
        exported_values = values
        if quant_format:
            exported_values = quant_util.distributed_quantize_embeddings(
                values, 2, self.table, quant_format
            )
            self.assertEqual(metadata[self.table]["storage_shape"], [6, 6])
        self.assertEqual(metadata[self.table]["memory"], exported_values.nbytes)
        with np.load(path) as actual:
            np.testing.assert_array_equal(actual[f"{self.table}.keys"], keys)
            np.testing.assert_array_equal(actual[f"{self.table}.scores"], keys + 100)
            np.testing.assert_array_equal(
                actual[f"{self.table}.values"], exported_values
            )
        calls = callback.call_args_list
        self.assertEqual([len(call.args[1]) for call in calls], [2, 1, 2, 1])
        for call in calls:
            self.assertEqual(call.args[0], self.table)
            self.assertLessEqual(call.args[1].size * (8 + 2 * 4), 32)
        np.testing.assert_array_equal(
            np.concatenate([call.args[1] for call in calls]), keys
        )
        np.testing.assert_array_equal(
            np.concatenate([call.args[2] for call in calls]), exported_values
        )

    @parameterized.expand(
        [("npz_only", False), ("upload", True)],
        name_func=parameterized_name_func,
    )
    def test_key_files_are_reread_only_for_upload(self, _name, upload) -> None:
        directory = self._write_shard(0, np.arange(3), np.ones((3, 2)))
        arrays, _ = get_dynamic_embedding_export(
            self.test_dir,
            {self.table: 2},
            16,
            on_values=mock.Mock() if upload else None,
        )
        with mock.patch.object(dynamic_embedding_export, "open", wraps=open) as reads:
            savez_streaming(os.path.join(self.test_dir, "export.npz"), arrays)
        key_file = os.path.join(directory, "table_emb_keys.rank_0.world_size_1")
        self.assertEqual(
            sum(call.args[0] == key_file for call in reads.call_args_list),
            2 if upload else 1,
        )

    def test_checkpoint_shards_in_numeric_rank_order(self) -> None:
        for rank in reversed(range(12)):
            self._write_shard(
                rank, np.array([rank]), np.full((1, 2), rank), world_size=12
            )
        arrays, metadata = get_dynamic_embedding_export(
            self.test_dir, {self.table: 2}, 16
        )
        np.testing.assert_array_equal(
            np.concatenate(list(arrays[f"{self.table}.keys"].chunks)),
            np.arange(12),
        )
        self.assertEqual(metadata[self.table]["shape"], [12, 2])

    @parameterized.expand(
        [("fp32", ""), ("int8", "QUint8RowwiseF16")],
        name_func=parameterized_name_func,
    )
    def test_empty_table(self, name, quant_format) -> None:
        self._write_shard(0, np.empty(0), np.empty((0, 2)))
        callback = mock.Mock()
        arrays, metadata = get_dynamic_embedding_export(
            self.test_dir, {self.table: 2}, 16, quant_format, callback
        )
        path = os.path.join(self.test_dir, "empty.npz")
        savez_streaming(path, arrays)
        with np.load(path) as actual:
            self.assertEqual(actual[f"{self.table}.keys"].shape, (0,))
            self.assertEqual(
                actual[f"{self.table}.values"].shape,
                (0, 6 if quant_format else 2),
            )
        self.assertEqual(metadata[self.table]["memory"], 0)
        callback.assert_not_called()

    @parameterized.expand(
        [("ebc", "embedding_bags"), ("ec_dict.sequence", "embeddings")],
        name_func=parameterized_name_func,
    )
    def test_module_name_mapping_and_physical_alias(self, module, collection) -> None:
        prefix = "model.model.embedding_group.emb_impls.group."
        directory = self._write_shard(
            0,
            np.array([-1, 42]),
            np.ones((2, 2)),
            module=prefix + module,
        )
        user_module = module.replace("ebc", "ebc_user").replace(
            "ec_dict", "ec_dict_user"
        )
        os.symlink(
            os.path.abspath(directory),
            os.path.join(self.test_dir, "dynamicemb", prefix + user_module),
        )
        table = f"model.embedding_group.emb_impls.group.{module}.{collection}.table"
        arrays, metadata = get_dynamic_embedding_export(self.test_dir, {table: 2}, 32)
        np.testing.assert_array_equal(
            np.concatenate(list(arrays[f"{table}.keys"].chunks)), [-1, 42]
        )
        self.assertEqual(metadata[table]["shape"], [2, 2])

    def test_unselected_table_is_skipped(self) -> None:
        self._write_shard(0, np.array([1]), np.ones((1, 2)))
        arrays, metadata = get_dynamic_embedding_export(self.test_dir, {}, 16)
        self.assertEqual(arrays, {})
        self.assertEqual(metadata, {})

    @parameterized.expand(
        [
            ("keys", b"a", "key file size"),
            ("scores", b"", "key/score row mismatch"),
            ("values", b"", "value row mismatch"),
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_file_sizes_fail_before_iteration(
        self, field, payload, error
    ) -> None:
        directory = self._write_shard(0, np.array([1]), np.ones((1, 2)))
        with open(
            os.path.join(directory, f"table_emb_{field}.rank_0.world_size_1"), "wb"
        ) as stream:
            stream.write(payload)
        with self.assertRaisesRegex(ValueError, error):
            get_dynamic_embedding_export(self.test_dir, {self.table: 2}, 16)

    @parameterized.expand([("values",), ("scores",)], name_func=parameterized_name_func)
    def test_missing_checkpoint_file(self, field) -> None:
        directory = self._write_shard(0, np.array([1]), np.ones((1, 2)))
        path = os.path.join(directory, f"table_emb_{field}.rank_0.world_size_1")
        os.unlink(path)
        with self.assertRaises(FileNotFoundError) as error:
            get_dynamic_embedding_export(self.test_dir, {self.table: 2}, 16)
        self.assertIn(self.table, str(error.exception))
        self.assertIn(path, str(error.exception))

    def test_inconsistent_checkpoint_world_sizes(self) -> None:
        self._write_shard(0, np.array([1]), np.ones((1, 2)), world_size=1)
        self._write_shard(1, np.array([2]), np.ones((1, 2)), world_size=2)
        with self.assertRaisesRegex(ValueError, "inconsistent checkpoint world_size"):
            get_dynamic_embedding_export(self.test_dir, {self.table: 2}, 16)

    def test_missing_checkpoint_rank(self) -> None:
        self._write_shard(0, np.array([1]), np.ones((1, 2)), world_size=2)
        with self.assertRaisesRegex(ValueError, "incomplete.*checkpoint shard ranks"):
            get_dynamic_embedding_export(self.test_dir, {self.table: 2}, 16)

    def test_duplicate_checkpoint_rank(self) -> None:
        directory = self._write_shard(0, np.array([1]), np.ones((1, 2)))
        shutil.copytree(directory, directory + "_user")
        with self.assertRaisesRegex(ValueError, "duplicate checkpoint shard ranks"):
            get_dynamic_embedding_export(self.test_dir, {self.table: 2}, 16)

    def test_short_reads_and_post_stat_truncation(self) -> None:
        directory = self._write_shard(0, np.array([1, 2]), np.ones((2, 2)))
        original_open = open

        class ShortReadFile(io.BytesIO):
            def __init__(self, data, name):
                super().__init__(data)
                self.name = name

            def readinto(self, buffer):
                return super().readinto(buffer[:3])

        def short_open(path, mode):
            with original_open(path, mode) as stream:
                return ShortReadFile(stream.read(), path)

        arrays, _ = get_dynamic_embedding_export(self.test_dir, {self.table: 2}, 32)
        with mock.patch.object(dynamic_embedding_export, "open", short_open):
            chunks = list(arrays[f"{self.table}.values"].chunks)
        np.testing.assert_array_equal(np.concatenate(chunks), np.ones((2, 2)))

        arrays, _ = get_dynamic_embedding_export(self.test_dir, {self.table: 2}, 32)
        with open(
            os.path.join(directory, "table_emb_values.rank_0.world_size_1"), "wb"
        ):
            pass
        with self.assertRaisesRegex(ValueError, "Unexpected EOF"):
            list(arrays[f"{self.table}.values"].chunks)

    def test_callback_failure_stops_reading(self) -> None:
        self._write_shard(0, np.arange(4), np.ones((4, 2)))
        callback = mock.Mock(side_effect=RuntimeError("upload failed"))
        arrays, _ = get_dynamic_embedding_export(
            self.test_dir, {self.table: 2}, 16, on_values=callback
        )
        with self.assertRaisesRegex(RuntimeError, "upload failed"):
            list(arrays[f"{self.table}.values"].chunks)
        callback.assert_called_once()

    @parameterized.expand(
        [
            ("keys", "keys"),
            ("scores", "scores"),
            ("values", "keys"),
            ("values", "values"),
        ],
        name_func=parameterized_name_func,
    )
    def test_file_growth_during_iteration(self, array_field, file_field) -> None:
        directory = self._write_shard(0, np.array([1, 2]), np.ones((2, 2)))
        arrays, _ = get_dynamic_embedding_export(
            self.test_dir,
            {self.table: 2},
            16,
            on_values=mock.Mock()
            if array_field == "values" and file_field == "keys"
            else None,
        )
        chunks = arrays[f"{self.table}.{array_field}"].chunks
        next(chunks)
        path = os.path.join(directory, f"table_emb_{file_field}.rank_0.world_size_1")
        with open(path, "ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "file grew during export"):
            list(chunks)

    @parameterized.expand(
        [
            ("zero_dimension", 0, 1, 0, "Invalid embedding dimension"),
            ("negative_dimension", 0, 1, -1, "Invalid embedding dimension"),
            ("invalid_checkpoint_rank", 1, 1, 2, "Invalid checkpoint rank"),
            ("zero_checkpoint_world_size", 0, 0, 2, "Invalid checkpoint rank"),
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_checkpoint_contract(
        self, _name, rank, world_size, dimension, error
    ) -> None:
        self._write_shard(rank, np.array([1]), np.ones((1, 2)), world_size=world_size)
        with self.assertRaisesRegex(ValueError, error):
            get_dynamic_embedding_export(self.test_dir, {self.table: dimension}, 16)

    @parameterized.expand(
        [("zero", 0), ("negative", -1), ("sub_row", 15)],
        name_func=parameterized_name_func,
    )
    def test_invalid_read_budget(self, name, budget) -> None:
        self._write_shard(0, np.array([1]), np.ones((1, 2)))
        with self.assertRaises(ValueError):
            get_dynamic_embedding_export(self.test_dir, {self.table: 2}, budget)

    def test_quantization_rejects_non_finite_values(self) -> None:
        self._write_shard(0, np.array([1]), np.array([[np.inf, 1]]))
        callback = mock.Mock()
        arrays, _ = get_dynamic_embedding_export(
            self.test_dir, {self.table: 2}, 16, "QUint8RowwiseF16", callback
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            list(arrays[f"{self.table}.values"].chunks)
        callback.assert_not_called()

    @parameterized.expand(
        [
            ("one_to_one_fp32", 4, 4, ""),
            ("capped_parts_int8", 4, 2, "QUint8RowwiseF16"),
            ("single_part", 4, 1, ""),
        ],
        name_func=parameterized_name_func,
    )
    def test_sharded_dynamic_embedding_export(
        self, _name, world_size, max_num_parts, quant_format
    ) -> None:
        all_keys = []
        all_values = []
        for rank in range(world_size):
            k = np.array([rank * 10, rank * 10 + 1], dtype=np.int64)
            v = np.full((2, 2), rank + 1.0, dtype=np.float32)
            self._write_shard(rank, k, v, world_size=world_size)
            all_keys.append(k)
            all_values.append(v)

        part_arrays, metadata = get_sharded_dynamic_embedding_export(
            self.test_dir,
            {self.table: 2},
            32,
            quant_format=quant_format,
            max_num_parts=max_num_parts,
        )
        expected_parts = min(world_size, max_num_parts)
        self.assertEqual(len(part_arrays), expected_parts)
        self.assertEqual(metadata[self.table]["shape"], [2 * world_size, 2])
        if quant_format:
            self.assertEqual(metadata[self.table]["storage_shape"], [2 * world_size, 6])

        loaded_keys = []
        loaded_scores = []
        loaded_values = []
        for idx, arrays in enumerate(part_arrays):
            part_path = os.path.join(self.test_dir, f"part_{idx}.npz")
            savez_streaming(part_path, arrays)
            with np.load(part_path) as out:
                loaded_keys.append(out[f"{self.table}.keys"])
                loaded_scores.append(out[f"{self.table}.scores"])
                loaded_values.append(out[f"{self.table}.values"])

        expected_keys_order = np.concatenate(
            [
                all_keys[rank]
                for part_idx in range(expected_parts)
                for rank in range(world_size)
                if rank % expected_parts == part_idx
            ]
        )
        expected_vals_order = np.concatenate(
            [
                all_values[rank]
                for part_idx in range(expected_parts)
                for rank in range(world_size)
                if rank % expected_parts == part_idx
            ]
        )
        if quant_format:
            expected_vals_order = quant_util.distributed_quantize_embeddings(
                expected_vals_order, 2, self.table, quant_format
            )
        np.testing.assert_array_equal(np.concatenate(loaded_keys), expected_keys_order)
        np.testing.assert_array_equal(
            np.concatenate(loaded_scores), expected_keys_order + 100
        )
        np.testing.assert_array_equal(
            np.concatenate(loaded_values), expected_vals_order
        )

    def test_sharded_dynamic_embedding_export_mixed_world_sizes(self) -> None:
        table_b = "model.embedding_group.emb_impls.group.ebc.embedding_bags.table_b"
        directory = os.path.join(self.test_dir, "dynamicemb", self.module)
        os.makedirs(directory, exist_ok=True)
        for rank in range(4):
            self._write_shard(
                rank,
                np.array([rank * 10], dtype=np.int64),
                np.full((1, 2), rank + 1.0, dtype=np.float32),
                world_size=4,
            )
        # table_b has world_size=1, so only part 0 has rows and parts 1..3 have 0 rows.
        for name, array in (
            ("keys", np.array([99], dtype=np.int64)),
            ("values", np.array([[5.0, 6.0]], dtype=np.float32)),
            ("scores", np.array([199], dtype=np.int64)),
        ):
            array.tofile(
                os.path.join(directory, f"table_b_emb_{name}.rank_0.world_size_1")
            )

        with mock.patch("os.cpu_count", return_value=4):
            part_arrays, metadata = get_sharded_dynamic_embedding_export(
                self.test_dir,
                {self.table: 2, table_b: 2},
                32,
                quant_format="QUint8RowwiseF16",
                max_num_parts=4,
            )
        self.assertEqual(len(part_arrays), 4)
        self.assertEqual(metadata[self.table]["shape"], [4, 2])
        self.assertEqual(metadata[table_b]["shape"], [1, 2])
        self.assertEqual(part_arrays[0][f"{table_b}.values"].shape, (1, 6))
        for part_idx in range(1, 4):
            self.assertEqual(part_arrays[part_idx][f"{table_b}.keys"].shape, (0,))
            self.assertEqual(part_arrays[part_idx][f"{table_b}.values"].shape, (0, 6))
            self.assertEqual(
                part_arrays[part_idx][f"{table_b}.values"].dtype, np.dtype(np.uint8)
            )
            self.assertEqual(part_arrays[part_idx][f"{table_b}.scores"].shape, (0,))

    @parameterized.expand(
        [("fp32", ""), ("int8", "QUint8RowwiseF16")],
        name_func=parameterized_name_func,
    )
    def test_prepare_dynamic_embedding_upload_single_pass(
        self, _name: str, quant_format: str
    ) -> None:
        keys0 = np.array([10, 11], dtype=np.int64)
        vals0 = np.array([[1.0, -0.5], [0.25, 2.0]], dtype=np.float32)
        keys1 = np.array([20], dtype=np.int64)
        vals1 = np.array([[-1.5, 0.75]], dtype=np.float32)
        self._write_shard(0, keys0, vals0, world_size=2)
        self._write_shard(1, keys1, vals1, world_size=2)

        uploaded = []
        row_counts, stream_fn = prepare_dynamic_embedding_upload(
            self.test_dir,
            {self.table: 2},
            read_chunk_bytes=16,
            quant_format=quant_format,
            on_values=lambda name, keys, values: uploaded.append(
                (name, keys.copy(), values.copy())
            ),
        )
        self.assertEqual(row_counts, {self.table: 3})
        self.assertEqual(uploaded, [])

        with mock.patch.object(dynamic_embedding_export, "open", wraps=open) as reads:
            stream_fn()

        opened = [os.path.basename(call.args[0]) for call in reads.call_args_list]
        self.assertEqual(
            sorted(opened),
            [
                "table_emb_keys.rank_0.world_size_2",
                "table_emb_keys.rank_1.world_size_2",
                "table_emb_values.rank_0.world_size_2",
                "table_emb_values.rank_1.world_size_2",
            ],
        )
        self.assertTrue(all(item[0] == self.table for item in uploaded))
        actual_keys = np.concatenate([item[1] for item in uploaded])
        actual_vals = np.concatenate([item[2] for item in uploaded], axis=0)
        np.testing.assert_array_equal(actual_keys, np.concatenate([keys0, keys1]))
        expected_vals = np.concatenate([vals0, vals1], axis=0)
        if quant_format:
            expected_vals = quant_util.distributed_quantize_embeddings(
                expected_vals, 2, self.table, quant_format
            )
        np.testing.assert_array_equal(actual_vals, expected_vals)

    def test_prepare_dynamic_embedding_upload_validates_up_front(self) -> None:
        self._write_shard(
            0,
            np.array([1], dtype=np.int64),
            np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
            world_size=1,
        )
        with self.assertRaisesRegex(ValueError, "read_chunk_bytes must be positive"):
            prepare_dynamic_embedding_upload(
                self.test_dir, {self.table: 3}, 0, "", lambda *_: None
            )
        with self.assertRaisesRegex(ValueError, "cannot fit one key/value row"):
            prepare_dynamic_embedding_upload(
                self.test_dir, {self.table: 3}, 16, "", lambda *_: None
            )
        with self.assertRaisesRegex(ValueError, "even"):
            prepare_dynamic_embedding_upload(
                self.test_dir,
                {self.table: 3},
                64,
                "QUint8RowwiseF16",
                lambda *_: None,
            )


if __name__ == "__main__":
    unittest.main()
