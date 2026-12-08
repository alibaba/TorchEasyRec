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
import multiprocessing as mp
import os
import shutil
import time
import unittest
from datetime import timedelta
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
import torch
from parameterized import parameterized
from torch import distributed as dist

from tzrec.datasets.data_balance import CrossRankExchanger, DataBalanceHandle, RowBuffer
from tzrec.datasets.dataset import BaseReader, create_dataloader
from tzrec.datasets.parquet_dataset import ParquetReader
from tzrec.protos import data_pb2
from tzrec.tests.utils import raw_c_features, sample_data_config, stop_sample
from tzrec.utils import checkpoint_util, dist_util
from tzrec.utils.test_util import make_test_dir, parameterized_name_func


class CrossRankExchangerTest(unittest.TestCase):
    @parameterized.expand(
        [
            ("integer", pa.array([3, None, 0], pa.int64()), [3, 0, 0]),
            ("unsigned", pa.array([2**63, 0], pa.uint64()), [2**63, 0]),
            ("float", pa.array([1.5, None, 0.0]), [1.5, 0, 0]),
            ("list", pa.array([[1, None], None, []]), [2, 0, 0]),
            (
                "large_list",
                pa.array([[1], [], None], pa.large_list(pa.int64())),
                [1, 0, 0],
            ),
            ("string", pa.array(["abc", "中文", None, ""]), [3, 2, 0, 0]),
            (
                "large_string",
                pa.array(["abc", "🙂", None], pa.large_string()),
                [3, 1, 0],
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_get_sample_costs(self, _name, values, expected):
        batch = pa.record_batch([values], names=["cost"])
        exchanger = CrossRankExchanger(batch.schema, 0, 2, "cost", None)
        costs = exchanger._get_sample_costs(batch)
        self.assertEqual(costs.dtype, np.float64)
        np.testing.assert_array_equal(costs, expected)

    @parameterized.expand(
        [("negative", -1.0), ("nan", float("nan")), ("infinite", float("inf"))],
        name_func=parameterized_name_func,
    )
    def test_invalid_costs(self, _name, value):
        batch = pa.record_batch({"cost": [value]})
        exchanger = CrossRankExchanger(batch.schema, 0, 2, "cost", None)
        with self.assertRaisesRegex(ValueError, "Non-finite or negative"):
            exchanger._get_sample_costs(batch)

    @parameterized.expand(
        [
            ("full", [100, 100, 1, 1], [2, 2]),
            ("tail", [20, 10, 5, 2, 1], [3, 2]),
            ("zero", [0] * 6, [3, 3]),
            ("ties", [1] * 6, [3, 3]),
            ("empty_rank", [4, 2, 0], [0, 2, 1]),
            ("empty", [], [0, 0]),
        ],
        name_func=parameterized_name_func,
    )
    def test_assign_ranks(self, _name, values, capacities):
        costs = np.asarray(values, dtype=np.float64)
        result = CrossRankExchanger._assign_ranks(costs, capacities)
        self.assertEqual([len(bucket) for bucket in result], capacities)
        self.assertEqual(
            sorted(np.concatenate(result).tolist()), list(range(len(costs)))
        )
        repeated = CrossRankExchanger._assign_ranks(costs, capacities)
        for bucket, again in zip(result, repeated):
            np.testing.assert_array_equal(bucket, again)
        if _name == "full":
            self.assertEqual(max(costs[bucket].sum() for bucket in result), 101)
            self.assertLess(
                max(costs[bucket].sum() for bucket in result), costs[:2].sum()
            )
        if _name == "ties":
            self.assertEqual(
                [bucket.tolist() for bucket in result], [[0, 2, 4], [1, 3, 5]]
            )
        if _name == "zero":
            self.assertEqual(
                [bucket.tolist() for bucket in result], [[0, 1, 2], [3, 4, 5]]
            )


class RowBufferTest(unittest.TestCase):
    def test_fifo_slices_and_discard(self):
        pool = RowBuffer()
        batch = pa.record_batch({"id": list(range(9)), "text": ["a", None, "c"] * 3})
        pool.add(batch.slice(0, 0))
        pool.add(batch.slice(0, 3))
        self.assertIsNone(pool.emit(4))
        self.assertEqual(pool.total_rows, 3)
        pool.add(batch.slice(3, 6))
        self.assertTrue(pool.emit(4).equals(batch.slice(0, 4)))
        self.assertTrue(pool.emit(4).equals(batch.slice(4, 4)))
        self.assertIsNone(pool.emit(4, drain=True))
        self.assertTrue(pool.emit(1, drain=True).equals(batch.slice(8, 1)))
        self.assertEqual(pool.total_rows, 0)
        pool.add(batch)
        pool.emit(2)
        pool.discard()
        self.assertEqual(pool.total_rows, 0)
        pool.add(batch)
        self.assertTrue(pool.emit(9).equals(batch))


class DataBalanceConfigTest(unittest.TestCase):
    @parameterized.expand(
        [
            ("batch_cost", {"batch_cost_size": 10}, "batch_cost_size"),
            ("unordered", {"in_order": False}, "in_order"),
            ("missing", {"sample_cost_field": "missing"}, "sample_cost_field"),
            ("unset", {"sample_cost_field": ""}, "sample_cost_field"),
            ("multi_column", {"sample_cost_field": "cost,other"}, "sample_cost_field"),
            ("zero_batch", {"batch_size": 0}, "batch_size"),
            (
                "zero_pool",
                {
                    "shuffle": True,
                    "shuffle_mode": "SAMPLE_ROLLING",
                    "shuffle_buffer_size": 0,
                },
                "shuffle_buffer_size",
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_config(self, _name, overrides, error):
        config = (
            data_pb2.DataConfig(sample_cost_field="cost", **overrides)
            if "sample_cost_field" not in overrides
            else data_pb2.DataConfig(**overrides)
        )
        with self.assertRaisesRegex(ValueError, error):
            DataBalanceHandle._validate_config(
                config, pa.schema([("cost", pa.float64())])
            )

    @parameterized.expand(
        [
            ("bool", pa.bool_()),
            ("map", pa.map_(pa.string(), pa.int64())),
            ("struct", pa.struct([("x", pa.int64())])),
        ],
        name_func=parameterized_name_func,
    )
    def test_unsupported_column(self, _name, dtype):
        with self.assertRaisesRegex(ValueError, "Unsupported sample_cost_field"):
            DataBalanceHandle._validate_config(
                data_pb2.DataConfig(sample_cost_field="cost"),
                pa.schema([("cost", dtype)]),
            )

    def test_read_plan_error(self):
        with self.assertRaisesRegex(NotImplementedError, "does not support read plans"):
            BaseReader("", 4).create_read_plan(0, 2, 1)

    def test_single_rank_passthrough(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, test_dir)
        path = os.path.join(test_dir, "data.parquet")
        pq.write_table(pa.table({"raw_c": range(9), "label": range(9)}), path)
        config = sample_data_config(
            data_pb2.ParquetDataset,
            "BATCH",
            0,
            shuffle=False,
            is_rank_cost_balance=True,
            in_order=False,
            pin_memory=False,
        )
        with mock.patch.object(DataBalanceHandle, "_validate_config") as validate:
            loader = create_dataloader(config, raw_c_features(), path)
            self.assertIsNone(loader.dataset._batch_service)
            self.assertEqual(
                sum(len(batch.labels["label"]) for batch in loader.get_iterator()), 9
            )
            validate.assert_not_called()
        config.shuffle = True
        config.shuffle_mode = "SAMPLE_ROLLING"
        loader = create_dataloader(config, raw_c_features(), path)
        iterator = loader.get_iterator()
        try:
            self.assertIs(loader.dataset._batch_service, loader.dataset._sample_shuffle)
            self.assertEqual(sum(len(batch.labels["label"]) for batch in iterator), 9)
        finally:
            stop_sample(loader, iterator)


def _fail_reader():
    raise ValueError("injected reader failure")


def _balance_rank(rank, world_size, root, run_name, scenario, num_workers, epochs):
    mp.set_start_method("fork", force=True)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["PROCESS_GROUP_TIMEOUT_SECONDS"] = "30"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root}/{run_name}.store",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    is_csv = scenario.startswith("csv")
    config = sample_data_config(
        data_pb2.CsvDataset if is_csv else data_pb2.ParquetDataset,
        "SAMPLE_ROLLING"
        if scenario == "rolling"
        else "SAMPLE_WINDOW"
        if scenario == "window"
        else "BATCH",
        num_workers,
        batch_size=4,
        shuffle=scenario in ("rolling", "window", "batch_shuffle"),
        sample_cost_field="cost",
        is_rank_cost_balance=True,
        pin_memory=False,
        with_header=is_csv,
        min_batch_size=3 if scenario == "min_batch" else 0,
        drop_remainder=scenario == "drop",
    )
    if is_csv:
        config.input_fields.extend(
            [
                data_pb2.Field(input_name="raw_c", input_type=data_pb2.INT64),
                data_pb2.Field(input_name="label", input_type=data_pb2.INT64),
                data_pb2.Field(input_name="cost", input_type=data_pb2.DOUBLE),
            ]
        )
    checkpoint_dir = os.path.join(root, "checkpoint")
    checkpoint_state = (
        checkpoint_util.restore_dataloader_state(checkpoint_dir)
        if scenario == "resume"
        else None
    )
    original_exchange = CrossRankExchanger.exchange
    original_plan = ParquetReader.create_read_plan
    input_steps = []

    def exchange(exchanger, batch, failed=False):
        balanced = original_exchange(exchanger, batch, failed)
        if balanced is not None:
            input_steps.append(batch.column("raw_c").to_pylist())
        return balanced

    def read_plan(reader, *args):
        plan = original_plan(reader, *args)
        if scenario == "reader_error" and rank == 0:
            plan.tasks[0].fn = _fail_reader
            plan.tasks[0].kwargs = {}
        return plan

    result = {"epochs": [], "error": None}
    loader = iterator = None
    try:
        metadata_pg = dist_util.get_dataset_process_group(world_size)
        balance_pg = dist_util.get_dataset_process_group(world_size, tag="balance")
        assert metadata_pg is not balance_pg
        assert balance_pg is dist_util.get_dataset_process_group(
            world_size, tag="balance"
        )
        with (
            mock.patch.object(CrossRankExchanger, "exchange", exchange),
            mock.patch.object(ParquetReader, "create_read_plan", read_plan),
        ):
            loader = create_dataloader(
                config,
                raw_c_features(),
                os.path.join(root, "*.csv" if is_csv else "*.parquet"),
                checkpoint_state=checkpoint_state,
            )
            for _ in range(epochs):
                input_steps.clear()
                iterator = loader.get_iterator()
                output_steps = []
                state = {}
                for batch in iterator:
                    output_steps.append(
                        [int(value) for value in batch.to_dict()["raw_c.values"]]
                    )
                    checkpoint_util.update_dataloder_state(state, batch.checkpoint_info)
                    if scenario == "checkpoint" and len(output_steps) == 3:
                        checkpoint_util.save_dataloader_state(checkpoint_dir, state)
                        break
                result["epochs"].append(
                    {
                        "inputs": input_steps[: len(output_steps)],
                        "outputs": output_steps,
                    }
                )
            thread = loader.dataset._batch_service._thread
            stop_sample(loader, iterator)
            loader = None
            assert not thread.is_alive(), "balance thread leaked after shutdown"
            assert not mp.active_children(), "reader or dataloader process leaked"
    except RuntimeError as error:
        if scenario not in ("cost_error", "reader_error"):
            raise
        result["error"] = str(error)
    finally:
        if loader is not None:
            stop_sample(loader, iterator)
        dist.destroy_process_group()
    with open(os.path.join(root, f"{run_name}.{rank}.json"), "w") as output:
        json.dump(result, output)


def _exchange_rank(rank, root):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root}/exchange.store",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    case = unittest.TestCase()
    try:
        schema = pa.schema(
            [
                ("id", pa.int64()),
                ("cost", pa.float64()),
                ("nested", pa.list_(pa.string())),
            ]
        )
        exchanger = CrossRankExchanger(schema, rank, 2, "cost", dist.group.WORLD)
        for costs in (
            [0.0, 0.0],
            [1.0, 1.0],
            [100.0, 100.0] if rank == 0 else [1.0, 1.0],
        ):
            batch = pa.record_batch(
                [[rank * 2, rank * 2 + 1], costs, [["a", None], None]], schema=schema
            )
            result = exchanger.exchange(batch)
            case.assertEqual(result.num_rows, 2)
            values = [None, None]
            dist.all_gather_object(values, result.to_pylist())
            rows = sorted(values[0] + values[1], key=lambda row: row["id"])
            case.assertEqual([row["id"] for row in rows], list(range(4)))
            case.assertEqual([row["nested"] for row in rows], [["a", None], None] * 2)
        tail = (
            pa.record_batch([[rank * 2], [1.0], [None]], schema=schema)
            if rank
            else batch
        )
        case.assertEqual(exchanger.exchange(tail).num_rows, tail.num_rows)
        case.assertIsNone(exchanger.exchange(None if rank == 0 else batch))
        with case.assertRaisesRegex(RuntimeError, "Peer rank failed"):
            exchanger.exchange(batch, failed=rank == 0)
        invalid = (
            batch.set_column(1, "cost", pa.array([float("nan"), 1.0]))
            if rank == 0
            else batch
        )
        with case.assertRaisesRegex(RuntimeError, "Peer rank failed"):
            exchanger.exchange(invalid)
    finally:
        dist.destroy_process_group()


class DataBalanceIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.test_dir = os.path.abspath(make_test_dir())
        self.addCleanup(shutil.rmtree, self.test_dir)

    def _write_data(self, rows=64, csv_rows=None, invalid=False):
        sizes = (
            csv_rows
            if csv_rows is not None
            else [rows // 4] * 3 + [rows - 3 * (rows // 4)]
        )
        start = 0
        self.costs = {}
        for index, size in enumerate(sizes):
            ids = list(range(start, start + size))
            costs = [100.0 if value < rows // 2 else 1.0 for value in ids]
            self.costs.update(zip(ids, costs))
            if invalid and index == 0:
                costs[0] = float("nan")
            table = pa.table({"raw_c": ids, "label": ids, "cost": costs})
            if csv_rows is None:
                pq.write_table(
                    table,
                    os.path.join(self.test_dir, f"{index}.parquet"),
                    row_group_size=5,
                )
            else:
                csv.write_csv(table, os.path.join(self.test_dir, f"{index}.csv"))
            start += size

    def _spawn(self, target, arguments):
        ctx = mp.get_context("spawn")
        processes = [ctx.Process(target=target, args=args) for args in arguments]
        try:
            for process in processes:
                process.start()
            deadline = time.monotonic() + 100
            for process in processes:
                process.join(max(0, deadline - time.monotonic()))
            self.assertFalse(
                any(process.is_alive() for process in processes),
                "distributed test deadlocked",
            )
            self.assertEqual(
                [process.exitcode for process in processes], [0] * len(processes)
            )
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join(timeout=5)

    def _run(self, scenario, workers=2, world_size=2, epochs=1, run_name=None):
        run_name = run_name or scenario
        self._spawn(
            _balance_rank,
            [
                (rank, world_size, self.test_dir, run_name, scenario, workers, epochs)
                for rank in range(world_size)
            ],
        )
        results = []
        for rank in range(world_size):
            with open(os.path.join(self.test_dir, f"{run_name}.{rank}.json")) as output:
                results.append(json.load(output))
        return results

    def _assert_steps(self, results, epoch=0):
        records = [result["epochs"][epoch] for result in results]
        self.assertEqual(len({len(record["outputs"]) for record in records}), 1)
        for step in range(len(records[0]["outputs"])):
            before = [record["inputs"][step] for record in records]
            after = [record["outputs"][step] for record in records]
            self.assertEqual(
                [len(batch) for batch in before], [len(batch) for batch in after]
            )
            self.assertEqual(sorted(sum(before, [])), sorted(sum(after, [])))
        return sum([sum(record["outputs"], []) for record in records], [])

    @parameterized.expand(
        [("fifo", 2), ("fifo", 0), ("rolling", 2), ("window", 2), ("batch_shuffle", 2)],
        name_func=parameterized_name_func,
    )
    def test_parquet_epochs(self, scenario, workers):
        self._write_data()
        results = self._run(scenario, workers=workers, epochs=2)
        for epoch in range(2):
            self.assertEqual(
                sorted(self._assert_steps(results, epoch)), list(range(64))
            )
        if scenario == "fifo":
            records = [result["epochs"][0] for result in results]
            for step in range(8):
                before = [
                    sum(self.costs[value] for value in record["inputs"][step])
                    for record in records
                ]
                after = [
                    sum(self.costs[value] for value in record["outputs"][step])
                    for record in records
                ]
                self.assertLess(max(after), max(before))

    @parameterized.expand(
        [("tail", 37, 37), ("drop", 37, 32), ("min_batch", 34, 32)],
        name_func=parameterized_name_func,
    )
    def test_parquet_tail(self, scenario, rows, expected):
        self._write_data(rows=rows)
        ids = self._assert_steps(self._run(scenario))
        self.assertEqual(len(ids), expected)
        self.assertEqual(len(set(ids)), expected)

    @parameterized.expand(
        [
            ("csv_equal", [16, 16], 32),
            ("csv_unequal", [10, 23], 22),
            ("csv_empty", [0, 8], 0),
        ],
        name_func=parameterized_name_func,
    )
    def test_csv_epochs(self, scenario, sizes, expected):
        self._write_data(rows=sum(sizes), csv_rows=sizes)
        results = self._run(scenario, workers=1, epochs=2)
        for epoch in range(2):
            ids = self._assert_steps(results, epoch)
            self.assertEqual(len(ids), expected)
            self.assertEqual(len(set(ids)), expected)
        self.assertEqual(
            sorted(self._assert_steps(results, 0)),
            sorted(self._assert_steps(results, 1)),
        )

    @parameterized.expand(
        [("cost_error",), ("reader_error",)],
        name_func=parameterized_name_func,
    )
    def test_peer_error(self, scenario):
        self._write_data(invalid=scenario == "cost_error")
        results = self._run(scenario)
        for result in results:
            self.assertIsNotNone(result["error"])
            self.assertRegex(result["error"], "Peer rank failed|balance service failed")

    @parameterized.expand(
        [("same", 2, 2), ("elastic", 3, 1)],
        name_func=parameterized_name_func,
    )
    def test_checkpoint_resume(self, _name, world_size, workers):
        self._write_data(rows=192)
        consumed = self._assert_steps(self._run("checkpoint"))
        self.assertEqual(len(consumed), 24)
        resumed = self._run("resume", world_size=world_size, workers=workers, epochs=2)
        remaining = self._assert_steps(resumed)
        self.assertEqual(sorted(consumed + remaining), list(range(192)))
        self.assertTrue(set(consumed).isdisjoint(remaining))
        self.assertEqual(sorted(self._assert_steps(resumed, 1)), list(range(192)))

    def test_exchange_protocol(self):
        self._spawn(_exchange_rank, [(rank, self.test_dir) for rank in range(2)])


if __name__ == "__main__":
    unittest.main()
