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
import pyarrow.parquet as pq
from parameterized import parameterized
from torch import distributed as dist

from tzrec.datasets.data_balance import CrossRankExchanger, DataBalanceHandle, RowBuffer
from tzrec.datasets.dataset import create_dataloader
from tzrec.datasets.parquet_dataset import _reader_iter
from tzrec.protos import data_pb2
from tzrec.tests.utils import raw_c_features, sample_data_config, stop_sample
from tzrec.utils import checkpoint_util
from tzrec.utils.test_util import make_test_dir, parameterized_name_func


class DataBalanceTest(unittest.TestCase):
    def test_row_buffer(self):
        source = pa.record_batch({"id": range(9)})
        pool = RowBuffer()
        pool.add(source.slice(0, 3))
        self.assertIsNone(pool.emit(4))
        first = pool.emit(2)
        self.assertTrue(first.equals(source.slice(0, 2)))
        self.assertEqual(
            first.column(0).buffers()[1].address,
            source.column(0).buffers()[1].address,
        )
        pool.add(source.slice(3))
        self.assertTrue(pool.emit(7, drain=True).equals(source.slice(2)))
        self.assertEqual(pool.total_rows, 0)
        self.assertIsNone(pool.emit(1))

    @parameterized.expand(
        [
            ("batch_cost_size", {"batch_cost_size": 10}),
            ("in_order", {"in_order": False}),
            ("sample_cost_field", {"sample_cost_field": "missing"}),
        ],
        name_func=parameterized_name_func,
    )
    def test_config(self, error, overrides):
        config = data_pb2.DataConfig(**({"sample_cost_field": "cost"} | overrides))
        reader = mock.Mock(schema=pa.schema([("cost", pa.float64())]))
        with self.assertRaisesRegex(ValueError, error):
            DataBalanceHandle(reader, config, 1, 0, 2, None)

    @parameterized.expand(
        [
            ("integer", [3, None, 0], [3, 0, 0]),
            ("float", [1.5, None], [1.5, 0]),
            ("list", [[1, None], None, []], [2, 0, 0]),
            ("string", ["abc", "中文", None, ""], [3, 2, 0, 0]),
            ("negative", [-1.0], None),
            ("nan", [float("nan")], None),
            ("infinite", [float("inf")], None),
            ("unsupported", [True], None),
        ],
        name_func=parameterized_name_func,
    )
    def test_costs(self, _name, values, expected):
        batch = pa.record_batch({"cost": values})
        exchanger = CrossRankExchanger(batch.schema, "cost", None)
        if expected is None:
            with self.assertRaisesRegex(
                ValueError, "Non-finite or negative|Unsupported"
            ):
                exchanger._get_sample_costs(batch)
        else:
            np.testing.assert_array_equal(exchanger._get_sample_costs(batch), expected)

    @parameterized.expand(
        [
            ("tail", [20, 10, 5, 2, 1], [2, 3], [[0, 4], [1, 2, 3]]),
            ("ties", [1] * 6, [3, 3], [[0, 2, 4], [1, 3, 5]]),
            ("zero", [0] * 6, [3, 3], [[0, 1, 2], [3, 4, 5]]),
        ],
        name_func=parameterized_name_func,
    )
    def test_assign_ranks(self, _name, costs, capacities, expected):
        result = CrossRankExchanger._assign_ranks(
            np.asarray(costs, dtype=float), capacities
        )
        self.assertEqual([bucket.tolist() for bucket in result], expected)


def _fail_reader(**kwargs):
    raise ValueError("injected reader failure")


def _balance_rank(rank, world_size, root, scenario, workers, epochs):
    mp.set_start_method("fork", force=True)
    os.environ.update(
        RANK=str(rank), WORLD_SIZE=str(world_size), PROCESS_GROUP_TIMEOUT_SECONDS="30"
    )
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root}/{scenario}.store",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    config = sample_data_config(
        data_pb2.ParquetDataset,
        "SAMPLE_ROLLING" if scenario == "rolling" else "BATCH",
        workers,
        batch_size=4,
        shuffle=scenario == "rolling",
        sample_cost_field="cost",
        is_rank_cost_balance=True,
        pin_memory=False,
        drop_remainder=scenario == "drop",
    )
    checkpoint_dir = os.path.join(root, "checkpoint")
    original_exchange = CrossRankExchanger.exchange
    inputs, result = [], {"epochs": [], "error": None}

    def exchange(exchanger, batch):
        balanced = original_exchange(exchanger, batch)
        if balanced is not None:
            inputs.append(batch.column("raw_c").to_pylist())
        return balanced

    loader = iterator = None
    try:
        with (
            mock.patch.object(CrossRankExchanger, "exchange", exchange),
            mock.patch(
                "tzrec.datasets.parquet_dataset._reader_iter",
                _fail_reader
                if scenario == "reader_error" and rank == 0
                else _reader_iter,
            ),
        ):
            loader = create_dataloader(
                config,
                raw_c_features(),
                os.path.join(root, "*.parquet"),
                checkpoint_state=checkpoint_util.restore_dataloader_state(
                    checkpoint_dir
                )
                if scenario == "resume"
                else None,
            )
            for _ in range(epochs):
                iterator = loader.get_iterator()
                outputs, state = [], {}
                for batch in iterator:
                    outputs.append(
                        [int(value) for value in batch.to_dict()["raw_c.values"]]
                    )
                    checkpoint_util.update_dataloder_state(state, batch.checkpoint_info)
                    if scenario == "checkpoint" and len(outputs) == 3:
                        checkpoint_util.save_dataloader_state(checkpoint_dir, state)
                        break
                result["epochs"].append((inputs[: len(outputs)], outputs))
                del inputs[: len(outputs)]
    except RuntimeError as error:
        if scenario not in ("cost_error", "reader_error"):
            raise
        result["error"] = str(error)
    finally:
        if loader is not None:
            thread = loader.dataset._batch_service._thread
            stop_sample(loader, iterator)
            assert not thread.is_alive(), "balance thread leaked"
        assert not mp.active_children(), "reader or dataloader process leaked"
        dist.destroy_process_group()
    with open(os.path.join(root, f"{scenario}.{rank}.json"), "w") as output:
        json.dump(result, output)


class DataBalanceIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.test_dir = os.path.abspath(make_test_dir())
        self.addCleanup(shutil.rmtree, self.test_dir)

    def _write_data(self, rows=64, invalid=False):
        self.costs = np.where(np.arange(rows) < rows // 2, 100.0, 1.0)
        costs = self.costs.copy()
        if invalid:
            costs[0] = float("nan")
        pq.write_table(
            pa.table({"raw_c": range(rows), "label": range(rows), "cost": costs}),
            os.path.join(self.test_dir, "data.parquet"),
            row_group_size=5,
        )

    def _run(self, scenario, workers=2, world_size=2, epochs=1):
        ctx = mp.get_context("spawn")
        processes = [
            ctx.Process(
                target=_balance_rank,
                args=(rank, world_size, self.test_dir, scenario, workers, epochs),
            )
            for rank in range(world_size)
        ]
        try:
            for process in processes:
                process.start()
            deadline = time.monotonic() + 100
            for process in processes:
                process.join(max(0, deadline - time.monotonic()))
            self.assertEqual(
                [process.exitcode for process in processes],
                [0] * world_size,
                "distributed test failed or deadlocked",
            )
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=5)
        results = []
        for rank in range(world_size):
            with open(os.path.join(self.test_dir, f"{scenario}.{rank}.json")) as output:
                results.append(json.load(output))
        if scenario.endswith("error"):
            for result in results:
                self.assertRegex(result["error"], "Peer rank failed")
            return []
        ids_by_epoch = []
        for epoch in range(epochs):
            records = [result["epochs"][epoch] for result in results]
            self.assertEqual(len({len(outputs) for _, outputs in records}), 1)
            ids = []
            for step in range(len(records[0][1])):
                before = [inputs[step] for inputs, _ in records]
                after = [outputs[step] for _, outputs in records]
                self.assertEqual(list(map(len, before)), list(map(len, after)))
                self.assertEqual(sorted(sum(before, [])), sorted(sum(after, [])))
                if scenario == "fifo":
                    self.assertLess(
                        max(sum(self.costs[batch]) for batch in after),
                        max(sum(self.costs[batch]) for batch in before),
                    )
                ids.extend(sum(after, []))
            ids_by_epoch.append(ids)
        return ids_by_epoch

    @parameterized.expand(
        [
            ("fifo", 64, 64),
            ("rolling", 64, 64),
            ("tail", 37, 37),
            ("drop", 37, 32),
        ],
        name_func=parameterized_name_func,
    )
    def test_epochs(self, scenario, rows, expected):
        self._write_data(rows)
        epochs = self._run(scenario, epochs=2)
        for ids in epochs:
            self.assertEqual(len(ids), expected)
            self.assertEqual(len(set(ids)), expected)
        self.assertEqual(sorted(epochs[0]), sorted(epochs[1]))
        if expected == rows:
            self.assertEqual(sorted(epochs[0]), list(range(rows)))

    @parameterized.expand(
        [("cost_error",), ("reader_error",)], name_func=parameterized_name_func
    )
    def test_peer_error(self, scenario):
        self._write_data(invalid=scenario == "cost_error")
        self._run(scenario)

    def test_checkpoint_elastic_resume(self):
        self._write_data(rows=192)
        consumed = self._run("checkpoint")[0]
        self.assertEqual(len(consumed), 24)
        remaining, full = self._run("resume", world_size=3, workers=0, epochs=2)
        self.assertEqual(sorted(consumed + remaining), list(range(192)))
        self.assertEqual(sorted(full), list(range(192)))


if __name__ == "__main__":
    unittest.main()
