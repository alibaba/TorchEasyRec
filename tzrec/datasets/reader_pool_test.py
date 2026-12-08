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

import multiprocessing as mp
import os
import time
import unittest
from unittest import mock

import pyarrow as pa
from parameterized import parameterized

from tzrec.datasets.reader_pool import (
    ReaderPool,
    ReadPlan,
    ReadTask,
    _concat_batches,
    build_pass_plans,
    make_sample_table_schema,
)
from tzrec.datasets.utils import CKPT_ROW_IDX, CKPT_SOURCE_ID, DATA_TIMESTAMP
from tzrec.utils.test_util import parameterized_name_func

_BATCH = pa.record_batch({"id": [0, 1], "text": [None, "value"]})


def _read_batches(failure=None):
    if failure == "exit":
        os._exit(7)
    yield from (_BATCH.slice(0, 1), _BATCH.slice(1))
    if failure:
        raise ValueError("reader failure")


class ReaderPoolTest(unittest.TestCase):
    def test_plan_schema_and_concat(self):
        tasks = [ReadTask(_read_batches, reader_id=index) for index in (1, 0, 1)]
        plan = ReadPlan(tasks, _BATCH.schema, True, 6, 3)
        self.assertEqual(plan.tasks_by_reader(), [[tasks[1]], [tasks[0], tasks[2]], []])
        schema = make_sample_table_schema(_BATCH.schema)
        self.assertEqual(
            schema,
            _BATCH.schema.append(pa.field(CKPT_SOURCE_ID, pa.string())).append(
                pa.field(CKPT_ROW_IDX, pa.int64())
            ),
        )
        self.assertEqual(
            make_sample_table_schema(_BATCH.schema, with_timestamp=True),
            schema.append(pa.field(DATA_TIMESTAMP, pa.float64())),
        )
        self.assertTrue(_concat_batches(list(_read_batches())).equals(_BATCH))

    @parameterized.expand(
        [("fresh", None), ("resume", {"source:0": 1})],
        name_func=parameterized_name_func,
    )
    def test_pass_plans(self, _name, state):
        first = ReadPlan([], _BATCH.schema, True, 1, 2)
        full = ReadPlan([], _BATCH.schema, True, 2, 2)
        reader = mock.Mock(_checkpoint_state=state)
        reader.create_read_plan.side_effect = [first, full]
        resumed, subsequent = build_pass_plans(reader, 1, 3, 2)
        self.assertIs(resumed, first)
        self.assertIs(subsequent, full if state else first)
        self.assertEqual(
            reader.create_read_plan.call_args_list,
            [mock.call(1, 3, 2)] * (2 if state else 1),
        )
        self.assertEqual(
            reader.load_state_dict.call_args_list, [mock.call(None)] if state else []
        )

    @parameterized.expand(
        [
            ("passes", None, 2, None),
            ("too_few", None, 3, "expected 3"),
            ("too_many", None, 1, "more than the planned"),
            ("exception", "raise", 2, "reader.*failed|exited unexpectedly"),
            ("exit", "exit", 2, "exited unexpectedly.*7"),
        ],
        name_func=parameterized_name_func,
    )
    def test_reading_and_stop(self, _name, failure, planned_rows, error):
        pool = ReaderPool(1, 0, mp.get_context("fork").Event())
        plan = ReadPlan(
            [ReadTask(_read_batches, {"failure": failure})],
            _BATCH.schema,
            True,
            planned_rows,
            1,
        )
        try:
            pool._start_readers()
            pid = pool._readers[0].pid
            for _ in range(1 if error else 2):
                pool.start_pass(plan)
                rows, deadline = [], time.monotonic() + 5
                while not pool.verified and pool.error is None:
                    self.assertLess(time.monotonic(), deadline, "reader pool stalled")
                    batch = pool.poll(timeout=0.1)
                    if batch is not None:
                        rows.extend(batch.to_pylist())
                if error:
                    self.assertRegex(pool.error or "", error)
                    self.assertFalse(pool.verified)
                else:
                    self.assertEqual(rows, _BATCH.to_pylist())
                    self.assertTrue(pool.input_done)
                    self.assertEqual(pool._readers[0].pid, pid)
        finally:
            pool.stop()
            self.assertFalse(any(reader.is_alive() for reader in pool._readers))
