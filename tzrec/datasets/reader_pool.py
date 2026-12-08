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

"""Shared multi-process execution of rank-local read plans."""

import multiprocessing as mp
import os
import queue
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import pyarrow as pa

from tzrec.datasets.utils import CKPT_ROW_IDX, CKPT_SOURCE_ID, DATA_TIMESTAMP
from tzrec.utils.logging_util import logger

_INPUT_QUEUE_BATCHES_PER_READER = 2
_READER_GRACEFUL_STOP_SECS = 6.0
_READER_FORCED_STOP_SECS = 2.0
_DATA = "DATA"
_EOF = "EOF"
_ERROR = "ERROR"


def make_sample_table_schema(
    reader_schema: pa.Schema, with_timestamp: bool = False
) -> pa.Schema:
    """Schema of a raw batch travelling through the sample pool.

    Sources without event time only carry position metadata; sources that
    declare event time add ``DATA_TIMESTAMP`` explicitly.
    """
    fields = list(reader_schema) + [
        pa.field(CKPT_SOURCE_ID, pa.string()),
        pa.field(CKPT_ROW_IDX, pa.int64()),
    ]
    if with_timestamp:
        fields.append(pa.field(DATA_TIMESTAMP, pa.float64()))
    return pa.schema(fields)


@dataclass
class ReadTask:
    """One module-level read function and its picklable parameters.

    The reader process calls ``fn(**kwargs)``; ``fn`` must be a module-level
    generator function so that the plan can be pickled to the spawned
    coordinator. It yields ``pa.RecordBatch`` objects and ends normally when
    its data is exhausted.

    Args:
        fn: module-level read generator.
        kwargs: serializable arguments of ``fn``.
        reader_id: reader process slot that runs this task.
    """

    fn: Callable[..., Iterator[pa.RecordBatch]]
    kwargs: Dict[str, Any] = field(default_factory=dict)
    reader_id: int = 0


@dataclass
class ReadPlan:
    """The rank-local read plan handed to the coordinator.

    Args:
        tasks: read tasks, each assigned to one reader slot.
        schema: exact schema of the raw batches the tasks yield.
        is_finite: whether every task ends after a bounded amount of data.
        planned_rows: exact row count this plan allocates, already rank-aligned
            and tail-trimmed by the reader, or None when the source cannot
            know it before reading (e.g. csv).
        num_readers: number of reader processes to fork.
    """

    tasks: List[ReadTask]
    schema: pa.Schema
    is_finite: bool
    planned_rows: Optional[int]
    num_readers: int

    def tasks_by_reader(self) -> List[List[ReadTask]]:
        """Group tasks by their reader slot."""
        grouped: List[List[ReadTask]] = [[] for _ in range(self.num_readers)]
        for task in self.tasks:
            grouped[task.reader_id].append(task)
        return grouped


def _conform_batch(batch: pa.RecordBatch, schema: pa.Schema) -> pa.RecordBatch:
    """Reorder and cast a raw batch to the plan schema.

    Sources may expose the same columns in another order or with different
    nested nullability; the coordinator decodes with the plan schema, so the
    serialized batch must match it exactly.
    """
    if batch.schema.names != schema.names:
        batch = batch.select(schema.names)
    if [f.type for f in batch.schema] != [f.type for f in schema]:
        batch = batch.cast(pa.schema([pa.field(f.name, f.type) for f in schema]))
    return batch


def _concat_batches(batches: List[pa.RecordBatch]) -> pa.RecordBatch:
    """Concatenate same-schema record batches into one batch."""
    table = pa.Table.from_batches(batches).combine_chunks()
    return table.to_batches(max_chunksize=table.num_rows)[0]


def build_pass_plans(
    reader: Any, rank: int, world_size: int, num_readers: int
) -> Tuple[ReadPlan, ReadPlan]:
    """Build the resumed first pass and the full plan for subsequent epochs."""
    first_plan = reader.create_read_plan(rank, world_size, num_readers)
    if first_plan.is_finite and reader._checkpoint_state:
        reader.load_state_dict(None)
        full_plan = reader.create_read_plan(rank, world_size, num_readers)
    else:
        full_plan = first_plan
    return first_plan, full_plan


class ReaderPool:
    """Own reader processes, pass dispatch, row verification and shutdown.

    Readers preserve each task's row order and report EOF once per pass.
    Callers poll batches until input_done, checking error before consuming.

    Args:
        num_readers: number of reader processes on this rank.
        rank: trainer rank, used in error logs.
        stop_event: shared shutdown signal.
        cancel_event: optional signal for an abandoned consumer.
        input_batches_per_reader: bounded queue capacity per reader.
    """

    def __init__(
        self,
        num_readers: int,
        rank: int,
        stop_event: Any,
        cancel_event: Optional[Any] = None,
        input_batches_per_reader: int = _INPUT_QUEUE_BATCHES_PER_READER,
    ) -> None:
        self._rank = rank
        self._stop_event = stop_event
        self._ctx = mp.get_context("fork")
        self._cancel_event = cancel_event or self._ctx.Event()
        self._reader_stop = self._ctx.Event()
        self._readers: List[Any] = []
        self._input_q = self._ctx.Queue(maxsize=input_batches_per_reader * num_readers)
        self._task_queues = [self._ctx.Queue(maxsize=1) for _ in range(num_readers)]
        self._rows_read = 0
        self._eof_readers: set[int] = set()
        self._verified = False
        self._error: Optional[str] = None

    def start(self) -> None:
        """Start all reader slots before dispatching any tasks."""
        self._start_readers()

    def start_pass(self, plan: ReadPlan) -> None:
        """Reset counters and dispatch one pass to the persistent readers."""
        self._plan = plan
        self._rows_read = 0
        self._eof_readers = set()
        self._verified = False
        grouped = plan.tasks_by_reader()
        for i, task_q in enumerate(self._task_queues):
            task_q.put((grouped[i], plan.schema))

    @property
    def input_done(self) -> bool:
        """Whether every reader has reported EOF for this pass."""
        return len(self._eof_readers) >= self._plan.num_readers

    @property
    def verified(self) -> bool:
        """Whether finite EOF and the expected row count have been verified."""
        return self._verified

    @property
    def error(self) -> Optional[str]:
        """The first reader or row-count failure, if any."""
        return self._error

    def _fail(self, message: str) -> None:
        """Record the first fatal reader failure."""
        if self._error is None:
            self._error = message

    def stop(self) -> None:
        """Stop and reap the readers without waiting for abandoned queue feeds."""
        self._reader_stop.set()
        self._input_q.cancel_join_thread()
        for task_q in self._task_queues:
            task_q.cancel_join_thread()
        self._shutdown_readers()

    def _start_readers(self) -> None:
        """Fork the reader processes."""
        # Fork before any queue puts can start feeder threads.
        pid = os.getpid()
        for i, task_q in enumerate(self._task_queues):
            p = self._ctx.Process(
                target=_reader_process_main,
                args=(
                    i,
                    self._rank,
                    task_q,
                    self._input_q,
                    self._stop_event,
                    self._cancel_event,
                    self._reader_stop,
                    pid,
                ),
                daemon=True,
                name=f"tzrec-sample-reader-{i}",
            )
            p.start()
            self._readers.append(p)

    def _check_eof(self) -> None:
        """Fail on any EOF for infinite sources; verify finite row counts."""
        if not self._plan.is_finite:
            self._fail("readers ended for a non-finite sample shuffle source")
            return
        if len(self._eof_readers) < self._plan.num_readers:
            return
        expected = self._plan.planned_rows
        if expected is not None and self._rows_read != expected:
            self._fail(
                f"read {self._rows_read} rows but the read plan expected {expected}"
            )
            return
        self._verified = True

    def poll(self, timeout: float = 0.01) -> Optional[pa.RecordBatch]:
        """Receive one reader batch, checking failures and the planned row count.

        Args:
            timeout: seconds to wait for input. Use 0 for a non-blocking read.

        Returns:
            A decoded batch, or None for an EOF, failure or timeout.
        """
        # NOTE: Reading a dead reader's truncated frame can block forever.
        self._check_readers()
        if self._error is not None:
            return None
        try:
            if timeout > 0:
                msg = self._input_q.get(timeout=timeout)
            else:
                msg = self._input_q.get_nowait()
        except queue.Empty:
            return None
        kind = msg[0]
        if kind == _DATA:
            rb = pa.ipc.read_record_batch(msg[2], self._plan.schema)
            self._rows_read += rb.num_rows
            expected = self._plan.planned_rows
            if expected is not None and self._rows_read > expected:
                self._fail(
                    f"read more than the planned {expected} rows; "
                    "the input changed during the run"
                )
                return None
            return rb
        elif kind == _EOF:
            self._eof_readers.add(msg[1])
            self._check_eof()
        elif kind == _ERROR:
            self._fail(f"reader {msg[1]} failed: {msg[2]}")
        return None

    def _check_readers(self) -> None:
        """Fail when a reader died; the error propagates to the consumers.

        Readers wait for their next delivery after a pass instead of
        exiting, so a dead reader is always abnormal: one killed mid-write
        can even leave a truncated frame behind, whose input must never
        be read again. The service fails instead.
        """
        for p in self._readers:
            if p.is_alive():
                continue
            self._fail(f"sample-shuffle reader exited unexpectedly (code {p.exitcode})")
            return

    def _shutdown_readers(self) -> None:
        """Reap all readers: one shared graceful deadline, then a forced one.

        Readers watch the stop/cancel/reader-stop events (clean shutdown) or
        their parent pid (coordinator death), so nothing needs signaling here.
        """
        deadline = time.monotonic() + _READER_GRACEFUL_STOP_SECS
        for p in self._readers:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            p.join(timeout=remaining)
        deadline = time.monotonic() + _READER_FORCED_STOP_SECS
        for p in self._readers:
            if p.is_alive():
                p.terminate()
        for p in self._readers:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            p.join(timeout=remaining)


def _reader_process_main(
    reader_id: int,
    rank: int,
    task_q: Any,
    input_q: Any,
    stop_event: Any,
    cancel_event: Any,
    reader_stop: Any,
    coordinator_pid: int,
) -> None:
    """Run one reader slot for the whole lifetime of the service.

    Waits for a (tasks, schema) delivery on its capacity-1 task queue,
    streams the tasks' batches to the coordinator and ends each delivery
    with one EOF marker, then waits for the next one. A task failure
    flushes an ERROR marker and ends the process: it is fatal for the
    whole service. Only stop/cancel or a dead coordinator may drop data.
    """

    def _stopped() -> bool:
        return (
            stop_event.is_set()
            or cancel_event.is_set()
            or reader_stop.is_set()
            or os.getppid() != coordinator_pid
        )

    def _put(item: Tuple) -> bool:
        while not _stopped():
            try:
                input_q.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    error_flushed = False
    try:
        while True:
            while True:
                if _stopped():
                    return
                try:
                    tasks, schema = task_q.get(timeout=0.5)
                    break
                except queue.Empty:
                    continue
            for task in tasks:
                if _stopped():
                    return
                for batch in task.fn(**task.kwargs):
                    if _stopped():
                        return
                    if batch.num_rows == 0:
                        continue
                    batch = _conform_batch(batch, schema)
                    if not _put((_DATA, reader_id, batch.serialize().to_pybytes())):
                        return
            if not _put((_EOF, reader_id)):
                return
    except BaseException:
        logger.error(
            f"[rank={rank}] sample-shuffle reader {reader_id} failed", exc_info=True
        )
        error_flushed = _put((_ERROR, reader_id, traceback.format_exc()))
    finally:
        if error_flushed:
            input_q.close()
            input_q.join_thread()
        else:
            input_q.cancel_join_thread()
