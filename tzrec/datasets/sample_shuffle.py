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

"""Data-source agnostic per-rank sample-level shuffle.

A reader builds a ``ReadPlan`` of serializable tasks. The rank-local
``Coordinator`` starts once per dataloader and lives until training ends:
it forks one reader process per dataloader worker, delivers each pass's
tasks to them, decodes the incoming batches into a ``SamplePool`` and
serves shuffled batches on request. A finite pass ends when every consumer
was served END; the next GET then opens the next pass from the full read
plan. Workers talk to the coordinator with a small request/response
protocol; one bounded request queue is shared by every consumer and each
consumer owns a capacity-1 response queue, so a consumer has at most one
outstanding request.
"""

import atexit
import multiprocessing as mp
import os
import queue
import threading
import time
from collections import deque
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pyarrow as pa

from tzrec.constant import Mode
from tzrec.datasets.reader_pool import (
    _DATA as _DATA,
)
from tzrec.datasets.reader_pool import (
    _EOF as _EOF,
)
from tzrec.datasets.reader_pool import (
    _ERROR as _ERROR,
)
from tzrec.datasets.reader_pool import (
    _INPUT_QUEUE_BATCHES_PER_READER as _INPUT_QUEUE_BATCHES_PER_READER,
)
from tzrec.datasets.reader_pool import (
    ReaderPool,
    _concat_batches,
    build_pass_plans,
)
from tzrec.datasets.reader_pool import (
    ReadPlan as ReadPlan,
)
from tzrec.datasets.reader_pool import (
    ReadTask as ReadTask,
)
from tzrec.datasets.reader_pool import (
    _reader_process_main as _reader_process_main,
)
from tzrec.datasets.reader_pool import (
    make_sample_table_schema as make_sample_table_schema,
)
from tzrec.protos import data_pb2
from tzrec.utils.logging_util import logger

# Allow one pending GET and one CANCEL per consumer.
_REQUEST_QUEUE_PER_CONSUMER = 2
_LOOP_TICK_SECS = 0.1
_INPUT_TICK_SECS = 0.01
_WATCHDOG_TICK_SECS = 5.0
_STATS_LOG_INTERVAL_SECS = 60.0
_MERGE_BATCHES_PER_CHUNK = 2

_GET = "GET"
_CANCEL = "CANCEL"
_BATCH = "BATCH"
_END = "END"


def sample_shuffle_enabled(data_config: data_pb2.DataConfig, mode: Mode) -> bool:
    """Whether the sample-level shuffle path should serve this dataloader."""
    return (
        mode == Mode.TRAIN
        and data_config.shuffle
        and data_config.shuffle_mode in ("SAMPLE_WINDOW", "SAMPLE_ROLLING")
    )


def validate_sample_shuffle_config(data_config: data_pb2.DataConfig) -> None:
    """Validate the sample-level shuffle settings of a dataloader config.

    Args:
        data_config: dataloader config.

    Raises:
        ValueError: on invalid capacity or an unsupported batch_cost_size.
    """
    if data_config.batch_size <= 0 or data_config.shuffle_buffer_size <= 0:
        raise ValueError(
            "sample-level shuffle requires batch_size > 0 and "
            f"shuffle_buffer_size > 0, got {data_config.batch_size} and "
            f"{data_config.shuffle_buffer_size}"
        )
    if data_config.batch_cost_size > 0:
        raise ValueError(
            "sample-level shuffle always groups by batch_size and does not "
            "support batch_cost_size"
        )


class SamplePool:
    """Chunked raw-sample pool with sample-level shuffle.

    A NumPy arena of (chunk, row) pairs identifies the live samples.
    SAMPLE_WINDOW emits a frozen window in shuffled order while new rows
    accumulate for the next window. SAMPLE_ROLLING samples from the live
    pool each time it refills to capacity.

    ``emit`` normally waits until the pool reaches its capacity. With
    ``drain=True`` it only requires enough rows for the request, which lets
    a finite input end with a tail batch smaller than ``batch_size``.

    Checkpoint metadata columns (CKPT_SOURCE_ID/CKPT_ROW_IDX) and the
    event-time column ride through the pool together with the feature
    columns, so ``_build_batch`` can aggregate per-batch source offsets
    downstream.

    Args:
        capacity_rows: pool capacity in samples.
        mode: "SAMPLE_WINDOW" or "SAMPLE_ROLLING".
        rng: random source, injectable for tests.
        batch_size: optional training batch size. When set, a window freeze
            merges small chunks to about twice this many rows.
    """

    def __init__(
        self,
        capacity_rows: int,
        mode: str,
        rng: Optional[np.random.Generator] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        self.capacity_rows = capacity_rows
        self.mode = mode
        self.rng = rng if rng is not None else np.random.default_rng()
        self._merge_rows = (
            _MERGE_BATCHES_PER_CHUNK * batch_size if batch_size is not None else None
        )
        self._chunks: List[pa.RecordBatch] = []
        self._arena_chunk = np.empty(0, dtype=np.int32)
        self._arena_row = np.empty(0, dtype=np.int32)
        self.total_rows = 0
        self._dead_rows = 0
        self._frozen_chunk: Optional[np.ndarray] = None
        self._frozen_row: Optional[np.ndarray] = None
        self._frozen_pos = 0
        self.num_emits = 0
        self.num_compactions = 0
        self.rows_in = 0
        self.rows_out = 0

    def add(self, batch: pa.RecordBatch) -> None:
        """Add a decoded record batch to the pool."""
        n = batch.num_rows
        cid = len(self._chunks)
        self._chunks.append(batch)
        self._arena_chunk = np.concatenate(
            [self._arena_chunk, np.full(n, cid, dtype=np.int32)]
        )
        self._arena_row = np.concatenate(
            [self._arena_row, np.arange(n, dtype=np.int32)]
        )
        self.total_rows += n
        self.rows_in += n
        # Compaction would invalidate chunk indices held by a frozen window.
        if self._dead_rows > self.capacity_rows and self._frozen_chunk is None:
            self._compact()

    def emit(self, num_rows: int, drain: bool = False) -> Optional[pa.RecordBatch]:
        """Try to emit ``num_rows`` shuffled rows; None while the pool is short.

        Args:
            num_rows: requested rows. It may be smaller than ``batch_size``
                for a tail batch.
            drain: accept the request once the pool has ``num_rows`` rows
                instead of waiting for a full pool. Callers use it when no
                more rows can arrive to fill the pool.

        Returns:
            a batch of exactly ``num_rows`` rows, or None.
        """
        if self.mode == "SAMPLE_WINDOW":
            return self._emit_window(num_rows, drain)
        return self._emit_rolling(num_rows, drain)

    def discard(self) -> None:
        """Drop every live row without emitting it."""
        self._chunks = []
        self._arena_chunk = np.empty(0, dtype=np.int32)
        self._arena_row = np.empty(0, dtype=np.int32)
        self._frozen_chunk = None
        self._frozen_row = None
        self._frozen_pos = 0
        self.total_rows = 0
        self._dead_rows = 0

    def _emit_window(self, num_rows: int, drain: bool) -> Optional[pa.RecordBatch]:
        """Fixed-window emit: freeze, permute, then serve the request."""
        while True:
            if self._frozen_chunk is not None:
                n = len(self._frozen_chunk)
                if self._frozen_pos + num_rows <= n:
                    sel = slice(self._frozen_pos, self._frozen_pos + num_rows)
                    self._frozen_pos += num_rows
                    batch = self._gather(self._frozen_chunk[sel], self._frozen_row[sel])
                    self._remove_from_live(batch.num_rows)
                    return batch
                leftover = slice(self._frozen_pos, n)
                if self._frozen_pos < n:
                    self._arena_chunk = np.concatenate(
                        [self._arena_chunk, self._frozen_chunk[leftover]]
                    )
                    self._arena_row = np.concatenate(
                        [self._arena_row, self._frozen_row[leftover]]
                    )
                self._frozen_chunk = None
                self._frozen_row = None
                if self._dead_rows > self.capacity_rows:
                    self._compact()
                continue
            if drain:
                if self.total_rows < num_rows:
                    return None
            elif self.total_rows < self.capacity_rows:
                return None
            merge_rows = self._merge_rows
            if merge_rows is not None:
                self._merge_chunks(merge_rows)
            n_freeze = self.total_rows
            perm = self.rng.permutation(n_freeze)
            self._frozen_chunk = self._arena_chunk[perm]
            self._frozen_row = self._arena_row[perm]
            self._arena_chunk = np.empty(0, dtype=np.int32)
            self._arena_row = np.empty(0, dtype=np.int32)
            self._frozen_pos = 0

    def _emit_rolling(self, num_rows: int, drain: bool) -> Optional[pa.RecordBatch]:
        """Rolling-pool emit: draw a random sample from the refilled pool."""
        if drain:
            if self.total_rows < num_rows:
                return None
        elif self.total_rows < self.capacity_rows:
            return None
        sel = self.rng.choice(len(self._arena_chunk), size=num_rows, replace=False)
        batch = self._gather(self._arena_chunk[sel], self._arena_row[sel])
        keep = np.ones(len(self._arena_chunk), dtype=bool)
        keep[sel] = False
        self._arena_chunk = self._arena_chunk[keep]
        self._arena_row = self._arena_row[keep]
        self._remove_from_live(batch.num_rows)
        return batch

    def _gather(self, sel_chunk: np.ndarray, sel_row: np.ndarray) -> pa.RecordBatch:
        """Materialize selected rows into one batch, keeping the sampled order.

        Rows are read chunk by chunk to batch the ``take`` calls; the
        concatenated result is then permuted back to the order of ``sel``.
        """
        order = np.argsort(sel_chunk, kind="stable")
        sorted_cids = sel_chunk[order]
        sorted_rows = sel_row[order]
        uniq, starts, counts = np.unique(
            sorted_cids, return_index=True, return_counts=True
        )
        out_batches = []
        for u, s, c in zip(uniq, starts, counts):
            out_batches.append(
                self._chunks[int(u)].take(
                    pa.array(sorted_rows[s : s + c].astype(np.int64))
                )
            )
        batch = pa.Table.from_batches(out_batches).combine_chunks()
        if not np.array_equal(order, np.arange(batch.num_rows)):
            batch = batch.take(pa.array(np.argsort(order).astype(np.int64)))
        return batch.to_batches(max_chunksize=batch.num_rows)[0]

    def _remove_from_live(self, n: int) -> None:
        """Account emitted rows; they stay as dead rows in chunk buffers."""
        self.total_rows -= n
        self.rows_out += n
        self.num_emits += 1
        self._dead_rows += n

    def _compact(self) -> None:
        """Physically drop taken rows and dead chunk slots, rebuild densely.

        Only runs while no window is frozen: frozen rows reference chunk
        positions that compaction would move. Chunk lists are rebuilt with
        live chunks only, so their size stays proportional to the number of
        live chunks rather than the number of tables ever received.
        """
        order = np.argsort(self._arena_chunk, kind="stable")
        arena_c = self._arena_chunk[order]
        arena_r = self._arena_row[order]
        uniq, starts, counts = np.unique(arena_c, return_index=True, return_counts=True)
        new_chunks: List[pa.RecordBatch] = []
        for u, st, c in zip(uniq, starts, counts):
            cid = int(u)
            rows = arena_r[st : st + c]
            sorted_rows = np.sort(rows)
            chunk = self._chunks[cid]
            if len(rows) != chunk.num_rows:
                chunk = chunk.take(pa.array(sorted_rows.astype(np.int64)))
            id_map = len(new_chunks)
            new_chunks.append(chunk)
            # searchsorted maps source row indices into the compacted chunk.
            arena_c[st : st + c] = id_map
            arena_r[st : st + c] = np.searchsorted(sorted_rows, rows)
        # Sampling does not depend on the arena's row order.
        self._chunks = new_chunks
        self._arena_chunk = arena_c
        self._arena_row = arena_r
        self._dead_rows = 0
        self.num_compactions += 1

    def _merge_chunks(self, merge_rows: int) -> None:
        """Merge live rows into chunks of about ``merge_rows`` rows.

        Each arena position must still identify the same sample after merging.
        """
        order = np.argsort(self._arena_chunk, kind="stable")
        sorted_c = self._arena_chunk[order]
        sorted_r = self._arena_row[order]
        uniq, starts, counts = np.unique(
            sorted_c, return_index=True, return_counts=True
        )
        new_chunks: List[pa.RecordBatch] = []
        parts: List[pa.RecordBatch] = []
        part_start = 0
        part_rows = 0

        def _flush_parts(end: int) -> None:
            nonlocal part_start, part_rows
            sorted_c[part_start:end] = len(new_chunks)
            sorted_r[part_start:end] = np.arange(end - part_start, dtype=np.int32)
            new_chunks.append(_concat_batches(parts))
            part_start = end
            part_rows = 0
            parts.clear()

        for u, st, c in zip(uniq, starts, counts):
            chunk = self._chunks[int(u)]
            if c == chunk.num_rows and c >= merge_rows:
                # Reusing the chunk preserves its row offsets.
                if parts:
                    _flush_parts(st)
                sorted_c[st : st + c] = len(new_chunks)
                new_chunks.append(chunk)
                part_start = st + c
                continue
            rows = sorted_r[st : st + c]
            if c == chunk.num_rows and np.array_equal(rows, np.arange(c)):
                parts.append(chunk)
            else:
                parts.append(chunk.take(pa.array(rows.astype(np.int64))))
            part_rows += c
            if part_rows >= merge_rows:
                _flush_parts(st + c)
        if parts:
            _flush_parts(len(sorted_c))
        self._chunks = new_chunks
        self._arena_chunk[order] = sorted_c
        self._arena_row[order] = sorted_r
        self._dead_rows = 0
        self.num_compactions += 1


class Coordinator(ReaderPool):
    """Per-rank sample pool and request-serving event loop.

    Starts once per dataloader and serves every training pass: the first
    from ``first_plan``, every later one from ``full_plan`` when the next
    GET arrives after a finite pass ended.

    Args:
        first_plan: read plan of the first pass, built over the reader's
            restored resume position.
        full_plan: read plan of every later pass; the same object as
            ``first_plan`` when the source cannot resume or had no resume
            position.
        request_q: shared bounded request queue from the consumers.
        response_queues: one capacity-1 response queue per consumer.
        stop_event: shared clean-stop signal; the coordinator exits when set.
        cancel_event: shared early-stop signal; set by a CANCEL message.
        mode: "SAMPLE_WINDOW" or "SAMPLE_ROLLING".
        capacity_rows: pool capacity in samples.
        batch_size: training batch size.
        min_batch_size: tail batches smaller than this are dropped.
        num_consumers: number of dataloader consumers on this rank.
        rank: global rank of the trainer.
        trainer_pid: trainer process pid; the coordinator exits when its
            parent changes (trainer died without stopping it).
    """

    def __init__(
        self,
        first_plan: ReadPlan,
        full_plan: ReadPlan,
        request_q: Any,
        response_queues: List[Any],
        stop_event: Any,
        cancel_event: Any,
        mode: str,
        capacity_rows: int,
        batch_size: int,
        min_batch_size: int,
        num_consumers: int,
        rank: int,
        trainer_pid: int,
    ) -> None:
        super().__init__(
            first_plan.num_readers,
            rank,
            stop_event,
            cancel_event,
            input_batches_per_reader=_INPUT_QUEUE_BATCHES_PER_READER,
        )
        self._first_plan = first_plan
        self._full_plan = full_plan
        self._request_q = request_q
        self._response_queues = response_queues
        self._batch_size = batch_size
        self._min_batch_size = min_batch_size
        self._num_consumers = num_consumers
        self._trainer_pid = trainer_pid
        self._capacity_rows = capacity_rows
        self._pool = SamplePool(capacity_rows, mode, batch_size=batch_size)
        self._plan = first_plan
        self._remaining: Optional[int] = None
        self._request_order: deque[int] = deque()
        self._closed = [False] * num_consumers

    def _start_pass(self, plan: ReadPlan) -> None:
        """Begin one training pass: reset its state, deliver reader tasks.

        Called before the first request of the pass is served, so the
        triggering GET is registered only afterwards.
        """
        self.start_pass(plan)
        self._remaining = plan.planned_rows
        self._request_order = deque()
        self._closed = [False] * self._num_consumers

    def _fail(self, message: str) -> None:
        """Record a fatal failure and make every consumer see it."""
        if self._error is None:
            self._error = message
            logger.error(
                f"[rank={self._rank}] sample-shuffle coordinator failed: {message}"
            )

    def _service_requests(self, timeout: float = 0.0) -> None:
        """Accept queued GET/CANCEL messages.

        With ``timeout > 0`` the first message is awaited for at most
        ``timeout`` seconds, so an idle coordinator blocks on the request
        queue instead of polling and adding latency to every batch.
        """
        blocking = timeout > 0
        while True:
            try:
                if blocking:
                    msg = self._request_q.get(timeout=timeout)
                else:
                    msg = self._request_q.get_nowait()
            except queue.Empty:
                return
            blocking = False
            kind, consumer_id = msg
            if kind == _CANCEL:
                self._cancel_event.set()
                return
            if self._is_complete():
                self._start_pass(self._full_plan)
            self._request_order.append(consumer_id)

    def _service_input(self, timeout: float) -> int:
        """Take one reader message and add its rows to the pool.

        Args:
            timeout: seconds to wait for input. Use 0 for a non-blocking read.

        Returns:
            Number of rows added to the pool (0 if none).
        """
        batch = self.poll(timeout)
        if batch is None:
            return 0
        self._pool.add(batch)
        return batch.num_rows

    def _refill_pool(self, target_rows: int) -> None:
        """Refill the pool from ready reader messages without waiting.

        Whole chunks may exceed ``target_rows``.
        """
        rows = 0
        while rows < target_rows and self._error is None and self._pool_has_room():
            added = self._service_input(0.0)
            if added <= 0:
                return
            rows += added

    def _serve_waiting(self) -> None:
        """Answer outstanding GETs in arrival order.

        One response queue per consumer and at most one outstanding GET
        mean every response goes into a queue its consumer has already
        drained, so the put cannot block.
        """
        if self._error is not None:
            while self._request_order:
                consumer_id = self._request_order.popleft()
                self._response_queues[consumer_id].put_nowait((_ERROR, self._error))
                self._closed[consumer_id] = True
            return

        while self._request_order:
            consumer_id = self._request_order[0]
            num_rows = self._batch_size
            drain = False
            end = False
            if self._remaining is not None:
                if self._remaining == 0:
                    if self._verified:
                        end = True
                    else:
                        # Wait for EOF validation before ending the pass.
                        break
                else:
                    num_rows = min(self._batch_size, self._remaining)
                    drain = self._verified or self._remaining < self._capacity_rows
            elif self._verified:
                available = self._pool.total_rows
                if available == 0:
                    end = True
                else:
                    num_rows = min(self._batch_size, available)
                    if num_rows < self._batch_size and num_rows < self._min_batch_size:
                        self._pool.discard()
                        end = True
                    else:
                        drain = True

            if end:
                self._response_queues[consumer_id].put_nowait((_END, None))
                self._closed[consumer_id] = True
                if all(self._closed):
                    self._pool.discard()
                self._request_order.popleft()
                continue
            batch = self._pool.emit(num_rows, drain)
            if batch is None:
                break
            if self._remaining is not None:
                self._remaining -= batch.num_rows
            self._response_queues[consumer_id].put_nowait(
                (_BATCH, batch.serialize().to_pybytes())
            )
            self._request_order.popleft()
            if self._pool.mode == "SAMPLE_WINDOW":
                self._refill_pool(batch.num_rows)
                if self._error is not None:
                    return

    def _is_complete(self) -> bool:
        """Whether a finite pass served END to every consumer."""
        return self._verified and all(self._closed)

    def _pool_has_room(self) -> bool:
        """Whether the coordinator should keep pulling reader data."""
        if self.input_done:
            return False
        return self._pool.total_rows < self._capacity_rows

    def _log_stats(self) -> None:
        """Log pool counters."""
        logger.info(
            f"[rank={self._rank}] sample-shuffle stats: "
            f"pool {self._pool.total_rows} rows (capacity {self._pool.capacity_rows}), "
            f"rows in {self._pool.rows_in} "
            f"out {self._pool.rows_out}, emits {self._pool.num_emits}, "
            f"compactions {self._pool.num_compactions}"
        )

    def run(self) -> None:
        """Serve passes until stop, cancel or failure."""
        self._start_readers()
        self._start_pass(self._first_plan)
        last_watchdog = time.monotonic()
        last_stats = time.monotonic()
        try:
            while not self._stop_event.is_set() and not self._cancel_event.is_set():
                now = time.monotonic()
                self._service_requests()
                self._serve_waiting()
                if self._error is not None:
                    break
                if self._pool_has_room():
                    self._service_input(_INPUT_TICK_SECS)
                elif not self._request_order:
                    self._service_requests(_LOOP_TICK_SECS)
                else:
                    time.sleep(0.001)
                if now - last_watchdog >= _WATCHDOG_TICK_SECS:
                    if os.getppid() != self._trainer_pid:
                        logger.error(
                            f"[rank={self._rank}] sample-shuffle coordinator "
                            "orphaned; exiting"
                        )
                        break
                    self._check_readers()
                    last_watchdog = now
                if now - last_stats >= _STATS_LOG_INTERVAL_SECS:
                    self._log_stats()
                    last_stats = now
        finally:
            self._log_stats()
            for response_q in self._response_queues:
                # A feeder blocked on an abandoned consumer must not delay exit.
                response_q.cancel_join_thread()
            self.stop()
        if self._error is not None:
            raise RuntimeError(self._error)


def _coordinator_entry(**kwargs: Any) -> None:
    """Coordinator process entry point."""
    Coordinator(**kwargs).run()


class SampleShuffleHandle:
    """Owns one rank's sample-shuffle background resources end to end.

    Created before the DataLoader forks its workers, so the request queue,
    response queues and events are inherited by them. ``start`` spawns the
    coordinator once, after the eager ``iter()`` forked the workers; the
    coordinator serves every training pass from the two plans built here
    and exits only on ``stop``. ``stop`` tears everything down and is
    idempotent.

    Args:
        reader: the dataset's reader; it builds the first and full plans.
        data_config: dataloader config.
        num_workers: actual number of dataloader workers on this rank.
        rank: this process's rank.
        world_size: number of ranks.
    """

    def __init__(
        self,
        reader: Any,
        data_config: data_pb2.DataConfig,
        num_workers: int,
        rank: int,
        world_size: int,
    ) -> None:
        validate_sample_shuffle_config(data_config)
        self._rank = rank
        self._num_consumers = max(num_workers, 1)
        self._batch_size = data_config.batch_size
        self._min_batch_size = reader._min_batch_size
        self._mode = data_config.shuffle_mode
        self._capacity_rows = data_config.batch_size * data_config.shuffle_buffer_size

        self._first_plan, self._full_plan = build_pass_plans(
            reader, rank, world_size, self._num_consumers
        )
        self._schema = self._first_plan.schema

        self._ctx = mp.get_context("spawn")
        self._request_q = self._ctx.Queue(
            maxsize=_REQUEST_QUEUE_PER_CONSUMER * self._num_consumers
        )
        self._response_queues = [
            self._ctx.Queue(maxsize=1) for _ in range(self._num_consumers)
        ]
        self._stop_event = self._ctx.Event()
        self._fatal_event = self._ctx.Event()
        self._cancel_event = self._ctx.Event()
        self._proc: Optional[Any] = None

    def _put_request(self, msg: Tuple) -> bool:
        """Queue a protocol message unless the service is stopping.

        The bounded queue holds every consumer's GET plus CANCEL at once,
        so the put cannot block.
        """
        if self._stop_event.is_set() or self._cancel_event.is_set():
            return False
        self._request_q.put_nowait(msg)
        return True

    def batches(self, consumer_id: int) -> Iterator[Dict[str, pa.Array]]:
        """Yield this consumer's raw shuffled batches of the current pass.

        Sends one GET at a time on the shared request queue and reads this
        consumer's own response queue; a finite pass ends on END.

        Args:
            consumer_id: index of this consumer in the rank.

        Yields:
            dict of column name to PyArrow Array.
        """
        response_q = self._response_queues[consumer_id]
        finished = False
        try:
            while True:
                if not self._put_request((_GET, consumer_id)):
                    return
                while True:
                    try:
                        kind, payload = response_q.get(timeout=1.0)
                    except queue.Empty:
                        if self._fatal_event.is_set():
                            raise RuntimeError(
                                "sample-shuffle coordinator exited unexpectedly"
                            ) from None
                        if self._stop_event.is_set() or self._cancel_event.is_set():
                            return
                        continue
                    if kind == _BATCH:
                        rb = pa.ipc.read_record_batch(payload, self._schema)
                        yield {
                            name: rb.column(i) for i, name in enumerate(rb.schema.names)
                        }
                        break
                    if kind == _END:
                        finished = True
                        return
                    raise RuntimeError(payload)
        finally:
            if not finished:
                # Abandoning one consumer cancels the rank's service.
                self._put_request((_CANCEL, consumer_id))

    def start(self) -> None:
        """Spawn the coordinator; idempotent."""
        if self._proc is not None or self._stop_event.is_set():
            return
        logger.info(
            f"[rank={self._rank}] sample-shuffle service starting: "
            f"mode={self._mode} "
            f"capacity={self._capacity_rows} rows, "
            f"consumers={self._num_consumers}, "
            f"finite={self._first_plan.is_finite}, "
            f"first_rows={self._first_plan.planned_rows}, "
            f"full_rows={self._full_plan.planned_rows}"
        )
        proc = self._ctx.Process(
            target=_coordinator_entry,
            kwargs=dict(
                first_plan=self._first_plan,
                full_plan=self._full_plan,
                request_q=self._request_q,
                response_queues=self._response_queues,
                stop_event=self._stop_event,
                cancel_event=self._cancel_event,
                mode=self._mode,
                capacity_rows=self._capacity_rows,
                batch_size=self._batch_size,
                min_batch_size=self._min_batch_size,
                num_consumers=self._num_consumers,
                rank=self._rank,
                trainer_pid=os.getpid(),
            ),
            # The coordinator must be non-daemonic to fork reader processes.
            daemon=False,
            name="tzrec-sample-shuffle-coordinator",
        )
        proc.start()
        # NOTE: Terminate before multiprocessing joins non-daemon children at exit.
        atexit.register(self._terminate_coordinator)
        self._proc = proc
        self._start_watchdog()

    def _start_watchdog(self) -> None:
        """Watch the coordinator; set fatal_event on an exit we did not order."""
        proc = self._proc

        def _watch() -> None:
            proc.join()
            if not self._stop_event.is_set() and not self._cancel_event.is_set():
                self._fatal_event.set()
                logger.error(
                    f"[rank={self._rank}] sample-shuffle coordinator "
                    f"exited unexpectedly (code {proc.exitcode})"
                )

        threading.Thread(
            target=_watch, name="sample-shuffle-watchdog", daemon=True
        ).start()

    def _terminate_coordinator(self) -> None:
        """Terminate the current coordinator at interpreter exit."""
        proc = self._proc
        if proc is not None and proc.is_alive():
            proc.terminate()

    def stop(self) -> None:
        """Stop the coordinator and its readers; idempotent."""
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            proc.join(timeout=15.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5.0)
        # A full request queue must not delay shutdown.
        self._request_q.cancel_join_thread()
        atexit.unregister(self._terminate_coordinator)
