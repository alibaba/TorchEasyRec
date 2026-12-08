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

"""Online sample-cost balancing of raw batches across training ranks."""

import atexit
import heapq
import multiprocessing as mp
import queue
import random
import threading
import traceback
from collections import deque
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from torch import distributed as dist

from tzrec.datasets.reader_pool import (
    ReaderPool,
    ReadPlan,
    _concat_batches,
    build_pass_plans,
)
from tzrec.datasets.sample_shuffle import SamplePool, validate_sample_shuffle_config
from tzrec.protos import data_pb2
from tzrec.utils.logging_util import logger

__all__ = ["DataBalanceHandle"]


class RowBuffer:
    """FIFO raw-row buffer with the same add/emit/discard interface as SamplePool.

    Keeping each source's rows in order makes the global per-step checkpoint
    watermarks exact when sample and batch shuffle are disabled.
    """

    def __init__(self) -> None:
        self._chunks: deque[pa.RecordBatch] = deque()
        self._head_offset = 0
        self.total_rows = 0

    def add(self, batch: pa.RecordBatch) -> None:
        """Append a nonempty reader batch without copying its buffers."""
        if batch.num_rows:
            self._chunks.append(batch)
            self.total_rows += batch.num_rows

    def emit(self, num_rows: int, drain: bool = False) -> Optional[pa.RecordBatch]:
        """Emit exactly num_rows in arrival order, or None until enough arrive."""
        if self.total_rows < num_rows:
            return None
        parts = []
        remaining = num_rows
        while remaining:
            head = self._chunks[0]
            available = head.num_rows - self._head_offset
            take = min(remaining, available)
            parts.append(head.slice(self._head_offset, take))
            remaining -= take
            self.total_rows -= take
            if take == available:
                self._chunks.popleft()
                self._head_offset = 0
            else:
                self._head_offset += take
        return parts[0] if len(parts) == 1 else _concat_batches(parts)

    def discard(self) -> None:
        """Release every buffered row and reset the read position."""
        self._chunks.clear()
        self._head_offset = 0
        self.total_rows = 0


class CrossRankExchanger:
    """Exchange one global microbatch using an isolated Gloo process group.

    Metadata is one int64 row count per rank: positive for data, zero for EOF,
    and -1 for failure. Any EOF ends the pass on every rank. Positive counts
    are also the destination capacities, including unequal final batches.
    """

    def __init__(
        self,
        schema: pa.Schema,
        rank: int,
        world_size: int,
        sample_cost_field: str,
        pg: dist.ProcessGroup,
    ) -> None:
        self._schema = schema
        self._rank = rank
        self._world_size = world_size
        self._sample_cost_field = sample_cost_field
        self._pg = pg

    def _get_sample_costs(self, batch: pa.RecordBatch) -> np.ndarray:
        """Extract finite, nonnegative numeric values or list/string lengths."""
        # TODO(fangtinglin): support comma-separated explicit multi-column
        # sample_cost_field.
        column = batch.column(self._sample_cost_field)
        if pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
            column = pc.list_value_length(column)
        elif pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
            column = pc.utf8_length(column)
        costs = pc.fill_null(pc.cast(column, pa.float64(), safe=False), 0.0).to_numpy(
            zero_copy_only=False
        )
        if not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError(
                f"Non-finite or negative costs in sample_cost_field "
                f"{self._sample_cost_field!r}"
            )
        return costs

    @staticmethod
    def _assign_ranks(costs: np.ndarray, capacities: Sequence[int]) -> List[np.ndarray]:
        """Assign descending costs to the lightest non-full rank deterministically.

        Original row index breaks equal-cost ties; rank breaks equal-load ties.
        Each rank receives exactly its capacity, including zero-capacity ranks.
        """
        buckets: List[List[int]] = [[] for _ in capacities]
        heap = [(0.0, rank) for rank, capacity in enumerate(capacities) if capacity]
        heapq.heapify(heap)
        for index in np.argsort(-costs, kind="stable").tolist():
            load, rank = heapq.heappop(heap)
            buckets[rank].append(index)
            if len(buckets[rank]) < capacities[rank]:
                heapq.heappush(heap, (load + float(costs[index]), rank))
        return [np.asarray(bucket, dtype=np.int64) for bucket in buckets]

    def exchange(
        self, local_batch: Optional[pa.RecordBatch], failed: bool = False
    ) -> Optional[pa.RecordBatch]:
        """Balance one step, end on any EOF, or raise on every rank on failure.

        Costs are evaluated before the metadata collective so a local cost
        error follows the same -1 protocol as a reader failure.
        """
        local_error = None
        local_costs = np.empty(0, dtype=np.float64)
        try:
            if not failed and local_batch is not None:
                local_costs = self._get_sample_costs(local_batch)
        except Exception as error:
            local_error = error
            failed = True
        row_count = -1 if failed else len(local_costs)
        metadata = torch.tensor(row_count, dtype=torch.int64)
        gathered = [torch.empty((), dtype=torch.int64) for _ in range(self._world_size)]
        dist.all_gather(gathered, metadata, group=self._pg)
        row_counts = [int(count.item()) for count in gathered]
        if -1 in row_counts:
            message = "Peer rank failed during cross-rank cost balance"
            if local_error is not None:
                message += f": {local_error}"
            raise RuntimeError(message) from local_error
        if 0 in row_counts:
            return None

        padded_costs = torch.zeros(max(row_counts), dtype=torch.float64)
        padded_costs[:row_count] = torch.from_numpy(local_costs.copy())
        gathered_costs = [torch.empty_like(padded_costs) for _ in row_counts]
        dist.all_gather(gathered_costs, padded_costs, group=self._pg)
        costs = np.concatenate(
            [
                values[:count].numpy()
                for values, count in zip(gathered_costs, row_counts)
            ]
        )
        buckets = self._assign_ranks(costs, row_counts)
        offsets = np.cumsum([0] + row_counts)
        start, end = offsets[self._rank : self._rank + 2]
        send_rows = [
            (indices[(indices >= start) & (indices < end)] - start).tolist()
            for indices in buckets
        ]
        assert local_batch is not None
        parts = []
        if send_rows[self._rank]:
            parts.append(local_batch.take(pa.array(send_rows[self._rank], pa.int64())))
        parts.extend(self._all_to_all_arrow(local_batch, send_rows))
        return _concat_batches(parts)

    def _all_to_all_arrow(
        self, local_batch: pa.RecordBatch, send_rows: List[List[int]]
    ) -> List[pa.RecordBatch]:
        """Exchange Arrow IPC payloads for remote rows, keeping local rows in memory."""
        send_bytes = bytearray()
        send_sizes = torch.zeros(self._world_size, dtype=torch.int64)
        for rank, rows in enumerate(send_rows):
            if rank == self._rank or not rows:
                continue
            payload = (
                local_batch.take(pa.array(rows, pa.int64())).serialize().to_pybytes()
            )
            send_bytes.extend(payload)
            send_sizes[rank] = len(payload)
        recv_sizes = torch.empty_like(send_sizes)
        dist.all_to_all_single(recv_sizes, send_sizes, group=self._pg)
        send_buffer = (
            torch.frombuffer(send_bytes, dtype=torch.uint8)
            if send_bytes
            else torch.empty(0, dtype=torch.uint8)
        )
        recv_buffer = torch.empty(int(recv_sizes.sum().item()), dtype=torch.uint8)
        dist.all_to_all_single(
            recv_buffer,
            send_buffer,
            output_split_sizes=recv_sizes.tolist(),
            input_split_sizes=send_sizes.tolist(),
            group=self._pg,
        )
        batches = []
        offset = 0
        raw = memoryview(recv_buffer.numpy())
        for size in recv_sizes.tolist():
            if size:
                batches.append(
                    pa.ipc.read_record_batch(
                        pa.py_buffer(raw[offset : offset + size]), self._schema
                    )
                )
            offset += size
        return batches


class DataBalanceHandle:
    """Own reader processes and the trainer's background balancing thread.

    Consumers inherit queues before DataLoader forks. The trainer starts the
    service afterwards and routes step t to consumer t % num_consumers.
    Each pass owns a reader pool, allowing an early peer EOF to cancel unread
    input without carrying queued rows into the next epoch.
    """

    @staticmethod
    def _validate_config(
        data_config: data_pb2.DataConfig, reader_schema: pa.Schema
    ) -> None:
        """Validate balancing settings and the cost column once at creation."""
        if data_config.batch_cost_size > 0:
            raise ValueError(
                "is_rank_cost_balance cannot be combined with batch_cost_size"
            )
        if not data_config.in_order:
            raise ValueError("is_rank_cost_balance requires in_order=true")
        if data_config.batch_size <= 0:
            raise ValueError("is_rank_cost_balance requires batch_size > 0")
        # TODO(fangtinglin): support comma-separated explicit multi-column
        # sample_cost_field.
        cost_field = data_config.sample_cost_field
        if not cost_field or reader_schema.get_field_index(cost_field) < 0:
            raise ValueError(
                f"sample_cost_field {cost_field!r} must be set and present in schema"
            )
        field_type = reader_schema.field(cost_field).type
        if not (
            pa.types.is_integer(field_type)
            or pa.types.is_floating(field_type)
            or pa.types.is_list(field_type)
            or pa.types.is_large_list(field_type)
            or pa.types.is_string(field_type)
            or pa.types.is_large_string(field_type)
        ):
            raise ValueError(f"Unsupported sample_cost_field type: {field_type}")
        if data_config.shuffle and data_config.shuffle_mode != "BATCH":
            validate_sample_shuffle_config(data_config)

    def __init__(
        self,
        reader: Any,
        data_config: data_pb2.DataConfig,
        num_workers: int,
        rank: int,
        world_size: int,
        balance_pg: dist.ProcessGroup,
    ) -> None:
        self._validate_config(data_config, reader.schema)
        self._rank = rank
        self._num_consumers = max(num_workers, 1)
        self._batch_size = data_config.batch_size
        self._min_batch_size = reader._min_batch_size
        self._first_plan, self._full_plan = build_pass_plans(
            reader, rank, world_size, self._num_consumers
        )
        self._schema = self._first_plan.schema
        self._sample_shuffle = (
            data_config.shuffle and data_config.shuffle_mode != "BATCH"
        )
        self._batch_shuffle = (
            data_config.shuffle and data_config.shuffle_mode == "BATCH"
        )
        self._shuffle_mode = data_config.shuffle_mode
        self._shuffle_buffer_size = data_config.shuffle_buffer_size
        self._capacity = self._batch_size * self._shuffle_buffer_size
        self._exchanger = CrossRankExchanger(
            self._schema, rank, world_size, data_config.sample_cost_field, balance_pg
        )
        ctx = mp.get_context("spawn")
        self._response_queues = [
            ctx.Queue(maxsize=max(data_config.prefetch_factor, 1))
            for _ in range(self._num_consumers)
        ]
        self._pass_start_q = ctx.Queue()
        self._stop_event = ctx.Event()
        self._fatal_event = ctx.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Launch the balancing thread after DataLoader workers have forked."""
        if self._thread is not None or self._stop_event.is_set():
            return
        self._thread = threading.Thread(
            target=self._run_loop, name="tzrec-data-balance", daemon=True
        )
        self._thread.start()
        atexit.register(self.stop)

    def batches(self, consumer_id: int) -> Iterator[Dict[str, pa.Array]]:
        """Yield the batches assigned to this consumer for one pass."""
        self._pass_start_q.put(consumer_id)
        finished = False
        try:
            while not self._stop_event.is_set():
                try:
                    item = self._response_queues[consumer_id].get(timeout=0.1)
                except queue.Empty:
                    if self._fatal_event.is_set():
                        raise RuntimeError(
                            "cross-rank cost balance service failed"
                        ) from None
                    continue
                if item is None:
                    finished = True
                    return
                if isinstance(item, RuntimeError):
                    raise item
                batch = pa.ipc.read_record_batch(item, self._schema)
                yield dict(zip(batch.schema.names, batch.columns))
        finally:
            if not finished:
                self._stop_event.set()

    def _put_response(
        self, consumer_id: int, item: Union[bytes, None, RuntimeError]
    ) -> None:
        """Deliver a response with bounded buffering and cancellable backpressure."""
        while not self._stop_event.is_set():
            try:
                self._response_queues[consumer_id].put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _run_loop(self) -> None:
        """Wait for every consumer, serve a pass, and then accept the next epoch."""
        plan = self._first_plan
        try:
            while not self._stop_event.is_set():
                ready = set()
                while len(ready) < self._num_consumers:
                    if self._stop_event.is_set():
                        return
                    try:
                        ready.add(self._pass_start_q.get(timeout=0.1))
                    except queue.Empty:
                        continue
                reader_pool = ReaderPool(plan.num_readers, self._rank, self._stop_event)
                try:
                    self._serve_one_pass(plan, reader_pool)
                finally:
                    reader_pool.stop()
                for consumer_id in range(self._num_consumers):
                    self._put_response(consumer_id, None)
                plan = self._full_plan
        except Exception:
            error = traceback.format_exc()
            if not self._stop_event.is_set():
                logger.error(
                    f"[rank={self._rank}] cross-rank cost balance failed:\n{error}"
                )
                self._fatal_event.set()
                for response_q in self._response_queues:
                    try:
                        response_q.put_nowait(RuntimeError(error))
                    except queue.Full:
                        pass
        finally:
            for response_q in self._response_queues:
                response_q.cancel_join_thread()

    def _serve_one_pass(self, plan: ReadPlan, reader_pool: ReaderPool) -> None:
        """Synchronize local batches or failures and route balanced steps in order."""
        batches = self._iter_batches(plan, reader_pool)
        step = 0
        try:
            while True:
                try:
                    local_batch = next(batches, None)
                except Exception:
                    self._exchanger.exchange(None, failed=True)
                    raise
                balanced = self._exchanger.exchange(
                    local_batch, failed=self._stop_event.is_set()
                )
                if balanced is None:
                    return
                self._put_response(
                    step % self._num_consumers, balanced.serialize().to_pybytes()
                )
                step += 1
        finally:
            batches.close()

    def _iter_batches(
        self, plan: ReadPlan, reader_pool: ReaderPool
    ) -> Iterator[pa.RecordBatch]:
        """Group raw rows with FIFO or sample shuffle and optional batch shuffle."""
        reader_pool.start()
        reader_pool.start_pass(plan)
        pool = (
            SamplePool(self._capacity, self._shuffle_mode, batch_size=self._batch_size)
            if self._sample_shuffle
            else RowBuffer()
        )
        remaining = plan.planned_rows
        shuffle_buffer = []
        try:
            while not self._stop_event.is_set():
                if reader_pool.error is not None:
                    raise RuntimeError(reader_pool.error)
                num_rows = self._batch_size
                drain = reader_pool.verified
                if remaining is not None:
                    num_rows = min(num_rows, remaining)
                    drain = drain or remaining < self._capacity
                elif drain:
                    num_rows = min(num_rows, pool.total_rows)
                    if num_rows < self._min_batch_size:
                        break
                if num_rows == 0:
                    if reader_pool.verified:
                        break
                    batch = None
                else:
                    batch = pool.emit(num_rows, drain)
                if batch is None:
                    incoming = reader_pool.poll()
                    if incoming is not None:
                        pool.add(incoming)
                    continue
                if remaining is not None:
                    remaining -= batch.num_rows
                if self._batch_shuffle:
                    shuffle_buffer.append(batch)
                    if len(shuffle_buffer) < self._shuffle_buffer_size:
                        continue
                    batch = shuffle_buffer.pop(random.randrange(len(shuffle_buffer)))
                yield batch
            if not self._stop_event.is_set():
                random.shuffle(shuffle_buffer)
                yield from shuffle_buffer
        finally:
            pool.discard()

    def stop(self) -> None:
        """Cancel backpressure, synchronize active peers and join the service."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=15.0)
            self._thread = None
        self._pass_start_q.cancel_join_thread()
        atexit.unregister(self.stop)
