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
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from itertools import cycle
from typing import Any, Dict, Generator, Iterator, List, Optional, Sequence, Union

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


class RowBuffer:
    """FIFO slices preserving source order for exact checkpoint watermarks."""

    def __init__(self) -> None:
        self._chunks: deque[pa.RecordBatch] = deque()
        self.total_rows = 0

    def add(self, batch: pa.RecordBatch) -> None:
        """Append reader rows without copying."""
        self._chunks.append(batch)
        self.total_rows += batch.num_rows

    def emit(self, num_rows: int, drain: bool = False) -> Optional[pa.RecordBatch]:
        """Return exactly num_rows in FIFO order when available."""
        if self.total_rows < num_rows:
            return None
        self.total_rows -= num_rows
        parts = []
        while num_rows:
            head = self._chunks.popleft()
            parts.append(head.slice(0, num_rows))
            if head.num_rows > num_rows:
                self._chunks.appendleft(head.slice(num_rows))
            num_rows -= parts[-1].num_rows
        return parts[0] if len(parts) == 1 else _concat_batches(parts)


@dataclass
class CrossRankExchanger:
    """Gloo row counts signal data (>0), EOF (0), or failure (-1) on every rank."""

    _schema: pa.Schema
    _sample_cost_field: str
    _pg: dist.ProcessGroup

    def _get_sample_costs(self, batch: pa.RecordBatch) -> np.ndarray:
        """Extract finite, nonnegative values or list/string lengths; null is zero."""
        # TODO(fangtinglin): support comma-separated explicit multi-column
        # sample_cost_field.
        column = batch.column(self._sample_cost_field)
        if pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
            column = pc.list_value_length(column)
        elif pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
            column = pc.utf8_length(column)
        elif not (
            pa.types.is_integer(column.type) or pa.types.is_floating(column.type)
        ):
            raise ValueError(f"Unsupported sample_cost_field type: {column.type}")
        costs = pc.fill_null(pc.cast(column, pa.float64(), safe=False), 0).to_numpy()
        if not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError(
                f"Non-finite or negative costs in {self._sample_cost_field!r}"
            )
        return costs

    @staticmethod
    def _assign_ranks(costs: np.ndarray, capacities: Sequence[int]) -> List[np.ndarray]:
        """Fill the lightest rank first; break cost/load ties by row index/rank."""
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
        self, batch: Union[pa.RecordBatch, Exception, None]
    ) -> Optional[pa.RecordBatch]:
        """Balance a step via Arrow IPC; propagate any error or EOF to all ranks."""
        error = batch if isinstance(batch, Exception) else None
        costs = np.empty(0, dtype=np.float64)
        try:
            if isinstance(batch, pa.RecordBatch):
                costs = self._get_sample_costs(batch)
        except Exception as exc:
            error = exc
        row_count = -1 if error is not None else len(costs)
        gathered = [torch.empty((), dtype=torch.int64) for _ in range(self._pg.size())]
        dist.all_gather(gathered, torch.tensor(row_count), group=self._pg)
        row_counts = [int(value.item()) for value in gathered]
        if -1 in row_counts:
            raise RuntimeError(
                f"Peer rank failed during cost balance: {error or 'remote error'}"
            ) from error
        if 0 in row_counts:
            return None
        padded = torch.zeros(max(row_counts), dtype=torch.float64)
        padded[:row_count] = torch.tensor(costs)
        gathered_costs = [torch.empty_like(padded) for _ in row_counts]
        dist.all_gather(gathered_costs, padded, group=self._pg)
        costs = np.concatenate(
            [values[:n].numpy() for values, n in zip(gathered_costs, row_counts)]
        )
        local_rank = self._pg.rank()
        start, end = np.cumsum([0] + row_counts)[local_rank : local_rank + 2]
        parts, payloads = [], [b""] * self._pg.size()
        for rank, indices in enumerate(self._assign_ranks(costs, row_counts)):
            rows = indices[(indices >= start) & (indices < end)] - start
            if not len(rows):
                continue
            selected = batch if len(rows) == row_count else batch.take(pa.array(rows))
            if rank == local_rank:
                parts.append(selected)
            else:
                payloads[rank] = selected.serialize().to_pybytes()
        send_sizes = torch.tensor([len(payload) for payload in payloads])
        recv_sizes = torch.empty_like(send_sizes)
        dist.all_to_all_single(recv_sizes, send_sizes, group=self._pg)
        send_buffer = torch.from_numpy(
            np.frombuffer(bytearray(b"".join(payloads)), dtype=np.uint8)
        )
        recv_buffer = torch.empty(int(recv_sizes.sum()), dtype=torch.uint8)
        dist.all_to_all_single(
            recv_buffer,
            send_buffer,
            output_split_sizes=recv_sizes.tolist(),
            input_split_sizes=send_sizes.tolist(),
            group=self._pg,
        )
        parts.extend(
            pa.ipc.read_record_batch(pa.py_buffer(payload.numpy()), self._schema)
            for payload in recv_buffer.split(recv_sizes.tolist())
            if payload.numel()
        )
        return parts[0] if len(parts) == 1 else _concat_batches(parts)


class DataBalanceHandle:
    """Route step t to consumer t % num_consumers, with a fresh reader pool per pass."""

    def __init__(
        self,
        reader: Any,
        config: data_pb2.DataConfig,
        num_workers: int,
        rank: int,
        world_size: int,
        balance_pg: dist.ProcessGroup,
    ) -> None:
        if config.batch_cost_size > 0 or not config.in_order:
            raise ValueError(
                "is_rank_cost_balance requires in_order=true and no batch_cost_size"
            )
        # TODO(fangtinglin): support comma-separated explicit multi-column
        # sample_cost_field.
        if reader.schema.get_field_index(config.sample_cost_field) < 0:
            raise ValueError("sample_cost_field must be set and present in schema")
        if config.shuffle and config.shuffle_mode != "BATCH":
            validate_sample_shuffle_config(config)
        self._config, self._rank = config, rank
        self._min_batch_size = reader._min_batch_size
        num_consumers = max(num_workers, 1)
        self._first_plan, self._full_plan = build_pass_plans(
            reader, rank, world_size, num_consumers
        )
        self._schema = self._first_plan.schema
        self._exchanger = CrossRankExchanger(
            self._schema, config.sample_cost_field, balance_pg
        )
        ctx = mp.get_context("spawn")
        self._response_queues = [
            ctx.Queue(maxsize=max(config.prefetch_factor, 1))
            for _ in range(num_consumers)
        ]
        self._pass_start_q, self._stop_event = ctx.Queue(), ctx.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start after DataLoader workers fork and inherit the queues."""
        if self._thread is None and not self._stop_event.is_set():
            self._thread = threading.Thread(
                target=self._run_loop, name="tzrec-data-balance", daemon=True
            )
            self._thread.start()
            atexit.register(self.stop)

    def batches(self, consumer_id: int) -> Iterator[Dict[str, pa.Array]]:
        """Yield one consumer's pass; abandoning it cancels the service."""
        self._pass_start_q.put(consumer_id)
        try:
            while not self._stop_event.is_set():
                try:
                    item = self._response_queues[consumer_id].get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    return
                if isinstance(item, RuntimeError):
                    raise item
                batch = pa.ipc.read_record_batch(item, self._schema)
                yield dict(zip(batch.schema.names, batch.columns))
        except BaseException:
            self._stop_event.set()
            self._pass_start_q.put(None)
            raise

    def _put_response(self, response_q: Any, item: object) -> None:
        """Queue a response with cancellable backpressure."""
        while not self._stop_event.is_set():
            try:
                response_q.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _run_loop(self) -> None:
        """Wait for all consumers, balance a pass, then accept the next epoch."""
        plan = self._first_plan
        try:
            while not self._stop_event.is_set():
                for _ in self._response_queues:
                    if self._pass_start_q.get() is None:
                        return
                with closing(self._iter_batches(plan)) as batches:
                    for response_q in cycle(self._response_queues):
                        balanced = self._exchanger.exchange(next(batches, None))
                        if balanced is None:
                            break
                        self._put_response(
                            response_q, balanced.serialize().to_pybytes()
                        )
                for response_q in self._response_queues:
                    self._put_response(response_q, None)
                plan = self._full_plan
        except Exception as error:
            if not self._stop_event.is_set():
                logger.exception(f"[rank={self._rank}] cross-rank cost balance failed")
                err = RuntimeError(str(error))
                for response_q in self._response_queues:
                    while not self._stop_event.is_set():
                        try:
                            response_q.put_nowait(err)
                            break
                        except queue.Full:
                            try:
                                response_q.get_nowait()
                            except queue.Empty:
                                pass
        finally:
            for response_q in self._response_queues:
                response_q.cancel_join_thread()

    def _iter_batches(
        self, plan: ReadPlan
    ) -> Generator[Union[pa.RecordBatch, Exception], None, None]:
        """Group FIFO or shuffled rows; yield reader failures for peer propagation."""
        config = self._config
        capacity = config.batch_size * config.shuffle_buffer_size
        pool = (
            SamplePool(capacity, config.shuffle_mode, batch_size=config.batch_size)
            if config.shuffle and config.shuffle_mode != "BATCH"
            else RowBuffer()
        )
        readers = ReaderPool(plan.num_readers, self._rank, self._stop_event)
        shuffle_buffer = []
        try:
            readers._start_readers()
            readers.start_pass(plan)
            while not self._stop_event.is_set():
                if readers.error is not None:
                    raise RuntimeError(readers.error)
                num_rows = config.batch_size
                if readers.verified:
                    num_rows = min(num_rows, pool.total_rows)
                    if num_rows < max(1, self._min_batch_size):
                        break
                batch = pool.emit(num_rows, readers.verified)
                if batch is None:
                    incoming = readers.poll()
                    if incoming is not None:
                        pool.add(incoming)
                    continue
                if config.shuffle and config.shuffle_mode == "BATCH":
                    shuffle_buffer.append(batch)
                    if len(shuffle_buffer) < config.shuffle_buffer_size:
                        continue
                    batch = shuffle_buffer.pop(random.randrange(len(shuffle_buffer)))
                yield batch
            if self._stop_event.is_set():
                raise RuntimeError("cross-rank cost balance stopped")
            random.shuffle(shuffle_buffer)
            yield from shuffle_buffer
        except Exception as error:
            yield error
        finally:
            readers.stop()

    def stop(self) -> None:
        """Cancel backpressure and join the service and its readers."""
        self._stop_event.set()
        self._pass_start_q.put(None)
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self._pass_start_q.cancel_join_thread()
        atexit.unregister(self.stop)
