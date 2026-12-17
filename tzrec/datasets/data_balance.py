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

import heapq
import multiprocessing as mp
import queue
import threading
import traceback
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from torch import distributed as dist

from tzrec.protos import data_pb2
from tzrec.utils.logging_util import logger


def _serialize(batch: pa.RecordBatch) -> bytes:
    """Encode the batch with its schema, including transient reader columns."""
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    return sink.getvalue().to_pybytes()


def _deserialize(payload: Any) -> pa.RecordBatch:
    """Decode a self-describing Arrow IPC stream."""
    return pa.ipc.open_stream(payload).read_next_batch()


@dataclass
class CrossRankExchanger:
    """Gloo row counts signal data (>0), EOF (0), or failure (-1) on every rank."""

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
                payloads[rank] = _serialize(selected)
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
            _deserialize(payload.numpy())
            for payload in recv_buffer.split(recv_sizes.tolist())
            if payload.numel()
        )
        if len(parts) == 1:
            return parts[0]
        names = parts[0].schema.names
        parts = [
            part if part.schema.names == names else part.select(names) for part in parts
        ]
        table = pa.Table.from_batches(parts).combine_chunks()
        return table.to_batches(max_chunksize=table.num_rows)[0]


class DataBalanceHandle:
    """Exchange existing worker batches in DataLoader's in-order step sequence."""

    def __init__(
        self,
        reader: Any,
        config: data_pb2.DataConfig,
        num_workers: int,
        rank: int,
    ) -> None:
        if config.batch_cost_size > 0 or not config.in_order:
            raise ValueError(
                "is_rank_cost_balance requires in_order=true and no batch_cost_size"
            )
        if reader.schema.get_field_index(config.sample_cost_field) < 0:
            raise ValueError("sample_cost_field must be set and present in schema")
        dtype = reader.schema.field(config.sample_cost_field).type
        if not (
            pa.types.is_integer(dtype)
            or pa.types.is_floating(dtype)
            or pa.types.is_list(dtype)
            or pa.types.is_large_list(dtype)
            or pa.types.is_string(dtype)
            or pa.types.is_large_string(dtype)
        ):
            raise ValueError(f"Unsupported sample_cost_field type: {dtype}")
        self._rank = rank
        balance_pg = cast(dist.ProcessGroup, dist.new_group(backend="gloo"))
        self._exchanger = CrossRankExchanger(config.sample_cost_field, balance_pg)
        ctx = mp.get_context("spawn")
        self._raw_queues, self._out_queues = [
            [
                ctx.Queue(maxsize=max(config.prefetch_factor, 1))
                for _ in range(max(num_workers, 1))
            ]
            for _ in range(2)
        ]
        self._stop_event = ctx.Event()
        self._thread: Optional[threading.Thread] = None

    def _queue(self, operation: Any, *args: object) -> Any:
        """Read or write a queue with cancellable backpressure; False means stopped."""
        while not self._stop_event.is_set():
            try:
                return operation(*args, timeout=0.1)
            except (queue.Empty, queue.Full):
                pass
        return False

    def balance(
        self, consumer_id: int, raw_iter: Iterator[Dict[str, pa.Array]]
    ) -> Iterator[Dict[str, pa.Array]]:
        """Exchange each reader batch and close the pass, including on peer EOF."""
        raw_queue = self._raw_queues[consumer_id]
        self._queue(raw_queue.put, True)
        closing = True
        try:
            while not self._stop_event.is_set():
                try:
                    message = _serialize(pa.RecordBatch.from_pydict(next(raw_iter)))
                except StopIteration:
                    break
                except Exception:
                    message = RuntimeError(traceback.format_exc())
                self._queue(raw_queue.put, message)
                reply = self._queue(self._out_queues[consumer_id].get)
                if reply is None or reply is False:
                    break
                if isinstance(reply, Exception):
                    closing = False
                    raise reply
                batch = _deserialize(reply)
                yield dict(zip(batch.schema.names, batch.columns))
        finally:
            if closing:
                self._queue(raw_queue.put, None)
            raw_queue.cancel_join_thread()

    def start(self) -> None:
        """Start after DataLoader workers fork and inherit the queues."""
        self._thread = threading.Thread(
            target=self._run_loop, name="tzrec-data-balance", daemon=True
        )
        self._thread.start()

    def _run_loop(self) -> None:
        """Round-robin active workers; drain closing markers before the next pass."""
        try:
            while not self._stop_event.is_set():
                for raw_queue in self._raw_queues:
                    if self._queue(raw_queue.get) is False:
                        return
                active = deque(range(len(self._raw_queues)))
                while active:
                    worker = active.popleft()
                    message = self._queue(self._raw_queues[worker].get)
                    if message is None:
                        continue
                    if message is False:
                        message = RuntimeError("cross-rank cost balance stopped")
                    if isinstance(message, bytes):
                        message = _deserialize(message)
                    balanced = self._exchanger.exchange(message)
                    if balanced is None:
                        self._queue(self._out_queues[worker].put, None)
                        self._queue(self._raw_queues[worker].get)
                        for worker in active:
                            if self._queue(self._raw_queues[worker].get) is not None:
                                self._queue(self._out_queues[worker].put, None)
                                self._queue(self._raw_queues[worker].get)
                        break
                    self._queue(self._out_queues[worker].put, _serialize(balanced))
                    active.append(worker)
                else:
                    self._exchanger.exchange(None)
        except Exception as error:
            if not self._stop_event.is_set():
                logger.exception(f"[rank={self._rank}] cross-rank cost balance failed")
            for out_queue in self._out_queues:
                self._queue(out_queue.put, RuntimeError(str(error)))

    def stop(self) -> None:
        """Cancel queue waits and join the exchange thread."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        for channel in self._out_queues:
            while True:
                try:
                    channel.get_nowait()
                except queue.Empty:
                    break
            channel.close()
            channel.join_thread()
        for channel in self._raw_queues:
            channel.cancel_join_thread()
            channel.close()
