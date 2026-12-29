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
import shutil
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional, Set, Tuple, Union

import torch
from torch.utils.data import get_worker_info
from torchrec.distributed.comm import get_local_size

from tzrec.protos import data_pb2
from tzrec.utils.logging_util import logger

if TYPE_CHECKING:
    from tzrec.datasets.utils import Batch

_MIN_BYTES = 32 << 20
_POOLS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


@dataclass
class _SharedBatch:
    """Carry a small lease through the worker queue, never the pool itself."""

    batch: "Batch"
    pool_id: int
    group: str
    slot: int
    generation: int

    def pin_memory(self) -> "Batch":
        """Return storage only after the independent pinned copy is complete."""
        pinned = self.batch.pin_memory()
        src = self.batch.sparse_features[self.group].values()
        dst = pinned.sparse_features[self.group].values()
        if not (
            src.is_shared()
            and dst.is_pinned()
            and dst.data_ptr() != src.data_ptr()
            and dst.dtype == src.dtype
            and dst.shape == src.shape
        ):
            raise RuntimeError("Expected an independent pinned copy of sparse IDs")
        pool = _POOLS[self.pool_id]
        with pool.state.get_lock():
            if pool.state[self.slot] != self.generation:
                raise RuntimeError("Stale sparse buffer lease")
            if self.slot not in pool.buffers:
                # Keep the entire byte slot even when this batch uses only a prefix.
                pool.buffers[self.slot] = src.new_empty(0, dtype=torch.uint8).set_(
                    src.untyped_storage()
                )
            pool.state[self.slot] = -self.generation
        return pinned


class SparseBufferPool:
    """Reuse bounded shared CPU tensors across batches from one forked loader."""

    def __init__(self, data_config: data_pb2.DataConfig, num_workers: int) -> None:
        self.capacity = data_config.sparse_id_buffer_size_mib << 20
        self.prefetch = data_config.prefetch_factor
        if self.capacity < _MIN_BYTES:
            raise ValueError("sparse_id_buffer_size_mib must be at least 32 or zero")
        if (
            num_workers < 1
            or self.prefetch < 1
            or not data_config.pin_memory
            or mp.get_start_method() != "fork"
            or not torch.accelerator.is_available()
        ):
            raise ValueError("Sparse buffers require fork workers and device pinning")
        slots = num_workers * self.prefetch
        required = slots * get_local_size() * self.capacity
        if shutil.disk_usage("/dev/shm").free < required:
            raise ValueError("Insufficient /dev/shm for the requested sparse buffers")
        self.state = mp.get_context("fork").Array("q", slots)
        self.buffers: Dict[int, torch.Tensor] = {}
        self._reported: Set[str] = set()
        self.pending: Optional[Tuple[str, int, int, torch.Tensor]] = None
        # Forked workers inherit the ID. The pinning thread resolves it in the parent.
        self.pool_id = id(self)
        _POOLS[self.pool_id] = self

    def _report_once(self, worker_id: int, reason: str, nbytes: int) -> None:
        """Sample the first worker to avoid logging every batch on every worker."""
        if worker_id == 0 and reason not in self._reported:
            self._reported.add(reason)
            logger.info("Sparse ID buffers: worker=0 %s bytes=%d", reason, nbytes)

    def reserve(
        self, group: str, count: int, dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        """Acquire a free worker-local slot without waiting for the pinning thread."""
        if self.pending is not None or dtype not in (torch.int32, torch.int64):
            return None
        worker = get_worker_info()
        if worker is None:
            return None
        nbytes = count * dtype.itemsize
        if not _MIN_BYTES <= nbytes <= self.capacity:
            reason = "below minimum" if nbytes < _MIN_BYTES else "above capacity"
            self._report_once(worker.id, reason, nbytes)
            return None
        start = worker.id * self.prefetch
        with self.state.get_lock():
            for slot in range(start, start + self.prefetch):
                if self.state[slot] <= 0:
                    generation = 1 - self.state[slot]
                    self.state[slot] = generation
                    break
            else:
                slot, generation = -1, 0
        if slot < 0:
            self._report_once(worker.id, "no free slot", nbytes)
            return None
        if slot not in self.buffers:
            self.buffers[slot] = torch.empty(
                self.capacity, dtype=torch.uint8, device="cpu"
            ).share_memory_()
            self._report_once(worker.id, "slot allocated", nbytes)
        view = self.buffers[slot][:nbytes].view(dtype)
        self.pending = group, slot, generation, view
        return view

    def stage(self, group: str, ids: torch.Tensor) -> torch.Tensor:
        """Stage the first eligible group and keep the normal tensor otherwise."""
        if ids.device.type != "cpu" or ids.ndim != 1 or not ids.is_contiguous():
            return ids
        shared = self.reserve(group, ids.numel(), ids.dtype)
        return ids if shared is None else shared.copy_(ids)

    def collate(self, batch: "Batch") -> Union["Batch", _SharedBatch]:
        """Attach a lease only if the final batch still owns the reserved view."""
        if self.pending is None:
            return batch
        group, slot, generation, view = self.pending
        if batch.sparse_features[group].values() is not view:
            raise RuntimeError("Shared sparse IDs changed before handoff")
        self.pending = None
        return _SharedBatch(batch, self.pool_id, group, slot, generation)
