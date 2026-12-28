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
import shutil
import weakref
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Optional, Set, Tuple, Union

import torch
from torch.utils.data import get_worker_info

from tzrec.utils.logging_util import logger

if TYPE_CHECKING:
    from tzrec.datasets.utils import Batch

_MIN_BYTES = 32 << 20
_POOLS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def _rank_cpus(spec: str, allowed: Optional[Set[int]] = None) -> Set[int]:
    """Resolve a shared CPU list or one list per local rank."""
    masks = spec.split(";")
    rank = int(os.environ.get("LOCAL_RANK", "0")) if len(masks) > 1 else 0
    if not 0 <= rank < len(masks):
        raise ValueError("Missing CPU list for local rank")
    cpus = set()
    for item in masks[rank].split(","):
        first, sep, last = item.partition("-")
        start, end = int(first), int(last if sep else first)
        if start < 0 or end < start:
            raise ValueError("Invalid CPU range")
        if allowed is not None and (end not in allowed or end - start >= len(allowed)):
            raise ValueError("CPU range exceeds the allowed CPUs")
        cpus.update(range(start, end + 1))
    return cpus


def _device_node(index: int) -> int:
    """Resolve a visible device to its Linux NUMA node in runtime order."""
    props = torch.cuda.get_device_properties(index)
    address = (
        f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    )
    node = int((Path("/sys/bus/pci/devices") / address / "numa_node").read_text())
    if node == -1:
        online = _rank_cpus(Path("/sys/devices/system/node/online").read_text())
        if len(online) == 1:
            return next(iter(online))
    if node < 0:
        raise ValueError("Unknown device NUMA node")
    return node


def _local_world_size() -> int:
    """Avoid assuming a single local process for distributed jobs."""
    size = os.getenv("LOCAL_WORLD_SIZE")
    if size is None:
        if int(os.getenv("WORLD_SIZE", "1")) > 1 or (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise ValueError("Set LOCAL_WORLD_SIZE for distributed training")
        logger.warning("LOCAL_WORLD_SIZE is unset, assuming one local process")
        size = "1"
    if not 0 <= int(os.getenv("LOCAL_RANK", "0")) < int(size):
        raise ValueError("Expected 0 <= LOCAL_RANK < LOCAL_WORLD_SIZE")
    return int(size)


def _auto_cpus() -> Tuple[Set[int], Set[int]]:
    """Split allowed node-local CPUs, keeping sibling threads together."""
    rank = int(os.getenv("LOCAL_RANK", "0"))
    size = _local_world_size()
    if size > torch.cuda.device_count():
        raise ValueError("Expected one visible device per local rank")
    if torch.cuda.current_device() != rank:
        raise ValueError("Current device does not match LOCAL_RANK")
    nodes = [_device_node(i) for i in range(size)]
    node = nodes[rank]
    system = Path("/sys/devices/system")
    spec = (system / "node" / f"node{node}" / "cpulist").read_text().strip()
    allowed = _rank_cpus(spec) & os.sched_getaffinity(0)
    # Target two logical CPUs per local rank, leaving at least half for workers.
    limit = min(2 * nodes.count(node), len(allowed) // 2)
    train: Set[int] = set()
    for cpu in sorted(allowed, reverse=True):
        if len(train) >= limit:
            break
        if cpu in train:
            continue
        path = system / "cpu" / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        siblings = _rank_cpus(path.read_text().strip()) & allowed
        if cpu not in siblings:
            raise ValueError("Invalid CPU sibling list")
        if len(train | siblings) <= len(allowed) // 2:
            train.update(siblings)
    if not train:
        raise ValueError("Too few allowed CPU cores on the device NUMA node")
    return train, allowed - train


def _bind_threads(cpus: Set[int], worker_id: Optional[int] = None) -> None:
    """Bind existing threads as well as threads created after initialization."""
    os.sched_setaffinity(0, cpus)
    for thread in Path("/proc/self/task").iterdir():
        try:
            os.sched_setaffinity(int(thread.name), cpus)
        except ProcessLookupError:
            continue
    if os.sched_getaffinity(0) != cpus:
        raise RuntimeError("Could not apply the requested CPU affinity")


def configure_affinity() -> Optional[Callable[[int], None]]:
    """Apply opt-in training affinity and return the worker initialization hook."""
    train = os.getenv("TZREC_TRAIN_CPUS")
    workers = os.getenv("TZREC_WORKER_CPUS")
    if not train and not workers:
        if os.getenv("TZREC_AUTO_AFFINITY") != "1":
            return None
        try:
            rank_cpus, worker_cpus = _auto_cpus()
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("Skipping automatic CPU affinity: %s", exc)
            return None
    else:
        if not train or not workers or not hasattr(os, "sched_getaffinity"):
            raise ValueError("Set both CPU lists on a Linux host")
        allowed = os.sched_getaffinity(0)
        rank_cpus, worker_cpus = (
            _rank_cpus(train, allowed),
            _rank_cpus(workers, allowed),
        )
        if rank_cpus & worker_cpus or not (rank_cpus | worker_cpus) <= allowed:
            raise ValueError("CPU lists must be disjoint subsets of the allowed CPUs")
    _bind_threads(rank_cpus)
    logger.info(
        "Loader CPU affinity: local_rank=%s train=%s workers=%s",
        os.getenv("LOCAL_RANK", "0"),
        sorted(rank_cpus),
        sorted(worker_cpus),
    )
    return partial(_bind_threads, worker_cpus)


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

    def __init__(self, workers: int, prefetch: int, capacity: int) -> None:
        self.capacity = capacity
        self.prefetch = prefetch
        self.state = mp.get_context("fork").Array("q", workers * prefetch)
        self.buffers: Dict[int, torch.Tensor] = {}
        self._reported: Set[str] = set()
        self.pending: Optional[Tuple[str, int, int, torch.Tensor]] = None
        # Forked workers inherit the ID. The pinning thread resolves it in the parent.
        self.pool_id = id(self)
        _POOLS[self.pool_id] = self

    @classmethod
    def from_env(
        cls, workers: int, prefetch: int, pin_memory: bool
    ) -> Optional["SparseBufferPool"]:
        """Check the transport and the node-wide shared memory budget before fork."""
        size = int(os.getenv("TZREC_SPARSE_BUFFER_MIB", "0")) << 20
        if not size:
            return None
        if size < _MIN_BYTES:
            raise ValueError("TZREC_SPARSE_BUFFER_MIB must be at least 32 or zero")
        if (
            workers < 1
            or prefetch < 1
            or not pin_memory
            or mp.get_start_method() != "fork"
            or not torch.accelerator.is_available()
        ):
            raise ValueError("Sparse buffers require fork workers and device pinning")
        slots = workers * prefetch * _local_world_size()
        if shutil.disk_usage("/dev/shm").free < slots * size:
            raise ValueError("Insufficient /dev/shm for the requested sparse buffers")
        return cls(workers, prefetch, size)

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
