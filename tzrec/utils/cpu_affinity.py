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

import os
from functools import partial
from pathlib import Path
from typing import Callable, Optional, Set, Tuple

import torch
from torch.numa import binding as numa
from torchrec.distributed.comm import get_local_rank, get_local_size

from tzrec.protos.train_pb2 import TrainConfig
from tzrec.utils.logging_util import logger


def _parse_cpus(spec: str, allowed: Optional[Set[int]] = None) -> Set[int]:
    """Parse a comma-separated list of CPU indices and ranges."""
    cpus = set()
    for item in spec.split(","):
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
    acc = torch.accelerator.current_accelerator()
    props = torch.get_device_module(acc).get_device_properties(index)
    address = (
        f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    )
    node = int((Path("/sys/bus/pci/devices") / address / "numa_node").read_text())
    if node == -1:
        online = _parse_cpus(Path("/sys/devices/system/node/online").read_text())
        if len(online) == 1:
            return next(iter(online))
    if node < 0:
        raise ValueError("Unknown device NUMA node")
    return node


def _auto_cpus(rank: int) -> Tuple[Set[int], Set[int]]:
    """Split allowed node-local CPUs, keeping sibling threads together."""
    size = get_local_size()
    if not 0 <= rank < size:
        raise ValueError("Invalid LOCAL_RANK for automatic CPU affinity")
    if size > torch.accelerator.device_count():
        raise ValueError("Expected one visible device per local rank")
    if torch.accelerator.current_device_index() != rank:
        raise ValueError("Current device does not match LOCAL_RANK")
    nodes = [_device_node(i) for i in range(size)]
    node = nodes[rank]
    allowed = numa._get_allowed_logical_cpu_indices_for_numa_node(numa_node_index=node)
    # Target two logical CPUs per local rank, leaving at least half for workers.
    limit = min(2 * nodes.count(node), len(allowed) // 2)
    train: Set[int] = set()
    for cpu in sorted(allowed, reverse=True):
        if len(train) >= limit:
            break
        if cpu in train:
            continue
        siblings = (
            numa._get_logical_cpu_indices_sharing_same_physical_core_as(
                logical_cpu_index=cpu
            )
            & allowed
        )
        if cpu not in siblings:
            raise ValueError("Invalid CPU sibling list")
        if len(train | siblings) <= len(allowed) // 2:
            train.update(siblings)
    if not train:
        raise ValueError("Too few allowed CPU cores on the device NUMA node")
    return train, allowed - train


def _bind_threads(cpus: Set[int], worker_id: Optional[int] = None) -> None:
    """Verify the calling thread after PyTorch's best-effort thread binding."""
    # PyTorch preserves threads with a different affinity mask.
    numa._bind_all_threads_in_current_process_to_logical_cpus(logical_cpu_indices=cpus)
    if os.sched_getaffinity(0) != cpus:
        raise RuntimeError("Could not apply the requested CPU affinity")


def configure_affinity(
    train_config: TrainConfig,
) -> Optional[Callable[[int], None]]:
    """Apply explicit or automatic CPU placement and return the worker hook."""
    cpu_bindings = train_config.cpu_bindings
    if not train_config.auto_cpu_affinity and not cpu_bindings:
        return None
    rank = get_local_rank()
    if cpu_bindings:
        if len(cpu_bindings) == 1:
            binding = cpu_bindings[0]
        else:
            if len(cpu_bindings) != get_local_size() or not 0 <= rank < len(
                cpu_bindings
            ):
                raise ValueError("Provide one CPU binding or one per local rank")
            binding = cpu_bindings[rank]
        if (
            not binding.train_cpus
            or not binding.worker_cpus
            or not hasattr(os, "sched_getaffinity")
        ):
            raise ValueError("Set both CPU lists on a Linux host")
        allowed = os.sched_getaffinity(0)
        rank_cpus = _parse_cpus(binding.train_cpus, allowed)
        worker_cpus = _parse_cpus(binding.worker_cpus, allowed)
        if rank_cpus & worker_cpus or not (rank_cpus | worker_cpus) <= allowed:
            raise ValueError("CPU lists must be disjoint subsets of the allowed CPUs")
    else:
        try:
            rank_cpus, worker_cpus = _auto_cpus(rank)
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("Skipping automatic CPU affinity: %s", exc)
            return None
    _bind_threads(rank_cpus)
    logger.info(
        "Loader CPU affinity: local_rank=%d train=%s workers=%s",
        rank,
        sorted(rank_cpus),
        sorted(worker_cpus),
    )
    return partial(_bind_threads, worker_cpus)
