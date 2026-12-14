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

"""Homogeneous per-rank host and secondary-storage capacity budgets.

Ranks are assumed to share one uniform deployment: the planning rank's
local observation is representative for the whole job, and sharing counts
come from configuration, not from filesystem or pool discovery.
"""

import mmap
import os
from typing import Optional

import psutil

# cgroup v1 uses page-aligned LONG_MAX to indicate unlimited memory.
_CGROUP_V1_UNLIMITED_BYTES = (1 << 63) - mmap.PAGESIZE


def _container_memory_limit_bytes() -> int:
    """Use the finite cgroup memory limit or fall back to physical RAM.

    A fixed container limit keeps the planner budget stable across hosts
    with different visible RAM. ``HOST_MEMORY_LIMIT_BYTES`` caps either source.
    """
    for path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        try:
            with open(path) as f:
                limit = int(f.read())
        except (OSError, ValueError):
            continue
        if 0 < limit < _CGROUP_V1_UNLIMITED_BYTES:
            total = limit
            break
    else:
        total = psutil.virtual_memory().total

    env_limit = os.environ.get("HOST_MEMORY_LIMIT_BYTES")
    if env_limit is not None:
        try:
            limit_bytes = int(env_limit.strip())
        except ValueError as err:
            raise ValueError(
                f"HOST_MEMORY_LIMIT_BYTES must be a positive integer, got {env_limit!r}"
            ) from err
        if limit_bytes <= 0:
            raise ValueError(
                f"HOST_MEMORY_LIMIT_BYTES must be positive, got {limit_bytes}"
            )
        total = min(total, limit_bytes)
    return total


def host_memory_capacity_per_rank(
    *, local_world_size: int, reserve_percent: float
) -> int:
    """Host memory one rank may use for embeddings, in bytes.

    The measured budget is the container's RAM less ``reserve_percent``
    (zero disables only the margin), split evenly among the ranks sharing
    one host; the caller must not divide the result again.

    Args:
        local_world_size: ranks sharing one host; at least one.
        reserve_percent: fraction held back for everything but embeddings,
            between 0 and 1.

    Returns:
        Integer bytes per rank, ready for ``Topology(ddr_cap=...)``.
    """
    assert 0 <= reserve_percent <= 1
    assert local_world_size >= 1
    total = _container_memory_limit_bytes()
    return int(total * (1 - reserve_percent) / local_world_size)


def ssd_capacity_per_rank(
    root_dir: str,
    *,
    sharing_ranks: int,
    budget_bytes: Optional[int] = None,
    reserve_bytes: int = 0,
) -> int:
    """Secondary-storage bytes one rank may use for RocksDB growth.

    Reads the free space of ``root_dir`` (through its nearest existing
    ancestor when the root does not exist yet), caps it by the configured
    budget, removes the reserve and splits the rest across the ranks that
    share the volume. The caller must not subtract the reserve again.

    Args:
        root_dir: the working databases' storage root; never created here.
        sharing_ranks: ranks sharing the volume behind it; at least one.
        budget_bytes: optional job budget for the whole sharing scope.
        reserve_bytes: bytes kept free beyond the projected peak.

    Returns:
        Integer bytes per rank, ready for ``Topology(ssd_cap=...)``; zero
        when nothing is left after the reserve.
    """
    assert sharing_ranks >= 1
    assert reserve_bytes >= 0
    path = os.path.realpath(root_dir)
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    st = os.statvfs(path)
    available = st.f_bavail * st.f_frsize
    if budget_bytes is not None:
        available = min(available, budget_bytes)
    return max(0, available - reserve_bytes) // sharing_ranks
