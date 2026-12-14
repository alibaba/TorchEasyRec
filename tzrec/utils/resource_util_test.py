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

import mmap
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from parameterized import param, parameterized

from tzrec.utils import resource_util
from tzrec.utils.test_util import make_test_dir, parameterized_name_func

GIB = 1 << 30


def _container(total, files):
    def fake_open(path, *args, **kwargs):
        if path in files:
            return mock.mock_open(read_data=files[path])()
        raise OSError(path)

    return (
        mock.patch.object(
            resource_util.psutil,
            "virtual_memory",
            return_value=SimpleNamespace(total=total),
        ),
        mock.patch("builtins.open", side_effect=fake_open),
    )


class HostMemoryCapacityTest(unittest.TestCase):
    """Effective per-rank host capacity: container limit, reserve, sharing."""

    @parameterized.expand(
        [
            param("positive_reserve", reserve=0.15, lws=8, files={}, total=1 << 40),
            param("explicit_reserve", reserve=0.5, lws=8, files={}, total=1 << 40),
            param("zero_reserve", reserve=0.0, lws=8, files={}, total=1 << 40),
            param(
                "container_capped",
                reserve=0.15,
                lws=8,
                files={"/sys/fs/cgroup/memory.max": str(128 * GIB)},
                total=128 * GIB,
            ),
            param(
                "unlimited_cgroup",
                reserve=0.15,
                lws=8,
                files={"/sys/fs/cgroup/memory.max": "max"},
                total=1 << 40,
            ),
            param(
                "invalid_cgroup",
                reserve=0.15,
                lws=8,
                files={"/sys/fs/cgroup/memory.max": "invalid"},
                total=1 << 40,
            ),
            param("single_rank", reserve=0.15, lws=1, files={}, total=1 << 40),
            param(
                "v1_container_capped",
                reserve=0.0,
                lws=8,
                files={"/sys/fs/cgroup/memory/memory.limit_in_bytes": str(128 * GIB)},
                total=128 * GIB,
            ),
            param(
                "v1_unlimited_sentinel",
                reserve=0.0,
                lws=8,
                files={
                    "/sys/fs/cgroup/memory/memory.limit_in_bytes": str((1 << 63) - 1)
                },
                total=1 << 40,
            ),
            param(
                "v1_page_aligned_unlimited",
                reserve=0.0,
                lws=1,
                files={
                    "/sys/fs/cgroup/memory/memory.limit_in_bytes": str(
                        (1 << 63) - mmap.PAGESIZE
                    )
                },
                total=1 << 40,
            ),
            param(
                "v2_unlimited_falls_back_to_v1",
                reserve=0.0,
                lws=1,
                files={
                    "/sys/fs/cgroup/memory.max": "max",
                    "/sys/fs/cgroup/memory/memory.limit_in_bytes": str(128 * GIB),
                },
                total=128 * GIB,
            ),
            param(
                "v2_takes_precedence_over_v1",
                reserve=0.0,
                lws=1,
                files={
                    "/sys/fs/cgroup/memory.max": str(128 * GIB),
                    "/sys/fs/cgroup/memory/memory.limit_in_bytes": str(64 * GIB),
                },
                total=128 * GIB,
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_effective_capacity(self, _, reserve, lws, files, total):
        patches = _container(1 << 40, files)
        with patches[0], patches[1]:
            got = resource_util.host_memory_capacity_per_rank(
                local_world_size=lws, reserve_percent=reserve
            )
        self.assertEqual(got, int(total * (1 - reserve) / lws))

    @parameterized.expand(
        [
            ("v2", "/sys/fs/cgroup/memory.max"),
            ("v1", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        ],
        name_func=parameterized_name_func,
    )
    def test_cgroup_limit_above_visible_ram(self, _, path):
        patches = _container(176 * GIB, {path: str(180 * GIB)})
        with patches[0] as virtual_memory, patches[1]:
            got = resource_util.host_memory_capacity_per_rank(
                local_world_size=2, reserve_percent=0.2
            )
        self.assertEqual(got, 72 * GIB)
        virtual_memory.assert_not_called()

    def test_zero_reserve_respects_container_limit(self):
        # A zero reserve drops only the margin: the 128 GiB container cap,
        # not the 1 TiB of node RAM, still bounds the budget.
        patches = _container(1 << 40, {"/sys/fs/cgroup/memory.max": str(128 * GIB)})
        with patches[0], patches[1]:
            got = resource_util.host_memory_capacity_per_rank(
                local_world_size=8, reserve_percent=0.0
            )
        self.assertEqual(got, 16 * GIB)

    @parameterized.expand(
        [
            param(
                "caps_host_ram", files={}, env_limit=64 * GIB, expected_total=64 * GIB
            ),
            param(
                "caps_below_cgroup",
                files={"/sys/fs/cgroup/memory.max": str(128 * GIB)},
                env_limit=64 * GIB,
                expected_total=64 * GIB,
            ),
            param(
                "bounded_by_cgroup",
                files={"/sys/fs/cgroup/memory.max": str(128 * GIB)},
                env_limit=256 * GIB,
                expected_total=128 * GIB,
            ),
            param(
                "caps_above_host_ram",
                files={"/sys/fs/cgroup/memory.max": str(2 << 40)},
                env_limit=1536 * GIB,
                expected_total=1536 * GIB,
            ),
            param(
                "bounded_by_host_ram",
                files={},
                env_limit=2 << 40,
                expected_total=1 << 40,
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_host_memory_limit_bytes_env(self, _, files, env_limit, expected_total):
        patches = _container(1 << 40, files)
        with (
            patches[0],
            patches[1],
            mock.patch.dict(os.environ, {"HOST_MEMORY_LIMIT_BYTES": str(env_limit)}),
        ):
            got = resource_util.host_memory_capacity_per_rank(
                local_world_size=4, reserve_percent=0.25
            )
        self.assertEqual(got, int(expected_total * 0.75 / 4))

    @parameterized.expand(
        [
            param("zero", raw="0"),
            param("negative", raw="-1"),
            param("non_integer", raw="64G"),
            param("empty", raw=""),
        ],
        name_func=parameterized_name_func,
    )
    def test_host_memory_limit_bytes_rejects_invalid_values(self, _, raw):
        patches = _container(1 << 40, {})
        with (
            patches[0],
            patches[1],
            mock.patch.dict(os.environ, {"HOST_MEMORY_LIMIT_BYTES": raw}),
            self.assertRaises(ValueError),
        ):
            resource_util.host_memory_capacity_per_rank(
                local_world_size=1, reserve_percent=0.0
            )


class SSDCapacityTest(unittest.TestCase):
    """Per-rank secondary-storage quota under a configured sharing scope."""

    def _statvfs_patch(self, avail):
        return mock.patch.object(
            os,
            "statvfs",
            return_value=SimpleNamespace(f_bavail=avail, f_frsize=1),
        )

    def test_node_local_versus_all_node_sharing(self):
        # 800 GiB free: 4 ranks on one node get 200 GiB each, a shared
        # cross-node volume with 8 ranks gets 100 GiB each.
        root = os.path.realpath(make_test_dir())
        with self._statvfs_patch(800 * GIB):
            self.assertEqual(
                resource_util.ssd_capacity_per_rank(
                    root, sharing_ranks=4, reserve_bytes=0
                ),
                200 * GIB,
            )
            self.assertEqual(
                resource_util.ssd_capacity_per_rank(
                    root, sharing_ranks=8, reserve_bytes=0
                ),
                100 * GIB,
            )

    def test_budget_caps_free_space_and_reserve(self):
        root = os.path.realpath(make_test_dir())
        with self._statvfs_patch(1900 * GIB):
            self.assertEqual(
                resource_util.ssd_capacity_per_rank(
                    root,
                    sharing_ranks=8,
                    budget_bytes=800 * GIB,
                    reserve_bytes=16 * GIB,
                ),
                (800 * GIB - 16 * GIB) // 8,
            )

    def test_zero_remaining_quota(self):
        # Free space below the reserve leaves zero capacity.
        root = os.path.realpath(make_test_dir())
        with self._statvfs_patch(10 * GIB):
            self.assertEqual(
                resource_util.ssd_capacity_per_rank(
                    root, sharing_ranks=1, reserve_bytes=16 * GIB
                ),
                0,
            )

    def test_missing_root_uses_nearest_ancestor(self):
        root = os.path.join(os.path.realpath(make_test_dir()), "not", "yet")
        with self._statvfs_patch(800 * GIB):
            self.assertEqual(
                resource_util.ssd_capacity_per_rank(
                    root, sharing_ranks=1, reserve_bytes=0
                ),
                800 * GIB,
            )
        self.assertFalse(os.path.exists(root))


if __name__ == "__main__":
    unittest.main()
