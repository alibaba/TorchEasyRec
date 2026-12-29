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
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.numa import binding as numa

from tzrec.protos.train_pb2 import CpuBinding, TrainConfig
from tzrec.utils import cpu_affinity
from tzrec.utils.cpu_affinity import configure_affinity


class CpuAffinityTest(unittest.TestCase):
    def test_automatic_affinity(self):
        # Device order differs from NUMA node order. The job sees a partial CPU set.
        topology = {
            "/sys/bus/pci/devices/0000:1a:00.0/numa_node": "1",
            "/sys/bus/pci/devices/0000:07:00.0/numa_node": "0",
        }
        devices = [
            SimpleNamespace(pci_domain_id=0, pci_bus_id=bus, pci_device_id=0)
            for bus in (26, 7)
        ]
        with (
            patch.object(cpu_affinity, "get_local_rank", return_value=0) as rank,
            patch.object(cpu_affinity, "get_local_size", return_value=2),
            patch.object(torch.accelerator, "device_count", return_value=2),
            patch.object(torch.accelerator, "current_device_index", return_value=0),
            patch.object(torch.accelerator, "current_accelerator", return_value="cuda"),
            patch.object(torch, "get_device_module") as module,
            patch.object(Path, "read_text", lambda path: topology[str(path)]),
            patch.object(
                numa,
                "_get_allowed_logical_cpu_indices_for_numa_node",
                return_value={4, 6, 7, 12, 15},
            ) as allowed,
            patch.object(
                numa,
                "_get_logical_cpu_indices_sharing_same_physical_core_as",
                return_value={7, 15, 23},
            ) as siblings,
            patch.object(cpu_affinity, "_bind_threads") as bind,
        ):
            module.return_value.get_device_properties.side_effect = devices
            initialize = configure_affinity(TrainConfig(auto_cpu_affinity=True))
            module.assert_called_with("cuda")
            allowed.assert_called_once_with(numa_node_index=1)
            siblings.assert_called_once_with(logical_cpu_index=15)
            rank.assert_called_once_with()
            bind.assert_called_once_with({7, 15})
            initialize(0)
            bind.assert_called_with({4, 6, 12}, 0)

    def test_unknown_device_node(self):
        device = SimpleNamespace(pci_domain_id=0, pci_bus_id=7, pci_device_id=0)
        with (
            patch.object(torch, "get_device_module") as module,
            patch.object(Path, "read_text", side_effect=["-1", "0", "-1", "0-1"]),
        ):
            module.return_value.get_device_properties.return_value = device
            self.assertEqual(cpu_affinity._device_node(0), 0)
            with self.assertRaisesRegex(ValueError, "Unknown device NUMA"):
                cpu_affinity._device_node(0)

    def test_automatic_affinity_fallback(self):
        with (
            patch.object(cpu_affinity, "get_local_rank", return_value=0),
            patch.object(cpu_affinity, "get_local_size", return_value=1),
            patch.object(torch.accelerator, "device_count", return_value=1),
            patch.object(torch.accelerator, "current_device_index", return_value=0),
            patch.object(cpu_affinity, "_device_node", return_value=0),
            patch.object(
                numa,
                "_get_allowed_logical_cpu_indices_for_numa_node",
                return_value={2},
            ) as read,
            patch.object(cpu_affinity, "_bind_threads") as bind,
        ):
            self.assertIsNone(configure_affinity(TrainConfig(auto_cpu_affinity=True)))
            read.side_effect = FileNotFoundError()
            self.assertIsNone(configure_affinity(TrainConfig(auto_cpu_affinity=True)))
            bind.assert_not_called()

    def test_bind_threads_checks_calling_thread(self):
        with (
            patch.object(
                numa, "_bind_all_threads_in_current_process_to_logical_cpus"
            ) as bind,
            patch.object(os, "sched_getaffinity", side_effect=[{0, 1}, {0}]),
        ):
            cpu_affinity._bind_threads({0, 1})
            bind.assert_called_once_with(logical_cpu_indices={0, 1})
            with self.assertRaisesRegex(RuntimeError, "CPU affinity"):
                cpu_affinity._bind_threads({0, 1})

    def test_cpu_bindings(self):
        shared = CpuBinding(train_cpus="0", worker_cpus="1")
        local = CpuBinding(train_cpus="2,3", worker_cpus="4-5")
        with (
            patch.object(cpu_affinity, "get_local_rank", return_value=1) as rank,
            patch.object(cpu_affinity, "get_local_size", return_value=2),
            patch.object(os, "sched_getaffinity", return_value=set(range(6))),
            patch.object(cpu_affinity, "_bind_threads") as bind,
        ):
            self.assertIsNone(configure_affinity(TrainConfig()))
            rank.assert_not_called()
            bind.assert_not_called()
            initialize = configure_affinity(TrainConfig(cpu_bindings=[shared]))
            bind.assert_called_once_with({0})
            initialize(0)
            bind.assert_called_with({1}, 0)
            initialize = configure_affinity(
                TrainConfig(auto_cpu_affinity=True, cpu_bindings=[shared, local])
            )
            bind.assert_called_with({2, 3})
            initialize(0)
            bind.assert_called_with({4, 5}, 0)

    def test_invalid_bindings(self):
        binding = CpuBinding(train_cpus="0", worker_cpus="1")
        with (
            patch.object(cpu_affinity, "get_local_rank", return_value=2) as rank,
            patch.object(cpu_affinity, "get_local_size", return_value=2),
            patch.object(os, "sched_getaffinity", return_value={0, 1}),
            patch.object(cpu_affinity, "_bind_threads") as bind,
        ):
            with self.assertRaisesRegex(ValueError, "local rank"):
                configure_affinity(TrainConfig(cpu_bindings=[binding, binding]))
            rank.return_value = 0
            with self.assertRaisesRegex(ValueError, "local rank"):
                configure_affinity(TrainConfig(cpu_bindings=[binding] * 3))
            binding.worker_cpus = ""
            with self.assertRaisesRegex(ValueError, "both CPU lists"):
                configure_affinity(
                    TrainConfig(auto_cpu_affinity=True, cpu_bindings=[binding])
                )
            binding.worker_cpus = "0"
            with self.assertRaisesRegex(ValueError, "disjoint"):
                configure_affinity(TrainConfig(cpu_bindings=[binding]))
            binding.worker_cpus = "2"
            with self.assertRaisesRegex(ValueError, "allowed CPUs"):
                configure_affinity(TrainConfig(cpu_bindings=[binding]))
            bind.assert_not_called()

    def test_reject_range_before_expansion(self):
        with patch.object(cpu_affinity, "range", create=True) as expand:
            with self.assertRaisesRegex(ValueError, "CPU range"):
                cpu_affinity._parse_cpus("0-2147483647", {0, 1})
            expand.assert_not_called()
