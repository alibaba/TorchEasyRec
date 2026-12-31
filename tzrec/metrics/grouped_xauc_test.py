# Copyright (c) 2025, Alibaba Group;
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
import shutil
import unittest
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tzrec.metrics.grouped_xauc import GroupedXAUC
from tzrec.utils.test_util import make_test_dir, mark_ci_scope


def _distributed_grouped_xauc_worker(rank, store):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        # Groups are weighted by sample count: two perfectly ranked groups
        # contribute 4 rows, the reversed group 6.
        metric = GroupedXAUC(max_pairs_per_group=100)
        if rank == 0:
            target = torch.tensor([0.0, 1.0, 0.0, 1.0])
            metric.update(target, target, torch.tensor([0, 0, 2, 2]))
        else:
            target = torch.arange(6, dtype=torch.float32)
            metric.update(-target, target, torch.ones(6, dtype=torch.int64))
        torch.testing.assert_close(metric.compute(), torch.tensor(0.4))

        # A group split across ranks is routed whole: group 10 (count=2,
        # xauc=1.0) and group 11 (count=2, xauc=0.0) average to 0.5.
        metric.reset()
        if rank == 0:
            metric.update(torch.tensor([0.1]), torch.tensor([1.0]), torch.tensor([10]))
            metric.update(torch.tensor([0.9]), torch.tensor([1.0]), torch.tensor([11]))
        else:
            metric.update(
                torch.tensor([0.8, 0.2]),
                torch.tensor([2.0, 2.0]),
                torch.tensor([10, 11]),
            )
        torch.testing.assert_close(metric.compute(), torch.tensor(0.5))

        # An empty rank with a negative group key still joins the exchange.
        metric.reset()
        if rank == 0:
            metric.update(
                torch.tensor([0.1, 0.9]),
                torch.tensor([1.0, 2.0]),
                torch.tensor([-3, -3]),
            )
        torch.testing.assert_close(metric.compute(), torch.tensor(1.0))

        # No samples on any rank returns NaN everywhere.
        metric.reset()
        assert torch.isnan(metric.compute())
    finally:
        dist.destroy_process_group()


class GroupedXAUCTest(unittest.TestCase):
    def test_grouped_xauc(self):
        metric = GroupedXAUC(max_pairs_per_group=100)
        metric.update(
            torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
            torch.tensor([1.0, 2.0, 2.0, 1.0, 9.0]),
            torch.tensor([10, 10, 20, 20, 30]),
        )

        # group 10 is ordered, group 20 is reversed and the single-sample
        # group 30 is ignored, so the weighted mean stays 0.5.
        torch.testing.assert_close(metric.compute(), torch.tensor(0.5))

    def test_grouped_xauc_sampling(self):
        res = []

        for _ in range(300):
            metric = GroupedXAUC(max_pairs_per_group=2)
            preds = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
            target = torch.tensor([0.2, 0.3, 0.5, 0.4, 0.3, 0.2, 0.8, 0.9])
            group_id = torch.tensor([1, 2, 2, 1, 3, 3, 4, 4])
            metric.update(preds, target, group_id)
            value = metric.compute()
            res.append(value)
        mean_value = np.mean(res)

        torch.testing.assert_close(mean_value, 0.75, rtol=1e-2, atol=1e-2)

    def test_accepts_string_max_pairs_per_group(self):
        metric = GroupedXAUC(max_pairs_per_group="100")
        self.assertEqual(metric.max_pairs_per_group, 100)
        with self.assertRaises(ValueError):
            GroupedXAUC(max_pairs_per_group="0")
        with self.assertRaises(ValueError):
            GroupedXAUC(max_pairs_per_group=-1)

    def test_preserves_ordering_precision(self):
        metric = GroupedXAUC(max_pairs_per_group=100)
        metric.update(
            torch.tensor([0.5, 0.500000001], dtype=torch.float64),
            torch.tensor([16777216, 16777217], dtype=torch.int64),
            torch.tensor([7, 7]),
        )

        torch.testing.assert_close(metric.compute(), torch.tensor(1.0))

    def test_empty_and_singletons_return_nan(self):
        metric = GroupedXAUC()
        self.assertTrue(torch.isnan(metric.compute()))
        metric.update(
            torch.tensor([0.1, 0.2]),
            torch.tensor([1.0, 2.0]),
            torch.tensor([10, 20]),
        )
        self.assertTrue(torch.isnan(metric.compute()))

    def test_distributed_merge(self):
        test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, test_dir)
        store = os.path.abspath(os.path.join(test_dir, "rendezvous"))
        mp.spawn(_distributed_grouped_xauc_worker, args=(store,), nprocs=2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    @mark_ci_scope("gpu")
    def test_cuda_inputs(self):
        metric = GroupedXAUC().cuda()
        metric.update(
            torch.tensor([0.1, 0.9], device="cuda", requires_grad=True),
            torch.tensor([1.0, 2.0], device="cuda"),
            torch.tensor([10, 10], device="cuda"),
        )
        torch.testing.assert_close(metric.compute(), torch.tensor(1.0, device="cuda"))
        self.assertEqual(metric.preds[0].device.type, "cpu")
        self.assertFalse(metric.preds[0].requires_grad)


if __name__ == "__main__":
    unittest.main()
