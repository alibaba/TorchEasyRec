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
from torch import distributed as dist
from torch.multiprocessing import spawn

from tzrec.metrics.xauc import XAUC, sampling_xauc
from tzrec.utils.test_util import make_test_dir, mark_ci_scope


def _distributed_in_batch_worker(rank, test_dir):
    dist.init_process_group(
        "gloo",
        init_method="file://" + os.path.abspath(os.path.join(test_dir, "rendezvous")),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        metric = XAUC(in_batch=True)
        # Rank 0 has 2 valid batches (1.0, 0.0) plus a singleton tail batch;
        # rank 1 has 1 valid batch (1.0). Global mean across 3 batches = 2/3.
        if rank == 0:
            metric.update(torch.tensor([0.1, 0.9]), torch.tensor([1.0, 2.0]))
            metric.update(torch.tensor([0.9, 0.1]), torch.tensor([1.0, 2.0]))
            metric.update(torch.tensor([0.5]), torch.tensor([1.0]))
        else:
            metric.update(torch.tensor([0.2, 0.8]), torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(metric.compute(), torch.tensor(2 / 3))

        # Empty rank still participates cleanly without deadlock.
        metric.reset()
        if rank == 0:
            metric.update(torch.tensor([0.1, 0.9]), torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(metric.compute(), torch.tensor(1.0))

        # Reset with no valid batches returns NaN on all ranks.
        metric.reset()
        assert torch.isnan(metric.compute())
    finally:
        dist.destroy_process_group()


class XAUCTest(unittest.TestCase):
    def test_xauc_1(self):
        metric = XAUC(sample_ratio=1.0, in_batch=True)
        preds = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        target = torch.tensor([0.2, 0.3, 0.5, 0.4, 0.3, 0.2, 0.8, 0.9])
        metric.update(preds, target)
        value = metric.compute()
        torch.testing.assert_close(value, torch.tensor(0.6786), rtol=1e-4, atol=1e-4)

    def test_xauc_2(self):
        res = []

        for _ in range(300):
            metric = XAUC(sample_ratio=1.0)
            preds = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
            target = torch.tensor([0.2, 0.3, 0.5, 0.4, 0.3, 0.2, 0.8, 0.9])
            metric.update(preds, target)
            value = metric.compute()
            res.append(value)
        mean_value = np.mean(res)

        torch.testing.assert_close(mean_value, 0.6786, rtol=1e-2, atol=1e-2)

    def test_in_batch_xauc_ignores_singleton_and_empty(self):
        metric = XAUC(in_batch=True)
        self.assertTrue(torch.isnan(metric.compute()))

        metric.update(torch.tensor([0.5]), torch.tensor([1.0]))
        self.assertTrue(torch.isnan(metric.compute()))

        metric.update(torch.tensor([0.1, 0.9]), torch.tensor([1.0, 2.0]))
        metric.update(torch.tensor([0.9, 0.1]), torch.tensor([1.0, 2.0]))
        metric.update(torch.tensor([0.3]), torch.tensor([5.0]))
        torch.testing.assert_close(metric.compute(), torch.tensor(0.5))

        metric.reset()
        self.assertTrue(torch.isnan(metric.compute()))

    def test_in_batch_xauc_distributed(self):
        test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, test_dir)
        spawn(_distributed_in_batch_worker, args=(test_dir,), nprocs=2, join=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    @mark_ci_scope("gpu")
    def test_in_batch_xauc_cuda(self):
        metric = XAUC(in_batch=True).cuda()
        metric.update(
            torch.tensor([0.1, 0.9], device="cuda"),
            torch.tensor([1.0, 2.0], device="cuda"),
        )
        torch.testing.assert_close(metric.compute(), torch.tensor(1.0, device="cuda"))


class SamplingXAUCTest(unittest.TestCase):
    def test_ordering(self):
        target = torch.tensor([1.0, 2.0])
        correct = sampling_xauc(torch.tensor([0.1, 0.2]), target, 2, 100)
        incorrect = sampling_xauc(torch.tensor([0.2, 0.1]), target, 2, 100)

        torch.testing.assert_close(correct, torch.tensor(1.0))
        torch.testing.assert_close(incorrect, torch.tensor(0.0))


if __name__ == "__main__":
    unittest.main()
