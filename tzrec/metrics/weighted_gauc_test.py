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
import shutil
import unittest
from datetime import timedelta

import numpy as np
import torch
from parameterized import parameterized
from sklearn.metrics import roc_auc_score
from torch import distributed as dist
from torch.multiprocessing import spawn

from tzrec.metrics.weighted_gauc import WeightedGAUC
from tzrec.utils.test_util import make_test_dir, parameterized_name_func


def _distributed_worker(rank, test_dir):
    dist.init_process_group(
        "gloo",
        init_method="file://" + os.path.abspath(os.path.join(test_dir, "rendezvous")),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        # Each rank alone has no valid groups; the complete weighted AUC is 1/3.
        metric = WeightedGAUC()
        metric.update(
            torch.tensor([0.1, 0.8, 0.7] if rank == 0 else [0.9, 0.1, 0.2]),
            torch.tensor([rank, rank, rank]),
            torch.tensor([1, 2, 2]),
        )
        torch.testing.assert_close(metric.compute(), torch.tensor(1 / 3))
        assert metric.valid_groups.item() == 2
        assert metric.valid_samples.item() == 6

        # An empty sender and an owner receiving no samples still participate.
        metric.reset()
        if rank == 0:
            metric.update(
                torch.tensor([0.9, 0.1]), torch.tensor([0, 1]), torch.tensor([8, 8])
            )
        torch.testing.assert_close(metric.compute(), torch.tensor(0.0))
        assert metric.valid_groups.item() == 1
        assert metric.valid_samples.item() == 2
        metric.reset()
        assert torch.isnan(metric.compute())
        assert metric.valid_samples.item() == 0
    finally:
        dist.destroy_process_group()


class WeightedGAUCTest(unittest.TestCase):
    def test_weighted_and_split_batches(self):
        metric = WeightedGAUC()
        metric.update(
            torch.tensor([0.1, 0.8, 0.7], requires_grad=True),
            torch.tensor([0, 0, 0]),
            torch.tensor([1, 2, 2]),
        )
        metric.update(
            torch.tensor([0.9, 0.1, 0.2]),
            torch.tensor([1, 1, 1]),
            torch.tensor([1, 2, 2]),
        )
        torch.testing.assert_close(metric.compute(), torch.tensor(1 / 3))
        self.assertEqual(metric.valid_groups.item(), 2)
        self.assertEqual(metric.valid_samples.item(), 6)
        self.assertFalse(metric.preds[0].requires_grad)
        self.assertEqual(metric.preds[0].device.type, "cpu")
        torch.testing.assert_close(metric.compute(), torch.tensor(1 / 3))
        metric.reset()
        metric.update(
            torch.tensor([0.5, 0.5]), torch.tensor([0, 1]), torch.tensor([3, 3])
        )
        torch.testing.assert_close(metric.compute(), torch.tensor(0.5))
        self.assertEqual(metric.valid_groups.item(), 1)
        self.assertEqual(metric.valid_samples.item(), 2)

    @parameterized.expand(
        [
            ("empty", [], [], [], None, 0),
            ("only_positive", [0.1, 0.2], [1, 1], [1, 1], None, 0),
            ("only_negative", [0.1, 0.2], [0, 0], [1, 1], None, 0),
            ("singletons", [0.1, 0.2], [0, 1], [1, 2], None, 0),
            ("ties", [0.1, 0.1, 0.9], [0, 1, 1], [1, 1, 1], 0.75, 3),
            ("invalid_excluded", [0.1, 0.9, 0.5], [0, 1, 1], [1, 1, 2], 1.0, 2),
            ("large_ids", [0.1, 0.9], [0, 1], [2**60, 2**60], 1.0, 2),
        ],
        name_func=parameterized_name_func,
    )
    def test_edge_cases(self, name, preds, labels, groups, expected, samples):
        metric = WeightedGAUC()
        metric.update(torch.tensor(preds), torch.tensor(labels), torch.tensor(groups))
        result = metric.compute()
        if expected is None:
            self.assertTrue(torch.isnan(result))
        else:
            torch.testing.assert_close(result, torch.tensor(expected))
        self.assertEqual(metric.valid_samples.item(), samples)

    def test_random_reference(self):
        rng = np.random.default_rng(2026)
        preds = rng.integers(0, 10, size=1000) / 10
        target = rng.integers(0, 2, size=1000)
        groups = rng.integers(-5, 50, size=1000)
        numerator, denominator, valid_groups = 0.0, 0, 0
        for group in np.unique(groups):
            mask = groups == group
            if len(np.unique(target[mask])) == 2:
                numerator += roc_auc_score(target[mask], preds[mask]) * mask.sum()
                denominator += mask.sum()
                valid_groups += 1
        metric = WeightedGAUC()
        for start in range(0, 1000, 37):
            metric.update(
                torch.tensor(preds[start : start + 37]),
                torch.tensor(target[start : start + 37]),
                torch.tensor(groups[start : start + 37]),
            )
        self.assertAlmostEqual(
            metric.compute().item(), numerator / denominator, places=6
        )
        self.assertEqual(metric.valid_samples.item(), denominator)
        self.assertEqual(metric.valid_groups.item(), valid_groups)

    def test_distributed_merge(self):
        test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, test_dir)
        spawn(_distributed_worker, args=(test_dir,), nprocs=2, join=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_inputs(self):
        metric = WeightedGAUC().cuda()
        metric.update(
            torch.tensor([0.1, 0.9], device="cuda"),
            torch.tensor([0, 1], device="cuda"),
            torch.tensor([10, 10], device="cuda"),
        )
        torch.testing.assert_close(metric.compute(), torch.tensor(1.0, device="cuda"))
        self.assertEqual(metric.preds[0].device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
