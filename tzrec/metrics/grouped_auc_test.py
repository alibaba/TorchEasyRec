# Copyright (c) 2024, Alibaba Group;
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
from parameterized import parameterized
from sklearn.metrics import roc_auc_score
from torchmetrics.functional.classification.auroc import _binary_auroc_compute

from tzrec.metrics.grouped_auc import GroupedAUC
from tzrec.utils.test_util import (
    make_test_dir,
    mark_ci_scope,
    parameterized_name_func,
)


def _sklearn_group_aucs(preds, target, groups):
    """Per-group AUC and sample count from sklearn for groups with both labels."""
    aucs, counts = [], []
    for group in np.unique(groups):
        mask = groups == group
        if len(np.unique(target[mask])) == 2:
            aucs.append(roc_auc_score(target[mask], preds[mask]))
            counts.append(int(mask.sum()))
    return np.asarray(aucs), np.asarray(counts)


def _torchmetrics_group_aucs(preds, target, groups):
    """The replaced per-group TorchMetrics loop, kept as an alignment reference."""
    aucs, counts = [], []
    for group in torch.unique(groups):
        mask = groups == group
        group_target = target[mask]
        mean_target = torch.mean(group_target.to(torch.float32)).item()
        if mean_target > 0 and mean_target < 1:
            aucs.append(_binary_auroc_compute((preds[mask], group_target), None).item())
            counts.append(int(mask.sum()))
    return np.asarray(aucs), np.asarray(counts)


def _distributed_worker(rank, store):
    os.environ.update(RANK=str(rank), WORLD_SIZE="2")
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        # Neither rank holds a valid group alone, and the routed result has to
        # match a single-process computation over all rows.
        preds = torch.tensor([0.1, 0.8, 0.7, 0.9, 0.1, 0.2])
        target = torch.tensor([0, 0, 0, 1, 1, 1])
        groups = torch.tensor([1, 2, 2, 1, 2, 2])
        half = preds.numel() // 2
        rows = slice(rank * half, (rank + 1) * half)

        metric = GroupedAUC(weighted=True)
        metric.update(preds[rows], target[rows], groups[rows])
        aucs, counts = _sklearn_group_aucs(
            preds.numpy(), target.numpy(), groups.numpy()
        )
        expected = (aucs * counts).sum() / counts.sum()
        assert abs(metric.compute().item() - expected) < 1e-6

        # An empty sender and an owner receiving nothing still participate.
        metric.reset()
        if rank == 0:
            metric.update(
                torch.tensor([0.9, 0.1]), torch.tensor([0, 1]), torch.tensor([8, 8])
            )
        else:
            metric.update(
                torch.empty(0), torch.empty(0), torch.empty(0, dtype=torch.int64)
            )
        torch.testing.assert_close(metric.compute(), torch.tensor(0.0))

        # A group without both labels leaves no score on any rank.
        metric.reset()
        if rank == 0:
            metric.update(
                torch.tensor([0.1, 0.2]), torch.tensor([1, 1]), torch.tensor([4, 4])
            )
        else:
            metric.update(
                torch.empty(0), torch.empty(0), torch.empty(0, dtype=torch.int64)
            )
        assert torch.isnan(metric.compute())

        # One rank with invalid labels must not leave its peer in a collective.
        metric.reset()
        try:
            if rank == 0:
                metric.update(torch.tensor([0.5]), torch.tensor([2]), torch.tensor([1]))
            else:
                metric.update(
                    torch.empty(0), torch.empty(0), torch.empty(0, dtype=torch.int64)
                )
        except ValueError:
            return
        raise AssertionError("invalid labels did not raise on every rank")
    finally:
        dist.destroy_process_group()


class GroupedAUCTest(unittest.TestCase):
    def test_grouped_auc(self):
        metric = GroupedAUC()
        preds = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        target = torch.tensor([1, 0, 1, 0, 0, 0, 1, 1])
        group_id = torch.tensor([1, 2, 2, 1, 3, 3, 4, 4])
        metric.update(preds, target, group_id)
        value = metric.compute()
        torch.testing.assert_close(value, torch.tensor(0.5))

    def test_weighted_aggregation(self):
        # group 1 ranks 1.0 with two samples, group 2 ranks 0.5 with eight.
        preds = torch.tensor([0.1, 0.9, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        target = torch.tensor([0, 1, 0, 1, 1, 0, 0, 1, 1, 0])
        group_id = torch.tensor([1, 1, 2, 2, 2, 2, 2, 2, 2, 2])

        plain = GroupedAUC()
        weighted = GroupedAUC(weighted=True)
        for metric in (plain, weighted):
            metric.update(preds, target, group_id)

        torch.testing.assert_close(plain.compute(), torch.tensor(0.75))
        torch.testing.assert_close(weighted.compute(), torch.tensor(0.6))

    def test_matches_reference_implementations(self):
        rng = np.random.default_rng(7)
        # coarse predictions keep plenty of ties inside the groups
        preds = rng.integers(0, 20, size=2000) / 20
        target = rng.integers(0, 2, size=2000)
        groups = rng.integers(-3, 40, size=2000)
        sklearn_aucs, counts = _sklearn_group_aucs(preds, target, groups)
        torchmetrics_aucs, _ = _torchmetrics_group_aucs(
            torch.tensor(preds), torch.tensor(target), torch.tensor(groups)
        )

        plain = GroupedAUC()
        weighted = GroupedAUC(weighted=True)
        for metric in (plain, weighted):
            metric.update(
                torch.tensor(preds), torch.tensor(target), torch.tensor(groups)
            )

        self.assertAlmostEqual(
            plain.compute().item(), torchmetrics_aucs.mean(), places=6
        )
        self.assertAlmostEqual(plain.compute().item(), sklearn_aucs.mean(), places=6)
        self.assertAlmostEqual(
            weighted.compute().item(),
            (sklearn_aucs * counts).sum() / counts.sum(),
            places=6,
        )

    def test_average_ranks_and_float64_order(self):
        metric = GroupedAUC()
        metric.update(
            torch.tensor([0.1, 0.1, 0.9]),
            torch.tensor([0, 1, 1]),
            torch.tensor([1, 1, 1]),
        )
        torch.testing.assert_close(metric.compute(), torch.tensor(0.75))

        # predictions that only differ in float64 keep their order.
        metric.reset()
        metric.update(
            torch.tensor([0.5, 0.500000001], dtype=torch.float64),
            torch.tensor([0, 1]),
            torch.tensor([1, 1]),
        )
        torch.testing.assert_close(metric.compute(), torch.tensor(1.0))

    def test_large_group_ids_and_imbalance(self):
        # the ids only stay distinct in int64, and the hot group dominates.
        preds = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.9, 0.1])
        target = torch.tensor([0, 0, 0, 1, 1, 1, 0, 1])
        group_id = torch.tensor([2**60] * 6 + [2**60 + 1] * 2)

        plain = GroupedAUC()
        weighted = GroupedAUC(weighted=True)
        for metric in (plain, weighted):
            metric.update(preds, target, group_id)

        torch.testing.assert_close(plain.compute(), torch.tensor(0.5))
        torch.testing.assert_close(weighted.compute(), torch.tensor(0.75))

    def test_ignores_single_class_groups(self):
        metric = GroupedAUC(weighted=True)
        metric.update(
            torch.tensor([0.1, 0.2, 0.1, 0.9]),
            torch.tensor([1, 1, 0, 1]),
            torch.tensor([1, 1, 2, 2]),
        )

        # group 1 is all positive, so only the ranked group 2 counts.
        torch.testing.assert_close(metric.compute(), torch.tensor(1.0))

    def test_returns_nan_without_valid_group(self):
        metric = GroupedAUC(weighted=True)
        metric.update(
            torch.tensor([0.1, 0.2, 0.3]),
            torch.tensor([1, 1, 0]),
            torch.tensor([1, 1, 2]),
        )

        self.assertTrue(torch.isnan(metric.compute()))

    def test_aggregates_group_across_batches(self):
        metric = GroupedAUC(weighted=True)
        metric.update(
            torch.tensor([0.9, 0.8]), torch.tensor([1, 1]), torch.tensor([7, 7])
        )
        metric.update(
            torch.tensor([0.1, 0.2]), torch.tensor([0, 0]), torch.tensor([7, 7])
        )

        torch.testing.assert_close(metric.compute(), torch.tensor(1.0))

    @parameterized.expand(
        [
            ("negative_label", [0.1, 0.2], [-1, 1]),
            ("label_above_one", [0.1, 0.2], [0, 2]),
            ("soft_label", [0.1, 0.2], [0.5, 1.0]),
            ("nan_prediction", [float("nan"), 0.2], [0, 1]),
            ("inf_prediction", [0.1, float("inf")], [0, 1]),
        ],
        name_func=parameterized_name_func,
    )
    def test_rejects_invalid_inputs(self, _name, preds, target):
        metric = GroupedAUC()
        with self.assertRaises(ValueError):
            metric.update(
                torch.tensor(preds), torch.tensor(target), torch.tensor([1, 1])
            )

    def test_distributed_merge(self):
        test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, test_dir)
        store = os.path.abspath(os.path.join(test_dir, "rendezvous"))
        mp.spawn(_distributed_worker, args=(store,), nprocs=2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    @mark_ci_scope("gpu")
    def test_cpu_cuda_consistency(self):
        rng = np.random.default_rng(11)
        preds = torch.tensor(rng.integers(0, 10, size=512) / 10)
        target = torch.tensor(rng.integers(0, 2, size=512))
        groups = torch.tensor(rng.integers(0, 30, size=512))

        cpu_metric = GroupedAUC(weighted=True)
        cpu_metric.update(preds, target, groups)
        cuda_metric = GroupedAUC(weighted=True).cuda()
        cuda_metric.update(preds.cuda(), target.cuda(), groups.cuda())

        torch.testing.assert_close(cuda_metric.compute().cpu(), cpu_metric.compute())


if __name__ == "__main__":
    unittest.main()
