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
from tzrec.utils.test_util import make_test_dir


def _check_weighted_xauc(rank, store):
    os.environ.update(RANK=str(rank), WORLD_SIZE="2")
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        metric = GroupedXAUC(max_pairs_per_group=100)
        if rank == 0:
            target = torch.tensor([0.0, 1.0, 0.0, 1.0])
            metric.update(target, target, torch.tensor([0, 0, 2, 2]))
        else:
            target = torch.arange(6, dtype=torch.float32)
            metric.update(-target, target, torch.ones(6, dtype=torch.int64))
        # Two perfectly ranked groups contribute 4 rows, the reversed group 6.
        torch.testing.assert_close(metric.compute(), torch.tensor(0.4))
    finally:
        dist.destroy_process_group()


class GroupedXAUCTest(unittest.TestCase):
    def test_weighted_xauc_across_ranks(self):
        test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, test_dir)
        store = os.path.abspath(os.path.join(test_dir, "xauc_store"))
        mp.spawn(_check_weighted_xauc, args=(store,), nprocs=2)

    def test_grouped_xauc(self):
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


if __name__ == "__main__":
    unittest.main()
