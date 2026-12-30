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

import torch
import torchmetrics
from torch import distributed as dist
from torch.multiprocessing import spawn

from tzrec.metrics.decay_auc import DecayAUC
from tzrec.metrics.train_metric_wrapper import TrainMetricWrapper
from tzrec.metrics.xauc import XAUC
from tzrec.utils.test_util import make_test_dir


def _distributed_in_batch_worker(rank, test_dir):
    dist.init_process_group(
        "gloo",
        init_method="file://" + os.path.abspath(os.path.join(test_dir, "rendezvous")),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        metric_wrapper = TrainMetricWrapper(
            XAUC(in_batch=True), decay_rate=0.5, decay_step=1
        )
        # rank 1 only has a singleton batch, so the window keeps one valid batch.
        if rank == 0:
            metric_wrapper.update(torch.tensor([0.1, 0.9]), torch.tensor([1.0, 2.0]))
        else:
            metric_wrapper.update(torch.tensor([0.5]), torch.tensor([1.0]))
        torch.testing.assert_close(metric_wrapper.compute(), torch.tensor(1.0))

        # no rank has a valid batch, so the history is kept as is.
        metric_wrapper.update(torch.tensor([0.5]), torch.tensor([1.0]))
        torch.testing.assert_close(metric_wrapper.compute(), torch.tensor(1.0))

        # the next valid window decays from the retained history.
        if rank == 0:
            metric_wrapper.update(torch.tensor([0.9, 0.1]), torch.tensor([1.0, 2.0]))
        else:
            metric_wrapper.update(torch.tensor([0.5]), torch.tensor([1.0]))
        torch.testing.assert_close(metric_wrapper.compute(), torch.tensor(0.5))
    finally:
        dist.destroy_process_group()


class TrainMetricWrapperTest(unittest.TestCase):
    def test_module_is_decay_auc(self):
        metric = DecayAUC(thresholds=10)
        metric_wrapper = TrainMetricWrapper(metric, decay_rate=0.9, decay_step=1)
        preds = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        target = torch.tensor([1, 0, 1, 0, 0, 0, 1, 1])
        target2 = torch.tensor([1, 0, 1, 0, 1, 0, 1, 0])
        metric_wrapper.update(preds, target)
        value = metric_wrapper.compute()
        torch.testing.assert_close(value, torch.tensor(0.5625))
        metric_wrapper.update(preds, target)
        value = metric_wrapper.compute()
        torch.testing.assert_close(value, torch.tensor(0.5625))
        metric_wrapper.update(preds, target2)
        value = metric_wrapper.compute()
        torch.testing.assert_close(value, torch.tensor(0.5437), rtol=1e-4, atol=1e-4)

    def test_module_is_mean_absolute_error(self):
        metric = torchmetrics.MeanAbsoluteError()
        metric_wrapper = TrainMetricWrapper(metric, decay_rate=0.9, decay_step=1)
        preds = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        target = torch.tensor([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        metric_wrapper.update(preds, target)
        value = metric_wrapper.compute()
        torch.testing.assert_close(value, torch.tensor(0.1))
        target = torch.tensor([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        metric_wrapper.update(preds, target)
        value = metric_wrapper.compute()
        torch.testing.assert_close(value, torch.tensor(0.11))

    def test_in_batch_xauc_skips_empty_windows(self):
        metric_wrapper = TrainMetricWrapper(
            XAUC(in_batch=True), decay_rate=0.5, decay_step=1
        )
        # an empty window leaves the initial value untouched.
        metric_wrapper.update(torch.tensor([0.5]), torch.tensor([1.0]))
        torch.testing.assert_close(metric_wrapper.compute(), torch.tensor(0.0))

        metric_wrapper.update(torch.tensor([0.1, 0.9]), torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(metric_wrapper.compute(), torch.tensor(1.0))

        # a window without any valid batch keeps the history and resets the window.
        metric_wrapper.update(torch.tensor([0.5]), torch.tensor([1.0]))
        torch.testing.assert_close(metric_wrapper.compute(), torch.tensor(1.0))

        metric_wrapper.update(torch.tensor([0.9, 0.1]), torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(metric_wrapper.compute(), torch.tensor(0.5))

    def test_empty_window_state_is_restorable(self):
        metric_wrapper = TrainMetricWrapper(
            XAUC(in_batch=True), decay_rate=0.5, decay_step=1
        )
        metric_wrapper.update(torch.tensor([0.1, 0.9]), torch.tensor([1.0, 2.0]))
        metric_wrapper.update(torch.tensor([0.5]), torch.tensor([1.0]))
        state = metric_wrapper.state_dict()
        self.assertFalse(torch.isnan(state["_value"]).any())

        restored = TrainMetricWrapper(XAUC(in_batch=True), decay_rate=0.5, decay_step=1)
        restored.load_state_dict(state)
        torch.testing.assert_close(restored.compute(), torch.tensor(1.0))
        restored.update(torch.tensor([0.9, 0.1]), torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(restored.compute(), torch.tensor(0.5))

    def test_in_batch_xauc_distributed(self):
        test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, test_dir)
        spawn(_distributed_in_batch_worker, args=(test_dir,), nprocs=2, join=True)

    def test_state_restore_and_reset(self):
        metric_wrapper = TrainMetricWrapper(
            torchmetrics.MeanAbsoluteError(), decay_rate=0.9, decay_step=1
        )
        preds = torch.tensor([0.1, 0.2])
        metric_wrapper.update(preds, torch.tensor([0.6, 0.7]))
        torch.testing.assert_close(metric_wrapper.compute(), torch.tensor(0.5))
        self.assertEqual(
            list(metric_wrapper.state_dict().keys()), ["_value", "_step_cnt"]
        )
        self.assertEqual(list(metric_wrapper.parameters()), [])

        # continue train restores the running metric of the interrupted job.
        restored = TrainMetricWrapper(
            torchmetrics.MeanAbsoluteError(), decay_rate=0.9, decay_step=1
        )
        restored.load_state_dict(metric_wrapper.state_dict())
        torch.testing.assert_close(restored.compute(), torch.tensor(0.5))
        restored.update(preds, torch.tensor([0.2, 0.3]))
        torch.testing.assert_close(restored.compute(), torch.tensor(0.46))

        # fine tune resets it, so the next value is not blended with the old one.
        restored.reset()
        torch.testing.assert_close(restored.compute(), torch.tensor(0.0))
        restored.update(preds, torch.tensor([0.2, 0.3]))
        torch.testing.assert_close(restored.compute(), torch.tensor(0.1))


if __name__ == "__main__":
    unittest.main()
