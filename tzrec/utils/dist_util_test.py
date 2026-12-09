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

import unittest
from unittest import mock

import torch
from parameterized import parameterized
from torch import distributed as dist

from tzrec.datasets.utils import Batch
from tzrec.utils.dist_util import (
    TrainPipelineBase,
    TrainPipelineSparseDist,
    create_train_pipeline,
)
from tzrec.utils.test_util import parameterized_name_func


class TrainPipelineBaseTest(unittest.TestCase):
    @parameterized.expand(
        [
            (pipeline_class, *case)
            for pipeline_class in (TrainPipelineBase, TrainPipelineSparseDist)
            for case in [
                (False, True, 2, 3, [], 3),
                (True, False, 2, 3, [], 3),
                (True, True, 1, 3, [], 3),
                (True, True, 2, 4, [1, 1, 0], 2),
                (True, True, 2, 2, [1, 1, 1], 2),
                (True, True, 2, 0, [1], 0),
            ]
        ],
        name_func=parameterized_name_func,
    )
    def test_exhaustion(
        self, pipeline_class, enabled, initialized, world_size, count, statuses, steps
    ):
        model = mock.Mock(
            module=torch.nn.Identity(),
            device=torch.device("cpu"),
            training=False,
            side_effect=lambda batch: (None, batch),
        )
        sparse = pipeline_class is TrainPipelineSparseDist
        pipeline = (
            TrainPipelineSparseDist(
                model, None, model.device, check_all_workers_data_status=enabled
            )
            if sparse
            else create_train_pipeline(model, check_all_workers_data_status=enabled)
        )
        self.assertIsInstance(pipeline, pipeline_class)
        iterator = (Batch(labels={"label": torch.tensor(i)}) for i in range(count))
        peer_status = iter(statuses)
        with mock.patch.multiple(
            dist,
            is_initialized=lambda: initialized,
            get_world_size=lambda: world_size,
            all_reduce=mock.Mock(
                side_effect=lambda tensor, op: tensor.mul_(next(peer_status))
            ),
        ):
            for i in range(steps):
                batch = (
                    pipeline._next_batch(iterator)
                    if sparse
                    else pipeline.progress(iterator)
                )
                self.assertEqual(batch.labels["label"].item(), i)
            if sparse:
                self.assertIsNone(pipeline._next_batch(iterator))
                self.assertIsNone(pipeline._next_batch(iterator))
            else:
                with self.assertRaises(StopIteration):
                    pipeline.progress(iterator)
            self.assertTrue(pipeline.input_drained)
            self.assertEqual(dist.all_reduce.call_count, len(statuses))
            for args, _ in dist.all_reduce.call_args_list:
                self.assertEqual(args[1], dist.ReduceOp.MIN)
            self.assertEqual(len(list(iterator)), max(0, count - steps - 1))
