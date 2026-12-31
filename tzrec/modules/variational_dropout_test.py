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


import unittest
from collections import OrderedDict

import torch
from parameterized import parameterized

from tzrec.modules.variational_dropout import VariationalDropout
from tzrec.protos import module_pb2
from tzrec.utils.config_util import config_to_kwargs
from tzrec.utils.test_util import (
    TestGraphType,
    create_test_module,
    parameterized_name_func,
)


class VariationalDropoutTest(unittest.TestCase):
    def test_default_initialization(self) -> None:
        config = module_pb2.VariationalDropout()
        self.assertEqual(config.initialization, "normal")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(123)
            module = VariationalDropout(
                {"a": 2, "b": 1}, "deep", **config_to_kwargs(config)
            )
            torch.random.default_generator.manual_seed(123)
            torch.testing.assert_close(module.feature_p, torch.randn(2))

    def test_zero_initialization(self) -> None:
        config = module_pb2.VariationalDropout(initialization="zero")
        module = VariationalDropout(
            {"a": 2, "b": 1}, "deep", **config_to_kwargs(config)
        )
        inputs = torch.ones(4, 3)
        output, penalty = module(inputs)
        torch.testing.assert_close(output[:, 0], output[:, 1])
        self.assertAlmostEqual(penalty.item(), 0.01 / 4)
        optimizer = torch.optim.Adam(module.parameters(), lr=0.001)
        penalty.backward()
        optimizer.step()
        self.assertTrue(torch.all(module.feature_p > 0))
        module.eval()
        with torch.no_grad():
            module.feature_p.copy_(torch.logit(torch.tensor([0.25, 0.5])))
        output, _ = module(inputs)
        torch.testing.assert_close(
            output, torch.tensor([[0.75, 0.75, 0.5]]).expand(4, -1)
        )

    def test_invalid_initialization(self) -> None:
        with self.assertRaisesRegex(ValueError, "initialization"):
            VariationalDropout({"a": 2}, "deep", initialization="unknown")

    @parameterized.expand(
        [[TestGraphType.NORMAL], [TestGraphType.FX_TRACE], [TestGraphType.JIT_SCRIPT]],
        name_func=parameterized_name_func,
    )
    def test_variational_dropout(self, graph_type) -> None:
        features_dim = OrderedDict({"user_id": 4, "item_id": 3, "play_time": 2})
        variational_dropout = VariationalDropout(features_dim, "deep")

        variational_dropout = create_test_module(variational_dropout, graph_type)
        variational_dropout.train()
        feature = torch.Tensor(
            [
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                [0.11, 0.21, 0.31, 0.41, 0.51, 0.61, 0.71, 0.81, 0.91],
            ]
        )
        noisy_feature, feature_loss = variational_dropout(feature)
        self.assertEqual(noisy_feature.size(), (2, 9))

        variational_dropout.eval()
        noisy_feature, feature_loss = variational_dropout(feature)
        self.assertEqual(noisy_feature.size(), (2, 9))


if __name__ == "__main__":
    unittest.main()
