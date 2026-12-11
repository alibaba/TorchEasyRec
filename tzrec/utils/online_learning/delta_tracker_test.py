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
from types import SimpleNamespace
from unittest import mock

import torch
from parameterized import parameterized
from torch import nn
from torchrec.distributed.embedding_lookup import GroupedPooledEmbeddingsLookup
from torchrec.distributed.embedding_types import (
    EmbeddingComputeKernel,
    GroupedEmbeddingConfig,
    ShardedEmbeddingTable,
)
from torchrec.distributed.embeddingbag import ShardedEmbeddingBagCollection
from torchrec.modules.embedding_configs import EmbeddingBagConfig, PoolingType
from torchrec.modules.mc_modules import MCHManagedCollisionModule
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.types import DataType

from tzrec.utils.online_learning.delta_embedding_dump import DeltaEmbeddingDumper
from tzrec.utils.online_learning.delta_tracker import ModelDeltaTracker
from tzrec.utils.test_util import parameterized_name_func

_SHARED_EBC_INPUT_IDS = [1, 2]
_SHARED_EC_INPUT_IDS = [5, 6]


class ModelDeltaTrackerPlainLookupTest(unittest.TestCase):
    def setUp(self):
        self.emb_module = nn.Module()
        self.config = GroupedEmbeddingConfig(
            data_type=DataType.FP32,
            pooling=PoolingType.SUM,
            is_weighted=False,
            has_feature_processor=False,
            compute_kernel=EmbeddingComputeKernel.FUSED,
            embedding_tables=[
                ShardedEmbeddingTable(
                    name=table_name,
                    num_embeddings=16,
                    embedding_dim=4,
                    local_rows=16,
                    local_cols=4,
                    feature_names=feature_names,
                )
                for table_name, feature_names in (
                    ("first", ["shared", "extra"]),
                    ("second", ["shared"]),
                )
            ],
        )
        self.lookup = mock.Mock(spec=GroupedPooledEmbeddingsLookup)
        self.lookup.grouped_configs = [self.config]
        self.lookup._emb_modules = [self.emb_module]
        self.lookup.optim_state_tracker_fn = None
        self.module = mock.Mock(spec=ShardedEmbeddingBagCollection)
        self.module._module_fqn = "ebc"
        self.module._table_name_to_config = {
            table.name: table for table in self.config.embedding_tables
        }
        self.module._lookups = [self.lookup]
        self.model = mock.Mock(spec=nn.Module)
        self.model.named_modules.return_value = [("ebc", self.module)]
        self.features = KeyedJaggedTensor.from_lengths_sync(
            keys=["shared", "extra", "shared"],
            values=torch.tensor([1, 2, 7, 3, 4]),
            lengths=torch.tensor([2, 1, 2]),
        )

    def test_plain_lookup_groups_ids_by_table(self):
        tracker = ModelDeltaTracker(self.model)
        tracker.curr_batch_idx = 3
        tracker.store = mock.Mock()

        tracker.record_plain_lookup(self.features, torch.empty(0), self.emb_module)

        self.lookup.register_optim_state_tracker_fn.assert_called_once_with(
            tracker.record_plain_lookup
        )
        self.assertEqual(tracker.store.append.call_count, 2)
        first, second = tracker.store.append.call_args_list
        self.assertEqual(first.kwargs["fqn"], "ebc.embedding_bags.first")
        self.assertEqual(second.kwargs["fqn"], "ebc.embedding_bags.second")
        torch.testing.assert_close(first.kwargs["ids"], torch.tensor([1, 2, 7]))
        torch.testing.assert_close(second.kwargs["ids"], torch.tensor([3, 4]))
        for call in (first, second):
            self.assertEqual(call.kwargs["batch_idx"], 3)
            self.assertIsNone(call.kwargs["states"])

    @parameterized.expand(
        [
            ("reordered", ["extra", "shared", "shared"]),
            ("renamed", ["shared", "other", "shared"]),
            ("missing", ["shared", "extra"]),
        ],
        name_func=parameterized_name_func,
    )
    def test_plain_lookup_rejects_mismatched_keys(self, _, keys):
        tracker = ModelDeltaTracker(self.model)
        tracker.store = mock.Mock()
        features = KeyedJaggedTensor.from_lengths_sync(
            keys=keys,
            values=torch.arange(len(keys)),
            lengths=torch.ones(len(keys), dtype=torch.int64),
        )

        with self.assertRaisesRegex(ValueError, "feature keys .*expected"):
            tracker.record_plain_lookup(features, torch.empty(0), self.emb_module)

        tracker.store.append.assert_not_called()

    def test_plain_lookup_rejects_unbound_module(self):
        tracker = ModelDeltaTracker(self.model)
        tracker.store = mock.Mock()

        with self.assertRaisesRegex(ValueError, "Unrecognized embedding lookup module"):
            tracker.record_plain_lookup(self.features, torch.empty(0), nn.Module())

        tracker.store.append.assert_not_called()

    @parameterized.expand([(0, 1), (1, 0)], name_func=parameterized_name_func)
    def test_init_rejects_config_lookup_module_count_mismatch(
        self, configs, lookup_modules
    ):
        self.lookup.grouped_configs = [self.config] * configs
        self.lookup._emb_modules = [self.emb_module] * lookup_modules

        with self.assertRaisesRegex(
            ValueError, "ebc has .*embedding lookup modules but .*configs"
        ):
            ModelDeltaTracker(self.model)

        self.lookup.register_optim_state_tracker_fn.assert_not_called()

    def test_init_warns_when_replacing_plain_lookup_tracker(self):
        first_tracker = ModelDeltaTracker(self.model)
        self.lookup.optim_state_tracker_fn = first_tracker.record_plain_lookup

        with self.assertLogs(level="WARNING") as logs:
            second_tracker = ModelDeltaTracker(self.model)

        self.assertIn(
            "Replacing an existing plain lookup tracker under ebc", logs.output[0]
        )
        self.lookup.register_optim_state_tracker_fn.assert_called_with(
            second_tracker.record_plain_lookup
        )

    @parameterized.expand([(2,), (3,)], name_func=parameterized_name_func)
    def test_init_rejects_shared_managed_collision_feature(self, table_count):
        self.module._table_name_to_config = {
            f"table_{i}": EmbeddingBagConfig(
                name=f"table_{i}",
                num_embeddings=16,
                embedding_dim=4,
                feature_names=["shared"],
            )
            for i in range(table_count)
        }
        wrapper = mock.Mock(spec=nn.Module)
        wrapper.register_post_lookup_tracker_fn = mock.Mock()
        zch_tables = [
            SimpleNamespace(
                inner=self.module,
                wrapper=wrapper,
                table_name=table_name,
                mc_module=mock.Mock(spec=MCHManagedCollisionModule),
            )
            for table_name in self.module._table_name_to_config
        ]

        with (
            mock.patch(
                "tzrec.utils.online_learning.delta_tracker.iter_zch_tables",
                return_value=zch_tables,
            ),
            self.assertRaisesRegex(
                ValueError,
                "feature 'shared' shared by managed collision tables "
                "ebc.embedding_bags.table_0 and ebc.embedding_bags.table_1",
            ),
        ):
            ModelDeltaTracker(self.model)

        wrapper.register_post_lookup_tracker_fn.assert_not_called()
        self.lookup.register_optim_state_tracker_fn.assert_not_called()

    def test_pause_tracking_suppresses_plain_lookups_and_resumes_after_error(self):
        tracker = ModelDeltaTracker(self.model)
        tracker.store = mock.Mock()
        dumper = object.__new__(DeltaEmbeddingDumper)
        dumper._tracker = tracker

        with self.assertRaisesRegex(RuntimeError, "paused forward failed"):
            with dumper.pause_tracking():
                with dumper.pause_tracking():
                    tracker.record_plain_lookup(
                        self.features, torch.empty(0), self.emb_module
                    )
                tracker.record_plain_lookup(
                    self.features, torch.empty(0), self.emb_module
                )
                raise RuntimeError("paused forward failed")

        tracker.store.append.assert_not_called()
        self.assertEqual(tracker.pause_depth, 0)
        tracker.record_plain_lookup(self.features, torch.empty(0), self.emb_module)
        self.assertEqual(tracker.store.append.call_count, 2)


class ModelDeltaTrackerTest(unittest.TestCase):
    def test_zch_lookup_records_same_table_name_by_owner_fqn(self):
        tracker = object.__new__(ModelDeltaTracker)
        tracker.pause_depth = 0
        ebc_module = torch.nn.Module()
        ec_module = torch.nn.Module()
        ebc_fqn = "model.ebc.embedding_bags.shared"
        ec_fqn = "model.ec.embeddings.shared"
        tracker._feature_to_fqn_by_module = {
            ebc_module: {"deep_feature": ebc_fqn},
            ec_module: {"sequence_feature": ec_fqn},
        }
        tracker.fqn_to_feature_names = {
            ebc_fqn: ["deep_feature"],
            ec_fqn: ["sequence_feature"],
        }
        tracker.curr_batch_idx = 3
        tracker.store = mock.MagicMock()

        ebc_features = KeyedJaggedTensor.from_offsets_sync(
            keys=["deep_feature"],
            values=torch.tensor([1, 2]),
            offsets=torch.tensor([0, 2]),
        )
        ec_features = KeyedJaggedTensor.from_offsets_sync(
            keys=["sequence_feature"],
            values=torch.tensor([5, 6]),
            offsets=torch.tensor([0, 2]),
        )
        tracker.record_zch_lookup(ebc_features, torch.empty(0), ebc_module)
        tracker.record_zch_lookup(ec_features, torch.empty(0), ec_module)

        self.assertEqual(tracker.store.append.call_count, 2)
        ebc_call, ec_call = tracker.store.append.call_args_list
        self.assertEqual(ebc_call.kwargs["fqn"], ebc_fqn)
        torch.testing.assert_close(
            ebc_call.kwargs["ids"], torch.tensor(_SHARED_EBC_INPUT_IDS)
        )
        self.assertEqual(ec_call.kwargs["fqn"], ec_fqn)
        torch.testing.assert_close(
            ec_call.kwargs["ids"], torch.tensor(_SHARED_EC_INPUT_IDS)
        )
        self.assertEqual(
            tracker.fqn_to_feature_names,
            {
                ebc_fqn: ["deep_feature"],
                ec_fqn: ["sequence_feature"],
            },
        )

    def test_model_delta_tracker_advances_consumer_cursor_and_deletes_read_ids(self):
        tracker = object.__new__(ModelDeltaTracker)
        tracker._delete_on_read = True
        tracker.per_consumer_batch_idx = {"delta": -1}
        tracker.curr_batch_idx = 0
        tracker.store = mock.MagicMock()
        tracker.store.per_fqn_lookups = {
            "model.ebc.embedding_bags.shared": [
                SimpleNamespace(
                    batch_idx=0,
                    ids=torch.tensor([1, 2]),
                    states=None,
                )
            ]
        }

        rows = tracker.get_unique("delta")

        torch.testing.assert_close(
            rows["model.ebc.embedding_bags.shared"].ids,
            torch.tensor([1, 2]),
        )
        tracker.store.compact.assert_called_once_with(-1, 1)
        tracker.store.delete.assert_called_once_with(up_to_idx=1)
        self.assertEqual(tracker.per_consumer_batch_idx["delta"], 1)

        tracker.step()
        tracker.store.reset_mock()
        rows = tracker.get_unique("delta")
        self.assertEqual(rows, {})
        tracker.store.compact.assert_called_once_with(1, 2)
        tracker.store.delete.assert_called_once_with(up_to_idx=2)
        self.assertEqual(tracker.per_consumer_batch_idx["delta"], 2)

    def test_model_delta_tracker_skips_empty_table_in_later_interval(self):
        tracker = ModelDeltaTracker(
            torch.nn.Module(),
            consumers=["delta"],
            delete_on_read=True,
        )
        table_fqn = "model.ebc.embedding_bags.shared"
        tracker.store.append(
            batch_idx=0,
            fqn=table_fqn,
            ids=torch.tensor([2, 1, 2]),
            states=None,
        )

        first_rows = tracker.get_unique("delta")
        torch.testing.assert_close(
            first_rows[table_fqn].ids,
            torch.tensor([1, 2]),
        )
        self.assertEqual(tracker.store.per_fqn_lookups[table_fqn], [])

        tracker.step()
        second_rows = tracker.get_unique("delta")

        self.assertEqual(second_rows, {})
        self.assertEqual(tracker.per_consumer_batch_idx["delta"], 2)

    def test_model_delta_tracker_auto_compacts_once_per_batch(self):
        tracker = object.__new__(ModelDeltaTracker)
        tracker.pause_depth = 0
        tracker.per_consumer_batch_idx = {"delta": -1}
        tracker.curr_batch_idx = 2
        tracker.curr_compact_index = 0
        tracker.store = mock.MagicMock()

        tracker.trigger_compaction()
        tracker.trigger_compaction()

        tracker.store.compact.assert_called_once_with(-1, 2)
        self.assertEqual(tracker.curr_compact_index, 2)

    def test_model_delta_tracker_clears_single_consumer(self):
        tracker = object.__new__(ModelDeltaTracker)
        tracker.per_consumer_batch_idx = {"delta": -1}
        tracker.store = mock.MagicMock()

        tracker.clear("delta")

        tracker.store.delete.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
