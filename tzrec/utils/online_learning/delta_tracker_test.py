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
from torchrec.distributed.model_tracker.types import (
    IndexedLookup,
    UniqueRows,
    UpdateMode,
)
from torchrec.modules.embedding_configs import EmbeddingBagConfig, PoolingType
from torchrec.modules.mc_modules import MCHManagedCollisionModule
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.types import DataType

from tzrec.utils.online_learning.delta_embedding_dump import DeltaEmbeddingDumper
from tzrec.utils.online_learning.delta_tracker import (
    ModelDeltaTracker,
    _get_segmented_unique,
    _SegmentedDeltaStore,
)
from tzrec.utils.test_util import mark_ci_scope, parameterized_name_func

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
        self.assertEqual(
            second.kwargs["ids"].untyped_storage().data_ptr(),
            self.features.values().untyped_storage().data_ptr(),
        )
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

    @parameterized.expand(
        [
            ("explicit", "ebc", "module.alias", "ebc"),
            ("fallback", "", "_dmp_wrapped_module.module.ebc", "ebc"),
        ],
        name_func=parameterized_name_func,
    )
    def test_plain_module_fqn(self, name, module_fqn, named_fqn, expected):
        self.module._module_fqn = module_fqn
        self.model.named_modules.return_value = [(named_fqn, self.module)]
        tracker = ModelDeltaTracker(self.model)
        self.assertEqual(tracker.tracked_modules, {expected: self.module})
        self.assertEqual(
            tracker.fqn_to_feature_names,
            {
                f"{expected}.embedding_bags.first": ["shared", "extra"],
                f"{expected}.embedding_bags.second": ["shared"],
            },
        )
        self.assertFalse(tracker.zch_modules)

    def test_managed_collision_uses_inner_module_fqn(self):
        self.module._table_name_to_config = {"first": self.config.embedding_tables[0]}
        self.model.named_modules.return_value = [
            ("_dmp_wrapped_module.module.ebc._embedding_module", self.module)
        ]
        wrapper = mock.Mock()
        mch = mock.Mock(spec=MCHManagedCollisionModule)
        table = SimpleNamespace(
            inner=self.module, wrapper=wrapper, table_name="first", mc_module=mch
        )
        with (
            mock.patch(
                "tzrec.utils.online_learning.delta_tracker.iter_zch_tables",
                return_value=[table],
            ),
            mock.patch(
                "tzrec.utils.online_learning.delta_tracker.register_post_zch_event_tracker_fn"
            ),
        ):
            tracker = ModelDeltaTracker(self.model)
        fqn = "ebc._embedding_module.embedding_bags.first"
        self.assertEqual(
            tracker.tracked_modules, {"ebc._embedding_module": self.module}
        )
        self.assertEqual(tracker.zch_modules, {fqn: mch})
        self.assertEqual(tracker.fqn_to_feature_names, {fqn: ["shared", "extra"]})
        wrapper.register_post_lookup_tracker_fn.assert_called_once_with(
            tracker.record_zch_lookup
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
        self.model.named_modules.return_value = [
            ("_dmp_wrapped_module.module.ebc._embedding_module", self.module)
        ]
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
                "ebc._embedding_module.embedding_bags.table_0 and "
                "ebc._embedding_module.embedding_bags.table_1",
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
        tracker.curr_compact_index = 0
        tracker.store = mock.MagicMock()
        tracker.store.get_unique.side_effect = [
            {
                "model.ebc.embedding_bags.shared": UniqueRows(
                    ids=torch.tensor([1, 2]),
                    states=None,
                )
            },
            {},
        ]

        rows = tracker.get_unique("delta")

        torch.testing.assert_close(
            rows["model.ebc.embedding_bags.shared"].ids,
            torch.tensor([1, 2]),
        )
        tracker.store.compact.assert_called_once_with(-1, 1)
        tracker.store.get_unique.assert_called_once_with(
            from_idx=-1, sorted_by_indices=True
        )
        tracker.store.delete.assert_called_once_with(up_to_idx=1)
        self.assertEqual(tracker.per_consumer_batch_idx["delta"], 1)

        tracker.step()
        tracker.store.compact.reset_mock()
        tracker.store.get_unique.reset_mock()
        tracker.store.delete.reset_mock()
        rows = tracker.get_unique("delta")
        self.assertEqual(rows, {})
        tracker.store.compact.assert_called_once_with(1, 2)
        tracker.store.get_unique.assert_called_once_with(
            from_idx=1, sorted_by_indices=True
        )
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

    def test_model_delta_tracker_auto_compacts_adaptively(self):
        tracker = ModelDeltaTracker(
            torch.nn.Module(),
            consumers=["fast", "slow"],
            delete_on_read=True,
        )
        fqn = "model.ebc.embedding_bags.t0"
        with (
            mock.patch(
                "tzrec.utils.online_learning.delta_tracker._MIN_COMPACTION_IDS", 4
            ),
            mock.patch(
                "tzrec.utils.online_learning.delta_tracker._COMPACTION_GROWTH_RATIO",
                0.5,
            ),
        ):
            # Batch 0 appends 3 IDs (< min threshold 4); batch 1 appends 10 IDs
            # in-flight, which are excluded until batch 1 completes.
            tracker.store.append(0, fqn, torch.tensor([1, 2, 3], dtype=torch.int64))
            tracker.step()
            tracker.store.append(1, fqn, torch.arange(1, 11, dtype=torch.int64))
            tracker.trigger_compaction()
            self.assertEqual(tracker.curr_compact_index, 0)

            # Completing batch 1 brings completed pending IDs to 13 >= 4.
            tracker.step()
            with mock.patch.object(
                tracker.store, "compact", wraps=tracker.store.compact
            ) as compact_spy:
                tracker.trigger_compaction()
                tracker.trigger_compaction()
                compact_spy.assert_called_once_with(-1, 2)
            self.assertEqual(tracker.curr_compact_index, 2)

            # History now has 10 unique IDs, so threshold rises to max(4, 0.5*10) = 5.
            tracker.store.append(
                2, fqn, torch.tensor([11, 12, 13, 14], dtype=torch.int64)
            )
            tracker.step()
            tracker.trigger_compaction()
            self.assertEqual(tracker.curr_compact_index, 2)

            tracker.store.append(3, fqn, torch.tensor([15], dtype=torch.int64))
            tracker.step()
            tracker.trigger_compaction()
            self.assertEqual(tracker.curr_compact_index, 4)

            # Fast consumer advances start_idx past the old compacted window while
            # slow consumer retains it; the new active window resets to min_ids=4.
            tracker.get_unique("fast", sorted_by_indices=False)
            tracker.step()
            tracker.store.append(
                5, fqn, torch.tensor([20, 21, 22, 23], dtype=torch.int64)
            )
            tracker.step()
            tracker.trigger_compaction()
            self.assertEqual(tracker.curr_compact_index, 6)

            # slow reads both windows and deletes up to fast's cursor (batch 5).
            slow_rows = tracker.get_unique("slow", sorted_by_indices=True)
            self.assertEqual(slow_rows[fqn].ids.numel(), 19)
            fast_tail = tracker.get_unique("fast", sorted_by_indices=False)
            self.assertEqual(fast_tail[fqn].ids.numel(), 4)
            self.assertEqual(tracker.store.per_fqn_lookups[fqn], [])

    def test_model_delta_tracker_clears_single_consumer(self):
        tracker = object.__new__(ModelDeltaTracker)
        tracker.per_consumer_batch_idx = {"delta": -1}
        tracker.store = mock.MagicMock()

        tracker.clear("delta")

        tracker.store.delete.assert_called_once_with()

    def test_get_unique_sorted_by_indices_flag_and_multi_consumer(self):
        tracker = ModelDeltaTracker(
            torch.nn.Module(),
            consumers=["fast", "slow"],
            delete_on_read=True,
        )
        fqn = "model.ebc.embedding_bags.t0"
        tracker.store.append(0, fqn, torch.tensor([3, 1, 3], dtype=torch.int64))
        tracker.step()
        tracker.store.append(1, fqn, torch.tensor([2, 1], dtype=torch.int64))

        fast_unsorted = tracker.get_unique("fast", sorted_by_indices=False)
        self.assertEqual(sorted(fast_unsorted[fqn].ids.tolist()), [1, 2, 3])
        self.assertEqual(tracker.curr_compact_index, 2)

        tracker.step()
        tracker.store.append(2, fqn, torch.tensor([4, 2], dtype=torch.int64))
        slow_sorted = tracker.get_unique("slow", sorted_by_indices=True)
        torch.testing.assert_close(
            slow_sorted[fqn].ids, torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        )
        fast_next = tracker.get_unique("fast", sorted_by_indices=False)
        torch.testing.assert_close(
            fast_next[fqn].ids, torch.tensor([2, 4], dtype=torch.int64)
        )
        self.assertEqual(tracker.store.per_fqn_lookups[fqn], [])


class SegmentedDeltaStoreTest(unittest.TestCase):
    def test_compact_cpu_preserves_boundaries_and_marks_compact(self):
        store = _SegmentedDeltaStore(UpdateMode.NONE)
        store.append(0, "t0", torch.tensor([9, 9], dtype=torch.int64))
        store.append(1, "t0", torch.tensor([3, 1, 3], dtype=torch.int64))
        store.append(2, "t0", torch.tensor([2, 1], dtype=torch.int64))
        store.append(3, "t0", torch.tensor([8], dtype=torch.int64))
        store.append(1, "empty_tbl", torch.empty(0, dtype=torch.int64))
        store.append(1, "int32_tbl", torch.tensor([4, 2, 4], dtype=torch.int32))

        store.compact(1, 3)

        t0_lookups = store.per_fqn_lookups["t0"]
        self.assertEqual([x.batch_idx for x in t0_lookups], [0, 1, 3])
        self.assertTrue(t0_lookups[1].compact)
        torch.testing.assert_close(
            t0_lookups[1].ids, torch.tensor([1, 2, 3], dtype=torch.int64)
        )
        self.assertEqual(store.per_fqn_lookups["empty_tbl"][0].ids.numel(), 0)
        self.assertTrue(store.per_fqn_lookups["empty_tbl"][0].compact)
        torch.testing.assert_close(
            store.per_fqn_lookups["int32_tbl"][0].ids,
            torch.tensor([2, 4], dtype=torch.int32),
        )
        # Compacted batches [1, 3) are cleared from pending while batch 0 and 3 remain.
        self.assertTrue(store.should_compact(0, 4, min_ids=3, growth_ratio=0.5))
        self.assertFalse(store.should_compact(1, 3, min_ids=1, growth_ratio=0.5))
        store.delete(up_to_idx=3)
        self.assertTrue(store.should_compact(3, 4, min_ids=1, growth_ratio=0.5))
        self.assertFalse(store.should_compact(3, 4, min_ids=2, growth_ratio=0.5))

    def test_delete_all_resets_compacted_and_pending_counters(self):
        store = _SegmentedDeltaStore(UpdateMode.NONE)
        store.append(0, "t0", torch.arange(10, dtype=torch.int64))
        store.compact(0, 1)
        # Compacted history has 10 unique IDs -> threshold = max(4, 0.5*10) = 5.
        store.append(1, "t0", torch.arange(10, 14, dtype=torch.int64))
        self.assertFalse(store.should_compact(0, 2, min_ids=4, growth_ratio=0.5))

        store.delete()
        self.assertFalse(store.should_compact(0, 10, min_ids=1, growth_ratio=0.5))
        # After full reset, compacted history is 0 so threshold returns to min_ids=4.
        store.append(1, "t0", torch.arange(10, 14, dtype=torch.int64))
        self.assertTrue(store.should_compact(0, 2, min_ids=4, growth_ratio=0.5))

    def test_get_unique_reuses_compacted_singleton_when_unsorted(self):
        store = _SegmentedDeltaStore(UpdateMode.NONE)
        unsorted = torch.tensor([5, 1, 3], dtype=torch.int64)
        store.per_fqn_lookups["t0"] = [
            IndexedLookup(batch_idx=0, ids=unsorted, states=None, compact=True)
        ]
        unsorted_rows = store.get_unique(from_idx=0, sorted_by_indices=False)
        self.assertIs(unsorted_rows["t0"].ids, unsorted)
        sorted_rows = store.get_unique(from_idx=0, sorted_by_indices=True)
        torch.testing.assert_close(
            sorted_rows["t0"].ids, torch.tensor([1, 3, 5], dtype=torch.int64)
        )

    def test_compact_delegates_non_none_update_mode(self):
        store = _SegmentedDeltaStore(UpdateMode.LAST)
        store.append(
            0,
            "t0",
            torch.tensor([1, 2], dtype=torch.int64),
            states=torch.tensor([[1.0], [2.0]]),
        )
        store.append(
            1,
            "t0",
            torch.tensor([2, 3], dtype=torch.int64),
            states=torch.tensor([[20.0], [30.0]]),
        )
        store.compact(0, 2)
        entry = store.per_fqn_lookups["t0"][0]
        torch.testing.assert_close(
            entry.ids, torch.tensor([1, 2, 3], dtype=torch.int64)
        )
        torch.testing.assert_close(entry.states, torch.tensor([[1.0], [20.0], [30.0]]))

    @unittest.skipUnless(
        torch.cuda.is_available() and _get_segmented_unique() is not None,
        "CUDA and dynamicemb are required for segmented_unique.",
    )
    @mark_ci_scope("gpu")
    def test_cuda_segmented_compaction_matches_per_table_unique_and_batches(self):
        from dynamicemb.batched_dynamicemb_function import segmented_unique

        device = torch.device("cuda:0")
        store = _SegmentedDeltaStore(UpdateMode.NONE)
        int64_min = torch.iinfo(torch.int64).min
        int64_max = torch.iinfo(torch.int64).max
        table_batches = {
            "t_extreme": [
                torch.tensor([int64_min, -1, 0, int64_max, -1], device=device),
                torch.tensor([0, 42, int64_min], device=device),
            ],
            "t_single_raw": [
                torch.tensor([7, 3, 7, 3], device=device),
            ],
            "t_empty": [
                torch.empty(0, dtype=torch.int64, device=device),
                torch.empty(0, dtype=torch.int64, device=device),
            ],
            "t_second_group": [
                torch.tensor([10, 20, 10], device=device),
                torch.tensor([30, 20, 40], device=device),
            ],
        }
        for name, tensors in table_batches.items():
            for batch_idx, tensor in enumerate(tensors):
                store.append(batch_idx, name, tensor)

        # Force two segmented_unique flushes (limit 12 < total 18 keys).
        with (
            mock.patch(
                "tzrec.utils.online_learning.delta_tracker._MAX_COMPACTION_IDS", 12
            ),
            mock.patch(
                "tzrec.utils.online_learning.delta_tracker._get_segmented_unique",
                return_value=mock.Mock(wraps=segmented_unique),
            ) as loader,
        ):
            store.compact(0, 2)
            self.assertEqual(loader.return_value.call_count, 2)

        for name, tensors in table_batches.items():
            lookups = store.per_fqn_lookups[name]
            self.assertEqual(len(lookups), 1)
            self.assertTrue(lookups[0].compact)
            expected = torch.cat(tensors).unique()
            torch.testing.assert_close(lookups[0].ids.sort().values, expected)

    @unittest.skipUnless(
        torch.cuda.is_available() and _get_segmented_unique() is not None,
        "CUDA and dynamicemb are required for segmented_unique.",
    )
    @mark_ci_scope("gpu")
    def test_cuda_compaction_detaches_view_and_skips_compacted_singleton(self):
        from dynamicemb.batched_dynamicemb_function import segmented_unique

        device = torch.device("cuda:0")
        kjt_values = torch.tensor([5, 1, 5, 9, 9, 2], dtype=torch.int64, device=device)
        view_a, view_b = torch.split(kjt_values, [3, 3])
        store = _SegmentedDeltaStore(UpdateMode.NONE)
        store.append(0, "cold", view_a)
        store.append(0, "hot", view_b)

        wrapped = mock.Mock(wraps=segmented_unique)
        with mock.patch(
            "tzrec.utils.online_learning.delta_tracker._get_segmented_unique",
            return_value=wrapped,
        ):
            store.compact(0, 1)
            self.assertEqual(wrapped.call_count, 1)
            cold_ids = store.per_fqn_lookups["cold"][0].ids
            hot_ids = store.per_fqn_lookups["hot"][0].ids
            self.assertNotEqual(
                cold_ids.untyped_storage().data_ptr(),
                kjt_values.untyped_storage().data_ptr(),
            )
            self.assertNotEqual(
                cold_ids.untyped_storage().data_ptr(),
                hot_ids.untyped_storage().data_ptr(),
            )
            kjt_values.fill_(-999)
            torch.testing.assert_close(
                cold_ids.sort().values, torch.tensor([1, 5], device=device)
            )

            # Second compaction with no new lookups skips already-compacted singletons.
            store.compact(0, 2)
            self.assertEqual(wrapped.call_count, 1)

            # Unsorted get_unique reuses the compacted tensor directly on CUDA.
            tracker = ModelDeltaTracker(
                torch.nn.Module(), consumers=["delta"], delete_on_read=True
            )
            tracker.store = store
            tracker.curr_batch_idx = 1
            rows = tracker.get_unique("delta", sorted_by_indices=False)
            self.assertIs(rows["cold"].ids, cold_ids)
            self.assertEqual(wrapped.call_count, 1)

    @unittest.skipUnless(
        torch.cuda.is_available() and _get_segmented_unique() is not None,
        "CUDA and dynamicemb are required for segmented_unique.",
    )
    @mark_ci_scope("gpu")
    def test_cuda_single_tensor_fast_path_and_non_contiguous_fallback(self):
        from dynamicemb.batched_dynamicemb_function import segmented_unique

        device = torch.device("cuda:0")
        seen_inputs: list[torch.Tensor] = []

        def spy_segmented_unique(keys, offsets):
            seen_inputs.append(keys)
            return segmented_unique(keys, offsets)

        # Contiguous single-table lookup skips torch.cat and passes the view directly.
        base = torch.tensor([9, 3, 9, 1, 3, 7], dtype=torch.int64, device=device)
        contiguous_view = base[:4]
        store = _SegmentedDeltaStore(UpdateMode.NONE)
        store.append(0, "t_single", contiguous_view)
        with (
            mock.patch(
                "tzrec.utils.online_learning.delta_tracker._get_segmented_unique",
                return_value=spy_segmented_unique,
            ),
            mock.patch(
                "tzrec.utils.online_learning.delta_tracker.torch.cat",
                wraps=torch.cat,
            ) as cat_spy,
        ):
            store.compact(0, 1)
            cat_spy.assert_not_called()
        self.assertEqual(len(seen_inputs), 1)
        self.assertEqual(seen_inputs[0].data_ptr(), contiguous_view.data_ptr())
        compacted = store.per_fqn_lookups["t_single"][0].ids
        self.assertNotEqual(
            compacted.untyped_storage().data_ptr(),
            base.untyped_storage().data_ptr(),
        )
        torch.testing.assert_close(
            compacted.sort().values, torch.tensor([1, 3, 9], device=device)
        )

        # Non-contiguous single-tensor slice falls back to torch.cat before kernel.
        seen_inputs.clear()
        strided_view = base[::2]
        self.assertFalse(strided_view.is_contiguous())
        store_strided = _SegmentedDeltaStore(UpdateMode.NONE)
        store_strided.append(0, "t_strided", strided_view)
        with (
            mock.patch(
                "tzrec.utils.online_learning.delta_tracker._get_segmented_unique",
                return_value=spy_segmented_unique,
            ),
            mock.patch(
                "tzrec.utils.online_learning.delta_tracker.torch.cat",
                wraps=torch.cat,
            ) as cat_spy,
        ):
            store_strided.compact(0, 1)
            cat_spy.assert_called_once()
        self.assertEqual(len(seen_inputs), 1)
        self.assertTrue(seen_inputs[0].is_contiguous())
        self.assertNotEqual(seen_inputs[0].data_ptr(), strided_view.data_ptr())
        torch.testing.assert_close(
            store_strided.per_fqn_lookups["t_strided"][0].ids.sort().values,
            torch.tensor([3, 9], device=device),
        )

    @parameterized.expand(
        [
            ("oversized_table", torch.int64, 3, False),
            ("int32_dtype", torch.int32, 1024, False),
            ("missing_segmented_unique", torch.int64, 1024, True),
        ],
        name_func=parameterized_name_func,
    )
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required.")
    @mark_ci_scope("gpu")
    def test_cuda_fallback_paths(self, _, dtype, max_ids, disable_op):
        device = torch.device("cuda:0")
        store = _SegmentedDeltaStore(UpdateMode.NONE)
        store.append(0, "t0", torch.tensor([4, 1, 4, 2], dtype=dtype, device=device))
        store.append(1, "t0", torch.tensor([2, 3], dtype=dtype, device=device))

        loader_patch = (
            mock.patch(
                "tzrec.utils.online_learning.delta_tracker._get_segmented_unique",
                return_value=None,
            )
            if disable_op
            else mock.patch(
                "tzrec.utils.online_learning.delta_tracker._MAX_COMPACTION_IDS",
                max_ids,
            )
        )
        with loader_patch:
            store.compact(0, 2)

        entry = store.per_fqn_lookups["t0"][0]
        self.assertTrue(entry.compact)
        torch.testing.assert_close(
            entry.ids, torch.tensor([1, 2, 3, 4], dtype=dtype, device=device)
        )


if __name__ == "__main__":
    unittest.main()
