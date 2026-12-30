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

"""Model delta tracking for sparse embedding lookups and ZCH events."""

import functools
from bisect import bisect_left
from contextlib import contextmanager
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torchrec.distributed.embedding import ShardedEmbeddingCollection
from torchrec.distributed.embedding_lookup import (
    GroupedEmbeddingsLookup,
    GroupedPooledEmbeddingsLookup,
)
from torchrec.distributed.embeddingbag import ShardedEmbeddingBagCollection
from torchrec.distributed.model_tracker.delta_store import DeltaStoreTrec
from torchrec.distributed.model_tracker.types import (
    IndexedLookup,
    UniqueRows,
    UpdateMode,
)
from torchrec.modules.mc_modules import MCHManagedCollisionModule
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

from tzrec.utils.logging_util import logger
from tzrec.utils.zch_util import (
    ZCH_EMPTY_SLOT,
    iter_zch_tables,
    register_post_zch_event_tracker_fn,
)

# Cap each batched segmented_unique call at 4M int64 keys (~32 MiB input) to
# bound transient GPU workspace memory while still covering typical multi-table
# intervals in one launch.
_MAX_COMPACTION_IDS = 4 << 20
# Trigger adaptive compaction once completed uncompacted IDs reach
# max(_MIN_COMPACTION_IDS, _COMPACTION_GROWTH_RATIO * compacted_ids), bounding
# uncompacted memory while keeping cumulative compaction work amortized O(N).
_MIN_COMPACTION_IDS = 8 << 20
_COMPACTION_GROWTH_RATIO = 0.5

_ShardedEmbeddingModule = Union[
    ShardedEmbeddingCollection, ShardedEmbeddingBagCollection
]
_EmbeddingLookup = Union[GroupedEmbeddingsLookup, GroupedPooledEmbeddingsLookup]


@functools.lru_cache(maxsize=1)
def _get_segmented_unique() -> Optional[Callable[..., Any]]:
    """Lazily import dynamicemb's GPU segmented_unique if installed."""
    try:
        from dynamicemb.batched_dynamicemb_function import segmented_unique
    except ImportError:
        return None
    return segmented_unique


class _PendingCompaction(NamedTuple):
    """Per-table lookup slice queued for one batched segmented_unique launch."""

    table_fqn: str
    before: List[IndexedLookup]
    after: List[IndexedLookup]
    id_tensors: List[torch.Tensor]
    num_ids: int


class _SegmentedDeltaStore(DeltaStoreTrec):
    """DeltaStoreTrec that batches CUDA int64 deduplication via segmented_unique."""

    def __init__(self, updateMode: UpdateMode = UpdateMode.NONE) -> None:
        super().__init__(updateMode)
        self._pending_ids_by_batch: Dict[int, int] = {}
        self._compacted_start_idx: Optional[int] = None
        self._compacted_num_ids = 0

    def append(
        self,
        batch_idx: int,
        fqn: str,
        ids: torch.Tensor,
        states: Optional[torch.Tensor] = None,
        raw_ids: Optional[torch.Tensor] = None,
        runtime_meta: Optional[torch.Tensor] = None,
    ) -> None:
        """Append tracked IDs for a table and account for pending ID volume."""
        super().append(
            batch_idx=batch_idx,
            fqn=fqn,
            ids=ids,
            states=states,
            raw_ids=raw_ids,
            runtime_meta=runtime_meta,
        )
        self._pending_ids_by_batch[batch_idx] = (
            self._pending_ids_by_batch.get(batch_idx, 0) + ids.numel()
        )

    def delete(self, up_to_idx: Optional[int] = None) -> None:
        """Delete tracked lookups up to ``up_to_idx`` and update ID counters."""
        super().delete(up_to_idx=up_to_idx)
        if up_to_idx is None:
            self._pending_ids_by_batch.clear()
            self._compacted_start_idx = None
            self._compacted_num_ids = 0
            return
        for batch_idx in [idx for idx in self._pending_ids_by_batch if idx < up_to_idx]:
            del self._pending_ids_by_batch[batch_idx]
        if (
            self._compacted_start_idx is not None
            and self._compacted_start_idx < up_to_idx
        ):
            self._compacted_start_idx = None
            self._compacted_num_ids = 0

    def _clear_pending_range(self, start_idx: int, end_idx: int) -> None:
        """Drop pending ID counts for batches covered by ``[start_idx, end_idx)``."""
        for batch_idx in [
            idx for idx in self._pending_ids_by_batch if start_idx <= idx < end_idx
        ]:
            del self._pending_ids_by_batch[batch_idx]

    def should_compact(
        self,
        start_idx: int,
        end_idx: int,
        min_ids: Optional[int] = None,
        growth_ratio: Optional[float] = None,
    ) -> bool:
        """Return whether pending IDs in ``[start_idx, end_idx)`` warrant compaction."""
        pending_num_ids = sum(
            count
            for batch_idx, count in self._pending_ids_by_batch.items()
            if start_idx <= batch_idx < end_idx
        )
        if pending_num_ids == 0:
            return False
        if min_ids is None:
            min_ids = _MIN_COMPACTION_IDS
        if growth_ratio is None:
            growth_ratio = _COMPACTION_GROWTH_RATIO
        compacted_num_ids = (
            self._compacted_num_ids if start_idx == self._compacted_start_idx else 0
        )
        threshold = max(min_ids, int(compacted_num_ids * growth_ratio))
        return pending_num_ids >= threshold

    def compact(self, start_idx: int, end_idx: int) -> None:
        """Compact each table's lookups in ``[start_idx, end_idx)``."""
        if self.updateMode != UpdateMode.NONE:
            super().compact(start_idx, end_idx)
            self._clear_pending_range(start_idx, end_idx)
            return
        assert start_idx < end_idx, (
            f"start_idx {start_idx} must be smaller than end_idx, but got {end_idx}"
        )
        pending: List[_PendingCompaction] = []
        pending_num_ids = 0
        compacted_window_ids = 0

        def store_compacted(
            table_fqn: str,
            before: List[IndexedLookup],
            after: List[IndexedLookup],
            unique_ids: torch.Tensor,
        ) -> None:
            nonlocal compacted_window_ids
            compacted_window_ids += unique_ids.numel()
            self.per_fqn_lookups[table_fqn] = [
                *before,
                IndexedLookup(
                    batch_idx=start_idx, ids=unique_ids, states=None, compact=True
                ),
                *after,
            ]

        def flush_pending() -> None:
            nonlocal pending_num_ids
            if not pending:
                return
            segmented_unique = _get_segmented_unique()
            assert segmented_unique is not None
            segment_offsets = [0]
            id_tensors: List[torch.Tensor] = []
            for item in pending:
                segment_offsets.append(segment_offsets[-1] + item.num_ids)
                id_tensors.extend(item.id_tensors)
            flat_ids = (
                id_tensors[0]
                if len(id_tensors) == 1 and id_tensors[0].is_contiguous()
                else torch.cat(id_tensors)
            )
            offsets = torch.tensor(
                segment_offsets, dtype=torch.int64, device=flat_ids.device
            )
            unique_ids, _, _, _, unique_counts = segmented_unique(flat_ids, offsets)
            for item, table_unique_ids in zip(
                pending, unique_ids.split(unique_counts.tolist())
            ):
                # Clone each segment to release segmented_unique's oversized
                # output buffer and decouple per-table storage lifetimes.
                store_compacted(
                    item.table_fqn,
                    item.before,
                    item.after,
                    table_unique_ids.clone(),
                )
            pending.clear()
            pending_num_ids = 0

        for table_fqn, lookups in self.per_fqn_lookups.items():
            batch_indices = [lookup.batch_idx for lookup in lookups]
            slice_start = bisect_left(batch_indices, start_idx)
            slice_end = bisect_left(batch_indices, end_idx)
            if slice_start == slice_end:
                continue
            if slice_end - slice_start == 1 and getattr(
                lookups[slice_start], "compact", False
            ):
                compacted_window_ids += lookups[slice_start].ids.numel()
                continue
            id_tensors = [lookup.ids for lookup in lookups[slice_start:slice_end]]
            before, after = lookups[:slice_start], lookups[slice_end:]
            num_ids = sum(t.numel() for t in id_tensors)
            if num_ids == 0:
                store_compacted(table_fqn, before, after, id_tensors[0].new_empty(0))
                continue
            first_ids = id_tensors[0]
            can_batch = (
                first_ids.is_cuda
                and first_ids.dtype == torch.int64
                and num_ids <= _MAX_COMPACTION_IDS
                and all(
                    t.device == first_ids.device and t.dtype == first_ids.dtype
                    for t in id_tensors[1:]
                )
            )
            if not can_batch or _get_segmented_unique() is None:
                unique_ids = (
                    first_ids.unique()
                    if len(id_tensors) == 1
                    else torch.cat(id_tensors).unique()
                )
                store_compacted(table_fqn, before, after, unique_ids)
                continue
            if pending and (
                pending_num_ids + num_ids > _MAX_COMPACTION_IDS
                or pending[0].id_tensors[0].device != first_ids.device
            ):
                flush_pending()
            pending.append(
                _PendingCompaction(table_fqn, before, after, id_tensors, num_ids)
            )
            pending_num_ids += num_ids
        flush_pending()
        self._clear_pending_range(start_idx, end_idx)
        self._compacted_start_idx = start_idx
        self._compacted_num_ids = compacted_window_ids

    def get_unique(
        self, from_idx: int = 0, sorted_by_indices: bool = True
    ) -> Dict[str, UniqueRows]:
        """Return unread unique touched rows keyed by table FQN.

        Args:
            from_idx: Lower bound (inclusive) on ``batch_idx`` to read.
            sorted_by_indices: Whether to sort returned IDs. When False, reuses
                the stored tensor directly when the unread window is a single
                compacted entry (callers must treat returned IDs as read-only);
                multi-entry windows still deduplicate via ``torch.cat().unique()``.

        Returns:
            Unique touched rows keyed by table FQN.
        """
        if self.updateMode != UpdateMode.NONE:
            return super().get_unique(from_idx=from_idx)
        tracker_rows: Dict[str, UniqueRows] = {}
        for table_fqn, lookups in self.per_fqn_lookups.items():
            unread = [lookup for lookup in lookups if lookup.batch_idx >= from_idx]
            if not unread:
                continue
            if (
                not sorted_by_indices
                and len(unread) == 1
                and getattr(unread[0], "compact", False)
            ):
                ids = unread[0].ids
            elif len(unread) == 1:
                ids = unread[0].ids.unique()
            else:
                ids = torch.cat([lookup.ids for lookup in unread]).unique()
            tracker_rows[table_fqn] = UniqueRows(ids=ids, states=None)
        return tracker_rows


def embedding_lookups(
    module: _ShardedEmbeddingModule,
) -> Iterator[_EmbeddingLookup]:
    """Yield the supported grouped lookups owned by a sharded sparse module."""
    for lookup in module._lookups:
        while isinstance(lookup, DistributedDataParallel):
            lookup = lookup.module
        if not isinstance(
            lookup, (GroupedEmbeddingsLookup, GroupedPooledEmbeddingsLookup)
        ):
            raise TypeError(
                f"Unsupported embedding lookup for delta embedding dump: {type(lookup)}"
            )
        yield lookup


def embedding_table_fqn(
    module_fqn: str, module: _ShardedEmbeddingModule, table_name: str
) -> str:
    """Build a state-dict-style table FQN for a sharded sparse module.

    Args:
        module_fqn: FQN of the owning sharded embedding collection.
        module: Owning sharded embedding collection.
        table_name: Raw table name within the collection.

    Returns:
        Owner-qualified table FQN.
    """
    if isinstance(module, ShardedEmbeddingBagCollection):
        table_segment = "embedding_bags"
    elif isinstance(module, ShardedEmbeddingCollection):
        table_segment = "embeddings"
    else:
        raise TypeError(f"Unsupported tracked embedding module: {type(module)}")
    return ".".join(filter(None, (module_fqn, table_segment, table_name)))


class ModelDeltaTracker:
    """Track touched embedding IDs by owner-qualified table FQN.

    Plain collections are tracked per embedding lookup module: each callback
    receives its own GroupedEmbeddingConfig's feature slice, whose key order
    matches the config's flattened (table, feature) order, so a feature
    shared by several tables is attributed positionally to each table it
    was looked up in. Same-named tables in different sharded modules stay
    independent through the owning module's FQN. A ZCH table is tracked
    through its managed collision wrapper, which sees raw ids rather than
    the remapped rows its inner collection sees, and its ZCH modules also
    report admits and evicts.

    Args:
        model: Sharded model whose sparse lookups should be tracked.
        consumers: Independent consumers of the tracked ID stream.
        delete_on_read: Whether to delete IDs after all consumers read them.
        auto_compact: Whether to compact tracked IDs during communication.
    """

    DEFAULT_CONSUMER = "default"

    def __init__(
        self,
        model: nn.Module,
        consumers: Optional[List[str]] = None,
        delete_on_read: bool = True,
        auto_compact: bool = False,
    ) -> None:
        consumer_names = consumers or [self.DEFAULT_CONSUMER]
        self._delete_on_read = delete_on_read
        self.per_consumer_batch_idx = {consumer: -1 for consumer in consumer_names}
        self.curr_batch_idx = 0
        self.curr_compact_index = 0
        self.tracked_modules: Dict[str, _ShardedEmbeddingModule] = {}
        self.fqn_to_feature_names: Dict[str, List[str]] = {}
        self.pause_depth = 0
        self.zch_modules: Dict[str, MCHManagedCollisionModule] = {}
        self._zch_fqn_by_mc_module: Dict[int, str] = {}
        self._feature_to_fqn_by_module: Dict[nn.Module, Dict[str, str]] = {}
        self._lookup_bindings: Dict[int, Tuple[List[str], List[str]]] = {}
        self.store: _SegmentedDeltaStore = _SegmentedDeltaStore(UpdateMode.NONE)

        lookup_modules: List[nn.Module] = []
        mc_modules_by_inner: Dict[int, Tuple[nn.Module, Dict[str, nn.Module]]] = {}
        for zch_table in iter_zch_tables(model):
            _, tables = mc_modules_by_inner.setdefault(
                id(zch_table.inner), (zch_table.wrapper, {})
            )
            tables[zch_table.table_name] = zch_table.mc_module

        for named_fqn, module in model.named_modules():
            if not isinstance(
                module, (ShardedEmbeddingCollection, ShardedEmbeddingBagCollection)
            ):
                continue

            module_fqn = module._module_fqn
            # TorchRec 1.10 passes the wrapper FQN to its inner collection.
            # The state dict keeps the inner _embedding_module path.
            if id(module) in mc_modules_by_inner or not module_fqn:
                module_fqn = self._clean_module_fqn(named_fqn)
            self.tracked_modules[module_fqn] = module
            wrapper, mc_modules = mc_modules_by_inner.get(id(module), (module, {}))
            is_zch = wrapper is not module
            lookup_modules.append(wrapper)

            feature_to_fqn: Dict[str, str] = {}
            for table_name, config in module._table_name_to_config.items():
                table_fqn = embedding_table_fqn(module_fqn, module, table_name)
                if table_fqn in self.fqn_to_feature_names:
                    raise ValueError(f"Duplicate embedding table FQN: {table_fqn}")
                feature_names = list(config.feature_names)
                self.fqn_to_feature_names[table_fqn] = feature_names
                if is_zch:
                    for feature_name in feature_names:
                        if feature_name in feature_to_fqn:
                            raise ValueError(
                                "delta_embedding_dump_config does not support "
                                f"feature {feature_name!r} shared by managed "
                                "collision tables "
                                f"{feature_to_fqn[feature_name]} and {table_fqn}; "
                                "raw IDs cannot be attributed to a unique table."
                            )
                        feature_to_fqn[feature_name] = table_fqn
                    self._track_zch_table(table_fqn, table_name, mc_modules)
            if is_zch:
                self._feature_to_fqn_by_module[wrapper] = feature_to_fqn
            else:
                self._register_plain_lookup_trackers(module_fqn, module)

        for wrapper in lookup_modules:
            if wrapper in self._feature_to_fqn_by_module:
                wrapper.register_post_lookup_tracker_fn(self.record_zch_lookup)
            if auto_compact:
                wrapper.register_post_odist_tracker_fn(self.trigger_compaction)
        for mc_module in self.zch_modules.values():
            register_post_zch_event_tracker_fn(mc_module, self.record_zch_event)

    @contextmanager
    def pause_tracking(self) -> Iterator[None]:
        """Stop recording lookups for non-training forward passes.

        Admissions and evictions stay recorded: a paused forward still mutates
        the ZCH tables it runs through, and a dropped one is never published.
        """
        self.pause_depth += 1
        try:
            yield
        finally:
            self.pause_depth -= 1

    def _register_plain_lookup_trackers(
        self, module_fqn: str, module: _ShardedEmbeddingModule
    ) -> None:
        """Bind each embedding lookup module's feature positions to its tables' FQNs.

        Each plain lookup callback receives one GroupedEmbeddingConfig's
        feature slice, whose key order matches the config's flattened
        (table, feature) order -- a feature shared by several tables appears
        once per table, so positional attribution keeps each copy with its
        own table. A feature-name map cannot do this: it would collapse a
        shared feature onto one table and attribute the other tables'
        lookups to it, which crashes the dump on ranks that do not host
        that table.

        Args:
            module_fqn: FQN of the owning sharded embedding collection.
            module: Sharded embedding collection whose lookups to bind.

        Raises:
            ValueError: if the lookup's configs and embedding lookup modules
                differ in count.
        """
        for lookup in embedding_lookups(module):
            if len(lookup.grouped_configs) != len(lookup._emb_modules):
                raise ValueError(
                    f"Embedding lookup under {module_fqn} has "
                    f"{len(lookup._emb_modules)} embedding lookup modules but "
                    f"{len(lookup.grouped_configs)} grouped configs."
                )
            for config, emb_op in zip(lookup.grouped_configs, lookup._emb_modules):
                self._lookup_bindings[id(emb_op)] = (
                    config.feature_names(),
                    [
                        embedding_table_fqn(module_fqn, module, table.name)
                        for table in config.embedding_tables
                        for _ in table.feature_names
                    ],
                )
            if lookup.optim_state_tracker_fn is not None:
                logger.warning(
                    "Replacing an existing plain lookup tracker under %s; "
                    "the previous tracker will no longer receive lookups.",
                    module_fqn,
                )
            lookup.register_optim_state_tracker_fn(self.record_plain_lookup)

    def record_plain_lookup(
        self,
        kjt: KeyedJaggedTensor,
        states: torch.Tensor,
        emb_module: Optional[nn.Module] = None,
    ) -> None:
        """Record IDs against the tables served by a plain embedding lookup module.

        Args:
            kjt: The embedding lookup module's feature slice, with keys in its
                config's flattened (table, feature) order.
            states: Lookup output, unused in ID-only tracking mode.
            emb_module: Embedding lookup module that performed the lookup.

        Raises:
            ValueError: if the embedding lookup module was not bound at tracker
                init, or its feature slice disagrees with the bound table positions.
        """
        if self.pause_depth > 0:
            return
        binding = self._lookup_bindings.get(id(emb_module))
        if binding is None:
            raise ValueError(
                "Unrecognized embedding lookup module for FQN delta tracking: "
                f"{emb_module}"
            )
        expected_keys, table_fqns = binding
        if kjt.keys() != expected_keys:
            raise ValueError(
                f"Embedding lookup module {type(emb_module).__name__} looked up "
                f"feature keys {kjt.keys()}, expected {expected_keys} "
                "in table-feature order."
            )
        lengths = kjt.length_per_key()
        if torch.is_tensor(lengths):
            lengths = lengths.tolist()
        ids_by_fqn: Dict[str, List[torch.Tensor]] = {}
        for table_fqn, ids in zip(table_fqns, torch.split(kjt.values(), lengths)):
            ids_by_fqn.setdefault(table_fqn, []).append(ids)
        for table_fqn, ids in ids_by_fqn.items():
            self.store.append(
                batch_idx=self.curr_batch_idx,
                fqn=table_fqn,
                ids=ids[0] if len(ids) == 1 else torch.cat(ids),
                states=None,
            )

    def _track_zch_table(
        self, table_fqn: str, table_name: str, mc_modules: Dict[str, nn.Module]
    ) -> None:
        """Bind one table of a managed collision wrapper to its ZCH module.

        Args:
            table_fqn: Tracked FQN of the table.
            table_name: Raw table name within the collection.
            mc_modules: Managed collision modules of the owning wrapper.

        Raises:
            ValueError: if the table is not remapped by an MCH module. Its
                lookups are recorded as raw ids either way, so dumping it as a
                plain table would emit remapped rows as serving keys.
        """
        mc_module = mc_modules.get(table_name)
        if not isinstance(mc_module, MCHManagedCollisionModule):
            raise ValueError(
                f"ZCH table {table_fqn} is remapped by {type(mc_module).__name__}, "
                "but only MCHManagedCollisionModule is supported; dumping it as a "
                "plain table would emit its remapped rows as serving keys."
            )
        self.zch_modules[table_fqn] = mc_module
        self._zch_fqn_by_mc_module[id(mc_module)] = table_fqn

    @staticmethod
    def _clean_module_fqn(fqn: str) -> str:
        """Strip wrapper prefixes from a sharded module FQN."""
        for prefix in (
            "_dmp_wrapped_module.module.",
            "_dmp_wrapped_module.",
            "module.",
        ):
            if fqn.startswith(prefix):
                return fqn[len(prefix) :]
        return fqn

    def record_zch_lookup(
        self,
        kjt: KeyedJaggedTensor,
        states: torch.Tensor,
        emb_module: Optional[nn.Module] = None,
        raw_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Record raw IDs of a managed collision wrapper's lookup by table FQN.

        Only managed collision wrappers fire this callback: their inner
        lookups see remapped rows, so the wrapper-level raw-id stream is the
        only usable one for ZCH tables. Plain collections use
        :meth:`record_plain_lookup`, which resolves shared features
        to the table each lookup actually served.

        Args:
            kjt: Sparse features used by the lookup.
            states: Lookup output, unused in ID-only tracking mode.
            emb_module: Managed collision wrapper that performed the lookup.
            raw_ids: Optional unprocessed IDs, unused by delta embedding dump.

        Raises:
            ValueError: if the owning module is missing or was not bound at init.
        """
        if self.pause_depth > 0:
            return
        if emb_module is None:
            raise ValueError("Embedding module is required for FQN delta tracking.")
        feature_to_fqn = self._feature_to_fqn_by_module.get(emb_module)
        if feature_to_fqn is None:
            raise ValueError(
                f"Unrecognized embedding module for FQN delta tracking: {emb_module}"
            )

        ids_by_fqn: Dict[str, List[torch.Tensor]] = {}
        for feature_name in kjt.keys():
            table_fqn = feature_to_fqn[feature_name]
            ids_by_fqn.setdefault(table_fqn, []).append(kjt[feature_name].values())
        for table_fqn, ids in ids_by_fqn.items():
            self.store.append(
                batch_idx=self.curr_batch_idx,
                fqn=table_fqn,
                ids=ids[0] if len(ids) == 1 else torch.cat(ids),
                states=None,
            )

    def record_zch_event(
        self,
        mc_module: nn.Module,
        evicted_raw_ids: torch.Tensor,
        admitted_raw_ids: torch.Tensor,
    ) -> None:
        """Record the raw IDs a ZCH table admitted and evicted this round.

        Both join the touched IDs of the table they belong to: the dump
        publishes the row the model now serves for an ID, which is its trained
        row while it is held and the shared fallback row once it is not, so
        neither needs to be told apart from a lookup afterwards.

        Args:
            mc_module: ZCH module that admitted and evicted the IDs.
            evicted_raw_ids: Raw IDs that lost their row.
            admitted_raw_ids: Raw IDs that gained one.

        Raises:
            ValueError: if the module is not a tracked ZCH module.
        """
        table_fqn = self._zch_fqn_by_mc_module.get(id(mc_module))
        if table_fqn is None:
            raise ValueError(
                f"Unrecognized zch module for FQN delta tracking: {mc_module}"
            )
        # A free slot being filled reports the empty-slot delimiter, not an id.
        evicted_raw_ids = evicted_raw_ids[evicted_raw_ids != ZCH_EMPTY_SLOT]
        ids = [t for t in (admitted_raw_ids, evicted_raw_ids) if t.numel() > 0]
        if ids:
            self.store.append(
                batch_idx=self.curr_batch_idx,
                fqn=table_fqn,
                ids=ids[0] if len(ids) == 1 else torch.cat(ids),
                states=None,
            )

    def get_unique_ids(self, consumer: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """Return unique touched IDs keyed by table FQN.

        Args:
            consumer: Consumer whose unread IDs should be returned.

        Returns:
            Unique touched IDs keyed by table FQN.
        """
        return {
            table_fqn: rows.ids
            for table_fqn, rows in self.get_unique(consumer=consumer).items()
        }

    def get_unique(
        self,
        consumer: Optional[str] = None,
        top_percentage: Optional[float] = 1.0,
        per_table_percentage: Optional[Dict[str, Tuple[float, str]]] = None,
        sorted_by_indices: Optional[bool] = True,
    ) -> Dict[str, UniqueRows]:
        """Return unread unique touched IDs keyed by table FQN.

        Args:
            consumer: Consumer whose unread IDs should be returned.
            top_percentage: Unused compatibility argument.
            per_table_percentage: Unused compatibility argument.
            sorted_by_indices: Whether to sort returned IDs. When False, reuses
                the stored tensor directly when the unread window is a single
                compacted entry (callers must treat returned IDs as read-only);
                multi-entry windows still deduplicate via ``torch.cat().unique()``.

        Returns:
            Unique touched rows keyed by table FQN.
        """
        consumer = consumer or self.DEFAULT_CONSUMER
        assert consumer in self.per_consumer_batch_idx, (
            f"consumer {consumer} not present in {self.per_consumer_batch_idx.values()}"
        )

        end_idx = self.curr_batch_idx + 1
        start_idx = max(self.per_consumer_batch_idx.values())
        if start_idx < end_idx:
            self.store.compact(start_idx, end_idx)
            self.curr_compact_index = max(self.curr_compact_index, end_idx)

        tracker_rows = self.store.get_unique(
            from_idx=self.per_consumer_batch_idx[consumer],
            sorted_by_indices=bool(sorted_by_indices),
        )

        self.per_consumer_batch_idx[consumer] = end_idx
        if self._delete_on_read:
            self.store.delete(up_to_idx=min(self.per_consumer_batch_idx.values()))
        return tracker_rows

    def step(self) -> None:
        """Advance the current tracking batch."""
        self.curr_batch_idx += 1

    def trigger_compaction(self) -> None:
        """Compact completed batches once pending IDs reach the adaptive threshold."""
        if self.pause_depth > 0:
            return
        start_idx = max(self.per_consumer_batch_idx.values())
        end_idx = self.curr_batch_idx
        if start_idx >= end_idx or self.curr_compact_index >= end_idx:
            return
        if not self.store.should_compact(start_idx, end_idx):
            return
        self.store.compact(start_idx, end_idx)
        self.curr_compact_index = end_idx

    def clear(self, consumer: Optional[str] = None) -> None:
        """Clear tracked IDs using TorchRec's consumer semantics.

        Args:
            consumer: Consumer to clear, or None to clear the whole store.
        """
        if consumer is None:
            self.store.delete()
            return
        assert consumer in self.per_consumer_batch_idx, (
            f"consumer {consumer} not found in {self.per_consumer_batch_idx.values()}"
        )
        if len(self.per_consumer_batch_idx) == 1:
            self.store.delete()
