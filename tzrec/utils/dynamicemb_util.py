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

import copy
import dataclasses
import math
import os
from contextlib import ExitStack, contextmanager
from typing import Any, Dict, Iterable, Iterator, List, NamedTuple, Optional, Type, cast
from unittest.mock import patch

import torch
from torchrec import optim as trec_optim
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.planner import (
    enumerators,
    planners,
    shard_estimators,
)
from torchrec.distributed.planner.estimator.types import ShardPerfContext
from torchrec.distributed.planner.types import (
    ParameterConstraints,
    SharderData,
    ShardingOption,
    Storage,
    Topology,
)
from torchrec.distributed.sharding_plan import placement
from torchrec.distributed.types import (
    CacheParams,
    EmbeddingModuleShardingPlan,
    EnumerableShardingSpec,
    ParameterSharding,
    PipelineType,
    ShardingPlan,
    ShardingType,
    ShardMetadata,
)
from torchrec.modules.embedding_configs import BaseEmbeddingConfig

from tzrec.optim.optimizer import (
    FTRL,
    has_fbgemm_ftrl,
    sparse_init_accumulator_value,
)
from tzrec.protos import feature_pb2
from tzrec.utils import rocksdb_util
from tzrec.utils.logging_util import logger

# Effective Zipf (s=1) scale after batch deduplication: log1p(K * r) / log1p(K).
_DYNAMICEMB_ZIPF_SCALE = 5000.0
# DynamicEmb hash lookup reaches ~1/3 of peak HBM streaming bandwidth.
_DYNAMICEMB_HBM_BW_DIVISOR = 3.0
# Extra LSM compaction write amplification factor on top of 1x read + 1x writeback.
_ROCKSDB_COMPACTION_WRITE_AMP_FACTOR = 4.0

DYNAMICEMB_CACHE_BUCKET_CAPACITY = 1024
_DYNAMICEMB_CACHE_OVERFLOW_BUCKETS = 3


class DynamicEmbTableStorage(NamedTuple):
    """Per-shard capacities and table storage costs of one dynamicemb candidate.

    Fields:
        resident_rows: normal GPU cache capacity for CACHING, excluding its
            overflow area; GPU partition capacity for other placements.
        backing_rows: full backing-table capacity for CACHING; backing
            partition capacity for HYBRID, including conservative endpoint
            capacity needed for fused layouts.
        local_hbm_for_values: requested GPU value+optimizer bytes for the
            runtime, before physical bucket rounding.
        storage: table-only HBM/DDR/SSD costs, excluding admission counters,
            pipeline I/O and any shared backend overhead.
        row_cache_bytes: exact allocated host DDR row-cache bytes for RocksDB
            candidates, included in ``storage.ddr``.
        row_cache_ratio: realized host row-cache bytes divided by the shard's
            full compact value bytes, clamped to ``[0, 1]``.
    """

    resident_rows: int
    backing_rows: int
    local_hbm_for_values: int
    storage: Storage
    row_cache_bytes: int = 0
    row_cache_ratio: float = 0.0

    @classmethod
    def from_options(
        cls,
        tensor: torch.Tensor,
        options: "dynamicemb.DynamicEmbTableOptions",
        *,
        ratio: float,
        rocksdb_block_size: Optional[int] = None,
        rocksdb_block_align: bool = False,
        row_cache_ratio: Optional[float] = None,
    ) -> "DynamicEmbTableStorage":
        """Estimate the value budget and HBM, DDR and SSD costs for one shard.

        The options carry the aligned per-rank max_capacity; the tensor supplies
        the embedding width, dtype and optimizer. The caching mode comes from
        the candidate's options.
        The runtime budget covers values and optimizer state only::

            optimizer_state_dim = round(dim * optimizer_multiplier)
            row_bytes = (dim + optimizer_state_dim) * element_size
            full_bytes = shard_rows * row_bytes

        A zero or full request gets 0 or full_bytes. For a partial request, truncate
        ratio * shard_rows * row_bytes to whole bytes and cap it at full_bytes - 1.
        The runtime splits rows using that byte budget divided by full_bytes.

        Built-in table storage uses the resulting bucket-rounded capacities::

            physical_hbm_rows = resident_rows + overflow_rows
            storage.hbm = physical_hbm_rows * row_bytes + key_map_bytes_total
            storage.ddr = backing_rows * row_bytes

        Here overflow_rows is zero outside CACHING, and key_map_bytes_total
        includes all tier maps charged to HBM.

        HYBRID divides values between the two tiers. Each tier takes at least one
        row, rounded up to a whole bucket: 1024 rows on HBM, the table's bucket
        width on host. CACHING keeps the full backing table on host; its HBM rows
        include the resident cache plus three overflow buckets. Only resident rows
        count toward cache coverage.

        Built-in tiers keep their key maps on HBM, including the host tier.
        A RocksDB backing keeps its key map in the database instead. Each slot
        stores a key, digest and score words; each bucket also has a size
        counter. Single-tier storage tracks value rows only when a table can
        grow (``NO_EVICTION`` or a set ``init_capacity`` below
        ``max_capacity``); fixed-capacity evicting tables index values directly
        by hash slot. The GPU-only path and caches also track slot references.
        A built-in cache keeps only timestamps, while its backing table owns the
        scores. A NO_EVICTION map has twice as many slots as value rows.

        RocksDB charges backing metadata to DDR and live records, eviction
        indexes and cache-writeback versions to SSD. Temporary growth before
        eviction uses the topology's SSD reserve rather than a batch-size term.

        For zero and full budgets, take the larger cost per field across the
        standalone endpoint and its placement in a fused HYBRID group. The
        host-only endpoint has the full shard as backing_rows; the ordinary
        full endpoint retains one backing bucket for a fused HYBRID layout.
        NO_EVICTION cannot form a HYBRID group and has zero backing_rows at
        the full endpoint. The storage estimator charges admission counters
        and pipeline I/O separately.

        Args:
            tensor: Embedding parameter with optimizer metadata.
            options: Candidate table options.
            ratio: Fraction of the value budget requested for HBM.
            rocksdb_block_size: Effective RocksDB SST data block size in bytes.
            rocksdb_block_align: Whether RocksDB pads SST data blocks to
                ``rocksdb_block_size`` boundaries.
            row_cache_ratio: Optional fraction of compact value bytes requested
                for RocksDB host row cache; when ``None``, falls back to
                ``options.external_storage.row_cache_bytes``.
        """
        caching = options.caching
        rocksdb_backing = rocksdb_util.is_rocksdb_options(options)
        if not 0.0 <= ratio <= 1.0 or (caching and ratio in (0.0, 1.0)):
            raise ValueError(
                f"invalid dynamicemb placement: caching={caching}, {ratio=}"
            )
        shard_rows = options.max_capacity
        assert shard_rows is not None
        dim = tensor.shape[1]
        optimizer_state_dim = _get_optimizer_state_dim(tensor)
        row_bytes = (dim + optimizer_state_dim) * tensor.element_size()
        width = options.bucket_capacity
        strategy = options.score_strategy
        score_words = score_policy_num_scores(get_score_policy(strategy).policy)
        no_eviction = has_no_eviction(strategy)
        full_bytes = shard_rows * row_bytes
        budget = (
            full_bytes
            if ratio == 1
            else min(int(ratio * shard_rows * row_bytes), full_bytes - 1)
        )
        value_rows = no_eviction or (
            options.init_capacity is not None and options.init_capacity != shard_rows
        )
        full_index = _keymap_bytes(
            shard_rows * (2 if no_eviction else 1),
            width,
            score_words,
            value_rows=value_rows,
            ref_counter=ratio == 1,
        )

        if no_eviction and ratio in (0, 1):
            resident = hbm = shard_rows if ratio == 1 else 0
            host = shard_rows - hbm
            index = full_index
        else:
            fraction = budget / full_bytes
            cache_width = DYNAMICEMB_CACHE_BUCKET_CAPACITY
            resident = _bucket_rounded_rows(
                max(1, int(shard_rows * fraction)), cache_width
            )
            if caching:
                resident = _budget_capacity(shard_rows, fraction, cache_width)
                overflow = _DYNAMICEMB_CACHE_OVERFLOW_BUCKETS * cache_width
                cache_words = score_words if rocksdb_backing else 1
                hbm, host = resident + overflow, shard_rows
                index = _keymap_bytes(
                    resident, cache_width, cache_words, ref_counter=True
                ) + _keymap_bytes(overflow, overflow, cache_words, ref_counter=True)
                index += 8  # Offset for this table's overflow rows.
                if not rocksdb_backing:
                    index += full_index
            else:
                hbm = resident
                host = _bucket_rounded_rows(
                    max(1, int(shard_rows * (1 - fraction))), width
                )
                index = _keymap_bytes(hbm, cache_width, score_words) + _keymap_bytes(
                    host, width, score_words
                )
                if ratio in (0, 1):
                    index = max(index, full_index)
        storage = Storage(hbm=hbm * row_bytes + index, ddr=host * row_bytes, ssd=0)
        row_cache_allocated = 0
        realized_row_cache_ratio = 0.0
        if rocksdb_backing:
            from tzrec_ext.rocksdb import (
                index_entry_bytes,
                logical_row_bytes,
                metadata_cache_bytes,
                row_cache_capacity_bytes,
                value_record_bytes,
            )

            db_row_bytes = logical_row_bytes(
                dim, optimizer_state_dim, tensor.element_size()
            )
            val_record_bytes = value_record_bytes(
                dim, optimizer_state_dim, tensor.element_size()
            )
            index_bytes = index_entry_bytes() if not no_eviction else 0
            metadata_kwargs: Dict[str, Any] = {}
            if rocksdb_block_size is not None:
                metadata_kwargs["block_size"] = rocksdb_block_size
            if rocksdb_block_align:
                metadata_kwargs["block_align"] = True
            metadata_ddr = metadata_cache_bytes(
                shard_rows,
                db_row_bytes,
                **metadata_kwargs,
            )
            full_val_bytes = shard_rows * val_record_bytes
            if row_cache_ratio is not None:
                if not 0.0 <= row_cache_ratio <= 1.0:
                    raise ValueError(f"invalid row_cache_ratio: {row_cache_ratio}")
                requested_row_cache = int(row_cache_ratio * full_val_bytes)
            else:
                requested_row_cache = getattr(
                    options.external_storage, "row_cache_bytes", 0
                )
            if requested_row_cache > 0:
                row_cache_allocated = row_cache_capacity_bytes(
                    requested_row_cache, val_record_bytes, not no_eviction
                )
                if row_cache_allocated > 0 and full_val_bytes > 0:
                    realized_row_cache_ratio = min(
                        1.0, row_cache_allocated / full_val_bytes
                    )
            storage.ddr = metadata_ddr + row_cache_allocated
            live_bytes = shard_rows * (db_row_bytes + index_bytes)
            storage.ssd = (
                math.ceil(rocksdb_util.SST_FACTOR * live_bytes)
                + resident * db_row_bytes
            )
        return cls(
            resident_rows=resident,
            backing_rows=host,
            local_hbm_for_values=budget,
            storage=storage,
            row_cache_bytes=row_cache_allocated,
            row_cache_ratio=realized_row_cache_ratio,
        )


def _bucket_rounded_rows(rows: int, width: int) -> int:
    """Round a tier to whole native buckets."""
    return (rows + width - 1) // width * width


def _keymap_bytes(
    slots: int,
    width: int,
    score_words: int,
    *,
    value_rows: bool = False,
    ref_counter: bool = False,
) -> int:
    """Count per-slot metadata, bucket sizes, and per-table row counters."""
    slot_bytes = 8 + 1 + 8 * score_words + 8 * value_rows + 4 * ref_counter
    return slots * slot_bytes + 4 * (slots // width) + 16 * value_rows


# Armed by train() when delta dump publishes evicted-key tombstones: that
# dump's pop_evicted_keys drain is the only consumer of the evicted-key
# buffer, so retention is enabled exactly when a consumer exists (an
# unconsumed buffer would grow without bound in GPU memory).
_auto_retain_evicted_keys = False
_warned_missing_evicted_item_mode = False


def set_auto_retain_evicted_keys(enabled: bool) -> None:
    """Toggle RETAIN_KEY eviction recording for dynamicemb tables built later.

    Takes effect at plan/shard time (``build_dynamicemb_constraints``), which
    cannot see the train config, hence this module-level switch.

    Args:
        enabled: Whether new dynamicemb tables should retain evicted keys.
    """
    global _auto_retain_evicted_keys
    _auto_retain_evicted_keys = bool(enabled)


def _arm_evicted_key_retention(demb_opt_kwargs: Dict[str, Any]) -> None:
    """Add evicted_item_mode=RETAIN_KEY to table options when auto-retain is on.

    Older dynamicemb builds have no EvictedItemMode; warn once and keep the
    default DISCARD mode rather than raise, so the default-on tombstone dump
    cannot break existing jobs -- tombstones are then silently missing.

    Args:
        demb_opt_kwargs: Keyword arguments for DynamicEmbTableOptions.
    """
    global _warned_missing_evicted_item_mode
    try:
        from dynamicemb.dynamicemb_config import EvictedItemMode
    except ImportError:
        if not _warned_missing_evicted_item_mode:
            _warned_missing_evicted_item_mode = True
            logger.warning(
                "dynamicemb lacks EvictedItemMode; evicted-key tombstones "
                "will be missing from delta embedding dumps."
            )
        return
    demb_opt_kwargs["evicted_item_mode"] = EvictedItemMode.RETAIN_KEY


def _validate_eval_initializer_for_tombstones(
    dynamicemb_cfg: feature_pb2.DynamicEmbedding, table_name: str
) -> None:
    """Reject non-zero eval initializers when evicted-key tombstones are armed.

    Tombstone dumps publish constant-zero rows for evicted keys, so a
    non-zero eval initializer would make the same missing key resolve to
    different values on the dump consumer and in eval lookups.

    Args:
        dynamicemb_cfg: The feature's dynamic embedding config.
        table_name: Embedding table name, for the error message.

    Raises:
        ValueError: if eval_initializer_args is set and not CONSTANT 0.0.
    """
    if not _auto_retain_evicted_keys:
        return
    if not dynamicemb_cfg.HasField("eval_initializer_args"):
        return
    init_cfg = dynamicemb_cfg.eval_initializer_args
    mode = init_cfg.mode if init_cfg.HasField("mode") else "CONSTANT"
    if mode != "CONSTANT" or init_cfg.value != 0.0:
        raise ValueError(
            f"dynamic embedding table {table_name} sets eval_initializer_args "
            f"(mode={mode}, value={init_cfg.value}), but delta embedding dump "
            "with dump_evicted_tombstones publishes constant-zero tombstones "
            "for evicted keys; leave eval_initializer_args unset or set it "
            "to CONSTANT 0.0."
        )


def _dynamicemb_default_hit_rate(ratio: float) -> float:
    """Estimate deduplicated Zipf (s=1) cache hit rate from a capacity fraction.

    Args:
        ratio: Fraction of table capacity resident in the cache tier(s).

    Returns:
        Estimated hit rate in ``[0, 1]``.
    """
    if ratio <= 0.0:
        return 0.0
    if ratio >= 1.0:
        return 1.0
    return math.log1p(_DYNAMICEMB_ZIPF_SCALE * ratio) / math.log1p(
        _DYNAMICEMB_ZIPF_SCALE
    )


def _get_optimizer_state_dim(tensor: torch.Tensor) -> int:
    """Return the per-row optimizer state width in elements for a table tensor."""
    embedding_dim = tensor.shape[1]
    optimizer_classes = getattr(tensor, "_optimizer_classes", None)
    optimizer_class = optimizer_classes[0] if optimizer_classes else None
    multiplier = _get_optimizer_multipler(optimizer_class, tensor.shape, tensor.dtype)
    return round(embedding_dim * multiplier)


def _get_rocksdb_table_value_bytes(option: ShardingOption) -> int:
    """Return full logical table compact value bytes for a RocksDB option."""
    from tzrec_ext.rocksdb import value_record_bytes

    tensor = option.tensor
    table_rows = tensor.shape[0]
    embedding_dim = tensor.shape[1]
    optimizer_state_dim = _get_optimizer_state_dim(tensor)
    value_record_size = value_record_bytes(
        embedding_dim, optimizer_state_dim, tensor.element_size()
    )
    return table_rows * value_record_size


def _populate_dynamicemb_perf_scales(
    sharding_options: List[ShardingOption],
    constraints: Optional[Dict[str, ParameterConstraints]] = None,
) -> None:
    """Attach lookup scales and fallback RocksDB capacity priors per table.

    1. For every caching DynamicEmb table whose constraint provides a finite
       non-negative ``unique_id_factor``, sets
       ``option.dynamicemb_lookup_scale = min(1.0, unique_id_factor / pooling_factor)``
       so the cache miss path reflects deduplicated backend lookups rather than
       raw pooled indices.
    2. For RocksDB tables with multiple distinct host row cache budgets, when
       any participating table lacks a measured ``unique_id_factor`` (for
       example, default ``pooling_factor = 1.0`` configs), sets
       ``option.rocksdb_capacity_prior = table_value_bytes / weighted_mean_capacity``
       weighted by effective lookup bytes so large tables are not starved by
       uniform default pooling factors. When all participating tables provide
       ``unique_id_factor``, leaves ``rocksdb_capacity_prior`` at its default
       ``1.0``.

    Args:
        sharding_options: Candidate sharding options prior to perf estimation.
        constraints: Optional parameter constraints keyed by FQN or table name.
    """
    caching_options_by_table: Dict[str, List[ShardingOption]] = {}
    for option in sharding_options:
        dynamicemb_options = getattr(option, "dynamicemb_options", None)
        if dynamicemb_options is None or not dynamicemb_options.caching:
            continue
        caching_options_by_table.setdefault(option.fqn, []).append(option)
    if not caching_options_by_table:
        return

    rocksdb_options_by_table: Dict[str, List[ShardingOption]] = {}
    table_pooling_factors: Dict[str, float] = {}
    table_lookup_scales: Dict[str, float] = {}
    all_have_unique_id_factor = True

    for table_fqn, table_options in caching_options_by_table.items():
        first_option = table_options[0]
        constraint = (
            constraints.get(table_fqn) or constraints.get(first_option.name)
            if constraints
            else None
        )
        raw_unique_id_factor = (
            getattr(constraint, "unique_id_factor", None) if constraint else None
        )
        unique_id_factor = (
            float(raw_unique_id_factor)
            if raw_unique_id_factor is not None
            and math.isfinite(raw_unique_id_factor)
            and raw_unique_id_factor >= 0.0
            else None
        )
        pooling_factor = (
            sum(first_option.input_lengths) if first_option.input_lengths else 1.0
        )
        if unique_id_factor is not None:
            lookup_scale = max(
                0.0, min(1.0, unique_id_factor / max(pooling_factor, 1e-6))
            )
            for option in table_options:
                # pyre-ignore [16]
                option.dynamicemb_lookup_scale = lookup_scale
        else:
            lookup_scale = 1.0

        rocksdb_options = [
            option
            for option in table_options
            if rocksdb_util.is_rocksdb_options(option.dynamicemb_options)
        ]
        row_cache_sizes = {
            getattr(getattr(option, "dynamicemb_storage", None), "row_cache_bytes", 0)
            for option in rocksdb_options
        }
        if len(row_cache_sizes) >= 2:
            rocksdb_options_by_table[table_fqn] = rocksdb_options
            table_pooling_factors[table_fqn] = pooling_factor
            table_lookup_scales[table_fqn] = lookup_scale
            if unique_id_factor is None:
                all_have_unique_id_factor = False

    if not rocksdb_options_by_table or all_have_unique_id_factor:
        return

    table_value_bytes: Dict[str, float] = {}
    lookup_bytes_by_table: Dict[str, float] = {}
    for table_fqn, rocksdb_options in rocksdb_options_by_table.items():
        representative = rocksdb_options[0]
        value_bytes = float(_get_rocksdb_table_value_bytes(representative))
        if value_bytes <= 0.0:
            continue
        table_value_bytes[table_fqn] = value_bytes
        element_size = representative.tensor.element_size()
        lookup_bytes_by_table[table_fqn] = (
            max(table_lookup_scales[table_fqn], 1e-6)
            * max(table_pooling_factors[table_fqn], 1e-6)
            * representative.tensor.shape[1]
            * element_size
        )

    total_lookup_bytes = sum(lookup_bytes_by_table.values())
    if total_lookup_bytes <= 0.0:
        return
    weighted_mean_capacity = (
        sum(
            table_value_bytes[table_fqn] * lookup_bytes
            for table_fqn, lookup_bytes in lookup_bytes_by_table.items()
        )
        / total_lookup_bytes
    )
    if weighted_mean_capacity <= 0.0:
        return
    for table_fqn, value_bytes in table_value_bytes.items():
        capacity_prior = value_bytes / weighted_mean_capacity
        for option in rocksdb_options_by_table[table_fqn]:
            # pyre-ignore [16]
            option.rocksdb_capacity_prior = capacity_prior


def _dynamicemb_effective_bandwidth(
    sharding_option: ShardingOption,
    topology: Topology,
) -> float:
    """Estimate DynamicEmb effective bandwidth from additive per-byte tier latencies.

    TorchRec's performance estimator computes latency as ``bytes / device_bw``.
    Because per-byte latencies (``1 / bw_k``) are additive across storage tiers
    whereas bandwidths are not, this model accumulates weighted reciprocal
    bandwidths ``inverse_bandwidth = sum(c_k / bw_k)`` and inverts the sum to
    ``1 / inverse_bandwidth`` (a weighted harmonic combination of tier
    bandwidths) so slow PCIe/SSD bottlenecks are not masked by HBM bandwidth
    under an arithmetic average.

    DynamicEmb hash lookups achieve roughly ``hbm_mem_bw / 3`` effective HBM
    bandwidth. Non-caching placements use ``1 / effective_hbm_bw`` for HBM-only
    (``gpu_cache_ratio >= 1``), ``1 / pcie_bw`` for host-only
    (``gpu_cache_ratio <= 0``), and a fixed dual-tier overhead
    ``3 / effective_hbm_bw + (1 - gpu_cache_ratio) / pcie_bw`` for HYBRID.

    CACHING placements combine an unscaled ``2.5 / effective_hbm_bw`` GPU cache
    cost with miss-path latency scaled by ``dynamicemb_lookup_scale`` (default
    ``1.0``, batch deduplication ratio
    ``min(1, unique_id_factor / pooling_factor)``). GPU miss rates come from
    ``cache_params.stats.expected_miss_rate`` when available, otherwise from
    the deduplicated Zipf curve. For RocksDB-backed candidates with a
    write-back host row cache, misses covered by
    ``gpu_cache_ratio + row_cache_ratio`` pay host-link latency at
    ``0.5 * pcie_bw`` for both read and writeback (absorbing updates in host
    memory), while remaining lookups ``ssd_lookup_fraction`` pay
    ``topology.ssd_mem_bw`` for read, writeback, and extra LSM compaction
    write amplification
    ``_ROCKSDB_COMPACTION_WRITE_AMP_FACTOR * capacity_prior * lookup_scale *
    ssd_lookup_fraction / ssd_bw`` (``capacity_prior`` defaults to ``1.0``).
    Scaling by ``10 / 3`` keeps HBM-only at ``hbm_mem_bw / 10`` to match
    TorchRec's fused kernel convention.

    Args:
        sharding_option: Candidate carrying DynamicEmb options and cache stats.
        topology: Hardware bandwidths used by the performance estimator.

    Returns:
        Effective bandwidth for the candidate's shard contexts.
    """
    dynamicemb_options = sharding_option.dynamicemb_options
    cache_params = sharding_option.cache_params
    cache_load_factor = sharding_option.cache_load_factor
    cache_stats = cache_params.stats if cache_params is not None else None
    gpu_cache_ratio = max(
        0.0,
        min(1.0, float(cache_load_factor) if cache_load_factor is not None else 0.0),
    )
    effective_hbm_bw = topology.hbm_mem_bw / _DYNAMICEMB_HBM_BW_DIVISOR
    pcie_bw = topology.hbm_to_ddr_mem_bw
    ssd_bw = topology.ssd_mem_bw
    bandwidth_scale_divisor = 10.0 / _DYNAMICEMB_HBM_BW_DIVISOR
    table_storage = getattr(sharding_option, "dynamicemb_storage", None)

    if not dynamicemb_options.caching:
        if gpu_cache_ratio >= 1.0:
            inverse_bandwidth = 1.0 / effective_hbm_bw
        elif gpu_cache_ratio <= 0.0:
            inverse_bandwidth = 1.0 / pcie_bw
        else:
            inverse_bandwidth = (
                3.0 / effective_hbm_bw + (1.0 - gpu_cache_ratio) / pcie_bw
            )
        return (1.0 / inverse_bandwidth) / bandwidth_scale_divisor

    if cache_stats is not None:
        gpu_miss_rate = max(
            0.0, min(1.0, float(cache_stats.expected_miss_rate(gpu_cache_ratio)))
        )
    else:
        gpu_miss_rate = 1.0 - _dynamicemb_default_hit_rate(gpu_cache_ratio)
    lookup_scale = max(
        0.0, min(1.0, float(getattr(sharding_option, "dynamicemb_lookup_scale", 1.0)))
    )

    if rocksdb_util.is_rocksdb_options(dynamicemb_options):
        row_cache_ratio = (
            table_storage.row_cache_ratio if table_storage is not None else 0.0
        )
        if row_cache_ratio > 0.0:
            combined_cache_ratio = min(1.0, gpu_cache_ratio + row_cache_ratio)
            if cache_stats is not None:
                ssd_lookup_fraction = max(
                    0.0,
                    min(
                        gpu_miss_rate,
                        float(cache_stats.expected_miss_rate(combined_cache_ratio)),
                    ),
                )
            else:
                ssd_lookup_fraction = max(
                    0.0,
                    min(
                        gpu_miss_rate,
                        1.0 - _dynamicemb_default_hit_rate(combined_cache_ratio),
                    ),
                )
            row_cache_hit_fraction = max(0.0, gpu_miss_rate - ssd_lookup_fraction)
        else:
            row_cache_hit_fraction = 0.0
            ssd_lookup_fraction = gpu_miss_rate
        hbm_cost = 2.5 / effective_hbm_bw
        read_cost = lookup_scale * (
            row_cache_hit_fraction / (0.5 * pcie_bw) + ssd_lookup_fraction / ssd_bw
        )
        writeback_cost = read_cost
        capacity_prior = float(getattr(sharding_option, "rocksdb_capacity_prior", 1.0))
        compaction_cost = (
            _ROCKSDB_COMPACTION_WRITE_AMP_FACTOR
            * capacity_prior
            * lookup_scale
            * ssd_lookup_fraction
            / ssd_bw
        )
        inverse_bandwidth = hbm_cost + read_cost + writeback_cost + compaction_cost
    else:
        inverse_bandwidth = (
            2.5 / effective_hbm_bw + 2.0 * lookup_scale * gpu_miss_rate / pcie_bw
        )

    return (1.0 / inverse_bandwidth) / bandwidth_scale_divisor


def _log_dynamicemb_table_plan(
    *,
    fqn: str,
    cache_load_factor: float,
    caching: bool,
    hbm_bytes: int,
    ddr_bytes: int,
    row_cache_bytes: int = 0,
) -> None:
    """Per-table mode log on rank 0.

    Report the candidate's caching mode, allocated HBM share and per-shard
    memory estimates. A cache_load_factor of 1.0 means this table is fully
    funded. The runtime selects HBM_ONLY only if the entire fused group fits
    in HBM, so report the planner's DDR estimate even for a fully funded table.
    """
    if int(os.environ.get("RANK", 0)) != 0:
        return
    hbm_gib = hbm_bytes / (1 << 30)
    dram_gib = ddr_bytes / (1 << 30)
    row_cache_suffix = (
        f" row_cache={row_cache_bytes / (1 << 30):.3f}GiB"
        if row_cache_bytes > 0
        else ""
    )
    logger.info(
        f"[dynamicemb plan] {fqn}: mode={'CACHING' if caching else 'NON_CACHING'} "
        f"cache_load_factor={cache_load_factor:.4g} "
        f"local_hbm={hbm_gib:.3f}GiB "
        f"local_dram={dram_gib:.3f}GiB"
        f"{row_cache_suffix}"
    )


def get_dynamicemb_modules(model: torch.nn.Module) -> List[torch.nn.Module]:
    """Return all DynamicEmb modules in the model.

    Returns an empty list if DynamicEmb is unavailable or the model has no
    DynamicEmb modules.
    """
    if not has_dynamicemb:
        return []

    from dynamicemb.dump_load import get_dynamic_emb_module

    return get_dynamic_emb_module(model)


@contextmanager
def skip_dynamicemb_flush(modules: Iterable[torch.nn.Module]) -> Iterator[None]:
    """Temporarily skip cache writeback on the selected DynamicEmb instances.

    Calls to ``flush()`` on these instances are no-ops in every thread until
    the scope exits. The caller must prevent concurrent operations that need
    writeback, including dumps and checkpoint saves that call ``flush()`` indirectly.

    Args:
        modules: DynamicEmb instances whose cache writeback can be skipped.
    """
    with ExitStack() as stack:
        for module in modules:
            stack.enter_context(patch.object(module, "flush", new=lambda: None))
        yield


@torch.no_grad()
def lookup_embeddings_for_publish(
    module: torch.nn.Module, keys: torch.Tensor, table_id: int
) -> tuple[List[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Read embeddings for publication without changing scores or table contents.

    Call on the training stream after embedding updates and before further cache
    mutations. Cache hits take priority, and RocksDB reads overlap cache copies.

    Args:
        module: DynamicEmb module that owns the table.
        keys: Unique IDs on the module's CUDA device.
        table_id: Index of the table in ``module.table_names``.

    Returns:
        Per-tier (keys, embeddings) chunks and keys missing from all tiers.
        All returned tensors are on CPU, ready to read, and backed by freshly
        allocated per-call storage (both GPU ``.to("cpu")`` copies and
        ``RocksDBStorage.find`` outputs are owned per call and never reused by
        subsequent lookups).
    """
    from dynamicemb.key_value_table import (
        DynamicEmbStorage,
        HybridStorage,
    )
    from dynamicemb.state.key_index_ops import _find_keys
    from dynamicemb.types import CopyMode

    cache, storage = module.cache, module.tables
    states = [cache._state] if cache is not None else []
    external = not isinstance(storage, (DynamicEmbStorage, HybridStorage))
    if isinstance(storage, DynamicEmbStorage):
        states.append(storage._state)
    elif isinstance(storage, HybridStorage):
        states.extend((storage._hbm, storage._host))
    else:
        from tzrec_ext.rocksdb.storage import RocksDBStorage

        if not isinstance(storage, RocksDBStorage):
            raise TypeError(f"No read-only delta lookup for {type(storage).__name__}")

    dim = storage.embedding_dim(table_id)
    hit_chunks = []
    missing_cpu = None
    cache_copy_done = None
    for state in states:
        tids = torch.full_like(keys, table_id, dtype=torch.int64)
        nmiss, missing_keys, _, _, _, hits, _, rows = _find_keys(
            state, keys, tids, const_lookup=True
        )
        if external:
            missing_cpu = missing_keys.cpu()
        if nmiss < keys.numel():
            block = state.buffers.load_to_padded(rows, tids, CopyMode.EMBEDDING)
            tier_keys = keys[hits] if nmiss else keys
            tier_values = block[hits, :dim] if nmiss else block[:, :dim]
            hit_chunks.append(
                (
                    tier_keys.to(device="cpu", non_blocking=external),
                    tier_values.to(device="cpu", non_blocking=external),
                )
            )
            if external:
                cache_copy_done = torch.cuda.Event()
                cache_copy_done.record()
        keys = missing_keys
        if not nmiss:
            break

    if missing_cpu is None:
        missing_cpu = keys.cpu()
    if external and missing_cpu.numel():
        tids = torch.full_like(missing_cpu, table_id, dtype=torch.int64)
        nmiss, _, _, _, _, hits, _, block = storage.find(
            missing_cpu, tids, CopyMode.EMBEDDING
        )
        if nmiss < missing_cpu.numel():
            if nmiss:
                hit_rows = torch.nonzero(hits).flatten()
                hit_chunks.append(
                    (
                        missing_cpu.index_select(0, hit_rows),
                        block[:, :dim].index_select(0, hit_rows),
                    )
                )
            else:
                hit_chunks.append((missing_cpu, block[:, :dim]))
        missing_cpu = missing_cpu[~hits]
    if cache_copy_done is not None:
        cache_copy_done.synchronize()
    return hit_chunks, missing_cpu


def _get_optimizer_multipler(
    optimizer_class: Optional[Type[torch.optim.Optimizer]],
    shape: torch.Size,
    dtype: torch.dtype,
) -> float:
    """Optimizer state size per embedding element in DynamicEmb's value layout.

    torchrec's table maps any class it does not know to 1 and counts row-wise
    Adagrad as a single element per row. DynamicEmb reserves a 16-byte state slot
    per row for row-wise Adagrad, and FTRL keeps a linear and an accumulator term
    per element, so its state is twice the embedding width.

    Args:
        optimizer_class (type, optional): in-backward optimizer class of the
            table, None when the table is not trained.
        shape (torch.Size): unsharded table shape, used by row-wise optimizers.
        dtype (torch.dtype): embedding dtype, which DynamicEmb also stores
            optimizer state in.

    Returns:
        the multiplier applied to the embedding width.
    """
    if optimizer_class is FTRL:
        return 2.0
    if optimizer_class is trec_optim.RowWiseAdagrad:
        return 16 / (shape[-1] * dtype.itemsize)
    return shard_estimators._get_optimizer_multipler(optimizer_class, shape)


has_dynamicemb = False
try:
    import dynamicemb
    from dynamicemb import (
        DynamicEmbInitializerArgs,
        DynamicEmbInitializerMode,
        DynamicEmbOptimType,
        DynamicEmbScoreStrategy,
        FrequencyAdmissionStrategy,
        KVCounter,
        ProbabilisticAdmissionStrategy,
        align_to_table_size,
    )
    from dynamicemb.dynamicemb_config import (
        DEFAULT_BUCKET_CAPACITY,
        _budget_capacity,
        _sharded_table_bucket_layout,
    )
    from dynamicemb.planner import (
        DynamicEmbParameterConstraints,
        DynamicEmbParameterSharding,
    )
    from dynamicemb.score.spec import get_score_policy, score_policy_num_scores
    from dynamicemb.score.strategy import has_no_eviction
    from dynamicemb.shard import (
        DynamicEmbeddingBagCollectionSharder,
        DynamicEmbeddingCollectionSharder,
    )
    from dynamicemb.types import BUCKET_ALIGNMENT

    @dataclasses.dataclass
    class TZRecDynamicEmbParameterSharding(DynamicEmbParameterSharding):
        """DynamicEmbParameterSharding carrying the Adagrad accumulator init value.

        The value is not a DynamicEmbTableOptions field, and FBGEMM TBE rejects it as
        a kwarg, so it can only reach BatchedDynamicEmbeddingTables as a per-table
        fused param of the customized kernel.
        """

        initial_accumulator_value: float = 0.0
        ftrl_fused_params: Dict[str, Any] = dataclasses.field(default_factory=dict)

        def get_additional_fused_params(self) -> Dict[str, Any]:
            """Extra fused params of the customized kernel."""
            params = super().get_additional_fused_params()
            # torchrec hashes fused params to group tables, so flatten the dict.
            params.pop("ftrl_fused_params", None)
            params["initial_accumulator_value"] = self.initial_accumulator_value
            params.update(self.ftrl_fused_params)
            opts = self.dynamicemb_options
            # DynamicEmbStorage enables row indirection group-wide when any member
            # can grow; isolate growable evicting tables so fixed peers keep
            # direct slot indexing. TorchRec strips _batch_key after grouping.
            if (
                opts is not None
                and not has_no_eviction(opts.score_strategy)
                and opts.init_capacity is not None
                and opts.init_capacity != opts.max_capacity
            ):
                params["_batch_key"] = "growable"
            return params

    def _dynamicemb_ftrl_fused_params(
        optimizer_class: Optional[Type[torch.optim.Optimizer]],
        optimizer_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Fused params turning torchrec's fused FTRL into dynamicemb's.

        torchrec maps its FTRL class to FBGEMM's ``EmbOptimType.FTRL``, which
        dynamicemb tables reject, and passes the hyperparameters under the TBE
        kwarg names; these per-table params override both.

        Args:
            optimizer_class (type, optional): in-backward optimizer class of the
                table, None when the table is not trained.
            optimizer_kwargs (dict): in-backward optimizer kwargs of the table.

        Returns:
            the overriding fused params, empty unless the table uses FBGEMM FTRL.
        """
        # pyrefly: ignore[missing-attribute]  # only in the TorchEasyRec torchrec build
        if not has_fbgemm_ftrl() or optimizer_class is not trec_optim.FTRL:
            return {}
        return {
            "optimizer": DynamicEmbOptimType.FTRL,
            "learning_rate_power": optimizer_kwargs["ftrl_learning_rate_power"],
            "l1_reg": optimizer_kwargs["ftrl_l1_reg"],
            "l2_reg": optimizer_kwargs["ftrl_l2_reg"],
        }

    has_dynamicemb = True
except Exception:
    pass


def _build_dynamicemb_initializer(
    init_cfg: Optional[feature_pb2.DynamicEmbInitializerArgs],
    num_embeddings: int,
    embedding_dim: int,
    is_eval: bool = False,
) -> "DynamicEmbInitializerArgs":
    """Build initializer for Dynamic Embedding."""
    if init_cfg is None:
        if is_eval:
            return DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.CONSTANT)
        else:
            # compatible with torchrec init
            return DynamicEmbInitializerArgs(
                mode=DynamicEmbInitializerMode.UNIFORM,
                lower=-1 / math.sqrt(num_embeddings),
                upper=1 / math.sqrt(num_embeddings),
            )
    init_kwargs = {}
    if init_cfg.HasField("mode"):
        mode = init_cfg.mode
    elif is_eval:
        mode = "CONSTANT"
    else:
        mode = "UNIFORM"
    if mode in DynamicEmbInitializerMode.__members__.keys():
        init_kwargs["mode"] = DynamicEmbInitializerMode[mode]
    else:
        raise ValueError(
            "DynamicEmb init mode support: "
            f"{DynamicEmbInitializerMode.__members__.keys}, but got {mode}."
        )

    if mode in ["NORMAL", "TRUNCATED_NORMAL"]:
        init_kwargs["mean"] = init_cfg.mean
        init_kwargs["std_dev"] = (
            init_cfg.std_dev
            if init_cfg.HasField("std_dev")
            else 1 / math.sqrt(embedding_dim)
        )
    elif mode == "UNIFORM":
        # compatible with torchrec init
        init_kwargs["lower"] = (
            init_cfg.lower
            if init_cfg.HasField("lower")
            else -1 / math.sqrt(num_embeddings)
        )
        init_kwargs["upper"] = (
            init_cfg.upper
            if init_cfg.HasField("upper")
            else 1 / math.sqrt(num_embeddings)
        )
    elif mode == "CONSTANT":
        init_kwargs["value"] = init_cfg.value
    return DynamicEmbInitializerArgs(**init_kwargs)


def build_dynamicemb_constraints(
    dynamicemb_cfg: feature_pb2.DynamicEmbedding, emb_config: BaseEmbeddingConfig
) -> ParameterConstraints:
    """Build row-wise constraints with matching tensor and table capacities.

    Normalize the shared table config before EBC/EC materializes its tensor.
    Initializer and admission defaults continue to use the configured row count.
    """
    if not has_dynamicemb:
        raise RuntimeError(
            "dynamicemb is not installed; required by features with "
            "`dynamicemb { }` set."
        )
    _validate_eval_initializer_for_tombstones(dynamicemb_cfg, emb_config.name)
    embedding_dim = emb_config.embedding_dim
    num_embeddings = emb_config.num_embeddings
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    bucket_capacity = (
        dynamicemb_cfg.bucket_capacity
        if dynamicemb_cfg.HasField("bucket_capacity")
        else DEFAULT_BUCKET_CAPACITY
    )
    num_buckets, bucket_capacity = _sharded_table_bucket_layout(
        emb_config, world_size, bucket_capacity
    )
    local_rows = num_buckets * bucket_capacity
    emb_config.num_embeddings = local_rows * world_size

    score_strategy = None
    if dynamicemb_cfg.score_strategy in DynamicEmbScoreStrategy.__members__.keys():
        score_strategy = DynamicEmbScoreStrategy[dynamicemb_cfg.score_strategy]
    else:
        raise ValueError(
            f"DynamicEmbScoreStrategy support: "
            f"{DynamicEmbScoreStrategy.__members__.keys()}, "
            f"but got {dynamicemb_cfg.score_strategy}."
        )

    init_capacity = None
    if dynamicemb_cfg.HasField("init_capacity_per_rank"):
        init_capacity = min(
            align_to_table_size(dynamicemb_cfg.init_capacity_per_rank, bucket_capacity),
            local_rows,
        )

    admit_strategy = None
    admission_strategy_type = dynamicemb_cfg.WhichOneof("admission_strategy")
    if admission_strategy_type is not None:
        admission_strategy_cfg = getattr(dynamicemb_cfg, admission_strategy_type)
        non_admitted_initializer_args = _build_dynamicemb_initializer(
            admission_strategy_cfg.initializer_args,
            num_embeddings,
            embedding_dim,
            is_eval=True,
        )
        if admission_strategy_type == "frequency_admission_strategy":
            counter_capacity = (
                admission_strategy_cfg.counter_capacity
                if admission_strategy_cfg.HasField("counter_capacity")
                else num_embeddings
            )
            admit_strategy = FrequencyAdmissionStrategy(
                threshold=admission_strategy_cfg.threshold,
                counter=KVCounter(
                    capacity=align_to_table_size(int(counter_capacity / world_size)),
                    bucket_capacity=admission_strategy_cfg.counter_bucket_capacity,
                ),
                initializer_args=non_admitted_initializer_args,
            )
        elif admission_strategy_type == "probabilistic_admission_strategy":
            admit_strategy = ProbabilisticAdmissionStrategy(
                probability=admission_strategy_cfg.probability,
                initializer_args=non_admitted_initializer_args,
            )
        else:
            raise ValueError(f"Unknown AdmissionStrategy: {admission_strategy_type}")

    demb_opt_kwargs = {"bucket_capacity": bucket_capacity}
    if _auto_retain_evicted_keys:
        _arm_evicted_key_retention(demb_opt_kwargs)

    dynamicemb_options = dynamicemb.DynamicEmbTableOptions(
        max_capacity=local_rows,
        init_capacity=init_capacity,
        # TODO: convert eb_config.init_fn to dynamicemb initializer
        initializer_args=_build_dynamicemb_initializer(
            dynamicemb_cfg.initializer_args, num_embeddings, embedding_dim
        ),
        eval_initializer_args=_build_dynamicemb_initializer(
            dynamicemb_cfg.eval_initializer_args,
            num_embeddings,
            embedding_dim,
            is_eval=True,
        ),
        score_strategy=score_strategy,
        admit_strategy=admit_strategy,
        **demb_opt_kwargs,
    )

    constraints_kwargs = {}
    if dynamicemb_cfg.HasField("cache_load_factor"):
        # for ShardingPlan estimator hdm storage
        load_factor = dynamicemb_cfg.cache_load_factor
        if not math.isfinite(load_factor) or not 0.0 <= load_factor <= 1.0:
            raise ValueError(
                f"dynamicemb table {emb_config.name} sets cache_load_factor="
                f"{load_factor}; it must be a finite ratio in [0, 1]."
            )
        constraints_kwargs["cache_params"] = CacheParams(load_factor=load_factor)

    constraints = DynamicEmbParameterConstraints(
        use_dynamicemb=True,
        sharding_types=[ShardingType.ROW_WISE.value],
        compute_kernels=[EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value],
        dynamicemb_options=dynamicemb_options,
        **constraints_kwargs,
    )
    return constraints


if has_dynamicemb:
    enumerators.GUARDED_COMPUTE_KERNELS.add(EmbeddingComputeKernel.CUSTOMIZED_KERNEL)

    def _ebc_compute_kernels(
        self,  # pyre-ignore [2]
        sharding_type: str,
        compute_device_type: str,
    ) -> List[str]:
        # pyre-ignore [16]
        compute_kernels = super(
            DynamicEmbeddingBagCollectionSharder, self
        ).compute_kernels(sharding_type, compute_device_type)
        if compute_device_type == "cuda":
            compute_kernels += [EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value]
        return compute_kernels

    def _ec_compute_kernels(
        self,  # pyre-ignore [2]
        sharding_type: str,
        compute_device_type: str,
    ) -> List[str]:
        # pyre-ignore [16]
        compute_kernels = super(
            DynamicEmbeddingCollectionSharder, self
        ).compute_kernels(sharding_type, compute_device_type)
        if compute_device_type == "cuda":
            compute_kernels += [EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value]
        return compute_kernels

    # pyrefly: ignore[unbound-name]
    DynamicEmbeddingBagCollectionSharder.compute_kernels = _ebc_compute_kernels
    # pyrefly: ignore[unbound-name]
    DynamicEmbeddingCollectionSharder.compute_kernels = _ec_compute_kernels

    def _to_sharding_plan(
        sharding_options: List[ShardingOption],
        topology: Topology,
    ) -> ShardingPlan:
        compute_device = topology.compute_device
        local_size = topology.local_world_size
        world_size = topology.world_size
        plan = {}
        for sharding_option in sharding_options:
            shards = sharding_option.shards
            sharding_type = sharding_option.sharding_type

            module_plan = plan.get(sharding_option.path, EmbeddingModuleShardingPlan())

            sharding_spec = (
                None
                if sharding_type == ShardingType.DATA_PARALLEL.value
                else EnumerableShardingSpec(
                    [
                        ShardMetadata(
                            shard_sizes=shard.size,
                            shard_offsets=shard.offset,
                            placement=placement(
                                compute_device, cast(int, shard.rank), local_size
                            ),
                        )
                        for shard in shards
                    ]
                )
            )

            if (
                hasattr(sharding_option, "use_dynamicemb")
                # pyre-ignore [16]
                and sharding_option.use_dynamicemb
            ):
                # only support row-wise now
                # pyre-ignore [16]
                dynamicemb_options = sharding_option.dynamicemb_options

                tensor = sharding_option.tensor
                optimizer_class = getattr(tensor, "_optimizer_classes", [None])[0]
                optimizer_kwargs = getattr(tensor, "_optimizer_kwargs", [{}])[0]
                dynamicemb_options.training = optimizer_class is not None
                dynamicemb_options.local_hbm_for_values = (
                    sharding_option.dynamicemb_storage.local_hbm_for_values
                )
                # Fill in per-shard fields that used to be populated by
                # dynamicemb's internal ``_get_dynamicemb_options_per_table``.
                # After the fused-storage refactor (NVIDIA recsys-examples
                # PR #343) that upstream function became a pass-through
                # validator, so the caller must set ``dim``, ``max_capacity``
                # (per-shard row count) and ``embedding_dtype`` directly.
                dynamicemb_options.dim = shards[0].size[1]
                dynamicemb_options.max_capacity = shards[0].size[0]
                if dynamicemb_options.embedding_dtype is None:
                    dynamicemb_options.embedding_dtype = tensor.dtype
                if dynamicemb_options.index_type is None:
                    dynamicemb_options.index_type = torch.int64

                module_plan[sharding_option.name] = TZRecDynamicEmbParameterSharding(
                    sharding_spec=sharding_spec,
                    sharding_type=ShardingType.ROW_WISE.value,
                    ranks=[i for i in range(world_size)],
                    compute_kernel=EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value,
                    dynamicemb_options=dynamicemb_options,
                    initial_accumulator_value=sparse_init_accumulator_value(),
                    ftrl_fused_params=_dynamicemb_ftrl_fused_params(
                        optimizer_class, optimizer_kwargs
                    ),
                )
                _log_dynamicemb_table_plan(
                    fqn=f"{sharding_option.path}.{sharding_option.name}",
                    cache_load_factor=float(sharding_option.cache_load_factor),
                    caching=bool(dynamicemb_options.caching),
                    hbm_bytes=int(shards[0].storage.hbm),
                    ddr_bytes=int(shards[0].storage.ddr),
                    row_cache_bytes=int(
                        getattr(
                            getattr(dynamicemb_options, "external_storage", None),
                            "row_cache_bytes",
                            0,
                        )
                    ),
                )
            else:
                # A data_parallel table is replicated and updated by the dense
                # optimizer, so the sparse optimizer never reaches it.
                if (
                    getattr(sharding_option.tensor, "_optimizer_classes", [None])[0]
                    is FTRL
                    and sharding_type != ShardingType.DATA_PARALLEL.value
                ):
                    raise ValueError(
                        "sparse ftrl_optimizer only supports dynamicemb embedding "
                        "tables, but table["
                        f"{sharding_option.path}.{sharding_option.name}] is planned "
                        f"with sharding_type[{sharding_type}] and "
                        f"compute_kernel[{sharding_option.compute_kernel}]. "
                        "The installed fbgemm-gpu has no FTRL embedding kernel: "
                        "install the TorchEasyRec fbgemm-gpu and torchrec wheels, "
                        "set `dynamicemb { }` on every sparse feature, or use "
                        "another sparse optimizer."
                    )
                module_plan[sharding_option.name] = ParameterSharding(
                    sharding_spec=sharding_spec,
                    sharding_type=sharding_type,
                    compute_kernel=sharding_option.compute_kernel,
                    ranks=[cast(int, shard.rank) for shard in shards],
                    cache_params=sharding_option.cache_params,
                    enforce_hbm=sharding_option.enforce_hbm,
                    stochastic_rounding=sharding_option.stochastic_rounding,
                    bounds_check_mode=sharding_option.bounds_check_mode,
                    output_dtype=sharding_option.output_dtype,
                    key_value_params=sharding_option.key_value_params,
                )
            plan[sharding_option.path] = module_plan
        return ShardingPlan(plan)

    # pyre-ignore [9]
    planners.to_sharding_plan = _to_sharding_plan

    _orig_build_shard_perf_contexts = (
        ShardPerfContext.build_shard_perf_contexts.__func__
    )

    def _dynamicemb_aware_build_shard_perf_contexts(
        cls,  # pyre-ignore [2]
        config,  # pyre-ignore [2]
        shard_sizes,  # pyre-ignore [2]
        sharding_option,  # pyre-ignore [2]
        topology,  # pyre-ignore [2]
        constraints,  # pyre-ignore [2]
        *args,  # pyre-ignore [2]
        **kwargs,  # pyre-ignore [2]
    ):
        """Estimate performance from allocated residency without changing the budget."""
        dynamicemb_options = getattr(sharding_option, "dynamicemb_options", None)
        if dynamicemb_options is not None:
            config = copy.copy(config)
            config.kernel_device_bandwidths = {
                **config.kernel_device_bandwidths,
                (
                    topology.compute_device.lower(),
                    sharding_option.compute_kernel.lower(),
                ): _dynamicemb_effective_bandwidth(sharding_option, topology),
            }
        return _orig_build_shard_perf_contexts(
            cls,
            config,
            shard_sizes,
            sharding_option,
            topology,
            constraints,
            *args,
            **kwargs,
        )

    # pyre-ignore [9]
    ShardPerfContext.build_shard_perf_contexts = classmethod(
        _dynamicemb_aware_build_shard_perf_contexts
    )

    def dynamicemb_calculate_shard_storages(
        sharder_data: SharderData,
        sharding_type: str,
        tensor: torch.Tensor,
        compute_device: str,
        compute_kernel: str,
        shard_sizes: List[List[int]],
        batch_sizes: List[int],
        world_size: int,
        local_world_size: int,
        input_lengths: List[float],
        num_poolings: List[float],
        dynamicemb_storage: DynamicEmbTableStorage,
        dynamicemb_options: dynamicemb.DynamicEmbTableOptions,
        is_pooled: bool,
        input_data_type_size: float,
        output_data_type_size: float,
        pipeline_type: PipelineType = PipelineType.NONE,
        count_ephemeral_storage_cost: bool = False,
        is_inference: bool = False,
        multipass_prefetch_max_pass: Optional[int] = None,
    ) -> List[Storage]:
        """Calculates estimated storage sizes.

        for each sharded tensor, comprised of input, output, tensor, gradient,
        and optimizer sizes.

        Args:
            sharder_data (SharderData): precomputed sharder data (unused; kept for
                signature parity with the upstream storage estimator).
            sharding_type (str): provided ShardingType value.
            tensor (torch.Tensor): tensor to be sharded.
            compute_device (str): compute device to be used.
            compute_kernel (str): compute kernel to be used.
            shard_sizes (List[List[int]]): list of dimensions of each sharded tensor.
            batch_sizes (List[int]): batch size for each input feature.
            world_size (int): total number of devices in topology.
            local_world_size (int): total number of devices in host group topology.
            input_lengths (List[float]): average input lengths synonymous with pooling
                factors.
            num_poolings (List[float]): average number of poolings per sample
                (typically 1.0).
            is_pooled (bool): True if embedding output is pooled (ie. `EmbeddingBag`),
                False if unpooled/sequential (ie. `Embedding`).
            input_data_type_size (int): number of bytes of input data type.
            output_data_type_size (int): number of bytes of output data type.
            pipeline_type: PipelineType: pipeline type if for training.
            count_ephemeral_storage_cost (bool): count ephemeral storage cost
            is_inference: bool, whether the model is for inference.
            multipass_prefetch_max_pass (int): multipass prefetch max_pass
            dynamicemb_options (DynamicEmbTableOptions): dynamic embedding options.
            dynamicemb_storage (DynamicEmbTableStorage): capacities and table
                storage costs shared by all row-wise shards of this candidate.

        Returns:
            List[Storage]: storage object for each device in topology.
        """
        # storage estimator for dynamicemb
        assert compute_kernel == EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value
        assert compute_device == "cuda"

        input_sizes, output_sizes = shard_estimators._calculate_shard_io_sizes(
            sharding_type=sharding_type,
            batch_sizes=batch_sizes,
            world_size=world_size,
            local_world_size=local_world_size,
            input_lengths=input_lengths,
            emb_dim=tensor.shape[1],
            shard_sizes=shard_sizes,
            input_data_type_size=input_data_type_size,
            output_data_type_size=output_data_type_size,
            num_poolings=num_poolings,
            is_pooled=is_pooled,
        )

        # The counter belongs to the strategy that counts with it; a
        # probabilistic admitter keeps no state, so it costs nothing.
        counter_hbm_specific_size = 0
        if isinstance(dynamicemb_options.admit_strategy, FrequencyAdmissionStrategy):
            counter = dynamicemb_options.admit_strategy.counter
            width = _bucket_rounded_rows(counter.bucket_capacity, BUCKET_ALIGNMENT)
            slots = _bucket_rounded_rows(counter.capacity, width)
            counter_hbm_specific_size = _keymap_bytes(
                slots, width, score_words=1, ref_counter=True
            )

        table_storage = dynamicemb_storage.storage
        return [
            Storage(
                hbm=table_storage.hbm
                + counter_hbm_specific_size
                + shard_estimators.calculate_pipeline_io_cost(
                    input_size=input_size,
                    output_size=output_size,
                    prefetch_size=0,
                    pipeline_type=pipeline_type,
                    multipass_prefetch_max_pass=multipass_prefetch_max_pass,
                    count_ephemeral_storage_cost=count_ephemeral_storage_cost,
                    is_inference=is_inference,
                ),
                ddr=table_storage.ddr,
                ssd=table_storage.ssd,
            )
            for input_size, output_size in zip(input_sizes, output_sizes)
        ]

    from torchrec.sparse import jagged_tensor_validator as _jtv

    _orig_validate_feature_range = _jtv._validate_feature_range

    def _validate_feature_range_with_dynamicemb(kjt, configs):
        """Skip range check for dynamicemb features.

        DynamicEmb uses hash tables that accept arbitrary uint64 keys.
        max_capacity is a storage limit, not a valid key range.
        """
        filtered_configs = [
            c for c in configs if not getattr(c, "use_dynamicemb", False)
        ]
        if not filtered_configs:
            return True
        return _orig_validate_feature_range(kjt, filtered_configs)

    _jtv._validate_feature_range = _validate_feature_range_with_dynamicemb
