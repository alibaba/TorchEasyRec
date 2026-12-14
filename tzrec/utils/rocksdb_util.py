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

"""TorchEasyRec lifecycle of dynamicemb tables offloaded to RocksDB.

Working databases live under ``rocksdb_config.root_dir``::

    <run_id>/rank_<r>/<mode>-<ms>-<pid>/

``run_id`` is derived from the model_dir, so restarts of one job share it and
different jobs never collide; ``rank_<r>`` separates ranks on a shared disk and
``<mode>-<ms>-<pid>`` concurrent processes. The working DB is never a
checkpoint: saves write RocksDB tables through ``DynamicEmbDump`` into the
checkpoint's ``dynamicemb/`` files like every other dynamicemb table, and a
restore always imports them into a fresh working DB.

Startup leaves existing working directories untouched. Closing a runtime
removes its own working directory; leftovers from abrupt termination require
manual cleanup.

Planning-time capacities come from ``resource_util`` as homogeneous per-rank
shares. MILP pools DDR and SSD shares within each physical node; the disk
sharing scope is set by ``shared_across_nodes``. This module keeps the shared
backend reservation, charged whenever RocksDB is configured, and the runtime
lifecycle.
"""

import dataclasses
import hashlib
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
    cast,
)

from torch import distributed as dist
from torch import nn

from tzrec.protos import train_pb2
from tzrec.utils.logging_util import logger

if TYPE_CHECKING:
    from dynamicemb import DynamicEmbTableOptions
    from torchrec.distributed.planner.types import ShardingOption
    from tzrec_ext.rocksdb import BackendConfig, IOPhase

ROCKSDB_SUPPORTED_SCORE_STRATEGIES = frozenset(("STEP", "TIMESTAMP", "LFU"))

# Pinned staging budget for one storage chunk.
STAGING_BUFFER_BYTES = 256 << 20

# Empirical SSD allowance for SST overhead and restore spill, not a peak bound.
SST_FACTOR = 1.1
# Shared free-space margin for transient growth, including rows awaiting eviction.
SSD_RESERVE_BYTES = 16 << 30


def backend_config(
    local_world_size: int,
    *,
    import_budget_bytes: int,
    metadata_bytes_per_rank: int = 0,
    config: Optional[train_pb2.RocksDBConfig] = None,
) -> "BackendConfig":
    """Build the common backend configuration for planning.

    Threads follow the CPUs one rank may use. Block-cache and import budgets
    depend on whether the planner has selected the tables. When the shared
    block cache is non-empty, its high-priority pool ratio is sized to the
    planned metadata share and clamped to ``[0.5, 0.9]``.

    Args:
        local_world_size: Number of ranks sharing the host's CPUs.
        import_budget_bytes: Temporary host-memory budget for checkpoint import.
        metadata_bytes_per_rank: Estimated SST metadata bytes to add to the cache.
        config: User settings for the RocksDB backend.

    Returns:
        Rank-wide RocksDB backend configuration.
    """
    from tzrec_ext.rocksdb import BackendConfig

    if config is None:
        config = train_pb2.RocksDBConfig()
    if config.write_buffer_bytes_per_rank == 0:
        raise ValueError("write_buffer_bytes_per_rank must be positive")

    cpus = max(1, len(os.sched_getaffinity(0)) // max(local_world_size, 1))
    backend_fields = {
        "sst_block_size_bytes": "sst_block_size_bytes",
        "block_align": "block_align",
        "use_direct_reads": "use_direct_reads",
        "direct_read_alignment_bytes": "direct_read_alignment_bytes",
        "num_db_shards_per_rank": "num_db_shards",
        "io_threads_per_rank": "io_threads",
        "max_background_jobs_per_rank": "max_background_jobs",
        "background_io_base_rate_per_rank_mib_per_sec": (
            "background_io_base_rate_mib_per_sec"
        ),
        "background_io_max_rate_per_rank_mib_per_sec": (
            "background_io_max_rate_mib_per_sec"
        ),
        "score_cache_bucket_capacity": "score_cache_bucket_capacity",
        "row_cache_admit_prob": "row_cache_admit_prob",
    }
    overrides = {
        backend_field: getattr(config, field)
        for field, backend_field in backend_fields.items()
        if config.HasField(field)
    }
    num_db_shards = overrides.get("num_db_shards", 1)
    overrides.setdefault("io_threads", max(4, cpus, num_db_shards))
    overrides.setdefault("max_background_jobs", max(4 * num_db_shards, cpus // 4))
    block_cache_bytes = config.block_cache_data_bytes_per_rank + metadata_bytes_per_rank
    if block_cache_bytes > 0:
        # Floor at RocksDB's 0.5 default; cap at 0.9 to keep >=10% for data blocks.
        overrides["block_cache_high_pri_pool_ratio"] = min(
            0.9, max(0.5, metadata_bytes_per_rank / block_cache_bytes)
        )
    return BackendConfig(
        block_cache_bytes=block_cache_bytes,
        write_buffer_bytes=config.write_buffer_bytes_per_rank,
        staging_buffer_bytes=STAGING_BUFFER_BYTES,
        import_budget_bytes=import_budget_bytes,
        async_writeback=config.async_writeback,
        score_cache_bytes=config.score_cache_bytes_per_rank,
        **overrides,
    )


def configure_backend(
    selected: List["ShardingOption"],
    *,
    ddr_caps: Tuple[int, ...],
    local_world_size: int,
    config: Optional[train_pb2.RocksDBConfig] = None,
) -> List["ShardingOption"]:
    """Configure the shared RocksDB backend from selected shard budgets.

    Args:
        selected: Selected options with ranks assigned to their shards.
        ddr_caps: Per-rank host budget shares before the shared RocksDB reserve,
            pooled per node to compute the import budget.
        local_world_size: Number of ranks sharing one host.
        config: User settings for the RocksDB backend.

    Returns:
        The selected options with backend configuration attached to their
        RocksDB factories. Other table options are unchanged.
    """
    rocksdb_options = []
    metadata_bytes_per_rank = [0] * len(ddr_caps)
    row_cache_bytes_per_rank = [0] * len(ddr_caps)
    import_available_per_node = [
        sum(ddr_caps[start : start + local_world_size])
        for start in range(0, len(ddr_caps), local_world_size)
    ]
    for option in selected:
        is_rocksdb = is_rocksdb_options(getattr(option, "dynamicemb_options", None))
        row_cache_bytes = 0
        if is_rocksdb:
            rocksdb_options.append(option)
            table_storage = getattr(option, "dynamicemb_storage", None)
            if table_storage is not None:
                row_cache_bytes = table_storage.row_cache_bytes
            else:
                row_cache_bytes = getattr(
                    option.dynamicemb_options.external_storage, "row_cache_bytes", 0
                )
        for shard in option.shards:
            rank = cast(int, shard.rank)
            ddr_bytes = shard.storage.ddr or 0
            if is_rocksdb:
                if row_cache_bytes > ddr_bytes:
                    raise ValueError(
                        f"{option.fqn}: row_cache_bytes ({row_cache_bytes}) exceeds "
                        f"shard DDR estimate ({ddr_bytes})"
                    )
                metadata_bytes_per_rank[rank] += ddr_bytes - row_cache_bytes
                row_cache_bytes_per_rank[rank] += row_cache_bytes
                # Allocated row caches stay live across subsequent table imports.
                import_available_per_node[rank // local_world_size] -= row_cache_bytes
            else:
                import_available_per_node[rank // local_world_size] -= ddr_bytes

    if not rocksdb_options:
        return selected

    # Import reuses the fresh DB's write and block/score cache budgets, while
    # built-in DDR tables and allocated host row caches stay live in RAM.
    backend = backend_config(
        local_world_size,
        import_budget_bytes=min(import_available_per_node) // local_world_size
        - STAGING_BUFFER_BYTES,
        metadata_bytes_per_rank=max(metadata_bytes_per_rank),
        config=config,
    )
    for option in rocksdb_options:
        options = option.dynamicemb_options
        options.external_storage = dataclasses.replace(
            options.external_storage, backend_config=backend
        )
    max_row_cache = max(row_cache_bytes_per_rank)
    row_cache_summary = (
        f"; row_cache={max_row_cache / (1 << 30):.3f}GiB/rank"
        if max_row_cache > 0
        else ""
    )
    table_summaries = []
    for option in rocksdb_options:
        rc_bytes = option.dynamicemb_options.external_storage.row_cache_bytes
        summary = f"{option.fqn} cache ratio {option.cache_load_factor}"
        if rc_bytes > 0:
            summary += f" (row_cache={rc_bytes / (1 << 30):.3f}GiB)"
        table_summaries.append(summary)
    logger.info(
        "dynamicemb tables offloaded to RocksDB (per rank): "
        + ", ".join(table_summaries)
        + row_cache_summary
        + f"; backend {backend}"
    )
    return selected


def shared_storage(
    local_world_size: int, config: Optional[train_pb2.RocksDBConfig] = None
) -> Any:
    """Shared per-rank resources reserved before RocksDB candidate enumeration.

    DDR covers the session's shared buffers; SSD covers compaction and
    other DB files. Table SSD estimates use SST_FACTOR as an empirical
    allowance for restore spill. Filesystem reserve is deducted separately.

    Args:
        local_world_size: Number of ranks sharing the host's CPUs.
        config: User settings for the RocksDB backend.

    Returns:
        Shared storage reserved per rank.
    """
    from torchrec.distributed.planner.types import Storage
    from tzrec_ext.rocksdb import ddr_overheads, disk_overheads

    backend = backend_config(
        local_world_size,
        import_budget_bytes=0,
        config=config,
    )
    ddr_bytes = ddr_overheads(backend)
    if backend.async_writeback:
        # Each DB can hold one copied write batch beyond the reusable staging.
        ddr_bytes += backend.num_db_shards * backend.staging_buffer_bytes
    return Storage(hbm=0, ddr=ddr_bytes, ssd=disk_overheads(backend))


def is_rocksdb_options(options: Optional["DynamicEmbTableOptions"]) -> bool:
    """Whether DynamicEmbTableOptions are backed by a RocksDB factory."""
    if options is None or options.external_storage is None:
        return False
    from tzrec_ext.rocksdb.storage import RocksDBStorageFactory

    return isinstance(options.external_storage, RocksDBStorageFactory)


class _PrefetchTarget(NamedTuple):
    """Resolved mapping from one pipelined module's inputs to a RocksDB group."""

    lookup_index: int
    emb_index: int
    group_features: Callable[[Any], List[Any]]
    group: Any


def rocksdb_modules(model: nn.Module) -> List[Any]:
    """Return the fused DynamicEmb modules of ``model`` stored in RocksDB."""
    from dynamicemb.dump_load import get_dynamic_emb_module
    from tzrec_ext.rocksdb.storage import RocksDBStorage

    return [
        m for m in get_dynamic_emb_module(model) if isinstance(m.tables, RocksDBStorage)
    ]


def _copy_checkpoint_files(source: Path, target: Path, workers: int) -> None:
    """Copy independent checkpoint files and close them before publication.

    Args:
        source: Directory containing the completed local files.
        target: Checkpoint prefix on the mounted filesystem.
        workers: Maximum number of concurrent file copies.
    """

    def copy(path: Path) -> None:
        """Stream one completed file to its original relative name."""
        dest = target / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=8 << 20)
            dst.flush()
            os.fsync(dst.fileno())
        if dest.stat().st_size != path.stat().st_size:
            raise OSError(f"Short checkpoint write to {dest}")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(copy, (p for p in source.rglob("*") if p.is_file())))


class RocksDBRuntime:
    """RocksDB state for train, eval, export or predict_checkpoint on this rank.

    Owns the working DB session, opened once the sharding plan is known
    (:meth:`bind`), and the fused RocksDB groups of the built model
    (:meth:`attach`). Constructed by :func:`create_rocksdb_runtime`;
    ``ShardedModelRuntime.open`` owns the instance and closes it however
    the run ends.

    Args:
        config (RocksDBConfig): the job's RocksDB config.
        model_dir (str): the job's model_dir; it names the run's directory.
        mode (str): "train", "eval", "export" or "predict_checkpoint".
    """

    def __init__(
        self, config: train_pb2.RocksDBConfig, model_dir: str, mode: str
    ) -> None:
        self.config = config
        self.mode = mode
        self._rank = int(os.environ.get("RANK", 0))
        run_id = hashlib.sha1(os.path.realpath(model_dir).encode()).hexdigest()[:12]
        self.rank_dir = os.path.join(config.root_dir, run_id, f"rank_{self._rank}")
        self.session: Any = None
        self.groups: List[Any] = []

    def _new_work_dir(self) -> str:
        """Build a working DB path without creating the directory."""
        return os.path.join(
            self.rank_dir, f"{self.mode}-{int(time.time() * 1000)}-{os.getpid()}"
        )

    def bind(self, plan: Any) -> None:
        """Open this rank's working DB and bind the plan's RocksDB tables to it.

        The plan crosses ranks without sessions; every rank opens its own with
        the backend config the planner chose, before the model is sharded.
        """
        options = [
            o
            for module_plan in plan.plan.values()
            for sharding in module_plan.values()
            if is_rocksdb_options(o := getattr(sharding, "dynamicemb_options", None))
        ]
        if not options:
            return
        config = options[0].external_storage.backend_config
        if self.session is None:
            from tzrec_ext.rocksdb.session import RocksDBSession

            self.session = RocksDBSession(config, self._new_work_dir())
        elif self.session.config != config:
            raise RuntimeError("a second plan changed this run's RocksDB config")
        for o in options:
            o.external_storage = dataclasses.replace(
                o.external_storage, session=self.session
            )

    def attach(self, model: nn.Module) -> None:
        """Check the built RocksDB groups and bind each storage to its cache.

        Every table planned for RocksDB must have a NINE GPU cache over a
        RocksDBStorage with a complete namespace map.
        """
        from dynamicemb.dump_load import get_dynamic_emb_module
        from dynamicemb.state.storage_layout import CachePolicy
        from tzrec_ext.rocksdb.storage import RocksDBStorage

        for m in cast(List[Any], get_dynamic_emb_module(model)):
            tables = [
                o.external_storage.table_namespace
                for o in m._dynamicemb_options
                if is_rocksdb_options(o)
            ]
            if not tables:
                continue
            storage = m.tables
            if (
                not isinstance(storage, RocksDBStorage)
                or m.cache is None
                or m._storage_layout.cache_policy != CachePolicy.NINE
            ):
                raise RuntimeError(
                    f"dynamicemb tables {m.table_names} are planned for RocksDB but "
                    f"were built with {type(storage).__name__} in layout "
                    f"{m._storage_layout}; RocksDB training requires a NINE GPU cache."
                )
            if storage.namespaces != tables or len(set(storage.namespace_ids)) != len(
                tables
            ):
                raise RuntimeError(
                    f"incomplete RocksDB namespace map for {m.table_names}"
                )
            storage.bind_cache(m.cache)
            self.groups.append(m)

    def resolve_prefetch_targets(
        self, modules: Any
    ) -> Dict[str, List[_PrefetchTarget]]:
        """Map pipelined module forward names to this runtime's RocksDB groups.

        Inspects ``PipelinedForward`` modules whose ``_lookups`` (unwrapping any
        ``DistributedDataParallel`` wrappers) expose ``_group_features``,
        ``_emb_modules``, and ``grouped_configs``.
        """
        from torch.nn.parallel import DistributedDataParallel
        from torchrec.distributed.train_pipeline.runtime_forwards import (
            PipelinedForward,
        )

        targets: Dict[str, List[_PrefetchTarget]] = {}
        group_ids = {id(group) for group in self.groups}
        for module in modules:
            forward = module.forward
            if not isinstance(forward, PipelinedForward):
                continue
            for lookup_index, lookup in enumerate(getattr(module, "_lookups", ())):
                while isinstance(lookup, DistributedDataParallel):
                    lookup = lookup.module
                group_features = getattr(lookup, "_group_features", None)
                if group_features is None:
                    continue
                for emb_index, (op, config) in enumerate(
                    zip(lookup._emb_modules, lookup.grouped_configs)
                ):
                    group = getattr(op, "emb_module", None)
                    if id(group) in group_ids and not config.has_feature_processor:
                        targets.setdefault(forward.name, []).append(
                            _PrefetchTarget(
                                lookup_index=lookup_index,
                                emb_index=emb_index,
                                group_features=group_features,
                                group=group,
                            )
                        )
        if self.groups and not targets:
            logger.warning(
                "RocksDB prefetch resolved 0 targets for %d attached group(s); "
                "background prefetch will be inactive.",
                len(self.groups),
            )
        elif self._rank == 0 and targets:
            summary = ", ".join(
                f"{name}={len(group_targets)}"
                for name, group_targets in targets.items()
            )
            logger.info(
                "RocksDB prefetch targets resolved (%d/%d groups): %s",
                sum(len(v) for v in targets.values()),
                len(self.groups),
                summary,
            )
        return targets

    def submit_prefetch(
        self,
        batch_key: object,
        inputs: Any,
        targets: List[_PrefetchTarget],
    ) -> None:
        """Submit upcoming sparse features for read-only background prefetch."""
        grouped_by_lookup: Dict[int, List[Any]] = {}
        for target in targets:
            grouped = grouped_by_lookup.get(target.lookup_index)
            if grouped is None:
                grouped = target.group_features(inputs[target.lookup_index])
                grouped_by_lookup[target.lookup_index] = grouped
            features = grouped[target.emb_index]
            target.group.tables.submit_prefetch(
                batch_key,
                features.values(),
                features.offsets(),
                target.group.feature_offsets,
                with_opt=target.group.training,
            )

    def evict(self) -> None:
        """Reclaim excess persisted rows from each RocksDB table.

        Call after the formal training lookup and update, before checkpoint or
        publication work. The backend invalidates any overlapping prefetched
        entries for evicted namespaces.
        """
        for m in self.groups:
            m.tables.maybe_evict_records()

    @contextmanager
    def io_phase(self, phase: "IOPhase") -> Iterator[None]:
        """Apply the I/O phase to the bound session."""
        if self.session is None:
            yield
        else:
            with self.session.io_phase(phase):
                yield

    def refresh_background_io_rate(self) -> None:
        """Adjust the background I/O rate according to compaction pressure."""
        if self.session is not None:
            self.session.refresh_background_io_rate()

    def use_parallel_checkpoint(self) -> bool:
        """Select parallel I/O only for compatible single-rank training groups."""
        if (
            not self.config.enable_parallel_checkpoint
            or not self.groups
            or self.mode != "train"
        ):
            return False
        if dist.is_initialized() and dist.get_world_size() != 1:
            return False
        if not hasattr(self.session, "parallel_checkpoint_save"):
            raise RuntimeError("enable_parallel_checkpoint requires tzrec-ext >= 0.1.6")
        return all(group.tables.supports_parallel_checkpoint() for group in self.groups)

    @contextmanager
    def parallel_save(self, checkpoint_dir: str) -> Iterator[str]:
        """Stage regular files locally while RocksDB streams columns to the mount.

        Args:
            checkpoint_dir: Final checkpoint path.

        Yields:
            A temporary directory for the regular model serializer.
        """
        target = Path(checkpoint_dir)
        logger.info("Saving parallel RocksDB checkpoint to %s", checkpoint_dir)
        target.mkdir(parents=True, exist_ok=False)
        try:
            with tempfile.TemporaryDirectory(dir=self.rank_dir) as local:
                with self.session.parallel_checkpoint_save(local, checkpoint_dir):
                    yield local
                    _copy_checkpoint_files(Path(local), target, 6)
        except BaseException:
            # The scanner and copy workers have drained and this call owns the prefix.
            shutil.rmtree(target, ignore_errors=True)
            raise

    @contextmanager
    def parallel_restore(self, checkpoint_dir: str) -> Iterator[str]:
        """Stage DCP files and let the backend load the original sparse files.

        Args:
            checkpoint_dir: Standard checkpoint directory on a mounted filesystem.

        Yields:
            Local checkpoint view used by the regular model loader.
        """
        source = Path(checkpoint_dir).absolute()
        logger.info("Restoring parallel RocksDB checkpoint from %s", checkpoint_dir)
        with tempfile.TemporaryDirectory(dir=self.rank_dir) as local:
            for name in ("model", "optimizer", "dense_ema"):
                if (source / name).is_dir():
                    _copy_checkpoint_files(source / name, Path(local) / name, 16)
            for name in ("meta", "dynamicemb"):
                if (source / name).exists():
                    (Path(local) / name).symlink_to(source / name)
            with self.session.parallel_checkpoint_load():
                yield local

    def reset_for_import(self, model: nn.Module) -> None:
        """Start RocksDB tables from a fresh empty DB before ``DynamicEmbLoad``.

        Empties the GPU caches first: rows touched before the restore (the
        optimizer warm-up step) must not be written back into the new DB.
        """
        groups = rocksdb_modules(model)
        if not groups:
            return
        for m in groups:
            m.reset_cache_states()
        self.session.swap_working_db(self._new_work_dir())
        for m in groups:
            m.tables.reset_for_new_working_db()

    def close(self) -> None:
        """Close the working DB and delete its directory."""
        if self.session is not None:
            work = self.session.work_dir
            self.session.close()
            self.session = None
            shutil.rmtree(work, ignore_errors=True)
        self.groups = []


def create_rocksdb_runtime(
    config: train_pb2.RocksDBConfig, model_dir: str, mode: str
) -> Optional[RocksDBRuntime]:
    """The run's RocksDB runtime, or None while the backend is unavailable.

    Ownership stays with the caller -- ``ShardedModelRuntime.open``
    acquires here and closes the backend after the checkpoint manager on
    every exit path. A missing top-level tzrec-ext wheel keeps every
    dynamicemb table in GPU/host memory with a warning; anything broken
    inside an installed backend surfaces its real error.

    Args:
        config: the job's selected RocksDB config.
        model_dir: the job's model_dir; it names the run's directory.
        mode: "train", "eval", "predict_checkpoint" or "export".
    """
    try:
        import tzrec_ext  # noqa: F401
    except ModuleNotFoundError as e:
        if e.name != "tzrec_ext":
            raise
        logger.warning(
            "rocksdb_config without the tzrec-ext wheel: every dynamicemb "
            "table stays in GPU/host memory."
        )
        return None
    return RocksDBRuntime(config, model_dir, mode)
