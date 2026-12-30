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

import glob
import io
import json
import math
import os
import queue
import re
import shutil
import tempfile
import threading
import warnings
import weakref
from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Container,
    Dict,
    List,
    Optional,
    Set,
    Tuple,
    cast,
)

import torch
import torch.distributed as dist
from torch import nn, optim
from torch.distributed.checkpoint import (
    FileSystemReader,
    FileSystemWriter,
    StorageWriter,
    TensorStorageMetadata,
    load,
    save,
)
from torch.distributed.checkpoint.default_planner import (
    DefaultLoadPlanner,
    DefaultSavePlanner,
    DTensor,
    LoadPlan,
    _create_read_items,
)
from torch.distributed.checkpoint.filesystem import _StorageInfo
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, MetadataIndex
from torch.distributed.checkpoint.planner import (
    SavePlan,
    SavePlanner,
    WriteItem,
    WriteItemType,
)
from torch.distributed.checkpoint.storage import WriteResult
from torch.futures import Future
from torchrec.modules.mc_modules import MCHManagedCollisionModule

try:
    from torch.distributed.checkpoint._fsspec_filesystem import FsspecWriter
except Exception:  # pragma: no cover
    FsspecWriter = None

from tzrec.acc.utils import is_input_tile_emb
from tzrec.constant import TRAIN_EVAL_RESULT_FILENAME
from tzrec.optim.ema import DenseEMA
from tzrec.optim.lr_scheduler import BaseLR
from tzrec.optim.optimizer import TZRecOptimizer
from tzrec.protos import export_pb2
from tzrec.utils import env_util
from tzrec.utils.dynamicemb_util import get_dynamicemb_modules, has_dynamicemb
from tzrec.utils.logging_util import logger
from tzrec.utils.state_dict_util import strip_dmp_prefix as _strip_dmp_prefix

if TYPE_CHECKING:
    from tzrec.utils.rocksdb_util import RocksDBRuntime

# INPUT_TILE=3 load-time fallback from user-side keys to non-user checkpoint keys.
_INPUT_TILE_USER_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
    (".ebc_user.embedding_bags.", ".ebc.embedding_bags."),
    (".mc_ebc_user._embedding_module.", ".mc_ebc._embedding_module."),
    (
        ".mc_ebc_user._managed_collision_collection.",
        ".mc_ebc._managed_collision_collection.",
    ),
    (".ec_dict_user.", ".ec_dict."),
    (".mc_ec_dict_user.", ".mc_ec_dict."),
)


def remap_input_tile_user_key(
    fqn: str, valid_keys: Optional[Container[str]] = None
) -> str:
    """Map an INPUT_TILE=3 user-side state key to its non-user twin key.

    INPUT_TILE=3 export adds user-side twin modules (``ebc_user``,
    ``mc_ebc_user``, ``ec_dict_user``, ``mc_ec_dict_user``) absent from
    training state; their weights come from the non-user twins. Applies the
    first replacement pattern that yields a key accepted by ``valid_keys``
    (the first matching pattern when unset), so callers fall back through
    the patterns exactly like a checkpoint load does.

    Args:
        fqn: state key to remap.
        valid_keys: when given, only a candidate present here is used.

    Returns:
        The remapped non-user key, or ``fqn`` unchanged when no pattern
        matches (or yields a valid candidate).
    """
    for new_pat, old_pat in _INPUT_TILE_USER_REPLACEMENTS:
        if new_pat not in fqn:
            continue
        candidate = fqn.replace(new_pat, old_pat)
        if valid_keys is None or candidate in valid_keys:
            return candidate
    return fqn


# queue token meaning "run a prune pass"; ``None`` means "stop the worker".
_PRUNE_REQUEST = object()


def _resolve_checkpoint_key(
    key: str,
    mapping: Dict[str, str],
    has_source: Callable[[str], bool],
) -> str:
    """Resolve explicit mappings and allow missing user twins to inherit one."""
    source = mapping.get(key, key)
    if is_input_tile_emb():
        twin = remap_input_tile_user_key(source)
        if twin != source and not has_source(source):
            return mapping.get(twin, twin)
    return source


class PartialLoadPlanner(DefaultLoadPlanner):
    """Support restore partial states.

    Args:
        flatten_state_dict (bool): Handle state_dict with nested dicts.
        flatten_sharded_tensors (bool): For FSDP in 2D parallel mode.
        ckpt_param_map_path (str): parameter mapping for checkpoint.
        skip_output_segments_tensor (bool): If True, skip loading the
            MCH (ZCH) ``_output_segments_tensor`` buffer. It is replicated
            but rank-specific, and loading a saved value whose boundaries
            do not include the current rank's boundaries would crash
            ``validate_state()``. Set this when the saved world size is
            not a multiple divisor of the current world size.
        warn_on_missing_keys (bool): Log states absent from the checkpoint.

    Model states missing from the checkpoint are skipped with a warning and
    recorded in ``skipped_keys``.
    """

    def __init__(
        self,
        flatten_state_dict: bool = True,
        flatten_sharded_tensors: bool = True,
        ckpt_param_map_path: Optional[str] = None,
        skip_output_segments_tensor: bool = False,
        warn_on_missing_keys: bool = True,
    ) -> None:
        super().__init__(flatten_state_dict, flatten_sharded_tensors)
        self.skip_output_segments_tensor = skip_output_segments_tensor
        self.warn_on_missing_keys = warn_on_missing_keys
        self.skipped_keys: List[str] = []
        self.ckpt_param_map: Dict[str, str] = {}
        if ckpt_param_map_path:
            with open(ckpt_param_map_path) as f:
                self.ckpt_param_map = dict(line.split() for line in f)

    def create_local_plan(self) -> LoadPlan:
        """Create a local load plan and track missing keys for this load."""
        self.skipped_keys.clear()
        requests = []

        # mapping old __BASE__.ec_list.0 to new __BASE__.ec_dict.{dim}
        ec_compat_map = {}
        # pyre-ignore [16]
        for k, v in self.metadata.state_dict_metadata.items():
            if k.endswith(".weight") and isinstance(v, TensorStorageMetadata):
                for old_pattern, new_pattern in [
                    ("mc_ec_list", "mc_ec_dict"),
                    ("ec_list", "ec_dict"),
                ]:
                    if f".{old_pattern}." in k:
                        parts = k.split(".")
                        pattern_idx = parts.index(old_pattern)
                        dim = v.size[1]
                        ec_compat_map[
                            f"{parts[pattern_idx - 1]}.{new_pattern}.{dim}"
                        ] = f"{parts[pattern_idx - 1]}.{old_pattern}.{parts[pattern_idx + 1]}"  # NOQA

        # pyre-ignore [16]
        for fqn, obj in self.state_dict.items():
            if self.skip_output_segments_tensor and fqn.endswith(
                "._output_segments_tensor"
            ):
                continue

            meta_fqn = _resolve_checkpoint_key(
                fqn,
                self.ckpt_param_map,
                lambda k: k in self.metadata.state_dict_metadata,
            )
            if meta_fqn != fqn:
                logger.info(f"Remap restore state [{fqn}] from [{meta_fqn}]")

            if meta_fqn not in self.metadata.state_dict_metadata:
                for ec_new, ec_old in ec_compat_map.items():
                    if ec_new in meta_fqn:
                        new_meta_fqn = meta_fqn
                        meta_fqn = new_meta_fqn.replace(ec_new, ec_old)
                        logger.warning(
                            f"Remap EmbeddingCollection state [{new_meta_fqn}] from "
                            "old [{meta_fqn}], will be deprecated when tzrec version "
                            ">= 1.0.0"
                        )

            if meta_fqn in self.metadata.state_dict_metadata:
                md = self.metadata.state_dict_metadata[meta_fqn]
            else:
                if self.warn_on_missing_keys:
                    logger.warning(
                        "Skip restore state [%s]: source [%s] not found", fqn, meta_fqn
                    )
                self.skipped_keys.append(fqn)
                continue

            read_items = []
            if isinstance(obj, DTensor):
                if obj.device_mesh.get_coordinate() is not None:
                    read_items = _create_read_items(meta_fqn, md, obj)
            else:
                read_items = _create_read_items(meta_fqn, md, obj)

            if meta_fqn != fqn:
                read_items = [
                    replace(x, dest_index=replace(x.dest_index, fqn=fqn))
                    for x in read_items
                ]
            requests += read_items

        plan = LoadPlan(requests)
        return plan


def _get_checkpoint_step(ckpt_path: str) -> int:
    """Get checkpoint step from ckpt_path.

    Args:
        ckpt_path: checkpoint path, such as xx/model.ckpt-2000.

    Return:
        ckpt_step: checkpoint step, such as 2000.
    """
    _, ckpt_name = os.path.split(ckpt_path)
    ckpt_name, ext = os.path.splitext(ckpt_name)
    if ext.startswith(".ckpt-"):
        ckpt_name = ext
    toks = ckpt_name.split("-")
    try:
        ckpt_step = int(toks[-1])
    except Exception:
        ckpt_step = 0
    return ckpt_step


def latest_checkpoint(model_dir: str) -> Tuple[Optional[str], int]:
    """Find latest checkpoint under a directory.

    A path that already names a checkpoint (contains ``model.ckpt-``) is returned
    as given, without checking that it exists. Otherwise the directory is searched,
    preferring the newest ``model.ckpt-<step>`` in it, then the directory itself,
    then a ``model.ckpt`` in it. The last two carry no step, so they report 0.

    Args:
        model_dir: model directory

    Return:
        latest_ckpt_path: latest checkpoint path.
        latest_step: step of the latest checkpoint
    """
    if "model.ckpt-" not in model_dir:
        # fsspec glob need endswith os.path.sep
        ckpt_metas = glob.glob(os.path.join(model_dir, "model.ckpt-*" + os.path.sep))
        ckpt_metas = list(map(lambda x: x.rstrip(os.path.sep), ckpt_metas))
        if len(ckpt_metas) == 0:
            # a producer of exactly one checkpoint tends to drop the -<step>
            for ckpt_dir in (model_dir, os.path.join(model_dir, "model.ckpt")):
                model_ckpt_dir = os.path.join(ckpt_dir, "model")
                optim_ckpt_dir = os.path.join(ckpt_dir, "optimizer")
                if os.path.exists(model_ckpt_dir) or os.path.exists(optim_ckpt_dir):
                    return ckpt_dir, 0
            return None, -1
        if len(ckpt_metas) > 1:
            ckpt_metas.sort(key=lambda x: _get_checkpoint_step(x))
        latest_ckpt_path = ckpt_metas[-1]
    else:
        latest_ckpt_path = model_dir
    return latest_ckpt_path, _get_checkpoint_step(latest_ckpt_path)


def partition_checkpoint(
    model_dir: str, partition: Optional[str] = None
) -> Tuple[Optional[str], int]:
    """Resolve an exact partition or the latest complete checkpoint on rank zero.

    Args:
        model_dir: Directory containing the training checkpoints.
        partition: End label to match. Omit when restarting a segmented run.

    Returns:
        The checkpoint path and step, or (None, -1) for a fresh restart.
    """
    result: List[Any] = [None, -1, None]
    if not dist.is_initialized() or dist.get_rank() == 0:
        try:
            markers = glob.glob(
                os.path.join(model_dir, "model.ckpt-*", CKPT_SUCCESS_FILENAME)
            )
            for marker in markers:
                path = os.path.dirname(marker)
                if partition is None:
                    step = _get_checkpoint_step(path)
                    if step > result[1]:
                        result[:2] = [path, step]
                    continue
                with open(os.path.join(path, CKPT_META_FILENAME)) as f:
                    meta = json.load(f)
                if meta.get("completed_partition") == partition:
                    if result[0] is not None:
                        raise ValueError(f"Multiple checkpoints for {partition}")
                    result[:2] = [path, meta["step"]]
            if partition is not None and result[0] is None:
                raise ValueError(f"No complete checkpoint for {partition}")
        except Exception as exc:
            result[2] = str(exc)
    if dist.is_initialized():
        dist.broadcast_object_list(result, src=0)
    if result[2] is not None:
        raise RuntimeError(f"Cannot select checkpoint in {model_dir}: {result[2]}")
    return result[0], result[1]


def best_checkpoint(
    model_dir: str,
    export_config: export_pb2.ExportConfig,
    eval_result_filename: str = TRAIN_EVAL_RESULT_FILENAME,
) -> Tuple[Optional[str], int]:
    """Find best checkpoint under a directory.

    Args:
        model_dir: model directory
        export_config: export_pb2.ExportConfig
        eval_result_filename: evaluation result filename

    Return:
        latest_ckpt_path: latest checkpoint path.
        latest_step: step of the latest checkpoint
    """
    eval_path = os.path.join(model_dir, eval_result_filename)
    metric_name = None
    if export_config.HasField("best_exporter_metric"):
        metric_name = export_config.best_exporter_metric
    if os.path.isfile(eval_path):
        step_metric = {}
        with open(eval_path, "r") as f:
            for line in f:
                if line:
                    metric = json.loads(line.strip())
                    step = metric["global_step"]
                    del metric["global_step"]
                    if len(metric) == 1 and metric_name is None:
                        step_metric[step] = metric.values()[0]
                    else:
                        if metric_name not in metric:
                            raise ValueError(
                                f"checkpoint {eval_result_filename}"
                                f" not find {metric_name} metric."
                            )
                        step_metric[step] = metric[metric_name]
        if len(step_metric) < 1:
            logger.info(
                f"not find eval result in {eval_result_filename}, "
                f"will search latest checkpoint"
            )
            return latest_checkpoint(model_dir)
        if export_config.metric_larger_is_better:
            sorted_mertic = sorted(
                step_metric.items(), key=lambda x: x[1], reverse=True
            )
        else:
            sorted_mertic = sorted(
                step_metric.items(), key=lambda x: x[1], reverse=False
            )
        max_metric_step = sorted_mertic[0][0]
        best_ckpt_path = os.path.join(model_dir, f"model.ckpt-{max_metric_step}")
        if os.path.exists(best_ckpt_path):
            logger.info(f"find best checkpoint is {best_ckpt_path}")
            return best_ckpt_path, max_metric_step
        else:
            raise ValueError(
                f"find best metric is {max_metric_step} step,"
                f"but not find {best_ckpt_path}."
            )
    else:
        logger.info(f"not find {eval_result_filename}, will search latest checkpoint")
        return latest_checkpoint(model_dir)


class CheckpointManager:
    """Saves training checkpoints and prunes old ones asynchronously.

    ``prune`` never deletes on the calling thread: it enqueues a coalesced
    request to a single daemon worker that does all filesystem work (listing,
    best-checkpoint lookup, deletion), so the training loop never blocks on
    ``model_dir`` I/O. ``glob`` of ``model_dir`` is the source of truth on every
    pass, so the manager holds no checkpoint registry. Load/discovery methods
    delegate to the module-level free functions.

    Args:
        model_dir: directory holding ``model.ckpt-<step>`` checkpoints.
        keep_checkpoint_max: max number of recent checkpoints to keep; 0 keeps all.
        export_config: when ``exporter_type == "best"``, the current best checkpoint
            (by eval metric) is always retained even if older than the kept window.
        eval_result_filename: eval result file (relative to ``model_dir``) used to
            locate the best checkpoint.
        rocksdb: optional rank-local backend borrowed from the model runtime.
    """

    def __init__(
        self,
        model_dir: str,
        keep_checkpoint_max: int = 0,
        export_config: Optional[export_pb2.ExportConfig] = None,
        eval_result_filename: str = TRAIN_EVAL_RESULT_FILENAME,
        rocksdb: Optional["RocksDBRuntime"] = None,
    ) -> None:
        self._model_dir = model_dir
        self._rocksdb = rocksdb
        self._keep_checkpoint_max = keep_checkpoint_max
        self._export_config = export_config
        self._eval_result_filename = eval_result_filename
        self._prune_queue: "queue.Queue[object]" = queue.Queue()
        self._prune_pending = False
        self._protected_checkpoints: Set[str] = set()
        self._lock = threading.Lock()
        self._prune_worker: Optional[threading.Thread] = None
        self._finalizer: Optional[weakref.finalize] = None
        # save-cadence policy (set via set_save_policy on the train path only;
        # defaults disable all triggers so eval/predict/export paths are unaffected)
        self._save_steps = 0
        self._save_epochs = 0
        self._ts_interval = 0
        self._ts_targets: List[int] = []
        self._ts_quorum = 0.5
        # CPU (gloo) group for the event-time gather; created in set_save_policy
        self._ts_group: Optional[dist.ProcessGroup] = None
        # cadence state owned here so dedupe is centralized across all save sites
        self._last_ckpt_step = -1
        self._last_ckpt_dir: Optional[str] = None
        self._last_data_ts: Optional[float] = None

    def save(
        self,
        step: int,
        model: nn.Module,
        optimizer: Optional[optim.Optimizer] = None,
        dataloader_state: Optional[Dict[str, Any]] = None,
        dense_ema: Optional[DenseEMA] = None,
        data_ts: Optional[float] = None,
        lr_schedulers: Optional[List[BaseLR]] = None,
        completed_partition: Optional[str] = None,
    ) -> str:
        """Save a checkpoint at the given step, then request an async prune."""
        ckpt_dir = os.path.join(self._model_dir, f"model.ckpt-{step}")
        with (
            self._rocksdb.checkpoint_save_scope(ckpt_dir)
            if self._rocksdb is not None
            else nullcontext()
        ):
            save_model(ckpt_dir, model, optimizer, dense_ema)
        if lr_schedulers is not None:
            save_lr_schedulers(ckpt_dir, lr_schedulers)
        if dataloader_state is not None:
            save_dataloader_state(ckpt_dir, dataloader_state)
        save_meta(ckpt_dir, step, data_ts, completed_partition)
        # last, so its presence means every file above is complete
        save_success_marker(ckpt_dir)
        self._last_ckpt_dir = ckpt_dir
        self.prune()
        return ckpt_dir

    def protect_checkpoint(self, ckpt_path: str) -> None:
        """Prevent an in-progress consumer from being pruned."""
        with self._lock:
            self._protected_checkpoints.add(self._canonical_checkpoint_path(ckpt_path))

    def unprotect_checkpoint(self, ckpt_path: str) -> None:
        """Allow a previously protected checkpoint to be pruned again."""
        with self._lock:
            self._protected_checkpoints.discard(
                self._canonical_checkpoint_path(ckpt_path)
            )

    def set_save_policy(
        self,
        save_steps: int,
        save_epochs: int,
        ts_interval_s: int,
        ts_targets: List[int],
        ts_quorum: float,
    ) -> None:
        """Configure when ``maybe_save`` fires (train path only).

        Sets cadence config only (never the ``_last_*`` state), so a watermark
        seeded on resume survives. Under a distributed run, also creates the
        dedicated CPU (gloo) group used to gather event-times -- a collective, so
        all ranks must call this. The group is created even when the timestamp
        triggers are off, because a save still records the event-time watermark.

        Args:
            save_steps: step interval; 0 disables the step trigger.
            save_epochs: epoch interval; 0 disables the epoch trigger.
            ts_interval_s: event-time interval in seconds; 0 disables.
            ts_targets: absolute event-time targets (Unix-epoch seconds).
            ts_quorum: fraction of workers (0, 1] past a boundary to trigger a save.
        """
        if not (0.0 < ts_quorum <= 1.0):
            raise ValueError(
                f"save_checkpoints_timestamp_quorum must be in (0, 1], got {ts_quorum}."
            )
        self._save_steps = save_steps
        self._save_epochs = save_epochs
        self._ts_interval = ts_interval_s
        self._ts_targets = ts_targets
        self._ts_quorum = ts_quorum
        if dist.is_initialized():
            self._ts_group = cast(
                Optional[dist.ProcessGroup], dist.new_group(backend="gloo")
            )

    def needs_worker_timestamps(self) -> bool:
        """Return whether the policy needs per-worker event-times gathered."""
        return self._ts_interval > 0 or len(self._ts_targets) > 0

    def _reconcile_event_time(
        self, data_timestamp: float, force: bool = False
    ) -> Optional[float]:
        """Quorum-reconcile this rank's event-time across workers.

        Gathers over the CPU group from ``set_save_policy``. Each worker without a
        timestamp contributes the -1.0 sentinel (sorts low, so it counts as "not
        past"). Returns None when timestamp triggers are off or too few workers
        have a real timestamp.

        Args:
            data_timestamp: this rank's consumed event-time (seconds), -1.0 if none.
            force: gather even when the timestamp triggers are off. Only safe once
                the save decision is made, which is identical on every rank.

        Returns:
            The quorum event-time (seconds), or None.
        """
        if not force and not self.needs_worker_timestamps():
            return None
        if dist.is_initialized():
            worker_ts: List[float] = [0.0] * dist.get_world_size(self._ts_group)
            dist.all_gather_object(worker_ts, data_timestamp, group=self._ts_group)
        else:
            worker_ts = [data_timestamp]
        data_ts = quorum_event_time(worker_ts, self._ts_quorum)
        return data_ts if data_ts is not None and data_ts >= 0 else None

    def maybe_save(
        self,
        step: int,
        model: nn.Module,
        optimizer: Optional[optim.Optimizer] = None,
        dataloader_state: Optional[Dict[str, Any]] = None,
        dense_ema: Optional[DenseEMA] = None,
        *,
        epoch: Optional[int] = None,
        completed_partition: Optional[str] = None,
        data_timestamp: float = -1.0,
        final: bool = False,
        lr_schedulers: Optional[List[BaseLR]] = None,
    ) -> bool:
        """Save a checkpoint if a configured trigger fires; return whether it did.

        Centralizes the step / epoch / event-time decisions and the single
        per-step dedupe so no call site can re-save a step another already saved.
        The decision is deterministic and identical across ranks, so the
        collective ``save`` is entered in lockstep and nothing collective runs
        when not saving.

        Args:
            step: current global step.
            model: model to save.
            optimizer: optimizer to save, if any.
            dataloader_state: dataloader resume state. The saved copy retains the
                last valid watermark even when this save lacks an event-time.
            dense_ema: Dense EMA state to save, if enabled.
            epoch: current epoch; enables the epoch trigger when not None.
            completed_partition: end label that triggers a partition save.
            data_timestamp: this rank's consumed event-time (seconds), -1.0 if none;
                reconciled across workers (quorum) for the event-time trigger.
            final: force a save (still subject to the dedupe), e.g. at train end.
            lr_schedulers: learning rate schedulers to save, if any.

        Returns:
            True if a checkpoint was saved.
        """
        data_ts = self._reconcile_event_time(data_timestamp)
        want = final or completed_partition is not None
        if self._save_steps > 0 and step > 0 and step % self._save_steps == 0:
            want = True
        if (
            epoch is not None
            and self._save_epochs > 0
            and step > 0
            and (epoch + 1) % self._save_epochs == 0
        ):
            want = True
        if data_ts is not None:
            if self._last_data_ts is None:
                # first event-time seen: set the reference, do not save
                self._last_data_ts = data_ts
            elif should_save_on_timestamp(
                data_ts, self._last_data_ts, self._ts_interval, self._ts_targets
            ):
                want = True

        if not want:
            return False

        same_step = step == self._last_ckpt_step
        report_ts = data_ts
        if not same_step:
            if not self.needs_worker_timestamps():
                report_ts = self._reconcile_event_time(data_timestamp, force=True)
            if report_ts is not None:
                self._last_data_ts = report_ts

        if dataloader_state is not None and self._last_data_ts is not None:
            dataloader_state = {
                **dataloader_state,
                DATA_TS_WATERMARK: self._last_data_ts,
            }

        if same_step:
            # a boundary save dedup'd against an already-saved step: refresh
            # that checkpoint's state so the cleared + bumped bookkeeping is
            # not lost to the dedupe (lockstep across ranks, so the collective
            # in save_dataloader_state is safe).
            if (
                (final or epoch is not None)
                and dataloader_state is not None
                and self._last_ckpt_dir is not None
            ):
                save_dataloader_state(self._last_ckpt_dir, dataloader_state)
                if lr_schedulers is not None:
                    save_lr_schedulers(self._last_ckpt_dir, lr_schedulers)
            return False

        self._last_ckpt_step = step
        self.save(
            step,
            model,
            optimizer,
            dataloader_state,
            dense_ema,
            report_ts,
            lr_schedulers=lr_schedulers,
            completed_partition=completed_partition,
        )
        return True

    def prune(self) -> None:
        """Request an async prune pass (keep recent N + best). Rank 0 only.

        Cheap and non-blocking: only flips a flag and enqueues one coalesced
        request. The flag drops the request when a pass is already queued or
        in-flight, so the queue stays bounded. All filesystem work happens on
        the worker thread.
        """
        if self._keep_checkpoint_max <= 0:
            return
        if int(os.environ.get("RANK", 0)) != 0:
            return
        with self._lock:
            if self._prune_pending:
                return
            self._prune_pending = True
        self._ensure_prune_worker()
        self._prune_queue.put(_PRUNE_REQUEST)

    def close(self) -> None:
        """Drain queued prune passes and stop the worker (idempotent).

        Called at the end of training for a deterministic flush. A weakref.finalize
        safety net (registered when the worker starts) runs the same drain at
        interpreter exit if close() is skipped (e.g. training raised), so the worker
        is never leaked and pending deletions still complete.
        """
        if self._prune_worker is None:
            return
        self._finalizer.detach()
        self._drain(self._prune_queue, self._prune_worker)
        self._prune_worker = None

    # --- load / discovery (delegate to the module-level free functions) ---

    def latest_checkpoint(self) -> Tuple[Optional[str], int]:
        """Latest checkpoint under this manager's model_dir."""
        return latest_checkpoint(self._model_dir)

    def best_checkpoint(self) -> Tuple[Optional[str], int]:
        """Best checkpoint under model_dir per the configured export metric."""
        return best_checkpoint(
            self._model_dir, self._export_config, self._eval_result_filename
        )

    def restore(
        self,
        ckpt_path: str,
        model: nn.Module,
        optimizer: Optional[optim.Optimizer] = None,
        ckpt_param_map_path: Optional[str] = None,
        dense_ema: Optional[DenseEMA] = None,
        use_dense_ema: bool = False,
        lr_schedulers: Optional[List[BaseLR]] = None,
    ) -> None:
        """Restore model/optimizer state from a checkpoint dir."""
        with (
            self._rocksdb.checkpoint_restore_scope()
            if self._rocksdb is not None
            else nullcontext()
        ):
            restore_model(
                ckpt_path,
                model,
                optimizer,
                ckpt_param_map_path,
                dense_ema=dense_ema,
                use_dense_ema=use_dense_ema,
                before_dynamicemb_load=(
                    self._rocksdb.reset_for_import
                    if self._rocksdb is not None
                    else None
                ),
            )
        if lr_schedulers is not None:
            restore_lr_schedulers(ckpt_path, lr_schedulers)

    def restore_dataloader_state(
        self, ckpt_path: str, *, partitioned: bool = False
    ) -> Optional[Dict[str, Any]]:
        """Restore dataloader state saved alongside a checkpoint.

        Also seeds the event-time watermark so ``maybe_save`` resumes the
        timestamp trigger; absent -> initialize from the first batch.
        """
        state = restore_dataloader_state(ckpt_path)
        if partitioned:
            with open(os.path.join(ckpt_path, CKPT_META_FILENAME)) as f:
                completed = json.load(f).get("completed_partition")
            if not completed or state is None:
                raise ValueError(f"Missing partition resume state in {ckpt_path}")
            state["completed_partition"] = completed
        if state is not None:
            self._last_data_ts = state.get(DATA_TS_WATERMARK)
        return state

    @staticmethod
    def _drain(prune_queue: "queue.Queue[object]", worker: threading.Thread) -> None:
        """Stop the prune worker and wait for it to finish (no ``self`` ref).

        Used by both ``close()`` and the weakref.finalize safety net. FIFO ensures
        any pending prune request runs before the stop sentinel.
        """
        prune_queue.put(None)  # stop sentinel
        worker.join()

    def _ensure_prune_worker(self) -> None:
        if self._prune_worker is None:
            self._prune_worker = threading.Thread(
                target=self._prune_worker_loop, name="ckpt-prune", daemon=True
            )
            self._prune_worker.start()
            # Safety net: if close() is never reached (e.g. training raised), drain
            # the worker at interpreter exit so it is not leaked. The callback must
            # not reference self, or it would pin the manager.
            self._finalizer = weakref.finalize(
                self, self._drain, self._prune_queue, self._prune_worker
            )

    def _prune_worker_loop(self) -> None:
        while True:
            item = self._prune_queue.get()
            try:
                if item is None:  # stop sentinel
                    return
                # allow a fresh request to be enqueued while this pass runs.
                with self._lock:
                    self._prune_pending = False
                try:
                    self._run_prune()
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"Checkpoint prune pass failed: {e}")
            finally:
                self._prune_queue.task_done()

    def _run_prune(self) -> None:
        """All filesystem work for one prune pass -- runs only on the worker."""
        ckpt_metas = glob.glob(
            os.path.join(self._model_dir, "model.ckpt-*" + os.path.sep)
        )
        ckpt_metas = [x.rstrip(os.path.sep) for x in ckpt_metas]
        if len(ckpt_metas) <= self._keep_checkpoint_max:
            return
        ckpt_metas.sort(key=_get_checkpoint_step)
        protected = {
            self._canonical_checkpoint_path(path)
            for path in ckpt_metas[-self._keep_checkpoint_max :]
        }
        if (
            self._export_config is not None
            and self._export_config.exporter_type == "best"
        ):
            best_ckpt_path, _ = best_checkpoint(
                self._model_dir, self._export_config, self._eval_result_filename
            )
            if best_ckpt_path is not None:
                protected.add(self._canonical_checkpoint_path(best_ckpt_path))
        with self._lock:
            protected.update(self._protected_checkpoints)
        for ckpt_path in ckpt_metas:
            if self._canonical_checkpoint_path(ckpt_path) not in protected:
                logger.info(f"Removing old checkpoint {ckpt_path}...")
                try:
                    shutil.rmtree(ckpt_path)
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"Failed to remove checkpoint {ckpt_path}: {e}")

    @staticmethod
    def _canonical_checkpoint_path(ckpt_path: str) -> str:
        return os.path.abspath(ckpt_path.rstrip(os.path.sep))


_DISTCP_RANK_RE = re.compile(r"__(\d+)_\d+\.distcp$")


def _ckpt_world_size(ckpt_dir: str) -> int:
    """Return the world size that wrote the distributed checkpoint.

    `ckpt_dir` should point at the directory that contains the per-rank
    `__<rank>_<part>.distcp` shard files (typically
    ``<model_dir>/model.ckpt-N/model``). The world size is one more than
    the highest rank found.
    """
    ranks: set = set()
    for name in os.listdir(ckpt_dir):
        m = _DISTCP_RANK_RE.match(name)
        if m:
            ranks.add(int(m.group(1)))
    if not ranks:
        raise RuntimeError(f"No .distcp files under {ckpt_dir}")
    return max(ranks) + 1


def _needs_mch_redistribution(model_ckpt_path: str, cur_world_size: int) -> bool:
    """Whether MCH (ZCH) state needs value-aware redistribution on load.

    Position-based ShardedTensor slicing is only safe when each saved
    per-rank value range lies entirely inside one current per-rank value
    range. For uniform row-wise sharding this holds iff
    ``saved_world_size % cur_world_size == 0``; otherwise the saved
    `_mch_remapped_ids_mapping` values fall outside the current local
    range and must be reassigned by `_redistribute_mch_state`.
    """
    if not os.path.exists(model_ckpt_path):
        return False
    try:
        saved_world_size = _ckpt_world_size(model_ckpt_path)
    except Exception as e:
        logger.warning(f"Failed to detect saved world size from {model_ckpt_path}: {e}")
        return False
    return saved_world_size != cur_world_size and saved_world_size % cur_world_size != 0


def _find_mch_modules(
    model: nn.Module,
) -> Dict[str, MCHManagedCollisionModule]:
    """Return {state_dict_prefix -> MCHManagedCollisionModule} for all MC modules."""
    out: Dict[str, MCHManagedCollisionModule] = {}
    for name, m in model.named_modules():
        if isinstance(m, MCHManagedCollisionModule):
            out[_strip_dmp_prefix(name)] = m
    return out


def _redistribute_mch_state(model: nn.Module) -> None:
    """Value-aware all-to-all redistribution of MCH (ZCH) state.

    Called between the normal DCP load and ``model.load_state_dict``, once
    each rank already holds a position-based slice of the saved global MCH
    buffers. Those entries may belong to any rank under the current world
    size's per-rank value ranges; we permute them via ``all_to_all_single``
    so every rank ends up owning exactly the entries whose remapped global
    value falls in its local range, preserving the (raw_id → embedding row)
    binding end-to-end with O(local_zch_size) extra memory per rank.

    ``model.load_state_dict``'s post-hook then sorts the new local buffers
    via ``MCHManagedCollisionModule.validate_state``/``_sort_mch_buffers``,
    so we do not need to sort here.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    mc_modules = _find_mch_modules(model)
    if not mc_modules:
        return

    cur_rank = dist.get_rank()
    world_size = dist.get_world_size()
    iinfo_max = torch.iinfo(torch.int64).max

    if cur_rank == 0:
        logger.warning(
            f"Redistributing MCH (ZCH) state via all_to_all_single across "
            f"{len(mc_modules)} MC modules."
        )

    for prefix, m in mc_modules.items():
        cps: int = m._zch_size
        local_offset: int = m._output_global_offset
        raw_ids_buf = m._buffers["_mch_sorted_raw_ids"]
        remapped_buf = m._buffers["_mch_remapped_ids_mapping"]
        local_dev = raw_ids_buf.device

        # Sharded per-slot eviction metadata (_mch_counts,
        # _mch_last_access_iter, ...). Non-persistent helpers like
        # _mch_slots and _delimiter have shape != [cps] so they are
        # filtered out.
        metadata_names = [
            name
            for name, buf in m._buffers.items()
            if name.startswith("_mch_")
            and name not in ("_mch_sorted_raw_ids", "_mch_remapped_ids_mapping")
            and name not in m._non_persistent_buffers_set
            and buf is not None
            and buf.dim() == 1
            and buf.shape[0] == cps
        ]

        # Filter valid entries.
        valid_mask = raw_ids_buf != iinfo_max
        raw_ids = raw_ids_buf[valid_mask]
        remapped = remapped_buf[valid_mask]
        metadata = {name: m._buffers[name][valid_mask] for name in metadata_names}

        # Destination rank for each valid entry = value-based bucket.
        dest_rank = (remapped // cps).to(torch.int64).clamp_(0, world_size - 1)

        # Sort by dest_rank so sends are contiguous per destination.
        perm = torch.argsort(dest_rank, stable=True)
        raw_ids = raw_ids[perm]
        remapped = remapped[perm]
        metadata = {name: t[perm] for name, t in metadata.items()}
        dest_rank = dest_rank[perm]

        # Exchange split sizes.
        send_counts = torch.bincount(dest_rank, minlength=world_size).to(torch.int64)
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts)
        send_split = send_counts.tolist()
        recv_split = recv_counts.tolist()
        n = int(recv_counts.sum().item())
        assert n <= cps, (
            f"MCH [{prefix}] rank {cur_rank}: received {n} > local zch_size {cps}"
        )

        def _a2a(
            send_tensor: torch.Tensor,
            n: int = n,
            recv_split: List[int] = recv_split,
            send_split: List[int] = send_split,
            local_dev: torch.device = local_dev,
        ) -> torch.Tensor:
            recv = torch.empty(n, dtype=send_tensor.dtype, device=local_dev)
            dist.all_to_all_single(
                recv,
                send_tensor.contiguous(),
                output_split_sizes=recv_split,
                input_split_sizes=send_split,
            )
            return recv

        raw_ids_recv = _a2a(raw_ids)
        remapped_recv = _a2a(remapped)
        metadata_recv = {name: _a2a(t) for name, t in metadata.items()}

        # Build new local buffer contents.
        new_raw = torch.full((cps,), iinfo_max, dtype=torch.int64, device=local_dev)
        new_raw[:n] = raw_ids_recv

        all_local = torch.arange(
            local_offset, local_offset + cps, dtype=torch.int64, device=local_dev
        )
        taken = torch.zeros(cps, dtype=torch.bool, device=local_dev)
        if n > 0:
            taken[remapped_recv - local_offset] = True
        unused = all_local[~taken]
        new_remapped = torch.empty(cps, dtype=torch.int64, device=local_dev)
        new_remapped[:n] = remapped_recv
        new_remapped[n:] = unused[: cps - n]

        # In-place copy so state_dict ShardedTensor wrappers pick up the
        # new values before the upcoming model.load_state_dict.
        raw_ids_buf.copy_(new_raw)
        remapped_buf.copy_(new_remapped)
        for name, recv in metadata_recv.items():
            new_meta = torch.zeros(cps, dtype=recv.dtype, device=local_dev)
            new_meta[:n] = recv
            m._buffers[name].copy_(new_meta)


def _parse_dynamicemb_key(key: str) -> Tuple[str, str]:
    """Return the native collection and table, or empty names for other keys."""
    match = re.fullmatch(
        r"([^/]+)\.(?:embeddings|embedding_bags)\.([^.*?\[\]]+)\.weight", key
    )
    if not match and "/" not in key:
        return "", ""
    if not match or os.path.isabs(match[2]):
        raise ValueError(f"Invalid DynamicEmb key: {key}")
    return "model." + match[1], match[2]


def _index_dynamicemb_files(
    collection_dir: Path, table_names: Optional[List[str]]
) -> Dict[str, Dict[str, Path]]:
    """Group selected checkpoint files by table name and file suffix."""
    allowed_tables = frozenset(table_names) if table_names is not None else None
    tables: Dict[str, Dict[str, Path]] = {}
    for path in collection_dir.rglob("*"):
        match = re.fullmatch(
            r"(.+)(_opt_args\.json|_(?:emb|counter)_\w+\.rank_.*)",
            str(path.relative_to(collection_dir)),
        )
        if match and (allowed_tables is None or match[1] in allowed_tables):
            tables.setdefault(match[1], {})[match[2]] = path
    return tables


def _prepare_dynamicemb_load_dir(
    checkpoint_dir: str,
    load_dir: Path,
    param_mapping: Dict[str, str],
    table_names_by_collection: Optional[Dict[str, List[str]]],
) -> Optional[Dict[str, List[str]]]:
    """Link mapped tables and INPUT_TILE twins for DynamicEmbLoad.

    Return the remaining collection filters. Mapped collections already
    apply their source filters when indexing the original checkpoint.
    """
    root = Path(checkpoint_dir).absolute()
    collection_dirs = {p.name: p for p in root.iterdir() if p.is_dir()}
    table_names_by_collection = table_names_by_collection or {}
    load_table_names = table_names_by_collection.copy()

    @lru_cache(maxsize=None)
    def source_tables(collection: str) -> Dict[str, Dict[str, Path]]:
        """Read each original collection at most once, even for swaps."""
        if collection not in collection_dirs:
            return {}
        return _index_dynamicemb_files(
            collection_dirs[collection], table_names_by_collection.get(collection)
        )

    def has_source(key: str) -> bool:
        """Check a user-side source before falling back to its training table."""
        collection, table_name = _parse_dynamicemb_key(key)
        return table_name in source_tables(collection)

    mapped_collections = {}
    for key in param_mapping:
        collection, table_name = _parse_dynamicemb_key(key)
        if not collection:
            continue
        source = _resolve_checkpoint_key(key, param_mapping, has_source)
        src_collection, src_table_name = _parse_dynamicemb_key(source)
        table_files = source_tables(src_collection).get(src_table_name, {})
        if table_files and not any(s.startswith("_emb_keys.") for s in table_files):
            raise RuntimeError(f"Incomplete DynamicEmb shards for {source}")
        if collection not in mapped_collections:
            mapped_collections[collection] = source_tables(collection).copy()
        # An absent explicit source must also hide any same-name table.
        mapped_collections[collection][table_name] = table_files

    if is_input_tile_emb():
        collections = collection_dirs.keys() | mapped_collections.keys()
        for base in collections:
            user = re.sub(r"\.(?:mc_)?(?:ebc|ec_dict)(?=\.|$)", r"\g<0>_user", base)
            if user == base:
                continue
            if user not in collections:
                collection_dirs[user] = Path(base)
                if base in table_names_by_collection and base not in mapped_collections:
                    load_table_names[user] = table_names_by_collection[base]
            elif base in mapped_collections or user in mapped_collections:
                base_tables = mapped_collections.get(base) or source_tables(base)
                user_tables = mapped_collections.get(user) or source_tables(user)
                mapped_collections[user] = {**base_tables, **user_tables}

    for collection in collection_dirs.keys() | mapped_collections.keys():
        dest = load_dir / collection
        tables = mapped_collections.get(collection)
        if tables is None:
            dest.symlink_to(collection_dirs[collection], target_is_directory=True)
            continue
        dest.mkdir()
        load_table_names.pop(collection, None)
        for table_name, table_files in tables.items():
            if "/" in table_name:
                (dest / table_name).parent.mkdir(parents=True, exist_ok=True)
            for suffix, path in table_files.items():
                (dest / (table_name + suffix)).symlink_to(path)
    return load_table_names or None


def restore_model(
    checkpoint_dir: str,
    model: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    ckpt_param_map_path: Optional[str] = None,
    error_on_missing_keys: bool = False,
    dense_ema: Optional[DenseEMA] = None,
    use_dense_ema: bool = False,
    load_dynamicemb: bool = True,
    before_dynamicemb_load: Optional[Callable[[nn.Module], None]] = None,
) -> None:
    """Restore model state.

    Cross-backend GenRec conversion requires complete, shape-matched LM weights
    even when error_on_missing_keys is False. Restore optimizer state only at
    an accumulation boundary when switching backends. Parameter remapping and
    partial restore remain available for non-LM and same-backend weights.

    Args:
        checkpoint_dir (str): easyrec model checkpoint dir.
        model (nn.Module): a EasyRec model.
        optimizer (optim.Optimizer, optional): a optimizer.
        ckpt_param_map_path (str, optional): file with target and source keys per line.
            Native DynamicEmb tables use the same weight keys as DCP.
            Missing sources leave target values unchanged in partial restores.
        error_on_missing_keys (bool): If True, raise RuntimeError when the
            model has states absent from the checkpoint instead of skipping
            them with a warning (which would leave them uninitialized).
        dense_ema: Dense EMA state to restore for continued training.
        use_dense_ema: Overlay Dense EMA parameters onto the restored model.
        load_dynamicemb: Restore native dynamic tables from the checkpoint.
        before_dynamicemb_load: optional callback invoked with ``model``
            immediately before a logical DynamicEmb import; a dense-only
            restore or an absent dynamic checkpoint never calls it.
    """
    from tzrec.utils.lm_checkpoint_util import CrossBackendLMRestorer

    is_local_rank_zero = int(os.environ.get("LOCAL_RANK", 0)) == 0
    if is_local_rank_zero:
        logger.info(f"Restoring checkpoint from {checkpoint_dir}...")
    if not os.path.exists(checkpoint_dir):
        raise RuntimeError(f"checkpoint_dir[{checkpoint_dir}] not exists.")

    meta_path = os.path.join(checkpoint_dir, CKPT_META_FILENAME)
    model_ckpt_path = os.path.join(checkpoint_dir, "model")
    optim_ckpt_path = os.path.join(checkpoint_dir, "optimizer")
    dense_ema_ckpt_path = os.path.join(checkpoint_dir, "dense_ema")

    cur_world_size = dist.get_world_size() if dist.is_initialized() else 1
    needs_mch_redistribution = _needs_mch_redistribution(
        model_ckpt_path, cur_world_size
    )

    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)

    lm_restorer: Optional[CrossBackendLMRestorer] = None
    planner = PartialLoadPlanner(
        ckpt_param_map_path=ckpt_param_map_path,
        skip_output_segments_tensor=needs_mch_redistribution,
    )
    if not meta.get("load_model", True):
        pass
    elif os.path.exists(model_ckpt_path):
        lm_restorer = CrossBackendLMRestorer.create_if_needed(
            model,
            model_ckpt_path,
            dense_ema_ckpt_path,
            use_dense_ema,
            planner.ckpt_param_map,
        )
        if is_local_rank_zero:
            logger.info(f"Restoring model state from {model_ckpt_path}...")
        state_dict = model.state_dict()
        if lm_restorer is not None:
            state_dict = lm_restorer.exclude_lm_state(state_dict)
        load(
            state_dict,
            checkpoint_id=model_ckpt_path,
            planner=planner,
        )
        if error_on_missing_keys and planner.skipped_keys:
            raise RuntimeError(
                f"checkpoint[{model_ckpt_path}] is missing "
                f"{len(planner.skipped_keys)} model states: "
                + ", ".join(sorted(planner.skipped_keys))
            )
        if needs_mch_redistribution:
            _redistribute_mch_state(model)
        model.load_state_dict(state_dict, strict=lm_restorer is None)
        if lm_restorer is not None:
            lm_restorer.restore_lm()
    else:
        raise RuntimeError(f"model_ckpt_path[{model_ckpt_path}] not exists.")

    planner.skip_output_segments_tensor = False
    if optimizer:
        if not meta.get("load_optim", True):
            pass
        elif os.path.exists(optim_ckpt_path):
            if is_local_rank_zero:
                logger.info(f"Restoring optimizer state from {optim_ckpt_path}...")
            state_dict = (
                optimizer.prepare_state_dict_for_load(
                    optim_ckpt_path, planner.ckpt_param_map
                )
                if isinstance(optimizer, TZRecOptimizer)
                else optimizer.state_dict()
            )
            load(state_dict, checkpoint_id=optim_ckpt_path, planner=planner)
            if lm_restorer is not None and state_dict.get("accumulation", {}).get(
                "position"
            ):
                raise ValueError(
                    "Cannot switch LM backends with pending gradients. "
                    "Use a checkpoint saved after a complete optimizer step."
                )
            optimizer.load_state_dict(state_dict)
            if lm_restorer is not None:
                lm_restorer.reset_lm_optimizer_state(optimizer)
                if is_local_rank_zero:
                    logger.warning(
                        f"Cross-backend GenRec restore ({lm_restorer.describe()}) "
                        "preserved all model weights and sparse/projection optimizer "
                        "states; LM optimizer states were reset."
                    )
        else:
            if is_local_rank_zero:
                logger.warning(f"optim_ckpt_path[{optim_ckpt_path}] not exists.")

    planner.warn_on_missing_keys = False
    if dense_ema is not None:
        dense_ema.reset()
        if lm_restorer is not None:
            if is_local_rank_zero:
                logger.warning(
                    f"Cross-backend GenRec restore ({lm_restorer.describe()}) reset "
                    "Dense EMA from restored parameters; EMA will restart from the "
                    "next optimizer step."
                )
        elif os.path.exists(dense_ema_ckpt_path):
            state_dict = dense_ema.state_dict()
            load(
                state_dict,
                checkpoint_id=dense_ema_ckpt_path,
                planner=planner,
            )
        else:
            if is_local_rank_zero:
                logger.warning(
                    f"Dense EMA checkpoint [{dense_ema_ckpt_path}] not found; "
                    "EMA will restart from the next optimizer step."
                )

    if use_dense_ema:
        if os.path.exists(dense_ema_ckpt_path):
            state_dict = dict(model.named_parameters())
            if lm_restorer is not None:
                # LM EMA weights were already loaded directly from dense_ema/.
                state_dict = lm_restorer.exclude_lm_state(state_dict)
            load(
                state_dict,
                checkpoint_id=dense_ema_ckpt_path,
                planner=planner,
            )
        elif is_local_rank_zero:
            logger.warning(
                f"Dense EMA checkpoint [{dense_ema_ckpt_path}] not found; "
                "using original model parameters."
            )

    if has_dynamicemb and load_dynamicemb:
        from dynamicemb.dump_load import DynamicEmbLoad

        dynamicemb_path = os.path.join(checkpoint_dir, "dynamicemb")
        if os.path.exists(dynamicemb_path):
            param_mapping = {
                key: source
                for key, source in planner.ckpt_param_map.items()
                if key != source
                and re.search(r"\.(?:embeddings|embedding_bags)\.[^.]+\.weight$", key)
            }
            load_table_names = meta.get("dynamicemb_load_table_names")
            context = (
                tempfile.TemporaryDirectory()
                if param_mapping or is_input_tile_emb()
                else nullcontext()
            )
            with context as load_dir:
                if load_dir is not None:
                    load_table_names = _prepare_dynamicemb_load_dir(
                        dynamicemb_path,
                        Path(load_dir),
                        param_mapping,
                        load_table_names,
                    )
                    dynamicemb_path = load_dir
                logger.info(
                    f"RANK[{os.environ.get('RANK', 0)}] restoring dynamic embedding..."
                )
                if before_dynamicemb_load is not None:
                    before_dynamicemb_load(model)
                DynamicEmbLoad(
                    dynamicemb_path,
                    model,
                    table_names=load_table_names,
                    optim=meta.get("dynamicemb_load_optim", optimizer is not None),
                    counter=True,
                )
            logger.info(
                f"RANK[{os.environ.get('RANK', 0)}] restore dynamic embedding finished."
            )


class _StreamingWriteMixin:
    """Mixin that streams DCP ``TORCH_SAVE`` tensors without retaining CPU copies.

    PyTorch DCP's ``_write_files_from_queue`` unconditionally stores every
    serialized CPU tensor in a local ``tensor_dict`` until the shard file is
    flushed and closed, and its default ``_OverlappingCpuLoader`` stages D2H
    copies in pinned ``CachingHostAllocator`` buffers (unreclaimable shmem).
    This mixin copies each tensor synchronously to CPU, writes it with
    ``torch.save``, and drops the reference immediately while keeping the
    standard single-file ``.distcp`` format unchanged.
    """

    fs: Any
    transforms: Any
    sync_files: bool

    def _stream_write_item(
        self,
        stream: io.IOBase,
        data: Any,
        write_item: WriteItem,
        storage_key: str,
    ) -> WriteResult:
        """Write one resolved item to ``stream`` and return its ``WriteResult``."""
        offset = stream.tell()
        transform_to, transform_descriptors = self.transforms.transform_save_stream(
            write_item, stream
        )
        if write_item.type == WriteItemType.BYTE_IO:
            if not isinstance(data, io.BytesIO):
                raise AssertionError("Data must be io.BytesIO for BYTE_IO write items")
            transform_to.write(data.getbuffer())
        else:
            if not isinstance(data, torch.Tensor):
                raise AssertionError(
                    "Data must be torch.Tensor for non-BYTE_IO write items"
                )
            torch.save(data, transform_to)
        transform_to.close()
        length = stream.tell() - offset
        return WriteResult(
            index=write_item.index,
            size_in_bytes=length,
            storage_data=_StorageInfo(
                storage_key,
                offset,
                length,
                transform_descriptors=transform_descriptors or None,
            ),
        )

    # NOTE: Relies on PyTorch 2.14's FileSystemWriter.write_data() and
    # FsspecWriter.write_data() dispatching through _write_data(planner, file_queue);
    # guarded by test_streaming_writer_releases_each_tensor_before_next.
    def _write_data(
        self,
        planner: SavePlanner,
        file_queue: queue.Queue,
    ) -> Future[List[WriteResult]]:
        """Stream queued write items into their target `.distcp` files."""
        results: List[WriteResult] = []
        while True:
            try:
                file_name, storage_key, write_items = file_queue.get_nowait()
            except queue.Empty:
                break
            bytes_items = [wi for wi in write_items if wi.type == WriteItemType.BYTE_IO]
            tensor_items = [
                wi for wi in write_items if wi.type != WriteItemType.BYTE_IO
            ]
            with self.fs.create_stream(file_name, "wb") as stream:
                for wi in bytes_items:
                    results.append(
                        self._stream_write_item(
                            stream,
                            planner.resolve_data(wi),
                            wi,
                            storage_key,
                        )
                    )
                for wi in tensor_items:
                    tensor = planner.resolve_data(wi).detach().cpu()
                    if tensor.untyped_storage().size() != tensor.nbytes:
                        tensor = tensor.clone()
                    results.append(
                        self._stream_write_item(stream, tensor, wi, storage_key)
                    )
                    del tensor
                if self.sync_files:
                    stream.flush()
                    try:
                        os.fsync(stream.fileno())
                    except (AttributeError, io.UnsupportedOperation) as e:
                        warnings.warn(
                            "fsync not supported for this stream, "
                            f"relying on flush(): {e}",
                            stacklevel=2,
                        )
        fut: Future[List[WriteResult]] = Future()
        fut.set_result(results)
        return fut


class _StreamingFileSystemWriter(_StreamingWriteMixin, FileSystemWriter):
    """Local/POSIX DCP writer that streams tensors without retaining CPU copies."""


_StreamingFsspecWriter: Optional[Any]
if FsspecWriter is not None:

    class _StreamingFsspecWriterImpl(_StreamingWriteMixin, FsspecWriter):
        """Fsspec DCP writer that streams tensors without retaining CPU copies."""

    _StreamingFsspecWriter = _StreamingFsspecWriterImpl
else:
    _StreamingFsspecWriter = None


def _create_streaming_writer(checkpoint_id: str) -> Optional[StorageWriter]:
    """Build a streaming DCP writer for ``checkpoint_id`` when supported."""
    if FileSystemWriter.validate_checkpoint_id(checkpoint_id):
        return _StreamingFileSystemWriter(
            checkpoint_id,
            single_file_per_rank=True,
            thread_count=1,
            per_thread_copy_ahead=0,
        )
    if (
        _StreamingFsspecWriter is not None
        and _StreamingFsspecWriter.validate_checkpoint_id(checkpoint_id)
    ):
        return _StreamingFsspecWriter(
            checkpoint_id,
            single_file_per_rank=True,
            thread_count=1,
            per_thread_copy_ahead=0,
        )
    return None


_DEFAULT_DCP_MAX_CHUNK_BYTES = 256 * 1024 * 1024


class _ChunkedSavePlanner(DefaultSavePlanner):
    """DCP save planner that splits oversized tensors into dim-0 row chunks.

    Streaming serialization alone still materializes one full ``WriteItem`` in
    host RAM during both save (``.cpu()``) and load (``torch.load``). Splitting
    tensors larger than ``max_chunk_bytes`` along dim 0 into standard
    ``WriteItemType.SHARD`` chunks bounds per-rank transient host RAM while
    preserving DCP metadata and resharding compatibility. Items that cannot be
    cleanly sliced along dim 0 (``BYTE_IO``, scalars or 1-row tensors, strided
    ``DTensor`` placements, or local shapes not matching chunk metadata) are
    emitted intact, rows wider than ``max_chunk_bytes`` are emitted one row per
    chunk, and concurrent saves on multi-GPU hosts scale by ``local_world_size``.

    Args:
        max_chunk_bytes: target maximum byte size per dim-0 chunk (a single
            row wider than this limit is emitted as a 1-row chunk).
        **kwargs: forwarded to ``DefaultSavePlanner``.
    """

    def __init__(
        self,
        max_chunk_bytes: int = _DEFAULT_DCP_MAX_CHUNK_BYTES,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if max_chunk_bytes <= 0:
            raise ValueError(f"max_chunk_bytes must be positive, got {max_chunk_bytes}")
        self._max_chunk_bytes = max_chunk_bytes
        self._chunk_slices: Dict[
            Tuple[str, Tuple[int, ...]], Tuple[MetadataIndex, int, int]
        ] = {}

    def _split_write_item(self, write_item: WriteItem) -> List[WriteItem]:
        """Split ``write_item`` along dim 0 when its chunk exceeds the cap."""
        if (
            write_item.type == WriteItemType.BYTE_IO
            or write_item.tensor_data is None
            or write_item.tensor_data.chunk is None
        ):
            return [write_item]

        chunk = write_item.tensor_data.chunk
        sizes = chunk.sizes
        offsets = chunk.offsets
        if len(sizes) == 0 or sizes[0] <= 1 or len(offsets) != len(sizes):
            return [write_item]

        # Strided DTensor placements do not map contiguous local dim-0 slices
        # onto contiguous global offsets.
        state_obj = self.state_dict.get(write_item.index.fqn)
        if isinstance(state_obj, DTensor) and any(
            getattr(p, "split_factor", 1) != 1 for p in state_obj.placements
        ):
            return [write_item]

        raw = self.lookup_object(write_item.index)
        if not isinstance(raw, torch.Tensor) or tuple(raw.shape) != tuple(sizes):
            return [write_item]

        row_bytes = math.prod(sizes[1:]) * raw.element_size()
        if row_bytes <= 0 or sizes[0] * row_bytes <= self._max_chunk_bytes:
            return [write_item]

        rows_per_chunk = max(1, self._max_chunk_bytes // row_bytes)

        sub_items: List[WriteItem] = []
        for local_start in range(0, sizes[0], rows_per_chunk):
            chunk_rows = min(rows_per_chunk, sizes[0] - local_start)
            sub_offsets = torch.Size((offsets[0] + local_start, *offsets[1:]))
            sub_sizes = torch.Size((chunk_rows, *sizes[1:]))
            sub_chunk = ChunkStorageMetadata(offsets=sub_offsets, sizes=sub_sizes)
            sub_index = MetadataIndex(fqn=write_item.index.fqn, offset=sub_offsets)
            sub_items.append(
                WriteItem(
                    index=sub_index,
                    type=WriteItemType.SHARD,
                    tensor_data=replace(write_item.tensor_data, chunk=sub_chunk),
                )
            )
            self._chunk_slices[(write_item.index.fqn, tuple(sub_offsets))] = (
                write_item.index,
                local_start,
                chunk_rows,
            )
        return sub_items

    def create_local_plan(self) -> SavePlan:
        """Build the local save plan with oversized tensors split into chunks."""
        self._chunk_slices.clear()
        plan = super().create_local_plan()
        items: List[WriteItem] = []
        for wi in plan.items:
            items.extend(self._split_write_item(wi))
        self.plan = replace(plan, items=items)
        return self.plan

    def resolve_data(self, write_item: WriteItem) -> Any:
        """Resolve a write item, slicing only the requested chunk when split."""
        if write_item.index.offset is not None:
            key = (write_item.index.fqn, tuple(write_item.index.offset))
            chunk_slice = self._chunk_slices.get(key)
            if chunk_slice is not None:
                orig_index, local_start, chunk_rows = chunk_slice
                tensor = self.lookup_object(orig_index)
                return self.transform_object(
                    write_item, tensor.narrow(0, local_start, chunk_rows)
                )
        return super().resolve_data(write_item)


def _save_dcp(
    state_dict: Dict[str, Any],
    checkpoint_id: str,
    max_chunk_bytes: Optional[int] = None,
) -> None:
    """Save ``state_dict`` via DCP with streaming writes and chunked tensors."""
    chunk_bytes = (
        _DEFAULT_DCP_MAX_CHUNK_BYTES if max_chunk_bytes is None else max_chunk_bytes
    )
    save(
        state_dict,
        checkpoint_id=checkpoint_id,
        storage_writer=_create_streaming_writer(checkpoint_id),
        planner=_ChunkedSavePlanner(max_chunk_bytes=chunk_bytes),
    )


def save_model(
    checkpoint_dir: str,
    model: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    dense_ema: Optional[DenseEMA] = None,
) -> None:
    """Save model state.

    DCP state (``model``, ``optimizer``, ``dense_ema``) is streamed one chunk
    at a time (default 256 MiB per dim-0 chunk) to bound host memory while
    keeping the standard DCP on-disk format unchanged.

    Args:
        checkpoint_dir (str): easyrec model checkpoint dir.
        model (nn.Module): a EasyRec model.
        optimizer (optim.Optimizer, optional): a optimizer.
        dense_ema: Dense EMA state to save.
    """
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        logger.info(f"Saving checkpoint to {checkpoint_dir}...")
    _save_dcp(model.state_dict(), os.path.join(checkpoint_dir, "model"))
    if optimizer:
        _save_dcp(optimizer.state_dict(), os.path.join(checkpoint_dir, "optimizer"))
    if dense_ema is not None:
        _save_dcp(dense_ema.state_dict(), os.path.join(checkpoint_dir, "dense_ema"))
    # DynamicEmbDump enters a CUDA barrier before inspecting the model.
    # Keep all accelerator ranks participating, even those without local tables.
    if has_dynamicemb and (torch.cuda.is_available() or get_dynamicemb_modules(model)):
        from dynamicemb.dump_load import DynamicEmbDump

        DynamicEmbDump(
            os.path.join(checkpoint_dir, "dynamicemb"),
            model,
            optim=optimizer is not None,
            counter=True,
        )
    # save model plan
    if hasattr(model, "_plan") and model._plan is not None:
        if int(os.environ.get("RANK", 0)) == 0:
            plan = {}
            for module_path, module_plan in model._plan.plan.items():
                plan[module_path] = {}
                for param_name, param_sharding in module_plan.items():
                    plan[module_path][param_name] = {
                        "sharding_type": param_sharding.sharding_type,
                        "compute_kernel": param_sharding.compute_kernel,
                        "ranks": param_sharding.ranks,
                    }
            with open(os.path.join(checkpoint_dir, "plan"), "w") as f:
                json.dump(plan, f)


DATALOADER_CKPT_FILENAME = "dataloader_state.json"
CKPT_SUCCESS_FILENAME = "_SUCCESS"
CKPT_META_FILENAME = "meta"
# reserved dataloader_state key: last checkpoint's event-time watermark (seconds);
# no ":" so per-source consumers skip it.
DATA_TS_WATERMARK = "__data_ts_watermark__"
# reserved dataloader_state key: number of completed data passes; resume
# continues the epoch budget from here. no ":" so per-source consumers skip it.
EPOCHS_COMPLETED = "__epochs_completed__"
LR_SCHEDULER_CKPT_FILENAME = "lr_scheduler.json"


def save_lr_schedulers(checkpoint_dir: str, schedulers: List[BaseLR]) -> None:
    """Save one entry per scheduler; rank 0 writes for everyone.

    Every rank steps its schedulers in lockstep, so one recorded position
    describes them all. Each entry holds the class name and, under ``state``,
    only ``last_epoch``: the schedule itself is rebuilt from pipeline.config on
    every launch, and recording it would only create something a restore could
    wrongly prefer over the live configuration.

    Args:
        checkpoint_dir: directory of the checkpoint.
        schedulers: learning rate schedulers to save.
    """
    if int(os.environ.get("RANK", 0)) != 0:
        return
    states = [
        {
            "type": type(scheduler).__name__,
            "state": {"last_epoch": scheduler.last_epoch},
        }
        for scheduler in schedulers
    ]
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, LR_SCHEDULER_CKPT_FILENAME)
    # written in place like the dataloader state beside it: model_dir may be an
    # fsspec URI, where only the patched helpers in filesystem_util work and
    # os.replace does not, so an epoch-boundary refresh overwrites, not renames.
    with open(path, "w") as f:
        json.dump(states, f)


def restore_lr_schedulers(checkpoint_dir: str, schedulers: List[BaseLR]) -> None:
    """Restore each scheduler's position from the state the checkpoint recorded.

    Only the position was recorded, so only it comes back; the schedule itself
    is this run's configuration. A checkpoint written before this existed
    records none, which is not an error -- there is simply nothing to restore,
    and the configured schedule starts from the beginning. Reconstructing a
    position from the checkpoint's step counter instead would be a guess, not
    a restore: a resume that ran with ``--ignore_restore_lr_scheduler`` advances
    the step counter while deliberately holding the schedule back, so the two
    can differ by a wide margin.

    Args:
        checkpoint_dir: directory of the checkpoint.
        schedulers: learning rate schedulers to restore, in save order.
    """
    path = os.path.join(checkpoint_dir, LR_SCHEDULER_CKPT_FILENAME)
    if not os.path.exists(path):
        logger.warning(
            f"{checkpoint_dir} has no LR scheduler state; the configured schedule "
            "starts from the beginning."
        )
        return
    with open(path) as f:
        states = json.load(f)
    saved_types = [state["type"] for state in states]
    live_types = [type(scheduler).__name__ for scheduler in schedulers]
    if saved_types != live_types:
        raise ValueError(
            f"Restored LR scheduler types/order do not match: checkpoint has "
            f"{saved_types}, this run builds {live_types}. Pass "
            "--ignore_restore_lr_scheduler to start the new schedule fresh."
        )
    for scheduler, state in zip(schedulers, states):
        scheduler.load_state_dict(state["state"])
    logger.info(f"Restored LR schedulers from {checkpoint_dir}.")


def save_meta(
    checkpoint_dir: str,
    step: int,
    data_ts: Optional[float] = None,
    completed_partition: Optional[str] = None,
) -> None:
    """Describe a checkpoint in its meta file.

    Records the step, the consumed event-time when the data source has one, and
    the CHECKPOINT_TAG label when set, alongside whatever restore-relevant keys
    a converted checkpoint already carries.

    Args:
        checkpoint_dir: directory of the checkpoint.
        step: step of the checkpoint.
        data_ts: quorum event-time (seconds) of the consumed data, if any.
        completed_partition: last fully trained ODPS partition group, if any.
    """
    if int(os.environ.get("RANK", 0)) == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        meta: Dict[str, Any] = {"step": step}
        if data_ts is not None:
            meta["data_ts"] = data_ts
        if completed_partition is not None:
            meta["completed_partition"] = completed_partition
        tag = env_util.checkpoint_tag()
        if tag:
            meta["tag"] = tag
        with open(os.path.join(checkpoint_dir, CKPT_META_FILENAME), "w") as f:
            json.dump(meta, f)


def save_success_marker(checkpoint_dir: str) -> None:
    """Mark a checkpoint as completely written.

    Schedulers that poll a model directory need to tell a finished checkpoint
    from one still being written. The marker is empty and written last, after
    every rank has finished its shards and after every other file in the
    checkpoint, so its presence alone means the whole checkpoint is readable --
    do not write anything into it, and do not move this call earlier.

    Args:
        checkpoint_dir: directory of the checkpoint to mark.
    """
    if dist.is_initialized():
        dist.barrier()
    if int(os.environ.get("RANK", 0)) == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        marker_path = os.path.join(checkpoint_dir, CKPT_SUCCESS_FILENAME)
        with open(marker_path, "w"):
            pass
        logger.info(f"Saved checkpoint success marker to {marker_path}")


def save_dataloader_state(
    checkpoint_dir: str,
    dataloader_state: Dict[str, Any],
) -> None:
    """Save dataloader state, aggregating from all ranks first.

    This function aggregates checkpoint states from all ranks by taking
    the maximum consumed row for each source, then rank 0 writes the
    merged state to a JSON file.

    Args:
        checkpoint_dir: Directory to save the checkpoint state.
        dataloader_state: Local checkpoint state {source_key: max_consumed_row}.
    """
    # All-gather states from all ranks
    if dist.is_initialized():
        world_size = dist.get_world_size()
        all_states = [None] * world_size
        dist.all_gather_object(all_states, dataloader_state)

        # Merge by taking max for each key
        merged_state: Dict[str, Any] = {}
        for state in all_states:
            if state:
                for key, value in state.items():
                    if key in merged_state:
                        merged_state[key] = max(merged_state[key], value)
                    else:
                        merged_state[key] = value
    else:
        merged_state = dataloader_state

    # Only rank 0 writes to file
    if int(os.environ.get("RANK", 0)) == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(checkpoint_dir, DATALOADER_CKPT_FILENAME)
        with open(ckpt_path, "w") as f:
            json.dump(merged_state, f, indent=2)
        logger.info(f"Saved dataloader state to {ckpt_path}")


def restore_dataloader_state(
    checkpoint_dir: str,
) -> Optional[Dict[str, Any]]:
    """Restore dataloader checkpoint state from file.

    Args:
        checkpoint_dir: Directory containing the checkpoint state file.

    Returns:
        dataloader state dict {source_key: max_consumed_row}, or None if not found.
    """
    ckpt_path = os.path.join(checkpoint_dir, DATALOADER_CKPT_FILENAME)
    if not os.path.exists(ckpt_path):
        logger.info(f"No dataloader state found at {ckpt_path}")
        return None

    with open(ckpt_path, "r") as f:
        state = json.load(f)

    is_local_rank_zero = int(os.environ.get("LOCAL_RANK", 0)) == 0
    if is_local_rank_zero:
        logger.info(f"Restored dataloader state from {ckpt_path}")
    return state


def update_dataloder_state(
    dataloader_state: Dict[str, Any],
    checkpoint_info: Optional[Dict[str, int]],
) -> None:
    """Merge batch's checkpoint_info into dataloader_state by taking max per key.

    This updates dataloader_state in-place.

    Args:
        dataloader_state: Accumulated dataloader state to update.
        checkpoint_info: Checkpoint info from current batch, or None.
    """
    if checkpoint_info is None:
        return

    for key, value in checkpoint_info.items():
        if key in dataloader_state:
            dataloader_state[key] = max(dataloader_state[key], value)
        else:
            dataloader_state[key] = value


def should_save_on_timestamp(
    data_ts_s: float,
    last_ckpt_ts_s: Optional[float],
    interval_s: int,
    target_ts_list: List[int],
) -> bool:
    """Decide whether to save a checkpoint based on consumed event-time.

    Drives event-time checkpointing from the data timestamp (e.g. the kafka
    message timestamp surfaced on ``Batch.data_timestamp``). Two triggers:

    * interval: a boundary ``floor(ts / interval_s)`` -- aligned to the Unix
      epoch (wall-clock), NOT to training epochs -- has been crossed since the
      last save.
    * targets: the consumed event-time has crossed an absolute target.

    Args:
        data_ts_s: current consumed event-time (Unix-epoch seconds), already
            reconciled across ranks.
        last_ckpt_ts_s: event-time at the last save, or None when no reference
            has been established yet (first batch / just restored). When None
            this returns False so the caller only initializes the reference
            instead of saving.
        interval_s: event-time interval in seconds, boundaries aligned to the
            Unix epoch; 0 disables the interval trigger.
        target_ts_list: absolute event-time targets (Unix-epoch seconds); a save
            fires once when the consumed event-time crosses each target.

    Returns:
        True if a checkpoint should be saved for this event-time.
    """
    # No reference yet: only initialize, never save on the first observed batch.
    if last_ckpt_ts_s is None:
        return False
    # Unix-epoch-aligned interval boundary crossed since the last save.
    if interval_s > 0 and int(data_ts_s // interval_s) > int(
        last_ckpt_ts_s // interval_s
    ):
        return True
    # Any absolute target crossed within (last_ckpt_ts_s, data_ts_s].
    for target in target_ts_list:
        if last_ckpt_ts_s < target <= data_ts_s:
            return True
    return False


def quorum_event_time(local_ts_list: List[float], quorum: float) -> Optional[float]:
    """Reconcile per-worker consumed event-times into one global event-time.

    Returns the event-time that at least ``quorum`` fraction of the workers have
    reached -- i.e. the ``(1 - quorum)`` upper quantile of the per-worker values:
    the largest ``T`` such that at least ``ceil(quorum * m)`` of the ``m`` values
    are ``>= T``. ``quorum=1.0`` -> min (all workers past ``T``); ``quorum`` near
    0 -> max (any one worker). Using a quantile makes the default (0.5) robust to
    a single outlier/garbage timestamp.

    A worker without a timestamp carries the -1.0 sentinel, which sorts low and so
    counts as "not past" -- the quorum is over all workers; the result is negative
    when too few have a real timestamp.

    Args:
        local_ts_list: per-worker event-times (seconds), -1.0 for workers without
            one.
        quorum: fraction of workers in (0, 1].

    Returns:
        The reconciled event-time, or None when ``local_ts_list`` is empty.
    """
    vals = sorted(local_ts_list)
    m = len(vals)
    if m == 0:
        return None
    # epsilon guards float overshoot (e.g. 0.1 * 10 -> 1.0000000001 -> ceil 2)
    k = max(1, min(m, math.ceil(quorum * m - 1e-9)))
    return vals[m - k]


def list_distcp_param(checkpoint_dir: str) -> List[str]:
    """List distributed checkpoint parameter names."""
    meta_paths = []
    if os.path.exists(os.path.join(checkpoint_dir, ".metadata")):
        meta_paths.append(checkpoint_dir)
    else:
        if os.path.exists(os.path.join(checkpoint_dir, "model", ".metadata")):
            meta_paths.append(os.path.join(checkpoint_dir, "model"))
        if os.path.exists(os.path.join(checkpoint_dir, "optimizer", ".metadata")):
            meta_paths.append(os.path.join(checkpoint_dir, "optimizer"))
    if len(meta_paths) == 0:
        raise RuntimeError(f"Can't find distribute checkpoint in {checkpoint_dir}")

    param_names = []
    for meta_path in meta_paths:
        reader = FileSystemReader(path=meta_path)
        meta = reader.read_metadata()
        logger.info(f"Params in {meta_path}:")
        for k, v in meta.state_dict_metadata.items():
            if isinstance(v, TensorStorageMetadata):
                param_names.append(k)
                logger.info(f"{k}: {v.size}")
    return param_names
