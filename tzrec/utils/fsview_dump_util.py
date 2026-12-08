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

"""Dump a FeatureDB DynamicEmbedding FeatureView and merge with baseline NPZs."""

import contextlib
import copy
import datetime
import inspect
import json
import os
import re
import shutil
import socket
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
import torch.distributed as dist

from tzrec.protos.train_pb2 import DeltaEmbeddingQuantType
from tzrec.utils import config_util, filesystem_util, npz_util
from tzrec.utils.feature_store_uploader import (
    FEATURE_STORE_EMBEDDING_TYPE_FLOAT,
    FEATURE_STORE_EMBEDDING_TYPE_UINT8,
    FeatureStoreUploadSettings,
    FeatureStoreWriter,
)
from tzrec.utils.logging_util import logger
from tzrec.utils.quant_util import (
    DISTRIBUTED_SPARSE_QUANT_SCALE_OFFSET_BYTES,
    DISTRIBUTED_SPARSE_QUANT_STORAGE_DTYPE,
    DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS,
    distributed_quantize_embeddings,
)
from tzrec.utils.sparse_embedding_contract import SPARSE_EMBEDDING_INVALID_KEY

SPARSE_FS_DUMP_DIR = "sparse_fs_dump"
VERSIONS_DIR = "versions"
CURRENT_JSON = "current.json"
META_JSON = "fsview_dump_meta.json"
READY_FILE = "READY"
FEATURE_STORE_SCORE_FIELD = "score"
FEATURE_STORE_SCORE_FIELDS = ("score", "scores")

_DEFAULT_READ_TIMEOUT_SECS = 600
_DEFAULT_READ_CHUNK_SIZE_MB = 64
_BYTES_PER_MIB = 1024 * 1024
_REMOTE_COPY_BUFFER_BYTES = 8 * _BYTES_PER_MIB
_DEFAULT_KEEP_VERSIONS = 3
_STALE_INCOMPLETE_VERSION_SECS = 3600
_VERSION_TIME_FORMAT = "%Y%m%d%H%M%S"
_STATIC_NPZ_PATTERN = re.compile(r"^sparse_embeddings-\d+-of-\d+\.npz$")
_DYNAMIC_NPZ_PATTERN = re.compile(r"^sparse_dynamic_embedding-\d+-of-\d+\.npz$")
_INT64_MAX = int(np.iinfo(np.int64).max)
_NP_TO_TORCH_DTYPE = {
    np.dtype(np.uint8): torch.uint8,
    np.dtype(np.float16): torch.float16,
    np.dtype(np.float32): torch.float32,
}


@dataclass(frozen=True)
class _TableSpec:
    """Validated sparse table schema derived from baseline metadata."""

    index: int
    name: str
    is_dynamic: bool
    dimension: int
    row_cols: int
    row_bytes: int
    storage_dtype: np.dtype
    num_embeddings: int
    key_name: str
    value_name: str
    score_name: str
    default_value_name: str
    quantized: bool


@dataclass(frozen=True)
class _DynamicShardStats:
    """Per-shard, per-table surviving and touched key counts."""

    live_rows: int
    touched_count: int = 0


@dataclass(frozen=True)
class _StaticShardUpdates:
    """Per-shard, per-table static key/value updates."""

    keys: np.ndarray
    values: np.ndarray


def _utc_now() -> str:
    """Return current UTC time as an ISO-8601 string."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _atomic_write_text(path: str, content: str) -> None:
    """Atomically write text via a PID-scoped sibling temp file."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w") as f:
            f.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _atomic_write_json(
    path: str, data: Mapping[str, Any], *, indent: int = 2, sort_keys: bool = True
) -> None:
    """Atomically serialize a JSON object to *path*."""
    _atomic_write_text(
        path, json.dumps(data, indent=indent, sort_keys=sort_keys) + "\n"
    )


def _read_current_version(current_path: str) -> Optional[str]:
    """Return the version currently published in *current_path*, if readable."""
    try:
        with open(current_path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    version = data.get("version")
    return version if isinstance(version, str) and version else None


def _allocate_dump_version(
    versions_root: str,
    current_path: str,
    now: Optional[datetime.datetime] = None,
    existing_versions: Optional[Sequence[str]] = None,
) -> str:
    """Allocate a strictly monotonic timestamp version directory name."""
    now = now or datetime.datetime.now()
    dt = now
    taken = set(existing_versions or ())
    last_version = _read_current_version(current_path)
    if last_version:
        try:
            last_dt = datetime.datetime.strptime(last_version, _VERSION_TIME_FORMAT)
            if dt <= last_dt:
                dt = last_dt + datetime.timedelta(seconds=1)
        except ValueError:
            pass
    while True:
        candidate = dt.strftime(_VERSION_TIME_FORMAT)
        if candidate not in taken and not os.path.exists(
            os.path.join(versions_root, candidate)
        ):
            return candidate
        dt = dt + datetime.timedelta(seconds=1)


def _is_temp_artifact_name(name: str) -> bool:
    """Return True if *name* is a staging/temp file or directory."""
    return ".tmp." in name or name.endswith(".tmp") or ".part." in name


def _prune_old_versions(
    dump_root: str,
    versions_root: str,
    keep_versions: int,
    active_version: str,
    stale_incomplete_secs: float = _STALE_INCOMPLETE_VERSION_SECS,
) -> None:
    """Sweep stale temp artifacts and prune READY versions beyond *keep_versions*."""
    now_ts = time.time()
    own_tmp_suffix = f".tmp.{os.getpid()}"
    for base in (dump_root, versions_root):
        try:
            entries = os.listdir(base)
        except FileNotFoundError:
            continue
        for name in entries:
            if not _is_temp_artifact_name(name) or name.endswith(own_tmp_suffix):
                continue
            path = os.path.join(base, name)
            try:
                age_secs = max(0.0, now_ts - os.path.getmtime(path))
                if age_secs < stale_incomplete_secs:
                    continue
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
            except OSError as exc:
                logger.warning("Failed to remove stale dump tmp %s: %s", path, exc)

    try:
        entries = os.listdir(versions_root)
    except FileNotFoundError:
        return

    ready_dirs: List[str] = []
    for name in sorted(entries):
        if _is_temp_artifact_name(name):
            continue
        path = os.path.join(versions_root, name)
        if not os.path.isdir(path):
            continue
        if os.path.isfile(os.path.join(path, READY_FILE)):
            ready_dirs.append(path)
            continue
        if name == active_version:
            continue
        try:
            latest_mtime = os.path.getmtime(path)
            for child in os.listdir(path):
                with contextlib.suppress(OSError):
                    latest_mtime = max(
                        latest_mtime, os.path.getmtime(os.path.join(path, child))
                    )
            age_secs = max(0.0, now_ts - latest_mtime)
            if age_secs >= stale_incomplete_secs:
                shutil.rmtree(path)
                logger.info("Removed stale incomplete dump directory: %s", path)
        except OSError as exc:
            logger.warning(
                "Failed to remove incomplete dump directory %s: %s", path, exc
            )

    if keep_versions <= 0 or len(ready_dirs) <= keep_versions:
        return
    for path in ready_dirs[:-keep_versions]:
        if os.path.basename(path) == active_version:
            continue
        try:
            shutil.rmtree(path)
            logger.info("Pruned old sparse_fs_dump version: %s", path)
        except OSError as exc:
            logger.warning("Failed to prune old dump version %s: %s", path, exc)


def _list_sorted_npz_files(sparse_dir: str, pattern: re.Pattern[str]) -> List[str]:
    """List full paths of sorted NPZ files in *sparse_dir* matching *pattern*."""
    if not os.path.isdir(sparse_dir):
        return []
    names = sorted(
        name
        for name in os.listdir(sparse_dir)
        if pattern.match(name) and os.path.isfile(os.path.join(sparse_dir, name))
    )
    return [os.path.join(sparse_dir, name) for name in names]


def _has_non_empty_npz(npz_files: Sequence[str]) -> bool:
    """Return True if at least one NPZ archive contains a .npy array entry."""
    for path in npz_files:
        with zipfile.ZipFile(path, "r") as zf:
            if any(name.endswith(".npy") for name in zf.namelist()):
                return True
    return False


def _parse_table_specs(
    base_emb_meta: Mapping[str, Any], is_quantized: bool
) -> Dict[str, _TableSpec]:
    """Validate sparse_embedding.json entries and construct per-table specs."""
    expected_quant_format = DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS[0]
    table_specs: Dict[str, _TableSpec] = {}
    for idx, (name, meta) in enumerate(base_emb_meta.items()):
        dim = int(meta["dimension"])
        shape = meta["shape"]
        if len(shape) != 2 or int(shape[1]) != dim:
            raise ValueError(
                f"Baseline table {name!r} has invalid shape {shape} for dim={dim}"
            )
        dtype_str = str(meta["dtype"])
        is_dynamic = bool(meta.get("is_dynamic", False))
        if is_quantized:
            if dtype_str != expected_quant_format:
                raise ValueError(
                    f"Quantization mismatch for baseline table {name!r}: config "
                    f"uses INT8 ({expected_quant_format}) but sparse_embedding.json "
                    f"has dtype={dtype_str!r}"
                )
            if meta.get("storage_dtype") != DISTRIBUTED_SPARSE_QUANT_STORAGE_DTYPE:
                raise ValueError(
                    f"Quantized baseline table {name!r} must declare "
                    f"storage_dtype={DISTRIBUTED_SPARSE_QUANT_STORAGE_DTYPE!r}"
                )
            row_cols = dim + DISTRIBUTED_SPARSE_QUANT_SCALE_OFFSET_BYTES
            row_bytes = int(meta.get("row_bytes", row_cols))
            if row_bytes != row_cols or row_bytes % 2 != 0:
                raise ValueError(
                    f"Quantized baseline table {name!r} has invalid "
                    f"row_bytes={row_bytes}"
                )
            storage_dtype = np.dtype(np.uint8)
        else:
            if dtype_str not in ("float32", "float16"):
                raise ValueError(
                    f"Quantization mismatch for baseline table {name!r}: config "
                    f"uses unquantized float deltas (expected float32 or float16) "
                    f"but sparse_embedding.json has dtype={dtype_str!r}"
                )
            storage_dtype = (
                np.dtype(np.float32) if dtype_str == "float32" else np.dtype(np.float16)
            )
            row_cols = dim
            expected_row_bytes = dim * storage_dtype.itemsize
            row_bytes = int(meta.get("row_bytes", expected_row_bytes))
            if row_bytes != expected_row_bytes:
                raise ValueError(
                    f"{dtype_str} baseline table {name!r} has invalid "
                    f"row_bytes={row_bytes}, expected {expected_row_bytes}"
                )

        key_name = str(meta.get("key_name", ""))
        value_name = str(meta.get("value_name", ""))
        score_name = str(meta.get("score_name", ""))
        default_value_name = str(meta.get("default_value_name", ""))
        if is_dynamic and (not key_name or not value_name or not score_name):
            raise ValueError(
                f"Dynamic baseline table {name!r} is missing key/value/score "
                "entry names"
            )
        table_specs[name] = _TableSpec(
            index=idx,
            name=name,
            is_dynamic=is_dynamic,
            dimension=dim,
            row_cols=row_cols,
            row_bytes=row_bytes,
            storage_dtype=storage_dtype,
            num_embeddings=int(shape[0]),
            key_name=key_name,
            value_name=value_name,
            score_name=score_name,
            default_value_name=default_value_name,
            quantized=is_quantized,
        )
    return table_specs


def _infer_sparse_metadata_from_config(
    pipeline_config: Any,
    working_model_dir: str,
    is_quantized: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Derive sparse_embedding.json and sparse_features.json from pipeline_config."""
    from collections import defaultdict

    from torchrec.distributed.planner.types import ParameterConstraints
    from torchrec.types import DataType

    from tzrec.acc import utils as acc_utils
    from tzrec.main import _compile_prompt, _create_features, _create_model
    from tzrec.models.genrec_model import BaseGenRecModel, GenRecFrontEnd
    from tzrec.models.match_model import (
        MatchModel,
        MatchTower,
        MatchTowerWoEG,
        TowerWoEGWrapper,
        TowerWrapper,
    )
    from tzrec.models.model import ScriptWrapper
    from tzrec.models.tdm import TDM, TDMEmbedding
    from tzrec.modules.embedding import EmbeddingGroup
    from tzrec.utils import checkpoint_util, dynamicemb_util
    from tzrec.utils.export_util import (
        _get_sparse_table_to_embedding_info,
        _get_zch_export_tables,
        ensure_input_tile_for_distributed_embedding,
    )

    acc_json_path = os.path.join(working_model_dir, "model_acc.json")
    explicit_input_tile: Optional[str] = None
    if os.path.isfile(acc_json_path):
        with open(acc_json_path) as f:
            acc_cfg = json.load(f)
        if isinstance(acc_cfg, dict):
            dist_quant = str(acc_cfg.get("DIST_QUANT", "")).strip().upper()
            acc_is_quant = dist_quant == "INT8"
            if acc_is_quant != is_quantized:
                raise ValueError(
                    f"Quantization mismatch between model_acc.json "
                    f"(DIST_QUANT={dist_quant!r}) and delta_embedding_dump_config "
                    f"(is_quantized={is_quantized})"
                )
            if "INPUT_TILE" in acc_cfg and acc_cfg["INPUT_TILE"] is not None:
                explicit_input_tile = str(acc_cfg["INPUT_TILE"])

    _, base_tile = ensure_input_tile_for_distributed_embedding(
        pipeline_config,
        use_distributed_embedding=True,
        input_tile=explicit_input_tile,
    )
    with acc_utils.export_env_scope(
        use_distributed_embedding=True,
        input_tile=base_tile,
        world_size=1,
        rank=0,
    ):
        features = _create_features(
            list(pipeline_config.feature_configs), pipeline_config.data_config
        )
        compiled_prompt = _compile_prompt(pipeline_config, features)

    _, model_input_tile = ensure_input_tile_for_distributed_embedding(
        pipeline_config,
        features=features,
        use_distributed_embedding=True,
        input_tile=explicit_input_tile,
    )
    model_oneof = pipeline_config.model_config.WhichOneof("model")
    create_input_tile = "0" if model_oneof == "match_model" else model_input_tile
    is_genrec = model_oneof == "genrec_causal_lm_model" or pipeline_config.HasField(
        "prompt_config"
    )

    @contextlib.contextmanager
    def _metadata_only_dynamicemb_scope() -> Iterator[None]:
        """Stub dynamicemb constraints when inspecting metadata without dynamicemb."""
        if dynamicemb_util.has_dynamicemb:
            yield
            return
        orig_builder = dynamicemb_util.build_dynamicemb_constraints

        def _stub_constraints(
            dynamicemb_cfg: Any, emb_config: Any
        ) -> ParameterConstraints:
            """Return minimal planner constraints without requiring dynamicemb."""
            del dynamicemb_cfg, emb_config
            return ParameterConstraints(pooling_factors=[1.0])

        dynamicemb_util.build_dynamicemb_constraints = _stub_constraints
        try:
            yield
        finally:
            dynamicemb_util.build_dynamicemb_constraints = orig_builder

    dev_ctx: Any = torch.device("meta") if is_genrec else contextlib.nullcontext()
    with (
        dev_ctx,
        _metadata_only_dynamicemb_scope(),
        acc_utils.export_env_scope(
            use_distributed_embedding=True,
            input_tile=create_input_tile,
            world_size=1,
            rank=0,
        ),
    ):
        raw_model = _create_model(
            pipeline_config.model_config,
            features,
            list(pipeline_config.data_config.label_fields),
            sampler_type=None,
            compiled_prompt=compiled_prompt,
        )
        raw_model.set_is_inference(True)
        wrapped: Any = ScriptWrapper(raw_model)

    target_module: Any = wrapped
    leaf_dir = os.path.basename(os.path.normpath(working_model_dir))
    if isinstance(wrapped.model, MatchModel):
        tower_key = f"{leaf_dir}_tower"
        matched = None
        for name, module in wrapped.model.named_children():
            if isinstance(module, (MatchTower, MatchTowerWoEG)) and name == tower_key:
                matched = (name, module)
                break
        if matched is None:
            raise ValueError(
                "MatchModel dump_fsview without baseline sparse requires model_dir "
                f"ending in tower name ('user' or 'item'), got {working_model_dir!r}"
            )
        t_name, t_mod = matched
        _, tower_tile = ensure_input_tile_for_distributed_embedding(
            pipeline_config,
            model=t_mod,
            features=getattr(t_mod, "features", None),
            use_distributed_embedding=True,
            input_tile=explicit_input_tile,
        )
        t_cls = TowerWrapper if isinstance(t_mod, MatchTower) else TowerWoEGWrapper
        with acc_utils.export_env_scope(
            use_distributed_embedding=True,
            input_tile=tower_tile,
            world_size=1,
            rank=0,
        ):
            target_module = ScriptWrapper(t_cls(t_mod, t_name))
    elif isinstance(wrapped.model, TDM) and leaf_dir == "embedding":
        for name, module in wrapped.model.named_children():
            if isinstance(module, EmbeddingGroup):
                with acc_utils.export_env_scope(
                    use_distributed_embedding=True,
                    input_tile=model_input_tile,
                    world_size=1,
                    rank=0,
                ):
                    target_module = ScriptWrapper(TDMEmbedding(module, name))
                break
    elif isinstance(wrapped.model, BaseGenRecModel):
        with acc_utils.export_env_scope(
            use_distributed_embedding=True,
            input_tile=model_input_tile,
            world_size=1,
            rank=0,
        ):
            target_module = ScriptWrapper(GenRecFrontEnd(wrapped.model))

    target_features = getattr(target_module, "features", None) or features
    name_to_feature = {feat.name: feat for feat in target_features}
    bag_infos, embedding_infos = _get_sparse_table_to_embedding_info(target_module)

    def _shared_feature_names(table_infos: Mapping[str, Any]) -> set[str]:
        by_feat: Dict[str, set[str]] = defaultdict(set)
        for table_fqn, info in table_infos.items():
            exp_name = checkpoint_util.remap_input_tile_user_key(table_fqn)
            for fname in info.feature_names:
                by_feat[fname].add(exp_name)
        return {fname for fname, tnames in by_feat.items() if len(tnames) > 1}

    shared_ec = _shared_feature_names(embedding_infos)
    shared_ebc = _shared_feature_names(bag_infos)

    emb_name_to_dim: Dict[str, int] = {}
    emb_name_to_info: Dict[str, Any] = {}
    emb_name_to_feat_impl: Dict[str, List[str]] = {}
    feat_meta: Dict[str, Any] = {}

    for table_fqn, info in embedding_infos.items():
        exp_name = checkpoint_util.remap_input_tile_user_key(table_fqn)
        emb_name_to_dim.setdefault(exp_name, int(info.embedding_dim))
        emb_name_to_info.setdefault(exp_name, info)
        impl_list = emb_name_to_feat_impl.setdefault(exp_name, [])
        for fname in info.feature_names:
            fkey = f"{fname}@{info.name}" if fname in shared_ec else fname
            f_impl = f"{fkey}__ec"
            if f_impl not in impl_list:
                impl_list.append(f_impl)
            feat_meta[f_impl] = {
                "embedding_name": exp_name,
                "pooling": "NONE",
                "use_weight": False,
            }

    for table_fqn, info in bag_infos.items():
        exp_name = checkpoint_util.remap_input_tile_user_key(table_fqn)
        emb_name_to_dim.setdefault(exp_name, int(info.embedding_dim))
        emb_name_to_info.setdefault(exp_name, info)
        impl_list = emb_name_to_feat_impl.setdefault(exp_name, [])
        for fname in info.feature_names:
            if fname not in name_to_feature:
                raise ValueError(
                    f"Sparse feature {fname!r} in table {exp_name!r} is absent "
                    "from model features"
                )
            fkey = f"{fname}@{info.name}" if fname in shared_ebc else fname
            f_impl = f"{fkey}__ebc"
            if f_impl not in impl_list:
                impl_list.append(f_impl)
            feat_obj = name_to_feature[fname]
            feat_meta[f_impl] = {
                "embedding_name": exp_name,
                "pooling": feat_obj.pooling_type.name,
                "use_weight": bool(feat_obj.use_weight),
            }

    zch_tables = _get_zch_export_tables(target_module, emb_name_to_dim)
    if zch_tables:
        raise FileNotFoundError(
            "ZCH tables export trained default_value rows only in baseline sparse "
            "NPZs; cannot dump without baseline sparse data: "
            + ", ".join(sorted(zch_tables))
        )

    quant_format = DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS[0]
    emb_meta: Dict[str, Any] = {}
    for exp_name, impl_list in emb_name_to_feat_impl.items():
        info = emb_name_to_info[exp_name]
        dim = int(info.embedding_dim)
        is_dyn = bool(getattr(info, "use_dynamicemb", False))
        rows = 0 if is_dyn else int(info.num_embeddings)
        t_meta: Dict[str, Any] = {
            "feat_name_impl": impl_list,
            "dense": False,
            "is_dynamic": is_dyn,
            "dimension": dim,
        }
        if is_quantized:
            row_bytes = dim + DISTRIBUTED_SPARSE_QUANT_SCALE_OFFSET_BYTES
            if row_bytes % 2 != 0:
                raise ValueError(
                    f"Quantized sparse table {exp_name!r} requires even "
                    f"embedding_dim, got {dim}"
                )
            t_meta.update(
                {
                    "dtype": quant_format,
                    "storage_dtype": DISTRIBUTED_SPARSE_QUANT_STORAGE_DTYPE,
                    "storage_shape": [rows, row_bytes],
                    "row_bytes": row_bytes,
                    "memory": rows * row_bytes,
                    "shape": [rows, dim],
                    "quant": {
                        "enabled": True,
                        "format": quant_format,
                        "scale_offset_dtype": "float16",
                        "output_dtype": "float16",
                    },
                }
            )
        else:
            dtype_str = (
                "float16"
                if (not is_dyn and getattr(info, "data_type", None) == DataType.FP16)
                else "float32"
            )
            elem_bytes = 2 if dtype_str == "float16" else 4
            t_meta.update(
                {
                    "dtype": dtype_str,
                    "memory": rows * dim * elem_bytes,
                    "shape": [rows, dim],
                }
            )
        if is_dyn:
            t_meta.update(
                {
                    "key_dtype": "int64",
                    "score_dtype": "int64",
                    "key_name": f"{exp_name}.keys",
                    "value_name": f"{exp_name}.values",
                    "score_name": f"{exp_name}.scores",
                }
            )
        emb_meta[exp_name] = t_meta

    dense_meta_path = os.path.join(working_model_dir, "dense_meta.json")
    if os.path.isfile(dense_meta_path):
        with open(dense_meta_path) as f:
            dense_meta = json.load(f)
        if isinstance(dense_meta, dict):
            for grp_feats in dense_meta.values():
                if not isinstance(grp_feats, list):
                    continue
                for f_impl in grp_feats:
                    if not isinstance(f_impl, str) or f_impl.endswith("__lengths"):
                        continue
                    if (
                        f_impl.endswith("__ebc") or f_impl.endswith("__ec")
                    ) and f_impl not in feat_meta:
                        raise ValueError(
                            f"dense_meta.json references sparse feature {f_impl!r} "
                            "absent from pipeline_config sparse features"
                        )
    return emb_meta, feat_meta


def _resolve_sparse_contract(
    working_model_dir: str,
    pipeline_config: Any,
    is_quantized: bool,
) -> Tuple[
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, _TableSpec],
    List[str],
    List[str],
    bool,
]:
    """Resolve sparse metadata and optional baseline NPZ files."""
    base_sparse_dir = os.path.join(working_model_dir, "sparse")
    raw_static_files = _list_sorted_npz_files(base_sparse_dir, _STATIC_NPZ_PATTERN)
    base_dynamic_files = _list_sorted_npz_files(base_sparse_dir, _DYNAMIC_NPZ_PATTERN)
    has_static_npz = _has_non_empty_npz(raw_static_files)
    has_dynamic_npz = len(base_dynamic_files) > 0
    has_baseline = has_static_npz or has_dynamic_npz

    emb_json_path = os.path.join(base_sparse_dir, "sparse_embedding.json")
    feat_json_path = os.path.join(base_sparse_dir, "sparse_features.json")
    has_emb_json = os.path.isfile(emb_json_path)
    has_feat_json = os.path.isfile(feat_json_path)

    if has_baseline:
        if not has_emb_json or not has_feat_json:
            raise FileNotFoundError(
                f"Baseline sparse metadata missing in {base_sparse_dir}"
            )
        with open(emb_json_path) as f:
            base_emb_meta = json.load(f)
        with open(feat_json_path) as f:
            base_feat_meta = json.load(f)
        if not isinstance(base_emb_meta, dict) or not isinstance(base_feat_meta, dict):
            raise ValueError(
                "Baseline sparse_embedding.json/sparse_features.json invalid"
            )
        table_specs = _parse_table_specs(base_emb_meta, is_quantized)
        if not table_specs:
            raise ValueError("No sparse embedding tables declared in baseline metadata")
        if (
            any(
                not spec.is_dynamic and spec.num_embeddings > 0
                for spec in table_specs.values()
            )
            and not has_static_npz
        ):
            raise FileNotFoundError(
                f"Baseline static tables declared but no non-empty "
                f"sparse_embeddings-*.npz in {base_sparse_dir}"
            )
        if (
            any(spec.is_dynamic for spec in table_specs.values())
            and not has_dynamic_npz
        ):
            raise FileNotFoundError(
                f"Baseline dynamic tables declared but no "
                f"sparse_dynamic_embedding-*.npz in {base_sparse_dir}"
            )
        return (
            base_emb_meta,
            base_feat_meta,
            table_specs,
            raw_static_files,
            base_dynamic_files,
            True,
        )

    if has_emb_json != has_feat_json:
        raise FileNotFoundError(
            f"Incomplete sparse metadata in {base_sparse_dir}: expected both "
            "sparse_embedding.json and sparse_features.json"
        )
    if has_emb_json and has_feat_json:
        with open(emb_json_path) as f:
            base_emb_meta = json.load(f)
        with open(feat_json_path) as f:
            base_feat_meta = json.load(f)
        if not isinstance(base_emb_meta, dict) or not isinstance(base_feat_meta, dict):
            raise ValueError(
                "Sparse sparse_embedding.json/sparse_features.json invalid"
            )
    else:
        base_emb_meta, base_feat_meta = _infer_sparse_metadata_from_config(
            pipeline_config, working_model_dir, is_quantized
        )

    table_specs = _parse_table_specs(base_emb_meta, is_quantized)
    if not table_specs:
        raise ValueError("No sparse embedding tables declared for dump_fsview")
    zch_defaults = [
        spec.name for spec in table_specs.values() if spec.default_value_name
    ]
    if zch_defaults:
        raise FileNotFoundError(
            "Dynamic tables declaring default_value_name require baseline sparse "
            "NPZs: " + ", ".join(sorted(zch_defaults))
        )
    return base_emb_meta, base_feat_meta, table_specs, [], [], False


def _iter_view_sessions(view: Any) -> Iterator[Any]:
    """Yield unique underlying FeatureDB HTTP sessions attached to *view*."""
    seen: set[int] = set()
    for attr in ("_featuredb_client", "_featuredb_loading_client"):
        client = getattr(view, attr, None)
        session = getattr(client, "_session", None)
        if session is not None and id(session) not in seen:
            seen.add(id(session))
            yield session


def _close_view_session(view: Any) -> None:
    """Close underlying FeatureDB HTTP sessions on *view*, if present."""
    for session in _iter_view_sessions(view):
        with contextlib.suppress(Exception):
            session.close()


def _resolve_score_field(
    additional_fields: Mapping[str, Any],
    feature_view_name: str,
) -> Optional[str]:
    """Resolve the optional INT64 score column name from FeatureView metadata."""
    matched = [
        field for field in FEATURE_STORE_SCORE_FIELDS if field in additional_fields
    ]
    if not matched:
        return None
    if len(matched) > 1:
        raise RuntimeError(
            f"FeatureView {feature_view_name!r} defines multiple score fields "
            f"{matched!r}; expected at most one of {FEATURE_STORE_SCORE_FIELDS!r}"
        )
    score_field = matched[0]
    actual_type = additional_fields[score_field]
    if actual_type != "INT64":
        raise RuntimeError(
            f"FeatureView {feature_view_name!r} field "
            f"{score_field!r} has type {actual_type!r}, expected 'INT64'"
        )
    return score_field


def _open_feature_view(
    settings: FeatureStoreUploadSettings,
    expected_field_type: str,
    read_timeout_secs: int,
) -> Tuple[Any, Optional[str]]:
    """Open the configured DynamicEmbeddingFeatureView and inspect its schema."""
    try:
        from feature_store_py import FeatureStoreClient
    except ImportError as exc:
        raise RuntimeError(
            "feature_store_py is required for tzrec.tools.dump_fsview"
        ) from exc

    cred_client = FeatureStoreWriter._create_credentials_client()
    credential = cred_client.get_credential()
    client = FeatureStoreClient(
        access_key_id=credential.access_key_id,
        access_key_secret=credential.access_key_secret,
        region=settings.region or None,
        endpoint=settings.endpoint or None,
        security_token=credential.security_token or None,
        featuredb_username=os.environ.get("FEATUREDB_USERNAME") or None,
        featuredb_password=os.environ.get("FEATUREDB_PASSWORD") or None,
        test_mode=settings.test_mode,
    )
    project = client.get_project(settings.project_name)
    if project is None:
        raise RuntimeError(
            f"Configured FeatureStore project {settings.project_name!r} was not found"
        )
    view = project.get_dynamic_embedding_feature_view(settings.feature_view_name)
    if view is None:
        raise RuntimeError(
            f"Configured DynamicEmbedding FeatureView {settings.feature_view_name!r} "
            "was not found"
        )
    if not hasattr(view, "get_shard_count") or not hasattr(view, "iterate_features"):
        raise RuntimeError(
            "feature_store_py does not support get_shard_count()/iterate_features(); "
            "install feature_store_py >= 2.2.16.dev1"
        )

    actual_type = (
        getattr(view, "embedding_field_type", None)
        or FEATURE_STORE_EMBEDDING_TYPE_FLOAT
    )
    if actual_type != expected_field_type:
        raise RuntimeError(
            f"FeatureView {settings.feature_view_name!r} has embedding_field_type="
            f"{actual_type!r}, expected {expected_field_type!r}"
        )

    additional_fields = getattr(view, "additional_fields", None) or {}
    score_field = _resolve_score_field(additional_fields, settings.feature_view_name)
    cloned = _clone_view_for_worker(view, read_timeout_secs)
    if cloned is not view:
        _close_view_session(view)
    return cloned, score_field


class _WorkerViewPool:
    """Thread-local cache of cloned views that closes HTTP sessions on exit."""

    def __init__(self, base_view: Any, read_timeout_secs: int) -> None:
        self._base_view = base_view
        self._read_timeout_secs = read_timeout_secs
        self._local = threading.local()
        self._lock = threading.Lock()
        self._sessions: List[Any] = []

    def get(self) -> Any:
        """Return this thread's isolated FeatureView handle."""
        view = getattr(self._local, "view", None)
        if view is None:
            view = _clone_view_for_worker(self._base_view, self._read_timeout_secs)
            new_sessions = list(_iter_view_sessions(view))
            if new_sessions:
                with self._lock:
                    self._sessions.extend(new_sessions)
            self._local.view = view
        return view

    def close(self) -> None:
        """Close all tracked worker HTTP sessions."""
        with self._lock:
            sessions = list(self._sessions)
            self._sessions.clear()
        for session in sessions:
            with contextlib.suppress(Exception):
                session.close()

    def __enter__(self) -> "_WorkerViewPool":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False


def _parse_response_date_ms(stream: Any) -> Optional[int]:
    """Parse the HTTP Date response header from a FeatureDB stream into epoch ms."""
    response = getattr(stream, "_response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    date_header = headers.get("Date") or headers.get("date")
    if not date_header:
        return None
    try:
        dt = parsedate_to_datetime(str(date_header))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    date_ms = int(dt.timestamp() * 1000)
    return date_ms if date_ms > 0 else None


def _resolve_server_end_ts(
    view: Any,
    version: str,
    base_fields: List[str],
) -> int:
    """Obtain FeatureDB's authoritative server timestamp via an incremental probe."""
    client_ms = max(1, time.time_ns() // 1_000_000)
    last_exc: Optional[Exception] = None
    server_date_ms: Optional[int] = None
    for lookback_ms in (5_000, 60_000, 3_600_000):
        probe_ts = max(1, client_ms - lookback_ms)
        try:
            with view.iterate_features(
                ts=probe_ts,
                version=version,
                output_fields=base_fields,
            ) as stream:
                parsed_date_ms = _parse_response_date_ms(stream)
                if parsed_date_ms is not None:
                    server_date_ms = parsed_date_ms
                for _ in stream:
                    pass
                next_ts = int(stream.next_ts)
        except Exception as exc:
            last_exc = exc
            continue
        if next_ts <= 0:
            raise ValueError(f"FeatureDB returned non-positive Next-Ts: {next_ts}")
        if next_ts != probe_ts:
            return next_ts
    if server_date_ms is not None:
        logger.info(
            "FeatureDB echoed probe_ts on all end_ts probes (no recent writes); "
            "using server HTTP Date timestamp end_ts=%s",
            server_date_ms,
        )
        return server_date_ms
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(
        "FeatureDB echoed probe_ts on all end_ts probes; cannot determine "
        "authoritative server timestamp"
    )


def _clone_view_for_worker(view: Any, read_timeout_secs: int) -> Any:
    """Create a thread-isolated view handle with an enlarged HTTP read timeout."""
    fdb_client = getattr(view, "_featuredb_client", None)
    if fdb_client is None:
        logger.warning(
            "FeatureView %s has no _featuredb_client; sharing view handle "
            "without per-thread session isolation",
            type(view).__name__,
        )
        return view

    from feature_store_py.fs_dynamic_embedding_feature_view import (
        DynamicEmbeddingFeatureView,
    )
    from feature_store_py.utils.featuredb_utils import FeatureDBClient

    def _clone_fdb_client(src_client: Any) -> Any:
        timeout = max(int(getattr(src_client, "_timeout", 30)), int(read_timeout_secs))
        retry_count = int(getattr(src_client, "_retry_count", 3))
        cloned_client = FeatureDBClient(
            endpoint=src_client._endpoint,
            token=getattr(src_client, "_token", None),
            timeout=timeout,
            retry_count=retry_count,
        )
        cloned_client._auth_signature = getattr(src_client, "_auth_signature", None)
        return cloned_client

    worker_client = _clone_fdb_client(fdb_client)
    loading_client = getattr(view, "_featuredb_loading_client", None)
    worker_loading_client = (
        _clone_fdb_client(loading_client)
        if loading_client is not None and loading_client is not fdb_client
        else worker_client
    )
    additional_fields = getattr(view, "additional_fields", None)
    view_kwargs: Dict[str, Any] = {
        "feature_view_id": view.feature_view_id,
        "feature_view_name": view.feature_view_name,
        "database_name": view.database_name,
        "schema_name": view.schema_name,
        "table_name": view.table_name,
        "featuredb_client": worker_client,
        "pk_field": view.pk_field,
        "sk_field": view.sk_field,
        "embedding_field": view.embedding_field,
        "batch_size": getattr(view, "_batch_size", 1000),
        "max_workers": getattr(view, "_max_workers", 4),
        "embedding_field_type": getattr(
            view, "embedding_field_type", FEATURE_STORE_EMBEDDING_TYPE_FLOAT
        ),
    }
    if additional_fields:
        view_kwargs["additional_fields"] = additional_fields
    if (
        worker_loading_client is not worker_client
        and "featuredb_loading_client"
        in inspect.signature(DynamicEmbeddingFeatureView).parameters
    ):
        view_kwargs["featuredb_loading_client"] = worker_loading_client
    return DynamicEmbeddingFeatureView(**view_kwargs)


def _decode_sk_array(sk_col: pa.Array) -> np.ndarray:
    """Vectorized cast of Arrow sk column to int64 with sentinel validation."""
    if sk_col.null_count > 0:
        raise ValueError("FeatureDB batch contains null sub_key values")
    if pa.types.is_string(sk_col.type) or pa.types.is_large_string(sk_col.type):
        sk_int = pc.cast(sk_col, pa.int64(), safe=True)
    elif pa.types.is_integer(sk_col.type):
        sk_int = pc.cast(sk_col, pa.int64(), safe=True)
    else:
        raise ValueError(f"Unsupported sk Arrow column type: {sk_col.type}")
    keys = np.ascontiguousarray(sk_int.to_numpy(zero_copy_only=False), dtype=np.int64)
    if bool((keys == SPARSE_EMBEDDING_INVALID_KEY).any()) or bool(
        (keys == _INT64_MAX).any()
    ):
        raise ValueError("FeatureDB batch contains reserved key (-1 or INT64_MAX)")
    return keys


def _decode_score_array(score_col: pa.Array) -> np.ndarray:
    """Vectorized decode of nullable INT64 score column with null -> 0."""
    if not pa.types.is_integer(score_col.type):
        raise ValueError(f"Unsupported score Arrow column type: {score_col.type}")
    if score_col.type != pa.int64():
        score_col = pc.cast(score_col, pa.int64(), safe=True)
    # Fill nulls in Arrow before to_numpy() so nullable int64 never widens to float64.
    if score_col.null_count > 0:
        score_col = score_col.fill_null(0)
    return np.ascontiguousarray(
        score_col.to_numpy(zero_copy_only=False), dtype=np.int64
    )


def _validate_emb_list_column(
    emb_col: pa.Array, expected_value_dtype: np.dtype
) -> pa.ListArray:
    """Validate list embedding column structure and element dtype."""
    if emb_col.null_count > 0:
        raise ValueError("FeatureDB batch contains null embedding rows")
    if not (pa.types.is_list(emb_col.type) or pa.types.is_large_list(emb_col.type)):
        raise ValueError(f"Unsupported embedding Arrow column type: {emb_col.type}")
    list_col = cast(pa.ListArray, emb_col)
    flat_values = list_col.values
    if flat_values.null_count > 0:
        raise ValueError("FeatureDB batch contains null elements inside embedding")
    expected_pa_type = (
        pa.uint8() if expected_value_dtype == np.dtype(np.uint8) else pa.float32()
    )
    if flat_values.type != expected_pa_type:
        raise ValueError(
            f"FeatureDB batch embedding element type {flat_values.type} does not "
            f"match expected {expected_pa_type}"
        )
    return list_col


def _extract_group_values(
    list_col: pa.ListArray,
    indices: Optional[np.ndarray],
    spec: _TableSpec,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract contiguous (rows, row_cols) stored values and tombstone flags."""
    sub_col = (
        list_col if indices is None else cast(pa.ListArray, pc.take(list_col, indices))
    )
    lengths = pc.list_value_length(sub_col).to_numpy(zero_copy_only=False)
    if bool((lengths != spec.row_cols).any()):
        bad = int(lengths[lengths != spec.row_cols][0])
        raise ValueError(
            f"FeatureDB embedding width mismatch for {spec.name!r}: "
            f"expected {spec.row_cols}, got {bad}"
        )
    offsets = sub_col.offsets.to_numpy(zero_copy_only=False)
    start = int(offsets[0])
    stop = int(offsets[-1])
    flat = sub_col.values.to_numpy(zero_copy_only=False)[start:stop]
    if spec.quantized:
        values = np.ascontiguousarray(
            flat.reshape(len(sub_col), spec.row_cols), dtype=np.uint8
        )
        tombstones = _is_tombstone_rows(values, True)
        return values, tombstones

    raw_f32 = np.ascontiguousarray(
        flat.reshape(len(sub_col), spec.row_cols), dtype=np.float32
    )
    if not bool(np.isfinite(raw_f32).all()):
        raise ValueError(
            f"FeatureDB FP32 embedding for {spec.name!r} contains NaN or Inf"
        )
    # Check deletion tombstones on raw FP32 before casting to FP16 so subnormal
    # non-zero FP32 values never underflow into false tombstones.
    tombstones = _is_tombstone_rows(raw_f32, False)
    if spec.storage_dtype == np.dtype(np.float16):
        with np.errstate(over="ignore"):
            values = np.ascontiguousarray(raw_f32.astype(np.float16))
        if not bool(np.isfinite(values).all()):
            raise ValueError(
                f"FeatureDB FP32 embedding for {spec.name!r} overflows float16"
            )
        return values, tombstones
    return raw_f32, tombstones


def _spill_batch_to_shard_dir(
    batch: pa.RecordBatch,
    shard_dir: str,
    pk_field: str,
    sk_field: str,
    embedding_field: str,
    score_field: Optional[str],
    table_specs: Mapping[str, _TableSpec],
    expected_value_dtype: np.dtype,
    open_files: Dict[Tuple[int, str], Any],
) -> None:
    """Decode one Arrow RecordBatch and append per-table binary temp files."""
    if batch.num_rows == 0:
        return

    pk_col = batch.column(pk_field)
    if pk_col.null_count > 0:
        raise ValueError("FeatureDB batch contains null primary_key values")
    sk_arr = _decode_sk_array(batch.column(sk_field))
    emb_col = _validate_emb_list_column(
        batch.column(embedding_field), expected_value_dtype
    )
    score_arr = (
        _decode_score_array(batch.column(score_field))
        if score_field is not None
        else None
    )

    dict_arr = cast(pa.DictionaryArray, pc.dictionary_encode(pk_col))
    unique_pks = dict_arr.dictionary.to_pylist()
    codes = dict_arr.indices.to_numpy(zero_copy_only=False)

    def _get_fp(table_idx: int, suffix: str) -> Any:
        key = (table_idx, suffix)
        fp = open_files.get(key)
        if fp is None:
            fp = open(os.path.join(shard_dir, f"{table_idx}.{suffix}"), "ab")
            open_files[key] = fp
        return fp

    if len(unique_pks) == 1:
        pk = unique_pks[0]
        spec = table_specs.get(pk)
        if spec is None:
            raise ValueError(
                f"FeatureDB returned unknown table {pk!r} absent from "
                "sparse_embedding.json"
            )
        values, tombstones = _extract_group_values(emb_col, None, spec)
        _get_fp(spec.index, "keys").write(sk_arr.tobytes())
        _get_fp(spec.index, "values").write(values.tobytes())
        if spec.is_dynamic:
            _get_fp(spec.index, "tombs").write(
                np.ascontiguousarray(tombstones, dtype=np.uint8).tobytes()
            )
            if score_arr is not None:
                _get_fp(spec.index, "scores").write(score_arr.tobytes())
        return

    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes, minlength=len(unique_pks))
    offset = 0
    for code, pk in enumerate(unique_pks):
        cnt = int(counts[code])
        if cnt == 0:
            continue
        idx = order[offset : offset + cnt]
        offset += cnt
        spec = table_specs.get(pk)
        if spec is None:
            raise ValueError(
                f"FeatureDB returned unknown table {pk!r} absent from "
                "sparse_embedding.json"
            )
        values, tombstones = _extract_group_values(emb_col, idx, spec)
        _get_fp(spec.index, "keys").write(np.ascontiguousarray(sk_arr[idx]).tobytes())
        _get_fp(spec.index, "values").write(values.tobytes())
        if spec.is_dynamic:
            _get_fp(spec.index, "tombs").write(
                np.ascontiguousarray(tombstones, dtype=np.uint8).tobytes()
            )
            if score_arr is not None:
                _get_fp(spec.index, "scores").write(
                    np.ascontiguousarray(score_arr[idx]).tobytes()
                )


def _is_tombstone_rows(values: np.ndarray, quantized: bool) -> np.ndarray:
    """Identify deletion tombstone rows (all-zero floats or zero codes+offset)."""
    if quantized:
        # QUint8RowwiseF16: all uint8 codes == 0 and fp16 offset (last 2B) == 0.
        return (
            np.all(values[:, :-4] == 0, axis=1)
            & (values[:, -2] == 0)
            & (values[:, -1] == 0)
        )
    return np.all(values == 0.0, axis=1)


def _dedup_last_positions(raw_keys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return sorted unique keys and ascending positions of each key's last row."""
    if len(raw_keys) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    uniq_keys, rev_idx = np.unique(raw_keys[::-1], return_index=True)
    return uniq_keys, np.sort(len(raw_keys) - 1 - rev_idx)


def _compact_dynamic_shard(
    shard_dir: str,
    spec: _TableSpec,
    has_score: bool,
    chunk_rows: int,
    need_touched_keys: bool = True,
) -> _DynamicShardStats:
    """Deduplicate and filter tombstones in one spilled dynamic shard table."""
    raw_keys_path = os.path.join(shard_dir, f"{spec.index}.keys")
    raw_values_path = os.path.join(shard_dir, f"{spec.index}.values")
    raw_tombs_path = os.path.join(shard_dir, f"{spec.index}.tombs")
    raw_scores_path = os.path.join(shard_dir, f"{spec.index}.scores")
    if not os.path.exists(raw_keys_path) or os.path.getsize(raw_keys_path) == 0:
        return _DynamicShardStats(live_rows=0, touched_count=0)

    raw_keys = np.fromfile(raw_keys_path, dtype=np.int64)
    num_raw = len(raw_keys)
    raw_tombs = np.fromfile(raw_tombs_path, dtype=np.uint8)
    if len(raw_tombs) != num_raw:
        raise ValueError(
            f"Truncated raw tombstones file {raw_tombs_path}: expected "
            f"{num_raw} rows, got {len(raw_tombs)}"
        )
    uniq_keys, dedup_pos = _dedup_last_positions(raw_keys)
    touched_count = 0
    if need_touched_keys and len(uniq_keys) > 0:
        touched_path = os.path.join(shard_dir, f"{spec.index}.touched.keys")
        np.ascontiguousarray(uniq_keys, dtype=np.int64).tofile(touched_path)
        touched_count = int(len(uniq_keys))
    del uniq_keys
    live_pos = dedup_pos[raw_tombs[dedup_pos] == 0]

    live_keys_path = os.path.join(shard_dir, f"{spec.index}.live.keys")
    live_values_path = os.path.join(shard_dir, f"{spec.index}.live.values")
    live_scores_path = os.path.join(shard_dir, f"{spec.index}.live.scores")

    live_rows = int(len(live_pos))
    pos_cursor = 0

    with (
        open(raw_values_path, "rb") as vf,
        open(live_keys_path, "wb") as lkf,
        open(live_values_path, "wb") as lvf,
    ):
        sf = open(raw_scores_path, "rb") if has_score else None
        lsf = open(live_scores_path, "wb") if has_score else None
        try:
            for chunk_start in range(0, num_raw, chunk_rows):
                rows = min(chunk_rows, num_raw - chunk_start)
                chunk_end = chunk_start + rows
                raw_val_bytes = vf.read(rows * spec.row_bytes)
                if len(raw_val_bytes) != rows * spec.row_bytes:
                    raise ValueError(
                        f"Truncated raw values file {raw_values_path}: expected "
                        f"{rows * spec.row_bytes} bytes, got {len(raw_val_bytes)}"
                    )
                raw_vals = np.frombuffer(
                    raw_val_bytes, dtype=spec.storage_dtype
                ).reshape(rows, spec.row_cols)
                if sf is not None:
                    raw_score_bytes = sf.read(rows * 8)
                    if len(raw_score_bytes) != rows * 8:
                        raise ValueError(
                            f"Truncated raw scores file {raw_scores_path}: expected "
                            f"{rows * 8} bytes, got {len(raw_score_bytes)}"
                        )
                    raw_scores = np.frombuffer(raw_score_bytes, dtype=np.int64)
                else:
                    raw_scores = None
                next_cursor = int(np.searchsorted(live_pos, chunk_end, side="left"))
                if next_cursor == pos_cursor:
                    continue
                kept_idx = live_pos[pos_cursor:next_cursor] - chunk_start
                pos_cursor = next_cursor

                lkf.write(
                    np.ascontiguousarray(raw_keys[chunk_start + kept_idx]).tobytes()
                )
                lvf.write(np.ascontiguousarray(raw_vals[kept_idx]).tobytes())
                if lsf is not None and raw_scores is not None:
                    lsf.write(np.ascontiguousarray(raw_scores[kept_idx]).tobytes())
        finally:
            if sf is not None:
                sf.close()
            if lsf is not None:
                lsf.close()

    for path in (raw_keys_path, raw_values_path, raw_tombs_path, raw_scores_path):
        if os.path.exists(path):
            os.remove(path)
    return _DynamicShardStats(live_rows=live_rows, touched_count=touched_count)


def _read_static_shard_updates(
    shard_dir: str, spec: _TableSpec, chunk_rows: int
) -> _StaticShardUpdates:
    """Load and deduplicate spilled static key/value updates for one shard."""
    raw_keys_path = os.path.join(shard_dir, f"{spec.index}.keys")
    raw_values_path = os.path.join(shard_dir, f"{spec.index}.values")
    if not os.path.exists(raw_keys_path) or os.path.getsize(raw_keys_path) == 0:
        return _StaticShardUpdates(
            keys=np.empty(0, dtype=np.int64),
            values=np.empty((0, spec.row_cols), dtype=spec.storage_dtype),
        )
    raw_keys = np.fromfile(raw_keys_path, dtype=np.int64)
    num_raw = len(raw_keys)
    if bool((raw_keys < 0).any()) or bool((raw_keys >= spec.num_embeddings).any()):
        raise ValueError(
            f"Static table {spec.name!r} received out-of-range key_id outside "
            f"[0, {spec.num_embeddings})"
        )
    expected_bytes = num_raw * spec.row_bytes
    if (
        not os.path.exists(raw_values_path)
        or os.path.getsize(raw_values_path) != expected_bytes
    ):
        actual_bytes = (
            os.path.getsize(raw_values_path) if os.path.exists(raw_values_path) else 0
        )
        raise ValueError(
            f"Truncated raw static values file {raw_values_path}: expected "
            f"{expected_bytes} bytes, got {actual_bytes}"
        )
    _, dedup_pos = _dedup_last_positions(raw_keys)
    keys = np.ascontiguousarray(raw_keys[dedup_pos], dtype=np.int64)
    values = np.empty((len(dedup_pos), spec.row_cols), dtype=spec.storage_dtype)
    pos_cursor = 0
    with open(raw_values_path, "rb") as vf:
        for chunk_start in range(0, num_raw, chunk_rows):
            rows = min(chunk_rows, num_raw - chunk_start)
            chunk_end = chunk_start + rows
            raw_val_bytes = vf.read(rows * spec.row_bytes)
            if len(raw_val_bytes) != rows * spec.row_bytes:
                raise ValueError(
                    f"Truncated raw static values file {raw_values_path}: expected "
                    f"{rows * spec.row_bytes} bytes, got {len(raw_val_bytes)}"
                )
            next_cursor = int(np.searchsorted(dedup_pos, chunk_end, side="left"))
            if next_cursor == pos_cursor:
                continue
            raw_vals = np.frombuffer(raw_val_bytes, dtype=spec.storage_dtype).reshape(
                rows, spec.row_cols
            )
            kept_idx = dedup_pos[pos_cursor:next_cursor] - chunk_start
            values[pos_cursor:next_cursor] = raw_vals[kept_idx]
            pos_cursor = next_cursor
    for path in (raw_keys_path, raw_values_path):
        if os.path.exists(path):
            os.remove(path)
    return _StaticShardUpdates(keys=keys, values=values)


def _pull_shard_to_dir(
    shard_id: int,
    view_pool: _WorkerViewPool,
    version: str,
    end_ts: int,
    output_fields: List[str],
    score_field: Optional[str],
    table_specs: Mapping[str, _TableSpec],
    expected_value_dtype: np.dtype,
    tmp_root: str,
) -> str:
    """Pull one FeatureDB shard and spill raw per-table files to temp dir."""
    shard_dir = os.path.join(tmp_root, f"shard_{shard_id}")
    os.makedirs(shard_dir, exist_ok=True)
    worker_view = view_pool.get()
    open_files: Dict[Tuple[int, str], Any] = {}
    try:
        with worker_view.iterate_features(
            ts=0,
            version=version,
            end_ts=end_ts,
            shard_id=shard_id,
            output_fields=output_fields,
        ) as stream:
            for batch in stream:
                _spill_batch_to_shard_dir(
                    batch=batch,
                    shard_dir=shard_dir,
                    pk_field=worker_view.pk_field,
                    sk_field=worker_view.sk_field,
                    embedding_field=worker_view.embedding_field,
                    score_field=score_field,
                    table_specs=table_specs,
                    expected_value_dtype=expected_value_dtype,
                    open_files=open_files,
                )
        if stream.next_ts != end_ts:
            raise RuntimeError(
                f"Shard {shard_id} returned next_ts={stream.next_ts}, expected {end_ts}"
            )
    finally:
        for fp in open_files.values():
            fp.close()
    return shard_dir


def _pull_and_compact_shard(
    shard_id: int,
    view_pool: _WorkerViewPool,
    version: str,
    end_ts: int,
    output_fields: List[str],
    score_field: Optional[str],
    table_specs: Mapping[str, _TableSpec],
    expected_value_dtype: np.dtype,
    tmp_root: str,
    read_chunk_bytes: int,
    need_touched_keys: bool = True,
) -> Tuple[int, Dict[str, _DynamicShardStats], Dict[str, _StaticShardUpdates]]:
    """Pull one FeatureDB shard, compact dynamic rows, and collect static updates."""
    shard_dir = _pull_shard_to_dir(
        shard_id=shard_id,
        view_pool=view_pool,
        version=version,
        end_ts=end_ts,
        output_fields=output_fields,
        score_field=score_field,
        table_specs=table_specs,
        expected_value_dtype=expected_value_dtype,
        tmp_root=tmp_root,
    )
    has_score = score_field is not None

    dyn_stats: Dict[str, _DynamicShardStats] = {}
    static_updates: Dict[str, _StaticShardUpdates] = {}
    for spec in table_specs.values():
        chunk_rows = max(1, read_chunk_bytes // max(1, 8 + spec.row_bytes))
        if spec.is_dynamic:
            dyn_stats[spec.name] = _compact_dynamic_shard(
                shard_dir,
                spec,
                has_score,
                chunk_rows,
                need_touched_keys=need_touched_keys,
            )
        else:
            static_updates[spec.name] = _read_static_shard_updates(
                shard_dir, spec, chunk_rows
            )
    return shard_id, dyn_stats, static_updates


def _iter_array_chunks(arr: np.ndarray, chunk_rows: int) -> Iterator[np.ndarray]:
    """Yield consecutive contiguous slices of *arr* bounded by *chunk_rows*."""
    for start in range(0, len(arr), chunk_rows):
        yield np.ascontiguousarray(arr[start : start + chunk_rows])


def _iter_fill_chunks(
    total_rows: int,
    dtype: np.dtype,
    fill_value: int,
    chunk_rows: int,
    trailing_shape: Tuple[int, ...] = (),
) -> Iterator[np.ndarray]:
    """Yield constant-filled chunks whose leading dimension sums to *total_rows*."""
    remaining = total_rows
    while remaining > 0:
        cur = min(chunk_rows, remaining)
        shape = (cur,) + trailing_shape if trailing_shape else (cur,)
        yield np.full(shape, fill_value, dtype=dtype)
        remaining -= cur


def _validate_raw_file_size(path: str, expected_bytes: int, label: str) -> None:
    """Validate that a raw spill file exists with the exact expected byte size."""
    actual_bytes = os.path.getsize(path) if os.path.exists(path) else 0
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Truncated raw {label} file {path}: expected "
            f"{expected_bytes} bytes, got {actual_bytes}"
        )


def _iter_raw_selected_rows(
    raw_path: str,
    num_raw: int,
    live_pos: np.ndarray,
    dtype: np.dtype,
    trailing_shape: Tuple[int, ...],
    row_bytes: int,
    chunk_rows: int,
    label: str,
) -> Iterator[np.ndarray]:
    """Stream selected rows at sorted *live_pos* from raw spill file, then delete it."""
    _validate_raw_file_size(raw_path, num_raw * row_bytes, label)
    try:
        if len(live_pos) == 0:
            return
        pos_cursor = 0
        with open(raw_path, "rb") as rf:
            for chunk_start in range(0, num_raw, chunk_rows):
                rows = min(chunk_rows, num_raw - chunk_start)
                chunk_end = chunk_start + rows
                raw_bytes = rf.read(rows * row_bytes)
                if len(raw_bytes) != rows * row_bytes:
                    raise ValueError(
                        f"Truncated raw {label} file {raw_path}: expected "
                        f"{rows * row_bytes} bytes, got {len(raw_bytes)}"
                    )
                next_cursor = int(np.searchsorted(live_pos, chunk_end, side="left"))
                if next_cursor == pos_cursor:
                    continue
                raw_arr = np.frombuffer(raw_bytes, dtype=dtype)
                if trailing_shape:
                    raw_arr = raw_arr.reshape((rows,) + trailing_shape)
                kept_idx = live_pos[pos_cursor:next_cursor] - chunk_start
                pos_cursor = next_cursor
                yield np.ascontiguousarray(raw_arr[kept_idx])
    finally:
        if os.path.exists(raw_path):
            os.remove(raw_path)


def _iter_direct_dynamic_shard_entries(
    shard_dir: str,
    dynamic_specs: Sequence[_TableSpec],
    has_score: bool,
    default_live_scores: Mapping[str, int],
    read_chunk_bytes: int,
    part_rows_out: Dict[str, int],
) -> Iterator[Tuple[str, Any]]:
    """Yield dynamic NPZ entries by filtering raw spill files without live copies."""
    for spec in dynamic_specs:
        raw_keys_path = os.path.join(shard_dir, f"{spec.index}.keys")
        raw_values_path = os.path.join(shard_dir, f"{spec.index}.values")
        raw_tombs_path = os.path.join(shard_dir, f"{spec.index}.tombs")
        raw_scores_path = os.path.join(shard_dir, f"{spec.index}.scores")

        if not os.path.exists(raw_keys_path) or os.path.getsize(raw_keys_path) == 0:
            for path in (
                raw_keys_path,
                raw_values_path,
                raw_tombs_path,
                raw_scores_path,
            ):
                if os.path.exists(path):
                    os.remove(path)
            part_rows_out[spec.name] = 0
            yield (
                spec.key_name,
                npz_util.StreamingArray(np.dtype(np.int64), (0,), iter(())),
            )
            yield (
                spec.value_name,
                npz_util.StreamingArray(
                    spec.storage_dtype, (0, spec.row_cols), iter(())
                ),
            )
            yield (
                spec.score_name,
                npz_util.StreamingArray(np.dtype(np.int64), (0,), iter(())),
            )
            continue

        raw_keys = np.fromfile(raw_keys_path, dtype=np.int64)
        num_raw = len(raw_keys)
        raw_tombs = np.fromfile(raw_tombs_path, dtype=np.uint8)
        if len(raw_tombs) != num_raw:
            raise ValueError(
                f"Truncated raw tombstones file {raw_tombs_path}: expected "
                f"{num_raw} rows, got {len(raw_tombs)}"
            )
        _, dedup_pos = _dedup_last_positions(raw_keys)
        live_pos = dedup_pos[raw_tombs[dedup_pos] == 0]
        live_rows = int(len(live_pos))

        _validate_raw_file_size(raw_values_path, num_raw * spec.row_bytes, "values")
        if has_score:
            _validate_raw_file_size(raw_scores_path, num_raw * 8, "scores")

        part_rows_out[spec.name] = live_rows
        if live_rows == 0:
            del raw_keys, raw_tombs, dedup_pos, live_pos
            for path in (
                raw_keys_path,
                raw_values_path,
                raw_tombs_path,
                raw_scores_path,
            ):
                if os.path.exists(path):
                    os.remove(path)
            yield (
                spec.key_name,
                npz_util.StreamingArray(np.dtype(np.int64), (0,), iter(())),
            )
            yield (
                spec.value_name,
                npz_util.StreamingArray(
                    spec.storage_dtype, (0, spec.row_cols), iter(())
                ),
            )
            yield (
                spec.score_name,
                npz_util.StreamingArray(np.dtype(np.int64), (0,), iter(())),
            )
            continue

        kept_keys = np.ascontiguousarray(raw_keys[live_pos], dtype=np.int64)
        del raw_keys, raw_tombs, dedup_pos
        for path in (raw_keys_path, raw_tombs_path):
            if os.path.exists(path):
                os.remove(path)

        chunk_rows = max(1, read_chunk_bytes // max(1, 8 + spec.row_bytes))
        yield (
            spec.key_name,
            npz_util.StreamingArray(
                np.dtype(np.int64),
                (live_rows,),
                _iter_array_chunks(kept_keys, chunk_rows),
            ),
        )
        # Drop kept_keys immediately after StreamingArray finishes streaming it.
        del kept_keys

        yield (
            spec.value_name,
            npz_util.StreamingArray(
                spec.storage_dtype,
                (live_rows, spec.row_cols),
                _iter_raw_selected_rows(
                    raw_values_path,
                    num_raw,
                    live_pos,
                    spec.storage_dtype,
                    (spec.row_cols,),
                    spec.row_bytes,
                    chunk_rows,
                    "values",
                ),
            ),
        )

        if has_score:
            yield (
                spec.score_name,
                npz_util.StreamingArray(
                    np.dtype(np.int64),
                    (live_rows,),
                    _iter_raw_selected_rows(
                        raw_scores_path,
                        num_raw,
                        live_pos,
                        np.dtype(np.int64),
                        (),
                        8,
                        chunk_rows,
                        "scores",
                    ),
                ),
            )
        else:
            if os.path.exists(raw_scores_path):
                os.remove(raw_scores_path)
            fill_val = default_live_scores.get(spec.name, 1)
            yield (
                spec.score_name,
                npz_util.StreamingArray(
                    np.dtype(np.int64),
                    (live_rows,),
                    _iter_fill_chunks(
                        live_rows, np.dtype(np.int64), fill_val, chunk_rows
                    ),
                ),
            )
        del live_pos


def _pull_and_write_direct_shard(
    shard_id: int,
    view_pool: _WorkerViewPool,
    version: str,
    end_ts: int,
    output_fields: List[str],
    score_field: Optional[str],
    table_specs: Mapping[str, _TableSpec],
    dynamic_specs: Sequence[_TableSpec],
    expected_value_dtype: np.dtype,
    tmp_root: str,
    version_dir: str,
    num_output_parts: int,
    default_live_scores: Mapping[str, int],
    read_chunk_bytes: int,
) -> Tuple[int, Dict[str, int], Dict[str, _StaticShardUpdates]]:
    """Pull one FeatureDB shard and stream its dynamic NPZ without baseline."""
    shard_dir = os.path.join(tmp_root, f"shard_{shard_id}")
    has_score = score_field is not None
    try:
        shard_dir = _pull_shard_to_dir(
            shard_id=shard_id,
            view_pool=view_pool,
            version=version,
            end_ts=end_ts,
            output_fields=output_fields,
            score_field=score_field,
            table_specs=table_specs,
            expected_value_dtype=expected_value_dtype,
            tmp_root=tmp_root,
        )
        static_updates: Dict[str, _StaticShardUpdates] = {}
        for spec in table_specs.values():
            if not spec.is_dynamic:
                chunk_rows = max(1, read_chunk_bytes // max(1, 8 + spec.row_bytes))
                static_updates[spec.name] = _read_static_shard_updates(
                    shard_dir, spec, chunk_rows
                )

        part_rows_by_table: Dict[str, int] = {}
        if dynamic_specs:
            width = max(2, len(str(num_output_parts)))
            out_path = os.path.join(
                version_dir,
                f"sparse_dynamic_embedding-{shard_id:0{width}d}-of-"
                f"{num_output_parts:0{width}d}.npz",
            )
            npz_util.savez_streaming(
                out_path,
                _iter_direct_dynamic_shard_entries(
                    shard_dir=shard_dir,
                    dynamic_specs=dynamic_specs,
                    has_score=has_score,
                    default_live_scores=default_live_scores,
                    read_chunk_bytes=read_chunk_bytes,
                    part_rows_out=part_rows_by_table,
                ),
                atomic=False,
            )
        return shard_id, part_rows_by_table, static_updates
    finally:
        shutil.rmtree(shard_dir, ignore_errors=True)


def _merge_sorted_unique_int64(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Merge sorted/unsorted int64 arrays into a single sorted unique array."""
    non_empty = [a for a in arrays if len(a) > 0]
    if not non_empty:
        return np.empty(0, dtype=np.int64)
    buf = (
        np.array(non_empty[0], dtype=np.int64, copy=True)
        if len(non_empty) == 1
        else np.ascontiguousarray(np.concatenate(non_empty), dtype=np.int64)
    )
    buf.sort(kind="stable")
    if len(buf) > 1 and bool(np.any(buf[1:] == buf[:-1])):
        keep = np.empty(len(buf), dtype=bool)
        keep[0] = True
        keep[1:] = buf[1:] != buf[:-1]
        return np.ascontiguousarray(buf[keep], dtype=np.int64)
    return buf


@contextlib.contextmanager
def _shared_delta_keys_dir(
    rank: int, world_size: int
) -> Iterator[Tuple[str, bool, bool]]:
    """Provide a host-shared mmap directory and cleanup for delta keys."""
    if world_size <= 1:
        delta_dir = tempfile.mkdtemp(prefix="tzrec_dump_delta_")
        try:
            yield delta_dir, True, False
        finally:
            shutil.rmtree(delta_dir, ignore_errors=True)
        return

    host = socket.gethostname()
    rank0_dir = tempfile.mkdtemp(prefix="tzrec_dump_delta_") if rank == 0 else ""
    bcast: List[Any] = [host, rank0_dir]
    dist.broadcast_object_list(bcast, src=0)
    rank0_host, rank0_dir = str(bcast[0]), str(bcast[1])

    peer_info: List[Any] = [None] * world_size
    dist.all_gather_object(
        peer_info, (rank, host, host == rank0_host and os.path.isdir(rank0_dir))
    )
    all_share_rank0 = all(bool(info[2]) for info in peer_info)
    has_remote_nodes = not all_share_rank0

    if all_share_rank0:
        node_dir = rank0_dir
        is_node_writer = rank == 0
    else:
        rank0_peers = {int(info[0]) for info in peer_info if info[2]}
        remote_hosts = sorted(
            {str(info[1]) for info in peer_info if int(info[0]) not in rank0_peers}
        )
        node_dirs: Dict[str, str] = {}
        node_writers: Dict[str, int] = {}
        for r_host in remote_hosts:
            peers = sorted(
                int(info[0])
                for info in peer_info
                if str(info[1]) == r_host and int(info[0]) not in rank0_peers
            )
            writer = peers[0]
            node_writers[r_host] = writer
            local_dir = (
                tempfile.mkdtemp(prefix="tzrec_dump_delta_") if rank == writer else ""
            )
            w_bcast: List[Any] = [local_dir]
            dist.broadcast_object_list(w_bcast, src=writer)
            node_dirs[r_host] = str(w_bcast[0])
        if rank in rank0_peers:
            node_dir = rank0_dir
            is_node_writer = rank == 0
        else:
            node_dir = node_dirs[host]
            is_node_writer = rank == node_writers[host]

    failed = False
    try:
        yield node_dir, is_node_writer, has_remote_nodes
    except BaseException:
        failed = True
        raise
    finally:
        if not failed and dist.is_initialized():
            dist.barrier()
        if is_node_writer and node_dir:
            shutil.rmtree(node_dir, ignore_errors=True)


def _build_shared_delta_keys(
    dynamic_specs: Sequence[_TableSpec],
    shard_dyn_stats: Mapping[int, Mapping[str, _DynamicShardStats]],
    tmp_root: str,
    delta_dir: str,
    is_node_writer: bool,
    has_remote_nodes: bool,
    world_size: int,
    rank: int,
) -> Dict[str, Tuple[str, int]]:
    """Build deduplicated sorted delta-key mmap files one table at a time."""
    counts: List[int] = []
    sorted_shards = sorted(shard_dyn_stats)
    for spec in dynamic_specs:
        local_parts: List[np.ndarray] = []
        for shard_id in sorted_shards:
            if shard_dyn_stats[shard_id][spec.name].touched_count <= 0:
                continue
            touched_path = os.path.join(
                tmp_root, f"shard_{shard_id}", f"{spec.index}.touched.keys"
            )
            if os.path.exists(touched_path):
                arr = np.fromfile(touched_path, dtype=np.int64)
                os.remove(touched_path)
                if len(arr) > 0:
                    local_parts.append(arr)
        local_keys = _merge_sorted_unique_int64(local_parts)
        del local_parts

        if world_size <= 1:
            cnt = int(len(local_keys))
            if cnt > 0:
                local_keys.tofile(os.path.join(delta_dir, f"{spec.index}.delta.keys"))
            del local_keys
            counts.append(cnt)
            continue

        local_len = torch.tensor([len(local_keys)], dtype=torch.int64)
        all_lens_t = [torch.zeros(1, dtype=torch.int64) for _ in range(world_size)]
        dist.all_gather(all_lens_t, local_len)
        all_lens = [int(t.item()) for t in all_lens_t]
        total_len = sum(all_lens)
        if total_len == 0:
            del local_keys
            if rank == 0:
                counts.append(0)
            continue

        merged = np.empty(0, dtype=np.int64)
        if rank == 0:
            buf = np.empty(total_len, dtype=np.int64)
            offset = all_lens[0]
            if offset > 0:
                buf[:offset] = local_keys
            del local_keys
            for src_rank in range(1, world_size):
                remote_n = all_lens[src_rank]
                if remote_n == 0:
                    continue
                dist.recv(
                    torch.from_numpy(buf[offset : offset + remote_n]), src=src_rank
                )
                offset += remote_n
            buf.sort(kind="stable")
            if len(buf) > 1 and bool(np.any(buf[1:] == buf[:-1])):
                keep = np.empty(len(buf), dtype=bool)
                keep[0] = True
                keep[1:] = buf[1:] != buf[:-1]
                merged = np.ascontiguousarray(buf[keep], dtype=np.int64)
                del keep
            else:
                merged = buf
            del buf
            merged.tofile(os.path.join(delta_dir, f"{spec.index}.delta.keys"))
            merged_len = int(len(merged))
            counts.append(merged_len)
        else:
            if len(local_keys) > 0:
                dist.send(
                    torch.from_numpy(np.ascontiguousarray(local_keys, dtype=np.int64)),
                    dst=0,
                )
            del local_keys
            merged_len = 0

        if has_remote_nodes:
            len_t = torch.tensor([merged_len], dtype=torch.int64)
            dist.broadcast(len_t, src=0)
            merged_len = int(len_t.item())
            if rank != 0:
                merged = np.empty(merged_len, dtype=np.int64)
            dist.broadcast(torch.from_numpy(merged), src=0)
            if rank != 0 and is_node_writer and merged_len > 0:
                merged.tofile(os.path.join(delta_dir, f"{spec.index}.delta.keys"))

        del merged

    if world_size > 1:
        if rank != 0:
            counts = [0] * len(dynamic_specs)
        bcast_counts: List[Any] = [counts]
        dist.broadcast_object_list(bcast_counts, src=0)
        counts = [int(c) for c in bcast_counts[0]]
        dist.barrier()

    return {
        spec.name: (
            os.path.join(delta_dir, f"{spec.index}.delta.keys") if cnt > 0 else "",
            cnt,
        )
        for spec, cnt in zip(dynamic_specs, counts)
    }


def _gather_static_updates_to_rank0(
    local_updates: Mapping[str, _StaticShardUpdates],
    static_specs: Sequence[_TableSpec],
    world_size: int,
    rank: int,
) -> Dict[str, List[_StaticShardUpdates]]:
    """Transfer static table updates from all ranks to rank 0 in shard order."""
    collected: Dict[str, List[_StaticShardUpdates]] = {
        spec.name: [local_updates[spec.name]] if rank == 0 else []
        for spec in static_specs
    }
    if world_size <= 1 or not static_specs:
        return collected
    for src_rank in range(1, world_size):
        for spec in static_specs:
            upd = local_updates[spec.name]
            n = int(len(upd.keys)) if rank == src_rank else 0
            count_t = torch.tensor([n], dtype=torch.int64)
            dist.broadcast(count_t, src=src_rank)
            remote_n = int(count_t.item())
            if remote_n == 0:
                continue
            if rank == src_rank:
                k_t = torch.from_numpy(np.ascontiguousarray(upd.keys, dtype=np.int64))
                v_t = torch.from_numpy(
                    np.ascontiguousarray(upd.values, dtype=spec.storage_dtype)
                )
                dist.send(k_t, dst=0)
                dist.send(v_t, dst=0)
            elif rank == 0:
                k_t = torch.empty(remote_n, dtype=torch.int64)
                v_dtype = _NP_TO_TORCH_DTYPE[spec.storage_dtype]
                v_t = torch.empty((remote_n, spec.row_cols), dtype=v_dtype)
                dist.recv(k_t, src=src_rank)
                dist.recv(v_t, src=src_rank)
                collected[spec.name].append(
                    _StaticShardUpdates(keys=k_t.numpy(), values=v_t.numpy())
                )
    return collected


def _compute_keep_mask(base_keys: np.ndarray, delta_keys: np.ndarray) -> np.ndarray:
    """Return boolean mask of baseline keys absent from sorted *delta_keys*."""
    if len(base_keys) == 0:
        return np.empty(0, dtype=bool)
    if len(delta_keys) == 0:
        return np.ones(len(base_keys), dtype=bool)
    idx = np.searchsorted(delta_keys, base_keys)
    clamped = np.minimum(idx, len(delta_keys) - 1)
    in_delta = (idx < len(delta_keys)) & (delta_keys[clamped] == base_keys)
    return ~in_delta


def _load_default_value_arrays(
    base_dynamic_files: Sequence[str],
    dynamic_specs: Sequence[_TableSpec],
) -> Dict[str, np.ndarray]:
    """Load optional ZCH default_value arrays from baseline dynamic NPZ shards."""
    defaults: Dict[str, np.ndarray] = {}
    pending = {
        spec.default_value_name: spec
        for spec in dynamic_specs
        if spec.default_value_name
    }
    if not pending:
        return defaults
    for path in base_dynamic_files:
        if not pending:
            break
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            for entry_base in list(pending):
                if f"{entry_base}.npy" not in names:
                    continue
                chunks = list(npz_util.iter_npz_entry(zf, entry_base, 1))
                if not chunks:
                    raise ValueError(
                        f"Empty default_value entry {entry_base!r} in {path}"
                    )
                defaults[entry_base] = chunks[0]
                del pending[entry_base]
    if pending:
        raise FileNotFoundError(
            "Baseline dynamic NPZs are missing default_value entries: "
            + ", ".join(sorted(pending))
        )
    return defaults


def _compute_default_live_scores(
    base_dynamic_files: Sequence[str],
    dynamic_specs: Sequence[_TableSpec],
    read_chunk_bytes: int,
    world_size: int,
    rank: int,
) -> Dict[str, int]:
    """Compute fallback live scores (baseline max + 1, clamped to INT64_MAX - 1)."""
    if not dynamic_specs:
        return {}
    if not base_dynamic_files:
        return {spec.name: 1 for spec in dynamic_specs}
    min_i64 = int(np.iinfo(np.int64).min)
    local_max = {spec.name: min_i64 for spec in dynamic_specs}
    for idx, path in enumerate(base_dynamic_files):
        if idx % world_size != rank:
            continue
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            for spec in dynamic_specs:
                if f"{spec.score_name}.npy" not in names:
                    continue
                chunk_rows = max(1, read_chunk_bytes // 8)
                for chunk in npz_util.iter_npz_entry(zf, spec.score_name, chunk_rows):
                    if len(chunk) > 0:
                        local_max[spec.name] = max(
                            local_max[spec.name], int(chunk.max())
                        )
    if world_size > 1:
        max_tensor = torch.tensor(
            [local_max[spec.name] for spec in dynamic_specs], dtype=torch.int64
        )
        dist.all_reduce(max_tensor, op=dist.ReduceOp.MAX)
        for i, spec in enumerate(dynamic_specs):
            local_max[spec.name] = int(max_tensor[i].item())
    return {
        spec.name: min(_INT64_MAX - 1, max(0, local_max[spec.name]) + 1)
        for spec in dynamic_specs
    }


def _iter_filtered_base_and_live(
    base_zf: Optional[zipfile.ZipFile],
    entry_name: str,
    keep_mask: np.ndarray,
    live_file_path: Optional[str],
    live_rows: int,
    dtype: np.dtype,
    trailing_shape: Tuple[int, ...],
    chunk_rows: int,
    fill_when_missing: bool = False,
    missing_fill_value: int = 0,
    unlink_live: bool = False,
) -> Iterator[np.ndarray]:
    """Yield filtered baseline chunks followed by live FeatureDB chunks."""
    row_cols = trailing_shape[0] if trailing_shape else 1
    row_bytes = int(row_cols * dtype.itemsize)

    if base_zf is not None and bool(keep_mask.any()):
        offset = 0
        for chunk in npz_util.iter_npz_entry(base_zf, entry_name, chunk_rows):
            n = len(chunk)
            slice_mask = keep_mask[offset : offset + n]
            offset += n
            if bool(slice_mask.any()):
                yield np.ascontiguousarray(chunk[slice_mask], dtype=dtype)
        if offset != len(keep_mask):
            raise ValueError(
                f"Baseline entry {entry_name!r} row count {offset} != "
                f"expected {len(keep_mask)}"
            )

    if live_rows > 0:
        if live_file_path is not None and os.path.exists(live_file_path):
            try:
                with open(live_file_path, "rb") as f:
                    remaining = live_rows
                    while remaining > 0:
                        cur = min(chunk_rows, remaining)
                        raw = f.read(cur * row_bytes)
                        if len(raw) != cur * row_bytes:
                            raise ValueError(
                                f"Truncated live file {live_file_path}: expected "
                                f"{cur * row_bytes} bytes, got {len(raw)}"
                            )
                        arr = np.frombuffer(raw, dtype=dtype)
                        if trailing_shape:
                            arr = arr.reshape((cur,) + trailing_shape)
                        yield np.ascontiguousarray(arr)
                        remaining -= cur
            finally:
                if unlink_live and os.path.exists(live_file_path):
                    os.remove(live_file_path)
        elif fill_when_missing:
            yield from _iter_fill_chunks(
                live_rows, dtype, missing_fill_value, chunk_rows, trailing_shape
            )
        else:
            raise FileNotFoundError(
                f"Missing live shard data file {live_file_path} for {live_rows} rows"
            )
    elif unlink_live and live_file_path is not None and os.path.exists(live_file_path):
        os.remove(live_file_path)


def _iter_merged_dynamic_part_entries(
    part_idx: int,
    base_zf: Optional[zipfile.ZipFile],
    dynamic_specs: Sequence[_TableSpec],
    delta_key_files: Mapping[str, Tuple[str, int]],
    shard_stats: Mapping[str, _DynamicShardStats],
    shard_dir: Optional[str],
    has_score: bool,
    default_live_scores: Mapping[str, int],
    default_values: Mapping[str, np.ndarray],
    read_chunk_bytes: int,
    part_rows_out: Dict[str, int],
) -> Iterator[Tuple[str, Any]]:
    """Yield merged baseline and FeatureDB entries one table at a time."""
    for spec in dynamic_specs:
        chunk_rows = max(1, read_chunk_bytes // max(1, 8 + spec.row_bytes))
        if base_zf is not None:
            delta_path, delta_count = delta_key_files[spec.name]
            delta_keys: np.ndarray = (
                np.memmap(delta_path, dtype=np.int64, mode="r", shape=(delta_count,))
                if delta_count > 0
                else np.empty(0, dtype=np.int64)
            )
            try:
                mask_chunks = [
                    _compute_keep_mask(chunk, delta_keys)
                    for chunk in npz_util.iter_npz_entry(
                        base_zf, spec.key_name, chunk_rows
                    )
                ]
            finally:
                del delta_keys
            if not mask_chunks:
                keep_mask = np.empty(0, dtype=bool)
            elif len(mask_chunks) == 1:
                keep_mask = mask_chunks[0]
            else:
                keep_mask = np.concatenate(mask_chunks)
            kept_base_rows = int(np.count_nonzero(keep_mask))
            del mask_chunks
        else:
            keep_mask = np.empty(0, dtype=bool)
            kept_base_rows = 0

        live_rows = shard_stats[spec.name].live_rows if spec.name in shard_stats else 0
        part_rows = kept_base_rows + live_rows
        part_rows_out[spec.name] = part_rows

        live_keys_path = (
            os.path.join(shard_dir, f"{spec.index}.live.keys")
            if shard_dir is not None
            else None
        )
        live_values_path = (
            os.path.join(shard_dir, f"{spec.index}.live.values")
            if shard_dir is not None
            else None
        )
        live_scores_path = (
            os.path.join(shard_dir, f"{spec.index}.live.scores")
            if shard_dir is not None and has_score
            else None
        )

        yield (
            spec.key_name,
            npz_util.StreamingArray(
                np.dtype(np.int64),
                (part_rows,),
                _iter_filtered_base_and_live(
                    base_zf,
                    spec.key_name,
                    keep_mask,
                    live_keys_path,
                    live_rows,
                    np.dtype(np.int64),
                    (),
                    chunk_rows,
                    unlink_live=True,
                ),
            ),
        )
        yield (
            spec.value_name,
            npz_util.StreamingArray(
                spec.storage_dtype,
                (part_rows, spec.row_cols),
                _iter_filtered_base_and_live(
                    base_zf,
                    spec.value_name,
                    keep_mask,
                    live_values_path,
                    live_rows,
                    spec.storage_dtype,
                    (spec.row_cols,),
                    chunk_rows,
                    unlink_live=True,
                ),
            ),
        )
        yield (
            spec.score_name,
            npz_util.StreamingArray(
                np.dtype(np.int64),
                (part_rows,),
                _iter_filtered_base_and_live(
                    base_zf,
                    spec.score_name,
                    keep_mask,
                    live_scores_path,
                    live_rows,
                    np.dtype(np.int64),
                    (),
                    chunk_rows,
                    fill_when_missing=not has_score,
                    missing_fill_value=default_live_scores.get(spec.name, 1),
                    unlink_live=True,
                ),
            ),
        )
        if part_idx == 0 and spec.default_value_name:
            yield spec.default_value_name, default_values[spec.default_value_name]
        del keep_mask


def _write_merged_dynamic_part(
    part_idx: int,
    num_parts: int,
    version_dir: str,
    base_dynamic_path: Optional[str],
    dynamic_specs: Sequence[_TableSpec],
    delta_key_files: Mapping[str, Tuple[str, int]],
    shard_stats: Mapping[str, _DynamicShardStats],
    shard_dir: Optional[str],
    has_score: bool,
    default_live_scores: Mapping[str, int],
    default_values: Mapping[str, np.ndarray],
    read_chunk_bytes: int,
) -> Dict[str, int]:
    """Merge baseline and FeatureDB shard rows into one dynamic NPZ part."""
    width = max(2, len(str(num_parts)))
    out_path = os.path.join(
        version_dir,
        f"sparse_dynamic_embedding-{part_idx:0{width}d}-of-{num_parts:0{width}d}.npz",
    )
    part_rows_by_table: Dict[str, int] = {}
    base_zf = (
        zipfile.ZipFile(base_dynamic_path, "r")
        if base_dynamic_path is not None
        else None
    )
    try:
        npz_util.savez_streaming(
            out_path,
            _iter_merged_dynamic_part_entries(
                part_idx=part_idx,
                base_zf=base_zf,
                dynamic_specs=dynamic_specs,
                delta_key_files=delta_key_files,
                shard_stats=shard_stats,
                shard_dir=shard_dir,
                has_score=has_score,
                default_live_scores=default_live_scores,
                default_values=default_values,
                read_chunk_bytes=read_chunk_bytes,
                part_rows_out=part_rows_by_table,
            ),
            atomic=False,
        )
    finally:
        if base_zf is not None:
            base_zf.close()
    return part_rows_by_table


def _coalesce_sorted_static_updates(
    updates: Sequence[_StaticShardUpdates], spec: _TableSpec
) -> Tuple[np.ndarray, np.ndarray]:
    """Deduplicate shard static updates in order and sort ascending by key."""
    non_empty = [u for u in updates if len(u.keys) > 0]
    if not non_empty:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, spec.row_cols), dtype=spec.storage_dtype),
        )
    if len(non_empty) == 1:
        keys = non_empty[0].keys
        vals = non_empty[0].values
    else:
        all_keys = np.concatenate([u.keys for u in non_empty])
        all_vals = np.concatenate([u.values for u in non_empty], axis=0)
        _, dedup_pos = _dedup_last_positions(all_keys)
        keys = all_keys[dedup_pos]
        vals = all_vals[dedup_pos]
    order = np.argsort(keys)
    return (
        np.ascontiguousarray(keys[order], dtype=np.int64),
        np.ascontiguousarray(vals[order], dtype=spec.storage_dtype),
    )


def _iter_merged_static_table(
    spec: _TableSpec,
    base_static_files: Sequence[str],
    upd_keys: np.ndarray,
    upd_values: np.ndarray,
    chunk_rows: int,
) -> Iterator[np.ndarray]:
    """Stream one merged static table in bounded chunks with sorted update scatter."""
    if base_static_files:
        offset = 0
        for path in base_static_files:
            with zipfile.ZipFile(path, "r") as zf:
                if f"{spec.name}.npy" not in zf.namelist():
                    continue
                for chunk in npz_util.iter_npz_entry(zf, spec.name, chunk_rows):
                    if chunk.ndim != 2 or chunk.shape[1] != spec.row_cols:
                        raise ValueError(
                            f"Baseline static table {spec.name!r} has unexpected "
                            f"chunk shape {chunk.shape}"
                        )
                    end = offset + len(chunk)
                    if end > spec.num_embeddings:
                        raise ValueError(
                            f"Baseline static table {spec.name!r} exceeds "
                            f"declared rows {spec.num_embeddings}"
                        )
                    if chunk.dtype != spec.storage_dtype:
                        chunk = np.ascontiguousarray(chunk, dtype=spec.storage_dtype)
                    if len(upd_keys) > 0:
                        lo = int(np.searchsorted(upd_keys, offset, side="left"))
                        hi = int(np.searchsorted(upd_keys, end, side="left"))
                        if hi > lo:
                            if not chunk.flags.writeable:
                                chunk = chunk.copy()
                            chunk[upd_keys[lo:hi] - offset] = upd_values[lo:hi]
                    yield chunk
                    offset = end
        if offset != spec.num_embeddings:
            raise ValueError(
                f"Baseline static table {spec.name!r} loaded {offset} rows, "
                f"expected {spec.num_embeddings}"
            )
        return

    zero_row = (
        distributed_quantize_embeddings(
            np.zeros((1, spec.dimension), dtype=np.float32),
            emb_dim=spec.dimension,
            emb_name=spec.name,
            quant_format=DISTRIBUTED_SPARSE_SUPPORTED_QUANT_FORMATS[0],
        )
        if spec.quantized
        else None
    )
    for offset in range(0, spec.num_embeddings, chunk_rows):
        cur = min(chunk_rows, spec.num_embeddings - offset)
        end = offset + cur
        if zero_row is not None:
            chunk = np.broadcast_to(zero_row, (cur, spec.row_cols)).copy()
        else:
            chunk = np.zeros((cur, spec.row_cols), dtype=spec.storage_dtype)
        if len(upd_keys) > 0:
            lo = int(np.searchsorted(upd_keys, offset, side="left"))
            hi = int(np.searchsorted(upd_keys, end, side="left"))
            if hi > lo:
                chunk[upd_keys[lo:hi] - offset] = upd_values[lo:hi]
        yield chunk


def _write_merged_static_npz(
    version_dir: str,
    base_static_files: Sequence[str],
    static_specs: Sequence[_TableSpec],
    updates_by_table: Mapping[str, Sequence[_StaticShardUpdates]],
    read_chunk_bytes: int,
) -> None:
    """Merge baseline static tables with FeatureDB updates and stream to NPZ."""
    out_path = os.path.join(version_dir, "sparse_embeddings-00-of-01.npz")
    if not static_specs:
        npz_util.savez_streaming(out_path, {}, atomic=False)
        return

    def _iter_entries() -> Iterator[Tuple[str, Any]]:
        for spec in static_specs:
            chunk_rows = max(1, read_chunk_bytes // max(1, spec.row_bytes))
            upd_keys, upd_values = _coalesce_sorted_static_updates(
                updates_by_table.get(spec.name, ()), spec
            )
            yield (
                spec.name,
                npz_util.StreamingArray(
                    spec.storage_dtype,
                    (spec.num_embeddings, spec.row_cols),
                    _iter_merged_static_table(
                        spec, base_static_files, upd_keys, upd_values, chunk_rows
                    ),
                ),
            )

    npz_util.savez_streaming(out_path, _iter_entries(), atomic=False)


def _build_updated_embedding_meta(
    base_emb_meta: Mapping[str, Any],
    dynamic_total_rows: Mapping[str, int],
    table_specs: Mapping[str, _TableSpec],
) -> Dict[str, Any]:
    """Update dynamic table row counts, memory, and storage_shape in metadata."""
    new_meta = copy.deepcopy(dict(base_emb_meta))
    for name, spec in table_specs.items():
        if not spec.is_dynamic:
            continue
        total_rows = int(dynamic_total_rows[name])
        entry = new_meta[name]
        entry["shape"] = [total_rows, spec.dimension]
        entry["memory"] = total_rows * spec.row_bytes
        if "storage_shape" in entry:
            entry["storage_shape"] = [total_rows, spec.row_bytes]
    return new_meta


def _verify_version_npz_files(version_dir: str, num_dynamic_parts: int) -> None:
    """Ensure rank 0 sees every merged NPZ shard before publishing READY."""
    static_npz = os.path.join(version_dir, "sparse_embeddings-00-of-01.npz")
    if not os.path.isfile(static_npz) or os.path.getsize(static_npz) == 0:
        raise FileNotFoundError(
            f"Missing or empty merged static NPZ on rank 0: {static_npz}"
        )
    if num_dynamic_parts <= 0:
        return
    width = max(2, len(str(num_dynamic_parts)))
    for part_idx in range(num_dynamic_parts):
        dyn_npz = os.path.join(
            version_dir,
            f"sparse_dynamic_embedding-{part_idx:0{width}d}-of-"
            f"{num_dynamic_parts:0{width}d}.npz",
        )
        if not os.path.isfile(dyn_npz) or os.path.getsize(dyn_npz) == 0:
            raise FileNotFoundError(
                f"Missing or empty merged dynamic NPZ shard on rank 0: {dyn_npz}. "
                "Multi-node dump_fsview requires model_dir on a shared filesystem."
            )


def _load_pipeline_config_any(pipeline_config_path: str) -> Any:
    """Load pipeline config from local path or fsspec URI (e.g. oss://)."""
    fs, _ = filesystem_util.url_to_fs(pipeline_config_path)
    if fs is None:
        return config_util.load_pipeline_config(pipeline_config_path)
    suffix = ".json" if pipeline_config_path.endswith(".json") else ".config"
    with fs.open(pipeline_config_path, "r") as rf:
        content = rf.read()
    with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=True) as tf:
        tf.write(content)
        tf.flush()
        return config_util.load_pipeline_config(tf.name)


@dataclass(frozen=True)
class _RemotePublishContext:
    """Remote storage state needed for parallel upload and publish."""

    fs: Any
    stage_dir: str
    remote_versions: str
    remote_current: str
    keep_versions: int


def _upload_remote_file(fs: Any, local_path: str, remote_path: str) -> None:
    """Upload one local file to *remote_path* using a large copy buffer."""
    with open(local_path, "rb", buffering=_REMOTE_COPY_BUFFER_BYTES) as lf:
        with fs.open(remote_path, "wb") as rf:
            shutil.copyfileobj(lf, rf, length=_REMOTE_COPY_BUFFER_BYTES)


def _publish_remote_version(
    remote_ctx: _RemotePublishContext,
    dump_version: str,
    result_payload: Optional[Mapping[str, Any]],
    effective_workers: int,
    world_size: int,
    rank: int,
) -> None:
    """Upload staged version artifacts in parallel across ranks and publish."""
    local_ver_dir = os.path.join(
        remote_ctx.stage_dir, SPARSE_FS_DUMP_DIR, VERSIONS_DIR, dump_version
    )
    remote_ver_dir = f"{remote_ctx.remote_versions}/{dump_version}"

    if rank == 0:
        remote_ctx.fs.makedirs(remote_ver_dir, exist_ok=True)
        payload_names = [
            name
            for name in sorted(os.listdir(local_ver_dir))
            if name != READY_FILE and os.path.isfile(os.path.join(local_ver_dir, name))
        ]
    else:
        payload_names = []

    if world_size > 1:
        bcast_names: List[Any] = [payload_names]
        dist.broadcast_object_list(bcast_names, src=0)
        payload_names = list(bcast_names[0])

    # Upload NPZ and JSON payloads striped across ranks/threads before READY so
    # all ranks share remote bandwidth while keeping readers gated on READY.
    my_names = payload_names[rank::world_size]
    if my_names:
        upload_workers = min(effective_workers, len(my_names))
        with ThreadPoolExecutor(max_workers=upload_workers) as pool:
            futures = [
                pool.submit(
                    _upload_remote_file,
                    remote_ctx.fs,
                    os.path.join(local_ver_dir, name),
                    f"{remote_ver_dir}/{name}",
                )
                for name in my_names
            ]
            for fut in futures:
                fut.result()

    if world_size > 1:
        dist.barrier()

    if rank != 0:
        return

    with remote_ctx.fs.open(f"{remote_ver_dir}/{READY_FILE}", "wb") as rf:
        rf.write(b"")
    if result_payload is not None:
        with remote_ctx.fs.open(remote_ctx.remote_current, "wb") as cf:
            cf.write((json.dumps(result_payload, indent=2) + "\n").encode("utf-8"))

    if remote_ctx.keep_versions > 0 and remote_ctx.fs.exists(
        remote_ctx.remote_versions
    ):
        ready_remote: List[str] = []
        for entry in sorted(remote_ctx.fs.ls(remote_ctx.remote_versions, detail=False)):
            vname = os.path.basename(entry.rstrip("/"))
            if not vname or _is_temp_artifact_name(vname):
                continue
            if remote_ctx.fs.exists(
                f"{remote_ctx.remote_versions}/{vname}/{READY_FILE}"
            ):
                ready_remote.append(vname)
        if len(ready_remote) > remote_ctx.keep_versions:
            for old_ver in ready_remote[: -remote_ctx.keep_versions]:
                if old_ver == dump_version:
                    continue
                with contextlib.suppress(Exception):
                    remote_ctx.fs.rm(
                        f"{remote_ctx.remote_versions}/{old_ver}", recursive=True
                    )


@contextlib.contextmanager
def _resolve_working_model_dir(
    model_dir: str,
    rank: int,
    world_size: int,
    keep_versions: int,
) -> Iterator[Tuple[str, List[str], Optional[_RemotePublishContext]]]:
    """Provide a local POSIX working model_dir, staging oss:// URIs when needed."""
    fs, _ = filesystem_util.url_to_fs(model_dir)
    if fs is None:
        yield model_dir, [], None
        return

    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    if world_size > local_world_size:
        raise ValueError(
            f"Multi-node dump_fsview does not support remote URI model_dir "
            f"({model_dir!r}); mount the bucket on a shared path or run single-node."
        )

    remote_root = model_dir.rstrip("/")
    remote_sparse = f"{remote_root}/sparse"
    remote_dump_root = f"{remote_root}/{SPARSE_FS_DUMP_DIR}"
    remote_versions = f"{remote_dump_root}/{VERSIONS_DIR}"
    remote_current = f"{remote_dump_root}/{CURRENT_JSON}"

    stage_dir = ""
    remote_existing: List[str] = []
    if rank == 0:
        cache_base = os.environ.get("LOCAL_CACHE_DIR") or None
        if cache_base:
            os.makedirs(cache_base, exist_ok=True)
        stage_dir = tempfile.mkdtemp(dir=cache_base, prefix="tzrec_dump_stage_")
        try:
            has_remote_sparse = bool(fs.exists(remote_sparse))
            top_meta_files = ("model_acc.json", "dense_meta.json", "pipeline.config")
            found_any = has_remote_sparse or bool(fs.exists(remote_root))
            for meta_name in top_meta_files:
                remote_meta = f"{remote_root}/{meta_name}"
                if fs.exists(remote_meta):
                    found_any = True
                    with fs.open(remote_meta, "rb") as rf:
                        with open(os.path.join(stage_dir, meta_name), "wb") as wf:
                            shutil.copyfileobj(rf, wf, length=_REMOTE_COPY_BUFFER_BYTES)
            if not found_any:
                raise FileNotFoundError(
                    f"Remote model_dir does not exist: {remote_root}"
                )
            if has_remote_sparse:
                local_sparse = os.path.join(stage_dir, "sparse")
                os.makedirs(local_sparse, exist_ok=True)
                for remote_entry in fs.ls(remote_sparse, detail=False):
                    base_name = os.path.basename(remote_entry.rstrip("/"))
                    if not base_name:
                        continue
                    src_uri = (
                        remote_entry
                        if "://" in remote_entry
                        else f"{remote_sparse}/{base_name}"
                    )
                    with fs.open(src_uri, "rb") as rf:
                        with open(os.path.join(local_sparse, base_name), "wb") as wf:
                            shutil.copyfileobj(rf, wf, length=_REMOTE_COPY_BUFFER_BYTES)
            if fs.exists(remote_current):
                local_dump_root = os.path.join(stage_dir, SPARSE_FS_DUMP_DIR)
                os.makedirs(local_dump_root, exist_ok=True)
                with fs.open(remote_current, "rb") as rf:
                    with open(os.path.join(local_dump_root, CURRENT_JSON), "wb") as wf:
                        shutil.copyfileobj(rf, wf, length=_REMOTE_COPY_BUFFER_BYTES)
            if fs.exists(remote_versions):
                remote_existing = sorted(
                    os.path.basename(p.rstrip("/"))
                    for p in fs.ls(remote_versions, detail=False)
                    if os.path.basename(p.rstrip("/"))
                )
        except BaseException:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    if world_size > 1:
        bcast = [stage_dir]
        dist.broadcast_object_list(bcast, src=0)
        stage_dir = str(bcast[0])

    remote_ctx = _RemotePublishContext(
        fs=fs,
        stage_dir=stage_dir,
        remote_versions=remote_versions,
        remote_current=remote_current,
        keep_versions=keep_versions,
    )
    failed = False
    try:
        yield stage_dir, remote_existing, remote_ctx
    except BaseException:
        failed = True
        raise
    finally:
        if not failed and world_size > 1 and dist.is_initialized():
            dist.barrier()
        if rank == 0 and stage_dir:
            shutil.rmtree(stage_dir, ignore_errors=True)


def dump_fsview(
    pipeline_config_path: str,
    model_dir: str,
    edit_config_json: Optional[str] = None,
    max_workers: Optional[int] = None,
    read_chunk_size_mb: int = _DEFAULT_READ_CHUNK_SIZE_MB,
    keep_versions: int = _DEFAULT_KEEP_VERSIONS,
    read_timeout_secs: int = _DEFAULT_READ_TIMEOUT_SECS,
) -> Optional[Dict[str, Any]]:
    """Dump a FeatureDB FeatureView into ``<model_dir>/sparse_fs_dump``.

    Pulls ``[0, end_ts]`` concurrently across shards from the FeatureView
    configured in ``pipeline_config_path``, merges with the baseline
    ``<model_dir>/sparse`` snapshot using zero-shuffle filtering (or builds a
    standalone snapshot directly from FeatureDB when no baseline ``sparse/``
    data exists), writes ``sparse_dynamic_embedding-*.npz``,
    ``sparse_embeddings-00-of-01.npz``, updated ``sparse_embedding.json``,
    ``fsview_dump_meta.json``, and ``READY``, then publishes
    ``sparse_fs_dump/current.json`` (atomically via temp-and-replace locally,
    or via direct write for remote URIs such as ``oss://``).

    Args:
        pipeline_config_path: Path to the streaming training pipeline config.
        model_dir: Exported model directory (with or without baseline
            ``sparse/``) where ``sparse_fs_dump/`` will be written.
        edit_config_json: Optional JSON string overrides for ``pipeline_config``.
        max_workers: Concurrent shard/part worker threads per rank.
        read_chunk_size_mb: Streaming chunk budget in MiB for compaction,
            baseline score scans, and NPZ merging.
        keep_versions: Maximum READY versions retained under
            ``sparse_fs_dump/versions``, including the newly published one
            (0 keeps all).
        read_timeout_secs: HTTP read timeout per shard stream in seconds.

    Returns:
        Published ``current.json`` payload on rank 0, or None on non-zero ranks.
    """
    if read_chunk_size_mb <= 0:
        raise ValueError("read_chunk_size_mb must be > 0")
    if keep_versions < 0:
        raise ValueError("keep_versions must be >= 0")
    if read_timeout_secs <= 0:
        raise ValueError("read_timeout_secs must be > 0")

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    initialized_pg = False
    if world_size > 1 and not (dist.is_available() and dist.is_initialized()):
        dist.init_process_group(backend="gloo")
        initialized_pg = True

    try:
        pipeline_config = _load_pipeline_config_any(pipeline_config_path)
        if edit_config_json:
            config_util.edit_config(pipeline_config, json.loads(edit_config_json))

        train_config = pipeline_config.train_config
        if not train_config.HasField("delta_embedding_dump_config"):
            raise ValueError(
                "pipeline_config.train_config.delta_embedding_dump_config is required"
            )
        delta_cfg = train_config.delta_embedding_dump_config
        if not delta_cfg.HasField("feature_store_config"):
            raise ValueError(
                "delta_embedding_dump_config.feature_store_config is required"
            )
        fs_settings = FeatureStoreUploadSettings.from_proto(
            delta_cfg.feature_store_config
        )
        effective_workers = (
            int(max_workers) if max_workers is not None else fs_settings.max_workers
        )
        if effective_workers <= 0:
            raise ValueError("max_workers must be > 0")

        is_quantized = (
            delta_cfg.quant_type == DeltaEmbeddingQuantType.DELTA_EMBEDDING_QUANT_INT8
        )
        expected_field_type = (
            FEATURE_STORE_EMBEDDING_TYPE_UINT8
            if is_quantized
            else FEATURE_STORE_EMBEDDING_TYPE_FLOAT
        )
        expected_value_dtype = np.dtype(np.uint8 if is_quantized else np.float32)

        with _resolve_working_model_dir(model_dir, rank, world_size, keep_versions) as (
            working_model_dir,
            remote_existing_versions,
            remote_ctx,
        ):
            (
                base_emb_meta,
                base_feat_meta,
                table_specs,
                base_static_files,
                base_dynamic_files,
                has_baseline,
            ) = _resolve_sparse_contract(
                working_model_dir, pipeline_config, is_quantized
            )
            dynamic_specs = [spec for spec in table_specs.values() if spec.is_dynamic]
            static_specs = [
                spec for spec in table_specs.values() if not spec.is_dynamic
            ]

            view, score_field = _open_feature_view(
                fs_settings, expected_field_type, read_timeout_secs
            )
            base_fields = [view.pk_field, view.sk_field, view.embedding_field]

            dump_root = os.path.join(working_model_dir, SPARSE_FS_DUMP_DIR)
            versions_root = os.path.join(dump_root, VERSIONS_DIR)
            current_path = os.path.join(dump_root, CURRENT_JSON)

            published_ready = False
            created_version_dir: Optional[str] = None

            try:
                if rank == 0:
                    shard_count = view.get_shard_count()
                    if type(shard_count) is not int or shard_count <= 0:
                        raise ValueError(
                            f"Invalid FeatureDB shard_count: {shard_count!r}"
                        )
                    end_ts = _resolve_server_end_ts(
                        view, fs_settings.version, base_fields
                    )
                    os.makedirs(versions_root, exist_ok=True)
                    dump_version = _allocate_dump_version(
                        versions_root,
                        current_path,
                        existing_versions=remote_existing_versions,
                    )
                    version_dir = os.path.join(versions_root, dump_version)
                    os.makedirs(version_dir, exist_ok=True)
                    created_version_dir = version_dir
                    broadcast_state: List[Any] = [
                        end_ts,
                        shard_count,
                        dump_version,
                        score_field,
                    ]
                else:
                    broadcast_state = [0, 0, "", None]

                if world_size > 1:
                    dist.broadcast_object_list(broadcast_state, src=0)
                end_ts = int(broadcast_state[0])
                shard_count = int(broadcast_state[1])
                dump_version = str(broadcast_state[2])
                score_field = (
                    str(broadcast_state[3]) if broadcast_state[3] is not None else None
                )
                has_score = score_field is not None
                version_dir = os.path.join(versions_root, dump_version)

                output_fields = list(base_fields)
                if score_field is not None:
                    output_fields.append(score_field)

                num_output_parts = (
                    max(len(base_dynamic_files), shard_count, 1) if dynamic_specs else 0
                )
                my_shards = [s for s in range(shard_count) if s % world_size == rank]
                my_parts = [
                    p for p in range(num_output_parts) if p % world_size == rank
                ]
                read_chunk_bytes = int(read_chunk_size_mb) * _BYTES_PER_MIB

                if my_parts:
                    os.makedirs(version_dir, exist_ok=True)

                if rank == 0:
                    logger.info(
                        "Starting sparse_fs_dump: project=%s view=%s fs_version=%s "
                        "dump_version=%s end_ts=%s shards=%s output_parts=%s "
                        "has_score=%s score_field=%s has_baseline=%s",
                        fs_settings.project_name,
                        fs_settings.feature_view_name,
                        fs_settings.version,
                        dump_version,
                        end_ts,
                        shard_count,
                        num_output_parts,
                        has_score,
                        score_field,
                        has_baseline,
                    )

                default_live_scores = (
                    _compute_default_live_scores(
                        base_dynamic_files,
                        dynamic_specs,
                        read_chunk_bytes,
                        world_size,
                        rank,
                    )
                    if not has_score
                    else {}
                )

                with (
                    tempfile.TemporaryDirectory(
                        prefix=f"tzrec_dump_fsview_r{rank}_"
                    ) as tmp_root,
                    _WorkerViewPool(view, read_timeout_secs) as view_pool,
                ):
                    shard_dyn_stats: Dict[int, Dict[str, _DynamicShardStats]] = {}
                    static_updates_by_shard: Dict[
                        int, Dict[str, _StaticShardUpdates]
                    ] = {}
                    local_table_rows: Dict[str, int] = {
                        spec.name: 0 for spec in dynamic_specs
                    }
                    if my_shards:
                        pool_size = min(effective_workers, len(my_shards))
                        with ThreadPoolExecutor(max_workers=pool_size) as pool:
                            if has_baseline:
                                futures = [
                                    pool.submit(
                                        _pull_and_compact_shard,
                                        shard_id,
                                        view_pool,
                                        fs_settings.version,
                                        end_ts,
                                        output_fields,
                                        score_field,
                                        table_specs,
                                        expected_value_dtype,
                                        tmp_root,
                                        read_chunk_bytes,
                                        True,
                                    )
                                    for shard_id in my_shards
                                ]
                                for fut in futures:
                                    shard_id, dyn_stats, static_upd = fut.result()
                                    shard_dyn_stats[shard_id] = dyn_stats
                                    static_updates_by_shard[shard_id] = static_upd
                            else:
                                direct_futures = [
                                    pool.submit(
                                        _pull_and_write_direct_shard,
                                        shard_id,
                                        view_pool,
                                        fs_settings.version,
                                        end_ts,
                                        output_fields,
                                        score_field,
                                        table_specs,
                                        dynamic_specs,
                                        expected_value_dtype,
                                        tmp_root,
                                        version_dir,
                                        num_output_parts,
                                        default_live_scores,
                                        read_chunk_bytes,
                                    )
                                    for shard_id in my_shards
                                ]
                                for fut in direct_futures:
                                    shard_id, part_rows, static_upd = fut.result()
                                    for name, cnt in part_rows.items():
                                        local_table_rows[name] += cnt
                                    static_updates_by_shard[shard_id] = static_upd

                    # Gather static updates onto rank 0 preserving shard order.
                    local_static_updates: Dict[str, _StaticShardUpdates] = {}
                    for spec in static_specs:
                        shard_keys = [
                            static_updates_by_shard[s][spec.name].keys
                            for s in sorted(static_updates_by_shard)
                            if len(static_updates_by_shard[s][spec.name].keys) > 0
                        ]
                        shard_vals = [
                            static_updates_by_shard[s][spec.name].values
                            for s in sorted(static_updates_by_shard)
                            if len(static_updates_by_shard[s][spec.name].keys) > 0
                        ]
                        if shard_keys:
                            local_static_updates[spec.name] = _StaticShardUpdates(
                                keys=np.concatenate(shard_keys),
                                values=np.concatenate(shard_vals, axis=0),
                            )
                        else:
                            local_static_updates[spec.name] = _StaticShardUpdates(
                                keys=np.empty(0, dtype=np.int64),
                                values=np.empty(
                                    (0, spec.row_cols), dtype=spec.storage_dtype
                                ),
                            )
                    gathered_static = _gather_static_updates_to_rank0(
                        local_static_updates, static_specs, world_size, rank
                    )
                    del local_static_updates, static_updates_by_shard

                    if has_baseline and dynamic_specs:
                        with _shared_delta_keys_dir(rank, world_size) as (
                            delta_dir,
                            is_delta_writer,
                            has_remote_delta_nodes,
                        ):
                            delta_key_files = _build_shared_delta_keys(
                                dynamic_specs=dynamic_specs,
                                shard_dyn_stats=shard_dyn_stats,
                                tmp_root=tmp_root,
                                delta_dir=delta_dir,
                                is_node_writer=is_delta_writer,
                                has_remote_nodes=has_remote_delta_nodes,
                                world_size=world_size,
                                rank=rank,
                            )
                            if my_parts:
                                default_values = (
                                    _load_default_value_arrays(
                                        base_dynamic_files, dynamic_specs
                                    )
                                    if rank == 0 and 0 in my_parts
                                    else {}
                                )
                                part_pool_size = min(effective_workers, len(my_parts))
                                with ThreadPoolExecutor(
                                    max_workers=part_pool_size
                                ) as pool:
                                    part_futures = [
                                        pool.submit(
                                            _write_merged_dynamic_part,
                                            part_idx,
                                            num_output_parts,
                                            version_dir,
                                            base_dynamic_files[part_idx]
                                            if part_idx < len(base_dynamic_files)
                                            else None,
                                            dynamic_specs,
                                            delta_key_files,
                                            shard_dyn_stats.get(part_idx, {}),
                                            os.path.join(tmp_root, f"shard_{part_idx}")
                                            if part_idx in shard_dyn_stats
                                            else None,
                                            has_score,
                                            default_live_scores,
                                            default_values,
                                            read_chunk_bytes,
                                        )
                                        for part_idx in my_parts
                                    ]
                                    for fut in part_futures:
                                        part_rows = fut.result()
                                        for name, cnt in part_rows.items():
                                            local_table_rows[name] += cnt

                    if rank == 0:
                        _write_merged_static_npz(
                            version_dir,
                            base_static_files,
                            static_specs,
                            gathered_static,
                            read_chunk_bytes,
                        )

                    if dynamic_specs and world_size > 1:
                        counts_tensor = torch.tensor(
                            [local_table_rows[spec.name] for spec in dynamic_specs],
                            dtype=torch.int64,
                        )
                        dist.all_reduce(counts_tensor, op=dist.ReduceOp.SUM)
                        dynamic_total_rows = {
                            spec.name: int(counts_tensor[i].item())
                            for i, spec in enumerate(dynamic_specs)
                        }
                    else:
                        dynamic_total_rows = local_table_rows

                    if world_size > 1:
                        dist.barrier()

                    result_payload: Optional[Dict[str, Any]] = None
                    if rank == 0:
                        _verify_version_npz_files(version_dir, num_output_parts)
                        new_emb_meta = _build_updated_embedding_meta(
                            base_emb_meta, dynamic_total_rows, table_specs
                        )
                        for filename in (
                            "sparse_embeddings-00-of-01.json",
                            "sparse_embedding.json",
                        ):
                            _atomic_write_json(
                                os.path.join(version_dir, filename),
                                new_emb_meta,
                                indent=4,
                                sort_keys=False,
                            )
                        _atomic_write_json(
                            os.path.join(version_dir, "sparse_features.json"),
                            base_feat_meta,
                            indent=4,
                            sort_keys=False,
                        )

                        dumped_at = _utc_now()
                        dump_meta = {
                            "start_ts": 0,
                            "end_ts": int(end_ts),
                            "region": fs_settings.region,
                            "project_name": fs_settings.project_name,
                            "feature_view_name": fs_settings.feature_view_name,
                            "version": fs_settings.version,
                            "dump_version": dump_version,
                            "shard_count": int(shard_count),
                            "num_dynamic_parts": int(num_output_parts),
                            "quant_type": DeltaEmbeddingQuantType.Name(
                                delta_cfg.quant_type
                            ),
                            "has_score": bool(has_score),
                            "has_baseline_sparse": bool(has_baseline),
                            "dumped_at": dumped_at,
                        }
                        _atomic_write_json(
                            os.path.join(version_dir, META_JSON), dump_meta, indent=2
                        )
                        result_payload = {
                            "version": dump_version,
                            "end_ts": int(end_ts),
                            "feature_view_name": fs_settings.feature_view_name,
                            "fs_version": fs_settings.version,
                            "has_score": bool(has_score),
                            "created_at": dumped_at,
                        }

                    if remote_ctx is not None:
                        _publish_remote_version(
                            remote_ctx=remote_ctx,
                            dump_version=dump_version,
                            result_payload=result_payload,
                            effective_workers=effective_workers,
                            world_size=world_size,
                            rank=rank,
                        )
                    if rank == 0:
                        _atomic_write_text(os.path.join(version_dir, READY_FILE), "")
                        published_ready = True
                        assert result_payload is not None
                        _atomic_write_json(current_path, result_payload, indent=2)
                        if remote_ctx is None:
                            _prune_old_versions(
                                dump_root,
                                versions_root,
                                keep_versions,
                                dump_version,
                            )
                        logger.info(
                            "Completed sparse_fs_dump version=%s end_ts=%s "
                            "dynamic_rows=%s",
                            dump_version,
                            end_ts,
                            dynamic_total_rows,
                        )

                    if world_size > 1:
                        dist.barrier()
                    return result_payload
            except BaseException:
                if (
                    rank == 0
                    and not published_ready
                    and created_version_dir is not None
                    and world_size == 1
                ):
                    shutil.rmtree(created_version_dir, ignore_errors=True)
                raise
            finally:
                _close_view_session(view)
    finally:
        if initialized_pg and dist.is_initialized():
            dist.destroy_process_group()
