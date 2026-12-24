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

"""Convert TZRec ranker checkpoints to partial fine-tune seeds for DlrmHSTU."""

import argparse
import filecmp
import json
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import torch
from torch.distributed import checkpoint as dcp
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)

from tzrec.main import _create_features, _create_model
from tzrec.protos.feature_pb2 import DynamicEmbedding
from tzrec.utils import checkpoint_util, config_util
from tzrec.utils.logging_util import logger


@dataclass(frozen=True)
class _Table:
    """A physical table, independent of the collection used to pool its rows."""

    name: str
    key: str
    module: str
    fields: FrozenSet[Tuple[str, str]]
    codecs: FrozenSet[bytes]
    shape: Tuple[int, int]
    dtype: torch.dtype
    dynamic: Optional[DynamicEmbedding]

    def differences(self, other: "_Table") -> List[str]:
        """Return incompatibilities that a table alias cannot override."""
        return [
            key
            for key in ("shape", "dtype", "codecs", "dynamic")
            if getattr(self, key) != getattr(other, key)
        ]


def _codec(config: Any) -> bytes:
    """Compare ID-producing feature config independently of sequence layout."""
    spec = type(config)()
    spec.CopyFrom(config)
    for field in (
        "feature_name",
        "embedding_name",
        "embedding_dim",
        "expression",
        "init_fn",
        "trainable",
        "dynamicemb",
        "embedding_constraints",
        "data_type",
        "sequence_length",
        "sequence_delim",
        "sequence_fields",
        "value_dim",
        "pooling",
        "separator",
        "use_mask",
        "use_weight",
        "weight_expression",
        "weighted",
    ):
        if field in spec.DESCRIPTOR.fields_by_name:
            spec.ClearField(field)
    return (
        config.DESCRIPTOR.full_name.encode()
        + b"\0"
        + spec.SerializePartialToString(deterministic=True)
    )


def _dynamic_policy(config: Any) -> Optional[DynamicEmbedding]:
    """Compare native dynamic storage and admission settings, excluding init."""
    if not hasattr(config, "dynamicemb") or not config.HasField("dynamicemb"):
        return None
    dynamic = DynamicEmbedding()
    dynamic.CopyFrom(config.dynamicemb)
    for field in ("initializer_args", "eval_initializer_args", "init_table"):
        dynamic.ClearField(field)
    if dynamic.score_strategy != "STEP":
        raise ValueError("Only STEP-scored dynamic embeddings are supported")
    return dynamic


def _inventory(path: Path) -> Tuple[Dict[str, _Table], Dict[str, torch.Tensor]]:
    """Build the actual collections so wide, shared and suffixed names survive."""
    cfg = config_util.load_pipeline_config(str(path))
    if cfg.train_config.HasField("rocksdb_config"):
        raise ValueError("RocksDB checkpoints require a backend-specific conversion")
    data = cfg.data_config
    features = _create_features(list(cfg.feature_configs), data)
    model = _create_model(
        cfg.model_config,
        features,
        list(data.label_fields),
        sample_weights=list(data.sample_weight_fields),
    )
    by_name = {f.name: f.config for f in features}
    state = {"model." + k: v for k, v in model.state_dict().items()}
    tables = []
    for path_name, collection in model.named_modules():
        if isinstance(collection, EmbeddingBagCollection):
            configs, weights = collection.embedding_bag_configs(), "embedding_bags"
        elif isinstance(collection, EmbeddingCollection):
            configs, weights = collection.embedding_configs(), "embeddings"
        else:
            continue
        for table in configs:
            key = f"model.{path_name}.{weights}.{table.name}.weight"
            if (
                ".mc_ebc." in key
                or ".mc_ec_dict." in key
                or any(c in table.name for c in "/*?[]")
            ):
                raise ValueError(f"Unsupported collection or table name: {key}")
            inputs = [by_name[n] for n in table.feature_names]
            policy = _dynamic_policy(inputs[0])
            if any(_dynamic_policy(c) != policy for c in inputs[1:]):
                raise ValueError(f"Conflicting admission policies: {key}")
            dtype = state.pop(key).dtype
            if policy is not None and dtype != torch.float32:
                raise ValueError(f"Only FP32 dynamic embeddings are supported: {key}")
            # DynamicEmbDump starts at "model" above TrainWrapper.model.
            tables.append(
                _Table(
                    name=table.name,
                    key=key,
                    module=f"model.model.{path_name}",
                    fields=frozenset(
                        (c.feature_name, getattr(c, "expression", "")) for c in inputs
                    ),
                    codecs=frozenset(_codec(c) for c in inputs),
                    shape=(table.num_embeddings, table.embedding_dim),
                    dtype=dtype,
                    dynamic=policy,
                )
            )
    counts = Counter(t.name for t in tables)
    return {t.name if counts[t.name] == 1 else t.key: t for t in tables}, state


def _match_tables(
    src: Dict[str, _Table], dst: Dict[str, _Table], rules: Dict[str, Any]
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Any]]:
    """Match by explicit alias, physical name, then unique feature identity."""
    aliases = rules.get("tables", {})
    fresh = set(rules.get("fresh", []))
    if set(rules) - {"tables", "dense", "fresh"} or fresh.intersection(aliases):
        raise ValueError("Unknown mapping field or conflicting fresh/alias rules")
    unknown = (set(aliases) | fresh) - dst.keys()
    if unknown or set(aliases.values()) - src.keys():
        raise ValueError(
            f"Unknown mapping keys: {unknown}, {set(aliases.values()) - src.keys()}"
        )
    matched, skipped, blocked = {}, {}, {}
    for name, target in dst.items():
        if name in fresh:
            skipped[name] = "explicit fresh"
            continue
        if name in aliases:
            candidates = [aliases[name]]
        else:
            candidates = [k for k, s in src.items() if target.name == s.name]
            if not candidates:
                candidates = [
                    k
                    for k, s in src.items()
                    if target.fields == s.fields and not s.name.endswith("_wide")
                ]
        if not candidates:
            skipped[name] = "new table"
            continue
        valid = []
        errors = {}
        for k in candidates:
            diff = target.differences(src[k])
            if name not in aliases and target.fields != src[k].fields:
                diff.append("feature identity")
            if diff:
                errors[k] = diff
            else:
                valid.append(k)
        if len(valid) != 1:
            blocked[name] = {"ambiguous": valid, "incompatible": errors}
        else:
            matched[name] = valid[0]
    return matched, skipped, blocked


def _dynamic_files(source: Path, table: _Table) -> Tuple[List[Path], int, int]:
    """Validate every native FP32 STEP shard and its optional admission counter."""
    policy = table.dynamic
    assert policy is not None
    has_counter = policy.HasField("frequency_admission_strategy")
    prefix = source / "dynamicemb" / table.module / table.name
    meta_path = Path(f"{prefix}_opt_args.json")
    meta = json.loads(meta_path.read_text())
    count = meta["num_shards"]
    if (
        count < 1
        or meta["embedding_dim"] != table.shape[1]
        or meta["embedding_dtype"] != "float32"
    ):
        raise ValueError(f"Unexpected dynamic embedding layout: {table.key}")
    files = [meta_path]
    rows = counters = 0
    for rank in range(count):
        suffix = f".rank_{rank}.world_size_{count}"
        for kind, widths in [
            ("emb", {"keys": 8, "values": 4 * table.shape[1], "scores": 8}),
            ("counter", {"keys": 8, "frequencies": 8}),
        ]:
            parts = [Path(f"{prefix}_{kind}_{field}{suffix}") for field in widths]
            if kind == "counter" and not has_counter:
                if any(p.exists() for p in parts):
                    raise ValueError(f"Unexpected admission counter: {table.key}")
                continue
            n = parts[0].stat().st_size // 8
            for part, width in zip(parts, widths.values()):
                if part.stat().st_size != n * width:
                    raise ValueError(f"Invalid dynamic embedding shard: {part}")
            files.extend(parts)
            if kind == "emb":
                rows += n
            else:
                counters += n
    counter_capacity = (
        policy.frequency_admission_strategy.counter_capacity or policy.max_capacity
    )
    if rows > policy.max_capacity or counters > counter_capacity:
        raise ValueError(f"Insufficient dynamic embedding capacity: {table.key}")
    return files, rows, counters


def _write_seed(
    source: Path,
    stage: Path,
    transfers: Dict[str, str],
    metadata: Dict[str, Any],
    dynamic: Dict[str, List[str]],
    copies: List[Tuple[Path, Path]],
) -> None:
    """Write DCP tensors and native table shards without optimizer state."""
    inputs = {
        k: torch.empty(metadata[k].size, dtype=metadata[k].properties.dtype)
        for k in set(transfers.values())
    }
    if inputs:
        dcp.load(inputs, checkpoint_id=source / "model", no_dist=True)
    dcp.save(
        {k: inputs[v] for k, v in transfers.items()},
        checkpoint_id=stage / "model",
        storage_writer=checkpoint_util._create_streaming_writer(str(stage / "model")),
        planner=checkpoint_util._ChunkedSavePlanner(),
        no_dist=True,
    )
    if copies:
        for module in dynamic:
            (stage / "dynamicemb" / module).mkdir(parents=True, exist_ok=True)
        for src, dst in copies:
            shutil.copyfile(src, dst)
            if not filecmp.cmp(src, dst, shallow=False):
                raise RuntimeError(f"Dynamic embedding copy mismatch: {src}")
    meta = dict(
        load_model=bool(inputs),
        load_optim=False,
        dynamicemb_load_optim=False,
        dynamicemb_load_table_names=dynamic,
    )
    (stage / checkpoint_util.CKPT_META_FILENAME).write_text(json.dumps(meta, indent=2))


def convert(
    base_config: Path,
    hstu_config: Path,
    source: Path,
    output: Path,
    rules: Optional[Dict[str, Any]] = None,
    audit: bool = False,
) -> Dict[str, Any]:
    """Publish a partial warm start or a metadata-only coverage report.

    Args:
        base_config: Pipeline config used to produce the source checkpoint.
        hstu_config: Pipeline config for the destination model.
        source: A completed TZRec checkpoint directory.
        output: New local or mounted directory outside the source.
        rules: Optional target-to-source table and dense mappings and fresh tables.
        audit: Only check layouts and write coverage.json.

    Returns:
        Coverage details, including rejected matches in audit mode.
    """
    rules = rules or {}
    output = output.resolve()
    if output.exists() or source.resolve() in output.parents:
        raise ValueError("Choose a new destination outside the source checkpoint")
    src, base_state = _inventory(base_config)
    dst, target_state = _inventory(hstu_config)
    matched, fresh, blocked = _match_tables(src, dst, rules)
    metadata = (
        dcp.FileSystemReader(source / "model").read_metadata().state_dict_metadata
    )
    dynamic = {t.module: [] for t in dst.values() if t.dynamic is not None}
    tables: Dict[str, Any] = {}
    copies = []
    transfers = {}
    for name, old in matched.items():
        t, s = dst[name], src[old]
        row = dict(
            source=s.key,
            target=t.key,
            source_name=s.name,
            target_name=t.name,
            dim=t.shape[1],
            dynamic=t.dynamic is not None,
        )
        if t.dynamic is not None:
            files, n, c = _dynamic_files(source, s)
            row.update(
                source_module=s.module, target_module=t.module, rows=n, counters=c
            )
            dynamic[t.module].append(t.name)
            for file in files:
                new_name = t.name + file.name[len(s.name) :]
                copies.append((file, Path("dynamicemb") / t.module / new_name))
        else:
            info = metadata.get(s.key)
            if (
                not isinstance(info, dcp.TensorStorageMetadata)
                or tuple(info.size) != t.shape
                or info.properties.dtype != t.dtype
            ):
                raise ValueError(f"Base config and checkpoint disagree: {s.key}")
            row.update(rows=t.shape[0])
            transfers[t.key] = s.key
        tables[name] = row
    dense = rules.get("dense", {})
    for new, old in dense.items():
        if (
            old not in base_state
            or new not in target_state
            or ".embedding_group." in old
            or ".embedding_group." in new
        ):
            raise ValueError(f"Expected full dense parameter names: {old} -> {new}")
        a, b = base_state[old], target_state[new]
        info = metadata.get(old)
        if (
            not isinstance(info, dcp.TensorStorageMetadata)
            or a.shape != b.shape
            or a.dtype != b.dtype
            or info.size != a.shape
            or info.properties.dtype != a.dtype
        ):
            raise ValueError(f"Dense mapping mismatch: {old} -> {new}")
        transfers[new] = old
    dynamic_rows = [v for v in tables.values() if v["dynamic"]]
    ready = not blocked and bool(matched or dense)
    report = dict(
        source_tables=len(src),
        target_tables=len(dst),
        matched=len(matched),
        table_coverage=len(matched) / len(dst) if dst else 0,
        tables=tables,
        fresh=fresh,
        blocked=blocked,
        unused_source=sorted(set(src) - set(matched.values())),
        dense=dense,
        dense_elements=sum(target_state[k].numel() for k in dense),
        target_dense_states=len(target_state),
        fresh_dense=sorted(target_state.keys() - dense.keys()),
        target_static_elements=sum(
            t.shape[0] * t.shape[1] for t in dst.values() if t.dynamic is None
        ),
        matched_static_elements=sum(
            v["rows"] * v["dim"] for v in tables.values() if not v["dynamic"]
        ),
        target_dynamic=sum(t.dynamic is not None for t in dst.values()),
        matched_dynamic=len(dynamic_rows),
        source_dynamic_tables_used=len({v["source"] for v in dynamic_rows}),
        inherited_embedding_elements=sum(v["rows"] * v["dim"] for v in tables.values()),
        dynamic_rows=sum(v["rows"] for v in dynamic_rows),
        counter_rows=sum(v["counters"] for v in dynamic_rows),
        audit_only=audit,
        ready=ready,
    )
    if not audit and not ready:
        raise ValueError(f"Empty or incompatible transfer. Review --audit: {blocked}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "seed"
        stage.mkdir()
        if not audit:
            _write_seed(
                source,
                stage,
                transfers,
                metadata,
                dynamic,
                [(a, stage / b) for a, b in copies],
            )
        (stage / "coverage.json").write_text(json.dumps(report, indent=2))
        if not audit:
            (stage / checkpoint_util.CKPT_SUCCESS_FILENAME).touch()
        stage.rename(output)
    return report


def main() -> None:
    """Audit mappings or write a fine-tune checkpoint for a new model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--hstu-config", type=Path, required=True)
    parser.add_argument(
        "--source", type=Path, required=True, help="Source checkpoint directory"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument(
        "--mapping", type=Path, help="JSON target-to-source mapping rules"
    )
    parser.add_argument("--audit", action="store_true", help="Only write coverage.json")
    args = parser.parse_args()
    rules = json.loads(args.mapping.read_text()) if args.mapping else {}
    report = convert(
        args.base_config, args.hstu_config, args.source, args.output, rules, args.audit
    )
    logger.info(
        "Matched %d/%d tables, including %d/%d dynamic tables. "
        "Ready: %s. See %s/coverage.json",
        report["matched"],
        report["target_tables"],
        report["matched_dynamic"],
        report["target_dynamic"],
        report["ready"],
        args.output,
    )


if __name__ == "__main__":
    main()
