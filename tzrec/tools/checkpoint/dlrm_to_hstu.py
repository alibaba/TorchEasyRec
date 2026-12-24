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

"""Generate a parameter map and check DlrmHSTU warm-start coverage."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import torch
from google.protobuf.json_format import MessageToDict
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
    id_encodings: FrozenSet[str]
    shape: Tuple[int, int]
    dtype: torch.dtype
    dynamic: Optional[DynamicEmbedding]

    def differences(self, other: "_Table") -> List[str]:
        """Return incompatibilities that a table alias cannot override."""
        diff = []
        if self.id_encodings != other.id_encodings:
            diff.append("id_encodings")
        if self.dynamic is not None and other.dynamic is not None:
            if self.shape[1] != other.shape[1]:
                diff.append("embedding_dim")
            if self.dynamic.score_strategy != other.dynamic.score_strategy:
                diff.append("score_strategy")
        elif self.dynamic is not None or other.dynamic is not None:
            diff.append("dynamic")
        else:
            if self.shape != other.shape:
                diff.append("shape")
            if self.dtype != other.dtype:
                diff.append("dtype")
        return diff


def _id_encoding(config: Any) -> str:
    """Compare ID assignment even when the table and feature names change."""
    fields = {
        "hash_bucket_size",
        "num_buckets",
        "vocab_list",
        "vocab_dict",
        "vocab_file",
        "asset_dir",
        "default_bucketize_value",
        "default_value",
        "boundaries",
        "normalizer",
        "fg_value_type",
    }
    values = MessageToDict(config, preserving_proto_field_name=True)
    encoding = {k: values[k] for k in fields & values.keys()}
    return json.dumps([config.DESCRIPTOR.name, encoding], sort_keys=True)


def _inventory(
    path: Path, *, source: bool = False
) -> Tuple[Dict[str, _Table], Dict[str, torch.Tensor]]:
    """Build the actual collections so wide, shared and suffixed names survive."""
    cfg = config_util.load_pipeline_config(str(path))
    data = cfg.data_config
    features = _create_features(list(cfg.feature_configs), data)
    by_name = {f.name: f.config for f in features}
    if source:
        # Only the dump determines source DynamicEmb precision, including BF16.
        for config in by_name.values():
            if hasattr(config, "dynamicemb") and config.HasField("dynamicemb"):
                config.ClearField("data_type")
    model = _create_model(
        cfg.model_config,
        features,
        list(data.label_fields),
        sample_weights=list(data.sample_weight_fields),
    )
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
            dynamic = getattr(table, "use_dynamicemb", False)
            # DynamicEmbDump starts at "model" above TrainWrapper.model.
            tables.append(
                _Table(
                    name=table.name,
                    key=key,
                    module=f"model.model.{path_name}",
                    fields=frozenset(
                        (c.feature_name, getattr(c, "expression", "")) for c in inputs
                    ),
                    id_encodings=frozenset(_id_encoding(c) for c in inputs),
                    shape=(table.num_embeddings, table.embedding_dim),
                    dtype=state.pop(key).dtype,
                    dynamic=inputs[0].dynamicemb if dynamic else None,
                )
            )
    counts = Counter(t.name for t in tables)
    return {t.name if counts[t.name] == 1 else t.key: t for t in tables}, state


def _match_tables(
    src: Dict[str, _Table], dst: Dict[str, _Table], rules: Dict[str, Any]
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Any]]:
    """Match by explicit alias, physical name, then unique feature identity."""
    aliases = rules.get("tables", {})
    if set(rules) - {"tables", "dense"}:
        raise ValueError("Only tables and dense mappings are supported")
    unknown = aliases.keys() - dst.keys()
    if unknown or set(aliases.values()) - src.keys():
        raise ValueError(
            f"Unknown mapping keys: {unknown}, {set(aliases.values()) - src.keys()}"
        )
    matched, skipped, blocked = {}, {}, {}
    for name, target in dst.items():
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


def _dynamic_rows(
    source: Path, table: _Table, target: _Table
) -> Optional[Tuple[int, int]]:
    """Validate the source shards and count rows the target will restore."""
    assert table.dynamic is not None and target.dynamic is not None
    prefix = source / "dynamicemb" / table.module / table.name
    meta_path = Path(f"{prefix}_opt_args.json")
    if not meta_path.exists() and not any(
        next(prefix.parent.glob(f"{table.name}_{kind}_*.rank_*"), None)
        for kind in ("emb", "counter")
    ):
        return None
    meta = json.loads(meta_path.read_text())
    count = meta["num_shards"]
    dtype = meta["embedding_dtype"]
    width = {"float32": 4, "float16": 2, "bfloat16": 2}.get(dtype)
    if not width or count < 1 or meta["embedding_dim"] != target.shape[1]:
        raise ValueError(f"Unexpected dynamic embedding layout: {table.key}")
    if target.dtype == torch.float16 and dtype != "float16":
        logger.warning(
            "Converting %s to float16 for %s may lose precision", dtype, target.key
        )

    has_counter = table.dynamic.HasField("frequency_admission_strategy")
    policy = target.dynamic
    rows = counters = 0
    for rank in range(count):
        suffix = f".rank_{rank}.world_size_{count}"
        for kind, widths in [
            ("emb", {"keys": 8, "values": width * target.shape[1], "scores": 8}),
            ("counter", {"keys": 8, "frequencies": 8}),
        ]:
            parts = [Path(f"{prefix}_{kind}_{field}{suffix}") for field in widths]
            if kind == "counter" and not has_counter:
                if any(p.exists() for p in parts):
                    raise ValueError(f"Unexpected admission counter: {table.key}")
                continue
            sizes = [p.stat().st_size for p in parts]
            n = sizes[0] // 8
            if sizes != [n * stride for stride in widths.values()]:
                raise ValueError(
                    f"Invalid dynamic embedding shard: {prefix}_{kind}{suffix}"
                )
            if kind == "emb":
                rows += n
            elif policy.HasField("frequency_admission_strategy"):
                counters += n
    capacity = (
        policy.frequency_admission_strategy.counter_capacity or policy.max_capacity
    )
    if rows > policy.max_capacity or counters > capacity:
        raise ValueError(f"Insufficient dynamic embedding capacity: {target.key}")
    return rows, counters


def generate_mapping(
    base_config: Path,
    hstu_config: Path,
    source: Path,
    output: Path,
    rules: Optional[Dict[str, Any]] = None,
    audit: bool = False,
) -> Dict[str, Any]:
    """Inspect source metadata and generate a target-to-source parameter map.

    Args:
        base_config: Pipeline config used to produce the source checkpoint.
        hstu_config: Pipeline config for the destination model.
        source: A completed TZRec checkpoint directory.
        output: New local or mounted directory outside the source.
        rules: Optional target-to-source table and dense mappings.
        audit: Only check layouts and write coverage.json.

    Returns:
        Coverage details, including rejected matches in audit mode.
    """
    rules = rules or {}
    output = output.resolve()
    if output.exists() or source.resolve() in output.parents:
        raise ValueError("Choose a new destination outside the source checkpoint")
    src, base_state = _inventory(base_config, source=True)
    dst, target_state = _inventory(hstu_config)
    matched, fresh, blocked = _match_tables(src, dst, rules)
    meta_path = source / checkpoint_util.CKPT_META_FILENAME
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    allowed = meta.get("dynamicemb_load_table_names") or {}
    metadata = (
        dcp.FileSystemReader(source / "model").read_metadata().state_dict_metadata
        if meta.get("load_model", True)
        else {}
    )
    tables: Dict[str, Any] = {}
    transfers = {}
    for name in fresh:
        logger.warning("Skip restore state [%s]: source not found", dst[name].key)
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
        if t.key != s.key:
            transfers[t.key] = s.key
        if t.dynamic is not None:
            rows = (
                _dynamic_rows(source, s, t)
                if s.module not in allowed or s.name in allowed[s.module]
                else None
            )
            if rows is not None:
                row.update(
                    source_module=s.module,
                    target_module=t.module,
                    rows=rows[0],
                    counters=rows[1],
                )
        elif s.key in metadata:
            info = metadata[s.key]
            if (
                not isinstance(info, dcp.TensorStorageMetadata)
                or tuple(info.size) != t.shape
                or info.properties.dtype != t.dtype
            ):
                raise ValueError(f"Base config and checkpoint disagree: {s.key}")
            row.update(rows=t.shape[0])
        if "rows" not in row:
            logger.warning(
                "Skip restore state [%s]: source [%s] not found", t.key, s.key
            )
            fresh[name] = f"missing source: {s.key}"
            continue
        tables[name] = row

    aliases = rules.get("dense", {})
    for new, old in aliases.items():
        if (
            new not in target_state
            or ".embedding_group." in old
            or ".embedding_group." in new
        ):
            raise ValueError(f"Expected full dense parameter names: {old} -> {new}")
        if new != old:
            transfers[new] = old

    dense = {}
    for new, target in target_state.items():
        old = aliases.get(new, new)
        if old not in metadata:
            logger.warning("Skip restore state [%s]: source [%s] not found", new, old)
            continue
        info = metadata[old]
        if (
            old not in base_state
            or not isinstance(info, dcp.TensorStorageMetadata)
            or base_state[old].shape != target.shape
            or base_state[old].dtype != target.dtype
            or info.size != target.shape
            or info.properties.dtype != target.dtype
        ):
            raise ValueError(f"Dense mapping mismatch: {old} -> {new}")
        dense[new] = old
    dynamic_rows = [v for v in tables.values() if v["dynamic"]]
    ready = not blocked and bool(tables or dense)
    report = dict(
        source_tables=len(src),
        target_tables=len(dst),
        matched=len(tables),
        table_coverage=len(tables) / len(dst) if dst else 0,
        tables=tables,
        fresh=fresh,
        blocked=blocked,
        unused_source=sorted(set(src) - {matched[name] for name in tables}),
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
    if any(any(c.isspace() for c in k) for k in (*transfers, *transfers.values())):
        raise ValueError("Parameter names in the map cannot contain whitespace")
    if not audit and blocked:
        raise ValueError(f"Incompatible transfer. Review --audit: {blocked}")
    output.mkdir(parents=True)
    (output / "coverage.json").write_text(json.dumps(report, indent=2))
    if not audit:
        (output / "param_map.txt").write_text(
            "".join(f"{key} {transfers[key]}\n" for key in sorted(transfers))
        )
    return report


def main() -> None:
    """Audit coverage or write param_map.txt alongside coverage.json."""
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
    report = generate_mapping(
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
