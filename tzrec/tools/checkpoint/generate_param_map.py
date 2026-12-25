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

"""Generate a parameter map and check checkpoint coverage for a target model."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import torch
from google.protobuf.message import Message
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
class _EmbeddingTable:
    """A physical table, independent of the collection used to pool its rows."""

    name: str
    key: str
    module: str
    feature_identities: FrozenSet[Tuple[str, str]]
    id_encodings: FrozenSet[Tuple[Any, ...]]
    shape: Tuple[int, int]
    dtype: torch.dtype
    dynamicemb_config: Optional[DynamicEmbedding]

    def get_incompatibilities(self, other: "_EmbeddingTable") -> List[str]:
        """Return incompatibilities that a table alias cannot override."""
        mismatches = []
        if self.id_encodings != other.id_encodings:
            mismatches.append("id_encodings")
        config, other_config = self.dynamicemb_config, other.dynamicemb_config
        if config is not None and other_config is not None:
            if self.shape[1] != other.shape[1]:
                mismatches.append("embedding_dim")
            if config.score_strategy != other_config.score_strategy:
                mismatches.append("score_strategy")
        elif config is not None or other_config is not None:
            mismatches.append("dynamic")
        else:
            if self.shape != other.shape:
                mismatches.append("shape")
            if self.dtype != other.dtype:
                mismatches.append("dtype")
        return mismatches


_ID_ENCODING_FIELDS = {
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


def _get_id_encoding_signature(config: Message) -> Tuple[Any, ...]:
    """Return the feature type and explicitly configured ID assignment fields."""
    signature: List[Any] = [config.DESCRIPTOR.name]
    for field, value in config.ListFields():
        if field.name not in _ID_ENCODING_FIELDS:
            continue
        if field.name == "vocab_dict":
            value = frozenset(value.items())
        elif field.name in ("vocab_list", "boundaries"):
            value = tuple(value)
        signature.append((field.name, value))
    return tuple(signature)


def _collect_tables_and_state(
    config_path: Path, *, is_source: bool = False
) -> Tuple[Dict[str, _EmbeddingTable], Dict[str, torch.Tensor]]:
    """Collect physical embedding tables and the remaining model state."""
    cfg = config_util.load_pipeline_config(str(config_path))
    data = cfg.data_config
    features = _create_features(list(cfg.feature_configs), data)
    feature_configs = {feature.name: feature.config for feature in features}
    if is_source:
        # Only the dump determines source DynamicEmb precision, including BF16.
        for config in feature_configs.values():
            if hasattr(config, "dynamicemb") and config.HasField("dynamicemb"):
                config.ClearField("data_type")
    model = _create_model(
        cfg.model_config,
        features,
        list(data.label_fields),
        sample_weights=list(data.sample_weight_fields),
    )
    state = {f"model.{key}": tensor for key, tensor in model.state_dict().items()}
    tables = []
    for module_path, collection in model.named_modules():
        if isinstance(collection, EmbeddingBagCollection):
            configs, weights = collection.embedding_bag_configs(), "embedding_bags"
        elif isinstance(collection, EmbeddingCollection):
            configs, weights = collection.embedding_configs(), "embeddings"
        else:
            continue
        for table in configs:
            key = f"model.{module_path}.{weights}.{table.name}.weight"
            if (
                ".mc_ebc." in key
                or ".mc_ec_dict." in key
                or any(c in table.name for c in "/*?[]")
            ):
                raise ValueError(f"Unsupported collection or table name: {key}")
            inputs = [feature_configs[name] for name in table.feature_names]
            use_dynamicemb = getattr(table, "use_dynamicemb", False)
            # DynamicEmbDump starts at "model" above TrainWrapper.model.
            tables.append(
                _EmbeddingTable(
                    name=table.name,
                    key=key,
                    module=f"model.model.{module_path}",
                    feature_identities=frozenset(
                        (config.feature_name, getattr(config, "expression", ""))
                        for config in inputs
                    ),
                    id_encodings=frozenset(
                        _get_id_encoding_signature(config) for config in inputs
                    ),
                    shape=(table.num_embeddings, table.embedding_dim),
                    dtype=state.pop(key).dtype,
                    dynamicemb_config=inputs[0].dynamicemb if use_dynamicemb else None,
                )
            )
    name_counts = Counter(table.name for table in tables)
    tables_by_name = {
        table.name if name_counts[table.name] == 1 else table.key: table
        for table in tables
    }
    return tables_by_name, state


def _match_tables(
    src_tables: Dict[str, _EmbeddingTable],
    dst_tables: Dict[str, _EmbeddingTable],
    table_mapping: Dict[str, str],
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Any]]:
    """Match by explicit alias, physical name, then unique feature identity."""
    unknown_targets = table_mapping.keys() - dst_tables.keys()
    unknown_sources = set(table_mapping.values()) - src_tables.keys()
    if unknown_targets or unknown_sources:
        raise ValueError(f"Unknown mapping keys: {unknown_targets}, {unknown_sources}")

    matched_tables, unmatched_tables, conflicts = {}, {}, {}
    for dst_name, dst_table in dst_tables.items():
        if dst_name in table_mapping:
            candidates = [table_mapping[dst_name]]
        else:
            candidates = [
                name
                for name, table in src_tables.items()
                if table.name == dst_table.name
            ]
            if not candidates:
                candidates = [
                    name
                    for name, table in src_tables.items()
                    if dst_table.feature_identities == table.feature_identities
                    and not table.name.endswith("_wide")
                ]
        if not candidates:
            unmatched_tables[dst_name] = "new table"
            continue
        valid = []
        incompatible = {}
        for src_name in candidates:
            src_table = src_tables[src_name]
            mismatches = dst_table.get_incompatibilities(src_table)
            if (
                dst_name not in table_mapping
                and dst_table.feature_identities != src_table.feature_identities
            ):
                mismatches.append("feature identity")
            if mismatches:
                incompatible[src_name] = mismatches
            else:
                valid.append(src_name)
        if len(valid) != 1:
            conflicts[dst_name] = {"ambiguous": valid, "incompatible": incompatible}
        else:
            matched_tables[dst_name] = valid[0]
    return matched_tables, unmatched_tables, conflicts


def _validate_dynamicemb_shards(
    source_checkpoint_path: Path,
    src_table: _EmbeddingTable,
    dst_table: _EmbeddingTable,
) -> Optional[Tuple[int, int]]:
    """Count restorable rows and counters, or return None for a missing table."""
    src_config = src_table.dynamicemb_config
    dst_config = dst_table.dynamicemb_config
    assert src_config is not None and dst_config is not None
    prefix = source_checkpoint_path / "dynamicemb" / src_table.module / src_table.name
    meta_path = Path(f"{prefix}_opt_args.json")
    if not meta_path.exists() and not any(
        next(prefix.parent.glob(f"{src_table.name}_{kind}_*.rank_*"), None)
        for kind in ("emb", "counter")
    ):
        return None
    meta = json.loads(meta_path.read_text())
    num_shards = meta["num_shards"]
    dtype = meta["embedding_dtype"]
    element_size = {"float32": 4, "float16": 2, "bfloat16": 2}.get(dtype)
    if (
        not element_size
        or num_shards < 1
        or meta["embedding_dim"] != dst_table.shape[1]
    ):
        raise ValueError(f"Unexpected dynamic embedding layout: {src_table.key}")
    if dst_table.dtype == torch.float16 and dtype != "float16":
        logger.warning(
            "Converting %s to float16 for %s may lose precision", dtype, dst_table.key
        )

    has_src_counter = src_config.HasField("frequency_admission_strategy")
    rows = counters = 0
    for rank in range(num_shards):
        suffix = f".rank_{rank}.world_size_{num_shards}"
        for kind, widths in [
            (
                "emb",
                {"keys": 8, "values": element_size * dst_table.shape[1], "scores": 8},
            ),
            ("counter", {"keys": 8, "frequencies": 8}),
        ]:
            parts = [Path(f"{prefix}_{kind}_{field}{suffix}") for field in widths]
            if kind == "counter" and not has_src_counter:
                if any(p.exists() for p in parts):
                    raise ValueError(f"Unexpected admission counter: {src_table.key}")
                continue
            sizes = [p.stat().st_size for p in parts]
            shard_rows = sizes[0] // 8
            if sizes != [shard_rows * stride for stride in widths.values()]:
                raise ValueError(
                    f"Invalid dynamic embedding shard: {prefix}_{kind}{suffix}"
                )
            if kind == "emb":
                rows += shard_rows
            elif dst_config.HasField("frequency_admission_strategy"):
                counters += shard_rows
    counter_capacity = (
        dst_config.frequency_admission_strategy.counter_capacity
        or dst_config.max_capacity
    )
    if rows > dst_config.max_capacity or counters > counter_capacity:
        raise ValueError(f"Insufficient dynamic embedding capacity: {dst_table.key}")
    return rows, counters


def generate_param_map(
    source_config_path: Path,
    target_config_path: Path,
    source_checkpoint_path: Path,
    output_dir: Path,
    table_mapping: Optional[Dict[str, str]] = None,
    audit: bool = False,
) -> Dict[str, Any]:
    """Inspect source metadata and generate a target-to-source parameter map.

    Args:
        source_config_path: Pipeline config used to produce the source checkpoint.
        target_config_path: Pipeline config for the destination model.
        source_checkpoint_path: A completed TZRec checkpoint directory.
        output_dir: New directory outside the source checkpoint.
        table_mapping: Optional mapping from target to source embedding table names.
        audit: Only check layouts and write coverage.json.

    Returns:
        Coverage details, including rejected matches in audit mode.
    """
    output_dir = output_dir.resolve()
    if output_dir.exists() or source_checkpoint_path.resolve() in output_dir.parents:
        raise ValueError("Choose a new destination outside the source checkpoint")
    src_tables, src_state = _collect_tables_and_state(
        source_config_path, is_source=True
    )
    dst_tables, dst_state = _collect_tables_and_state(target_config_path)
    matched_tables, unmatched_tables, conflicts = _match_tables(
        src_tables, dst_tables, table_mapping or {}
    )
    meta_path = source_checkpoint_path / checkpoint_util.CKPT_META_FILENAME
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    allowed_tables = meta.get("dynamicemb_load_table_names") or {}
    metadata = (
        dcp.FileSystemReader(source_checkpoint_path / "model")
        .read_metadata()
        .state_dict_metadata
        if meta.get("load_model", True)
        else {}
    )
    tables: Dict[str, Any] = {}
    param_mapping = {}
    for dst_name in unmatched_tables:
        logger.warning(
            "Skip restore state [%s]: source not found", dst_tables[dst_name].key
        )
    for dst_name, src_name in matched_tables.items():
        dst_table, src_table = dst_tables[dst_name], src_tables[src_name]
        row = dict(
            source=src_table.key,
            target=dst_table.key,
            source_name=src_table.name,
            target_name=dst_table.name,
            dim=dst_table.shape[1],
            dynamic=dst_table.dynamicemb_config is not None,
        )
        if dst_table.key != src_table.key:
            param_mapping[dst_table.key] = src_table.key
        if dst_table.dynamicemb_config is not None:
            row_counts = (
                _validate_dynamicemb_shards(
                    source_checkpoint_path, src_table, dst_table
                )
                if src_table.module not in allowed_tables
                or src_table.name in allowed_tables[src_table.module]
                else None
            )
            if row_counts is not None:
                row.update(
                    source_module=src_table.module,
                    target_module=dst_table.module,
                    rows=row_counts[0],
                    counters=row_counts[1],
                )
        elif src_table.key in metadata:
            info = metadata[src_table.key]
            if (
                not isinstance(info, dcp.TensorStorageMetadata)
                or tuple(info.size) != dst_table.shape
                or info.properties.dtype != dst_table.dtype
            ):
                raise ValueError(
                    f"Source config and checkpoint disagree: {src_table.key}"
                )
            row.update(rows=dst_table.shape[0])
        if "rows" not in row:
            logger.warning(
                "Skip restore state [%s]: source [%s] not found",
                dst_table.key,
                src_table.key,
            )
            unmatched_tables[dst_name] = f"missing source: {src_table.key}"
            continue
        tables[dst_name] = row

    dense, blocked_dense = {}, {}
    for key, target in dst_state.items():
        if key not in metadata:
            logger.warning("Skip restore state [%s]: source not found", key)
            continue
        info = metadata[key]
        if key not in src_state or not isinstance(info, dcp.TensorStorageMetadata):
            blocked_dense[key] = "Expected a tensor in source config and checkpoint"
            continue
        source = src_state[key]
        if not (
            source.shape == info.size == target.shape
            and source.dtype == info.properties.dtype == target.dtype
        ):
            blocked_dense[key] = (
                f"source {list(source.shape)} {source.dtype}, "
                f"checkpoint {list(info.size)} {info.properties.dtype}, "
                f"target {list(target.shape)} {target.dtype}"
            )
            continue
        dense[key] = key
    if not audit and (conflicts or blocked_dense):
        raise ValueError(
            f"Incompatible transfer. Review --audit: tables={conflicts}, "
            f"dense={blocked_dense}"
        )
    dynamic_tables = [row for row in tables.values() if row["dynamic"]]
    report = dict(
        source_tables=len(src_tables),
        target_tables=len(dst_tables),
        matched=len(tables),
        table_coverage=len(tables) / len(dst_tables) if dst_tables else 0,
        tables=tables,
        fresh=unmatched_tables,
        blocked=conflicts,
        unused_source=sorted(
            set(src_tables) - {matched_tables[name] for name in tables}
        ),
        dense=dense,
        dense_elements=sum(dst_state[key].numel() for key in dense),
        target_dense_states=len(dst_state),
        fresh_dense=sorted(dst_state.keys() - metadata.keys()),
        blocked_dense=blocked_dense,
        target_static_elements=sum(
            table.shape[0] * table.shape[1]
            for table in dst_tables.values()
            if table.dynamicemb_config is None
        ),
        matched_static_elements=sum(
            row["rows"] * row["dim"] for row in tables.values() if not row["dynamic"]
        ),
        target_dynamic=sum(
            table.dynamicemb_config is not None for table in dst_tables.values()
        ),
        matched_dynamic=len(dynamic_tables),
        source_dynamic_tables_used=len({row["source"] for row in dynamic_tables}),
        inherited_embedding_elements=sum(
            row["rows"] * row["dim"] for row in tables.values()
        ),
        dynamic_rows=sum(row["rows"] for row in dynamic_tables),
        counter_rows=sum(row["counters"] for row in dynamic_tables),
        audit_only=audit,
        ready=not conflicts and not blocked_dense and bool(tables or dense),
    )
    if any(
        any(c.isspace() for c in key)
        for key in (*param_mapping, *param_mapping.values())
    ):
        raise ValueError("Parameter names in the map cannot contain whitespace")
    output_dir.mkdir(parents=True)
    (output_dir / "coverage.json").write_text(json.dumps(report, indent=2))
    if not audit:
        (output_dir / "param_map.txt").write_text(
            "".join(f"{key} {param_mapping[key]}\n" for key in sorted(param_mapping))
        )
    return report


def main() -> None:
    """Audit coverage or write param_map.txt alongside coverage.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_config_path", type=Path, required=True)
    parser.add_argument("--target_config_path", type=Path, required=True)
    parser.add_argument(
        "--source_checkpoint_path",
        type=Path,
        required=True,
        help="Source checkpoint directory (model.ckpt-N)",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="New directory for coverage.json and param_map.txt",
    )
    parser.add_argument(
        "--table_mapping_path",
        type=Path,
        help="JSON file with target-to-source embedding table mappings under 'tables'",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Report table and dense conflicts in coverage.json without writing a map",
    )
    args = parser.parse_args()
    rules = (
        json.loads(args.table_mapping_path.read_text())
        if args.table_mapping_path
        else {}
    )
    if set(rules) - {"tables"}:
        raise ValueError("Only 'tables' mappings are supported")
    report = generate_param_map(
        source_config_path=args.source_config_path,
        target_config_path=args.target_config_path,
        source_checkpoint_path=args.source_checkpoint_path,
        output_dir=args.output_dir,
        table_mapping=rules.get("tables"),
        audit=args.audit,
    )
    logger.info(
        "Matched %d/%d tables, including %d/%d dynamic tables. "
        "Ready: %s. See %s/coverage.json",
        report["matched"],
        report["target_tables"],
        report["matched_dynamic"],
        report["target_dynamic"],
        report["ready"],
        args.output_dir,
    )


if __name__ == "__main__":
    main()
