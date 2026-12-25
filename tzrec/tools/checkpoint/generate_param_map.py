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
from tzrec.modules.embedding import build_embedding_bag_configs
from tzrec.protos import model_pb2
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
    is_wide: bool

    def get_incompatibilities(self, other: "_EmbeddingTable") -> List[str]:
        """Return differences that prevent automatic table reuse."""
        mismatches = []
        if self.is_wide != other.is_wide:
            mismatches.append("wide group")
        if self.feature_identities != other.feature_identities:
            mismatches.append("feature identity")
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
) -> Tuple[List[_EmbeddingTable], Dict[str, torch.Tensor]]:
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
    wide_groups = [
        group
        for group in cfg.model_config.feature_groups
        if group.group_type == model_pb2.WIDE
    ]
    wide_names = set()
    if wide_groups:
        wide = build_embedding_bag_configs(features, wide_groups)
        wide_names = set(wide.ebc) | set(wide.ebc_user)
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
                    is_wide=isinstance(collection, EmbeddingBagCollection)
                    and table.name in wide_names,
                )
            )
    return tables, state


def _match_tables(
    src_tables: List[_EmbeddingTable], dst_tables: List[_EmbeddingTable]
) -> Tuple[List[Tuple[_EmbeddingTable, _EmbeddingTable]], Dict[str, str]]:
    """Match by physical name first, then by feature identity if the name changed."""
    matches = []
    conflicts = {}
    for dst in dst_tables:
        candidates = [src for src in src_tables if src.name == dst.name]
        # Wide weights are linear coefficients, even when their dimensions match.
        if not candidates and not dst.is_wide:
            candidates = [
                src
                for src in src_tables
                if not src.is_wide and src.feature_identities == dst.feature_identities
            ]
        if not candidates:
            logger.warning("Unmatched embedding table: %s", dst.key)
            continue
        mismatches = {src.key: dst.get_incompatibilities(src) for src in candidates}
        valid = [src for src in candidates if not mismatches[src.key]]
        if len(valid) == 1:
            matches.append((dst, valid[0]))
        elif valid:
            logger.warning(
                "Ambiguous source for %s, skipping automatic mapping. Candidates: %s",
                dst.key,
                ", ".join(src.key for src in valid),
            )
        else:
            conflicts[dst.key] = ", ".join(
                f"{key} ({', '.join(fields)})" for key, fields in mismatches.items()
            )
    return matches, conflicts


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
    missing = {"num_shards", "embedding_dim", "embedding_dtype"} - meta.keys()
    if missing:
        raise ValueError(
            f"Unsupported DynamicEmb checkpoint: {meta_path} is missing "
            f"{', '.join(sorted(missing))}. Use a complete training checkpoint."
        )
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
    output_path: Path,
) -> None:
    """Log checkpoint matches and write a target-to-source parameter map.

    Args:
        source_config_path: Pipeline config used to produce the source checkpoint.
        target_config_path: Pipeline config for the destination model.
        source_checkpoint_path: A completed TZRec checkpoint directory.
        output_path: New mapping file outside the source checkpoint.
    """
    if (
        output_path.exists()
        or source_checkpoint_path.resolve() in output_path.resolve().parents
    ):
        raise ValueError("Choose a new file outside the source checkpoint")
    src_tables, src_state = _collect_tables_and_state(
        source_config_path, is_source=True
    )
    dst_tables, dst_state = _collect_tables_and_state(target_config_path)
    matches, conflicts = _match_tables(src_tables, dst_tables)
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
    param_map = {}
    matched = matched_dynamic = matched_dense = 0
    for dst, src in matches:
        if dst.dynamicemb_config is not None:
            allowed = allowed_tables.get(src.module)
            counts = (
                _validate_dynamicemb_shards(source_checkpoint_path, src, dst)
                if allowed is None or src.name in allowed
                else None
            )
            if counts is None:
                logger.warning("No DynamicEmb data for %s from %s", dst.key, src.key)
                continue
            matched_dynamic += 1
            logger.info("DynamicEmb %s: %d rows, %d counters", dst.key, *counts)
        else:
            info = metadata.get(src.key)
            if info is None:
                logger.warning("No checkpoint data for %s from %s", dst.key, src.key)
                continue
            if (
                not isinstance(info, dcp.TensorStorageMetadata)
                or tuple(info.size) != dst.shape
                or info.properties.dtype != dst.dtype
            ):
                raise ValueError(f"Source config and checkpoint disagree: {src.key}")
        matched += 1
        if dst.key != src.key:
            param_map[dst.key] = src.key
            logger.info("Map embedding table: %s <- %s", dst.key, src.key)
    for key, target in dst_state.items():
        if key not in metadata:
            logger.warning("Unmatched dense state: %s", key)
            continue
        info = metadata[key]
        if key not in src_state or not isinstance(info, dcp.TensorStorageMetadata):
            conflicts[key] = "Expected a tensor in source config and checkpoint"
            continue
        source = src_state[key]
        if not (
            source.shape == info.size == target.shape
            and source.dtype == info.properties.dtype == target.dtype
        ):
            conflicts[key] = (
                f"source {list(source.shape)} {source.dtype}, "
                f"checkpoint {list(info.size)} {info.properties.dtype}, "
                f"target {list(target.shape)} {target.dtype}"
            )
            continue
        matched_dense += 1

    logger.info(
        "Matched %d/%d embedding tables (%d/%d dynamic) and %d/%d dense states. "
        "Parameter mappings: %d.",
        matched,
        len(dst_tables),
        matched_dynamic,
        sum(table.dynamicemb_config is not None for table in dst_tables),
        matched_dense,
        len(dst_state),
        len(param_map),
    )
    if conflicts:
        details = "\n".join(f"{key}: {reason}" for key, reason in conflicts.items())
        raise ValueError(f"Incompatible transfer:\n{details}")
    if any(any(c.isspace() for c in key) for key in (*param_map, *param_map.values())):
        raise ValueError("Parameter names in the map cannot contain whitespace")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as f:
        for target_key, source_key in sorted(param_map.items()):
            f.write(f"{target_key} {source_key}\n")
    logger.info("Parameter map saved to %s", output_path)


def main() -> None:
    """Check parameter matches and write the mapping file."""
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
        "--output_path",
        type=Path,
        required=True,
        help="New parameter map file outside the source checkpoint",
    )
    args = parser.parse_args()
    generate_param_map(
        source_config_path=args.source_config_path,
        target_config_path=args.target_config_path,
        source_checkpoint_path=args.source_checkpoint_path,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()
