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

import os
import threading
from contextlib import closing
from datetime import timedelta
from typing import Any, Dict, Generator, List, Optional, Tuple

import pyarrow as pa
import pyarrow.compute as pc
import torch
import torch.distributed as dist
from torch import Tensor

from tzrec.acc.utils import export_env_scope
from tzrec.calibration.artifact import (
    ARTIFACT_VERSION,
    json_text,
    parse_artifact,
    publish_json,
    read_text,
)
from tzrec.calibration.config import CalibrationTarget, parse_config
from tzrec.calibration.distributed import broadcast_from_rank_zero, sum_statistics
from tzrec.calibration.metrics import CalibrationMetrics
from tzrec.calibration.prediction_calibrator import PredictionCalibrator
from tzrec.datasets.dataset import create_reader
from tzrec.utils.dist_util import rank_errors
from tzrec.utils.logging_util import logger


def _numeric_column(
    column: pa.Array, name: str, *, probabilities: bool = False
) -> pa.Array:
    """Validate scalar data and widen half floats for Arrow compute kernels."""
    dtype = column.type
    is_float = pa.types.is_floating(dtype)
    if not (
        is_float
        or (
            not probabilities
            and (pa.types.is_integer(dtype) or pa.types.is_boolean(dtype))
        )
    ):
        raise ValueError(f"Calibration column {name!r} has invalid type {dtype}.")
    if dtype == pa.float16():
        column = pc.cast(column, pa.float32())
    if column.null_count or (is_float and not pc.all(pc.is_finite(column)).as_py()):
        raise ValueError(
            f"Calibration column {name!r} contains null or non-finite values."
        )
    return column


def _eligible_rows(
    batch: Dict[str, pa.Array], target: CalibrationTarget
) -> Tuple[Tensor, Tensor]:
    """Filter first, then validate eligible probabilities and binary labels."""
    p, y = batch[target.prediction_name], batch[target.label_name]
    if target.indicator is not None:
        mask = _numeric_column(batch[target.indicator], target.indicator)
        selected = (
            mask
            if pa.types.is_boolean(mask.type)
            else pc.greater(mask, pa.scalar(0, type=mask.type))
        )
        p, y = pc.filter(p, selected), pc.filter(y, selected)
    if not len(p):
        return torch.empty(0), torch.empty(0)

    p = _numeric_column(p, target.prediction_name, probabilities=True)
    y = _numeric_column(y, target.label_name)
    bounds = pc.min_max(p).as_py()
    if bounds["min"] < 0 or bounds["max"] > 1:
        raise ValueError(
            f"Probabilities in {target.prediction_name!r} must be in [0, 1]."
        )
    if (
        not pa.types.is_boolean(y.type)
        and not pc.all(pc.or_(pc.equal(y, 0), pc.equal(y, 1))).as_py()
    ):
        raise ValueError(f"Calibration labels in {target.label_name!r} must be 0 or 1.")
    return (
        torch.from_numpy(p.to_numpy(zero_copy_only=False).astype("float32")),
        torch.from_numpy(y.to_numpy(zero_copy_only=False).astype("float32")),
    )


def _batches(
    path: str,
    reader_type: Optional[str],
    batch_size: int,
    targets: List[CalibrationTarget],
    quota_name: Optional[str],
    rank: int,
    world_size: int,
) -> Generator[Dict[str, pa.Array], None, None]:
    """Read disjoint row ranges (or CSV files) with a single projection per input."""
    if path.startswith("kafka://"):
        raise ValueError("Calibration requires a finite Parquet, CSV or ODPS input.")
    if reader_type not in (None, "ParquetReader", "CsvReader", "OdpsReader"):
        raise ValueError(f"Unsupported calibration reader {reader_type!r}.")
    columns = sorted(
        {
            name
            for target in targets
            for name in (target.prediction_name, target.label_name, target.indicator)
            if name is not None
        }
    )
    options: Dict[str, Any] = {}
    if quota_name is not None:
        options["quota_name"] = quota_name
    if path.startswith("odps://") or reader_type == "OdpsReader":
        options["keep_alive_stop_event"] = threading.Event()
    reader = create_reader(path, batch_size, columns, reader_type, **options)
    try:
        missing = set(columns) - set(reader.schema.names)
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}.")
        yield from reader.to_batches(worker_id=rank, num_workers=world_size)
    finally:
        if "keep_alive_stop_event" in options:
            options["keep_alive_stop_event"].set()


@torch.no_grad()
def _evaluate_holdout(
    batches: Generator[Dict[str, pa.Array], None, None],
    targets: List[CalibrationTarget],
    calibrator: PredictionCalibrator,
) -> Dict[str, Any]:
    """Measure the original and calibrated outputs in each target's sample space."""
    metric_pairs = [(CalibrationMetrics(), CalibrationMetrics()) for _ in targets]
    with rank_errors("Scan calibration holdout"), closing(batches):
        for batch in batches:
            for target, binding, (raw, calibrated) in zip(
                targets, calibrator.calibrators, metric_pairs
            ):
                p, y = _eligible_rows(batch, target)
                if p.numel():
                    values = binding(p)
                    if (
                        values.shape != p.shape
                        or values.device != p.device
                        or values.dtype != torch.float32
                        or not torch.all((values >= 0) & (values <= 1))
                    ):
                        raise ValueError(
                            f"Invalid probabilities from {target.output_name!r}."
                        )
                    raw.update(p, y)
                    calibrated.update(values, y)

    results = []
    for target, (raw, calibrated) in zip(targets, metric_pairs):
        with rank_errors(f"Evaluate calibration target {target.output_name!r}"):
            baseline = raw.compute()
            results.append(
                {
                    "prediction_name": target.prediction_name,
                    "output_name": target.output_name,
                    "sample_count": baseline["sample_count"],
                    "raw": baseline,
                    "calibrated": calibrated.compute(),
                }
            )
    return {"version": ARTIFACT_VERSION, "evaluation": "holdout", "targets": results}


def run_calibration(
    input_path: str,
    calibration_config_path: str,
    output_path: str,
    *,
    reader_type: Optional[str] = None,
    batch_size: int = 65536,
    eval_input_path: Optional[str] = None,
    eval_reader_type: Optional[str] = None,
    metrics_output_path: Optional[str] = None,
    odps_data_quota_name: Optional[str] = None,
) -> None:
    """Fit probability transforms on CPU and optionally evaluate a separate input."""
    if (
        not input_path
        or not calibration_config_path
        or not output_path
        or batch_size < 1
    ):
        raise ValueError(
            "Calibration requires nonempty paths and a positive batch_size."
        )
    if eval_input_path is None and (eval_reader_type or metrics_output_path):
        raise ValueError("Evaluation options require eval_input_path.")
    if eval_input_path is not None:
        if not eval_input_path or eval_input_path == input_path:
            raise ValueError("eval_input_path must be an independent, nonempty input.")
        metrics_output_path = (
            metrics_output_path or os.path.splitext(output_path)[0] + "_metrics.json"
        )
        if os.path.abspath(metrics_output_path) == os.path.abspath(output_path):
            raise ValueError("Calibration and metrics output paths must be different.")

    own_group = not dist.is_initialized() and int(os.environ.get("WORLD_SIZE", 1)) > 1
    if own_group:
        dist.init_process_group(
            "gloo",
            timeout=timedelta(
                seconds=int(os.environ.get("PROCESS_GROUP_TIMEOUT_SECONDS", 1800))
            ),
        )
    try:
        world = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        with export_env_scope(rank=rank, world_size=world):
            content = ""
            with rank_errors("Read calibration config"):
                if rank == 0:
                    content = read_text(calibration_config_path)
            content = broadcast_from_rank_zero(content)
            with rank_errors("Parse calibration config"):
                targets = parse_config(content)

            counts = [0] * len(targets)
            with (
                rank_errors("Scan calibration input"),
                closing(
                    _batches(
                        input_path,
                        reader_type,
                        batch_size,
                        targets,
                        odps_data_quota_name,
                        rank,
                        world,
                    )
                ) as batches,
            ):
                for batch in batches:
                    for i, target in enumerate(targets):
                        p, y = _eligible_rows(batch, target)
                        if p.numel():
                            counts[i] += p.numel()
                            target.fitter.update(p, y)
            global_counts = sum_statistics(torch.tensor(counts, dtype=torch.int64))
            entries = []
            for target, count in zip(targets, global_counts.tolist()):
                with rank_errors(f"Fit calibration target {target.output_name!r}"):
                    if count == 0:
                        raise ValueError("No eligible samples for calibration.")
                    logger.info(
                        "Fitting calibration target %s: samples=%d",
                        target.output_name,
                        count,
                    )
                    params = target.fitter.compute()
                    if rank == 0:
                        entries.append(target.artifact_entry(params))

            with rank_errors("Serialize calibration artifact"):
                if rank == 0:
                    content = json_text(
                        {"version": ARTIFACT_VERSION, "calibrators": entries}
                    )
            content = broadcast_from_rank_zero(content)
            with rank_errors("Validate calibration artifact"):
                calibrator, content = parse_artifact(content)

            metrics = None
            if eval_input_path is not None:
                metrics = _evaluate_holdout(
                    _batches(
                        eval_input_path,
                        eval_reader_type,
                        batch_size,
                        targets,
                        odps_data_quota_name,
                        rank,
                        world,
                    ),
                    targets,
                    calibrator,
                )
            with rank_errors("Publish calibration outputs"):
                if rank == 0:
                    if metrics is not None and metrics_output_path is not None:
                        publish_json(metrics_output_path, json_text(metrics))
                    publish_json(output_path, content)
    finally:
        if own_group:
            dist.destroy_process_group()
