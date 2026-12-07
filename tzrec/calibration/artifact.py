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

import json
import os
import tempfile
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Tuple

import torch.distributed as dist
from fsspec.implementations.local import LocalFileSystem
from torch import nn

from tzrec.calibration.calibrator import resolve_calibrator
from tzrec.calibration.distributed import broadcast_from_rank_zero
from tzrec.calibration.prediction_calibrator import (
    PredictionCalibrator,
    _BoundCalibrator,
    validate_names,
)
from tzrec.utils.dist_util import rank_errors
from tzrec.utils.filesystem_util import url_to_fs

ARTIFACT_NAME = "calibration.json"
ARTIFACT_VERSION = 1


def read_text(path: str) -> str:
    """Read text from a local or configured remote filesystem."""
    fs, _ = url_to_fs(path)
    with (
        fs.open(path, "rt", encoding="utf-8")
        if fs
        else open(path, encoding="utf-8") as f
    ):
        return f.read()


def json_text(data: Dict[str, Any]) -> str:
    """Encode strict UTF-8 JSON with finite numbers."""
    return json.dumps(data, indent=2, allow_nan=False) + "\n"


def publish_json(path: str, content: str) -> None:
    """Publish validated JSON atomically on the local filesystem."""
    fs, _ = url_to_fs(path)
    if fs is not None and not isinstance(fs, LocalFileSystem):
        with fs.transaction, fs.open(path, "wt", encoding="utf-8") as f:
            f.write(content)
        return
    if fs is not None:
        path = fs._strip_protocol(path)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=os.path.dirname(path) or ".", delete=False
    ) as f:
        tmp_path = f.name
        try:
            f.write(content)
            f.close()
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


def build_prediction_calibrator(artifact: Dict[str, Any]) -> PredictionCalibrator:
    """Validate version 1 metadata and rebuild its Tensor transforms."""
    if (
        not isinstance(artifact, dict)
        or type(artifact.get("version")) is not int
        or artifact["version"] != ARTIFACT_VERSION
    ):
        raise ValueError(f"Expected calibration artifact version {ARTIFACT_VERSION}.")
    entries = artifact.get("calibrators")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Calibration artifact requires a nonempty calibrators array.")
    bindings = []
    output_names = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each calibration entry must be a JSON object.")
        source = entry.get("prediction_name")
        dest = entry.get("output_name")
        kind = entry.get("type")
        params = entry.get("params")
        class_path = entry.get("class_path", "")
        try:
            validate_names(source, dest)
            if dest in output_names:
                raise ValueError("Duplicate calibration output name.")
            if not isinstance(params, dict):
                raise ValueError("Calibration params must be a JSON object.")
            if kind == "custom_calibrator" and (
                not isinstance(class_path, str) or not class_path.strip()
            ):
                raise ValueError("Custom calibration requires a class_path.")
            transform = resolve_calibrator(kind, class_path).build_module(params)
            if not isinstance(transform, nn.Module):
                raise TypeError("build_module must return an nn.Module.")
        except Exception as exc:
            raise ValueError(
                f"Calibration {source!r} -> {dest!r} ({kind!r}, {class_path!r}): {exc}"
            ) from exc
        output_names.add(dest)
        bindings.append(_BoundCalibrator(source, dest, transform))
    conflicts = {binding.prediction_name for binding in bindings}
    for binding in bindings:
        dest = binding.output_name
        if dest != binding.prediction_name and dest in conflicts:
            raise ValueError(
                f"Calibration output {dest!r} conflicts with another input."
            )
    return PredictionCalibrator(bindings).eval()


def load_prediction_calibrator(
    path: str, *, distributed: bool = False
) -> Tuple[PredictionCalibrator, str]:
    """Load the same trusted artifact on each rank and return its audit JSON."""
    if distributed and dist.is_initialized() and dist.get_world_size() > 1:
        content = ""
        with rank_errors(f"Read calibration artifact {path}"):
            if dist.get_rank() == 0:
                content = read_text(path)
        content = broadcast_from_rank_zero(content)
        with rank_errors("Build calibration modules"):
            return parse_artifact(content)
    return parse_artifact(read_text(path))


def parse_artifact(content: str) -> Tuple[PredictionCalibrator, str]:
    """Rebuild the module and check the complete JSON for non-finite values."""
    artifact = json.loads(content)
    canonical = json_text(artifact)
    return build_prediction_calibrator(artifact), canonical


@contextmanager
def calibration_export_errors(content: str, backend: str) -> Iterator[None]:
    """Report custom calibration targets when an export backend fails."""
    try:
        yield
    except Exception as exc:
        custom = (
            [
                f"{entry['output_name']} ({entry['class_path']})"
                for entry in json.loads(content)["calibrators"]
                if entry["type"] == "custom_calibrator"
            ]
            if content
            else []
        )
        if custom:
            raise RuntimeError(
                f"{backend} export with custom calibration "
                f"{', '.join(custom)} failed: {exc}"
            ) from exc
        raise
