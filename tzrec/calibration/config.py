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

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from google.protobuf import text_format

from tzrec.calibration.calibrator import BaseCalibrator, resolve_calibrator
from tzrec.calibration.prediction_calibrator import validate_names
from tzrec.protos import calibration_pb2
from tzrec.utils.config_util import unpack_any
from tzrec.utils.load_class import import_class


@dataclass
class CalibrationTarget:
    """A resolved fit target and its output mapping."""

    prediction_name: str
    label_name: str
    output_name: str
    indicator: Optional[str]
    kind: str
    class_path: str
    fitter: BaseCalibrator

    def artifact_entry(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Serialize only the metadata needed to reconstruct inference."""
        entry = {
            "type": self.kind,
            "prediction_name": self.prediction_name,
            "output_name": self.output_name,
            "params": params,
        }
        if self.class_path:
            entry["class_path"] = self.class_path
        return entry


def parse_config(content: str) -> List[CalibrationTarget]:
    """Import custom descriptors, then strictly parse and resolve a text config."""
    preload = calibration_pb2.CalibrationPreloadConfig()
    text_format.Parse(content, preload, allow_unknown_field=True)
    for target in preload.calibrators:
        if target.custom_calibrator.class_path:
            import_class(target.custom_calibrator.class_path)

    config = calibration_pb2.CalibrationConfig()
    text_format.Parse(content, config)
    missing = config.FindInitializationErrors()
    if missing:
        raise ValueError(f"Missing calibration config fields: {', '.join(missing)}.")
    if not config.calibrators:
        raise ValueError("Calibration config requires at least one target.")

    targets = []
    output_names = set()
    sources = {item.prediction_name for item in config.calibrators}
    for item in config.calibrators:
        source = item.prediction_name
        dest = (
            item.output_name if item.HasField("output_name") else f"calibrated_{source}"
        )
        indicator = (
            item.task_space_indicator_label
            if item.HasField("task_space_indicator_label")
            else None
        )
        kind = item.WhichOneof("calibrator")
        try:
            validate_names(source, dest)
            if dest in output_names or (dest != source and dest in sources):
                raise ValueError(f"Duplicate or conflicting output name {dest!r}.")
            if not item.label_name.strip() or (
                indicator is not None and not indicator.strip()
            ):
                raise ValueError(
                    "Label and specified task indicator names must be nonempty."
                )
            if kind is None:
                raise ValueError("An algorithm must be configured.")
            options: Any = getattr(item, kind)
            class_path = ""
            if kind == "custom_calibrator":
                class_path = item.custom_calibrator.class_path
                if options.HasField("config"):
                    options = unpack_any(options.config)
                    if options is None or not options.IsInitialized():
                        raise ValueError(
                            "Custom calibration Any requires an initialized message."
                        )
                else:
                    options = None
            fitter = resolve_calibrator(kind, class_path)(options)
        except Exception as exc:
            raise ValueError(
                f"Calibration config {source!r} -> {dest!r} ({kind!r}): {exc}"
            ) from exc
        output_names.add(dest)
        targets.append(
            CalibrationTarget(
                source, item.label_name, dest, indicator, kind, class_path, fitter
            )
        )
    return targets
