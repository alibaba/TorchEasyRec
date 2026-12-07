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

from typing import Dict, List

import torch
from torch import Tensor, nn

from tzrec.constant import TARGET_REPEAT_INTERLEAVE_KEY


def validate_names(prediction_name: str, output_name: str) -> None:
    """Reject blank prediction names and internal prediction protocol keys."""
    for name in (prediction_name, output_name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "Calibration prediction and output names must be nonempty."
            )
        if name == TARGET_REPEAT_INTERLEAVE_KEY:
            raise ValueError(
                f"Calibration cannot use reserved prediction key {name!r}."
            )


class _BoundCalibrator(nn.Module):
    """Bind a transform to its original input and calibrated output names."""

    def __init__(
        self, prediction_name: str, output_name: str, transform: nn.Module
    ) -> None:
        super().__init__()
        self.prediction_name = prediction_name
        self.output_name = output_name
        self.transform = transform

    def forward(self, probabilities: Tensor) -> Tensor:
        """Transform the original probabilities."""
        return self.transform(probabilities)


class PredictionCalibrator(nn.Module):
    """Apply independent transforms to the original prediction dictionary."""

    def __init__(self, calibrators: List[_BoundCalibrator]) -> None:
        super().__init__()
        self.calibrators = nn.ModuleList(calibrators)

    @torch.jit.unused
    def validate(self, predictions: Dict[str, Tensor]) -> None:
        """Validate the concrete prediction schema before export or in eager mode."""
        keys = sorted(predictions)
        for binding in self.calibrators:
            source, dest = binding.prediction_name, binding.output_name
            if source not in predictions:
                raise ValueError(
                    f"Calibration input {source!r} is missing. Outputs: {keys}."
                )
            if dest != source and dest in predictions:
                raise ValueError(f"Calibration output {dest!r} would overwrite {keys}.")
            values = predictions[source]
            if (
                not isinstance(values, Tensor)
                or not values.is_floating_point()
                or values.ndim < 1
                or any(size != 1 for size in values.shape[1:])
            ):
                raise ValueError(
                    f"Calibration input {source!r} must contain one floating point "
                    f"probability per row. Outputs: {keys}."
                )

    def forward(self, predictions: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Keep all original entries except explicitly replaced predictions."""
        if not torch.jit.is_scripting():
            if not torch.compiler.is_compiling():
                self.validate(predictions)
        outputs = predictions.copy()
        for binding in self.calibrators:
            source, dest = str(binding.prediction_name), str(binding.output_name)
            outputs[dest] = binding(predictions[source])
        return outputs


def append_calibration(
    model: torch.fx.GraphModule, calibrator: PredictionCalibrator
) -> None:
    """Compose the final serving output with calibration after checkpoint restore."""
    model.add_module("prediction_calibrator", calibrator)
    output = next(node for node in model.graph.nodes if node.op == "output")
    with model.graph.inserting_before(output):
        calibrated = model.graph.call_module("prediction_calibrator", args=output.args)
    output.args = (calibrated,)
    model.graph.lint()
    model.recompile()
