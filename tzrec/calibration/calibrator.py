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

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type

from google.protobuf.message import Message
from torch import Tensor, nn

from tzrec.utils.load_class import import_class


class BaseCalibrator(ABC):
    """Streaming fitter constructed with its algorithm's proto message or None."""

    @abstractmethod
    def __init__(self, config: Optional[Message]) -> None:
        """Initialize the fitter with its concrete configuration."""

    @abstractmethod
    def update(self, predictions: Tensor, labels: Tensor) -> None:
        """Accumulate statistics from FP32 CPU vectors without collectives."""

    @abstractmethod
    def compute(self) -> Dict[str, Any]:
        """Return global JSON parameters on every rank, including ranks without rows."""

    @classmethod
    @abstractmethod
    def build_module(cls, params: Dict[str, Any]) -> nn.Module:
        """Build a Tensor transform with the input shape and device and FP32 output."""


def resolve_calibrator(kind: str, class_path: str = "") -> Type[BaseCalibrator]:
    """Resolve a built-in algorithm or a trusted user-supplied calibrator class."""
    if kind == "smoothed_isotonic":
        from tzrec.calibration.smoothed_isotonic import SmoothedIsotonicCalibrator

        return SmoothedIsotonicCalibrator
    if kind == "custom_calibrator":
        cls = import_class(class_path)
        if not isinstance(cls, type) or not issubclass(cls, BaseCalibrator):
            raise ValueError(f"{class_path} must subclass BaseCalibrator.")
        return cls
    raise ValueError(f"Unknown calibration type {kind!r}.")
