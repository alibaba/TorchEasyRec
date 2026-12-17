# Copyright (c) 2024, Alibaba Group;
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
from types import MappingProxyType
from typing import Dict, Mapping, Optional, Set

import pyarrow as pa
from google.protobuf.message import Message

from tzrec.constant import Mode
from tzrec.protos import data_pb2
from tzrec.utils.config_util import unpack_any
from tzrec.utils.load_class import import_class


class BaseSamplePreprocessor(ABC):
    """Transform a complete Arrow batch before sampling and feature generation.

    Args:
        mode: Current training, evaluation or prediction mode.
        config: Unpacked plugin configuration, or None if omitted.
    """

    def __init__(self, mode: Mode, config: Optional[Message]) -> None:
        self.mode = mode
        self.config = config

    @abstractmethod
    def transform(self, columns: Mapping[str, pa.Array]) -> Dict[str, pa.Array]:
        """Return a complete batch with all output columns aligned row by row.

        Args:
            columns: Read-only view of all selected source arrays.

        Returns:
            A complete batch. Apply the same filter or row indices to features,
            labels and weights. Return zero-length arrays to skip a batch.
        """


class PreprocessorRunner:
    """Load one plugin per consuming worker and validate its Arrow outputs."""

    def __init__(
        self, config: data_pb2.SamplePreprocessor, mode: Mode, required: Set[str]
    ) -> None:
        self.class_path = config.class_path
        self._config = config.config
        self._mode = mode
        self._required = required.union(config.output_columns)
        self._plugin: Optional[BaseSamplePreprocessor] = None
        self.output_types: Optional[Dict[str, pa.DataType]] = None

    def _get_plugin(self) -> BaseSamplePreprocessor:
        """Defer loading native code and other resources until after worker startup."""
        if self._plugin is None:
            plugin_cls = import_class(self.class_path)
            if not issubclass(plugin_cls, BaseSamplePreprocessor):
                raise TypeError(f"{self.class_path} must extend BaseSamplePreprocessor")
            self._plugin = plugin_cls(self._mode, unpack_any(self._config))
        return self._plugin

    def apply(self, batch: Dict[str, pa.Array]) -> Optional[Dict[str, pa.Array]]:
        """Validate the transformed batch, returning None for zero rows."""
        data = self._get_plugin().transform(MappingProxyType(batch))
        if not isinstance(data, dict):
            raise TypeError(f"transform must return a dict, got {type(data)}")
        missing = self._required - data.keys()
        if missing or not data:
            raise ValueError(f"Missing preprocessor columns: {sorted(missing)}")
        for name, column in data.items():
            if not isinstance(column, pa.Array):
                raise TypeError(f"{name}: expected pa.Array, got {type(column)}")
        lengths = {len(column) for column in data.values()}
        if len(lengths) != 1:
            raise ValueError(f"Inconsistent preprocessor column lengths: {lengths}")
        if lengths == {0}:
            return None
        types = {name: data[name].type for name in self._required}
        if self.output_types is None:
            self.output_types = types
        elif types != self.output_types:
            raise TypeError(f"Expected column types {self.output_types}, got {types}")
        return data
