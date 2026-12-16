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
from importlib import import_module
from types import MappingProxyType
from typing import Dict, Mapping, Optional, Sequence, Type

import pyarrow as pa
from google.protobuf.message import Message

from tzrec.constant import Mode
from tzrec.protos import data_pb2
from tzrec.utils.config_util import unpack_any
from tzrec.utils.load_class import import_class


class BaseSamplePreprocessor(ABC):
    """Append Arrow columns to a batch before sampling and feature generation.

    Args:
        mode: Current training, evaluation or prediction mode.
        config: Unpacked plugin configuration, or None if omitted.
    """

    def __init__(self, mode: Mode, config: Optional[Message]) -> None:
        self.mode = mode
        self.config = config

    @abstractmethod
    def transform(self, columns: Mapping[str, pa.Array]) -> Dict[str, pa.Array]:
        """Return only the declared new columns, preserving row count and order.

        Args:
            columns: Read-only view of the selected input arrays.
        """


class CppSamplePreprocessor(BaseSamplePreprocessor):
    """Load a native extension in the worker and pass config fields in order."""

    module: str
    config_type: Optional[Type[Message]] = None
    param_names: Sequence[str] = ()

    def __init__(self, mode: Mode, config: Optional[Message]) -> None:
        if config is None and self.config_type is not None:
            config = self.config_type()
        super().__init__(mode, config)
        self._run = import_module(self.module).transform
        self._params = tuple(getattr(config, name) for name in self.param_names)

    def transform(self, columns: Mapping[str, pa.Array]) -> Dict[str, pa.Array]:
        """Pass Arrow array references and the configured arguments to C++."""
        return self._run(dict(columns), *self._params)


class PreprocessorRunner:
    """Load one plugin per consuming worker and validate its Arrow outputs."""

    def __init__(
        self, config: data_pb2.SamplePreprocessor, mode: Mode, visible: Sequence[str]
    ) -> None:
        self.class_path = config.class_path
        self._config = config.config
        self._mode = mode
        self._visible = tuple(visible)
        self._outputs = set(config.output_columns)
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

    def _validate(self, added: Dict[str, pa.Array], rows: int) -> None:
        """Check the output contract before merging any new column."""
        if not isinstance(added, dict):
            raise TypeError(f"transform must return a dict, got {type(added)}")
        if added.keys() != self._outputs:
            raise ValueError(
                f"Expected output_columns {sorted(self._outputs)}, got {list(added)}"
            )
        for name, column in added.items():
            if not isinstance(column, pa.Array):
                raise TypeError(f"{name}: expected pa.Array, got {type(column)}")
            if len(column) != rows:
                raise ValueError(f"{name}: expected {rows} rows, got {len(column)}")
            if self.output_types is not None and column.type != self.output_types[name]:
                raise TypeError(
                    f"{name}: expected {self.output_types[name]}, got {column.type}"
                )
        if self.output_types is None:
            self.output_types = {name: col.type for name, col in added.items()}

    def apply(self, batch: Dict[str, pa.Array]) -> Dict[str, pa.Array]:
        """Expose only requested inputs and reuse all original Arrow arrays."""
        inputs = batch
        if tuple(batch) != self._visible:
            inputs = {name: batch[name] for name in self._visible}
        added = self._get_plugin().transform(MappingProxyType(inputs))
        self._validate(added, len(batch[self._visible[0]]))
        return {**batch, **added}
