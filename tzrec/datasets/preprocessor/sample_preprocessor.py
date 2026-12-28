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
from tzrec.datasets.utils import CKPT_ROW_IDX, CKPT_SOURCE_ID
from tzrec.protos import data_pb2
from tzrec.utils.config_util import unpack_any
from tzrec.utils.load_class import import_class
from tzrec.utils.logging_util import logger


class BaseSamplePreprocessor(ABC):
    """Transform an Arrow chunk before sampling and feature generation.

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
            columns: Read-only view of the selected source arrays. Row count may vary.

        Returns:
            A complete batch. Apply the same filter or row indices to features,
            labels and weights. Return zero-length arrays to skip a chunk.
        """


class PreprocessorRunner:
    """Load one plugin per reader process and validate its Arrow outputs."""

    def __init__(
        self,
        config: data_pb2.SamplePreprocessor,
        mode: Mode,
        required: Set[str],
        rank: int = 0,
        full_batch_size: Optional[int] = None,
    ) -> None:
        self.class_path = config.class_path
        self._config = config.config
        self._mode = mode
        self._required = required.union(config.output_columns)
        self._plugin: Optional[BaseSamplePreprocessor] = None
        self._rank = rank
        self._in_empty_run = False
        self._types: Optional[Dict[str, pa.DataType]] = None
        self.full_batch_size = full_batch_size
        self._max_buffered_rows = config.max_buffered_rows_per_worker
        self._pending_rows = 0

    def reset(self) -> None:
        """Discard buffered rows before a persistent worker starts another pass."""
        self._plugin = None
        self._pending_rows = 0
        self._in_empty_run = False

    def _get_plugin(self) -> BaseSamplePreprocessor:
        """Defer loading native code and other resources until after worker startup."""
        if self._plugin is None:
            plugin_cls = import_class(self.class_path)
            if not issubclass(plugin_cls, BaseSamplePreprocessor):
                raise TypeError(f"{self.class_path} must extend BaseSamplePreprocessor")
            self._plugin = plugin_cls(self._mode, unpack_any(self._config))
        return self._plugin

    def apply_chunk(
        self, batch: pa.RecordBatch, worker_id: int
    ) -> Optional[pa.RecordBatch]:
        """Transform business columns before buffering or sample shuffle."""
        columns = dict(zip(batch.schema.names, batch.columns))
        source_ids = columns.pop(CKPT_SOURCE_ID, None)
        row_indices = columns.pop(CKPT_ROW_IDX, None)
        data = self.apply(columns, worker_id)
        if data is None:
            return None
        if (
            self._mode == Mode.TRAIN
            and source_ids is not None
            and row_indices is not None
        ):
            num_rows = len(next(iter(data.values())))
            if num_rows != batch.num_rows:
                # Each chunk comes from one source before batching or shuffle.
                source_ids = pa.repeat(source_ids[-1], num_rows)
                row_indices = pa.repeat(row_indices[-1], num_rows)
            data[CKPT_SOURCE_ID] = source_ids
            data[CKPT_ROW_IDX] = row_indices
        # A stable order lets readers share one IPC schema.
        return pa.record_batch({name: data[name] for name in sorted(data)})

    def apply(
        self, batch: Dict[str, pa.Array], worker_id: int = 0
    ) -> Optional[Dict[str, pa.Array]]:
        """Validate the transformed batch, returning None for zero rows."""
        try:
            data = self._get_plugin().transform(MappingProxyType(batch))
        except Exception as exc:
            raise RuntimeError(
                f"Preprocessor {self.class_path} failed in {self._mode.name}, "
                f"rank={self._rank}, worker={worker_id}: {exc}"
            ) from exc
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
        if self.full_batch_size is not None:
            output_rows = next(iter(lengths))
            self._pending_rows += len(next(iter(batch.values()))) - output_rows
            if output_rows % self.full_batch_size or not (
                0 <= self._pending_rows <= self._max_buffered_rows
            ):
                raise ValueError(
                    f"Preprocessor {self.class_path} violated its buffering contract: "
                    f"rank={self._rank}, worker={worker_id}, "
                    f"output_rows={output_rows}, batch_size={self.full_batch_size}, "
                    f"pending_rows={self._pending_rows}, "
                    f"max_buffered_rows_per_worker={self._max_buffered_rows}"
                )
        if lengths == {0}:
            if not self._in_empty_run:
                logger.warning(
                    "Preprocessor %s returned 0 rows in %s, rank=%s, worker=%s",
                    self.class_path,
                    self._mode.name,
                    self._rank,
                    worker_id,
                )
                self._in_empty_run = True
            return None
        self._in_empty_run = False
        types = {name: col.type for name, col in data.items()}
        if self._types is None:
            self._types = types
        elif types != self._types:
            raise TypeError(f"Expected column types {self._types}, got {types}")
        return data
