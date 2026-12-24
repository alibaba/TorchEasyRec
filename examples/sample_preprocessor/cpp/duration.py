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

from typing import Dict, Mapping, Optional

import pyarrow as pa
from google.protobuf.message import Message

from tzrec.constant import Mode
from tzrec.datasets.preprocessor.sample_preprocessor import BaseSamplePreprocessor

from ..config import duration_pb2  # noqa: F401 - Register the protobuf message.


class CppDuration(BaseSamplePreprocessor):
    """Compute the duration features with the compiled Arrow extension."""

    preserves_row_order = False

    def __init__(self, mode: Mode, config: Optional[Message]) -> None:
        super().__init__(mode, config)
        # Load the compiled extension in the worker that processes the batch.
        from . import _duration

        self.native_transform = _duration.transform
        self.watch_threshold = config.watch_threshold if config is not None else 0

    def transform(self, columns: Mapping[str, pa.Array]) -> Dict[str, pa.Array]:
        """Pass the Arrow columns and the threshold to the C++ function."""
        return self.native_transform(dict(columns), self.watch_threshold)
