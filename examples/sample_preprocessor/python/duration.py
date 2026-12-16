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
import pyarrow.compute as pc
from google.protobuf.message import Message

from tzrec.constant import Mode
from tzrec.datasets.preprocessor.sample_preprocessor import BaseSamplePreprocessor

from ..config import duration_pb2  # noqa: F401 - Register the protobuf message.


class PyDuration(BaseSamplePreprocessor):
    """Derive two integer features with PyArrow Compute."""

    def __init__(self, mode: Mode, config: Optional[Message]) -> None:
        super().__init__(mode, config)
        self.watch_threshold = config.watch_threshold if config is not None else 0

    def transform(self, columns: Mapping[str, pa.Array]) -> Dict[str, pa.Array]:
        """Fill missing durations and flag durations above the watch threshold."""
        duration_filled = pc.fill_null(columns["duration"], 0)
        exceeds_threshold = pc.greater(duration_filled, self.watch_threshold)
        has_watch = pc.cast(exceeds_threshold, pa.int64())

        return {
            "duration_filled": duration_filled,
            "has_watch": has_watch,
        }
