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

import pyarrow as pa
import pyarrow.compute as pc

from tzrec.datasets.sample_preprocessor import BaseSamplePreprocessor


class PyDuration(BaseSamplePreprocessor):
    """Derive two integer features with PyArrow Compute."""

    def transform(self, columns):
        """Fill missing durations and mark positive watch times."""
        duration = pc.fill_null(columns["duration"], 0)
        watched = pc.cast(pc.greater(duration, 0), pa.int64())
        return {"duration_filled": duration, "has_watch": watched}


class CppDuration(BaseSamplePreprocessor):
    """Use the native extension built by build_cpp.py."""

    def __init__(self, mode, params):
        super().__init__(mode, params)
        from ._duration import transform

        self.run = transform

    def transform(self, columns):
        """Pass array references to the extension once per batch."""
        return self.run(dict(columns))
