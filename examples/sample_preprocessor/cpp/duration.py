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

from tzrec.datasets.preprocessor.sample_preprocessor import CppSamplePreprocessor

from ..config.duration_pb2 import DurationConfig


class CppDuration(CppSamplePreprocessor):
    """Pass the configured watch threshold to Transform."""

    module = f"{__package__}._duration"
    config_type = DurationConfig
    param_names = ("watch_threshold",)
