// Copyright (c) 2024, Alibaba Group;
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//    http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <tzrec/datasets/preprocessor/sample_preprocessor.h>
#include <arrow/compute/api.h>

namespace compute = arrow::compute;
using tzrec::Columns;

arrow::Status Transform(const Columns& input, int64_t watch_threshold,
                        Columns& output) {
  const arrow::Datum duration = input.at("duration");
  const arrow::Datum zero(int64_t{0});
  const arrow::Datum threshold(watch_threshold);

  ARROW_ASSIGN_OR_RAISE(auto filled,
                        compute::CallFunction("coalesce", {duration, zero}));
  ARROW_ASSIGN_OR_RAISE(auto keep,
                        compute::CallFunction("greater_equal", {filled, zero}));
  for (const auto& [name, values] : input) {
    ARROW_ASSIGN_OR_RAISE(auto filtered, compute::Filter(values, keep));
    output[name] = filtered.make_array();
  }

  ARROW_ASSIGN_OR_RAISE(auto duration_filled, compute::Filter(filled, keep));
  ARROW_ASSIGN_OR_RAISE(
      auto exceeds_threshold,
      compute::CallFunction("greater", {duration_filled, threshold}));
  ARROW_ASSIGN_OR_RAISE(auto has_watch,
                        compute::Cast(exceeds_threshold, arrow::int64()));

  output["duration_filled"] = duration_filled.make_array();
  output["has_watch"] = has_watch.make_array();
  return arrow::Status::OK();
}
