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

using tzrec::Columns;

arrow::Status Transform(const Columns& input, int64_t watch_threshold, Columns& output) {
  namespace ac = arrow::compute;
  const arrow::Datum zero(int64_t{0});
  ARROW_ASSIGN_OR_RAISE(auto duration,
      ac::CallFunction("coalesce", {input.at("duration"), zero}));
  ARROW_ASSIGN_OR_RAISE(auto positive,
      ac::CallFunction("greater", {duration, arrow::Datum(watch_threshold)}));
  ARROW_ASSIGN_OR_RAISE(auto watched, ac::Cast(positive, arrow::int64()));
  output["duration_filled"] = duration.make_array();
  output["has_watch"] = watched.make_array();
  return arrow::Status::OK();
}
