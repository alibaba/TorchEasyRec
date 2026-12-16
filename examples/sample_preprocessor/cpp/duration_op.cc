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

#include <pybind11/pybind11.h>
#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/python/pyarrow.h>

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace py = pybind11;
using Columns = std::map<std::string, std::shared_ptr<arrow::Array>>;

// Derive both features with Arrow compute kernels.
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

// Only the native transform can run without the GIL.
py::dict Run(py::dict columns, int64_t watch_threshold) {
  Columns input, output;
  for (auto entry : columns) {
    auto array = arrow::py::unwrap_array(entry.second.ptr());
    if (!array.ok()) throw py::type_error(array.status().ToString());
    input[py::cast<std::string>(entry.first)] = *array;
  }
  arrow::Status status;
  {
    py::gil_scoped_release release;
    status = Transform(input, watch_threshold, output);
  }
  if (status.IsInvalid()) throw py::value_error(status.message());
  if (!status.ok()) throw std::runtime_error(status.ToString());
  py::dict result;
  for (const auto& [name, array] : output) {
    auto* value = arrow::py::wrap_array(array);
    if (!value) throw py::error_already_set();
    result[py::str(name)] = py::reinterpret_steal<py::object>(value);
  }
  return result;
}

PYBIND11_MODULE(_duration, m) {
  if (arrow::py::import_pyarrow() != 0) throw py::error_already_set();
  m.def("transform", &Run);
}
