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

#pragma once

#include <pybind11/pybind11.h>
#include <arrow/api.h>
#include <arrow/python/pyarrow.h>

#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace tzrec {
namespace py = pybind11;
using Columns = std::map<std::string, std::shared_ptr<arrow::Array>>;

// Only parameters between the input and output maps come from Python.
template <typename... Args, std::size_t... I>
auto MakeRunner(arrow::Status (*transform)(const Columns&, Args...),
                std::index_sequence<I...>) {
  using Params = std::tuple<Args...>;
  return [transform](py::dict columns, std::tuple_element_t<I, Params>... args) {
    Columns input, output;
    for (auto entry : columns) {
      auto array = arrow::py::unwrap_array(entry.second.ptr());
      if (!array.ok()) throw py::type_error(array.status().ToString());
      input[py::cast<std::string>(entry.first)] = *array;
    }
    arrow::Status status;
    {
      py::gil_scoped_release release;
      status = transform(input, args..., output);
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
  };
}

template <typename First, typename... Rest>
void Bind(py::module_& m, arrow::Status (*transform)(const Columns&, First, Rest...)) {
  if (arrow::py::import_pyarrow() != 0) throw py::error_already_set();
  m.def("transform", MakeRunner(transform, std::index_sequence_for<Rest...>{}));
}
}  // namespace tzrec
