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

"""Build customer._duration against the current Python and PyArrow wheel."""

import os
import subprocess
import sys
import sysconfig
from importlib.util import find_spec
from pathlib import Path

import pyarrow as pa

root = Path(__file__).resolve().parent
lib = Path(pa.get_library_dirs()[0])
abi = pa.cpp_build_info.so_version
suffix = sysconfig.get_config_var("EXT_SUFFIX")
headers = os.environ.get("PYBIND11_INCLUDE")
if not headers:
    # Torch ships pybind11 headers. No separate pybind11 installation is needed.
    headers = str(Path(find_spec("torch").origin).parent / "include")

if sys.platform == "darwin":
    flags = ["-bundle", "-undefined", "dynamic_lookup"]
    arrow = lib / f"libarrow.{abi}.dylib"
    bridge = lib / "libarrow_python.dylib"
elif sys.platform.startswith("linux"):
    flags = ["-shared"]
    arrow = lib / f"libarrow.so.{abi}"
    bridge = lib / "libarrow_python.so"
else:
    raise RuntimeError("Use Linux or macOS")

subprocess.run(
    [
        os.getenv("CXX", "c++"),
        "-std=c++20",
        "-O2",
        "-fPIC",
        "-fvisibility=hidden",
        *flags,
        "-I",
        sysconfig.get_path("include"),
        "-I",
        headers,
        "-I",
        pa.get_include(),
        "arrow_bridge.cc",
        "duration_op.cc",
        str(bridge),
        str(arrow),
        f"-Wl,-rpath,{lib}",
        "-o",
        f"customer/_duration{suffix}",
    ],
    cwd=root,
    check=True,
)
