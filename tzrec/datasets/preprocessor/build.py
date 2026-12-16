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

"""Build a C++ sample preprocessor next to its source file."""

import argparse
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pyarrow as pa
import torch


def build(source: Path, name: str) -> None:
    """Compile Transform and the TZRec Python binding into one extension.

    Args:
        source: C++ source file defining Transform.
        name: Python extension module name, without a package or suffix.
    """
    lib = Path(pa.get_library_dirs()[0])
    abi = pa.cpp_build_info.so_version
    headers = os.getenv(
        "PYBIND11_INCLUDE", str(Path(torch.__file__).parent / "include")
    )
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

    # Include the plugin before the binding so C++ can infer Transform's signature.
    binding = f"PYBIND11_MODULE({name}, m) {{ tzrec::Bind(m, &Transform); }}\n"
    subprocess.run(
        [
            os.getenv("CXX", "c++"),
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-fvisibility=hidden",
            *flags,
            f"-I{Path(__file__).resolve().parents[3]}",
            f"-I{sysconfig.get_path('include')}",
            f"-I{headers}",
            f"-I{pa.get_include()}",
            "-include",
            str(source.resolve()),
            "-x",
            "c++",
            "-",
            "-x",
            "none",
            str(bridge),
            str(arrow),
            f"-Wl,-rpath,{lib}",
            "-o",
            str(source.with_name(name + sysconfig.get_config_var("EXT_SUFFIX"))),
        ],
        input=binding,
        text=True,
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="C++ source file defining Transform")
    parser.add_argument("--name", help="Extension name (defaults to the source stem)")
    args = parser.parse_args()
    build(args.source, args.name or args.source.stem)
