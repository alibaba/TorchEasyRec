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

"""Build a C++ sample preprocessor as an importable Python extension."""

import argparse
import os
import shlex
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Optional, Sequence

import pyarrow as pa
import torch

import tzrec
from tzrec.utils.logging_util import logger


def build(
    source: Path,
    name: str,
    include_dirs: Sequence[Path] = (),
    output_dir: Optional[Path] = None,
) -> None:
    """Compile Transform and the TorchEasyRec Python binding into one extension.

    Args:
        source: C++ source or header defining Transform.
        name: Python extension module name, without a package or suffix.
        include_dirs: Additional header search paths.
        output_dir: Where to place the extension. Defaults to the source directory.
    """
    output_dir = output_dir or source.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / (name + sysconfig.get_config_var("EXT_SUFFIX"))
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
            *shlex.split(os.getenv("CXX", "c++")),
            "-std=c++17",
            "-O2",
            "-DNDEBUG",
            "-fPIC",
            "-fvisibility=hidden",
            *flags,
            f"-I{Path(tzrec.__file__).resolve().parent.parent}",
            f"-I{sysconfig.get_path('include')}",
            f"-I{headers}",
            f"-I{pa.get_include()}",
            *(f"-I{path}" for path in include_dirs),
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
            str(target),
        ],
        input=binding,
        text=True,
        check=True,
    )
    logger.info("Built %s", target.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Source or header defining Transform")
    parser.add_argument("--name", help="Extension name (defaults to the source stem)")
    parser.add_argument(
        "-I",
        "--include_dir",
        type=Path,
        action="append",
        default=[],
        help="Additional header search directory (repeatable)",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        help="Extension directory (defaults to source folder)",
    )
    args = parser.parse_args()
    build(args.source, args.name or args.source.stem, args.include_dir, args.output_dir)
