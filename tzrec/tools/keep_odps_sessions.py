# Copyright (c) 2026, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#    http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import errno
import json
import os
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from tzrec.constant import Mode
from tzrec.datasets.odps_dataset import (
    OdpsDataset,
    OdpsReader,
    _keep_sessions_alive,
    _parse_table_path,
    _refresh_sessions,
)
from tzrec.main import _create_features
from tzrec.protos import data_pb2
from tzrec.utils import config_util
from tzrec.utils.logging_util import logger


def _publish(path: Path, reader: OdpsReader) -> None:
    """Publish the session manifest atomically to a new path."""
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, encoding="utf-8", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(reader.session_manifest(), tmp, indent=2)
            tmp.write("\n")
            tmp.flush()
            os.fchmod(tmp.fileno(), 0o640)
            os.fsync(tmp.fileno())
        if path.exists():
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(path))
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def main() -> None:
    """Create or resume a set of ODPS sessions on a single CPU worker."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--pipeline_config_path", required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--output_dir",
        type=Path,
        help="Create sessions and publish their IDs to a new file in this directory",
    )
    target.add_argument(
        "--manifest",
        type=Path,
        help="Keep the sessions listed in an existing manifest",
    )
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument(
        "--train_input_path",
        help="Override the pipeline train input path when --mode is train",
    )
    parser.add_argument(
        "--eval_input_path",
        help="Override the pipeline eval input path when --mode is eval",
    )
    parser.add_argument(
        "--duration_hours",
        type=float,
        default=720,
        help="Stop refreshing and exit cleanly after this many hours",
    )
    args = parser.parse_args()
    start = time.monotonic()
    if args.duration_hours <= 0:
        parser.error("--duration_hours must be positive")
    if int(os.environ.get("WORLD_SIZE", 1)) != 1 or int(os.environ.get("RANK", 0)) != 0:
        parser.error("Run one worker with python, WORLD_SIZE=1 and RANK=0")
    config = config_util.load_pipeline_config(args.pipeline_config_path)
    if config.data_config.dataset_type != data_pb2.OdpsDataset:
        parser.error("The pipeline must use OdpsDataset (MaxCompute Storage API)")
    mode = Mode[args.mode.upper()]
    input_path = getattr(args, f"{args.mode}_input_path") or getattr(
        config, f"{args.mode}_input_path"
    )
    paths = input_path.split(",")
    if not all(p.startswith("odps://") for p in paths) or len(paths) != len(set(paths)):
        parser.error("Expected distinct ODPS input paths for the selected mode")
    if args.manifest is not None:
        path = args.manifest
        if not path.exists():
            parser.error(f"Missing session manifest {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        pinned = manifest.get("sessions") if isinstance(manifest, dict) else None
        if not isinstance(pinned, dict) or set(pinned) != set(paths):
            parser.error("ODPS session manifest has incorrect input paths")
        session_manifest = str(path)
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _, table_name, _, _ = _parse_table_path(paths[0])
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        suffix = uuid.uuid4().hex[:6]
        path = args.output_dir / f"{table_name}.{args.mode}.{timestamp}-{suffix}.json"
        session_manifest = ""
    features = _create_features(list(config.feature_configs), config.data_config)
    dataset = OdpsDataset(
        config.data_config,
        features,
        input_path,
        mode=mode,
        auto_keep_alive=False,
        session_manifest=session_manifest,
    )
    reader = dataset._reader
    assert isinstance(reader, OdpsReader)
    _refresh_sessions(reader._sess_id_to_cli, {})
    if args.manifest is None:
        _publish(path, reader)
    logger.info(f"ODPS keeper ready: {path} ({len(reader._sess_id_to_cli)} sessions)")
    _keep_sessions_alive(reader._sess_id_to_cli, start + args.duration_hours * 3600)


if __name__ == "__main__":
    main()
