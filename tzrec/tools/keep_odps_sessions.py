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
import json
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict

from odps.apis.storage_api import TableBatchScanResponse
from odps.errors import ODPSError
from requests.exceptions import RequestException
from urllib3.exceptions import HTTPError

from tzrec.constant import Mode
from tzrec.datasets.odps_dataset import (
    ODPS_READ_SESSION_REFRESH_INTERVAL,
    OdpsDataset,
    OdpsReader,
    _check_shared_session,
    _parse_table_path,
)
from tzrec.main import _create_features
from tzrec.protos import data_pb2
from tzrec.utils import config_util
from tzrec.utils.logging_util import logger

_RETRY_INTERVAL = 60
_REFRESH_WINDOW = 12 * 3600 - 60


def _expiration_time(response: TableBatchScanResponse) -> float:
    """Return the session's Unix expiration time in seconds."""
    expiration = response.expiration_time
    if type(expiration) is not int or expiration <= 0:
        raise RuntimeError(
            f"Invalid ODPS ExpirationTime for {response.session_id}: {expiration!r}"
        )
    return expiration / 1000


def _refresh(reader: OdpsReader, expirations: Dict[str, float]) -> bool:
    """Refresh due sessions and report whether the next poll should use backoff."""
    pending = dict(reader.iter_sessions())
    session_ids = list(pending)
    refreshed = 0
    for delay in (0, 5, 15, 45):
        if delay:
            time.sleep(delay)
        for sid, client in list(pending.items()):
            try:
                current = _check_shared_session(client, sid)
                expirations[sid] = _expiration_time(current)
                if expirations[sid] - time.time() <= _REFRESH_WINDOW:
                    renewed = _check_shared_session(client, sid, refresh=True)
                    expiration = _expiration_time(renewed)
                    if expiration <= expirations[sid]:
                        logger.warning(f"ODPS expiry did not advance for {sid}")
                        continue
                    expirations[sid] = expiration
                    refreshed += 1
            except (ODPSError, RequestException, HTTPError) as exc:
                logger.warning(f"Could not refresh ODPS session {sid}: {exc}")
                continue
            del pending[sid]
        if not pending:
            now = time.time()
            earliest = min(expirations[sid] - now for sid in session_ids)
            logger.info(
                f"ODPS sessions: {len(session_ids)} checked, {refreshed} refreshed, "
                f"earliest expiry in {earliest / 3600:.1f}h"
            )
            return True
    now = time.time()
    for sid in pending:
        if sid not in expirations or expirations[sid] <= now:
            raise RuntimeError(
                f"ODPS refresh retries exhausted for {sid} without a known live session"
            )
    remaining = min(expirations[sid] - now for sid in pending)
    logger.warning(
        f"Will retry ODPS sessions {list(pending)}; "
        f"earliest known expiry is in {remaining:.0f}s"
    )
    return False


def _publish(path: Path, reader: OdpsReader) -> None:
    """Publish all validated IDs atomically to a new manifest path."""
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as tmp:
        try:
            json.dump(reader.session_manifest(), tmp, indent=2)
            tmp.write("\n")
            tmp.flush()
            os.fchmod(tmp.fileno(), 0o640)
            os.fsync(tmp.fileno())
            os.link(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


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
    parser.add_argument("--input_path", help="Override the selected pipeline input")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", 1)) != 1 or int(os.environ.get("RANK", 0)) != 0:
        parser.error("Run one worker with python, WORLD_SIZE=1 and RANK=0")
    config = config_util.load_pipeline_config(args.pipeline_config_path)
    if config.data_config.dataset_type != data_pb2.OdpsDataset:
        parser.error("The pipeline must use OdpsDataset (MaxCompute Storage API)")
    mode = Mode[args.mode.upper()]
    input_path = args.input_path or getattr(config, f"{args.mode}_input_path")
    paths = input_path.split(",")
    if not all(p.startswith("odps://") for p in paths) or len(paths) != len(set(paths)):
        parser.error("Expected distinct ODPS input paths for the selected mode")
    if args.manifest is not None:
        path = args.manifest
        if not path.exists():
            parser.error(f"Missing session manifest {path}")
        session_manifest = str(path)
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _, table_name, _, _ = _parse_table_path(paths[0])
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        path = args.output_dir / f"{table_name}.{args.mode}.{timestamp}.json"
        session_manifest = ""
    features = _create_features(list(config.feature_configs), config.data_config)
    dataset = OdpsDataset(
        config.data_config,
        features,
        input_path,
        mode=mode,
        refresh_sessions=False,
        session_manifest=session_manifest,
    )
    reader = dataset._reader
    assert isinstance(reader, OdpsReader)
    expirations: Dict[str, float] = {}
    healthy = True
    if args.manifest is None:
        healthy = _refresh(reader, expirations)
        _publish(path, reader)
    session_count = sum(1 for _ in reader.iter_sessions())
    logger.info(f"ODPS keeper ready: {path} ({session_count} sessions)")
    while True:
        time.sleep(ODPS_READ_SESSION_REFRESH_INTERVAL if healthy else _RETRY_INTERVAL)
        healthy = _refresh(reader, expirations)


if __name__ == "__main__":
    main()
