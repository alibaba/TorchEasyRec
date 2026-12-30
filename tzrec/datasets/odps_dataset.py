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


import json
import os
import random
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import partial
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import pyarrow as pa
import urllib3
from alibabacloud_credentials.client import Client as CredClient
from odps import ODPS
from odps.accounts import (
    BaseAccount,
    CloudAccount,
    CredentialProviderAccount,
)
from odps.apis.storage_api import (
    ArrowReader,
    Compression,
    ReadRowsRequest,
    SessionRequest,
    SessionStatus,
    SplitOptions,
    Status,
    StorageApiArrowClient,
    TableBatchScanRequest,
    TableBatchScanResponse,
    TableBatchWriteRequest,
    WriteRowsRequest,
)
from odps.errors import ODPSError
from requests.exceptions import RequestException
from torch import distributed as dist
from urllib3.exceptions import HTTPError

from tzrec.constant import Mode
from tzrec.datasets.dataset import BaseDataset, BaseReader, BaseWriter
from tzrec.datasets.sample_shuffle import ReadPlan, ReadTask, make_sample_table_schema
from tzrec.datasets.utils import (
    inject_checkpoint_metadata,
    remove_nullable,
)
from tzrec.features.feature import BaseFeature
from tzrec.protos import data_pb2
from tzrec.utils import dist_util
from tzrec.utils.logging_util import logger

ODPS_READ_SESSION_REFRESH_INTERVAL = 600
_ODPS_SESSION_REFRESH_WINDOW = 12 * 3600 - 60
_ODPS_SESSION_RETRY_INTERVAL = 60
_MANIFEST_VERSION = 1

TYPE_TABLE_TO_PA = {
    "BIGINT": pa.int64(),
    "DOUBLE": pa.float64(),
    "FLOAT": pa.float32(),
    "STRING": pa.string(),
    "INT": pa.int32(),
    "ARRAY<BIGINT>": pa.list_(pa.int64()),
    "ARRAY<DOUBLE>": pa.list_(pa.float64()),
    "ARRAY<FLOAT>": pa.list_(pa.float32()),
    "ARRAY<STRING>": pa.list_(pa.string()),
    "ARRAY<INT>": pa.list_(pa.int32()),
    "ARRAY<ARRAY<BIGINT>>": pa.list_(pa.list_(pa.int64())),
    "ARRAY<ARRAY<DOUBLE>>": pa.list_(pa.list_(pa.float64())),
    "ARRAY<ARRAY<FLOAT>>": pa.list_(pa.list_(pa.float32())),
    "ARRAY<ARRAY<STRING>>": pa.list_(pa.list_(pa.string())),
    "ARRAY<ARRAY<INT>>": pa.list_(pa.list_(pa.int32())),
    "MAP<STRING,BIGINT>": pa.map_(pa.string(), pa.int64()),
    "MAP<STRING,DOUBLE>": pa.map_(pa.string(), pa.float64()),
    "MAP<STRING,FLOAT>": pa.map_(pa.string(), pa.float32()),
    "MAP<STRING,STRING>": pa.map_(pa.string(), pa.string()),
    "MAP<STRING,INT>": pa.map_(pa.string(), pa.int32()),
    "MAP<BIGINT,BIGINT>": pa.map_(pa.int64(), pa.int64()),
    "MAP<BIGINT,DOUBLE>": pa.map_(pa.int64(), pa.float64()),
    "MAP<BIGINT,FLOAT>": pa.map_(pa.int64(), pa.float32()),
    "MAP<BIGINT,STRING>": pa.map_(pa.int64(), pa.string()),
    "MAP<BIGINT,INT>": pa.map_(pa.int64(), pa.int32()),
    "MAP<INT,BIGINT>": pa.map_(pa.int32(), pa.int64()),
    "MAP<INT,DOUBLE>": pa.map_(pa.int32(), pa.float64()),
    "MAP<INT,FLOAT>": pa.map_(pa.int32(), pa.float32()),
    "MAP<INT,STRING>": pa.map_(pa.int32(), pa.string()),
    "MAP<INT,INT>": pa.map_(pa.int32(), pa.int32()),
}
TYPE_TABLE_TO_PA.update(
    {
        f"ARRAY<{name}>": pa.list_(dtype)
        for name, dtype in TYPE_TABLE_TO_PA.items()
        if pa.types.is_map(dtype)
    }
)


def _get_compression_type(compression_name: str) -> Compression:
    type_names = [x.name for x in Compression]
    if compression_name in type_names:
        return Compression[compression_name]
    else:
        raise ValueError(
            f"Unknown compression type: {compression_name}, available {type_names}"
        )


def _type_pa_to_table(pa_type: pa.DataType) -> str:
    """PyArrow type to MaxCompute Table type."""
    mc_type = None
    pa_type = remove_nullable(pa_type)
    for k, v in TYPE_TABLE_TO_PA.items():
        # list<element: int64> and list<item: int64> is equal
        if v == pa_type:
            mc_type = k
            break
    if mc_type:
        return mc_type
    else:
        raise RuntimeError(f"{pa_type} is not supported now.")


def _parse_odps_config_file(odps_config_path: str) -> Tuple[str, str, str]:
    """Parse odps config file."""
    if os.path.exists(odps_config_path):
        odps_config = {}
        with open(odps_config_path, "r") as f:
            for line in f.readlines():
                values = line.split("=", 1)
                if len(values) == 2:
                    odps_config[values[0]] = values[1].strip()
    else:
        raise ValueError("No such file: %s" % odps_config_path)

    try:
        access_id = odps_config["access_id"]
        access_key = odps_config["access_key"]
        end_point = odps_config["end_point"]
    except KeyError as err:
        raise IOError(
            "%s key does not exist in the %s file." % (str(err), odps_config_path)
        ) from err

    return access_id, access_key, end_point


def _create_odps_account() -> Tuple[BaseAccount, str]:
    account = None
    sts_token = None
    if "ODPS_CONFIG_FILE_PATH" in os.environ:
        account_id, account_key, odps_endpoint = _parse_odps_config_file(
            os.environ["ODPS_CONFIG_FILE_PATH"]
        )
        account = CloudAccount(account_id, account_key)
    elif (
        "ALIBABA_CLOUD_CREDENTIALS_URI" in os.environ
        or "ALIBABA_CLOUD_SECURITY_TOKEN" in os.environ
        or "ALIBABA_CLOUD_CREDENTIALS_FILE" in os.environ
        or "ALIBABA_CLOUD_ECS_METADATA" in os.environ
    ):
        credentials_client = CredClient()
        # prevent too much request to credential server after forked
        credential = credentials_client.get_credential()
        account_id = credential.access_key_id
        account_key = credential.access_key_secret
        sts_token = credential.security_token
        account = CredentialProviderAccount(credentials_client)
        try:
            odps_endpoint = os.environ["ODPS_ENDPOINT"]
        except KeyError as err:
            raise RuntimeError(
                "ODPS_ENDPOINT does not exist in environment variables."
            ) from err
    else:
        account_id, account_key, odps_endpoint = _parse_odps_config_file(
            os.path.join(os.getenv("HOME", "/home/admin"), ".odps_config.ini")
        )
        account = CloudAccount(account_id, account_key)

    # prevent graph-learn parse odps config hang
    os.environ["ACCESS_ID"] = account_id
    os.environ["ACCESS_KEY"] = account_key
    os.environ["END_POINT"] = odps_endpoint
    if sts_token:
        os.environ["STS_TOKEN"] = sts_token

    return account, odps_endpoint


def _parse_table_path(
    odps_table_path: str,
) -> Tuple[str, str, Optional[List[str]], Optional[str]]:
    """Method that parse odps table path."""
    str_list = odps_table_path.split("/")
    if len(str_list) < 5 or str_list[3] != "tables":
        raise ValueError(
            f"'{odps_table_path}' is invalid, please refer:"
            "'odps://${your_projectname}/tables/${table_name}/${pt_1}/${pt_2}&${pt_1}/${pt_2}'"
        )

    table_partition = "/".join(str_list[5:])
    if not table_partition:
        table_partitions = None
    else:
        table_partitions = table_partition.split("&")

    table_name = str_list[4]
    schema = None
    if "." in table_name:
        table_name, schema = table_name.split(".")[1], table_name.split(".")[0]
    return str_list[2], table_name, table_partitions, schema


def _create_storage_client(
    input_path: str,
    account: BaseAccount,
    endpoint: str,
    quota_name: str,
    o: Optional[ODPS] = None,
) -> Tuple[ODPS, StorageApiArrowClient]:
    """Create a table's ODPS client, optionally reusing a project client."""
    project, table_name, _, schema = _parse_table_path(input_path)
    if o is None:
        o = ODPS(account=account, project=project, endpoint=endpoint, schema=schema)
    return o, StorageApiArrowClient(
        odps=o, table=o.get_table(table_name), quota_name=quota_name
    )


def _storage_debug_info(client: StorageApiArrowClient, **req_fields: Any) -> str:
    """Format MaxCompute storage-api context for error logging."""
    parts = {
        "table": client.table.full_table_name,
        "quota": getattr(client, "_quota_name", None),
        "endpoint": getattr(client, "_rest_endpoint", None),
        **req_fields,
    }
    return ", ".join(f"{k}={v}" for k, v in parts.items())


def _read_rows_arrow_with_retry(
    client: StorageApiArrowClient,
    read_req: ReadRowsRequest,
) -> ArrowReader:
    def debug_info() -> str:
        return _storage_debug_info(
            client,
            session_id=read_req.session_id,
            row_index=read_req.row_index,
            row_count=read_req.row_count,
            max_batch_rows=read_req.max_batch_rows,
        )

    max_retry_count = 3
    retry_cnt = 0
    while True:
        try:
            reader = client.read_rows_arrow(read_req)
        except ODPSError as e:
            if retry_cnt >= max_retry_count:
                logger.error(
                    f"read_rows_arrow failed after {retry_cnt} retries "
                    f"({debug_info()}): {e!r}"
                )
                raise e
            retry_cnt += 1
            logger.warning(
                f"read_rows_arrow retry {retry_cnt}/{max_retry_count} "
                f"({debug_info()}): {e!r}"
            )
            time.sleep(random.choice([5, 9, 12]))
            continue
        except Exception as e:
            logger.error(f"read_rows_arrow failed ({debug_info()}): {e!r}")
            raise
        break
    return reader


def _get_session_record_count(
    client: StorageApiArrowClient,
    sess_req: SessionRequest,
) -> int:
    """Get record count from a session, waiting until ready."""
    while True:
        try:
            scan_resp = client.get_read_session(sess_req)
        except Exception as e:
            debug_info = _storage_debug_info(client, session_id=sess_req.session_id)
            logger.error(f"get_read_session failed ({debug_info}): {e!r}")
            raise
        if scan_resp.session_status == SessionStatus.INIT:
            time.sleep(1)
            continue
        break
    # pyre-ignore [7]
    return scan_resp.record_count


def _create_read_session(
    client: StorageApiArrowClient,
    columns: List[str],
    partition_columns: List[str],
    partitions: Optional[List[str]],
) -> Tuple[str, int]:
    """Create a batch scan session, return its id and record count."""
    scan_req = TableBatchScanRequest(
        split_options=SplitOptions(split_mode="RowOffset"),
        required_data_columns=columns,
        required_partition_columns=partition_columns,
        required_partitions=partitions,
    )
    try:
        session_id = client.create_read_session(scan_req).session_id
    except Exception as e:
        debug_info = _storage_debug_info(client, partitions=partitions)
        logger.error(f"create_read_session failed ({debug_info}): {e!r}")
        raise
    sess_req = SessionRequest(session_id=session_id)
    return session_id, _get_session_record_count(client, sess_req)


def _check_read_session(
    client: StorageApiArrowClient,
    session_id: str,
    refresh: bool = False,
) -> TableBatchScanResponse:
    """Verify a read session is alive and still has the requested ID."""
    resp = client.get_read_session(SessionRequest(session_id, refresh=refresh))
    if resp.session_status != SessionStatus.NORMAL or resp.session_id != session_id:
        raise RuntimeError(
            f"ODPS session {session_id}: status={resp.session_status}, "
            f"returned id={resp.session_id}."
        )
    logger.debug(
        f"ODPS session {session_id}, refresh={refresh}, "
        f"ExpirationTime={resp.expiration_time}"
    )
    return resp


def _reader_iter(
    client: StorageApiArrowClient,
    sess_req: SessionRequest,
    batch_size: int,
    compression: Compression,
    start: int,
    end: int,
    source_id: Optional[str] = None,
) -> Iterator[pa.RecordBatch]:
    """Read data from a single ODPS session.

    Args:
        client: StorageAPI Arrow client.
        sess_req: Session request for the session to read.
        batch_size: Batch size for reading.
        compression: Compression type.
        start: Start row index.
        end: End row index.
        source_id: Source ID for checkpoint tracking.

    Yields:
        RecordBatch for each batch.
    """
    if start >= end:
        return

    global_row_idx = start  # Track absolute row index
    offset = 0
    retry_cnt = 0
    read_req = ReadRowsRequest(
        session_id=sess_req.session_id,
        row_index=start,
        row_count=end - start,
        max_batch_rows=min(batch_size, 20000),
        compression=compression,
    )
    reader = _read_rows_arrow_with_retry(client, read_req)
    max_retry_count = 5
    while True:
        try:
            read_data = reader.read()
            retry_cnt = 0
        # pyre-ignore [66]
        except (urllib3.exceptions.HTTPError, pa.lib.ArrowInvalid) as e:
            if retry_cnt >= max_retry_count:
                raise e
            retry_cnt += 1
            read_req = ReadRowsRequest(
                session_id=sess_req.session_id,
                row_index=start + offset,
                row_count=end - start - offset,
                max_batch_rows=min(batch_size, 20000),
                compression=compression,
            )
            reader = _read_rows_arrow_with_retry(client, read_req)
            continue
        if read_data is None:
            break
        else:
            retry_cnt = 0
            batch_len = len(read_data)
            offset += batch_len

            # Inject checkpoint metadata if source_id is provided
            if source_id is not None:
                read_data, global_row_idx = inject_checkpoint_metadata(
                    read_data, source_id, global_row_idx
                )

        yield read_data


def _expiration_time(response: TableBatchScanResponse) -> float:
    """Return the session's Unix expiration time in seconds."""
    expiration = response.expiration_time
    if type(expiration) is not int or expiration <= 0:
        raise RuntimeError(
            f"Invalid ODPS ExpirationTime for {response.session_id}: {expiration!r}"
        )
    return expiration / 1000


def _refresh_sessions(
    sess_id_to_cli: Dict[str, StorageApiArrowClient],
    expirations: Dict[str, float],
) -> bool:
    """Check and renew all sessions, returning whether long polling can resume."""
    pending = dict(sess_id_to_cli)
    session_ids = list(pending)
    refreshed = 0
    for delay in (0, 5, 15, 45):
        if delay:
            time.sleep(delay)
        for sid, client in list(pending.items()):
            try:
                current = _check_read_session(client, sid)
                expirations[sid] = _expiration_time(current)
                if expirations[sid] - time.time() <= _ODPS_SESSION_REFRESH_WINDOW:
                    renewed = _check_read_session(client, sid, refresh=True)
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


def _keep_sessions_alive(
    sess_id_to_cli: Dict[str, StorageApiArrowClient],
    deadline: Optional[float] = None,
) -> None:
    """Refresh all sessions periodically until the process or deadline ends.

    The mapping is re-read on every round so sessions restored from a checkpoint
    after the thread starts are picked up. A keeper that owns the session lifecycle
    passes a ``time.monotonic()`` deadline and fails on unrecoverable errors; the
    training daemon has no deadline and keeps retrying.

    Args:
        sess_id_to_cli: session id to storage client mapping.
        deadline: optional monotonic deadline for the keeper.
    """
    expirations: Dict[str, float] = {}
    while True:
        try:
            healthy = _refresh_sessions(sess_id_to_cli, expirations)
        except Exception as exc:
            if deadline is not None:
                raise
            logger.warning(f"Keeping ODPS sessions alive failed: {exc}")
            healthy = False
        interval = (
            ODPS_READ_SESSION_REFRESH_INTERVAL
            if healthy
            else _ODPS_SESSION_RETRY_INTERVAL
        )
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.info("ODPS session keeper reached its duration limit")
                return
            interval = min(interval, remaining)
        time.sleep(interval)


class OdpsDataset(BaseDataset):
    """Dataset for reading data in Odps(Maxcompute).

    Args:
        data_config (DataConfig): an instance of DataConfig.
        features (list): list of features.
        input_path (str): data input path.
        auto_keep_alive (bool): run a keep-alive daemon for locally created
            sessions.
        session_manifest (str): shared NAS path containing the pinned session IDs,
            overriding the mode's environment variable. An empty string disables
            attaching.
    """

    def __init__(
        self,
        data_config: data_pb2.DataConfig,
        features: List[BaseFeature],
        input_path: str,
        auto_keep_alive: bool = True,
        session_manifest: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(data_config, features, input_path, **kwargs)
        if session_manifest is None:
            session_manifest = os.environ.get(
                f"TZREC_ODPS_{self._mode.name}_SESSION_MANIFEST"
            )
        # pyre-ignore [29]
        self._reader = OdpsReader(
            input_path,
            self._batch_size,
            list(self._selected_input_names) if self._selected_input_names else None,
            self._drop_remainder,
            shuffle=self._data_config.shuffle and self._mode == Mode.TRAIN,
            shuffle_buffer_size=self._data_config.shuffle_buffer_size,
            is_orderby_partition=self._data_config.is_orderby_partition,
            quota_name=self._data_config.odps_data_quota_name,
            compression=self._data_config.odps_data_compression,
            sample_cost_field=self._data_config.sample_cost_field,
            batch_cost_size=self._data_config.batch_cost_size,
            min_batch_size=self._min_batch_size,
            equalize_rank_steps=self._mode != Mode.PREDICT,
            init_session_threads=max(self._data_config.num_workers, 1),
            session_manifest=session_manifest or None,
            auto_keep_alive=auto_keep_alive,
        )


# per reader process: one account and one client per table identity
_ODPS_ACCOUNT: Optional[Any] = None
_ODPS_CLIENTS: Dict[Tuple[str, Optional[str], str, str], Any] = {}


def _get_odps_client(input_path: str, quota_name: str) -> Any:
    """Create or reuse this process's storage client for a table and quota."""
    global _ODPS_ACCOUNT
    project, table_name, _, schema = _parse_table_path(input_path)
    key = (project, schema, table_name, quota_name)
    client = _ODPS_CLIENTS.get(key)
    if client is not None:
        return client
    if _ODPS_ACCOUNT is None:
        _ODPS_ACCOUNT = _create_odps_account()
    account, endpoint = _ODPS_ACCOUNT
    _, client = _create_storage_client(input_path, account, endpoint, quota_name)
    _ODPS_CLIENTS[key] = client
    return client


def _read_sample_batches(
    input_path: str,
    quota_name: str,
    session_id: str,
    intervals: List[Tuple[int, int]],
    source_prefix: str,
    batch_size: int,
    compression: Any,
) -> Iterator[pa.RecordBatch]:
    """Read assigned row intervals of one restored ODPS session.

    The child process creates its own storage client and reuses the session
    created (or restored) by the trainer process.

    Args:
        input_path: odps table path owning the session.
        quota_name: storage api quota name.
        session_id: batch scan session id.
        intervals: absolute (start, end) row intervals of this task.
        source_prefix: checkpoint source id prefix.
        batch_size: rows per read request.
        compression: storage api compression type.

    Yields:
        ODPS record batches with checkpoint metadata.
    """
    os.environ["STORAGE_API_QUOTA_NAME"] = quota_name
    client = _get_odps_client(input_path, quota_name)
    sess_req = SessionRequest(session_id=session_id)
    for start, end in intervals:
        yield from _reader_iter(
            client,
            sess_req,
            batch_size,
            compression,
            start,
            end,
            f"{source_prefix}:{start}",
        )


class OdpsReader(BaseReader):
    """Odps(Maxcompute) reader class.

    Args:
        input_path (str): data input path.
        batch_size (int): batch size.
        selected_cols (list): columns to read. Defaults to all data and partition
            columns.
        drop_remainder (bool): drop last batch, same as min_batch_size=batch_size.
        shuffle (bool): shuffle data or not.
        shuffle_buffer_size (int): buffer size for shuffle.
        is_orderby_partition (bool): read data order by table partitions or not.
        quota_name (str): storage api quota name.
        compression (str):  storage api data compression name.
        sample_cost_field (str): sample cost field name.
        batch_cost_size (int): batch cost limit size.
        init_session_threads (int): threads per rank to create read sessions and
            fetch their record counts.
        session_manifest (str): shared NAS path containing the pinned session IDs.
        auto_keep_alive (bool): run a daemon for locally created sessions.
        min_batch_size (int): drop a final batch with fewer rows, 0 disables.
        equalize_rank_steps (bool): make every rank yield the same number of batches.
    """

    def __init__(
        self,
        input_path: str,
        batch_size: int,
        selected_cols: Optional[List[str]] = None,
        drop_remainder: bool = False,
        shuffle: bool = False,
        shuffle_buffer_size: int = 32,
        is_orderby_partition: bool = False,
        quota_name: str = "pay-as-you-go",
        compression: str = "LZ4_FRAME",
        sample_cost_field: Optional[str] = None,
        batch_cost_size: Optional[int] = None,
        init_session_threads: int = 1,
        session_manifest: Optional[str] = None,
        auto_keep_alive: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            input_path,
            batch_size,
            selected_cols,
            drop_remainder,
            shuffle,
            shuffle_buffer_size,
            sample_cost_field=sample_cost_field,
            batch_cost_size=batch_cost_size,
            **kwargs,
        )
        self._pg = dist_util.get_dataset_process_group(self._world_size)
        self._is_orderby_partition = is_orderby_partition
        self._init_session_threads = init_session_threads
        self._session_manifest = session_manifest
        self._quota_name = quota_name
        self._compression = _get_compression_type(compression)
        os.environ["STORAGE_API_QUOTA_NAME"] = quota_name

        self._account, self._odps_endpoint = _create_odps_account()
        self._proj_to_o = {}
        self._input_to_cli = {}
        self._input_to_sess = {}
        self._sess_row_counts: Dict[str, int] = {}
        # sessions kept alive by the rank-0 keep-alive thread
        self._sess_id_to_cli: Dict[str, StorageApiArrowClient] = {}
        self._init_client()

        schema = self._input_to_cli[self._input_path.split(",")[0]].table.schema
        selected = set(self._selected_cols or [])
        data_columns = [
            c for c in schema.simple_columns if not selected or c.name in selected
        ]
        partition_columns = [
            c for c in schema.partitions or [] if not selected or c.name in selected
        ]
        self._data_cols = [c.name for c in data_columns]
        self._partition_cols = [c.name for c in partition_columns]
        fields = []
        for column in data_columns + partition_columns:
            column_type = str(column.type).upper()
            if column_type not in TYPE_TABLE_TO_PA:
                raise ValueError(
                    f"column [{column.name}] with dtype {column.type} "
                    "is not supported now."
                )
            fields.append(pa.field(column.name, TYPE_TABLE_TO_PA[column_type]))
        self._schema = pa.schema(fields)
        self._init_session()
        if self._rank == 0 and auto_keep_alive and self._session_manifest is None:
            threading.Thread(
                target=_keep_sessions_alive,
                args=(self._sess_id_to_cli,),
                daemon=True,
            ).start()

    @property
    def schema(self) -> pa.Schema:
        """Table schema."""
        return self._schema

    def configure_segments(self, partition_keys: List[str], interval: int) -> None:
        """Plan ordered day or hour groups, retaining input order within a group."""
        if not self._is_orderby_partition:
            raise ValueError("Partition checkpoints require is_orderby_partition=true")
        if interval <= 0 or len(partition_keys) not in (1, 2):
            raise ValueError(
                "Partition checkpoints require a positive interval and "
                "one date key, optionally followed by an hour key"
            )
        if self._pg is not None:
            plan = (self._input_path, partition_keys, interval)
            plans: List[Any] = [None] * self._world_size
            dist.all_gather_object(plans, plan, group=self._pg)
            if any(other != plan for other in plans):
                raise ValueError("ODPS partition plans differ across ranks")

        groups: Dict[str, List[Tuple[str, int, str]]] = {}
        seen = set()
        for path in self._input_path.split(","):
            project, table, partitions, schema = _parse_table_path(path)
            if not partitions:
                raise ValueError(f"Expected explicit ODPS partitions in {path}")
            for idx, spec in enumerate(partitions):
                fields = dict(part.split("=", 1) for part in spec.split("/"))
                identity = (project, schema, table, tuple(sorted(fields.items())))
                if identity in seen:
                    raise ValueError(f"Duplicate ODPS partition: {table}/{spec}")
                seen.add(identity)
                try:
                    day = fields[partition_keys[0]]
                    if len(day) != 8 or not day.isdecimal():
                        raise ValueError("expected YYYYMMDD")
                    date.fromisoformat(day)
                    if len(partition_keys) == 2:
                        hour = fields[partition_keys[1]]
                        if len(hour) != 2 or not hour.isdecimal() or int(hour) > 23:
                            raise ValueError("expected hour 00-23")
                except (KeyError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid partition {spec} for keys {partition_keys}: {exc}"
                    ) from exc
                label = "/".join(f"{key}={fields[key]}" for key in partition_keys)
                groups.setdefault(label, []).append((path, idx, f"{table}/{spec}"))

        labels = sorted(groups)
        self.segments = []
        self._segment_sources: List[List[Tuple[str, int, str]]] = []
        for start in range(0, len(labels), interval):
            chunk = labels[start : start + interval]
            self.segments.append(chunk[-1])
            self._segment_sources.append(
                [ref for label in chunk for ref in groups[label]]
            )
        self._next_segment_idx = 0

    def _sources(
        self, refs: Optional[List[Tuple[str, int, str]]] = None
    ) -> List[Tuple[str, int, str, SessionRequest, str]]:
        """Sessions in read order: (prefix, rows, input_path, request, name)."""
        sources = []
        if refs is not None:
            for path, idx, name in refs:
                req = self._input_to_sess[path][idx]
                sid = req.session_id
                sources.append((sid, self._sess_row_counts[sid], path, req, name))
            return sources

        for input_path in self._input_path.split(","):
            _, table_name, partitions, _ = _parse_table_path(input_path)
            for sess_idx, sess_req in enumerate(self._input_to_sess[input_path]):
                name = table_name
                if self._is_orderby_partition and partitions is not None:
                    name = f"{table_name}/{partitions[sess_idx]}"
                sources.append(
                    (
                        f"{input_path}#{sess_idx}#{sess_req.session_id}",
                        self._sess_row_counts[sess_req.session_id],
                        input_path,
                        sess_req,
                        name,
                    )
                )
        return sources

    def create_read_plan(
        self, rank: int, world_size: int, num_readers: int
    ) -> ReadPlan:
        """Build this rank's ODPS read plan.

        Each reader is planned as one of this rank's local workers, so the
        rank-step alignment and tail trimming are exactly the BATCH path's.
        Only session ids travel to the reader processes; each reader process
        creates its own storage client.

        Args:
            rank: this process's rank.
            world_size: number of ranks.
            num_readers: number of reader processes on this rank.

        Returns:
            a finite read plan.
        """
        sources = self._sources()

        tasks = []
        planned_rows = 0
        for reader_id in range(num_readers):
            plan = self._worker_intervals(
                [(prefix, rows) for prefix, rows, _, _, _ in sources],
                rank * num_readers + reader_id,
                num_readers * world_size,
                world_size,
            )
            for (prefix, _, input_path, sess_req, _), intervals in zip(sources, plan):
                planned_rows += sum(end - start for start, end in intervals)
                if not intervals:
                    continue
                tasks.append(
                    ReadTask(
                        fn=_read_sample_batches,
                        kwargs=dict(
                            input_path=input_path,
                            quota_name=self._quota_name,
                            session_id=sess_req.session_id,
                            intervals=intervals,
                            source_prefix=prefix,
                            batch_size=self._batch_size,
                            compression=self._compression,
                        ),
                        reader_id=reader_id,
                    )
                )
        return ReadPlan(
            tasks=tasks,
            schema=make_sample_table_schema(self._schema),
            is_finite=True,
            planned_rows=planned_rows,
            num_readers=num_readers,
        )

    def _init_client(self) -> None:
        """Init storage api client."""
        clients = {}
        for input_path in self._input_path.split(","):
            project, table_name, _, schema = _parse_table_path(input_path)
            key = (project, schema, table_name)
            if key not in clients:
                o, client = _create_storage_client(
                    input_path,
                    self._account,
                    self._odps_endpoint,
                    self._quota_name,
                    o=self._proj_to_o.get((project, schema)),
                )
                self._proj_to_o[(project, schema)] = o
                clients[key] = client
            self._input_to_cli[input_path] = clients[key]

    def _scan_spec(self) -> Dict[str, Any]:
        """Describe the scan configuration recorded in the session manifest."""
        return {
            "endpoint": self._odps_endpoint.rstrip("/"),
            "quota": self._quota_name,
            "order_by_partition": self._is_orderby_partition,
            "columns": [[f.name, str(f.type)] for f in self._schema],
        }

    def session_manifest(self) -> Dict[str, Any]:
        """Export the versioned scan configuration and ordered session IDs."""
        return {
            "version": _MANIFEST_VERSION,
            "scan": self._scan_spec(),
            "sessions": {
                path: [
                    {"partitions": partitions, "id": request.session_id}
                    for partitions, request in zip(
                        self._partition_groups(path), self._input_to_sess[path]
                    )
                ]
                for path in self._input_path.split(",")
            },
        }

    def _partition_groups(self, input_path: str) -> List[Optional[List[str]]]:
        """Return one partition selection per scan session, in read order."""
        _, _, partitions, _ = _parse_table_path(input_path)
        if self._is_orderby_partition and partitions is not None:
            return [[p] for p in partitions]
        return [partitions]

    def _check_session_columns(self, sid: str, resp: TableBatchScanResponse) -> None:
        """Check the projected data and partition columns of a reused session."""
        schema = resp.data_schema
        if schema is None:
            return
        for columns, expected in (
            (schema.data_columns, self._data_cols),
            (schema.partition_columns, self._partition_cols),
        ):
            names = [c.name for c in columns or []]
            if set(names) != set(expected):
                raise ValueError(
                    f"ODPS session {sid} column mismatch: {names} != {expected}"
                )

    def _load_session_manifest(self, path: str) -> Dict[str, List[Tuple[str, int]]]:
        """Validate a versioned manifest and check the requested sessions."""
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f)
        version = manifest.get("version") if isinstance(manifest, dict) else None
        if version != _MANIFEST_VERSION:
            raise ValueError(f"Unsupported ODPS session manifest version: {version!r}")
        scan = manifest.get("scan")
        spec = self._scan_spec()
        if scan != spec:
            fields = [
                k for k in spec if not isinstance(scan, dict) or scan.get(k) != spec[k]
            ]
            raise ValueError(f"ODPS session manifest scan mismatch: {fields}")
        pinned = manifest.get("sessions")
        if not isinstance(pinned, dict):
            raise ValueError("ODPS session manifest has incorrect input paths")
        candidates: Dict[
            Tuple[str, Optional[str], str, Optional[Tuple[str, ...]]],
            List[Dict[str, Any]],
        ] = {}
        for manifest_path, entries in pinned.items():
            if not isinstance(entries, list):
                raise ValueError(
                    f"ODPS session manifest has invalid entries for {manifest_path}"
                )
            project, table_name, _, schema = _parse_table_path(manifest_path)
            for entry in entries:
                if not isinstance(entry, dict):
                    raise ValueError(f"Invalid ODPS session entry: {entry!r}")
                ep = entry.get("partitions")
                if ep is not None and (
                    not isinstance(ep, list) or not all(isinstance(x, str) for x in ep)
                ):
                    raise ValueError(
                        f"ODPS session manifest partition mismatch: {manifest_path}"
                    )
                key = (project, schema, table_name, None if ep is None else tuple(ep))
                candidates.setdefault(key, []).append(entry)
        paths = self._input_path.split(",")
        seen = set()
        ids_by_path: Dict[str, List[str]] = {}
        for p in paths:
            project, table_name, _, schema = _parse_table_path(p)
            ids = []
            for group in self._partition_groups(p):
                key = (
                    project,
                    schema,
                    table_name,
                    None if group is None else tuple(group),
                )
                matches = candidates.get(key, [])
                if not matches:
                    raise ValueError(
                        f"ODPS session manifest is missing session for {p} "
                        f"(partitions={group})"
                    )
                if len(matches) > 1:
                    raise ValueError(
                        f"ODPS session manifest has multiple sessions for {p} "
                        f"(partitions={group})"
                    )
                sid = matches[0].get("id")
                if not isinstance(sid, str) or not sid:
                    raise ValueError(f"Invalid ODPS session ID: {sid!r}")
                if sid in seen:
                    raise ValueError(f"Duplicate ODPS session {sid} in {path}")
                seen.add(sid)
                ids.append(sid)
            ids_by_path[p] = ids
        sessions: Dict[str, List[Tuple[str, int]]] = {}
        with ThreadPoolExecutor(self._init_session_threads) as executor:
            for p in paths:
                ids = ids_by_path[p]
                responses = list(
                    executor.map(
                        partial(_check_read_session, self._input_to_cli[p]), ids
                    )
                )
                sessions[p] = []
                for sid, resp in zip(ids, responses):
                    self._check_session_columns(sid, resp)
                    sessions[p].append((sid, resp.record_count))
        return sessions

    def _attach_sessions(self, path: str) -> Dict[str, List[Tuple[str, int]]]:
        """Validate once on rank zero, then broadcast the sessions and row counts."""
        message: List[Any] = [None, None]
        if self._rank == 0:
            try:
                message[0] = self._load_session_manifest(path)
            except Exception as exc:
                if self._pg is None:
                    raise
                message[1] = f"{type(exc).__name__}: {exc}"
        if self._pg is not None:
            dist.broadcast_object_list(message, src=0, group=self._pg)
        if message[1] is not None:
            raise RuntimeError(f"Cannot attach ODPS sessions from {path}: {message[1]}")
        sessions = message[0]
        if self._rank == 0:
            for p in self._input_path.split(","):
                logger.info(
                    f"Attached ODPS sessions for {p}: {[sid for sid, _ in sessions[p]]}"
                )
        return sessions

    def _create_sessions(self) -> Dict[str, List[Tuple[str, int]]]:
        """Create the read sessions owned by this reader process."""
        created: Dict[str, List[Tuple[str, int]]] = {}
        for input_path in self._input_path.split(","):
            client = self._input_to_cli[input_path]
            groups = self._partition_groups(input_path)
            # every rank creates a strided slice of the sessions, then all gather
            rank_groups = groups[self._rank :: self._world_size]
            with ThreadPoolExecutor(max_workers=self._init_session_threads) as executor:
                sessions = list(
                    executor.map(
                        partial(
                            _create_read_session,
                            client,
                            self._data_cols,
                            self._partition_cols,
                        ),
                        rank_groups,
                    )
                )
            if self._pg is not None:
                sessions_list: List[Any] = [None] * self._world_size
                dist.all_gather_object(sessions_list, sessions, group=self._pg)
                sessions = [
                    sessions_list[i % self._world_size][i // self._world_size]
                    for i in range(len(groups))
                ]
            created[input_path] = sessions
        return created

    def _init_session(self) -> None:
        """Create or attach the read sessions and register their metadata."""
        if self._session_manifest is not None:
            input_to_sessions = self._attach_sessions(self._session_manifest)
        else:
            input_to_sessions = self._create_sessions()
        for input_path, sessions in input_to_sessions.items():
            client = self._input_to_cli[input_path]
            self._input_to_sess[input_path] = [
                SessionRequest(session_id=sid) for sid, _ in sessions
            ]
            self._sess_row_counts.update(sessions)
            self._sess_id_to_cli.update((sid, client) for sid, _ in sessions)

    def _restore_sessions(self, checkpoint_state: Dict[str, int]) -> None:
        """Restore ODPS sessions from checkpoint state.

        Parses session ids and their positions from checkpoint keys, validates the
        sessions are still active and puts each one back at its own position, so
        partitions that never produced a key (e.g. empty ones) keep the freshly
        created session at their own index. Keys of unknown input paths are skipped
        with a warning. Raises RuntimeError if a key of a current input path has no
        session index (written by an older version), if an index exceeds the current
        number of partition sessions, or if any session is expired/invalid. When a
        manifest is attached, checkpoint keys must match its pinned sessions and no
        session is re-created.

        Checkpoint key format: "{input_path}#{sess_idx}#{session_id}:{start}"

        Args:
            checkpoint_state: Checkpoint state dict mapping source_key to row index.
        """
        parsed = []  # (input_path, session index, session id)
        for key in checkpoint_state.keys():
            prefix, sep, _ = key.rpartition(":")
            if not sep:
                continue
            input_and_idx, sep, session_id = prefix.rpartition("#")
            if not sep:
                continue
            input_path, sep, sess_idx = input_and_idx.rpartition("#")
            if not sep or not sess_idx.isdigit():
                # "{input_path}#{session_id}" key of an older version
                input_path, sess_idx = input_and_idx, "-1"
            parsed.append((input_path, int(sess_idx), session_id))

        if self._session_manifest is not None:
            for input_path, sess_idx, session_id in parsed:
                sessions = self._input_to_sess.get(input_path, [])
                if not (
                    0 <= sess_idx < len(sessions)
                    and sessions[sess_idx].session_id == session_id
                ):
                    raise RuntimeError(
                        "Checkpoint conflicts with ODPS session manifest: "
                        f"{input_path}#{sess_idx}#{session_id}"
                    )
            return

        sess_by_input: Dict[str, Dict[int, str]] = {}  # {input_path: {idx: sess_id}}
        for input_path, sess_idx, session_id in parsed:
            sess_by_input.setdefault(input_path, {})[sess_idx] = session_id

        for input_path, idx_to_sess in sess_by_input.items():
            if input_path not in self._input_to_sess:
                logger.warning(
                    f"Checkpoint contains unknown input_path: {input_path}. "
                    "Input paths may have changed since checkpoint was saved."
                )
                continue
            client = self._input_to_cli[input_path]
            sess_reqs = list(self._input_to_sess[input_path])

            for sess_idx, session_id in idx_to_sess.items():
                if sess_idx < 0:
                    raise RuntimeError(
                        f"Cannot resume from checkpoint: ODPS session {session_id} "
                        f"for {input_path} has no session index, the checkpoint was "
                        "written by an older TorchEasyRec version. "
                        "Please restart training from scratch."
                    )
                if sess_idx >= len(sess_reqs):
                    raise RuntimeError(
                        f"Cannot resume from checkpoint: ODPS session {session_id} "
                        f"for {input_path} has index {sess_idx} but only "
                        f"{len(sess_reqs)} partition sessions exist now. "
                        "Please restart training from scratch."
                    )
                sess_req = SessionRequest(session_id=session_id)
                try:
                    resp = client.get_read_session(sess_req)
                    if resp.session_status == SessionStatus.EXPIRED:
                        raise RuntimeError(
                            f"Cannot resume from checkpoint: ODPS session {session_id} "
                            f"for {input_path} has expired. Row order may have changed."
                            " Please restart training from scratch."
                        )
                    self._check_session_columns(session_id, resp)
                    sess_reqs[sess_idx] = sess_req
                    self._sess_row_counts[session_id] = resp.record_count
                    # keep a restored session alive for the whole run, like a
                    # freshly created one
                    self._sess_id_to_cli[session_id] = client
                except ODPSError as e:
                    raise RuntimeError(
                        f"Cannot resume from checkpoint: ODPS session {session_id} "
                        f"for {input_path} is invalid. Error: {e}. "
                        "Please restart training from scratch."
                    ) from e
            self._input_to_sess[input_path] = sess_reqs

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        """Restore row offsets or trim completed segments before starting workers.

        Args:
            state: completed partition label or per-source row offsets.
        """
        if self.segments is not None and state:
            completed = state.get("completed_partition")
            if not completed or completed not in self.segments:
                raise ValueError(
                    f"Checkpoint partition {completed} is not a segment end"
                )
            start = self.segments.index(completed) + 1
            if start == len(self.segments):
                raise ValueError(
                    "No remaining partitions in the resumed training input"
                )
            self.segments = self.segments[start:]
            self._segment_sources = self._segment_sources[start:]
            return
        super().load_state_dict(state)
        if state:
            self._restore_sessions(state)

    def to_batches(
        self, worker_id: int = 0, num_workers: int = 1, world_size: Optional[int] = None
    ) -> Iterator[Dict[str, pa.Array]]:
        """Get batch iterator."""
        if self.segments is None:
            sessions = self._sources()
        else:
            # Each persistent worker advances once per pass, even with no rows.
            sessions = self._sources(self._segment_sources[self._next_segment_idx])
            self._next_segment_idx += 1
            if worker_id == 0:
                logger.info(
                    f"Reading segment {sessions[0][-1]} through {sessions[-1][-1]} "
                    f"({sum(s[1] for s in sessions)} input rows)"
                )
        plan = self._worker_intervals(
            [(prefix, rows) for prefix, rows, _, _, _ in sessions],
            worker_id,
            num_workers,
            world_size,
        )

        def _combined_reader() -> Iterator[pa.RecordBatch]:
            for i, ((prefix, _, input_path, sess_req, name), intervals) in enumerate(
                zip(sessions, plan)
            ):
                client = self._input_to_cli[input_path]
                if worker_id == 0 and any(start < end for start, end in intervals):
                    logger.info(f"Reading {name} ({i + 1}/{len(sessions)})")
                for start, end in intervals:
                    if start >= end:
                        continue
                    yield from _reader_iter(
                        client,
                        sess_req,
                        self._batch_size,
                        self._compression,
                        start,
                        end,
                        None if self.segments is not None else f"{prefix}:{start}",
                    )

        batches = self._arrow_reader_iter(_combined_reader())
        if self.segments is None:
            yield from batches
        else:
            rows = 0
            for batch in batches:
                rows += len(next(iter(batch.values())))
                yield batch
            logger.info(
                f"Worker {worker_id} yielded {rows} rows through {sessions[-1][-1]}"
            )


class OdpsWriter(BaseWriter):
    """Odps(Maxcompute) writer class.

    Args:
        output_path (str): data output path.
        quota_name (str): storage api quota name.
        world_size (int, optional): number of ranks sharing a write session.
            Defaults to WORLD_SIZE. Use 1 for rank-zero-only writing without
            cross-rank communication.
    """

    def __init__(
        self,
        output_path: str,
        quota_name: str = "pay-as-you-go",
        world_size: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(output_path)
        self._pg = dist_util.get_dataset_process_group(world_size)
        self._account, self._odps_endpoint = _create_odps_account()
        self._quota_name = quota_name
        os.environ["STORAGE_API_QUOTA_NAME"] = quota_name

        self._project, self._table_name, partitions, schema = _parse_table_path(
            output_path
        )
        if partitions is None:
            self._partition_spec = None
        else:
            self._partition_spec = partitions[0]
        self._o = ODPS(
            account=self._account,
            project=self._project,
            endpoint=self._odps_endpoint,
            schema=schema,
        )
        self._client = None
        self._sess_req = None
        self._writer = None

    def _create_table(
        self, output_dict: OrderedDict[str, Union[pa.Array, pa.ChunkedArray]]
    ) -> None:
        """Create output table."""
        if not self._o.exist_table(self._table_name):
            schemas = []
            for k, v in output_dict.items():
                schemas.append(f"{k} {_type_pa_to_table(v.type)}")
            schema = ",".join(schemas)
            if self._partition_spec:
                pt_schemas = []
                for pt_spec in self._partition_spec.split("/"):
                    pt_name = pt_spec.split("=")[0]
                    pt_schemas.append(f"{pt_name} STRING")
                schema = (schema, ",".join(pt_schemas))
            table_kwargs = {}
            if "ODPS_TABLE_LIFECYCLE" in os.environ:
                table_kwargs["lifecycle"] = int(os.environ["ODPS_TABLE_LIFECYCLE"])
            self._o.create_table(
                self._table_name,
                schema,
                hints={"odps.sql.type.system.odps2": "true"},
                **table_kwargs,
            )

    def _create_partition(self) -> None:
        """Create output partition."""
        if self._partition_spec:
            t = self._o.get_table(self._table_name)
            partition_spec = self._partition_spec.replace("/", ",")
            if not t.exist_partition(partition_spec):
                t.create_partition(partition_spec, if_not_exists=True)

    def _init_writer(self) -> None:
        """Initialize table writer."""
        self._client = StorageApiArrowClient(
            odps=self._o,
            table=self._o.get_table(self._table_name),
            quota_name=self._quota_name,
        )
        session_id = None
        if int(os.environ.get("RANK", 0)) == 0:
            write_req = TableBatchWriteRequest(
                partition_spec=self._partition_spec, overwrite=True
            )
            write_resp = self._client.create_write_session(write_req)
            session_id = write_resp.session_id
            object_list = [session_id]
        else:
            object_list = [None]
        if self._pg is not None:
            dist.broadcast_object_list(object_list, group=self._pg)
        session_id = object_list[0]
        self._sess_req = SessionRequest(session_id=session_id)
        while True:
            sess_resp = self._client.get_write_session(self._sess_req)
            if sess_resp.session_status == SessionStatus.INIT:
                time.sleep(1)
                continue
            break
        row_req = WriteRowsRequest(
            session_id=sess_resp.session_id, block_number=int(os.environ.get("RANK", 0))
        )
        self._writer = self._client.write_rows_arrow(row_req)

    def _wait_init_table(self) -> None:
        """Wait table and partition ready."""
        while True:
            if not self._o.exist_table(self._table_name):
                time.sleep(1)
                continue
            t = self._o.get_table(self._table_name)
            if self._partition_spec:
                partition_spec = self._partition_spec.replace("/", ",")
                if not t.exist_partition(partition_spec):
                    time.sleep(1)
                    continue
            break

    def write(
        self, output_dict: OrderedDict[str, Union[pa.Array, pa.ChunkedArray]]
    ) -> None:
        """Write a batch of data."""
        if not self._lazy_inited:
            if int(os.environ.get("RANK", 0)) == 0:
                self._create_table(output_dict)
                self._create_partition()
            else:
                self._wait_init_table()
            self._init_writer()
            self._lazy_inited = True
        output_arrays = self._flatten_chunked_arrays(output_dict)
        record_batch = pa.RecordBatch.from_arrays(
            output_arrays,
            list(output_dict.keys()),
        )
        self._writer.write(record_batch)

    def close(self) -> None:
        """Close and commit data."""
        if self._writer is not None:
            commit_msg, _ = self._writer.finish()
            if self._pg is not None:
                if int(os.environ.get("RANK", 0)) == 0:
                    commit_msgs = [None for _ in range(self._pg.size())]
                else:
                    commit_msgs = None
                dist.gather_object(commit_msg, commit_msgs, group=self._pg)
            else:
                commit_msgs = [commit_msg]
            if int(os.environ.get("RANK", 0)) == 0:
                resp = self._client.commit_write_session(self._sess_req, commit_msgs)
                while resp.status == Status.WAIT:
                    time.sleep(1)
                    resp = self._client.get_write_session(self._sess_req)
                while resp.session_status == SessionStatus.COMMITTING:
                    time.sleep(1)
                    resp = self._client.get_write_session(self._sess_req)
                if resp.session_status != SessionStatus.COMMITTED:
                    raise RuntimeError(
                        f"Fail to commit write session: {self._sess_req.session_id}, "
                        f"status: {resp.status}, session_status: {resp.session_status}."
                    )
        elif self._pg is not None:
            raise RuntimeError(
                f"Writer on Rank[{os.environ.get('RANK', 0)}] has no "
                "data, please check your input data."
            )
        super().close()
