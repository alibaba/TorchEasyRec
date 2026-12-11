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


import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import pyarrow as pa
from pyarrow import parquet
from torch import distributed as dist

from tzrec.constant import Mode
from tzrec.datasets.dataset import BaseDataset, BaseReader, BaseWriter
from tzrec.datasets.sample_shuffle import ReadPlan, ReadTask, make_sample_table_schema
from tzrec.datasets.utils import (
    inject_checkpoint_metadata,
    list_input_files,
)
from tzrec.features.feature import BaseFeature
from tzrec.protos import data_pb2
from tzrec.utils import dist_util
from tzrec.utils.logging_util import logger


def _reader_iter(
    input_files: List[str],
    batch_size: int,
    parquet_metas: List[parquet.FileMetaData],
    columns: Optional[List[str]],
    start: int,
    end: int,
    worker_id: int,
    source_id: Optional[str] = None,
) -> Iterator[pa.RecordBatch]:
    cnt = 0
    global_row_idx = start  # Track absolute global row index
    for input_file in input_files:
        if cnt >= end:
            break

        metadata = parquet_metas.get(input_file, None)
        if metadata is not None and cnt + metadata.num_rows <= start:
            cnt += metadata.num_rows
            continue
        else:
            row_groups = None
            if metadata is not None:
                i = 0
                for i in range(metadata.num_row_groups):
                    row_group_rows = metadata.row_group(i).num_rows
                    if cnt + row_group_rows <= start:
                        cnt += row_group_rows
                        continue
                    else:
                        break
                row_groups = list(range(i, metadata.num_row_groups))

            parquet_file = parquet.ParquetFile(input_file)
            for batch in parquet_file.iter_batches(
                batch_size, row_groups=row_groups, columns=columns, use_threads=False
            ):
                original_batch_len = len(batch)  # Store before any modification
                if cnt + original_batch_len <= start:
                    logger.debug(
                        f"worker {worker_id} skip batch. start: {start}, "
                        f"end: {end}, cnt: {cnt}, len: {original_batch_len}."
                    )
                elif cnt <= start:
                    logger.debug(
                        f"worker {worker_id} yield start batch. start: {start}, "
                        f"end: {end}, cnt: {cnt}, len: {original_batch_len}."
                    )
                    sliced_batch = batch[start - cnt : end - cnt]
                    if source_id is not None:
                        sliced_batch, global_row_idx = inject_checkpoint_metadata(
                            sliced_batch, source_id, global_row_idx
                        )
                    yield sliced_batch
                elif cnt + original_batch_len > end:
                    sliced_batch = batch[: end - cnt]
                    if source_id is not None:
                        sliced_batch, global_row_idx = inject_checkpoint_metadata(
                            sliced_batch, source_id, global_row_idx
                        )
                    yield sliced_batch
                else:
                    if source_id is not None:
                        batch, global_row_idx = inject_checkpoint_metadata(
                            batch, source_id, global_row_idx
                        )
                    yield batch

                cnt += original_batch_len
                if cnt >= end:
                    break
            parquet_file.close()


def _get_metadata(input_file: str) -> Tuple[str, parquet.FileMetaData]:
    parquet_file = parquet.ParquetFile(input_file)
    metadata = parquet_file.metadata
    parquet_file.close()
    return input_file, metadata


class ParquetDataset(BaseDataset):
    """Dataset for reading data with parquet format.

    Args:
        data_config (DataConfig): an instance of DataConfig.
        features (list): list of features.
        input_path (str): data input path.
    """

    def __init__(
        self,
        data_config: data_pb2.DataConfig,
        features: List[BaseFeature],
        input_path: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(data_config, features, input_path, **kwargs)
        # pyre-ignore [29]
        self._reader = ParquetReader(
            input_path,
            self._batch_size,
            list(self._selected_input_names) if self._selected_input_names else None,
            self._drop_remainder,
            shuffle=self._data_config.shuffle and self._mode == Mode.TRAIN,
            shuffle_buffer_size=self._data_config.shuffle_buffer_size,
            sample_cost_field=self._data_config.sample_cost_field,
            batch_cost_size=self._data_config.batch_cost_size,
            min_batch_size=self._min_batch_size,
            equalize_rank_steps=self._mode != Mode.PREDICT,
        )


class ParquetReader(BaseReader):
    """Parquet reader class.

    Args:
        input_path (str): data input path.
        batch_size (int): batch size.
        selected_cols (list): selection column names.
        drop_remainder (bool): drop last batch, same as min_batch_size=batch_size.
        shuffle (bool): shuffle data or not.
        shuffle_buffer_size (int): buffer size for shuffle.
        rebalance (bool): rebalance parquet rows to equal number for each rank.
        sample_cost_field (str): sample cost field name.
        batch_cost_size (int): batch cost limit size.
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
        rebalance: bool = True,
        sample_cost_field: Optional[str] = None,
        batch_cost_size: Optional[int] = None,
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
        self._rebalance = rebalance

        self._ordered_cols = None
        with (
            dist_util.rank_errors("Open Parquet input", self._pg)
            if self._pg is not None
            else nullcontext()
        ):
            self._input_files = list_input_files(self._input_path, self._pg)
            if len(self._input_files) == 0:
                raise RuntimeError(f"No parquet files exist in {self._input_path}.")

            parquet_file = parquet.ParquetFile(self._input_files[0])
            if self._selected_cols:
                fields = []
                self._ordered_cols = []
                for field in parquet_file.schema_arrow:
                    # pyre-ignore [58]
                    if field.name in selected_cols:
                        fields.append(field)
                        self._ordered_cols.append(field.name)
                self._schema = pa.schema(fields)
            else:
                self._schema = parquet_file.schema_arrow
            parquet_file.close()

        rank = self._rank
        world_size = self._world_size

        # get parquet metadata
        self._parquet_metas = {}
        parquet_metas_per_rank = {}
        self._num_rows = []
        if self._rebalance:
            with (
                dist_util.rank_errors("Read Parquet metadata", self._pg)
                if self._pg is not None
                else nullcontext()
            ):
                with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
                    for k, v in executor.map(
                        _get_metadata,
                        self._input_files[rank::world_size],
                    ):
                        parquet_metas_per_rank[k] = v

            if self._pg is not None:
                parquet_metas_list: List[Any] = [None] * world_size
                dist.all_gather_object(
                    parquet_metas_list, parquet_metas_per_rank, group=self._pg
                )
                for v in parquet_metas_list:
                    self._parquet_metas.update(v)
            else:
                self._parquet_metas = parquet_metas_per_rank

            for input_file in self._input_files:
                self._num_rows.append(self._parquet_metas[input_file].num_rows)

    @property
    def schema(self) -> pa.Schema:
        """Table schema."""
        return self._schema

    def create_read_plan(
        self, rank: int, world_size: int, num_readers: int
    ) -> ReadPlan:
        """Build this rank's parquet read plan.

        Each reader is planned as one of this rank's local workers, so the
        rank-step alignment and tail trimming are exactly the BATCH path's.

        Args:
            rank: this process's rank.
            world_size: number of ranks.
            num_readers: number of reader processes on this rank.

        Returns:
            a finite read plan.

        Raises:
            ValueError: when parquet rebalancing is disabled.
        """
        if not self._rebalance:
            raise ValueError(
                "sample-level shuffle requires parquet rebalance to plan per-rank rows"
            )
        tasks = []
        planned_rows = 0
        for reader_id in range(num_readers):
            intervals = self._worker_intervals(
                [(self._input_path, sum(self._num_rows))],
                rank * num_readers + reader_id,
                num_readers * world_size,
                world_size,
            )[0]
            planned_rows += sum(end - start for start, end in intervals)
            for start, end in intervals:
                tasks.append(
                    ReadTask(
                        fn=_reader_iter,
                        kwargs=dict(
                            input_files=self._input_files,
                            batch_size=self._batch_size,
                            parquet_metas=self._parquet_metas,
                            columns=self._ordered_cols,
                            start=start,
                            end=end,
                            worker_id=reader_id,
                            source_id=f"{self._input_path}:{start}",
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

    def to_batches(
        self, worker_id: int = 0, num_workers: int = 1, world_size: Optional[int] = None
    ) -> Iterator[Dict[str, pa.Array]]:
        """Get batch iterator."""
        if len(self._input_files) == 0:
            return

        worker_intervals = [(0, sys.maxsize)]
        if self._rebalance:
            worker_intervals = self._worker_intervals(
                [(self._input_path, sum(self._num_rows))],
                worker_id,
                num_workers,
                world_size,
            )[0]

        def _combined_reader() -> Iterator[pa.RecordBatch]:
            for start, end in worker_intervals:
                if start >= end:
                    continue
                yield from _reader_iter(
                    self._input_files
                    if self._rebalance
                    else self._input_files[worker_id::num_workers],
                    self._batch_size,
                    self._parquet_metas,
                    self._ordered_cols,
                    start,
                    end,
                    worker_id,
                    source_id=f"{self._input_path}:{start}"
                    if self._rebalance
                    else None,
                )

        yield from self._arrow_reader_iter(_combined_reader())

    def num_files(self) -> Optional[int]:
        """Get number of files in the dataset."""
        if self._rebalance:
            # We will rebalance the Parquet file into num_worker parts,
            # eliminating the need for num_files to determine the number
            # of workers to use.
            return None
        else:
            return len(self._input_files)


class ParquetWriter(BaseWriter):
    """Parquet writer class.

    Args:
        output_path (str): data output path.
    """

    def __init__(self, output_path: str, **kwargs: Any) -> None:
        rank = int(os.environ.get("RANK", 0))
        if rank == 0:
            if not os.path.exists(output_path):
                os.makedirs(output_path)
        else:
            while not os.path.exists(output_path):
                time.sleep(1)
        output_path = os.path.join(output_path, f"part-{rank}.parquet")
        super().__init__(output_path)
        self._writer = None

    def write(
        self, output_dict: OrderedDict[str, Union[pa.Array, pa.ChunkedArray]]
    ) -> None:
        """Write a batch of data."""
        output_arrays = self._flatten_chunked_arrays(output_dict)
        if not self._lazy_inited:
            schema = []
            for k, v in zip(output_dict.keys(), output_arrays):
                schema.append((k, v.type))
            self._writer = parquet.ParquetWriter(
                self._output_path, schema=pa.schema(schema)
            )
            self._lazy_inited = True
        record_batch = pa.RecordBatch.from_arrays(
            output_arrays,
            list(output_dict.keys()),
        )
        self._writer.write(record_batch)

    def close(self) -> None:
        """Close and commit data."""
        if self._writer is not None:
            self._writer.close()
        super().close()
