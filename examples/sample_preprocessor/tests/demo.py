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

"""Run both duration features through TZRec's Parquet reader and FG."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from tzrec.constant import Mode
from tzrec.datasets.dataset import create_dataloader
from tzrec.features.feature import create_features
from tzrec.utils.config_util import load_pipeline_config
from tzrec.utils.logging_util import logger


def main() -> None:
    """Check the selected plugin in training, evaluation and prediction."""
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["python", "cpp"])
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    config_path = Path(__file__).resolve().parents[1] / "config" / "duration.config"
    table = pa.table(
        {
            "request_id": ["r1", "r2", "r3"],
            "duration": [None, 3, 8],
            "click": [1, 0, 0],
        }
    )
    with TemporaryDirectory() as directory:
        if args.engine == "cpp":
            cpp_config = Path(directory) / "cpp.config"
            cpp_config.write_text(
                config_path.read_text().replace(
                    "sample_preprocessor.python.duration.PyDuration",
                    "sample_preprocessor.cpp.duration.CppDuration",
                )
            )
            config_path = cpp_config
        cfg = load_pipeline_config(str(config_path))
        data = cfg.data_config
        data.num_workers = args.workers
        features = create_features(list(cfg.feature_configs), fg_mode=data.fg_mode)
        train = str(Path(directory) / "train.parquet")
        predict = str(Path(directory) / "predict.parquet")
        pq.write_table(table, train)
        pq.write_table(table.drop(["click"]), predict)
        for mode in (Mode.TRAIN, Mode.EVAL, Mode.PREDICT):
            predicting = mode == Mode.PREDICT
            loader = create_dataloader(
                data,
                features,
                predict if predicting else train,
                mode=mode,
                reserved_columns=["request_id"] if predicting else None,
            )
            batch = next(loader.get_iterator())
            tensors = batch.to_dict()
            values = tensors["duration_filled.values"].reshape(-1).tolist()
            flags = tensors["has_watch.values"].reshape(-1).tolist()
            assert values == [0, 3, 8] and flags == [0, 0, 1]
            if predicting:
                assert not batch.labels
                assert batch.reserves.get().to_pydict() == {
                    "request_id": ["r1", "r2", "r3"]
                }
            else:
                assert batch.labels["click"].tolist() == [1, 0, 0]
            logger.info("%s %s PASS: %s %s", args.engine, mode.name, values, flags)


if __name__ == "__main__":
    main()
