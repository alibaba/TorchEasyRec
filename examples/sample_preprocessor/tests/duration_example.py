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

"""Check the two duration features on one TorchEasyRec training batch."""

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


def run_example(implementation: str) -> None:
    """Verify that filtering leaves one full batch with aligned features and labels."""
    example_dir = Path(__file__).resolve().parents[1]
    config_path = example_dir / "config" / "duration.config"
    pipeline = load_pipeline_config(str(config_path))
    data_config = pipeline.data_config
    if implementation == "cpp":
        data_config.sample_preprocessor.class_path = (
            "sample_preprocessor.cpp.duration.CppDuration"
        )

    features = create_features(
        list(pipeline.feature_configs),
        fg_mode=data_config.fg_mode,
    )
    samples = pa.table({"duration": [None, -1, 3, 8, 2], "click": [1, 1, 0, 1, 0]})

    with TemporaryDirectory() as directory:
        train_path = Path(directory) / "train.parquet"
        pq.write_table(samples, train_path)
        loader = create_dataloader(
            data_config,
            features,
            str(train_path),
            mode=Mode.TRAIN,
        )
        (batch,) = loader.get_iterator()

    values = batch.to_dict()
    duration_filled = values["duration_filled.values"].flatten().tolist()
    has_watch = values["has_watch.values"].flatten().tolist()
    click = batch.labels["click"].tolist()
    assert len(click) == data_config.batch_size
    assert duration_filled == [0, 3, 8, 2]
    assert has_watch == [0, 0, 1, 0]
    assert click == [1, 0, 1, 0]
    logger.info(
        "%s PASS: duration_filled=%s has_watch=%s click=%s",
        implementation,
        duration_filled,
        has_watch,
        click,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("implementation", choices=["python", "cpp"])
    run_example(parser.parse_args().implementation)
