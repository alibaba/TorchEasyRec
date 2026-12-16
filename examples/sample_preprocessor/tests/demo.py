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

"""Check the plugin's two features on one TZRec training batch."""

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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["python", "cpp"])
    engine = parser.parse_args().engine
    config = Path(__file__).resolve().parents[1] / "config" / "duration.config"
    with TemporaryDirectory() as directory:
        path = Path(directory) / "demo.config"
        text = config.read_text()
        if engine == "cpp":
            text = text.replace(
                "python.duration.PyDuration", "cpp.duration.CppDuration"
            )
        path.write_text(text)
        cfg = load_pipeline_config(str(path))
        data = cfg.data_config
        assert f".{engine}.duration." in data.sample_preprocessor.class_path
        features = create_features(list(cfg.feature_configs), fg_mode=data.fg_mode)
        train = str(Path(directory) / "train.parquet")
        pq.write_table(pa.table({"duration": [None, 3, 8], "click": [1, 0, 0]}), train)
        loader = create_dataloader(data, features, train, mode=Mode.TRAIN)
        batch = next(loader.get_iterator()).to_dict()
        values = batch["duration_filled.values"].flatten().tolist()
        flags = batch["has_watch.values"].flatten().tolist()
        assert values == [0, 3, 8] and flags == [0, 0, 1]
        logger.info("%s PASS: duration_filled=%s has_watch=%s", engine, values, flags)
