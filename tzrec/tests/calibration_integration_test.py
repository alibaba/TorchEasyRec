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

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from pyarrow import dataset as ds
from torch.distributed.checkpoint import FileSystemReader, save

from tzrec.calibration.artifact import load_prediction_calibrator
from tzrec.main import _create_features, _create_model
from tzrec.models.model import ScriptWrapper
from tzrec.tests import utils
from tzrec.utils import config_util
from tzrec.utils.state_dict_util import init_parameters
from tzrec.utils.test_util import ci_resources, make_test_dir, mark_ci_scope

_CALIBRATION = """
calibrators {
  prediction_name: "probs" label_name: "label" smoothed_isotonic { num_bins: 128 }
}
calibrators {
  prediction_name: "probs" label_name: "label" output_name: "calibrated_click_space"
  task_space_indicator_label: "label" smoothed_isotonic {}
}
"""


@ci_resources(slots=1)
class CalibrationIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(make_test_dir()).resolve()
        cls.addClassCleanup(shutil.rmtree, cls.root)
        cfg = utils.load_config_for_test(
            "tzrec/tests/configs/sample_shuffle_mock.config",
            str(cls.root),
            user_id="id",
            num_rows=1040,
        )
        cfg.data_config.shuffle = False
        cfg.export_config.cuda_matmul_allow_tf32 = False
        cfg.export_config.cudnn_allow_tf32 = False
        cfg.data_config.ClearField("shuffle_mode")
        cfg.feature_configs[0].id_feature.expression = "item:id"
        cls.pipeline = str(cls.root / "pipeline.config")
        config_util.save_message(cfg, cls.pipeline)
        features = _create_features(list(cfg.feature_configs), cfg.data_config)
        model = ScriptWrapper(
            _create_model(
                cfg.model_config, features, list(cfg.data_config.label_fields)
            )
        )
        init_parameters(model, torch.device("cpu"))
        cls.ckpt = str(Path(cfg.model_dir) / "model.ckpt-0")
        model_path = Path(cls.ckpt) / "model"
        save(model.state_dict(), checkpoint_id=model_path, no_dist=True)
        reader = FileSystemReader(model_path)
        stored = reader.read_metadata().state_dict_metadata
        assert stored and all("prediction_calibrator" not in key for key in stored)

        fit_input = cls.root / "fit.parquet"
        pq.write_table(
            pa.table(
                {"id": list(range(1040, 1565)), "label": [i % 2 for i in range(525)]}
            ),
            fit_input,
        )
        raw_path = str(cls.root / "raw")
        cls._predict_checkpoint(str(fit_input), raw_path, "probs")
        config = cls.root / "calibration.config"
        config.write_text(_CALIBRATION)
        cls.artifact = str(cls.root / "calibration.json")
        cls._run(
            "calibrate",
            "--input_path",
            raw_path + "/*.parquet",
            "--calibration_config_path",
            str(config),
            "--output_path",
            cls.artifact,
            "--batch_size",
            "137",
            ranks=2,
        )
        cls.predict_input = str(cls.root / "holdout.parquet")
        pq.write_table(
            pa.table({"id": list(range(1040)), "label": [i % 2 for i in range(1040)]}),
            cls.predict_input,
        )
        raw_eval = str(cls.root / "eval_raw")
        cls._predict_checkpoint(cls.predict_input, raw_eval, "probs")
        baseline = str(cls.root / "baseline")
        cls._predict_checkpoint(
            cls.predict_input,
            baseline,
            "probs,calibrated_probs,calibrated_click_space",
            calibrated=True,
        )
        cls.expected = cls._table(baseline)
        cls.calibrator, _ = load_prediction_calibrator(cls.artifact)
        np.testing.assert_array_equal(
            cls.expected["probs"], cls._table(raw_eval)["probs"]
        )

    @classmethod
    def _run(
        cls,
        module,
        *args,
        ranks=1,
        cuda=False,
        settings: Optional[Dict[str, str]] = None,
        error=None,
    ):
        env = {
            **os.environ,
            "PYTHONPATH": ".",
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")
            if cuda
            else "",
            "ENABLE_AOT": "0",
            "ENABLE_TRT": "0",
            "USE_DISTRIBUTED_EMBEDDING": "0",
            "INPUT_TILE": "0",
            "QUANT_EMB": "0",
            "QUANT_EC_EMB": "0",
            **(settings or {}),
        }
        env.pop("UNIFIED_AOT", None)
        env.pop("USE_RTP", None)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={ranks}",
                "-m",
                f"tzrec.{module}",
                *args,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if error is not None:
            assert result.returncode != 0 and error in result.stderr, result.stderr[
                -12000:
            ]
        else:
            assert result.returncode == 0, result.stderr[-12000:]

    @classmethod
    def _predict_checkpoint(cls, source, output, columns, calibrated=False):
        options = ["--calibration_path", cls.artifact] if calibrated else []
        cls._run(
            "predict",
            "--pipeline_config_path",
            cls.pipeline,
            "--checkpoint_path",
            cls.ckpt,
            "--predict_input_path",
            source,
            "--predict_output_path",
            output,
            "--reserved_columns",
            "id,label",
            "--output_columns",
            columns,
            *options,
            ranks=2,
        )

    @staticmethod
    def _table(path):
        return ds.dataset(path, format="parquet").to_table().sort_by("id").to_pandas()

    def _export(self, name, settings=None, cuda=False, calibrated=True):
        output = self.root / name
        options = ["--calibration_path", self.artifact] if calibrated else []
        self._run(
            "export",
            "--pipeline_config_path",
            self.pipeline,
            "--checkpoint_path",
            self.ckpt,
            "--export_dir",
            str(output),
            *options,
            settings=settings,
            cuda=cuda,
        )
        audit = output / "calibration.json"
        if calibrated:
            self.assertEqual(audit.read_bytes(), Path(self.artifact).read_bytes())
            audit.unlink()
        else:
            self.assertFalse(audit.exists())
        return output

    def _check_export(self, name, settings=None, cuda=False):
        output = self._export(name, settings, cuda)
        predicted = str(self.root / f"{name}_predictions")
        self._run(
            "predict",
            "--scripted_model_path",
            str(output),
            "--predict_input_path",
            self.predict_input,
            "--predict_output_path",
            predicted,
            "--reserved_columns",
            "id,label",
            cuda=cuda,
        )
        result = self._table(predicted)
        self.assertEqual(len(result), len(self.expected))
        for key in ("id", "label"):
            np.testing.assert_array_equal(result[key], self.expected[key])
        np.testing.assert_allclose(
            result["probs"], self.expected["probs"], rtol=1e-5, atol=1e-5
        )
        for frame in (result, self.expected):
            self._check_transform(
                {
                    key: torch.from_numpy(frame[key].to_numpy().copy())
                    for key in frame
                    if key not in ("id", "label")
                }
            )
        return output

    def _check_transform(self, result):
        expected = self.calibrator({"probs": result["probs"].cpu()})
        for key in ("calibrated_probs", "calibrated_click_space"):
            torch.testing.assert_close(
                result[key].cpu(), expected[key], rtol=1e-5, atol=1e-6
            )

    def test_checkpoint_and_torchscript_export(self):
        output = str(self.root / "calibrated_only")
        self._predict_checkpoint(
            self.predict_input, output, "calibrated_probs", calibrated=True
        )
        frame = self._table(output)
        self.assertEqual(set(frame), {"id", "label", "calibrated_probs"})
        np.testing.assert_array_equal(
            frame["calibrated_probs"], self.expected["calibrated_probs"]
        )
        export = self._check_export("torchscript")
        self._run(
            "predict",
            "--scripted_model_path",
            str(export),
            "--predict_input_path",
            self.predict_input,
            "--predict_output_path",
            str(self.root / "ignored"),
            "--calibration_path",
            self.artifact,
            error="only supported for checkpoint",
        )
        self._run(
            "export",
            "--pipeline_config_path",
            self.pipeline,
            "--export_dir",
            str(self.root / "unsupported"),
            "--calibration_path",
            self.artifact,
            settings={"ENABLE_TRT": "1"},
            error="does not support TensorRT",
        )
        self.assertFalse((self.root / "unsupported").exists())

    @mark_ci_scope("gpu")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_export_backends(self):
        for name, settings in (
            ("split", {"ENABLE_AOT": "1"}),
            ("unified", {"ENABLE_AOT": "2"}),
        ):
            with self.subTest(backend=name):
                self._check_export(name, settings=settings, cuda=True)
        self._check_distributed_export(aot=True)

    def test_distributed_torchscript(self):
        self._check_distributed_export(aot=False)

    def _check_distributed_export(self, aot):
        name = "dense_aot" if aot else "dense_script"
        settings = {
            "USE_DISTRIBUTED_EMBEDDING": "1",
            "INPUT_TILE": "3",
            "ENABLE_AOT": "2" if aot else "0",
        }
        output = self._export(name, settings, cuda=aot)
        if not aot:
            baseline = self._export("dense_baseline", settings, calibrated=False)
            for asset in (
                "dense_meta.json",
                "sparse/sparse_embedding.json",
                "sparse/sparse_embeddings-00-of-01.npz",
            ):
                self.assertEqual(
                    (output / asset).read_bytes(), (baseline / asset).read_bytes()
                )
        groups = json.loads((output / "dense_meta.json").read_text())
        features = json.loads((output / "sparse/sparse_features.json").read_text())
        device = torch.device("cuda:0" if aot else "cpu")
        if aot:
            model = torch._inductor.aoti_load_package(
                str(output / "aoti/aoti_model.pt2")
            )
        else:
            model = torch.jit.load(
                str(output / "scripted_model.pt"), map_location=device
            )
        with np.load(output / "sparse/sparse_embeddings-00-of-01.npz") as tables:
            for size in (1, 7, 71):
                expected = self.expected.iloc[:size]
                ids = expected["id"].to_numpy(dtype=np.int64)
                inputs = {
                    group: torch.from_numpy(
                        np.concatenate(
                            [
                                tables[features[feature]["embedding_name"]][ids]
                                for feature in names
                            ],
                            axis=1,
                        )
                    ).to(device)
                    for group, names in groups.items()
                    if names
                }
                with torch.no_grad():
                    result = model(inputs)
                self._check_transform(result)
                np.testing.assert_allclose(
                    result["probs"].cpu().numpy(),
                    expected["probs"],
                    rtol=1e-5,
                    atol=1e-5,
                )


if __name__ == "__main__":
    unittest.main()
