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
import math
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from google.protobuf import text_format
from parameterized import parameterized

from tzrec.calibration.artifact import parse_artifact, publish_json
from tzrec.calibration.config import parse_config
from tzrec.calibration.runner import run_calibration
from tzrec.calibration.smoothed_isotonic import SmoothedIsotonicCalibrator
from tzrec.constant import TARGET_REPEAT_INTERLEAVE_KEY
from tzrec.datasets import odps_dataset
from tzrec.modules.piecewise_linear import PiecewiseLinear
from tzrec.protos.calibration_pb2 import SmoothedIsotonicCalibration
from tzrec.utils.test_util import make_test_dir, mark_ci_scope, parameterized_name_func

_SIR = """
calibrators {
  prediction_name: "p"
  label_name: "y"
  smoothed_isotonic { num_bins: 4 }
}
"""
_EXTERNAL_PROTO = """
syntax = "proto2";
package calibration_fixture;
message Options {
    required float bias = 1;
}
"""
_EXTERNAL_CODE = """
import torch
import torch.distributed as dist
from torch import nn
from external_calibration_pb2 import Options
from tzrec.calibration.calibrator import BaseCalibrator

class Transform(nn.Module):
    def __init__(self, mean):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))

    def forward(self, p):
        return torch.zeros_like(p, dtype=torch.float32) + self.mean

class Calibrator(BaseCalibrator):
    def __init__(self, config):
        assert isinstance(config, Options)
        self.bias = config.bias
        self.stats = torch.zeros(2, dtype=torch.float64)

    def update(self, predictions, labels):
        self.stats[0] += labels.sum()
        self.stats[1] += labels.numel()

    def compute(self):
        if dist.is_initialized():
            dist.all_reduce(self.stats)
        return {"mean": min(1.0, float(self.stats[0] / self.stats[1]) + self.bias)}

    @classmethod
    def build_module(cls, params):
        return Transform(params["mean"])
"""
_EXTERNAL_CONFIG = """
calibrators {
  prediction_name: "p"
  label_name: "y"
  output_name: "p"
  custom_calibrator {
    class_path: "external_calibration.Calibrator"
    config {
      [type.googleapis.com/calibration_fixture.Options] { bias: 0.125 }
    }
  }
}
"""


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(make_test_dir()).resolve()
        self.addCleanup(shutil.rmtree, self.root)

    @parameterized.expand(
        [
            ("monotone", [0.00, 0.25, 0.6, 1.0], [0, 0, 1, 1], [0.125, 0.8], [0, 1]),
            ("backtrack", [0.05, 0.2, 0.3, 0.55, 0.8], [0, 1, 1, 0, 0], [0.38], [0.4]),
            (
                "weighted",
                [0.1, 0.4, 0.4, 0.4, 0.65, 1.0],
                [0, 1, 1, 0, 0, 1],
                [0.1, 0.4625, 1.0],
                [0, 0.5, 1],
            ),
            ("all_zero", [0.0, 1.0, 1.0], [0, 0, 0], [2 / 3], [0]),
            ("all_one", [0.0, 1.0, 1.0], [1, 1, 1], [2 / 3], [1]),
        ],
        name_func=parameterized_name_func,
    )
    def test_pava(self, name, p, y, x_knots, y_knots):
        fit = SmoothedIsotonicCalibrator(SmoothedIsotonicCalibration(num_bins=4))
        for p_batch, y_batch in zip(torch.tensor(p).split(2), torch.tensor(y).split(2)):
            fit.update(p_batch, y_batch.float())
        params = fit.compute()
        torch.testing.assert_close(
            torch.tensor(params["x_thresholds"]), torch.tensor(x_knots)
        )
        torch.testing.assert_close(
            torch.tensor(params["y_thresholds"]),
            torch.tensor(y_knots, dtype=torch.float32),
        )

    def test_random_pava_reference(self):
        generator = torch.Generator().manual_seed(1729)
        for _ in range(20):
            p = torch.rand(160, generator=generator)
            y = torch.randint(2, (len(p),), generator=generator).float()
            fit = SmoothedIsotonicCalibrator(SmoothedIsotonicCalibration(num_bins=16))
            fit.update(p, y)
            params = fit.compute()
            bins = [(p * 16).long() == i for i in range(16)]
            bins = [selection for selection in bins if selection.any()]
            # The isotonic fit is the max-min of the interval rates.
            rates = [
                max(
                    min(
                        float(y[torch.stack(bins[lo : hi + 1]).any(0)].mean())
                        for hi in range(i, len(bins))
                    )
                    for lo in range(i + 1)
                )
                for i in range(len(bins))
            ]
            self.assertEqual(len(params["y_thresholds"]), len(set(rates)))
            torch.testing.assert_close(
                torch.tensor(params["y_thresholds"]), torch.tensor(sorted(set(rates)))
            )
            expected_x = [
                p[
                    torch.stack([b for b, r in zip(bins, rates) if r == rate]).any(0)
                ].mean()
                for rate in sorted(set(rates))
            ]
            torch.testing.assert_close(
                torch.tensor(params["x_thresholds"]), torch.stack(expected_x)
            )

    def test_one_or_no_bins(self):
        with self.assertRaisesRegex(ValueError, "num_bins"):
            SmoothedIsotonicCalibrator(SmoothedIsotonicCalibration(num_bins=0))
        fit = SmoothedIsotonicCalibrator(SmoothedIsotonicCalibration(num_bins=1))
        with self.assertRaisesRegex(ValueError, "No eligible samples"):
            fit.compute()
        fit.update(torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0]))
        self.assertEqual(fit.compute()["y_thresholds"], [0.5])

    def test_artifact_mapping_and_schema(self):
        def entry(dest, threshold):
            return {
                "type": "smoothed_isotonic",
                "prediction_name": "p",
                "output_name": dest,
                "params": {
                    "x_thresholds": [0.5],
                    "y_thresholds": [threshold],
                    "interpolation": "linear",
                    "out_of_bounds": "clip",
                },
            }

        doc = {"version": 1, "calibrators": [entry("p", 0.2), entry("b", 0.6)]}
        module, encoded = parse_artifact(json.dumps(doc))
        self.assertEqual(json.loads(encoded), doc)
        source = torch.tensor([[0.5], [0.7]])
        untouched = torch.tensor([3, 5])
        result = torch.jit.script(module)({"p": source, "raw": untouched})
        torch.testing.assert_close(result["p"], torch.full_like(source, 0.2))
        torch.testing.assert_close(result["b"], torch.full_like(source, 0.6))
        self.assertIs(result["raw"], untouched)
        with self.assertRaisesRegex(ValueError, "missing.*raw"):
            module({"raw": untouched})
        with self.assertRaisesRegex(ValueError, "overwrite"):
            module({"p": source, "b": untouched})
        with self.assertRaisesRegex(ValueError, "one floating point"):
            module({"p": source.expand(-1, 2)})
        with self.assertRaisesRegex(ValueError, "one floating point"):
            module({"p": untouched})
        cases = [
            ({"version": 2, "calibrators": [entry("p", 0)]}, "version"),
            ({"version": 1, "calibrators": [entry("p", float("nan"))]}, "range"),
            (
                {"version": 1, "calibrators": [entry("p", 0), entry("p", 0)]},
                "Duplicate",
            ),
            (
                {"version": 1, "calibrators": [entry(TARGET_REPEAT_INTERLEAVE_KEY, 0)]},
                "reserved",
            ),
            (
                {
                    "version": 1,
                    "calibrators": [
                        {
                            "type": "fake",
                            "prediction_name": "p",
                            "output_name": "b",
                            "params": {},
                        }
                    ],
                },
                "Unknown",
            ),
            (
                {
                    "version": 1,
                    "calibrators": [
                        {
                            "type": "smoothed_isotonic",
                            "prediction_name": "p",
                            "output_name": "b",
                        }
                    ],
                },
                "JSON object",
            ),
        ]
        for data, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                parse_artifact(json.dumps(data))

    def test_config_validation(self):
        self.assertEqual(parse_config(_SIR)[0].output_name, "calibrated_p")
        self.assertEqual(
            parse_config(_SIR.replace("num_bins: 4", ""))[0].fitter._num_bins, 4096
        )
        for content, error in (
            ("", "at least one"),
            (_SIR.replace('label_name: "y"', ""), "Missing"),
            (_SIR.replace("smoothed_isotonic { num_bins: 4 }", ""), "configured"),
            (_SIR + _SIR, "Duplicate"),
            (
                _SIR.replace('label_name: "y"', 'label_name: "y" output_name: ""'),
                "nonempty",
            ),
            (_SIR.replace("num_bins", "num_buckets"), "no field"),
        ):
            with (
                self.subTest(error=error),
                self.assertRaisesRegex((ValueError, text_format.ParseError), error),
            ):
                parse_config(content)

    def _run(self, config, arrays, eval_arrays=None):
        fit = self.root / "fit.parquet"
        cfg = self.root / "fit.config"
        out = self.root / "calibration.json"
        cfg.write_text(config)
        pq.write_table(pa.table(arrays), fit, row_group_size=2)
        holdout = None
        if eval_arrays is not None:
            holdout = self.root / "holdout.parquet"
            pq.write_table(pa.table(eval_arrays), holdout)
        run_calibration(
            str(fit),
            str(cfg),
            str(out),
            batch_size=2,
            eval_input_path=str(holdout) if holdout else None,
        )
        return out

    def test_holdout_and_sample_spaces(self):
        config = (
            _SIR
            + """
        calibrators {
            prediction_name: "cvr" label_name: "conversion"
            task_space_indicator_label: "y" smoothed_isotonic {}
        }
        calibrators {
            prediction_name: "ctcvr" label_name: "conversion_any" smoothed_isotonic {}
        }
        """
        )
        out = self._run(
            config,
            {
                "p": [0.0, 0.25, 0.5, 1.0, 1.0],
                "y": [0, 0, 1, 1, 0],
                "cvr": [None, float("nan"), 0.5, 1.0, None],
                "conversion": [None, None, 0, 1, None],
                "ctcvr": [0.0, 0.0, 0.2, 0.9, 0.0],
                "conversion_any": [0, 0, 0, 1, 0],
            },
            {
                "p": [0.0, 1.0, 0.05],
                "y": [0, 0, 1],
                "cvr": [None, None, 1.0],
                "conversion": [None, None, 0],
                "ctcvr": [0.0, 1.0, 0.05],
                "conversion_any": [0, 0, 0],
            },
        )
        entries = json.loads(out.read_text())["calibrators"]
        self.assertEqual(
            [e["output_name"] for e in entries],
            ["calibrated_p", "calibrated_cvr", "calibrated_ctcvr"],
        )
        self.assertEqual(entries[1]["params"]["y_thresholds"], [0.0, 1.0])
        metrics = json.loads((self.root / "calibration_metrics.json").read_text())[
            "targets"
        ]
        cvr = metrics[1]
        self.assertEqual(cvr["sample_count"], 1)
        self.assertIsNone(cvr["raw"]["pcoc"])
        self.assertEqual(cvr["raw"]["ece"], 1)
        self.assertEqual(cvr["raw"]["brier_score"], 1)
        self.assertAlmostEqual(cvr["raw"]["logloss"], -math.log(1e-7), places=7)
        self.assertAlmostEqual(metrics[0]["raw"]["ece"], 1.95 / 3, places=7)

    @parameterized.expand(
        [
            ("missing", {"p": [0.0]}, "Missing columns"),
            ("label", {"p": [0.0], "y": [0.5]}, "must be 0 or 1"),
            ("null", {"p": pa.array([None], type=pa.float64()), "y": [True]}, "null"),
            ("inf", {"p": [float("inf")], "y": [1]}, "non-finite"),
            ("precision", {"p": [1.0 + 1e-9], "y": [1]}, "must be in"),
            ("integer", {"p": [1], "y": [1]}, "invalid type"),
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_rows(self, name, arrays, error):
        with self.assertRaisesRegex(ValueError, error):
            self._run(_SIR, arrays)
        self.assertFalse((self.root / "calibration.json").exists())

    def test_odps_reader_projection_and_lifecycle(self):
        schema = SimpleNamespace(
            simple_columns=[
                SimpleNamespace(name="p", type="DOUBLE"),
                SimpleNamespace(name="y", type="BIGINT"),
                SimpleNamespace(name="unused", type="STRING"),
            ]
        )
        client = SimpleNamespace(table=SimpleNamespace(schema=schema))
        config = self.root / "fit.config"
        config.write_text(_SIR)
        output = self.root / "calibration.json"
        batch = pa.record_batch({"p": [0.15, 0.8], "y": [0, 1]})
        with (
            mock.patch.object(
                odps_dataset, "_create_odps_account", return_value=(None, "")
            ),
            mock.patch.object(
                odps_dataset, "_create_storage_client", return_value=(None, client)
            ),
            mock.patch.object(
                odps_dataset, "_create_read_session", return_value=("id", 2)
            ) as session,
            mock.patch.object(
                odps_dataset, "_reader_iter", return_value=iter([batch])
            ) as read,
            mock.patch.object(odps_dataset, "_keep_sessions_alive") as keeper,
        ):
            run_calibration(
                "odps://project/tables/predictions",
                str(config),
                str(output),
                odps_data_quota_name="extra-quota",
            )
        session.assert_called_once_with(client, ["p", "y"], None)
        self.assertEqual(read.call_args.args[1].session_id, "id")
        self.assertEqual(read.call_args.args[4:6], (0, 2))
        self.assertTrue(keeper.call_args.kwargs["stop_event"].is_set())
        entry = json.loads(output.read_text())["calibrators"][0]
        self.assertEqual(entry["params"]["y_thresholds"], [0, 1])

    def test_half_float_parquet(self):
        half = np.array([0.15, 0.8], dtype=np.float16)
        output = self._run(_SIR, {"p": half, "y": [False, True]})
        entry = json.loads(output.read_text())["calibrators"][0]
        self.assertEqual(entry["params"]["x_thresholds"], half.astype(float).tolist())

    def test_empty_holdout_leaves_fit_unpublished(self):
        with self.assertRaisesRegex(ValueError, "No eligible samples"):
            self._run(
                _SIR.replace(
                    'label_name: "y"', 'label_name: "y" task_space_indicator_label: "m"'
                ),
                {"p": [0.1, 0.5], "y": [0, 1], "m": [1, 1]},
                {"p": [0.1, 0.5], "y": [0, 1], "m": [0, 0]},
            )
        self.assertFalse((self.root / "calibration.json").exists())
        self.assertFalse((self.root / "calibration_metrics.json").exists())

    def test_distributed_read_and_publish_failures(self):
        (self.root / "fit.config").write_text(_SIR)
        pq.write_table(
            pa.table({"p": [0.1, 0.9], "y": [0, 1]}), self.root / "ok.parquet"
        )
        pq.write_table(
            pa.table({"p": [0.1, 1.1], "y": [0, 1]}), self.root / "invalid.parquet"
        )
        worker = self.root / "worker.py"
        worker.write_text("""
import os
from pathlib import Path
import torch.distributed as dist
from tzrec.calibration.runner import run_calibration

root = Path(__file__).parent
dist.init_process_group("gloo")
try:
    for source, output, error in (
        ("invalid.parquet", "not_written.json", "input failed on rank 1"),
        ("ok.parquet", "missing/calibration.json", "outputs failed on rank 0"),
    ):
        try:
            run_calibration(str(root/source), str(root/"fit.config"), str(root/output))
        except RuntimeError as exc:
            assert error in str(exc), str(exc)
        else:
            raise AssertionError("calibration should fail")
        assert not (root/output).exists()
        assert dist.is_initialized()
finally:
    dist.destroy_process_group()
""")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                str(worker),
            ],
            env={**os.environ, "PYTHONPATH": ".", "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-10000:])

    def test_write_failure_is_atomic(self):
        out = self.root / "calibration.json"
        out.write_text("original")
        with mock.patch("os.replace", side_effect=OSError("failure")):
            with self.assertRaisesRegex(OSError, "failure"):
                publish_json(str(out), "{}")
        self.assertEqual(list(self.root.iterdir()), [out])
        self.assertEqual(out.read_text(), "original")

    def test_external_any_distributed_and_script(self):
        (self.root / "external_calibration.proto").write_text(_EXTERNAL_PROTO)
        (self.root / "external_calibration.py").write_text(_EXTERNAL_CODE)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "grpc_tools.protoc",
                f"-I{self.root}",
                f"--python_out={self.root}",
                str(self.root / "external_calibration.proto"),
            ],
            check=True,
        )
        config = self.root / "fit.config"
        config.write_text(_SIR + _EXTERNAL_CONFIG)
        input_path = self.root / "fit_*.parquet"
        eval_path = self.root / "eval.parquet"
        pq.write_table(
            pa.table({"p": [0.15, 0.65], "y": [0, 1]}), self.root / "fit_a.parquet"
        )
        pq.write_table(pa.table({"p": [0.75], "y": [1]}), self.root / "fit_b.parquet")
        pq.write_table(pa.table({"p": [0.25, 0.75], "y": [0, 1]}), eval_path)
        command = [
            "-m",
            "tzrec.calibrate",
            "--input_path",
            str(input_path),
            "--calibration_config_path",
            str(config),
            "--batch_size",
            "1",
            "--eval_input_path",
            str(eval_path),
            "--output_path",
        ]
        env = {
            **os.environ,
            "PYTHONPATH": f".:{self.root}",
            "CUDA_VISIBLE_DEVICES": "",
            "PROCESS_GROUP_TIMEOUT_SECONDS": "60",
        }
        for launch, name in [
            ([sys.executable], "one"),
            (
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=4",
                ],
                "four",
            ),
        ]:
            result = subprocess.run(
                [*launch, *command, str(self.root / f"{name}.json")],
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-10000:])
        for suffix in (".json", "_metrics.json"):
            self.assertEqual(
                json.loads((self.root / f"one{suffix}").read_text()),
                json.loads((self.root / f"four{suffix}").read_text()),
            )
        with mock.patch.object(sys, "path", [str(self.root), *sys.path]):
            module, _ = parse_artifact((self.root / "four.json").read_text())
            checkpoint = self.root / "calibrated.pt"
            torch.jit.script(module).save(str(checkpoint))
        module = torch.jit.load(str(checkpoint))
        prob = torch.tensor([0.1, 0.8])
        result = module({"p": prob})
        torch.testing.assert_close(result["p"], torch.full_like(prob, 2 / 3 + 0.125))
        torch.testing.assert_close(result["calibrated_p"], torch.tensor([0.0, 1.0]))


class PiecewiseLinearTest(unittest.TestCase):
    @parameterized.expand(
        [("cpu_fp16", "cpu", torch.float16), ("cpu_bf16", "cpu", torch.bfloat16)],
        name_func=parameterized_name_func,
    )
    def test_interpolation(self, name, device, dtype):
        self._check_interpolation(device, dtype)

    def _check_interpolation(self, device, dtype):
        module = PiecewiseLinear(
            torch.tensor([0.25, 0.5, 0.75]), torch.tensor([0.0, 0.2, 1.0])
        ).to(device)
        p = torch.tensor(
            [[-torch.inf, 0.25, 0.375, 0.5, 0.75, torch.inf, torch.nan]],
            dtype=dtype,
            device=device,
        ).T
        expected = torch.tensor([[0, 0, 0.1, 0.2, 1, 1, torch.nan]], device=device).T
        with torch.autocast(device, dtype=dtype):
            actual = torch.jit.script(module)(p)
        torch.testing.assert_close(actual, expected, equal_nan=True)
        traced = torch.fx.symbolic_trace(module)
        torch.testing.assert_close(traced(p), expected, equal_nan=True)
        torch.testing.assert_close(
            module(p.flatten()), expected.flatten(), equal_nan=True
        )
        noncontiguous = p.expand(-1, 3)[:, ::2]
        torch.testing.assert_close(
            module(noncontiguous), expected.expand(-1, 2), equal_nan=True
        )
        self.assertEqual(module(p[:0]).shape, (0, 1))
        copy = PiecewiseLinear(torch.tensor([0.0, 0.5, 1.0]), torch.zeros(3)).to(device)
        copy.load_state_dict(module.state_dict(), strict=True)
        torch.testing.assert_close(copy(p), expected, equal_nan=True)

    def test_validate_fp32_knots(self):
        with self.assertRaisesRegex(ValueError, "FP32"):
            PiecewiseLinear(
                torch.tensor([0.5, 0.5 + 1e-12], dtype=torch.float64), torch.ones(2)
            )
        with self.assertRaisesRegex(ValueError, "FP32"):
            PiecewiseLinear(torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.0]))
        with self.assertRaisesRegex(ValueError, "finite"):
            PiecewiseLinear(torch.tensor([float("nan")]), torch.zeros(1))

    @mark_ci_scope("gpu")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_aoti(self):
        self._check_interpolation("cuda", torch.float16)
        self._check_interpolation("cuda", torch.bfloat16)
        root = Path(make_test_dir())
        self.addCleanup(shutil.rmtree, root)
        module = PiecewiseLinear(
            torch.tensor([0.1, 0.5, 0.8]), torch.tensor([0.0, 0.1, 0.9])
        ).cuda()
        exported = torch.export.export(
            module,
            (torch.rand(5, device="cuda"),),
            dynamic_shapes=({0: torch.export.Dim("n")},),
        )
        package = str(root / "calibration.pt2")
        torch._inductor.aoti_compile_and_package(exported, package_path=package)
        loaded = torch._inductor.aoti_load_package(package)
        for size in (1, 9, 27):
            probabilities = torch.linspace(0, 1, size, device="cuda")
            torch.testing.assert_close(loaded(probabilities), module(probabilities))


if __name__ == "__main__":
    unittest.main()
