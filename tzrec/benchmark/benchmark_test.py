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
import unittest
from pathlib import Path
from unittest import mock

from parameterized import parameterized

from tzrec.benchmark import benchmark
from tzrec.constant import TRAIN_EVAL_RESULT_FILENAME
from tzrec.utils import config_util
from tzrec.utils.checkpoint_util import CKPT_SUCCESS_FILENAME
from tzrec.utils.test_util import make_test_dir, parameterized_name_func


class BenchmarkTest(unittest.TestCase):
    @parameterized.expand(
        [
            ("balanced", 3, [0.3, 0.7], 0.5, False),
            ("better", 3, [0.6, 0.8], 0.5, False),
            ("worse", 3, [0.5, 0.1], 0.5, True),
            ("mixed", 3, [0.5, 0.1], 0.8, True),
            ("half_failed", 2, [0.5], 0.5, True),
            ("majority_failed", 3, [0.5], 0.5, True),
        ],
        name_func=parameterized_name_func,
    )
    def test_cleanup_per_config(self, case, run_cnt, ctr, cvr, keep):
        root = Path(make_test_dir())
        configs = [
            "tzrec/benchmark/configs/taobao_ccp/ple.config",
            "tzrec/benchmark/configs/criteo/deepfm.config",
        ]
        baseline = {
            configs[0]: {
                "label": {"ctr": 0.5, "cvr": 0.5},
                "threshold": 0.1,
                "run_cnt": run_cnt,
            },
            configs[1]: {"label": {"auc": 0.5}, "threshold": 0.1, "run_cnt": 1},
        }
        metric_path = root / "baseline.json"
        metric_path.write_text(json.dumps(baseline))
        runs = []
        checkpoints = {"model.ckpt-9", "model.ckpt-10"}
        artifacts = {"pipeline.config", "model.ckpt-notes"}

        def train(config_path, log_path):
            model = Path(config_util.load_pipeline_config(config_path).model_dir)
            for name in checkpoints:
                ckpt = model / name
                ckpt.mkdir(parents=True)
                (ckpt / CKPT_SUCCESS_FILENAME).touch()
            (model / "pipeline.config").touch()
            (model / "model.ckpt-notes").mkdir()
            index = len(runs)
            runs.append(model)
            if len(ctr) <= index < run_cnt:
                (model / "model.ckpt-11").mkdir()
                return False
            if index == run_cnt:
                expected = artifacts | {TRAIN_EVAL_RESULT_FILENAME}
                if keep:
                    expected |= checkpoints
                for previous in runs[: len(ctr)]:
                    self.assertEqual({p.name for p in previous.iterdir()}, expected)
                metrics = {"auc": 0.5}
            else:
                metrics = {"ctr": ctr[index], "cvr": cvr}
            (model / TRAIN_EVAL_RESULT_FILENAME).write_text(json.dumps(metrics))
            return True

        with (
            mock.patch.object(benchmark, "_get_config_paths", return_value=configs),
            mock.patch.object(benchmark, "_benchmark_train_eval", side_effect=train),
            mock.patch.object(benchmark, "print_some_better_and_worse") as mixed,
        ):
            benchmark.main("configs", str(root / "run"), str(metric_path))

        if case == "mixed":
            mixed.assert_called()
            self.assertIn("worse metric name:['ctr']", mixed.call_args.args[0])
            self.assertIn("better metric name:['cvr']", mixed.call_args.args[0])
        for failed in runs[len(ctr) : run_cnt]:
            self.assertEqual(
                {p.name for p in failed.iterdir()},
                artifacts | checkpoints | {"model.ckpt-11"},
            )
        self.assertEqual(
            {p.name for p in runs[run_cnt].iterdir()},
            artifacts | {TRAIN_EVAL_RESULT_FILENAME},
        )
        results = json.loads(next(root.glob("run_*/benchmark_eval.txt")).read_text())
        self.assertEqual(results[configs[0]], {"ctr": sum(ctr) / len(ctr), "cvr": cvr})

    def test_cleanup_error_does_not_abort_benchmark(self):
        root = Path(make_test_dir())
        configs = ["first.config", "second.config"]
        metric = {"auc": 0.5}
        baseline = {"label": metric, "threshold": 0.1, "run_cnt": 1}
        metric_path = root / "baseline.json"
        metric_path.write_text(json.dumps(dict.fromkeys(configs, baseline)))

        def prepare(config, model_path, run_config):
            for step in (1, 2):
                (Path(model_path) / f"model.ckpt-{step}").mkdir(parents=True)

        with (
            mock.patch.object(benchmark, "_get_config_paths", return_value=configs),
            mock.patch.object(benchmark, "_modify_pipline_config", side_effect=prepare),
            mock.patch.object(benchmark, "_benchmark_train_eval", return_value=True),
            mock.patch.object(benchmark, "_get_train_metrics", return_value=metric),
            mock.patch.object(
                benchmark.shutil,
                "rmtree",
                side_effect=[PermissionError("denied"), None, None, None],
            ) as remove,
            self.assertLogs(benchmark.logger, level="WARNING") as logs,
        ):
            benchmark.main("configs", str(root / "run"), str(metric_path))

        self.assertEqual(remove.call_count, 4)
        self.assertIn(str(remove.call_args_list[0].args[0]), logs.output[0])
        self.assertIn("denied", logs.output[0])
        results = json.loads(next(root.glob("run_*/benchmark_eval.txt")).read_text())
        self.assertEqual(results, dict.fromkeys(configs, metric))


if __name__ == "__main__":
    unittest.main()
