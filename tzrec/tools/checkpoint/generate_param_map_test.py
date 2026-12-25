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
import runpy
import shutil
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from parameterized import parameterized
from torch.distributed import checkpoint as dcp

from tzrec.protos import feature_pb2, model_pb2
from tzrec.tools.checkpoint import generate_param_map as param_map
from tzrec.utils import checkpoint_util, config_util
from tzrec.utils.dynamicemb_util import has_dynamicemb
from tzrec.utils.test_util import make_test_dir, mark_ci_scope, parameterized_name_func


@mark_ci_scope("gpu")
class GenerateParamMapTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(make_test_dir())
        self.addCleanup(shutil.rmtree, self.root)
        self.checkpoint = self.root / "base"
        self.output_dir = self.root / "mapping"
        self.source_config = self.root / "base.config"
        self.target_config = self.root / "target.config"
        self.cfg = config_util.load_pipeline_config(
            "tzrec/tests/configs/dlrm_hstu_kuairand_1k.config"
        )
        for feature in self.cfg.feature_configs:
            if feature.HasField("sequence_feature"):
                feature.sequence_feature.features[0].id_feature.num_buckets = 8
            else:
                feature.id_feature.num_buckets = 8
        self.video = self.cfg.feature_configs[0].sequence_feature.features[0].id_feature
        self.source_key = (
            "model.embedding_group.emb_impls.__BASE__.ebc."
            "embedding_bags.video_id_emb.weight"
        )
        self.target_key = (
            "model.embedding_group.seq_emb_impls.__BASE__.ec_dict.32."
            "embeddings.video_id_emb.weight"
        )

    def _save_configs(self):
        base = type(self.cfg)()
        base.CopyFrom(self.cfg)
        del base.feature_configs[:]
        base.feature_configs.add().id_feature.CopyFrom(self.video)
        del base.data_config.label_fields[:]
        base.data_config.label_fields.append("click")
        base.ClearField("model_config")
        model = base.model_config
        model.feature_groups.add(
            group_name="deep", group_type=model_pb2.DEEP, feature_names=["video_id"]
        )
        model.dlrm.final.hidden_units.append(16)
        model.losses.add().binary_cross_entropy.SetInParent()
        config_util.save_message(base, str(self.source_config))
        config_util.save_message(self.cfg, str(self.target_config))

    def _generate(self, **kwargs):
        return param_map.generate_param_map(
            source_config_path=self.source_config,
            target_config_path=self.target_config,
            source_checkpoint_path=self.checkpoint,
            output_dir=self.output_dir,
            **kwargs,
        )

    def _assert_table_restored(self, target_key, weight):
        path = self.output_dir / "param_map.txt"
        planner = checkpoint_util.PartialLoadPlanner(ckpt_param_map_path=str(path))
        self.assertEqual(planner.ckpt_param_map[target_key], self.source_key)
        state = {target_key: torch.zeros_like(weight)}
        dcp.load(
            state,
            checkpoint_id=self.checkpoint / "model",
            planner=planner,
            no_dist=True,
        )
        torch.testing.assert_close(state[target_key], weight, rtol=0, atol=0)

    def test_static_round_trip(self):
        self._save_configs()
        weight = torch.arange(256, dtype=torch.float16).reshape(8, 32)
        bias = "model.output_mlp.bias"
        dcp.save(
            {self.source_key: weight, bias: torch.ones(1)},
            checkpoint_id=self.checkpoint / "model",
            no_dist=True,
        )
        report = self._generate()
        self.assertEqual((report["matched"], report["target_tables"]), (1, 7))
        self.assertEqual(len(report["fresh"]), 6)
        self.assertCountEqual(
            [p.name for p in self.output_dir.iterdir()],
            ["coverage.json", "param_map.txt"],
        )
        self._assert_table_restored(self.target_key, weight)
        with self.assertRaisesRegex(ValueError, "new destination"):
            self._generate()
        with (
            patch.object(
                sys, "argv", ["list", "--checkpoint_path", str(self.checkpoint)]
            ),
            self.assertLogs(checkpoint_util.logger) as logs,
        ):
            runpy.run_module(
                "tzrec.tools.checkpoint.list_distcp_param", run_name="__main__"
            )
        self.assertIn(self.source_key, "\n".join(logs.output))

    def test_dlrm_to_ple(self):
        self._save_configs()
        target = config_util.load_pipeline_config(str(self.source_config))
        target.feature_configs[0].id_feature.embedding_name = "ple_video"
        target.data_config.label_fields.append("view")
        model = target.model_config
        del model.losses[:]
        network = model.ple.extraction_networks.add(
            network_name="shared", expert_num_per_task=1, share_num=1
        )
        network.task_expert_net.hidden_units.append(16)
        network.share_expert_net.hidden_units.append(16)
        for label in target.data_config.label_fields:
            tower = model.ple.task_towers.add(tower_name=label, label_name=label)
            tower.losses.add().binary_cross_entropy.SetInParent()
            tower.mlp.hidden_units.append(8)
        config_util.save_message(target, str(self.target_config))
        weight = torch.arange(256, dtype=torch.float16).reshape(8, 32)
        dcp.save(
            {self.source_key: weight},
            checkpoint_id=self.checkpoint / "model",
            no_dist=True,
        )
        report = self._generate()
        self.assertTrue(report["ready"])
        self.assertEqual(report["table_coverage"], 1.0)
        self.assertEqual(report["tables"]["ple_video"]["source"], self.source_key)
        self.assertTrue(report["fresh_dense"])
        key = self.source_key.replace("video_id_emb", "ple_video")
        self._assert_table_restored(key, weight)

    @parameterized.expand(
        [("dtype", 8, torch.float32), ("rows", 7, torch.float16)],
        name_func=parameterized_name_func,
    )
    def test_checkpoint_mismatch(self, _name, rows, dtype):
        self._save_configs()
        dcp.save(
            {self.source_key: torch.zeros(rows, 32, dtype=dtype)},
            checkpoint_id=self.checkpoint / "model",
            no_dist=True,
        )
        with self.assertRaisesRegex(ValueError, "config and checkpoint disagree"):
            self._generate()
        self.assertFalse(self.output_dir.exists())

    def test_dense_conflict_audit(self):
        self._save_configs()
        bias = "model.output_mlp.bias"
        weight = "model.output_mlp.weight"
        dcp.save(
            {
                self.source_key: torch.ones(8, 32, dtype=torch.float16),
                bias: torch.ones(1, dtype=torch.float16),
                weight: torch.ones(1, 8),
            },
            checkpoint_id=self.checkpoint / "model",
            no_dist=True,
        )
        self.target_config = self.source_config
        with self.assertRaisesRegex(ValueError, "Incompatible transfer"):
            self._generate()
        self.assertFalse(self.output_dir.exists())
        report = self._generate(audit=True)
        self.assertEqual(report["matched"], 1)
        self.assertFalse(report["ready"])
        self.assertIn("torch.float16", report["blocked_dense"][bias])
        self.assertIn("[1, 8]", report["blocked_dense"][weight])
        self.assertIn("[1, 16]", report["blocked_dense"][weight])
        self.assertFalse(report["dense"])
        self.assertTrue({bias, weight}.isdisjoint(report["fresh_dense"]))

    def _run_cli(self, rules, audit=False):
        path = self.root / "rules.json"
        path.write_text(json.dumps(rules))
        args = [
            "generate_param_map",
            f"--source_config_path={self.source_config}",
            f"--target_config_path={self.target_config}",
            f"--source_checkpoint_path={self.checkpoint}",
            f"--output_dir={self.output_dir}",
            f"--table_mapping_path={path}",
        ]
        if audit:
            args.append("--audit")
        with patch.object(sys, "argv", args):
            param_map.main()

    @parameterized.expand(
        [("audit", True), ("generate", False)], name_func=parameterized_name_func
    )
    def test_cli(self, _case, audit):
        self._save_configs()
        dcp.save(
            {self.source_key: torch.ones(8, 32, dtype=torch.float16)},
            checkpoint_id=self.checkpoint / "model",
            no_dist=True,
        )
        self._run_cli({"tables": {"video_id_emb": "video_id_emb"}}, audit)
        report = json.loads((self.output_dir / "coverage.json").read_text())
        self.assertTrue(report["ready"])
        self.assertEqual(report["audit_only"], audit)
        self.assertEqual((self.output_dir / "param_map.txt").exists(), not audit)

    def test_same_name_weights_use_default_lookup(self):
        self._save_configs()
        bias = "model.output_mlp.bias"
        dcp.save(
            {
                self.source_key: torch.ones(8, 32, dtype=torch.float16),
                bias: torch.ones(1),
            },
            checkpoint_id=self.checkpoint / "model",
            no_dist=True,
        )
        report = param_map.generate_param_map(
            self.source_config, self.source_config, self.checkpoint, self.output_dir
        )
        self.assertEqual(report["dense"], {bias: bias})
        self.assertNotIn(bias, report["fresh_dense"])
        planner = checkpoint_util.PartialLoadPlanner(
            ckpt_param_map_path=str(self.output_dir / "param_map.txt")
        )
        self.assertEqual(planner.ckpt_param_map, {})
        state = {bias: torch.zeros(1)}
        dcp.load(
            state,
            checkpoint_id=self.checkpoint / "model",
            planner=planner,
            no_dist=True,
        )
        torch.testing.assert_close(state[bias], torch.ones(1))

    def test_missing_table_and_dense_source(self):
        self._save_configs()
        bias = "model.output_mlp.bias"
        dcp.save({}, checkpoint_id=self.checkpoint / "model", no_dist=True)
        with self.assertLogs(param_map.logger, level="WARNING") as logs:
            report = param_map.generate_param_map(
                self.source_config, self.source_config, self.checkpoint, self.output_dir
            )
        self.assertEqual(report["matched"], 0)
        self.assertIn("video_id_emb", report["fresh"])
        self.assertIn(bias, report["fresh_dense"])
        self.assertIn(self.source_key, " ".join(logs.output))
        self.assertFalse(report["blocked_dense"])
        self.assertEqual((self.output_dir / "param_map.txt").read_text(), "")

    def test_conflict_audit(self):
        self._save_configs()
        self.video.expression = "item:other"
        self.cfg.feature_configs[1].sequence_feature.features[
            0
        ].id_feature.expression = "item:other"
        config_util.save_message(self.cfg, str(self.target_config))
        dcp.save(
            {self.source_key: torch.ones(8, 32, dtype=torch.float16)},
            checkpoint_id=self.checkpoint / "model",
            no_dist=True,
        )
        with self.assertRaisesRegex(ValueError, "feature identity"):
            self._generate()
        self.assertFalse(self.output_dir.exists())
        report = self._generate(audit=True)
        self.assertFalse(report["ready"])
        self.assertIn("video_id_emb", report["blocked"])
        self.assertEqual(
            list(self.output_dir.iterdir()), [self.output_dir / "coverage.json"]
        )

    def test_alias_and_ambiguity(self):
        self._save_configs()
        src_tables, _ = param_map._collect_tables_and_state(self.source_config)
        table = src_tables["video_id_emb"]
        src_tables["second"] = replace(table, name="second")
        dst_tables = {"new": replace(table, name="new")}
        _, _, conflicts = param_map._match_tables(src_tables, dst_tables, {})
        self.assertEqual(set(conflicts["new"]["ambiguous"]), set(src_tables))
        table_mapping = {"new": "second"}
        self.assertEqual(
            param_map._match_tables(src_tables, dst_tables, table_mapping)[0],
            table_mapping,
        )

    @parameterized.expand(
        [
            ("dense", {"dense": {"a": "b"}}, "Only 'tables'"),
            ("target", {"tables": {"unknown": "video_id_emb"}}, "Unknown mapping"),
            ("source", {"tables": {"video_id_emb": "unknown"}}, "Unknown mapping"),
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_mapping(self, _case, rules, error):
        self._save_configs()
        with self.assertRaisesRegex(ValueError, error):
            self._run_cli(rules)

    def test_id_encoding_signature(self):
        signature = param_map._get_id_encoding_signature
        first = feature_pb2.IdFeature(vocab_dict={"a": 1, "b": 2})
        second = feature_pb2.IdFeature(vocab_dict={"b": 2, "a": 1})
        self.assertEqual({signature(first)}, {signature(second)})
        second.default_bucketize_value = 0
        self.assertNotEqual(signature(first), signature(second))
        second.ClearField("default_bucketize_value")
        second.vocab_dict["a"] = 3
        self.assertNotEqual(signature(first), signature(second))

    def test_id_encoding_keeps_boundary_order(self):
        feature = feature_pb2.RawFeature(boundaries=[1.0, 2.0])
        signature = param_map._get_id_encoding_signature(feature)
        feature.boundaries.reverse()
        self.assertNotEqual(signature, param_map._get_id_encoding_signature(feature))

    def test_alias_preserves_id_encoding(self):
        self.video.ClearField("num_buckets")
        self.video.vocab_list.extend(["a", "b"])
        self._save_configs()
        src_tables, _ = param_map._collect_tables_and_state(self.source_config)
        self.video.vocab_list.reverse()
        self._save_configs()
        dst_tables, _ = param_map._collect_tables_and_state(self.source_config)
        name = "video_id_emb"
        _, _, conflicts = param_map._match_tables(src_tables, dst_tables, {name: name})
        self.assertIn("id_encodings", conflicts[name]["incompatible"][name])

    def _dynamic_split(self, case, strategy="STEP", dtype="FP32", target_dtype="FP32"):
        if case == "rocksdb":
            self.cfg.train_config.rocksdb_config.root_dir = str(self.root / "db")
        for feature in self.cfg.feature_configs[:2]:
            video = feature.sequence_feature.features[0].id_feature
            video.ClearField("num_buckets")
            video.data_type = dtype
            video.dynamicemb.max_capacity = 32768
            video.dynamicemb.score_strategy = strategy
            if case not in ("new", "unexpected_counter"):
                video.dynamicemb.frequency_admission_strategy.threshold = 4
        self._save_configs()
        self.cfg.train_config.ClearField("rocksdb_config")
        for feature in self.cfg.feature_configs[:2]:
            seq = feature.sequence_feature
            video = seq.features[0].id_feature
            video.embedding_name = seq.sequence_name + "_video"
            video.data_type = target_dtype
            policy = video.dynamicemb
            policy.max_capacity = 1 if case == "row_capacity" else 16384
            if case == "capacity":
                policy.frequency_admission_strategy.counter_capacity = 1
            elif case in ("threshold", "new"):
                policy.frequency_admission_strategy.threshold = 8
            elif case == "drop":
                policy.ClearField("frequency_admission_strategy")
            elif case == "probability":
                policy.probabilistic_admission_strategy.probability = 0.3
            if case == "rocksdb":
                video.dynamicemb.cache_load_factor = 0.5
            if case == "score_mismatch":
                video.dynamicemb.score_strategy = "LFU"
        config_util.save_message(self.cfg, str(self.target_config))
        dcp.save({}, checkpoint_id=self.checkpoint / "model", no_dist=True)
        folder = (
            self.checkpoint
            / "dynamicemb"
            / "model.model.embedding_group.emb_impls.__BASE__.ebc"
        )
        folder.mkdir(parents=True)
        precision = {"FP32": "float32", "FP16": "float16", "BF16": "bfloat16"}
        meta = dict(num_shards=2, embedding_dim=32, embedding_dtype=precision[dtype])
        if case == "invalid_dtype":
            meta["embedding_dtype"] = "int16"
        (folder / "video_id_emb_opt_args.json").write_text(json.dumps(meta))
        sizes = {
            "emb_keys": 8,
            "emb_values": 128 if dtype == "FP32" else 64,
            "emb_scores": 8,
        }
        if case != "new":
            sizes.update(counter_keys=8, counter_frequencies=8)
        for rank in range(2):
            suffix = f".rank_{rank}.world_size_2"
            for kind, size in sizes.items():
                (folder / f"video_id_emb_{kind}{suffix}").write_bytes(bytes(size))
        (folder / ("video_id_emb_opt_values" + suffix)).write_bytes(b"unused")
        return folder, suffix

    @parameterized.expand(
        [
            ("threshold", "FP16", "FP32", 4),
            ("threshold", "FP32", "FP16", 4),
            ("drop", "BF16", "FP16", 0),
            ("new", "BF16", "FP32", 0),
            ("probability", "FP16", "FP16", 0),
        ],
        name_func=parameterized_name_func,
    )
    @unittest.skipUnless(has_dynamicemb, "dynamicemb is not installed; skipping.")
    def test_dynamic_transfer(self, case, dtype, target_dtype, counters):
        self._dynamic_split(case, dtype=dtype, target_dtype=target_dtype)
        with self.assertLogs(param_map.logger, level="WARNING") as logs:
            report = self._generate()
        self.assertEqual(report["dynamic_rows"], 4)
        self.assertEqual(report["counter_rows"], counters)
        self.assertEqual(
            "may lose precision" in "\n".join(logs.output),
            target_dtype == "FP16" and dtype != "FP16",
        )

    @parameterized.expand(
        [
            ("complete",),
            ("rocksdb", "LFU"),
            ("rocksdb", "TIMESTAMP"),
            ("memory", "CUSTOMIZED"),
            ("memory", "NO_EVICTION"),
            ("score_mismatch",),
            ("truncated",),
            ("missing",),
            ("capacity",),
            ("row_capacity",),
            ("invalid_dtype",),
            ("unexpected_counter",),
            ("excluded",),
            ("absent",),
            ("missing_meta",),
        ],
        name_func=parameterized_name_func,
    )
    @unittest.skipUnless(has_dynamicemb, "dynamicemb is not installed; skipping.")
    def test_dynamic_split(self, case, strategy="STEP"):
        folder, suffix = self._dynamic_split(case, strategy)
        if case == "score_mismatch":
            with self.assertRaisesRegex(ValueError, "Incompatible transfer"):
                self._generate()
        elif case in ("excluded", "absent"):
            if case == "excluded":
                (self.checkpoint / checkpoint_util.CKPT_META_FILENAME).write_text(
                    json.dumps({"dynamicemb_load_table_names": {folder.name: []}})
                )
            else:
                shutil.rmtree(folder)
            with self.assertLogs(param_map.logger, level="WARNING") as logs:
                report = self._generate()
            self.assertIn(self.source_key, " ".join(logs.output))
            self.assertEqual(report["matched_dynamic"], 0)
            self.assertEqual(report["dynamic_rows"], 0)
            self.assertIn("uih_seq_video", report["fresh"])
            return
        elif case == "missing_meta":
            (folder / "video_id_emb_opt_args.json").unlink()
            with self.assertRaises(FileNotFoundError):
                self._generate()
        elif case == "invalid_dtype":
            with self.assertRaisesRegex(ValueError, "Unexpected dynamic"):
                self._generate()
        elif case == "unexpected_counter":
            with self.assertRaisesRegex(ValueError, "Unexpected admission counter"):
                self._generate()
        elif case in ("capacity", "row_capacity"):
            with self.assertRaisesRegex(ValueError, "Insufficient dynamic"):
                self._generate()
        elif case == "truncated":
            (folder / ("video_id_emb_emb_values" + suffix)).write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "Invalid dynamic embedding shard"):
                self._generate()
        elif case == "missing":
            (folder / ("video_id_emb_counter_keys" + suffix)).unlink()
            with self.assertRaises(FileNotFoundError):
                self._generate()
        else:
            report = self._generate()
            self.assertEqual(report["matched_dynamic"], 2)
            self.assertEqual((report["dynamic_rows"], report["counter_rows"]), (4, 4))
            planner = checkpoint_util.PartialLoadPlanner(
                ckpt_param_map_path=str(self.output_dir / "param_map.txt")
            )
            for name in ("uih_seq_video", "cand_seq_video"):
                key = self.target_key.replace("video_id_emb", name)
                self.assertEqual(planner.ckpt_param_map[key], self.source_key)
            self.assertEqual(report["source_dynamic_tables_used"], 1)
            self.assertFalse((self.output_dir / "dynamicemb").exists())
            return
        self.assertFalse(self.output_dir.exists())


if __name__ == "__main__":
    unittest.main()
