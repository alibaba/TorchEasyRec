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
from tzrec.tools.checkpoint import dlrm_to_hstu as converter
from tzrec.utils import checkpoint_util, config_util
from tzrec.utils.dynamicemb_util import has_dynamicemb
from tzrec.utils.test_util import make_test_dir, mark_ci_scope, parameterized_name_func


@mark_ci_scope("gpu")
class DlrmToHstuTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(make_test_dir())
        self.addCleanup(shutil.rmtree, self.root)
        self.source = self.root / "base"
        self.output = self.root / "mapping"
        self.base = self.root / "base.config"
        self.target = self.root / "target.config"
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
        config_util.save_message(base, str(self.base))
        config_util.save_message(self.cfg, str(self.target))

    def _generate(self, **kwargs):
        return converter.generate_param_mapping(
            self.base, self.target, self.source, self.output, **kwargs
        )

    def test_static_round_trip(self):
        self._save_configs()
        weight = torch.arange(256, dtype=torch.float16).reshape(8, 32)
        bias = "model.output_mlp.bias"
        dcp.save(
            {self.source_key: weight, bias: torch.ones(1)},
            checkpoint_id=self.source / "model",
            no_dist=True,
        )
        report = self._generate()
        self.assertEqual((report["matched"], report["target_tables"]), (1, 7))
        self.assertEqual(len(report["fresh"]), 6)
        self.assertCountEqual(
            [p.name for p in self.output.iterdir()], ["coverage.json", "param_map.txt"]
        )
        path = self.output / "param_map.txt"
        planner = checkpoint_util.PartialLoadPlanner(ckpt_param_map_path=str(path))
        self.assertEqual(planner.ckpt_param_map[self.target_key], self.source_key)
        state = {self.target_key: torch.zeros_like(weight)}
        dcp.load(
            state, checkpoint_id=self.source / "model", planner=planner, no_dist=True
        )
        torch.testing.assert_close(state[self.target_key], weight, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "new destination"):
            self._generate()
        with (
            patch.object(sys, "argv", ["list", "--checkpoint_path", str(self.source)]),
            self.assertLogs(checkpoint_util.logger) as logs,
        ):
            runpy.run_module(
                "tzrec.tools.checkpoint.list_distcp_param", run_name="__main__"
            )
        self.assertIn(self.source_key, "\n".join(logs.output))

    @parameterized.expand(
        [("dtype", 8, torch.float32), ("rows", 7, torch.float16)],
        name_func=parameterized_name_func,
    )
    def test_checkpoint_mismatch(self, _name, rows, dtype):
        self._save_configs()
        dcp.save(
            {self.source_key: torch.zeros(rows, 32, dtype=dtype)},
            checkpoint_id=self.source / "model",
            no_dist=True,
        )
        with self.assertRaisesRegex(ValueError, "config and checkpoint disagree"):
            self._generate()
        self.assertFalse(self.output.exists())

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
            checkpoint_id=self.source / "model",
            no_dist=True,
        )
        self.target = self.base
        with self.assertRaisesRegex(ValueError, "Incompatible transfer"):
            self._generate()
        self.assertFalse(self.output.exists())
        report = self._generate(audit=True)
        self.assertEqual(report["matched"], 1)
        self.assertFalse(report["ready"])
        self.assertIn("torch.float16", report["blocked_dense"][bias])
        self.assertIn("[1, 8]", report["blocked_dense"][weight])
        self.assertIn("[1, 16]", report["blocked_dense"][weight])
        self.assertFalse(report["dense"])
        self.assertTrue({bias, weight}.isdisjoint(report["fresh_dense"]))

    @parameterized.expand(
        [("audit", True), ("generate", False)], name_func=parameterized_name_func
    )
    def test_cli(self, _case, audit):
        self._save_configs()
        dcp.save(
            {self.source_key: torch.ones(8, 32, dtype=torch.float16)},
            checkpoint_id=self.source / "model",
            no_dist=True,
        )
        args = [
            "dlrm_to_hstu",
            f"--base-config={self.base}",
            f"--hstu-config={self.target}",
            f"--source={self.source}",
            f"--output={self.output}",
        ]
        if audit:
            args.append("--audit")
        with patch.object(sys, "argv", args):
            converter.main()
        report = json.loads((self.output / "coverage.json").read_text())
        self.assertTrue(report["ready"])
        self.assertEqual(report["audit_only"], audit)
        self.assertEqual((self.output / "param_map.txt").exists(), not audit)

    def test_same_name_weights_use_default_lookup(self):
        self._save_configs()
        bias = "model.output_mlp.bias"
        dcp.save(
            {
                self.source_key: torch.ones(8, 32, dtype=torch.float16),
                bias: torch.ones(1),
            },
            checkpoint_id=self.source / "model",
            no_dist=True,
        )
        report = converter.generate_param_mapping(
            self.base, self.base, self.source, self.output
        )
        self.assertEqual(report["dense"], {bias: bias})
        self.assertNotIn(bias, report["fresh_dense"])
        planner = checkpoint_util.PartialLoadPlanner(
            ckpt_param_map_path=str(self.output / "param_map.txt")
        )
        self.assertEqual(planner.ckpt_param_map, {})
        state = {bias: torch.zeros(1)}
        dcp.load(
            state, checkpoint_id=self.source / "model", planner=planner, no_dist=True
        )
        torch.testing.assert_close(state[bias], torch.ones(1))

    def test_missing_table_and_dense_source(self):
        self._save_configs()
        bias = "model.output_mlp.bias"
        dcp.save({}, checkpoint_id=self.source / "model", no_dist=True)
        with self.assertLogs(converter.logger, level="WARNING") as logs:
            report = converter.generate_param_mapping(
                self.base, self.base, self.source, self.output
            )
        self.assertEqual(report["matched"], 0)
        self.assertIn("video_id_emb", report["fresh"])
        self.assertIn(bias, report["fresh_dense"])
        self.assertIn(self.source_key, " ".join(logs.output))
        self.assertFalse(report["blocked_dense"])
        self.assertEqual((self.output / "param_map.txt").read_text(), "")

    def test_conflict_audit(self):
        self._save_configs()
        self.video.expression = "item:other"
        self.cfg.feature_configs[1].sequence_feature.features[
            0
        ].id_feature.expression = "item:other"
        config_util.save_message(self.cfg, str(self.target))
        dcp.save(
            {self.source_key: torch.ones(8, 32, dtype=torch.float16)},
            checkpoint_id=self.source / "model",
            no_dist=True,
        )
        with self.assertRaisesRegex(ValueError, "feature identity"):
            self._generate()
        self.assertFalse(self.output.exists())
        report = self._generate(audit=True)
        self.assertFalse(report["ready"])
        self.assertIn("video_id_emb", report["blocked"])
        self.assertEqual(list(self.output.iterdir()), [self.output / "coverage.json"])

    def test_alias_and_ambiguity(self):
        self._save_configs()
        src_tables, _ = converter._collect_tables_and_state(self.base)
        table = src_tables["video_id_emb"]
        src_tables["second"] = replace(table, name="second")
        dst_tables = {"new": replace(table, name="new")}
        _, _, conflicts = converter._match_tables(src_tables, dst_tables, {})
        self.assertEqual(set(conflicts["new"]["ambiguous"]), set(src_tables))
        rules = {"tables": {"new": "second"}}
        self.assertEqual(
            converter._match_tables(src_tables, dst_tables, rules)[0], rules["tables"]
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
            self._generate(rules=rules)

    def test_id_encoding_signature(self):
        signature = converter._get_id_encoding_signature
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
        signature = converter._get_id_encoding_signature(feature)
        feature.boundaries.reverse()
        self.assertNotEqual(signature, converter._get_id_encoding_signature(feature))

    def test_alias_preserves_id_encoding(self):
        self.video.ClearField("num_buckets")
        self.video.vocab_list.extend(["a", "b"])
        self._save_configs()
        src_tables, _ = converter._collect_tables_and_state(self.base)
        self.video.vocab_list.reverse()
        self._save_configs()
        dst_tables, _ = converter._collect_tables_and_state(self.base)
        name = "video_id_emb"
        _, _, conflicts = converter._match_tables(
            src_tables, dst_tables, {"tables": {name: name}}
        )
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
        config_util.save_message(self.cfg, str(self.target))
        dcp.save({}, checkpoint_id=self.source / "model", no_dist=True)
        folder = (
            self.source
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
        with self.assertLogs(converter.logger, level="WARNING") as logs:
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
                (self.source / checkpoint_util.CKPT_META_FILENAME).write_text(
                    json.dumps({"dynamicemb_load_table_names": {folder.name: []}})
                )
            else:
                shutil.rmtree(folder)
            with self.assertLogs(converter.logger, level="WARNING") as logs:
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
                ckpt_param_map_path=str(self.output / "param_map.txt")
            )
            for name in ("uih_seq_video", "cand_seq_video"):
                key = self.target_key.replace("video_id_emb", name)
                self.assertEqual(planner.ckpt_param_map[key], self.source_key)
            self.assertEqual(report["source_dynamic_tables_used"], 1)
            self.assertFalse((self.output / "dynamicemb").exists())
            return
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
