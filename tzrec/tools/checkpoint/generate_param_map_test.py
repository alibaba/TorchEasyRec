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

import io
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
        self.output_path = self.root / "mapping" / "params.txt"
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

    def _generate(self):
        return param_map.generate_param_map(
            source_config_path=self.source_config,
            target_config_path=self.target_config,
            source_checkpoint_path=self.checkpoint,
            output_path=self.output_path,
        )

    def _assert_table_restored(self, target_key, weight):
        planner = checkpoint_util.PartialLoadPlanner(
            ckpt_param_map_path=str(self.output_path)
        )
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
        self._generate()
        self.assertEqual(list(self.output_path.parent.iterdir()), [self.output_path])
        self._assert_table_restored(self.target_key, weight)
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

    def test_wide_group_with_suffix(self):
        self._save_configs()
        source = config_util.load_pipeline_config(str(self.source_config))
        source.feature_configs[0].id_feature.embedding_name = "custom_wide"
        model = source.model_config
        model.feature_groups.add(
            group_name="wide",
            group_type=model_pb2.WIDE,
            feature_names=["video_id"],
            embedding_name_suffix="v2",
        )
        model.wide_and_deep.deep.hidden_units.append(16)
        model.wide_and_deep.wide_embedding_dim = 32
        config_util.save_message(source, str(self.source_config))
        tables, _ = param_map._collect_tables_and_state(self.source_config)
        target, _ = param_map._collect_tables_and_state(self.target_config)
        video = next(table for table in target if table.key == self.target_key)
        matches, conflicts = param_map._match_tables(tables, [video])
        self.assertFalse(conflicts)
        self.assertEqual([src.name for _, src in matches], ["custom_wide"])

    def test_missing_model_checkpoint(self):
        self._save_configs()
        self.checkpoint.mkdir()
        with self.assertRaisesRegex(FileNotFoundError, "model"):
            self._generate()
        self.assertFalse(self.output_path.exists())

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
        self._generate()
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
        self.assertFalse(self.output_path.exists())

    def test_dense_conflicts(self):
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
        with self.assertRaisesRegex(ValueError, "Incompatible transfer") as error:
            self._generate()
        self.assertFalse(self.output_path.exists())
        message = str(error.exception)
        for detail in (bias, weight, "torch.float16", "[1, 8]", "[1, 16]"):
            self.assertIn(detail, message)

    def test_cli_requires_output_path(self):
        args = [
            "generate_param_map",
            f"--source_config_path={self.source_config}",
            f"--target_config_path={self.target_config}",
            f"--source_checkpoint_path={self.checkpoint}",
        ]
        with (
            patch.object(sys, "argv", args),
            patch.object(sys, "stderr", new_callable=io.StringIO) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            param_map.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--output_path", stderr.getvalue().splitlines()[-1])

    def test_cli(self):
        self._save_configs()
        dcp.save(
            {self.source_key: torch.ones(8, 32, dtype=torch.float16)},
            checkpoint_id=self.checkpoint / "model",
            no_dist=True,
        )
        args = [
            "generate_param_map",
            f"--source_config_path={self.source_config}",
            f"--target_config_path={self.target_config}",
            f"--source_checkpoint_path={self.checkpoint}",
            f"--output_path={self.output_path}",
        ]
        with patch.object(sys, "argv", args), self.assertLogs(param_map.logger) as logs:
            param_map.main()
        messages = "\n".join(logs.output)
        self.assertIn(f"{self.target_key} <- {self.source_key}", messages)
        self.assertIn("Parameter mappings: 1", messages)
        self.assertEqual(
            self.output_path.read_text(), f"{self.target_key} {self.source_key}\n"
        )

    @parameterized.expand(
        [("exists",), ("inside_checkpoint",)], name_func=parameterized_name_func
    )
    def test_invalid_output_path(self, case):
        if case == "exists":
            self.output_path = self.root / "existing.txt"
            self.output_path.write_text("original")
        else:
            self.output_path = self.checkpoint / "map.txt"
        with self.assertRaisesRegex(ValueError, "new file outside"):
            self._generate()
        if case == "exists":
            self.assertEqual(self.output_path.read_text(), "original")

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
        self.target_config = self.source_config
        with self.assertLogs(param_map.logger) as logs:
            self._generate()
        self.assertNotIn(bias, "\n".join(logs.output))
        planner = checkpoint_util.PartialLoadPlanner(
            ckpt_param_map_path=str(self.output_path)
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
        self.target_config = self.source_config
        with self.assertLogs(param_map.logger) as logs:
            self._generate()
        messages = "\n".join(logs.output)
        self.assertIn("Matched 0/1 embedding tables", messages)
        self.assertIn(bias, messages)
        self.assertIn(self.source_key, messages)
        self.assertEqual(self.output_path.read_text(), "")

    def test_incompatible_feature_identity(self):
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
        self.assertFalse(self.output_path.exists())

    def test_ambiguous_table_keeps_other_mappings(self):
        self._save_configs()
        tables, _ = param_map._collect_tables_and_state(self.source_config)
        first = tables[0]
        second = replace(first, name="second", key="second.weight")
        target = replace(first, name="new", key="new.weight")
        with self.assertLogs(param_map.logger, level="WARNING") as logs:
            matches, conflicts = param_map._match_tables(
                [first, second], [target, first]
            )
        self.assertEqual(matches, [(first, first)])
        self.assertFalse(conflicts)
        for key in (target.key, first.key, second.key):
            self.assertIn(key, logs.output[0])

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

    def test_reordered_vocab_is_incompatible(self):
        self.video.ClearField("num_buckets")
        self.video.vocab_list.extend(["a", "b"])
        self._save_configs()
        src_tables, _ = param_map._collect_tables_and_state(self.source_config)
        self.video.vocab_list.reverse()
        self._save_configs()
        dst_tables, _ = param_map._collect_tables_and_state(self.source_config)
        _, conflicts = param_map._match_tables(src_tables, dst_tables)
        self.assertIn("id_encodings", conflicts[self.source_key])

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

    def _assert_dynamic_mapping(self):
        planner = checkpoint_util.PartialLoadPlanner(
            ckpt_param_map_path=str(self.output_path)
        )
        self.assertEqual(
            planner.ckpt_param_map,
            {
                self.target_key.replace("video_id_emb", name): self.source_key
                for name in ("uih_seq_video", "cand_seq_video")
            },
        )

    @unittest.skipUnless(has_dynamicemb, "dynamicemb is not installed; skipping.")
    def test_dynamic_only_with_table_filter(self):
        folder, _ = self._dynamic_split("complete")
        shutil.rmtree(self.checkpoint / "model")
        meta = {
            "load_model": False,
            "dynamicemb_load_table_names": {folder.name: ["video_id_emb"]},
        }
        (self.checkpoint / checkpoint_util.CKPT_META_FILENAME).write_text(
            json.dumps(meta)
        )
        self._generate()
        self._assert_dynamic_mapping()

    @parameterized.expand(
        [
            ("threshold", "FP16", "FP32", 2),
            ("threshold", "FP32", "FP16", 2),
            ("drop", "BF16", "FP16", 0),
            ("new", "BF16", "FP32", 0),
            ("probability", "FP16", "FP16", 0),
        ],
        name_func=parameterized_name_func,
    )
    @unittest.skipUnless(has_dynamicemb, "dynamicemb is not installed; skipping.")
    def test_dynamic_transfer(self, case, dtype, target_dtype, counters):
        self._dynamic_split(case, dtype=dtype, target_dtype=target_dtype)
        with self.assertLogs(param_map.logger) as logs:
            self._generate()
        self._assert_dynamic_mapping()
        self.assertEqual(
            "\n".join(logs.output).count(f"2 rows, {counters} counters"), 2
        )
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
            ("empty_meta",),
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
            with self.assertLogs(param_map.logger) as logs:
                self._generate()
            self.assertIn(self.source_key, " ".join(logs.output))
            self.assertIn("0/2 dynamic", " ".join(logs.output))
            self.assertEqual(self.output_path.read_text(), "")
            return
        elif case == "missing_meta":
            (folder / "video_id_emb_opt_args.json").unlink()
            with self.assertRaises(FileNotFoundError):
                self._generate()
        elif case == "empty_meta":
            (folder / "video_id_emb_opt_args.json").write_text("{}")
            with self.assertRaisesRegex(
                ValueError, "video_id_emb_opt_args.json.*num_shards"
            ):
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
            with self.assertLogs(param_map.logger) as logs:
                self._generate()
            self.assertIn("2/2 dynamic", " ".join(logs.output))
            self._assert_dynamic_mapping()
            self.assertEqual(
                list(self.output_path.parent.iterdir()), [self.output_path]
            )
            return
        self.assertFalse(self.output_path.exists())


if __name__ == "__main__":
    unittest.main()
