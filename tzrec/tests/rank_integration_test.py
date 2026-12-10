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

import glob
import hashlib
import json
import os
import shutil
import unittest
from unittest import mock

import numpy as np
import torch
from google.protobuf import text_format
from pyarrow import dataset as ds
from torch.distributed.checkpoint import load

from tzrec.acc import aot_utils, trt_utils
from tzrec.constant import Mode
from tzrec.datasets.dataset import create_dataloader
from tzrec.datasets.utils import calc_remaining_intervals
from tzrec.main import _create_features
from tzrec.optim.optimizer import has_fbgemm_ftrl
from tzrec.protos.pipeline_pb2 import EasyRecConfig
from tzrec.tests import utils
from tzrec.utils import checkpoint_util, config_util, dynamicemb_util, rocksdb_util
from tzrec.utils.test_util import (
    ci_resources,
    cutlass_hstu_unavailable,
    dfs_are_close,
    gpu_unavailable,
    is_ci_nightly,
    make_test_dir,
    mark_ci_scope,
    torch_fx_tool_unavailable,
    tzrec_ext_unavailable,
)

# Full dtype matrix only in nightly; per-PR runs a fast subset.
_QUANT_EMBS = (
    ["FP32", "FP16", "INT8", "INT4", "INT2", "0"]
    if is_ci_nightly()
    else ["FP16", "INT8"]
)


@ci_resources(slots=2, split="case")
class RankIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.success = False
        self.test_dir = make_test_dir()

    def tearDown(self):
        if self.success:
            if os.path.exists(self.test_dir):
                shutil.rmtree(self.test_dir)
        os.environ.pop("INPUT_TILE", None)
        os.environ.pop("USE_RTP", None)
        os.environ.pop("INPUT_TILE_3_ONLINE", None)

    def _test_rank_nofg(self, pipeline_config_path, reserved_columns, output_columns):
        self.success = utils.test_train_eval(pipeline_config_path, self.test_dir)
        if self.success:
            self.success = utils.test_eval(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )
        if self.success:
            self.success = utils.test_predict(
                scripted_model_path=os.path.join(self.test_dir, "export"),
                predict_input_path=os.path.join(self.test_dir, r"eval_data/\*.parquet"),
                predict_output_path=os.path.join(self.test_dir, "predict_result"),
                reserved_columns=reserved_columns,
                output_columns=output_columns,
                test_dir=self.test_dir,
            )
        self.assertTrue(self.success)
        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "train/eval_result.txt"))
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "export/scripted_model.pt"))
        )

    @mark_ci_scope("gpu")
    def test_multi_tower_din_fg_encoded_train_eval_export(self):
        self._test_rank_nofg(
            "tzrec/tests/configs/multi_tower_din_mock.config",
            reserved_columns="clk",
            output_columns="probs",
        )

    def test_multi_tower_din_fg_encoded_train_eval_export_frozen_emb(self):
        self._test_rank_nofg(
            "tzrec/tests/configs/multi_tower_din_mock_frozen.config",
            reserved_columns="clk",
            output_columns="probs",
        )

    def test_dbmtl_has_sequence_fg_encoded_train_eval_export(self):
        self._test_rank_nofg(
            "tzrec/tests/configs/dbmtl_has_sequence_mock.config",
            reserved_columns="clk,buy",
            output_columns="probs_ctr,probs_cvr",
        )

    def test_dbmtl_has_sequence_fg_encoded_focal_loss_train_eval_export(self):
        self._test_rank_nofg(
            "tzrec/tests/configs/dbmtl_has_sequence_mock_focal_loss.config",
            reserved_columns="clk,buy",
            output_columns="probs_ctr,probs_cvr",
        )

    def test_multi_tower_din_fg_encoded_finetune(self):
        self.success = utils.test_train_eval(
            "tzrec/tests/configs/multi_tower_din_mock.config",
            os.path.join(self.test_dir, "1"),
        )
        if self.success:
            self.success = utils.test_train_eval(
                "tzrec/tests/configs/multi_tower_din_mock.config",
                os.path.join(self.test_dir, "2"),
                f"--fine_tune_checkpoint {os.path.join(self.test_dir, '1/train')}",
            )
        self.assertTrue(self.success)
        _, steps = checkpoint_util.latest_checkpoint(
            os.path.join(self.test_dir, "2/train")
        )
        self.assertGreater(steps, 5)

    def _test_rank_with_fg(self, pipeline_config_path, comp_cpu_gpu_pred_result=False):
        self.success = utils.test_train_eval(
            pipeline_config_path,
            self.test_dir,
            user_id="user_id",
            item_id="item_id",
        )
        if self.success:
            self.success = utils.test_eval(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )
        if self.success:
            self.success = utils.test_predict(
                scripted_model_path=os.path.join(self.test_dir, "export"),
                predict_input_path=os.path.join(self.test_dir, r"eval_data/\*.parquet"),
                predict_output_path=os.path.join(self.test_dir, "predict_result"),
                reserved_columns="user_id,item_id",
                output_columns="",
                test_dir=self.test_dir,
            )
        self.assertTrue(self.success)
        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "train/eval_result.txt"))
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "export/scripted_model.pt"))
        )
        if comp_cpu_gpu_pred_result and torch.cuda.is_available():
            pipeline_config = config_util.load_pipeline_config(
                os.path.join(self.test_dir, "pipeline.config")
            )
            features = _create_features(
                pipeline_config.feature_configs, pipeline_config.data_config
            )
            dataloader = create_dataloader(
                pipeline_config.data_config,
                features,
                pipeline_config.train_input_path,
                mode=Mode.PREDICT,
            )
            iterator = iter(dataloader)
            data = next(iterator)
            device = "cpu"
            model_cpu = torch.jit.load(
                os.path.join(self.test_dir, "export/scripted_model.pt"),
                map_location=device,
            )
            result_cpu = model_cpu(data.to_dict(sparse_dtype=torch.int64))
            device = "cuda:0"
            model_gpu = torch.jit.load(
                os.path.join(self.test_dir, "export/scripted_model.pt"),
                map_location=device,
            )
            result_gpu = model_gpu(data.to_dict(sparse_dtype=torch.int64), device)
            for k, v in result_gpu.items():
                torch.testing.assert_close(
                    result_cpu[k].to(device), v, rtol=5e-3, atol=1e-5
                )

    def _test_rank_with_fg_quant(self, pipeline_config_path):
        self.success = utils.test_train_eval(
            pipeline_config_path,
            self.test_dir,
            user_id="user_id",
            item_id="item_id",
        )
        for quant_emb in _QUANT_EMBS:
            test_dir = os.path.join(self.test_dir, f"quant_{quant_emb.lower()}")
            if self.success:
                self.success = utils.test_export(
                    os.path.join(self.test_dir, "pipeline.config"),
                    test_dir,
                    env_str=f"QUANT_EMB={quant_emb} QUANT_EC_EMB={quant_emb}",
                )
            if self.success:
                self.success = utils.test_predict(
                    scripted_model_path=os.path.join(test_dir, "export"),
                    predict_input_path=os.path.join(
                        self.test_dir, r"eval_data/\*.parquet"
                    ),
                    predict_output_path=os.path.join(test_dir, "predict_result"),
                    reserved_columns="user_id,item_id",
                    output_columns="",
                    test_dir=test_dir,
                )
            self.assertTrue(self.success)
            self.assertTrue(
                os.path.exists(os.path.join(test_dir, "export/scripted_model.pt"))
            )

    def _test_rank_with_fg_input_tile(
        self,
        pipeline_config_path,
    ):
        self.success = utils.test_train_eval(
            pipeline_config_path,
            self.test_dir,
            user_id="user_id",
            item_id="item_id",
        )
        if self.success:
            self.success = utils.test_eval(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )

        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "train/eval_result.txt"))
        )

        no_quant_dir = os.path.join(self.test_dir, "no_quant")
        input_tile_dir = os.path.join(self.test_dir, "input_tile")
        input_tile_dir_emb = os.path.join(self.test_dir, "input_tile_emb")
        pred_output = os.path.join(self.test_dir, "predict_result")
        tile_pred_output = os.path.join(self.test_dir, "predict_result_tile")
        tile_pred_output_emb = os.path.join(self.test_dir, "predict_result_tile_emb")

        # export quant and no-input-tile
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )
        if self.success:
            self.success = utils.test_predict(
                scripted_model_path=os.path.join(self.test_dir, "export"),
                predict_input_path=os.path.join(self.test_dir, r"eval_data/\*.parquet"),
                predict_output_path=pred_output,
                reserved_columns="user_id,item_id,clk",
                output_columns="probs",
                test_dir=self.test_dir,
            )

        # export no-quant and no-input-tile
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                no_quant_dir,
                env_str="QUANT_EMB=0",
            )

        # export quant and input-tile
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                input_tile_dir,
                env_str="QUANT_EMB=1 INPUT_TILE=2",
            )

        # predict quant and input-tile
        if self.success:
            self.success = utils.test_predict(
                scripted_model_path=os.path.join(input_tile_dir, "export"),
                predict_input_path=os.path.join(self.test_dir, r"eval_data/\*.parquet"),
                predict_output_path=tile_pred_output,
                reserved_columns="user_id,item_id,clk",
                output_columns="probs",
                test_dir=input_tile_dir,
            )
            # compare INPUT_TILE and no INPUT_TILE result consistency
            df = ds.dataset(pred_output, format="parquet").to_table().to_pandas()
            df_t = ds.dataset(tile_pred_output, format="parquet").to_table().to_pandas()
            df = df.sort_values(by=list(df.columns)).reset_index(drop=True)
            df_t = df_t.sort_values(by=list(df_t.columns)).reset_index(drop=True)
            self.assertTrue(df.equals(df_t))

        # export quant and input-tile emb
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                input_tile_dir_emb,
                env_str="QUANT_EMB=1 INPUT_TILE=3",
            )

        # predict quant and input-tile emb
        if self.success:
            self.success = utils.test_predict(
                scripted_model_path=os.path.join(input_tile_dir_emb, "export"),
                predict_input_path=os.path.join(self.test_dir, r"eval_data/\*.parquet"),
                predict_output_path=tile_pred_output_emb,
                reserved_columns="user_id,item_id,clk",
                output_columns="probs",
                test_dir=input_tile_dir_emb,
            )
            # compare INPUT_TILE and no INPUT_TILE result consistency
            df = ds.dataset(pred_output, format="parquet").to_table().to_pandas()
            df_t = (
                ds.dataset(tile_pred_output_emb, format="parquet")
                .to_table()
                .to_pandas()
            )
            df = df.sort_values(by=list(df.columns)).reset_index(drop=True)
            df_t = df_t.sort_values(by=list(df_t.columns)).reset_index(drop=True)
            self.assertTrue(df.equals(df_t))

        self.assertTrue(self.success)

        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "export/scripted_model.pt"))
        )
        self.assertTrue(
            os.path.exists(os.path.join(no_quant_dir, "export/scripted_model.pt"))
        )
        self.assertTrue(
            os.path.exists(os.path.join(input_tile_dir, "export/scripted_model.pt"))
        )
        self.assertTrue(
            os.path.exists(os.path.join(input_tile_dir_emb, "export/scripted_model.pt"))
        )
        self.assertTrue(
            os.path.exists(os.path.join(input_tile_dir_emb, "export/model_acc.json"))
        )
        with open(os.path.join(input_tile_dir_emb, "export/model_acc.json")) as f:
            acc_cfg = json.load(f)
            self.assertEqual(acc_cfg["QUANT_EMB"], "1")
            self.assertEqual(acc_cfg["INPUT_TILE"], "3")

        if torch.cuda.is_available():
            pipeline_config = config_util.load_pipeline_config(
                os.path.join(self.test_dir, "pipeline.config")
            )
            features = _create_features(
                pipeline_config.feature_configs, pipeline_config.data_config
            )
            utils.create_predict_data(
                pipeline_config_path=os.path.join(self.test_dir, "pipeline.config"),
                batch_size=512,
                item_id="item_id",
                output_dir=os.path.join(self.test_dir, "predict"),
            )
            dataloader = create_dataloader(
                pipeline_config.data_config,
                features,
                os.path.join(self.test_dir, "predict", "*.parquet"),
                mode=Mode.PREDICT,
            )

            os.environ["INPUT_TILE"] = "1"
            iterator = iter(dataloader)
            data = next(iterator)
            device = "cpu"

            # quant and no-input-tile
            model_cpu = torch.jit.load(
                os.path.join(self.test_dir, "export/scripted_model.pt"),
                map_location=device,
            )
            result_cpu = model_cpu(data.to_dict(sparse_dtype=torch.int64))
            device = "cuda:0"
            model_gpu = torch.jit.load(
                os.path.join(self.test_dir, "export/scripted_model.pt"),
                map_location=device,
            )
            result_gpu = model_gpu(data.to_dict(sparse_dtype=torch.int64), device)
            result_dict_json_path = os.path.join(self.test_dir, "result_gpu.json")
            utils.save_predict_result_json(result_gpu, result_dict_json_path)
            for k, v in result_gpu.items():
                torch.testing.assert_close(
                    result_cpu[k].to(device), v, rtol=5e-3, atol=1e-5
                )

            # no-quant and no-input-tile
            model_gpu_no_quant = torch.jit.load(
                os.path.join(self.test_dir, "no_quant/export/scripted_model.pt"),
                map_location=device,
            )
            result_gpu_no_quant = model_gpu_no_quant(
                data.to_dict(sparse_dtype=torch.int64), device
            )
            result_dict_json_path = os.path.join(
                self.test_dir, "result_gpu_no_quant.json"
            )
            utils.save_predict_result_json(result_gpu_no_quant, result_dict_json_path)

            # quant and input-tile
            model_gpu_input_tile = torch.jit.load(
                os.path.join(self.test_dir, "input_tile/export/scripted_model.pt"),
                map_location=device,
            )
            os.environ["INPUT_TILE"] = "2"
            dataloader = create_dataloader(
                pipeline_config.data_config,
                features,
                os.path.join(self.test_dir, "predict", "*.parquet"),
                mode=Mode.PREDICT,
            )
            iterator_input_tile = iter(dataloader)
            data_input_tile = next(iterator_input_tile)
            result_gpu_input_tile = model_gpu_input_tile(
                data_input_tile.to(device=device).to_dict(sparse_dtype=torch.int64),
                device,
            )
            result_dict_json_path = os.path.join(
                self.test_dir, "result_gpu_input_tile.json"
            )
            utils.save_predict_result_json(result_gpu_input_tile, result_dict_json_path)

            # quant and input-tile emb
            model_gpu_input_tile_emb = torch.jit.load(
                os.path.join(self.test_dir, "input_tile_emb/export/scripted_model.pt"),
                map_location=device,
            )
            result_gpu_input_tile_emb = model_gpu_input_tile_emb(
                data_input_tile.to(device=device).to_dict(sparse_dtype=torch.int64),
                device,
            )

            # tile is all same sa no-tile
            for k, v in result_gpu.items():
                torch.testing.assert_close(result_gpu_input_tile[k].to(device), v)

            # tile emb is all same sa no-tile
            for k, v in result_gpu.items():
                torch.testing.assert_close(result_gpu_input_tile_emb[k].to(device), v)

            # tile is all same, the atol is because the quant
            for k, v in result_gpu_no_quant.items():
                torch.testing.assert_close(
                    result_gpu_input_tile[k].to(device), v, rtol=1e-4, atol=1e-4
                )

    def _test_rank_with_fg_aot_input_tile(self, pipeline_config_path, aot_mode="1"):
        self.success = utils.test_train_eval(
            pipeline_config_path, self.test_dir, user_id="user_id", item_id="item_id"
        )
        if self.success:
            self.success = utils.test_eval(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )

        input_tile_dir = os.path.join(self.test_dir, "input_tile")
        input_tile_dir_emb = os.path.join(self.test_dir, "input_tile_emb")
        pred_output = os.path.join(self.test_dir, "predict_result")
        tile_pred_output = os.path.join(self.test_dir, "predict_result_tile")
        tile_pred_output_emb = os.path.join(self.test_dir, "predict_result_tile_emb")
        eval_glob = (
            r"eval_data/\*.parquet" if aot_mode == "2" else r"eval_data/part-0.parquet"
        )
        base_env = (
            f"QUANT_EC_EMB=1 ENABLE_AOT={aot_mode}"
            if aot_mode == "2"
            else f"ENABLE_AOT={aot_mode}"
        )

        # export quant and no-input-tile
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                self.test_dir,
                env_str=base_env,
            )
        if self.success:
            self.success = utils.test_predict(
                scripted_model_path=os.path.join(self.test_dir, "export"),
                predict_input_path=os.path.join(self.test_dir, r"eval_data/\*.parquet"),
                predict_output_path=pred_output,
                reserved_columns="user_id,item_id,clk",
                output_columns="probs",
                test_dir=self.test_dir,
            )

        # export quant and input-tile
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                input_tile_dir,
                env_str=f"QUANT_EC_EMB=1 INPUT_TILE=2 ENABLE_AOT={aot_mode}",
            )
        if self.success:
            self.success = utils.test_predict(
                scripted_model_path=os.path.join(input_tile_dir, "export"),
                predict_input_path=os.path.join(self.test_dir, eval_glob),
                predict_output_path=tile_pred_output,
                reserved_columns="user_id,item_id,clk",
                output_columns="probs",
                test_dir=input_tile_dir,
            )

        # export quant and input-tile emb
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                input_tile_dir_emb,
                env_str=f"QUANT_EC_EMB=1 INPUT_TILE=3 ENABLE_AOT={aot_mode}",
            )
        if self.success:
            self.success = utils.test_predict(
                scripted_model_path=os.path.join(input_tile_dir_emb, "export"),
                predict_input_path=os.path.join(self.test_dir, eval_glob),
                predict_output_path=tile_pred_output_emb,
                reserved_columns="user_id,item_id,clk",
                output_columns="probs",
                test_dir=input_tile_dir_emb,
            )

        self.assertTrue(self.success)
        self.success = False
        for export_root in (self.test_dir, input_tile_dir, input_tile_dir_emb):
            export_dir = os.path.join(export_root, "export")
            self.assertTrue(
                os.path.exists(os.path.join(export_dir, "aoti/aoti_model.pt2"))
            )
            with open(os.path.join(export_dir, "model_acc.json")) as f:
                self.assertEqual(json.load(f).get("ENABLE_AOT"), aot_mode)
            if aot_mode == "2":
                self.assertFalse(
                    os.path.exists(os.path.join(export_dir, "scripted_sparse_model.pt"))
                )
                self.assertFalse(
                    os.path.exists(os.path.join(export_dir, "scripted_model.pt"))
                )

        if aot_mode == "2":
            df = ds.dataset(pred_output, format="parquet").to_table().to_pandas()
            df = df.sort_values(by=list(df.columns)).reset_index(drop=True)
            for tile_out in (tile_pred_output, tile_pred_output_emb):
                df_t = ds.dataset(tile_out, format="parquet").to_table().to_pandas()
                df_t = df_t.sort_values(by=list(df_t.columns)).reset_index(drop=True)
                self.assertTrue(dfs_are_close(df, df_t, 1e-4))

            # Verify online-tiled forward (user_bs=1, batch_size=512) matches no-tile.
            pipeline_config = config_util.load_pipeline_config(
                os.path.join(self.test_dir, "pipeline.config")
            )
            features = _create_features(
                pipeline_config.feature_configs, pipeline_config.data_config
            )
            utils.create_predict_data(
                pipeline_config_path=os.path.join(self.test_dir, "pipeline.config"),
                batch_size=512,
                item_id="item_id",
                output_dir=os.path.join(self.test_dir, "predict"),
            )
            device = torch.device("cuda:0")
            predict_parquet = os.path.join(self.test_dir, "predict", "*.parquet")
            with mock.patch.dict(os.environ, {"INPUT_TILE": "1"}):
                dl = create_dataloader(
                    pipeline_config.data_config,
                    features,
                    predict_parquet,
                    mode=Mode.PREDICT,
                )
                batch_no_tile = next(iter(dl)).to_dict(sparse_dtype=torch.int64)
            model_no_tile = aot_utils.load_model_aot(
                os.path.join(self.test_dir, "export"), device
            )
            with torch.no_grad():
                res_no_tile = model_no_tile(batch_no_tile, device)

            for tile_val, tile_root in (
                ("2", input_tile_dir),
                ("3", input_tile_dir_emb),
            ):
                with mock.patch.dict(
                    os.environ, {"INPUT_TILE": tile_val, "INPUT_TILE_3_ONLINE": "1"}
                ):
                    dl_tile = create_dataloader(
                        pipeline_config.data_config,
                        features,
                        predict_parquet,
                        mode=Mode.PREDICT,
                    )
                    batch_tile = next(iter(dl_tile)).to_dict(sparse_dtype=torch.int64)
                self.assertEqual(batch_tile["user_id.lengths"].numel(), 1)
                self.assertEqual(int(batch_tile["batch_size"].item()), 512)
                model_tile = aot_utils.load_model_aot(
                    os.path.join(tile_root, "export"), device
                )
                with torch.no_grad():
                    res_tile = model_tile(batch_tile, device)
                torch.testing.assert_close(
                    res_tile["probs"], res_no_tile["probs"], rtol=1e-4, atol=1e-4
                )
        self.success = True

    def _test_rank_with_fg_trt(self, pipeline_config_path, predict_columns):
        # Random-label mock trains to logit~=0, where TRT's per-process reduction
        # nondeterminism is kappa-amplified into a flaky ~1e-3 prob diff. A confident
        # model (label encoded into raw_1 + a few epochs) removes the amplification.
        self.success = utils.test_train_eval(
            pipeline_config_path,
            self.test_dir,
            user_id="user_id",
            item_id="item_id",
            learnable_label="raw_1",
            num_epochs=3,
        )
        if self.success:
            self.success = utils.test_eval(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )

        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "train/eval_result.txt"))
        )

        # disable tf32 so baseline and TRT engine both run strict fp32; export_config
        # is the export/predict authority in allow_tf32_for_export
        test_config_path = os.path.join(self.test_dir, "pipeline.config")
        pipeline_config = config_util.load_pipeline_config(test_config_path)
        pipeline_config.export_config.cudnn_allow_tf32 = False
        pipeline_config.export_config.cuda_matmul_allow_tf32 = False
        config_util.save_message(pipeline_config, test_config_path)

        trt_dir = os.path.join(self.test_dir, "trt")
        input_tile_trt_dir = os.path.join(self.test_dir, "input_tile_trt")
        input_tile_emb_trt_dir = os.path.join(self.test_dir, "input_tile_emb_trt")

        pred_output = os.path.join(self.test_dir, "predict_result")
        trt_pred_output = os.path.join(self.test_dir, "predict_result_trt")
        tile_trt_pred_output = os.path.join(self.test_dir, "predict_result_tile_trt")
        tile_trt_pred_output_emb = os.path.join(
            self.test_dir, "predict_result_tile_emb_trt"
        )

        output_columns = "probs"
        # quant and no-input-tile
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )
        if self.success:
            self.success = utils.test_predict(
                scripted_model_path=os.path.join(self.test_dir, "export"),
                predict_input_path=os.path.join(self.test_dir, r"eval_data/\*.parquet"),
                predict_output_path=pred_output,
                reserved_columns="user_id,item_id,clk",
                output_columns=output_columns,
                test_dir=self.test_dir,
            )

        # quant and and trt
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                trt_dir,
                env_str="ENABLE_TRT=1 DEBUG_TRT=1",
            )

        # predict quant and trt
        if self.success:
            self.success = utils.test_predict(
                scripted_model_path=os.path.join(trt_dir, "export"),
                predict_input_path=os.path.join(self.test_dir, r"eval_data/\*.parquet"),
                predict_output_path=trt_pred_output,
                reserved_columns="user_id,item_id,clk",
                output_columns=output_columns,
                test_dir=trt_dir,
            )
            # compare TRT and origin result consistency
            df = ds.dataset(pred_output, format="parquet").to_table().to_pandas()
            df_t = ds.dataset(trt_pred_output, format="parquet").to_table().to_pandas()
            df = df.sort_values(by=predict_columns).reset_index(drop=True)
            df_t = df_t.sort_values(by=predict_columns).reset_index(drop=True)
            self.assertTrue(dfs_are_close(df, df_t, 2e-5))

        # quant and input-tile and trt
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                input_tile_trt_dir,
                env_str="ENABLE_TRT=1 DEBUG_TRT=1 INPUT_TILE=2",
            )
        if self.success:
            self.success = utils.test_predict(
                scripted_model_path=os.path.join(input_tile_trt_dir, "export"),
                predict_input_path=os.path.join(self.test_dir, r"eval_data/\*.parquet"),
                predict_output_path=tile_trt_pred_output,
                reserved_columns="user_id,item_id,clk",
                output_columns=output_columns,
                test_dir=input_tile_trt_dir,
            )
            # compare INPUT_TILE+TRT and origin result consistency
            df = ds.dataset(pred_output, format="parquet").to_table().to_pandas()
            df_t = (
                ds.dataset(tile_trt_pred_output, format="parquet")
                .to_table()
                .to_pandas()
            )
            df = df.sort_values(by=predict_columns).reset_index(drop=True)
            df_t = df_t.sort_values(by=predict_columns).reset_index(drop=True)
            self.assertTrue(dfs_are_close(df, df_t, 2e-5))

        # quant and input-tile emb and trt
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                input_tile_emb_trt_dir,
                env_str="ENABLE_TRT=1 DEBUG_TRT=1 INPUT_TILE=3",
            )
        if self.success:
            self.success = utils.test_predict(
                scripted_model_path=os.path.join(input_tile_emb_trt_dir, "export"),
                predict_input_path=os.path.join(self.test_dir, r"eval_data/\*.parquet"),
                predict_output_path=tile_trt_pred_output_emb,
                reserved_columns="user_id,item_id,clk",
                output_columns=output_columns,
                test_dir=input_tile_emb_trt_dir,
            )
            # compare INPUT_TILE_EMB+TRT and origin result consistency
            df = ds.dataset(pred_output, format="parquet").to_table().to_pandas()
            df_t = (
                ds.dataset(tile_trt_pred_output_emb, format="parquet")
                .to_table()
                .to_pandas()
            )
            df = df.sort_values(by=predict_columns).reset_index(drop=True)
            df_t = df_t.sort_values(by=predict_columns).reset_index(drop=True)
            self.assertTrue(dfs_are_close(df, df_t, 2e-5))

        self.assertTrue(self.success)

        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "export/scripted_model.pt"))
        )

        self.assertTrue(
            os.path.exists(os.path.join(input_tile_trt_dir, "export/scripted_model.pt"))
        )
        self.assertTrue(
            os.path.exists(
                os.path.join(input_tile_emb_trt_dir, "export/scripted_model.pt")
            )
        )
        self.assertTrue(
            os.path.exists(
                os.path.join(input_tile_emb_trt_dir, "export/model_acc.json")
            )
        )
        with open(os.path.join(input_tile_emb_trt_dir, "export/model_acc.json")) as f:
            acc_cfg = json.load(f)
            self.assertEqual(acc_cfg["ENABLE_TRT"], "1")
            self.assertEqual(acc_cfg["INPUT_TILE"], "3")

        pipeline_config = config_util.load_pipeline_config(
            os.path.join(self.test_dir, "pipeline.config")
        )
        features = _create_features(
            pipeline_config.feature_configs, pipeline_config.data_config
        )
        utils.create_predict_data(
            pipeline_config_path=os.path.join(self.test_dir, "pipeline.config"),
            batch_size=512,
            item_id="item_id",
            output_dir=os.path.join(self.test_dir, "predict"),
        )
        dataloader = create_dataloader(
            pipeline_config.data_config,
            features,
            os.path.join(self.test_dir, "predict", "*.parquet"),
            mode=Mode.PREDICT,
        )

        os.environ["INPUT_TILE"] = "1"
        iterator = iter(dataloader)
        data = next(iterator)

        # quant and no-input-tile
        device = "cuda:0"
        model_gpu = torch.jit.load(
            os.path.join(self.test_dir, "export/scripted_model.pt"), map_location=device
        )
        result_gpu = model_gpu(data.to_dict(sparse_dtype=torch.int64), device)
        result_dict_json_path = os.path.join(self.test_dir, "result_gpu.json")
        utils.save_predict_result_json(result_gpu, result_dict_json_path)

        # quant and trt
        model_gpu_trt = torch.jit.load(
            os.path.join(self.test_dir, "trt/export/scripted_model.pt"),
            map_location=device,
        )
        result_gpu_trt = model_gpu_trt(data.to_dict(sparse_dtype=torch.int64))
        result_dict_json_path = os.path.join(self.test_dir, "result_gpu_trt.json")
        utils.save_predict_result_json(result_gpu_trt, result_dict_json_path)

        # quant and input-tile and trt
        model_gpu_input_tile = torch.jit.load(
            os.path.join(self.test_dir, "input_tile_trt/export/scripted_model.pt"),
            map_location=device,
        )
        os.environ["INPUT_TILE"] = "2"
        dataloader = create_dataloader(
            pipeline_config.data_config,
            features,
            os.path.join(self.test_dir, "predict", "*.parquet"),
            mode=Mode.PREDICT,
        )
        iterator_input_tile = iter(dataloader)
        data_input_tile = next(iterator_input_tile)
        result_gpu_input_tile = model_gpu_input_tile(
            data_input_tile.to(device=device).to_dict(sparse_dtype=torch.int64)
        )
        result_dict_json_path = os.path.join(
            self.test_dir, "result_gpu_input_tile.json"
        )
        utils.save_predict_result_json(result_gpu_input_tile, result_dict_json_path)

        # quant and input-tile emb
        model_gpu_input_tile_emb = torch.jit.load(
            os.path.join(self.test_dir, "input_tile_emb_trt/export/scripted_model.pt"),
            map_location=device,
        )
        result_gpu_input_tile_emb = model_gpu_input_tile_emb(
            data_input_tile.to(device=device).to_dict(sparse_dtype=torch.int64)
        )

        # trt is all same sa no-trt
        for k in output_columns.split(","):
            torch.testing.assert_close(
                result_gpu_trt[k], result_gpu[k], rtol=2e-5, atol=5e-5
            )

        # tile & trt is all same sa no-tile-trt
        for k in output_columns.split(","):
            torch.testing.assert_close(
                result_gpu_input_tile[k], result_gpu[k], rtol=2e-5, atol=5e-5
            )

        # tile emb & trt is all same sa no-tile-trt
        for k in output_columns.split(","):
            torch.testing.assert_close(
                result_gpu_input_tile_emb[k], result_gpu[k], rtol=2e-5, atol=5e-5
            )

    def test_multi_tower_din_with_fg_train_eval_export(self):
        self._test_rank_with_fg(
            "tzrec/tests/configs/multi_tower_din_fg_mock.config",
            comp_cpu_gpu_pred_result=True,
        )

    @unittest.skipIf(*gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_multi_tower_din_with_fg_fp16_ga_train_eval_export(self):
        self._test_rank_with_fg(
            "tzrec/tests/configs/multi_tower_din_fg_mock_fp16_ga.config",
            comp_cpu_gpu_pred_result=True,
        )

    @unittest.skipIf(*gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_multi_tower_din_with_fg_bf16_emb_fp16_train_eval_export(self):
        self._test_rank_with_fg(
            "tzrec/tests/configs/multi_tower_din_fg_mock_bf16_emb_fp16.config",
            comp_cpu_gpu_pred_result=True,
        )

    @unittest.skipIf(*gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_multi_tower_din_zch_with_fg_train_eval_export(self):
        self._test_rank_with_fg(
            "tzrec/tests/configs/multi_tower_din_zch_fg_mock.config",
            comp_cpu_gpu_pred_result=True,
        )

    @unittest.skipIf(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        "needs >= 2 GPUs to exercise different world sizes",
    )
    @mark_ci_scope("gpu")
    def test_multi_tower_din_zch_finetune_world_size_change(self):
        # First train on 1 GPU, then finetune from that checkpoint on 2 GPUs.
        # Regression test for the assertion in MCH validate_state caused by
        # _output_segments_tensor being clobbered when the saved world size
        # differs from the current world size.
        prev_nproc = os.environ.get("TEST_NPROC_PER_NODE")
        try:
            os.environ["TEST_NPROC_PER_NODE"] = "1"
            self.success = utils.test_train_eval(
                "tzrec/tests/configs/multi_tower_din_zch_fg_mock.config",
                os.path.join(self.test_dir, "1"),
                user_id="user_id",
                item_id="item_id",
            )
            self.assertTrue(self.success)

            os.environ["TEST_NPROC_PER_NODE"] = "2"
            self.success = utils.test_train_eval(
                "tzrec/tests/configs/multi_tower_din_zch_fg_mock.config",
                os.path.join(self.test_dir, "2"),
                user_id="user_id",
                item_id="item_id",
                args_str=(
                    f"--fine_tune_checkpoint {os.path.join(self.test_dir, '1/train')}"
                ),
            )
            self.assertTrue(self.success)
            _, steps = checkpoint_util.latest_checkpoint(
                os.path.join(self.test_dir, "2/train")
            )
            self.assertGreater(steps, 0)
        finally:
            if prev_nproc is None:
                os.environ.pop("TEST_NPROC_PER_NODE", None)
            else:
                os.environ["TEST_NPROC_PER_NODE"] = prev_nproc

    @mark_ci_scope("gpu")
    def test_multi_tower_din_with_fg_export_quant(self):
        self._test_rank_with_fg_quant(
            "tzrec/tests/configs/multi_tower_din_fg_mock.config"
        )

    def test_multi_tower_din_with_fg_adagrad_init_acc_train_eval_export(self):
        self._test_rank_with_fg(
            "tzrec/tests/configs/multi_tower_din_fg_mock_adagrad_init_acc.config"
        )

    def test_multi_tower_din_with_fg_gradient_clipping_train_eval_export(self):
        self._test_rank_with_fg(
            "tzrec/tests/configs/multi_tower_din_fg_mock_gradient_clipping.config"
        )

    def test_multi_tower_din_with_fg_train_eval_export_input_tile(self):
        self._test_rank_with_fg_input_tile(
            "tzrec/tests/configs/multi_tower_din_fg_mock.config"
        )

    def test_multi_tower_din_with_fg_train_eval_export_input_tile_3_online(self):
        """Test INPUT_TILE=3 with INPUT_TILE_3_ONLINE=1 (jagged tensor mode)."""
        pipeline_config_path = "tzrec/tests/configs/multi_tower_din_fg_mock.config"

        self.success = utils.test_train_eval(
            pipeline_config_path,
            self.test_dir,
            user_id="user_id",
            item_id="item_id",
        )

        # export with INPUT_TILE=3 and INPUT_TILE_3_ONLINE=1
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                self.test_dir,
                env_str="QUANT_EMB=1 INPUT_TILE=3 INPUT_TILE_3_ONLINE=1",
            )

        self.assertTrue(self.success)
        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "export/scripted_model.pt"))
        )

    @unittest.skipIf(*gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_multi_tower_din_zch_with_fg_train_eval_export_input_tile(self):
        self._test_rank_with_fg_input_tile(
            "tzrec/tests/configs/multi_tower_din_zch_fg_mock.config"
        )

    @unittest.skipIf(*gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_multi_tower_din_with_fg_train_eval_aot_export_input_tile(self):
        self._test_rank_with_fg_aot_input_tile(
            "tzrec/tests/configs/multi_tower_din_fg_mock.config"
        )

    @unittest.skipIf(*gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_multi_tower_din_with_fg_train_eval_unified_aot_export_input_tile(self):
        self._test_rank_with_fg_aot_input_tile(
            "tzrec/tests/configs/multi_tower_din_fg_mock.config", aot_mode="2"
        )

    def test_dbmtl_has_sequence_variational_dropout_train_eval_export(self):
        self.success = utils.test_train_eval(
            "tzrec/tests/configs/dbmtl_has_sequence_variational_dropout_mock.config",
            self.test_dir,
        )
        if self.success:
            self.success = utils.test_eval(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )
        if self.success:
            self.success = utils.test_feature_selection(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )

        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "train/eval_result.txt"))
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "export/scripted_model.pt"))
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "output_dir/pipeline.config"))
        )

    def test_multi_tower_din_predict_checkpoint(self):
        self.success = utils.test_train_eval(
            "tzrec/tests/configs/multi_tower_din_fg_mock.config",
            self.test_dir,
            user_id="user_id",
            item_id="item_id",
            num_rows=8192 * 16 + 1,
        )
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                self.test_dir,
                env_str="QUANT_EMB=FP32",
            )
        predict_output_path = os.path.join(self.test_dir, "predict_result")
        predict_ckpt_path = os.path.join(self.test_dir, "predict_ckpt_result")
        if self.success:
            self.success = utils.test_predict(
                os.path.join(self.test_dir, "export"),
                predict_input_path=os.path.join(self.test_dir, r"eval_data/\*.parquet"),
                predict_output_path=predict_output_path,
                reserved_columns="user_id,item_id,clk",
                output_columns="",
                test_dir=self.test_dir,
            )
        if self.success:
            self.success = utils.test_predict_checkpoint(
                os.path.join(self.test_dir, "pipeline.config"),
                predict_input_path=os.path.join(self.test_dir, r"eval_data/\*.parquet"),
                predict_output_path=predict_ckpt_path,
                reserved_columns="user_id,item_id,clk",
                output_columns="",
                test_dir=self.test_dir,
            )
        self.assertTrue(self.success)
        predict_columns = ["user_id", "item_id", "clk", "probs"]
        df1 = ds.dataset(predict_output_path, format="parquet").to_table().to_pandas()
        df2 = ds.dataset(predict_ckpt_path, format="parquet").to_table().to_pandas()
        self.assertEqual(len(df2), 8192 * 16 + 1)
        df1 = df1.sort_values(by=predict_columns).reset_index(drop=True)
        df2 = df2.sort_values(by=predict_columns).reset_index(drop=True)
        self.assertTrue(dfs_are_close(df1, df2, 1e-6))

    def _test_rank_dlrm_hstu_train_eval_export(self, export_env_str: str):
        self.success = utils.test_train_eval(
            "tzrec/tests/configs/dlrm_hstu_kuairand_1k.config",
            self.test_dir,
        )
        if self.success:
            self.success = utils.test_eval(
                os.path.join(self.test_dir, "pipeline.config"),
                self.test_dir,
            )
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                self.test_dir,
                env_str=export_env_str,
                additional_export_config='{"cand_seq_pk": "cand_seq"}',
            )
        predict_output_path = os.path.join(self.test_dir, "predict_result")
        predict_ckpt_path = os.path.join(self.test_dir, "predict_ckpt_result")
        if self.success:
            self.success = utils.test_predict(
                os.path.join(self.test_dir, "export"),
                predict_input_path="data/test/kuairand-1k-eval-c4096-s100.parquet",
                predict_output_path=predict_output_path,
                reserved_columns="user_id,cand_seq__video_id",
                output_columns="",
                test_dir=self.test_dir,
            )
        if self.success:
            self.success = utils.test_predict_checkpoint(
                os.path.join(self.test_dir, "pipeline.config"),
                predict_input_path="data/test/kuairand-1k-eval-c4096-s100.parquet",
                predict_output_path=predict_ckpt_path,
                reserved_columns="user_id,cand_seq__video_id",
                output_columns="",
                test_dir=self.test_dir,
            )
        self.assertTrue(self.success)
        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "export/aoti/aoti_model.pt2"))
        )
        # Verify model_acc.json contains HSTU-related fields
        model_acc_path = os.path.join(self.test_dir, "export/model_acc.json")
        self.assertTrue(os.path.exists(model_acc_path))
        with open(model_acc_path) as f:
            acc_cfg = json.load(f)
            self.assertEqual(acc_cfg["cand_seq_pk"], "cand_seq")

    @mark_ci_scope("h20", "gpu")
    @unittest.skipIf(*gpu_unavailable)
    def test_rank_dlrm_hstu_train_eval_export(self):
        # Default path: legacy two-stage export (sparse JIT + dense AOTI).
        self._test_rank_dlrm_hstu_train_eval_export(export_env_str="ENABLE_AOT=1")
        # Two-stage export must produce both the JIT sparse model and the
        # AOTI dense model.
        self.assertTrue(
            os.path.exists(
                os.path.join(self.test_dir, "export/scripted_sparse_model.pt")
            )
        )
        with open(os.path.join(self.test_dir, "export/model_acc.json")) as f:
            self.assertEqual(json.load(f).get("ENABLE_AOT"), "1")

    @mark_ci_scope("h20", "gpu")
    @unittest.skipIf(*gpu_unavailable)
    def test_rank_dlrm_hstu_train_eval_export_unified_aot(self):
        # Unified AOTI export (ENABLE_AOT=2): fused sparse+dense single .pt2.
        self._test_rank_dlrm_hstu_train_eval_export(export_env_str="ENABLE_AOT=2")
        # Unified export must NOT produce the legacy JIT sparse model file.
        self.assertFalse(
            os.path.exists(
                os.path.join(self.test_dir, "export/scripted_sparse_model.pt")
            )
        )
        # model_acc.json must explicitly record ENABLE_AOT=2.
        with open(os.path.join(self.test_dir, "export/model_acc.json")) as f:
            acc_cfg = json.load(f)
            self.assertEqual(acc_cfg.get("ENABLE_AOT"), "2")

    @mark_ci_scope("h20", "gpu")
    @unittest.skipIf(*gpu_unavailable)
    def test_rank_dlrm_hstu_train_eval_export_autotune_with_sample_inputs(self):
        # Exercise the AOTI_AUTOTUNE_WITH_SAMPLE_INPUTS path with a small
        # MAX_EXPORT_BATCH_SIZE so the FX-Interpreter bench walk stays light.
        self._test_rank_dlrm_hstu_train_eval_export(
            export_env_str=(
                "ENABLE_AOT=1 AOTI_AUTOTUNE_WITH_SAMPLE_INPUTS=1 "
                "MAX_EXPORT_BATCH_SIZE=2"
            )
        )
        with open(os.path.join(self.test_dir, "export/model_acc.json")) as f:
            acc_cfg = json.load(f)
            self.assertEqual(acc_cfg.get("AOTI_AUTOTUNE_WITH_SAMPLE_INPUTS"), "1")
            self.assertEqual(acc_cfg.get("MAX_EXPORT_BATCH_SIZE"), "2")

    @mark_ci_scope("h20", "gpu")
    @unittest.skipIf(*cutlass_hstu_unavailable)
    @unittest.skipIf(*gpu_unavailable)
    def test_rank_dlrm_hstu_cutlass_train_eval_export(self):
        self.success = utils.test_train_eval(
            "tzrec/tests/configs/dlrm_hstu_cutlass_kuairand_1k.config", self.test_dir
        )
        if self.success:
            self.success = utils.test_eval(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                self.test_dir,
                env_str="ENABLE_AOT=1",
                additional_export_config='{"cand_seq_pk": "cand_seq"}',
            )
        predict_output_path = os.path.join(self.test_dir, "predict_result")
        if self.success:
            self.success = utils.test_predict(
                os.path.join(self.test_dir, "export"),
                predict_input_path="data/test/kuairand-1k-eval-c4096-s100.parquet",
                predict_output_path=predict_output_path,
                reserved_columns="user_id,cand_seq__video_id",
                output_columns="",
                test_dir=self.test_dir,
            )
        self.assertTrue(self.success)

    @mark_ci_scope("h20", "gpu")
    @unittest.skipIf(*cutlass_hstu_unavailable)
    @unittest.skipIf(*gpu_unavailable)
    def test_rank_ultra_hstu_cutlass_train_eval_export(self):
        self.success = utils.test_train_eval(
            "tzrec/tests/configs/ultra_hstu_cutlass_kuairand_1k.config",
            self.test_dir,
        )
        if self.success:
            self.success = utils.test_eval(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                self.test_dir,
                env_str="ENABLE_AOT=1",
                additional_export_config='{"cand_seq_pk": "cand_seq"}',
            )
        predict_output_path = os.path.join(self.test_dir, "predict_result")
        if self.success:
            self.success = utils.test_predict(
                os.path.join(self.test_dir, "export"),
                predict_input_path="data/test/kuairand-mot-1k-eval-c4096-s100.parquet",
                predict_output_path=predict_output_path,
                reserved_columns="user_id,cand_seq__video_id",
                output_columns="",
                test_dir=self.test_dir,
            )
        self.assertTrue(self.success)

    @unittest.skipIf(
        gpu_unavailable[0] or not dynamicemb_util.has_dynamicemb,
        "dynamicemb not available.",
    )
    @mark_ci_scope("gpu")
    def test_multi_tower_din_with_dynamicemb_train_eval_export_predict(self):
        self.success = utils.test_train_eval(
            "tzrec/tests/configs/multi_tower_din_fg_dynamicemb_mock.config",
            self.test_dir,
            user_id="user_id",
            item_id="item_id",
        )
        if self.success:
            self.success = utils.test_eval(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                self.test_dir,
            )
        self.assertTrue(self.success)
        self.success = False
        export_dir = os.path.join(self.test_dir, "export")
        torch.jit.load(os.path.join(export_dir, "scripted_model.pt"))
        sparse_dir = os.path.join(export_dir, "sparse")
        with open(os.path.join(sparse_dir, "sparse_embedding.json")) as f:
            metadata = json.load(f)
        dynamic_tables = [info for info in metadata.values() if info["is_dynamic"]]
        self.assertTrue(dynamic_tables)
        checkpoint_path, _ = checkpoint_util.latest_checkpoint(
            os.path.join(self.test_dir, "train")
        )
        assert checkpoint_path is not None
        key_files = glob.glob(
            os.path.join(checkpoint_path, "dynamicemb", "*", "*_emb_keys.rank_*")
        )
        checkpoint_rows = sum(os.path.getsize(path) // 8 for path in key_files)
        self.assertGreater(checkpoint_rows, 0)
        self.assertEqual(
            sum(info["shape"][0] for info in dynamic_tables), checkpoint_rows
        )
        dynamic_npz_files = sorted(
            glob.glob(os.path.join(sparse_dir, "sparse_dynamic_embedding-*.npz"))
        )
        self.assertEqual(
            [os.path.basename(p) for p in dynamic_npz_files],
            [
                "sparse_dynamic_embedding-00-of-02.npz",
                "sparse_dynamic_embedding-01-of-02.npz",
            ],
        )
        part_arrays = [np.load(p) for p in dynamic_npz_files]
        try:
            for info in dynamic_tables:
                keys = np.concatenate(
                    [arrays[info["key_name"]] for arrays in part_arrays], axis=0
                )
                values = np.concatenate(
                    [arrays[info["value_name"]] for arrays in part_arrays], axis=0
                )
                scores = np.concatenate(
                    [arrays[info["score_name"]] for arrays in part_arrays], axis=0
                )
                self.assertEqual(len(keys), info["shape"][0])
                self.assertEqual(values.shape, tuple(info["shape"]))
                self.assertEqual(len(scores), len(keys))
        finally:
            for arrays in part_arrays:
                arrays.close()
        predict_input_path = os.path.join(self.test_dir, r"eval_data/\*.parquet")
        predict_ckpt_path = os.path.join(self.test_dir, "predict_ckpt_result")
        self.success = utils.test_predict_checkpoint(
            os.path.join(self.test_dir, "pipeline.config"),
            predict_input_path=predict_input_path,
            predict_output_path=predict_ckpt_path,
            reserved_columns="user_id,item_id,clk",
            output_columns="probs",
            test_dir=self.test_dir,
        )
        # INT8 rows dequantize to fp16, hence the looser tolerance.
        for name, env_str, abs_tol in [
            ("export", None, 1e-5),
            ("export_int8", "USE_DISTRIBUTED_EMBEDDING=1 DIST_QUANT=INT8", 2e-2),
        ]:
            export_dir = os.path.join(self.test_dir, name)
            predict_output_path = os.path.join(self.test_dir, f"predict_{name}")
            if self.success and env_str is not None:
                self.success = utils.test_export(
                    os.path.join(self.test_dir, "pipeline.config"),
                    self.test_dir,
                    export_dir=export_dir,
                    env_str=env_str,
                )
            if self.success:
                self.success = utils.test_predict(
                    scripted_model_path=export_dir,
                    predict_input_path=predict_input_path,
                    predict_output_path=predict_output_path,
                    reserved_columns="user_id,item_id,clk",
                    output_columns="probs",
                    test_dir=self.test_dir,
                )
            self.assertTrue(self.success)
            predict_columns = ["user_id", "item_id", "clk"]
            df = ds.dataset(predict_output_path, format="parquet").to_table()
            df_ckpt = ds.dataset(predict_ckpt_path, format="parquet").to_table()
            df = df.to_pandas().sort_values(by=predict_columns, ignore_index=True)
            df_ckpt = df_ckpt.to_pandas().sort_values(
                by=predict_columns, ignore_index=True
            )
            self.success = dfs_are_close(df, df_ckpt, abs_tol)
            self.assertTrue(self.success, name)

        self.success = False
        trained_config_path = os.path.join(self.test_dir, "pipeline.config")
        bf16_config_path = os.path.join(self.test_dir, "pipeline_bf16.config")
        bf16_config = config_util.load_pipeline_config(trained_config_path)
        bf16_config.export_config.mixed_precision = "BF16"
        config_util.save_message(bf16_config, bf16_config_path)

        # INT8 rows dequantize to fp16 and BF16 autocast lowers dense precision,
        # hence the looser 2e-2 tolerance compared to FP32.
        aot_cases = [
            (
                "export_aot_fp32",
                trained_config_path,
                "USE_DISTRIBUTED_EMBEDDING=1 ENABLE_AOT=2",
                1e-4,
                None,
            ),
            (
                "export_aot_int8",
                trained_config_path,
                "USE_DISTRIBUTED_EMBEDDING=1 ENABLE_AOT=2 DIST_QUANT=INT8",
                2e-2,
                4,
            ),
            (
                "export_aot_int8_bf16",
                bf16_config_path,
                "USE_DISTRIBUTED_EMBEDDING=1 ENABLE_AOT=2 DIST_QUANT=INT8",
                2e-2,
                None,
            ),
        ]
        for name, cfg_path, env_str, abs_tol, predict_threads in aot_cases:
            export_dir = os.path.join(self.test_dir, name)
            predict_output_path = os.path.join(self.test_dir, f"predict_{name}")
            ok = utils.test_export(
                cfg_path,
                self.test_dir,
                export_dir=export_dir,
                env_str=env_str,
            )
            self.assertTrue(ok, name)
            self.assertTrue(
                os.path.exists(os.path.join(export_dir, "aoti/aoti_model.pt2")), name
            )
            self.assertTrue(
                os.path.exists(os.path.join(export_dir, "dense_meta.json")), name
            )
            with open(os.path.join(export_dir, "dense_meta.json")) as f:
                dense_meta = json.load(f)
            self.assertIn("sequence__ec", dense_meta, name)
            with open(os.path.join(export_dir, "model_acc.json")) as f:
                acc_cfg = json.load(f)
            self.assertEqual(acc_cfg.get("ENABLE_AOT"), "2", name)
            self.assertEqual(acc_cfg.get("DISTRIBUTED_EMBEDDING"), "1", name)
            self.assertEqual(acc_cfg.get("INPUT_TILE"), "3", name)
            sparse_dir = os.path.join(export_dir, "sparse")
            self.assertTrue(
                os.path.exists(os.path.join(sparse_dir, "sparse_embedding.json")), name
            )
            self.assertTrue(
                glob.glob(os.path.join(sparse_dir, "sparse_*embedding*.npz")), name
            )
            self.assertFalse(
                os.path.exists(os.path.join(export_dir, "scripted_model.pt")), name
            )
            self.assertFalse(
                os.path.exists(os.path.join(export_dir, "scripted_sparse_model.pt")),
                name,
            )

            ok = utils.test_predict(
                scripted_model_path=export_dir,
                predict_input_path=predict_input_path,
                predict_output_path=predict_output_path,
                reserved_columns="user_id,item_id,clk",
                output_columns="probs",
                test_dir=self.test_dir,
                predict_threads=predict_threads,
            )
            self.assertTrue(ok, name)
            df = ds.dataset(predict_output_path, format="parquet").to_table()
            df = df.to_pandas().sort_values(by=predict_columns, ignore_index=True)
            self.assertTrue(dfs_are_close(df, df_ckpt, abs_tol), name)

        self.success = True

    # id_1 is a regular embedding table, the rest are dynamicemb, so one run
    # covers FTRL on both the fused TBE kernel and the dynamicemb path.
    @unittest.skipIf(
        gpu_unavailable[0]
        or not dynamicemb_util.has_dynamicemb
        or not has_fbgemm_ftrl(),
        "dynamicemb or the fbgemm_gpu / torchrec FTRL embedding kernel is not "
        "available.",
    )
    @mark_ci_scope("gpu")
    def test_multi_tower_din_with_dynamicemb_ftrl_train_eval(self):
        self.success = utils.test_train_eval(
            "tzrec/tests/configs/multi_tower_din_dynamicemb_ftrl_mock.config",
            self.test_dir,
        )
        if self.success:
            self.success = utils.test_eval(
                os.path.join(self.test_dir, "pipeline.config"), self.test_dir
            )
        self.assertTrue(self.success)

    @unittest.skipIf(
        gpu_unavailable[0]
        or not dynamicemb_util.has_dynamicemb
        or tzrec_ext_unavailable[0],
        "GPU, dynamicemb, or tzrec_ext not available.",
    )
    @mark_ci_scope("gpu")
    def test_multi_tower_din_with_dynamicemb_rocksdb(self):
        nproc = utils._get_nproc_per_node()
        rocksdb_root = os.path.join(self.test_dir, "rocksdb")
        model_dir = os.path.join(self.test_dir, "train")
        delta_dir = os.path.join(self.test_dir, "delta_dump")
        max_capacity = 16384
        # Each offloaded table is 8192 rows/rank * (1024 * 4B + 16B RowWiseAdagrad)
        # ~= 32.1 MiB built-in DDR (~24.1 MiB HYBRID at cache_load_factor=0.25).
        # Capping remaining DDR at 20 MiB/rank (< 24.1 MiB) guarantees MILP
        # offloads all four tables to RocksDB on any GPU topology while still
        # leaving ~19 MiB/rank for host DDR row caches.
        config = EasyRecConfig()
        text_format.Parse(
            f"""
            train_input_path: ""
            eval_input_path: ""
            model_dir: "{model_dir}"
            train_config {{
                sparse_optimizer {{
                    adagrad_optimizer {{
                        lr: 0.01
                        initial_accumulator_value: 0.1
                    }}
                    constant_learning_rate {{}}
                }}
                dense_optimizer {{
                    adam_optimizer {{
                        lr: 0.001
                    }}
                    constant_learning_rate {{}}
                }}
                num_steps: 40
                save_checkpoints_steps: 20
                log_step_count_steps: 10
                rocksdb_config {{
                    root_dir: "{rocksdb_root}"
                    sst_block_size_bytes: 2048
                    block_align: true
                    num_db_shards_per_rank: 2
                    background_io_base_rate_per_rank_mib_per_sec: 64
                    background_io_max_rate_per_rank_mib_per_sec: 256
                    async_writeback: true
                    score_cache_bytes_per_rank: 4194304
                    score_cache_bucket_capacity: 4
                    write_buffer_bytes_per_rank: 33554432
                    block_cache_data_bytes_per_rank: 16777216
                    enable_row_cache: true
                    row_cache_admit_prob: 0.5
                }}
                delta_embedding_dump_config {{
                    paired_dump_interval_steps: 4
                    output_dir: "{delta_dir}"
                    dump_evicted_tombstones: true
                }}
            }}
            eval_config {{}}
            data_config {{
                batch_size: 512
                dataset_type: ParquetDataset
                fg_mode: FG_NONE
                label_fields: "clk"
                num_workers: 2
            }}
            feature_configs {{
                id_feature {{
                    feature_name: "user_id"
                    expression: "user:user_id"
                    embedding_dim: 1024
                    dynamicemb {{
                        max_capacity: {max_capacity}
                        cache_load_factor: 0.25
                        score_strategy: "STEP"
                        init_capacity_per_rank: 4096
                        initializer_args {{
                            mode: "NORMAL"
                            std_dev: 0.05
                        }}
                    }}
                }}
            }}
            feature_configs {{
                id_feature {{
                    feature_name: "item_id"
                    expression: "item:item_id"
                    num_buckets: 4096
                    embedding_dim: 16
                }}
            }}
            feature_configs {{
                id_feature {{
                    feature_name: "id_mem"
                    expression: "user:id_mem"
                    embedding_dim: 16
                    dynamicemb {{
                        max_capacity: 4096
                        score_strategy: "NO_EVICTION"
                        init_capacity_per_rank: 2048
                        initializer_args {{
                            mode: "NORMAL"
                            std_dev: 0.05
                        }}
                    }}
                }}
            }}
            feature_configs {{
                id_feature {{
                    feature_name: "id_lfu"
                    expression: "item:id_lfu"
                    embedding_dim: 1024
                    dynamicemb {{
                        max_capacity: {max_capacity}
                        cache_load_factor: 0.25
                        score_strategy: "LFU"
                        init_capacity_per_rank: 4096
                        initializer_args {{
                            mode: "NORMAL"
                            std_dev: 0.05
                        }}
                    }}
                }}
            }}
            feature_configs {{
                id_feature {{
                    feature_name: "id_ts"
                    expression: "user:id_ts"
                    embedding_dim: 1024
                    dynamicemb {{
                        max_capacity: {max_capacity}
                        cache_load_factor: 0.25
                        score_strategy: "TIMESTAMP"
                        init_capacity_per_rank: 4096
                        frequency_admission_strategy {{
                            threshold: 2
                        }}
                        initializer_args {{
                            mode: "NORMAL"
                            std_dev: 0.05
                        }}
                    }}
                }}
            }}
            feature_configs {{
                sequence_id_feature {{
                    feature_name: "seq_id"
                    expression: "user:seq_id"
                    sequence_length: 4
                    sequence_delim: "|"
                    embedding_dim: 1024
                    dynamicemb {{
                        max_capacity: {max_capacity}
                        cache_load_factor: 0.25
                        score_strategy: "STEP"
                        init_capacity_per_rank: 4096
                        initializer_args {{
                            mode: "NORMAL"
                            std_dev: 0.05
                        }}
                    }}
                }}
            }}
            feature_configs {{
                raw_feature {{
                    feature_name: "raw_1"
                    expression: "item:raw_1"
                }}
            }}
            model_config {{
                feature_groups {{
                    group_name: "deep"
                    feature_names: "user_id"
                    feature_names: "item_id"
                    feature_names: "id_mem"
                    feature_names: "id_ts"
                    feature_names: "raw_1"
                    group_type: DEEP
                }}
                feature_groups {{
                    group_name: "seq"
                    feature_names: "id_lfu"
                    feature_names: "seq_id"
                    group_type: SEQUENCE
                }}
                multi_tower_din {{
                    towers {{
                        input: "deep"
                        mlp {{
                            hidden_units: [128, 64]
                        }}
                    }}
                    din_towers {{
                        input: "seq"
                        attn_mlp {{
                            hidden_units: [64, 32]
                        }}
                    }}
                    final {{
                        hidden_units: [32]
                    }}
                }}
                metrics {{
                    auc {{}}
                }}
                losses {{
                    binary_cross_entropy {{}}
                }}
            }}
            """,
            config,
        )

        features = _create_features(list(config.feature_configs), config.data_config)
        inputs = utils.build_mock_input_fg_encoded(
            features, user_id="user_id", item_id="item_id"
        )
        rocksdb_features = ("user_id", "id_lfu", "id_ts", "seq_id")
        for feat_name in rocksdb_features:
            # Exceed max_capacity so training spills GPU cache to RocksDB,
            # reads back on misses, and triggers maybe_evict_records().
            inputs[feat_name].num_ids = 3 * max_capacity
        config.train_input_path, _ = utils.create_mock_data(
            os.path.join(self.test_dir, "train_data"),
            inputs,
            list(config.data_config.label_fields),
            num_rows=65536,
            num_parts=nproc * 2,
        )
        config.eval_input_path, _ = utils.create_mock_data(
            os.path.join(self.test_dir, "eval_data"),
            inputs,
            list(config.data_config.label_fields),
            num_rows=4096,
            num_parts=nproc * 2,
            unique_id="item_id",
        )
        config_path = os.path.join(self.test_dir, "pipeline.config")
        config_util.save_message(config, config_path)

        shared = rocksdb_util.shared_storage(nproc, config.train_config.rocksdb_config)
        host_limit_bytes = nproc * (shared.ddr + (20 << 20))
        env_str = f"HOST_MEMORY_LIMIT_BYTES={host_limit_bytes}"
        run_id = hashlib.sha1(os.path.realpath(model_dir).encode()).hexdigest()[:12]

        def assert_working_dbs_cleaned(stage: str) -> None:
            for rank in range(nproc):
                rank_dir = os.path.join(rocksdb_root, run_id, f"rank_{rank}")
                self.assertTrue(os.path.isdir(rank_dir), f"{stage}: missing {rank_dir}")
                self.assertEqual(
                    os.listdir(rank_dir),
                    [],
                    f"{stage}: leaked working DB dirs under {rank_dir}",
                )

        self.assertTrue(
            utils.test_train_eval(config_path, self.test_dir, env_str=env_str)
        )
        with open(os.path.join(self.test_dir, "log_train_eval.txt")) as f:
            train_log = f.read()
        offload_lines = [
            line
            for line in train_log.splitlines()
            if "dynamicemb tables offloaded to RocksDB" in line
        ]
        self.assertTrue(offload_lines, "expected RocksDB offload log line")
        offload_line = offload_lines[-1]
        for feat_name in rocksdb_features:
            self.assertIn(f"{feat_name}_emb", offload_line)
        self.assertNotIn("id_mem_emb", offload_line)
        self.assertIn("row_cache=", offload_line)
        assert_working_dbs_cleaned("train")

        config.train_config.num_steps = 60
        config_util.save_message(config, config_path)
        self.assertTrue(
            utils.test_train_eval(
                config_path,
                self.test_dir,
                args_str="--continue_train",
                env_str=env_str,
            )
        )
        checkpoint_path, steps = checkpoint_util.latest_checkpoint(model_dir)
        assert checkpoint_path is not None
        self.assertEqual(steps, 59)
        assert_working_dbs_cleaned("continue_train")

        self.assertTrue(utils.test_eval(config_path, self.test_dir, env_str=env_str))
        self.assertTrue(os.path.exists(os.path.join(model_dir, "eval_result.txt")))
        assert_working_dbs_cleaned("eval")

        predict_input_path = os.path.join(self.test_dir, r"eval_data/\*.parquet")
        predict_ckpt_path = os.path.join(self.test_dir, "predict_ckpt_result")
        self.assertTrue(
            utils.test_predict_checkpoint(
                config_path,
                predict_input_path=predict_input_path,
                predict_output_path=predict_ckpt_path,
                reserved_columns="item_id,clk",
                output_columns="probs",
                test_dir=self.test_dir,
                env_str=env_str,
            )
        )
        assert_working_dbs_cleaned("predict_checkpoint")

        self.assertTrue(utils.test_export(config_path, self.test_dir, env_str=env_str))
        assert_working_dbs_cleaned("export")

        export_dir = os.path.join(self.test_dir, "export")
        sparse_dir = os.path.join(export_dir, "sparse")
        with open(os.path.join(sparse_dir, "sparse_embedding.json")) as f:
            metadata = json.load(f)
        dynamic_tables = {
            name.rsplit(".", 1)[-1]: info
            for name, info in metadata.items()
            if info["is_dynamic"]
        }
        self.assertEqual(
            set(dynamic_tables),
            {f"{name}_emb" for name in (*rocksdb_features, "id_mem")},
        )
        key_files = glob.glob(
            os.path.join(checkpoint_path, "dynamicemb", "*", "*_emb_keys.rank_*")
        )
        checkpoint_rows = sum(os.path.getsize(path) // 8 for path in key_files)
        self.assertEqual(
            sum(info["shape"][0] for info in dynamic_tables.values()), checkpoint_rows
        )

        exported_tables = {}
        dynamic_npz_files = sorted(
            glob.glob(os.path.join(sparse_dir, "sparse_dynamic_embedding-*.npz"))
        )
        part_arrays = [np.load(p) for p in dynamic_npz_files]
        try:
            for emb_name, info in dynamic_tables.items():
                keys = np.concatenate(
                    [arrays[info["key_name"]] for arrays in part_arrays], axis=0
                )
                values = np.concatenate(
                    [arrays[info["value_name"]] for arrays in part_arrays], axis=0
                )
                exported_tables[emb_name] = dict(zip(keys.tolist(), values))
        finally:
            for arrays in part_arrays:
                arrays.close()

        # Verify RocksDB capacity eviction bounded persisted rows below total
        # injected unique keys (3 * max_capacity = 49152).
        for feat_name in ("user_id", "id_lfu", "seq_id"):
            self.assertGreater(len(exported_tables[f"{feat_name}_emb"]), 0)
            self.assertLess(
                len(exported_tables[f"{feat_name}_emb"]),
                2 * max_capacity,
            )

        predict_export_path = os.path.join(self.test_dir, "predict_export")
        self.assertTrue(
            utils.test_predict(
                scripted_model_path=export_dir,
                predict_input_path=predict_input_path,
                predict_output_path=predict_export_path,
                reserved_columns="item_id,clk",
                output_columns="probs",
                test_dir=self.test_dir,
            )
        )
        df_ckpt = (
            ds.dataset(predict_ckpt_path, format="parquet")
            .to_table()
            .to_pandas()
            .sort_values(by=["item_id"], ignore_index=True)
        )
        df_export = (
            ds.dataset(predict_export_path, format="parquet")
            .to_table()
            .to_pandas()
            .sort_values(by=["item_id"], ignore_index=True)
        )
        self.assertTrue(dfs_are_close(df_export, df_ckpt, 1e-5))

        delta_files = glob.glob(os.path.join(delta_dir, "step_*", "*.parquet"))
        self.assertTrue(delta_files, "expected delta dump parquet shards")
        delta_df = ds.dataset(delta_files, format="parquet").to_table().to_pandas()
        rocksdb_emb_names = {f"{name}_emb" for name in rocksdb_features}
        delta_df["emb_name"] = delta_df["table_fqn"].str.rsplit(".", n=1).str[-1]
        rocksdb_delta = delta_df[delta_df["emb_name"].isin(rocksdb_emb_names)]
        self.assertIn("model_delta_tracker", set(rocksdb_delta["source"]))
        self.assertIn("dynamicemb_evicted", set(rocksdb_delta["source"]))
        latest_delta = rocksdb_delta.sort_values(by=["global_step"]).drop_duplicates(
            subset=["emb_name", "key_id"], keep="last"
        )
        for row in latest_delta.itertuples(index=False):
            vec = np.asarray(row.embedding, dtype=np.float32)
            table = exported_tables[row.emb_name]
            if row.source == "dynamicemb_evicted":
                np.testing.assert_array_equal(vec, np.zeros_like(vec))
                self.assertNotIn(int(row.key_id), table)
            else:
                self.assertIn(int(row.key_id), table)
                np.testing.assert_allclose(vec, table[int(row.key_id)], atol=1e-6)

        self.success = True

    @unittest.skipIf(
        gpu_unavailable[0] or not trt_utils.has_tensorrt, "tensorrt not available."
    )
    @mark_ci_scope("gpu")
    def test_multi_tower_with_fg_train_eval_export_trt(self):
        self._test_rank_with_fg_trt(
            "tzrec/tests/configs/multi_tower_din_fg_mock.config",
            predict_columns=["user_id", "item_id", "clk", "probs"],
        )

    @unittest.skipIf(
        gpu_unavailable[0] or not trt_utils.has_tensorrt, "tensorrt not available."
    )
    @mark_ci_scope("gpu")
    def test_multi_tower_zch_with_fg_train_eval_export_trt(self):
        self._test_rank_with_fg_trt(
            "tzrec/tests/configs/multi_tower_din_zch_fg_mock_nodice.config",
            predict_columns=["user_id", "item_id", "clk", "probs"],
        )

    @unittest.skipIf(*torch_fx_tool_unavailable)
    @unittest.skipIf(
        not dynamicemb_util.has_dynamicemb,
        "dynamicemb not available (config sets `dynamicemb { }` on features).",
    )
    @unittest.skipIf(*gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_multi_tower_din_rtp_train_export(self):
        # set USE_RTP env here for gen correct rtp style train/eval data
        os.environ["USE_RTP"] = "1"
        self.success = utils.test_train_eval(
            "tzrec/tests/configs/multi_tower_din_fg_rtp_mock.config",
            self.test_dir,
            user_id="user_id",
            item_id="item_id",
            env_str="USE_FARM_HASH_TO_BUCKETIZE=true USE_RTP=1",
        )
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                self.test_dir,
                env_str="USE_FARM_HASH_TO_BUCKETIZE=true USE_RTP=1",
            )
        self.assertTrue(self.success)
        export_dir = os.path.join(self.test_dir, "export")
        with open(os.path.join(export_dir, "model-000000-of-000002.json")) as f:
            weight_json = json.load(f)
        with open(os.path.join(export_dir, "model-000001-of-000002.json")) as f:
            weight_json.update(json.load(f))
        self.assertTrue(
            "model.model.embedding_group.emb_impls.__BASE__.ebc.user_id_emb.values/part_0_2"
            in weight_json
        )
        self.assertTrue(
            "model.model.embedding_group.emb_impls.__BASE__.ebc.user_id_emb.values/part_1_2"
            in weight_json
        )

    @mark_ci_scope("h20", "gpu")
    @unittest.skipIf(*torch_fx_tool_unavailable)
    @unittest.skipIf(*gpu_unavailable)
    def test_dlrm_hstu_rtp_train_export(self):
        self.success = utils.test_train_eval(
            "tzrec/tests/configs/dlrm_hstu_rtp_kuairand_1k.config",
            self.test_dir,
            env_str="USE_FARM_HASH_TO_BUCKETIZE=true USE_RTP=1",
        )
        if self.success:
            self.success = utils.test_export(
                os.path.join(self.test_dir, "pipeline.config"),
                self.test_dir,
                env_str="MAX_EXPORT_BATCH_SIZE=1 USE_FARM_HASH_TO_BUCKETIZE=true USE_RTP=1",  # NOQA
                additional_export_config='{"cand_seq_pk": "cand_seq"}',
            )
        self.assertTrue(self.success)

    @unittest.skipIf(*gpu_unavailable)
    @mark_ci_scope("h20", "gpu")
    def test_sample_shuffle_train_save_resume(self):
        config = config_util.load_pipeline_config(
            "tzrec/tests/configs/sample_shuffle_mock.config"
        )
        nproc = utils._get_nproc_per_node()
        total_rows = nproc * config.data_config.batch_size * 32
        features = _create_features(list(config.feature_configs), config.data_config)
        config.train_input_path, _ = utils.create_mock_data(
            os.path.join(self.test_dir, "train_data"),
            utils.build_mock_input_fg_encoded(features),
            list(config.data_config.label_fields),
            num_rows=total_rows,
            num_parts=nproc,
        )
        config.model_dir = os.path.join(self.test_dir, "train")
        config.train_config.gradient_accumulation_steps = 2
        config.train_config.grad_scaler.init_scale = 8
        dense = config.train_config.dense_optimizer
        dense.adamw_optimizer.lr = 0.001
        part = dense.part_optimizers.add(regex_pattern=r".*\.bias")
        part.adamw_optimizer.lr = 0.002
        part.adamw_optimizer.amsgrad = True
        config.train_config.num_steps = 20
        config_path = os.path.join(self.test_dir, "pipeline.config")
        config_util.save_message(config, config_path)
        self.assertTrue(utils.test_train_eval(config_path, self.test_dir))
        ckpt = os.path.join(config.model_dir, "model.ckpt-19")
        self.assertTrue(os.path.exists(os.path.join(ckpt, "_SUCCESS")))
        state = checkpoint_util.restore_dataloader_state(ckpt) or {}
        keys = {key for key in state if ":" in key}
        self.assertTrue(keys, state)
        remaining = calc_remaining_intervals(state, config.train_input_path, total_rows)
        self.assertTrue(remaining)

        config.train_config.num_steps = 25
        config_util.save_message(config, config_path)
        self.assertTrue(
            utils.test_train_eval(config_path, self.test_dir, "--continue_train")
        )
        ckpt = os.path.join(config.model_dir, "model.ckpt-24")
        self.assertTrue(os.path.exists(os.path.join(ckpt, "_SUCCESS")))
        resumed_state = checkpoint_util.restore_dataloader_state(ckpt) or {}
        self.assertEqual(
            resumed_state.get(checkpoint_util.EPOCHS_COMPLETED, 0),
            state.get(checkpoint_util.EPOCHS_COMPLETED, 0),
        )
        self.assertTrue(keys <= resumed_state.keys())
        new_keys = [
            key
            for key in resumed_state
            if key not in state and key.startswith(config.train_input_path + ":")
        ]
        self.assertTrue(new_keys)
        for key in new_keys:
            start = int(key.rsplit(":", 1)[1])
            self.assertTrue(
                any(begin <= start < end for begin, end in remaining),
                f"resumed read at {key} is outside {remaining}",
            )

        def output_slots(step):
            width = config.model_config.deepfm.deep.hidden_units[-1]
            slots = {
                name: {
                    "step": torch.empty(()),
                    "exp_avg": torch.empty(shape),
                    "exp_avg_sq": torch.empty(shape),
                }
                for name, shape in [
                    ("model.output_mlp.weight", (1, width)),
                    ("model.output_mlp.bias", (1,)),
                ]
            }
            slots["model.output_mlp.bias"]["max_exp_avg_sq"] = torch.empty(1)
            path = os.path.join(config.model_dir, f"model.ckpt-{step}", "optimizer")
            state = {"state": slots, "grad_scaler": {"scale": 0.0}}
            load(state, checkpoint_id=path, no_dist=True)
            self.assertEqual(state["grad_scaler"]["scale"], 8)
            return state["state"]

        # Step 20 accumulates gradients before the next optimizer update.
        before = output_slots(19)
        torch.testing.assert_close(output_slots(20), before, rtol=0, atol=0)
        for slots in output_slots(24).values():
            self.assertEqual(slots["step"].item(), 12)
        self.success = True


if __name__ == "__main__":
    unittest.main()
