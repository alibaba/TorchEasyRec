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

import glob
import hashlib
import json
import os
import shutil
import unittest
from typing import List, Optional, Tuple
from unittest import mock

import pyarrow as pa
import torch
from google.protobuf import text_format
from pyarrow import parquet as pq
from tokenizers import Tokenizer

from tzrec.datasets.data_parser import DataParser
from tzrec.main import _create_features
from tzrec.prompt.assembler import (
    CU_SEQLENS,
    HOLE_POSITIONS,
    HOLE_SLOT_COUNTS,
    INPUT_IDS,
    PromptAssembler,
)
from tzrec.prompt.compile import compile_prompt
from tzrec.prompt.hole_keys import HOLE_KEYS, HoleKeyBuilder
from tzrec.protos import data_pb2
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig
from tzrec.protos.pipeline_pb2 import EasyRecConfig
from tzrec.tests import utils
from tzrec.utils import checkpoint_util, config_util
from tzrec.utils.test_util import (
    ci_resources,
    create_genrec_test_tokenizer,
    create_tiny_causal_lm,
    flash_attn_unavailable,
    gpu_unavailable,
    make_test_dir,
    mark_ci_scope,
    mcore_unavailable,
    nv_gpu_unavailable,
)

_MOCK_CONFIG = "tzrec/tests/configs/genrec_causal_lm_model_mock.config"
_BUNDLE_UUID = "bundle-test"
_CODEBOOK = [4, 4, 4]
# the template's words plus what the tokenizer needs; mock texts use the plain ones
_WORDS = (
    "User",
    "Context",
    "History",
    "Tags",
    "Title",
    "Predict",
    ":",
    ".",
    "<unk>",
    "<|im_end|>",
)
# every slot member the served front-end reads, DEEP, dense and jagged alike
_MEMBERS = [
    "hist__sid",
    "title",
    "age",
    "city",
    "home_city",
    "context_id",
    "score",
    "tags__tag_a",
    "tags__tag_b",
    "tags__text",
]


def _md5(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _write_token_data(path: str, base_vocab_size: int, repeats: int = 2) -> str:
    """Write the unified ``{hist, answer}`` schema for token-response training.

    ``hist`` carries nested raw SID codes for the prompt feature; ``answer``
    carries final LM token ids: base-word ids and SID atoms
    (``base_vocab_size + flat``).

    Args:
        path: directory to write into.
        base_vocab_size: tokenizer size before the SID atoms were appended.
        repeats: how often to repeat the row list.

    Returns:
        The glob a data config points at.
    """

    def sid(flat: int) -> int:
        return base_vocab_size + flat

    histories = [
        [[0, 5, 10], [3, 4, 9]],
        [[1, 6, 11]],
        [[0, 5, 10], [3, 4, 9]],
        [[1, 6, 11]],
        [[0, 5, 10]],
    ]
    answers = [
        [sid(0), sid(5), sid(10)],
        [2, 3],
        [sid(0), sid(5), sid(10), sid(3)],
        [1, 4, 5],
        [sid(1), sid(6), sid(11)],
    ]
    rows = list(zip(histories, answers)) * repeats
    os.makedirs(path, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "hist": pa.array(
                    [hist for hist, _ in rows],
                    type=pa.list_(pa.list_(pa.int64())),
                ),
                "answer": pa.array(
                    [answer for _, answer in rows], type=pa.list_(pa.int64())
                ),
            }
        ),
        os.path.join(path, "part-0.parquet"),
    )
    return os.path.join(path, "*.parquet")


def _checkpoint_keys(ckpt_dir: str, component: str = "model") -> List[str]:
    """List state-dict keys stored in one distributed checkpoint component.

    Args:
        ckpt_dir: ``model.ckpt-<step>`` directory.
        component: checkpoint subdirectory (``model`` or ``dense_ema``).

    Returns:
        The saved state-dict keys.
    """
    from torch.distributed.checkpoint.state_dict_loader import _storage_setup

    component_dir = os.path.join(ckpt_dir, component)
    reader = _storage_setup(None, component_dir, reader=True)
    return list(reader.read_metadata().state_dict_metadata)


def _checkpoint_tensor(
    ckpt_dir: str, key_suffix: str, component: str = "model"
) -> torch.Tensor:
    """Load one tensor from a distributed checkpoint by state-dict key suffix.

    Args:
        ckpt_dir: ``model.ckpt-<step>`` directory.
        key_suffix: state-dict name suffix, unique across the checkpoint.
        component: checkpoint subdirectory (``model`` or ``dense_ema``).

    Returns:
        The tensor as saved.
    """
    from torch.distributed.checkpoint.state_dict_loader import (
        _load_state_dict_from_keys,
        _storage_setup,
    )

    component_dir = os.path.join(ckpt_dir, component)
    reader = _storage_setup(None, component_dir, reader=True)
    keys = [
        key
        for key in reader.read_metadata().state_dict_metadata
        if key == key_suffix or key.endswith("." + key_suffix)
    ]
    if len(keys) != 1:
        raise AssertionError(
            f"{len(keys)} checkpoint keys match [{key_suffix}] in [{ckpt_dir}]."
        )
    return _load_state_dict_from_keys(set(keys), checkpoint_id=component_dir)[keys[0]]


@ci_resources(split="case")
class GenRecIntegrationTest(unittest.TestCase):
    """train_eval -> eval -> export in subprocesses, then read the export back."""

    def setUp(self):
        self.success = False
        self.test_dir = make_test_dir()
        # the tiny LM trains on one rank, and one rank writes one sparse shard
        patcher = mock.patch.dict(os.environ, {"TEST_NPROC_PER_NODE": "1"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        if self.success and os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def _prepare_config(
        self, attn_kernel: Optional[str] = None, num_rows: int = 8
    ) -> str:
        """Write the tiny backbone, tokenizer, manifest and data; return the config.

        Args:
            attn_kernel (str, optional): transformers attn_implementation to run
                the pipeline on; the config's own default when None.
            num_rows (int): samples available for training and checkpoint resume.

        Returns:
            str: path to the written pipeline config.
        """
        backbone = os.path.join(self.test_dir, "backbone")
        create_tiny_causal_lm(64).save_pretrained(backbone)
        tokenizer = create_genrec_test_tokenizer(
            os.path.join(self.test_dir, "tok.json"), _WORDS
        )
        manifest = os.path.join(self.test_dir, "manifest.json")
        with open(manifest, "w") as f:
            json.dump({"codebook": _CODEBOOK, "bundle_uuid": _BUNDLE_UUID}, f)
        self.data_glob = utils.create_mock_prompt_data(
            os.path.join(self.test_dir, "data"),
            _CODEBOOK,
            [word for word in _WORDS if not word.startswith("<")],
            num_rows=num_rows,
        )

        # parse rather than load: loading would default the tokenize features'
        # vocab_file to the placeholder tokenizer_path before it is replaced
        config = EasyRecConfig()
        with open(_MOCK_CONFIG) as f:
            text_format.Merge(f.read(), config)
        config.train_input_path = self.data_glob
        config.eval_input_path = self.data_glob
        config.model_config.genrec_causal_lm_model.hf_model_name_or_path = backbone
        config.prompt_config.tokenizer_path = tokenizer
        config.prompt_config.sid_space.manifest_path = manifest
        if attn_kernel is not None:
            config.model_config.genrec_causal_lm_model.common.attn_kernel = attn_kernel
        config_path = os.path.join(self.test_dir, "genrec.config")
        config_util.save_message(config, config_path)
        return config_path

    def _prepare_token_assets(self) -> Tuple[str, str, str, int]:
        """Write the backbone, tokenizer and data both stages share.

        Returns:
            ``(backbone, tokenizer, data_glob, base_vocab_size)``.
        """
        backbone = os.path.join(self.test_dir, "token_backbone")
        create_tiny_causal_lm(64).save_pretrained(backbone)
        tokenizer = create_genrec_test_tokenizer(
            os.path.join(self.test_dir, "token_tok.json"), _WORDS
        )
        # SID atom token ids start at the tokenizer's own added-token size, not at
        # the HF config's vocab_size
        base_vocab_size = Tokenizer.from_file(tokenizer).get_vocab_size(
            with_added_tokens=True
        )
        data_glob = _write_token_data(
            os.path.join(self.test_dir, "token_data"), base_vocab_size
        )
        return backbone, tokenizer, data_glob, base_vocab_size

    def _prepare_token_config(
        self,
        stage_dir: str,
        lm_train_mode: int,
        num_epochs: int,
        assets: Tuple[str, str, str, int],
    ) -> str:
        """Write a token-response pipeline config under one stage directory.

        Args:
            stage_dir: stage directory the config is written into.
            lm_train_mode: ``GenRecModelConfig.LMTrainMode`` value.
            num_epochs: training epochs the config requests.
            assets: the shared backbone, tokenizer, data glob and base vocab
                size ``_prepare_token_assets`` returned.

        Returns:
            str: path to the written pipeline config.
        """
        os.makedirs(stage_dir, exist_ok=True)
        backbone, tokenizer, data_glob, _ = assets

        config = EasyRecConfig()
        config.train_input_path = data_glob
        config.eval_input_path = data_glob
        data_config = config.data_config
        # one batch covers the five rows the data repeats
        data_config.batch_size = 5
        data_config.dataset_type = data_pb2.DatasetType.ParquetDataset
        data_config.fg_mode = data_pb2.FgMode.FG_NONE
        data_config.num_workers = 1
        data_config.label_fields.append("answer")

        fc = config.feature_configs.add()
        fc.sequence_id_feature.feature_name = "hist"
        fc.sequence_id_feature.expression = "user:hist"
        fc.sequence_id_feature.value_dim = 3
        fc.sequence_id_feature.sequence_length = 4

        prompt = config.prompt_config
        prompt.tokenizer_path = tokenizer
        prompt.prompt = "History : {{hist}} Predict :"
        prompt.response = "{{answer}}"
        prompt.response_type = "TOKEN_IDS"
        prompt.response_max_length = 6
        prompt.max_length = 32
        prompt.sid_space.codebook.extend(_CODEBOOK)

        lm_config = config.model_config.genrec_causal_lm_model
        lm_config.hf_model_name_or_path = backbone
        lm_config.common.beam_widths.extend([2, 2, 2])
        lm_config.common.lm_train_mode = lm_train_mode

        config.train_config.sparse_optimizer.adagrad_optimizer.lr = 0.0
        config.train_config.sparse_optimizer.constant_learning_rate.SetInParent()
        config.train_config.dense_optimizer.adam_optimizer.lr = 0.0001
        config.train_config.dense_optimizer.constant_learning_rate.SetInParent()
        # exercise the DenseEMA hand-off from a restored Stage 1 into Stage 2
        config.train_config.dense_optimizer.ema.decay = 0.9
        config.train_config.num_epochs = num_epochs
        config.train_config.save_checkpoints_epochs = 1
        config.train_config.mixed_precision = "BF16"
        config.eval_config.SetInParent()
        config.export_config.mixed_precision = "BF16"
        config_path = os.path.join(stage_dir, "genrec_token.config")
        config_util.save_message(config, config_path)
        return config_path

    def _train_eval_export(self, attn_kernel: Optional[str] = None) -> str:
        """Run the pipeline; return the trained ``pipeline.config`` path.

        Args:
            attn_kernel (str, optional): transformers attn_implementation to run
                the pipeline on; the config's own default when None.

        Returns:
            str: path to the trained ``pipeline.config``.
        """
        config_path = self._prepare_config(attn_kernel)
        self.success = utils.test_train_eval(config_path, self.test_dir)
        trained = os.path.join(self.test_dir, "pipeline.config")
        if self.success:
            self.success = utils.test_eval(trained, self.test_dir)
        if self.success:
            self.success = utils.test_export(
                trained, self.test_dir, env_str="QUANT_EMB=0"
            )
        self.assertTrue(self.success)
        self.assertTrue(
            os.path.exists(os.path.join(self.test_dir, "train/eval_result.txt"))
        )
        return trained

    def test_genrec_new_tokens_then_full(self) -> None:
        """Stage 1 trains only new tokens; Stage 2 resumes full-parameter training."""
        pythonpath = os.environ.get("PYTHONPATH", ".")
        assets = self._prepare_token_assets()
        _, _, _, base_vocab_size = assets
        stage1 = os.path.join(self.test_dir, "stage1")
        config1 = self._prepare_token_config(
            stage1, GenRecModelConfig.NEW_TOKENS_ONLY, num_epochs=3, assets=assets
        )
        # one epoch of a three-epoch run leaves two epochs to resume while the
        # frozen vocabulary rows stay fixed across the restored optimizer state
        self.success = utils.test_train_eval(
            config1, stage1, num_epochs=1, pythonpath=pythonpath
        )
        self.assertTrue(self.success)
        stage1_model_dir = os.path.join(stage1, "train")
        ckpt_before, _ = checkpoint_util.latest_checkpoint(stage1_model_dir)
        old_rows = _checkpoint_tensor(ckpt_before, "embed_tokens.weight")[
            :base_vocab_size
        ]

        # resuming with the optimizer must still keep the frozen vocabulary rows
        # unchanged
        self.success = utils.test_train_eval(
            config1, stage1, args_str="--continue_train", pythonpath=pythonpath
        )
        self.assertTrue(self.success)
        ckpt_resumed, _ = checkpoint_util.latest_checkpoint(stage1_model_dir)
        self.assertNotEqual(ckpt_resumed, ckpt_before)
        self.assertTrue(
            torch.equal(
                _checkpoint_tensor(ckpt_resumed, "embed_tokens.weight")[
                    :base_vocab_size
                ],
                old_rows,
            )
        )
        backbone_frozen = _checkpoint_tensor(
            ckpt_resumed, "layers.0.self_attn.q_proj.weight"
        )
        stage1_ema_keys = _checkpoint_keys(ckpt_resumed, "dense_ema")
        stage1_ema_params = [key for key in stage1_ema_keys if key != "__n_averaged__"]
        self.assertTrue(stage1_ema_params)
        self.assertTrue(all(key.endswith("new_weight") for key in stage1_ema_params))

        stage2 = os.path.join(self.test_dir, "stage2")
        config2 = self._prepare_token_config(
            stage2, GenRecModelConfig.FULL, num_epochs=1, assets=assets
        )
        self.success = utils.test_train_eval(
            config2,
            stage2,
            args_str=(
                f"--fine_tune_checkpoint {stage1_model_dir} --ignore_restore_optimizer"
            ),
            pythonpath=pythonpath,
        )
        self.assertTrue(self.success)
        ckpt_full, _ = checkpoint_util.latest_checkpoint(os.path.join(stage2, "train"))
        # FULL unfreezes the backbone the first stage kept fixed
        self.assertFalse(
            torch.equal(
                _checkpoint_tensor(ckpt_full, "layers.0.self_attn.q_proj.weight"),
                backbone_frozen,
            )
        )
        # Stage 2 starts EMA fresh from the restored weights: one epoch of two
        # batches updates EMA twice instead of continuing Stage 1's six-step count.
        stage2_ema_keys = _checkpoint_keys(ckpt_full, "dense_ema")
        self.assertTrue(
            any(key.endswith("embed_tokens.weight") for key in stage2_ema_keys)
        )
        self.assertFalse(any(key.endswith("new_weight") for key in stage2_ema_keys))
        self.assertEqual(
            _checkpoint_tensor(ckpt_full, "__n_averaged__", "dense_ema").item(),
            2,
        )

    def _request(self, features, rows: int = 4):
        """What a processor hands the served front-end: FG on the first mock rows."""
        table = pq.read_table(sorted(glob.glob(self.data_glob))[0]).slice(0, rows)
        data = DataParser(features=features).parse(
            {name: table.column(name).combine_chunks() for name in table.column_names}
        )
        return {k: v for k, v in data.items() if k.split(".")[0] in _MEMBERS}

    @unittest.skipIf(*nv_gpu_unavailable)
    @unittest.skipIf(*flash_attn_unavailable)
    @unittest.skipIf(*mcore_unavailable)
    @mark_ci_scope("gpu")
    @ci_resources(slots=2, split="case")
    def test_mcore_sparse_train_resume_export(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("Requires 2 GPUs")
        from torch.distributed.checkpoint.state_dict_loader import (
            _load_state_dict_from_keys,
        )

        from tzrec.utils.checkpoint_util import latest_checkpoint

        config_path = self._prepare_config("flash_attention_2", num_rows=256)
        config = config_util.load_pipeline_config(config_path)
        common = config.model_config.genrec_causal_lm_model.common
        common.lm_backend = GenRecModelConfig.MEGATRON_CORE
        common.mcore.apply_rope_fusion = True
        common.mcore.bias_dropout_fusion = True
        config.train_config.sparse_optimizer.adagrad_optimizer.lr = 0.01
        config.train_config.dense_optimizer.adam_optimizer.fused = True
        config.train_config.ClearField("num_epochs")
        config.train_config.ClearField("save_checkpoints_epochs")
        config.train_config.num_steps = 4
        config.train_config.save_checkpoints_steps = 2
        config.train_config.gradient_accumulation_steps = 2
        config_util.save_message(config, config_path)
        with mock.patch.dict(os.environ, {"TEST_NPROC_PER_NODE": "2"}):
            self.assertTrue(utils.test_train_eval(config_path, self.test_dir))
            model_dir = os.path.join(self.test_dir, "train")
            checkpoint, step = latest_checkpoint(model_dir)
            assert checkpoint is not None
            before = _load_state_dict_from_keys(
                checkpoint_id=os.path.join(checkpoint, "model")
            )
            trained = os.path.join(self.test_dir, "pipeline.config")
            config = config_util.load_pipeline_config(trained)
            config.train_config.num_steps = 6
            config_util.save_message(config, config_path)
            os.rename(
                os.path.join(self.test_dir, "log_train_eval.txt"),
                os.path.join(self.test_dir, "log_train_initial.txt"),
            )
            self.assertTrue(
                utils.test_train_eval(
                    config_path, self.test_dir, args_str="--continue_train"
                )
            )
            checkpoint, resumed_step = latest_checkpoint(model_dir)
            assert checkpoint is not None
            self.assertGreater(resumed_step, step)
            after = _load_state_dict_from_keys(
                checkpoint_id=os.path.join(checkpoint, "model")
            )
            for component in ("embedding_group.", "projections.", "lm.decoder."):
                keys = [
                    key for key in before if component in key and key.endswith("weight")
                ]
                self.assertTrue(keys, component)
                self.assertTrue(
                    any(not torch.equal(before[key], after[key]) for key in keys),
                    component,
                )
            self.assertTrue(utils.test_eval(trained, self.test_dir))
            self.assertTrue(
                utils.test_export(trained, self.test_dir, env_str="QUANT_EMB=0")
            )
            # Direct 2-GPU predict_checkpoint on the MCore checkpoint (no export).
            predict_input_dir = os.path.join(self.test_dir, "predict_input")
            os.makedirs(predict_input_dir, exist_ok=True)
            predict_sample = pq.read_table(sorted(glob.glob(self.data_glob))[0])
            for part_idx in range(2):
                pq.write_table(
                    predict_sample.slice(part_idx * 4, 4),
                    os.path.join(predict_input_dir, f"part-{part_idx}.parquet"),
                )
            predict_dir = os.path.join(self.test_dir, "predict_ckpt")
            self.assertTrue(
                utils.test_predict_checkpoint(
                    trained,
                    os.path.join(predict_input_dir, r"\*.parquet"),
                    predict_dir,
                    "answer",
                    "generated_sids",
                    self.test_dir,
                )
            )
            predicted = pq.read_table(predict_dir)
            self.assertIn("answer", predicted.column_names)
            sids = predicted.column("generated_sids").to_pylist()
            self.assertEqual(len(sids), 8)
            for row in sids:
                self.assertEqual([len(beam) for beam in row], [3, 3])
                for beam in row:
                    self.assertTrue(
                        all(0 <= c < n for c, n in zip(beam, _CODEBOOK)), beam
                    )

            # 2-GPU cross-backend fine-tune: restore MCore checkpoint into HF.
            ft_dir = os.path.join(self.test_dir, "hf_finetune")
            os.makedirs(ft_dir, exist_ok=True)
            hf_config = config_util.load_pipeline_config(trained)
            hf_config.model_config.genrec_causal_lm_model.common.lm_backend = (
                GenRecModelConfig.HUGGING_FACE
            )
            hf_config.train_config.fine_tune_checkpoint = checkpoint
            hf_config.train_config.num_steps = 2
            hf_config.train_config.save_checkpoints_steps = 2
            hf_config_path = os.path.join(ft_dir, "hf_ft.config")
            config_util.save_message(hf_config, hf_config_path)
            self.assertTrue(utils.test_train_eval(hf_config_path, ft_dir))
        self.assertTrue(
            os.path.isfile(os.path.join(self.test_dir, "export/model.safetensors"))
        )
        self.success = True

    def test_genrec_train_eval_export(self):
        trained = self._train_eval_export()
        export_dir = os.path.join(self.test_dir, "export")
        for name in (
            "scripted_model.pt",
            "fg.json",
            "pipeline.config",
            "model_acc.json",
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        ):
            self.assertTrue(os.path.exists(os.path.join(export_dir, name)), name)
        self.assertFalse(os.path.exists(os.path.join(export_dir, "sparse")))

        config = config_util.load_pipeline_config(trained)
        # the loaded config carries the injected vocabulary, and the export
        # ships it as an FG asset beside fg.json
        title = next(
            fc.tokenize_feature
            for fc in config.feature_configs
            if fc.WhichOneof("feature") == "tokenize_feature"
        )
        tokenizer_path = config.prompt_config.tokenizer_path
        self.assertEqual(title.vocab_file, tokenizer_path)
        with open(os.path.join(export_dir, "fg.json")) as f:
            fg_title = next(
                fg
                for fg in json.load(f)["features"]
                if fg.get("feature_name") == "title"
            )
        self.assertEqual(
            _md5(os.path.join(export_dir, fg_title["vocab_file"])),
            _md5(config.prompt_config.tokenizer_path),
        )

        # the artifact is the collator's walk plus the serving-only fold
        features = _create_features(list(config.feature_configs), config.data_config)
        compiled = compile_prompt(config.prompt_config, features, ["answer"])
        data = self._request(features)
        front_end = torch.jit.load(os.path.join(export_dir, "scripted_model.pt"))
        # an LLM engine calls it with the batch alone; a processor adds a device
        out = front_end(data)
        with_device = front_end(data, torch.device("cpu"))
        walk = PromptAssembler(
            compiled.prompt_plan, compiled.sid_space, include_response=False
        )(data)
        for key in (INPUT_IDS, CU_SEQLENS, HOLE_POSITIONS, HOLE_SLOT_COUNTS):
            self.assertTrue(torch.equal(out[key], walk[key]), key)
            self.assertTrue(torch.equal(with_device[key], walk[key]), key)
        self.assertTrue(
            torch.equal(out[HOLE_KEYS], HoleKeyBuilder(compiled.prompt_plan)(data))
        )
        # profile and ctx are DEEP, one hole per row; hist_tags has two items
        self.assertEqual(out[HOLE_SLOT_COUNTS].tolist(), [4, 4, 8])
        # the two DEEP slots have equal width and share one projection module
        plan = compiled.projection_plan
        self.assertEqual(sorted(plan.projections), ["hist_tags", "user_proj"])
        self.assertEqual(plan.slot_to_module[0], plan.slot_to_module[1])
        positions = out[HOLE_POSITIONS]
        self.assertGreater(positions.numel(), 0)
        self.assertTrue(
            bool(
                torch.all(
                    out[INPUT_IDS][positions] == compiled.sid_space.sentinel_token_id
                )
            )
        )
        self.assertEqual(tuple(out["slot_embeds"].shape), (int(positions.numel()), 32))
        self.assertEqual(out["slot_embeds"].dtype, torch.float32)

        # what the engine loads beside it
        with open(os.path.join(export_dir, "config.json"), "r") as f:
            hf_config = json.load(f)
        self.assertEqual(hf_config["architectures"], ["GenRecForCausalLM"])
        self.assertEqual(hf_config["model_type"], "genrec")
        self.assertEqual(
            hf_config["text_config"]["architectures"], ["Qwen2ForCausalLM"]
        )
        self.assertEqual(hf_config["text_config"]["model_type"], "qwen2")
        self.assertEqual(hf_config["vocab_size"], compiled.sid_space.target_vocab_size)
        self.assertEqual(hf_config["eos_token_id"], compiled.sid_space.eos_token_id)
        self.assertEqual(hf_config["pad_token_id"], compiled.sid_space.pad_token_id)
        # served at the export precision, though the parameters train in FP32
        self.assertEqual(hf_config["dtype"], "bfloat16")
        self.assertEqual(hf_config["text_config"]["dtype"], "bfloat16")
        # what serving needs to decode against the bundle the model was built on
        self.assertEqual(
            hf_config["sid_space"],
            {
                "codebook": _CODEBOOK,
                "base_vocab_size": compiled.sid_space.base_vocab_size,
                "token_format": "<|sid_{i}|>",
                "bundle_uuid": _BUNDLE_UUID,
            },
        )
        from transformers import AutoTokenizer

        # the index builder derives the token base from the first SID token
        tokenizer = AutoTokenizer.from_pretrained(export_dir)
        self.assertEqual(
            tokenizer.convert_tokens_to_ids("<|sid_0|>"),
            compiled.sid_space.base_vocab_size,
        )
        self.assertEqual(tokenizer.decode([compiled.sid_space.band_lo[0]]), "<|sid_0|>")
        self.assertEqual(
            tokenizer.convert_ids_to_tokens(compiled.sid_space.sentinel_token_id),
            "<|pg_hole|>",
        )
        self.assertEqual(tokenizer.eos_token_id, compiled.sid_space.eos_token_id)

        predict_dir = os.path.join(self.test_dir, "predict")
        self.success = utils.test_predict_checkpoint(
            trained,
            self.data_glob,
            predict_dir,
            "answer",
            "generated_sids",
            self.test_dir,
        )
        self.assertTrue(self.success)
        # the export decodes on its own, with the training tokenizer gone
        os.rename(tokenizer_path, tokenizer_path + ".moved")
        export_predict_dir = os.path.join(self.test_dir, "predict_export")
        self.success = utils.test_predict(
            export_dir,
            self.data_glob,
            export_predict_dir,
            "answer",
            "generated_sids",
            self.test_dir,
        )
        self.assertTrue(self.success)
        for output_dir in (predict_dir, export_predict_dir):
            predicted = pq.read_table(output_dir)
            self.assertIn("answer", predicted.column_names)
            sids = predicted.column("generated_sids").to_pylist()
            self.assertEqual(len(sids), 8)
            for row in sids:
                self.assertEqual([len(beam) for beam in row], [3, 3])
                for beam in row:
                    self.assertTrue(
                        all(0 <= c < n for c, n in zip(beam, _CODEBOOK)), beam
                    )

    @unittest.skipIf(*nv_gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_genrec_multi_target_train_eval_0(self):
        self._multi_target_train_eval(1, "sdpa")

    @unittest.skipIf(*nv_gpu_unavailable)
    @mark_ci_scope("gpu")
    @ci_resources(slots=2, split="case")
    def test_genrec_multi_target_train_eval_1(self):
        self._multi_target_train_eval(2, "flash_attention_2")

    def _multi_target_train_eval(self, world_size, attn_kernel):
        if torch.cuda.device_count() < world_size:
            self.skipTest(f"Requires {world_size} GPUs")
        patcher = mock.patch.dict(os.environ, {"TEST_NPROC_PER_NODE": str(world_size)})
        patcher.start()
        self.addCleanup(patcher.stop)
        if attn_kernel == "flash_attention_2" and flash_attn_unavailable[0]:
            self.skipTest(flash_attn_unavailable[1])
        config_path = self._prepare_config(attn_kernel)
        config = config_util.load_pipeline_config(config_path)
        # half the rows of the first file get a second SID
        for file_index, path in enumerate(sorted(glob.glob(self.data_glob))):
            table = pq.read_table(path)
            targets = table.column("answer").to_pylist()
            targets = [
                target
                + [
                    ((code - offset + 1) % 4) + offset
                    for code, offset in zip(target, (0, 4, 8))
                ]
                if file_index == 0 and index < len(targets) // 2
                else target
                for index, target in enumerate(targets)
            ]
            table = table.set_column(
                table.schema.get_field_index("answer"),
                "answer",
                pa.array(targets, type=pa.list_(pa.int64())),
            )
            table = pa.concat_tables([table] * 32)
            pq.write_table(table, path)
        config.train_config.num_steps = 5
        config.train_config.num_epochs = 0
        config.train_config.gradient_accumulation_steps = 2
        if attn_kernel == "flash_attention_2":
            config.train_config.mixed_precision = "BF16"
        config_util.save_message(config, config_path)
        pythonpath = os.environ.get("PYTHONPATH", ".")
        self.success = utils.test_train_eval(
            config_path, self.test_dir, pythonpath=pythonpath
        )
        self.assertTrue(self.success)
        trained = os.path.join(self.test_dir, "pipeline.config")
        self.success = utils.test_eval(trained, self.test_dir, pythonpath=pythonpath)
        self.assertTrue(self.success)

    @unittest.skipIf(*nv_gpu_unavailable)
    @unittest.skipIf(*flash_attn_unavailable)
    @mark_ci_scope("gpu")
    def test_genrec_train_eval_export_on_the_varlen_kernel(self):
        """The packed forward, through the train pipeline and out to an export.

        The default kernel is SDPA, so the sibling case above covers the padded
        layout; this is the only end-to-end run of the packed one.
        """
        self._train_eval_export(attn_kernel="flash_attention_2")

    @unittest.skipIf(*gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_genrec_export_distributed_embedding(self):
        """Export a regular sparse model through the unified export path."""
        trained = self._train_eval_export()
        dist_dir = os.path.join(self.test_dir, "export_dist")
        self.success = utils.test_export(
            trained,
            self.test_dir,
            export_dir=dist_dir,
            env_str="USE_DISTRIBUTED_EMBEDDING=1 QUANT_EMB=0",
        )
        self.assertTrue(self.success)
        graph_dir = os.path.join(dist_dir, "graph")
        self.assertTrue(os.path.exists(os.path.join(graph_dir, "gm_dense.graph")))
        self.assertFalse(os.path.exists(os.path.join(graph_dir, "gm_sparse.graph")))
        sparse_dir = os.path.join(dist_dir, "sparse")
        self.assertFalse(
            os.path.exists(
                os.path.join(sparse_dir, "sparse_dynamic_embedding-00-of-01.npz")
            )
        )
        for name in (
            "sparse_embeddings-00-of-01.npz",
            "sparse_embedding.json",
            "sparse_features.json",
        ):
            self.assertTrue(os.path.exists(os.path.join(sparse_dir, name)), name)
        for name in ("config.json", "model.safetensors", "tokenizer.json"):
            self.assertTrue(os.path.exists(os.path.join(dist_dir, name)), name)
        with open(os.path.join(dist_dir, "model_acc.json"), "r") as f:
            acc_cfg = json.load(f)
            self.assertEqual(acc_cfg["DISTRIBUTED_EMBEDDING"], "1")
            self.assertEqual(acc_cfg["INPUT_TILE"], "0")
        with open(os.path.join(dist_dir, "dense_meta.json"), "r") as f:
            dense_meta = json.load(f)
        # collections form per dim, so tags__text joins tag_a's; the dense
        # score member has no sparse-stage entry and rides on its raw values;
        # BaseGenRecModel disables INPUT_TILE so profile__ctx__ebc stays untiled.
        self.assertEqual(
            dense_meta,
            {
                "sequence__ec": [
                    "tags__tag_a__ec",
                    "tags__tag_a__lengths",
                    "tags__text__ec",
                    "tags__text__lengths",
                    "tags__tag_b__ec",
                    "tags__tag_b__lengths",
                ],
                "profile__ctx__ebc": [
                    "age__ebc",
                    "city__ebc",
                    "home_city__ebc",
                    "context_id__ebc",
                ],
            },
        )

    @unittest.skipIf(*gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_genrec_distributed_aoti_export_predict(self):
        """Export a GenRec model with distributed AOTI and run predict."""
        trained = self._train_eval_export()
        dist_aot_dir = os.path.join(self.test_dir, "export_dist_aot")
        self.success = False
        self.success = utils.test_export(
            trained,
            self.test_dir,
            export_dir=dist_aot_dir,
            env_str="USE_DISTRIBUTED_EMBEDDING=1 ENABLE_AOT=2 QUANT_EMB=0",
        )
        self.assertTrue(self.success)
        self.success = False

        self.assertTrue(
            os.path.exists(os.path.join(dist_aot_dir, "aoti/aoti_model.pt2"))
        )
        self.assertTrue(os.path.exists(os.path.join(dist_aot_dir, "dense_meta.json")))
        with open(os.path.join(dist_aot_dir, "model_acc.json"), "r") as f:
            aot_acc_cfg = json.load(f)
        self.assertEqual(aot_acc_cfg.get("DISTRIBUTED_EMBEDDING"), "1")
        self.assertEqual(aot_acc_cfg.get("INPUT_TILE"), "0")
        self.assertEqual(aot_acc_cfg.get("ENABLE_AOT"), "2")

        predict_dir = os.path.join(self.test_dir, "predict_dist_aot")
        self.success = utils.test_predict(
            dist_aot_dir,
            self.data_glob,
            predict_dir,
            "answer",
            "generated_sids",
            self.test_dir,
        )
        self.assertTrue(self.success)
        predicted = pq.read_table(predict_dir)
        self.assertIn("answer", predicted.column_names)
        sids = predicted.column("generated_sids").to_pylist()
        self.assertEqual(len(sids), 8)
        for row in sids:
            self.assertEqual([len(beam) for beam in row], [3, 3])
            for beam in row:
                self.assertTrue(all(0 <= c < n for c, n in zip(beam, _CODEBOOK)), beam)


if __name__ == "__main__":
    unittest.main()
