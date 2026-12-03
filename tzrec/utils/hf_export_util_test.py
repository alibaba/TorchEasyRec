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
import unittest
from unittest import mock

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import AutoModelForCausalLM

from tzrec.modules.genrec.backbone import mcore as mcore_backbone
from tzrec.prompt.types import ResolvedSidSpace
from tzrec.utils import lm_checkpoint_util
from tzrec.utils.checkpoint_util import save_model
from tzrec.utils.hf_export_util import dcp_to_hf, sid_space_config
from tzrec.utils.lm_checkpoint_util import LMCheckpoint
from tzrec.utils.test_util import create_tiny_causal_lm, make_test_dir


def _space(bundle_uuid):
    return ResolvedSidSpace(
        codebook=(4, 4, 4),
        num_levels=3,
        base_vocab_size=1000,
        level_offsets=(0, 4, 8),
        band_lo=(1000, 1004, 1008),
        band_hi=(1003, 1007, 1011),
        target_vocab_size=1152,
        sentinel_token_id=None,
        eos_token_id=2,
        pad_token_id=3,
        token_format="<|sid_{i}|>",
        bundle_uuid=bundle_uuid,
    )


class HfExportUtilTest(unittest.TestCase):
    def setUp(self) -> None:
        self.test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, self.test_dir, True)
        self.out_dir = os.path.join(self.test_dir, "hf_out")
        self.lm = create_tiny_causal_lm(64, tie_word_embeddings=True)
        self.model = nn.ModuleDict(
            {"model": nn.ModuleDict({"lm": self.lm, "other": nn.Linear(4, 4)})}
        )

    def test_mcore_dcp_to_hf_via_bridge(self) -> None:
        hf_state, cfg = self.lm.state_dict(), self.lm.config
        self.model["model"]["lm"] = nn.ModuleDict(
            {
                "embedding": nn.ModuleDict(
                    {"word_embeddings": self.lm.get_input_embeddings()}
                ),
                "decoder": nn.ModuleDict(
                    {"final_layernorm": nn.LayerNorm(cfg.hidden_size)}
                ),
            }
        )
        ckpt_dir = self._save_ckpt()

        def _fake_export(hf_config, load_state):
            self.assertIs(hf_config, cfg)
            key = "embedding.word_embeddings.weight"
            w = load_state({key: tuple(hf_state["model.embed_tokens.weight"].shape)})[
                key
            ]
            return {**hf_state, "model.embed_tokens.weight": w, "lm_head.weight": w}

        with mock.patch.object(mcore_backbone, "export_hf_from_loader", _fake_export):
            dcp_to_hf(ckpt_dir, self.out_dir, cfg)
        self._assert_hf_export()

    def test_detect_dcp_lm_backend(self) -> None:
        hf_keys = {"model.lm." + k for k in self.lm.state_dict()}
        cases = [
            (hf_keys, "HUGGING_FACE"),
            # DenseEMA omits tied lm_head.weight.
            (hf_keys - {"model.lm.lm_head.weight"}, "HUGGING_FACE"),
            (
                {
                    "model.lm.embedding.word_embeddings.weight",
                    "model.lm.decoder.final_layernorm.weight",
                    "model.embedding_group.table.weight",
                },
                "MEGATRON_CORE",
            ),
            ({"model.embedding_group.table.weight"}, None),
            (
                {
                    "model.lm.embedding.word_embeddings.weight",
                    "other.lm.decoder.final_layernorm.weight",
                },
                None,
            ),
        ]
        with mock.patch.object(lm_checkpoint_util, "_storage_setup") as storage_setup:
            metadata = storage_setup.return_value.read_metadata.return_value
            for keys, expected in cases:
                with self.subTest(keys=keys):
                    metadata.state_dict_metadata = dict.fromkeys(keys)
                    self.assertEqual(
                        LMCheckpoint("unused", self.lm.config).backend, expected
                    )

    def test_load_dcp_lm_as_hf_handles_dense_ema_without_tied_head(self) -> None:
        from torch.distributed.checkpoint import save

        ema_dir = os.path.join(self.test_dir, "dense_ema")
        # named_parameters() deduplicates tied lm_head.weight just like DenseEMA.
        save(dict(self.model.named_parameters()), checkpoint_id=ema_dir)
        loaded = LMCheckpoint(ema_dir, self.lm.config).load_hf()
        self.assertNotIn("lm_head.weight", loaded)
        self.assertIn("model.embed_tokens.weight", loaded)
        expected = dict(self.lm.named_parameters())
        torch.testing.assert_close(loaded, expected, atol=0, rtol=0)

    def _save_ckpt(self):
        ckpt_dir = os.path.join(self.test_dir, "model.ckpt-1")
        with mock.patch("tzrec.utils.checkpoint_util.has_dynamicemb", False):
            save_model(ckpt_dir, self.model)
        return ckpt_dir

    def _assert_hf_export(self):
        self.lm.config.save_pretrained(self.out_dir)
        st = load_file(os.path.join(self.out_dir, "model.safetensors"))
        self.assertNotIn("lm_head.weight", st)
        self.assertIn("model.embed_tokens.weight", st)
        back = AutoModelForCausalLM.from_pretrained(self.out_dir)
        self.assertEqual(
            back.lm_head.weight.data_ptr(), back.model.embed_tokens.weight.data_ptr()
        )
        torch.testing.assert_close(
            back.state_dict(), self.lm.state_dict(), atol=0, rtol=0
        )

    def test_dcp_to_hf_round_trip_drops_tied_head(self) -> None:
        dcp_to_hf(self._save_ckpt(), self.out_dir, self.lm.config)
        self._assert_hf_export()

    def test_dcp_to_hf_refuses_keys_from_two_prefixes(self) -> None:
        """One backbone lives under one prefix; a look-alike key cannot stand in."""
        ckpt_dir = self._save_ckpt()
        keys = ["model.lm." + k for k in self.lm.state_dict()]
        keys[0] = "other.lm." + keys[0][len("model.lm.") :]
        reader = mock.MagicMock()
        reader.read_metadata.return_value.state_dict_metadata = dict.fromkeys(keys)
        patched = mock.patch.object(
            lm_checkpoint_util, "_storage_setup", return_value=reader
        )
        with patched, self.assertRaisesRegex(RuntimeError, "Refusing to write"):
            dcp_to_hf(ckpt_dir, self.out_dir, self.lm.config)

    def test_dcp_to_hf_loads_only_the_backbone_keys(self) -> None:
        """The rest of a genrec checkpoint is the sparse tables; never read them."""
        ckpt_dir = self._save_ckpt()
        with (
            mock.patch.object(
                lm_checkpoint_util,
                "_storage_setup",
                wraps=lm_checkpoint_util._storage_setup,
            ) as storage_setup,
            mock.patch.object(
                lm_checkpoint_util,
                "_load_state_dict",
                wraps=lm_checkpoint_util._load_state_dict,
            ) as load_sd,
        ):
            dcp_to_hf(ckpt_dir, self.out_dir, self.lm.config)
        self.assertGreaterEqual(storage_setup.call_count, 2)
        load_sd.assert_called_once()
        self.assertTrue(load_sd.call_args.kwargs["no_dist"])
        self.assertEqual(
            load_sd.call_args.kwargs["planner"].keys,
            {"model.lm." + k for k in self.lm.state_dict()},
        )

    def test_dcp_to_hf_refuses_a_mismatched_architecture(self) -> None:
        ckpt_dir = self._save_ckpt()
        # deepen the architecture so the checkpoint can no longer fill it; a
        # width change would leave the key names intact and convert happily
        cfg = self.lm.config.to_dict()
        cfg["num_hidden_layers"] = 4
        cfg.pop("layer_types", None)
        with self.assertRaisesRegex(RuntimeError, "Refusing to write"):
            dcp_to_hf(
                ckpt_dir,
                self.out_dir,
                type(self.lm.config)(**cfg),
            )

    def test_dcp_to_hf_refuses_a_shape_that_drifted(self) -> None:
        """Same key names, a resized vocabulary: the config no longer fits."""
        ckpt_dir = self._save_ckpt()
        cfg = self.lm.config.to_dict()
        cfg["vocab_size"] += 64
        cfg.pop("layer_types", None)
        with self.assertRaisesRegex(RuntimeError, "do not fit"):
            dcp_to_hf(
                ckpt_dir,
                self.out_dir,
                type(self.lm.config)(**cfg),
            )

    def test_dcp_to_hf_missing_dcp_dir(self) -> None:
        empty = os.path.join(self.test_dir, "no_dcp")
        os.makedirs(empty, exist_ok=True)
        with self.assertRaisesRegex(RuntimeError, "not exists"):
            dcp_to_hf(empty, self.out_dir, self.lm.config)

    def test_sid_space_config_carries_what_decoding_a_bundle_needs(self) -> None:
        self.assertEqual(
            sid_space_config(_space("b-1")),
            {
                "codebook": [4, 4, 4],
                "base_vocab_size": 1000,
                "token_format": "<|sid_{i}|>",
                "bundle_uuid": "b-1",
            },
        )

    def test_sid_space_config_omits_the_bundle_when_none_was_named(self) -> None:
        self.assertNotIn("bundle_uuid", sid_space_config(_space(None)))

    def test_sid_space_config_is_json_serializable(self) -> None:
        json.loads(json.dumps(sid_space_config(_space("b-1"))))


if __name__ == "__main__":
    unittest.main()
