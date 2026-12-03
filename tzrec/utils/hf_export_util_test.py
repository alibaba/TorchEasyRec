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

from tzrec.prompt.types import ResolvedSidSpace
from tzrec.utils import lm_checkpoint_util
from tzrec.utils.checkpoint_util import save_model
from tzrec.utils.hf_export_util import (
    dcp_to_hf,
    sid_space_config,
)
from tzrec.utils.lm_checkpoint_util import LMCheckpoint
from tzrec.utils.test_util import (
    create_tiny_causal_lm,
    make_test_dir,
)


def _tied_lm():
    """The tied-head backbone every case here needs; dcp_to_hf must drop the tie."""
    return create_tiny_causal_lm(64, tie_word_embeddings=True)


class _GenRec(nn.Module):
    """Stand-in for an HF-backed model, with non-backbone params beside the LM."""

    def __init__(self, lm):
        super().__init__()
        self.lm = lm
        self.other = nn.Linear(4, 4)

    def hf_backbone(self):
        return self.lm


class _TrainWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model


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

    def tearDown(self) -> None:
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_mcore_dcp_to_hf_via_bridge(self) -> None:
        from transformers import AutoModelForCausalLM

        from tzrec.modules.mcore_backbone import MCoreBackbone

        lm = _tied_lm()
        hf_state, cfg = lm.state_dict(), lm.config
        saved = nn.Module()
        saved.embedding = nn.Module()
        saved.embedding.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        saved.decoder = nn.Module()
        saved.decoder.final_layernorm = nn.LayerNorm(cfg.hidden_size)
        with torch.no_grad():
            saved.embedding.word_embeddings.weight.copy_(
                hf_state["model.embed_tokens.weight"]
            )
        ckpt_dir = self._save_ckpt(_TrainWrapper(_GenRec(saved)))

        def _fake_export(hf_config, load_state):
            self.assertIs(hf_config, cfg)
            key = "embedding.word_embeddings.weight"
            w = load_state({key: tuple(saved.embedding.word_embeddings.weight.shape)})[
                key
            ]
            return {**hf_state, "model.embed_tokens.weight": w, "lm_head.weight": w}

        out_dir = os.path.join(self.test_dir, "mcore_bridge_hf")
        with mock.patch.object(MCoreBackbone, "export_hf_from_loader", _fake_export):
            dcp_to_hf(ckpt_dir, out_dir, cfg)

        self.assertNotIn(
            "lm_head.weight", load_file(os.path.join(out_dir, "model.safetensors"))
        )
        cfg.save_pretrained(out_dir)
        restored = AutoModelForCausalLM.from_pretrained(out_dir).state_dict()
        for key, expected in hf_state.items():
            torch.testing.assert_close(restored[key], expected, atol=0, rtol=0)

    def test_detect_dcp_lm_backend(self) -> None:
        lm = _tied_lm()
        cfg = lm.config

        def detect_dcp_lm_backend(keys, config):
            with mock.patch.object(lm_checkpoint_util, "FileSystemReader") as reader:
                reader.return_value.read_metadata.return_value.state_dict_metadata = (
                    dict.fromkeys(keys)
                )
                return LMCheckpoint("unused", config).backend

        hf_keys = {"model.lm." + k for k in lm.state_dict()}
        self.assertEqual(detect_dcp_lm_backend(hf_keys, cfg), "HUGGING_FACE")

        # DenseEMA saves named_parameters(), omitting tied lm_head.weight.
        hf_ema_keys = hf_keys - {"model.lm.lm_head.weight"}
        self.assertEqual(detect_dcp_lm_backend(hf_ema_keys, cfg), "HUGGING_FACE")

        mcore_keys = {
            "model.lm.embedding.word_embeddings.weight",
            "model.lm.decoder.final_layernorm.weight",
            "model.embedding_group.table.weight",
        }
        self.assertEqual(detect_dcp_lm_backend(mcore_keys, cfg), "MEGATRON_CORE")

        # Sparse-only or mixed-prefix keys must return None.
        self.assertIsNone(
            detect_dcp_lm_backend({"model.embedding_group.table.weight"}, cfg)
        )
        self.assertIsNone(
            detect_dcp_lm_backend(
                {
                    "model.lm.embedding.word_embeddings.weight",
                    "other.lm.decoder.final_layernorm.weight",
                },
                cfg,
            )
        )

    def test_load_dcp_lm_as_hf_handles_dense_ema_without_tied_head(self) -> None:
        from torch.distributed.checkpoint import save

        lm = _tied_lm()
        wrapped = _TrainWrapper(_GenRec(lm))
        ema_dir = os.path.join(self.test_dir, "dense_ema")
        # named_parameters() deduplicates tied lm_head.weight just like DenseEMA.
        save(dict(wrapped.named_parameters()), checkpoint_id=ema_dir)
        loaded = LMCheckpoint(ema_dir, lm.config).load_hf()
        self.assertNotIn("lm_head.weight", loaded)
        self.assertIn("model.embed_tokens.weight", loaded)
        for key, value in loaded.items():
            torch.testing.assert_close(value, lm.state_dict()[key], atol=0, rtol=0)

    def _save_ckpt(self, wrapped):
        ckpt_dir = os.path.join(self.test_dir, "model.ckpt-1")
        with mock.patch("tzrec.utils.checkpoint_util.has_dynamicemb", False):
            save_model(ckpt_dir, wrapped)
        return ckpt_dir

    def _convert(self, out_name):
        """Save a checkpoint, convert it, and leave a config.json for the reload."""
        lm = _tied_lm()
        ckpt_dir = self._save_ckpt(_TrainWrapper(_GenRec(lm)))
        out_dir = os.path.join(self.test_dir, out_name)
        dcp_to_hf(ckpt_dir, out_dir, lm.config)
        # the caller composes config.json; here the backbone's own is enough
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(json.loads(lm.config.to_json_string()), f)
        return lm, out_dir

    def test_dcp_to_hf_round_trip_drops_tied_head(self) -> None:
        from transformers import AutoModelForCausalLM

        lm, out_dir = self._convert("hf_out")

        st = load_file(os.path.join(out_dir, "model.safetensors"))
        self.assertNotIn("lm_head.weight", st)
        self.assertIn("model.embed_tokens.weight", st)
        back = AutoModelForCausalLM.from_pretrained(out_dir)
        self.assertEqual(
            back.lm_head.weight.data_ptr(), back.model.embed_tokens.weight.data_ptr()
        )
        for k, v in lm.state_dict().items():
            self.assertTrue(torch.equal(back.state_dict()[k], v), k)

    def test_dcp_to_hf_refuses_keys_from_two_prefixes(self) -> None:
        """One backbone lives under one prefix; a look-alike key cannot stand in."""
        lm = _tied_lm()
        ckpt_dir = self._save_ckpt(_TrainWrapper(_GenRec(lm)))
        keys = ["model.lm." + k for k in lm.state_dict()]
        keys[0] = "other.lm." + keys[0][len("model.lm.") :]
        reader = mock.MagicMock()
        reader.read_metadata.return_value.state_dict_metadata = dict.fromkeys(keys)
        patched = mock.patch.object(
            lm_checkpoint_util, "FileSystemReader", return_value=reader
        )
        out_dir = os.path.join(self.test_dir, "hf_out_mixed")
        with patched, self.assertRaisesRegex(RuntimeError, "Refusing to write"):
            dcp_to_hf(ckpt_dir, out_dir, lm.config)

    def test_dcp_to_hf_loads_only_the_backbone_keys(self) -> None:
        """The rest of a genrec checkpoint is the sparse tables; never read them."""
        lm = _tied_lm()
        ckpt_dir = self._save_ckpt(_TrainWrapper(_GenRec(lm)))
        original = lm_checkpoint_util._load_state_dict_from_keys
        requested = []

        def _spy(keys=None, **kwargs):
            requested.append(keys)
            return original(keys, **kwargs)

        with mock.patch.object(lm_checkpoint_util, "_load_state_dict_from_keys", _spy):
            out_dir = os.path.join(self.test_dir, "hf_out_keys")
            dcp_to_hf(ckpt_dir, out_dir, lm.config)
        self.assertEqual(len(requested), 1)
        self.assertIsNotNone(requested[0])
        self.assertFalse([k for k in requested[0] if ".other." in k])

    def test_dcp_to_hf_refuses_a_mismatched_architecture(self) -> None:
        lm = _tied_lm()
        ckpt_dir = self._save_ckpt(_TrainWrapper(_GenRec(lm)))
        # deepen the architecture so the checkpoint can no longer fill it; a
        # width change would leave the key names intact and convert happily
        cfg = lm.config.to_dict()
        cfg["num_hidden_layers"] = 4
        cfg.pop("layer_types", None)
        with self.assertRaisesRegex(RuntimeError, "Refusing to write"):
            dcp_to_hf(
                ckpt_dir,
                os.path.join(self.test_dir, "hf_out_bad"),
                type(lm.config)(**cfg),
            )

    def test_dcp_to_hf_refuses_a_shape_that_drifted(self) -> None:
        """Same key names, a resized vocabulary: the config no longer fits."""
        lm = _tied_lm()
        ckpt_dir = self._save_ckpt(_TrainWrapper(_GenRec(lm)))
        cfg = lm.config.to_dict()
        cfg["vocab_size"] += 64
        cfg.pop("layer_types", None)
        with self.assertRaisesRegex(RuntimeError, "do not fit"):
            dcp_to_hf(
                ckpt_dir,
                os.path.join(self.test_dir, "hf_out_grown"),
                type(lm.config)(**cfg),
            )

    def test_dcp_to_hf_missing_dcp_dir(self) -> None:
        empty = os.path.join(self.test_dir, "no_dcp")
        os.makedirs(empty, exist_ok=True)
        with self.assertRaisesRegex(RuntimeError, "not exists"):
            dcp_to_hf(
                empty, os.path.join(self.test_dir, "hf_out_missing"), _tied_lm().config
            )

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
