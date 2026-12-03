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

"""Read HF or MCore backbone weights for checkpoint restore and HF export."""

from typing import Dict, Iterable, Optional, Set, Tuple

import torch
from torch.distributed.checkpoint.default_planner import _EmptyStateDictLoadPlanner
from torch.distributed.checkpoint.state_dict_loader import (
    _load_state_dict,
    _storage_setup,
)
from transformers import AutoModelForCausalLM, PretrainedConfig


def _load_keys(path: str, keys: Set[str]) -> Dict[str, torch.Tensor]:
    """Read selected DCP keys locally without distributed collectives."""
    state: Dict[str, torch.Tensor] = {}
    _load_state_dict(
        state,
        storage_reader=_storage_setup(None, path, reader=True),
        no_dist=True,
        planner=_EmptyStateDictLoadPlanner(keys=keys),
    )
    return state


class LMCheckpoint:
    """Reuse DCP metadata and an HF weight schema within one restore or export."""

    def __init__(self, path: str, config: PretrainedConfig) -> None:
        self.path = path
        self.config = config
        reader = _storage_setup(None, path, reader=True)
        self.metadata = reader.read_metadata().state_dict_metadata
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config)
        self.hf_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        self.tied_keys = (
            set(getattr(model, "_tied_weights_keys", None) or [])
            if config.tie_word_embeddings
            else set()
        )
        self.backend: Optional[str] = None
        if self._match_keys(set(self.hf_shapes) - self.tied_keys) is not None:
            self.backend = "HUGGING_FACE"
        elif (
            self._match_keys(
                ("embedding.word_embeddings.weight", "decoder.final_layernorm.weight")
            )
            is not None
        ):
            self.backend = "MEGATRON_CORE"

    def _match_keys(self, target_keys: Iterable[str]) -> Optional[Dict[str, str]]:
        """Match backbone keys uniquely under one DCP prefix."""
        key_map = {}
        for key in target_keys:
            matches = [k for k in self.metadata if k == key or k.endswith("." + key)]
            if len(matches) != 1:
                return None
            key_map[key] = matches[0]
        if len({ck[: -len(key)] for key, ck in key_map.items()}) != 1:
            return None
        return key_map

    def _load_state(
        self, target_shapes: Dict[str, Tuple[int, ...]]
    ) -> Dict[str, torch.Tensor]:
        """Validate and load only backbone tensors, leaving sparse tables unread."""
        key_map = self._match_keys(target_shapes)
        if key_map is None:
            raise RuntimeError(
                f"Checkpoint [{self.path}] cannot map {len(target_shapes)} backbone "
                "keys to one prefix. Refusing to write a partially-loaded HF model."
            )
        drifted = [
            (key, shape, tuple(self.metadata[key_map[key]].size))
            for key, shape in target_shapes.items()
            if tuple(self.metadata[key_map[key]].size) != shape
        ]
        if drifted:
            raise RuntimeError(
                f"Checkpoint [{self.path}] tensors do not fit the backbone config: "
                f"{drifted[:3]} as (key, config shape, checkpoint shape). "
                "Refusing to write a partially-loaded HF model."
            )
        state = _load_keys(self.path, set(key_map.values()))
        return {key: state[ck] for key, ck in key_map.items()}

    def load_hf(self) -> Dict[str, torch.Tensor]:
        """Return CPU HF weights, converting MCore tensors through Bridge if needed."""
        if self.backend == "MEGATRON_CORE":
            from tzrec.modules.genrec.backbone.mcore import export_hf_from_loader

            return export_hf_from_loader(self.config, self._load_state)
        # DenseEMA omits tied parameters; ordinary model checkpoints may store both.
        shapes = {
            k: v
            for k, v in self.hf_shapes.items()
            if k not in self.tied_keys or self._match_keys((k,)) is not None
        }
        return self._load_state(shapes)
