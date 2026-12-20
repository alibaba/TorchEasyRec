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

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Set, Tuple

import torch
from torch import distributed as dist
from torch import nn, optim
from torch.distributed.checkpoint.default_planner import _EmptyStateDictLoadPlanner
from torch.distributed.checkpoint.state_dict_loader import (
    _load_state_dict,
    _storage_setup,
)
from torchrec.optim.keyed import CombinedOptimizer, OptimizerWrapper
from transformers import PretrainedConfig

from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig
from tzrec.utils.state_dict_util import strip_dmp_prefix

_HF_KEY_ANCHORS = ("model.embed_tokens.weight", "model.norm.weight")
_MCORE_KEY_ANCHORS = (
    "embedding.word_embeddings.weight",
    "decoder.final_layernorm.weight",
)


def _read_metadata(path: str) -> Dict[str, Any]:
    """Read DCP state-dict metadata via ``_storage_setup``."""
    return _storage_setup(None, path, reader=True).read_metadata().state_dict_metadata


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


def _match_keys(
    metadata: Dict[str, Any], target_keys: Iterable[str]
) -> Optional[Dict[str, str]]:
    """Match backbone keys uniquely under one DCP prefix."""
    key_map = {}
    for key in target_keys:
        matches = [k for k in metadata if k == key or k.endswith("." + key)]
        if len(matches) != 1:
            return None
        key_map[key] = matches[0]
    if len({ck[: -len(key)] for key, ck in key_map.items()}) != 1:
        return None
    return key_map


def _layer_ids(keys: Iterable[str], prefix: str = "") -> Set[int]:
    """Collect HF or MCore decoder layers under the selected backbone only."""
    layer = re.compile(re.escape(prefix) + r"(?:model|decoder)\.layers\.(\d+)\.")
    return {int(m[1]) for key in keys if (m := layer.match(key))}


def detect_lm_backend(
    metadata: Dict[str, Any], hf_keys: Optional[Iterable[str]] = None
) -> Optional["GenRecModelConfig.LMBackend"]:
    """Identify a single HF or MCore backbone in the selected DCP keys."""
    hf = _match_keys(metadata, _HF_KEY_ANCHORS) is not None
    mcore = _match_keys(metadata, _MCORE_KEY_ANCHORS) is not None
    if not hf and not mcore and hf_keys is not None:
        hf = _match_keys(metadata, hf_keys) is not None
    if hf == mcore:
        return None
    return GenRecModelConfig.HUGGING_FACE if hf else GenRecModelConfig.MEGATRON_CORE


def is_mcore_checkpoint(ckpt_dir: str) -> bool:
    """Check whether distributed export needs MCore process groups."""
    path = os.path.join(ckpt_dir, "model")
    return os.path.exists(path) and (
        detect_lm_backend(_read_metadata(path)) == GenRecModelConfig.MEGATRON_CORE
    )


class LMCheckpointReader:
    """Read LM tensors from one DCP directory, optionally scoped to a live LM."""

    def __init__(self, path: str, lm_prefixes: Tuple[str, ...] = ()) -> None:
        self.path = path
        self.metadata = _read_metadata(path)
        if lm_prefixes:
            self.metadata = {
                k: v for k, v in self.metadata.items() if k.startswith(lm_prefixes)
            }
        self.backend = detect_lm_backend(self.metadata)

    def _load_state(
        self, target_shapes: Dict[str, Tuple[int, ...]]
    ) -> Dict[str, torch.Tensor]:
        """Validate and load only backbone tensors, leaving sparse tables unread."""
        key_map = _match_keys(self.metadata, target_shapes)
        if key_map is None:
            raise RuntimeError(
                f"Checkpoint [{self.path}] cannot map {len(target_shapes)} backbone "
                "keys to one prefix. Refusing to write a partially-loaded HF model."
            )
        key, stored_key = next(iter(key_map.items()))
        prefix = stored_key.removesuffix(key)
        extra = _layer_ids(self.metadata, prefix) - _layer_ids(target_shapes)
        if extra:
            raise RuntimeError(
                f"Checkpoint [{self.path}] has extra LM layers {sorted(extra)}. "
                "Refusing to write a truncated model."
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

    def load_hf(
        self, config: PretrainedConfig, *, drop_tied: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Load complete HF weights on rank 0, omitting tied heads for export."""
        from tzrec.modules.genrec.backbone.hf_backbone import hf_meta_skeleton

        if self.backend == GenRecModelConfig.MEGATRON_CORE:
            from tzrec.modules.genrec.backbone.mcore_backbone import (
                export_hf_from_loader,
            )

            state = export_hf_from_loader(config, self._load_state)
            if not drop_tied or not config.tie_word_embeddings:
                return state
            tied = hf_meta_skeleton(config)._tied_weights_keys or ()
        else:
            model = hf_meta_skeleton(config)
            tied = (
                (model._tied_weights_keys or ()) if config.tie_word_embeddings else ()
            )
            shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
            # DenseEMA deduplicates tied parameters.
            for key in tied:
                if _match_keys(self.metadata, (key,)) is None:
                    shapes.pop(key, None)
            if (
                self.backend is None
                and detect_lm_backend(self.metadata, shapes) is None
            ):
                raise RuntimeError(
                    f"Unknown LM backend in [{self.path}]. "
                    "Refusing to write HF weights."
                )
            state = self._load_state(shapes)
        if drop_tied:
            for key in tied:
                state.pop(key, None)
        return state


def _find_restore_target(
    model: nn.Module,
) -> Optional[Tuple[Any, nn.Module, Tuple[str, ...]]]:
    """Find a duck-typed ``cross_backend_restore_target`` inside wrapped models."""
    for name, mod in model.named_modules():
        target = getattr(mod, "cross_backend_restore_target", None)
        if target is not None:
            adapter, lm = target
            lm_name = f"{name}.lm" if name else "lm"
            return adapter, lm, (f"{lm_name}.", f"{strip_dmp_prefix(lm_name)}.")
    return None


def _reset_lm_optimizer_state(
    optimizer: optim.Optimizer, lm_params: Set[nn.Parameter]
) -> None:
    """Clear optimizer state entries belonging to LM parameters."""
    if isinstance(optimizer, OptimizerWrapper):
        _reset_lm_optimizer_state(optimizer._optimizer, lm_params)
    elif isinstance(optimizer, CombinedOptimizer):
        for _, opt in optimizer.optimizers:
            _reset_lm_optimizer_state(opt, lm_params)
    else:
        for param in lm_params:
            optimizer.state.pop(param, None)


@dataclass
class CrossBackendLMRestorer:
    """Convert the LM while leaving other parameters to PartialLoadPlanner."""

    _adapter: Any
    _lm: nn.Module
    _lm_prefixes: Tuple[str, ...]
    _checkpoint: LMCheckpointReader

    @classmethod
    def create_if_needed(
        cls,
        model: nn.Module,
        model_ckpt: str,
        dense_ema_ckpt: str,
        use_dense_ema: bool,
        ckpt_param_map: Dict[str, str],
    ) -> Optional["CrossBackendLMRestorer"]:
        """Use normal DCP restore for same-backend and non-LM checkpoints."""
        found = _find_restore_target(model)
        if found is None:
            return None
        adapter, lm, prefixes = found
        reader = LMCheckpointReader(model_ckpt, prefixes)
        if not reader.metadata or reader.backend == adapter.backend:
            return None
        if reader.backend is None:
            # A partial same-backend checkpoint may lack the identifying keys.
            live_keys = {prefix + k for k in lm.state_dict() for prefix in prefixes}
            if reader.metadata.keys() <= {ckpt_param_map.get(k, k) for k in live_keys}:
                return None
            raise RuntimeError(f"Unknown LM backend in [{model_ckpt}].")
        if any(key.startswith(prefixes) for key in ckpt_param_map):
            raise ValueError(
                "Cross-backend LM conversion does not support LM key remapping."
            )
        if use_dense_ema and os.path.exists(dense_ema_ckpt):
            reader = LMCheckpointReader(dense_ema_ckpt, prefixes)
        return cls(adapter, lm, prefixes, reader)

    def exclude_lm_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Leave only non-LM keys for the ordinary DCP planner."""
        return {k: v for k, v in state.items() if not k.startswith(self._lm_prefixes)}

    def describe(self) -> str:
        """Human-readable backend transition description for logs."""
        ckpt_name = (
            GenRecModelConfig.LMBackend.Name(self._checkpoint.backend)
            if self._checkpoint.backend is not None
            else "UNKNOWN"
        )
        live_name = GenRecModelConfig.LMBackend.Name(self._adapter.backend)
        return f"checkpoint={ckpt_name}, current={live_name}"

    def restore_lm(self) -> None:
        """Convert LM weights on rank 0 via Megatron-Bridge and broadcast."""
        from tzrec.modules.genrec.backbone import mcore_backbone

        # Collective TP=PP=1 MPU init before rank-0 conversion prevents DDP deadlock.
        if dist.is_initialized():
            mcore_backbone.ensure_single_rank_mpu()

        if not dist.is_initialized() or dist.get_rank() == 0:
            hf_state = self._checkpoint.load_hf(self._adapter.hf_config(self._lm))
            self._adapter.load_hf_state(self._lm, hf_state)

        if dist.is_initialized() and dist.get_world_size() > 1:
            for tensor in (*self._lm.parameters(), *self._lm.buffers()):
                dist.broadcast(tensor.data, src=0)

    def reset_lm_optimizer_state(self, optimizer: optim.Optimizer) -> None:
        """Reset optimizer states for LM parameters while keeping sparse/projection."""
        _reset_lm_optimizer_state(optimizer, set(self._lm.parameters()))
