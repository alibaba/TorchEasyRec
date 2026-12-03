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

_MCORE_KEY_ANCHORS: Tuple[str, ...] = (
    "embedding.word_embeddings.weight",
    "decoder.final_layernorm.weight",
)


def _strip_dmp_prefix(name: str) -> str:
    """Strip TorchRec DMP / DDP wrapper prefixes from a module name."""
    for prefix in ("_dmp_wrapped_module.module.", "_dmp_wrapped_module.", "module."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    return name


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


def is_mcore_checkpoint(ckpt_dir: str) -> bool:
    """Return True when ``<ckpt_dir>/model`` carries Megatron-Core LM anchors."""
    model_ckpt = os.path.join(ckpt_dir, "model")
    if not os.path.exists(model_ckpt):
        return False
    return _match_keys(_read_metadata(model_ckpt), _MCORE_KEY_ANCHORS) is not None


class LMCheckpoint:
    """Reuse DCP metadata and an HF weight schema within one restore or export."""

    def __init__(self, path: str, config: PretrainedConfig) -> None:
        from tzrec.modules.genrec.backbone.hf_backbone import hf_meta_skeleton

        self.path = path
        self.config = config
        self.metadata = _read_metadata(path)
        model = hf_meta_skeleton(config)
        self.hf_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        self.tied_keys = (
            set(getattr(model, "_tied_weights_keys", None) or ())
            if config.tie_word_embeddings
            else set()
        )
        self.backend: Optional["GenRecModelConfig.LMBackend"] = None
        if self._match_keys(set(self.hf_shapes) - self.tied_keys) is not None:
            self.backend = GenRecModelConfig.HUGGING_FACE
        elif self._match_keys(_MCORE_KEY_ANCHORS) is not None:
            self.backend = GenRecModelConfig.MEGATRON_CORE

    def _match_keys(self, target_keys: Iterable[str]) -> Optional[Dict[str, str]]:
        """Match backbone keys uniquely under one DCP prefix."""
        return _match_keys(self.metadata, target_keys)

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
        if self.backend == GenRecModelConfig.MEGATRON_CORE:
            from tzrec.modules.genrec.backbone.mcore_backbone import (
                export_hf_from_loader,
            )

            return export_hf_from_loader(self.config, self._load_state)
        # DenseEMA omits tied parameters; ordinary model checkpoints may store both.
        shapes = {
            k: v
            for k, v in self.hf_shapes.items()
            if k not in self.tied_keys or self._match_keys((k,)) is not None
        }
        return self._load_state(shapes)


def _find_restore_target(
    model: nn.Module,
) -> Optional[Tuple[Any, nn.Module, Tuple[str, ...]]]:
    """Find a duck-typed ``cross_backend_restore_target`` inside wrapped models."""
    for name, mod in model.named_modules():
        target = getattr(mod, "cross_backend_restore_target", None)
        if target is not None:
            ops, lm = target
            lm_name = f"{name}.lm" if name else "lm"
            return ops, lm, (f"{lm_name}.", f"{_strip_dmp_prefix(lm_name)}.")
    return None


def _is_cross_backend(
    live_backend: "GenRecModelConfig.LMBackend",
    ckpt_keys: Set[str],
    lm_prefixes: Tuple[str, ...],
) -> bool:
    """Detect HF <-> MCore mismatch from DCP metadata keys alone."""
    if not any(k.startswith(lm_prefixes) for k in ckpt_keys):
        return False
    ckpt_is_mcore = any(
        all(f"{prefix}{anchor}" in ckpt_keys for anchor in _MCORE_KEY_ANCHORS)
        for prefix in lm_prefixes
    )
    return ckpt_is_mcore != (live_backend == GenRecModelConfig.MEGATRON_CORE)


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


class CrossBackendLMRestore:
    """Plan object active only when checkpoint and live LM backends differ."""

    def __init__(
        self,
        ops: Any,
        lm: nn.Module,
        lm_prefixes: Tuple[str, ...],
        checkpoint: LMCheckpoint,
    ) -> None:
        self._ops = ops
        self._lm = lm
        self._lm_prefixes = lm_prefixes
        self._checkpoint = checkpoint

    @classmethod
    def plan(
        cls,
        model: nn.Module,
        model_ckpt: str,
        dense_ema_ckpt: str,
        use_dense_ema: bool,
    ) -> Optional["CrossBackendLMRestore"]:
        """Return a restore plan when checkpoint and live LM backends differ."""
        found = _find_restore_target(model)
        if found is None:
            return None
        ops, lm, lm_prefixes = found
        if not _is_cross_backend(
            ops.backend, set(_read_metadata(model_ckpt)), lm_prefixes
        ):
            return None
        lm_path = (
            dense_ema_ckpt
            if (use_dense_ema and os.path.exists(dense_ema_ckpt))
            else model_ckpt
        )
        return cls(ops, lm, lm_prefixes, LMCheckpoint(lm_path, ops.hf_config(lm)))

    def exclude(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Filter LM keys out of a state dict handled by normal DCP loading."""
        return {k: v for k, v in state.items() if not k.startswith(self._lm_prefixes)}

    def describe(self) -> str:
        """Human-readable backend transition description for logs."""
        ckpt_name = (
            GenRecModelConfig.LMBackend.Name(self._checkpoint.backend)
            if self._checkpoint.backend is not None
            else "UNKNOWN"
        )
        live_name = GenRecModelConfig.LMBackend.Name(self._ops.backend)
        return f"checkpoint={ckpt_name}, current={live_name}"

    def load_lm(self) -> None:
        """Convert LM weights on rank 0 via Megatron-Bridge and broadcast."""
        from tzrec.modules.genrec.backbone import mcore_backbone

        # Collective TP=PP=1 MPU init before rank-0 conversion prevents DDP deadlock.
        if dist.is_initialized():
            mcore_backbone.ensure_single_rank_mpu()

        if not dist.is_initialized() or dist.get_rank() == 0:
            hf_state = self._checkpoint.load_hf()
            self._ops.load_hf_state(self._lm, hf_state)

        if dist.is_initialized() and dist.get_world_size() > 1:
            for tensor in (*self._lm.parameters(), *self._lm.buffers()):
                dist.broadcast(tensor.data, src=0)

    def reset_optimizer(self, optimizer: optim.Optimizer) -> None:
        """Reset optimizer states for LM parameters while keeping sparse/projection."""
        _reset_lm_optimizer_state(optimizer, set(self._lm.parameters()))
