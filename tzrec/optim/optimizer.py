# Copyright (c) 2025, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#    http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
from contextlib import ExitStack
from itertools import chain
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Union

import torch
from fbgemm_gpu import split_table_batched_embeddings_ops_training
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import (
    EmbeddingLocation,
    SplitState,
)
from torch import nn
from torch.amp import GradScaler
from torch.distributed.checkpoint import FileSystemReader, TensorStorageMetadata
from torch.distributed.checkpoint.state_dict import _init_optim_state
from torch.optim.optimizer import Optimizer
from torchrec import optim as trec_optim
from torchrec.distributed.utils import _OPTIMIZER_CLASS_TO_EMB_OPT_TYPE
from torchrec.optim import KeyedOptimizer, KeyedOptimizerWrapper, OptimizerWrapper


class TZRecOptimizer(OptimizerWrapper):
    """TorchEasyRec optimizer wrapper.

    For gradient accumulate / gradient scaler etc.

    Args:
        optimizer (KeyedOptimizer): optimizer to wrap.
        grad_scaler (Optional[GradScaler]): gradient scaler.
        gradient_accumulation_steps (int): gradient accumulate steps.
        dense_optimizers: Optimizers whose lazy state must be allocated for DCP loads.
    """

    def __init__(
        self,
        optimizer: KeyedOptimizer,
        grad_scaler: Optional[GradScaler] = None,
        gradient_accumulation_steps: int = 0,
        dense_optimizers: Iterable[KeyedOptimizerWrapper] = (),
    ) -> None:
        super().__init__(optimizer)
        self._step = 0
        self._dense_optimizers = tuple(dense_optimizers)
        self._grad_scaler = grad_scaler
        self._gradient_accumulation_steps = gradient_accumulation_steps

    def zero_grad(self, set_to_none: bool = False) -> None:
        """Zero gradients."""
        if (
            self._gradient_accumulation_steps <= 1
            or self._step % self._gradient_accumulation_steps == 0
        ):
            self._optimizer.zero_grad(set_to_none=set_to_none)

    def step(self, closure: Any = None) -> None:
        """Step."""
        self._step += 1
        if (
            self._gradient_accumulation_steps <= 1
            or self._step % self._gradient_accumulation_steps == 0
        ):
            if self._grad_scaler is not None:
                self._grad_scaler.step(self._optimizer)
                # pyre-ignore [16]
                self._grad_scaler.update()
            else:
                self._optimizer.step(closure=closure)

    def state_dict(self) -> Dict[str, Any]:
        """Include unfinished gradient accumulation and its AMP scale in checkpoints."""
        state = super().state_dict()
        if self._grad_scaler is not None:
            state["grad_scaler"] = self._grad_scaler.state_dict()
        if self._gradient_accumulation_steps > 1:
            position = self._step % self._gradient_accumulation_steps
            state["accumulation"] = {
                "position": position,
                "steps": self._gradient_accumulation_steps,
                "grads": {
                    name: param.grad
                    for name, param in self.params.items()
                    if position and param.grad is not None
                },
            }
        return state

    def prepare_state_dict_for_load(
        self,
        checkpoint_dir: str,
        ckpt_param_map: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        """Initialize saved optimizer slots and allocate pending gradients for DCP.

        Args:
            checkpoint_dir: Optimizer checkpoint directory.
            ckpt_param_map: Exact current-to-checkpoint FQNs used by the load planner.
        """
        keys = FileSystemReader(checkpoint_dir).read_metadata().state_dict_metadata
        mapping = ckpt_param_map or {}

        def has_key(fqn: str) -> bool:
            """Check the exact source FQN the planner will read."""
            return mapping.get(fqn, fqn) in keys

        # Dense slots have FQNs of the form state.<dotted parameter name>.<slot>.
        saved_state_prefixes = {
            fqn.rsplit(".", 1)[0]
            for fqn in chain(keys, mapping)
            if fqn.startswith("state.") and has_key(fqn)
        }
        for optimizer in self._dense_optimizers:
            params = {
                param
                for name, param in optimizer.params.items()
                if f"state.{name}" in saved_state_prefixes
            }
            if optimizer.state or not params:
                continue
            # Limit PyTorch's zero-gradient initialization to restored parameters.
            with ExitStack() as stack:
                for group in optimizer.param_groups:
                    stack.callback(group.__setitem__, "params", group["params"])
                    group["params"] = [p for p in group["params"] if p in params]
                _init_optim_state(optimizer)
            for name, param in optimizer.params.items():
                slots = optimizer.state.get(param, {})
                if slots and not any(has_key(f"state.{name}.{slot}") for slot in slots):
                    optimizer._optimizer.state.pop(param, None)
        state = super().state_dict()
        if has_key("grad_scaler.scale"):
            state["grad_scaler"] = (
                self._grad_scaler.state_dict()
                if self._grad_scaler is not None and self._grad_scaler.is_enabled()
                else {"scale": 1.0}
            )
        if has_key("accumulation.position"):
            grads = {}
            for name, param in self.params.items():
                fqn = f"accumulation.grads.{name}"
                source = mapping.get(fqn, fqn)
                metadata = keys.get(source)
                if metadata is None:
                    continue
                if not isinstance(metadata, TensorStorageMetadata):
                    raise ValueError(f"Expected a tensor for {fqn} from {source}")
                if metadata.size != param.shape:
                    raise ValueError(
                        f"Gradient shape mismatch for {fqn} from {source}: "
                        f"saved {tuple(metadata.size)}, expected {tuple(param.shape)}"
                    )
                grads[name] = torch.empty_like(param)
            state["accumulation"] = {
                "position": 0,
                "steps": 0,
                "grads": grads,
            }
        return state

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Resume at the next microbatch with the saved partial gradient sum."""
        accumulation = state_dict.get("accumulation", {})
        position = accumulation.get("position", 0)
        scaler_state = state_dict.get("grad_scaler")
        uses_scaler = self._grad_scaler is not None and self._grad_scaler.is_enabled()
        if position and (
            accumulation["steps"] != self._gradient_accumulation_steps
            or bool(scaler_state) != uses_scaler
        ):
            raise ValueError(
                "Cannot change accumulation or AMP mode with pending gradients."
            )
        super().load_state_dict(state_dict)
        self._step = position
        if self._grad_scaler is not None and scaler_state:
            self._grad_scaler.load_state_dict(scaler_state)
        if self._gradient_accumulation_steps > 1:
            self._optimizer.zero_grad(set_to_none=True)
            for name, grad in accumulation.get("grads", {}).items():
                self.params[name].grad = grad


def has_fbgemm_ftrl() -> bool:
    """Whether the installed fbgemm_gpu and torchrec carry the fused FTRL kernel.

    Upstream releases do not; the TorchEasyRec builds of both add it.
    """
    return hasattr(EmbOptimType, "FTRL") and hasattr(trec_optim, "FTRL")


class FTRL(Optimizer):
    """Placeholder for the dynamicemb FTRL sparse embedding optimizer.

    Used when FBGEMM has no FTRL kernel (see :func:`has_fbgemm_ftrl`), so torchrec
    ships no FTRL wrapper to reuse. Like torchrec's own placeholders this class
    never runs: it names the optimizer so that the sharding plan can resolve it,
    and the update happens inside the dynamicemb table.

    Args:
        params (Iterable[nn.Parameter]): parameters to attach the optimizer to.
        **kwargs: fused params, forwarded to the dynamicemb table.
    """

    def __init__(self, params: Iterable[nn.Parameter], **kwargs: Any) -> None:
        self._params = params
        self._kwargs = kwargs

    # pyrefly: ignore[bad-override]  # matches torchrec's placeholder optimizers
    def step(self, closure: Optional[Callable[[], float]] = None) -> None:
        """Step, never reached, the dynamicemb table applies the update."""
        raise NotImplementedError


def register_ftrl_emb_opt_type() -> None:
    """Map :class:`FTRL` to dynamicemb's optimizer type in torchrec's table.

    torchrec derives an embedding table's fused `optimizer` param from the
    in-backward optimizer class, and does so unconditionally on the
    EmbeddingCollection path, so FTRL has to be registered in that table rather
    than injected into the fused params. Must be called before planning.

    Raises:
        RuntimeError: dynamicemb is missing or predates its FTRL support.
    """
    try:
        from dynamicemb import DynamicEmbOptimType
    except ImportError as e:
        raise RuntimeError(
            "sparse ftrl_optimizer requires dynamicemb >= "
            "0.1.0+20260920.9643985, or the TorchEasyRec fbgemm-gpu and torchrec "
            "wheels that carry the FTRL embedding kernel. Please reinstall them, "
            "see docs/source/models/optimizer.md."
        ) from e
    _OPTIMIZER_CLASS_TO_EMB_OPT_TYPE[FTRL] = DynamicEmbOptimType.FTRL


# The Adagrad optimizer in TensorFlow includes the parameter
# `initial_accumulator_value`, with a default value of 0.1.
# Here, we patch the fbgemm embedding optimizer state split helper
# to support `momentum1` (Adagrad) and `momentum2` (FTRL's accum) with the
# specified initial value.
_sparse_init_accumulator_value = 0.0
_sparse_init_accumulator_prefix = "momentum1"


def set_sparse_init_accumulator_value(value: float, prefix: str = "momentum1") -> None:
    """Record the accumulator initial value for embedding tables built later.

    Takes effect at table build time, in the ``apply_split_helper`` patch below and
    in ``dynamicemb_util``'s plan-time fused params, so it must be set before
    planning; FBGEMM TBE has no such kwarg, hence this module-level switch. Used
    by Adagrad and by FTRL for its squared-gradient accumulator.

    Args:
        value: accumulator initial value, 0.0 for optimizers without one.
        prefix: FBGEMM TBE optimizer state holding the accumulator, ``momentum1``
            for Adagrad and ``momentum2`` for FTRL, whose ``momentum1`` is linear.
    """
    global _sparse_init_accumulator_value, _sparse_init_accumulator_prefix
    _sparse_init_accumulator_value = value
    _sparse_init_accumulator_prefix = prefix


def sparse_init_accumulator_value() -> float:
    """Sparse accumulator initial value, 0.0 when not configured."""
    return _sparse_init_accumulator_value


def apply_split_helper(
    persistent_state_fn: Callable[[str, torch.Tensor], None],
    set_attr_fn: Callable[
        [str, Union[torch.Tensor, list[int], list[EmbeddingLocation]]], None
    ],
    current_device: torch.device,
    use_cpu: bool,
    feature_table_map: list[int],
    # pyrefly: ignore[not-a-type]  # fbgemm's SplitState resolves to a NamedTuple fallback
    split: SplitState,
    prefix: str,
    dtype: torch.dtype,
    enforce_hbm: bool = False,
    make_dev_param: bool = False,
    dev_reshape: Optional[tuple[int, ...]] = None,
    uvm_tensors_log: Optional[list[str]] = None,
    uvm_host_mapped: bool = False,
    make_persistent: bool = False,
    preallocated_host_buffer: Optional[torch.Tensor] = None,
    dev_init_on_cpu: bool = False,
) -> None:
    """Patch for state split helper of FBGEMM SplitTableBatchedEmbeddingBagsCodegen."""
    init_value = sparse_init_accumulator_value()
    use_init_value = (
        init_value != 0.0
        and prefix == _sparse_init_accumulator_prefix
        and dtype.is_floating_point
    )

    set_attr_fn(f"{prefix}_physical_placements", split.placements)
    set_attr_fn(f"{prefix}_physical_offsets", split.offsets)

    offsets = [split.offsets[t] for t in feature_table_map]
    placements = [split.placements[t] for t in feature_table_map]
    persistent_state_fn(
        f"{prefix}_offsets",
        torch.tensor(offsets, device=current_device, dtype=torch.int64),
    )
    persistent_state_fn(
        f"{prefix}_placements",
        torch.tensor(placements, device=current_device, dtype=torch.int32),
    )
    if split.dev_size > 0:
        dev_device = (
            torch.device("cpu")
            if dev_init_on_cpu and prefix == "weights"
            else current_device
        )
        dev_buffer = (
            torch.zeros(
                split.dev_size,
                device=dev_device,
                dtype=dtype,
            )
            if not use_init_value
            else torch.full(
                (split.dev_size,),
                init_value,
                device=dev_device,
                dtype=dtype,
            )
        )
        dev_buffer = (
            dev_buffer.view(*dev_reshape) if dev_reshape is not None else dev_buffer
        )
    else:
        dev_buffer = torch.empty(0, device=current_device, dtype=dtype)
    if make_dev_param:
        set_attr_fn(f"{prefix}_dev", nn.Parameter(dev_buffer))
    else:
        persistent_state_fn(f"{prefix}_dev", dev_buffer)
    if split.host_size > 0:
        if preallocated_host_buffer is not None:
            assert preallocated_host_buffer.numel() == split.host_size, (
                f"preallocated_host_buffer size mismatch for '{prefix}_host': "
                f"expected {split.host_size}, got {preallocated_host_buffer.numel()}"
            )
            assert preallocated_host_buffer.is_contiguous(), (
                f"preallocated_host_buffer for '{prefix}_host' must be contiguous"
            )
            assert preallocated_host_buffer.dim() == 1, (
                f"preallocated_host_buffer for '{prefix}_host' must be 1D, got "
                f"{preallocated_host_buffer.dim()}D with shape "
                f"{preallocated_host_buffer.shape}"
            )
            assert preallocated_host_buffer.dtype == dtype, (
                f"preallocated_host_buffer dtype mismatch for '{prefix}_host': "
                f"expected {dtype}, got {preallocated_host_buffer.dtype}"
            )
            assert preallocated_host_buffer.device == current_device, (
                f"preallocated_host_buffer device mismatch for '{prefix}_host': "
                f"expected {current_device}, got {preallocated_host_buffer.device}"
            )
            host_buffer = preallocated_host_buffer
            if use_init_value:
                host_buffer.fill_(init_value)
        else:
            host_buffer = (
                torch.zeros(
                    split.host_size,
                    device=current_device,
                    dtype=dtype,
                )
                if not use_init_value
                else torch.full(
                    (split.host_size,),
                    init_value,
                    device=current_device,
                    dtype=dtype,
                )
            )
        if dtype == torch.uint8:
            persistent_state_fn(f"{prefix}_host", host_buffer)
        # For fused TBE on MTIA, always set tensor in persistent states and not
        # nn.Parameter. This only applies to Split TBE and not QR TBE.
        elif make_persistent:
            assert not make_dev_param, "MTIA does not support OptimizerType.NONE."
            persistent_state_fn(f"{prefix}_host", host_buffer)
        else:
            set_attr_fn(f"{prefix}_host", nn.Parameter(host_buffer))
        if uvm_tensors_log is not None:
            uvm_tensors_log.append(f"{prefix}_host")
    else:
        persistent_state_fn(
            f"{prefix}_host",
            torch.empty(0, device=current_device, dtype=dtype),
        )
    if split.uvm_size > 0:
        assert not use_cpu
        if enforce_hbm:
            logging.info("Enforce hbm for the cache location")
            persistent_state_fn(
                f"{prefix}_uvm",
                torch.zeros(
                    split.uvm_size,
                    device=current_device,
                    dtype=dtype,
                )
                if not use_init_value
                else torch.full(
                    (split.uvm_size,),
                    init_value,
                    device=current_device,
                    dtype=dtype,
                ),
            )
        else:
            persistent_state_fn(
                f"{prefix}_uvm",
                torch.zeros(
                    (split.uvm_size,),
                    out=torch.ops.fbgemm.new_unified_tensor(
                        torch.zeros(1, device=current_device, dtype=dtype)
                        if not use_init_value
                        else torch.full(
                            (1,), init_value, device=current_device, dtype=dtype
                        ),
                        [split.uvm_size],
                        is_host_mapped=uvm_host_mapped,
                    ),
                ),
            )
            if uvm_tensors_log is not None:
                uvm_tensors_log.append(f"{prefix}_uvm")
    else:
        persistent_state_fn(
            f"{prefix}_uvm",
            torch.empty(0, device=current_device, dtype=dtype),
        )


# fbgemm annotates its own dtype parameter as `type[torch.dtype]`, but callers pass a
# dtype instance; this replacement keeps the accurate annotation.
# pyrefly: ignore[bad-assignment]
split_table_batched_embeddings_ops_training.apply_split_helper = apply_split_helper
