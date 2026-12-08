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

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import torch
from torch import nn


@dataclass
class _OptContext:
    """Isolated graph optimization state and GraphModule builder.

    Shared tensor storage contract:
        Parameters and eval-mode buffers copied from ``gm`` into the finalized
        ``GraphModule`` share underlying tensor storage with ``gm`` via
        ``.detach()`` (with ``requires_grad=False``) so optimization does not
        duplicate model weights in memory. Buffers on training-mode submodules
        (such as active ``BatchNorm1d`` running statistics) are cloned so
        executing the optimized module never mutates source statistics.

        Optimization passes **must never** mutate tensors returned by
        ``get_module()`` or ``get_attr()`` in place (e.g. ``copy_``, ``add_``,
        ``mul_``, ``zero_``). Passes must allocate new tensors or modules and
        register them via ``add_buffer()`` or ``add_module()``.
    """

    graph: torch.fx.Graph
    emit_jit_anchors: bool = True
    user_input_keys: Optional[Set[str]] = None
    item_input_keys: Optional[Set[str]] = None
    _orig_gm: torch.fx.GraphModule = field(repr=False, kw_only=True)
    _new_submodules: Dict[str, nn.Module] = field(default_factory=dict, repr=False)
    _new_buffers: Dict[str, torch.Tensor] = field(default_factory=dict, repr=False)
    _used_names: Set[str] = field(default_factory=set, repr=False)
    _counter: int = field(default=0, repr=False)

    @classmethod
    def from_graph_module(
        cls,
        gm: torch.fx.GraphModule,
        emit_jit_anchors: bool = True,
        user_input_keys: Optional[Set[str]] = None,
        item_input_keys: Optional[Set[str]] = None,
    ) -> "_OptContext":
        """Create an isolated optimization context from ``gm``."""
        opt_graph = copy.deepcopy(gm.graph)
        used = set(dir(gm)) | set(gm.__dict__.keys())
        used.update(gm._modules.keys())
        used.update(gm._parameters.keys())
        used.update(gm._buffers.keys())
        for node in opt_graph.nodes:
            if node.op in ("call_module", "get_attr") and isinstance(node.target, str):
                used.add(node.target.split(".", 1)[0])
        return cls(
            graph=opt_graph,
            emit_jit_anchors=emit_jit_anchors,
            user_input_keys=user_input_keys,
            item_input_keys=item_input_keys,
            _orig_gm=gm,
            _used_names=used,
        )

    def _alloc_name(self, prefix: str) -> str:
        """Allocate a collision-free top-level attribute name."""
        while True:
            candidate = f"{prefix}_{self._counter}"
            self._counter += 1
            if candidate not in self._used_names:
                self._used_names.add(candidate)
                return candidate

    def add_module(self, prefix: str, module: nn.Module) -> str:
        """Register ``module`` under a fresh top-level name and return it."""
        name = self._alloc_name(prefix)
        self._new_submodules[name] = module
        return name

    def add_buffer(self, prefix: str, tensor: torch.Tensor) -> str:
        """Register a non-trainable buffer under a fresh name and return it."""
        name = self._alloc_name(prefix)
        buf = tensor.detach() if tensor.requires_grad else tensor
        self._new_buffers[name] = buf
        return name

    def get_module(self, target: str) -> Optional[nn.Module]:
        """Resolve a submodule from registered modules or the source ``gm``."""
        if target in self._new_submodules:
            return self._new_submodules[target]
        prefix, _, rest = target.partition(".")
        if prefix in self._new_submodules:
            try:
                return self._new_submodules[prefix].get_submodule(rest)
            except AttributeError:
                return None
        try:
            return self._orig_gm.get_submodule(target)
        except AttributeError:
            return None

    def get_attr(self, target: str) -> Any:
        """Resolve an attribute from registered buffers, modules, or source ``gm``."""
        if target in self._new_buffers:
            return self._new_buffers[target]
        module_path, _, attr_name = target.rpartition(".")
        parent: Any = (
            self._orig_gm if module_path == "" else self.get_module(module_path)
        )
        if parent is None:
            raise AttributeError(f"Missing FX module parent [{module_path}]")
        return getattr(parent, attr_name)

    def _build_isolated_root(self) -> nn.Module:
        """Build an isolated no-grad root module owning only live FX references."""
        root = nn.Module()
        root.training = self._orig_gm.training
        call_module_paths: List[str] = []
        seen_modules: Set[str] = set()
        get_attr_paths: List[str] = []
        seen_attrs: Set[str] = set()

        for node in self.graph.nodes:
            if node.op == "call_module" and isinstance(node.target, str):
                if node.target not in seen_modules:
                    seen_modules.add(node.target)
                    call_module_paths.append(node.target)
            elif node.op == "get_attr" and isinstance(node.target, str):
                if node.target not in seen_attrs:
                    seen_attrs.add(node.target)
                    get_attr_paths.append(node.target)

        for path in sorted(call_module_paths, key=lambda p: p.count(".")):
            src_mod = self.get_module(path)
            if src_mod is None:
                raise AttributeError(f"Missing FX submodule target [{path}]")
            mod_obj = (
                src_mod
                if path in self._new_submodules
                else _clone_module_nograd(src_mod)
            )
            _add_module_by_dotted_path(root, path, mod_obj, self)

        for path in get_attr_paths:
            module_path, _, attr_name = path.rpartition(".")
            if module_path in seen_modules:
                continue
            parent = _ensure_container_by_dotted_path(root, module_path, self)
            if hasattr(parent, attr_name):
                continue
            obj = self.get_attr(path)
            if isinstance(obj, nn.Parameter):
                parent.register_parameter(
                    attr_name, nn.Parameter(obj.detach(), requires_grad=False)
                )
            elif isinstance(obj, torch.Tensor):
                buf = obj.detach() if obj.requires_grad else obj
                parent.register_buffer(attr_name, buf)
            else:
                setattr(parent, attr_name, obj)

        return root

    def finalize(self) -> torch.fx.GraphModule:
        """Eliminate dead code/state and build a linted, non-trainable GraphModule."""
        tmp_root = self._build_isolated_root()
        tmp_gm = torch.fx.GraphModule(tmp_root, self.graph)
        tmp_gm.graph.eliminate_dead_code()

        final_root = self._build_isolated_root()
        opt_gm = torch.fx.GraphModule(final_root, self.graph)
        for param in opt_gm.parameters():
            param.requires_grad_(False)
        for buf in opt_gm.buffers():
            buf.requires_grad_(False)
        opt_gm.training = self._orig_gm.training
        opt_gm.graph.lint()
        opt_gm.recompile()
        return opt_gm


def _clone_module_nograd(mod: nn.Module) -> nn.Module:
    """Shallow-clone ``mod`` in no-grad while preserving per-module training flags."""
    cloned = copy.copy(mod)
    cloned._parameters = {
        k: (None if v is None else nn.Parameter(v.detach(), requires_grad=False))
        for k, v in mod._parameters.items()
    }
    cloned._buffers = {
        k: (
            None
            if v is None
            else (
                v.detach().clone()
                if mod.training
                else (v.detach() if v.requires_grad else v)
            )
        )
        for k, v in mod._buffers.items()
    }
    cloned._modules = {
        k: (None if v is None else _clone_module_nograd(v))
        for k, v in mod._modules.items()
    }
    if hasattr(mod, "_non_persistent_buffers_set"):
        cloned._non_persistent_buffers_set = set(mod._non_persistent_buffers_set)
    return cloned


def _ensure_container_by_dotted_path(
    root: nn.Module, dotted_path: str, ctx: _OptContext
) -> nn.Module:
    """Ensure container modules exist down to ``dotted_path``."""
    if dotted_path == "":
        return root
    parent = root
    prefix_parts: List[str] = []
    for part in dotted_path.split("."):
        prefix_parts.append(part)
        child = parent._modules.get(part)
        if child is None:
            child = nn.Module()
            orig_sub = ctx.get_module(".".join(prefix_parts))
            child.training = (
                orig_sub.training if orig_sub is not None else ctx._orig_gm.training
            )
            parent.add_module(part, child)
        parent = child
    return parent


def _add_module_by_dotted_path(
    root: nn.Module, dotted_path: str, module: nn.Module, ctx: _OptContext
) -> None:
    """Attach ``module`` at ``dotted_path`` under ``root``."""
    parent_path, _, leaf_name = dotted_path.rpartition(".")
    parent = _ensure_container_by_dotted_path(root, parent_path, ctx)
    parent.add_module(leaf_name, module)
