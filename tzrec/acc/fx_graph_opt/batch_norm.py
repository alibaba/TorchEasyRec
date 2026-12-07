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
from typing import Any, Callable, Optional, Set, Tuple, cast

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_linear_bn_eval, fuse_linear_bn_weights

from tzrec.acc.fx_graph_opt.context import _OptContext
from tzrec.modules.utils import Transpose


@torch.fx.wrap
def _tzrec_eval_bn(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    channel_last: bool = False,
) -> torch.Tensor:
    """Standard PyTorch fallback and TorchScript IR anchor for standalone eval BN1d.

    ``scale`` and ``shift`` are 1D contiguous FP32 buffers matching the downstream
    TorchScript custom-op ABI. Fallback execution accumulates in FP32 to match
    native ``batch_norm`` and fused serving kernel precision before casting back to
    ``x.dtype``.
    """
    x_f = x.float()
    s = scale.float()
    b = shift.float()
    if channel_last or x_f.dim() == 2:
        return torch.addcmul(b, x_f, s).to(dtype=x.dtype)
    return torch.addcmul(b.unsqueeze(1), x_f, s.unsqueeze(1)).to(dtype=x.dtype)


def _match_transpose_12(
    node: Any, get_mod: Callable[[str], Optional[nn.Module]]
) -> Optional[torch.fx.Node]:
    """Return input FX node if ``node`` swaps dims 1 and 2, else None."""
    if not isinstance(node, torch.fx.Node):
        return None
    if node.op == "call_method" and node.target == "transpose":
        x_arg = node.args[0] if len(node.args) >= 1 else node.kwargs.get("input")
        dim0 = node.args[1] if len(node.args) >= 2 else node.kwargs.get("dim0")
        dim1 = node.args[2] if len(node.args) >= 3 else node.kwargs.get("dim1")
        if (
            isinstance(x_arg, torch.fx.Node)
            and type(dim0) is int
            and type(dim1) is int
            and {dim0, dim1} == {1, 2}
        ):
            return x_arg
        return None
    if node.op == "call_function" and node.target is torch.transpose:
        x_arg = node.args[0] if len(node.args) >= 1 else node.kwargs.get("input")
        dim0 = node.args[1] if len(node.args) >= 2 else node.kwargs.get("dim0")
        dim1 = node.args[2] if len(node.args) >= 3 else node.kwargs.get("dim1")
        if (
            isinstance(x_arg, torch.fx.Node)
            and type(dim0) is int
            and type(dim1) is int
            and {dim0, dim1} == {1, 2}
        ):
            return x_arg
        return None
    if node.op == "call_module" and isinstance(node.target, str):
        mod = get_mod(node.target)
        if type(mod) is Transpose and {mod.dim0, mod.dim1} == {1, 2}:
            x_arg = node.args[0] if len(node.args) >= 1 else node.kwargs.get("x")
            if isinstance(x_arg, torch.fx.Node):
                return x_arg
    return None


def _is_valid_eval_bn1d(mod: Any, expected_features: Optional[int] = None) -> bool:
    """Whether ``mod`` is an eval BatchNorm1d with valid 1D running stats."""
    if type(mod) is not nn.BatchNorm1d:
        return False
    if mod.training or not mod.track_running_stats:
        return False
    rm = mod.running_mean
    rv = mod.running_var
    if rm is None or rv is None or rm.is_meta or rv.is_meta:
        return False
    if rm.dim() != 1 or rv.dim() != 1:
        return False
    num_c = rm.size(0)
    if num_c <= 0 or rv.size(0) != num_c:
        return False
    if expected_features is not None and num_c != expected_features:
        return False
    if mod.weight is not None and (
        mod.weight.is_meta or mod.weight.dim() != 1 or mod.weight.size(0) != num_c
    ):
        return False
    if mod.bias is not None and (
        mod.bias.is_meta or mod.bias.dim() != 1 or mod.bias.size(0) != num_c
    ):
        return False
    return True


def _compute_eval_bn_scale_shift(
    bn_mod: nn.BatchNorm1d,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute contiguous 1D FP32 scale and shift buffers from eval BN1d."""
    with torch.no_grad():
        assert bn_mod.running_mean is not None and bn_mod.running_var is not None
        rm = bn_mod.running_mean.detach().float()
        rv = bn_mod.running_var.detach().float()
        invstd = torch.rsqrt(rv + bn_mod.eps)
        scale = (
            bn_mod.weight.detach().float() * invstd
            if bn_mod.weight is not None
            else invstd
        )
        shift = (
            bn_mod.bias.detach().float() - rm * scale
            if bn_mod.bias is not None
            else -rm * scale
        )
        device = rm.device
        scale = scale.to(device=device, dtype=torch.float32).contiguous()
        shift = shift.to(device=device, dtype=torch.float32).contiguous()
        scale.requires_grad_(False)
        shift.requires_grad_(False)
    return scale, shift


def _fuse_linear_bn_eval_safe(lin_mod: nn.Linear, bn_mod: nn.BatchNorm1d) -> nn.Linear:
    """Fuse eval Linear and BatchNorm1d (supporting both affine=True and False)."""
    if bn_mod.weight is not None and bn_mod.bias is not None:
        fused = fuse_linear_bn_eval(lin_mod, bn_mod)
    else:
        assert bn_mod.running_mean is not None and bn_mod.running_var is not None
        fused = copy.deepcopy(lin_mod)
        bn_w = (
            bn_mod.weight
            if bn_mod.weight is not None
            else torch.ones_like(bn_mod.running_var)
        )
        bn_b = (
            bn_mod.bias
            if bn_mod.bias is not None
            else torch.zeros_like(bn_mod.running_mean)
        )
        fused.weight, fused.bias = fuse_linear_bn_weights(
            fused.weight,
            fused.bias,
            bn_mod.running_mean,
            bn_mod.running_var,
            bn_mod.eps,
            bn_w,
            bn_b,
        )
    fused.eval()
    fused.requires_grad_(False)
    return fused


def _fuse_linear_bn(ctx: _OptContext) -> int:
    """Algebraically fuse 2D and 3D eval Linear + BatchNorm1d."""
    rewrites = 0
    erased: Set[torch.fx.Node] = set()
    for lin_node in list(ctx.graph.nodes):
        if lin_node in erased or lin_node.op != "call_module":
            continue
        if not isinstance(lin_node.target, str) or len(lin_node.users) != 1:
            continue
        lin_mod = ctx.get_module(lin_node.target)
        if type(lin_mod) is not nn.Linear or lin_mod.training or lin_mod.weight.is_meta:
            continue

        user = next(iter(lin_node.users))
        bn_node: Optional[torch.fx.Node] = None
        t1_node: Optional[torch.fx.Node] = None
        t2_node: Optional[torch.fx.Node] = None
        replace_target: Optional[torch.fx.Node] = None

        if (
            _match_transpose_12(user, ctx.get_module) is lin_node
            and len(user.users) == 1
        ):
            t1_node = user
            cand_bn = next(iter(t1_node.users))
            if cand_bn.op == "call_module" and len(cand_bn.users) == 1:
                cand_t2 = next(iter(cand_bn.users))
                if _match_transpose_12(cand_t2, ctx.get_module) is cand_bn:
                    bn_node = cand_bn
                    t2_node = cand_t2
                    replace_target = t2_node
        elif user.op == "call_module":
            bn_node = user
            replace_target = bn_node

        if (
            bn_node is None
            or replace_target is None
            or not isinstance(bn_node.target, str)
        ):
            continue
        if bn_node.kwargs or len(bn_node.args) != 1:
            continue
        bn_mod = ctx.get_module(bn_node.target)
        if not _is_valid_eval_bn1d(bn_mod, expected_features=lin_mod.out_features):
            continue
        bn_mod = cast(nn.BatchNorm1d, bn_mod)
        assert bn_mod.running_mean is not None
        if bn_mod.running_mean.device != lin_mod.weight.device:
            continue

        fused_lin = _fuse_linear_bn_eval_safe(lin_mod, bn_mod)
        fused_name = ctx.add_module("_opt_fused_linear", fused_lin)
        lin_node.target = fused_name
        replace_target.replace_all_uses_with(lin_node)

        for dead in (t2_node, bn_node, t1_node):
            if dead is not None:
                ctx.graph.erase_node(dead)
                erased.add(dead)
        rewrites += 1
    return rewrites


def _emit_standalone_bn_replacement(
    graph: torch.fx.Graph,
    x_in: torch.fx.Node,
    scale_node: torch.fx.Node,
    shift_node: torch.fx.Node,
    channel_last: bool,
    emit_jit_anchors: bool,
) -> torch.fx.Node:
    """Emit TorchScript anchor or standard ATen ops for standalone eval BN1d."""
    if emit_jit_anchors:
        return graph.call_function(
            _tzrec_eval_bn,
            args=(x_in, scale_node, shift_node, channel_last),
        )
    x_f = graph.call_method("float", args=(x_in,))
    if channel_last:
        norm_x = graph.call_function(torch.addcmul, args=(shift_node, x_f, scale_node))
    else:
        x_u = graph.call_method("unsqueeze", args=(x_f, -1))
        x_3d = graph.call_method("flatten", args=(x_u, 2))
        s_u = graph.call_method("unsqueeze", args=(scale_node, 1))
        b_u = graph.call_method("unsqueeze", args=(shift_node, 1))
        norm_3d = graph.call_function(torch.addcmul, args=(b_u, x_3d, s_u))
        norm_x = graph.call_method("reshape_as", args=(norm_3d, x_in))
    return graph.call_method("type_as", args=(norm_x, x_in))


def _rewrite_standalone_bn(ctx: _OptContext) -> int:
    """Rewrite remaining eval BatchNorm1d into _tzrec_eval_bn or ATen ops."""
    rewrites = 0
    erased: Set[torch.fx.Node] = set()
    for bn_node in list(ctx.graph.nodes):
        if bn_node in erased or bn_node.op != "call_module":
            continue
        if not isinstance(bn_node.target, str):
            continue
        if bn_node.kwargs or len(bn_node.args) != 1:
            continue
        x_bn = bn_node.args[0]
        if not isinstance(x_bn, torch.fx.Node):
            continue
        bn_mod = ctx.get_module(bn_node.target)
        if not _is_valid_eval_bn1d(bn_mod):
            continue
        bn_mod = cast(nn.BatchNorm1d, bn_mod)

        t1_node: Optional[torch.fx.Node] = None
        t2_node: Optional[torch.fx.Node] = None
        channel_last = False
        x_in = x_bn
        replace_target = bn_node

        pre_t1 = _match_transpose_12(x_bn, ctx.get_module)
        if pre_t1 is not None and len(x_bn.users) == 1 and len(bn_node.users) == 1:
            cand_t2 = next(iter(bn_node.users))
            if _match_transpose_12(cand_t2, ctx.get_module) is bn_node:
                channel_last = True
                t1_node = x_bn
                t2_node = cand_t2
                x_in = pre_t1
                replace_target = cand_t2

        scale, shift = _compute_eval_bn_scale_shift(bn_mod)
        scale_name = ctx.add_buffer("_opt_bn_scale", scale)
        shift_name = ctx.add_buffer("_opt_bn_shift", shift)

        with ctx.graph.inserting_before(replace_target):
            scale_node = ctx.graph.get_attr(scale_name)
            shift_node = ctx.graph.get_attr(shift_name)
            out_node = _emit_standalone_bn_replacement(
                ctx.graph,
                x_in,
                scale_node,
                shift_node,
                channel_last=channel_last,
                emit_jit_anchors=ctx.emit_jit_anchors,
            )

        replace_target.replace_all_uses_with(out_node)
        for dead in (t2_node, bn_node, t1_node):
            if dead is not None and dead not in erased and len(dead.users) == 0:
                ctx.graph.erase_node(dead)
                erased.add(dead)
        rewrites += 1
    return rewrites
