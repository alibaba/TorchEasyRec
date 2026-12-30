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

import operator
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, cast

import torch
import torch.nn.functional as F
from torch import nn

from tzrec.acc.fx_graph_opt.batch_norm import (
    _compute_eval_bn_scale_shift,
    _is_valid_eval_bn1d,
    _match_transpose_12,
)
from tzrec.acc.fx_graph_opt.context import _OptContext


@torch.fx.wrap
def _tzrec_eval_bn_dice(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    alpha: torch.Tensor,
    channel_last: bool = False,
) -> torch.Tensor:
    """Standard PyTorch fallback and TorchScript IR anchor for fused BN + Dice.

    ``scale``, ``shift``, and ``alpha`` are 1D contiguous FP32 buffers matching the
    downstream TorchScript custom-op ABI. Fallback execution accumulates in FP32 to
    match native ``batch_norm`` and fused serving kernel precision before casting
    back to ``x.dtype``.
    """
    x_f = x.float()
    s = scale.float()
    b = shift.float()
    a = alpha.float()
    one_minus_a = 1.0 - a
    if not channel_last and x_f.dim() == 3:
        s = s.unsqueeze(1)
        b = b.unsqueeze(1)
        a = a.unsqueeze(1)
        one_minus_a = one_minus_a.unsqueeze(1)
    norm_x = torch.addcmul(b, x_f, s)
    p = torch.sigmoid(norm_x)
    return (torch.addcmul(a, p, one_minus_a) * x_f).to(dtype=x.dtype)


def _is_constant_one(val: Any) -> bool:
    """Whether ``val`` is numeric scalar 1 or 1.0 (excluding bool)."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and val == 1.0


def _is_sigmoid_node(
    node: torch.fx.Node,
    bn_node: torch.fx.Node,
    get_mod: Callable[[str], Optional[nn.Module]],
) -> bool:
    """Whether ``node`` applies sigmoid directly to ``bn_node``."""
    if node.op == "call_method" and node.target == "sigmoid":
        return node.args == (bn_node,) and not node.kwargs
    if node.op == "call_function" and node.target in (torch.sigmoid, F.sigmoid):
        return (node.args == (bn_node,) and not node.kwargs) or (
            not node.args and node.kwargs == {"input": bn_node}
        )
    if node.op == "call_module" and isinstance(node.target, str):
        mod = get_mod(node.target)
        return type(mod) is nn.Sigmoid and node.args == (bn_node,) and not node.kwargs
    return False


def _is_one_minus_node(node: torch.fx.Node, sig_node: torch.fx.Node) -> bool:
    """Whether ``node`` computes ``1 - sig_node``."""
    if node.kwargs or len(node.args) != 2:
        return False
    if node.op == "call_function" and node.target in (operator.sub, torch.sub):
        return _is_constant_one(node.args[0]) and node.args[1] is sig_node
    if (node.op == "call_function" and node.target is torch.rsub) or (
        node.op == "call_method" and node.target == "rsub"
    ):
        return node.args[0] is sig_node and _is_constant_one(node.args[1])
    return False


def _binary_operands(node: Any, op_kind: str) -> Optional[Tuple[Any, Any]]:
    """Return ``(lhs, rhs)`` if ``node`` is a binary ``mul`` or ``add``."""
    if not isinstance(node, torch.fx.Node) or node.kwargs or len(node.args) != 2:
        return None
    if op_kind == "mul":
        is_match = (
            node.op == "call_function" and node.target in (operator.mul, torch.mul)
        ) or (node.op == "call_method" and node.target == "mul")
        return (node.args[0], node.args[1]) if is_match else None
    if op_kind == "add":
        is_match = (
            node.op == "call_function" and node.target in (operator.add, torch.add)
        ) or (node.op == "call_method" and node.target == "add")
        return (node.args[0], node.args[1]) if is_match else None
    return None


def _match_commutative_pair(
    node: Any, op_kind: str, known: torch.fx.Node
) -> Tuple[bool, Any]:
    """Match a commutative binary node containing ``known`` and return other arg."""
    operands = _binary_operands(node, op_kind)
    if operands is None:
        return False, None
    lhs, rhs = operands
    if lhs is known:
        return True, rhs
    if rhs is known:
        return True, lhs
    return False, None


def _extract_alpha_node(
    ctx: _OptContext,
    node: Any,
    expected_c: int,
    target_device: torch.device,
) -> Optional[Tuple[torch.Tensor, bool, List[torch.fx.Node]]]:
    """Extract Dice ``alpha`` tensor (1D ``[C]``) and unsqueeze-node cleanup list."""
    if not isinstance(node, torch.fx.Node):
        return None

    raw_tensor: Optional[torch.Tensor] = None
    was_unsqueezed = False
    cleanup_nodes: List[torch.fx.Node] = []

    if node.op == "get_attr" and isinstance(node.target, str):
        tensor = ctx.get_attr(node.target)
        if (
            isinstance(tensor, torch.Tensor)
            and not tensor.is_meta
            and tensor.numel() == expected_c
            and (
                tensor.dim() == 1
                or (tensor.dim() == 2 and 1 in tensor.shape)
                or (tensor.dim() == 3 and tensor.shape[1] == expected_c)
            )
        ):
            raw_tensor = tensor
            was_unsqueezed = tensor.dim() > 1
    else:
        inner: Any = None
        dim_arg: Any = None
        if node.op == "call_method" and node.target == "unsqueeze":
            inner = node.args[0] if len(node.args) >= 1 else None
            dim_arg = node.args[1] if len(node.args) >= 2 else node.kwargs.get("dim")
        elif node.op == "call_function" and node.target is torch.unsqueeze:
            inner = node.args[0] if len(node.args) >= 1 else node.kwargs.get("input")
            dim_arg = node.args[1] if len(node.args) >= 2 else node.kwargs.get("dim")

        if (
            type(dim_arg) is int
            and dim_arg == 1
            and isinstance(inner, torch.fx.Node)
            and inner.op == "get_attr"
            and isinstance(inner.target, str)
        ):
            tensor = ctx.get_attr(inner.target)
            if (
                isinstance(tensor, torch.Tensor)
                and not tensor.is_meta
                and tensor.dim() == 1
                and tensor.numel() == expected_c
            ):
                raw_tensor = tensor
                was_unsqueezed = True
                cleanup_nodes = [node]

    if raw_tensor is None:
        return None
    alpha_1d = (
        raw_tensor.detach()
        .to(device=target_device, dtype=torch.float32)
        .contiguous()
        .view(expected_c)
    )
    alpha_1d.requires_grad_(False)
    return alpha_1d, was_unsqueezed, cleanup_nodes


@dataclass
class _DiceMatch:
    """Matched BatchNorm1d + Dice subgraph."""

    dice_out: torch.fx.Node
    alpha_1d: torch.Tensor
    alpha_was_unsqueezed: bool
    x_user_nodes: Set[torch.fx.Node]
    nodes_to_erase: List[torch.fx.Node]
    optional_erase_nodes: List[torch.fx.Node]


def _match_three_factor_product(
    ctx: _OptContext,
    term_node: Any,
    x_bn: torch.fx.Node,
    one_minus_xp: torch.fx.Node,
    expected_c: int,
    target_device: torch.device,
) -> Optional[
    Tuple[
        torch.Tensor,
        bool,
        List[torch.fx.Node],
        List[torch.fx.Node],
        torch.fx.Node,
    ]
]:
    """Match ``alpha * (1 - xp) * x_bn`` under any association/commutation."""
    outer_ops = _binary_operands(term_node, "mul")
    if outer_ops is None or len(term_node.users) != 1:
        return None
    lhs, rhs = outer_ops
    candidates: List[
        Tuple[
            List[Any],
            List[torch.fx.Node],
            Dict[torch.fx.Node, torch.fx.Node],
        ]
    ] = []
    for sub_node, other in ((lhs, rhs), (rhs, lhs)):
        sub_ops = _binary_operands(sub_node, "mul")
        if sub_ops is not None and len(sub_node.users) == 1:
            sub_l, sub_r = sub_ops
            owner_map: Dict[torch.fx.Node, torch.fx.Node] = {}
            if isinstance(sub_l, torch.fx.Node):
                owner_map[sub_l] = sub_node
            if isinstance(sub_r, torch.fx.Node):
                owner_map[sub_r] = sub_node
            if isinstance(other, torch.fx.Node):
                owner_map[other] = term_node
            candidates.append(([sub_l, sub_r, other], [term_node, sub_node], owner_map))

    for leaves, mul_nodes, owner_map in candidates:
        x_idx = [i for i, leaf in enumerate(leaves) if leaf is x_bn]
        omp_idx = [i for i, leaf in enumerate(leaves) if leaf is one_minus_xp]
        if len(x_idx) != 1 or len(omp_idx) != 1 or x_idx[0] == omp_idx[0]:
            continue
        alpha_idx = (set((0, 1, 2)) - {x_idx[0], omp_idx[0]}).pop()
        alpha_info = _extract_alpha_node(
            ctx, leaves[alpha_idx], expected_c, target_device
        )
        if alpha_info is None:
            continue
        alpha_1d, was_unsqueezed, opt_nodes = alpha_info
        return alpha_1d, was_unsqueezed, mul_nodes, opt_nodes, owner_map[x_bn]
    return None


def _match_dice_from_bn(
    ctx: _OptContext,
    bn_node: torch.fx.Node,
    expected_c: int,
    target_device: torch.device,
) -> Optional[_DiceMatch]:
    """Match a 2D or 3D Dice activation subgraph anchored at ``bn_node``."""
    if len(bn_node.args) != 1 or bn_node.kwargs:
        return None
    x_bn = bn_node.args[0]
    if not isinstance(x_bn, torch.fx.Node) or len(bn_node.users) != 1:
        return None
    sig_node = next(iter(bn_node.users))
    if not _is_sigmoid_node(sig_node, bn_node, ctx.get_module):
        return None
    if len(sig_node.users) != 2:
        return None

    sig_users = list(sig_node.users)
    if _is_one_minus_node(sig_users[0], sig_node):
        one_minus_xp, sig_other = sig_users[0], sig_users[1]
    elif _is_one_minus_node(sig_users[1], sig_node):
        one_minus_xp, sig_other = sig_users[1], sig_users[0]
    else:
        return None

    if len(one_minus_xp.users) != 1:
        return None

    # Form A: alpha * (1 - xp) * x + xp * x
    ok_term2, term2_other = _match_commutative_pair(sig_other, "mul", sig_node)
    if ok_term2 and term2_other is x_bn and len(sig_other.users) == 1:
        dice_out = next(iter(sig_other.users))
        ok_add, term1 = _match_commutative_pair(dice_out, "add", sig_other)
        if ok_add:
            prod = _match_three_factor_product(
                ctx, term1, x_bn, one_minus_xp, expected_c, target_device
            )
            if prod is not None:
                alpha_1d, was_unsqueezed, mul_nodes, opt_nodes, x_term1_user = prod
                return _DiceMatch(
                    dice_out=dice_out,
                    alpha_1d=alpha_1d,
                    alpha_was_unsqueezed=was_unsqueezed,
                    x_user_nodes={bn_node, sig_other, x_term1_user},
                    nodes_to_erase=[
                        dice_out,
                        *mul_nodes,
                        sig_other,
                        one_minus_xp,
                        sig_node,
                        bn_node,
                    ],
                    optional_erase_nodes=opt_nodes,
                )

    # Form B: (xp + alpha * (1 - xp)) * x
    ok_gate, term_a = _match_commutative_pair(sig_other, "add", sig_node)
    if ok_gate and len(sig_other.users) == 1 and isinstance(term_a, torch.fx.Node):
        if len(term_a.users) == 1:
            ok_alpha_mul, alpha_leaf = _match_commutative_pair(
                term_a, "mul", one_minus_xp
            )
            if ok_alpha_mul:
                alpha_info = _extract_alpha_node(
                    ctx, alpha_leaf, expected_c, target_device
                )
                if alpha_info is not None:
                    dice_out = next(iter(sig_other.users))
                    ok_out, out_other = _match_commutative_pair(
                        dice_out, "mul", sig_other
                    )
                    if ok_out and out_other is x_bn:
                        alpha_1d, was_unsqueezed, opt_nodes = alpha_info
                        return _DiceMatch(
                            dice_out=dice_out,
                            alpha_1d=alpha_1d,
                            alpha_was_unsqueezed=was_unsqueezed,
                            x_user_nodes={bn_node, dice_out},
                            nodes_to_erase=[
                                dice_out,
                                sig_other,
                                term_a,
                                one_minus_xp,
                                sig_node,
                                bn_node,
                            ],
                            optional_erase_nodes=opt_nodes,
                        )
    return None


def _emit_std_dice(
    graph: torch.fx.Graph,
    x_in: torch.fx.Node,
    scale_node: torch.fx.Node,
    shift_node: torch.fx.Node,
    alpha_node: torch.fx.Node,
    one_minus_alpha_node: torch.fx.Node,
    unsqueeze_1d: bool,
) -> torch.fx.Node:
    """Emit standard ATen FP32-computed Dice expression without custom anchors."""
    if unsqueeze_1d:
        scale_node = graph.call_method("unsqueeze", args=(scale_node, 1))
        shift_node = graph.call_method("unsqueeze", args=(shift_node, 1))
        alpha_node = graph.call_method("unsqueeze", args=(alpha_node, 1))
        one_minus_alpha_node = graph.call_method(
            "unsqueeze", args=(one_minus_alpha_node, 1)
        )
    x_f = graph.call_method("float", args=(x_in,))
    norm_x = graph.call_function(torch.addcmul, args=(shift_node, x_f, scale_node))
    p = graph.call_function(torch.sigmoid, args=(norm_x,))
    gate = graph.call_function(
        torch.addcmul, args=(alpha_node, p, one_minus_alpha_node)
    )
    out_f = graph.call_function(operator.mul, args=(gate, x_f))
    return graph.call_method("type_as", args=(out_f, x_in))


def _emit_bn_dice_replacement(
    ctx: _OptContext,
    x_in: torch.fx.Node,
    scale_name: str,
    shift_name: str,
    alpha_name: str,
    one_minus_alpha_name: Optional[str],
    channel_last: bool,
    alpha_was_unsqueezed: bool,
) -> torch.fx.Node:
    """Emit TorchScript anchor or standard ATen ops for fused BN1d + Dice."""
    scale_node = ctx.graph.get_attr(scale_name)
    shift_node = ctx.graph.get_attr(shift_name)
    alpha_node = ctx.graph.get_attr(alpha_name)
    if ctx.emit_jit_anchors:
        return ctx.graph.call_function(
            _tzrec_eval_bn_dice,
            args=(
                x_in,
                scale_node,
                shift_node,
                alpha_node,
                channel_last,
            ),
        )
    assert one_minus_alpha_name is not None
    one_minus_alpha_node = ctx.graph.get_attr(one_minus_alpha_name)
    return _emit_std_dice(
        ctx.graph,
        x_in,
        scale_node,
        shift_node,
        alpha_node,
        one_minus_alpha_node,
        unsqueeze_1d=(not channel_last and alpha_was_unsqueezed),
    )


def _fuse_bn_dice(ctx: _OptContext) -> int:
    """Rewrite eval BatchNorm1d + Dice into _tzrec_eval_bn_dice or ATen ops."""
    rewrites = 0
    erased: Set[torch.fx.Node] = set()
    for bn_node in list(ctx.graph.nodes):
        if bn_node in erased or bn_node.op != "call_module":
            continue
        if not isinstance(bn_node.target, str):
            continue
        bn_mod = ctx.get_module(bn_node.target)
        if not _is_valid_eval_bn1d(bn_mod):
            continue
        bn_mod = cast(nn.BatchNorm1d, bn_mod)
        assert bn_mod.running_mean is not None
        num_c = bn_mod.running_mean.size(0)

        match = _match_dice_from_bn(ctx, bn_node, num_c, bn_mod.running_mean.device)
        if match is None:
            continue

        x_bn = cast(torch.fx.Node, bn_node.args[0])
        t1_node: Optional[torch.fx.Node] = None
        t2_node: Optional[torch.fx.Node] = None
        pre_t1 = _match_transpose_12(x_bn, ctx.get_module)
        channel_last = False
        x_in = x_bn
        replace_target = match.dice_out

        if (
            pre_t1 is not None
            and set(x_bn.users.keys()) == match.x_user_nodes
            and len(match.dice_out.users) == 1
        ):
            cand_t2 = next(iter(match.dice_out.users))
            if _match_transpose_12(cand_t2, ctx.get_module) is match.dice_out:
                channel_last = True
                t1_node = x_bn
                t2_node = cand_t2
                x_in = pre_t1
                replace_target = cand_t2

        scale, shift = _compute_eval_bn_scale_shift(bn_mod)
        alpha_1d = match.alpha_1d

        scale_name = ctx.add_buffer("_opt_dice_scale", scale)
        shift_name = ctx.add_buffer("_opt_dice_shift", shift)
        alpha_name = ctx.add_buffer("_opt_dice_alpha", alpha_1d)
        one_minus_alpha_name: Optional[str] = None
        if not ctx.emit_jit_anchors:
            one_minus_alpha = (1.0 - alpha_1d).contiguous()
            one_minus_alpha.requires_grad_(False)
            one_minus_alpha_name = ctx.add_buffer(
                "_opt_dice_one_minus_alpha", one_minus_alpha
            )

        with ctx.graph.inserting_before(replace_target):
            out_node = _emit_bn_dice_replacement(
                ctx,
                x_in,
                scale_name=scale_name,
                shift_name=shift_name,
                alpha_name=alpha_name,
                one_minus_alpha_name=one_minus_alpha_name,
                channel_last=channel_last,
                alpha_was_unsqueezed=match.alpha_was_unsqueezed,
            )

        replace_target.replace_all_uses_with(out_node)
        dead_order: List[torch.fx.Node] = []
        if t2_node is not None:
            dead_order.append(t2_node)
        dead_order.extend(match.nodes_to_erase)
        if t1_node is not None:
            dead_order.append(t1_node)
        for dead in dead_order:
            if dead not in erased and len(dead.users) == 0:
                ctx.graph.erase_node(dead)
                erased.add(dead)
        for opt_dead in match.optional_erase_nodes:
            if opt_dead not in erased and len(opt_dead.users) == 0:
                ctx.graph.erase_node(opt_dead)
                erased.add(opt_dead)
        rewrites += 1
    return rewrites
