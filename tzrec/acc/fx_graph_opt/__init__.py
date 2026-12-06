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

import os
from typing import Callable, Optional, Set, Tuple

import torch

from tzrec.acc.fx_graph_opt.batch_norm import (
    _fuse_linear_bn,
    _rewrite_standalone_bn,
    _tzrec_eval_bn,
)
from tzrec.acc.fx_graph_opt.cleanup import _eliminate_eval_identities
from tzrec.acc.fx_graph_opt.context import _OptContext
from tzrec.acc.fx_graph_opt.dice import _fuse_bn_dice, _tzrec_eval_bn_dice
from tzrec.acc.fx_graph_opt.input_tile import _infer_tile_size, _rewrite_tile_size
from tzrec.utils.logging_util import logger

# Pass ordering invariants:
# 1. _eliminate_eval_identities removes eval Dropout/Identity wrappers first so
#    subsequent fusion passes see adjacent Linear/Transpose/BN/Dice patterns.
# 2. _fuse_linear_bn folds Linear + BN before _rewrite_standalone_bn replaces BNs;
#    Dice reads pre-BN x on its skip branch (len(users) >= 2), so _fuse_linear_bn
#    leaves Dice.bn intact for _fuse_bn_dice even when Perceptron(use_bn=False).
# 3. _fuse_bn_dice must precede _rewrite_standalone_bn so Dice's internal BN is
#    fused with Dice rather than lowered as a standalone BN op.
# 4. _rewrite_standalone_bn lowers all remaining eval BatchNorm1d nodes.
# 5. _rewrite_tile_size rewrites remaining _tile_size(batch_size) nodes when
#    TorchScript anchor mode and confirmed user/item input keys are satisfied,
#    before ctx.finalize() prunes dead batch_size lookups and unused state.
_FX_GRAPH_PASSES: Tuple[Callable[[_OptContext], int], ...] = (
    _eliminate_eval_identities,
    _fuse_linear_bn,
    _fuse_bn_dice,
    _rewrite_standalone_bn,
    _rewrite_tile_size,
)

__all__ = [
    "optimize_fx_graph",
    "_tzrec_eval_bn",
    "_tzrec_eval_bn_dice",
    "_infer_tile_size",
]


def optimize_fx_graph(
    gm: torch.fx.GraphModule,
    emit_jit_anchors: bool = True,
    user_input_keys: Optional[Set[str]] = None,
    item_input_keys: Optional[Set[str]] = None,
) -> torch.fx.GraphModule:
    """Optimize a traced FX GraphModule for inference without mutating ``gm``.

    Args:
        gm: Traced ``torch.fx.GraphModule`` to optimize. Left unmutated.
        emit_jit_anchors: Whether to emit ``_tzrec_eval_bn_dice``,
            ``_tzrec_eval_bn``, and ``_infer_tile_size`` anchor calls for
            TorchScript serving runtimes. Set False when the optimized graph
            feeds ``torch.export``-based compiler backends (such as TRT or
            AOTI) to emit pure standard PyTorch/ATen ops.
        user_input_keys: Confirmed user-side top-level input dict keys (dim-0 is
            1 online, B offline) for zero-sync ``_infer_tile_size`` rewriting.
        item_input_keys: Confirmed item-side top-level input dict keys (dim-0 is
            B online and offline) for zero-sync ``_infer_tile_size`` rewriting.

    Returns:
        An isolated, non-trainable ``torch.fx.GraphModule`` preserving
        per-module training flags (or ``gm`` unchanged if
        ``TZREC_ENABLE_EXPORT_GRAPH_OPT != "1"`` or ``gm`` is not a
        ``torch.fx.GraphModule``).
    """
    if os.environ.get("TZREC_ENABLE_EXPORT_GRAPH_OPT", "0") != "1":
        logger.info("TZREC_ENABLE_EXPORT_GRAPH_OPT!=1, skipping FX graph optimization.")
        return gm
    if not isinstance(gm, torch.fx.GraphModule):
        return gm

    ctx = _OptContext.from_graph_module(
        gm,
        emit_jit_anchors=emit_jit_anchors,
        user_input_keys=user_input_keys,
        item_input_keys=item_input_keys,
    )
    for graph_pass in _FX_GRAPH_PASSES:
        num_rewrites = graph_pass(ctx)
        logger.info(
            "FX graph optimization: %s, rewrites=%d",
            graph_pass.__name__,
            num_rewrites,
        )
    return ctx.finalize()
