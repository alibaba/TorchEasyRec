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
from typing import Dict, List, Optional

import torch

from tzrec.acc.fx_graph_opt.context import _OptContext
from tzrec.datasets.data_parser import _tile_size
from tzrec.utils.logging_util import logger


@torch.fx.wrap
def _infer_tile_size(user_ref: torch.Tensor, item_ref: torch.Tensor) -> int:
    """Derive user-feature tile factor from TensorImpl dim-0 without .item()."""
    return 1 if user_ref.size(0) == item_ref.size(0) else item_ref.size(0)


def _rewrite_tile_size(ctx: _OptContext) -> int:
    """Replace _tile_size(batch_size) with _infer_tile_size(user_ref, item_ref).

    Only active when ``ctx.emit_jit_anchors`` is True and confirmed user/item
    placeholder keys are both present in the graph; ``torch.export``-based
    backends rely on dynamic-shape compiler guards rather than this TorchScript
    anchor.
    """
    if not ctx.emit_jit_anchors or not ctx.user_input_keys or not ctx.item_input_keys:
        return 0

    placeholders = [n for n in ctx.graph.nodes if n.op == "placeholder"]
    if not placeholders:
        return 0
    input_placeholder = placeholders[0]

    user_ref: Optional[torch.fx.Node] = None
    item_ref: Optional[torch.fx.Node] = None
    tile_nodes: List[torch.fx.Node] = []
    node_order: Dict[torch.fx.Node, int] = {}

    for idx, node in enumerate(ctx.graph.nodes):
        node_order[node] = idx
        if (
            node.op == "call_function"
            and node.target is operator.getitem
            and len(node.args) == 2
            and not node.kwargs
            and node.args[0] is input_placeholder
            and isinstance(node.args[1], str)
        ):
            key = node.args[1]
            if user_ref is None and key in ctx.user_input_keys:
                user_ref = node
            if item_ref is None and key in ctx.item_input_keys:
                item_ref = node
        elif (
            node.op == "call_function"
            and (
                node.target is _tile_size
                or getattr(node.target, "__name__", "") == "_tile_size"
            )
            and len(node.args) == 1
            and not node.kwargs
        ):
            bs_node = node.args[0]
            if (
                isinstance(bs_node, torch.fx.Node)
                and bs_node.op == "call_function"
                and bs_node.target is operator.getitem
                and bs_node.args == (input_placeholder, "batch_size")
            ):
                tile_nodes.append(node)

    if not tile_nodes or user_ref is None or item_ref is None:
        return 0

    first_tile = tile_nodes[0]
    first_tile_idx = node_order[first_tile]
    # DataParser reads batch_size before feature keys; hoist top-level refs if needed.
    if node_order[user_ref] > first_tile_idx:
        first_tile.prepend(user_ref)
    if node_order[item_ref] > first_tile_idx:
        first_tile.prepend(item_ref)

    for tile_node in tile_nodes:
        with ctx.graph.inserting_before(tile_node):
            infer_node = ctx.graph.call_function(
                _infer_tile_size, args=(user_ref, item_ref)
            )
        tile_node.replace_all_uses_with(infer_node)
        ctx.graph.erase_node(tile_node)
    logger.info(
        "Rewrote %d _tile_size call(s) to _infer_tile_size(user_key=%r, item_key=%r).",
        len(tile_nodes),
        user_ref.args[1],
        item_ref.args[1],
    )
    return len(tile_nodes)
