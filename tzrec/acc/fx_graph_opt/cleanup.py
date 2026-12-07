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

import torch.nn.functional as F
from torch import nn
from torchrec.sparse.jagged_tensor import _all_keys_used_once

from tzrec.acc.fx_graph_opt.context import _OptContext


def _eliminate_eval_identities(ctx: _OptContext) -> int:
    """Remove eval Dropout/Identity modules and dead _all_keys_used_once calls."""
    rewrites = 0
    for node in list(ctx.graph.nodes):
        if node.op == "call_module" and isinstance(node.target, str):
            mod = ctx.get_module(node.target)
            if (
                mod is not None
                and type(mod) in (nn.Dropout, nn.Dropout1d, nn.Identity)
                and not mod.training
            ):
                x_arg = node.args[0] if node.args else node.kwargs.get("input")
                if x_arg is not None:
                    node.replace_all_uses_with(x_arg)
                    ctx.graph.erase_node(node)
                    rewrites += 1
        elif node.op == "call_function" and node.target is F.dropout:
            training_arg = (
                node.args[2]
                if len(node.args) >= 3
                else node.kwargs.get("training", True)
            )
            if training_arg is False:
                x_arg = node.args[0] if node.args else node.kwargs.get("input")
                if x_arg is not None:
                    node.replace_all_uses_with(x_arg)
                    ctx.graph.erase_node(node)
                    rewrites += 1
        elif (
            node.op == "call_function"
            and (
                node.target is _all_keys_used_once
                or getattr(node.target, "__name__", "") == "_all_keys_used_once"
            )
            and len(node.users) == 0
        ):
            ctx.graph.erase_node(node)
            rewrites += 1
    return rewrites
