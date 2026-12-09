# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/kimi/kimi_k3_spec.py
# Source license: Apache-2.0.

"""MCore layer specification for Kimi K3."""

import copy
from functools import partial

from megatron.bridge.models.kimi.kimi_k3.modeling.layers import KimiK3MoELayer
from megatron.bridge.models.kimi.kimi_k3.modeling.ops import SiTUAndMul
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules


def _with_situ_activation(builder):
    """Clone an MLP/MoE builder and replace every activation with SiTU."""
    if not isinstance(builder, partial):
        return builder

    keywords = dict(builder.keywords or {})
    submodules = copy.deepcopy(keywords.get("submodules"))
    if isinstance(submodules, (MLPSubmodules, GroupedMLPSubmodules)):
        submodules.activation_func = SiTUAndMul
    elif isinstance(submodules, MoESubmodules):
        submodules.experts = _with_situ_activation(submodules.experts)
        if submodules.shared_experts is not None:
            submodules.shared_experts = _with_situ_activation(submodules.shared_experts)
    if submodules is not None:
        keywords["submodules"] = submodules

    function = KimiK3MoELayer if builder.func is MoELayer else builder.func
    return partial(function, *builder.args, **keywords)
