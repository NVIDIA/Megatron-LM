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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/inkling/modeling_inkling2/spec.py
# The looped-model changes are adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/9881ba7165616907b072dc0147fb81b9e4e9772d/src/megatron/bridge/models/inkling/modeling_inkling2/spec.py
# Source license: Apache-2.0.

"""MCore Hybrid stack specification for Inkling2."""

from megatron.bridge.models.inkling.modeling_inkling2.attention import Inkling2Attention
from megatron.bridge.models.inkling.modeling_inkling2.layers import (
    Inkling2AttentionLayer,
    Inkling2MoELayer,
)
from megatron.bridge.models.inkling.modeling_inkling2.loop import Inkling2LoopStack
from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
from megatron.core.models.hybrid.hybrid_block import HybridStackSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules


def build_inkling2_hybrid_stack_spec(config) -> ModuleSpec:
    """Compose Inkling2 attention and MoE layers for a repeated ``*E`` Hybrid stack.

    The experts use Megatron Core's SiTU-GLU, which the config selects through
    ``activation_func_tanh_clamp_scale`` and ``activation_func_tanh_clamp_scale_linear``.

    Args:
        config: The Inkling2 transformer config.

    Returns:
        An ``Inkling2LoopStack`` (a ``HybridStack``) spec whose attention and MoE layers form the decoder blocks.
    """
    moe = get_moe_module_spec(
        use_te=True, num_experts=config.num_moe_experts, moe_grouped_gemm=config.moe_grouped_gemm
    )
    return ModuleSpec(
        # Runs HybridStack's forward unless the config is looped (Inkling 2 Mini).
        module=Inkling2LoopStack,
        submodules=HybridStackSubmodules(
            attention_layer=ModuleSpec(
                module=Inkling2AttentionLayer,
                submodules=TransformerLayerSubmodules(
                    input_layernorm=TENorm, self_attention=ModuleSpec(module=Inkling2Attention)
                ),
            ),
            moe_layer=ModuleSpec(
                module=Inkling2MoELayer,
                submodules=TransformerLayerSubmodules(pre_mlp_layernorm=TENorm, mlp=moe),
            ),
        ),
    )
