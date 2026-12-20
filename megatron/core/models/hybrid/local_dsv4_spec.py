# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Local dense W/C/H decoder for HybridModel's static --spec interface.

Each attention layer includes a dense MLP. Use local RMSNorm, no MoE, TP=1
and the unfused attention backend. This is a separate stack from the TE spec.
"""

from megatron.core.models.backends import LocalSpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.transformer.experimental_attention_variant import (
    deepseek_v4_hybrid_attention_module_specs as dsv4_specs,
)
from megatron.core.transformer.spec_utils import ModuleSpec


def _layer(qk_layernorm: bool) -> ModuleSpec:
    layer = get_gpt_layer_local_spec(normalization="RMSNorm")
    layer.submodules.self_attention = dsv4_specs.build_dsv4_attention_spec(
        LocalSpecProvider(), local=True, rms_norm=True, qk_layernorm=qk_layernorm
    )
    return layer


local_dsv4_stack_spec = ModuleSpec(
    module=HybridStack,
    submodules=HybridStackSubmodules(
        csa_layer=_layer(False),
        csa_qk_layernorm_layer=_layer(True),
        final_norm=LocalSpecProvider().layer_norm(rms_norm=True),
    ),
)
