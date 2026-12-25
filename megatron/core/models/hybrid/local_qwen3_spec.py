# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Local stack specification for Qwen3-4B policy updates."""

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.models.hybrid.layers.qwen3_prefix import SharedPrefixSelfAttention
from megatron.core.ops.attention.qwen3_prefix import BranchAttention
from megatron.core.ssm.mlp_layer import MLPLayer
from megatron.core.transformer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec


def _local_stack() -> ModuleSpec:
    """A Qwen3 block is one attention layer (*) and one SwiGLU layer (-)."""
    local = get_gpt_layer_local_submodules(qk_layernorm=True, normalization="RMSNorm")
    local.self_attention.module = SharedPrefixSelfAttention
    local.self_attention.submodules.core_attention = BranchAttention
    attention = TransformerLayerSubmodules(
        input_layernorm=local.input_layernorm,
        self_attention=local.self_attention,
        self_attn_bda=local.self_attn_bda,
    )
    mlp = TransformerLayerSubmodules(
        pre_mlp_layernorm=local.pre_mlp_layernorm, mlp=local.mlp, mlp_bda=local.mlp_bda
    )
    return ModuleSpec(
        module=HybridStack,
        submodules=HybridStackSubmodules(
            attention_layer=ModuleSpec(module=TransformerLayer, submodules=attention),
            mlp_layer=ModuleSpec(module=MLPLayer, submodules=mlp),
            final_norm=local.input_layernorm,
        ),
    )


local_qwen3_stack_spec = _local_stack()
