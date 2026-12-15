# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Assemble the Amazon Ergo attention, dense MLP and MoE layer specifications."""

from functools import partial

from megatron.bridge.models.ergo.modeling.attention import ErgoSelfAttention
from megatron.bridge.models.ergo.modeling.moe import (
    ErgoExperts,
    ErgoMoE,
    ErgoRouter,
    ErgoSharedExpert,
)
from megatron.bridge.models.ergo.modeling.norms import ErgoResidual, ErgoRMSNorm
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TEColumnParallelLinear,
    TERowParallelGroupedLinear,
    TERowParallelLinear,
)
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules
from megatron.core.transformer.moe.moe_layer import MoESubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules


def ergo_stack_spec(config):
    """Use independent attention and FFN TransformerLayers as MFSDP v2 sharding units."""
    projections = MLPSubmodules(linear_fc1=TEColumnParallelLinear, linear_fc2=TERowParallelLinear)
    experts = partial(
        ErgoExperts,
        submodules=GroupedMLPSubmodules(
            linear_fc1=TEColumnParallelGroupedLinear, linear_fc2=TERowParallelGroupedLinear
        ),
    )
    moe = partial(
        ErgoMoE,
        submodules=MoESubmodules(
            router=ErgoRouter,
            experts=experts,
            shared_experts=partial(ErgoSharedExpert, submodules=projections),
        ),
    )
    residual = ModuleSpec(module=ErgoResidual, params={"config": config})

    def feed_forward(mlp):
        return ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                pre_mlp_layernorm=ErgoRMSNorm, mlp=mlp, mlp_bda=residual
            ),
        )

    return ModuleSpec(
        module=HybridStack,
        submodules=HybridStackSubmodules(
            attention_layer=ModuleSpec(
                module=TransformerLayer,
                submodules=TransformerLayerSubmodules(
                    input_layernorm=ErgoRMSNorm,
                    self_attention=ErgoSelfAttention,
                    self_attn_bda=residual,
                ),
            ),
            mlp_layer=feed_forward(partial(MLP.as_mlp_submodule, submodules=projections)),
            moe_layer=feed_forward(moe),
            final_norm=ErgoRMSNorm,
        ),
    )
