# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from dataclasses import fields, is_dataclass, replace
from functools import partial

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TEDotProductAttention,
    TELayerNormColumnParallelLinear,
    TELinear,
    TENorm,
    TERowParallelLinear,
)
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.models.gpt.moe_module_specs import (
    get_inference_optimized_moe_spec,
    get_moe_module_spec,
)
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.models.hybrid.layers.memt_attention import MemTSelfAttention
from megatron.core.ops.norm.backends import get_norm_module_spec
from megatron.core.ssm.gated_delta_net import (
    GatedDeltaNet,
    GatedDeltaNet2,
    GatedDeltaNetSubmodules,
    KimiDeltaAttention,
    KimiDeltaAttentionSubmodules,
)
from megatron.core.ssm.gated_delta_product import (
    GatedDeltaProductMixer,
    GatedDeltaProductMixerSubmodules,
)
from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerSubmodules
from megatron.core.ssm.mamba_mixer import MambaMixer, MambaMixerSubmodules
from megatron.core.ssm.mlp_layer import MLPLayer
from megatron.core.ssm.wide_residual_mamba_layer import WideResidualMambaLayer
from megatron.core.tensor_parallel import (
    InferenceColumnParallelLinear,
    InferenceLayerNormColumnParallelLinear,
    InferenceRowParallelLinear,
)
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant import (
    deepseek_v4_hybrid_attention_module_specs as dsv4_hybrid_specs,
)
from megatron.core.transformer.experimental_attention_variant.absorbed_mla import (
    AbsorbedMLASelfAttention,
    AbsorbedMLASelfAttentionSubmodules,
)
from megatron.core.transformer.experimental_attention_variant.csa import (
    CompressedSparseAttention,
    CompressedSparseAttentionSubmodules,
    Compressor,
    CompressorSubmodules,
    CSAIndexer,
    CSAIndexerSubmodules,
)
from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
    DSv4HybridSelfAttention,
    DSv4HybridSelfAttentionSubmodules,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexer,
    DSAIndexerSubmodules,
    DSAttention,
    DSAttentionSubmodules,
)
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.multi_latent_attention import (
    FusedMLASelfAttention,
    MLASelfAttention,
    MLASelfAttentionSubmodules,
)
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionBlock,
    MultiTokenPredictionBlockSubmodules,
    MultiTokenPredictionLayer,
    MultiTokenPredictionLayerSubmodules,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import (
    MoETransformerLayer,
    TransformerLayer,
    TransformerLayerSubmodules,
)
from megatron.core.transformer.wide_residual_transformer_layer import WideResidualTransformerLayer

# This should be private and should not be used outside of this file.
moe = get_moe_module_spec(
    use_te=True,
    num_experts=8,  # Can be any positive integer (must not be None).
    moe_grouped_gemm=True,
)

# Inference-optimized MoE spec
moe_inference = get_inference_optimized_moe_spec()

_csa_compressor = partial(
    Compressor,
    submodules=CompressorSubmodules(linear_wkv=TELinear, linear_wgate=TELinear, norm=TENorm),
)
_csa_indexer = partial(
    CSAIndexer,
    submodules=CSAIndexerSubmodules(
        linear_wq_b=TELinear, linear_weights_proj=TELinear, compressor=_csa_compressor
    ),
)
_csa_qk_norm = TESpecProvider().layer_norm(for_qk=True)
_dsv4_o_group_proj = dsv4_hybrid_specs.get_dsv4_o_group_proj_spec()


# MTP block spec - provides norms and projection only.
# Inner layers are built by MultiTokenPredictionLayer using nested HybridStack
_hybrid_mtp_block_spec = ModuleSpec(
    module=MultiTokenPredictionBlock,
    submodules=MultiTokenPredictionBlockSubmodules(
        layer_specs=[
            ModuleSpec(
                module=MultiTokenPredictionLayer,
                submodules=MultiTokenPredictionLayerSubmodules(
                    enorm=TENorm,
                    hnorm=TENorm,
                    # Hybrid MTP selects the combined projection normally and
                    # per-stream projections when mHC is enabled.
                    eh_proj=TEColumnParallelLinear,
                    e_proj=TEColumnParallelLinear,
                    h_proj=TEColumnParallelLinear,
                    mtp_model_layer=None,  # Built via pattern + hybrid_submodules
                    layer_norm=TENorm,
                ),
            )
        ]
    ),
)


def _get_gated_delta_product_mamba_layer_spec(in_proj, out_proj):
    return ModuleSpec(
        module=MambaLayer,
        submodules=MambaLayerSubmodules(
            mixer=ModuleSpec(
                module=GatedDeltaProductMixer,
                submodules=GatedDeltaProductMixerSubmodules(in_proj=in_proj, out_proj=out_proj),
            ),
            mamba_bda=get_bias_dropout_add,
        ),
    )


hybrid_stack_spec = ModuleSpec(
    module=HybridStack,
    submodules=HybridStackSubmodules(
        mamba_layer=ModuleSpec(
            module=MambaLayer,
            submodules=MambaLayerSubmodules(
                mixer=ModuleSpec(
                    module=MambaMixer,
                    submodules=MambaMixerSubmodules(
                        in_proj=TELayerNormColumnParallelLinear, out_proj=TERowParallelLinear
                    ),
                ),
                mamba_bda=get_bias_dropout_add,
            ),
        ),
        gdn_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                self_attention=ModuleSpec(
                    module=GatedDeltaNet,
                    submodules=GatedDeltaNetSubmodules(
                        in_proj=TELayerNormColumnParallelLinear,
                        out_norm=TENorm,
                        out_proj=TERowParallelLinear,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        kda_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=TENorm,
                self_attention=ModuleSpec(
                    module=KimiDeltaAttention,
                    submodules=KimiDeltaAttentionSubmodules(
                        in_proj=TEColumnParallelLinear,
                        # Beta is one scalar per key head and stays replicated across TP
                        # (TELinear parallel_mode="duplicated") so MXFP8 quantizes the
                        # globally aligned output dimension.
                        beta_proj=TELinear,
                        out_norm=TENorm,
                        # Separate F-decay / output-gate projections; only built when
                        # config.kda_two_stage_gates=True (GLM-5.3-Flash, latent = head dim) or
                        # kda_f_lora_rank / kda_gate_lora_rank is set (Kimi-K3), else IdentityOp.
                        # f/g (full-rank) and f_b/g_b are TP-sharded column-parallel;
                        # f_a/g_a are replicated (TELinear parallel_mode="duplicated").
                        f_proj=TEColumnParallelLinear,
                        f_a_proj=TELinear,
                        f_b_proj=TEColumnParallelLinear,
                        g_proj=TEColumnParallelLinear,
                        g_a_proj=TELinear,
                        g_b_proj=TEColumnParallelLinear,
                        out_proj=TERowParallelLinear,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        gdn2_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                self_attention=ModuleSpec(
                    module=GatedDeltaNet2,
                    submodules=GatedDeltaNetSubmodules(
                        in_proj=TELayerNormColumnParallelLinear,
                        out_norm=TENorm,
                        out_proj=TERowParallelLinear,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        # Started with spec from gpt_layer_specs.py (with MLP removed)
        # Using the TE spec because we had problems getting the non-TE spec
        # working
        attention_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                self_attention=ModuleSpec(
                    module=SelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=SelfAttentionSubmodules(
                        linear_qkv=TELayerNormColumnParallelLinear,
                        core_attention=TEDotProductAttention,
                        linear_proj=TERowParallelLinear,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        dsa_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=TENorm,
                self_attention=ModuleSpec(
                    module=AbsorbedMLASelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=AbsorbedMLASelfAttentionSubmodules(
                        linear_q_proj=TEColumnParallelLinear,
                        linear_q_down_proj=TELinear,
                        linear_q_up_proj=TEColumnParallelLinear,
                        linear_kv_down_proj=TELinear,
                        linear_kv_up_proj=TEColumnParallelLinear,
                        linear_gate=TEColumnParallelLinear,
                        core_attention=ModuleSpec(
                            module=DSAttention,
                            submodules=DSAttentionSubmodules(
                                indexer=ModuleSpec(
                                    module=DSAIndexer,
                                    submodules=DSAIndexerSubmodules(
                                        linear_wq_b=TELinear,
                                        linear_wk=TELinear,
                                        k_norm=TENorm,
                                        linear_weights_proj=TELinear,
                                    ),
                                )
                            ),
                        ),
                        linear_proj=TERowParallelLinear,
                        q_layernorm=IdentityOp,
                        kv_layernorm=IdentityOp,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        csa_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=TENorm,
                self_attention=ModuleSpec(
                    module=DSv4HybridSelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=DSv4HybridSelfAttentionSubmodules(
                        linear_q_down_proj=TELinear,
                        linear_q_up_proj=TEColumnParallelLinear,
                        linear_kv_proj=TEColumnParallelLinear,
                        core_attention=partial(
                            CompressedSparseAttention,
                            submodules=CompressedSparseAttentionSubmodules(
                                compressor=_csa_compressor, indexer=_csa_indexer
                            ),
                        ),
                        linear_o_group_proj=_dsv4_o_group_proj,
                        linear_proj=TERowParallelLinear,
                        q_layernorm=IdentityOp,
                        kv_layernorm=IdentityOp,
                    ),
                    metainfo={"fuse_input_layernorm": False},
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        csa_qk_layernorm_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=TENorm,
                self_attention=ModuleSpec(
                    module=DSv4HybridSelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=DSv4HybridSelfAttentionSubmodules(
                        linear_q_down_proj=TELinear,
                        linear_q_up_proj=TEColumnParallelLinear,
                        linear_kv_proj=TEColumnParallelLinear,
                        core_attention=partial(
                            CompressedSparseAttention,
                            submodules=CompressedSparseAttentionSubmodules(
                                compressor=_csa_compressor, indexer=_csa_indexer
                            ),
                        ),
                        linear_o_group_proj=_dsv4_o_group_proj,
                        linear_proj=TERowParallelLinear,
                        q_layernorm=_csa_qk_norm,
                        kv_layernorm=_csa_qk_norm,
                    ),
                    metainfo={"fuse_input_layernorm": False},
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        mla_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=TENorm,
                self_attention=ModuleSpec(
                    module=MLASelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=MLASelfAttentionSubmodules(
                        linear_q_proj=TEColumnParallelLinear,
                        linear_q_down_proj=TELinear,
                        linear_q_up_proj=TEColumnParallelLinear,
                        linear_kv_down_proj=TELinear,
                        linear_kv_up_proj=TEColumnParallelLinear,
                        core_attention=TEDotProductAttention,
                        linear_gate=TEColumnParallelLinear,
                        linear_proj=TERowParallelLinear,
                        q_layernorm=IdentityOp,
                        kv_layernorm=IdentityOp,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        mla_fused_down_proj_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=IdentityOp,
                self_attention=ModuleSpec(
                    module=FusedMLASelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=MLASelfAttentionSubmodules(
                        linear_q_proj=TEColumnParallelLinear,
                        linear_qkv_down_proj=TELayerNormColumnParallelLinear,
                        linear_q_up_proj=TEColumnParallelLinear,
                        linear_kv_up_proj=TEColumnParallelLinear,
                        core_attention=TEDotProductAttention,
                        linear_gate=TEColumnParallelLinear,
                        linear_proj=TERowParallelLinear,
                        q_layernorm=IdentityOp,
                        kv_layernorm=IdentityOp,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
                sharded_state_dict_keys_map={
                    "self_attention.linear_q_down_proj.layer_norm_": "input_layernorm.",
                    "self_attention.linear_kv_down_proj.layer_norm_": "input_layernorm.",
                    "self_attention.linear_qkv_down_proj.layer_norm_": "input_layernorm.",
                },
            ),
        ),
        # Started with spec from gpt_layer_specs.py
        # Using the TE spec because we had problems getting the non-TE spec
        # working
        mlp_layer=ModuleSpec(
            module=MLPLayer,
            submodules=TransformerLayerSubmodules(
                mlp=partial(
                    MLP.as_mlp_submodule,
                    submodules=MLPSubmodules(
                        linear_fc1=TELayerNormColumnParallelLinear, linear_fc2=TERowParallelLinear
                    ),
                ),
                mlp_bda=get_bias_dropout_add,
            ),
        ),
        moe_layer=ModuleSpec(
            module=MoETransformerLayer,
            submodules=TransformerLayerSubmodules(
                pre_mlp_layernorm=TENorm, mlp=moe, mlp_bda=get_bias_dropout_add
            ),
        ),
        mtp_block_spec=_hybrid_mtp_block_spec,
    ),
)


gated_delta_product_stack_spec = ModuleSpec(
    module=HybridStack,
    submodules=HybridStackSubmodules(
        mamba_layer=_get_gated_delta_product_mamba_layer_spec(
            TELayerNormColumnParallelLinear, TERowParallelLinear
        ),
        gdn_layer=hybrid_stack_spec.submodules.gdn_layer,
        gdn2_layer=hybrid_stack_spec.submodules.gdn2_layer,
        kda_layer=hybrid_stack_spec.submodules.kda_layer,
        attention_layer=hybrid_stack_spec.submodules.attention_layer,
        dsa_layer=hybrid_stack_spec.submodules.dsa_layer,
        mlp_layer=hybrid_stack_spec.submodules.mlp_layer,
        moe_layer=hybrid_stack_spec.submodules.moe_layer,
        mtp_block_spec=hybrid_stack_spec.submodules.mtp_block_spec,
    ),
)


hybrid_inference_stack_spec = ModuleSpec(
    module=HybridStack,
    submodules=HybridStackSubmodules(
        mamba_layer=ModuleSpec(
            module=MambaLayer,
            submodules=MambaLayerSubmodules(
                mixer=ModuleSpec(
                    module=MambaMixer,
                    submodules=MambaMixerSubmodules(
                        in_proj=InferenceLayerNormColumnParallelLinear,
                        out_proj=InferenceRowParallelLinear,
                    ),
                ),
                mamba_bda=get_bias_dropout_add,
            ),
        ),
        gdn_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                self_attention=ModuleSpec(
                    module=GatedDeltaNet,
                    submodules=GatedDeltaNetSubmodules(
                        in_proj=InferenceLayerNormColumnParallelLinear,
                        out_norm=TENorm,
                        out_proj=InferenceRowParallelLinear,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        gdn2_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                self_attention=ModuleSpec(
                    module=GatedDeltaNet2,
                    submodules=GatedDeltaNetSubmodules(
                        in_proj=InferenceLayerNormColumnParallelLinear,
                        out_norm=TENorm,
                        out_proj=InferenceRowParallelLinear,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        kda_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=TENorm,
                self_attention=ModuleSpec(
                    module=KimiDeltaAttention,
                    submodules=KimiDeltaAttentionSubmodules(
                        in_proj=InferenceColumnParallelLinear,
                        # Beta is replicated across TP (TELinear parallel_mode="duplicated"),
                        # matching the training spec.
                        beta_proj=TELinear,
                        # Separate F-decay / output-gate projections; only built when
                        # config.kda_two_stage_gates=True or kda_f_lora_rank /
                        # kda_gate_lora_rank is set, else IdentityOp.
                        # f_a/g_a replicated (TELinear parallel_mode="duplicated");
                        # f/g and f_b/g_b TP-sharded inference column-parallel.
                        f_proj=InferenceColumnParallelLinear,
                        f_a_proj=TELinear,
                        f_b_proj=InferenceColumnParallelLinear,
                        g_proj=InferenceColumnParallelLinear,
                        g_a_proj=TELinear,
                        g_b_proj=InferenceColumnParallelLinear,
                        out_norm=TENorm,
                        out_proj=InferenceRowParallelLinear,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        # Started with spec from gpt_layer_specs.py (with MLP removed)
        # Using the TE spec because we had problems getting the non-TE spec
        # working
        attention_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                self_attention=ModuleSpec(
                    module=SelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=SelfAttentionSubmodules(
                        linear_qkv=InferenceLayerNormColumnParallelLinear,
                        core_attention=TEDotProductAttention,
                        linear_proj=InferenceRowParallelLinear,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        dsa_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=TENorm,
                self_attention=ModuleSpec(
                    module=MLASelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=MLASelfAttentionSubmodules(
                        linear_q_proj=TEColumnParallelLinear,
                        linear_q_down_proj=TELinear,
                        linear_q_up_proj=TEColumnParallelLinear,
                        linear_kv_down_proj=TELinear,
                        linear_kv_up_proj=TEColumnParallelLinear,
                        core_attention=ModuleSpec(
                            module=DSAttention,
                            submodules=DSAttentionSubmodules(
                                indexer=ModuleSpec(
                                    module=DSAIndexer,
                                    submodules=DSAIndexerSubmodules(
                                        linear_wq_b=TELinear,
                                        linear_wk=TELinear,
                                        k_norm=TENorm,
                                        linear_weights_proj=TELinear,
                                    ),
                                )
                            ),
                        ),
                        linear_gate=TEColumnParallelLinear,
                        linear_proj=InferenceRowParallelLinear,
                        q_layernorm=IdentityOp,
                        kv_layernorm=IdentityOp,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        mla_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=TENorm,
                self_attention=ModuleSpec(
                    module=MLASelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=MLASelfAttentionSubmodules(
                        linear_q_proj=TEColumnParallelLinear,
                        linear_q_down_proj=TELinear,
                        linear_q_up_proj=TEColumnParallelLinear,
                        linear_kv_down_proj=TELinear,
                        linear_kv_up_proj=TEColumnParallelLinear,
                        core_attention=TEDotProductAttention,
                        linear_proj=InferenceRowParallelLinear,
                        q_layernorm=IdentityOp,
                        kv_layernorm=IdentityOp,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        mla_fused_down_proj_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=IdentityOp,
                self_attention=ModuleSpec(
                    module=FusedMLASelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=MLASelfAttentionSubmodules(
                        linear_q_proj=TEColumnParallelLinear,
                        linear_qkv_down_proj=TELayerNormColumnParallelLinear,
                        linear_q_up_proj=TEColumnParallelLinear,
                        linear_kv_up_proj=TEColumnParallelLinear,
                        core_attention=TEDotProductAttention,
                        linear_proj=InferenceRowParallelLinear,
                        q_layernorm=IdentityOp,
                        kv_layernorm=IdentityOp,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
                sharded_state_dict_keys_map={
                    "self_attention.linear_q_down_proj.layer_norm_": "input_layernorm.",
                    "self_attention.linear_kv_down_proj.layer_norm_": "input_layernorm.",
                    "self_attention.linear_qkv_down_proj.layer_norm_": "input_layernorm.",
                },
            ),
        ),
        # Started with spec from gpt_layer_specs.py
        # Using the TE spec because we had problems getting the non-TE spec
        # working
        mlp_layer=ModuleSpec(
            module=MLPLayer,
            submodules=TransformerLayerSubmodules(
                mlp=partial(
                    MLP.as_mlp_submodule,
                    submodules=MLPSubmodules(
                        linear_fc1=InferenceLayerNormColumnParallelLinear,
                        linear_fc2=InferenceRowParallelLinear,
                    ),
                ),
                mlp_bda=get_bias_dropout_add,
            ),
        ),
        moe_layer=ModuleSpec(
            # Use inference-optimized MoE layer for end-to-end CUDA graph support
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                pre_mlp_layernorm=TENorm, mlp=moe_inference, mlp_bda=get_bias_dropout_add
            ),
        ),
        mtp_block_spec=ModuleSpec(
            module=MultiTokenPredictionBlock,
            submodules=MultiTokenPredictionBlockSubmodules(
                layer_specs=[
                    ModuleSpec(
                        module=MultiTokenPredictionLayer,
                        submodules=MultiTokenPredictionLayerSubmodules(
                            enorm=TENorm,
                            hnorm=TENorm,
                            # Keep both projection forms available for Hybrid MTP.
                            eh_proj=InferenceColumnParallelLinear,
                            e_proj=InferenceColumnParallelLinear,
                            h_proj=InferenceColumnParallelLinear,
                            mtp_model_layer=None,  # Built via pattern + hybrid_submodules
                            layer_norm=TENorm,
                        ),
                    )
                ]
            ),
        ),
    ),
)


gated_delta_product_inference_stack_spec = ModuleSpec(
    module=HybridStack,
    submodules=HybridStackSubmodules(
        mamba_layer=_get_gated_delta_product_mamba_layer_spec(
            InferenceLayerNormColumnParallelLinear, InferenceRowParallelLinear
        ),
        gdn_layer=hybrid_inference_stack_spec.submodules.gdn_layer,
        gdn2_layer=hybrid_inference_stack_spec.submodules.gdn2_layer,
        kda_layer=hybrid_inference_stack_spec.submodules.kda_layer,
        attention_layer=hybrid_inference_stack_spec.submodules.attention_layer,
        dsa_layer=hybrid_inference_stack_spec.submodules.dsa_layer,
        mlp_layer=hybrid_inference_stack_spec.submodules.mlp_layer,
        moe_layer=hybrid_inference_stack_spec.submodules.moe_layer,
        mtp_block_spec=hybrid_inference_stack_spec.submodules.mtp_block_spec,
    ),
)


def _get_wide_residual_hybrid_stack_spec(stack_spec: ModuleSpec) -> ModuleSpec:
    """Build a static HybridStack spec whose layers explicitly own wide connections."""

    submodules = stack_spec.submodules

    def layer_spec(module: type, spec: ModuleSpec | type | None) -> ModuleSpec | type | None:
        if spec is None:
            return None
        if spec is IdentityOp:
            return spec
        if not isinstance(spec, ModuleSpec):
            raise TypeError(f"Expected a ModuleSpec or IdentityOp, got {spec!r}.")
        return replace(spec, module=module)

    return replace(
        stack_spec,
        submodules=replace(
            submodules,
            mamba_layer=layer_spec(WideResidualMambaLayer, submodules.mamba_layer),
            gdn_layer=layer_spec(WideResidualTransformerLayer, submodules.gdn_layer),
            gdn2_layer=layer_spec(WideResidualTransformerLayer, submodules.gdn2_layer),
            attention_layer=layer_spec(WideResidualTransformerLayer, submodules.attention_layer),
            dsa_layer=layer_spec(WideResidualTransformerLayer, submodules.dsa_layer),
            csa_layer=layer_spec(WideResidualTransformerLayer, submodules.csa_layer),
            csa_qk_layernorm_layer=layer_spec(
                WideResidualTransformerLayer, submodules.csa_qk_layernorm_layer
            ),
            mla_layer=layer_spec(WideResidualTransformerLayer, submodules.mla_layer),
            mla_fused_down_proj_layer=layer_spec(
                WideResidualTransformerLayer, submodules.mla_fused_down_proj_layer
            ),
            mlp_layer=layer_spec(WideResidualTransformerLayer, submodules.mlp_layer),
            moe_layer=layer_spec(WideResidualTransformerLayer, submodules.moe_layer),
            # MTP consumes ordinary-width decoder readout and embedding activations. Keep its
            # complete layer selection static as well, but use the ordinary layer classes.
            mtp_stack_submodules=submodules,
        ),
    )


wide_residual_hybrid_stack_spec = _get_wide_residual_hybrid_stack_spec(hybrid_stack_spec)
wide_residual_gated_delta_product_stack_spec = _get_wide_residual_hybrid_stack_spec(
    gated_delta_product_stack_spec
)
wide_residual_hybrid_inference_stack_spec = _get_wide_residual_hybrid_stack_spec(
    hybrid_inference_stack_spec
)
wide_residual_gated_delta_product_inference_stack_spec = _get_wide_residual_hybrid_stack_spec(
    gated_delta_product_inference_stack_spec
)


def _replace_norm(spec, norm):
    """Return ``spec`` with every ``TENorm`` slot, at any depth, naming ``norm`` instead."""
    if spec is TENorm:
        return norm
    if isinstance(spec, ModuleSpec):
        return replace(
            spec,
            module=_replace_norm(spec.module, norm),
            submodules=_replace_norm(spec.submodules, norm),
        )
    if isinstance(spec, partial):
        return partial(
            spec.func,
            *(_replace_norm(arg, norm) for arg in spec.args),
            **{key: _replace_norm(value, norm) for key, value in spec.keywords.items()},
        )
    if isinstance(spec, (list, tuple)):
        return type(spec)(_replace_norm(item, norm) for item in spec)
    if is_dataclass(spec) and not isinstance(spec, type):
        return replace(
            spec,
            **{f.name: _replace_norm(getattr(spec, f.name), norm) for f in fields(spec) if f.init},
        )
    return spec


def with_norm_backend(stack_spec: ModuleSpec, norm_backend: str = "te") -> ModuleSpec:
    """Return ``stack_spec`` with its norms built by ``norm_backend`` (a ``rmsnorm_impl`` value).

    Every norm slot that names ``TENorm`` (layer, QK, MoE pre-MLP, MTP and final norms) names
    ``get_norm_module_spec(norm_backend)`` instead; ``"te"`` returns ``stack_spec`` itself.
    Norms fused into Transformer Engine linears are not separate slots and stay TE.
    """
    if norm_backend == "te":
        return stack_spec
    return _replace_norm(stack_spec, get_norm_module_spec(norm_backend))


# Backward-compatible aliases
mamba_stack_spec = hybrid_stack_spec
mamba_inference_stack_spec = hybrid_inference_stack_spec
gdp_stack_spec = gated_delta_product_stack_spec
gdp_inference_stack_spec = gated_delta_product_inference_stack_spec

# Comptime-determined MemT-1.0-Pro hybrid stack spec: explicit pre-attention input_layernorm
# supplies identical normalized hidden states to native QKV and MemTSelfAttention's memory branch.
memt_hybrid_stack_spec = ModuleSpec(
    module=HybridStack,
    submodules=replace(
        hybrid_stack_spec.submodules,
        attention_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=TENorm,
                self_attention=ModuleSpec(
                    module=MemTSelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=SelfAttentionSubmodules(
                        linear_qkv=TEColumnParallelLinear,
                        core_attention=TEDotProductAttention,
                        linear_proj=TERowParallelLinear,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
    ),
)


def hybrid_dsv4_stack_spec(config):
    """Config-aware hybrid stack spec whose ``D`` (DS_ATTENTION) layer runs the DSv4
    ``CompressedSparseAttention`` (CSA/HCA + ``CSAIndexer``), identical to the GPT
    ``dsv4_hybrid`` path, instead of the legacy ``DSAttention``.

    The default ``hybrid_stack_spec`` wires the ``D`` layer to ``AbsorbedMLASelfAttention +
    DSAttention`` (DS3.2-style sparse attention with no CSA/HCA compression). To run real
    DSv4 on HybridModel — and to be numerically equivalent to a GPT ``dsv4_hybrid``
    attention layer — we reuse GPT's own ``get_dsv4_hybrid_module_spec_for_backend``
    (which is config-aware, e.g. picks the qk-layernorm form from ``config``) so the two
    model paths build the *same* attention module. Selected via
    ``--spec megatron.core.models.hybrid.hybrid_layer_specs hybrid_dsv4_stack_spec``;
    ``hybrid_builder`` invokes this function with ``config`` when the spec is callable.
    """
    import dataclasses

    from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
        _get_backend_spec_provider,
        get_dsv4_hybrid_module_spec_for_backend,
    )

    backend = _get_backend_spec_provider(config)
    dsv4_attention = get_dsv4_hybrid_module_spec_for_backend(config, backend)

    def _wrap_dsv4_layer(compress_ratio=None):
        # Wrap the DSv4 attention in a hybrid TransformerLayer. When compress_ratio is given
        # (the 'C'/'H'/'W' layer symbols), bake it into the attention params so the layer uses a
        # fixed CSA(4)/HCA(128)/window-only(0) ratio regardless of csa_compress_ratios; otherwise
        # the layer reads its ratio from config.csa_compress_ratios (array-driven 'D' / GPT-parity
        # path). compress_ratio=0 builds neither the compressor nor the top-k indexer, so the
        # 'W' layer reuses the entire CSA/HCA code path as pure sliding-window attention.
        attn = dsv4_attention
        if compress_ratio is not None:
            attn = dataclasses.replace(
                dsv4_attention, params={**dsv4_attention.params, "compress_ratio": compress_ratio}
            )
        return ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                input_layernorm=TENorm, self_attention=attn, self_attn_bda=get_bias_dropout_add
            ),
        )

    # HybridStack builds 'C' layers from csa_qk_layernorm_layer when qk_layernorm is enabled.
    # The DSv4 attention spec already selects the qk-norm form from config, so both slots share
    # one layer; leaving csa_qk_layernorm_layer at the static default would silently drop the
    # config-aware attention (e.g. TE BatchedLinear) for every CSA layer.
    csa_layer = _wrap_dsv4_layer(compress_ratio=4)
    submodules = dataclasses.replace(
        hybrid_stack_spec.submodules,
        dsa_layer=_wrap_dsv4_layer(),  # 'D': array-driven (or window) DSv4 attention
        csa_layer=csa_layer,  # 'C': CSA
        csa_qk_layernorm_layer=csa_layer,  # 'C' with qk_layernorm
        hca_layer=_wrap_dsv4_layer(compress_ratio=128),  # 'H': HCA
        window_layer=_wrap_dsv4_layer(compress_ratio=0),  # 'W': sliding-window-only
    )
    return ModuleSpec(module=HybridStack, submodules=submodules)
