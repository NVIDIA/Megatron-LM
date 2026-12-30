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

from types import SimpleNamespace

import pytest

from megatron.bridge.conversion.param_mapping import (
    ColumnParallelMapping,
    GatedMLPMapping,
    ReplicatedMapping,
    RowParallelMapping,
)
from megatron.bridge.models.common.base import ModelConfig
from megatron.bridge.models.kimi.kimi_linear.kimi_linear_bridge import KimiLinearBridge
from megatron.bridge.models.kimi.kimi_linear.kimi_linear_config import (
    KimiLinearModelConfig,
    KimiLinearTransformerConfig,
    kimi_linear_hybrid_pattern,
    kimi_linear_hybrid_stack_spec,
)


@pytest.fixture
def kimi_linear_config() -> SimpleNamespace:
    """moonshotai/Kimi-Linear-48B-A3B-Instruct truncated to four layers: three KDA, then one MLA."""
    return SimpleNamespace(
        architectures=["KimiLinearForCausalLM"],
        model_type="kimi_linear",
        first_k_dense_replace=1,
        head_dim=72,
        hidden_act="silu",
        hidden_size=2304,
        initializer_range=0.02,
        intermediate_size=9216,
        kv_lora_rank=512,
        linear_attn_config={
            "full_attn_layers": [4],
            "head_dim": 128,
            "kda_layers": [1, 2, 3],
            "num_heads": 32,
            "short_conv_kernel_size": 4,
        },
        max_position_embeddings=1048576,
        mla_use_nope=True,
        moe_intermediate_size=1024,
        moe_layer_freq=1,
        moe_renormalize=True,
        moe_router_activation_func="sigmoid",
        num_attention_heads=32,
        num_expert_group=1,
        num_experts=256,
        num_experts_per_token=8,
        num_hidden_layers=4,
        num_key_value_heads=32,
        num_shared_experts=1,
        q_lora_rank=None,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        routed_scaling_factor=2.446,
        tie_word_embeddings=False,
        topk_group=1,
        torch_dtype="bfloat16",
        v_head_dim=128,
        vocab_size=163840,
    )


def test_hybrid_pattern_has_one_attention_and_one_ffn_position_per_layer(kimi_linear_config):
    # layer 0 is dense (first_k_dense_replace=1); layer 3 is MLA
    assert kimi_linear_hybrid_pattern(kimi_linear_config) == "K-KEKE+E"


def test_kda_and_full_attention_layers_must_partition_the_stack(kimi_linear_config):
    kimi_linear_config.linear_attn_config = {
        **kimi_linear_config.linear_attn_config,
        "full_attn_layers": [3, 4],
    }
    with pytest.raises(ValueError, match="partition"):
        kimi_linear_hybrid_pattern(kimi_linear_config)


def test_conversion_uses_builder_config():
    assert KimiLinearBridge.MODEL_CONFIG_CLASS is KimiLinearModelConfig
    assert KimiLinearModelConfig.transformer_config_class is KimiLinearTransformerConfig


def test_model_config(kimi_linear_config):
    config = KimiLinearBridge().hf_config_to_model_config(kimi_linear_config)
    assert isinstance(config, KimiLinearModelConfig)
    assert config.num_layers == 8
    assert config.hybrid_layer_pattern == "K-KEKE+E"
    assert config.position_embedding_type == "none"
    assert config.hybrid_stack_spec is kimi_linear_hybrid_stack_spec
    # MLA: no query LoRA, a 64-wide rope slice that the identity rotation leaves unchanged
    assert config.multi_latent_attention is True
    assert config.q_lora_rank is None
    assert config.kv_lora_rank == 512
    assert (
        config.qk_head_dim == 128 and config.qk_pos_emb_head_dim == 64 and config.v_head_dim == 128
    )
    # KDA: two-stage gates with the unbounded softplus gate
    assert config.kda_two_stage_gates is True
    assert config.kda_lower_bound is None
    assert config.linear_num_key_heads == 32 and config.linear_key_head_dim == 128
    assert config.linear_conv_kernel_dim == 4
    # MoE: DeepSeek-V3 router
    assert config.num_moe_experts == 256
    assert config.moe_router_topk == 8
    assert config.moe_ffn_hidden_size == 1024
    assert config.moe_shared_expert_intermediate_size == 1024
    assert config.moe_router_score_function == "sigmoid"
    assert config.moe_router_enable_expert_bias is True
    assert config.moe_router_topk_scaling_factor == pytest.approx(2.446)
    assert list(config.moe_layer_freq) == [0, 0, 0, 1, 0, 1, 0, 1]


def test_model_config_round_trip(kimi_linear_config):
    config = KimiLinearBridge().hf_config_to_model_config(kimi_linear_config)
    restored = ModelConfig.from_dict(config.as_dict())
    assert isinstance(restored, KimiLinearModelConfig)
    assert restored.hybrid_layer_pattern == "K-KEKE+E"
    assert restored.kda_two_stage_gates is True


@pytest.mark.parametrize(
    ("field", "value"), [("mla_use_nope", False), ("q_lora_rank", 1536), ("moe_renormalize", False)]
)
def test_unsupported_variants_are_rejected(kimi_linear_config, field, value):
    setattr(kimi_linear_config, field, value)
    with pytest.raises(NotImplementedError):
        KimiLinearBridge().hf_config_to_model_config(kimi_linear_config)


def test_mapping_registry_resolves_every_layer_type(kimi_linear_config):
    bridge = KimiLinearBridge()
    bridge.hf_config = kimi_linear_config
    registry = bridge.mapping_registry()
    cases = {
        # HF layer i -> Megatron attention layer 2i, FFN layer 2i + 1
        "decoder.layers.0.self_attention.beta_proj.weight": (
            "model.layers.0.self_attn.b_proj.weight",
            ColumnParallelMapping,
        ),
        "decoder.layers.2.self_attention.f_a_proj.weight": (
            "model.layers.1.self_attn.f_a_proj.weight",
            ReplicatedMapping,
        ),
        "decoder.layers.4.self_attention.out_proj.weight": (
            "model.layers.2.self_attn.o_proj.weight",
            RowParallelMapping,
        ),
        "decoder.layers.6.self_attention.linear_kv_down_proj.weight": (
            "model.layers.3.self_attn.kv_a_proj_with_mqa.weight",
            ReplicatedMapping,
        ),
        "decoder.layers.6.self_attention.linear_q_proj.weight": (
            "model.layers.3.self_attn.q_proj.weight",
            ColumnParallelMapping,
        ),
        "decoder.layers.1.mlp.linear_fc2.weight": (
            "model.layers.0.mlp.down_proj.weight",
            RowParallelMapping,
        ),
        "decoder.layers.3.mlp.shared_experts.linear_fc2.weight": (
            "model.layers.1.block_sparse_moe.shared_experts.down_proj.weight",
            RowParallelMapping,
        ),
        "decoder.layers.7.mlp.router.expert_bias": (
            "model.layers.3.block_sparse_moe.gate.e_score_correction_bias",
            None,
        ),
    }
    for megatron_name, (hf_name, mapping_type) in cases.items():
        mapping = registry.megatron_to_hf_lookup(megatron_name)
        assert mapping is not None, megatron_name
        if mapping_type is not None:
            assert isinstance(mapping, mapping_type), megatron_name
        assert mapping.hf_param == hf_name
        assert registry.hf_to_megatron_lookup(hf_name) is not None, hf_name
    experts = registry.megatron_to_hf_lookup("decoder.layers.5.mlp.experts.linear_fc1.weight7")
    assert isinstance(experts, GatedMLPMapping)
    assert experts.hf_param == {
        "gate": "model.layers.2.block_sparse_moe.experts.7.w1.weight",
        "up": "model.layers.2.block_sparse_moe.experts.7.w3.weight",
    }
    # the fused KDA input projection and convolution gather the three HF q/k/v tensors
    in_proj = registry.megatron_to_hf_lookup("decoder.layers.0.self_attention.in_proj.weight")
    assert list(in_proj.hf_param.values()) == [
        f"model.layers.0.self_attn.{p}_proj.weight" for p in "qkv"
    ]


def test_kda_a_log_keeps_the_hf_shape(kimi_linear_config):
    bridge = KimiLinearBridge()
    bridge.hf_config = kimi_linear_config
    mapping = bridge.mapping_registry().megatron_to_hf_lookup(
        "decoder.layers.0.self_attention.A_log"
    )
    assert mapping.hf_param == "model.layers.0.self_attn.A_log"
    assert mapping._hf_shape == (1, 1, 32, 1)


def test_hf_config_layer_count_comes_from_the_pattern(kimi_linear_config):
    config = KimiLinearBridge().hf_config_to_model_config(kimi_linear_config)
    hf = KimiLinearBridge.megatron_to_hf_config(config)
    assert hf["num_hidden_layers"] == 4
