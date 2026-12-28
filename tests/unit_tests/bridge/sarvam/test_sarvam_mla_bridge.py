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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/tests/unit_tests/models/sarvam/test_sarvam_mla_bridge.py
# and the builder-relevant cases of tests/unit_tests/models/sarvam/test_sarvam_provider.py at the same commit.
# Source license: Apache-2.0.

"""Unit tests for the Sarvam MLA bridge."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.utils import conform_config_to_reference
from megatron.bridge.models.common.base import ModelConfig
from megatron.bridge.models.common.gpt.model_config import BridgeGPTMLAModelConfig
from megatron.bridge.models.common.transformer_config import MLATransformerConfig
from megatron.bridge.models.deepseek.deepseek_v3.modeling.attention import (
    get_deepseek_decoder_block_spec,
)
from megatron.bridge.models.sarvam.sarvam_mla_bridge import SarvamMLABridge


def _sarvam_mla_config(**overrides) -> SimpleNamespace:
    """A Sarvam MLA config with the attributes the remote ``SarvamMLAConfig`` sets, at sarvam-105b sizes."""
    values = dict(
        architectures=["SarvamMLAForCausalLM"],
        auto_map={"AutoModelForCausalLM": "modeling_sarvam_moe.SarvamMLAForCausalLM"},
        num_hidden_layers=32,
        hidden_size=4096,
        intermediate_size=16384,
        moe_intermediate_size=2048,
        num_attention_heads=64,
        num_experts=128,
        num_experts_per_tok=8,
        num_shared_experts=1,
        first_k_dense_replace=1,
        vocab_size=262144,
        max_position_embeddings=131072,
        rope_theta=10000.0,
        rope_scaling={
            "type": "deepseek_yarn",
            "factor": 40,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 4096,
        },
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        q_head_dim=192,
        # The remote config sets head_dim to kv_lora_rank + qk_rope_head_dim for vLLM.
        head_dim=576,
        rms_norm_eps=1e-6,
        initializer_range=0.006,
        attention_dropout=0.0,
        hidden_act="silu",
        use_qk_norm=True,
        routed_scaling_factor=2.5,
        moe_router_enable_expert_bias=True,
        tie_word_embeddings=False,
        torch_dtype="float16",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class TestSarvamMLABridge:
    def test_registration(self):
        assert issubclass(SarvamMLABridge, MegatronModelBridge)
        assert SarvamMLABridge.SOURCE_NAME == "SarvamMLAForCausalLM"

    def test_conversion_uses_builder_config(self):
        assert SarvamMLABridge.MODEL_CONFIG_CLASS is BridgeGPTMLAModelConfig

    def test_model_config_maps_common_and_mla_fields(self):
        model_config = SarvamMLABridge().hf_config_to_model_config(_sarvam_mla_config())

        assert isinstance(model_config, BridgeGPTMLAModelConfig)
        assert isinstance(model_config.transformer, MLATransformerConfig)
        assert model_config.num_layers == 32
        assert model_config.hidden_size == 4096
        assert model_config.ffn_hidden_size == 16384
        assert model_config.moe_ffn_hidden_size == 2048
        assert model_config.moe_shared_expert_intermediate_size == 2048
        assert model_config.moe_layer_freq == [0] + [1] * 31
        assert model_config.num_moe_experts == 128
        assert model_config.moe_router_topk == 8
        assert model_config.vocab_size == 262144
        assert model_config.seq_length == 131072
        assert model_config.transformer.rotary_base == 10000.0
        # kv_channels follows the attention heads, not the remote config's vLLM head_dim.
        assert model_config.kv_channels == 64
        assert model_config.multi_latent_attention is True
        assert model_config.q_lora_rank is None
        assert model_config.kv_lora_rank == 512
        assert model_config.qk_head_dim == 128
        assert model_config.qk_pos_emb_head_dim == 64
        assert model_config.v_head_dim == 128
        assert model_config.qk_layernorm is True
        assert model_config.position_embedding_type == "rope"
        assert model_config.rope_type == "yarn"
        assert model_config.rotary_scaling_factor == 40
        assert model_config.original_max_position_embeddings == 4096
        assert model_config.mscale_all_dim == 1.0
        assert model_config.params_dtype == torch.float16
        spec = model_config.transformer_layer_spec
        assert spec.func is get_deepseek_decoder_block_spec
        # The query-norm-free MLA attention needs Transformer Engine's fused norm + linear.
        assert spec.keywords == {
            "use_transformer_engine": True,
            "normalization": "RMSNorm",
            "vp_stage": None,
        }

    def test_model_config_keeps_sarvam_mla_settings(self):
        """The fixed Sarvam MLA settings that Megatron Bridge's Sarvam MLA provider defined."""
        model_config = SarvamMLABridge().hf_config_to_model_config(_sarvam_mla_config())

        expected = dict(
            normalization="RMSNorm",
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            share_embeddings_and_output_weights=False,
            make_vocab_size_divisible_by=128,
            add_qkv_bias=False,
            init_method_std=0.006,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            layernorm_epsilon=1e-6,
            moe_aux_loss_coeff=0,
            moe_router_pre_softmax=True,
            moe_router_enable_expert_bias=True,
            moe_router_bias_update_rate=1e-3,
            moe_grouped_gemm=True,
            moe_permute_fusion=True,
            moe_router_topk_scaling_factor=2.5,
            moe_shared_expert_overlap=False,
            moe_router_dtype="fp32",
            moe_router_score_function="sigmoid",
            moe_token_dispatcher_type="alltoall",
            attention_softmax_in_fp32=True,
            persist_layer_norm=True,
            cross_entropy_fusion_impl="te",
            cp_comm_type="p2p",
            recompute_granularity="selective",
            recompute_modules=["moe"],
            rope_scaling=False,
            rope_scaling_factor=1.0,
            # Megatron Core's defaults, which the provider kept.
            cross_entropy_loss_fusion=False,
            deallocate_pipeline_outputs=False,
            gradient_accumulation_fusion=False,
            masked_softmax_fusion=False,
        )
        for name, value in expected.items():
            assert getattr(model_config, name) == value, name

    def test_yarn_settings_follow_the_checkpoint(self):
        rope_scaling = {
            "type": "deepseek_yarn",
            "factor": 8,
            "beta_fast": 16,
            "beta_slow": 2,
            "mscale": 0.707,
            "mscale_all_dim": 0.707,
            "original_max_position_embeddings": 2048,
        }
        hf_config = _sarvam_mla_config(rope_scaling=rope_scaling)

        config = SarvamMLABridge().hf_config_to_model_config(hf_config)

        assert config.rotary_scaling_factor == 8
        assert config.beta_fast == 16
        assert config.beta_slow == 2
        assert config.mscale == 0.707
        assert config.mscale_all_dim == 0.707
        assert config.original_max_position_embeddings == 2048

    def test_yarn_settings_read_the_rope_type_key(self):
        """Transformers 5 standardizes ``type`` into ``rope_type`` and keeps rope_theta in the same dict."""
        rope_parameters = {
            "rope_type": "deepseek_yarn",
            "factor": 40.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 4096,
            "rope_theta": 10000.0,
        }
        hf_config = _sarvam_mla_config(
            rope_scaling=rope_parameters, rope_parameters=rope_parameters
        )
        del hf_config.rope_theta

        config = SarvamMLABridge().hf_config_to_model_config(hf_config)

        assert config.rotary_scaling_factor == 40.0
        assert config.original_max_position_embeddings == 4096
        assert config.transformer.rotary_base == 10000.0

    def test_model_config_round_trip(self):
        model_config = SarvamMLABridge().hf_config_to_model_config(_sarvam_mla_config())

        restored = ModelConfig.from_dict(model_config.as_dict())

        assert isinstance(restored, BridgeGPTMLAModelConfig)
        assert restored.transformer_layer_spec.func is get_deepseek_decoder_block_spec
        assert restored.transformer_layer_spec.keywords["use_transformer_engine"] is True
        assert restored.transformer.rotary_base == 10000.0
        assert restored.rotary_scaling_factor == 40
        assert restored.q_lora_rank is None

    def test_export_writes_the_release_head_sizes(self):
        """head_dim is the latent attention head size vLLM's MLA reads, not kv_channels."""
        model_config = SarvamMLABridge().hf_config_to_model_config(_sarvam_mla_config())
        assert model_config.kv_channels == 64

        hf_cfg = SarvamMLABridge.megatron_to_hf_config(model_config)

        # kv_lora_rank + qk_rope_head_dim and qk_nope_head_dim + qk_rope_head_dim.
        assert hf_cfg["head_dim"] == 512 + 64
        assert hf_cfg["q_head_dim"] == 128 + 64

    def test_export_of_an_unchanged_model_reproduces_the_release_config(self):
        hf_config = _sarvam_mla_config()
        reference = vars(hf_config)
        model_config = SarvamMLABridge().hf_config_to_model_config(hf_config)

        exported = conform_config_to_reference(
            SarvamMLABridge.megatron_to_hf_config(model_config), reference
        )

        changed = {
            key: (value, exported[key])
            for key, value in reference.items()
            if exported[key] != value
        }
        assert changed == {}

    def test_model_config_requires_torch_dtype_attribute(self):
        """torch_dtype is required for dtype mapping."""
        cfg = SimpleNamespace(
            architectures=["SarvamMLAForCausalLM"],
            auto_map={"AutoModelForCausalLM": "modeling_sarvam.SarvamMLAForCausalLM"},
            num_hidden_layers=1,
            hidden_size=128,
            intermediate_size=512,
            moe_intermediate_size=64,
            num_attention_heads=4,
            num_experts=2,
            num_experts_per_tok=1,
            num_shared_experts=1,
            first_k_dense_replace=0,
            vocab_size=32000,
            max_position_embeddings=1024,
            rope_theta=8_000_000.0,
            # MLA fields
            kv_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
        )

        with pytest.raises(AssertionError, match="torch_dtype"):
            SarvamMLABridge().hf_config_to_model_config(cfg)

    @pytest.mark.parametrize(
        ("torch_dtype", "expected"),
        [("bfloat16", torch.bfloat16), ("float16", torch.float16), ("float32", torch.float32)],
    )
    def test_dtype_handling_multiple_precisions(self, torch_dtype, expected):
        hf_config = _sarvam_mla_config(torch_dtype=torch_dtype)

        config = SarvamMLABridge().hf_config_to_model_config(hf_config)

        assert config.params_dtype == expected
        assert config.bf16 is (expected == torch.bfloat16)
        assert config.fp16 is (expected == torch.float16)

    def test_mapping_registry_basic_lookups(self):
        bridge = SarvamMLABridge()
        reg = bridge.mapping_registry()

        assert reg is not None
        assert len(reg) > 0

        m = reg.megatron_to_hf_lookup("embedding.word_embeddings.weight")
        assert m is not None
        assert m.hf_param == "model.embed_tokens.weight"

        m = reg.megatron_to_hf_lookup("decoder.layers.0.self_attention.linear_proj.weight")
        assert m is not None
        assert m.hf_param == "model.layers.0.self_attn.o_proj.weight"

    def test_mapping_registry_types(self):
        bridge = SarvamMLABridge()
        registry = bridge.mapping_registry()

        assert registry is not None
        assert len(registry.mappings) > 0

        mapping_types = [type(m).__name__ for m in registry.mappings]
        assert "AutoMapping" in mapping_types
        assert "GatedMLPMapping" in mapping_types

    def test_mapping_registry_contains_expected_auto_mapping_patterns(self):
        """Validate presence of key MLA-specific AutoMapping patterns."""
        bridge = SarvamMLABridge()
        registry = bridge.mapping_registry()

        auto_mappings = [m for m in registry.mappings if type(m).__name__ == "AutoMapping"]
        hf_params = [m.hf_param for m in auto_mappings]
        megatron_params = [m.megatron_param for m in auto_mappings]

        expected_pairs = [
            # Embedding / output / final norm
            ("embedding.word_embeddings.weight", "model.embed_tokens.weight"),
            ("output_layer.weight", "lm_head.weight"),
            ("decoder.final_layernorm.weight", "model.norm.weight"),
            # Layernorm + proj
            ("decoder.layers.*.input_layernorm.weight", "model.layers.*.input_layernorm.weight"),
            (
                "decoder.layers.*.self_attention.linear_proj.weight",
                "model.layers.*.self_attn.o_proj.weight",
            ),
            # MLA q projection and kv projections/layernorm
            (
                "decoder.layers.*.self_attention.linear_q_proj.weight",
                "model.layers.*.self_attn.q_proj.weight",
            ),
            (
                "decoder.layers.*.self_attention.linear_kv_down_proj.weight",
                "model.layers.*.self_attn.kv_a_proj_with_mqa.weight",
            ),
            (
                "decoder.layers.*.self_attention.linear_kv_up_proj.weight",
                "model.layers.*.self_attn.kv_b_proj.weight",
            ),
            (
                "decoder.layers.*.self_attention.linear_kv_up_proj.layer_norm_weight",
                "model.layers.*.self_attn.kv_a_layernorm.weight",
            ),
            # Mcore local spec alias
            (
                "decoder.layers.*.self_attention.kv_layernorm.weight",
                "model.layers.*.self_attn.kv_a_layernorm.weight",
            ),
            # Router mappings
            ("decoder.layers.*.mlp.router.weight", "model.layers.*.mlp.gate.weight"),
            (
                "decoder.layers.*.mlp.router.expert_bias",
                "model.layers.*.mlp.gate.e_score_correction_bias",
            ),
            # Dense MLP down-proj
            ("decoder.layers.*.mlp.linear_fc2.weight", "model.layers.*.mlp.down_proj.weight"),
            # Expert + shared expert down-proj
            (
                "decoder.layers.*.mlp.experts.linear_fc2.weight*",
                "model.layers.*.mlp.experts.*.down_proj.weight",
            ),
            (
                "decoder.layers.*.mlp.shared_experts.linear_fc2.weight",
                "model.layers.*.mlp.shared_experts.down_proj.weight",
            ),
        ]

        for megatron_param, hf_param in expected_pairs:
            assert megatron_param in megatron_params
            assert hf_param in hf_params

    def test_mapping_registry_post_attention_layernorm_maps_to_two_targets(self):
        """
        Sarvam MLA maps HF post_attention_layernorm to two possible Megatron params
        (dense vs MoE layer type). Validate both mappings exist.
        """
        bridge = SarvamMLABridge()
        registry = bridge.mapping_registry()

        auto_mappings = [m for m in registry.mappings if type(m).__name__ == "AutoMapping"]
        pairs = {(m.megatron_param, m.hf_param) for m in auto_mappings}

        assert (
            "decoder.layers.*.pre_mlp_layernorm.weight",
            "model.layers.*.post_attention_layernorm.weight",
        ) in pairs
        assert (
            "decoder.layers.*.mlp.linear_fc1.layer_norm_weight",
            "model.layers.*.post_attention_layernorm.weight",
        ) in pairs

        rev = registry.hf_to_megatron_lookup("model.layers.0.post_attention_layernorm.weight")
        assert rev is not None
        assert rev.megatron_param in {
            "decoder.layers.0.pre_mlp_layernorm.weight",
            "decoder.layers.0.mlp.linear_fc1.layer_norm_weight",
        }

    def test_mapping_registry_gated_mlp_mappings_structure(self):
        bridge = SarvamMLABridge()
        registry = bridge.mapping_registry()

        gated = [m for m in registry.mappings if type(m).__name__ == "GatedMLPMapping"]
        assert len(gated) >= 3

        megatron_params = {m.megatron_param for m in gated}
        assert "decoder.layers.*.mlp.linear_fc1.weight" in megatron_params
        assert "decoder.layers.*.mlp.experts.linear_fc1.weight*" in megatron_params
        assert "decoder.layers.*.mlp.shared_experts.linear_fc1.weight" in megatron_params

    def test_mapping_registry_parameter_mappings(self):
        bridge = SarvamMLABridge()
        registry = bridge.mapping_registry()

        auto_mappings = [m for m in registry.mappings if type(m).__name__ == "AutoMapping"]
        hf_params = [m.hf_param for m in auto_mappings]
        megatron_params = [m.megatron_param for m in auto_mappings]

        # Embedding / output
        assert "model.embed_tokens.weight" in hf_params
        assert "embedding.word_embeddings.weight" in megatron_params
        assert "lm_head.weight" in hf_params
        assert "output_layer.weight" in megatron_params

        # Router bias mapping is MLA-specific in this bridge
        assert "model.layers.*.mlp.gate.e_score_correction_bias" in hf_params
        assert "decoder.layers.*.mlp.router.expert_bias" in megatron_params

        # KV layernorm mapping
        assert "model.layers.*.self_attn.kv_a_layernorm.weight" in hf_params

    def test_mapping_registry_reverse_lookup(self):
        bridge = SarvamMLABridge()
        registry = bridge.mapping_registry()

        m = registry.hf_to_megatron_lookup("model.layers.7.self_attn.o_proj.weight")
        assert m is not None
        assert m.megatron_param == "decoder.layers.7.self_attention.linear_proj.weight"

        m = registry.hf_to_megatron_lookup("model.layers.7.self_attn.q_proj.weight")
        assert m is not None
        assert m.megatron_param == "decoder.layers.7.self_attention.linear_q_proj.weight"

        m = registry.hf_to_megatron_lookup("model.layers.7.self_attn.kv_a_layernorm.weight")
        assert m is not None
        # There are two megatron aliases mapping to the same HF weight; accept either.
        assert m.megatron_param in {
            "decoder.layers.7.self_attention.linear_kv_up_proj.layer_norm_weight",
            "decoder.layers.7.self_attention.kv_layernorm.weight",
        }

        m = registry.hf_to_megatron_lookup("model.layers.2.mlp.gate.e_score_correction_bias")
        assert m is not None
        assert m.megatron_param == "decoder.layers.2.mlp.router.expert_bias"


class TestSarvamMLARopeScalingExport:
    """Export writes the model's MLA rotary settings, not the reference model's."""

    @staticmethod
    def _exported_against_the_release(model_config: BridgeGPTMLAModelConfig) -> dict:
        """The config AutoBridge builds for ``model_config`` with sarvam-105b's config as the reference."""
        return conform_config_to_reference(
            SarvamMLABridge.megatron_to_hf_config(model_config), vars(_sarvam_mla_config())
        )

    def test_changed_yarn_settings_replace_the_reference_settings(self):
        rope_scaling = {
            "type": "deepseek_yarn",
            "factor": 8,
            "beta_fast": 16,
            "beta_slow": 2,
            "mscale": 0.707,
            "mscale_all_dim": 0.707,
            "original_max_position_embeddings": 2048,
        }
        model_config = SarvamMLABridge().hf_config_to_model_config(
            _sarvam_mla_config(rope_scaling=rope_scaling)
        )

        assert self._exported_against_the_release(model_config)["rope_scaling"] == rope_scaling

    def test_a_model_without_scaling_exports_a_factor_of_one(self):
        model_config = SarvamMLABridge().hf_config_to_model_config(
            _sarvam_mla_config(rope_scaling=None)
        )

        rope_scaling = self._exported_against_the_release(model_config)["rope_scaling"]

        # YaRN with a factor of 1.0 applies plain RoPE, in Megatron and in the release's attention.
        assert rope_scaling["type"] == "deepseek_yarn"
        assert rope_scaling["factor"] == 1.0
        assert rope_scaling["mscale_all_dim"] == 1.0

    def test_plain_rope_exports_the_default_type(self):
        model_config = SarvamMLABridge().hf_config_to_model_config(_sarvam_mla_config())
        model_config.rope_type = "rope"

        exported = SarvamMLABridge.megatron_to_hf_config(model_config)

        # MLA still scales its softmax by the factor and mscale_all_dim, as the release's attention does.
        assert exported["rope_scaling"] == {"type": "default", "factor": 40, "mscale_all_dim": 1.0}
        assert self._exported_against_the_release(model_config)["rope_scaling"]["type"] == "default"

    def test_plain_rope_settings_import_back(self):
        model_config = SarvamMLABridge().hf_config_to_model_config(_sarvam_mla_config())
        model_config.rope_type = "rope"
        exported = self._exported_against_the_release(model_config)

        restored = SarvamMLABridge().hf_config_to_model_config(
            _sarvam_mla_config(rope_scaling=exported["rope_scaling"])
        )

        assert restored.rope_type == "rope"
        assert restored.rotary_scaling_factor == 40
        assert restored.mscale_all_dim == 1.0
