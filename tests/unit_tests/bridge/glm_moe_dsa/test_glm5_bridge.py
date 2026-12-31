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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/tests/unit_tests/models/glm_moe_dsa/test_glm5_bridge.py
# Source license: Apache-2.0.

"""Unit tests for the GLM-5 MoE DSA bridge."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import GlmMoeDsaConfig

from megatron.bridge import AutoBridge
from megatron.bridge.conversion import checkpoint as checkpoint_module
from megatron.bridge.conversion import quantization_utils
from megatron.bridge.conversion.param_mapping import AutoMapping, GatedMLPMapping, QKVMapping
from megatron.bridge.models.common.base import ModelConfig
from megatron.bridge.models.common.transformer_config import MLATransformerConfig
from megatron.bridge.models.glm.glm5.glm5_bridge import GLM5Bridge
from megatron.bridge.models.glm.glm5.glm5_builder import GLM5ModelBuilder
from megatron.bridge.models.glm.glm5.glm5_config import (
    GLM5ModelConfig,
    glm_hybrid_pattern,
    split_glm_pattern,
    validate_glm_hybrid_pattern,
)
from megatron.bridge.models.glm.glm5.modeling.hybrid_stack import GLMHybridStack
from megatron.core.transformer.experimental_attention_variant.dsa import is_dsa_skip_topk_layer

pytestmark = pytest.mark.unit


def test_glm53_config_loads_through_shared_bridge() -> None:
    """GLM-5.3 architecture settings resolve through the existing GLM bridge."""
    config = GlmMoeDsaConfig(
        architectures=["GlmMoeDsaForCausalLM"],
        num_hidden_layers=78,
        hidden_size=6144,
        num_attention_heads=64,
        n_routed_experts=256,
        num_experts_per_tok=8,
        first_k_dense_replace=3,
        q_lora_rank=2048,
        kv_lora_rank=512,
        qk_head_dim=256,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        rope_parameters={"rope_theta": 8_000_000, "rope_type": "default"},
        index_topk_freq=4,
        index_skip_topk_offset=3,
        indexer_rope_interleave=True,
        num_nextn_predict_layers=1,
    )
    auto_bridge = AutoBridge.from_hf_config(config)
    model_config = auto_bridge.get_model_config()

    assert isinstance(auto_bridge._model_bridge, GLM5Bridge)
    assert isinstance(model_config, GLM5ModelConfig)
    assert model_config.num_layers == 156
    assert model_config.hidden_size == 6144
    assert model_config.num_attention_heads == 64
    assert model_config.num_moe_experts == 256
    assert model_config.moe_router_topk == 8
    assert model_config.q_lora_rank == 2048
    assert model_config.kv_lora_rank == 512
    assert model_config.qk_head_dim == 192
    assert model_config.qk_pos_emb_head_dim == 64
    assert model_config.v_head_dim == 256
    assert model_config.rotary_base == model_config.transformer.rotary_base == 8_000_000
    assert model_config.dsa_indexer_topk_freq == 4
    assert model_config.dsa_indexer_skip_topk_offset == 3
    assert model_config.moe_layer_freq == [0, 0] * 3 + [0, 1] * 75
    assert model_config.mtp_num_layers is None


_DSA_INDEXER_SUFFIXES = {
    "linear_wq_b.weight": "wq_b.weight",
    "linear_wk.weight": "wk.weight",
    "k_norm.weight": "k_norm.weight",
    "k_norm.bias": "k_norm.bias",
    "linear_weights_proj.weight": "weights_proj.weight",
}


@pytest.fixture
def glm5_bridge() -> GLM5Bridge:
    """Create a GLM-5 bridge with only the config fields read by mapping_registry."""
    bridge = GLM5Bridge()
    bridge.hf_config = SimpleNamespace(num_hidden_layers=4, num_nextn_predict_layers=1)
    return bridge


def _mapping_by_megatron_param(bridge: GLM5Bridge) -> dict[str, object]:
    return {mapping.megatron_param: mapping for mapping in bridge.mapping_registry()}


def _model_config_from_hf_config(**config_overrides: int) -> GLM5ModelConfig:
    config = {
        "first_k_dense_replace": 3,
        "num_hidden_layers": 78,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "qk_head_dim": 256,
        "qk_nope_head_dim": 192,
        # Transformers currently normalizes this raw-config value from 64 to
        # head_dim=192 for GLM-5.2. The bridge must not propagate that value.
        "qk_rope_head_dim": 192,
        "rope_parameters": {"rope_theta": 1_000_000},
        "index_head_dim": 128,
        "index_n_heads": 32,
        "index_topk": 2048,
        "indexer_rope_interleave": True,
        "torch_dtype": "bfloat16",
    }
    config.update(config_overrides)

    return GLM5Bridge().hf_config_to_model_config(SimpleNamespace(**config))


def test_hf_config_ignores_upstream_num_experts_default() -> None:
    """GLM-5 ignores the num_experts default injected by affected Transformers versions."""
    hf_config = GlmMoeDsaConfig(n_routed_experts=8, indexer_rope_interleave=True)

    model_config_kwargs = GLM5Bridge().hf_config_to_model_config_kwargs(hf_config)

    assert getattr(hf_config, "num_experts", None) in (None, 256)
    assert model_config_kwargs["num_moe_experts"] == hf_config.n_routed_experts == 8


@pytest.mark.parametrize(
    ("hf_config", "should_map"),
    [
        (SimpleNamespace(num_experts=256, n_routed_experts=8), False),
        (SimpleNamespace(num_experts=8), True),
        (SimpleNamespace(n_routed_experts=8), True),
    ],
)
def test_num_experts_workaround_is_config_shape_specific(
    hf_config: SimpleNamespace, should_map: bool
) -> None:
    """The workaround applies only to the conflicting upstream config shape."""
    bridge = GLM5Bridge()

    result = bridge._should_map_hf_config_field(hf_config, "num_experts", "num_moe_experts", 256)

    assert result is should_map


def test_megatron_config_export_keeps_generic_moe_aliases() -> None:
    """GLM-5 keeps the generic reverse mappings rather than establishing a special default."""
    mapped_config = GLM5Bridge.megatron_to_hf_config(
        SimpleNamespace(
            num_moe_experts=8,
            hybrid_layer_pattern="D-DE",
            dsa_indexer_topk_freq=1,
            dsa_indexer_skip_topk_offset=0,
        )
    )

    assert mapped_config["num_experts"] == 8
    assert mapped_config["num_local_experts"] == 8
    assert mapped_config["n_routed_experts"] == 8


def test_megatron_config_export_does_not_emit_training_seq_length_as_max_position_embeddings() -> (
    None
):
    """``seq_length`` is the fine-tuning context, not the model's context capability; leave it to the reference."""
    mapped_config = GLM5Bridge.megatron_to_hf_config(
        SimpleNamespace(
            num_moe_experts=8,
            num_layers=4,
            seq_length=8192,
            hybrid_layer_pattern="D-DE",
            dsa_indexer_topk_freq=1,
            dsa_indexer_skip_topk_offset=0,
        )
    )

    assert "max_position_embeddings" not in mapped_config
    assert mapped_config["num_experts"] == 8
    assert mapped_config["num_hidden_layers"] == 2
    assert mapped_config["first_k_dense_replace"] == 1


def test_megatron_config_export_reference_supplies_max_position_embeddings() -> None:
    """With a reference config, the exported value must be the reference one (1048576 for GLM-5.2), not seq_length."""
    from megatron.bridge.conversion.utils import conform_config_to_reference

    mapped_config = GLM5Bridge.megatron_to_hf_config(
        SimpleNamespace(
            num_moe_experts=256,
            num_layers=156,
            seq_length=8192,
            hybrid_layer_pattern="D-" * 3 + "DE" * 75,
            dsa_indexer_topk_freq=4,
            dsa_indexer_skip_topk_offset=3,
        )
    )
    assert mapped_config["num_hidden_layers"] == 78
    assert mapped_config["index_topk_freq"] == 4
    assert mapped_config["index_skip_topk_offset"] == 3
    reference = {"max_position_embeddings": 1048576, "n_routed_experts": 256}
    conformed = conform_config_to_reference(mapped_config, reference)

    assert conformed["max_position_embeddings"] == 1048576


@pytest.mark.parametrize(
    ("config_overrides", "expected_topk_freq", "expected_skip_topk_offset"),
    [({}, 1, 0), ({"index_topk_freq": 4, "index_skip_topk_offset": 3}, 4, 3)],
)
def test_model_config_maps_dsa_architecture_from_hf_config(
    config_overrides: dict[str, int], expected_topk_freq: int, expected_skip_topk_offset: int
) -> None:
    """GLM-5 version-specific DSA architecture stays owned by the bridge."""
    model_config = _model_config_from_hf_config(**config_overrides)

    assert model_config.experimental_attention_variant == "dsa"
    assert model_config.cp_comm_type == "allgather"
    assert model_config.qk_pos_emb_head_dim == 64
    assert model_config.dsa_indexer_head_dim == 128
    assert model_config.dsa_indexer_n_heads == 32
    assert model_config.dsa_indexer_topk == 2048
    assert model_config.dsa_indexer_rope_interleaved is True
    assert model_config.dsa_indexer_topk_freq == expected_topk_freq
    assert model_config.dsa_indexer_skip_topk_offset == expected_skip_topk_offset
    assert model_config.dsa_indexer_rotate_activation is False
    assert model_config.dsa_indexer_k_norm_epsilon == 1e-6
    assert model_config.dsa_indexer_loss_coeff == 0.001
    assert model_config.dsa_indexer_use_sparse_loss is True


def test_model_config_keeps_pretrained_router_bias_fixed() -> None:
    """Retain pretrained expert bias without updating it during fine-tuning."""
    model_config = _model_config_from_hf_config()

    assert model_config.moe_router_enable_expert_bias is True
    assert model_config.moe_router_bias_update_rate == 0


def test_model_config_uses_hybridep_dispatcher() -> None:
    """GLM-5 avoids the affected grouped all-to-all transport path."""
    model_config = _model_config_from_hf_config()

    assert model_config.moe_token_dispatcher_type == "flex"
    assert model_config.moe_flex_dispatcher_backend == "hybridep"
    assert model_config.moe_flex_dispatcher_num_sms == 16
    assert model_config.moe_permute_fusion_into_hybridep is False


def test_mapping_registry_includes_grouped_and_local_expert_fc2_paths(
    glm5_bridge: GLM5Bridge,
) -> None:
    """GLM-5 MoE export supports both packed and local-expert down-projection names."""
    mappings = _mapping_by_megatron_param(glm5_bridge)

    grouped_mapping = mappings["decoder.layers.3.mlp.experts.linear_fc2.weight*"]
    assert isinstance(grouped_mapping, AutoMapping)
    assert grouped_mapping.hf_param == "model.layers.1.mlp.experts.*.down_proj.weight"

    local_expert_mapping = mappings[
        "decoder.layers.3.mlp.experts.local_experts.*.linear_fc2.weight"
    ]
    assert isinstance(local_expert_mapping, AutoMapping)
    assert local_expert_mapping.hf_param == "model.layers.1.mlp.experts.*.down_proj.weight"

    registry = glm5_bridge.mapping_registry()
    grouped_lookup = registry.megatron_to_hf_lookup(
        "decoder.layers.5.mlp.experts.linear_fc2.weight3"
    )
    assert grouped_lookup is not None
    assert grouped_lookup.hf_param == "model.layers.2.mlp.experts.3.down_proj.weight"

    local_expert_lookup = registry.megatron_to_hf_lookup(
        "decoder.layers.5.mlp.experts.local_experts.3.linear_fc2.weight"
    )
    assert local_expert_lookup is not None
    assert local_expert_lookup.hf_param == "model.layers.2.mlp.experts.3.down_proj.weight"


@pytest.mark.parametrize("layer_prefix", ["mtp_model_layer.layers"])
def test_mapping_registry_includes_mtp_moe_mappings(
    glm5_bridge: GLM5Bridge, layer_prefix: str
) -> None:
    """Each GLM-5 MTP block mirrors the decoder MoE mappings for both layer replicas."""
    mappings = _mapping_by_megatron_param(glm5_bridge)

    router_mapping = mappings[f"mtp.layers.0.{layer_prefix}.1.mlp.router.expert_bias"]
    assert isinstance(router_mapping, AutoMapping)
    assert router_mapping.hf_param == "model.layers.4.mlp.gate.e_score_correction_bias"

    expert_fc1_mapping = mappings[
        f"mtp.layers.0.{layer_prefix}.1.mlp.experts.local_experts.*.linear_fc1.weight"
    ]
    assert isinstance(expert_fc1_mapping, GatedMLPMapping)
    assert expert_fc1_mapping.hf_param == {
        "gate": "model.layers.4.mlp.experts.*.gate_proj.weight",
        "up": "model.layers.4.mlp.experts.*.up_proj.weight",
    }

    expert_fc2_mapping = mappings[
        f"mtp.layers.0.{layer_prefix}.1.mlp.experts.local_experts.*.linear_fc2.weight"
    ]
    assert isinstance(expert_fc2_mapping, AutoMapping)
    assert expert_fc2_mapping.hf_param == "model.layers.4.mlp.experts.*.down_proj.weight"

    registry = glm5_bridge.mapping_registry()
    expert_fc2_lookup = registry.megatron_to_hf_lookup(
        f"mtp.layers.0.{layer_prefix}.1.mlp.experts.local_experts.7.linear_fc2.weight"
    )
    assert expert_fc2_lookup is not None
    assert expert_fc2_lookup.hf_param == "model.layers.4.mlp.experts.7.down_proj.weight"


@pytest.mark.parametrize("layer_prefix", ["mtp_model_layer.layers"])
def test_mapping_registry_includes_mtp_attention_and_dense_mlp_mappings(
    glm5_bridge: GLM5Bridge, layer_prefix: str
) -> None:
    """MTP attention and dense MLP mappings point at the appended HF layer index."""
    mappings = _mapping_by_megatron_param(glm5_bridge)

    qkv_mapping = mappings[f"mtp.layers.0.{layer_prefix}.0.self_attention.linear_qkv.weight"]
    assert isinstance(qkv_mapping, QKVMapping)
    assert qkv_mapping.hf_param == {
        "q": "model.layers.4.self_attn.q_proj.weight",
        "k": "model.layers.4.self_attn.k_proj.weight",
        "v": "model.layers.4.self_attn.v_proj.weight",
    }

    mlp_mapping = mappings[f"mtp.layers.0.{layer_prefix}.1.mlp.linear_fc1.weight"]
    assert isinstance(mlp_mapping, GatedMLPMapping)
    assert mlp_mapping.hf_param == {
        "gate": "model.layers.4.mlp.gate_proj.weight",
        "up": "model.layers.4.mlp.up_proj.weight",
    }


def test_mapping_registry_includes_dsa_indexer_mappings(glm5_bridge: GLM5Bridge) -> None:
    """Every tensor on a full GLM-5.2 DSA indexer maps to its HF peer."""
    mappings = _mapping_by_megatron_param(glm5_bridge)
    registry = glm5_bridge.mapping_registry()

    for megatron_suffix, hf_suffix in _DSA_INDEXER_SUFFIXES.items():
        megatron_param = f"decoder.layers.4.self_attention.core_attention.indexer.{megatron_suffix}"
        mapping = mappings[megatron_param]
        assert isinstance(mapping, AutoMapping)
        assert mapping.hf_param == f"model.layers.2.self_attn.indexer.{hf_suffix}"

        resolved_mapping = registry.megatron_to_hf_lookup(megatron_param.replace("*", "2"))
        assert resolved_mapping is not None
        assert resolved_mapping.hf_param == f"model.layers.2.self_attn.indexer.{hf_suffix}"


@pytest.mark.parametrize("layer_prefix", ["mtp_model_layer.layers"])
def test_mapping_registry_includes_mtp_dsa_indexer_mappings(
    glm5_bridge: GLM5Bridge, layer_prefix: str
) -> None:
    """A full GLM-5.2 MTP layer maps every DSA indexer tensor."""
    mappings = _mapping_by_megatron_param(glm5_bridge)

    for megatron_suffix, hf_suffix in _DSA_INDEXER_SUFFIXES.items():
        megatron_param = (
            f"mtp.layers.0.{layer_prefix}.0.self_attention.core_attention.indexer.{megatron_suffix}"
        )
        mapping = mappings[megatron_param]
        assert isinstance(mapping, AutoMapping)
        assert mapping.hf_param == f"model.layers.4.self_attn.indexer.{hf_suffix}"


def test_mapping_registry_includes_mtp_standalone_weights(glm5_bridge: GLM5Bridge) -> None:
    """GLM-5 MTP-only weights map to the appended HF MTP layer."""
    mappings = _mapping_by_megatron_param(glm5_bridge)

    expected_hf_params = {
        "mtp.layers.0.enorm.weight": "model.layers.4.enorm.weight",
        "mtp.layers.0.hnorm.weight": "model.layers.4.hnorm.weight",
        "mtp.layers.0.eh_proj.weight": "model.layers.4.eh_proj.weight",
        "mtp.layers.0.final_layernorm.weight": "model.layers.4.shared_head.norm.weight",
    }
    for megatron_param, hf_param in expected_hf_params.items():
        mapping = mappings[megatron_param]
        assert isinstance(mapping, AutoMapping)
        assert mapping.hf_param == hf_param


@pytest.mark.parametrize("num_nextn_predict_layers", [0, None])
def test_mapping_registry_omits_mtp_mappings_without_nextn_layers(
    num_nextn_predict_layers: int | None,
) -> None:
    """No MTP mappings are registered when the HF config has no MTP layers."""
    bridge = GLM5Bridge()
    bridge.hf_config = SimpleNamespace(
        num_hidden_layers=4, num_nextn_predict_layers=num_nextn_predict_layers
    )

    assert all(
        not mapping.megatron_param.startswith("mtp.") for mapping in bridge.mapping_registry()
    )


def test_fp8_checkpoint_weight_is_dequantized_with_its_block_scale() -> None:
    """GLM-5 import applies the checkpoint's FP8 inverse scale before BF16 conversion."""
    weight_name = "model.layers.0.self_attn.q_a_proj.weight"
    weight = torch.tensor([[1.0, -2.0], [4.0, -8.0]], dtype=torch.float8_e4m3fn)
    scale_inv = torch.tensor([[0.25]], dtype=torch.float32)

    # The base loader runs the bridge hook, then dequantizes FP8 weights with their inverse scales.
    converted = GLM5Bridge()._load_hf_weights(
        weight_name, {weight_name: weight, weight_name + "_scale_inv": scale_inv}
    )

    assert not quantization_utils.is_fp8_tensor(converted)
    torch.testing.assert_close(
        converted.to(torch.bfloat16),
        weight.to(torch.bfloat16) * scale_inv.to(torch.bfloat16),
        rtol=0,
        atol=0,
    )


def test_compound_fp8_checkpoint_weights_use_their_own_scales() -> None:
    """Compound mappings dequantize each source tensor with its matching scale."""
    names = {"gate": "gate.weight", "up": "up.weight"}
    state_dict = {
        "gate.weight": torch.tensor([[2.0]], dtype=torch.float8_e4m3fn),
        "gate.weight_scale_inv": torch.tensor([[0.5]], dtype=torch.float32),
        "up.weight": torch.tensor([[4.0]], dtype=torch.float8_e4m3fn),
        "up.weight_scale_inv": torch.tensor([[0.25]], dtype=torch.float32),
    }

    converted = GLM5Bridge()._load_hf_weights(names, state_dict)

    for key in ("gate", "up"):
        assert not quantization_utils.is_fp8_tensor(converted[key])
        torch.testing.assert_close(
            converted[key].to(torch.bfloat16), torch.tensor([[1.0]], dtype=torch.bfloat16)
        )


def test_fp8_source_export_does_not_expect_inverse_scales() -> None:
    """Export writes the dequantized BF16 weights, so strict saving ignores the source's inverse scales."""
    assert GLM5Bridge.DEQUANTIZED_SOURCE_KEY_SUFFIXES == ("_scale_inv",)


@pytest.mark.parametrize(
    "weight_name",
    [
        "model.layers.0.self_attn.indexer.wq_b.weight",
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.1.mlp.experts.0.down_proj.weight",
    ],
)
def test_glm53_fp8_import_uses_separate_128_by_128_block_scales(weight_name: str) -> None:
    """Exercise multiple published-format blocks, including a partial final block."""
    weight = torch.ones((192, 256), dtype=torch.float32).to(torch.float8_e4m3fn)
    scales = torch.tensor([[0.25, 0.5], [1.0, 2.0]], dtype=torch.float32)
    bridge = GLM5Bridge()
    # The published GLM-5.3 FP8 config declares its 128x128 blocks.
    bridge.hf_config = SimpleNamespace(
        quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]}
    )
    converted = bridge._load_hf_weights(
        weight_name, {weight_name: weight, weight_name + "_scale_inv": scales}
    ).to(torch.bfloat16)
    expected = torch.empty((192, 256), dtype=torch.bfloat16)
    expected[:128, :128] = 0.25
    expected[:128, 128:] = 0.5
    expected[128:, :128] = 1.0
    expected[128:, 128:] = 2.0
    torch.testing.assert_close(converted, expected, rtol=0, atol=0)


def _glm5_hf_config(**overrides: object) -> GlmMoeDsaConfig:
    """Return GLM-5.2's architecture; ``overrides`` select GLM-5.1 or a shorter decoder."""
    values = dict(
        architectures=["GlmMoeDsaForCausalLM"],
        num_hidden_layers=78,
        first_k_dense_replace=3,
        hidden_size=6144,
        intermediate_size=12288,
        moe_intermediate_size=2048,
        num_attention_heads=64,
        num_key_value_heads=64,
        n_routed_experts=256,
        n_shared_experts=1,
        num_experts_per_tok=8,
        q_lora_rank=2048,
        kv_lora_rank=512,
        qk_head_dim=256,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        index_head_dim=128,
        index_n_heads=32,
        index_topk=2048,
        index_topk_freq=4,
        index_skip_topk_offset=3,
        indexer_rope_interleave=True,
        rope_parameters={"rope_theta": 8_000_000, "rope_type": "default"},
        vocab_size=154880,
        max_position_embeddings=1048576,
        rms_norm_eps=1e-5,
        num_nextn_predict_layers=1,
        torch_dtype="bfloat16",
    )
    values.update(overrides)
    return GlmMoeDsaConfig(**values)


_GLM51_OVERRIDES = dict(
    index_topk_freq=1,
    index_skip_topk_offset=0,
    rope_parameters={"rope_theta": 1_000_000, "rope_type": "default"},
    max_position_embeddings=202752,
)


def _glm52_pattern_split_at_a_dsa_reuse_layer() -> str:
    """Return GLM-5.2's pattern with one pipeline boundary before a layer that reuses DSA top-k indices."""
    main = "D-" * 3 + "DE" * 75
    reuse_layer = next(layer for layer in range(1, 78) if is_dsa_skip_topk_layer(layer + 1, 3, 4))
    return main[: 2 * reuse_layer] + "|" + main[2 * reuse_layer :]


class TestGLM5BridgeModelConfig:
    def test_conversion_uses_builder_config(self) -> None:
        assert GLM5Bridge.MODEL_CONFIG_CLASS is GLM5ModelConfig
        assert GLM5ModelConfig.transformer_config_class is MLATransformerConfig

    def test_model_config_keeps_rope_on_the_mla_transformer(self) -> None:
        """MLA attention applies RoPE from the nested config, which must carry GLM's base."""
        model_config = GLM5Bridge().hf_config_to_model_config(_glm5_hf_config())

        assert model_config.transformer.rotary_base == 8_000_000
        assert model_config.position_embedding_type == "rope"
        assert model_config.rotary_scaling_factor == 1.0
        assert model_config.mscale == model_config.mscale_all_dim == 1.0

    @pytest.mark.parametrize(
        ("overrides", "pp4_stage_blocks"),
        [({}, [18, 20, 20, 20]), (_GLM51_OVERRIDES, [20, 20, 20, 18])],
        ids=["glm52", "glm51"],
    )
    @pytest.mark.parametrize(
        "topology",
        [{}, {"tensor_model_parallel_size": 2}, {"pipeline_model_parallel_size": 4}],
        ids=["pp1", "tp2", "pp4"],
    )
    def test_model_config_finalizes_for_each_topology(
        self, overrides, pp4_stage_blocks, topology
    ) -> None:
        """Finalization places DSA-aligned stage boundaries and leaves the exported HF config unchanged."""
        model_config = GLM5Bridge().hf_config_to_model_config(_glm5_hf_config(**overrides))
        exported = GLM5Bridge.megatron_to_hf_config(model_config)
        for name, value in topology.items():
            if not hasattr(model_config, name):
                raise ValueError(f"GLM5ModelConfig has no field {name!r}.")
            setattr(model_config, name, value)

        model_config.finalize()

        segments = model_config.hybrid_layer_pattern.split("|")
        expected_blocks = pp4_stage_blocks if "pipeline_model_parallel_size" in topology else [78]
        assert [len(segment) // 2 for segment in segments] == expected_blocks
        assert "".join(segments) == "D-" * 3 + "DE" * 75
        assert model_config.num_layers == 156
        assert model_config.moe_layer_freq == [0, 0] * 3 + [0, 1] * 75
        assert model_config.mtp_hybrid_override_pattern is None
        assert model_config.sequence_parallel is ("tensor_model_parallel_size" in topology)
        assert GLM5Bridge.megatron_to_hf_config(model_config) == exported

    def test_finalize_rejects_vpp(self) -> None:
        model_config = GLM5Bridge().hf_config_to_model_config(_glm5_hf_config())
        model_config.pipeline_model_parallel_size = 2
        model_config.virtual_pipeline_model_parallel_size = 2

        with pytest.raises(ValueError, match="non-VPP execution only"):
            model_config.finalize()

    def test_validate_accepts_an_unsplit_pattern_without_changing_the_config(self) -> None:
        """finalize() places the pipeline boundaries, so validate() checks the pattern it will set."""
        model_config = GLM5Bridge().hf_config_to_model_config(_glm5_hf_config())
        model_config.pipeline_model_parallel_size = 4
        model_config.tensor_model_parallel_size = 2
        serialized = model_config.as_dict()

        model_config.validate()

        assert model_config.as_dict() == serialized
        model_config.finalize()
        assert model_config.hybrid_layer_pattern.split("/")[0].count("|") == 3
        assert model_config.sequence_parallel is True

    @pytest.mark.parametrize(
        ("settings", "message"),
        [
            (
                {"pipeline_model_parallel_size": 2, "virtual_pipeline_model_parallel_size": 2},
                "non-VPP execution only",
            ),
            (
                {
                    "pipeline_model_parallel_size": 2,
                    "pipeline_model_parallel_layout": [
                        ["embedding"] + ["decoder"] * 39,
                        ["decoder"] * 39 + ["loss"],
                    ],
                },
                "pipe separators",
            ),
            (
                {"pipeline_model_parallel_size": 40},
                r"PP=40 exceeds the \d+ DSA top-k sharing groups",
            ),
            (
                {
                    "pipeline_model_parallel_size": 2,
                    "hybrid_layer_pattern": _glm52_pattern_split_at_a_dsa_reuse_layer(),
                },
                "starts on a DSA reuse layer",
            ),
            (
                {"recompute_granularity": "selective", "recompute_modules": ["core_attn"]},
                "core_attn recompute",
            ),
            # Megatron Core recomputes core_attn when selective recompute names no modules.
            (
                {"recompute_granularity": "selective", "recompute_modules": None},
                "core_attn recompute",
            ),
            ({"fp8": "hybrid"}, "requires BF16/FP32"),
        ],
        ids=[
            "vpp",
            "gpt-layout",
            "too-many-stages",
            "reuse-boundary",
            "core-attn-recompute",
            "default-selective-recompute",
            "fp8",
        ],
    )
    def test_validation_rejects_unsupported_settings(self, settings, message) -> None:
        model_config = GLM5Bridge().hf_config_to_model_config(_glm5_hf_config())
        for name, value in settings.items():
            if not hasattr(model_config, name):
                raise ValueError(f"GLM5ModelConfig has no field {name!r}.")
            setattr(model_config, name, value)
        derived = (
            "hybrid_layer_pattern",
            "num_layers",
            "moe_layer_freq",
            "mtp_hybrid_override_pattern",
        )
        before = {name: getattr(model_config, name) for name in derived}

        with pytest.raises(ValueError, match=message):
            validate_glm_hybrid_pattern(model_config)
        assert {name: getattr(model_config, name) for name in derived} == before
        with pytest.raises(ValueError, match=message):
            model_config.validate()
        with pytest.raises(ValueError, match=message):
            model_config.finalize()

    @pytest.mark.parametrize("modules", [[], ["moe_act"]], ids=["no-modules", "moe-act"])
    def test_selective_recompute_outside_core_attn_is_accepted(self, modules) -> None:
        model_config = GLM5Bridge().hf_config_to_model_config(_glm5_hf_config())
        model_config.recompute_granularity = "selective"
        model_config.recompute_modules = modules

        validate_glm_hybrid_pattern(model_config)
        model_config.finalize()

        assert model_config.recompute_modules == modules

    def test_builder_uses_the_glm_hybrid_stack(self) -> None:
        model_config = GLM5Bridge().hf_config_to_model_config(
            _glm5_hf_config(num_hidden_layers=4, first_k_dense_replace=1)
        )
        model_config.finalize()

        assert model_config.get_builder_cls() is GLM5ModelBuilder
        assert GLM5ModelBuilder(model_config)._resolve_hybrid_stack_spec().module is GLMHybridStack

    def test_serialized_targets(self) -> None:
        data = GLM5Bridge().hf_config_to_model_config(_glm5_hf_config()).as_dict()

        assert data["_target_"] == "megatron.bridge.models.glm.glm5.glm5_config.GLM5ModelConfig"
        assert data["_builder_"] == "megatron.bridge.models.glm.glm5.glm5_builder.GLM5ModelBuilder"
        assert (
            data["transformer"]["_target_"]
            == "megatron.bridge.models.common.transformer_config.MLATransformerConfig"
        )

    def test_megatron_bridge_run_config_loads(self, tmp_path) -> None:
        """Megatron Bridge checkpoints name ``glm5_config.GLM5ModelBuilder``, which still resolves."""
        from megatron.training.config import (
            CheckpointConfig,
            InferenceConfigContainer,
            InferenceSetupConfig,
        )

        model_config = GLM5Bridge().hf_config_to_model_config(_glm5_hf_config())
        model_config.pipeline_model_parallel_size = 4
        model_config.finalize()
        run_config_path = checkpoint_module.get_checkpoint_run_config_filename(str(tmp_path))
        InferenceConfigContainer(
            model=model_config,
            inference=InferenceSetupConfig(),
            checkpoint=CheckpointConfig(save=str(tmp_path), save_optim=False, save_rng=False),
        ).to_yaml(run_config_path)
        run_config = Path(run_config_path).read_text()
        builder = "megatron.bridge.models.glm.glm5.glm5_builder.GLM5ModelBuilder"
        assert run_config.count(builder) == 1
        Path(run_config_path).write_text(
            run_config.replace(
                builder, "megatron.bridge.models.glm.glm5.glm5_config.GLM5ModelBuilder"
            )
        )

        # The loader expects a torch_dist checkpoint; this test only exercises its config path.
        with patch.object(
            checkpoint_module.dist_checkpointing,
            "check_is_distributed_checkpoint",
            return_value=True,
        ):
            loaded, _ = checkpoint_module.load_model_config(str(tmp_path))

        assert isinstance(loaded, GLM5ModelConfig)
        assert loaded.get_builder_cls() is GLM5ModelBuilder
        assert loaded.hybrid_layer_pattern == model_config.hybrid_layer_pattern
        assert (loaded.dsa_indexer_topk_freq, loaded.dsa_indexer_skip_topk_offset) == (4, 3)
        assert loaded.transformer.rotary_base == 8_000_000

    def test_model_config_round_trips(self) -> None:
        model_config = GLM5Bridge().hf_config_to_model_config(_glm5_hf_config())
        model_config.pipeline_model_parallel_size = 4
        model_config.finalize()

        restored = ModelConfig.from_dict(model_config.as_dict())

        assert isinstance(restored, GLM5ModelConfig)
        assert restored.get_builder_cls() is GLM5ModelBuilder
        assert restored.hybrid_layer_pattern == model_config.hybrid_layer_pattern
        assert restored.transformer.rotary_base == 8_000_000
        assert restored.dsa_indexer_topk_freq == 4
        restored.finalize()
        assert restored.hybrid_layer_pattern == model_config.hybrid_layer_pattern


def test_model_config_follows_hf_mlp_layer_types() -> None:
    """Transformers builds each layer from ``mlp_layer_types``; it wins over ``first_k_dense_replace``."""
    hf_config = _glm5_hf_config(
        num_hidden_layers=4,
        first_k_dense_replace=3,
        mlp_layer_types=["dense", "sparse", "dense", "sparse"],
    )

    model_config = GLM5Bridge().hf_config_to_model_config(hf_config)

    assert model_config.hybrid_layer_pattern == "D-DED-DE"
    assert model_config.moe_layer_freq == [0, 0, 0, 1, 0, 0, 0, 1]


def test_model_config_slices_hf_mlp_layer_types_longer_than_num_hidden_layers() -> None:
    """``AutoConfig.from_pretrained(repo, num_hidden_layers=4)`` keeps the full-depth list; transformers reads its head."""
    # The config validates the list against num_hidden_layers at construction; from_pretrained
    # applies the num_hidden_layers override afterwards, so set it after building the full depth.
    hf_config = _glm5_hf_config(num_hidden_layers=6, mlp_layer_types=["dense"] + ["sparse"] * 5)
    hf_config.num_hidden_layers = 4

    model_config = GLM5Bridge().hf_config_to_model_config(hf_config)

    assert model_config.hybrid_layer_pattern == "D-DEDEDE"


def test_model_config_derives_dsa_schedule_from_indexer_types() -> None:
    """The scalars are absent from GLM-5.1-style references, so a re-import must read ``indexer_types``."""
    types = [
        "shared" if is_dsa_skip_topk_layer(layer_number, 3, 4) else "full"
        for layer_number in range(1, 9)
    ]
    hf_config = _glm5_hf_config(
        num_hidden_layers=8, index_topk_freq=1, index_skip_topk_offset=0, indexer_types=types
    )

    model_config = GLM5Bridge().hf_config_to_model_config(hf_config)

    assert [
        (
            "shared"
            if is_dsa_skip_topk_layer(
                layer_number,
                model_config.dsa_indexer_skip_topk_offset,
                model_config.dsa_indexer_topk_freq,
            )
            else "full"
        )
        for layer_number in range(1, 9)
    ] == types


def test_model_config_keeps_dsa_scalars_that_match_indexer_types() -> None:
    types = [
        "shared" if is_dsa_skip_topk_layer(layer_number, 3, 4) else "full"
        for layer_number in range(1, 9)
    ]
    hf_config = _glm5_hf_config(num_hidden_layers=8, indexer_types=types)

    model_config = GLM5Bridge().hf_config_to_model_config(hf_config)

    assert (model_config.dsa_indexer_topk_freq, model_config.dsa_indexer_skip_topk_offset) == (4, 3)


def test_model_config_rejects_indexer_types_that_are_not_a_periodic_schedule() -> None:
    hf_config = _glm5_hf_config(
        num_hidden_layers=4,
        indexer_types=["full", "shared", "full", "full"],
        index_topk_freq=1,
        index_skip_topk_offset=0,
    )
    with pytest.raises(ValueError, match="not a periodic top-k schedule"):
        GLM5Bridge().hf_config_to_model_config(hf_config)


@pytest.mark.parametrize(
    ("mlp_layer_types", "message"),
    [
        (["dense", "sparse", "sparse"], "3 entries but num_hidden_layers is 4"),
        (["dense", "sparse", "moe", "sparse"], "Unsupported GLM-5 mlp_layer_types"),
    ],
)
def test_model_config_rejects_invalid_hf_mlp_layer_types(
    mlp_layer_types: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _model_config_from_hf_config(num_hidden_layers=4, mlp_layer_types=mlp_layer_types)


def test_model_config_defaults_to_interleaved_indexer_rope() -> None:
    """Transformers' GLM-5 indexer always applies interleaved RoPE, so a config may omit the field."""
    hf_config = _glm5_hf_config(num_hidden_layers=4, first_k_dense_replace=1)
    del hf_config.indexer_rope_interleave
    assert not hasattr(hf_config, "indexer_rope_interleave")

    model_config = AutoBridge.from_hf_config(hf_config).get_model_config()

    assert model_config.dsa_indexer_rope_interleaved is True


def _export_against_reference(
    model_hf_config: GlmMoeDsaConfig, reference: GlmMoeDsaConfig
) -> GlmMoeDsaConfig:
    from megatron.bridge.conversion.utils import conform_config_to_reference

    model_config = GLM5Bridge().hf_config_to_model_config(model_hf_config)
    mapped_config = GLM5Bridge.megatron_to_hf_config(model_config)
    return GlmMoeDsaConfig(**conform_config_to_reference(mapped_config, reference.to_dict()))


@pytest.mark.parametrize(
    "model_overrides",
    [
        dict(num_hidden_layers=4, first_k_dense_replace=1),
        dict(
            num_hidden_layers=6,
            mlp_layer_types=["dense", "sparse", "dense", "sparse", "sparse", "sparse"],
        ),
        dict(
            num_hidden_layers=5,
            first_k_dense_replace=2,
            index_topk_freq=2,
            index_skip_topk_offset=1,
        ),
    ],
)
def test_megatron_config_export_writes_per_layer_types_for_a_smaller_model(
    model_overrides: dict,
) -> None:
    """The per-layer lists describe the exported model, not the deeper GLM-5.2 reference checkpoint."""
    model_hf_config = _glm5_hf_config(**model_overrides)

    exported = _export_against_reference(model_hf_config, _glm5_hf_config())

    assert exported.num_hidden_layers == model_hf_config.num_hidden_layers
    assert exported.mlp_layer_types == model_hf_config.mlp_layer_types
    assert exported.indexer_types == model_hf_config.indexer_types
    assert exported.layer_types == model_hf_config.layer_types
    round_trip = GLM5Bridge().hf_config_to_model_config(exported)
    assert (
        round_trip.hybrid_layer_pattern
        == GLM5Bridge().hf_config_to_model_config(model_hf_config).hybrid_layer_pattern
    )


def test_megatron_config_export_of_the_glm52_eight_layer_proxy_loads() -> None:
    """The GLM-5.2 proxy recipe keeps GLM-5.2's widths with 8 of its 78 layers, split over two pipeline stages."""
    from megatron.bridge.conversion.utils import conform_config_to_reference

    reference = _glm5_hf_config()
    model_config = GLM5Bridge().hf_config_to_model_config(reference)
    model_config.hybrid_layer_pattern = split_glm_pattern(
        glm_hybrid_pattern(num_layers=8, first_k_dense_replace=3), [6, 2]
    )

    mapped_config = GLM5Bridge.megatron_to_hf_config(model_config)
    exported = GlmMoeDsaConfig(**conform_config_to_reference(mapped_config, reference.to_dict()))

    assert exported.num_hidden_layers == 8
    assert exported.mlp_layer_types == ["dense"] * 3 + ["sparse"] * 5
    assert exported.indexer_types == reference.indexer_types[:8]
    assert exported.layer_types == ["indexed_attention"] * 8


def test_glm52_eight_layer_proxy_exported_against_glm51_reimports_with_its_schedule() -> None:
    """The scalars are dropped against a GLM-5.1 reference, so the schedule has to survive in ``indexer_types``."""
    reference = _glm5_hf_config(**_GLM51_OVERRIDES)
    model_config = GLM5Bridge().hf_config_to_model_config(_glm5_hf_config())
    model_config.hybrid_layer_pattern = split_glm_pattern(
        glm_hybrid_pattern(num_layers=8, first_k_dense_replace=3), [6, 2]
    )
    from megatron.bridge.conversion.utils import conform_config_to_reference

    exported = GlmMoeDsaConfig(
        **conform_config_to_reference(
            GLM5Bridge.megatron_to_hf_config(model_config), reference.to_dict()
        )
    )

    round_trip = GLM5Bridge().hf_config_to_model_config(exported)

    assert [
        (
            "shared"
            if is_dsa_skip_topk_layer(
                layer_number,
                round_trip.dsa_indexer_skip_topk_offset,
                round_trip.dsa_indexer_topk_freq,
            )
            else "full"
        )
        for layer_number in range(1, 9)
    ] == list(exported.indexer_types)
    assert [i for i, t in enumerate(exported.indexer_types) if t == "full"] == [0, 1, 2, 6]


@pytest.mark.parametrize("overrides", [{}, _GLM51_OVERRIDES], ids=["glm-5.2", "glm-5.1"])
def test_megatron_config_export_keeps_released_per_layer_types(overrides: dict) -> None:
    reference = _glm5_hf_config(**overrides)

    exported = _export_against_reference(reference, reference)

    assert exported.first_k_dense_replace == 3
    assert exported.mlp_layer_types == reference.mlp_layer_types
    assert exported.indexer_types == reference.indexer_types
    assert exported.layer_types == reference.layer_types


def test_megatron_config_export_writes_the_model_indexer_settings() -> None:
    """The indexer shapes come from the model, not from a reference checkpoint with other settings."""
    model_hf_config = _glm5_hf_config(
        num_hidden_layers=4,
        first_k_dense_replace=1,
        index_head_dim=64,
        index_n_heads=16,
        index_topk=512,
        indexer_rope_interleave=False,
    )

    exported = _export_against_reference(model_hf_config, _glm5_hf_config())

    assert (exported.index_head_dim, exported.index_n_heads, exported.index_topk) == (64, 16, 512)
    assert exported.indexer_rope_interleave is False


@pytest.mark.parametrize("mhc_enabled", [False, True], ids=["single-stream", "mhc"])
def test_mtp_layer_leaves_the_mhc_stream_reduction_to_the_mtp_block(
    monkeypatch, mhc_enabled
) -> None:
    """As in Megatron Core, the MTP layer post-processes its output only without mHC residual streams."""
    from megatron.bridge.models.glm.glm5.modeling import hybrid_stack
    from megatron.core.transformer.layer_interface import AuxInputs

    stack_output = torch.full((3, 1, 8), 2.0)
    monkeypatch.setattr(
        hybrid_stack,
        "_forward_glm_stack",
        lambda stack, hidden_states, mask, **kwargs: stack_output,
    )
    postprocessed = []
    # Only the attributes the GLM override reads; the projection and the stack are stand-ins.
    layer = object.__new__(hybrid_stack.GLMHybridMTPLayer)
    torch.nn.Module.__init__(layer)
    layer.config = SimpleNamespace(sequence_parallel=False, recompute_granularity=None)
    layer.mhc_enabled = mhc_enabled
    layer.mtp_model_layer = object()
    layer._concat_embeddings = lambda hidden_states, decoder_input: hidden_states
    layer._postprocess = (
        lambda hidden_states: postprocessed.append(hidden_states) or hidden_states[..., :2]
    )

    output = layer(torch.zeros(3, 1, 8), torch.zeros(3, 1, 8), AuxInputs())

    if mhc_enabled:
        assert postprocessed == []
        assert output is stack_output
    else:
        assert len(postprocessed) == 1 and postprocessed[0] is stack_output
        assert output.shape == (3, 1, 2)
