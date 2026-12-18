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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/tests/unit_tests/models/nemotron_omni/test_nemotron_omni_conversion.py
# Source license: Apache-2.0.

"""Unit tests for the Nemotron Omni bridges: config mapping, weight mappings and export."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import PretrainedConfig

from megatron.bridge.conversion import checkpoint as checkpoint_module
from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import (
    HFSourcedWeightTuple,
    HFWeightTuple,
    MegatronModelBridge,
    get_model_bridge,
)
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource, StateDict
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_bridge import (
    Nemotron35SuperVLBridge,
)
from megatron.bridge.models.nemotron.nemotron_omni import nemotron_omni_bridge as bridge_module
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_bridge import (
    NemotronOmniBridge,
    NemotronSuperOmniBridge,
    _LegacyNemotronOmniBridge,
)
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_builder import (
    NemotronOmniModelBuilder,
)
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_config import (
    NemotronOmniModelConfig,
)
from megatron.core.activations import squared_relu


class _DictConfig(SimpleNamespace):
    def to_dict(self):
        return vars(self).copy()


def _mapping_names(registry: MegatronMappingRegistry) -> list[str]:
    names = []
    for mapping in registry.mappings:
        megatron_param = getattr(mapping, "megatron_param", None)
        if megatron_param is not None:
            names.append(str(megatron_param))
        hf_param = getattr(mapping, "hf_param", None)
        if isinstance(hf_param, dict):
            names.extend(str(v) for v in hf_param.values())
        elif hf_param is not None:
            names.append(str(hf_param))
    return names


def _mock_omni_hf_config():
    llm_config = _DictConfig(
        torch_dtype="bfloat16",
        hidden_act="silu",
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        initializer_range=0.02,
        layer_norm_epsilon=1e-6,
        vocab_size=131072,
        max_position_embeddings=4096,
        hybrid_override_pattern="MEME",
        mamba_head_dim=64,
        mamba_num_heads=4,
        n_groups=2,
        ssm_state_size=16,
        residual_in_fp32=False,
        moe_intermediate_size=384,
        moe_latent_size=128,
        moe_shared_expert_intermediate_size=768,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.5,
        rope_theta=10000.0,
    )
    sound_config = _DictConfig(
        model_type="parakeet",
        hidden_size=128,
        projection_hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=512,
        subsampling_factor=8,
        num_mel_bins=128,
        conv_kernel_size=9,
        convolution_bias=False,
    )
    vision_config = _DictConfig(separate_video_embedder=True, video_temporal_patch_size=2)
    return _DictConfig(
        architectures=["NemotronH_Nano_Omni_Reasoning_V3"],
        auto_map={"AutoModelForCausalLM": "modeling.NemotronH_Nano_Omni_Reasoning_V3"},
        llm_config=llm_config,
        sound_config=sound_config,
        vision_config=vision_config,
        projector_hidden_size=1024,
        img_context_token_id=18,
        sound_context_token_id=27,
    )


def _mock_legacy_v2_omni_hf_config():
    """Represent Nano Omni weights exported before the V3 architecture name."""

    hf_config = _mock_omni_hf_config()
    hf_config.architectures = ["NemotronH_Nano_VL_V2"]
    hf_config.model_type = "NemotronH_Nano_VL_V2"
    del hf_config.sound_config
    del hf_config.sound_context_token_id
    hf_config.vision_config.args = {"register_multiple": 10}
    return hf_config


def _mock_dense_legacy_v2_hf_config():
    hf_config = _mock_legacy_v2_omni_hf_config()
    del hf_config.llm_config.n_routed_experts
    return hf_config


def _without_sound():
    hf_config = _mock_omni_hf_config()
    del hf_config.sound_config
    return hf_config


def _model_config(**overrides) -> NemotronOmniModelConfig:
    model_config = NemotronOmniBridge().hf_config_to_model_config(_mock_omni_hf_config())
    for name, value in overrides.items():
        if not hasattr(model_config, name):
            raise ValueError(f"NemotronOmniModelConfig has no field {name!r}.")
        setattr(model_config, name, value)
    return model_config


@pytest.mark.parametrize(
    "model_type, trust_remote_code, needs_alias",
    [
        ("NemotronH_Nano_Omni_Reasoning_V3", True, True),
        ("NemotronH_Nano_Omni_Reasoning_V3", False, False),
        ("llama", True, False),
    ],
)
def test_omni_remote_kernel_decorator(tmp_path, model_type, trust_remote_code, needs_alias):
    config = SimpleNamespace(model_type=model_type)
    integrations = SimpleNamespace(use_kernel_forward_from_hub=Mock())
    with (
        patch("transformers.AutoConfig.from_pretrained", return_value=config),
        patch("transformers.integrations", integrations),
    ):
        model = PreTrainedCausalLM.from_pretrained(tmp_path, trust_remote_code=trust_remote_code)
        assert model.config is config
        if needs_alias:
            assert integrations.use_kernel_func_from_hub is integrations.use_kernel_forward_from_hub
        else:
            assert not hasattr(integrations, "use_kernel_func_from_hub")


@pytest.mark.parametrize("supply_config", [False, True])
def test_omni_model_before_config(tmp_path, supply_config):
    integrations = SimpleNamespace(use_kernel_forward_from_hub=Mock())
    config = SimpleNamespace(model_type="NemotronH_Nano_Omni_Reasoning_V3")
    kwargs = {"config": config} if supply_config else {}

    def load_model(path, **model_kwargs):
        assert integrations.use_kernel_func_from_hub is integrations.use_kernel_forward_from_hub
        assert model_kwargs == {"trust_remote_code": True, **kwargs}
        return Mock()

    model = PreTrainedCausalLM.from_pretrained(tmp_path, trust_remote_code=True, **kwargs)
    with (
        patch("transformers.integrations", integrations),
        patch("transformers.AutoModelForCausalLM.from_pretrained", side_effect=load_model),
    ):
        assert model.model is not None


def test_omni_preserves_existing_kernel_decorator(tmp_path):
    config = SimpleNamespace(model_type="NemotronH_Nano_Omni_Reasoning_V3")
    original = Mock()
    integrations = SimpleNamespace(use_kernel_func_from_hub=original)
    with (
        patch("transformers.AutoConfig.from_pretrained", return_value=config),
        patch("transformers.integrations", integrations),
    ):
        model = PreTrainedCausalLM.from_pretrained(tmp_path, trust_remote_code=True)
        assert model.config is config
        assert integrations.use_kernel_func_from_hub is original


def test_public_nemotron_omni_architectures_are_registered():
    hf_config = _mock_omni_hf_config()

    assert AutoBridge.supports(hf_config)
    assert (
        type(get_model_bridge("NemotronH_Nano_Omni_Reasoning_V3", hf_config=hf_config))
        is NemotronOmniBridge
    )

    hf_config.architectures = ["NemotronH_Super_Omni_Reasoning_V3"]
    assert AutoBridge.supports(hf_config)
    assert (
        type(get_model_bridge("NemotronH_Super_Omni_Reasoning_V3", hf_config=hf_config))
        is NemotronSuperOmniBridge
    )


def test_registered_omni_bridges_build_from_the_model_config():
    for architecture, make_config in (
        ("NemotronH_Nano_Omni_Reasoning_V3", _mock_omni_hf_config),
        ("NemotronH_Super_Omni_Reasoning_V3", _mock_omni_hf_config),
        ("NemotronH_Nano_VL_V2", _mock_legacy_v2_omni_hf_config),
    ):
        bridge = get_model_bridge(architecture, hf_config=make_config())
        assert type(bridge).MODEL_CONFIG_CLASS is NemotronOmniModelConfig
        model_config = bridge.hf_config_to_model_config(make_config())
        assert type(model_config) is NemotronOmniModelConfig
        assert model_config.get_builder_cls() is NemotronOmniModelBuilder


def test_super_vl_registration_is_unchanged():
    bridge = get_model_bridge("NemotronH_Omni_Reasoning_V3")

    assert type(bridge) is Nemotron35SuperVLBridge
    assert not isinstance(bridge, NemotronOmniBridge)


def test_bridges_record_their_hf_architecture_and_model_type():
    assert NemotronOmniBridge.SOURCE_NAME == "NemotronH_Nano_Omni_Reasoning_V3"
    assert NemotronOmniBridge.MODEL_TYPE == "NemotronH_Nano_Omni_Reasoning_V3"
    assert NemotronSuperOmniBridge.SOURCE_NAME == "NemotronH_Super_Omni_Reasoning_V3"
    assert NemotronSuperOmniBridge.MODEL_TYPE == "NemotronH_Super_Omni_Reasoning_V3"
    assert _LegacyNemotronOmniBridge.SOURCE_NAME == "NemotronH_Nano_VL_V2"
    assert _LegacyNemotronOmniBridge.MODEL_TYPE == "nemotron_vl"


def test_nemotron_omni_model_config_maps_public_config_fields():
    bridge = NemotronOmniBridge()
    model_config = bridge.hf_config_to_model_config(_mock_omni_hf_config())

    assert type(model_config) is NemotronOmniModelConfig
    assert model_config.hybrid_layer_pattern == "MEME"
    assert model_config.position_embedding_type == "none"
    assert model_config.activation_func is squared_relu
    assert model_config.hidden_size == 256
    assert model_config.ffn_hidden_size == 512
    assert model_config.num_attention_heads == 8
    assert model_config.num_query_groups == 2
    assert model_config.kv_channels == 32
    assert model_config.layernorm_epsilon == 1e-6
    assert model_config.num_moe_experts == 8
    assert model_config.moe_router_topk == 2
    assert model_config.moe_ffn_hidden_size == 384
    assert model_config.moe_shared_expert_intermediate_size == 768
    assert model_config.moe_latent_size == 128
    assert model_config.attention_softmax_in_fp32 is True
    assert model_config.vision_proj_ffn_hidden_size == 1024
    assert model_config.image_token_index == 18
    assert model_config.use_vision_backbone_fp8_arch is False
    assert model_config.vision_class_token_len == 10
    assert model_config.dynamic_resolution is True
    assert model_config.radio_interpolate_only_cpe is False
    assert model_config.has_sound is True
    assert model_config.sound_model_type == "parakeet"
    assert model_config.sound_context_token_id == 27
    assert model_config.sound_hidden_size == 128
    assert model_config.sound_projection_hidden_size == 256
    assert model_config.sound_config["num_mel_bins"] == 128
    assert model_config.separate_video_embedder is True
    assert model_config.temporal_patch_dim == 2
    assert model_config.temporal_ckpt_compat is True
    assert model_config.vision_final_layernorm is False


def test_nemotron_omni_model_config_omits_sound_when_config_is_absent():
    model_config = NemotronOmniBridge().hf_config_to_model_config(_without_sound())

    assert model_config.has_sound is False
    assert model_config.sound_config is None
    assert model_config.sound_context_token_id == 0


def test_sound_free_view_leaves_the_source_config_unchanged():
    hf_config = _mock_omni_hf_config()
    sound_config = hf_config.sound_config

    NemotronOmniBridge().hf_config_to_model_config(hf_config)

    assert hf_config.sound_config is sound_config


def test_nemotron_omni_model_config_keeps_the_provider_defaults_hf_does_not_set():
    model_config = _model_config()

    assert model_config.normalization == "RMSNorm"
    assert model_config.add_bias_linear is False
    assert model_config.moe_router_score_function == "sigmoid"
    assert model_config.moe_router_enable_expert_bias is True
    assert model_config.moe_router_load_balancing_type == "seq_aux_loss"
    assert model_config.moe_router_dtype == "fp32"
    assert model_config.moe_token_dispatcher_type == "alltoall"
    assert model_config.is_hybrid_model is True


def test_legacy_v2_moe_checkpoint_routes_to_nemotron_omni():
    hf_config = _mock_legacy_v2_omni_hf_config()

    bridge = get_model_bridge("NemotronH_Nano_VL_V2", hf_config=hf_config)
    model_config = bridge.hf_config_to_model_config(hf_config)
    registry = bridge.mapping_registry()

    assert isinstance(bridge, NemotronOmniBridge)
    assert type(model_config) is NemotronOmniModelConfig
    assert model_config.image_token_index == 18
    assert model_config.has_sound is False
    assert model_config.separate_video_embedder is True
    assert model_config.temporal_patch_dim == 2
    assert model_config.temporal_ckpt_compat is True
    video_mapping = registry.hf_to_megatron_lookup(
        "vision_model.radio_model.model.patch_generator.video_embedder.weight"
    )
    assert video_mapping.megatron_param == "vision_model.video_embedder.weight"
    assert all(
        not mapping.megatron_param.startswith("llava_model.") for mapping in registry.mappings
    )


def test_dense_legacy_v2_checkpoint_is_rejected():
    hf_config = _mock_dense_legacy_v2_hf_config()
    bridge = get_model_bridge("NemotronH_Nano_VL_V2", hf_config=hf_config)

    with pytest.raises(ValueError, match="Dense Nemotron Nano v2 VL checkpoints are not supported"):
        bridge.hf_config_to_model_config(hf_config)
    with pytest.raises(ValueError, match="Dense Nemotron Nano v2 VL checkpoints are not supported"):
        bridge.mapping_registry()


def test_legacy_v2_bridge_requires_a_config_for_its_mappings():
    with pytest.raises(ValueError, match="Dense Nemotron Nano v2 VL checkpoints are not supported"):
        _LegacyNemotronOmniBridge().mapping_registry()


def test_nemotron_omni_maps_super_omni_mtp_config():
    hf_config = _mock_omni_hf_config()
    hf_config.architectures = ["NemotronH_Super_Omni_Reasoning_V3"]
    hf_config.llm_config.mtp_hybrid_override_pattern = "*E"
    hf_config.llm_config.num_nextn_predict_layers = 1

    bridge = get_model_bridge("NemotronH_Super_Omni_Reasoning_V3", hf_config=hf_config)
    model_config = bridge.hf_config_to_model_config(hf_config)

    assert isinstance(bridge, NemotronOmniBridge)
    assert model_config.hybrid_layer_pattern == "MEME"
    assert model_config.moe_latent_size == 128
    assert model_config.mtp_hybrid_override_pattern == "*E"
    assert model_config.mtp_num_layers == 1
    # Only Nemotron 3.5 Super VL applies its single serialized MTP block at two depths.
    assert model_config.vision_final_layernorm is False
    model_config.finalize()
    assert model_config.hybrid_layer_pattern == "MEME/*E"


@pytest.mark.parametrize("overlap", [False, True, None])
def test_nemotron_omni_shared_expert_overlap_config_roundtrip(overlap):
    config = _mock_omni_hf_config()
    if overlap is not None:
        config.llm_config.moe_shared_expert_overlap = overlap
    model_config = NemotronOmniBridge().hf_config_to_model_config(config)

    expected = True if overlap is None else overlap
    assert model_config.moe_shared_expert_overlap is expected
    hf_config = NemotronOmniBridge.megatron_to_hf_config(model_config)
    assert hf_config["moe_shared_expert_overlap"] is expected


def test_nemotron_omni_hf_config_export_preserves_sound_capability():
    model_config = _model_config()

    hf_config = NemotronOmniBridge.megatron_to_hf_config(model_config)

    assert hf_config["sound_config"] == model_config.sound_config
    assert hf_config["sound_config"]["hidden_size"] == 128
    assert hf_config["sound_context_token_id"] == 27


def test_nemotron_omni_hf_config_export_omits_disabled_sound_capability():
    model_config = _model_config(has_sound=False)

    hf_config = NemotronOmniBridge.megatron_to_hf_config(model_config)

    # Config synthesis fills missing keys from the reference HF config, so a
    # sound-free export keeps explicit None values.
    assert hf_config["sound_config"] is None
    assert hf_config["sound_context_token_id"] is None


def test_nemotron_omni_mapping_registry_includes_sound_mappings():
    registry = NemotronOmniBridge().mapping_registry()
    names = _mapping_names(registry)

    assert "sound_projection.encoder.linear_fc1.layer_norm_weight" in names
    assert "sound_projection.norm.weight" in names
    assert "sound_projection.linear1.weight" in names
    assert "sound_projection.linear2.weight" in names
    assert "sound_model.encoder.**" in names
    assert "sound_encoder.encoder.**" in names
    assert all(not name.startswith("llava_model.") for name in names)


def test_nemotron_omni_sound_encoder_mapping_resolves_nested_parakeet_parameters():
    registry = NemotronOmniBridge().mapping_registry()

    conv = registry.megatron_to_hf_lookup("sound_model.encoder.layers.3.conv.depthwise_conv.weight")
    running_mean = registry.hf_to_megatron_lookup(
        "sound_encoder.encoder.layers.0.conv.norm.running_mean"
    )
    projection = registry.megatron_to_hf_lookup("sound_projection.encoder.linear_fc2.weight")

    assert conv.hf_param == "sound_encoder.encoder.layers.3.conv.depthwise_conv.weight"
    assert running_mean.megatron_param == "sound_model.encoder.layers.0.conv.norm.running_mean"
    assert projection.hf_param == "sound_projection.linear2.weight"


def test_super_vl_mappings_do_not_gain_sound_mappings():
    names = _mapping_names(Nemotron35SuperVLBridge().mapping_registry())

    assert not any("sound" in name for name in names)


def test_canonical_mapping_registry_uses_top_level_model_names():
    bridge = NemotronOmniBridge()
    bridge.hf_config = _mock_omni_hf_config()
    bridge.hf_config.llm_config.mtp_hybrid_override_pattern = "*E"
    bridge.hf_config.llm_config.num_nextn_predict_layers = 1
    registry = bridge.mapping_registry()

    embedding = registry.megatron_to_hf_lookup("language_model.embedding.word_embeddings.weight")
    vision = registry.megatron_to_hf_lookup("vision_model.embedder.weight")
    projector = registry.megatron_to_hf_lookup("vision_projection.encoder.linear_fc1.weight")
    mtp_projection = registry.megatron_to_hf_lookup("language_model.mtp.layers.0.eh_proj.weight")
    mtp_expert = registry.megatron_to_hf_lookup(
        "language_model.mtp.layers.0.mtp_model_layer.layers.1.mlp.experts.linear_fc1.weight3"
    )
    reverse_mtp_qkv = registry.hf_to_megatron_lookup("mtp.layers.1.mixer.q_proj.weight")

    assert embedding.hf_param == "language_model.backbone.embeddings.weight"
    assert vision.hf_param == "vision_model.radio_model.model.patch_generator.embedder.weight"
    assert projector.hf_param == "mlp1.1.weight"
    assert mtp_projection.hf_param == "mtp.layers.0.eh_proj.weight"
    assert mtp_expert.hf_param == "mtp.layers.1.mixer.experts.3.up_proj.weight"
    assert (
        reverse_mtp_qkv.megatron_param
        == "language_model.mtp.layers.0.mtp_model_layer.layers.1.self_attention.linear_qkv.weight"
    )
    assert all(
        not mapping.megatron_param.startswith("llava_model.") for mapping in registry.mappings
    )


def _stream_with_passthrough(bridge, hf_pretrained, converted, **kwargs):
    with patch.object(
        MegatronModelBridge,
        "_stream_weight_events_megatron_to_hf",
        return_value=iter([converted, None]),
    ) as stream:
        exported = list(bridge.stream_weights_megatron_to_hf([], hf_pretrained, **kwargs))
    return exported, stream


@pytest.mark.parametrize(
    ("bridge_cls", "make_config"),
    [
        (NemotronOmniBridge, _mock_omni_hf_config),
        (_LegacyNemotronOmniBridge, _mock_legacy_v2_omni_hf_config),
    ],
)
def test_nemotron_omni_export_preserves_source_only_buffers(bridge_cls, make_config):
    bridge = bridge_cls()
    # Conversion dispatch sets the bridge's HF config before streaming.
    bridge.hf_config = make_config()
    hf_pretrained = Mock(spec=PreTrainedCausalLM)
    source_tensors = {
        name: torch.full((2,), index, dtype=torch.float32)
        for index, name in enumerate(bridge._HF_PASSTHROUGH_KEYS)
    }
    hf_pretrained.state = MagicMock()
    hf_pretrained.state.source.get_all_keys.return_value = [
        "language_model.weight",
        *source_tensors,
    ]
    hf_pretrained.state.__getitem__ = Mock(side_effect=source_tensors.__getitem__)
    converted = HFWeightTuple("language_model.weight", torch.ones(1))

    exported, _ = _stream_with_passthrough(bridge, hf_pretrained, converted)

    assert exported[0] == converted
    exported_buffers = {item.param_name: item.weight for item in exported[1:]}
    assert exported_buffers.keys() == source_tensors.keys()
    assert set(source_tensors) == {
        "sound_encoder.encoder.feature_extractor.featurizer.fb",
        "sound_encoder.encoder.feature_extractor.featurizer.window",
        "vision_model.radio_model.input_conditioner.norm_mean",
        "vision_model.radio_model.input_conditioner.norm_std",
    }
    for name, source_tensor in source_tensors.items():
        assert torch.equal(exported_buffers[name], source_tensor)


def test_nemotron_omni_export_with_megatron_names_marks_source_only_buffers_sourceless():
    bridge = NemotronOmniBridge()
    hf_pretrained = Mock(spec=PreTrainedCausalLM)
    source_tensors = {
        name: torch.full((2,), index, dtype=torch.float32)
        for index, name in enumerate(bridge._HF_PASSTHROUGH_KEYS)
    }
    hf_pretrained.state = MagicMock()
    hf_pretrained.state.source.get_all_keys.return_value = [
        "language_model.weight",
        *source_tensors,
    ]
    hf_pretrained.state.__getitem__ = Mock(side_effect=source_tensors.__getitem__)
    converted = HFSourcedWeightTuple("language_model.weight", torch.ones(1), ("decoder.weight",))

    exported, stream = _stream_with_passthrough(
        bridge, hf_pretrained, converted, with_megatron_names=True
    )

    assert stream.call_args.kwargs["with_megatron_names"] is True
    assert exported[0] == converted
    assert all(type(item) is HFSourcedWeightTuple for item in exported[1:])
    assert {item.param_name for item in exported[1:]} == set(source_tensors)
    assert all(
        item.megatron_param_names == () and item.megatron_param_name is None
        for item in exported[1:]
    )


def test_nemotron_omni_config_only_export_preserves_source_only_buffers(tmp_path):
    bridge = NemotronOmniBridge()
    source_tensors = {
        name: torch.full((2,), index, dtype=torch.float32)
        for index, name in enumerate(bridge._HF_PASSTHROUGH_KEYS)
    }
    save_file(source_tensors, tmp_path / "model.safetensors")
    hf_config = PretrainedConfig()
    hf_config.name_or_path = str(tmp_path)
    converted = HFWeightTuple("language_model.weight", torch.ones(1))

    exported, _ = _stream_with_passthrough(bridge, hf_config, converted)

    exported_buffers = {item.param_name: item.weight for item in exported[1:]}
    assert exported_buffers.keys() == source_tensors.keys()
    for name, source_tensor in source_tensors.items():
        assert torch.equal(exported_buffers[name], source_tensor)


@pytest.mark.parametrize("config_only", [False, True])
def test_nemotron_omni_image_sft_export_recovers_video_weight(tmp_path, config_only):
    """Image-mode export must not leave HF to initialize the video projection."""
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        pytest.skip("save_generator writes only on rank 0 once torch.distributed is initialized.")
    name = "vision_model.radio_model.model.patch_generator.video_embedder.weight"
    source_weight = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    save_file(
        {
            name: source_weight,
            "vision_model.radio_model.input_conditioner.norm_mean": torch.zeros(3),
        },
        source_dir / "model.safetensors",
    )
    hf_config = PretrainedConfig()
    hf_config.name_or_path = str(source_dir)
    hf_config.vision_config = SimpleNamespace(
        separate_video_embedder=True, video_temporal_patch_size=2
    )
    bridge = NemotronOmniBridge()

    # The image-SFT model has no video parameter, hence no conversion task
    # for it. Exercise the real stream and writer with permissive strictness.
    model = nn.Module()
    model.config = SimpleNamespace(share_embeddings_and_output_weights=False)
    source = SafeTensorsStateSource(source_dir)
    hf_pretrained = (
        hf_config if config_only else SimpleNamespace(config=hf_config, state=StateDict(source))
    )
    source.save_generator(
        bridge.stream_weights_megatron_to_hf(
            model, hf_pretrained, conversion_tasks=[], show_progress=False
        ),
        tmp_path / "export",
        strict=False,
    )
    exported = StateDict(SafeTensorsStateSource(tmp_path / "export"))
    assert name in exported
    assert torch.equal(exported[name], source_weight)


def test_nemotron_omni_export_video_weight_precedence(tmp_path):
    name = "vision_model.radio_model.model.patch_generator.video_embedder.weight"
    original = torch.ones(4, 6)
    trained = original + 2
    save_file({name: original}, tmp_path / "model.safetensors")
    config = PretrainedConfig()
    config.name_or_path = str(tmp_path)
    config.vision_config = SimpleNamespace(separate_video_embedder=True)
    converted = [HFSourcedWeightTuple(name, trained, ("vision_model.video_embedder.weight",))]
    with patch.object(
        MegatronModelBridge,
        "_stream_weight_events_megatron_to_hf",
        return_value=iter([*converted, None]),
    ):
        exported = list(
            NemotronOmniBridge().stream_weights_megatron_to_hf([], config, with_megatron_names=True)
        )
    assert len(exported) == 1
    assert exported[0].param_name == name
    assert torch.equal(exported[0].weight, trained)
    assert exported[0].megatron_param_names == ("vision_model.video_embedder.weight",)


@pytest.mark.parametrize("reference_state", ["no_path", "missing_key", "unreadable"])
def test_nemotron_omni_export_fails_without_required_video_weight(tmp_path, reference_state):
    config = PretrainedConfig()
    config.vision_config = SimpleNamespace(separate_video_embedder=True)
    if reference_state != "no_path":
        if reference_state == "missing_key":
            save_file({"unrelated.weight": torch.ones(1)}, tmp_path / "model.safetensors")
        config.name_or_path = str(tmp_path)
    with patch.object(
        MegatronModelBridge, "_stream_weight_events_megatron_to_hf", return_value=iter(())
    ):
        with pytest.raises(ValueError, match="video_embedder.weight"):
            list(NemotronOmniBridge().stream_weights_megatron_to_hf([], config))


def test_nemotron_omni_stage_local_export_does_not_replace_remote_video(tmp_path):
    name = "vision_model.radio_model.model.patch_generator.video_embedder.weight"
    save_file({name: torch.ones(4, 6)}, tmp_path / "model.safetensors")
    config = PretrainedConfig()
    config.name_or_path = str(tmp_path)
    config.vision_config = {"separate_video_embedder": True}
    bridge = NemotronOmniBridge()
    bridge._cached_param_owners = {"vision_model.video_embedder.weight": 1}
    with (
        patch.object(
            MegatronModelBridge, "_stream_weight_events_megatron_to_hf", return_value=iter(())
        ),
        patch("megatron.bridge.conversion.model_bridge._get_pp_rank", return_value=0),
    ):
        assert (
            list(bridge.stream_weights_megatron_to_hf([], config, current_pp_stage_only=True)) == []
        )


def test_nemotron_omni_recovered_video_respects_device_and_dtype(tmp_path):
    name = "vision_model.radio_model.model.patch_generator.video_embedder.weight"
    save_file({name: torch.ones(4, 6)}, tmp_path / "model.safetensors")
    config = PretrainedConfig()
    config.name_or_path = str(tmp_path)
    config.vision_config = {"separate_video_embedder": True}
    with patch.object(
        MegatronModelBridge, "_stream_weight_events_megatron_to_hf", return_value=iter(())
    ):
        exported = list(
            NemotronOmniBridge().stream_weights_megatron_to_hf(
                [], config, cpu=False, weight_dtype=torch.bfloat16
            )
        )
    assert len(exported) == 1
    assert exported[0].weight.dtype == torch.bfloat16
    assert exported[0].weight.device.type == ("cuda" if torch.cuda.is_available() else "cpu")


@pytest.mark.parametrize("mapped_video", [False, True])
def test_omni_grouped_modelopt_export_preserves_boundaries_and_media(
    tmp_path, monkeypatch, mapped_video
):
    from megatron.bridge.conversion.modelopt_utils import ModelOptExportPlan

    bridge = NemotronOmniBridge()
    video = bridge._HF_VIDEO_EMBEDDER_KEY
    original = torch.ones(2, 3)
    trained = original + 2
    source_tensors = {
        name: torch.tensor([index]) for index, name in enumerate(bridge._HF_PASSTHROUGH_KEYS)
    }
    save_file({**source_tensors, video: original}, tmp_path / "model.safetensors")
    config = PretrainedConfig()
    config.name_or_path = str(tmp_path)
    config.vision_config = {"separate_video_embedder": True}
    converted = [
        HFWeightTuple("language_model.weight", torch.ones(1)),
        HFWeightTuple("language_model.scale", torch.ones(1)),
    ]
    # One conversion emits multiple tensors; the following task emits none.
    events = [*converted, None, None]
    expected = [[weight.param_name for weight in converted], []]
    if mapped_video:
        events.extend([HFWeightTuple(video, trained), None])
        expected.append([video])
    expected.extend([name] for name in source_tensors)
    if not mapped_video:
        expected.append([video])

    auto = AutoBridge(config)
    monkeypatch.setattr(AutoBridge, "_model_bridge", property(lambda self: bridge))
    plan = ModelOptExportPlan([], {"quantized_layers": {}}, frozenset(), {})
    with patch.object(
        MegatronModelBridge,
        "_stream_weight_events_megatron_to_hf",
        side_effect=lambda *args, **kwargs: iter(events),
    ):
        groups = list(
            auto.export_hf_weight_groups_modelopt(
                [], export_plan=plan, cpu=True, show_progress=False
            )
        )
        flat = list(
            bridge.stream_weights_megatron_to_hf(
                [], config, cpu=True, show_progress=False, conversion_tasks=[]
            )
        )

    assert [[weight.param_name for weight in group] for group in groups] == expected
    grouped = [weight for group in groups for weight in group]
    assert [weight.param_name for weight in grouped] == [weight.param_name for weight in flat]
    for grouped_weight, flat_weight in zip(grouped, flat, strict=True):
        torch.testing.assert_close(grouped_weight.weight, flat_weight.weight)
    assert sum(weight.param_name == video for weight in grouped) == 1
    torch.testing.assert_close(
        next(weight.weight for weight in grouped if weight.param_name == video),
        trained if mapped_video else original,
    )


@pytest.mark.parametrize("has_parser", [False, True])
def test_export_preserves_optional_reasoning_parser(tmp_path, has_parser):
    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "export"
    target.mkdir()
    parser_name = "ultra_v3_reasoning_parser.py"
    parser_source = b"# Optional vLLM reasoning parser\n"
    if has_parser:
        (source / parser_name).write_bytes(parser_source)
    (source / "modeling.py").write_text("# Model entrypoint\n")
    (source / "audio_model.py").write_text("# Sound encoder\n")
    (source / "unrelated.py").write_text("# Not an export artifact\n")
    pretrained = PreTrainedCausalLM(model_name_or_path=str(source))

    pretrained._copy_custom_modeling_files(
        source, target, file_patterns=NemotronOmniBridge.ADDITIONAL_FILE_PATTERNS
    )

    assert (target / "modeling.py").read_bytes() == (source / "modeling.py").read_bytes()
    assert (target / "audio_model.py").read_bytes() == (source / "audio_model.py").read_bytes()
    assert not (target / "unrelated.py").exists()
    assert (target / parser_name).exists() is has_parser
    if has_parser:
        assert (target / parser_name).read_bytes() == parser_source


def test_nano_omni_export_updates_deprecated_kernel_import(tmp_path):
    (tmp_path / "modeling.py").write_text("# Model entrypoint\n")
    language_path = tmp_path / "modeling_nemotron_h.py"
    source = (
        "from transformers.integrations import (\n"
        "    use_kernel_forward_from_hub,\n"
        "    use_kernel_func_from_hub,\n"
        ")\n"
    )
    language_path.write_text(source)
    NemotronSuperOmniBridge().postprocess_hf_export_artifacts(tmp_path)
    assert language_path.read_text() == source

    bridge = NemotronOmniBridge()
    bridge.postprocess_hf_export_artifacts(tmp_path)
    bridge.postprocess_hf_export_artifacts(tmp_path)
    updated = language_path.read_text()
    assert updated.count("use_kernel_forward_from_hub as use_kernel_func_from_hub") == 1
    assert "\n    use_kernel_func_from_hub," not in updated


def test_nemotron_omni_export_exposes_transitive_dynamic_modules(tmp_path):
    modeling_path = tmp_path / "modeling.py"
    modeling_path.write_text("from .configuration import NemotronOmniConfig\n")
    bridge = NemotronOmniBridge()

    bridge.postprocess_hf_export_artifacts(tmp_path)
    bridge.postprocess_hf_export_artifacts(tmp_path)

    modeling_source = modeling_path.read_text()
    assert modeling_source.count("from .configuration_nemotron_h import NemotronHConfig") == 1
    assert modeling_source.count("from .configuration_radio import RADIOConfig") == 1


def test_nemotron_omni_export_requires_modeling_entrypoint(tmp_path):
    bridge = NemotronOmniBridge()

    with pytest.raises(FileNotFoundError, match="missing required artifact.*modeling.py"):
        bridge.postprocess_hf_export_artifacts(tmp_path)


def _write_run_config(model_config, path):
    """Write ``model_config`` to run_config.yaml as MLM's checkpoint saver does."""
    from megatron.training.config import (
        CheckpointConfig,
        InferenceConfigContainer,
        InferenceSetupConfig,
    )

    InferenceConfigContainer(
        model=model_config,
        inference=InferenceSetupConfig(),
        checkpoint=CheckpointConfig(save=str(path), save_optim=False, save_rng=False),
    ).to_yaml(checkpoint_module.get_checkpoint_run_config_filename(str(path)))


def test_run_config_restores_the_nemotron_omni_config_and_builder(tmp_path):
    model_config = _model_config()
    _write_run_config(model_config, tmp_path)
    run_config = checkpoint_module.get_checkpoint_run_config_filename(str(tmp_path))
    # Megatron Bridge writes this target for builder-backed Nemotron Omni checkpoints too.
    assert (
        "_target_: megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_config.NemotronOmniModelConfig"
        in open(run_config).read()
    )

    # The loader expects a torch_dist checkpoint; this test only exercises its config path.
    with patch.object(
        checkpoint_module.dist_checkpointing, "check_is_distributed_checkpoint", return_value=True
    ):
        loaded, _ = checkpoint_module.load_model_config(tmp_path)

    assert type(loaded) is NemotronOmniModelConfig
    assert loaded.get_builder_cls() is NemotronOmniModelBuilder
    assert loaded.has_sound is True
    assert loaded.sound_config == model_config.sound_config
    assert loaded.sound_context_token_id == 27
    assert loaded.hybrid_layer_pattern == model_config.hybrid_layer_pattern
    assert loaded.activation_func is squared_relu
    assert NemotronOmniBridge.megatron_to_hf_config(
        loaded
    ) == NemotronOmniBridge.megatron_to_hf_config(model_config)


class _SuperOmniReferenceConfig(PretrainedConfig):
    """Reads a Super Omni ``config.json`` like the checkpoint's remote-code config class."""

    model_type = "NemotronH_Super_Omni_Reasoning_V3"

    def __init__(self, llm_config=None, vision_config=None, sound_config=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.llm_config = PretrainedConfig(**(llm_config or {}))
        self.vision_config = PretrainedConfig(**(vision_config or {}))
        self.sound_config = PretrainedConfig(**sound_config) if sound_config is not None else None


def test_config_only_super_omni_export_keeps_the_super_omni_identity(tmp_path):
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    label = "NemotronH_Super_Omni_Reasoning_V3"
    auto_map = {
        "AutoConfig": f"configuration.{label}_Config",
        "AutoModel": f"modeling.{label}",
        "AutoModelForCausalLM": f"modeling.{label}",
    }
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "config.json").write_text(
        json.dumps(
            {
                "architectures": [label],
                "model_type": label,
                "auto_map": auto_map,
                "llm_config": {"hidden_size": 256},
                "vision_config": {},
                "sound_config": {"hidden_size": 128},
            }
        )
    )
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    _write_run_config(_model_config(), checkpoint)

    AutoConfig.register(label, _SuperOmniReferenceConfig, exist_ok=True)
    try:
        # The loader expects a torch_dist checkpoint; this test only exercises its config path.
        with patch.object(
            checkpoint_module.dist_checkpointing,
            "check_is_distributed_checkpoint",
            return_value=True,
        ):
            bridge = AutoBridge.from_auto_config(str(checkpoint), str(reference))
    finally:
        CONFIG_MAPPING._extra_content.pop(label, None)

    # Config-only export writes the synthesized config: it must name one model throughout.
    exported = bridge.hf_pretrained.to_dict()
    assert exported["architectures"] == [label]
    assert exported["model_type"] == label
    assert exported["auto_map"] == auto_map
    assert type(bridge._model_bridge) is NemotronSuperOmniBridge


def test_bridge_module_registers_the_omni_architectures_on_import():
    registered = {
        "NemotronH_Nano_Omni_Reasoning_V3": NemotronOmniBridge,
        "NemotronH_Super_Omni_Reasoning_V3": NemotronSuperOmniBridge,
        "NemotronH_Nano_VL_V2": _LegacyNemotronOmniBridge,
    }
    for architecture, bridge_cls in registered.items():
        assert type(get_model_bridge(architecture)) is bridge_cls
    assert bridge_module.__all__ == ["NemotronOmniBridge", "NemotronSuperOmniBridge"]
