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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/inkling/test_inkling2_bridge.py
# Source license: Apache-2.0.

"""Unit tests for the Inkling2 bridge configuration and parameter mappings."""

import json
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

pytest.importorskip("transformers", minversion="5.23")

from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig

from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.bridge.conversion.model_bridge import MegatronModelBridge, WeightConversionTask
from megatron.bridge.conversion.param_mapping import (
    ColumnParallelMapping,
    ReplicatedMapping,
    RowParallelMapping,
)
from megatron.bridge.models.inkling.inkling2 import (
    Inkling2Bridge,
    Inkling2Config,
    Inkling2ModelConfig,
)
from megatron.bridge.models.inkling.inkling2.inkling2_bridge import (
    _FLOAT32_PARAM_SUFFIXES,
    _InterleavedGatedExpertMapping,
    _vision_config_dict,
)
from megatron.bridge.models.inkling.inkling2.inkling2_quantization import companion_keys
from megatron.training.config import (
    CheckpointConfig,
    InferenceConfigContainer,
    InferenceSetupConfig,
)

pytestmark = pytest.mark.unit

TEXT = {
    "hidden_size": 64,
    "num_hidden_layers": 7,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "swa_head_dim": 16,
    "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 2,
    "vocab_size": 512,
    "unpadded_vocab_size": 500,
    "d_rel": 8,
    "rel_extent": 32,
    "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6,
    "q_bias": False,
    "o_bias": False,
    "pre_norm_pre_affine": False,
    "final_norm_pre_affine": False,
    "use_value_norm_no_gamma": True,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [0, 1, 2, 3, 4, 6],
    "sconv_kernel_size": 4,
    "final_logit_softcapping": 30.0,
    "sliding_window_size": 16,
    "n_layers_per_attn_res_block": 6,
    "attn_res_normalize_values": True,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "n_shared_experts": 0,
    "intermediate_size": 32,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "use_gate_bias": True,
    "torch_dtype": "bfloat16",
}
VISION = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "native_patch_size": 4,
    "text_hidden_size": 64,
    "temporal_patch_size": 2,
}


@pytest.fixture
def hf_config():
    return Inkling2Config.from_dict(
        dict(
            text_config=dict(TEXT),
            vision_config=dict(VISION),
            image_token_id=500,
            architectures=["Inkling2ForConditionalGeneration"],
        )
    )


@pytest.fixture
def bridge(hf_config):
    bridge = Inkling2Bridge()
    bridge.hf_config = hf_config
    return bridge


def test_config_types_are_registered():
    # from_dict, as AutoConfig.from_pretrained reads a checkpoint; Transformers' own classes reject unknown keyword
    # arguments in for_model.
    # Transformers' classes check that the image projection's width matches the toy decoder's.
    config = CONFIG_MAPPING["inkling2"].from_dict(
        {
            "model_type": "inkling2",
            "text_config": dict(TEXT),
            "vision_config": {"text_hidden_size": TEXT["hidden_size"]},
        }
    )
    assert config.model_type == "inkling2" and isinstance(config, Inkling2Config)
    assert config.text_config.sliding_window_size == 16
    # Native HF configuration types are also used for the nested text section.
    assert type(config.text_config) is CONFIG_MAPPING["inkling2_text"]
    assert isinstance(config.text_config, Inkling2TextConfig)
    assert json.loads(config.to_json_string())["text_config"]["model_type"] == "inkling2_text"


def test_vision_config_reads_a_config_object_like_the_release_dict():
    release_vision = RELEASE_CONFIG["vision_config"]
    assert _vision_config_dict(release_vision) == release_vision
    assert _vision_config_dict(PretrainedConfig(**release_vision)) == release_vision
    assert _vision_config_dict(None) == {}


def test_model_config_mapping(bridge, hf_config):
    config = bridge.hf_config_to_model_config(hf_config)
    assert isinstance(config, Inkling2ModelConfig)
    t = config.transformer
    # Each of the 7 decoder blocks is a Hybrid attention layer followed by a MoE layer.
    assert (
        t.num_layers,
        t.hidden_size,
        t.num_attention_heads,
        t.num_query_groups,
        t.kv_channels,
    ) == (14, 64, 4, 2, 16)
    assert config.hybrid_layer_pattern == "*E" * 7
    assert t.num_moe_experts == 8 and t.moe_router_topk == 2 and t.moe_ffn_hidden_size == 32
    assert t.moe_router_score_function == "sigmoid" and t.moe_router_enable_expert_bias
    assert t.moe_router_topk_scaling_factor == 8.0 and t.moe_router_bias_update_rate == 0.0
    assert t.inkling2_local_layers == (0, 1, 2, 3, 4, 6)
    assert t.inkling2_value_norm and t.inkling2_attn_res_normalize_values
    # The experts' softcapped SwiGLU is Megatron Core's SiTU-GLU, through its fused kernel.
    assert t.activation_func is F.silu and t.gated_linear_unit
    assert (t.activation_func_tanh_clamp_scale, t.activation_func_tanh_clamp_scale_linear) == (
        4.0,
        25.0,
    )
    assert t.bias_activation_fusion and not t.use_te_activation_func
    assert t.inkling2_final_logit_softcap == 30.0 and t.inkling2_unpadded_vocab_size == 500
    assert t.params_dtype == torch.bfloat16
    # Layers have different AttnRes query and norm parameters, so each layer gets its own checkpoint keys.
    assert t.hetereogenous_dist_checkpoint is True
    assert (
        config.position_embedding_type == "none" and not config.share_embeddings_and_output_weights
    )
    assert (
        config.vision_config == _vision_config_dict(hf_config.vision_config)
        and config.image_token_id == 500
    )
    assert config.special_token_ids == {"images": 500}


@pytest.mark.parametrize(
    "field, value",
    [
        ("n_shared_experts", 2),
        ("pre_norm_pre_affine", True),
        ("swa_num_attention_heads", 8),
        # An up-projection softcap without a gate softcap, which SiTU-GLU cannot express.
        ("mlp_gate_softcap", 0.0),
    ],
)
def test_unsupported_configurations_are_rejected(field, value):
    text = dict(TEXT, **{field: value})
    config = Inkling2Config.from_dict(dict(text_config=text, vision_config=dict(VISION)))
    bridge = Inkling2Bridge()
    bridge.hf_config = config
    with pytest.raises(ValueError, match="Unsupported Inkling2 configuration"):
        bridge.hf_config_to_model_config(config)


@pytest.mark.parametrize("gate, up", [(4.0, 0.0), (0.0, 0.0)])
def test_zero_softcaps_turn_the_clamps_off(gate, up):
    text = dict(TEXT, mlp_gate_softcap=gate, mlp_up_softcap=up)
    config = Inkling2Config.from_dict(dict(text_config=text, vision_config=dict(VISION)))
    bridge = Inkling2Bridge()
    bridge.hf_config = config
    model_config = bridge.hf_config_to_model_config(config)
    t = model_config.transformer
    assert t.activation_func_tanh_clamp_scale == (gate or None)
    assert t.activation_func_tanh_clamp_scale_linear is None
    exported = Inkling2Bridge.megatron_to_hf_config(model_config)["text_config"]
    assert (exported["mlp_gate_softcap"], exported["mlp_up_softcap"]) == (gate, up)


def test_imported_config_defaults_to_no_expert_tensor_parallelism(bridge, hf_config):
    assert bridge.hf_config_to_model_config(hf_config).transformer.expert_tensor_parallel_size == 1


# config.json of the release, thinkingmachines/Inkling-2-Small at revision 78cb6c0e.
RELEASE_CONFIG = json.loads(
    (Path(__file__).parent / "fixtures" / "inkling2_small_78cb6c0e_config.json").read_text()
)


def test_release_config_loads_and_maps(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(RELEASE_CONFIG))
    config = AutoConfig.from_pretrained(tmp_path)
    assert config.model_type == "inkling2" and isinstance(config, Inkling2Config)
    # Not in the release's config.json: the image placeholder of its processor_config.json.
    assert config.image_token_id == 200054

    bridge = Inkling2Bridge()
    bridge.hf_config = config
    model_config = bridge.hf_config_to_model_config(config)
    t = model_config.transformer
    assert (t.num_layers, t.hidden_size, t.num_moe_experts, t.moe_router_topk) == (96, 4608, 384, 8)
    assert t.inkling2_log_scaling_n_floor == 128000.0 and t.inkling2_attn_res_block_size == 6
    assert t.inkling2_local_layers == tuple(RELEASE_CONFIG["text_config"]["local_layer_ids"])
    assert t.inkling2_final_logit_softcap == 30.0 and t.inkling2_unpadded_vocab_size == 200058
    assert model_config.image_token_id == 200054 and model_config.special_token_ids == {
        "images": 200054
    }


def test_saved_config_keeps_the_release_architecture(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "config.json").write_text(json.dumps(RELEASE_CONFIG))
    original = AutoConfig.from_pretrained(tmp_path / "in")
    original.save_pretrained(tmp_path / "out")
    restored = AutoConfig.from_pretrained(tmp_path / "out")

    text = {
        key: value for key, value in RELEASE_CONFIG["text_config"].items() if key != "torch_dtype"
    }
    assert {key: getattr(restored.text_config, key) for key in text} == text
    assert _vision_config_dict(restored.vision_config) == RELEASE_CONFIG["vision_config"]
    assert restored.mtp_config == original.mtp_config
    assert restored.eos_token_id == original.eos_token_id


def _save_run_config(checkpoint_dir: Path, model_config: Inkling2ModelConfig) -> None:
    """Write the run config of a Megatron checkpoint, which the export reads through ``from_auto_config``."""
    checkpoint_dir.mkdir()
    InferenceConfigContainer(
        model=model_config,
        inference=InferenceSetupConfig(),
        checkpoint=CheckpointConfig(save=str(checkpoint_dir), save_optim=False, save_rng=False),
    ).to_yaml(str(checkpoint_dir / "run_config.yaml"))


@pytest.fixture
def config_only_checkpoint(monkeypatch):
    """The run-config loader expects a torch_dist checkpoint; these tests exercise only its config path."""
    from megatron.bridge.conversion import checkpoint as checkpoint_module

    monkeypatch.setattr(
        checkpoint_module.dist_checkpointing,
        "check_is_distributed_checkpoint",
        lambda *args, **kwargs: True,
    )


def _plain_fields(config, *, exclude: tuple[str, ...] = ()) -> dict:
    """Return the config fields that hold plain values, which compare across instances."""
    plain = (bool, int, float, str, tuple, list, dict, type(None), torch.dtype)
    return {
        f.name: getattr(config, f.name)
        for f in fields(config)
        if f.name not in exclude and isinstance(getattr(config, f.name), plain)
    }


@pytest.fixture
def release_dir(tmp_path) -> Path:
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    (release_dir / "config.json").write_text(json.dumps(RELEASE_CONFIG))
    return release_dir


def test_checkpoint_export_preserves_the_release_architecture(
    tmp_path, release_dir, config_only_checkpoint
):
    reference = AutoConfig.from_pretrained(release_dir)
    original = AutoBridge.from_hf_config(reference).get_model_config()
    _save_run_config(tmp_path / "checkpoint", original)

    rebuilt = AutoBridge.from_auto_config(
        str(tmp_path / "checkpoint"), str(release_dir)
    ).hf_pretrained

    # Native Transformers config serialization normalizes aliases and includes derived fields.
    # Compare the model architecture after reimport instead of requiring identical JSON spelling.
    reimported = AutoBridge.from_hf_config(rebuilt).get_model_config()
    assert _plain_fields(reimported.transformer) == _plain_fields(original.transformer)
    assert _plain_fields(reimported, exclude=("extra_checkpoint_metadata",)) == _plain_fields(
        original, exclude=("extra_checkpoint_metadata",)
    )
    assert rebuilt.mtp_config == reference.mtp_config
    assert rebuilt.eos_token_id == reference.eos_token_id


def test_checkpoint_export_keeps_the_saved_architecture(
    tmp_path, release_dir, config_only_checkpoint
):
    """A checkpoint unlike the reference exports its own settings, and the reference fills only the rest."""
    vision = dict(
        RELEASE_CONFIG["vision_config"], hidden_size=32, num_hidden_layers=2, native_patch_size=4
    )
    saved = Inkling2Config.from_dict(
        dict(
            text_config=dict(TEXT, final_logit_softcapping=12.0),
            vision_config={**vision, "text_hidden_size": TEXT["hidden_size"]},
            image_token_id=500,
            architectures=["Inkling2ForConditionalGeneration"],
        )
    )
    model_config = AutoBridge.from_hf_config(saved).get_model_config()
    _save_run_config(tmp_path / "checkpoint", model_config)

    rebuilt = AutoBridge.from_auto_config(
        str(tmp_path / "checkpoint"), str(release_dir)
    ).hf_pretrained

    text = {key: value for key, value in TEXT.items() if key != "torch_dtype"}
    assert {key: getattr(rebuilt.text_config, key) for key in text} == dict(
        text, final_logit_softcapping=12.0
    )
    assert _vision_config_dict(rebuilt.vision_config) == vision and rebuilt.image_token_id == 500
    assert rebuilt.text_config.layer_types == [
        "hybrid_sliding" if (i + 1) % 6 else "hybrid" for i in range(7)
    ]
    assert rebuilt.vision_config.text_hidden_size == TEXT["hidden_size"]
    assert rebuilt.vision_config.intermediate_size == int(
        vision["hidden_size"] * vision["mlp_ratio"]
    )
    # The Megatron model holds neither the draft model nor the token IDs of the tokenizer.
    assert rebuilt.mtp_config == RELEASE_CONFIG["mtp_config"]
    assert rebuilt.eos_token_id == RELEASE_CONFIG["eos_token_id"]

    reimported = AutoBridge.from_hf_config(rebuilt).get_model_config()
    assert _plain_fields(reimported.transformer) == _plain_fields(model_config.transformer)
    # Only the recorded source differs: the rebuilt config names the reference.
    source = ("extra_checkpoint_metadata",)
    assert _plain_fields(reimported, exclude=source) == _plain_fields(model_config, exclude=source)


def test_export_writes_the_layer_layout_and_projection_width_that_transformers_checks(
    bridge, hf_config
):
    exported = Inkling2Bridge.megatron_to_hf_config(bridge.hf_config_to_model_config(hf_config))

    local = set(TEXT["local_layer_ids"])
    expected = [
        "hybrid_sliding" if layer in local else "hybrid"
        for layer in range(TEXT["num_hidden_layers"])
    ]
    assert exported["text_config"]["layer_types"] == expected
    assert (
        exported["text_config"]["moe_intermediate_size"]
        == exported["text_config"]["intermediate_size"]
    )
    assert (
        exported["text_config"]["conv_kernel_size"] == exported["text_config"]["sconv_kernel_size"]
    )
    assert exported["vision_config"]["patch_size"] == VISION["native_patch_size"]
    assert exported["vision_config"]["text_hidden_size"] == TEXT["hidden_size"]
    # Native Transformers classes rebuild the exported config, including the toy depth and width.
    rebuilt = CONFIG_MAPPING["inkling2"].from_dict(exported)
    assert rebuilt.text_config.num_hidden_layers == TEXT["num_hidden_layers"]
    assert list(rebuilt.text_config.local_layer_ids) == TEXT["local_layer_ids"]


def test_vision_config_reads_the_keys_transformers_writes():
    written = {
        "patch_size": 14,
        "spatial_merge_size": 2,
        "hidden_size": 32,
        "text_hidden_size": 64,
        "hidden_act": "gelu",
    }

    assert _vision_config_dict(written) == {
        "native_patch_size": 14,
        "adapter_merge_size": 2,
        "hidden_size": 32,
    }


def _without_image_encoder(model_config: Inkling2ModelConfig) -> Inkling2ModelConfig:
    model_config.vision_config = {}
    model_config.image_token_id = None
    return model_config


def test_model_without_the_image_encoder_is_not_exported():
    """Transformers' Inkling2Config always builds an image encoder, so a model without one has no export."""
    config = Inkling2Config.from_dict(dict(text_config=dict(TEXT), vision_config=dict(VISION)))
    bridge = Inkling2Bridge()
    bridge.hf_config = config
    model_config = _without_image_encoder(bridge.hf_config_to_model_config(config))

    with pytest.raises(ValueError, match="image encoder"):
        Inkling2Bridge.megatron_to_hf_config(model_config)


def test_checkpoint_without_the_image_encoder_is_not_rebuilt(
    tmp_path, release_dir, config_only_checkpoint
):
    """Rebuilding the Hugging Face config of such a checkpoint, the first step of its export, fails instead."""
    original = AutoBridge.from_hf_config(AutoConfig.from_pretrained(release_dir)).get_model_config()
    _save_run_config(tmp_path / "checkpoint", _without_image_encoder(original))

    with pytest.raises(ValueError, match="image encoder"):
        AutoBridge.from_auto_config(str(tmp_path / "checkpoint"), str(release_dir))


def test_plain_export_writes_only_dtypes_the_precision_config_lists(monkeypatch):
    """hf_quant_config.json lists plain tensors in BF16 or FP32 groups only, so another dtype fails first."""
    monkeypatch.setattr(MegatronModelBridge, "build_conversion_tasks", lambda *args, **kwargs: [])

    for dtype in ("source", "megatron", torch.bfloat16, torch.float32):
        assert Inkling2Bridge().build_conversion_tasks(None, [], dtype) == []
    with pytest.raises(ValueError, match="BF16 or FP32"):
        Inkling2Bridge().build_conversion_tasks(None, [], torch.float16)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("hierarchical_context_parallel_sizes", [2, 2], "hierarchical CP"),
        ("dynamic_context_parallel", True, "dynamic context parallelism"),
        ("virtual_pipeline_model_parallel_size", 2, "virtual pipeline"),
        ("expert_tensor_parallel_size", 2, "expert_tensor_parallel_size=1"),
    ],
)
def test_finalize_rejects_unvalidated_parallelism(bridge, hf_config, field, value, message):
    config = bridge.hf_config_to_model_config(hf_config)
    if not hasattr(config.transformer, field):
        raise ValueError(f"Inkling2 transformer config has no field {field!r}")
    setattr(config.transformer, field, value)
    with pytest.raises(ValueError, match=message):
        config.finalize()


@pytest.mark.parametrize(
    "field",
    ["attention_cp_layout", "linear_cp_layout", "linear_attention_cp_layout", "global_cp_layout"],
)
def test_finalize_rejects_contiguous_context_parallel_layouts(bridge, hf_config, field):
    """The CP halo and K/V gather index tokens in the zigzag split that HybridStack's default layouts use."""
    config = bridge.hf_config_to_model_config(hf_config)
    for name, value in (("context_parallel_size", 2), (field, "contiguous")):
        if not hasattr(config.transformer, name):
            raise ValueError(f"Inkling2 transformer config has no field {name!r}")
        setattr(config.transformer, name, value)
    with pytest.raises(ValueError, match="zigzag"):
        config.finalize()


def test_finalize_accepts_default_zigzag_context_parallelism(bridge, hf_config, monkeypatch):
    config = bridge.hf_config_to_model_config(hf_config)
    config.transformer.context_parallel_size = 2
    monkeypatch.setattr(
        "megatron.bridge.models.common.hybrid.model_config.BridgeHybridModelConfig.finalize",
        lambda self: None,
    )
    config.finalize()
    assert config.transformer.global_cp_layout == "zigzag"


def _resolved(bridge):
    registry = bridge.mapping_registry()
    return {mapping.megatron_param: mapping for mapping in registry.mappings}


def test_layer_type_specific_mappings(bridge):
    """Block ``i`` maps to Hybrid attention layer ``2 * i`` and MoE layer ``2 * i + 1``."""
    mappings = _resolved(bridge)
    local = mappings["decoder.layers.0.self_attention.k_conv_weight"]
    assert isinstance(local, ColumnParallelMapping)
    assert local.hf_param == "model.llm.layers.0.attn.k_sconv.weight"
    assert (
        mappings["decoder.layers.0.input_layernorm.weight"].hf_param
        == "model.llm.layers.0.attn_norm.weight"
    )
    full_static = mappings["decoder.layers.10.self_attention.k_conv_static"]
    assert isinstance(full_static, RowParallelMapping)
    assert full_static.hf_param == "model.llm.layers.5.attn.k_sconv.static_w"
    assert (
        mappings["decoder.layers.10.input_layernorm.weight"].hf_param
        == "model.llm.layers.5.q_input_norm.weight"
    )
    assert (
        mappings["decoder.layers.10.v_input_norm.weight"].hf_param
        == "model.llm.layers.5.v_input_norm.weight"
    )
    assert "decoder.layers.0.attn_res_query" not in mappings
    assert (
        mappings["decoder.layers.2.attn_res_query"].hf_param == "model.llm.attn_res.attn_queries.0"
    )
    assert (
        mappings["decoder.layers.13.mlp_res_query"].hf_param == "model.llm.attn_res.mlp_queries.6"
    )
    assert (
        mappings["decoder.layers.13.output_res_query"].hf_param == "model.llm.attn_res.output_query"
    )
    assert (
        mappings["decoder.layers.13.mlp.router.expert_bias"].hf_param
        == "model.llm.layers.6.mlp.gate.bias"
    )
    assert mappings["decoder.layers.12.self_attention.linear_proj.weight"].hf_param == (
        "model.llm.layers.6.attn.wo_ud.weight"
    )
    assert mappings["decoder.final_norm.weight"].hf_param == "model.llm.norm.weight"
    # Attention layers hold no MoE tensors and MoE layers no attention tensors.
    assert not any(name.startswith("decoder.layers.1.self_attention") for name in mappings)
    assert not any(name.startswith("decoder.layers.0.mlp") for name in mappings)
    assert isinstance(mappings["vision.**"], ReplicatedMapping)


def test_interleaved_expert_mapping_round_trips_rows():
    mapping = _InterleavedGatedExpertMapping(
        "decoder.layers.0.mlp.experts.linear_fc1.weight3",
        "model.llm.layers.0.mlp.experts.w13_weight",
    )
    gate = torch.arange(12.0).reshape(3, 4)
    up = -torch.arange(12.0).reshape(3, 4)

    class _Gated:
        def megatron_to_hf(self, weights, module):
            return {"x.gate": gate, "x.up": up}

        def hf_to_megatron(self, weights, module):
            return weights

    mapping._gated_mapping = _Gated()
    interleaved = mapping.megatron_to_hf(None, None)["x"]
    assert torch.equal(interleaved[0::2], gate) and torch.equal(interleaved[1::2], up)
    fused = torch.stack([torch.zeros_like(interleaved)] * 3 + [interleaved])
    split = mapping.hf_to_megatron(fused, None)
    assert torch.equal(split["gate"], gate) and torch.equal(split["up"], up)


def test_exported_expert_lora_alternates_gate_and_up_for_each_expert(bridge, monkeypatch):
    prefix = "decoder.layers.1.mlp.experts.linear_fc1"
    a = torch.tensor([[[1.0, 2.0]], [[-3.0, 4.0]]])
    b = torch.arange(8.0).reshape(2, 4, 1)
    adapter = SimpleNamespace(
        linear_in=SimpleNamespace(weight=a), linear_out=SimpleNamespace(weight=b)
    )
    model = torch.nn.Module()
    model.config = SimpleNamespace(num_moe_experts=2)
    monkeypatch.setattr(
        bridge,
        "_megatron_global_adapters_info_all_pp_ranks",
        lambda _: [(prefix + ".adapter", prefix, False, True, True, 1, 1, 0, 0)],
    )
    monkeypatch.setattr(bridge, "_get_adapter_wrap_module", lambda *_: (adapter, model))
    monkeypatch.setattr("megatron.core.parallel_state.get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        "megatron.core.parallel_state.get_expert_model_parallel_world_size", lambda: 1
    )

    exported = dict(bridge.stream_adapter_weights_megatron_to_hf([model], show_progress=False))
    hf_name = "model.llm.layers.0.mlp.experts.w13_weight"
    applied = exported[hf_name + ".lora_B.weight"] @ exported[hf_name + ".lora_A.weight"]
    # Megatron's [gate0, gate1, up0, up1] becomes [gate0, up0, gate1, up1] in HF.
    torch.testing.assert_close(applied, (b @ a)[:, [0, 2, 1, 3]])


def test_saved_lora_loads_into_one_transformers_layer(hf_config, tmp_path, monkeypatch):
    peft = pytest.importorskip("peft", minversion="0.20.0")
    from transformers import Inkling2ForConditionalGeneration

    from megatron.bridge.conversion.model_bridge import HFWeightTuple
    from megatron.training.peft.config import LoRAConfig

    model = Inkling2ForConditionalGeneration(hf_config)
    bridge = AutoBridge.from_hf_config(hf_config)
    native = "model.language_model.layers.1."
    release = "model.llm.layers.1."
    # Transformers 5.23 uses a bare linear layer. Newer versions wrap it with the gate.
    output_proj = model.get_submodule(native + "self_attn.o_proj")
    output_weight = (
        "self_attn.o_proj.linear.weight"
        if hasattr(output_proj, "linear")
        else "self_attn.o_proj.weight"
    )
    factors = []
    expected = {}
    for old, new in (
        ("mlp.experts.w13_weight", "mlp.experts.gate_up_proj"),
        ("mlp.experts.w2_weight", "mlp.experts.down_proj"),
        ("attn.wo_ud", output_weight),
    ):
        base = model.get_parameter(native + new).detach()
        a = torch.ones((*base.shape[:-2], 1, base.shape[-1]))
        b = torch.arange(base.numel() // base.shape[-1], dtype=base.dtype).reshape(
            *base.shape[:-1], 1
        )
        expected[native + new] = base + b @ a
        if old.endswith("w13_weight"):
            gate, up = b.chunk(2, dim=1)
            b = torch.stack((gate, up), dim=2).flatten(1, 2)
        factors.extend(
            (
                HFWeightTuple(release + old + ".lora_A.weight", a),
                HFWeightTuple(release + old + ".lora_B.weight", b),
            )
        )
    # The release checkpoint pads the head even when Transformers omits those rows.
    head = model.lm_head.weight.detach()
    head_a = torch.ones(1, head.shape[1])
    head_b = torch.arange(hf_config.text_config.vocab_size, dtype=head.dtype).unsqueeze(1)
    factors.extend(
        (
            HFWeightTuple("model.llm.unembed.lora_A.weight", head_a),
            HFWeightTuple("model.llm.unembed.lora_B.weight", head_b),
        )
    )
    expected["lm_head.weight"] = head + head_b[: head.shape[0]] @ head_a
    untouched = model.model.language_model.layers[0].mlp.experts.gate_up_proj.detach().clone()
    monkeypatch.setattr(bridge, "export_adapter_weights", lambda *args, **kwargs: iter(factors))
    # Each pytest rank saves and reloads its own CPU-only adapter.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    bridge.save_hf_adapter(
        [], tmp_path, peft_config=LoRAConfig(dim=1, alpha=1), show_progress=False
    )

    merged = peft.PeftModel.from_pretrained(model, tmp_path).merge_and_unload()
    for name, value in expected.items():
        torch.testing.assert_close(merged.get_parameter(name), value)
    torch.testing.assert_close(
        merged.model.language_model.layers[0].mlp.experts.gate_up_proj, untouched
    )


def test_plain_export_skips_expert_scales():
    """A plain export writes the experts without their scale tensors."""
    suffixes = Inkling2Bridge.PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES
    expert = "model.llm.layers.0.mlp.experts.w13_weight"
    assert "_scale_inv" in suffixes
    for name in companion_keys(expert, "nvfp4") + companion_keys(
        expert.replace("w13", "w2"), "mxfp8"
    ):
        assert name.endswith(suffixes), name
    for name in (expert, "model.llm.layers.0.mlp.gate.bias", "model.llm.attn_res.output_query"):
        assert not name.endswith(suffixes), name


def test_preserved_dtype_skips_grouped_expert_requantization():
    name = "model.llm.layers.0.mlp.experts.w2_weight"
    weight = torch.full((2, 16), 0.25, dtype=torch.bfloat16)
    task = WeightConversionTask(
        param_name="decoder.layers.0.mlp.experts.local_experts.0.linear_fc2.weight",
        global_param_name="w",
        mapping=SimpleNamespace(ep_size=1),
        weight_dtype="megatron",
    )
    # Missing scale payloads would fail if the source codec were consulted.
    source = dict.fromkeys(companion_keys(name, "nvfp4"))
    result = Inkling2Bridge()._accumulate_grouped_export(
        task, {name: weight}, SimpleNamespace(num_moe_experts=1), {}, source
    )
    assert set(result) == {name} and result[name].dtype == weight.dtype
    torch.testing.assert_close(result[name], weight.unsqueeze(0), rtol=0, atol=0)


def test_plain_export_keeps_the_float32_tensors_in_float32(monkeypatch):
    """Each task of a plain export casts to its own dtype; the AttnRes queries and router biases stay FP32."""
    float32 = [
        "decoder.layers.2.attn_res_query",
        "decoder.layers.1.mlp_res_query",
        "decoder.layers.3.output_res_query",
        "decoder.layers.1.mlp.router.expert_bias",
    ]
    cast = ["decoder.layers.1.mlp.router.weight", "decoder.layers.0.self_attention.linear_q.weight"]

    def build(self, hf_pretrained, megatron_model, weight_dtype="source", **kwargs):
        return [
            WeightConversionTask(
                param_name=name, global_param_name=name, mapping=None, weight_dtype=weight_dtype
            )
            for name in float32 + cast
        ]

    monkeypatch.setattr(MegatronModelBridge, "build_conversion_tasks", build)

    plain = Inkling2Bridge().build_conversion_tasks(None, [], torch.bfloat16)
    default = Inkling2Bridge().build_conversion_tasks(None, [])

    assert {task.global_param_name: task.weight_dtype for task in plain} == {
        **dict.fromkeys(float32, torch.float32),
        **dict.fromkeys(cast, torch.bfloat16),
    }
    # The default export casts nothing.
    assert {task.weight_dtype for task in default} == {"source"}


def test_float32_tensors_are_named_as_their_mappings(bridge):
    megatron_params = list(_resolved(bridge))
    for suffix in _FLOAT32_PARAM_SUFFIXES:
        assert any(name.endswith(suffix) for name in megatron_params), suffix


# The config.json an export saves through Transformers, which records its version.
_SAVED_HF_CONFIG = {
    "architectures": ["Inkling2ForConditionalGeneration"],
    "model_type": "inkling2",
    "transformers_version": "5.20.2",
}


def _transformers_json(config: dict) -> str:
    """A config dict laid out as Transformers writes ``config.json``."""
    return json.dumps(config, indent=2, sort_keys=True) + "\n"


def _write_export(path, tensors_by_shard, groups):
    path.mkdir()
    weight_map = {}
    for shard, tensors in tensors_by_shard.items():
        save_file(tensors, str(path / shard))
        weight_map.update(dict.fromkeys(tensors, shard))
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    config = {"model": {"parameter_groups": groups}, "quant_method": "inkling2"}
    (path / "hf_quant_config.json").write_text(json.dumps(config, indent=2))
    (path / "config.json").write_text(_transformers_json(_SAVED_HF_CONFIG))


_PLAIN = {
    "required_activation_quantization": None,
    "weight_block_shape": [],
    "weight_transform": "cast",
}
_NVFP4_GROUP = {
    "compute_dtype": "nvfp4",
    "output_dtype": "uint8",
    "required_activation_quantization": {"format": "nvfp4_e2m1"},
    "weight_block_shape": [1, 16],
    "weight_scale_format": "amax_denominator",
    "weight_transform": "nvfp4_nearest",
}
_MXFP8_GROUP = {
    "compute_dtype": "mxfp8",
    "output_dtype": "float8_e4m3fn",
    "required_activation_quantization": {
        "block_size": 32,
        "format": "mxfp8_e4m3",
        "rounding": "nearest",
        "scale_dtype": "ue8m0",
    },
    "weight_block_shape": [],
    "weight_transform": "mxfp8_nearest",
}


def test_postprocess_lists_plain_experts_as_bf16(tmp_path):
    expert = "model.llm.layers.0.mlp.experts.w13_weight"
    groups = [
        {
            "compute_dtype": "float32",
            "output_dtype": "float32",
            "tensors": ["model.llm.layers.0.mlp.gate.bias"],
            **_PLAIN,
        },
        {
            "compute_dtype": "bfloat16",
            "output_dtype": "bfloat16",
            "tensors": ["model.llm.embed.weight"],
            **_PLAIN,
        },
        {**_NVFP4_GROUP, "tensors": [expert]},
    ]
    _write_export(
        tmp_path / "export",
        {
            "model-00001-of-00002.safetensors": {
                expert: torch.zeros(2, 4, 32, dtype=torch.bfloat16),
                "model.llm.layers.0.mlp.gate.bias": torch.zeros(2),
            },
            "model-00002-of-00002.safetensors": {
                "model.llm.embed.weight": torch.zeros(8, 4, dtype=torch.bfloat16)
            },
        },
        groups,
    )

    Inkling2Bridge().postprocess_hf_export_weights(tmp_path / "export")

    config = json.loads((tmp_path / "export" / "hf_quant_config.json").read_text())
    assert config["model"]["parameter_groups"] == [
        {
            "compute_dtype": "float32",
            "output_dtype": "float32",
            "tensors": ["model.llm.layers.0.mlp.gate.bias"],
            **_PLAIN,
        },
        {
            "compute_dtype": "bfloat16",
            "output_dtype": "bfloat16",
            "tensors": ["model.llm.embed.weight", expert],
            **_PLAIN,
        },
    ]
    assert config["quant_method"] == "inkling2"
    # The recorded version tells Transformers that the BF16 experts are not quantized.
    assert (tmp_path / "export" / "config.json").read_text() == _transformers_json(_SAVED_HF_CONFIG)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_postprocess_keeps_a_quantized_export_in_the_release_format(tmp_path, fmt):
    expert = "model.llm.layers.0.mlp.experts.w13_weight"
    if fmt == "nvfp4":
        group = _NVFP4_GROUP
        tensors = {
            expert: torch.zeros(2, 4, 16, dtype=torch.uint8),
            f"{expert}_scale": torch.zeros(2, 4, 2).to(torch.float8_e4m3fn),
            f"{expert}_amax": torch.ones(2),
            f"{expert}_outer_scale_denominator": torch.ones(1),
        }
    else:
        group = _MXFP8_GROUP
        tensors = {
            expert: torch.zeros(2, 4, 32).to(torch.float8_e4m3fn),
            f"{expert}_scale": torch.zeros(2, 4, 1, dtype=torch.uint8),
        }
    _write_export(
        tmp_path / "export", {"model.safetensors": tensors}, [{**group, "tensors": [expert]}]
    )
    before = (tmp_path / "export" / "hf_quant_config.json").read_bytes()

    Inkling2Bridge().postprocess_hf_export_weights(tmp_path / "export")

    assert (tmp_path / "export" / "hf_quant_config.json").read_bytes() == before
    # Without the version, as the release's config.json, which Transformers loads with the release's quantization.
    release_like = {
        key: value for key, value in _SAVED_HF_CONFIG.items() if key != "transformers_version"
    }
    assert (tmp_path / "export" / "config.json").read_text() == _transformers_json(release_like)
