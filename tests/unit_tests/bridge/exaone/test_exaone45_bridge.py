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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/exaone45/test_exaone45_bridge.py
# Source license: Apache-2.0.

"""Unit tests for the EXAONE 4.5 bridge: config mapping, export config, weight mappings and specs."""

from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from transformers import Exaone4_5_ForConditionalGeneration
from transformers.models.exaone4_5.configuration_exaone4_5 import (
    Exaone4_5_Config,
    Exaone4_5_VisionConfig,
)

from megatron.bridge.conversion.model_bridge import get_model_bridge
from megatron.bridge.conversion.param_mapping import AutoMapping
from megatron.bridge.models import AutoBridge
from megatron.bridge.models.common.layers import TERowParallelLinearLayerNorm
from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.bridge.models.exaone.exaone45.exaone45_bridge import Exaone45Bridge
from megatron.bridge.models.exaone.exaone45.exaone45_config import Exaone45ModelConfig
from megatron.bridge.models.exaone.exaone45.modeling.exaone45_layer_spec import (
    exaone_45_mtp_block_spec,
    exaone_45_transformer_layer_spec,
)
from megatron.bridge.models.exaone.exaone45.modeling.transformer_config import (
    get_vision_model_config,
)
from megatron.core.transformer import TransformerLayer
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.training.models import FreezeConfig

_LLAMA3_ROPE = {
    "rope_type": "llama3",
    "rope_theta": 1000000.0,
    "factor": 16.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 8192,
}

_TEXT_CONFIG = {
    "model_type": "exaone4",
    "vocab_size": 1024,
    "hidden_size": 256,
    "intermediate_size": 768,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-5,
    "sliding_window": 1024,
    "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
    "rope_parameters": _LLAMA3_ROPE,
    "num_nextn_predict_layers": 1,
    "mtp_loss_scaling_factor": 0.2,
    "mtp_share_layers": False,
    "dtype": "bfloat16",
}

_VISION_CONFIG = {
    "depth": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 8,
    "num_key_value_heads": 4,
    "out_hidden_size": 256,
    "fullatt_block_indexes": [1],
}

# The configuration of LGAI-EXAONE/EXAONE-4.5-33B at revision 570aa4b1.
_RELEASE_CONFIG = {
    "architectures": ["Exaone4_5_ForConditionalGeneration"],
    "image_token_id": 67,
    "model_type": "exaone4_5",
    "text_config": {
        "_num_mtp_layers": 1,
        "architectures": ["Exaone4ForCausalLM"],
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "dtype": "bfloat16",
        "eos_token_id": 53,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "initializer_range": 0.02,
        "intermediate_size": 27392,
        "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
        "max_position_embeddings": 262144,
        "num_nextn_predict_layers": 1,
        "mtp_loss_scaling_factor": 0.05,
        "mtp_share_layers": True,
        "model_type": "exaone4_5_text",
        "num_attention_heads": 40,
        "num_hidden_layers": 64,
        "num_key_value_heads": 8,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-05,
        "rope_scaling": _LLAMA3_ROPE,
        "sliding_window": 4096,
        "sliding_window_pattern": "LLLG",
        "use_cache": True,
        "vocab_size": 153600,
    },
    "tie_word_embeddings": False,
    "transformers_version": "5.3.0.dev0",
    "video_token_id": 68,
    "vision_config": {
        "depth": 28,
        "dtype": "bfloat16",
        "fullatt_block_indexes": [6, 13, 20, 27],
        "hidden_act": "silu",
        "hidden_size": 2048,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 5120,
        "model_type": "exaone4_5_vision",
        "num_heads": 32,
        "num_key_value_heads": 8,
        "out_hidden_size": 5120,
        "patch_size": 14,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "tokens_per_second": 2,
        "window_size": 112,
    },
    "vision_end_token_id": 74,
    "vision_start_token_id": 73,
    "vision_token_id": 67,
    "vocab_size": 153600,
}
_RELEASE_CONFIG["text_config"]["layer_types"] = _RELEASE_CONFIG["text_config"]["layer_types"] * 16


def _hf_config(*, tie_word_embeddings: bool = False, **text_overrides) -> Exaone4_5_Config:
    return Exaone4_5_Config(
        architectures=["Exaone4_5_ForConditionalGeneration"],
        text_config={**_TEXT_CONFIG, **text_overrides},
        vision_config=dict(_VISION_CONFIG),
        tie_word_embeddings=tie_word_embeddings,
        image_token_id=67,
        video_token_id=68,
        vision_start_token_id=73,
        vision_end_token_id=74,
        vision_token_id=67,
    )


def _bridge(hf_config: Exaone4_5_Config) -> Exaone45Bridge:
    bridge = Exaone45Bridge()
    bridge.hf_config = hf_config
    return bridge


def _mapping_names(bridge: Exaone45Bridge) -> set[str]:
    return {mapping.megatron_param for mapping in bridge.mapping_registry().mappings}


def _write_run_config(model_config: Exaone45ModelConfig, path) -> None:
    """Write ``model_config`` to run_config.yaml as MLM's checkpoint saver does."""
    from megatron.bridge.conversion import checkpoint as checkpoint_module
    from megatron.training.config import (
        CheckpointConfig,
        InferenceConfigContainer,
        InferenceSetupConfig,
    )

    run_config = InferenceConfigContainer(
        model=model_config,
        inference=InferenceSetupConfig(),
        checkpoint=CheckpointConfig(save=str(path), save_optim=False, save_rng=False),
    )
    run_config.to_yaml(checkpoint_module.get_checkpoint_run_config_filename(str(path)))


def _exported_config(
    model_config: Exaone45ModelConfig, reference: Exaone4_5_Config, tmp_path
) -> dict:
    """The HF config the CLI export synthesizes for ``model_config`` against ``reference``."""
    from megatron.bridge.conversion import checkpoint as checkpoint_module

    checkpoint, hf_path = tmp_path / "checkpoint", tmp_path / "hf"
    checkpoint.mkdir()
    reference.save_pretrained(hf_path)
    _write_run_config(model_config, checkpoint)
    # The loader expects a torch_dist checkpoint; this test only exercises its config path.
    with patch.object(
        checkpoint_module.dist_checkpointing, "check_is_distributed_checkpoint", return_value=True
    ):
        bridge = AutoBridge.from_auto_config(str(checkpoint), str(hf_path))
    # A config-only bridge holds the synthesized HF config itself, named after the reference path.
    exported = bridge.hf_pretrained.to_dict()
    assert exported.pop("_name_or_path") == str(hf_path)
    return exported


class TestExaone45Registration:
    def test_autobridge_selects_the_exaone45_bridge(self):
        config = _hf_config()

        assert AutoBridge.supports(config)
        assert isinstance(
            get_model_bridge(Exaone4_5_ForConditionalGeneration, hf_config=config), Exaone45Bridge
        )

    def test_post_norm_projections_convert_as_row_parallel(self):
        # o_proj and down_proj live in TERowParallelLinearLayerNorm; without the registration, the
        # "Norm" in its name would make AutoMapping replicate them instead of splitting their input dim.
        assert "TERowParallelLinearLayerNorm" in AutoMapping._MODULE_TYPE_REGISTRY["row"]
        # AutoMapping detects the parallelism from the module's class name.
        module = type(TERowParallelLinearLayerNorm.__name__, (torch.nn.Module,), {})()
        mapping = AutoMapping(
            megatron_param="language_model.decoder.layers.0.self_attention.linear_proj.weight",
            hf_param="model.language_model.layers.0.self_attn.o_proj.weight",
        )

        assert mapping._detect_parallelism_type(module) == "row"


class TestExaone45ModelConfig:
    def test_model_config_maps_text_vision_and_mtp_fields(self):
        hf_config = _hf_config()

        model_config = Exaone45Bridge().hf_config_to_model_config(hf_config)

        assert type(model_config) is Exaone45ModelConfig
        assert type(model_config.transformer) is TransformerConfig
        assert model_config.transformer_layer_spec is exaone_45_transformer_layer_spec
        assert (model_config.num_layers, model_config.hidden_size) == (4, 256)
        assert (model_config.ffn_hidden_size, model_config.num_attention_heads) == (768, 8)
        assert model_config.num_query_groups == 2
        assert model_config.activation_func is F.silu
        assert model_config.normalization == "RMSNorm"
        assert model_config.gated_linear_unit is True
        assert model_config.qk_layernorm is True
        assert model_config.add_bias_linear is False
        assert model_config.add_qkv_bias is False
        assert model_config.masked_softmax_fusion is True
        assert model_config.params_dtype is torch.bfloat16
        assert model_config.share_embeddings_and_output_weights is False
        assert model_config.position_embedding_type == "rope"
        assert model_config.rotary_base == 1000000.0
        assert model_config.rope_scaling is True
        assert model_config.rope_scaling_factor == 16.0
        assert model_config.no_rope_freq == [0, 0, 0, 1]
        assert model_config.window_attn_skip_freq == [1, 1, 1, 0]
        assert model_config.window_size == (1023, 0)
        assert model_config.moe_layer_freq == [0, 0, 0, 0]
        assert model_config.mtp_num_layers == 1
        assert model_config.mtp_loss_scaling_factor == 0.2
        assert model_config.mtp_use_repeated_layer is False
        assert model_config.vision_config is hf_config.vision_config
        assert model_config.vision_config.dtype is torch.bfloat16
        assert model_config.language_max_sequence_length == 4096
        assert (model_config.image_token_id, model_config.video_token_id) == (67, 68)
        assert (model_config.vision_start_token_id, model_config.vision_end_token_id) == (73, 74)
        assert model_config.autocast_dtype is None
        assert model_config.attention_softmax_in_fp32 is True
        assert model_config.gradient_accumulation_fusion is False
        assert model_config.bias_activation_fusion is False
        assert model_config.bias_dropout_fusion is False
        assert model_config.apply_rope_fusion is False

    def test_release_config_maps_to_the_33b_decoder(self):
        model_config = Exaone45Bridge().hf_config_to_model_config(
            Exaone4_5_Config(**_RELEASE_CONFIG)
        )

        assert (model_config.num_layers, model_config.hidden_size) == (64, 5120)
        assert (model_config.num_attention_heads, model_config.num_query_groups) == (40, 8)
        assert model_config.window_size == (4095, 0)
        assert model_config.window_attn_skip_freq == [1, 1, 1, 0] * 16
        assert model_config.no_rope_freq == [0, 0, 0, 1] * 16
        assert (model_config.rope_scaling, model_config.rope_scaling_factor) == (True, 16.0)
        assert model_config.mtp_num_layers == 1
        assert model_config.mtp_use_repeated_layer is True
        assert model_config.language_max_sequence_length == 262144
        assert model_config.vocab_size == 153600

    def test_default_rope_has_no_scaling(self):
        model_config = Exaone45Bridge().hf_config_to_model_config(
            _hf_config(rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
        )

        assert model_config.rotary_base == 10000.0
        assert model_config.rope_scaling is False

    @pytest.mark.parametrize(
        "rope_parameters",
        [
            {"rope_type": "linear", "rope_theta": 10000.0, "factor": 2.0},
            {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0},
        ],
        ids=["linear", "yarn"],
    )
    def test_rope_types_megatron_core_cannot_apply_raise(self, rope_parameters):
        with pytest.raises(ValueError, match="Unsupported RoPE type"):
            Exaone45Bridge().hf_config_to_model_config(_hf_config(rope_parameters=rope_parameters))

    def test_llama3_values_megatron_core_cannot_apply_raise(self):
        rope_parameters = {**_LLAMA3_ROPE, "original_max_position_embeddings": 4096}

        with pytest.raises(ValueError, match="Unsupported llama3 RoPE scaling values"):
            Exaone45Bridge().hf_config_to_model_config(_hf_config(rope_parameters=rope_parameters))

    def test_full_attention_without_sliding_window_keeps_rope_on_every_layer(self):
        # Transformers' Exaone4_5_Attention applies RoPE when sliding_window is None or the layer slides.
        model_config = Exaone45Bridge().hf_config_to_model_config(
            _hf_config(layer_types=["full_attention"] * 4, sliding_window=None)
        )

        assert model_config.no_rope_freq == [0, 0, 0, 0]
        assert model_config.window_attn_skip_freq == [0, 0, 0, 0]
        assert model_config.window_size is None

    def test_full_attention_with_a_sliding_window_drops_rope_on_every_layer(self):
        # Transformers skips RoPE on global layers whenever sliding_window is set.
        model_config = Exaone45Bridge().hf_config_to_model_config(
            _hf_config(layer_types=["full_attention"] * 4, sliding_window=8)
        )

        assert model_config.no_rope_freq == [1, 1, 1, 1]
        # The window is kept, and window_attn_skip_freq applies it to no layer.
        assert model_config.window_attn_skip_freq == [0, 0, 0, 0]
        assert model_config.window_size == (7, 0)
        model_config.finalize()

    @pytest.mark.parametrize("tie_word_embeddings", [True, False])
    def test_weight_tying_follows_the_top_level_config(self, tie_word_embeddings):
        hf_config = _hf_config(tie_word_embeddings=tie_word_embeddings)
        hf_config.text_config.tie_word_embeddings = not tie_word_embeddings

        model_config = Exaone45Bridge().hf_config_to_model_config(hf_config)

        assert model_config.share_embeddings_and_output_weights is tie_word_embeddings

    @pytest.mark.parametrize(
        "overrides",
        [{"context_parallel_size": 2}, {"dynamic_context_parallel": True}],
        ids=["cp2", "dynamic_cp"],
    )
    def test_finalize_rejects_context_parallelism(self, overrides):
        model_config = Exaone45Bridge().hf_config_to_model_config(_hf_config())
        for name, value in overrides.items():
            setattr(model_config, name, value)

        with pytest.raises(ValueError, match="does not support context parallelism"):
            model_config.finalize()

    def test_finalize_accepts_tensor_and_pipeline_parallelism(self):
        model_config = Exaone45Bridge().hf_config_to_model_config(_hf_config())
        model_config.tensor_model_parallel_size = 2
        model_config.pipeline_model_parallel_size = 2

        model_config.finalize()

        assert model_config.autocast_dtype is torch.bfloat16

    def test_model_config_round_trips_through_its_dict(self):
        model_config = Exaone45Bridge().hf_config_to_model_config(_hf_config())
        model_config.freeze = FreezeConfig(target_modules=["vision_model"])

        data = model_config.as_dict()
        restored = Exaone45ModelConfig.from_dict(data)

        # Transformers configs are dataclasses; as_dict leaves this one for its own to_dict/from_dict.
        assert data["vision_config"] is model_config.vision_config
        assert isinstance(restored, Exaone45ModelConfig)
        assert restored.transformer_layer_spec is exaone_45_transformer_layer_spec
        assert isinstance(restored.vision_config, Exaone4_5_VisionConfig)
        assert restored.vision_config.to_dict() == model_config.vision_config.to_dict()
        for name in (
            "language_max_sequence_length",
            "image_token_id",
            "freeze",
            "no_rope_freq",
            "window_attn_skip_freq",
            "rope_scaling_factor",
            "mtp_num_layers",
        ):
            assert getattr(restored, name) == getattr(model_config, name), name
        assert tuple(restored.window_size) == model_config.window_size

    def test_run_config_reloads_the_model_config(self, tmp_path):
        from megatron.bridge.conversion import checkpoint as checkpoint_module

        model_config = Exaone45Bridge().hf_config_to_model_config(_hf_config())
        _write_run_config(model_config, tmp_path)
        # The loader expects a torch_dist checkpoint; this test only exercises its config path.
        with patch.object(
            checkpoint_module.dist_checkpointing,
            "check_is_distributed_checkpoint",
            return_value=True,
        ):
            restored, _ = checkpoint_module.load_model_config(tmp_path)

        assert isinstance(restored, Exaone45ModelConfig)
        assert restored.transformer_layer_spec is exaone_45_transformer_layer_spec
        assert isinstance(restored.vision_config, Exaone4_5_VisionConfig)
        assert restored.vision_config.to_dict() == model_config.vision_config.to_dict()
        for name in (
            "num_layers",
            "window_attn_skip_freq",
            "no_rope_freq",
            "mtp_num_layers",
            "rope_scaling_factor",
            "language_max_sequence_length",
            "activation_func",
            "params_dtype",
        ):
            assert getattr(restored, name) == getattr(model_config, name), name


class TestExaone45ExportConfig:
    """The HF config a CLI export synthesizes from a checkpoint's run config and a reference."""

    def test_export_reproduces_the_release_config(self, tmp_path):
        reference = Exaone4_5_Config(**_RELEASE_CONFIG)
        model_config = Exaone45Bridge().hf_config_to_model_config(
            Exaone4_5_Config(**_RELEASE_CONFIG)
        )
        model_config.finalize()

        exported = _exported_config(model_config, reference, tmp_path)

        expected = reference.to_dict()
        expected.pop("_name_or_path")
        assert exported == expected

    def test_export_writes_changed_language_settings_under_text_config(self, tmp_path):
        reference = Exaone4_5_Config(**_RELEASE_CONFIG)
        model_config = Exaone45Bridge().hf_config_to_model_config(
            Exaone4_5_Config(**_RELEASE_CONFIG)
        )
        model_config.num_layers = 2
        model_config.window_attn_skip_freq = [1, 0]
        model_config.no_rope_freq = [0, 1]
        model_config.window_size = (2047, 0)
        model_config.mtp_num_layers = None
        model_config.rope_scaling = False
        model_config.rotary_base = 500000.0
        model_config.language_max_sequence_length = 32768
        model_config.image_token_id = 70

        exported = _exported_config(model_config, reference, tmp_path)

        text_config = exported["text_config"]
        assert text_config["num_hidden_layers"] == 2
        assert text_config["layer_types"] == ["sliding_attention", "full_attention"]
        assert text_config["sliding_window"] == 2048
        assert text_config["num_nextn_predict_layers"] == 0
        assert text_config["max_position_embeddings"] == 32768
        assert text_config["rope_parameters"] == {"rope_type": "default", "rope_theta": 500000.0}
        assert exported["image_token_id"] == 70
        assert exported["vision_config"]["depth"] == 28

    def test_export_keeps_the_sliding_window_when_every_layer_is_global(self, tmp_path):
        hf_config = _hf_config(layer_types=["full_attention"] * 4, sliding_window=8)
        model_config = Exaone45Bridge().hf_config_to_model_config(hf_config)
        model_config.finalize()

        exported = _exported_config(model_config, hf_config, tmp_path)

        assert exported["text_config"]["layer_types"] == ["full_attention"] * 4
        assert exported["text_config"]["sliding_window"] == 8
        # Importing the export gives the same layout: global layers without RoPE.
        reimported = Exaone45Bridge().hf_config_to_model_config(Exaone4_5_Config(**exported))
        assert reimported.no_rope_freq == [1, 1, 1, 1]
        assert reimported.window_attn_skip_freq == [0, 0, 0, 0]
        assert reimported.window_size == (7, 0)

    def test_export_rejects_a_rope_layout_transformers_cannot_describe(self):
        model_config = Exaone45Bridge().hf_config_to_model_config(_hf_config())
        model_config.no_rope_freq = [0, 0, 0, 0]

        with pytest.raises(ValueError, match="applies RoPE to the sliding-window layers only"):
            Exaone45Bridge.megatron_to_hf_config(model_config)


class TestExaone45Mappings:
    @pytest.mark.parametrize("tie_word_embeddings", [True, False])
    def test_output_mapping_follows_top_level_weight_tying(self, tie_word_embeddings):
        hf_config = _hf_config(tie_word_embeddings=tie_word_embeddings)
        hf_config.text_config.tie_word_embeddings = not tie_word_embeddings

        mapping = (
            _bridge(hf_config)
            .mapping_registry()
            .megatron_to_hf_lookup("language_model.output_layer.weight")
        )

        expected = (
            "model.language_model.embed_tokens.weight" if tie_word_embeddings else "lm_head.weight"
        )
        assert mapping.hf_param == expected

    @pytest.mark.parametrize("mtp_num_layers", [0, None])
    def test_mtp_mappings_follow_the_mtp_layer_count(self, mtp_num_layers):
        names = _mapping_names(_bridge(_hf_config(num_nextn_predict_layers=mtp_num_layers)))
        assert not any(".mtp." in name for name in names)

        names = _mapping_names(_bridge(_hf_config(num_nextn_predict_layers=1)))
        assert "language_model.mtp.layers.0.enorm.weight" in names
        assert (
            "language_model.mtp.layers.*.mtp_model_layer.self_attention.linear_qkv.weight" in names
        )
        assert (
            "language_model.mtp.layers.*.mtp_model_layer.self_attention.linear_proj.post_layernorm.weight"
            in names
        )

    def test_mapping_registry_contains_vision_and_language_mappings(self):
        registry = _bridge(_hf_config()).mapping_registry()

        def megatron_name(hf_name: str) -> str:
            return registry.hf_to_megatron_lookup(hf_name).megatron_param

        assert (
            megatron_name("model.language_model.layers.0.self_attn.q_proj.weight")
            == "language_model.decoder.layers.0.self_attention.linear_qkv.weight"
        )
        assert (
            megatron_name("model.visual.blocks.0.attn.qkv.weight")
            == "vision_model.decoder.layers.0.self_attention.linear_qkv.weight"
        )
        assert (
            megatron_name("model.visual.patch_embed.proj.weight")
            == "vision_model.patch_embed.proj.weight"
        )
        assert (
            megatron_name("model.language_model.layers.0.post_attention_layernorm.weight")
            == "language_model.decoder.layers.0.self_attention.linear_proj.post_layernorm.weight"
        )
        assert (
            megatron_name("model.language_model.layers.0.post_feedforward_layernorm.weight")
            == "language_model.decoder.layers.0.mlp.linear_fc2.post_layernorm.weight"
        )
        assert megatron_name("mtp.fc.weight") == "language_model.mtp.layers.0.eh_proj.weight"


class TestExaone45Specs:
    @patch("megatron.core.models.gpt.gpt_layer_specs.get_gpt_mtp_block_spec")
    def test_mtp_block_spec_wraps_the_exaone_layer_in_a_block_spec(self, get_gpt_mtp_block_spec):
        config = TransformerConfig(
            num_layers=2, hidden_size=64, num_attention_heads=4, mtp_num_layers=1
        )
        expected = Mock()
        get_gpt_mtp_block_spec.return_value = expected

        result = exaone_45_mtp_block_spec(config, vp_stage=2, pp_rank=1)

        assert result is expected
        block_spec = get_gpt_mtp_block_spec.call_args.args[1]
        assert isinstance(block_spec, TransformerBlockSubmodules)
        layer_spec = block_spec.layer_specs[0]
        assert layer_spec.module is TransformerLayer
        assert (
            layer_spec.submodules.self_attention.submodules.linear_proj
            is TERowParallelLinearLayerNorm
        )
        assert layer_spec.submodules.mlp.submodules.linear_fc2 is TERowParallelLinearLayerNorm
        get_gpt_mtp_block_spec.assert_called_once_with(
            config, block_spec, use_transformer_engine=True, vp_stage=2, pp_rank=1
        )

    def test_mtp_block_spec_is_none_without_mtp(self):
        config = TransformerConfig(num_layers=2, hidden_size=64, num_attention_heads=4)

        assert exaone_45_mtp_block_spec(config) is None


class TestExaone45VisionConfig:
    def _language_config(self, **overrides) -> TransformerConfig:
        return TransformerConfig(
            num_layers=2,
            hidden_size=64,
            ffn_hidden_size=128,
            num_attention_heads=4,
            num_query_groups=2,
            **overrides,
        )

    def test_vision_config_uses_hf_attention_dimensions(self):
        vision_config = Exaone4_5_VisionConfig(hidden_size=64, num_heads=8, num_key_value_heads=4)

        config = get_vision_model_config(vision_config, self._language_config())

        assert config.kv_channels == 8
        assert isinstance(config.kv_channels, int)
        assert config.num_query_groups == 4

    def test_vision_config_inherits_language_attention_backend(self):
        vision_config = Exaone4_5_VisionConfig(hidden_size=64, num_heads=8, num_key_value_heads=4)
        language_config = self._language_config(
            attention_backend=AttnBackend.flash, flash_attention_version=3
        )

        config = get_vision_model_config(vision_config, language_config)

        assert config.attention_backend == AttnBackend.flash
        assert config.flash_attention_version == 3

    def test_vision_norms_use_the_hf_epsilon(self):
        # Exaone4_5_VisionBlock and Exaone4_5_PatchMerger build their RMSNorms with eps=1e-6.
        vision_config = Exaone4_5_VisionConfig(hidden_size=64, num_heads=8, num_key_value_heads=4)

        config = get_vision_model_config(vision_config, self._language_config())

        assert config.normalization == "RMSNorm"
        assert config.layernorm_epsilon == 1e-6
