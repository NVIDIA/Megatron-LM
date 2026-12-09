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

# The provider tests adapted here are from
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/tests/unit_tests/models/diffusion_gemma/test_diffusion_gemma_bridge.py
# Source license: Apache-2.0.

"""Unit tests for the builder-backed DiffusionGemma config and builder.

Megatron Bridge builds DiffusionGemma only through ``DiffusionGemmaModelProvider``. These tests cover
the config and builder that take its place.
"""

import dataclasses
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from transformers import DiffusionGemmaConfig, Gemma4Config

from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_bridge import (
    DiffusionGemmaBridge,
    _normalized_diffusion_config,
)
from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_builder import (
    DiffusionGemmaModelBuilder,
)
from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_config import (
    DiffusionGemmaModelConfig,
    DiffusionGemmaTransformerConfig,
)
from megatron.bridge.models.gemma.gemma4_builder import Gemma4ModelBuilder, gemma4_moe_layer_spec
from megatron.bridge.models.gemma.gemma_vl.gemma4_vl_bridge import Gemma4VLBridge
from megatron.bridge.models.gemma.gemma_vl.gemma4_vl_config import Gemma4VLModelConfig

pytestmark = pytest.mark.unit

_BUILDER_MODULE = "megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_builder"

_TEXT_CONFIG = {
    "vocab_size": 2048,
    "hidden_size": 256,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "head_dim": 64,
    "global_head_dim": 128,
    "num_global_key_value_heads": 2,
    "max_position_embeddings": 4096,
    "sliding_window": 16,
    "layer_types": ["sliding_attention", "full_attention"],
    "use_bidirectional_attention": "vision",
    "num_experts": 4,
    "top_k_experts": 2,
    "moe_intermediate_size": 64,
    "rope_parameters": {
        "full_attention": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 1_000_000.0,
            "rope_type": "proportional",
        },
        "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"},
    },
    "final_logit_softcapping": 30.0,
}

_VISION_CONFIG = {
    "model_type": "gemma4_vision",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 16,
    "patch_size": 4,
    "pooling_kernel_size": 2,
    "position_embedding_size": 256,
    "standardize": True,
}


def _hf_config(**overrides) -> DiffusionGemmaConfig:
    """A two-layer DiffusionGemma config with the public 26B-A4B checkpoint's layout."""
    kwargs = dict(
        architectures=["DiffusionGemmaForBlockDiffusion"],
        image_token_id=2000,
        boi_token_id=2001,
        eoi_token_id=2002,
        canvas_length=16,
        text_config=dict(_TEXT_CONFIG),
        vision_config=dict(_VISION_CONFIG),
    )
    kwargs.update(overrides)
    return DiffusionGemmaConfig(**kwargs)


def _write_and_load_run_config(model_config, path):
    """Write ``model_config`` to run_config.yaml as MLM's checkpoint saver does, then load it back."""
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
    # The loader expects a torch_dist checkpoint; this test only exercises its config path.
    with patch.object(
        checkpoint_module.dist_checkpointing, "check_is_distributed_checkpoint", return_value=True
    ):
        loaded, _ = checkpoint_module.load_model_config(path)
    return loaded


def _field_values(config) -> dict:
    return {field.name: getattr(config, field.name) for field in dataclasses.fields(config)}


class TestDiffusionGemmaModelConfigFromHF:
    def test_config_types(self):
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config())

        assert type(model_config) is DiffusionGemmaModelConfig
        assert type(model_config.transformer) is DiffusionGemmaTransformerConfig
        assert isinstance(model_config, Gemma4VLModelConfig)
        assert model_config.get_builder_cls() is DiffusionGemmaModelBuilder

    def test_auto_bridge_selects_the_diffusion_gemma_bridge(self):
        from megatron.bridge.models import AutoBridge

        bridge = AutoBridge.from_hf_config(_hf_config())

        assert type(bridge._model_bridge) is DiffusionGemmaBridge
        assert type(bridge.get_model_config()) is DiffusionGemmaModelConfig

    def test_diffusion_gemma_settings(self):
        hf_config = _hf_config()
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(hf_config)

        assert model_config.canvas_length == 16
        assert model_config.freeze_self_conditioning is False
        assert model_config.global_image_bidirectional_attention is True
        assert model_config.moe_router_dtype == "fp32"
        assert model_config.moe_aux_loss_coeff == 0.0
        assert model_config.audio_config is None
        assert model_config.audio_token_id is None
        assert model_config.video_token_id is None
        assert model_config.image_token_id == 2000
        # The Gemma 4 MoE language model, with DiffusionGemma's implicit settings made explicit.
        assert model_config.transformer_layer_spec is gemma4_moe_layer_spec
        assert model_config.scatter_embedding_sequence_parallel is False
        assert model_config.num_moe_experts == 4
        assert model_config.attention_k_eq_v is True
        assert model_config.num_global_key_value_heads == 2
        assert model_config.text_config.enable_moe_block is True
        assert model_config.text_config.attention_k_eq_v is True
        # The caller's Hugging Face config is left as it was.
        assert not hasattr(hf_config.text_config, "enable_moe_block")

    def test_gemma4_vision_language_config_plus_diffusion_settings(self):
        """Every other field has the value the Gemma 4 vision-language MoE config gets."""
        hf_config = _hf_config()
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(hf_config)
        gemma4_config = Gemma4VLBridge().hf_config_to_model_config(
            _normalized_diffusion_config(hf_config)
        )

        def differences(ours, theirs, skip):
            theirs = _field_values(theirs)
            return {
                name: (value, theirs[name])
                for name, value in _field_values(ours).items()
                if name not in skip and name in theirs and value != theirs[name]
            }

        assert differences(
            model_config.transformer,
            gemma4_config.transformer,
            skip={"text_config", "vision_config"},
        ) == {"moe_aux_loss_coeff": (0.0, 0.001), "audio_token_id": (None, 258_881)}
        assert differences(model_config, gemma4_config, skip={"transformer"}) == {
            "video_token_id": (None, 258_884)
        }
        assert {field.name for field in dataclasses.fields(model_config.transformer)} - {
            field.name for field in dataclasses.fields(gemma4_config.transformer)
        } == {
            "global_image_bidirectional_attention",
            "final_logit_softcapping_in_fp32",
            "per_layer_type_attention_mask",
        }
        assert {field.name for field in dataclasses.fields(model_config)} - {
            field.name for field in dataclasses.fields(gemma4_config)
        } == {
            "canvas_length",
            "freeze_self_conditioning",
            "diffusion_loss_variant",
            "diffusion_noise_min",
            "diffusion_noise_max",
            "diffusion_weight_clip",
            "diffusion_self_conditioning_prob",
            "diffusion_self_conditioning_shared_draw",
            "diffusion_decoder_loss_weight",
            "diffusion_encoder_loss_weight",
        }
        assert model_config.text_config.to_dict() == gemma4_config.text_config.to_dict()
        assert model_config.vision_config.to_dict() == gemma4_config.vision_config.to_dict()

    def test_canvas_length_defaults_to_the_hf_default(self):
        hf_config = _hf_config()
        del hf_config.canvas_length
        assert DiffusionGemmaBridge().hf_config_to_model_config(hf_config).canvas_length == 256

    def test_rejects_other_checkpoints(self):
        hf_config = Gemma4Config(
            text_config={**_TEXT_CONFIG, "enable_moe_block": True}, vision_config=_VISION_CONFIG
        )
        with pytest.raises(ValueError, match="Expected model_type='diffusion_gemma'"):
            DiffusionGemmaBridge().hf_config_to_model_config(hf_config)

    def test_flat_overrides_route_to_their_owner(self):
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config())

        model_config.canvas_length = 32
        model_config.freeze_self_conditioning = True
        model_config.global_image_bidirectional_attention = False

        assert "canvas_length" not in vars(model_config.transformer)
        assert "freeze_self_conditioning" not in vars(model_config.transformer)
        assert model_config.transformer.global_image_bidirectional_attention is False
        # Megatron Bridge's provider sets num_kv_shared_layers; the MoE config has no such field.
        with pytest.raises(AttributeError):
            model_config.num_kv_shared_layers = 0

    @pytest.mark.parametrize(
        "settings",
        [
            {
                "recompute_granularity": "full",
                "recompute_method": "uniform",
                "recompute_num_layers": 1,
            },
            {"recompute_granularity": "selective", "recompute_modules": ["core_attn"]},
            {"recompute_granularity": "selective", "recompute_modules": None},
            {"recompute_granularity": "selective", "recompute_modules": ["moe_act"]},
        ],
        ids=["full", "core-attn", "default-selective", "moe-act"],
    )
    def test_finalize_accepts_recompute(self, settings):
        """The single-pass forward replays exactly under any recompute."""
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config())
        for name, value in settings.items():
            setattr(model_config, name, value)

        model_config.finalize()

        assert model_config.transformer.recompute_granularity == settings["recompute_granularity"]

    @pytest.mark.parametrize(
        "settings",
        [{"pipeline_model_parallel_size": 2}, {"context_parallel_size": 2}],
        ids=["pp2", "cp2"],
    )
    def test_finalize_rejects_pipeline_and_context_parallelism(self, settings):
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config())
        for name, value in settings.items():
            setattr(model_config, name, value)

        with pytest.raises(ValueError, match="neither pipeline nor context parallelism"):
            model_config.finalize()

    @pytest.mark.parametrize(
        "settings, match",
        [
            ({"moe_expert_capacity_factor": 1.0}, "token dropping"),
            ({"moe_router_load_balancing_type": "sinkhorn"}, "sinkhorn"),
            ({"moe_router_load_balancing_type": ["quantile_balancing"]}, "quantile_balancing"),
        ],
        ids=["capacity", "sinkhorn", "quantile"],
    )
    def test_finalize_rejects_routing_that_depends_on_other_tokens(self, settings, match):
        """The single pass routes clean targets with the noisy canvas; routing must be per token."""
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config())
        assert model_config.transformer.moe_expert_capacity_factor is None
        for name, value in settings.items():
            setattr(model_config, name, value)

        with pytest.raises(ValueError, match=match):
            model_config.finalize()

    def test_single_pass_settings_default_on(self):
        transformer = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config()).transformer
        assert transformer.per_layer_type_attention_mask is True
        assert transformer.final_logit_softcapping_in_fp32 is True

    def test_checkpoint_run_config_reload(self, tmp_path):
        """A config saved to run_config.yaml reloads as the same config and exports identically."""
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config())
        model_config.freeze_self_conditioning = True

        loaded = _write_and_load_run_config(model_config, tmp_path)

        assert type(loaded) is DiffusionGemmaModelConfig
        assert type(loaded.transformer) is DiffusionGemmaTransformerConfig
        assert loaded.get_builder_cls() is DiffusionGemmaModelBuilder
        assert loaded.transformer_layer_spec is gemma4_moe_layer_spec
        assert loaded.canvas_length == 16
        assert loaded.freeze_self_conditioning is True
        assert loaded.global_image_bidirectional_attention is True
        assert loaded.audio_config is None
        for name in ("vision_config", "text_config"):
            assert type(getattr(loaded, name)) is type(getattr(model_config, name))
        assert loaded.vision_config.to_dict() == model_config.vision_config.to_dict()
        # Transformers' DiffusionGemmaTextConfig moves num_global_key_value_heads into
        # per_layer_config when it is constructed, so only the normalized live config has the
        # attribute. The model reads neither from the text config.
        reloaded_text = loaded.text_config.to_dict()
        live_text = model_config.text_config.to_dict()
        assert live_text.pop("num_global_key_value_heads") == 2
        assert reloaded_text == live_text
        assert DiffusionGemmaBridge.megatron_to_hf_config(
            loaded
        ) == DiffusionGemmaBridge.megatron_to_hf_config(model_config)
        # Serialization leaves the live config untouched.
        assert model_config.text_config is not None and model_config.vision_config is not None

    def test_export_config_converts_back_to_the_same_model_config(self):
        hf_config = _hf_config()
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(hf_config)

        exported = DiffusionGemmaBridge.megatron_to_hf_config(model_config)

        assert exported["architectures"] == ["DiffusionGemmaForBlockDiffusion"]
        assert exported["model_type"] == "diffusion_gemma"
        assert exported["canvas_length"] == 16
        assert exported["text_config"]["model_type"] == "diffusion_gemma_text"
        assert not {"enable_moe_block", "attention_k_eq_v"} & set(exported["text_config"])
        assert not {"audio_config", "audio_token_id", "video_token_id"} & set(exported)
        reconverted = DiffusionGemmaBridge().hf_config_to_model_config(
            DiffusionGemmaConfig(**exported)
        )
        assert (
            _field_values(reconverted.transformer).keys()
            == _field_values(model_config.transformer).keys()
        )
        for name, value in _field_values(model_config.transformer).items():
            if name in {"text_config", "vision_config"}:
                continue
            assert getattr(reconverted.transformer, name) == value, name


class _FakeGroup:
    def __init__(self, rank: int, size: int):
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def _pg_collection(pp_rank: int = 0, pp_size: int = 1) -> SimpleNamespace:
    return SimpleNamespace(pp=_FakeGroup(pp_rank, pp_size))


@pytest.fixture
def model_class(monkeypatch):
    """Replace DiffusionGemmaModel in the builder, recording how the builder constructs it."""
    model_class = Mock(return_value=Mock())
    monkeypatch.setattr(f"{_BUILDER_MODULE}.DiffusionGemmaModel", model_class)
    return model_class


class TestDiffusionGemmaModelBuilder:
    def test_build_model_constructs_diffusion_gemma(self, model_class, monkeypatch):
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config())
        pg_collection = _pg_collection()
        language_model = Mock()
        text_build_model = Mock(return_value=language_model)
        monkeypatch.setattr(Gemma4ModelBuilder, "build_model", text_build_model)

        model = DiffusionGemmaModelBuilder(model_config).build_model(
            pg_collection, pre_process=True, post_process=False, vp_stage=None
        )

        assert model is model_class.return_value
        (config,), kwargs = model_class.call_args
        assert config is model_config.transformer
        assert (kwargs["pre_process"], kwargs["post_process"], kwargs["vp_stage"]) == (
            True,
            False,
            None,
        )
        assert kwargs["pg_collection"] is pg_collection
        model.freeze.assert_not_called()

        # The language model comes from the Gemma 4 MoE text builder, with the same process groups.
        assert (
            kwargs["build_language_model"](pre_process=True, post_process=False, vp_stage=None)
            is language_model
        )
        text_build_model.assert_called_once_with(
            pg_collection, pre_process=True, post_process=False, vp_stage=None
        )

    @pytest.mark.parametrize(
        ("pp_rank", "pp_size", "pre_process", "post_process"),
        [(0, 1, True, True), (0, 2, True, False), (1, 2, False, True)],
    )
    def test_build_model_derives_stage_flags(
        self, model_class, monkeypatch, pp_rank, pp_size, pre_process, post_process
    ):
        # Megatron-Core reads stage ranks from the process group only once distributed is initialized.
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config())

        DiffusionGemmaModelBuilder(model_config).build_model(_pg_collection(pp_rank, pp_size))

        kwargs = model_class.call_args.kwargs
        assert (kwargs["pre_process"], kwargs["post_process"]) == (pre_process, post_process)

    def test_build_model_applies_all_freeze_flags(self, model_class):
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config())
        builder = DiffusionGemmaModelBuilder(model_config)

        model_config.freeze_self_conditioning = True
        model = builder.build_model(_pg_collection(), pre_process=True, post_process=True)
        model.freeze.assert_called_once_with(
            freeze_language_model=False,
            freeze_vision_model=False,
            freeze_vision_projection=False,
            freeze_self_conditioning=True,
        )

        model_config.freeze_self_conditioning = False
        model_config.freeze_vision_projection = True
        model.freeze.reset_mock()
        model = builder.build_model(_pg_collection(), pre_process=True, post_process=True)
        model.freeze.assert_called_once_with(
            freeze_language_model=False,
            freeze_vision_model=False,
            freeze_vision_projection=True,
            freeze_self_conditioning=False,
        )

    def test_build_model_rejects_audio(self, model_class):
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config())
        model_config.audio_config = object()

        with pytest.raises(ValueError, match="does not support audio"):
            DiffusionGemmaModelBuilder(model_config).build_model(_pg_collection())
        model_class.assert_not_called()

    def test_builder_rejects_other_configs(self, model_class):
        gemma4_config = Gemma4VLBridge().hf_config_to_model_config(
            _normalized_diffusion_config(_hf_config())
        )

        with pytest.raises(TypeError, match="DiffusionGemmaModelConfig"):
            DiffusionGemmaModelBuilder(gemma4_config).build_model(_pg_collection())
        model_class.assert_not_called()

    @pytest.mark.parametrize("name", ["vision_config", "text_config"])
    def test_build_model_requires_hf_sub_configs(self, model_class, name):
        model_config = DiffusionGemmaBridge().hf_config_to_model_config(_hf_config())
        setattr(model_config, name, None)

        with pytest.raises(ValueError, match="vision_config and text_config"):
            DiffusionGemmaModelBuilder(model_config).build_model(_pg_collection())
        model_class.assert_not_called()
