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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/tests/unit_tests/models/nemotron_omni/test_nemotron_omni_builder.py
# Source license: Apache-2.0.

"""Tests for the builder-backed Nemotron Omni model config and builder."""

import dataclasses
import functools
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.bridge.models.common.hybrid.model_config import BridgeHybridModelConfig
from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl import (
    super_vl_builder as super_vl_builder_module,
)
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_builder import (
    Nemotron35SuperVLModelBuilder,
    _get_transformer_engine_projection_submodules,
)
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_config import (
    Nemotron35SuperVLModelConfig,
)
from megatron.bridge.models.nemotron.nemotron_omni import nemotron_omni_builder as builder_module
from megatron.bridge.models.nemotron.nemotron_omni.modeling import sound_encoder as sound_module
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_bridge import NemotronOmniBridge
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


def _omni_hf_config() -> _DictConfig:
    llm_config = _DictConfig(
        torch_dtype="bfloat16",
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        layer_norm_epsilon=1e-6,
        vocab_size=131072,
        max_position_embeddings=4096,
        hybrid_override_pattern="M*EM*E",
        mamba_head_dim=64,
        mamba_num_heads=4,
        n_groups=2,
        ssm_state_size=16,
        moe_intermediate_size=384,
        moe_shared_expert_intermediate_size=768,
        n_routed_experts=8,
        num_experts_per_tok=2,
    )
    return _DictConfig(
        architectures=["NemotronH_Nano_Omni_Reasoning_V3"],
        llm_config=llm_config,
        vision_config=_DictConfig(separate_video_embedder=True, video_temporal_patch_size=2),
        sound_config=_DictConfig(
            model_type="parakeet",
            hidden_size=128,
            projection_hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            subsampling_factor=8,
            num_mel_bins=128,
        ),
        projector_hidden_size=1024,
        img_context_token_id=18,
        sound_context_token_id=27,
    )


def _model_config(*, has_sound: bool = True) -> NemotronOmniModelConfig:
    hf_config = _omni_hf_config()
    if not has_sound:
        hf_config.sound_config = None
    return NemotronOmniBridge().hf_config_to_model_config(hf_config)


def _transformer_fields(config) -> dict:
    """Return the transformer-config fields of a language or media config for comparison."""
    fields = {}
    for field in dataclasses.fields(TransformerConfig):
        value = getattr(config, field.name)
        if isinstance(value, functools.partial):
            # Copied configs hold copies of the initializer partials, which compare by identity.
            value = (value.func, value.args, sorted(value.keywords.items()))
        fields[field.name] = value
    return fields


class _RecordedModel(SimpleNamespace):
    def freeze(self, **kwargs):
        self.freeze_calls.append(kwargs)


def _record_construction(monkeypatch) -> dict:
    """Replace the model, projector and sound encoder constructors with recorders."""
    calls = {}

    def model_factory(**kwargs):
        calls["model"] = kwargs
        return _RecordedModel(
            add_encoder=kwargs["add_encoder"],
            vision_model=torch.nn.Linear(2, 2) if kwargs["add_encoder"] else None,
            sound_model=kwargs.get("sound_model"),
            sound_projection=kwargs.get("sound_projection"),
            sound_token_index=kwargs.get("sound_token_index", 0),
            freeze_calls=[],
        )

    def projector_factory(**kwargs):
        calls["sound_projection"] = kwargs
        return "sound_projection"

    def sound_encoder_factory(config):
        calls["sound_encoder"] = config
        return torch.nn.Linear(2, 2)

    monkeypatch.setattr(super_vl_builder_module, "Nemotron35SuperVLModel", model_factory)
    monkeypatch.setattr(builder_module, "MultimodalProjector", projector_factory)
    monkeypatch.setattr(sound_module, "BridgeSoundEncoder", sound_encoder_factory)
    return calls


def _single_stage_process_groups():
    stage = Mock()
    stage.rank.return_value = 0
    stage.size.return_value = 1
    return SimpleNamespace(pp=stage, tp=stage, cp=stage)


def test_config_selects_builder_and_round_trips():
    model_config = _model_config()

    assert model_config.get_builder_cls() is NemotronOmniModelBuilder
    data = model_config.as_dict()
    assert data["_builder_"] == NemotronOmniModelConfig.builder
    restored = NemotronOmniModelConfig.from_dict(data)

    assert type(restored) is NemotronOmniModelConfig
    assert restored.as_dict() == data
    assert restored.activation_func is squared_relu
    assert restored.sound_config == model_config.sound_config
    assert restored.image_token_index == 18


def test_config_adds_only_the_sound_fields_to_the_super_vl_config():
    omni_fields = {field.name for field in dataclasses.fields(NemotronOmniModelConfig)}
    super_vl_fields = {field.name for field in dataclasses.fields(Nemotron35SuperVLModelConfig)}

    assert super_vl_fields < omni_fields
    assert omni_fields - super_vl_fields == {
        "has_sound",
        "sound_model_type",
        "sound_hidden_size",
        "sound_projection_hidden_size",
        "sound_context_token_id",
        "sound_config",
        "freeze_sound_encoder",
        "freeze_sound_projection",
    }


def test_sound_defaults_describe_a_sound_free_model():
    model_config = NemotronOmniModelConfig(transformer=TransformerConfig())

    assert model_config.has_sound is False
    assert model_config.sound_model_type == "parakeet"
    assert model_config.sound_hidden_size == 1024
    assert model_config.sound_projection_hidden_size == 4096
    assert model_config.sound_context_token_id == 0
    assert model_config.sound_config is None
    assert model_config.freeze_sound_encoder is False
    assert model_config.freeze_sound_projection is False


def test_config_rejects_provider_only_fields():
    model_config = _model_config()

    with pytest.raises(AttributeError, match="tokenizer_type"):
        model_config.tokenizer_type = "nemotron6-moe"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"dynamic_resolution": False}, "only supports dynamic_resolution=True"),
        ({"image_token_index": 0}, "positive image_token_index"),
        ({"sound_context_token_id": 0}, "positive sound_context_token_id"),
        ({"sound_config": None}, "requires sound_config"),
    ],
)
def test_finalize_validates_media_settings(overrides, message):
    model_config = _model_config()
    for name, value in overrides.items():
        setattr(model_config, name, value)

    with pytest.raises(ValueError, match=message):
        model_config.finalize()


def test_finalize_accepts_a_sound_free_config_without_sound_settings():
    model_config = _model_config(has_sound=False)

    model_config.finalize()

    assert model_config.has_sound is False
    assert model_config.num_layers == 6


@pytest.mark.parametrize(
    "model_config",
    [
        BridgeHybridModelConfig(transformer=TransformerConfig(num_layers=2)),
        Nemotron35SuperVLModelConfig(transformer=TransformerConfig(num_layers=2)),
    ],
    ids=["hybrid", "super_vl"],
)
def test_builder_rejects_other_model_configs(model_config):
    with pytest.raises(TypeError, match="Expected NemotronOmniModelConfig"):
        NemotronOmniModelBuilder(model_config).build_model(_single_stage_process_groups())


def test_builder_builds_the_super_vl_model_and_adds_the_sound_modules(monkeypatch):
    model_config = _model_config()
    model_config.finalize()
    calls = _record_construction(monkeypatch)
    pg_collection = _single_stage_process_groups()

    Nemotron35SuperVLModelBuilder(model_config).build_model(
        pg_collection, pre_process=True, post_process=True
    )
    super_vl_kwargs = calls["model"]
    assert "sound_projection" not in calls
    model = NemotronOmniModelBuilder(model_config).build_model(
        pg_collection, pre_process=True, post_process=True
    )
    omni_kwargs = calls["model"]

    # The language model, the vision encoder and the vision projector are the Super VL ones.
    assert omni_kwargs.keys() == super_vl_kwargs.keys()
    assert omni_kwargs.pop("model_config") is super_vl_kwargs.pop("model_config") is model_config
    assert omni_kwargs.pop("pg_collection") is super_vl_kwargs.pop("pg_collection") is pg_collection
    assert omni_kwargs["language_transformer_config"] is model_config.transformer
    for name in (
        "language_transformer_config",
        "vision_transformer_config",
        "vision_projection_config",
    ):
        assert _transformer_fields(omni_kwargs.pop(name)) == _transformer_fields(
            super_vl_kwargs.pop(name)
        ), name
    for name, value in omni_kwargs.items():
        assert repr(value) == repr(super_vl_kwargs[name]), name

    # The sound encoder and its projector are added to the first stage.
    assert model.sound_model is not None
    assert model.sound_projection == "sound_projection"
    assert model.sound_token_index == 27
    encoder_config = calls["sound_encoder"]
    assert vars(encoder_config) == {
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 512,
        "num_mel_bins": 128,
        "subsampling_factor": 8,
        "conv_kernel_size": 9,
        "use_bias": False,
        "sound_model_type": "parakeet",
        "sound_pad_to_clip_duration": False,
        "sound_batch_split": 1,
    }
    projection = calls["sound_projection"]
    assert projection["projector_type"] == "mlp"
    assert projection["input_size"] == 128
    assert repr(projection["submodules"]) == repr(_get_transformer_engine_projection_submodules())
    projection_config = projection["config"]
    assert projection_config is not model_config.transformer
    expected = _transformer_fields(model_config.transformer)
    expected.update(
        sequence_parallel=False,
        context_parallel_size=1,
        tp_comm_overlap=False,
        recompute_granularity=None,
        recompute_method=None,
        recompute_num_layers=None,
        ffn_hidden_size=256,
        bias_activation_fusion=False,
        pipeline_model_parallel_size=1,
    )
    assert _transformer_fields(projection_config) == expected
    assert projection_config.activation_func is squared_relu


def test_sound_projector_uses_the_callers_tensor_parallel_group(monkeypatch):
    model_config = _model_config()
    model_config.finalize()
    calls = _record_construction(monkeypatch)
    pg_collection = _single_stage_process_groups()
    # A size-two tensor-parallel group that only the caller holds; no global groups are set up.
    tp_group = Mock()
    tp_group.rank.return_value = 0
    tp_group.size.return_value = 2
    pg_collection.tp = tp_group

    NemotronOmniModelBuilder(model_config).build_model(
        pg_collection, pre_process=True, post_process=True
    )

    assert calls["model"]["pg_collection"].tp is tp_group
    assert calls["sound_projection"]["tp_group"] is tp_group


def test_builder_casts_media_encoders_and_freezes(monkeypatch):
    model_config = _model_config()
    model_config.freeze_vision_model = True
    model_config.freeze_sound_projection = True
    model_config.finalize()
    _record_construction(monkeypatch)

    model = NemotronOmniModelBuilder(model_config).build_model(
        _single_stage_process_groups(), pre_process=True, post_process=True
    )

    assert model.vision_model.weight.dtype is torch.bfloat16
    assert model.sound_model.weight.dtype is torch.bfloat16
    assert model.freeze_calls == [
        {
            "freeze_language_model": False,
            "freeze_vision_model": True,
            "freeze_vision_projection": False,
        },
        {"freeze_sound_model": False, "freeze_sound_projection": True},
    ]


def test_builder_does_not_freeze_by_default(monkeypatch):
    model_config = _model_config()
    model_config.finalize()
    _record_construction(monkeypatch)

    model = NemotronOmniModelBuilder(model_config).build_model(
        _single_stage_process_groups(), pre_process=True, post_process=True
    )

    assert model.freeze_calls == []


def test_builder_places_media_modules_on_the_first_pipeline_stage(monkeypatch):
    model_config = _model_config()
    model_config.pipeline_model_parallel_size = 2
    model_config.pipeline_dtype = torch.bfloat16
    model_config.finalize()
    calls = _record_construction(monkeypatch)
    monkeypatch.setattr(super_vl_builder_module, "is_pp_first_stage", lambda pp_group: False)

    model = NemotronOmniModelBuilder(model_config).build_model(
        _single_stage_process_groups(), pre_process=False, post_process=True
    )

    assert calls["model"]["add_encoder"] is False
    assert model.sound_model is None
    assert model.sound_projection is None
    assert "sound_projection" not in calls
    assert "sound_encoder" not in calls
    assert model.sound_token_index == 27


def test_builder_omits_the_sound_modules_without_sound(monkeypatch):
    model_config = _model_config(has_sound=False)
    model_config.finalize()
    calls = _record_construction(monkeypatch)

    model = NemotronOmniModelBuilder(model_config).build_model(
        _single_stage_process_groups(), pre_process=True, post_process=True
    )

    assert model.sound_model is None
    assert model.sound_projection is None
    assert "sound_projection" not in calls
    assert "sound_encoder" not in calls


def test_sound_encoder_builds_the_parakeet_encoder_of_the_checkpoint():
    encoder = builder_module._make_sound_encoder(_model_config())
    parakeet_config = encoder.encoder.config

    assert parakeet_config.hidden_size == 128
    assert parakeet_config.num_hidden_layers == 2
    assert parakeet_config.num_attention_heads == 4
    assert parakeet_config.intermediate_size == 512
    assert parakeet_config.num_mel_bins == 128
    assert parakeet_config.subsampling_factor == 8
    assert parakeet_config.conv_kernel_size == 9
    assert parakeet_config.attention_bias is False
    assert parakeet_config.convolution_bias is False
    assert parakeet_config.scale_input is False
    # Replicated HF parameters are averaged over the tensor-parallel group.
    assert all(
        getattr(param, "average_gradients_across_tp_domain", False)
        for param in encoder.parameters()
    )
