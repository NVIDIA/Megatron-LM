# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/glm5next/test_glm53flash_builder.py
# Source license: Apache-2.0.

"""Unit tests for the builder-backed GLM-5.3-Flash config and builder."""

import dataclasses
import json
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from megatron.bridge.conversion import checkpoint as checkpoint_module
from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.bridge.models.common.hybrid.model_config import BridgeHybridModelConfig
from megatron.bridge.models.glm.glm53flash import glm53flash_builder
from megatron.bridge.models.glm.glm53flash.glm53flash_bridge import GLM53FlashBridge
from megatron.bridge.models.glm.glm53flash.glm53flash_builder import GLM53FlashModelBuilder
from megatron.bridge.models.glm.glm53flash.glm53flash_config import (
    GLM53FlashModelConfig,
    GLM53FlashTransformerConfig,
)
from megatron.bridge.models.glm.glm53flash.modeling.model import glm5next_hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols

pytestmark = pytest.mark.unit

_BUILDER_MODULE = "megatron.bridge.models.glm.glm53flash.glm53flash_builder"


def _hf_config(num_nextn_predict_layers: int = 0):
    config_module = pytest.importorskip("transformers.models.glm5_next.configuration_glm5_next")
    return config_module.Glm5NextConfig(
        text_config={
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "indexed_attention",
                "linear_attention",
                "indexed_attention",
            ],
            "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
            "indexer_types": ["full"] * 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "q_lora_rank": 64,
            "kv_lora_rank": 64,
            "qk_head_dim": 64,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 0,
            "v_head_dim": 64,
            "index_head_dim": 64,
            "index_n_heads": 4,
            "index_topk": 32,
            "index_kpool": 4,
            "linear_attn_config": {
                "num_heads": 4,
                "head_dim": 64,
                "short_conv_kernel_size": 4,
                "gate_lower_bound": -5.0,
            },
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "n_shared_experts": 1,
            "vocab_size": 2560,
            "pad_token_id": 0,
            "scoring_func": "sigmoid",
            "num_nextn_predict_layers": num_nextn_predict_layers,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 2,
            "out_hidden_size": 256,
        },
        image_token_id=17,
        video_start_token_id=18,
    )


def _model_config(**hf_kwargs) -> GLM53FlashModelConfig:
    return GLM53FlashBridge().hf_config_to_model_config(_hf_config(**hf_kwargs))


def _write_run_config(model_config, path):
    """Write ``model_config`` to run_config.yaml as MLM's checkpoint saver does."""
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


def _write_and_load_run_config(model_config, path):
    """Write ``model_config`` to run_config.yaml as MLM's checkpoint saver does, then load it back."""
    _write_run_config(model_config, path)
    # The loader expects a torch_dist checkpoint; this test only exercises its config path.
    with patch.object(
        checkpoint_module.dist_checkpointing, "check_is_distributed_checkpoint", return_value=True
    ):
        loaded, _ = checkpoint_module.load_model_config(path)
    return loaded


# The released checkpoints declare the KDA geometry in a linear_attn_config dictionary.
_RELEASED_KDA_KEYS = {
    "linear_num_heads": "num_heads",
    "linear_head_dim": "head_dim",
    "linear_conv_kernel_dim": "short_conv_kernel_size",
    "linear_lower_bound": "gate_lower_bound",
}

# Language settings the import reads from fields every Glm5NextTextConfig has.
_IMPORTED_TEXT_FIELDS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "layer_types",
    "mlp_layer_types",
    "num_attention_heads",
    "num_key_value_heads",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "index_head_dim",
    "index_n_heads",
    "index_topk",
    "index_kpool",
    "index_kpool_always_select_tail",
    "linear_num_heads",
    "linear_head_dim",
    "linear_conv_kernel_dim",
    "linear_lower_bound",
    "n_routed_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "n_shared_experts",
    "routed_scaling_factor",
    "router_aux_loss_coef",
    "swiglu_limit",
    "hc_mult",
    "hc_sinkhorn_iters",
    "rms_norm_eps",
)


def _save_reference(config, path, *, released_form: bool):
    """Save ``config`` as a checkpoint's config.json, which names its architecture.

    The released checkpoints declare the KDA geometry in ``linear_attn_config`` and the router's
    ``scoring_func``; native Transformers configs have the ``linear_*`` fields instead.
    """
    config.save_pretrained(path)
    config_file = path / "config.json"
    data = json.loads(config_file.read_text())
    data["architectures"] = [GLM53FlashBridge.SOURCE_NAME]
    text_config = data["text_config"]
    text_config.pop("linear_attn_config", None)
    text_config.pop("scoring_func", None)
    if released_form:
        text_config["linear_attn_config"] = {
            released: text_config.pop(native) for native, released in _RELEASED_KDA_KEYS.items()
        }
        text_config["scoring_func"] = "sigmoid"
    config_file.write_text(json.dumps(data))
    return path


def _export_config(model_config, reference_path, checkpoint_path):
    """Return the HF config export synthesizes for ``model_config`` from a saved reference config."""
    checkpoint_path.mkdir()
    _write_run_config(model_config, checkpoint_path)
    # The loader expects a torch_dist checkpoint; this test only exercises its config path.
    with patch.object(
        checkpoint_module.dist_checkpointing, "check_is_distributed_checkpoint", return_value=True
    ):
        bridge = AutoBridge.from_auto_config(str(checkpoint_path), str(reference_path))
    return bridge.hf_pretrained


class TestGLM53FlashModelConfig:
    def test_bridge_builds_and_converts_through_the_model_config(self):
        assert GLM53FlashBridge.MODEL_CONFIG_CLASS is GLM53FlashModelConfig

    def test_config_types(self):
        model_config = _model_config()
        assert isinstance(model_config, BridgeHybridModelConfig)
        assert type(model_config.transformer) is GLM53FlashTransformerConfig
        assert model_config.get_builder_cls() is GLM53FlashModelBuilder
        assert model_config.hybrid_stack_spec is glm5next_hybrid_stack_spec

    def test_vision_language_fields(self):
        hf_config = _hf_config()
        model_config = GLM53FlashBridge().hf_config_to_model_config(hf_config)
        transformer = model_config.transformer
        assert transformer.vision_config is hf_config.vision_config
        assert transformer.spatial_merge_size == hf_config.vision_config.spatial_merge_size
        assert transformer.image_token_id == 17
        assert transformer.video_start_token_id == 18
        assert transformer.return_dict is True
        assert not model_config.freeze_language_model
        assert not model_config.freeze_vision_model
        assert not model_config.freeze_vision_projection

    def test_language_layout(self):
        model_config = _model_config()
        assert model_config.hybrid_layer_pattern == "K-DEKEDE"
        assert model_config.num_layers == 8
        assert model_config.moe_layer_freq == [0, 0, 0, 1, 0, 1, 0, 1]
        assert model_config.position_embedding_type == "none"
        assert model_config.qk_pos_emb_head_dim == 0
        assert model_config.kda_two_stage_gates and model_config.kda_safe_gate
        assert model_config.make_vocab_size_divisible_by == 1280

    def test_flat_overrides_route_to_their_owner(self):
        model_config = _model_config()
        model_config.freeze_vision_model = True
        model_config.image_token_id = 7
        model_config.tensor_model_parallel_size = 2

        assert "freeze_vision_model" not in vars(model_config.transformer)
        assert model_config.freeze_vision_model is True
        assert model_config.transformer.image_token_id == 7
        assert model_config.transformer.tensor_model_parallel_size == 2
        with pytest.raises(AttributeError):
            model_config.vision_tokens = 1

    @pytest.mark.parametrize(
        ("pp_size", "vp_size", "segments"), [(1, None, 1), (2, None, 2), (2, 2, 4)]
    )
    def test_finalize_adds_dsa_pipeline_separators(self, pp_size, vp_size, segments):
        model_config = _model_config()
        # Four DSA blocks give three full-indexer boundaries.
        model_config.hybrid_layer_pattern = "D-DEDEDE"
        model_config.pipeline_model_parallel_size = pp_size
        model_config.virtual_pipeline_model_parallel_size = vp_size
        with patch.object(BridgeHybridModelConfig, "finalize"):
            model_config.finalize()
        assert model_config.hybrid_layer_pattern.count(Symbols.PIPE) + 1 == segments

    def test_finalize_rejects_dynamic_context_parallelism(self):
        model_config = _model_config()
        model_config.transformer.dynamic_context_parallel = True
        with patch.object(BridgeHybridModelConfig, "finalize"):
            with pytest.raises(ValueError, match="dynamic context parallelism"):
                model_config.finalize()

    @pytest.mark.parametrize(
        "field",
        [
            "attention_cp_layout",
            "linear_cp_layout",
            "linear_attention_cp_layout",
            "global_cp_layout",
        ],
    )
    def test_finalize_rejects_contiguous_context_parallel_layouts(self, field):
        """The model selects each CP rank's tokens in the zigzag split."""
        model_config = _model_config()
        for name, value in (("context_parallel_size", 2), (field, "contiguous")):
            if not hasattr(model_config.transformer, name):
                raise ValueError(f"GLM-5.3-Flash transformer config has no field {name!r}")
            setattr(model_config.transformer, name, value)
        with patch.object(BridgeHybridModelConfig, "finalize"):
            with pytest.raises(ValueError, match="zigzag"):
                model_config.finalize()

    def test_finalize_accepts_zigzag_context_parallelism(self):
        model_config = _model_config()
        model_config.transformer.context_parallel_size = 2
        with patch.object(BridgeHybridModelConfig, "finalize") as hybrid_finalize:
            model_config.finalize()
        hybrid_finalize.assert_called_once()

    def test_checkpoint_run_config_reload(self, tmp_path):
        """A config saved to run_config.yaml reloads as the same config and exports identically."""
        model_config = _model_config(num_nextn_predict_layers=1)
        model_config.freeze_vision_model = True

        loaded = _write_and_load_run_config(model_config, tmp_path)

        assert type(loaded) is GLM53FlashModelConfig
        assert type(loaded.transformer) is GLM53FlashTransformerConfig
        assert loaded.get_builder_cls() is GLM53FlashModelBuilder
        assert loaded.hybrid_stack_spec is glm5next_hybrid_stack_spec
        assert loaded.freeze_vision_model is True
        assert loaded.mtp_num_layers == 1
        # The Hugging Face vision config reloads as its own config class.
        assert type(loaded.vision_config) is type(model_config.vision_config)
        assert loaded.vision_config.hidden_size == model_config.vision_config.hidden_size
        assert GLM53FlashBridge.megatron_to_hf_config(
            loaded
        ) == GLM53FlashBridge.megatron_to_hf_config(model_config)
        # Serialization leaves the live config untouched.
        assert model_config.vision_config is not None

    @pytest.mark.parametrize("released_form", [False, True], ids=["native", "released"])
    def test_export_config_describes_the_checkpoint_not_the_reference(
        self, tmp_path, released_form
    ):
        """Export against another model's config writes this checkpoint's settings."""
        source = _hf_config(num_nextn_predict_layers=1)
        model_config = GLM53FlashBridge().hf_config_to_model_config(source)
        model_config.vocab_size = 3840
        model_config.seq_length = 1024
        model_config.image_token_id = 71
        # Another model's config: the default 45-layer GLM-5.3-Flash geometry, without MTP.
        reference = type(source)(text_config={"num_nextn_predict_layers": 0})
        reference_path = _save_reference(
            reference, tmp_path / "reference", released_form=released_form
        )

        exported = _export_config(model_config, reference_path, tmp_path / "checkpoint")

        text_config = exported.text_config
        assert text_config.vocab_size == 3840
        assert text_config.max_position_embeddings == 1024
        assert exported.image_token_id == 71
        for field in _IMPORTED_TEXT_FIELDS:
            assert getattr(text_config, field) == getattr(source.text_config, field), field
        assert text_config.indexer_types == ["full"] * source.text_config.num_hidden_layers
        assert text_config.num_nextn_predict_layers == 1
        for field in GLM53FlashBridge.MULTIMODAL_TOKEN_FIELDS[1:] + ("tie_word_embeddings",):
            assert getattr(exported, field) == getattr(source, field), field
        assert exported.vision_config.to_dict() == source.vision_config.to_dict()

    @pytest.mark.parametrize("released_form", [False, True], ids=["native", "released"])
    def test_export_config_round_trips_an_unchanged_reference(self, tmp_path, released_form):
        """Exporting an unchanged model against its own config reproduces that config."""
        from transformers import AutoConfig

        reference_path = _save_reference(
            _hf_config(num_nextn_predict_layers=1),
            tmp_path / "reference",
            released_form=released_form,
        )
        reference = AutoConfig.from_pretrained(reference_path)
        model_config = GLM53FlashBridge().hf_config_to_model_config(reference)

        exported = _export_config(model_config, reference_path, tmp_path / "checkpoint")

        assert exported.to_dict() == reference.to_dict()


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
    """Replace GLM53FlashModel in the builder, recording how the builder constructs it."""
    model_class = Mock(return_value=Mock())
    monkeypatch.setattr(f"{_BUILDER_MODULE}.GLM53FlashModel", model_class)
    return model_class


class TestGLM53FlashModelBuilder:
    def test_build_model_constructs_the_vision_language_model(self, model_class):
        model_config = _model_config()
        pg_collection = _pg_collection()
        builder = GLM53FlashModelBuilder(model_config)

        model = builder.build_model(
            pg_collection, pre_process=True, post_process=False, vp_stage=None
        )

        assert model is model_class.return_value
        args, kwargs = model_class.call_args
        assert args == (model_config.transformer,)
        assert kwargs["pre_process"] is True and kwargs["post_process"] is False
        assert kwargs["pg_collection"] is pg_collection
        build_language_model = kwargs["build_language_model"]
        assert isinstance(build_language_model, partial)
        assert build_language_model.func == builder._build_language_model
        assert build_language_model.args == (pg_collection,)
        model.freeze.assert_not_called()

    @pytest.mark.parametrize(
        ("pp_rank", "vp_stage", "vp_size", "expected"),
        [
            (0, None, None, (True, False)),
            (1, None, None, (False, True)),
            (0, 1, 2, (False, False)),
            (1, 1, 2, (False, True)),
        ],
    )
    def test_build_model_derives_stage_flags(
        self, model_class, monkeypatch, pp_rank, vp_stage, vp_size, expected
    ):
        # Megatron-Core reads stage ranks from the process group only once distributed is initialized.
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        model_config = _model_config()
        model_config.virtual_pipeline_model_parallel_size = vp_size

        GLM53FlashModelBuilder(model_config).build_model(
            _pg_collection(pp_rank, 2), vp_stage=vp_stage
        )

        kwargs = model_class.call_args.kwargs
        assert (kwargs["pre_process"], kwargs["post_process"]) == expected
        assert kwargs["vp_stage"] == vp_stage

    def test_build_model_freezes_requested_modules(self, model_class):
        model_config = _model_config()
        model_config.freeze_language_model = True
        model_config.freeze_vision_projection = True

        model = GLM53FlashModelBuilder(model_config).build_model(
            _pg_collection(), pre_process=True, post_process=True
        )

        model.freeze.assert_called_once_with(
            freeze_language_model=True, freeze_vision_model=False, freeze_vision_projection=True
        )

    def test_builder_rejects_other_configs(self, model_class):
        other = Mock(spec=BridgeHybridModelConfig)
        with pytest.raises(TypeError, match="GLM53FlashModelConfig"):
            GLM53FlashModelBuilder(other).build_model(_pg_collection())

    @pytest.mark.parametrize(("should_pad_vocab", "expected_vocab"), [(False, 1300), (True, 2560)])
    def test_language_model_embeds_without_sequence_parallel_scatter(
        self, should_pad_vocab, expected_vocab
    ):
        model_config = _model_config()
        # Padded to a multiple of make_vocab_size_divisible_by (1280) x TP (2).
        model_config.vocab_size = 1300
        model_config.should_pad_vocab = should_pad_vocab
        model_config.tensor_model_parallel_size = 2
        builder = GLM53FlashModelBuilder(model_config)
        stack_spec = object()
        pg_collection = _pg_collection()

        with (
            patch.object(builder, "_resolve_hybrid_stack_spec", return_value=stack_spec),
            patch.object(glm53flash_builder, "HybridModel") as hybrid_model,
        ):
            builder._build_language_model(
                pg_collection, pre_process=True, post_process=False, vp_stage=None
            )

        kwargs = hybrid_model.call_args.kwargs
        assert kwargs["config"] is model_config.transformer
        assert kwargs["hybrid_stack_spec"] is stack_spec
        assert kwargs["scatter_embedding_sequence_parallel"] is False
        assert kwargs["vocab_size"] == expected_vocab
        assert kwargs["hybrid_layer_pattern"] == model_config.hybrid_layer_pattern
        assert kwargs["position_embedding_type"] == "none"
        assert kwargs["pre_process"] is True and kwargs["post_process"] is False
        assert kwargs["pg_collection"] is pg_collection
