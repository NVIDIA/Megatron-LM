# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Apertus builder ownership and construction constraints."""

from dataclasses import fields
from unittest.mock import Mock, patch

import pytest

from megatron.bridge.models.apertus.apertus_builder import ApertusModelBuilder
from megatron.bridge.models.apertus.model_config import ApertusModelConfig
from megatron.bridge.models.apertus.modeling.xielu import xielu
from megatron.bridge.models.common.hybrid import BridgeHybridModelConfig
from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec


def _make_model_config(**kwargs):
    transformer = dict(
        num_layers=4,
        hidden_size=128,
        num_attention_heads=4,
        ffn_hidden_size=256,
        activation_func=xielu,
    )
    transformer.update(kwargs.pop("transformer", {}))
    values = dict(
        transformer=TransformerConfig(**transformer), vocab_size=256, hybrid_layer_pattern="*-*-"
    )
    values.update(kwargs)
    return ApertusModelConfig(**values)


def test_apertus_owns_builder_and_config_fields():
    shared_fields = {field.name for field in fields(BridgeHybridModelConfig)}
    assert shared_fields.isdisjoint({"rope_scaling", "rope_scaling_factor", "output_vocab_size"})
    config = _make_model_config(rope_scaling=True, rope_scaling_factor=16, output_vocab_size=128)
    config.finalize()
    restored = ApertusModelConfig.from_dict(config.as_dict())
    restored.finalize()
    assert restored.get_builder_cls() is ApertusModelBuilder
    assert restored.rope_scaling
    assert restored.rope_scaling_factor == 16
    assert restored.output_vocab_size == 128


class TestApertusBuilder:
    @pytest.mark.parametrize("explicit_spec", [False, True])
    @patch("megatron.training.models.hybrid.HybridModel")
    def test_build_model_preserves_norm_backend(self, mock_model, explicit_spec) -> None:
        from megatron.core.extensions.transformer_engine import TENorm
        from megatron.core.ops.norm.liger_norm import LigerRMSNorm

        config = _make_model_config(
            transformer=dict(rmsnorm_impl="liger", normalization="RMSNorm"),
            hybrid_stack_spec=hybrid_stack_spec if explicit_spec else None,
        )
        ApertusModelBuilder(config).build_model(Mock(), pre_process=True, post_process=True)
        resolved = mock_model.call_args.kwargs["hybrid_stack_spec"]
        assert resolved.submodules.final_norm is LigerRMSNorm
        assert resolved.submodules.moe_layer.submodules.pre_mlp_layernorm is LigerRMSNorm
        assert hybrid_stack_spec.submodules.final_norm is TENorm

    @pytest.mark.parametrize(
        "tied,mtp,pattern", [(True, None, "*-"), (False, 1, "*-"), (False, None, "*-/*-")]
    )
    def test_separate_output_width_rejects_shared_head_requirements(
        self, tied, mtp, pattern
    ) -> None:
        config = _make_model_config(
            output_vocab_size=128,
            share_embeddings_and_output_weights=tied,
            transformer=dict(mtp_num_layers=mtp),
            hybrid_layer_pattern=pattern,
        )
        with pytest.raises(ValueError, match="Tied embeddings|not supported with MTP"):
            ApertusModelBuilder(config).build_model(Mock(), pre_process=True, post_process=True)

    @patch("megatron.training.models.hybrid.HybridModel")
    def test_llama3_scaling_does_not_replace_yarn(self, mock_model) -> None:
        from megatron.core.models.common.embeddings.yarn_rotary_pos_embedding import (
            YarnRotaryEmbedding,
        )

        config = _make_model_config(position_embedding_type="yarn", rope_scaling=True)
        original = Mock(spec=YarnRotaryEmbedding)
        mock_model.return_value.rotary_pos_emb = original
        model = ApertusModelBuilder(config).build_model(Mock(), pre_process=True, post_process=True)
        assert model.rotary_pos_emb is original


def test_separate_output_width_rejects_config_list_mtp():
    from megatron.core.models.hybrid.hybrid_layer_allocation import MTPSplit

    config = _make_model_config(output_vocab_size=128)
    config.hybrid_layer_config_list = [config.transformer, MTPSplit, config.transformer]
    with pytest.raises(ValueError, match="not supported with MTP"):
        ApertusModelBuilder(config).build_model(Mock(), pre_process=True, post_process=True)
