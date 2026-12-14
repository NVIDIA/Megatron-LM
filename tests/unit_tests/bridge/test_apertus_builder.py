# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Apertus builder ownership and construction constraints."""

from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from megatron.bridge.models.apertus.apertus_builder import ApertusModelBuilder
from megatron.bridge.models.apertus.model_config import (
    ApertusModelConfig,
    apertus_hybrid_stack_spec,
)
from megatron.bridge.models.apertus.modeling.mlp import ApertusMLP
from megatron.bridge.models.apertus.modeling.xielu import xielu
from megatron.bridge.models.common.hybrid import BridgeHybridModelConfig
from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.inference.utils import InferenceMode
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
            **({"hybrid_stack_spec": apertus_hybrid_stack_spec()} if explicit_spec else {}),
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


@pytest.mark.parametrize("pattern,pp_size", [("*-|*-", 1), ("*-|*-|*-", 2), ("*-|*-", 3)])
def test_rejects_pipeline_segment_count_mismatch(pattern, pp_size):
    config = _make_model_config(
        hybrid_layer_pattern=pattern, transformer=dict(pipeline_model_parallel_size=pp_size)
    )
    with pytest.raises(ValueError, match="exactly one pattern segment per pipeline rank"):
        config.finalize()


@pytest.mark.parametrize("pattern", ["*|-*-", "*-*-|", "|*-*-"])
def test_rejects_incomplete_pipeline_blocks(pattern):
    config = _make_model_config(
        hybrid_layer_pattern=pattern, transformer=dict(pipeline_model_parallel_size=2)
    )
    with pytest.raises(ValueError, match="complete '\\*-' blocks"):
        config.finalize()


@pytest.mark.parametrize("pattern", ["*-*-", "*-|*-"])
def test_pipeline_segments_preserve_all_blocks(pattern):
    config = _make_model_config(
        hybrid_layer_pattern=pattern, transformer=dict(pipeline_model_parallel_size=2)
    )
    config.finalize()
    assert config.hybrid_layer_pattern == "*-|*-"
    config.finalize()
    assert config.hybrid_layer_pattern == "*-|*-"


class _ForwardProbe(torch.nn.Module):
    """Track whether the generation guard runs before any model computation."""

    def __init__(self, config, post_process) -> None:
        super().__init__()
        self.config = config.transformer
        self.post_process = post_process
        self.parallel_output = False
        self.pg_collection = Mock()
        self.logit_dtype = torch.float32
        self.output_layer = torch.nn.Identity()
        self.vocab_size = 40
        self.forward_calls = 0

    def setup_embeddings_and_output_layer(self):
        pass

    def forward(self, *args, **kwargs):
        self.forward_calls += 1
        return torch.zeros(1, 1, 24)


def _build_forward_probe(post_process, output_vocab_size=24, should_pad_vocab=False):
    config = _make_model_config(
        vocab_size=40,
        output_vocab_size=output_vocab_size,
        should_pad_vocab=should_pad_vocab,
        make_vocab_size_divisible_by=8,
    )
    model = _ForwardProbe(config, post_process)
    with (
        patch(
            "megatron.bridge.models.common.hybrid.BridgeHybridModelBuilder.build_model",
            return_value=model,
        ),
        patch(
            "megatron.bridge.models.apertus.apertus_builder.ColumnParallelLinear",
            return_value=torch.nn.Identity(),
        ),
    ):
        return ApertusModelBuilder(config).build_model(Mock(), post_process=post_process)


@pytest.mark.parametrize("output_vocab_size,should_pad_vocab", [(24, False), (37, True)])
@pytest.mark.parametrize("post_process", [False, True])
@pytest.mark.parametrize("context_form", ["keyword", "positional", "deprecated", "mode"])
def test_unequal_vocab_generation_rejected_on_every_stage(
    post_process, context_form, output_vocab_size, should_pad_vocab
):
    model = _build_forward_probe(post_process, output_vocab_size, should_pad_vocab)
    args, kwargs = (None, None, None), {}
    if context_form == "keyword":
        kwargs["inference_context"] = object()
    elif context_form == "positional":
        args += (None, None, object())
    elif context_form == "deprecated":
        kwargs["inference_params"] = object()
    with patch.object(InferenceMode, "is_active", return_value=context_form == "mode"):
        with pytest.raises(NotImplementedError, match="unequal input and output vocabulary"):
            model(*args, **kwargs)
    assert model.forward_calls == 0
    # Evaluation and context-free logits/loss calculation are still supported.
    model.eval()
    with torch.inference_mode():
        model(None, None, None)
    assert model.forward_calls == 1


def test_equal_vocab_does_not_install_generation_guard():
    model = _build_forward_probe(True, output_vocab_size=40)
    model(None, None, None, inference_context=object())
    assert model.forward_calls == 1
    assert not model._forward_pre_hooks


@pytest.mark.parametrize("post_process", [False, True])
def test_controller_rejects_unequal_vocab_before_logits_broadcast(post_process):
    model = _build_forward_probe(post_process)
    context = SimpleNamespace(
        max_requests=1,
        config=SimpleNamespace(materialize_only_last_token_logits=False),
        padded_active_token_count=1,
        has_vlm_data=False,
        is_ep_decode_only=lambda: False,
    )
    wrapper = object.__new__(GPTInferenceWrapper)
    wrapper.model = model
    wrapper.inference_context = context
    # Exercise the real wrapper's model call, without requiring PP communication.
    wrapper.run_one_forward_step = wrapper._forward
    controller = object.__new__(TextGenerationController)
    controller.inference_wrapped_model = wrapper
    controller.model_config = model.config
    controller.num_speculative_tokens = 0
    controller.model_is_pipeline_parallel = True
    controller.vocab_size = model.vocab_size
    controller._select_async_sched_routing_buffer = Mock()
    tokens = torch.zeros(1, 1, dtype=torch.long)
    with patch(
        "megatron.core.inference.text_generation_controllers.text_generation_controller."
        "broadcast_from_last_pipeline_stage"
    ) as broadcast:
        with pytest.raises(NotImplementedError, match="unequal input and output vocabulary"):
            controller._dynamic_step_forward_logits(tokens, tokens)
    assert model.forward_calls == 0
    broadcast.assert_not_called()


@pytest.mark.parametrize("activation", [xielu, "xielu"])
def test_direct_config_uses_stateful_mlp_after_finalize_and_round_trip(activation):
    config = _make_model_config(transformer=dict(activation_func=activation))
    for config in (config, ApertusModelConfig.from_dict(config.as_dict())):
        config.finalize()
        config.finalize()
        assert config.activation_func is xielu
        spec = ApertusModelBuilder(config)._resolve_hybrid_stack_spec()
        assert spec.submodules.mlp_layer.submodules.mlp.func.__self__ is ApertusMLP


@pytest.mark.parametrize("spec", [None, hybrid_stack_spec, lambda: hybrid_stack_spec])
def test_stock_mlp_spec_rejected(spec):
    config = _make_model_config(hybrid_stack_spec=spec)
    config.finalize()
    with pytest.raises(ValueError, match="xIELU requires a stateful MLP"):
        ApertusModelBuilder(config)._resolve_hybrid_stack_spec()


@pytest.mark.parametrize(
    "mtp",
    [
        dict(mtp_num_layers=1, mtp_hybrid_override_pattern="*-"),
        dict(mtp_num_layers=1),
        dict(mtp_hybrid_override_pattern="*-", mtp_use_repeated_layer=True),
    ],
)
def test_separate_mtp_settings_rejected_before_pattern_mutation(mtp):
    config = _make_model_config(transformer=mtp)
    for _ in range(2):
        with pytest.raises(ValueError, match="does not support MTP"):
            config.finalize()
        assert config.hybrid_layer_pattern == "*-*-"
