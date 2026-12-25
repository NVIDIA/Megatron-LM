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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/gemma/test_gemma4_builder.py
# Source license: Apache-2.0.

"""Unit tests for the builder-backed Gemma 4 text configs and builders."""

import dataclasses
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from transformers import Gemma4TextConfig

from megatron.bridge.models.gemma.gemma4_bridge import Gemma4Bridge
from megatron.bridge.models.gemma.gemma4_builder import (
    HAVE_TE,
    Gemma4DenseModelBuilder,
    Gemma4ModelBuilder,
    gemma4_moe_layer_spec,
)
from megatron.bridge.models.gemma.gemma4_config import (
    Gemma4DenseModelConfig,
    Gemma4DenseTransformerConfig,
    Gemma4ModelConfig,
    Gemma4TransformerConfig,
)
from megatron.bridge.models.gemma.gemma_vl.gemma4_vl_bridge import Gemma4VLBridge
from megatron.bridge.models.gemma.modeling_gemma4.model import Gemma4OutputLayer
from megatron.core.activations import fast_gelu
from megatron.core.transformer.enums import AttnBackend
from megatron.training.models.gpt import GPTModelBuilder

pytestmark = pytest.mark.unit

_BUILDER = "megatron.bridge.models.gemma.gemma4_builder"

_TEXT_CONFIG = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attention_k_eq_v": True,
    "head_dim": 64,
    "global_head_dim": 128,
    "hidden_activation": "gelu_pytorch_tanh",
    "hidden_size": 256,
    "intermediate_size": 512,
    "max_position_embeddings": 2048,
    "num_attention_heads": 4,
    "num_hidden_layers": 6,
    "num_key_value_heads": 2,
    "num_global_key_value_heads": 1,
    "rms_norm_eps": 1e-6,
    "sliding_window": 128,
    "vocab_size": 1000,
    "final_logit_softcapping": 30.0,
    "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
    "rope_parameters": {
        "full_attention": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 1_000_000.0,
            "rope_type": "proportional",
        },
        "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"},
    },
}


def _dense_hf_config() -> Gemma4TextConfig:
    return Gemma4TextConfig(
        **_TEXT_CONFIG,
        enable_moe_block=False,
        num_kv_shared_layers=2,
        use_double_wide_mlp=True,
        hidden_size_per_layer_input=32,
        vocab_size_per_layer_input=1024,
    )


def _moe_hf_config() -> Gemma4TextConfig:
    return Gemma4TextConfig(
        **_TEXT_CONFIG,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=64,
        hidden_size_per_layer_input=0,
    )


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


class TestGemma4ModelConfigFromHF:
    def test_dense_config_types(self):
        model_config = Gemma4Bridge().hf_config_to_model_config(_dense_hf_config())

        assert type(model_config) is Gemma4DenseModelConfig
        assert type(model_config.transformer) is Gemma4DenseTransformerConfig
        assert model_config.get_builder_cls() is Gemma4DenseModelBuilder

    def test_moe_config_types(self):
        model_config = Gemma4Bridge().hf_config_to_model_config(_moe_hf_config())

        assert type(model_config) is Gemma4ModelConfig
        assert type(model_config.transformer) is Gemma4TransformerConfig
        assert model_config.get_builder_cls() is Gemma4ModelBuilder
        assert model_config.transformer_layer_spec is gemma4_moe_layer_spec

    def test_dense_architecture_fields(self):
        model_config = Gemma4Bridge().hf_config_to_model_config(_dense_hf_config())

        assert model_config.position_embedding_type == "rope"
        assert model_config.share_embeddings_and_output_weights is True
        assert model_config.make_vocab_size_divisible_by == 128
        transformer = model_config.transformer
        assert transformer.window_size == (127, 0)
        assert transformer.window_attn_skip_freq == [True] * 5 + [False]
        assert transformer.global_kv_channels == 128
        assert transformer.num_global_query_groups == 1
        assert transformer.num_kv_shared_layers == 2
        assert transformer.use_double_wide_mlp is True
        assert transformer.per_layer_embed_dim == 32
        assert transformer.per_layer_embed_vocab_size == 1024
        assert transformer.scale_embeddings_by_hidden_size is True
        assert transformer.activation_func is fast_gelu

    def test_moe_architecture_fields(self):
        model_config = Gemma4Bridge().hf_config_to_model_config(_moe_hf_config())

        assert model_config.rotary_base == (10_000.0, 1_000_000.0)
        transformer = model_config.transformer
        assert transformer.interleaved_attn_pattern == (5, 1)
        assert transformer.global_head_dim == 128
        assert transformer.num_global_key_value_heads == 1
        assert transformer.num_moe_experts == 8
        assert transformer.moe_router_topk == 2
        assert transformer.moe_ffn_hidden_size == 64
        assert transformer.softmax_scale == 1.0
        assert transformer.qk_layernorm is True

    @pytest.mark.parametrize(
        "make_hf_config", [_dense_hf_config, _moe_hf_config], ids=["dense", "moe"]
    )
    def test_serialized_config_restores_class_and_fields(self, make_hf_config):
        model_config = Gemma4Bridge().hf_config_to_model_config(make_hf_config())

        restored = type(model_config).from_dict(model_config.as_dict())

        assert type(restored) is type(model_config)
        assert type(restored.transformer) is type(model_config.transformer)
        assert restored.transformer.activation_func is fast_gelu
        assert restored.transformer_layer_spec is model_config.transformer_layer_spec
        assert restored.as_dict() == model_config.as_dict()

    @pytest.mark.parametrize(
        "make_hf_config", [_dense_hf_config, _moe_hf_config], ids=["dense", "moe"]
    )
    def test_checkpoint_run_config_reload(self, make_hf_config, tmp_path):
        """A config saved to run_config.yaml reloads as the same Gemma 4 config and exports identically."""
        model_config = Gemma4Bridge().hf_config_to_model_config(make_hf_config())

        loaded = _write_and_load_run_config(model_config, tmp_path)

        assert type(loaded) is type(model_config)
        assert type(loaded.transformer) is type(model_config.transformer)
        assert loaded.transformer_layer_spec is model_config.transformer_layer_spec
        assert Gemma4Bridge.megatron_to_hf_config(loaded) == Gemma4Bridge.megatron_to_hf_config(
            model_config
        )


class TestGemma4ModelConfigRouting:
    def test_text_bridge_converts_through_builder(self):
        assert Gemma4Bridge.MODEL_CONFIG_CLASS is Gemma4ModelConfig

    @pytest.mark.parametrize(
        ("make_hf_config", "config_class"),
        [(_dense_hf_config, Gemma4DenseModelConfig), (_moe_hf_config, Gemma4ModelConfig)],
        ids=["dense", "moe"],
    )
    def test_vl_bridge_text_mode_returns_text_builder_config(self, make_hf_config, config_class):
        bridge = Gemma4VLBridge()
        bridge.gemma4_conversion_mode = "text"

        model_config = bridge.hf_config_to_model_config(
            SimpleNamespace(text_config=make_hf_config())
        )

        assert type(model_config) is config_class


class _IdentityOutputLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states, None


class _FakeGPTModel(nn.Module):
    def __init__(self, config, vocab_size=1024):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.cp_group = "model-cp-group"
        self.embedding = nn.Identity()
        self.output_layer = _IdentityOutputLayer(config)
        self.setup_embeddings_and_output_layer = MagicMock()


class TestGemma4DenseModelBuilder:
    @pytest.fixture
    def model_config(self):
        return Gemma4Bridge().hf_config_to_model_config(_dense_hf_config())

    def _build(self, model_config, **kwargs):
        seen = {}

        def fake_gpt_model(**gpt_kwargs):
            config = gpt_kwargs["config"]
            seen["kwargs"] = gpt_kwargs
            seen["dual_rope_during_build"] = (
                config.sliding_window_rope_base,
                config.full_attention_rope_base,
                config.full_attention_rope_partial_factor,
            )
            return _FakeGPTModel(config)

        with (
            patch(f"{_BUILDER}.GPTModel", side_effect=fake_gpt_model),
            patch(f"{_BUILDER}.get_gemma4_layer_spec", return_value="dense-spec") as layer_spec,
            patch(f"{_BUILDER}.Gemma4DenseRotaryEmbedding", return_value="dual-rope") as rope,
            patch(f"{_BUILDER}._attach_ple_modules") as attach_ple,
            patch(f"{_BUILDER}.wire_gemma4_kv_sharing") as wire_kv,
            patch(f"{_BUILDER}._install_ple_forward") as ple_forward,
            patch(f"{_BUILDER}.install_gemma4_dense_load_state_aliases") as aliases,
        ):
            model = Gemma4DenseModelBuilder(model_config).build_model(pg_collection="pgs", **kwargs)
        mocks = SimpleNamespace(
            layer_spec=layer_spec,
            rope=rope,
            attach_ple=attach_ple,
            wire_kv=wire_kv,
            ple_forward=ple_forward,
            aliases=aliases,
        )
        return model, seen, mocks

    def test_builds_gpt_model(self, model_config):
        model, seen, mocks = self._build(model_config)
        transformer = model_config.transformer

        gpt_kwargs = seen["kwargs"]
        assert gpt_kwargs["config"] is transformer
        assert gpt_kwargs["transformer_layer_spec"] == "dense-spec"
        # Padding uses make_vocab_size_divisible_by only.
        assert gpt_kwargs["vocab_size"] == 1024
        assert gpt_kwargs["max_sequence_length"] == model_config.seq_length
        assert gpt_kwargs["share_embeddings_and_output_weights"] is True
        assert gpt_kwargs["pre_process"] is True and gpt_kwargs["post_process"] is True
        assert gpt_kwargs["pg_collection"] == "pgs"
        mocks.layer_spec.assert_called_once_with(transformer, use_transformer_engine=HAVE_TE)
        mocks.rope.assert_called_once_with(transformer, cp_group="model-cp-group")
        assert model.rotary_pos_emb == "dual-rope"
        mocks.attach_ple.assert_called_once_with(model, transformer, transformer)
        mocks.wire_kv.assert_called_once_with(model)
        mocks.ple_forward.assert_called_once_with(model, reject_document_masks=HAVE_TE)
        mocks.aliases.assert_called_once_with(model)
        assert isinstance(model.output_layer, Gemma4OutputLayer)

    def test_hides_dual_rope_bases_only_while_building(self, model_config):
        _, seen, _ = self._build(model_config)
        transformer = model_config.transformer

        assert seen["dual_rope_during_build"] == (None, None, None)
        assert transformer.sliding_window_rope_base == 10_000.0
        assert transformer.full_attention_rope_base == 1_000_000.0
        assert transformer.full_attention_rope_partial_factor == 0.25

    def test_skips_per_layer_embeddings_without_pre_process(self, model_config):
        _, _, mocks = self._build(model_config, pre_process=False)

        mocks.attach_ple.assert_not_called()

    def test_rejects_pipeline_parallelism(self, model_config):
        model_config.transformer.pipeline_model_parallel_size = 2

        with pytest.raises(NotImplementedError, match="PP=1"):
            Gemma4DenseModelBuilder(model_config).build_model(pg_collection="pgs")

    def test_rejects_context_parallelism_without_te(self, model_config):
        """CP > 1 needs TE attention: the local DotProductAttention asserts CP == 1."""
        model_config.transformer.context_parallel_size = 2

        with patch(f"{_BUILDER}.HAVE_TE", False):
            with pytest.raises(NotImplementedError, match="Transformer Engine is not available"):
                Gemma4DenseModelBuilder(model_config).build_model(pg_collection="pgs")

    @pytest.mark.parametrize(
        ("field", "value"),
        [("transformer_impl", "local"), ("attention_backend", AttnBackend.local)],
    )
    def test_rejects_context_parallelism_when_config_asks_for_local(
        self, model_config, field, value
    ):
        """A config that asks for the local implementation keeps the local attention, even with TE."""
        model_config.transformer.context_parallel_size = 2
        setattr(model_config.transformer, field, value)

        with patch(f"{_BUILDER}.HAVE_TE", True):
            with pytest.raises(NotImplementedError, match=f"{field} is local"):
                Gemma4DenseModelBuilder(model_config).build_model(pg_collection="pgs")

    def test_builds_context_parallel_model_with_te_attention(self, model_config):
        model_config.transformer.context_parallel_size = 2

        with patch(f"{_BUILDER}.HAVE_TE", True):
            _, _, mocks = self._build(model_config)

        mocks.layer_spec.assert_called_once_with(
            model_config.transformer, use_transformer_engine=True
        )
        # TE causal attention ignores attention_mask, so the forward refuses masks that need it.
        assert mocks.ple_forward.call_args.kwargs == {"reject_document_masks": True}
        # RoPE splits positions over the model's CP group, which may not be the global grid's.
        assert mocks.rope.call_args.kwargs == {"cp_group": "model-cp-group"}

    def test_rejects_context_parallelism_for_vision_language(self, model_config):
        """TE attention with explicit masks, which VL models use, has no context parallelism."""
        model_config.transformer.context_parallel_size = 2
        model_config.transformer.text_config = SimpleNamespace(use_bidirectional_attention="vision")

        with patch(f"{_BUILDER}.HAVE_TE", True):
            with pytest.raises(NotImplementedError, match="vision-language models support CP=1"):
                Gemma4DenseModelBuilder(model_config).build_model(pg_collection="pgs")

    def test_vision_language_model_applies_its_own_masks(self, model_config):
        model_config.transformer.text_config = SimpleNamespace(use_bidirectional_attention="vision")

        with patch(f"{_BUILDER}.HAVE_TE", True):
            _, _, mocks = self._build(model_config)

        # Gemma4TEDotProductAttention applies the masks, so the forward does not refuse them.
        assert mocks.ple_forward.call_args.kwargs == {"reject_document_masks": False}

    def test_rejects_virtual_pipeline_stage(self, model_config):
        with pytest.raises(NotImplementedError, match="PP=1"):
            Gemma4DenseModelBuilder(model_config).build_model(pg_collection="pgs", vp_stage=0)


class TestGemma4ModelBuilder:
    @pytest.fixture
    def model_config(self):
        return Gemma4Bridge().hf_config_to_model_config(_moe_hf_config())

    def _build(self, model_config):
        seen = {}

        def fake_build_model(
            builder, pg_collection, pre_process=None, post_process=None, vp_stage=None
        ):
            seen["rotary_base"] = builder._model_config.rotary_base
            seen["layer_spec"] = builder._model_config.transformer_layer_spec
            return _FakeGPTModel(builder._model_config.transformer)

        scaled_embedding = nn.Identity()
        with (
            patch.object(
                GPTModelBuilder, "build_model", autospec=True, side_effect=fake_build_model
            ),
            patch(
                f"{_BUILDER}.Gemma4LanguageModelEmbedding", return_value=scaled_embedding
            ) as embedding,
            patch(f"{_BUILDER}.Gemma4RotaryEmbedding", return_value="dual-rope") as rope,
            patch(f"{_BUILDER}._install_tied_kv") as tied_kv,
        ):
            model = Gemma4ModelBuilder(model_config).build_model(pg_collection="pgs")
        return (
            model,
            seen,
            SimpleNamespace(
                embedding=embedding, scaled_embedding=scaled_embedding, rope=rope, tied_kv=tied_kv
            ),
        )

    def test_builds_with_the_sliding_rope_base_then_installs_dual_rope(self, model_config):
        model, seen, mocks = self._build(model_config)
        transformer = model_config.transformer

        assert seen["rotary_base"] == 10_000.0
        assert model_config.rotary_base == (10_000.0, 1_000_000.0)
        assert model.embedding is mocks.scaled_embedding
        assert mocks.embedding.call_args.kwargs["config"] is transformer
        rope_kwargs = mocks.rope.call_args.kwargs
        assert rope_kwargs["rotary_base"] == 1_000_000.0
        assert rope_kwargs["rotary_base_local"] == 10_000.0
        assert rope_kwargs["global_kv_channels"] == transformer.global_head_dim
        assert rope_kwargs["global_rotary_percent"] == transformer.global_rotary_percent
        assert model.rotary_pos_emb == "dual-rope"
        assert isinstance(model.output_layer, Gemma4OutputLayer)
        model.setup_embeddings_and_output_layer.assert_called_once_with()
        mocks.tied_kv.assert_called_once_with(model, transformer)

    def test_falls_back_to_the_gemma4_layer_spec(self, model_config):
        model_config.transformer_layer_spec = None

        _, seen, _ = self._build(model_config)

        assert seen["layer_spec"] is gemma4_moe_layer_spec
        assert model_config.transformer_layer_spec is None

    def test_rejects_single_rotary_base(self, model_config):
        model_config.rotary_base = 10_000

        with pytest.raises(ValueError, match="sliding base, global base"):
            Gemma4ModelBuilder(model_config).build_model(pg_collection="pgs")

    def test_preserves_model_tp_group_on_scaled_embedding(self, model_config, monkeypatch):
        model_config.transformer.tensor_model_parallel_size = 2
        model_config.transformer.use_cpu_initialization = True
        model_config.transformer.perform_initialization = False
        tp_group = SimpleNamespace(rank=lambda: 1, size=lambda: 2)
        pp_group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
        pg_collection = SimpleNamespace(tp=tp_group, pp=pp_group)
        global_tp_group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)

        def fake_build_model(builder, pgs, pre_process=None, post_process=None, vp_stage=None):
            fake = _FakeGPTModel(builder._model_config.transformer, vocab_size=1024)
            fake.pg_collection = pgs
            return fake

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
        with (
            patch.object(
                GPTModelBuilder, "build_model", autospec=True, side_effect=fake_build_model
            ),
            patch("megatron.core.parallel_state.is_initialized", return_value=True),
            patch(
                "megatron.core.parallel_state.get_tensor_model_parallel_group",
                return_value=global_tp_group,
            ),
            patch(f"{_BUILDER}.Gemma4RotaryEmbedding", return_value="dual-rope"),
            patch(f"{_BUILDER}._install_tied_kv"),
        ):
            model = Gemma4ModelBuilder(model_config).build_model(pg_collection=pg_collection)

        table = model.embedding.word_embeddings
        assert model.embedding.tp_group is tp_group
        assert table.tp_group is tp_group
        assert (table.vocab_start_index, table.vocab_end_index) == (512, 1024)

    def test_preserves_model_cp_group_on_rotary_embedding(self, model_config):
        model_config.transformer.context_parallel_size = 2
        model_config.transformer.use_cpu_initialization = True
        cp_group = SimpleNamespace(rank=lambda: 1, size=lambda: 2)
        pp_group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
        pg_collection = SimpleNamespace(cp=cp_group, pp=pp_group)

        def fake_build_model(builder, pgs, pre_process=None, post_process=None, vp_stage=None):
            fake = _FakeGPTModel(builder._model_config.transformer, vocab_size=1024)
            setattr(fake, "pg_collection", pgs)
            del fake.embedding
            return fake

        global_cp_group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
        with (
            patch.object(
                GPTModelBuilder, "build_model", autospec=True, side_effect=fake_build_model
            ),
            patch("megatron.core.parallel_state.is_initialized", return_value=True),
            patch(
                "megatron.core.parallel_state.get_context_parallel_group",
                return_value=global_cp_group,
            ),
            patch(f"{_BUILDER}._install_tied_kv"),
        ):
            model = Gemma4ModelBuilder(model_config).build_model(pg_collection=pg_collection)

        assert model.rotary_pos_emb.cp_group is cp_group
        assert model.rotary_pos_emb.rope_local.cp_group is cp_group


class TestGemma4MoELayerSpec:
    def test_uses_the_transformer_config_of_a_builder_config(self):
        model_config = Gemma4Bridge().hf_config_to_model_config(_moe_hf_config())

        with patch(f"{_BUILDER}.gemma4_block_spec", return_value="block-spec") as block_spec:
            assert gemma4_moe_layer_spec(model_config) == "block-spec"

        assert block_spec.call_args.args == (model_config.transformer,)

    def test_accepts_a_transformer_config(self):
        transformer = Gemma4Bridge().hf_config_to_model_config(_moe_hf_config()).transformer

        with patch(f"{_BUILDER}.gemma4_block_spec", return_value="block-spec") as block_spec:
            gemma4_moe_layer_spec(transformer)

        assert block_spec.call_args.args == (transformer,)

    def test_forwards_the_pipeline_rank_of_the_model(self):
        model_config = Gemma4Bridge().hf_config_to_model_config(_moe_hf_config())

        with patch(f"{_BUILDER}.gemma4_block_spec", return_value="block-spec") as block_spec:
            gemma4_moe_layer_spec(model_config, vp_stage=1, pp_rank=2)

        assert block_spec.call_args.kwargs["vp_stage"] == 1
        assert block_spec.call_args.kwargs["pp_rank"] == 2

    def test_forwards_vp_stage_from_gpt_model_builder(self):
        model_config = Gemma4Bridge().hf_config_to_model_config(_moe_hf_config())
        pg_collection = SimpleNamespace(pp=SimpleNamespace(rank=lambda: 0, size=lambda: 1))

        with (
            patch(f"{_BUILDER}.gemma4_block_spec", return_value=SimpleNamespace()) as block_spec,
            patch("megatron.training.models.gpt.mtp_block_spec", return_value=None),
            patch(
                "megatron.training.models.gpt.GPTModel",
                side_effect=lambda **kw: _FakeGPTModel(kw["config"]),
            ),
            patch(f"{_BUILDER}.Gemma4LanguageModelEmbedding", return_value=nn.Identity()),
            patch(f"{_BUILDER}.Gemma4RotaryEmbedding", return_value="dual-rope"),
            patch(f"{_BUILDER}._install_tied_kv"),
        ):
            Gemma4ModelBuilder(model_config).build_model(
                pg_collection, pre_process=False, post_process=False, vp_stage=1
            )

        assert block_spec.call_args.args == (model_config.transformer,)
        assert block_spec.call_args.kwargs["vp_stage"] == 1

    @pytest.mark.parametrize(
        "layout", [None, "Et*5|t*5|t*5|t*5|t*5|t*5L"], ids=["uniform", "custom-layout"]
    )
    def test_builds_virtual_pipeline_stage_slice(self, layout):
        hf_cfg = _moe_hf_config()
        hf_cfg.num_hidden_layers = 30
        hf_cfg.layer_types = (["sliding_attention"] * 5 + ["full_attention"]) * 5
        model_config = Gemma4Bridge().hf_config_to_model_config(hf_cfg)
        transformer = model_config.transformer
        transformer.pipeline_model_parallel_size = 3
        transformer.virtual_pipeline_model_parallel_size = 2
        if layout is not None:
            from megatron.core.transformer.pipeline_parallel_layer_layout import (
                PipelineParallelLayerLayout,
            )

            transformer.pipeline_model_parallel_layout = PipelineParallelLayerLayout.from_str(
                layout, pipeline_model_parallel_size=3
            )

        with (
            patch(f"{_BUILDER}.HAVE_TE", False),
            patch("megatron.core.parallel_state.get_pipeline_model_parallel_rank", return_value=0),
            patch(
                "megatron.core.parallel_state.get_pipeline_model_parallel_world_size",
                return_value=3,
            ),
        ):
            block_spec = gemma4_moe_layer_spec(model_config, vp_stage=1)

        assert len(block_spec.layer_specs) == 5


@pytest.mark.parametrize("config_class", [Gemma4DenseTransformerConfig, Gemma4TransformerConfig])
def test_transformer_configs_declare_the_final_logit_softcapping(config_class):
    assert (
        config_class(num_layers=2, hidden_size=64, num_attention_heads=4).final_logit_softcapping
        == 30.0
    )


def test_dense_finalize_marks_double_wide_checkpoints_heterogeneous():
    transformer = Gemma4DenseTransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        use_double_wide_mlp=True,
        bf16=True,
        params_dtype=torch.bfloat16,
    )

    transformer.finalize()

    assert transformer.hetereogenous_dist_checkpoint is True


def test_moe_finalize_rejects_bypassed_execution_modes():
    transformer = Gemma4TransformerConfig(
        num_layers=2, hidden_size=64, num_attention_heads=4, moe_shared_expert_overlap=True
    )

    with pytest.raises(ValueError, match="moe_shared_expert_overlap=True"):
        transformer.finalize()
