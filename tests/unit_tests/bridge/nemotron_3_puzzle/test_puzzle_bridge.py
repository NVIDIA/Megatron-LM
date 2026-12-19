# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Check Puzzle's blockwise configuration and checkpoint layout without allocating weights."""

from unittest.mock import patch

import pytest
from transformers import AutoConfig

from megatron.bridge import AutoBridge
from megatron.bridge.models.nemotron.nemotron_3_puzzle.puzzle_bridge import Nemotron3PuzzleBridge
from megatron.bridge.models.nemotron.nemotron_3_puzzle.puzzle_hf_pretrained import (
    puzzle_75b_a9b_config,
)
from megatron.bridge.models.nemotron.nemotron_3_puzzle.recipes.puzzle import (
    nemotron_3_puzzle_pretrain_16gpu_gb200_bf16_config,
)
from megatron.core.models.hybrid import MTPSplit
from megatron.core.models.hybrid.hybrid_layer_allocation import parse_hybrid_layer_config_list
from megatron.core.transformer.attention_layer_config import AttentionLayerConfig
from megatron.core.transformer.moe.moe_layer_config import MoELayerConfig
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.config.utils import apply_config_overrides


def test_puzzle_builder_applies_overrides_before_expanding_blocks(monkeypatch):
    """Shared runtime edits reach every layer while expert dimensions remain block-specific."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: 16)
    recipe = nemotron_3_puzzle_pretrain_16gpu_gb200_bf16_config()
    apply_config_overrides(recipe, ["model.transformer.moe_aux_loss_coeff=0.002"])
    cfg = PretrainConfigContainer.from_dict(recipe.to_dict())
    cfg.finalize()
    model = cfg.model
    builder = model.get_builder_cls()(model)
    with patch("megatron.training.models.hybrid.HybridModel") as hybrid:
        hybrid.return_value.config = model.transformer
        builder.build_model(pg_collection=None, pre_process=True, post_process=True)
    layers = hybrid.call_args.kwargs["hybrid_layer_config_list"]
    parse_hybrid_layer_config_list(layers, expected_num_layers=88, expected_mtp_num_layers=1)
    assert layers[-3] is MTPSplit
    assert isinstance(layers[-2], AttentionLayerConfig)
    assert isinstance(layers[-1], MoELayerConfig)
    assert [
        (layer.moe_ffn_hidden_size, layer.moe_router_topk)
        for layer in (layers[1], layers[87], layers[-1])
    ] == [(1280, 4), (2048, 18), (2688, 22)]
    assert all(
        layer.moe_aux_loss_coeff == 0.002 for layer in layers if isinstance(layer, MoELayerConfig)
    )
    assert layers[1].max_seq_length_per_sample == cfg.data.dataset.sequence_length
    restored = PretrainConfigContainer.from_dict(cfg.to_dict()).model
    assert restored.hybrid_layer_config_list[-3] is MTPSplit
    assert restored.hybrid_layer_config_list[-1].moe_router_topk == 22
    layers[1].moe_router_topk = 1
    assert layers[3].moe_router_topk == 8
    assert model.block_configs[1]["num_experts_per_tok"] == 4


def test_puzzle_hf_round_trip_and_mappings(tmp_path):
    """The HF architecture and asymmetric decoder/MTP namespaces survive conversion."""
    source = puzzle_75b_a9b_config()
    source.save_pretrained(tmp_path)
    hf_config = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)
    model = AutoBridge.from_hf_config(hf_config).get_model_config()
    exported = Nemotron3PuzzleBridge.megatron_to_hf_config(model)
    assert exported["block_configs"] == source.block_configs
    assert exported["mtp_block_configs"] == source.mtp_block_configs
    assert exported["architectures"] == ["NemotronHPuzzleForCausalLM"]
    assert "moe_intermediate_size" not in exported

    bridge = Nemotron3PuzzleBridge()
    bridge.hf_config = hf_config
    registry = bridge.mapping_registry()
    lookup = registry.megatron_to_hf_lookup
    assert lookup("embedding.word_embeddings.weight").hf_param == "model.embeddings.weight"
    assert lookup("decoder.layers.7.self_attention.linear_qkv.weight").hf_param == {
        key: f"model.layers.7.mixer.{key}_proj.weight" for key in ("q", "k", "v")
    }
    assert lookup("decoder.layers.3.mlp.experts.linear_fc1.weight9").hf_param == (
        "model.layers.3.mixer.experts.9.up_proj.weight"
    )
    assert (
        lookup("mtp.layers.0.final_layernorm.weight").hf_param
        == "mtp.layers.1.final_layernorm.weight"
    )
    assert (
        registry.hf_to_megatron_lookup("mtp.layers.1.final_layernorm.weight").megatron_param
        == "mtp.layers.0.final_layernorm.weight"
    )
    assert lookup(
        "mtp.layers.0.mtp_model_layer.layers.0.self_attention.linear_qkv.weight"
    ).hf_param["q"] == ("mtp.layers.0.mixer.q_proj.weight")
    for hf_name, megatron_name in (
        ("model.layers.0.norm.weight", "decoder.layers.0.mixer.in_proj.layer_norm_weight"),
        ("model.layers.1.norm.weight", "decoder.layers.1.pre_mlp_layernorm.weight"),
        (
            "model.layers.7.norm.weight",
            "decoder.layers.7.self_attention.linear_qkv.layer_norm_weight",
        ),
        (
            "mtp.layers.1.norm.weight",
            "mtp.layers.0.mtp_model_layer.layers.1.pre_mlp_layernorm.weight",
        ),
    ):
        assert registry.hf_to_megatron_lookup(hf_name).megatron_param == megatron_name
        assert lookup(megatron_name).hf_param == hf_name


def test_puzzle_rejects_invalid_routing():
    """An invalid per-layer top-k must fail even when the shared top-k is valid."""
    model = AutoBridge.from_hf_config(puzzle_75b_a9b_config()).get_model_config()
    model.block_configs[1]["num_experts_per_tok"] = model.num_moe_experts + 1
    with pytest.raises(ValueError, match="top-k at block 1"):
        model.validate()
