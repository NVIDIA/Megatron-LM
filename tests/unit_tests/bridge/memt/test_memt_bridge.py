# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for Bridge-local MemT-1.0-Pro config, builder, and HF mapping registry."""

from __future__ import annotations

import pytest
import torch

from megatron.bridge.conversion.model_bridge import get_model_bridge
from megatron.bridge.models.memt import (
    MemTBridge,
    MemTConfig,
    MemTModelBuilder,
    MemTModelConfig,
    MemTTransformerConfig,
)
from megatron.bridge.models.nemotron.nemotron_3.nemotron_3_bridge import Nemotron3Bridge


def test_memt_model_config_roundtrip_and_validation():
    """MemTModelConfig serializes, deserializes, and validates MemT constraints."""
    cfg = MemTModelConfig(
        transformer=MemTTransformerConfig(
            num_layers=4,
            hidden_size=256,
            ffn_hidden_size=512,
            num_attention_heads=4,
            num_query_groups=2,
            kv_channels=64,
            bf16=True,
            params_dtype=torch.bfloat16,
            memt=MemTConfig(
                enabled=True,
                gdn_version="stable_gdn2",
                decay_gate_rank=64,
                output_gate_rank=64,
                layer_ids=(1, 3),
            ),
        ),
        hybrid_layer_pattern="M*M*",
        vocab_size=512,
        seq_length=1024,
    )
    cfg.finalize()
    assert isinstance(cfg.transformer, MemTTransformerConfig)
    assert cfg.transformer.memt.layer_ids == (1, 3)
    assert cfg.builder == "megatron.bridge.models.memt.memt_builder.MemTModelBuilder"

    payload = cfg.as_dict()
    restored = MemTModelConfig.from_dict(payload)
    assert isinstance(restored, MemTModelConfig)
    assert restored.transformer.memt == cfg.transformer.memt


def test_memt_model_config_rejects_tp_gt_1_and_bad_cp_divisibility():
    """MemTModelConfig.finalize rejects TP > 1 and non-divisible CP head geometry."""
    bad_tp = MemTModelConfig(
        transformer=MemTTransformerConfig(
            num_layers=2,
            hidden_size=256,
            ffn_hidden_size=512,
            num_attention_heads=4,
            num_query_groups=2,
            kv_channels=64,
            tensor_model_parallel_size=2,
            memt=MemTConfig(enabled=True),
        ),
        hybrid_layer_pattern="M*",
        vocab_size=512,
        seq_length=256,
    )
    with pytest.raises(ValueError, match="tensor_model_parallel_size"):
        bad_tp.finalize()

    bad_cp = MemTModelConfig(
        transformer=MemTTransformerConfig(
            num_layers=2,
            hidden_size=256,
            ffn_hidden_size=512,
            num_attention_heads=4,
            num_query_groups=2,
            kv_channels=64,
            context_parallel_size=4,
            memt=MemTConfig(enabled=True, head_mode="gqa"),
        ),
        hybrid_layer_pattern="M*",
        vocab_size=512,
        seq_length=256,
    )
    with pytest.raises(ValueError, match="divisible by cp_size"):
        bad_cp.finalize()


def test_memt_bridge_mappings_and_no_nemotron3_collision():
    """MemTBridge extends Nemotron3Bridge without overriding NemotronHForCausalLM registration."""
    bridge = MemTBridge()
    registry = bridge.mapping_registry()
    megatron_patterns = {m.megatron_param for m in registry.mappings}

    assert "decoder.layers.*.input_layernorm.weight" in megatron_patterns
    assert "decoder.layers.*.self_attention.memt_memory.in_proj.weight" in megatron_patterns
    assert "decoder.layers.*.self_attention.memt_memory.decay_bias" in megatron_patterns
    assert "decoder.layers.*.self_attention.memt_memory.o_norm.weight" in megatron_patterns
    assert "decoder.layers.*.self_attention.linear_qkv.weight" in megatron_patterns

    # NemotronHForCausalLM remains bound to Nemotron3Bridge.
    assert isinstance(get_model_bridge("NemotronHForCausalLM"), Nemotron3Bridge)
    assert isinstance(get_model_bridge("MemTNemotronHForCausalLM"), MemTBridge)
    assert MemTModelBuilder is not None
