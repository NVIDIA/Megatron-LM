# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import torch

from megatron.bridge.conversion.model_bridge import HFWeightTuple
from megatron.bridge.conversion.peft_bridge import (
    build_adapter_config_dict,
    convert_adapter_weights_to_peft_state,
    infer_rank_pattern_from_adapter_weights,
)
from megatron.training.ckpt.hf_export import hf_weights_dir, resolve_hf_source
from megatron.training.peft.config import LoRAConfig


def _cfg(hf_source_path=None, hf_model_id=None, tokenizer_model=None):
    metadata = {"hf_model_id": hf_model_id} if hf_model_id else {}
    return SimpleNamespace(
        checkpoint=SimpleNamespace(hf_source_path=hf_source_path),
        model=SimpleNamespace(extra_checkpoint_metadata=metadata),
        tokenizer=SimpleNamespace(tokenizer_model=tokenizer_model),
    )


def test_resolve_hf_source_precedence():
    assert resolve_hf_source(_cfg("explicit", "recorded", "tok")) == "explicit"
    assert resolve_hf_source(_cfg(None, "recorded", "tok")) == "recorded"
    assert resolve_hf_source(_cfg(None, None, "tok")) == "tok"
    assert resolve_hf_source(_cfg()) is None
    assert hf_weights_dir("/ckpt/iter_0000010") == "/ckpt/iter_0000010/hf"


def test_adapter_weights_convert_to_peft_layout():
    prefix = "model.layers.0.self_attn.q_proj"
    weights = [
        HFWeightTuple(f"{prefix}.lora_A.weight", torch.zeros(8, 16)),
        HFWeightTuple(f"{prefix}.lora_B.weight", torch.zeros(16, 8)),
    ]
    state, module_names, target_parameters = convert_adapter_weights_to_peft_state(weights)

    assert set(state) == {
        f"base_model.model.{prefix}.lora_A.weight",
        f"base_model.model.{prefix}.lora_B.weight",
    }
    assert target_parameters == []
    assert infer_rank_pattern_from_adapter_weights(weights, default_rank=8) == {}
    assert list(infer_rank_pattern_from_adapter_weights(weights, default_rank=32).values()) == [8]

    config = build_adapter_config_dict(
        LoRAConfig(dim=8, alpha=16.0),
        target_modules=["q_proj"],
        base_model_name_or_path="org/base",
    )
    assert config["peft_type"] == "LORA"
    assert (config["r"], config["lora_alpha"]) == (8, 16.0)
    assert config["base_model_name_or_path"] == "org/base"
    assert config["use_dora"] is False
