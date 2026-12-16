# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.


import pytest
import torch
from safetensors.torch import load_file

from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.bridge.conversion.checkpoint import temporary_distributed_context
from megatron.bridge.conversion.peft import merge_hf_adapter
from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.training.config import (
    CheckpointConfig,
    InferenceConfigContainer,
    InferenceSetupConfig,
)
from megatron.training.peft import LoRAConfig


def test_native_checkpoint_exports_and_merges_llama_qkv(tmp_path):
    """Both GQA layers must recover the correct rows and alpha/rank on the HF base."""
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        pytest.skip("Offline conversion runs in one process")
    from transformers import LlamaConfig, LlamaForCausalLM

    base = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=2,
            vocab_size=16,
        )
    )
    path = tmp_path / "base"
    base.save_pretrained(path)
    bridge = AutoBridge.from_hf_pretrained(path)
    config = bridge.get_model_config()
    config.peft = LoRAConfig(dim=2, alpha=4)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    InferenceConfigContainer(
        model=config, checkpoint=CheckpointConfig(), inference=InferenceSetupConfig()
    ).to_yaml(str(checkpoint / "run_config.yaml"))
    prefix = "decoder.layers.self_attention.linear_qkv.adapter."
    a = torch.arange(32, dtype=torch.float32).reshape(2, 2, 8) / 32
    b = torch.arange(64, dtype=torch.float32).reshape(2, 16, 2) / 64
    with temporary_distributed_context():
        dist_checkpointing.save(
            {
                prefix + key: ShardedTensor.from_rank_offsets(prefix + key, value)
                for key, value in (("linear_in.weight", a), ("linear_out.weight", b))
            },
            str(checkpoint),
        )
    output = tmp_path / "adapter"
    bridge.export_adapter_ckpt(checkpoint, output)
    weights = load_file(output / "adapter_model.safetensors")
    assert len(weights) == 12
    pytest.importorskip("peft")
    q = base.model.layers[1].self_attn.q_proj.weight.detach().clone()
    expected = q + 2 * b[1, [0, 1, 2, 3, 8, 9, 10, 11]] @ a[1]
    merged = merge_hf_adapter(base, str(output))
    torch.testing.assert_close(merged.model.layers[1].self_attn.q_proj.weight, expected)


def test_packed_expert_factors_merge_into_separate_hf_parameters(tmp_path):
    import json
    from types import SimpleNamespace

    from safetensors.torch import save_file
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
    from megatron.bridge.conversion.peft import _convert_adapter_weights
    from megatron.bridge.models.qwen.qwen35.qwen35_bridge import _moe_routed_expert_mappings

    pytest.importorskip("peft")
    base = Qwen3MoeForCausalLM(
        Qwen3MoeConfig(
            num_experts=2,
            num_experts_per_tok=1,
            num_hidden_layers=1,
            hidden_size=8,
            moe_intermediate_size=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            vocab_size=16,
        )
    )
    experts = base.model.layers[0].mlp.experts
    registry = MegatronMappingRegistry(*_moe_routed_expert_mappings("model.", "", True))
    config = SimpleNamespace(peft=LoRAConfig(dim=2), transformer=SimpleNamespace(num_moe_experts=2))
    tensors, expected = {}, {}
    for projection, target in [("linear_fc1", "gate_up_proj"), ("linear_fc2", "down_proj")]:
        weight = getattr(experts, target).detach()
        a = torch.randn(2, 2, weight.shape[-1])
        b = torch.randn(2, weight.shape[1], 2)
        stem = f"decoder.layers.0.mlp.experts.experts.{projection}.adapter."
        tensors[stem + "linear_in.weight"] = a
        tensors[stem + "linear_out.weight"] = b
        expected[target] = weight + b @ a
    weights, modules, parameters, _ = _convert_adapter_weights(tensors, config, registry)
    (tmp_path / "adapter_config.json").write_text(
        json.dumps(
            dict(
                peft_type="LORA",
                task_type="CAUSAL_LM",
                r=2,
                lora_alpha=2,
                target_modules=modules,
                target_parameters=parameters,
            )
        )
    )
    save_file(weights, str(tmp_path / "adapter_model.safetensors"))
    merged = merge_hf_adapter(base, str(tmp_path))
    for target, value in expected.items():
        torch.testing.assert_close(getattr(merged.model.layers[0].mlp.experts, target), value)


def test_split_gdn_and_canonical_mlp_export_the_requested_hf_projections():
    from types import SimpleNamespace

    from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
    from megatron.bridge.conversion.param_mapping import GatedMLPMapping, GDNLinearMappingSeparate
    from megatron.bridge.conversion.peft import _convert_adapter_weights

    config = SimpleNamespace(
        peft=LoRAConfig(dim=2),
        transformer=SimpleNamespace(
            linear_key_head_dim=2,
            linear_value_head_dim=2,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
        ),
    )
    registry = MegatronMappingRegistry(
        GDNLinearMappingSeparate(
            "gdn.in_proj.weight", "gdn.qkv.weight", "gdn.z.weight", "gdn.b.weight", "gdn.a.weight"
        ),
        GatedMLPMapping("mlp.linear_fc1.weight", "mlp.gate.weight", "mlp.up.weight"),
    )
    sections = {
        name: torch.randn(rows, 2)
        for name, rows in zip(("query", "key", "value", "z", "beta", "alpha"), (4, 4, 8, 8, 4, 4))
    }
    a = torch.randn(2, 8)
    tensors = {
        "gdn.in_proj.adapter.linear_in.weight": a,
        "mlp.linear_fc1.adapter.adapter_up.linear_in.weight": a,
        "mlp.linear_fc1.adapter.adapter_up.linear_out.weight": torch.ones(4, 2),
    }
    tensors.update({f"gdn.in_proj.adapter.linear_out.weight.{k}": v for k, v in sections.items()})
    weights, modules, _, _ = _convert_adapter_weights(tensors, config, registry)
    assert modules == ["gdn.a", "gdn.b", "gdn.qkv", "gdn.z", "mlp.up"]
    torch.testing.assert_close(
        weights["base_model.model.gdn.qkv.lora_B.weight"],
        torch.cat([sections[k] for k in ("query", "key", "value")]),
    )
    torch.testing.assert_close(weights["base_model.model.gdn.a.lora_B.weight"], sections["alpha"])
    torch.testing.assert_close(weights["base_model.model.gdn.b.lora_B.weight"], sections["beta"])
