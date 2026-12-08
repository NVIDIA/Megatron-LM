# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Ergo serving-layout conversion on small, synthetic safetensors."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from megatron.bridge.models.ergo.conversion import copy_ergo_rows
from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource, StateDict


@pytest.fixture
def config():
    return SimpleNamespace(
        num_moe_experts=4, num_attention_heads=4, num_query_groups=2, kv_channels=2
    )


def test_mxfp4_reads_only_the_requested_expert_rows(tmp_path, config):
    name = "layers.1.feed_forward.up_proj"
    shape = (7, 64)
    # 0x32 = [+1, +1.5] before the E8M0 block exponent is applied.
    packed = torch.full((4, 7, 32), 0x32, dtype=torch.uint8)
    scales = torch.full((4, 7, 2), 127, dtype=torch.uint8)
    scales[3, 4:6] = torch.tensor([[128, 126], [127, 129]], dtype=torch.uint8)
    save_file({name: packed, name + "_scale": scales}, tmp_path / "model.safetensors")
    source = SafeTensorsStateSource(tmp_path)
    state = StateDict(source)
    target = torch.empty((2, 64), dtype=torch.float32)
    copy_ergo_rows(
        target, 4, shape, name, "decoder.layers.1.mlp.experts.linear_fc1.weight3", config, state
    )
    block = torch.tensor([1.0, 1.5] * 16)
    expected = torch.stack([torch.cat([2 * block, block / 2]), torch.cat([block, 4 * block])])
    torch.testing.assert_close(target, expected, atol=0, rtol=0)


def test_bf16_expert_and_scale_use_different_axes(config):
    name = "layers.1.feed_forward.down_proj"
    stack = torch.arange(4 * 5 * 7, dtype=torch.float32).reshape(4, 5, 7).to(torch.bfloat16)
    target = torch.empty(3, 5, dtype=torch.bfloat16)
    copy_ergo_rows(
        target,
        2,
        (7, 5),
        name,
        "decoder.layers.1.mlp.experts.linear_fc2.weight2",
        config,
        {name: stack},
    )
    assert torch.equal(target, stack[2, :, 2:5].T)
    name = "layers.1.feed_forward.expert_output_norm.scale"
    gains = torch.arange(28, dtype=torch.float32).reshape(4, 7)
    target = torch.empty(3)
    copy_ergo_rows(
        target,
        1,
        (7,),
        name,
        "decoder.layers.1.mlp.experts.local_experts.3.post_norm.weight",
        config,
        {name: gains},
    )
    assert torch.equal(target, gains[3, 1:4])


def test_qkv_uneven_shard_crosses_group_boundary(config):
    name = "layers.0.attention.wqkv.weight"
    weights = torch.arange(16).reshape(16, 1)
    target = torch.empty(9, 1, dtype=torch.int64)
    copy_ergo_rows(
        target,
        3,
        (16, 1),
        name,
        "decoder.layers.0.self_attention.linear_qkv.weight",
        config,
        {name: weights},
    )
    assert target[:, 0].tolist() == [3, 8, 9, 12, 13, 4, 5, 6, 7]


def test_square_shared_projection_is_always_transposed(config):
    name = "layers.1.feed_forward.shared_up_proj"
    weight = torch.arange(16).reshape(4, 4)
    target = torch.empty(2, 4, dtype=torch.int64)
    copy_ergo_rows(
        target,
        2,
        (4, 4),
        name,
        "decoder.layers.1.mlp.shared_experts.linear_fc1.weight",
        config,
        {name: weight},
    )
    assert torch.equal(target, weight.T[2:4])


def test_reject_incomplete_or_malformed_expert_layout(config):
    name = "layers.1.feed_forward.up_proj"
    weight = torch.zeros(4, 7, 31, dtype=torch.uint8)
    state = {name: weight, name + "_scale": torch.ones(4, 7, 2, dtype=torch.uint8)}
    with pytest.raises(ValueError, match="packed geometry"):
        copy_ergo_rows(
            torch.empty(3, 64),
            0,
            (7, 64),
            name,
            "decoder.layers.1.mlp.experts.linear_fc1.weight0",
            config,
            state,
        )


@pytest.mark.parametrize("requested", [None, torch.bfloat16])
def test_bf16_export_retains_fp32_router_and_gains(requested):
    from megatron.bridge.models.ergo.ergo_bridge import ErgoBridge

    keys = (
        "layers.1.attention.wqkv.weight",
        "layers.1.feed_forward.up_proj",
        "layers.1.feed_forward.gate_kernel",
        "layers.1.feed_forward.expert_output_norm.scale",
        "tok_embeddings.weight",
    )
    weights = {key: torch.tensor([1.0009765625]) for key in keys}
    result = ErgoBridge._cast_export_weight_dtype(weights, requested)
    assert all(result[key].dtype == torch.bfloat16 for key in keys[:2])
    assert all(torch.equal(result[key], weights[key]) for key in keys[2:])
    assert all(result[key].dtype == torch.float32 for key in keys[2:])


@pytest.mark.parametrize("ep", [1, 2, 4])
def test_export_stacks_experts_by_global_id_in_checkpoint_dtype(ep):
    from megatron.bridge.models.ergo.ergo_bridge import ErgoBridge

    bridge = ErgoBridge()
    key = "layers.1.feed_forward.down_proj"
    config = SimpleNamespace(num_moe_experts=8)
    buffers, sources = {}, {}
    per_rank = config.num_moe_experts // ep
    # EP peers contribute the same local slot, which is strided in the global
    # expert numbering. Test arrival in reverse rather than storage order.
    for slot in reversed(range(per_rank)):
        weight = torch.arange(slot, config.num_moe_experts, per_rank).float().reshape(ep, 1, 1)
        name = f"decoder.layers.1.mlp.experts.linear_fc2.weight{slot}"
        task = SimpleNamespace(
            param_name=name, mapping=SimpleNamespace(ep_size=ep), weight_dtype=None
        )
        result = bridge._accumulate_grouped_export(
            task, {key: weight if ep > 1 else weight[0]}, config, buffers, {}, sources
        )
        if slot:
            assert result is None
            assert buffers[key][0].dtype == torch.bfloat16
    assert not buffers
    assert len(sources[key]) == per_rank
    expected = torch.arange(config.num_moe_experts).bfloat16()
    torch.testing.assert_close(result[key][:, 0, 0], expected, atol=0, rtol=0)


def test_compact_hf_metadata_restores_dense_prefix_and_local_window(tmp_path):
    import json

    from megatron.bridge import AutoBridge

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["ErgoForCausalLM"],
                "model_type": "ergo",
                "num_hidden_layers": 4,
                "hidden_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 512,
                "sliding_window": 16,
            }
        )
    )
    bridge = AutoBridge.from_hf_pretrained(tmp_path)
    config = bridge.get_model_config()
    assert config.transformer.window_size == (15, 0)
    assert config.transformer.moe_layer_freq == [0, 1, 1, 1]
    assert config.transformer.moe_router_topk_scaling_factor == 8**0.5


def test_mxfp4_source_manifest_detects_missing_scale_and_unused_weight():
    from megatron.bridge.models.ergo.conversion import validate_source_keys

    name = "layers.1.feed_forward.up_proj"
    tasks = [SimpleNamespace(mapping=SimpleNamespace(hf_param=name))]
    assert validate_source_keys(tasks, [name, name + "_scale"], mxfp4=True) == 2
    with pytest.raises(ValueError, match=r"missing=\[.*up_proj_scale.*unexpected=\[.*unused"):
        validate_source_keys(tasks, [name, "unused"], mxfp4=True)
