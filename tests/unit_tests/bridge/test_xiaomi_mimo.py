# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Independent conversion checks for asymmetric QKV and source-shard quantization."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

from megatron.bridge.models.xiaomi_mimo.modeling.attention import XiaomiMiMoAttention
from megatron.bridge.models.xiaomi_mimo.text_only import XiaomiMiMoTextStateSource
from megatron.bridge.models.xiaomi_mimo.xiaomi_mimo_bridge import (
    XiaomiMiMoBridge,
    XiaomiMiMoQKVMapping,
)
from megatron.bridge.models.xiaomi_mimo.xiaomi_mimo_config import XiaomiMiMoModelConfig
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.unit


def model_config():
    source = PretrainedConfig(
        attention_projection_layout="fused_qkv",
        hidden_act="silu",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        num_hidden_layers=4,
        hidden_size=256,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=192,
        intermediate_size=512,
        layernorm_epsilon=1e-6,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        initializer_range=0.02,
        hybrid_layer_pattern=[0, 1, 1, 0],
        moe_layer_freq=[0, 1, 1, 1],
        swa_num_attention_heads=64,
        swa_num_key_value_heads=8,
        swa_head_dim=192,
        v_head_dim=128,
        swa_v_head_dim=128,
        partial_rotary_factor=0.334,
        rope_theta=1e7,
        swa_rope_theta=1e4,
        sliding_window=128,
        attention_value_scale=0.707,
        add_swa_attention_sink_bias=True,
        add_full_attention_sink_bias=False,
        vocab_size=512,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    return XiaomiMiMoBridge().hf_config_to_model_config(source)


def test_hybrid_pp_schedule_and_config_serialization():
    config = model_config()
    config.transformer.pipeline_model_parallel_size = 2
    config.transformer.context_parallel_size = 8
    config.finalize()
    assert config.hybrid_layer_pattern == "*-*E|*E*E"
    assert config.transformer.cp_comm_type == [
        "p2p",
        "p2p",
        "a2a",
        "p2p",
        "a2a",
        "p2p",
        "p2p",
        "p2p",
    ]
    restored = XiaomiMiMoModelConfig.from_dict(config.as_dict())
    restored.finalize()
    assert restored.transformer.xiaomi_mimo_swa_pattern == [0, 1, 1, 0]
    assert restored.hybrid_stack_spec is config.hybrid_stack_spec
    exported = XiaomiMiMoBridge.megatron_to_hf_config(restored)
    assert exported["num_hidden_layers"] == 4
    assert exported["hybrid_layer_pattern"] == [0, 1, 1, 0]


def test_reject_tp2_cp8_before_allocating_model():
    config = model_config()
    config.transformer.tensor_model_parallel_size = 2
    config.transformer.context_parallel_size = 8
    with pytest.raises(ValueError, match="TP\\*CP"):
        config.finalize()


@pytest.mark.parametrize("swa", [False, True], ids=["global", "sliding_window"])
def test_deterministic_mode_checks_only_sinks_used_by_the_schedule(swa):
    config = model_config()
    t = config.transformer
    t.deterministic_mode = True
    t.xiaomi_mimo_swa_pattern = [int(swa)] * len(t.xiaomi_mimo_swa_pattern)
    t.xiaomi_mimo_swa_sink = t.xiaomi_mimo_global_sink = True
    with pytest.raises(ValueError, match="deterministic_mode.*attention sinks"):
        config.finalize()

    # The other kind of layer still has its sink enabled but never executes.
    if swa:
        t.xiaomi_mimo_swa_sink = False
    else:
        t.xiaomi_mimo_global_sink = False
    config.finalize()


def test_asymmetric_qkv_group_order():
    mapping = XiaomiMiMoQKVMapping("qkv", "qkv", heads=4, groups=2, qk_dim=2, v_dim=1)
    assert mapping.local_hf_param_specs("qkv") == ()
    hf = torch.arange(14).reshape(14, 1)
    expected = torch.tensor([0, 1, 2, 3, 8, 9, 12, 4, 5, 6, 7, 10, 11, 13]).reshape(14, 1)
    owner = torch.nn.Module()
    with pytest.raises(ValueError, match="canonical local HF views"):
        mapping.local_hf_params(expected.bfloat16(), global_param_name="qkv", megatron_module=owner)
    with pytest.raises(ValueError, match="interleaved QKV"):
        mapping.local_mxfp8_params(
            expected.to(torch.float8_e4m3fn),
            torch.ones(1),
            global_param_name="qkv",
            megatron_module=owner,
        )
    torch.testing.assert_close(mapping.interleave(hf), expected)
    torch.testing.assert_close(mapping.uninterleave(expected), hf)
    for shard, group in zip(mapping.interleave(hf).chunk(2), expected.chunk(2)):
        torch.testing.assert_close(shard, group)


def test_quant_export_handles_qkv_selection():
    mapping = XiaomiMiMoQKVMapping("native.qkv", "hf.qkv", heads=4, groups=2, qk_dim=2, v_dim=1)
    owner = torch.nn.Module()
    hf = torch.arange(14, dtype=torch.bfloat16).reshape(-1, 1)
    native = mapping.interleave(hf)

    def unexpected_quantizer(weight, block_size):
        pytest.fail("The QKV mapping must resolve row order before invoking a quantizer.")

    selected = {"native.qkv"}
    with pytest.raises(ValueError, match="quantized QKV export"):
        mapping.megatron_to_hf_quant(native, owner, selected.__contains__, unexpected_quantizer)
    selected.clear()
    exported = mapping.megatron_to_hf_quant(
        native, owner, selected.__contains__, unexpected_quantizer
    )
    assert set(exported) == {"hf.qkv"}
    torch.testing.assert_close(exported["hf.qkv"], hf, rtol=0, atol=0)


def test_qkv_lora_export_matches_a_native_merge(monkeypatch):
    bridge = XiaomiMiMoBridge()
    bridge.hf_config = SimpleNamespace(
        hybrid_layer_pattern=[0],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        v_head_dim=1,
        add_full_attention_sink_bias=False,
        moe_layer_freq=[0],
    )
    prefix = "decoder.layers.0.self_attention.linear_qkv"
    mapping = bridge.mapping_registry().megatron_to_hf_lookup(prefix + ".weight")
    model = torch.nn.Module()
    model.config = SimpleNamespace(num_moe_experts=None)
    a = torch.tensor([[2.0, -3.0]])
    b = torch.arange(14.0).reshape(14, 1)
    base = torch.arange(28.0).reshape(14, 2)
    adapter = SimpleNamespace(
        linear_in=SimpleNamespace(weight=a), linear_out=SimpleNamespace(weight=b)
    )
    monkeypatch.setattr(
        bridge,
        "_megatron_global_adapters_info_all_pp_ranks",
        lambda _: [(prefix + ".adapter", prefix, False, True, False, 1, 1, 0, 0)],
    )
    monkeypatch.setattr(bridge, "_get_adapter_wrap_module", lambda *_: (adapter, model))
    monkeypatch.setattr("megatron.core.parallel_state.get_pipeline_model_parallel_rank", lambda: 0)

    exported = dict(bridge.stream_adapter_weights_megatron_to_hf([model], show_progress=False))
    hf_prefix = mapping.hf_param.removesuffix(".weight")
    hf_delta = exported[hf_prefix + ".lora_B.weight"] @ exported[hf_prefix + ".lora_A.weight"]
    hf_base = mapping.megatron_to_hf(base, model)
    expected = mapping.megatron_to_hf(base + b @ a, model)[mapping.hf_param]
    torch.testing.assert_close(hf_base[mapping.hf_param] + hf_delta, expected)

    tasks = bridge.build_adapter_conversion_tasks([model])[prefix]
    weights = bridge.materialize_adapter_weights(tasks)
    merged = bridge._merge_lora_adapter_weights([model], hf_base, weights)
    torch.testing.assert_close(merged[mapping.hf_param], expected)


def test_fp8_source_shards_have_independent_padded_scale_grids():
    bridge = XiaomiMiMoBridge()
    bridge.hf_config = SimpleNamespace(
        xiaomi_mimo_checkpoint_tp_size=2,
        hybrid_layer_pattern=[0],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=192,
        v_head_dim=128,
    )
    name = "model.layers.0.self_attn.qkv_proj.weight"
    # Each source shard has 384 Q + 192 K + 128 V = 704 rows.
    # Six scale rows per shard, including a partial last block.
    weight = torch.ones(1408, 128).to(torch.float8_e4m3fn)
    scales = torch.arange(1, 13, dtype=torch.float32).reshape(12, 1)
    actual = bridge.maybe_modify_loaded_hf_weight(name, {name: weight, name + "_scale_inv": scales})
    shards = []
    for rank in range(2):
        rows = torch.tensor([rank * 6 + row // 128 + 1 for row in range(704)])
        shards.append(rows[:, None].expand(704, 128).float())
    expected = torch.cat(
        [
            shards[0][:384],
            shards[1][:384],
            shards[0][384:576],
            shards[1][384:576],
            shards[0][576:],
            shards[1][576:],
        ]
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_mxfp4_expert_nibbles_and_scales():
    bridge = XiaomiMiMoBridge()
    name = "model.layers.1.mlp.experts.0.gate_proj.weight"
    # E2M1 codes 1 and 2 represent 0.5 and 1; E8M0 byte128 represents scale2.
    actual = bridge.maybe_modify_loaded_hf_weight(
        name,
        {
            name: torch.full((1, 16), 0x21, dtype=torch.uint8),
            name + "_scale": torch.tensor([[128]], dtype=torch.uint8),
        },
    )
    expected = torch.tensor([[1.0, 2.0] * 16], dtype=actual.dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_incremental_import_declares_mxfp4_scale_dependency():
    name = "model.layers.1.mlp.experts.0.gate_proj.weight"
    assert XiaomiMiMoBridge.get_hf_import_param_names(name, {name, name + "_scale"}) == (
        name,
        name + "_scale",
    )


def test_attention_flops_use_this_layer_geometry():
    attention = XiaomiMiMoAttention.__new__(XiaomiMiMoAttention)
    torch.nn.Module.__init__(attention)
    attention.config = SimpleNamespace(
        num_attention_heads=64, num_query_groups=4, hidden_size=4096, window_size=None
    )
    attention.qk_dim, attention.v_dim = 192, 128
    stats = dict(total_real_tokens_in_batch=256, seqlen_squared_sum_in_batch=256**2)
    projections = 2 * 256 * 4096 * (64 * 192 + 4 * (192 + 128) + 64 * 128)
    attention_work = 2 * 64 * (192 + 128) * (256 * 257 // 2)
    assert attention.estimate_flops(**stats) == projections + attention_work
    assert attention.estimate_flops(**stats, include_backward=True) == 3 * (
        projections + attention_work
    )


def test_bf16_export_preserves_fp32_routing_bias():
    name = "model.layers.1.mlp.gate.e_score_correction_bias"
    bias = torch.tensor([12.007295608520508, 12.00866413116455], dtype=torch.float32)
    assert bias.bfloat16()[0] == bias.bfloat16()[1]
    converted = XiaomiMiMoBridge._cast_export_weight_dtype(
        {name: bias, "model.layers.1.mlp.gate.weight": torch.ones(2, 4)}, torch.bfloat16
    )
    assert converted[name].dtype == torch.float32
    torch.testing.assert_close(converted[name], bias, rtol=0, atol=0)
    assert converted["model.layers.1.mlp.gate.weight"].dtype == torch.bfloat16


def test_text_source_reuses_projection_and_excludes_vision(tmp_path):
    text, vision = "model.layers.0.weight", "vision_encoder.weight"
    save_file({text: torch.ones(2), vision: torch.zeros(3)}, tmp_path / "model.safetensors")
    source = XiaomiMiMoTextStateSource(tmp_path)
    assert source.get_all_keys() == [text]
    assert source.key_to_filename_map is source.key_to_filename_map
    torch.testing.assert_close(source.load_tensors([text])[text], torch.ones(2))
    with pytest.raises(KeyError, match=vision):
        source.load_tensors([vision])


def test_export_reflects_native_rotary_and_router_overrides():
    config = model_config()
    t = config.transformer
    t.xiaomi_mimo_global_rope_base = 20000.0
    t.xiaomi_mimo_rotary_fraction = 0.5
    t.moe_router_topk_scaling_factor = 1.5
    t.attention_dropout = 0.1
    exported = XiaomiMiMoBridge.megatron_to_hf_config(config)
    assert exported["rope_parameters"]["rope_theta"] == exported["rope_theta"] == 20000.0
    assert (
        exported["rope_parameters"]["partial_rotary_factor"]
        == exported["partial_rotary_factor"]
        == 0.5
    )
    assert exported["routed_scaling_factor"] == 1.5
    assert exported["attention_dropout"] == 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_attention_matches_independent_sequences():
    """Compare the model's packed RoPE, attention, and projections with two dense forwards."""
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(1234)
        cfg = model_config()
        t = cfg.transformer
        # Equal 64-channel Q/K/V heads also exercise the packed wrapper on SM89.
        t.num_attention_heads, t.num_query_groups = 4, 2
        t.kv_channels = t.xiaomi_mimo_value_dim = 64
        t.xiaomi_mimo_rotary_fraction = 0.5
        t.gradient_accumulation_fusion = False
        t.bf16, t.params_dtype = True, torch.bfloat16
        cfg.finalize()
        groups = ProcessGroupCollection.use_mpu_process_groups()
        layer = XiaomiMiMoAttention(t, layer_number=1, pg_collection=groups).cuda()
        lengths = (16, 32)
        offsets = torch.tensor([0, lengths[0], sum(lengths)], device="cuda", dtype=torch.int32)
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=offsets,
            cu_seqlens_kv=offsets,
            max_seqlen_q=max(lengths),
            max_seqlen_kv=max(lengths),
        )
        hidden = torch.randn(
            sum(lengths), 1, t.hidden_size, device="cuda", dtype=t.params_dtype, requires_grad=True
        )
        upstream = torch.randn_like(hidden)
        dense = torch.cat([layer(seq.contiguous())[0] for seq in hidden.split(lengths)])
        output, _ = layer(hidden, packed_seq_params=packed)
        (dense_grad,) = torch.autograd.grad(dense, hidden, upstream)
        (packed_grad,) = torch.autograd.grad(output, hidden, upstream)
        for actual, reference in ((output, dense), (packed_grad, dense_grad)):
            error = torch.linalg.vector_norm(actual.float() - reference.float())
            assert error < 0.01 * torch.linalg.vector_norm(reference.float())
        with torch.no_grad():
            perturbed = hidden.clone()
            perturbed[: lengths[0]].neg_()
            changed, _ = layer(perturbed, packed_seq_params=packed)
            torch.testing.assert_close(changed[lengths[0] :], output[lengths[0] :], rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()
