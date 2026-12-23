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
"""Ergo HF config -> Megatron config translation, its refusals and the export config."""

import copy
import dataclasses
import functools

import pytest
import torch
import torch.nn.functional as F

from megatron.training.models.transforms import ModelTransformConfig
from tests.unit_tests.bridge.ergo import ergo_testing as et

pytestmark = [pytest.mark.single_rank]

# Toy values differ from ErgoConfig's defaults and each other, to catch a wrong key.
TOY_EXPECTED = {
    "num_layers": 16,  # 2 x 8 hybrid positions
    "hidden_size": 48,
    "num_attention_heads": 4,
    "num_query_groups": 2,
    "kv_channels": 12,
    "layernorm_epsilon": 1e-3,
    "window_size": (3, 0),  # local_attention_window 4, minus 1
    "rotary_base": 1e4,  # rope_parameters["sliding_attention"], not ErgoConfig.default_theta
    "ffn_hidden_size": 40,  # first_dense_intermediate_size, not intermediate_size (20)
    "moe_ffn_hidden_size": 16,
    "moe_shared_expert_intermediate_size": 28,
    "num_moe_experts": 8,
    "moe_router_topk": 2,
    "moe_router_topk_scaling_factor": 1.7,
    "vocab_size": 97,
}


def _translate(bridge_runtime, hf_config):
    return bridge_runtime.from_hf_config(hf_config).get_model_config()


def _field(model_config, name):
    owners = (model_config.transformer, model_config)
    for owner in owners[::-1] if name in ("rotary_base", "vocab_size") else owners:
        if hasattr(owner, name):
            return getattr(owner, name)
    raise AttributeError(name)


@pytest.fixture(scope="module")
def toy_model_config(bridge_runtime, toy_hf_config):
    return _translate(bridge_runtime, toy_hf_config)


def test_toy_translation(bridge_runtime, toy_hf_config, toy_model_config):
    before = toy_hf_config.to_dict()
    wrong = {
        name: (_field(toy_model_config, name), value)
        for name, value in TOY_EXPECTED.items()
        if _field(toy_model_config, name) != value
    }
    assert not wrong, f"{{field: (actual, expected)}}: {wrong}"
    _translate(bridge_runtime, toy_hf_config)
    assert toy_hf_config.to_dict() == before, "the translation must not modify the HF config"


LAYOUTS = {
    "default": {},
    "two_dense_blocks": {"num_dense_blocks": 2},
    "custom_layer_types": {
        "layer_types": [
            {"f": "full_attention", "s": "sliding_attention"}[kind] for kind in "fssffsfs"
        ]
    },
}


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_hybrid_layout_follows_hf_layer_types(bridge_runtime, layout):
    """HF layer i is attention at position 2i and FFN at 2i + 1; full attention is global NoPE."""
    hf_config = et.hf_config_from_dict(et.toy_config_dict(**LAYOUTS[layout]))
    model_config = _translate(bridge_runtime, hf_config)
    pattern = "".join("*" + ("-" if kind == "dense" else "E") for kind in hf_config.mlp_layer_types)
    window = [v for kind in hf_config.layer_types for v in (int(kind == "sliding_attention"), 0)]
    no_rope = [v for kind in hf_config.layer_types for v in (int(kind == "full_attention"), 0)]
    assert model_config.hybrid_layer_pattern.replace("|", "") == pattern
    assert [int(bool(v)) for v in model_config.transformer.window_attn_skip_freq] == window
    assert [int(bool(v)) for v in model_config.transformer.no_rope_freq] == no_rope


PIPELINE_SPLITS = {
    # (pattern, stages) -> segments: HF-layer pairs stay whole, earlier stages take the remainder.
    ("*-*E*E*E", 1): "*-*E*E*E",
    ("*-*E*E*E", 2): "*-*E|*E*E",
    ("*-*E*E*E*E", 3): "*-*E|*E*E|*E",
    ("*-*E*E*E*E*E*E", 3): "*-*E*E|*E*E|*E*E",
    ("*-*E*E*E", 4): "*-|*E|*E|*E",
    ("*-|*E*E*E", 1): "*-*E*E*E",  # an existing split is dropped
    ("*-*E|*E*E", 3): "*-*E|*E|*E",
}


@pytest.mark.parametrize(("pattern", "stages"), sorted(PIPELINE_SPLITS))
def test_pipeline_split_keeps_hf_layer_pairs(pattern, stages):
    from megatron.bridge.models.ergo.ergo_config import ergo_pipeline_layer_pattern

    assert ergo_pipeline_layer_pattern(pattern, stages) == PIPELINE_SPLITS[pattern, stages]


@pytest.mark.parametrize(
    ("pattern", "stages", "message"),
    [("*-*E*E*E", 5, r"4 Ergo layers cannot fill 5"), ("*-*E*E*", 2, r"pair every attention")],
    ids=["more_stages_than_layers", "unpaired_position"],
)
def test_pipeline_split_refusal(pattern, stages, message):
    from megatron.bridge.models.ergo.ergo_config import ergo_pipeline_layer_pattern

    with pytest.raises(ValueError, match=message):
        ergo_pipeline_layer_pattern(pattern, stages)


# HF config keys the bridge cannot represent: key -> (value, message).
HF_REFUSALS = {
    "global_attention_scale": (-1.0, r"global_attention_scale"),
    "source_tp_size": (2, r"source_tp_size"),
    "moe_latent_size": (64, r"moe_latent_size"),
    "moe_expert_output_rms_norm": (False, r"moe_expert_output_rms_norm"),
    "moe_routing_method": ("softmax_topk", r"moe_routing_method"),
    "num_experts_per_tok": (1, r"num_experts_per_tok=1"),
    "head_dim": (16, r"head_dim=16 must equal"),  # hidden_size // num_attention_heads is 12
}
# Unsupported quantization formats are refused in test_ergo_bridge.py::test_quantized_source_is_refused.


@pytest.mark.parametrize("key", sorted(HF_REFUSALS))
def test_hf_config_refusal(bridge_runtime, toy_model_config, key):
    value, message = HF_REFUSALS[key]
    hf_config = et.hf_config_from_dict(et.toy_config_dict(**{key: value}))
    with pytest.raises(ValueError, match=message):
        _translate(bridge_runtime, hf_config)


# validate() refusals, one case per check: (owner, field, value, message) on the toy. The first
# group the Ergo modules do not support, the second transformers' Ergo has no counterpart for.
REFUSED = [
    ("transformer", "virtual_pipeline_model_parallel_size", 2, r"virtual pipeline stages"),
    ("transformer", "expert_tensor_parallel_size", 2, r"expert_tensor_parallel_size=1"),
    # The vocabulary is never padded, so TP must divide vocab_size (the toy's 97 is prime).
    ("transformer", "tensor_model_parallel_size", 2, r"vocab_size=97 is not divisible"),
    ("model", "should_pad_vocab", True, r"should_pad_vocab=False"),
    ("transformer", "fp8", "hybrid", r"FP8 and FP4 are not validated"),
    ("transformer", "cuda_graph_impl", "local", r"not validated with CUDA graphs"),
    ("transformer", "rotary_interleaved", False, r"rotary_interleaved=True"),
    ("transformer", "num_layers_in_first_pipeline_stage", 1, r"at HF-layer pairs"),
    ("transformer", "moe_shared_expert_overlap", True, r"disable moe_shared_expert_overlap"),
    ("transformer", "overlap_moe_expert_parallel_comm", True, r"EP communication overlap"),
    ("transformer", "dynamic_context_parallel", True, r"dynamic_context_parallel"),
    ("transformer", "mtp_num_layers", 1, r"no multi-token prediction layers"),
    ("transformer", "moe_expert_capacity_factor", 1.0, r"routing is dropless"),
    ("transformer", "moe_apply_probs_on_input", True, r"after the expert output norm"),
    ("transformer", "moe_router_topk", 1, r"requires moe_router_topk >= 2"),
    ("transformer", "fp32_residual_connection", False, r"fp32_residual_connection=True"),
    ("transformer", "add_bias_linear", True, r"projections have no biases"),
    ("transformer", "transformer_impl", "inference_optimized", r"supports transformer_impl"),
    ("model", "hybrid_layer_pattern", "*-*M" + "*E" * 6, r"alternates attention"),
    ("model", "seq_len_interpolation_factor", 2.0, r"no sequence-length interpolation"),
    ("model", "hybrid_stack_spec", None, r"needs its own stack spec"),
    ("model", "mamba_chunk_size", 64, r"has no Mamba layers"),
    ("transformer", "use_kitchen", True, r"use_kitchen, use_kitchen_attention"),
    ("transformer", "rmsnorm_impl", "liger", r"rmsnorm_impl must stay 'te'"),
    ("transformer", "inference_fuse_tp_communication", True, r"unfused inference path"),
    ("transformer", "normalization", "LayerNorm", r"uses RMSNorm everywhere"),
    ("transformer", "fused_residual_rmsnorm", True, r"fused_residual_rmsnorm=False"),
    ("transformer", "qk_layernorm", False, r"qk_layernorm=True and qk_l2_norm=False"),
    ("transformer", "hidden_dropout", 0.1, r"set hidden_dropout=0"),
    ("transformer", "activation_func", F.gelu, r"ungated squared ReLU"),
    ("transformer", "attention_output_gate", True, r"attention_output_gate=False"),
    ("transformer", "softmax_type", "learnable", r"softmax_type='vanilla'"),
    ("transformer", "experimental_attention_variant", "gdn", r"standard self-attention"),
    ("transformer", "use_grouped_gemm_for_shared_expert", True, r"grouped_gemm_for_shared"),
    ("transformer", "moe_latent_size", 16, r"no latent MoE projections"),
    ("transformer", "moe_router_score_function", "softmax", r"routes on sigmoid scores"),
    ("transformer", "moe_router_num_groups", 2, r"not group-limited"),
    ("transformer", "moe_router_fusion", True, r"routing weights in the unfused form"),
    ("transformer", "enable_mhc_connections", True, r"no mHC, no wide residual"),
    # The other halves of the checks above that test several settings.
    ("transformer", "apply_rope_fusion", True, r"unfused interleaved RoPE"),
    ("transformer", "fused_single_qkv_rope", True, r"unfused interleaved RoPE"),
    ("model", "position_embedding_type", "none", r"unfused interleaved RoPE"),
    ("transformer", "gated_linear_unit", True, r"ungated squared ReLU"),
    ("transformer", "qk_l2_norm", True, r"qk_layernorm=True and qk_l2_norm=False"),
    ("transformer", "add_qkv_bias", True, r"projections have no biases"),
    ("transformer", "fp8_param", True, r"FP8 and FP4 are not validated"),
    ("transformer", "fp4", "e2m1", r"FP8 and FP4 are not validated"),
    ("transformer", "enable_cuda_graph", True, r"not validated with CUDA graphs"),
    ("transformer", "external_cuda_graph", True, r"not validated with CUDA graphs"),
    ("transformer", "flash_decode", True, r"unfused inference path"),
    ("transformer", "use_kitchen_attention", True, r"use_kitchen, use_kitchen_attention"),
    ("transformer", "use_transformer_engine_op_fuser", True, r"use_transformer_engine_op_fuser"),
    ("transformer", "moe_shared_expert_gate", True, r"disable moe_shared_expert_overlap/gate"),
    ("transformer", "moe_router_group_topk", 2, r"not group-limited"),
    ("transformer", "moe_router_fused_aux_scores", True, r"routing weights in the unfused form"),
    # Megatron-Core's post-init turns this deprecated alias into group-limited routing.
    ("transformer", "moe_router_topk_limited_devices", 2, r"not group-limited"),
    ("transformer", "moe_pad_expert_input_to_capacity", True, r"routing is dropless"),
    ("transformer", "num_layers_in_last_pipeline_stage", 1, r"at HF-layer pairs"),
    ("transformer", "pipeline_model_parallel_layout", "Et*|tL", r"at HF-layer pairs"),
    ("transformer", "moe_router_load_balancing_type", "sinkhorn", r"replaces Ergo's top-k"),
    ("transformer", "layernorm_zero_centered_gamma", True, r"not zero-centered"),
    ("model", "rotary_percent", 0.5, r"set rotary_percent=1.0"),
    ("transformer", "moe_router_dtype", None, r"moe_router_dtype='fp32'"),
    ("transformer", "moe_router_enable_expert_bias", False, r"moe_router_enable_expert_bias=True"),
    ("transformer", "moe_router_topk_scaling_factor", None, r"moe_router_topk_scaling_factor"),
    # Megatron-Core skips a zero factor, while transformers' Ergo multiplies by it.
    ("transformer", "moe_router_topk_scaling_factor", 0.0, r"nonzero moe_router_topk_scaling"),
    ("model", "transformations", ModelTransformConfig(), r"no ModelOpt layer spec"),
    ("model", "restore_modelopt_state", True, r"no ModelOpt layer spec"),
    ("model", "share_embeddings_and_output_weights", True, r"separate output layer"),
    ("transformer", "window_size", (3, 2), r"set window_size\[1\]=0, got \(3, 2\)"),
    ("transformer", "attention_dropout", 0.1, r"set attention_dropout=0, got 0.1"),
    ("transformer", "use_mup", True, r"set use_mup=False"),
    ("transformer", "softmax_scale", 0.5, r"leave softmax_scale unset, got 0.5"),
    ("transformer", "attn_logit_softcapping", 30.0, r"no logit soft-capping"),
    ("transformer", "qk_clip", True, r"set qk_clip=False"),
    ("transformer", "activation_func_tanh_clamp_scale", 5.0, r"squared ReLU is unclamped"),
    ("transformer", "moe_shortcut_connection", True, r"moe_shortcut_connection=False"),
    ("transformer", "moe_num_hash_layers", 2, r"set moe_num_hash_layers=0, got 2"),
    ("transformer", "moe_input_jitter_eps", 1e-2, r"no input jitter"),
    ("transformer", "moe_router_force_load_balancing", True, r"routes on the router logits"),
    ("transformer", "moe_router_force_biased", 0.5, r"routes on the router logits"),
    ("transformer", "moe_token_dispatcher_type", "flex", r"got 'flex'"),
]


@pytest.fixture(scope="module")
def finalizable_toy(toy_model_config):
    """The toy ModelConfig, checked to finalize, so a refusal comes from the changed field."""
    copy.deepcopy(toy_model_config).finalize()
    return toy_model_config


def _with(config, owner, **fields):
    candidate = copy.deepcopy(config)
    target = candidate.transformer if owner == "transformer" else candidate
    for name, value in fields.items():
        assert getattr(target, name) != value, f"{name} is already {value!r}; the case is invalid"
        setattr(target, name, value)
    return candidate


@pytest.mark.parametrize(
    ("owner", "field", "value", "message"),
    REFUSED,
    ids=[f"{field}={value}" for _, field, value, _ in REFUSED],
)
def test_validate_refuses_setting(finalizable_toy, owner, field, value, message):
    with pytest.raises(ValueError, match=message):
        _with(finalizable_toy, owner, **{field: value}).finalize()


# Load-balancing types that route other than by top-k, alone or in a list: (fields, message).
ROUTING_BALANCING = {
    "quantile_balancing": {"moe_router_load_balancing_type": "quantile_balancing"},
    "sinkhorn_in_list": {
        "moe_router_load_balancing_type": ["seq_aux_loss", "sinkhorn"],
        "moe_aux_loss_coeff": [1e-2, 0.0],
    },
}


@pytest.mark.parametrize("case", sorted(ROUTING_BALANCING))
def test_validate_refuses_balancing_that_replaces_top_k(finalizable_toy, case):
    with pytest.raises(ValueError, match=r"replaces Ergo's top-k selection in the forward"):
        _with(finalizable_toy, "transformer", **ROUTING_BALANCING[case]).finalize()


# Training-only load balancing: the forward, the HF parity and the export do not depend on it.
TRAINING_BALANCING = {
    "bias_update": {"moe_router_bias_update_rate": 1e-3},
    "aux_loss": {"moe_router_load_balancing_type": "aux_loss", "moe_aux_loss_coeff": 1e-2},
    "seq_aux_loss": {"moe_router_load_balancing_type": "seq_aux_loss", "moe_aux_loss_coeff": 1e-3},
    "global_aux_loss": {
        "moe_router_load_balancing_type": "global_aux_loss",
        "moe_aux_loss_coeff": 1e-3,
    },
    "aux_loss_list": {
        "moe_router_load_balancing_type": ["seq_aux_loss", "global_aux_loss"],
        "moe_aux_loss_coeff": [1e-3, 1e-2],
    },
    "z_loss": {"moe_z_loss_coeff": 1e-3},
    "deepseek_style": {
        "moe_router_load_balancing_type": "seq_aux_loss",
        "moe_aux_loss_coeff": 1e-4,
        "moe_z_loss_coeff": 1e-3,
        "moe_router_bias_update_rate": 1e-3,
    },
}


@pytest.mark.parametrize("case", sorted(TRAINING_BALANCING))
def test_validate_accepts_training_only_load_balancing(finalizable_toy, case):
    _with(finalizable_toy, "transformer", **TRAINING_BALANCING[case]).finalize()


def test_load_balancing_defaults_are_transformers(toy_model_config):
    """Import and the config defaults both leave load balancing off, as transformers' Ergo."""
    from megatron.bridge.models.ergo.ergo_config import ErgoTransformerConfig

    defaults = {
        f.name: f.default
        for f in dataclasses.fields(ErgoTransformerConfig)
        if f.name in et.HF_LOAD_BALANCING
    }
    imported = {name: getattr(toy_model_config.transformer, name) for name in et.HF_LOAD_BALANCING}
    assert defaults == imported == et.HF_LOAD_BALANCING


@pytest.mark.parametrize(
    "fields",
    [
        {"softmax_scale": 12**-0.5},  # the toy's head_dim is 12
        {"moe_z_loss_coeff": 0.0, "moe_input_jitter_eps": 0.0},
        {"moe_token_dispatcher_type": "allgather"},
    ],
    ids=["head_dim_scale", "zero_z_loss_and_jitter", "allgather"],
)
def test_validate_accepts_settings_that_keep_the_model(finalizable_toy, fields):
    _with(finalizable_toy, "transformer", **fields).finalize()


def test_default_config_validates(bridge_runtime, default_hf_config):
    """transformers' full-size ``ErgoConfig`` defaults translate to a config that finalizes."""
    copy.deepcopy(_translate(bridge_runtime, default_hf_config)).finalize()


RECOMPUTE = {"recompute_granularity": "full", "recompute_method": "uniform"}


def test_validate_refuses_uniform_recompute_of_several_layers_without_routing_replay(
    finalizable_toy,
):
    with pytest.raises(ValueError, match=r"recompute_method='block' or recompute_num_layers=1"):
        _with(finalizable_toy, "transformer", **RECOMPUTE, recompute_num_layers=2).finalize()


@pytest.mark.parametrize(
    "fields",
    [
        {**RECOMPUTE, "recompute_num_layers": 2, "moe_enable_routing_replay": True},
        {**RECOMPUTE, "recompute_num_layers": 1},
        {**RECOMPUTE, "recompute_method": "block", "recompute_num_layers": 4},
    ],
    ids=["uniform_with_replay", "uniform_1", "block"],
)
def test_validate_accepts_recompute_that_keeps_routing(finalizable_toy, fields):
    _with(finalizable_toy, "transformer", **fields).finalize()


@pytest.fixture(scope="module")
def cp2_toy(bridge_runtime):
    """A BF16 toy at CP 2 with head_dim 16 (TE flash and fused attention need head_dim % 8 == 0)."""
    hf_config = et.hf_config_from_dict(et.toy_config_dict(hidden_size=64, head_dim=16))
    config = _translate(bridge_runtime, hf_config)
    config.transformer.context_parallel_size = 2
    config.transformer.cp_comm_type = "all_gather"
    copy.deepcopy(config).finalize()
    return config


def test_a2a_uses_one_kv_head_per_cp_rank(cp2_toy):
    model = _with(cp2_toy, "transformer", cp_comm_type="a2a")
    model.finalize()
    assert model.transformer.cp_comm_type == "a2a"


CP_REFUSALS = {
    "a2a_kv_heads": ({"cp_comm_type": "a2a", "context_parallel_size": 4}, r"KV heads divisible"),
    "p2p": ({"cp_comm_type": "p2p"}, r"requires cp_comm_type='all_gather' or 'a2a', got 'p2p'"),
    "per_layer_p2p": ({"cp_comm_type": ["all_gather", "p2p"] * 8}, r"got \['all_gather', 'p2p'"),
    "fp32_params": ({"bf16": False, "params_dtype": torch.float32}, r"requires BF16 or FP16"),
    "contiguous_attention": ({"attention_cp_layout": "contiguous"}, r"only the zigzag layout"),
    "contiguous_linear": ({"linear_cp_layout": "contiguous"}, r"only the zigzag layout"),
    "contiguous_global": ({"global_cp_layout": "contiguous"}, r"only the zigzag layout"),
    # Megatron-Core resolves the auto layouts to contiguous for chunkwise linear CP.
    "chunkwise_linear": ({"linear_cp_mode": "chunkwise"}, r"only the zigzag layout"),
}


@pytest.mark.parametrize("case", sorted(CP_REFUSALS))
def test_validate_refuses_unsupported_context_parallelism(cp2_toy, case):
    fields, message = CP_REFUSALS[case]
    with pytest.raises(ValueError, match=message):
        _with(cp2_toy, "transformer", **fields).finalize()


@pytest.mark.parametrize("kv_channels", [12, None])  # None: derived from hidden_size, 48 / 4
def test_context_parallelism_refuses_head_dim_not_multiple_of_8(toy_model_config, kv_channels):
    candidate = _with(
        toy_model_config, "transformer", context_parallel_size=2, cp_comm_type="all_gather"
    )
    candidate.transformer.kv_channels = kv_channels
    with pytest.raises(ValueError, match=rf"head_dim % 8 == 0 .*kv_channels={kv_channels} "):
        candidate.finalize()


def test_context_parallelism_defaults_to_all_gather_and_accepts_fp16(cp2_toy, toy_model_config):
    candidate = _with(cp2_toy, "transformer", bf16=False, fp16=True, params_dtype=torch.float16)
    candidate.transformer.cp_comm_type = None
    candidate.finalize()
    assert candidate.transformer.cp_comm_type == "all_gather"
    # At CP 1 no CP guard fires, even with head_dim 12, p2p and FP32 params.
    candidate = copy.deepcopy(toy_model_config)
    candidate.transformer.cp_comm_type = "p2p"
    candidate.transformer.bf16, candidate.transformer.params_dtype = False, torch.float32
    candidate.finalize()
    assert candidate.transformer.cp_comm_type == "p2p"


def test_validate_leaves_the_config_unchanged(cp2_toy):
    """Only finalize() resolves the "auto" CP layouts and splits the pattern across stages."""
    candidate = _with(cp2_toy, "transformer", pipeline_model_parallel_size=2)
    before = copy.deepcopy(candidate)
    candidate.validate()
    assert candidate.as_dict() == before.as_dict()
    assert candidate.transformer.attention_cp_layout == "auto"
    candidate.finalize()
    assert candidate.transformer.attention_cp_layout == "zigzag"
    assert candidate.hybrid_layer_pattern.count("|") == 1


def test_stack_spec_factory_survives_a_run_config_round_trip(toy_model_config):
    from megatron.bridge.models.ergo.modeling.blocks import get_ergo_hybrid_stack_spec

    restored = type(toy_model_config).from_dict(toy_model_config.as_dict())
    assert restored.hybrid_stack_spec is get_ergo_hybrid_stack_spec, restored.hybrid_stack_spec


def test_validate_restores_window_size_tuple(finalizable_toy):
    """run_config.yaml turns ``window_size`` into a list; Megatron-Core compares it with tuples."""
    candidate = copy.deepcopy(finalizable_toy)
    candidate.transformer.window_size = [3, 0]
    candidate.finalize()
    assert type(candidate.transformer.window_size) is tuple
    assert candidate.transformer.window_size == (3, 0)


def _same(first, second) -> bool:
    if isinstance(first, functools.partial) and isinstance(second, functools.partial):
        return (first.func, first.args, first.keywords) == (
            second.func,
            second.args,
            second.keywords,
        )
    return first == second


# The toy sizes an ErgoConfig declares; head_dim and the other raw keys are not among them.
NATIVE_SIZES = (
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "num_hidden_layers",
    "first_dense_intermediate_size",
    "moe_intermediate_size",
    "shared_intermediate_size",
    "num_experts",
    "num_experts_per_tok",
    "vocab_size",
)


def _native_hf_config():
    """An ``ErgoConfig`` built in code: unlike the toy's config.json, it has no ``head_dim``."""
    et.skip_without_hf_ergo()
    from transformers import ErgoConfig

    sizes = {key: et.TOY_OVERRIDES[key] for key in NATIVE_SIZES}
    return ErgoConfig(architectures=["ErgoForCausalLM"], **sizes)


@pytest.mark.parametrize("form", [None, 2], ids=["unset", "every_second_layer"])
def test_export_config_reads_every_no_rope_freq_form(bridge_runtime, toy_hf_config, form):
    """``no_rope_freq`` unset means RoPE everywhere; at 2 only the FFN positions are NoPE.

    Either way every attention layer has RoPE, as with an explicit list of zeros.
    """
    bridge = bridge_runtime.from_hf_config(toy_hf_config)
    model_config = copy.deepcopy(bridge.get_model_config())
    everywhere = copy.deepcopy(model_config)
    everywhere.transformer.no_rope_freq = [0] * len(everywhere.transformer.no_rope_freq)
    model_config.transformer.no_rope_freq = form
    exported = bridge._model_bridge.megatron_to_hf_config(model_config)
    assert exported == bridge._model_bridge.megatron_to_hf_config(everywhere)
    assert exported["rope_parameters"] != toy_hf_config.to_dict()["rope_parameters"]


def test_export_config_keeps_the_source_context_length(bridge_runtime, toy_hf_config):
    """Training at a shorter ``seq_length`` does not shrink ``max_position_embeddings``."""
    bridge = bridge_runtime.from_hf_config(toy_hf_config)
    model_config = copy.deepcopy(bridge.get_model_config())
    model_config.seq_length = toy_hf_config.max_position_embeddings // 2
    exported = bridge._model_bridge.megatron_to_hf_config(model_config)
    assert exported["max_position_embeddings"] == toy_hf_config.max_position_embeddings


@pytest.mark.parametrize(
    ("which", "other"), [("default", "toy"), ("toy", "default"), ("native", "default")]
)
def test_export_config_round_trip(bridge_runtime, default_hf_config, toy_hf_config, which, other):
    """The export config against the other config is the source; translating it again is too.

    The reference differs from the source, so a key the export drops comes back changed. A
    native ``ErgoConfig`` declares no ``head_dim``, so it must not take the reference's.
    """
    from megatron.bridge.conversion.auto_bridge import _drop_readonly_config_properties
    from megatron.bridge.conversion.utils import (
        carry_rope_into_rope_parameters,
        conform_config_to_reference,
    )

    configs = {"default": default_hf_config, "toy": toy_hf_config}
    hf_config = configs[which] if which in configs else _native_hf_config()
    bridge = bridge_runtime.from_hf_config(hf_config)
    model_config = bridge.get_model_config()
    exported = bridge._model_bridge.megatron_to_hf_config(model_config)
    # As AutoBridge.from_auto_config synthesizes the HF config of a Megatron checkpoint.
    exported = carry_rope_into_rope_parameters(
        exported, conform_config_to_reference(exported, configs[other].to_dict())
    )
    synthesized = type(hf_config)(**_drop_readonly_config_properties(exported, type(hf_config)))
    source, after = hf_config.to_dict(), synthesized.to_dict()
    keys = (source.keys() | after.keys()) - {"transformers_version", "_name_or_path"}
    if which == "native":
        # The reference fills the keys ErgoConfig does not declare, such as head_dim.
        keys &= source.keys()
        assert after["head_dim"] == hf_config.hidden_size // hf_config.num_attention_heads
    changed = {k: (after.get(k), source.get(k)) for k in keys if after.get(k) != source.get(k)}
    assert not changed, f"{{key: (synthesized, source)}}: {changed}"

    again = _translate(bridge_runtime, synthesized)
    first, second = model_config.transformer, again.transformer
    differences = [
        field.name
        for field in dataclasses.fields(first)
        if not _same(getattr(first, field.name), getattr(second, field.name))
    ]
    differences += [
        name
        for name in ("hybrid_layer_pattern", "rotary_base", "logit_dtype", "vocab_size")
        if getattr(model_config, name) != getattr(again, name)
    ]
    assert not differences, differences
