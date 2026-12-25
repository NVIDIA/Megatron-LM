# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Contracts and distributed numerical checks for the NCCL EP TE backend."""

import warnings
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core._rank_utils import safe_get_rank
from megatron.core.activations import squared_relu
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.transformer.transformer_config import TransformerConfig

_MXFP8_CONFIG = dict(
    fp8="e4m3", fp8_recipe="mxfp8", moe_dispatch_fwd_dtype="mxfp8", moe_combine_bwd_dtype="mxfp8"
)


@pytest.fixture(autouse=True)
def _enable_ep_overlap(monkeypatch):
    monkeypatch.setenv("NVTE_MOE_OVERLAP", "1")


def te_config(**overrides):
    """Minimal supported backend configuration without optional execution features."""
    values = dict(
        num_layers=1,
        hidden_size=512,
        num_attention_heads=8,
        num_moe_experts=4,
        expert_model_parallel_size=2,
        moe_ffn_hidden_size=512,
        moe_router_topk=2,
        moe_router_fusion=True,
        moe_router_load_balancing_type="none",
        moe_router_dtype="fp32",
        moe_token_dispatcher_type="alltoall",
        moe_grouped_gemm=True,
        gated_linear_unit=True,
        activation_func=F.silu,
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        moe_megakernel_backend="te",
        moe_single_grouped_weight=True,
        gradient_accumulation_fusion=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    values.update(overrides)
    return TransformerConfig(**values)


@pytest.mark.parametrize(
    "options, expected_dtype, adjusted",
    [
        ({}, "bf16", False),
        (dict(te_mlp_op_fusion=["dense", "shared_expert"]), "bf16", False),
        (dict(fp8=None, fp8_recipe="mxfp8"), "bf16", False),
        (dict(fp8="e4m3", fp8_recipe="mxfp8"), "mxfp8", True),
        (_MXFP8_CONFIG, "mxfp8", False),
        (dict(_MXFP8_CONFIG, fp8_param=True), "mxfp8", False),
    ],
)
def test_te_backend_precision_config(options, expected_dtype, adjusted):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        config = te_config(**options)
    assert config.moe_megakernel_backend == "te"
    assert not config.use_transformer_engine_op_fuser
    assert config.moe_dispatch_fwd_dtype == config.moe_combine_bwd_dtype == expected_dtype
    if safe_get_rank() == 0:
        assert any("--moe-dispatch-fwd-dtype" in str(w.message) for w in caught) == adjusted


@pytest.mark.parametrize("option", ["moe_dispatch_fwd_dtype", "moe_combine_bwd_dtype"])
def test_te_backend_requires_matching_communication_dtypes(option):
    with pytest.raises(ValueError, match="--moe-dispatch-fwd-dtype and --moe-combine-bwd-dtype"):
        te_config(**{option: "mxfp8"})


@pytest.mark.parametrize(
    "options",
    [
        dict(fp8="e4m3", fp8_recipe="mxfp8"),
        dict(moe_dispatch_fwd_dtype="mxfp8", moe_combine_bwd_dtype="mxfp8"),
    ],
)
def test_te_backend_checks_wire_alignment_independently_of_global_compute(options):
    with pytest.raises(ValueError, match="hidden_size divisible by 512"):
        te_config(hidden_size=768, **options)


@pytest.mark.parametrize("setting", [None, "0", "true", "1"])
def test_te_backend_requires_explicit_overlap(monkeypatch, setting):
    from megatron.core.transformer.moe.megakernel.te_fused_moe_op import backend

    monkeypatch.setattr(backend, "is_te_min_version", lambda version: True)
    if setting is None:
        monkeypatch.delenv("NVTE_MOE_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("NVTE_MOE_OVERLAP", setting)
    kwargs = dict(
        config=te_config(moe_router_fusion=True),
        ep_group=SimpleNamespace(size=lambda: 2),
        routed_experts=torch.nn.Identity(),
        shared_experts=None,
        num_local_experts=2,
    )
    if setting == "1":
        backend.TEFusedMoEOp(**kwargs)
    else:
        with pytest.raises(ValueError, match="NVTE_MOE_OVERLAP=1"):
            backend.TEFusedMoEOp(**kwargs)


def test_native_moe_allows_mxfp8_compute_with_default_bf16_communication():
    config = te_config(
        moe_megakernel_backend=None, moe_use_grouped_tensor=True, fp8="e4m3", fp8_recipe="mxfp8"
    )
    assert config.moe_dispatch_fwd_dtype == config.moe_combine_bwd_dtype == "bf16"


def test_te_backend_parallel_folding():
    """Attention TP may shard tokens across ranks, but each expert must stay intact."""
    config = te_config(
        tensor_model_parallel_size=2, expert_tensor_parallel_size=1, sequence_parallel=True
    )
    with pytest.raises(ValueError, match="sequence parallelism"):
        replace(config, sequence_parallel=False)
    with pytest.raises(ValueError, match="expert TP=1"):
        replace(config, expert_tensor_parallel_size=2)
    # When omitted, expert TP inherits attention TP.
    with pytest.raises(ValueError, match="expert TP=1"):
        replace(config, expert_tensor_parallel_size=None)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"te_mlp_op_fusion": ["routed_expert"]}, "already manages routed_expert"),
        ({"moe_enable_routing_replay": True}, "moe_enable_routing_replay"),
        (
            {
                "moe_router_load_balancing_type": "quantile_balancing",
                "moe_router_quantile_balancing_estimation_scope": "micro_batch",
            },
            "quantile",
        ),
        ({"moe_single_grouped_weight": False}, "moe_single_grouped_weight"),
        ({"activation_func": F.gelu}, "gate"),
        ({"gated_linear_unit": False}, "squared_relu"),
        ({"activation_func": squared_relu}, "gate"),
        ({"glu_linear_offset": 1.0}, "glu_linear_offset"),
        ({"activation_func_tanh_clamp_scale": 4.0}, "activation_func_tanh_clamp_scale_linear"),
        (
            dict(
                activation_func_tanh_clamp_scale=4.0,
                activation_func_tanh_clamp_scale_linear=25.0,
                glu_linear_offset=0.5,
            ),
            "glu_linear_offset",
        ),
        (
            dict(
                activation_func_tanh_clamp_scale=4.0,
                activation_func_tanh_clamp_scale_linear=25.0,
                moe_shared_expert_intermediate_size=512,
                use_grouped_gemm_for_shared_expert=True,
            ),
            "use_grouped_gemm_for_shared_expert",
        ),
        ({"activation_func": quick_gelu, "glu_linear_offset": float("nan")}, "finite"),
        ({"activation_func": quick_gelu, "activation_func_clamp_value": -1.0}, "positive"),
        (
            {
                "activation_func": squared_relu,
                "gated_linear_unit": False,
                "activation_func_clamp_value": 7,
            },
            "hard clamping",
        ),
        ({"moe_expert_capacity_factor": 1.0}, "moe_expert_capacity_factor"),
        ({"moe_router_load_balancing_type": "sinkhorn"}, "sinkhorn"),
        ({"delay_wgrad_compute": True}, "delay_wgrad"),
        ({"overlap_dispatch_backward_with_experts_wgrad": True}, "overlap_dispatch"),
        ({"moe_ncclep_zero_copy": True}, "zero_copy"),
        ({"moe_shared_expert_overlap": True}, "shared_expert_overlap"),
        ({"expert_model_parallel_size": 1}, "EP>=2"),
        ({"fp8": "e4m3", "fp8_recipe": "blockwise"}, "mxfp8|MXFP8"),
        ({"moe_router_dtype": "fp64"}, "FP32"),
        ({"moe_apply_probs_on_input": True}, "moe_apply_probs_on_input"),
        ({"moe_megakernel_backend_config": {"max_tokens_per_rank": 0}}, "positive integer"),
        ({"moe_megakernel_backend_config": {"max_tokens_per_rank": True}}, "positive integer"),
        ({"moe_megakernel_backend_config": {"unknown": 64}}, "only max_tokens_per_rank"),
        (
            {"fine_grained_activation_offloading": True, "offload_modules": ["expert_fc1"]},
            "fused_moe_op",
        ),
        (
            {"fine_grained_activation_offloading": True, "offload_modules": ["moe_act"]},
            "fused_moe_op",
        ),
        (
            {
                "fine_grained_activation_offloading": True,
                "offload_modules": ["fused_group_mlp"],
                "use_transformer_engine_op_fuser": True,
            },
            "fused_moe_op",
        ),
        (
            {
                "fine_grained_activation_offloading": True,
                "offload_modules": ["fused_moe_op"],
                "moe_paged_stash": True,
                "moe_expert_rank_capacity_factor": 16.0,
            },
            "paged_stash",
        ),
        (
            {
                "fine_grained_activation_offloading": True,
                "offload_modules": ["fused_moe_op"],
                "recompute_granularity": "selective",
                "recompute_modules": ["moe"],
            },
            "Cannot offload",
        ),
    ],
)
def test_te_backend_rejects_unsupported_config(overrides, match):
    with pytest.raises((ValueError, AssertionError), match=match):
        te_config(**overrides)


def test_te_backend_requires_compact_router_api(monkeypatch):
    from megatron.core.transformer.moe import moe_utils

    monkeypatch.setattr(moe_utils, "fused_topk_with_score_function_supports_topk_indices", False)
    with pytest.raises(ValueError, match="topk_indices"):
        te_config()
    te_config(moe_router_fusion=False)
    te_config(moe_router_fusion=False, moe_enable_routing_replay=True)


@pytest.mark.parametrize(
    "graph",
    [
        dict(cuda_graph_impl="local"),
        dict(cuda_graph_impl="transformer_engine", cuda_graph_modules=["attn"]),
        dict(cuda_graph_impl="full_iteration"),
        dict(external_cuda_graph=True, cuda_graph_modules=["attn"]),
    ],
)
def test_te_rejects_routing_replay_with_cuda_graphs(graph):
    with pytest.raises(ValueError, match="eager execution"):
        te_config(moe_router_fusion=False, moe_enable_routing_replay=True, **graph)


def test_te_unfused_quantile_balancing():
    qb = dict(
        moe_router_load_balancing_type="quantile_balancing",
        moe_router_fusion=False,
        moe_router_score_function="sigmoid",
        moe_aux_loss_coeff=0.0,
    )
    te_config(**qb, moe_router_quantile_balancing_estimation_scope="micro_batch")
    with pytest.raises(ValueError, match="without replay"):
        te_config(
            **qb,
            moe_router_quantile_balancing_estimation_scope="micro_batch",
            moe_enable_routing_replay=True,
        )
    with pytest.raises(ValueError, match="groups"):
        te_config(
            **qb,
            moe_router_quantile_balancing_estimation_scope="micro_batch",
            moe_router_num_groups=2,
            moe_router_group_topk=1,
        )


@pytest.mark.parametrize("space", ["score", "logit"])
def test_te_global_qb_checks_only_requested_fusion_capabilities(monkeypatch, space):
    from megatron.core.transformer.moe import moe_utils

    qb = dict(
        moe_router_load_balancing_type="quantile_balancing",
        moe_router_quantile_balancing_estimation_scope="global_batch",
        moe_router_score_function="sigmoid",
        moe_router_qb_bias_space=space,
        moe_aux_loss_coeff=0.0,
    )
    monkeypatch.setattr(moe_utils, "fused_topk_with_score_function_supports_qb", space == "logit")
    monkeypatch.setattr(moe_utils, "fused_topk_with_score_function_supports_logit_bias", False)
    te_config(**qb, moe_router_fusion=False)
    with pytest.raises(ValueError, match="disable moe_router_fusion"):
        te_config(**qb)
    monkeypatch.setattr(moe_utils, "fused_topk_with_score_function_supports_qb", True)
    monkeypatch.setattr(
        moe_utils, "fused_topk_with_score_function_supports_logit_bias", space == "logit"
    )
    te_config(**qb)


@pytest.mark.parametrize(
    "overrides",
    [
        {"cuda_graph_impl": "transformer_engine", "cuda_graph_modules": ["attn"]},
        {"cuda_graph_impl": "transformer_engine", "cuda_graph_modules": ["mamba"]},
        {"cuda_graph_impl": "transformer_engine", "cuda_graph_modules": ["attn", "mamba"]},
        {"cuda_graph_impl": "transformer_engine", "cuda_graph_modules": ["moe_router"]},
        {
            "cuda_graph_impl": "transformer_engine",
            "cuda_graph_modules": ["moe_router", "moe_preprocess"],
        },
        {"external_cuda_graph": True, "cuda_graph_modules": ["attn"]},
        {"cuda_graph_impl": "transformer_engine", "cuda_graph_scope": "attn"},
        {
            "cuda_graph_impl": "transformer_engine",
            "cuda_graph_modules": ["attn", "mlp"],
            "num_layers": 2,
            "moe_layer_freq": [0, 1],
        },
    ],
)
def test_te_cuda_graph_leaves_moe_eager(overrides):
    te_config(moe_expert_rank_capacity_factor=None, **overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"cuda_graph_impl": "local", "cuda_graph_modules": []},
        {"enable_cuda_graph": True, "cuda_graph_modules": []},
        {"cuda_graph_impl": "transformer_engine", "cuda_graph_modules": []},
        {"cuda_graph_impl": "transformer_engine", "cuda_graph_modules": ["moe"]},
        {"cuda_graph_impl": "full_iteration", "cuda_graph_modules": []},
    ],
)
def test_te_cuda_graph_requires_capacity_for_moe(overrides):
    with pytest.raises(ValueError, match="fixed receive capacity"):
        te_config(moe_expert_rank_capacity_factor=None, **overrides)
    te_config(moe_expert_rank_capacity_factor=16.0, **overrides)


@pytest.mark.parametrize("scope", ["attn", "mlp", "moe", "moe_router", "moe_preprocess"])
@pytest.mark.parametrize("capacity_factor", [None, 16.0])
def test_te_cuda_graph_rejects_local_partial_scope(scope, capacity_factor):
    with pytest.raises(ValueError, match="whole-layer capture"):
        te_config(
            cuda_graph_impl="local",
            cuda_graph_modules=[scope],
            moe_expert_rank_capacity_factor=capacity_factor,
        )


def test_te_cuda_graph_preprocess_requires_router():
    with pytest.raises(AssertionError, match="only supported with moe_router"):
        te_config(cuda_graph_impl="transformer_engine", cuda_graph_modules=["moe_preprocess"])


def _require_mxfp8():
    """Use TE's device support check for MXFP8, including Rubin."""
    te = pytest.importorskip("transformer_engine.pytorch")
    available, reason = te.is_mxfp8_available(return_reason=True)
    if not available:
        pytest.skip(reason)


def _assert_relative_error(actual, expected, tolerance, name):
    actual, expected = actual.detach().float(), expected.detach().float()
    assert actual.shape == expected.shape, name
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), name
    error = torch.linalg.vector_norm(actual - expected)
    scale = torch.linalg.vector_norm(expected).clamp_min(1e-8)
    assert error <= tolerance * scale + 1e-6, f"{name}: relative L2 error {(error / scale).item()}"


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("precision", ["bf16", "mxfp8_wire", "mxfp8_params_wire"])
@pytest.mark.parametrize("static_capacity", [False, True])
@pytest.mark.parametrize("accumulate_main_grad", [False, True])
def test_te_mega_op_matches_native_moe(
    precision, static_capacity, accumulate_main_grad, monkeypatch
):
    _check_te_mega_op_matches_native_moe(
        precision, static_capacity, accumulate_main_grad, monkeypatch, tp=1
    )


@pytest.mark.launch_on_gb200
def test_te_mega_op_matches_native_moe_with_sequence_parallelism(monkeypatch):
    """Compare EP dispatch of distinct token shards with the native all-to-all dispatcher."""
    _check_te_mega_op_matches_native_moe(
        precision="bf16",
        static_capacity=False,
        accumulate_main_grad=True,
        monkeypatch=monkeypatch,
        tp=2,
    )


@pytest.mark.launch_on_gb200
def test_te_mega_op_default_glu_layout(monkeypatch):
    """Compare MXFP8 experts with the default contiguous gate and up blocks."""
    _check_te_mega_op_matches_native_moe(
        precision="mxfp8_wire",
        static_capacity=False,
        accumulate_main_grad=True,
        monkeypatch=monkeypatch,
        tp=1,
        interleave_size=None,
    )


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("precision", ["bf16", "mxfp8_wire"])
@pytest.mark.parametrize(
    "activation,input_scale",
    [
        pytest.param(dict(activation_func_clamp_value=0.9), 1, id="clamped-swiglu"),
        pytest.param(
            dict(
                activation_func=quick_gelu, glu_linear_offset=0.5, activation_func_clamp_value=0.9
            ),
            1,
            id="clamped-quick-geglu",
        ),
        # Exercise values beyond TE's default clamp, even with small initial weights.
        pytest.param(dict(activation_func=quick_gelu, glu_linear_offset=0.5), 16, id="quick-geglu"),
        pytest.param(
            dict(
                activation_func_tanh_clamp_scale=4.0, activation_func_tanh_clamp_scale_linear=25.0
            ),
            16,
            id="situ-glu",
        ),
        pytest.param(
            dict(
                activation_func_tanh_clamp_scale=2.5,
                activation_func_tanh_clamp_scale_linear=11.0,
                use_transformer_engine_op_fuser=True,
            ),
            16,
            id="situ-glu-custom",
        ),
        pytest.param(
            dict(
                activation_func=squared_relu,
                gated_linear_unit=False,
                use_transformer_engine_op_fuser=True,
            ),
            1,
            id="srelu",
        ),
        pytest.param(
            dict(
                activation_func=squared_relu,
                gated_linear_unit=False,
                use_fused_weighted_squared_relu=True,
                activation_func_tanh_clamp_scale=0.75,
            ),
            1,
            id="tanh-srelu",
        ),
    ],
)
def test_te_mega_op_activations(precision, activation, input_scale, monkeypatch):
    """Compare activation semantics and routing gradients independently of TE fusion choices."""
    _check_te_mega_op_matches_native_moe(
        precision=precision,
        static_capacity=False,
        accumulate_main_grad=False,
        monkeypatch=monkeypatch,
        tp=1,
        # Exercise both contiguous and block-interleaved GLU weights.
        interleave_size=(
            32 if precision == "mxfp8_wire" and activation.get("gated_linear_unit", True) else None
        ),
        activation=activation,
        input_scale=input_scale,
    )


def _check_te_mega_op_matches_native_moe(
    precision,
    static_capacity,
    accumulate_main_grad,
    monkeypatch,
    tp,
    *,
    interleave_size=32,
    activation=None,
    input_scale=1,
):
    """Compare two in-flight microbatches against separately computed native gradients."""
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available() or Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("requires an even number of CUDA ranks, at least two")
    if precision != "bf16":
        _require_mxfp8()
    pytest.importorskip("transformer_engine.pytorch.ep")
    from transformer_engine.pytorch import ep, ops

    if not all(hasattr(ops, name) for name in ("MoeDispatch", "MoeCombine")):
        pytest.skip("requires TE with NCCL EP dispatch/combine operations")

    from megatron.core.fp8_utils import get_fp8_context
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_submodules,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.spec_utils import get_submodules

    options = {
        "tensor_model_parallel_size": tp,
        "expert_tensor_parallel_size": 1,
        "sequence_parallel": tp > 1,
        "gradient_accumulation_fusion": accumulate_main_grad,
        "moe_use_grouped_tensor": True,
    }
    if activation is not None:
        options.update(activation)
    if interleave_size is not None:
        options["moe_mlp_glu_interleave_size"] = interleave_size
    if precision != "bf16":
        options.update(_MXFP8_CONFIG)
    if precision == "mxfp8_params_wire":
        options["fp8_param"] = True
    if static_capacity:
        options["moe_expert_rank_capacity_factor"] = 16.0
    candidate_config = te_config(**options)
    reference_config = replace(
        candidate_config,
        moe_megakernel_backend=None,
        moe_expert_capacity_factor=1.0,
        moe_expert_rank_capacity_factor=None,
        # Use the native activation as an independent oracle for the TE op mapping.
        use_transformer_engine_op_fuser=activation is None,
        use_fused_weighted_squared_relu=False,
        moe_dispatch_fwd_dtype="bf16",
        moe_combine_bwd_dtype="bf16",
        moe_token_dispatcher_type="alltoall",
        gradient_accumulation_fusion=False,
    )
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp, expert_tensor_parallel_size=1, expert_model_parallel_size=2
    )
    try:
        model_parallel_cuda_manual_seed(1234)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                num_experts=4, moe_grouped_gemm=True
            ).mlp
        )
        with get_fp8_context(candidate_config, is_init=True):
            candidate = MoELayer(candidate_config, submodules, pg_collection=groups).cuda()
            reference = MoELayer(reference_config, submodules, pg_collection=groups).cuda()
        clamped_bf16 = (
            precision == "bf16" and candidate_config.activation_func_clamp_value is not None
        )
        if clamped_bf16:
            # PyTorch versions disagree on the derivative at the clamp boundary.
            # Integer inputs and FC1 weights in multiples of 1/64 exercise both sides
            # of the limit without hitting the BF16 representation of 0.9 (0.8984375).
            weight = candidate.experts.linear_fc1.weight.detach().view(-1)
            weight.mul_(64).round_().div_(64)
        reference.load_state_dict(candidate.state_dict())
        keys = set(candidate.state_dict())
        assert keys == set(reference.state_dict())
        assert candidate.token_dispatcher is None
        assert not list(candidate.megakernel_experts.parameters())
        assert candidate.megakernel_experts.sharded_state_dict() == {}
        if accumulate_main_grad:
            for parameter in candidate.experts.parameters():
                parameter.main_grad = torch.zeros(
                    parameter.shape, device=parameter.device, dtype=torch.float32
                )
                parameter.overwrite_main_grad = False
                parameter.zero_out_wgrad = False
                parameter.grad_added_to_main_grad = False
        torch.manual_seed(177 + Utils.rank)
        records = []
        buffers = []
        mega_ops = []
        for batch in range(2):
            hidden = torch.randn(32, 1, 512, device="cuda", dtype=torch.bfloat16)
            if input_scale != 1:
                hidden.mul_(input_scale)
            if clamped_bf16:
                hidden.round_()
            reference_hidden = hidden.clone().requires_grad_()
            candidate_hidden = hidden.clone().requires_grad_()
            indices = torch.rand(32, 4, device="cuda").topk(2, dim=-1).indices
            if batch == 1:
                indices[:] = torch.tensor([0, 1], device="cuda")
            routes = torch.zeros(32, 4, dtype=torch.bool, device="cuda").scatter_(1, indices, True)
            routes[0] = False
            probs = torch.rand(32, 4, device="cuda") * routes
            reference_probs = probs.clone().requires_grad_()
            candidate_probs = probs.clone().requires_grad_()
            monkeypatch.setattr(
                reference,
                "route",
                lambda *args, weights=reference_probs, mask=routes, **kwargs: (weights, mask),
            )
            # Preserve the router's top-k order, including a token with no live routes.
            candidate_weights = candidate_probs.gather(1, indices)
            candidate_routes = indices.clone()
            candidate_routes[0] = -1
            monkeypatch.setattr(
                candidate,
                "route",
                lambda *args, weights=candidate_weights, mask=candidate_routes, **kwargs: (
                    weights,
                    mask,
                ),
            )
            with get_fp8_context(reference_config):
                reference_out, _ = reference(reference_hidden)
            with get_fp8_context(candidate_config):
                candidate_out, _ = candidate(candidate_hidden)
            mega_op = candidate.megakernel_experts._mega_op[0]
            mega_ops.append(mega_op)
            assert mega_op[0].buffer is mega_op[-1].buffer
            buffers.append(mega_op[0].buffer)
            tolerance = 0.02 if precision == "bf16" else 0.12
            _assert_relative_error(candidate_out, reference_out, tolerance, "output")
            records.append(
                (
                    candidate_out,
                    reference_out,
                    candidate_hidden,
                    reference_hidden,
                    candidate_probs,
                    reference_probs,
                )
            )
        assert buffers[0] is not buffers[1]
        assert mega_ops[0] is mega_ops[1]
        reference_grad_sums = {}
        for (
            candidate_out,
            reference_out,
            candidate_hidden,
            reference_hidden,
            candidate_probs,
            reference_probs,
        ) in reversed(records):
            upstream = torch.randn_like(reference_out)
            reference.zero_grad(set_to_none=True)
            reference_out.backward(upstream)
            for name, parameter in reference.named_parameters():
                if parameter.grad is not None:
                    gradient = parameter.grad.detach().float()
                    if name not in reference_grad_sums:
                        reference_grad_sums[name] = torch.zeros_like(gradient)
                    reference_grad_sums[name].add_(gradient)
            candidate_out.backward(upstream)
            _assert_relative_error(
                candidate_hidden.grad, reference_hidden.grad, tolerance, "dinput"
            )
            _assert_relative_error(candidate_probs.grad, reference_probs.grad, tolerance, "dprobs")
        for name, parameter in candidate.named_parameters():
            actual_grad = (
                parameter.main_grad
                if accumulate_main_grad and name.startswith("experts.")
                else parameter.grad
            )
            expected_grad = reference_grad_sums.get(name)
            if expected_grad is None:
                assert parameter.grad is None
                continue
            _assert_relative_error(actual_grad, expected_grad, tolerance, name)
        assert set(candidate.state_dict()) == keys
        assert not candidate.megakernel_experts.state_dict()
        candidate.load_state_dict(reference.state_dict())
        with torch.no_grad(), get_fp8_context(candidate_config):
            reloaded, _ = candidate(records[-1][2].detach())
        _assert_relative_error(reloaded, records[-1][0].detach(), tolerance, "checkpoint reload")
        if precision == "mxfp8_params_wire":
            with pytest.raises(ValueError, match="requires BF16 expert weights"):
                candidate(candidate_hidden)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        ep.ep_finalize()
        Utils.destroy_model_parallel()


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize(
    "scope,tp",
    [("attn", 1), ("moe_router", 1), ("moe_preprocess", 1), ("moe_preprocess", 2)],
    ids=["attn-moe-recompute", "router", "router-preprocess", "router-preprocess-tp2"],
)
@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
def test_te_partial_cuda_graph_matches_eager(scope, tp, precision, monkeypatch):
    """Replay changing routes with two slots and real main_grad buffers.

    PP2 gives the first stage two outstanding microbatches and the second stage an
    interleaved schedule. PP1 deliberately captures one slot, which cannot safely be
    reused for two outstanding forwards. No native EP overlap scheduling is enabled.
    """
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.extensions.te_cuda_graphs import set_te_cuda_graph_current_microbatch
    from megatron.core.fp8_utils import get_fp8_context
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
        init_num_microbatches_calculator,
    )
    from megatron.core.pipeline_parallel.schedules import (
        get_pp_rank_microbatches,
        get_schedule_table,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import (
        initialize_rng_tracker,
        model_parallel_cuda_manual_seed,
    )
    from megatron.core.transformer.cuda_graphs import (
        TECudaGraphHelper,
        convert_te_cuda_graph_schedule_table_to_order,
    )
    from megatron.core.transformer.moe import moe_logging
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available() or Utils.world_size < 4 or Utils.world_size % 4:
        pytest.skip("requires a multiple of four CUDA ranks for PP2/EP2")
    mxfp8 = precision == "mxfp8"
    if mxfp8:
        _require_mxfp8()
    pytest.importorskip("transformer_engine.pytorch.ep")
    from transformer_engine.pytorch import ep, ops

    if not all(hasattr(ops, name) for name in ("MoeDispatch", "MoeCombine")):
        pytest.skip("requires TE with NCCL EP dispatch/combine operations")

    overlap = None
    if tp > 1:
        monkeypatch.setenv("NVTE_MOE_OVERLAP", "1")
        overlap = pytest.importorskip("transformer_engine.pytorch.ops.fused.moe_overlap")
        if not overlap.FusedMoE.is_supported():
            pytest.skip("requires TE EP overlap kernels")

    # The second PP stage logs layer 2. Clearing a prior one-layer tracker keeps its size.
    monkeypatch.setattr(moe_logging, "_MOE_METRICS_TRACKER", None)

    # Each sequence-parallel rank supplies 32 local tokens and a matching local mask.
    seq_length = 32 * tp
    initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp,
        expert_tensor_parallel_size=1,
        pipeline_model_parallel_size=2,
        expert_model_parallel_size=2,
    )
    helper = None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            model_parallel_cuda_manual_seed(1234)
            groups = ProcessGroupCollection.use_mpu_process_groups()
            init_num_microbatches_calculator(
                rank=Utils.rank,
                global_batch_size=2 * groups.dp.size(),
                micro_batch_size=1,
                data_parallel_size=groups.dp.size(),
                decrease_batch_size_if_needed=False,
            )
            # Whole-MoE checkpointing is valid when the graph stops before the router.
            recompute = scope == "attn"
            preprocess = scope == "moe_preprocess"
            modules = ["moe_router", "moe_preprocess"] if preprocess else [scope]
            config = te_config(
                num_layers=2,
                tensor_model_parallel_size=tp,
                expert_tensor_parallel_size=1,
                sequence_parallel=tp > 1,
                pipeline_model_parallel_size=2,
                pipeline_dtype=torch.bfloat16,
                cuda_graph_impl="transformer_engine",
                cuda_graph_modules=modules,
                cuda_graph_warmup_steps=1,
                use_te_rng_tracker=True,
                recompute_granularity="selective" if recompute else None,
                recompute_modules=["moe"] if recompute else [],
                fp8="e4m3" if mxfp8 else None,
                fp8_recipe="mxfp8",
                fp8_param=mxfp8,
                gradient_accumulation_fusion=True,
                moe_mlp_glu_interleave_size=32,
                moe_use_grouped_tensor=True,
                moe_router_load_balancing_type="aux_loss",
                moe_aux_loss_coeff=1e-2,
                moe_dispatch_fwd_dtype=precision,
                moe_combine_bwd_dtype=precision,
                moe_shared_expert_intermediate_size=512 if preprocess else None,
            )
            eager_config = replace(
                config,
                cuda_graph_impl="none",
                cuda_graph_modules=[],
                recompute_granularity=None,
                recompute_modules=[],
            )

            def build_model(model_config):
                with get_fp8_context(model_config, is_init=True):
                    return GPTModel(
                        config=model_config,
                        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(
                            num_experts=4, moe_grouped_gemm=True
                        ),
                        vocab_size=128,
                        max_sequence_length=seq_length,
                        pre_process=False,
                        post_process=False,
                        pg_collection=groups,
                    ).cuda()

            candidate_module = build_model(config)
            reference_module = build_model(eager_config)
            reference_module.load_state_dict(candidate_module.state_dict())
            candidate, reference = [
                DistributedDataParallel(
                    module.config,
                    DistributedDataParallelConfig(),
                    module,
                    disable_bucketing=True,
                    pg_collection=groups,
                )
                for module in (candidate_module, reference_module)
            ]
            layer = candidate_module.decoder.layers[0]
            backend = layer.mlp.megakernel_experts
            native_forward = backend.forward
            buffers, received_routes, preprocessing_flags = [], [], []
            native_parameters = {
                name: (parameter, parameter.main_grad)
                for name, parameter in layer.mlp.experts.named_parameters()
            }
            expert_hooks = []

            def expert_hook(module, *_):
                assert not torch.cuda.is_current_stream_capturing()
                expert_hooks.append(module)

            for linear in (layer.mlp.experts.linear_fc1, layer.mlp.experts.linear_fc2):
                linear.register_forward_pre_hook(expert_hook)

            def eager_body(*args, **kwargs):
                assert not torch.cuda.is_current_stream_capturing()
                # Compare distinct forward slots, excluding replay during backward.
                if recompute and torch.is_grad_enabled():
                    return native_forward(*args, **kwargs)
                received_routes.append(args[2].detach().clone())
                preprocessing_flags.append(kwargs.get("routing_preprocessed", False))
                output = native_forward(*args, **kwargs)
                buffers.append(backend._mega_op[0][0].buffer)
                return output

            monkeypatch.setattr(backend, "forward", eager_body)
            shared_calls = []
            if preprocess:

                def shared_hook(*_):
                    assert not torch.cuda.is_current_stream_capturing()
                    shared_calls.append(True)

                layer.mlp.shared_experts.register_forward_pre_hook(shared_hook)

            helper = TECudaGraphHelper([candidate], config, seq_length, 1, pg_collection=groups)
            _, _, warmup, _ = get_pp_rank_microbatches(
                2,
                1,
                config.microbatch_group_size_per_vp_stage,
                forward_only=False,
                p2p_communicator=helper.p2p_communicator,
            )
            order = convert_te_cuda_graph_schedule_table_to_order(
                warmup, 1, get_schedule_table(2, 1, config.microbatch_group_size_per_vp_stage)
            )
            torch.manual_seed(177 + Utils.rank)

            def inputs():
                batches = []
                for mb in range(2):
                    hidden = torch.randn(32, 1, 512, device="cuda", dtype=torch.bfloat16)
                    mask = torch.zeros(1, 32, device="cuda", dtype=torch.bool)
                    mask[:, -(1 + 4 * mb) :] = True
                    batches.append((hidden, mask, torch.randn_like(hidden)))
                return batches

            def run(model, batches):
                model.zero_grad_buffer()
                model.module.set_is_first_microbatch()
                model_layer = model.module.decoder.layers[0]
                forward_idx, backward_idx, pending, outputs, dinputs = 0, 0, {}, {}, {}
                for entry in order:
                    if entry > 0:
                        mb = forward_idx
                        forward_idx += 1
                        hidden, mask, _ = batches[mb]
                        hidden = hidden.clone().requires_grad_()
                        set_te_cuda_graph_current_microbatch(model, mb)
                        with get_fp8_context(model.config):
                            output, _ = model_layer(hidden, attention_mask=None, padding_mask=mask)
                        outputs[mb] = output.detach().clone()
                        pending[mb] = hidden, output
                    else:
                        mb = backward_idx
                        backward_idx += 1
                        hidden, output = pending.pop(mb)
                        output.backward(batches[mb][2])
                        dinputs[mb] = hidden.grad.detach().clone()
                assert not pending
                gradients = {
                    name: parameter.main_grad.detach().clone()
                    for name, parameter in model_layer.named_parameters()
                    if parameter.requires_grad
                }
                return outputs, dinputs, gradients

            # Establish EP, expert kernels and the padding-mask graph input before capture.
            warmup_inputs = inputs()
            run(reference, warmup_inputs)
            run(candidate, warmup_inputs)
            native_calls = len(buffers)
            hooks_before_capture = len(expert_hooks)
            shared_before_capture = len(shared_calls)
            helper.create_cudagraphs()
            assert helper.graphs_created() and helper.num_microbatches == 2
            assert len(layer.te_cuda_graphs) == 2
            assert len(buffers) == native_calls
            assert len(expert_hooks) == hooks_before_capture
            assert len(shared_calls) == shared_before_capture

            for _ in range(2):
                batches = inputs()
                expected = run(reference, batches)
                start = len(buffers)
                actual = run(candidate, batches)
                assert len(buffers) == start + 2
                assert buffers[start] is not buffers[start + 1]
                assert not torch.equal(received_routes[start], received_routes[start + 1])
                assert preprocessing_flags[start:] == [preprocess, preprocess]
                # Two expert linears for each of two microbatches, plus any recomputation.
                assert len(expert_hooks) == hooks_before_capture + (8 if recompute else 4)
                hooks_before_capture = len(expert_hooks)
                for kind, got, want in zip(("output", "dinput", "main_grad"), actual, expected):
                    assert got.keys() == want.keys()
                    for name in got:
                        _assert_relative_error(got[name], want[name], 0.02, f"{kind}:{name}")
                for name, parameter in layer.mlp.experts.named_parameters():
                    original_parameter, original_main_grad = native_parameters[name]
                    assert parameter is original_parameter
                    assert parameter.main_grad is original_main_grad
                    assert parameter.grad is None
                    assert parameter.grad_added_to_main_grad
                if preprocess:
                    assert len(shared_calls) == shared_before_capture + 2
                    shared_before_capture = len(shared_calls)
            if overlap is not None:
                assert any(
                    isinstance(op, overlap.FusedMoE)
                    for group in backend._mega_op[0]._module_groups
                    for op, _ in group._forward_ops
                ), "Expected fused EP overlap for sequence-parallel inputs"
    finally:
        if helper is not None and helper.graphs_created():
            helper.delete_cuda_graphs()
        torch.cuda.current_stream().wait_stream(stream)
        ep.ep_finalize()
        destroy_num_microbatches_calculator()
        Utils.destroy_model_parallel()


def test_te_rejects_non_compact_routes():
    """A boolean expert map is invalid even if its width happens to equal top-k."""
    from megatron.core.transformer.moe.megakernel.te_fused_moe_op.backend import TEFusedMoEOp

    layer = SimpleNamespace(config=SimpleNamespace(moe_router_topk=2))
    probs = torch.ones(3, 2)
    with pytest.raises(ValueError, match="int64"):
        TEFusedMoEOp._routing_inputs(layer, probs, probs.int(), None)
    with pytest.raises(ValueError, match="topk"):
        TEFusedMoEOp._routing_inputs(layer, probs, probs.bool(), None)
    with pytest.raises(ValueError, match="topk"):
        TEFusedMoEOp._routing_inputs(layer, probs, torch.zeros(3, 4, dtype=torch.int64), None)
    with pytest.raises(ValueError, match="same shape"):
        TEFusedMoEOp._routing_inputs(layer, probs, torch.zeros(2, 2, dtype=torch.int64), None)


@pytest.mark.parametrize("padding", [False, True])
def test_te_compact_routes_preserve_zero_weights_and_padding(padding):
    """Compact routes preserve the router order and sequence-first padding semantics."""
    from megatron.core.transformer.moe.megakernel.te_fused_moe_op.backend import TEFusedMoEOp

    layer = SimpleNamespace(config=SimpleNamespace(moe_router_topk=2))
    indices = torch.tensor([[3, 0], [1, 2], [2, 0], [0, 3], [2, 1], [3, 0]])
    probabilities = torch.tensor(
        [[0.0, 0.3], [0.2, 0.5], [0.6, 0.2], [0.1, 0.8], [0.4, 0.0], [0.7, 0.1]], requires_grad=True
    )
    mask = torch.tensor([[False, True, False], [False, False, True]]) if padding else None
    weights, routes = TEFusedMoEOp._routing_inputs(layer, probabilities, indices, mask)
    expected_routes = indices.clone()
    expected_weights = probabilities.detach().clone()
    expected_gradient = torch.ones_like(probabilities)
    if padding:
        # [batch=0, seq=1] -> row 2; [batch=1, seq=2] -> row 5.
        expected_routes[[2, 5]] = -1
        expected_weights[[2, 5]] = 0
        expected_gradient[[2, 5]] = 0
    torch.testing.assert_close(routes, expected_routes)
    torch.testing.assert_close(weights, expected_weights)
    weights.sum().backward()
    torch.testing.assert_close(probabilities.grad, expected_gradient)


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
@pytest.mark.parametrize(
    "module, fuse_shared",
    [
        pytest.param("shared_experts", False, id="shared_experts"),
        pytest.param("moe", False, id="moe"),
        pytest.param("shared_experts", True, id="fused_shared_experts"),
    ],
)
def test_te_eager_recomputation(precision, module, fuse_shared):
    """Compare router, shared expert and routed expert gradients with eager training."""
    from megatron.core.fp8_utils import get_fp8_context
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_submodules,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.spec_utils import get_submodules
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available() or Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("requires an even number of CUDA ranks, at least two")
    if precision == "mxfp8":
        _require_mxfp8()
    ops = pytest.importorskip("transformer_engine.pytorch.ops")
    if not all(hasattr(ops, name) for name in ("MoeDispatch", "MoeCombine")):
        pytest.skip("requires TE with NCCL EP dispatch/combine operations")

    config = te_config(
        moe_shared_expert_intermediate_size=512,
        te_mlp_op_fusion=["shared_expert"] if fuse_shared else [],
        moe_shared_expert_glu_interleave_size=32 if fuse_shared else None,
        moe_expert_rank_capacity_factor=16.0,
        recompute_granularity="selective",
        recompute_modules=[module],
        **(_MXFP8_CONFIG if precision == "mxfp8" else {}),
    )
    reference_config = replace(
        config,
        te_mlp_op_fusion=[],
        use_grouped_gemm_for_shared_expert=fuse_shared,
        recompute_granularity=None,
        recompute_modules=[],
    )
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(1234)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                num_experts=4, moe_grouped_gemm=True
            ).mlp
        )
        with get_fp8_context(config, is_init=True):
            candidate = MoELayer(config, submodules, pg_collection=groups).cuda()
            reference = MoELayer(reference_config, submodules, pg_collection=groups).cuda()
        reference.load_state_dict(candidate.state_dict())
        candidate_calls, reference_calls = [], []
        # Whole-MoE replay must rerun the router as well as the experts.
        observed = "router" if module == "moe" else "shared_experts"
        getattr(candidate, observed).register_forward_pre_hook(
            lambda *_: candidate_calls.append(torch.is_grad_enabled())
        )
        getattr(reference, observed).register_forward_pre_hook(
            lambda *_: reference_calls.append(torch.is_grad_enabled())
        )
        # The independent single-group MLP requires 256 aligned tokens.
        tokens = 256 if fuse_shared else 32
        hidden = torch.randn(tokens, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16)
        candidate_hidden = hidden.clone().requires_grad_()
        reference_hidden = hidden.clone().requires_grad_()
        with get_fp8_context(config):
            candidate_output, _ = candidate(candidate_hidden)
        with get_fp8_context(reference_config):
            reference_output, _ = reference(reference_hidden)
        if fuse_shared:
            assert candidate.shared_experts._fused_grouped_swiglu_ops is not None
            assert not candidate.experts._with_fused_impl
        assert len(candidate_calls) == len(reference_calls) == 1
        upstream = torch.randn_like(candidate_output)
        candidate_output.backward(upstream)
        reference_output.backward(upstream)
        assert len(candidate_calls) == 2
        assert len(reference_calls) == 1
        _assert_relative_error(candidate_output, reference_output, 0.02, "output")
        _assert_relative_error(candidate_hidden.grad, reference_hidden.grad, 0.02, "dinput")
        reference_parameters = dict(reference.named_parameters())
        for name, parameter in candidate.named_parameters():
            assert parameter.grad is not None, name
            _assert_relative_error(parameter.grad, reference_parameters[name].grad, 0.02, name)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.launch_on_gb200
def test_te_local_cuda_graph_captures_moe():
    """Local whole-layer capture includes NCCL EP."""
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.cuda_graphs import create_cudagraphs
    from megatron.core.transformer.spec_utils import build_module
    from tests.unit_tests.test_utilities import Utils, reset_cuda_graph_global_state

    if not torch.cuda.is_available() or Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("requires an even number of CUDA ranks, at least two")
    ep = pytest.importorskip("transformer_engine.pytorch.ep")
    ops = pytest.importorskip("transformer_engine.pytorch.ops")
    if not all(hasattr(ops, name) for name in ("MoeDispatch", "MoeCombine")):
        pytest.skip("requires TE with NCCL EP dispatch/combine operations")

    config = te_config(
        cuda_graph_impl="local",
        cuda_graph_modules=[],
        cuda_graph_warmup_steps=1,
        use_te_rng_tracker=True,
        moe_expert_rank_capacity_factor=16.0,
    )
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(1234, te_rng_tracker=True, force_reset_rng=True)
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=4, moe_grouped_gemm=True)
        layer = build_module(spec, config=config, layer_number=1).cuda()
        # Local graph backward accumulates into DDP-style buffers.
        for parameter in layer.parameters():
            parameter.main_grad = torch.zeros_like(parameter)

        expert_calls = []
        layer.mlp.megakernel_experts.register_forward_hook(
            lambda *_: expert_calls.append(torch.cuda.is_current_stream_capturing())
        )

        def run(hidden, upstream):
            x = hidden.clone().requires_grad_()
            output, _ = layer(x, attention_mask=None)
            value = output.detach().clone()
            output.backward(upstream)
            return value, x.grad.detach().clone()

        # Before capture, the manager runs eagerly while recording the execution order.
        batches = [
            torch.randn(2, 32, 1, 512, device="cuda", dtype=torch.bfloat16) for _ in range(2)
        ]
        expected = [run(*batch) for batch in batches]
        layer.zero_grad(set_to_none=True)
        create_cudagraphs()
        assert any(expert_calls)
        expert_calls.clear()
        for batch, (output, dinput) in zip(batches, expected):
            replay_output, replay_dinput = run(*batch)
            _assert_relative_error(replay_output, output, 0.02, "output")
            _assert_relative_error(replay_dinput, dinput, 0.02, "dinput")
        assert not expert_calls
    finally:
        reset_cuda_graph_global_state()
        ep.ep_finalize()
        Utils.destroy_model_parallel()


@pytest.fixture
def te_cache_layer(request, monkeypatch):
    """A real EP layer with BF16 weights that can run under either compute recipe."""
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available() or Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("requires an even number of CUDA ranks, at least two")
    ep = pytest.importorskip("transformer_engine.pytorch.ep")
    ops = pytest.importorskip("transformer_engine.pytorch.ops")
    if not all(hasattr(ops, name) for name in ("MoeDispatch", "MoeCombine")):
        pytest.skip("requires TE with NCCL EP dispatch/combine operations")

    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_submodules,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.spec_utils import get_submodules

    monkeypatch.setenv("NVTE_MOE_OVERLAP", "1")
    config = te_config(moe_use_grouped_tensor=True, **getattr(request, "param", {}))
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(1234)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                num_experts=4, moe_grouped_gemm=True
            ).mlp
        )
        layer = MoELayer(config, submodules, pg_collection=groups).cuda()
        yield layer, torch.randn(32, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    finally:
        if ep.is_ep_bootstrapped():
            # No rank may release its symmetric dispatch window while a peer is using it.
            torch.cuda.synchronize()
            torch.distributed.barrier(group=ep.get_ep_group())
        ep.ep_finalize()
        Utils.destroy_model_parallel()


@pytest.mark.launch_on_gb200
def test_te_mega_op_weight_bindings(te_cache_layer):
    """Reuse live parameters through updates and rebind after either parameter is replaced."""
    layer, hidden = te_cache_layer
    backend = layer.megakernel_experts
    fc1, fc2 = layer.experts.linear_fc1, layer.experts.linear_fc2

    with torch.no_grad():
        initial, _ = layer(hidden)
        op = backend._mega_op[0]
        # An in-place optimizer update of FC2 must be visible without rebuilding.
        fc2.weight.mul_(0.5)
        updated, _ = layer.eval()(hidden)
        assert backend._mega_op[0] is op and not op.training
        _assert_relative_error(updated, initial * 0.5, 0.02, "updated FC2")

    # Changing requires_grad leaves the operation graph intact. The next backward
    # must respect the current gradient policy even when the same op was used in eval.
    layer.train()
    for train_fc1 in (False, True):
        layer.zero_grad(set_to_none=True)
        fc1.weight.requires_grad_(train_fc1)
        layer(hidden)[0].sum().backward()
        assert backend._mega_op[0] is op and op.training
        assert (fc1.weight.grad is not None) == train_fc1
        assert fc2.weight.grad is not None

    for fc, index in ((fc1, 1), (fc2, 3)):
        # Same storage, different Parameter. Backward must target the new leaf.
        layer.zero_grad(set_to_none=True)
        previous = fc.weight
        fc.weight = torch.nn.Parameter(previous.detach())
        layer(hidden)[0].sum().backward()
        assert backend._mega_op[0] is not op
        op = backend._mega_op[0]
        assert op[index].weight is fc.weight
        assert fc.weight.grad is not None and previous.grad is None

    backend.invalidate_ep_bootstrap()
    with torch.no_grad():
        rebuilt, _ = layer(hidden)
    assert backend._mega_op[0] is not op
    _assert_relative_error(rebuilt, updated, 0.02, "EP reset")
    assert not backend.state_dict()


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("te_cache_layer", [_MXFP8_CONFIG], indirect=True)
def test_te_mega_op_refreshes_weight_quantizers(te_cache_layer):
    """Exercise train/eval overrides and inherited MXFP8 recipes on the same BF16 weights."""
    _require_mxfp8()
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.fp8 import fp8_autocast

    if not hasattr(MXFP8BlockScaling, "enable_2d_quantization"):
        pytest.skip("requires TE with 2D MXFP8 weight quantization")

    from megatron.core.enums import Fp8Recipe
    from megatron.core.extensions.transformer_engine import (
        TEQuantizationParams,
        TEQuantizationRecipe,
    )

    layer, hidden = te_cache_layer
    fc1, fc2 = layer.experts.linear_fc1, layer.experts.linear_fc2
    training = TEQuantizationRecipe(fp8_quantization_recipe=Fp8Recipe.mxfp8)
    evaluation = replace(training, recipe_attrs={"enable_2d_quantization": True})
    fc1.te_quant_params = fc2.te_quant_params = TEQuantizationParams(training, evaluation)
    outer = MXFP8BlockScaling()

    def run(train, expected_2d):
        layer.train(train)
        with torch.set_grad_enabled(train), fp8_autocast(enabled=True, fp8_recipe=outer):
            out, _ = layer(hidden)
        assert torch.isfinite(out).all()
        op = _check_ep_precision(layer, mxfp8=True)
        assert op.training == train
        for linear in (op[1], op[3]):
            assert linear.get_quantizer("forward", 1).with_2d_quantization is expected_2d
        return op

    first = run(True, False)
    assert run(True, False) is first
    evaluation_op = run(False, True)
    assert evaluation_op is not first
    restored = run(True, False)
    assert restored is not evaluation_op
    # Inheriting the same effective recipe should reuse the graph across a mode change.
    fc1.te_quant_params = None
    with pytest.raises(ValueError, match="same precision override"):
        run(False, True)
    fc2.te_quant_params = None
    assert run(False, False) is restored
    outer.enable_2d_quantization = True
    changed = run(False, True)
    assert changed is not restored
    fc1.te_quant_params = fc2.te_quant_params = TEQuantizationParams(
        training, TEQuantizationRecipe()
    )
    layer.eval()
    with torch.no_grad(), fp8_autocast(enabled=True, fp8_recipe=outer):
        out, _ = layer(hidden)
    assert torch.isfinite(out).all()
    bf16_op = _check_ep_precision(layer, mxfp8=False)
    assert bf16_op is not changed
    fc1.te_quant_params = fc2.te_quant_params = None
    # Removing the override keeps the same BF16 recipe outside FP8 autocast.
    with torch.no_grad():
        layer(hidden)
    assert _check_ep_precision(layer, mxfp8=False) is bf16_op
    assert run(True, True) is not bf16_op


def _check_ep_precision(layer, *, mxfp8):
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.ops import fused

    op = layer.megakernel_experts._mega_op[0]
    assert op[0].config is op[-1].config and op[0].buffer is op[-1].buffer
    expected_type = MXFP8BlockScaling if mxfp8 else type(None)
    for owner in (op[0].config, op[0].buffer):
        assert isinstance(owner.dispatch_fwd_quant_recipe, expected_type)
        assert isinstance(owner.combine_bwd_quant_recipe, expected_type)
    # TE versions predating FusedMoE still run dispatch and combine with these recipes.
    if hasattr(fused, "FusedMoE") and fused.FusedMoE.is_supported():
        assert any(
            isinstance(operation, fused.FusedMoE) and operation._mxfp8 is mxfp8
            for group in op._module_groups
            for operation, _ in group._forward_ops
        )
    return op


@pytest.mark.launch_on_gb200
def test_te_mega_op_mxfp8_override_on_bf16_layer(te_cache_layer):
    """Inherited and explicitly requested MXFP8 use the same op under BF16 defaults."""
    _require_mxfp8()
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.fp8 import fp8_autocast

    from megatron.core.enums import Fp8Recipe
    from megatron.core.extensions.transformer_engine import (
        TEQuantizationParams,
        TEQuantizationRecipe,
    )

    layer, hidden = te_cache_layer
    with torch.no_grad(), fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()):
        layer(hidden)
    first = _check_ep_precision(layer, mxfp8=True)
    recipe = TEQuantizationRecipe(
        fp8_quantization_recipe=Fp8Recipe.mxfp8, override_nonquantized_autocast=True
    )
    fc1, fc2 = layer.experts.linear_fc1, layer.experts.linear_fc2
    fc1.te_quant_params = fc2.te_quant_params = TEQuantizationParams(recipe, None)
    x = hidden.clone().requires_grad_()
    out, _ = layer(x)
    assert _check_ep_precision(layer, mxfp8=True) is first
    fc1.te_quant_params = fc2.te_quant_params = None
    other, _ = layer(hidden)
    assert _check_ep_precision(layer, mxfp8=False) is not first
    # Changing the wire recipe must leave the outstanding MXFP8 backward intact.
    other.sum().backward()
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    unsupported = replace(recipe, fp8_quantization_recipe=Fp8Recipe.tensorwise)
    fc1.te_quant_params = fc2.te_quant_params = TEQuantizationParams(unsupported, None)
    with pytest.raises(ValueError, match="BF16 or MXFP8"):
        layer(hidden)


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("te_cache_layer", [dict(fp8="e4m3", fp8_recipe="mxfp8")], indirect=True)
@pytest.mark.parametrize(
    "layer_number, mtp", [(1, False), (3, False), (1, True)], ids=["first", "last", "mtp"]
)
def test_te_mega_op_bf16_layer_in_mxfp8_model(te_cache_layer, layer_number, mtp):
    """BF16 first/last and MTP layers share the MXFP8 backbone's NCCL EP bootstrap."""
    _require_mxfp8()
    from megatron.core.fp8_utils import get_fp8_context
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.moe.moe_layer import MoELayer

    body, hidden = te_cache_layer
    groups = ProcessGroupCollection.use_mpu_process_groups()
    if mtp:
        # MultiTokenPredictionLayer clears fp8 on its own copy of the model config.
        config = replace(body.config, keep_mtp_in_bf16=True, fp8=None)
    else:
        config = replace(body.config, num_layers=3, first_last_layers_bf16=True)
    reference_config = replace(
        config,
        moe_megakernel_backend=None,
        use_transformer_engine_op_fuser=True,
        moe_dispatch_fwd_dtype="bf16",
        moe_combine_bwd_dtype="bf16",
    )
    kwargs = dict(
        submodules=body.submodules,
        pg_collection=groups,
        is_mtp_layer=mtp,
        layer_number=layer_number,
    )
    layer = MoELayer(config, **kwargs).cuda()
    reference = MoELayer(reference_config, **kwargs).cuda()
    reference.load_state_dict(layer.state_dict())
    ref_params = dict(reference.named_parameters())
    optimizer = torch.optim.SGD(
        [*layer.parameters(), *reference.parameters()], lr=1e-3, foreach=False
    )
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad(), get_fp8_context(body.config):
            residual, _ = body(hidden)
        _check_ep_precision(body, mxfp8=True)
        x = (hidden + residual).detach().requires_grad_()
        ref_x = x.detach().clone().requires_grad_()
        with get_fp8_context(config, layer_no=layer_number - 1):
            out, _ = layer(x)
            expected, _ = reference(ref_x)
        _check_ep_precision(layer, mxfp8=False)
        _assert_relative_error(out, expected, 0.02, "BF16 output")
        grad = torch.randn_like(out)
        out.backward(grad)
        expected.backward(grad)
        _assert_relative_error(x.grad, ref_x.grad, 0.02, "BF16 dinput")
        for name, param in layer.named_parameters():
            _assert_relative_error(param.grad, ref_params[name].grad, 0.02, name)
        optimizer.step()
        for name, param in layer.named_parameters():
            _assert_relative_error(param, ref_params[name], 0.02, f"updated {name}")
