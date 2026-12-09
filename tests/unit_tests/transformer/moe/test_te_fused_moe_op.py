# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Contracts and distributed numerical checks for the NCCL EP TE backend."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.ops.moe.route_adapter import routing_map_to_indices
from megatron.core.transformer.transformer_config import TransformerConfig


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


@pytest.mark.parametrize("precision", ["bf16", "mxfp8", "mxfp8_params", "mxfp8_wire"])
def test_te_backend_precision_config(precision):
    options = {}
    if precision != "bf16":
        options.update(fp8="e4m3", fp8_recipe="mxfp8")
    if precision == "mxfp8_params":
        options["fp8_param"] = True
    if precision == "mxfp8_wire":
        options.update(moe_dispatch_fwd_dtype="mxfp8", moe_combine_bwd_dtype="mxfp8")
    config = te_config(**options)
    assert config.moe_megakernel_backend == "te"
    assert not config.use_transformer_engine_op_fuser


@pytest.mark.parametrize(
    "overrides,match",
    [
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


@pytest.mark.parametrize(
    "overrides",
    [
        {"cuda_graph_impl": "local", "cuda_graph_modules": ["attn"]},
        {"cuda_graph_impl": "transformer_engine", "cuda_graph_modules": ["attn"]},
        {"enable_cuda_graph": True, "cuda_graph_modules": ["attn"]},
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
    "cuda_graph_impl,modules",
    [
        ("local", []),
        ("local", ["moe"]),
        ("transformer_engine", []),
        ("transformer_engine", ["moe"]),
        ("full_iteration", []),
    ],
)
@pytest.mark.parametrize("capacity_factor", [None, 16.0])
def test_te_cuda_graph_requires_capacity_for_moe(cuda_graph_impl, modules, capacity_factor):
    options = dict(
        cuda_graph_impl=cuda_graph_impl,
        cuda_graph_modules=modules,
        moe_expert_rank_capacity_factor=capacity_factor,
    )
    if capacity_factor is None:
        with pytest.raises(ValueError, match="fixed receive capacity"):
            te_config(**options)
    else:
        te_config(**options)


@pytest.mark.parametrize("scope", ["moe_router", "moe_preprocess"])
@pytest.mark.parametrize("capacity_factor", [None, 16.0])
def test_te_cuda_graph_rejects_partial_moe_scope(scope, capacity_factor):
    with pytest.raises(ValueError, match="whole-MoE"):
        te_config(
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=[scope],
            moe_expert_rank_capacity_factor=capacity_factor,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_authoritative_routes_and_probability_gradients():
    probs = torch.tensor(
        [[0.0, 90.0, 0.5, 80.0], [7.0, 8.0, 9.0, 10.0]], device="cuda", requires_grad=True
    )
    routes = torch.tensor([[True, False, True, False], [False, False, False, False]], device="cuda")
    weights, indices = routing_map_to_indices(probs, routes, 2)
    torch.testing.assert_close(
        indices, torch.tensor([[0, 2], [-1, -1]], dtype=torch.int32, device="cuda")
    )
    torch.testing.assert_close(weights, torch.tensor([[0.0, 0.5], [0.0, 0.0]], device="cuda"))
    weights.backward(torch.tensor([[2.0, 3.0], [4.0, 5.0]], device="cuda"))
    torch.testing.assert_close(
        probs.grad, torch.tensor([[2.0, 0.0, 3.0, 0.0], [0.0] * 4], device="cuda")
    )


def _assert_relative_error(actual, expected, tolerance, name):
    actual, expected = actual.detach().float(), expected.detach().float()
    assert actual.shape == expected.shape, name
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), name
    error = torch.linalg.vector_norm(actual - expected)
    scale = torch.linalg.vector_norm(expected).clamp_min(1e-8)
    assert error <= tolerance * scale + 1e-6, f"{name}: relative L2 error {(error / scale).item()}"


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize(
    "precision", ["bf16", "mxfp8", "mxfp8_params", "mxfp8_wire", "mxfp8_params_wire"]
)
@pytest.mark.parametrize("static_capacity", [False, True])
@pytest.mark.parametrize("accumulate_main_grad", [False, True])
@pytest.mark.parametrize("compact_routes", [False, True])
def test_te_mega_op_matches_native_moe(
    precision, static_capacity, accumulate_main_grad, compact_routes, monkeypatch
):
    """Compare two in-flight microbatches against separately computed native gradients."""
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available() or Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("requires an even number of CUDA ranks, at least two")
    if precision != "bf16" and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("MXFP8 requires Blackwell or newer")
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
        "gradient_accumulation_fusion": accumulate_main_grad,
        "moe_mlp_glu_interleave_size": 32,
        "moe_use_grouped_tensor": True,
    }
    if precision != "bf16":
        options.update(fp8="e4m3", fp8_recipe="mxfp8")
    if precision in ("mxfp8_params", "mxfp8_params_wire"):
        options["fp8_param"] = True
    if precision in ("mxfp8_wire", "mxfp8_params_wire"):
        options.update(moe_dispatch_fwd_dtype="mxfp8", moe_combine_bwd_dtype="mxfp8")
    if static_capacity:
        options["moe_expert_rank_capacity_factor"] = 16.0
    candidate_config = te_config(**options)
    reference_config = replace(
        candidate_config,
        moe_megakernel_backend=None,
        moe_expert_capacity_factor=1.0,
        moe_expert_rank_capacity_factor=None,
        use_transformer_engine_op_fuser=True,
        moe_dispatch_fwd_dtype="bf16",
        moe_combine_bwd_dtype="bf16",
        moe_token_dispatcher_type="alltoall",
        gradient_accumulation_fusion=False,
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
        with get_fp8_context(candidate_config, is_init=True):
            candidate = MoELayer(candidate_config, submodules, pg_collection=groups).cuda()
            reference = MoELayer(reference_config, submodules, pg_collection=groups).cuda()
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
            candidate_weights, candidate_routes = candidate_probs, routes
            if compact_routes:
                candidate_weights, candidate_routes = routing_map_to_indices(
                    candidate_probs, routes, 2
                )
                # Compact router order need not match the adapter's expert-ID order.
                candidate_weights = candidate_weights.flip(1)
                candidate_routes = candidate_routes.flip(1).long()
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
            tolerance = 0.12 if precision in ("mxfp8_wire", "mxfp8_params_wire") else 0.02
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
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        ep.ep_finalize()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("padding", [False, True])
def test_te_compact_routes_preserve_zero_weights_and_padding(padding, monkeypatch):
    """Compact routes bypass map conversion, with the same sequence-first padding semantics."""
    from megatron.core.transformer.moe.megakernel.te_fused_moe_op import backend

    def unexpected_adapter(*args, **kwargs):
        raise AssertionError("Compact routes must not launch the dense-map adapter")

    monkeypatch.setattr(backend, "routing_map_to_indices", unexpected_adapter)
    layer = SimpleNamespace(config=SimpleNamespace(moe_router_topk=2, num_moe_experts=4))
    indices = torch.tensor([[3, 0], [1, 2], [2, 0], [0, 3], [2, 1], [3, 0]])
    probabilities = torch.tensor(
        [[0.0, 0.3], [0.2, 0.5], [0.6, 0.2], [0.1, 0.8], [0.4, 0.0], [0.7, 0.1]], requires_grad=True
    )
    mask = torch.tensor([[False, True, False], [False, False, True]]) if padding else None
    weights, routes = backend.TEFusedMoEOp._routing_inputs(layer, probabilities, indices, mask)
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
def test_te_shared_expert_recomputation(precision):
    """Observe shared-expert backward recomputation and compare all gradients."""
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
    if precision == "mxfp8" and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("MXFP8 requires Blackwell or newer")
    ops = pytest.importorskip("transformer_engine.pytorch.ops")
    if not all(hasattr(ops, name) for name in ("MoeDispatch", "MoeCombine")):
        pytest.skip("requires TE with NCCL EP dispatch/combine operations")

    config = te_config(
        moe_shared_expert_intermediate_size=512,
        moe_expert_rank_capacity_factor=16.0,
        recompute_granularity="selective",
        recompute_modules=["shared_experts"],
        fp8="e4m3" if precision == "mxfp8" else None,
        fp8_recipe="mxfp8",
    )
    reference_config = replace(config, recompute_granularity=None, recompute_modules=[])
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
        candidate.shared_experts.register_forward_pre_hook(
            lambda *_: candidate_calls.append(torch.is_grad_enabled())
        )
        reference.shared_experts.register_forward_pre_hook(
            lambda *_: reference_calls.append(torch.is_grad_enabled())
        )
        hidden = torch.randn(32, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16)
        candidate_hidden = hidden.clone().requires_grad_()
        reference_hidden = hidden.clone().requires_grad_()
        with get_fp8_context(config):
            candidate_output, _ = candidate(candidate_hidden)
        with get_fp8_context(reference_config):
            reference_output, _ = reference(reference_hidden)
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
