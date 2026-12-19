# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Contracts and distributed numerical checks for the NCCL EP TE backend."""

import inspect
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


def test_te_backend_parallel_folding():
    """Attention TP may shard tokens across ranks, but each expert must stay intact."""
    config = te_config(
        tensor_model_parallel_size=2,
        expert_tensor_parallel_size=1,
        sequence_parallel=True,
        moe_single_grouped_weight=False,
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
        {"cuda_graph_impl": "local", "cuda_graph_modules": ["moe"]},
        {"cuda_graph_impl": "local", "cuda_graph_modules": ["attn"]},
        {
            "cuda_graph_impl": "local",
            "cuda_graph_modules": ["mlp"],
            "num_layers": 2,
            "moe_layer_freq": [0, 1],
        },
        {
            "cuda_graph_impl": "local",
            "cuda_graph_modules": ["attn"],
            "inference_cuda_graph_scope": "block",
        },
        {"enable_cuda_graph": True, "cuda_graph_modules": ["attn"]},
        {"cuda_graph_impl": "transformer_engine", "cuda_graph_modules": []},
        {"cuda_graph_impl": "transformer_engine", "cuda_graph_modules": ["moe"]},
        {"cuda_graph_impl": "full_iteration", "cuda_graph_modules": []},
    ],
)
def test_te_cuda_graph_requires_capacity_for_moe(overrides):
    with pytest.raises(ValueError, match="fixed receive capacity"):
        te_config(moe_expert_rank_capacity_factor=None, **overrides)
    te_config(moe_expert_rank_capacity_factor=16.0, **overrides)


@pytest.mark.parametrize("scope", ["moe_router", "moe_preprocess"])
@pytest.mark.parametrize("capacity_factor", [None, 16.0])
def test_te_cuda_graph_rejects_local_partial_moe_scope(scope, capacity_factor):
    with pytest.raises(ValueError, match="transformer_engine"):
        te_config(
            cuda_graph_impl="local",
            cuda_graph_modules=[scope],
            moe_expert_rank_capacity_factor=capacity_factor,
        )


def test_te_cuda_graph_preprocess_requires_router():
    with pytest.raises(AssertionError, match="only supported with moe_router"):
        te_config(cuda_graph_impl="transformer_engine", cuda_graph_modules=["moe_preprocess"])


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
@pytest.mark.parametrize(
    "precision", ["bf16", "mxfp8", "mxfp8_params", "mxfp8_wire", "mxfp8_params_wire"]
)
@pytest.mark.parametrize("static_capacity", [False, True])
@pytest.mark.parametrize("accumulate_main_grad", [False, True])
@pytest.mark.parametrize("compact_routes", [False, True])
def test_te_mega_op_matches_native_moe(
    precision, static_capacity, accumulate_main_grad, compact_routes, monkeypatch
):
    _check_te_mega_op_matches_native_moe(
        precision, static_capacity, accumulate_main_grad, compact_routes, monkeypatch, tp=1
    )


@pytest.mark.launch_on_gb200
def test_te_mega_op_matches_native_moe_with_sequence_parallelism(monkeypatch):
    """Compare EP dispatch of distinct token shards with the native all-to-all dispatcher."""
    _check_te_mega_op_matches_native_moe(
        precision="bf16",
        static_capacity=False,
        accumulate_main_grad=True,
        compact_routes=True,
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
        compact_routes=True,
        monkeypatch=monkeypatch,
        tp=1,
        interleave_size=None,
    )


def _check_te_mega_op_matches_native_moe(
    precision,
    static_capacity,
    accumulate_main_grad,
    compact_routes,
    monkeypatch,
    tp,
    *,
    interleave_size=32,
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
    if interleave_size is not None:
        options["moe_mlp_glu_interleave_size"] = interleave_size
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
            monkeypatch.setattr(type(candidate.router), "returns_compact_routes", compact_routes)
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


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize(
    "preprocess,compact_routes,tp",
    [(False, True, 1), (True, True, 1), (True, False, 1), (True, True, 2)],
    ids=["router", "router-preprocess", "dense-preprocess", "router-preprocess-tp2"],
)
def test_te_partial_cuda_graph_matches_eager(preprocess, compact_routes, tp, monkeypatch):
    """Replay changing routes with native MXFP8 experts, two slots and real main_grad buffers.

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
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available() or Utils.world_size < 4 or Utils.world_size % 4:
        pytest.skip("requires a multiple of four CUDA ranks for PP2/EP2")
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
            modules = ["moe_router"] + (["moe_preprocess"] if preprocess else [])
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
                fp8="e4m3",
                fp8_recipe="mxfp8",
                fp8_param=True,
                gradient_accumulation_fusion=True,
                moe_mlp_glu_interleave_size=32,
                moe_use_grouped_tensor=True,
                moe_router_fusion=compact_routes,
                moe_router_load_balancing_type="aux_loss",
                moe_aux_loss_coeff=1e-2,
                moe_dispatch_fwd_dtype="mxfp8",
                moe_combine_bwd_dtype="mxfp8",
                moe_shared_expert_intermediate_size=512 if preprocess else None,
            )
            eager_config = replace(config, cuda_graph_impl="none", cuda_graph_modules=[])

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
            markers = []
            backend._mega_op[0].register_forward_pre_hook(
                lambda _, args, kwargs: markers.append(kwargs.get("is_first_microbatch")),
                with_kwargs=True,
            )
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
                if "is_first_microbatch" in inspect.signature(ops.Sequential.forward).parameters:
                    assert markers == [True, False]
                else:
                    assert markers == [None, None]
                markers.clear()
                assert len(buffers) == start + 2
                assert buffers[start] is not buffers[start + 1]
                assert not torch.equal(received_routes[start], received_routes[start + 1])
                assert preprocessing_flags[start:] == [preprocess, preprocess]
                assert len(expert_hooks) == hooks_before_capture + 4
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA route adapter")
@pytest.mark.parametrize("compact", [False, True])
def test_te_integer_routes_when_topk_equals_expert_count(compact):
    """An all-ones mask routes to every expert, even if it looks like repeated IDs."""
    from megatron.core.transformer.moe.megakernel.te_fused_moe_op.backend import TEFusedMoEOp

    layer = SimpleNamespace(config=SimpleNamespace(moe_router_topk=4, num_moe_experts=4))
    probs = torch.tensor(
        [[0.0, 0.2, 0.3, 0.5], [0.1, 0.2, 0.3, 0.4]], device="cuda", requires_grad=True
    )
    ids = [3, 0, 1, 2] if compact else [0, 1, 2, 3]
    routes = torch.tensor([ids if compact else [1] * 4] * 2, device="cuda", dtype=torch.int32)
    mask = torch.tensor([[False, True]], device="cuda")
    weights, indices = TEFusedMoEOp._routing_inputs(
        layer, probs, routes, mask, compact_routes=compact
    )
    torch.testing.assert_close(indices, routes.new_tensor([ids, [-1] * 4]))
    torch.testing.assert_close(weights, torch.stack([probs[0], torch.zeros_like(probs[1])]))
    upstream = torch.arange(1, 9, device="cuda", dtype=torch.float32).view_as(weights)
    weights.backward(upstream)
    torch.testing.assert_close(
        probs.grad, torch.stack([upstream[0], torch.zeros_like(upstream[1])])
    )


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
    weights, routes = backend.TEFusedMoEOp._routing_inputs(
        layer, probabilities, indices, mask, compact_routes=True
    )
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
    if precision == "mxfp8":
        _require_mxfp8()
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


@pytest.mark.launch_on_gb200
def test_te_local_cuda_graph_captures_moe():
    """The local attn scope captures the standard GPT layer, including NCCL EP."""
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
        cuda_graph_modules=["attn"],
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


@pytest.mark.launch_on_gb200
def test_te_mega_op_refreshes_weight_quantizers():
    """Exercise train/eval overrides and inherited MXFP8 recipes on the same BF16 weights."""
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available() or Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("requires an even number of CUDA ranks, at least two")
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("MXFP8 requires Blackwell or newer")
    ep = pytest.importorskip("transformer_engine.pytorch.ep")
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.fp8 import fp8_autocast

    if not hasattr(MXFP8BlockScaling, "enable_2d_quantization"):
        pytest.skip("requires TE with 2D MXFP8 weight quantization")

    from megatron.core.enums import Fp8Recipe
    from megatron.core.extensions.transformer_engine import (
        TEQuantizationParams,
        TEQuantizationRecipe,
    )
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_submodules,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.spec_utils import get_submodules

    config = te_config(fp8="e4m3", fp8_recipe="mxfp8", moe_use_grouped_tensor=True)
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
        fc1, fc2 = layer.experts.linear_fc1, layer.experts.linear_fc2
        training = TEQuantizationRecipe(fp8_quantization_recipe=Fp8Recipe.mxfp8)
        evaluation = replace(training, recipe_attrs={"enable_2d_quantization": True})
        fc1.te_quant_params = fc2.te_quant_params = TEQuantizationParams(training, evaluation)
        hidden = torch.randn(32, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16)
        outer = MXFP8BlockScaling()

        def run(train, expected_2d):
            layer.train(train)
            with torch.set_grad_enabled(train), fp8_autocast(enabled=True, fp8_recipe=outer):
                layer(hidden)
            op = layer.megakernel_experts._mega_op[0]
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
        assert run(False, True) is not restored
    finally:
        ep.ep_finalize()
        Utils.destroy_model_parallel()
