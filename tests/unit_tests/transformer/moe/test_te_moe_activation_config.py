# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Activation policy boundaries for the TE MoE backend."""

import pytest
import torch

from tests.unit_tests.transformer.moe.test_te_fused_moe_op import te_config

_EXPERT_OFFLOAD = dict(fine_grained_activation_offloading=True, offload_modules=["fused_moe_op"])
_MOE_RECOMPUTE = dict(recompute_granularity="selective", recompute_modules=["moe"])
_FULL_GRAPH = dict(cuda_graph_impl="full_iteration", moe_expert_rank_capacity_factor=16.0)


@pytest.mark.parametrize("mxfp8", [False, True], ids=["bf16", "mxfp8"])
@pytest.mark.parametrize(
    "graph",
    [
        {},
        dict(cuda_graph_impl="transformer_engine", cuda_graph_modules=["attn", "moe_router"]),
        dict(**_FULL_GRAPH, moe_paged_stash=True),
    ],
    ids=["eager", "partial", "full-stash"],
)
def test_te_moe_activation_and_wgrad_options(graph, mxfp8):
    options = graph.copy()
    if mxfp8:
        options.update(
            fp8="e4m3",
            fp8_recipe="mxfp8",
            moe_dispatch_fwd_dtype="mxfp8",
            moe_combine_bwd_dtype="mxfp8",
        )
    te_config(**options, recompute_granularity="selective", recompute_modules=["core_attn"])
    with pytest.raises(ValueError, match="moe_act.*recompute_modules"):
        te_config(**options, recompute_granularity="selective", recompute_modules=["moe_act"])
    for option in ("delay_wgrad_compute", "overlap_dispatch_backward_with_experts_wgrad"):
        with pytest.raises(ValueError, match=option):
            te_config(**options, **{option: True})


def test_te_moe_legacy_recompute_flags():
    with pytest.raises(ValueError, match="moe_act.*recompute_modules"):
        te_config(moe_layer_recompute=True, recompute_modules=["moe_act"])
    with pytest.raises(ValueError, match="recompute 'moe' with local"):
        te_config(
            enable_cuda_graph=True,
            cuda_graph_modules=["attn"],
            moe_expert_rank_capacity_factor=16.0,
            moe_layer_recompute=True,
        )
    te_config(external_cuda_graph=True, cuda_graph_modules=["attn"], moe_layer_recompute=True)
    te_config(
        moe_megakernel_backend=None,
        moe_single_grouped_weight=False,
        recompute_granularity="selective",
        recompute_modules=["moe_act"],
    )


@pytest.mark.parametrize("preprocess", [False, True])
def test_te_moe_recompute_partial_router_graph(preprocess):
    modules = ["attn", "moe_router"]
    if preprocess:
        modules.append("moe_preprocess")
    graph = dict(cuda_graph_impl="transformer_engine", cuda_graph_modules=modules)
    te_config(**graph, **_MOE_RECOMPUTE)
    te_config(**graph, moe_layer_recompute=True)
    with pytest.raises(AssertionError, match="moe recompute is not supported"):
        te_config(
            **graph, **_MOE_RECOMPUTE, moe_megakernel_backend=None, moe_single_grouped_weight=False
        )


@pytest.mark.parametrize(
    "routing",
    [
        dict(moe_input_jitter_eps=0.1),
        dict(moe_router_force_load_balancing=True),
        dict(moe_router_force_biased=0.0),
        dict(moe_enable_routing_replay=True),
    ],
)
def test_te_moe_recompute_requires_reproducible_routes(routing):
    graph = dict(cuda_graph_impl="transformer_engine", cuda_graph_modules=["moe_router"])
    te_config(**graph, **routing)
    with pytest.raises(ValueError, match="moe_router CUDA graph requires deterministic routing"):
        te_config(**graph, **routing, **_MOE_RECOMPUTE)


def test_te_moe_stash_needs_schedule_before_capture():
    with pytest.raises(ValueError, match="moe_paged_stash.*cuda_graph_warmup_steps"):
        te_config(**_FULL_GRAPH, moe_paged_stash=True, cuda_graph_warmup_steps=0)
    te_config(**_FULL_GRAPH, moe_paged_stash=True, cuda_graph_warmup_steps=3, **_MOE_RECOMPUTE)
    te_config(**_FULL_GRAPH, cuda_graph_warmup_steps=0)
    te_config(moe_paged_stash=True, moe_expert_rank_capacity_factor=16.0, cuda_graph_warmup_steps=0)


@pytest.mark.parametrize("impl,modules", [("local", ["attn"]), ("transformer_engine", [])])
def test_te_moe_per_layer_graph_expert_offload(impl, modules):
    with pytest.raises(ValueError, match="fused_moe_op inside a per-layer CUDA graph"):
        te_config(
            cuda_graph_impl=impl,
            cuda_graph_modules=modules,
            moe_expert_rank_capacity_factor=16.0,
            **_EXPERT_OFFLOAD,
        )


def test_te_moe_expert_offload_outside_per_layer_graph():
    te_config(
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["attn", "moe_router", "moe_preprocess"],
        **_EXPERT_OFFLOAD,
    )
    te_config(**_FULL_GRAPH, fine_grained_offloading_max_inflight_offloads=0, **_EXPERT_OFFLOAD)
    te_config(
        fine_grained_activation_offloading=True, offload_modules=["core_attn"], **_MOE_RECOMPUTE
    )
    with pytest.raises(ValueError, match="cpu_offloading"):
        te_config(cpu_offloading=True)
    with pytest.raises(AssertionError, match="Cannot offload"):
        te_config(moe_layer_recompute=True, **_EXPERT_OFFLOAD)


@pytest.mark.parametrize("module", ["fused_moe_op", "core_attn"])
def test_te_moe_full_recompute_offload(module):
    options = dict(
        num_layers=6,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.bfloat16,
        recompute_granularity="full",
        recompute_num_layers=1,
        fine_grained_activation_offloading=True,
        offload_modules=[module],
    )
    with pytest.raises(ValueError, match="Uniform full recompute leaves no layers"):
        te_config(**options, recompute_method="uniform")
    te_config(**options, recompute_method="block")
    te_config(
        **options,
        **_FULL_GRAPH,
        recompute_method="block",
        fine_grained_offloading_max_inflight_offloads=0,
    )
