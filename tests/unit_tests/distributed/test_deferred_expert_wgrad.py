# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from contextlib import nullcontext

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.utils import is_te_min_version
from tests.unit_tests.test_utilities import Utils


def _expert_parallel_size() -> int:
    # Keep expert_dp >= 2 so premature 1/DP bucket scaling is observable on 2, 4, or 8 ranks.
    return 2 if Utils.world_size >= 4 and Utils.world_size % 2 == 0 else 1


def _make_moe_config(fusion: bool, defer: bool, ep_size: int) -> TransformerConfig:
    return TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=4,
        expert_model_parallel_size=ep_size,
        moe_ffn_hidden_size=128,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        moe_router_topk=2,
        add_bias_linear=False,
        params_dtype=torch.bfloat16,
        bf16=True,
        gradient_accumulation_fusion=fusion,
        overlap_dispatch_backward_with_experts_wgrad=defer,
    )


def _assert_delayed_matches_reference(
    reference: DistributedDataParallel, delayed: DistributedDataParallel
) -> None:
    with torch.no_grad():
        for src, dst in zip(reference.parameters(), delayed.parameters()):
            dst.copy_(src)
    groups = delayed.expert_parallel_bucket_groups or delayed.bucket_groups
    assert groups

    # DDP learns hook counts on the first iteration. Only the second can launch
    # a bucket early. Accumulate two microbatches so a lost first grad is visible.
    for _ in range(2):
        for model in (reference, delayed):
            model.zero_grad_buffer()
        for microbatch in range(2):
            x = torch.randn(64, 1, 128, device="cuda", dtype=torch.bfloat16)
            for model in (reference, delayed):
                with model.no_sync() if microbatch == 0 else nullcontext():
                    hidden = x.detach().requires_grad_()
                    for layer in model.module:
                        hidden = hidden + layer(hidden)[0]
                    hidden.sum().backward()
            if microbatch == 0:
                for group in groups:
                    assert not group.per_param_grad_ready_counts
        for model in (reference, delayed):
            model.finish_grad_sync()
        # Check the ordinary router parameters as well as both expert projections.
        for src, dst in zip(reference.parameters(), delayed.parameters()):
            assert dst.grad is None
            torch.testing.assert_close(dst.main_grad, src.main_grad)


@pytest.mark.skipif(not is_te_min_version("2.3.0"), reason="Requires delayed TE wgrad")
@pytest.mark.parametrize("fusion", [False, True])
@pytest.mark.parametrize("overlap_grad_reduce", [False, True])
def test_deferred_expert_wgrad(fusion, overlap_grad_reduce):
    """A shared bucket must include both layers' wgrads before DDP scales it."""
    if Utils.world_size < 2:
        pytest.skip("Requires at least 2 ranks so expert DP >= 2")
    ep_size = _expert_parallel_size()

    def build(defer: bool) -> DistributedDataParallel:
        config = _make_moe_config(fusion=fusion, defer=defer, ep_size=ep_size)
        spec = get_gpt_layer_with_transformer_engine_submodules(
            num_experts=4, moe_grouped_gemm=True
        ).mlp
        layers = torch.nn.ModuleList(
            [MoELayer(config, get_submodules(spec)) for _ in range(2)]
        ).cuda()
        ddp_config = DistributedDataParallelConfig(
            overlap_grad_reduce=overlap_grad_reduce, grad_reduce_in_fp32=True
        )
        return DistributedDataParallel(config, ddp_config, layers)

    try:
        Utils.initialize_model_parallel(expert_model_parallel_size=ep_size)
        model_parallel_cuda_manual_seed(123)
        _assert_delayed_matches_reference(build(False), build(True))
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not is_te_min_version("2.3.0"), reason="Requires delayed TE wgrad")
@pytest.mark.parametrize("fusion", [False, True])
def test_per_layer_delayed_wgrad_without_top_level_flag(fusion):
    """DDP must honor skip_backward_post_hook even when top-level configs disable delay."""
    if Utils.world_size < 2:
        pytest.skip("Requires at least 2 ranks so expert DP >= 2")
    ep_size = _expert_parallel_size()

    def build(defer_layers: bool) -> DistributedDataParallel:
        top_config = _make_moe_config(fusion=fusion, defer=False, ep_size=ep_size)
        layer_config = _make_moe_config(fusion=fusion, defer=defer_layers, ep_size=ep_size)
        spec = get_gpt_layer_with_transformer_engine_submodules(
            num_experts=4, moe_grouped_gemm=True
        ).mlp
        layers = torch.nn.ModuleList(
            [MoELayer(layer_config, get_submodules(spec)) for _ in range(2)]
        ).cuda()
        ddp_config = DistributedDataParallelConfig(
            overlap_grad_reduce=True, grad_reduce_in_fp32=True, delay_wgrad_compute=False
        )
        return DistributedDataParallel(top_config, ddp_config, layers)

    try:
        Utils.initialize_model_parallel(expert_model_parallel_size=ep_size)
        model_parallel_cuda_manual_seed(123)
        _assert_delayed_matches_reference(build(False), build(True))
    finally:
        Utils.destroy_model_parallel()
