# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for fused MoE permute/unpermute when a rank receives zero tokens (#8690)."""

import pytest
import torch

import megatron.core.transformer.moe.moe_utils as moe_utils
from megatron.core.extensions.transformer_engine import (
    HAVE_TE,
    TEColumnParallelGroupedLinear,
    TEColumnParallelLinear,
    TERowParallelGroupedLinear,
    TERowParallelLinear,
)
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.moe.experts import (
    GroupedMLPSubmodules,
    SequentialMLP,
    TEGroupedMLP,
)
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.moe_utils import permute, unpermute
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def _make_moe_layer(
    ep_size: int,
    tp_size: int,
    cp_size: int,
    moe_permute_fusion: bool,
    moe_grouped_gemm: bool,
    expert_tp_size: int = 1,
) -> MoELayer:
    cfg = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        ffn_hidden_size=128,
        moe_ffn_hidden_size=128,
        num_attention_heads=max(4, tp_size),
        num_moe_experts=ep_size * 2,
        moe_router_topk=2,
        moe_token_dispatcher_type="allgather",
        moe_permute_fusion=moe_permute_fusion,
        moe_grouped_gemm=moe_grouped_gemm,
        tensor_model_parallel_size=tp_size,
        context_parallel_size=cp_size,
        expert_model_parallel_size=ep_size,
        expert_tensor_parallel_size=expert_tp_size,
        sequence_parallel=(tp_size > 1),
        bf16=True,
        params_dtype=torch.bfloat16,
        add_bias_linear=False,
    )
    if moe_grouped_gemm:
        submodules = MoESubmodules(
            experts=lambda *args, **kwargs: TEGroupedMLP(
                *args,
                submodules=GroupedMLPSubmodules(
                    linear_fc1=TEColumnParallelGroupedLinear,
                    linear_fc2=TERowParallelGroupedLinear,
                ),
                **kwargs,
            )
        )
    else:
        submodules = MoESubmodules(
            experts=lambda *args, **kwargs: SequentialMLP(
                *args,
                submodules=MLPSubmodules(
                    linear_fc1=TEColumnParallelLinear,
                    linear_fc2=TERowParallelLinear,
                ),
                **kwargs,
            )
        )
    layer = MoELayer(cfg, submodules=submodules).cuda().to(torch.bfloat16)
    layer.set_layer_number(0)
    return layer


@pytest.mark.skipif(not torch.cuda.is_available() or not HAVE_TE, reason="requires CUDA and TE")
@pytest.mark.parametrize("with_probs", [False, True])
@pytest.mark.parametrize("train_mode", [False, True])
def test_fused_permute_unpermute_zero_out_tokens_skips_te_kernel(
    monkeypatch, with_probs: bool, train_mode: bool
):
    """Verify fused permute/unpermute bypass TE kernels when num_out_tokens == 0."""

    def _fail_te(*args, **kwargs):
        raise AssertionError(
            "moe_permute (mask map) requires num_out_tokens > 0, got 0."
        )

    monkeypatch.setattr(moe_utils, "fused_permute", _fail_te)
    monkeypatch.setattr(moe_utils, "fused_permute_with_probs", _fail_te)
    monkeypatch.setattr(moe_utils, "fused_unpermute", _fail_te)

    tokens = torch.randn(
        8, 16, device="cuda", dtype=torch.bfloat16, requires_grad=train_mode
    )
    routing_map = torch.zeros(8, 2, device="cuda", dtype=torch.bool)
    probs = (
        torch.randn(8, 2, device="cuda", dtype=torch.float32, requires_grad=train_mode)
        if with_probs
        else None
    )
    if probs is not None and train_mode:
        # Ensure non-finite entries in unused probs never turn into NaN gradients.
        with torch.no_grad():
            probs[0, 0] = float("inf")

    tokens_per_expert = torch.zeros(2, dtype=torch.long)

    ctx = torch.enable_grad() if train_mode else torch.no_grad()
    with ctx:
        permuted_tokens, permuted_probs, sorted_indices, pad_offsets, out_tpe = permute(
            tokens,
            routing_map,
            probs=probs,
            num_out_tokens=0,
            fused=True,
            tokens_per_expert=tokens_per_expert,
        )
        assert permuted_tokens.shape == (0, 16)
        assert permuted_tokens.dtype == tokens.dtype
        assert permuted_tokens.device == tokens.device
        assert sorted_indices.shape == (0,)
        assert pad_offsets is None
        assert out_tpe is tokens_per_expert
        if with_probs:
            assert permuted_probs is not None
            assert permuted_probs.shape == (0,)
            assert permuted_probs.dtype == probs.dtype
        else:
            assert permuted_probs is None

        restored = unpermute(
            permuted_tokens,
            sorted_indices,
            restore_shape=tokens.shape,
            probs=probs,
            routing_map=routing_map,
            fused=True,
        )
        assert restored.shape == tokens.shape
        assert restored.dtype == tokens.dtype
        assert restored.device == tokens.device
        assert torch.count_nonzero(restored) == 0

    if train_mode:
        restored.sum().backward()
        assert tokens.grad is not None
        assert tokens.grad.shape == tokens.shape
        assert torch.isfinite(tokens.grad).all()
        assert torch.count_nonzero(tokens.grad) == 0
        if probs is not None:
            assert probs.grad is not None
            assert probs.grad.shape == probs.shape
            assert torch.isfinite(probs.grad).all()
            assert torch.count_nonzero(probs.grad) == 0


def _assert_routed_to_first_rank(layer):
    """Check the precondition for zero-token parity after each all-gather."""
    dispatcher = layer.token_dispatcher
    expected = dispatcher.local_map.numel() if dispatcher.ep_rank == 0 else 0
    assert dispatcher.local_map.sum().item() == expected


@pytest.mark.skipif(not torch.cuda.is_available() or not HAVE_TE, reason="requires CUDA and TE")
@pytest.mark.parametrize("moe_grouped_gemm", [True, False])
def test_allgather_dispatcher_zero_token_ep_rank_matches_unfused(moe_grouped_gemm: bool):
    """AllGather dispatcher with fused permute matches unfused when EP ranks get 0 tokens."""
    world_size = Utils.world_size
    if world_size < 2:
        pytest.skip("requires world_size >= 2 to leave an EP rank with zero tokens")

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=world_size,
    )
    try:
        torch.manual_seed(1234)
        layer_fused = _make_moe_layer(
            ep_size=world_size,
            tp_size=1,
            cp_size=1,
            moe_permute_fusion=True,
            moe_grouped_gemm=moe_grouped_gemm,
        )
        layer_unfused = _make_moe_layer(
            ep_size=world_size,
            tp_size=1,
            cp_size=1,
            moe_permute_fusion=False,
            moe_grouped_gemm=moe_grouped_gemm,
        )
        layer_unfused.load_state_dict(layer_fused.state_dict())

        # Force all tokens onto experts 0 and 1 (owned by EP rank 0) so EP ranks 1..N-1 get 0.
        for layer in (layer_fused, layer_unfused):
            with torch.no_grad():
                layer.router.weight.zero_()
                layer.router.weight[0].fill_(10.0)
                layer.router.weight[1].fill_(10.0)

        base_x = torch.rand(4, 1, 64, device="cuda", dtype=torch.bfloat16) + 0.1

        # Inference path (e.g. get_logprobs in #8690).
        with torch.no_grad():
            out_fused_eval, _ = layer_fused(base_x)
            out_unfused_eval, _ = layer_unfused(base_x)
        _assert_routed_to_first_rank(layer_fused)
        torch.testing.assert_close(out_fused_eval, out_unfused_eval, rtol=1e-2, atol=1e-2)

        # Training path (forward + backward across all EP ranks without collective deadlock).
        x_fused = base_x.clone().detach().requires_grad_(True)
        x_unfused = base_x.clone().detach().requires_grad_(True)

        out_fused, _ = layer_fused(x_fused)
        out_unfused, _ = layer_unfused(x_unfused)
        _assert_routed_to_first_rank(layer_fused)
        torch.testing.assert_close(out_fused, out_unfused, rtol=1e-2, atol=1e-2)

        grad_out = torch.randn_like(out_fused)
        out_fused.backward(grad_out)
        out_unfused.backward(grad_out)

        torch.testing.assert_close(x_fused.grad, x_unfused.grad, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(
            layer_fused.router.weight.grad,
            layer_unfused.router.weight.grad,
            rtol=1e-2,
            atol=1e-2,
        )
        for (name, p_f), (_, p_u) in zip(
            layer_fused.experts.named_parameters(),
            layer_unfused.experts.named_parameters(),
        ):
            assert (p_f.grad is None) == (p_u.grad is None), f"grad mismatch for {name}"
            if p_f.grad is not None:
                torch.testing.assert_close(p_f.grad, p_u.grad, rtol=1e-2, atol=1e-2)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available() or not HAVE_TE, reason="requires CUDA and TE")
def test_allgather_dispatcher_zero_token_tp_cp_ep_sp_parity():
    """Verify TP>1, CP>1, EP=world_size, SP=True zero-token parity (exact #8690 topology)."""
    world_size = Utils.world_size
    if world_size == 16:
        tp_size, cp_size = 4, 4
    elif world_size == 8:
        tp_size, cp_size = 2, 4
    elif world_size == 4:
        tp_size, cp_size = 2, 2
    else:
        pytest.skip("requires world_size in {4, 8, 16} for TP*CP=EP topology")

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp_size,
        pipeline_model_parallel_size=1,
        context_parallel_size=cp_size,
        expert_model_parallel_size=world_size,
        expert_tensor_parallel_size=1,
    )
    try:
        torch.manual_seed(4321)
        layer_fused = _make_moe_layer(
            ep_size=world_size,
            tp_size=tp_size,
            cp_size=cp_size,
            moe_permute_fusion=True,
            moe_grouped_gemm=True,
            expert_tp_size=1,
        )
        layer_unfused = _make_moe_layer(
            ep_size=world_size,
            tp_size=tp_size,
            cp_size=cp_size,
            moe_permute_fusion=False,
            moe_grouped_gemm=True,
            expert_tp_size=1,
        )
        layer_unfused.load_state_dict(layer_fused.state_dict())

        for layer in (layer_fused, layer_unfused):
            with torch.no_grad():
                layer.router.weight.zero_()
                layer.router.weight[0].fill_(10.0)
                layer.router.weight[1].fill_(10.0)

        # Microbatch size 1 with sequence-parallel local sequence length.
        base_x = torch.rand(4, 1, 64, device="cuda", dtype=torch.bfloat16) + 0.1

        with torch.no_grad():
            out_f_eval, _ = layer_fused(base_x)
            out_u_eval, _ = layer_unfused(base_x)
        _assert_routed_to_first_rank(layer_fused)
        torch.testing.assert_close(out_f_eval, out_u_eval, rtol=1e-2, atol=1e-2)

        x_f = base_x.clone().detach().requires_grad_(True)
        x_u = base_x.clone().detach().requires_grad_(True)
        out_f, _ = layer_fused(x_f)
        out_u, _ = layer_unfused(x_u)
        _assert_routed_to_first_rank(layer_fused)
        torch.testing.assert_close(out_f, out_u, rtol=1e-2, atol=1e-2)

        grad_out = torch.randn_like(out_f)
        out_f.backward(grad_out)
        out_u.backward(grad_out)
        torch.testing.assert_close(x_f.grad, x_u.grad, rtol=1e-2, atol=1e-2)
    finally:
        Utils.destroy_model_parallel()
