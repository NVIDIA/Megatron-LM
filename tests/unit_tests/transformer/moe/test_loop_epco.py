# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Regression checks for the opt-in Loop TE expert backend."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.core.transformer.loop.guards import packed_ep32_ring
from megatron.core.transformer.moe.epco_contract import (
    epco_budgets,
    fixed_receive_capacity,
    validate_epco,
)
from megatron.core.transformer.moe.megakernel.te_fused_moe_op import backend
from megatron.core.transformer.moe.megakernel.te_fused_moe_op.replay import (
    restore_routing,
    save_routing,
)


def test_replay_uses_recomputed_receive_order():
    """Two rows within each expert swap places without changing the expert counts."""
    permutations = [torch.tensor([0, 1, 2, 3]), torch.tensor([1, 0, 3, 2])]
    calls = []

    class RouteContext:
        def save_for_backward(self, *values):
            self.to_save = values

    class GroupedProjection(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight):
            order = permutations[len(calls)]
            handle = order.byte()
            buffer = SimpleNamespace(handle_mem=handle, eager=False, zero_copy=False)
            offsets = torch.tensor([0, 2, 4], dtype=torch.int64)
            received = x[order]
            state = RouteContext()
            state.buffer = buffer
            state.expert_token_offsets = offsets
            state.save_for_backward(received, weight)
            calls.append(buffer)
            marker = Mock()
            save_routing(state, buffer, offsets, marker)
            marker.assert_called_once_with(handle, offsets)
            assert handle._do_not_offload and offsets._do_not_offload
            assert buffer.handle_mem is handle and state.buffer.handle_mem is None
            ctx.save_for_backward(*state.to_save)
            state.to_save = None
            ctx.state = state
            return (received @ weight)[order.argsort()]

        @staticmethod
        def backward(ctx, dy):
            ctx.state.saved_tensors = ctx.saved_tensors
            state = restore_routing(ctx.state)
            received, weight = state.saved_tensors
            order = state.buffer.handle_mem.long()
            torch.testing.assert_close(order, permutations[1])
            assert ctx.state.buffer.handle_mem is None
            dr = dy[order]
            return (dr @ weight.T)[order.argsort()], received.T @ dr

    x = torch.arange(12, dtype=torch.float32).reshape(4, 3).requires_grad_()
    weight = torch.arange(6, dtype=torch.float32).reshape(3, 2).requires_grad_()
    dy = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    y = checkpoint(GroupedProjection.apply, x, weight, use_reentrant=False)
    y.backward(dy)
    assert len(calls) == 2
    torch.testing.assert_close(y, x @ weight)
    torch.testing.assert_close(x.grad, dy @ weight.T)
    torch.testing.assert_close(weight.grad, x.T @ dy)


@pytest.mark.parametrize("reserved", [None, 0, 8, 16, 32])
def test_ep_transport_budgets(reserved):
    options = {"max_tokens_per_rank": 16384}
    if reserved is not None:
        options["reserved_sms"] = reserved
    config = SimpleNamespace(
        moe_flex_dispatcher_num_sms=None, moe_megakernel_backend_config=options
    )
    ep = SimpleNamespace(EpSmConfig=SimpleNamespace)
    args = backend._transport_kwargs(ep, *epco_budgets(config))
    if reserved is None:
        assert args == {"max_num_sms": 32}
    else:
        assert set(args) == {"sm_config"}
        sm = args["sm_config"]
        assert sm.reserved_sms == reserved
        assert sm.dispatch_fwd_num_sms == sm.dispatch_bwd_num_sms == 32
        assert sm.combine_fwd_num_sms == sm.combine_bwd_num_sms == 32


@pytest.mark.parametrize("invalid", [-1, False, 1.5, None])
def test_invalid_reservation(invalid):
    config = SimpleNamespace(
        moe_flex_dispatcher_num_sms=32,
        moe_megakernel_backend_config={"reserved_sms": invalid, "max_tokens_per_rank": 4096},
    )
    with pytest.raises(ValueError, match="reserved_sms"):
        epco_budgets(config)


def test_receive_capacity_does_not_enable_token_dropping():
    config = SimpleNamespace(
        moe_megakernel_backend_config={"max_tokens_per_rank": 16384},
        moe_expert_capacity_factor=None,
        moe_expert_rank_capacity_factor=1.125,
        moe_pad_expert_input_to_capacity=False,
        moe_router_topk=8,
        num_moe_experts=256,
        expert_model_parallel_size=64,
    )
    assert fixed_receive_capacity(config, 16384, 256) == 147456
    config.moe_expert_rank_capacity_factor = 1.001
    with pytest.raises(ValueError, match="alignment slack"):
        fixed_receive_capacity(config, 16384, 256)
    config.moe_expert_capacity_factor = 1.125
    with pytest.raises(ValueError, match="token-dropping"):
        fixed_receive_capacity(config, 16384, 256)


def test_ep32_ring_layout_and_padding():
    config = SimpleNamespace(
        pipeline_model_parallel_size=7,
        tensor_model_parallel_size=1,
        expert_model_parallel_size=32,
        context_parallel_size=32,
        num_moe_experts=256,
        moe_router_topk=8,
        moe_megakernel_backend="te",
        max_seq_length_per_sample=131072,
        max_seqlen_per_dp_cp_rank=4096,
        microbatch_group_size_per_vp_stage=8,
        loop_iterations=2,
        mtp_num_layers=7,
        loop_reuse_sparse_kv=True,
        moe_megakernel_backend_config={"max_tokens_per_rank": 4096},
        moe_expert_capacity_factor=None,
        moe_expert_rank_capacity_factor=1.125,
        moe_pad_expert_input_to_capacity=False,
    )
    assert packed_ep32_ring(config)
    assert fixed_receive_capacity(config, 4096, 256) == 36864
    for name, value in (
        ("context_parallel_size", 64),
        ("expert_model_parallel_size", 64),
        ("max_seqlen_per_dp_cp_rank", 8192),
        ("microbatch_group_size_per_vp_stage", 7),
    ):
        assert not packed_ep32_ring(SimpleNamespace(**{**vars(config), name: value}))
    config.moe_expert_rank_capacity_factor = 1.03125
    with pytest.raises(ValueError, match="alignment slack"):
        fixed_receive_capacity(config, 4096, 256)


def test_non_te_backend_does_not_own_epco_activations():
    config = SimpleNamespace(moe_megakernel_backend="mok", offload_modules=["moe_act"])
    validate_epco(config)
    config.offload_modules = ["fused_moe_op"]
    with pytest.raises(ValueError, match="TE backend"):
        validate_epco(config)


@pytest.mark.parametrize("replaced", [False, True])
def test_epco_finalizes_only_its_own_context(monkeypatch, replaced):
    group = object()
    ep = SimpleNamespace(
        is_ep_bootstrapped=lambda: True,
        get_ep_group=lambda: group,
        _BOOTSTRAP_SETTINGS={},
        ep_finalize=Mock(),
    )
    session = backend._EpContext(ep, group, (32, None), ep._BOOTSTRAP_SETTINGS)
    layer = Mock()
    session.layers.add(layer)
    monkeypatch.setattr(backend, "_context", session)
    if replaced:
        ep._BOOTSTRAP_SETTINGS = {}
    backend.finalize_epco()
    backend.finalize_epco()
    layer.invalidate_ep_bootstrap.assert_called_once_with()
    assert ep.ep_finalize.call_count == int(not replaced)
