# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import dataclasses
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import megatron.core.transformer.moe.fused_a2a as fused_a2a
import megatron.core.transformer.moe.token_dispatcher as token_dispatcher
from megatron.core import config, parallel_state
from megatron.core.extensions.transformer_engine import (
    fused_topk_with_score_function_supports_topk_indices,
)
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_submodules,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.moe.fused_a2a import (
    HAVE_HYBRIDEP_DENSE_ROUTING,
    HYBRIDEP_TOKEN_ALIGNMENT,
    reset_hybrid_ep_buffer,
)
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.moe_utils import get_capacity, pad_routing_map
from megatron.core.transformer.moe.token_dispatcher import (
    MoEAlltoAllTokenDispatcher,
    MoEFlexTokenDispatcher,
    _HybridEPManager,
    _NCCLEPManager,
)
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.typed_torch import apply_module
from megatron.core.utils import is_te_min_version
from megatron.training.initialize import _set_random_seed
from tests.unit_tests.test_utilities import (
    Utils,
    is_nccl_ep_available,
    is_nccl_ep_fp8_dispatch_available,
    is_nccl_ep_zero_copy_available,
    is_op_fuser_available,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_HYBRIDEP_DENSE_ROUTING,
    reason="requires CUDA and HybridEP dense routing",
)
def test_hybridep_explicit_capacity_and_dynamic_retry():
    """Overflow, recover dynamically, then use an explicit budget without losing gradients."""
    Utils.initialize_model_parallel(expert_model_parallel_size=4)
    try:
        group = parallel_state.get_expert_model_parallel_group()
        model_config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            num_moe_experts=4,
            expert_model_parallel_size=4,
            moe_router_topk=1,
            moe_router_pre_softmax=True,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            moe_expert_rank_capacity_factor=1.0,
            moe_grouped_gemm=True,
            moe_use_grouped_tensor=True,
            bf16=True,
            params_dtype=torch.bfloat16,
        )
        manager = _HybridEPManager(group, 1, 4, model_config)
        tokens = 256  # Explicit budgets must satisfy grouped-tensor alignment.
        ids = torch.zeros((tokens, 1), device="cuda", dtype=torch.int64)
        probs = torch.zeros((tokens, 4), device="cuda", dtype=torch.float32)
        probs[:, 0] = 1
        # All ranks route to expert 0: a factor of 1 cannot hold the aggregate load.
        for factor, capacity, overflow in (
            (1.0, None, True),
            (None, None, False),  # PagedStashRunner's dropless retry.
            (1.0, None, True),  # Restore the ordinary configured budget.
            (None, tokens, True),  # Explicit budgets must also report overflow.
            (None, tokens * group.size(), False),
            (None, None, False),  # An explicit budget must not leak into the next dispatch.
        ):
            manager.moe_expert_rank_capacity_factor = factor
            manager.over_budget.zero_()
            manager.setup_metadata(ids, probs)
            hidden = torch.full(
                (tokens, 128),
                group.rank() + 1,
                device="cuda",
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            dispatched = manager.dispatch(hidden, rank_capacity=capacity)
            restored = manager.combine(dispatched)
            any_overflow = manager.over_budget.to(torch.int32)
            torch.distributed.all_reduce(any_overflow, group=group)
            assert bool(any_overflow.item()) == overflow
            if not overflow:
                torch.testing.assert_close(restored, hidden, rtol=0, atol=0)
                restored.backward(torch.ones_like(restored))
                torch.testing.assert_close(hidden.grad, torch.ones_like(hidden), rtol=0, atol=0)
        torch.cuda.synchronize()
    finally:
        reset_hybrid_ep_buffer()
        Utils.destroy_model_parallel()


def _assert_bitwise_equal(actual, expected):
    """Bit-level equality (torch.equal treats -0 and +0 as equal)."""
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    int_dtype = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[actual.dtype]
    mismatch = actual.view(int_dtype) != expected.view(int_dtype)
    assert not mismatch.any(), f"{int(mismatch.sum())} of {mismatch.numel()} elements differ"


class _ZeroGrad(torch.autograd.Function):
    """Identity in the forward; the backward passes an all-zero gradient."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return torch.zeros_like(grad)


def _hybridep_ep1_config(local_combine, hidden_size, num_experts, topk, fused_residual_add=False):
    extra = {}
    if fused_residual_add:
        extra = {"moe_hybridep_ep1_fused_residual_add": True, "hidden_dropout": 0.0}
    return TransformerConfig(
        num_layers=1,
        hidden_size=hidden_size,
        num_attention_heads=64,
        num_moe_experts=num_experts,
        moe_router_topk=topk,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_hybridep_routing_map_mode="indices",
        moe_expert_rank_capacity_factor=1.2,
        moe_grouped_gemm=True,
        moe_use_grouped_tensor=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        moe_hybridep_ep1_local_combine=local_combine,
        **extra,
    )


def test_hybridep_ep1_local_combine_config_validation():
    with pytest.raises(ValueError, match="moe_hybridep_ep1_local_combine"):
        TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            num_moe_experts=4,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="deepep",
            moe_hybridep_ep1_local_combine=True,
        )


def test_hybridep_dispatch_outputs_unchanged_without_local_combine(monkeypatch):
    """Without local_combine, HybridEPDispatch keeps its five outputs and does not build a
    row_id_map, so code that wraps the autograd function sees the same interface."""

    group = object()

    class FakeHybridEPBuffer:
        # Matches the dispatch group, so forward reuses this buffer instead of building one.
        def __init__(self):
            self.group = group

        def dispatch_with_permute(self, **kwargs):
            return (
                kwargs["hidden"],
                kwargs["probs"],
                None,
                torch.ones(2, dtype=torch.int32),
                ("h",),
            )

    monkeypatch.setattr(fused_a2a, "_hybrid_ep_buffer", FakeHybridEPBuffer())
    monkeypatch.setattr(fused_a2a, "HAVE_HYBRIDEP_DENSE_ROUTING", True)
    ctx = SimpleNamespace()
    hidden, probs = torch.randn(2, 4), torch.randn(2, 4)
    topk_idx = torch.tensor([[0, 1], [2, 3]], dtype=torch.int16)
    outputs = fused_a2a.HybridEPDispatch.forward(
        ctx, hidden, None, probs, group, 2, topk_idx=topk_idx, num_of_experts=4
    )
    assert len(outputs) == 5
    assert ctx.row_id_map is None


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not fused_a2a.HAVE_HYBRIDEP
    or not HAVE_HYBRIDEP_DENSE_ROUTING
    or not fused_a2a.HAVE_TE_MOE_UNPERMUTE,
    reason="requires CUDA, HybridEP dense routing and TE's moe_unpermute",
)
def test_hybridep_ep1_local_combine_bitwise(monkeypatch):
    """EP=1: the local combine (TE unpermute in HybridEP's order) is bitwise equal to HybridEP's
    combine, in the MoE combine and in the dispatch backward (token and probability gradients),
    and HybridEP's combine kernel is not launched. Shapes as in gpt-oss-20b: hidden 2880, 32 local
    experts, top-4, capacity-padded permuted buffer with 256-row expert alignment."""
    Utils.initialize_model_parallel(expert_model_parallel_size=1)
    try:
        group = parallel_state.get_expert_tensor_and_model_parallel_group()
        assert group.size() == 1
        num_tokens, hidden_size, num_experts, topk = 4096, 2880, 32, 4
        gen = torch.Generator(device="cuda").manual_seed(1234)

        def wide_range(shape, dtype):
            # Values over ~2^+-24 so that the fp32 sum of a token's rows depends on the order.
            mantissa = torch.randn(shape, device="cuda", generator=gen)
            exponent = torch.randint(-24, 25, shape, device="cuda", generator=gen)
            return (mantissa * torch.exp2(exponent.float())).to(dtype)

        # Distinct top-4 experts per token; ~5% of the routes dropped, 16 tokens routed nowhere.
        scores = torch.rand(num_tokens, num_experts, device="cuda", generator=gen)
        topk_idx = scores.argsort(dim=-1)[:, :topk]
        dropped = torch.rand(num_tokens, topk, device="cuda", generator=gen) < 0.05
        dropped[:16] = True
        valid = ~dropped
        route_counts = torch.zeros(num_tokens, num_experts, dtype=torch.int32, device="cuda")
        route_counts.scatter_add_(1, topk_idx, valid.to(torch.int32))
        routing_map = route_counts > 0
        probs = torch.rand(num_tokens, num_experts, device="cuda", generator=gen) * routing_map
        tokens = wide_range((num_tokens, hidden_size), torch.bfloat16)
        out_grad = wide_range((num_tokens, hidden_size), torch.bfloat16)

        managers = {}

        def run(local_combine):
            config = _hybridep_ep1_config(local_combine, hidden_size, num_experts, topk)
            manager = _HybridEPManager(group, num_experts, num_experts, config)
            managers[local_combine] = manager
            assert manager.local_combine == local_combine
            hidden = tokens.clone().requires_grad_()
            token_probs = probs.clone().requires_grad_()
            manager.setup_metadata(routing_map, token_probs)
            dispatched = manager.dispatch(hidden)
            dispatched, permuted_probs = manager.get_permuted_hidden_states_by_experts(dispatched)
            # Expert stand-in: scale every permuted row by its probability and a power of two.
            row_scale = torch.exp2(
                torch.randint(
                    -24, 25, (dispatched.size(0), 1), device="cuda", generator=gen.manual_seed(7)
                ).float()
            )
            expert_out = (dispatched.float() * row_scale * permuted_probs.unsqueeze(-1)).to(
                torch.bfloat16
            )
            combined = manager.combine(expert_out)
            combined.backward(out_grad)
            torch.cuda.synchronize()
            return combined.detach(), hidden.grad, token_probs.grad

        ref = run(local_combine=False)

        hybrid_ep_combines = []
        buffer = fused_a2a._hybrid_ep_buffer
        hybrid_ep_combine_with_unpermute = buffer.combine_with_unpermute

        def counting_combine_with_unpermute(**kwargs):
            hybrid_ep_combines.append(kwargs)
            return hybrid_ep_combine_with_unpermute(**kwargs)

        monkeypatch.setattr(buffer, "combine_with_unpermute", counting_combine_with_unpermute)
        local = run(local_combine=True)
        assert not hybrid_ep_combines, "the local combine must not call HybridEP's combine"
        for actual, expected in zip(local, ref):
            _assert_bitwise_equal(actual, expected)

        # Kernel level, with special values: -0, bf16/fp32 subnormals and order-sensitive rows.
        manager = managers[True]
        manager.setup_metadata(routing_map, probs)
        manager.dispatch(tokens)
        handle, row_id_map = manager.handle, manager.local_combine_row_id_map
        num_permuted = manager.num_permuted_tokens
        # Source row of every (token, local expert), -1 if not routed.
        dense_rows = handle[0][:num_tokens, 0].long()
        sources = handle[6][dense_rows.clamp(min=0)].long()
        sources[dense_rows < 0] = -1
        # The map lists each token's routed rows and their experts in ascending expert order.
        num_routed = (sources >= 0).sum(dim=-1)
        assert torch.equal(row_id_map[:, 2 * num_experts].long(), num_routed)
        expert_order = (sources < 0).to(torch.uint8).sort(dim=-1, stable=True).indices
        listed = torch.arange(num_experts, device="cuda") < num_routed.unsqueeze(-1)
        assert torch.equal(
            row_id_map[:, :num_experts].long()[listed], sources.gather(-1, expert_order)[listed]
        )
        assert torch.equal(
            row_id_map[:, num_experts : 2 * num_experts].long()[listed], expert_order[listed]
        )
        rows = wide_range((num_permuted, hidden_size), torch.bfloat16)
        rows[::7] = -0.0
        rows[1::11, ::3] = 2.0**-130
        rows[2::13, 1::5] = -(2.0**-133)
        # Tokens whose rows in ascending expert order are 1, 2^-24, 2^-24, -1: in that order the
        # fp32 sum is 0, in the reverse order it is 2^-23.
        full = ((sources >= 0).sum(dim=-1) == topk).nonzero().squeeze(-1)[:64]
        ascending_experts = (sources[full] < 0).to(torch.uint8).sort(dim=-1, stable=True).indices
        ordered_sources = sources[full].gather(-1, ascending_experts[:, :topk])
        for k, value in enumerate((1.0, 2.0**-24, 2.0**-24, -1.0)):
            rows[ordered_sources[:, k]] = value
        permuted_probs = torch.rand(num_permuted, device="cuda", generator=gen)
        permuted_probs[::5] = -0.0
        permuted_probs[1::9] = 2.0**-140
        expected = hybrid_ep_combine_with_unpermute(
            hidden=rows, probs=permuted_probs, handle=handle, pad_multiple=manager.pad_multiple
        )
        actual = fused_a2a.hybrid_ep_local_combine(rows, permuted_probs, handle, row_id_map)
        _assert_bitwise_equal(actual[0], expected[0])
        _assert_bitwise_equal(actual[1], expected[1])

        # HybridEP's semantics, independently: per token, fp32 sum from +0 of its routed rows in
        # ascending expert order, and each routed probability plus +0. The descending order (TE's
        # own row_id_map order) differs, so these inputs do test the order.
        ascending = torch.zeros(num_tokens, hidden_size, device="cuda")
        descending = torch.zeros(num_tokens, hidden_size, device="cuda")
        for expert in range(num_experts):
            for acc, e in ((ascending, expert), (descending, num_experts - 1 - expert)):
                routed = (sources[:, e] >= 0).unsqueeze(-1)
                acc += torch.where(routed, rows[sources[:, e].clamp(min=0)].float(), 0.0)
        _assert_bitwise_equal(ascending.to(torch.bfloat16), expected[0])
        assert not torch.equal(
            descending.to(torch.bfloat16).view(torch.int16), expected[0].view(torch.int16)
        )
        routed_probs = torch.where(sources >= 0, permuted_probs[sources.clamp(min=0)] + 0.0, 0.0)
        _assert_bitwise_equal(routed_probs, expected[1])
        manager.combine(rows)  # release the handle
    finally:
        reset_hybrid_ep_buffer()
        Utils.destroy_model_parallel()


def test_hybridep_ep1_fused_residual_add_config_validation():
    base = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        hidden_dropout=0.0,
    )
    assert TransformerConfig(**base).moe_hybridep_ep1_fused_residual_add is False
    with pytest.raises(ValueError, match="requires moe_hybridep_ep1_local_combine"):
        TransformerConfig(**base, moe_hybridep_ep1_fused_residual_add=True)
    flags = dict(moe_hybridep_ep1_local_combine=True, moe_hybridep_ep1_fused_residual_add=True)
    assert TransformerConfig(**base, **flags).moe_hybridep_ep1_fused_residual_add
    for override, match in (
        ({"hidden_dropout": 0.1}, "hidden_dropout"),
        ({"fp32_residual_connection": True}, "fp32_residual_connection"),
        ({"moe_shared_expert_intermediate_size": 128}, "shared experts"),
    ):
        with pytest.raises(ValueError, match=match):
            TransformerConfig(**{**base, **override}, **flags)


def test_hybridep_ep1_quantized_dispatch_config_validation():
    """The quantized dispatch needs the TE fused grouped MLP under the MXFP8 recipe with a static
    budget, and refuses per-module precision overrides (quant_recipe): an override can run the
    experts under another recipe than the MXFP8 autocast the dispatch quantizes for."""
    from megatron.core.quantization.quant_config import RecipeConfig

    base = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_expert_rank_capacity_factor=4.0,
        moe_grouped_gemm=True,
        use_transformer_engine_op_fuser=True,
        fp8="e4m3",
        fp8_recipe="mxfp8",
        bf16=True,
        params_dtype=torch.bfloat16,
        moe_hybridep_ep1_quantized_dispatch=True,
    )
    assert TransformerConfig(**base).moe_hybridep_ep1_quantized_dispatch
    for override, match in (
        ({"moe_flex_dispatcher_backend": "deepep"}, "'hybridep' flex dispatcher"),
        ({"use_transformer_engine_op_fuser": False}, "use_transformer_engine_op_fuser"),
        ({"fp8_recipe": "tensorwise"}, "MXFP8 recipe"),
        ({"moe_expert_rank_capacity_factor": None}, "static dispatch budget"),
        ({"quant_recipe": RecipeConfig(matchers=[], config_dict={})}, "quant_recipe"),
    ):
        with pytest.raises(ValueError, match=match):
            TransformerConfig(**{**base, **override})


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not fused_a2a.HAVE_HYBRIDEP
    or not HAVE_HYBRIDEP_DENSE_ROUTING
    or not fused_a2a.HAVE_TE_MOE_UNPERMUTE_RESIDUAL,
    reason="requires CUDA, HybridEP dense routing and TE's moe_unpermute with a residual",
)
@pytest.mark.parametrize(
    "num_tokens", [4096, 4000], ids=["aligned", "unaligned"]
)  # 4000: HybridEP's token slots (a multiple of 64) exceed the valid tokens
def test_hybridep_ep1_fused_residual_add_bitwise(monkeypatch, num_tokens):
    """moe_hybridep_ep1_fused_residual_add: the EP=1 local combine that also adds the residual
    (one TE unpermute kernel) is bitwise equal to the combine followed by a separate add, with the
    local combine and with HybridEP's combine kernel: combine output, token, probability and
    residual gradients. The combined rows are rounded to bf16 before the add (the inputs make
    a single rounding differ). Shapes as in gpt-oss-20b: hidden 2880, 32 local experts, top-4."""
    Utils.initialize_model_parallel(expert_model_parallel_size=1)
    try:
        group = parallel_state.get_expert_tensor_and_model_parallel_group()
        assert group.size() == 1
        hidden_size, num_experts, topk = 2880, 32, 4
        gen = torch.Generator(device="cuda").manual_seed(4321)

        def wide_range(shape, dtype):
            mantissa = torch.randn(shape, device="cuda", generator=gen)
            exponent = torch.randint(-24, 25, shape, device="cuda", generator=gen)
            return (mantissa * torch.exp2(exponent.float())).to(dtype)

        scores = torch.rand(num_tokens, num_experts, device="cuda", generator=gen)
        topk_idx = scores.argsort(dim=-1)[:, :topk]
        dropped = torch.rand(num_tokens, topk, device="cuda", generator=gen) < 0.05
        dropped[:16] = True  # tokens routed nowhere
        route_counts = torch.zeros(num_tokens, num_experts, dtype=torch.int32, device="cuda")
        route_counts.scatter_add_(1, topk_idx, (~dropped).to(torch.int32))
        routing_map = route_counts > 0
        probs = torch.rand(num_tokens, num_experts, device="cuda", generator=gen) * routing_map
        tokens = wide_range((num_tokens, hidden_size), torch.bfloat16)
        residual0 = wide_range((num_tokens, hidden_size), torch.bfloat16)
        residual0[::5] = -0.0  # incl. tokens routed nowhere: -0 + (+0) = +0
        residual0[3::17, ::7] = 2.0**-130
        out_grad = wide_range((num_tokens, hidden_size), torch.bfloat16)

        residual_unpermutes = []
        te_unpermute = fused_a2a.te_moe_unpermute

        def counting_unpermute(*args, **kwargs):
            if kwargs.get("residual") is not None:
                residual_unpermutes.append(1)
            return te_unpermute(*args, **kwargs)

        monkeypatch.setattr(fused_a2a, "te_moe_unpermute", counting_unpermute)
        managers = {}

        def run(local_combine, fused):
            config = _hybridep_ep1_config(
                local_combine, hidden_size, num_experts, topk, fused_residual_add=fused
            )
            manager = _HybridEPManager(group, num_experts, num_experts, config)
            managers[(local_combine, fused)] = manager
            assert manager.supports_fused_residual_add() == fused
            hidden = tokens.clone().requires_grad_()
            token_probs = probs.clone().requires_grad_()
            residual = residual0.clone().requires_grad_()
            manager.setup_metadata(routing_map, token_probs)
            dispatched = manager.dispatch(hidden)
            dispatched, permuted_probs = manager.get_permuted_hidden_states_by_experts(dispatched)
            row_scale = torch.exp2(
                torch.randint(
                    -24, 25, (dispatched.size(0), 1), device="cuda", generator=gen.manual_seed(7)
                ).float()
            )
            expert_out = (dispatched.float() * row_scale * permuted_probs.unsqueeze(-1)).to(
                torch.bfloat16
            )
            if fused:
                out = manager.combine(expert_out, residual=residual)
            else:
                out = residual + manager.combine(expert_out)
            out.backward(out_grad)
            torch.cuda.synchronize()
            return out.detach(), hidden.grad, token_probs.grad, residual.grad

        hybridep_ref = run(local_combine=False, fused=False)
        local_ref = run(local_combine=True, fused=False)
        assert not residual_unpermutes
        fused = run(local_combine=True, fused=True)
        assert len(residual_unpermutes) == 1, "the residual must be added in the combine kernel"
        names = ("output", "token grad", "probs grad", "residual grad")
        for name, actual, local, hybridep in zip(names, fused, local_ref, hybridep_ref):
            assert actual is not None, name
            _assert_bitwise_equal(actual, local)
            _assert_bitwise_equal(actual, hybridep)
        _assert_bitwise_equal(fused[3], out_grad)

        # A manager without the flag rejects a residual instead of ignoring it.
        with pytest.raises(RuntimeError, match="cannot add a residual"):
            managers[(True, False)].combine(tokens, residual=residual0)

        # Kernel level: residual + combine, and the first rounding matters for these inputs.
        manager = managers[(True, True)]
        manager.setup_metadata(routing_map, probs)
        manager.dispatch(tokens)
        handle, row_id_map = manager.handle, manager.local_combine_row_id_map
        rows = wide_range((manager.num_permuted_tokens, hidden_size), torch.bfloat16)
        combined, _ = fused_a2a.hybrid_ep_local_combine(rows, None, handle, row_id_map)
        with_residual, _ = fused_a2a.hybrid_ep_local_combine(
            rows, None, handle, row_id_map, residual=residual0
        )
        _assert_bitwise_equal(with_residual, residual0 + combined)
        dense_rows = handle[0][:num_tokens, 0].long()
        sources = handle[6][dense_rows.clamp(min=0)].long()
        sources[dense_rows < 0] = -1
        row_sum = torch.zeros(num_tokens, hidden_size, device="cuda")
        for expert in range(num_experts):
            routed = (sources[:, expert] >= 0).unsqueeze(-1)
            row_sum += torch.where(routed, rows[sources[:, expert].clamp(min=0)].float(), 0.0)
        single_rounding = (row_sum + residual0.float()).to(torch.bfloat16)
        assert (single_rounding.view(torch.int16) != with_residual.view(torch.int16)).any()
        # Nothing dispatched: residual + 0.
        empty, _ = fused_a2a.hybrid_ep_local_combine(
            rows[:0], None, handle, row_id_map, residual=residual0
        )
        _assert_bitwise_equal(empty, residual0 + torch.zeros_like(residual0))
        manager.combine(rows)  # release the handle
    finally:
        reset_hybrid_ep_buffer()
        Utils.destroy_model_parallel()


def test_pad_routing_map_does_not_modify_input():
    routing_map = torch.tensor(
        [[True, False], [False, True], [False, False], [False, False]], dtype=torch.bool
    )
    original = routing_map.clone()
    original_version = routing_map._version

    padded = pad_routing_map(routing_map, pad_multiple=2)

    assert torch.equal(routing_map, original)
    assert routing_map._version == original_version
    assert torch.equal(padded.sum(dim=0), torch.tensor([2, 2]))


def token_permutation(token_dispatcher, hidden_states, probs, indices):
    hidden_states, probs = token_dispatcher.dispatch_preprocess(hidden_states, indices, probs)
    hidden_states, probs = token_dispatcher.token_dispatch(hidden_states, probs)
    hidden_states, tokens_per_expert, permuted_probs = token_dispatcher.dispatch_postprocess(
        hidden_states, probs
    )
    return hidden_states, tokens_per_expert, permuted_probs


def token_unpermutation(token_dispatcher, hidden_states):
    hidden_states = token_dispatcher.combine_preprocess(hidden_states)
    hidden_states = token_dispatcher.token_combine(hidden_states)
    hidden_states = token_dispatcher.combine_postprocess(hidden_states)
    return hidden_states, None


class MoEModelTestContainer:
    def __init__(
        self,
        tp_size,
        ep_size,
        pp_size,
        cp_size=1,
        moe_tp_size=None,
        data_parallel_random_init=False,
        num_moe_experts=8,
        moe_router_topk=2,
        moe_router_load_balancing_type="aux_loss",
        moe_token_dispatcher_type="alltoall",
        moe_expert_capacity_factor=None,
        moe_pad_expert_input_to_capacity=False,
        moe_aux_loss_coeff=0.1,
        test_dtype=torch.float32,
        **kwargs,
    ):
        self.num_local_experts = num_moe_experts // ep_size
        self.test_dtype = test_dtype
        if moe_tp_size is None:
            moe_tp_size = tp_size
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=pp_size,
            expert_model_parallel_size=ep_size,
            context_parallel_size=cp_size,
            expert_tensor_parallel_size=moe_tp_size,
        )
        _set_random_seed(seed_=123, data_parallel_random_init=data_parallel_random_init)
        local_expert_indices_offset = (
            parallel_state.get_expert_model_parallel_rank() * self.num_local_experts
        )
        self.local_expert_indices = [
            local_expert_indices_offset + i for i in range(self.num_local_experts)
        ]
        self.config = TransformerConfig(
            tensor_model_parallel_size=tp_size,
            expert_model_parallel_size=ep_size,
            pipeline_model_parallel_size=pp_size,
            context_parallel_size=cp_size,
            expert_tensor_parallel_size=moe_tp_size,
            moe_router_topk=moe_router_topk,
            num_moe_experts=num_moe_experts,
            moe_router_load_balancing_type=moe_router_load_balancing_type,
            moe_token_dispatcher_type=moe_token_dispatcher_type,
            moe_expert_capacity_factor=moe_expert_capacity_factor,
            moe_pad_expert_input_to_capacity=moe_pad_expert_input_to_capacity,
            moe_aux_loss_coeff=moe_aux_loss_coeff,
            num_layers=1,
            moe_router_dtype="fp32",
            moe_grouped_gemm=kwargs.get("moe_grouped_gemm", False),
            hidden_size=kwargs.get("hidden_size", 16),
            num_attention_heads=kwargs.get("num_attention_heads", 8),
            use_cpu_initialization=kwargs.get("use_cpu_initialization", True),
            sequence_parallel=tp_size > 1,
            add_bias_linear=kwargs.get("add_bias_linear", False),
            moe_permute_fusion=kwargs.get("moe_permute_fusion", False),
            moe_router_fusion=kwargs.get("moe_router_fusion", False),
            moe_flex_dispatcher_backend=kwargs.get("moe_flex_dispatcher_backend", None),
            moe_hybridep_routing_map_mode=kwargs.get("moe_hybridep_routing_map_mode", "bool"),
            moe_expert_rank_capacity_factor=kwargs.get("moe_expert_rank_capacity_factor", None),
            moe_ncclep_zero_copy=kwargs.get("moe_ncclep_zero_copy", False),
            moe_dispatch_fwd_dtype=kwargs.get("moe_dispatch_fwd_dtype", 'bf16'),
            moe_combine_bwd_dtype=kwargs.get("moe_combine_bwd_dtype", 'bf16'),
            moe_hybridep_ep1_quantized_dispatch=kwargs.get(
                "moe_hybridep_ep1_quantized_dispatch", False
            ),
            use_transformer_engine_op_fuser=kwargs.get("use_transformer_engine_op_fuser", False),
            gated_linear_unit=kwargs.get("gated_linear_unit", False),
            activation_func=kwargs.get("activation_func", F.gelu),
            fp8=kwargs.get("fp8", None),
            fp8_recipe=kwargs.get("fp8_recipe", "delayed"),
            calculate_per_token_loss=kwargs.get("calculate_per_token_loss", False),
            max_seq_length_per_sample=kwargs.get("max_seq_length_per_sample", None),
        )

        # init moe layer
        self.moe_layer = self.new_moe_layer()

    def new_moe_layer(self, **kargs):
        new_config = dataclasses.replace(self.config, **kargs)
        if new_config.use_transformer_engine_op_fuser:
            # op-fuser needs the TE grouped-MLP experts (they accept output_buffer/grad_input_buffer
            # for the ncclEP zero-copy path); the local spec yields SequentialMLP, which does not.
            mlp_spec = get_gpt_layer_with_transformer_engine_spec(
                num_experts=new_config.num_moe_experts, moe_grouped_gemm=new_config.moe_grouped_gemm
            ).submodules.mlp
        else:
            mlp_spec = get_gpt_layer_local_submodules(
                num_experts=self.config.num_moe_experts,
                moe_grouped_gemm=self.config.moe_grouped_gemm,
            ).mlp
        submodules = get_submodules(mlp_spec)
        assert isinstance(submodules, MoESubmodules)
        moe_layer = MoELayer(new_config, submodules).cuda().to(dtype=self.test_dtype)
        moe_layer.set_layer_number(0)
        return moe_layer

    def __del__(self):
        torch.distributed.barrier()
        torch.cuda.synchronize()
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    def dispatcher_dropless_test(self):
        moe_layer = self.moe_layer
        bs = 32
        seql = 8
        # TODO: Find why setting manual seed can cause the test to fail
        # Manual seed to differentiate input data for each rank
        # rank = torch.distributed.get_rank()
        # torch.manual_seed(1000 + rank)
        hidden_states = torch.randn((bs, seql, moe_layer.config.hidden_size), dtype=self.test_dtype)
        hidden_states = hidden_states.cuda()
        # Permute and then unpermute data are supposed to restore original data
        ans = hidden_states
        hidden_states.requires_grad = True
        probs, indices = apply_module(moe_layer.router)(hidden_states)
        probs = torch.ones_like(probs) / moe_layer.router.topk

        permuted_local_hidden_states, tokens_per_expert, permuted_probs = token_permutation(
            moe_layer.token_dispatcher, hidden_states, probs, indices
        )

        permuted_local_hidden_states = permuted_local_hidden_states * permuted_probs.unsqueeze(-1)
        permuted_local_hidden_states = permuted_local_hidden_states.to(dtype=self.test_dtype)

        restored_hidden_states, restored_bias = token_unpermutation(
            moe_layer.token_dispatcher, permuted_local_hidden_states
        )

        # reduce across TP rank equals to multiply data by a scale of ETP
        scale = moe_layer.config.expert_tensor_parallel_size
        restored_hidden_states = restored_hidden_states / scale

        torch.testing.assert_close(
            restored_hidden_states, ans
        ), "Restored hidden states do not match original hidden states"

        # check if the grad of the hidden states is same as the hidden states
        torch.autograd.backward(restored_hidden_states, hidden_states)
        torch.testing.assert_close(
            hidden_states.grad, ans
        ), "Restored hidden states do not match original hidden states"

    @pytest.mark.internal
    def dispatcher_thd_uneven_tokens_test(self, seq_length):
        """Packed (THD) input: per-rank token counts differ and change between dispatches. The
        dispatcher sizes its buffers once from seq_length and must round-trip every count under
        it, and reject a count above it."""
        moe_layer = self.moe_layer
        dispatcher = moe_layer.token_dispatcher
        rank = torch.distributed.get_rank()
        packed_seq_params = PackedSeqParams(qkv_format="thd")

        def round_trip(num_tokens):
            hidden_states = torch.randn(
                (num_tokens, 1, moe_layer.config.hidden_size), dtype=self.test_dtype, device="cuda"
            )
            hidden_states.requires_grad = True
            probs, indices = apply_module(moe_layer.router)(hidden_states)
            probs = torch.ones_like(probs) / moe_layer.router.topk
            permuted, permuted_probs = dispatcher.dispatch_preprocess(
                hidden_states, indices, probs, packed_seq_params=packed_seq_params
            )
            permuted, permuted_probs = dispatcher.token_dispatch(permuted, permuted_probs)
            permuted, _, permuted_probs = dispatcher.dispatch_postprocess(permuted, permuted_probs)
            permuted = (permuted * permuted_probs.unsqueeze(-1)).to(dtype=self.test_dtype)
            restored, _ = token_unpermutation(dispatcher, permuted)
            torch.testing.assert_close(restored, hidden_states)
            torch.autograd.backward(restored, hidden_states)
            torch.testing.assert_close(hidden_states.grad, hidden_states)

        round_trip(64 + 16 * rank)
        round_trip(seq_length - 8 * rank)
        bound = dispatcher._comm_manager._max_tokens_per_rank
        assert bound == seq_length, f"bound {bound} should come from seq_length {seq_length}"
        with pytest.raises(RuntimeError, match="sized for"):
            round_trip(bound + 64)

    @pytest.mark.internal
    def dispatcher_thd_parity_vs_alltoall_test(self, rtol, atol):
        """Full MoE-layer fwd+bwd on packed (THD) input with a padding mask and a different token
        count per rank: ncclep against the alltoall dispatcher with identical weights. ncclep
        routes the padded rows to -1 and never ships them, so the reference is alltoall run on
        the valid rows alone (the alltoall dispatcher has no padding handling of its own). The
        valid rows' outputs and input grads and every parameter grad must agree within
        tolerance; ncclep's padded rows must come out exactly zero."""
        rank = torch.distributed.get_rank()
        torch.manual_seed(1000 + rank)
        num_tokens = 64 + 16 * rank
        hidden_size = self.config.hidden_size
        x = torch.randn((num_tokens, 1, hidden_size), dtype=self.test_dtype, device="cuda")
        padding_mask = torch.zeros((1, num_tokens), dtype=torch.bool, device="cuda")
        padding_mask[0, num_tokens - 4 - rank :] = True
        padding_rows = padding_mask[0]
        valid_rows = ~padding_rows
        packed_seq_params = PackedSeqParams(qkv_format="thd")

        def run(layer, inputs, **forward_kwargs):
            inp = inputs.clone().detach().requires_grad_(True)
            out, _ = layer(inp, **forward_kwargs)
            out.sum().backward()
            param_grads = {
                name: p.grad.detach().clone()
                for name, p in layer.named_parameters()
                if p.grad is not None
            }
            return out.detach(), inp.grad.detach(), param_grads

        ref_layer = self.new_moe_layer(
            moe_token_dispatcher_type="alltoall", moe_flex_dispatcher_backend=None
        )
        out_ref, grad_ref, param_grads_ref = run(ref_layer, x[valid_rows])
        ncclep_layer = self.moe_layer
        ncclep_layer.load_state_dict(ref_layer.state_dict())
        # NCCL EP reads NCCL_EP_HT_EM_PULL_PUSH when its process-wide group is created, and
        # earlier tests may already have created it: rebuild under this test's environment,
        # and again afterwards so later tests do not inherit the mode.
        from megatron.core.transformer.moe.token_dispatcher import nccl_ep_release_context

        nccl_ep_release_context()
        try:
            out, grad, param_grads = run(
                ncclep_layer, x, padding_mask=padding_mask, packed_seq_params=packed_seq_params
            )
        finally:
            nccl_ep_release_context()

        assert ncclep_layer.token_dispatcher._comm_manager._is_thd
        assert not torch.isnan(out).any() and not torch.isnan(grad).any()
        assert torch.equal(out[padding_rows], torch.zeros_like(out[padding_rows]))
        assert torch.equal(grad[padding_rows], torch.zeros_like(grad[padding_rows]))
        out, grad = out[valid_rows], grad[valid_rows]

        def report(name, actual, expected):
            diff = (actual.float() - expected.float()).abs()
            rel = diff / expected.float().abs().clamp_min(1e-6)
            if rank == 0:
                print(
                    f"[thd parity {self.test_dtype}] {name}: max_abs={diff.max().item():.3e} "
                    f"max_rel={rel.max().item():.3e} ref_absmax={expected.abs().max().item():.3e}"
                )
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, msg=name)

        report("output", out, out_ref)
        report("input_grad", grad, grad_ref)
        assert param_grads.keys() == param_grads_ref.keys()
        for name in sorted(param_grads):
            report(f"grad[{name}]", param_grads[name], param_grads_ref[name])

    @pytest.mark.internal
    def moe_layer_variant_parity_test(self, variant="zero_copy"):
        """Full MoE-layer fwd+bwd, reference vs IO-variant (identical weights), asserting parity.

        variant="zero_copy": ncclEP zero-copy OFF then ON. Runs the real op-fuser experts so
        fc2-out/fc1-dgrad are written straight into the symm combine/dispatch buffers (verified
        via is_symm_backed) -- the pure permute/unpermute harness cannot exercise this path.
        variant="mxfp8_wire": bf16 wire then MXFP8 dispatch-fwd/combine-bwd wire. The recv
        payload is an opaque carrier the op-fuser grouped GEMM rebuilds, so the tolerance is
        quantization-sized, not exactness-sized."""
        from megatron.core.transformer.moe.fused_a2a import nccl_ep_finalize
        from megatron.core.transformer.moe.token_dispatcher import _NCCLEPManager

        torch.manual_seed(42)
        x = torch.randn((32, 8, self.config.hidden_size), dtype=self.test_dtype).cuda()

        def run(layer):
            inp = x.clone().detach().requires_grad_(True)
            out, _ = layer(inp)  # full fwd: dispatch -> op-fuser experts -> combine
            out.sum().backward()  # bwd: dispatch-bwd reads the symm grad buffer
            return out.detach(), inp.grad.detach()

        def reset_ep():
            # zero_copy mode is fixed at ep_bootstrap (process-global); finalize + drop the shared
            # symm classvars so the next layer re-bootstraps in the other mode.
            nccl_ep_finalize()
            _NCCLEPManager._zc_fwd_token_buf = None
            _NCCLEPManager._zc_bwd_token_buf = None
            _NCCLEPManager._zc_recv_topk_weights_buf = None

        if variant == "zero_copy":
            variant_overrides = dict(moe_ncclep_zero_copy=True)
            rtol = atol = 1e-2
        else:
            assert variant == "mxfp8_wire", f"unknown variant {variant!r}"
            variant_overrides = dict(moe_dispatch_fwd_dtype='mxfp8', moe_combine_bwd_dtype='mxfp8')
            rtol = atol = 2e-1

        ref_layer = self.new_moe_layer()
        out_ref, grad_ref = run(ref_layer)

        reset_ep()
        var_layer = self.new_moe_layer(**variant_overrides)
        var_layer.load_state_dict(ref_layer.state_dict())  # identical weights
        out_var, grad_var = run(var_layer)

        if variant == "zero_copy":
            from transformer_engine.pytorch.ep import is_symm_backed

            # the combine forward buffer must be an allocated, registered symm window
            # (zero-copy engaged)
            fwd_buf = _NCCLEPManager._zc_fwd_token_buf
            assert fwd_buf is not None, "zero-copy forward symm buffer was not allocated"
            assert is_symm_backed(fwd_buf), "zero-copy forward buffer is not symm-mem-backed"
        else:
            # the quant recipes must have reached the dispatch manager (config -> manager wiring);
            # manager -> EpBuffer wiring hard-fails inside fused_dispatch when TE lacks support.
            manager = var_layer.token_dispatcher._comm_manager
            assert manager.dispatch_fwd_quant_recipe is not None
            assert manager.combine_bwd_quant_recipe is not None
        reset_ep()

        assert not torch.isnan(out_var).any() and not torch.isnan(grad_var).any()
        torch.testing.assert_close(out_var, out_ref, rtol=rtol, atol=atol)
        torch.testing.assert_close(grad_var, grad_ref, rtol=rtol, atol=atol)

    @staticmethod
    def _zero_routing_prob_grads(layer):
        """Make the gradient that reaches the routing probabilities of ``layer`` exactly zero.

        TE's fused grouped MLP accumulates the activation-scale gradient (dprob) with atomics in
        this configuration (op fuser, MXFP8, gated SiLU): even the flag-off reference does not
        replay its input and router gradients bitwise (two or three distinct results over eight
        identical runs on VR200), and TE refuses deterministic mode here. With dprob replaced by
        zeros, every compared tensor is deterministic: the output, the input gradient and every
        parameter gradient, the router's included (it keeps its aux-loss gradient).
        """
        route = layer.route

        def route_zero_prob_grads(*args, **kwargs):
            probs, routing_map = route(*args, **kwargs)
            return _ZeroGrad.apply(probs), routing_map

        layer.route = route_zero_prob_grads
        return layer

    def hybridep_ep1_quantized_dispatch_parity_test(self, local_combine=False):
        """Full MoE-layer fwd+bwd (and a no-grad forward) under MXFP8, HybridEP dispatch vs the EP=1
        quantized dispatch (moe_hybridep_ep1_quantized_dispatch) with identical weights: bitwise
        equal outputs, input grad and parameter grads, and the quantized path must have engaged.
        With local_combine the variant also enables moe_hybridep_ep1_local_combine (the MoE
        combine and the dispatch backward then run locally with TE; HybridEP's combine kernel
        must not run), while the reference keeps both flags off. Both layers get a zero
        gradient at the routing probabilities (see _zero_routing_prob_grads)."""
        torch.manual_seed(42)
        x = torch.randn((32, 8, self.config.hidden_size), dtype=self.test_dtype).cuda()
        x[..., ::97] *= 100.0
        out_grad = torch.randn_like(x)

        def run(layer):
            inp = x.clone().detach().requires_grad_(True)
            with get_fp8_context(layer.config):
                out, _ = layer(inp)
            out.backward(out_grad)
            grads = {
                name: (param.main_grad if hasattr(param, "main_grad") else param.grad).clone()
                for name, param in layer.named_parameters()
            }
            return out.detach(), inp.grad.detach(), grads

        ref_layer = self._zero_routing_prob_grads(self.new_moe_layer())
        out_ref, grad_ref, param_grads_ref = run(ref_layer)

        var_layer = self.new_moe_layer(
            moe_hybridep_ep1_quantized_dispatch=True, moe_hybridep_ep1_local_combine=local_combine
        )
        var_layer.load_state_dict(ref_layer.state_dict())
        self._zero_routing_prob_grads(var_layer)
        assert var_layer.token_dispatcher._comm_manager.local_combine == local_combine
        hybrid_ep_combines = []
        buffer = fused_a2a._hybrid_ep_buffer
        hybrid_ep_combine_with_unpermute = buffer.combine_with_unpermute

        def counting_combine_with_unpermute(**kwargs):
            hybrid_ep_combines.append(kwargs)
            return hybrid_ep_combine_with_unpermute(**kwargs)

        calls = []
        quantized_dispatch = token_dispatcher.hybrid_ep_local_quantized_dispatch

        def counted(*args, **kwargs):
            calls.append(1)
            return quantized_dispatch(*args, **kwargs)

        def run_eval(layer):
            # Inference forward: no grad, so the quantized dispatch skips the columnwise copy.
            with torch.no_grad(), get_fp8_context(layer.config):
                out, _ = layer(x)
            return out

        token_dispatcher.hybrid_ep_local_quantized_dispatch = counted
        buffer.combine_with_unpermute = counting_combine_with_unpermute
        try:
            out_var, grad_var, param_grads_var = run(var_layer)
            num_train_calls = len(calls)
            eval_var = run_eval(var_layer)
        finally:
            token_dispatcher.hybrid_ep_local_quantized_dispatch = quantized_dispatch
            buffer.combine_with_unpermute = hybrid_ep_combine_with_unpermute
        eval_ref = run_eval(ref_layer)

        assert num_train_calls > 0, "the EP=1 quantized dispatch did not engage"
        if local_combine:
            assert not hybrid_ep_combines, "the local combine must not call HybridEP's combine"
        else:
            assert hybrid_ep_combines, "without the local combine HybridEP's combine must run"
        assert len(calls) > num_train_calls, "the EP=1 quantized dispatch did not engage in eval"
        torch.testing.assert_close(eval_var, eval_ref, rtol=0, atol=0)
        torch.testing.assert_close(out_var, out_ref, rtol=0, atol=0)
        torch.testing.assert_close(grad_var, grad_ref, rtol=0, atol=0)
        assert param_grads_var.keys() == param_grads_ref.keys()
        for name, grad in param_grads_ref.items():
            torch.testing.assert_close(param_grads_var[name], grad, rtol=0, atol=0, msg=name)

    def hybridep_ep1_fused_residual_add_parity_test(self, quantized_dispatch=False):
        """Full MoE-layer fwd+bwd (and a no-grad forward) with moe_hybridep_ep1_fused_residual_add:
        layer(x, residual=r) adds r inside the local combine kernel and is bitwise equal to
        r + layer(x) of the same layer without the flag (output, input, residual and parameter
        gradients). A layer that cannot fuse (flag off) adds a given residual separately, with the
        same bits. With quantized_dispatch, both layers also use the EP=1 quantized dispatch.
        Every layer gets a zero gradient at the routing probabilities (see
        _zero_routing_prob_grads)."""
        torch.manual_seed(42)
        x = torch.randn((32, 8, self.config.hidden_size), dtype=self.test_dtype).cuda()
        x[..., ::97] *= 100.0
        residual = torch.randn_like(x) * torch.exp2(torch.randint_like(x, -12, 13))
        residual[::3] = -0.0
        out_grad = torch.randn_like(x)

        def run(layer, pass_residual):
            inp = x.clone().detach().requires_grad_(True)
            res = residual.clone().detach().requires_grad_(True)
            with get_fp8_context(layer.config):
                if pass_residual:
                    out, bias = layer(inp, residual=res)
                else:
                    out, bias = layer(inp)
                    out = res + out
            assert bias is None
            out.backward(out_grad)
            grads = {
                name: (param.main_grad if hasattr(param, "main_grad") else param.grad).clone()
                for name, param in layer.named_parameters()
            }
            return out.detach(), inp.grad.detach(), res.grad.detach(), grads

        def run_eval(layer, pass_residual):
            with torch.no_grad(), get_fp8_context(layer.config):
                if pass_residual:
                    return layer(x, residual=residual)[0]
                return residual + layer(x)[0]

        flags = dict(
            moe_hybridep_ep1_quantized_dispatch=quantized_dispatch,
            moe_hybridep_ep1_local_combine=True,
            hidden_dropout=0.0,
        )
        ref_layer = self.new_moe_layer(**flags)
        var_layer = self.new_moe_layer(**flags, moe_hybridep_ep1_fused_residual_add=True)
        var_layer.load_state_dict(ref_layer.state_dict())
        fallback_layer = self.new_moe_layer(**flags)
        fallback_layer.load_state_dict(ref_layer.state_dict())
        for layer in (ref_layer, var_layer, fallback_layer):
            self._zero_routing_prob_grads(layer)
        assert var_layer.supports_fused_residual_add()
        assert not ref_layer.supports_fused_residual_add()

        residual_unpermutes = []
        te_unpermute = fused_a2a.te_moe_unpermute

        def counting_unpermute(*args, **kwargs):
            if kwargs.get("residual") is not None:
                residual_unpermutes.append(1)
            return te_unpermute(*args, **kwargs)

        fused_a2a.te_moe_unpermute = counting_unpermute
        try:
            ref = run(ref_layer, pass_residual=False)
            assert not residual_unpermutes
            var = run(var_layer, pass_residual=True)
            assert len(residual_unpermutes) == 1, "the residual was not added in the combine"
            fallback = run(fallback_layer, pass_residual=True)
            assert len(residual_unpermutes) == 1, "a layer without the flag must not fuse"
            eval_var = run_eval(var_layer, pass_residual=True)
            assert len(residual_unpermutes) == 2
            eval_ref = run_eval(ref_layer, pass_residual=False)
        finally:
            fused_a2a.te_moe_unpermute = te_unpermute

        torch.testing.assert_close(eval_var, eval_ref, rtol=0, atol=0)
        for other in (var, fallback):
            for actual, expected in zip(other[:3], ref[:3]):
                _assert_bitwise_equal(actual, expected)
            assert other[3].keys() == ref[3].keys()
            for name, grad in ref[3].items():
                torch.testing.assert_close(other[3][name], grad, rtol=0, atol=0, msg=name)

    @pytest.mark.internal
    def dispatcher_capacity_test(self):
        moe_layer = self.moe_layer
        num_tokens = 16
        hidden_states = torch.randn(
            (num_tokens, moe_layer.config.hidden_size), dtype=self.test_dtype
        )
        hidden_states = hidden_states.cuda()
        hidden_states.requires_grad = True
        probs, indices = apply_module(moe_layer.router)(hidden_states)

        # Create the answer.
        prob_mask = probs != 0
        probs = torch.ones_like(probs) * prob_mask / moe_layer.router.topk
        local_probss = probs
        restored_hidden_states_answer = hidden_states * local_probss.sum(dim=1).unsqueeze(1)
        restored_hidden_states_answer = restored_hidden_states_answer.to(dtype=self.test_dtype)

        permuted_local_hidden_states, tokens_per_expert, permuted_probs = token_permutation(
            moe_layer.token_dispatcher, hidden_states, probs, indices
        )

        # Check tokens per expert not exceed the capacity.
        capacity = get_capacity(
            num_tokens * self.config.moe_router_topk,
            self.config.num_moe_experts,
            self.config.moe_expert_capacity_factor,
        )
        assert torch.all(
            tokens_per_expert
            <= capacity
            * self.config.expert_model_parallel_size
            * self.config.tensor_model_parallel_size
        ), "Tokens per expert exceed the capacity"

        permuted_local_hidden_states = permuted_local_hidden_states * permuted_probs.unsqueeze(-1)

        permuted_local_hidden_states /= moe_layer.config.tensor_model_parallel_size
        permuted_local_hidden_states = permuted_local_hidden_states.to(dtype=self.test_dtype)

        restored_hidden_states, restored_bias = token_unpermutation(
            moe_layer.token_dispatcher, permuted_local_hidden_states
        )
        torch.testing.assert_close(
            restored_hidden_states, restored_hidden_states_answer
        ), "Restored hidden states does not match"

        # check if the grad of the hidden states is same as the hidden states
        torch.autograd.backward(restored_hidden_states, hidden_states)
        torch.testing.assert_close(
            hidden_states.grad, restored_hidden_states_answer
        ), "Gradient of hidden states should be same as hidden states"

    @pytest.mark.internal
    def dispatcher_drop_and_pad_test(self):
        """Test if the tokens are dropped and padded correctly.

        Since the probs of padded tokens are 0, the combined results for
        dispatching with or without padding should be the same.
        """
        moe_layer = self.new_moe_layer(moe_pad_expert_input_to_capacity=False)

        num_tokens = 16
        hidden_states = torch.randn(
            (num_tokens, moe_layer.config.hidden_size), dtype=self.test_dtype
        ).cuda()
        hidden_states.requires_grad = True

        probs_1, indices_1 = apply_module(moe_layer.router)(hidden_states)
        permuted_input_1, tokens_per_expert, permuted_probs_1 = token_permutation(
            moe_layer.token_dispatcher, hidden_states, probs_1, indices_1
        )
        permuted_input_1 = permuted_input_1 * permuted_probs_1.unsqueeze(-1)
        permuted_input_1 = permuted_input_1.to(dtype=self.test_dtype)
        forward_answer, restored_bias = token_unpermutation(
            moe_layer.token_dispatcher, permuted_input_1
        )
        torch.autograd.backward(forward_answer, forward_answer)
        backward_answer = hidden_states.grad.clone()
        hidden_states.grad = None
        torch.cuda.synchronize()
        # End

        moe_layer_2 = self.new_moe_layer(moe_pad_expert_input_to_capacity=True)
        moe_layer_2.load_state_dict(moe_layer.state_dict())

        probs_2, indices_2 = apply_module(moe_layer_2.router)(hidden_states)
        permuted_input_2, tokens_per_expert, permuted_probs_2 = token_permutation(
            moe_layer_2.token_dispatcher, hidden_states, probs_2, indices_2
        )
        permuted_input_2 = permuted_input_2 * permuted_probs_2.unsqueeze(-1)
        permuted_input_2 = permuted_input_2.to(dtype=self.test_dtype)
        restored_hidden_states, restored_bias = token_unpermutation(
            moe_layer_2.token_dispatcher, permuted_input_2
        )

        # # Check tokens per expert equals to the capacity.
        capacity = get_capacity(
            num_tokens * self.config.moe_router_topk,
            self.config.num_moe_experts,
            self.config.moe_expert_capacity_factor,
        )
        assert torch.all(
            tokens_per_expert
            == capacity
            * self.config.expert_model_parallel_size
            * self.config.tensor_model_parallel_size
        ), "Tokens per expert should be the same as the capacity"
        torch.testing.assert_close(
            restored_hidden_states, forward_answer
        ), "Restored hidden states does not match"

        # check if the grad of the hidden states is same as the hidden states
        torch.autograd.backward(restored_hidden_states, restored_hidden_states)
        torch.testing.assert_close(
            hidden_states.grad, backward_answer
        ), "Gradient of hidden states should be same as hidden states"

    @pytest.mark.internal
    def dispatcher_router_padding_for_fp8_test(self):
        """Test if the routing map is padded correctly for FP8 training.

        The test runs the forward flow twice:
        1. First with moe_router_padding_for_quantization=False
        2. Then with moe_router_padding_for_quantization=True

        We verify that:
        1. The results are the same in both cases
        2. The number of tokens received by each expert is padded to a multiple of 16
        """
        # First run with moe_router_padding_for_quantization = False
        moe_layer = self.new_moe_layer(moe_router_padding_for_quantization=False)

        num_tokens = 32
        hidden_states = torch.randn(
            (num_tokens, moe_layer.config.hidden_size), dtype=self.test_dtype
        ).cuda()
        hidden_states.requires_grad = True

        probs_1, indices_1 = apply_module(moe_layer.router)(hidden_states)
        permuted_input_1, tokens_per_expert_1, permuted_probs_1 = token_permutation(
            moe_layer.token_dispatcher, hidden_states, probs_1, indices_1
        )
        permuted_input_1 = permuted_input_1 * permuted_probs_1.unsqueeze(-1)
        permuted_input_1 = permuted_input_1.to(dtype=self.test_dtype)
        restored_hidden_states_1, _ = token_unpermutation(
            moe_layer.token_dispatcher, permuted_input_1
        )
        torch.autograd.backward(restored_hidden_states_1, restored_hidden_states_1)
        grad_1 = hidden_states.grad.clone()
        hidden_states.grad = None

        # Run with moe_router_padding_for_quantization = True
        moe_layer_2 = self.new_moe_layer(moe_router_padding_for_quantization=True, fp8="hybrid")
        moe_layer_2.load_state_dict(moe_layer.state_dict())

        probs_2, indices_2 = apply_module(moe_layer_2.router)(hidden_states)
        permuted_input_2, tokens_per_expert_2, permuted_probs_2 = token_permutation(
            moe_layer_2.token_dispatcher, hidden_states, probs_2, indices_2
        )
        assert (
            sum(tokens_per_expert_2) == permuted_input_2.shape[0]
        ), f"number of tokens is not the same, {sum(tokens_per_expert_2)} != {permuted_input_2.shape[0]}"
        # when there is only one expert, the tokens is not enough for router padding
        if moe_layer_2.num_local_experts > 1:
            assert torch.all(
                tokens_per_expert_2 % 16 == 0
            ), "number of tokens for expert is not a multiple of 16"

        permuted_input_2 = permuted_input_2 * permuted_probs_2.unsqueeze(-1)
        permuted_input_2 = permuted_input_2.to(dtype=self.test_dtype)
        restored_hidden_states_2, _ = token_unpermutation(
            moe_layer_2.token_dispatcher, permuted_input_2
        )

        # Check that the results are the same
        torch.testing.assert_close(
            restored_hidden_states_1, restored_hidden_states_2
        ), "Restored hidden states do not match between padded and non-padded versions"

        # Check gradients
        torch.autograd.backward(restored_hidden_states_2, restored_hidden_states_2)
        torch.testing.assert_close(
            grad_1, hidden_states.grad
        ), "Gradients do not match between padded and non-padded versions"

    def set_params(self):
        # TODO: Set consistent parameters for various parallelisms.
        raise NotImplementedError

    def destroy(self):
        Utils.destroy_model_parallel()


permute_fusion_params = [False]
if is_te_min_version("2.1.0"):
    permute_fusion_params.append(True)


class TestAllgatherDispatcher:
    def setup_method(self, method):
        pass

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.parametrize("tp_size,ep_size", [(8, 1), (1, 8), (2, 4), (1, 1)])
    @pytest.mark.parametrize("permute_fusion", permute_fusion_params)
    def test_forward_backward(self, tp_size, ep_size, permute_fusion):
        container = MoEModelTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="allgather",
            moe_permute_fusion=permute_fusion,
        )

        container.dispatcher_dropless_test()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.parametrize("permute_fusion", permute_fusion_params)
    @pytest.mark.parametrize(
        "tp_size,ep_size,moe_tp_size", [(1, 1, 8), (1, 2, 4), (1, 4, 2), (2, 2, 4)]
    )
    def test_moe_tp_forward_backward(self, tp_size, ep_size, moe_tp_size, permute_fusion):
        container = MoEModelTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            moe_tp_size=moe_tp_size,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="allgather",
            sequence_parallel=True,
            moe_permute_fusion=permute_fusion,
            use_cpu_initialization=False,
        )

        container.dispatcher_dropless_test()


def is_deep_ep_v2_available():
    from megatron.core.transformer.moe.fused_a2a import HAVE_DEEP_EP_V2

    return HAVE_DEEP_EP_V2


def is_hybrid_ep_available():
    from megatron.core.transformer.moe.fused_a2a import HAVE_HYBRIDEP

    return HAVE_HYBRIDEP


def test_hybridep_pad_uneven_dispatch_inputs_metadata(monkeypatch):
    manager = _HybridEPManager.__new__(_HybridEPManager)
    manager.group = object()
    manager.num_local_experts = 2
    manager.num_experts = 4
    manager.router_topk = 2
    manager.config = TransformerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_token_dispatcher_type="alltoall",
        moe_hybridep_pad_uneven_dispatch_inputs=True,
    )
    manager.moe_expert_rank_capacity_factor = None
    manager.capacity_factor = None
    manager.drop_and_pad = False
    manager.dense_routing_supported = token_dispatcher.HAVE_HYBRIDEP_DENSE_ROUTING
    manager.use_dense_routing_for_bool_map = (
        manager.dense_routing_supported
        and manager.config.moe_hybridep_routing_map_mode == "indices"
    )

    local_num_tokens = 17
    max_num_tokens_across_ep = 70
    padded_num_tokens = (
        max_num_tokens_across_ep + -max_num_tokens_across_ep % HYBRIDEP_TOKEN_ALIGNMENT
    )
    routing_map = torch.ones((local_num_tokens, manager.num_experts), dtype=torch.bool)
    probs = torch.ones((local_num_tokens, manager.num_experts), dtype=torch.float32)

    def fake_all_reduce(tensor, op=None, group=None):
        assert op == torch.distributed.ReduceOp.MAX
        assert group is manager.group
        tensor.fill_(max_num_tokens_across_ep)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    manager.setup_metadata(routing_map, probs)

    assert manager._original_num_tokens == local_num_tokens
    assert manager._padded_num_tokens == padded_num_tokens
    assert manager.routing_map.shape == (padded_num_tokens, manager.num_experts)
    assert manager.token_probs.shape == (padded_num_tokens, manager.num_experts)
    torch.testing.assert_close(manager.routing_map[:local_num_tokens], routing_map)
    torch.testing.assert_close(manager.token_probs[:local_num_tokens], probs)
    assert not manager.routing_map[local_num_tokens:].any()
    assert not manager.token_probs[local_num_tokens:].any()


def _ncclep_manager_stub(**config_overrides):
    """An _NCCLEPManager with the state setup_metadata and _ensure_bootstrap read, no NCCL EP."""
    manager = _NCCLEPManager.__new__(_NCCLEPManager)
    manager.group = object()
    manager.num_local_experts = 2
    manager.num_experts = 4
    manager.router_topk = 2
    manager.hidden_dim = 16
    manager.alignment = 0
    manager.moe_expert_rank_capacity_factor = None
    manager._recv_capacity_override = None
    manager._bootstrapped = False
    manager._is_thd = False
    cfg = dict(
        moe_ncclep_zero_copy=False,
        fp8=None,
        fp4=None,
        moe_flex_dispatcher_num_sms=None,
        overlap_moe_expert_parallel_comm=False,
        tensor_model_parallel_size=1,
        context_parallel_size=1,
        sequence_parallel=False,
        max_seqlen_per_dp_cp_rank=None,
        max_seq_length_per_sample=None,
    )
    cfg.update(config_overrides)
    manager.config = SimpleNamespace(**cfg)
    return manager


@pytest.mark.parametrize("routing_mode", ["bool", "indices"])
def test_ncclep_padding_mask_marks_routes_invalid(routing_mode):
    manager = _ncclep_manager_stub()
    seq_len, batch = 3, 2  # tokens flattened from sequence-first [s, b]
    num_tokens = seq_len * batch
    # Experts 0 and 1 are the top-2 of every row, in that order (topk sorts by probability).
    probs = torch.tensor([[0.6, 0.3, 0.07, 0.03]] * num_tokens)
    if routing_mode == "bool":
        routing_map = torch.zeros(num_tokens, manager.num_experts, dtype=torch.bool)
        routing_map[:, :2] = True
        route_probs = probs
    else:
        # Dense indices come with compact per-route probs.
        routing_map = torch.tensor([[0, 1]] * num_tokens, dtype=torch.int32)
        route_probs = probs[:, :2]
    padding_mask = torch.zeros(batch, seq_len, dtype=torch.bool)  # batch-first [b, s]
    padding_mask[1, 2] = True  # (s=2, b=1) -> flattened row 2 * batch + 1
    padded_row = 2 * batch + 1

    manager.setup_metadata(
        routing_map,
        route_probs,
        padding_mask=padding_mask,
        packed_seq_params=PackedSeqParams("thd"),
    )

    assert manager.num_local_tokens == num_tokens
    assert manager._is_thd
    assert manager.token_indices.shape == (num_tokens, manager.router_topk)
    assert (manager.token_indices[padded_row] == -1).all()
    assert (manager.token_probs[padded_row] == 0).all()
    valid = torch.arange(num_tokens) != padded_row
    torch.testing.assert_close(
        manager.token_indices[valid], torch.tensor([[0, 1]] * (num_tokens - 1))
    )
    torch.testing.assert_close(manager.token_probs[valid], probs[valid][:, :2])


@pytest.mark.parametrize(
    "is_thd,num_local_tokens,config_overrides,expected",
    [
        # BSHD: the first dispatch's count, rounded up to the HT chunk.
        (False, 100, dict(max_seq_length_per_sample=4096), 128),
        # THD: max_seqlen_per_dp_cp_rank wins over max_seq_length_per_sample; SP slice.
        (
            True,
            100,
            dict(
                max_seqlen_per_dp_cp_rank=1000,
                max_seq_length_per_sample=4096,
                tensor_model_parallel_size=2,
                sequence_parallel=True,
            ),
            512,
        ),
        # THD: max_seq_length_per_sample split over CP and the sequence-parallel TP slice.
        (
            True,
            100,
            dict(
                max_seq_length_per_sample=4096,
                context_parallel_size=2,
                tensor_model_parallel_size=2,
                sequence_parallel=True,
            ),
            1024,
        ),
        # THD: no sequence parallel, TP does not shrink the per-rank count.
        (
            True,
            100,
            dict(
                max_seq_length_per_sample=4096,
                context_parallel_size=2,
                tensor_model_parallel_size=2,
            ),
            2048,
        ),
    ],
)
def test_ncclep_bootstrap_token_bound(
    monkeypatch, is_thd, num_local_tokens, config_overrides, expected
):
    bootstrap_kwargs = {}
    monkeypatch.setattr(token_dispatcher, "is_nccl_ep_bootstrapped", lambda: False)
    monkeypatch.setattr(
        token_dispatcher,
        "ensure_nccl_ep_bootstrapped",
        lambda *args, **kwargs: bootstrap_kwargs.update(kwargs),
    )
    manager = _ncclep_manager_stub(**config_overrides)
    manager.num_local_tokens = num_local_tokens
    manager._is_thd = is_thd

    manager._ensure_bootstrap()

    assert manager._max_tokens_per_rank == expected
    assert bootstrap_kwargs["max_tokens_per_rank"] == expected


def test_ncclep_thd_requires_a_sequence_length_bound(monkeypatch):
    monkeypatch.setattr(token_dispatcher, "is_nccl_ep_bootstrapped", lambda: False)
    manager = _ncclep_manager_stub()
    manager.num_local_tokens = 100
    manager._is_thd = True
    with pytest.raises(ValueError, match="max_seqlen_per_dp_cp_rank"):
        manager._ensure_bootstrap()


def test_ncclep_thd_rejects_first_microbatch_above_the_bound(monkeypatch):
    """The bound must be identical on every rank for the NCCL EP bootstrap, so a rank above it
    fails before the collective instead of silently enlarging its own buffers."""
    bootstrap_calls = []
    monkeypatch.setattr(token_dispatcher, "is_nccl_ep_bootstrapped", lambda: False)
    monkeypatch.setattr(
        token_dispatcher, "ensure_nccl_ep_bootstrapped", lambda *a, **kw: bootstrap_calls.append(kw)
    )
    manager = _ncclep_manager_stub(max_seq_length_per_sample=2048)
    manager.num_local_tokens = 3000
    manager._is_thd = True
    with pytest.raises(RuntimeError, match="per-rank bound from max_seq_length_per_sample"):
        manager._ensure_bootstrap()
    assert not bootstrap_calls


def test_ncclep_fixed_length_packed_input_uses_the_measured_bound():
    """tokens_per_sample marks fixed-length samples (inter-document masking, any micro batch
    size): their per-rank count is fixed like BSHD, so the config bound is not required."""
    manager = _ncclep_manager_stub()
    routing_map = torch.tensor([[0, 1]] * 4, dtype=torch.int32)
    probs = torch.full((4, manager.router_topk), 0.5)
    manager.setup_metadata(
        routing_map, probs, packed_seq_params=PackedSeqParams(qkv_format="thd", tokens_per_sample=2)
    )
    assert not manager._is_thd
    manager.setup_metadata(routing_map, probs, packed_seq_params=PackedSeqParams(qkv_format="thd"))
    assert manager._is_thd


@pytest.mark.parametrize("is_thd", [False, True])
def test_ncclep_dispatch_guard_names_the_right_remedy(monkeypatch, is_thd):
    monkeypatch.setattr(token_dispatcher, "is_nccl_ep_bootstrapped", lambda: True)
    manager = _ncclep_manager_stub()
    manager._bootstrapped = True
    manager._max_tokens_per_rank = 128
    manager._is_thd = is_thd
    with pytest.raises(RuntimeError, match="sized for") as excinfo:
        manager.dispatch(torch.zeros(192, manager.hidden_dim))
    message = str(excinfo.value)
    assert ("max_seq_length_per_sample" in message) is is_thd
    assert ("first microbatch" in message) is not is_thd


def test_ncclep_rejects_a_larger_later_microbatch(monkeypatch):
    """Non-packed buffers keep the first microbatch's per-rank token bound. A later, larger
    microbatch, such as a larger evaluation microbatch, is rejected, and the error names the
    alltoall opt-out of the flex/ncclep default."""
    bootstrapped = []
    monkeypatch.setattr(token_dispatcher, "is_nccl_ep_bootstrapped", lambda: bool(bootstrapped))
    monkeypatch.setattr(
        token_dispatcher, "ensure_nccl_ep_bootstrapped", lambda *a, **kw: bootstrapped.append(kw)
    )
    manager = _ncclep_manager_stub()
    manager.num_local_tokens = 100  # the first (training) microbatch
    manager._ensure_bootstrap()
    assert manager._max_tokens_per_rank == 128

    with pytest.raises(RuntimeError, match="moe_token_dispatcher_type='alltoall'"):
        manager.dispatch(torch.zeros(192, manager.hidden_dim))
    assert len(bootstrapped) == 1


def test_hybridep_sparse_fallback_marks_empty_routes_invalid(monkeypatch):
    monkeypatch.setattr(token_dispatcher, "HAVE_HYBRIDEP_DENSE_ROUTING", True)
    manager = object.__new__(_HybridEPManager)
    manager.config = SimpleNamespace(
        moe_hybridep_pad_uneven_dispatch_inputs=False, moe_hybridep_routing_map_mode="indices"
    )
    manager.group = object()
    manager.num_experts = 2
    manager.router_topk = 1
    manager.moe_expert_rank_capacity_factor = None
    manager.capacity_factor = None
    manager.drop_and_pad = False
    manager.dense_routing_supported = token_dispatcher.HAVE_HYBRIDEP_DENSE_ROUTING
    manager.use_dense_routing_for_bool_map = (
        manager.dense_routing_supported
        and manager.config.moe_hybridep_routing_map_mode == "indices"
    )

    routing_map = torch.tensor([[True, False], [False, False]])
    probs = torch.tensor([[1.0, 0.0], [0.0, 0.0]])

    manager.setup_metadata(routing_map, probs)

    assert torch.equal(manager.topk_idx, torch.tensor([[0], [-1]], dtype=torch.int16))


def test_hybridep_indices_mode_honors_bool_map_with_full_width_probs(monkeypatch):
    """Dense ids must follow the bool map even when probs are nonzero outside the selected
    routes (direct callers and the dispatcher test helper pass full-width weights); a topk over
    probs would pick expert 1 here and drop the token's only real route."""
    monkeypatch.setattr(token_dispatcher, "HAVE_HYBRIDEP_DENSE_ROUTING", True)
    manager = object.__new__(_HybridEPManager)
    manager.config = SimpleNamespace(
        moe_hybridep_pad_uneven_dispatch_inputs=False, moe_hybridep_routing_map_mode="indices"
    )
    manager.group = object()
    manager.num_experts = 4
    manager.router_topk = 2
    manager.moe_expert_rank_capacity_factor = None
    manager.capacity_factor = None
    manager.drop_and_pad = False
    manager.dense_routing_supported = token_dispatcher.HAVE_HYBRIDEP_DENSE_ROUTING
    manager.use_dense_routing_for_bool_map = (
        manager.dense_routing_supported
        and manager.config.moe_hybridep_routing_map_mode == "indices"
    )

    routing_map = torch.tensor(
        [[True, False, False, True], [False, True, False, False], [False, False, False, False]]
    )
    probs = torch.tensor([[0.1, 0.5, 0.3, 0.1], [0.25, 0.25, 0.25, 0.25], [0.7, 0.1, 0.1, 0.1]])

    manager.setup_metadata(routing_map, probs)

    assert manager.topk_idx.dtype == torch.int16
    routes = [sorted(row[row >= 0].tolist()) for row in manager.topk_idx]
    assert routes == [[0, 3], [1], []]
    assert (manager.topk_idx[1] == -1).sum() == 1 and (manager.topk_idx[2] == -1).all()
    # Full-width probs are passed through untouched for HybridEP to gather by index.
    assert torch.equal(manager.token_probs, probs)


@pytest.mark.parametrize("flex", [False, True])
def test_moe_layer_preprocess_forwards_padding_mask_only_to_flex_dispatcher(flex):
    """MoELayer.preprocess hands the batch-first mask and the packed-sequence metadata to the
    flex dispatcher (whose backend decides what to do with them); the other dispatchers keep
    their 3-arg call."""
    calls = []

    class _FlexSpy(MoEFlexTokenDispatcher):
        def __init__(self):
            pass

        def dispatch_preprocess(
            self, hidden_states, routing_map, probs, padding_mask=None, packed_seq_params=None
        ):
            calls.append((padding_mask, packed_seq_params))
            return hidden_states, probs

    class _OtherSpy:
        def dispatch_preprocess(self, hidden_states, routing_map, probs):
            calls.append("no-mask")
            return hidden_states, probs

    layer = object.__new__(MoELayer)
    torch.nn.Module.__init__(layer)
    layer.config = SimpleNamespace(cuda_graph_impl="local", moe_latent_size=None)
    layer.shared_expert_overlap = False
    layer.token_dispatcher = _FlexSpy() if flex else _OtherSpy()
    hidden_states = torch.zeros(4, 8)
    probs = torch.zeros(4, 2)
    routing_map = torch.zeros(4, 2, dtype=torch.bool)
    padding_mask = torch.tensor([[False, True], [False, False]])
    packed_seq_params = PackedSeqParams(qkv_format="thd")

    layer.preprocess(
        hidden_states, probs, routing_map, padding_mask, packed_seq_params=packed_seq_params
    )

    if flex:
        assert len(calls) == 1
        assert calls[0][0] is padding_mask and calls[0][1] is packed_seq_params
    else:
        assert calls == ["no-mask"]


def test_alltoall_combine_postprocess_releases_router_probs():
    """combine_postprocess drops the dispatcher's reference to the router probs, so their
    autograd graph is not kept alive until the next forward (under full recompute, through
    the rest of backward). The combined output is unchanged.
    """
    dispatcher = object.__new__(MoEAlltoAllTokenDispatcher)
    dispatcher.config = SimpleNamespace(moe_permute_fusion=False, moe_ep_invariant_combine=False)
    dispatcher.drop_and_pad = False
    dispatcher.batch_invariant_inverse_permutation_mapping = None
    dispatcher.shared_experts = None
    num_tokens, hidden, topk, num_experts = 3, 4, 2, 2
    dispatcher.hidden_shape = torch.Size([num_tokens, 1, hidden])
    dispatcher.hidden_shape_before_permute = torch.Size([num_tokens, hidden])
    dispatcher.routing_map = torch.ones(num_tokens, num_experts, dtype=torch.bool)
    # Permuted rows are grouped by expert: expert 0 gets tokens [0, 1, 2], then expert 1.
    dispatcher.reversed_local_input_permutation_mapping = torch.tensor([0, 1, 2, 0, 1, 2])

    logits = torch.randn(num_tokens, num_experts, requires_grad=True)
    probs = torch.softmax(logits, dim=-1)  # non-leaf, carries the router's grad_fn
    probs_ref = weakref.ref(probs)
    dispatcher.probs = probs
    del probs

    permuted = torch.arange(num_tokens * topk * hidden, dtype=torch.float32).view(-1, hidden)
    output = dispatcher.combine_postprocess(permuted)

    expected = (permuted[:num_tokens] + permuted[num_tokens:]).view(num_tokens, 1, hidden)
    torch.testing.assert_close(output, expected)
    assert dispatcher.probs is None
    assert probs_ref() is None, "the router probs (and their graph) are still referenced"


def test_hybridep_dropless_excludes_padding_rows(monkeypatch):
    """Dropless HybridEP drops padded tokens in the dispatcher (the router keeps them routed):
    padding rows lose their routes and weights, valid rows are untouched. The mask arrives
    batch-first [b, s] and is transposed to the sequence-first token order."""
    monkeypatch.setattr(token_dispatcher, "HAVE_HYBRIDEP_DENSE_ROUTING", False)
    manager = object.__new__(_HybridEPManager)
    manager.config = SimpleNamespace(
        moe_hybridep_pad_uneven_dispatch_inputs=False, moe_hybridep_routing_map_mode="bool"
    )
    manager.group = object()
    manager.num_experts = 2
    manager.router_topk = 1
    manager.moe_expert_rank_capacity_factor = None
    manager.capacity_factor = None
    manager.drop_and_pad = False
    manager.dense_routing_supported = False
    manager.use_dense_routing_for_bool_map = False

    # s=2, b=2 -> 4 tokens in sequence-first order (s0b0, s0b1, s1b0, s1b1).
    routing_map = torch.tensor([[True, False], [False, True], [True, False], [False, True]])
    probs = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
    # Batch-first mask: sample 1 has its second position padded -> token s1b1.
    padding_mask = torch.tensor([[False, False], [False, True]])

    manager.setup_metadata(routing_map, probs, padding_mask=padding_mask)

    expected_map = routing_map.clone()
    expected_map[3] = False
    assert torch.equal(manager.routing_map, expected_map)
    # Dropless setup_metadata leaves tokens_per_expert to dispatch(); count from the map.
    assert torch.equal(manager.routing_map.sum(dim=0), torch.tensor([2, 1]))
    assert torch.count_nonzero(manager.token_probs[3]) == 0
    torch.testing.assert_close(manager.token_probs[:3], probs[:3])


def test_hybridep_indices_mode_keeps_bool_map_with_pad_to_capacity(monkeypatch):
    """With pad-to-capacity the routing map is the capacity mask (a token can carry more than
    topk assignments); the indices-mode topk reconstruction would drop the padded assignments
    while tokens_per_expert still declares the full capacity, so the bool map must be kept."""
    monkeypatch.setattr(token_dispatcher, "HAVE_HYBRIDEP_DENSE_ROUTING", True)
    num_tokens, num_experts, topk, capacity_factor = 64, 2, 1, 2.0
    manager = object.__new__(_HybridEPManager)
    manager.config = SimpleNamespace(
        moe_hybridep_pad_uneven_dispatch_inputs=False,
        moe_hybridep_routing_map_mode="indices",
        moe_router_topk=topk,
    )
    manager.group = SimpleNamespace(size=lambda: 1)
    manager.num_experts = num_experts
    manager.num_local_experts = num_experts
    manager.router_topk = topk
    manager.moe_expert_rank_capacity_factor = None
    manager.capacity_factor = capacity_factor
    manager.drop_and_pad = True
    manager.dense_routing_supported = True
    # Pad-to-capacity keeps the bool map even in "indices" mode.
    manager.use_dense_routing_for_bool_map = False

    # Every token picked expert 0; pad-to-capacity fills expert 1 with the same tokens.
    capacity = get_capacity(num_tokens * topk, num_experts, capacity_factor)
    assert capacity == num_tokens
    routing_map = torch.ones(num_tokens, num_experts, dtype=torch.bool)
    probs = torch.zeros(num_tokens, num_experts)
    probs[:, 0] = 1.0

    manager.setup_metadata(routing_map, probs)

    assert manager.topk_idx is None
    assert torch.equal(manager.routing_map.sum(dim=0), torch.tensor([capacity, capacity]))
    assert torch.equal(manager.tokens_per_expert, torch.tensor([capacity, capacity]))


def test_hybridep_dense_input_requires_backend_support(monkeypatch):
    monkeypatch.setattr(token_dispatcher, "HAVE_HYBRIDEP_DENSE_ROUTING", False)
    manager = object.__new__(_HybridEPManager)
    manager.config = SimpleNamespace(
        moe_hybridep_pad_uneven_dispatch_inputs=False, moe_hybridep_routing_map_mode="indices"
    )
    manager.group = object()
    manager.num_experts = 4
    manager.router_topk = 2
    manager.moe_expert_rank_capacity_factor = None
    manager.capacity_factor = None
    manager.drop_and_pad = False
    manager.dense_routing_supported = token_dispatcher.HAVE_HYBRIDEP_DENSE_ROUTING
    manager.use_dense_routing_for_bool_map = (
        manager.dense_routing_supported
        and manager.config.moe_hybridep_routing_map_mode == "indices"
    )

    with pytest.raises(RuntimeError, match="does not support dense topk_idx metadata"):
        manager.setup_metadata(torch.tensor([[0, 2]], dtype=torch.int16), torch.ones(1, 4))


def test_flex_dense_metadata_preserves_invalid_routes():
    dispatcher = object.__new__(MoEFlexTokenDispatcher)
    dispatcher.tp_size = 2
    dispatcher.ep_size = 2
    dispatcher.num_local_experts = 2
    # HybridEP dense indices come with full-width [num_tokens, num_experts] probs.
    dispatcher.config = SimpleNamespace(moe_flex_dispatcher_backend="hybridep")
    routing_map = torch.tensor([[0, -1], [3, 1]], dtype=torch.int16)
    probs = torch.ones((2, 4))

    expanded_routes, expanded_probs = dispatcher._initialize_metadata(routing_map, probs)

    expected = torch.tensor([[0, 2, -1, -1], [5, 7, 1, 3]], dtype=torch.int16)
    assert torch.equal(expanded_routes, expected)
    # Full-width probs keep the [num_tokens, world_size, num_local_experts] expansion.
    assert expanded_probs.shape == (2, 4, 2)


def test_flex_dense_metadata_expands_compact_probs():
    """ncclep: dense indices arrive with compact [num_tokens, topk] probs, which are
    expanded like the indices, one copy per expert-TP rank."""
    dispatcher = object.__new__(MoEFlexTokenDispatcher)
    dispatcher.tp_size = 2
    dispatcher.ep_size = 2
    dispatcher.num_local_experts = 2
    dispatcher.config = SimpleNamespace(moe_flex_dispatcher_backend="ncclep")
    routing_map = torch.tensor([[0, 3], [3, 1]], dtype=torch.int64)
    probs = torch.tensor([[0.6, 0.4], [0.7, 0.3]])

    expanded_routes, expanded_probs = dispatcher._initialize_metadata(routing_map, probs)

    assert torch.equal(expanded_routes, torch.tensor([[0, 2, 5, 7], [5, 7, 1, 3]]))
    assert torch.equal(expanded_probs, torch.tensor([[0.6, 0.6, 0.4, 0.4], [0.7, 0.7, 0.3, 0.3]]))


def test_dense_required_manager_takes_compact_probs():
    """The manager takes the router's compact per-route probs as they are, with the dense
    indices as int64, and rejects full-width probs next to dense indices."""
    manager = object.__new__(_NCCLEPManager)
    manager.num_experts = 4
    manager.router_topk = 2
    manager.capacity_factor = None
    manager.config = SimpleNamespace(moe_expert_capacity_factor=None)
    routing_map = torch.tensor([[0, 3], [2, -1]], dtype=torch.int32)
    probs = torch.tensor([[0.6, 0.4], [0.7, 0.0]])

    manager.setup_metadata(routing_map, probs)

    assert manager.token_indices.dtype == torch.int64
    assert torch.equal(manager.token_indices, routing_map.long())
    assert manager.token_probs is probs

    with pytest.raises(AssertionError, match="compact"):
        manager.setup_metadata(routing_map, torch.rand(2, 4))


def test_hybridep_dispatch_passes_dense_routing_metadata(monkeypatch):
    group = object()

    class FakeHybridEPBuffer:
        def __init__(self):
            self.kwargs = None
            self.group = group

        def dispatch_with_permute(self, **kwargs):
            self.kwargs = kwargs
            return (
                kwargs["hidden"],
                kwargs["probs"],
                None,
                torch.ones(2, dtype=torch.int32),
                ("handle",),
            )

    fake_buffer = FakeHybridEPBuffer()
    monkeypatch.setattr(fused_a2a, "_hybrid_ep_buffer", fake_buffer)
    monkeypatch.setattr(fused_a2a, "HAVE_HYBRIDEP_DENSE_ROUTING", True)
    hidden = torch.randn(2, 4)
    probs = torch.randn(2, 4)
    topk_idx = torch.tensor([[0, 1], [2, 3]], dtype=torch.int16)

    fused_a2a.HybridEPDispatch.forward(
        SimpleNamespace(), hidden, None, probs, group, 2, topk_idx=topk_idx, num_of_experts=4
    )

    assert fake_buffer.kwargs["topk_idx"] is topk_idx
    assert fake_buffer.kwargs["num_of_experts"] == 4
    assert "routing_map" not in fake_buffer.kwargs
    assert "dense_routing" not in fake_buffer.kwargs


def is_te_row_gather_group_quantize_available():
    """TE group_quantize with a row_index gather and an MXFP8-capable GPU."""
    try:
        import transformer_engine.pytorch as te
        import transformer_engine_torch as tex
    except ImportError:
        return False
    return "row_index" in (tex.group_quantize.__doc__ or "") and te.is_mxfp8_available()


def _mxfp8_group_quantize(rows, tokens_per_expert, columnwise=True):
    """What the TE fused grouped MLP does with bf16 dispatched rows."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch import DType
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    quantizer = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=columnwise)
    quantizer.optimize_for_gemm = True
    quantizer.internal = True
    return tex.group_quantize(
        rows,
        quantizer,
        tokens_per_expert.numel(),
        tokens_per_expert,
        tensor_offsets=tex.splits_to_offsets(tokens_per_expert, rows.shape[-1]),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not is_hybrid_ep_available()
    or not is_te_row_gather_group_quantize_available(),
    reason="requires HybridEP, TE row-gather group_quantize and MXFP8 hardware",
)
@pytest.mark.launch_on_gb200  # MXFP8 hardware: only the GB200 lane runs it
@pytest.mark.internal
@pytest.mark.parametrize("local_combine", [False, True])
@pytest.mark.parametrize("routing_map_mode", ["bool", "indices"])
@pytest.mark.parametrize("capacity_factor", [4.0, 0.5])  # 0.5: over budget, tokens are dropped
def test_hybridep_ep1_quantized_dispatch_bitwise(
    routing_map_mode, capacity_factor, local_combine, monkeypatch
):
    """EP=1 quantized dispatch == HybridEP dispatch + TE MXFP8 group quantization, bitwise:
    data and scales of the quantized operands of the dispatch and of the combine backward, permuted
    probs, tokens per expert, the overflow flag, the combine with the returned handle and the
    dispatch backward. With local_combine the quantized arm also runs the EP=1 local combine
    (moe_hybridep_ep1_local_combine): the quantized dispatch then returns the row_id_map, both of
    its combines run locally, and the reference is still the plain HybridEP path."""
    if routing_map_mode == "indices" and not HAVE_HYBRIDEP_DENSE_ROUTING:
        pytest.skip("Dense HybridEP routing API is not available")
    if local_combine and not fused_a2a.HAVE_TE_MOE_UNPERMUTE:
        pytest.skip("TE's moe_unpermute is not available")
    Utils.initialize_model_parallel(expert_model_parallel_size=1)
    try:
        group = parallel_state.get_expert_model_parallel_group()
        assert group.size() == 1
        num_experts, topk, hidden_size, num_tokens = 8, 2, 2880, 1024
        torch.manual_seed(1234)
        scores = torch.rand(num_tokens, num_experts, device="cuda")
        routing_map = torch.zeros_like(scores, dtype=torch.bool)
        routing_map.scatter_(1, torch.topk(scores, topk, dim=1).indices, True)
        routing_map[: num_tokens // 2, 0] = True  # an uneven load (and overflow at 0.5)
        hidden = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
        hidden[:, ::97] *= 1000.0
        expert_out = torch.randn(4 * num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
        grad_combined = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")

        def run(quantized):
            model_config = TransformerConfig(
                num_layers=1,
                hidden_size=hidden_size,
                num_attention_heads=8,
                num_moe_experts=num_experts,
                moe_router_topk=topk,
                moe_token_dispatcher_type="flex",
                moe_flex_dispatcher_backend="hybridep",
                moe_hybridep_routing_map_mode=routing_map_mode,
                moe_expert_rank_capacity_factor=capacity_factor,
                moe_grouped_gemm=True,
                use_transformer_engine_op_fuser=True,
                add_bias_linear=False,  # with an fc2 bias the combine backward keeps bf16 rows
                fp8="e4m3",
                fp8_recipe="mxfp8",
                bf16=True,
                params_dtype=torch.bfloat16,
                moe_hybridep_ep1_quantized_dispatch=quantized,
                moe_hybridep_ep1_local_combine=quantized and local_combine,
            )
            manager = _HybridEPManager(group, num_experts, num_experts, model_config)
            x = hidden.clone().requires_grad_(True)
            probs = (scores * routing_map).requires_grad_(True)
            manager.setup_metadata(routing_map, probs)
            # The quantized dispatch engages only under an MXFP8 autocast, as in an MXFP8 layer.
            with get_fp8_context(model_config):
                dispatched = manager.dispatch(x)
            if quantized:
                assert isinstance(manager.handle, fused_a2a._LocalQuantizedHandle)
                assert (manager.local_combine_row_id_map is not None) == local_combine
            dispatched_probs = manager.dispatched_probs
            tokens_per_expert = manager.tokens_per_expert.clone()
            over_budget = manager.over_budget.clone()
            num_rows = manager.num_permuted_tokens
            # The combine backward: HybridEP's permute of the gradient (default) or its gather
            # into MXFP8 (quantized dispatch handle).
            combine_ctx = SimpleNamespace(
                handle=manager.handle,
                pad_multiple=manager.pad_multiple,
                num_permuted_tokens=num_rows,
                fused=False,
            )
            combine_grad = fused_a2a.HybridEPCombine.backward(combine_ctx, grad_combined)[0]
            combined = manager.combine(expert_out[:num_rows])
            torch.manual_seed(7)
            grad_rows = torch.randn(num_rows, hidden_size, dtype=torch.bfloat16, device="cuda")
            grad_probs = torch.randn(num_rows, dtype=torch.float32, device="cuda")
            torch.autograd.backward([dispatched, dispatched_probs], [grad_rows, grad_probs])
            return (
                dispatched,
                dispatched_probs.detach(),
                tokens_per_expert,
                over_budget,
                combined,
                x.grad,
                probs.grad,
                combine_grad,
            )

        ref = run(False)
        hybrid_ep_combines = []
        if local_combine:
            buffer = fused_a2a._hybrid_ep_buffer
            hybrid_ep_combine_with_unpermute = buffer.combine_with_unpermute

            def counting_combine_with_unpermute(**kwargs):
                hybrid_ep_combines.append(kwargs)
                return hybrid_ep_combine_with_unpermute(**kwargs)

            monkeypatch.setattr(buffer, "combine_with_unpermute", counting_combine_with_unpermute)
        out = run(True)
        assert not hybrid_ep_combines, "the local combine must not call HybridEP's combine"
        rows, probs_ref, tpe_ref, over_ref, combined_ref, x_grad_ref, probs_grad_ref, dy_ref = ref
        grouped, probs_out, tpe_out, over_out, combined_out, x_grad_out, probs_grad_out, dy = out

        from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor

        assert torch.equal(tpe_out, tpe_ref)
        assert torch.equal(over_out, over_ref)
        assert bool(over_ref.item()) == (capacity_factor < 1)
        num_used = int(tpe_ref.sum().item())
        assert torch.equal(probs_out[:num_used], probs_ref[:num_used])

        # Only the rows of the expert segments are defined (and read by the GEMMs); their data
        # and scales are a prefix of each buffer in the GEMM-swizzled layouts.
        rowwise_scale_cols = (hidden_size // 32 + 3) // 4 * 4
        columnwise_scale_cols = (hidden_size + 127) // 128 * 128
        for what, bf16_rows, quantized in (
            ("dispatch", rows, grouped),
            ("combine bwd", dy_ref, dy),
        ):
            assert not isinstance(bf16_rows, GroupedTensor) and isinstance(quantized, GroupedTensor)
            assert quantized._with_gemm_swizzled_scales
            expected = _mxfp8_group_quantize(bf16_rows.detach(), tpe_ref)
            for name, numel in (
                ("rowwise_data", num_used * hidden_size),
                ("columnwise_data", num_used * hidden_size),
                ("scale_inv", num_used * rowwise_scale_cols),
                ("columnwise_scale_inv", num_used // 32 * columnwise_scale_cols),
            ):
                a = getattr(expected, name).reshape(-1).view(torch.uint8)[:numel]
                b = getattr(quantized, name).reshape(-1).view(torch.uint8)[:numel]
                differ = int((a != b).sum())
                assert differ == 0, f"{what} {name}: {differ}/{numel} bytes differ"

        torch.testing.assert_close(combined_out, combined_ref, rtol=0, atol=0)
        torch.testing.assert_close(x_grad_out, x_grad_ref, rtol=0, atol=0)
        torch.testing.assert_close(probs_grad_out, probs_grad_ref, rtol=0, atol=0)
        torch.cuda.synchronize()
    finally:
        reset_hybrid_ep_buffer()
        Utils.destroy_model_parallel()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not is_hybrid_ep_available()
    or not is_te_row_gather_group_quantize_available(),
    reason="requires HybridEP, TE row-gather group_quantize and MXFP8 hardware",
)
@pytest.mark.launch_on_gb200  # MXFP8 hardware: only the GB200 lane runs it
@pytest.mark.internal
def test_hybridep_ep1_quantized_dispatch_engagement():
    """The EP=1 quantized dispatch engages only under an MXFP8 autocast: a layer kept in bf16
    (first_last_layers_bf16) or a forward outside the FP8 context keeps HybridEP's bf16 rows. Its
    combine backward quantizes the gradient only when the recipe's gradients are E4M3 (not with
    fp8='hybrid', whose gradients are E5M2) and FC2 consumes it directly (not with
    deterministic_mode, which scales the probabilities after FC2)."""
    from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor

    Utils.initialize_model_parallel(expert_model_parallel_size=1)
    try:
        group = parallel_state.get_expert_model_parallel_group()
        num_experts, topk, hidden_size, num_tokens = 8, 2, 2880, 1024
        torch.manual_seed(1234)
        scores = torch.rand(num_tokens, num_experts, device="cuda")
        routing_map = torch.zeros_like(scores, dtype=torch.bool)
        routing_map.scatter_(1, torch.topk(scores, topk, dim=1).indices, True)
        hidden = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")

        def dispatch(fp8, in_fp8_context, deterministic_mode=False):
            model_config = TransformerConfig(
                deterministic_mode=deterministic_mode,
                num_layers=1,
                hidden_size=hidden_size,
                num_attention_heads=8,
                num_moe_experts=num_experts,
                moe_router_topk=topk,
                moe_token_dispatcher_type="flex",
                moe_flex_dispatcher_backend="hybridep",
                moe_expert_rank_capacity_factor=4.0,
                moe_grouped_gemm=True,
                use_transformer_engine_op_fuser=True,
                add_bias_linear=False,
                fp8=fp8,
                fp8_recipe="mxfp8",
                bf16=True,
                params_dtype=torch.bfloat16,
                moe_hybridep_ep1_quantized_dispatch=True,
            )
            manager = _HybridEPManager(group, num_experts, num_experts, model_config)
            manager.setup_metadata(routing_map, scores * routing_map)
            with get_fp8_context(model_config) if in_fp8_context else nullcontext():
                dispatched = manager.dispatch(hidden)
            return dispatched, manager.handle

        dispatched, handle = dispatch("e4m3", in_fp8_context=True)
        assert isinstance(dispatched, GroupedTensor)
        assert isinstance(handle, fused_a2a._LocalQuantizedHandle) and handle.quantize_combine_grad
        dispatched, handle = dispatch("hybrid", in_fp8_context=True)
        assert isinstance(dispatched, GroupedTensor)
        assert isinstance(handle, fused_a2a._LocalQuantizedHandle)
        assert not handle.quantize_combine_grad
        dispatched, handle = dispatch("e4m3", in_fp8_context=True, deterministic_mode=True)
        assert isinstance(dispatched, GroupedTensor)
        assert isinstance(handle, fused_a2a._LocalQuantizedHandle)
        assert not handle.quantize_combine_grad
        dispatched, handle = dispatch("e4m3", in_fp8_context=False)
        assert not isinstance(dispatched, GroupedTensor)
        assert dispatched.dtype == torch.bfloat16
        assert not isinstance(handle, fused_a2a._LocalQuantizedHandle)
        torch.cuda.synchronize()
    finally:
        reset_hybrid_ep_buffer()
        Utils.destroy_model_parallel()


@pytest.mark.skipif(
    not is_deep_ep_v2_available() and not is_hybrid_ep_available() and not is_nccl_ep_available(),
    reason="Deep EP v2, Hybrid EP and NCCL EP are not available",
)
class TestFlexDispatcher:
    def setup_method(self, method):
        pass

    def teardown_method(self, method):
        reset_hybrid_ep_buffer()
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.parametrize("routing_map_mode", ["bool", "indices"])
    @pytest.mark.parametrize("moe_router_fusion", [True, False])
    def test_hybridep_routing_map_modes_forward_backward(self, routing_map_mode, moe_router_fusion):
        """With router fusion the router hands HybridEP dense ids directly; without it the router
        emits a bool map and indices mode must rebuild the ids from that map (the test helper's
        uniform full-width probs would otherwise select unrouted experts)."""
        if not is_hybrid_ep_available():
            pytest.skip("Hybrid EP is not available")
        if routing_map_mode == "indices" and not HAVE_HYBRIDEP_DENSE_ROUTING:
            pytest.skip("Dense HybridEP routing API is not available")
        if (
            routing_map_mode == "indices"
            and moe_router_fusion
            and not fused_topk_with_score_function_supports_topk_indices
        ):
            pytest.skip("Dense TE fused top-k routing API is not available")

        container = MoEModelTestContainer(
            tp_size=1,
            ep_size=8,
            pp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="flex",
            moe_router_fusion=moe_router_fusion,
            moe_flex_dispatcher_backend="hybridep",
            moe_hybridep_routing_map_mode=routing_map_mode,
            hidden_size=1024,
            test_dtype=torch.bfloat16,
        )
        manager = container.moe_layer.token_dispatcher._comm_manager
        assert isinstance(manager, _HybridEPManager)
        for _ in range(2):
            container.dispatcher_dropless_test()
            assert manager.routing_map is None
            assert manager.topk_idx is None
            assert manager.token_probs is None
            assert manager.dispatched_probs is None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    def test_dense_required_backend_forward_backward(self):
        if not is_nccl_ep_available():
            pytest.skip("NCCL EP is not available")
        if not fused_topk_with_score_function_supports_topk_indices:
            pytest.skip("Dense TE routing output is not available")

        container = MoEModelTestContainer(
            tp_size=1,
            ep_size=8,
            pp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="flex",
            moe_router_fusion=True,
            moe_flex_dispatcher_backend="ncclep",
            hidden_size=1024,
            test_dtype=torch.bfloat16,
        )
        container.dispatcher_dropless_test()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.parametrize("tp_size,ep_size", [(1, 8), (8, 1), (4, 2)])
    @pytest.mark.parametrize("permute_fusion", permute_fusion_params)
    @pytest.mark.parametrize("moe_flex_dispatcher_backend", ["deepepv2", "hybridep", "ncclep"])
    @pytest.mark.parametrize("moe_permute_fusion_into_hybridep", [True, False])
    def test_forward_backward(
        self,
        tp_size,
        ep_size,
        permute_fusion,
        moe_flex_dispatcher_backend,
        moe_permute_fusion_into_hybridep,
    ):
        if moe_flex_dispatcher_backend == "deepepv2" and not is_deep_ep_v2_available():
            pytest.skip("Deep EP v2 is not available")
        if moe_flex_dispatcher_backend == "hybridep" and not is_hybrid_ep_available():
            pytest.skip("Hybrid EP is not available")
        if moe_flex_dispatcher_backend == "ncclep" and not is_nccl_ep_available():
            pytest.skip("NCCL EP is not available")
        if moe_permute_fusion_into_hybridep:
            if permute_fusion or moe_flex_dispatcher_backend != "hybridep":
                pytest.skip(
                    "moe_permute_fusion_into_hybridep skipped because permute_fusion or hybridep is not set"
                )
        if permute_fusion:
            config.ENABLE_EXPERIMENTAL = True
        container = MoEModelTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="flex",
            moe_permute_fusion=permute_fusion,
            hidden_size=1024,
            moe_flex_dispatcher_backend=moe_flex_dispatcher_backend,
            moe_permute_fusion_into_hybridep=moe_permute_fusion_into_hybridep,
            test_dtype=torch.bfloat16,
        )
        container.dispatcher_dropless_test()
        # reset experimental flag to False
        config.ENABLE_EXPERIMENTAL = False

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.skipif(
        not is_op_fuser_available(), reason="op-fuser (static-shape/zero-copy) needs TE>=2.14"
    )
    @pytest.mark.internal
    @pytest.mark.timeout(120)
    @pytest.mark.parametrize("tp_size,ep_size", [(1, 8)])
    @pytest.mark.parametrize(
        "variant", ["zero_copy", pytest.param("mxfp8_wire", marks=pytest.mark.launch_on_gb200)]
    )
    def test_forward_backward_variant_parity(self, tp_size, ep_size, variant):
        # The op-fuser needs tp=1 and a SwiGLU activation. Parity: the variant IO path must match
        # the plain staged/eager path.
        # zero_copy requires a capacity factor (fixed symm buffers), which requires BOTH op-fuser
        # and grouped_gemm; bf16 so no fp8/Blackwell dependency.
        # mxfp8_wire runs eager (the validated fp8-wire mode) and needs a TE build with EpBuffer
        # quant recipes plus MXFP8 hardware.
        if variant == "zero_copy" and not is_nccl_ep_zero_copy_available():
            pytest.skip("NCCL EP zero-copy TE API is not available")
        if variant == "mxfp8_wire" and not is_nccl_ep_fp8_dispatch_available():
            pytest.skip("NCCL EP MXFP8 wire needs EpBuffer quant-recipe support and MXFP8 hardware")
        container = MoEModelTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="ncclep",
            moe_grouped_gemm=True,
            use_transformer_engine_op_fuser=True,
            gated_linear_unit=True,
            activation_func=F.silu,
            # ncclep sizes a per-rank recv buffer from this and overflow HARD-TRAPS; size generously.
            moe_expert_rank_capacity_factor=8.0 if variant == "zero_copy" else None,
            hidden_size=1024,
            test_dtype=torch.bfloat16,
        )
        container.moe_layer_variant_parity_test(variant)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.timeout(120)
    @pytest.mark.parametrize("tp_size,ep_size", [(1, 8)])
    def test_ncclep_thd_uneven_tokens(self, tp_size, ep_size):
        if not is_nccl_ep_available():
            pytest.skip("NCCL EP is not available")
        seq_length = 256
        container = MoEModelTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="ncclep",
            hidden_size=1024,
            test_dtype=torch.bfloat16,
            max_seq_length_per_sample=seq_length,
        )
        container.dispatcher_thd_uneven_tokens_test(seq_length)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.timeout(120)
    @pytest.mark.parametrize("tp_size,ep_size", [(1, 8)])
    def test_ncclep_thd_parity_vs_alltoall(self, monkeypatch, tp_size, ep_size):
        # NCCL EP carries bf16 (or MXFP8) payloads only, so the comparison runs in bf16. In
        # eager mode the pull-push EM mode builds its expert-major slot map with the
        # order-preserving routing-map scan, so every received row has a fixed slot and the
        # comparison is bit-exact. The default local-permute mode builds the map in-kernel
        # with atomic per-expert cursors, so the row order inside an expert zone depends on
        # scheduling and the token-reduced weight grads can drift by one bf16 ulp.
        if not is_nccl_ep_available():
            pytest.skip("NCCL EP is not available")
        monkeypatch.setenv("NCCL_EP_HT_EM_PULL_PUSH", "1")
        rtol = atol = 0.0
        test_dtype = torch.bfloat16
        container = MoEModelTestContainer(
            tp_size=tp_size,
            ep_size=ep_size,
            pp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            # The reference sees only the valid rows; an aux loss would make the router grads
            # depend on the token count rather than on the dispatcher.
            moe_aux_loss_coeff=0.0,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="ncclep",
            hidden_size=1024,
            test_dtype=test_dtype,
            max_seq_length_per_sample=256,
        )
        container.dispatcher_thd_parity_vs_alltoall_test(rtol=rtol, atol=atol)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.skipif(
        not is_op_fuser_available(), reason="op-fuser (static-shape/zero-copy) needs TE>=2.14"
    )
    @pytest.mark.launch_on_gb200  # MXFP8 hardware: only the GB200 lane runs it
    @pytest.mark.internal
    @pytest.mark.parametrize("local_combine", [False, True])
    # 'hybrid' (E4M3 forward, E5M2 gradients) is the format of the gpt-oss VR200 target; there
    # the combine backward keeps HybridEP's bf16 gradient rows.
    @pytest.mark.parametrize("fp8", ["e4m3", "hybrid"])
    def test_hybridep_ep1_quantized_dispatch_parity(self, local_combine, fp8):
        if not is_hybrid_ep_available():
            pytest.skip("Hybrid EP is not available")
        if not is_te_row_gather_group_quantize_available():
            pytest.skip("TE row-gather group_quantize or MXFP8 hardware is not available")
        if local_combine and not fused_a2a.HAVE_TE_MOE_UNPERMUTE:
            pytest.skip("TE's moe_unpermute is not available")
        container = MoEModelTestContainer(
            tp_size=1,
            ep_size=1,
            pp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            moe_grouped_gemm=True,
            use_transformer_engine_op_fuser=True,
            gated_linear_unit=True,
            activation_func=F.silu,
            # 256 tokens x top-2 over 8 experts padded to 256 rows each needs up to 2048 rows.
            moe_expert_rank_capacity_factor=8.0,
            fp8=fp8,
            fp8_recipe="mxfp8",
            hidden_size=1024,
            test_dtype=torch.bfloat16,
        )
        container.hybridep_ep1_quantized_dispatch_parity_test(local_combine=local_combine)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.skipif(
        not is_op_fuser_available(), reason="op-fuser (static-shape/zero-copy) needs TE>=2.14"
    )
    @pytest.mark.launch_on_gb200  # MXFP8 hardware: only the GB200 lane runs it
    @pytest.mark.internal
    @pytest.mark.parametrize("quantized_dispatch", [False, True])
    @pytest.mark.parametrize("fp8", ["e4m3", "hybrid"])
    def test_hybridep_ep1_fused_residual_add_parity(self, quantized_dispatch, fp8):
        if not is_hybrid_ep_available():
            pytest.skip("Hybrid EP is not available")
        if not is_te_row_gather_group_quantize_available():
            pytest.skip("TE row-gather group_quantize or MXFP8 hardware is not available")
        if not fused_a2a.HAVE_TE_MOE_UNPERMUTE_RESIDUAL:
            pytest.skip("TE's moe_unpermute with a residual is not available")
        container = MoEModelTestContainer(
            tp_size=1,
            ep_size=1,
            pp_size=1,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="aux_loss",
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            moe_grouped_gemm=True,
            use_transformer_engine_op_fuser=True,
            gated_linear_unit=True,
            activation_func=F.silu,
            moe_expert_rank_capacity_factor=8.0,
            fp8=fp8,
            fp8_recipe="mxfp8",
            hidden_size=1024,
            test_dtype=torch.bfloat16,
        )
        container.hybridep_ep1_fused_residual_add_parity_test(quantized_dispatch=quantized_dispatch)
