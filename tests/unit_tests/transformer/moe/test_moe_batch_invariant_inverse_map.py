# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU unit tests for MoE batch-invariant inverse permutation map construction."""

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.transformer.moe import batch_invariant
from megatron.core.transformer.moe.batch_invariant import build_inverse_permutation_map
from megatron.core.transformer.moe.moe_utils import permute


def _reference_inverse_map(routing_map: torch.Tensor, num_out_tokens: int) -> torch.Tensor:
    """Reference row/expert inverse map built directly from active routing_map entries."""
    num_tokens, num_experts = routing_map.shape
    topk = num_out_tokens // num_tokens if num_tokens > 0 else 0
    inverse_rows = torch.full((num_tokens, topk), -1, dtype=torch.long)
    inverse_experts = torch.full((num_tokens, topk), -1, dtype=torch.long)

    routing_t = routing_map.bool().T.contiguous()
    flat_order = routing_t.reshape(-1).argsort(descending=True, stable=True)
    row_id = 0
    for flat_idx in flat_order.tolist():
        expert = flat_idx // num_tokens
        token = flat_idx % num_tokens
        if not bool(routing_map[token, expert]):
            continue
        slot = int(routing_map[token, :expert].bool().sum().item())
        inverse_rows[token, slot] = row_id
        inverse_experts[token, slot] = expert
        row_id += 1
    return torch.stack((inverse_rows, inverse_experts), dim=0)


def test_inactive_trailing_tokens_do_not_corrupt_active_tokens(monkeypatch):
    """Masked/padded tokens with 0 routes must not wrap -1 or overwrite active slots."""
    monkeypatch.setattr(batch_invariant, "get_batch_invariant_collective", lambda: "ordered")
    prev_ep = parallel_state.get_expert_model_parallel_world_size()
    parallel_state.set_expert_model_parallel_world_size(1)
    try:
        routing_map = torch.tensor(
            [
                [True, False, True, False],
                [False, True, False, True],
                [False, False, False, False],
                [False, False, False, False],
            ],
            dtype=torch.bool,
        )
        num_tokens = 4
        topk = 2
        tokens = torch.arange(1, num_tokens + 1, dtype=torch.float32).unsqueeze(1).expand(-1, 4)
        tokens = tokens.clone()
        probs = torch.where(routing_map, 1.0, 0.0)

        permuted_tokens, permuted_probs, _, inverse_map, _ = permute(
            tokens,
            routing_map,
            probs=probs,
            num_out_tokens=num_tokens * topk,
            return_batch_invariant_inverse_map=True,
        )
        expected = _reference_inverse_map(routing_map, num_tokens * topk)
        assert torch.equal(inverse_map, expected)

        # Verify each active token recovers only its routed expert contributions and
        # inactive tokens produce zero without contaminating active tokens.
        expert_values = permuted_tokens + permuted_probs.unsqueeze(-1) * 10.0
        restored = batch_invariant.unpermute(
            expert_values,
            restore_shape=tokens.shape,
            probs=None,
            num_experts=routing_map.size(1),
            inverse_map=inverse_map,
        )
        assert torch.allclose(restored[0], (tokens[0] + 10.0) * 2.0)
        assert torch.allclose(restored[1], (tokens[1] + 10.0) * 2.0)
        assert torch.equal(restored[2], torch.zeros_like(tokens[2]))
        assert torch.equal(restored[3], torch.zeros_like(tokens[3]))
    finally:
        parallel_state.set_expert_model_parallel_world_size(prev_ep)


def test_partially_routed_and_mixed_active_counts_match_reference_and_unpermute(monkeypatch):
    """Tokens with fewer than topk active experts keep exact slots and exact unpermute outputs."""
    monkeypatch.setattr(batch_invariant, "get_batch_invariant_collective", lambda: "ordered")
    prev_ep = parallel_state.get_expert_model_parallel_world_size()
    parallel_state.set_expert_model_parallel_world_size(2)
    try:
        routing_map = torch.tensor(
            [
                [True, False, True, False, True, False],  # 3 active == topk
                [False, True, False, False, False, False],  # 1 active < topk
                [False, False, False, True, False, False],  # 1 active < topk (high expert)
                [False, False, False, False, False, False],  # 0 active (padded)
                [True, True, False, False, False, False],  # 2 active < topk
            ],
            dtype=torch.bool,
        )
        num_tokens, num_experts = routing_map.shape
        hidden = 8
        topk = 3
        num_out_tokens = num_tokens * topk

        gen = torch.Generator().manual_seed(42)
        tokens = torch.randn(num_tokens, hidden, generator=gen)
        probs = torch.where(routing_map, torch.rand(num_tokens, num_experts, generator=gen), 0.0)

        permuted_tokens, permuted_probs, sorted_indices, inverse_map, _ = permute(
            tokens,
            routing_map,
            probs=probs,
            num_out_tokens=num_out_tokens,
            return_batch_invariant_inverse_map=True,
        )
        expected_map = _reference_inverse_map(routing_map, num_out_tokens)
        assert torch.equal(inverse_map, expected_map)

        # Verify unfilled slots stay -1 and every active slot points back to the right (token, expert).
        inv_rows, inv_experts = inverse_map[0], inverse_map[1]
        assert (inv_rows >= 0).sum().item() == int(routing_map.sum().item())
        for token in range(num_tokens):
            for slot in range(topk):
                row = int(inv_rows[token, slot].item())
                expert = int(inv_experts[token, slot].item())
                if row == -1:
                    assert expert == -1
                else:
                    assert bool(routing_map[token, expert])
                    assert torch.equal(permuted_tokens[row], tokens[token])

        # Distinct expert biases per row ensure any wrong row/expert immediately fails unpermute.
        row_scale = torch.arange(1, num_out_tokens + 1, dtype=torch.float32).unsqueeze(1)
        expert_outputs = permuted_tokens * row_scale + permuted_probs.unsqueeze(-1)

        restored = batch_invariant.unpermute(
            expert_outputs,
            restore_shape=tokens.shape,
            probs=probs,
            num_experts=num_experts,
            inverse_map=inverse_map,
        )
        ref_outputs = torch.zeros_like(tokens)
        for token in range(num_tokens):
            for expert in range(num_experts):
                if bool(routing_map[token, expert]):
                    slot = int(routing_map[token, :expert].bool().sum().item())
                    row = int(expected_map[0, token, slot].item())
                    ref_outputs[token] += expert_outputs[row] * probs[token, expert]
        torch.testing.assert_close(restored, ref_outputs)
    finally:
        parallel_state.set_expert_model_parallel_world_size(prev_ep)


def test_all_inactive_empty_tokens_and_oversized_static_budget():
    """All-False routing, empty token batches, and oversized static budgets produce -1 maps."""
    all_false = torch.zeros(3, 5, dtype=torch.bool)
    inv_all_false = build_inverse_permutation_map(
        all_false,
        torch.arange(6, dtype=torch.long),
        torch.zeros(6, dtype=torch.long),
        num_out_tokens=6,
    )
    assert inv_all_false.shape == (2, 3, 2)
    assert torch.equal(inv_all_false, torch.full((2, 3, 2), -1, dtype=torch.long))

    # Non-bool int routing_map works identically:
    # flat_sorted = [0, 2, 1, 3] -> row0=(e0,t0 active), row1=(e1,t0 active),
    # row2=(e0,t1 inactive), row3=(e1,t1 inactive).
    int_map = torch.tensor([[1, 1, 0], [0, 0, 0]], dtype=torch.int64)
    flat_sorted = torch.tensor([0, 2, 1, 3], dtype=torch.long)
    sorted_indices = flat_sorted % 2
    inv_int = build_inverse_permutation_map(int_map, flat_sorted, sorted_indices, num_out_tokens=4)
    assert torch.equal(inv_int[0], torch.tensor([[0, 1], [-1, -1]]))
    assert torch.equal(inv_int[1], torch.tensor([[0, 1], [-1, -1]]))

    # Oversized static num_out_tokens (> num_tokens * num_experts) stays safe when flat_sorted
    # is clamped by routing_map.numel().
    inv_oversized = build_inverse_permutation_map(
        int_map, flat_sorted, sorted_indices, num_out_tokens=6
    )
    assert inv_oversized.shape == (2, 2, 3)
    assert torch.equal(inv_oversized[0], torch.tensor([[0, 1, -1], [-1, -1, -1]]))
    assert torch.equal(inv_oversized[1], torch.tensor([[0, 1, -1], [-1, -1, -1]]))

    # Zero tokens (e.g. empty microbatch) does not raise ZeroDivisionError.
    empty_routing = torch.empty((0, 4), dtype=torch.bool)
    inv_empty = build_inverse_permutation_map(
        empty_routing,
        torch.empty((0,), dtype=torch.long),
        torch.empty((0,), dtype=torch.long),
        num_out_tokens=0,
    )
    assert inv_empty.shape == (2, 0, 0)
    assert inv_empty.dtype == torch.long

    with pytest.raises(AssertionError):
        build_inverse_permutation_map(
            empty_routing,
            torch.empty((0,), dtype=torch.long),
            torch.empty((0,), dtype=torch.long),
            num_out_tokens=4,
        )


@pytest.mark.parametrize("seed", range(10))
def test_randomized_sparse_and_dense_routing_maps_match_reference(seed):
    """Randomized fuzz test across dense, partial, and all-inactive routing maps."""
    gen = torch.Generator().manual_seed(seed)
    num_tokens = int(torch.randint(1, 24, (1,), generator=gen).item())
    num_experts = int(torch.randint(2, 16, (1,), generator=gen).item())
    topk = int(torch.randint(1, num_experts + 1, (1,), generator=gen).item())

    routing_map = torch.zeros(num_tokens, num_experts, dtype=torch.bool)
    for token in range(num_tokens):
        # Mix full top-k, partially routed, and completely unrouted tokens.
        k = int(torch.randint(0, topk + 1, (1,), generator=gen).item())
        if k > 0:
            experts = torch.randperm(num_experts, generator=gen)[:k]
            routing_map[token, experts] = True

    num_out_tokens = num_tokens * topk
    routing_t = routing_map.T.contiguous()
    flat_sorted = routing_t.reshape(-1).argsort(descending=True, stable=True)[:num_out_tokens]
    sorted_indices = flat_sorted % num_tokens

    inv_map = build_inverse_permutation_map(
        routing_map, flat_sorted, sorted_indices, num_out_tokens
    )
    expected = _reference_inverse_map(routing_map, num_out_tokens)
    assert torch.equal(inv_map, expected)
