# Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Regression and bit-exact replay tests for unfused ``moe_utils.unpermute`` with ``probs``."""

import pytest
import torch

from megatron.core.transformer.moe.moe_utils import permute, unpermute


def _bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True iff ``a`` and ``b`` have identical shape, dtype, and raw bytes."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.numel() == 0:
        return True
    a_bytes = a.detach().contiguous().reshape(-1).view(torch.uint8)
    b_bytes = b.detach().contiguous().reshape(-1).view(torch.uint8)
    return bool(torch.equal(a_bytes, b_bytes))


def _reference_permute_unpermute_with_truncation(
    tokens: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor, num_out_tokens: int
) -> torch.Tensor:
    """Reference round-trip matching ``permute(..., num_out_tokens)`` + ``unpermute``."""
    num_tokens, _ = routing_map.shape
    flat_map = routing_map.bool().T.contiguous().reshape(-1)
    flat_selected = torch.nonzero(flat_map, as_tuple=False).squeeze(-1)[:num_out_tokens]
    row_indices = flat_selected % num_tokens
    col_indices = flat_selected // num_tokens
    weights = probs[row_indices, col_indices]
    out = torch.zeros_like(tokens)
    if num_out_tokens > 0:
        out.index_add_(0, row_indices, tokens[row_indices] * weights.unsqueeze(-1))
    return out


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("num_out_tokens", [0, 1, 5, 12])
def test_unpermute_roundtrip_with_truncated_num_out_tokens_and_probs(
    deterministic: bool, num_out_tokens: int
):
    """``unpermute(..., probs=probs, routing_map=routing_map)`` must match ``permute``
    when ``num_out_tokens`` truncates ``routing_map`` (token dropping without drop_and_pad)."""
    torch.manual_seed(0)
    tokens = torch.randn(6, 4, dtype=torch.float32)
    probs = torch.randn(6, 4, dtype=torch.float32)
    routing_map = torch.tensor(
        [
            [True, True, False, False],
            [True, False, True, False],
            [False, True, True, False],
            [True, False, False, True],
            [False, True, False, True],
            [True, True, False, False],
        ]
    )
    assert int(routing_map.sum()) == 12

    prev_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        permuted_tokens, _, sorted_indices, _, _ = permute(
            tokens, routing_map, probs=probs, num_out_tokens=num_out_tokens
        )
        actual = unpermute(
            permuted_tokens,
            sorted_indices,
            restore_shape=tokens.shape,
            probs=probs,
            routing_map=routing_map,
        )
    finally:
        torch.use_deterministic_algorithms(prev_deterministic)

    expected = _reference_permute_unpermute_with_truncation(
        tokens, probs, routing_map, num_out_tokens
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("deterministic", [False, True])
def test_unpermute_probs_gradients_with_truncated_num_out_tokens(deterministic: bool):
    """Backward through ``unpermute`` with truncated ``num_out_tokens`` must match the
    exact analytical gradients for both ``tokens`` and ``probs`` (dropped slots get 0)."""
    torch.manual_seed(1)
    tokens = torch.randn(5, 4, dtype=torch.float32, requires_grad=True)
    probs = torch.randn(5, 4, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn(5, 4, dtype=torch.float32)
    routing_map = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, False],
            [False, True, True, True],
            [True, False, True, True],
            [True, True, False, True],
        ]
    )
    num_out_tokens = 6
    assert num_out_tokens < int(routing_map.sum())

    prev_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        permuted_tokens, _, sorted_indices, _, _ = permute(
            tokens, routing_map, probs=probs, num_out_tokens=num_out_tokens
        )
        actual = unpermute(
            permuted_tokens,
            sorted_indices,
            restore_shape=tokens.shape,
            probs=probs,
            routing_map=routing_map,
        )
        actual.backward(grad_out)
    finally:
        torch.use_deterministic_algorithms(prev_deterministic)

    tokens_ref = tokens.detach().clone().requires_grad_(True)
    probs_ref = probs.detach().clone().requires_grad_(True)
    expected = _reference_permute_unpermute_with_truncation(
        tokens_ref, probs_ref, routing_map, num_out_tokens
    )
    expected.backward(grad_out)

    assert tokens.grad is not None
    assert probs.grad is not None
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(tokens.grad, tokens_ref.grad)
    torch.testing.assert_close(probs.grad, probs_ref.grad)
    assert torch.equal(probs.grad[~routing_map], torch.zeros_like(probs.grad[~routing_map]))


def test_unpermute_single_token_backward_nondeterministic():
    """For ``num_out_tokens=1`` with ``deterministic=False``, backward must not hit a
    broadcast shape mismatch and must populate exact ``tokens.grad`` and ``probs.grad``."""
    torch.manual_seed(3)
    tokens = torch.randn(6, 4, dtype=torch.float32, requires_grad=True)
    probs = torch.randn(6, 4, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn(6, 4, dtype=torch.float32)
    routing_map = torch.tensor(
        [
            [True, True, False, False],
            [True, False, True, False],
            [False, True, True, False],
            [True, False, False, True],
            [False, True, False, True],
            [True, True, False, False],
        ]
    )
    num_out_tokens = 1
    assert int(routing_map.sum()) == 12

    prev_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        permuted_tokens, _, sorted_indices, _, _ = permute(
            tokens, routing_map, probs=probs, num_out_tokens=num_out_tokens
        )
        actual = unpermute(
            permuted_tokens,
            sorted_indices,
            restore_shape=tokens.shape,
            probs=probs,
            routing_map=routing_map,
        )
        actual.backward(grad_out)
    finally:
        torch.use_deterministic_algorithms(prev_deterministic)

    tokens_ref = tokens.detach().clone().requires_grad_(True)
    probs_ref = probs.detach().clone().requires_grad_(True)
    expected = _reference_permute_unpermute_with_truncation(
        tokens_ref, probs_ref, routing_map, num_out_tokens
    )
    expected.backward(grad_out)

    assert tokens.grad is not None
    assert probs.grad is not None
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(tokens.grad, tokens_ref.grad)
    torch.testing.assert_close(probs.grad, probs_ref.grad)
    assert int((probs.grad != 0).sum().item()) == 1


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            ([[True, False, False, False], [False, False, False, False]], 2),
            id="1_routed_entry_2_rows",
        ),
        pytest.param(
            (
                [
                    [True, True, False, False],
                    [True, False, True, False],
                    [False, True, True, False],
                    [True, False, False, True],
                    [False, True, False, True],
                    [True, True, False, False],
                ],
                13,
            ),
            id="12_routed_entries_13_rows",
        ),
    ],
)
def test_unpermute_rejects_permuted_tokens_exceeding_routing_map(
    deterministic: bool, case: tuple[list[list[bool]], int]
):
    """``unpermute`` must raise ``ValueError`` when ``permuted_tokens`` has more rows than
    the number of routed entries in ``routing_map`` rather than silently broadcasting."""
    routing_map = torch.tensor(case[0], dtype=torch.bool)
    num_rows = case[1]
    num_routed = int(routing_map.sum().item())

    torch.manual_seed(4)
    permuted_tokens = torch.randn(num_rows, 4, dtype=torch.float32)
    probs = torch.randn(routing_map.shape[0], routing_map.shape[1], dtype=torch.float32)
    sorted_indices = torch.arange(num_rows, dtype=torch.int64) % routing_map.shape[0]

    prev_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        with pytest.raises(
            ValueError,
            match=(
                f"permuted_tokens has {num_rows} rows, exceeding the "
                f"{num_routed} routed entries in routing_map."
            ),
        ):
            unpermute(
                permuted_tokens,
                sorted_indices,
                restore_shape=(routing_map.shape[0], 4),
                probs=probs,
                routing_map=routing_map,
            )
    finally:
        torch.use_deterministic_algorithms(prev_deterministic)


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("num_out_tokens", [0, 1, 5])
def test_unpermute_truncated_replays_bit_exact(deterministic: bool, num_out_tokens: int):
    """Repeated truncated forward and backward runs with identical inputs must be
    byte-for-byte identical for outputs and both ``tokens`` and ``probs`` gradients."""
    torch.manual_seed(5)
    base_tokens = torch.randn(6, 4, dtype=torch.float32)
    base_probs = torch.randn(6, 4, dtype=torch.float32)
    grad_out = torch.randn(6, 4, dtype=torch.float32)
    routing_map = torch.tensor(
        [
            [True, True, False, False],
            [True, False, True, False],
            [False, True, True, False],
            [True, False, False, True],
            [False, True, False, True],
            [True, True, False, False],
        ]
    )
    assert num_out_tokens < int(routing_map.sum())

    prev_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        replays = []
        for _ in range(2):
            tokens = base_tokens.clone().requires_grad_(True)
            probs = base_probs.clone().requires_grad_(True)
            permuted_tokens, _, sorted_indices, _, _ = permute(
                tokens, routing_map, probs=probs, num_out_tokens=num_out_tokens
            )
            out = unpermute(
                permuted_tokens,
                sorted_indices,
                restore_shape=base_tokens.shape,
                probs=probs,
                routing_map=routing_map,
            )
            out.backward(grad_out)
            assert tokens.grad is not None
            assert probs.grad is not None
            replays.append((out.detach().clone(), tokens.grad.clone(), probs.grad.clone()))
    finally:
        torch.use_deterministic_algorithms(prev_deterministic)

    (out_0, tokens_grad_0, probs_grad_0), (out_1, tokens_grad_1, probs_grad_1) = replays
    assert _bytes_equal(out_0, out_1)
    assert _bytes_equal(tokens_grad_0, tokens_grad_1)
    assert _bytes_equal(probs_grad_0, probs_grad_1)


@pytest.mark.parametrize("map_dtype", [torch.bool, torch.uint8, torch.int32, torch.int64])
def test_unpermute_accepts_non_bool_routing_map_with_probs(map_dtype: torch.dtype):
    """``unpermute(..., probs=probs)`` must accept integer ``routing_map`` just like ``permute``."""
    torch.manual_seed(2)
    tokens = torch.randn(4, 6, dtype=torch.float32)
    probs = torch.randn(4, 4, dtype=torch.float32)
    routing_map_bool = torch.tensor(
        [
            [True, False, True, False],
            [False, True, True, False],
            [True, True, False, True],
            [False, False, True, True],
        ]
    )
    num_out_tokens = int(routing_map_bool.sum())

    permuted_tokens, _, sorted_indices, _, _ = permute(
        tokens, routing_map_bool.to(map_dtype), probs=probs, num_out_tokens=num_out_tokens
    )
    actual = unpermute(
        permuted_tokens,
        sorted_indices,
        restore_shape=tokens.shape,
        probs=probs,
        routing_map=routing_map_bool.to(map_dtype),
    )
    expected = _reference_permute_unpermute_with_truncation(
        tokens, probs, routing_map_bool, num_out_tokens
    )
    torch.testing.assert_close(actual, expected)
