# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Triton helpers for the local (single-rank) HybridEP combine.

Token ``t`` of a single-rank HybridEP dispatch (with ``rdma_to_attn_map[t]`` set) reads dense row
``d = sparse_to_dense_map[t, 0]`` and is routed to the local experts ``e`` with
``dense_to_expert_map[d, e] >= 0``, which is the permuted row of that route.
"""

from unittest.mock import MagicMock

import torch
from packaging import version

from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl

    if version.parse(triton.__version__) < version.parse("3.4.0") and not torch.cuda.is_available():
        HAVE_TRITON = False
    else:
        HAVE_TRITON = tl.constexpr(version.parse(triton.__version__) >= version.parse("2.0.0"))
except ImportError:
    HAVE_TRITON = False

if not HAVE_TRITON:
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()


@triton.jit
def _load_routes(
    tokens,
    token_mask,
    sparse_to_dense_ptr,
    sparse_to_dense_stride,
    rdma_to_attn_ptr,
    dense_to_expert_ptr,
    num_experts: tl.constexpr,
    EXPERTS_POW2: tl.constexpr,
):
    """[BLOCK_T, EXPERTS_POW2] permuted row of every (token, local expert), -1 if not routed."""
    dense_rows = tl.load(
        sparse_to_dense_ptr + tokens.to(tl.int64) * sparse_to_dense_stride,
        mask=token_mask,
        other=-1,
    )
    routed = tl.load(rdma_to_attn_ptr + tokens, mask=token_mask, other=0) != 0
    routed = routed & (dense_rows >= 0)
    experts = tl.arange(0, EXPERTS_POW2)
    return tl.load(
        dense_to_expert_ptr + dense_rows.to(tl.int64)[:, None] * num_experts + experts[None, :],
        mask=routed[:, None] & (experts[None, :] < num_experts),
        other=-1,
    )


@triton.jit
def _hybridep_local_row_id_map_kernel(
    sparse_to_dense_ptr,
    sparse_to_dense_stride,
    rdma_to_attn_ptr,
    dense_to_expert_ptr,
    row_id_map_ptr,
    num_tokens,
    num_experts: tl.constexpr,
    EXPERTS_POW2: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    sources = _load_routes(
        tokens,
        token_mask,
        sparse_to_dense_ptr,
        sparse_to_dense_stride,
        rdma_to_attn_ptr,
        dense_to_expert_ptr,
        num_experts,
        EXPERTS_POW2,
    )
    experts = tl.arange(0, EXPERTS_POW2)
    active = sources >= 0
    # Compact the active experts to the front, keeping the ascending expert order.
    slot = tl.cumsum(active.to(tl.int32), axis=1) - 1
    row_base = row_id_map_ptr + tokens.to(tl.int64)[:, None] * (2 * num_experts + 1)
    store_mask = active & token_mask[:, None]
    tl.store(row_base + slot, sources, mask=store_mask)
    tl.store(
        row_base + num_experts + slot,
        tl.broadcast_to(experts[None, :], (BLOCK_T, EXPERTS_POW2)),
        mask=store_mask,
    )
    num_routed = tl.sum(active.to(tl.int32), axis=1)
    tl.store(
        row_id_map_ptr + tokens.to(tl.int64) * (2 * num_experts + 1) + 2 * num_experts,
        num_routed,
        mask=token_mask,
    )


@triton.jit
def _hybridep_local_combine_probs_kernel(
    sparse_to_dense_ptr,
    sparse_to_dense_stride,
    rdma_to_attn_ptr,
    dense_to_expert_ptr,
    permuted_probs_ptr,
    probs_ptr,
    num_tokens,
    num_experts: tl.constexpr,
    EXPERTS_POW2: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    sources = _load_routes(
        tokens,
        token_mask,
        sparse_to_dense_ptr,
        sparse_to_dense_stride,
        rdma_to_attn_ptr,
        dense_to_expert_ptr,
        num_experts,
        EXPERTS_POW2,
    )
    experts = tl.arange(0, EXPERTS_POW2)
    active = sources >= 0
    routed_probs = tl.load(permuted_probs_ptr + sources.to(tl.int64), mask=active, other=0.0)
    # HybridEP's combine adds the probabilities to a +0 accumulator, which turns -0 into +0.
    routed_probs = tl.where(active, routed_probs + 0.0, 0.0)
    tl.store(
        probs_ptr + tokens.to(tl.int64)[:, None] * num_experts + experts[None, :],
        routed_probs,
        mask=token_mask[:, None] & (experts[None, :] < num_experts),
    )


def _check_handle_maps(sparse_to_dense_map, rdma_to_attn_map, dense_to_expert_map, num_tokens):
    assert HAVE_TRITON, "the local HybridEP combine requires Triton"
    assert sparse_to_dense_map.dtype == torch.int32 and dense_to_expert_map.dtype == torch.int32
    assert sparse_to_dense_map.size(0) >= num_tokens
    assert rdma_to_attn_map.is_contiguous() and rdma_to_attn_map.numel() >= num_tokens
    assert dense_to_expert_map.is_contiguous()
    num_experts = dense_to_expert_map.size(1)
    experts_pow2 = triton.next_power_of_2(num_experts)
    return num_experts, experts_pow2, max(1, 2048 // experts_pow2)


def fused_hybridep_local_row_id_map(
    sparse_to_dense_map: torch.Tensor,
    rdma_to_attn_map: torch.Tensor,
    dense_to_expert_map: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Build TE's mask-map ``row_id_map`` for the tokens of a single-rank HybridEP dispatch.

    Per token, the output lists the routed permuted rows (entries ``[0, n)``) and their local
    expert ids (entries ``[E, E + n)``), both in ascending expert order, and ``n`` (entry
    ``2 * E``). Entries ``[n, E)`` and ``[E + n, 2 * E)`` are left unset; TE's permutation kernels
    read only the first ``n``.

    Args:
        sparse_to_dense_map (torch.Tensor): int32 ``[>= num_tokens, 1]`` (HybridEP handle[0]).
        rdma_to_attn_map (torch.Tensor): bool, ``>= num_tokens`` elements (HybridEP handle[1]).
        dense_to_expert_map (torch.Tensor): int32 ``[num_dense_rows, E]`` (HybridEP handle[6]).
        num_tokens (int): Number of token slots (HybridEP handle[8]).

    Returns:
        torch.Tensor: int32 ``row_id_map`` of shape ``[num_tokens, 2 * E + 1]``.
    """
    num_experts, experts_pow2, block_t = _check_handle_maps(
        sparse_to_dense_map, rdma_to_attn_map, dense_to_expert_map, num_tokens
    )
    row_id_map = torch.empty(
        (num_tokens, 2 * num_experts + 1), dtype=torch.int32, device=dense_to_expert_map.device
    )
    if num_tokens > 0:
        _hybridep_local_row_id_map_kernel[(triton.cdiv(num_tokens, block_t),)](
            sparse_to_dense_map,
            sparse_to_dense_map.stride(0),
            rdma_to_attn_map.reshape(-1),
            dense_to_expert_map,
            row_id_map,
            num_tokens,
            num_experts=num_experts,
            EXPERTS_POW2=experts_pow2,
            BLOCK_T=block_t,
        )
    return row_id_map


def fused_hybridep_local_combine_probs(
    permuted_probs: torch.Tensor,
    sparse_to_dense_map: torch.Tensor,
    rdma_to_attn_map: torch.Tensor,
    dense_to_expert_map: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Gather permuted probabilities back to ``[num_tokens, E]`` as HybridEP's combine does.

    ``out[t, e] = permuted_probs[row] + 0.0`` for every route of token ``t`` to local expert ``e``
    (the ``+ 0.0`` turns -0 into +0, as HybridEP's +0 accumulator does), and +0 elsewhere.

    Args:
        permuted_probs (torch.Tensor): fp32 ``[num_permuted_tokens]``.
        sparse_to_dense_map, rdma_to_attn_map, dense_to_expert_map, num_tokens: as in
            ``fused_hybridep_local_row_id_map``.

    Returns:
        torch.Tensor: fp32 ``[num_tokens, E]``.
    """
    num_experts, experts_pow2, block_t = _check_handle_maps(
        sparse_to_dense_map, rdma_to_attn_map, dense_to_expert_map, num_tokens
    )
    assert permuted_probs.dtype == torch.float32 and permuted_probs.is_contiguous()
    probs = torch.empty(
        (num_tokens, num_experts), dtype=torch.float32, device=permuted_probs.device
    )
    if num_tokens > 0:
        _hybridep_local_combine_probs_kernel[(triton.cdiv(num_tokens, block_t),)](
            sparse_to_dense_map,
            sparse_to_dense_map.stride(0),
            rdma_to_attn_map.reshape(-1),
            dense_to_expert_map,
            permuted_probs,
            probs,
            num_tokens,
            num_experts=num_experts,
            EXPERTS_POW2=experts_pow2,
            BLOCK_T=block_t,
        )
    return probs
