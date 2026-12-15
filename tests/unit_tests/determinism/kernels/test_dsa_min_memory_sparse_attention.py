# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the DSA min-memory Triton sparse attention forward (value sum included)."""

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.dsa_min_memory_triton import (
    HAVE_TRITON,
    triton_sparse_attention_tile,
)
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available() or not HAVE_TRITON, reason="CUDA Triton only"),
    pytest.mark.single_rank,
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_sparse_attention_tile_replay(dtype):
    """Repeated launches on the same inputs write the same bytes, as the value sum is a fixed order.

    The inputs select keys past some queries' positions, which the kernel masks.
    """
    seeded()
    device = torch.device("cuda")
    query_len, key_len, batch_size = 48, 512, 2
    num_heads, num_groups, head_dim, value_dim, topk = 8, 2, 128, 128, 256
    q_start = key_len - query_len
    query = torch.randn(query_len, batch_size, num_heads, head_dim, device=device).to(dtype)
    key = torch.randn(key_len, batch_size, num_groups, head_dim, device=device).to(dtype)
    value = torch.randn(key_len, batch_size, num_groups, value_dim, device=device).to(dtype)
    positions = q_start + torch.arange(query_len, device=device).view(1, query_len, 1)
    topk_indices = (torch.rand(batch_size, query_len, topk, device=device) * (positions + 1)).long()
    topk_indices[..., -2:] = (positions + 1 + torch.arange(2, device=device)).clamp(max=key_len - 1)

    def attend(query, key, value, topk_indices):
        out = triton_sparse_attention_tile(query, key, value, topk_indices, head_dim**-0.5, q_start)
        assert out is not None, "the Triton sparse attention path declined these inputs"
        return out

    assert_replays_bit_exact(
        attend,
        dict(query=query, key=key, value=value, topk_indices=topk_indices),
        backward=False,
        contention=True,
        what=f"DSA min-memory sparse attention forward ({dtype})",
    )
