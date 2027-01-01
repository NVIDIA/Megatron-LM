# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Determinism and storage checks for the sparse student normalization."""

import pytest
import torch

from megatron.core.ops.loss.sparse_logprobs import sparse_logprobs
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.single_rank,
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_sparse_logprobs(dtype: torch.dtype) -> None:
    """Cover uneven blocks, clamped off-shard slots and the local normalization term."""
    seeded()
    x = torch.randn(1025, 2, 513, device="cuda", dtype=dtype, requires_grad=True)
    ids = torch.arange(8, device="cuda").expand(1025, 2, -1).clone()
    ids[..., -2:] = 0
    grad = torch.randn(ids.shape, device="cuda")
    grad[..., -2:] = 0

    def run(logits):
        return sparse_logprobs(logits, ids, 1, None)

    assert_replays_bit_exact(run, (x,), grad_outputs={"out": grad}, contention=True)
    original = x.detach().clone()
    ref = x.float().log_softmax(-1).gather(-1, ids)
    expected = torch.autograd.grad(ref, x, grad)[0]
    saved = []

    def pack(tensor):
        saved.append((tensor.shape, tensor.data_ptr()))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        actual = run(x)
    # Only the original logits may be retained at vocabulary width.
    assert [ptr for shape, ptr in saved if shape == x.shape] == [x.data_ptr()]
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(torch.autograd.grad(actual, x, grad)[0], expected)
    assert torch.equal(x, original)
