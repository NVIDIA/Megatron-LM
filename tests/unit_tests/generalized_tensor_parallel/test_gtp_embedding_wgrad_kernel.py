# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The CuTe DSL embedding wgrad kernel is bitwise ATen's ``embedding_dense_backward``.

``write_rows_`` writes the whole table grad into a buffer holding stale rows: hit rows get the
fp32 segment sum in ATen's partial-sum order, the rest zeros. ATen's sorting backward (more than
3072 indices, the path a training microbatch takes) is the reference. Random calls cover hot ids
(segments longer than one partial sum), bf16 / fp32, row widths on and off the tuned config,
and NaN / Inf / signed-zero values.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="The embedding wgrad kernel needs an SM100+ GPU",
)

kernels = pytest.importorskip(
    "megatron.core.tensor_parallel.gtp_embedding_wgrad_kernel",
    reason="The embedding wgrad kernel needs nvidia-cutlass-dsl",
)


def _bits(t):
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    """Bit-identical, except that any NaN equals any NaN (payloads are not compared)."""
    differ = _bits(a) != _bits(b)
    return not bool((differ & ~(torch.isnan(a) & torch.isnan(b))).any())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("h", [8, 24, 2048, 10240])
@pytest.mark.parametrize("hot", [3, 64, 4096])
def test_write_rows_is_bitwise_embedding_dense_backward(dtype, h, hot):
    """Few hot ids make segments of hundreds of rows (many partial sums)."""
    gen = torch.Generator(device="cpu").manual_seed(h * 7 + hot)
    n, vocab = 4096, 5000
    ids = torch.randint(0, hot, (n,), generator=gen).cuda()
    grad = torch.randn(n, h, generator=gen)
    grad *= torch.pow(10.0, torch.randint(-4, 4, (n, 1), generator=gen).float())
    grad[0, 0] = -0.0
    grad = grad.to(dtype).cuda()
    expected = torch.ops.aten.embedding_dense_backward(grad, ids, vocab, -1, False)
    stale = torch.randn(vocab, h, generator=gen).to(dtype).cuda()
    perm, offs = kernels.segments(ids, vocab)
    kernels.write_rows_(grad, perm, offs, stale)
    assert _same(stale, expected)


def test_nonfinite_values_propagate_like_aten():
    n, vocab, h = 4096, 300, 2048
    ids = torch.randint(0, 20, (n,)).cuda()
    grad = torch.randn(n, h).to(torch.bfloat16).cuda()
    grad[5, 7] = float("nan")
    grad[9, 3] = float("inf")
    grad[11, 3] = float("-inf")
    expected = torch.ops.aten.embedding_dense_backward(grad, ids, vocab, -1, False)
    out = torch.full((vocab, h), 3.0, dtype=torch.bfloat16, device="cuda")
    perm, offs = kernels.segments(ids, vocab)
    kernels.write_rows_(grad, perm, offs, out)
    assert _same(out, expected)


def test_odd_row_count_and_a_single_row():
    """Row counts the two-rows-per-iteration layout does not divide, and a one-row table."""
    for vocab in (1, 7, 4099):
        ids = torch.randint(0, vocab, (4096,)).cuda()
        grad = torch.randn(4096, 24).to(torch.bfloat16).cuda()
        expected = torch.ops.aten.embedding_dense_backward(grad, ids, vocab, -1, False)
        out = torch.randn(vocab, 24).to(torch.bfloat16).cuda()
        perm, offs = kernels.segments(ids, vocab)
        kernels.write_rows_(grad, perm, offs, out)
        assert _same(out, expected), vocab


def test_unsupported_calls():
    dev = torch.device("cuda")
    grad = torch.empty(16, 2048, dtype=torch.bfloat16, device=dev)
    table = torch.empty(64, 2048, dtype=torch.bfloat16, device=dev)
    assert kernels.supported(grad, table)
    assert not kernels.supported(grad.half(), table), "fp16"
    assert not kernels.supported(grad, torch.empty(64, 2052, dtype=torch.bfloat16, device=dev))
    assert not kernels.supported(grad[:, :2040], table[:, :2040]), "strided rows"
    assert not kernels.supported(
        torch.empty(16, 12, dtype=torch.bfloat16, device=dev),
        torch.empty(64, 12, dtype=torch.bfloat16, device=dev),
    )
