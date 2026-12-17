# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unit tests for the zero-sync ``torch._grouped_mm`` helper in ``TEGroupedMLP``."""

import pytest
import torch

from megatron.core.transformer.moe.torch_grouped_mm import (
    _accum_main_grad,
    _TorchGroupedLinearFn,
    is_torch_grouped_mm_available,
    tokens_per_expert_to_offsets,
)


def test_tokens_per_expert_to_offsets():
    splits = [0, 3, 0, 5, 2]
    offs_list = tokens_per_expert_to_offsets(splits, torch.device("cpu"))
    assert offs_list.dtype == torch.int32
    assert torch.equal(offs_list, torch.tensor([0, 3, 3, 8, 10], dtype=torch.int32))

    offs_tensor = tokens_per_expert_to_offsets(
        torch.tensor(splits, dtype=torch.int64), torch.device("cpu")
    )
    assert offs_tensor.dtype == torch.int32
    assert torch.equal(offs_tensor, offs_list)


def test_accum_main_grad_contract():
    w = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    dw = torch.ones(4, 4, dtype=torch.bfloat16)
    # Without main_grad attribute, returns dw unchanged.
    assert torch.equal(_accum_main_grad(w, dw), dw)

    # With Megatron DistributedOptimizer main_grad contract, accumulates in-place and returns None.
    w.main_grad = torch.full((4, 4), 2.0, dtype=torch.float32)
    w.grad_added_to_main_grad = False
    res = _accum_main_grad(w, dw)
    assert res is None
    assert w.grad_added_to_main_grad is True
    assert torch.equal(w.main_grad, torch.full((4, 4), 3.0, dtype=torch.float32))


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_torch_grouped_mm_available()),
    reason="Requires CUDA and PyTorch native torch._grouped_mm",
)
@pytest.mark.parametrize(
    "splits",
    [
        [16, 16, 16, 16],
        [0, 1, 7, 0, 15, 0, 33, 0],
        [0, 0, 0, 0],
    ],
)
def test_torch_grouped_linear_fn_parity_cuda(splits):
    dev = torch.device("cuda")
    e_cnt, h_in, h_out = len(splits), 64, 128
    m_tot = sum(splits)
    torch.manual_seed(42)

    x_ref = torch.randn(m_tot, h_in, device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_new = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(m_tot, h_out, device=dev, dtype=torch.bfloat16)
    w_ref = [
        torch.nn.Parameter(torch.randn(h_out, h_in, device=dev, dtype=torch.bfloat16))
        for _ in range(e_cnt)
    ]
    w_new = [torch.nn.Parameter(w.detach().clone()) for w in w_ref]

    # Reference per-expert matmul
    if m_tot > 0:
        chunks = torch.split(x_ref, splits, dim=0)
        y_ref = torch.cat([c @ w.t() for c, w in zip(chunks, w_ref)], dim=0)
        y_ref.backward(dy)
    else:
        y_ref = x_ref.new_empty((0, h_out))

    offs = tokens_per_expert_to_offsets(torch.tensor(splits, device=dev, dtype=torch.int64), dev)
    y_new = _TorchGroupedLinearFn.apply(x_new, offs, False, *w_new)
    if m_tot > 0:
        y_new.backward(dy)
        torch.testing.assert_close(y_new, y_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(x_new.grad, x_ref.grad, rtol=1e-2, atol=1e-2)
        for wn, wr in zip(w_new, w_ref):
            if wn.grad is not None and wr.grad is not None:
                torch.testing.assert_close(wn.grad, wr.grad, rtol=1e-2, atol=1e-2)
    else:
        assert y_new.shape == (0, h_out)
