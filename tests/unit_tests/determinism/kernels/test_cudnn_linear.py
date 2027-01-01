# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact checks for the optional cuDNN dense and row-parallel GEMMs."""

import inspect
from unittest.mock import Mock

import pytest
import torch

from megatron.core.ops.linear.ordered import row_parallel_shard_partials
from megatron.core.transformer.custom_layers import batch_invariant_kernels as bik
from tests.unit_tests.determinism.kernels.harness import bytes_equal, seeded

pytestmark = pytest.mark.single_rank


@pytest.fixture
def cudnn_linear(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires Blackwell")
    cpp = pytest.importorskip("transformer_engine.pytorch.cpp_extensions")
    if "batch_invariant" not in inspect.signature(cpp.general_gemm).parameters:
        pytest.skip("requires TE general_gemm with batch_invariant support")
    if not hasattr(pytest.importorskip("cudnn").numerical_note, "BATCH_INVARIANT"):
        pytest.skip("requires the cuDNN batch-invariant GEMM engine")
    seeded()
    tracked = Mock(wraps=cpp.general_gemm)
    monkeypatch.setattr(cpp, "general_gemm", tracked)
    monkeypatch.setenv("MCORE_BI_CUDNN_GEMM", "1")
    return tracked


def test_direct_te_general_gemm(cudnn_linear):
    from megatron.core.extensions.transformer_engine import te_general_gemm

    x = torch.randn(2, 7, 256, device="cuda", dtype=torch.bfloat16)[..., ::2]
    w = torch.randn(64, 256, device="cuda", dtype=x.dtype)[:, 1:129]
    bias = torch.randn(128, device="cuda", dtype=x.dtype)[::2]
    expected = bik.matmul_persistent(
        x.reshape(14, 128).contiguous(), w.contiguous().T, bias.contiguous()
    )
    out, *_ = te_general_gemm(w, x, bias=bias, batch_invariant=True)
    assert bytes_equal(out, expected.view(2, 7, 64))


def test_cudnn_dense_linear(cudnn_linear):
    from transformer_engine.pytorch import cpp_extensions

    x = torch.randn(13, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(64, 128, device=x.device, dtype=x.dtype)
    b = torch.randn(64, device=x.device, dtype=x.dtype)
    ref = bik.matmul_persistent(x, w.T)
    biased = bik.matmul_persistent(x, w.T, bias=b)
    out = x.new_empty(64, 13).T
    with bik.set_batch_invariant_mode(True, backend="triton"):
        assert bytes_equal(torch.mm(x, w.T), ref)
        assert bytes_equal(torch.addmm(b, x, w.T), biased)
        assert torch.mm(x, w.T, out=out) is out
        assert bytes_equal(out, ref)
        assert bytes_equal(torch.mm(x[:1], w.T), ref[:1])
        assert bytes_equal(cpp_extensions.general_gemm(w, x, layout="TN")[0], ref)
        assert cudnn_linear.call_count == 5
        assert all(call.kwargs["batch_invariant"] is True for call in cudnn_linear.call_args_list)
        torch.mm(x.float(), w.T.float())
        torch.mm(x[:, :63], w[:, :63].T)
        assert cudnn_linear.call_count == 5
    assert bik.get_batch_invariant_cudnn_gemm(x, w, 128, 64) is None


@pytest.mark.parametrize("shards", [1, 2])
def test_cudnn_row_parallel_partials(cudnn_linear, shards):
    x = torch.randn(2, 7, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(64, 128, device=x.device, dtype=x.dtype)
    ref = torch.stack(
        [
            bik.matmul_persistent(a.flatten(0, 1), b.T)
            for a, b in zip(x.chunk(shards, -1), w.chunk(shards, -1))
        ]
    ).reshape(shards, 2, 7, 64)
    out = torch.empty_like(ref)
    with bik.set_batch_invariant_mode(True, backend="triton"):
        assert bytes_equal(row_parallel_shard_partials(x, w, shards), ref)
        parts = row_parallel_shard_partials(x, w, shards, out=out)
        assert parts.data_ptr() == out.data_ptr()
        assert bytes_equal(parts, ref)
        assert cudnn_linear.call_count == 2 * shards
