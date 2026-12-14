# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact checks for the optional cuDNN dense and row-parallel GEMMs."""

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
    functional = pytest.importorskip("transformer_engine.pytorch.functional")
    if not hasattr(pytest.importorskip("cudnn").numerical_note, "BATCH_INVARIANT"):
        pytest.skip("requires the cuDNN batch-invariant GEMM engine")
    seeded()
    tracked = Mock(wraps=functional.linear)
    monkeypatch.setattr(functional, "linear", tracked)
    monkeypatch.setenv("MCORE_BI_CUDNN_GEMM", "1")
    return tracked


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
        assert all(call.kwargs == {"batch_invariant": True} for call in cudnn_linear.call_args_list)
        torch.mm(x.float(), w.T.float())
        torch.mm(x[:, :63], w[:, :63].T)
        assert cudnn_linear.call_count == 5
    assert bik.get_batch_invariant_cudnn_linear(x, w, 128, 64) is None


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
