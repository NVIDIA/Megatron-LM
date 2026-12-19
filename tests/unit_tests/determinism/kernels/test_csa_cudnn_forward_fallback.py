# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact SM100 replay of the cuDNN DSA forward fallback when FlashMLA is unavailable."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    fused_sparse_attention as fused_csa,
)
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


def _require_sm100_cudnn_dsa_fwd():
    """Return the cuDNN DSA namespace on SM100, or skip when unavailable."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 GPU required for cuDNN DSA forward fallback")
    try:
        from cudnn import DSA
    except ImportError:
        pytest.skip("nvidia-cudnn-frontend DSA namespace is not installed")
    if getattr(DSA, "sparse_attention_forward_wrapper", None) is None:
        pytest.skip("cudnn.DSA.sparse_attention_forward_wrapper is unavailable")
    return DSA


def _force_cudnn_fallback(monkeypatch, dsa_namespace):
    """Disable FlashMLA and count invocations of the real cuDNN DSA forward kernel."""
    calls = {"count": 0}
    real_fwd = dsa_namespace.sparse_attention_forward_wrapper

    def raise_no_flash():
        raise ImportError("FlashMLA intentionally unavailable in cuDNN fallback replay test")

    def tracked_fwd(*args, **kwargs):
        calls["count"] += 1
        return real_fwd(*args, **kwargs)

    monkeypatch.setattr(fused_csa, "_flash_mla_sparse_fwd", None)
    monkeypatch.setattr(fused_csa, "_ensure_flash_mla", raise_no_flash)
    monkeypatch.setattr(
        fused_csa, "_DSA", SimpleNamespace(sparse_attention_forward_wrapper=tracked_fwd)
    )
    return calls


@pytest.mark.parametrize(
    "num_heads,head_dim,topk,indexer_topk",
    [(32, 576, 128, 0), (64, 512, 128, 0), (32, 576, 640, 512)],
)
def test_csa_cudnn_forward_fallback_replays(monkeypatch, num_heads, head_dim, topk, indexer_topk):
    """Force the SM100 cuDNN forward fallback and verify bit-exact output and LSE replay."""
    dsa_namespace = _require_sm100_cudnn_dsa_fwd()
    calls = _force_cudnn_fallback(monkeypatch, dsa_namespace)
    seeded()

    seq_q, seq_kv = 128, 1024
    q = torch.randn(seq_q, num_heads, head_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    kv = torch.randn(seq_kv, head_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    indices = torch.randint(0, seq_kv, (seq_q, topk), device="cuda", dtype=torch.int32)
    indices[:, -7:] = -1
    sink = torch.randn(num_heads, device="cuda", dtype=torch.float32) * 0.2
    scale = head_dim**-0.5

    def run(q_, kv_, idx_, sink_):
        out, lse, lse_idx = fused_csa._csa_fwd_flash_mla(
            q_, kv_, idx_, scale, d_v=512, attn_sink=sink_, indexer_topk=indexer_topk
        )
        if indexer_topk == 0:
            assert lse_idx is None
            return out, lse
        assert lse_idx is not None
        return out, lse, lse_idx

    outputs, _ = assert_replays_bit_exact(
        run,
        (q, kv, indices, sink),
        replays=3,
        backward=False,
        contention=True,
        what=(
            f"CSA SM100 cuDNN forward fallback "
            f"(H={num_heads}, D={head_dim}, K={topk}, indexer_topk={indexer_topk})"
        ),
    )

    assert calls["count"] == 3
    assert outputs["out[0]"].shape == (seq_q, num_heads, 512)
    assert outputs["out[0]"].dtype == torch.bfloat16
    assert outputs["out[1]"].shape == (seq_q, num_heads)
    assert outputs["out[1]"].dtype == torch.float32
    if indexer_topk > 0:
        assert outputs["out[2]"].shape == (seq_q, num_heads)
        assert outputs["out[2]"].dtype == torch.float32
    assert all(torch.isfinite(t).all() for t in outputs.values())


def test_csa_cudnn_forward_fallback_compact_replays(monkeypatch):
    """Verify bit-exact SM100 cuDNN forward fallback replay in compact topk_length mode."""
    dsa_namespace = _require_sm100_cudnn_dsa_fwd()
    calls = _force_cudnn_fallback(monkeypatch, dsa_namespace)
    seeded()

    seq_q, seq_kv, num_heads, head_dim, topk = 128, 512, 32, 576, 96
    q = torch.randn(seq_q, num_heads, head_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    kv = torch.randn(seq_kv, head_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    indices = torch.randint(0, seq_kv, (seq_q, topk), device="cuda", dtype=torch.int32)
    lengths = torch.randint(1, topk + 1, (seq_q,), device="cuda", dtype=torch.int32)
    valid = torch.arange(topk, device="cuda", dtype=torch.int32)[None, :] < lengths[:, None]
    indices = torch.where(valid, indices, -1)
    sink = torch.randn(num_heads, device="cuda", dtype=torch.float32) * 0.2
    scale = head_dim**-0.5

    def run(q_, kv_, idx_, sink_, lens_):
        out, lse, lse_idx = fused_csa._csa_fwd_flash_mla(
            q_, kv_, idx_, scale, d_v=512, attn_sink=sink_, topk_length=lens_, indexer_topk=0
        )
        assert lse_idx is None
        return out, lse

    outputs, _ = assert_replays_bit_exact(
        run,
        (q, kv, indices, sink, lengths),
        replays=3,
        backward=False,
        contention=True,
        what="CSA SM100 cuDNN forward fallback (compact topk_length)",
    )

    assert calls["count"] == 3
    assert outputs["out[0]"].shape == (seq_q, num_heads, 512)
    assert outputs["out[1]"].shape == (seq_q, num_heads)
    assert all(torch.isfinite(t).all() for t in outputs.values())
