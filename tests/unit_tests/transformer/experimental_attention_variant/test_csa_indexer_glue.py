# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for the CSA indexer / sparse-attention glue around the fused kernels.

The external cuDNN Frontend and FlashMLA kernels are replaced by ``unittest.mock``
stand-ins, so these tests check the Megatron-side glue (index lowering, optional
outputs, gradient scaling and output-RoPE handling) rather than kernel numerics.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    fused_sparse_attention as dk,
)


@pytest.fixture
def reset_lazy_kernel_state():
    """Restore the module-level lazy kernel slots that the tests replace."""
    saved_flash = dk._flash_mla_sparse_fwd
    saved_dsa = dk._DSA
    dk._flash_mla_sparse_fwd = None
    dk._DSA = None
    yield
    dk._flash_mla_sparse_fwd = saved_flash
    dk._DSA = saved_dsa


def _fake_compact_topk(valid_per_row: int):
    """Compact Top-K stub: the first ``valid_per_row`` slots are valid, the rest ``-1``."""

    def fake_compact(q_bshd, k_bshd, w_bsh, top_k, **kwargs):
        b, sq = q_bshd.shape[:2]
        indices = torch.full((b, sq, top_k), -1, dtype=torch.int32, device=q_bshd.device)
        indices[..., :valid_per_row] = torch.arange(
            valid_per_row, dtype=torch.int32, device=q_bshd.device
        )
        return {
            'indices': indices,
            'logits': torch.zeros(b, sq, top_k, dtype=torch.float32, device=q_bshd.device),
        }

    return fake_compact


class TestIndexerTopkCoreLength:
    """``_indexer_topk_core(return_length=...)`` on the compact path."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("return_length", [True, False])
    def test_compact_length_is_optional(self, return_length, reset_lazy_kernel_state):
        b, sq, idx_nh, idx_hd, sk, topk = 2, 4, 4, 64, 3, 5
        q = torch.randn(b, sq, idx_nh, idx_hd, dtype=torch.bfloat16, device='cuda')
        k = torch.randn(b, sk, idx_hd, dtype=torch.bfloat16, device='cuda')
        w = torch.randn(b, sq, idx_nh, dtype=torch.bfloat16, device='cuda')

        fake_dsa = MagicMock(name='_DSA_compact_topk_stub')
        fake_dsa.indexer_forward_top_k_wrapper.side_effect = _fake_compact_topk(2)
        dk._DSA = fake_dsa

        with patch.object(torch.cuda, 'get_device_capability', return_value=(10, 0)):
            indices, length, scores, softmax = dk._indexer_topk_core(
                q, k, w, topk, 4, use_compact=True, return_length=return_length
            )

        assert indices.shape == (b, sq, topk) and indices.dtype == torch.int32
        assert scores is None and softmax is None
        if return_length:
            assert length.dtype == torch.int32
            assert length.shape == (b, sq)
            assert torch.equal(length, (indices >= 0).sum(dim=-1).int())
        else:
            assert length is None


class TestCompactTopkSmScale:
    """``indexer_softmax_scale`` moves into the compact kernel only when supported."""

    def test_callable_accepts_kwarg(self):
        def explicit(q, k, w, top_k, sm_scale: float = 1.0):
            return None

        def keyword_only(q, *, sm_scale=1.0):
            return None

        def catch_all(q, k, w, top_k, **kwargs):
            return None

        assert dk._callable_accepts_kwarg(explicit, "sm_scale")
        assert dk._callable_accepts_kwarg(keyword_only, "sm_scale")
        assert not dk._callable_accepts_kwarg(catch_all, "sm_scale")
        assert not dk._callable_accepts_kwarg(MagicMock(), "sm_scale")

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("frontend_has_sm_scale", [True, False])
    def test_scale_location_follows_frontend(self, frontend_has_sm_scale, reset_lazy_kernel_state):
        sq, b, idx_nh, idx_hd, sk, topk = 4, 2, 4, 64, 3, 5
        scale = idx_hd**-0.5
        q = torch.randn(sq, b, idx_nh, idx_hd, dtype=torch.bfloat16, device='cuda')
        k = torch.randn(sk, b, idx_hd, dtype=torch.bfloat16, device='cuda')
        w = torch.randn(sq, b, idx_nh, dtype=torch.bfloat16, device='cuda')
        captured = {}
        stub = _fake_compact_topk(2)

        if frontend_has_sm_scale:

            def wrapper(q_bshd, k_bshd, w_bsh, top_k, sm_scale: float = 1.0, **kwargs):
                captured.update(w=w_bsh.clone(), sm_scale=sm_scale, kwargs=kwargs)
                return stub(q_bshd, k_bshd, w_bsh, top_k)

        else:

            def wrapper(q_bshd, k_bshd, w_bsh, top_k, **kwargs):
                captured.update(w=w_bsh.clone(), sm_scale=None, kwargs=kwargs)
                return stub(q_bshd, k_bshd, w_bsh, top_k)

        fake_dsa = MagicMock(name='_DSA_compact_topk_stub')
        fake_dsa.indexer_forward_top_k_wrapper = wrapper
        dk._DSA = fake_dsa

        with patch.object(torch.cuda, 'get_device_capability', return_value=(10, 0)):
            dk.indexer_topk(q, k, w, topk=topk, ratio=4, indexer_softmax_scale=scale)

        w_bsh = w.permute(1, 0, 2).contiguous()
        if frontend_has_sm_scale:
            # Unscaled weights; the scale is applied in fp32 after the head reduction.
            assert torch.equal(captured['w'], w_bsh)
            assert captured['sm_scale'] == scale
        else:
            # Old contract, bit for bit: weights pre-scaled and rounded to bf16.
            assert torch.equal(captured['w'], (w_bsh.float() * scale).to(torch.bfloat16))
            assert 'sm_scale' not in captured['kwargs']
