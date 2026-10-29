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


# Shapes shared by the mocked Path B tests. ``indexer_topk`` is a multiple of the
# cuDNN indexer-backward block (128), so its operands reach the wrapper unpadded.
_PATH_B_SHAPES = dict(sq=4, b=2, np_=2, d=512, skv=8, n_comp=4, idx_nh=4, idx_hd=64)
_PATH_B_TOPK = 128


def _path_b_inputs(requires_grad=True, b=None):
    """Differentiable Path B leaves plus ``(b, sq, win)`` window ids."""
    s = dict(_PATH_B_SHAPES)
    if b is not None:
        s['b'] = b
    win_topk = dk.get_flash_mla_topk_alignment() - 2
    torch.manual_seed(0)

    def leaf(*shape, dtype=torch.bfloat16):
        t = torch.randn(*shape, dtype=dtype, device='cuda')
        return t.requires_grad_(requires_grad)

    window = torch.arange(win_topk, dtype=torch.int32, device='cuda').expand(s['b'], s['sq'], -1)
    window = window.contiguous() % s['sq']
    window[..., ::3] = -1
    return dict(
        query=leaf(s['sq'], s['b'], s['np_'], s['d']),
        kv_full=leaf(s['skv'], s['b'], s['d']),
        attn_sink=torch.zeros(s['np_'], dtype=torch.float32, device='cuda').requires_grad_(
            requires_grad
        ),
        window_idxs=window,
        q_indexer=leaf(s['sq'], s['b'], s['idx_nh'], s['idx_hd']),
        k_indexer=leaf(s['n_comp'], s['b'], s['idx_hd']),
        weights=leaf(s['sq'], s['b'], s['idx_nh']),
    )


def _install_path_b_mocks(b=None):
    """Install the shared full cuDNN / FlashMLA stand-ins for SBHD Path B."""
    from tests.unit_tests.transformer.experimental_attention_variant.test_csa_fused_sparse_attention_dev import (  # pylint: disable=line-too-long
        _install_full_dsa_mock,
    )

    s = _PATH_B_SHAPES
    return _install_full_dsa_mock(
        b=s['b'] if b is None else b,
        sq=s['sq'],
        np_=s['np_'],
        d=s['d'],
        n_comp=s['n_comp'],
        idx_nh=s['idx_nh'],
        target_fn=lambda B, S, K, dev: torch.softmax(
            torch.arange(K, dtype=torch.float32, device=dev).expand(B, S, K), dim=-1
        ),
    )


def _run_path_b(inputs, **kwargs):
    s = _PATH_B_SHAPES
    return dk.fused_csa_indexer_sparse_attn(
        **inputs,
        indexer_topk=_PATH_B_TOPK,
        ratio=4,
        softmax_scale=0.5,
        indexer_softmax_scale=0.125,
        loss_coeff=0.7,
        sparse_loss=True,
        kv_offset=s['skv'] - s['n_comp'],
        **kwargs,
    )


class TestSparseLossOperandsNotCopied:
    """The sparse indexer backward receives ``target`` / ``predict`` without copies."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_backward_operands_alias_loss_operands(self, monkeypatch, reset_lazy_kernel_state):
        losses = {}
        kl_loss = dk._kl_loss_from_target_predict
        for overwrite in (False, True):
            dk._DSA = None
            dk._flash_mla_sparse_fwd = None
            fake_dsa, _ = _install_path_b_mocks()
            seen = {}

            def recording_kl_loss(target, predict, *args, **kwargs):
                seen['target'], seen['predict'] = target, predict
                seen['predict_before'] = predict.clone()
                return kl_loss(target, predict, *args, **kwargs)

            monkeypatch.setattr(dk, "_kl_loss_from_target_predict", recording_kl_loss)
            mocked_backward = fake_dsa.indexer_backward_wrapper.side_effect

            def contract_backward(q, w, k, attn_score, index_score, topk, **kwargs):
                seen['attn_score'], seen['index_score'] = attn_score, index_score
                if overwrite:
                    # The Frontend contract: ``attn_score`` is overwritten with the
                    # score gradient, ``index_score`` is read-only.
                    attn_score.fill_(float('nan'))
                return mocked_backward(q, w, k, attn_score, index_score, topk, **kwargs)

            fake_dsa.indexer_backward_wrapper.side_effect = contract_backward
            _, indexer_loss = _run_path_b(_path_b_inputs())

            assert seen['attn_score'].data_ptr() == seen['target'].data_ptr()
            assert seen['index_score'].data_ptr() == seen['predict'].data_ptr()
            assert torch.equal(seen['predict'], seen['predict_before'])
            losses[overwrite] = indexer_loss.detach().clone()

        # The loss is formed before the backward precompute overwrites ``target``.
        assert torch.isfinite(losses[True])
        assert torch.equal(losses[True], losses[False])
