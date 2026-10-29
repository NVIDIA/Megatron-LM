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
from megatron.core.transformer.experimental_attention_variant.csa_utils import sbhd_lowering_kernels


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


def _path_b_inputs(requires_grad=True, b=None, np_=None):
    """Differentiable Path B leaves plus ``(b, sq, win)`` window ids."""
    s = dict(_PATH_B_SHAPES)
    if b is not None:
        s['b'] = b
    if np_ is not None:
        s['np_'] = np_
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


def _install_path_b_mocks(b=None, np_=None):
    """Install the shared full cuDNN / FlashMLA stand-ins for SBHD Path B."""
    from tests.unit_tests.transformer.experimental_attention_variant.test_csa_fused_sparse_attention_dev import (  # pylint: disable=line-too-long
        _install_full_dsa_mock,
    )

    s = _PATH_B_SHAPES
    return _install_full_dsa_mock(
        b=s['b'] if b is None else b,
        sq=s['sq'],
        np_=s['np_'] if np_ is None else np_,
        d=s['d'],
        n_comp=s['n_comp'],
        idx_nh=s['idx_nh'],
        target_fn=lambda B, S, K, dev: torch.softmax(
            torch.arange(K, dtype=torch.float32, device=dev).expand(B, S, K), dim=-1
        ),
    )


def _run_path_b(inputs, sparse_loss=True, **kwargs):
    s = _PATH_B_SHAPES
    return dk.fused_csa_indexer_sparse_attn(
        **inputs,
        indexer_topk=_PATH_B_TOPK,
        ratio=4,
        softmax_scale=0.5,
        indexer_softmax_scale=0.125,
        loss_coeff=0.7,
        sparse_loss=sparse_loss,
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


def _eager_sbhd_lowering(head, tail, head_offset):
    """The eager chain the fused SBHD lowering replaces, on CPU (stable PyTorch pack)."""
    head, tail = head.cpu(), tail.cpu()
    shifted = torch.where(head >= 0, head + head_offset, -1)
    combined = torch.cat([shifted, tail], dim=-1)
    global_idxs = dk.local_to_global_flat(combined, head.shape[0])
    indices, length = dk._compact_flat_topk_idxs(global_idxs)
    return indices, length, (head >= 0).any(dim=-1)


def _random_local_ids(b, sq, width, high, invalid_fraction, dtype, generator):
    ids = torch.randint(0, high, (b, sq, width), generator=generator).to(dtype)
    invalid = torch.rand(b, sq, width, generator=generator) < invalid_fraction
    return ids.masked_fill(invalid, -1)


class TestSbhdLoweringKernel:
    """``sbhd_lowering_kernels.lower_sbhd_topk`` against the eager lowering, bit for bit."""

    def test_rejects_unsupported_inputs(self):
        cpu = torch.zeros(1, 2, 3, dtype=torch.int32)
        assert not sbhd_lowering_kernels.can_lower_sbhd_topk(cpu, cpu)
        assert not sbhd_lowering_kernels.can_lower_sbhd_topk(cpu[0], cpu[0])

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("b", [1, 2, 3])
    @pytest.mark.parametrize("kv_offset", [0, 37])
    @pytest.mark.parametrize("window_dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("invalid_fraction", [0.0, 0.5, 1.0])
    def test_matches_eager_lowering(self, b, kv_offset, window_dtype, invalid_fraction):
        sq, topk, window = 33, 40, 24
        generator = torch.Generator().manual_seed(1234 + b)
        head = _random_local_ids(b, sq, topk, 17, invalid_fraction, torch.int32, generator)
        # Early rows have no compressed ids at all, as under the ratio causal mask.
        head[:, :5] = -1
        # The cached window ids are a stride-0 batch expansion of one sequence.
        tail = _random_local_ids(1, sq, window, sq, 0.3, window_dtype, generator)
        tail_cuda = tail.cuda().expand(b, -1, -1)
        head_cuda = head.cuda()

        indices, length, row_valid = sbhd_lowering_kernels.lower_sbhd_topk(
            head_cuda, tail_cuda, kv_offset, return_head_row_valid=True
        )
        ref_indices, ref_length, ref_row_valid = _eager_sbhd_lowering(
            head, tail.expand(b, -1, -1), kv_offset
        )

        assert indices.dtype == torch.int32 and length.dtype == torch.int32
        assert indices.shape == (sq * b, topk + window)
        # Bitwise, including the ``-1`` padding tail.
        assert torch.equal(indices.cpu(), ref_indices)
        assert torch.equal(length.cpu(), ref_length)
        assert torch.equal(row_valid.cpu(), ref_row_valid)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_non_contiguous_head_and_no_row_valid(self):
        b, sq, topk, window = 2, 9, 16, 8
        generator = torch.Generator().manual_seed(7)
        head = _random_local_ids(sq, b, topk, 5, 0.4, torch.int64, generator).permute(1, 0, 2)
        tail = _random_local_ids(b, sq, window, sq, 0.2, torch.int32, generator)
        indices, length, row_valid = sbhd_lowering_kernels.lower_sbhd_topk(
            head.cuda(), tail.cuda(), 3
        )
        ref_indices, ref_length, _ = _eager_sbhd_lowering(head, tail, 3)
        assert row_valid is None
        assert torch.equal(indices.cpu(), ref_indices)
        assert torch.equal(length.cpu(), ref_length)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_build_flat_topk_idxs_two_groups_uses_same_result(self, reset_lazy_kernel_state):
        b, sq = 2, 6
        generator = torch.Generator().manual_seed(3)
        first = _random_local_ids(b, sq, 10, 40, 0.5, torch.int64, generator)
        second = _random_local_ids(b, sq, 6, sq, 0.3, torch.int64, generator)
        flat, length = dk.build_flat_topk_idxs(
            first.cuda(), second.cuda(), batch_size=b, compact=True
        )
        ref_flat, ref_length = dk.build_flat_topk_idxs(first, second, batch_size=b, compact=True)
        assert torch.equal(flat.cpu(), ref_flat)
        assert torch.equal(length.cpu(), ref_length)


class TestFusedPathBLowering:
    """Path B with the fused SBHD lowering equals Path B with the eager lowering."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("b", [1, 2])
    def test_kernel_and_eager_lowering_agree(self, b, monkeypatch, reset_lazy_kernel_state):
        runs = {}
        for use_kernel in (True, False):
            dk._DSA = None
            dk._flash_mla_sparse_fwd = None
            if not use_kernel:
                monkeypatch.setattr(sbhd_lowering_kernels, "can_lower_sbhd_topk", lambda *a: False)
            fake_dsa, flash_stub = _install_path_b_mocks(b=b)
            inputs = _path_b_inputs(b=b)
            output, indexer_loss = _run_path_b(inputs)
            (output.float().sum() + indexer_loss).backward()
            attn_bwd = fake_dsa.sparse_attention_backward_wrapper.call_args
            runs[use_kernel] = dict(
                fwd_indices=flash_stub.call_args.args[2].clone(),
                fwd_length=flash_stub.call_args.kwargs['topk_length'].clone(),
                bwd_indices=attn_bwd.args[6].clone(),
                bwd_length=attn_bwd.kwargs['topk_length'].clone(),
                loss=indexer_loss.detach().clone(),
            )
        for key in runs[True]:
            assert torch.equal(runs[True][key], runs[False][key]), key

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_dense_loss_window_ids_agree(self, monkeypatch, reset_lazy_kernel_state):
        from tests.unit_tests.transformer.experimental_attention_variant.test_csa_fused_sparse_attention_dev import (  # pylint: disable=line-too-long
            _install_full_dsa_mock_dense,
        )

        s = _PATH_B_SHAPES
        teacher_lse = dk._compute_full_csa_teacher_lse
        runs = {}
        for use_kernel in (True, False):
            dk._DSA = None
            dk._flash_mla_sparse_fwd = None
            if not use_kernel:
                monkeypatch.setattr(sbhd_lowering_kernels, "can_lower_sbhd_topk", lambda *a: False)
            _install_full_dsa_mock_dense(
                b=s['b'], sq=s['sq'], np_=s['np_'], d=s['d'], n_comp=s['n_comp'], idx_nh=s['idx_nh']
            )
            seen = {}

            def recording_teacher_lse(*args, **kwargs):
                seen['window'] = args[5].clone()
                return teacher_lse(*args, **kwargs)

            monkeypatch.setattr(dk, "_compute_full_csa_teacher_lse", recording_teacher_lse)
            _, indexer_loss = _run_path_b(_path_b_inputs(requires_grad=False), sparse_loss=False)
            runs[use_kernel] = (seen['window'], indexer_loss.clone())
        assert torch.equal(runs[True][0], runs[False][0])
        assert torch.equal(runs[True][1], runs[False][1])


class TestOutputRopeUndoInPlace:
    """``OutputRopeParams.undo_output_in_place`` removes the backward copy of O."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_in_place_undo_matches_copy_path(self, reset_lazy_kernel_state):
        from tests.unit_tests.transformer.experimental_attention_variant.test_csa_fused_sparse_attention_dev import (  # pylint: disable=line-too-long
            _make_rotation_cos_sin,
            _make_small_flash_mla_stub,
        )

        s = _PATH_B_SHAPES
        # 64 heads need no FlashMLA head padding, so the saved O is a dense buffer.
        np_ = 64
        pos_dim = 64
        nope_dim = s['d'] - pos_dim
        cos, sin = _make_rotation_cos_sin(s['sq'], pos_dim, 'cuda')
        torch.manual_seed(7)
        grad_out = torch.randn(s['sq'], s['b'], np_ * s['d'], dtype=torch.bfloat16, device='cuda')
        unit = torch.ones((), device='cuda')

        runs = {}
        for in_place in (False, True):
            dk._DSA = None
            dk._flash_mla_sparse_fwd = None
            fake_dsa, _ = _install_path_b_mocks(np_=np_)
            dk._flash_mla_sparse_fwd = _make_small_flash_mla_stub()
            captured = {}

            def recording_backward(q, kv, out, dout, lse, attn_sink, topk_idxs, **kwargs):
                captured['out'] = out.detach().clone()
                captured['out_ptr'] = out.data_ptr()
                captured['dout'] = dout.detach().clone()
                scale = out.float().abs().mean() + dout.float().abs().mean()
                return {
                    'dq': torch.full_like(q, 1.0) * scale.to(q.dtype),
                    'dkv': torch.full_like(kv, 1.0) * scale.to(kv.dtype),
                    'd_sink': torch.full_like(attn_sink, 1.0) * scale,
                }

            fake_dsa.sparse_attention_backward_wrapper.side_effect = recording_backward
            rope = dk.OutputRopeParams(
                cos=cos,
                sin=sin,
                nope_dim=nope_dim,
                pos_dim=pos_dim,
                sbhd_batch_size=s['b'],
                undo_output_in_place=in_place,
            )
            inputs = _path_b_inputs(np_=np_)
            output, indexer_loss = _run_path_b(inputs, out_rope=rope)
            rotated = output.detach().clone()
            leaves = [inputs[k] for k in ('query', 'kv_full', 'attn_sink')]
            grads = torch.autograd.grad(
                [output, indexer_loss], leaves, [grad_out.clone(), unit], retain_graph=True
            )
            runs[in_place] = dict(grads=grads, captured=captured, rotated=rotated)

            if in_place:
                # The backward worked on the returned buffer itself...
                assert captured['out_ptr'] == output.data_ptr()
                # ...which now holds the un-rotated O the kernel was handed. The
                # output is a view the Function returned and its storage was
                # modified in place, so autograd refuses any differentiable view
                # of it; read the values through ``detach()``.
                assert torch.equal(output.detach().view_as(captured['out']), captured['out'])
                with pytest.raises(RuntimeError, match="modified inplace"):
                    output.view_as(captured['out'])
                # Reusing the graph is refused instead of silently reading the
                # un-rotated values.
                with pytest.raises(RuntimeError, match="inplace operation"):
                    torch.autograd.grad([output, indexer_loss], leaves, [grad_out.clone(), unit])
            else:
                assert captured['out_ptr'] != output.data_ptr()
                assert torch.equal(output, rotated), "copy path modified the saved output"

        assert torch.equal(runs[True]['rotated'], runs[False]['rotated'])
        for key in ('out', 'dout'):
            assert torch.equal(runs[True]['captured'][key], runs[False]['captured'][key]), key
        for first, second in zip(runs[True]['grads'], runs[False]['grads']):
            assert torch.equal(first, second)


class TestIndexerGradScaleFolding:
    """``indexer_grad_scale`` folds the loss scale into the forward precompute."""

    def test_precompute_grad_loss_operand(self):
        unit = dk._indexer_precompute_grad_loss(None, torch.device('cpu'))
        assert unit.shape == () and unit.dtype == torch.float32 and unit.item() == 1.0

        persistent = torch.tensor([0.25])
        folded = dk._indexer_precompute_grad_loss(persistent, torch.device('cpu'))
        assert folded.shape == () and folded.item() == 0.25
        # A view of the persistent tensor: in-place updates reach later kernel reads.
        assert folded.data_ptr() == persistent.data_ptr()

        with pytest.raises(ValueError, match="single element"):
            dk._indexer_precompute_grad_loss(torch.ones(2), torch.device('cpu'))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("scale", [0.25, 1.0 / 3.0])
    def test_prescaled_grads_match_backward_scaling(
        self, scale, monkeypatch, reset_lazy_kernel_state
    ):
        grad_scale = torch.tensor([scale], dtype=torch.float32, device='cuda')
        names = ('q_indexer', 'k_indexer', 'weights')
        runs = {}
        for prescale in (False, True):
            dk._DSA = None
            dk._flash_mla_sparse_fwd = None
            fake_dsa, _ = _install_path_b_mocks()
            seen = {}

            def scaled_indexer_backward(q, w, k, attn_score, index_score, topk, **kwargs):
                # Like the cuDNN kernel: the gradient is linear in ``grad_loss``,
                # applied in fp32 and rounded once.
                grad_loss = kwargs['grad_loss']
                seen['grad_loss'] = grad_loss
                seen['grad_loss_value'] = grad_loss.item()

                def grad(t, value):
                    return (torch.full(t.shape, value, device=t.device) * grad_loss).to(t.dtype)

                return {
                    'd_index_q': grad(q, 0.3),
                    'd_weights': grad(w, -0.7),
                    'd_index_k': grad(k, 1.1),
                }

            fake_dsa.indexer_backward_wrapper.side_effect = scaled_indexer_backward
            if prescale:
                monkeypatch.setattr(
                    dk,
                    "_scale_indexer_grads",
                    lambda *_a: pytest.fail("prescaled gradients were rescaled in backward"),
                )
            inputs = _path_b_inputs()
            _, indexer_loss = _run_path_b(
                inputs, indexer_grad_scale=grad_scale if prescale else None
            )
            # What DSAIndexerLossAutoScaler hands the Function in backward.
            indexer_loss.backward(grad_scale.reshape(()).clone())
            runs[prescale] = {name: inputs[name].grad.clone() for name in names}
            if prescale:
                assert seen['grad_loss'].data_ptr() == grad_scale.data_ptr()
                assert seen['grad_loss_value'] == pytest.approx(scale)
            else:
                assert seen['grad_loss_value'] == 1.0

        for name in names:
            # One bf16 rounding instead of two: equal for power-of-two scales,
            # within one bf16 ulp otherwise.
            if scale == 0.25:
                assert torch.equal(runs[True][name], runs[False][name]), name
            else:
                torch.testing.assert_close(
                    runs[True][name], runs[False][name], rtol=1e-2, atol=0, msg=name
                )
