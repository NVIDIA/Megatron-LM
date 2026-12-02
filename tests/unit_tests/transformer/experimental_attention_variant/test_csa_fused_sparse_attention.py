# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Focused tests for the SBHD fused CSA integration surface."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    fused_sparse_attention as fused_csa,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils.csa_teacher_lse import (
    can_use_fused_csa_teacher_lse,
    fused_csa_teacher_lse,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA adapter padding requires a GPU")
@pytest.mark.parametrize("layout", ["sbhd", "thd"])
def test_sparse_teacher_pads_topk_and_restores_logical_width(monkeypatch, layout):
    from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels

    # Use the real alignment helper for the Blackwell teacher dispatch. The wrapper
    # double enforces its physical tile while the test checks the logical IDs.
    monkeypatch.setattr(dsa_cudnn_kernels, "_current_sm", lambda: (10, 0))
    query = torch.randn(3, 2, 512, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.zeros(3, 2, device="cuda")
    indices = torch.tensor([[0, 1, -1], [1, 2, 3], [-1, -1, -1]], device="cuda", dtype=torch.int32)
    expected_indices = indices.clone()
    seen = {}

    def score(q, k, denominator, topk, scale, **kwargs):
        del k, denominator, scale
        assert q.shape[-2:] == (64, 512)
        assert kwargs["qhead_per_kv_head"] == 64
        seen['indices'] = topk.clone()
        seen['global'] = kwargs['topk_indices_global']
        assert topk.shape[-1] % 128 == 0
        return {'target': torch.arange(topk.shape[-1], device="cuda").float().expand(1, 3, -1)}

    monkeypatch.setattr(fused_csa, '_ensure_dsa_namespace', lambda: None)
    monkeypatch.setattr(
        fused_csa, '_DSA', SimpleNamespace(sparse_attn_score_recompute_wrapper=score)
    )
    if layout == "sbhd":
        query, key, lse, indices = (tensor.unsqueeze(0) for tensor in (query, key, lse, indices))
    target = fused_csa._compute_attn_target(
        query, key, lse, indices, 0.5, 2, topk_indices_global=layout == "thd"
    )

    assert seen['indices'].shape == (1, 3, 128)
    assert torch.equal(seen['indices'][0, :, :3], expected_indices)
    assert torch.all(seen['indices'][..., 3:] == -1)
    assert seen['global'] == (layout == "thd")
    assert torch.equal(indices.reshape(3, 3), expected_indices)
    expected = torch.arange(3, device="cuda").float().expand(3, 3)
    if layout == "sbhd":
        expected = expected.unsqueeze(0)
    assert torch.equal(target, expected)
    assert target.is_contiguous()


def test_local_to_global_flat_preserves_sbhd_row_order_and_invalid_entries():
    local = torch.tensor([[[0, -1], [2, 3], [4, -1]], [[1, 2], [0, -1], [3, 4]]], dtype=torch.int64)

    actual = fused_csa.local_to_global_flat(local, batch_size=2)
    expected = torch.tensor([[0, -1], [3, 5], [4, 6], [1, -1], [8, -1], [7, 9]], dtype=torch.int32)

    assert torch.equal(actual, expected)


def test_build_flat_topk_idxs_compacts_valid_entries_on_cpu():
    window = torch.tensor([[[0, -1, 2], [1, -1, -1]]], dtype=torch.int32)
    compressed = torch.tensor([[[4, -1], [5, 6]]], dtype=torch.int32)

    indices, lengths = fused_csa.build_flat_topk_idxs(
        window, compressed, batch_size=1, compact=True
    )

    assert torch.equal(
        indices, torch.tensor([[0, 2, 4, -1, -1], [1, 5, 6, -1, -1]], dtype=torch.int32)
    )
    assert torch.equal(lengths, torch.tensor([3, 3], dtype=torch.int32))


def test_non_compressed_teacher_lse_includes_window_and_sink():
    query = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.5, 1.0], [1.0, -0.5]]], dtype=torch.float32)
    kv_full = torch.tensor(
        [[1.0, 2.0], [-1.0, 0.5], [0.25, -0.75], [0.5, 0.5]], dtype=torch.float32
    )
    window_indices = torch.tensor([[0, -1], [1, 2]], dtype=torch.int32)
    sink = torch.tensor([0.25, -0.5])

    actual = fused_csa._compute_csa_non_compressed_lse(
        query, kv_full, sink, window_indices, softmax_scale=0.5
    )

    gathered = kv_full.index_select(0, window_indices.clamp_min(0).reshape(-1)).reshape(2, 2, 2)
    logits = torch.einsum("rhd,rkd->rhk", query, gathered) * 0.5
    logits = logits.masked_fill((window_indices < 0).unsqueeze(1), float("-inf"))
    expected = torch.logaddexp(torch.logsumexp(logits, dim=-1), sink.view(1, -1))
    torch.testing.assert_close(actual, expected)

    sink_only = fused_csa._compute_csa_non_compressed_lse(
        query, kv_full, sink, torch.full_like(window_indices, -1), softmax_scale=0.5
    )
    torch.testing.assert_close(sink_only, sink.view(1, -1).expand_as(sink_only))


def test_dense_teacher_lse_uses_all_causal_compressed_keys_in_bounded_chunks(monkeypatch):
    torch.manual_seed(17)
    batch, seqlen_q, heads, dim, seqlen_k, ratio = 1, 8, 2, 3, 4, 2
    query = torch.randn(batch, seqlen_q, heads, dim)
    compressed_kv = torch.randn(batch, seqlen_k, dim)
    non_compressed_lse = torch.randn(batch, seqlen_q, heads)

    # The production limit is 1 GiB. Shrink it here so the test proves that
    # score recomputation is row-chunked instead of allocating B*S*H*K.
    monkeypatch.setattr(fused_csa, "_CSA_TEACHER_LSE_CHUNK_MAX_BYTES", 64)
    original_einsum = torch.einsum
    query_chunk_sizes = []

    def recording_einsum(equation, *operands):
        if equation == "bqhd,bkd->bqhk":
            query_chunk_sizes.append(operands[0].shape[1])
        return original_einsum(equation, *operands)

    monkeypatch.setattr(torch, "einsum", recording_einsum)
    actual = fused_csa._compute_dense_csa_teacher_lse(
        query, compressed_kv, non_compressed_lse, softmax_scale=0.25, ratio=ratio
    )

    scores = original_einsum("bqhd,bkd->bqhk", query, compressed_kv) * 0.25
    key_positions = torch.arange(seqlen_k).view(1, 1, 1, seqlen_k)
    visible_keys = (torch.arange(1, seqlen_q + 1) // ratio).view(1, seqlen_q, 1, 1)
    scores = scores.masked_fill(key_positions >= visible_keys, float("-inf"))
    expected = torch.logaddexp(non_compressed_lse, torch.logsumexp(scores, dim=-1))

    torch.testing.assert_close(actual, expected)
    assert len(query_chunk_sizes) > 1
    assert max(query_chunk_sizes) <= 2


def test_eager_teacher_oracle_matches_window_sink_and_all_compressed_mass():
    torch.manual_seed(29)
    seqlen_q, batch, heads, dim, seqlen_k, ratio = 5, 2, 3, 4, 3, 2
    query = torch.randn(seqlen_q, batch, heads, dim)
    original_kv = torch.randn(seqlen_q, batch, dim)
    compressed_kv = torch.randn(seqlen_k, batch, dim)
    kv_full = torch.cat([original_kv, compressed_kv], dim=0)
    sink = torch.randn(heads)
    window_local = torch.tensor(
        [[[0, -1], [0, 1], [1, 2], [2, 3], [3, 4]], [[0, -1], [0, 1], [0, 2], [1, 3], [2, 4]]],
        dtype=torch.int32,
    )
    window_global = fused_csa.local_to_global_flat(window_local, batch)
    query_flat = query.reshape(seqlen_q * batch, heads, dim)
    kv_full_flat = kv_full.reshape((seqlen_q + seqlen_k) * batch, dim)
    query_bshd = query.permute(1, 0, 2, 3).contiguous()
    compressed_bsd = compressed_kv.permute(1, 0, 2).contiguous()

    non_compressed = fused_csa._compute_csa_non_compressed_lse(
        query_flat, kv_full_flat, sink, window_global, softmax_scale=0.5
    )
    non_compressed = non_compressed.reshape(seqlen_q, batch, heads).permute(1, 0, 2).contiguous()
    actual = fused_csa._compute_dense_csa_teacher_lse(
        query_bshd, compressed_bsd, non_compressed, softmax_scale=0.5, ratio=ratio
    )

    expected = torch.empty(batch, seqlen_q, heads)
    for batch_idx in range(batch):
        for query_idx in range(seqlen_q):
            for head_idx in range(heads):
                logits = [sink[head_idx]]
                for key_idx in window_local[batch_idx, query_idx].tolist():
                    if key_idx >= 0:
                        logits.append(
                            torch.dot(
                                query[query_idx, batch_idx, head_idx],
                                original_kv[key_idx, batch_idx],
                            )
                            * 0.5
                        )
                for key_idx in range((query_idx + 1) // ratio):
                    logits.append(
                        torch.dot(
                            query[query_idx, batch_idx, head_idx], compressed_kv[key_idx, batch_idx]
                        )
                        * 0.5
                    )
                expected[batch_idx, query_idx, head_idx] = torch.logsumexp(
                    torch.stack(logits), dim=0
                )

    torch.testing.assert_close(actual, expected)


def test_production_teacher_fails_fast_instead_of_allocating_eager_scores(monkeypatch):
    monkeypatch.setattr(
        fused_csa, "csa_teacher_lse_unsupported_reason", lambda *_args: "Triton is not available"
    )
    fused_teacher = MagicMock(side_effect=AssertionError("fused teacher should not be invoked"))
    eager_window = MagicMock(side_effect=AssertionError("eager window teacher was invoked"))
    eager_dense = MagicMock(side_effect=AssertionError("eager dense teacher was invoked"))
    monkeypatch.setattr(fused_csa, "fused_csa_teacher_lse", fused_teacher)
    monkeypatch.setattr(fused_csa, "_compute_csa_non_compressed_lse", eager_window)
    monkeypatch.setattr(fused_csa, "_compute_dense_csa_teacher_lse", eager_dense)

    with pytest.raises(RuntimeError, match="Refusing the eager score-matrix fallback"):
        fused_csa._compute_full_csa_teacher_lse(
            torch.empty(1, 2, 3, 4),
            torch.empty(2, 3, 4),
            torch.empty(4, 4),
            torch.empty(1, 2, 4),
            torch.empty(3),
            torch.empty(2, 1, dtype=torch.int32),
            softmax_scale=0.5,
            ratio=4,
        )

    fused_teacher.assert_not_called()
    eager_window.assert_not_called()
    eager_dense.assert_not_called()


def test_indexer_topk_pads_to_requested_width_when_compressed_kv_is_short(monkeypatch):
    class FakeDSA:
        @staticmethod
        def indexer_forward_wrapper(q, k, w, ratio):
            del k, w, ratio
            return {"scores": torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)}

        @staticmethod
        def indexer_top_k_wrapper(scores, seq_lens, top_k, next_n, return_val):
            del scores, seq_lens, next_n, return_val
            return {"indices": torch.arange(top_k, dtype=torch.int32).expand(2, -1).clone()}

    monkeypatch.setattr(fused_csa, "_DSA", FakeDSA)
    q = torch.zeros(1, 2, 2, 4)
    k = torch.zeros(1, 3, 4)
    w = torch.ones(1, 2, 2)

    indices, lengths, _, _ = fused_csa._indexer_topk_core(q, k, w, topk=5, ratio=1)

    assert indices.shape == (1, 2, 5)
    assert torch.equal(indices[..., :3], torch.tensor([[[0, 1, 2], [0, 1, 2]]]))
    assert torch.all(indices[..., 3:] == -1)
    assert torch.equal(lengths, torch.tensor([[3, 3]], dtype=torch.int32))


def test_csa_sparse_attn_flattens_and_restores_sbhd_layout():
    sq, batch, heads, dim, value_dim = 3, 2, 4, 8, 5
    query = torch.randn(sq, batch, heads, dim)
    kv = torch.randn(7, batch, dim)
    sink = torch.zeros(heads)
    indices = torch.zeros(sq * batch, 2, dtype=torch.int32)
    flat_output = torch.randn(sq * batch, heads, value_dim)
    lse = torch.randn(sq * batch, heads)

    with patch.object(
        fused_csa.CSASparseAttnFunc, "apply", return_value=(flat_output, lse, None)
    ) as apply:
        actual = fused_csa.csa_sparse_attn(query, kv, sink, indices, 0.125)

    args = apply.call_args.args
    assert args[0].shape == (sq * batch, heads, dim)
    assert args[1].shape == (7 * batch, dim)
    assert args[3] is indices
    assert actual.shape == (sq, batch, heads * value_dim)
    assert torch.equal(actual, flat_output.reshape(sq, batch, heads * value_dim))


@pytest.mark.parametrize("actual_heads", [2, 64])
def test_flash_mla_adapter_pads_and_restores_small_head_count(monkeypatch, actual_heads):
    seen = {}

    def fake_flash(q, _kv, _indices, _scale, **kwargs):
        seen["q"] = q.detach().clone()
        seen["sink"] = kwargs["attn_sink"].detach().clone()
        rows, heads, _ = q.shape
        out = torch.arange(rows * heads * 3, dtype=q.dtype).reshape(rows, heads, 3)
        lse = torch.arange(rows * heads, dtype=torch.float32).reshape(rows, heads)
        seen["out"] = out
        lse_indexer = lse + 1000
        return out, torch.empty(0), lse, lse_indexer

    monkeypatch.setattr(fused_csa, "_flash_mla_sparse_fwd", fake_flash)
    monkeypatch.setattr(fused_csa, "_get_head_padding", lambda _heads: 64)
    monkeypatch.setattr(fused_csa, "get_flash_mla_topk_alignment", lambda: 1)
    monkeypatch.setattr(torch.cuda.nvtx, "range", lambda *_args: nullcontext())

    q = torch.randn(3, actual_heads, 8)
    kv = torch.randn(5, 8)
    indices = torch.zeros(3, 4, dtype=torch.int32)
    sink = torch.linspace(-0.5, 0.25, actual_heads)

    out, lse, lse_indexer = fused_csa._csa_fwd_flash_mla(
        q, kv, indices, 0.125, d_v=3, attn_sink=sink, indexer_topk=1
    )

    assert seen["q"].shape == (3, 64, 8)
    assert torch.equal(seen["q"][:, :actual_heads], q)
    assert torch.count_nonzero(seen["q"][:, actual_heads:]) == 0
    assert torch.equal(seen["sink"][:actual_heads], sink)
    assert torch.all(seen["sink"][actual_heads:] == float("-inf"))
    assert out.shape == (3, actual_heads, 3)
    assert lse.shape == (3, actual_heads)
    assert lse_indexer.shape == (3, actual_heads)
    expected_out = torch.arange(3 * 64 * 3, dtype=q.dtype).reshape(3, 64, 3)[:, :actual_heads]
    expected_lse = torch.arange(3 * 64, dtype=torch.float32).reshape(3, 64)[:, :actual_heads]
    assert torch.equal(out, expected_out)
    assert torch.equal(lse, expected_lse)
    assert torch.equal(lse_indexer, expected_lse + 1000)

    assert out.is_contiguous()
    if actual_heads == 64:
        assert out is seen["out"]


def test_attn_target_pads_small_head_count(monkeypatch):
    seen = {}

    class FakeDSA:
        @staticmethod
        def sparse_attn_score_recompute_wrapper(q, _k, lse, indices, _scale, **kwargs):
            seen["q"] = q.detach().clone()
            seen["lse"] = lse.detach().clone()
            seen["qhead_per_kv_head"] = kwargs["qhead_per_kv_head"]
            return {"target": torch.zeros_like(indices, dtype=torch.float32)}

    monkeypatch.setattr(fused_csa, "_DSA", FakeDSA)
    q = torch.randn(1, 3, 2, 8)
    k = torch.randn(1, 4, 8)
    lse = torch.randn(1, 3, 2)
    indices = torch.zeros(1, 3, 4, dtype=torch.int32)

    target = fused_csa._compute_attn_target(q, k, lse, indices, 0.125, 2)

    assert seen["q"].shape == (1, 3, 8, 8)
    assert torch.equal(seen["q"][:, :, :2], q)
    assert torch.count_nonzero(seen["q"][:, :, 2:]) == 0
    assert torch.equal(seen["lse"][:, :, :2], lse)
    assert torch.all(seen["lse"][:, :, 2:] == float("inf"))
    assert seen["qhead_per_kv_head"] == 8
    assert target.shape == indices.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_real_attn_target_accepts_strided_bshd_views():
    """The sparse-loss path passes [s, b] -> [b, s] views without a copy; check bit-exactness."""
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("cuDNN DSA requires SM90+")
    try:
        from cudnn import DSA  # noqa: F401
    except ImportError:
        pytest.skip("cuDNN DSA is unavailable")

    torch.manual_seed(7)
    device = torch.device("cuda")
    # 64 heads so the kernel sees q itself rather than a head-padded copy; K is sliced from a
    # larger buffer like ``kv_full[kv_offset:]``.
    seqlen_q, batch, heads, dim, seqlen_k, topk, kv_offset = 256, 2, 64, 512, 256, 128, 32
    query_sbhd = torch.randn(seqlen_q, batch, heads, dim, device=device, dtype=torch.bfloat16)
    kv_full = torch.randn(kv_offset + seqlen_k, batch, dim, device=device, dtype=torch.bfloat16)
    q_view = query_sbhd.permute(1, 0, 2, 3)
    k_view = kv_full[kv_offset:].permute(1, 0, 2)
    assert not q_view.is_contiguous() and not k_view.is_contiguous()
    lse = torch.rand(batch, seqlen_q, heads, device=device) * 4 + 8
    indices = torch.rand(batch, seqlen_q, seqlen_k, device=device).argsort(-1)[..., :topk]
    indices = indices.to(torch.int32)
    indices[:, :, -5:] = -1
    args = (lse, indices, dim**-0.5, heads)

    expected = fused_csa._compute_attn_target(q_view.contiguous(), k_view.contiguous(), *args)
    actual = fused_csa._compute_attn_target(q_view, k_view, *args)

    assert torch.equal(actual, expected)


def test_dense_kl_ignores_ratio_masked_negative_infinity_scores():
    attn_score = torch.tensor([[[1.0, 0.0, 0.0]]])
    attn_l1norm = torch.tensor([[1.0]])
    index_score = torch.tensor([[[0.0, float("-inf"), float("-inf")]]])
    index_lse = torch.tensor([[0.0]])

    loss = fused_csa._kl_loss_from_dense_scores(
        attn_score, attn_l1norm, index_score, index_lse, loss_coeff=0.5
    )

    assert torch.isfinite(loss)
    assert loss.item() == 0.0


def test_fused_training_wrapper_uses_csa_namespaced_autograd_function():
    output = torch.randn(2, 1, 4)
    loss = torch.tensor(0.25)
    tensors = [torch.empty(0) for _ in range(7)]

    with patch.object(
        fused_csa.FusedCSAIndexerSparseAttnFunc, "apply", return_value=(output, loss)
    ) as apply:
        actual = fused_csa.fused_csa_indexer_sparse_attn(
            *tensors, indexer_topk=8, ratio=4, softmax_scale=0.125
        )

    apply.assert_called_once()
    assert actual[0] is output
    assert actual[1] is loss


def test_fused_dense_training_uses_full_teacher_and_compact_indices_for_backward(monkeypatch):
    seqlen, batch, heads, dim = 4, 1, 2, 3
    compressed_rows, indexer_heads, indexer_dim = 2, 2, 2
    query = torch.randn(seqlen, batch, heads, dim, requires_grad=True)
    kv_full = torch.randn(seqlen + compressed_rows, batch, dim, requires_grad=True)
    sink = torch.randn(heads, requires_grad=True)
    window = torch.tensor([[[0, -1], [0, 1], [1, 2], [2, 3]]], dtype=torch.int32)
    q_indexer = torch.randn(seqlen, batch, indexer_heads, indexer_dim, requires_grad=True)
    k_indexer = torch.randn(compressed_rows, batch, indexer_dim, requires_grad=True)
    weights = torch.randn(seqlen, batch, indexer_heads, requires_grad=True)
    selected = torch.tensor([[[-1, -1], [-1, -1], [0, -1], [1, 0]]], dtype=torch.int32)
    indexer_scores = torch.zeros(batch, seqlen, compressed_rows)

    monkeypatch.setattr(
        fused_csa,
        "_indexer_topk_core",
        lambda *_args, **_kwargs: (
            selected.clone(),
            (selected >= 0).sum(dim=-1).int(),
            indexer_scores.clone(),
            None,
        ),
    )

    flash_seen = {}

    def fake_flash(q, kv, indices, scale, **kwargs):
        del scale
        flash_seen["indices"] = indices.detach().clone()
        flash_seen["topk_length"] = kwargs["topk_length"].detach().clone()
        flash_seen["indexer_topk"] = kwargs["indexer_topk"]
        return q.new_zeros(q.shape), q.new_zeros(q.shape[:2]), None

    monkeypatch.setattr(fused_csa, "_csa_fwd_flash_mla", fake_flash)

    teacher_lse = torch.full((batch, seqlen, heads), 1.75)
    teacher_seen = {}

    def fake_fused_teacher(*args, **kwargs):
        teacher_seen["window_indices"] = args[4].detach().clone()
        teacher_seen["batch_size"] = kwargs["batch_size"]
        teacher_seen["seqlen_q"] = kwargs["seqlen_q"]
        return teacher_lse

    monkeypatch.setattr(fused_csa, "csa_teacher_lse_unsupported_reason", lambda *_args: None)
    monkeypatch.setattr(fused_csa, "fused_csa_teacher_lse", fake_fused_teacher)
    monkeypatch.setattr(
        fused_csa,
        "_compute_csa_non_compressed_lse",
        MagicMock(side_effect=AssertionError("production path used eager window teacher")),
    )
    monkeypatch.setattr(
        fused_csa,
        "_compute_dense_csa_teacher_lse",
        MagicMock(side_effect=AssertionError("production path allocated eager dense scores")),
    )

    dense_lse_seen = {}
    backward_seen = {}
    fake_dsa = SimpleNamespace()

    def fake_dense_attn(q, k, lse, scale, **kwargs):
        del q, scale, kwargs
        dense_lse_seen["lse"] = lse.detach().clone()
        shape = (batch, seqlen, k.shape[1])
        return {
            "out": torch.ones(shape),
            "denom": torch.full(shape[:2], k.shape[1], dtype=torch.float32),
        }

    def fake_dense_backward(q, w, k, *_args, **_kwargs):
        return {
            "d_index_q": torch.zeros_like(q),
            "d_index_k": torch.zeros_like(k),
            "d_weights": torch.zeros_like(w),
        }

    def fake_sparse_backward(q, kv, _out, _dout, _lse, attn_sink, indices, **kwargs):
        backward_seen["indices"] = indices.detach().clone()
        backward_seen["topk_length"] = kwargs["topk_length"].detach().clone()
        return {
            "dq": torch.zeros_like(q),
            "dkv": torch.zeros_like(kv),
            "d_sink": torch.zeros_like(attn_sink),
        }

    fake_dsa.dense_attn_score_recompute_wrapper = MagicMock(side_effect=fake_dense_attn)
    fake_dsa.dense_indexer_backward_wrapper = MagicMock(side_effect=fake_dense_backward)
    fake_dsa.indexer_backward_wrapper = MagicMock(
        side_effect=AssertionError("dense fused training must not use sparse indexer backward")
    )
    fake_dsa.sparse_attention_backward_wrapper = MagicMock(side_effect=fake_sparse_backward)
    monkeypatch.setattr(fused_csa, "_DSA", fake_dsa)

    output, indexer_loss, indices = fused_csa.fused_csa_indexer_sparse_attn(
        query,
        kv_full,
        sink,
        window,
        q_indexer,
        k_indexer,
        weights,
        indexer_topk=2,
        ratio=4,
        softmax_scale=0.5,
        loss_coeff=1.0,
        sparse_loss=False,
        kv_offset=seqlen,
        return_indices=True,
    )
    torch.testing.assert_close(indices, selected)
    assert not indices.requires_grad
    (output.sum() + indexer_loss).backward()

    assert flash_seen["indexer_topk"] == 0
    assert torch.equal(
        teacher_seen["window_indices"], fused_csa.local_to_global_flat(window, batch)
    )
    assert teacher_seen["batch_size"] == batch
    assert teacher_seen["seqlen_q"] == seqlen
    torch.testing.assert_close(dense_lse_seen["lse"], teacher_lse)
    assert torch.equal(backward_seen["topk_length"], flash_seen["topk_length"])
    assert torch.all(backward_seen["indices"] >= 0)
    valid_prefix = torch.arange(flash_seen["indices"].shape[-1]).view(1, -1) < flash_seen[
        "topk_length"
    ].view(-1, 1)
    assert torch.all(flash_seen["indices"][valid_prefix] >= 0)
    fake_dsa.dense_indexer_backward_wrapper.assert_called_once()
    fake_dsa.indexer_backward_wrapper.assert_not_called()


def test_sparse_indexer_backward_preserves_invalid_minus_one(monkeypatch):
    """Invalid top-k slots must reach the guarded cuDNN backward as ``-1``."""
    seqlen, batch, heads, dim = 3, 1, 2, 4
    compressed_rows, indexer_heads, indexer_dim = 2, 2, 3
    query = torch.randn(seqlen, batch, heads, dim, requires_grad=True)
    kv_full = torch.randn(seqlen + compressed_rows, batch, dim, requires_grad=True)
    sink = torch.randn(heads, requires_grad=True)
    window = torch.tensor([[[0, -1], [0, 1], [1, 2]]], dtype=torch.int32)
    q_indexer = torch.randn(seqlen, batch, indexer_heads, indexer_dim, requires_grad=True)
    k_indexer = torch.randn(compressed_rows, batch, indexer_dim, requires_grad=True)
    weights = torch.randn(seqlen, batch, indexer_heads, requires_grad=True)
    selected = torch.tensor([[[-1, -1], [0, -1], [1, 0]]], dtype=torch.int32)

    monkeypatch.setattr(
        fused_csa,
        "_indexer_topk_core",
        lambda *_args, **_kwargs: (
            selected.clone(),
            (selected >= 0).sum(dim=-1).int(),
            torch.zeros(batch, seqlen, compressed_rows),
            None,
        ),
    )
    monkeypatch.setattr(
        fused_csa,
        "_csa_fwd_flash_mla",
        lambda q, *_args, **_kwargs: (q.new_zeros(q.shape), q.new_zeros(q.shape[:2]), None),
    )
    monkeypatch.setattr(
        fused_csa,
        "_compute_attn_target",
        lambda *_args, **_kwargs: torch.where(
            selected >= 0,
            torch.full(selected.shape, 0.5, dtype=torch.float32),
            torch.zeros(selected.shape, dtype=torch.float32),
        ),
    )

    backward_seen = {}
    fake_dsa = SimpleNamespace()

    def fake_indexer_backward(q, w, k, _attn_score, _index_score, indices, **_kwargs):
        backward_seen["indices"] = indices.detach().clone()
        return {
            "d_index_q": torch.zeros_like(q),
            "d_index_k": torch.zeros_like(k),
            "d_weights": torch.zeros_like(w),
        }

    def fake_sparse_backward(q, kv, _out, _dout, _lse, attn_sink, _indices, **_kwargs):
        return {
            "dq": torch.zeros_like(q),
            "dkv": torch.zeros_like(kv),
            "d_sink": torch.zeros_like(attn_sink),
        }

    fake_dsa.indexer_backward_wrapper = MagicMock(side_effect=fake_indexer_backward)
    fake_dsa.sparse_attention_backward_wrapper = MagicMock(side_effect=fake_sparse_backward)
    monkeypatch.setattr(fused_csa, "_DSA", fake_dsa)

    output, indexer_loss = fused_csa.fused_csa_indexer_sparse_attn(
        query,
        kv_full,
        sink,
        window,
        q_indexer,
        k_indexer,
        weights,
        indexer_topk=2,
        ratio=4,
        softmax_scale=0.5,
        loss_coeff=1.0,
        sparse_loss=True,
        kv_offset=seqlen,
    )
    (output.sum() + indexer_loss).backward()

    assert torch.equal(backward_seen["indices"], selected)
    assert torch.all(backward_seen["indices"][selected < 0] == -1)
    fake_dsa.indexer_backward_wrapper.assert_called_once()


@pytest.mark.parametrize("sparse_loss", [False, True])
@pytest.mark.parametrize("include_indexer_loss", [False, True])
@pytest.mark.parametrize("return_indices", [False, True])
def test_zero_indexer_loss_skips_teacher_and_preserves_gradients(
    monkeypatch, sparse_loss, include_indexer_loss, return_indices
):
    """Disabling the auxiliary loss must leave only Top-K and attention work."""
    seqlen, batch, heads, dim = 8, 2, 64, 512
    compressed_rows, indexer_heads, indexer_dim, topk = 2, 64, 128, 512
    query = torch.randn(seqlen, batch, heads, dim, requires_grad=True)
    kv_full = torch.randn(seqlen + compressed_rows, batch, dim, requires_grad=True)
    sink = torch.randn(heads, requires_grad=True)
    q_indexer = torch.randn(seqlen, batch, indexer_heads, indexer_dim, requires_grad=True)
    k_indexer = torch.randn(compressed_rows, batch, indexer_dim, requires_grad=True)
    weights = torch.randn(seqlen, batch, indexer_heads, requires_grad=True)
    window = torch.arange(seqlen, dtype=torch.int32).view(1, seqlen, 1).expand(batch, -1, -1)
    selected = torch.full((batch, seqlen, topk), -1, dtype=torch.int32)
    selected[:, 3:, 0] = 0
    selected[:, 7:, 1] = 1
    topk_call = MagicMock(
        return_value=(
            selected,
            (selected >= 0).sum(dim=-1).int(),
            torch.zeros(batch, seqlen, compressed_rows),
            None,
        )
    )
    monkeypatch.setattr(fused_csa, "_indexer_topk_core", topk_call)

    # Use a differentiable toy attention to exercise the actual custom autograd
    # function without requiring either GPU backend.
    def fake_attention_forward(q, kv, _indices, _scale, *, attn_sink, **_kwargs):
        out = q + kv.mean(dim=0) + attn_sink.view(1, -1, 1)
        return out, q.new_zeros(q.shape[:2]), None

    def fake_attention_backward(q, kv, _out, d_out, _lse, _sink, *_args, **_kwargs):
        d_kv = d_out.sum(dim=(0, 1)).unsqueeze(0).expand_as(kv) / kv.shape[0]
        return {"dq": d_out.clone(), "dkv": d_kv, "d_sink": d_out.sum(dim=(0, 2))}

    attention_forward = MagicMock(side_effect=fake_attention_forward)
    attention_backward = MagicMock(side_effect=fake_attention_backward)
    monkeypatch.setattr(fused_csa, "_csa_fwd_flash_mla", attention_forward)

    unexpected = MagicMock(side_effect=AssertionError("disabled indexer loss performed loss work"))
    for name in (
        "_compute_attn_target",
        "_compute_full_csa_teacher_lse",
        "_compute_dense_attn_score",
        "_kl_loss_from_target_predict",
        "_kl_loss_from_dense_scores",
    ):
        monkeypatch.setattr(fused_csa, name, unexpected)
    for name in ("logaddexp", "logsumexp", "softmax"):
        monkeypatch.setattr(torch, name, unexpected)
    monkeypatch.setattr(
        fused_csa,
        "_DSA",
        SimpleNamespace(
            indexer_backward_wrapper=unexpected,
            dense_indexer_backward_wrapper=unexpected,
            sparse_attention_backward_wrapper=attention_backward,
        ),
    )

    output, indexer_loss, *published = fused_csa.fused_csa_indexer_sparse_attn(
        query,
        kv_full,
        sink,
        window,
        q_indexer,
        k_indexer,
        weights,
        indexer_topk=topk,
        ratio=4,
        softmax_scale=0.5,
        loss_coeff=0.0,
        sparse_loss=sparse_loss,
        kv_offset=seqlen,
        return_indices=return_indices,
    )
    if return_indices:
        (indices,) = published
        torch.testing.assert_close(indices, selected)
        assert not indices.requires_grad
    else:
        assert not published
    assert indexer_loss.shape == torch.Size([])
    assert indexer_loss.dtype == torch.float32
    assert indexer_loss.item() == 0.0
    objective = 2.0 * output.sum()
    if include_indexer_loss:
        objective = objective + 3.0 * indexer_loss
    objective.backward()

    topk_call.assert_called_once()
    attention_forward.assert_called_once()
    attention_backward.assert_called_once()
    unexpected.assert_not_called()
    torch.testing.assert_close(query.grad, torch.full_like(query, 2.0))
    expected_kv_grad = 2.0 * seqlen * heads / (seqlen + compressed_rows)
    torch.testing.assert_close(kv_full.grad, torch.full_like(kv_full, expected_kv_grad))
    torch.testing.assert_close(sink.grad, torch.full_like(sink, 2.0 * seqlen * batch * dim))
    for indexer_input in (q_indexer, k_indexer, weights):
        assert indexer_input.grad is not None
        torch.testing.assert_close(indexer_input.grad, torch.zeros_like(indexer_input))


@pytest.mark.parametrize("reuse", [False, True])
def test_ratio4_training_dispatch_never_touches_native_dense_fallback(monkeypatch, reuse):
    from contextlib import nullcontext

    from megatron.core.transformer.loop.cross_loop_kv import CrossLoopPass
    import torch.nn as nn

    from megatron.core.transformer.experimental_attention_variant import csa as csa_module

    module = csa_module.CompressedSparseAttention.__new__(csa_module.CompressedSparseAttention)
    nn.Module.__init__(module)
    module.use_fused_kernels = True
    module.compress_ratio = 4
    module.window_size = 2
    module.softmax_scale = 0.5
    module.attn_sink = nn.Parameter(torch.zeros(2))
    module.num_attention_heads = module.attn_sink.numel()
    module.n_local_heads = module.num_attention_heads
    module.layer_number = 1
    module.pg_collection = SimpleNamespace(cp=None)
    module.config = SimpleNamespace(
        cuda_graph_impl="none",
        loop_reuse_indexer=reuse,
        dsa_indexer_loss_coeff=0.0,
        dsa_indexer_use_sparse_loss=False,
        calculate_per_token_loss=False,
        num_layers=1,
        mtp_num_layers=0,
        dsa_indexer_precision="bf16",
        deterministic_mode=False,
    )

    class FakeCompressor:
        def __call__(self, x):
            return x.new_zeros(1, x.shape[1], 3)

    class FakeIndexer:
        index_topk = 2
        softmax_scale = 0.25

        def forward_before_topk(self, x, qr, packed_seq_params):
            return (x.new_zeros(4, 1, 2, 2), x.new_zeros(1, 1, 2), qr.new_zeros(4, 1, 2))

    module.__dict__["compressor"] = FakeCompressor()
    module.__dict__["indexer"] = FakeIndexer()
    module.train()
    monkeypatch.setattr(module, "_get_bshd_compact_indexer_workspace", lambda *_a, **_k: None)
    monkeypatch.setattr(
        csa_module, "_OutputInverseRope", lambda *_a, **_k: SimpleNamespace(fused_params=object())
    )

    expected = torch.randn(4, 1, 6)
    selected = torch.tensor([[[-1], [-1], [-1], [0]]], dtype=torch.int32)
    results = (expected, torch.tensor(0.0))
    if reuse:
        results += (selected,)
    fused_call = MagicMock(return_value=results)
    selected_attention = MagicMock(return_value=expected + 1)
    monkeypatch.setattr(csa_module, "csa_sparse_attn", selected_attention)
    indexer = MagicMock(wraps=module.indexer.forward_before_topk)
    monkeypatch.setattr(module.indexer, "forward_before_topk", indexer)
    monkeypatch.setattr(csa_module, "fused_csa_indexer_sparse_attn", fused_call)
    monkeypatch.setattr(csa_module, "nvtx_range_push", lambda *_args: None)
    monkeypatch.setattr(csa_module, "nvtx_range_pop", lambda *_args: None)
    monkeypatch.setattr(
        csa_module,
        "unfused_compressed_sparse_attn",
        MagicMock(side_effect=AssertionError("native final attention fallback was used")),
    )
    monkeypatch.setattr(
        csa_module,
        "_compute_unfused_csa_non_compressed_lse",
        MagicMock(side_effect=AssertionError("native dense teacher allocation was used")),
    )
    monkeypatch.setattr(
        csa_module.FusedDSAIndexerLoss,
        "apply",
        MagicMock(side_effect=AssertionError("native FusedDSAIndexerLoss was used")),
    )
    monkeypatch.setattr(csa_module.DSAIndexerLossAutoScaler, "apply", lambda output, _loss: output)

    query = torch.randn(4, 1, 2, 3)
    key = torch.randn(4, 1, 1, 3)
    x = torch.randn(4, 1, 5)
    qr = torch.randn(4, 1, 2)
    saved = {}
    with CrossLoopPass(step=0, saved=saved).activate() if reuse else nullcontext():
        actual = module.forward(query, key, key, None, x=x, qr=qr)

    assert actual is expected
    assert fused_call.call_args.kwargs["cuda_graph"] is False
    assert fused_call.call_args.kwargs["return_indices"] is reuse
    if reuse:
        # Fresh loop inputs must consume the source indices and current local window.
        with CrossLoopPass(step=1, saved=saved).activate():
            replay = module.forward(-query, -key, -key, None, x=-x, qr=-qr)
        assert replay is selected_attention.return_value
        selected_attention.assert_called_once()
        torch.testing.assert_close(selected_attention.call_args.args[0], -query)
        torch.testing.assert_close(selected_attention.call_args.args[1][:4], -key.squeeze(-2))
        indices = selected_attention.call_args.args[3]
        lengths = selected_attention.call_args.kwargs["topk_length"]
        assert lengths.tolist() == [1, 2, 2, 3]
        assert [row[:length].tolist() for row, length in zip(indices, lengths)] == [
            [0],
            [0, 1],
            [1, 2],
            [4, 2, 3],
        ]
    indexer.assert_called_once()
    fused_call.assert_called_once()


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("loss_coeff", [0.0, 0.3])
def test_ratio4_no_grad_and_training_forward_key_order(monkeypatch, deterministic, loss_coeff):
    """Exercise both real dispatch paths; only the backend computations are mocked.

    Dev lowers the forward-only path like the grad-enabled path (compressed ids, then
    window ids), so FlashMLA sees one key order with and without grad in every mode.
    """
    from megatron.core.transformer.experimental_attention_variant import csa as csa_module

    sequence, batch, heads, dim = 8, 2, 2, 4
    selected = torch.full((batch, sequence, 3), -1, dtype=torch.int32)
    selected[:, 3:, 0] = 0
    selected[:, 7:, 1] = 1
    q_indexer = torch.zeros(sequence, batch, heads, dim)
    k_indexer = torch.zeros(sequence // 4, batch, dim)
    weights = torch.zeros(sequence, batch, heads)
    module = csa_module.CompressedSparseAttention.__new__(csa_module.CompressedSparseAttention)
    torch.nn.Module.__init__(module)
    module.use_fused_kernels = True
    module.compress_ratio = 4
    module.window_size = 3
    module.softmax_scale = 0.5
    module.attn_sink = torch.nn.Parameter(torch.zeros(heads))
    module.num_attention_heads = heads
    module.n_local_heads = heads
    module.pg_collection = SimpleNamespace(cp=None)
    module.layer_number = 1
    module.config = SimpleNamespace(
        dsa_indexer_loss_coeff=loss_coeff,
        dsa_indexer_use_sparse_loss=True,
        calculate_per_token_loss=False,
        deterministic_mode=deterministic,
        num_layers=1,
        mtp_num_layers=0,
        cuda_graph_impl="none",
        dsa_indexer_precision="bf16",
    )
    module.__dict__["compressor"] = lambda x: x.new_zeros(sequence // 4, batch, dim)
    module.__dict__["indexer"] = SimpleNamespace(
        index_topk=selected.shape[-1],
        softmax_scale=0.5,
        forward_before_topk=lambda _x, _qr, *_args: (q_indexer, k_indexer, weights),
    )
    module.train()
    monkeypatch.setattr(module, "_get_bshd_compact_indexer_workspace", lambda *_a, **_k: None)
    topk_modes = []

    # Dev routes both the forward-only ``indexer_topk`` and the fused training
    # Function through ``_indexer_topk_core``.
    def fake_topk(_q, _k, _w, topk, ratio=4, *, deterministic=False, return_softmax=False, **_kw):
        topk_modes.append(deterministic)
        predict = (selected >= 0).float() * 0.5 if return_softmax else None
        return selected.clone(), (selected >= 0).sum(-1).int(), None, predict

    captured = []

    def fake_flash(query, _kv, indices, _scale, *, topk_length, **_kwargs):
        captured.append((indices.clone(), topk_length.clone()))
        # Make the fake result sensitive to slot order as the real online softmax is.
        slots = torch.arange(1, indices.shape[-1] + 1)
        value = (indices.clamp_min(0) * slots).sum(-1).to(query.dtype)
        output = value[:, None, None].expand_as(query).clone()
        return output, query.new_zeros(query.shape[:2]), None

    monkeypatch.setattr(fused_csa, "_indexer_topk_core", fake_topk)
    monkeypatch.setattr(fused_csa, "_csa_fwd_flash_mla", fake_flash)
    # Compare ids at their natural width on any device; FlashMLA alignment pads with -1.
    monkeypatch.setattr(fused_csa, "get_flash_mla_topk_alignment", lambda: 1)
    monkeypatch.setattr(
        fused_csa, "_compute_attn_target", lambda *_args, **_kwargs: (selected >= 0).float() * 0.5
    )
    monkeypatch.setattr(
        fused_csa,
        "_DSA",
        SimpleNamespace(
            indexer_backward_wrapper=lambda q, w, k, *_args, **_kwargs: {
                "d_index_q": torch.zeros_like(q),
                "d_index_k": torch.zeros_like(k),
                "d_weights": torch.zeros_like(w),
            }
        ),
    )
    # Dev applies the inverse output RoPE from rotary_pos_emb; keep it out of this
    # key-order check so the output stays the order-sensitive fake value.
    monkeypatch.setattr(
        csa_module,
        "_OutputInverseRope",
        lambda *_args, **_kwargs: SimpleNamespace(fused_params=None, apply=lambda t: t),
    )
    monkeypatch.setattr(csa_module, "nvtx_range_push", lambda *_args: None)
    monkeypatch.setattr(csa_module, "nvtx_range_pop", lambda *_args: None)
    monkeypatch.setattr(
        csa_module.DSAIndexerLossLoggingHelper, "save_loss_to_tracker", lambda **_kwargs: None
    )
    query = torch.zeros(sequence, batch, heads, dim, requires_grad=True)
    key = torch.zeros(sequence, batch, 1, dim)
    x = torch.zeros(sequence, batch, dim)
    outputs = []
    for grad_enabled in (False, True, False, True):
        with torch.set_grad_enabled(grad_enabled):
            output = module(query, key, key, None, x=x, qr=x)
        assert output.requires_grad == grad_enabled
        outputs.append(output.detach())

    window = csa_module.get_window_topk_idxs(module.window_size, batch, sequence, query.device)
    compressed = torch.where(selected >= 0, selected + sequence, -1)
    training_order, expected_lengths = fused_csa.build_flat_topk_idxs(
        compressed, window, batch_size=batch, compact=True
    )
    default_order, _ = fused_csa.build_flat_topk_idxs(
        window, compressed, batch_size=batch, compact=True
    )
    assert not torch.equal(training_order, default_order)
    assert (training_order == -1).any()
    assert len(captured) == 4
    for indices, lengths in captured:
        assert torch.equal(indices, training_order), "no-grad and training key order differ"
        assert torch.equal(lengths, expected_lengths)
    assert topk_modes == [deterministic] * 4
    assert torch.equal(outputs[0], outputs[2]) and torch.equal(outputs[1], outputs[3])
    assert torch.equal(outputs[0], outputs[1])


def test_public_surface_is_csa_namespaced_and_keeps_dev_cp_entrypoint():
    assert "csa_sparse_attn" in fused_csa.__all__
    assert "fused_csa_indexer_sparse_attn" in fused_csa.__all__
    assert not hasattr(fused_csa, "dsa_sparse_attn")
    assert hasattr(fused_csa, "FusedCSAIndexerSparseAttnFromTopkFunc")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_real_sbhd_teacher_lse_kernel_matches_bounded_reference():
    torch.manual_seed(41)
    device = torch.device("cuda")
    batch, seqlen_q, heads, dim = 2, 23, 16, 32
    seqlen_full, seqlen_compressed, window_width, ratio = 23, 9, 5, 3
    query = torch.randn(seqlen_q, batch, heads, dim, device=device, dtype=torch.bfloat16)
    full_kv = torch.randn(seqlen_full, batch, dim, device=device, dtype=torch.bfloat16)
    compressed_kv = torch.randn(batch, seqlen_compressed, dim, device=device, dtype=torch.bfloat16)
    sink = torch.randn(heads, device=device, dtype=torch.float32)
    window_local = torch.randint(
        0, seqlen_full, (batch, seqlen_q, window_width), device=device, dtype=torch.int32
    )
    window_local[:, ::4, -1] = -1
    window_global = fused_csa.local_to_global_flat(window_local, batch)
    query_flat = query.reshape(seqlen_q * batch, heads, dim)
    full_kv_flat = full_kv.reshape(seqlen_full * batch, dim)

    if not can_use_fused_csa_teacher_lse(
        query_flat, full_kv_flat, compressed_kv, sink, window_global
    ):
        pytest.skip("Triton CSA teacher-LSE kernel is unavailable")

    actual = fused_csa_teacher_lse(
        query_flat,
        full_kv_flat,
        compressed_kv,
        sink,
        window_global,
        softmax_scale=dim**-0.5,
        ratio=ratio,
        batch_size=batch,
        seqlen_q=seqlen_q,
    )
    non_compressed = fused_csa._compute_csa_non_compressed_lse(
        query_flat, full_kv_flat, sink, window_global, dim**-0.5
    )
    non_compressed = non_compressed.reshape(seqlen_q, batch, heads).permute(1, 0, 2).contiguous()
    expected = fused_csa._compute_dense_csa_teacher_lse(
        query.permute(1, 0, 2, 3).contiguous(), compressed_kv, non_compressed, dim**-0.5, ratio
    )
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=1e-2)


# Disabled in dev (flaky_in_dev) and LTS (flaky) CI because the CI image builds
# flash_mla with FLASH_MLA_DISABLE_SM90=1. Re-enable once SM90 kernels are included.
@pytest.mark.flaky
@pytest.mark.flaky_in_dev
@pytest.mark.parametrize("num_heads", [1, 2])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_real_fused_sbhd_forward_backward_matches_native_reference(num_heads):
    """Compare small-head FlashMLA/cuDNN forward and backward with native CSA."""
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("fused CSA requires SM90+")
    try:
        from cudnn import DSA  # noqa: F401
        from flash_mla import flash_mla_sparse_fwd  # noqa: F401
    except ImportError:
        pytest.skip("fused CSA dependencies are unavailable")

    from megatron.core.transformer.experimental_attention_variant.csa import (
        get_window_topk_idxs,
        unfused_compressed_sparse_attn,
    )

    torch.manual_seed(1234)
    seq = 128
    query = torch.randn(seq, 1, num_heads, 512, device="cuda", dtype=torch.bfloat16) * 0.05
    kv = torch.randn(seq, 1, 512, device="cuda", dtype=torch.bfloat16) * 0.05
    sink = torch.zeros(num_heads, device="cuda", dtype=torch.float32)
    # Gather backward accumulates repeated-key contributions in the leaf dtype.
    # Keep the reference leaves FP32 so BF16 indexed accumulation does not obscure
    # fused-kernel errors; both paths still start from the same BF16 input values.
    query_native = query.detach().clone().float().requires_grad_(True)
    query_fused = query.detach().clone().requires_grad_(True)
    kv_native = kv.detach().clone().float().requires_grad_(True)
    kv_fused = kv.detach().clone().requires_grad_(True)
    sink_native = sink.detach().clone().requires_grad_(True)
    sink_fused = sink.detach().clone().requires_grad_(True)
    local_indices = get_window_topk_idxs(seq, 1, seq, query.device).int()
    flat_indices, _ = fused_csa.build_flat_topk_idxs(local_indices, batch_size=1)

    expected = unfused_compressed_sparse_attn(
        query_native, kv_native, sink_native, local_indices, 512**-0.5
    )
    actual = fused_csa.csa_sparse_attn(query_fused, kv_fused, sink_fused, flat_indices, 512**-0.5)

    torch.testing.assert_close(actual.float(), expected.float(), rtol=3e-2, atol=3e-2)
    expected.float().sum().backward()
    actual.float().sum().backward()
    torch.testing.assert_close(
        query_fused.grad.float(), query_native.grad.float(), rtol=5e-2, atol=5e-2
    )
    torch.testing.assert_close(kv_fused.grad.float(), kv_native.grad.float(), rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(
        sink_fused.grad.float(), sink_native.grad.float(), rtol=5e-2, atol=5e-2
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("loss_coeff", [0.0, 1e-2])
def test_real_fused_cross_loop_selection_and_shared_kv_gradients(monkeypatch, loss_coeff):
    """Check two FlashMLA passes against dense FP32 attention masked to the source selection."""
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("cross-loop compact indexer coverage requires SM100+")
    cudnn = pytest.importorskip("cudnn")
    if not hasattr(cudnn, "DSA"):
        pytest.skip("cuDNN Frontend lacks the DSA namespace")
    pytest.importorskip("flash_mla")

    from megatron.core.transformer.experimental_attention_variant.csa import (
        CompressedSparseAttention,
        get_window_topk_idxs,
    )

    torch.manual_seed(491)
    seq, batch, heads, dim, ratio, topk = 128, 1, 2, 512, 4, 16
    options = dict(device="cuda", dtype=torch.bfloat16)

    def make_input(*shape):
        return (torch.randn(*shape, **options) * 0.25).requires_grad_()

    q1, q2 = (make_input(seq, batch, heads, dim) for _ in range(2))
    local1, local2 = (make_input(seq, batch, dim) for _ in range(2))
    shared = make_input(seq // ratio, batch, dim)
    sink = torch.zeros(heads, device="cuda", dtype=torch.float32, requires_grad=True)
    window = get_window_topk_idxs(8, batch, seq, q1.device)
    scale = dim**-0.5
    layer = SimpleNamespace(
        softmax_scale=scale,
        attn_sink=sink,
        config=SimpleNamespace(deterministic_mode=False, cuda_graph_impl="none"),
    )

    index_inputs = (
        make_input(seq, batch, 64, 128),
        make_input(seq // ratio, batch, 128),
        make_input(seq, batch, 64),
    )
    with patch.object(fused_csa, "_indexer_topk_core", wraps=fused_csa._indexer_topk_core) as score:
        out1, index_loss, selected = fused_csa.fused_csa_indexer_sparse_attn(
            q1,
            torch.cat((local1, shared)),
            sink,
            window,
            *index_inputs,
            indexer_topk=topk,
            ratio=ratio,
            softmax_scale=scale,
            indexer_softmax_scale=128**-0.5,
            kv_offset=seq,
            loss_coeff=loss_coeff,
            sparse_loss=True,
            calculate_per_token_loss=True,
            return_indices=True,
        )
        producer_calls = score.call_count  # A dense fallback can split source rows into chunks.
        out2 = CompressedSparseAttention._forward_fused_selected_indices(
            layer, q2, torch.cat((local2, shared)), seq, window, selected
        )
    assert producer_calls > 0 and score.call_count == producer_calls
    valid_counts = torch.arange(1, seq + 1, device="cuda").view(1, seq, 1) // ratio
    assert ((selected == -1) | ((selected >= 0) & (selected < valid_counts))).all()
    assert (selected[0, -1] >= 0).sum().item() == topk < seq // ratio

    # Build a dense mask and FP32 oracle so shared-row gradients accumulate in FP32.
    # Native sparse gathers from BF16 KV would scatter-add repeated rows in BF16.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    eligible_ids = torch.cat((window, torch.where(selected >= 0, seq + selected, -1)), dim=-1)
    rows = torch.arange(seq + seq // ratio, device="cuda")
    allowed = (eligible_ids.unsqueeze(-1) == rows).any(dim=-2)  # [batch, query, key]
    leaves = (q1, q2, local1, local2, shared, sink)
    refs = tuple(t.detach().float().requires_grad_() for t in leaves)

    def dense_reference(q, local, compressed, attn_sink):
        bank = torch.cat((local, compressed))
        logits = torch.einsum("sbhd,kbd->bhsk", q, bank) * scale
        logits = logits.masked_fill(~allowed.unsqueeze(1), -torch.inf)
        sink_logits = attn_sink.view(1, heads, 1, 1).expand(batch, -1, seq, 1)
        weights = torch.softmax(torch.cat((logits, sink_logits), -1), -1)[..., :-1]
        return torch.einsum("bhsk,kbd->sbhd", weights, bank).flatten(2)

    ref1 = dense_reference(refs[0], refs[2], refs[4], refs[5])
    ref2 = dense_reference(refs[1], refs[3], refs[4], refs[5])
    for actual, ref in ((out1, ref1), (out2, ref2)):
        torch.testing.assert_close(actual.float(), ref, rtol=3e-2, atol=1e-2)
    gradients = tuple(torch.randn_like(t) for t in (out1, out2))
    assert torch.isfinite(index_loss)
    assert (index_loss.item() != 0.0) == (loss_coeff > 0)
    all_grads = torch.autograd.grad(
        (out1, out2, index_loss), leaves + index_inputs, gradients + (torch.ones_like(index_loss),)
    )
    actual_grads = all_grads[: len(leaves)]
    for name, grad in zip(("index_query", "index_key", "index_weights"), all_grads[len(leaves) :]):
        assert grad.isfinite().all(), name
        assert (grad.count_nonzero().item() != 0) == (loss_coeff > 0), name
    reference_grads = torch.autograd.grad((ref1, ref2), refs, tuple(g.float() for g in gradients))
    names = (
        "query_pass_1",
        "query_pass_2",
        "local_kv_pass_1",
        "local_kv_pass_2",
        "shared_kv",
        "sink",
    )
    for name, actual, ref in zip(names, actual_grads, reference_grads):
        torch.testing.assert_close(
            actual.float(), ref, rtol=5e-2, atol=3e-2, msg=lambda msg: f"{name} gradient: {msg}"
        )
