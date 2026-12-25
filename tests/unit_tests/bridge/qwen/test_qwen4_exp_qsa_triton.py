# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit and numerical parity tests for Qwen4-Exp QSA Triton indexer and GQAK kernels."""

from __future__ import annotations

import math

import pytest
import torch

from megatron.bridge.models.qwen.qwen4_exp.modeling import qsa, qsa_kernels
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_selection import select_document_blocks
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import (
    Qwen4ExpModelConfig,
    Qwen4ExpTransformerConfig,
)
from megatron.core.packed_seq_params import PackedSeqParams

pytestmark = pytest.mark.unit

_NEEDS_TRITON_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or not qsa_kernels.HAVE_TRITON, reason="needs CUDA and Triton"
)


def _make_layout(
    *, packed: bool, doc_lens: tuple[int, ...] = (64, 144, 48), batch: int = 2, seq: int = 128
) -> tuple[torch.Tensor, torch.Tensor, PackedSeqParams | None, int, int]:
    device = torch.device("cuda")
    if packed:
        cu = [0]
        for dl in doc_lens:
            cu.append(cu[-1] + dl)
        cu_t = torch.tensor(cu, dtype=torch.int32, device=device)
        params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_t,
            cu_seqlens_kv=cu_t,
            max_seqlen_q=max(doc_lens),
            max_seqlen_kv=max(doc_lens),
        )
        total = cu[-1]
        doc_ids, positions, max_doc_len = qsa._sequence_layout(1, total, params, device)
        return doc_ids, positions, params, 1, total
    doc_ids, positions, max_doc_len = qsa._sequence_layout(batch, seq, None, device)
    return doc_ids, positions, None, batch, seq


def _pool_keys(
    raw_keys: torch.Tensor,
    doc_ids: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    max_doc_len: int,
    num_docs: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    indexer = qsa.QSAIndexer.__new__(qsa.QSAIndexer)
    indexer.compress_ratio = compress_ratio
    pooled, _, block_valid = indexer._pool_keys(
        raw_keys, doc_ids.reshape(-1), positions.reshape(-1), max_doc_len, num_docs=num_docs
    )
    return pooled, block_valid


@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize("packed", [False, True], ids=("batched", "packed"))
@pytest.mark.parametrize("use_radix", [True, False], ids=("radix", "torch_topk"))
@pytest.mark.parametrize(
    "doc_lens",
    [(64, 144, 48), (19, 137, 23), (12, 116)],
    ids=("aligned", "unaligned", "c_aligned_not_sb_aligned"),
)
def test_compact_indexer_matches_reference_bitset_mask(packed, use_radix, doc_lens):
    """Compact Triton BF16 scorer + Radix Top-K produces the same block mask as reference."""
    if not packed and doc_lens != (64, 144, 48):
        pytest.skip("doc_lens only applies to packed layout")
    torch.manual_seed(42)
    compress_ratio = 4
    block_topk = 16
    heads, dim = 4, 128

    doc_ids, positions, params, b, s = _make_layout(
        packed=packed, doc_lens=doc_lens, batch=2, seq=128
    )
    max_doc_len = max(doc_lens) if packed else s
    q_flat = torch.randn(b * s, heads, dim, device="cuda", dtype=torch.bfloat16)
    k_flat = torch.randn(b * s, dim, device="cuda", dtype=torch.bfloat16)
    pooled, block_valid = _pool_keys(
        k_flat, doc_ids, positions, compress_ratio, max_doc_len, None if packed else b
    )

    # Compare against reference with BF16-rounded scores (same matmul input precision).
    ref_bits, ref_all = select_document_blocks(
        q_flat,
        pooled,
        block_valid,
        doc_ids.reshape(-1),
        positions.reshape(-1),
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        unpacked_sequence_length=None if packed else s,
    )
    compact, cmp_all = qsa_kernels.select_document_blocks_compact(
        q_flat,
        pooled,
        block_valid,
        doc_ids.reshape(-1),
        positions.reshape(-1),
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        unpacked_sequence_length=None if packed else s,
        use_radix=use_radix,
    )
    assert cmp_all == ref_all
    assert not ref_all

    ref_sel = qsa.QSASelection(
        doc_ids=doc_ids,
        positions=positions,
        selected_bits=ref_bits.reshape(-1).contiguous(),
        bits_per_row=ref_bits.shape[1],
        bits_per_row_t=torch.tensor(ref_bits.shape[1], device="cuda", dtype=torch.int64),
        compress_ratio=compress_ratio,
        all_selected=ref_all,
    )
    ref_mask = qsa.build_qsa_dense_mask(ref_sel, s)
    cmp_mask = qsa_kernels.build_dense_mask_from_compact(compact)

    # BF16 vs FP32 matmul can differ only on razor-close score ties; verify >=99.9% exact match
    # and exact selected-token count per query.
    assert ref_mask.sum(dim=-1).equal(cmp_mask.sum(dim=-1))
    mismatch_rate = (ref_mask != cmp_mask).float().mean().item()
    assert mismatch_rate < 1e-3, f"Unexpected mask mismatch rate: {mismatch_rate}"


@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize("packed", [False, True], ids=("batched", "packed"))
@pytest.mark.parametrize("bwd_mode", ["csr", "atomic", "deterministic"])
@pytest.mark.parametrize(
    "doc_lens",
    [(64, 144, 48), (19, 137, 23), (12, 116)],
    ids=("aligned", "unaligned", "c_aligned_not_sb_aligned"),
)
def test_triton_gqak_forward_backward_parity_with_dense_masked(packed, bwd_mode, doc_lens):
    """Triton GQAK forward & dQ/dK/dV match dense-masked SDPA across CSR, atomic & deterministic."""
    if not packed and doc_lens != (64, 144, 48):
        pytest.skip("doc_lens only applies to packed layout")
    torch.manual_seed(123)
    compress_ratio = 4
    block_topk = 16
    heads, kv_heads, head_dim = 16, 2, 128
    idx_heads, idx_dim = 4, 64

    doc_ids, positions, params, b, s = _make_layout(
        packed=packed, doc_lens=doc_lens, batch=2, seq=128
    )
    max_doc_len = max(doc_lens) if packed else s
    q_idx = torch.randn(b * s, idx_heads, idx_dim, device="cuda", dtype=torch.bfloat16)
    k_idx = torch.randn(b * s, idx_dim, device="cuda", dtype=torch.bfloat16)
    pooled, block_valid = _pool_keys(
        k_idx, doc_ids, positions, compress_ratio, max_doc_len, None if packed else b
    )
    compact, all_selected = qsa_kernels.select_document_blocks_compact(
        q_idx,
        pooled,
        block_valid,
        doc_ids.reshape(-1),
        positions.reshape(-1),
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        unpacked_sequence_length=None if packed else s,
        use_radix=True,
    )
    selection = qsa.QSASelection(
        doc_ids=doc_ids,
        positions=positions,
        selected_bits=torch.empty(0, dtype=torch.uint8, device="cuda"),
        bits_per_row=0,
        bits_per_row_t=torch.tensor(0, dtype=torch.int64, device="cuda"),
        compress_ratio=compress_ratio,
        all_selected=all_selected,
        compact=compact,
    )

    q_shape = (s, heads, head_dim) if packed else (s, b, heads, head_dim)
    kv_shape = (s, kv_heads, head_dim) if packed else (s, b, kv_heads, head_dim)
    q_base = torch.randn(q_shape, device="cuda", dtype=torch.bfloat16) * 0.5
    k_base = torch.randn(kv_shape, device="cuda", dtype=torch.bfloat16) * 0.5
    v_base = torch.randn(kv_shape, device="cuda", dtype=torch.bfloat16) * 0.5
    out_shape = (s, heads * head_dim) if packed else (s, b, heads * head_dim)
    grad_out = torch.randn(out_shape, device="cuda", dtype=torch.bfloat16)

    def _run(backend: str, mode: str = "csr", det: bool = False):
        core = qsa.QSACoreAttention.__new__(qsa.QSACoreAttention)
        torch.nn.Module.__init__(core)
        core.config = type("Config", (), {"qsa_force_sparse": True, "qsa_triton_bwd_mode": mode})()
        core.softmax_scale = 1.0 / math.sqrt(head_dim)
        core.sparse_backend = backend
        core.triton_bwd_mode = mode
        core.set_selection(selection)

        q = q_base.clone().detach().requires_grad_()
        k = k_base.clone().detach().requires_grad_()
        v = v_base.clone().detach().requires_grad_()
        prev_det = torch.are_deterministic_algorithms_enabled()
        prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        if det:
            torch.use_deterministic_algorithms(True)
        try:
            out = core(q, k, v, None, packed_seq_params=params)
            out.backward(grad_out)
        finally:
            if det:
                torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        return out.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

    ref_out, ref_gq, ref_gk, ref_gv = _run("dense_masked")
    is_det = bwd_mode == "deterministic"
    tri_out, tri_gq, tri_gk, tri_gv = _run("triton", mode="csr" if is_det else bwd_mode, det=is_det)

    torch.testing.assert_close(tri_out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(tri_gq, ref_gq, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(tri_gk, ref_gk, atol=4e-2, rtol=4e-2)
    torch.testing.assert_close(tri_gv, ref_gv, atol=4e-2, rtol=4e-2)


@_NEEDS_TRITON_CUDA
def test_triton_gqak_tail_only_deterministic():
    """Deterministic mode handles sequences where every query attends only to its tail block."""
    torch.manual_seed(7)
    compress_ratio = 4
    heads, kv_heads, head_dim = 12, 2, 256
    doc_ids, positions, params, b, s = _make_layout(packed=True, doc_lens=(3, 2, 3))
    compact = qsa_kernels.QSACompactSelection(
        selected_blocks=torch.empty((b, s, 0), dtype=torch.int16, device="cuda"),
        n_valid_blks=torch.zeros((b, s), dtype=torch.int32, device="cuda"),
        doc_start=torch.tensor([[0, 0, 0, 3, 3, 5, 5, 5]], dtype=torch.int32, device="cuda"),
        tail_base=torch.tensor([[0, 0, 0, 3, 3, 5, 5, 5]], dtype=torch.int32, device="cuda"),
        q_pos=torch.arange(s, dtype=torch.int32, device="cuda").unsqueeze(0),
        S_kv=s,
        compress_ratio=compress_ratio,
        blk_is_u16=True,
        doc_start_aligned=False,
    )
    selection = qsa.QSASelection(
        doc_ids=doc_ids,
        positions=positions,
        selected_bits=torch.empty(0, dtype=torch.uint8, device="cuda"),
        bits_per_row=0,
        bits_per_row_t=torch.tensor(0, dtype=torch.int64, device="cuda"),
        compress_ratio=compress_ratio,
        all_selected=False,
        compact=compact,
    )
    q = torch.randn(s, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(s, kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(s, kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    go = torch.randn(s, heads * head_dim, device="cuda", dtype=torch.bfloat16)

    def _run(backend: str, det: bool):
        core = qsa.QSACoreAttention.__new__(qsa.QSACoreAttention)
        torch.nn.Module.__init__(core)
        core.config = type("Config", (), {"qsa_force_sparse": True, "qsa_triton_bwd_mode": "csr"})()
        core.softmax_scale = 1.0 / math.sqrt(head_dim)
        core.sparse_backend = backend
        core.triton_bwd_mode = "csr"
        core.set_selection(selection)
        qt = q.clone().requires_grad_()
        kt = k.clone().requires_grad_()
        vt = v.clone().requires_grad_()
        prev = torch.are_deterministic_algorithms_enabled()
        prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        if det:
            torch.use_deterministic_algorithms(True)
        try:
            out = core(qt, kt, vt, None, packed_seq_params=params)
            out.backward(go)
        finally:
            if det:
                torch.use_deterministic_algorithms(prev, warn_only=prev_warn)
        return out.detach(), qt.grad.detach(), kt.grad.detach(), vt.grad.detach()

    ref_o, ref_q, ref_k, ref_v = _run("dense_masked", det=False)
    tri_o, tri_q, tri_k, tri_v = _run("triton", det=True)
    torch.testing.assert_close(tri_o, ref_o, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(tri_q, ref_q, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(tri_k, ref_k, atol=4e-2, rtol=4e-2)
    torch.testing.assert_close(tri_v, ref_v, atol=4e-2, rtol=4e-2)


def test_qsa_triton_config_validation():
    """Config rejects invalid qsa_sparse_backend or qsa_triton_bwd_mode values."""
    base_kwargs = dict(
        num_layers=2,
        hidden_size=256,
        num_attention_heads=4,
        kv_channels=64,
        linear_attention_freq=2,
        mhc_num_residual_streams=2,
        mhc_gated_residual_rank=16,
        qsa_indexer_n_heads=2,
        qsa_indexer_head_dim=64,
        qsa_indexer_budget=16,
        qsa_indexer_compress_ratio=4,
    )
    cfg = Qwen4ExpModelConfig(
        transformer=Qwen4ExpTransformerConfig(
            **base_kwargs, qsa_sparse_backend="triton", qsa_triton_bwd_mode="csr"
        ),
        vocab_size=1024,
        seq_length=128,
    )
    cfg.finalize()
    assert cfg.qsa_sparse_backend == "triton"
    assert cfg.qsa_triton_bwd_mode == "csr"

    with pytest.raises(ValueError, match="qsa_sparse_backend"):
        Qwen4ExpModelConfig(
            transformer=Qwen4ExpTransformerConfig(**base_kwargs, qsa_sparse_backend="invalid"),
            vocab_size=1024,
            seq_length=128,
        ).finalize()
    with pytest.raises(ValueError, match="qsa_triton_bwd_mode"):
        Qwen4ExpModelConfig(
            transformer=Qwen4ExpTransformerConfig(**base_kwargs, qsa_triton_bwd_mode="invalid"),
            vocab_size=1024,
            seq_length=128,
        ).finalize()


def _dense_ref_gqak(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    compact: qsa_kernels.QSACompactSelection,
    softmax_scale: float,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense-masked SDPA reference for arbitrary [S_q, B, H, D] / [S_kv, B, G, DV] shapes."""
    q_r = q.clone().detach().requires_grad_()
    k_r = k.clone().detach().requires_grad_()
    v_r = v.clone().detach().requires_grad_()
    mask = qsa_kernels.build_dense_mask_from_compact(compact)  # [B, S_q, S_kv]
    qf = q_r.permute(1, 2, 0, 3)  # [B, H, S_q, D]
    kf = k_r.permute(1, 2, 0, 3)
    vf = v_r.permute(1, 2, 0, 3)
    rep = qf.shape[1] // kf.shape[1]
    if rep > 1:
        kf = kf.repeat_interleave(rep, dim=1)
        vf = vf.repeat_interleave(rep, dim=1)
    if compact.S_kv == 0:
        out = torch.zeros(
            (q.shape[0], q.shape[1], q.shape[2], v.shape[3]), device=q.device, dtype=q.dtype
        )
        return out, torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    has_any = mask.any(dim=-1, keepdim=True)  # [B, S_q, 1]
    safe_mask = mask.clone()
    safe_mask[:, :, 0] |= ~has_any.squeeze(-1)
    out_bh = torch.nn.functional.scaled_dot_product_attention(
        qf, kf, vf, attn_mask=safe_mask.unsqueeze(1), scale=softmax_scale
    )
    out_bh = out_bh * has_any.unsqueeze(1).to(out_bh.dtype)
    out = out_bh.permute(2, 0, 1, 3).contiguous()
    out.backward(grad_out)
    return out.detach(), q_r.grad.detach(), k_r.grad.detach(), v_r.grad.detach()


@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize("bwd_mode", ["csr", "deterministic"])
def test_triton_gqak_multi_wave_sq_gt_4096(bwd_mode):
    """Multi-wave S_q > 4096 backward (CSR and deterministic accumulate-in-place) matches ref."""
    torch.manual_seed(321)
    s_q = 4224
    b, h, g, d = 1, 4, 1, 64
    compress_ratio = 4
    block_topk = 8
    device = torch.device("cuda")

    doc_ids, positions, _, _, _ = _make_layout(packed=False, batch=b, seq=s_q)
    q_idx = torch.randn(b * s_q, 2, 32, device=device, dtype=torch.bfloat16)
    k_idx = torch.randn(b * s_q, 32, device=device, dtype=torch.bfloat16)
    pooled, block_valid = _pool_keys(k_idx, doc_ids, positions, compress_ratio, s_q, b)
    compact, _ = qsa_kernels.select_document_blocks_compact(
        q_idx,
        pooled,
        block_valid,
        doc_ids.reshape(-1),
        positions.reshape(-1),
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        unpacked_sequence_length=s_q,
        use_radix=True,
    )

    q = torch.randn((s_q, b, h, d), device=device, dtype=torch.bfloat16) * 0.5
    k = torch.randn((s_q, b, g, d), device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn((s_q, b, g, d), device=device, dtype=torch.bfloat16) * 0.5
    go = torch.randn((s_q, b, h, d), device=device, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(d)

    ref_o, ref_gq, ref_gk, ref_gv = _dense_ref_gqak(q, k, v, compact, scale, go)

    def _run_triton(det: bool):
        qt = q.clone().requires_grad_()
        kt = k.clone().requires_grad_()
        vt = v.clone().requires_grad_()
        prev = torch.are_deterministic_algorithms_enabled()
        prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        if det:
            torch.use_deterministic_algorithms(True)
        try:
            out = qsa_kernels.GQABlockSparseAttention.apply(
                qt,
                kt,
                vt,
                compact.selected_blocks,
                compact.n_valid_blks,
                compact.doc_start,
                compact.tail_base,
                compact.q_pos,
                compact.S_kv,
                compact.compress_ratio,
                compact.blk_is_u16,
                scale,
                "csr",
                compact.doc_start_aligned,
            )
            out.backward(go)
        finally:
            if det:
                torch.use_deterministic_algorithms(prev, warn_only=prev_warn)
        return out.detach(), qt.grad.detach(), kt.grad.detach(), vt.grad.detach()

    is_det = bwd_mode == "deterministic"
    tri_o, tri_gq, tri_gk, tri_gv = _run_triton(det=is_det)
    torch.testing.assert_close(tri_o, ref_o, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(tri_gq, ref_gq, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(tri_gk, ref_gk, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(tri_gv, ref_gv, atol=5e-2, rtol=5e-2)

    if is_det:
        tri_o2, tri_gq2, tri_gk2, tri_gv2 = _run_triton(det=True)
        assert torch.equal(tri_o, tri_o2)
        assert torch.equal(tri_gq, tri_gq2)
        assert torch.equal(tri_gk, tri_gk2)
        assert torch.equal(tri_gv, tri_gv2)


@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize("compress_ratio", [1, 2, 8, 16])
def test_triton_gqak_various_compress_ratios(compress_ratio):
    """Triton indexer + GQAK forward/backward match dense reference for compress_ratio != 4."""
    torch.manual_seed(99 + compress_ratio)
    s_q = max(128, compress_ratio * 16)
    b, h, g, d = 1, 8, 2, 64
    block_topk = 6
    device = torch.device("cuda")

    doc_ids, positions, _, _, _ = _make_layout(packed=False, batch=b, seq=s_q)
    q_idx = torch.randn(b * s_q, 2, 32, device=device, dtype=torch.bfloat16)
    k_idx = torch.randn(b * s_q, 32, device=device, dtype=torch.bfloat16)
    pooled, block_valid = _pool_keys(k_idx, doc_ids, positions, compress_ratio, s_q, b)
    compact, _ = qsa_kernels.select_document_blocks_compact(
        q_idx,
        pooled,
        block_valid,
        doc_ids.reshape(-1),
        positions.reshape(-1),
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        unpacked_sequence_length=s_q,
        use_radix=True,
    )

    q = torch.randn((s_q, b, h, d), device=device, dtype=torch.bfloat16) * 0.5
    k = torch.randn((s_q, b, g, d), device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn((s_q, b, g, d), device=device, dtype=torch.bfloat16) * 0.5
    go = torch.randn((s_q, b, h, d), device=device, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(d)

    ref_o, ref_gq, ref_gk, ref_gv = _dense_ref_gqak(q, k, v, compact, scale, go)
    qt = q.clone().requires_grad_()
    kt = k.clone().requires_grad_()
    vt = v.clone().requires_grad_()
    out = qsa_kernels.GQABlockSparseAttention.apply(
        qt,
        kt,
        vt,
        compact.selected_blocks,
        compact.n_valid_blks,
        compact.doc_start,
        compact.tail_base,
        compact.q_pos,
        compact.S_kv,
        compact.compress_ratio,
        compact.blk_is_u16,
        scale,
        "csr",
        compact.doc_start_aligned,
    )
    out.backward(go)
    torch.testing.assert_close(out.detach(), ref_o, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(qt.grad.detach(), ref_gq, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(kt.grad.detach(), ref_gk, atol=4e-2, rtol=4e-2)
    torch.testing.assert_close(vt.grad.detach(), ref_gv, atol=4e-2, rtol=4e-2)


@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize(
    "dtype,head_dim,value_dim",
    [
        (torch.bfloat16, 96, 64),
        (torch.float16, 64, 96),
        (torch.float32, 64, 64),
        (torch.float32, 256, 256),
    ],
    ids=("bf16_d96_dv64", "fp16_d64_dv96", "fp32_d64", "fp32_d256_smem_guard"),
)
def test_triton_gqak_dtypes_and_asymmetric_dims(dtype, head_dim, value_dim):
    """GQAK supports fp16/fp32, non-power-of-2 dims, VALUE_DIM != HEAD_DIM, and fp32 D=256."""
    torch.manual_seed(55)
    s_q, b, h, g = 96, 1, 4, 2
    compress_ratio = 4
    block_topk = 8
    device = torch.device("cuda")

    doc_ids, positions, _, _, _ = _make_layout(packed=False, batch=b, seq=s_q)
    q_idx = torch.randn(b * s_q, 2, 32, device=device, dtype=torch.bfloat16)
    k_idx = torch.randn(b * s_q, 32, device=device, dtype=torch.bfloat16)
    pooled, block_valid = _pool_keys(k_idx, doc_ids, positions, compress_ratio, s_q, b)
    compact, _ = qsa_kernels.select_document_blocks_compact(
        q_idx,
        pooled,
        block_valid,
        doc_ids.reshape(-1),
        positions.reshape(-1),
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        unpacked_sequence_length=s_q,
        use_radix=True,
    )

    q = torch.randn((s_q, b, h, head_dim), device=device, dtype=dtype) * 0.5
    k = torch.randn((s_q, b, g, head_dim), device=device, dtype=dtype) * 0.5
    v = torch.randn((s_q, b, g, value_dim), device=device, dtype=dtype) * 0.5
    go = torch.randn((s_q, b, h, value_dim), device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(head_dim)

    ref_o, ref_gq, ref_gk, ref_gv = _dense_ref_gqak(q, k, v, compact, scale, go)
    qt = q.clone().requires_grad_()
    kt = k.clone().requires_grad_()
    vt = v.clone().requires_grad_()
    out = qsa_kernels.GQABlockSparseAttention.apply(
        qt,
        kt,
        vt,
        compact.selected_blocks,
        compact.n_valid_blks,
        compact.doc_start,
        compact.tail_base,
        compact.q_pos,
        compact.S_kv,
        compact.compress_ratio,
        compact.blk_is_u16,
        scale,
        "csr",
        compact.doc_start_aligned,
    )
    out.backward(go)
    tol = 5e-3 if dtype == torch.float32 else 3e-2
    torch.testing.assert_close(out.detach(), ref_o, atol=tol, rtol=tol)
    torch.testing.assert_close(qt.grad.detach(), ref_gq, atol=tol * 2, rtol=tol * 2)
    torch.testing.assert_close(kt.grad.detach(), ref_gk, atol=tol * 2, rtol=tol * 2)
    torch.testing.assert_close(vt.grad.detach(), ref_gv, atol=tol * 2, rtol=tol * 2)


@_NEEDS_TRITON_CUDA
def test_triton_gqak_zero_length_doc_and_empty_kv_and_padded_queries():
    """Handle zero-length docs (cu=[0,32,32,96]), S_kv==0, and q_pos==-1 padded queries."""
    torch.manual_seed(77)
    device = torch.device("cuda")
    compress_ratio = 4
    block_topk = 6

    # 1) Zero-length document in packed cu_seqlens: [0, 32, 32, 96]
    cu = torch.tensor([0, 32, 32, 96], dtype=torch.int32, device=device)
    params = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=64, max_seqlen_kv=64
    )
    doc_ids, positions, max_doc_len = qsa._sequence_layout(1, 96, params, device)
    q_idx = torch.randn(96, 2, 32, device=device, dtype=torch.bfloat16)
    k_idx = torch.randn(96, 32, device=device, dtype=torch.bfloat16)
    pooled, block_valid = _pool_keys(k_idx, doc_ids, positions, compress_ratio, max_doc_len, None)
    compact, _ = qsa_kernels.select_document_blocks_compact(
        q_idx,
        pooled,
        block_valid,
        doc_ids.reshape(-1),
        positions.reshape(-1),
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        use_radix=True,
        cache_owner=params,
    )
    q = torch.randn((96, 1, 4, 64), device=device, dtype=torch.bfloat16) * 0.5
    k = torch.randn((96, 1, 2, 64), device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn((96, 1, 2, 64), device=device, dtype=torch.bfloat16) * 0.5
    go = torch.randn((96, 1, 4, 64), device=device, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(64)
    ref_o, ref_gq, ref_gk, ref_gv = _dense_ref_gqak(q, k, v, compact, scale, go)
    qt, kt, vt = (t.clone().requires_grad_() for t in (q, k, v))
    out = qsa_kernels.GQABlockSparseAttention.apply(
        qt,
        kt,
        vt,
        compact.selected_blocks,
        compact.n_valid_blks,
        compact.doc_start,
        compact.tail_base,
        compact.q_pos,
        compact.S_kv,
        compact.compress_ratio,
        compact.blk_is_u16,
        scale,
        "csr",
        compact.doc_start_aligned,
    )
    out.backward(go)
    torch.testing.assert_close(out.detach(), ref_o, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(qt.grad.detach(), ref_gq, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(kt.grad.detach(), ref_gk, atol=4e-2, rtol=4e-2)
    torch.testing.assert_close(vt.grad.detach(), ref_gv, atol=4e-2, rtol=4e-2)

    # 2) S_kv == 0 with padded q_pos == -1 queries
    s_q = 16
    empty_compact = qsa_kernels.QSACompactSelection(
        selected_blocks=torch.empty((1, s_q, 0), dtype=torch.int16, device=device),
        n_valid_blks=torch.zeros((1, s_q), dtype=torch.int32, device=device),
        doc_start=torch.zeros((1, s_q), dtype=torch.int32, device=device),
        tail_base=torch.zeros((1, s_q), dtype=torch.int32, device=device),
        q_pos=torch.full((1, s_q), -1, dtype=torch.int32, device=device),
        S_kv=0,
        compress_ratio=4,
        blk_is_u16=True,
        doc_start_aligned=True,
    )
    q0 = torch.randn((s_q, 1, 4, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
    k0 = torch.empty((0, 1, 2, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
    v0 = torch.empty((0, 1, 2, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
    o0 = qsa_kernels.GQABlockSparseAttention.apply(
        q0,
        k0,
        v0,
        empty_compact.selected_blocks,
        empty_compact.n_valid_blks,
        empty_compact.doc_start,
        empty_compact.tail_base,
        empty_compact.q_pos,
        0,
        4,
        True,
        scale,
        "csr",
        True,
    )
    assert torch.equal(o0, torch.zeros_like(o0))
    o0.backward(torch.ones_like(o0))
    assert torch.equal(q0.grad, torch.zeros_like(q0))
    assert k0.grad.shape == k0.shape and v0.grad.shape == v0.shape


@_NEEDS_TRITON_CUDA
@pytest.mark.parametrize("score_scale", [0.0, 1e-4], ids=("all_zero", "sub_2e_neg7"))
def test_triton_radix_4pass_fallback(score_scale):
    """4-pass radix fallback handles all-zero and sub-2^-7 tiny scores accurately."""
    torch.manual_seed(11)
    device = torch.device("cuda")
    compress_ratio = 4
    block_topk = 8
    s = 128
    doc_ids, positions, _, b, _ = _make_layout(packed=False, batch=1, seq=s)
    q_flat = torch.randn(s, 4, 64, device=device, dtype=torch.bfloat16) * score_scale
    k_flat = torch.randn(s, 64, device=device, dtype=torch.bfloat16) * score_scale
    pooled, block_valid = _pool_keys(k_flat, doc_ids, positions, compress_ratio, s, b)

    compact_radix, all_r = qsa_kernels.select_document_blocks_compact(
        q_flat,
        pooled,
        block_valid,
        doc_ids.reshape(-1),
        positions.reshape(-1),
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        unpacked_sequence_length=s,
        use_radix=True,
    )
    compact_ref, all_t = qsa_kernels.select_document_blocks_compact(
        q_flat,
        pooled,
        block_valid,
        doc_ids.reshape(-1),
        positions.reshape(-1),
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        unpacked_sequence_length=s,
        use_radix=False,
    )
    assert all_r == all_t
    assert torch.equal(compact_radix.n_valid_blks, compact_ref.n_valid_blks)
    radix_mask = qsa_kernels.build_dense_mask_from_compact(compact_radix)
    ref_mask = qsa_kernels.build_dense_mask_from_compact(compact_ref)
    assert torch.equal(radix_mask.sum(dim=-1), ref_mask.sum(dim=-1))


@_NEEDS_TRITON_CUDA
def test_gqak_autograd_needs_input_grad_and_none_grad():
    """GQABlockSparseAttention.backward respects needs_input_grad and grad_output=None."""
    torch.manual_seed(17)
    device = torch.device("cuda")
    s, b, h, g, d = 64, 1, 4, 2, 64
    doc_ids, positions, _, _, _ = _make_layout(packed=False, batch=b, seq=s)
    q_idx = torch.randn(s, 2, 32, device=device, dtype=torch.bfloat16)
    k_idx = torch.randn(s, 32, device=device, dtype=torch.bfloat16)
    pooled, block_valid = _pool_keys(k_idx, doc_ids, positions, 4, s, b)
    compact, _ = qsa_kernels.select_document_blocks_compact(
        q_idx,
        pooled,
        block_valid,
        doc_ids.reshape(-1),
        positions.reshape(-1),
        compress_ratio=4,
        block_topk=6,
        unpacked_sequence_length=s,
    )
    scale = 1.0 / math.sqrt(d)

    # Only Q requires grad -> skip dKV computation, return None for K/V grads.
    q = torch.randn((s, b, h, d), device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((s, b, g, d), device=device, dtype=torch.bfloat16, requires_grad=False)
    v = torch.randn((s, b, g, d), device=device, dtype=torch.bfloat16, requires_grad=False)
    out = qsa_kernels.GQABlockSparseAttention.apply(
        q,
        k,
        v,
        compact.selected_blocks,
        compact.n_valid_blks,
        compact.doc_start,
        compact.tail_base,
        compact.q_pos,
        compact.S_kv,
        compact.compress_ratio,
        compact.blk_is_u16,
        scale,
        "csr",
        compact.doc_start_aligned,
    )
    out.sum().backward()
    assert q.grad is not None and k.grad is None and v.grad is None

    # Direct backward with grad_output=None returns all Nones.
    dummy_ctx = type("Ctx", (), {"needs_input_grad": (True, True, True) + (False,) * 11})()
    assert qsa_kernels.GQABlockSparseAttention.backward(dummy_ctx, None) == (None,) * 14


def test_qsa_packed_layout_cache_no_stale_hit_on_reused_buffer():
    """Mutating a reused cu_seqlens buffer without bumping _version must not return stale layout."""
    qsa.clear_qsa_layout_cache()
    cu_buf = torch.tensor([0, 16, 64], dtype=torch.int32)
    params1 = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_buf,
        cu_seqlens_kv=cu_buf,
        max_seqlen_q=48,
        max_seqlen_kv=48,
    )
    doc1, pos1, max1 = qsa._sequence_layout(1, 64, params1, torch.device("cpu"))
    assert max1 == 48
    assert int(doc1[0, 20].item()) == 1

    # Simulate c10d collective in-place overwrite (raw data mutation without bumping _version).
    cu_buf.data.copy_(torch.tensor([0, 48, 64], dtype=torch.int32))

    # Even on the same PackedSeqParams (CPU tensor uses immutable value tuple key) and on a new
    # PackedSeqParams wrapping the reused buffer, layout must reflect the new boundaries.
    doc2, pos2, max2 = qsa._sequence_layout(1, 64, params1, torch.device("cpu"))
    assert max2 == 48
    assert int(doc2[0, 20].item()) == 0
    assert int(pos2[0, 20].item()) == 20

    params2 = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_buf,
        cu_seqlens_kv=cu_buf,
        max_seqlen_q=48,
        max_seqlen_kv=48,
    )
    doc3, _, _ = qsa._sequence_layout(1, 64, params2, torch.device("cpu"))
    assert int(doc3[0, 20].item()) == 0


def test_gqak_input_validation_and_smem_helpers():
    """Upfront validation raises descriptive ValueErrors and SMEM helpers guard fp32/large-C."""
    if not qsa_kernels.HAVE_TRITON:
        pytest.skip("needs Triton")
    # Non-CUDA tensor raises ValueError.
    q = torch.randn((8, 1, 4, 32), dtype=torch.bfloat16)
    k = torch.randn((8, 1, 2, 32), dtype=torch.bfloat16)
    v = torch.randn((8, 1, 2, 32), dtype=torch.bfloat16)
    sel = torch.zeros((1, 8, 2), dtype=torch.int16)
    nv = torch.zeros((1, 8), dtype=torch.int32)
    ds = torch.zeros((1, 8), dtype=torch.int32)
    tb = torch.zeros((1, 8), dtype=torch.int32)
    qp = torch.arange(8, dtype=torch.int32).unsqueeze(0)
    with pytest.raises(ValueError, match="CUDA"):
        qsa_kernels.gqa_block_sparse_attention_forward(
            q, k, v, sel, nv, ds, tb, qp, 8, 4, True, 0.125
        )

    # SMEM guard checks
    assert qsa_kernels._gqak_num_stages(torch.float32, 256, 256, 4) == 1
    assert qsa_kernels._gqak_num_stages(torch.bfloat16, 128, 128, 128) == 1
    assert qsa_kernels._gqak_num_stages(torch.bfloat16, 128, 128, 4) == qsa_kernels._GQAK_NUM_STAGES
    _, _, m_rows_fp32_256, stages_fp32_256 = qsa_kernels._csr_tile_config(
        torch.float32, 256, 256, 4, 4
    )
    assert m_rows_fp32_256 <= 32
    assert stages_fp32_256 == 1


@_NEEDS_TRITON_CUDA
def test_gqak_cuda_input_validation_errors():
    """CUDA entry points reject dtype, head_dim, batch, kv_heads, and S_kv mismatches."""
    device = torch.device("cuda")
    q = torch.randn((8, 2, 4, 32), device=device, dtype=torch.bfloat16)
    k = torch.randn((8, 2, 2, 32), device=device, dtype=torch.bfloat16)
    v = torch.randn((8, 2, 2, 32), device=device, dtype=torch.bfloat16)
    sel = torch.zeros((2, 8, 2), device=device, dtype=torch.int16)
    nv = torch.zeros((2, 8), device=device, dtype=torch.int32)
    ds = torch.zeros((2, 8), device=device, dtype=torch.int32)
    tb = torch.zeros((2, 8), device=device, dtype=torch.int32)
    qp = torch.arange(8, device=device, dtype=torch.int32).unsqueeze(0).expand(2, -1).contiguous()

    with pytest.raises(ValueError, match="dtype"):
        qsa_kernels.gqa_block_sparse_attention_forward(
            q, k.float(), v, sel, nv, ds, tb, qp, 8, 4, True, 0.125
        )
    with pytest.raises(ValueError, match="Head dim"):
        qsa_kernels.gqa_block_sparse_attention_forward(
            q,
            torch.randn((8, 2, 2, 64), device=device, dtype=torch.bfloat16),
            v,
            sel,
            nv,
            ds,
            tb,
            qp,
            8,
            4,
            True,
            0.125,
        )
    with pytest.raises(ValueError, match="Batch size"):
        qsa_kernels.gqa_block_sparse_attention_forward(
            q,
            torch.randn((8, 1, 2, 32), device=device, dtype=torch.bfloat16),
            v,
            sel,
            nv,
            ds,
            tb,
            qp,
            8,
            4,
            True,
            0.125,
        )
    with pytest.raises(ValueError, match="KV head"):
        qsa_kernels.gqa_block_sparse_attention_forward(
            q,
            k,
            torch.randn((8, 2, 4, 32), device=device, dtype=torch.bfloat16),
            sel,
            nv,
            ds,
            tb,
            qp,
            8,
            4,
            True,
            0.125,
        )
    with pytest.raises(ValueError, match="S_kv"):
        qsa_kernels.gqa_block_sparse_attention_forward(
            q, k, v, sel, nv, ds, tb, qp, 16, 4, True, 0.125
        )


def test_qsa_triton_bwd_mode_reads_config_dynamically():
    """QSACoreAttention reads config.qsa_triton_bwd_mode dynamically when not overridden."""
    core = qsa.QSACoreAttention.__new__(qsa.QSACoreAttention)
    torch.nn.Module.__init__(core)
    cfg = type("Config", (), {"qsa_triton_bwd_mode": "csr"})()
    core.config = cfg
    core.triton_bwd_mode = None
    assert core._resolve_triton_bwd_mode() == "csr"
    cfg.qsa_triton_bwd_mode = "atomic"
    assert core._resolve_triton_bwd_mode() == "atomic"
    core.triton_bwd_mode = "csr"
    assert core._resolve_triton_bwd_mode() == "csr"
