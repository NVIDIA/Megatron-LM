# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of Qwen4-Exp's grouped RMSNorm kernels and its sparse attention.

``modeling_qwen4_exp/norms.py`` normalizes each residual stream with Triton forward and backward
kernels; the norm-gain gradient reduces per-partition FP32 partials in a fixed order. In
``modeling_qwen4_exp/qsa.py`` a detached indexer mean-pools block keys with an FP32
``index_add_``, ``qsa_selection.py`` packs the top-k blocks into bitsets with integer
``scatter_add_``, and the attention runs compiled FlexAttention over the selected tokens. Shapes
follow Qwen3.8-Flash-Next: hidden size 2560 with four residual streams, 24 query and 2 KV heads
of width 256, a 4-head indexer of width 128, a 2048-token budget and 4-token blocks.
"""

import contextlib
import math
import types

import pytest
import torch

from megatron.bridge.models.qwen.qwen4_exp.modeling import fused_ops, norms, qsa
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_selection import select_document_blocks
from megatron.core.packed_seq_params import PackedSeqParams
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HIDDEN, STREAMS = 2560, 4
HEADS, KV_HEADS, HEAD_DIM = 24, 2, 256
INDEXER_HEADS, INDEXER_DIM, BUDGET, RATIO = 4, 128, 2048, 4
# Packed documents: the middle one is longer than the budget, so its late queries select blocks.
PACKED = (0, 512, 3584, CONTENTION_TOKENS)


@contextlib.contextmanager
def _deterministic_mode():
    """``torch.use_deterministic_algorithms(True)`` as ``--deterministic-mode`` sets it (errors, not warnings)."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def _layout(packed: bool) -> tuple[int, int, PackedSeqParams | None]:
    """Return the batch size, the row length and the packing; rows exceed the budget."""
    if not packed:
        return 2, CONTENTION_TOKENS, None
    boundaries = torch.tensor(PACKED, dtype=torch.int32, device="cuda")
    longest = max(b - a for a, b in zip(PACKED, PACKED[1:]))
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=boundaries,
        cu_seqlens_kv=boundaries,
        max_seqlen_q=longest,
        max_seqlen_kv=longest,
    )
    return 1, CONTENTION_TOKENS, params


def _pool_and_select(keys: torch.Tensor, queries: torch.Tensor, packed: bool):
    """Pool block keys and select blocks the way ``QSAIndexer.forward`` does."""
    batch, seq, params = _layout(packed)
    indexer = qsa.QSAIndexer.__new__(qsa.QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.compress_ratio = RATIO
    indexer.block_topk = BUDGET // RATIO
    doc_ids, positions, max_doc_len = qsa._sequence_layout(batch, seq, params, keys.device)
    doc_ids, positions = doc_ids.reshape(-1), positions.reshape(-1)
    pooled, _, block_valid = indexer._pool_keys(
        keys, doc_ids, positions, max_doc_len, num_docs=None if packed else batch
    )
    bits, all_selected = select_document_blocks(
        queries,
        pooled,
        block_valid,
        doc_ids,
        positions,
        compress_ratio=RATIO,
        block_topk=BUDGET // RATIO,
        unpacked_sequence_length=None if packed else seq,
    )
    return pooled, bits, all_selected


def _selection(packed: bool) -> qsa.QSASelection:
    batch, seq, params = _layout(packed)
    keys = torch.randn(batch * seq, INDEXER_DIM, device="cuda", dtype=torch.bfloat16)
    queries = torch.randn(
        batch * seq, INDEXER_HEADS, INDEXER_DIM, device="cuda", dtype=torch.bfloat16
    )
    _, bits, all_selected = _pool_and_select(keys, queries, packed)
    assert not all_selected
    doc_ids, positions, _ = qsa._sequence_layout(batch, seq, params, keys.device)
    return qsa.QSASelection(
        doc_ids=doc_ids,
        positions=positions,
        selected_bits=bits.reshape(-1).contiguous(),
        bits_per_row=bits.shape[1],
        bits_per_row_t=torch.tensor(bits.shape[1], device="cuda", dtype=torch.int64),
        compress_ratio=RATIO,
        all_selected=all_selected,
    )


@pytest.mark.skipif(norms.triton is None, reason="needs Triton")
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32], ids=("bf16", "fp32"))
def test_grouped_rmsnorm_replay(weight_dtype):
    """Normalized streams and the input and norm-gain gradients of the Triton kernels."""
    seeded()
    x = torch.randn(CONTENTION_TOKENS, STREAMS * HIDDEN, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(STREAMS * HIDDEN, device="cuda", dtype=weight_dtype) * 0.1
    x.requires_grad_()
    weight.requires_grad_()
    assert norms._can_use_triton(x, weight)

    _, grads = assert_replays_bit_exact(
        lambda x, weight: norms.grouped_rmsnorm(x, weight, STREAMS, 1e-6),
        {"x": x, "weight": weight},
        grad_outputs={"out": torch.randn_like(x)},
        contention=True,
        what=f"Qwen4-Exp grouped RMSNorm with {weight_dtype} gains",
    )
    assert set(grads) == {"in.x", "in.weight"}


@pytest.mark.parametrize("packed", [False, True], ids=("batched", "packed"))
def test_qsa_block_selection_replay(packed):
    """Pooled block keys (FP32 ``index_add_``) and the selected-block bitsets."""
    seeded()
    batch, seq, _ = _layout(packed)
    keys = torch.randn(batch * seq, INDEXER_DIM, device="cuda", dtype=torch.bfloat16)
    queries = torch.randn(
        batch * seq, INDEXER_HEADS, INDEXER_DIM, device="cuda", dtype=torch.bfloat16
    )

    with _deterministic_mode():
        # Late queries of the long documents select only part of their visible blocks.
        assert not _pool_and_select(keys, queries, packed)[2]
        outputs, _ = assert_replays_bit_exact(
            lambda keys, queries: _pool_and_select(keys, queries, packed)[:2],
            {"keys": keys, "queries": queries},
            backward=False,
            contention=True,
            what=f"QSA block pooling and selection packed={packed}",
        )
    assert set(outputs) == {"out[0]", "out[1]"}
    assert bool(outputs["out[1]"].any())


@pytest.mark.parametrize("packed", [False, True], ids=("batched", "packed"))
def test_qsa_sparse_attention_replay(packed):
    """Compiled FlexAttention output and query, key and value gradients over selected blocks."""
    seeded()
    batch, seq, params = _layout(packed)
    selection = _selection(packed)
    core = qsa.QSACoreAttention.__new__(qsa.QSACoreAttention)
    torch.nn.Module.__init__(core)
    core.config = type("Config", (), {"qsa_force_sparse": True})()
    core.softmax_scale = 1.0 / math.sqrt(HEAD_DIM)
    core.sparse_backend = "flex"
    core.set_selection(selection)
    shape = (seq, HEADS, HEAD_DIM) if packed else (seq, batch, HEADS, HEAD_DIM)
    kv_shape = shape[:-2] + (KV_HEADS, HEAD_DIM)
    inputs = {
        "query": torch.randn(shape, device="cuda", dtype=torch.bfloat16).requires_grad_(),
        "key": torch.randn(kv_shape, device="cuda", dtype=torch.bfloat16).requires_grad_(),
        "value": torch.randn(kv_shape, device="cuda", dtype=torch.bfloat16).requires_grad_(),
    }
    out_shape = (seq, HEADS * HEAD_DIM) if packed else (seq, batch, HEADS * HEAD_DIM)

    def attention(query, key, value):
        return core(query, key, value, None, packed_seq_params=params)

    _, grads = assert_replays_bit_exact(
        attention,
        inputs,
        grad_outputs={"out": torch.randn(out_shape, device="cuda", dtype=torch.bfloat16)},
        contention=True,
        what=f"QSA compiled FlexAttention packed={packed}",
    )
    assert set(grads) == {"in.query", "in.key", "in.value"}


@pytest.mark.skipif(not fused_ops.HAVE_TRITON, reason="needs Triton")
@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
def test_fused_gdn_gated_norm_replay(activation):
    """Fused Triton GDN output RMSNorm + sigmoid/SiLU gate forward and gradients."""
    seeded()
    x = torch.randn(1, CONTENTION_TOKENS, 4, 128, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(x)
    weight = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.1
    x.requires_grad_()
    gate.requires_grad_()
    weight.requires_grad_()

    _, grads = assert_replays_bit_exact(
        lambda x, gate, weight: fused_ops.fused_gdn_gated_norm(
            x, gate, weight, 1e-6, zero_centered=False, activation=activation
        ),
        {"x": x, "gate": gate, "weight": weight},
        grad_outputs={"out": torch.randn_like(x)},
        contention=True,
        what=f"Qwen4-Exp fused GDN gated norm ({activation})",
    )
    assert set(grads) == {"in.x", "in.gate", "in.weight"}


@pytest.mark.skipif(not fused_ops.HAVE_TRITON, reason="needs Triton")
@pytest.mark.parametrize(
    ("hidden", "use_lookahead"),
    [(1024, True), (HIDDEN, False)],
    ids=("lookahead_1024", "no_lookahead_2560"),
)
def test_fused_gated_residual_replay(hidden, use_lookahead):
    """Fused Triton GatedResidual full mix + inject (with and without lookahead norm) replay."""
    seeded()
    width, rank = STREAMS * hidden, 320
    x = torch.randn(
        CONTENTION_TOKENS, 1, width, device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    w_norm = (torch.randn(width, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_()
    w_down = (torch.randn(rank, width, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_()
    w_up = (torch.randn(width, rank, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_()
    w_inj = (
        torch.randn(STREAMS, width, device="cuda", dtype=torch.bfloat16) * 0.02
    ).requires_grad_()
    sub_out = torch.randn(
        CONTENTION_TOKENS, 1, hidden, device="cuda", dtype=torch.bfloat16
    ).requires_grad_()

    def _make_next_hc(w_norm_next):
        return types.SimpleNamespace(
            config=types.SimpleNamespace(qwen4_fused_ops=True),
            n=STREAMS,
            hidden_size=hidden,
            rank=rank,
            norm_eps=1e-6,
            hc_norm=types.SimpleNamespace(weight=w_norm_next),
        )

    inputs = {
        "x": x,
        "w_norm": w_norm,
        "w_down": w_down,
        "w_up": w_up,
        "w_inj": w_inj,
        "sub_out": sub_out,
    }
    if use_lookahead:
        w_norm2 = (torch.randn(width, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_()
        w_down2 = (
            torch.randn(rank, width, device="cuda", dtype=torch.bfloat16) * 0.02
        ).requires_grad_()
        w_up2 = (
            torch.randn(width, rank, device="cuda", dtype=torch.bfloat16) * 0.02
        ).requires_grad_()
        assert (
            fused_ops._get_fused_next_hc_norm(
                _make_next_hc(w_norm2), STREAMS, hidden, x.dtype, x.device
            )
            is not None
        )
        inputs.update({"w_norm2": w_norm2, "w_down2": w_down2, "w_up2": w_up2})
        grad_out = torch.randn(CONTENTION_TOKENS, 1, hidden, device="cuda", dtype=torch.bfloat16)

        def run_gr(x, w_norm, w_down, w_up, w_inj, sub_out, w_norm2, w_down2, w_up2):
            block_in, inject, res = fused_ops.fused_gr_full_mix(
                x, w_norm, w_down, w_up, w_inj, STREAMS, 1e-6, return_residual=True
            )
            h = fused_ops.fused_gr_inject(
                res, inject, block_in + sub_out, STREAMS, next_hc=_make_next_hc(w_norm2)
            )
            out, _, _ = fused_ops.fused_gr_full_mix(
                h, w_norm2, w_down2, w_up2, None, STREAMS, 1e-6, return_residual=False
            )
            return out

    else:
        grad_out = torch.randn_like(x)

        def run_gr(x, w_norm, w_down, w_up, w_inj, sub_out):
            block_in, inject, res = fused_ops.fused_gr_full_mix(
                x, w_norm, w_down, w_up, w_inj, STREAMS, 1e-6, return_residual=True
            )
            return fused_ops.fused_gr_inject(res, inject, block_in + sub_out, STREAMS)

    _, grads = assert_replays_bit_exact(
        run_gr,
        inputs,
        grad_outputs={"out": grad_out},
        contention=True,
        what=f"Qwen4-Exp fused GatedResidual (hidden={hidden}, lookahead={use_lookahead})",
    )
    assert set(grads) == {f"in.{name}" for name in inputs}
