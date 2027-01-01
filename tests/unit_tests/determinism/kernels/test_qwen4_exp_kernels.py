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
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.bridge.models.qwen.qwen4_exp.modeling import chunked_lm_head, norms, qsa
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_selection import select_document_blocks
from megatron.core.packed_seq_params import PackedSeqParams
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    deterministic_algorithms,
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


def _chunked_ce_loss(labels: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    logits_bsv = logits.transpose(0, 1).contiguous()
    return F.cross_entropy(
        logits_bsv.float().reshape(-1, logits_bsv.shape[-1]), labels.reshape(-1), reduction="none"
    ).view_as(labels)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=("bf16", "fp16"))
def test_chunked_lm_head_deterministic_replay(dtype):
    """Deterministic 2-pass chunked LM-head + CE replay (including non-divisible tail chunk)."""
    seeded()
    seq, batch, hidden_size, vocab = 515, 1, 512, 1024
    hidden = torch.randn(seq, batch, hidden_size, device="cuda", dtype=dtype, requires_grad=True)
    weight = (torch.randn(vocab, hidden_size, device="cuda", dtype=dtype) * 0.02).requires_grad_()
    labels = torch.randint(0, vocab, (batch, seq), device="cuda", dtype=torch.long)
    loss_mask = (torch.rand(batch, seq, device="cuda") > 0.25).to(torch.float32)
    grad_out = torch.randn(batch, seq, device="cuda", dtype=torch.float32)
    config = SimpleNamespace(
        lm_head_chunk_size=192,
        lm_head_fuse_loss_mask=True,
        deterministic_mode=True,
        pipeline_model_parallel_size=1,
    )

    def run(hidden, weight):
        output_layer = SimpleNamespace(weight=weight, tp_group=None, sequence_parallel=False)
        return chunked_lm_head.chunked_lm_head_output_processor(
            hidden_states=hidden,
            output_layer=output_layer,
            output_weight=None,
            labels=labels,
            compute_language_model_loss=_chunked_ce_loss,
            scale_logits=lambda t: t * 0.75,
            config=config,
            loss_mask=loss_mask,
        )

    with deterministic_algorithms(True):
        _, grads = assert_replays_bit_exact(
            run,
            {"hidden": hidden, "weight": weight},
            grad_outputs={"out": grad_out},
            contention=True,
            what=f"Qwen4-Exp chunked LM-head deterministic replay dtype={dtype}",
        )
    assert set(grads) == {"in.hidden", "in.weight"}


@pytest.mark.parametrize("use_1pass", [False, True], ids=("two_pass", "one_pass_masked"))
def test_chunked_lm_head_te_accum_replay(use_1pass):
    """Non-deterministic TE te_general_gemm FP32 wgrad accumulation replay for 2-pass and 1-pass."""
    seeded()
    seq, batch, hidden_size, vocab = 512, 1, 512, 1024
    hidden = torch.randn(
        seq, batch, hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    weight = (
        torch.randn(vocab, hidden_size, device="cuda", dtype=torch.bfloat16) * 0.02
    ).requires_grad_()
    labels = torch.randint(0, vocab, (batch, seq), device="cuda", dtype=torch.long)
    loss_mask = (torch.rand(batch, seq, device="cuda") > 0.25).to(torch.float32)
    if use_1pass:
        grad_out = loss_mask * (1.0 / loss_mask.sum().clamp_min(1.0))
    else:
        grad_out = torch.randn(batch, seq, device="cuda", dtype=torch.float32)
    config = SimpleNamespace(
        lm_head_chunk_size=192,
        lm_head_fuse_loss_mask=use_1pass,
        deterministic_mode=False,
        pipeline_model_parallel_size=1,
    )

    def run(hidden, weight):
        output_layer = SimpleNamespace(weight=weight, tp_group=None, sequence_parallel=False)
        return chunked_lm_head.chunked_lm_head_output_processor(
            hidden_states=hidden,
            output_layer=output_layer,
            output_weight=None,
            labels=labels,
            compute_language_model_loss=_chunked_ce_loss,
            scale_logits=lambda t: t * 0.75,
            config=config,
            loss_mask=loss_mask if use_1pass else None,
        )

    with deterministic_algorithms(False):
        _, grads = assert_replays_bit_exact(
            run,
            {"hidden": hidden, "weight": weight},
            grad_outputs={"out": grad_out},
            contention=True,
            what=f"Qwen4-Exp chunked LM-head TE accum replay use_1pass={use_1pass}",
        )
    assert set(grads) == {"in.hidden", "in.weight"}
