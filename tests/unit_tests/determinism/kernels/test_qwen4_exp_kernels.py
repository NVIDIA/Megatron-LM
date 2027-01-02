# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of Qwen4-Exp's grouped RMSNorm, PLE convolution and sparse attention.

``modeling_qwen4_exp/norms.py`` normalizes each residual stream with Triton forward and backward
kernels; the norm-gain gradient reduces per-partition FP32 partials in a fixed order. In
``modeling_qwen4_exp/qsa.py`` a detached indexer mean-pools block keys with an FP32
``index_add_``, and ``qsa_selection.py`` produces bitsets for FlexAttention or ordered block
IDs for cuDNN indexed QSA. The cuDNN CP test checks both redistribution directions.
Shapes follow Qwen3.8-Flash-Next: hidden size 2560 with four residual streams, 24 query and 2 KV
heads of width 256, a 4-head indexer of width 128, a 2048-token budget and 4-token blocks.
"""

import contextlib
import math
from importlib.metadata import PackageNotFoundError, version

import pytest
import torch
from packaging.version import Version

from megatron.bridge.models.qwen.qwen4_exp.modeling import norms, qsa
from megatron.bridge.models.qwen.qwen4_exp.modeling.context_parallel import (
    build_context_parallel_layout,
)
from megatron.bridge.models.qwen.qwen4_exp.modeling.cudnn_qsa import IndexedQSASelection, cudnn_qsa
from megatron.bridge.models.qwen.qwen4_exp.modeling.per_layer_embedding import PerLayerEmbedding
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_selection import select_document_blocks
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    seeded,
)
from tests.unit_tests.test_utilities import Utils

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


def _pool_and_select(keys: torch.Tensor, queries: torch.Tensor, packed: bool, *, indexed=False):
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
        return_block_ids=indexed,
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


def test_ple_conv_context_parallel_replay():
    """Replay the indexed PLE convolution and its cross-rank input and weight gradients."""
    if Utils.world_size % 2:
        pytest.skip("PLE tail exchange needs a CP2 group")
    Utils.initialize_model_parallel(context_parallel_size=2)
    try:
        group = ProcessGroupCollection.use_mpu_process_groups().cp
        seeded()
        # The two documents have 2- and 12-token zigzag chunks, straddling the 9-token halo.
        lengths = (8, 48)
        channels, taps, dilation = 64, 4, 3
        cu = torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32, device="cuda")
        layout = build_context_parallel_layout(cu, group.size(), group.rank())
        rows = layout.local_to_global
        positions = torch.cat([torch.arange(n, device="cuda") for n in lengths])
        # Exercise the production row planner and convolution without the n-gram table.
        ple = PerLayerEmbedding.__new__(PerLayerEmbedding)
        torch.nn.Module.__init__(ple)
        ple.conv1d = torch.nn.Module()
        ple.conv_kernel_size, ple.conv_dilation = taps, dilation
        ple.halo = (taps - 1) * dilation
        ple._cp_batch_group = group
        ple._cp_tail_rows, ple._cp_tap_rows = ple._context_parallel_conv_rows(
            layout, positions, group.rank()
        )

        def convolve(x, weight):
            ple.conv1d.weight = weight
            return ple._causal_dilated_conv(x, positions[rows, None])

        x = torch.randn(sum(lengths), 1, channels, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(channels, 1, taps, device="cuda", dtype=x.dtype)
        grad = torch.randn_like(x)
        with _deterministic_mode():
            outputs, grads = assert_replays_bit_exact(
                convolve,
                {"x": x[rows].requires_grad_(), "weight": weight.requires_grad_()},
                grad_outputs={"out": grad[rows]},
                what="Qwen4-Exp packed PLE convolution with CP2",
            )
        # The gather backward returns remote contributions to the input owner.
        # Replicated weights still need the sum of both ranks' contributions.
        torch.distributed.all_reduce(grads["in.weight"], group=group)
        full = x.float().requires_grad_()
        kernel = weight.detach().float().requires_grad_()
        docs = []
        for doc in full.split(lengths):
            padded = torch.nn.functional.pad(doc.permute(1, 2, 0), (ple.halo, 0))
            docs.append(
                torch.nn.functional.conv1d(padded, kernel, dilation=dilation, groups=channels)
            )
        ref = torch.cat(docs, dim=-1).permute(2, 0, 1)
        dx, dw = torch.autograd.grad(ref, (full, kernel), grad.float())
        for actual, expected in (
            (outputs["out"], ref[rows]),
            (grads["in.x"], dx[rows]),
            (grads["in.weight"], dw),
        ):
            assert (actual.float() - expected).norm() < 0.01 * expected.norm()
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("packed", [False, True], ids=("batched", "packed"))
def test_qsa_block_selection_replay(packed):
    """The ordered IDs and bitsets select exactly the same document-local blocks."""
    seeded()
    batch, seq, _ = _layout(packed)
    keys = torch.randn(batch * seq, INDEXER_DIM, device="cuda", dtype=torch.bfloat16)
    queries = torch.randn(
        batch * seq, INDEXER_HEADS, INDEXER_DIM, device="cuda", dtype=torch.bfloat16
    )

    def select(keys, queries):
        pooled, bits, dense = _pool_and_select(keys, queries, packed)
        _, ids, indexed_dense = _pool_and_select(keys, queries, packed, indexed=True)
        assert not dense and not indexed_dense
        return pooled, bits, ids

    with _deterministic_mode():
        outputs, _ = assert_replays_bit_exact(
            select,
            {"keys": keys, "queries": queries},
            backward=False,
            contention=True,
            what=f"QSA block pooling and selection packed={packed}",
        )
    bits, ids = outputs["out[1]"], outputs["out[2]"]
    assert ids.dtype == torch.int32 and ids.shape == (batch * seq, BUDGET // RATIO)
    lanes = torch.arange(8, device=bits.device, dtype=bits.dtype)
    selected = ((bits.unsqueeze(-1) >> lanes) & 1).flatten(1)
    rows, blocks = selected.nonzero(as_tuple=True)
    valid = ids != -1
    assert torch.equal(valid.nonzero(as_tuple=True)[0], rows)
    assert torch.equal(ids[valid], blocks.int())
    assert not (valid[:, 1:] & ~valid[:, :-1]).any()  # Padding follows all selected IDs.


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


def _require_cudnn_qsa():
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("cuDNN indexed QSA needs SM100, SM103 or SM107")
    try:
        if Version(version("nvidia-cudnn-frontend")) < Version("1.35.0"):
            pytest.skip("cuDNN indexed QSA needs frontend >= 1.35.0")
        if Version(version("nvidia-cutlass-dsl")) < Version("4.8.0"):
            pytest.skip("cuDNN indexed QSA needs CuTe DSL >= 4.8.0")
    except PackageNotFoundError as error:
        pytest.skip(str(error))
    from cudnn.QSA._backward import dsl_cuda_major

    if dsl_cuda_major() < 13:
        pytest.skip("cuDNN indexed QSA backward needs the CUDA 13 CuTe DSL build")


@pytest.mark.launch_on_gb200
def test_cudnn_indexed_qsa_packed_replay():
    """Replay packed cuDNN QSA and compare its outputs and VJPs with FP32 attention."""
    _require_cudnn_qsa()
    seeded()
    heads, start, length = 16, 13, 2055
    total = start + length
    cu = torch.tensor([0, start, total], dtype=torch.int32, device="cuda")
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=length,
        max_seqlen_kv=length,
    )
    # Select the newest 512 complete blocks. Only the last four queries
    # drop the first block, and each has a different incomplete causal tail.
    tokens = torch.arange(total, device="cuda", dtype=torch.int32)
    positions = torch.where(tokens < start, tokens, tokens - start)
    complete = (positions[:, None] + 1) // RATIO
    blocks = torch.arange(BUDGET // RATIO, device="cuda", dtype=torch.int32)
    ids = blocks + (complete - blocks.numel()).clamp_min(0)
    selection = IndexedQSASelection(
        block_ids=ids.masked_fill(ids >= complete, -1),
        key_positions=positions[None],
        all_selected=False,
        cp_layout=None,
        cp_group=None,
    )

    def attention(q, k, v):
        return cudnn_qsa(q, k, v, selection, params, scale=1 / 16, deterministic=True)

    inputs = {
        name: torch.randn(
            total, h, HEAD_DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        for name, h in (("q", heads), ("k", KV_HEADS), ("v", KV_HEADS))
    }
    # Probe the document boundary and the top-k transition without materializing
    # a quadratic score matrix. Check gradients for every input token.
    rows = torch.tensor([0, 12, 13, 14, 15, 16, *range(total - 6, total)], device="cuda")
    grad = torch.zeros(total, heads * HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    grad[rows] = torch.randn_like(grad[rows])
    outputs, grads = assert_replays_bit_exact(
        attention, inputs, grad_outputs={"out": grad}, contention=True, what="cuDNN indexed QSA"
    )

    q, k, v = (x.detach().float().requires_grad_() for x in inputs.values())
    keys, values = (x.repeat_interleave(heads // KV_HEADS, dim=1) for x in (k, v))
    scores = torch.einsum("thd,shd->ths", q[rows], keys) / math.sqrt(HEAD_DIM)
    first = torch.where(rows < start, 0, start) + (rows >= total - 4) * RATIO
    visible = (tokens >= first[:, None]) & (tokens <= rows[:, None])
    probs = scores.masked_fill(~visible[:, None], -torch.inf).softmax(-1)
    ref = torch.einsum("ths,shd->thd", probs, values).flatten(1)
    expected = torch.autograd.grad(ref, (q, k, v), grad[rows].float())
    for actual, target in zip(
        (outputs["out"][rows], grads["in.q"], grads["in.k"], grads["in.v"]), (ref, *expected)
    ):
        assert (actual.float() - target).norm() < 0.01 * target.norm()


@pytest.mark.launch_on_gb200
def test_cudnn_indexed_qsa_context_parallel():
    """The two zigzag chunks of each row need different causal bounds on every rank."""
    _require_cudnn_qsa()
    if torch.cuda.get_device_capability() == (10, 7) or Utils.world_size % 4:
        pytest.skip("Queries behind a KV prefix require Blackwell and a CP4 group")
    Utils.initialize_model_parallel(context_parallel_size=4)
    try:
        group = ProcessGroupCollection.use_mpu_process_groups().cp
        seeded()
        # 13-token chunks split complete four-token blocks across ranks.
        length, batch, heads = 104, 2, 16
        cu = torch.tensor([0, length], device="cuda", dtype=torch.int32)
        layout = build_context_parallel_layout(cu, group.size(), group.rank())
        rows = layout.local_to_global
        positions = torch.arange(length, device="cuda", dtype=torch.int32).expand(batch, -1)
        complete = (positions[:, rows].reshape(-1, 1) + 1) // RATIO
        blocks = torch.arange(BUDGET // RATIO, device="cuda", dtype=torch.int32)
        selection = IndexedQSASelection(
            block_ids=torch.where(blocks < complete, blocks, -1),
            key_positions=positions,
            all_selected=True,
            cp_layout=layout,
            cp_group=group,
        )
        tensors = [
            torch.randn(length, batch, h, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
            for h in (heads, KV_HEADS, KV_HEADS)
        ]
        local = [x[rows].requires_grad_() for x in tensors]
        out = cudnn_qsa(
            local[0], local[1], local[2], selection, None, scale=1 / 16, deterministic=True
        )
        grad = torch.randn(length, batch, heads * HEAD_DIM, device="cuda", dtype=out.dtype)
        actual = torch.autograd.grad(out, local, grad[rows])

        # With this short context the selected blocks plus tail equal plain causal attention.
        full = [x.float().requires_grad_() for x in tensors]
        q, k, v = [x.permute(1, 2, 0, 3) for x in full]
        ref = (
            torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True
            )
            .permute(2, 0, 1, 3)
            .flatten(2)
        )
        expected = torch.autograd.grad(ref, full, grad.float())
        for x, y in zip((out, *actual), (ref, *expected)):
            assert (x.float() - y[rows]).norm() < 0.01 * y[rows].norm()
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(norms.triton is None, reason="needs Triton")
def test_qsa_block_indices_replay():
    """All invalid slots, partial causal tails, and unaligned prefixes match the reference."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling.cudnn_qsa import _token_indices
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_kernels import (
        expand_block_ids,
        order_block_ids,
    )

    seeded()
    rows, width = 4099, 512
    ids = torch.randint(-70, 2048, (rows, width), dtype=torch.int32, device="cuda")
    ids[0].fill_(-1)
    ids[-1] = torch.arange(width - 1, -1, -1, device="cuda")
    pos = torch.arange(rows, dtype=torch.int32, device="cuda") % 2051
    end = rows + 123

    def expand(ids, pos):
        ordered = order_block_ids(ids, 2048)
        return ordered, expand_block_ids(ordered, pos, end)

    values, _ = assert_replays_bit_exact(
        expand,
        (ids, pos),
        backward=False,
        contention=True,
        what="packed block ID sorting and expansion",
    )
    expected = ids.masked_fill(ids < 0, 2048).sort(-1).values
    expected.masked_fill_(expected == 2048, -1)
    assert torch.equal(values["out[0]"], expected)
    assert torch.equal(values["out[1]"], _token_indices(expected, pos, end))


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("cp_size", [4, 8])
def test_fused_qsa_packed_replay(cp_size):
    """Verify block-start RoPE, causal selection and unequal CP shards against FP32 attention."""
    _require_cudnn_qsa()
    if torch.cuda.get_device_capability() == (10, 7) or Utils.world_size % cp_size:
        pytest.skip(
            "Packed QSA with unequal Q and KV lengths requires SM100/103 and a supported CP group"
        )
    Utils.initialize_model_parallel(context_parallel_size=cp_size)
    try:
        group = ProcessGroupCollection.use_mpu_process_groups().cp
        seeded()
        start, total, heads = 1024, 1024 * cp_size, 16
        cu = torch.tensor([0, start, total], device="cuda", dtype=torch.int32)
        params = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
        rows = build_context_parallel_layout(cu, group.size(), group.rank()).local_to_global
        indexer = qsa.QSAIndexer.__new__(qsa.QSAIndexer)
        torch.nn.Module.__init__(indexer)
        indexer.n_heads, indexer.kv_heads, indexer.head_dim = INDEXER_HEADS, 1, INDEXER_DIM
        indexer.compress_ratio, indexer.block_topk = RATIO, BUDGET // RATIO
        indexer.rotary_interleaved = False
        indexer.k_layernorm = torch.nn.Identity()
        # Only the final 512 blocks of document two have positive scores. Rotating
        # by block ordinal would leave every key in the negative-score prefix.
        freq = torch.zeros(total - start, 1, 1, 2, device="cuda")
        freq[: total - start - BUDGET] = math.pi
        keys = torch.zeros(len(rows), 1, INDEXER_DIM, device="cuda", dtype=torch.bfloat16)
        keys[..., 0] = 1
        queries = keys.expand(-1, INDEXER_HEADS, -1).contiguous()

        def attention(q, k, v):
            selection = indexer._fused_selection(queries, keys, freq, params, group)
            assert selection.query_shard is not None
            out = cudnn_qsa(q, k, v, selection, params, scale=1 / 16, deterministic=True)
            return out, selection.block_ids

        tensors = [
            torch.randn(total, h, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
            for h in (heads, KV_HEADS, KV_HEADS)
        ]
        inputs = {name: x[rows].requires_grad_() for name, x in zip(("q", "k", "v"), tensors)}
        # Probe all first-document chunk boundaries and the second document's
        # dense-to-sparse transition and final query. Check gradients on every row.
        probes = torch.tensor(
            [*range(0, start, 128), start, 3069, 3070, 3071, 3072, 3073, 3074, total - 1],
            device="cuda",
        )
        grad = torch.zeros(total, heads * HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        grad[probes] = torch.randn_like(grad[probes])
        outputs, grads = assert_replays_bit_exact(
            attention,
            inputs,
            grad_outputs={"out[0]": grad[rows]},
            what=f"packed fused QSA CP{cp_size}",
        )
        ids = outputs["out[1]"]
        complete = (torch.where(rows < start, rows, rows - start) + 1) // RATIO
        assert torch.equal((ids >= 0).sum(1), complete.clamp_max(BUDGET // RATIO))
        assert (ids < complete[:, None]).all()
        assert ((ids[:, 1:] < 0) | ((ids[:, :-1] >= 0) & (ids[:, 1:] > ids[:, :-1]))).all()
        if group.rank() == 0:
            end_block = (total - start) // RATIO
            assert torch.equal(
                ids[-1], torch.arange(end_block - BUDGET // RATIO, end_block, device="cuda")
            )

        q, k, v = (x.float().requires_grad_() for x in tensors)
        k_full, v_full = (x.repeat_interleave(heads // KV_HEADS, dim=1) for x in (k, v))
        scores = torch.einsum("thd,shd->ths", q[probes], k_full) / math.sqrt(HEAD_DIM)
        first = torch.where(probes < start, 0, start)
        first[probes == total - 1] = total - BUDGET
        tokens = torch.arange(total, device="cuda")
        visible = (tokens >= first[:, None]) & (tokens <= probes[:, None])
        probs = scores.masked_fill(~visible[:, None], -torch.inf).softmax(-1)
        ref = torch.einsum("ths,shd->thd", probs, v_full).flatten(1)
        expected = torch.autograd.grad(ref, (q, k, v), grad[probes].float())
        mask = torch.isin(rows, probes)
        target = ref[torch.isin(probes, rows)]
        assert (outputs["out[0]"][mask].float() - target).norm() < 0.01 * target.norm()
        for name, expected_grad in zip(inputs, expected):
            diff = grads[f"in.{name}"].float() - expected_grad[rows]
            assert diff.norm() < 0.01 * expected_grad[rows].norm()
    finally:
        Utils.destroy_model_parallel()
