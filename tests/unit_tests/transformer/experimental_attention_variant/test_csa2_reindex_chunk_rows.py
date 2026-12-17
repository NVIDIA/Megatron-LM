# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MCORE_CSA2_REINDEX_CHUNK_ROWS (``csa2_indexer._REINDEX_CHUNK_ROWS``, the Reindex selection's
query rows per chunk) against the default chunks.

Every case runs the same inputs with the default chunks (the reference) and other chunk sizes,
set by monkeypatching the module constant, and requires the same bits. The loop scores, ranks and
maps every row on its own, so the chunk size must not change a selected bit. One part is not
per-row code of ours: above 148 rows per launch, cuDNN-FE compiles another radix Top-K
specialization (512 threads, global-memory staging) that may choose differently among tied
scores; the compaction kernel reads only the minimum score of the radix winners and re-selects
boundary ties by column, so the selection must not depend on that choice either.

The stack case runs Full/Reindex/Reuse layers with the real kernels on packed (THD) input.
Its forward outputs, losses, selections and the wq_b / weights_proj gradients must match bit
for bit. The other gradients also pass through unordered atomics (attention dQ/dKV and the
shared indexer dK), which differ run to run even with the switch fixed, so they get a tolerance.
"""

import dataclasses
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.csa import (
    CompressedSparseAttentionSubmodules,
    CompressorSubmodules,
)
from megatron.core.transformer.experimental_attention_variant.csa2 import (
    CompressedSparseAttention2,
    CSA2Compressor,
    CSA2Indexer,
    CSA2IndexerSubmodules,
    CSA2State,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    csa2_candidates,
    csa2_indexer,
    thd_utils,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper,
)
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)
from tests.unit_tests.determinism.kernels.test_csa_packed_kernels import _selection_inputs
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2 import (
    Group,
    Linear,
    Norm,
    _setup,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    """Start with the default Reindex chunks (also when MCORE_CSA2_REINDEX_CHUNK_ROWS is set) and a
    unit auxiliary-loss backward scale."""
    monkeypatch.setattr(csa2_indexer, "_REINDEX_CHUNK_ROWS", None)
    monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0))


def _off_then_on(monkeypatch, run, switch, values):
    """Run ``run`` with ``csa2_indexer.<switch>`` at its off and then its on setting
    (``values``; left on), and return both results."""
    results = []
    for on in values:
        monkeypatch.setattr(csa2_indexer, switch, on)
        results.append(run())
    torch.cuda.synchronize()
    return results


def _require_sm100_cudnn():
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("MXFP8/compact CSA2 selection requires SM100")
    pytest.importorskip("cudnn")


def _relative_error(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def _packed_params(logical, physical, max_seqlen):
    def prefix(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=prefix(logical),
        cu_seqlens_kv=prefix(logical),
        cu_seqlens_q_padded=prefix(physical),
        cu_seqlens_kv_padded=prefix(physical),
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
    )


# ---- Full/Reindex/Reuse stack on packed input -------------------------------------------------


def thd_stack_off_vs_on(monkeypatch, switch, *, ratio, precision, candidates, cudnn_loss, values):
    """Run a Full/Reindex/Reuse CSA2 stack with the real kernels on packed input, with
    ``csa2_indexer.<switch>`` off and then on (``values``), and compare (see the module
    docstring).

    Two sequences of 113 and 114 tokens padded to 128 rows each (29 padding rows, within the
    916 run's MCORE_CSA2_PAD_ROW_CAPACITY=32); H64 D512 attention with a window of 8; the H32
    D128 indexer selects Top-K 32 of up to 128 keys, from candidate blocks (4 x 8) on the
    Reindex layer if ``candidates``; Reindex chunks of 48 rows.
    """
    from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the fused CSA2 indexer loss requires an SM10x GPU")
    pytest.importorskip("cudnn")
    pytest.importorskip("flash_mla.cuda")
    monkeypatch.setattr(csa2_indexer, "_CUDNN_INDEXER_LOSS", cudnn_loss)
    monkeypatch.setattr(csa2_indexer, "_QUERY_CHUNK_SIZE", 48)
    losses = []
    monkeypatch.setattr(
        DSAIndexerLossLoggingHelper,
        "save_loss_to_tracker",
        lambda **kwargs: losses.append(kwargs["loss"].detach().clone()),
    )
    seeded()
    cfg, _ = _setup()
    cfg = dataclasses.replace(
        cfg,
        params_dtype=torch.bfloat16,
        bf16=True,
        num_attention_heads=64,
        v_head_dim=512,
        q_lora_rank=128,
        qk_pos_emb_head_dim=64,
        csa_compress_ratios=[ratio] * 3,
        dsa_indexer_n_heads=32,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=32,
        dsa_indexer_use_sparse_loss=True,
        dsa_indexer_precision=precision,
        csa_window_size=8,
        csa2_candidate_source_layer=0 if candidates else None,
        csa2_candidate_topk_blocks=4 if candidates else 0,
        csa2_candidate_block_size=8 if candidates else 0,
        dsa_kernel_backend="cudnn",
        apply_rope_fusion=True,
    )
    g = Group()
    groups = ProcessGroupCollection(tp=g, cp=g)
    modules = CompressedSparseAttentionSubmodules(
        compressor=partial(
            CSA2Compressor,
            submodules=CompressorSubmodules(linear_wkv=Linear, linear_wgate=Linear, norm=Norm),
        ),
        indexer=partial(
            CSA2Indexer,
            submodules=CSA2IndexerSubmodules(
                linear_wq_b=Linear, linear_wk=Linear, k_norm=Norm, linear_weights_proj=Linear
            ),
        ),
    )
    rope = RotaryEmbedding(64, rotary_percent=1.0, cp_group=g)
    layers = (
        torch.nn.ModuleList(
            [
                CompressedSparseAttention2(
                    cfg, modules, i + 1, AttnMaskType.causal, "self", groups, rotary_pos_emb=rope
                )
                for i in range(3)
            ]
        )
        .cuda()
        .bfloat16()
    )
    # Attention sinks are FP32 in the real module, including BF16 training.
    for layer in layers:
        layer.attn_sink.data = layer.attn_sink.data.float()
    packed = _packed_params([0, 113, 242], [0, 128, 256], 128)
    shapes = ((256, 64, 512), (256, 1, 512), (256, 1, 16), (256, 1, 128))
    inputs = [
        tuple(torch.randn(shape, device="cuda", dtype=torch.bfloat16) for shape in shapes)
        for _ in range(3)
    ]

    def run():
        losses.clear()
        layers.zero_grad(set_to_none=True)
        state, outputs, leaves, selections = CSA2State(), [], [], []
        for layer, values in zip(layers, inputs):
            q, kv, x, qr = [v.detach().clone().requires_grad_() for v in values]
            leaves.extend((q, kv, x, qr))
            outputs.append(
                layer(q, kv, kv, None, packed_seq_params=packed, x=x, qr=qr, csa2_state=state)
            )
            if layer.is_index_source:
                selections.append(state.global_indices.clone())
            if layer.is_candidate_source:
                selections += [state.candidates.indices.clone(), state.candidates.lengths.clone()]
        sum(y.float().square().mean() for y in outputs).backward()
        grads = {n: p.grad.clone() for n, p in layers.named_parameters() if p.grad is not None}
        for index, leaf in enumerate(leaves):
            if leaf.grad is not None:
                grads[f"input {index}"] = leaf.grad.clone()
        assert len(losses) == 2, "the Full and Reindex layers each report one indexer loss"
        return [y.detach().clone() for y in outputs] + list(losses) + selections, grads

    (forward_off, grads_off), (forward_on, grads_on) = _off_then_on(
        monkeypatch, run, switch, values
    )
    assert len(forward_on) == len(forward_off)
    for index, (got, want) in enumerate(zip(forward_on, forward_off)):
        assert bytes_equal(got, want), f"forward tensor {index}"
    for selected in forward_off[5:]:
        assert bool((selected >= 0).any()), "degenerate test: nothing selected"
    assert grads_on.keys() == grads_off.keys()
    # Indexer Q/W gradients have one writer per row in both loss paths; nothing else feeds
    # wq_b and weights_proj (x and qr reach the indexer detached).
    exact = [n for n in grads_off if "linear_wq_b" in n or "linear_weights_proj" in n]
    assert len(exact) == 4, exact
    for name, want in grads_off.items():
        got = grads_on[name]
        assert torch.isfinite(got).all(), name
        if name in exact:
            assert want.count_nonzero() > 0 and bytes_equal(got, want), name
        elif want.float().norm() < 1e-7:
            assert got.float().norm() < 1e-6, name
        else:
            assert _relative_error(got, want) < 1e-2, name


# ---- MCORE_CSA2_REINDEX_CHUNK_ROWS: rows per Reindex selection chunk ------------------------

REINDEX_CHUNK_SWITCH = "MCORE_CSA2_REINDEX_CHUNK_ROWS"
# cuDNN-FE's radix Top-K compiles its large-occupancy specialization above this many rows.
RADIX_SMALL_ROWS = 148


def _chunk_sizes(rows, chunk):
    return [min(chunk, rows - start) for start in range(0, rows, chunk)]


def _select_per_chunk_setting(monkeypatch, reindex, topk, precision, settings):
    """Selections of ``reindex`` for each ``_REINDEX_CHUNK_ROWS`` setting, the default first."""
    results = []
    for rows in (None, *settings):
        monkeypatch.setattr(csa2_indexer, "_REINDEX_CHUNK_ROWS", rows)
        results.append(csa2_indexer.fused_candidate_topk(reindex, topk, precision))
    torch.cuda.synchronize()
    return results


@pytest.mark.parametrize("width", [1, 8, 24, 512, 16384, 21845, 21848, 32768, 65536, 1 << 20])
def test_reindex_chunk_rows_rule(monkeypatch, width):
    """Unset and 128 give _chunk_rows at every width; N rows fit N x 256 KiB at 12 B/column."""
    assert csa2_indexer._reindex_chunk_rows(width) == csa2_indexer._chunk_rows(width)
    monkeypatch.setattr(csa2_indexer, "_REINDEX_CHUNK_ROWS", 128)
    assert csa2_indexer._reindex_chunk_rows(width) == csa2_indexer._chunk_rows(width)
    for rows in (1, 48, 256, 512, 1024, 4096):
        monkeypatch.setattr(csa2_indexer, "_REINDEX_CHUNK_ROWS", rows)
        chunk = csa2_indexer._reindex_chunk_rows(width)
        budget = rows * (csa2_indexer._SCORE_CHUNK_MAX_BYTES // 128)
        assert 1 <= chunk <= rows
        assert chunk == 1 or chunk * width * 12 <= budget, (rows, chunk)
        if width * 12 * rows <= budget:
            assert chunk == rows, (rows, chunk)
        else:
            assert (chunk + 1) * width * 12 > budget, (rows, chunk)
    # The 64K proxy's Reindex rows: 2048 candidate blocks of 8 keys.
    monkeypatch.setattr(csa2_indexer, "_REINDEX_CHUNK_ROWS", 1024)
    assert csa2_indexer._reindex_chunk_rows(16384) == 1024


def test_reindex_chunk_rows_switch_parsing(monkeypatch):
    monkeypatch.delenv(REINDEX_CHUNK_SWITCH, raising=False)
    assert csa2_indexer._positive_env_int(REINDEX_CHUNK_SWITCH) is None
    for value, rows in (("512", 512), (" 1024 ", 1024), ("1", 1)):
        monkeypatch.setenv(REINDEX_CHUNK_SWITCH, value)
        assert csa2_indexer._positive_env_int(REINDEX_CHUNK_SWITCH) == rows
    for value in ("0", "-128", "", "abc", "1.5", "on"):
        monkeypatch.setenv(REINDEX_CHUNK_SWITCH, value)
        with pytest.raises(ValueError, match=REINDEX_CHUNK_SWITCH):
            csa2_indexer._positive_env_int(REINDEX_CHUNK_SWITCH)


def _proxy_reindex_inputs(rank):
    """The 64K CP16 proxy's Reindex input on CP rank ``rank`` of 16: one 65535-token sample padded
    to 65536 rows (4096 per rank), ratio 1, H32, the padding row with q = w = 0."""
    if rank == 15:
        return _selection_inputs([0, 65535], [0, 65536], 65536, 4096, 16, 1, 32, True)

    def prefix(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=prefix([0, 65535]),
        cu_seqlens_kv=prefix([0, 65535]),
        cu_seqlens_q_padded=prefix([0, 65536]),
        cu_seqlens_kv_padded=prefix([0, 65536]),
        max_seqlen_q=65536,
        max_seqlen_kv=65536,
    )
    group = SimpleNamespace(size=lambda: 16, rank=lambda: rank)
    layout = thd_utils.build_csa2_thd_layout(params, 4096, cp_group=group)
    compressed = layout.for_compression(1)
    q = torch.randn(4096, 32, 128, device="cuda").bfloat16()
    k = torch.randn(compressed.capacity, 128, device="cuda").bfloat16()
    weights = torch.randn(4096, 32, device="cuda").bfloat16()
    q[~layout.valid_tokens] = 0
    weights[~layout.valid_tokens] = 0
    return csa2_indexer.prepare_csa2_indexer_inputs(q, k, weights, 1, None, layout, compressed)


@pytest.mark.parametrize("rank", [15, 0], ids=["last-cp-rank", "first-cp-rank"])
def test_reindex_chunk_rows_bit_identical_at_64k_cp16(monkeypatch, rank):
    """The proxy's Reindex shape (r1, 4096 rows, 2048 candidate blocks of 8, MXFP8, Top-K 512): 32
    chunks of 128 rows (the default) against 22 x 192 (ragged), 16 x 256, 8 x 512, 4 x 1024 and
    one 4096-row chunk, all but the default on the large-occupancy radix."""
    _require_sm100_cudnn()
    seeded()
    monkeypatch.setattr(csa2_candidates, "_SCORE_CHUNK_MAX_BYTES", 152 << 20)
    inputs = _proxy_reindex_inputs(rank)
    _, blocks = csa2_candidates.fused_candidate_blocks(
        inputs, topk_blocks=2048, block_size=8, precision="mxfp8", token_topk=512
    )
    reindex = dataclasses.replace(inputs, candidates=blocks)
    assert csa2_indexer._reindex_chunk_rows(16384) == 128
    settings = (192, 256, 512, 1024, 4096)
    reference, *others = _select_per_chunk_setting(monkeypatch, reindex, 512, "mxfp8", settings)
    assert reference.shape == (4096, 512)
    assert bool((reference >= 0).any()), "degenerate test: nothing selected"
    if rank == 15:
        # The last rank's real rows all see more than 512 candidate keys.
        assert bool((reference[:-1] >= 0).all())
    for rows, selected in zip(settings, others):
        assert bytes_equal(selected, reference), f"{rows}-row chunks"

    def select():
        return csa2_indexer.fused_candidate_topk(reindex, 512, "mxfp8")

    for rows in (512, 1024):
        monkeypatch.setattr(csa2_indexer, "_REINDEX_CHUNK_ROWS", rows)
        assert_replays_bit_exact(
            select, (), backward=False, contention=True, what=f"Reindex, {rows}-row chunks"
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = select()
        for _ in range(2):
            graph.replay()
            torch.cuda.synchronize()
            assert bytes_equal(captured, reference), f"{rows}-row chunks, graph replay"


@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("cp", [1, 2])
def test_reindex_chunk_rows_bit_identical_on_packed_segments(monkeypatch, cp, ratio, precision):
    """Empty, padded and CP-cut segments (326 or 163 rows): the default 48-row chunks against
    100-row chunks (small radix), 160-row chunks (large radix, ragged small tail) and one chunk of
    every row (large radix)."""
    _require_sm100_cudnn()
    seeded()
    monkeypatch.setattr(csa2_indexer, "_QUERY_CHUNK_SIZE", 48)
    inputs = _selection_inputs(
        [0, 65, 65, 322], [0, 66, 66, 326], 260, 326 // cp, cp, ratio, 32, True
    )
    _, blocks = csa2_candidates.fused_candidate_blocks(
        inputs, topk_blocks=3, block_size=8, precision=precision, token_topk=7
    )
    reindex = dataclasses.replace(inputs, candidates=blocks)
    rows = inputs.q.shape[0]
    assert csa2_indexer._reindex_chunk_rows(24) == 48
    assert max(_chunk_sizes(rows, 160)) > RADIX_SMALL_ROWS >= min(_chunk_sizes(rows, 160))
    settings = (100, 160, 1024)
    reference, *others = _select_per_chunk_setting(monkeypatch, reindex, 7, precision, settings)
    assert bool((reference >= 0).any()), "degenerate test: nothing selected"
    for chunk, selected in zip(settings, others):
        assert bytes_equal(selected, reference), chunk


@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
def test_reindex_chunk_rows_keep_ties(monkeypatch, precision):
    """Every key is the same vector, so each row's candidate keys all score the same and the
    radix's choice among them is arbitrary. The selection is still the first Top-K candidates
    in key order, with the default 48-row chunks, 160-row chunks and one 600-row chunk."""
    _require_sm100_cudnn()
    seeded()
    monkeypatch.setattr(csa2_indexer, "_QUERY_CHUNK_SIZE", 48)
    inputs = _selection_inputs([0, 599], [0, 600], 600, 600, 1, 1, 32, True)
    inputs = dataclasses.replace(inputs, k=inputs.k[:1].expand_as(inputs.k).contiguous())
    _, blocks = csa2_candidates.fused_candidate_blocks(
        inputs, topk_blocks=8, block_size=8, precision=precision, token_topk=16
    )
    reindex = dataclasses.replace(inputs, candidates=blocks)
    reference, *others = _select_per_chunk_setting(monkeypatch, reindex, 16, precision, (160, 1024))
    for chunk, selected in zip((160, 1024), others):
        assert bytes_equal(selected, reference), chunk
    # All ties: each row keeps its first 16 visible candidate keys, in ascending order.
    keys = (blocks.indices.long()[:, :, None] * 8 + torch.arange(8, device="cuda")).flatten(1)
    visible = (blocks.indices[:, :, None] >= 0).expand(-1, -1, 8).flatten(1)
    visible &= keys < inputs.visible[:, None]
    visible &= inputs.valid[:, None]
    expected = torch.full_like(reference, -1)
    for row in range(reference.shape[0]):
        first = keys[row][visible[row]][:16] + inputs.starts[row]
        expected[row, : first.numel()] = first.int()
    assert int((expected >= 0).sum(1).max()) == 16, "degenerate test: no row has 16 keys"
    assert bytes_equal(reference, expected)


@pytest.mark.parametrize("chunk", [160, 1024])
@pytest.mark.parametrize(
    "ratio,cudnn_loss", [(1, True), (2, False)], ids=["r1-mxfp8-cudnn", "r2-mxfp8-triton"]
)
def test_reindex_chunk_rows_thd_stack_bit_identical(monkeypatch, ratio, cudnn_loss, chunk):
    """CompressedSparseAttention2 on packed input with real kernels (256 rows): the Reindex
    layer's default 48-row chunks against 160 + 96 rows or one 256-row chunk."""
    thd_stack_off_vs_on(
        monkeypatch,
        "_REINDEX_CHUNK_ROWS",
        ratio=ratio,
        precision="mxfp8",
        candidates=True,
        cudnn_loss=cudnn_loss,
        values=(None, chunk),
    )
