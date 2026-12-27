# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Explicit DeepSeek-V4.1 layer state and its exact packing at pipeline boundaries (CPU)."""

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.deepseek.deepseek_v41.modeling import state as v41_state
from megatron.bridge.models.deepseek.deepseek_v41.modeling.layout import DocumentLayout
from megatron.bridge.models.deepseek.deepseek_v41.modeling.sparse_attention import CSA2State
from tests.unit_tests.bridge.deepseek import deepseek_v41_ranks as ranks

STREAMS, HIDDEN, HEAD_DIM, INDEX_DIM, BLOCK, CAPACITY = 4, 8, 6, 5, 2, 3
PACKING = dict(candidate_block_size=BLOCK, candidate_capacity=CAPACITY)
UNPACKING = dict(
    stream_width=STREAMS * HIDDEN,
    num_streams=STREAMS,
    head_dim=HEAD_DIM,
    index_head_dim=INDEX_DIM,
    **PACKING,
)


def _layout(packed: bool):
    """Plain: 2 documents of 7 tokens. Packed: documents of 7 and 4 tokens in one row."""
    if not packed:
        hidden = torch.zeros(7, 2, 1)
        return DocumentLayout(hidden, None), hidden
    hidden = torch.zeros(11, 1, 1)
    params = SimpleNamespace(
        qkv_format="thd", cu_seqlens_q=torch.tensor([0, 7, 11]), cu_seqlens_q_padded=None
    )
    return DocumentLayout(hidden, params), hidden


def _random_state(layout, hidden, dtype, *, ratio=2, with_candidates=True, with_tokens=True):
    documents, length = layout.shape
    positions = length // ratio
    sequence, batch = hidden.shape[:2]
    blocks = torch.zeros(documents, length, -(-positions // BLOCK), dtype=torch.bool)
    for document in range(documents):
        for token in range(length):
            keep = torch.randperm(blocks.size(-1))[: torch.randint(0, CAPACITY + 1, ()).item()]
            blocks[document, token, keep] = True
    candidates = blocks.repeat_interleave(BLOCK, dim=-1)[..., :positions]
    topk = torch.randint(-1, length + positions, (documents, length, 3))
    return v41_state.V41State(
        # Values that BF16 cannot hold, to show the collapse weights travel in full FP32.
        pre_mix=torch.randn(sequence, batch, STREAMS) * 1.2345678,
        compressed_kv=torch.randn(documents, positions, HEAD_DIM).to(dtype),
        index_keys=torch.randn(documents, positions, INDEX_DIM).to(dtype),
        topk_indices=topk,
        candidates=candidates if with_candidates else candidates[..., :0],
        token_ids=(
            torch.randint(0, 129280, (documents, length))
            if with_tokens
            else torch.empty(documents, 0, dtype=torch.long)
        ),
        meta=torch.tensor([ratio, 1, 1, 1, int(with_candidates)]),
        indexer_loss=torch.zeros(()),
    )


def _real_rows(layout, tensor):
    """Entries of a ``[documents, length, ...]`` tensor that belong to real tokens."""
    return layout.documents(layout.sequence(tensor))


def _real_positions(layout, tensor, ratio=2):
    """Entries of a ``[documents, positions, ...]`` tensor whose group of tokens is complete."""
    lengths = layout.documents(torch.ones(layout.sequence(tensor.new_zeros(layout.shape)).shape))
    counts = lengths.sum(dim=1).long() // ratio
    keep = torch.arange(tensor.size(1)) < counts.unsqueeze(1)
    return tensor * keep.unsqueeze(-1)


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "thd"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_candidates", [True, False])
def test_a_stage_boundary_returns_the_state_bit_for_bit(packed, dtype, with_candidates):
    torch.manual_seed(3)
    layout, hidden = _layout(packed)
    streams = torch.randn(*hidden.shape[:2], STREAMS * HIDDEN).to(dtype)
    state = _random_state(layout, hidden, dtype, with_candidates=with_candidates)

    wire = v41_state.pack_boundary(streams, state, layout, **PACKING)
    assert wire.dtype == dtype and wire.shape[:2] == streams.shape[:2]
    got_streams, got = v41_state.unpack_boundary(wire, layout, **UNPACKING)

    assert torch.equal(got_streams, streams)
    assert got.pre_mix.dtype == torch.float32 and torch.equal(got.pre_mix, state.pre_mix)
    assert torch.equal(got.meta, state.meta)
    assert torch.equal(got.token_ids, _real_rows(layout, state.token_ids))
    assert torch.equal(got.topk_indices, _real_rows(layout, state.topk_indices + 1) - 1)
    for name in ("compressed_kv", "index_keys"):
        assert torch.equal(getattr(got, name), _real_positions(layout, getattr(state, name)))
    if with_candidates:
        mask = state.candidates
        padded = torch.zeros(*layout.shape, mask.size(-1), dtype=torch.bool)
        padded[:] = mask
        assert torch.equal(
            _real_rows(layout, got.candidates.float()), _real_rows(layout, padded.float())
        )
    else:
        assert got.candidates.size(-1) == 0


def test_a_first_stage_without_published_state_packs_and_unpacks():
    layout, hidden = _layout(False)
    streams = torch.randn(7, 2, STREAMS * HIDDEN).to(torch.bfloat16)
    state = v41_state.initial_state(streams, layout, STREAMS, HEAD_DIM, INDEX_DIM, None)
    got_streams, got = v41_state.unpack_boundary(
        v41_state.pack_boundary(streams, state, layout, **PACKING), layout, **UNPACKING
    )
    assert torch.equal(got_streams, streams) and torch.equal(got.pre_mix, state.pre_mix)
    assert got.meta.tolist() == [0, 0, 0, 0, 0] and got.token_ids.size(1) == 0
    assert got.compressed_kv.shape == (2, 0, HEAD_DIM) and got.topk_indices.shape == (2, 7, 0)
    csa2 = v41_state.csa2_state(got)
    assert csa2.compressed_kv is None and csa2.topk_indices is None and csa2.candidates is None


def test_gradients_cross_a_stage_boundary_exactly():
    """The receiving stage's FP32 gradients of the collapse weights reach the sender intact."""
    torch.manual_seed(5)
    layout, hidden = _layout(True)
    dtype = torch.bfloat16
    streams = torch.randn(11, 1, STREAMS * HIDDEN).to(dtype).requires_grad_(True)
    state = _random_state(layout, hidden, dtype)
    pre_mix = state.pre_mix.clone().requires_grad_(True)
    kv = state.compressed_kv.clone().requires_grad_(True)
    state = state._replace(pre_mix=pre_mix, compressed_kv=kv)

    wire = v41_state.pack_boundary(streams, state, layout, **PACKING)
    # The pipeline hands the next stage a tensor without history and returns its gradient.
    received = wire.detach().clone().requires_grad_(True)
    got_streams, got = v41_state.unpack_boundary(received, layout, **UNPACKING)
    weights = torch.randn_like(got.pre_mix) * 3.14159
    kv_weights = torch.randn(got.compressed_kv.shape)
    loss = (
        (got.pre_mix * weights).sum()
        + (got.compressed_kv.float() * kv_weights).sum()
        + got_streams.float().sum()
    )
    loss.backward()
    wire.backward(received.grad)

    assert pre_mix.grad.dtype == torch.float32 and torch.equal(pre_mix.grad, weights)
    assert torch.equal(kv.grad, _real_positions(layout, kv_weights).to(dtype))
    assert torch.equal(streams.grad, torch.ones_like(streams))


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "thd"])
def test_a_stage_boundary_shares_compressed_positions_among_context_parallel_ranks(packed):
    """Each rank sends the positions it computed; the next stage's ranks all get them back."""
    torch.manual_seed(11)
    size, length, ratio, dtype = 2, 8, 2, torch.bfloat16
    rank_links = ranks.links(size)
    params = (
        SimpleNamespace(
            qkv_format="thd", cu_seqlens_q=torch.tensor([0, 11, 16]), cu_seqlens_q_padded=None
        )
        if packed
        else None
    )
    batch = 1 if packed else 2
    layouts = [
        DocumentLayout(torch.zeros(length, batch, 1), params, link=link, reach=3, alignment=2)
        for link in rank_links
    ]
    computed = [
        torch.randn(*layout.shape[:1], layout.shape[1] // ratio, HEAD_DIM)
        .to(dtype)
        .requires_grad_(True)
        for layout in layouts
    ]
    token_ids = torch.randint(0, 129280, (batch, size * length))

    def work(rank):
        layout = layouts[rank]
        streams = torch.randn(length, batch, STREAMS * HIDDEN).to(dtype)
        published = layout.publish(computed[rank], ratio)
        rows, slots = layout.shape[0], published.size(1)
        ids = layout.document_ids(token_ids[:, rank * length : (rank + 1) * length])
        state = v41_state.V41State(
            pre_mix=torch.randn(length, batch, STREAMS),
            compressed_kv=published,
            index_keys=published[..., :INDEX_DIM],
            topk_indices=torch.randint(-1, layout.shape[1] + slots, (rows, layout.shape[1], 3)),
            candidates=torch.zeros(rows, layout.shape[1], 0, dtype=torch.bool),
            token_ids=ids,
            meta=torch.tensor([ratio, 1, 1, 1, 0]),
            indexer_loss=torch.zeros(()),
        )
        wire = v41_state.pack_boundary(streams, state, layout, **PACKING)
        received = wire.detach().clone().requires_grad_(True)
        _, got = v41_state.unpack_boundary(received, layout, **UNPACKING)
        weights = torch.randn(published.shape)
        # The same objective with and without the boundary in between.
        (direct,) = torch.autograd.grad(
            (published.float() * weights).sum(), computed[rank], retain_graph=True
        )
        (got.compressed_kv.float() * weights).sum().backward()
        wire.backward(received.grad)
        assert torch.equal(got.compressed_kv, published)
        assert torch.equal(got.index_keys, published[..., :INDEX_DIM])
        assert torch.equal(got.token_ids, ids)
        assert torch.equal(got.topk_indices, _real_rows(layout, state.topk_indices + 1) - 1)
        assert torch.equal(computed[rank].grad, direct)
        return bool(direct.abs().sum() > 0)

    assert all(ranks.run_ranks(rank_links, work))


def test_layer_state_round_trips_through_the_attention_view():
    layout, hidden = _layout(False)
    state = _random_state(layout, hidden, torch.float32)
    csa2 = v41_state.csa2_state(state)
    assert isinstance(csa2, CSA2State) and csa2.compress_ratio == 2
    csa2.topk_indices = csa2.topk_indices + 1
    updated = v41_state.with_csa2(state, csa2)
    assert torch.equal(updated.topk_indices, state.topk_indices + 1)
    assert updated.compressed_kv is state.compressed_kv and updated.pre_mix is state.pre_mix
    assert updated.meta.tolist() == [2, 1, 1, 1, 1]
    # A layer's indexer loss accumulates; a stage boundary does not carry it.
    csa2.indexer_loss = torch.tensor(0.25)
    assert (
        v41_state.with_csa2(updated._replace(indexer_loss=torch.tensor(0.5)), csa2).indexer_loss
        == 0.75
    )
