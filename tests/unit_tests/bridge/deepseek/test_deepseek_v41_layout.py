# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Document rows of plain, packed and context-parallel DeepSeek-V4.1 inputs (CPU).

With context parallelism, threads play the ranks (see ``deepseek_v41_ranks``).
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.deepseek.deepseek_v41.modeling.layout import DocumentLayout
from tests.unit_tests.bridge.deepseek import deepseek_v41_ranks as ranks

REACH, ALIGNMENT = 3, 2
TOTAL = 30
# Packed: documents of 9, 5 and 14 positions, then 2 positions of padding. The second and
# third documents end with one padded position each.
BOUNDS, REAL_ENDS = [0, 9, 14, 28], [0, 9, 13, 26]
PACKED_LENGTHS = [9, 5, 14, 2]
PLAIN_BATCH = 2


def _packed_params():
    return SimpleNamespace(
        qkv_format="thd",
        cu_seqlens_q=torch.tensor(REAL_ENDS),
        cu_seqlens_q_padded=torch.tensor(BOUNDS),
    )


def _where(packed):
    """``[TOTAL, batch, 2]``: the document (counted from 1) and the position of every token."""
    if packed:
        cells = [(doc + 1, pos) for doc, n in enumerate(PACKED_LENGTHS) for pos in range(n)]
        return torch.tensor(cells, dtype=torch.float32).unsqueeze(1)
    position = torch.arange(TOTAL, dtype=torch.float32)
    return torch.stack(
        [torch.stack([torch.full((TOTAL,), doc + 1.0), position], dim=-1) for doc in range(2)],
        dim=1,
    )


def _token_index(packed, document, position):
    """Index of a token in the sequence-major flattening of the whole microbatch."""
    if packed:
        return torch.tensor(BOUNDS + [TOTAL])[document] + position
    return position * PLAIN_BATCH + document


def _document_lengths(packed):
    return PACKED_LENGTHS if packed else [TOTAL] * PLAIN_BATCH


def _layouts(packed, size):
    rank_links = ranks.links(size)
    hidden = torch.zeros(TOTAL // size, 1 if packed else PLAIN_BATCH, 1)
    params = _packed_params() if packed else None
    return rank_links, [
        DocumentLayout(hidden, params, link=link, reach=REACH, alignment=ALIGNMENT)
        for link in rank_links
    ]


def _positions(layout):
    if layout.token_positions is not None:
        return layout.token_positions
    return torch.arange(layout.shape[1]).expand(layout.shape)


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "thd"])
@pytest.mark.parametrize("size", [1, 2, 3])
def test_a_rank_holds_its_tokens_and_the_ones_they_read(packed, size):
    where = _where(packed)
    rank_links, layouts = _layouts(packed, size)
    length = TOTAL // size
    slices = [
        where[rank * length : (rank + 1) * length].clone().requires_grad_(True)
        for rank in range(size)
    ]
    numbers = torch.arange(1, where[..., 0].numel() + 1).view(TOTAL, -1)
    torch.manual_seed(0)
    weights = [torch.randn(*layout.shape, 2) for layout in layouts]

    def work(rank):
        layout = layouts[rank]
        rows = layout.with_halo(slices[rank])
        (rows * weights[rank]).sum().backward()
        ids = layout.document_ids(numbers[rank * length : (rank + 1) * length].transpose(0, 1))
        return rows.detach(), ids

    expected_grad = torch.zeros(where.shape).flatten(0, 1)
    real_tokens = 0
    for rank, (rows, ids) in enumerate(ranks.run_ranks(rank_links, work)):
        layout = layouts[rank]
        assert rows.shape[:2] == layout.shape == ids.shape
        # The rank's own tokens come back in order, and nothing else does.
        assert torch.equal(layout.sequence(rows), slices[rank].detach())
        local = layout.documents(torch.ones(length, where.size(1))) > 0
        filled = rows[..., 0] > 0
        assert not (local & ~filled).any()
        # A row is one stretch of one document, starting where its groups start.
        positions = _positions(layout)
        assert torch.equal(rows[..., 1][filled], positions[filled].float())
        assert not (positions[:, 0] % ALIGNMENT).any()
        for row in range(layout.shape[0]):
            assert rows[row, filled[row], 0].unique().numel() == 1
            first = int(local[row].float().argmax())
            # Before a rank's first token of a document sit the tokens it reads.
            assert filled[row, :first].all()
            assert first >= min(REACH, int(positions[row, first]))
        token = _token_index(packed, rows[..., 0].long() - 1, rows[..., 1].long())
        assert torch.equal(ids[filled], token[filled] + 1) and not ids[~filled].any()
        expected_grad.index_add_(0, token[filled], weights[rank][filled])

        valid = layout.valid_tokens()
        if valid is None:
            assert not packed and size == 1
            real_tokens += int(local.sum())
        else:
            assert not (valid & ~local).any()
            real_tokens += int(valid.sum())
    # A token's gradient is the sum over the ranks that read it.
    got = torch.cat([part.grad for part in slices]).flatten(0, 1)
    torch.testing.assert_close(got, expected_grad)
    assert real_tokens == (REAL_ENDS[-1] if packed else TOTAL * PLAIN_BATCH)


def _computed_here(layout, where_slice, rank, ratio, lengths):
    """What a rank computes for its groups: document, number in the document, and the rank.

    As in the model, a group past the end of its document comes out as zeros.
    """
    rows = layout.documents(where_slice)
    document = rows[..., 0].amax(dim=1, keepdim=True)
    number = _positions(layout)[:, :1] // ratio + torch.arange(layout.shape[1] // ratio)
    values = torch.stack(
        [document.expand_as(number), number.float(), torch.full(number.shape, rank + 1.0)], dim=-1
    )
    counts = torch.tensor(lengths)[document.long() - 1] // ratio
    return values * (number < counts).unsqueeze(-1)


def _owner(packed, document, number, ratio, length):
    """The rank that holds the last token of a group."""
    return int(_token_index(packed, document, (number + 1) * ratio - 1)) // (
        length * (1 if packed else PLAIN_BATCH)
    )


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "thd"])
@pytest.mark.parametrize("size", [1, 2, 3])
@pytest.mark.parametrize("ratio", [1, 2])
def test_compressed_positions_reach_every_rank_that_holds_their_document(packed, size, ratio):
    where = _where(packed)
    rank_links, layouts = _layouts(packed, size)
    length = TOTAL // size
    lengths = _document_lengths(packed)
    values = [
        _computed_here(layout, where[rank * length : (rank + 1) * length], rank, ratio, lengths)
        .clone()
        .requires_grad_(True)
        for rank, layout in enumerate(layouts)
    ]
    torch.manual_seed(1)

    def work(rank):
        layout = layouts[rank]
        published = layout.publish(values[rank], ratio)
        weights = torch.randn(published.shape)
        (published * weights).sum().backward()
        # A stage boundary carries the positions per token and shares them again.
        tokens = layout.tokens_from_positions(published.detach(), ratio)
        carried = layout.documents(layout.sequence(tokens))
        return published.detach(), weights, layout.positions_from_tokens(carried, ratio)

    results = ranks.run_ranks(rank_links, work)
    total_weight = {}
    for rank, (published, weights, returned) in enumerate(results):
        documents = layouts[rank].documents(where[rank * length : (rank + 1) * length])
        documents = documents[..., 0].amax(dim=1).long() - 1
        assert published.size(1) == max(lengths[doc] // ratio for doc in documents.tolist())
        for row, doc in enumerate(documents.tolist()):
            count = lengths[doc] // ratio
            for number in range(published.size(1)):
                got = published[row, number].tolist()
                if number >= count:
                    assert got == [0, 0, 0]
                    continue
                owner = _owner(packed, doc, number, ratio, length)
                assert got == [doc + 1, number, owner + 1]
                key = (doc, number)
                total_weight[key] = total_weight.get(key, 0) + weights[row, number]
        assert torch.equal(returned, published)
    # A position's gradient, summed over the ranks that read it, returns to the rank that
    # computed it; what a rank computed for a group it does not own is not used.
    for rank, value in enumerate(values):
        for row, slot in value.detach()[..., 0].nonzero().tolist():
            doc, number = int(value[row, slot, 0]) - 1, int(value[row, slot, 1])
            owned = _owner(packed, doc, number, ratio, length) == rank
            expected = total_weight[(doc, number)] if owned else torch.zeros(3)
            torch.testing.assert_close(value.grad[row, slot], expected)


def test_layouts_reject_inputs_they_cannot_place():
    link = ranks.links(2)[0]
    with pytest.raises(ValueError, match="fewer than the 4"):
        DocumentLayout(torch.zeros(3, 2, 1), None, link=link, reach=REACH, alignment=ALIGNMENT)
    with pytest.raises(ValueError, match="fit in 20 positions"):
        DocumentLayout(torch.zeros(20, 1, 1), _packed_params())
    params = _packed_params()
    params.cu_seqlens_q = torch.tensor([0, 9, 15, 28])
    with pytest.raises(ValueError, match="more real tokens"):
        DocumentLayout(torch.zeros(TOTAL, 1, 1), params)
    with pytest.raises(ValueError, match="one row"):
        DocumentLayout(torch.zeros(15, 2, 1), _packed_params())
