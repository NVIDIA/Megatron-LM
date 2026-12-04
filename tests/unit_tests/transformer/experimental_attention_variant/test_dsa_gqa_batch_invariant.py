# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Batch-invariant DSA over GQA: one routing and attention path for training and generation."""

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant import dsa_gqa_inference_kernels

pytestmark = [
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or not dsa_gqa_inference_kernels.HAVE_GLUON
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
        reason="Batch-invariant DSA requires Gluon on SM100 or SM103",
    ),
]

INDEX_DIM = 128
HEAD_DIM = 128
HEADS = 16
TOPK = 512
PAGE = 256


def _reference_canonical(scores: torch.Tensor, lengths: torch.Tensor, topk: int) -> torch.Tensor:
    rows = []
    for row, length in zip(scores, lengths.tolist()):
        # A stable sort keeps smaller positions first among equal scores.
        order = torch.argsort(-row[:length], stable=True)
        kept = order[:topk].sort().values.to(torch.int32)
        rows.append(torch.nn.functional.pad(kept, (0, topk - kept.numel()), value=-1))
    return torch.stack(rows)


def test_canonical_topk_breaks_ties_toward_smaller_positions():
    from megatron.core.transformer.experimental_attention_variant.dsa_gqa_batch_invariant import (
        canonicalize_topk,
    )

    torch.manual_seed(0)
    rows, width = 6, 3000
    # Four distinct values: most scores tie at the cutoff.
    scores = torch.randint(0, 4, (rows, width), device="cuda").float()
    lengths = torch.tensor([3000, 2049, 512, 300, 1, 0], device="cuda", dtype=torch.int32)
    expected = _reference_canonical(scores, lengths, TOPK)
    # Any exact top-k set, in any order: the ties at the cutoff are picked at random.
    selected = torch.full((rows, TOPK), -1, device="cuda", dtype=torch.int32)
    for row in range(rows):
        length = int(lengths[row])
        if length == 0:
            continue
        keep = min(TOPK, length)
        values = scores[row, :length]
        threshold = values.topk(keep).values.min()
        above = torch.nonzero(values > threshold).flatten()
        ties = torch.nonzero(values == threshold).flatten()
        ties = ties[torch.randperm(ties.numel(), device="cuda")[: keep - above.numel()]]
        chosen = torch.cat((above, ties))
        selected[row, :keep] = chosen[torch.randperm(keep, device="cuda")].to(torch.int32)
    out = torch.empty_like(selected)
    canonicalize_topk(scores, lengths, selected, out=out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def _paged_problem(lengths, groups=1, seed=0):
    torch.manual_seed(seed)
    requests = len(lengths)
    max_pages = -(-max(lengths) // PAGE)
    pages = requests * max_pages
    table = torch.randperm(pages, device="cuda").view(requests, max_pages).to(torch.int32)
    keys = torch.randn(pages, PAGE, groups, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    index_keys = torch.randn(pages, PAGE, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
    return table, keys, values, index_keys


def _rows_for(lengths, query_rows):
    """Row requests and causal lengths for the last ``query_rows[r]`` tokens of request r."""
    requests, row_lengths = [], []
    for request, (length, count) in enumerate(zip(lengths, query_rows)):
        requests += [request] * count
        row_lengths += list(range(length - count + 1, length + 1))
    as_int = lambda x: torch.tensor(x, device="cuda", dtype=torch.int32)
    return as_int(requests), as_int(row_lengths)


def _attend(rows, table, keys, values, index_keys, query, index_query, width):
    from megatron.core.transformer.experimental_attention_variant import dsa_gqa_batch_invariant

    requests, lengths = rows
    return dsa_gqa_batch_invariant.sparse_attention_rows(
        query=query,
        key_cache=keys,
        value_cache=values,
        index_query=index_query,
        index_key_cache=index_keys,
        block_table=table,
        row_requests=requests,
        row_lengths=lengths,
        width=width,
        index_topk=TOPK,
        softmax_scale=HEAD_DIM**-0.5,
        workspace=dsa_gqa_batch_invariant.gvr2_workspace(query.device),
    )


def test_rows_do_not_depend_on_the_batch():
    """A token's output is bitwise the same alone, in a decode batch, or in a prefill chunk."""
    lengths = [3000, 700, 1500]
    query_rows = [40, 1, 300]
    table, keys, values, index_keys = _paged_problem(lengths)
    requests, row_lengths = _rows_for(lengths, query_rows)
    num_rows = requests.numel()
    query = torch.randn(num_rows, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    index_query = torch.randn(num_rows, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
    problem = (table, keys, values, index_keys)

    full = _attend((requests, row_lengths), *problem, query, index_query, 4096)
    # A different width, a reversed order and single-row calls all reproduce it.
    order = torch.arange(num_rows - 1, -1, -1, device="cuda")
    reversed_rows = _attend(
        (requests[order], row_lengths[order]), *problem, query[order], index_query[order], 8192
    )
    assert torch.equal(reversed_rows, full[order])
    for row in (0, 39, 40, num_rows - 1):
        single = _attend(
            (requests[row : row + 1], row_lengths[row : row + 1]),
            *problem,
            query[row : row + 1],
            index_query[row : row + 1],
            4096,
        )
        assert torch.equal(single, full[row : row + 1])


def test_training_tiles_match_paged_rows():
    """SBHD training tiles reproduce generation's paged rows bitwise."""
    from megatron.core.transformer.experimental_attention_variant import dsa_gqa_batch_invariant

    torch.manual_seed(1)
    seq, batch, groups = 1300, 2, 2
    q_index = torch.randn(seq, batch, 1, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
    k_index = torch.randn_like(q_index)
    query = torch.randn(seq, batch, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(seq, batch, groups, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    q_start, q_end = 700, 1300
    positions = torch.arange(q_start, q_end, device="cuda")
    canonical = dsa_gqa_batch_invariant.route_training_tile(
        q_index[q_start:q_end], k_index, positions, TOPK
    )
    output = dsa_gqa_batch_invariant.attend_training_tile(
        query[q_start:q_end], key, value, canonical, positions, HEAD_DIM**-0.5
    )

    # The same sequences in a paged cache with a shuffled page table.
    max_pages = -(-seq // PAGE)
    table = torch.randperm(batch * max_pages, device="cuda").view(batch, max_pages).to(torch.int32)
    paged = lambda x: (
        x.new_zeros(batch * max_pages * PAGE, *x.shape[2:])
        .index_copy_(
            0,
            (table.long()[:, :, None] * PAGE + torch.arange(PAGE, device="cuda"))
            .flatten(1)[:, :seq]
            .flatten(),
            x.transpose(0, 1).reshape(batch * seq, *x.shape[2:]),
        )
        .view(batch * max_pages, PAGE, *x.shape[2:])
    )
    rows = _rows_for([seq] * batch, [q_end - q_start] * batch)
    paged_output = _attend(
        rows,
        table,
        paged(key),
        paged(value),
        paged(k_index[:, :, 0]),
        query[q_start:q_end].transpose(0, 1).reshape(-1, HEADS, HEAD_DIM),
        q_index[q_start:q_end, :, 0].transpose(0, 1).reshape(-1, INDEX_DIM),
        4096,
    )
    assert torch.equal(output.transpose(0, 1).reshape_as(paged_output), paged_output)

    support = dsa_gqa_batch_invariant.training_support(canonical, positions, TOPK)
    assert torch.equal(
        dsa_gqa_batch_invariant.canonical_from_support(support, positions, TOPK), canonical
    )
