# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Path, compressor and loss-edge tests for DSv4 shared-prefix packs."""

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.csa_utils.shared_prefix import (
    build_shared_prefix_plan,
)

pytestmark = pytest.mark.single_rank


def _plan(lengths, prompt, cp_size, alignment=1):
    paths = [torch.arange(n) for n in lengths]
    return build_shared_prefix_plan(
        paths,
        paths,
        [prompt] * len(paths),
        routes=None,
        media=None,
        cp_size=cp_size,
        alignment=alignment,
    )


def test_fork_inside_an_overlapping_group():
    plan = _plan([10, 10], 5, 4)
    assert (plan.num_rows, plan.padded_rows, plan.local_rows) == (15, 16, 4)
    assert plan.parents[[0, 5, 10, 15]].tolist() == [-1, 4, 4, -1]
    assert plan.logical_to_physical[10:].tolist() == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
    parts = [plan.local(r, window_size=4, ratio=4) for r in range(4)]
    assert [s.entries.tolist() for s in parts] == [[3], [7], [], [12]]
    assert parts[2].window[2].tolist() == [2, 3, 4, 10]
    assert parts[2].visible[2].tolist() == [3, -1]
    last = parts[3]
    assert last.groups.tolist() == [[4, 10, 11, 12]]
    assert last.previous.tolist() == [[0, 1, 2, 3]]
    assert last.compressor_positions.tolist() == [0, 4]
    assert last.needed_window.tolist() == [4, 10, 11, 12, 13, 14]
    assert last.needed_entries.tolist() == [3, 12]
    assert last.visible_chunk(2, 4).tolist() == [[3, 12], [-1, -1]]
    assert last.needed_hidden.tolist() == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
    assert last.window[-1].tolist() == [-1] * 4


@pytest.mark.parametrize("field", ["tokens", "positions", "media", "routes"])
def test_exact_execution_identity(field):
    records = {
        "tokens": [torch.arange(8) for _ in range(3)],
        "positions": [torch.arange(8) for _ in range(3)],
        "media": [torch.zeros(8, 2, dtype=torch.long) for _ in range(3)],
        "routes": [torch.ones(8, 3, 2, dtype=torch.int32) for _ in range(3)],
    }
    records[field][2][3].view(-1)[-1] += 1
    plan = build_shared_prefix_plan(**records, prompt_lengths=[7, 7, 7])
    # One disagreement cuts the shared region, even where later rows match again.
    assert plan.shared_length == 3
    physical = plan.logical_to_physical.view(3, 8)
    assert physical[:, 2].tolist() == [2] * 3
    assert torch.equal(physical[0, 3:7], physical[1, 3:7])
    assert set(physical[2, 3:].tolist()).isdisjoint(physical[:2, 3:].flatten().tolist())
    assert physical[:, 7].unique().numel() == 3
    assert torch.equal(plan.restore(plan.positions), torch.cat(records["positions"]))


def test_missing_or_incomplete_execution_records():
    path = torch.arange(6)
    with pytest.raises(ValueError, match="routes"):
        build_shared_prefix_plan([path], [path], [3], routes=[torch.full((6,), -1)], media=None)
    with pytest.raises(ValueError, match="media"):
        build_shared_prefix_plan([path], [path], [3], routes=None, media=[path[:-1]])
    with pytest.raises(ValueError, match="Prompt lengths"):
        build_shared_prefix_plan([path], [path], [7], routes=None, media=None)


def test_hca_branch_alignment_and_empty_ranks():
    plan = _plan([260, 270], 129, 4, alignment=128)
    assert plan.local_rows == 128
    last = plan.local(3, window_size=5, ratio=128)
    assert last.entries.tolist() == [386]
    assert last.groups[0].tolist() == [128, *range(260, 387)]
    assert last.previous.eq(-1).all()
    assert torch.equal(last.groups, last.compressor_rows)
    assert last.visible_chunk(1, 3).tolist() == [[127, -1], [127, 386]]
    for ratio in (0, 4, 128):
        empty = _plan([3, 3], 3, 4, alignment=8).local(3, window_size=4, ratio=ratio)
        assert empty.rows.eq(-1).all() and empty.window.eq(-1).all()
        assert empty.visible.shape == (8, 0)
        assert empty.groups.shape == empty.previous.shape == (0, ratio)
        assert empty.needed_entries.numel() == empty.needed_hidden.numel() == 0


def _independent_attention(x):
    """Small differentiable reference. Each response runs on its own contiguous path."""
    outputs = []
    blocks = []
    for end in range(1, x.size(0) + 1):
        if end % 4 == 0:
            block = x[end - 4 : end].mean(0)
            if end >= 8:
                block = block + 0.25 * x[end - 8 : end - 4].mean(0)
            blocks.append(block)
        kv = torch.cat([x[max(0, end - 3) : end], *(b[None] for b in blocks)])
        outputs.append(torch.softmax(kv @ x[end - 1], dim=0) @ kv)
    return torch.stack(outputs)


@pytest.mark.parametrize("cp_size", [1, 4])
def test_logical_loss_edges_and_shared_gradients(cp_size):
    """Compare a single physical forward with independent branch evaluation."""
    lengths = (14, 12, 13)
    paths = [torch.cat((torch.arange(5), tail)) for tail in torch.arange(5, 29).split([9, 7, 8])]
    plan = build_shared_prefix_plan(
        paths,
        [torch.arange(n) for n in lengths],
        [5] * len(lengths),
        routes=None,
        media=None,
        cp_size=cp_size,
        alignment=4,
    )
    generator = torch.Generator().manual_seed(101)
    table = torch.randn(
        plan.num_rows, 7, generator=generator, dtype=torch.double, requires_grad=True
    )
    expected = torch.cat([_independent_attention(table[path].sin()) for path in paths])

    # Exercise the stock compressor's adjacent-group overlap convention. The
    # two different coefficients distinguish a predecessor from the group itself.
    packed = plan.pack(torch.cat(paths))
    x = table[packed].sin()
    parts = [plan.local(r, window_size=3, ratio=4) for r in range(cp_size)]
    pooled = []
    for part in parts:
        values = x[part.compressor_rows].mean(1)
        previous = values.roll(1, dims=0) * (part.compressor_group_ids != 0)[:, None]
        pooled.append((values + 0.25 * previous)[part.entry_slots])
    entries = torch.cat([p.entries for p in parts])
    compressed = torch.cat(pooled)
    outputs = []
    for part in parts:
        valid = part.rows >= 0
        window, visible = part.window[valid], part.visible[valid]
        candidates = compressed[torch.searchsorted(entries, visible)]
        kv = torch.cat((x[window.clamp_min(0)], candidates), dim=1)
        mask = torch.cat((window, visible), dim=1) >= 0
        scores = (x[part.rows[valid], None] * kv).sum(-1).masked_fill(~mask, -torch.inf)
        outputs.append((scores.softmax(1)[:, :, None] * kv).sum(1))
    result = torch.cat(outputs)
    pad = result.new_zeros((plan.padded_rows - plan.num_rows, result.size(1)))
    actual = plan.restore(torch.cat((result, pad)))
    torch.testing.assert_close(actual, expected)

    # Each last prompt token predicts a different first action. Earlier prompt
    # rows receive gradients only through the attention dependencies.
    weights = torch.randn(expected.shape, dtype=torch.double, generator=generator)
    for branch in weights.split(lengths):
        branch[:4].zero_()
    (reference_grad,) = torch.autograd.grad(expected, table, weights)
    (actual_grad,) = torch.autograd.grad(actual, table, weights)
    assert reference_grad[:4].abs().sum() > 0
    torch.testing.assert_close(actual_grad, reference_grad)


def test_interleaved_prompts_have_independent_halos():
    # Two groups with one common token. Repeated replies must not be deduplicated.
    a, b = torch.arange(11), torch.arange(11)
    b[1] += 100
    paths = [a, b, b, a]
    plan = build_shared_prefix_plan(paths, [a] * 4, [6] * 4, routes=None, media=None, cp_size=4)
    rows = plan.logical_to_physical.view(4, 11)
    assert (plan.shared_length, plan.num_rows) == (1, 31)
    assert rows[:, 6:].unique().numel() == 20
    assert torch.equal(rows[0, :6], rows[3, :6])
    assert torch.equal(rows[1, :6], rows[2, :6])
    assert torch.equal(plan.restore(plan.pack(torch.cat(paths))), torch.cat(paths))
    for path in rows:
        end = path[7].item()
        shard = plan.local(end // plan.local_rows, ratio=4, window_size=5)
        slot = (shard.entries == end).nonzero().item()
        assert torch.equal(shard.groups[slot], path[4:8])
        assert torch.equal(shard.previous[slot], path[:4])
        assert torch.equal(shard.window[end % plan.local_rows], path[3:8])
