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
    # Row 9 completes the second branch's group. Rows 6 and 7 belong to its sibling.
    plan = _plan([8, 9], 6, 4)
    last = plan.local(3, window_size=4, ratio=4)
    assert last.groups.tolist() == [[4, 5, 8, 9]]
    assert last.previous.tolist() == [[0, 1, 2, 3]]
    assert last.window[0].tolist() == [4, 5, 8, 9]
    assert last.visible_chunk(0, 3).tolist() == [[3, 9], [3, 9], [-1, -1]]

    # Only the six prompt rows receive both branches' gradients. Padding receives none.
    rows = torch.zeros(plan.padded_rows, requires_grad=True)
    first, second = plan.restore(rows).split([8, 9])
    (first.sum() + 2 * second.sum()).backward()
    assert rows.grad.tolist() == [3] * 6 + [1] * 2 + [2] * 3 + [0]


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
