# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Checks for the packed QSA indexer's causal runs and variable-size CP exchange."""

import pytest
import torch

from megatron.bridge.models.qwen.qwen4_exp.modeling.context_parallel import (
    build_context_parallel_layout,
)
from megatron.bridge.models.qwen.qwen4_exp.modeling.cudnn_qsa import _token_indices
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_packed import _query_runs, _query_shard


@pytest.mark.parametrize("size", [4, 8, 16])
@pytest.mark.parametrize("bounds", [[0, 4096], [0, 32, 3104], [0, 32, 192, 256, 288, 4096]])
def test_query_runs(size, bounds):
    """Every zigzag row sees the prefix of its own document, even after run subdivision."""
    cu = torch.tensor(bounds, dtype=torch.int32)
    for rank in range(size):
        rows = build_context_parallel_layout(cu, size, rank).local_to_global
        offsets, starts, docs = _query_runs(bounds, size, rank)
        assert len(docs) == max(8, 2 * (len(bounds) - 1))
        assert offsets[0] == 0 and offsets[-1] == rows.numel()
        for a, b, pos, doc in zip(offsets, offsets[1:], starts, docs):
            assert a < b and pos + b - a <= bounds[doc + 1] - bounds[doc]
            assert torch.equal(rows[a:b], bounds[doc] + pos + torch.arange(b - a))


def test_query_shards():
    """Simulate both directions of Core's THD all-to-all-v, including empty peer messages."""
    size = 4
    bounds = [0, 6144, 14336, 32768]
    cu = torch.tensor(bounds, dtype=torch.int32)
    layouts = [build_context_parallel_layout(cu, size, r) for r in range(size)]
    shards = [_query_shard(layout, r, bounds, cu) for r, layout in enumerate(layouts)]
    plans = [shard.plan for shard in shards]
    assert len({plan.contiguous_local_token_count for plan in plans}) > 1

    messages = [
        layout.local_to_global[plan.reverse_send_indices].split(plan.forward_output_split_sizes)
        for plan, layout in zip(plans, layouts)
    ]
    replies = []
    lo = 0
    for rank, shard in enumerate(shards):
        plan = shard.plan
        parts = [message[rank] for message in messages]
        assert tuple(map(len, parts)) == plan.forward_input_split_sizes
        rows = torch.cat(parts)[plan.reverse_receive_indices]
        assert torch.equal(rows, torch.arange(lo, shard.end))
        assert len(rows) == plan.contiguous_local_token_count
        assert shard.start == max(x for x in bounds if x <= lo)
        expected = [x for x in bounds if shard.start <= x < shard.end] + [shard.end]
        assert shard.cu_seqlens.tolist() == [x - shard.start for x in expected]
        # Probe the causal tail and document origins after trimming the KV slice.
        probes = rows[-7:].int()
        origins = cu[torch.searchsorted(cu, probes, right=True) - 1]
        positions = probes - origins
        blocks = torch.zeros(len(probes), 1, dtype=torch.int32)
        indices = _token_indices(blocks, positions, shard.end - shard.start)
        assert torch.equal(indices[:, 0], origins - shard.start)
        assert torch.equal((indices[:, 4:] >= 0).sum(1), (positions + 1) % 4)
        assert (indices <= probes[:, None] - shard.start).all()
        replies.append(rows[plan.forward_send_indices].split(plan.forward_input_split_sizes))
        lo = shard.end
    assert lo == bounds[-1]
    for rank, (plan, layout) in enumerate(zip(plans, layouts)):
        tokens = torch.empty_like(layout.local_to_global)
        tokens[plan.forward_receive_positions] = torch.cat([reply[rank] for reply in replies])
        assert torch.equal(tokens, layout.local_to_global)
