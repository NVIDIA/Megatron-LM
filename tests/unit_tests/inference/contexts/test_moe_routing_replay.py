# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Token-range reconstruction from MoE routing-replay block storage."""

import numpy as np
import pytest

from megatron.core.inference.contexts.moe_routing_replay import MoERoutingReplayCache

BLOCK_SIZE = 4
LAYERS, TOPK = 3, 2


def _routing(num_tokens: int, start: int = 0) -> np.ndarray:
    """Distinct rows: row ``i`` holds position ``start + i`` in every entry."""
    positions = np.arange(start, start + num_tokens, dtype=np.int32)
    return np.broadcast_to(positions[:, None, None], (num_tokens, LAYERS, TOPK)).copy()


def _record(cache: MoERoutingReplayCache, block_ids: list[int], start: int, end: int) -> None:
    """Record positions ``[start, end)`` as an engine's forward steps would."""
    positions = np.arange(start, end)
    cache.scatter_routing_to_blocks(
        _routing(end - start, start),
        np.asarray([block_ids[p // BLOCK_SIZE] for p in positions]),
        positions % BLOCK_SIZE,
    )


@pytest.mark.parametrize("prompt_len", [8, 6, 1])  # Block-aligned, mid-block, single token.
@pytest.mark.parametrize("generated", [1, 2, 7])
def test_prefill_and_decode_ranges_join_into_the_aggregated_routing(prompt_len, generated):
    total_rows = prompt_len + generated - 1
    block_ids = list(range(10, 10 + (prompt_len + generated) // BLOCK_SIZE + 1))

    aggregated = MoERoutingReplayCache(BLOCK_SIZE, dummy_block_idx=-1)
    _record(aggregated, block_ids, 0, total_rows)
    expected = aggregated.reconstruct_routing_from_blocks(block_ids, total_rows)

    prefill = MoERoutingReplayCache(BLOCK_SIZE, dummy_block_idx=-1)
    _record(prefill, block_ids, 0, prompt_len)
    # A decode engine imports the prompt's KV without its routing: it records only from the
    # prompt's end, into the prompt's last (possibly partial) block and the blocks after it.
    decode = MoERoutingReplayCache(BLOCK_SIZE, dummy_block_idx=-1)
    _record(decode, block_ids, prompt_len, total_rows)

    prompt_rows = prefill.reconstruct_routing_from_blocks(block_ids, prompt_len)
    assert prompt_rows.shape == (prompt_len, LAYERS, TOPK)
    if generated == 1:
        # The prefill engine's token finishes the request; decode routes nothing.
        assert decode.reconstruct_routing_from_blocks(block_ids, total_rows, prompt_len) is None
        joined = prompt_rows
    else:
        decode_rows = decode.reconstruct_routing_from_blocks(
            block_ids, total_rows, start_token=prompt_len
        )
        assert decode_rows.shape == (generated - 1, LAYERS, TOPK)
        joined = np.concatenate([prompt_rows, decode_rows])
    np.testing.assert_array_equal(joined, expected)
    np.testing.assert_array_equal(joined[:, 0, 0], np.arange(total_rows))


def test_range_with_a_missing_block_reconstructs_nothing():
    cache = MoERoutingReplayCache(BLOCK_SIZE, dummy_block_idx=-1)
    _record(cache, [10, 11, 12], 4, 8)  # Block 12 never ran forward.
    assert cache.reconstruct_routing_from_blocks([10, 11, 12], 10, start_token=4) is None
    # Blocks before the range are never read, so a missing one there does not matter.
    np.testing.assert_array_equal(
        cache.reconstruct_routing_from_blocks([10, 11, 12], 8, start_token=5)[:, 0, 0], [5, 6, 7]
    )
