# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

from typing import Dict, List, Optional

import numpy as np


class MoERoutingReplayCache:
    """Per-block storage for MoE routing replay.

    Records the expert choices made during forward passes so a finished request's full routing
    history may be reconstructed for downstream customers, if so desired.
    The storage is host-only: a Python `dict` keyed by block ID, with ndarray values shaped
    `[block_size_tokens, num_layers, topk]`.

    The class owns only the dict-keyed storage and has no reference to the inference context.
    `scatter_routing_to_blocks` (write) and `reconstruct_routing_from_blocks` (read) are the bulk
    operations; both take the per-step values they need (token-to-block mappings, block IDs)
    as explicit arguments rather than reading them off a stored context.

    Owned by `KVBlockAllocator` as `allocator.routing_replay`.
    """

    def __init__(self, block_size_tokens: int, dummy_block_idx: int):
        self.block_size_tokens = block_size_tokens
        self.dummy_block_idx = dummy_block_idx
        self.block_routing: Dict[int, np.ndarray] = {}

    def has_data(self) -> bool:
        """Return True when at least one block has stored routing data."""
        return bool(self.block_routing)

    def reset(self) -> None:
        """Clear all stored routing data."""
        self.block_routing.clear()

    # =========================================================================
    # Re-allocation cleanup
    # =========================================================================

    def clear_for_reallocated(self, block_ids: List[int]) -> None:
        """Drop routing data for blocks that were just popped from the free pool."""
        if not self.block_routing:
            return
        for bid in block_ids:
            self.block_routing.pop(bid, None)

    # =========================================================================
    # Bulk store / reconstruct
    # =========================================================================

    def scatter_routing_to_blocks(
        self, flat_routing: np.ndarray, block_ids: np.ndarray, positions: np.ndarray
    ) -> None:
        """Scatter flat routing indices into per-block storage.

        Matched prefix-cache blocks already contain routing from the original request and are
        absent from this forward's token layout.

        Args:
            flat_routing: ndarray of shape `[active_token_count, num_layers, topk]`
                aligned with the supplied token layout.
            block_ids: KV-block ID for each routing row.
            positions: Position within the KV block for each routing row.
        """
        token_count = flat_routing.shape[0]
        if token_count == 0:
            return

        assert block_ids.shape == (
            token_count,
        ), f"Routing block IDs shape {block_ids.shape} != ({token_count},)"
        assert positions.shape == (
            token_count,
        ), f"Routing positions shape {positions.shape} != ({token_count},)"

        dummy = self.dummy_block_idx

        # Group tokens by block_id using sort for efficient scatter.
        unique_blocks, inverse, counts = np.unique(
            block_ids, return_inverse=True, return_counts=True
        )
        sorted_indices = np.argsort(inverse, kind='stable')
        sorted_positions = positions[sorted_indices]
        sorted_routing = flat_routing[sorted_indices]

        offset = 0
        for bid, count in zip(unique_blocks, counts):
            bid = int(bid)
            count = int(count)
            if bid == dummy:
                offset += count
                continue
            block_pos = sorted_positions[offset : offset + count]
            block_rout = sorted_routing[offset : offset + count]
            self.store_block_routing(bid, block_pos, block_rout)
            offset += count

    def reconstruct_routing_from_blocks(
        self, block_ids: List[int], total_routing_tokens: int, start_token: int = 0
    ) -> Optional[np.ndarray]:
        """Reconstruct routing indices for token positions `[start_token, total_routing_tokens)`.

        Positions are absolute within the request's sequence, so `block_ids[i]` holds
        positions `[i * block_size, (i + 1) * block_size)`. Blocks wholly before
        `start_token` are not read and may hold no routing: a disaggregated decode engine
        imports its prompt blocks without running them forward, so it records rows only from
        the prompt's end, which may fall in the middle of the prompt's last block.

        Args:
            block_ids: Ordered list of block IDs for the request.
            total_routing_tokens: End (exclusive) of the token range to reconstruct.
            start_token: Start of the token range to reconstruct.

        Returns:
            ndarray of shape `[total_routing_tokens - start_token, num_layers, topk]`, or
            `None` when a block in the range holds no routing or the range is empty.
        """
        assert start_token >= 0, f"Routing start token {start_token} is negative"
        block_size = self.block_size_tokens
        routing_parts = []
        tokens_collected = 0
        wanted = total_routing_tokens - start_token

        # Speculative preparation can add a trailing block the result does not need.
        for block_idx in range(start_token // block_size, len(block_ids)):
            if tokens_collected >= wanted:
                break
            routing = self.get_block_routing(block_ids[block_idx])
            if routing is None:
                return None  # Missing routing data for this block.
            # Only the block holding start_token starts mid-block.
            first = start_token - block_idx * block_size if tokens_collected == 0 else 0
            take = min(block_size - first, wanted - tokens_collected)
            routing_parts.append(routing[first : first + take])
            tokens_collected += take

        if not routing_parts or tokens_collected != wanted:
            return None

        return np.concatenate(routing_parts, axis=0)

    # =========================================================================
    # Per-block primitives
    # =========================================================================

    def store_block_routing(
        self, block_id: int, positions: np.ndarray, routing: np.ndarray
    ) -> None:
        """Store routing indices for specific token positions in a block.

        Args:
            block_id: The block ID.
            positions: ndarray of token positions within the block (1D, int).
            routing: ndarray of routing data `[num_positions, num_layers, topk]`.
        """
        if block_id not in self.block_routing:
            self.block_routing[block_id] = np.zeros(
                (self.block_size_tokens, routing.shape[-2], routing.shape[-1]), dtype=routing.dtype
            )
        self.block_routing[block_id][positions] = routing

    def get_block_routing(self, block_id: int) -> Optional[np.ndarray]:
        """Get routing indices for a block.

        Args:
            block_id: The block ID.

        Returns:
            ndarray `[block_size_tokens, num_layers, topk]` or `None` if not stored.
        """
        return self.block_routing.get(block_id)
