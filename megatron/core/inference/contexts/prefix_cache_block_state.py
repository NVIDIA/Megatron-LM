# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import heapq
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from megatron.core.inference.config import PrefixCachingEvictionPolicy

# Prompt log-probs are cached only for requests asking for at most this many
# alternatives. A cached row takes `(1 + 2 * top_n) * 4` bytes, so a 256-token
# block stays below 1 MiB.
MAX_CACHED_PROMPT_TOP_N_LOGPROBS = 100

# Largest LRU sort key: find_lru_evictable orders leaves by timestamp * pool_size + block_id.
_MAX_LRU_TIMESTAMP = 2**62

# Debug only: when set, every evictable-count query is checked against a full scan of the pool.
_VERIFY_EVICTABLE_COUNT_ENV = "MEGATRON_PREFIX_CACHE_VERIFY_EVICTABLE_COUNT"


class PromptLogprobsBlock:
    """Prompt log-probs cached on one KV block, indexed by source token position.

    Slot `i` holds the scores computed at the block's token `i`, i.e. the
    distribution over the token that follows it. The final slot scores the
    first token of the next block, which this block's hash does not cover, so
    that token is recorded in `next_token_id`.

    Args:
        block_size (int): Tokens per KV block.
        top_n (int): Number of top alternatives stored per slot.
    """

    __slots__ = (
        "top_n",
        "log_probs",
        "top_n_log_probs",
        "top_n_token_ids",
        "valid",
        "next_token_id",
    )

    def __init__(self, block_size: int, top_n: int) -> None:
        self.top_n = top_n
        self.log_probs = np.zeros((block_size,), dtype=np.float32)
        self.top_n_log_probs = np.zeros((block_size, top_n), dtype=np.float32)
        self.top_n_token_ids = np.zeros((block_size, top_n), dtype=np.int64)
        self.valid = np.zeros((block_size,), dtype=np.bool_)
        self.next_token_id = -1


class PrefixCacheBlockState:
    """Per-block CPU shadow state for prefix caching.

    Owns the per-block bookkeeping (hashes, ref counts, MTP successor tokens, cached prompt
    log-probs, LRU timestamps and the LRU parent chain) and exposes mutation primitives that
    return the hashes a caller must forward to `PrefixCacheRegistry`. The state class itself is
    registry-free so that the registry boundary stays the only seam between in-process and
    remote prefix-cache deployments.

    The evictable count (blocks with `ref_count == 0` and a registered hash) is maintained
    incrementally by every primitive that changes a ref count or a hash, so querying it is O(1).
    `block_ref_counts` and `block_hashes` must therefore only be mutated through this class's
    methods. Setting `verify_evictable_count` (or the
    `MEGATRON_PREFIX_CACHE_VERIFY_EVICTABLE_COUNT=1` environment variable) checks every query
    against a full scan of the pool.
    """

    # Debug-only consistency check of the incremental evictable count (see class docstring).
    verify_evictable_count: bool = os.environ.get(_VERIFY_EVICTABLE_COUNT_ENV, "0") == "1"

    def __init__(self, pool_size: int, eviction_policy: PrefixCachingEvictionPolicy):
        self.pool_size = pool_size
        self.eviction_policy = eviction_policy

        # `-1` = uncomputed; positive = registered hash.
        self.block_hashes = torch.full((pool_size,), -1, dtype=torch.int64, device='cpu')

        # `0` = cached/evictable; `>0` = actively held.
        self.block_ref_counts = torch.zeros((pool_size,), dtype=torch.int32, device='cpu')

        # Number of blocks with `ref_count == 0` and a registered hash, kept in step with
        # `block_ref_counts` / `block_hashes` by every mutation primitive below.
        self._evictable_count = 0

        # Token the block's FINAL MTP draft slot was computed against, or -1 when that slot
        # holds no draft KV. A block's last draft entry pairs its last hidden with the first
        # token of the NEXT block, so it is reusable only by a consumer whose next token
        # matches; the hash alone does not determine it. -1 is the safe default: only the
        # prefill path that knows the producer's next token records one, so blocks
        # registered by any other route (a disaggregated import, say) stay uninheritable.
        self.block_mtp_next_token = torch.full((pool_size,), -1, dtype=torch.int64, device='cpu')

        # Per-block prompt log-probs, reused by requests that match the block.
        self.block_prompt_logprobs: Dict[int, PromptLogprobsBlock] = {}

        # LRU only; REF_ZERO evicts immediately on `ref_count == 0`.
        if eviction_policy == PrefixCachingEvictionPolicy.LRU:
            self.block_timestamps = torch.zeros((pool_size,), dtype=torch.int64, device='cpu')

            # Persisted prefix-chain bookkeeping for LRU eviction, maintained
            # incrementally on register/deregister. Block hashes are parent-chained:
            # a cached block that is another cached block's parent must not be
            # evicted before its child (see `find_lru_evictable`).
            #
            # block_parent_id[b] = block id of b's parent in the prefix chain, or
            #   -1 when b is a root block or its parent is not registered.
            self.block_parent_id = torch.full((pool_size,), -1, dtype=torch.int64, device='cpu')
            # block_child_count[b] = number of currently-registered children of b.
            # For a cached block all of its children are cached too, so this equals
            # its cached-child count and b is an evictable leaf exactly when it hits 0.
            self.block_child_count = torch.zeros((pool_size,), dtype=torch.int64, device='cpu')
        else:
            self.block_timestamps = None
            self.block_parent_id = None
            self.block_child_count = None

    @property
    def is_lru(self) -> bool:
        """True when the eviction policy is LRU (`block_timestamps` is allocated)."""
        return self.eviction_policy == PrefixCachingEvictionPolicy.LRU

    def _count_evictable(self, block_ids: Tensor) -> int:
        """Number of evictable blocks among `block_ids`, which must be distinct."""
        if block_ids.numel() == 0:
            return 0
        evictable = (self.block_ref_counts[block_ids] == 0) & (self.block_hashes[block_ids] != -1)
        return int(evictable.sum())

    def reset(self) -> None:
        """Reset all per-block state. Caller is responsible for clearing the registry."""
        self.block_hashes.fill_(-1)
        self.block_ref_counts.fill_(0)
        self._evictable_count = 0
        self.block_mtp_next_token.fill_(-1)
        self.block_prompt_logprobs.clear()
        if self.block_timestamps is not None:
            self.block_timestamps.zero_()
            self.block_parent_id.fill_(-1)
            self.block_child_count.zero_()

    # =========================================================================
    # Registration
    # =========================================================================

    def stamp_block_hashes(self, block_ids: List[int], block_hashes: List[int]) -> List[int]:
        """Write `block_hashes` into the per-block shadow tensor.

        Returns:
            Positions into the inputs of the blocks that were newly stamped, in input order.
        """
        if not block_ids:
            return []
        device = self.block_hashes.device
        id_tensor = torch.tensor(block_ids, dtype=torch.int64, device=device)
        hash_tensor = torch.tensor(block_hashes, dtype=torch.int64, device=device)

        # Hash each block holds right now; -1 means it is not registered.
        current_hashes = self.block_hashes[id_tensor]
        # Per-entry: this exact (block, hash) pair is already registered -> skip it.
        already_registered = current_hashes == hash_tensor
        # Per-entry: block is registered, but under some other hash -> illegal.
        conflict_mask = (current_hashes != -1) & ~already_registered
        conflicting = torch.nonzero(conflict_mask, as_tuple=True)[0].tolist()
        assert not conflicting, "block re-registered under a different hash: " + ", ".join(
            f"block {block_ids[i]} holds {int(current_hashes[i])}, given {block_hashes[i]}"
            for i in conflicting
        )

        keep = torch.nonzero(~already_registered, as_tuple=True)[0]
        if keep.numel() == 0:
            return []
        # Every kept block was unregistered, hence not evictable; it becomes evictable
        # if nothing holds it. The same block may appear more than once.
        stamped_ids = torch.unique(id_tensor[keep])
        self.block_hashes[id_tensor[keep]] = hash_tensor[keep]
        self._evictable_count += self._count_evictable(stamped_ids)
        return keep.tolist()

    def record_parent_chain(self, block_ids: List[int], parent_ids: List[int]) -> None:
        """Persist the LRU-eviction parent chain for freshly-registered blocks.

        `parent_ids[k]` is the block id of `block_ids[k]`'s parent (resolved from
        the parent hash by the caller via the registry), or -1 for a root or
        not-yet-registered parent. Bumps each resolved parent's child count so a
        parent only becomes an evictable leaf once its last child is gone. No-op
        unless LRU; see `find_lru_evictable` for how the chain constrains eviction.
        """
        if not self.is_lru or not block_ids:
            return
        id_tensor = torch.tensor(block_ids, dtype=torch.int64, device=self.block_hashes.device)
        parent_id_tensor = torch.tensor(parent_ids, dtype=torch.int64, device=id_tensor.device)
        self.block_parent_id[id_tensor] = parent_id_tensor
        has_parent = parent_id_tensor >= 0
        if has_parent.any():
            self.block_child_count.scatter_add_(
                0,
                parent_id_tensor[has_parent],
                torch.ones(int(has_parent.sum()), dtype=torch.int64),
            )

    # =========================================================================
    # Reference counting
    # =========================================================================

    def update_timestamps(self, block_ids: Tensor, lru_clock: int) -> None:
        """Stamp `block_timestamps[block_ids] = lru_clock`. No-op in REF_ZERO mode."""
        if not self.is_lru or block_ids.numel() == 0:
            return
        self.block_timestamps[block_ids] = lru_clock

    def on_allocate(self, block_ids: Tensor, lru_clock: int) -> None:
        """Initialize ref counts (and timestamps under LRU) for newly-allocated blocks.

        Called by the allocator immediately after popping `block_ids` (distinct) from the
        free pool.
        """
        self._evictable_count -= self._count_evictable(block_ids)
        self.block_ref_counts[block_ids] = 1
        self.update_timestamps(block_ids, lru_clock)

    def retain(self, block_ids: Tensor, lru_clock: int) -> None:
        """Add one reference per occurrence in `block_ids` (and refresh LRU timestamps)."""
        if block_ids.numel() == 0:
            return
        unique_blocks, retain_counts = torch.unique(block_ids, return_counts=True)
        self._evictable_count -= self._count_evictable(unique_blocks)
        self.block_ref_counts[unique_blocks] += retain_counts.to(dtype=self.block_ref_counts.dtype)
        self.update_timestamps(unique_blocks, lru_clock)

    def unretain(self, block_ids: Tensor) -> None:
        """Drop one reference from each distinct block in `block_ids` without releasing it.

        Undoes a `retain` whose owner never materialized (e.g. a failed add): blocks reaching
        zero stay where they are (registered blocks become evictable again), and nothing is
        deregistered or returned to the free pool.
        """
        if block_ids.numel() == 0:
            return
        unique_blocks = torch.unique(block_ids)
        self.block_ref_counts[unique_blocks] -= 1
        self._evictable_count += self._count_evictable(unique_blocks)

    def _scan_evictable_block_count(self) -> int:
        """Full-pool scan of the evictable count; the reference for the incremental count."""
        cached_mask = (self.block_ref_counts == 0) & (self.block_hashes != -1)
        return int(cached_mask.sum())

    def get_evictable_block_count(self) -> int:
        """Count of blocks that are cached (`ref_count == 0`) and have a registered hash."""
        if self.verify_evictable_count:
            scanned = self._scan_evictable_block_count()
            assert self._evictable_count == scanned, (
                f"incremental evictable count {self._evictable_count} != "
                f"full-scan count {scanned}"
            )
        return self._evictable_count

    def extra_blocks_available(self) -> int:
        """How many cached blocks could be made available via eviction.

        Zero under REF_ZERO: in that policy a block whose ref count hits zero is immediately
        deregistered and pushed to the pool; the cached reservoir is always empty by construction.
        Equals the evictable count under LRU.
        """
        if not self.is_lru:
            return 0
        return self.get_evictable_block_count()

    # =========================================================================
    # Eviction / deregistration
    # =========================================================================

    def try_lru_evict_for_pool(self, num_blocks_needed: int) -> Optional[Tuple[Tensor, List[int]]]:
        """Pick + reset the LRU-oldest victims; return them plus their hashes.

        Returns:
            - `None` under REF_ZERO (no cached reservoir to evict from).
            - `None` under LRU when fewer than `num_blocks_needed` evictable blocks exist.
            - `(victims, hashes)` on success: `victims` is a tensor of exactly
              `num_blocks_needed` block IDs, `hashes` is the list of hashes
              the caller must drop from the registry. The caller (the allocator) is
              also responsible for pushing `victims` onto the free pool.
        """
        if not self.is_lru:
            return None
        victims = self.find_lru_evictable(num_blocks_needed)
        if victims is None:
            return None
        hashes = self.deregister_blocks(victims)
        return victims, hashes

    def find_lru_evictable(self, num_blocks_needed: int) -> Optional[Tensor]:
        """Return exactly `num_blocks_needed` evictable block IDs, or `None`.

        Least-recently-used first, but never a parent before its children. Block
        hashes are parent-chained and prefix matching relies on the invariant that
        a cached child always has all of its ancestors cached too; a naive
        oldest-first eviction breaks it (with chunked prefill an ancestor chunk can
        be allocated first, hence older, yet outlive a younger descendant). We peel
        the cached forest from its leaves inward: only a leaf (a cached block with
        no cached children) is evictable, and among evictable leaves we take the
        one with the oldest (own timestamp, block id); evicting a leaf can turn its
        parent into a leaf, which then competes by its own key. Keying each block
        by its own recency (and reconsidering a parent only once its children are
        gone) is what makes this the optimal LRU generalization.

        Cost. Once the pool is full this runs on almost every allocation, so it
        must not cost O(cached blocks) in Python. The peel pops exactly
        `num_blocks_needed` blocks, so at most that many of the initial leaves
        can be popped, and the ones that are form a prefix of the leaves in key
        order. The k oldest initial leaves are therefore selected with tensor ops
        over the pool, and the peel merges that sorted list with a small heap of
        parents unlocked along the way. The result is identical to a single heap
        over every leaf; only the work done per call changes.

        `None` if fewer than `num_blocks_needed` evictable blocks exist. Callers
        must push the returned blocks back onto the free pool via the allocator
        after `deregister_blocks` clears their state.
        """
        assert self.is_lru, "find_lru_evictable requires LRU eviction policy"
        num_cached = self.get_evictable_block_count()
        if num_cached < num_blocks_needed:
            return None
        if num_blocks_needed <= 0:
            return torch.empty(0, dtype=torch.int64)
        cached_mask = (self.block_ref_counts == 0) & (self.block_hashes != -1)

        # Initial leaves: cached blocks without registered children. For a cached
        # block all of its children are cached too, so this is its cached-child count.
        leaf_ids = torch.nonzero(cached_mask & (self.block_child_count == 0), as_tuple=True)[0]
        leaf_ts = self.block_timestamps[leaf_ids]
        num_leaf_candidates = min(num_blocks_needed, leaf_ids.numel())
        if leaf_ids.numel() > 0 and int(leaf_ts.max()) < _MAX_LRU_TIMESTAMP // self.pool_size:
            # One int64 key per leaf, ordered like (timestamp, block id); block ids
            # are unique, so the order is total and the selection deterministic.
            keys = leaf_ts * self.pool_size + leaf_ids
            order = torch.topk(keys, num_leaf_candidates, largest=False, sorted=True).indices
        else:
            # Key would overflow (never with a step clock): order (timestamp, block
            # id) with a stable sort; nonzero() returns ids in ascending order.
            order = torch.sort(leaf_ts, stable=True).indices[:num_leaf_candidates]
        leaves = list(zip(leaf_ts[order].tolist(), leaf_ids[order].tolist()))

        # Zero-copy views for O(1) per-block lookups while peeling; `.item` returns a Python
        # scalar without creating a numpy one.
        cached_at = cached_mask.numpy().item
        parent_at = self.block_parent_id.numpy().item
        child_count_at = self.block_child_count.numpy().item
        timestamp_at = self.block_timestamps.numpy().item
        heappush, heappop = heapq.heappush, heapq.heappop

        # Parents become evictable leaves once their last cached child is popped.
        # A parent that is not cached (root, or still in use) is simply skipped.
        unlocked: List[Tuple[int, int]] = []
        remaining_children: Dict[int, int] = {}
        evicted: List[int] = []
        num_leaves = len(leaves)
        next_leaf = 0
        while len(evicted) < num_blocks_needed:
            if next_leaf < num_leaves and (not unlocked or leaves[next_leaf] < unlocked[0]):
                block_id = leaves[next_leaf][1]
                next_leaf += 1
            elif unlocked:
                block_id = heappop(unlocked)[1]
            else:
                break
            evicted.append(block_id)
            parent = parent_at(block_id)
            if parent >= 0 and cached_at(parent):
                count = remaining_children.get(parent)
                count = (child_count_at(parent) if count is None else count) - 1
                remaining_children[parent] = count
                if count == 0:
                    heappush(unlocked, (timestamp_at(parent), parent))

        # A forest is always fully peelable, so the peel always exposes enough
        # leaves to collect num_blocks_needed (guaranteed by the num_cached check
        # above). Falling short means the parent graph is cyclic -- only possible
        # under a block-hash collision, which we treat as a bug.
        assert len(evicted) == num_blocks_needed, (
            f"leaf peel evicted {len(evicted)} of {num_blocks_needed} "
            f"requested from {num_cached} cached blocks; parent graph is not a "
            f"forest (likely a block-hash collision)"
        )
        return torch.tensor(evicted, dtype=torch.int64)

    def deregister_blocks(self, block_ids: Tensor) -> List[int]:
        """Reset per-block state for `block_ids`; return their hashes.

        Does NOT touch the host hash registry and does NOT push the blocks
        back to the free pool -- both are the caller's responsibility.

        Used by both the LRU eviction path and the REF_ZERO release path.
        """
        if block_ids.numel() == 0:
            return []
        block_ids_i64 = block_ids.to(torch.int64)
        hashes = self.block_hashes[block_ids_i64].tolist()
        # Callers pass distinct ids (the parent child-count update below relies on it too).
        self._evictable_count -= self._count_evictable(block_ids_i64)

        if self.block_timestamps is not None:
            # Drop these blocks from their parents' child counts before clearing
            # their own bookkeeping, so a parent becomes an evictable leaf once its
            # last child is deregistered (see `find_lru_evictable`).
            parent_ids = self.block_parent_id[block_ids_i64]
            has_parent = parent_ids >= 0
            if has_parent.any():
                self.block_child_count.scatter_add_(
                    0,
                    parent_ids[has_parent],
                    torch.full((int(has_parent.sum()),), -1, dtype=torch.int64),
                )
            self.block_parent_id[block_ids] = -1
            self.block_child_count[block_ids] = 0
            self.block_timestamps[block_ids] = 0

        # Reset per-block state (batched tensor ops).
        self.block_hashes[block_ids] = -1
        self.block_ref_counts[block_ids] = 0
        self.block_mtp_next_token[block_ids] = -1
        if self.block_prompt_logprobs:
            for bid in block_ids.tolist():
                self.block_prompt_logprobs.pop(bid, None)

        return hashes

    def on_release_compute_pool_returns(self, blocks: Tensor) -> Tuple[Tensor, List[int]]:
        """Drop one reference per occurrence; return `(blocks_for_pool, hashes_to_drop)`.

        Duplicate ids (a shared block released by several finishing owners in one batch)
        each drop one reference, but a block reaching zero is returned at most once.

        Policy-specific:

        - REF_ZERO: every block whose ref count reaches zero is reset; both its block ID
          and its hash are returned for the caller to push to the pool and drop
          from the registry, respectively.
        - LRU: only unregistered (`hash == -1`) zero-ref blocks are returned for
          the pool; their hashes are empty (already -1). Blocks with a registered
          hash stay cached for later reuse and are evicted on demand.

        The allocator pushes `blocks_for_pool` onto the block bag
        and forwards `hashes_to_drop` to the registry.
        """
        if blocks.numel() == 0:
            return blocks, []

        unique_blocks, release_counts = torch.unique(blocks, return_counts=True)
        remaining_ref_counts = self.block_ref_counts[unique_blocks] - release_counts.to(
            dtype=self.block_ref_counts.dtype
        )
        assert torch.all(
            remaining_ref_counts >= 0
        ), "released more KV block references than the allocator owns"
        self.block_ref_counts[unique_blocks] = remaining_ref_counts
        # Every released block held a reference, so none was evictable before.
        zero_mask = remaining_ref_counts == 0
        registered_mask = self.block_hashes[unique_blocks] != -1
        self._evictable_count += int((zero_mask & registered_mask).sum())

        if self.eviction_policy == PrefixCachingEvictionPolicy.REF_ZERO:
            if not zero_mask.any():
                return blocks[:0], []  # empty slice, preserves dtype/device
            zero_blocks = unique_blocks[zero_mask]
            hashes = self.deregister_blocks(zero_blocks)
            return zero_blocks, hashes

        # LRU: return only unregistered (no-hash) zero-ref blocks; cached blocks remain
        # in the pool's eviction-eligible reservoir until `find_lru_evictable` claims them.
        unreg_mask = zero_mask & ~registered_mask
        if not unreg_mask.any():
            return blocks[:0], []
        return unique_blocks[unreg_mask], []
