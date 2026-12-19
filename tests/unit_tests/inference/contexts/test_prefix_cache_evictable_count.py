# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The incremental evictable-block count must always equal a full scan of the pool."""

import random
from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference.config import PrefixCachingEvictionPolicy
from megatron.core.inference.contexts.kv_block_allocator import KVBlockAllocator
from megatron.core.inference.contexts.prefix_cache_block_state import PrefixCacheBlockState
from megatron.core.inference.contexts.prefix_cache_registry import PrefixCacheRegistry

POLICIES = [PrefixCachingEvictionPolicy.LRU, PrefixCachingEvictionPolicy.REF_ZERO]


def _allocator(pool_size, policy):
    context = SimpleNamespace(prefix_cache_lru_clock=0, block_size_tokens=4)
    return KVBlockAllocator(
        context,
        pool_size=pool_size,
        paused_limit=1,
        pc_state=PrefixCacheBlockState(pool_size, policy),
        prefix_cache_registry=PrefixCacheRegistry(),
    )


def _assert_count_matches_scan(allocator):
    state = allocator.pc_state
    scanned = int(((state.block_ref_counts == 0) & (state.block_hashes != -1)).sum())
    assert state.get_evictable_block_count() == scanned
    assert allocator.get_evictable_block_count() == scanned
    expected_extra = scanned if state.is_lru else 0
    assert allocator.get_allocatable_count() == allocator.pool_avail + expected_extra


@pytest.fixture(autouse=True)
def _verify_every_query(monkeypatch):
    monkeypatch.setattr(PrefixCacheBlockState, "verify_evictable_count", True)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_incremental_evictable_count_matches_full_scan(policy, seed):
    """Random mix of allocator operations; the count is checked after every one.

    A request is a prefix chain of blocks over a small hash vocabulary, so prompts share
    prefixes, hit cached blocks, and the full pool forces LRU eviction. Covers allocate,
    release, register (including re-registration and batches with repeated blocks), prefix
    hit (retain), failed-add rollback (unretain), pause / resume, explicit eviction, the
    MTP declined-block deregistration, and reset.
    """
    rng = random.Random(seed)
    allocator = _allocator(pool_size=32, policy=policy)
    state = allocator.pc_state
    chains = {}  # request id -> list of block hashes for its blocks (None = unregistered)
    blocks = {}  # request id -> list of held block ids
    paused = set()
    next_request = 0
    counts = dict.fromkeys(
        ("add", "hit", "register", "release", "rollback", "pause", "resume", "evict"), 0
    )
    counts.update(declined=0, reset=0)

    def chain_hashes(prefix_id, length):
        # Hash of block i depends on the prefix id and i, so equal prefixes share hashes.
        return [prefix_id * 1000 + i + 1 for i in range(length)]

    def add_request():
        nonlocal next_request
        length = rng.randint(1, 6)
        hashes = chain_hashes(rng.randint(0, 7), length)
        kv_map = allocator.registry.kv_hash_to_block_id
        matched = []
        for block_hash in hashes:
            if block_hash not in kv_map:
                break
            matched.append(kv_map[block_hash])
        matched_tensor = torch.tensor(matched, dtype=torch.int32)
        state.retain(matched_tensor, allocator.context.prefix_cache_lru_clock)
        needed = length - len(matched)
        new_blocks = allocator.allocate_memory_blocks(needed) if needed else torch.empty(0)
        if new_blocks is None:
            # Failed add: undo the pin exactly like DynamicInferenceContext.add_request.
            state.unretain(matched_tensor)
            counts["rollback"] += 1
            return
        counts["hit" if matched else "add"] += 1
        request_id = next_request
        next_request += 1
        blocks[request_id] = matched + new_blocks.tolist()
        chains[request_id] = hashes[: len(matched)] + [None] * needed
        pending_hashes[request_id] = hashes

    def register_request(request_id):
        hashes = pending_hashes[request_id]
        held = blocks[request_id]
        # Like the engine's pending-hash dedup, a hash lives on one block only: stop at the
        # first hash another block already carries (this request then keeps its private copy).
        kv_map = allocator.registry.kv_hash_to_block_id
        limit = 0
        while limit < len(held) and kv_map.get(hashes[limit], held[limit]) == held[limit]:
            limit += 1
        if limit == 0:
            return
        # Register a random prefix of the blocks; already registered ones (matched blocks,
        # earlier registrations) are re-offered, which registration skips.
        upto = rng.randint(1, limit)
        block_hashes = hashes[:upto]
        allocator.register_kv_block_hashes(held[:upto], block_hashes, [0] + block_hashes[:-1])
        for i in range(upto):
            chains[request_id][i] = hashes[i]
        counts["register"] += 1

    def release_request(request_id):
        held = blocks.pop(request_id)
        chains.pop(request_id)
        pending_hashes.pop(request_id)
        paused.discard(request_id)
        allocator.release_memory_blocks(torch.tensor(held, dtype=torch.int32))
        counts["release"] += 1

    pending_hashes = {}
    for _ in range(3000):
        allocator.context.prefix_cache_lru_clock += 1
        op = rng.random()
        live = sorted(blocks)
        active = [r for r in live if r not in paused]
        if op < 0.35 or not live:
            add_request()
        elif op < 0.55:
            register_request(rng.choice(live))
        elif op < 0.80:
            release_request(rng.choice(live))
        elif op < 0.85 and active:
            paused.add(rng.choice(active))  # pause keeps the request's blocks
            counts["pause"] += 1
        elif op < 0.90 and paused:
            # Resume: the request needs one more block to continue decoding.
            request_id = rng.choice(sorted(paused))
            new_block = allocator.allocate_memory_blocks(1)
            if new_block is not None:
                paused.discard(request_id)
                blocks[request_id].append(int(new_block[0]))
                chains[request_id].append(None)
                pending_hashes[request_id].append(rng.randint(10**6, 10**7))
                counts["resume"] += 1
        elif op < 0.95:
            if allocator.evict_lru_blocks(rng.randint(1, 4)):
                counts["evict"] += 1
        elif op < 0.995 and state.is_lru:
            # MTP declined-block path: evict one cached childless leaf directly.
            leaves = torch.nonzero(
                (state.block_ref_counts == 0)
                & (state.block_hashes != -1)
                & (state.block_child_count == 0),
                as_tuple=True,
            )[0]
            if leaves.numel():
                victim = leaves[rng.randrange(leaves.numel())].reshape(1).to(torch.int32)
                hashes = state.deregister_blocks(victim)
                allocator._push_to_pool(victim)
                allocator._notify_deregistered(victim, hashes)
                counts["declined"] += 1
        else:
            allocator.reset()
            blocks.clear()
            chains.clear()
            pending_hashes.clear()
            paused.clear()
            counts["reset"] += 1
        _assert_count_matches_scan(allocator)

    # The workload must exercise every transition.
    for name in ("add", "hit", "register", "release", "rollback", "pause", "resume", "reset"):
        assert counts[name] > 0, counts
    if state.is_lru:
        assert counts["evict"] > 0 and counts["declined"] > 0, counts


@pytest.mark.parametrize("policy", POLICIES)
def test_unretain_restores_evictability(policy):
    """Rolling back a pin on a cached block makes it evictable again, and nothing else moves."""
    allocator = _allocator(pool_size=8, policy=policy)
    state = allocator.pc_state
    block_ids = allocator.allocate_memory_blocks(2)
    allocator.register_kv_block_hashes(block_ids.tolist(), [11, 12], [0, 11])
    if policy == PrefixCachingEvictionPolicy.LRU:
        allocator.release_memory_blocks(block_ids)
        assert state.get_evictable_block_count() == 2
        state.retain(block_ids, 1)
        assert state.get_evictable_block_count() == 0
        pool_avail = allocator.pool_avail
        state.unretain(block_ids)
        assert state.get_evictable_block_count() == 2
        assert allocator.pool_avail == pool_avail
        assert allocator.registry.kv_hash_to_block_id == {
            11: int(block_ids[0]),
            12: int(block_ids[1]),
        }
    else:
        state.retain(block_ids, 1)  # ref 2
        state.unretain(block_ids)  # ref 1: still held, never evictable
        assert state.get_evictable_block_count() == 0
        assert torch.all(state.block_ref_counts[block_ids.long()] == 1)


def test_verification_catches_out_of_band_mutation():
    """A raw tensor write that bypasses the primitives is caught by the debug check."""
    allocator = _allocator(pool_size=8, policy=PrefixCachingEvictionPolicy.LRU)
    block_ids = allocator.allocate_memory_blocks(1)
    allocator.register_kv_block_hashes(block_ids.tolist(), [5], [0])
    allocator.pc_state.block_ref_counts[block_ids.long()] = 0
    with pytest.raises(AssertionError, match="evictable count"):
        allocator.get_evictable_block_count()


def test_registering_unheld_blocks_counts_them():
    """Registering a block nobody holds (ref_count == 0) makes it evictable at once;
    re-registering it under the same hash changes nothing."""
    state = PrefixCacheBlockState(8, PrefixCachingEvictionPolicy.LRU)
    state.verify_evictable_count = True
    assert state.stamp_block_hashes([1, 2], [21, 22]) == [0, 1]
    assert state.get_evictable_block_count() == 2
    assert state.stamp_block_hashes([1, 2, 3], [21, 22, 23]) == [2]
    assert state.get_evictable_block_count() == 3
    state.on_allocate(torch.tensor([3], dtype=torch.int32), 1)  # a held block is not evictable
    assert state.get_evictable_block_count() == 2
    state.reset()
    assert state.get_evictable_block_count() == 0
