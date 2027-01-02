# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

import asyncio
import gc
from collections import deque
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from megatron.core.inference.config import (
    AsyncScheduleMode,
    InferenceConfig,
    PrefixCachingEvictionPolicy,
)
from megatron.core.inference.contexts.attention_context.mamba_metadata import (
    PrefixCachedMambaMetadata,
)
from megatron.core.inference.contexts.dynamic_context import (
    BlockOverflowError,
    DynamicInferenceContext,
)
from megatron.core.inference.contexts.kv_block_allocator import MAX_CACHED_PROMPT_TOP_N_LOGPROBS
from megatron.core.inference.contexts.mamba_slot_allocator import (
    MambaSlotAllocator,
    MambaSlotCapacityError,
)
from megatron.core.inference.contexts.prefix_cache_block_state import PrefixCacheBlockState
from megatron.core.inference.contexts.prefix_cache_registry import PrefixCacheRegistry
from megatron.core.inference.disaggregation.inference_state_handoff import (
    InferenceStateHandoffMixin,
)
from megatron.core.inference.engines.dynamic_engine import DynamicInferenceEngine
from megatron.core.inference.inference_request import (
    DynamicInferenceRequest,
    DynamicInferenceRequestRecord,
    OffloadedRequestPayload,
    RequestPayloadStageResult,
    Status,
    compute_block_hashes_batched,
)
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.inference.engines.ssm_test_helpers import (
    skip_if_sequence_packing_not_available,
)
from tests.unit_tests.inference.engines.test_dynamic_engine import (
    DynamicEngineTestConfig,
    DynamicInferenceEngineTestBase,
    reset_rounder,
)
from tests.unit_tests.test_utilities import Utils


@contextmanager
def _labeled(label):
    """Name the case in any failure inside it, for cases that share one test item."""
    try:
        yield
    except BaseException as error:
        error.add_note(f"case: {label}")
        raise


class PrefixCachingTestBase:

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        model_parallel_cuda_manual_seed(123)

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    def teardown_method(self, method):
        reset_rounder()

    @staticmethod
    def _mamba_config(mamba_chunk_size=128):
        from megatron.core.inference.config import MambaInferenceStateConfig

        return MambaInferenceStateConfig(
            layer_type_list=["*", "M", "*", "M"],
            conv_states_shape=(4, 8),
            ssm_states_shape=(4, 16),
            conv_states_dtype=torch.float32,
            ssm_states_dtype=torch.float32,
            mamba_chunk_size=mamba_chunk_size,
        )

    def _ctx(
        self,
        *,
        buffer_size_gb=0.1,
        block_size_tokens=32,
        max_sequence_length=512,
        rounder=64,
        enable_prefix_caching=True,
        max_tokens=None,
        max_requests=None,
        prefix_caching_eviction_policy=PrefixCachingEvictionPolicy.LRU,
        mamba_config=None,
        prefix_caching_mamba_gb=None,
        batch_invariant_mode=False,
        enable_chunked_prefill=False,
        num_speculative_tokens=0,
        mtp_num_layers=None,
        disaggregation_role=None,
        disaggregation_shards=None,
    ):
        DynamicInferenceContext.ROUNDER = rounder
        DynamicInferenceContext.TOKEN_ROUNDER = rounder
        DynamicInferenceContext.REQUEST_ROUNDER = rounder

        transformer_config = TransformerConfig(
            params_dtype=torch.bfloat16 if batch_invariant_mode else torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            hidden_size=16,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            use_cpu_initialization=True,
            batch_invariant_mode=batch_invariant_mode,
            attention_backend=AttnBackend.flash if batch_invariant_mode else AttnBackend.auto,
            flash_attention_version=4 if batch_invariant_mode else None,
            attention_dropout=0.0 if batch_invariant_mode else 0.1,
            mtp_num_layers=mtp_num_layers,
            mtp_use_repeated_layer=True,
        )
        if batch_invariant_mode:
            max_tokens = 512 if max_tokens is None else max_tokens
            max_requests = 64 if max_requests is None else max_requests
        inference_config = InferenceConfig(
            max_sequence_length=max_sequence_length,
            buffer_size_gb=buffer_size_gb,
            paused_buffer_size_gb=0.2 * buffer_size_gb,
            block_size_tokens=block_size_tokens,
            max_tokens=max_tokens,
            max_requests=max_requests,
            mamba_inference_state_config=mamba_config,
            use_flashinfer_fused_rope=None,
            unified_memory_level=0,
            enable_prefix_caching=enable_prefix_caching,
            enable_chunked_prefill=enable_chunked_prefill,
            prefix_caching_eviction_policy=prefix_caching_eviction_policy,
            prefix_caching_mamba_gb=prefix_caching_mamba_gb,
            num_speculative_tokens=num_speculative_tokens,
            disaggregation_role=disaggregation_role,
            disaggregation_shards=disaggregation_shards,
        )
        return DynamicInferenceContext(
            model_config=transformer_config, inference_config=inference_config
        )

    @staticmethod
    def _req(ctx, prompt_tokens, request_id=1, *, enable_prefix_caching=True, sampling_params=None):
        return DynamicInferenceRequest(
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            sampling_params=(
                sampling_params
                if sampling_params is not None
                else SamplingParams(num_tokens_to_generate=10)
            ),
            block_size_tokens=ctx.block_size_tokens,
            enable_prefix_caching=enable_prefix_caching,
        )

    @staticmethod
    def _prompt(num_tokens, offset=0):
        return torch.arange(offset, offset + num_tokens, device=torch.cuda.current_device())

    @staticmethod
    def _block_ids(ctx, req_idx, n):
        return [ctx.request_to_kv_block_ids[req_idx][i].item() for i in range(n)]

    @staticmethod
    def _fill_pool_with_one_evictable_block(ctx):
        """Exhaust the free pool while leaving exactly one LRU block evictable."""
        alloc = ctx.kv_block_allocator
        drained_block_ids = alloc.allocate_memory_blocks(alloc.pool_avail)
        assert drained_block_ids is not None and drained_block_ids.numel() > 0

        cached_block_id = drained_block_ids[0].item()
        cached_hash = 1
        while cached_hash in alloc.registry.kv_hash_to_block_id:
            cached_hash += 1
        alloc.register_kv_block_hashes([cached_block_id], [cached_hash], parent_hashes=[0])
        alloc.release_memory_blocks(drained_block_ids[:1])

        assert alloc.pool_avail == 0
        assert alloc.get_allocatable_count() == 1
        assert int(alloc.get_evictable_block_count()) == 1
        return cached_block_id, cached_hash

    @staticmethod
    def _mamba_allocate_and_register(ctx, bids):
        """Allocate Mamba cache slots and register hashes for a list of block IDs."""
        msa = ctx.mamba_slot_allocator
        alloc = ctx.kv_block_allocator
        slots = msa.allocate_slots_batch(bids)
        bid_tensor = torch.tensor(
            bids, dtype=torch.int64, device=alloc.pc_state.block_hashes.device
        )
        hashes = alloc.pc_state.block_hashes[bid_tensor].tolist()
        msa.register_block_hashes_batch(bids, hashes)
        return slots


class _StubEngine(DynamicInferenceEngine):

    def __init__(self, context: DynamicInferenceContext, *, enable_chunked_prefill=False):
        self.context = context
        self.controller = SimpleNamespace(terminating_token_ids=Mock(return_value=frozenset()))
        self.enable_chunked_prefill = enable_chunked_prefill
        self.cuda_graph_all_prefills = False
        self._prefix_coordination_waits = 0
        self._loop = asyncio.new_event_loop()
        self.waiting_request_ids: deque = deque()
        self.requests = {}
        self._generation_epoch = None


class TestPrefixCachingCore(PrefixCachingTestBase):

    @pytest.mark.single_rank
    @pytest.mark.internal
    def test_hash_computation(self):
        # determinism and range
        tokens = self._prompt(32)
        h1 = compute_block_hashes_batched(tokens, 32)
        h2 = compute_block_hashes_batched(tokens, 32)
        assert h1 == h2 and len(h1) == 1 and h1[0] >= 1
        assert compute_block_hashes_batched(self._prompt(32, offset=1), 32)[0] != h1[0]

        # parent chaining: 4 blocks of all-zero tokens produce distinct hashes
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        zeros = torch.zeros(bs * 4, device=torch.cuda.current_device(), dtype=torch.long)
        hashes = compute_block_hashes_batched(zeros, bs)
        assert len(hashes) == 4 and len(set(hashes)) == 4

        # edge cases: short, empty, long
        assert compute_block_hashes_batched(self._prompt(bs // 2), bs) == []
        empty = torch.tensor([], device=torch.cuda.current_device(), dtype=torch.long)
        assert compute_block_hashes_batched(empty, bs) == []
        long_h = compute_block_hashes_batched(
            torch.arange(bs * 120, device=torch.cuda.current_device(), dtype=torch.long), bs
        )
        assert len(long_h) == 120 and all(v > 0 for v in long_h)

    @pytest.mark.internal
    def test_hash_collision_resistance(self):
        """Regression tests: old polynomial collision attacks must fail with SHA-256."""
        bs = 32

        # V2 regression: algebraic attack (token[j] += 31, token[j+1] -= 1)
        # This was a zero-delta exploit against the old polynomial hash.
        tokens = self._prompt(bs)
        collision = tokens.clone()
        collision[0] += 31
        collision[1] -= 1
        h_orig = compute_block_hashes_batched(tokens, bs)
        h_coll = compute_block_hashes_batched(collision, bs)
        assert h_orig != h_coll, "V2 algebraic collision: token[j]+=31, token[j+1]-=1"

        # V2 at different positions within the block
        for j in range(bs - 1):
            c = tokens.clone()
            c[j] += 31
            c[j + 1] -= 1
            assert compute_block_hashes_batched(c, bs) != h_orig, f"V2 at position {j}"

        # V2 across multiple blocks: modify one block, verify all downstream hashes change
        tokens_multi = self._prompt(bs * 4)
        h_multi = compute_block_hashes_batched(tokens_multi, bs)
        modified = tokens_multi.clone()
        modified[0] += 31
        modified[1] -= 1
        h_mod = compute_block_hashes_batched(modified, bs)
        assert h_mod[0] != h_multi[0], "modified block hash must differ"
        # Parent chaining: all subsequent blocks must also differ
        for i in range(1, 4):
            assert h_mod[i] != h_multi[i], f"parent chain: block {i} must differ"

        # V2 generalized: arbitrary linear combinations (token[j] += k*31, token[j+1] -= k)
        for k in [1, 2, 5, 100]:
            c = tokens.clone()
            c[0] += k * 31
            c[1] -= k
            assert compute_block_hashes_batched(c, bs) != h_orig, f"V2 generalized k={k}"

    @pytest.mark.internal
    def test_registration_and_discovery(self):
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        alloc = ctx.kv_block_allocator

        # blocks discoverable after add_request
        prompt = self._prompt(bs * 2)
        req = self._req(ctx, prompt)
        ctx.add_request(req)
        b0, b1 = self._block_ids(ctx, 0, 2)
        h0, h1 = req.precomputed_block_hashes
        assert alloc.registry.kv_hash_to_block_id.get(h0) == b0
        assert alloc.registry.kv_hash_to_block_id.get(h1) == b1
        assert (
            alloc.pc_state.block_hashes[b0].item() == h0
            and alloc.pc_state.block_hashes[b1].item() == h1
        )

        # partial block not registered
        ctx2 = self._ctx()
        alloc2 = ctx2.kv_block_allocator
        ctx2.add_request(self._req(ctx2, self._prompt(bs + bs // 2)))
        pb0, pb1 = self._block_ids(ctx2, 0, 2)
        assert alloc2.pc_state.block_hashes[pb0].item() != -1
        assert alloc2.pc_state.block_hashes[pb1].item() == -1

        # decode does not register completed blocks
        ctx3 = self._ctx()
        alloc3 = ctx3.kv_block_allocator
        ctx3.add_request(self._req(ctx3, self._prompt(bs + (bs - 1))))
        db0, db1 = self._block_ids(ctx3, 0, 2)
        assert (
            alloc3.pc_state.block_hashes[db0].item() != -1
            and alloc3.pc_state.block_hashes[db1].item() == -1
        )
        active_mask = torch.ones(1, device=torch.cuda.current_device(), dtype=torch.int32)
        new_tokens = torch.tensor([100], device=torch.cuda.current_device())
        ctx3.update_requests(active_mask, new_tokens)
        assert alloc3.pc_state.block_hashes[db1].item() == -1

        # second request finds registered blocks
        ctx4 = self._ctx()
        alloc4 = ctx4.kv_block_allocator
        p4 = self._prompt(bs * 3)
        ctx4.add_request(self._req(ctx4, p4.clone()))
        req2 = self._req(ctx4, p4.clone(), request_id=2)
        for h in req2.precomputed_block_hashes:
            assert h in alloc4.registry.kv_hash_to_block_id

    @pytest.mark.internal
    def test_block_sharing_patterns(self):
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        alloc = ctx.kv_block_allocator

        # N=10 identical prompts share all blocks
        prompt = self._prompt(bs * 3)
        ctx.add_request(self._req(ctx, prompt.clone()))
        first_blocks = self._block_ids(ctx, 0, 3)
        avail_after_first = alloc.pool_avail
        for i in range(2, 11):
            ctx.add_request(self._req(ctx, prompt.clone(), request_id=i))
        assert alloc.pool_avail == avail_after_first
        for req_idx in range(1, 10):
            assert self._block_ids(ctx, req_idx, 3) == first_blocks
        for bid in first_blocks:
            assert alloc.pc_state.block_ref_counts[bid].item() == 10

        # divergent suffix shares common prefix
        ctx2 = self._ctx()
        alloc2 = ctx2.kv_block_allocator
        p1 = self._prompt(bs * 3)
        ctx2.add_request(self._req(ctx2, p1))
        r1 = self._block_ids(ctx2, 0, 3)
        p2 = p1.clone()
        p2[bs * 2 :] += 1000
        ctx2.add_request(self._req(ctx2, p2, request_id=2))
        r2 = self._block_ids(ctx2, 1, 3)
        assert r2[0] == r1[0] and r2[1] == r1[1] and r2[2] != r1[2]
        assert alloc2.pc_state.block_ref_counts[r1[0]].item() == 2
        assert alloc2.pc_state.block_ref_counts[r1[2]].item() == 1

        # broken chain stops sharing: [X,W,Z] vs [X,Y,Z]
        ctx3 = self._ctx()
        alloc3 = ctx3.kv_block_allocator
        p3a = self._prompt(bs * 3)
        ctx3.add_request(self._req(ctx3, p3a))
        r3a = self._block_ids(ctx3, 0, 3)
        p3b = p3a.clone()
        p3b[bs : bs * 2] += 5000
        ctx3.add_request(self._req(ctx3, p3b, request_id=2))
        r3b = self._block_ids(ctx3, 1, 3)
        assert r3b[0] == r3a[0] and r3b[1] != r3a[1] and r3b[2] != r3a[2]
        assert alloc3.pc_state.block_ref_counts[r3a[0]].item() == 2

    @pytest.mark.internal
    def test_prefill_token_savings(self):
        bs = 32

        # enabled vs disabled – use a non-block-aligned prompt so the second
        # request's effective prefill chunk after prefix skipping is > 1, which
        # avoids the single-token-chunk clamp in _compute_prefix_match.
        tail = 5
        ctx_on = self._ctx()
        prompt = self._prompt(bs * 4 + tail)
        ctx_on.add_request(self._req(ctx_on, prompt.clone()))
        ctx_on.add_request(self._req(ctx_on, prompt.clone(), request_id=2))
        ctx_off = self._ctx(enable_prefix_caching=False)
        ctx_off.add_request(self._req(ctx_off, prompt.clone(), enable_prefix_caching=False))
        ctx_off.add_request(
            self._req(ctx_off, prompt.clone(), request_id=2, enable_prefix_caching=False)
        )
        # With caching: first request prefills all tokens, second skips 4 full blocks.
        assert ctx_on.lifetime_prefill_token_count == (bs * 4 + tail) + tail
        assert ctx_off.lifetime_prefill_token_count == (bs * 4 + tail) * 2

        # partial match reduces proportionally
        ctx2 = self._ctx()
        p2a = self._prompt(bs * 3)
        ctx2.add_request(self._req(ctx2, p2a.clone()))
        p2b = p2a.clone()
        p2b[bs * 2 :] += 1000
        ctx2.add_request(self._req(ctx2, p2b, request_id=2))
        assert ctx2.lifetime_prefill_token_count == bs * 3 + bs

        # full match: duplicates skip all full cached blocks
        tail = 5
        ctx3 = self._ctx()
        alloc3 = ctx3.kv_block_allocator
        p3 = self._prompt(bs * 3 + tail)
        ctx3.add_request(self._req(ctx3, p3.clone()))
        tokens_after = ctx3.active_token_count
        first_blocks = self._block_ids(ctx3, 0, 3)
        for i in range(5):
            ctx3.add_request(self._req(ctx3, p3.clone(), request_id=i + 2))
            assert ctx3.request_query_lengths[i + 1].item() == tail
        assert ctx3.active_token_count - tokens_after == 5 * tail
        for bid in first_blocks:
            assert alloc3.pc_state.block_ref_counts[bid].item() == 6
        assert ctx3.lifetime_prefill_token_count == (bs * 3 + tail) + 5 * tail

        # no match: full prompt added
        ctx4 = self._ctx()
        ctx4.add_request(self._req(ctx4, self._prompt(bs * 2)))
        ctx4.add_request(self._req(ctx4, self._prompt(bs * 2, offset=9000), request_id=2))
        assert ctx4.lifetime_prefill_token_count == bs * 2 + bs * 2

    @pytest.mark.internal
    def test_block_allocation_with_prefix(self):
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        alloc = ctx.kv_block_allocator

        # matched blocks not allocated from pool
        prompt = self._prompt(bs * 4)
        ctx.add_request(self._req(ctx, prompt.clone()))
        first_blocks = self._block_ids(ctx, 0, 4)
        avail = alloc.pool_avail
        ctx.add_request(self._req(ctx, prompt.clone(), request_id=2))
        assert self._block_ids(ctx, 1, 4) == first_blocks and alloc.pool_avail == avail

        # extended prompt allocates only new blocks
        ctx2 = self._ctx()
        alloc2 = ctx2.kv_block_allocator
        p2a = self._prompt(bs * 3)
        ctx2.add_request(self._req(ctx2, p2a))
        avail2 = alloc2.pool_avail
        p2b = torch.cat([p2a, self._prompt(bs * 2, offset=1000)])
        ctx2.add_request(self._req(ctx2, p2b, request_id=2))
        assert alloc2.pool_avail == avail2 - 2

        # check_availability accounts for prefix match
        ctx3 = self._ctx(buffer_size_gb=0.01, rounder=1)
        alloc3 = ctx3.kv_block_allocator
        p3 = self._prompt(ctx3.block_size_tokens * 2)
        ctx3.add_request(self._req(ctx3, p3.clone()))
        while alloc3.pool_avail > 0:
            alloc3.allocate_memory_blocks(1)
        _, _, kv_available = ctx3.check_availability(self._req(ctx3, p3.clone(), request_id=2))
        assert kv_available

    @pytest.mark.internal
    def test_ref_count_lru(self):
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        alloc = ctx.kv_block_allocator
        prompt = self._prompt(bs * 2)

        # decrement preserves cached blocks
        ctx.add_request(self._req(ctx, prompt.clone()))
        ctx.add_request(self._req(ctx, prompt.clone(), request_id=2))
        b0, b1 = self._block_ids(ctx, 0, 2)
        b0_hash = alloc.pc_state.block_hashes[b0].item()
        assert alloc.pc_state.block_ref_counts[b0].item() == 2
        ctx.release_memory_blocks_from_request_indexes(torch.tensor([0]))
        assert (
            alloc.pc_state.block_ref_counts[b0].item() == 1
            and b0_hash in alloc.registry.kv_hash_to_block_id
        )
        ctx.release_memory_blocks_from_request_indexes(torch.tensor([1]))
        assert (
            alloc.pc_state.block_ref_counts[b0].item() == 0
            and b0_hash in alloc.registry.kv_hash_to_block_id
        )

        # cached blocks reused by new request
        ctx2 = self._ctx()
        alloc2 = ctx2.kv_block_allocator
        p2 = self._prompt(bs * 2)
        ctx2.add_request(self._req(ctx2, p2.clone()))
        cb0, cb1 = self._block_ids(ctx2, 0, 2)
        ctx2.release_memory_blocks_from_request_indexes(torch.tensor([0]))
        ctx2.total_request_count = 0
        assert alloc2.pc_state.block_ref_counts[cb0].item() == 0
        ctx2.add_request(self._req(ctx2, p2.clone(), request_id=2))
        assert self._block_ids(ctx2, 0, 2) == [cb0, cb1]
        assert alloc2.pc_state.block_ref_counts[cb0].item() == 1

        # eviction frees oldest cached first
        ctx3 = self._ctx(buffer_size_gb=0.01, rounder=1)
        alloc3 = ctx3.kv_block_allocator
        ctx3.add_request(self._req(ctx3, self._prompt(bs * 2)))
        active_blocks = ctx3.request_to_kv_block_ids[0][:2].clone()
        ctx3.add_request(self._req(ctx3, self._prompt(bs * 2, offset=5000), request_id=2))
        ctx3.release_memory_blocks_from_request_indexes(torch.tensor([1]))
        ctx3.total_request_count = 1
        for i in range(20):
            try:
                ctx3.add_request(
                    self._req(
                        ctx3, self._prompt(bs * 2, offset=(i + 10) * 1000), request_id=i + 100
                    )
                )
            except Exception:
                break
        for bid in active_blocks:
            assert alloc3.pc_state.block_ref_counts[bid.item()].item() == 1

    @pytest.mark.internal
    def test_add_request_full_cache_partial_hit_pins_matched_blocks(self):
        """On a partial prefix hit against a FULL cache, the matched
        blocks must be pinned before allocation so LRU eviction cannot reclaim
        one of them for the new (non-matched) block.

        Scenario (mirrors the descendant-first LRU edge case): a cached chain
        H0/S0 -> H1/S1 (older) plus an unrelated cached root HX/SX (newer) fill
        the pool. An incoming prompt H0 -> H1 -> H2 matches [S0, S1] and needs one
        new block. If S0/S1 are not pinned first, descendant-first LRU evicts the
        older leaf S1 and immediately reuses it, yielding block_table [S0, S1, S1]
        and a dangling H2 -> missing H1 chain. Correct behavior evicts SX and
        yields [S0, S1, SX] with a contiguous H0 -> H1 -> H2 chain.
        """
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        alloc = ctx.kv_block_allocator

        # Cached chain H0/S0 -> H1/S1, seeded with an OLD timestamp.
        ctx.prefix_cache_lru_clock = 1
        req_chain = self._req(ctx, self._prompt(bs * 2))
        ctx.add_request(req_chain)
        s0, s1 = self._block_ids(ctx, 0, 2)
        h0, h1 = req_chain.precomputed_block_hashes[0], req_chain.precomputed_block_hashes[1]

        # Unrelated cached root HX/SX, seeded with a NEWER timestamp, so a naive
        # oldest-first / descendant-first eviction would prefer the chain leaf.
        ctx.prefix_cache_lru_clock = 10
        ctx.add_request(self._req(ctx, self._prompt(bs, offset=9000), request_id=2))
        (sx,) = self._block_ids(ctx, 1, 1)

        # All three slots are distinct and now cached (ref_count drops to 0).
        assert len({s0, s1, sx}) == 3
        ctx.release_memory_blocks_from_request_indexes(torch.tensor([0, 1]))
        ctx.total_request_count = 0
        assert alloc.pc_state.block_ref_counts[s0].item() == 0
        assert alloc.pc_state.block_ref_counts[s1].item() == 0
        assert alloc.pc_state.block_ref_counts[sx].item() == 0
        untouched_block_id = next(iter(set(range(alloc.pool_size - 1)) - {s0, s1, sx}))
        # Publish, as ahead of the forward that wrote these pages, then stand in for its writes.
        ctx.transfer_bookkeeping_to_gpu()
        ctx.memory_buffer[1, :, s0] = 1
        ctx.memory_buffer[1, :, s1] = 2
        ctx.memory_buffer[1, :, sx] = float("nan")
        ctx.memory_buffer[1, :, untouched_block_id] = 4

        # Force a full pool: the new block for H2 can only come from eviction.
        alloc.pool_avail = 0

        # Incoming prompt H0 -> H1 -> H2: first two blocks match the cached chain,
        # the third (H2) is new and must trigger a single eviction.
        ctx.prefix_cache_lru_clock = 20
        req_new = self._req(ctx, self._prompt(bs * 3), request_id=3)
        ctx.add_request(req_new)
        h2 = req_new.precomputed_block_hashes[2]

        block_table = self._block_ids(ctx, 0, 3)

        # Matched blocks are preserved and SX (the unrelated root) is evicted/reused.
        assert block_table == [s0, s1, sx]
        # All three block IDs are distinct — no duplicate from a reclaimed match.
        assert len(set(block_table)) == 3
        # Matched blocks stay pinned for the new request.
        assert alloc.pc_state.block_ref_counts[s0].item() == 1
        assert alloc.pc_state.block_ref_counts[s1].item() == 1
        assert alloc.pc_state.block_ref_counts[sx].item() == 1
        # Contiguous H0 -> H1 -> H2 hash chain over [S0, S1, SX].
        assert alloc.pc_state.block_hashes[s0].item() == h0
        assert alloc.pc_state.block_hashes[s1].item() == h1
        assert alloc.pc_state.block_hashes[sx].item() == h2
        # The publish ahead of the next forward zeroes only the newly acquired page.
        ctx.transfer_bookkeeping_to_gpu()
        assert torch.all(ctx.memory_buffer[1, :, s0] == 1)
        assert torch.all(ctx.memory_buffer[1, :, s1] == 2)
        assert torch.count_nonzero(ctx.memory_buffer[1, :, sx]) == 0
        assert torch.all(ctx.memory_buffer[1, :, untouched_block_id] == 4)
        # Parent bookkeeping is stored as resolved block ids: S1's parent is S0
        # and SX's parent is S1 along the H0 -> H1 -> H2 chain.
        assert alloc.pc_state.block_parent_id[s1].item() == s0
        assert alloc.pc_state.block_parent_id[sx].item() == s1
        assert alloc.registry.kv_hash_to_block_id[h1] == s1

    @pytest.mark.internal
    def test_failed_partial_hit_admission_rolls_back_and_retries(self):
        """A failed allocation must not pin or double-count a matched prefix."""
        ctx = self._ctx()
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens

        producer = self._req(ctx, self._prompt(2 * bs))
        ctx.add_request(producer)
        matched_blocks = self._block_ids(ctx, 0, 2)
        matched_hashes = list(producer.precomputed_block_hashes)
        ctx.release_memory_blocks_from_request_indexes(torch.tensor([0]))
        ctx.total_request_count = 0

        # Keep every raw pool block in use. The only allocatable blocks are the
        # two cached matches, which the follower pins before requesting its tail.
        drained = alloc.allocate_memory_blocks(alloc.pool_avail)
        assert drained is not None
        assert alloc.pool_avail == 0
        assert int(alloc.get_evictable_block_count()) == 2

        follower = self._req(ctx, self._prompt(3 * bs), request_id=2)
        hits_before = ctx.prefix_cache_hits
        blocks_before = ctx.prefix_cache_blocks_matched
        with pytest.raises(BlockOverflowError):
            ctx.add_request(follower)

        assert ctx.total_request_count == 0
        assert follower.num_cached_tokens == 0
        assert ctx.prefix_cache_hits == hits_before
        assert ctx.prefix_cache_blocks_matched == blocks_before
        assert [alloc.pc_state.block_ref_counts[block].item() for block in matched_blocks] == [0, 0]
        assert all(
            alloc.registry.kv_hash_to_block_id[hash_] == block
            for hash_, block in zip(matched_hashes, matched_blocks)
        )

        # Releasing one unregistered block makes the retry succeed. The prefix
        # is counted once, and the cached blocks stay shared rather than evicted.
        alloc.release_memory_blocks(drained[:1])
        ctx.add_request(follower)
        assert follower.num_cached_tokens == 2 * bs
        assert ctx.prefix_cache_hits == hits_before + 1
        assert ctx.prefix_cache_blocks_matched == blocks_before + 2
        assert self._block_ids(ctx, 0, 2) == matched_blocks
        assert len(set(self._block_ids(ctx, 0, 3))) == 3

    @pytest.mark.internal
    def test_check_availability_excludes_already_pinned_matches(self):
        """check_availability reserves only matched blocks that are currently
        evictable (ref_count == 0). A matched prefix already pinned by an
        in-flight request frees no capacity when re-pinned, so reserving it would
        under-report availability and needlessly defer shared-prefix requests."""
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        alloc = ctx.kv_block_allocator

        # Request A stays active, pinning the shared prefix H0/S0 -> H1/S1.
        ctx.add_request(self._req(ctx, self._prompt(bs * 2)))
        s0, s1 = self._block_ids(ctx, 0, 2)
        assert alloc.pc_state.block_ref_counts[s0].item() == 1
        assert alloc.pc_state.block_ref_counts[s1].item() == 1

        # One unrelated block is cached and evictable (ref_count == 0).
        ctx.add_request(self._req(ctx, self._prompt(bs, offset=9000), request_id=2))
        (sx,) = self._block_ids(ctx, 1, 1)
        ctx.release_memory_blocks_from_request_indexes(torch.tensor([1]))
        assert alloc.pc_state.block_ref_counts[sx].item() == 0
        assert int(alloc.get_evictable_block_count()) == 1

        # Free pool exhausted: the one new block B needs (H2) can only come from
        # evicting SX. The already-pinned matches S0/S1 must not be reserved.
        alloc.pool_avail = 0

        # Request B shares H0/H1 with A and needs one new block for H2.
        req_b = self._req(ctx, self._prompt(bs * 3), request_id=3)
        _m = ctx._compute_prefix_match(req_b, req_b.remaining_prompt_length)
        matched = _m.matched_block_ids
        num_from_pool = _m.num_blocks_from_pool
        assert matched == [s0, s1]
        assert num_from_pool == 1

        _, _, kv_cache_available = ctx.check_availability(req_b)
        # SX (the sole evictable block) can satisfy H2; reserving the pinned
        # matches would wrongly report the request as un-addable.
        assert kv_cache_available is True

    @pytest.mark.internal
    def test_resume_boundary_crossing_evicts_lru_block_when_free_pool_empty(self):
        """A boundary-crossing request resumes when only LRU capacity remains."""
        ctx = self._ctx(buffer_size_gb=0.01, rounder=1)
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens

        ctx.add_request(self._req(ctx, self._prompt(bs)))
        original_block_id = self._block_ids(ctx, 0, 1)[0]
        assert ctx.request_last_kv_block_offset[0].item() == bs - 1
        assert alloc.pc_state.block_ref_counts[original_block_id].item() == 1

        cached_block_id, cached_hash = self._fill_pool_with_one_evictable_block(ctx)
        untouched_block_id = next(
            iter(set(range(alloc.pool_size - 1)) - {original_block_id, cached_block_id})
        )
        # Publish, as ahead of the forward that wrote these pages, then stand in for its writes.
        ctx.transfer_bookkeeping_to_gpu()
        ctx.memory_buffer[1, :, original_block_id] = 2
        ctx.memory_buffer[1, :, cached_block_id] = float("nan")
        ctx.memory_buffer[1, :, untouched_block_id] = 4

        result = ctx.update_requests(
            torch.ones(1, device=torch.cuda.current_device(), dtype=torch.int32),
            torch.tensor([123], device=torch.cuda.current_device()),
        )

        new_block_id = ctx.request_last_kv_block_id[0].item()
        assert result["newly_paused_request_ids"].numel() == 0
        assert result["evict_request_ids"] is None
        assert ctx.paused_request_count == 0
        assert ctx.total_request_count == 1
        assert ctx.request_kv_block_counts[0].item() == 2
        assert new_block_id == cached_block_id
        assert new_block_id != original_block_id
        assert cached_hash not in alloc.registry.kv_hash_to_block_id
        assert alloc.pc_state.block_hashes[new_block_id].item() == -1
        # The publish ahead of the next forward zeroes only the newly acquired page.
        ctx.transfer_bookkeeping_to_gpu()
        assert torch.all(ctx.memory_buffer[1, :, original_block_id] == 2)
        assert torch.count_nonzero(ctx.memory_buffer[1, :, new_block_id]) == 0
        assert torch.all(ctx.memory_buffer[1, :, untouched_block_id] == 4)
        assert alloc.pc_state.block_ref_counts[original_block_id].item() == 1
        assert alloc.pc_state.block_ref_counts[new_block_id].item() == 1
        assert alloc.pool_avail == 0
        assert alloc.get_allocatable_count() == 0
        assert int(alloc.get_evictable_block_count()) == 0
        assert ctx.token_to_block_idx[0].item() == new_block_id

    @pytest.mark.internal
    def test_resume_counts_new_blocks_independently_from_requests(self):
        """With LIFO needs [0, 1, 1], one evictable block resumes exactly two requests."""
        ctx = self._ctx(buffer_size_gb=0.01, rounder=1)
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens

        ctx.add_request(self._req(ctx, self._prompt(bs), request_id=1))
        ctx.add_request(self._req(ctx, self._prompt(bs, offset=1000), request_id=2))
        ctx.add_request(self._req(ctx, self._prompt(bs - 1, offset=2000), request_id=3))
        original_last_block_ids = ctx.request_last_kv_block_id[:3].clone()

        ctx.paused_request_count = 3
        needs_new_block_lifo = ctx.request_last_kv_block_offset[:3].flip(dims=[0]) >= bs - 1
        assert needs_new_block_lifo.tolist() == [False, True, True]

        cached_block_id, cached_hash = self._fill_pool_with_one_evictable_block(ctx)
        active_request_count, newly_paused_request_ids = ctx.resume_paused_requests(0, None)

        assert active_request_count == 2
        assert newly_paused_request_ids is None
        assert ctx.paused_request_count == 1
        assert ctx.total_request_count == 3
        assert ctx.request_kv_block_counts[:3].tolist() == [1, 2, 1]
        assert ctx.request_last_kv_block_id[0].item() == original_last_block_ids[0].item()
        assert ctx.request_last_kv_block_id[1].item() == cached_block_id
        assert ctx.request_last_kv_block_id[2].item() == original_last_block_ids[2].item()
        assert cached_hash not in alloc.registry.kv_hash_to_block_id
        assert alloc.pc_state.block_ref_counts[cached_block_id].item() == 1
        assert alloc.pool_avail == 0
        assert alloc.get_allocatable_count() == 0
        assert int(alloc.get_evictable_block_count()) == 0

    @pytest.mark.internal
    def test_ref_count_refzero(self):
        bs = 32

        # deregisters on last release
        ctx = self._ctx(prefix_caching_eviction_policy=PrefixCachingEvictionPolicy.REF_ZERO)
        alloc = ctx.kv_block_allocator
        prompt = self._prompt(bs * 2)
        ctx.add_request(self._req(ctx, prompt.clone()))
        ctx.add_request(self._req(ctx, prompt.clone(), request_id=2))
        b0, b1 = self._block_ids(ctx, 0, 2)
        b0_hash = alloc.pc_state.block_hashes[b0].item()
        avail_before = alloc.pool_avail
        ctx.release_memory_blocks_from_request_indexes(torch.tensor([0]))
        assert (
            alloc.pc_state.block_ref_counts[b0].item() == 1
            and b0_hash in alloc.registry.kv_hash_to_block_id
        )
        ctx.release_memory_blocks_from_request_indexes(torch.tensor([1]))
        assert (
            alloc.pc_state.block_ref_counts[b0].item() == 0
            and b0_hash not in alloc.registry.kv_hash_to_block_id
        )
        assert (
            alloc.pc_state.block_hashes[b0].item() == -1
            and alloc.pc_state.block_hashes[b1].item() == -1
        )
        assert alloc.pool_avail == avail_before + 2

        # released blocks not discoverable
        ctx2 = self._ctx(prefix_caching_eviction_policy=PrefixCachingEvictionPolicy.REF_ZERO)
        alloc2 = ctx2.kv_block_allocator
        p2 = self._prompt(bs * 2)
        ctx2.add_request(self._req(ctx2, p2.clone()))
        ctx2.release_memory_blocks_from_request_indexes(torch.tensor([0]))
        ctx2.total_request_count = 0
        ctx2.add_request(self._req(ctx2, p2.clone(), request_id=2))
        new_blocks = self._block_ids(ctx2, 0, 2)
        assert alloc2.pc_state.block_ref_counts[new_blocks[0]].item() == 1


class TestDisabledAndEngineScheduling(PrefixCachingTestBase):

    def _engine(self, ctx, **kwargs):
        return _StubEngine(ctx, **kwargs)

    def _add_to_waiting(self, engine, ctx, req):
        request_id = req.request_id
        engine.requests[request_id] = type(
            "Entry",
            (),
            {
                "record": DynamicInferenceRequestRecord.from_request(req),
                "future": engine._loop.create_future(),
            },
        )()
        req.status = Status.ACTIVE_AND_GENERATING_TOKENS
        req.sampling_params.num_tokens_to_generate = 10
        engine.waiting_request_ids.append(request_id)

    @pytest.mark.internal
    def test_disabled_mode(self):
        # no sharing
        ctx = self._ctx(enable_prefix_caching=False)
        bs = ctx.block_size_tokens
        prompt = self._prompt(bs * 2)
        ctx.add_request(self._req(ctx, prompt.clone(), enable_prefix_caching=False))
        r1 = set(self._block_ids(ctx, 0, 2))
        ctx.add_request(self._req(ctx, prompt.clone(), request_id=2, enable_prefix_caching=False))
        r2 = set(self._block_ids(ctx, 1, 2))
        assert r1.isdisjoint(r2)

        # no caching attrs on disabled allocator
        alloc_d = ctx.kv_block_allocator
        assert not hasattr(alloc_d, 'block_hashes')
        assert not hasattr(alloc_d, 'kv_hash_to_block_id')
        assert not hasattr(alloc_d, 'block_ref_counts')

        # REF_ZERO lacks timestamps
        ctx_rz = self._ctx(prefix_caching_eviction_policy=PrefixCachingEvictionPolicy.REF_ZERO)
        assert not hasattr(ctx_rz.kv_block_allocator, 'block_timestamps')

    @pytest.mark.internal
    def test_scheduling_deferral_and_resolution(self):
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        engine = self._engine(ctx)
        prompt = self._prompt(bs * 2)

        # shared prefix defers second request
        req1 = self._req(ctx, prompt.clone())
        self._add_to_waiting(engine, ctx, req1)
        req2 = self._req(ctx, prompt.clone(), request_id=2)
        self._add_to_waiting(engine, ctx, req2)
        engine.schedule_non_chunked_prefill()
        assert ctx.total_request_count == 1
        assert len(engine.waiting_request_ids) == 1 and engine.waiting_request_ids[0] == 2
        assert engine._prefix_coordination_waits == 1

        # deferred request schedulable after registration (round 2)
        engine.schedule_non_chunked_prefill()
        assert ctx.total_request_count == 2 and len(engine.waiting_request_ids) == 0

        # skip deferred to schedule non-conflicting
        ctx2 = self._ctx()
        engine2 = self._engine(ctx2)
        pa = self._prompt(bs * 2)
        pb = self._prompt(bs * 2, offset=5000)
        self._add_to_waiting(engine2, ctx2, self._req(ctx2, pa.clone()))
        self._add_to_waiting(engine2, ctx2, self._req(ctx2, pa.clone(), request_id=2))
        self._add_to_waiting(engine2, ctx2, self._req(ctx2, pb.clone(), request_id=3))
        engine2.schedule_non_chunked_prefill()
        assert ctx2.total_request_count == 2
        assert len(engine2.waiting_request_ids) == 1 and engine2.waiting_request_ids[0] == 2

        # registered prefix allows immediate scheduling
        ctx3 = self._ctx()
        engine3 = self._engine(ctx3)
        p3 = self._prompt(bs * 2)
        ctx3.add_request(self._req(ctx3, p3.clone()))
        self._add_to_waiting(engine3, ctx3, self._req(ctx3, p3.clone(), request_id=2))
        engine3.schedule_non_chunked_prefill()
        assert len(engine3.waiting_request_ids) == 0 and ctx3.total_request_count == 2
        assert engine3._prefix_coordination_waits == 0

        # metrics track deferrals
        ctx4 = self._ctx()
        engine4 = self._engine(ctx4)
        p4 = self._prompt(bs * 2)
        assert engine4.get_prefix_coordination_metrics() == {"waits": 0}
        self._add_to_waiting(engine4, ctx4, self._req(ctx4, p4.clone()))
        self._add_to_waiting(engine4, ctx4, self._req(ctx4, p4.clone(), request_id=2))
        engine4.schedule_non_chunked_prefill()
        assert engine4.get_prefix_coordination_metrics() == {"waits": 1}
        engine4.schedule_non_chunked_prefill()
        assert engine4.get_prefix_coordination_metrics() == {"waits": 1}
        assert len(engine4.waiting_request_ids) == 0

    @pytest.mark.internal
    def test_chunked_prefill_deferral(self):
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        engine = self._engine(ctx, enable_chunked_prefill=True)
        prompt = self._prompt(bs * 2)
        self._add_to_waiting(engine, ctx, self._req(ctx, prompt.clone()))
        self._add_to_waiting(engine, ctx, self._req(ctx, prompt.clone(), request_id=2))
        engine.schedule_chunked_prefill()
        assert ctx.total_request_count == 1
        assert len(engine.waiting_request_ids) == 1 and engine._prefix_coordination_waits == 1


class TestMambaPrefixCaching(PrefixCachingTestBase):

    def _mctx(self, **kwargs):
        defaults = dict(
            mamba_config=self._mamba_config(),
            prefix_caching_mamba_gb=0.01,
            block_size_tokens=256,
            max_sequence_length=4096,
        )
        defaults.update(kwargs)
        return self._ctx(**defaults)

    @pytest.mark.internal
    def test_hybrid_memory_only(self):
        # hybrid model: no prefill skipping, but blocks reused for memory savings
        ctx = self._ctx(mamba_config=self._mamba_config())
        bs = ctx.block_size_tokens
        alloc = ctx.kv_block_allocator
        prompt = self._prompt(bs * 3)
        assert ctx.is_hybrid_model

        req1 = self._req(ctx, prompt.clone())
        ctx.add_request(req1)
        first_blocks = self._block_ids(ctx, 0, 3)
        avail = alloc.pool_avail
        tokens_after = ctx.active_token_count

        req2 = self._req(ctx, prompt.clone(), request_id=2)
        # no prefill skipping
        _m = ctx._compute_prefix_match(req2, len(prompt))
        matched = _m.matched_block_ids
        prefix_skip = _m.prefix_skip_tokens
        eff_chunk = _m.effective_prefill_chunk_length
        assert len(matched) == 3 and prefix_skip == 0 and eff_chunk == len(prompt)

        ctx.add_request(req2)
        # blocks reused (pool unchanged), ref counts incremented
        assert alloc.pool_avail == avail
        for bid in first_blocks:
            assert alloc.pc_state.block_ref_counts[bid].item() == 2
        # all tokens processed (none skipped)
        assert req2.num_cached_tokens == 0
        assert ctx.prefix_cache_hits == 1
        assert ctx.prefix_cache_blocks_matched == 3
        assert ctx.active_token_count - tokens_after == len(prompt)
        assert ctx.request_kv_length_offsets[1].item() == 0

    @pytest.mark.internal
    def test_mamba_cache_lifecycle(self):
        ctx = self._mctx()
        bs = ctx.block_size_tokens

        # allocated when prefix_caching_mamba_gb is set
        assert ctx.mamba_slot_allocator.max_slots > 0
        assert ctx.mamba_slot_allocator.conv_states is not None
        assert ctx.mamba_slot_allocator.free_count == ctx.mamba_slot_allocator.max_slots

        # not allocated when None
        ctx_none = self._mctx(prefix_caching_mamba_gb=None)
        assert ctx_none.mamba_slot_allocator is None

        # store and restore round-trips
        prompt = self._prompt(bs * 2)
        req = self._req(ctx, prompt.clone())
        ctx.add_request(req)
        block_id = ctx.request_to_kv_block_ids[0][0].item()
        slot = ctx.mamba_slot_allocator.allocate_slots_batch([block_id])[0]
        for layer_idx in range(ctx.num_mamba_layers):
            ssm = torch.ones_like(ctx.mamba_slot_allocator.ssm_states[layer_idx, slot]) * (
                layer_idx + 1
            )
            conv = torch.ones_like(ctx.mamba_slot_allocator.conv_states[layer_idx, slot]) * (
                layer_idx + 10
            )
            ctx.mamba_slot_allocator.store_from_tensors(block_id, layer_idx, ssm, conv)
        assert ctx.mamba_slot_allocator.has_state(block_id)
        req2 = self._req(ctx, prompt.clone(), request_id=2)
        ctx.add_request(req2)
        assert ctx.mamba_slot_allocator.restore_to_live(1, block_id)
        mamba_idx = ctx.mamba_metadata.request_to_mamba_state_idx[1].item()
        for layer_idx in range(ctx.num_mamba_layers):
            assert torch.allclose(
                ctx.mamba_ssm_states[layer_idx, mamba_idx],
                torch.ones_like(ctx.mamba_ssm_states[layer_idx, mamba_idx]) * (layer_idx + 1),
            )

        # invalidate frees slot
        ctx3 = self._mctx()
        p3 = self._prompt(bs * 2)
        ctx3.add_request(self._req(ctx3, p3.clone()))
        bid3 = ctx3.request_to_kv_block_ids[0][0].item()
        ctx3.mamba_slot_allocator.allocate_slots_batch([bid3])
        assert ctx3.mamba_slot_allocator.has_state(bid3)
        free_before = ctx3.mamba_slot_allocator.free_count
        ctx3.mamba_slot_allocator.invalidate_block(bid3)
        assert (
            not ctx3.mamba_slot_allocator.has_state(bid3)
            and ctx3.mamba_slot_allocator.free_count == free_before + 1
        )

        # slot reuse for same block
        ctx4 = self._mctx()
        ctx4.add_request(self._req(ctx4, self._prompt(bs * 2)))
        bid4 = ctx4.request_to_kv_block_ids[0][0].item()
        s1, s2 = ctx4.mamba_slot_allocator.allocate_slots_batch([bid4, bid4])
        assert s1 == s2

        # two-map hash design: kv and mamba maps are independent
        ctx5 = self._mctx()
        alloc5 = ctx5.kv_block_allocator
        p5 = self._prompt(bs * 3)
        ctx5.add_request(self._req(ctx5, p5.clone()))
        msa5 = ctx5.mamba_slot_allocator
        assert (
            len(alloc5.registry.kv_hash_to_block_id) == 3
            and len(msa5.registry.mamba_hash_to_block_id) == 0
        )
        self._mamba_allocate_and_register(ctx5, self._block_ids(ctx5, 0, 3)[:2])
        assert (
            len(alloc5.registry.kv_hash_to_block_id) == 3
            and len(msa5.registry.mamba_hash_to_block_id) == 2
        )

        # find_mamba_match_count
        ctx6 = self._mctx()
        alloc6 = ctx6.kv_block_allocator
        p6 = self._prompt(bs * 4)
        ctx6.add_request(self._req(ctx6, p6.clone()))
        msa6 = ctx6.mamba_slot_allocator
        self._mamba_allocate_and_register(ctx6, self._block_ids(ctx6, 0, 4)[:2])
        req6 = self._req(ctx6, p6.clone(), request_id=2)
        assert ctx6._find_mamba_match_count(req6, 0, len(req6.precomputed_block_hashes)) == 2
        # no match when no mamba hashes registered
        ctx7 = self._mctx()
        ctx7.add_request(self._req(ctx7, self._prompt(bs * 3)))
        req7 = self._req(ctx7, self._prompt(bs * 3), request_id=2)
        assert ctx7._find_mamba_match_count(req7, 0, len(req7.precomputed_block_hashes)) == 0

        # allocate, free, re-allocate
        ctx8 = self._mctx()
        ctx8.add_request(self._req(ctx8, self._prompt(bs * 3)))
        bids8 = self._block_ids(ctx8, 0, 3)
        initial_free = ctx8.mamba_slot_allocator.free_count
        ctx8.mamba_slot_allocator.allocate_slots_batch(bids8)
        assert ctx8.mamba_slot_allocator.free_count == initial_free - 3
        ctx8.mamba_slot_allocator.invalidate_block(bids8[0])
        assert (
            ctx8.mamba_slot_allocator.free_count == initial_free - 2
            and not ctx8.mamba_slot_allocator.has_state(bids8[0])
        )
        ctx8.mamba_slot_allocator.allocate_slots_batch([bids8[0]])
        assert (
            ctx8.mamba_slot_allocator.free_count == initial_free - 3
            and ctx8.mamba_slot_allocator.has_state(bids8[0])
        )

    @pytest.mark.internal
    def test_hybrid_prefix_caching_without_mamba_budget_warns(self, caplog):
        # Memory-only mode: prefix caching on a hybrid model without a Mamba cache
        # budget is allowed (KV prefixes deduplicated for memory savings) but must
        # warn that Mamba state caching and prefill skipping are disabled, and must
        # not allocate a slot allocator.
        import logging as _logging

        with caplog.at_level(_logging.WARNING):
            ctx = self._ctx(
                mamba_config=self._mamba_config(),
                enable_prefix_caching=True,
                prefix_caching_mamba_gb=None,
            )
        assert ctx.is_hybrid_model
        assert ctx.mamba_slot_allocator is None
        assert "memory-only" in caplog.text

    @pytest.mark.internal
    def test_decode_engine_skips_the_mamba_prefix_cache(self, caplog):
        # A decode engine imports each handoff straight into live SSM state, so it
        # allocates no Mamba cache from a budget shared with prefill, and does not
        # warn about memory-only mode: the budget was not forgotten.
        import logging as _logging

        with caplog.at_level(_logging.WARNING):
            ctx = self._mctx(disaggregation_role="decode")
        assert ctx.mamba_slot_allocator is None
        assert ctx.prefix_caching_mamba_gb is None
        assert ctx.config.prefix_caching_mamba_gb == 0.01  # the shared config is untouched
        assert "memory-only" not in caplog.text
        assert self._mctx(disaggregation_role="prefill").mamba_slot_allocator is not None

    @pytest.mark.internal
    def test_native_disaggregation_requires_a_role(self):
        # Without the role a decode context would allocate the Mamba cache from the
        # budget shared with prefill; native shards always have one to resolve.
        with pytest.raises(AssertionError, match="disaggregation_role"):
            self._mctx(disaggregation_shards="tp=1,role=prefill+tp=1,role=decode")

    @pytest.mark.internal
    def test_mamba_cache_budget_too_small_raises(self, monkeypatch):
        # The CUDA-graph extraction scratch (sized to the per-step token-budget
        # cap, max_mamba_intermediate_states_per_step) is reserved from
        # prefix_caching_mamba_gb before the durable cache is sized. A budget too
        # small to fit the scratch plus at least one durable slot is a hard
        # configuration error, not a silent over-allocation (which previously
        # could OOM at startup).
        def _fail_scratch(self, *args, **kwargs):
            raise AssertionError("scratch allocated before the budget check")

        monkeypatch.setattr(PrefixCachedMambaMetadata, "allocate_scratch_buffers", _fail_scratch)
        with pytest.raises(ValueError, match="prefix cache budget"):
            self._mctx(prefix_caching_mamba_gb=1e-5)

    @pytest.mark.internal
    def test_hybrid_admission_resumes_after_handoff_releases_live_slot(self):
        ctx = self._mctx(max_requests=1, rounder=1)
        # setup_kv_transfer(role="prefill") enables transfer and handoff pinning.
        ctx.kv_transfer_enabled = True
        ctx.kv_block_allocator.enable_handoff_pinning = True
        slot = ctx.mamba_metadata.allocate_slot()
        assert slot is not None
        ctx.mamba_metadata.request_to_mamba_state_idx[0] = slot
        ctx.mamba_metadata.detach_state_slot(0)
        request = self._req(ctx, self._prompt(ctx.block_size_tokens))

        request_available, _, _ = ctx.check_availability(request)

        assert not request_available

        engine = InferenceStateHandoffMixin()
        engine.context = ctx
        engine._initialize_disaggregation_state()
        engine._pinned_handoff_ssm_slots[7] = slot
        engine.release_handoff_blocks(7)

        request_available, _, _ = ctx.check_availability(request)

        assert request_available
        assert ctx.mamba_metadata.mamba_state_free_slot_count == 1

    @pytest.mark.internal
    def test_hybrid_admission_counts_slots_reserved_outside_request_rows(self):
        """A decode engine reserves live slots for incoming handoffs before they own a row.

        Handoff pinning is off on decode, so the free request row must not be taken
        as proof of a free recurrent-state slot; otherwise add_request raises.
        """
        ctx = self._mctx(max_requests=2, rounder=1, prefix_caching_mamba_gb=None)
        # setup_kv_transfer(role="decode") enables transfer without handoff pinning.
        ctx.kv_transfer_enabled = True
        assert not ctx.kv_block_allocator.enable_handoff_pinning
        reserved_slots = [ctx.mamba_metadata.allocate_slot() for _ in range(ctx.max_requests)]
        assert None not in reserved_slots
        assert ctx.total_request_count < ctx.max_requests
        assert ctx.mamba_metadata.mamba_state_free_slot_count == 0
        request = self._req(ctx, self._prompt(ctx.block_size_tokens))

        request_available, _, _ = ctx.check_availability(request)

        assert not request_available

        ctx.mamba_metadata.free_slot(reserved_slots[0])

        request_available, _, _ = ctx.check_availability(request)

        assert request_available

    @pytest.mark.internal
    def test_hybrid_admission_asserts_slot_per_row_without_kv_transfer(self):
        """Without KV transfer, a free request row must imply a free recurrent-state slot."""
        ctx = self._mctx(max_requests=2, rounder=1, prefix_caching_mamba_gb=None)
        assert not ctx.kv_transfer_enabled
        request = self._req(ctx, self._prompt(ctx.block_size_tokens))

        request_available, _, _ = ctx.check_availability(request)

        assert request_available

        for _ in range(ctx.max_requests):
            assert ctx.mamba_metadata.allocate_slot() is not None

        with pytest.raises(AssertionError, match="only KV transfer"):
            ctx.check_availability(request)

    @pytest.mark.internal
    def test_mamba_prefill_skip_and_zero_prefill(self):
        # mamba match limits prefill skip
        ctx = self._mctx()
        bs = ctx.block_size_tokens
        alloc = ctx.kv_block_allocator
        msa = ctx.mamba_slot_allocator
        prompt = self._prompt(bs * 3)
        ctx.add_request(self._req(ctx, prompt.clone()))
        self._mamba_allocate_and_register(ctx, self._block_ids(ctx, 0, 3)[:1])
        req2 = self._req(ctx, prompt.clone(), request_id=2)
        req2._mamba_num_matched_blocks = 1
        _m = ctx._compute_prefix_match(req2, len(prompt))
        matched = _m.matched_block_ids
        prefix_skip = _m.prefix_skip_tokens
        eff_chunk = _m.effective_prefill_chunk_length
        assert len(matched) == 3 and prefix_skip == bs and eff_chunk == len(prompt) - bs
        ctx.add_request(req2)
        assert req2.num_cached_tokens == prefix_skip
        assert ctx.prefix_cache_hits == 1
        assert ctx.prefix_cache_blocks_matched == 3

        # no mamba match means no skip
        ctx2 = self._mctx()
        p2 = self._prompt(bs * 3)
        ctx2.add_request(self._req(ctx2, p2.clone()))
        req2b = self._req(ctx2, p2.clone(), request_id=2)
        req2b._mamba_num_matched_blocks = 0
        _m = ctx2._compute_prefix_match(req2b, len(p2))
        m2 = _m.matched_block_ids
        ps2 = _m.prefix_skip_tokens
        ec2 = _m.effective_prefill_chunk_length
        assert len(m2) == 3 and ps2 == 0 and ec2 == len(p2)

        # a full hybrid match backs off to one prefill block
        ctx3 = self._mctx()
        p3 = self._prompt(bs * 3)
        ctx3.add_request(self._req(ctx3, p3.clone()))
        self._mamba_allocate_and_register(ctx3, self._block_ids(ctx3, 0, 3))
        req3 = self._req(ctx3, p3.clone(), request_id=2)
        req3._mamba_num_matched_blocks = 3
        _m = ctx3._compute_prefix_match(req3, len(p3))
        m3 = _m.matched_block_ids
        ps3 = _m.prefix_skip_tokens
        ec3 = _m.effective_prefill_chunk_length
        assert len(m3) == 3 and ps3 == 2 * bs and ec3 == bs
        ctx3.add_request(req3)
        assert req3.num_cached_tokens == ps3
        assert ctx3.prefix_cache_hits == 1
        assert ctx3.prefix_cache_blocks_matched == 3

        # KV-only prefix skip with non-block-aligned prompt: all 3 full blocks
        # are skipped and only the trailing tokens remain for prefill.
        ctx4 = self._ctx()
        bs4 = ctx4.block_size_tokens
        tail = 5
        p4 = self._prompt(bs4 * 3 + tail)
        req4a = self._req(ctx4, p4.clone())
        ctx4.add_request(req4a)
        req4b = self._req(ctx4, p4.clone(), request_id=2)
        _m = ctx4._compute_prefix_match(req4b, len(p4))
        m4 = _m.matched_block_ids
        ps4 = _m.prefix_skip_tokens
        ec4 = _m.effective_prefill_chunk_length
        assert len(m4) == 3 and ps4 == 3 * bs4 and ec4 == tail
        ctx4.add_request(req4b)

        # KV eviction invalidates mamba
        ctx5 = self._mctx(prefix_caching_eviction_policy=PrefixCachingEvictionPolicy.REF_ZERO)
        alloc5 = ctx5.kv_block_allocator
        msa5 = ctx5.mamba_slot_allocator
        p5 = self._prompt(bs * 2)
        ctx5.add_request(self._req(ctx5, p5.clone()))
        bid5 = ctx5.request_to_kv_block_ids[0][0].item()
        bh5 = alloc5.pc_state.block_hashes[bid5].item()
        self._mamba_allocate_and_register(ctx5, [bid5])
        assert msa5.has_state(bid5) and bh5 in msa5.registry.mamba_hash_to_block_id
        ctx5.release_memory_blocks_from_request_indexes([0])
        assert not msa5.has_state(bid5) and bh5 not in msa5.registry.mamba_hash_to_block_id

    @pytest.mark.internal
    def test_mamba_prefill_skip_allows_single_token_chunk(self):
        # A prompt one token past 3 full blocks: skipping all 3 leaves a 1-token chunk, which
        # must be allowed so the skip can land on the block whose Mamba state is cached.
        ctx = self._mctx()
        bs = ctx.block_size_tokens
        prompt = self._prompt(bs * 3 + 1)
        ctx.add_request(self._req(ctx, prompt.clone()))

        # Only block 2 carries Mamba state: all 3 blocks are skipped and restore targets block 2.
        self._mamba_allocate_and_register(ctx, self._block_ids(ctx, 0, 3)[2:])
        req = self._req(ctx, prompt.clone(), request_id=2)
        _m = ctx._compute_prefix_match(req, len(prompt))
        assert len(_m.matched_block_ids) == 3
        assert _m.prefix_skip_tokens == bs * 3
        assert _m.effective_prefill_chunk_length == 1

        # No Mamba state cached anywhere: nothing to restore from, so skip nothing.
        ctx2 = self._mctx()
        p2 = self._prompt(bs * 3 + 1)
        ctx2.add_request(self._req(ctx2, p2.clone()))
        req2 = self._req(ctx2, p2.clone(), request_id=2)
        _m2 = ctx2._compute_prefix_match(req2, len(p2))
        assert _m2.prefix_skip_tokens == 0
        assert _m2.effective_prefill_chunk_length == len(p2)

    @pytest.mark.internal
    def test_batch_invariant_mamba_prefix_cache_alignment(self):
        ctx = self._mctx(batch_invariant_mode=True)
        assert ctx.enable_prefix_caching
        assert ctx.mamba_slot_allocator is not None
        with pytest.raises(AssertionError, match="multiple of ssm_chunk_alignment"):
            self._mctx(batch_invariant_mode=True, block_size_tokens=32)

    @pytest.mark.internal
    def test_batch_invariant_mamba_cached_suffix_uses_compute_budget(self):
        ctx = self._mctx(batch_invariant_mode=True, enable_chunked_prefill=True)
        engine = _StubEngine(ctx, enable_chunked_prefill=True)
        # A warm 512-token prefix of a 600-token prompt leaves only 88 tokens to
        # compute. The old scheduler rounded the full 600 down against the 88-token
        # budget to zero and could never admit the request.
        assert engine._mamba_batch_invariant_prefill_chunk_length(600 - 512, 88) == 88
        assert engine._mamba_batch_invariant_prefill_chunk_length(1025 - 512, 512) == 384
        assert engine._mamba_batch_invariant_prefill_chunk_length(1025 - 512, 100) == 0

    @pytest.mark.internal
    def test_batch_invariant_mamba_chunked_prefill_scheduler_alignment(self):
        ctx = self._mctx(
            block_size_tokens=32, batch_invariant_mode=True, enable_prefix_caching=False
        )
        engine = _StubEngine(ctx, enable_chunked_prefill=True)
        chunk = ctx.mamba_chunk_size

        assert engine._mamba_batch_invariant_prefill_chunk_length(500, 300) == 256
        assert engine._mamba_batch_invariant_prefill_chunk_length(500, 100) == 0
        assert engine._mamba_batch_invariant_prefill_chunk_length(200, 300) == 200
        # Never leave a single prompt token for the final call.
        assert engine._mamba_batch_invariant_prefill_chunk_length(chunk + 1, chunk) == 0
        assert engine._mamba_batch_invariant_prefill_chunk_length(chunk + 1, chunk + 1) == chunk + 1

        with pytest.raises(AssertionError, match="max_tokens > ssm_chunk_alignment"):
            self._mctx(
                batch_invariant_mode=True,
                enable_prefix_caching=False,
                enable_chunked_prefill=True,
                max_tokens=ctx.mamba_chunk_size,
                max_requests=64,
            )

    @pytest.mark.internal
    @pytest.mark.parametrize("batch_invariant_mode", [False, True])
    @pytest.mark.parametrize("num_decode", [0, 1, 63, 150])
    def test_batch_invariant_mamba_chunked_prefill_budget_excludes_decode(
        self, batch_invariant_mode, num_decode
    ):
        ctx = self._mctx(
            block_size_tokens=32,
            batch_invariant_mode=batch_invariant_mode,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            max_tokens=256,
            max_requests=160,
        )
        chunk = ctx.mamba_chunk_size
        assert ctx.max_prefill_tokens == 256
        assert ctx.max_tokens == (256 + chunk if batch_invariant_mode else 256)

        # Resident decode requests: one token each this step.
        for i in range(num_decode):
            ctx.add_request(self._req(ctx, self._prompt(1, offset=i), request_id=100 + i))
        ctx.num_prefill_requests = 0
        assert ctx.num_decode_requests == num_decode
        assert ctx.active_token_count == num_decode

        engine = _StubEngine(ctx, enable_chunked_prefill=True)
        req = self._req(ctx, self._prompt(1000), enable_prefix_caching=False)
        engine.requests[req.request_id] = SimpleNamespace(
            record=DynamicInferenceRequestRecord.from_request(req),
            future=engine._loop.create_future(),
        )
        req.status = Status.ACTIVE_AND_GENERATING_TOKENS
        engine.waiting_request_ids.append(req.request_id)
        engine.schedule_chunked_prefill()

        admitted = req.finished_chunk_token_count
        assert ctx.active_token_count == num_decode + admitted <= ctx.max_tokens
        if batch_invariant_mode:
            # The full prefill budget while the decode tokens fit in the SSM-chunk headroom;
            # beyond it, the remaining step capacity rounded down to an SSM chunk.
            expected = min(256, (256 + chunk - num_decode) // chunk * chunk)
            assert admitted == expected and admitted % chunk == 0
            assert admitted >= 256 - num_decode  # never less than without batch invariance
        else:
            assert admitted == 256 - num_decode

    @pytest.mark.internal
    def test_mamba_intermediate_offsets(self):
        bs = 256

        # KV divergence offsets
        ctx = self._mctx(block_size_tokens=bs)
        prompt = self._prompt(bs * 4)
        ctx.add_request(self._req(ctx, prompt.clone()))
        self._mamba_allocate_and_register(ctx, self._block_ids(ctx, 0, 4)[:2])
        req2 = self._req(ctx, prompt.clone(), request_id=2)
        req2._mamba_num_matched_blocks = 2
        _m = ctx._compute_prefix_match(req2, len(prompt))
        matched = _m.matched_block_ids
        overall = _m.overall_required_blocks
        prefix_skip = _m.prefix_skip_tokens
        # Copy block IDs to slot 1 so compute_and_store_offsets can resolve EOS block
        ctx.request_to_kv_block_ids[1] = ctx.request_to_kv_block_ids[0]
        md = ctx.mamba_metadata
        md.compute_and_store_offsets(
            ctx,
            req2,
            1,
            prefix_skip,
            len(prompt),
            len(matched),
            [ctx.request_to_kv_block_ids[0][i].item() for i in range(len(matched))],
            overall,
        )
        # Penultimate block offset (block 2 boundary) is a valid intermediate
        count = md._intermediate_counts_cpu[1].item()
        if count > 0:
            offsets = md._intermediate_offsets_cpu[1, :count].tolist()
            for o in offsets:
                assert o > 0 and o % 128 == 0
        assert md._eos_cache_block_id_cpu[1].item() >= 0

        # non-aligned prompt produces last_aligned intermediate offset
        ctx2 = self._mctx(block_size_tokens=bs)
        prompt_len = bs * 3 + bs // 2
        p2 = self._prompt(prompt_len)
        ctx2.add_request(self._req(ctx2, p2.clone()))
        self._mamba_allocate_and_register(ctx2, self._block_ids(ctx2, 0, 3)[:2])
        req2b = self._req(ctx2, p2.clone(), request_id=2)
        req2b._mamba_num_matched_blocks = 2
        ctx2.add_request(req2b)
        md2 = ctx2.mamba_metadata
        count2 = md2._intermediate_counts_cpu[1].item()
        if count2 > 0:
            offsets = md2._intermediate_offsets_cpu[1, :count2].tolist()
            for o in offsets:
                assert o > 0 and o % 128 == 0
        assert md2._eos_cache_block_id_cpu[1].item() < 0

        # block-aligned prompts set EOS cache block ID
        ctx3 = self._mctx(block_size_tokens=bs)
        p3 = self._prompt(bs * 3)
        ctx3.add_request(self._req(ctx3, p3.clone()))
        req3 = self._req(ctx3, p3.clone(), request_id=2)
        req3._mamba_num_matched_blocks = 0
        ctx3.add_request(req3)
        # Deferred Mamba ops execute during transfer.
        ctx3.initialize_attention_state()
        ctx3.transfer_bookkeeping_to_gpu()
        assert ctx3.mamba_metadata._eos_cache_block_id_cpu[1].item() >= 0

        # intermediate output buffers are pre-allocated on the prefix-cached metadata
        ctx4 = self._mctx()
        md4 = ctx4.mamba_metadata
        assert isinstance(md4, PrefixCachedMambaMetadata)
        assert md4.intermediate_ssm_out.shape[0] == ctx4.num_mamba_layers
        assert md4.intermediate_conv_out.shape[0] == ctx4.num_mamba_layers
        assert md4.intermediate_ssm_out.shape[1] == md4.max_intermediate_count

        # store_from_live copies all layers
        ctx5 = self._mctx()
        msa5 = ctx5.mamba_slot_allocator
        p5 = self._prompt(ctx5.block_size_tokens * 2)
        ctx5.add_request(self._req(ctx5, p5.clone()))
        bid5 = ctx5.request_to_kv_block_ids[0][0].item()
        slot5 = msa5.allocate_slots_batch([bid5])[0]
        mamba_idx = ctx5.mamba_metadata.request_to_mamba_state_idx[0].item()
        for layer in range(ctx5.num_mamba_layers):
            ctx5.mamba_conv_states[layer, mamba_idx] = layer + 1.0
            ctx5.mamba_ssm_states[layer, mamba_idx] = layer + 100.0
        msa5.store_from_live_batch([slot5], [0])
        for layer in range(ctx5.num_mamba_layers):
            assert torch.allclose(
                ctx5.mamba_slot_allocator.conv_states[layer, slot5],
                torch.full_like(ctx5.mamba_slot_allocator.conv_states[layer, slot5], layer + 1.0),
            )

    @pytest.mark.internal
    def test_max_intermediate_states_per_step_formula(self):
        # The extraction buffers are sized by the tighter of two per-step bounds:
        #   token-based:   ceil(max_tokens / block_size) + 1
        #   request-based: MAX_INTERMEDIATE_OFFSETS_PER_REQUEST * max_requests
        import math

        from megatron.core.inference.contexts.attention_context.mamba_metadata import (
            MAX_INTERMEDIATE_OFFSETS_PER_REQUEST,
        )

        def token_based(ctx):
            return math.ceil(ctx.max_tokens / ctx.block_size_tokens)

        def request_based(ctx):
            return MAX_INTERMEDIATE_OFFSETS_PER_REQUEST * ctx.max_requests

        # Token-limited regime: many requests, so the token budget is tighter.
        ctx = self._mctx(block_size_tokens=256, max_tokens=2048)
        assert ctx.max_requests >= 3  # ensure this regime is actually token-limited
        expected = min(token_based(ctx), request_based(ctx))
        assert expected == token_based(ctx)  # token bound wins here
        assert ctx.max_mamba_intermediate_states_per_step == expected
        # The single value is shared everywhere it's consumed.
        assert isinstance(ctx.mamba_metadata, PrefixCachedMambaMetadata)
        assert ctx.mamba_metadata.max_intermediate_count == expected
        assert ctx.mamba_metadata.intermediate_ssm_out.shape[1] == expected

        # Request-limited regime: few requests but a large token budget, so
        # 3 * max_requests is the tighter bound. This is the case the token-only
        # formula over-allocated for (e.g. 1 request + 16384 tokens once reserved
        # 65 scratch slots a single request could never fill).
        ctx2 = self._mctx(block_size_tokens=256, max_tokens=2048, max_requests=2)
        expected2 = min(token_based(ctx2), request_based(ctx2))
        assert expected2 == request_based(ctx2)  # request bound wins here
        assert expected2 < token_based(ctx2)  # ...and it is strictly tighter
        assert ctx2.max_mamba_intermediate_states_per_step == expected2
        assert isinstance(ctx2.mamba_metadata, PrefixCachedMambaMetadata)
        assert ctx2.mamba_metadata.max_intermediate_count == expected2
        assert ctx2.mamba_metadata.intermediate_ssm_out.shape[1] == expected2

    @pytest.mark.internal
    def test_intermediate_count_bounded_by_token_budget(self):
        # Claim: a single engine step emits at most max_tokens / block_size Mamba
        # intermediate states, regardless of how many prefill requests it packs.
        # Fill the token budget with fresh multi-block prefills and confirm the
        # extracted count never exceeds the scratch buffer.
        bs = 256
        ctx = self._mctx(block_size_tokens=bs, max_tokens=2048, max_sequence_length=4096)
        budget = ctx.max_mamba_intermediate_states_per_step

        # Non-block-aligned 2.5-block prefills (each crosses a block boundary on a
        # mamba-chunk multiple -> one intermediate offset). Distinct content so
        # they never prefix-match one another.
        per_req = bs * 2 + bs // 2  # 640 tokens
        n = ctx.max_tokens // per_req
        assert n >= 2
        for i in range(n):
            ctx.add_request(
                self._req(ctx, self._prompt(per_req, offset=i * 100000), request_id=i + 1)
            )

        # Drive the step's metadata computation (populates intermediate_count).
        ctx.initialize_attention_state()
        ctx.transfer_bookkeeping_to_gpu()

        md = ctx.mamba_metadata
        # Extraction actually fired (guards against a silent no-op test)...
        assert md.intermediate_count > 0
        # ...and the packed step never exceeds the token-budget bound.
        assert md.intermediate_count <= budget
        assert md.intermediate_count == sum(md.per_request_intermediate_counts)

    @pytest.mark.internal
    def test_intermediate_count_fills_scratch_buffer(self):
        # Reviewer follow-up: drive a single step that consumes nearly the whole
        # scratch buffer (not just a few slots) and confirm it is never overrun.
        #
        # Realistic config: attention block_size=256, mamba_chunk_size=128. Since
        # 256 is a multiple of 128, a 256-aligned block boundary is also a mamba
        # chunk boundary (extractable); the mamba boundary at 128 is NOT a block
        # boundary, so it is never a candidate.
        #
        # Each request is a fresh 257-token prompt (one token past a block): it
        # crosses exactly one block boundary at token 256 -> exactly one
        # intermediate offset, while consuming ~one block of tokens. Packing the
        # token budget with these drives intermediate_count to max_tokens // 257,
        # close to the token-budget bound -- filling nearly every scratch slot,
        # unlike test_intermediate_count_bounded_by_token_budget (~1/3 of them).
        import math

        bs = 256
        ctx = self._mctx(block_size_tokens=bs, max_tokens=2048, max_sequence_length=4096)
        assert ctx.mamba_chunk_size == 128  # bs=256 is a multiple of mamba chunk 128
        budget = ctx.max_mamba_intermediate_states_per_step

        per_req = bs + 1  # 257: crosses the block boundary at bs=256 (a mamba-chunk multiple)
        n = ctx.max_tokens // per_req
        assert n >= 2
        assert n <= ctx.max_requests  # all packed into a single step
        for i in range(n):
            ctx.add_request(
                self._req(ctx, self._prompt(per_req, offset=i * 100000), request_id=i + 1)
            )

        ctx.initialize_attention_state()
        ctx.transfer_bookkeeping_to_gpu()

        md = ctx.mamba_metadata
        # Every request contributed exactly one intermediate offset...
        assert md.intermediate_count == n
        assert md.intermediate_count == sum(md.per_request_intermediate_counts)
        # ...the step never overruns the scratch buffer...
        assert md.intermediate_count <= budget
        # ...and it fills all but a small, *derived* deficit: the block-spillover
        # (per_req > bs, so fewer requests fit than there are blocks). n <=
        # max_requests forces the token-based bound, so budget == ceil(max_tokens / bs).
        assert budget == math.ceil(ctx.max_tokens / bs)
        expected_unfilled = math.ceil(ctx.max_tokens / bs) - n
        assert budget - md.intermediate_count == expected_unfilled

    @pytest.mark.internal
    def test_intermediate_offsets_use_configured_mamba_chunk_size(self):
        # Regression guard for the fix that reads mamba_chunk_size from the model
        # config instead of hardcoding 128 in compute_and_store_offsets.
        #
        # With a 64-token mamba chunk and 64-token blocks, a 65-token prompt's
        # block boundary at token 64 is a valid mamba-chunk multiple
        # (64 % 64 == 0), so its state must be extracted and cached. The old
        # hardcoded filter (64 % 128 != 0) would have wrongly skipped it, caching
        # nothing and leaving no resume point for a later turn.
        bs = 64
        ctx = self._mctx(
            mamba_config=self._mamba_config(mamba_chunk_size=64),
            block_size_tokens=bs,
            max_sequence_length=512,
        )
        assert ctx.mamba_chunk_size == 64
        md = ctx.mamba_metadata

        # Fresh 65-token prompt: crosses exactly the block boundary at token 64.
        ctx.add_request(self._req(ctx, self._prompt(bs + 1)))

        count = md._intermediate_counts_cpu[0].item()
        # The boundary at token 64 was recorded -- would be 0 under the old
        # hardcoded-128 filter, since 64 % 128 != 0.
        assert count == 1
        offsets = md._intermediate_offsets_cpu[0, :count].tolist()
        assert offsets == [bs]

    @pytest.mark.internal
    @pytest.mark.parametrize("shared_blocks", [3, 5])
    def test_kv_divergence_snapshot_in_continuation_chunk(self, shared_blocks):
        # A request snapshots its Mamba state where its prompt stops matching the KV
        # cache, so a sibling with the same prefix can resume there. When that point
        # falls in a continuation chunk, the snapshot must still land on it, although
        # the chunk matches only the blocks after those owned from earlier chunks.
        bs = 256
        ctx = self._mctx(block_size_tokens=bs)
        md = ctx.mamba_metadata

        # The producer caches KV for 6 blocks, but no Mamba state.
        producer = self._prompt(6 * bs)
        ctx.add_request(self._req(ctx, producer.clone()))

        # The consumer shares `shared_blocks` blocks with it, then diverges.
        junction = shared_blocks * bs
        prompt_len = 6 * bs + 64
        suffix = self._prompt(prompt_len - junction, offset=50000)
        req = self._req(ctx, torch.cat([producer[:junction], suffix]), request_id=2)

        # A first chunk of 2 blocks, as when the step's token budget is short, then
        # the engine's bookkeeping between chunks (the next chunk reuses the row).
        first_chunk = 2 * bs
        ctx.add_request(req, prefill_chunk_length=first_chunk)
        req.remaining_prompt_tokens = req.remaining_prompt_tokens[first_chunk:]
        req.finished_chunk_token_count += first_chunk
        ctx.total_request_count -= 1

        # The second chunk holds the junction.
        ctx.add_request(req, prefill_chunk_length=prompt_len - first_chunk)

        # Offsets are relative to the chunk start: the junction, then the last
        # complete block.
        count = md._intermediate_counts_cpu[1].item()
        offsets = md._intermediate_offsets_cpu[1, :count].tolist()
        assert offsets == [junction - first_chunk, 6 * bs - first_chunk]
        # The junction's snapshot goes on the block shared with the producer, which
        # a sibling with the same prefix matches.
        junction_block = md._intermediate_block_ids_cpu[1, 0].item()
        assert junction_block == ctx.request_to_kv_block_ids[0][shared_blocks - 1].item()


def _prompt_logprob_params(top_n=0):
    """Sampling params for a request that returns prompt log-probs."""
    return SamplingParams(
        num_tokens_to_generate=4,
        return_log_probs=True,
        skip_prompt_log_probs=False,
        top_n_logprobs=top_n,
    )


def _store_cached_prompt_logprobs(ctx, block_ids, prompt, *, first_block=0, top_n=0):
    """Cache every prompt row on `block_ids`, scoring source position `s` as `-s`."""
    bs = ctx.block_size_tokens
    sources = torch.arange(first_block * bs, (first_block + len(block_ids)) * bs)
    sources = sources[sources < len(prompt) - 1]
    scores = -sources.float().numpy()
    ctx.kv_block_allocator.store_prompt_logprobs(
        block_ids=np.array([block_ids[s // bs - first_block] for s in sources.tolist()]),
        slots=(sources % bs).numpy(),
        log_probs=scores,
        top_n_log_probs=np.tile(scores[:, None], (1, top_n)),
        top_n_token_ids=np.tile(sources.numpy()[:, None], (1, top_n)),
        next_token_ids=prompt[sources + 1].cpu().numpy(),
    )


class TestPromptLogprobCaching(PrefixCachingTestBase):
    """Prompt log-probs cached on KV blocks gate prefill skipping and fill skipped rows."""

    @pytest.mark.internal
    def test_skip_is_limited_to_blocks_with_cached_scores(self):
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        prompt = self._prompt(3 * bs + 2)
        ctx.add_request(self._req(ctx, prompt.clone()))
        blocks = self._block_ids(ctx, 0, 3)

        follower = self._req(ctx, prompt.clone(), 2, sampling_params=_prompt_logprob_params())
        plain = self._req(ctx, prompt.clone(), 3)
        assert len(ctx._compute_prefix_match(follower, len(prompt)).matched_block_ids) == 3
        # Without cached scores the KV is shared but every token is computed.
        assert ctx._compute_prefix_match(follower, len(prompt)).prefix_skip_tokens == 0
        assert ctx._compute_prefix_match(plain, len(prompt)).prefix_skip_tokens == 3 * bs

        _store_cached_prompt_logprobs(ctx, blocks[:2], prompt)
        assert ctx._compute_prefix_match(follower, len(prompt)).prefix_skip_tokens == 2 * bs
        _store_cached_prompt_logprobs(ctx, blocks[2:], prompt, first_block=2)
        assert ctx._compute_prefix_match(follower, len(prompt)).prefix_skip_tokens == 3 * bs

        ctx.add_request(follower)
        assert follower.num_cached_tokens == 3 * bs
        [(start, log_probs, top_n_values, top_n_ids)] = follower.cached_prompt_log_probs
        assert start == 0
        np.testing.assert_array_equal(log_probs, -np.arange(3 * bs, dtype=np.float32))
        assert top_n_values.shape == top_n_ids.shape == (3 * bs, 0)

    @pytest.mark.internal
    def test_top_n_and_next_token_gate_reuse(self):
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        prompt = self._prompt(3 * bs + 2)
        ctx.add_request(self._req(ctx, prompt.clone()))
        _store_cached_prompt_logprobs(ctx, self._block_ids(ctx, 0, 3), prompt, top_n=2)

        def skip(prompt_tokens, top_n):
            req = self._req(ctx, prompt_tokens, 9, sampling_params=_prompt_logprob_params(top_n))
            return ctx._compute_prefix_match(req, len(prompt_tokens)).prefix_skip_tokens

        assert skip(prompt.clone(), 1) == 3 * bs
        assert skip(prompt.clone(), 2) == 3 * bs
        assert skip(prompt.clone(), 3) == 0
        assert skip(prompt.clone(), MAX_CACHED_PROMPT_TOP_N_LOGPROBS + 1) == 0

        # Changing the first token of block 2 keeps blocks 0-1 matched, but block 1's
        # final row scored the old token, so only block 0's scores are reusable.
        diverged = prompt.clone()
        diverged[2 * bs] = 10_000
        assert skip(diverged, 0) == bs

    @pytest.mark.internal
    def test_capture_and_commit_cache_rows_on_their_blocks(self):
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        alloc = ctx.kv_block_allocator
        prompt = self._prompt(2 * bs + 3)
        req = self._req(ctx, prompt.clone(), sampling_params=_prompt_logprob_params(top_n=2))
        ctx.add_request(req)
        ctx.initialize_attention_state()
        blocks = self._block_ids(ctx, 0, 3)
        ref_counts = alloc.pc_state.block_ref_counts[blocks].clone()

        [write] = ctx.capture_prompt_logprob_writes()
        # The final row scores the first generated token, not a prompt token.
        assert write.num_rows == len(prompt) - 1
        np.testing.assert_array_equal(write.slots, np.arange(len(prompt) - 1) % bs)
        np.testing.assert_array_equal(
            write.block_ids, np.repeat(blocks, [bs, bs, len(prompt) - 1 - 2 * bs])
        )
        np.testing.assert_array_equal(write.next_token_ids, prompt[1:].cpu())
        # Blocks stay pinned until the rows are stored.
        assert torch.equal(alloc.pc_state.block_ref_counts[blocks], ref_counts + 1)

        rows = [-float(i) for i in range(len(prompt))]
        top_n = {
            0: [(torch.tensor([-0.5, -1.5]), torch.tensor([i, i + 1])) for i in range(len(prompt))]
        }
        ctx.commit_prompt_logprob_writes([write], [rows], top_n)
        assert torch.equal(alloc.pc_state.block_ref_counts[blocks], ref_counts)

        entries = [alloc.pc_state.block_prompt_logprobs[block_id] for block_id in blocks]
        assert entries[0].valid.all() and entries[1].valid.all()
        np.testing.assert_array_equal(np.flatnonzero(entries[2].valid), [0, 1])
        assert [entries[0].next_token_id, entries[1].next_token_id] == [
            int(prompt[bs]),
            int(prompt[2 * bs]),
        ]
        np.testing.assert_array_equal(entries[1].log_probs, -np.arange(bs, 2 * bs))
        np.testing.assert_array_equal(entries[1].top_n_token_ids[:, 0], np.arange(bs, 2 * bs))

        follower = self._req(ctx, prompt.clone(), 2, sampling_params=_prompt_logprob_params(1))
        assert ctx._compute_prefix_match(follower, len(prompt)).prefix_skip_tokens == 2 * bs

    @pytest.mark.internal
    def test_partial_chunk_caches_its_boundary_row(self):
        ctx = self._ctx(enable_chunked_prefill=True)
        bs = ctx.block_size_tokens
        alloc = ctx.kv_block_allocator
        prompt = self._prompt(2 * bs + 3)
        req = self._req(ctx, prompt.clone(), sampling_params=_prompt_logprob_params())
        ctx.add_request(req, prefill_chunk_length=bs)
        ctx.chunked_prefill_request_id = req.request_id
        ctx.initialize_attention_state()

        [write] = ctx.capture_prompt_logprob_writes()
        # A partial chunk's final row scores the next chunk's first prompt token.
        assert write.num_rows == bs
        assert int(write.next_token_ids[-1]) == int(prompt[bs])
        ctx.commit_prompt_logprob_writes([write], [[-float(i) for i in range(bs)]], None)

        entry = alloc.pc_state.block_prompt_logprobs[self._block_ids(ctx, 0, 1)[0]]
        assert entry.valid.all() and entry.next_token_id == int(prompt[bs])

    @pytest.mark.internal
    def test_cached_scores_share_their_block_lifetime(self):
        ctx = self._ctx(prefix_caching_eviction_policy=PrefixCachingEvictionPolicy.REF_ZERO)
        alloc = ctx.kv_block_allocator
        prompt = self._prompt(2 * ctx.block_size_tokens + 2)
        ctx.add_request(self._req(ctx, prompt.clone()))
        blocks = self._block_ids(ctx, 0, 2)
        _store_cached_prompt_logprobs(ctx, blocks, prompt)
        assert set(blocks) <= alloc.pc_state.block_prompt_logprobs.keys()

        # Ref-zero eviction deregisters the blocks, and their scores go with them.
        alloc.release_memory_blocks(torch.tensor(blocks[:1], dtype=torch.int32))
        assert blocks[0] not in alloc.pc_state.block_prompt_logprobs
        assert blocks[1] in alloc.pc_state.block_prompt_logprobs
        alloc.reset()
        assert not alloc.pc_state.block_prompt_logprobs

    @pytest.mark.internal
    @pytest.mark.parametrize(
        ("saved_state_blocks", "expected_skip_blocks"),
        [([0, 3], 1), ([0, 1, 3], 2), ([3], 0), ([], 0)],
    )
    def test_cached_scores_cap_mamba_restore(
        self, monkeypatch, saved_state_blocks, expected_skip_blocks
    ):
        ctx = self._ctx(
            mamba_config=self._mamba_config(),
            prefix_caching_mamba_gb=0.01,
            block_size_tokens=256,
            max_sequence_length=4096,
        )
        bs = ctx.block_size_tokens
        prompt = self._prompt(4 * bs + 2)
        ctx.add_request(self._req(ctx, prompt.clone()))
        blocks = self._block_ids(ctx, 0, 4)
        self._mamba_allocate_and_register(ctx, [blocks[i] for i in saved_state_blocks])
        # Only the first two blocks have cached scores.
        monkeypatch.setattr(
            ctx.kv_block_allocator, "match_prompt_logprob_blocks", lambda *args, **kwargs: 2
        )

        follower = self._req(ctx, prompt.clone(), 2, sampling_params=_prompt_logprob_params())
        match = ctx._compute_prefix_match(follower, len(prompt))
        assert len(match.matched_block_ids) == 4
        assert match.prefix_skip_tokens == expected_skip_blocks * bs


class TestMixedCachedAndFreshPrefill(PrefixCachingTestBase):

    def _setup_mixed_batch(self, model_type):
        """Set up mixed batch: req0 (decode), reqs 1-4 (mixed cached/fresh prefill).

        Uses 2-block + tail prompts so cached requests skip 2 full blocks and
        prefill only the tail, avoiding the single-token-chunk clamp while still
        producing distinct query lengths for cached vs fresh requests.
        """
        if model_type == "gpt":
            ctx = self._ctx(block_size_tokens=32)
        else:
            ctx = self._ctx(
                mamba_config=self._mamba_config(),
                prefix_caching_mamba_gb=0.01,
                block_size_tokens=256,
                max_sequence_length=4096,
            )
        bs = ctx.block_size_tokens
        tail = 5
        prompt_len = bs * 2 + tail

        prompt0 = self._prompt(prompt_len)
        req0 = self._req(ctx, prompt0.clone())
        ctx.add_request(req0)

        vocab_size = prompt_len + 50
        block_hash = req0.precomputed_block_hashes[0]

        if model_type == "hybrid":
            block_ids_0 = self._block_ids(ctx, 0, 2)
            for bid in block_ids_0:
                bh = ctx.kv_block_allocator.pc_state.block_hashes[bid].item()
                ctx.mamba_slot_allocator.register_block_hashes_batch([bid], [bh])

        ctx.request_kv_length_offsets[0] += prompt_len
        ctx.request_query_lengths[0] = 1
        ctx.request_last_kv_block_offset[0] = 0
        ctx.num_prefill_requests = 0
        ctx.active_token_count = 1
        ctx.token_to_input_ids[0] = 42
        ctx.token_to_pos_ids[0] = prompt_len
        ctx.token_to_request_idx[0] = 0

        req1 = self._req(ctx, prompt0.clone(), request_id=2)
        req2 = self._req(ctx, self._prompt(prompt_len, offset=50), request_id=3)
        req3 = self._req(ctx, prompt0.clone(), request_id=4)
        req4 = self._req(ctx, self._prompt(prompt_len, offset=40), request_id=5)

        if model_type == "hybrid":
            req1._mamba_num_matched_blocks = 2
            req2._mamba_num_matched_blocks = 0
            req3._mamba_num_matched_blocks = 2
            req4._mamba_num_matched_blocks = 0

        for r in [req1, req2, req3, req4]:
            ctx.add_request(r)

        return ctx, bs, tail, prompt_len, vocab_size, block_hash

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
    @pytest.mark.internal
    def test_mixed_batch(self, model_type):
        ctx, bs, tail, prompt_len, vocab_size, block_hash = self._setup_mixed_batch(model_type)

        # Cached requests (req1/req3) skip 2 full blocks → query_length == tail.
        # Fresh requests (req2/req4) have no match → query_length == prompt_len.
        cached_ql = tail
        fresh_ql = prompt_len

        # query lengths: decode=1, cached=tail, fresh=prompt_len
        assert ctx.request_query_lengths[0].item() == 1
        assert ctx.request_query_lengths[1].item() == cached_ql
        assert ctx.request_query_lengths[2].item() == fresh_ql
        assert ctx.request_query_lengths[3].item() == cached_ql
        assert ctx.request_query_lengths[4].item() == fresh_ql
        assert ctx.active_token_count == 1 + 2 * cached_ql + 2 * fresh_ql

        # last_token_logits
        ctx.initialize_attention_state()
        ctx.transfer_bookkeeping_to_gpu()
        logits = torch.randn(
            1, ctx.padded_active_token_count, vocab_size, device=torch.cuda.current_device()
        )
        result = ctx.last_token_logits(logits)
        assert result.shape == (5, vocab_size)

        # calculate_log_probs
        new_tokens = torch.randint(0, vocab_size, (5,), device=torch.cuda.current_device())
        log_probs_list, _ = ctx.calculate_log_probs(logits, new_tokens)
        assert len(log_probs_list) == 5
        assert len(log_probs_list[0]) == 1
        assert len(log_probs_list[1]) == cached_ql
        assert len(log_probs_list[2]) == fresh_ql
        assert len(log_probs_list[3]) == cached_ql
        assert len(log_probs_list[4]) == fresh_ql


class TestMatchedBlockWriteRedirect(PrefixCachingTestBase):
    """Tokens recomputed inside a hash-matched block must write to the dummy block.

    The matched block is shared with the request that cached it and already holds
    the correct KV for exactly those tokens, so `add_request` redirects their
    `token_to_block_idx` entries away from the real block.
    """

    @staticmethod
    def _write_targets(ctx, start, end):
        """Block ids this step will write KV to, for token slots [start, end)."""
        return ctx.token_to_block_idx[start:end].tolist()

    def _mctx(self, **kwargs):
        """Hybrid context with a Mamba state cache, so prefill skipping is possible."""
        defaults = dict(
            mamba_config=self._mamba_config(),
            prefix_caching_mamba_gb=0.01,
            block_size_tokens=256,
            max_sequence_length=4096,
        )
        defaults.update(kwargs)
        return self._ctx(**defaults)

    def _add_chunk(self, ctx, req, chunk_length=None):
        """Admit one prefill chunk; return the token slots it claimed.

        Mirrors the continuation bookkeeping the engine does between chunks:
        advance the prompt window and hand the same request row back to the
        next `add_request` call.
        """
        start = ctx.active_token_count
        ctx.add_request(req, prefill_chunk_length=chunk_length)
        end = ctx.active_token_count
        if chunk_length is not None:
            req.remaining_prompt_tokens = req.remaining_prompt_tokens[chunk_length:]
            req.finished_chunk_token_count += chunk_length
            # `update_requests` decrements this for a continuing chunked prefill so
            # the next chunk reuses the same request row.
            ctx.total_request_count -= 1
        return start, end

    @pytest.mark.internal
    def test_fully_cached_repeat_redirects_recomputed_block(self):
        """A fully cached repeat recomputes only its last token, whose write is redirected."""
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        dummy = ctx.kv_block_allocator.dummy_block_idx
        prompt = self._prompt(bs * 3)

        ctx.add_request(self._req(ctx, prompt.clone()))
        cached_blocks = self._block_ids(ctx, 0, 3)

        # Re-sending the prompt verbatim matches all 3 blocks. The last token is always
        # computed (it produces the logits), so the skip stops one token short.
        req2 = self._req(ctx, prompt.clone(), request_id=2)
        start, end = self._add_chunk(ctx, req2)
        assert end - start == 1
        assert ctx.request_kv_length_offsets[1].item() == bs * 3 - 1

        # That token lands in the matched third block, so its write is redirected.
        assert self._write_targets(ctx, start, end) == [dummy]
        # The block table is untouched: attention still reads the cached KV.
        assert self._block_ids(ctx, 1, 3) == cached_blocks

    @pytest.mark.internal
    def test_partial_match_redirects_only_matched_region(self):
        """A prompt that extends a cached prefix writes fresh blocks normally."""
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        dummy = ctx.kv_block_allocator.dummy_block_idx

        cached_prompt = self._prompt(bs * 2)
        ctx.add_request(self._req(ctx, cached_prompt.clone()))

        # Two cached blocks plus two fresh ones. The skip covers both matched
        # blocks exactly, so nothing is recomputed and nothing is redirected.
        extended = torch.cat([cached_prompt, self._prompt(bs * 2, offset=5000)])
        req2 = self._req(ctx, extended, request_id=2)
        start, end = self._add_chunk(ctx, req2)
        assert end - start == bs * 2
        assert ctx.request_kv_length_offsets[1].item() == bs * 2

        fresh_blocks = self._block_ids(ctx, 1, 4)[2:]
        assert dummy not in fresh_blocks
        targets = self._write_targets(ctx, start, end)
        assert targets == [fresh_blocks[0]] * bs + [fresh_blocks[1]] * bs

    @pytest.mark.internal
    def test_no_match_writes_every_token_to_a_real_block(self):
        """Control: with no prefix hit there is nothing to redirect."""
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        dummy = ctx.kv_block_allocator.dummy_block_idx

        ctx.add_request(self._req(ctx, self._prompt(bs * 2)))
        req2 = self._req(ctx, self._prompt(bs * 2, offset=9000), request_id=2)
        start, end = self._add_chunk(ctx, req2)

        assert end - start == bs * 2
        assert dummy not in self._write_targets(ctx, start, end)

    @pytest.mark.internal
    def test_hybrid_memory_only_redirects_all_matched_tokens(self):
        """Hybrid models share blocks without skipping prefill, so all writes redirect."""
        ctx = self._ctx(mamba_config=self._mamba_config())
        bs = ctx.block_size_tokens
        dummy = ctx.kv_block_allocator.dummy_block_idx
        prompt = self._prompt(bs * 3)
        assert ctx.is_hybrid_model

        ctx.add_request(self._req(ctx, prompt.clone()))
        cached_blocks = self._block_ids(ctx, 0, 3)

        # No Mamba budget here, so prefix_skip_tokens is 0: the whole prompt is
        # recomputed even though all 3 blocks were matched and shared.
        req2 = self._req(ctx, prompt.clone(), request_id=2)
        start, end = self._add_chunk(ctx, req2)
        assert end - start == bs * 3
        assert ctx.request_kv_length_offsets[1].item() == 0

        assert self._write_targets(ctx, start, end) == [dummy] * (bs * 3)
        assert self._block_ids(ctx, 1, 3) == cached_blocks

    @pytest.mark.parametrize("mamba_cached_blocks", [1, 3])
    @pytest.mark.internal
    def test_mamba_skip_shorter_than_kv_match_redirects_remainder(self, mamba_cached_blocks):
        """Mamba state, not the KV match, bounds the skip -- the rest is recomputed.

        With 1 of 3 blocks holding Mamba state the skip stops after that block; with
        all 3 it would leave a zero-token chunk, so it backs off to block 2. Either
        way the recomputed tokens land in KV blocks that were matched.
        """
        ctx = self._mctx()
        bs = ctx.block_size_tokens
        dummy = ctx.kv_block_allocator.dummy_block_idx
        prompt = self._prompt(bs * 3)

        ctx.add_request(self._req(ctx, prompt.clone()))
        cached_blocks = self._block_ids(ctx, 0, 3)
        self._mamba_allocate_and_register(ctx, cached_blocks[:mamba_cached_blocks])

        req2 = self._req(ctx, prompt.clone(), request_id=2)
        start, end = self._add_chunk(ctx, req2)

        skipped_blocks = 1 if mamba_cached_blocks == 1 else 2
        assert ctx.request_kv_length_offsets[1].item() == skipped_blocks * bs
        assert end - start == (3 - skipped_blocks) * bs

        assert self._write_targets(ctx, start, end) == [dummy] * (end - start)
        assert self._block_ids(ctx, 1, 3) == cached_blocks

    @pytest.mark.internal
    def test_unaligned_continuation_redirects_inherited_partial_block(self):
        """A chunk resuming mid-block must not write into it if it was matched too."""
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        dummy = ctx.kv_block_allocator.dummy_block_idx
        prompt = self._prompt(bs * 4)

        ctx.add_request(self._req(ctx, prompt.clone()))
        shared_blocks = self._block_ids(ctx, 0, 4)
        for value, block_id in enumerate(shared_blocks, start=1):
            ctx.memory_buffer[1, :, block_id] = value
        shared_values = ctx.memory_buffer[1, :, shared_blocks].clone()

        # Chunk 1 stops at token 40, i.e. 8 tokens into block 1, leaving
        # `finished_chunk_token_count` unaligned for chunk 2. Both blocks it spans
        # are matched, so the skip stops one token short and that token redirects.
        req2 = self._req(ctx, prompt.clone(), request_id=2)
        chunk1_length = bs + 8
        start1, end1 = self._add_chunk(ctx, req2, chunk_length=chunk1_length)
        assert end1 - start1 == 1
        assert req2.finished_chunk_token_count == chunk1_length
        assert req2.num_matched_prefix_blocks == 2
        assert self._write_targets(ctx, start1, end1) == [dummy]

        # Chunk 2 covers tokens [40, 128). The first 24 complete block 1 -- which
        # chunk 1 obtained by match and still shares with the first request -- so
        # they redirect alongside the 64 tokens in matched blocks 2-3.
        chunk2_length = bs * 4 - chunk1_length
        start2, end2 = self._add_chunk(ctx, req2, chunk_length=chunk2_length)
        assert end2 - start2 == chunk2_length
        assert ctx.request_kv_length_offsets[1].item() == chunk1_length
        assert req2.num_matched_prefix_blocks == 4

        assert self._write_targets(ctx, start2, end2) == [dummy] * chunk2_length
        # Every block this request holds is shared with the first request.
        for block_id in self._block_ids(ctx, 1, 4):
            assert ctx.kv_block_allocator.pc_state.block_ref_counts[block_id].item() == 2
        assert torch.equal(ctx.memory_buffer[1, :, shared_blocks], shared_values)


@pytest.mark.internal
@pytest.mark.parametrize("record_mamba_match", [False, True])
@pytest.mark.parametrize(
    "mamba_boundaries",
    [None, [], [2], [2, 6, 9]],
    ids=["memory_only", "snapshots_evicted", "earlier_snapshot", "later_snapshots"],
)
def test_hybrid_cached_continuation_preserves_recurrent_position(
    mamba_boundaries, record_mamba_match
):
    """KV reuse must not skip transitions in a continuation's live Mamba state."""
    ctx = object.__new__(DynamicInferenceContext)
    ctx.block_size_tokens = 256
    ctx.enable_prefix_caching = True
    ctx.enable_mtp_kv_cache = False
    ctx.is_hybrid_model = True
    hashes = list(range(1, 11))
    ctx.prefix_cache_registry = PrefixCacheRegistry()
    ctx.prefix_cache_registry.kv_hash_to_block_id = {h: h for h in hashes}
    ctx.kv_block_allocator = SimpleNamespace()
    if mamba_boundaries is None:
        ctx.mamba_slot_allocator = None
    else:
        ctx.prefix_cache_registry.mamba_hash_to_block_id = {h: h for h in mamba_boundaries}
        ctx.mamba_slot_allocator = SimpleNamespace()
    req = SimpleNamespace(
        finished_chunk_token_count=0,
        precomputed_block_hashes=hashes,
        sampling_params=SamplingParams(),
    )
    bs = ctx.block_size_tokens
    recurrent_position = 0

    for chunk_length in (4 * bs, 4 * bs, 2 * bs + 2):
        finished = req.finished_chunk_token_count
        match = ctx._compute_prefix_match(req, chunk_length, record_mamba_match=record_mamba_match)
        allocated = match.already_allocated_blocks
        required = match.overall_required_blocks
        assert match.matched_block_ids == hashes[allocated:required]
        assert match.num_blocks_from_pool == required - allocated - len(match.matched_block_ids)
        if finished == 0:
            # A valid first-chunk snapshot still permits its matching prefix skip.
            assert match.prefix_skip_tokens == (2 * bs if mamba_boundaries else 0)
            recurrent_position = match.prefix_skip_tokens
        else:
            # No Mamba restore occurs on continuation admission. Sharing KV must
            # not advance the logical position past uncomputed recurrent state.
            assert match.prefix_skip_tokens == 0
            assert match.effective_prefill_chunk_length == chunk_length
        recurrent_position += match.effective_prefill_chunk_length
        req.finished_chunk_token_count += chunk_length
        assert recurrent_position == req.finished_chunk_token_count


@pytest.mark.internal
def test_attention_only_cached_continuation_still_skips():
    """Attention-only continuations can still skip matching KV blocks."""
    ctx = object.__new__(DynamicInferenceContext)
    ctx.block_size_tokens = 256
    ctx.enable_prefix_caching = True
    ctx.enable_mtp_kv_cache = False
    ctx.is_hybrid_model = False
    ctx.mamba_slot_allocator = None
    hashes = list(range(1, 11))
    ctx.prefix_cache_registry = PrefixCacheRegistry()
    ctx.prefix_cache_registry.kv_hash_to_block_id = {h: h for h in hashes}
    ctx.kv_block_allocator = SimpleNamespace()
    req = SimpleNamespace(
        finished_chunk_token_count=4 * ctx.block_size_tokens,
        precomputed_block_hashes=hashes,
        sampling_params=SamplingParams(),
    )

    match = ctx._compute_prefix_match(req, 6 * ctx.block_size_tokens + 2)

    assert match.matched_block_ids == hashes[4:]
    assert match.num_blocks_from_pool == 1
    assert match.already_allocated_blocks == 4
    assert match.overall_required_blocks == 11
    assert match.prefix_skip_tokens == 6 * ctx.block_size_tokens
    assert match.effective_prefill_chunk_length == 2


@pytest.mark.internal
@pytest.mark.parametrize("pipeline_has_recurrent_layers", [False, True])
def test_attention_only_stage_of_hybrid_pipeline_skips_like_recurrent_stages(
    pipeline_has_recurrent_layers,
):
    """A stage without recurrent layers in a hybrid pipeline skips no prompt tokens.

    Its recurrent peers restore no Mamba state in memory-only mode, so every stage must
    recompute the whole prompt while still inheriting the matched KV blocks.
    """
    ctx = object.__new__(DynamicInferenceContext)
    ctx.block_size_tokens = 256
    ctx.enable_prefix_caching = True
    ctx.enable_mtp_kv_cache = False
    ctx.is_hybrid_model = False
    ctx.pipeline_has_recurrent_layers = pipeline_has_recurrent_layers
    ctx.mamba_slot_allocator = None
    hashes = list(range(1, 11))
    ctx.prefix_cache_registry = PrefixCacheRegistry()
    ctx.prefix_cache_registry.kv_hash_to_block_id = {h: h for h in hashes}
    ctx.kv_block_allocator = SimpleNamespace()
    req = SimpleNamespace(
        finished_chunk_token_count=0,
        precomputed_block_hashes=hashes,
        sampling_params=SamplingParams(),
    )
    chunk_length = 4 * ctx.block_size_tokens

    match = ctx._compute_prefix_match(req, chunk_length)

    assert match.matched_block_ids == hashes[:4]
    assert match.num_blocks_from_pool == 0
    if pipeline_has_recurrent_layers:
        assert match.prefix_skip_tokens == 0
        assert match.effective_prefill_chunk_length == chunk_length
    else:
        assert match.prefix_skip_tokens == chunk_length - 1
        assert match.effective_prefill_chunk_length == 1


def _make_cpu_mamba_slot_allocator(
    monkeypatch, *, total_blocks: int, max_slots: int
) -> MambaSlotAllocator:
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    # The allocator asserts the prefix-cached metadata with its scratch allocated.
    mamba_metadata = PrefixCachedMambaMetadata(
        max_requests=1, max_tokens=128, max_intermediate_count=1, d_conv=1
    )
    mamba_metadata.allocate_scratch_buffers(
        num_mamba_layers=1,
        conv_states_shape=(1,),
        ssm_states_shape=(1,),
        conv_states_dtype=torch.float32,
        ssm_states_dtype=torch.float32,
    )
    # The real (CPU-only) block state: the allocator reads its eviction policy,
    # ref counts, timestamps and hashes. Every block starts actively held.
    pc_state = PrefixCacheBlockState(total_blocks, PrefixCachingEvictionPolicy.LRU)
    pc_state.block_ref_counts.fill_(1)
    kv_allocator = SimpleNamespace(pool_size=total_blocks, pc_state=pc_state)
    context = SimpleNamespace(
        max_requests=1,
        max_mamba_intermediate_states_per_step=1,
        kv_block_allocator=kv_allocator,
        # A real context always sets these together (see
        # DynamicInferenceContext.__init__), and the allocator asserts the
        # alignment against whichever chunk size the model's SSM layers use.
        # Mamba-only values: a model whose SSM layers all chunk at 128 aligns at
        # 128, and carries no Gated Delta Product layers.
        mamba_chunk_size=128,
        ssm_chunk_alignment=128,
        gdp_num_householder=0,
        mamba_metadata=mamba_metadata,
    )
    return MambaSlotAllocator(
        context=context,
        max_slots=max_slots,
        num_mamba_layers=1,
        conv_states_shape=(1,),
        ssm_states_shape=(1,),
        conv_states_dtype=torch.float32,
        ssm_states_dtype=torch.float32,
        prefix_cache_registry=PrefixCacheRegistry(),
    )


def test_mamba_slot_allocation_failure_is_atomic(monkeypatch):
    allocator = _make_cpu_mamba_slot_allocator(monkeypatch, total_blocks=3, max_slots=2)
    allocator.allocate_slots_batch([0])
    block_to_slot_before = allocator.block_to_slot.clone()
    slot_to_block_before = allocator.slot_to_block.clone()
    free_count_before = allocator.free_count

    with pytest.raises(MambaSlotCapacityError, match="only 1 free or evictable"):
        allocator.allocate_slots_batch([1, 2])

    assert allocator.free_count == free_count_before
    assert torch.equal(allocator.block_to_slot, block_to_slot_before)
    assert torch.equal(allocator.slot_to_block, slot_to_block_before)


def test_mamba_lru_eviction_selects_only_requested_oldest_slots(monkeypatch):
    allocator = _make_cpu_mamba_slot_allocator(monkeypatch, total_blocks=6, max_slots=4)
    allocator.allocate_slots_batch([0, 1, 2, 3])
    allocator.context.kv_block_allocator.pc_state.block_ref_counts[:4] = 0
    allocator.context.kv_block_allocator.pc_state.block_timestamps[:4] = torch.tensor(
        [40, 10, 30, 20]
    )
    allocator.context.kv_block_allocator.pc_state.block_hashes[:4] = torch.tensor(
        [100, 101, 102, 103]
    )
    allocator.register_block_hashes_batch([0, 1, 2, 3], [100, 101, 102, 103])

    allocator.allocate_slots_batch([4, 5])

    assert allocator.block_to_slot.tolist()[1] == -1
    assert allocator.block_to_slot.tolist()[3] == -1


@pytest.mark.parametrize("max_slots", [0, 1])
def test_optional_mamba_checkpoint_commit_uses_available_capacity(monkeypatch, max_slots):
    allocator = _make_cpu_mamba_slot_allocator(monkeypatch, total_blocks=3, max_slots=max_slots)
    allocator._collect_commit_data = lambda: ([1], [0], [2], [0], [101, 102])
    copy_calls = []
    store_calls = []
    register_calls = []
    clear_calls = []
    allocator._copy_intermediate_to_cache = lambda *args: copy_calls.append(args)
    allocator.store_from_live_batch = lambda *args: store_calls.append(args)
    allocator.register_block_hashes_batch = lambda *args: register_calls.append(args)
    allocator.context.mamba_metadata.clear_intermediate_state = lambda ctx: clear_calls.append(True)

    allocator.commit_intermediate_states()

    expected_slot = 0 if max_slots else -1
    assert allocator.block_to_slot.tolist() == [-1, expected_slot, -1]
    assert copy_calls == ([([0], [0])] if max_slots else [])
    assert store_calls == ([([], [])] if max_slots else [])
    assert register_calls == ([([1], [101])] if max_slots else [])
    assert clear_calls == [True]


class TestMambaSlotAllocator(PrefixCachingTestBase):

    def _mctx(self, **kwargs):
        defaults = dict(
            mamba_config=self._mamba_config(),
            prefix_caching_mamba_gb=0.01,
            block_size_tokens=256,
            max_sequence_length=4096,
        )
        defaults.update(kwargs)
        return self._ctx(**defaults)

    @pytest.mark.internal
    def test_allocate_slots_batch(self):
        ctx = self._mctx()
        bs = ctx.block_size_tokens
        msa = ctx.mamba_slot_allocator

        # Basic batch: allocate 3 new slots, verify unique slots and mappings
        prompt = self._prompt(bs * 4)
        ctx.add_request(self._req(ctx, prompt.clone()))
        bids = self._block_ids(ctx, 0, 3)
        initial_free = msa.free_count
        slots = msa.allocate_slots_batch(bids)
        assert len(slots) == 3
        assert len(set(slots)) == 3  # all unique
        assert msa.free_count == initial_free - 3
        for bid, slot in zip(bids, slots):
            assert msa.block_to_slot[bid].item() == slot
            assert msa.slot_to_block[slot].item() == bid

        # Existing slots: same block_ids return same slots without consuming pool
        free_before = msa.free_count
        slots2 = msa.allocate_slots_batch(bids)
        assert slots2 == slots
        assert msa.free_count == free_before

        # Dedup: same block_id twice, only one free slot consumed
        ctx2 = self._mctx()
        ctx2.add_request(self._req(ctx2, self._prompt(bs * 2)))
        bid_new = self._block_ids(ctx2, 0, 1)[0]
        msa2 = ctx2.mamba_slot_allocator
        free_before2 = msa2.free_count
        dup_slots = msa2.allocate_slots_batch([bid_new, bid_new])
        assert dup_slots[0] == dup_slots[1]
        assert msa2.free_count == free_before2 - 1

        # Mixed: pre-allocated + new in one call
        ctx3 = self._mctx()
        ctx3.add_request(self._req(ctx3, self._prompt(bs * 3)))
        bids3 = self._block_ids(ctx3, 0, 3)
        msa3 = ctx3.mamba_slot_allocator
        pre_slot = msa3.allocate_slots_batch([bids3[0]])[0]
        free_before3 = msa3.free_count
        mixed_slots = msa3.allocate_slots_batch(bids3)
        assert mixed_slots[0] == pre_slot
        assert msa3.free_count == free_before3 - 2  # only 2 new

        # Eviction: exhaust free pool, verify eviction fires and returns valid slots.
        # Budget must cover the CUDA-graph extraction scratch (3 * max_requests
        # slots) plus the durable cache; a budget too small to fit the scratch now
        # raises (see test_mamba_cache_budget_too_small_raises).
        ctx4 = self._mctx(prefix_caching_mamba_gb=0.01)
        msa4 = ctx4.mamba_slot_allocator
        total_slots = msa4.max_slots
        ctx4.add_request(self._req(ctx4, self._prompt(bs * 4)))
        bids4 = self._block_ids(ctx4, 0, 4)
        # Allocate all available slots by filling the free pool
        fill_bids = bids4[: min(total_slots, 4)]
        fill_slots = msa4.allocate_slots_batch(fill_bids)
        assert len(fill_slots) == len(fill_bids)
        # If we can exhaust the pool, test eviction
        if total_slots <= 4:
            assert msa4.free_count == 0
            # Set ref counts to 0 so blocks are evictable
            for bid in fill_bids:
                ctx4.kv_block_allocator.pc_state.block_ref_counts[bid] = 0
            # Invalidate old slots, then reallocate to test eviction path
            for bid in fill_bids:
                msa4.invalidate_block(bid)
            evict_slots = msa4.allocate_slots_batch(fill_bids)
            assert len(evict_slots) == len(fill_bids)

    @pytest.mark.internal
    def test_commit_intermediate_states_batched(self):
        ctx = self._mctx(block_size_tokens=256)
        bs = ctx.block_size_tokens
        msa = ctx.mamba_slot_allocator
        alloc = ctx.kv_block_allocator
        metadata = ctx.mamba_metadata

        # Set up context with a prefill request that has block-aligned prompt
        prompt = self._prompt(bs * 3)
        req = self._req(ctx, prompt.clone())
        req._mamba_num_matched_blocks = 0
        ctx.add_request(req)

        # initialize_attention_state sets batch_dimensions and mamba metadata
        ctx.initialize_attention_state()

        # Determine prefill_start for this batch
        prefill_start = ctx.paused_request_count + ctx.batch_dimensions.decode_req_count
        ctx_idx = prefill_start  # first prefill request

        # Write known patterns to intermediate output buffers
        for layer in range(ctx.num_mamba_layers):
            metadata.intermediate_ssm_out[layer, 0] = layer + 1.0
            metadata.intermediate_conv_out[layer, 0] = layer + 100.0

        # Set up intermediate offsets: 1 intermediate at src_offset=0
        bid0 = ctx.request_to_kv_block_ids[ctx_idx][0].item()
        metadata._intermediate_block_ids_cpu[ctx_idx, 0] = bid0
        metadata._intermediate_offsets_cpu[ctx_idx, 0] = 128
        metadata._intermediate_counts_cpu[ctx_idx] = 1
        metadata._has_intermediates = True

        # Set metadata fields that would normally be set by _update_intermediate_offsets
        metadata.intermediate_count = 1
        metadata.per_request_intermediate_counts = [1]

        # Set up EOS block (block-aligned prompt)
        eos_bid = ctx.request_to_kv_block_ids[ctx_idx][2].item()
        metadata._eos_cache_block_id_cpu[ctx_idx] = eos_bid

        # Write known patterns to live mamba state for EOS copy
        mamba_idx = metadata.request_to_mamba_state_idx[ctx_idx].item()
        for layer in range(ctx.num_mamba_layers):
            ctx.mamba_conv_states[layer, mamba_idx] = layer + 200.0
            ctx.mamba_ssm_states[layer, mamba_idx] = layer + 300.0

        # Call the batched commit
        msa.commit_intermediate_states()

        # Verify intermediate state was copied to correct slot
        slot0 = msa.block_to_slot[bid0].item()
        assert slot0 >= 0
        for layer in range(ctx.num_mamba_layers):
            assert torch.allclose(
                msa.ssm_states[layer, slot0],
                torch.full_like(msa.ssm_states[layer, slot0], layer + 1.0),
            )
            assert torch.allclose(
                msa.conv_states[layer, slot0],
                torch.full_like(msa.conv_states[layer, slot0], layer + 100.0),
            )

        # Verify EOS state was copied from live buffer
        eos_slot = msa.block_to_slot[eos_bid].item()
        assert eos_slot >= 0
        for layer in range(ctx.num_mamba_layers):
            assert torch.allclose(
                msa.conv_states[layer, eos_slot],
                torch.full_like(msa.conv_states[layer, eos_slot], layer + 200.0),
            )
            assert torch.allclose(
                msa.ssm_states[layer, eos_slot],
                torch.full_like(msa.ssm_states[layer, eos_slot], layer + 300.0),
            )

        # Verify hash_to_block_id updated for valid hashes
        bid0_hash = alloc.pc_state.block_hashes[bid0].item()
        eos_hash = alloc.pc_state.block_hashes[eos_bid].item()
        if bid0_hash > 0:
            assert msa.registry.mamba_hash_to_block_id.get(bid0_hash) == bid0
        if eos_hash > 0:
            assert msa.registry.mamba_hash_to_block_id.get(eos_hash) == eos_bid

        # Verify _has_intermediates cleared
        assert not metadata._has_intermediates


class TestPerBlockRouting(PrefixCachingTestBase):
    """Tests for per-block routing storage and reconstruction."""

    @pytest.mark.internal
    def test_finished_checkpointed_request_reconstructs_full_routing(self):
        ctx = self._ctx()
        bs = ctx.block_size_tokens
        generated = [bs + 1, bs + 2, bs + 3, bs + 4]
        prompt = self._prompt(2 * bs)
        producer = self._req(ctx, prompt.clone(), request_id=99)
        ctx.add_request(producer)
        ctx.release_memory_blocks_from_request_indexes(torch.tensor([0]))
        request = self._req(
            ctx,
            prompt,
            request_id=0,
            sampling_params=SamplingParams(
                num_tokens_to_generate=4,
                termination_id=-1,
                return_log_probs=True,
                skip_prompt_log_probs=True,
            ),
        )
        ctx.add_request(request)
        assert request.num_cached_tokens == 2 * bs - 1
        engine = _StubEngine(ctx)
        future = engine._add_request(request)
        engine.waiting_request_ids.clear()
        record = engine.requests[request.request_id].record
        record.checkpoint()
        current = record[-1]
        current.generated_tokens = generated[:3]
        current.generated_log_probs = [-0.1, -0.2, -0.3]
        assert len(record.requests) == 2
        assert all(part.routing_indices is None for part in record.requests)

        block_ids = self._block_ids(ctx, 1, 2)
        block_ids += ctx.kv_block_allocator.allocate_memory_blocks(1).tolist()
        routing = np.arange(3 * bs * 4, dtype=np.int16).reshape(3 * bs, 2, 2)
        for block_idx, block_id in enumerate(block_ids):
            start = block_idx * bs
            ctx.kv_block_allocator.routing_replay.store_block_routing(
                block_id, np.arange(bs), routing[start : start + bs]
            )

        engine.finished_request_count = 0
        engine.evicted_request_count = 0
        engine.track_generated_token_events = False
        engine.num_speculative_tokens = 0
        engine.stop_word_being_finished_ids = set()
        active_ids, finished_requests = engine.post_process_requests(
            request_ids=torch.tensor([request.request_id]),
            finished_request_ids=torch.tensor([request.request_id]),
            evict_request_ids=torch.empty(0, dtype=torch.int64),
            step_time=0.0,
            sample=torch.tensor(generated[3:]),
            accepted_tokens=None,
            log_probs=[[-0.4]],
            consumed_chunked_prefill_request_id=-1,
            finished_routing_block_ids={request.request_id: block_ids},
        )

        expected = routing[: 2 * bs + 3]
        merged = finished_requests[0]
        assert active_ids == []
        assert len(finished_requests) == 1
        assert future.result() is merged
        assert merged.generated_tokens == generated
        assert merged.generated_log_probs == [-0.1, -0.2, -0.3, -0.4]
        assert merged.finish_reason == "length"
        engine.controller.terminating_token_ids.assert_called_with(-1, stop_token_ids=None)
        np.testing.assert_array_equal(current.routing_indices, expected)
        np.testing.assert_array_equal(merged.routing_indices, expected)
        assert merged.routing_indices.shape[0] == (
            len(merged.prompt_tokens) + len(merged.generated_tokens) - 1
        )

    @pytest.mark.internal
    def test_scatter_routing_to_blocks_uses_explicit_forward_layout(self):
        """A saved forward layout remains valid after context token rows change."""
        ctx = self._ctx()
        alloc = ctx.kv_block_allocator
        block_ids = alloc.allocate_memory_blocks(2).tolist()
        routing = np.arange(12, dtype=np.int16).reshape(3, 2, 2)
        routing_block_ids = np.array([block_ids[1], block_ids[0], block_ids[1]])
        routing_positions = np.array([2, 0, 1])

        ctx.token_to_block_idx[:3] = -1
        ctx.token_to_local_position_within_kv_block[:3] = -1
        alloc.routing_replay.scatter_routing_to_blocks(
            routing, routing_block_ids, routing_positions
        )

        assert np.array_equal(alloc.routing_replay.get_block_routing(block_ids[0])[0], routing[1])
        assert np.array_equal(alloc.routing_replay.get_block_routing(block_ids[1])[1], routing[2])
        assert np.array_equal(alloc.routing_replay.get_block_routing(block_ids[1])[2], routing[0])

    @pytest.mark.internal
    def test_store_and_get_block_routing(self):
        """Verify store_block_routing / get_block_routing round-trip."""
        ctx = self._ctx()
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        num_layers, topk = 4, 2

        # Allocate a block
        block_ids = alloc.allocate_memory_blocks(1)
        bid = block_ids[0].item()

        # Store routing for some positions
        positions = np.array([0, 1, 2])
        routing = np.random.randint(-100, 100, size=(3, num_layers, topk), dtype=np.int16)
        alloc.routing_replay.store_block_routing(bid, positions, routing)

        # Retrieve and verify
        stored = alloc.routing_replay.get_block_routing(bid)
        assert stored is not None
        assert isinstance(stored, np.ndarray)
        assert stored.shape == (bs, num_layers, topk)
        assert np.allclose(stored[:3], routing)
        # Remaining positions should be zero
        assert (stored[3:] == 0).all()

    @pytest.mark.internal
    def test_routing_cleared_on_allocate(self):
        """Routing data is cleared when a block is re-allocated."""
        ctx = self._ctx(enable_prefix_caching=False)
        alloc = ctx.kv_block_allocator

        # Allocate, store routing, release, re-allocate
        block_ids = alloc.allocate_memory_blocks(1)
        bid = block_ids[0].item()
        positions = np.array([0])
        routing = np.random.randint(-100, 100, size=(1, 4, 2), dtype=np.int16)
        alloc.routing_replay.store_block_routing(bid, positions, routing)
        assert alloc.routing_replay.get_block_routing(bid) is not None

        alloc.release_memory_blocks(block_ids)
        # After release, routing still present (persists until re-alloc)
        assert alloc.routing_replay.get_block_routing(bid) is not None

        # Re-allocate the same block
        new_ids = alloc.allocate_memory_blocks(1)
        new_bid = new_ids[0].item()
        # The re-allocated block should have routing cleared
        assert alloc.routing_replay.get_block_routing(new_bid) is None

    @pytest.mark.internal
    def test_routing_cleared_on_reset(self):
        """Routing data is cleared on allocator reset."""
        ctx = self._ctx()
        alloc = ctx.kv_block_allocator

        block_ids = alloc.allocate_memory_blocks(1)
        bid = block_ids[0].item()
        alloc.routing_replay.store_block_routing(
            bid, np.array([0]), np.random.randint(-100, 100, size=(1, 4, 2), dtype=np.int16)
        )
        assert alloc.routing_replay.get_block_routing(bid) is not None

        alloc.reset()
        assert alloc.routing_replay.get_block_routing(bid) is None
        assert not alloc.routing_replay.has_data()

    @pytest.mark.internal
    def test_routing_persists_through_deregister(self):
        """Routing data persists through block deregister (needed for reconstruction)."""
        ctx = self._ctx(prefix_caching_eviction_policy=PrefixCachingEvictionPolicy.REF_ZERO)
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens

        # Add a request so blocks get allocated and registered
        prompt = self._prompt(bs * 2)
        req = self._req(ctx, prompt)
        ctx.add_request(req)
        b0, b1 = self._block_ids(ctx, 0, 2)

        # Store routing for both blocks
        for bid in [b0, b1]:
            alloc.routing_replay.store_block_routing(
                bid, np.arange(bs), np.random.randint(-100, 100, size=(bs, 4, 2), dtype=np.int16)
            )

        # Release blocks (REF_ZERO deregisters immediately)
        blocks = ctx.request_to_kv_block_ids[0]
        valid_blocks = blocks[blocks >= 0]
        alloc.release_memory_blocks(valid_blocks)

        # Routing data should still be present
        assert alloc.routing_replay.get_block_routing(b0) is not None
        assert alloc.routing_replay.get_block_routing(b1) is not None

    @pytest.mark.internal
    def test_scatter_routing_to_blocks(self):
        """scatter_routing_to_blocks routes each token to its block/position."""
        ctx = self._ctx()
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        num_layers, topk = 4, 2

        # Token layout: fill block 0, write the first `partial` positions of
        # block 1, then two dummy-block tokens that must be skipped.
        b0, b1 = alloc.allocate_memory_blocks(2).tolist()
        dummy = alloc.dummy_block_idx
        partial = 3

        block_idx = [b0] * bs + [b1] * partial + [dummy] * 2
        local_pos = list(range(bs)) + list(range(partial)) + [0, 1]
        active_token_count = len(block_idx)

        block_ids = np.array(block_idx)
        positions = np.array(local_pos)

        # Distinct value per (token, layer, topk) so placement is verifiable.
        flat_routing = np.arange(active_token_count * num_layers * topk, dtype=np.int16).reshape(
            active_token_count, num_layers, topk
        )

        alloc.routing_replay.scatter_routing_to_blocks(flat_routing, block_ids, positions)

        # Every non-dummy token landed at block_idx[t][local_pos[t]].
        for t in range(active_token_count):
            if block_idx[t] == dummy:
                continue
            stored = alloc.routing_replay.get_block_routing(block_idx[t])
            assert stored is not None
            assert np.array_equal(stored[local_pos[t]], flat_routing[t])

        # Dummy-block tokens were skipped entirely.
        assert alloc.routing_replay.get_block_routing(dummy) is None

        # The untouched tail of block 1 stays zero.
        stored_b1 = alloc.routing_replay.get_block_routing(b1)
        assert (stored_b1[partial:] == 0).all()

    @pytest.mark.internal
    def test_reconstruct_routing_from_blocks(self):
        """Test reconstruction of routing indices from per-block storage."""
        ctx = self._ctx()
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        num_layers, topk = 4, 2

        # Allocate 3 blocks
        block_ids = alloc.allocate_memory_blocks(3)
        bids = block_ids.tolist()

        # Store routing for all positions in first two blocks (full)
        for bid in bids[:2]:
            alloc.routing_replay.store_block_routing(
                bid,
                np.arange(bs),
                np.arange(bs * num_layers * topk, dtype=np.int16).reshape(bs, num_layers, topk)
                + bid,
            )

        # Store routing for partial last block (e.g., 5 tokens)
        partial = 5
        alloc.routing_replay.store_block_routing(
            bids[2],
            np.arange(partial),
            np.arange(partial * num_layers * topk, dtype=np.int16).reshape(
                partial, num_layers, topk
            )
            + bids[2],
        )

        # total_routing_tokens = 2 full blocks + 5 partial = 2*bs + 5
        total_routing_tokens = 2 * bs + partial

        result = alloc.routing_replay.reconstruct_routing_from_blocks(bids, total_routing_tokens)

        assert result is not None
        assert isinstance(result, np.ndarray)
        assert result.shape == (total_routing_tokens, num_layers, topk)

        # Verify content: first block
        expected_b0 = (
            np.arange(bs * num_layers * topk, dtype=np.int16).reshape(bs, num_layers, topk)
            + bids[0]
        )
        assert np.allclose(result[:bs], expected_b0)

        # Verify content: partial last block
        expected_partial = (
            np.arange(partial * num_layers * topk, dtype=np.int16).reshape(
                partial, num_layers, topk
            )
            + bids[2]
        )
        assert np.allclose(result[2 * bs :], expected_partial)

    @pytest.mark.internal
    @pytest.mark.parametrize("token_offset", [-1, 0, 1])
    def test_reconstruct_requires_only_needed_blocks(self, token_offset):
        """Reconstruction fails only if a required block has no routing data.

        Args:
            token_offset: Number of required routing tokens beyond the first block.
        """
        ctx = self._ctx()
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens

        block_ids = alloc.allocate_memory_blocks(2)
        bids = block_ids.tolist()

        # Only store routing for the first block
        routing = np.arange(bs * 4 * 2, dtype=np.int16).reshape(bs, 4, 2)
        alloc.routing_replay.store_block_routing(bids[0], np.arange(bs), routing)

        total_routing_tokens = bs + token_offset
        result = alloc.routing_replay.reconstruct_routing_from_blocks(bids, total_routing_tokens)
        if token_offset > 0:
            assert result is None
        else:
            np.testing.assert_array_equal(result, routing[:total_routing_tokens])

    @pytest.mark.internal
    def test_routing_survives_prefix_match_lru(self):
        """In LRU mode, matched blocks' routing persists for the new request."""
        ctx = self._ctx(prefix_caching_eviction_policy=PrefixCachingEvictionPolicy.LRU)
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens

        # First request: 2 full blocks
        prompt = self._prompt(bs * 2)
        req1 = self._req(ctx, prompt, request_id=1)
        ctx.add_request(req1)
        b0, b1 = self._block_ids(ctx, 0, 2)

        # Store routing for both blocks
        routing_b0 = np.random.randint(-100, 100, size=(bs, 4, 2), dtype=np.int16)
        routing_b1 = np.random.randint(-100, 100, size=(bs, 4, 2), dtype=np.int16)
        alloc.routing_replay.store_block_routing(b0, np.arange(bs), routing_b0)
        alloc.routing_replay.store_block_routing(b1, np.arange(bs), routing_b1)

        # Release first request's blocks (LRU: blocks stay cached)
        blocks = ctx.request_to_kv_block_ids[0]
        valid_blocks = blocks[blocks >= 0]
        active_mask = torch.zeros(1, device=torch.cuda.current_device(), dtype=torch.int32)
        new_tokens = torch.tensor([100], device=torch.cuda.current_device())
        ctx.update_requests(active_mask, new_tokens)

        # Second request with same prefix should match
        req2 = self._req(ctx, prompt.clone(), request_id=2)
        ctx.add_request(req2)

        # The matched blocks should still have routing data
        assert alloc.routing_replay.get_block_routing(b0) is not None
        assert np.allclose(alloc.routing_replay.get_block_routing(b0), routing_b0)
        assert alloc.routing_replay.get_block_routing(b1) is not None
        assert np.allclose(alloc.routing_replay.get_block_routing(b1), routing_b1)


class TestPrefixCacheReuse(PrefixCachingTestBase):
    """Cross-request prefix reuse on hybrid (Mamba) models:

    - reset(preserve_prefix_cache=True) keeps the cache; a plain reset() clears it.
    - Per-context prefill token accounting (computed vs skipped).
    - Mamba state is extracted for the last complete block of a multi-chunk prompt.
    """

    @pytest.mark.internal
    @pytest.mark.parametrize("enable_mtp", [False, True])
    def test_reset_preserves_prefix_cache_when_requested(self, enable_mtp):
        # LRU + prefix caching enabled: reset(preserve_prefix_cache=True) keeps the
        # KV hash index (so an idle dummy_forward does not wipe cross-request reuse),
        # while a plain reset() clears it.
        ctx = self._ctx(
            enable_prefix_caching=True,
            num_speculative_tokens=2 if enable_mtp else 0,
            mtp_num_layers=1 if enable_mtp else None,
        )
        bs = ctx.block_size_tokens
        ctx.add_request(self._req(ctx, self._prompt(bs * 2)))
        cached = dict(ctx.kv_block_allocator.registry.kv_hash_to_block_id)
        assert len(cached) == 2
        next_tokens = ctx.kv_block_allocator.pc_state.block_mtp_next_token.clone()
        if enable_mtp:
            assert (next_tokens >= 0).any()

        ctx.reset(preserve_prefix_cache=True)
        assert ctx.kv_block_allocator.registry.kv_hash_to_block_id == cached  # preserved
        torch.testing.assert_close(
            ctx.kv_block_allocator.pc_state.block_mtp_next_token, next_tokens
        )

        ctx.reset()  # default: full reset
        assert len(ctx.kv_block_allocator.registry.kv_hash_to_block_id) == 0  # cleared
        assert (ctx.kv_block_allocator.pc_state.block_mtp_next_token == -1).all()

    @pytest.mark.internal
    @pytest.mark.parametrize("enable_prefix_caching", [False, True])
    @pytest.mark.parametrize("preserve_prefix_cache", [False, True])
    @pytest.mark.parametrize("preserve_counters", [False, True])
    def test_reset_counter_preservation_is_explicit(
        self, enable_prefix_caching, preserve_prefix_cache, preserve_counters
    ):
        """Counter preservation is independent of prefix-cache configuration."""
        ctx = self._ctx(buffer_size_gb=0.01, rounder=8, enable_prefix_caching=enable_prefix_caching)
        counter_values = {
            "step_count": 3,
            "prefix_cache_lru_clock": 4,
            "lifetime_prefill_token_count": 5,
            "async_sched_step_count": 6,
            "async_sched_compaction_step_count": 7,
        }
        for name, value in counter_values.items():
            setattr(ctx, name, value)
        ctx.total_request_count = 1
        ctx.active_token_count = 1
        ctx.request_ids[0] = 10

        ctx.reset(preserve_prefix_cache=preserve_prefix_cache, preserve_counters=preserve_counters)

        expected_counters = (
            counter_values if preserve_counters else dict.fromkeys(counter_values, 0)
        )
        assert {name: getattr(ctx, name) for name in counter_values} == expected_counters
        assert ctx.total_request_count == 0
        assert ctx.active_token_count == 0
        assert ctx.request_ids[0] == -1

    @pytest.mark.internal
    def test_prefill_computed_and_skipped_counters(self):
        # A second request that shares a cached prefix should skip that prefix's
        # prefill; the per-context counters must reflect computed vs skipped tokens.
        ctx = self._ctx(enable_prefix_caching=True)
        bs = ctx.block_size_tokens

        ctx.add_request(self._req(ctx, self._prompt(bs * 4), request_id=1))
        assert ctx.prefix_cache_prefill_skipped_tokens == 0
        assert ctx.prefix_cache_prefill_computed_tokens == bs * 4

        # request 2 shares the first 4 blocks, adds 2 new blocks
        req2 = self._req(ctx, self._prompt(bs * 6), request_id=2)
        _m = ctx._compute_prefix_match(req2, bs * 6)
        matched = _m.matched_block_ids
        prefix_skip = _m.prefix_skip_tokens
        assert len(matched) == 4 and prefix_skip == bs * 4
        ctx.add_request(req2)

        assert ctx.prefix_cache_prefill_skipped_tokens == bs * 4
        assert ctx.prefix_cache_prefill_computed_tokens == bs * 6  # 4bs + 2bs

    @pytest.mark.internal
    def test_mamba_extraction_covers_last_block_of_continuation_chunk(self):
        # For a non-block-aligned, multi-chunk prompt, the last complete block lies
        # in a continuation chunk. Extraction offsets are chunk-relative, so that
        # boundary's Mamba state is recorded when its chunk is scheduled.
        ctx = self._ctx(
            mamba_config=self._mamba_config(),
            prefix_caching_mamba_gb=0.01,
            block_size_tokens=256,
            max_sequence_length=4096,
        )  # mamba prefix caching enabled
        bs = ctx.block_size_tokens
        assert bs == 256

        prompt_len = bs * 3 + 64  # 3 complete blocks + a 64-token remainder
        req = self._req(ctx, self._prompt(prompt_len))
        ctx.add_request(req)  # populates request_to_kv_block_ids[0]
        overall_blocks = ctx.request_kv_block_counts[0].item()
        assert overall_blocks == 4  # ceil(832 / 256)

        # Simulate the continuation chunk that covers tokens [2*bs, prompt_len):
        # finished=2*bs, no prefix skip, the rest of the prompt as the chunk.
        req.finished_chunk_token_count = 2 * bs
        cont_chunk = prompt_len - 2 * bs
        ctx.mamba_metadata.compute_and_store_offsets(
            ctx,
            req,
            current_id=0,
            skip_tokens=0,
            prefill_chunk_length=cont_chunk,
            num_matched_blocks=0,
            matched_block_ids=[],
            overall_required_blocks=overall_blocks,
        )

        # last complete block boundary = 3*bs (768); chunk-relative offset = 768-512=256.
        last_aligned_abs = (prompt_len // bs) * bs
        expected_offset = last_aligned_abs - 2 * bs
        count = ctx.mamba_metadata._intermediate_counts_cpu[0].item()
        assert count >= 1
        recorded = ctx.mamba_metadata._intermediate_offsets_cpu[0, :count].tolist()
        assert expected_offset in recorded
        # the recorded boundary maps to the last complete block (index 2)
        idx = recorded.index(expected_offset)
        assert (
            ctx.mamba_metadata._intermediate_block_ids_cpu[0, idx].item()
            == ctx.request_to_kv_block_ids[0][last_aligned_abs // bs - 1].item()
        )

    @pytest.mark.internal
    def test_mamba_aligned_chunk_endpoint_commits_and_restores(self):
        # A block boundary exactly at a non-final chunk end is not an extractable
        # interior offset. Commit it from the live state, then prove that a
        # matching request skips to and restores that exact boundary.
        ctx = self._ctx(
            mamba_config=self._mamba_config(),
            prefix_caching_mamba_gb=0.01,
            block_size_tokens=256,
            max_sequence_length=4096,
        )
        bs = ctx.block_size_tokens
        prompt = self._prompt(2 * bs + 7)
        seed = self._req(ctx, prompt.clone())
        ctx.add_request(seed)
        msa = ctx.mamba_slot_allocator

        seed.finished_chunk_token_count = bs
        ctx.mamba_metadata.compute_and_store_offsets(
            ctx,
            seed,
            current_id=0,
            skip_tokens=0,
            prefill_chunk_length=bs,
            num_matched_blocks=0,
            matched_block_ids=[],
            overall_required_blocks=ctx.request_kv_block_counts[0].item(),
        )
        seed.finished_chunk_token_count = 0

        endpoint_block = ctx.request_to_kv_block_ids[0][1].item()
        assert ctx.mamba_metadata._intermediate_counts_cpu[0].item() == 0
        assert ctx.mamba_metadata._eos_cache_block_id_cpu[0].item() == endpoint_block

        ctx.initialize_attention_state()
        seed_mamba_idx = ctx.mamba_metadata.request_to_mamba_state_idx[0].item()
        ctx.mamba_conv_states[:, seed_mamba_idx].fill_(17)
        ctx.mamba_ssm_states[:, seed_mamba_idx].fill_(23)
        msa.commit_intermediate_states()

        endpoint_hash = seed.precomputed_block_hashes[1]
        endpoint_slot = msa.block_to_slot[endpoint_block].item()
        assert msa.registry.mamba_hash_to_block_id[endpoint_hash] == endpoint_block
        assert torch.all(msa.conv_states[:, endpoint_slot] == 17)
        assert torch.all(msa.ssm_states[:, endpoint_slot] == 23)

        follower = self._req(ctx, prompt.clone(), request_id=2)
        _m = ctx._compute_prefix_match(follower, len(prompt))
        matched = _m.matched_block_ids
        prefix_skip = _m.prefix_skip_tokens
        assert len(matched) == 2 and prefix_skip == 2 * bs
        ctx.add_request(follower)
        assert follower._mamba_num_matched_blocks == 2
        ctx.initialize_attention_state()

        follower_mamba_idx = ctx.mamba_metadata.request_to_mamba_state_idx[1].item()
        assert torch.all(ctx.mamba_conv_states[:, follower_mamba_idx] == 17)
        assert torch.all(ctx.mamba_ssm_states[:, follower_mamba_idx] == 23)


PREFIX_CACHE_CONTEXT_CASES = [
    pytest.param(feature, policy, id=f"{feature}-{policy.name.lower()}")
    for feature in (
        "exact-prefix",
        "partial-prefix",
        "missing-prefix",
        "concurrent-sharing",
        "mixed-cached-fresh",
    )
    for policy in (PrefixCachingEvictionPolicy.LRU, PrefixCachingEvictionPolicy.REF_ZERO)
]


class TestPrefixCachePolicyStressMatrix(PrefixCachingTestBase):
    """Exercise five context behaviors under both eviction policies and forced pressure."""

    def _apply_local_churn(self, ctx, producer, producer_blocks):
        """Exhaust the pool and make a new request recycle or evict producer blocks."""
        alloc = ctx.kv_block_allocator
        policy = alloc.pc_state.eviction_policy
        ctx.release_memory_blocks_from_request_indexes(torch.arange(ctx.total_request_count))

        if policy == PrefixCachingEvictionPolicy.LRU:
            cached_before = dict(alloc.registry.kv_hash_to_block_id)
            assert cached_before
            filler = alloc.allocate_memory_blocks(alloc.pool_avail)
            assert filler is not None and alloc.pool_avail == 0
        else:
            assert not alloc.registry.kv_hash_to_block_id
            assert all(
                alloc.pc_state.block_hashes[block_id].item() == -1 for block_id in producer_blocks
            )
            filler = alloc.allocate_memory_blocks(alloc.pool_avail)
            assert filler is not None and alloc.pool_avail == 0
            producer_tensor = torch.tensor(producer_blocks, dtype=torch.int32)
            assert set(producer_blocks) <= set(filler.tolist())
            alloc.release_memory_blocks(producer_tensor)
            assert alloc.pool_avail == len(producer_blocks)

        pressure = self._req(
            ctx, self._prompt(3 * ctx.block_size_tokens, offset=200_000), request_id=100
        )
        pressure_idx = ctx.total_request_count
        ctx.add_request(pressure)
        pressure_blocks = set(self._block_ids(ctx, pressure_idx, 3))

        if policy == PrefixCachingEvictionPolicy.LRU:
            evicted_ids = {
                block_id
                for block_hash, block_id in cached_before.items()
                if block_hash not in alloc.registry.kv_hash_to_block_id
            }
            assert pressure_blocks == evicted_ids
        else:
            assert pressure_blocks == set(producer_blocks)
            assert not any(
                block_hash in alloc.registry.kv_hash_to_block_id
                for block_hash in producer.precomputed_block_hashes
            )

    def _run_feature_probe(self, feature, policy):
        """Execute one sharing behavior, then force policy-specific allocator churn."""
        ctx = self._ctx(
            buffer_size_gb=0.001,
            rounder=1,
            max_requests=12,
            max_tokens=512,
            prefix_caching_eviction_policy=policy,
        )
        alloc = ctx.kv_block_allocator
        block_size = ctx.block_size_tokens
        prompt = self._prompt(3 * block_size)
        producer = self._req(ctx, prompt.clone())
        ctx.add_request(producer)
        producer_blocks = self._block_ids(ctx, 0, 3)
        if policy == PrefixCachingEvictionPolicy.LRU:
            ctx.release_memory_blocks_from_request_indexes(torch.tensor([0]))

        if feature == "exact-prefix":
            probe = self._req(ctx, prompt.clone(), request_id=2)
            _m = ctx._compute_prefix_match(probe, len(prompt))
            matched = _m.matched_block_ids
            skipped = _m.prefix_skip_tokens
            effective = _m.effective_prefill_chunk_length
            assert matched == producer_blocks
            assert skipped == 3 * block_size - 1 and effective == 1
            ctx.add_request(probe)
            assert probe.num_cached_tokens == skipped

        elif feature == "partial-prefix":
            partial = torch.cat((prompt[: 2 * block_size], self._prompt(block_size, offset=50_000)))
            probe = self._req(ctx, partial, request_id=2)
            matched = ctx._compute_prefix_match(probe, len(partial)).matched_block_ids
            assert matched == producer_blocks[:2]
            ctx.add_request(probe)
            assert probe.num_cached_tokens == 2 * block_size

        elif feature == "missing-prefix":
            probe = self._req(ctx, self._prompt(3 * block_size, offset=50_000), request_id=2)
            matched = ctx._compute_prefix_match(probe, 3 * block_size).matched_block_ids
            assert not matched
            ctx.add_request(probe)
            assert probe.num_cached_tokens == 0

        elif feature == "concurrent-sharing":
            for request_id in range(2, 5):
                ctx.add_request(self._req(ctx, prompt.clone(), request_id=request_id))
            expected_refs = 3 + int(policy == PrefixCachingEvictionPolicy.REF_ZERO)
            assert all(
                alloc.pc_state.block_ref_counts[block_id].item() == expected_refs
                for block_id in producer_blocks
            )
            ctx.release_memory_blocks_from_request_indexes(torch.tensor([1, 2, 3]))
            remaining_refs = int(policy == PrefixCachingEvictionPolicy.REF_ZERO)
            assert all(
                alloc.pc_state.block_ref_counts[block_id].item() == remaining_refs
                for block_id in producer_blocks
            )

        else:
            assert feature == "mixed-cached-fresh"
            cached = self._req(ctx, prompt.clone(), request_id=2)
            fresh = self._req(ctx, self._prompt(3 * block_size, offset=50_000), request_id=3)
            ctx.add_request(cached)
            ctx.add_request(fresh)
            assert ctx.request_query_lengths[1].item() == 1
            assert ctx.request_query_lengths[2].item() == 3 * block_size
            assert cached.num_cached_tokens == 3 * block_size - 1
            assert fresh.num_cached_tokens == 0

        self._apply_local_churn(ctx, producer, producer_blocks)

    @pytest.mark.internal
    @pytest.mark.parametrize("feature,policy", PREFIX_CACHE_CONTEXT_CASES)
    def test_context_policy_matrix(self, feature, policy):
        self._run_feature_probe(feature, policy)


# The TP=PP=EP=1 rows build one full model and need no other rank. The optimized-MoE row runs
# at one expert-parallel pair in
# tests/unit_tests/inference/isolated/two_rank/test_prefix_cache_ep2_pairwise.py.
PREFIX_CACHE_ENGINE_CASES = [
    pytest.param(
        dict(name="tp4-ref-zero", feature="tp", tp=4, policy=PrefixCachingEvictionPolicy.REF_ZERO),
        id="tp4-ref-zero",
    ),
    pytest.param(
        dict(name="pp4-lru", feature="pp", pp=4, policy=PrefixCachingEvictionPolicy.LRU),
        id="pp4-lru",
    ),
    pytest.param(
        dict(name="ep4-moe-lru", feature="moe", ep=4, policy=PrefixCachingEvictionPolicy.LRU),
        id="ep4-moe-lru",
    ),
    pytest.param(
        dict(name="gpt-chunked-lru", feature="chunked", policy=PrefixCachingEvictionPolicy.LRU),
        id="gpt-chunked-lru",
        marks=pytest.mark.single_rank,
    ),
    pytest.param(
        dict(
            name="gpt-fused-rope-ref-zero",
            feature="fused-rope",
            policy=PrefixCachingEvictionPolicy.REF_ZERO,
        ),
        id="gpt-fused-rope-ref-zero",
        marks=pytest.mark.single_rank,
    ),
    pytest.param(
        dict(name="mtp2-ref-zero", feature="mtp", policy=PrefixCachingEvictionPolicy.REF_ZERO),
        id="mtp2-ref-zero",
        marks=pytest.mark.single_rank,
    ),
    pytest.param(
        dict(
            name="hybrid-mamba-ref-zero",
            feature="mamba",
            model_provider="hybrid",
            policy=PrefixCachingEvictionPolicy.REF_ZERO,
        ),
        id="hybrid-mamba-ref-zero",
        marks=pytest.mark.single_rank,
    ),
    pytest.param(
        dict(
            name="hybrid-gdp-lru",
            feature="gdp",
            model_provider="hybrid",
            ssm_mixer="gdp",
            policy=PrefixCachingEvictionPolicy.LRU,
        ),
        id="hybrid-gdp-lru",
        marks=pytest.mark.single_rank,
    ),
]


class TestPrefixCacheRealEngineMatrix(DynamicInferenceEngineTestBase):
    """Run real model rows through cache hits, runtime feature paths, and KV pressure."""

    @classmethod
    def _build_inference_context(
        cls, test_config, transformer_config, requests, mamba_inference_state_config=None
    ):
        """Build the shared harness context with the row's cache eviction policy."""
        assert not requests
        if test_config.ssm_mixer == "gdp":
            assert mamba_inference_state_config is not None
            mamba_inference_state_config = replace(
                mamba_inference_state_config, ssm_states_dtype=torch.float32
            )
        return DynamicInferenceContext(
            model_config=transformer_config,
            inference_config=InferenceConfig(
                max_sequence_length=test_config.max_sequence_length,
                buffer_size_gb=test_config.context_buffer_size_gb,
                paused_buffer_size_gb=test_config.context_paused_buffer_size_gb,
                block_size_tokens=test_config.context_block_size_tokens,
                max_requests=test_config.context_max_requests,
                max_tokens=test_config.context_max_tokens,
                mamba_inference_state_config=mamba_inference_state_config,
                materialize_only_last_token_logits=(test_config.materialize_only_last_token_logits),
                enable_chunked_prefill=test_config.enable_chunked_prefill,
                async_sched_mode=test_config.async_sched_mode,
                enable_prefix_caching=test_config.enable_prefix_caching,
                prefix_caching_eviction_policy=test_config.prefix_caching_eviction_policy,
                prefix_caching_mamba_gb=(
                    0.2
                    if test_config.enable_prefix_caching
                    and mamba_inference_state_config is not None
                    else None
                ),
                use_flashinfer_fused_rope=test_config.use_flashinfer_fused_rope,
                num_speculative_tokens=test_config.num_speculative_tokens,
                sampling_backend="torch",
            ),
        )

    @staticmethod
    def _case_config(case, *, enable_prefix_caching):
        """Build a small real-engine configuration for one capability row."""
        block_size = 256  # FlashAttention paged KV blocks must be divisible by 256.
        prompt_length = 2 * block_size + 5
        feature = case["feature"]
        config = DynamicEngineTestConfig(
            num_requests=0,
            min_prompt_length=prompt_length,
            max_prompt_length=prompt_length,
            num_tokens_to_generate=4,
            max_sequence_length=(
                prompt_length + block_size + 16 if feature == "chunked" else prompt_length + 8
            ),
            context_buffer_size_gb=0.02,
            context_block_size_tokens=block_size,
            context_max_requests=32,
            context_max_tokens=block_size + 8 if feature == "chunked" else 4096,
            tensor_model_parallel_size=case.get("tp", 1),
            pipeline_model_parallel_size=case.get("pp", 1),
            expert_model_parallel_size=case.get("ep", 1),
            use_moe_layer_spec=feature == "moe",
            transformer_impl="inference_optimized" if case.get("optimized") else "local",
            model_provider=case.get("model_provider", "gpt"),
            ssm_mixer=case.get("ssm_mixer", "mamba"),
            enable_prefix_caching=enable_prefix_caching,
            enable_chunked_prefill=feature == "chunked",
            num_speculative_tokens=2 if feature == "mtp" else 0,
            materialize_only_last_token_logits=feature != "mtp",
            position_embedding_type=(
                "rope" if feature in ("fused-rope", "mtp") else "learned_absolute"
            ),
            # Use the smallest head width handled by FlashInfer's dedicated
            # cos/sin-cache RoPE kernel rather than its generic fallback.
            hidden_size=256 if feature == "fused-rope" else None,
            top_k=1,
        )
        config.prefix_caching_eviction_policy = case["policy"]
        config.use_flashinfer_fused_rope = feature == "fused-rope"
        return config

    @staticmethod
    def _make_request(context, request_id, prompt, enable_prefix_caching):
        """Build a deterministic request whose hashes are ready before scheduling."""
        return DynamicInferenceRequest(
            request_id=request_id,
            prompt_tokens=prompt,
            sampling_params=SamplingParams(
                num_tokens_to_generate=4,
                termination_id=-1,
                return_log_probs=True,
                # Chunked prefill currently emits one extra generated-top-N
                # entry for an intermediate chunk. This foundation owns
                # generated-logprob parity there; top-N remains covered by all
                # non-chunked rows.
                top_n_logprobs=0 if context.enable_chunked_prefill else 5,
                skip_prompt_log_probs=True,
                top_k=1,
            ),
            block_size_tokens=context.block_size_tokens,
            enable_prefix_caching=enable_prefix_caching,
        )

    @staticmethod
    def _install_runtime_witnesses(engine, feature, optimized=False):
        """Count calls on the feature path during the stressed engine run."""
        evidence = {
            "tp_reducing_forwards": 0,
            "pipeline_forwards": 0,
            "current_step": 0,
            "moe_dispatches": 0,
            "moe_request_ids": set(),
            "moe_dispatch_request_steps": set(),
            "moe_expert_steps": set(),
            "moe_combine_steps": set(),
            "moe_expert_backends": set(),
            "prefix_hit_steps": set(),
            "mtp_decode_request_batches": [],
            "fused_rope_calls": 0,
            "mamba_restores": 0,
            "gdp_prefills": 0,
        }
        model = engine.controller.inference_wrapped_model.model

        if feature == "mtp":
            controller = engine.controller
            context = engine.context
            original_mtp = controller._compute_serial_mtp_and_sample

            def traced_mtp(*args, **kwargs):
                active_start = context.paused_request_count
                decode_ids = context.request_ids[
                    active_start : active_start + context.num_decode_requests
                ].tolist()
                result = original_mtp(*args, **kwargs)
                evidence["mtp_decode_request_batches"].append(
                    tuple(int(request_id) for request_id in decode_ids if request_id >= 0)
                )
                return result

            controller._compute_serial_mtp_and_sample = traced_mtp

        if feature == "tp":

            def trace_tp_reduce(module, *_):
                assert torch.distributed.get_world_size(module.tp_group) > 1
                evidence["tp_reducing_forwards"] += 1

            for module in model.modules():
                if module.__class__.__name__ == "RowParallelLinear":
                    module.register_forward_pre_hook(trace_tp_reduce)

        if feature == "pp":
            wrapper = engine.controller.inference_wrapped_model
            original = wrapper.forward_pass_with_pipeline_parallel

            def traced_pipeline_forward(*args, **kwargs):
                assert wrapper.model_is_pipeline_parallel
                evidence["pipeline_forwards"] += 1
                return original(*args, **kwargs)

            wrapper.forward_pass_with_pipeline_parallel = traced_pipeline_forward

        if feature == "moe":
            instrumented_layers = 0
            for module in model.modules():
                if module.__class__.__name__ != "MoELayer":
                    continue
                original = module.dispatch

                def traced_moe_dispatch(*args, _module=module, _original=original, **kwargs):
                    dispatcher = _module.token_dispatcher
                    assert torch.distributed.get_world_size(dispatcher.ep_group) > 1
                    evidence["moe_dispatches"] += 1
                    active_request_ids = engine.context.request_ids[
                        engine.context.paused_request_count : engine.context.total_request_count
                    ]
                    evidence["moe_request_ids"].update(
                        request_id for request_id in active_request_ids.tolist() if request_id >= 0
                    )
                    evidence["moe_dispatch_request_steps"].update(
                        (evidence["current_step"], request_id)
                        for request_id in active_request_ids.tolist()
                        if request_id >= 0
                    )
                    return _original(*args, **kwargs)

                module.dispatch = traced_moe_dispatch
                instrumented_layers += 1
                if not optimized:
                    continue
                experts = module.experts
                original_expert = experts.forward

                def traced_expert(*args, _experts=experts, _original=original_expert, **kwargs):
                    routing_map = kwargs["routing_map"]
                    assert routing_map.shape[0] == args[0].shape[0]
                    evidence["moe_expert_steps"].add(evidence["current_step"])
                    evidence["moe_expert_backends"].add(
                        _experts.inference_grouped_gemm_backend.value
                    )
                    return _original(*args, **kwargs)

                experts.forward = traced_expert
                inference_dispatcher = module._inference_token_dispatcher
                original_combine = inference_dispatcher.token_combine

                def traced_combine(*args, _original=original_combine, **kwargs):
                    result = _original(*args, **kwargs)
                    evidence["moe_combine_steps"].add(evidence["current_step"])
                    return result

                inference_dispatcher.token_combine = traced_combine
            assert instrumented_layers > 0

        if feature == "fused-rope":
            context = engine.context
            original = context.apply_fused_qk_rotary_emb

            def traced_fused_rope(*args, **kwargs):
                assert context.use_flashinfer_fused_rope
                cos_sin_cache = args[2] if len(args) > 2 else kwargs["cos_sin_emb"]
                assert cos_sin_cache.is_cuda
                evidence["fused_rope_calls"] += 1
                return original(*args, **kwargs)

            context.apply_fused_qk_rotary_emb = traced_fused_rope

        if feature == "gdp":
            context = engine.context
            instrumented_mixers = 0
            for module in model.modules():
                if module.__class__.__name__ != "GatedDeltaProductMixer":
                    continue
                assert module.num_householder > 0
                original = module.ssm_prefill

                def traced_gdp_prefill(*args, _original=original, **kwargs):
                    metadata = context.mamba_metadata
                    assert metadata.gdp_chunk_indices is not None
                    assert metadata.gdp_chunk_indices_dp is not None
                    assert metadata.gdp_chunk_offsets is not None
                    evidence["gdp_prefills"] += 1
                    return _original(*args, **kwargs)

                module.ssm_prefill = traced_gdp_prefill
                instrumented_mixers += 1
            assert instrumented_mixers > 0

        if feature in {"mamba", "gdp"} and engine.context.mamba_slot_allocator is not None:
            allocator = engine.context.mamba_slot_allocator
            original = allocator.restore_to_live

            def traced_mamba_restore(*args, **kwargs):
                restored = original(*args, **kwargs)
                evidence["mamba_restores"] += int(restored)
                return restored

            allocator.restore_to_live = traced_mamba_restore

        return evidence

    @torch.inference_mode()
    def _run_engine_session(self, case, *, enable_prefix_caching):
        """Run three donor/follower/pressure waves through one real engine."""
        config = self._case_config(case, enable_prefix_caching=enable_prefix_caching)
        env = self._build_test_env(config)
        engine = env.engine
        context = engine.context
        allocator = context.kv_block_allocator
        engine.controller.tokenizer.detokenize = lambda tokens, **_: f"tok_{tokens[0]}"
        model = engine.controller.inference_wrapped_model.model
        if case["feature"] == "fused-rope":
            # The shared test model is CPU-initialized, while FlashInfer requires
            # its cos/sin cache on CUDA. Establish that kernel precondition here;
            # lazy cache migration is owned by the separate fused-RoPE fix.
            model.rotary_pos_emb.inv_freq = model.rotary_pos_emb.inv_freq.cuda()
            model.rotary_pos_emb_cache.clear()
            assert model.config.hidden_size // model.config.num_attention_heads == 64
        evidence = self._install_runtime_witnesses(engine, case["feature"], case.get("optimized"))
        pool_size = allocator.pool_size
        storage_size = context.memory_buffer.untyped_storage().nbytes()
        finished = {}
        wave_block_ids = []
        all_hashes = set()
        min_pool_avail = allocator.pool_avail
        saw_chunk = False
        max_mamba_matched_blocks = 0
        step_count = 0
        cached_request_ids = set()
        feature_seen_for_cached_request = False
        mtp_seen_for_cached_decode = False

        for cycle in range(3):
            block_size = context.block_size_tokens
            base = (
                torch.arange(
                    2 * block_size + 5, dtype=torch.int64, device=torch.cuda.current_device()
                )
                + cycle * 17
            ) % (config.vocab_size - 1)
            pressure = (base + 37) % (config.vocab_size - 1)

            # Cached execution normally needs three producer blocks, one
            # follower tail, and three divergent blocks. The chunked row gives
            # the follower a second tail block so the hit-bearing request must
            # itself continue prefill. Cache-off needs nine blocks normally and
            # ten for the extended chunked follower, though those requests run
            # serially under the chunk budget.
            target_allocatable = (
                8
                if enable_prefix_caching and config.enable_chunked_prefill
                else 7 if enable_prefix_caching or config.enable_chunked_prefill else 9
            )
            allocatable = allocator.get_allocatable_count()
            if allocatable > target_allocatable:
                filler = allocator.allocate_memory_blocks(allocatable - target_allocatable)
                assert filler is not None
            assert allocator.get_allocatable_count() == target_allocatable

            follower_prompt = base.clone()
            if case["feature"] == "chunked":
                follower_prompt = torch.cat((base, base[: block_size + 8]))
            requests = [
                self._make_request(
                    context, 3 * cycle, base, enable_prefix_caching=enable_prefix_caching
                ),
                self._make_request(context, 3 * cycle + 1, follower_prompt, enable_prefix_caching),
                self._make_request(context, 3 * cycle + 2, pressure, enable_prefix_caching),
            ]
            wave_ids = {request.request_id for request in requests}
            if enable_prefix_caching:
                for request in requests:
                    engine._add_request(request)
                    all_hashes.update(request.precomputed_block_hashes)
            else:
                engine._add_request(requests[0])
                if not config.enable_chunked_prefill:
                    engine._add_request(requests[2])

            baseline_follower_pending = not enable_prefix_caching
            hits_before = engine._prefix_cache_hits
            blocks_this_wave = set()
            while wave_ids - finished.keys():
                step_hits_before = engine._prefix_cache_hits
                cached_tokens_before = {
                    request.request_id: request.num_cached_tokens for request in requests
                }
                generated_before = {
                    request.request_id: len(request.generated_tokens) for request in requests
                }
                feature_key = {
                    "tp": "tp_reducing_forwards",
                    "pp": "pipeline_forwards",
                    "fused-rope": "fused_rope_calls",
                    "mamba": "mamba_restores",
                    "gdp": "gdp_prefills",
                }.get(case["feature"])
                feature_before = evidence[feature_key] if feature_key is not None else None
                mamba_restores_before = evidence["mamba_restores"]
                mtp_before = int(engine._spec_tokens_proposed_per_pos.sum())
                evidence["current_step"] = step_count + 1
                mtp_batch_count_before = len(evidence["mtp_decode_request_batches"])
                result = engine.step_modern()
                step_count += 1
                newly_cached_ids = {
                    request.request_id
                    for request in requests
                    if request.num_cached_tokens > cached_tokens_before[request.request_id]
                }
                if engine._prefix_cache_hits > step_hits_before:
                    assert newly_cached_ids
                    cached_request_ids.update(newly_cached_ids)
                    evidence["prefix_hit_steps"].add(step_count)
                    if feature_key is not None:
                        assert evidence[feature_key] > feature_before
                        if case["feature"] == "gdp":
                            assert evidence["mamba_restores"] > mamba_restores_before
                        feature_seen_for_cached_request = True
                    elif case["feature"] == "chunked":
                        assert any(
                            request.request_id in newly_cached_ids
                            and (
                                request.finished_chunk_token_count > 0
                                or context.chunked_prefill_request_id == request.request_id
                            )
                            for request in requests
                        )
                        feature_seen_for_cached_request = True

                # MTP intentionally starts after prefill, so its request-specific
                # witness belongs to a later decode step rather than the hit step.
                # Require the cached request to have entered decode before this step
                # and to be among the request IDs observed by the real MTP draft loop.
                mtp_after = int(engine._spec_tokens_proposed_per_pos.sum())
                if case["feature"] == "mtp" and mtp_after > mtp_before:
                    step_mtp_decode_batches = evidence["mtp_decode_request_batches"][
                        mtp_batch_count_before:
                    ]
                    mtp_seen_for_cached_decode |= any(
                        request.request_id in cached_request_ids
                        and any(request.request_id in batch for batch in step_mtp_decode_batches)
                        and generated_before[request.request_id] > 0
                        and len(request.generated_tokens) > generated_before[request.request_id]
                        for request in requests
                    )
                if baseline_follower_pending and (
                    not config.enable_chunked_prefill or context.chunked_prefill_request_id == -1
                ):
                    engine._add_request(requests[1])
                    if config.enable_chunked_prefill:
                        engine._add_request(requests[2])
                    baseline_follower_pending = False

                min_pool_avail = min(min_pool_avail, allocator.pool_avail)
                active_blocks = context.request_to_kv_block_ids[: context.total_request_count]
                blocks_this_wave.update(active_blocks[active_blocks >= 0].tolist())
                saw_chunk |= context.chunked_prefill_request_id != -1
                max_mamba_matched_blocks = max(
                    max_mamba_matched_blocks,
                    *(getattr(request, "_mamba_num_matched_blocks", 0) for request in requests),
                )
                for request in result["finished_requests"]:
                    finished[request.request_id] = request
                assert step_count < 256, f"{case['name']} did not converge"

            torch.cuda.synchronize()
            assert allocator.pool_size == pool_size
            assert context.memory_buffer.untyped_storage().nbytes() == storage_size
            assert context.total_request_count == 0
            assert allocator.get_active_used() == 0
            assert allocator.get_allocatable_count() == target_allocatable
            wave_block_ids.append(blocks_this_wave)
            if enable_prefix_caching:
                assert engine._prefix_cache_hits > hits_before
                if case["policy"] == PrefixCachingEvictionPolicy.REF_ZERO:
                    assert not allocator.registry.kv_hash_to_block_id
                    assert all(
                        allocator.pc_state.block_ref_counts[block_id].item() == 0
                        for block_id in blocks_this_wave
                    )

        assert len(finished) == 9
        if enable_prefix_caching:
            assert min_pool_avail == 0
            assert engine._prefix_cache_hits >= 3
            assert engine._prefix_cache_blocks_matched >= 6
            assert engine._prefix_coordination_waits >= 3
            if case["policy"] == PrefixCachingEvictionPolicy.LRU:
                assert all_hashes - allocator.registry.kv_hash_to_block_id.keys()
            else:
                assert all(
                    len(previous & current) >= 2
                    for previous, current in zip(wave_block_ids, wave_block_ids[1:])
                )
        else:
            assert engine._prefix_cache_hits == 0

        if enable_prefix_caching and case["feature"] == "moe":
            # Correlate live dispatcher request IDs with the cached follower.
            assert cached_request_ids & evidence["moe_request_ids"]
            feature_seen_for_cached_request = True

        if enable_prefix_caching and case.get("optimized"):
            # The optimized path must run dispatch, experts, and combine on a cache-hit step.
            cached_dispatch_steps = {
                step
                for step, request_id in evidence["moe_dispatch_request_steps"]
                if request_id in cached_request_ids
            }
            stressed_steps = (
                evidence["prefix_hit_steps"]
                & cached_dispatch_steps
                & evidence["moe_expert_steps"]
                & evidence["moe_combine_steps"]
            )
            assert stressed_steps
            assert evidence["moe_expert_backends"] == {
                model.config.inference_grouped_gemm_backend.value
            }

        for request in finished.values():
            request.finalize_text(engine.controller.tokenizer)
        return finished, {
            "saw_chunk": saw_chunk,
            "mtp_tokens_proposed": int(engine._spec_tokens_proposed_per_pos.sum()),
            "min_pool_avail": min_pool_avail,
            "max_mamba_matched_blocks": max_mamba_matched_blocks,
            "feature_seen_for_cached_request": feature_seen_for_cached_request,
            "mtp_seen_for_cached_decode": mtp_seen_for_cached_decode,
            **evidence,
        }

    @staticmethod
    def _assert_scalar_logprob_close(value, expected, *, rel=2e-2, abs=5e-2):
        """Compare one logprob while preserving matching non-finite results."""
        if np.isnan(value) or np.isnan(expected):
            assert np.isnan(value) and np.isnan(expected)
        else:
            assert value == pytest.approx(expected, rel=rel, abs=abs)

    @staticmethod
    def _assert_logprob_parity(cached_request, baseline_request):
        """Check generated and top-N logprobs against the cache-off run."""
        cached_logprobs = cached_request.generated_log_probs
        baseline_logprobs = baseline_request.generated_log_probs
        assert cached_logprobs is not None and baseline_logprobs is not None
        assert len(cached_logprobs) == len(cached_request.generated_tokens)
        np.testing.assert_allclose(cached_logprobs, baseline_logprobs, rtol=2e-2, atol=5e-2)

        cached_top_n = cached_request.generated_top_n_logprobs
        baseline_top_n = baseline_request.generated_top_n_logprobs
        if cached_request.sampling_params.top_n_logprobs == 0:
            assert not cached_top_n
            assert not baseline_top_n
            assert not cached_request.prompt_log_probs
            assert not cached_request.prompt_top_n_logprobs
            return
        assert cached_top_n is not None and baseline_top_n is not None
        assert len(cached_top_n) == len(cached_request.generated_tokens)
        for token, logprob, baseline_logprob, cached_values, baseline_values in zip(
            cached_request.generated_tokens,
            cached_logprobs,
            baseline_logprobs,
            cached_top_n,
            baseline_top_n,
        ):
            assert 0 < len(cached_values) <= 5
            assert len(cached_values) == len(baseline_values)
            cached_keys = set(cached_values)
            baseline_keys = set(baseline_values)
            for key in cached_keys & baseline_keys:
                TestPrefixCacheRealEngineMatrix._assert_scalar_logprob_close(
                    cached_values[key], baseline_values[key]
                )
            token_key = f"tok_{token}"
            assert token_key in cached_values
            assert token_key in baseline_values
            TestPrefixCacheRealEngineMatrix._assert_scalar_logprob_close(
                cached_values[token_key], logprob, abs=0.1
            )
            TestPrefixCacheRealEngineMatrix._assert_scalar_logprob_close(
                baseline_values[token_key], baseline_logprob, abs=0.1
            )

            cached_ranked = sorted(cached_values.values(), reverse=True)
            baseline_ranked = sorted(baseline_values.values(), reverse=True)
            np.testing.assert_allclose(cached_ranked, baseline_ranked, rtol=2e-2, atol=5e-2)
            if cached_keys != baseline_keys:
                cached_cutoff = cached_ranked[-1]
                baseline_cutoff = baseline_ranked[-1]
                for key in cached_keys - baseline_keys:
                    TestPrefixCacheRealEngineMatrix._assert_scalar_logprob_close(
                        cached_values[key], baseline_cutoff
                    )
                for key in baseline_keys - cached_keys:
                    TestPrefixCacheRealEngineMatrix._assert_scalar_logprob_close(
                        baseline_values[key], cached_cutoff
                    )

        assert not cached_request.prompt_log_probs
        assert not cached_request.prompt_top_n_logprobs

    @staticmethod
    def _assert_finite_completion(request):
        """Check completion and score validity without assuming batch-shape parity."""
        assert request.status == Status.COMPLETED
        assert len(request.generated_tokens) == 4
        assert all(
            0 <= token < DynamicEngineTestConfig.vocab_size for token in request.generated_tokens
        )

        generated_logprobs = request.generated_log_probs
        assert generated_logprobs is not None
        assert len(generated_logprobs) == len(request.generated_tokens)
        assert np.isfinite(np.asarray(generated_logprobs)).all()

        generated_top_n = request.generated_top_n_logprobs
        assert generated_top_n is not None
        assert len(generated_top_n) == len(request.generated_tokens)
        for token, logprob, values in zip(
            request.generated_tokens, generated_logprobs, generated_top_n
        ):
            assert 0 < len(values) <= request.sampling_params.top_n_logprobs
            assert np.isfinite(np.asarray(list(values.values()))).all()
            token_key = f"tok_{token}"
            assert token_key in values
            TestPrefixCacheRealEngineMatrix._assert_scalar_logprob_close(
                values[token_key], logprob, abs=0.1
            )

        assert not request.prompt_log_probs
        assert not request.prompt_top_n_logprobs

    @classmethod
    def _assert_top_n_logprobs_close(cls, actual, expected):
        """Compare top-N rows, allowing near-tied alternatives at the cutoff to swap."""
        assert len(actual) == len(expected)
        actual_ranked = sorted(actual.values(), reverse=True)
        expected_ranked = sorted(expected.values(), reverse=True)
        np.testing.assert_allclose(actual_ranked, expected_ranked, rtol=2e-2, atol=5e-2)
        actual_keys, expected_keys = set(actual), set(expected)
        for key in actual_keys & expected_keys:
            cls._assert_scalar_logprob_close(actual[key], expected[key])
        for key in actual_keys - expected_keys:
            cls._assert_scalar_logprob_close(actual[key], expected_ranked[-1])
        for key in expected_keys - actual_keys:
            cls._assert_scalar_logprob_close(expected[key], actual_ranked[-1])

    @staticmethod
    def _make_prompt_logprob_request(engine, request_id, prompt, top_n):
        return DynamicInferenceRequest(
            request_id=request_id,
            prompt_tokens=prompt.clone(),
            sampling_params=SamplingParams(
                num_tokens_to_generate=4,
                termination_id=-1,
                return_log_probs=True,
                skip_prompt_log_probs=False,
                top_n_logprobs=top_n,
                top_k=1,
            ),
            block_size_tokens=engine.context.block_size_tokens,
            enable_prefix_caching=engine.context.enable_prefix_caching,
        )

    @classmethod
    def _run_prompt_logprob_request(cls, engine, request_id, prompt, top_n):
        """Run one request to completion and return it with its prefill token cost."""
        request = cls._make_prompt_logprob_request(engine, request_id, prompt, top_n)
        computed_before = engine.context.lifetime_prefill_token_count
        engine._add_request(request)
        for _ in range(32):
            for output in engine.step_modern()["finished_requests"]:
                if output.request_id == request_id:
                    assert not request.cached_prompt_log_probs
                    cost = engine.context.lifetime_prefill_token_count - computed_before
                    return output, cost, request
        pytest.fail(f"prompt-logprob request {request_id} did not finish")

    @classmethod
    def _assert_prompt_logprob_parity(cls, actual, expected):
        assert actual.generated_tokens == expected.generated_tokens
        for field in ("prompt_log_probs", "generated_log_probs"):
            actual_values, expected_values = getattr(actual, field), getattr(expected, field)
            assert actual_values is not None and expected_values is not None
            np.testing.assert_allclose(actual_values, expected_values, rtol=2e-2, atol=5e-2)
        actual_rows, expected_rows = actual.prompt_top_n_logprobs, expected.prompt_top_n_logprobs
        assert actual_rows is not None and expected_rows is not None
        assert len(actual_rows) == len(expected_rows)
        for actual_row, expected_row in zip(actual_rows, expected_rows):
            cls._assert_top_n_logprobs_close(actual_row, expected_row)

    @classmethod
    def _check_prompt_logprob_cache(cls, case, prompt, oracle, chunked_donor, async_sched_mode):
        """Drive one cache engine through every reuse path against the cache-off oracle."""
        block_size = 256
        prompt_length = prompt.numel()
        run = cls._run_prompt_logprob_request

        cache_config = cls._case_config(case, enable_prefix_caching=True)
        cache_config.materialize_only_last_token_logits = False
        cache_config.enable_chunked_prefill = True
        cache_config.async_sched_mode = async_sched_mode
        if chunked_donor:
            cache_config.context_max_tokens = block_size + 8
        cache_env = cls._build_test_env(cache_config)
        engine = cache_env.engine
        assert engine.context.config.async_sched_mode == async_sched_mode
        engine.controller.tokenizer.detokenize = lambda tokens, **_: f"tok_{tokens[0]}"
        allocator = engine.context.kv_block_allocator

        donor, donor_cost, donor_request = run(engine, 10, prompt, 5)
        assert donor_cost == prompt_length
        assert (donor_request.finished_chunk_token_count > 0) == chunked_donor
        cls._assert_prompt_logprob_parity(donor, oracle[5])
        block_ids = [
            allocator.registry.kv_hash_to_block_id[block_hash]
            for block_hash in donor_request.precomputed_block_hashes
        ]
        entries = [allocator.pc_state.block_prompt_logprobs[block_id] for block_id in block_ids]
        assert len(entries) == 2
        assert all(entry.valid.all() and entry.top_n == 5 for entry in entries)
        assert [entry.next_token_id for entry in entries] == [
            int(prompt[block_size]),
            int(prompt[2 * block_size]),
        ]

        # Every prompt token but the last is cached, for hybrid models too: the
        # final cached row's target is recorded, so the Mamba state restores at
        # the block boundary instead of replaying the final block.
        expected_skipped = prompt_length - 1
        exact, exact_cost, _ = run(engine, 11, prompt, 5)
        cls._assert_prompt_logprob_parity(exact, oracle[5])
        assert (exact.num_cached_tokens, exact_cost) == (expected_skipped, 1)

        # Stage as the engine does: the payload keeps every prompt score, and the
        # offloaded reply omits them.
        payload = OffloadedRequestPayload.from_request(exact)
        assert payload.prompt_log_probs == exact.prompt_log_probs
        assert len(payload.prompt_log_probs) == prompt_length - 1
        stage_result = RequestPayloadStageResult({"prompt_logprob_test": True})
        reply = engine._serialize_finished_request(exact, stage_result)
        assert reply["payload_offloaded"] and reply["prompt_log_probs"] is None

        # A narrower top-N reuses the cached rows.
        narrower, narrower_cost, _ = run(engine, 12, prompt, 4)
        cls._assert_prompt_logprob_parity(narrower, oracle[4])
        assert (narrower.num_cached_tokens, narrower_cost) == (expected_skipped, 1)

        # Reuse survives memory pressure: pin the cached blocks and leave one free block.
        pinned = torch.tensor(block_ids, dtype=torch.int32)
        allocator.pc_state.block_ref_counts[pinned] += 1
        filler = None
        try:
            filler = allocator.allocate_memory_blocks(allocator.get_allocatable_count() - 1).clone()
            assert allocator.get_allocatable_count() == 1
            pressure, pressure_cost, _ = run(engine, 13, prompt, 4)
            cls._assert_prompt_logprob_parity(pressure, oracle[4])
            assert (pressure.num_cached_tokens, pressure_cost) == (expected_skipped, 1)
        finally:
            if filler is not None:
                allocator.release_memory_blocks(filler)
            allocator.release_memory_blocks(pinned)

        # Concurrent requests with different widths both match the cache-off run.
        for request in (
            cls._make_prompt_logprob_request(engine, 20, prompt, 5),
            cls._make_prompt_logprob_request(engine, 21, prompt, 4),
        ):
            engine._add_request(request)
        outputs = {}
        for _ in range(32):
            for output in engine.step_modern()["finished_requests"]:
                outputs[output.request_id] = output
            if outputs.keys() >= {20, 21}:
                break
        cls._assert_prompt_logprob_parity(outputs[20], oracle[5])
        cls._assert_prompt_logprob_parity(outputs[21], oracle[4])

        # A wider top-N recomputes the prompt and widens the cached rows.
        wider, wider_cost, _ = run(engine, 14, prompt, 6)
        cls._assert_prompt_logprob_parity(wider, oracle[6])
        assert (wider.num_cached_tokens, wider_cost) == (0, prompt_length)
        assert all(
            allocator.pc_state.block_prompt_logprobs[block_id].top_n == 6 for block_id in block_ids
        )
        rerun, rerun_cost, _ = run(engine, 15, prompt, 6)
        cls._assert_prompt_logprob_parity(rerun, oracle[6])
        assert (rerun.num_cached_tokens, rerun_cost) == (expected_skipped, 1)

    @pytest.mark.single_rank
    @pytest.mark.internal
    @pytest.mark.parametrize(
        ("model_provider", "chunked_donors"),
        [
            pytest.param("gpt", (True,), id="gpt"),
            pytest.param("hybrid", (True, False), id="hybrid"),
        ],
    )
    @torch.inference_mode()
    def test_prompt_logprob_reuse(self, model_provider, chunked_donors):
        """Cached prompt scores match a cache-off run while skipping the cached prefill.

        The cache-off oracle depends only on the model, so one oracle serves every donor
        shape and scheduling mode; each of those still builds its own cache engine.
        """
        if model_provider == "hybrid":
            skip_if_sequence_packing_not_available("mamba")
        Utils.initialize_model_parallel()
        self._clear_engine_runtime()
        try:
            case = {
                "name": f"{model_provider}-prompt-logprob-reuse",
                "feature": "mamba" if model_provider == "hybrid" else "base",
                "model_provider": model_provider,
                "policy": PrefixCachingEvictionPolicy.LRU,
            }
            prompt_length = 2 * 256 + 1
            prompt = torch.arange(prompt_length, device=torch.cuda.current_device()) % 99
            run = self._run_prompt_logprob_request

            oracle_config = self._case_config(case, enable_prefix_caching=False)
            oracle_config.materialize_only_last_token_logits = False
            oracle_config.async_sched_mode = AsyncScheduleMode.LEGACY
            oracle_env = self._build_test_env(oracle_config)
            oracle_env.engine.controller.tokenizer.detokenize = (
                lambda tokens, **_: f"tok_{tokens[0]}"
            )
            oracle_top5, oracle_cost, _ = run(oracle_env.engine, 0, prompt, 5)
            oracle_top4, _, _ = run(oracle_env.engine, 1, prompt, 4)
            oracle_top6, _, _ = run(oracle_env.engine, 2, prompt, 6)
            assert oracle_cost == prompt_length
            del oracle_env
            self._clear_engine_runtime()

            oracle = {5: oracle_top5, 4: oracle_top4, 6: oracle_top6}
            for chunked_donor in chunked_donors:
                for async_sched_mode in AsyncScheduleMode:
                    donor = "chunked" if chunked_donor else "unchunked"
                    with _labeled(f"{model_provider}-{donor}-{async_sched_mode.value}"):
                        self._check_prompt_logprob_cache(
                            case, prompt, oracle, chunked_donor, async_sched_mode
                        )
                    self._clear_engine_runtime()
        finally:
            DynamicInferenceContext.ROUNDER = 64
            DynamicInferenceContext.TOKEN_ROUNDER = 64
            DynamicInferenceContext.REQUEST_ROUNDER = 64
            Utils.destroy_model_parallel()
            self._clear_engine_runtime()

    @pytest.mark.single_rank
    @pytest.mark.internal
    @torch.inference_mode()
    def test_uncacheable_prompt_top_n_recomputes(self):
        """A top-N above the cache limit neither reads nor writes cached prompt scores."""
        Utils.initialize_model_parallel()
        self._clear_engine_runtime()
        try:
            case = {
                "name": "gpt-uncacheable-prompt-top-n",
                "feature": "base",
                "model_provider": "gpt",
                "policy": PrefixCachingEvictionPolicy.LRU,
            }
            prompt_length = 2 * 256 + 1
            prompt = torch.arange(prompt_length, device=torch.cuda.current_device()) % 99
            top_n = MAX_CACHED_PROMPT_TOP_N_LOGPROBS + 1
            run = self._run_prompt_logprob_request

            oracle_config = self._case_config(case, enable_prefix_caching=False)
            oracle_config.materialize_only_last_token_logits = False
            oracle_config.vocab_size = 128
            oracle_env = self._build_test_env(oracle_config)
            oracle_env.engine.controller.tokenizer.detokenize = (
                lambda tokens, **_: f"tok_{tokens[0]}"
            )
            oracle, _, _ = run(oracle_env.engine, 0, prompt, top_n)
            del oracle_env
            self._clear_engine_runtime()

            cache_config = self._case_config(case, enable_prefix_caching=True)
            cache_config.materialize_only_last_token_logits = False
            cache_config.vocab_size = 128
            engine = self._build_test_env(cache_config).engine
            engine.controller.tokenizer.detokenize = lambda tokens, **_: f"tok_{tokens[0]}"
            run(engine, 10, prompt, 5)
            allocator = engine.context.kv_block_allocator
            entries_before = dict(allocator.pc_state.block_prompt_logprobs)

            result, result_cost, _ = run(engine, 11, prompt, top_n)
            self._assert_prompt_logprob_parity(result, oracle)
            assert (result.num_cached_tokens, result_cost) == (0, prompt_length)
            assert allocator.pc_state.block_prompt_logprobs == entries_before
            assert all(len(row) == top_n for row in result.prompt_top_n_logprobs)
        finally:
            DynamicInferenceContext.ROUNDER = 64
            DynamicInferenceContext.TOKEN_ROUNDER = 64
            DynamicInferenceContext.REQUEST_ROUNDER = 64
            Utils.destroy_model_parallel()
            self._clear_engine_runtime()

    @staticmethod
    def _clear_engine_runtime():
        """Release per-row model and inference allocations before rebuilding."""
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def _run_engine_case(self, case):
        """Compare cache-on and cache-off output while asserting row activation."""
        self._clear_engine_runtime()
        try:
            cached, stats = self._run_engine_session(case, enable_prefix_caching=True)
            self._clear_engine_runtime()
            baseline, baseline_stats = self._run_engine_session(case, enable_prefix_caching=False)

            for request_id in range(9):
                cached_request = cached[request_id]
                baseline_request = baseline[request_id]
                if case["feature"] == "fused-rope":
                    self._assert_finite_completion(cached_request)
                    self._assert_finite_completion(baseline_request)
                assert cached_request.generated_tokens == baseline_request.generated_tokens
                assert cached_request.generated_text == baseline_request.generated_text
                assert len(cached_request.generated_tokens) == 4
                self._assert_logprob_parity(cached_request, baseline_request)

            assert stats["min_pool_avail"] == 0
            assert baseline_stats["min_pool_avail"] <= 1
            feature = case["feature"]
            if feature == "mtp":
                assert stats["mtp_seen_for_cached_decode"]
            else:
                assert stats["feature_seen_for_cached_request"]
            if feature == "tp":
                assert stats["tp_reducing_forwards"] > 0
            elif feature == "pp":
                assert stats["pipeline_forwards"] > 0
            elif feature == "moe":
                assert stats["moe_dispatches"] > 0
            elif feature == "chunked":
                assert stats["saw_chunk"]
            elif feature == "fused-rope":
                assert stats["fused_rope_calls"] > 0
                assert baseline_stats["fused_rope_calls"] > 0
            elif feature == "mamba":
                assert stats["max_mamba_matched_blocks"] > 0
                assert stats["mamba_restores"] > 0
            elif feature == "gdp":
                assert stats["max_mamba_matched_blocks"] > 0
                assert stats["mamba_restores"] > 0
                assert stats["gdp_prefills"] > 0
            else:
                assert feature == "mtp"
                assert stats["mtp_tokens_proposed"] > 0
        finally:
            self._clear_engine_runtime()

    @pytest.mark.internal
    @pytest.mark.parametrize("case", PREFIX_CACHE_ENGINE_CASES)
    def test_real_engine_stress_row(self, case):
        if case["feature"] in {"mamba", "gdp"}:
            skip_if_sequence_packing_not_available(case.get("ssm_mixer", "mamba"))
        if case["feature"] == "fused-rope":
            pytest.importorskip("flashinfer")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=case.get("tp", 1),
            pipeline_model_parallel_size=case.get("pp", 1),
            expert_model_parallel_size=case.get("ep", 1),
            expert_tensor_parallel_size=1,
        )
        try:
            self._run_engine_case(case)
        finally:
            reset_rounder()
            Utils.destroy_model_parallel()


class TestMtpPrefixCacheBackOff(PrefixCachingTestBase):
    """The MTP draft-KV back-off, driven through the real allocator and hash registry.

    The draft KV shares blocks with the main KV, but its entry at a block's final slot is
    f(h_p, emb(t_{p+1})) -- it consumes one token PAST the block, so that slot is not determined
    by the block's hash. `_compute_prefix_match` truncates at the first incompatible successor
    token. The request recomputes that suffix privately, keeping its descendants unregistered
    so the canonical cache retains chained ancestry.

    Nothing here is stubbed: real `add_request`, real block tables, real hash registration and
    ref counts. These contexts are non-hybrid, which is what makes `enable_mtp_kv_cache` true
    without a layer pattern (a hybrid MTP head would need `mtp_layer_type_list`).
    """

    def _mtp_ctx(self, **kwargs):
        ctx = self._ctx(num_speculative_tokens=2, mtp_num_layers=1, **kwargs)
        assert ctx.enable_mtp_kv_cache, "fixture must actually enable the MTP draft KV"
        return ctx

    @staticmethod
    def _diverging_pair(ctx, shared_blocks, tail_blocks=1):
        """Two prompts sharing `shared_blocks` full blocks then diverging."""
        bs = ctx.block_size_tokens
        shared = PrefixCachingTestBase._prompt(bs * shared_blocks)
        a = torch.cat([shared, PrefixCachingTestBase._prompt(bs * tail_blocks, offset=100_000)])
        b = torch.cat([shared, PrefixCachingTestBase._prompt(bs * tail_blocks, offset=900_000)])
        return a, b

    @staticmethod
    def _assert_hash_registry_is_injective(alloc):
        """No two live blocks may carry the same hash.

        This is the invariant the back-off could have broken. Deregistration pops
        `kv_hash_to_block_id` by HASH without checking which block it lands on, so two live
        blocks holding one hash means releasing either silently evicts the other's entry.
        """
        live = [
            b
            for b in range(alloc.pc_state.block_hashes.numel())
            if alloc.pc_state.block_hashes[b].item() != -1
        ]
        hashes = [alloc.pc_state.block_hashes[b].item() for b in live]
        assert len(hashes) == len(set(hashes)), f"duplicate hash across live blocks: {hashes}"
        for b in live:
            h = alloc.pc_state.block_hashes[b].item()
            assert alloc.registry.kv_hash_to_block_id[h] == b, (
                f"block {b} carries hash {h} but the map points at "
                f"{alloc.registry.kv_hash_to_block_id.get(h)}"
            )

    @pytest.mark.internal
    @pytest.mark.parametrize("with_prompt_scores", [False, True])
    def test_sibling_gives_up_the_last_matched_block(self, with_prompt_scores):
        ctx = self._mtp_ctx()
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        p_prompt, s_prompt = self._diverging_pair(ctx, shared_blocks=3)

        producer = self._req(ctx, p_prompt)
        ctx.add_request(producer)
        p_blocks = self._block_ids(ctx, 0, 4)
        sibling = self._req(ctx, s_prompt, request_id=2)
        if with_prompt_scores:
            _store_cached_prompt_logprobs(ctx, p_blocks[:3], p_prompt)
            sibling.sampling_params = _prompt_logprob_params()
            match = ctx._compute_prefix_match(sibling, len(s_prompt))
            # MTP gives up block 2; the scores of the inherited blocks are all reusable.
            assert match.backed_off_blocks == match.speculative_reserve_blocks == 1
            assert match.prefix_skip_tokens == 2 * bs
            assert match.num_blocks_from_pool == 3
        ctx.add_request(sibling)
        s_blocks = self._block_ids(ctx, 1, 4)
        if with_prompt_scores:
            assert sibling.num_cached_tokens == 2 * bs
            [(start, log_probs, _, _)] = sibling.cached_prompt_log_probs
            assert start == 0 and len(log_probs) == 2 * bs

        # Blocks 0-1 inherited; block 2 was matched but given up, so it is recomputed privately.
        assert s_blocks[:2] == p_blocks[:2]
        assert s_blocks[2] != p_blocks[2]
        assert alloc.pc_state.block_ref_counts[p_blocks[0]].item() == 2
        assert alloc.pc_state.block_ref_counts[p_blocks[1]].item() == 2
        assert alloc.pc_state.block_ref_counts[p_blocks[2]].item() == 1  # producer only
        assert alloc.pc_state.block_ref_counts[s_blocks[2]].item() == 1  # sibling only
        # The producer keeps the canonical hash; the recomputed copy stays private.
        assert (
            alloc.registry.kv_hash_to_block_id[producer.precomputed_block_hashes[2]] == p_blocks[2]
        )
        assert alloc.pc_state.block_hashes[s_blocks[2]].item() == -1
        self._assert_hash_registry_is_injective(alloc)

    @pytest.mark.internal
    def test_many_siblings_each_give_up_the_block_independently(self):
        """Every sibling recomputes privately; none of them takes over the hash."""
        ctx = self._mtp_ctx()
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        shared = self._prompt(bs * 3)

        producer = self._req(ctx, torch.cat([shared, self._prompt(bs, offset=100_000)]))
        ctx.add_request(producer)
        p_blocks = self._block_ids(ctx, 0, 4)

        private_blocks = []
        for i in range(2, 6):
            tail = self._prompt(bs, offset=100_000 * i)
            ctx.add_request(self._req(ctx, torch.cat([shared, tail]), request_id=i))
            blocks = self._block_ids(ctx, i - 1, 4)
            assert blocks[:2] == p_blocks[:2]
            private_blocks.append(blocks[2])

        # Each sibling's recomputed block is its own, and the hash never moved.
        assert len(set(private_blocks)) == len(private_blocks)
        assert p_blocks[2] not in private_blocks
        assert (
            alloc.registry.kv_hash_to_block_id[producer.precomputed_block_hashes[2]] == p_blocks[2]
        )
        assert alloc.pc_state.block_ref_counts[p_blocks[0]].item() == 5
        self._assert_hash_registry_is_injective(alloc)

    @pytest.mark.internal
    def test_no_back_off_without_the_mtp_kv_cache(self):
        """Regression guard: the cost is paid only when the draft plane actually exists."""
        ctx = self._ctx()
        assert not ctx.enable_mtp_kv_cache
        alloc = ctx.kv_block_allocator
        p_prompt, s_prompt = self._diverging_pair(ctx, shared_blocks=3)

        ctx.add_request(self._req(ctx, p_prompt))
        p_blocks = self._block_ids(ctx, 0, 4)
        ctx.add_request(self._req(ctx, s_prompt, request_id=2))
        s_blocks = self._block_ids(ctx, 1, 4)

        # All three matched blocks inherited, including the last.
        assert s_blocks[:3] == p_blocks[:3]
        assert alloc.pc_state.block_ref_counts[p_blocks[2]].item() == 2
        self._assert_hash_registry_is_injective(alloc)

    @pytest.mark.internal
    def test_back_off_draws_a_private_block_and_a_speculative_reserve(self):
        """The back-off gives up the last matched block and recomputes it privately.

        MTP draws two extra blocks here, and only two: the private recomputed copy, plus the
        speculative reserve that the draft loop writes into on the prefill step. These prompts
        are block-aligned, so the reserve always applies.
        """
        drawn = {}
        for mtp_on in (False, True):
            ctx = self._mtp_ctx() if mtp_on else self._ctx()
            alloc = ctx.kv_block_allocator
            p_prompt, s_prompt = self._diverging_pair(ctx, shared_blocks=3)
            ctx.add_request(self._req(ctx, p_prompt))
            avail = alloc.pool_avail
            ctx.add_request(self._req(ctx, s_prompt, request_id=2))
            drawn[mtp_on] = avail - alloc.pool_avail

        assert drawn[True] == drawn[False] + 2, (
            f"MTP drew {drawn[True]} blocks vs {drawn[False]} without it; expected exactly two "
            f"more (private recomputed block + speculative reserve)."
        )

    @pytest.mark.internal
    def test_a_single_matched_block_is_given_up_entirely(self):
        """Backing off below one block means inheriting nothing, not a negative count."""
        ctx = self._mtp_ctx()
        alloc = ctx.kv_block_allocator
        p_prompt, s_prompt = self._diverging_pair(ctx, shared_blocks=1, tail_blocks=1)

        ctx.add_request(self._req(ctx, p_prompt))
        p_blocks = self._block_ids(ctx, 0, 2)
        req2 = self._req(ctx, s_prompt, request_id=2)
        match = ctx._compute_prefix_match(req2, req2.remaining_prompt_length)
        assert match.matched_block_ids == []
        assert match.backed_off_blocks == 1
        assert match.prefix_skip_tokens == 0

        ctx.add_request(req2)
        s_blocks = self._block_ids(ctx, 1, 2)
        assert s_blocks[0] != p_blocks[0]
        self._assert_hash_registry_is_injective(alloc)

    @pytest.mark.internal
    def test_back_off_across_chunked_prefill_chunks(self):
        """A chunked sibling gives up one block once, not once per chunk."""
        ctx = self._mtp_ctx(enable_chunked_prefill=True)
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        p_prompt, s_prompt = self._diverging_pair(ctx, shared_blocks=3, tail_blocks=2)

        ctx.add_request(self._req(ctx, p_prompt))
        p_blocks = self._block_ids(ctx, 0, 5)

        sibling = self._req(ctx, s_prompt, request_id=2)
        # First chunk covers the matched region plus one block of divergence.
        first = ctx._compute_prefix_match(sibling, bs * 4)
        assert first.backed_off_blocks == 1
        assert len(first.matched_block_ids) == 2
        ctx.add_request(sibling, prefill_chunk_length=bs * 4)
        sibling.finished_chunk_token_count += bs * 4
        sibling.remaining_prompt_tokens = sibling.remaining_prompt_tokens[bs * 4 :]

        # The continuation chunk has nothing new to match, so nothing more is given up.
        second = ctx._compute_prefix_match(sibling, bs)
        assert second.matched_block_ids == []
        assert second.backed_off_blocks == 0

        s_blocks = self._block_ids(ctx, 1, 4)
        assert s_blocks[:2] == p_blocks[:2]
        assert s_blocks[2] != p_blocks[2]
        self._assert_hash_registry_is_injective(alloc)

    @staticmethod
    def _assert_chained_ancestry(alloc, *requests):
        for req in requests:
            for index, block_hash in enumerate(req.precomputed_block_hashes):
                if block_hash in alloc.registry.kv_hash_to_block_id:
                    assert all(
                        ancestor in alloc.registry.kv_hash_to_block_id
                        for ancestor in req.precomputed_block_hashes[:index]
                    ), "registered descendant has an orphaned ancestor"

    @pytest.mark.internal
    def test_admission_can_evict_declined_blocks_without_orphaning_descendants(self):
        """Availability and allocation agree even when all available blocks are cached."""
        ctx = self._mtp_ctx()
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        p_prompt, s_prompt = self._diverging_pair(ctx, shared_blocks=1, tail_blocks=2)
        producer = self._req(ctx, p_prompt)
        ctx.add_request(producer)
        ctx.release_memory_blocks_from_request_indexes(torch.tensor([0], dtype=torch.int32))
        held = alloc.allocate_memory_blocks(alloc.pool_avail).clone()
        assert alloc.pool_avail == 0
        assert int(alloc.get_evictable_block_count()) == 3

        # Two prompt blocks plus a speculative reserve need every evictable block.
        sibling = self._req(ctx, s_prompt[: 2 * bs], request_id=2)
        assert ctx._compute_prefix_match(sibling, len(sibling.prompt_tokens)).backed_off_blocks == 1
        assert all(ctx.check_availability(sibling))
        ctx.add_request(sibling)
        assert sibling.mtp_private_suffix_start == 0
        assert not alloc.registry.kv_hash_to_block_id
        assert all(alloc.pc_state.block_hashes[b].item() == -1 for b in self._block_ids(ctx, 1, 3))
        self._assert_chained_ancestry(alloc, producer, sibling)
        alloc.release_memory_blocks(held)

    @pytest.mark.internal
    @pytest.mark.parametrize("policy", list(PrefixCachingEvictionPolicy))
    def test_private_suffix_survives_producer_release_and_cache_eviction(self, policy):
        ctx = self._mtp_ctx(prefix_caching_eviction_policy=policy)
        alloc = ctx.kv_block_allocator
        p_prompt, s_prompt = self._diverging_pair(ctx, shared_blocks=3, tail_blocks=2)
        producer = self._req(ctx, p_prompt)
        sibling = self._req(ctx, s_prompt, request_id=2)
        ctx.add_request(producer)
        ctx.add_request(sibling)
        sibling_blocks = self._block_ids(ctx, 1, 5)
        assert sibling.mtp_private_suffix_start == 2
        assert all(alloc.pc_state.block_hashes[b].item() == -1 for b in sibling_blocks[2:])

        ctx.release_memory_blocks_from_request_indexes(torch.tensor([0], dtype=torch.int32))
        assert all(alloc.pc_state.block_ref_counts[b].item() == 1 for b in sibling_blocks)
        assert all(alloc.pc_state.block_hashes[b].item() == -1 for b in sibling_blocks[2:])
        self._assert_hash_registry_is_injective(alloc)
        self._assert_chained_ancestry(alloc, producer, sibling)
        # Lookup must never discover a descendant above a missing canonical parent.
        matched, _ = ctx._find_kv_match_count(sibling, 0, 5)
        assert matched[:2] == sibling_blocks[:2]
        assert len(matched) == (3 if policy == PrefixCachingEvictionPolicy.LRU else 2)

        held = alloc.allocate_memory_blocks(alloc.pool_avail).clone()
        evictable = int(alloc.get_evictable_block_count())
        if evictable:
            reclaimed = alloc.allocate_memory_blocks(evictable)
            assert reclaimed is not None
            assert len(reclaimed) == evictable
            alloc.release_memory_blocks(reclaimed)
        self._assert_chained_ancestry(alloc, producer, sibling)
        assert ctx._find_kv_match_count(sibling, 0, 5)[0] == sibling_blocks[:2]
        assert all(alloc.pc_state.block_ref_counts[b].item() == 1 for b in sibling_blocks)
        alloc.release_memory_blocks(held)

    @pytest.mark.internal
    @pytest.mark.parametrize("policy", list(PrefixCachingEvictionPolicy))
    @pytest.mark.parametrize("first_chunk_blocks", [0, 2])
    def test_nonaligned_chunk_keeps_completed_private_block_and_descendants_unregistered(
        self, policy, first_chunk_blocks
    ):
        ctx = self._mtp_ctx(enable_chunked_prefill=True, prefix_caching_eviction_policy=policy)
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        p_prompt, s_prompt = self._diverging_pair(
            ctx, shared_blocks=first_chunk_blocks + 1, tail_blocks=2
        )
        producer = self._req(ctx, p_prompt)
        sibling = self._req(ctx, s_prompt, request_id=2)
        ctx.add_request(producer)
        first_chunk_length = first_chunk_blocks * bs + bs // 2
        ctx.add_request(sibling, prefill_chunk_length=first_chunk_length)
        assert sibling.mtp_private_suffix_start == first_chunk_blocks
        private_block = self._block_ids(ctx, 1, first_chunk_blocks + 1)[-1]
        assert alloc.pc_state.block_hashes[private_block].item() == -1

        sibling.finished_chunk_token_count = first_chunk_length
        sibling.remaining_prompt_tokens = sibling.remaining_prompt_tokens[first_chunk_length:]
        ctx.total_request_count -= 1
        ctx.active_token_count = 0
        ctx.num_prefill_requests = 0
        ctx.add_request(sibling)

        blocks = self._block_ids(ctx, 1, len(s_prompt) // bs)
        assert blocks[first_chunk_blocks] == private_block
        assert all(alloc.pc_state.block_hashes[b].item() == -1 for b in blocks[first_chunk_blocks:])
        self._assert_hash_registry_is_injective(alloc)
        self._assert_chained_ancestry(alloc, producer, sibling)

    @pytest.mark.internal
    def test_later_chunks_cannot_inherit_beyond_a_private_ancestor(self):
        ctx = self._mtp_ctx(enable_chunked_prefill=True)
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        prompt = self._prompt(bs * 5)
        producer = self._req(ctx, prompt)
        ctx.add_request(producer)
        producer_blocks = self._block_ids(ctx, 0, 5)
        # Model a block whose boundary slot has not been filled by its producer yet.
        alloc.pc_state.block_mtp_next_token[producer_blocks[1]] = -1
        sibling = self._req(ctx, prompt.clone(), request_id=2)
        ctx.add_request(sibling, prefill_chunk_length=2 * bs)
        assert sibling.mtp_private_suffix_start == 1
        alloc.pc_state.block_mtp_next_token[producer_blocks[1]] = int(prompt[2 * bs])
        sibling.finished_chunk_token_count = 2 * bs
        sibling.remaining_prompt_tokens = sibling.remaining_prompt_tokens[2 * bs :]
        ctx.total_request_count -= 1
        ctx.active_token_count = 0
        ctx.num_prefill_requests = 0

        # Even after the original boundary becomes reusable, descendants stay private.
        match = ctx._compute_prefix_match(sibling, 3 * bs)
        assert match.matched_block_ids == []
        assert match.backed_off_blocks == 3
        ctx.add_request(sibling)
        sibling_blocks = self._block_ids(ctx, 1, 5)
        assert sibling_blocks[0] == producer_blocks[0]
        assert set(sibling_blocks[1:]).isdisjoint(producer_blocks)
        assert all(alloc.pc_state.block_hashes[b].item() == -1 for b in sibling_blocks[1:])
        self._assert_hash_registry_is_injective(alloc)
        self._assert_chained_ancestry(alloc, producer, sibling)

    @pytest.mark.internal
    @pytest.mark.parametrize("policy", list(PrefixCachingEvictionPolicy))
    @pytest.mark.parametrize("extra_tokens", [0, 1])
    def test_completing_an_inherited_block_preserves_its_successor(self, policy, extra_tokens):
        """Completing a shared block must not replace its producer's successor metadata."""
        ctx = self._mtp_ctx(enable_chunked_prefill=True, prefix_caching_eviction_policy=policy)
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        prompt = self._prompt(3 * bs)
        producer = self._req(ctx, prompt)
        ctx.add_request(producer)
        producer_blocks = self._block_ids(ctx, 0, 3)

        sibling = self._req(ctx, prompt.clone(), request_id=2)
        first_chunk_length = bs + bs // 2
        ctx.add_request(sibling, prefill_chunk_length=first_chunk_length)
        assert self._block_ids(ctx, 1, 2) == producer_blocks[:2]
        expected_next_token = int(prompt[2 * bs])
        assert alloc.pc_state.block_mtp_next_token[producer_blocks[1]].item() == expected_next_token

        sibling.finished_chunk_token_count = first_chunk_length
        sibling.remaining_prompt_tokens = sibling.remaining_prompt_tokens[first_chunk_length:]
        ctx.total_request_count -= 1
        ctx.active_token_count = 0
        ctx.num_prefill_requests = 0
        ctx.add_request(sibling, prefill_chunk_length=bs // 2 + extra_tokens)

        # The completion chunk may end before the successor. It must not mark the
        # producer's already-written boundary slot unknown or change its ancestry.
        assert alloc.pc_state.block_mtp_next_token[producer_blocks[1]].item() == expected_next_token
        assert alloc.pc_state.block_ref_counts[producer_blocks[1]].item() == 2
        self._assert_hash_registry_is_injective(alloc)
        self._assert_chained_ancestry(alloc, producer, sibling)
        consumer = self._req(ctx, prompt.clone(), request_id=3)
        match = ctx._compute_prefix_match(consumer, len(prompt))
        assert match.matched_block_ids == producer_blocks[:2]

    @pytest.mark.internal
    def test_a_recycled_block_carries_no_stale_lookahead_token(self):
        """Deregistration must clear the recorded token, or a reused block matches on it.

        `block_mtp_next_token` is the one piece of per-block state that decides whether a
        block's final draft slot is inheritable. If it survived recycling, a later request
        whose next token happened to equal the previous owner's would inherit a draft entry
        computed from unrelated hidden states.
        """
        ctx = self._mtp_ctx()
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        # Registration paths that do not record a successor token must fail closed.
        assert (alloc.pc_state.block_mtp_next_token == -1).all()

        ctx.add_request(self._req(ctx, self._prompt(bs * 3)))
        blocks = self._block_ids(ctx, 0, 3)
        # Block 0's successor is inside the prompt, so its slot was written and recorded.
        assert alloc.pc_state.block_mtp_next_token[blocks[0]].item() >= 0
        # The last block's successor is past the prompt: nothing paired it, so it stays -1.
        assert alloc.pc_state.block_mtp_next_token[blocks[2]].item() == -1

        alloc.pc_state.deregister_blocks(torch.tensor(blocks, dtype=torch.int32))

        for b in blocks:
            assert alloc.pc_state.block_mtp_next_token[b].item() == -1, (
                f"block {b} kept its lookahead token through deregistration; a request that "
                f"later allocates it could inherit a draft slot computed by its old owner."
            )

    @pytest.mark.internal
    def test_a_block_is_inheritable_only_once_its_boundary_slot_is_written(self):
        """A block completed at a chunk boundary is not inheritable until the next chunk.

        Its final draft slot pairs its last hidden with the FIRST token of the next chunk,
        which the boundary carry supplies. Recording that token when the block completes would
        advertise a slot nothing has written yet, so a request matching in between would
        inherit uninitialised draft KV.
        """
        ctx = self._mtp_ctx(enable_chunked_prefill=True)
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        prompt = self._prompt(bs * 3)

        r = self._req(ctx, prompt.clone(), request_id=1)
        ctx.add_request(r, prefill_chunk_length=bs)
        block0 = self._block_ids(ctx, 0, 1)[0]
        assert alloc.pc_state.block_mtp_next_token[block0].item() == -1, (
            "block 0 completed at the chunk boundary, so its final draft slot is unwritten "
            "until the next chunk pairs it; advertising a token now would be a lie."
        )

        # The next chunk supplies the token the carry pairs into that slot. `update_requests`
        # decrements the count so a continuation reuses its own row (see the note above
        # `current_id` in `add_request`); emulate that, or the chunk lands on a fresh row and
        # never sees the blocks it is continuing.
        r.finished_chunk_token_count += bs
        r.remaining_prompt_tokens = r.remaining_prompt_tokens[bs:]
        ctx.total_request_count -= 1
        ctx.add_request(r, prefill_chunk_length=bs)

        assert alloc.pc_state.block_mtp_next_token[block0].item() == int(prompt[bs]), (
            "after the chunk that pairs it, block 0's slot is real and must advertise the "
            "token it was computed against."
        )

    @staticmethod
    def _carry(meta, r):
        meta.carry_chunk_boundary(
            hidden=torch.zeros((1, 1, meta.hidden_size), device="cuda", dtype=meta.hidden_dtype),
            req_id=r.request_id,
            position=r.finished_chunk_token_count - 1,
        )

    @pytest.mark.internal
    def test_continuation_chunk_with_a_pending_carry_inherits_without_skipping(self):
        """A carry pending for this request means its next chunk takes NO prefix skip.

        The carry can only be consumed at `finished - 1`. Any skip moves the chunk's start past
        that position, and nothing can then write it -- the hidden for the skipped region was
        never computed by anyone able to pair it with the following token. The skip is block
        granular, so the chunk must start at `finished`. It still inherits the matched blocks
        that extend its run of inherited blocks: the commit pass keeps its writes out of them,
        and giving them up would make the rest of the prompt private, so later turns of the
        same session could never reuse it.
        """
        ctx = self._mtp_ctx(enable_chunked_prefill=True)
        alloc = ctx.kv_block_allocator
        bs = ctx.block_size_tokens
        meta = ctx.mtp_metadata
        prompt = self._prompt(bs * 5)

        # Publish the canonical chain first.
        ctx.add_request(self._req(ctx, prompt[: bs * 4].clone(), request_id=2))
        r = self._req(ctx, prompt.clone(), request_id=1)
        ctx.add_request(r, prefill_chunk_length=bs * 2)
        assert r.num_matched_prefix_blocks == 2
        r.finished_chunk_token_count += bs * 2
        r.remaining_prompt_tokens = r.remaining_prompt_tokens[bs * 2 :]

        # Without a carry the continuation chunk would take the match and skip it.
        assert not meta.chunk_boundary_valid
        with_skip = ctx._compute_prefix_match(r, bs * 3)
        assert with_skip.prefix_skip_tokens > 0
        assert with_skip.matched_block_ids

        # With a carry pending for THIS request, the same blocks are inherited but not skipped,
        # so the chunk starts at `finished` and the seam stays writable.
        self._carry(meta, r)
        match = ctx._compute_prefix_match(r, bs * 3)
        assert match.matched_block_ids == with_skip.matched_block_ids
        assert match.backed_off_blocks == with_skip.backed_off_blocks
        assert match.prefix_skip_tokens == 0

        # The seam lands exactly where the carry describes.
        off = r.finished_chunk_token_count + match.prefix_skip_tokens
        assert meta.take_chunk_boundary(req_id=r.request_id, seam_position=off - 1) is not None

        # Admitting the chunk extends the inherited run (which the commit pass keeps its draft
        # writes out of) and keeps the rest of the prompt registrable.
        self._carry(meta, r)
        ctx.total_request_count -= 1
        ctx.active_token_count = 0
        ctx.num_prefill_requests = 0
        ctx.add_request(r)
        inherited = 2 + len(match.matched_block_ids)
        assert r.num_matched_prefix_blocks == inherited
        assert ctx.mtp_metadata.request_matched_prefix_blocks[ctx.total_request_count - 1] == (
            inherited
        )
        self._assert_hash_registry_is_injective(alloc)
        self._assert_chained_ancestry(alloc, r)

    @pytest.mark.internal
    def test_continuation_chunk_with_a_carry_after_a_gap_gives_up_its_whole_match(self):
        """Matches that do not extend the inherited run are shared blocks the commit pass would
        write into (it only protects the leading run), so they are all given up."""
        ctx = self._mtp_ctx(enable_chunked_prefill=True)
        bs = ctx.block_size_tokens
        meta = ctx.mtp_metadata
        prompt = self._prompt(bs * 5)
        r = self._req(ctx, prompt.clone(), request_id=1)
        # Nothing is cached yet, so the first chunk computes its blocks itself.
        ctx.add_request(r, prefill_chunk_length=bs * 2)
        assert r.num_matched_prefix_blocks == 0
        r.finished_chunk_token_count += bs * 2
        r.remaining_prompt_tokens = r.remaining_prompt_tokens[bs * 2 :]
        # Model a later block that some other request cached meanwhile.
        alloc = ctx.kv_block_allocator
        [block] = alloc.allocate_memory_blocks(1).tolist()
        alloc.register_kv_block_hashes(
            [block], [r.precomputed_block_hashes[2]], [r.precomputed_block_hashes[1]]
        )
        alloc.pc_state.block_mtp_next_token[block] = int(prompt[3 * bs])

        assert ctx._compute_prefix_match(r, bs * 3).matched_block_ids == [block]
        self._carry(meta, r)
        match = ctx._compute_prefix_match(r, bs * 3)
        assert match.matched_block_ids == []
        assert match.backed_off_blocks == 1
        assert match.prefix_skip_tokens == 0
