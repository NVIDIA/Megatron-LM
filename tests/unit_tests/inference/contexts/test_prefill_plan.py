# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Tests that planning a prompt in one context and placing it in another matches
`add_request`."""

import pytest
import torch

from tests.unit_tests.inference.contexts.test_dynamic_prefix_caching import PrefixCachingTestBase


class TestPrefillPlan(PrefixCachingTestBase):

    def _hybrid_ctx(self, **kwargs):
        return self._ctx(
            mamba_config=self._mamba_config(),
            prefix_caching_mamba_gb=0.01,
            block_size_tokens=256,
            max_sequence_length=4096,
            **kwargs,
        )

    @staticmethod
    def _row_state(ctx):
        """Returns the bookkeeping a prefill forward reads for the single placed request."""
        tokens = ctx.active_token_count
        return dict(
            total_request_count=ctx.total_request_count,
            num_prefill_requests=ctx.num_prefill_requests,
            active_token_count=tokens,
            block_row=ctx.request_to_kv_block_ids[0].tolist(),
            kv_offset=int(ctx.request_kv_length_offsets[0]),
            query_length=int(ctx.request_query_lengths[0]),
            output_length=int(ctx.request_output_lengths[0]),
            block_count=int(ctx.request_kv_block_counts[0]),
            input_ids=ctx.token_to_input_ids[:tokens].tolist(),
            positions=ctx.token_to_pos_ids[:tokens].tolist(),
            token_blocks=ctx.token_to_block_idx[:tokens].tolist(),
            in_block=ctx.token_to_local_position_within_kv_block[:tokens].tolist(),
        )

    def _place(self, planner, prompt, request_id, placer):
        """Plans `prompt` on `planner` and places it on `placer`."""
        plan = planner.plan_prefill(self._req(planner, prompt.clone(), request_id))
        placer.add_request(self._req(placer, prompt.clone(), request_id), plan=plan)
        return plan

    def test_planned_prompt_matches_add_request(self):
        native, planner, placer = self._ctx(), self._ctx(), self._ctx()
        prompt = self._prompt(native.block_size_tokens * 3 + 7)

        native.add_request(self._req(native, prompt.clone()))
        plan = self._place(planner, prompt, 1, placer)

        assert self._row_state(placer) == self._row_state(native)
        # Planning draws exactly the native blocks but leaves no row in the planner.
        assert plan.new_block_ids.tolist() == native.request_to_kv_block_ids[0, :4].tolist()
        assert planner.total_request_count == 0
        assert planner.kv_block_allocator.pool_avail == native.kv_block_allocator.pool_avail

    def test_prefix_hit_waits_for_registration(self):
        native, planner = self._ctx(), self._ctx()
        bs = native.block_size_tokens
        first = self._prompt(bs * 3)
        second = torch.cat([first[: bs * 2], self._prompt(bs + 5) + 1])

        native.add_request(self._req(native, first.clone(), 1))
        first_request = self._req(planner, first.clone(), 1)
        first_plan = planner.plan_prefill(first_request)

        # Unwritten blocks are not shared before the prefill that computes them finishes.
        early = planner.plan_prefill(self._req(planner, second.clone(), 2))
        assert early.match.matched_block_ids == []
        planner.release_prefill_plan(early)

        planner.register_prefill_plan(first_request, first_plan)
        native.add_request(self._req(native, second.clone(), 2))
        placer = self._ctx()
        plan = self._place(planner, second, 2, placer)

        assert plan.match.matched_block_ids == first_plan.new_block_ids[:2].tolist()
        assert plan.match.prefix_skip_tokens == bs * 2
        # Same shared prefix and block count as native. New blocks may come from a different
        # free-pool position after the released plan.
        native_row = native.request_to_kv_block_ids[1]
        placed_row = placer.request_to_kv_block_ids[0]
        assert placed_row[:2].tolist() == native_row[:2].tolist()
        assert int((placed_row >= 0).sum()) == int((native_row >= 0).sum())
        tokens = placer.active_token_count
        assert tokens == second.numel() - bs * 2
        assert placer.token_to_input_ids[:tokens].tolist() == second[bs * 2 :].tolist()

    def test_planned_hybrid_prompt_restores_cached_state(self):
        planner = self._hybrid_ctx()
        bs = planner.block_size_tokens
        prompt = self._prompt(bs * 2 + 3)
        first_request = self._req(planner, prompt.clone(), 1)
        first_plan = planner.plan_prefill(first_request)
        assert first_plan.mamba_idx is not None and first_plan.restore_slot is None
        planner.register_prefill_plan(first_request, first_plan)

        # Commit a cached recurrent state for the second block, as a prefill would.
        allocator = planner.mamba_slot_allocator
        block = first_plan.new_block_ids[1].item()
        conv = torch.full_like(allocator.conv_states[:, :1], 3.0)
        ssm = torch.full_like(allocator.ssm_states[:, :1], 5.0)
        allocator.commit_states([block], [0], [], [], ssm, conv)
        slot = allocator.block_to_slot[block].item()
        assert slot >= 0

        plan = planner.plan_prefill(self._req(planner, prompt.clone(), 2))
        assert plan.restore_slot == slot
        assert plan.match.prefix_skip_tokens == bs * 2

        # The placing context restores from the planner's cache into the planned slot.
        arenas = planner.inference_state_tensors()
        shared = self._hybrid_ctx(shared_cache=arenas)
        for name, tensor in shared.inference_state_tensors().items():
            assert tensor.data_ptr() == arenas[name].data_ptr()
        shared.add_request(self._req(shared, prompt.clone(), 2), plan=plan)
        assert shared._pending_mamba_slot_restores == [(slot, plan.mamba_idx)]
        shared._execute_pending_mamba_ops()
        assert torch.all(shared.mamba_conv_states[:, plan.mamba_idx] == 3.0)
        assert torch.all(shared.mamba_ssm_states[:, plan.mamba_idx] == 5.0)

    def test_release_prefill_plan_returns_pages_and_slot(self):
        ctx = self._hybrid_ctx()
        pool = ctx.kv_block_allocator.pool_avail
        slots = ctx.mamba_metadata.mamba_state_free_slot_count
        plan = ctx.plan_prefill(self._req(ctx, self._prompt(ctx.block_size_tokens + 1)))
        assert ctx.kv_block_allocator.pool_avail == pool - 2
        ctx.release_prefill_plan(plan)
        assert ctx.kv_block_allocator.pool_avail == pool
        assert ctx.mamba_metadata.mamba_state_free_slot_count == slots

    def test_placement_uses_planned_chunk_length(self):
        planner = self._ctx(enable_chunked_prefill=True)
        planner.memory_buffer.flatten()[0] = 42
        placer = self._ctx(
            enable_chunked_prefill=True, shared_cache=planner.inference_state_tensors()
        )
        assert placer.memory_buffer.flatten()[0].item() == 42
        bs = planner.block_size_tokens
        prompt = self._prompt(bs * 3)
        plan = planner.plan_prefill(self._req(planner, prompt.clone()), bs)
        req = self._req(placer, prompt.clone())
        with pytest.raises(ValueError, match="cache owner"):
            placer.add_request(req)
        with pytest.raises(ValueError, match="Chunk length"):
            placer.add_request(req, bs * 2, plan=plan)
        assert placer.total_request_count == 0
        placer.add_request(req, plan=plan)
        assert placer.active_token_count == bs

    def test_chunked_prompt_plans_and_places_each_chunk(self):
        planner = self._hybrid_ctx()
        bs = planner.block_size_tokens
        prompt = self._prompt(bs * 3 + 10)
        request = self._req(planner, prompt.clone())
        first = planner.plan_prefill(request, bs * 2)
        assert first.chunk_length == bs * 2 and first.mamba_idx is not None
        placer = self._hybrid_ctx()
        placed = self._req(placer, prompt.clone())
        with pytest.raises(ValueError, match="Chunk length"):
            placer.add_request(placed, bs, plan=first)
        placer.add_request(placed, plan=first)
        assert placer.active_token_count == bs * 2
        prior = planner.register_prefill_plan(request, first)
        assert prior == first.new_block_ids.tolist()
        request.finished_chunk_token_count += bs * 2
        request.remaining_prompt_tokens = request.remaining_prompt_tokens[bs * 2 :]

        # Cancelling a continuation must leave the first chunk's pages and live slot intact.
        free_pages = planner.kv_block_allocator.pool_avail
        free_slots = planner.mamba_metadata.mamba_state_free_slot_count
        with pytest.raises(ValueError, match="Prior block count"):
            planner.plan_prefill(request, mamba_idx=first.mamba_idx)
        with pytest.raises(ValueError, match="Mamba slot"):
            planner.plan_prefill(request, prior_block_ids=prior)
        cancelled = planner.plan_prefill(request, prior_block_ids=prior, mamba_idx=first.mamba_idx)
        planner.release_prefill_plan(cancelled)
        assert planner.kv_block_allocator.pool_avail == free_pages
        assert planner.mamba_metadata.mamba_state_free_slot_count == free_slots

        second = planner.plan_prefill(request, prior_block_ids=prior, mamba_idx=first.mamba_idx)
        assert second.mamba_idx == first.mamba_idx and second.restore_slot is None
        assert second.match.already_allocated_blocks == 2

        placer = self._hybrid_ctx()
        placed = self._req(placer, prompt.clone())
        placed.finished_chunk_token_count = bs * 2
        placed.remaining_prompt_tokens = placed.prompt_tokens[bs * 2 :]
        placer.add_request(placed, second.chunk_length, plan=second)
        blocks = prior + second.new_block_ids.tolist()
        assert placer.request_to_kv_block_ids[0, : len(blocks)].tolist() == blocks
        assert int(placer.request_kv_length_offsets[0]) == bs * 2
        assert placer.active_token_count == bs + 10
        assert placer.token_to_pos_ids[: placer.active_token_count].tolist() == list(
            range(bs * 2, bs * 3 + 10)
        )
        assert int(placer.mamba_metadata.request_to_mamba_state_idx[0]) == first.mamba_idx

        # Both chunks' complete blocks are reusable once registered.
        assert planner.register_prefill_plan(request, second) == blocks
        again = planner.plan_prefill(self._req(planner, prompt.clone(), 2))
        assert again.match.matched_block_ids == blocks[:3]
