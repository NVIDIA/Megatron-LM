# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the prompt prefills that a co-resident engine plans.

The executor's context maps the engine's KV pages and recurrent-state buffers. It adds
each planned prompt with `add_request(req, plan=plan)`, which skips prefix matching,
allocation and registration. It then runs the forward and returns the first tokens and
the prefix-cache states the forward extracted, for the engine to commit.

Executors in one prefill expert-parallel group agree on every forward, like native engine
ranks: an executor with no wave runs a dummy forward whenever a peer prefills. Each round
runs on one of the executor's SM levels, a green-context stream that its engine picks (see
`megatron.core.inference.coresident.sm_scheduler`).
"""

import queue
import time
from dataclasses import replace

import torch
import torch.distributed as dist

from megatron.core.inference.contexts.attention_context.mamba_metadata import (
    PrefixCachedMambaMetadata,
)
from megatron.core.inference.coresident.messages import MambaCommit, RoundResult, RoundStarted
from megatron.core.inference.engines.dynamic.engine import DynamicInferenceEngine
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.utils import get_pg_size


def _prefill_only_graphs(graphs, tp_size, max_sequence_length, num_speculative_tokens):
    """Keep each prefill bucket's token and prompt counts, dropping unused decode rows.

    Real waves contain only prompts, so the matcher never needs a mixed graph's decode
    capacity. Each such slot otherwise costs a whole verification window of logits and
    a padded draft row. Keep decode-only graphs for idle expert-parallel peers.
    """
    result = {}
    for graph in graphs:
        # Keep the draft batch TP-aligned. As in the graph builder, each synthetic
        # prefill needs room for one generated token during capture.
        p = graph.prefill_req_count
        if (
            graph.decode_req_count
            and p > 0
            and p % tp_size == 0
            and graph.token_count <= p * (max_sequence_length - 1)
        ):
            graph = replace(graph, decode_req_count=0)
        result[graph] = None

    # Keep the builder's capture order by prefill tokens, largest first.
    return sorted(
        result,
        key=lambda g: (
            g.token_count - g.decode_req_count * (num_speculative_tokens + 1),
            g.decode_req_count,
        ),
        reverse=True,
    )


class PrefillExecutorEngine(DynamicInferenceEngine):
    """Holds the executor's controller and context. Its request loop never runs.

    It reserves the same dummy recurrent-state slot as the co-resident engine, so both
    contexts lay out the shared recurrent-state buffers the same way.
    """

    requires_recurrent_state_dummy_slot = True

    def __init__(self, controller, context):
        # Specialize the worker's graph list before the base engine captures it.
        tp_size = get_pg_size(controller.inference_wrapped_model.tp_group)
        if (
            context._nvls_dispatcher
            and tp_size > 1
            and context.config.materialize_only_last_token_logits
            and not controller.model_config.batch_invariant_mode
        ):
            context.cuda_graph_batch_dimensions_list = _prefill_only_graphs(
                context.cuda_graph_batch_dimensions_list,
                tp_size,
                context.max_sequence_length,
                context.num_speculative_tokens,
            )
        super().__init__(controller, context)


class PrefillExecutor:
    """Serves prefill waves for the engine on this GPU.

    Before a wave, the executor waits on the host for the engine's writes. After launching
    each forward, it waits on the host for the forward to finish. The thread never blocks
    inside a CUDA call while its forward may still be waiting on other GPUs. A blocking copy
    would stall the engine thread's copies too.

    Args:
        engine: A `PrefillExecutorEngine` built over the engine's memory. Only its
            controller and context are used.
        lockstep_group: Gloo group of the executors whose forwards share collectives with
            this one (expert- and tensor-parallel peers), or None when it runs alone.
        sm_levels: `GreenPartition`s in increasing size, the last one being the whole GPU.
            Each partition's prefill CUDA graphs are captured on its stream and kept in the
            context's graph set keyed by its SM count. The whole GPU uses the default set.
        max_wave_tokens: Optional cap on the prompt tokens in one wave, below the context's
            step budget, such as the largest CUDA-graphed prefill step. None means no cap.
    """

    def __init__(self, engine, lockstep_group, sm_levels, max_wave_tokens=None):
        self.controller = engine.controller
        self.context = engine.context
        self.sm_levels = sm_levels
        self.lockstep_group = lockstep_group
        self._ready = None  # recorded by the engine after its writes for the current round
        # Sleep during the host wait so prefill does not spin alongside decode.
        self._forward_done = torch.cuda.Event(blocking=True)
        self._ready_wait = 0.0  # seconds the current round waited for the engine's writes
        self._boundary = None
        self.max_wave_tokens = self.context.max_tokens
        """Prompt tokens one wave may hold."""
        if max_wave_tokens is not None:
            self.max_wave_tokens = min(self.max_wave_tokens, max_wave_tokens)
        self.max_wave_requests = self.context.max_requests
        """Prompts one wave may hold."""

    def run(
        self, rounds: queue.SimpleQueue, answers: queue.SimpleQueue, ready: torch.cuda.Event
    ) -> None:
        """Serve the prefill rounds the engine sends on `rounds` and answer on `answers`.

        Runs until the engine and every lockstep peer's engine have stopped. `ready` is the
        event the engine records after its writes. A round with prompts waits on it first.

        Each round the engine sends a `Round` with the prompts queued since the last one
        (possibly none), an SM level and their token count. A stopped engine sends None.
        Lockstep peers run one joint forward when any of them has prompts, and the others
        join with a dummy forward. The forward uses the largest level any peer asked for.
        It uses the whole GPU only when all peers ask for it, which an engine does while it
        has nothing to decode. The engine gets a `RoundStarted` with the level when the
        forward starts, and a `RoundResult` for every round.
        """
        top = len(self.sm_levels) - 1
        # Each peer sends [has prompts, still running, level, tokens] and we keep the largest
        # of each. The whole GPU is sent as -1, so a peer that asks for a partition wins.
        if self.lockstep_group is not None:
            # Reuse the host storage without dispatching scalar tensor operations
            # on the prefill thread for every poll, including empty rounds.
            flags = torch.empty(4, dtype=torch.int32, device="cpu")
            vote = flags.numpy()
        stopped = False
        self._ready = ready
        answers.put(RoundResult())
        while True:
            message = None if stopped else rounds.get()
            if message is None:
                # A stopped executor asks for the whole GPU, so it never narrows its
                # peers' rounds.
                stopped, prompts, level, tokens = True, [], top, 0
            else:
                prompts, level, tokens = message.prompts, message.level, message.tokens
            if self.lockstep_group is not None:
                vote[:] = bool(prompts), not stopped, level if level < top else -1, tokens
                dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=self.lockstep_group)
                any_prompts, any_running, level, tokens = vote.tolist()
                if level < 0:
                    level = top
            else:
                any_prompts, any_running = bool(prompts), not stopped
            if not any_running:
                return
            result = RoundResult()
            if any_prompts:
                if not stopped:
                    answers.put(RoundStarted(level))
                start = time.perf_counter()
                self._ready_wait = 0.0
                # A CUDA graph runs on the SMs of the stream it was captured on, whatever
                # stream replays it. So picking the level's graph set picks its SMs. Every
                # round launches on the same stream, so the caching allocator's blocks for
                # eager work such as sampling are shared by all levels.
                self.context.cuda_graph_set = (
                    None if level == top else self.sm_levels[level].sm_count
                )
                with torch.cuda.stream(self.sm_levels[-1].stream):
                    if prompts:
                        result.decode_inputs, result.commit, result.scores = self._prefill(prompts)
                    else:
                        self._reset_rows(self.controller.dummy_forward)
                        self._wait_for_forward()
                result.tokens = tokens
                result.seconds = time.perf_counter() - start - self._ready_wait
            if not stopped:
                answers.put(result)

    def _reset_rows(self, step=None) -> None:
        """Clear the context's rows but keep recurrent-state slots, which the engine owns."""
        context = self.context
        if context.is_hybrid_model:
            context.mamba_metadata.request_to_mamba_state_idx.fill_(-1)
        if step is None:
            context.reset(preserve_prefix_cache=True)
        else:
            step()

    @torch.inference_mode()
    def _prefill(self, prompts):
        """Compute `prompts` (`PlannedPrompt`s) in one forward.

        Returns their first tokens, the prefix-cache states to commit, and the first-token
        scores."""
        context = self.context
        controller = self.controller
        self._reset_rows()
        # Wait until the engine has set up new pages and committed earlier prefix-cache states.
        start = time.perf_counter()
        self._ready.synchronize()
        self._ready_wait = time.perf_counter() - start
        for prompt in prompts:
            request = DynamicInferenceRequest(
                request_id=prompt.request_id,
                # add_request stages this chunk into the pinned CPU token buffer.
                # A host prompt needs no separate full-length device copy.
                prompt_tokens=prompt.prompt_tokens,
                sampling_params=prompt.sampling_params,
                block_size_tokens=context.block_size_tokens,
                enable_prefix_caching=context.enable_prefix_caching,
                precomputed_block_hashes=prompt.block_hashes,
            )
            # Resume where the request's earlier chunks stopped.
            request.finished_chunk_token_count = prompt.start
            request.remaining_prompt_tokens = request.prompt_tokens[prompt.start :]
            request.num_matched_prefix_blocks = prompt.matched_prefix_blocks
            context.add_request(request, plan=prompt.plan)
            if context.enable_mtp_kv_cache:
                if prompt.start:
                    hidden, req_id, position = self._boundary
                    assert (req_id, position) == (prompt.request_id, prompt.start - 1)
                    context.mtp_metadata.carry_chunk_boundary(hidden, req_id, position)
                if prompt.start + prompt.plan.chunk_length < len(prompt.prompt_tokens):
                    context.chunked_prefill_request_id = prompt.request_id
        inputs, positions, _ = controller._dynamic_step_context_init()
        controller._dynamic_step_forward_logits(inputs, positions)
        self._wait_for_forward()
        commit = self._collect_cache_states()
        count = len(prompts)
        if context.num_speculative_tokens:
            # Only prefill rows participate, so there is no previous draft to rewind.
            controller._dynamic_step_sample_logits_and_verify_tokens(inputs)
            controller._compute_serial_mtp_and_sample()
            meta = context.mtp_metadata
            self._boundary = None
            if meta.chunk_boundary_valid:
                self._boundary = (
                    meta.chunk_boundary_hidden.clone(),
                    meta.chunk_boundary_req_id,
                    meta.chunk_boundary_position,
                )
        else:
            controller._dynamic_step_sample_logits()
        tokens, drafts = controller._transfer_samples_to_cpu(count)
        if drafts is not None:
            tokens = torch.cat((tokens.unsqueeze(0), drafts), dim=0).T
        else:
            tokens = tokens.unsqueeze(1)
        return tokens.tolist(), commit, self._first_token_scores(count)

    def _wait_for_forward(self) -> None:
        """Wait on the host until the forward and its collectives finish."""
        self._forward_done.record()
        self._forward_done.synchronize()

    def _first_token_scores(self, count):
        """Return the log-prob and top-n log-probs of each request's sampled token.

        Returns None when no request asked for them. Otherwise returns one
        `(log_prob, top_n)` entry per request, where `top_n` is a `(log_probs, token_ids)`
        pair of lists, or None. The engine ignores entries for prompt chunks that are not
        the last.
        """
        controller = self.controller
        return_log_probs, return_top_n = controller._dynamic_step_log_probs_bookkeeping()
        if not (return_log_probs or return_top_n):
            return None
        if controller.num_speculative_tokens:
            log_probs, log_probs_tensor = controller._dynamic_step_calculate_log_probs_speculative()
            top_n_fn = controller._dynamic_step_calculate_top_n_logprobs_speculative
        else:
            log_probs, log_probs_tensor = controller._dynamic_step_calculate_log_probs()
            top_n_fn = controller._dynamic_step_calculate_top_n_logprobs
        top_n = (top_n_fn(log_probs_tensor) if return_top_n else None) or {}
        scores = []
        for row in range(count):
            row_top = top_n.get(row)
            if row_top:
                values, indices = row_top[-1]
                row_top = (values.tolist(), indices.tolist())
            scores.append((log_probs[row][-1], row_top or None))
        return scores

    def _collect_cache_states(self):
        """Return the prefix-cache states this forward extracted, for the engine to commit."""
        context = self.context
        metadata = context.mamba_metadata
        if not isinstance(metadata, PrefixCachedMambaMetadata):
            return None
        intermediate_bids, src_offsets, eos_bids, eos_rows = metadata.collect_commit_records(
            context
        )
        eos_live_slots = metadata.request_to_mamba_state_idx[
            torch.tensor(eos_rows, dtype=torch.int64)
        ].tolist()
        metadata.clear_intermediate_state(context)
        return MambaCommit(
            intermediate_bids,
            src_offsets,
            eos_bids,
            eos_live_slots,
            metadata.intermediate_ssm_out,
            metadata.intermediate_conv_out,
        )
