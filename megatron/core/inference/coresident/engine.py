# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A dynamic inference engine that hands prompt prefill to a worker thread on the same GPU.

`build_dynamic_inference_engine` returns this engine when `InferenceConfig.coresident` is
set. The engine still does scheduling, page allocation, prefix caching and the request
lifecycle, but it only runs decode forwards, on every SM.

For each wave of new prompts, the engine plans pages and recurrent-state slots with
`DynamicInferenceContext.plan_prefill` and hands the plans to its `PrefillWorker`. The
worker fills them in place, in the same memory, on a CUDA green context that limits it to
some of the SMs. Decode keeps running meanwhile. Finished prompts join the decode batch
through the same admission path as a KV handoff.
"""

import asyncio
import queue
import threading
import time
from collections import deque
from typing import List, Optional

import torch

from megatron.core.inference.config import KVCacheManagementMode
from megatron.core.inference.contexts.dynamic_context import (
    BlockOverflowError,
    ContextOverflowError,
)
from megatron.core.inference.coresident.green_context import (
    release_partitions,
    whole_device_partition,
)
from megatron.core.inference.coresident.messages import (
    PlannedPrompt,
    PrefillFailure,
    Round,
    RoundResult,
    RoundStarted,
)
from megatron.core.inference.coresident.prefill_worker import PrefillWorker
from megatron.core.inference.coresident.sm_scheduler import SmScheduler, SmState
from megatron.core.inference.disaggregation.decode_admission import (
    additional_decode_blocks,
    admit_prefilled_decode,
    can_admit_prefilled_decode,
)
from megatron.core.inference.engines.dynamic.engine import DynamicInferenceEngine
from megatron.core.inference.engines.dynamic.loop import EngineState
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.thread_state import ThreadScopedMeta
from megatron.core.transformer.cuda_graphs import CudaGraphManager, forget_cuda_graphs


class _OnStream(threading.local):
    """Tracks, per thread, whether the thread runs its CUDA work on the engine's stream."""

    entered = False


class _Serving(metaclass=ThreadScopedMeta):
    """The co-resident engine that holds a thread state, and the state's earlier barrier
    setting.

    It is kept per thread state (see `thread_state`) because the barrier setting is. All
    threads without a state share one setting, so they share one serving engine too.
    """

    engine = None
    previous_barriers = False
    _thread_scoped = ("engine", "previous_barriers")


def serving_engine() -> Optional["CoresidentDynamicInferenceEngine"]:
    """Return the co-resident engine that holds the calling thread's state, or None.

    An engine holds the state from build or resume until suspend or shutdown. Meanwhile its
    collectives use decoupled barriers, and the engine's threads run their CUDA work on its
    stream, so no other engine can be built or served in that state.
    """
    return _Serving.engine


class CoresidentDynamicInferenceEngine(DynamicInferenceEngine):
    """Decode-only engine that hands prompt prefill to a co-resident prefill worker.

    Threads that build or step the engine run their CUDA work on the engine's stream until
    the engine suspends or shuts down. That stream is a green context over every SM with
    its own hardware queues. This keeps decode work from queuing behind the worker's
    kernels, which may be collectives waiting on peer GPUs (see `whole_device_partition`).

    Args:
        controller: The engine's text generation controller.
        context: The engine's inference context, sized for decode.
        prefill_worker: The worker that prefills the engine's prompts.
    """

    # The worker's expert-parallel dummy forwards write to this reserved slot, so they
    # never touch a live request's recurrent state.
    requires_recurrent_state_dummy_slot = True

    def __init__(self, controller, context, prefill_worker: PrefillWorker):
        wrapper = controller.inference_wrapped_model
        try:
            if wrapper.supports_image or wrapper.supports_video or wrapper.supports_audio:
                raise ValueError("Co-resident prefill serves text-only models")
            self._partition = whole_device_partition()
        except BaseException:
            if prefill_worker is not None:
                prefill_worker.close()
            raise
        self._stream = self._partition.stream
        self._on_stream = _OnStream()
        self._worker = prefill_worker
        # Queues to and from the worker. None while the worker is stopped.
        self._rounds: Optional[queue.SimpleQueue] = None
        self._answers: Optional[queue.SimpleQueue] = None
        self._result: Optional[RoundResult] = None  # the worker's answer, not yet collected
        self._failure: Optional[BaseException] = None  # what stopped the worker thread
        self._round_done = False
        self._round_pending = False
        # Lets planned prompts hold pages and recurrent-state slots before they own a row.
        context.kv_transfer_enabled = True
        self._offloaded = deque()  # request ids waiting for a prefill wave
        self._wave: List[PlannedPrompt] = []  # same list sent to the worker
        # (request_id, blocks, mamba_idx, decode_inputs) ready for decode. The first token is
        # already recorded and streamed.
        self._prefilled = deque()
        # Requests between prompt chunks: request_id -> (blocks so far, recurrent-state slot).
        self._chunked = {}
        # Recorded after this engine sets up pages and commits prefix-cache states. The
        # worker waits on it before writing the same memory.
        self._ready = torch.cuda.Event()
        self._prefill_levels = None
        try:
            self._use_stream()
            super().__init__(controller, context)
            if self._deferred_cuda_graph_capture:
                # Built suspended. The thread's next work (such as training) is not the
                # engine's. The first resume starts the worker.
                self._leave_stream()
            else:
                self._start_prefill()
        except BaseException:
            # A failed build gives back the thread, the worker's resources unless its thread
            # started, and the green context.
            self._leave_stream()
            if self._rounds is None:
                self._worker.close()
            release_partitions([self._partition])
            self._partition = None
            raise

    def _use_stream(self) -> None:
        """Take the calling thread for this engine: its CUDA work runs on the engine's
        stream, and its collectives use decoupled barriers."""
        if _Serving.engine is not self:
            if _Serving.engine is not None:
                raise RuntimeError("Another co-resident engine holds this thread state")
            _Serving.previous_barriers = SymmetricMemoryManager.decoupled_barriers()
            SymmetricMemoryManager.set_decoupled_barriers(True)
            _Serving.engine = self
        if not self._on_stream.entered:
            self._stream.wait_stream(torch.cuda.current_stream())
            torch.cuda.set_stream(self._stream)
            self._on_stream.entered = True

    def _leave_stream(self) -> None:
        """Give the calling thread back: the default stream and its previous barrier setting."""
        if self._on_stream.entered:
            default = torch.cuda.default_stream()
            default.wait_stream(self._stream)
            torch.cuda.set_stream(default)
            self._on_stream.entered = False
        if _Serving.engine is self:
            SymmetricMemoryManager.set_decoupled_barriers(_Serving.previous_barriers)
            _Serving.engine = None

    def create_cuda_graphs(self, reset_context: bool = True):
        self._use_stream()
        if self._worker.model is None:
            # First capture. Drop graphs an earlier engine captured on this model, since
            # they are tied to that engine's context. The weights are loaded by now, so
            # the worker can copy the model.
            forget_cuda_graphs(self._worker.decode_model)
            self._worker.build_model()
        # A graph replays on the queues and SMs of the stream it was captured on.
        capture_stream = CudaGraphManager.global_capture_stream
        CudaGraphManager.global_capture_stream = self._stream
        try:
            super().create_cuda_graphs(reset_context=reset_context)
            self._worker.record_decode_capture()
            context = self.context
            if context.is_hybrid_model and context.num_speculative_tokens:
                # Load the Mamba rewind kernels with a prefill row (no state writes).
                from megatron.core.inference.text_generation_controllers.mtp_utils_triton import (
                    mamba_state_selective_copy,
                )

                states = [(context.mamba_intermediate_conv_states, context.mamba_conv_states)]
                if context.mamba_replay is None:
                    states.append((context.mamba_intermediate_ssm_states, context.mamba_ssm_states))
                for intermediate, current in states:
                    mamba_state_selective_copy(
                        intermediate,
                        current,
                        torch.ones_like(context.gpu_view.request_in_prefill_status[:1]),
                        context.mamba_metadata.request_to_mamba_state_idx[:1].cuda(),
                        self.controller._accepted_token_counts_per_request[:1],
                        context.num_mamba_layers,
                    )
        finally:
            CudaGraphManager.global_capture_stream = capture_stream
            # Capture may leave the thread on another stream.
            self._on_stream.entered = False
            self._use_stream()

    def _start_prefill(self) -> None:
        """Start the worker thread and the queues used to talk to it."""
        self._ready.record()
        self._rounds, self._answers = self._worker.start(self.context, self._ready)
        self._round_pending = True  # The worker sends an initial empty result.
        levels = [level.sm_count for level in self._worker.executor.sm_levels]
        if levels != self._prefill_levels:
            # Rebuild the scheduler only when the levels change, so its measurements
            # survive suspend and resume.
            self._prefill_levels = levels
            self.sm_scheduler = SmScheduler(levels[-1], levels)
            # Every rank joins a peer's prefill, even without local prompts. During decode
            # vote for the smallest partition. The group takes the largest partition vote
            # and uses the whole device only if no peer asks for a partition.
            self._decode_only_round = Round(prompts=[], level=0, tokens=0)
            self._empty_round = Round(prompts=[], level=len(levels) - 1, tokens=0)
        self.sm_scheduler.pause()

    def _stop_prefill(self) -> None:
        """Finish the current round and stop the worker thread.

        The worker exits only once every lockstep peer's engine has stopped too. Prompts not
        yet decoding go back to the waiting queue to be prefilled again. If the worker failed,
        this still cleans up, then raises the failure."""
        if self._rounds is None:
            return
        try:
            # A failure in collection or planning leaves the worker waiting for
            # a new round. No answer is due in that case.
            if self._round_pending:
                self._finish_round()
        finally:
            self._rounds.put(None)
            self._worker.join()
            self._rounds = self._answers = self._result = self._failure = None
            self._round_done = False
            self._round_pending = False
            self._requeue_unprefilled()

    def _requeue_unprefilled(self) -> None:
        """Free the pages and slots of every prompt not yet decoding and put it back at the
        front of the waiting queue, to be prefilled from the start.

        A prompt that already has its first token is prefilled again with that token, as an
        evicted request is, so the token is not sampled twice."""
        restart = []
        for request_id, blocks, mamba_idx, _ in self._prefilled:
            self.context.release_prefill_resources(blocks, mamba_idx)
            self.requests[request_id].record.checkpoint()
            restart.append(request_id)
        self._prefilled.clear()
        # A wave the worker never answered because it failed.
        for prompt in self._wave:
            self.context.release_prefill_plan(prompt.plan)
            self._release_chunked(prompt.request_id)
            restart.append(prompt.request_id)
        self._wave = []
        for request_id in self._offloaded:
            self._release_chunked(request_id)
            restart.append(request_id)
        self._offloaded.clear()
        for request_id in restart:
            request = self.get_request(request_id)
            request.remaining_prompt_tokens = request.prompt_tokens
            request.finished_chunk_token_count = 0
            request.num_matched_prefix_blocks = 0
            # All pages were released. A cached prefix from an abandoned chunk
            # must not keep this restart on the old weight epoch at resume.
            request.num_cached_tokens = 0
        self.waiting_request_ids.extendleft(reversed(restart))

    def suspend(self):
        if self.state in (EngineState.SUSPENDED, EngineState.SUSPENDING):
            return
        self._use_stream()
        try:
            self._stop_prefill()
        finally:
            try:
                # Unless memory addresses stay fixed, suspend frees memory that the worker's
                # graphs and context point to, so free those first.
                if (
                    self.context.kv_cache_management_mode != KVCacheManagementMode.PERSIST
                    and not self.context.static_kv_memory_pointers
                ):
                    self._worker.release()
                super().suspend()
            finally:
                # While suspended, the thread's next work (such as training) is not the
                # engine's.
                self._leave_stream()

    def resume(self):
        if self.state not in (EngineState.SUSPENDED, EngineState.SUSPENDING):
            return
        self._use_stream()
        try:
            super().resume()
            # Refit after inference has restored the experts' derived state.
            self._worker.refit(
                live_hybrid_state=(
                    self.context.is_hybrid_model
                    and self.context.total_request_count > 0
                    and self._worker.executor is not None
                    and bool(self._worker.executor.context.cuda_graph_batch_dimensions_list)
                )
            )
            self._start_prefill()
        except BaseException:
            # A standalone engine may retry resume. A coordinator owns state transitions
            # across ranks, so a failed rank must not initiate collective cleanup alone.
            if self.use_coordinator or self.state != EngineState.RUNNING:
                self._leave_stream()
            else:
                self.suspend()
            raise

    async def shutdown(self):
        """Stop and free the prefill worker, then shut down the engine.

        With a coordinator, the worker's lockstep peers may never answer unless every engine
        stops together (the loop reached STOPPING). This happens, for example, when this
        engine's loop raised. The worker is then neither stopped nor freed, since both would
        wait on the peers, and it ends with the process."""
        coordinated = not self.use_coordinator or self.state == EngineState.STOPPING
        try:
            if coordinated:
                self._stop_prefill()
        finally:
            if coordinated:
                self._worker.close()
            await super().shutdown()
            self._leave_stream()
            if coordinated and self._partition is not None:
                release_partitions([self._partition])
                self._partition = None

    # ------------------------------------------------------------------
    # The worker's messages
    # ------------------------------------------------------------------

    def _receive(self, message) -> None:
        if isinstance(message, RoundStarted):
            self.sm_scheduler.round_started(self._prefill_levels[message.level])
        elif isinstance(message, RoundResult):
            self._result = message
        else:
            assert isinstance(message, PrefillFailure)
            self._failure = message.error
        self._raise_failure()

    def _raise_failure(self) -> None:
        """Raise the worker's failure, if any, instead of waiting for an answer that will
        never come."""
        if self._failure is not None:
            raise RuntimeError("The co-resident prefill thread failed") from self._failure

    def _poll(self) -> bool:
        """Read the worker's messages so far and return whether it answered the current
        round. Raises if the worker failed."""
        self._raise_failure()
        while self._result is None:
            if self._answers.empty():
                return False
            self._receive(self._answers.get())
        return True

    def _finish_round(self) -> None:
        """Wait for the worker, account for the round and consume its result once."""
        self._raise_failure()
        while self._result is None:
            self._receive(self._answers.get())
        result, self._result = self._result, None
        self._round_pending = False
        self.sm_scheduler.round_finished(result.tokens, result.seconds)
        self._collect(result)

    # ------------------------------------------------------------------
    # Engine-loop hooks
    # ------------------------------------------------------------------

    @property
    def pending_kv_import_count(self) -> int:
        """Prompts queued for the worker, being computed, or waiting to join decode."""
        return len(self._offloaded) + len(self._wave) + len(self._prefilled)

    @property
    def max_prompt_tokens(self) -> int:
        """The longest accepted prompt. Prompts too long for one prefill step run in chunks."""
        return self.context.max_sequence_length

    def _unsupported_request_error(self, request):
        """Reject unsupported scores and MTP waves that can never fit the KV pool."""
        params = request.sampling_params
        if (params.return_log_probs or params.top_n_logprobs > 0) and not (
            params.skip_prompt_log_probs
        ):
            return ValueError("Co-resident prefill returns log-probs of generated tokens only")
        context = self.context
        outputs = params.num_tokens_to_generate
        if context.enable_mtp_kv_cache and outputs > 0:
            # The worker reserves the first verification window even when the
            # first token ends the request. Later steps also need draft KV.
            lookahead = (
                1 + context.num_speculative_tokens
                if outputs == 1
                else outputs - 2 + context._decode_kv_lookahead_tokens
            )
            capacity = (context.kv_block_allocator.pool_size - 1) * context.block_size_tokens
            if len(request.prompt_tokens) + lookahead > capacity:
                return BlockOverflowError(request.request_id)
        return None

    @property
    def has_admittable_kv_import(self) -> bool:
        """Whether a prefilled prompt is waiting to join the decode batch.

        Without a coordinator, also true once the worker answered its round, so the next
        step collects it."""
        return bool(self._prefilled) or (
            not self.use_coordinator and self._rounds is not None and self._poll()
        )

    def schedule_requests(self) -> int:
        """Receive requests, then collect prefill results and send the worker its next round."""
        if self._rounds is None:
            # Suspended: requests wait until the worker runs again. The thread stays free
            # until `resume()` takes it.
            return super().schedule_requests()
        self._use_stream()
        # Requests the last step evicted for memory are at the front of the waiting queue.
        # New ones go after them.
        evicted = len(self.waiting_request_ids)
        result = super().schedule_requests()
        # A coordinator signal may have suspended the engine. Its waiting requests stay.
        if self._rounds is not None:
            self._exchange_prefill(evicted)
        return result

    async def async_step(self):
        self._use_stream()
        if not self.use_coordinator and self._rounds is not None:
            # Without a coordinator there are no model-parallel peers to agree with, so
            # every step talks to the worker. With nothing to decode, wait for the worker's
            # answer and yield, as the engine loop does for pending handoffs.
            while not (self._poll() or self.context.total_request_count or self._prefilled):
                await asyncio.sleep(0.001)
            self._round_done = self._poll()
            self._exchange_prefill(evicted=0)
        return await super().async_step()

    def _prefill_round_done(self) -> bool:
        # Every rank polls, not only the model-parallel coordinator, so each one sees when
        # its worker's rounds start.
        return self._rounds is not None and self._poll()

    def _on_prefill_round_done(self) -> None:
        # Model-parallel peers must admit the same prompts and plan the same waves at the
        # same step, so they all act on the coordinator's broadcast decision.
        self._round_done = True

    def _exchange_prefill(self, evicted: int) -> None:
        """Queue new and evicted prompts for prefill. Once the worker has answered, collect
        its results and send the next round.

        Every prompt goes to the worker, so the engine's own admission only sees prefilled
        requests. A step with no new prompts and no answer costs O(1) host work and no
        allocations.
        """
        waiting = self.waiting_request_ids
        if waiting:
            if evicted:
                # Requests the last step evicted are prefilled again with their generated
                # tokens. As in the native engine they go first, but behind any prompt
                # that is between chunks.
                first = []
                while self._offloaded and self._offloaded[0] in self._chunked:
                    first.append(self._offloaded.popleft())
                first.extend(waiting.popleft() for _ in range(evicted))
                self._offloaded.extendleft(reversed(first))
            self._offloaded.extend(waiting)
            waiting.clear()
        scheduler = self.sm_scheduler
        # While paused, no new waves start, though rounds with lockstep peers go on,
        # possibly empty. The paused time must not count as step time.
        running = self.state in (EngineState.RUNNING, EngineState.PAUSING)
        now = time.perf_counter()
        if running:
            scheduler.begin_step(now, self.context.total_request_count)
        else:
            scheduler.pause()
        if not self._round_done:
            return
        self._round_done = False
        # The coordinator saw its worker answer. Every peer's worker ran the same joint
        # forward, so its answer is ready too.
        self._finish_round()
        # Each answer gets exactly one new round. Every engine sends what queued up since
        # the last round, possibly nothing. The workers run one joint forward if any of
        # them has prompts.
        tokens = self._start_wave() if running else 0
        # This round overlaps the next decode step. It can already include the
        # prompts just collected, even though they do not own decode rows yet.
        decode_requests = self.context.total_request_count + len(self._prefilled)
        if not self._wave:
            decoding = running and decode_requests
            self._rounds.put(self._decode_only_round if decoding else self._empty_round)
            self._round_pending = True
            return
        prefill_sms = scheduler.decide(
            SmState(
                now=now,
                decode_requests=decode_requests,
                round_tokens=tokens,
                queued_tokens=sum(
                    self.get_request(request_id).remaining_prompt_length
                    for request_id in self._offloaded
                ),
                round_requests=len(self._wave),
            )
        )
        self._rounds.put(Round(self._wave, self._prefill_levels.index(prefill_sms), tokens))
        self._round_pending = True
        scheduler.round_sent(prefill_sms)

    def schedule_waiting_requests(self) -> None:
        """Admit prefilled prompts into the decode batch."""
        context = self.context
        while self._prefilled:
            request_id, blocks, mamba_idx, inputs = self._prefilled[0]
            request = self.get_request(request_id)
            if len(request.generated_tokens) >= request.sampling_params.num_tokens_to_generate:
                # Aborted after its first token, so it needs no decode step.
                self._prefilled.popleft()
                self.context.release_prefill_resources(blocks, mamba_idx)
                self._complete_without_forward(request_id)
                continue
            if not can_admit_prefilled_decode(context, len(inputs)):
                return
            # The completing prefill may already own a draft page. It contains live
            # draft KV and must neither be zeroed again nor counted as prompt KV.
            length = len(request.prompt_tokens)
            size = context.block_size_tokens
            num_prompt_blocks = (length + size - 1) // size
            prompt_blocks, continuation = blocks[:num_prompt_blocks], blocks[num_prompt_blocks:]
            count = additional_decode_blocks(
                length, len(inputs), size, context.enable_mtp_kv_cache
            ) - len(continuation)
            if count:
                allocated = context.kv_block_allocator.allocate_memory_blocks(count)
                if allocated is None:
                    return
                new_pages = allocated.tolist()
                context._queue_kv_page_zeroing(new_pages)
                continuation.extend(new_pages)
            self._prefilled.popleft()
            self._admit(request, prompt_blocks, mamba_idx, inputs, continuation)

    # ------------------------------------------------------------------
    # Prefill waves
    # ------------------------------------------------------------------

    def _start_wave(self) -> int:
        """Plan the next wave and return its token count, excluding prefix hits."""
        if not self._offloaded:
            return 0
        context = self.context
        executor = self._worker.executor
        rows = min(
            executor.max_wave_requests,
            context.max_requests - context.total_request_count - len(self._prefilled),
        )
        tokens = 0
        prompts = self._wave
        while self._offloaded and len(prompts) < rows:
            request = self.get_request(self._offloaded[0])
            if request.sampling_params.num_tokens_to_generate == 0:
                # Aborted before its prefill finished.
                self._offloaded.popleft()
                self._release_chunked(request.request_id)
                self._complete_without_forward(request.request_id)
                continue
            # Prompts longer than the prefill budget run as consecutive chunks, one per wave.
            chunk = self._chunk_length(
                request, executor.max_wave_tokens - tokens, first=not prompts
            )
            if chunk is None:
                break
            # Admit as native scheduling does. A new prompt waits while decode requests are
            # paused for memory, and any chunk needs pages beyond the decode reserve. The
            # token check is ignored: it is for the decode step, and prefill has its own.
            continuing = request.request_id in self._chunked
            # Leave a page per decode, including prompts about to enter decode. If
            # a wave fills the pool with block-aligned prompts, no request can admit
            # its first token to free those pages. Count prefix pins in the same check.
            reserve = context.total_request_count + len(self._prefilled) + len(prompts)
            if (
                chunk == request.remaining_prompt_length
                and request.sampling_params.num_tokens_to_generate > 1
            ):
                reserve += additional_decode_blocks(
                    len(request.prompt_tokens),
                    1 + context.num_speculative_tokens,
                    context.block_size_tokens,
                    context.enable_mtp_kv_cache,
                ) - context._mtp_prefill_reserve_blocks(request, chunk)
            can_add, _, kv_available = context.check_availability(
                request, chunk, reserved_blocks=reserve
            )
            if not kv_available or not (continuing or can_add):
                break
            prior, mamba_idx = self._chunked.get(request.request_id, ([], None))
            start = request.finished_chunk_token_count
            matched_prefix_blocks = request.num_matched_prefix_blocks
            try:
                plan = context.plan_prefill(
                    request, chunk, prior_block_ids=prior, mamba_idx=mamba_idx
                )
            except ContextOverflowError:
                break
            self._offloaded.popleft()
            prompts.append(
                PlannedPrompt(
                    request_id=request.request_id,
                    prompt_tokens=request.prompt_tokens,
                    sampling_params=request.sampling_params,
                    block_hashes=request.precomputed_block_hashes,
                    start=start,
                    matched_prefix_blocks=matched_prefix_blocks,
                    plan=plan,
                )
            )
            tokens += plan.match.effective_prefill_chunk_length
            # The MTP draft cache carries one boundary hidden state across waves.
            if context.enable_mtp_kv_cache and chunk < request.remaining_prompt_length:
                break
            if tokens >= executor.max_wave_tokens:
                break
        if not prompts:
            return 0
        # The worker waits on this event, so the engine's page setup and prefix-cache
        # commits land before it writes the same memory.
        self._ready.record()
        return tokens

    def _chunk_length(self, request, budget: int, first: bool):
        """Return the prompt tokens of the request's next chunk, or None to wait a wave.

        As in native chunked prefill, a cached prefix does not count against the budget. A
        first chunk covers the cached prefix plus up to `budget` computed tokens. Otherwise
        a long cached prefix would be recomputed chunk by chunk, because only a first chunk
        can restore a cached recurrent state.

        A partial chunk ends on a block boundary, so the recurrent states at later block
        boundaries can still be cached. The first chunk of a wave may end elsewhere when the
        budget is smaller than a block.
        """
        context = self.context
        remaining = request.remaining_prompt_length
        skip = 0
        if request.finished_chunk_token_count == 0:
            skip = context._compute_prefix_match(request, remaining).prefix_skip_tokens
            skip = min(skip, remaining - 1)
        chunk = skip + min(remaining - skip, budget)
        if chunk < remaining:
            block_size = context.block_size_tokens
            end = (request.finished_chunk_token_count + chunk) // block_size * block_size
            if end - request.finished_chunk_token_count > skip:
                chunk = end - request.finished_chunk_token_count
            elif not first:
                return None
        return chunk

    def _collect(self, result: RoundResult) -> None:
        """Take the worker's results for the current wave, if it had one."""
        if result.decode_inputs is None:
            return
        context = self.context
        unfinished = []
        prefilled = []
        scores = result.scores or [None] * len(result.decode_inputs)
        for prompt, inputs, score in zip(self._wave, result.decode_inputs, scores, strict=True):
            request_id, plan = prompt.request_id, prompt.plan
            request = self.get_request(request_id)
            blocks = context.register_prefill_plan(request, plan)
            request.finished_chunk_token_count += plan.chunk_length
            request.remaining_prompt_tokens = request.remaining_prompt_tokens[plan.chunk_length :]
            if request.remaining_prompt_length:
                unfinished.append((request_id, blocks, plan.mamba_idx))
            else:
                prefilled.append((request, blocks, plan.mamba_idx, inputs, score))
        # Keep the wave's pages separate from earlier chunks until registration
        # and state copies succeed. On failure, shutdown releases each set once.
        if result.commit is not None:
            context.mamba_slot_allocator.commit_states(*result.commit)
        self._wave = []
        for request_id, blocks, mamba_idx in reversed(unfinished):
            self._chunked[request_id] = (blocks, mamba_idx)
            self._offloaded.appendleft(request_id)
        for request, blocks, mamba_idx, inputs, score in prefilled:
            self._chunked.pop(request.request_id, None)
            self._accept_first_token(request, blocks, mamba_idx, inputs, score)
        if prefilled and self.use_coordinator and self.is_mp_coordinator:
            # Stream the first tokens now. Joining the decode batch can wait for a later step.
            self._try_send_streaming_partials()

    def _accept_first_token(self, request, blocks, mamba_idx, inputs, score) -> None:
        """Record a prefilled prompt's first token. Queue the request for decode, or
        complete it if that token already ends it."""
        if request.sampling_params.num_tokens_to_generate > 0:
            self._record_first_token_scores(request, score)
        if self._accept_prefilled_token(request, inputs[0]):
            self.context.release_prefill_resources(blocks, mamba_idx)
            self._complete_without_forward(request.request_id)
            return
        self._prefilled.append((request.request_id, blocks, mamba_idx, inputs))

    # ------------------------------------------------------------------
    # Decode admission
    # ------------------------------------------------------------------

    def _release_chunked(self, request_id) -> None:
        """Return the pages and slot of a request dropped between prompt chunks."""
        self.context.release_prefill_resources(*self._chunked.pop(request_id, ([], None)))

    def _admit(self, request, prompt_blocks, mamba_idx, inputs, continuation) -> None:
        """Add a prefilled prompt, whose first token is recorded, to the decode batch."""
        admit_prefilled_decode(
            self.context, request, prompt_blocks, continuation, inputs, ssm_state_idx=mamba_idx
        )
        # Its KV came from the current weights, as for a request a native step admits.
        if self._generation_epoch is not None and request.kv_cache_epoch is None:
            request.kv_cache_epoch = [(0, self._generation_epoch)]

    def _record_first_token_scores(self, request, score) -> None:
        """Record the first token's log-probs as a native prefill step would."""
        if score is None:
            return
        log_prob, top_n = score
        if request.sampling_params.return_log_probs:
            request.generated_log_probs = [log_prob]
        if top_n is not None and request.sampling_params.top_n_logprobs > 0:
            detokenize = self.controller.tokenizer.detokenize
            request.generated_top_n_logprobs = [
                {detokenize([token_id]): value for value, token_id in zip(*top_n)}
            ]
