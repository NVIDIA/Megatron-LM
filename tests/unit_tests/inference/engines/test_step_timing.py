# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""A logging step reports the GPU time of an earlier step against that step's batch and requests."""

import asyncio
from collections import deque
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.inference.config import AsyncScheduleMode
from megatron.core.inference.engines.dynamic_engine import (
    DynamicInferenceEngine,
    EngineState,
    RequestEntry,
)
from megatron.core.inference.inference_request import (
    DynamicInferenceRequest,
    DynamicInferenceRequestRecord,
)
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    DecodeOnly,
    DynamicBatchControllerStepResult,
)

pytestmark = pytest.mark.single_rank

LOOP = "megatron.core.inference.engines.dynamic.loop"


class _Clock:
    """GPU clock: a step's controller call advances it by the step's GPU time."""

    def __init__(self):
        self.now_ms = 0.0
        self.step = None
        # (step being run, step whose end event was synchronized)
        self.syncs = []


class _Event:
    def __init__(self, clock):
        self.clock, self.time_ms, self.step = clock, None, None

    def record(self):
        self.time_ms, self.step = self.clock.now_ms, self.clock.step

    def synchronize(self):
        self.clock.syncs.append((self.clock.step, self.step))

    def elapsed_time(self, end):
        return end.time_ms - self.time_ms


class _Harness:
    """Runs scripted controller steps through the engine's forward and bookkeeping."""

    def __init__(self, interval, generate):
        self.clock = _Clock()
        self.log_lines = []
        self.published = {}
        engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
        engine.state = EngineState.RUNNING
        engine.logging_step_interval = interval
        engine.metrics_writer = None
        engine.rank = 0
        engine.schedule_waiting_requests = mock.Mock()
        engine.waiting_request_ids = deque()
        engine.failed_request_ids = []
        engine.requests = {}
        engine.use_coordinator = False
        engine.track_paused_request_events = False
        engine.track_generated_token_events = False
        engine.local_metadata_ledger_enabled = False
        engine.finished_request_count = engine.evicted_request_count = 0
        engine.num_speculative_tokens = 0
        engine._spec_tokens_proposed_per_pos = []
        engine._spec_tokens_accepted_per_pos = []
        engine.stop_word_being_finished_ids = set()
        engine.stop_word_finished_request_ids = set()
        engine._staging_log_suffix = lambda: ""
        engine._step_timing_events = [(_Event(self.clock), _Event(self.clock)) for _ in range(2)]
        allocator = SimpleNamespace(
            pool_size=8,
            paused_limit=0,
            get_total_used=lambda: 0,
            get_allocatable_count=lambda: 8,
            get_active_used=lambda: 0,
            get_paused_used=lambda: 0,
        )
        engine.context = SimpleNamespace(
            config=SimpleNamespace(async_sched_mode=AsyncScheduleMode.LEGACY),
            step_count=0,
            prefix_cache_lru_clock=0,
            active_token_count=0,
            num_prefill_requests=0,
            chunked_prefill_request_id=-1,
            max_requests=8,
            total_request_count=0,
            paused_request_count=0,
            kv_block_allocator=allocator,
            enable_prefix_caching=False,
            batch_dimensions=None,
            padded_batch_dimensions=None,
            using_cuda_graph_this_step=lambda: False,
            remove_vlm_request_data=mock.Mock(),
        )
        engine.controller = SimpleNamespace(
            async_generate_output_tokens_dynamic_batch=self._controller_step,
            terminating_token_ids=mock.Mock(return_value=frozenset()),
        )
        self.engine = engine
        for request_id, num_tokens in generate.items():
            request = DynamicInferenceRequest(
                request_id=request_id,
                prompt_tokens=torch.tensor([1, 2, 3]),
                sampling_params=SamplingParams(
                    num_tokens_to_generate=num_tokens, termination_id=-1
                ),
            )
            request.add_event_add_engine()
            future = mock.Mock()
            future.done.return_value = False
            future.set_result.side_effect = lambda r, rid=request_id: self.published.update(
                {rid: (r, list(r.tpot))}
            )
            engine.requests[request_id] = RequestEntry(
                record=DynamicInferenceRequestRecord.from_request(request), future=future
            )

    async def _controller_step(self, *, finalize_requests):
        decode, request_ids, gpu_ms = self.current
        self.clock.now_ms += gpu_ms
        context = self.engine.context
        context.batch_dimensions = f"<{len(request_ids)} rows>"
        ids = torch.tensor(request_ids, dtype=torch.int64)
        finished = torch.tensor(
            [
                i
                for i in request_ids
                if len(self.engine.get_request(i).generated_tokens) + 1
                >= self.engine.get_request(i).sampling_params.num_tokens_to_generate
            ],
            dtype=torch.int64,
        )
        output = {
            "request_ids": ids,
            "finished_request_ids": finished,
            "sample": torch.full((len(request_ids),), 7, dtype=torch.int64),
            "accepted_tokens": None,
            "log_probs": None,
        }
        # Like the controller, finalize completed rows before their storage is released.
        finalize_requests(**output)
        return DynamicBatchControllerStepResult(
            decode_only=DecodeOnly(consumed=decode, launched=decode),
            output={
                "active_request_ids": ids,
                "finished_request_ids": finished,
                "sample": output["sample"],
                "accepted_tokens": None,
                "log_probs": None,
                "cuda_graph_request_count": None,
            },
            primer_only=False,
        )

    def step(self, decode, request_ids, gpu_ms):
        """Run one engine step; returns its step time and log line (or None)."""
        self.current = (decode, request_ids, gpu_ms)
        self.clock.step = self.engine.context.step_count
        self.log_lines.clear()
        with (
            mock.patch(f"{LOOP}.nvtx_range_push"),
            mock.patch(f"{LOOP}.nvtx_range_pop"),
            mock.patch(
                f"{LOOP}.torch.cuda.memory_stats",
                return_value={
                    "allocation.all.current": 0,
                    "allocated_bytes.all.current": 0,
                    "reserved_bytes.all.current": 0,
                },
            ),
            mock.patch(f"{LOOP}.logger.info", side_effect=self.log_lines.append),
        ):
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(self.engine.async_forward())
                ret = loop.run_until_complete(self.engine.async_bookkeep(*result))
            finally:
                loop.close()
        return ret["step_time"], (self.log_lines[0] if self.log_lines else None)

    def dummy_step(self):
        """An EP dummy step: the coordinator loop advances the step count without a forward."""
        self.engine.context.step_count += 1
        self.engine.context.prefix_cache_lru_clock += 1

    def tpot(self, request_id):
        if request_id in self.published:
            return self.published[request_id][1]
        return self.engine.get_request(request_id).tpot

    def own_work_synced(self):
        """Steps whose logging waited on their own GPU work."""
        return [step for step, synced in self.clock.syncs if synced == step]


def test_prefill_to_decode_reports_the_prefill_against_prefill_requests():
    """Interval 2: step 1 (prefill, 100 ms) is reported by step 2 (decode, 2 ms)."""
    # 10 runs long; 11 finishes in the decode step that reports the prefill; 12 finishes in the
    # prefill itself and is published before that step's time is known.
    h = _Harness(interval=2, generate={10: 8, 11: 2, 12: 1})

    step_time, line = h.step(decode=False, request_ids=[10, 11, 12], gpu_ms=100.0)
    assert (step_time, line) == (0.0, None)
    assert h.published[12][1] == []

    step_time, line = h.step(decode=True, request_ids=[10, 11], gpu_ms=2.0)
    assert step_time == pytest.approx(0.1)
    assert "| step 2 |" in line
    assert "time: 100.000 ms [non-decode + real config <3 rows> + cuda graph OFF] (step 1)" in line
    # The prefill's time is each prefill token's sample; the decode token gets none.
    assert h.tpot(10) == [pytest.approx(0.1)]
    assert h.published[11][0].generated_tokens == [7, 7]
    assert h.tpot(11) == [pytest.approx(0.1)]

    # Decode to decode: step 4 reports step 3.
    h.step(decode=True, request_ids=[10], gpu_ms=3.0)
    step_time, line = h.step(decode=True, request_ids=[10], gpu_ms=4.0)
    assert step_time == pytest.approx(0.003)
    assert "time: 3.000 ms [decode + real config <1 rows> + cuda graph OFF] (step 3)" in line
    assert h.tpot(10) == [pytest.approx(0.1), pytest.approx(0.003)]
    assert h.own_work_synced() == []


def test_interval_one_reports_each_step_on_the_next():
    """Interval 1: every step is timed and read by the next, never by itself."""
    h = _Harness(interval=1, generate={10: 8, 11: 3})

    step_time, line = h.step(decode=False, request_ids=[10, 11], gpu_ms=100.0)
    assert step_time == 0.0
    assert "time: n/a [non-decode + real config <2 rows> + cuda graph OFF] (step 1)" in line

    step_time, line = h.step(decode=True, request_ids=[10, 11], gpu_ms=2.0)
    assert step_time == pytest.approx(0.1)
    assert "time: 100.000 ms [non-decode + real config <2 rows> + cuda graph OFF] (step 1)" in line
    assert h.tpot(10)[0] == pytest.approx(0.1)

    # 11 finishes here; its sample for step 2 is filled in its result before publication.
    step_time, line = h.step(decode=True, request_ids=[10, 11], gpu_ms=3.0)
    assert "time: 2.000 ms [decode + real config <2 rows> + cuda graph OFF] (step 2)" in line
    assert h.tpot(11) == [pytest.approx(0.1), pytest.approx(0.002)]
    h.step(decode=True, request_ids=[10], gpu_ms=4.0)
    # The step-4 entry stays reserved until step 5 reads step 4's time.
    assert h.tpot(10)[:3] == [pytest.approx(v) for v in (0.1, 0.002, 0.003)]
    assert h.own_work_synced() == []


def test_ep_dummy_steps():
    """A dummy step in place of the logging step, or of the step it reads."""
    h = _Harness(interval=2, generate={10: 8})

    # Step 2, the logging step for step 1, is a dummy: step 1's entries get step 1's time.
    h.step(decode=False, request_ids=[10], gpu_ms=100.0)
    h.dummy_step()
    step_time, line = h.step(decode=True, request_ids=[10], gpu_ms=5.0)
    assert (step_time, line) == (0.0, None)
    assert h.tpot(10)[0] == pytest.approx(0.1)
    step_time, line = h.step(decode=True, request_ids=[10], gpu_ms=6.0)
    assert "time: 5.000 ms [decode + real config <1 rows> + cuda graph OFF] (step 3)" in line
    assert h.tpot(10) == [pytest.approx(0.1), pytest.approx(0.005)]
    assert h.own_work_synced() == []

    # Step 5, the step a logging step would read, is a dummy: step 6 times itself.
    h.dummy_step()
    step_time, line = h.step(decode=True, request_ids=[10], gpu_ms=7.0)
    assert step_time == pytest.approx(0.007)
    assert "| step 6 |" in line
    assert "time: 7.000 ms [decode + real config <1 rows> + cuda graph OFF] (step 6)" in line
    assert h.tpot(10) == [pytest.approx(v) for v in (0.1, 0.005, 0.007)]
    assert h.own_work_synced() == [5]
