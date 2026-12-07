# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""An expert-parallel decode pair stays in collective lockstep when a handoff needs no forward.

One rank of an EP2 decode engine admits an imported handoff that ends without a decode
forward (its transferred token finishes it, or it was cancelled, or its transfer failed),
while its peer decodes a live request. Both ranks run the real coordinator loop with its
ZMQ EP consensus. Before each EP collective pass, a gloo exchange pairs the two ranks'
passes: a rank that skips a step's passes leaves its peer waiting there while it waits in
the next consensus, and the gloo timeout turns that deadlock into a test failure.
"""

import asyncio
from datetime import timedelta
from functools import partial
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from megatron.core.inference.config import AsyncScheduleMode
from megatron.core.inference.disaggregation.decode_admission import additional_decode_blocks
from megatron.core.inference.disaggregation.pending_handoff_imports import PendingKvImport
from megatron.core.inference.engines.dynamic_engine import EngineState
from megatron.core.inference.inference_request import compute_block_hashes_batched
from tests.unit_tests.inference.engines import disagg_test_utils as dtu
from tests.unit_tests.inference.engines import test_dynamic_engine as dynamic_tests
from tests.unit_tests.test_utilities import Utils

MOE_CONFIG = partial(dynamic_tests.TransformerConfig, moe_token_dispatcher_type="alltoall")
MOE_SPEC = partial(dynamic_tests.get_gpt_layer_with_transformer_engine_spec, moe_grouped_gemm=True)
BASE, MTP = 1, 2  # EP pass kinds exchanged by the witness.
TIMEOUT = timedelta(seconds=120)


@pytest.fixture
def ep2_world():
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    assert dist.get_world_size() == 2, "the EP decode pair runs in the two-rank profile"
    # Separate groups: the loop driver and the pass witness issue gloo collectives concurrently.
    control = dist.new_group(backend="gloo", timeout=TIMEOUT)
    witness = dist.new_group(backend="gloo", timeout=TIMEOUT)
    yield control, witness
    dist.destroy_process_group(witness)
    dist.destroy_process_group(control)
    Utils.destroy_model_parallel()


def _completed_import(engine, request_id, tokens, params):
    """A handoff whose transfer into decode-owned storage already completed."""
    context = engine.context
    block_size = context.block_size_tokens
    resume_tokens = [7 + depth for depth in range(context.num_speculative_tokens + 1)]
    prompt_blocks = (len(tokens) + block_size - 1) // block_size
    continuation = additional_decode_blocks(
        len(tokens),
        len(resume_tokens),
        block_size,
        mtp_kv_cache=getattr(context, "enable_mtp_kv_cache", False),
    )
    blocks = context.kv_block_allocator.allocate_memory_blocks(prompt_blocks + continuation)
    blocks = [int(block) for block in blocks.tolist()]
    pending = PendingKvImport(
        request_id=request_id,
        prompt=tokens,
        sampling_params=params,
        local_blocks=blocks[:prompt_blocks],
        continuation_blocks=blocks[prompt_blocks:],
        hashes=compute_block_hashes_batched(torch.tensor(tokens), block_size),
        cached_prefix_block_count=0,
        handle=None,
        future=engine._loop.create_future(),
        resume_tokens=resume_tokens,
    )
    engine._pending_kv_imports.append(pending)
    return pending


class _PassWitness:
    """Pair every EP collective pass with the peer's, recording the agreed kinds."""

    def __init__(self, engine, control):
        self.controller = engine.controller
        self.control = control
        self.kinds = []

    def _exchange(self, kind):
        kinds = [torch.zeros(1, dtype=torch.int64) for _ in range(2)]
        dist.all_gather(kinds, torch.tensor([kind]), group=self.control)
        assert [int(value) for value in kinds] == [kind, kind], "EP peers ran different passes"
        self.kinds.append(kind)

    def __enter__(self):
        controller = self.controller
        mtp_runs = controller.num_speculative_tokens > 0 and controller.num_mtp_depths > 0
        self._patches = []
        for name, kind, issues in (
            ("_dynamic_step_forward_logits", BASE, True),
            ("_compute_serial_mtp_and_sample", MTP, True),
            ("_run_dummy_serial_mtp_forward", MTP, mtp_runs),
        ):
            original = getattr(controller, name)

            def witnessed(*args, _original=original, _kind=kind, _issues=issues, **kwargs):
                if _issues:
                    self._exchange(_kind)
                return _original(*args, **kwargs)

            patch = mock.patch.object(controller, name, side_effect=witnessed)
            patch.start()
            self._patches.append(patch)
        return self

    def __exit__(self, *exc):
        for patch in self._patches:
            patch.stop()


async def _run_until_settled(engine, future, control):
    """Run the live loop until both ranks' handoffs settle, then pause and stop it."""
    done = torch.zeros(1, dtype=torch.int32)
    while True:
        assert not engine.engine_loop_task.done(), "the engine loop exited"
        await asyncio.sleep(0.01)
        done.fill_(int(future.done()))
        work = dist.all_reduce(done, op=dist.ReduceOp.MIN, group=control, async_op=True)
        while not work.is_completed():
            await asyncio.sleep(0.001)
        work.wait()
        if done.item():
            break
    engine.state = EngineState.PAUSING
    engine._state_events[EngineState.RUNNING].clear()
    await asyncio.wait_for(engine.wait_until(EngineState.PAUSED), timeout=60)
    engine.state = EngineState.STOPPING
    await asyncio.wait_for(asyncio.shield(engine.engine_loop_task), timeout=60)


@pytest.mark.parametrize("num_speculative_tokens", [0, 2], ids=["mtp0", "mtp2"])
@pytest.mark.parametrize("outcome", ["finished-by-transferred-token", "cancelled", "failed"])
@mock.patch.object(dynamic_tests, "TransformerConfig", MOE_CONFIG)
@mock.patch.object(dynamic_tests, "get_gpt_layer_with_transformer_engine_spec", MOE_SPEC)
@torch.inference_mode()
def test_handoff_without_a_forward_keeps_the_ep_pair_in_lockstep(
    ep2_world, outcome, num_speculative_tokens
):
    control, witness_group = ep2_world
    config = dtu.disagg_config(
        expert_model_parallel_size=2,
        use_moe_layer_spec=True,
        num_speculative_tokens=num_speculative_tokens,
        async_sched_mode=AsyncScheduleMode.ASYNC,
    )
    rank = dist.get_rank()
    with dtu.real_engine(config, role="decode") as engine:
        assert engine.controller._moe_dispatch_spans_ranks()
        engine._loop.run_until_complete(
            engine.start_listening_to_data_parallel_coordinator(
                inference_coordinator_port=1,
                launch_inference_coordinator=False,
                hostname="127.0.0.1",
            )
        )
        if rank == 0:
            # The handoff this rank admits adds no live row to its batch.
            params = dtu.sampling(1 if outcome == "finished-by-transferred-token" else 8)
            pending = _completed_import(engine, 201, dtu.prompt(40), params)
            if outcome == "cancelled":
                assert engine.abort_kv_handoff(201)
            elif outcome == "failed":
                pending.local_error = RuntimeError("the prefill peer failed before sending")
        else:
            # A live request that decodes across several consensus rounds.
            pending = _completed_import(engine, 202, dtu.prompt(24), dtu.sampling(48))
        future = pending.future
        dist.barrier(group=control)
        with _PassWitness(engine, witness_group) as witness:
            engine._loop.run_until_complete(_run_until_settled(engine, future, control))

        # The witness already failed on any mismatched pair; the sequences must also agree in length.
        assert dtu.exchange(witness.kinds, control) == witness.kinds
        assert witness.kinds.count(BASE) > 2
        if rank == 0:
            if outcome == "finished-by-transferred-token":
                assert future.result().generated_tokens == [pending.resume_tokens[0]]
            elif outcome == "cancelled":
                assert future.cancelled()
            else:
                assert isinstance(future.exception(), RuntimeError)
        else:
            assert len(future.result().generated_tokens) == 48
        dtu.assert_released(engine)
