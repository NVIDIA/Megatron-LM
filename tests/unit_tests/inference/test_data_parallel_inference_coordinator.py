# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import itertools
import logging
import multiprocessing
import os
import time
import unittest.mock
from collections import deque
from typing import Dict, List, Optional

import msgpack
import numpy as np
import pytest
import torch

from megatron.core.inference.config import PrefixCachingCoordinatorPolicy
from megatron.core.inference.data_parallel_inference_coordinator import (
    CoordinatorState,
    DataParallelInferenceCoordinator,
)
from megatron.core.inference.data_parallel_inference_coordinator.handlers import (
    HANDLERS,
    handle_engine_reply,
)
from megatron.core.inference.disaggregation.handoff_ownership import (
    HandoffClaimStatus,
    HandoffOwnership,
)
from megatron.core.inference.engines.async_zmq_communicator import AsyncZMQCommunicator
from megatron.core.inference.engines.dynamic.coordinator import _engine_reply_frames
from megatron.core.inference.engines.dynamic_engine import (
    DynamicInferenceEngine,
    EngineState,
    RequestEntry,
)
from megatron.core.inference.headers import Headers
from megatron.core.inference.inference_client import InferenceClient
from megatron.core.inference.inference_request import (
    DynamicInferenceRequest,
    DynamicInferenceRequestRecord,
    Status,
)
from megatron.core.inference.routing import select_engine
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_asyncio_loop
from tests.unit_tests.test_utilities import Utils

try:
    import zmq

    HAVE_ZMQ = True
except ImportError:
    HAVE_ZMQ = False

NUM_REQUESTS = 10
NUM_TOKENS = 2
DEFAULT_PORT = 46581


def test_unclaimed_offer_expiry_fences_claims_but_not_live_readers(monkeypatch):
    clock = unittest.mock.Mock(return_value=10.0)
    monkeypatch.setattr(
        "megatron.core.inference.disaggregation.handoff_ownership.time.monotonic", clock
    )
    ownership = HandoffOwnership(offer_timeout=5)
    ownership.offer(1, b"prefill", require_claim=True)
    ownership.offer(2, b"prefill", require_claim=True)
    ownership.offer(3, b"unfenced-source")
    assert ownership.claim(2, "decode") is HandoffClaimStatus.ACCEPTED
    clock.return_value = 15.0
    assert ownership.claim(1, "late") is HandoffClaimStatus.EXPIRED
    assert ownership.expired_unclaimed() == [(1, b"prefill")]
    assert ownership.expired_unclaimed() == [(1, b"prefill")]  # failed send must retry
    ownership.release(1)
    assert ownership.claim(1, "late") is HandoffClaimStatus.EXPIRED
    assert ownership.claim(2, "other") is HandoffClaimStatus.REJECTED
    assert ownership.claim(99, "unknown") is HandoffClaimStatus.REJECTED
    assert not ownership.expired_unclaimed()
    assert ownership.confirm_terminated("decode") == [(2, b"prefill")]
    assert ownership.source_engine(3) == b"unfenced-source"
    ownership.confirm_terminated("late")
    assert ownership.claim(1, "late") is HandoffClaimStatus.REJECTED
    ownership.offer(1, b"prefill", require_claim=True)
    assert ownership.source_engine(1) is None
    ownership._max_expired_offers = 1
    ownership.offer(4, b"prefill", require_claim=True)
    clock.return_value = 20.0
    ownership.release(4)
    assert ownership.claim(4, "new") is HandoffClaimStatus.EXPIRED
    assert ownership.claim(1, "new") is HandoffClaimStatus.REJECTED


def test_disconnected_client_does_not_interrupt_reply_bookkeeping():
    from tests.unit_tests.inference.coordinator_test_utils import make_coordinator_direct

    coord = make_coordinator_direct()
    coord.known_clients = {b"client"}
    coord.router_socket = unittest.mock.Mock()
    coord.router_socket.send_multipart.side_effect = zmq.ZMQError(zmq.EHOSTUNREACH)
    coord.request_id_to_client_id = {7: b"client"}
    coord.request_id_to_client_request_id = {7: 70}
    coord.client_request_to_request_id = {(b"client", 70): 7}
    coord.request_id_to_rank = {7: b"rank_0"}
    coord._kv_handoff_request_ids = {7}
    coord._pending_kv_handoff_aborts = {7}
    coord._unconfirmed_kv_handoff_ranks = {}
    coord._pending_counts[0] = 1
    coord.disaggregated_runtime = None
    HANDLERS[Headers.REQUEST_ERROR](
        coord, b"rank_0", [Headers.REQUEST_ERROR.value, 7, "failed", True], []
    )
    assert not coord.known_clients
    assert not coord.request_id_to_client_id
    assert not coord._kv_handoff_request_ids
    assert not coord._pending_kv_handoff_aborts
    assert coord._pending_counts[0] == 0
    coord.router_socket.send_multipart.side_effect = zmq.ZMQError(zmq.EINVAL)
    with pytest.raises(zmq.ZMQError):
        coord._send_to_client([b"client", b"payload"])


def test_coordinator_registers_client_kv_handoff_handlers():
    assert Headers.SUBMIT_REQUEST_WITH_KV in HANDLERS
    assert Headers.RELEASE_KV in HANDLERS


def test_invalid_role_registration_replies_without_raising():
    coordinator = unittest.mock.MagicMock()
    coordinator.disaggregated_runtime = None
    coordinator.is_disaggregated_inference.return_value = False

    HANDLERS[Headers.REGISTER_ROLE](
        coordinator, b"engine", [Headers.REGISTER_ROLE.value, "prefill", "nixl", []], []
    )

    reply = msgpack.unpackb(
        coordinator.router_socket.send_multipart.call_args.args[0][1], raw=False
    )
    assert Headers(reply[0]) == Headers.REQUEST_ERROR


def test_native_disaggregation_rejects_multimodal_without_stopping_coordinator():
    coordinator = unittest.mock.MagicMock(
        known_clients={b"client"},
        enable_prefix_caching=False,
        next_request_id=0,
        request_id_to_client_id={},
        request_id_to_client_request_id={},
        client_request_to_request_id={},
    )

    coordinator.is_disaggregated_inference.return_value = True
    coordinator._send_to_client = DataParallelInferenceCoordinator._send_to_client.__get__(
        coordinator
    )
    coordinator._handlers = HANDLERS
    # The spawner closes the pipe once both submissions are drained.
    coordinator.pipe_connection.poll.side_effect = [False, True]
    submissions = [
        [
            b"client",
            msgpack.packb([Headers.SUBMIT_REQUEST.value, request_id, {}, None]),
            msgpack.packb([1]),
            msgpack.packb(None),
            msgpack.packb(media),
            msgpack.packb(None),
        ]
        for request_id, media in [(7, {"image": [b"image"]}), (8, None)]
    ]
    coordinator.router_socket.recv_multipart.side_effect = [*submissions, zmq.Again()]

    DataParallelInferenceCoordinator.start(coordinator)

    coordinator.disaggregated_runtime.route_submit.assert_called_once_with(
        0, msgpack.packb([1]), {}, [], msgpack.packb(None)
    )
    assert coordinator.next_request_id == 1
    assert coordinator.client_request_to_request_id == {(b"client", 8): 0}
    destination, payload = coordinator.router_socket.send_multipart.call_args.args[0]
    assert destination == b"client"
    assert msgpack.unpackb(payload, raw=False) == [
        Headers.REQUEST_ERROR.value,
        7,
        "native disaggregation does not support multimodal requests",
        True,
    ]


class _StubCoordinator:
    """Minimal stand-in exposing only what the submit handlers touch."""

    is_disaggregated_inference = DataParallelInferenceCoordinator.is_disaggregated_inference
    _send_to_client = DataParallelInferenceCoordinator._send_to_client

    def __init__(self, identity=b"engine-0"):
        self.disaggregated_runtime = None
        self.known_clients = {b"client-0"}
        self.next_request_id = 100
        self.request_id_to_client_id = {}
        self.request_id_to_client_request_id = {}
        self.client_request_to_request_id = {}
        self.request_id_to_rank = {}
        self.request_id_to_sampling_params = {}
        self._kv_handoff_request_ids = set()
        self._pending_kv_handoff_aborts = set()
        self._unconfirmed_kv_handoff_ranks = {}
        self.identities_of_data_parallel_ranks = [identity]
        self.identity_to_rank_index = {identity: 0}
        self._pending_counts = np.zeros(1, dtype=np.int64)
        self._identity = identity
        self.sent = []

    def get_least_loaded_data_parallel_rank(self):
        return self._identity

    def _send_to_engine(self, identity, frames):
        # Mirrors the real signature: a list of frames, metadata first. Passing
        # raw bytes here would splay one frame per byte, so assert the shape.
        assert isinstance(frames, list), f"expected a frame list, got {type(frames).__name__}"
        self.sent.append((identity, frames))
        return True


@pytest.mark.parametrize("native_disaggregation", [False, True])
def test_kv_handoff_round_trip_keeps_prompt_in_its_own_frame(native_disaggregation):
    """Client -> coordinator -> engine for a KV handoff, asserting the framing.

    The prompt must never be decoded by the coordinator: it is forwarded as the
    opaque body frame the client packed, byte for byte. Native coordinators
    reject external handoffs before routing or allocating request state.
    """
    prompt_tokens = [11, 22, 33, 44]
    kv_meta = {"agent": "nixl-0"}
    src_block_ids = [7, 8]

    # --- client side: build the frames without needing a live socket ---
    client = InferenceClient.__new__(InferenceClient)
    client.next_request_id = 5
    request_id, frames = InferenceClient._make_kv_handoff_request(
        client, prompt_tokens, SamplingParams(num_tokens_to_generate=4), kv_meta, src_block_ids
    )
    assert request_id == 5
    assert len(frames) == 3, "KV handoff must be framed as [metadata, prompt, src_block_ids]"

    metadata = msgpack.unpackb(frames[0], raw=False)
    assert metadata[0] == Headers.SUBMIT_REQUEST_WITH_KV.value
    assert len(metadata) == 4, "only constant-size fields belong in the metadata frame"
    assert metadata[1] == request_id
    assert metadata[3] == kv_meta
    assert msgpack.unpackb(frames[1], raw=False) == prompt_tokens
    assert msgpack.unpackb(frames[2], raw=False) == src_block_ids

    # --- coordinator side: route it ---
    coordinator = _StubCoordinator()
    if native_disaggregation:
        coordinator.disaggregated_runtime = object()
        coordinator.router_socket = unittest.mock.Mock()
    handler = HANDLERS[Headers.SUBMIT_REQUEST_WITH_KV]
    assert handler(coordinator, b"client-0", metadata, frames[1:]) is None

    if native_disaggregation:
        assert coordinator.sent == []
        assert coordinator.next_request_id == 100
        assert not coordinator.request_id_to_client_id
        assert not coordinator.request_id_to_client_request_id
        assert not coordinator.client_request_to_request_id
        assert not coordinator.request_id_to_rank
        assert not coordinator._kv_handoff_request_ids
        assert not coordinator._pending_kv_handoff_aborts
        assert coordinator._pending_counts[0] == 0
        coordinator.router_socket.send_multipart.assert_called_once()
        destination, error_frame = coordinator.router_socket.send_multipart.call_args.args[0]
        header, rejected_id, reason, source_safe = msgpack.unpackb(error_frame, raw=False)
        assert destination == b"client-0"
        assert header == Headers.REQUEST_ERROR.value and rejected_id == request_id
        assert "Client-supplied KV handoffs" in reason
        assert "native coordinator" in reason and "use SUBMIT_REQUEST" in reason
        assert source_safe is True
        return

    assert len(coordinator.sent) == 1
    identity, out_frames = coordinator.sent[0]
    assert identity == b"engine-0"
    assert len(out_frames) == 3
    # Both body frames are forwarded untouched -- not re-packed.
    assert out_frames[1] is frames[1]
    assert out_frames[2] is frames[2]

    engine_metadata = msgpack.unpackb(out_frames[0], raw=False)
    assert engine_metadata[0] == Headers.SUBMIT_REQUEST_WITH_KV.value
    server_request_id = engine_metadata[1]
    assert coordinator.request_id_to_client_request_id[server_request_id] == request_id
    assert coordinator.request_id_to_rank[server_request_id] == b"engine-0"
    assert 100 in coordinator._kv_handoff_request_ids
    assert not coordinator._pending_kv_handoff_aborts
    assert coordinator._pending_counts[0] == 1

    # --- engine side: the bodies are decoded here, for the first time ---
    assert msgpack.unpackb(out_frames[1], raw=False) == prompt_tokens
    assert msgpack.unpackb(out_frames[2], raw=False) == src_block_ids


def test_kv_handoff_metadata_frame_does_not_grow_with_sequence_length():
    """The metadata frame is the only one the coordinator decodes, so its size
    must not follow the prompt. Build the same request at two prompt lengths and
    require the metadata frame to be byte-identical in length."""
    client = InferenceClient.__new__(InferenceClient)
    sizes = []
    for n_blocks in (1, 64):
        client.next_request_id = 5
        _, frames = InferenceClient._make_kv_handoff_request(
            client,
            list(range(n_blocks * 64)),
            SamplingParams(num_tokens_to_generate=4),
            {"agent": "nixl-0"},
            list(range(n_blocks)),
        )
        sizes.append(len(frames[0]))
    assert sizes[0] == sizes[1], (
        f"metadata frame grew with prompt length ({sizes[0]} -> {sizes[1]} bytes); "
        "something sequence-dependent leaked into it"
    )


def test_kv_handoff_rejects_legacy_single_frame_payload():
    """A pre-split single-frame payload must be rejected, not silently mis-read."""
    coordinator = _StubCoordinator()
    legacy = [Headers.SUBMIT_REQUEST_WITH_KV.value, 1, [1, 2], {}, {}, []]
    HANDLERS[Headers.SUBMIT_REQUEST_WITH_KV](coordinator, b"client-0", legacy, [])
    assert coordinator.sent == []


@pytest.mark.skipif(not HAVE_ZMQ, reason="requires pyzmq")
@pytest.mark.parametrize(
    "initial_state, state_after_resume, resume_broadcast",
    [
        (CoordinatorState.RUNNING, CoordinatorState.RUNNING, False),
        (CoordinatorState.SUSPENDED, CoordinatorState.PAUSED, True),
    ],
)
def test_coordinator_initial_state_decides_whether_resume_is_honored(
    initial_state, state_after_resume, resume_broadcast
):
    """Engines built suspended launch the coordinator SUSPENDED: from RUNNING the same
    RESUME is dropped, which would leave every engine waiting forever."""
    parent, child = multiprocessing.Pipe()
    coordinator = DataParallelInferenceCoordinator(
        child,
        data_parallel_size=0,
        tokenizer=DummyTokenizer(),
        max_requests=1,
        hostname="127.0.0.1",
        initial_state=initial_state,
    )
    try:
        assert parent.recv().startswith("tcp://")
        assert coordinator.state is initial_state

        coordinator.known_clients.add(b"client-0")
        broadcasts = []
        coordinator._broadcast_to_engines = broadcasts.append
        HANDLERS[Headers.RESUME](coordinator, b"client-0", [Headers.RESUME.value], [])
        assert coordinator.state is state_after_resume
        assert broadcasts == ([[Headers.RESUME.value]] if resume_broadcast else [])
    finally:
        coordinator.stop()
        parent.close()


class DummyTokenizer:
    """Dummy tokenizer."""

    def __init__(self, vocab_size: int = 10, bos: int | None = None, eod: int = 0, pad: int = 0):
        self.vocab_size = vocab_size
        self.bos = bos
        self.eod = eod
        self.pad = pad
        self.detokenize_calls = []

    def tokenize(self, prompt):
        if isinstance(prompt, str):
            return [int(tok) % self.vocab_size for tok in prompt.strip().split()]
        return list(prompt)

    def detokenize(self, tokens, skip_special_tokens: bool = False):
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        self.detokenize_calls.append(list(tokens))
        if skip_special_tokens and self.eod in tokens:
            tokens = [tok for tok in tokens if tok != self.eod]
        return " ".join(str(tok) for tok in tokens)


class DummyContext:
    """Dummy inference context."""

    def __init__(self):
        self.active_cnt = 0
        self.step_count = 0
        self.max_requests = 16
        self.block_size_tokens = 64
        self.enable_prefix_caching = False
        self.prefix_caching_coordinator_policy = None
        self.prefix_caching_routing_alpha = 1.0
        self.prefix_cache_ttl_seconds = 300.0
        self.prefix_cache_lru_clock = 0

    def get_active_request_count(self) -> int:
        return self.active_cnt

    def remove_vlm_request_data(self, request_id: int) -> None:
        pass


class DummyController:
    """Dummy inference controller."""

    def __init__(self):
        self.tokenizer = DummyTokenizer()
        self.inference_wrapped_model = None

    def dummy_forward(self):
        pass


class DummyEngine(DynamicInferenceEngine):
    """Dummy inference engine that only implements coordinator-related methods."""

    def __init__(self):
        """We cannot call super().__init__() because it requires complex setup."""
        self.waiting_request_ids = deque()
        self.failed_request_ids: List[int] = []
        self.requests: Dict[int, RequestEntry] = {}
        self.finished_request_count = 0
        self._loop = get_asyncio_loop()
        self.context = DummyContext()
        self.controller = DummyController()
        self._disagg_config = None
        self._kv_transfer_role = None
        self.pending_microbatch = deque()
        self.pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        self.rank = torch.distributed.get_rank()
        self.vision_embedding_cache_max_bytes = 0

        # State machine (mirrors dynamic_engine.py reset()).
        self.state = EngineState.RUNNING
        self._state_events = {k: asyncio.Event() for k in self._STATE_EVENTS}
        self._state_events[EngineState.RUNNING].set()
        self._pending_signals = deque()
        self.resume_request_ids = None
        self.use_coordinator = False

        self.tp_ep_world_size = 1
        self.ep_world_size = 1
        self.ep_consensus_interval = 1  # TODO: add tests for interval > 1 (e.g. verify pausing is delayed by at most N steps)

        self.step_start_event = unittest.mock.MagicMock()
        self.step_end_event = unittest.mock.MagicMock()

        # ZMQ-based world barrier (async-friendly, no NCCL).
        self.zmq_context = zmq.Context()
        total_world_size = torch.distributed.get_world_size()
        self.world_zmq_communicator = AsyncZMQCommunicator(self.zmq_context, process_group=None)
        self.use_synchronous_zmq_collectives = False

    async def run_engine_with_coordinator(self, *, loop=None):
        """Override to bypass @trace_async_exceptions for testability.

        In production, @trace_async_exceptions converts AssertionError to sys.exit(1) -> SystemExit.
        In Python 3.12+, asyncio re-raises SystemExit from tasks in the main thread.
        For tests, we let AssertionErrors propagate directly so pytest.raises can catch them.
        """
        return await DynamicInferenceEngine.run_engine_with_coordinator.__wrapped__(self, loop=loop)

    def suspend(self):
        pass

    def resume(self):
        pass

    def add_request(
        self,
        request_id: int,
        prompt: str,
        sampling_params: Optional[SamplingParams] = None,
        offload_params=None,
    ) -> asyncio.Future[DynamicInferenceRequest]:
        """Dummy add_request."""

        # Mock tokenization to prevent `prompt_tokens == None`.
        prompt_tokens = (
            torch.arange(len(prompt.split())) if isinstance(prompt, str) else torch.tensor(prompt)
        )
        self.requests[request_id] = RequestEntry(
            record=DynamicInferenceRequestRecord.from_request(
                DynamicInferenceRequest(
                    prompt=prompt,
                    prompt_tokens=prompt_tokens,
                    request_id=request_id,
                    sampling_params=sampling_params,
                    status=Status.WAITING_IN_QUEUE,
                )
            ),
            future=self._loop.create_future(),
        )
        self.waiting_request_ids.append(request_id)

        return self.requests[request_id].future

    async def async_step(self, *, verbose: Optional[bool] = False) -> Dict:
        """Dummy async_step."""
        await asyncio.sleep(0)

        # Finish "active" requests.
        finished_requests = []
        to_remove = []
        for request_id, entry in self.requests.items():
            request = entry.record[-1]
            if request.status == Status.ACTIVE_AND_GENERATING_TOKENS:
                request.sampling_params.num_tokens_to_generate -= 1
                if request.sampling_params.num_tokens_to_generate > 0:
                    continue
                request.status = Status.COMPLETED
                self.context.active_cnt -= 1
                finished_request = self._complete_request(entry)
                finished_requests.append(finished_request)
                to_remove.append(request_id)
                # Send signal to coordinator, framed the way a real engine does.
                if self.is_mp_coordinator:
                    self.socket_for_receiving_requests.send_multipart(
                        _engine_reply_frames([finished_request.serialize()])
                    )

        for request_id in to_remove:
            del self.requests[request_id]

        # Activate queued requests. They will "process" for 1 step.
        active_request_ids = []
        while self.waiting_request_ids:
            request_id = self.waiting_request_ids.popleft()
            record = self.requests[request_id].record
            record[-1].status = Status.ACTIVE_AND_GENERATING_TOKENS
            self.context.active_cnt += 1
            active_request_ids.append(request_id)

        return {
            "active_request_ids": active_request_ids,
            "finished_requests": finished_requests,
            "step_time": 0.01,
            "cuda_graph_request_count": 1,
        }


async def cleanup_engine(engine, client=None, timeout=30.0):
    """Disconnect an engine between tests. The coordinator stays alive."""
    task = getattr(engine, 'engine_loop_task', None)
    if task is not None and not task.done():
        if client is not None:
            client.pause_engines()
        try:
            await asyncio.wait_for(engine.wait_until(EngineState.PAUSED), timeout=timeout)
        except (asyncio.TimeoutError, Exception):
            pass

        if client is not None:
            client.stop_engines()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
            # Graceful stop failed — fall back to forcible cleanup.
            for attr in ('expert_parallel_zmq_communicator', 'world_zmq_communicator'):
                comm = getattr(engine, attr, None)
                if comm is not None:
                    comm.close()

            for socket in getattr(engine, 'zmq_sockets', []):
                if not socket.closed:
                    socket.close(linger=0)

            task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                pass

    if client is not None:
        client.stop()


@pytest.fixture
def initialize_model_parallel(request, monkeypatch):
    """Fixture to initialize and destroy model parallel.

    Parameters are passed via request.param as a tuple: (tp, pp, ep).
    Defaults to (1, 1, 1) if not parametrized.
    """
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")

    tp, pp, ep = getattr(request, "param", (1, 1, 1))
    world_size = Utils.world_size
    # Keep node IDs stable when CI selects on eight ranks and recollects on a smaller shard.
    if world_size % (tp * pp * ep):
        pytest.skip(f"world size {world_size} must be divisible by TP {tp} × PP {pp} × EP {ep}")
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=pp,
        expert_model_parallel_size=ep,
    )
    dp = world_size // (tp * pp)
    yield world_size, dp, tp, pp, ep
    Utils.destroy_model_parallel()


@pytest.fixture
def test_case_communicator():
    """A separate ZMQ communicator for test sync barriers.

    Use this instead of engine._world_barrier() when the engine loop may be
    calling _world_barrier() concurrently (e.g. during state transitions).
    """
    ctx = zmq.Context()
    comm = AsyncZMQCommunicator(ctx, process_group=None)
    yield comm
    comm.close()
    ctx.term()


def _spawn_coordinator(port):
    """Spawn a coordinator the way the engine does and wait until it listens. The caller keeps
    the returned pipe end open for as long as the coordinator should live."""
    spawn_context = multiprocessing.get_context('spawn')
    pipe_parent, pipe_child = spawn_context.Pipe()
    ready_event = spawn_context.Event()
    proc = spawn_context.Process(
        target=DataParallelInferenceCoordinator.entrypoint,
        kwargs={
            "pipe_connection": pipe_child,
            "ready_event": ready_event,
            "data_parallel_size": 0,
            "tokenizer": DummyTokenizer(),
            "max_requests": 16,
            "inference_coordinator_port": port,
            "deterministic_mode": False,
        },
    )
    proc.start()
    pipe_child.close()
    # Wait for the coordinator to bind its socket and send the address.
    while not pipe_parent.poll(timeout=0.1):
        assert proc.is_alive(), "Coordinator process died during init"
    dp_addr = pipe_parent.recv()
    ready_event.wait(timeout=10.0)
    return proc, pipe_parent, dp_addr


def test_coordinator_exits_when_spawner_closes_pipe():
    """A spawned coordinator exits cleanly once its spawner closes the pipe, with no client."""
    proc, pipe_parent, _ = _spawn_coordinator(port=None)
    try:
        pipe_parent.close()
        proc.join(timeout=30.0)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join()


@pytest.fixture(scope="class")
def coordinator():
    """Launch a single coordinator process for the entire test class.

    Only rank 0 spawns the coordinator process.  Non-rank-0 processes use a
    placeholder address; the real address is broadcast inside each test's call
    to start_listening_to_data_parallel_coordinator (which broadcasts dp_addr
    from dp_src within the DP process group).

    The coordinator is spawned with data_parallel_size=0 so it doesn't block
    waiting for engines; engines register dynamically via the empty-payload
    re-registration path.
    """
    rank = int(os.environ.get("RANK", "0"))

    if rank == 0:
        proc, pipe_parent, dp_addr = _spawn_coordinator(DEFAULT_PORT)
    else:
        proc = None
        # Placeholder: the engine setup broadcasts rank 0's actual address.
        dp_addr = f"tcp://localhost:{DEFAULT_PORT}"

    yield dp_addr

    # Only rank 0 tears down the coordinator process: closing the pipe tells it to exit.
    if rank == 0 and proc is not None and proc.is_alive():
        pipe_parent.close()
        proc.join(timeout=10.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5.0)


# States where paused stays set: once set during PAUSE, it's only cleared by UNPAUSE.
PAUSED_FAMILY = {
    EngineState.PAUSED,
    EngineState.UNPAUSING,
    EngineState.SUSPENDING,
    EngineState.SUSPENDED,
    EngineState.RESUMING,
    EngineState.STOPPING,
    EngineState.STOPPED,
}


def assert_state(eng, expected):
    """Assert engine state and all four event flags are consistent."""
    assert eng.state == expected, f"Expected state {expected}, got {eng.state}"
    assert eng._state_events[EngineState.RUNNING].is_set() == (
        expected == EngineState.RUNNING
    ), f"RUNNING.is_set()={eng._state_events[EngineState.RUNNING].is_set()} for state={expected}"
    assert eng._state_events[EngineState.PAUSED].is_set() == (
        expected in PAUSED_FAMILY
    ), f"PAUSED.is_set()={eng._state_events[EngineState.PAUSED].is_set()} for state={expected}"
    assert eng._state_events[EngineState.SUSPENDED].is_set() == (
        expected == EngineState.SUSPENDED
    ), f"SUSPENDED.is_set()={eng._state_events[EngineState.SUSPENDED].is_set()} for state={expected}"
    assert eng._state_events[EngineState.STOPPED].is_set() == (
        expected == EngineState.STOPPED
    ), f"STOPPED.is_set()={eng._state_events[EngineState.STOPPED].is_set()} for state={expected}"


class TestCoordinator:
    """Test class for Data Parallel Inference Coordinator."""

    def build_requests(self, num_requests=NUM_REQUESTS, num_tokens=NUM_TOKENS):
        """Build a list of test requests."""
        return [
            ("Hello world!", SamplingParams(num_tokens_to_generate=num_tokens))
            for _ in range(num_requests)
        ]

    @pytest.mark.internal
    @pytest.mark.skipif(not HAVE_ZMQ, reason="pyzmq is required for this test")
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [
            pytest.param((tp, pp, ep), id=f"tp{tp}-pp{pp}-ep{ep}")
            for tp, pp, ep in itertools.product([1, 2], [1, 2], [1, 2])
        ],
        indirect=["initialize_model_parallel"],
    )
    async def test_parallel_configs(
        self, initialize_model_parallel, coordinator, test_case_communicator
    ):
        """Test coordinator with various TP, PP, and EP configurations."""
        dp_addr = coordinator
        port = int(dp_addr.rsplit(":", 1)[-1])
        requests = self.build_requests()
        engine = DummyEngine()
        rank = torch.distributed.get_rank()

        await engine.start_listening_to_data_parallel_coordinator(
            inference_coordinator_port=port, launch_inference_coordinator=False
        )

        # Ensure all engines are registered before submitting requests.
        await asyncio.wait_for(test_case_communicator.all_reduce_max(1), timeout=30.0)

        client = None
        try:
            if rank == 0:
                await asyncio.sleep(0)
                client = InferenceClient(dp_addr)
                client.start()

                futures = [
                    client.add_request(prompt=prompt, sampling_params=params)
                    for prompt, params in requests
                ]
                results = await asyncio.wait_for(asyncio.gather(*futures), timeout=10.0)

                for result in results:
                    assert result["status"] == Status.COMPLETED.name

            await asyncio.wait_for(test_case_communicator.all_reduce_max(1), timeout=30.0)
        finally:
            await cleanup_engine(engine, client)

    @pytest.mark.internal
    @pytest.mark.skipif(not HAVE_ZMQ, reason="pyzmq is required for this test")
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "hostname, expect_warning", [(None, False), ("127.0.0.1", False), ("0.0.0.0", True)]
    )
    async def test_engine_warns_when_bound_beyond_loopback(
        self, initialize_model_parallel, coordinator, caplog, hostname, expect_warning
    ):
        """Binding beyond loopback logs, once on rank 0, that Megatron Inference is not secure."""
        port = int(coordinator.rsplit(":", 1)[-1])
        engine = DummyEngine()
        with caplog.at_level(
            logging.WARNING, logger="megatron.core.inference.engines.dynamic.coordinator"
        ):
            await engine.start_listening_to_data_parallel_coordinator(
                inference_coordinator_port=port,
                launch_inference_coordinator=False,
                hostname=hostname,
            )
        try:
            warned = any("is not secure" in record.getMessage() for record in caplog.records)
            assert warned == (expect_warning and torch.distributed.get_rank() == 0)
        finally:
            # No client is connected, so the engine loop never stops on its own.
            await cleanup_engine(engine, None, timeout=0.5)

    @pytest.mark.internal
    @pytest.mark.skipif(not HAVE_ZMQ, reason="pyzmq is required for this test")
    @pytest.mark.asyncio
    @pytest.mark.parametrize("deserialize", [True, False], ids=["deserialize", "raw"])
    async def test_deserialize_flag(
        self, initialize_model_parallel, coordinator, test_case_communicator, deserialize
    ):
        """Test that the correct response type is returned based on the deserialize flag."""
        dp_addr = coordinator
        port = int(dp_addr.rsplit(":", 1)[-1])
        engine = DummyEngine()
        requests = self.build_requests(num_requests=2)

        await engine.start_listening_to_data_parallel_coordinator(
            inference_coordinator_port=port, launch_inference_coordinator=False
        )

        # Ensure all engines are registered before submitting requests.
        await asyncio.wait_for(test_case_communicator.all_reduce_max(1), timeout=30.0)

        client = None
        try:
            if torch.distributed.get_rank() == 0:
                await asyncio.sleep(0)
                client = InferenceClient(dp_addr, deserialize=deserialize)
                client.start()
                futures = [
                    client.add_request(prompt=prompt, sampling_params=params)
                    for prompt, params in requests
                ]
                results = await asyncio.wait_for(asyncio.gather(*futures), timeout=10.0)
                for result in results:
                    if deserialize:
                        assert isinstance(result, DynamicInferenceRequest)
                        assert result.generated_text == ""
                    else:
                        assert isinstance(result, dict)
                        assert result["generated_text"] == ""
                        assert "requests" not in result

            await asyncio.wait_for(test_case_communicator.all_reduce_max(1), timeout=30.0)
        finally:
            await cleanup_engine(engine, client)

    @pytest.mark.internal
    @pytest.mark.skipif(not HAVE_ZMQ, reason="pyzmq is required for this test")
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "initialize_model_parallel",
        [pytest.param((2, 2, 2), id="tp2-pp2-ep2")],
        indirect=["initialize_model_parallel"],
    )
    async def test_control_logic_lifecycle(
        self, initialize_model_parallel, coordinator, test_case_communicator
    ):
        """Comprehensive lifecycle test for the engine state machine."""
        dp_addr = coordinator
        port = int(dp_addr.rsplit(":", 1)[-1])
        requests = self.build_requests(num_requests=16)
        engine = DummyEngine()
        client = None
        doomed_futures = []
        rank = torch.distributed.get_rank()

        try:
            await engine.start_listening_to_data_parallel_coordinator(
                inference_coordinator_port=port, launch_inference_coordinator=False
            )

            # Synchronize all ranks so every engine has registered.
            # Use test_case_communicator to avoid colliding with engine-internal barriers.
            await asyncio.wait_for(test_case_communicator.all_reduce_max(1), timeout=30.0)

            if rank == 0:
                client = InferenceClient(dp_addr)
                client.start()

                await asyncio.wait_for(engine.wait_until(EngineState.RUNNING), timeout=5.0)
                assert_state(engine, EngineState.RUNNING)

                # Try to submit signals out of FSM order.
                # The coordinator's state machine filters these out.
                client.suspend_engines()
                await asyncio.sleep(0.1)
                assert_state(engine, EngineState.RUNNING)
                client.resume_engines()
                await asyncio.sleep(0.1)
                assert_state(engine, EngineState.RUNNING)
                client.stop_engines()
                await asyncio.sleep(0.1)
                assert_state(engine, EngineState.RUNNING)

                # Submit and complete requests while running.
                futures = [client.add_request(prompt=p, sampling_params=s) for p, s in requests[:2]]
                results = await asyncio.wait_for(asyncio.gather(*futures), timeout=5.0)
                for result in results:
                    assert result["status"] == Status.COMPLETED.name

                # Submit requests while RUNNING, then PAUSE before they drain.
                # These must survive the PAUSE (not be drained during PAUSING).
                pre_pause_futures = [
                    client.add_request(prompt=p, sampling_params=s) for p, s in requests[2:3]
                ]
                client.pause_engines()
                await asyncio.wait_for(engine.wait_until(EngineState.PAUSED), timeout=5.0)
                assert_state(engine, EngineState.PAUSED)

                # Pre-pause requests must NOT have been drained.
                done, pending = await asyncio.wait(pre_pause_futures, timeout=0.5)
                assert len(pending) > 0, "Pre-pause requests should not drain during PAUSING"

                # Try pausing again and see if it breaks.
                client.pause_engines()
                await asyncio.sleep(0.1)
                assert_state(engine, EngineState.PAUSED)

                # Requests submitted while PAUSED should queue, not complete.
                paused_futures = [
                    client.add_request(prompt=p, sampling_params=s) for p, s in requests[3:5]
                ]
                # Use asyncio.wait (not wait_for) so futures aren't cancelled.
                done, pending = await asyncio.wait(paused_futures, timeout=0.5)
                assert len(done) == 0, "No requests should complete while paused"
                assert len(pending) == 2

                # UNPAUSE and verify all in-flight requests (pre-pause + paused) complete.
                client.unpause_engines()
                await asyncio.wait_for(engine.wait_until(EngineState.RUNNING), timeout=5.0)
                all_queued = pre_pause_futures + paused_futures
                results = await asyncio.wait_for(asyncio.gather(*all_queued), timeout=10.0)
                for result in results:
                    assert result["status"] == Status.COMPLETED.name
                assert_state(engine, EngineState.RUNNING)

                # Engine processes new requests normally after unpause.
                futures = [
                    client.add_request(prompt=p, sampling_params=s) for p, s in requests[5:7]
                ]
                results = await asyncio.wait_for(asyncio.gather(*futures), timeout=5.0)
                for result in results:
                    assert result["status"] == Status.COMPLETED.name

                # Suspend.
                client.pause_engines()
                await asyncio.wait_for(engine.wait_until(EngineState.PAUSED), timeout=5.0)
                assert_state(engine, EngineState.PAUSED)

                client.suspend_engines()
                await asyncio.wait_for(engine.wait_until(EngineState.SUSPENDED), timeout=5.0)
                assert_state(engine, EngineState.SUSPENDED)

                # Try pausing again and see if it breaks.
                client.pause_engines()
                await asyncio.sleep(0.1)
                assert_state(engine, EngineState.SUSPENDED)

                # Try suspending again and see if it breaks.
                client.pause_engines()
                await asyncio.sleep(0.1)
                assert_state(engine, EngineState.SUSPENDED)

                # Resume.
                client.resume_engines()
                await asyncio.wait_for(engine.wait_until(EngineState.RESUMED), timeout=5.0)
                assert_state(engine, EngineState.PAUSED)
                assert not engine._state_events[EngineState.SUSPENDED].is_set()

                # Engine processes requests after suspend/resume cycle.
                client.unpause_engines()
                await asyncio.wait_for(engine.wait_until(EngineState.RUNNING), timeout=5.0)

                futures = [
                    client.add_request(prompt=p, sampling_params=s) for p, s in requests[7:10]
                ]
                results = await asyncio.wait_for(asyncio.gather(*futures), timeout=5.0)
                for result in results:
                    assert result["status"] == Status.COMPLETED.name

                # Submit requests that will be cancelled on STOP.
                client.pause_engines()
                await asyncio.wait_for(engine.wait_until(EngineState.PAUSED), timeout=5.0)
                assert_state(engine, EngineState.PAUSED)

                doomed_futures = [
                    client.add_request(prompt=p, sampling_params=s) for p, s in requests[10:13]
                ]

            # Synchronize all ranks before STOP.
            await asyncio.wait_for(test_case_communicator.all_reduce_max(1), timeout=30.0)

            if rank == 0:
                # Verify doomed futures are still pending.
                for f in doomed_futures:
                    assert not f.done(), "Client futures should still be pending"
                client.stop_engines()

            await asyncio.wait_for(engine.wait_until(EngineState.STOPPED), timeout=60.0)
            assert_state(engine, EngineState.STOPPED)

        finally:
            await cleanup_engine(engine, client)

        # cleanup_engine called client.stop() which cancels pending futures.
        if torch.distributed.get_rank() == 0:
            for f in doomed_futures:
                assert f.cancelled(), "Client futures should be cancelled after client.stop()"

    @pytest.mark.internal
    @pytest.mark.skipif(not HAVE_ZMQ, reason="pyzmq is required for this test")
    @pytest.mark.asyncio
    @pytest.mark.parametrize("resume_first", [False, True], ids=["stop", "resume-then-stop"])
    async def test_start_suspended_lifecycle(
        self, initialize_model_parallel, test_case_communicator, resume_first
    ):
        """An engine built suspended answers pause and stop before its first resume().

        The engine spawns its own coordinator here, so the coordinator starts SUSPENDED too.
        """
        requests = self.build_requests(num_requests=2)
        engine = DummyEngine()
        # Mirrors the engine's start_suspended construction.
        engine.state = EngineState.SUSPENDED
        engine._state_events[EngineState.RUNNING].clear()
        engine._state_events[EngineState.PAUSED].set()
        engine._state_events[EngineState.SUSPENDED].set()
        rank = torch.distributed.get_rank()
        client = None
        dp_addr = None

        try:
            dp_addr = await engine.start_listening_to_data_parallel_coordinator(
                inference_coordinator_port=None, launch_inference_coordinator=True
            )
            # Synchronize all ranks so every engine has registered.
            await asyncio.wait_for(test_case_communicator.all_reduce_max(1), timeout=30.0)

            if rank == 0:
                client = InferenceClient(dp_addr)
                client.start()
                assert_state(engine, EngineState.SUSPENDED)

                # The coordinator drops PAUSE while suspended, so this returns only because the
                # engine was built with PAUSED set, as after pause() then suspend().
                client.pause_engines()
                await asyncio.wait_for(engine.wait_until(EngineState.PAUSED), timeout=5.0)
                assert_state(engine, EngineState.SUSPENDED)

                if resume_first:
                    client.resume_engines()
                    await asyncio.wait_for(engine.wait_until(EngineState.RESUMED), timeout=5.0)
                    assert_state(engine, EngineState.PAUSED)
                    client.unpause_engines()
                    await asyncio.wait_for(engine.wait_until(EngineState.RUNNING), timeout=5.0)
                    futures = [client.add_request(prompt=p, sampling_params=s) for p, s in requests]
                    results = await asyncio.wait_for(asyncio.gather(*futures), timeout=10.0)
                    for result in results:
                        assert result["status"] == Status.COMPLETED.name
                    client.pause_engines()
                    await asyncio.wait_for(engine.wait_until(EngineState.PAUSED), timeout=5.0)
                    assert_state(engine, EngineState.PAUSED)

            # Synchronize all ranks before STOP.
            await asyncio.wait_for(test_case_communicator.all_reduce_max(1), timeout=30.0)
            if rank == 0:
                client.stop_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.STOPPED), timeout=60.0)
            assert_state(engine, EngineState.STOPPED)
        finally:
            await cleanup_engine(engine, client)
            process = getattr(engine, "inference_coordinator_process", None)
            if process is not None:
                # STOP alone must have reaped the coordinator the engine spawned.
                alive = process.is_alive()
                if alive:
                    process.terminate()
                    process.join(timeout=5)
                assert not alive, "the engine-spawned coordinator did not shut down"

    @pytest.mark.internal
    @pytest.mark.skipif(not HAVE_ZMQ, reason="pyzmq is required for this test")
    @pytest.mark.asyncio
    async def test_throughput(self, initialize_model_parallel, coordinator, test_case_communicator):
        """Throughput benchmark: measures ZMQ packet rate."""
        _, dp, _, _, _ = initialize_model_parallel
        num_requests = 10**3
        num_iterations = 10

        dp_addr = coordinator
        port = int(dp_addr.rsplit(":", 1)[-1])
        engine = DummyEngine()
        requests = self.build_requests(num_requests=num_requests)

        await engine.start_listening_to_data_parallel_coordinator(
            inference_coordinator_port=port, launch_inference_coordinator=False
        )

        # Ensure all engines are registered before submitting requests.
        await asyncio.wait_for(test_case_communicator.all_reduce_max(1), timeout=30.0)

        client = None
        try:
            if torch.distributed.get_rank() == 0:
                client = InferenceClient(dp_addr)
                client.start()

                start_time = time.time()
                for _ in range(num_iterations):
                    futures = []
                    for prompt, sampling_params in requests:
                        fut = client.add_request(prompt=prompt, sampling_params=sampling_params)
                        futures.append(fut)
                    await asyncio.wait_for(asyncio.gather(*futures), timeout=30.0)
                elapsed_ms = (time.time() - start_time) * 1e3
                total = num_requests * num_iterations // dp
                print(
                    f"ZMQ throughput: {total / elapsed_ms:.2f} requests/ms "
                    f"({total} reqs in {elapsed_ms:.0f} ms)"
                )
            await asyncio.wait_for(test_case_communicator.all_reduce_max(1), timeout=30.0)
        finally:
            await cleanup_engine(engine, client, timeout=60.0)


def _set_hash_rank(coord, h, rank_identity, timestamp):
    """Test helper: set a hash→rank timestamp in the coordinator's dict."""
    rank_idx = coord.identity_to_rank_index[rank_identity]
    coord._hash_table.setdefault(h, {})[rank_idx] = timestamp


def _make_routing_coordinator(
    num_ranks=4, enable_prefix_caching=False, policy=PrefixCachingCoordinatorPolicy.LONGEST_PREFIX
):
    """Create a coordinator with fake rank identities for routing-only tests.

    Thin wrapper around the shared helper in coordinator_test_utils.py.
    """
    from tests.unit_tests.inference.coordinator_test_utils import (
        make_coordinator_direct as _make_coordinator,
    )

    return _make_coordinator(
        data_parallel_size=num_ranks,
        block_size_tokens=64,
        enable_prefix_caching=enable_prefix_caching,
        policy=policy,
        rank_name_template="rank-{}",
    )


class TestRoutingPolicies:
    """Unit tests for routing behavior under different policies and load conditions."""

    @pytest.mark.parametrize(
        "loads,affinity,capacity,alpha,expected",
        [
            ([2, 0], None, None, 0.0, b"a"),
            ([0, 0], None, None, 0.0, b"z"),
            ([0, 2], None, [0.25, 0.75], 1.0, b"a"),
            ([2, 0], None, [0.5, 0.5], 0.0, b"a"),
            ([0, 0], None, [0.5, 0.5], 0.0, b"z"),
            ([1, 0], [1.0, 0.0], [0.25, 1.0], 0.0, b"z"),
            ([1, 0], [1.0, 0.0], [0.25, 1.0], 1.0, b"a"),
            ([0, 0], [1.0, 1.0], [0.25, 1.0], 1.0, b"z"),
        ],
    )
    def test_stateless_selection(self, loads, affinity, capacity, alpha, expected):
        identities = [b"z", b"a"]  # Rank order, not lexical identity order.
        loads = np.array(loads)
        affinity = None if affinity is None else np.array(affinity)
        capacity = None if capacity is None else np.array(capacity)
        for array in (loads, affinity, capacity):
            if array is not None:
                array.flags.writeable = False
        assert (
            select_engine(
                identities,
                loads,
                affinity_scores=affinity,
                available_fractions=capacity,
                routing_alpha=alpha,
            )
            == expected
        )
        assert identities == [b"z", b"a"]
        with pytest.raises(RuntimeError, match="No engines connected"):
            select_engine([], np.array([]))

    @pytest.mark.parametrize("header", [Headers.RELEASE_KV, Headers.RELEASE_KV_OWNER])
    def test_handoff_release_retries_after_source_disconnect(self, header):
        coord = _make_routing_coordinator(num_ranks=1)
        coord.instance_id = "source-instance"
        coord.known_clients = {b"client"}
        for request_id, owner in ((7, "old"), (8, "replacement")):
            coord.handoff_ownership.offer(request_id, b"rank-0")
            assert coord.handoff_ownership.claim(request_id, owner) is HandoffClaimStatus.ACCEPTED
        # Routing eviction is not evidence that the source freed its allocations.
        coord._remove_engine(b"rank-0")
        metadata = (
            [header.value, 7, coord.instance_id]
            if header == Headers.RELEASE_KV
            else [header.value, coord.instance_id, "old"]
        )
        coord.router_socket = unittest.mock.MagicMock(
            send_multipart=unittest.mock.MagicMock(side_effect=zmq.ZMQError(zmq.EHOSTUNREACH))
        )
        HANDLERS[header](coord, b"client", metadata, [])
        # Only delivery to the source was attempted; no successful ACK to the client.
        assert coord.router_socket.send_multipart.call_count == 1
        assert coord.router_socket.send_multipart.call_args.args[0][0] == b"rank-0"
        assert coord.handoff_ownership.source_engine(7) == b"rank-0"
        assert coord.handoff_ownership.claim(7, "other") is HandoffClaimStatus.REJECTED

        coord._handle_rank_registration(b"rank-0")
        coord.router_socket.send_multipart.reset_mock(side_effect=True)
        HANDLERS[header](coord, b"client", metadata, [])
        release, ack = coord.router_socket.send_multipart.call_args_list
        assert release.args[0][0] == b"rank-0"
        assert msgpack.unpackb(release.args[0][1]) == [Headers.RELEASE_KV.value, 7]
        assert ack.args[0][0] == b"client"
        assert coord.handoff_ownership.source_engine(7) is None
        assert coord.handoff_ownership.source_engine(8) == b"rank-0"

    def test_no_prefix_caching_uses_load_balanced(self):
        """When prefix caching is off, routing goes to the least-loaded rank."""
        coord = _make_routing_coordinator(num_ranks=3, enable_prefix_caching=False)
        coord._pending_counts[coord.identity_to_rank_index[b"rank-0"]] = 2
        coord._pending_counts[coord.identity_to_rank_index[b"rank-1"]] = 1

        # rank-2 has the fewest in-flight requests (0).
        assert coord.get_best_data_parallel_rank([]) == b"rank-2"

    def test_empty_hashes_uses_load_balanced(self):
        """Empty hash list falls back to the least-loaded rank."""
        coord = _make_routing_coordinator(num_ranks=4)
        coord._pending_counts[coord.identity_to_rank_index[b"rank-0"]] = 3
        coord._pending_counts[coord.identity_to_rank_index[b"rank-1"]] = 5
        coord._pending_counts[coord.identity_to_rank_index[b"rank-2"]] = 1
        coord._pending_counts[coord.identity_to_rank_index[b"rank-3"]] = 4

        assert coord.get_best_data_parallel_rank([]) == b"rank-2"

    def test_prefix_affinity_routing(self):
        """When prefix caching is on with hashes, scoring picks the best rank."""
        coord = _make_routing_coordinator(
            num_ranks=3,
            enable_prefix_caching=True,
            policy=PrefixCachingCoordinatorPolicy.LONGEST_PREFIX,
        )
        for ident in coord.identities_of_data_parallel_ranks:
            coord._pending_counts[coord.identity_to_rank_index[ident]] = 1

        # Seed a hash on rank-2 so prefix routing prefers it.
        fake_hash = 12345
        _set_hash_rank(coord, fake_hash, b"rank-2", 1)

        chosen = coord.get_best_data_parallel_rank([fake_hash])
        assert chosen == b"rank-2"

    def test_prefix_affinity_beats_free_capacity(self):
        """A rank with a prefix match and capacity is preferred over a free rank."""
        coord = _make_routing_coordinator(
            num_ranks=3,
            enable_prefix_caching=True,
            policy=PrefixCachingCoordinatorPolicy.LONGEST_PREFIX,
        )
        coord._pending_counts[coord.identity_to_rank_index[b"rank-0"]] = 2
        coord._pending_counts[coord.identity_to_rank_index[b"rank-1"]] = 1

        fake_hash = 99999
        _set_hash_rank(coord, fake_hash, b"rank-1", 1)

        # Scoring: rank-1 gets prefix match bonus, which outweighs rank-2's
        # free capacity advantage.
        chosen = coord.get_best_data_parallel_rank([fake_hash])
        assert chosen == b"rank-1"

    def test_free_capacity_wins_when_prefix_rank_is_full(self):
        """A free rank wins when the prefix-matched rank is saturated."""
        coord = _make_routing_coordinator(
            num_ranks=2,
            enable_prefix_caching=True,
            policy=PrefixCachingCoordinatorPolicy.FIRST_PREFIX_BLOCK,
        )
        coord.prefix_caching_routing_alpha = 0.5
        coord._pending_counts[coord.identity_to_rank_index[b"rank-0"]] = 10

        fake_hash = 42
        _set_hash_rank(coord, fake_hash, b"rank-0", 1)

        # mean 5 -> relative_load [+1, -1]; scores tie at 0.5 and the tiebreak
        # goes to the least loaded rank.
        chosen = coord.get_best_data_parallel_rank([fake_hash])
        assert chosen == b"rank-1"

    def test_load_balanced_policy_ignores_prefix(self):
        """LOAD_BALANCED policy routes to the least-loaded rank, ignoring prefix affinity."""
        coord = _make_routing_coordinator(
            num_ranks=3,
            enable_prefix_caching=True,
            policy=PrefixCachingCoordinatorPolicy.LOAD_BALANCED,
        )
        coord._pending_counts[coord.identity_to_rank_index[b"rank-0"]] = 2
        coord._pending_counts[coord.identity_to_rank_index[b"rank-1"]] = 1

        # Seed a prefix match on the most-loaded rank; load balancing must ignore it.
        _set_hash_rank(coord, 99, b"rank-0", 1)

        assert coord.get_best_data_parallel_rank([99]) == b"rank-2"

    def test_reply_routing_survives_engine_removal(self, caplog):
        """A removed engine's queued replies still deliver; never-connected senders assert."""

        def reply(fid):
            """An ENGINE_REPLY as (metadata, body frames), matching the wire format.

            The metadata frame carries only the routing key and the detokenize
            flag; the finished request travels as an opaque body frame.
            """
            metadata = [Headers.ENGINE_REPLY.value, [[fid, True]]]
            bodies = [
                msgpack.packb(
                    {"request_id": fid, "generated_tokens": [10, 11, 12], "sampling_params": {}},
                    use_bin_type=True,
                )
            ]
            return metadata, bodies

        coord = _make_routing_coordinator(num_ranks=2)
        coord.tokenizer = DummyTokenizer()
        coord.request_id_to_client_id = {11: b"client-A"}
        coord.request_id_to_client_request_id = {11: 7}
        coord.client_request_to_request_id = {(b"client-A", 7): 11}
        coord.request_id_to_rank = {}
        coord._kv_handoff_request_ids = {11}
        coord._pending_kv_handoff_aborts = {11}
        coord._unconfirmed_kv_handoff_ranks = {11: b"rank-0"}
        coord.router_socket = unittest.mock.MagicMock()

        # A sender that never registered is a protocol violation.
        with pytest.raises(AssertionError, match="never-connected"):
            handle_engine_reply(coord, b"impostor", *reply(11))
        assert coord.router_socket.send_multipart.call_count == 0
        assert 11 in coord.request_id_to_client_id

        # Removal happens on failed *sends*, so the removed engine's in-flight
        # reply can still arrive - and must reach its client.
        coord._remove_engine(b"rank-0")
        with caplog.at_level(logging.WARNING):
            handle_engine_reply(coord, b"rank-0", *reply(11))
        assert "removed engine" in caplog.text
        assert coord.tokenizer.detokenize_calls == [[10, 11, 12]]
        assert coord.router_socket.send_multipart.call_args[0][0][0] == b"client-A"
        assert 11 not in coord.request_id_to_client_id
        assert not coord._kv_handoff_request_ids
        assert not coord._pending_kv_handoff_aborts
        assert not coord._unconfirmed_kv_handoff_ranks

        # A duplicated or delayed completion cannot be routed after the first
        # reply releases its client mapping, but it must not kill the coordinator.
        with caplog.at_level(logging.WARNING):
            handle_engine_reply(coord, b"rank-0", *reply(11))
        assert "duplicate or late ENGINE_REPLY" in caplog.text
        assert coord.router_socket.send_multipart.call_count == 1

    def test_unsafe_terminal_error_keeps_routing_until_safety_ack(self):
        coord = _make_routing_coordinator(num_ranks=1)
        coord.router_socket = unittest.mock.MagicMock()
        coord.known_clients = {b"client-A"}
        coord.request_id_to_client_id = {11: b"client-A"}
        coord.request_id_to_client_request_id = {11: 7}
        coord.client_request_to_request_id = {(b"client-A", 7): 11}
        coord.request_id_to_rank = {11: b"rank-0"}
        coord._kv_handoff_request_ids = {11}
        coord._unconfirmed_kv_handoff_ranks = {}
        coord._pending_counts[0] = 1

        HANDLERS[Headers.REQUEST_ERROR](
            coord, b"rank-0", [Headers.REQUEST_ERROR.value, 11, "failed", False], []
        )

        assert coord.request_id_to_client_id == {11: b"client-A"}
        assert coord.request_id_to_client_request_id == {11: 7}
        assert coord.client_request_to_request_id == {(b"client-A", 7): 11}
        assert coord.request_id_to_rank == {11: b"rank-0"}
        assert coord._kv_handoff_request_ids == {11}
        assert coord._pending_counts[0] == 1

        abort = [Headers.ABORT_REQUEST.value, 7]
        HANDLERS[Headers.ABORT_REQUEST](coord, b"client-A", abort, [])
        destination, metadata = coord.router_socket.send_multipart.call_args.args[0]
        assert destination == b"rank-0"
        assert msgpack.unpackb(metadata) == [Headers.ABORT_REQUEST.value, 11, True]
        assert coord._pending_kv_handoff_aborts == {11}
        coord.router_socket.send_multipart.reset_mock()
        coord._handle_rank_registration(b"rank-0")
        coord.router_socket.send_multipart.assert_called_once()
        destination, metadata = coord.router_socket.send_multipart.call_args.args[0]
        assert destination == b"rank-0"
        assert msgpack.unpackb(metadata) == [Headers.ABORT_REQUEST.value, 11, True]
        assert coord._pending_kv_handoff_aborts == {11}

        HANDLERS[Headers.REQUEST_ABORTED](
            coord, b"rank-0", [Headers.REQUEST_ABORTED.value, 11, True], []
        )

        assert coord.request_id_to_client_id == {}
        assert coord.request_id_to_client_request_id == {}
        assert coord.client_request_to_request_id == {}
        assert coord.request_id_to_rank == {}
        assert not coord._kv_handoff_request_ids
        assert not coord._pending_kv_handoff_aborts
        assert coord._pending_counts[0] == 0

    def test_abort_after_reconnect_targets_unconfirmed_owner(self):
        coord = _make_routing_coordinator(num_ranks=1)
        coord.router_socket = unittest.mock.MagicMock()
        coord.known_clients = {b"client-A"}
        coord.client_request_to_request_id = {(b"client-A", 7): 11}
        coord._kv_handoff_request_ids = {11}
        coord._unconfirmed_kv_handoff_ranks = {11: b"rank-0"}

        HANDLERS[Headers.ABORT_REQUEST](coord, b"client-A", [Headers.ABORT_REQUEST.value, 7], [])

        coord.router_socket.send_multipart.assert_called_once()
        destination, metadata = coord.router_socket.send_multipart.call_args.args[0]
        assert destination == b"rank-0"
        assert msgpack.unpackb(metadata) == [Headers.ABORT_REQUEST.value, 11, True]

    @pytest.mark.parametrize(
        "request_id,expected",
        [(11, [Headers.ABORT_REQUEST.value, 11, True]), (12, [Headers.ABORT_REQUEST.value, 12])],
    )
    def test_abort_after_reconnect_with_surviving_assignment(self, request_id, expected):
        coord = _make_routing_coordinator(num_ranks=1)
        coord.router_socket = unittest.mock.MagicMock()
        coord.known_clients = {b"client-A"}
        coord.client_request_to_request_id = {(b"client-A", 7): request_id}
        coord.request_id_to_rank = {11: b"rank-0", 12: b"rank-0"}
        coord._kv_handoff_request_ids = {11}
        coord._handle_rank_registration(b"rank-0")

        HANDLERS[Headers.ABORT_REQUEST](coord, b"client-A", [Headers.ABORT_REQUEST.value, 7], [])

        coord.router_socket.send_multipart.assert_called_once()
        destination, metadata = coord.router_socket.send_multipart.call_args.args[0]
        assert destination == b"rank-0"
        assert msgpack.unpackb(metadata) == expected

    def test_late_partial_reply_is_ignored(self, caplog):
        coord = _make_routing_coordinator(num_ranks=1)
        coord.router_socket = unittest.mock.MagicMock()
        coord.request_id_to_client_id = {}
        coord.request_id_to_client_request_id = {}

        with caplog.at_level(logging.WARNING):
            HANDLERS[Headers.ENGINE_REPLY_PARTIAL](
                coord,
                b"rank-0",
                [Headers.ENGINE_REPLY_PARTIAL.value, [11]],
                [msgpack.packb({"request_id": 11}, use_bin_type=True)],
            )

        assert "late ENGINE_REPLY_PARTIAL" in caplog.text
        coord.router_socket.send_multipart.assert_not_called()


def test_engine_reply_defaults_to_detokenizing():
    """A client that says nothing still gets its reply detokenized.

    Coordinator-side detokenization was unconditional before reply bodies became
    opaque frames. Keeping the default on means the frames change is invisible to
    clients that relied on it; only a client that opts out pays nothing for it.
    """
    from megatron.core.inference.sampling_params import SamplingParams

    metadata = msgpack.unpackb(
        _engine_reply_frames([{"request_id": 3, "sampling_params": SamplingParams().serialize()}])[
            0
        ],
        raw=False,
    )
    assert metadata[1] == [[3, True]]


@pytest.mark.single_rank
def test_engine_reply_honours_an_opt_out():
    """A client that detokenizes for itself lets the coordinator skip the body."""
    from megatron.core.inference.sampling_params import SamplingParams

    params = SamplingParams(detokenize_generations=False).serialize()
    metadata = msgpack.unpackb(
        _engine_reply_frames([{"request_id": 4, "sampling_params": params}])[0], raw=False
    )
    assert metadata[1] == [[4, False]]
