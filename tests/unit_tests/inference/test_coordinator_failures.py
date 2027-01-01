# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import threading
from collections import Counter, deque
from unittest.mock import Mock, patch

import msgpack
import pytest
import torch
import zmq
from zmq.utils.monitor import recv_monitor_message

from megatron.core.inference.disaggregation.engine import StateHandoffDynamicInferenceEngine
from megatron.core.inference.headers import Headers
from megatron.core.inference.inference_client import InferenceClient, InferenceRequestError
from megatron.core.inference.inference_request import DynamicInferenceRequest, Status
from megatron.core.inference.sampling_params import SamplingParams
from tests.unit_tests.inference.coordinator_pairwise_utils import CoordinatorThread, until

pytestmark = pytest.mark.single_rank

REPLY_TIMEOUT = 30.0


class _ObservedSocket:
    """Observe reply frames without replacing transport or client parsing."""

    def __init__(self, socket):
        self.socket, self.replies = socket, Counter()
        self.terminal_metadata = []
        self.partial_request_ids = []

    def __getattr__(self, name):
        return getattr(self.socket, name)

    def recv_multipart(self, *args, **kwargs):
        frames = self.socket.recv_multipart(*args, **kwargs)
        metadata = msgpack.unpackb(frames[0], raw=False)
        if metadata[0] == Headers.ENGINE_REPLY.value:
            self.replies[metadata[1]] += 1
        if metadata[0] == Headers.ENGINE_REPLY_PARTIAL.value:
            self.partial_request_ids.append(metadata[1])
        if metadata[0] in (Headers.ENGINE_REPLY.value, Headers.REQUEST_ERROR.value):
            self.terminal_metadata.append(metadata)
        return frames


class _CoordinatorRuntime(CoordinatorThread):
    def __init__(self):
        self.monitor_endpoint = "inproc://coordinator-monitor"
        super().__init__(
            0, None, setup=lambda c: c.router_socket.monitor(self.monitor_endpoint, zmq.EVENT_ALL)
        )
        assert self.ready.wait(timeout=5.0)
        self.monitor = self.coordinator.context.socket(zmq.PAIR)
        self.monitor.connect(self.monitor_endpoint)

    @property
    def processed(self):
        return Counter(event["header"] for event in self.events)

    def assert_healthy(self):
        if self.errors:
            raise AssertionError("coordinator thread failed") from self.errors[0]
        assert self.thread.is_alive(), "coordinator loop exited unexpectedly"

    def shutdown(self):
        self.pipe.close()  # tells the coordinator to exit
        # disable_monitor() blocks without a live peer; context.term() blocks until it is closed.
        assert self.monitor_released.wait(5.0), "coordinator loop did not exit"
        self.monitor.close(linger=0)
        self.thread.join(timeout=5.0)
        assert not self.thread.is_alive(), "coordinator thread did not stop"
        if self.errors:
            raise AssertionError("coordinator thread failed") from self.errors[0]

    async def wait_for_disconnect(self):
        def disconnected():
            while self.monitor.poll(0):
                if recv_monitor_message(self.monitor)["event"] == zmq.EVENT_DISCONNECTED:
                    return True

        await _eventually(disconnected, "coordinator did not observe disconnect")

    async def wait_for_engine(self, engine):
        ranks = self.coordinator.identities_of_data_parallel_ranks
        await _eventually(lambda: engine.identity in ranks, "engine did not register")


class _EnginePeer:
    def __init__(self, address, identity):
        self.identity, self.context = identity, zmq.Context()
        self.socket = self.context.socket(zmq.DEALER)
        self.socket.setsockopt(zmq.IDENTITY, identity)
        self.socket.connect(address)
        self.socket.send(b"")

    def receive_request(self):
        assert self.socket.poll(5000) & zmq.POLLIN, "engine did not receive request"
        metadata = msgpack.unpackb(self.socket.recv_multipart()[0], raw=False)
        assert Headers(metadata[0]) in (Headers.SUBMIT_REQUEST, Headers.SUBMIT_REQUEST_WITH_KV)
        return metadata[1]

    def disconnect(self):
        self.socket.send(msgpack.packb([Headers.DISCONNECT.value], use_bin_type=True))

    def send_reply(self, request_id, *, partial=False):
        header = Headers.ENGINE_REPLY_PARTIAL if partial else Headers.ENGINE_REPLY
        request_ids = [request_id] if partial else [[request_id, False]]
        body = (
            {"request_id": request_id, "new_tokens": [1]}
            if partial
            else DynamicInferenceRequest(
                request_id=request_id,
                prompt_tokens=torch.empty(0, dtype=torch.int64),
                sampling_params=SamplingParams(detokenize_generations=False),
                status=Status.COMPLETED,
            ).serialize()
        )
        metadata = msgpack.packb([header.value, request_ids], use_bin_type=True)
        self.socket.send_multipart([metadata, msgpack.packb(body, use_bin_type=True)])

    def close(self):
        self.socket.close(linger=0)
        self.context.term()


@pytest.fixture
def coordinator_runtime():
    runtime = _CoordinatorRuntime()
    yield runtime
    runtime.shutdown()


def _start_client(runtime, *, deserialize=False):
    client = InferenceClient(runtime.address, deserialize=deserialize)
    client.socket = _ObservedSocket(client.socket)
    client.start(connect_timeout_seconds=5.0)
    return client


async def _eventually(predicate, message):
    # Failure paths log on the coordinator thread; slow log storage can stall them.
    try:
        await until(predicate, timeout=REPLY_TIMEOUT)
    except TimeoutError:
        raise AssertionError(message) from None


def _assert_reply(reply, status=Status.FAILED):
    if isinstance(reply, DynamicInferenceRequest):
        reply = reply.serialize()
    assert reply["status"] == status.name
    if status == Status.FAILED:
        assert [event["type"] for event in reply["events"]].count("FAIL") == 1


def test_send_to_client_reraises_other_errors(coordinator_runtime):
    coordinator = coordinator_runtime.coordinator
    error = zmq.ZMQError(zmq.EINVAL)
    with patch.object(coordinator.router_socket, "send_multipart", side_effect=error):
        with pytest.raises(zmq.ZMQError) as caught:
            coordinator._send_to_client([b"client", b"reply"])
    assert caught.value is error


@pytest.mark.asyncio
async def test_engine_disconnect_fails_owned_request_and_ignores_late_reply(coordinator_runtime):
    runtime = coordinator_runtime
    coordinator = runtime.coordinator
    engine = _EnginePeer(runtime.address, b"removed-engine")
    first_client, second_client = [_start_client(runtime) for _ in range(2)]
    try:
        await runtime.wait_for_engine(engine)
        futures = [
            first_client.add_request([1, 2], SamplingParams(num_tokens_to_generate=1)),
            second_client.add_request([3, 4], SamplingParams(num_tokens_to_generate=1)),
        ]
        resolved = []
        for future in futures:
            future.add_done_callback(resolved.append)
        server_request_ids = [engine.receive_request(), engine.receive_request()]
        await _eventually(lambda: runtime.processed[Headers.SUBMIT_REQUEST] == 2, "not admitted")
        assert set(coordinator.request_id_to_rank.values()) == {engine.identity}
        assert coordinator._pending_counts.tolist() == [2]
        coordinator.request_id_to_sampling_params[server_request_ids[0]]["streaming_interval"] = 0
        engine.disconnect()
        replies = await asyncio.wait_for(asyncio.gather(*futures), timeout=REPLY_TIMEOUT)
        by_id = {reply["request_id"]: reply for reply in replies}
        assert by_id[server_request_ids[0]]["sampling_params"] == SamplingParams().serialize()
        assert by_id[server_request_ids[1]]["sampling_params"]["num_tokens_to_generate"] == 1
        for reply in replies:
            _assert_reply(reply)
        assert {reply["request_id"] for reply in replies} == set(server_request_ids)
        await _eventually(
            lambda: engine.identity not in coordinator.identities_of_data_parallel_ranks,
            "engine was not removed",
        )
        runtime.assert_requests_retired()
        assert coordinator._pending_counts.size == 0
        for server_request_id in server_request_ids:
            engine.send_reply(server_request_id)
        await _eventually(
            lambda: runtime.processed[Headers.ENGINE_REPLY] == len(server_request_ids),
            "late finals were not processed",
        )
        runtime.assert_healthy()
        assert Counter(resolved) == Counter(futures)
        # These real replies follow the already-observed late-handler completions.
        engine.socket.send(b"")
        await runtime.wait_for_engine(engine)
        for client in (first_client, second_client):
            barrier = client.add_request([9], SamplingParams(num_tokens_to_generate=1))
            engine.send_reply(engine.receive_request())
            _assert_reply(await asyncio.wait_for(barrier, 5.0), Status.COMPLETED)
            assert not client.listener_task.done()
        assert first_client.socket.replies == second_client.socket.replies == {0: 1, 1: 1}
        runtime.assert_requests_retired()
        assert coordinator._pending_counts.tolist() == [0]
    finally:
        first_client.stop()
        second_client.stop()
        engine.close()


@pytest.mark.parametrize("role", ["decode", "prefill"])
@pytest.mark.parametrize(
    "terminal", [Headers.ENGINE_REPLY, Headers.REQUEST_ABORTED, Headers.REQUEST_ERROR]
)
def test_replayed_abort_only_acknowledges_retired_decode_request(role, terminal):
    def new_engine():
        engine = object.__new__(StateHandoffDynamicInferenceEngine)
        engine._initialize_disaggregation_state()
        engine._kv_transfer_role = role
        engine.use_coordinator = engine.is_mp_coordinator = True
        engine.prompt_preparer = None
        engine.requests = {}
        engine.failed_request_ids = []
        engine._pending_signals = deque()
        engine.model_parallel_publisher_socket = Mock()
        engine.socket_for_receiving_requests = Mock(identity=b"mp-coord-0")
        return engine

    engine = new_engine()
    socket = engine.socket_for_receiving_requests
    failed, quarantined, retired = 11, 12, 13
    replay = [msgpack.packb([Headers.ABORT_REQUEST.value, retired, True])]
    if terminal == Headers.ENGINE_REPLY:
        engine.local_metadata_ledger_enabled = False
        engine.payload_stager = None
        request = DynamicInferenceRequest(
            request_id=retired,
            prompt_tokens=torch.tensor([1]),
            sampling_params=SamplingParams(),
            status=Status.COMPLETED,
        )
        engine._send_requests_to_coordinator([request])
        socket.send_multipart.assert_called_once()
    elif terminal == Headers.REQUEST_ABORTED:
        engine._notify_request_aborted(retired, source_safe=True)
    else:
        engine._notify_request_error(retired, RuntimeError("failed"), source_safe=True)

    # A replacement can reuse the socket identity without owning the original import.
    replacement = new_engine()
    replacement_socket = replacement.socket_for_receiving_requests
    replacement_socket.recv_multipart.side_effect = [replay, zmq.Again()]
    assert replacement.schedule_requests() == 1
    replacement_socket.send.assert_not_called()

    if role == "decode":
        # Unsafe handoffs take precedence even if a prior confirmation exists.
        engine._notify_request_aborted(failed, source_safe=True)
        engine._notify_request_aborted(quarantined, source_safe=True)
        if isinstance(engine._failed_handoff_requests, dict):
            engine._failed_handoff_requests[failed] = Mock(request_id=failed)
        else:
            engine._failed_handoff_requests.add(failed)
        engine._quarantined_kv_imports.append(
            Mock(
                request_id=quarantined,
                handle=Mock(storage_safe=False),
                dsa_handle=None,
                ssm=None,
                destinations_safe=True,
            )
        )
    socket.send.reset_mock()
    socket.recv_multipart.side_effect = [
        [msgpack.packb([Headers.ABORT_REQUEST.value, retired])],
        zmq.Again(),
    ]
    assert engine.schedule_requests() == 1
    socket.send.assert_not_called()

    socket.recv_multipart.side_effect = [
        [msgpack.packb([Headers.ABORT_REQUEST.value, failed, True])],
        [msgpack.packb([Headers.ABORT_REQUEST.value, quarantined, True])],
        replay,
        zmq.Again(),
    ]

    assert engine.schedule_requests() == 3
    if role == "decode":
        socket.send.assert_called_once_with(
            msgpack.packb([Headers.REQUEST_ABORTED.value, retired, True])
        )
        socket.send.reset_mock()
        engine.add_request_with_kv_handoff = Mock()
        submit = [
            msgpack.packb(
                [Headers.SUBMIT_REQUEST_WITH_KV.value, retired, SamplingParams().serialize(), {}]
            ),
            msgpack.packb([1]),
            msgpack.packb([0]),
        ]
        socket.recv_multipart.side_effect = [submit, replay, zmq.Again()]
        assert engine.schedule_requests() == 2
        engine.add_request_with_kv_handoff.assert_called_once()
        socket.send.assert_not_called()
    else:
        socket.send.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "abort_first,confirmation",
    [
        (True, Headers.REQUEST_ABORTED),
        (False, Headers.ENGINE_REPLY),
        (False, Headers.REQUEST_ERROR),
    ],
)
async def test_decode_disconnect_does_not_acknowledge_kv_handoff_source_safety(
    coordinator_runtime, abort_first, confirmation
):
    runtime = coordinator_runtime
    coordinator = runtime.coordinator
    engine = _EnginePeer(runtime.address, b"decode")
    client = _start_client(runtime)
    try:
        await runtime.wait_for_engine(engine)
        stream = client.add_request_with_kv_handoff_streaming(
            [1, 2], SamplingParams(num_tokens_to_generate=1), {"agent": "prefill"}, [7]
        )
        request_id = stream.request_id
        server_request_id = engine.receive_request()
        engine.send_reply(server_request_id, partial=True)
        assert await asyncio.wait_for(anext(stream), REPLY_TIMEOUT) == {
            "partial": {"request_id": server_request_id, "new_tokens": [1]}
        }
        if abort_first:
            engine.close()
            engine = None
            await runtime.wait_for_disconnect()
            # Forwarding the abort discovers that the decode route is gone.
            ack = client.abort_request_and_wait(request_id)
            await _eventually(lambda: client.socket.terminal_metadata, "missing disconnect failure")
        else:
            other = _EnginePeer(runtime.address, b"other-decode")
            try:
                await runtime.wait_for_engine(other)
                other.send_reply(server_request_id, partial=True)
                other.disconnect()
                await _eventually(
                    lambda: runtime.processed[Headers.DISCONNECT] == 1,
                    "non-owner did not disconnect",
                )
                assert runtime.processed[Headers.ENGINE_REPLY_PARTIAL] == 2
            finally:
                other.close()
            engine.disconnect()
            with pytest.raises(InferenceRequestError, match="disconnected") as error:
                await asyncio.wait_for(anext(stream), REPLY_TIMEOUT)
            assert error.value.source_safe is False
            ack = client.abort_request_and_wait(request_id)

        assert client.socket.terminal_metadata == [
            [Headers.REQUEST_ERROR.value, request_id, "engine b'decode' disconnected", False]
        ]
        await _eventually(lambda: runtime.processed[Headers.ABORT_REQUEST] == 1, "missing abort")
        assert coordinator._pending_counts.size == 0
        client_id = coordinator.request_id_to_client_id[server_request_id]
        if abort_first:
            other = _EnginePeer(runtime.address, b"other-decode")
            try:
                await runtime.wait_for_engine(other)
                assert not other.socket.poll(0)
                other.send_reply(server_request_id, partial=True)
                other.socket.send(
                    msgpack.packb([Headers.REQUEST_ABORTED.value, server_request_id, True])
                )
                other.socket.send(
                    msgpack.packb([Headers.REQUEST_ERROR.value, server_request_id, "err", True])
                )
                other.send_reply(server_request_id)
                await _eventually(
                    lambda: runtime.processed[Headers.ENGINE_REPLY] == 1,
                    "non-owner replies were not processed",
                )
                assert runtime.processed[Headers.REQUEST_ABORTED] == 1
                assert runtime.processed[Headers.REQUEST_ERROR] == 1
                assert runtime.processed[Headers.ENGINE_REPLY_PARTIAL] == 2
            finally:
                other.close()

        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(ack), timeout=0.05)
        assert not ack.done()
        assert request_id in client._pending_source_requests
        assert request_id in client.aborted_request_ids
        assert not coordinator.request_id_to_rank
        assert coordinator._kv_handoff_request_ids == {server_request_id}
        assert coordinator._pending_kv_handoff_aborts == {server_request_id}
        assert coordinator._unconfirmed_kv_handoff_ranks == {server_request_id: b"decode"}
        assert coordinator.request_id_to_client_id[server_request_id] == client_id
        assert coordinator.request_id_to_client_request_id[server_request_id] == request_id
        assert coordinator.client_request_to_request_id[client_id, request_id] == server_request_id

        if abort_first:
            engine = _EnginePeer(runtime.address, b"decode")
            await runtime.wait_for_engine(engine)
            assert engine.socket.poll(5000) & zmq.POLLIN
            assert msgpack.unpackb(engine.socket.recv()) == [
                Headers.ABORT_REQUEST.value,
                server_request_id,
                True,
            ]
        else:
            # The transport is still open, but the removed peer must not receive the abort.
            assert not engine.socket.poll(0)

        previous = runtime.processed[confirmation]
        if confirmation == Headers.ENGINE_REPLY:
            engine.send_reply(server_request_id)
        else:
            metadata = [confirmation.value, server_request_id]
            if confirmation == Headers.REQUEST_ERROR:
                metadata.append("decode failed")
            engine.socket.send(msgpack.packb([*metadata, True], use_bin_type=True))

        assert await asyncio.wait_for(ack, REPLY_TIMEOUT) is True
        assert client.socket.partial_request_ids == [request_id]
        assert request_id not in client._pending_source_requests
        assert request_id not in client.aborted_request_ids
        await _eventually(
            lambda: runtime.processed[confirmation] == previous + 1, "missing confirmation"
        )
        assert runtime.processed[Headers.ABORT_REQUEST] == 1
        assert not coordinator._kv_handoff_request_ids
        assert not coordinator._pending_kv_handoff_aborts
        assert not coordinator._unconfirmed_kv_handoff_ranks
        runtime.assert_requests_retired()
    finally:
        client.stop()
        if engine is not None:
            engine.close()


@pytest.mark.asyncio
async def test_plain_disconnect_and_undelivered_handoff_do_not_strand_source_safety(
    coordinator_runtime,
):
    runtime = coordinator_runtime
    engine = _EnginePeer(runtime.address, b"decode")
    client = _start_client(runtime)
    try:
        await runtime.wait_for_engine(engine)
        params = SamplingParams(num_tokens_to_generate=1)
        plain_id = client.next_request_id
        plain = client.add_request([1, 2], params)
        engine.receive_request()
        engine.disconnect()
        _assert_reply(await asyncio.wait_for(plain, REPLY_TIMEOUT))
        assert client.socket.terminal_metadata == [[Headers.ENGINE_REPLY.value, plain_id]]
        ack = client.abort_request_and_wait(plain_id)
        assert await asyncio.wait_for(ack, REPLY_TIMEOUT) is True
        assert not client._pending_source_requests
        assert not client.aborted_request_ids

        handoff_id = client.next_request_id
        handoff = client.add_request_with_kv_handoff([3, 4], params, {"agent": "prefill"}, [7])
        _assert_reply(await asyncio.wait_for(handoff, REPLY_TIMEOUT))
        assert client.socket.terminal_metadata == [
            [Headers.ENGINE_REPLY.value, plain_id],
            [Headers.ENGINE_REPLY.value, handoff_id],
        ]
        ack = client.abort_request_and_wait(handoff_id)
        assert await asyncio.wait_for(ack, REPLY_TIMEOUT) is True
        assert not client._pending_source_requests
        assert not client.aborted_request_ids
        assert not runtime.coordinator._kv_handoff_request_ids
        assert not runtime.coordinator._pending_kv_handoff_aborts
        runtime.assert_requests_retired()
    finally:
        client.stop()
        engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["plain", "kv-handoff", "deserialize"])
async def test_no_engines_fails_submission_but_keeps_loop_alive(coordinator_runtime, kind):
    runtime = coordinator_runtime
    client = _start_client(runtime, deserialize=kind == "deserialize")
    engine = _EnginePeer(runtime.address, b"unreachable-engine")
    try:
        await runtime.wait_for_engine(engine)
        old = client.add_request([7, 8], SamplingParams(num_tokens_to_generate=1))
        old_server_id = engine.receive_request()
        await _eventually(
            lambda: runtime.coordinator.request_id_to_rank.get(old_server_id) == engine.identity,
            "old request unowned",
        )
        engine.close()
        engine = None
        await runtime.wait_for_disconnect()
        params = SamplingParams(num_tokens_to_generate=1)
        if kind == "kv-handoff":
            future = client.add_request_with_kv_handoff([1, 2], params, {}, [])
        else:
            future = client.add_request([1, 2], params)
        resolved = []
        for pending in (old, future):
            pending.add_done_callback(resolved.append)
        replies = [await asyncio.wait_for(future, 5.0), await asyncio.wait_for(old, 5.0)]
        for reply in replies:
            _assert_reply(reply)
        assert Counter(resolved) == Counter([old, future])
        assert client.socket.replies == {0: 1, 1: 1}
        runtime.assert_requests_retired()
        engine = _EnginePeer(runtime.address, b"replacement-engine")
        await runtime.wait_for_engine(engine)
        future = client.add_request([3, 4], SamplingParams(num_tokens_to_generate=1))
        server_request_id = engine.receive_request()
        engine.send_reply(server_request_id)
        reply = await asyncio.wait_for(future, timeout=REPLY_TIMEOUT)
        _assert_reply(reply, Status.COMPLETED)
        assert client.socket.replies == {0: 1, 1: 1, 2: 1}
        runtime.assert_requests_retired()
    finally:
        client.stop()
        if engine is not None:
            engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["partial", "final"])
async def test_closed_client_delivery_does_not_disrupt_live_client(coordinator_runtime, delivery):
    runtime = coordinator_runtime
    engine = _EnginePeer(runtime.address, b"live-engine")
    closed_client, live_client = [_start_client(runtime) for _ in range(2)]
    closed = False
    try:
        await runtime.wait_for_engine(engine)
        closed_stream = closed_client.add_request_streaming(
            [1, 2], SamplingParams(num_tokens_to_generate=2)
        )
        closed_request_id = engine.receive_request()
        live_future = live_client.add_request([3, 4], SamplingParams(num_tokens_to_generate=1))
        resolved = []
        live_future.add_done_callback(resolved.append)
        live_request_id = engine.receive_request()
        assert closed_request_id != live_request_id
        closed_client.stop()
        closed = True
        await runtime.wait_for_disconnect()
        engine.send_reply(closed_request_id, partial=delivery == "partial")
        # Same-peer FIFO makes this live reply a barrier after the failed delivery.
        engine.send_reply(live_request_id)
        reply = await asyncio.wait_for(live_future, timeout=REPLY_TIMEOUT)
        assert reply["status"] == Status.COMPLETED.name
        runtime.assert_healthy()
        assert resolved == [live_future]
        assert live_client.socket.replies == {0: 1}
        if delivery == "partial":
            # A later final still owns cleanup even though its client is gone.
            engine.send_reply(closed_request_id)
            await _eventually(
                lambda: not runtime.coordinator.request_id_to_client_id,
                "closed client request was not cleaned up",
            )
        runtime.assert_requests_retired()
        assert runtime.coordinator._pending_counts.tolist() == [0]
        assert closed_stream.finished
    finally:
        if not closed:
            closed_client.stop()
        live_client.stop()
        engine.close()


@pytest.mark.asyncio
async def test_disconnect_before_connect_ack(coordinator_runtime, monkeypatch):
    runtime = coordinator_runtime
    received, release = [], threading.Event()
    original = runtime.coordinator._handlers[Headers.CONNECT]

    def delayed(c, sender, metadata, bodies):
        received.append(sender)
        assert release.wait(5.0)
        return original(c, sender, metadata, bodies)

    monkeypatch.setitem(runtime.coordinator._handlers, Headers.CONNECT, delayed)
    client = InferenceClient(runtime.address)
    try:
        client.socket.send(msgpack.packb([Headers.CONNECT.value], use_bin_type=True))
        await _eventually(lambda: received, "CONNECT was not received")
        client.stop()
        await runtime.wait_for_disconnect()
        release.set()
        await _eventually(lambda: runtime.errors or runtime.processed[Headers.CONNECT], "stalled")
        runtime.assert_healthy()
        assert received[0] not in runtime.coordinator.known_clients
        client = _start_client(runtime)
    finally:
        release.set()
        runtime.coordinator._handlers[Headers.CONNECT] = original
        client.stop()
