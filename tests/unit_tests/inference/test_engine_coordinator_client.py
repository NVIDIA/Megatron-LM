# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for EngineCoordinatorClient: TP-broadcast framing, the MP coordinator's and a
follower's channels against a stand-in DP coordinator, the EP channel of three EP peers, and
the engine's coordinator loop on three ranks, all over real sockets. torch.distributed is
replaced by stand-in process groups."""

import asyncio
from collections import deque
from types import SimpleNamespace
from unittest import mock

import pytest

try:
    import msgpack
    import zmq

    HAVE_ZMQ = True
except ImportError:
    HAVE_ZMQ = False

pytestmark = [
    pytest.mark.skipif(not HAVE_ZMQ, reason="pyzmq + msgpack required"),
    pytest.mark.asyncio,
]

from megatron.core.inference import async_zmq_endpoint
from megatron.core.inference.engines import engine_coordinator_client
from megatron.core.inference.engines.dynamic_engine import DynamicInferenceEngine, EngineState
from megatron.core.inference.engines.engine_coordinator_client import (
    EngineCoordinatorClient,
    EPChannel,
    pack_tp_broadcast,
    unpack_tp_broadcast,
)
from megatron.core.inference.headers import Headers


def _message(*parts):
    return [msgpack.packb(part, use_bin_type=True) for part in parts]


@pytest.fixture
def coordinator():
    """A ROUTER standing in for the DP coordinator; yields (socket, address)."""
    context = zmq.Context()
    router = context.socket(zmq.ROUTER)
    router.setsockopt(zmq.RCVTIMEO, 5000)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    yield router, f"tcp://127.0.0.1:{port}"
    router.close(linger=0)
    context.term()


@pytest.fixture
def process_group(monkeypatch):
    """Factory of stand-in process groups; a follower's n-th broadcast in a group receives
    what the group's leader broadcast n-th."""
    broadcasts, received = {}, {}

    def broadcast_object_list(objects, group_src, group):
        sent = broadcasts.setdefault(group.name, [])
        if group.rank == group_src:
            sent.append(list(objects))
        else:
            index = received.get((group.name, group.rank), 0)
            received[group.name, group.rank] = index + 1
            objects[:] = sent[index]

    monkeypatch.setattr(async_zmq_endpoint.dist, "broadcast_object_list", broadcast_object_list)
    monkeypatch.setattr(engine_coordinator_client, "get_pg_rank", lambda group: group.rank)
    monkeypatch.setattr(engine_coordinator_client, "get_pg_size", lambda group: group.size)
    return lambda name, rank, size: SimpleNamespace(name=name, rank=rank, size=size)


@pytest.fixture
def make_client():
    """Factory of clients that are shut down when the test ends, pass or fail: a socket
    left open would block its context's termination at interpreter exit."""
    created = []

    def make(**kwargs):
        created.append(EngineCoordinatorClient(**kwargs))
        return created[-1]

    yield make
    for client in created:
        client.shutdown()


def test_tp_broadcast_framing_round_trip():
    """Frame lists of any length survive the flatten + manifest + rebuild."""
    messages = [_message([1, "a"], [2, 3]), _message([4]), _message([5], None, b"raw", {})]
    frames = pack_tp_broadcast(messages)
    assert frames[0] == bytes([Headers.TP_BROADCAST.value])
    assert msgpack.unpackb(frames[1], raw=False) == [2, 1, 4]
    assert unpack_tp_broadcast(frames) == messages

    # An empty batch is a header + empty manifest: no payload is serialized.
    assert pack_tp_broadcast([]) == [bytes([Headers.TP_BROADCAST.value]), msgpack.packb([])]
    assert unpack_tp_broadcast(pack_tp_broadcast([])) == []

    # A manifest that does not account for every frame is a framing bug, not data.
    with pytest.raises(AssertionError, match="manifest"):
        unpack_tp_broadcast(frames[:-1])


async def test_engine_coordinator_client_exchanges_batches(coordinator, process_group, make_client):
    """One MP group of two ranks against the coordinator: registration, the heartbeat, each
    rank's wait for its next message, a drained and prepared batch reaching both ranks
    identically, replies sent verbatim, and DISCONNECT on shutdown."""
    router, address = coordinator
    leader = make_client(
        is_mp_coordinator=True,
        dp_addr=address,
        identity="mp-coord-0",
        dp_group=process_group("dp", 0, 1),
        mp_group=process_group("mp", 0, 2),
        tp_ep_group=process_group("ep", 0, 1),
        bind_host="127.0.0.1",
    )
    follower = make_client(
        is_mp_coordinator=False,
        dp_addr=None,
        identity="unused",
        dp_group=process_group("dp", 0, 1),
        mp_group=process_group("mp", 1, 2),
        tp_ep_group=process_group("ep", 0, 1),
        bind_host="127.0.0.1",
    )
    assert leader.dp_addr == address and follower.dp_addr is None
    assert leader.ep_channel is None  # no EP peers
    await leader.wait_for_followers(timeout=10.0)
    await follower.wait_for_registration(timeout=0.01)  # nothing to await on a follower

    # The aggregated protocol registers with one empty frame.
    assert router.recv_multipart() == [b"mp-coord-0", b""]

    # Nothing pending still broadcasts, so the follower stays in lockstep; its own arguments
    # play no part.
    assert await leader.exchange_batch() == []
    assert await asyncio.wait_for(follower.exchange_batch([_message([0])]), 5.0) == []

    # An engine with nothing to run waits for its next message: from the coordinator on the
    # leader, the next batch on a follower. Neither wait takes the message.
    leader_waiting = asyncio.ensure_future(leader.readable())
    follower_waiting = asyncio.ensure_future(follower.readable())
    await asyncio.sleep(0.1)
    assert not leader_waiting.done() and not follower_waiting.done()
    request, local = _message([Headers.SUBMIT_REQUEST.value, 1], "prompt"), _message([9])
    router.send_multipart([b"mp-coord-0", *request])
    await asyncio.wait_for(leader_waiting, timeout=5.0)
    assert not follower_waiting.done()

    # The leader prepares what it drained once, puts its own messages first and broadcasts.
    batch = await leader.exchange_batch([local], prepare=lambda message: message + [b"prepared"])
    assert batch == [local, request + [b"prepared"]]
    await asyncio.wait_for(follower_waiting, timeout=5.0)
    assert await asyncio.wait_for(follower.exchange_batch(), 5.0) == batch

    # Engine replies reach the coordinator exactly as the engine framed them.
    reply = [msgpack.packb([Headers.ENGINE_REPLY.value, [[3, False]]]), b"body-3"]
    leader.send_to_coordinator(reply)
    assert router.recv_multipart() == [b"mp-coord-0", *reply]

    # Shutdown says goodbye and releases every socket of the private context.
    leader.shutdown()
    follower.shutdown()
    assert router.recv_multipart() == [b"mp-coord-0", *_message([Headers.DISCONNECT.value])]
    assert leader._ctx.closed and follower._ctx.closed
    leader.shutdown()  # idempotent


async def test_ep_channel_carries_signals_and_reductions(coordinator, process_group, make_client):
    """Three MP coordinators that are EP peers. A signal reaches every peer, raises the step
    they read and is news to their clients; a reduction's result is on every rank once the
    last row is posted, whatever the order, and is taken once; a pause's result is news."""
    _, address = coordinator
    clients = [
        make_client(
            is_mp_coordinator=True,
            dp_addr=address,
            identity=f"mp-coord-{rank}",
            dp_group=process_group("dp", 0, 1),
            mp_group=process_group(f"mp-{rank}", 0, 1),
            tp_ep_group=process_group("ep", rank, 3),
            bind_host="127.0.0.1",
        )
        for rank in range(3)
    ]
    channels = [client.ep_channel for client in clients]
    for client in clients:
        await client.wait_for_followers(timeout=10.0)
        client.ep_channel.start()

    # A follower's signal goes through the leader to every rank; it is news to its peers.
    waiting = [asyncio.ensure_future(client.readable()) for client in clients]
    await asyncio.sleep(0.1)
    assert not any(wait.done() for wait in waiting)
    channels[1].signal(4)
    await asyncio.wait_for(asyncio.gather(waiting[0], waiting[2]), timeout=5.0)
    assert [channel.peer_step for channel in channels] == [4, -1, 4]
    assert not waiting[1].done()
    # News stays until its reader clears it; a signal for an earlier step is none.
    await asyncio.wait_for(clients[0].readable(), timeout=5.0)
    channels[0].news.clear()
    channels[2].news.clear()
    channels[0].signal(3)
    await asyncio.wait_for(waiting[1], timeout=5.0)

    # Rows posted in any order: no result while one is missing, the MAX of each value after,
    # and a pause's result is news to every client.
    channels[1].news.clear()
    channels[2].post(EPChannel.PAUSE, 7, 5, 1, 0)
    channels[0].post(EPChannel.PAUSE, 7, 2, 9, 0)
    await asyncio.sleep(0.1)
    assert [channel.reduced(EPChannel.PAUSE, 7) for channel in channels] == [None] * 3
    channels[1].post(EPChannel.PAUSE, 7, 3, 3, 1)
    await asyncio.wait_for(asyncio.gather(*(client.readable() for client in clients)), 5.0)
    reduce = [channel.reduce(EPChannel.PAUSE, 7) for channel in channels]
    assert await asyncio.wait_for(asyncio.gather(*reduce), timeout=5.0) == [(5, 9, 1)] * 3
    # The leader's signal for step 3 preceded its row on the same sockets.
    assert [channel.peer_step for channel in channels] == [4, 3, 4]

    # A taken reduction is over, and a rank posts to a reduction once.
    assert channels[0].reduced(EPChannel.PAUSE, 7) is None
    with pytest.raises(RuntimeError, match="already took"):
        channels[0].post(EPChannel.PAUSE, 7, 1, 1, 0)
    channels[0].post(EPChannel.PAUSE, 8, 1, 1, 0)
    with pytest.raises(RuntimeError, match="posted twice"):
        channels[0].post(EPChannel.PAUSE, 8, 1, 1, 0)


def _loop_rank(client, tp_ep_world_size, progress):
    """A bare engine whose real coordinator loop and intake run over `client`. Its steps and
    dummy forwards are recorded in `launches` instead of run; `progress` is set after every
    intake and every launch."""
    engine = DynamicInferenceEngine.__new__(DynamicInferenceEngine)
    engine.coordinator_client, engine.is_mp_coordinator = client, client.is_mp_coordinator
    engine.rank, engine.tp_ep_world_size = 0, tp_ep_world_size
    engine.context = SimpleNamespace(
        step_count=0, prefix_cache_lru_clock=0, get_active_request_count=lambda: 0
    )
    engine.waiting_request_ids, engine._pending_signals = deque(), deque()
    engine.state = EngineState.RUNNING
    engine._state_events = {state: asyncio.Event() for state in EngineState}
    engine._cond = asyncio.Condition()
    engine.launches = []

    def launched(kind):
        engine.launches.append(kind)
        progress.set()

    async def async_step():
        engine.waiting_request_ids.popleft()
        engine.context.step_count += 1
        launched("step")

    engine.async_step = async_step
    engine.controller = SimpleNamespace(dummy_forward=lambda: launched("dummy"))
    engine.step_start_event = engine.step_end_event = mock.Mock()
    engine._drain_handoff_completion_notifications = mock.Mock(return_value=[])
    engine._poll_pending_kv_imports = mock.Mock(return_value=0)
    engine._poll_pending_kv_pushes = mock.Mock(return_value=0)
    # The intake's last call.
    engine._collect_failed_requests = mock.Mock(side_effect=lambda: progress.set())
    engine._collect_gc_while_idle = mock.Mock()
    engine.shutdown = mock.AsyncMock()
    return engine


async def test_expert_parallel_ranks_launch_every_step_together(
    coordinator, process_group, make_client
):
    """Three ranks of one tp_ep group run the real coordinator loop: an idle engine of two MP
    ranks and a busy engine of one. The idle ranks dummy-forward exactly the steps the busy
    rank signals, the MP follower from its coordinator's batch. A PAUSING rank starts no step
    and still joins its peers'; the ranks pause at one step count, forget the signaled step
    when the step count restarts, and a STOP that arrives while PAUSING waits for the pause."""
    router, address = coordinator
    progress = asyncio.Event()

    def rank(engine, mp_rank, mp_size, ep_rank):
        client = make_client(
            is_mp_coordinator=mp_rank == 0,
            dp_addr=address if mp_rank == 0 else None,
            identity=f"mp-coord-{engine}",
            dp_group=process_group("dp", 0, 1),
            mp_group=process_group(f"mp-{engine}", mp_rank, mp_size),
            tp_ep_group=process_group("ep", ep_rank, 3),
            bind_host="127.0.0.1",
        )
        return _loop_rank(client, 3, progress)

    idle, follower, busy = ranks = [
        rank("idle", 0, 2, 0),
        rank("idle", 1, 2, 1),
        rank("busy", 0, 1, 2),
    ]
    for engine in ranks:
        await engine.coordinator_client.wait_for_followers(timeout=10.0)
    assert {router.recv_multipart()[0] for _ in range(2)} == {b"mp-coord-idle", b"mp-coord-busy"}
    run = DynamicInferenceEngine.run_engine_with_coordinator.__wrapped__
    loops = [
        asyncio.ensure_future(run(engine, loop=asyncio.get_running_loop())) for engine in ranks
    ]

    def send(engine, *headers):
        for header in headers:
            router.send_multipart([f"mp-coord-{engine}".encode(), *_message([header.value])])

    async def until(done):
        while not done():
            progress.clear()
            await asyncio.wait_for(progress.wait(), timeout=30.0)

    async def busy_steps(count, launched):
        """Queue `count` steps of work on the busy rank; every rank ends at `launched`."""
        busy.waiting_request_ids.extend(range(count))
        async with busy._cond:
            busy._cond.notify_all()
        await until(lambda: all(len(engine.launches) == launched for engine in ranks))

    async def reach(state):
        await asyncio.wait_for(asyncio.gather(*(engine.wait_until(state) for engine in ranks)), 30)

    await busy_steps(3, launched=3)

    # The idle engine pauses first: its ranks start nothing and still join the busy rank.
    send("idle", Headers.PAUSE)
    await until(lambda: idle.state == follower.state == EngineState.PAUSING)
    await busy_steps(2, launched=5)
    send("busy", Headers.PAUSE)
    await reach(EngineState.PAUSED)
    assert [engine.context.step_count for engine in ranks] == [5, 5, 5]

    # The step count restarts, as a CUDA-graph capture at resume makes it.
    for engine in ranks:
        engine.context.step_count = 0
        engine._ep_reset_step_state()
    send("idle", Headers.UNPAUSE)
    send("busy", Headers.UNPAUSE)
    await reach(EngineState.RUNNING)
    await busy_steps(2, launched=7)

    # The busy rank cannot pause before the idle ranks post: its STOP waits.
    send("busy", Headers.PAUSE, Headers.STOP)
    await until(lambda: busy.state == EngineState.PAUSING and len(busy._pending_signals) == 1)
    send("idle", Headers.PAUSE, Headers.STOP)
    await asyncio.wait_for(asyncio.gather(*loops), timeout=30.0)

    assert idle.launches == follower.launches == ["dummy"] * 7 and busy.launches == ["step"] * 7
    assert [engine.context.step_count for engine in ranks] == [2, 2, 2]
    assert [engine.state for engine in ranks] == [EngineState.STOPPING] * 3
    assert [engine._ep_pause_ordinal for engine in ranks] == [2, 2, 2]
    # Only the rank with work signaled its steps.
    assert [engine.coordinator_client.ep_channel.peer_step for engine in ranks] == [1, 1, -1]


@pytest.mark.parametrize(
    "reply, error",
    [
        ([Headers.REGISTER_ROLE_ACK.value], None),
        ([Headers.REQUEST_ERROR.value, "no role"], "Unexpected role registration reply"),
        (None, "Timed out waiting for disaggregated role registration"),
    ],
)
async def test_role_registration_handshake(coordinator, process_group, make_client, reply, error):
    """A role registration is answered before anything is routed: the answer is
    checked, never handed to the engine, and its absence is a timeout."""
    router, address = coordinator
    registration = msgpack.packb([Headers.REGISTER_ROLE.value, "prefill", "nixl", []])
    client = make_client(
        is_mp_coordinator=True,
        dp_addr=address,
        identity="prefill-0",
        dp_group=process_group("dp", 0, 1),
        mp_group=process_group("mp", 0, 1),
        tp_ep_group=process_group("ep", 0, 1),
        bind_host="127.0.0.1",
        registration=registration,
    )
    assert router.recv_multipart() == [b"prefill-0", registration]
    if reply is not None:
        router.send_multipart([b"prefill-0", *_message(reply)])
    if error is None:
        await client.wait_for_registration(timeout=5.0)
        assert await client.exchange_batch() == []
    else:
        with pytest.raises((RuntimeError, TimeoutError), match=error):
            await client.wait_for_registration(timeout=5.0 if reply else 0.05)
