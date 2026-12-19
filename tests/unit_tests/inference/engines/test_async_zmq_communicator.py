# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import struct
from unittest.mock import MagicMock

import pytest
import zmq

from megatron.core.inference.engines.async_zmq_communicator import (
    _ROUND_FORMAT,
    AsyncZMQCommunicator,
)

pytestmark = pytest.mark.asyncio


def _make_comm(rank=0, world_size=1):
    """Construct an AsyncZMQCommunicator instance via __new__ + manual attribute injection.

    The real __init__ rendezvouses against a ProcessGroup and binds ZMQ sockets;
    we bypass that to exercise the public collective methods on plain Mocks.
    """
    comm = AsyncZMQCommunicator.__new__(AsyncZMQCommunicator)
    comm.rank = rank
    comm.world_size = world_size
    comm.is_leader = rank == 0
    comm.gather_sock = MagicMock(name="gather_sock")
    comm.bcast_sock = MagicMock(name="bcast_sock")
    comm._announce_out = None
    comm._announce_in = None
    comm._gather_poller = None
    comm._round = 0
    return comm


# (rank, world_size, local_vals, peer_payloads, expected_result, expected_broadcast)
# `peer_payloads` is what gather_sock.recv (leader) or bcast_sock.recv (follower) returns;
# the leader case feeds its own row + N-1 follower payloads then broadcasts the max,
# the follower case sends its own payload and reads back the broadcast.
@pytest.mark.parametrize(
    "rank,world_size,local_vals,peer_payloads,expected_result,expected_broadcast",
    [
        # Single-rank short-circuit: scalar input → scalar return.
        (0, 1, (42,), [], 42, None),
        # Single-rank short-circuit: vector input → tuple return.
        (0, 1, (3, 4, 5), [], (3, 4, 5), None),
        # Leader rank with one follower; element-wise max + broadcast.
        (0, 2, (7,), [struct.pack("!1i", 9)], 9, struct.pack("!1i", 9)),
        # Leader with two followers and two values; element-wise max.
        (
            0,
            3,
            (3, 6),
            [struct.pack("!2i", 4, 8), struct.pack("!2i", 5, 7)],
            (5, 8),
            struct.pack("!2i", 5, 8),
        ),
        # Follower path: reads broadcast, returns the value.
        (1, 2, (2,), struct.pack("!1i", 11), 11, None),
    ],
)
async def test_sync_all_reduce_max(
    rank, world_size, local_vals, peer_payloads, expected_result, expected_broadcast
):
    """sync_all_reduce_max implements element-wise max across ranks via ZMQ:
    the leader collects N-1 follower payloads, computes the max, and broadcasts;
    each follower sends its payload and reads back the broadcast.

    Single-rank short-circuits avoid socket I/O entirely.
    """
    comm = _make_comm(rank=rank, world_size=world_size)
    if rank == 0 and world_size > 1:
        comm.gather_sock.recv.side_effect = peer_payloads
    elif rank > 0:
        comm.bcast_sock.recv.return_value = peer_payloads

    result = comm.sync_all_reduce_max(*local_vals)
    assert result == expected_result

    if expected_broadcast is not None:
        assert comm.bcast_sock.send.call_args.args[0] == expected_broadcast
    elif world_size == 1:
        # No socket I/O on single-rank.
        comm.gather_sock.send.assert_not_called()
        comm.bcast_sock.send.assert_not_called()


@pytest.mark.parametrize(
    "rank,world_size,with_again",
    [
        # Leader async path: handles zmq.Again before the real payload.
        (0, 2, True),
        # Follower async path: also tolerates zmq.Again before the broadcast.
        (1, 2, True),
        # Async path without retries also works.
        (0, 2, False),
    ],
)
async def test_all_reduce_max_async_handles_zmq_again_retries(rank, world_size, with_again):
    """The async variant must tolerate `zmq.Again` from non-blocking recvs by
    awaiting and retrying. This is the only behaviour that distinguishes it
    from `sync_all_reduce_max`."""
    import zmq

    comm = _make_comm(rank=rank, world_size=world_size)
    real_payload = struct.pack("!1i", 9)

    if with_again:
        calls = [zmq.Again(), real_payload]

        def fake_recv(*args, **kwargs):
            v = calls.pop(0)
            if isinstance(v, BaseException):
                raise v
            return v

    else:

        def fake_recv(*args, **kwargs):
            return real_payload

    target_sock = comm.gather_sock if rank == 0 else comm.bcast_sock
    target_sock.recv.side_effect = fake_recv

    result = await comm.all_reduce_max(7, async_op=True)
    assert result == 9


@pytest.mark.parametrize("method_name", ["all_reduce_max", "sync_all_reduce_max"])
async def test_reject_zero_values(method_name):
    """Both async and sync variants reject empty arg lists (no element-wise max
    is defined over zero rows)."""
    comm = _make_comm(world_size=1)
    fn = getattr(comm, method_name)
    if method_name == "all_reduce_max":
        with pytest.raises(ValueError):
            await fn()
    else:
        with pytest.raises(ValueError):
            fn()


async def _make_announce_group(context, world_size):
    """Connect real ZMQ sockets for `world_size` ranks with the announce channel enabled."""
    comms = [_make_comm(rank=rank, world_size=world_size) for rank in range(world_size)]
    leader = comms[0]
    leader.gather_sock = context.socket(zmq.PULL)
    gather_port = leader.gather_sock.bind_to_random_port("tcp://127.0.0.1")
    leader.bcast_sock = context.socket(zmq.PUB)
    bcast_port = leader.bcast_sock.bind_to_random_port("tcp://127.0.0.1")
    leader._announce_out = context.socket(zmq.PUB)
    announce_port = leader._announce_out.bind_to_random_port("tcp://127.0.0.1")
    leader._announce_in = context.socket(zmq.PULL)
    uplink_port = leader._announce_in.bind_to_random_port("tcp://127.0.0.1")
    leader._gather_poller = zmq.Poller()
    leader._gather_poller.register(leader.gather_sock, zmq.POLLIN)
    leader._gather_poller.register(leader._announce_in, zmq.POLLIN)
    for comm in comms[1:]:
        comm.gather_sock = context.socket(zmq.PUSH)
        comm.gather_sock.connect(f"tcp://127.0.0.1:{gather_port}")
        comm._announce_out = context.socket(zmq.PUSH)
        comm._announce_out.connect(f"tcp://127.0.0.1:{uplink_port}")
        for name, port in (("bcast_sock", bcast_port), ("_announce_in", announce_port)):
            sock = context.socket(zmq.SUB)
            sock.connect(f"tcp://127.0.0.1:{port}")
            sock.setsockopt(zmq.SUBSCRIBE, b"")
            setattr(comm, name, sock)

    # A PUB socket drops messages until its subscribers have joined: probe until they have.
    for publisher, name in (
        (leader.bcast_sock, "bcast_sock"),
        (leader._announce_out, "_announce_in"),
    ):
        subscribers = [getattr(comm, name) for comm in comms[1:]]
        pending = list(subscribers)
        for _ in range(500):
            if not pending:
                break
            publisher.send(struct.pack(_ROUND_FORMAT, 0))
            await asyncio.sleep(0.01)
            pending = [sock for sock in pending if not sock.getsockopt(zmq.EVENTS) & zmq.POLLIN]
        assert not pending, f"subscribers never joined {name}"
        quiet = False
        while not quiet:
            await asyncio.sleep(0.05)
            quiet = True
            for sock in subscribers:
                while sock.getsockopt(zmq.EVENTS) & zmq.POLLIN:
                    sock.recv()
                    quiet = False
    return comms


def _close_group(context, comms):
    for comm in comms:
        comm.close()
    context.term()


async def _wait_for_announcement(comm, timeout):
    """Wait the way an idle engine does; True if a round was announced within `timeout`."""
    loop = asyncio.get_running_loop()
    announced = asyncio.Event()
    try:
        with comm.watching_announcements(loop, announced.set):
            await asyncio.wait_for(announced.wait(), timeout)
        return True
    except asyncio.TimeoutError:
        return False


async def _join_when_announced(comm, value):
    announced = await _wait_for_announcement(comm, 5.0)
    return announced, await comm.all_reduce_max(value)


@pytest.mark.parametrize("world_size,initiator", [(2, 0), (2, 1), (3, 0), (3, 2)])
async def test_announced_round_pulls_in_idle_peers(world_size, initiator):
    """Every idle peer learns of an announced round, whichever rank starts it."""
    context = zmq.Context()
    comms = await _make_announce_group(context, world_size)
    try:
        idle = [
            asyncio.ensure_future(_join_when_announced(comm, rank))
            for rank, comm in enumerate(comms)
            if rank != initiator
        ]
        await asyncio.sleep(0.05)
        result = await asyncio.wait_for(
            comms[initiator].all_reduce_max(initiator, announce=True), 2.0
        )
        peers = await asyncio.wait_for(asyncio.gather(*idle), 2.0)

        assert result == world_size - 1
        assert peers == [(True, world_size - 1)] * (world_size - 1)
    finally:
        _close_group(context, comms)


@pytest.mark.parametrize("initiator", [0, 1, 2])
async def test_unannounced_round_reaches_no_peer(initiator):
    """A round started without `announce` is not reported to the peers."""
    context = zmq.Context()
    comms = await _make_announce_group(context, 3)
    try:
        started = asyncio.ensure_future(comms[initiator].all_reduce_max(0))
        peers = [comm for rank, comm in enumerate(comms) if rank != initiator]
        announced = await asyncio.gather(*(_wait_for_announcement(comm, 0.1) for comm in peers))
        assert announced == [False, False]
        assert not started.done()

        await asyncio.wait_for(asyncio.gather(*(comm.all_reduce_max(0) for comm in peers)), 2.0)
        assert await asyncio.wait_for(started, 2.0) == 0
    finally:
        _close_group(context, comms)


async def test_leader_forwards_an_announcement_while_reducing():
    """An announcement reaching a leader that is already in the round still reaches the rest."""
    context = zmq.Context()
    comms = await _make_announce_group(context, 3)
    leader, follower, sleeper = comms
    try:
        idle = asyncio.ensure_future(_join_when_announced(sleeper, 0))
        leader_round = asyncio.ensure_future(leader.all_reduce_max(0))
        await asyncio.sleep(0.05)
        assert await asyncio.wait_for(follower.all_reduce_max(1, announce=True), 2.0) == 1
        assert await asyncio.wait_for(leader_round, 2.0) == 1
        assert await asyncio.wait_for(idle, 2.0) == (True, 1)
    finally:
        _close_group(context, comms)


async def test_synchronous_leader_forwards_an_announcement_that_trails_the_payload():
    """A leader blocked in a synchronous reduction forwards an announcement sent before a payload
    that overtook it."""
    context = zmq.Context()
    comms = await _make_announce_group(context, 3)
    leader, follower, sleeper = comms
    loop = asyncio.get_running_loop()
    announce = follower._announce
    follower._announce = lambda round_id: loop.call_later(0.05, announce, round_id)
    try:
        idle = asyncio.ensure_future(_join_when_announced(sleeper, 0))
        leader_round = asyncio.ensure_future(
            asyncio.to_thread(asyncio.run, leader.all_reduce_max(0, async_op=False))
        )
        await asyncio.sleep(0.05)
        assert await asyncio.wait_for(follower.all_reduce_max(1, announce=True), 10.0) == 1
        assert await asyncio.wait_for(idle, 10.0) == (True, 1)
        assert await asyncio.wait_for(leader_round, 10.0) == 1
    finally:
        _close_group(context, comms)


async def test_joined_rounds_are_not_announced_again():
    """Announcements for a round are dropped by every rank that has joined it."""
    context = zmq.Context()
    comms = await _make_announce_group(context, 2)
    leader, follower = comms
    try:
        idle = asyncio.ensure_future(_join_when_announced(leader, 0))
        await asyncio.sleep(0.05)
        assert await asyncio.wait_for(follower.all_reduce_max(1, announce=True), 2.0) == 1
        assert await asyncio.wait_for(idle, 2.0) == (True, 1)

        announced = await asyncio.gather(
            _wait_for_announcement(leader, 0.1), _wait_for_announcement(follower, 0.1)
        )
        assert announced == [False, False]
    finally:
        _close_group(context, comms)


async def test_request_for_a_finished_round_wakes_no_rank():
    """An announcement that arrives after its round completed is ignored by every rank."""
    context = zmq.Context()
    comms = await _make_announce_group(context, 2)
    leader, follower = comms
    try:
        results = await asyncio.wait_for(
            asyncio.gather(leader.all_reduce_max(0), follower.all_reduce_max(1)), 2.0
        )
        assert results == [1, 1]
        follower._announce_out.send(struct.pack(_ROUND_FORMAT, 1))

        assert await _wait_for_announcement(leader, 0.1) is False
        assert await _wait_for_announcement(follower, 0.1) is False
    finally:
        _close_group(context, comms)


async def test_announcement_queued_before_watching_is_seen():
    """An announcement that arrived before the watch began is reported when it begins."""
    context = zmq.Context()
    comms = await _make_announce_group(context, 2)
    leader, follower = comms
    try:
        leader._announce(1)
        await asyncio.sleep(0.05)
        assert follower._announce_in.getsockopt(zmq.EVENTS) & zmq.POLLIN
        assert await _wait_for_announcement(follower, 0.1) is True
    finally:
        _close_group(context, comms)


async def test_announce_without_the_channel_changes_nothing():
    comm = _make_comm(rank=1, world_size=2)
    comm.bcast_sock.recv.return_value = struct.pack("!1i", 5)

    assert await comm.all_reduce_max(3, announce=True) == 5
