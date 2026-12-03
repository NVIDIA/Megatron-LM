# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import struct
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import zmq

from megatron.core.inference import async_zmq_endpoint
from megatron.core.inference.engines import async_zmq_communicator
from megatron.core.inference.engines.async_zmq_communicator import AsyncZMQCommunicator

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
    comm._gather = MagicMock(name="gather")
    comm._bcast = MagicMock(name="bcast")
    comm._subscribers_ready = True
    return comm


# (rank, world_size, local_vals, peer_payloads, expected_result, expected_broadcast)
# `peer_payloads` is what the gather socket (leader) or the broadcast socket (follower) returns;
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
        comm._gather.socket.recv.side_effect = peer_payloads
    elif rank > 0:
        comm._bcast.socket.recv.return_value = peer_payloads

    result = comm.sync_all_reduce_max(*local_vals)
    assert result == expected_result

    if expected_broadcast is not None:
        assert comm._bcast.socket.send.call_args.args[0] == expected_broadcast
    elif world_size == 1:
        # No socket I/O on single-rank.
        comm._gather.socket.send.assert_not_called()
        comm._bcast.socket.send.assert_not_called()


async def test_all_reduce_max_awaits_peers_over_real_sockets(monkeypatch):
    """The awaitable variant waits on socket readiness: constructing a communicator does
    not wait for its peers, a round stays pending until every rank has reported, and
    every rank then gets the element-wise max."""
    broadcasts, taken = [], {}

    def broadcast_object_list(objects, group_src, group):
        """The leader's broadcasts reach each follower in the order they were made."""
        if group.rank == group_src:
            broadcasts.append(list(objects))
        else:
            objects[:] = broadcasts[taken.setdefault(group.rank, 0)]
            taken[group.rank] += 1

    monkeypatch.setattr(async_zmq_endpoint.dist, "broadcast_object_list", broadcast_object_list)
    monkeypatch.setattr(
        async_zmq_communicator,
        "dist",
        SimpleNamespace(get_rank=lambda group: group.rank, get_world_size=lambda group: group.size),
    )
    context = zmq.Context()
    # The leader is built before any follower exists.
    comms = [
        AsyncZMQCommunicator(context, SimpleNamespace(rank=rank, size=3), hostname="127.0.0.1")
        for rank in range(3)
    ]

    try:
        leader_round = asyncio.ensure_future(comms[0].all_reduce_max(3, 6))
        await asyncio.sleep(0.05)
        assert not leader_round.done()
        results = await asyncio.wait_for(
            asyncio.gather(
                leader_round, comms[1].all_reduce_max(4, 8), comms[2].all_reduce_max(5, 7)
            ),
            timeout=10.0,
        )
        assert results == [(5, 8)] * 3

        # A single value comes back as a scalar on every rank.
        rounds = [comm.all_reduce_max(value) for comm, value in zip(comms, (1, 9, 2))]
        assert await asyncio.wait_for(asyncio.gather(*rounds), timeout=10.0) == [9, 9, 9]
    finally:
        # An open socket would block the context's termination, here and at exit.
        for comm in comms:
            comm.close()
        context.term()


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
