# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
from typing import Callable, Iterable, List, Optional

from megatron.core.inference.async_zmq_endpoint import AsyncZmqEndpoint
from megatron.core.inference.engines.async_zmq_communicator import RankedPubSub
from megatron.core.inference.headers import Headers
from megatron.core.utils import get_pg_rank, get_pg_size

try:
    import zmq

    HAVE_ZMQ = True
except ImportError:
    HAVE_ZMQ = False

try:
    import msgpack

    HAVE_MSGPACK = True
except ImportError:
    HAVE_MSGPACK = False

# One coordinator message: the metadata frame first, then any opaque body frames.
Message = List[bytes]


def pack_tp_broadcast(messages: List[Message]) -> List[bytes]:
    """Flatten per-message frame lists into one TP-broadcast multipart message.

    Args:
        messages: One frame list per message, in delivery order.

    Returns:
        `[tp_broadcast_header, manifest, *flattened frames]`.
    """
    manifest = msgpack.packb([len(message) for message in messages], use_bin_type=True)
    return [bytes([Headers.TP_BROADCAST.value]), manifest] + [
        frame for message in messages for frame in message
    ]


def unpack_tp_broadcast(frames: List[bytes]) -> List[Message]:
    """Rebuild per-message frame lists from a TP broadcast.

    Args:
        frames: The received multipart message, header frame first.

    Returns:
        One frame list per message, in the order they were packed.
    """
    frame_counts = msgpack.unpackb(frames[1], raw=False)
    flat = frames[2:]
    messages = []
    offset = 0
    for count in frame_counts:
        messages.append(flat[offset : offset + count])
        offset += count
    assert offset == len(flat), (
        f"TP broadcast manifest accounts for {offset} frames but {len(flat)} were received; "
        "sender and receiver disagree on message framing"
    )
    return messages


class EngineCoordinatorClient:
    """Owns the engine's coordinator-facing ZMQ channels."""

    def __init__(
        self,
        *,
        is_mp_coordinator: bool,
        dp_addr: "str | None",
        identity: str,
        dp_group,
        mp_group,
        bind_host: "str | None" = None,
        registration: bytes = b"",
    ) -> None:
        """Create this rank's channels.

        The addresses are shared by blocking broadcasts, so every rank of the engine must
        construct its client.

        Args:
            is_mp_coordinator (bool): Whether this rank is the MP coordinator, rank 0 of
                `mp_group`: it holds the DEALER to the DP coordinator and leads the broadcast.
            dp_addr (str | None): Address of the DP coordinator. Only the value given on rank 0
                of `dp_group` is used; the other MP coordinators receive it by broadcast.
            identity (str): ZMQ identity by which the DP coordinator addresses this engine.
            dp_group: The data-parallel group, in which `dp_addr` is broadcast.
            mp_group: The model-parallel group, in which each iteration's batch is broadcast.
            bind_host (str | None): Host or IP the MP coordinator binds the broadcast socket on.
                Defaults to this machine's hostname.
            registration (bytes): First message sent to the DP coordinator: empty in the
                aggregated protocol, a packed REGISTER_ROLE for a disaggregated role.
        """
        assert HAVE_ZMQ, (
            "please install the pyzmq library to use EngineCoordinatorClient\npip install pyzmq"
        )
        assert HAVE_MSGPACK, (
            "please install the messagepack library to use EngineCoordinatorClient\n"
            "pip install msgpack"
        )
        self.is_mp_coordinator = is_mp_coordinator
        mp_rank = get_pg_rank(mp_group)
        assert is_mp_coordinator == (mp_rank == 0), "the MP coordinator is rank 0 of the MP group"
        topics = RankedPubSub(b"DynamicInferenceEngine.mp_request_broadcast:")
        self._follower_topics = [
            topics.readiness_topic(rank) for rank in range(1, get_pg_size(mp_group))
        ]

        # Private context: never the process-wide singleton, which is shared with
        # the engine's EP/world AsyncZMQCommunicator.
        self._ctx = zmq.Context()

        # The MP coordinator publishes each iteration's batch on an XPUB; a follower receives
        # it on a SUB.
        self._mp_channel = AsyncZmqEndpoint(
            "XPUB" if is_mp_coordinator else "SUB",
            context=self._ctx,
            bind=True,
            bind_host=bind_host,
            subscribe=[topics.readiness_topic(mp_rank), b""],
            process_group=mp_group,
            is_leader=is_mp_coordinator,
        )
        # The MP coordinator alone holds a DEALER to the DP coordinator.
        self._coord = None
        if is_mp_coordinator:
            self._coord = AsyncZmqEndpoint(
                "DEALER",
                context=self._ctx,
                identity=identity,
                connect=dp_addr,
                process_group=dp_group,
            )
            self._coord.send([registration])
            # The coordinator address as resolved on this rank (broadcast from DP rank 0).
            dp_addr = self._coord.peer_address
        self.dp_addr = dp_addr

    async def wait_for_followers(self, timeout: float = 60.0):
        """Leader: wait until every MP follower is subscribed to the broadcast."""
        if self.is_mp_coordinator and self._follower_topics:
            await self._mp_channel.wait_for_subscribers(self._follower_topics, timeout=timeout)

    async def wait_for_registration(self, timeout: float = 30.0):
        """MP coordinator: await the coordinator's answer to a role registration and check it."""
        if self._coord is None:
            return
        try:
            frames = await asyncio.wait_for(self._coord.recv(), timeout=timeout)
        except asyncio.TimeoutError:
            raise TimeoutError("Timed out waiting for disaggregated role registration")
        reply = msgpack.unpackb(frames[0], raw=False)
        if Headers(reply[0]) != Headers.REGISTER_ROLE_ACK:
            raise RuntimeError(f"Unexpected role registration reply: {reply!r}")

    def shutdown(self):
        """Send DISCONNECT, close the channels, then terminate the private context; idempotent."""
        if self._ctx.closed:
            return
        if self._coord is not None:
            self._coord.send([msgpack.packb([Headers.DISCONNECT.value], use_bin_type=True)])
            self._coord.shutdown()
        self._mp_channel.shutdown()
        self._ctx.term()

    async def readable(self):
        """Wait until a message has arrived for this rank: from the DP coordinator on the MP
        coordinator, the next batch on a follower."""
        await (self._coord if self.is_mp_coordinator else self._mp_channel).readable()

    def send_to_coordinator(self, frames: Iterable[bytes]):
        """Send one multipart message to the DP coordinator (MP coordinator only)."""
        self._coord.send(list(frames))

    async def exchange_batch(
        self,
        local_messages: Iterable[Message] = (),
        *,
        prepare: Optional[Callable[[Message], Message]] = None,
    ) -> List[Message]:
        """Agree on this iteration's message batch across the MP group."""
        if not self.is_mp_coordinator:
            return unpack_tp_broadcast(await self._mp_channel.recv())
        received = self._coord.drain()
        if prepare is not None:
            received = [prepare(message) for message in received]
        messages = list(local_messages) + received
        # An empty batch is still published: it keeps the followers in lockstep.
        self._mp_channel.send(pack_tp_broadcast(messages))
        return messages
