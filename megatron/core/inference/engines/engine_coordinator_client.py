# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import struct
from typing import Callable, Dict, Iterable, List, Optional, Tuple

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


class _Reduction:
    """One MAX reduction over the tp_ep group, folded as the ranks' rows arrive."""

    __slots__ = ("maxes", "ranks", "complete")

    def __init__(self):
        self.maxes: Optional[Tuple[int, ...]] = None
        self.ranks = set()
        self.complete = asyncio.Event()


class EPChannel:
    """The tp_ep group's channel: its pacing signal and its MAX reductions."""

    SIGNAL, PAUSE = range(2)
    _HEADER = struct.Struct("!BIq")

    def __init__(
        self, process_group, *, context: "zmq.Context", bind_host: "str | None" = None
    ) -> None:
        """Create this rank's sockets; every rank of the group must construct its channel.

        Args:
            process_group: The tp_ep group, in which the leader's addresses are broadcast.
            context (zmq.Context): Context to create the sockets in; the caller terminates it.
            bind_host (str | None): Host or IP the leader binds on. Defaults to this machine.
        """
        self.rank = get_pg_rank(process_group)
        self.world_size = get_pg_size(process_group)
        self._relays = self.rank == 0
        topics = RankedPubSub(b"DynamicInferenceEngine.ep_channel:")
        self._follower_topics = [topics.readiness_topic(rank) for rank in range(1, self.world_size)]
        # The endpoint a rank receives on hands every message to `_handle`, so the leader
        # relays and every rank folds within the event loop's own latency.
        gather = AsyncZmqEndpoint(
            "PULL" if self._relays else "PUSH",
            context=context,
            bind=True,
            bind_host=bind_host,
            process_group=process_group,
            is_leader=self._relays,
            on_message=self._handle if self._relays else None,
        )
        relay = AsyncZmqEndpoint(
            "XPUB" if self._relays else "SUB",
            context=context,
            bind=True,
            bind_host=bind_host,
            subscribe=[topics.readiness_topic(self.rank), b""],
            process_group=process_group,
            is_leader=self._relays,
            on_message=None if self._relays else self._handle,
        )
        self._receiver, self._sender = (gather, relay) if self._relays else (relay, gather)
        # The highest step a peer has signaled.
        self.peer_step = -1
        # Set when `peer_step` rises or a pause's reduction completes; cleared by its reader.
        self.news = asyncio.Event()
        self._reductions: Dict[Tuple[int, int], _Reduction] = {}
        # Per kind, the highest key whose reduction was taken: no row may follow it.
        self._taken: Dict[int, int] = {}

    async def wait_for_followers(self, timeout: float = 60.0):
        """Leader: wait until every follower is subscribed to the relay."""
        if self._relays:
            await self._sender.wait_for_subscribers(self._follower_topics, timeout=timeout)

    def start(self, loop: Optional[asyncio.AbstractEventLoop] = None):
        """Start taking arrivals as they come; the leader relays each one first."""
        self._receiver.start(loop)

    def shutdown(self):
        """Close the sockets; idempotent."""
        self._receiver.shutdown()
        self._sender.shutdown()

    def reset(self):
        """Forget the signaled step: it is keyed by the step count, which restarted."""
        self.peer_step = -1

    def signal(self, step: int):
        """Tell the peers that this rank launches `step`."""
        self._sender.send([self._HEADER.pack(self.SIGNAL, self.rank, step)])

    def post(self, kind: int, key: int, *values: int):
        """Publish this rank's row of the reduction `key` of `kind`."""
        self._fold(kind, key, self.rank, values)
        row = self._HEADER.pack(kind, self.rank, key) + struct.pack(f"!{len(values)}i", *values)
        self._sender.send([row])

    def reduced(self, kind: int, key: int) -> Optional[Tuple[int, ...]]:
        """The MAX of every rank's row once all of them are in, else None."""
        reduction = self._reductions.get((kind, key))
        if reduction is None or not reduction.complete.is_set():
            return None
        return reduction.maxes

    async def reduce(self, kind: int, key: int) -> Tuple[int, ...]:
        """Await every rank's row of a reduction this rank posted to, and take the result."""
        reduction = self._reductions[kind, key]
        if not reduction.complete.is_set():
            # Rows already queued complete the set without a wait.
            self.drain()
        if not reduction.complete.is_set():
            await reduction.complete.wait()
        del self._reductions[kind, key]
        self._taken[kind] = key
        return reduction.maxes

    def drain(self):
        """Take every message already queued, ahead of the receiving endpoint's listener."""
        for frames in self._receiver.drain():
            self._handle(frames)

    def _handle(self, frames: List[bytes]):
        """Relay one message (leader), then take it: a peer's signal or a peer's row."""
        if self._relays:
            self._sender.send(frames)
        [message] = frames
        kind, sender, key = self._HEADER.unpack_from(message)
        # The relay reaches every follower, the sender included.
        if sender == self.rank:
            return
        if kind == self.SIGNAL:
            if key > self.peer_step:
                self.peer_step = key
                self.news.set()
        else:
            count = (len(message) - self._HEADER.size) // 4
            values = struct.unpack_from(f"!{count}i", message, self._HEADER.size)
            self._fold(kind, key, sender, values)

    def _fold(self, kind: int, key: int, rank: int, values: Tuple[int, ...]):
        """Fold one rank's row into its reduction."""
        if key <= self._taken.get(kind, -1):
            raise RuntimeError(
                f"EP channel: rank {rank} posted to reduction {key} of kind {kind}, "
                "which this rank already took"
            )
        reduction = self._reductions.get((kind, key))
        if reduction is None:
            reduction = self._reductions[kind, key] = _Reduction()
        if rank in reduction.ranks:
            raise RuntimeError(
                f"EP channel: rank {rank} posted twice to reduction {key} of kind {kind}"
            )
        reduction.ranks.add(rank)
        reduction.maxes = (
            tuple(values) if reduction.maxes is None else tuple(map(max, reduction.maxes, values))
        )
        if len(reduction.ranks) == self.world_size:
            reduction.complete.set()
            self.news.set()


class EngineCoordinatorClient:
    """Owns the engine's ZMQ channels to the DP coordinator, its MP group and its EP peers."""

    def __init__(
        self,
        *,
        is_mp_coordinator: bool,
        dp_addr: "str | None",
        identity: str,
        dp_group,
        mp_group,
        tp_ep_group,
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
            tp_ep_group: The group whose ranks step together; it gets an `EPChannel`.
            bind_host (str | None): Host or IP this rank binds the sockets it leads on.
                Defaults to this machine's hostname.
            registration (bytes): First message sent to the DP coordinator: empty in the
                aggregated protocol, a packed REGISTER_ROLE for a disaggregated role.
        """
        assert (
            HAVE_ZMQ
        ), "please install the pyzmq library to use EngineCoordinatorClient\npip install pyzmq"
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
        # the engine's AsyncZMQCommunicators.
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
        # None without EP peers.
        self.ep_channel = None
        if get_pg_size(tp_ep_group) > 1:
            self.ep_channel = EPChannel(tp_ep_group, context=self._ctx, bind_host=bind_host)

    async def wait_for_followers(self, timeout: float = 60.0):
        """Wait until the followers of each channel this rank leads are subscribed to it."""
        if self.is_mp_coordinator and self._follower_topics:
            await self._mp_channel.wait_for_subscribers(self._follower_topics, timeout=timeout)
        if self.ep_channel is not None:
            await self.ep_channel.wait_for_followers(timeout=timeout)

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
        if self.ep_channel is not None:
            self.ep_channel.shutdown()
        self._ctx.term()

    async def readable(self):
        """Wait until something has arrived for this rank: on the MP coordinator a message
        from the DP coordinator or news on the EP channel, on a follower the next batch."""
        if not self.is_mp_coordinator:
            await self._mp_channel.readable()
        elif self.ep_channel is None:
            await self._coord.readable()
        elif not self.ep_channel.news.is_set():
            waits = [
                asyncio.ensure_future(self._coord.readable()),
                asyncio.ensure_future(self.ep_channel.news.wait()),
            ]
            try:
                await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for wait in waits:
                    wait.cancel()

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
