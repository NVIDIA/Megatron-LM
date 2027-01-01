# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import contextlib
import struct
from collections.abc import Callable, Iterable, Iterator

import torch.distributed as dist

from megatron.core.inference.bind_address import advertised_endpoint, resolve_bind_host

try:
    import zmq

    HAVE_ZMQ = True
except ImportError:
    from unittest.mock import MagicMock

    zmq = MagicMock()
    HAVE_ZMQ = False


_ROUND_FORMAT = "!q"


class RankedPubSub:
    """Create PUB/SUB sockets with rank-identified subscription readiness."""

    def __init__(self, readiness_topic_prefix: bytes):
        self.readiness_topic_prefix = readiness_topic_prefix

    def _readiness_topic(self, rank: int) -> bytes:
        return self.readiness_topic_prefix + struct.pack("!I", rank)

    @staticmethod
    def create_publisher(zmq_context: zmq.Context) -> zmq.Socket:
        """Create an XPUB socket that exposes every subscription notification."""
        publisher_socket = zmq_context.socket(zmq.XPUB)
        publisher_socket.setsockopt(zmq.XPUB_VERBOSE, 1)
        return publisher_socket

    def create_subscriber(self, zmq_context: zmq.Context, address: str, rank: int) -> zmq.Socket:
        """Create a connected SUB socket with a rank-specific readiness topic."""
        subscriber_socket = zmq_context.socket(zmq.SUB)
        subscriber_socket.connect(address)
        # Subscribe to readiness before the empty collective topic so XPUB
        # receives an explicit identity command for this rank.
        subscriber_socket.setsockopt(zmq.SUBSCRIBE, self._readiness_topic(rank))
        subscriber_socket.setsockopt_string(zmq.SUBSCRIBE, "")
        return subscriber_socket

    def wait_for_subscribers(
        self, publisher_socket: zmq.Socket, ranks: Iterable[int], *, timeout_ms: int = 60_000
    ) -> None:
        """Wait until the XPUB socket reports every distinct rank as subscribed."""
        topics_by_rank = {rank: self._readiness_topic(rank) for rank in ranks}
        expected_topics = set(topics_by_rank.values())
        subscribed_topics = set()
        publisher_socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        try:
            while subscribed_topics != expected_topics:
                notification = publisher_socket.recv()
                event, topic = notification[:1], notification[1:]
                if topic not in expected_topics:
                    continue
                if event == b"\x01":
                    subscribed_topics.add(topic)
                elif event == b"\x00":
                    subscribed_topics.discard(topic)
        except zmq.Again as exc:
            missing_ranks = [
                rank for rank, topic in topics_by_rank.items() if topic not in subscribed_topics
            ]
            raise RuntimeError(
                f"Timed out waiting for ZMQ subscribers for prefix "
                f"{self.readiness_topic_prefix!r}; missing ranks: {missing_ranks}"
            ) from exc
        finally:
            publisher_socket.setsockopt(zmq.RCVTIMEO, -1)


class AsyncZMQCommunicator:
    """
    An asyncio-friendly communicator abstraction using ZMQ.
    Can be used to implement collective operations like all-reduce,
    and bcast which are asyncio friendly on top of ZMQ sockets.
    Only to be used with small amounts of data (e.g., 1 integer)
    on the CPU.
    """

    def __init__(
        self,
        zmq_context: zmq.Context,
        process_group: dist.ProcessGroup,
        hostname: str | None = None,
        announce_channel: bool = False,
    ):
        """
        Constructor for AsyncZMQCommunicator. Sets up ZMQ sockets
        for communication among ranks in the given process group.
        Args:
            zmq_context (zmq.Context): ZMQ context to create sockets.
            process_group (dist.ProcessGroup): Process group for communication.
            hostname (str | None): Address to bind the ZMQ sockets to. Defaults to loopback;
                see `megatron.core.inference.bind_address`.
            announce_channel (bool): Create the extra sockets that let
                `all_reduce_max(..., announce=True)` tell the peers a round has started
                (see `watching_announcements`).
        """
        # Normalize None to the default (world) group. get_rank/get_world_size
        # already treat None this way, but get_process_group_ranks below does
        # not accept None, so resolve it once here for all three calls.
        if process_group is None:
            process_group = dist.group.WORLD

        self.rank = dist.get_rank(process_group)
        self.world_size = dist.get_world_size(process_group)
        self.is_leader = self.rank == 0
        self._announce_out = None
        self._announce_in = None
        self._gather_poller = None
        self._round = 0
        broadcast_pub_sub = RankedPubSub(b"AsyncZMQCommunicator.broadcast:")
        announce_pub_sub = RankedPubSub(b"AsyncZMQCommunicator.announce:")
        # Get the global rank of the leader (first rank in the process group).
        src_rank = dist.get_process_group_ranks(process_group)[0]

        if self.is_leader:
            local_ip = resolve_bind_host(hostname)
            self.gather_sock = zmq_context.socket(zmq.PULL)
            self.gather_sock.bind_to_random_port(f"tcp://{local_ip}")
            gather_socket_addr = advertised_endpoint(
                self.gather_sock.getsockopt_string(zmq.LAST_ENDPOINT), local_ip
            )

            self.bcast_sock = broadcast_pub_sub.create_publisher(zmq_context)
            self.bcast_sock.bind_to_random_port(f"tcp://{local_ip}")
            bcast_socket_addr = advertised_endpoint(
                self.bcast_sock.getsockopt_string(zmq.LAST_ENDPOINT), local_ip
            )

            announce_out_addr = announce_in_addr = None
            if announce_channel:
                self._announce_out = announce_pub_sub.create_publisher(zmq_context)
                self._announce_out.bind_to_random_port(f"tcp://{local_ip}")
                announce_out_addr = advertised_endpoint(
                    self._announce_out.getsockopt_string(zmq.LAST_ENDPOINT), local_ip
                )
                self._announce_in = zmq_context.socket(zmq.PULL)
                self._announce_in.bind_to_random_port(f"tcp://{local_ip}")
                announce_in_addr = advertised_endpoint(
                    self._announce_in.getsockopt_string(zmq.LAST_ENDPOINT), local_ip
                )
                self._gather_poller = zmq.Poller()
                self._gather_poller.register(self.gather_sock, zmq.POLLIN)
                self._gather_poller.register(self._announce_in, zmq.POLLIN)

            # Share the socket addresses with all peers
            dist.broadcast_object_list(
                [gather_socket_addr, bcast_socket_addr, announce_out_addr, announce_in_addr],
                src=src_rank,
                group=process_group,
            )

        else:
            bcast_output = [None, None, None, None]
            dist.broadcast_object_list(bcast_output, src=src_rank, group=process_group)
            gather_socket_addr, bcast_socket_addr, leader_out_addr, leader_in_addr = bcast_output
            self.gather_sock = zmq_context.socket(zmq.PUSH)
            self.gather_sock.connect(gather_socket_addr)
            self.bcast_sock = broadcast_pub_sub.create_subscriber(
                zmq_context, bcast_socket_addr, self.rank
            )
            if leader_out_addr is not None:
                self._announce_in = announce_pub_sub.create_subscriber(
                    zmq_context, leader_out_addr, self.rank
                )
                self._announce_out = zmq_context.socket(zmq.PUSH)
                self._announce_out.connect(leader_in_addr)

        # Wait until every ProcessGroup peer has subscribed to the leader.
        # Rank-specific topics make duplicate reconnect notifications idempotent.
        if self.is_leader:
            broadcast_pub_sub.wait_for_subscribers(self.bcast_sock, range(1, self.world_size))
            if self._announce_out is not None:
                announce_pub_sub.wait_for_subscribers(self._announce_out, range(1, self.world_size))

    @staticmethod
    def _latest_round(sock: zmq.Socket) -> int:
        """Drain `sock` and return the highest round number received, or 0."""
        latest = 0
        while True:
            try:
                (round_id,) = struct.unpack(_ROUND_FORMAT, sock.recv(flags=zmq.NOBLOCK))
            except zmq.Again:
                return latest
            latest = max(latest, round_id)

    def _announce(self, round_id: int) -> None:
        """Tell the group that `round_id` has started.

        The leader publishes it; any other rank asks the leader to.
        """
        try:
            self._announce_out.send(struct.pack(_ROUND_FORMAT, round_id), flags=zmq.NOBLOCK)
        except zmq.Again:
            pass

    def _take_announcement(self) -> bool:
        """Drain pending announcements; True if one is for a round this rank has not joined."""
        announced = self._latest_round(self._announce_in)
        if self.is_leader and announced:
            self._announce(announced)
        return announced > self._round

    @contextlib.contextmanager
    def watching_announcements(
        self, loop: asyncio.AbstractEventLoop, callback: Callable[[], None]
    ) -> Iterator[None]:
        """Within the block, call `callback` when a peer announces a round this rank has not joined.

        Requires the announce channel.
        """

        def on_readable() -> None:
            if self._take_announcement():
                callback()

        fd = self._announce_in.getsockopt(zmq.FD)
        loop.add_reader(fd, on_readable)
        try:
            on_readable()
            yield
        finally:
            loop.remove_reader(fd)

    async def all_reduce_max(
        self, *local_vals: int, async_op=True, announce=False
    ) -> int | tuple[int, ...]:
        """Element-wise all-reduce max of one or more integers.

        Packs all values into a single message so the communication cost
        is independent of the number of values.

        With `announce`, peers that are watching (`watching_announcements`) are told that
        this round has started. Without it they join whenever they next call in.

        Returns a single int when called with one argument, otherwise a tuple.
        """
        n = len(local_vals)
        if n == 0:
            raise ValueError("all_reduce_max requires at least one value")

        if self.world_size <= 1:
            return local_vals[0] if n == 1 else local_vals

        self._round += 1
        fmt = f'!{n}i'
        payload = struct.pack(fmt, *local_vals)

        if announce and self._announce_out is not None:
            self._announce(self._round)

        if self.is_leader:
            rows = [local_vals]

            while len(rows) < self.world_size:
                if self._announce_in is not None:
                    requested = self._latest_round(self._announce_in)
                    if requested:
                        self._announce(requested)
                if (
                    not async_op
                    and self._gather_poller is not None
                    and self.gather_sock not in dict(self._gather_poller.poll())
                ):
                    continue
                try:
                    if async_op:
                        msg = self.gather_sock.recv(flags=zmq.NOBLOCK)
                    else:
                        msg = self.gather_sock.recv()
                    rows.append(struct.unpack(fmt, msg))
                except zmq.Again:
                    await asyncio.sleep(0.001)

            maxes = tuple(max(row[i] for row in rows) for i in range(n))
            self.bcast_sock.send(struct.pack(fmt, *maxes))
            if not async_op:
                await asyncio.sleep(
                    0
                )  # Yield control once to ensure that other coroutines can run.
                # This might be needed for colocated RL.
            return maxes[0] if n == 1 else maxes

        else:
            self.gather_sock.send(payload)

            while True:
                try:
                    if async_op:
                        msg = self.bcast_sock.recv(flags=zmq.NOBLOCK)
                    else:
                        msg = self.bcast_sock.recv()
                    result = struct.unpack(fmt, msg)
                    if not async_op:
                        await asyncio.sleep(
                            0
                        )  # Yield control once to ensure that other coroutines can run.
                        # This might be needed for colocated RL.
                    return result[0] if n == 1 else result
                except zmq.Again:
                    await asyncio.sleep(0.001)

    def sync_all_reduce_max(self, *local_vals: int) -> int | tuple[int, ...]:
        """Synchronous (non-asyncio) variant of all_reduce_max.

        Uses blocking ZMQ sends/recvs so it can be called from synchronous
        call sites that need a CPU-only MAX reduction across the process
        group. Intended for tiny payloads (e.g. a few integers) that would
        otherwise force a NCCL AllReduce kernel on the compute stream.

        Note: when called from inside a running asyncio event loop, the
        blocking recv will pause other coroutines on this rank until all
        peers respond. This is acceptable here because every rank reaches
        the call simultaneously and the message size is trivial.

        Returns a single int when called with one argument, otherwise a tuple.
        """
        n = len(local_vals)
        if n == 0:
            raise ValueError("sync_all_reduce_max requires at least one value")

        if self.world_size <= 1:
            return local_vals[0] if n == 1 else local_vals

        fmt = f'!{n}i'
        payload = struct.pack(fmt, *local_vals)

        if self.is_leader:
            rows = [local_vals]
            while len(rows) < self.world_size:
                msg = self.gather_sock.recv()
                rows.append(struct.unpack(fmt, msg))
            maxes = tuple(max(row[i] for row in rows) for i in range(n))
            self.bcast_sock.send(struct.pack(fmt, *maxes))
            return maxes[0] if n == 1 else maxes
        else:
            self.gather_sock.send(payload)
            msg = self.bcast_sock.recv()
            result = struct.unpack(fmt, msg)
            return result[0] if n == 1 else result

    def close(self):
        """
        Close the ZMQ sockets.
        """
        # linger=0: discard unsent messages immediately on close rather than blocking until sent.
        # The ZMQ default is to not allow `close` until all messages have been successfully sent.
        self.gather_sock.close(linger=0)
        self.bcast_sock.close(linger=0)
        for sock in (self._announce_out, self._announce_in):
            if sock is not None:
                sock.close(linger=0)
