# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import struct
from collections.abc import Iterable

import torch.distributed as dist

from megatron.core.inference.async_zmq_endpoint import AsyncZmqEndpoint

try:
    import zmq

    HAVE_ZMQ = True
except ImportError:
    from unittest.mock import MagicMock

    zmq = MagicMock()
    HAVE_ZMQ = False


class RankedPubSub:
    """Rank-specific readiness topics, by which a publisher sees each subscriber join."""

    def __init__(self, readiness_topic_prefix: bytes):
        self.readiness_topic_prefix = readiness_topic_prefix

    def readiness_topic(self, rank: int) -> bytes:
        """The topic `rank` subscribes to so the publisher can see it join."""
        return self.readiness_topic_prefix + struct.pack("!I", rank)

    def wait_for_subscribers(
        self, publisher_socket: zmq.Socket, ranks: Iterable[int], *, timeout_ms: int = 60_000
    ) -> None:
        """Wait until the XPUB socket reports every distinct rank as subscribed."""
        topics_by_rank = {rank: self.readiness_topic(rank) for rank in ranks}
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
    ):
        """
        Constructor for AsyncZMQCommunicator. Sets up ZMQ sockets
        for communication among ranks in the given process group.
        Args:
            zmq_context (zmq.Context): ZMQ context to create sockets.
            process_group (dist.ProcessGroup): Process group for communication.
            hostname (str | None): Hostname or IP address to use for ZMQ socket binding.
                If None, defaults to socket.gethostname().
        """
        self.rank = dist.get_rank(process_group)
        self.world_size = dist.get_world_size(process_group)
        self.is_leader = self.rank == 0
        self._broadcast_pub_sub = RankedPubSub(b"AsyncZMQCommunicator.broadcast:")

        # The leader gathers one row from every follower, then publishes the result.
        # It binds both sockets and shares their addresses with its peers.
        self._gather = AsyncZmqEndpoint(
            "PULL" if self.is_leader else "PUSH",
            context=zmq_context,
            bind=True,
            bind_host=hostname,
            process_group=process_group,
            is_leader=self.is_leader,
        )
        # A follower subscribes to its readiness topic before the empty collective topic,
        # so that the XPUB receives an explicit identity command for this rank.
        self._bcast = AsyncZmqEndpoint(
            "XPUB" if self.is_leader else "SUB",
            context=zmq_context,
            bind=True,
            bind_host=hostname,
            subscribe=[self._broadcast_pub_sub.readiness_topic(self.rank), b""],
            process_group=process_group,
            is_leader=self.is_leader,
        )

        # Every ProcessGroup peer must have subscribed before the leader's first broadcast
        # (rank-specific topics make duplicate reconnect notifications idempotent).
        # The first collective waits for that, so construction does not block on the peers.
        self._subscribers_ready = not self.is_leader

    async def all_reduce_max(self, *local_vals: int) -> int | tuple[int, ...]:
        """Element-wise all-reduce max of one or more integers.

        Packs all values into a single message so the communication cost
        is independent of the number of values. Waiting for the peers yields the event loop.

        Returns a single int when called with one argument, otherwise a tuple.
        """
        n = len(local_vals)
        if n == 0:
            raise ValueError("all_reduce_max requires at least one value")

        if self.world_size <= 1:
            return local_vals[0] if n == 1 else local_vals

        fmt = f'!{n}i'
        payload = struct.pack(fmt, *local_vals)

        if self.is_leader:
            rows = [local_vals]
            while len(rows) < self.world_size:
                [row] = await self._gather.recv()
                rows.append(struct.unpack(fmt, row))
            maxes = tuple(max(row[i] for row in rows) for i in range(n))
            if not self._subscribers_ready:
                await self._bcast.wait_for_subscribers(
                    self._broadcast_pub_sub.readiness_topic(rank)
                    for rank in range(1, self.world_size)
                )
                self._subscribers_ready = True
            self._bcast.send([struct.pack(fmt, *maxes)])
            return maxes[0] if n == 1 else maxes

        else:
            self._gather.send([payload])
            [reply] = await self._bcast.recv()
            result = struct.unpack(fmt, reply)
            return result[0] if n == 1 else result

    # NOTE: This will be significantly simplified by the intersection of #4341 and #2276.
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
                msg = self._gather.socket.recv()
                rows.append(struct.unpack(fmt, msg))
            maxes = tuple(max(row[i] for row in rows) for i in range(n))
            if not self._subscribers_ready:
                self._broadcast_pub_sub.wait_for_subscribers(
                    self._bcast.socket, range(1, self.world_size)
                )
                self._subscribers_ready = True
            self._bcast.socket.send(struct.pack(fmt, *maxes))
            return maxes[0] if n == 1 else maxes
        else:
            self._gather.socket.send(payload)
            msg = self._bcast.socket.recv()
            result = struct.unpack(fmt, msg)
            return result[0] if n == 1 else result

    def close(self):
        """
        Close the ZMQ sockets.
        """
        # Unsent messages are discarded rather than blocking the close until they are sent.
        self._gather.shutdown()
        self._bcast.shutdown()
