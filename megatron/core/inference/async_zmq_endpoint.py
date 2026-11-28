# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import socket as _socket_mod
import time
from typing import Callable, Iterable, List, Optional

import torch.distributed as dist

from megatron.core.utils import get_asyncio_loop, trace_async_exceptions

try:
    import zmq

    HAVE_ZMQ = True
    # Plain ints: arithmetic on pyzmq's enum members costs a microsecond per use.
    _EVENTS, _POLLIN = int(zmq.EVENTS), int(zmq.POLLIN)
except ImportError:
    HAVE_ZMQ = False

# Sentinel distinguishing "no process group" from process_group=None (the world group).
_NO_PROCESS_GROUP = object()


class AsyncZmqEndpoint:
    """One ZMQ socket for asyncio: a send never waits, and a receive can be awaited.

    This class exists exclusively because pyzmq is written very badly.

    In native pyzmq asyncio communications are significantly slower than synchronous communications;
    this is unnecessary, and should be considered an implementation bug in pyzmq.

    This class reimplements asyncio pyzmq communications on top of sync zmq.
    """

    def __init__(
        self,
        socket_type: str,
        *,
        context: "zmq.Context | None" = None,
        connect: "str | None" = None,
        bind: bool = False,
        bind_host: "str | None" = None,
        identity: "str | None" = None,
        subscribe: "list[bytes] | None" = None,
        process_group=_NO_PROCESS_GROUP,
        is_leader: bool = True,
        on_message: Optional[Callable[[List[bytes]], None]] = None,
    ):
        """Create the socket, bind and connect it.

        Args:
            socket_type (str): ZMQ socket type, e.g. 'DEALER', 'XPUB', 'SUB', 'PUSH' or 'PULL'.
            context (zmq.Context | None): Context to create the socket in. The caller keeps
                ownership and terminates it once every endpoint sharing it is shut down. By
                default the endpoint creates a private context and terminates it on shutdown.
            connect (str | None): Address to connect to, e.g. "tcp://host:port".
                With `process_group`, every rank connects to the address given on rank 0.
            bind (bool): Whether to bind the socket, on a random free port; the bound address
                is `self.address`.
                With `process_group`, only the leader binds and the other ranks connect.
            bind_host (str | None): Host or IP to bind on. Defaults to this machine's hostname;
                pass a routable address where that resolves to loopback.
            identity (str | None): ZMQ identity of the socket, by which a ROUTER peer
                addresses it.
            subscribe (list[bytes] | None): Topics a SUB socket subscribes to, in order.
                Defaults to the empty topic, which matches every message.
            process_group: torch.distributed process group to share the address with: it is
                broadcast from the group's rank 0, a blocking collective that every rank of the
                group must reach by constructing its endpoint.
                `None` is the world group. By default nothing is broadcast.
            is_leader (bool): With `process_group` and `bind`, whether this rank is the leader.
            on_message (Callable[[list[bytes]], None] | None): Called with every message that
                arrives, by a listener task that `start` creates. Without it the owner reads the
                socket itself, with `recv`, `drain` or `readable`.
        """
        assert HAVE_ZMQ, "please install the pyzmq library \n pip install pyzmq"

        self._owns_ctx = context is None
        self._ctx = zmq.Context() if context is None else context
        self.socket = self._ctx.socket(getattr(zmq, socket_type))
        if identity is not None:
            self.socket.setsockopt(zmq.IDENTITY, identity.encode('utf-8'))
        # No high-water mark: a send never waits and nothing is dropped under load.
        self.socket.setsockopt(zmq.SNDHWM, 0)
        self.socket.setsockopt(zmq.RCVHWM, 0)
        if socket_type == 'SUB':
            for topic in [b""] if subscribe is None else subscribe:
                self.socket.setsockopt(zmq.SUBSCRIBE, topic)
        if socket_type == 'XPUB':
            # Report every subscription, so that `wait_for_subscribers` sees each topic.
            self.socket.setsockopt(zmq.XPUB_VERBOSE, 1)

        has_group = process_group is not _NO_PROCESS_GROUP
        # With a group, the leader binds and the address it bound is what the group shares.
        shares_bound_address = has_group and bind
        self.address = None  # where the socket is bound
        if bind and (is_leader or not has_group):
            # Multi-node deployments where gethostname() resolves to 127.0.0.1 should pass
            # `bind_host`.
            host = bind_host if bind_host is not None else _socket_mod.gethostname()
            self.socket.bind_to_random_port(f"tcp://{host}")
            self.address = self.socket.getsockopt_string(zmq.LAST_ENDPOINT)
            if shares_bound_address:
                connect = self.address
        if has_group:
            shared = [connect]
            dist.broadcast_object_list(shared, group_src=0, group=process_group)
            connect = shared[0]
        self.peer_address = None  # where the socket is connected
        if connect is not None and not (shares_bound_address and is_leader):
            self.socket.connect(connect)
            self.peer_address = connect

        self._on_message = on_message
        self.listener_task: Optional[asyncio.Task] = None
        self._readable = asyncio.Event()
        self._watched_loop: Optional[asyncio.AbstractEventLoop] = None
        self._watched_fd: Optional[int] = None

    def send(self, frames: List[bytes]):
        """Send a multipart message without waiting."""
        self.socket.send_multipart(frames, flags=zmq.NOBLOCK)
        if self._watched_loop is not None:
            # The send may have consumed the descriptor's edge for a queued message.
            self._check()

    def drain(self) -> List[List[bytes]]:
        """Return every multipart message already queued, without waiting."""
        messages = []
        getsockopt, recv_multipart = self.socket.getsockopt, self.socket.recv_multipart
        # Reading the event state costs a fraction of a receive that raises on an empty socket.
        while getsockopt(_EVENTS) & _POLLIN:
            messages.append(recv_multipart(flags=zmq.NOBLOCK))
        return messages

    async def readable(self):
        """Wait until a message is queued, without taking it."""
        self._watch(asyncio.get_running_loop())
        while True:
            # Clear first: an arrival after the check below sets the event again.
            self._readable.clear()
            self._check()
            if self._readable.is_set():
                return
            await self._readable.wait()

    async def recv(self) -> List[bytes]:
        """Await and return the next multipart message as a list of raw frames."""
        self._watch(asyncio.get_running_loop())
        socket = self.socket
        while True:
            # Clear first: an arrival after the check below sets the event again.
            self._readable.clear()
            if socket.getsockopt(_EVENTS) & _POLLIN:
                frames = socket.recv_multipart(flags=zmq.NOBLOCK)
                # Report what else is already queued.
                self._check()
                return frames
            await self._readable.wait()

    async def wait_for_subscribers(self, topics: Iterable[bytes], *, timeout: float = 60.0):
        """Await this XPUB socket's subscription notification for every topic."""
        expected, seen = set(topics), set()
        deadline = time.monotonic() + timeout
        while seen != expected:
            remaining = max(deadline - time.monotonic(), 0.0)
            try:
                [notification] = await asyncio.wait_for(self.recv(), timeout=remaining)
            except asyncio.TimeoutError:
                missing = sorted(expected - seen)
                raise RuntimeError(
                    f"Timed out waiting for ZMQ subscribers; missing topics: {missing}"
                )
            event, topic = notification[:1], notification[1:]
            if topic not in expected:
                continue
            if event == b"\x01":
                seen.add(topic)
            elif event == b"\x00":
                seen.discard(topic)

    def start(self, loop: Optional[asyncio.AbstractEventLoop] = None):
        """Watch the socket for arrivals and, with `on_message`, start the listener."""
        loop = get_asyncio_loop(loop)
        self._watch(loop)
        if self._on_message is not None and self.listener_task is None:
            self.listener_task = loop.create_task(self._listen())

    def shutdown(self):
        """Stop the listener, close the socket, and terminate the context."""
        if self.listener_task is not None and not self.listener_task.done():
            self.listener_task.cancel()
        self._unwatch()
        if not self.socket.closed:
            self.socket.close(linger=0)
        if self._owns_ctx and not self._ctx.closed:
            self._ctx.term()

    @trace_async_exceptions
    async def _listen(self):
        """Hand every arriving message to `on_message`."""
        while True:
            try:
                frames = await self.recv()
            except asyncio.CancelledError:
                break
            self._on_message(frames)

    def _watch(self, loop: asyncio.AbstractEventLoop):
        """Have `loop` flag the socket when it turns readable."""
        if loop is self._watched_loop:
            return
        self._unwatch()
        self._readable = asyncio.Event()
        self._watched_loop, self._watched_fd = loop, self.socket.getsockopt(zmq.FD)
        loop.add_reader(self._watched_fd, self._check)
        self._check()

    def _unwatch(self):
        """Stop watching; must run before the socket is closed."""
        if self._watched_loop is not None:
            self._watched_loop.remove_reader(self._watched_fd)
            self._watched_loop = self._watched_fd = None

    def _check(self):
        """Flag the socket if a message is queued."""
        if self.socket.getsockopt(_EVENTS) & _POLLIN:
            self._readable.set()
