# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared helpers for the InferenceClient unit tests.

The client's transport is an AsyncZmqEndpoint over a private ZMQ context. The tests
only care about the frames that cross the socket, so the context is replaced with a
fake whose socket records every send and serves staged replies the way a ZMQ DEALER
would. No coordinator process, no torch.distributed.
"""

import asyncio
import socket
from collections import deque
from unittest.mock import patch

import zmq

from megatron.core.inference.inference_client import InferenceClient


class FakeSocket:
    """Records sends and serves staged replies like a ZMQ DEALER, descriptor included."""

    def __init__(self):
        self.opts = {}
        self.connected_to = None
        self.sent = []
        self.closed = False
        self._inbox = deque()
        # Stands in for ZMQ's descriptor: readable from a delivery until EVENTS is read.
        self._descriptor, self._signal = socket.socketpair()
        self._descriptor.setblocking(False)

    def setsockopt(self, opt, value):
        self.opts[opt] = value

    def getsockopt(self, opt):
        if opt == zmq.FD:
            return self._descriptor.fileno()
        assert opt == zmq.EVENTS
        try:
            self._descriptor.recv(4096)
        except BlockingIOError:
            pass
        return zmq.POLLIN if self._inbox else 0

    def connect(self, addr):
        self.connected_to = addr

    def send_multipart(self, frames, flags=0):
        self.sent.append(list(frames))

    def recv_multipart(self, flags=0):
        if not self._inbox:
            raise zmq.Again()
        return self._inbox.popleft()

    def deliver(self, *frames):
        """Stage one inbound multipart message for the listener."""
        self._inbox.append(list(frames))
        self._signal.send(b"\0")

    def close(self, linger=None):
        self.closed = True
        self._descriptor.close()
        self._signal.close()


class FakeContext:
    """Hands out one FakeSocket and records termination."""

    def __init__(self, sock):
        self._sock = sock
        self.closed = False
        self.termed = False

    def socket(self, socket_type):
        return self._sock

    def term(self):
        self.termed = True
        self.closed = True


def build_client(deserialize=False, **kwargs):
    """Build an InferenceClient on a fake socket, without starting it."""
    fake_socket = FakeSocket()
    fake_context = FakeContext(fake_socket)
    with patch("megatron.core.inference.async_zmq_endpoint.zmq.Context", return_value=fake_context):
        client = InferenceClient("tcp://127.0.0.1:5555", deserialize=deserialize, **kwargs)
    return client, fake_context, fake_socket


def make_client(deserialize=False, **kwargs):
    """Build and start a client; the CONNECT frame is then ``fake_socket.sent[0]``."""
    client, fake_context, fake_socket = build_client(deserialize, **kwargs)
    client.start()
    return client, fake_context, fake_socket


def last_frames(fake_socket):
    """The most recent multipart message sent on the fake socket."""
    return fake_socket.sent[-1]


async def settle():
    """Let the listener take everything delivered so far: one loop pass for the
    descriptor, one for the listener, one for whatever it resolved."""
    for _ in range(3):
        await asyncio.sleep(0)
