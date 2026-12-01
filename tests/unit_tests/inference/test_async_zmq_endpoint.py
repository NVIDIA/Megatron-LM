# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for AsyncZmqEndpoint over real sockets. No torch.distributed required."""

import asyncio
import struct

import pytest

try:
    import zmq

    HAVE_ZMQ = True
except ImportError:
    HAVE_ZMQ = False

pytestmark = [pytest.mark.skipif(not HAVE_ZMQ, reason="pyzmq required"), pytest.mark.asyncio]

from megatron.core.inference.async_zmq_endpoint import AsyncZmqEndpoint


@pytest.fixture
def make_endpoint():
    """Factory of endpoints that are closed when the test ends, pass or fail: a socket
    left open would block its context's termination at interpreter exit."""
    created = []

    def make(*args, **kwargs):
        created.append(AsyncZmqEndpoint(*args, **kwargs))
        return created[-1]

    yield make
    for endpoint in created:
        endpoint.shutdown()


async def _until(condition, timeout=5.0):
    """Run the event loop until `condition()` holds."""

    async def poll():
        while not condition():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(poll(), timeout=timeout)


def _wait_for_message(endpoint, timeout=2.0):
    """Block until a message is queued on the endpoint, without running the event loop."""
    assert endpoint.socket.poll(timeout=int(timeout * 1000)), "no message arrived"


def _unbound_address(make_endpoint):
    """An address nothing listens on: the one a probe endpoint bound and released."""
    probe = make_endpoint("PULL", bind=True, bind_host="127.0.0.1")
    probe.shutdown()
    return probe.address


async def test_async_zmq_endpoint_socket_roundtrips(make_endpoint):
    """Frames cross verbatim both ways, an awaited recv waits for a message, a send never
    waits for a peer that reads nothing, and the drain takes what is queued, in order."""
    router = make_endpoint("ROUTER", bind=True)
    dealer = make_endpoint("DEALER", identity="test-dealer", connect=router.address)
    assert dealer.peer_address == router.address and dealer.address is None
    assert router.peer_address is None

    # A recv with nothing queued waits; it does not return or raise.
    pending = asyncio.ensure_future(router.recv())
    await asyncio.sleep(0.05)
    assert not pending.done()
    dealer.send([b"a", b"b", b"c"])
    # ROUTER prepends the sender identity.
    assert await asyncio.wait_for(pending, timeout=2.0) == [b"test-dealer", b"a", b"b", b"c"]

    # A send returns whatever the peer does: neither side reads while both send more than
    # libzmq's default marks (1,000 a side) and the kernel's socket buffers would hold.
    # The drain then returns everything queued, in the order sent, and never waits.
    assert dealer.drain() == []
    payload, count = bytes(16384), 3000
    for i in range(count):
        dealer.send([struct.pack("!I", i), payload])
        router.send([b"test-dealer", struct.pack("!I", i), payload])
    for endpoint, index_frame in ((router, 1), (dealer, 0)):
        received = []
        while len(received) < count:
            _wait_for_message(endpoint)
            received += endpoint.drain()
        assert [struct.unpack("!I", m[index_frame])[0] for m in received] == list(range(count))


async def test_async_zmq_endpoint_readable_waits_without_taking(make_endpoint):
    """`readable` returns once a message is queued and leaves it there, including for a
    message whose descriptor edge a send on the same socket consumed, even a send that
    raised."""
    router = make_endpoint("ROUTER", bind=True)
    dealer = make_endpoint("DEALER", identity="d", connect=router.address)
    dealer.send([b"hello"])
    assert await asyncio.wait_for(router.recv(), timeout=2.0) == [b"d", b"hello"]

    # Nothing queued: the wait stays pending until a message arrives, and does not take it.
    waiting = asyncio.ensure_future(dealer.readable())
    await asyncio.sleep(0.05)
    assert not waiting.done()
    router.send([b"d", b"one"])
    await asyncio.wait_for(waiting, timeout=2.0)
    await asyncio.wait_for(dealer.readable(), timeout=2.0)
    assert dealer.drain() == [[b"one"]]

    # A call on the socket consumes the descriptor's edge for a message that landed
    # before the loop ran (a send does it in production, the poll does it here), so
    # the loop will never see that arrival: the send itself flags it.
    waiting = asyncio.ensure_future(dealer.readable())
    await asyncio.sleep(0.05)
    router.send([b"d", b"two"])
    _wait_for_message(dealer)
    dealer.send([b"again"])
    await asyncio.wait_for(waiting, timeout=2.0)
    assert dealer.drain() == [[b"two"]]

    # A send that raises flags it too: here one to a peer the ROUTER does not know.
    router.socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
    assert await asyncio.wait_for(router.recv(), timeout=2.0) == [b"d", b"again"]
    waiting = asyncio.ensure_future(router.readable())
    await asyncio.sleep(0.05)
    dealer.send([b"three"])
    _wait_for_message(router)
    with pytest.raises(zmq.ZMQError):
        router.send([b"nobody", b"lost"])
    await asyncio.wait_for(waiting, timeout=2.0)
    assert router.drain() == [[b"d", b"three"]]


async def test_async_zmq_endpoint_listener_hands_over_every_message(make_endpoint):
    """An endpoint given `on_message` hands over every message from `start` on, in order,
    until the handler returns a true result or the endpoint is shut down. One without is
    read by its owner."""
    router = make_endpoint("ROUTER", bind=True)
    router.start()
    assert router.listener is None

    handled = {b"a": [], b"b": []}
    dealers = {}
    for name, messages in handled.items():
        dealers[name] = dealer = make_endpoint(
            "DEALER",
            identity=name.decode(),
            connect=router.address,
            on_message=lambda frames, messages=messages: messages.append(frames)
            or frames == [b"stop"],
        )
        assert dealer.listener is None
        dealer.start()
        dealer.send([b"hello"])
        assert await asyncio.wait_for(router.recv(), timeout=2.0) == [name, b"hello"]
        for i in range(5):
            router.send([name, str(i).encode(), b"body"])
    await _until(lambda: all(len(messages) == 5 for messages in handled.values()))
    for messages in handled.values():
        assert messages == [[str(i).encode(), b"body"] for i in range(5)]

    # A true result ends it, and the next message stays queued.
    router.send([b"a", b"stop"])
    router.send([b"a", b"late"])
    await asyncio.wait_for(dealers[b"a"].listener, timeout=2.0)
    assert handled[b"a"][5:] == [[b"stop"]]
    _wait_for_message(dealers[b"a"])
    assert dealers[b"a"].drain() == [[b"late"]]

    # So does shutdown.
    listener = dealers[b"b"].listener
    dealers[b"b"].shutdown()
    await asyncio.wait_for(listener, timeout=2.0)


async def test_async_zmq_endpoint_shutdown(make_endpoint):
    """A send after shutdown raises, only an owned context is terminated, and the sends
    still queued are dropped unless shutdown is asked to keep the socket's own linger."""
    endpoint = make_endpoint("PUSH", bind=True)
    endpoint.shutdown()
    assert endpoint.socket.closed and endpoint._ctx.closed
    with pytest.raises(zmq.ZMQError):
        endpoint.send([b"payload"])

    shared = zmq.Context()
    endpoint = make_endpoint("PUSH", bind=True, context=shared)
    endpoint.shutdown()
    assert endpoint.socket.closed and not shared.closed
    shared.term()

    # Nothing listens yet, so a send stays queued. Shutdown drops it, or with `linger=None`
    # keeps it for as long as the socket's own LINGER option allows.
    address = _unbound_address(make_endpoint)
    dropped = make_endpoint("PUSH", connect=address)
    dropped.send([b"dropped"])
    dropped.shutdown()
    kept = make_endpoint("PUSH", connect=address)
    kept.socket.setsockopt(zmq.LINGER, 5000)
    kept.send([b"kept"])
    closing = asyncio.get_running_loop().run_in_executor(None, kept.shutdown, None)
    receiver = make_endpoint(
        "PULL", bind=True, bind_host="127.0.0.1", bind_port=int(address.rsplit(":", 1)[1])
    )
    assert receiver.address == address
    assert await asyncio.wait_for(receiver.recv(), timeout=2.0) == [b"kept"]
    await asyncio.wait_for(closing, timeout=2.0)
    assert receiver.drain() == []


async def test_async_zmq_endpoint_taken_port_falls_back_to_a_free_one(make_endpoint):
    """A requested port that cannot be bound is replaced by a random free one."""
    first = make_endpoint("PULL", bind=True, bind_host="127.0.0.1")
    port = int(first.address.rsplit(":", 1)[1])
    second = make_endpoint("PULL", bind=True, bind_host="127.0.0.1", bind_port=port)
    assert second.address.startswith("tcp://127.0.0.1:") and second.address != first.address


async def test_async_zmq_endpoint_xpub_waits_for_subscribers(make_endpoint):
    """An XPUB leader can await per-rank readiness topics before its first publish."""
    topic = b"test.readiness:" + struct.pack("!I", 1)
    publisher = make_endpoint("XPUB", bind=True)

    # No subscriber yet: the wait must time out rather than hang.
    with pytest.raises(RuntimeError, match="missing topics"):
        await publisher.wait_for_subscribers([topic], timeout=0.2)

    # Readiness topic first, catch-all second, so the XPUB sees an explicit
    # subscription command for this rank.
    subscriber = make_endpoint("SUB", connect=publisher.address, subscribe=[topic, b""])
    await asyncio.wait_for(publisher.wait_for_subscribers([topic]), timeout=5.0)

    # The subscription has propagated, so the first publish is not dropped.
    publisher.send([b"batch", b"payload"])
    assert await asyncio.wait_for(subscriber.recv(), timeout=2.0) == [b"batch", b"payload"]
