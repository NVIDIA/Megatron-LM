# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import contextlib
import os
import statistics
import threading
import time
import weakref
from unittest.mock import MagicMock, patch

import msgpack
import pytest
import zmq

from megatron.core.inference.headers import Headers
from megatron.core.inference.inference_client import (
    InferenceClient,
    InferenceRequestAborted,
    InferenceRequestError,
)
from megatron.core.inference.sampling_params import SamplingParams

pytestmark = pytest.mark.asyncio


def _fake_zmq_socket():
    """A mocked socket whose FD is always readable.

    Tests queue replies on the mock without signalling an FD, so the receiver must
    re-check the socket on every loop iteration rather than wait for an edge.
    """
    fake_socket = MagicMock(name="zmq_socket")
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"\0")
    weakref.finalize(fake_socket, os.close, read_fd)
    weakref.finalize(fake_socket, os.close, write_fd)
    fake_socket.getsockopt.side_effect = lambda option: read_fd if option == zmq.FD else 0
    return fake_socket


def _make_client(deserialize: bool = False):
    """Build an InferenceClient with a mocked zmq Context/Socket.

    The real ctor binds a DEALER socket against a TCP endpoint; we only care
    about the bytes it sends/receives, so we replace zmq.Context wholesale.
    """
    fake_socket = _fake_zmq_socket()
    fake_context = MagicMock(name="zmq_context")
    fake_context.socket.return_value = fake_socket
    with patch("megatron.core.inference.inference_client.zmq.Context", return_value=fake_context):
        client = InferenceClient("tcp://127.0.0.1:5555", deserialize=deserialize)
    return client, fake_context, fake_socket


async def test_inference_client_lifecycle():
    """End-to-end lifecycle of InferenceClient with mocked zmq sockets:
    construct → start (CONNECT handshake) → add_request (SUBMIT_REQUEST) →
    listener delivers ENGINE_REPLY → control signal (pause + set epoch) →
    stop (cancels listener, cancels pending futures, closes socket).

    Per reviewer guidance, the per-step assertions are intentionally bundled
    into one test because the contract is the ordering, not the steps in
    isolation."""
    client, fake_context, fake_socket = _make_client()

    # Construction: DEALER socket connected, HWMs at 0, counters initialized.
    fake_socket.connect.assert_called_once_with("tcp://127.0.0.1:5555")
    opts = {call.args[0]: call.args[1] for call in fake_socket.setsockopt.call_args_list}
    assert opts[zmq.SNDHWM] == 0 and opts[zmq.RCVHWM] == 0
    assert client.next_request_id == 0
    assert client.completion_futures == {}

    # start(): handshake sends CONNECT, expects CONNECT_ACK, spawns listener task.
    # We stage two recv_multipart() replies: the CONNECT_ACK during handshake,
    # and an ENGINE_REPLY for the request we'll add below. Messages arrive as
    # [metadata, body] frames; the body is only present on replies that carry
    # one. Subsequent recvs raise zmq.Again so the listener yields back to the
    # event loop.
    recv_queue = [
        [msgpack.packb([Headers.CONNECT_ACK.value, "coordinator-instance"], use_bin_type=True)],
        [
            msgpack.packb([Headers.ENGINE_REPLY.value, 0], use_bin_type=True),
            msgpack.packb({"foo": "bar"}, use_bin_type=True),
        ],
    ]

    def fake_recv(*args, **kwargs):
        if recv_queue:
            return recv_queue.pop(0)
        raise zmq.Again()

    fake_socket.recv_multipart.side_effect = fake_recv

    client.start()
    assert client.coordinator_instance_id == "coordinator-instance"
    assert isinstance(client.listener_task, asyncio.Task)
    sent_connect = fake_socket.send.call_args.args[0]
    assert msgpack.unpackb(sent_connect, raw=False)[0] == Headers.CONNECT.value

    # add_request frames the submission as [metadata, prompt, block_hashes, media,
    # offload_params] so the coordinator can route it without decoding the prompt,
    # the media, or the offload params.
    offload_params = {"ng_capture": {"rollout_id": "r0", "model_call_id": "c1"}}
    fut = client.add_request(
        "hello", SamplingParams(temperature=0.5), offload_params=offload_params
    )
    assert isinstance(fut, asyncio.Future)
    assert client.next_request_id == 1
    assert 0 in client.request_submission_times
    submit_meta, submit_prompt, submit_hashes, submit_media, submit_offload = (
        fake_socket.send_multipart.call_args.args[0]
    )
    submit_payload = msgpack.unpackb(submit_meta, raw=False)
    assert submit_payload[0] == Headers.SUBMIT_REQUEST.value
    assert submit_payload[1] == 0
    assert submit_payload[2]["temperature"] == 0.5
    # Offload params are unbounded client data, so they ride in their own frame
    # rather than in the metadata frame the coordinator decodes per request.
    assert len(submit_payload) == 4
    assert msgpack.unpackb(submit_offload, raw=False) == offload_params
    assert msgpack.unpackb(submit_prompt, raw=False) == "hello"
    # This client was told no block size, so it reports None -- "I did not hash" --
    # and the coordinator hashes on its behalf.
    assert msgpack.unpackb(submit_hashes, raw=False) is None
    # Text-only, so the media frame is present but empty: the frame count is fixed
    # so the coordinator can reject a malformed submission on arity alone.
    assert msgpack.unpackb(submit_media, raw=False) is None

    # Listener delivers the reply: future resolves with payload + injected latency.
    # Submission-time entry is popped on completion.
    result = await asyncio.wait_for(fut, timeout=2.0)
    assert result["foo"] == "bar"
    assert "latency" in result
    assert 0 not in client.request_submission_times
    assert 0 not in client.completion_futures

    # Control helpers send the matching Headers byte (PAUSE used as a representative;
    # the dispatch table is one ctype-style mapping shared across all helpers).
    fake_socket.send.reset_mock()
    client.pause_engines()
    assert msgpack.unpackb(fake_socket.send.call_args.args[0], raw=False)[0] == Headers.PAUSE.value
    client.set_generation_epoch(42)
    epoch_payload = msgpack.unpackb(fake_socket.send.call_args.args[0], raw=False)
    assert epoch_payload[0] == Headers.SET_GENERATION_EPOCH.value
    assert epoch_payload[1] == 42

    # Submit a second request so we have a pending future for stop() to cancel.
    pending = client.add_request("p2", SamplingParams())

    # stop(): cancels listener, cancels pending futures, closes socket + terminates ctx.
    client.stop()
    await asyncio.sleep(0)  # allow cancellation to propagate
    assert client.listener_task.cancelled() or client.listener_task.done()
    assert pending.cancelled()
    assert client.completion_futures == {}
    fake_socket.close.assert_called_once_with(linger=0)
    fake_context.term.assert_called_once_with()


async def test_inference_client_connect_handshake_rejects_unexpected_reply():
    """If the coordinator replies with anything other than CONNECT_ACK during
    the handshake, the client raises AssertionError synchronously — this is a
    fatal protocol mismatch, not a recoverable error. Separated from the
    lifecycle test because it short-circuits before any state is established."""
    client, _, fake_socket = _make_client()
    fake_socket.recv_multipart.return_value = [
        msgpack.packb([Headers.STOP.value], use_bin_type=True)
    ]
    with pytest.raises(AssertionError):
        client._connect_with_inference_coordinator()


@pytest.mark.parametrize("streaming", [False, True])
async def test_failed_submission_releases_source_ownership(streaming):
    """A request that never reached the socket cannot own remote state."""
    client, _, fake_socket = _make_client()
    fake_socket.send_multipart.side_effect = RuntimeError("send failed")

    submit = client.add_request_streaming if streaming else client.add_request
    with pytest.raises(RuntimeError, match="send failed"):
        submit("prompt", SamplingParams())

    assert not client._pending_source_requests
    assert not client.completion_futures
    assert not client.streams
    assert not client.request_submission_times


async def test_add_request_with_kv_handoff_returns_future():
    """Non-streaming handoffs use the normal final-reply future path."""
    client, _, fake_socket = _make_client()
    params = SamplingParams(temperature=0.5)

    future = client.add_request_with_kv_handoff([1, 2, 3], params, {"agent": "prefill"}, [10, 11])

    assert isinstance(future, asyncio.Future)
    assert params.streaming is False
    assert client.completion_futures == {0: future}
    assert client.streams == {}
    # Framed as [metadata, prompt, src_block_ids]: src_block_ids names one block
    # per block_size_tokens of prompt, so it grows with the prompt and travels as
    # its own body rather than in the metadata frame the coordinator decodes.
    meta_frame, prompt_frame, blocks_frame = fake_socket.send_multipart.call_args.args[0]
    metadata = msgpack.unpackb(meta_frame, raw=False)
    assert metadata[0] == Headers.SUBMIT_REQUEST_WITH_KV.value
    assert metadata[1] == 0
    assert metadata[2]["streaming"] is False
    assert metadata[3] == {"agent": "prefill"}
    assert msgpack.unpackb(prompt_frame, raw=False) == [1, 2, 3]
    assert msgpack.unpackb(blocks_frame, raw=False) == [10, 11]
    future.cancel()


async def test_terminal_error_and_abort_acknowledgement():
    client, _, fake_socket = _make_client()
    recv_queue = [[msgpack.packb([Headers.CONNECT_ACK.value], use_bin_type=True)]]

    def fake_recv(*args, **kwargs):
        if recv_queue:
            return recv_queue.pop(0)
        raise zmq.Again()

    fake_socket.recv_multipart.side_effect = fake_recv
    client.start()

    failed = client.add_request("failed", SamplingParams())
    recv_queue.append([msgpack.packb([Headers.REQUEST_ERROR.value, 0, "transfer failed", True])])
    with pytest.raises(InferenceRequestError, match="transfer failed") as error:
        await asyncio.wait_for(failed, timeout=2.0)
    assert error.value.source_safe

    fake_socket.send.reset_mock()
    unsafe = client.add_request("unsafe", SamplingParams())
    recv_queue.append([msgpack.packb([Headers.REQUEST_ERROR.value, 1, "read failed", False])])
    with pytest.raises(InferenceRequestError, match="read failed") as error:
        await asyncio.wait_for(unsafe, timeout=2.0)
    assert not error.value.source_safe
    automatic_abort = msgpack.unpackb(fake_socket.send.call_args.args[0], raw=False)
    assert automatic_abort == [Headers.ABORT_REQUEST.value, 1]
    assert 1 not in client.abort_futures
    fake_socket.send.reset_mock()
    abort_ack = client.abort_request_and_wait(1)
    assert abort_ack.get_loop() is asyncio.get_running_loop()
    assert not abort_ack.done()
    fake_socket.send.assert_not_called()
    recv_queue.append([msgpack.packb([Headers.REQUEST_ABORTED.value, 1, True])])
    assert await asyncio.wait_for(abort_ack, timeout=2.0)
    await asyncio.sleep(0)
    assert 1 not in client.abort_futures
    assert 1 not in client.aborted_request_ids

    recv_queue.append(
        [
            msgpack.packb([Headers.ENGINE_REPLY.value, 1], use_bin_type=True),
            msgpack.packb({}, use_bin_type=True),
        ]
    )
    await asyncio.sleep(0.01)
    assert not client.listener_task.done()

    client.stop()


@pytest.mark.parametrize("completed_before_abort", [False, True])
async def test_abort_acknowledges_racing_normal_completion(completed_before_abort):
    client, _, socket = _make_client()
    replies = [[msgpack.packb([Headers.CONNECT_ACK.value])]]

    def receive(*args, **kwargs):
        if replies:
            return replies.pop(0)
        raise zmq.Again()

    socket.recv_multipart.side_effect = receive
    client.start()
    try:
        stream = client.add_request_streaming([1, 2], SamplingParams())
        reply = [
            msgpack.packb([Headers.ENGINE_REPLY.value, stream.request_id]),
            msgpack.packb({"status": "COMPLETED", "generated_tokens": [3]}),
        ]
        if completed_before_abort:
            replies.append(reply)
            async with asyncio.timeout(2):
                while stream.request_id in client.streams:
                    await asyncio.sleep(0.005)
        socket.send.reset_mock()
        ack = client.abort_request_and_wait(stream.request_id)
        if completed_before_abort:
            socket.send.assert_not_called()
        else:
            with pytest.raises(InferenceRequestAborted) as error:
                await anext(stream)
            assert not error.value.source_safe
            replies.append(reply)
        assert await asyncio.wait_for(ack, timeout=2)
        assert not client._pending_source_requests
        assert not client.aborted_request_ids
        with pytest.raises(ValueError, match="Unknown request ID"):
            client.abort_request_and_wait(client.next_request_id)
    finally:
        client.stop()


async def test_fire_and_forget_abort_acknowledgement_clears_late_reply_guard():
    client, _, fake_socket = _make_client()
    recv_queue = [[msgpack.packb([Headers.CONNECT_ACK.value], use_bin_type=True)]]

    def fake_recv(*args, **kwargs):
        if recv_queue:
            return recv_queue.pop(0)
        raise zmq.Again()

    fake_socket.recv_multipart.side_effect = fake_recv
    client.start()

    request_id, _ = client.add_request_with_id("aborted", SamplingParams())
    assert client.abort_request(request_id) is None
    assert request_id in client.aborted_request_ids
    assert request_id not in client.abort_futures

    recv_queue.append(
        [msgpack.packb([Headers.REQUEST_ABORTED.value, request_id, True], use_bin_type=True)]
    )
    for _ in range(100):
        if request_id not in client.aborted_request_ids:
            break
        await asyncio.sleep(0.005)

    assert request_id not in client.aborted_request_ids
    client.stop()


def _configured_client(policy=None, block_size=4):
    from megatron.core.inference.config import PrefixCachingCoordinatorPolicy

    fake_socket = _fake_zmq_socket()
    fake_context = MagicMock(name="zmq_context")
    fake_context.socket.return_value = fake_socket
    with patch("megatron.core.inference.inference_client.zmq.Context", return_value=fake_context):
        client = InferenceClient(
            "tcp://127.0.0.1:5555",
            block_size_tokens=block_size,
            prefix_caching_coordinator_policy=policy
            or PrefixCachingCoordinatorPolicy.LONGEST_PREFIX,
        )
    return client, fake_socket


def _hash_frame(fake_socket):
    return msgpack.unpackb(fake_socket.send_multipart.call_args.args[0][2], raw=False)


async def test_unconfigured_client_says_it_did_not_hash():
    """The regression that matters: None, never [].

    Callers that build an InferenceClient directly -- MegatronAsyncLLM,
    megatron.rl, the coordinator example -- configure neither the block size nor
    the policy. Reporting an empty list for them reads as "hashed, nothing
    matched", so the coordinator skips its own hashing and prefix-affinity
    routing silently degrades to load balancing with nothing raising.
    """
    fake_socket = _fake_zmq_socket()
    fake_context = MagicMock(name="zmq_context")
    fake_context.socket.return_value = fake_socket
    with patch("megatron.core.inference.inference_client.zmq.Context", return_value=fake_context):
        client = InferenceClient("tcp://127.0.0.1:5555")
    client.add_request(list(range(8)), SamplingParams()).cancel()
    assert _hash_frame(fake_socket) is None


async def test_configured_client_hashes_a_text_prompt():
    import torch

    from megatron.core.inference.inference_request import compute_block_hashes_batched

    client, fake_socket = _configured_client()
    tokens = list(range(8))
    client.add_request(tokens, SamplingParams()).cancel()
    assert _hash_frame(fake_socket) == compute_block_hashes_batched(
        torch.tensor(tokens, dtype=torch.int64), block_size=4
    )


async def test_multimodal_hashes_keep_text_affinity_independent():
    """Coordinator text-prefix hashes do not include the orthogonal media identity."""
    import torch

    from megatron.core.inference.inference_request import compute_block_hashes_batched

    client, fake_socket = _configured_client()
    tokens = list(range(8))

    client.add_request(tokens, SamplingParams()).cancel()
    text_hashes = _hash_frame(fake_socket)

    client.add_request(tokens, SamplingParams(), multi_modal_data={"image": b"jpeg"}).cancel()
    media_hashes = _hash_frame(fake_socket)

    assert media_hashes == text_hashes
    assert media_hashes == compute_block_hashes_batched(
        torch.tensor(tokens, dtype=torch.int64), block_size=4
    )


@pytest.mark.parametrize(
    "prompt",
    [
        pytest.param([1, 9, 2, 3, 4, 5, 6, 7], id="compact"),
        pytest.param([1, 9, 9, 9, 9, 2, 3, 4, 5, 6, 7], id="expanded"),
        pytest.param([1, 9, 9, 2, 8, 8, 8, 3, 4, 5, 6, 7, 7, 7], id="two-media-and-real-repeats"),
        pytest.param([9, 9, 1, 2, 3, 4, 5, 6], id="leading-media"),
    ],
)
async def test_client_and_coordinator_hash_every_prompt_alike(prompt):
    """The client and the coordinator hash every prompt alike."""
    from tests.unit_tests.inference.coordinator_test_utils import make_coordinator_direct

    expandable = [8, 9]
    client, fake_socket = _configured_client()
    coordinator = make_coordinator_direct(expandable_token_ids=expandable)

    client.add_request(
        prompt,
        SamplingParams(),
        multi_modal_data={"image": b"jpeg", "expandable_token_ids": expandable},
    ).cancel()

    assert _hash_frame(fake_socket) == coordinator.compute_request_hashes(prompt)


async def test_expandable_token_ids_are_not_sent_to_the_coordinator_as_media_metadata():
    client, fake_socket = _configured_client()

    client.add_request(
        list(range(8)),
        SamplingParams(),
        multi_modal_data={"image": b"jpeg", "expandable_token_ids": [9]},
    ).cancel()

    frames = fake_socket.send_multipart.call_args.args[0]
    assert "expandable_token_ids" not in msgpack.unpackb(frames[0], raw=False)[3]


async def test_media_bytes_travel_in_their_own_frame():
    """Media rides in a body frame; only its bounded descriptor is metadata.

    The coordinator decodes and repacks the metadata frame for every request, so
    anything unbounded in it is paid for on a loop shared by every rank. Raw
    video reaches hundreds of megabytes, which is three orders of magnitude more
    than the prompt decode the earlier split removed.
    """
    from megatron.core.inference.inference_request import compute_media_cache_key

    client, fake_socket = _configured_client()
    image = b"jpeg-payload"

    client.add_request(list(range(8)), SamplingParams(), multi_modal_data={"image": image}).cancel()
    meta_frame, _prompt, _hashes, media_frame, _offload = fake_socket.send_multipart.call_args.args[
        0
    ]

    media_meta = msgpack.unpackb(meta_frame, raw=False)[3]
    assert media_meta == {
        "media_hash_keychain": [compute_media_cache_key("image", image)],
        "modality": "image",
    }
    # The bytes are in the body frame, and nowhere in the metadata frame.
    assert msgpack.unpackb(media_frame, raw=False) == [image]
    assert image not in meta_frame


async def test_media_frames_round_trip_back_to_serialized_form():
    """What the engine reassembles from the two frames is what was serialized."""
    from megatron.core.inference.inference_request import (
        merge_multimodal_data,
        normalize_media_cache_keychain,
        serialize_multimodal_data,
    )

    client, fake_socket = _configured_client()
    multi_modal_data = {"image": [b"a", b"bb"], "media_tokens_preexpanded": True}

    client.add_request(list(range(8)), SamplingParams(), multi_modal_data=multi_modal_data).cancel()
    meta_frame, _prompt, _hashes, media_frame, _offload = fake_socket.send_multipart.call_args.args[
        0
    ]

    reassembled = merge_multimodal_data(
        msgpack.unpackb(meta_frame, raw=False)[3], msgpack.unpackb(media_frame, raw=False)
    )
    # msgpack has no tuples, so the keychain arrives as a list; the coordinator and engine
    # normalize it back to a tuple on receipt.
    assert isinstance(reassembled["media_hash_keychain"], list)
    reassembled["media_hash_keychain"] = normalize_media_cache_keychain(
        reassembled["media_hash_keychain"]
    )
    assert reassembled == serialize_multimodal_data(multi_modal_data)


async def test_load_balanced_policy_skips_hashing():
    """Nobody reads them under LOAD_BALANCED, so computing them is pure overhead."""
    from megatron.core.inference.config import PrefixCachingCoordinatorPolicy

    client, fake_socket = _configured_client(PrefixCachingCoordinatorPolicy.LOAD_BALANCED)
    client.add_request(list(range(8)), SamplingParams()).cancel()
    assert _hash_frame(fake_socket) == []


async def test_string_prompt_is_left_to_the_coordinator():
    """Hashing needs token ids, and the client has no tokenizer."""
    client, fake_socket = _configured_client()
    client.add_request("some prompt text", SamplingParams()).cancel()
    assert _hash_frame(fake_socket) is None


async def test_add_request_with_id_returns_the_id_abort_needs():
    """The id handed back is the one that reaches the coordinator as ABORT_REQUEST.

    A non-streaming HTTP response writes nothing to the socket while it
    generates, so a client that disconnects mid-generation is never discovered
    as a broken pipe. The handler has to abort explicitly, and abort_request
    takes an id -- with only the future in hand there is nothing to name, and
    cancelling the future alone leaves the engine generating. add_request keeps
    returning the future alone, delegating here for the id sequence.
    """
    client, _, fake_socket = _make_client()

    delegated = client.add_request("a", SamplingParams())
    request_id, future = client.add_request_with_id("hello", SamplingParams())

    assert isinstance(future, asyncio.Future)
    assert request_id == 1, "add_request must consume an id from the same counter"
    assert client.completion_futures == {0: delegated, request_id: future}
    # The submission travels as multipart frames; header and id are in frame 0.
    submitted = msgpack.unpackb(fake_socket.send_multipart.call_args.args[0][0], raw=False)
    assert submitted[0] == Headers.SUBMIT_REQUEST.value
    assert submitted[1] == request_id

    client.abort_request(request_id)

    aborted = msgpack.unpackb(fake_socket.send.call_args.args[0], raw=False)
    assert aborted == [Headers.ABORT_REQUEST.value, request_id]
    # The abort has to drop local state too, or the handler leaks a future that
    # nothing will ever resolve.
    assert request_id not in client.completion_futures
    assert request_id in client.aborted_request_ids

    delegated.cancel()


async def test_fire_and_forget_abort_after_unsafe_terminal_error():
    client, _, socket = _make_client()
    request_id, future = client.add_request_with_id("unsafe", SamplingParams())
    # REQUEST_ERROR(source_safe=False) pops the public future but deliberately
    # retains this ownership marker until an abort acknowledgement arrives.
    client.completion_futures.pop(request_id)
    socket.send.reset_mock()
    # Only a sent abort is recorded, so one whose send failed is retried.
    socket.send.side_effect = [RuntimeError("send failed"), None]
    with pytest.raises(RuntimeError, match="send failed"):
        client.abort_request(request_id)
    assert request_id not in client.aborted_request_ids

    client.abort_request(request_id)

    payload = msgpack.unpackb(socket.send.call_args.args[0], raw=False)
    assert payload == [Headers.ABORT_REQUEST.value, request_id]
    assert request_id in client.aborted_request_ids
    future.cancel()


def _consume_reply_for_a_completed_request(client):
    """Submit, then stand in for _recv_task delivering the final reply."""
    request_id, future = client.add_request_with_id("hello", SamplingParams())
    # _recv_task pops the future from completion_futures immediately before
    # resolving it.
    client.completion_futures.pop(request_id)
    client._mark_source_safe(request_id)
    future.set_result({"tokens": [1]})
    return request_id


def _consume_reply_for_a_finished_stream(client):
    """Same, for the streaming path, whose AsyncStream aborts on close."""
    stream = client.add_request_streaming("hello", SamplingParams())
    # _recv_task pops the stream before delivering the final frame.
    client.streams.pop(stream.request_id)
    client._mark_source_safe(stream.request_id)
    return stream.request_id


@pytest.mark.parametrize(
    "finish_request",
    [_consume_reply_for_a_completed_request, _consume_reply_for_a_finished_stream],
    ids=["completed_future", "finished_stream"],
)
async def test_abort_request_ignores_a_request_with_no_local_state(finish_request):
    """A completed request must not be recorded in aborted_request_ids.

    That set is pruned in exactly one place -- _recv_task, when an ENGINE_REPLY
    arrives for the id. Once the reply has been consumed no further reply will
    ever arrive, so recording the id there leaks an entry for the lifetime of
    the process: the same unbounded growth this abort path exists to prevent,
    moved from the engine's batch into the client. The new callers hit this
    routinely -- gather propagates on the first failure while siblings that
    already succeeded are aborted after completion.
    """
    client, _, fake_socket = _make_client()

    request_id = finish_request(client)
    fake_socket.send.reset_mock()

    client.abort_request(request_id)

    assert request_id not in client.aborted_request_ids
    # The coordinator has already dropped its mapping for a finished request,
    # so the ABORT_REQUEST send would be wasted too.
    fake_socket.send.assert_not_called()


@contextlib.contextmanager
def _live_client():
    """A started client connected to a real ROUTER socket standing in for the coordinator.

    Enter it inside the test's event loop: the client's receiver runs on the running loop.
    """
    context = zmq.Context()
    router = context.socket(zmq.ROUTER)
    router.setsockopt(zmq.SNDHWM, 0)
    address = f"tcp://127.0.0.1:{router.bind_to_random_port('tcp://127.0.0.1')}"
    peer = {}

    def accept():
        identity, payload = router.recv_multipart()
        assert msgpack.unpackb(payload, raw=False)[0] == Headers.CONNECT.value
        peer["identity"] = identity
        router.send_multipart([identity, msgpack.packb([Headers.CONNECT_ACK.value, "live"])])

    handshake = threading.Thread(target=accept)
    handshake.start()
    client = InferenceClient(address)
    client.start(connect_timeout_seconds=10)
    handshake.join()

    def send_partial(request_id, token):
        metadata = msgpack.packb([Headers.ENGINE_REPLY_PARTIAL.value, request_id])
        router.send_multipart([peer["identity"], metadata, msgpack.packb({"new_tokens": [token]})])

    try:
        yield client, send_partial
    finally:
        client.stop()
        router.close(linger=0)
        context.term()


async def test_stop_twice_before_listener_unwinds():
    """A second stop must not query the already closed ZMQ socket."""
    with _live_client() as (client, _):
        await asyncio.sleep(0)
    # Exiting the context called stop() without yielding to the listener.
    client.stop()
    with pytest.raises(asyncio.CancelledError):
        await client.listener_task


async def test_listener_cleanup_preserves_reader_on_reused_fd():
    """Simulate immediate FD reuse with the mock socket's always-readable pipe."""
    client, _, socket = _make_client()
    socket.recv_multipart.side_effect = [[msgpack.packb([Headers.CONNECT_ACK.value])], zmq.Again()]
    client.start()
    await asyncio.sleep(0)
    fd = socket.getsockopt(zmq.FD)
    client.stop()

    # Install a new reader before the cancelled listener's finally block runs.
    loop = asyncio.get_running_loop()
    ready = asyncio.Event()
    loop.add_reader(fd, ready.set)
    try:
        with pytest.raises(asyncio.CancelledError):
            await client.listener_task
        await asyncio.wait_for(ready.wait(), timeout=1)
    finally:
        loop.remove_reader(fd)


async def test_reply_to_an_idle_client_is_delivered_promptly():
    """The receiver waits for the socket, not for a polling interval.

    A 5 ms sleep-poll delays each reply by 0-5 ms (median 2.5 ms) once the socket has
    been idle; waiting for readability delivers it in well under a millisecond.
    """
    with _live_client() as (client, send_partial):
        stream = client.add_request_streaming("hello", SamplingParams())
        delays = []
        for token in range(20):
            await asyncio.sleep(0.02)  # the receiver is parked on an empty socket
            sent = time.perf_counter()
            send_partial(stream.request_id, token)
            item = await asyncio.wait_for(anext(stream), timeout=2.0)
            delays.append(time.perf_counter() - sent)
            assert item == {"partial": {"new_tokens": [token]}}
    assert statistics.median(delays) < 1e-3, delays


async def test_bursts_and_interleaved_sends_lose_no_reply():
    """Every reply is delivered, in order, however it races the client's own sends.

    The socket's FD is edge-triggered and shared with send: a send can consume the
    edge of a reply that arrived just before it, and the receiver must still see it.
    """
    with _live_client() as (client, send_partial):
        stream = client.add_request_streaming("hello", SamplingParams())

        for token in range(200):
            send_partial(stream.request_id, token)
            time.sleep(0.0002)  # let the reply reach the client socket without running the loop
            client.unpause_engines()  # a client send right after the reply arrived
            item = await asyncio.wait_for(anext(stream), timeout=2.0)
            assert item == {"partial": {"new_tokens": [token]}}

        burst = 2000
        for token in range(burst):
            send_partial(stream.request_id, token)
        for token in range(burst):
            item = await asyncio.wait_for(anext(stream), timeout=2.0)
            assert item == {"partial": {"new_tokens": [token]}}
