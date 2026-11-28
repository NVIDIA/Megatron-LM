# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for the InferenceClient: wire framing against a fake socket (no coordinator
process, no torch.distributed) plus one lifecycle over real sockets."""

import asyncio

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
from tests.unit_tests.inference.inference_client_test_utils import last_frames as _last
from tests.unit_tests.inference.inference_client_test_utils import make_client as _make_client
from tests.unit_tests.inference.inference_client_test_utils import settle as _settle

pytestmark = pytest.mark.asyncio


async def test_inference_client_lifecycle():
    """End-to-end lifecycle on a fake socket: construct -> start (CONNECT first) ->
    add_request (SUBMIT_REQUEST frames) -> reply resolves the future -> control
    signal -> stop cancels the background tasks and any pending future.

    Per reviewer guidance, the per-step assertions are intentionally bundled
    into one test because the contract is the ordering, not the steps in
    isolation."""
    client, fake_context, fake_socket = _make_client()

    # Construction: DEALER socket connected, HWMs at 0, counters initialized.
    assert fake_socket.connected_to == "tcp://127.0.0.1:5555"
    assert fake_socket.opts[zmq.SNDHWM] == 0 and fake_socket.opts[zmq.RCVHWM] == 0
    assert client.next_request_id == 0
    assert client.completion_futures == {}

    # start(): CONNECT is the first frame on the wire and the listener task is running.
    # The coordinator's CONNECT_ACK is observed by that task, not awaited in a
    # blocking handshake.
    assert isinstance(client.listener_task, asyncio.Task)
    assert msgpack.unpackb(fake_socket.sent[0][0], raw=False) == [Headers.CONNECT.value]
    assert not client.connected.is_set()
    fake_socket.deliver(
        msgpack.packb([Headers.CONNECT_ACK.value, "coordinator-instance"], use_bin_type=True)
    )
    await asyncio.wait_for(client.wait_until_connected(1.0), timeout=2.0)
    assert client.coordinator_instance_id == "coordinator-instance"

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
    submit_meta, submit_prompt, submit_hashes, submit_media, submit_offload = _last(fake_socket)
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

    # The reply arrives as [metadata, body]: the future resolves with payload +
    # injected latency, and the submission-time entry is popped on completion.
    fake_socket.deliver(
        msgpack.packb([Headers.ENGINE_REPLY.value, 0], use_bin_type=True),
        msgpack.packb({"foo": "bar"}, use_bin_type=True),
    )
    result = await asyncio.wait_for(fut, timeout=2.0)
    assert result["foo"] == "bar"
    assert "latency" in result
    assert 0 not in client.request_submission_times
    assert 0 not in client.completion_futures

    # Control helpers send the matching Headers value as a single frame (PAUSE used
    # as a representative; the dispatch table is one mapping shared by all helpers).
    client.pause_engines()
    assert msgpack.unpackb(_last(fake_socket)[0], raw=False)[0] == Headers.PAUSE.value
    client.set_generation_epoch(42)
    epoch_payload = msgpack.unpackb(_last(fake_socket)[0], raw=False)
    assert epoch_payload[0] == Headers.SET_GENERATION_EPOCH.value
    assert epoch_payload[1] == 42

    # Submit a second request so we have a pending future for stop() to cancel.
    pending = client.add_request("p2", SamplingParams())

    # stop(): cancels the listener and pending futures, closes the socket + terminates ctx.
    client.stop()
    await _settle()
    assert client.listener_task.cancelled() or client.listener_task.done()
    assert pending.cancelled()
    assert client.completion_futures == {}
    assert fake_socket.closed and fake_context.termed


async def test_inference_client_ignores_unknown_reply():
    """An unexpected header on the reply socket must not kill the listener."""
    client, _, fake_socket = _make_client()
    fake_socket.deliver(msgpack.packb([Headers.STOP.value], use_bin_type=True))
    await _settle()
    assert not client.listener_task.done()

    fut = client.add_request("x", SamplingParams())
    request_id = msgpack.unpackb(_last(fake_socket)[0], raw=False)[1]
    fake_socket.deliver(
        msgpack.packb([Headers.ENGINE_REPLY.value, request_id], use_bin_type=True),
        msgpack.packb({"ok": 1}, use_bin_type=True),
    )
    assert (await asyncio.wait_for(fut, timeout=2.0))["ok"] == 1
    client.stop()


async def test_wait_until_connected_times_out_without_ack():
    """No CONNECT_ACK within the timeout raises the TimeoutError start() used to raise."""
    client, _, _ = _make_client()
    with pytest.raises(TimeoutError, match="Timed out connecting"):
        await client.wait_until_connected(0.05)
    client.stop()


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
    meta_frame, prompt_frame, blocks_frame = _last(fake_socket)
    metadata = msgpack.unpackb(meta_frame, raw=False)
    assert metadata[0] == Headers.SUBMIT_REQUEST_WITH_KV.value
    assert metadata[1] == 0
    assert metadata[2]["streaming"] is False
    assert metadata[3] == {"agent": "prefill"}
    assert msgpack.unpackb(prompt_frame, raw=False) == [1, 2, 3]
    assert msgpack.unpackb(blocks_frame, raw=False) == [10, 11]
    future.cancel()
    client.stop()


async def test_terminal_error_and_abort_acknowledgement():
    client, _, fake_socket = _make_client()
    fake_socket.deliver(msgpack.packb([Headers.CONNECT_ACK.value], use_bin_type=True))

    failed = client.add_request("failed", SamplingParams())
    fake_socket.deliver(msgpack.packb([Headers.REQUEST_ERROR.value, 0, "transfer failed", True]))
    with pytest.raises(InferenceRequestError, match="transfer failed") as error:
        await asyncio.wait_for(failed, timeout=2.0)
    assert error.value.source_safe

    unsafe = client.add_request("unsafe", SamplingParams())
    fake_socket.deliver(msgpack.packb([Headers.REQUEST_ERROR.value, 1, "read failed", False]))
    with pytest.raises(InferenceRequestError, match="read failed") as error:
        await asyncio.wait_for(unsafe, timeout=2.0)
    assert not error.value.source_safe
    assert 1 not in client.abort_futures
    abort_ack = client.abort_request_and_wait(1)
    assert abort_ack.get_loop() is asyncio.get_running_loop()
    assert not abort_ack.done()
    assert msgpack.unpackb(_last(fake_socket)[0], raw=False) == [Headers.ABORT_REQUEST.value, 1]
    fake_socket.deliver(msgpack.packb([Headers.REQUEST_ABORTED.value, 1, True]))
    assert await asyncio.wait_for(abort_ack, timeout=2.0)
    await asyncio.sleep(0)
    assert 1 not in client.abort_futures
    assert 1 not in client.aborted_request_ids

    fake_socket.deliver(
        msgpack.packb([Headers.ENGINE_REPLY.value, 1], use_bin_type=True),
        msgpack.packb({}, use_bin_type=True),
    )
    await asyncio.sleep(0.01)
    assert not client.listener_task.done()

    client.stop()


@pytest.mark.parametrize("completed_before_abort", [False, True])
async def test_abort_acknowledges_racing_normal_completion(completed_before_abort):
    client, _, fake_socket = _make_client()
    fake_socket.deliver(msgpack.packb([Headers.CONNECT_ACK.value]))
    try:
        stream = client.add_request_streaming([1, 2], SamplingParams())
        reply = (
            msgpack.packb([Headers.ENGINE_REPLY.value, stream.request_id]),
            msgpack.packb({"status": "COMPLETED", "generated_tokens": [3]}),
        )
        if completed_before_abort:
            fake_socket.deliver(*reply)
            async with asyncio.timeout(2):
                while stream.request_id in client.streams:
                    await asyncio.sleep(0.005)
        sent_before = len(fake_socket.sent)
        ack = client.abort_request_and_wait(stream.request_id)
        if completed_before_abort:
            assert len(fake_socket.sent) == sent_before
        else:
            with pytest.raises(InferenceRequestAborted) as error:
                await anext(stream)
            assert not error.value.source_safe
            fake_socket.deliver(*reply)
        assert await asyncio.wait_for(ack, timeout=2)
        assert not client._pending_source_requests
        assert not client.aborted_request_ids
        with pytest.raises(ValueError, match="Unknown request ID"):
            client.abort_request_and_wait(client.next_request_id)
    finally:
        client.stop()


async def test_fire_and_forget_abort_acknowledgement_clears_late_reply_guard():
    client, _, fake_socket = _make_client()
    fake_socket.deliver(msgpack.packb([Headers.CONNECT_ACK.value], use_bin_type=True))

    request_id, _ = client.add_request_with_id("aborted", SamplingParams())
    assert client.abort_request(request_id) is None
    assert request_id in client.aborted_request_ids
    assert request_id not in client.abort_futures

    fake_socket.deliver(
        msgpack.packb([Headers.REQUEST_ABORTED.value, request_id, True], use_bin_type=True)
    )
    for _ in range(100):
        if request_id not in client.aborted_request_ids:
            break
        await asyncio.sleep(0.005)

    assert request_id not in client.aborted_request_ids
    client.stop()


def _configured_client(policy=None, block_size=4):
    from megatron.core.inference.config import PrefixCachingCoordinatorPolicy

    client, _, fake_socket = _make_client(
        block_size_tokens=block_size,
        prefix_caching_coordinator_policy=policy or PrefixCachingCoordinatorPolicy.LONGEST_PREFIX,
    )
    return client, fake_socket


def _hash_frame(fake_socket):
    return msgpack.unpackb(_last(fake_socket)[2], raw=False)


async def test_unconfigured_client_says_it_did_not_hash():
    """The regression that matters: None, never [].

    Callers that build an InferenceClient directly -- MegatronAsyncLLM,
    megatron.rl, the coordinator example -- configure neither the block size nor
    the policy. Reporting an empty list for them reads as "hashed, nothing
    matched", so the coordinator skips its own hashing and prefix-affinity
    routing silently degrades to load balancing with nothing raising.
    """
    client, _, fake_socket = _make_client()
    client.add_request(list(range(8)), SamplingParams()).cancel()
    assert _hash_frame(fake_socket) is None
    client.stop()


async def test_configured_client_hashes_a_text_prompt():
    import torch

    from megatron.core.inference.inference_request import compute_block_hashes_batched

    client, fake_socket = _configured_client()
    tokens = list(range(8))
    client.add_request(tokens, SamplingParams()).cancel()
    assert _hash_frame(fake_socket) == compute_block_hashes_batched(
        torch.tensor(tokens, dtype=torch.int64), block_size=4
    )
    client.stop()


async def test_multimodal_hashes_are_salted_with_the_media_key():
    """Same tokens, different media, disjoint hashes.

    The client is the only place holding both the tokens and the media key, so
    it is the only place that can salt them without deriving the key twice --
    deriving it digests the media, hundreds of MB for video.
    """
    import torch

    from megatron.core.inference.inference_request import (
        compute_block_hashes_batched,
        compute_media_cache_key,
    )

    client, fake_socket = _configured_client()
    tokens = list(range(8))

    client.add_request(tokens, SamplingParams()).cancel()
    text_hashes = _hash_frame(fake_socket)

    client.add_request(tokens, SamplingParams(), multi_modal_data={"image": b"jpeg"}).cancel()
    media_hashes = _hash_frame(fake_socket)

    assert set(text_hashes).isdisjoint(media_hashes)
    assert media_hashes == compute_block_hashes_batched(
        torch.tensor(tokens, dtype=torch.int64),
        block_size=4,
        cache_salt=compute_media_cache_key("image", [b"jpeg"]),
    )
    client.stop()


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
    meta_frame, _prompt, _hashes, media_frame, _offload = _last(fake_socket)

    media_meta = msgpack.unpackb(meta_frame, raw=False)[3]
    assert media_meta == {
        "media_cache_key": compute_media_cache_key("image", [image]),
        "modality": "image",
    }
    # The bytes are in the body frame, and nowhere in the metadata frame.
    assert msgpack.unpackb(media_frame, raw=False) == [image]
    assert image not in meta_frame
    client.stop()


async def test_media_frames_round_trip_back_to_serialized_form():
    """What the engine reassembles from the two frames is what was serialized."""
    from megatron.core.inference.inference_request import (
        merge_multimodal_data,
        serialize_multimodal_data,
    )

    client, fake_socket = _configured_client()
    multi_modal_data = {"image": [b"a", b"bb"], "media_tokens_preexpanded": True}

    client.add_request(list(range(8)), SamplingParams(), multi_modal_data=multi_modal_data).cancel()
    meta_frame, _prompt, _hashes, media_frame, _offload = _last(fake_socket)

    reassembled = merge_multimodal_data(
        msgpack.unpackb(meta_frame, raw=False)[3], msgpack.unpackb(media_frame, raw=False)
    )
    assert reassembled == serialize_multimodal_data(multi_modal_data)
    client.stop()


async def test_load_balanced_policy_skips_hashing():
    """Nobody reads them under LOAD_BALANCED, so computing them is pure overhead."""
    from megatron.core.inference.config import PrefixCachingCoordinatorPolicy

    client, fake_socket = _configured_client(PrefixCachingCoordinatorPolicy.LOAD_BALANCED)
    client.add_request(list(range(8)), SamplingParams()).cancel()
    assert _hash_frame(fake_socket) == []
    client.stop()


async def test_string_prompt_is_left_to_the_coordinator():
    """Hashing needs token ids, and the client has no tokenizer."""
    client, fake_socket = _configured_client()
    client.add_request("some prompt text", SamplingParams()).cancel()
    assert _hash_frame(fake_socket) is None
    client.stop()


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
    submitted = msgpack.unpackb(_last(fake_socket)[0], raw=False)
    assert submitted[0] == Headers.SUBMIT_REQUEST.value
    assert submitted[1] == request_id

    client.abort_request(request_id)

    aborted = msgpack.unpackb(_last(fake_socket)[0], raw=False)
    assert aborted == [Headers.ABORT_REQUEST.value, request_id]
    # The abort has to drop local state too, or the handler leaks a future that
    # nothing will ever resolve.
    assert request_id not in client.completion_futures
    assert request_id in client.aborted_request_ids

    delegated.cancel()
    client.stop()


def _consume_reply_for_a_completed_request(client):
    """Submit, then stand in for _handle_reply delivering the final reply."""
    request_id, future = client.add_request_with_id("hello", SamplingParams())
    # _handle_reply pops the future from completion_futures immediately before
    # resolving it.
    client.completion_futures.pop(request_id)
    future.set_result({"tokens": [1]})
    return request_id


def _consume_reply_for_a_finished_stream(client):
    """Same, for the streaming path, whose AsyncStream aborts on close."""
    stream = client.add_request_streaming("hello", SamplingParams())
    # _handle_reply pops the stream before delivering the final frame.
    client.streams.pop(stream.request_id)
    return stream.request_id


@pytest.mark.parametrize(
    "finish_request",
    [_consume_reply_for_a_completed_request, _consume_reply_for_a_finished_stream],
    ids=["completed_future", "finished_stream"],
)
async def test_abort_request_ignores_a_request_with_no_local_state(finish_request):
    """A completed request must not be recorded in aborted_request_ids.

    That set is pruned in exactly one place -- _handle_reply, when an ENGINE_REPLY
    arrives for the id. Once the reply has been consumed no further reply will
    ever arrive, so recording the id there leaks an entry for the lifetime of
    the process: the same unbounded growth this abort path exists to prevent,
    moved from the engine's batch into the client. The new callers hit this
    routinely -- gather propagates on the first failure while siblings that
    already succeeded are aborted after completion.
    """
    client, _, fake_socket = _make_client()

    request_id = finish_request(client)
    sent_before = len(fake_socket.sent)

    client.abort_request(request_id)

    assert request_id not in client.aborted_request_ids
    # The coordinator has already dropped its mapping for a finished request,
    # so the ABORT_REQUEST send would be wasted too.
    assert len(fake_socket.sent) == sent_before
    client.stop()


async def test_inference_client_lifecycle_over_real_sockets():
    """The same contract against a bare in-process ROUTER, with several replies queued
    before the listener runs."""
    ctx = zmq.Context()
    router = ctx.socket(zmq.ROUTER)
    router.setsockopt(zmq.RCVTIMEO, 2000)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    client = InferenceClient(f"tcp://127.0.0.1:{port}")
    try:
        client.start()

        ident, payload = router.recv_multipart()
        assert msgpack.unpackb(payload, raw=False) == [Headers.CONNECT.value]
        ack = msgpack.packb([Headers.CONNECT_ACK.value], use_bin_type=True)
        router.send_multipart([ident, ack])
        await asyncio.wait_for(client.wait_until_connected(2.0), timeout=3.0)

        futures = [client.add_request([1, 2, 3], SamplingParams(temperature=0.5)) for _ in range(3)]
        for index in range(3):
            frames = router.recv_multipart()
            assert frames[0] == ident and len(frames) == 6  # identity + the 5 submission frames
            assert msgpack.unpackb(frames[1], raw=False)[1] == index
            router.send_multipart(
                [
                    ident,
                    msgpack.packb([Headers.ENGINE_REPLY.value, index], use_bin_type=True),
                    msgpack.packb({"index": index}, use_bin_type=True),
                ]
            )
        results = await asyncio.wait_for(asyncio.gather(*futures), timeout=2.0)
        assert [result["index"] for result in results] == [0, 1, 2]
        assert all("latency" in result for result in results)
    finally:
        # An open socket would block its context's termination, here and at exit.
        client.stop()
        await _settle()
        router.close(linger=0)
        ctx.term()
