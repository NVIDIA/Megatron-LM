# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import asyncio
import functools
import logging
import time
from typing import Iterable, List, Optional, Union

import torch

from megatron.core.inference.async_stream import AsyncStream
from megatron.core.inference.config import routes_on_prefix
from megatron.core.inference.inference_request import (
    DynamicInferenceRequest,
    compute_routing_block_hashes,
    serialize_multimodal_data,
    split_multimodal_data,
)
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.utils import get_asyncio_loop, trace_async_exceptions

from .headers import Headers

try:
    import zmq

    HAVE_ZMQ = True
except:
    HAVE_ZMQ = False

try:
    import msgpack

    HAVE_MSGPACK = True
except:
    HAVE_MSGPACK = False

logger = logging.getLogger(__name__)


class InferenceRequestError(RuntimeError):
    """Terminal request failure reported by the inference coordinator."""

    def __init__(self, reason: str, *, source_safe: bool = False):
        super().__init__(reason)
        self.source_safe = source_safe


class InferenceRequestAborted(InferenceRequestError):
    """The local consumer cancelled; remote source-safety still requires an ACK."""


def abort_requests(client: "InferenceClient", request_ids: Iterable[int], reason: str) -> None:
    """Tell the coordinator to stop generating the given requests.

    Args:
        client: The InferenceClient the requests were submitted through.
        request_ids: Ids from add_request_with_id.
        reason: Logged so the abort can be told apart from a normal completion.
    """
    for request_id in request_ids:
        try:
            client.abort_request(request_id)
        except Exception:  # pylint: disable=broad-except
            logger.warning("Failed to abort request %s (%s)", request_id, reason, exc_info=True)
        else:
            logger.debug("Aborted request %s (%s)", request_id, reason)


class InferenceClient:
    """
    An asynchronous client for communicating with an inference coordinator service.

    This client uses ZeroMQ (ZMQ) for messaging and MessagePack (msgpack) for
    serialization. It is designed to work within an asyncio event loop. It can
    submit inference requests, listen for completed results, and send control
    signals (e.g., pause, stop) to the inference engines.

    The client operates by connecting a ZMQ DEALER socket to the inference
    coordinator's ROUTER socket. Requests are sent with a unique ID, and an
    `asyncio.Future` is created for each request. A background task listens for
    replies from the coordinator, and when a reply is received, it resolves the
    corresponding future with the result.

    Attributes:
        context (zmq.Context): The ZeroMQ context.
        socket (zmq.Socket): The ZMQ DEALER socket used for communication.
        completion_futures (dict[int, asyncio.Future]): A dictionary mapping
            request IDs to the asyncio Future objects that will hold the results.
        next_request_id (int): A counter for generating unique request IDs.
        listener_task (asyncio.Task): The background task that listens for
            completed requests.
    """

    def __init__(
        self,
        inference_coordinator_address: str,
        deserialize: bool = False,
        block_size_tokens: Optional[int] = None,
        prefix_caching_coordinator_policy=None,
    ):
        """
        Initializes the InferenceClient.

        Args:
            inference_coordinator_address (str): The address on which the
                inference coordinator is listening.
            deserialize (bool): If True, deserialize completed requests
                into DynamicInferenceRequest objects. If False (default), return
                the raw serialized dict for lower overhead.
            block_size_tokens (Optional[int]): Token block size to hash prompts on.
                Must match the engine's KV block size, or the hashes name blocks
                the engine never cached. None leaves hashing to the coordinator.
            prefix_caching_coordinator_policy: The coordinator's routing policy,
                which decides whether anyone reads the hashes at all.
        """
        assert (
            HAVE_ZMQ
        ), "please install the pyzmq library to use InferenceClient - pip install pyzmq"
        assert (
            HAVE_MSGPACK
        ), "please install the messagepack library to use InferenceClient - pip install msgpack"
        self.context = zmq.Context()
        socket = self.context.socket(zmq.DEALER)

        # Prevent socket.send() from thread-blocking at >1000 concurrent requests
        socket.setsockopt(zmq.SNDHWM, 0)
        socket.setsockopt(zmq.RCVHWM, 0)

        socket.connect(inference_coordinator_address)

        self._loop = None
        self.socket = socket
        self.deserialize = deserialize
        self.completion_futures = {}
        self.request_submission_times = {}
        self.next_request_id = 0
        self.coordinator_instance_id: str | None = None
        self.streams: dict[int, AsyncStream[dict]] = {}
        self.aborted_request_ids: set[int] = set()
        # Cancellation and local shutdown do not prove remote transfers safe.
        # Only a terminal reply or explicit source-safe acknowledgement removes an ID.
        self._pending_source_requests: set[int] = set()
        # Resolves when abort cleanup makes transferred state safe to reuse.
        self.abort_futures: dict[int, asyncio.Future] = {}
        # Background socket receiver for request, stream, and abort replies.
        self.listener_task: asyncio.Task | None = None
        self._reader: tuple[asyncio.AbstractEventLoop, int] | None = None
        # Set when the receiver should re-check the socket; see _recv_task.
        self._recv_wakeup: asyncio.Event | None = None
        self.block_size_tokens = block_size_tokens
        self.prefix_caching_coordinator_policy = prefix_caching_coordinator_policy

    def _block_hashes(self, prompt, expandable_token_ids=None):
        """Hash the prompt into per-block routing hashes for the coordinator.

        Hashed here rather than at the coordinator because clients are many
        against its one serial loop. These compact-prompt hashes represent text
        affinity only; media affinity is scored independently by the coordinator.
        The engine computes authoritative KV hashes after media expansion and
        salts them at each media item's first embedding position.

        Returns None to mean "this client did not hash", which tells the
        coordinator to hash the prompt itself. Deliberately distinct from an
        empty list, which means it did hash and the prompt was shorter than one
        block: re-hashing that would pay the prompt decode for every short
        request, which is the cost this whole split exists to avoid.

        A client told neither the block size nor the policy cannot hash, so it
        says None rather than "nothing matched". Callers that build an
        InferenceClient directly configure neither, and reporting an empty list
        for them would silently turn prefix-affinity routing into load
        balancing, with nothing raising to say so.
        """
        if self.block_size_tokens is None or self.prefix_caching_coordinator_policy is None:
            return None
        if not routes_on_prefix(self.prefix_caching_coordinator_policy):
            # Configured, and this policy discards hashes, so nobody reads them.
            return []
        if isinstance(prompt, str):
            # Hashing needs token ids and there is no tokenizer here.
            return None
        return compute_routing_block_hashes(prompt, self.block_size_tokens, expandable_token_ids)

    def add_request(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        *,
        multi_modal_data=None,
        offload_params: Optional[dict] = None,
    ) -> asyncio.Future:
        """
        Submits a new inference request to the coordinator.

        This method sends the prompt and sampling parameters to the inference
        coordinator. It immediately returns an asyncio.Future, which can be
        awaited to get the result of the inference request when it is complete.

        Args:
            prompt (str): The input prompt to send to the language model.
            sampling_params: An object containing the sampling parameters for
                text generation (e.g., temperature, top_p). It must have a
                `serialize()` method.
            multi_modal_data: Optional vLLM-style modality dictionary.

                Images:
                    ``"image"`` accepts raw image bytes, a list of raw image
                    bytes, or a preprocessed image tensor dictionary.
                Video:
                    ``"video"`` accepts raw video bytes, a list of raw video
                    bytes, or a preprocessed video tensor dictionary.
                Audio:
                    Audio does not yet have any supported data preprocessing
                    or modeling formats.
            offload_params: Opaque JSON/msgpack-compatible metadata forwarded
                to the engine's payload stager.

        Returns:
            asyncio.Future: A future that will be resolved with a
            `DynamicInferenceRequest` object (if deserialize=True) or a raw
            serialized dict (if deserialize=False) containing the completed result.
        """
        return self.add_request_with_id(
            prompt,
            sampling_params,
            multi_modal_data=multi_modal_data,
            offload_params=offload_params,
        )[1]

    def add_request_with_id(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        *,
        multi_modal_data=None,
        offload_params: Optional[dict] = None,
    ) -> tuple[int, asyncio.Future]:
        """Submit a request and return its id alongside its completion future.

        Same submission as add_request, which delegates here. The id is what
        abort_request takes, so a caller that may need to cancel -- an HTTP
        handler whose client can disconnect mid-generation, for instance -- has
        to use this form. With only the future in hand there is no way to name
        the request to the coordinator, and cancelling the future alone leaves
        the engine generating.

        Args:
            prompt: A string or list of token IDs.
            sampling_params: Sampling parameters for the request.
            multi_modal_data: Optional vLLM-style modality dictionary; see
                add_request.

        Returns:
            tuple[int, asyncio.Future]: The request id and its completion future.
        """
        request_id = self.next_request_id
        self.next_request_id += 1
        frames = self._pack_submit_frames(
            request_id, prompt, sampling_params, multi_modal_data, offload_params=offload_params
        )
        return request_id, self._submit_request(frames, request_id)

    def _pack_submit_frames(
        self, request_id, prompt, sampling_params, multi_modal_data, *, offload_params=None
    ):
        """Build the multipart frames for a SUBMIT_REQUEST.

        Shared by the blocking and streaming submit paths so the wire format is
        defined once.

        Five frames, each with a different contract:

        0 metadata
            Decoded and repacked by the coordinator on every request, so
            everything in it must be bounded. Carries the sampling params and
            the media descriptor, whose ``media_hash_keychain`` the coordinator
            reads for media affinity and, when nobody hashed upstream, as the
            salt for hashing there.
        1 prompt
            Never decoded by the coordinator, forwarded to the engine verbatim.
            Skipping that decode is the point of the split: it is one serial
            loop shared by every rank, and the decode grows with prompt length.
        2 block hashes
            Decoded by the coordinator, consumed for routing, and not forwarded
            -- the engine computes its own KV hashes. One int per block rather
            than one per token, which is why it does not belong in frame 0.
            None means this client did not hash; see :meth:`_block_hashes`.
        3 media
            Never decoded by the coordinator, forwarded to the engine verbatim.
            Same reasoning as the prompt but a larger payload: raw image or
            video bytes, or serialized preprocessed tensors.
        4 offload params
            Never decoded by the coordinator, forwarded to the engine verbatim.
            Opaque client-supplied metadata for the engine's prompt preparer and
            payload stager, so it is unbounded and cannot share frame 0. Decoded
            on MP rank 0 by the prompt preparer before the broadcast, and by every
            rank at admission.

        The frame count is fixed rather than varying with media or offload
        params, so a malformed submission is caught by an arity check at the
        coordinator; a text-only request without params pays one byte each for
        a None media frame and a None offload frame.

        Returns:
            list: The frames to send, in wire order.
        """
        # If multi_modal_data is already serialized, then this is an identity function.
        serialized_multi_modal_data = serialize_multimodal_data(multi_modal_data)
        expandable_token_ids = (
            serialized_multi_modal_data.pop("expandable_token_ids", None)
            if serialized_multi_modal_data
            else None
        )
        media_meta, media_payload = split_multimodal_data(serialized_multi_modal_data)
        return [
            msgpack.packb(
                [Headers.SUBMIT_REQUEST.value, request_id, sampling_params.serialize(), media_meta],
                use_bin_type=True,
            ),
            self._pack_prompt(prompt),
            # Routing hashes, when the caller computed them. None means it did
            # not, and the coordinator hashes the prompt itself -- deliberately
            # distinct from an empty list, which means the caller hashed and the
            # prompt was shorter than one block.
            msgpack.packb(self._block_hashes(prompt, expandable_token_ids), use_bin_type=True),
            msgpack.packb(media_payload, use_bin_type=True),
            msgpack.packb(offload_params, use_bin_type=True),
        ]

    @staticmethod
    def _pack_prompt(prompt):
        """Pack a prompt into its own frame.

        Coercion happens here rather than at the coordinator: the coordinator no
        longer decodes the prompt, and clients are many against its one serial
        loop, so this is both the only place that still sees the object and the
        cheaper place to normalize it.
        """
        if isinstance(prompt, torch.Tensor):
            prompt = prompt.tolist()
        elif not isinstance(prompt, (str, list)):
            raise TypeError(f"unsupported prompt type {type(prompt).__name__}")
        return msgpack.packb(prompt, use_bin_type=True)

    def _make_kv_handoff_request(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        kv_meta: dict,
        src_block_ids: List[int],
    ) -> tuple[int, list]:
        """Allocate an ID and build a decode request carrying remote KV metadata.

        Framed as [metadata, prompt, src_block_ids].

        Nothing whose size follows the sequence length belongs in the metadata
        frame, since that frame is the only one the coordinator decodes.
        ``src_block_ids`` names one block per block_size_tokens of prompt, so it
        grows with the prompt and travels as its own body. ``kv_meta`` stays in
        the metadata: it is the peer's NIXL agent/layout export, bounded by TP
        size and num_speculative_tokens, not by prompt length.
        """
        request_id = self.next_request_id
        self.next_request_id += 1
        frames = [
            msgpack.packb(
                [
                    Headers.SUBMIT_REQUEST_WITH_KV.value,
                    request_id,
                    sampling_params.serialize(),
                    kv_meta,
                ],
                use_bin_type=True,
            ),
            self._pack_prompt(prompt),
            msgpack.packb(list(src_block_ids), use_bin_type=True),
        ]
        return request_id, frames

    def add_request_with_kv_handoff(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        kv_meta: dict,
        src_block_ids: List[int],
    ) -> asyncio.Future:
        """Submit a request with remote KV metadata.

        The decode engine allocates local blocks, pulls the KV from the
        prefill peer described by ``kv_meta``, then begins generation.

        Args:
            prompt: A string or list of token IDs.
            sampling_params: Sampling parameters for the decode request.
            kv_meta: Metadata identifying the remote KV buffers.
            src_block_ids: Remote block IDs containing the request's KV state.

        Returns:
            asyncio.Future: A future that resolves to the completed request.
        """
        request_id, frames = self._make_kv_handoff_request(
            prompt, sampling_params, kv_meta, src_block_ids
        )
        return self._submit_request(frames, request_id)

    def add_request_with_kv_handoff_streaming(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        kv_meta: dict,
        src_block_ids: List[int],
    ) -> AsyncStream[dict]:
        """Submit a streaming request with remote KV metadata.

        Returns the same per-step partial/final iterator as
        :meth:`add_request_streaming`.

        Args:
            prompt: A string or list of token IDs.
            sampling_params: Sampling parameters for the decode request.
            kv_meta: Metadata identifying the remote KV buffers.
            src_block_ids: Remote block IDs containing the request's KV state.

        Returns:
            AsyncStream[dict]: Per-step partial and final reply frames.
        """
        sampling_params.streaming = True
        request_id, frames = self._make_kv_handoff_request(
            prompt, sampling_params, kv_meta, src_block_ids
        )
        return self._submit_stream(frames, request_id)

    def release_handoff(self, request_id: int) -> None:
        """Tell the coordinator to release the KV blocks pinned for `request_id`.

        Sends a two-field RELEASE_KV message without a coordinator instance ID
        and does not wait for an acknowledgement. The coordinator targets the
        registered source, or broadcasts if ownership is unknown; engines
        without that request_id ignore the message.
        """
        payload = [Headers.RELEASE_KV.value, int(request_id)]
        self.socket.send(msgpack.packb(payload, use_bin_type=True))
        self._wake_receiver()

    def abort_request(self, request_id: int) -> None:
        """Cancel an in-flight request, ending its stream with InferenceRequestAborted."""

        self._send_abort(request_id)

    def abort_request_and_wait(self, request_id: int) -> asyncio.Future:
        """Cancel a request and return its source-safety acknowledgement."""

        request_id = int(request_id)
        if not 0 <= request_id < self.next_request_id:
            raise ValueError(f"Unknown request ID: {request_id}")
        existing = self.abort_futures.get(request_id)
        if existing is not None:
            return existing
        abort_future = self._new_abort_future(request_id)
        if request_id not in self._pending_source_requests:
            abort_future.set_result(True)
        else:
            self._send_abort(request_id)
        return abort_future

    def _mark_source_safe(self, request_id: int) -> None:
        """Resolve cancellation even when normal completion wins the race."""
        self._pending_source_requests.discard(request_id)
        future = self.abort_futures.get(request_id)
        if future is not None and not future.done():
            future.set_result(True)

    def _send_abort(self, request_id: int) -> None:
        request_id = int(request_id)
        if (
            request_id not in self._pending_source_requests
            or request_id in self.aborted_request_ids
        ):
            return
        stream = self.streams.pop(request_id, None)
        future = self.completion_futures.pop(request_id, None)
        if stream is not None:
            stream.finish(exception=InferenceRequestAborted("Inference request cancelled"))
        if future is not None and not future.done():
            future.cancel()
        self.request_submission_times.pop(request_id, None)
        payload = [Headers.ABORT_REQUEST.value, request_id]
        self.socket.send(msgpack.packb(payload, use_bin_type=True))
        self._wake_receiver()
        # Mark only a sent abort, so a failed send can be retried.
        self.aborted_request_ids.add(request_id)

    def _new_abort_future(self, request_id: int) -> asyncio.Future:
        """Create a future for the request's source-safety acknowledgement."""

        future = asyncio.get_running_loop().create_future()
        self.abort_futures[request_id] = future
        future.add_done_callback(functools.partial(self._discard_abort_future, request_id))
        return future

    def _discard_abort_future(self, request_id: int, future: asyncio.Future) -> None:
        """Remove a completed acknowledgement without discarding a newer waiter."""

        if self.abort_futures.get(request_id) is future:
            self.abort_futures.pop(request_id)

    def add_request_streaming(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        *,
        multi_modal_data=None,
        offload_params: Optional[dict] = None,
    ) -> AsyncStream[dict]:
        """Submit a streaming inference request.

        Used by Dynamo directly and by the OpenAI-compatible HTTP frontend.

        Returns an async iterator that yields incremental output dictionaries:

        - ``{"partial": {"request_id": int, "new_tokens": list[int]}}`` whenever
          the request's streaming interval is reached, in order.
        - ``{"final": <full reply dict or DynamicInferenceRequest>}`` exactly once
          at the end. The iterator then stops.

        ``sampling_params.streaming`` is forced to True before submission so the
        engine knows to emit ENGINE_REPLY_PARTIAL frames for this request.

        Args:
            prompt: A string or list of token IDs.
            sampling_params: Sampling parameters. ``streaming`` is set to True
                in-place.
            multi_modal_data: Optional vLLM-style modality dictionary.

                Images:
                    ``"image"`` accepts raw image bytes, a list of raw image
                    bytes, or a preprocessed image tensor dictionary.
                Video:
                    ``"video"`` accepts raw video bytes, a list of raw video
                    bytes, or a preprocessed video tensor dictionary.
                Audio:
                    Audio does not yet have any supported data preprocessing
                    or modeling formats.
            offload_params: Opaque JSON/msgpack-compatible metadata forwarded
                to the engine's payload stager.

        Returns:
            AsyncStream[dict]: Per-step partial and final reply frames.
        """
        sampling_params.streaming = True
        request_id = self.next_request_id
        self.next_request_id += 1
        frames = self._pack_submit_frames(
            request_id, prompt, sampling_params, multi_modal_data, offload_params=offload_params
        )
        return self._submit_stream(frames, request_id)

    def _submit_request(self, frames: list, request_id: int) -> asyncio.Future:
        """Send a prepared request and register its completion future."""
        self._pending_source_requests.add(request_id)
        try:
            self.socket.send_multipart(frames)
        except Exception:  # pylint: disable=broad-except
            self._pending_source_requests.discard(request_id)
            raise
        self._wake_receiver()
        assert request_id not in self.completion_futures
        future = asyncio.get_running_loop().create_future()
        self.completion_futures[request_id] = future
        self.request_submission_times[request_id] = time.perf_counter()
        return future

    def _submit_stream(self, frames: list, request_id: int) -> AsyncStream[dict]:
        """Send a prepared streaming request and register its response stream."""
        self._pending_source_requests.add(request_id)
        try:
            self.socket.send_multipart(frames)
        except Exception:  # pylint: disable=broad-except
            self._pending_source_requests.discard(request_id)
            raise
        self._wake_receiver()
        stream = AsyncStream(
            request_id, functools.partial(self.abort_request, request_id), loop=self._loop
        )
        self.streams[request_id] = stream
        self.request_submission_times[request_id] = time.perf_counter()
        return stream

    @trace_async_exceptions
    async def _recv_task(self):
        """
        Listens for completed inference requests from the coordinator.

        This coroutine runs in an infinite loop, receiving from the socket until
        it is empty and then waiting until it is readable again.
        When a request reply is received, it unpacks the message, finds the
        corresponding Future using the request ID, and sets the result.
        Other control packets are handled appropriately.

        This method is started as a background task by the `start()` method.
        """
        # ZMQ_FD is edge-triggered and shared with send and recv: it signals that the socket's
        # state may have changed, not that a message is waiting. So drain the socket, confirm
        # it is empty through ZMQ_EVENTS (which also re-arms the FD), and only then wait.
        # A send can consume the edge of a message that arrived meanwhile, so every send
        # sets the wakeup event as well (_wake_receiver).
        loop = asyncio.get_running_loop()
        fd = self.socket.getsockopt(zmq.FD)
        self._recv_wakeup = asyncio.Event()
        loop.add_reader(fd, self._recv_wakeup.set)
        self._reader = (loop, fd)
        try:
            await self._recv_loop()
        finally:
            self._remove_reader()

    def _remove_reader(self) -> None:
        """Unregister once, even if stop() closes the socket before the listener unwinds."""
        if self._reader is not None:
            loop, fd = self._reader
            self._reader = None
            loop.remove_reader(fd)

    async def _recv_loop(self):
        """Receive and handle messages until the task is cancelled (see _recv_task)."""
        while True:
            try:
                # frames[0] is metadata; a reply body, when present, follows it.
                frames = self.socket.recv_multipart(flags=zmq.NOBLOCK)
                data = msgpack.unpackb(frames[0], raw=False)
                header = Headers(data[0])
                if header == Headers.ENGINE_REPLY:
                    request_id = data[1]
                    self._mark_source_safe(request_id)
                    if request_id in self.aborted_request_ids:
                        self.aborted_request_ids.discard(request_id)
                        continue
                    reply = msgpack.unpackb(frames[1], raw=False)
                    submitted = self.request_submission_times.pop(request_id, None)
                    if submitted is not None:
                        reply['latency'] = time.perf_counter() - submitted
                    # Streaming path: deliver final reply + sentinel and stop.
                    if request_id in self.streams:
                        stream = self.streams.pop(request_id)
                        completed_request = (
                            DynamicInferenceRequest.deserialize(reply)
                            if self.deserialize
                            else reply
                        )
                        stream.put({"final": completed_request})
                        stream.finish()
                        continue
                    completion_future = self.completion_futures.pop(request_id, None)
                    if completion_future is None:
                        logging.warning(
                            "Client: ignoring late ENGINE_REPLY for request %d", request_id
                        )
                        continue
                    if completion_future.done():
                        logging.warning(f"Client: The future for {request_id} has been cancelled!")
                        continue
                    completed_request = (
                        DynamicInferenceRequest.deserialize(reply) if self.deserialize else reply
                    )
                    completion_future.set_result(completed_request)
                elif header == Headers.ENGINE_REPLY_PARTIAL:
                    request_id = data[1]
                    stream = self.streams.get(request_id)
                    if stream is not None:
                        stream.put({"partial": msgpack.unpackb(frames[1], raw=False)})
                elif header == Headers.REQUEST_ERROR:
                    request_id, reason, source_safe = data[1:]
                    self.request_submission_times.pop(request_id, None)
                    error = InferenceRequestError(str(reason), source_safe=bool(source_safe))
                    if source_safe:
                        self._mark_source_safe(request_id)
                        self.aborted_request_ids.discard(request_id)
                    stream = self.streams.pop(request_id, None)
                    if stream is not None:
                        stream.finish(exception=error)
                    else:
                        future = self.completion_futures.pop(request_id, None)
                        if future is not None and not future.done():
                            future.set_exception(error)
                    if not source_safe:
                        self._send_abort(request_id)
                elif header == Headers.REQUEST_ABORTED:
                    request_id, source_safe = int(data[1]), bool(data[2])
                    if source_safe:
                        self._mark_source_safe(request_id)
                        self.aborted_request_ids.discard(request_id)
            except zmq.Again:
                self._recv_wakeup.clear()
                if not self.socket.getsockopt(zmq.EVENTS) & zmq.POLLIN:
                    await self._recv_wakeup.wait()
                continue
            except KeyboardInterrupt:
                break

    def _wake_receiver(self) -> None:
        """Make the receiver re-check the socket after a send (see _recv_task)."""
        if self._recv_wakeup is not None:
            self._recv_wakeup.set()

    def _connect_with_inference_coordinator(self, timeout_seconds: Optional[float] = None):
        """
        Performs the initial handshake with the inference coordinator.

        Sends a CONNECT signal and waits for a CONNECT_ACK reply to ensure the
        connection is established and acknowledged by the coordinator.
        """
        payload = [Headers.CONNECT.value]
        self.socket.send(msgpack.packb(payload, use_bin_type=True))
        if timeout_seconds is not None and not self.socket.poll(
            timeout=max(0, int(timeout_seconds * 1000))
        ):
            raise TimeoutError("Timed out connecting to the Megatron inference coordinator")
        reply = msgpack.unpackb(self.socket.recv_multipart()[0], raw=False)
        assert Headers(reply[0]) == Headers.CONNECT_ACK
        self.coordinator_instance_id = str(reply[1]) if len(reply) > 1 else None

    def start(
        self,
        loop: Optional[asyncio.AbstractEventLoop] = None,
        connect_timeout_seconds: Optional[float] = None,
    ):
        """
        Connects to the coordinator and starts the background listener task.

        This must be called before submitting any requests. It handles
        the initial handshake and spawns the `listen_for_completed_requests`
        coroutine.
        """
        logging.info("Client: Connecting to InferenceCoordinator...")
        self._loop = get_asyncio_loop(loop)
        self._connect_with_inference_coordinator(connect_timeout_seconds)
        self.listener_task = self._loop.create_task(self._recv_task())

    def _send_signal_to_engines(self, signal, *args):
        """
        Sends a generic control signal to the inference coordinator.

        Args:
            signal: The signal to send, typically a value from the `Headers` enum.
            *args: Optional extra values to include in the payload.
        """
        payload = [signal.value, *args]
        payload_serialized = msgpack.packb(payload, use_bin_type=True)
        self.socket.send(payload_serialized)
        self._wake_receiver()

    def pause_engines(self):
        """Sends PAUSE to all engines via coordinator.

        The coordinator broadcasts PAUSE. Each engine reaches EP consensus,
        then synchronizes via a world-wide barrier before transitioning to
        PAUSED. Callers should await engine.paused for confirmation.
        """
        self._send_signal_to_engines(Headers.PAUSE)

    def unpause_engines(self) -> None:
        """Sends UNPAUSE to all engines. No synchronization needed."""
        self._send_signal_to_engines(Headers.UNPAUSE)

    def start_cuda_profiler(self) -> None:
        """Sends START_CUDA_PROFILER to all engines via coordinator.

        Each engine calls ``torch.cuda.profiler.start()`` (cudaProfilerStart) on
        its next loop iteration, so an outer ``nsys profile --capture-range=
        cudaProfilerApi`` begins recording. No synchronization needed.
        """
        self._send_signal_to_engines(Headers.START_CUDA_PROFILER)

    def stop_cuda_profiler(self) -> None:
        """Sends STOP_CUDA_PROFILER to all engines (cudaProfilerStop)."""
        self._send_signal_to_engines(Headers.STOP_CUDA_PROFILER)

    def set_generation_epoch(self, generation_epoch: int):
        """Sends a signal to stamp all in-flight requests with the given generation epoch.

        Args:
            generation_epoch: The current generation epoch number.
        """
        self._send_signal_to_engines(Headers.SET_GENERATION_EPOCH, generation_epoch)

    def suspend_engines(self):
        """Sends SUSPEND to all engines via coordinator. Requires PAUSED.

        Callers should await engine.suspended for confirmation.
        """
        self._send_signal_to_engines(Headers.SUSPEND)

    def resume_engines(self):
        """Sends RESUME to all engines via coordinator. Requires SUSPENDED.

        Callers should await engine.paused (or engine.running after UNPAUSE) for confirmation.
        """
        self._send_signal_to_engines(Headers.RESUME)

    def stop_engines(self):
        """Sends STOP to all engines via coordinator. Requires PAUSED or SUSPENDED.

        Callers should await engine.stopped for confirmation.
        The engine that spawned the coordinator reaps it during its shutdown.
        """
        self._send_signal_to_engines(Headers.STOP)

    def stop(self):
        """
        Stops the client and cleans up all resources.

        This method cancels the background listener task, closes the ZMQ socket,
        and terminates the ZMQ context. It should be called when the client is
        no longer needed to ensure a graceful shutdown.
        """
        if self.listener_task is not None and not self.listener_task.done():
            self.listener_task.cancel()
        # The FD may be reused as soon as the socket closes.
        self._remove_reader()
        # Wake up any listeners.
        for future in self.completion_futures.values():
            if not future.done():
                future.cancel()
        self.completion_futures.clear()
        # Terminate any open streaming iterators.
        for stream in self.streams.values():
            stream.finish()
        self.streams.clear()
        for future in self.abort_futures.values():
            if not future.done():
                future.cancel()
        self.abort_futures.clear()
        self.aborted_request_ids.clear()
        self.socket.close(linger=0)
        self.context.term()
