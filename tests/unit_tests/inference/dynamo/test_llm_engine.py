# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import msgpack
import pytest
import zmq
import zmq.asyncio

pytest.importorskip("dynamo")

from dynamo.common.backend.health_check import is_probe
from dynamo.llm import KvEventPublisher
from dynamo.llm.exceptions import EngineShutdown, StreamIncomplete

from megatron.core.inference.async_stream import AsyncStream
from megatron.core.inference.config import PrefixCachingCoordinatorPolicy
from megatron.core.inference.data_parallel_inference_coordinator.handlers import HANDLERS
from megatron.core.inference.disaggregation.handoff_ownership import (
    HandoffClaimStatus,
    HandoffOwnership,
)
from megatron.core.inference.engine_endpoint import InferenceEngineEndpoint
from megatron.core.inference.headers import Headers
from megatron.core.inference.inference_client import InferenceRequestAborted, InferenceRequestError
from megatron.core.inference.sampling_params import SamplingParams
from megatron.inference.integrations.dynamo.args import Config
from megatron.inference.integrations.dynamo.llm_engine import MegatronLLMEngine


def _config(role="aggregated"):
    return Config(
        model="model",
        served_model_name="served",
        namespace="dynamo",
        component="prefill" if role == "prefill" else "backend",
        endpoint="generate",
        discovery_backend="etcd",
        request_plane="nats",
        event_plane="nats",
        role=role,
        nproc_per_node=1,
        coordinator_host=None,
        coordinator_port=None,
        worker_id_file=None,
        megatron_root="/opt/megatron-lm",
        drain_timeout=0.1,
        megatron_argv=["--load", "/checkpoint"],
    )


def _endpoint(address="tcp://127.0.0.1:5555"):
    return InferenceEngineEndpoint.from_dict(
        {
            "coordinator_address": address,
            "capabilities": {
                "context_length": 8192,
                "kv_cache_block_size": 64,
                "total_kv_blocks": 100,
                "max_num_seqs": 32,
                "max_num_batched_tokens": 4096,
                "bos_token_id": 1,
                "enable_prefix_caching": True,
                "logical_data_parallel_size": 1,
                "prefix_caching_coordinator_policy": "first_prefix_block",
            },
        }
    )


def build_sampling_params(request):
    return MegatronLLMEngine(_config()).build_sampling_params(request)


def test_sampling_params_maps_greedy_and_limits():
    params = build_sampling_params(
        {
            "token_ids": [1],
            "sampling_options": {
                "temperature": 0.0,
                "top_p": 0.9,
                "include_stop_str_in_output": True,
            },
            "stop_conditions": {"max_tokens": 7, "min_tokens": 0, "stop": ["END"]},
        }
    )
    assert params.top_k == 1
    assert params.top_p == 0.0
    assert params.num_tokens_to_generate == 7
    assert params.detokenize_stop_sequence
    assert params.stop_words == ["END"]
    assert not build_sampling_params({}).detokenize_stop_sequence
    for seed in (None, 0, 42):
        params = build_sampling_params({"sampling_options": {"seed": seed}})
        assert params.seed == seed
        assert params.serialize()["seed"] == seed
    with pytest.raises(ValueError, match="seed"):
        build_sampling_params({"sampling_options": {"seed": -1}})
    with pytest.raises(ValueError, match="nonzero min_tokens"):
        build_sampling_params({"stop_conditions": {"min_tokens": 2}})

    selected_logprobs = build_sampling_params({"token_ids": [1], "output_options": {"logprobs": 0}})
    assert selected_logprobs.return_log_probs
    assert selected_logprobs.top_n_logprobs == 0
    assert selected_logprobs.skip_prompt_log_probs
    assert not selected_logprobs.detokenize_generations

    with pytest.raises(ValueError, match="selected-token logprobs only"):
        build_sampling_params({"token_ids": [1], "output_options": {"logprobs": 1}})

    with pytest.raises(ValueError, match="does not support prompt_logprobs"):
        build_sampling_params({"token_ids": [1], "output_options": {"prompt_logprobs": 0}})


@pytest.mark.parametrize("ignore_eos", [False, True])
def test_sampling_preserves_all_stop_tokens(ignore_eos):
    params = build_sampling_params(
        {"stop_conditions": {"stop_token_ids": [3, "2", 3], "ignore_eos": ignore_eos}}
    )
    assert params.stop_token_ids == [2, 3]
    assert params.termination_id == (-1 if ignore_eos else None)
    assert build_sampling_params({}).stop_token_ids is None


@pytest.mark.asyncio
async def test_forward_logs_drains_long_progress_and_unterminated_output(caplog):
    engine = MegatronLLMEngine(_config())
    stream = asyncio.StreamReader()
    # Both carriage-return progress and a single undelimited line exceed 64 KiB.
    output = ("progress\r" * 10000 + "x" * 70000 + "done €").encode()
    stream.feed_data(output[:-1])
    with caplog.at_level(logging.INFO):
        task = asyncio.create_task(engine._forward_logs(stream, logging.INFO))
        await asyncio.sleep(0)
        stream.feed_data(output[-1:])
        stream.feed_eof()
        await task
    logged = "".join(record.args[0] for record in caplog.records)
    assert logged == output.decode().replace("\r", "")


@pytest.mark.asyncio
async def test_start_uses_parent_event_socket_and_base_client(tmp_path):
    config = _config()
    config.megatron_root = str(tmp_path)
    engine = MegatronLLMEngine(config, registration_model="/cache/model-metadata")
    stdout = asyncio.StreamReader()
    stderr = asyncio.StreamReader()
    stdout.feed_eof()
    stderr.feed_eof()
    process_exit = asyncio.Event()

    async def wait_for_process():
        await process_exit.wait()
        return 0

    process = SimpleNamespace(stdout=stdout, stderr=stderr, returncode=None, wait=wait_for_process)
    client = SimpleNamespace(start=MagicMock())
    event_receiver = SimpleNamespace(start=MagicMock(return_value="tcp://127.0.0.1:5556"))
    engine._wait_for_readiness = AsyncMock(return_value=_endpoint().to_dict())

    try:
        with (
            patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)),
            patch(
                "megatron.inference.integrations.dynamo.llm_engine.InferenceClient",
                return_value=client,
            ) as client_class,
            patch(
                "megatron.inference.integrations.dynamo.llm_engine.EngineEventReceiver",
                return_value=event_receiver,
            ) as receiver_class,
        ):
            engine_config = await engine.start(worker_id=0)

        client_class.assert_called_once_with(
            "tcp://127.0.0.1:5555",
            deserialize=False,
            block_size_tokens=64,
            prefix_caching_coordinator_policy=PrefixCachingCoordinatorPolicy.FIRST_PREFIX_BLOCK,
        )
        client.start.assert_called_once()
        receiver_class.assert_called_once_with(engine._on_engine_event, "127.0.0.1", bind_port=None)
        event_receiver.start.assert_called_once()
        assert engine_config.model == "/cache/model-metadata"
        assert engine_config.served_model_name == "served"
        assert engine_config.llm.context_length == 8192
        assert engine_config.llm.kv_cache_block_size == 64
        assert engine_config.llm.total_kv_blocks == 100
    finally:
        if engine._process_monitor is not None:
            engine._process_monitor.cancel()
            await asyncio.gather(engine._process_monitor, return_exceptions=True)
        await asyncio.gather(*engine._log_tasks)


@pytest.mark.asyncio
async def test_external_start_waits_without_launching_subprocess(tmp_path):
    config = _config()
    config.engine_launch_mode = "external"
    config.parent_event_host = "node-0"
    config.parent_event_port = 5556
    config.nproc_per_node = None
    config.megatron_root = str(tmp_path / "not-mounted-in-parent")
    engine = MegatronLLMEngine(config)
    client = SimpleNamespace(start=MagicMock())
    event_receiver = SimpleNamespace(start=MagicMock(return_value="tcp://node-0:5556"))
    engine._wait_for_readiness = AsyncMock(return_value=_endpoint().to_dict())
    create_subprocess = AsyncMock()

    with (
        patch("asyncio.create_subprocess_exec", create_subprocess),
        patch(
            "megatron.inference.integrations.dynamo.llm_engine.InferenceClient", return_value=client
        ),
        patch(
            "megatron.inference.integrations.dynamo.llm_engine.EngineEventReceiver",
            return_value=event_receiver,
        ) as receiver_class,
    ):
        await engine.start(worker_id=0)

    receiver_class.assert_called_once_with(engine._on_engine_event, "node-0", bind_port=5556)
    create_subprocess.assert_not_awaited()
    assert engine._process is None
    assert engine._process_monitor is None
    assert not engine._log_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["readiness", "launch_cancelled"])
async def test_start_cleans_up_after_failure(tmp_path, failure):
    config = _config()
    config.megatron_root = str(tmp_path)
    engine = MegatronLLMEngine(config)
    stdout = asyncio.StreamReader()
    stderr = asyncio.StreamReader()
    stdout.feed_eof()
    stderr.feed_eof()
    process = SimpleNamespace(stdout=stdout, stderr=stderr, returncode=None)
    event_receiver = SimpleNamespace(start=MagicMock(return_value="tcp://127.0.0.1:5556"))
    engine._wait_for_readiness = AsyncMock(side_effect=TimeoutError("not ready"))
    engine.cleanup = AsyncMock()
    launch = AsyncMock(
        return_value=process,
        side_effect=asyncio.CancelledError if failure == "launch_cancelled" else None,
    )
    expected_error = asyncio.CancelledError if failure == "launch_cancelled" else TimeoutError

    with (
        patch("asyncio.create_subprocess_exec", launch),
        patch(
            "megatron.inference.integrations.dynamo.llm_engine.EngineEventReceiver",
            return_value=event_receiver,
        ),
        pytest.raises(expected_error),
    ):
        await engine.start(worker_id=0)

    engine.cleanup.assert_awaited_once_with()
    await asyncio.gather(*engine._log_tasks)


class _Context:
    def __init__(self, request_id="dynamo-request"):
        self.request_id = request_id

    def id(self):
        return self.request_id


def _stream(*items, request_id=1):
    stream = AsyncStream(request_id, MagicMock())
    for item in items:
        stream.put(item)
    stream.finish()
    return stream


@pytest.mark.asyncio
@pytest.mark.parametrize("responsive", [True, False])
async def test_decode_health_probe_checks_engine_without_handoff(responsive):
    engine = MegatronLLMEngine(_config("decode"))
    engine.config.engine_launch_mode = "external"
    engine.client = SimpleNamespace(
        add_request_streaming=MagicMock(side_effect=AssertionError),
        add_request_with_kv_handoff_streaming=MagicMock(side_effect=AssertionError),
    )
    request = {
        "token_ids": [1],
        "_HEALTH_CHECK": True,
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 1},
    }

    # A heartbeat from before the probe is not sufficient.
    engine._on_engine_event("progress", {})
    with patch("megatron.inference.integrations.dynamo.llm_engine._HEALTH_CHECK_TIMEOUT", 0.15):
        generation = engine.generate(request, _Context())
        probe = asyncio.create_task(anext(generation))
        await asyncio.sleep(0)
        if responsive:
            engine._on_engine_event("progress", {})
            assert (await probe)["finish_reason"] == "stop"
        else:
            with pytest.raises(TimeoutError):
                await probe
        await generation.aclose()
    engine.client.add_request_streaming.assert_not_called()
    engine.client.add_request_with_kv_handoff_streaming.assert_not_called()


@pytest.mark.asyncio
async def test_generate_applies_configured_streaming_interval():
    stream = _stream({"final": {"generated_tokens": [9]}})
    engine = MegatronLLMEngine(replace(_config(), streaming_interval=32))
    engine.client = SimpleNamespace(add_request_streaming=MagicMock(return_value=stream))
    request = {"token_ids": [1], "sampling_options": {}, "stop_conditions": {"max_tokens": 1}}

    [chunk async for chunk in engine.generate(request, _Context())]

    assert engine.client.add_request_streaming.call_args.args[1].streaming_interval == 32


@pytest.mark.asyncio
async def test_prefill_release_uses_registered_engine_endpoint():
    stream = _stream(
        {"final": {"request_id": 36, "disaggregated_params": {"block_ids": [4, 5]}}}, request_id=36
    )
    engine = MegatronLLMEngine(_config("prefill"))
    engine._engine_endpoint = _endpoint("tcp://prefill:5000")
    engine.client = SimpleNamespace(
        add_request_streaming=MagicMock(return_value=stream),
        coordinator_instance_id="prefill-instance",
    )
    request = {"token_ids": [1], "sampling_options": {}, "stop_conditions": {"max_tokens": 1}}

    chunks = [chunk async for chunk in engine.generate(request, _Context())]

    assert chunks[-1]["finish_reason"] == "length"
    assert chunks[-1]["disaggregated_params"]["release"] == {
        "coordinator_addr": "tcp://prefill:5000",
        "coordinator_instance_id": "prefill-instance",
        "request_id": 36,
    }


@pytest.mark.asyncio
async def test_decode_uses_streaming_kv_handoff():
    handoff = MagicMock(return_value=_stream({"final": {"generated_tokens": [9]}}))
    engine = MegatronLLMEngine(_config("decode"))
    engine._claim_remote_handoff = AsyncMock()
    engine._release_completed_handoff = AsyncMock()
    engine.client = SimpleNamespace(add_request_with_kv_handoff_streaming=handoff)
    request = {"token_ids": [1], "sampling_options": {}, "stop_conditions": {"max_tokens": 1}}
    prefill = {"disaggregated_params": {"kv_meta": {"peer": "prefill"}, "block_ids": [4, 5]}}

    with patch(
        "megatron.inference.integrations.dynamo.llm_engine.require_prefill_result",
        return_value=prefill,
    ):
        chunks = [chunk async for chunk in engine.generate(request, _Context())]

    assert chunks[-1]["token_ids"] == [9]
    assert chunks[-1]["finish_reason"] == "length"
    assert handoff.call_args.args[2:] == ({"peer": "prefill"}, [4, 5])


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["expired", "swept", "claimed"])
async def test_decode_claim_expiry_is_retryable_without_read_or_release(monkeypatch, state):
    ownership = HandoffOwnership(offer_timeout=1)
    ownership.offer(7, b"prefill", require_claim=True)
    if state == "claimed":
        assert ownership.claim(7, "other") is HandoffClaimStatus.ACCEPTED
    ownership._handoffs[7].expires_at = 0.0
    if state == "swept":
        ownership.release(7)
    context = zmq.asyncio.Context()
    router = context.socket(zmq.ROUTER)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    coord = SimpleNamespace(
        instance_id="source",
        known_clients=set(),
        router_socket=router,
        _send_to_client=router.send_multipart,
        handoff_ownership=ownership,
    )

    async def serve():
        while True:
            identity, payload = await router.recv_multipart()
            metadata = msgpack.unpackb(payload, raw=False)
            HANDLERS[Headers(metadata[0])](coord, identity, metadata, [])

    server = asyncio.create_task(serve())
    engine = MegatronLLMEngine(_config("decode"))
    engine.client = MagicMock()
    engine._release_completed_handoff = AsyncMock()
    prefill = {
        "disaggregated_params": {
            "release": {
                "coordinator_addr": f"tcp://127.0.0.1:{port}",
                "coordinator_instance_id": "source",
                "request_id": 7,
            }
        }
    }
    monkeypatch.setattr(
        "megatron.inference.integrations.dynamo.llm_engine.require_prefill_result",
        lambda *_: prefill,
    )
    try:
        with pytest.raises(RuntimeError if state == "claimed" else StreamIncomplete):
            _ = [chunk async for chunk in engine.generate({"token_ids": [1]}, _Context())]
        engine.client.add_request_with_kv_handoff_streaming.assert_not_called()
        await engine.drain()
        engine._release_completed_handoff.assert_not_awaited()
    finally:
        await engine.cleanup()
        server.cancel()
        await asyncio.gather(server, return_exceptions=True)
        router.close(linger=0)
        context.term()


@pytest.mark.asyncio
async def test_streaming_generation_forwards_selected_log_probs():
    stream = _stream(
        {"partial": {"new_tokens": [7], "new_log_probs": [-0.7]}},
        {
            "final": {
                "generated_tokens": ["tensor", [7, 8]],
                "generated_log_probs": ["tensor", [-0.7, -0.8]],
            }
        },
    )
    engine = MegatronLLMEngine(_config())
    engine.client = SimpleNamespace(add_request_streaming=MagicMock(return_value=stream))
    request = {
        "token_ids": [1],
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 2},
        "output_options": {"logprobs": 0},
    }

    chunks = [chunk async for chunk in engine.generate(request, _Context())]

    assert [
        {key: value for key, value in chunk.items() if key != "log_probs"} for chunk in chunks
    ] == [
        {"token_ids": [7], "index": 0},
        {
            "token_ids": [8],
            "index": 0,
            "finish_reason": "length",
            "completion_usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        },
    ]
    assert [chunk["log_probs"][0] for chunk in chunks] == pytest.approx([-0.7, -0.8])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_conditions,final_extra,expected",
    [
        # Cut off by the context window: no max_tokens, the engine records "length".
        ({}, {"finish_reason": "length"}, "length"),
        # EOS sampled exactly at max_tokens: the engine records "stop".
        ({"max_tokens": 2}, {"finish_reason": "stop"}, "stop"),
        # No recorded reason: fall back to the max_tokens comparison.
        ({}, {}, "stop"),
        ({"max_tokens": 2}, {}, "length"),
    ],
)
async def test_final_chunk_reports_engine_finish_reason(stop_conditions, final_extra, expected):
    stream = _stream({"final": {"generated_tokens": [7, 8], **final_extra}})
    engine = MegatronLLMEngine(_config())
    engine.client = SimpleNamespace(add_request_streaming=MagicMock(return_value=stream))
    request = {"token_ids": [1], "sampling_options": {}, "stop_conditions": stop_conditions}

    chunks = [chunk async for chunk in engine.generate(request, _Context())]

    assert chunks[-1]["finish_reason"] == expected
    assert chunks[-1]["completion_usage"]["completion_tokens"] == 2


@pytest.mark.asyncio
async def test_streaming_generation_rejects_misaligned_log_probs():
    stream = _stream({"partial": {"new_tokens": [7], "new_log_probs": []}})
    engine = MegatronLLMEngine(_config())
    engine.client = SimpleNamespace(add_request_streaming=MagicMock(return_value=stream))
    request = {
        "token_ids": [1],
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 1},
        "output_options": {"logprobs": 0},
    }

    with pytest.raises(RuntimeError, match="0 selected log probabilities for 1"):
        _ = [chunk async for chunk in engine.generate(request, _Context())]


@pytest.mark.asyncio
async def test_abort_uses_megatron_request_id_recorded_for_context():
    engine = MegatronLLMEngine(_config())
    engine.client = SimpleNamespace(abort_request_and_wait=AsyncMock(return_value=True))
    engine._request_ids["dynamo-request"] = {77}

    await engine.abort(_Context())

    engine.client.abort_request_and_wait.assert_awaited_once_with(77)
    assert not engine._request_ids


@pytest.mark.asyncio
async def test_abort_reaches_every_attempt_of_a_context():
    # A retried attempt can run beside the first under the same Dynamo context.
    streams = [AsyncStream(request_id, MagicMock()) for request_id in (5, 6)]
    engine = MegatronLLMEngine(_config())
    engine.client = SimpleNamespace(
        add_request_streaming=MagicMock(side_effect=streams),
        abort_request_and_wait=AsyncMock(return_value=True),
    )
    attempts = [engine.generate({"token_ids": [1]}, _Context()) for _ in streams]
    consumers = [asyncio.create_task(anext(attempt)) for attempt in attempts]
    await asyncio.sleep(0)
    assert engine._request_ids == {"dynamo-request": {5, 6}}

    await engine.abort(_Context())

    assert sorted(
        call.args[0] for call in engine.client.abort_request_and_wait.await_args_list
    ) == [5, 6]
    assert not engine._request_ids
    for stream, consumer in zip(streams, consumers):
        stream.finish(exception=InferenceRequestAborted("cancelled"))
        assert (await consumer)["finish_reason"] == "cancelled"


@pytest.mark.asyncio
async def test_retried_prefill_sharing_a_context_delivers_its_handoff():
    streams = [AsyncStream(request_id, MagicMock()) for request_id in (36, 37)]
    engine = MegatronLLMEngine(_config("prefill"))
    engine._engine_endpoint = _endpoint()
    engine.client = SimpleNamespace(
        add_request_streaming=MagicMock(side_effect=streams),
        release_handoff=MagicMock(),
        coordinator_instance_id="instance",
    )
    first = engine.generate({"token_ids": [1]}, _Context())
    retry = engine.generate({"token_ids": [1]}, _Context())
    first_reply = asyncio.create_task(anext(first))
    await asyncio.sleep(0)
    retry_reply = asyncio.create_task(anext(retry))
    await asyncio.sleep(0)

    # The first attempt's consumer is gone; its result arrives first.
    first_reply.cancel()
    streams[0].put({"final": {"status": "COMPLETED", "disaggregated_params": {"request_id": 900}}})
    streams[0].finish()
    with pytest.raises(asyncio.CancelledError):
        await first_reply
    streams[1].put({"final": {"status": "COMPLETED", "disaggregated_params": {"request_id": 901}}})
    streams[1].finish()

    chunk = await retry_reply
    assert chunk["disaggregated_params"]["release"]["request_id"] == 901
    await asyncio.gather(*engine._cleanup_tasks)
    engine.client.release_handoff.assert_called_once_with(900)
    assert not engine._request_waiters


@pytest.mark.asyncio
async def test_duplicate_decode_delivery_keeps_the_claimed_attempt():
    # Duplicate delivery of one handoff to one adapter: the first claim is accepted and the
    # duplicate's is rejected while the first is still in flight.
    claims = [asyncio.get_running_loop().create_future() for _ in range(2)]
    stream = AsyncStream(1, MagicMock())
    engine = MegatronLLMEngine(_config("decode"))
    pending = iter(claims)

    async def claim(_release):
        await next(pending)

    engine._claim_remote_handoff = claim
    engine._release_completed_handoff = AsyncMock()
    engine.client = SimpleNamespace(
        add_request_with_kv_handoff_streaming=MagicMock(return_value=stream)
    )
    with patch(
        "megatron.inference.integrations.dynamo.llm_engine.require_prefill_result", return_value={}
    ):
        original = engine.generate({"token_ids": [1]}, _Context())
        duplicate = engine.generate({"token_ids": [1]}, _Context())
        original_chunk = asyncio.create_task(anext(original))
        await asyncio.sleep(0)
        duplicate_chunk = asyncio.create_task(anext(duplicate))
        await asyncio.sleep(0)
        claims[0].set_result(None)
        claims[1].set_exception(RuntimeError("Unexpected or rejected handoff acknowledgement"))
        with pytest.raises(RuntimeError, match="rejected"):
            await duplicate_chunk
        stream.put({"final": {"status": "COMPLETED", "generated_tokens": [7]}})
        stream.finish()
        chunk = await original_chunk

    assert chunk["token_ids"] == [7]
    engine.client.add_request_with_kv_handoff_streaming.assert_called_once()
    await asyncio.gather(*engine._cleanup_tasks)
    # Released once, by the attempt that imported, after its output.
    engine._release_completed_handoff.assert_awaited_once_with({})


@pytest.mark.asyncio
async def test_release_reregisters_after_coordinator_replacement(tmp_path):
    context = zmq.asyncio.Context()
    engines = [MegatronLLMEngine(_config("decode")) for _ in range(2)]
    # The replacement binds the same address. A released TCP port can be taken
    # by another process before the rebind; an IPC path cannot.
    address = f"ipc://{tmp_path / 'coordinator'}"
    try:
        for instance_id in ("original", "replacement"):
            router = context.socket(zmq.ROUTER)
            try:
                router.bind(address)
            except zmq.ZMQError:
                # An unclosed socket would block context.term() below forever.
                router.close(linger=0)
                raise
            coordinator = SimpleNamespace(
                instance_id=instance_id,
                known_clients=set(),
                router_socket=router,
                _send_to_client=router.send_multipart,
                _broadcast_to_engines=MagicMock(),
                handoff_ownership=HandoffOwnership(),
            )

            async def serve():
                while True:
                    identity, payload = await router.recv_multipart()
                    metadata = msgpack.unpackb(payload, raw=False)
                    HANDLERS[Headers(metadata[0])](coordinator, identity, metadata, [])

            server = asyncio.create_task(serve())
            try:
                for engine in engines:
                    await engine._release_remote_handoff(address, 7, instance_id)
                    channel = engine._handoff_channels[address]
                    # Later requests reuse the registered channel.
                    await engine._release_remote_handoff(address, 8, instance_id)
                    assert engine._handoff_channels[address] is channel
                assert coordinator._broadcast_to_engines.call_count == 4
                assert len(coordinator.known_clients) == 2
                if instance_id == "replacement":
                    # Request 7 may be reused. An old generation's cleanup must
                    # not touch it, including a restart between CONNECT and RELEASE.
                    await engine._release_remote_handoff(address, 7, "original")
                    ack = (Headers.RELEASE_KV_ACK.value, 7, "original")
                    reply = await engine._handoff_channels[address].request(
                        [Headers.RELEASE_KV.value, 7, "original"], ack
                    )
                    assert reply == list(ack)
                    assert coordinator._broadcast_to_engines.call_count == 4
            finally:
                server.cancel()
                await asyncio.gather(server, return_exceptions=True)
                router.close(linger=0)
    finally:
        for engine in engines:
            channels = list(engine._handoff_channels.values())
            await engine.cleanup()
            assert all(channel.closed and channel.socket.closed for channel in channels)
        context.term()


class _ScriptedSocket:
    """A DEALER stand-in that answers each sent message from a script."""

    def __init__(self, answer):
        self.answer = answer
        self.replies = asyncio.Queue()
        self.setsockopt = MagicMock()
        self.connect = MagicMock()
        self.close = MagicMock()

    async def send(self, frame):
        reply = self.answer(msgpack.unpackb(frame, raw=False))
        if reply is not None:
            self.replies.put_nowait(msgpack.packb(reply))

    async def recv(self):
        return await self.replies.get()


def _connect_ack(instance_id, answer=lambda message: None):
    return lambda message: (
        [Headers.CONNECT_ACK.value, instance_id]
        if message[0] == Headers.CONNECT.value
        else answer(message)
    )


@pytest.mark.asyncio
async def test_concurrent_claims_to_one_source_overlap_and_match_acks_out_of_order():
    context = zmq.asyncio.Context()
    router = context.socket(zmq.ROUTER)
    address = f"tcp://127.0.0.1:{router.bind_to_random_port('tcp://127.0.0.1')}"

    async def serve():
        identity, payload = await router.recv_multipart()
        assert msgpack.unpackb(payload) == [Headers.CONNECT.value]
        await router.send_multipart(
            [identity, msgpack.packb([Headers.CONNECT_ACK.value, "source"])]
        )
        claims = [msgpack.unpackb((await router.recv_multipart())[1]) for _ in range(3)]
        # Every claim is in flight before any ACK: one-at-a-time exchanges
        # would time out here. Reply in reverse and reject only request 2.
        for _, request_id, instance_id, _ in reversed(claims):
            status = HandoffClaimStatus.REJECTED if request_id == 2 else HandoffClaimStatus.ACCEPTED
            ack = [Headers.CLAIM_KV_ACK.value, request_id, instance_id, status.value]
            await router.send_multipart([identity, msgpack.packb(ack)])

    server = asyncio.create_task(serve())
    engine = MegatronLLMEngine(_config("decode"))
    try:
        results = await asyncio.gather(
            *(
                engine._remote_handoff_command(address, request_id, "source", owner="decode")
                for request_id in (1, 2, 3)
            ),
            return_exceptions=True,
        )
        assert results[0] is None and results[2] is None
        assert isinstance(results[1], RuntimeError)
        await server
        # A rejection is an answer, not a transport failure: keep the channel.
        assert list(engine._handoff_channels) == [address]
    finally:
        server.cancel()
        await asyncio.gather(server, return_exceptions=True)
        await engine.cleanup()
        router.close(linger=0)
        context.term()


@pytest.mark.asyncio
async def test_claim_sharing_a_timed_out_handshake_finishes_on_the_retired_channel():
    context = zmq.asyncio.Context()
    router = context.socket(zmq.ROUTER)
    address = f"tcp://127.0.0.1:{router.bind_to_random_port('tcp://127.0.0.1')}"
    engine = MegatronLLMEngine(_config("decode"))
    try:
        with patch("megatron.inference.integrations.dynamo.llm_engine._RELEASE_TIMEOUT", 0.5):
            first = asyncio.create_task(
                engine._remote_handoff_command(address, 1, "source", owner="decode")
            )
            identity, payload = await router.recv_multipart()
            assert msgpack.unpackb(payload) == [Headers.CONNECT.value]
            await asyncio.sleep(0.25)
            # Joins the first claim's handshake with a later deadline.
            second = asyncio.create_task(
                engine._remote_handoff_command(address, 2, "source", owner="decode")
            )
            with pytest.raises(TimeoutError):
                await first
            assert not engine._handoff_channels
            await router.send_multipart(
                [identity, msgpack.packb([Headers.CONNECT_ACK.value, "source"])]
            )
            claim = msgpack.unpackb((await asyncio.wait_for(router.recv_multipart(), 1))[1])
            assert claim[:2] == [Headers.CLAIM_KV.value, 2]
            ack = [Headers.CLAIM_KV_ACK.value, 2, "source", HandoffClaimStatus.ACCEPTED.value]
            await router.send_multipart([identity, msgpack.packb(ack)])
            assert await asyncio.wait_for(second, 1) is None
            assert all(channel.closed for channel in engine._retired_handoff_channels)
    finally:
        await engine.cleanup()
        router.close(linger=0)
        context.term()


@pytest.mark.asyncio
async def test_release_requires_acceptance_and_discards_timed_out_socket():
    engine = MegatronLLMEngine(_config("decode"))
    socket = _ScriptedSocket(_connect_ack("instance"))
    engine._release_context = MagicMock(socket=MagicMock(return_value=socket))
    with patch("megatron.inference.integrations.dynamo.llm_engine._RELEASE_TIMEOUT", 0.05):
        with pytest.raises(TimeoutError):
            await engine._release_remote_handoff("tcp://prefill:5000", 7, "instance")
    assert not engine._handoff_channels
    socket.close.assert_called_once_with(linger=0)
    engine._release_remote_handoff = AsyncMock(side_effect=[TimeoutError, None])
    assert await engine._release_handoff_from_meta_async(
        {
            "coordinator_addr": "tcp://prefill:5000",
            "request_id": 7,
            "coordinator_instance_id": "instance",
        }
    )
    assert engine._release_remote_handoff.await_count == 2
    await engine.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancellation", ["consumer", "abort", "completed_abort"])
async def test_cancelled_prefill_releases_state_after_final_reply(cancellation):
    cancel = MagicMock()
    stream = AsyncStream(36, cancel)
    engine = MegatronLLMEngine(_config("prefill"))
    engine._engine_endpoint = _endpoint()
    engine.client = SimpleNamespace(
        add_request_streaming=MagicMock(return_value=stream), release_handoff=MagicMock()
    )
    generation = engine.generate({"token_ids": [1]}, _Context())
    consumer = asyncio.create_task(anext(generation))
    await asyncio.sleep(0)
    if cancellation == "completed_abort":
        # The shield can already have a result while its consumer has not yet
        # resumed. Cancelling a done future alone does not cancel that consumer.
        next(iter(engine._request_waiters["dynamo-request"])).set_result(
            {"status": "COMPLETED", "disaggregated_params": {"request_id": 900}}
        )
    if cancellation != "consumer":
        await engine.abort(_Context())
    else:
        consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    cancel.assert_not_called()
    engine.client.release_handoff.assert_not_called()
    # Engine request IDs differ from client stream IDs. The late final result
    # carries the identity needed to release both KV blocks and the SSM slot.
    stream.put({"final": {"status": "COMPLETED", "disaggregated_params": {"request_id": 900}}})
    stream.finish()
    await asyncio.wait_for(asyncio.gather(*engine._cleanup_tasks), timeout=1)
    engine.client.release_handoff.assert_called_once_with(900)
    assert not engine._request_waiters
    assert not engine._request_ids
    assert not engine._cleanup_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["aggregated", "prefill", "decode"])
@pytest.mark.parametrize("event_type", ["ERROR_NONTRANSIENT", "ERROR_TRANSIENT"])
async def test_failed_final_reply_propagates_engine_error(role, event_type):
    stream = AsyncStream(1, MagicMock())
    stream.put(
        {
            "final": {
                "status": "FAILED",
                "events": [
                    {
                        "type": event_type,
                        "payload": {
                            "type": "TokenOverflowError",
                            "message": "token budget exceeded",
                        },
                    }
                ],
            }
        }
    )
    stream.finish()
    engine = MegatronLLMEngine(_config(role))
    engine._engine_endpoint = _endpoint()
    engine._claim_remote_handoff = AsyncMock()
    engine._release_completed_handoff = AsyncMock()
    engine.client = SimpleNamespace(
        add_request_streaming=MagicMock(return_value=stream),
        add_request_with_kv_handoff_streaming=MagicMock(return_value=stream),
        release_handoff=MagicMock(),
    )
    with patch(
        "megatron.inference.integrations.dynamo.llm_engine.require_prefill_result", return_value={}
    ):
        with pytest.raises(InferenceRequestError, match="token budget exceeded") as error:
            _ = [chunk async for chunk in engine.generate({"token_ids": [1]}, _Context())]
    assert isinstance(error.value, ValueError) == (event_type == "ERROR_NONTRANSIENT")
    assert error.value.source_safe
    await asyncio.gather(*engine._cleanup_tasks)
    engine.client.release_handoff.assert_not_called()


@pytest.mark.asyncio
async def test_shutdown_rejects_admission_with_retryable_error():
    engine = MegatronLLMEngine(_config())
    engine._shutting_down = True
    with pytest.raises(EngineShutdown):
        _ = [chunk async for chunk in engine.generate({"token_ids": [1]}, _Context())]


@pytest.mark.asyncio
async def test_cancelled_decode_waits_for_source_safe_ack_before_release():
    stream = AsyncStream(1, MagicMock())
    stream.finish(exception=InferenceRequestAborted("cancelled"))
    engine = MegatronLLMEngine(_config("decode"))
    engine._claim_remote_handoff = AsyncMock()
    engine._release_completed_handoff = AsyncMock()
    ack = asyncio.get_running_loop().create_future()
    engine.client = SimpleNamespace(
        add_request_with_kv_handoff_streaming=MagicMock(return_value=stream),
        abort_request_and_wait=MagicMock(return_value=ack),
    )
    with patch(
        "megatron.inference.integrations.dynamo.llm_engine.require_prefill_result", return_value={}
    ):
        chunks = [chunk async for chunk in engine.generate({"token_ids": [1]}, _Context())]
    assert chunks[-1]["finish_reason"] == "cancelled"
    await asyncio.sleep(0)
    engine.client.abort_request_and_wait.assert_called_once_with(1)
    engine._release_completed_handoff.assert_not_awaited()
    ack.set_result(True)
    await asyncio.gather(*engine._cleanup_tasks)
    engine._release_completed_handoff.assert_awaited_once_with({})


@pytest.mark.asyncio
async def test_unexpected_stream_end_is_not_cancellation():
    engine = MegatronLLMEngine(_config())
    engine.client = SimpleNamespace(add_request_streaming=MagicMock(return_value=_stream()))
    with pytest.raises(RuntimeError, match="without a terminal result"):
        _ = [chunk async for chunk in engine.generate({"token_ids": [1]}, _Context())]


@pytest.mark.parametrize("role", ["aggregated", "prefill", "decode"])
def test_kv_startup_buffer_only_keeps_events_for_publishing_roles(role):
    engine = MegatronLLMEngine(_config(role))
    engine._on_engine_event("ready", _endpoint().to_dict())
    engine._on_engine_event("removed", {"block_hashes": [1]})
    assert engine._ready_messages.get_nowait() == _endpoint().to_dict()
    if role == "decode":
        assert engine._kv_queue.empty()
    else:
        publisher = MagicMock(spec=KvEventPublisher)
        engine._set_publisher(publisher)
        publisher.publish_removed.assert_called_once_with(block_hashes=[1])
        assert engine._kv_queue.empty()


def test_kv_clear_removes_advertised_hashes_and_retains_them_on_failure():
    engine = MegatronLLMEngine(_config())
    stored = {"block_hashes": [1, 2], "token_ids": [7, 8], "num_block_tokens": [1, 1]}
    engine._on_engine_event("stored", stored)
    engine._on_engine_event("removed", {"block_hashes": [1]})
    publisher = MagicMock(spec=KvEventPublisher)
    engine._set_publisher(publisher)
    publisher.publish_stored.assert_called_once_with(**stored)
    publisher.publish_removed.assert_called_once_with(block_hashes=[1])
    publisher.publish_removed.side_effect = RuntimeError("publisher unavailable")
    engine._on_engine_event("cleared", {})
    assert engine._published_block_hashes == {2}
    publisher.publish_removed.side_effect = None
    engine._on_engine_event("cleared", {})
    publisher.publish_removed.assert_called_with(block_hashes=[2])
    assert not engine._published_block_hashes
    calls = publisher.publish_removed.call_count
    engine._on_engine_event("cleared", {})
    assert publisher.publish_removed.call_count == calls


@pytest.mark.asyncio
async def test_source_release_failure_does_not_block_or_fail_decode(caplog):
    stream = AsyncStream(1, MagicMock())
    stream.put({"partial": {"new_tokens": [2]}})
    stream.put({"final": {"status": "COMPLETED", "generated_tokens": [2, 3]}})
    stream.finish()
    engine = MegatronLLMEngine(_config("decode"))
    engine._claim_remote_handoff = AsyncMock()
    engine.client = SimpleNamespace(add_request_with_kv_handoff_streaming=lambda *args: stream)
    release_started = asyncio.Event()
    release_failed = asyncio.Event()

    async def release(*args):
        release_started.set()
        await release_failed.wait()
        raise TimeoutError("source unavailable")

    engine._release_remote_handoff = release
    prefill = {
        "disaggregated_params": {
            "release": {
                "coordinator_addr": "tcp://prefill:5000",
                "request_id": 9,
                "coordinator_instance_id": "prefill-instance",
            }
        }
    }
    with patch(
        "megatron.inference.integrations.dynamo.llm_engine.require_prefill_result",
        return_value=prefill,
    ):
        generation = engine.generate({"token_ids": [1]}, _Context())
        assert (await anext(generation))["token_ids"] == [2]
        await asyncio.wait_for(release_started.wait(), timeout=1)
        assert (await asyncio.wait_for(anext(generation), timeout=1))["token_ids"] == [3]
        with pytest.raises(StopAsyncIteration):
            await anext(generation)
    release_failed.set()
    await asyncio.gather(*engine._cleanup_tasks, return_exceptions=True)
    assert "Megatron handoff cleanup failed" in caplog.text


@pytest.mark.asyncio
async def test_unreachable_release_source_does_not_block_other_sources():
    engine = MegatronLLMEngine(_config("decode"))
    connecting = asyncio.Event()

    def stalled_answer(message):
        connecting.set()

    stalled = _ScriptedSocket(stalled_answer)
    healthy = _ScriptedSocket(
        _connect_ack("healthy", lambda message: [Headers.RELEASE_KV_ACK.value, *message[1:]])
    )
    engine._release_context = MagicMock(socket=MagicMock(side_effect=[stalled, healthy]))
    with patch("megatron.inference.integrations.dynamo.llm_engine._RELEASE_TIMEOUT", 0.1):
        pending = asyncio.create_task(
            engine._release_remote_handoff("tcp://stalled:1", 1, "stalled")
        )
        await asyncio.wait_for(connecting.wait(), timeout=1)
        await engine._release_remote_handoff("tcp://healthy:2", 2, "healthy")
        assert not pending.done()
        with pytest.raises(TimeoutError):
            await pending
    stalled.close.assert_called_once_with(linger=0)
    assert list(engine._handoff_channels) == ["tcp://healthy:2"]
    await engine.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("aborted", [False, True], ids=["shutdown", "abort-then-shutdown"])
async def test_shutdown_drains_cancelled_prefill_before_stopping_engine(aborted):
    stream = AsyncStream(1, MagicMock())
    engine = MegatronLLMEngine(_config("prefill"))
    engine._engine_endpoint = _endpoint()
    client = MagicMock(add_request_streaming=MagicMock(return_value=stream))
    engine.client = client
    context = _Context()
    generation = engine.generate({"token_ids": [1]}, context)
    consumer = asyncio.create_task(anext(generation))
    await asyncio.sleep(0)

    async def finish_prefill():
        await asyncio.sleep(0.01)
        stream.put({"final": {"disaggregated_params": {"request_id": 99}}})
        stream.finish()

    completion = asyncio.create_task(finish_prefill())
    if aborted:
        # The abort unregisters the attempt's waiter before its release task exists.
        await engine.abort(context)
    await engine.cleanup()
    await completion
    with pytest.raises(asyncio.CancelledError):
        await consumer
    names = [call[0] for call in client.mock_calls]
    assert names.index("release_handoff") < names.index("stop_engines")
    client.release_handoff.assert_called_once_with(99)
    assert not engine._cleanup_tasks


@pytest.mark.asyncio
async def test_shutdown_drains_aborted_claim_before_stopping_engine():
    # A decode attempt aborted while its claim is in flight, just before shutdown: its
    # unsubmitted handoff is released before the engines stop.
    claimed = asyncio.get_running_loop().create_future()
    engine = MegatronLLMEngine(_config("decode"))
    client = MagicMock()
    engine.client = client

    async def claim(_release):
        await claimed

    async def release_unsubmitted(claim_task, _release):
        await claim_task
        client.release_unsubmitted()

    engine._claim_remote_handoff = claim
    engine._release_unsubmitted_handoff = release_unsubmitted
    context = _Context()
    with patch(
        "megatron.inference.integrations.dynamo.llm_engine.require_prefill_result", return_value={}
    ):
        generation = engine.generate({"token_ids": [1]}, context)
        consumer = asyncio.create_task(anext(generation))
        await asyncio.sleep(0)
        asyncio.get_running_loop().call_later(0.01, claimed.set_result, None)
        await engine.abort(context)
        await engine.cleanup()
    with pytest.raises(asyncio.CancelledError):
        await consumer
    names = [call[0] for call in client.mock_calls]
    assert names.index("release_unsubmitted") < names.index("stop_engines")
    client.add_request_with_kv_handoff_streaming.assert_not_called()
    assert not engine._cleanup_tasks


class _HookedEngine(MegatronLLMEngine):
    """A host's adapter: its own sampling."""

    def build_sampling_params(self, request):
        params = SamplingParams(top_k=5, num_tokens_to_generate=3, return_log_probs=True)
        params.add_attributes({})
        return params


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["aggregated", "prefill"])
async def test_sampling_params_hook_replaces_request_translation(role):
    final = {"generated_tokens": [9], "generated_log_probs": [-0.9]}
    if role == "prefill":
        final = {"request_id": 36, "disaggregated_params": {"block_ids": [4]}}
    engine = _HookedEngine(_config(role))
    engine._engine_endpoint = _endpoint()
    engine.client = SimpleNamespace(
        add_request_streaming=MagicMock(return_value=_stream({"final": final}, request_id=36)),
        coordinator_instance_id="prefill-instance",
    )
    # Translating this request would reject it; the hook replaces that translation.
    request = {"token_ids": [1], "output_options": {"logprobs": 1}}

    chunks = [chunk async for chunk in engine.generate(request, _Context())]

    params = engine.client.add_request_streaming.call_args.args[1]
    assert params.top_k == 5
    if role == "prefill":
        # The handoff stays a prefill-only request, whatever the hook built.
        assert params.do_kv_handoff
        assert params.num_tokens_to_generate == 0
        assert chunks[-1]["disaggregated_params"]["release"]["request_id"] == 36
    else:
        assert params.num_tokens_to_generate == 3


@pytest.mark.asyncio
async def test_health_probe_reaches_the_hook_and_an_override_can_defer_it():
    class _RolloutOnlyEngine(_HookedEngine):
        def build_sampling_params(self, request):
            if is_probe(request):
                return super(_HookedEngine, self).build_sampling_params(request)
            raise AssertionError("only the host's own requests reach its builder")

    engine = _RolloutOnlyEngine(_config())
    engine.client = SimpleNamespace(
        add_request_streaming=MagicMock(return_value=_stream({"final": {"generated_tokens": [9]}}))
    )
    probe = {"token_ids": [1], "_HEALTH_CHECK": True, "stop_conditions": {"max_tokens": 1}}

    chunks = [chunk async for chunk in engine.generate(probe, _Context())]

    # The default translation ran: one greedy token, as the probe asked.
    params = engine.client.add_request_streaming.call_args.args[1]
    assert params.num_tokens_to_generate == 1
    assert chunks[-1]["token_ids"] == [9]


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["aggregated", "decode"])
async def test_final_chunk_carries_policy_epoch_in_engine_data(role):
    # msgpack delivers the engine's (token_index, epoch) tuples as lists.
    final = {"generated_tokens": [7, 8], "policy_epoch": [[0, 3], [4, 4]]}
    stream = _stream({"partial": {"new_tokens": [7]}}, {"final": final})
    engine = MegatronLLMEngine(_config(role))
    engine._claim_remote_handoff = AsyncMock()
    engine._release_completed_handoff = AsyncMock()
    engine.client = SimpleNamespace(
        add_request_streaming=MagicMock(return_value=stream),
        add_request_with_kv_handoff_streaming=MagicMock(return_value=stream),
    )
    with patch(
        "megatron.inference.integrations.dynamo.llm_engine.require_prefill_result",
        return_value={"disaggregated_params": {"kv_meta": {}, "block_ids": [4]}},
    ):
        chunks = [chunk async for chunk in engine.generate({"token_ids": [1, 2, 3]}, _Context())]

    assert "engine_data" not in chunks[0]  # Partial chunks stay token-only.
    engine_data = chunks[-1]["engine_data"]
    assert engine_data == {"policy_epoch": [[0, 3], [4, 4]]}
    # Strict JSON: the frontend forwards engine_data as a JSON object.
    assert json.loads(json.dumps(engine_data)) == engine_data


@pytest.mark.asyncio
async def test_policy_epoch_tuples_become_json_lists():
    final = {"generated_tokens": [7], "policy_epoch": [(0, 3)]}
    engine = MegatronLLMEngine(_config())
    engine.client = SimpleNamespace(
        add_request_streaming=MagicMock(return_value=_stream({"final": final}))
    )

    chunks = [chunk async for chunk in engine.generate({"token_ids": [1]}, _Context())]

    assert chunks[-1]["engine_data"] == {"policy_epoch": [[0, 3]]}


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_epoch", [None, "absent"])
async def test_final_chunk_has_no_engine_data_without_policy_epoch(policy_epoch):
    final = {"generated_tokens": [7]}
    if policy_epoch != "absent":
        final["policy_epoch"] = policy_epoch
    engine = MegatronLLMEngine(_config())
    engine.client = SimpleNamespace(
        add_request_streaming=MagicMock(return_value=_stream({"final": final}))
    )

    chunks = [chunk async for chunk in engine.generate({"token_ids": [1]}, _Context())]

    assert "engine_data" not in chunks[-1]


@pytest.mark.asyncio
async def test_cancelled_generation_has_no_engine_data():
    stream = AsyncStream(1, MagicMock())
    stream.finish(exception=InferenceRequestAborted("cancelled"))
    engine = MegatronLLMEngine(_config())
    engine.client = SimpleNamespace(add_request_streaming=MagicMock(return_value=stream))

    chunks = [chunk async for chunk in engine.generate({"token_ids": [1]}, _Context())]

    assert chunks[-1]["finish_reason"] == "cancelled"
    assert "engine_data" not in chunks[-1]
