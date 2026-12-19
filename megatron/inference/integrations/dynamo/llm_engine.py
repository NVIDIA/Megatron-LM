# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import codecs
import json
import logging
import os
import queue
import signal
import sys
import threading
import uuid
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any, Optional

import msgpack
import zmq
import zmq.asyncio
from dynamo._core import Context
from dynamo.common.backend.disagg import require_prefill_result
from dynamo.common.backend.engine import (
    EngineConfig,
    GenerateChunk,
    GenerateRequest,
    LLMEngine,
    LlmRegistration,
)
from dynamo.common.backend.health_check import build_health_check_payload, is_probe
from dynamo.common.backend.logprobs import parse_logprob_options
from dynamo.common.backend.publisher import KvEventSource, PushSource
from dynamo.common.backend.worker import WorkerConfig
from dynamo.common.constants import DisaggregationMode
from dynamo.common.model_fetch import fetch_model
from dynamo.llm import KvEventPublisher, ModelInput
from dynamo.llm.exceptions import EngineShutdown, StreamIncomplete

from megatron.core.inference.disaggregation.handoff_ownership import HandoffClaimStatus
from megatron.core.inference.engine_endpoint import InferenceEngineEndpoint
from megatron.core.inference.headers import Headers
from megatron.core.inference.inference_client import (
    InferenceClient,
    InferenceRequestAborted,
    InferenceRequestError,
)
from megatron.core.inference.inference_request import unwrap_serialized_tensors
from megatron.core.inference.sampling_params import SamplingParams
from megatron.inference.integrations.dynamo.args import Config, parse_args
from megatron.inference.integrations.dynamo.handoff_channel import HandoffChannel
from megatron.inference.integrations.dynamo.handoff_recovery import HandoffRelease
from megatron.inference.integrations.dynamo.telemetry import EngineEventReceiver

logger = logging.getLogger(__name__)
_HEALTH_CHECK_TIMEOUT = 5.0
_RELEASE_TIMEOUT = 5.0


class InferenceRequestRejected(InferenceRequestError, ValueError):
    """A non-transient admission error, mapped to HTTP 400 by Dynamo."""


def _add_attempt(registry: dict[str, set], context_id: str, entry) -> None:
    """Register one attempt's entry under its Dynamo context."""
    registry.setdefault(context_id, set()).add(entry)


def _remove_attempt(registry: dict[str, set], context_id: str, entry) -> bool:
    """Remove one attempt's entry; return whether it was still registered."""
    entries = registry.get(context_id)
    if entries is None or entry not in entries:
        return False
    entries.discard(entry)
    if not entries:
        del registry[context_id]
    return True


class MegatronLLMEngine(LLMEngine):
    """Unified Dynamo backend for one Megatron DP replica."""

    def __init__(self, config: Config, registration_model: str | None = None) -> None:
        self.config = config
        self.registration_model = registration_model or config.model
        self.client: Any = None
        self._process: Optional[asyncio.subprocess.Process] = None
        self._process_monitor: Optional[asyncio.Task] = None
        self._log_tasks: list[asyncio.Task] = []
        self._shutting_down = False
        self._engine_endpoint: InferenceEngineEndpoint | None = None
        self._ready_messages: queue.Queue[dict] = queue.Queue(maxsize=1)
        self._kv_queue: queue.Queue[tuple[str, dict]] = queue.Queue()
        self._publisher: Optional[KvEventPublisher] = None
        self._publisher_lock = threading.Lock()
        self._published_block_hashes: set[int] = set()
        self._event_receiver: Optional[EngineEventReceiver] = None
        self._release_context: zmq.asyncio.Context | None = None
        self._handoff_channels: dict[str, HandoffChannel] = {}
        self._retired_handoff_channels: set[HandoffChannel] = set()
        self._cleanup_tasks: set[asyncio.Task] = set()
        self._handoff_recovery_task: asyncio.Task | None = None
        self._handoff_owner = config.handoff_owner or uuid.uuid4().hex
        self._pending_releases: set[HandoffRelease] = set()
        # Keyed by Dynamo context. A retried or duplicate attempt of one request can run
        # beside the first, so each attempt registers and removes only its own entry.
        self._request_waiters: dict[str, set[asyncio.Future]] = {}
        self._engine_progress = 0
        self._request_ids: dict[str, set[int]] = {}
        # Prefill results and handoff claims not yet delivered or handed to a release task.
        # abort() unregisters an attempt's waiter at once, so drain() waits on these until
        # the attempt schedules its release.
        self._unreleased_handoffs: set[asyncio.Task] = set()
        self.worker_id: Optional[int] = None

    @classmethod
    async def from_args(
        cls, argv: list[str] | None = None
    ) -> tuple["MegatronLLMEngine", WorkerConfig]:
        config = parse_args(argv)
        # Dynamo builds model cards independently from WorkerConfig.model_name
        # and EngineConfig.model. Resolve both to one metadata-only snapshot so
        # a Megatron-owned engine never downloads a second copy of its weights.
        model_path = Path(config.model)
        registration_model = (
            str(model_path.resolve())
            if model_path.exists()
            else str(await fetch_model(config.model, ignore_weights=True))
        )
        return cls(config, registration_model), cls.worker_config(config, registration_model)

    @staticmethod
    def worker_config(config: Config, registration_model: str | None = None) -> WorkerConfig:
        mode = {
            "aggregated": DisaggregationMode.AGGREGATED,
            "prefill": DisaggregationMode.PREFILL,
            "decode": DisaggregationMode.DECODE,
        }[config.role]
        return WorkerConfig(
            namespace=config.namespace,
            component=config.component,
            endpoint=config.endpoint,
            model_name=registration_model or config.model,
            served_model_name=config.served_model_name,
            model_input=ModelInput.Tokens,
            endpoint_types=config.endpoint_types,
            discovery_backend=config.discovery_backend,
            request_plane=config.request_plane,
            event_plane=config.event_plane,
            disaggregation_mode=mode,
            enable_kv_routing=True,
        )

    async def start(self, worker_id: int) -> EngineConfig:
        self.worker_id = int(worker_id)
        if self.config.engine_launch_mode == "local" and not os.path.isdir(
            self.config.megatron_root
        ):
            raise FileNotFoundError(f"Megatron root does not exist: {self.config.megatron_root}")

        try:
            self._event_receiver = EngineEventReceiver(
                self._on_engine_event,
                self.config.parent_event_host,
                bind_port=self.config.parent_event_port,
            )
            parent_event_address = self._event_receiver.start()
            if self.config.engine_launch_mode == "local":
                command = self._engine_command(parent_event_address)
                logger.info("Launching owned Megatron engine: %s", " ".join(command))
                self._process = await asyncio.create_subprocess_exec(
                    *command,
                    cwd=self.config.megatron_root,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
                assert self._process.stdout is not None
                assert self._process.stderr is not None
                self._log_tasks = [
                    asyncio.create_task(self._forward_logs(self._process.stdout, logging.INFO)),
                    asyncio.create_task(self._forward_logs(self._process.stderr, logging.WARNING)),
                ]
            else:
                logger.info(
                    "Waiting for an externally launched Megatron engine at %s", parent_event_address
                )
            return await self._complete_startup()
        except BaseException:
            try:
                await self.cleanup()
            except Exception:
                logger.exception("Failed to clean up after Megatron engine startup error")
            raise

    async def _complete_startup(self) -> EngineConfig:
        """Finish startup after the engine service reports readiness."""

        readiness = await self._wait_for_readiness()
        endpoint = InferenceEngineEndpoint.from_dict(readiness)
        capabilities = endpoint.capabilities
        self.client = InferenceClient(
            endpoint.coordinator_address,
            deserialize=False,
            block_size_tokens=(
                capabilities.kv_cache_block_size if capabilities.enable_prefix_caching else None
            ),
            prefix_caching_coordinator_policy=capabilities.prefix_caching_coordinator_policy,
        )
        self.client.start(
            loop=asyncio.get_running_loop(),
            connect_timeout_seconds=min(30.0, self.config.engine_start_timeout),
        )
        self._engine_endpoint = endpoint
        if self.config.role == "decode":
            self._handoff_recovery_task = asyncio.create_task(self._recover_handoffs())
        if self._process is not None:
            self._process_monitor = asyncio.create_task(self._monitor_process())
        identity = {
            "worker_id": self.worker_id,
            "namespace": self.config.namespace,
            "component": self.config.component,
            "endpoint": self.config.endpoint,
            "role": self.config.role,
            "handoff_owner": self._handoff_owner,
        }
        logger.info("Dynamo worker identity: %s", json.dumps(identity, sort_keys=True))
        if self.config.worker_id_file is not None:
            path = Path(self.config.worker_id_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(identity, sort_keys=True) + "\n")
            os.replace(temporary, path)

        capabilities = endpoint.capabilities
        return EngineConfig(
            model=self.registration_model,
            served_model_name=self.config.served_model_name,
            runtime_data={"role": self.config.role, "worker_id": self.worker_id},
            llm=LlmRegistration(
                context_length=capabilities.context_length,
                kv_cache_block_size=capabilities.kv_cache_block_size,
                total_kv_blocks=capabilities.total_kv_blocks,
                max_num_seqs=capabilities.max_num_seqs,
                max_num_batched_tokens=capabilities.max_num_batched_tokens,
                data_parallel_size=capabilities.logical_data_parallel_size,
                data_parallel_start_rank=0,
            ),
        )

    def _engine_command(self, parent_event_address: str) -> list[str]:
        if self.config.nproc_per_node is None:
            raise RuntimeError("Local engine launch requires nproc_per_node")
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={self.config.nproc_per_node}",
            "--module",
            "megatron.inference.integrations.dynamo.engine_service",
            "--dynamo-parent-event-address",
            parent_event_address,
            "--role",
            self.config.role,
        ]
        if self.config.coordinator_host is not None:
            command.extend(["--coordinator-host", self.config.coordinator_host])
        if self.config.coordinator_port is not None:
            command.extend(["--coordinator-port", str(self.config.coordinator_port)])
        command.extend(self.config.megatron_argv)
        return command

    async def _forward_logs(self, stream: asyncio.StreamReader, level: int) -> None:
        # Progress bars use carriage returns, and some logs have no delimiters.
        # Bounded reads keep draining the pipe without StreamReader's line limit.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while data := await stream.read(8192):
            for line in decoder.decode(data).splitlines():
                logger.log(level, "[megatron-engine] %s", line)
        if tail := decoder.decode(b"", final=True):
            logger.log(level, "[megatron-engine] %s", tail)

    async def _wait_for_readiness(self) -> dict[str, Any]:
        deadline = asyncio.get_running_loop().time() + self.config.engine_start_timeout
        while True:
            try:
                return self._ready_messages.get_nowait()
            except queue.Empty:
                pass
            if self.config.engine_launch_mode == "local":
                if self._process is None:
                    raise RuntimeError("Megatron process disappeared during startup")
                if self._process.returncode is not None:
                    raise RuntimeError(
                        "Megatron engine exited before readiness "
                        f"with code {self._process.returncode}"
                    )
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("Timed out waiting for the Megatron engine to become ready")
            await asyncio.sleep(0.05)

    async def _monitor_process(self) -> None:
        assert self._process is not None
        returncode = await self._process.wait()
        if not self._shutting_down:
            logger.error("Owned Megatron engine exited unexpectedly: %d", returncode)
            os.kill(os.getpid(), signal.SIGTERM)

    async def generate(
        self, request: GenerateRequest, context: Context
    ) -> AsyncGenerator[GenerateChunk, None]:
        if self._shutting_down:
            raise EngineShutdown("Megatron engine is shutting down")
        if self.client is None:
            raise RuntimeError("Megatron engine is not initialized")
        token_ids = list(request.get("token_ids") or [])
        if not token_ids:
            raise ValueError("Megatron backend requires token_ids")
        params = self.build_sampling_params(request)
        params.add_attributes({"streaming_interval": self.config.streaming_interval})
        n = int((request.get("sampling_options") or {}).get("n") or 1)
        if n != 1:
            raise ValueError("Megatron Dynamo backend currently supports sampling n=1")
        context_id = str(context.id())

        probe = is_probe(request)
        if probe and self.config.role == "decode":
            # Dedicated decode engines reject prompt-only requests. Require a
            # fresh scheduling-loop heartbeat instead, including in external mode.
            progress = self._engine_progress
            async with asyncio.timeout(_HEALTH_CHECK_TIMEOUT):
                while self._engine_progress == progress:
                    await asyncio.sleep(0.05)
            yield {
                "token_ids": [],
                "index": 0,
                "finish_reason": "stop",
                "completion_usage": {
                    "prompt_tokens": len(token_ids),
                    "completion_tokens": 0,
                    "total_tokens": len(token_ids),
                },
            }
            return
        if self.config.role == "prefill" and not probe:
            endpoint = self._engine_endpoint
            if endpoint is None:
                raise RuntimeError("Megatron engine endpoint is not initialized")
            params.do_kv_handoff = True
            params.num_tokens_to_generate = 0
            stream = self.client.add_request_streaming(token_ids, params)
            # A cancelled client must not discard the final handoff metadata. Let
            # prefill finish and retain an owner that can release its KV/SSM state.
            # The engine request is therefore never aborted; abort() cancels the waiter.
            result_task = asyncio.create_task(self._collect_prefill_result(stream))
            self._unreleased_handoffs.add(result_task)
            waiter = asyncio.shield(result_task)
            _add_attempt(self._request_waiters, context_id, waiter)
            delivered = False
            try:
                final = await waiter
                # abort() unregisters (and cancels) every waiter of its context.
                if not _remove_attempt(self._request_waiters, context_id, waiter):
                    raise asyncio.CancelledError
                if self._shutting_down:
                    raise asyncio.CancelledError
                self._validate_final_result(final)
                if not self.client.coordinator_instance_id:
                    raise RuntimeError("Dynamo handoff requires coordinator instance IDs")
                disagg = dict(final.get("disaggregated_params") or {})
                disagg["release"] = {
                    "coordinator_addr": endpoint.coordinator_address,
                    "coordinator_instance_id": self.client.coordinator_instance_id,
                    "request_id": int(
                        disagg.get("request_id", final.get("request_id", stream.request_id))
                    ),
                }
                delivered = True
                # Decode now owns the release.
                self._unreleased_handoffs.discard(result_task)
                yield {
                    "token_ids": [],
                    "index": 0,
                    # Dynamo treats other finish reasons as terminal before
                    # inspecting the handoff metadata and never dispatches decode.
                    "finish_reason": "length",
                    "completion_usage": {
                        "prompt_tokens": len(token_ids),
                        "completion_tokens": 0,
                        "total_tokens": len(token_ids),
                    },
                    "disaggregated_params": disagg,
                }
            finally:
                _remove_attempt(self._request_waiters, context_id, waiter)
                if not delivered:
                    self._schedule_cleanup(self._release_cancelled_prefill(result_task))
                self._unreleased_handoffs.discard(result_task)
            return

        release: dict[str, Any] = {}
        if self.config.role == "decode" and not probe:
            prefill = require_prefill_result(request, DisaggregationMode.DECODE)
            disagg = prefill.get("disaggregated_params") or {}
            release = disagg.get("release") or {}
            # The source keeps ownership independently of this adapter. Claim it
            # before submitting reads; cancellation must not discard the claim ACK.
            claim_task = asyncio.create_task(self._claim_remote_handoff(release))
            self._unreleased_handoffs.add(claim_task)
            waiter = asyncio.shield(claim_task)
            _add_attempt(self._request_waiters, context_id, waiter)
            try:
                await waiter
                if not _remove_attempt(self._request_waiters, context_id, waiter):
                    raise asyncio.CancelledError
                if self._shutting_down:
                    raise asyncio.CancelledError
            except BaseException:
                self._schedule_cleanup(self._release_unsubmitted_handoff(claim_task, release))
                raise
            finally:
                _remove_attempt(self._request_waiters, context_id, waiter)
                self._unreleased_handoffs.discard(claim_task)
            stream = self.client.add_request_with_kv_handoff_streaming(
                token_ids, params, disagg.get("kv_meta") or {}, list(disagg.get("block_ids") or [])
            )
        else:
            stream = self.client.add_request_streaming(token_ids, params)
        _add_attempt(self._request_ids, context_id, stream.request_id)

        released = False
        source_safe = False
        try:
            async for chunk in self._stream_chunks(stream, token_ids, params):
                # A local cancellation is terminal for the consumer, but is not
                # proof that remote KV reads have stopped.
                source_safe = source_safe or chunk.get("finish_reason") != "cancelled"
                if source_safe and not released and self.config.role == "decode":
                    self._schedule_cleanup(self._release_completed_handoff(release))
                    released = True
                yield chunk
        except InferenceRequestError as error:
            source_safe = error.source_safe
            raise
        finally:
            _remove_attempt(self._request_ids, context_id, stream.request_id)
            if not released and self.config.role == "decode":
                if source_safe:
                    self._schedule_cleanup(self._release_completed_handoff(release))
                else:
                    # Cleanup outlives the response deadline and consumer task.
                    # Only a source-safe ACK (or the deployment's termination
                    # barrier) permits the prefill allocation to be released.
                    self._schedule_cleanup(
                        self._release_aborted_handoff(stream.request_id, release)
                    )

    def build_sampling_params(self, request: GenerateRequest) -> SamplingParams:
        """Translate a Dynamo request to Megatron sampling parameters.

        Supports selected-token logprobs (``logprobs=0``) only. Hosts may
        override it; health probes reach it too, so pass ``is_probe`` requests
        to ``super()``.
        """
        sampling = request.get("sampling_options") or {}
        stop = request.get("stop_conditions") or {}
        params = SamplingParams()
        params.seed = sampling.get("seed")
        if sampling.get("temperature") is not None:
            params.temperature = float(sampling["temperature"])
        if sampling.get("top_p") is not None:
            params.top_p = float(sampling["top_p"])
        if sampling.get("top_k") is not None:
            params.top_k = max(0, int(sampling["top_k"]))
        if stop.get("max_tokens") is not None:
            params.num_tokens_to_generate = int(stop["max_tokens"])
        if stop.get("min_tokens", 0):
            raise ValueError("Megatron Dynamo backend does not support nonzero min_tokens")
        params.detokenize_stop_sequence = bool(sampling.get("include_stop_str_in_output", False))
        if stop.get("stop"):
            params.stop_words = list(stop["stop"])
        stop_token_ids = sorted({int(t) for t in (stop.get("stop_token_ids") or [])})
        if stop.get("ignore_eos"):
            params.termination_id = -1
        params.stop_token_ids = stop_token_ids or None
        output = request.get("output_options") or {}
        token_logprobs, prompt_logprobs = parse_logprob_options(output)
        if prompt_logprobs is not None:
            raise ValueError("Megatron Dynamo backend does not support prompt_logprobs")
        if token_logprobs not in (None, 0):
            raise ValueError(
                "Megatron Dynamo backend supports selected-token logprobs only; use logprobs=0"
            )
        params.top_n_logprobs = 0
        params.return_log_probs = token_logprobs == 0
        params.skip_prompt_log_probs = True
        params.detokenize_generations = False
        params.add_attributes({})  # Normalizes the filters, e.g. temperature 0 to greedy.
        return params

    async def _stream_chunks(
        self, stream, prompt_token_ids: list[int], params: SamplingParams
    ) -> AsyncGenerator[GenerateChunk, None]:
        completion_tokens = 0
        completed = False
        try:
            async for item in stream:
                if "partial" in item:
                    partial = item["partial"]
                    tokens = list(partial.get("new_tokens") or [])
                    log_probs = list(partial.get("new_log_probs") or [])
                    self._validate_log_probs(tokens, log_probs, params)
                    completion_tokens += len(tokens)
                    chunk: GenerateChunk = {"token_ids": tokens, "index": 0}
                    if params.return_log_probs:
                        chunk["log_probs"] = log_probs
                    yield chunk
                    continue

                final = item.get("final")
                if final is None:
                    continue
                final = unwrap_serialized_tensors(final)
                self._validate_final_result(final)
                all_tokens = list(final.get("generated_tokens") or [])
                all_log_probs = list(final.get("generated_log_probs") or [])
                tokens = all_tokens[completion_tokens:]
                log_probs = all_log_probs[completion_tokens:]
                self._validate_log_probs(tokens, log_probs, params)
                completion_tokens = len(all_tokens)
                chunk: GenerateChunk = {
                    "token_ids": tokens,
                    "index": 0,
                    "finish_reason": self._final_finish_reason(final, params, completion_tokens),
                    "completion_usage": {
                        "prompt_tokens": len(prompt_token_ids),
                        "completion_tokens": completion_tokens,
                        "total_tokens": len(prompt_token_ids) + completion_tokens,
                    },
                }
                if params.return_log_probs:
                    chunk["log_probs"] = log_probs
                if final.get("policy_epoch") is not None:
                    chunk["engine_data"] = {
                        "policy_epoch": [list(boundary) for boundary in final["policy_epoch"]]
                    }
                completed = True
                yield chunk
                return
            raise RuntimeError("Megatron stream ended without a terminal result")
        except InferenceRequestAborted:
            completed = True
            yield {
                "token_ids": [],
                "index": 0,
                "finish_reason": "cancelled",
                "completion_usage": {
                    "prompt_tokens": len(prompt_token_ids),
                    "completion_tokens": completion_tokens,
                    "total_tokens": len(prompt_token_ids) + completion_tokens,
                },
            }
        finally:
            if not completed:
                await stream.aclose()

    @staticmethod
    def _validate_log_probs(
        token_ids: list[int], log_probs: list[float], params: SamplingParams
    ) -> None:
        """Keep Dynamo's token and selected-logprob arrays position-aligned."""

        if params.return_log_probs and len(log_probs) != len(token_ids):
            raise RuntimeError(
                "Megatron returned "
                f"{len(log_probs)} selected log probabilities for "
                f"{len(token_ids)} generated tokens"
            )

    @staticmethod
    def _final_finish_reason(
        final: dict[str, Any], params: SamplingParams, completion_tokens: int
    ) -> str:
        """Return the engine's termination reason for a completed request.

        The engine records "stop" (EOS or stop word) or "length" (token limit, including
        the model's context window when no max_tokens was requested). Inferring it from
        max_tokens alone reports a request cut off by the context window as "stop".
        Results without a recorded reason fall back to the max_tokens comparison.
        """
        reason = final.get("finish_reason")
        if reason in ("stop", "length"):
            return reason
        max_tokens = params.num_tokens_to_generate
        return "length" if max_tokens is not None and completion_tokens >= max_tokens else "stop"

    @staticmethod
    def _validate_final_result(final: dict[str, Any]) -> None:
        """Reject admission failures delivered through the normal reply channel."""
        if final.get("status") == "FAILED":
            errors = [
                event
                for event in final.get("events", [])
                if event.get("type") in ("ERROR_NONTRANSIENT", "ERROR_TRANSIENT")
            ]
            reason = (
                "; ".join(str(event.get("payload")) for event in errors) or "unknown engine error"
            )
            error_type = (
                InferenceRequestRejected
                if any(event["type"] == "ERROR_NONTRANSIENT" for event in errors)
                else InferenceRequestError
            )
            raise error_type(f"Megatron request failed: {reason}", source_safe=True)

    @staticmethod
    async def _collect_prefill_result(stream) -> dict[str, Any]:
        async for item in stream:
            if "final" in item:
                return item["final"]
        raise RuntimeError("Megatron prefill stream ended without a result")

    async def _release_cancelled_prefill(self, result_task: asyncio.Task) -> None:
        final = await result_task
        disagg = final.get("disaggregated_params") or {}
        if disagg:
            # This is the engine's request ID, not the client's local stream ID.
            self.client.release_handoff(int(disagg["request_id"]))

    async def _release_aborted_handoff(self, request_id: int, release: dict) -> None:
        source_safe = await asyncio.shield(self.client.abort_request_and_wait(request_id))
        if source_safe:
            await self._release_completed_handoff(release)

    def _schedule_cleanup(self, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_finished)

    def _cleanup_finished(self, task: asyncio.Task) -> None:
        self._cleanup_tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("Megatron handoff cleanup failed", exc_info=error)

    async def _release_remote_handoff(
        self, address: str, request_id: int, instance_id: str
    ) -> None:
        await self._remote_handoff_command(address, request_id, instance_id)

    async def _claim_remote_handoff(self, metadata: dict) -> None:
        release = HandoffRelease.from_metadata(metadata)
        await self._remote_handoff_command(
            release.coordinator_addr,
            release.request_id,
            release.coordinator_instance_id,
            owner=self._handoff_owner,
        )

    def _handoff_channel(self, address: str) -> HandoffChannel:
        channel = self._handoff_channels.get(address)
        if channel is None:
            if self._release_context is None:
                self._release_context = zmq.asyncio.Context()
            channel = HandoffChannel(self._release_context, address)
            self._handoff_channels[address] = channel
        return channel

    def _retire_handoff_channel(self, address: str, channel: HandoffChannel) -> None:
        if self._handoff_channels.get(address) is channel:
            del self._handoff_channels[address]
        channel.retire()
        self._retired_handoff_channels = {c for c in self._retired_handoff_channels if not c.closed}
        if not channel.closed:
            self._retired_handoff_channels.add(channel)

    async def _remote_handoff_command(
        self, address: str, request_id: int, instance_id: str, *, owner: str | None = None
    ) -> None:
        if owner is not None:
            command = [Headers.CLAIM_KV.value, int(request_id), instance_id, owner]
            expected = [Headers.CLAIM_KV_ACK.value, int(request_id), instance_id]
        else:
            command = [Headers.RELEASE_KV.value, int(request_id), instance_id]
            expected = [Headers.RELEASE_KV_ACK.value, int(request_id), instance_id]
        channel = self._handoff_channel(address)
        try:
            # The deadline covers only this request's own exchanges: requests to
            # the same source run concurrently instead of queueing on a lock.
            # Admission spans the handshake and the request, so another request's
            # timeout cannot close the channel between them.
            async with asyncio.timeout(_RELEASE_TIMEOUT):
                with channel.admit():
                    current = await channel.instance_id()
                    if current != instance_id:
                        # ZMQ reconnects across coordinator replacement, but the
                        # replacement only knows this socket after a new CONNECT.
                        current = await channel.instance_id(refresh=True)
                    if current != instance_id:
                        if owner is not None:
                            raise RuntimeError("Cannot claim a handoff from a replaced source")
                        # The old coordinator/engine incarnation is gone. Never
                        # release a recycled request ID in its replacement.
                        return
                    reply = await channel.request(command, tuple(expected))
        except (TimeoutError, zmq.ZMQError, ConnectionError):
            # Requests already waiting keep their own deadlines. New requests get
            # a fresh socket, which registers with whichever coordinator answers.
            self._retire_handoff_channel(address, channel)
            raise
        if owner is not None and reply == [*expected, HandoffClaimStatus.EXPIRED.value]:
            # No remote read was submitted. Let Dynamo's migration layer
            # replay the request through prefill to obtain a fresh offer.
            raise StreamIncomplete("Unclaimed Megatron prefill handoff expired")
        if owner is not None:
            expected.append(HandoffClaimStatus.ACCEPTED.value)
        if reply != expected:
            raise RuntimeError("Unexpected or rejected handoff acknowledgement")

    async def _release_completed_handoff(self, metadata: dict) -> None:
        release = HandoffRelease.from_metadata(metadata)
        self._pending_releases.add(release)
        if await self._release_handoff_from_meta_async(metadata):
            self._pending_releases.discard(release)

    async def _release_unsubmitted_handoff(self, claim_task: asyncio.Task, release: dict) -> None:
        # No import was submitted. Only a successful claim proves this attempt
        # owns the source: rejection could mean another decode still reads it.
        try:
            await claim_task
        except Exception:
            logger.exception("Handoff claim failed before decode submission")
            return
        await self._release_completed_handoff(release)

    async def _replay_handoffs(self) -> None:
        """Retry source-safe releases while this adapter is alive."""

        async def release_one(release: HandoffRelease) -> None:
            try:
                await self._release_remote_handoff(
                    release.coordinator_addr, release.request_id, release.coordinator_instance_id
                )
                self._pending_releases.discard(release)
            except Exception:
                logger.exception("Retaining handoff %s for another cleanup attempt", release)

        await asyncio.gather(*(release_one(release) for release in list(self._pending_releases)))

    async def _recover_handoffs(self) -> None:
        while True:
            try:
                await self._replay_handoffs()
            except Exception:
                logger.exception("Failed to release completed handoffs; will retry")
            await asyncio.sleep(5)

    async def _release_handoff_from_meta_async(self, release: dict[str, Any]) -> bool:
        """Release source state without blocking Dynamo's request loop."""

        if release.get("coordinator_addr") is None or release.get("request_id") is None:
            return False
        instance_id = release.get("coordinator_instance_id")
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError("Handoff release metadata is missing the coordinator instance ID")
        for attempt in range(2):
            try:
                await self._release_remote_handoff(
                    str(release["coordinator_addr"]), int(release["request_id"]), instance_id
                )
                break
            except (TimeoutError, zmq.ZMQError, ConnectionError):
                if attempt == 1:
                    raise
                # A failed channel is retired above. Retry registration
                # and the idempotent fenced release on a fresh connection.
                await asyncio.sleep(0.05)
        return True

    async def abort(self, context: Context) -> None:
        context_id = str(context.id())
        # Every attempt of the context is cancelled. An attempt waiting on a prefill
        # result or a claim has no engine request of its own to abort.
        for waiter in self._request_waiters.pop(context_id, ()):
            # Cancel only the consumer; the protected prefill/claim task still
            # owns its result until the retained source state can be released.
            waiter.cancel()
        request_ids = self._request_ids.pop(context_id, ())
        if request_ids and self.client is not None:
            await asyncio.wait_for(
                asyncio.shield(
                    asyncio.gather(
                        *(
                            self.client.abort_request_and_wait(request_id)
                            for request_id in request_ids
                        )
                    )
                ),
                timeout=self.config.drain_timeout,
            )

    async def drain(self) -> None:
        deadline = asyncio.get_running_loop().time() + self.config.drain_timeout
        while (
            self._request_ids
            or self._request_waiters
            or self._unreleased_handoffs
            or self._cleanup_tasks
        ):
            if asyncio.get_running_loop().time() >= deadline:
                logger.warning("Timed out draining Megatron requests")
                return
            await asyncio.sleep(0.05)

    async def cleanup(self) -> None:
        self._shutting_down = True
        for waiters in self._request_waiters.values():
            for waiter in waiters:
                waiter.cancel()
        await self.drain()
        tasks = list(self._cleanup_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._handoff_recovery_task is not None:
            self._handoff_recovery_task.cancel()
            await asyncio.gather(self._handoff_recovery_task, return_exceptions=True)
            self._handoff_recovery_task = None
        channels = [*self._handoff_channels.values(), *self._retired_handoff_channels]
        self._handoff_channels.clear()
        self._retired_handoff_channels.clear()
        await asyncio.gather(*(channel.aclose() for channel in channels))
        if self._release_context is not None:
            self._release_context.term()
            self._release_context = None
        client = self.client
        self.client = None
        self._engine_endpoint = None
        if client is not None:
            try:
                client.pause_engines()
                client.stop_engines()
            except Exception:
                logger.exception("Graceful Megatron coordinator shutdown failed")

        await self._wait_or_terminate_process()
        if client is not None:
            try:
                client.stop()
            except Exception:
                logger.exception("Failed to close Megatron coordinator client")
        if self._process_monitor is not None:
            self._process_monitor.cancel()
            await asyncio.gather(self._process_monitor, return_exceptions=True)
            self._process_monitor = None
        if self._event_receiver is not None:
            self._event_receiver.stop()
            self._event_receiver = None
        with self._publisher_lock:
            self._publisher = None
        if self._log_tasks:
            await asyncio.gather(*self._log_tasks, return_exceptions=True)
            self._log_tasks.clear()

    async def _wait_or_terminate_process(self) -> None:
        process = self._process
        if process is None:
            return
        try:
            await asyncio.wait_for(process.wait(), timeout=self.config.engine_shutdown_timeout)
        except asyncio.TimeoutError:
            logger.warning("Terminating unresponsive Megatron engine process group")
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(process.wait(), timeout=5)
            except asyncio.TimeoutError:
                logger.error("Killing unresponsive Megatron engine process group")
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await process.wait()
        finally:
            self._process = None

    async def health_check_payload(self) -> dict[str, Any] | None:
        endpoint = self._engine_endpoint
        if self.client is None or endpoint is None:
            return None
        return build_health_check_payload(endpoint.capabilities.bos_token_id)

    async def kv_event_sources(self) -> list[KvEventSource]:
        endpoint = self._engine_endpoint
        if self.config.role == "decode" or self.client is None or endpoint is None:
            return []
        if not endpoint.capabilities.enable_prefix_caching:
            return []
        return [PushSource(on_ready=self._set_publisher, dp_rank=0)]

    def _on_engine_event(self, kind: str, payload: dict) -> None:
        if kind == "progress":
            self._engine_progress += 1
            return
        if kind == "ready":
            try:
                self._ready_messages.put_nowait(payload)
            except queue.Full:
                logger.warning("Ignoring duplicate Megatron readiness message")
            return
        if kind in ("stored", "removed", "cleared"):
            if self.config.role == "decode":
                return
            with self._publisher_lock:
                if self._publisher is None:
                    self._kv_queue.put((kind, payload))
                else:
                    self._publish_event(self._publisher, kind, payload)
            return
        logger.warning("Ignoring unknown Megatron engine event %s", kind)

    def _set_publisher(self, publisher: KvEventPublisher) -> None:
        with self._publisher_lock:
            self._publisher = publisher
            try:
                while True:
                    kind, payload = self._kv_queue.get_nowait()
                    self._publish_event(publisher, kind, payload)
            except queue.Empty:
                pass

    def _publish_event(self, publisher: KvEventPublisher, kind: str, payload: dict) -> None:
        try:
            if kind == "stored":
                publisher.publish_stored(**payload)
                self._published_block_hashes.update(payload["block_hashes"])
            elif kind == "removed":
                publisher.publish_removed(**payload)
                self._published_block_hashes.difference_update(payload["block_hashes"])
            else:
                # Dynamo's push publisher has no all-cleared API. Remove only
                # this worker's advertised blocks, including buffered events.
                if self._published_block_hashes:
                    publisher.publish_removed(block_hashes=sorted(self._published_block_hashes))
                    self._published_block_hashes.clear()
        except Exception:
            logger.exception("Failed to publish Megatron KV event %s", kind)
