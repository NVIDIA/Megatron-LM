# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import asyncio
import copy
import logging
import math
import multiprocessing as mp
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from multiprocessing import connection as mp_connection
from typing import List, Optional, Tuple

try:
    from hypercorn.asyncio import serve
    from hypercorn.config import Config
    from quart import Quart

    HAS_BACKEND = True
except ImportError as e:
    HAS_BACKEND = False

import megatron.core.inference.text_generation_server.dynamic_text_gen_server.endpoints as endpoints
from megatron.core.inference.bind_address import advertised_host, resolve_bind_host
from megatron.core.inference.config import MultimodalPromptConfig, PrefixCachingCoordinatorPolicy
from megatron.core.inference.inference_client import InferenceClient
from megatron.core.utils import trace_async_exceptions

from .endpoints.common import apply_optional_sampling_default

logger = logging.getLogger(__name__)

# Per-request payload limit, enforced by Quart.
_MAX_REQUEST_CONTENT_SIZE = 2**30
# Hypercorn settings.
_KEEP_ALIVE_TIMEOUT_SECONDS = 30.0  # Keep connections alive between long-running requests.
_LISTEN_BACKLOG = 2**14  # Expect high load; ensure we do not drop connections.
_H2_MAX_CONCURRENT_STREAMS = 2**14  # Streams one HTTP/2 connection may open.
# Defaults for the in-flight limits. They are far above any realistic load (RL runs scale to tens
# of thousands of requests across a few replicas), so they never throttle normal use but still
# keep the server from holding unbounded request state. The byte default is per rank and must stay
# at least num_replicas * _MAX_REQUEST_CONTENT_SIZE.
_DEFAULT_MAX_INFLIGHT_REQUESTS = 2**20  # Per replica.
_DEFAULT_MAX_INFLIGHT_BYTES = 2**50  # Per rank (1 PiB).
# The in-flight limits count HTTP requests, but one HTTP request becomes one engine request per
# chat choice (`n`) or per completions prompt, so that count is capped separately. The default is
# vLLM's default cap on `n`, which is also above its cap on completions prompts, so any request
# vLLM accepts is accepted here.
_DEFAULT_MAX_ENGINE_REQUESTS_PER_HTTP_REQUEST = 2**14

# Global reference to manage the background server processes
_SERVER_PROCESSES: List[mp.Process] = []
# The policy worker is a live Ray/CUDA process with background threads by the
# time it starts HTTP replicas. Forking it copies locks and runtime state
# without the threads that own them, which can leave a child alive but unable
# to make progress. Every frontend must therefore start from a clean interpreter.
_SERVER_PROCESS_CONTEXT = mp.get_context("spawn")


@contextmanager
def temp_log_level(level, logger=None):
    """Enables temporarily overriding the logging level."""
    logger = logger or logging.getLogger()
    old_level = logger.level
    logger.setLevel(level)
    try:
        yield
    finally:
        logger.setLevel(old_level)


class _InflightHTTPLimit:
    """ASGI middleware that caps how much request state one server replica can hold.

    It limits two totals across all of the replica's in-flight HTTP requests, each
    optional (``None`` leaves that total unlimited):

    - ``max_inflight_requests``: the number of requests being handled at once.
    - ``max_inflight_bytes``: the payload bytes (prompt JSON, base64 media) those
      requests have received so far, counted as they arrive. These are raw
      bytes; actual memory is a multiple of them (buffered body, parsed JSON,
      decoded media, tokenized prompt), so size the budget with that in mind.

    A request arriving while either total is at its limit gets 503. A request is
    aborted mid-upload with 413 once its individual payload exceeds
    ``max_request_content_size``, or with 503 once it pushes the byte total over
    its limit.
    """

    def __init__(
        self,
        app,
        max_inflight_requests: Optional[int],
        max_inflight_bytes: Optional[int],
        max_request_content_size: int,
    ) -> None:
        self.app = app
        self.max_request_content_size = max_request_content_size
        self.max_inflight_requests = (
            math.inf if max_inflight_requests is None else max_inflight_requests
        )
        self.max_inflight_bytes = math.inf if max_inflight_bytes is None else max_inflight_bytes
        self.inflight = 0
        self.inflight_bytes = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            # Limiter is only supported for HTTP.
            return await self.app(scope, receive, send)

        if (
            self.inflight >= self.max_inflight_requests
            or self.inflight_bytes >= self.max_inflight_bytes
        ):
            # Server is already saturated with requests. Reject.
            return await self._reject(send, 503)

        # Request-level parameters for limiting.
        received = 0
        reject_status = None
        response_started = False

        async def limited_receive():
            nonlocal received, reject_status
            if reject_status is not None:
                # Already rejected.
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                # Measure the message size for server limits.
                size = len(message.get("body", b""))
                received += size
                self.inflight_bytes += size
                if received > self.max_request_content_size:
                    # Request messages have exceeded max request size.
                    reject_status = 413
                elif self.inflight_bytes > self.max_inflight_bytes:
                    # Server is saturated.
                    reject_status = 503
                if reject_status is not None:
                    # Quart ASGI disconnect message.
                    return {"type": "http.disconnect"}
            return message

        async def tracked_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        # Execute the server application.
        self.inflight += 1
        try:
            await self.app(scope, limited_receive, tracked_send)
        finally:
            # Once the request is done, restore the quota.
            self.inflight -= 1
            self.inflight_bytes -= received
        if reject_status is not None and not response_started:
            # Reject with the rejection status and an empty body.
            await self._reject(send, reject_status)

    @staticmethod
    async def _reject(send, status: int):
        headers = [(b"content-length", b"0")]
        if status == 503:
            headers.append((b"retry-after", b"1"))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": b""})


@trace_async_exceptions
async def _run_text_gen_server(
    coordinator_addr: str,
    tokenizer,
    rank: int,
    server_port: int,
    parsers: Optional[List[str]] = None,
    verbose: bool = False,
    hostname: Optional[str] = None,
    chat_template: Optional[str] = None,
    multimodal_prompt_config: Optional[MultimodalPromptConfig] = None,
    default_temperature: Optional[float] = None,
    default_top_p: Optional[float] = None,
    default_top_k: Optional[int] = None,
    eval_mode: bool = False,
    block_size_tokens: Optional[int] = None,
    prefix_caching_coordinator_policy: Optional[PrefixCachingCoordinatorPolicy] = None,
    max_inflight_requests: Optional[int] = None,
    max_inflight_bytes: Optional[int] = None,
    max_engine_requests_per_http_request: Optional[int] = None,
    ready_conn: Optional[mp_connection.Connection] = None,
):
    """
    Initializes and runs the async web server. Automatically starts and
    manages its own InferenceClient connected to the provided coordinator address.
    ``ready_conn`` receives one message once this replica's listener accepts connections.
    """
    if not HAS_BACKEND:
        raise RuntimeError(f"Web backend framework (Quart) not available")

    # Create and start the client locally inside this process
    # The client hashes prompts for prefix-affinity routing so the coordinator
    # does not have to on its single serial loop. It is the only place holding
    # both the tokens and, for multimodal, the media key that salts them.
    inference_client = InferenceClient(
        coordinator_addr,
        deserialize=False,
        block_size_tokens=block_size_tokens,
        prefix_caching_coordinator_policy=prefix_caching_coordinator_policy,
    )
    inference_client.start()
    logger.info(f"Rank {rank}: InferenceClient connected.")

    try:
        # Bind what the caller asked for (loopback by default). The name peers
        # connect to is for the log line only.
        bind_host = resolve_bind_host(hostname)
        hostname = advertised_host(bind_host)

        app = Quart(__name__)

        # Quart native way to handle max body size (1 GB; needed for large prompts)
        app.config['MAX_CONTENT_LENGTH'] = _MAX_REQUEST_CONTENT_SIZE

        # Store client and tokenizer in app config for Blueprints to use
        app.config['client'] = inference_client
        app.config['tokenizer'] = tokenizer
        app.config['parsers'] = parsers
        app.config['verbose'] = verbose
        app.config['chat_template'] = chat_template
        app.config['multimodal_prompt_config'] = (
            multimodal_prompt_config or MultimodalPromptConfig()
        )
        # Only set when the operator actually configured a value -- see
        # apply_optional_sampling_default's docstring for why unconditional
        # assignment here would break resolve_sampling_default's precedence.
        apply_optional_sampling_default(app.config, 'default_temperature', default_temperature)
        apply_optional_sampling_default(app.config, 'default_top_p', default_top_p)
        apply_optional_sampling_default(app.config, 'default_top_k', default_top_k)
        app.config['eval_mode'] = eval_mode
        app.config["max_engine_requests_per_http_request"] = max_engine_requests_per_http_request

        # Applying the chat template is synchronous and O(prompt); on the event loop it
        # stalls every other request this replica owns, including delivery of responses
        # that already finished. One worker is enough - the point is the yield, not
        # throughput. The copy is required: HF tokenizers are not thread-safe.
        app.config['tokenize_executor'] = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="tokenize"
        )
        app.config['tokenizer_copy'] = copy.deepcopy(tokenizer)

        # Register all blueprints from the 'endpoints' package
        for endpoint in endpoints.__all__:
            app.register_blueprint(endpoint)

        if max_inflight_requests is not None or max_inflight_bytes is not None:
            # Wrap the app with an in-flight limiter if request or memory limits are specified.
            app.asgi_app = _InflightHTTPLimit(
                app.asgi_app, max_inflight_requests, max_inflight_bytes, _MAX_REQUEST_CONTENT_SIZE
            )

        config = Config()
        config.keep_alive_timeout = _KEEP_ALIVE_TIMEOUT_SECONDS
        config.backlog = _LISTEN_BACKLOG
        # One HTTP/2 connection can open as many streams as the replica will handle, up to the cap.
        config.h2_max_concurrent_streams = (
            _H2_MAX_CONCURRENT_STREAMS
            if max_inflight_requests is None
            else min(max_inflight_requests, _H2_MAX_CONCURRENT_STREAMS)
        )

        own_socket = _bind_reuseport_socket(server_port, bind_host)
        # Listen now so connections queue in the kernel from this point on;
        # hypercorn re-issues listen() on the fd when it starts accepting.
        own_socket.listen(config.backlog)
        # hypercorn owns the descriptor from here on and closes it when it stops;
        # detaching leaves no second socket object to close the same number again.
        config.bind = [f"fd://{own_socket.detach()}"]
        if ready_conn is not None:
            ready_conn.send(True)
            ready_conn.close()

        with temp_log_level(logging.INFO, logger):
            logger.info(f"Starting text generation server on http://{hostname}:{server_port}")
            logger.info(f"Using tokenizer: {type(tokenizer)}")
            logger.info(f"Using parsers: {parsers}")
            logger.info(
                f"Default sampling: temperature={default_temperature}, "
                f"top_p={default_top_p}, top_k={default_top_k}"
            )
            logger.info(f"Evaluation mode: {eval_mode}")

        # Quart is natively ASGI, so we can serve the app directly
        await serve(app, config)

    finally:
        # Gracefully shut down the client when the server stops
        inference_client.stop()
        logger.info(f"Rank {rank}: Web server and client shut down.")


def _server_process_worker(
    coordinator_addr: str,
    tokenizer,
    rank: int,
    server_port: int,
    parsers: Optional[List[str]] = None,
    verbose: bool = False,
    hostname: Optional[str] = None,
    chat_template: Optional[str] = None,
    multimodal_prompt_config: Optional[MultimodalPromptConfig] = None,
    default_temperature: Optional[float] = None,
    default_top_p: Optional[float] = None,
    default_top_k: Optional[int] = None,
    eval_mode: bool = False,
    block_size_tokens: Optional[int] = None,
    prefix_caching_coordinator_policy: Optional[PrefixCachingCoordinatorPolicy] = None,
    max_inflight_requests: Optional[int] = None,
    max_inflight_bytes: Optional[int] = None,
    max_engine_requests_per_http_request: Optional[int] = None,
    ready_conn: Optional[mp_connection.Connection] = None,
):
    """Synchronous worker function that sets up a new event loop for the separate process."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(
            _run_text_gen_server(
                coordinator_addr,
                tokenizer,
                rank,
                server_port,
                parsers,
                verbose,
                hostname,
                chat_template,
                multimodal_prompt_config,
                default_temperature,
                default_top_p,
                default_top_k,
                eval_mode,
                block_size_tokens,
                prefix_caching_coordinator_policy,
                max_inflight_requests,
                max_inflight_bytes,
                max_engine_requests_per_http_request,
                ready_conn,
            )
        )
    except KeyboardInterrupt:
        logger.info(f"Rank {rank}: text gen server process interrupted.")
    finally:
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()


def _bind_reuseport_socket(server_port: int, hostname: Optional[str]) -> socket.socket:
    """Bind this worker's own socket on the shared port, with SO_REUSEPORT.

    Unlike inheriting one fd, this gives every worker its own accept queue and
    lets the kernel hash each connection's 4-tuple across them. It is a large
    improvement on sharing (measured 604x -> 2x spread at 32 replicas) but is
    still hashing, not balancing: it cannot see that a replica is already busy,
    so the spread is statistical rather than exact.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    # Required on every socket sharing the port; without it the second bind fails.
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.bind((resolve_bind_host(hostname), server_port))
    sock.setblocking(False)
    return sock


def _reserve_port(hostname: Optional[str]) -> int:
    """Pick a free port for the replicas to bind individually.

    Replicas each bind the port themselves, so the parent cannot hold the socket
    and hand out its fd; it binds only long enough to learn a free port. The gap
    before the replicas bind is a small race with unrelated processes, which is
    why an explicit port is preferred when one is available.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((resolve_bind_host(hostname), 0))
        return probe.getsockname()[1]


def start_text_gen_server(
    coordinator_addr: str,
    tokenizer,
    rank: int,
    server_port: int,
    parsers: Optional[List[str]] = None,
    verbose: bool = False,
    num_replicas: int = 4,
    hostname: Optional[str] = None,
    sock: Optional[socket.socket] = None,
    chat_template: Optional[str] = None,
    multimodal_prompt_config: Optional[MultimodalPromptConfig] = None,
    default_temperature: Optional[float] = None,
    default_top_p: Optional[float] = None,
    default_top_k: Optional[int] = None,
    eval_mode: bool = False,
    block_size_tokens: Optional[int] = None,
    prefix_caching_coordinator_policy: Optional[PrefixCachingCoordinatorPolicy] = None,
    max_inflight_requests: Optional[int] = _DEFAULT_MAX_INFLIGHT_REQUESTS,
    max_inflight_bytes: Optional[int] = _DEFAULT_MAX_INFLIGHT_BYTES,
    max_engine_requests_per_http_request: Optional[int] = (
        _DEFAULT_MAX_ENGINE_REQUESTS_PER_HTTP_REQUEST
    ),
) -> Optional[str]:
    """Start the text generation server and wait until every replica is listening.

    Every replica binds its own socket on ``server_port`` with SO_REUSEPORT, so
    each gets its own accept queue and the kernel spreads connections across
    them. Sharing one inherited socket does not balance -- replicas race to
    accept from a single queue and whichever is already running keeps winning,
    which concentrates most traffic on a handful of them as replica count grows.

    Call this on every rank that should host a frontend. Frontend work (chat
    template, detokenize, parsers, JSON) is CPU-bound, so hosting on a single
    rank confines it to that rank's CPU allocation and leaves the rest of the
    job's cores unused. Each caller gets its own URL back; collecting them and
    spreading requests over the result is the caller's business.

    Args:
        server_port: Port to listen on. Overridden by ``sock`` when given; 0
            asks the OS to choose a free one.
        hostname: Address to bind to. None (default) is loopback, so only this
            machine can connect; pass ``0.0.0.0`` to accept connections from other
            machines. Only do this on an isolated or secure network: the server has no
            authentication. The returned URL names this machine when a wildcard is bound.
        sock: A socket the caller already bound, used only to fix the port.
            Replicas bind that port themselves, so it is closed here rather than
            shared with them.
        chat_template: Chat template to apply, as a file path or an inline
            template string. None falls back to the tokenizer's own template.
        max_inflight_requests: Per replica, the most HTTP requests handled at
            once. Requests beyond it get 503. The default (2**20) is far above any
            realistic load and only bounds the worst case. None leaves it unlimited.
        max_inflight_bytes: Per rank, the most request payload bytes held at once,
            split evenly across replicas. Each share must be at least 1 GiB (the
            per-request limit), otherwise ``ValueError``. The default (2**50) is far
            above any realistic load and only bounds the worst case. None leaves it
            unlimited. Counts raw bytes, so actual memory use is a few times higher.

            Passing None for both turns the in-flight limiter off entirely.
        max_engine_requests_per_http_request: The most engine requests one HTTP
            request may create: a chat request's ``n`` choices, or the prompts in a
            completions ``prompt`` list. Requests beyond it get 400 before anything is
            submitted. The in-flight limits above count HTTP requests, so this is what
            bounds the engine work each one admits. The default (2**14, vLLM's default
            cap on ``n``) is far above any realistic request and only bounds the worst
            case. None leaves it unlimited.

    Returns:
        The base URL this rank serves on, or None if the server was already
        running.

    Raises:
        RuntimeError: a replica exited before listening; the whole replica group is
            terminated first so a retry does not hit the guard.
    """
    global _SERVER_PROCESSES

    if _SERVER_PROCESSES:
        logger.warning("Text gen server processes are already running.")
        return None

    if max_inflight_requests is not None and max_inflight_requests < 1:
        raise ValueError(f"max_inflight_requests must be >= 1, got {max_inflight_requests}")
    if (
        max_engine_requests_per_http_request is not None
        and max_engine_requests_per_http_request < 1
    ):
        raise ValueError(
            "max_engine_requests_per_http_request must be >= 1, "
            f"got {max_engine_requests_per_http_request}"
        )
    if num_replicas < 1:
        raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
    replica_inflight_bytes = None
    if max_inflight_bytes is not None:
        # The budget is per rank; each replica enforces an equal share of it.
        replica_inflight_bytes = max_inflight_bytes // num_replicas
        if replica_inflight_bytes < _MAX_REQUEST_CONTENT_SIZE:
            raise ValueError(
                f"max_inflight_bytes is split across {num_replicas} replicas and each share "
                f"must be >= {_MAX_REQUEST_CONTENT_SIZE} (the per-request limit), so it must "
                f"be >= {num_replicas * _MAX_REQUEST_CONTENT_SIZE}; got {max_inflight_bytes}"
            )

    if sock is not None:
        # Take the port and release the socket: replicas each bind their own with
        # SO_REUSEPORT, which one shared socket cannot provide.
        server_port = sock.getsockname()[1]
        if server_port == 0:
            raise ValueError(
                "socket must be bound to a real port before being passed to start_text_gen_server"
            )
        sock.close()
    elif server_port == 0:
        server_port = _reserve_port(hostname)

    replicas = []
    for i in range(num_replicas):
        ready_reader, ready_writer = mp.Pipe(duplex=False)
        p = _SERVER_PROCESS_CONTEXT.Process(
            target=_server_process_worker,
            args=(
                coordinator_addr,
                tokenizer,
                rank,
                server_port,
                parsers,
                verbose,
                hostname,
                chat_template,
                multimodal_prompt_config,
                default_temperature,
                default_top_p,
                default_top_k,
                eval_mode,
                block_size_tokens,
                prefix_caching_coordinator_policy,
                max_inflight_requests,
                replica_inflight_bytes,
                max_engine_requests_per_http_request,
                ready_writer,
            ),
            daemon=True,
        )
        p.start()
        # Drop the parent's copy so a replica that dies before signalling reads as EOF.
        ready_writer.close()
        _SERVER_PROCESSES.append(p)
        replicas.append((p, ready_reader))
        logger.info(
            f"Started text gen frontend replica {i+1}/{num_replicas} "
            f"on port {server_port} (PID: {p.pid})"
        )

    _wait_until_listening(replicas)

    return f"http://{advertised_host(hostname)}:{server_port}"


def _wait_until_listening(replicas: List[Tuple[mp.Process, mp_connection.Connection]]) -> None:
    """Block until every replica has bound and is listening, or fail loudly."""
    global _SERVER_PROCESSES
    for p, ready_reader in replicas:
        ready = mp_connection.wait([ready_reader, p.sentinel])
        try:
            listening = ready_reader in ready and ready_reader.recv() is True
        except EOFError:
            listening = False
        finally:
            ready_reader.close()
        if listening:
            continue
        _terminate(_SERVER_PROCESSES, "Text Gen frontend")
        _SERVER_PROCESSES = []
        raise RuntimeError(f"Text gen frontend replica (PID {p.pid}) exited before listening")


def _terminate(processes: List[mp.Process], what: str):
    """Terminate a group of worker processes, escalating to kill if needed."""
    if not processes:
        return
    logger.info(f"Terminating {len(processes)} {what} processes...")
    for p in processes:
        if p.is_alive():
            p.terminate()
    for p in processes:
        p.join(timeout=3)
        if p.is_alive():
            p.kill()
            p.join()


def stop_text_gen_server():
    """Stop this rank's frontend replica processes."""
    global _SERVER_PROCESSES

    if not _SERVER_PROCESSES:
        return

    _terminate(_SERVER_PROCESSES, "Text Gen frontend")
    _SERVER_PROCESSES = []
    logger.info("All text gen frontend processes terminated.")
