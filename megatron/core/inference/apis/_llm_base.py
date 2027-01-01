# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Internal building blocks for the Megatron inference high-level API.

This module hosts private helpers shared by ``MegatronLLM`` and
``MegatronAsyncLLM``: ``_EventLoopManager``, ``_CoordinatorRuntime``, and
``_MegatronLLMBase``. The public sync/async wrappers live on the subclasses;
this base only exposes shared engine state, runtime spawn, validation
helpers, the public sync bridge (``submit``/``run_sync``), and the private
``_<method>_impl`` coroutines.
"""

import asyncio
import concurrent.futures
import threading
from typing import Any, Coroutine, List, Optional, Tuple, Type, Union

import torch.distributed as dist

from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.engine_factory import build_dynamic_inference_engine
from megatron.core.inference.engines.dynamic_engine import DynamicInferenceEngine, EngineState
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.model_inference_wrappers.abstract_model_inference_wrapper import (
    AbstractModelInferenceWrapper,
)
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.sampling_params import SamplingParams


class _EventLoopManager:
    """Per-instance background daemon thread + persistent asyncio event loop.

    Bridges sync and async user-thread callers to coroutines that run on the
    background loop via ``asyncio.run_coroutine_threadsafe``.
    """

    def __init__(self) -> None:
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._started: bool = False
        self._stopped: bool = False

    def start(self) -> None:
        """Spawn the daemon thread and start the event loop. Idempotent."""
        if self._started:
            return

        # PyTorch's CUDA current-device is thread-local and defaults to 0 on
        # new threads. Capture the spawning thread's device so NCCL ops
        # scheduled on the runtime loop (e.g. inside
        # ``start_listening_to_data_parallel_coordinator``) hit the right GPU
        # under torchrun, where every process sees all GPUs and rank-to-device
        # mapping is set on the main thread only.
        import torch

        parent_device = torch.cuda.current_device() if torch.cuda.is_available() else None

        loop_ready = threading.Event()

        def _run_loop() -> None:
            if parent_device is not None:
                torch.cuda.set_device(parent_device)
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            # Fires once run_forever() starts dispatching callbacks, so
            # callers blocked on loop_ready.wait() resume only after the
            # loop is actually running.
            loop.call_soon(loop_ready.set)
            loop.run_forever()

        self._thread = threading.Thread(target=_run_loop, daemon=True)
        self._thread.start()
        loop_ready.wait()
        self._started = True

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        """The background asyncio loop. Raises if ``start()`` has not been called."""
        if not self._started or self._loop is None:
            raise RuntimeError("_EventLoopManager.start() must be called before accessing loop.")
        return self._loop

    def submit(self, coro: Coroutine) -> concurrent.futures.Future:
        """Schedule ``coro`` on the background loop and return its future.

        The caller decides how to wait on the returned future (e.g.
        ``.result()`` for blocking sync, ``asyncio.wrap_future(...)`` for
        awaiting from another loop).
        """
        if not self._started or self._loop is None:
            raise RuntimeError("_EventLoopManager.start() must be called before submit().")
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def run_sync(self, coro: Coroutine):
        """Schedule ``coro`` on the background loop and block on its result.

        Must not be called from a coroutine running on ``self._loop`` itself
        -- that would deadlock, since the only loop that could dispatch
        ``coro`` would be the one already blocked waiting for the caller.
        Calling from a different loop (e.g., the user's main-thread asyncio
        loop) is allowed: ``coro`` runs on the background loop while the
        caller's loop is stalled until ``.result()`` returns.
        """
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None  # no loop on this thread, safe
        if running is self._loop:
            raise RuntimeError(
                "run_sync called from a coroutine running on the background "
                "loop -- would deadlock waiting for the same loop."
            )
        return self.submit(coro).result()

    async def run_async(self, coro: Coroutine):
        """Schedule ``coro`` on the background loop and await it from any loop."""
        return await asyncio.wrap_future(self.submit(coro))

    def stop(self) -> None:
        """Stop the event loop and join the background thread. Idempotent."""
        if not self._started or self._stopped:
            return
        assert self._loop is not None
        assert self._thread is not None
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()
        self._stopped = True
        self._started = False

    def stop_when_complete(
        self, future: concurrent.futures.Future, first_error: Optional[BaseException] = None
    ) -> concurrent.futures.Future:
        """Return a future that completes after ``future`` and the thread join.

        A dedicated waiter makes cleanup independent of the event loop and
        cancellation state of whichever public async caller initiated it.
        ``first_error``, raised before ``future`` was submitted, takes precedence
        over its failure and is raised here rather than inside the loop.
        """
        complete: concurrent.futures.Future = concurrent.futures.Future()

        def _wait_and_stop() -> None:
            result = None
            error = first_error
            try:
                result = future.result()
            except BaseException as exc:  # Preserve the teardown failure.
                if error is None:
                    error = exc
            try:
                self.stop()
            except BaseException as exc:
                if error is None:
                    error = exc
            if error is not None:
                complete.set_exception(error)
            else:
                complete.set_result(result)

        threading.Thread(target=_wait_and_stop, name="megatron-llm-shutdown", daemon=True).start()
        return complete


class _CoordinatorRuntime:
    """Owns the dynamic-inference coordinator and ``InferenceClient`` lifecycle.

    Async-native: :meth:`setup` and :meth:`teardown` are coroutines meant to
    run on a background loop owned by :class:`_EventLoopManager`. The primary
    rank additionally holds an :class:`InferenceClient` used by the high-level
    API to submit requests and send control signals.
    """

    def __init__(
        self,
        engine: "DynamicInferenceEngine",
        *,
        is_primary: bool,
        coordinator_host: Optional[str],
        coordinator_port: Optional[int],
    ) -> None:
        self._engine = engine
        self._is_primary = is_primary
        self._coordinator_host = coordinator_host
        self._coordinator_port = coordinator_port
        self._client: "Optional[InferenceClient]" = None
        self._coord_addr: Optional[str] = None

    async def setup(self, *, loop: asyncio.AbstractEventLoop) -> None:
        """Bring the coordinator and (on primary) the ``InferenceClient`` up.

        Calls ``engine.start_listening_to_data_parallel_coordinator(loop=loop)``
        on every rank. Only host/port kwargs that the caller actually supplied
        are forwarded so the engine can auto-bind when both are ``None``.
        """
        kwargs = {"loop": loop}
        if self._coordinator_host is not None:
            kwargs["hostname"] = self._coordinator_host
        if self._coordinator_port is not None:
            kwargs["inference_coordinator_port"] = self._coordinator_port

        coord_addr = await self._engine.start_listening_to_data_parallel_coordinator(**kwargs)
        self._coord_addr = coord_addr

        if self._is_primary:
            # Lazy import: keep this module importable without pyzmq/msgpack
            # installed when the user only needs direct mode.
            from megatron.core.inference.inference_client import InferenceClient

            # deserialize=True returns DynamicInferenceRequest objects from
            # add_request futures, matching the high-level API contract.
            client = InferenceClient(
                coord_addr,
                deserialize=True,
                block_size_tokens=(
                    self._engine.context.block_size_tokens
                    if self._engine.context.enable_prefix_caching
                    else None
                ),
                prefix_caching_coordinator_policy=(
                    self._engine.context.config.prefix_caching_coordinator_policy
                ),
            )
            client.start(loop=loop)
            self._client = client

    async def teardown(self) -> None:
        """Idempotent best-effort shutdown of the coordinator + client.

        Safe to call from partial-setup state (e.g., when :meth:`setup` raised
        after the coordinator subprocess spawned but before the client opened).
        Worker ranks are always no-op; their ``engine_loop_task`` is awaited by
        :meth:`_MegatronLLMBase._shutdown_impl` after the primary has issued
        the STOP signal.
        """
        self.teardown_now()

    def teardown_now(self) -> None:
        """Release coordinator resources when the runtime loop cannot accept work."""
        if not self._is_primary:
            return

        # Happy path: client open -> graceful protocol shutdown.
        if self._client is not None:
            try:
                self._client.stop()
            finally:
                self._client = None
            return

        # Partial-setup path: client never opened. If the coordinator
        # subprocess was spawned, kill it via the engine's process handle.
        proc = getattr(self._engine, "inference_coordinator_process", None)
        if proc is not None and proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2)

    @property
    def client(self) -> "Optional[InferenceClient]":
        """The :class:`InferenceClient` on the primary rank; ``None`` on workers."""
        return self._client

    @property
    def coord_addr(self) -> Optional[str]:
        """Address returned by ``start_listening_to_data_parallel_coordinator``."""
        return self._coord_addr


class _MegatronLLMBase:
    """Private base shared by ``MegatronLLM`` and ``MegatronAsyncLLM``.

    This base intentionally exposes no public ``generate`` / lifecycle
    methods -- those live on the subclasses, which call into the private
    ``_<method>_impl`` coroutines defined here. The base owns:

    - the engine pipeline (engine, context, controller),
    - the per-instance background runtime (``_loop_manager``,
      ``_coord_runtime``) when ``use_coordinator=True``,
    - validation helpers (``_assert_primary``, ``_assert_coordinator``) and
      the input shape helper (``_normalize_prompts``).

    Two execution modes are supported:

    - **Direct mode** (``use_coordinator=False``): every rank is treated as
      primary and ``generate`` runs the engine synchronously (offloaded to a
      thread when called from an event loop). Lifecycle methods are invalid
      and raise :class:`RuntimeError` via ``_assert_coordinator``.
    - **Coordinator mode** (``use_coordinator=True``): a background event loop
      hosts the engine pipeline and an :class:`InferenceClient` (on global
      rank 0). Only the primary rank may submit requests via ``generate``.

    ``model`` must be in eval mode before construction; this class does not
    modify the model state.

    An ``inference_config`` with ``start_suspended=True`` builds the engine in
    the ``SUSPENDED`` state (coordinator mode only): ``serve()`` and request
    submission work immediately, but nothing runs until ``resume()`` and then
    ``unpause()``. The first ``resume()`` captures the CUDA graphs, so it must
    occur after the weights are in place; the inference-state buffers are
    allocated at construction and follow ``kv_cache_management_mode``.
    """

    def __init__(
        self,
        *,
        model,
        tokenizer,
        inference_config: Optional[InferenceConfig] = None,
        use_coordinator: bool = True,
        coordinator_host: Optional[str] = None,
        coordinator_port: Optional[int] = None,
        inference_wrapper_cls: Type[AbstractModelInferenceWrapper] = GPTInferenceWrapper,
    ) -> None:
        if inference_config is None:
            inference_config = InferenceConfig()
        disaggregated = inference_config.disaggregation_shards is not None

        if (coordinator_host is not None or coordinator_port is not None) and not use_coordinator:
            raise ValueError("coordinator_host/port require use_coordinator=True")
        if disaggregated and not use_coordinator:
            raise ValueError("disaggregated inference requires use_coordinator=True")
        if inference_config.start_suspended and not use_coordinator:
            raise ValueError("start_suspended requires use_coordinator=True")

        if not use_coordinator:
            from megatron.core import parallel_state

            ep_size = parallel_state.get_expert_model_parallel_world_size()
            if ep_size > 1:
                raise ValueError(
                    f"use_coordinator=True is required when expert_model_parallel_size > 1 "
                    f"(got EP={ep_size}). Use coordinator mode to handle EP routing."
                )

        engine = build_dynamic_inference_engine(
            model=model,
            tokenizer=tokenizer,
            inference_config=inference_config,
            inference_wrapper_cls=inference_wrapper_cls,
        )
        context = engine.context
        controller = engine.controller

        if use_coordinator:
            is_primary_rank = dist.get_rank() == 0
        else:
            is_primary_rank = True

        self._engine = engine
        self._context = context
        self._controller = controller
        self._use_coordinator = use_coordinator
        self._is_primary_rank = is_primary_rank
        self._loop_manager: "Optional[_EventLoopManager]" = None
        self._coord_runtime: "Optional[_CoordinatorRuntime]" = None
        self._shutdown_called: bool = False
        self._async_shutdown_lock = threading.Lock()
        self._shutdown_future: "Optional[concurrent.futures.Future]" = None
        self._shutdown_complete_future: "Optional[concurrent.futures.Future]" = None
        self._shutdown_starting_thread: Optional[int] = None
        self._serve_started: bool = False

        if use_coordinator:
            loop_manager = _EventLoopManager()
            loop_manager.start()
            coord_runtime: "Optional[_CoordinatorRuntime]" = None
            try:
                coord_runtime = _CoordinatorRuntime(
                    engine,
                    is_primary=is_primary_rank,
                    coordinator_host=coordinator_host,
                    coordinator_port=coordinator_port,
                )
                loop_manager.run_sync(coord_runtime.setup(loop=loop_manager.loop))
            except BaseException:
                if coord_runtime is not None:
                    try:
                        loop_manager.run_sync(coord_runtime.teardown())
                    except Exception:
                        pass  # best-effort; don't mask the original failure
                loop_manager.stop()
                raise
            self._loop_manager = loop_manager
            self._coord_runtime = coord_runtime

    # ---- properties ----

    @property
    def is_primary_rank(self) -> bool:
        """Whether ``generate`` may be called on this rank."""
        return self._is_primary_rank

    @property
    def engine(self) -> "DynamicInferenceEngine":
        """The underlying :class:`DynamicInferenceEngine`."""
        return self._engine

    @property
    def context(self) -> "DynamicInferenceContext":
        """The underlying :class:`DynamicInferenceContext`."""
        return self._context

    @property
    def controller(self) -> "TextGenerationController":
        """The underlying :class:`TextGenerationController`."""
        return self._controller

    # ---- sync bridge (public) ----

    def submit(self, coro: Coroutine) -> "concurrent.futures.Future":
        """Schedule ``coro`` on the background runtime loop; return its future.

        The returned :class:`concurrent.futures.Future` can be consumed from
        any context: block with ``.result()`` from sync code, or wrap with
        ``asyncio.wrap_future(...)`` and ``await`` it from a coroutine.
        Callable from any thread, including threads whose own event loop is
        running (e.g. an embedder's dispatch loop) -- the coroutine executes
        on the runtime loop either way.

        Raises:
            RuntimeError: in direct mode (``use_coordinator=False``), which
                has no background runtime loop.
        """
        self._assert_not_shutdown()
        self._assert_coordinator()
        assert self._loop_manager is not None
        return self._loop_manager.submit(coro)

    def run_sync(self, coro: Coroutine):
        """Schedule ``coro`` on the background runtime loop and block on it.

        Safe to call from any thread except the runtime loop itself (that
        would deadlock and raises instead). Calling from a thread whose own
        event loop is running is allowed: the caller's loop stalls until the
        result returns, while ``coro`` runs on the runtime loop.

        Raises:
            RuntimeError: in direct mode (``use_coordinator=False``), or when
                called from a coroutine running on the runtime loop itself.
        """
        self._assert_not_shutdown()
        self._assert_coordinator()
        assert self._loop_manager is not None
        return self._loop_manager.run_sync(coro)

    # ---- internal helpers ----

    def _stop_frontend_if_started(self) -> None:
        """Stop the HTTP frontend if ``serve()`` started one on this rank.

        Called first by both facades' ``shutdown()`` so no new requests
        arrive while the coordinator is torn down. Invariant:
        ``_serve_started`` can only be True when ``use_coordinator=True``
        because ``serve()`` raises otherwise.
        """
        if not self._serve_started:
            return
        from megatron.core.inference.text_generation_server.dynamic_text_gen_server.text_generation_server import (  # pylint: disable=line-too-long
            stop_text_gen_server,
        )

        stop_text_gen_server()
        self._serve_started = False

    def _begin_shutdown(self) -> concurrent.futures.Future:
        """Start teardown once and return the outcome future every shutdown caller shares.

        The lock publishes the shutdown flag and that future together to callers on any thread.
        """
        reentered = self._reentered_shutdown_future()
        if reentered is not None:
            return reentered
        with self._async_shutdown_lock:
            if self._shutdown_complete_future is not None:
                return self._shutdown_complete_future
            self._shutdown_called = True
            self._shutdown_starting_thread = threading.get_ident()
            try:
                first_error: Optional[BaseException] = None
                try:
                    self._stop_frontend_if_started()
                except BaseException as exc:  # Teardown must continue after a frontend failure.
                    first_error = exc

                if not self._use_coordinator:
                    complete: concurrent.futures.Future = concurrent.futures.Future()
                    if first_error is None:
                        complete.set_result(None)
                    else:
                        complete.set_exception(first_error)
                else:
                    assert self._loop_manager is not None
                    # The waiter raises a frontend error, Ctrl+C included, after the runtime is
                    # joined. Raised inside the runtime loop, KeyboardInterrupt would kill the
                    # loop thread before teardown finished, and every waiter would hang.
                    self._shutdown_future = self._loop_manager.submit(self._shutdown_impl())
                    complete = self._loop_manager.stop_when_complete(
                        self._shutdown_future, first_error
                    )
                self._shutdown_complete_future = complete
                return complete
            finally:
                self._shutdown_starting_thread = None

    def _reentered_shutdown_future(self) -> Optional[concurrent.futures.Future]:
        """Return a completed future to a shutdown call from the thread starting teardown.

        That thread holds the shutdown lock while it starts teardown, so a call it makes
        meanwhile, such as from a Ctrl+C handler, would wait on that lock forever. Such a call
        returns at once instead, and the interrupted call still reports teardown's outcome.
        Returns ``None`` to every other caller. No other thread can find its own id in
        ``_shutdown_starting_thread``, so the check needs no lock.
        """
        if self._shutdown_starting_thread != threading.get_ident():
            return None
        reentered: concurrent.futures.Future = concurrent.futures.Future()
        reentered.set_result(None)
        return reentered

    def _started_shutdown_future(self) -> Optional[concurrent.futures.Future]:
        """Return the shared shutdown outcome once shutdown has started, else ``None``."""
        reentered = self._reentered_shutdown_future()
        if reentered is not None:
            return reentered
        with self._async_shutdown_lock:
            return self._shutdown_complete_future

    def _assert_not_on_runtime_loop(self, method: str) -> None:
        """Reject a caller on the runtime loop, which ``method`` must wait for or join."""
        if not self._use_coordinator:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        assert self._loop_manager is not None
        if running_loop is getattr(self._loop_manager, "_loop", None):
            raise RuntimeError(f"{method} called from the background loop would deadlock")

    def _assert_primary(self) -> None:
        if not self._is_primary_rank:
            raise RuntimeError(
                "generate(...) is only valid on the primary rank in coordinator mode"
            )

    def _assert_not_shutdown(self) -> None:
        if self._shutdown_called:
            raise RuntimeError("This Megatron LLM instance has been shut down")

    def _assert_coordinator(self) -> None:
        if not self._use_coordinator:
            raise RuntimeError("This method requires use_coordinator=True")

    def _normalize_prompts(
        self, prompts: Union[str, List[int], List[str], List[List[int]]]
    ) -> Tuple[Union[List[str], List[List[int]]], bool]:
        """Return ``(normalized_list, is_batch_input)``.

        - ``"abc"`` -> ``(["abc"], False)``
        - ``[1, 2, 3]`` -> ``([[1, 2, 3]], False)``  (single token-id prompt)
        - ``["abc", "def"]`` -> ``(["abc", "def"], True)``
        - ``[[1, 2], [3, 4]]`` -> ``([[1, 2], [3, 4]], True)``
        - ``[]`` -> ``([], True)``

        Only the first element is inspected to distinguish single vs batch;
        per-element type validation is left to the engine.
        """
        if isinstance(prompts, str):
            return [prompts], False
        if isinstance(prompts, list):
            if not prompts:
                return [], True
            first = prompts[0]
            if isinstance(first, int):
                return [prompts], False
            if isinstance(first, (str, list)):
                return prompts, True
            raise TypeError(
                f"Unsupported prompt element type: {type(first)}; "
                "expected str, list[int], list[str], or list[list[int]]."
            )
        raise TypeError(
            f"prompts must be str, list[int], list[str], or list[list[int]]; "
            f"got {type(prompts)}"
        )

    def _normalize_multi_modal_data_list(
        self, multi_modal_data, *, num_prompts: int, is_batch: bool
    ):
        """Normalize vLLM-style multimodal dictionaries per prompt."""
        if multi_modal_data is None:
            return [None] * num_prompts

        if not is_batch:
            if not isinstance(multi_modal_data, dict):
                raise TypeError("For a single prompt, multi_modal_data must be a modality dict.")
            return [multi_modal_data]

        if not isinstance(multi_modal_data, list):
            raise TypeError("For batched prompts, multi_modal_data must be list[dict | None].")
        if len(multi_modal_data) != num_prompts:
            raise ValueError(
                "Batched multi_modal_data must be the same length as prompts "
                f"(got {len(multi_modal_data)} vs {num_prompts})."
            )
        if any(item is not None and not isinstance(item, dict) for item in multi_modal_data):
            raise TypeError("Each batched multi_modal_data entry must be a dict or None.")
        return list(multi_modal_data)

    # ---- private impl coroutines ----
    # Subclasses' public methods bridge to these via ``_EventLoopManager``
    # (coordinator mode, on the runtime loop) or await them directly
    # (direct mode, on the caller's event loop).
    # We need this bridge in coordinator mode because the coordinator requires
    # a long running event loop, so we need to route the user's event
    # loop to our runtime loop

    async def _generate_impl(
        self,
        prompts: Union[List[str], List[List[int]]],
        sp: SamplingParams,
        multi_modal_data_list: Optional[List[Any]] = None,
    ) -> List["DynamicInferenceRequest"]:
        """Run inference for a non-empty list of prompts; returns input-ordered list.

        - Coordinator mode: must run on the runtime loop (via
          ``_loop_manager.run_async``); enqueues requests through
          ``client.add_request`` and gathers all futures.
        - Direct mode: runs on the caller's event loop; offloads the synchronous
          ``engine.generate`` to a thread.

        multi_modal_data_list may be ``None`` (text-only, backward-compatible
        with pre-VLM callers) or a list the same length as ``prompts``.
        """
        if multi_modal_data_list is None:
            multi_modal_data_list = [None] * len(prompts)
        elif len(multi_modal_data_list) != len(prompts):
            raise ValueError(
                "multi_modal_data_list must be the same length as prompts "
                f"(got {len(multi_modal_data_list)} vs {len(prompts)})."
            )

        if self._use_coordinator:
            # ``add_request`` calls ``asyncio.get_running_loop().create_future()``
            # so it must be invoked from a coroutine on the runtime loop. This
            # coroutine runs on that same loop, so ``asyncio.gather`` over the
            # returned futures is safe.
            assert self._coord_runtime is not None and self._coord_runtime.client is not None
            from megatron.core.inference.inference_client import abort_requests

            request_ids = []
            futures = []
            try:
                for p, sample_multi_modal_data in zip(prompts, multi_modal_data_list, strict=True):
                    request_id, future = self._coord_runtime.client.add_request_with_id(
                        p, sp, multi_modal_data=sample_multi_modal_data
                    )
                    request_ids.append(request_id)
                    futures.append(future)
                return list(await asyncio.gather(*futures))
            except BaseException:
                # Cancellation and one failed batch member must not strand any
                # sibling in the remote scheduler. abort_requests logs a failed
                # abort send instead of raising, which preserves the original error.
                abort_requests(self._coord_runtime.client, request_ids, "batch generation stopped")
                raise
        if any(multi_modal_data_list):
            raise ValueError("multi_modal_data is only supported with use_coordinator=True.")
        # TODO: replace with an upstream ``engine.async_generate`` so direct-mode
        # async generate doesn't block the caller's event loop.
        requests = self._engine.generate(prompts, sp)
        return [request.finalize_text(self._controller.tokenizer) for request in requests]

    async def _pause_impl(self) -> None:
        if self._is_primary_rank:
            assert self._coord_runtime is not None and self._coord_runtime.client is not None
            self._coord_runtime.client.pause_engines()
        await self._engine.wait_until(EngineState.PAUSED)

    async def _unpause_impl(self) -> None:
        if self._is_primary_rank:
            assert self._coord_runtime is not None and self._coord_runtime.client is not None
            self._coord_runtime.client.unpause_engines()
        await self._engine.wait_until(EngineState.RUNNING)

    async def _suspend_impl(self) -> None:
        if self._is_primary_rank:
            assert self._coord_runtime is not None and self._coord_runtime.client is not None
            self._coord_runtime.client.suspend_engines()
        await self._engine.wait_until(EngineState.SUSPENDED)

    async def _resume_impl(self) -> None:
        if self._is_primary_rank:
            assert self._coord_runtime is not None and self._coord_runtime.client is not None
            self._coord_runtime.client.resume_engines()
        await self._engine.wait_until(EngineState.RESUMED)

    async def _shutdown_impl(self) -> None:
        if self._is_primary_rank:
            assert self._coord_runtime is not None
            first_error: Optional[BaseException] = None
            try:
                client = self._coord_runtime.client
                if client is None:
                    raise RuntimeError("Inference client is unavailable during shutdown")
                # The coordinator only honors STOP from PAUSED or SUSPENDED.
                if self._engine.state == EngineState.RUNNING:
                    client.pause_engines()
                    await self._engine.wait_until(EngineState.PAUSED)
                client.stop_engines()
                await self._engine.wait_until(EngineState.STOPPED)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
            try:
                await self._coord_runtime.teardown()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
            if first_error is not None:
                raise first_error
        else:
            await self._engine.engine_loop_task

    async def _wait_for_shutdown_impl(self) -> None:
        await self._engine.engine_loop_task
