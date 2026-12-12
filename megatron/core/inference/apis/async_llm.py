# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Async high-level inference API for Megatron (``MegatronAsyncLLM``)."""

import asyncio
import concurrent.futures
from typing import List, Optional, Type, Union

from megatron.core.inference.apis._llm_base import _MegatronLLMBase
from megatron.core.inference.apis.serve_config import ServeConfig
from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.model_inference_wrappers.abstract_model_inference_wrapper import (
    AbstractModelInferenceWrapper,
)
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.sampling_params import SamplingParams


class MegatronAsyncLLM(_MegatronLLMBase):
    """Async high-level inference API for Megatron.

    Asyncio-native wrapper over the shared engine + runtime managed by
    :class:`_MegatronLLMBase` -- see that class for caller responsibilities
    and the ``model.eval()`` contract. Requires ``use_coordinator=True``;
    direct mode is rejected at ``__init__`` (see Known Limitations in the
    package README).

    On top of the base, this class provides:

    - ``async generate`` accepting single or batched prompts.
    - ``async`` lifecycle controls: ``pause`` / ``unpause`` / ``suspend`` /
      ``resume`` / ``shutdown`` / ``wait_for_shutdown``.
    - :meth:`serve` for OpenAI-compatible HTTP serving on the primary rank.
    - ``async with`` context-manager protocol; exit calls :meth:`shutdown`.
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
        inference_wrapper_cls: Optional[Type[AbstractModelInferenceWrapper]] = None,
    ) -> None:
        # Resolve the default at call time so tests can monkey-patch
        # ``GPTInferenceWrapper`` on this module.
        if inference_wrapper_cls is None:
            inference_wrapper_cls = GPTInferenceWrapper
        # MegatronAsyncLLM requires coordinator mode: direct mode invokes the
        # synchronous ``engine.generate()`` from inside the caller's asyncio
        # loop, which collides with the engine's loop-bound internal state
        # (``_cond``, ``_state_events``). Coordinator mode rebinds those to a
        # daemon-thread loop via ``start_listening_to_data_parallel_coordinator``
        # and avoids the conflict.
        if not use_coordinator:
            raise ValueError(
                "MegatronAsyncLLM requires use_coordinator=True. Direct mode is "
                "not supported in async because the underlying engine's "
                "asyncio primitives bind to the caller's loop and collide with "
                "the synchronous engine.generate() path. Use MegatronLLM for "
                "sync direct/coordinator workflows."
            )
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            inference_config=inference_config,
            use_coordinator=use_coordinator,
            coordinator_host=coordinator_host,
            coordinator_port=coordinator_port,
            inference_wrapper_cls=inference_wrapper_cls,
        )

    async def generate(
        self,
        prompts: Union[str, List[int], List[str], List[List[int]]],
        sampling_params: Optional[SamplingParams] = None,
        multi_modal_data=None,
    ) -> Union["DynamicInferenceRequest", List["DynamicInferenceRequest"]]:
        """Run inference for one prompt or a batch of prompts.

        Single input (``str`` or ``list[int]``) returns a single
        ``DynamicInferenceRequest``; batched input (``list[str]`` or
        ``list[list[int]]``) returns ``list[DynamicInferenceRequest]`` in
        input order.

        ``multi_modal_data`` follows vLLM's modality-dictionary shape.

        Images:
            ``"image"`` accepts raw image bytes, a list of raw image bytes, or
            a preprocessed image tensor dictionary.
        Video:
            ``"video"`` accepts raw video bytes, a list of raw video bytes, or
            a preprocessed video tensor dictionary.
        Audio:
            Audio does not yet have any supported data preprocessing or
            modeling formats.

        Raises:
            RuntimeError: if called on a non-primary rank.
        """
        self._assert_not_shutdown()
        self._assert_primary()
        if sampling_params is None:
            sampling_params = SamplingParams()

        normalized, is_batch = self._normalize_prompts(prompts)

        if not normalized:
            # Empty batch: nothing to schedule. ``is_batch`` is always True
            # here since single input is wrapped to a one-element list.
            return []

        per_prompt_multi_modal_data = self._normalize_multi_modal_data_list(
            multi_modal_data, num_prompts=len(normalized), is_batch=is_batch
        )

        assert self._loop_manager is not None
        results = await self._loop_manager.run_async(
            self._generate_impl(normalized, sampling_params, per_prompt_multi_modal_data)
        )
        return results if is_batch else results[0]

    async def pause(self) -> None:
        """Transition the engine to ``PAUSED``.

        Raises:
            RuntimeError: in direct mode (``use_coordinator=False``).
        """
        self._assert_not_shutdown()
        self._assert_coordinator()
        assert self._loop_manager is not None
        await self._loop_manager.run_async(self._pause_impl())

    async def unpause(self) -> None:
        """Transition the engine from ``PAUSED`` back to ``RUNNING``.

        Raises:
            RuntimeError: in direct mode (``use_coordinator=False``).
        """
        self._assert_not_shutdown()
        self._assert_coordinator()
        assert self._loop_manager is not None
        await self._loop_manager.run_async(self._unpause_impl())

    async def suspend(self) -> None:
        """Transition the engine to ``SUSPENDED`` (offloads GPU buffers).

        The caller must ``pause()`` first; this method does not enforce that.

        Raises:
            RuntimeError: in direct mode (``use_coordinator=False``).
        """
        self._assert_not_shutdown()
        self._assert_coordinator()
        assert self._loop_manager is not None
        await self._loop_manager.run_async(self._suspend_impl())

    async def resume(self) -> None:
        """Transition the engine from ``SUSPENDED`` to ``RESUMED``.

        Raises:
            RuntimeError: in direct mode (``use_coordinator=False``).
        """
        self._assert_not_shutdown()
        self._assert_coordinator()
        assert self._loop_manager is not None
        await self._loop_manager.run_async(self._resume_impl())

    async def shutdown(self) -> None:
        """Stop the engine, tear down the coordinator, and join the runtime thread.

        Idempotent. No-op in direct mode.
        """
        self._assert_not_on_runtime_loop("shutdown")
        await self._await_shutdown(self._begin_shutdown())

    @staticmethod
    async def _await_shutdown(shutdown_complete_future: concurrent.futures.Future) -> None:
        # Each caller gets a loop-local wrapper around the shared completion
        # future, so concurrent callers and callers on distinct loops are safe.
        await asyncio.shield(asyncio.wrap_future(shutdown_complete_future))

    async def serve(self, serve_config: ServeConfig, *, blocking: bool = True) -> None:
        """Start the OpenAI-compatible HTTP frontend.

        Coordinator mode only. The HTTP frontend runs only on the primary
        rank (global rank 0); other ranks no-op the HTTP setup but still
        respect ``blocking`` (so all ranks return together).

        With ``blocking=True`` (default), this awaits the engine loop until
        :meth:`shutdown` is called -- suitable for standalone serving scripts.
        With ``blocking=False``, this returns once every frontend replica is
        listening (primary) or immediately (workers); the engine loop continues
        in the background runtime, and the user can call :meth:`generate` /
        :meth:`shutdown` afterward. Waiting for the replicas blocks the loop this
        coroutine runs on; nothing on that loop is needed for them to come up.

        Raises:
            ValueError: if ``use_coordinator=False`` (HTTP serving requires
                the coordinator path).
            RuntimeError: if a frontend replica exits before it is listening.
        """
        self._assert_not_shutdown()
        if not self._use_coordinator:
            raise ValueError("MegatronAsyncLLM.serve() requires use_coordinator=True")

        if self._is_primary_rank:
            # Lazy import: keep the module importable in environments where
            # the HTTP server backend (Quart/Hypercorn) isn't installed.
            import torch.distributed as dist

            from megatron.core.inference.text_generation_server.dynamic_text_gen_server.text_generation_server import (  # pylint: disable=line-too-long
                start_text_gen_server,
                stop_text_gen_server,
            )

            assert self._coord_runtime is not None
            # Set before the call to handle a shutdown() racing the startup from another thread.
            self._serve_started = True
            # Blocks this loop until every replica is listening.
            start_text_gen_server(
                coordinator_addr=self._coord_runtime.coord_addr,
                tokenizer=self._controller.tokenizer,
                rank=dist.get_rank(),
                server_port=serve_config.port,
                parsers=serve_config.parsers,
                verbose=serve_config.verbose,
                num_replicas=serve_config.frontend_replicas,
                hostname=serve_config.host,
                sock=serve_config.sock,
                multimodal_prompt_config=getattr(
                    self._controller.inference_wrapped_model, "multimodal_prompt_config", None
                ),
                default_temperature=serve_config.default_temperature,
                default_top_p=serve_config.default_top_p,
                default_top_k=serve_config.default_top_k,
                eval_mode=serve_config.eval_mode,
                block_size_tokens=(
                    self._context.block_size_tokens if self._context.enable_prefix_caching else None
                ),
                prefix_caching_coordinator_policy=(
                    self._context.config.prefix_caching_coordinator_policy
                ),
            )
            # shutdown() may have run while the replicas were coming up.
            if self._shutdown_called:
                stop_text_gen_server()

        if blocking:
            # Block until the engine loop terminates (shutdown was invoked
            # somewhere in this process; for serve(blocking=True) typically by
            # SIGINT or out-of-band orchestration).
            await self.wait_for_shutdown()

    async def wait_for_shutdown(self) -> None:
        """Block until the engine's background loop task terminates.

        No-op in direct mode.
        """
        if not self._use_coordinator:
            return
        self._assert_not_on_runtime_loop("wait_for_shutdown")
        shutdown_complete_future = self._started_shutdown_future()
        if shutdown_complete_future is not None:
            await self._await_shutdown(shutdown_complete_future)
            return
        assert self._loop_manager is not None
        await self._loop_manager.run_async(self._wait_for_shutdown_impl())

    async def __aenter__(self) -> "MegatronAsyncLLM":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.shutdown()
