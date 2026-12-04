# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Construction helpers for dynamic inference engines."""

import logging
from typing import Any

import torch.distributed as dist

from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.disaggregation.coordinator_setup import (
    configure_prebuilt_disagg_engine,
)
from megatron.core.inference.disaggregation.engine import DisaggDynamicInferenceEngine
from megatron.core.inference.engines.dynamic_engine import DynamicInferenceEngine
from megatron.core.inference.model_inference_wrappers.abstract_model_inference_wrapper import (
    AbstractModelInferenceWrapper,
)
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.shards_spec import resolve_inference_shard
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)

logger = logging.getLogger(__name__)


def build_dynamic_inference_engine(
    *,
    model: Any,
    tokenizer: Any,
    inference_config: InferenceConfig | None = None,
    inference_wrapper_cls: type[AbstractModelInferenceWrapper] = GPTInferenceWrapper,
    engine_cls: type[DynamicInferenceEngine] | None = None,
) -> DynamicInferenceEngine:
    """Build and configure a dynamic inference engine.

    This is the shared construction path for the high-level inference API and
    framework integrations. When ``disaggregation_shards`` is configured, it
    selects the disaggregated engine, reserves any recurrent-state dummy slot,
    and applies the prefill/decode coordinator configuration.

    Args:
        model: Distributed Megatron model to serve.
        tokenizer: Tokenizer consumed by the text generation controller.
        inference_config: Runtime inference configuration. Defaults to
            :class:`InferenceConfig`. If its ``pg_collection`` is unset, it is
            resolved with ``model`` (see
            :meth:`InferenceConfig.resolve_pg_collection`).
        inference_wrapper_cls: Model inference wrapper implementation.
        engine_cls: Optional engine implementation override. A disaggregated
            config requires a subclass of :class:`DisaggDynamicInferenceEngine`.

    Returns:
        A fully configured dynamic inference engine.

    Raises:
        ValueError: If a disaggregated config disables prefix caching or is
            paired with an incompatible explicit engine class.
    """
    if inference_config is None:
        inference_config = InferenceConfig()

    disaggregated = inference_config.disaggregation_shards is not None
    if disaggregated and not inference_config.enable_prefix_caching:
        raise ValueError("disaggregated inference requires prefix caching")
    if engine_cls is None:
        engine_cls = DisaggDynamicInferenceEngine if disaggregated else DynamicInferenceEngine
    elif disaggregated and not issubclass(engine_cls, DisaggDynamicInferenceEngine):
        raise ValueError("disaggregation_shards requires a DisaggDynamicInferenceEngine subclass")

    if disaggregated and inference_config.prefix_caching_mamba_gb:
        # A shared launch passes one config to every shard. Prefill engines reuse
        # cached recurrent state across turns, but a decode engine imports the final
        # recurrent state into live slots and rejects a prefix-cache state buffer.
        role = resolve_inference_shard(
            inference_config.disaggregation_shards, dist.get_world_size(), dist.get_rank()
        ).spec.role
        if role == "decode":
            logger.info(
                "decode shard: ignoring prefix_caching_mamba_gb=%s; imported recurrent "
                "state is written to live slots",
                inference_config.prefix_caching_mamba_gb,
            )
            inference_config.prefix_caching_mamba_gb = None

    inference_config.reserve_recurrent_state_dummy_slot = (
        engine_cls.requires_recurrent_state_dummy_slot
    )
    if disaggregated:
        assignment = resolve_inference_shard(
            inference_config.disaggregation_shards, dist.get_world_size(), dist.get_rank()
        )
        # The role sizes role-specific buffers (decode holds no Mamba prefix
        # cache), so the context must know it before it allocates them.
        inference_config.disaggregation_role = assignment.spec.role
    # The context is built first and does not hold the model. Resolve the process groups here, so
    # that a config without a collection takes the one the model was built with, and the context,
    # wrapper, controller and engine share it.
    inference_config.resolve_pg_collection(model)
    context = DynamicInferenceContext(model.config, inference_config)
    inference_wrapped_model = inference_wrapper_cls(model, context)
    controller = TextGenerationController(
        inference_wrapped_model=inference_wrapped_model, tokenizer=tokenizer
    )
    engine = engine_cls(controller=controller, context=context)
    if disaggregated:
        configure_prebuilt_disagg_engine(engine)
    return engine
