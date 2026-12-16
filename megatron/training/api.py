# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Python entrypoint for config-driven GPT-family training."""

from collections.abc import Callable
from functools import partial

from megatron.core.enums import ModelType
from megatron.training.callbacks import Callback, CallbackManager
from megatron.training.config import PretrainConfigContainer
from megatron.training.datasets.base import CustomDatasetConfig, get_dataset_provider
from megatron.training.datasets.providers import (
    build_custom_datasets,
    build_gpt_datasets,
    is_dataset_built_on_rank,
)
from megatron.training.global_vars import set_run_config
from megatron.training.models.gpt import GPTModelConfig
from megatron.training.models.hybrid import HybridModelConfig
from megatron.training.training import pretrain as pretrain_loop


def _built_on_every_rank(vp_stage: int | None = None, is_packed_sequence: bool = False) -> bool:
    """``build_gpt_datasets`` rank predicate that builds the datasets on every rank."""
    return True


def pretrain(
    config: PretrainConfigContainer,
    forward_step_func: Callable,
    callbacks: list[Callback] | CallbackManager | None = None,
) -> None:
    """Run MLM's training loop directly from native configs, without parsing CLI args.

    Supports builder-backed GPT/Hybrid models (including their VLM subclasses)
    with datasets and dataloaders described by ``config.data``. The VLM step
    reads its own batch on every model-parallel rank, so with it the datasets
    are built on every rank; other steps keep the GPT rule
    (``megatron.training.datasets.providers.is_dataset_built_on_rank``). Custom
    model providers use ``megatron.training.training.pretrain`` directly.
    Config-only checkpoint save/resume currently supports ``torch_dist``;
    legacy CLI MoE upcycling is not supported by this entrypoint.
    Online/offline distillation requires a custom forward step; the built-in
    LLM and VLM steps support ordinary language-model loss only.

    Args:
        config: Native MLM configuration, finalized by framework startup.
        forward_step_func: MLM forward step taking ``(data_iterator, model)`` and
            optionally ``return_schedule_plan``. Returns output and a loss callback.
        callbacks: Native MLM training callbacks.
    """
    if not isinstance(config, PretrainConfigContainer):
        raise TypeError("config must be an MLM PretrainConfigContainer")
    if not isinstance(config.model, (GPTModelConfig, HybridModelConfig)):
        raise TypeError("This entrypoint requires a GPTModelConfig or HybridModelConfig")
    if config.data.dataset is None:
        raise ValueError("Config-driven pretraining requires config.data.dataset")
    if config.checkpoint.ckpt_format != "torch_dist":
        raise ValueError("Config-only pretraining currently supports torch_dist checkpoints")
    from megatron.training.forward_steps.vlm_step import forward_step as vlm_step

    step = forward_step_func
    while isinstance(step, partial):
        step = step.func
    if config.distillation is not None or config.offline_distillation is not None:
        from megatron.training.forward_steps.llm_step import forward_step as llm_step

        if step is llm_step or step is vlm_step:
            raise ValueError(
                "The built-in LLM/VLM forward steps do not support online or offline "
                "distillation. Supply a custom distillation-aware forward step."
            )
    config.validate()
    set_run_config(config)
    built_on_rank = _built_on_every_rank if step is vlm_step else is_dataset_built_on_rank
    dataset = config.data.dataset
    if isinstance(dataset, CustomDatasetConfig):
        provider = partial(
            build_custom_datasets,
            data_config=config.data,
            built_on_rank=built_on_rank,
            provider=get_dataset_provider(dataset, for_pretrain=True),
            selected_build=dataset.build_datasets,
        )
    else:
        provider = partial(build_gpt_datasets, data_config=config.data, built_on_rank=built_on_rank)
    provider.is_distributed = True
    pretrain_loop(
        config, provider, ModelType.encoder_or_decoder, forward_step_func, callbacks=callbacks
    )
