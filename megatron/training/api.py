# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Python entrypoint for config-driven GPT-family training."""

from collections.abc import Callable
from functools import partial

from megatron.core.enums import ModelType
from megatron.training.callbacks import Callback, CallbackManager
from megatron.training.config import PretrainConfigContainer
from megatron.training.datasets import providers
from megatron.training.datasets.base import CustomDatasetConfig, get_dataset_provider
from megatron.training.global_vars import set_run_config
from megatron.training.models import is_text_model_config
from megatron.training.models.gpt import GPTModelConfig
from megatron.training.models.hybrid import HybridModelConfig
from megatron.training.training import pretrain as pretrain_loop


def pretrain(
    config: PretrainConfigContainer,
    forward_step_func: Callable,
    callbacks: list[Callback] | CallbackManager | None = None,
) -> None:
    """Run MLM's training loop directly from native configs, without parsing CLI args.

    Supports builder-backed GPT/Hybrid models (including their VLM subclasses)
    with datasets and dataloaders described by ``config.data``. The VLM step
    reads on TP rank zero of each pipeline stage and broadcasts within TP. Custom
    model providers use ``megatron.training.training.pretrain`` directly.
    Config-only checkpoint save/resume currently supports ``torch_dist``;
    legacy CLI MoE upcycling is not supported by this entrypoint.
    The built-in text step supports offline KD for GPT and Hybrid models.
    Online KD requires a custom forward step; offline VLM KD is unsupported.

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
    offline = config.offline_distillation
    paired_student = (
        offline is not None
        and offline.student_load is not None
        and offline.student_load.paired_inputs
    )
    if config.data.dataset is None and not paired_student:
        raise ValueError("Config-driven pretraining requires config.data.dataset")
    if config.checkpoint.ckpt_format != "torch_dist":
        raise ValueError("Config-only pretraining currently supports torch_dist checkpoints")
    from megatron.training.forward_steps.vlm_step import forward_step as vlm_step

    step = forward_step_func
    has_bound_loss = False
    while isinstance(step, partial):
        if "loss_func" in (step.keywords or {}):
            has_bound_loss = True
        step = step.func
    if config.distillation is not None or offline is not None:
        from megatron.training.forward_steps.llm_step import forward_step as llm_step
        from megatron.training.forward_steps.offline_kd_step import build_forward_step
        from megatron.training.forward_steps.offline_kd_step import forward_step as offline_kd_step

        if config.distillation is not None and step in (llm_step, vlm_step, offline_kd_step):
            raise ValueError(
                "The built-in LLM/VLM forward steps do not support online "
                "distillation. Supply a custom distillation-aware forward step."
            )
        if offline is not None:
            if not is_text_model_config(config.model) or step is vlm_step:
                raise ValueError("Native offline KD supports text GPT/Hybrid models, not VLMs")
    try:
        from megatron.post_training.utils import ensure_modelopt_transformations
    except ImportError:
        ensure_modelopt_transformations = None
    if ensure_modelopt_transformations is not None:
        ensure_modelopt_transformations(config.model, config.checkpoint)
    config.validate()
    if offline is not None and (
        step is llm_step or (step is offline_kd_step and not has_bound_loss)
    ):
        forward_step_func = build_forward_step(config)
    set_run_config(config)
    dataset = config.data.dataset
    built_on_rank = (
        providers.is_vlm_dataset_rank if step is vlm_step else providers.is_dataset_built_on_rank
    )
    if paired_student:
        from megatron.training.distillation.runtime import build_validation_datasets

        provider = partial(
            build_validation_datasets,
            vp_stage=None,
            built_on_rank=built_on_rank,
            hybrid=isinstance(config.model, HybridModelConfig),
        )
    elif isinstance(dataset, CustomDatasetConfig):
        provider = partial(
            providers.call_dataset_provider,
            provider=get_dataset_provider(dataset),
            data_config=config.data,
            built_on_rank=built_on_rank,
        )
    else:
        provider = partial(
            providers.build_gpt_datasets, data_config=config.data, built_on_rank=built_on_rank
        )
    provider.is_distributed = True
    pretrain_loop(
        config, provider, ModelType.encoder_or_decoder, forward_step_func, callbacks=callbacks
    )
