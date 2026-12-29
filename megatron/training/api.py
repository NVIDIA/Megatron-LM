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
    Checkpoint save/resume supports ``torch_dist`` and Megatron FSDP v2's
    ``fsdp_dtensor`` format. Legacy CLI MoE upcycling is unsupported.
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
    if config.checkpoint.ckpt_format != "torch_dist" and not (
        config.checkpoint.ckpt_format == "fsdp_dtensor"
        and config.ddp.use_megatron_fsdp
        and config.ddp.megatron_fsdp_version == 2
    ):
        raise ValueError(
            "Config-only pretraining supports torch_dist or fsdp_dtensor with Megatron FSDP v2"
        )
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
    dataset = config.data.dataset
    built_on_rank = (
        providers.is_vlm_dataset_rank if step is vlm_step else providers.is_dataset_built_on_rank
    )
    if isinstance(dataset, CustomDatasetConfig):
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
        config,
        provider,
        ModelType.encoder_or_decoder,
        forward_step_func,
        callbacks=callbacks,
    )
