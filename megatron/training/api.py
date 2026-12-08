# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Python entrypoint for config-driven GPT-family training."""

from collections.abc import Callable
from functools import partial

from megatron.core.enums import ModelType
from megatron.training.callbacks import Callback, CallbackManager
from megatron.training.config import PretrainConfigContainer, RootConfigContainer
from megatron.training.datasets.providers import build_gpt_datasets
from megatron.training.global_vars import set_run_config
from megatron.training.models.gpt import GPTModelConfig
from megatron.training.models.hybrid import HybridModelConfig
from megatron.training.training import pretrain as pretrain_loop


def pretrain(
    config: PretrainConfigContainer | RootConfigContainer,
    forward_step_func: Callable,
    callbacks: list[Callback] | CallbackManager | None = None,
) -> None:
    """Run MLM's training loop directly from native configs, without parsing CLI args.

    Supports builder-backed GPT/Hybrid models (including their VLM subclasses)
    with datasets and dataloaders described by ``config.data``. Custom
    model providers use ``megatron.training.training.pretrain`` directly.
    Config-only checkpoint save/resume currently supports ``torch_dist``;
    legacy CLI MoE upcycling is not supported by this entrypoint.
    Online/offline distillation requires a custom forward step; the built-in
    LLM and VLM steps support ordinary language-model loss only.

    Args:
        config: Native MLM configuration, finalized by framework startup: the training
            container, or the run's root container when the run has algorithm sections
            (distillation). RL runs use ``train_rl.py``.
        forward_step_func: MLM forward step taking ``(data_iterator, model)`` and
            optionally ``return_schedule_plan``. Returns output and a loss callback.
        callbacks: Native MLM training callbacks.
    """
    # A training container on its own is wrapped; anything else is refused by name.
    root = RootConfigContainer.wrap(config)
    config, algorithm = root.training, root.algorithm
    if config is None:
        raise TypeError("Config-driven pretraining requires a training container")
    if algorithm is not None and algorithm.rl is not None:
        raise ValueError("Config-driven pretraining does not run RL; use train_rl.py")
    if not isinstance(config.model, (GPTModelConfig, HybridModelConfig)):
        raise TypeError("This entrypoint requires a GPTModelConfig or HybridModelConfig")
    if config.data.dataset is None:
        raise ValueError("Config-driven pretraining requires config.data.dataset")
    if config.checkpoint.ckpt_format != "torch_dist":
        raise ValueError("Config-only pretraining currently supports torch_dist checkpoints")
    if algorithm is not None and (
        algorithm.distillation is not None or algorithm.offline_distillation is not None
    ):
        from megatron.training.forward_steps.llm_step import forward_step as llm_step
        from megatron.training.forward_steps.vlm_step import forward_step as vlm_step

        step = forward_step_func
        while isinstance(step, partial):
            step = step.func
        if step is llm_step or step is vlm_step:
            raise ValueError(
                "The built-in LLM/VLM forward steps do not support online or offline "
                "distillation. Supply a custom distillation-aware forward step."
            )
    root.validate()
    set_run_config(root)
    provider = partial(build_gpt_datasets, data_config=config.data)
    provider.is_distributed = True
    pretrain_loop(
        config, provider, ModelType.encoder_or_decoder, forward_step_func, callbacks=callbacks
    )
