# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Run ERNIE 5.5 with Megatron-LM's native training loop and data-parallel sampler."""

import argparse
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import partial
from typing import Any

import torch

from megatron.bridge.models.ernie.ernie55_data import Ernie55DataConfig
from megatron.bridge.models.ernie.ernie55_step import forward_step
from megatron.bridge.models.ernie.modeling_ernie55.expert_load import flush_expert_load
from megatron.bridge.models.ernie.modeling_ernie55.router_bias_counts import (
    finalize_with_contiguous_cp_counts,
)
from megatron.core._rank_utils import safe_get_rank, safe_get_world_size
from megatron.core.enums import ModelType
from megatron.core.utils import get_model_config
from megatron.training.callbacks import Callback, CallbackContext
from megatron.training.config import DataloaderConfig, PretrainConfigContainer

__all__ = ["apply_overrides", "pretrain"]


def _override_owner(cfg: PretrainConfigContainer, path: str, *, operation: str) -> tuple[Any, str]:
    """Locate a public dataclass field, including historical flat model and data keys."""
    names = path.split(".")
    if names[0] == "dataset" and len(names) > 1:
        loader_fields = {field.name for field in fields(DataloaderConfig)}
        names[:1] = ["data", "dataloader" if names[1] in loader_fields else "ernie55"]
    owner = cfg
    for index, name in enumerate(names):
        if not name or name.startswith("_"):
            raise ValueError(f"Invalid override field {path!r}")
        if isinstance(owner, dict):
            adding = operation and index == len(names) - 1
            if name not in owner and not adding:
                raise ValueError(f"Unknown configuration key {path!r}")
            if adding and operation == "+" and name in owner:
                raise ValueError(f"Key {path!r} already exists. Use ++ to update it.")
            value = owner.get(name)
        else:
            if owner is cfg.model and name not in {f.name for f in fields(owner)}:
                owner = cfg.model.transformer
            if not is_dataclass(owner) or name not in {f.name for f in fields(owner) if f.init}:
                raise ValueError(f"Unknown configuration field {path!r}")
            value = getattr(owner, name)
        if index == len(names) - 1:
            if operation and not isinstance(owner, dict):
                raise ValueError("Only a dictionary accepts + or ++ overrides")
            if (
                is_dataclass(value)
                or callable(value)
                or name in {"pre_wrap_hooks", "post_wrap_hooks"}
            ):
                raise ValueError(
                    f"Override a value inside {path!r}, not an entire section or callable"
                )
            return owner, name
        owner = value
    raise ValueError(f"Invalid override field {path!r}")


def apply_overrides(cfg: PretrainConfigContainer, overrides: list[str]) -> None:
    """Apply ordered dotted KEY=VALUE arguments before native validation and finalization."""
    from omegaconf import OmegaConf

    for entry in overrides:
        path, sep, literal = entry.partition("=")
        if not sep:
            raise ValueError(f"Expected KEY=VALUE, got {entry!r}")
        operation = path[: len(path) - len(path.lstrip("+"))]
        if operation not in ("", "+", "++"):
            raise ValueError(f"Invalid override operation {entry!r}")
        path = path[len(operation) :]
        owner, name = _override_owner(cfg, path, operation=operation)
        current = owner.get(name) if isinstance(owner, dict) else getattr(owner, name)
        value = OmegaConf.to_container(OmegaConf.from_dotlist([f"value={literal}"]), resolve=True)[
            "value"
        ]
        if isinstance(current, Enum):
            value = (
                type(current)[value] if value in type(current).__members__ else type(current)(value)
            )
        elif isinstance(current, torch.dtype):
            value = getattr(torch, str(value).removeprefix("torch."), None)
            if not isinstance(value, torch.dtype):
                raise ValueError(f"Unknown torch dtype in {entry!r}")
        elif isinstance(current, tuple) and isinstance(value, list):
            value = tuple(value)
        if isinstance(owner, dict):
            owner[name] = value
        else:
            setattr(owner, name, value)
        if path == "dataset.seq_length" or path == "data.ernie55.seq_length":
            # The native execution bound follows the data. model.seq_length is positional capacity.
            cfg.model.max_seq_length_per_sample = value


class _Ernie55Training(Callback):
    """Reconstruct reference histogram owners before the normal router-bias update."""

    def on_train_start(self, context: CallbackContext) -> None:
        """Preserve the configured finalizer, including any optimizer or offload hooks."""
        config = get_model_config(context.model[0])
        if config.ernie_router_bias_contiguous_cp_counts and config.context_parallel_size > 1:
            config.finalize_model_grads_func = partial(
                finalize_with_contiguous_cp_counts, config.finalize_model_grads_func
            )

    def on_train_end(self, context: CallbackContext) -> None:
        """Write the final diagnostic window even when the process remains alive."""
        flush_expert_load()


def _runtime_args(cfg: PretrainConfigContainer) -> argparse.Namespace:
    """Provide the dev loop's remaining legacy reads from the finalized typed recipe.

    No command line is parsed from the launcher. Only the native config owns model,
    loader, schedule, optimizer and checkpoint validation.
    """
    from megatron.training.argument_utils import project_checkpoint_policy
    from megatron.training.arguments import add_megatron_arguments

    args = add_megatron_arguments(argparse.ArgumentParser(allow_abbrev=False)).parse_args([])
    for section in (
        cfg.model.transformer,
        cfg.model,
        cfg.train,
        cfg.validation,
        cfg.dist,
        cfg.data.dataloader,
        cfg.tokenizer,
        cfg.logger,
        cfg.profiling,
        cfg.scheduler,
        cfg.ddp,
        # DDP uses distributed buffers even when only the LayerWise optimizer is selected.
        # Keep the user-facing optimizer selection authoritative for legacy readers.
        cfg.optimizer,
        cfg.rng,
    ):
        for field in fields(section):
            if hasattr(args, field.name):
                setattr(args, field.name, getattr(section, field.name))
    args.rank = safe_get_rank()
    args.world_size = safe_get_world_size()
    args.data_parallel_size = cfg.get_data_parallel_size()
    args.seq_length = cfg.model.transformer.max_seq_length_per_sample
    args.max_position_embeddings = cfg.model.seq_length
    args.num_experts = cfg.model.transformer.num_moe_experts
    # The native tracker reserves its fixed capacity before the first model forward.
    args.dsa_indexer_loss_coeff = cfg.model.transformer.dsa_indexer_loss_coeff
    args.padded_vocab_size = cfg.model.vocab_size
    return project_checkpoint_policy(args, cfg.checkpoint)


def pretrain(cfg: PretrainConfigContainer, *, callbacks: list[Callback] | None = None) -> None:
    """Run a native recipe with a model-owned data provider on every TP/PP/CP rank.

    Supply a converted torch_dist checkpoint to fine-tune. The optional callbacks use
    native CallbackContext objects and run after ERNIE's training integration.
    """
    from megatron.training.global_vars import set_args, set_run_config
    from megatron.training.training import pretrain as pretrain_loop

    if not isinstance(cfg.data, Ernie55DataConfig):
        raise TypeError("ERNIE 5.5 requires an Ernie55DataConfig")
    if cfg.checkpoint.finetune and not (
        cfg.checkpoint.pretrained_checkpoint or cfg.checkpoint.load
    ):
        raise ValueError(
            "Fine-tuning requires a converted checkpoint.pretrained_checkpoint or checkpoint.load"
        )
    if cfg.data.ernie55.seq_length != cfg.model.max_seq_length_per_sample:
        raise ValueError("Match the ERNIE data row length to model.max_seq_length_per_sample.")
    # cuDNN DSA checks the current device during model finalization, before the native
    # distributed bootstrap. Preserve externally initialized process groups' device choice.
    if (
        cfg.model.dsa_kernel_backend == "cudnn"
        and torch.cuda.is_available()
        and not torch.distributed.is_initialized()
    ):
        torch.cuda.set_device(0 if cfg.dist.external_gpu_device_mapping else cfg.dist.local_rank)
    cfg.finalize()
    args = _runtime_args(cfg)
    set_run_config(cfg)
    set_args(args)
    provider = partial(cfg.data.build_datasets)
    setattr(provider, "is_distributed", True)
    pretrain_loop(
        cfg,
        provider,
        ModelType.encoder_or_decoder,
        forward_step,
        callbacks=[_Ernie55Training(), *(callbacks or [])],
    )
