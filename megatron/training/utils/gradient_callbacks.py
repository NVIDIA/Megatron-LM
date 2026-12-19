# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bind the gradient callbacks the pipeline schedules read from the model config."""

from functools import partial
from typing import List, Optional

from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import DistributedDataParallelConfig, finalize_model_grads
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import (
    FullyShardedDataParallelV1,
    FullyShardedDataParallelV2,
)
from megatron.core.optimizer import MegatronOptimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import get_model_config


def _per_chunk(model: List[MegatronModule], method: str):
    funcs = [getattr(model_chunk, method) for model_chunk in model]
    return funcs[0] if len(funcs) == 1 else funcs


def setup_gradient_callbacks(
    model: List[MegatronModule],
    optimizer: Optional[MegatronOptimizer],
    ddp_config: DistributedDataParallelConfig,
    *,
    align_grad_reduce: bool = True,
    pg_collection: Optional[ProcessGroupCollection] = None,
    model_config: Optional[TransformerConfig] = None,
) -> None:
    """Set the loss-scaling, no-sync, grad/param-sync and finalize callbacks on the model config.

    The pipeline schedules read these from the model config. Call this once per built model,
    after the model chunks are wrapped and the optimizer exists.

    Args:
        model: The wrapped model chunks (one per virtual pipeline stage).
        optimizer: Its ``scale_loss`` becomes ``grad_scale_func``; ``None`` clears it.
        ddp_config: The config the chunks were wrapped with.
        align_grad_reduce: Launch each chunk's grad reduce from the schedule once its last
            microbatch's backward is done, instead of from the chunk's own hooks.
        pg_collection: Bound into the default ``finalize_model_grads`` for callers that invoke
            the finalizer themselves. The schedules pass their own groups, which take precedence.
            A finalizer already on the config (such as PEFT's) is kept as is.
        model_config: The config to update; defaults to ``get_model_config(model[0])``.
    """
    config = model_config if model_config is not None else get_model_config(model[0])
    config.grad_scale_func = optimizer.scale_loss if optimizer is not None else None
    # MFSDP v2 always reduces gradients during backward -- that is how FSDP shards them --
    # and defers only the DP-outer axis to the last microbatch, so it needs no_sync_func to
    # know which backward that is. Without it every backward finalizes that axis, the
    # accumulation buffer is dropped, and only the last microbatch's gradient survives.
    # DDP and MFSDP v1 instead reduce during backward only when overlap_grad_reduce is on,
    # so without that flag there is nothing for no_sync to suppress.
    if isinstance(model[0], FullyShardedDataParallelV2) or (
        isinstance(model[0], (FullyShardedDataParallelV1, DDP)) and ddp_config.overlap_grad_reduce
    ):
        assert config.no_sync_func is None, (
            'When overlap_grad_reduce is True, config.no_sync_func must be None; '
            'a custom no_sync_func is not supported when overlapping grad-reduce'
        )
        config.no_sync_func = _per_chunk(model, "no_sync")
        if align_grad_reduce:
            config.grad_sync_func = _per_chunk(model, "start_grad_sync")
    if ddp_config.overlap_param_gather and ddp_config.align_param_gather:
        config.param_sync_func = _per_chunk(model, "start_param_sync")
    if config.finalize_model_grads_func is None:
        config.finalize_model_grads_func = (
            finalize_model_grads
            if pg_collection is None
            else partial(finalize_model_grads, pg_collection=pg_collection)
        )
