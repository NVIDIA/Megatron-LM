# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Training helpers for the MFSDP v2 MCore integration tests."""

import contextlib
from collections.abc import Callable

from torch import Tensor, nn

from megatron.core.distributed.data_parallel_base import _BaseDataParallel
from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import GradientFinalizationMode


# Emulate MCore's training loop without its global state.
# See https://github.com/NVIDIA/Megatron-LM/issues/7223.
def run_forward_backward_on_microbatches(
    model: nn.Module,
    forward_one_microbatch: Callable[[], Tensor],
    *,
    num_microbatches: int = 1,
    loss_scale: float = 1.0,
    delayed_wgrad_compute: Callable[[], None] | None = None,
) -> list[Tensor]:
    """Run a step's microbatches and return detached losses with gradients ready to use.

    Like MCore's schedules, accumulate all but the last microbatch under no_sync,
    then finish gradient synchronization after all backward work, including delayed wgrad.
    Keep the optimizer step separate so tests can inspect gradients or capture it separately.
    """
    losses = []
    sync_context: contextlib.AbstractContextManager[None]
    for index in range(num_microbatches):
        if isinstance(model, _BaseDataParallel) and index < num_microbatches - 1:
            sync_context = model.no_sync()
        elif isinstance(model, FullyShardedDataParallelV2):
            sync_context = model.module.context.finalize_gradients(
                mode=GradientFinalizationMode.REDUCE_OUTER
            )
        else:
            sync_context = contextlib.nullcontext()
        with sync_context:
            loss = forward_one_microbatch()
            (loss * loss_scale).backward()
            if delayed_wgrad_compute is not None:
                delayed_wgrad_compute()
        losses.append(loss.detach())
    if isinstance(model, _BaseDataParallel):
        model.finish_grad_sync()
    return losses
