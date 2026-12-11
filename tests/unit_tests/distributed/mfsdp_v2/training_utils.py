# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Training helpers for the standalone MFSDP v2 tests."""

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext

import torch
import torch.distributed as dist
from torch import nn

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
)


def train_model(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    microbatches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = nn.functional.mse_loss,
    fsdp_context: FsdpContext | None = None,
    num_steps: int = 5,
    set_to_none: bool = True,
    finalization_mode: GradientFinalizationMode = GradientFinalizationMode.REDUCE_OUTER_AND_WAIT,
) -> list[torch.Tensor]:
    """Train on fixed microbatches and return detached, unscaled losses.

    This emulates the training loop a standalone MFSDP user would write outside Megatron.
    Without an FSDP context, average reference gradients after the last microbatch.
    """

    def microbatch_context(*, is_last: bool) -> AbstractContextManager:
        if fsdp_context is None:
            return nullcontext()
        mode = finalization_mode if is_last else GradientFinalizationMode.REDUCE_INNER_ONLY
        return fsdp_context.finalize_gradients(mode=mode)

    losses = []
    num_microbatches = len(microbatches)
    for _ in range(num_steps):
        optimizer.zero_grad(set_to_none=set_to_none)
        for index, (inputs, targets) in enumerate(microbatches):
            with microbatch_context(is_last=index == num_microbatches - 1):
                loss = loss_fn(model(inputs), targets)
                losses.append(loss.detach())
                (loss / num_microbatches).backward()
        if fsdp_context is None:
            for parameter in model.parameters():
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.AVG)
        elif finalization_mode is GradientFinalizationMode.REDUCE_OUTER:
            fsdp_context.finish_grad_sync()
        optimizer.step()
    return losses
