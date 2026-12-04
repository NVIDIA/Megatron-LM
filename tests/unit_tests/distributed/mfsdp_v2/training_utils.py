# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Training helpers for the standalone MFSDP v2 tests."""

from collections.abc import Callable, Sequence
from contextlib import nullcontext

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
    context: FsdpContext | None = None,
    num_steps: int = 5,
    set_to_none: bool = True,
    finalization_mode: GradientFinalizationMode = GradientFinalizationMode.REDUCE_OUTER_AND_WAIT,
) -> list[torch.Tensor]:
    """Train on fixed microbatches and return detached, unscaled losses.

    This emulates the training loop a standalone MFSDP user would write outside Megatron.
    Without an FSDP context, average reference gradients after the last microbatch.
    """
    losses = []
    num_microbatches = len(microbatches)
    for _ in range(num_steps):
        optimizer.zero_grad(set_to_none=set_to_none)
        for index, (inputs, targets) in enumerate(microbatches):
            mode = (
                finalization_mode
                if index == num_microbatches - 1
                else GradientFinalizationMode.SKIP_OUTER
            )
            finalization = (
                context.finalize_gradients(mode=mode) if context is not None else nullcontext()
            )
            with finalization:
                loss = loss_fn(model(inputs), targets)
                losses.append(loss.detach())
                (loss / num_microbatches).backward()
        if context is None:
            for parameter in model.parameters():
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.AVG)
        elif finalization_mode is GradientFinalizationMode.REDUCE_OUTER:
            context.finish_grad_sync()
        optimizer.step()
    return losses
