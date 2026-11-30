# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Training helpers for the standalone MFSDP v2 tests."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
)


@dataclass(frozen=True, kw_only=True)
class MSETrainer:
    """Settings for training parity tests with fixed MSE microbatches.

    Unsharded references can average gradients across ranks and scale the backward
    loss to match FSDP's grad_scale. Reported losses stay unscaled.
    """

    num_steps: int = 5
    set_to_none: bool = True
    reduce_grads: bool = False
    backward_scale: float = 1.0
    finalization_mode: GradientFinalizationMode = GradientFinalizationMode.REDUCE_OUTER_AND_WAIT

    def train(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        microbatches: Sequence[tuple[torch.Tensor, torch.Tensor]],
        *,
        context: FsdpContext,
    ) -> list[torch.Tensor]:
        """Return detached losses, averaging the backward loss over microbatches."""
        losses = []
        num_microbatches = len(microbatches)
        for _ in range(self.num_steps):
            optimizer.zero_grad(set_to_none=self.set_to_none)
            for index, (inputs, targets) in enumerate(microbatches):
                with context.finalize_gradients(
                    mode=(
                        self.finalization_mode
                        if index == num_microbatches - 1
                        else GradientFinalizationMode.SKIP_OUTER
                    )
                ):
                    loss = torch.nn.functional.mse_loss(model(inputs), targets)
                    losses.append(loss.detach())
                    (loss / num_microbatches * self.backward_scale).backward()
            if self.reduce_grads:
                for parameter in model.parameters():
                    dist.all_reduce(parameter.grad, op=dist.ReduceOp.AVG)
            elif self.finalization_mode is GradientFinalizationMode.REDUCE_OUTER:
                context.finish_grad_sync()
            optimizer.step()
        return losses
