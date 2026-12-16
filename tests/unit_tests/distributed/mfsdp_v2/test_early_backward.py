# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""MFSDP v2 with MTP-style early backward (``mtp_loss_early_backward``)."""

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
    Placements,
    fully_shard,
    fully_shard_context,
    fully_shard_optimizer,
)


class _InjectGrad(torch.autograd.Function):
    """Pass ``output`` through and hand a precomputed gradient to ``head_hidden``."""

    @staticmethod
    def forward(ctx, output, head_hidden, head_grad):
        ctx.save_for_backward(head_grad)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (head_grad,) = ctx.saved_tensors
        return grad_output, head_grad, None


class TinyMTP(nn.Module):
    """A main head plus MTP depths that share the output layer.

    With ``early_backward`` each MTP head runs its own backward inside forward, on a detached
    input, like ``mtp_loss_early_backward``; its input gradient re-enters the main backward.
    """

    def __init__(self, width: int, vocab_size: int, num_depths: int, early_backward: bool):
        super().__init__()
        self.num_depths = num_depths
        self.early_backward = early_backward
        self.embedding = nn.Embedding(vocab_size, width)
        self.proj = nn.Linear(2 * width, width, bias=False)
        self.norm = nn.LayerNorm(width, bias=False)
        self.output = nn.Linear(width, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return the loss that still needs a backward call."""
        seq = token_ids.size(1) - self.num_depths - 1
        hidden = self.embedding(token_ids[:, :seq])
        main_loss = nn.functional.cross_entropy(
            self.output(hidden).flatten(0, 1), token_ids[:, 1 : seq + 1].flatten()
        )
        mtp_loss = hidden.new_zeros(())
        for depth in range(1, self.num_depths + 1):
            emb = self.embedding(token_ids[:, depth : depth + seq])
            hidden = self.norm(self.proj(torch.cat((emb, hidden), dim=-1)))
            targets = token_ids[:, depth + 1 : depth + 1 + seq].flatten()
            if self.early_backward:
                head_input = hidden.detach().requires_grad_(True)
                loss = nn.functional.cross_entropy(self.output(head_input).flatten(0, 1), targets)
                loss.backward()
                hidden = _InjectGrad.apply(hidden, hidden, head_input.grad)
            else:
                loss = nn.functional.cross_entropy(self.output(hidden).flatten(0, 1), targets)
                mtp_loss = mtp_loss + loss
        # The last depth's hidden state carries the injected gradients into the main backward.
        return main_loss + mtp_loss + hidden.sum() * 0


@pytest.mark.parametrize("num_microbatches", [1, 3])
def test_early_backward_matches_deferred_backward(distributed_setup, num_microbatches):
    """MTP heads that back-propagate inside forward must train like deferred heads.

    Like Megatron's schedule, every microbatch but the last only reduces DP-inner gradients.
    """
    device, world_size = distributed_setup.device, distributed_setup.world_size
    width, vocab_size, num_depths = 4 * world_size, 8 * world_size, 3
    mesh = init_device_mesh(device.type, (world_size,))
    torch.manual_seed(7 + distributed_setup.rank)
    token_ids = torch.randint(vocab_size, (2, 4 + num_depths + 1), device=device)
    placements = Placements(
        dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)]
    )

    def train(early_backward: bool) -> dict[str, torch.Tensor]:
        torch.manual_seed(1234)
        model = TinyMTP(width, vocab_size, num_depths, early_backward).to(device)
        context = FsdpContext(device=device)
        with fully_shard_context(context):
            fully_shard(model, mesh=mesh, placements=placements)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        fully_shard_optimizer(optimizer)
        for _ in range(2):
            optimizer.zero_grad()
            for _ in range(num_microbatches - 1):
                with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_INNER_ONLY):
                    model(token_ids).backward()
            model(token_ids).backward()
            optimizer.step()
        return {name: p.detach().clone() for name, p in model.named_parameters()}

    deferred = train(early_backward=False)
    early = train(early_backward=True)
    for name, expected in deferred.items():
        torch.testing.assert_close(early[name], expected, msg=lambda m: f"{name}: {m}")
