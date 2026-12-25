# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Selected student log probabilities for offline top-k distillation."""

import torch
import torch.distributed as dist
import torch.distributed.nn as dist_nn
from torch import Tensor

from megatron.core.jit import jit_fuser


@jit_fuser
def _shift(logits: Tensor, maximum: Tensor) -> Tensor:
    """Combine the fp32 conversion and subtraction, leaving exp and sum to PyTorch."""
    return logits.float() - maximum


def _blocks(logits: Tensor):
    # Tiny tail blocks can trigger a different CUDA sum reduction order on wide
    # shards. Balance chunks so each has at least 1024 rows when possible.
    length, batch, _ = logits.shape
    count = min(length, length * batch // 1024) or 1
    for i in range(count):
        yield slice(i * length // count, (i + 1) * length // count)


class _SparseLogProbs(torch.autograd.Function):
    """Normalize the full vocabulary while retaining only the original student logits."""

    @staticmethod
    def forward(ctx, logits: Tensor, indices: Tensor, tp_size: int, tp_group):
        """Shift and sum one sequence block at a time, with two small TP reductions."""
        maximum = logits.amax(dim=-1, keepdim=True).float()
        if tp_size > 1:
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=tp_group)
        sums = torch.empty_like(maximum)
        for rows in _blocks(logits):
            sums[rows] = _shift(logits[rows], maximum[rows]).exp_().sum(dim=-1, keepdim=True)
        if tp_size > 1:
            dist.all_reduce(sums, group=tp_group)

        ctx.save_for_backward(logits, maximum, sums, indices)
        ctx.tp_size = tp_size
        ctx.tp_group = tp_group
        return logits.gather(-1, indices).float() - maximum - sums.log()

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        """Apply the adjoint of the sum all-reduce and combine both terms before narrowing."""
        logits, maximum, sums, indices = ctx.saved_tensors
        if torch.is_grad_enabled():
            # For higher derivatives, reconstruct the differentiable partition sum.
            sums = (logits.float() - maximum).exp().sum(-1, keepdim=True)
            if ctx.tp_size > 1:
                sums = dist_nn.functional.all_reduce(sums, group=ctx.tp_group)

        grad_sum = torch.empty_like(sums)
        for rows in _blocks(logits):
            # Preserve gather backward's vocabulary reduction order. Summing only
            # k values changes the rounding of near-cancelling ghost gradients.
            sparse = torch.zeros_like(logits[rows], dtype=torch.float32)
            sparse.scatter_add_(-1, indices[rows], grad_output[rows])
            grad_sum[rows] = sparse.sum(-1, keepdim=True)
            del sparse
        grad_sum = -grad_sum / sums
        if ctx.tp_size > 1:
            grad_sum = dist_nn.functional.all_reduce(grad_sum, group=ctx.tp_group)

        grad_input = torch.empty_like(logits)
        for rows in _blocks(logits):
            grad = _shift(logits[rows], maximum[rows]).exp_()
            if torch.is_grad_enabled():
                grad = grad * grad_sum[rows]
            else:
                grad.mul_(grad_sum[rows])
            grad.scatter_add_(-1, indices[rows], grad_output[rows])
            grad_input[rows] = grad
            del grad
        return grad_input, None, None, None


def sparse_logprobs(
    logits: Tensor, indices: Tensor, tp_size: int, tp_group: dist.ProcessGroup | None
) -> Tensor:
    """Return fp32 log probabilities at local top-k indices on a vocabulary shard.

    Logits have shape [sequence, batch, vocab / tp], indices [sequence, batch, k].
    Nonlocal slots must have a valid placeholder index and be masked by the caller.
    """
    return _SparseLogProbs.apply(logits, indices, tp_size, tp_group)
