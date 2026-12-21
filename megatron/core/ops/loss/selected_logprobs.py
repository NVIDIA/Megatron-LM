# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Local reductions and gradients for selected-token log probabilities on a vocab shard."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _logsumexp_kernel(logits, lse, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    x = logits + row * width
    lanes = tl.arange(0, BLOCK)
    maxima = tl.full((BLOCK,), -float("inf"), tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + lanes
        values = tl.load(x + cols, cols < width, other=-float("inf")).to(tl.float32)
        maxima = tl.maximum(maxima, values)
    maximum = tl.max(maxima, axis=0)

    # Match the fp32 CUDA log_softmax reduction on wide, aligned rows. Each of
    # 1024 lanes sums groups of four in order, then one element per tail iteration.
    sums = tl.zeros((BLOCK,), tl.float32)
    end = width // (4 * BLOCK) * (4 * BLOCK)
    for start in range(0, end, 4 * BLOCK):
        offsets = start + tl.arange(0, 4 * BLOCK)
        vals = tl.load(x + offsets).to(tl.float32)
        e = libdevice.exp(vals - maximum)
        even, odd = tl.split(tl.reshape(e, (BLOCK, 2, 2)))
        a, c = tl.split(even)
        b, d = tl.split(odd)
        sums = sums + a + b + c + d
    for start in range(end, width, BLOCK):
        cols = start + lanes
        values = tl.load(x + cols, cols < width, other=-float("inf")).to(tl.float32)
        sums += libdevice.exp(values - maximum)
    tl.store(lse + row, maximum + libdevice.log(tl.sum(sums, axis=0)))


@triton.jit
def _backward_kernel(
    logits, lse, target, nonlocal_target, upstream, grad, width, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offsets = row * width + cols
    values = tl.load(logits + offsets, cols < width, other=0.0).to(tl.float32)
    normalizer = tl.load(lse + row)
    label = tl.load(target + row)
    owned = ~tl.load(nonlocal_target + row)
    go = tl.load(upstream + row)
    # Each tile only reads the logits it writes, including when grad aliases logits.
    dx = -libdevice.exp(values - normalizer) * go
    dx = tl.where(cols == label, dx + tl.where(owned, go, 0.0), dx)
    tl.store(grad + offsets, tl.where(go == 0, 0.0, dx), cols < width)


def local_logsumexp(logits: torch.Tensor) -> torch.Tensor:
    """Compute one fp32 normalizer per contiguous row without storing the log-softmax."""
    rows, width = logits.shape
    lse = torch.empty(rows, device=logits.device, dtype=torch.float32)
    with torch.cuda.device(logits.device):
        _logsumexp_kernel[(rows,)](
            logits, lse, width, BLOCK=1024, num_warps=32, enable_fp_fusion=False
        )
    return lse


def selected_logprobs_backward(
    logits: torch.Tensor,
    global_lse: torch.Tensor,
    masked_target: torch.Tensor,
    target_mask: torch.Tensor,
    grad_output: torch.Tensor,
    grad_input: torch.Tensor,
) -> None:
    """Write the local gradient from global log-sum-exp and a masked local target per row."""
    rows, width = logits.shape
    block = 1024
    with torch.cuda.device(logits.device):
        _backward_kernel[(rows, triton.cdiv(width, block))](
            logits,
            global_lse,
            masked_target,
            target_mask,
            grad_output.contiguous(),
            grad_input,
            width,
            BLOCK=block,
            enable_fp_fusion=False,
        )
    # Triton writes bypass PyTorch's version counter. A retained graph must not reuse
    # the saved logits after an in-place backward.
    torch.autograd.graph.increment_version(grad_input)
