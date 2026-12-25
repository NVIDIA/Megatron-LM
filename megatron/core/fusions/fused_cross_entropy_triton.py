# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Single-pass online-softmax Triton kernels for vocab-parallel cross entropy.

Replaces the multi-pass max / exp / sum / div forward and target-scatter / scale
backward in ``fused_cross_entropy.py`` with:

- One read-only forward pass over ``[N, V]`` logits (no logits-sized writes or
  FP32 upcast copy), computing row maximum, shifted log-sum-exp, target logit,
  and optional per-row argmax in FP32 registers.
- One in-place backward pass over ``[N, V]`` logits computing
  ``(exp((x - row_max) - log_sum) - 1_{j == target}) * grad_output`` directly
  into the logits storage in its original dtype.
"""

from typing import Optional, Tuple, Union
from unittest.mock import MagicMock

import torch

from megatron.core.tensor_parallel.utils import VocabUtility
from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

if not HAVE_TRITON:
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()

_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _select_block_v(vocab_size: int) -> Tuple[int, int]:
    """Choose vocab tile size and warp count for cross-entropy kernels."""
    block_v = min(4096, max(128, triton.next_power_of_2(vocab_size)))
    num_warps = 8 if block_v >= 2048 else 4
    return block_v, num_warps


@triton.jit
def _cross_entropy_fwd_kernel(  # pragma: no cover
    logits_ptr,
    target_ptr,
    out_max_ptr,
    out_sum_or_loss_ptr,
    out_target_or_log_sum_ptr,
    out_argmax_ptr,
    vocab_size,
    vocab_start,
    vocab_end,
    BLOCK_V: tl.constexpr,
    TP_SINGLE: tl.constexpr,
    COMPUTE_ARGMAX: tl.constexpr,
):
    row_id = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row_id * vocab_size

    row_max = -float("inf")
    row_sum = 0.0
    best_idx = tl.zeros((), dtype=tl.int64)

    col_offsets = tl.arange(0, BLOCK_V)
    for col_start in range(0, vocab_size, BLOCK_V):
        cols = col_start + col_offsets
        mask = cols < vocab_size
        x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        tile_max = tl.max(x, axis=0)
        if COMPUTE_ARGMAX:
            tile_argmax = tl.argmax(x, axis=0, tie_break_left=True).to(tl.int64) + col_start
            is_better = (tile_max > row_max) | (col_start == 0)
            best_idx = tl.where(is_better, tile_argmax, best_idx)
        new_max = tl.maximum(row_max, tile_max)
        # Guard all-(-inf) tiles so -inf - (-inf) never poisons row_sum with NaN.
        has_valid_max = new_max > -float("inf")
        safe_max = tl.where(has_valid_max, new_max, 0.0)
        scale = tl.where(row_sum > 0.0, tl.math.exp(row_max - safe_max), 0.0)
        tile_exp = tl.where(mask & has_valid_max, tl.math.exp(x - safe_max), 0.0)
        row_sum = row_sum * scale + tl.sum(tile_exp, axis=0)
        row_max = new_max

    t = tl.load(target_ptr + row_id).to(tl.int64)
    in_bounds = (t >= vocab_start) & (t < vocab_end)
    local_t = tl.where(in_bounds, t - vocab_start, 0)
    target_logit = tl.load(row_ptr + local_t, mask=in_bounds, other=0.0).to(tl.float32)

    tl.store(out_max_ptr + row_id, row_max)
    if TP_SINGLE:
        log_sum = tl.math.log(row_sum)
        shifted_target = target_logit - row_max
        loss = tl.where(in_bounds, log_sum - shifted_target, log_sum)
        tl.store(out_target_or_log_sum_ptr + row_id, log_sum)
        tl.store(out_sum_or_loss_ptr + row_id, loss)
    else:
        tl.store(out_sum_or_loss_ptr + row_id, row_sum)
        tl.store(out_target_or_log_sum_ptr + row_id, target_logit)

    if COMPUTE_ARGMAX:
        tl.store(out_argmax_ptr + row_id, best_idx + vocab_start)


@triton.jit
def _cross_entropy_bwd_kernel(  # pragma: no cover
    logits_ptr,
    grad_in_ptr,
    row_max_ptr,
    log_sum_ptr,
    grad_out_ptr,
    target_ptr,
    vocab_size,
    vocab_start,
    vocab_end,
    BLOCK_V: tl.constexpr,
):
    row_id = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    cols = col_block * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = cols < vocab_size

    row_max = tl.load(row_max_ptr + row_id).to(tl.float32)
    log_sum = tl.load(log_sum_ptr + row_id).to(tl.float32)
    g = tl.load(grad_out_ptr + row_id).to(tl.float32)
    t = tl.load(target_ptr + row_id).to(tl.int64)
    in_bounds = (t >= vocab_start) & (t < vocab_end)
    local_t = t - vocab_start

    offset = row_id * vocab_size + cols
    x = tl.load(logits_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    # Subtract row_max before log_sum so large common logit offsets cancel accurately.
    p = tl.math.exp((x - row_max) - log_sum)
    is_target = in_bounds & (cols == local_t)
    dx = tl.where(is_target, p - 1.0, p) * g
    tl.store(grad_in_ptr + offset, dx.to(grad_in_ptr.dtype.element_ty), mask=mask)


def can_use_triton_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> bool:
    """Return True if the fused 1-pass Triton cross-entropy kernels can handle these inputs."""
    return (
        HAVE_TRITON
        and logits.is_cuda
        and target.is_cuda
        and logits.is_contiguous()
        and logits.dtype in _SUPPORTED_DTYPES
        and logits.dim() >= 2
        and logits.numel() > 0
    )


def _triton_cross_entropy_forward(
    logits: torch.Tensor, target: torch.Tensor, tp_group, return_argmax: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, Optional[torch.Tensor]]:
    """Run the 1-pass online-softmax forward and any TP reductions."""
    vocab_size = logits.size(-1)
    n_rows = logits.numel() // vocab_size
    target_1d = target.reshape(-1).contiguous()
    logits_2d = logits.view(n_rows, vocab_size)

    tp_size = tp_group.size()
    tp_rank = tp_group.rank()
    vocab_start, vocab_end = VocabUtility.vocab_range_from_per_partition_vocab_size(
        vocab_size, tp_rank, tp_size
    )
    tp_single = tp_size == 1
    block_v, num_warps = _select_block_v(vocab_size)

    out_max = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
    out_sum_or_loss = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
    out_target_or_log_sum = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
    out_argmax = (
        torch.empty(n_rows, dtype=torch.int64, device=logits.device) if return_argmax else target_1d
    )

    _cross_entropy_fwd_kernel[(n_rows,)](
        logits_2d,
        target_1d,
        out_max,
        out_sum_or_loss,
        out_target_or_log_sum,
        out_argmax,
        vocab_size,
        vocab_start,
        vocab_end,
        BLOCK_V=block_v,
        TP_SINGLE=tp_single,
        COMPUTE_ARGMAX=return_argmax,
        num_warps=num_warps,
    )

    if tp_single:
        loss = out_sum_or_loss.view_as(target)
        argmax = out_argmax.view_as(target) if return_argmax else None
        return loss, out_max, out_target_or_log_sum, vocab_start, vocab_end, argmax

    local_max = out_max
    global_max = local_max.clone()
    torch.distributed.all_reduce(global_max, op=torch.distributed.ReduceOp.MAX, group=tp_group)

    in_bounds = (target_1d >= vocab_start) & (target_1d < vocab_end)
    shifted_target_logit = torch.where(in_bounds, out_target_or_log_sum - global_max, 0.0)
    rescaled_sum_exp = torch.where(
        out_sum_or_loss > 0.0, out_sum_or_loss * torch.exp(local_max - global_max), 0.0
    )
    packed = torch.cat((shifted_target_logit, rescaled_sum_exp))
    torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM, group=tp_group)
    global_target_logit, global_sum_exp = torch.split(packed, n_rows)

    log_global_sum = torch.log(global_sum_exp)
    loss = (log_global_sum - global_target_logit).view_as(target)

    argmax = None
    if return_argmax:
        all_max = [torch.empty_like(local_max) for _ in range(tp_size)]
        all_idx = [torch.empty_like(out_argmax) for _ in range(tp_size)]
        torch.distributed.all_gather(all_max, local_max, group=tp_group)
        torch.distributed.all_gather(all_idx, out_argmax, group=tp_group)
        stacked_max = torch.stack(all_max, dim=-1)
        stacked_idx = torch.stack(all_idx, dim=-1)
        best_rank = torch.argmax(stacked_max, dim=-1, keepdim=True)
        argmax = torch.gather(stacked_idx, -1, best_rank).squeeze(-1).view_as(target)

    return loss, global_max, log_global_sum, vocab_start, vocab_end, argmax


def _triton_cross_entropy_backward(
    logits: torch.Tensor,
    row_max: torch.Tensor,
    log_sum: torch.Tensor,
    grad_output: torch.Tensor,
    target: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
) -> torch.Tensor:
    """Compute cross-entropy logits gradient in a single in-place Triton pass."""
    vocab_size = logits.size(-1)
    n_rows = logits.numel() // vocab_size
    grad_out_1d = grad_output.reshape(-1).contiguous()
    target_1d = target.reshape(-1).contiguous()
    grad_input = logits if logits.is_contiguous() else torch.empty_like(logits)
    block_v, num_warps = _select_block_v(vocab_size)
    grid = (n_rows, triton.cdiv(vocab_size, block_v))
    _cross_entropy_bwd_kernel[grid](
        logits.view(n_rows, vocab_size),
        grad_input.view(n_rows, vocab_size),
        row_max,
        log_sum,
        grad_out_1d,
        target_1d,
        vocab_size,
        vocab_start,
        vocab_end,
        BLOCK_V=block_v,
        num_warps=num_warps,
    )
    return grad_input


class _TritonVocabParallelCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vocab_parallel_logits, target, tp_group, return_argmax=False):
        """Compute vocab-parallel cross-entropy loss (and optional argmax) via 1-pass Triton."""
        loss, row_max, log_sum, vocab_start, vocab_end, argmax = _triton_cross_entropy_forward(
            vocab_parallel_logits, target, tp_group, return_argmax
        )
        ctx.vocab_start = vocab_start
        ctx.vocab_end = vocab_end
        ctx.save_for_backward(vocab_parallel_logits, row_max, log_sum, target)
        if return_argmax:
            ctx.mark_non_differentiable(argmax)
            return loss, argmax
        return loss

    @staticmethod
    def backward(ctx, *grad_outputs):
        """Compute input logit gradients in place using the saved row maximum and log-sum-exp."""
        grad_output = grad_outputs[0]
        vocab_parallel_logits, row_max, log_sum, target = ctx.saved_tensors
        grad_input = _triton_cross_entropy_backward(
            vocab_parallel_logits,
            row_max,
            log_sum,
            grad_output,
            target,
            ctx.vocab_start,
            ctx.vocab_end,
        )
        return grad_input, None, None, None


def triton_vocab_parallel_cross_entropy(
    vocab_parallel_logits: torch.Tensor, target: torch.Tensor, tp_group, return_argmax: bool = False
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Run 1-pass online-softmax Triton vocab-parallel cross entropy.

    Overwrites ``vocab_parallel_logits`` in place during backward (matching the
    contract of ``fused_vocab_parallel_cross_entropy``), while keeping forward
    strictly read-only over logits.
    """
    return _TritonVocabParallelCrossEntropy.apply(
        vocab_parallel_logits, target, tp_group, return_argmax
    )
