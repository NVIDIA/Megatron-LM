# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Vocab-parallel cross entropy on single-pass CuTe DSL kernels.

The native fused cross entropy reads the fp32 logits four times in its forward (row max,
in-place ``exp(x - max)``, its row sum, in-place division) and once more in its backward.
Here the forward reads them once and leaves them unmodified, and the backward writes
``(softmax - onehot) * grad_output`` over them in one read and write
(``cute_dsl_cross_entropy_kernels``). The tensor-parallel reductions are the native ones on
``[rows]`` vectors, so any TP size works.

Selected by ``cross_entropy_fusion_impl='cute_dsl'``. Logits the kernels cannot take (not
fp32, or rows that are not 16-byte vectors), or a GPU older than SM100, fall back to the
native fused cross entropy with one warning.
"""

from __future__ import annotations

import logging
from functools import cache
from types import ModuleType

import torch

from megatron.core import parallel_state
from megatron.core.ops.loss.fused_cross_entropy import fused_vocab_parallel_cross_entropy
from megatron.core.tensor_parallel.utils import VocabUtility
from megatron.core.utils import log_on_each_pipeline_stage

logger = logging.getLogger(__name__)

_FLAG = "--cross-entropy-fusion-impl cute_dsl"
_warned_layouts: set = set()
_engaged = False


def _log_engaged() -> None:
    """Log, once per process, that the kernels ran: on the first rank of each pipeline stage
    that computes a loss (rank 0 without pipeline parallelism), or here without model-parallel
    state. WARNING, so it shows in runs that hide INFO."""
    global _engaged
    if _engaged:
        return
    _engaged = True
    msg = "%s: the cross entropy runs on the single-pass CuTe DSL kernels."
    if parallel_state.model_parallel_is_initialized():
        log_on_each_pipeline_stage(logger, logging.WARNING, msg, _FLAG)
    else:
        logger.warning(msg, _FLAG)


@cache
def _kernels() -> ModuleType | None:
    """The kernel module, or None (with one warning) on a GPU older than SM100."""
    major, minor = torch.cuda.get_device_capability()
    if major < 10:
        logger.warning(
            "%s needs an SM100 or newer GPU, found SM%d%d; using the native fused cross "
            "entropy.",
            _FLAG,
            major,
            minor,
        )
        return None
    from megatron.core.ops.loss import cute_dsl_cross_entropy_kernels

    return cute_dsl_cross_entropy_kernels


class _CuteDslVocabParallelCrossEntropy(torch.autograd.Function):
    """``_VocabParallelCrossEntropy`` on the single-pass kernels, fp32 logits only.

    The forward saves the unmodified logits, in place of the softmax the native path
    overwrites them with, so no logits-sized buffer is added. The backward writes the
    gradient over them in place and returns that buffer.
    """

    @staticmethod
    def forward(ctx, vocab_parallel_logits, target, tp_group, kernels):
        """Per-token loss ``log(sum(exp(logits))) - logits[target]``, shaped like target."""
        vocab_start_index, vocab_end_index = VocabUtility.vocab_range_from_per_partition_vocab_size(
            vocab_parallel_logits.size()[-1], tp_group.rank(), tp_group.size()
        )
        target_mask = ((target < vocab_start_index) | (target >= vocab_end_index)).reshape(-1)
        masked_target_1d = (
            (target - vocab_start_index).reshape(-1).masked_fill(target_mask, 0).to(torch.int32)
        )

        logits_max, sum_exp_logits, target_logits = kernels.fwd_stats(
            vocab_parallel_logits, masked_target_1d
        )
        local_max = logits_max.clone()
        torch.distributed.all_reduce(logits_max, op=torch.distributed.ReduceOp.MAX, group=tp_group)
        sum_exp_logits = sum_exp_logits * torch.exp(local_max - logits_max)
        predicted_logits = (target_logits - logits_max).masked_fill_(target_mask, 0.0)

        predicted_logits_sum_exp_logits = torch.cat((predicted_logits, sum_exp_logits))
        torch.distributed.all_reduce(
            predicted_logits_sum_exp_logits, op=torch.distributed.ReduceOp.SUM, group=tp_group
        )
        predicted_logits, sum_exp_logits = torch.split(
            predicted_logits_sum_exp_logits, logits_max.numel()
        )
        log_sum_exp_logits = torch.log(sum_exp_logits)
        loss = (log_sum_exp_logits - predicted_logits).view_as(target)

        ctx.kernels = kernels
        ctx.save_for_backward(
            vocab_parallel_logits, log_sum_exp_logits + logits_max, target_mask, masked_target_1d
        )
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        """``(softmax - onehot) * grad_output``, written over the saved logits."""
        logits, lse, target_mask, masked_target_1d = ctx.saved_tensors
        grad_output = grad_output.reshape(-1).float().contiguous()
        coefficient = grad_output.masked_fill(target_mask, 0.0)
        ctx.kernels.bwd_(logits, lse, grad_output, masked_target_1d, coefficient)
        return logits, None, None, None


def cute_dsl_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, tp_group: torch.distributed.ProcessGroup
) -> torch.Tensor:
    """Vocab-parallel cross entropy on the single-pass CuTe DSL kernels.

    Same contract as ``fused_vocab_parallel_cross_entropy``: ``logits`` ``[s, b, vocab/tp]``,
    ``labels`` ``[s, b]``, fp32 per-token loss ``[s, b]``, and ``logits`` are consumed (here
    by the backward, which writes the gradient over them; non-contiguous logits are copied
    first). Logits that are not fp32 with 16-byte rows, or a GPU older than SM100, take
    ``fused_vocab_parallel_cross_entropy`` instead, with one warning naming the reason.

    Args:
        logits: Vocab-parallel logits.
        labels: Global vocabulary ids; ids outside this rank's shard get no one-hot term.
        tp_group: The tensor-parallel group the vocabulary is split over.

    Returns:
        The per-token loss.
    """
    kernels = _kernels()
    if kernels is not None:
        reason = kernels.unsupported_reason(logits)
        if reason is None:
            _log_engaged()
            # The native path cannot view non-contiguous logits as rows either; a copy keeps
            # them on the kernels (the copy, not the input, is then consumed).
            return _CuteDslVocabParallelCrossEntropy.apply(
                logits.contiguous(), labels, tp_group, kernels
            )
        if reason not in _warned_layouts:
            _warned_layouts.add(reason)
            logger.warning("%s: %s; using the native fused cross entropy.", _FLAG, reason)
    return fused_vocab_parallel_cross_entropy(logits, labels, tp_group)
