# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

from typing import Tuple

import torch

from megatron.core.parallel_state import get_tensor_model_parallel_group
from megatron.core.tensor_parallel.utils import VocabUtility
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    is_batch_invariant_mode_enabled,
)
from megatron.core.utils import divide, get_pg_rank, get_pg_size


class VocabParallelCrossEntropy:
    """
    Computes the Cross Entropy Loss splitting the Vocab size across tensor parallel
    ranks. This implementation is used in both fused and unfused cross entropy implementations
    """

    @staticmethod
    def calculate_logits_max(
        vocab_parallel_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Calculates logits_max."""

        vocab_parallel_logits = vocab_parallel_logits.float()
        # Maximum value along vocab dimension across all GPUs.
        logits_max = torch.max(vocab_parallel_logits, dim=-1)[0]

        return vocab_parallel_logits, logits_max

    @staticmethod
    def gather_predicted_logits(
        vocab_parallel_logits: torch.Tensor,
        target: torch.Tensor,
        logits_max: torch.Tensor,
        vocab_start_index: int,
        vocab_end_index: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read-only part of the forward: target mask, local target ids and
        ``logits[target] - logits_max`` (zero for targets owned by other ranks).

        Does not modify ``vocab_parallel_logits``."""

        # Create a mask of valid vocab ids (1 means it needs to be masked).
        target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
        masked_target = target.clone() - vocab_start_index
        masked_target[target_mask] = 0

        # Get predicted-logits = logits[target].
        # For Simplicity, we convert logits to a 2-D tensor with size
        # [*, partition-vocab-size] and target to a 1-D tensor of size [*].
        partition_vocab_size = vocab_parallel_logits.size()[-1]
        logits_2d = vocab_parallel_logits.view(-1, partition_vocab_size)
        masked_target_1d = masked_target.view(-1)
        arange_1d = torch.arange(start=0, end=logits_2d.size()[0], device=logits_2d.device)
        predicted_logits_1d = logits_2d[arange_1d, masked_target_1d] - logits_max.view(-1)
        predicted_logits_1d = predicted_logits_1d.clone().contiguous()
        predicted_logits = predicted_logits_1d.view_as(target)
        predicted_logits[target_mask] = 0.0

        return target_mask, masked_target_1d, predicted_logits

    @staticmethod
    def exp_logits_inplace(vocab_parallel_logits: torch.Tensor, logits_max: torch.Tensor) -> None:
        """In place: ``vocab_parallel_logits <- exp(vocab_parallel_logits - logits_max)``.

        Pointwise only. Kept separate from any reduction over the result so that, when
        compiled, Inductor can keep the mutation in place (see fused_cross_entropy.py)."""

        vocab_parallel_logits.sub_(logits_max.unsqueeze(dim=-1))
        vocab_parallel_logits.exp_()

    @staticmethod
    def calculate_predicted_logits(
        vocab_parallel_logits: torch.Tensor,
        target: torch.Tensor,
        logits_max: torch.Tensor,
        vocab_start_index: int,
        vocab_end_index: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculates predicted logits. ``vocab_parallel_logits`` is overwritten in place
        with exp(logits - logits_max) and returned as ``exp_logits``."""

        target_mask, masked_target_1d, predicted_logits = (
            VocabParallelCrossEntropy.gather_predicted_logits(
                vocab_parallel_logits, target, logits_max, vocab_start_index, vocab_end_index
            )
        )
        VocabParallelCrossEntropy.exp_logits_inplace(vocab_parallel_logits, logits_max)
        exp_logits = vocab_parallel_logits
        sum_exp_logits = exp_logits.sum(dim=-1)

        return target_mask, masked_target_1d, predicted_logits, sum_exp_logits, exp_logits

    @staticmethod
    def reduced_predicted_logits_batch_invariant(
        vocab_parallel_logits: torch.Tensor,
        target: torch.Tensor,
        logits_max: torch.Tensor,
        vocab_start_index: int,
        vocab_end_index: int,
        tp_group,
        batch_invariant_tp_shards=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``calculate_predicted_logits`` plus the TP reductions, under batch-invariant mode.

        The predicted logit is nonzero on one rank only, so the stock all-reduce is exact.
        The sum of exp(logits) uses fixed vocab shards (``batch_invariant_tp_shards``, else
        one per rank), each summed in a fixed order and folded in shard order across TP, so
        the loss does not depend on the batch layout or, with shards, on the TP size.
        """
        # tensor_parallel imports this module while parallel_state/utils are initializing.
        # Load the ordered kernels only when the batch-invariant loss is actually used.
        from megatron.core.ops.loss.vocab_sum import batch_invariant_vocab_sum

        target_mask, masked_target_1d, predicted_logits = (
            VocabParallelCrossEntropy.gather_predicted_logits(
                vocab_parallel_logits, target, logits_max, vocab_start_index, vocab_end_index
            )
        )
        VocabParallelCrossEntropy.exp_logits_inplace(vocab_parallel_logits, logits_max)
        torch.distributed.all_reduce(
            predicted_logits, op=torch.distributed.ReduceOp.SUM, group=tp_group
        )
        world_size = get_pg_size(tp_group)
        local_shards = (
            divide(batch_invariant_tp_shards, world_size) if batch_invariant_tp_shards else 1
        )
        sum_exp_logits = batch_invariant_vocab_sum(vocab_parallel_logits, tp_group, local_shards)
        return (
            target_mask,
            masked_target_1d,
            predicted_logits,
            sum_exp_logits,
            vocab_parallel_logits,
        )

    @staticmethod
    def calculate_cross_entropy_loss(
        exp_logits: torch.Tensor, predicted_logits: torch.Tensor, sum_exp_logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Calculates cross entropy loss."""

        # Loss = log(sum(exp(logits))) - predicted-logit.
        loss = torch.log(sum_exp_logits) - predicted_logits

        # Normalize and optionally smooth logits
        exp_logits.div_(sum_exp_logits.unsqueeze(dim=-1))

        return exp_logits, loss

    @staticmethod
    def prepare_gradient_calculation_operands(
        softmax: torch.Tensor, target_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare gradient calculation operands."""

        # All the inputs have softmax as thier gradient.
        grad_input = softmax
        # For simplicity, work with the 2D gradient.
        partition_vocab_size = softmax.size()[-1]
        grad_2d = grad_input.view(-1, partition_vocab_size)

        # Add the gradient from matching classes.
        arange_1d = torch.arange(start=0, end=grad_2d.size()[0], device=grad_2d.device)

        softmax_update = 1.0 - target_mask.view(-1).float()

        return grad_2d, arange_1d, softmax_update, grad_input

    @staticmethod
    def scale_gradients_inplace(grad_input: torch.Tensor, grad_output: torch.Tensor) -> None:
        """In place: ``grad_input <- grad_input * grad_output``.

        Pointwise only. Kept separate from the target scatter so that, when compiled,
        Inductor can keep the mutation in place (see fused_cross_entropy.py)."""

        grad_input.mul_(grad_output.unsqueeze(dim=-1))

    @staticmethod
    def calculate_gradients(
        grad_2d: torch.Tensor,
        arange_1d: torch.Tensor,
        masked_target_1d: torch.Tensor,
        softmax_update: torch.Tensor,
        grad_input: torch.Tensor,
        grad_output: torch.Tensor,
    ) -> torch.Tensor:
        """Calculates gradients in place in ``grad_input`` (``grad_2d`` is a view of it)."""

        # Scatter over the [s * b] target entries.
        grad_2d[arange_1d, masked_target_1d] -= softmax_update

        # Finally elementwise multiplication with the output gradients.
        VocabParallelCrossEntropy.scale_gradients_inplace(grad_input, grad_output)

        return grad_input


class _VocabParallelCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        vocab_parallel_logits,
        target,
        label_smoothing=0.0,
        tp_group=None,
        batch_invariant_tp_shards=None,
    ):
        """Vocab parallel cross entropy forward function."""

        if tp_group is None:
            tp_group = get_tensor_model_parallel_group()

        vocab_parallel_logits, logits_max = VocabParallelCrossEntropy.calculate_logits_max(
            vocab_parallel_logits
        )
        torch.distributed.all_reduce(logits_max, op=torch.distributed.ReduceOp.MAX, group=tp_group)

        # Get the partition's vocab indices
        get_vocab_range = VocabUtility.vocab_range_from_per_partition_vocab_size
        partition_vocab_size = vocab_parallel_logits.size()[-1]
        rank = get_pg_rank(tp_group)
        world_size = get_pg_size(tp_group)
        vocab_start_index, vocab_end_index = get_vocab_range(partition_vocab_size, rank, world_size)

        if label_smoothing > 0:
            # Sum the shifted logits before the predicted-logit helpers exponentiate them in place.
            shifted_logits = vocab_parallel_logits - logits_max.unsqueeze(dim=-1)
            if is_batch_invariant_mode_enabled():
                # Fold the shifted-logit sum across TP in the same fixed shard order as the
                # batch-invariant exp sum, so it is already reduced below.
                from megatron.core.ops.loss.vocab_sum import batch_invariant_vocab_sum

                local_shards = (
                    divide(batch_invariant_tp_shards, world_size)
                    if batch_invariant_tp_shards
                    else 1
                )
                shifted_logit_sum = batch_invariant_vocab_sum(
                    shifted_logits, tp_group, local_shards
                )
            else:
                shifted_logit_sum = shifted_logits.sum(dim=-1)
            del shifted_logits

        if is_batch_invariant_mode_enabled():
            target_mask, masked_target_1d, predicted_logits, sum_exp_logits, exp_logits = (
                VocabParallelCrossEntropy.reduced_predicted_logits_batch_invariant(
                    vocab_parallel_logits,
                    target,
                    logits_max,
                    vocab_start_index,
                    vocab_end_index,
                    tp_group,
                    batch_invariant_tp_shards,
                )
            )
        else:
            target_mask, masked_target_1d, predicted_logits, sum_exp_logits, exp_logits = (
                VocabParallelCrossEntropy.calculate_predicted_logits(
                    vocab_parallel_logits, target, logits_max, vocab_start_index, vocab_end_index
                )
            )

            # All reduce is needed to get the chunks from other GPUs.
            torch.distributed.all_reduce(
                predicted_logits, op=torch.distributed.ReduceOp.SUM, group=tp_group
            )

            if label_smoothing > 0:
                # Reduce the shifted-logit sum in the same collective as the exp sum.
                reduced_sums = torch.stack((sum_exp_logits, shifted_logit_sum))
                torch.distributed.all_reduce(
                    reduced_sums, op=torch.distributed.ReduceOp.SUM, group=tp_group
                )
                sum_exp_logits, shifted_logit_sum = reduced_sums.unbind(dim=0)
            else:
                torch.distributed.all_reduce(
                    sum_exp_logits, op=torch.distributed.ReduceOp.SUM, group=tp_group
                )

        exp_logits, loss = VocabParallelCrossEntropy.calculate_cross_entropy_loss(
            exp_logits, predicted_logits, sum_exp_logits
        )

        # Smoothing is defined over the full vocabulary, not this rank's partition.
        vocab_size = partition_vocab_size * world_size
        if label_smoothing > 0:
            r"""
            We'd like to assign 1 / (K - 1) probability mass to every index that is not the ground truth.
            = (1 - alpha) * y_gt + alpha * mean(y_{i for i != gt})
            = (1 - alpha) * y_gt + (alpha / (K - 1)) * \sum_{i != gt} y_i
            = ((K - 1) * (1 - alpha) / (K - 1)) * y_gt + (alpha / (K - 1)) * \sum_{i != gt} y_i
            = (K * (1 - alpha) - 1) / (K - 1)) * y_gt  + (alpha / (K - 1)) * \sum_{i} y_i
            = (1 - (alpha * K) / (K - 1)) * y_gt + ( (alpha * K) / (K - 1) ) * \sum_{i} y_i / K
            From: https://github.com/NVIDIA/NeMo/blob/main/nemo/collections/common/losses/smoothed_cross_entropy.py
            """  # pylint: disable=line-too-long
            assert 1.0 > label_smoothing > 0.0
            smoothing = label_smoothing * vocab_size / (vocab_size - 1)

            # mean(log_probs) = mean(logits - logits_max) - log(sum_exp_logits) over the full
            # vocabulary. Unlike log(softmax), this stays finite when probabilities underflow.
            mean_log_probs = shifted_logit_sum / vocab_size - torch.log(sum_exp_logits)
            loss = (1.0 - smoothing) * loss - smoothing * mean_log_probs

        ctx.label_smoothing, ctx.vocab_size = label_smoothing, vocab_size

        # Store softmax, target-mask and masked-target for backward pass.
        ctx.save_for_backward(exp_logits, target_mask, masked_target_1d)

        return loss

    @staticmethod
    def backward(ctx, grad_output):
        """Vocab parallel cross entropy backward function."""

        # Retreive tensors from the forward path.
        softmax, target_mask, masked_target_1d = ctx.saved_tensors
        label_smoothing, vocab_size = ctx.label_smoothing, ctx.vocab_size

        grad_2d, arange_1d, softmax_update, grad_input = (
            VocabParallelCrossEntropy.prepare_gradient_calculation_operands(softmax, target_mask)
        )

        if label_smoothing > 0:
            smoothing = label_smoothing * vocab_size / (vocab_size - 1)
            grad_2d[arange_1d, masked_target_1d] -= (1.0 - smoothing) * softmax_update
            average_grad = 1 / vocab_size
            grad_2d[arange_1d, :] -= smoothing * average_grad

            # Finally elementwise multiplication with the output gradients.
            grad_input.mul_(grad_output.unsqueeze(dim=-1))
        else:
            grad_input = VocabParallelCrossEntropy.calculate_gradients(
                grad_2d, arange_1d, masked_target_1d, softmax_update, grad_input, grad_output
            )

        return grad_input, None, None, None, None


def vocab_parallel_cross_entropy(
    vocab_parallel_logits: torch.Tensor,
    target: torch.Tensor,
    label_smoothing: float = 0.0,
    tp_group: torch.distributed.ProcessGroup | None = None,
    batch_invariant_tp_shards: int | None = None,
) -> torch.Tensor:
    """
    Performs cross entropy loss when logits are split across tensor parallel ranks

    Args:
        vocab_parallel_logits: logits split across tensor parallel ranks
            dimension is [sequence_length, batch_size, vocab_size/num_parallel_ranks]

        target: correct vocab ids of dimseion [sequence_length, micro_batch_size]

        label_smoothing: smoothing factor, must be in range [0.0, 1.0)
                         default is no smoothing (=0.0). The smoothing mass is spread over
                         the full vocabulary across all tensor parallel ranks.

        tp_group: the tensor parallel group over which to all reduce

        batch_invariant_tp_shards: under batch-invariant mode, the fixed vocab shard count
            of the softmax denominator (TransformerConfig.batch_invariant_tp_shards), else one
            shard per rank
    """
    return _VocabParallelCrossEntropy.apply(
        vocab_parallel_logits, target, label_smoothing, tp_group, batch_invariant_tp_shards
    )


def unfused_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    tp_group: torch.distributed.ProcessGroup | None = None,
    batch_invariant_tp_shards: int | None = None,
) -> torch.Tensor:
    """Adapt vocab-parallel cross entropy to the backend target signature.

    Pass the process group by keyword because the kernel's third positional argument
    is ``label_smoothing``.
    """
    return vocab_parallel_cross_entropy(
        logits, labels, tp_group=tp_group, batch_invariant_tp_shards=batch_invariant_tp_shards
    )
