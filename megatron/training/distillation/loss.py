# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Student logits capture, sparse top-K KL divergence, and paired-target KD loss."""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.distributed.nn as dist_nn

from megatron.core import parallel_state as mpu
from megatron.core.models.common.language_module.language_module import LanguageModule

from .format.contract import LOGPROB_SENTINEL

# Module-level reference so the training loss can consume logits captured
# from the model's output layer without requiring model-specific attributes.
_ACTIVE_STUDENT_LOGITS_CAPTURE: Optional["StudentLogitsCapture"] = None


def get_student_logits_capture() -> Optional["StudentLogitsCapture"]:
    """Return the active :class:`StudentLogitsCapture` instance, or *None*."""
    return _ACTIVE_STUDENT_LOGITS_CAPTURE


class StudentLogitsCapture:
    """Forward-hook helper that keeps the latest differentiable student logits."""

    def __init__(self):
        self._logits: Optional[torch.Tensor] = None
        self._packed_layout = None
        self._hook_handles: List[Any] = []

    def attach_hooks(self, model: LanguageModule) -> None:
        """Attach forward hooks to the model's output layer.

        ``model`` (or its wrapped ``language_model``) must own ``output_layer``
        (last PP stage).
        """
        lm = getattr(model, "language_model", model)
        handle = lm.output_layer.register_forward_hook(self._capture_logits)
        self._hook_handles.append(handle)

        global _ACTIVE_STUDENT_LOGITS_CAPTURE
        _ACTIVE_STUDENT_LOGITS_CAPTURE = self

    def _capture_logits(self, module: torch.nn.Module, input: Any, output: Any) -> None:
        if not module.training:
            return
        # NOTE: Assumes main head runs after MTP layers, overwriting this value prior to pop().
        logits = output[0] if isinstance(output, tuple) else output
        # CrossEntropyTarget consumes logits in place (e.g., native FP32 CE and TE CE with
        # overwrite_input=True), and topk_kl_div subtracts the row max in place on FP32
        # input. Keep a differentiable copy so neither loss mutates storage needed by the
        # other's forward or backward.
        self._logits = logits.clone()

    def pop(self) -> torch.Tensor:
        """Return captured logits and clear the reference for the next forward."""
        if self._logits is None:
            raise RuntimeError(
                "No student logits were captured for cached-logits KD. "
                "Attach StudentLogitsCapture to the model output layer during setup."
            )
        logits = self._logits
        self._logits = None
        return logits

    def set_packed_layout(self, layout) -> None:
        """Bind the current producer mapping before the microbatch forward."""
        self._packed_layout = layout

    def pop_packed_layout(self):
        """Consume the mapping paired with the captured main-head logits."""
        layout, self._packed_layout = self._packed_layout, None
        return layout

    def remove_hooks(self) -> None:
        """Remove all registered hooks and clear captured state."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        self._logits = None
        self._packed_layout = None


def topk_kl_div(
    student_logits: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    teacher_topk_indices: torch.Tensor,
    tp_size: int,
    tp_rank: int,
    tp_group: dist.ProcessGroup,
    teacher_tail_logprobs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute sparse KL over the retained entries and a residual-mass ghost bucket.

    The teacher's ghost bucket is ``teacher_tail_logprobs`` (``[S, B]``) when given,
    else derived from the retained log-probs.
    """
    student_logits = student_logits.float()
    teacher_topk_logprobs = teacher_topk_logprobs.float()

    # ---- TP-aware student softmax / log-softmax ----
    logits_max, _ = student_logits.max(dim=-1, keepdim=True)
    if tp_size > 1:
        dist.all_reduce(logits_max, op=dist.ReduceOp.MAX, group=tp_group)
    student_logits = student_logits - logits_max.detach()  # purely for numerical stability

    sum_exp = student_logits.exp().sum(dim=-1, keepdim=True)
    if tp_size > 1:
        sum_exp = dist_nn.functional.all_reduce(sum_exp, op=dist.ReduceOp.SUM, group=tp_group)
    student_logprobs = student_logits - sum_exp.log()

    # ---- Gather student log-probs at teacher's top-K positions (local shard only) ----
    local_vocab_size = student_logits.size(-1)
    offset = local_vocab_size * tp_rank
    mask = (
        (teacher_topk_indices >= offset)
        & (teacher_topk_indices < offset + local_vocab_size)
        & (teacher_topk_logprobs != LOGPROB_SENTINEL)
    )
    # Clamp out-of-range indices to avoid index errors; their contributions are zeroed by the mask
    teacher_local_indices = (teacher_topk_indices - offset).clamp(0, local_vocab_size - 1)
    # In TP > 1, may contain duplicate values due to clamping above, so they are masked downstream
    student_topk_logprobs = torch.gather(student_logprobs, -1, teacher_local_indices)

    # ---- Add a "ghost" token containing sum of non-top-K probabilities to both student and teacher ----
    eps = 1e-8
    student_topk_logprobs_exp = (
        student_topk_logprobs.exp() * mask
    )  # don't sum duplicate indices if any
    student_topk_exp_sum = student_topk_logprobs_exp.sum(dim=-1, keepdim=True)
    if tp_size > 1:
        student_topk_exp_sum = dist_nn.functional.all_reduce(
            student_topk_exp_sum, op=dist.ReduceOp.SUM, group=tp_group
        )
    student_residual = torch.log((1.0 - student_topk_exp_sum).clamp(min=eps))
    if teacher_tail_logprobs is not None:
        teacher_residual = teacher_tail_logprobs.float().unsqueeze(-1)
    else:
        teacher_residual = torch.log(
            (1.0 - teacher_topk_logprobs.exp().sum(dim=-1, keepdim=True)).clamp(min=eps)
        )
    student_topk_logprobs = torch.cat([student_topk_logprobs, student_residual], dim=-1)
    teacher_topk_logprobs = torch.cat([teacher_topk_logprobs, teacher_residual], dim=-1)
    mask = torch.cat([mask, mask.new_full((*mask.shape[:-1], 1), float(tp_rank == 0))], dim=-1)

    # ---- Sparse KL divergence (summed over top-K dimension) ----
    kl_div = teacher_topk_logprobs.exp() * (teacher_topk_logprobs - student_topk_logprobs)
    kl_loss = torch.sum(mask * kl_div, dim=-1)

    return kl_loss.transpose(0, 1).contiguous()  # [S, B] -> [B, S]


def masked_loss_sum(losses: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """Apply a (possibly fractional) loss mask to unreduced per-token losses."""
    return torch.sum(losses.reshape(-1).float() * loss_mask.reshape(-1).float())


def lm_loss_and_report(
    loss_mask: torch.Tensor, output_tensor: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Return the masked LM loss, its token count, and the initial loss report."""
    loss_lm = masked_loss_sum(output_tensor, loss_mask)
    num_tokens = loss_mask.sum().clone().detach().to(torch.int)
    report = {'lm loss': torch.cat([loss_lm.clone().detach().view(1), num_tokens.view(1)])}
    return loss_lm, num_tokens, report


def add_kd_loss(
    loss_lm: torch.Tensor,
    num_tokens: torch.Tensor,
    report: Dict[str, torch.Tensor],
    kd_per_token: torch.Tensor,
    loss_mask: torch.Tensor,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Reduce per-token sparse KD over TP, blend it with the LM loss, and report both.

    Shared by paired-input replay (V3) and legacy cached-logits KD (V1/V2), which
    differ only in where the teacher targets come from.
    """
    loss_kd = masked_loss_sum(kd_per_token, loss_mask)
    # Each TP rank holds the KD contribution of its vocabulary shard.
    dist.all_reduce(loss_kd, group=mpu.get_tensor_model_parallel_group())
    report["logits distillation loss"] = torch.cat(
        [loss_kd.clone().detach().view(1), num_tokens.view(1)]
    )
    loss_total = (1 - alpha) * loss_lm + alpha * loss_kd
    report["total loss"] = torch.cat([loss_total.clone().detach().view(1), num_tokens.view(1)])
    return loss_total, num_tokens, report


def replay_loss(loss_mask: Any, output_tensor: Any, *, model: Any = None, alpha: float) -> tuple:
    """Loss callback for ``forward_step``: pair this forward's staged targets with it.

    The schedule computes the loss right after the model call that captured the student
    logits, before the next microbatch stages its targets.
    """
    from .runtime import take_targets

    return paired_loss(loss_mask, output_tensor, model, take_targets(), alpha=alpha)


def paired_loss(
    loss_mask: Any, output_tensor: Any, model: Any, kd_batch: dict | None, *, alpha: float
) -> tuple:
    """Compute LM/KD loss and reporting for one paired replay microbatch."""
    loss_lm, num_tokens, report = lm_loss_and_report(loss_mask, output_tensor)
    if not model.training:
        return loss_lm, num_tokens, report
    if kd_batch is None:
        raise RuntimeError("Training v3 replay requires targets paired with this forward batch")
    logits = kd_batch["logits"]
    values, indices = kd_batch["values"], kd_batch["indices"]
    if tuple(logits.shape[:2]) != tuple(values.shape[:2]):
        raise ValueError("Student logits do not match their v3 batch's token mapping")
    per_token = topk_kl_div(
        logits,
        values,
        indices,
        mpu.get_tensor_model_parallel_world_size(),
        mpu.get_tensor_model_parallel_rank(),
        mpu.get_tensor_model_parallel_group(),
        teacher_tail_logprobs=kd_batch["tail"],
    )
    return add_kd_loss(loss_lm, num_tokens, report, per_token, loss_mask, alpha)
