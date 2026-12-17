# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The gradient clip's multiply of Muon matrices folded into the fused Muon step
(``MCORE_MUON_CLIP_FOLD``).

``clip_grad_by_total_norm_fp32`` multiplies every gradient of a chained optimizer in place by
the device coefficient ``min(max_norm / (norm + 1e-6), 1)`` with TE's ``multi_tensor_scale_tensor``
(also when the coefficient is 1), one pass that reads and writes the FP32 gradients; then
``TensorParallelMuon``'s fused step (``MCORE_MUON_FUSED_ELEMENTWISE``) reads each matrix's
gradient again in its momentum pass. With this switch (read once at import, off by default)
the clip leaves the gradients of the matrices of eligible TensorParallelMuon optimizers in
memory as they are and hands the coefficient tensor to their optimizer, per parameter:

* a matrix that takes the fused update has its gradient multiplied in the momentum pass, in
  registers, by the instruction TE's multiply compiles to (``muon_fused._clip_multiply``,
  FMUL.FTZ: subnormal gradients flush to zero as before, also at a coefficient of 1), so its
  momentum, Nesterov value and update are bit-identical;
* a matrix that falls back to Emerging-Optimizers' step gets TE's multiply (the same kernel, on
  its one gradient) right before that step;
* every other gradient of the clip call (Sinkhorn, Adam, matrices of other optimizers) is
  multiplied in the clip as before, by the same coefficient tensor, which is computed once,
  with the clip's operations (``clip_grads.clip_coefficient``).

The coefficient stays on the device (the multiply reads it in stream order), so nothing
synchronizes with the host. Each matrix is multiplied exactly once per step: the optimizer
takes a coefficient off its pending list when it uses it, a new clip replaces the list, and
the step drops what it did not use (a matrix without a gradient), so nothing carries over to a
later step. Afterwards the gradient buffers hold the unclipped Muon gradients; nothing reads
them before the next ``zero_grad_buffer`` or the MXFP8 parameter gather that overwrites them.

Today's clip stays in place (nothing is folded) with ``--log-num-zeros-in-grad`` (it counts the
zeros of the clipped gradients after the clip), with a finite ``grad_norm_skip_threshold`` (a
step skipped after the clip), for decoupled gradients, for a host-float norm (the path without
TE's ``multi_tensor_scale_tensor``), for separate grad-norm groups (their callers clip them
with their own norm, through ``clip_grad_by_total_norm_fp32``), for gradients that are not
plain tensors, and for optimizers other than an exact ``TensorParallelMuon`` with the fused step
(``LayerShardedMuon`` and ``TensorParallelAdaptiveMuon`` have steps of their own).
"""

import math
from typing import Dict, List, Optional

import torch

from megatron.core.env_flags import env_flag
from megatron.core.utils import to_local_if_dtensor

from . import clip_grads, muon_fused
from .clip_grads import multi_tensor_applier

# Read once at import; ChainedOptimizer.step and MegatronOptimizer.clip_grad_norm clip through
# clip_grad_by_total_norm_fp32 below, and TensorParallelMuon's step takes the coefficients.
MUON_CLIP_FOLD = env_flag("MCORE_MUON_CLIP_FOLD", False)

# Per eligible optimizer: {parameter: coefficient tensor} of the clip since its last step.
_PENDING = "_muon_clip_fold_pending"


def clip_grad_by_total_norm_fp32(
    owner, parameters: List[torch.Tensor], max_norm, total_norm, use_decoupled_grad: bool = False
) -> None:
    """``clip_grads.clip_grad_by_total_norm_fp32(parameters, ...)`` for the parameters of the
    Megatron optimizer ``owner``; with ``MCORE_MUON_CLIP_FOLD`` the multiply of the gradients
    of eligible Muon matrices under ``owner`` moves into their optimizer's step."""
    muons = _fold_optimizers(owner, total_norm, use_decoupled_grad) if MUON_CLIP_FOLD else []
    if not muons:
        clip_grads.clip_grad_by_total_norm_fp32(
            parameters, max_norm, total_norm, use_decoupled_grad=use_decoupled_grad
        )
        return
    owned = {
        param: muon for muon in muons for group in muon.param_groups for param in group["params"]
    }
    pending: Dict[object, Dict[torch.Tensor, torch.Tensor]] = {muon: {} for muon in muons}
    clip_coeff = clip_grads.clip_coefficient(max_norm, total_norm)
    kept = []
    for param in parameters:
        grad = param.grad
        if grad is None:
            continue
        assert grad.dtype in [torch.float32, torch.bfloat16]
        muon = owned.get(param)
        if muon is not None and type(grad) is torch.Tensor:
            pending[muon][param] = clip_coeff
        else:
            kept.append(to_local_if_dtensor(grad).detach())
    _scale(kept, clip_coeff)
    for muon, coefficients in pending.items():
        muon.__dict__[_PENDING] = coefficients


def take(optimizer, param) -> Optional[torch.Tensor]:
    """The clip coefficient deferred to ``param``'s update (removed from the pending list), or
    None: then its gradient is already clipped, or clipping is off."""
    pending = optimizer.__dict__.get(_PENDING)
    if not pending:
        return None
    return pending.pop(param, None)


def clip_before_reference_step(optimizer, param) -> None:
    """TE's clip multiply of ``param``'s gradient if it was deferred, for a matrix that takes
    Emerging-Optimizers' step, which reads the gradient from memory."""
    clip_coeff = take(optimizer, param)
    if clip_coeff is not None and param.grad is not None:
        _scale([param.grad.detach()], clip_coeff)


def clip_all_pending(optimizer) -> None:
    """TE's clip multiply of every deferred gradient of ``optimizer``: for a step that does not
    take the coefficients matrix by matrix (the fused path switched off after the clip)."""
    pending = optimizer.__dict__.pop(_PENDING, None)
    by_coefficient: Dict[int, list] = {}
    for param, clip_coeff in (pending or {}).items():
        if param.grad is not None:
            by_coefficient.setdefault(id(clip_coeff), [clip_coeff, []])[1].append(
                param.grad.detach()
            )
    for clip_coeff, grads in by_coefficient.values():
        _scale(grads, clip_coeff)


def drop_pending(optimizer) -> None:
    """Forget the coefficients the step did not take (parameters without a gradient)."""
    optimizer.__dict__.pop(_PENDING, None)


def _scale(grads: List[torch.Tensor], clip_coeff: torch.Tensor) -> None:
    """``grads *= clip_coeff`` in place with TE's kernel, as ``clip_grad_by_total_norm_fp32``."""
    if not grads:
        return
    dummy_overflow_buf = torch.zeros(1, dtype=torch.int, device='cuda')
    multi_tensor_applier(
        clip_grads.multi_tensor_scale_tensor_impl, dummy_overflow_buf, [grads, grads], clip_coeff
    )


def _fold_optimizers(owner, total_norm, use_decoupled_grad: bool) -> list:
    """The eligible Muon optimizers under ``owner`` (nested chains included), or [] when this
    clip must stay as it is."""
    config = getattr(owner, "config", None)
    if (
        config is None
        or use_decoupled_grad
        or not isinstance(total_norm, torch.Tensor)
        or clip_grads.multi_tensor_scale_tensor_impl is None
        or getattr(config, "log_num_zeros_in_grad", False)
        or math.isfinite(getattr(config, "grad_norm_skip_threshold", math.inf))
    ):
        return []
    return list(_muon_optimizers(owner))


def _muon_optimizers(optimizer):
    """Walk ChainedOptimizer / LayerWiseDistributedOptimizer children down to the torch
    optimizers of Float16 / FP32 wrappers; yield those whose fused step takes a coefficient."""
    children = getattr(optimizer, "chained_optimizers", None)
    if children is not None:
        for child in children:
            yield from _muon_optimizers(child)
        return
    inner = getattr(optimizer, "optimizer", None)
    if inner is not None and _eligible(inner):
        yield inner


def _eligible(optimizer) -> bool:
    """An exact TensorParallelMuon whose step dispatches to the fused path."""
    from .emerging_optimizers import TensorParallelMuon

    return (
        type(optimizer) is TensorParallelMuon
        and "step" not in vars(optimizer)
        and muon_fused.MUON_FUSED_ELEMENTWISE
        and muon_fused.HAVE_TRITON
        and optimizer._fused_elementwise_optimizer_ok()
    )
