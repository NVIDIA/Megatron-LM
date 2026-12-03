# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Gradient clipping."""

from typing import List, Optional, Tuple, Union

import torch
from torch import inf

try:
    from transformer_engine.pytorch.optimizers import (
        multi_tensor_applier,
        multi_tensor_l2norm,
        multi_tensor_scale,
        multi_tensor_scale_tensor,
    )

    l2_norm_impl = multi_tensor_l2norm
    multi_tensor_scale_impl = multi_tensor_scale
    multi_tensor_scale_tensor_impl = multi_tensor_scale_tensor
except ImportError:
    try:
        import amp_C
        from apex.multi_tensor_apply import multi_tensor_applier

        l2_norm_impl = amp_C.multi_tensor_l2norm
        multi_tensor_scale_impl = amp_C.multi_tensor_scale
        multi_tensor_scale_tensor_impl = None
    except ImportError:
        import warnings

        warnings.warn(
            f'Transformer Engine and Apex are not installed. '
            'Falling back to local implementations of multi_tensor_applier, '
            'multi_tensor_l2norm, and multi_tensor_scale'
        )

        from megatron.core.utils import (
            local_multi_tensor_applier,
            local_multi_tensor_l2_norm,
            local_multi_tensor_scale,
        )

        multi_tensor_applier = local_multi_tensor_applier
        l2_norm_impl = local_multi_tensor_l2_norm
        multi_tensor_scale_impl = local_multi_tensor_scale
        multi_tensor_scale_tensor_impl = None

from . import cute_dsl_multi_tensor

l2_norm_impl = cute_dsl_multi_tensor.l2norm_impl(l2_norm_impl)

from ..tensor_parallel import (
    gtp_local_pad_zero_count,
    param_is_not_gtp_duplicate,
    param_is_not_tensor_parallel_duplicate,
)
from ..transformer.module import param_is_not_shared
from ..utils import get_data_parallel_group_if_dtensor, to_local_if_dtensor


def get_grad_norm_fp32(
    grads_for_norm: Union[List[torch.Tensor], torch.Tensor],
    norm_type: Union[int, float] = 2,
    grad_stats_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
) -> float:
    """Calculate the p-norm of gradients in FP32 precision.

    This function is adapted from `torch.nn.utils.clip_grad.clip_grad_norm_`
    and extends it with functionality to handle model-parallel parameters.
    It ensures that the norm is correctly computed and reduced across
    the specified process group (typically the model-parallel group for
    non-distributed optimizers or the entire world for distributed optimizers).

    Args:
        grads_for_norm (Union[List[torch.Tensor], torch.Tensor]): An iterable
            of Tensors or a single Tensor used to calculate the gradient norm.
        norm_type (Union[int, float]): The type of the p-norm to use. Can be
            'inf' for infinity norm. Defaults to 2.
        grad_stats_parallel_group (ProcessGroup, optional): The process group
            used for reducing gradient statistics (e.g., norms and zero counts).

    Returns:
        float: The total norm of the parameters, treated as a single vector.
    """

    if isinstance(grads_for_norm, torch.Tensor):
        grads_for_norm = [grads_for_norm]

    data_parallel_group = None
    for grad in grads_for_norm:
        data_parallel_group = get_data_parallel_group_if_dtensor(grad, data_parallel_group)

    grads_for_norm = [to_local_if_dtensor(grad) for grad in grads_for_norm]

    # Norm parameters.
    norm_type = float(norm_type)
    total_norm = 0.0

    # Calculate norm.
    if norm_type == inf:
        total_norm = max((grad.abs().max() for grad in grads_for_norm), default=torch.tensor(0.0))
        total_norm_cuda = torch.tensor([float(total_norm)], dtype=torch.float, device='cuda')
        # Take max across all data-parallel GPUs if using FSDP and then all model-parallel GPUs.
        if data_parallel_group:
            torch.distributed.all_reduce(
                total_norm_cuda, op=torch.distributed.ReduceOp.MAX, group=data_parallel_group
            )
        torch.distributed.all_reduce(
            total_norm_cuda, op=torch.distributed.ReduceOp.MAX, group=grad_stats_parallel_group
        )
        total_norm = total_norm_cuda[0].item()

    else:
        if norm_type == 2.0:
            total_norm = grad_norm_term_fp32(grads_for_norm)
        else:
            total_norm = torch.zeros(1, dtype=torch.float, device='cuda')
            for grad in grads_for_norm:
                grad_norm = torch.norm(grad, norm_type)
                total_norm += grad_norm**norm_type

        # Sum across all data-parallel GPUs if using FSDP and then all model-parallel GPUs.
        if data_parallel_group:
            torch.distributed.all_reduce(
                total_norm, op=torch.distributed.ReduceOp.SUM, group=data_parallel_group
            )
        torch.distributed.all_reduce(
            total_norm, op=torch.distributed.ReduceOp.SUM, group=grad_stats_parallel_group
        )
        total_norm = finish_grad_norm_fp32(total_norm, norm_type)

    return total_norm


def grad_norm_term_fp32(grads_for_norm: List[torch.Tensor]) -> torch.Tensor:
    """The fp32 [1] term one rank contributes to the L2 grad norm before its all-reduce: the
    ``norm**2`` of the local grads (zero for none)."""
    if not grads_for_norm:
        return torch.zeros(1, dtype=torch.float, device='cuda')
    dummy_overflow_buf = torch.zeros(1, dtype=torch.int, device='cuda')
    # Use apex's multi-tensor applier for efficiency reasons.
    # Multi-tensor applier takes a function and a list of list
    # and performs the operation on that list all in one kernel.
    grad_norm, _ = multi_tensor_applier(
        l2_norm_impl, dummy_overflow_buf, [grads_for_norm], False  # no per-parameter norm
    )
    # Since we will be summing across data parallel groups,
    # we need the pow(norm-type).
    return grad_norm**2.0


def finish_grad_norm_fp32(
    total_norm: torch.Tensor, norm_type: Union[int, float] = 2
) -> Union[torch.Tensor, float]:
    """The p-norm from its all-reduced sum of ``norm**norm_type`` terms (``get_grad_norm_fp32``'s
    last step): a device tensor where the device-scalar clip is available, else a float."""
    if multi_tensor_scale_tensor_impl is not None:
        return total_norm.pow(1.0 / norm_type)
    return total_norm.item() ** (1.0 / norm_type)


def grad_norm_term_and_zeros_fp32(
    grads_for_norm: List[torch.Tensor], num_counted: int
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The two terms one rank contributes to the L2 grad norm and the zero count, from one read.

    Returns ``(norm_term, num_zeros)`` before their all-reduce: the fp32 [1] ``norm**2`` of the
    local grads that ``get_grad_norm_fp32`` sums over its group, and ``num_counted`` minus the
    nonzero elements of the same grads as an int64 [1] (``count_zeros_in_tensors``'s count when
    it counts exactly these elements). Both come from the CuTe DSL norm kernel's single pass over
    the grads; None where it does not cover them (the caller then counts in a pass of its own).
    """
    if not grads_for_norm or any(
        get_data_parallel_group_if_dtensor(grad, None) is not None for grad in grads_for_norm
    ):
        return None
    dummy_overflow_buf = torch.zeros(1, dtype=torch.int, device='cuda')
    fused = cute_dsl_multi_tensor.l2norm_nonzeros(grads_for_norm, dummy_overflow_buf)
    if fused is None:
        return None
    grad_norm, nonzeros = fused
    return grad_norm**2.0, num_counted - nonzeros


def _fp32_grads(
    parameters: Union[List[torch.Tensor], torch.Tensor], use_decoupled_grad: bool
) -> List[torch.Tensor]:
    """The fp32 (or decoupled) gradients of `parameters`, as local tensors."""
    grads = []
    for param in parameters:
        if use_decoupled_grad:
            if hasattr(param, "decoupled_grad") and param.decoupled_grad is not None:
                assert param.decoupled_grad.dtype in [torch.float32, torch.bfloat16]
                grads.append(to_local_if_dtensor(param.decoupled_grad).detach())
        else:
            if param.grad is not None:
                assert param.grad.dtype in [torch.float32, torch.bfloat16]
                grads.append(to_local_if_dtensor(param.grad).detach())
    return grads


def scale_grads_fp32(
    parameters: Union[List[torch.Tensor], torch.Tensor],
    scale: torch.Tensor,
    use_decoupled_grad: bool = False,
) -> None:
    """Multiply the gradients of `parameters` in place by the fp32 device scalar `scale`.

    Args:
        parameters (Union[List[torch.Tensor], torch.Tensor]): Parameters whose gradients
            are scaled.
        scale (torch.Tensor): One-element fp32 CUDA tensor.
        use_decoupled_grad (bool, optional): Whether to read from the
            '.decoupled_grad' attribute instead of the standard '.grad'.
            Defaults to False.
    """
    grads = _fp32_grads(parameters, use_decoupled_grad)
    if not grads:
        return
    assert (
        multi_tensor_scale_tensor_impl is not None
    ), "A device-scalar grad scale needs multi_tensor_scale_tensor."
    dummy_overflow_buf = torch.zeros(1, dtype=torch.int, device='cuda')
    multi_tensor_applier(
        multi_tensor_scale_tensor_impl,
        dummy_overflow_buf,
        [grads, grads],
        scale.to(torch.float32).reshape(1),
    )


def clip_coefficient_fp32(
    max_norm: Union[int, float],
    total_norm: Union[float, torch.Tensor],
    grad_scaling: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The one-element fp32 CUDA tensor the clip multiplies the grads by.

    ``min(max_norm / (total_norm + 1e-6), 1)``, times ``grad_scaling`` when given: a deferred
    fp32 factor the grads have not been multiplied by yet (``total_norm`` already includes it).
    """
    clip_coeff = torch.as_tensor(
        max_norm / (total_norm + 1.0e-6), dtype=torch.float32, device='cuda'
    ).clamp_max(1.0)
    if grad_scaling is not None:
        clip_coeff = clip_coeff * grad_scaling
    return clip_coeff.to(torch.float32).reshape(1)


def clip_grad_by_total_norm_fp32(
    parameters: Union[List[torch.Tensor], torch.Tensor],
    max_norm: Union[int, float],
    total_norm: float,
    use_decoupled_grad: bool = False,
    grad_scaling: Optional[torch.Tensor] = None,
):
    """Clips the gradients of an iterable of parameters in FP32 by total norm.

    Note that the gradients are modified in-place.

    Args:
        parameters (Union[List[torch.Tensor], torch.Tensor]): An iterable of
            Tensors or a single Tensor that will have gradients normalized.
        max_norm (Union[int, float]): The maximum permissible total norm
            of the gradients.
        total_norm (float): The current total norm of the gradients.
        use_decoupled_grad (bool, optional): Whether to read from the
            '.decoupled_grad' attribute instead of the standard '.grad'.
            Defaults to False.
        grad_scaling (torch.Tensor, optional): A deferred fp32 factor the gradients
            have not been multiplied by yet (``total_norm`` already includes it). It is
            folded into the clip scalar, so the one pass applies both. Defaults to None.
    """
    if grad_scaling is not None:
        scale_grads_fp32(
            parameters,
            clip_coefficient_fp32(max_norm, total_norm, grad_scaling),
            use_decoupled_grad,
        )
        return

    grads = _fp32_grads(parameters, use_decoupled_grad)

    # Scale.
    clip_coeff = max_norm / (total_norm + 1.0e-6)
    dummy_overflow_buf = torch.zeros(1, dtype=torch.int, device='cuda')
    if isinstance(clip_coeff, torch.Tensor):
        clip_coeff.clamp_max_(1.0)
        assert (
            multi_tensor_scale_tensor_impl is not None
        ), "clip_coeff is tensor type. But multi_tensor_scale_tensor not available."
        multi_tensor_applier(
            multi_tensor_scale_tensor_impl, dummy_overflow_buf, [grads, grads], clip_coeff
        )
    elif clip_coeff < 1.0:
        multi_tensor_applier(
            multi_tensor_scale_impl, dummy_overflow_buf, [grads, grads], clip_coeff
        )


def _gtp_pad_zero_count(param: torch.Tensor, grad: torch.Tensor) -> int:
    """Structural GTP alignment-padding zeros to exclude from ``grad``'s raw zero count.

    Padding rows are permanent zeros (never written by the wgrad GEMM), not real zero
    gradients, so counting them would inflate GTP's num_zeros relative to non-GTP runs.

    - :class:`~megatron.core.optimizer.distrib_optimizer.DistributedOptimizer`, when it
      byte-slices a GTP shard into DP-optimizer-state fragments, stamps the correction
      explicitly as ``.gtp_pad_zeros``: a fragment alone can't tell whether it overlaps the
      padding tail without the slice offset, which only that optimizer has.
    - Everyone else (``LayerWiseDistributedOptimizer``, which assigns whole params per rank; or
      ``DistributedOptimizer`` at data-parallel size 1) registers the param's own unsliced GTP
      shard directly, which already carries ``.pad_length``/``.group``, so the correction is
      computed here and cached onto ``.gtp_pad_zeros`` -- it's invariant for the param's
      lifetime, so this only runs once.
    """
    pad_zeros = getattr(param, "gtp_pad_zeros", None)
    if pad_zeros is None and grad.numel() == param.numel():
        # Not stamped yet (DistributedOptimizer does this explicitly) -- compute and cache it
        # here so later calls for this param skip straight to the getattr above.
        pad_zeros = param.gtp_pad_zeros = gtp_local_pad_zero_count(param, 0, grad.numel())
    return pad_zeros or 0


def param_grad_counts_toward_num_zeros(
    param: torch.Tensor,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    expert_tp_group: Optional[torch.distributed.ProcessGroup] = None,
    gtp_group: Optional[torch.distributed.ProcessGroup] = None,
    expert_gtp_group: Optional[torch.distributed.ProcessGroup] = None,
) -> bool:
    """Whether ``param``'s grad is counted once by ``count_zeros_fp32``: not shared, and not a
    replica due to tensor or (expert) generalized tensor parallelism."""
    return (
        param_is_not_shared(param)
        and param_is_not_tensor_parallel_duplicate(
            param, tp_group=tp_group, expert_tp_group=expert_tp_group
        )
        and param_is_not_gtp_duplicate(
            param, gtp_group=gtp_group, expert_gtp_group=expert_gtp_group
        )
    )


def count_zeros_in_tensors(
    num_counted: int, tensors: List[torch.Tensor], max_chunk_numel: int
) -> torch.Tensor:
    """``num_counted`` minus the nonzero elements of ``tensors``, as a 0-d int64 CUDA tensor.

    One persistent CuTe DSL launch per dtype where ``cute_dsl_multi_tensor`` is enabled.
    Otherwise one ``torch.count_nonzero`` per chunk of at most ``max_chunk_numel`` elements:
    ``torch.count_nonzero`` materializes a bool mask and an int64 copy of its input, so the
    chunk bound caps those temporaries.
    """
    num_zeros = cute_dsl_multi_tensor.count_zeros(num_counted, tensors)
    if num_zeros is not None:
        return num_zeros
    nonzeros = [
        torch.count_nonzero(tensor[start : start + max_chunk_numel])
        for tensor in tensors
        for start in range(0, tensor.numel(), max_chunk_numel)
    ]
    num_zeros = torch.full((), num_counted, dtype=torch.int64, device='cuda')
    if nonzeros:
        num_zeros -= torch.stack(nonzeros).sum()
    return num_zeros


def count_zeros_fp32(
    parameters: Union[List[torch.Tensor], torch.Tensor],
    grad_stats_parallel_group: torch.distributed.ProcessGroup,
    use_decoupled_grad: bool = False,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    expert_tp_group: Optional[torch.distributed.ProcessGroup] = None,
    gtp_group: Optional[torch.distributed.ProcessGroup] = None,
    expert_gtp_group: Optional[torch.distributed.ProcessGroup] = None,
) -> float:
    """Counts the number of zero values in the gradients of the given parameters.

    The count is performed in FP32. This method filters parameters to ensure
    gradients are not double-counted by checking if the gradient is not None,
    the parameter is not shared, and the parameter is not a replica due to
    tensor model parallelism or (expert) generalized tensor parallelism. It also
    handles parameters managed by Megatron FSDP specifically.

    Args:
        parameters (Union[List[torch.Tensor], torch.Tensor]): An iterable of
            Tensors or a single Tensor whose gradients will be checked for zeros.
        grad_stats_parallel_group (ProcessGroup): The process group used for
            reducing the zero count across distributed ranks.
        use_decoupled_grad (bool, optional): If True, reads from the
            '.decoupled_grad' attribute instead of the standard '.grad'.
            Defaults to False.

    Returns:
        float: The total number of zeros in the gradients across the process group.
    """

    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]

    # Filter parameters based on:
    #   - grad should not be none
    #   - parameter should not be shared
    #   - should not be a replica due to tensor model parallelism
    #   - should not be a replica due to (expert) generalized tensor parallelism
    total_num_zeros = torch.zeros(1, dtype=torch.int64, device='cuda')
    data_parallel_group = None
    use_megatron_fsdp = False
    for param in parameters:
        grad_attr = "decoupled_grad" if use_decoupled_grad else "grad"
        grad_not_none = hasattr(param, grad_attr) and getattr(param, grad_attr) is not None
        if getattr(param, "__fsdp_param__", False) and grad_not_none:
            # If the parameter is managed by Megatron FSDP, the gradient is
            # an FSDP-sharded DTensor, and we should use the local shard.
            use_megatron_fsdp = True
            grad = getattr(param, grad_attr)._local_tensor
            num_zeros = grad.numel() - torch.count_nonzero(grad)
            total_num_zeros += num_zeros
            continue
        if grad_not_none and param_grad_counts_toward_num_zeros(
            param, tp_group, expert_tp_group, gtp_group, expert_gtp_group
        ):
            grad_obj = getattr(param, grad_attr)
            data_parallel_group = get_data_parallel_group_if_dtensor(grad_obj, data_parallel_group)
            grad = to_local_if_dtensor(grad_obj).detach()
            num_zeros = grad.numel() - torch.count_nonzero(grad)
            num_zeros -= _gtp_pad_zero_count(param, grad)  # exclude structural GTP padding
            total_num_zeros = num_zeros + total_num_zeros

    if use_megatron_fsdp and data_parallel_group is not None:
        # Megatron-FSDP does not need to all-reduce the gradient across DP,
        # as FSDP has already handled the DP reduction during BWD.
        raise ValueError(
            "Unexpected use of Megatron FSDP with data parallel group. "
            "Please ensure that the parameters are properly managed by Megatron FSDP."
        )

    # Sum across all data-parallel GPUs if using FSDP.
    if data_parallel_group:
        torch.distributed.all_reduce(
            total_num_zeros, op=torch.distributed.ReduceOp.SUM, group=data_parallel_group
        )
    # Sum across all model-parallel GPUs.
    torch.distributed.all_reduce(
        total_num_zeros, op=torch.distributed.ReduceOp.SUM, group=grad_stats_parallel_group
    )

    total_num_zeros = total_num_zeros.item()

    return total_num_zeros
