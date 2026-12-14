# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Gradient clipping."""

from typing import List, Optional, Union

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


from ..tensor_parallel import (
    gtp_local_pad_zero_count,
    param_is_not_gtp_duplicate,
    param_is_not_tensor_parallel_duplicate,
)
from ..transformer.module import param_is_not_shared
from ..utils import get_data_parallel_group_if_dtensor, to_local_if_dtensor


def all_reduce_sum_fixed_order(
    tensor: torch.Tensor, group: Optional[torch.distributed.ProcessGroup] = None
) -> torch.Tensor:
    """Sum ``tensor`` over ``group`` in a fixed order that does not depend on NCCL.

    ``all_reduce(SUM)`` adds the per-rank values in an order that NCCL picks from the
    topology. For ``NCCL_ALGO=Ring``, the ring order follows how the nodes spread over
    racks or switches, so two jobs with the same ranks but a different node placement
    can get totals that differ by one ULP. This function gathers every rank's value
    in group-rank order, then each rank adds them with one fixed-order fp64 reduction
    and casts the sum back to ``tensor.dtype``. All ranks get the same result, and the
    result does not depend on the node placement.

    The result stays on the device; this function adds no host synchronization.

    Args:
        tensor (torch.Tensor): The local partial. It must be identical in shape and
            dtype on every rank of ``group``.
        group (ProcessGroup, optional): The group to reduce over. ``None`` means the
            default (world) group.

    Returns:
        torch.Tensor: The sum, with the same shape and dtype as ``tensor``. If ``group``
        has one rank, this is ``tensor`` itself.
    """
    world_size = torch.distributed.get_world_size(group=group)
    if world_size == 1:
        return tensor
    local = tensor.detach().reshape(-1).contiguous()
    gathered = torch.empty(world_size * local.numel(), dtype=local.dtype, device=local.device)
    torch.distributed.all_gather_into_tensor(gathered, local, group=group)
    # One reduction kernel over a [world_size, numel] tensor: its order is fixed by the
    # shape, not by the topology, and every rank runs it on the same gathered data.
    total = gathered.view(world_size, local.numel()).sum(dim=0, dtype=torch.float64)
    return total.to(tensor.dtype).view(tensor.shape)


def _all_reduce_sum(
    tensor: torch.Tensor, group: Optional[torch.distributed.ProcessGroup], fixed_order: bool
) -> torch.Tensor:
    """Sum ``tensor`` over ``group`` with NCCL, or in a fixed order if ``fixed_order``."""
    if fixed_order:
        return all_reduce_sum_fixed_order(tensor, group=group)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=group)
    return tensor


def get_grad_norm_fp32(
    grads_for_norm: Union[List[torch.Tensor], torch.Tensor],
    norm_type: Union[int, float] = 2,
    grad_stats_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    deterministic: bool = False,
) -> Union[float, torch.Tensor]:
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
        deterministic (bool): If True, sum the per-rank partial norms in group-rank
            order with fp64 accumulation (see ``all_reduce_sum_fixed_order``) instead
            of with ``all_reduce(SUM)``. The total then does not depend on the NCCL
            reduction order, which can change with the node placement. The inf-norm
            (MAX) path is exact and does not change. Defaults to False.

    Returns:
        The total norm as a Python float or a single-element device tensor.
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
        total_norm = torch.zeros(1, dtype=torch.float, device='cuda')
        if not grads_for_norm:
            pass
        elif norm_type == 2.0:
            dummy_overflow_buf = torch.zeros(1, dtype=torch.int, device='cuda')
            # Use apex's multi-tensor applier for efficiency reasons.
            # Multi-tensor applier takes a function and a list of list
            # and performs the operation on that list all in one kernel.
            grad_norm, _ = multi_tensor_applier(
                l2_norm_impl, dummy_overflow_buf, [grads_for_norm], False  # no per-parameter norm
            )
            # Since we will be summing across data parallel groups,
            # we need the pow(norm-type).
            total_norm = grad_norm**norm_type
        else:
            for grad in grads_for_norm:
                grad_norm = torch.norm(grad, norm_type)
                total_norm += grad_norm**norm_type

        # Sum across all data-parallel GPUs if using FSDP and then all model-parallel GPUs.
        if data_parallel_group:
            total_norm = _all_reduce_sum(total_norm, data_parallel_group, deterministic)
        total_norm = _all_reduce_sum(total_norm, grad_stats_parallel_group, deterministic)
        if multi_tensor_scale_tensor_impl is not None:
            total_norm = total_norm.pow(1.0 / norm_type)
        else:
            total_norm = total_norm.item() ** (1.0 / norm_type)

    return total_norm


def clip_grad_by_total_norm_fp32(
    parameters: Union[List[torch.Tensor], torch.Tensor],
    max_norm: Union[int, float],
    total_norm: Union[float, torch.Tensor],
    use_decoupled_grad: bool = False,
):
    """Clips the gradients of an iterable of parameters in FP32 by total norm.

    Note that the gradients are modified in-place.

    Args:
        parameters (Union[List[torch.Tensor], torch.Tensor]): An iterable of
            Tensors or a single Tensor that will have gradients normalized.
        max_norm (Union[int, float]): The maximum permissible total norm
            of the gradients.
        total_norm: The current gradient norm as a float or a single-element tensor.
        use_decoupled_grad (bool, optional): Whether to read from the
            '.decoupled_grad' attribute instead of the standard '.grad'.
            Defaults to False.
    """
    # Grads.
    params = []
    grads = []
    for param in parameters:
        if use_decoupled_grad:
            if hasattr(param, "decoupled_grad") and param.decoupled_grad is not None:
                assert param.decoupled_grad.dtype in [torch.float32, torch.bfloat16]
                params.append(param)
                grads.append(to_local_if_dtensor(param.decoupled_grad).detach())
        else:
            if param.grad is not None:
                assert param.grad.dtype in [torch.float32, torch.bfloat16]
                params.append(param)
                grads.append(to_local_if_dtensor(param.grad).detach())

    # Scale.
    if isinstance(total_norm, torch.Tensor) and total_norm.dtype == torch.float64:
        # ChainedOptimizer combines its optimizers' norms in float64 on the device. A true
        # division (``scalar / tensor`` would be a reciprocal followed by a multiply, two
        # roundings) keeps this coefficient bit-equal to the Python-float path's for any
        # ``max_norm``. The fp32 tensor path below is unchanged.
        clip_coeff = torch.full_like(total_norm, max_norm) / (total_norm + 1.0e-6)
    else:
        clip_coeff = max_norm / (total_norm + 1.0e-6)
    dummy_overflow_buf = torch.zeros(1, dtype=torch.int, device='cuda')
    if isinstance(clip_coeff, torch.Tensor):
        clip_coeff.clamp_max_(1.0)
        assert (
            multi_tensor_scale_tensor_impl is not None
        ), "clip_coeff is tensor type. But multi_tensor_scale_tensor not available."
        # The kernel reads a float32 scale. A float64 coefficient is rounded here, once, as a
        # Python float is when it is passed to the float-scalar kernel below.
        multi_tensor_applier(
            multi_tensor_scale_tensor_impl,
            dummy_overflow_buf,
            [grads, grads],
            clip_coeff.to(torch.float32),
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
        is_not_shared = param_is_not_shared(param)
        is_not_tp_duplicate = param_is_not_tensor_parallel_duplicate(
            param, tp_group=tp_group, expert_tp_group=expert_tp_group
        )
        is_not_gtp_duplicate = param_is_not_gtp_duplicate(
            param, gtp_group=gtp_group, expert_gtp_group=expert_gtp_group
        )
        if grad_not_none and is_not_shared and is_not_tp_duplicate and is_not_gtp_duplicate:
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
