# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

from unittest.mock import MagicMock

import torch
from packaging import version

from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl

    if version.parse(triton.__version__) < version.parse("3.4.0") and not torch.cuda.is_available():
        HAVE_TRITON = False
    else:
        HAVE_TRITON = tl.constexpr(version.parse(triton.__version__) >= version.parse("2.0.0"))
except ImportError:
    HAVE_TRITON = False

if not HAVE_TRITON:
    triton = MagicMock()
    triton.jit = null_decorator
    triton.autotune = null_decorator
    triton.heuristics = null_decorator
    tl = MagicMock()


# Assign a block to a row([1,topk]), generate a local routing map([1,num_of_local_experts])
@triton.jit
def _indices_to_multihot_kernel(
    indices_ptr,
    probs_in_indices_ptr,
    multihot_indices_ptr,  # bool
    probs_in_multihot_ptr,
    position_map_ptr,
    indices_stride_row,
    indices_stride_col,
    probs_stride_row,
    probs_stride_col,
    num_of_local_experts: tl.constexpr,
    num_of_local_experts_next_power_of_2: tl.constexpr,
    topk: tl.constexpr,
    topk_next_power_of_2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    '''
    Triton kernel for converting indices to multihot representation.

    Input:
        indices: [num_of_tokens, topk]
        probs_in_indices: [num_of_tokens, topk]
    Output:
        multihot_indices: [num_of_tokens, num_of_local_experts]
        probs_in_multihot: [num_of_tokens, num_of_local_experts]

    Assume that topk = 2 , num_of_local_experts = 4, num_of_tokens = 2,
    then the kernel can process the following conversion:

    Input Example:
        indices = [
                [0, 1],
                [1, 2]
            ]
        probs_in_indices = [
                [0.1, 0.2],
                [0.3, 0.4]
            ]
    Output Example:
        multihot_indices = [
                [1, 1, -1, -1],
                [-1, 1, 1, -1]
            ]
        probs_in_multihot = [
                [0.1, 0.2, 0.0, 0.0],
                [0.0, 0.3, 0.4, 0.0]
            ]
    '''
    # Prepare the [0, topk) row
    topk_row = tl.arange(0, topk_next_power_of_2)
    topk_row_mask = topk_row < topk
    topk_row_i64 = topk_row.to(tl.int64)
    # Prepare the [0, num_of_local_experts) row
    num_exp_row = tl.arange(0, num_of_local_experts_next_power_of_2)
    num_exp_row_mask = num_exp_row < num_of_local_experts

    # Load a [1, topk] row from the indices and probs buffers respecting input strides
    row_idx = tl.program_id(0).to(tl.int64)
    indices_row = tl.load(
        indices_ptr + row_idx * indices_stride_row + topk_row_i64 * indices_stride_col,
        mask=topk_row_mask,
        other=-1,
    )
    probs_row = tl.load(
        probs_in_indices_ptr + row_idx * probs_stride_row + topk_row_i64 * probs_stride_col,
        mask=topk_row_mask,
        other=0.0,
    )

    # Mask of the valid indices in [0, num_of_local_experts)
    mask = topk_row_mask & (indices_row >= 0) & (indices_row < num_of_local_experts)
    # Get the position of each valid index in indices_row, saved for backward
    position_row = tl.where(mask, topk_row, -1)
    safe_indices = tl.where(mask, indices_row, 0).to(tl.int64)

    row_idx_offset = row_idx * num_of_local_experts
    # Store to initialize
    tl.store(multihot_indices_ptr + row_idx_offset + num_exp_row, 0, mask=num_exp_row_mask)
    tl.store(probs_in_multihot_ptr + row_idx_offset + num_exp_row, 0, mask=num_exp_row_mask)
    tl.store(position_map_ptr + row_idx_offset + num_exp_row, -1, mask=num_exp_row_mask)
    # Use barrier to make sure the initialization is done
    tl.debug_barrier()
    # Store the indices and probs_in_indices
    tl.store(multihot_indices_ptr + row_idx_offset + safe_indices, 1, mask=mask)
    tl.store(probs_in_multihot_ptr + row_idx_offset + safe_indices, probs_row, mask=mask)
    # Store the position of the position_row for backwards
    tl.store(position_map_ptr + row_idx_offset + safe_indices, position_row, mask=mask)


# Assign a block to a row([1,topk]), generate a probs_indices([1,topk])
@triton.jit
def _multihot_to_indices_kernel(
    probs_in_multihot_ptr,
    position_map_ptr,
    probs_indices_ptr,
    probs_in_multihot_stride_row,
    probs_in_multihot_stride_col,
    num_of_local_experts: tl.constexpr,
    num_of_local_experts_next_power_of_2: tl.constexpr,
    topk: tl.constexpr,
    topk_next_power_of_2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    '''
    Triton kernel for converting multihot representation to indices.

    Input:
        probs_in_multihot: [num_of_tokens, num_of_local_experts]
        position_map: [num_of_tokens, num_of_local_experts]
    Output:
        probs_indices: [num_of_tokens, topk]

    Assume that topk = 2 , num_of_local_experts = 4, num_of_tokens = 2,
    then the kernel can process the following conversion:

    Input Example:
        probs_in_multihot = [
                [0.7, 0.8, 0.0, 0.0],
                [0.0, 0.1, 0.9, 0.0]
            ]
        position_map = [
                [1, 1, -1, -1],
                [-1, 1, 1, -1]
            ]
    Output Example:
        probs_indices = [
                [0.7, 0.8],
                [0.1, 0.9]
            ]
    '''
    # Prepare the [0, topk) row
    topk_row = tl.arange(0, topk_next_power_of_2)
    topk_row_mask = topk_row < topk
    # Prepare the [0, num_of_local_experts) row
    num_exp_row = tl.arange(0, num_of_local_experts_next_power_of_2)
    num_exp_row_mask = num_exp_row < num_of_local_experts
    num_exp_row_i64 = num_exp_row.to(tl.int64)

    # Load a [1, num_of_local_experts] row from the local routing map respecting strides
    row_idx = tl.program_id(0).to(tl.int64)
    probs_in_multihot_row = tl.load(
        probs_in_multihot_ptr
        + row_idx * probs_in_multihot_stride_row
        + num_exp_row_i64 * probs_in_multihot_stride_col,
        mask=num_exp_row_mask,
        other=0.0,
    )

    # Get the original position of the valid value in the indices
    ptr_offset = row_idx * num_of_local_experts + num_exp_row_i64
    position_map_row = tl.load(position_map_ptr + ptr_offset, mask=num_exp_row_mask, other=-1)
    mask = num_exp_row_mask & (position_map_row >= 0) & (position_map_row < topk)
    safe_pos = tl.where(mask, position_map_row, 0).to(tl.int64)

    out_row_offset = row_idx * topk
    # Store to initialize
    tl.store(probs_indices_ptr + out_row_offset + topk_row, 0, mask=topk_row_mask)
    # Use barrier to make sure the initialization is done
    tl.debug_barrier()
    # Restore the indices and probs_indices
    tl.store(probs_indices_ptr + out_row_offset + safe_pos, probs_in_multihot_row, mask=mask)


class IndicesToMultihot(torch.autograd.Function):
    """Convert moe topk indices to multihot representation.

    This class implements a custom forward and backward propagation
    operation for efficiently converting indices to multihot
    representation.
    It is an experimental feature and may change in future versions.
    """

    @staticmethod
    def forward(ctx, indices, probs_indices, num_of_local_experts):
        '''Forward function for IndicesToMultihot

        Convert indices to multihot representation.

        Args:
            indices: [num_of_tokens, topk]
            probs_indices: [num_of_tokens, topk]
            num_of_local_experts: int

        Returns:
            multihot_indices: [num_of_tokens, num_of_local_experts]
            probs_in_multihot: [num_of_tokens, num_of_local_experts]
        '''
        assert (
            indices.ndim == 2 and probs_indices.ndim == 2
        ), "indices and probs_indices must be 2D tensors"
        assert (
            indices.shape == probs_indices.shape
        ), "indices and probs_indices must have the same shape"
        assert num_of_local_experts >= 0, "num_of_local_experts must be non-negative"
        num_of_tokens, topk = indices.shape
        device = indices.device
        multihot_indices = torch.empty(
            (num_of_tokens, num_of_local_experts), dtype=torch.bool, device=device
        )
        probs_in_multihot = torch.empty(
            (num_of_tokens, num_of_local_experts), dtype=probs_indices.dtype, device=device
        )
        position_map = torch.empty(
            (num_of_tokens, num_of_local_experts), dtype=torch.int32, device=device
        )
        if num_of_tokens > 0 and num_of_local_experts > 0:
            if topk == 0:
                multihot_indices.zero_()
                probs_in_multihot.zero_()
                position_map.fill_(-1)
            else:
                topk_next_power_of_2 = triton.next_power_of_2(topk)
                num_of_local_experts_next_power_of_2 = triton.next_power_of_2(num_of_local_experts)
                grid = (num_of_tokens,)
                with torch.cuda.device(device):
                    _indices_to_multihot_kernel[grid](
                        indices,
                        probs_indices,
                        multihot_indices,
                        probs_in_multihot,
                        position_map,
                        indices.stride(0),
                        indices.stride(1),
                        probs_indices.stride(0),
                        probs_indices.stride(1),
                        num_of_local_experts,
                        num_of_local_experts_next_power_of_2,
                        topk,
                        topk_next_power_of_2,
                        BLOCK_SIZE=32,  # use only 1 warp per block
                        num_warps=1,
                    )

        ctx.save_for_backward(position_map)
        ctx.num_of_tokens = num_of_tokens
        ctx.num_of_local_experts = num_of_local_experts
        ctx.topk = topk
        ctx.mark_non_differentiable(multihot_indices)
        return multihot_indices, probs_in_multihot

    @staticmethod
    def backward(ctx, grad_multihot_indices, grad_probs_in_multihot):
        '''Backward function for IndicesToMultihot

        Convert multihot probs representation to indices.
        indices is ignored in the backward function.

        Args:
            grad_multihot_indices: [num_of_tokens, num_of_local_experts]
            grad_probs_in_multihot: [num_of_tokens, num_of_local_experts]

        Returns:
            grad_probs_indices: [num_of_tokens, topk]
        '''
        if grad_probs_in_multihot is None:
            return None, None, None

        position_map = ctx.saved_tensors[0]
        num_of_tokens = ctx.num_of_tokens
        num_of_local_experts = ctx.num_of_local_experts
        topk = ctx.topk
        device = grad_probs_in_multihot.device

        # Initialize the gradient of the indices and probs_indices
        grad_probs_indices = torch.empty(
            (num_of_tokens, topk), dtype=grad_probs_in_multihot.dtype, device=device
        )
        if num_of_tokens > 0 and topk > 0:
            if num_of_local_experts == 0:
                grad_probs_indices.zero_()
            else:
                topk_next_power_of_2 = triton.next_power_of_2(topk)
                num_of_local_experts_next_power_of_2 = triton.next_power_of_2(num_of_local_experts)

                grid = (num_of_tokens,)
                with torch.cuda.device(device):
                    _multihot_to_indices_kernel[grid](
                        grad_probs_in_multihot,
                        position_map,
                        grad_probs_indices,
                        grad_probs_in_multihot.stride(0),
                        grad_probs_in_multihot.stride(1),
                        num_of_local_experts,
                        num_of_local_experts_next_power_of_2,
                        topk,
                        topk_next_power_of_2,
                        BLOCK_SIZE=32,  # use only 1 warp per block
                        num_warps=1,
                    )
        return None, grad_probs_indices, None


def fused_indices_to_multihot(indices, probs_indices, num_of_local_experts):
    """Convert moe topk indices to multihot representation.

    This function is an experimental feature and may change in future versions.
    """
    return IndicesToMultihot.apply(indices, probs_indices, num_of_local_experts)
