# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fused MoE: permute -> FC1 -> activation -> FC2 -> unpermute.

Supports BF16 grouped GEMM and MXFP8 scaled grouped GEMM. All permutation
logic is handled internally — callers invoke a single function.
"""

from enum import Enum
from functools import partial
from typing import Any, Callable, Dict, Optional

import torch

from megatron.core.inference.moe.activations import (
    GLUOptions,
    padded_squared_relu,
    padded_swiglu,
    squared_relu_and_quantize_mxfp8,
)
from megatron.core.inference.moe.permute import (
    permute_and_quantize_mxfp8,
    permute_tokens,
    unpermute_tokens,
)
from megatron.core.inference.quantization.mxfp8_quantize import (
    MXFP8_SCALE_ROW_BLOCK,
    mxfp8_quantize_rows,
)
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor, ensure_mxfp8_scale_dtype
from megatron.core.transformer.moe.ep_invariant_combine import (
    EPInvariantCombineArgs,
    expert_tp_fold,
    tree_combine_topk_forward,
)

from . import batch_invariant

try:
    from torch.nn.functional import grouped_mm

    HAVE_GROUPED_MM = True
except ImportError:
    # Fallback to the private symbol for torch versions < 2.10.
    grouped_mm = getattr(torch, "_grouped_mm", None)
    HAVE_GROUPED_MM = grouped_mm is not None

try:
    from torch.nn.functional import ScalingType, SwizzleType, scaled_grouped_mm

    HAVE_SCALED_GMM = True
except ImportError:
    HAVE_SCALED_GMM = False


class ActivationType(Enum):
    """Activation functions supported by mcore_fused_moe."""

    SQUARED_RELU = "squared_relu"
    SWIGLU = "swiglu"
    # relu(gate)^2 * up: activation_func=squared_relu with gated_linear_unit.
    GATED_SQUARED_RELU = "gated_squared_relu"

    @property
    def is_gated(self) -> bool:
        """Whether FC1 produces gate and linear halves that the activation combines."""
        return self in (ActivationType.SWIGLU, ActivationType.GATED_SQUARED_RELU)


def _bf16_grouped_mm(
    x_bf16: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """BF16 grouped GEMM using torch.nn.functional.grouped_mm."""
    assert x_bf16.dtype == torch.bfloat16, f"Expected bf16 input, got {x_bf16.dtype}"
    return grouped_mm(x_bf16, weight.transpose(1, 2), offs=offs)


def _mxfp8_grouped_mm(act: MXFP8Tensor, weight: MXFP8Tensor, offs: torch.Tensor) -> torch.Tensor:
    """MXFP8 scaled_grouped_mm with pre-quantized activations and weights."""
    return scaled_grouped_mm(
        act.data,
        weight.data.transpose(1, 2),
        act.scale_2d(),
        ScalingType.BlockWise1x32,
        weight.scale,
        ScalingType.BlockWise1x32,
        swizzle_a=SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=SwizzleType.SWIZZLE_32_4_4,
        offs=offs,
        output_dtype=torch.bfloat16,
    )


def _get_activation_func(
    activation_type: ActivationType,
    fused_quant: bool = False,
    activation_kwargs: Optional[Dict[str, Any]] = None,
) -> Callable:
    """Resolve ActivationType enum to a concrete kernel.

    Args:
        activation_type: which activation the kernel should implement.
        fused_quant: if True, return the fused activation + MXFP8 quantize kernel.
        activation_kwargs: activation-specific options, extracted per activation below.
            ``clamp_scale`` (squared ReLU): soft-clamp the pre-activation first.
            ``glu_options`` (gated activations): clamp, linear offset and FC1 interleaving.

    Returns:
        The kernel, partially applied with whichever options the activation consumes.
    """
    activation_kwargs = activation_kwargs or {}
    if activation_type == ActivationType.SQUARED_RELU:
        clamp_scale = activation_kwargs.get("clamp_scale")
        func = squared_relu_and_quantize_mxfp8 if fused_quant else padded_squared_relu
        return func if clamp_scale is None else partial(func, clamp_scale=clamp_scale)
    elif activation_type.is_gated:
        if fused_quant:
            raise NotImplementedError(
                f"{activation_type.name} requires separate activation and MXFP8 quantization"
            )
        if activation_kwargs.get("clamp_scale") is not None:
            raise NotImplementedError(
                "activation_func_tanh_clamp_scale is only implemented for squared ReLU here; "
                "the gated form (SiTU-GLU) has no inference kernel yet."
            )
        return partial(
            padded_swiglu,
            glu_options=activation_kwargs.get("glu_options", GLUOptions()),
            squared_relu_gate=activation_type == ActivationType.GATED_SQUARED_RELU,
        )
    else:
        raise ValueError(f"Unsupported activation type: {activation_type}")


def _quantize_mxfp8_used_rows(x: torch.Tensor, n_used: Optional[torch.Tensor]) -> MXFP8Tensor:
    """MXFP8-quantize the expert-grouped buffer, only its first ``n_used`` rows if given.

    The permuted buffers are sized for the worst case (max_tokens x EP x topk rows) so
    that CUDA graphs see static shapes, but only rows ``[0, n_used)`` (``n_used`` =
    inclusive_expert_offsets[-1], read on device) feed the grouped GEMMs. Quantizing the
    whole buffer made the batch-invariant MXFP8 path cost O(max_tokens) per step. The
    quantized rows are bitwise identical to ``MXFP8Tensor.from_bf16``.
    """
    if n_used is None:
        return MXFP8Tensor.from_bf16(x, backend="triton")
    data, scale = mxfp8_quantize_rows(x, n_used)
    return MXFP8Tensor(
        data=data, scale=ensure_mxfp8_scale_dtype(scale), backend="triton", dtype=x.dtype
    )


def _rows_in_topk_order(
    rows: torch.Tensor,
    inverse_map: torch.Tensor,
    routing_map: torch.Tensor,
    local_expert_start: int,
    num_local_experts: int,
) -> torch.Tensor:
    """Expert-grouped ``rows`` reordered per top-k slot: row t * topk + k is token t's slot k.

    The permutation assigns rows within an expert with atomic counters, so the expert-grouped
    order differs between ranks; this order depends only on the routing. Slots routed to other
    ranks and tokens beyond the valid prefix (inverse map -1) get +0.0 rows.
    """
    lid = routing_map.to(torch.int64) - local_expert_start
    local = (lid >= 0) & (lid < num_local_experts)
    pos = inverse_map.to(torch.int64).gather(1, lid.clamp(0, num_local_experts - 1))
    pos = torch.where(local, pos, -1).flatten()
    picked = rows.index_select(0, pos.clamp(min=0))
    return torch.where((pos >= 0).unsqueeze(1), picked, torch.zeros_like(picked))


def mcore_fused_moe(
    hidden_states: torch.Tensor,
    probs: torch.Tensor,
    fc1_weight,
    fc2_weight,
    activation_type: ActivationType,
    num_local_experts: int,
    local_expert_start: int,
    valid_tokens: torch.Tensor,
    routing_map: torch.Tensor,
    disable_fused_quant_kernels: bool = False,
    out: torch.Tensor = None,
    activation_clamp_scale: Optional[float] = None,
    batch_invariant_kwargs: Optional[EPInvariantCombineArgs] = None,
    glu_options: GLUOptions = GLUOptions(),
    apply_probs_on_input: bool = False,
) -> torch.Tensor:
    """Fused MoE: permute -> pad -> FC1 -> activation -> FC2 -> unpad -> unpermute.

    Batch-invariant MXFP8 and non-batch-invariant squared-ReLU fuse input permutation
    with quantization unless ``disable_fused_quant_kernels=True``. Outside
    batch-invariant mode, squared-ReLU additionally fuses activation and quantization.

    Args:
        hidden_states: [max_tokens, hidden_size] BF16 input. max_tokens =
            max_local_tokens * ep_size; only the first valid_tokens rows are valid.
        probs: [max_tokens, topk] routing probabilities.
        fc1_weight: stacked weight for FC1 (torch.Tensor for BF16, MXFP8Tensor for MXFP8).
        fc2_weight: stacked weight for FC2 (same type as fc1_weight).
        activation_type: supported expert activation type.
        num_local_experts: number of experts on this rank.
        local_expert_start: first global expert index on this rank.
        valid_tokens: scalar int32 CUDA tensor holding the number of valid tokens this
            iteration. Kernels use this to ignore rows beyond the valid prefix — required
            for CUDA graph compatibility since hidden_states is always max-sized.
        routing_map: [max_tokens, topk] int expert assignments.
        disable_fused_quant_kernels: if True, disable fused permute+quantize and
            activation+quantize kernels for MXFP8, using separate launches instead.
            Useful for debugging. Ignored when weights are BF16.
        out: optional pre-allocated output buffer. If provided, unpermute writes
            directly into this tensor (e.g. the RSV symmetric buffer), avoiding a
            separate copy before reduce-scatter.
        activation_clamp_scale: config.activation_func_tanh_clamp_scale. When set, the
            squared-ReLU pre-activation is soft-clamped with ``s * tanh(x / s)`` before the
            square, bounding the activation output by ``s ** 2``.
        batch_invariant_kwargs: ``moe_ep_invariant_combine`` (batch-invariant mode) only;
            when set, unpermute returns this rank's EP-invariant combine subtree partial
            (see ``EPInvariantCombineArgs``).
        glu_options: Gated-activation clamp, linear offset and FC1 interleaving
            (activation_func_clamp_value, glu_linear_offset, moe_mlp_glu_interleave_size).
        apply_probs_on_input: config.moe_apply_probs_on_input. Scale each expert input row
            by its routing probability instead of weighting the expert output.

    Returns:
        [max_tokens, hidden_size] BF16 output. Only the first valid_tokens rows are
        meaningful; rows beyond that are undefined.
    """
    assert (
        hidden_states.dtype == torch.bfloat16
    ), f"mcore_fused_moe requires bf16 input, got {hidden_states.dtype}"

    max_tokens = hidden_states.shape[0]
    use_mxfp8 = isinstance(fc1_weight, MXFP8Tensor)
    batch_invariant_mode = batch_invariant.enabled()
    use_fused_activation_quant = (
        use_mxfp8
        and activation_type == ActivationType.SQUARED_RELU
        and not disable_fused_quant_kernels
        and not batch_invariant_mode
    )
    use_fused_permute_quant = use_fused_activation_quant or (
        use_mxfp8 and batch_invariant_mode and not disable_fused_quant_kernels
    )
    mm_fn: Callable[[Any, Any, torch.Tensor], torch.Tensor]

    if use_mxfp8:
        assert (
            HAVE_SCALED_GMM
        ), "torch.nn.functional.scaled_grouped_mm not available. Install PyTorch 2.10+."
        mm_fn = _mxfp8_grouped_mm
        # scaled_grouped_mm needs each expert's token count aligned to 32; the
        # swizzled MXFP8 scale layout needs 128, which satisfies both constraints.
        expert_alignment = MXFP8_SCALE_ROW_BLOCK
    else:
        # grouped_mm is batch-invariant as well: a row's output does not depend on the
        # other rows of any group (tested in test_moe_batch_invariant.py).
        assert (
            HAVE_GROUPED_MM
        ), "torch.nn.functional.grouped_mm not available. Install PyTorch 2.10+."
        mm_fn = _bf16_grouped_mm
        expert_alignment = 16

    activation_func = _get_activation_func(
        activation_type,
        fused_quant=use_fused_activation_quant,
        activation_kwargs={"clamp_scale": activation_clamp_scale, "glu_options": glu_options},
    )

    # --- Pre-processing: permute ---
    if use_fused_permute_quant:
        # Fused permute + MXFP8 quantize: single kernel produces MXFP8Tensor
        permuted = permute_and_quantize_mxfp8(
            hidden_states,
            probs,
            routing_map,
            local_expert_start,
            num_local_experts,
            valid_tokens,
            alignment=expert_alignment,
            zero_padding=batch_invariant_mode,
            return_batch_invariant_inverse_map=batch_invariant_mode,
            scale_by_probs=apply_probs_on_input,
        )
        hidden_states, permuted_probs, permutation_map, offs = permuted[:4]
        batch_invariant_inverse_map = permuted[4] if batch_invariant_mode else None
    else:
        permuted = permute_tokens(
            hidden_states,
            probs,
            routing_map,
            local_expert_start,
            num_local_experts,
            valid_tokens,
            alignment=expert_alignment,
            row_alignment=MXFP8_SCALE_ROW_BLOCK if use_mxfp8 else 1,
            zero_padding=batch_invariant_mode and use_mxfp8,
            return_batch_invariant_inverse_map=batch_invariant_mode,
            scale_by_probs=apply_probs_on_input,
        )
        hidden_states, permuted_probs, permutation_map, offs = permuted[:4]
        # Maps each (token, local expert) pair to its row in the expert-grouped buffer,
        # allowing batch-invariant unpermute to read contributions in fixed expert order.
        batch_invariant_inverse_map = permuted[4] if batch_invariant_mode else None

    # --- FC1 -> activation -> FC2 ---
    # Quantize if MXFP8 path and hidden_states not already quantized (fused permute+quant
    # produces MXFP8Tensor directly).
    if use_mxfp8 and not isinstance(hidden_states, MXFP8Tensor):
        hidden_states = _quantize_mxfp8_used_rows(
            hidden_states, offs[-1:] if batch_invariant_mode else None
        )
    fc1_output = mm_fn(hidden_states, fc1_weight, offs)

    # offs[-1:] is a 1-element view pointing to inclusive_expert_offsets[-1] — the total
    # number of rows actually used by experts this iteration (valid tokens + alignment
    # padding within expert blocks). Passed to activation and unpermute to skip unused rows.
    n_used = offs[-1:]
    if batch_invariant_mode:
        # Match training: BF16 activation, FP32 probability multiply, then BF16 before FC2.
        if activation_type.is_gated:
            assert activation_clamp_scale is None, (
                "activation_func_tanh_clamp_scale is only implemented for squared ReLU here; "
                "the gated form (SiTU-GLU) has no inference kernel yet."
            )
            activation_out = batch_invariant.swiglu_with_probs(
                fc1_output,
                permutation_map,
                n_used,
                permuted_probs,
                zero_padding=use_mxfp8,
                glu_options=glu_options,
                squared_relu_gate=activation_type == ActivationType.GATED_SQUARED_RELU,
            )
        elif use_mxfp8 and not disable_fused_quant_kernels:
            # Same activation and MXFP8 bits as the two kernels below, in one pass.
            activation_out = batch_invariant.squared_relu_with_probs_quantize_mxfp8(
                fc1_output, permutation_map, n_used, permuted_probs, activation_clamp_scale
            )
        else:
            activation_out = batch_invariant.squared_relu_with_probs(
                fc1_output,
                permutation_map,
                n_used,
                permuted_probs,
                activation_clamp_scale,
                zero_padding=use_mxfp8,
            )
    else:
        activation_out = activation_func(fc1_output, permutation_map, n_used)
    # Fused activation+quant returns MXFP8Tensor; otherwise quantize separately.
    if use_mxfp8 and not isinstance(activation_out, MXFP8Tensor):
        activation_out = _quantize_mxfp8_used_rows(
            activation_out, n_used if batch_invariant_mode else None
        )
    fc2_output = mm_fn(activation_out, fc2_weight, offs)
    expert_tp_group = (
        batch_invariant_kwargs.expert_tp_group if batch_invariant_kwargs is not None else None
    )
    if expert_tp_group is not None and expert_tp_group.size() > 1:
        # moe_ep_invariant_combine with expert TP: sum each (token, expert) row over expert TP,
        # as training does, in a row order every expert-TP rank shares, then the subtree.
        rows = _rows_in_topk_order(
            fc2_output,
            batch_invariant_inverse_map,
            routing_map,
            local_expert_start,
            num_local_experts,
        )
        rows = expert_tp_fold(rows, expert_tp_group)
        if out is None:
            out = torch.empty(max_tokens, rows.shape[-1], dtype=torch.float32, device=rows.device)
        if expert_tp_group.rank() != 0:
            # Expert-TP rank 0 contributes this subtree; adding +0.0 for the others is exact.
            return out.zero_()
        return tree_combine_topk_forward(
            rows,
            routing_map,
            local_expert_start,
            num_local_experts,
            batch_invariant_kwargs.leaves,
            valid_tokens,
            out,
        )

    # --- Post-processing: unpermute ---
    output = unpermute_tokens(
        fc2_output,
        None if batch_invariant_mode else permuted_probs,
        permutation_map,
        max_tokens,
        n_used,
        valid_tokens,
        out=out,
        batch_invariant_inverse_map=batch_invariant_inverse_map,
        ep_invariant_leaves=(
            batch_invariant_kwargs.leaves if batch_invariant_kwargs is not None else None
        ),
    )
    return output
