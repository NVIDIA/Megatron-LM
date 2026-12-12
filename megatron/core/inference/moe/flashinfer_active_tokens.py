# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""TEMPORARY: FlashInfer's MoE kernels with a device-side `num_active_tokens` argument.

FlashInfer is adding the matching `num_active_tokens` argument to the three kernels Megatron
calls:

- `cutlass_fused_moe` (bf16 experts, and MXFP8 experts with the tanh-clamped activation):
  flashinfer-ai/flashinfer#6783, which also has to accept the fp32 `output` for MXFP8 activations
- `trtllm_fp8_block_scale_routed_moe` (MXFP8 experts) and `trtllm_bf16_routed_moe` (bf16 experts
  with `inference_flashinfer_bf16_backend='trtllm'`): flashinfer-ai/flashinfer#6784, which also
  lets both finalize into an fp32 `output`

Until a FlashInfer release ships them, this module exports the kernels under their own names,
taking the arguments Megatron passes them. When the installed FlashInfer accepts
`num_active_tokens` the call is forwarded unchanged. Otherwise the kernel runs without its own
finalize and a persistent Triton kernel finalizes the live rows into `output`; rows at or beyond
the count are left untouched, as the real argument guarantees.

UNWIND, once `pyproject.toml` requires a FlashInfer release that ships both changes:

1. `megatron/core/transformer/moe/experts.py`:
    import `cutlass_fused_moe` from `flashinfer.fused_moe` instead of this module.
2. `megatron/core/inference/moe/flashinfer_mxfp8.py`:
    import `cutlass_fused_moe` and `trtllm_fp8_block_scale_routed_moe` from `flashinfer.fused_moe`
    instead of this module.
3. `megatron/core/inference/moe/flashinfer_trtllm_bf16.py`:
    import `trtllm_bf16_routed_moe` from `flashinfer.fused_moe` instead of this module.
4. Delete this file, `tests/unit_tests/determinism/kernels/test_flashinfer_active_tokens.py` and
   the `inference_flashinfer_active_tokens` entry of
   `tests/unit_tests/determinism/kernels/manifest.py`.
"""

from __future__ import annotations

import functools
import inspect

import torch

from megatron.core.utils import null_decorator

try:
    from flashinfer.fused_moe import cutlass_fused_moe as _cutlass_fused_moe
    from flashinfer.fused_moe import (
        trtllm_fp8_block_scale_routed_moe as _trtllm_fp8_block_scale_routed_moe,
    )
except ImportError:
    _cutlass_fused_moe = None
    _trtllm_fp8_block_scale_routed_moe = None

try:
    from flashinfer.fused_moe import trtllm_bf16_routed_moe as _trtllm_bf16_routed_moe
except ImportError:
    _trtllm_bf16_routed_moe = None
HAVE_TRTLLM_BF16_ROUTED_MOE = _trtllm_bf16_routed_moe is not None

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    from unittest.mock import MagicMock

    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()
    HAVE_TRITON = False

# Persistent grid: each CTA strides over the live rows, so idle CTAs cost nothing at decode loads.
# The stride is the launch grid read at run time, so one compiled kernel serves every row count.
# GB300, 65,536 live rows: 4096 CTAs x 4 warps 240 us (512 x 4: 438 us).
_FINALIZE_CTAS = 4096


def _accepts_num_active_tokens(kernel) -> bool:
    """Whether the installed kernel takes `num_active_tokens`."""
    return kernel is not None and "num_active_tokens" in inspect.signature(kernel).parameters


CUTLASS_MOE_HAS_ACTIVE_TOKENS = _accepts_num_active_tokens(_cutlass_fused_moe)
ROUTED_MOE_HAS_ACTIVE_TOKENS = _accepts_num_active_tokens(_trtllm_fp8_block_scale_routed_moe)
BF16_ROUTED_MOE_HAS_ACTIVE_TOKENS = _accepts_num_active_tokens(_trtllm_bf16_routed_moe)


def _require_triton() -> None:
    if not HAVE_TRITON:
        raise RuntimeError("Emulating FlashInfer's num_active_tokens needs triton.")


@triton.jit
def _finalize_routed_rows_kernel(
    gemm2_ptr,  # [permuted_rows, gemm2_stride] bf16 FC2 rows in permuted order
    idx_ptr,  # [rows * TOPK] int32: (token, k) -> permuted row, -1 when the expert is not local
    topk_ids_ptr,  # [rows, TOPK] int32 packed (expert_id << 16) | bf16 weight bits
    out_ptr,  # [rows, hidden] fp32 output; rows [0, num_active_tokens) are fully written
    num_active_tokens_ptr,  # scalar int32 CUDA tensor
    hidden,  # logical hidden size
    gemm2_stride,  # row stride of gemm2_ptr (padded hidden size)
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Gather each live token's local-expert FC2 rows, weighted by its bf16 routing weights."""
    pid = tl.program_id(0)
    num_active_tokens = tl.load(num_active_tokens_ptr)
    for row in tl.range(pid, num_active_tokens, tl.num_programs(0)):
        row64 = tl.cast(row, tl.int64)
        for h in tl.range(0, hidden, BLOCK_H):
            offs = h + tl.arange(0, BLOCK_H)
            col_mask = offs < hidden
            acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for k in tl.static_range(TOPK):
                src = tl.load(idx_ptr + row * TOPK + k)
                is_local = src >= 0
                packed = tl.load(topk_ids_ptr + row * TOPK + k).to(tl.uint32)
                # The low 16 bits hold the bf16 routing weight; bf16 is the top half of fp32.
                weight = ((packed & 0xFFFF) << 16).to(tl.float32, bitcast=True)
                weight = tl.where(is_local, weight, 0.0)
                src64 = tl.where(is_local, src, 0).to(tl.int64)
                values = tl.load(
                    gemm2_ptr + src64 * gemm2_stride + offs, mask=col_mask & is_local, other=0.0
                ).to(tl.float32)
                acc = tl.fma(values, tl.broadcast_to(weight, [BLOCK_H]), acc)
            tl.store(out_ptr + row64 * hidden + offs, acc, mask=col_mask)


@triton.jit
def _combine_valid_rows_kernel(
    src_ptr,  # [rows, hidden] bf16 kernel output; only tokens with a local expert were written
    routing_ptr,  # [rows, TOPK] int32 global expert ids
    out_ptr,  # [rows, hidden] fp32 output; rows [0, num_active_tokens) are fully written
    num_active_tokens_ptr,  # scalar int32 CUDA tensor
    hidden,
    local_expert_offset,
    num_local_experts,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Copy each live token's row to fp32, or zero it when none of its experts is local."""
    pid = tl.program_id(0)
    num_active_tokens = tl.load(num_active_tokens_ptr)
    k = tl.arange(0, TOPK_PAD)
    for row in tl.range(pid, num_active_tokens, tl.num_programs(0)):
        row64 = tl.cast(row, tl.int64)
        experts = tl.load(routing_ptr + row64 * TOPK + k, mask=k < TOPK, other=-1)
        experts = experts - local_expert_offset
        is_local = (experts >= 0) & (experts < num_local_experts)
        has_local = tl.sum(is_local.to(tl.int32), axis=0) > 0
        for h in tl.range(0, hidden, BLOCK_H):
            offs = h + tl.arange(0, BLOCK_H)
            col_mask = offs < hidden
            values = tl.load(src_ptr + row64 * hidden + offs, mask=col_mask & has_local, other=0.0)
            tl.store(out_ptr + row64 * hidden + offs, values.to(tl.float32), mask=col_mask)


def finalize_routed_rows(
    gemm2_output: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    topk_ids: torch.Tensor,
    num_active_tokens: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Combine the unfinalized FC2 rows of rows [0, num_active_tokens) into the fp32 `output`,
    weighting each route with the bf16 weight packed in `topk_ids`; rows beyond the count are not
    written. Stands in for the kernel's own finalize with `num_active_tokens`. Returns `output`."""
    _require_triton()
    rows, topk = topk_ids.shape
    hidden = output.shape[1]
    assert topk_ids.dtype == torch.int32 and output.dtype == torch.float32
    assert output.shape[0] == rows and expanded_idx_to_permuted_idx.numel() == rows * topk
    assert gemm2_output.ndim == 2 and gemm2_output.shape[1] >= hidden
    num_blocks = min(rows, _FINALIZE_CTAS)
    _finalize_routed_rows_kernel[(num_blocks,)](
        gemm2_output,
        expanded_idx_to_permuted_idx,
        topk_ids,
        output,
        num_active_tokens,
        hidden,
        gemm2_output.shape[1],
        TOPK=topk,
        BLOCK_H=min(triton.next_power_of_2(hidden), 1024),
    )
    return output


def combine_valid_rows(
    expert_output: torch.Tensor,
    routing_ids: torch.Tensor,
    num_active_tokens: torch.Tensor,
    output: torch.Tensor,
    *,
    local_expert_offset: int,
    num_local_experts: int,
) -> torch.Tensor:
    """Write rows [0, num_active_tokens) of the bf16 `expert_output` into the fp32 `output`; a
    token with no expert in [local_expert_offset, local_expert_offset + num_local_experts) gets a
    zero row, as the kernel's filling finalize would have produced. Returns `output`."""
    _require_triton()
    rows, hidden = expert_output.shape
    assert routing_ids.dtype == torch.int32 and routing_ids.shape[0] == rows
    assert output.shape == (rows, hidden) and output.dtype == torch.float32
    topk = routing_ids.shape[1]
    num_blocks = min(rows, _FINALIZE_CTAS)
    _combine_valid_rows_kernel[(num_blocks,)](
        expert_output,
        routing_ids,
        output,
        num_active_tokens,
        hidden,
        local_expert_offset,
        num_local_experts,
        TOPK=topk,
        TOPK_PAD=triton.next_power_of_2(topk),
        BLOCK_H=min(triton.next_power_of_2(hidden), 1024),
    )
    return output


def cutlass_fused_moe(
    input: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    fc1_expert_weights: torch.Tensor,
    fc2_expert_weights: torch.Tensor,
    output_dtype: torch.dtype,
    *,
    activation_type: int,
    quant_scales: list[torch.Tensor] | None = None,
    input_sf: torch.Tensor | None = None,
    swizzled_input_sf: bool = True,
    use_mxfp8_act_scaling: bool = False,
    clamped_relu2_limit: torch.Tensor | None = None,
    ep_size: int = 1,
    ep_rank: int = 0,
    output: torch.Tensor | None = None,
    num_active_tokens: torch.Tensor | None = None,
):
    """`flashinfer.fused_moe.cutlass_fused_moe` with `num_active_tokens`.

    Forwarded unchanged when FlashInfer accepts the argument, or when it is None. Otherwise the
    kernel runs with its non-filling finalize (`enable_alltoall=True`), which writes a bf16 row
    only for tokens that route to a local expert, and `combine_valid_rows` copies the live rows
    into the fp32 `output`. MXFP8 activations (`use_mxfp8_act_scaling` with `input_sf`) take the
    same path; the kernel finalizes them to bf16 before the copy. Returns `[output]`, as the kernel.
    """
    if _cutlass_fused_moe is None:
        raise RuntimeError("flashinfer-python is required for cutlass_fused_moe.")
    kernel = functools.partial(
        _cutlass_fused_moe,
        input,
        token_selected_experts,
        token_final_scales,
        fc1_expert_weights,
        fc2_expert_weights,
        quant_scales=quant_scales,
        input_sf=input_sf,
        swizzled_input_sf=swizzled_input_sf,
        use_mxfp8_act_scaling=use_mxfp8_act_scaling,
        activation_type=activation_type,
        clamped_relu2_limit=clamped_relu2_limit,
        ep_size=ep_size,
        ep_rank=ep_rank,
    )
    if num_active_tokens is None:
        return kernel(output_dtype, output=output)
    if CUTLASS_MOE_HAS_ACTIVE_TOKENS:
        return kernel(output_dtype, output=output, num_active_tokens=num_active_tokens)
    assert output is not None, "the emulated num_active_tokens needs an fp32 output buffer"
    # Quantized activations finalize to bf16; bf16 and fp16 activations keep their dtype.
    native_dtype = input.dtype if input.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    kernel_rows = kernel(native_dtype, enable_alltoall=True)[0]
    num_local_experts = fc1_expert_weights.shape[0]
    combine_valid_rows(
        kernel_rows,
        token_selected_experts,
        num_active_tokens,
        output,
        local_expert_offset=ep_rank * num_local_experts,
        num_local_experts=num_local_experts,
    )
    return [output]


def trtllm_fp8_block_scale_routed_moe(
    *,
    topk_ids: torch.Tensor,
    routing_bias: torch.Tensor | None,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    num_experts: int,
    top_k: int,
    n_group: int | None,
    topk_group: int | None,
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    routed_scaling_factor: float | None,
    fp8_quantization_type: int,
    activation_type: int,
    routing_method_type: int = 0,
    use_shuffled_weight: bool = False,
    weight_layout: int = 0,
    tune_max_num_tokens: int = 8192,
    do_finalize: bool = True,
    output: torch.Tensor | None = None,
    num_active_tokens: torch.Tensor | None = None,
):
    """`flashinfer.fused_moe.trtllm_fp8_block_scale_routed_moe` with `num_active_tokens`.

    Keyword-only. Forwarded unchanged when FlashInfer accepts the argument, or when it is None.
    Otherwise the kernel runs with `do_finalize=False` and `finalize_routed_rows` combines the
    FC2 rows of the live tokens into the fp32 `output`. Returns `output`, as the finalized kernel
    does.
    """
    if _trtllm_fp8_block_scale_routed_moe is None:
        raise RuntimeError("flashinfer-python is required for trtllm_fp8_block_scale_routed_moe.")
    kernel = functools.partial(
        _trtllm_fp8_block_scale_routed_moe,
        topk_ids=topk_ids,
        routing_bias=routing_bias,
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale,
        gemm1_weights=gemm1_weights,
        gemm1_weights_scale=gemm1_weights_scale,
        gemm2_weights=gemm2_weights,
        gemm2_weights_scale=gemm2_weights_scale,
        num_experts=num_experts,
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        intermediate_size=intermediate_size,
        local_expert_offset=local_expert_offset,
        local_num_experts=local_num_experts,
        routed_scaling_factor=routed_scaling_factor,
        routing_method_type=routing_method_type,
        use_shuffled_weight=use_shuffled_weight,
        weight_layout=weight_layout,
        tune_max_num_tokens=tune_max_num_tokens,
        fp8_quantization_type=fp8_quantization_type,
        activation_type=activation_type,
    )
    if num_active_tokens is None:
        return kernel(do_finalize=do_finalize, output=output)
    if ROUTED_MOE_HAS_ACTIVE_TOKENS:
        return kernel(do_finalize=do_finalize, output=output, num_active_tokens=num_active_tokens)
    assert (
        do_finalize and output is not None
    ), "the emulated num_active_tokens needs do_finalize=True and an fp32 output buffer"
    # do_finalize=False returns [gemm2_output, expert_weights, expanded_idx_to_permuted_idx].
    gemm2_output, _, expanded_idx = kernel(do_finalize=False)
    finalize_routed_rows(gemm2_output, expanded_idx, topk_ids, num_active_tokens, output)
    return output


def trtllm_bf16_routed_moe(
    *,
    topk_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm2_weights: torch.Tensor,
    num_experts: int,
    top_k: int,
    n_group: int | None,
    topk_group: int | None,
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    routed_scaling_factor: float | None,
    weight_layout: int,
    activation_type: int,
    routing_method_type: int = 0,
    use_shuffled_weight: bool = True,
    tune_max_num_tokens: int = 8192,
    do_finalize: bool = True,
    output: torch.Tensor | None = None,
    num_active_tokens: torch.Tensor | None = None,
):
    """`flashinfer.fused_moe.trtllm_bf16_routed_moe` with `num_active_tokens`.

    Keyword-only, with packed `topk_ids`. Forwarded unchanged when FlashInfer accepts the argument,
    or when it is None. Otherwise the kernel runs with `do_finalize=False` and
    `finalize_routed_rows` combines the FC2 rows of the live tokens into the fp32 `output`.
    Returns `output`, as the finalized kernel does.
    """
    if _trtllm_bf16_routed_moe is None:
        raise RuntimeError("flashinfer-python is required for trtllm_bf16_routed_moe.")
    kernel = functools.partial(
        _trtllm_bf16_routed_moe,
        topk_ids=topk_ids,
        hidden_states=hidden_states,
        gemm1_weights=gemm1_weights,
        gemm2_weights=gemm2_weights,
        num_experts=num_experts,
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        intermediate_size=intermediate_size,
        local_expert_offset=local_expert_offset,
        local_num_experts=local_num_experts,
        routed_scaling_factor=routed_scaling_factor,
        routing_method_type=routing_method_type,
        use_shuffled_weight=use_shuffled_weight,
        weight_layout=weight_layout,
        tune_max_num_tokens=tune_max_num_tokens,
        activation_type=activation_type,
    )
    if num_active_tokens is None:
        return kernel(do_finalize=do_finalize, output=output)
    if BF16_ROUTED_MOE_HAS_ACTIVE_TOKENS:
        return kernel(do_finalize=do_finalize, output=output, num_active_tokens=num_active_tokens)
    assert (
        do_finalize and output is not None
    ), "the emulated num_active_tokens needs do_finalize=True and an fp32 output buffer"
    # do_finalize=False returns [gemm2_output, expert_weights, expanded_idx_to_permuted_idx].
    gemm2_output, _, expanded_idx = kernel(do_finalize=False)
    finalize_routed_rows(gemm2_output, expanded_idx, topk_ids, num_active_tokens, output)
    return output
