# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

# Some of this code was adopted from https://github.com/Dao-AILab/causal-conv1d/
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

import torch

try:
    import triton
    import triton.language as tl

    from megatron.core.inference.triton_pdl import gdc_wait, pdl_kwargs

    HAVE_TRITON = True
except ImportError:
    from unittest.mock import MagicMock

    from megatron.core.utils import null_decorator

    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()
    HAVE_TRITON = False


# One channel per thread: each program covers BLOCK_C channels with num_warps * 32 threads.
_NUM_WARPS = 4
_BLOCK_C = 32 * _NUM_WARPS


# seq_len is not specialized: a one-token launch then runs the same code as a multi-token
# (speculative decode) launch, so both round and contract identically and an S-token launch equals
# S one-token launches bit for bit.
@triton.jit(do_not_specialize=["seq_len"])
def causal_conv1d_update_kernel(
    x_ptr,
    x_b_stride,
    x_s_stride,
    x_c_stride,
    conv_state_ptr,
    conv_state_b_stride,
    conv_state_c_stride,
    conv_state_l_stride,
    int_state_ptr,
    int_state_b_stride,
    int_state_s_stride,
    int_state_c_stride,
    int_state_l_stride,
    weight_ptr,
    weight_c_stride,
    weight_width_stride,
    bias_ptr,
    bias_stride,
    out_ptr,
    out_b_stride,
    out_s_stride,
    out_c_stride,
    conv_state_indices_ptr,
    seq_len,
    dim,
    STATE_LEN: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_STATE_INDICES: tl.constexpr,
    HAS_INT_STATE: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    BATCH_INVARIANT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Triton implementation of causal_conv1d_update (kernel).

    Each thread owns one channel. With STATE_LEN == WIDTH (every model's decode state) the
    window lives in registers for the whole launch: the state is read once and written once
    however many tokens are processed, and each token's snapshot is written from registers.

    Numerics match one-token-at-a-time decode: a token enters the window rounded to the state
    dtype (as if it had been stored to and re-read from ``conv_state``), and only the current
    token's own tap uses the unrounded input.
    """
    if USE_PDL:
        gdc_wait()
    batch_id = tl.program_id(0)
    channels = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = channels < dim

    # int64: slot * conv_state_b_stride can exceed 2^31 elements on large state pools.
    if HAS_STATE_INDICES:
        slot = tl.load(conv_state_indices_ptr + batch_id).to(tl.int64)
    else:
        slot = batch_id.to(tl.int64)
    out_ptrs = out_ptr + batch_id.to(tl.int64) * out_b_stride + channels * out_c_stride

    if slot < 0:
        # Padding row: zero output, no state access.
        for s in range(seq_len):
            tl.store(out_ptrs + s * out_s_stride, 0.0, mask=mask)
        return

    state_dtype = conv_state_ptr.dtype.element_ty
    state_ptrs = conv_state_ptr + slot * conv_state_b_stride + channels * conv_state_c_stride
    if HAS_INT_STATE:
        int_dtype = int_state_ptr.dtype.element_ty
        int_ptrs = int_state_ptr + slot * int_state_b_stride + channels * int_state_c_stride
    x_ptrs = x_ptr + batch_id.to(tl.int64) * x_b_stride + channels * x_c_stride

    if HAS_BIAS:
        bias_val = tl.load(bias_ptr + channels * bias_stride, mask=mask).to(tl.float32)
    else:
        bias_val = tl.zeros([BLOCK_C], dtype=tl.float32)
    weight_ptrs = weight_ptr + channels * weight_c_stride
    if WIDTH == 2:
        w0 = tl.load(weight_ptrs, mask=mask).to(tl.float32)
        w1 = tl.load(weight_ptrs + 1 * weight_width_stride, mask=mask).to(tl.float32)
    elif WIDTH == 3:
        w0 = tl.load(weight_ptrs, mask=mask).to(tl.float32)
        w1 = tl.load(weight_ptrs + 1 * weight_width_stride, mask=mask).to(tl.float32)
        w2 = tl.load(weight_ptrs + 2 * weight_width_stride, mask=mask).to(tl.float32)
    elif WIDTH == 4:
        w0 = tl.load(weight_ptrs, mask=mask).to(tl.float32)
        w1 = tl.load(weight_ptrs + 1 * weight_width_stride, mask=mask).to(tl.float32)
        w2 = tl.load(weight_ptrs + 2 * weight_width_stride, mask=mask).to(tl.float32)
        w3 = tl.load(weight_ptrs + 3 * weight_width_stride, mask=mask).to(tl.float32)

    # History taps h_k = window position (STATE_LEN - WIDTH + 1 + k) before the token.
    h0 = tl.load(state_ptrs + (STATE_LEN - WIDTH + 1) * conv_state_l_stride, mask=mask).to(
        tl.float32
    )
    if WIDTH >= 3:
        h1 = tl.load(state_ptrs + (STATE_LEN - WIDTH + 2) * conv_state_l_stride, mask=mask).to(
            tl.float32
        )
    if WIDTH >= 4:
        h2 = tl.load(state_ptrs + (STATE_LEN - WIDTH + 3) * conv_state_l_stride, mask=mask).to(
            tl.float32
        )
    # Software-pipelined input: token s + 1 is loaded while token s is processed.
    x_next = tl.load(x_ptrs, mask=mask & (seq_len > 0))
    # Window position 0 after the last token (STATE_LEN == WIDTH): the tap the last token shifted
    # out. Only stored when seq_len > 0, so its initial value is never written.
    first = tl.zeros([BLOCK_C], dtype=tl.float32)

    for s in range(seq_len):
        x_val = x_next
        x_next = tl.load(x_ptrs + (s + 1) * x_s_stride, mask=mask & (s + 1 < seq_len))
        x_f32 = x_val.to(tl.float32)
        x_state = x_val.to(state_dtype).to(tl.float32)

        if STATE_LEN == WIDTH:
            if HAS_INT_STATE:
                # Snapshot = window after this token: the taps, then the raw input.
                snap_ptrs = int_ptrs + s * int_state_s_stride
                tl.store(snap_ptrs, h0.to(int_dtype), mask=mask)
                if WIDTH >= 3:
                    tl.store(snap_ptrs + 1 * int_state_l_stride, h1.to(int_dtype), mask=mask)
                if WIDTH >= 4:
                    tl.store(snap_ptrs + 2 * int_state_l_stride, h2.to(int_dtype), mask=mask)
                tl.store(
                    snap_ptrs + (WIDTH - 1) * int_state_l_stride, x_val.to(int_dtype), mask=mask
                )
        else:
            # Longer (or shorter) state than the conv window: shift the state in memory.
            for i in range(STATE_LEN - 1):
                val = tl.load(state_ptrs + (i + 1) * conv_state_l_stride, mask=mask)
                tl.store(state_ptrs + i * conv_state_l_stride, val, mask=mask)
            tl.store(state_ptrs + (STATE_LEN - 1) * conv_state_l_stride, x_val, mask=mask)
            if HAS_INT_STATE:
                for i in range(STATE_LEN):
                    val = tl.load(state_ptrs + i * conv_state_l_stride, mask=mask)
                    tl.store(
                        int_ptrs + s * int_state_s_stride + i * int_state_l_stride, val, mask=mask
                    )

        out_val = bias_val
        if WIDTH == 2:
            out_val += w0 * h0 + w1 * x_f32
        elif WIDTH == 3:
            out_val += w0 * h0 + w1 * h1 + w2 * x_f32
        elif WIDTH == 4:
            if BATCH_INVARIANT:
                # Match training and varlen prefill: include bias before the taps.
                out_val += w0 * h0
                out_val += w1 * h1
                out_val += w2 * h2
                out_val += w3 * x_f32
            else:
                out_val += w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_f32
        if SILU_ACTIVATION:
            out_val = out_val * tl.sigmoid(out_val)
        tl.store(out_ptrs + s * out_s_stride, out_val.to(out_ptr.dtype.element_ty), mask=mask)

        # The next token sees this one as stored in the state dtype.
        first = h0
        if WIDTH == 2:
            h0 = x_state
        elif WIDTH == 3:
            h0 = h1
            h1 = x_state
        elif WIDTH == 4:
            h0 = h1
            h1 = h2
            h2 = x_state

    if STATE_LEN == WIDTH:
        if seq_len > 0:
            tl.store(state_ptrs, first.to(state_dtype), mask=mask)
            if WIDTH == 2:
                tl.store(state_ptrs + 1 * conv_state_l_stride, h0.to(state_dtype), mask=mask)
            elif WIDTH == 3:
                tl.store(state_ptrs + 1 * conv_state_l_stride, h0.to(state_dtype), mask=mask)
                tl.store(state_ptrs + 2 * conv_state_l_stride, h1.to(state_dtype), mask=mask)
            elif WIDTH == 4:
                tl.store(state_ptrs + 1 * conv_state_l_stride, h0.to(state_dtype), mask=mask)
                tl.store(state_ptrs + 2 * conv_state_l_stride, h1.to(state_dtype), mask=mask)
                tl.store(state_ptrs + 3 * conv_state_l_stride, h2.to(state_dtype), mask=mask)


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    silu_activation: bool,
    conv_state_indices: torch.Tensor | None,
    intermediate_conv_states: torch.Tensor | None = None,
    *,
    batch_invariant: bool = False,
) -> torch.Tensor:
    """Update causal-convolution history and return the convolved inputs.

    ``batch_invariant`` matches training/prefill bias accumulation for width four.
    """

    # Check if input is 2D, temporarily treat as 3D for uniform processing
    is_2d = x.dim() == 2
    if is_2d:
        x = x.unsqueeze(1)

    batch, seq_len, dim = x.shape
    out = torch.empty_like(x)
    state_len = conv_state.shape[-1]
    width = weight.shape[-1]

    if bias is not None:
        bias_stride = bias.stride(0)
        has_bias = True
    else:
        bias = x  # Dummy pointer
        bias_stride = 0
        has_bias = False

    if conv_state_indices is not None:
        has_state_indices = True
    else:
        conv_state_indices = x  # Dummy pointer
        has_state_indices = False

    # Extract intermediate state strides if provided
    if intermediate_conv_states is not None:
        has_int_state = True
        int_state_ptr = intermediate_conv_states
        int_state_b_stride = intermediate_conv_states.stride(0)
        int_state_s_stride = intermediate_conv_states.stride(1)
        int_state_c_stride = intermediate_conv_states.stride(2)
        int_state_l_stride = intermediate_conv_states.stride(3)
    else:
        has_int_state = False
        int_state_ptr = x  # Dummy pointer
        int_state_b_stride = 0
        int_state_s_stride = 0
        int_state_c_stride = 0
        int_state_l_stride = 0

    grid = (batch, triton.cdiv(dim, _BLOCK_C))

    causal_conv1d_update_kernel[grid](
        x,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        conv_state,
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        int_state_ptr,
        int_state_b_stride,
        int_state_s_stride,
        int_state_c_stride,
        int_state_l_stride,
        weight,
        weight.stride(0),
        weight.stride(1),
        bias,
        bias_stride,
        out,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        conv_state_indices,
        seq_len,
        dim,
        STATE_LEN=state_len,
        WIDTH=width,
        BLOCK_C=_BLOCK_C,
        HAS_BIAS=has_bias,
        HAS_STATE_INDICES=has_state_indices,
        HAS_INT_STATE=has_int_state,
        SILU_ACTIVATION=silu_activation == "silu",
        BATCH_INVARIANT=batch_invariant,
        num_warps=_NUM_WARPS,
        **pdl_kwargs(),
    )

    if is_2d:
        out = out.squeeze(1)

    return out
