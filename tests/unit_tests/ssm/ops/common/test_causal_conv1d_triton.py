# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch
import triton
import triton.language as tl

from megatron.core.ssm.ops.common.causal_conv1d_triton import causal_conv1d_update


def _requires_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")


# ---------------------- Reference Implementations ---------------------- #


def causal_conv1d_update_ref(x, conv_state, weight, bias, silu_activation):
    """Reference: linear (non-circular) causal conv1d update."""
    batch, seq_len, dim = x.shape
    width = weight.shape[1]
    state_len = conv_state.shape[-1]
    out = torch.empty_like(x)
    for b in range(batch):
        for s in range(seq_len):
            # Shift state left by 1
            conv_state[b, :, :-1] = conv_state[b, :, 1:].clone()
            conv_state[b, :, -1] = x[b, s, :]
            # Convolution over the last `width` elements
            window = conv_state[b, :, state_len - width : state_len].float()
            w = weight.float()
            val = (window * w).sum(dim=1)
            if bias is not None:
                val = val + bias.float()
            if silu_activation:
                val = val * torch.sigmoid(val)
            out[b, s, :] = val.to(x.dtype)
    return out


# ---------------------- Tests ---------------------- #


@pytest.mark.internal
class TestCausalConv1dUpdate:

    def setup_method(self, method):
        _requires_cuda()

    @pytest.mark.parametrize("width", [2, 3, 4])
    def test_linear_no_bias(self, width):
        torch.manual_seed(42)
        B, seq_len, D, state_len = 2, 3, 64, 8
        x = torch.randn(B, seq_len, D, device="cuda", dtype=torch.float32)
        conv_state_triton = torch.randn(B, D, state_len, device="cuda", dtype=torch.float32)
        conv_state_ref = conv_state_triton.clone()
        weight = torch.randn(D, width, device="cuda", dtype=torch.float32)

        result = causal_conv1d_update(
            x, conv_state_triton, weight, bias=None, silu_activation=False, conv_state_indices=None
        )
        expected = causal_conv1d_update_ref(
            x, conv_state_ref, weight, bias=None, silu_activation=False
        )

        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(conv_state_triton, conv_state_ref, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("width", [2, 3, 4])
    def test_linear_with_bias(self, width):
        torch.manual_seed(42)
        B, seq_len, D, state_len = 2, 3, 64, 8
        x = torch.randn(B, seq_len, D, device="cuda", dtype=torch.float32)
        conv_state_triton = torch.randn(B, D, state_len, device="cuda", dtype=torch.float32)
        conv_state_ref = conv_state_triton.clone()
        weight = torch.randn(D, width, device="cuda", dtype=torch.float32)
        bias = torch.randn(D, device="cuda", dtype=torch.float32)

        result = causal_conv1d_update(
            x, conv_state_triton, weight, bias=bias, silu_activation=False, conv_state_indices=None
        )
        expected = causal_conv1d_update_ref(
            x, conv_state_ref, weight, bias=bias, silu_activation=False
        )

        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("width", [2, 3, 4])
    def test_linear_with_silu(self, width):
        torch.manual_seed(42)
        B, seq_len, D, state_len = 2, 1, 64, 8
        x = torch.randn(B, seq_len, D, device="cuda", dtype=torch.float32)
        conv_state_triton = torch.randn(B, D, state_len, device="cuda", dtype=torch.float32)
        conv_state_ref = conv_state_triton.clone()
        weight = torch.randn(D, width, device="cuda", dtype=torch.float32)
        bias = torch.randn(D, device="cuda", dtype=torch.float32)

        result = causal_conv1d_update(
            x, conv_state_triton, weight, bias=bias, silu_activation="silu", conv_state_indices=None
        )
        expected = causal_conv1d_update_ref(
            x, conv_state_ref, weight, bias=bias, silu_activation=True
        )

        torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-4)

    def test_2d_input(self):
        """Test that 2D input (B, D) is handled correctly and returns 2D output."""
        torch.manual_seed(42)
        B, D, state_len, width = 2, 64, 8, 4
        x = torch.randn(B, D, device="cuda", dtype=torch.float32)
        conv_state = torch.randn(B, D, state_len, device="cuda", dtype=torch.float32)
        weight = torch.randn(D, width, device="cuda", dtype=torch.float32)

        result = causal_conv1d_update(
            x, conv_state, weight, bias=None, silu_activation=False, conv_state_indices=None
        )

        assert result.dim() == 2
        assert result.shape == (B, D)

    def test_conv_state_indices(self):
        """Test that conv_state_indices correctly maps batch to state entries."""
        torch.manual_seed(42)
        B, D, state_len, width = 2, 64, 8, 4
        num_states = 4
        x = torch.randn(B, 1, D, device="cuda", dtype=torch.float32)
        conv_state = torch.randn(num_states, D, state_len, device="cuda", dtype=torch.float32)
        weight = torch.randn(D, width, device="cuda", dtype=torch.float32)
        # Map batch 0 -> state 2, batch 1 -> state 0
        state_indices = torch.tensor([2, 0], device="cuda", dtype=torch.int32)

        # Run with indices
        conv_state_copy = conv_state.clone()
        result = causal_conv1d_update(
            x,
            conv_state_copy,
            weight,
            bias=None,
            silu_activation=False,
            conv_state_indices=state_indices,
        )

        # Run without indices by manually reordering
        conv_state_reordered = conv_state[state_indices.long()].clone()
        expected = causal_conv1d_update(
            x,
            conv_state_reordered,
            weight,
            bias=None,
            silu_activation=False,
            conv_state_indices=None,
        )

        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)

    def test_negative_state_index_zeros_output(self):
        """Padding batch entries (index < 0) should produce zero output."""
        torch.manual_seed(42)
        B, D, state_len, width = 2, 64, 8, 4
        x = torch.randn(B, 1, D, device="cuda", dtype=torch.float32)
        conv_state = torch.randn(B, D, state_len, device="cuda", dtype=torch.float32)
        weight = torch.randn(D, width, device="cuda", dtype=torch.float32)
        state_indices = torch.tensor([-1, 0], device="cuda", dtype=torch.int32)

        result = causal_conv1d_update(
            x,
            conv_state,
            weight,
            bias=None,
            silu_activation=False,
            conv_state_indices=state_indices,
        )

        # Batch 0 (padded) should be all zeros
        torch.testing.assert_close(result[0], torch.zeros(1, D, device="cuda", dtype=torch.float32))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_half_precision(self, dtype):
        torch.manual_seed(42)
        B, seq_len, D, state_len, width = 2, 1, 64, 8, 4
        x = torch.randn(B, seq_len, D, device="cuda", dtype=dtype)
        conv_state = torch.randn(B, D, state_len, device="cuda", dtype=dtype)
        weight = torch.randn(D, width, device="cuda", dtype=dtype)

        result = causal_conv1d_update(
            x, conv_state, weight, bias=None, silu_activation=False, conv_state_indices=None
        )

        assert result.dtype == dtype
        assert result.shape == (B, seq_len, D)
        assert torch.isfinite(result).all()

    @pytest.mark.parametrize("width", [2, 3, 4])
    def test_intermediate_state(self, width):
        """Test that intermediate conv states are correctly stored at each sequence step."""
        torch.manual_seed(42)
        B, seq_len, D, state_len = 2, 4, 64, 8
        x = torch.randn(B, seq_len, D, device="cuda", dtype=torch.float32)
        conv_state = torch.randn(B, D, state_len, device="cuda", dtype=torch.float32)
        weight = torch.randn(D, width, device="cuda", dtype=torch.float32)

        # Allocate intermediate state buffer: (B, seq_len, D, state_len)
        int_states = torch.zeros(B, seq_len, D, state_len, device="cuda", dtype=torch.float32)

        # Run with intermediate state recording
        conv_state_copy = conv_state.clone()
        result = causal_conv1d_update(
            x,
            conv_state_copy,
            weight,
            bias=None,
            silu_activation=False,
            conv_state_indices=None,
            intermediate_conv_states=int_states,
        )

        # Verify by running step-by-step and checking each intermediate
        conv_state_ref = conv_state.clone()
        for s in range(seq_len):
            conv_state_ref[:, :, :-1] = conv_state_ref[:, :, 1:].clone()
            conv_state_ref[:, :, -1] = x[:, s, :]
            torch.testing.assert_close(int_states[:, s, :, :], conv_state_ref, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("width", [2, 3, 4])
    def test_state_len_eq_width_fast_path(self, width):
        """Cover the ``state_len == WIDTH`` fast path (the common Mamba
        configuration where d_conv == width).

        The other tests use ``state_len = 8`` so they always fall through to
        the explicit shift loop. Here ``state_len = width`` exercises the
        register-resident shift and the matching ``HAS_INT_STATE`` branch.
        """
        torch.manual_seed(42)
        B, seq_len, D = 2, 4, 64
        state_len = width
        x = torch.randn(B, seq_len, D, device="cuda", dtype=torch.float32)
        conv_state_initial = torch.randn(B, D, state_len, device="cuda", dtype=torch.float32)
        weight = torch.randn(D, width, device="cuda", dtype=torch.float32)
        int_states = torch.zeros(B, seq_len, D, state_len, device="cuda", dtype=torch.float32)

        conv_state_triton = conv_state_initial.clone()
        conv_state_ref = conv_state_initial.clone()

        result = causal_conv1d_update(
            x,
            conv_state_triton,
            weight,
            bias=None,
            silu_activation=False,
            conv_state_indices=None,
            intermediate_conv_states=int_states,
        )
        expected = causal_conv1d_update_ref(
            x, conv_state_ref, weight, bias=None, silu_activation=False
        )

        # Output and final state match the reference.
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(conv_state_triton, conv_state_ref, atol=1e-5, rtol=1e-5)

        # Per-step intermediate states match a manual replay.
        replay_state = conv_state_initial.clone()
        for s in range(seq_len):
            replay_state[:, :, :-1] = replay_state[:, :, 1:].clone()
            replay_state[:, :, -1] = x[:, s, :]
            torch.testing.assert_close(int_states[:, s, :, :], replay_state, atol=1e-5, rtol=1e-5)

    def test_intermediate_state_with_indices(self):
        """Test intermediate states work correctly with conv_state_indices mapping."""
        torch.manual_seed(42)
        B, seq_len, D, state_len, width = 2, 3, 64, 8, 4
        num_states = 4
        x = torch.randn(B, seq_len, D, device="cuda", dtype=torch.float32)
        conv_state = torch.randn(num_states, D, state_len, device="cuda", dtype=torch.float32)
        weight = torch.randn(D, width, device="cuda", dtype=torch.float32)
        state_indices = torch.tensor([2, 0], device="cuda", dtype=torch.int32)

        # Intermediate states are indexed by state_batch_coord (i.e., req index, not batch index)
        int_states = torch.zeros(
            num_states, seq_len, D, state_len, device="cuda", dtype=torch.float32
        )

        conv_state_copy = conv_state.clone()
        result = causal_conv1d_update(
            x,
            conv_state_copy,
            weight,
            bias=None,
            silu_activation=False,
            conv_state_indices=state_indices,
            intermediate_conv_states=int_states,
        )

        # The final intermediate state at last seq step should match the final conv_state
        for b_idx in range(B):
            req_idx = state_indices[b_idx].item()
            torch.testing.assert_close(
                int_states[req_idx, seq_len - 1, :, :],
                conv_state_copy[req_idx, :, :],
                atol=1e-5,
                rtol=1e-5,
            )


# ---------------------- Pre-change kernel (bit-exactness reference) ---------------------- #
#
# Frozen copy of the 64-channel-block kernel that the one-channel-per-thread register-window kernel
# replaced (PDL wait removed). The new kernel must reproduce its out, state and snapshots bit for
# bit; test_matches_pre_change_kernel documents the two output-only exceptions.


@triton.jit
def _pre_change_conv1d_update_kernel(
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
    batch,
    seq_len,
    dim,
    state_len,
    WIDTH: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_STATE_INDICES: tl.constexpr,
    HAS_INT_STATE: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    BATCH_INVARIANT: tl.constexpr,
):
    batch_id = tl.program_id(0)
    channel_block_id = tl.program_id(1)

    channel_offsets = channel_block_id * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    mask = channel_offsets < dim

    if HAS_STATE_INDICES:
        state_batch_coord = tl.load(conv_state_indices_ptr + batch_id).to(tl.int64)
    else:
        state_batch_coord = batch_id.to(tl.int64)

    conv_state_ptrs = (
        conv_state_ptr
        + state_batch_coord * conv_state_b_stride
        + channel_offsets * conv_state_c_stride
    )
    weight_ptrs = weight_ptr + channel_offsets * weight_c_stride

    if state_batch_coord < 0:
        for s in range(seq_len):
            out_ptrs = (
                out_ptr
                + batch_id * out_b_stride
                + s * out_s_stride
                + channel_offsets * out_c_stride
            )
            tl.store(out_ptrs, 0.0, mask=mask)
        return

    if HAS_BIAS:
        bias_val = tl.load(bias_ptr + channel_offsets * bias_stride, mask=mask).to(tl.float32)
    else:
        bias_val = tl.zeros([BLOCK_DIM], dtype=tl.float32)

    if WIDTH == 2:
        w0 = tl.load(weight_ptrs + 0 * weight_width_stride, mask=mask).to(tl.float32)
        w1 = tl.load(weight_ptrs + 1 * weight_width_stride, mask=mask).to(tl.float32)
    elif WIDTH == 3:
        w0 = tl.load(weight_ptrs + 0 * weight_width_stride, mask=mask).to(tl.float32)
        w1 = tl.load(weight_ptrs + 1 * weight_width_stride, mask=mask).to(tl.float32)
        w2 = tl.load(weight_ptrs + 2 * weight_width_stride, mask=mask).to(tl.float32)
    elif WIDTH == 4:
        w0 = tl.load(weight_ptrs + 0 * weight_width_stride, mask=mask).to(tl.float32)
        w1 = tl.load(weight_ptrs + 1 * weight_width_stride, mask=mask).to(tl.float32)
        w2 = tl.load(weight_ptrs + 2 * weight_width_stride, mask=mask).to(tl.float32)
        w3 = tl.load(weight_ptrs + 3 * weight_width_stride, mask=mask).to(tl.float32)

    x_val_0 = tl.zeros([BLOCK_DIM], dtype=tl.float32)
    x_val_1 = tl.zeros([BLOCK_DIM], dtype=tl.float32)
    x_val_2 = tl.zeros([BLOCK_DIM], dtype=tl.float32)
    x_val_3 = tl.zeros([BLOCK_DIM], dtype=tl.float32)

    for s in range(seq_len):
        x_ptrs = x_ptr + batch_id * x_b_stride + s * x_s_stride + channel_offsets * x_c_stride
        out_ptrs = (
            out_ptr + batch_id * out_b_stride + s * out_s_stride + channel_offsets * out_c_stride
        )

        if WIDTH >= 2:
            x_val_0 = tl.load(
                conv_state_ptrs + (state_len - WIDTH + 1) * conv_state_l_stride, mask=mask
            ).to(tl.float32)
        if WIDTH >= 3:
            x_val_1 = tl.load(
                conv_state_ptrs + (state_len - WIDTH + 2) * conv_state_l_stride, mask=mask
            ).to(tl.float32)
        if WIDTH >= 4:
            x_val_2 = tl.load(
                conv_state_ptrs + (state_len - WIDTH + 3) * conv_state_l_stride, mask=mask
            ).to(tl.float32)

        x_val = tl.load(x_ptrs, mask=mask)

        if state_len == WIDTH:
            out_dtype = conv_state_ptrs.dtype.element_ty
            if WIDTH >= 2:
                tl.store(
                    conv_state_ptrs + 0 * conv_state_l_stride, x_val_0.to(out_dtype), mask=mask
                )
            if WIDTH >= 3:
                tl.store(
                    conv_state_ptrs + 1 * conv_state_l_stride, x_val_1.to(out_dtype), mask=mask
                )
            if WIDTH >= 4:
                tl.store(
                    conv_state_ptrs + 2 * conv_state_l_stride, x_val_2.to(out_dtype), mask=mask
                )
        else:
            i = 0
            while i < state_len - 1:
                val = tl.load(conv_state_ptrs + (i + 1) * conv_state_l_stride, mask=mask)
                tl.store(conv_state_ptrs + i * conv_state_l_stride, val, mask=mask)
                i += 1

        tl.store(conv_state_ptrs + (state_len - 1) * conv_state_l_stride, x_val, mask=mask)

        if HAS_INT_STATE:
            if state_len == WIDTH:
                int_base = (
                    int_state_ptr
                    + state_batch_coord * int_state_b_stride
                    + s * int_state_s_stride
                    + channel_offsets * int_state_c_stride
                )
                out_dtype = int_base.dtype.element_ty
                if WIDTH >= 2:
                    tl.store(int_base + 0 * int_state_l_stride, x_val_0.to(out_dtype), mask=mask)
                if WIDTH >= 3:
                    tl.store(int_base + 1 * int_state_l_stride, x_val_1.to(out_dtype), mask=mask)
                if WIDTH >= 4:
                    tl.store(int_base + 2 * int_state_l_stride, x_val_2.to(out_dtype), mask=mask)
                tl.store(int_base + (state_len - 1) * int_state_l_stride, x_val, mask=mask)
            else:
                i = 0
                while i < state_len:
                    val = tl.load(conv_state_ptrs + i * conv_state_l_stride, mask=mask)
                    int_ptr = (
                        int_state_ptr
                        + state_batch_coord * int_state_b_stride
                        + s * int_state_s_stride
                        + channel_offsets * int_state_c_stride
                        + i * int_state_l_stride
                    )
                    tl.store(int_ptr, val, mask=mask)
                    i += 1

        x_val_f32 = x_val.to(tl.float32)
        if WIDTH == 2:
            x_val_1 = x_val_f32
        elif WIDTH == 3:
            x_val_2 = x_val_f32
        elif WIDTH == 4:
            x_val_3 = x_val_f32

        out_val = bias_val
        if WIDTH == 2:
            out_val += w0 * x_val_0 + w1 * x_val_1
        elif WIDTH == 3:
            out_val += w0 * x_val_0 + w1 * x_val_1 + w2 * x_val_2
        elif WIDTH == 4:
            if BATCH_INVARIANT:
                out_val += w0 * x_val_0
                out_val += w1 * x_val_1
                out_val += w2 * x_val_2
                out_val += w3 * x_val_3
            else:
                out_val += w0 * x_val_0 + w1 * x_val_1 + w2 * x_val_2 + w3 * x_val_3

        if SILU_ACTIVATION:
            out_val = out_val * tl.sigmoid(out_val)

        tl.store(out_ptrs, out_val.to(out_ptrs.dtype.element_ty), mask=mask)


def _pre_change_conv1d_update(
    x, conv_state, weight, bias, conv_state_indices, int_states, batch_invariant=False
):
    batch, seq_len, dim = x.shape
    out = torch.empty_like(x)
    its = int_states.stride() if int_states is not None else (0, 0, 0, 0)
    _pre_change_conv1d_update_kernel[(batch, triton.cdiv(dim, 64))](
        x,
        *x.stride(),
        conv_state,
        *conv_state.stride(),
        int_states if int_states is not None else x,
        *its,
        weight,
        weight.stride(0),
        weight.stride(1),
        bias if bias is not None else x,
        bias.stride(0) if bias is not None else 0,
        out,
        *out.stride(),
        conv_state_indices if conv_state_indices is not None else x,
        batch,
        seq_len,
        dim,
        conv_state.shape[-1],
        WIDTH=weight.shape[-1],
        BLOCK_DIM=64,
        HAS_BIAS=bias is not None,
        HAS_STATE_INDICES=conv_state_indices is not None,
        HAS_INT_STATE=int_states is not None,
        SILU_ACTIVATION=True,
        BATCH_INVARIANT=batch_invariant,
    )
    return out


_SLOTS = 160


def _decode_inputs(
    dim, batch, seq_len, n_pad, width, state_len, x_dtype, state_dtype, int_dtype, seed
):
    """Decode-shaped inputs: x is a column slice of a wider projection, states are gathered by
    slot index, padding rows (index -1) are interleaved."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_dtype = torch.float32 if x_dtype == torch.float32 else x_dtype
    proj = torch.randn(batch, seq_len, dim + 96, device="cuda", generator=g).to(x_dtype)
    x = proj[:, :, 32 : 32 + dim]
    weight = torch.randn(dim, width, device="cuda", generator=g).to(w_dtype)
    bias = torch.randn(dim, device="cuda", generator=g).to(w_dtype)
    state = torch.randn(_SLOTS, dim, state_len, device="cuda", generator=g).to(state_dtype)
    snaps = torch.full(
        (_SLOTS, max(seq_len, 1), dim, state_len), 7.0, device="cuda", dtype=int_dtype
    )
    idx = torch.randperm(_SLOTS, generator=torch.Generator().manual_seed(seed))[:batch]
    idx[torch.randperm(batch, generator=torch.Generator().manual_seed(seed + 1))[:n_pad]] = -1
    return x, weight, bias, state, snaps, idx.to(device="cuda", dtype=torch.int32)


def _bits_equal(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32


@pytest.mark.internal
class TestCausalConv1dUpdateLayout:
    """The one-channel-per-thread kernel against the pre-change kernel and against serial decode."""

    def setup_method(self, method):
        _requires_cuda()

    @pytest.mark.parametrize(
        "dim, batch, seq_len, n_pad, width, state_len, x_dtype, state_dtype, int_dtype",
        [
            # Decode: bf16 x and weights, fp32 state and snapshots, speculative and plain.
            (3584, 37, 3, 5, 4, 4, _BF16, _FP32, _FP32),
            (3584, 37, 1, 5, 4, 4, _BF16, _FP32, None),
            (4096, 128, 3, 17, 4, 4, _BF16, _FP32, _FP32),
            (4096, 1, 1, 0, 4, 4, _BF16, _FP32, _FP32),
            (2048 + 32, 9, 0, 2, 4, 4, _BF16, _FP32, _FP32),
            (100, 9, 4, 2, 4, 4, _BF16, _FP32, _FP32),
            # Dtype mixes.
            (1000, 16, 3, 2, 4, 4, _BF16, _BF16, _BF16),
            (1000, 16, 3, 2, 4, 4, _FP16, _FP16, _FP16),
            (1000, 16, 3, 2, 4, 4, _FP32, _FP32, _FP32),
            (1000, 16, 3, 2, 4, 4, _FP32, _BF16, _BF16),
            (1000, 16, 3, 2, 4, 4, _FP32, _BF16, _FP32),
            # Widths 2/3/4 with state_len = width - 1, width, and longer than width.
            *[
                (1000, 5, s, 1, w, sl, _FP32, _FP32, _FP32)
                for w in (2, 3, 4)
                for sl in (w - 1, w, 8)
                for s in (1, 4)
            ],
        ],
    )
    @pytest.mark.parametrize("graph", [False, True])
    @pytest.mark.parametrize("batch_invariant", [False, True])
    def test_matches_pre_change_kernel(
        self,
        dim,
        batch,
        seq_len,
        n_pad,
        width,
        state_len,
        x_dtype,
        state_dtype,
        int_dtype,
        graph,
        batch_invariant,
    ):
        if batch_invariant and width != 4:
            pytest.skip("batch_invariant only changes the width-4 tap sum")
        x, weight, bias, state0, snaps0, idx = _decode_inputs(
            dim,
            batch,
            seq_len,
            n_pad,
            width,
            state_len,
            x_dtype,
            state_dtype,
            int_dtype or state_dtype,
            seed=dim + batch + seq_len + width + state_len,
        )
        ref_state, ref_snaps = state0.clone(), snaps0.clone()
        ref_out = _pre_change_conv1d_update(
            x, ref_state, weight, bias, idx, ref_snaps if int_dtype else None, batch_invariant
        )

        state, snaps = state0.clone(), snaps0.clone()

        def new():
            return causal_conv1d_update(
                x,
                state,
                weight,
                bias,
                "silu",
                idx,
                intermediate_conv_states=snaps if int_dtype else None,
                batch_invariant=batch_invariant,
            )

        with torch.inference_mode():  # PDL launch path
            if graph:
                new()  # compile outside capture
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = new()
                state.copy_(state0)
                snaps.copy_(snaps0)
                g.replay()
            else:
                out = new()
        torch.cuda.synchronize()

        assert _bits_equal(state, ref_state)
        assert _bits_equal(snaps, ref_snaps)
        if x_dtype == _FP32 and state_dtype == _BF16:
            # Exception 1: fp32 x into a bf16 state. The output may differ from the old kernel in
            # the last bit (<= ~1.5e-6); state and snapshots stay bit-exact. The old kernel itself
            # differs the same way when built with 128 instead of 64 channels per program: the
            # compiler's FMA contraction of the tap sum depends on how many elements each thread
            # holds, and only this mix (an fp32 current tap against bf16-rounded history taps)
            # exposes it. No caller uses it: Mamba and GDN cast x to the state dtype, and GDP decodes
            # bf16 x into an fp32 state.
            torch.testing.assert_close(out, ref_out, rtol=0, atol=4e-6)
        elif width == 3 and x_dtype == _FP32 and seq_len == 1:
            # Exception 2: all-fp32 width-3 one-token launches, output only. The old kernel was
            # compiled separately for seq_len == 1 and contracted the width-3 tap sum differently
            # there, so its one-token launches did not match its multi-token launches. The new kernel
            # does not specialize seq_len (see test_multi_token_matches_serial_decode) and matches
            # the old multi-token result instead. Decode convs are width 4.
            torch.testing.assert_close(out, ref_out, rtol=0, atol=4e-6)
        else:
            assert _bits_equal(out, ref_out)

    @pytest.mark.parametrize(
        "x_dtype, state_dtype, int_dtype",
        [
            (_BF16, _FP32, _FP32),  # GDP decode
            (_FP32, _BF16, _BF16),
            (_FP32, _BF16, _FP32),
            (_BF16, _BF16, _BF16),
            (_FP16, _FP16, _FP16),
            (_FP32, _FP32, _FP32),
        ],
    )
    @pytest.mark.parametrize(
        "width, state_len, batch_invariant",
        [(2, 2, False), (3, 2, False), (3, 3, False), (4, 3, False), (4, 4, False), (4, 8, False)]
        + [(4, 3, True), (4, 4, True), (4, 8, True)],
    )
    def test_multi_token_matches_serial_decode(
        self, x_dtype, state_dtype, int_dtype, width, state_len, batch_invariant
    ):
        """An S-token launch (speculative decode) equals S one-token launches bit for bit: output,
        final state and per-token snapshots. Each token enters the window rounded to the state
        dtype, exactly as if it had been stored to and re-read from conv_state, and one-token and
        multi-token launches run the same compiled code (seq_len is not specialized)."""

        def conv(x, state, weight, bias, idx, snaps):
            return causal_conv1d_update(
                x,
                state,
                weight,
                bias,
                "silu",
                idx,
                intermediate_conv_states=snaps,
                batch_invariant=batch_invariant,
            )

        seq_len = 4
        x, weight, bias, state0, snaps0, idx = _decode_inputs(
            1000, 6, seq_len, 1, width, state_len, x_dtype, state_dtype, int_dtype, seed=width
        )
        state, snaps = state0.clone(), snaps0.clone()
        out = conv(x, state, weight, bias, idx, snaps)

        serial_state = state0.clone()
        serial_out, serial_snaps = [], []
        for s in range(seq_len):
            snap = torch.full_like(snaps0[:, :1], 7.0)
            serial_out.append(conv(x[:, s : s + 1], serial_state, weight, bias, idx, snap))
            serial_snaps.append(snap)
        live = idx[idx >= 0].long()

        assert _bits_equal(out, torch.cat(serial_out, dim=1))
        assert _bits_equal(state, serial_state)
        assert _bits_equal(snaps[live], torch.cat(serial_snaps, dim=1)[live])
