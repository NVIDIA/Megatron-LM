# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for MXFP8 quantization.

Tests cover:
- mxfp8_quantize (Triton kernel): data and swizzled scales vs PyTorch reference
- MXFP8Tensor.from_bf16: both 'triton' and 'flashinfer' backends
- MXFP8Tensor.scale_2d: reshape correctness
"""

import math

import pytest
import torch

from megatron.core.inference.quantization.mxfp8_quantize import mxfp8_quantize, mxfp8_quantize_into
from megatron.core.inference.quantization.mxfp8_tensor import HAVE_FLASHINFER, MXFP8Tensor

# FlashInfer's MXFP8 quantization kernel requires Blackwell (SM 100+); on older GPUs its
# ``backend="flashinfer"`` path raises, so the cases that run it are skipped there.
FLASHINFER_MXFP8_QUANTIZE = (
    HAVE_FLASHINFER and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10
)

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.internal,
]


def ceil_div(a, b):
    return (a + b - 1) // b


# ──────────────────────────────────────────────────────────────────────
# Reference functions from PyTorch
# https://github.com/pytorch/pytorch/blob/main/torch/testing/_internal/common_quantized.py#L578
# ──────────────────────────────────────────────────────────────────────


def ref_to_mxfp(data_hp: torch.Tensor, block_size: int = 32, format: str = "mxfp8"):
    if data_hp.dtype not in (torch.bfloat16, torch.float):
        raise AssertionError(f"{data_hp.dtype} is not supported yet")
    if data_hp.shape[-1] % block_size != 0:
        raise AssertionError(
            f"the last dimension of shape {data_hp.shape} must be divisible by block_size {block_size}"
        )
    if not data_hp.is_contiguous():
        raise AssertionError("unsupported: data_hp must be contiguous")

    orig_shape = data_hp.shape
    data_hp = data_hp.reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)

    max_abs = torch.amax(torch.abs(data_hp), -1).unsqueeze(-1)

    data_hp = data_hp.to(torch.float32)
    max_abs = max_abs.to(torch.float32)

    if format == "mxfp8":
        F8E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448.0
        max_pos = F8E4M3_MAX
    elif format == "mxfp4":
        F4E2M1_MAX = 6.0
        max_pos = F4E2M1_MAX

    # RCEIL
    def _to_mx_rceil(
        data_hp: torch.Tensor, max_abs: torch.Tensor, max_pos: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        E8M0_EXPONENT_BIAS = 127
        descale = max_abs / max_pos
        exponent = torch.where(
            torch.isnan(descale),
            0xFF,  # Handle biased exponent for nan
            (
                torch.clamp(
                    torch.ceil(torch.log2(descale)), min=-E8M0_EXPONENT_BIAS, max=E8M0_EXPONENT_BIAS
                )
                + E8M0_EXPONENT_BIAS
            ).to(torch.uint8),
        )

        descale_fp = torch.where(
            exponent == 0, 1.0, torch.exp2(E8M0_EXPONENT_BIAS - exponent.to(torch.float32))
        )

        # scale and saturated cast the data elements to max of target dtype
        data_lp = torch.clamp(data_hp * descale_fp, min=-1 * max_pos, max=max_pos)
        return exponent, data_lp

    scale_e8m0_biased, data_lp = _to_mx_rceil(data_hp, max_abs, max_pos)

    # cast to target dtype
    data_lp = data_lp.to(torch.float8_e4m3fn)
    data_lp = data_lp.reshape(orig_shape)

    scale_e8m0_biased = scale_e8m0_biased.view(torch.float8_e8m0fnu)
    scale_e8m0_biased = scale_e8m0_biased.squeeze(-1)
    return scale_e8m0_biased, data_lp


def ref_swizzle(input_matrix) -> torch.Tensor:
    """Rearrange a scale matrix into cuBLAS 2D blocked (swizzled) layout.

    See: https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout

    Args:
        input_matrix: Input tensor of shape (H, W)

    Returns:
        Flattened swizzled tensor.
    """
    rows, cols = input_matrix.shape
    n_row_blocks = ceil_div(rows, 128)
    n_col_blocks = ceil_div(cols, 4)

    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4

    padded = input_matrix
    if (rows, cols) != (padded_rows, padded_cols):
        padded = torch.zeros(
            (padded_rows, padded_cols), device=input_matrix.device, dtype=input_matrix.dtype
        )
        padded[:rows, :cols] = input_matrix

    blocks = padded.view(n_row_blocks, 128, n_col_blocks, 4).permute(0, 2, 1, 3)
    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)

    return rearranged.flatten()


def exact_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact MXFP8 encoding of a 2D tensor: E8M0 scale bytes [M, K // 32] and E4M3 data.

    Each group of 32 takes the smallest power-of-two scale X >= 2^-127 (the smallest E8M0
    value) with max |x| / X <= 448, and its elements are x / X rounded to nearest even. Unlike
    ref_to_mxfp, which multiplies groups at the smallest scale by 1, it keeps x / X for them.
    """
    groups = x.detach().cpu().double().reshape(x.shape[0], -1, 32)
    exponents = []
    for amax in groups.abs().amax(dim=-1).flatten().tolist():
        exponent = -127
        while amax > math.ldexp(448.0, exponent):
            exponent += 1
        exponents.append(exponent)
    inv_scales = torch.tensor([math.ldexp(1.0, -e) for e in exponents], dtype=torch.float64)
    data = groups * inv_scales.reshape(groups.shape[:2] + (1,))
    scales = torch.tensor(exponents).reshape(groups.shape[:2]) + 127
    return scales.to(torch.uint8), data.float().to(torch.float8_e4m3fn).reshape(x.shape)


# ──────────────────────────────────────────────────────────────────────
# mxfp8_quantize (Triton kernel)
# ──────────────────────────────────────────────────────────────────────


class TestMxfp8Quantize:

    @staticmethod
    def _make_layout_input(layout, dtype):
        if layout == "transpose":
            return torch.randn(160, 129, device="cuda", dtype=dtype).t()
        if layout == "row_slice":
            return torch.randn(258, 160, device="cuda", dtype=dtype)[::2]
        if layout == "column_slice":
            return torch.randn(129, 320, device="cuda", dtype=dtype)[:, ::2]
        if layout == "offset":
            return torch.randn(130, 160, device="cuda", dtype=dtype)[1:]
        return torch.randn(129, 160, device="cuda", dtype=dtype)

    @pytest.mark.parametrize(
        "layout", ["transpose", "row_slice", "column_slice", "offset", "contiguous"]
    )
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    @pytest.mark.parametrize("api", ["allocate", "into_uint8", "into_e8m0", "tensor"])
    def test_input_layout_matches_contiguous(self, layout, dtype, api):
        """Read logical values for each layout without changing inputs or output storage."""
        x = self._make_layout_input(layout, dtype)
        original = x.clone()
        expected_data, expected_scale = mxfp8_quantize(x.contiguous())

        if api == "allocate":
            data, scale = mxfp8_quantize(x)
        elif api == "tensor":
            quantized = MXFP8Tensor.from_bf16(x, backend="triton")
            data, scale = quantized.data, quantized.scale
        else:
            data = torch.empty_like(expected_data)
            scale = torch.full_like(expected_scale.view(torch.uint8), 0xFF)
            if api == "into_e8m0":
                scale = scale.view(torch.float8_e8m0fnu)
            pointers = (data.data_ptr(), scale.data_ptr())
            mxfp8_quantize_into(x, data, scale)
            assert (data.data_ptr(), scale.data_ptr()) == pointers

        torch.testing.assert_close(
            data.view(torch.uint8), expected_data.view(torch.uint8), atol=0, rtol=0
        )
        torch.testing.assert_close(
            scale.view(torch.uint8), expected_scale.view(torch.uint8), atol=0, rtol=0
        )
        torch.testing.assert_close(x, original, atol=0, rtol=0)

    @pytest.mark.parametrize("layout", ["transpose", "row_slice", "column_slice"])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_strided_input_cuda_graph_replay(self, layout, dtype):
        """Captured input normalization must read updated values on every replay."""
        x = self._make_layout_input(layout, dtype)
        expected_data, expected_scale = mxfp8_quantize(x.contiguous())
        data, scale = torch.empty_like(expected_data), torch.empty_like(expected_scale)
        pointers = (data.data_ptr(), scale.data_ptr())
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            mxfp8_quantize_into(x, data, scale)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mxfp8_quantize_into(x, data, scale)

        for _ in range(3):
            x.copy_(torch.randn(x.shape, device=x.device, dtype=dtype))
            expected_data, expected_scale = mxfp8_quantize(x.contiguous())
            graph.replay()
            assert (data.data_ptr(), scale.data_ptr()) == pointers
            torch.testing.assert_close(
                data.view(torch.uint8), expected_data.view(torch.uint8), atol=0, rtol=0
            )
            torch.testing.assert_close(
                scale.view(torch.uint8), expected_scale.view(torch.uint8), atol=0, rtol=0
            )

    @pytest.mark.parametrize(
        "M,K",
        [
            (1, 32),
            (1, 64),
            (1, 128),
            (4, 32),
            (4, 128),
            (16, 64),
            (16, 256),
            (32, 128),
            (64, 256),
            (128, 128),
            (128, 512),
            (128, 2688),  # nanov3 hidden_size
            (256, 1856),  # nanov3 moe_ffn_hidden_size
            (512, 2688),
        ],
    )
    def test_data_matches_reference(self, M, K):
        """Quantized FP8 data matches PyTorch reference."""
        torch.manual_seed(42)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)

        triton_data, _ = mxfp8_quantize(x)
        _, ref_data = ref_to_mxfp(x)

        assert triton_data.shape == (M, K)
        assert triton_data.dtype == torch.float8_e4m3fn
        torch.testing.assert_close(
            triton_data.view(torch.uint8), ref_data.view(torch.uint8), atol=0, rtol=0
        )

    @pytest.mark.parametrize(
        "M,K",
        [
            (1, 32),
            (1, 64),
            (4, 128),
            (16, 256),
            (32, 128),
            (128, 128),
            (128, 512),
            (128, 2688),
            (256, 1856),
            (512, 2688),
        ],
    )
    def test_scales_match_reference(self, M, K):
        """Swizzled scales match ref_to_mxfp scales passed through ref_swizzle."""
        torch.manual_seed(42)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)

        _, triton_scales = mxfp8_quantize(x)
        ref_scales_2d, _ = ref_to_mxfp(x)  # [M, K//32] e8m0

        # Swizzle the reference scales
        ref_swizzled = ref_swizzle(ref_scales_2d)

        # Compare as uint8 since e8m0 is just exponent bytes
        torch.testing.assert_close(
            triton_scales.view(torch.uint8), ref_swizzled.view(torch.uint8), atol=0, rtol=0
        )

    @pytest.mark.parametrize("M,K", [(1, 32), (16, 128), (128, 2688)])
    def test_all_zeros_input(self, M, K):
        """All-zero input produces all-zero FP8 data and zero scales."""
        x = torch.zeros(M, K, device="cuda", dtype=torch.bfloat16)
        data, scales = mxfp8_quantize(x)
        assert (data.float() == 0).all()
        assert (scales.view(torch.uint8) == 0).all()

    @pytest.mark.parametrize("M,K", [(1, 32), (16, 128), (128, 256)])
    def test_constant_input(self, M, K):
        """Constant input: all elements in a group have the same value."""
        x = torch.full((M, K), 1.0, device="cuda", dtype=torch.bfloat16)
        data, _ = mxfp8_quantize(x)
        _, ref_data = ref_to_mxfp(x)
        torch.testing.assert_close(
            data.view(torch.uint8), ref_data.view(torch.uint8), atol=0, rtol=0
        )

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_input_dtypes(self, dtype):
        """Kernel accepts bf16, fp16, and fp32 inputs."""
        x = torch.randn(16, 128, device="cuda", dtype=dtype)
        data, _ = mxfp8_quantize(x)
        assert data.dtype == torch.float8_e4m3fn
        assert data.shape == (16, 128)

    @pytest.mark.parametrize("M", [1, 127, 128, 129, 255, 256, 257, 512])
    def test_various_row_counts(self, M):
        """Test row counts that are not multiples of 128 (macro tile boundary)."""
        K = 128
        torch.manual_seed(42)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        data, _ = mxfp8_quantize(x)
        _, ref_data = ref_to_mxfp(x)
        torch.testing.assert_close(
            data.view(torch.uint8), ref_data.view(torch.uint8), atol=0, rtol=0
        )

    @pytest.mark.parametrize("seed", [0, 7, 42, 123, 999])
    def test_reproducible(self, seed):
        """Same input always produces same output."""
        torch.manual_seed(seed)
        x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
        d1, s1 = mxfp8_quantize(x)
        d2, s2 = mxfp8_quantize(x)
        torch.testing.assert_close(d1.view(torch.uint8), d2.view(torch.uint8), atol=0, rtol=0)
        torch.testing.assert_close(s1.view(torch.uint8), s2.view(torch.uint8), atol=0, rtol=0)

    def test_quantize_into_reuses_storage_and_clears_padding(self):
        """Existing output buffers match allocating quantization byte-for-byte."""
        torch.manual_seed(42)
        x = torch.randn(129, 160, device="cuda", dtype=torch.bfloat16)
        expected_data, expected_scale = mxfp8_quantize(x)
        out_data = torch.empty_like(expected_data)
        out_scale = torch.full_like(expected_scale.view(torch.uint8), 0xFF).view(
            torch.float8_e8m0fnu
        )
        data_ptr = out_data.data_ptr()
        scale_ptr = out_scale.data_ptr()

        mxfp8_quantize_into(x, out_data, out_scale)

        assert out_data.data_ptr() == data_ptr
        assert out_scale.data_ptr() == scale_ptr
        assert torch.equal(out_data, expected_data)
        assert torch.equal(out_scale.view(torch.uint8), expected_scale.view(torch.uint8))

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_tiny_groups_take_the_smallest_scale(self, dtype):
        """Groups with max |x| <= 448 * 2^-127 take E8M0's smallest scale, 2^-127 (byte 0).

        Their max / 448 is an fp32 subnormal, which rounding up to a power of two through its
        bits took to 2^-126 (byte 1), halving the data. Rows hold such a group at that bound,
        one value above it (scale 2^-126), and below it, next to an ordinary group.
        """
        int_dtype = torch.int16 if dtype == torch.bfloat16 else torch.int32
        bound = torch.tensor(448.0 * 2.0**-127, dtype=dtype)
        maxima = [
            bound,
            (bound.view(int_dtype) + 1).view(dtype),
            torch.tensor(2.0**-127, dtype=dtype),
            torch.tensor(1, dtype=int_dtype).view(dtype),  # the smallest subnormal
        ]
        torch.manual_seed(42)
        x = torch.randn(len(maxima), 64, dtype=torch.float64)
        for row, amax in enumerate(maxima):
            x[row, :32] = torch.linspace(-1.0, 1.0, 32, dtype=torch.float64) * amax.double()
        x = x.to(device="cuda", dtype=dtype)

        data, scales = mxfp8_quantize(x)

        expected_scales, expected_data = exact_mxfp8(x)
        assert expected_scales[:, 0].tolist() == [0, 1, 0, 0]
        assert torch.equal(data.view(torch.uint8).cpu(), expected_data.view(torch.uint8))
        assert torch.equal(scales.view(torch.uint8).cpu(), ref_swizzle(expected_scales))

    def test_strided_input_is_quantized_by_value(self):
        """Views with any strides quantize their values through every entry point."""
        torch.manual_seed(42)
        base = torch.randn(256, 384, device="cuda", dtype=torch.bfloat16) * 4
        views = {
            "transposed": base.t(),
            "column slice": base[:, 32:288],
            "every other row": base[::2],
        }
        for name, x in views.items():
            assert not x.is_contiguous()
            expected_data, expected_scale = mxfp8_quantize(x.contiguous())
            into_data = torch.empty_like(expected_data)
            into_scale = torch.empty_like(expected_scale)
            mxfp8_quantize_into(x, into_data, into_scale)
            tensor = MXFP8Tensor.from_bf16(x, backend="triton")
            for data, scale in (
                mxfp8_quantize(x),
                (into_data, into_scale),
                (tensor.data, tensor.scale),
            ):
                assert torch.equal(data.view(torch.uint8), expected_data.view(torch.uint8)), name
                assert torch.equal(scale.view(torch.uint8), expected_scale.view(torch.uint8)), name

    def test_strided_input_is_read_in_place(self):
        """mxfp8_quantize_into reads a strided view through its strides, with no temporary copy."""
        x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16).t()
        data, scale = mxfp8_quantize(x.contiguous())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()

        mxfp8_quantize_into(x, data, scale)

        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated() == allocated


# ──────────────────────────────────────────────────────────────────────
# MXFP8Tensor
# ──────────────────────────────────────────────────────────────────────


class TestMXFP8Tensor:

    def test_restore_uint8_scale_dtype_after_resharding(self):
        from megatron.core.inference.quantization.mxfp8_tensor import ensure_mxfp8_scale_dtype

        scale_bytes = torch.arange(16, dtype=torch.uint8)
        scale = ensure_mxfp8_scale_dtype(scale_bytes)

        assert scale.dtype == torch.float8_e8m0fnu
        torch.testing.assert_close(scale.view(torch.uint8), scale_bytes)

    @pytest.mark.parametrize("backend", ["triton", "flashinfer"])
    def test_copy_preserves_storage_and_logical_metadata(self, backend):
        if backend == "flashinfer" and not FLASHINFER_MXFP8_QUANTIZE:
            pytest.skip("FlashInfer MXFP8 quantization requires FlashInfer on SM 100+")

        source = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
        tensor = MXFP8Tensor.from_bf16(source, backend=backend)
        data_ptr = tensor.data.data_ptr()
        scale_ptr = tensor.scale.data_ptr()

        assert tensor.shape == source.shape
        assert tensor.dtype == source.dtype
        assert tensor.device == source.device

        updated = torch.randn_like(source)
        assert tensor.copy_(updated) is tensor
        expected = MXFP8Tensor.from_bf16(updated, backend=backend)

        assert tensor.data.data_ptr() == data_ptr
        assert tensor.scale.data_ptr() == scale_ptr
        assert torch.equal(tensor.data, expected.data)
        assert torch.equal(tensor.scale.view(torch.uint8), expected.scale.view(torch.uint8))

    def test_copy_rejects_shape_mismatch(self):
        tensor = MXFP8Tensor.from_bf16(
            torch.randn(16, 128, device="cuda", dtype=torch.bfloat16), backend="triton"
        )
        with pytest.raises(ValueError, match="shape mismatch"):
            tensor.copy_(torch.randn(32, 128, device="cuda", dtype=torch.bfloat16))

    def test_triton_copy_does_not_allocate_quantized_outputs(self, monkeypatch):
        source = torch.randn(129, 160, device="cuda", dtype=torch.bfloat16)
        tensor = MXFP8Tensor.from_bf16(source, backend="triton")
        updated = torch.randn_like(source)
        expected = MXFP8Tensor.from_bf16(updated, backend="triton")

        def fail_from_bf16(*args, **kwargs):
            raise AssertionError("Triton copy_ allocated temporary quantized outputs")

        monkeypatch.setattr(MXFP8Tensor, "from_bf16", fail_from_bf16)

        tensor.copy_(updated)

        assert torch.equal(tensor.data, expected.data)
        assert torch.equal(tensor.scale.view(torch.uint8), expected.scale.view(torch.uint8))

    def test_triton_copy_reads_strided_source_in_place(self, monkeypatch):
        """The Triton path quantizes a strided source as is, without a contiguous copy."""
        from megatron.core.inference.quantization import mxfp8_tensor

        update = torch.randn(160, 129, device="cuda", dtype=torch.bfloat16).t()
        tensor = MXFP8Tensor.from_bf16(torch.zeros_like(update), backend="triton")
        expected = MXFP8Tensor.from_bf16(update.contiguous(), backend="triton")
        quantizer_inputs = []
        quantize_into = mxfp8_tensor.mcore_mxfp8_quantize_into

        def recording_quantize_into(x, out_data, out_scale):
            quantizer_inputs.append(x)
            quantize_into(x, out_data, out_scale)

        monkeypatch.setattr(mxfp8_tensor, "mcore_mxfp8_quantize_into", recording_quantize_into)

        tensor.copy_(update)

        assert [x.data_ptr() for x in quantizer_inputs] == [update.data_ptr()]
        assert torch.equal(tensor.data.view(torch.uint8), expected.data.view(torch.uint8))
        assert torch.equal(tensor.scale.view(torch.uint8), expected.scale.view(torch.uint8))

    def test_copy_requires_backend(self):
        source = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
        quantized = MXFP8Tensor.from_bf16(source, backend="triton")
        backendless = MXFP8Tensor(data=quantized.data, scale=quantized.scale, dtype=source.dtype)
        with pytest.raises(ValueError, match="without a quantization backend"):
            backendless.copy_(source)

    def test_copy_preserves_source_dtype_for_legacy_constructor(self):
        initial = MXFP8Tensor.from_bf16(
            torch.randn(16, 128, device="cuda", dtype=torch.bfloat16), backend="triton"
        )
        tensor = MXFP8Tensor(initial.data.clone(), initial.scale.clone(), "triton")
        source = torch.randn(16, 128, device="cuda", dtype=torch.float16)
        expected = MXFP8Tensor.from_bf16(source, backend="triton")

        assert tensor.dtype is None
        tensor.copy_(source)
        assert tensor.dtype == source.dtype
        assert torch.equal(tensor.data, expected.data)
        assert torch.equal(tensor.scale, expected.scale)

    def test_failed_legacy_copy_keeps_dtype_unknown(self):
        initial = MXFP8Tensor.from_bf16(
            torch.randn(16, 128, device="cuda", dtype=torch.bfloat16), backend="triton"
        )
        tensor = MXFP8Tensor(
            initial.data.clone(), initial.scale.clone(), "unsupported"  # type: ignore[arg-type]
        )

        with pytest.raises(ValueError, match="Unknown MXFP8 quantization backend"):
            tensor.copy_(torch.randn(16, 128, device="cuda", dtype=torch.float16))
        assert tensor.dtype is None

    def test_copy_does_not_downcast_update_to_logical_dtype(self):
        source = torch.randn(16, 128, device="cuda", dtype=torch.float16)
        tensor = MXFP8Tensor.from_bf16(source, backend="triton")
        update = torch.linspace(
            -100_000, 100_000, steps=16 * 128, device="cuda", dtype=torch.float32
        ).reshape(16, 128)
        expected = MXFP8Tensor.from_bf16(update, backend="triton")

        assert tensor.dtype == torch.float16
        tensor.copy_(update)
        assert tensor.dtype == torch.float16
        assert torch.equal(tensor.data, expected.data)
        assert torch.equal(tensor.scale.view(torch.uint8), expected.scale.view(torch.uint8))

    def test_copy_normalizes_flashinfer_fp32_input_to_bf16(self, monkeypatch):
        tensor = MXFP8Tensor(
            data=torch.empty((16, 128), device="cuda", dtype=torch.float8_e4m3fn),
            scale=torch.empty(512, device="cuda", dtype=torch.uint8),
            backend="flashinfer",
        )
        update = torch.randn(16, 128, device="cuda", dtype=torch.float32)
        expected_data = torch.zeros_like(tensor.data)
        expected_scale = torch.zeros_like(tensor.scale)
        quantizer_input = {}

        def fake_from_bf16(cls, value, group_size=32, backend="flashinfer"):
            quantizer_input["dtype"] = value.dtype
            return cls(data=expected_data, scale=expected_scale, backend=backend, dtype=value.dtype)

        monkeypatch.setattr(MXFP8Tensor, "from_bf16", classmethod(fake_from_bf16))

        tensor.copy_(update)

        assert quantizer_input["dtype"] == torch.bfloat16
        assert tensor.dtype == torch.bfloat16
        assert torch.equal(tensor.data, expected_data)
        assert torch.equal(tensor.scale, expected_scale)

    def test_copy_rejects_stacked_storage(self):
        tensor = MXFP8Tensor.from_bf16(
            torch.randn(16, 128, device="cuda", dtype=torch.bfloat16), backend="triton"
        )
        stacked = MXFP8Tensor(
            data=torch.stack([tensor.data, tensor.data]),
            scale=torch.stack([tensor.scale, tensor.scale]),
            dtype=tensor.dtype,
            backend=tensor.backend,
        )

        with pytest.raises(ValueError, match="require 2D destination storage"):
            stacked.copy_(torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16))

    def test_reject_invalid_scale_dtype(self):
        from megatron.core.inference.quantization.mxfp8_tensor import ensure_mxfp8_scale_dtype

        with pytest.raises(TypeError, match="MXFP8 scales must use"):
            ensure_mxfp8_scale_dtype(torch.ones(16, dtype=torch.bfloat16))

    def test_validate_unswizzled_2d_scale_geometry(self):
        from megatron.core.inference.quantization.mxfp8_tensor import (
            MXFP8Tensor,
            validate_mxfp8_tensor,
        )

        data = torch.empty((64, 128), dtype=torch.float8_e4m3fn, device="cuda")
        scale = torch.empty((64, 4), dtype=torch.uint8, device="cuda")

        validate_mxfp8_tensor(MXFP8Tensor(data, scale, dtype=torch.bfloat16, backend="flashinfer"))

        invalid = MXFP8Tensor(data, scale[:63], dtype=torch.bfloat16, backend="flashinfer")
        with pytest.raises(ValueError, match="2D scale has shape"):
            validate_mxfp8_tensor(invalid)

    def test_missing_backend_error_is_actionable(self):
        from megatron.core.inference.quantization.mxfp8_tensor import (
            MXFP8Tensor,
            validate_mxfp8_tensor,
        )

        data = torch.empty((128, 128), dtype=torch.float8_e4m3fn, device="cuda")
        scale = torch.empty(512, dtype=torch.uint8, device="cuda")

        with pytest.raises(ValueError, match="backend= explicitly"):
            validate_mxfp8_tensor(MXFP8Tensor(data, scale, dtype=torch.bfloat16))

    @pytest.mark.parametrize("M,K", [(16, 128), (64, 256), (128, 2688)])
    def test_from_bf16_triton(self, M, K):
        """The Triton backend produces correct data and scales."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

        torch.manual_seed(42)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)

        tensor = MXFP8Tensor.from_bf16(x, backend="triton")
        _, ref_data = ref_to_mxfp(x)

        assert tensor.data.shape == (M, K)
        assert tensor.data.dtype == torch.float8_e4m3fn
        assert tensor.backend == "triton"
        torch.testing.assert_close(
            tensor.data.view(torch.uint8), ref_data.view(torch.uint8), atol=0, rtol=0
        )

    @pytest.mark.parametrize("M,K", [(16, 128), (64, 256), (128, 2688)])
    def test_from_bf16_flashinfer(self, M, K):
        """from_bf16 with flashinfer backend produces valid output."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

        if not FLASHINFER_MXFP8_QUANTIZE:
            pytest.skip("FlashInfer MXFP8 quantization requires FlashInfer on SM 100+")

        torch.manual_seed(42)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)

        tensor = MXFP8Tensor.from_bf16(x, backend="flashinfer")
        assert tensor.data.shape == (M, K)
        assert tensor.data.dtype == torch.float8_e4m3fn
        assert tensor.backend == "flashinfer"

    def test_from_bf16_invalid_backend(self):
        """from_bf16 with invalid backend raises ValueError."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

        x = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="Unknown MXFP8 quantization backend"):
            MXFP8Tensor.from_bf16(x, backend="invalid")

    @pytest.mark.parametrize("M,K", [(1, 32), (16, 128), (128, 2688), (256, 1856)])
    def test_scale_2d_shape(self, M, K):
        """scale_2d returns correct shape: (-1, ceil(K//32, 4)*4)."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

        torch.manual_seed(42)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        tensor = MXFP8Tensor.from_bf16(x, backend="triton")

        scale_2d = tensor.scale_2d()
        expected_cols = ceil_div(K // 32, 4) * 4
        assert scale_2d.dim() == 2
        assert scale_2d.shape[1] == expected_cols

    @pytest.mark.parametrize("M,K", [(16, 128), (128, 2688)])
    def test_scale_2d_idempotent(self, M, K):
        """Calling scale_2d twice returns the same result."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

        torch.manual_seed(42)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        tensor = MXFP8Tensor.from_bf16(x, backend="triton")

        s1 = tensor.scale_2d()
        s2 = tensor.scale_2d()
        torch.testing.assert_close(s1.view(torch.uint8), s2.view(torch.uint8), atol=0, rtol=0)

    def test_size_method(self):
        """size() delegates to data.size()."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

        x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
        tensor = MXFP8Tensor.from_bf16(x, backend="triton")
        assert tensor.size() == torch.Size([32, 128])
        assert tensor.size(0) == 32
        assert tensor.size(1) == 128


# ──────────────────────────────────────────────────────────────────────
# Triton vs FlashInfer cross-validation
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] < 10,
    reason="MXFP8 FlashInfer comparison requires Blackwell (SM 100+)",
)
class TestTritonVsFlashinfer:

    @pytest.mark.parametrize("M,K", [(1, 32), (16, 128), (64, 256), (128, 2688), (256, 1856)])
    def test_data_matches(self, M, K):
        """Triton and FlashInfer backends produce identical FP8 data."""
        from megatron.core.inference.quantization.mxfp8_tensor import HAVE_FLASHINFER, MXFP8Tensor

        if not HAVE_FLASHINFER:
            pytest.skip("FlashInfer not available")

        torch.manual_seed(42)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)

        triton_tensor = MXFP8Tensor.from_bf16(x, backend="triton")
        flashinfer_tensor = MXFP8Tensor.from_bf16(x, backend="flashinfer")

        torch.testing.assert_close(
            triton_tensor.data.float(), flashinfer_tensor.data.float(), atol=0, rtol=0
        )

    @pytest.mark.parametrize("M,K", [(1, 32), (16, 128), (64, 256), (128, 2688), (256, 1856)])
    def test_scales_match(self, M, K):
        """Triton and FlashInfer backends produce identical swizzled scales."""
        from megatron.core.inference.quantization.mxfp8_tensor import HAVE_FLASHINFER, MXFP8Tensor

        if not HAVE_FLASHINFER:
            pytest.skip("FlashInfer not available")

        torch.manual_seed(42)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)

        triton_tensor = MXFP8Tensor.from_bf16(x, backend="triton")
        flashinfer_tensor = MXFP8Tensor.from_bf16(x, backend="flashinfer")

        torch.testing.assert_close(
            triton_tensor.scale.view(torch.uint8),
            flashinfer_tensor.scale.view(torch.uint8),
            atol=0,
            rtol=0,
        )


def _make_permutation_map(M, num_padding=0):
    """Create a permutation_map with optional padding rows at the end."""
    real = torch.arange(M - num_padding, dtype=torch.int32, device="cuda")
    pad = torch.full((num_padding,), -1, dtype=torch.int32, device="cuda")
    return torch.cat([real, pad])


def _vt(n):
    return torch.tensor(n, dtype=torch.int32, device="cuda")


# ──────────────────────────────────────────────────────────────────────
# squared_relu_and_quantize_mxfp8 vs PyTorch reference
# ──────────────────────────────────────────────────────────────────────


class TestSquaredReluAndQuantizeMxfp8:
    """Compare fused squared_relu + mxfp8 quantize against PyTorch reference.

    Reference: torch.relu(x.float()).pow(2).to(bf16) -> ref_to_mxfp -> ref_swizzle.
    The fused kernel matches the BF16 materialization used by training and the
    unfused inference path before quantizing to MXFP8.
    """

    @pytest.mark.parametrize(
        "M,K",
        [
            (1, 32),
            (4, 64),
            (16, 128),
            (32, 256),
            (64, 128),
            (128, 128),
            (128, 256),
            (128, 2688),
            (256, 1856),
            (512, 2688),
        ],
    )
    def test_data_matches_pytorch_ref(self, M, K):
        """Fused FP8 data matches PyTorch squared ReLU + ref_to_mxfp."""
        from megatron.core.inference.moe.activations import squared_relu_and_quantize_mxfp8

        torch.manual_seed(42)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        perm_map = _make_permutation_map(M, num_padding=0)

        # PyTorch reference: squared ReLU in fp32, then downcast to bf16, then quantize
        activated_ref = torch.relu(x.float()).pow(2).to(torch.bfloat16)
        _, ref_data = ref_to_mxfp(activated_ref)

        # Fused kernel
        fused_result = squared_relu_and_quantize_mxfp8(x, perm_map, _vt(M))

        torch.testing.assert_close(
            fused_result.data.view(torch.uint8), ref_data.view(torch.uint8), atol=0, rtol=0
        )

    @pytest.mark.parametrize("M,K", [(1, 32), (16, 128), (128, 128), (128, 2688), (256, 1856)])
    def test_scales_match_pytorch_ref(self, M, K):
        """Fused swizzled scales match PyTorch ref_to_mxfp + ref_swizzle."""
        from megatron.core.inference.moe.activations import squared_relu_and_quantize_mxfp8

        torch.manual_seed(42)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        perm_map = _make_permutation_map(M, num_padding=0)

        # PyTorch reference
        activated_ref = torch.relu(x.float()).pow(2).to(torch.bfloat16)
        ref_scales_2d, _ = ref_to_mxfp(activated_ref)
        ref_swizzled = ref_swizzle(ref_scales_2d)

        # Fused kernel
        fused_result = squared_relu_and_quantize_mxfp8(x, perm_map, _vt(M))

        torch.testing.assert_close(
            fused_result.scale.view(torch.uint8), ref_swizzled.view(torch.uint8), atol=0, rtol=0
        )

    @pytest.mark.parametrize(
        "M,K,num_padding",
        [(32, 128, 8), (64, 256, 16), (128, 128, 32), (128, 2688, 64), (256, 1856, 128)],
    )
    def test_real_rows_match_pytorch_ref_with_padding(self, M, K, num_padding):
        """Real rows match PyTorch reference even when padding rows are present."""
        from megatron.core.inference.moe.activations import squared_relu_and_quantize_mxfp8

        torch.manual_seed(42)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        perm_map = _make_permutation_map(M, num_padding=num_padding)

        # PyTorch reference (only real rows)
        real_rows = M - num_padding
        activated_ref = torch.relu(x[:real_rows].float()).pow(2).to(torch.bfloat16)
        _, ref_data = ref_to_mxfp(activated_ref)

        # Fused kernel
        fused_result = squared_relu_and_quantize_mxfp8(x, perm_map, _vt(M))

        torch.testing.assert_close(
            fused_result.data[:real_rows].view(torch.uint8),
            ref_data.view(torch.uint8),
            atol=0,
            rtol=0,
        )

    def test_tiny_groups_take_the_smallest_scale(self):
        """Activation groups with max <= 448 * 2^-127 take E8M0's smallest scale, 2^-127."""
        from megatron.core.inference.moe.activations import squared_relu_and_quantize_mxfp8

        torch.manual_seed(42)
        M, K = 4, 64
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        # Squared, row r's first group peaks at 2^-(120 + 2r), below 448 * 2^-127.
        signs = 1 - 2 * (torch.arange(32, device="cuda") % 2)
        ramp = torch.arange(1, 33, device="cuda") * signs
        for row in range(M):
            x[row, :32] = ramp * 2.0 ** -(65 + row)

        fused = squared_relu_and_quantize_mxfp8(x, _make_permutation_map(M), _vt(M))

        activated_ref = torch.relu(x.float()).pow(2).to(torch.bfloat16)
        expected_scales, expected_data = exact_mxfp8(activated_ref)
        assert not expected_scales[:, 0].any()
        assert torch.equal(fused.data.view(torch.uint8).cpu(), expected_data.view(torch.uint8))
        assert torch.equal(fused.scale.view(torch.uint8).cpu(), ref_swizzle(expected_scales))

    def test_rejects_strided_input(self):
        """The kernel addresses rows densely, so a strided view is rejected, not misread."""
        from megatron.core.inference.moe.activations import squared_relu_and_quantize_mxfp8

        x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)[:, :128]
        with pytest.raises(AssertionError, match="contiguous"):
            squared_relu_and_quantize_mxfp8(x, _make_permutation_map(128), _vt(128))


@pytest.mark.parametrize("clamp_scale", [None, 16.0], ids=["unclamped", "clamped"])
def test_batch_invariant_squared_relu_quantize_tiny_groups_take_the_smallest_scale(clamp_scale):
    """The fused batch-invariant squared ReLU + MXFP8 quantize gives activation groups with
    max <= 448 * 2^-127 E8M0's smallest scale, 2^-127, like the unfused quantizer."""
    from megatron.core.inference.moe.batch_invariant import (
        squared_relu_with_probs,
        squared_relu_with_probs_quantize_mxfp8,
    )

    torch.manual_seed(42)
    M, K = 4, 64
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    # Squared and weighted, row r's first group peaks below 2^-(120 + 2r) < 448 * 2^-127.
    signs = 1 - 2 * (torch.arange(32, device="cuda") % 2)
    ramp = torch.arange(1, 33, device="cuda") * signs
    for row in range(M):
        x[row, :32] = ramp * 2.0 ** -(65 + row)
    probs = torch.rand(M, device="cuda", dtype=torch.float32) * 0.5 + 0.5
    perm_map = _make_permutation_map(M)

    fused = squared_relu_with_probs_quantize_mxfp8(x, perm_map, _vt(M), probs, clamp_scale)

    activated = squared_relu_with_probs(x, perm_map, _vt(M), probs, clamp_scale)
    expected_scales, expected_data = exact_mxfp8(activated)
    assert not expected_scales[:, 0].any()
    assert torch.equal(fused.data.view(torch.uint8).cpu(), expected_data.view(torch.uint8))
    assert torch.equal(fused.scale.view(torch.uint8).cpu(), ref_swizzle(expected_scales))


CLAMP_SCALE = 16.0


def _ref_clamped_squared_relu(x, clamp_scale):
    """PyTorch model of the fused kernel's clamped activation, before quantization.

    Mirrors ``_clamped_relu`` + square: the tanh soft-clamped pre-activation stays in FP32
    (matching training's fused ``weighted_clamped_squared_relu``) and is rounded to BF16
    only after the square. This is the same BF16 tensor the separate-quantization route
    materializes with ``padded_squared_relu``, so quantizing it is what the fused kernel
    must reproduce.
    """
    relu = torch.clamp(x.float(), min=0.0)
    clamped = clamp_scale * torch.tanh(relu / clamp_scale)
    return (clamped**2).to(torch.bfloat16)


class TestSquaredReluAndQuantizeMxfp8Clamped:
    """The tanh soft clamp fused into squared_relu_and_quantize_mxfp8.

    config.activation_func_tanh_clamp_scale preconditions the pre-activation with
    ``s * tanh(x / s)``. In the fused kernel the clamp runs before the per-group-of-32
    amax, so it shapes the MXFP8 bins rather than being applied after quantization —
    these pin data and scales to the same PyTorch reference the unclamped tests use.

    Inputs are scaled past the clamp so the tanh saturates; inside the linear region a
    dropped clamp would be indistinguishable.
    """

    @staticmethod
    def _saturating_input(M, K, seed=42):
        torch.manual_seed(seed)
        return torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 50.0

    @pytest.mark.parametrize("M,K", [(1, 32), (16, 128), (128, 128), (128, 2688), (256, 1856)])
    def test_clamped_data_matches_pytorch_ref(self, M, K):
        """Fused FP8 data matches the clamped PyTorch activation quantized with ref_to_mxfp."""
        from megatron.core.inference.moe.activations import squared_relu_and_quantize_mxfp8

        x = self._saturating_input(M, K)
        perm_map = _make_permutation_map(M, num_padding=0)

        _, ref_data = ref_to_mxfp(_ref_clamped_squared_relu(x, CLAMP_SCALE))
        fused_result = squared_relu_and_quantize_mxfp8(x, perm_map, _vt(M), clamp_scale=CLAMP_SCALE)

        torch.testing.assert_close(
            fused_result.data.view(torch.uint8), ref_data.view(torch.uint8), atol=0, rtol=0
        )

    @pytest.mark.parametrize("M,K", [(1, 32), (16, 128), (128, 128), (128, 2688)])
    def test_clamped_scales_match_pytorch_ref(self, M, K):
        """Clamping before the amax gives the block scales of the clamped activation."""
        from megatron.core.inference.moe.activations import squared_relu_and_quantize_mxfp8

        x = self._saturating_input(M, K)
        perm_map = _make_permutation_map(M, num_padding=0)

        ref_scales_2d, _ = ref_to_mxfp(_ref_clamped_squared_relu(x, CLAMP_SCALE))
        ref_swizzled = ref_swizzle(ref_scales_2d)
        fused_result = squared_relu_and_quantize_mxfp8(x, perm_map, _vt(M), clamp_scale=CLAMP_SCALE)

        torch.testing.assert_close(
            fused_result.scale.view(torch.uint8), ref_swizzled.view(torch.uint8), atol=0, rtol=0
        )

    @pytest.mark.parametrize("M,K,num_padding", [(32, 128, 8), (128, 2688, 64)])
    def test_clamped_real_rows_match_pytorch_ref_with_padding(self, M, K, num_padding):
        """Alignment-padding rows stay skipped on the clamped path."""
        from megatron.core.inference.moe.activations import squared_relu_and_quantize_mxfp8

        x = self._saturating_input(M, K)
        perm_map = _make_permutation_map(M, num_padding=num_padding)

        real_rows = M - num_padding
        _, ref_data = ref_to_mxfp(_ref_clamped_squared_relu(x[:real_rows], CLAMP_SCALE))
        fused_result = squared_relu_and_quantize_mxfp8(x, perm_map, _vt(M), clamp_scale=CLAMP_SCALE)

        torch.testing.assert_close(
            fused_result.data[:real_rows].view(torch.uint8),
            ref_data.view(torch.uint8),
            atol=0,
            rtol=0,
        )

    def test_clamp_changes_the_result(self):
        """Guard against the clamp being silently dropped inside the fused quantize kernel."""
        from megatron.core.inference.moe.activations import squared_relu_and_quantize_mxfp8

        M, K = 128, 256
        x = self._saturating_input(M, K)
        perm_map = _make_permutation_map(M, num_padding=0)

        unclamped = squared_relu_and_quantize_mxfp8(x, perm_map, _vt(M))
        clamped = squared_relu_and_quantize_mxfp8(x, perm_map, _vt(M), clamp_scale=CLAMP_SCALE)

        assert not torch.equal(clamped.data.view(torch.uint8), unclamped.data.view(torch.uint8))
        # The clamp bounds the activation by s ** 2, so it must also lower the block scales.
        assert not torch.equal(clamped.scale.view(torch.uint8), unclamped.scale.view(torch.uint8))

    def test_matches_unfused_activation_then_quantize(self):
        """Fused clamp+quantize agrees with the disable_fused_quant_kernels route.

        mcore_fused_moe falls back to padded_squared_relu followed by
        MXFP8Tensor.from_bf16 when fused quant kernels are disabled; both routes must
        quantize the same clamped BF16 activation.
        """
        from megatron.core.inference.moe.activations import (
            padded_squared_relu,
            squared_relu_and_quantize_mxfp8,
        )

        M, K = 128, 256
        x = self._saturating_input(M, K)
        perm_map = _make_permutation_map(M, num_padding=0)

        fused = squared_relu_and_quantize_mxfp8(x, perm_map, _vt(M), clamp_scale=CLAMP_SCALE)
        unfused = MXFP8Tensor.from_bf16(
            padded_squared_relu(x, perm_map, _vt(M), clamp_scale=CLAMP_SCALE), backend="triton"
        )

        torch.testing.assert_close(
            fused.data.view(torch.uint8), unfused.data.view(torch.uint8), atol=0, rtol=0
        )
        torch.testing.assert_close(
            fused.scale.view(torch.uint8), unfused.scale.view(torch.uint8), atol=0, rtol=0
        )


# ──────────────────────────────────────────────────────────────────────
# permute_and_quantize_mxfp8
# ──────────────────────────────────────────────────────────────────────


class TestPermuteAndQuantizeMxfp8:
    """Compare fused permute + mxfp8 quantize against PyTorch reference.

    PyTorch reference:
    1. For each real row, quantize the source token with ref_to_mxfp
    2. Compare FP8 data per source token
    Structural checks (permutation_map, probs, offsets) verified independently.
    """

    def _make_inputs(self, num_tokens, K, topk, num_experts, seed=42):
        torch.manual_seed(seed)
        hidden = torch.randn(num_tokens, K, device="cuda", dtype=torch.bfloat16)
        probs = torch.rand(num_tokens, topk, device="cuda", dtype=torch.float32)
        routing_map = torch.randint(0, num_experts, (num_tokens, topk), device="cuda")
        return hidden, probs, routing_map

    @pytest.mark.parametrize(
        "num_tokens,K,topk,num_experts",
        [
            (4, 128, 2, 4),
            (16, 128, 2, 8),
            (32, 256, 4, 8),
            (64, 128, 6, 8),
            (64, 2688, 8, 128),
            (128, 1856, 4, 32),
        ],
    )
    def test_data_matches_pytorch_ref(self, num_tokens, K, topk, num_experts):
        """For each real row, fused FP8 data matches ref_to_mxfp of the source token."""
        from megatron.core.inference.moe.permute import permute_and_quantize_mxfp8

        hidden, probs, routing_map = self._make_inputs(num_tokens, K, topk, num_experts)

        fused_mxfp8, _, fused_perm_map, offs = permute_and_quantize_mxfp8(
            hidden, probs, routing_map, 0, num_experts, _vt(num_tokens), alignment=128
        )

        # For each real row, quantize the source token with PyTorch ref and compare
        for i in range(offs[-1].item()):
            src = fused_perm_map[i].item()
            if src < 0:
                continue
            _, ref_data = ref_to_mxfp(hidden[src].unsqueeze(0))
            torch.testing.assert_close(
                fused_mxfp8.data[i].view(torch.uint8),
                ref_data.squeeze(0).view(torch.uint8),
                atol=0,
                rtol=0,
                msg=f"Row {i} (src={src}) FP8 data mismatch vs PyTorch ref",
            )

    @pytest.mark.parametrize(
        "num_tokens,K,topk,num_experts", [(16, 128, 2, 8), (32, 256, 4, 8), (64, 2688, 8, 128)]
    )
    def test_batch_data_matches_pytorch_ref(self, num_tokens, K, topk, num_experts):
        """Batch comparison: gather all real rows, quantize as batch, compare."""
        from megatron.core.inference.moe.permute import permute_and_quantize_mxfp8

        hidden, probs, routing_map = self._make_inputs(num_tokens, K, topk, num_experts)

        fused_mxfp8, _, fused_perm_map, offs = permute_and_quantize_mxfp8(
            hidden, probs, routing_map, 0, num_experts, _vt(num_tokens), alignment=128
        )

        real_mask = fused_perm_map[: offs[-1].item()] >= 0
        real_indices = real_mask.nonzero(as_tuple=True)[0]
        if len(real_indices) == 0:
            return

        src_tokens = fused_perm_map[real_indices].long()
        permuted_bf16 = hidden[src_tokens]

        _, ref_data = ref_to_mxfp(permuted_bf16)

        torch.testing.assert_close(
            fused_mxfp8.data[real_indices].view(torch.uint8),
            ref_data.view(torch.uint8),
            atol=0,
            rtol=0,
        )

    @pytest.mark.parametrize(
        "num_tokens,K,topk,num_experts", [(16, 128, 2, 8), (32, 256, 4, 8), (64, 2688, 8, 128)]
    )
    def test_correct_token_count(self, num_tokens, K, topk, num_experts):
        """Number of real rows equals total (token, topk) pairs routed to local experts."""
        from megatron.core.inference.moe.permute import permute_and_quantize_mxfp8

        hidden, probs, routing_map = self._make_inputs(num_tokens, K, topk, num_experts)

        _, _, fused_perm_map, offs = permute_and_quantize_mxfp8(
            hidden, probs, routing_map, 0, num_experts, _vt(num_tokens), alignment=128
        )

        real_count = (fused_perm_map[: offs[-1].item()] >= 0).sum().item()
        # All experts are local, so every pair should appear
        assert real_count == num_tokens * topk

    @pytest.mark.parametrize(
        "num_tokens,K,topk,num_experts,local_start,num_local",
        [(64, 128, 4, 8, 2, 3), (64, 256, 4, 8, 0, 4), (128, 128, 8, 128, 96, 32)],
    )
    def test_expert_subset(self, num_tokens, K, topk, num_experts, local_start, num_local):
        """Fused kernel correctly handles local expert subsets."""
        from megatron.core.inference.moe.permute import permute_and_quantize_mxfp8

        hidden, probs, routing_map = self._make_inputs(num_tokens, K, topk, num_experts)

        _, _, fused_perm_map, offs = permute_and_quantize_mxfp8(
            hidden, probs, routing_map, local_start, num_local, _vt(num_tokens), alignment=128
        )

        real_count = (fused_perm_map[: offs[-1].item()] >= 0).sum().item()
        local_mask = (routing_map >= local_start) & (routing_map < local_start + num_local)
        expected_count = local_mask.sum().item()
        assert real_count == expected_count

    def test_tiny_groups_take_the_smallest_scale(self):
        """Permuted rows whose groups have max <= 448 * 2^-127 take E8M0's smallest scale."""
        from megatron.core.inference.moe.permute import permute_and_quantize_mxfp8

        # One expert: the 128 tokens fill exactly its first aligned block, in atomic order.
        num_tokens, K = 128, 64
        hidden, probs, routing_map = self._make_inputs(num_tokens, K, topk=1, num_experts=1)
        hidden[:, :32] *= 2.0**-125

        fused, _, perm_map, offs = permute_and_quantize_mxfp8(
            hidden, probs, routing_map, 0, 1, _vt(num_tokens), alignment=128
        )

        assert offs[-1].item() == num_tokens
        expected_scales, expected_data = exact_mxfp8(hidden[perm_map[:num_tokens].long()])
        assert not expected_scales[:, 0].any()
        assert torch.equal(
            fused.data[:num_tokens].view(torch.uint8).cpu(), expected_data.view(torch.uint8)
        )
        # The first 128 x 4 scale tile holds the scales of these rows.
        assert torch.equal(fused.scale.view(torch.uint8)[:512].cpu(), ref_swizzle(expected_scales))

    def test_rejects_strided_input(self):
        """The kernel addresses tokens densely, so a strided view is rejected, not misread."""
        from megatron.core.inference.moe.permute import permute_and_quantize_mxfp8

        hidden, probs, routing_map = self._make_inputs(16, 256, 2, 8)
        with pytest.raises(AssertionError, match="contiguous"):
            permute_and_quantize_mxfp8(
                hidden[:, :128], probs, routing_map, 0, 8, _vt(16), alignment=128
            )

    def test_returns_mxfp8_tensor(self):
        """Result is an MXFP8Tensor with correct backend."""
        from megatron.core.inference.moe.permute import permute_and_quantize_mxfp8
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

        hidden, probs, routing_map = self._make_inputs(16, 128, 2, 4)
        result, _, _, _ = permute_and_quantize_mxfp8(
            hidden, probs, routing_map, 0, 4, _vt(16), alignment=128
        )
        assert isinstance(result, MXFP8Tensor)
        assert result.backend == "triton"
        assert result.data.dtype == torch.float8_e4m3fn

    @pytest.mark.parametrize("alignment", [64, 128])
    def test_fixed_buffer_rows_match_swizzled_scale_padding(self, alignment):
        from megatron.core.inference.moe.permute import permute_and_quantize_mxfp8

        hidden, probs, routing_map = self._make_inputs(72, 2688, 6, 128)
        result, _, _, _ = permute_and_quantize_mxfp8(
            hidden, probs, routing_map, 0, 64, _vt(72), alignment=alignment
        )

        unaligned_rows = 72 * 6 + alignment * 64
        assert result.data.shape[0] == ceil_div(unaligned_rows, 128) * 128
        assert result.scale_2d().shape[0] == result.data.shape[0]

    def test_unfused_fixed_buffer_rows_match_swizzled_scale_padding(self):
        """The disable-fused-quant route preserves the same MXFP8 row invariant."""
        from megatron.core.inference.moe.permute import permute_tokens
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

        hidden, probs, routing_map = self._make_inputs(72, 2688, 6, 128)
        permuted, _, _, _ = permute_tokens(
            hidden, probs, routing_map, 0, 64, _vt(72), alignment=128, row_alignment=128
        )
        result = MXFP8Tensor.from_bf16(permuted, backend="triton")

        assert result.data.shape[0] == 8704
        assert result.scale_2d().shape[0] == result.data.shape[0]

    @pytest.mark.skipif(
        torch.cuda.get_device_capability()[0] < 10,
        reason="MXFP8 scaled_grouped_mm requires Blackwell (SM 100+)",
    )
    def test_unfused_moe_accepts_non_aligned_fixed_token_capacity(self):
        """The separate-quantization route feeds matching rows to scaled_grouped_mm."""
        from megatron.core.inference.moe.fused_moe import ActivationType, mcore_fused_moe
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

        num_tokens, hidden_size, topk, num_experts = 72, 128, 2, 4
        hidden, probs, routing_map = self._make_inputs(num_tokens, hidden_size, topk, num_experts)

        def stack_weights() -> MXFP8Tensor:
            per_expert = [
                MXFP8Tensor.from_bf16(
                    torch.randn(hidden_size, hidden_size, device="cuda", dtype=torch.bfloat16),
                    backend="triton",
                )
                for _ in range(num_experts)
            ]
            return MXFP8Tensor(
                data=torch.stack([weight.data for weight in per_expert]),
                scale=torch.stack([weight.scale for weight in per_expert]),
                dtype=torch.bfloat16,
                backend="triton",
            )

        output = mcore_fused_moe(
            hidden,
            probs,
            stack_weights(),
            stack_weights(),
            ActivationType.SQUARED_RELU,
            num_experts,
            0,
            _vt(num_tokens),
            routing_map,
            disable_fused_quant_kernels=True,
        )

        assert output.shape == hidden.shape
        assert torch.isfinite(output).all()

    @pytest.mark.parametrize("alignment", [128])
    def test_offsets_aligned(self, alignment):
        """Inclusive offsets are multiples of alignment."""
        from megatron.core.inference.moe.permute import permute_and_quantize_mxfp8

        hidden, probs, routing_map = self._make_inputs(64, 128, 4, 8)
        _, _, _, offs = permute_and_quantize_mxfp8(
            hidden, probs, routing_map, 0, 8, _vt(64), alignment=alignment
        )
        for i in range(offs.shape[0]):
            assert (
                offs[i].item() % alignment == 0
            ), f"Offset {i}={offs[i].item()} not aligned to {alignment}"

    def test_batch_invariant_outputs_match_separate_permute_and_quantize(self):
        """Fused batch-invariant preprocessing preserves every logical routed row."""
        from megatron.core.inference.moe.permute import permute_and_quantize_mxfp8, permute_tokens

        num_tokens, K, topk, num_experts = 17, 256, 2, 4
        hidden, probs, _ = self._make_inputs(num_tokens, K, topk, num_experts)
        token_ids = torch.arange(num_tokens, device="cuda")
        routing_map = torch.stack((token_ids % num_experts, (token_ids + 1) % num_experts), dim=1)
        valid_tokens = _vt(num_tokens - 3)

        permuted, separate_probs, separate_map, separate_offs, separate_inverse = permute_tokens(
            hidden,
            probs,
            routing_map,
            0,
            num_experts,
            valid_tokens,
            alignment=128,
            row_alignment=128,
            zero_padding=True,
            return_batch_invariant_inverse_map=True,
        )
        separate = MXFP8Tensor.from_bf16(permuted, backend="triton")
        fused, fused_probs, fused_map, fused_offs, fused_inverse = permute_and_quantize_mxfp8(
            hidden,
            probs,
            routing_map,
            0,
            num_experts,
            valid_tokens,
            alignment=128,
            zero_padding=True,
            return_batch_invariant_inverse_map=True,
        )

        assert torch.equal(fused_offs, separate_offs)
        live = fused_inverse >= 0
        assert torch.equal(live, separate_inverse >= 0)
        fused_rows = fused_inverse[live].long()
        separate_rows = separate_inverse[live].long()

        def scale_bytes(tensor, rows):
            scale_cols = tensor.data.shape[1] // 32
            n_col_blocks = ceil_div(scale_cols, 4)
            rows = rows[:, None]
            cols = torch.arange(scale_cols, device="cuda")[None, :]
            offsets = (
                (rows // 128 * n_col_blocks + cols // 4) * 512
                + rows % 32 * 16
                + (rows % 128) // 32 * 4
                + cols % 4
            )
            return tensor.scale.view(torch.uint8)[offsets]

        assert torch.equal(fused_map[fused_rows], separate_map[separate_rows])
        torch.testing.assert_close(
            fused_probs[fused_rows], separate_probs[separate_rows], atol=0, rtol=0
        )
        torch.testing.assert_close(
            fused.data[fused_rows].view(torch.uint8),
            separate.data[separate_rows].view(torch.uint8),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            scale_bytes(fused, fused_rows), scale_bytes(separate, separate_rows), atol=0, rtol=0
        )

        n_used = int(fused_offs[-1].item())
        fused_padding = fused_map[:n_used] < 0
        separate_padding = separate_map[:n_used] < 0
        torch.testing.assert_close(
            fused.data[:n_used][fused_padding].view(torch.uint8),
            separate.data[:n_used][separate_padding].view(torch.uint8),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            scale_bytes(fused, fused_padding.nonzero().flatten()),
            scale_bytes(separate, separate_padding.nonzero().flatten()),
            atol=0,
            rtol=0,
        )

    @pytest.mark.parametrize("activation_type", ["squared_relu", "swiglu"])
    def test_batch_invariant_moe_dispatches_fused_permute_quantize(
        self, monkeypatch, activation_type
    ):
        """The MCore MXFP8 batch-invariant route must use fused input preprocessing."""
        from megatron.core.inference.moe import fused_moe

        num_tokens, hidden_size, ffn_size, topk, num_experts = 8, 128, 128, 2, 4
        hidden, probs, routing_map = self._make_inputs(num_tokens, hidden_size, topk, num_experts)

        def stack_weight(out_features, in_features):
            weights = [
                MXFP8Tensor.from_bf16(
                    torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16),
                    backend="triton",
                )
                for _ in range(num_experts)
            ]
            return MXFP8Tensor(
                data=torch.stack([weight.data for weight in weights]),
                scale=torch.stack([weight.scale for weight in weights]),
                dtype=torch.bfloat16,
                backend="triton",
            )

        fused_calls = 0
        real_fused_permute = fused_moe.permute_and_quantize_mxfp8

        def tracked_fused_permute(*args, **kwargs):
            nonlocal fused_calls
            fused_calls += 1
            return real_fused_permute(*args, **kwargs)

        def fake_grouped_mm(act, weight, _offs):
            return torch.zeros(
                act.data.shape[0], weight.data.shape[1], device="cuda", dtype=torch.bfloat16
            )

        monkeypatch.setattr(fused_moe, "permute_and_quantize_mxfp8", tracked_fused_permute)
        monkeypatch.setattr(fused_moe, "_mxfp8_grouped_mm", fake_grouped_mm)
        monkeypatch.setattr(fused_moe.batch_invariant, "enabled", lambda: True)

        is_swiglu = activation_type == "swiglu"
        fc1 = stack_weight(ffn_size * (2 if is_swiglu else 1), hidden_size)
        fc2 = stack_weight(hidden_size, ffn_size)
        activation = (
            fused_moe.ActivationType.SWIGLU if is_swiglu else fused_moe.ActivationType.SQUARED_RELU
        )
        with torch.no_grad():
            output = fused_moe.mcore_fused_moe(
                hidden, probs, fc1, fc2, activation, num_experts, 0, _vt(num_tokens), routing_map
            )

        assert fused_calls == 1
        assert output.shape == hidden.shape

    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize("activation_type", ["squared_relu", "swiglu"])
    def test_batch_invariant_moe_fused_matches_unfused(self, activation_type):
        """Fused input preprocessing preserves the complete MXFP8 MoE output bitwise."""
        from megatron.core.inference.moe import fused_moe
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            set_batch_invariant_mode,
        )

        if not fused_moe.HAVE_SCALED_GMM or torch.cuda.get_device_capability() != (10, 0):
            pytest.skip("MXFP8 scaled_grouped_mm parity requires PyTorch 2.10+ and SM100")

        torch.manual_seed(1234)
        num_tokens, hidden_size, ffn_size, topk, num_experts = 17, 128, 128, 2, 4
        hidden, probs, _ = self._make_inputs(num_tokens, hidden_size, topk, num_experts)
        token_ids = torch.arange(num_tokens, device="cuda")
        routing_map = torch.stack((token_ids % num_experts, (token_ids + 1) % num_experts), dim=1)
        valid_tokens = _vt(num_tokens - 3)

        def stack_weight(out_features, in_features):
            weights = [
                MXFP8Tensor.from_bf16(
                    torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16),
                    backend="triton",
                )
                for _ in range(num_experts)
            ]
            return MXFP8Tensor(
                data=torch.stack([weight.data for weight in weights]).contiguous(),
                scale=torch.stack([weight.scale for weight in weights]).contiguous(),
                dtype=torch.bfloat16,
                backend="triton",
            )

        is_swiglu = activation_type == "swiglu"
        fc1 = stack_weight(ffn_size * (2 if is_swiglu else 1), hidden_size)
        fc2 = stack_weight(hidden_size, ffn_size)
        activation = (
            fused_moe.ActivationType.SWIGLU if is_swiglu else fused_moe.ActivationType.SQUARED_RELU
        )

        with torch.no_grad(), set_batch_invariant_mode(True, backend="te_native"):
            fused = fused_moe.mcore_fused_moe(
                hidden, probs, fc1, fc2, activation, num_experts, 0, valid_tokens, routing_map
            )
            unfused = fused_moe.mcore_fused_moe(
                hidden,
                probs,
                fc1,
                fc2,
                activation,
                num_experts,
                0,
                valid_tokens,
                routing_map,
                disable_fused_quant_kernels=True,
            )

        fused = fused[: num_tokens - 3]
        unfused = unfused[: num_tokens - 3]
        assert torch.count_nonzero(fused) > 0
        assert torch.equal(fused.view(torch.uint8), unfused.view(torch.uint8))


def _make_te_mxfp8_expert_linear(quantizer, out_features, in_features):
    linear = torch.nn.Module()
    weight = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)
    linear.weight0 = torch.nn.Parameter(quantizer(weight), requires_grad=False)
    return linear


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="MXFP8 parameter storage requires Blackwell",
)
def test_model_conversion_preserves_bf16_parameters():
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    from megatron.core.inference.quantization.utils import quantize_model_to_mxfp8

    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    model = torch.nn.Module()
    model.attention = torch.nn.Linear(128, 64, bias=False, device="cuda", dtype=torch.bfloat16)
    model.mlp = torch.nn.Module()
    model.mlp.experts = torch.nn.Module()
    model.mlp.experts.num_local_experts = 1
    model.mlp.experts.linear_fc1 = _make_te_mxfp8_expert_linear(quantizer, 64, 128)
    model.mlp.experts.linear_fc2 = _make_te_mxfp8_expert_linear(quantizer, 128, 64)
    original_attention = model.attention.weight
    checkpoint_attention = torch.randn_like(model.attention.weight)
    with torch.no_grad():
        model.attention.weight.copy_(checkpoint_attention)

    quantize_model_to_mxfp8(model, backend="triton")

    assert model.attention.weight is original_attention
    assert model.attention.weight.dtype == torch.bfloat16
    assert torch.equal(model.attention.weight, checkpoint_attention)
    assert isinstance(model.mlp.experts.linear_fc1.weight0, MXFP8Tensor)
    assert isinstance(model.mlp.experts.linear_fc2.weight0, MXFP8Tensor)


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="MXFP8 parameter storage requires Blackwell",
)
def test_model_conversion_rejects_mixed_expert_precision():
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    from megatron.core.inference.quantization.utils import quantize_model_to_mxfp8

    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    model = torch.nn.Module()
    model.num_local_experts = 1
    model.linear_fc1 = _make_te_mxfp8_expert_linear(quantizer, 64, 128)
    model.linear_fc2 = torch.nn.Module()
    model.linear_fc2.weight0 = torch.nn.Parameter(
        torch.randn(128, 64, device="cuda", dtype=torch.bfloat16), requires_grad=False
    )
    original_weights = (model.linear_fc1.weight0, model.linear_fc2.weight0)

    with pytest.raises(ValueError, match="select both expert projections and all local experts"):
        quantize_model_to_mxfp8(model, backend="triton")

    assert model.linear_fc1.weight0 is original_weights[0]
    assert model.linear_fc2.weight0 is original_weights[1]
