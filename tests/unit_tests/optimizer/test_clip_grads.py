# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.optimizer.clip_grads import (
    clip_grad_by_total_norm_fp32,
    count_zeros_fp32,
    get_grad_norm_fp32,
    l2_norm_impl,
    multi_tensor_applier,
)
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from tests.unit_tests.test_utilities import Utils


def test_grad_norm_skip_threshold_config():
    """Test that grad_norm_skip_threshold config has correct default."""
    config = OptimizerConfig()
    assert config.grad_norm_skip_threshold == float('inf')


class TestCountZerosFp32GtpPadding:
    """count_zeros_fp32 must exclude GTP alignment-padding rows: they are structural zeros
    (never written by the wgrad GEMM, see generalized_tensor_parallelism), not real zero
    gradients, so counting them inflates GTP's num_zeros relative to 3D. The distributed
    optimizer stamps the per-shard pad-element count onto `.gtp_pad_zeros`
    (tensor_parallel.gtp_local_pad_zero_count) for count_zeros_fp32 to subtract."""

    def setup_method(self):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

    def teardown_method(self):
        Utils.destroy_model_parallel()

    def _make_param(self, grad, gtp_pad_zeros=0):
        param = torch.nn.Parameter(torch.zeros_like(grad))
        param.grad = grad
        if gtp_pad_zeros:
            param.gtp_pad_zeros = gtp_pad_zeros
        return param

    def test_padding_elements_excluded_from_zero_count(self):
        grad = torch.zeros(8, 4, device='cuda')
        grad[0, 0] = 1.0
        # Last 3 rows (12 elements) are structural GTP padding, not real zero gradient.
        param = self._make_param(grad, gtp_pad_zeros=12)

        num_zeros = count_zeros_fp32(
            [param], grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )

        assert num_zeros == grad.numel() - 1 - 12

    def test_no_gtp_pad_zeros_attribute_counts_all_zeros(self):
        """Non-GTP params (no .gtp_pad_zeros stamped) are unaffected by the correction."""
        grad = torch.zeros(8, 4, device='cuda')
        grad[0, 0] = 1.0
        param = self._make_param(grad)

        num_zeros = count_zeros_fp32(
            [param], grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )

        assert num_zeros == grad.numel() - 1


def _mixed_dtype_grads(first_dtype):
    """One FP32 gradient and several BF16 ones, ordered with ``first_dtype`` first.

    This is what the precision-aware optimizer's decoupled gradients look like when a model keeps
    some parameters in FP32 (for example MoE router weights) and reduces the rest in BF16.
    """
    gen = torch.Generator(device="cuda").manual_seed(1234)
    fp32 = [torch.randn(1000, device="cuda", generator=gen)]
    bf16 = [
        torch.randn(n, device="cuda", generator=gen).to(torch.bfloat16)
        for n in (4096, 65536, 70000)
    ]
    return fp32 + bf16 if first_dtype == torch.float32 else bf16 + fp32


class TestMixedDtypeGradients:
    """The fused multi-tensor kernels read a whole list as its first tensor's dtype, so the
    gradient norm and clipping must launch them once per dtype."""

    def setup_method(self):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

    def teardown_method(self):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "first_dtype", [torch.float32, torch.bfloat16], ids=["fp32_first", "bf16_first"]
    )
    def test_grad_norm_of_mixed_dtypes(self, first_dtype):
        grads = _mixed_dtype_grads(first_dtype)

        norm = get_grad_norm_fp32(
            grads, grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )

        expected = torch.sqrt(sum((grad.double() ** 2).sum() for grad in grads))
        actual = torch.as_tensor(norm, dtype=torch.float64, device="cuda").reshape(())
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=0)

    @pytest.mark.parametrize(
        "empty_dtype", [torch.float32, torch.bfloat16], ids=["empty_fp32", "empty_bf16"]
    )
    def test_grad_norm_skips_a_dtype_with_only_empty_grads(self, empty_dtype):
        """A dtype whose gradients are all empty adds nothing to the norm.

        The fused applier drops empty tensors and returns None once none are left, so such a
        dtype group must not reach it.
        """
        other_dtype = torch.bfloat16 if empty_dtype == torch.float32 else torch.float32
        gen = torch.Generator(device="cuda").manual_seed(1234)
        nonempty = torch.randn(4096, device="cuda", generator=gen).to(other_dtype)
        grads = [torch.empty(0, device="cuda", dtype=empty_dtype), nonempty]

        norm = get_grad_norm_fp32(
            grads, grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )

        expected = torch.sqrt((nonempty.double() ** 2).sum())
        actual = torch.as_tensor(norm, dtype=torch.float64, device="cuda").reshape(())
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=0)

    def test_grad_norm_of_only_empty_grads_is_zero(self):
        grads = [
            torch.empty(0, device="cuda", dtype=torch.float32),
            torch.empty(0, device="cuda", dtype=torch.bfloat16),
        ]

        norm = get_grad_norm_fp32(
            grads, grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )

        assert float(norm) == 0.0

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_grad_norm_of_one_dtype_is_one_fused_norm(self, dtype):
        """A list of one dtype gives the same bits as a single fused l2-norm call."""
        grads = [grad.to(dtype) for grad in _mixed_dtype_grads(torch.float32)]

        norm = get_grad_norm_fp32(
            grads, grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )

        dummy_overflow_buf = torch.zeros(1, dtype=torch.int, device="cuda")
        fused_norm, _ = multi_tensor_applier(l2_norm_impl, dummy_overflow_buf, [grads], False)
        squared = fused_norm**2.0
        if isinstance(norm, torch.Tensor):
            assert torch.equal(norm, squared.pow(0.5))
        else:
            assert norm == squared.item() ** 0.5

    @pytest.mark.parametrize(
        "first_dtype", [torch.float32, torch.bfloat16], ids=["fp32_first", "bf16_first"]
    )
    def test_clip_scales_mixed_dtype_decoupled_grads(self, first_dtype):
        grads = _mixed_dtype_grads(first_dtype)
        params = []
        for grad in grads:
            param = torch.nn.Parameter(torch.zeros_like(grad))
            param.decoupled_grad = grad.clone()
            params.append(param)
        total_norm = torch.tensor([4.0], device="cuda")

        clip_grad_by_total_norm_fp32(params, 1.0, total_norm, use_decoupled_grad=True)

        clip_coeff = (1.0 / (total_norm + 1.0e-6)).clamp_max(1.0)
        for param, grad in zip(params, grads):
            assert param.decoupled_grad.dtype == grad.dtype
            assert torch.equal(param.decoupled_grad, (grad.float() * clip_coeff).to(grad.dtype))
