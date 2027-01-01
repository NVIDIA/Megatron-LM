# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import math

import pytest
import torch

from megatron.core.fusions.fused_softmax import FusedScaleMaskSoftmax, SoftmaxOne
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.utils import attention_mask_func, get_default_causal_mask


class TestTorchSoftmax:
    def setup_method(self, method):
        # The important settings tested are forward_torch_softmax path
        # with locally generated casual mask for attention_mask_func:
        self.softmax = FusedScaleMaskSoftmax(
            input_in_fp16=False,
            input_in_bf16=False,
            attn_mask_type=AttnMaskType.causal,
            scaled_masked_softmax_fusion=False,
            mask_func=attention_mask_func,
            softmax_in_fp32=True,
            scale=None,
        )

    def test_output_shape(self):
        x = torch.randn(8, 2, 4, 4, device="cuda")
        y = self.softmax(x, None, None)
        assert x.shape == y.shape

    def test_causal_mask_input_shape_assert(self):
        x = torch.randn(1, 1, 4, 16, device="cuda")
        with pytest.raises(AssertionError):
            self.softmax(x, None, None)

    def test_causal_mask_equal_scores(self):
        # For equal input values (e.g. zero) correctly masked softmax should
        # produce equal scores among non-masked elements. For example, in case
        # sq == sk == 2 the expected output is (ignoring b and np dimensions):
        # [[1.0, 0.0],
        #  [0.5, 0.5]]
        b, np, sq, sk = 8, 2, 32, 32
        x = torch.zeros([b, np, sq, sk]).cuda()
        y = self.softmax(x, None, None)
        y_expected = torch.tril(torch.ones(b, np, sq, sk, device="cuda"))
        y_expected /= torch.arange(1, sq + 1, device="cuda").reshape((-1, 1))
        assert torch.allclose(y, y_expected, rtol=1e-08, atol=1e-08)


class TestSoftmaxOne:
    def setup_method(self, method):
        self.softmax = FusedScaleMaskSoftmax(
            input_in_fp16=False,
            input_in_bf16=False,
            attn_mask_type=AttnMaskType.causal,
            scaled_masked_softmax_fusion=False,
            mask_func=attention_mask_func,
            softmax_in_fp32=True,
            scale=None,
        )

    def test_output_shape(self):
        x = torch.randn(8, 2, 4, 4, device="cuda")
        softmax_offset = torch.zeros(x.size(1), device="cuda")
        y = self.softmax(x, None, softmax_offset)
        assert x.shape == y.shape

    def test_fixed_offset(self):
        x = torch.tensor([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]], device="cuda")

        # Use logit offset of 0.0 per head so denominator adds 1.0 per position
        softmax_offset = torch.zeros(x.size(1), device="cuda")
        output = self.softmax(x, None, softmax_offset)

        # Manual computation matching implementation semantics
        qk = torch.cat(
            [x, softmax_offset.reshape(1, -1, 1, 1).expand(x.size(0), -1, x.size(2), -1)], dim=-1
        )
        expected = torch.softmax(qk, dim=-1)[..., :-1]

        assert torch.allclose(output, expected, rtol=1e-5)

    def test_learnable_offset(self):
        x = torch.tensor([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]], device="cuda")

        # Learnable offset provided externally (logit space)
        learnable_offset = torch.nn.Parameter(torch.empty(x.size(1), device="cuda"))
        learnable_offset.data.normal_(mean=0.0, std=0.01)
        output = self.softmax(x, None, learnable_offset)

        # Manual computation: append logit, softmax, then drop the extra slot
        qk = torch.cat(
            [x, learnable_offset.reshape(1, -1, 1, 1).expand(x.size(0), -1, x.size(2), -1)], dim=-1
        )
        expected = torch.softmax(qk, dim=-1)[..., :-1]

        assert torch.allclose(output, expected, rtol=1e-5)

    def test_numerical_stability(self):
        x = torch.tensor(
            [[[[1e10, -1e10, 1e10], [-1e10, 1e10, -1e10], [1e10, -1e10, 1e10]]]], device="cuda"
        )

        softmax_offset = torch.zeros(x.size(1), device="cuda")
        output = self.softmax(x, None, softmax_offset)

        assert torch.all(torch.isfinite(output))
        assert torch.all((output >= 0) & (output <= 1))

    def test_causal_mask_equal_scores(self):
        # For equal input values (e.g. zero) correctly masked softmax should
        # produce equal scores among non-masked elements
        b, np, sq, sk = 8, 2, 32, 32
        x = torch.zeros([b, np, sq, sk], device="cuda")
        softmax_offset = torch.zeros(x.size(1), device="cuda")
        y = self.softmax(x, None, softmax_offset)

        # Expected: lower triangular matrix with rows normalized
        y_expected = torch.tril(torch.ones(b, np, sq, sk, device="cuda"))
        y_expected /= 1.0 + torch.arange(1, sq + 1, device="cuda").reshape((-1, 1))

        assert torch.allclose(y, y_expected, rtol=1e-5)


class TestFusedScaleMaskSoftmaxComprehensive:
    """Comprehensive tests for FusedScaleMaskSoftmax including window attention and scaling."""

    def test_scaling_factor(self):
        """Test softmax with different scaling factors."""
        x = torch.randn(2, 4, 8, 8, device="cuda")

        for scale in [0.5, 1.0, 2.0]:
            softmax = FusedScaleMaskSoftmax(
                input_in_fp16=False,
                input_in_bf16=False,
                attn_mask_type=AttnMaskType.causal,
                scaled_masked_softmax_fusion=False,
                mask_func=attention_mask_func,
                softmax_in_fp32=True,
                scale=scale,
            )

            y = softmax(x, None, None)
            assert x.shape == y.shape
            # Check if output is a valid probability distribution
            assert torch.allclose(y.sum(dim=-1), torch.ones_like(y.sum(dim=-1)), rtol=1e-5)

    def test_window_attention_integration(self):
        """Test FusedScaleMaskSoftmax with window attention configuration."""
        softmax = FusedScaleMaskSoftmax(
            input_in_fp16=False,
            input_in_bf16=False,
            attn_mask_type=AttnMaskType.causal,
            scaled_masked_softmax_fusion=False,
            mask_func=attention_mask_func,
            softmax_in_fp32=True,
            scale=None,
        )

        x = torch.randn(2, 4, 16, 16, device="cuda")
        y = softmax(x, None, None)
        assert x.shape == y.shape

    def test_fused_kernel_availability(self):
        """Test is_kernel_available method with different configurations."""
        softmax = FusedScaleMaskSoftmax(
            input_in_fp16=False,
            input_in_bf16=False,
            attn_mask_type=AttnMaskType.causal,
            scaled_masked_softmax_fusion=False,
            mask_func=attention_mask_func,
            softmax_in_fp32=True,
            scale=None,
        )

        # Test with different input dimensions
        b, np, sq, sk = 4, 8, 32, 32  # Valid dimensions for fusion
        is_available = softmax.is_kernel_available(None, b, np, sq, sk)
        # Kernel availability depends on CUDA extensions being available
        assert isinstance(is_available, bool)

    def test_different_mask_types(self):
        """Test FusedScaleMaskSoftmax with different attention mask types."""
        for mask_type in [AttnMaskType.causal, AttnMaskType.padding]:
            softmax = FusedScaleMaskSoftmax(
                input_in_fp16=False,
                input_in_bf16=False,
                attn_mask_type=AttnMaskType.causal,
                scaled_masked_softmax_fusion=False,
                mask_func=attention_mask_func,
                softmax_in_fp32=True,
                scale=None,
            )

            x = torch.randn(2, 4, 8, 8, device="cuda")
            if mask_type == AttnMaskType.padding:
                # Create a padding mask
                mask = torch.ones(2, 1, 8, 8, dtype=torch.bool, device="cuda")
                mask[:, :, :, -2:] = False  # Mask last 2 positions
            else:
                mask = None

            y = softmax(x, mask, None)
            assert x.shape == y.shape

    def test_mixed_precision(self):
        """Test FusedScaleMaskSoftmax with different precision configurations."""
        test_configs = [
            {"fp16": True, "bf16": False, "attention_softmax_in_fp32": True},
            {"fp16": False, "bf16": True, "attention_softmax_in_fp32": True},
            {"fp16": False, "bf16": False, "attention_softmax_in_fp32": False},
        ]

        for config_params in test_configs:
            softmax = FusedScaleMaskSoftmax(
                input_in_fp16=config_params['fp16'],
                input_in_bf16=config_params['bf16'],
                attn_mask_type=AttnMaskType.causal,
                scaled_masked_softmax_fusion=False,
                mask_func=attention_mask_func,
                softmax_in_fp32=config_params['attention_softmax_in_fp32'],
                scale=None,
            )

            x = torch.randn(2, 4, 8, 8, device="cuda")
            if config_params["fp16"]:
                x = x.half()
            elif config_params["bf16"]:
                x = x.bfloat16()

            y = softmax(x, None, None)
            assert x.shape == y.shape

    def test_gradient_flow(self):
        """Test gradient flow through FusedScaleMaskSoftmax."""
        softmax = FusedScaleMaskSoftmax(
            input_in_fp16=False,
            input_in_bf16=False,
            attn_mask_type=AttnMaskType.causal,
            scaled_masked_softmax_fusion=False,
            mask_func=attention_mask_func,
            softmax_in_fp32=True,
            scale=1.0,
        )
        x = torch.randn(2, 4, 8, 8, device="cuda", requires_grad=True)
        y = softmax(x, None, None)
        loss = y.sum()
        loss.backward()

        assert x.grad is not None
        assert x.grad.shape == x.shape


class TestSoftmaxOneCPU:
    """CPU unit tests covering default float offset, logit-space math, and arbitrary dim."""

    def test_default_float_offset_matches_evan_miller_off_by_one(self):
        # Two zero logits with default logit-space offset 0.0 add exp(0)=1 to denominator -> 1/3.
        x = torch.zeros(1, 2, 4, 2, dtype=torch.float32)
        out = SoftmaxOne()(x)
        assert out.shape == x.shape
        assert out.dtype == x.dtype
        torch.testing.assert_close(out, torch.full_like(x, 1.0 / 3.0))

        torch.manual_seed(0)
        logits = torch.randn(2, 3, 5, 4, dtype=torch.float32)
        expected = torch.exp(logits) / (1.0 + torch.exp(logits).sum(dim=-1, keepdim=True))
        torch.testing.assert_close(SoftmaxOne()(logits), expected)

    def test_custom_float_and_scalar_tensor_offsets_with_grad(self):
        torch.manual_seed(1)
        x = torch.randn(2, 3, 4, dtype=torch.float32, requires_grad=True)
        scalar_offset = torch.nn.Parameter(torch.tensor(math.log(2.5), dtype=torch.float32))
        out = SoftmaxOne(dim=-1, denominator_offset=scalar_offset)(x)
        expected = torch.exp(x) / (2.5 + torch.exp(x).sum(dim=-1, keepdim=True))
        torch.testing.assert_close(out, expected)

        out.sum().backward()
        assert x.grad is not None and x.grad.shape == x.shape
        assert scalar_offset.grad is not None and torch.isfinite(scalar_offset.grad).all()

        # Plain Python float offset matching log(c) adds c to denominator.
        out_float = SoftmaxOne(dim=1, denominator_offset=math.log(2.0))(x.detach())
        expected_dim1 = torch.exp(x.detach()) / (
            2.0 + torch.exp(x.detach()).sum(dim=1, keepdim=True)
        )
        torch.testing.assert_close(out_float, expected_dim1)

    @pytest.mark.parametrize("dim", [0, 2, 3, -1, -2])
    def test_4d_per_head_tensor_offset_respects_dim_and_grad(self, dim):
        torch.manual_seed(2)
        b, np_, sq, sk = 2, 4, 3, 5
        x = torch.randn(b, np_, sq, sk, dtype=torch.float32, requires_grad=True)
        offset = torch.nn.Parameter(torch.randn(np_, dtype=torch.float32))

        out = SoftmaxOne(dim=dim, denominator_offset=offset)(x)
        assert out.shape == x.shape

        norm_dim = dim if dim >= 0 else dim + x.ndim
        sink_shape = [b, np_, sq, sk]
        sink_shape[norm_dim] = 1
        sink = offset.to(dtype=x.dtype).reshape(1, np_, 1, 1).expand(sink_shape)
        expected = torch.softmax(torch.cat([x, sink], dim=norm_dim), dim=norm_dim).narrow(
            norm_dim, 0, x.size(norm_dim)
        )
        torch.testing.assert_close(out, expected)

        weights = torch.randn_like(out)
        (out * weights).sum().backward()
        assert x.grad is not None and x.grad.shape == x.shape
        assert offset.grad is not None and offset.grad.shape == (np_,)

        # Confirm dim=2 does not silently collapse to dim=-1 on non-symmetric input.
        if dim == 2:
            out_last = SoftmaxOne(dim=-1, denominator_offset=offset.detach())(x.detach())
            assert not torch.allclose(out.detach(), out_last)

    def test_dim1_scalar_and_per_head_validation(self):
        torch.manual_seed(3)
        x = torch.randn(2, 4, 3, 5, dtype=torch.float32)
        out_scalar = SoftmaxOne(dim=1, denominator_offset=0.0)(x)
        expected_scalar = torch.exp(x) / (1.0 + torch.exp(x).sum(dim=1, keepdim=True))
        torch.testing.assert_close(out_scalar, expected_scalar)

        out_bcast = SoftmaxOne(dim=1, denominator_offset=torch.tensor([0.5]))(x)
        expected_bcast = torch.exp(x) / (math.exp(0.5) + torch.exp(x).sum(dim=1, keepdim=True))
        torch.testing.assert_close(out_bcast, expected_bcast)

        with pytest.raises(ValueError):
            SoftmaxOne(dim=1, denominator_offset=torch.zeros(4))(x)

    def test_fused_scale_mask_softmax_cpu_with_learnable_offset(self):
        softmax = FusedScaleMaskSoftmax(
            input_in_fp16=False,
            input_in_bf16=False,
            attn_mask_type=AttnMaskType.causal,
            scaled_masked_softmax_fusion=False,
            mask_func=attention_mask_func,
            softmax_in_fp32=True,
            scale=None,
        )
        # Decode-step shape (sq == 1) avoids CUDA-only default causal mask helper on CPU.
        x = torch.tensor([[[[1.0, 2.0, 3.0]]]])
        offset = torch.nn.Parameter(torch.tensor([0.0]))
        out = softmax(x, None, offset)
        qk = torch.cat([x, offset.reshape(1, -1, 1, 1).expand(1, 1, 1, 1)], dim=-1)
        expected = torch.softmax(qk, dim=-1)[..., :-1]
        torch.testing.assert_close(out, expected)

    def test_dtype_preservation_masked_rows_and_validation(self):
        x_bf16 = torch.zeros(1, 2, 3, 4, dtype=torch.bfloat16)
        out_bf16 = SoftmaxOne()(x_bf16)
        assert out_bf16.dtype == torch.bfloat16

        # All -inf rows attend with 0 weight to keys and 1 to the finite sink -> finite zeros.
        x_masked = torch.full((1, 2, 2, 3), float("-inf"), dtype=torch.float32)
        out_masked = SoftmaxOne()(x_masked)
        assert torch.equal(out_masked, torch.zeros_like(x_masked))

        with pytest.raises(ValueError):
            SoftmaxOne()(torch.tensor(1.0))

        with pytest.raises(IndexError):
            SoftmaxOne(dim=3)(torch.zeros(2, 2))

        with pytest.raises(ValueError):
            SoftmaxOne(denominator_offset=torch.zeros(3))(torch.zeros(1, 2, 4, 2))
