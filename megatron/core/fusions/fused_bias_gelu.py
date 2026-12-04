# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

import torch

from megatron.core.jit import jit_fuser

# BIAS GELU FUSION/ NO AUTOGRAD ################
# 1/sqrt(2*pi)-> 0.3989423
# 1/sqrt(2)   -> 0.70710678
# sqrt(2/pi)  -> 0.79788456
# this function is tanh approximation of gelu
# actual gelu is:
# x * 0.5 * (1.0 + torch.erf(x * 0.70710678))


@jit_fuser
def bias_gelu(bias, y):
    """Adds the bias to y and applies the tanh approximation of GELU."""
    x = bias + y
    return x * 0.5 * (1.0 + torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x)))


# gradient of tanh approximation of gelu
# gradient of actual gelu is:
# 0.5 * (1. + torch.erf(x * 0.70710678)) + 0.3989423 * x * torch.exp(-0.5 * x * x)
@jit_fuser
def bias_gelu_back(g, bias, y):
    """Gradient of bias_gelu with respect to y and the bias, given the output gradient g."""
    x = bias + y
    dtype = torch.promote_types(x.dtype, g.dtype)
    # FP16 is evaluated in FP32, as F.gelu's backward does: in FP16, 0.1070322243 * x * x overflows
    # for |x| above about 780, and the zero (1 - tanh_out * tanh_out) times that inf is NaN where
    # the derivative is 0 or 1. BF16 has the exponent range of FP32 and stays in BF16.
    if x.dtype == torch.float16:
        x = x.float()
    tanh_out = torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x))
    # sqrt(2/pi) * 3 * 0.044715 -> 0.1070322243
    ff = 0.5 * x * ((1 - tanh_out * tanh_out) * (0.79788456 + 0.1070322243 * x * x)) + 0.5 * (
        1 + tanh_out
    )
    return (ff * g).to(dtype)


class GeLUFunction(torch.autograd.Function):
    """Bias add and tanh-approximate GELU that saves only the input and the bias for backward."""

    @staticmethod
    # bias is an optional argument
    def forward(ctx, input, bias):
        ctx.save_for_backward(input, bias)
        return bias_gelu(bias, input)

    @staticmethod
    def backward(ctx, grad_output):
        input, bias = ctx.saved_tensors
        tmp = bias_gelu_back(grad_output, bias, input)
        return tmp, tmp

    # This is required to make Sphinx happy :-(
    @classmethod
    def apply(cls, *args, **kwargs):
        return super().apply(*args, **kwargs)


bias_gelu_impl = GeLUFunction.apply
