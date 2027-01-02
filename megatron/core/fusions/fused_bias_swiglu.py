# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.


# pylint: disable=missing-function-docstring, missing-class-docstring

from functools import cache
from typing import Optional

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import unset_fake_temporarily

from megatron.core.jit import jit_fuser
from megatron.core.utils import nvtx_decorator

try:
    import triton  # noqa: F401  # pylint: disable=unused-import

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False


def _use_triton_swiglu(input, gate_clamp_scale, linear_clamp_scale) -> bool:
    """Whether the bias-free SwiGLU runs through the Triton kernels in fused_swiglu_triton.

    SiTU-GLU (gate/linear tanh clamp) keeps the torch.compile path.
    """
    return HAVE_TRITON and input.is_cuda and gate_clamp_scale is None and linear_clamp_scale is None


@cache
def _probe_clamp_boundaries():
    """Read the installed scalar-clamp subgradient using only CPU constants."""
    # PyTorch changed this within the 2.14 development series, so a version check
    # cannot distinguish builds. FunctionsManual.cpp at b2c75dd062 uses strict
    # inequalities; 4fdf77b940 uses inclusive ones. Probe both scalar-clamp forms
    # once on CPU, including calls under no_grad or inference_mode.
    # This zero-input probe needs real CPU constants, even during fake tracing.
    with unset_fake_temporarily(), torch.inference_mode(False), torch.enable_grad():
        gate = torch.tensor(1.0, dtype=torch.float32, device="cpu", requires_grad=True)
        linear = torch.tensor([-1.0, 1.0], dtype=torch.float32, device="cpu", requires_grad=True)
        gate_grad, linear_grad = torch.autograd.grad(
            gate.clamp(max=1.0) + linear.clamp(min=-1.0, max=1.0).sum(), (gate, linear)
        )
        gradients = [gate_grad.item(), *linear_grad.tolist()]
    if gradients not in ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]):
        raise RuntimeError(f"Unsupported scalar-clamp boundary gradients: {gradients}")
    return gradients[0] == 1.0


@torch.compiler.assume_constant_result
def _clamp_includes_boundaries():
    # Delay autograd initialization until this clamped backward is actually used.
    # Keep the cached probe outside tracing and specialize only its Python bool.
    return _probe_clamp_boundaries()


def _mark_feature_dim_static(*tensors: Optional[torch.Tensor]) -> None:
    """Keep the GLU width a compile-time constant in the ``jit_fuser`` kernels below.

    ``jit_fuser`` is ``torch.compile`` with automatic dynamic shapes, so once the kernels see
    a second width (the dense MLP and the shared expert have different FFN sizes, and kernel
    warmup compiles both), Dynamo recompiles them with a symbolic last dimension. The
    ``chunk``/``cat`` of the two halves then needs runtime index math, and Inductor picks a
    narrow-vector launch config that is several times slower. Marking the last dimension
    static gives each width its own specialized kernel; the set of widths is small and
    fixed by the model config. The token dimension stays free to become dynamic, so varying
    token counts (packing, routed experts) still share one compiled kernel.
    """
    is_compiling = getattr(torch.compiler, "is_compiling", None)
    if is_compiling is not None and is_compiling():
        # Inside an enclosing compiled region the outer trace decides the shapes.
        return
    mark_static = getattr(getattr(torch, "_dynamo", None), "mark_static", None)
    if mark_static is None:
        return
    for tensor in tensors:
        if tensor is not None and tensor.dim() > 0:
            mark_static(tensor, tensor.dim() - 1)


###### BIAS SWIGLU FUSION/ NO AUTOGRAD ################


@jit_fuser
def swiglu(y):
    """Performs SwiGLU (Swish-Gated Linear Unit) activation function.

    Args:
        y (torch.Tensor): Input tensor to be split into two halves along the last dimension.

    Returns:
        torch.Tensor: Result of SwiGLU activation: SiLU(y1) * y2, where y1, y2 are the split halves.
    """
    y_1, y_2 = torch.chunk(y, 2, -1)
    return F.silu(y_1) * y_2


@jit_fuser
def bias_swiglu(y, bias):
    """Performs SwiGLU activation with bias addition.

    Args:
        y (torch.Tensor): Input tensor.
        bias (torch.Tensor): Bias tensor to be added to input.

    Returns:
        torch.Tensor: Result of bias addition followed by SwiGLU activation.
    """
    y = y + bias
    return swiglu(y)


@jit_fuser
def weighted_swiglu(y, weights):
    dtype = y.dtype
    res = swiglu(y) * weights
    return res.to(dtype)


@jit_fuser
def clamped_swiglu(y, clamp_value):
    """Perform SwiGLU after clamping both halves of the input."""
    dtype = y.dtype
    y_1, y_2 = torch.chunk(y.to(torch.float32), 2, -1)
    y_1 = y_1.clamp(min=None, max=clamp_value)
    y_2 = y_2.clamp(min=-clamp_value, max=clamp_value)
    res = F.silu(y_1) * y_2
    return res.to(dtype)


@jit_fuser
def bias_clamped_swiglu(y, bias, clamp_value):
    """Perform clamped SwiGLU after bias addition."""
    return clamped_swiglu(y + bias, clamp_value)


@jit_fuser
def clamped_weighted_swiglu(y, weights, clamp_value):
    """Perform token-weighted clamped SwiGLU."""
    dtype = y.dtype
    res = clamped_swiglu(y, clamp_value) * weights
    return res.to(dtype)


@jit_fuser
def _tanh_clamp_and_deriv(y: torch.Tensor, clamp_scale: float):
    """Soft-clamps ``y`` and returns the clamp derivative alongside it, both in fp32."""
    t = torch.tanh(y.float() / clamp_scale)
    return clamp_scale * t, 1 - t * t


@jit_fuser
def situ_glu(y, gate_clamp_scale: float, linear_clamp_scale: Optional[float]):
    """SiTU-GLU: ``s_g * tanh(y1 / s_g) * sigmoid(y1) * y2``, with ``y2`` optionally clamped."""
    dtype = y.dtype
    y_1, y_2 = torch.chunk(y, 2, -1)
    c, _ = _tanh_clamp_and_deriv(y_1, gate_clamp_scale)
    gate = c * torch.sigmoid(y_1)
    if linear_clamp_scale is not None:
        y_2, _ = _tanh_clamp_and_deriv(y_2, linear_clamp_scale)
    return (gate * y_2).to(dtype)


@jit_fuser
def bias_situ_glu(y, bias, gate_clamp_scale: float, linear_clamp_scale: Optional[float]):
    """Bias addition followed by SiTU-GLU. The clamps act on the full pre-activation."""
    return situ_glu(y + bias, gate_clamp_scale, linear_clamp_scale)


@jit_fuser
def weighted_situ_glu(y, weights, gate_clamp_scale: float, linear_clamp_scale: Optional[float]):
    dtype = y.dtype
    res = situ_glu(y, gate_clamp_scale, linear_clamp_scale) * weights
    return res.to(dtype)


# gradient of tanh approximation of gelu
# gradient of actual gelu is:
# 0.5 * (1. + torch.erf(x * 0.70710678)) + 0.3989423 * x * torch.exp(-0.5 * x * x)
@jit_fuser
def swiglu_back(g, y):
    """Computes the gradient for the SwiGLU activation function.

    Args:
        g (torch.Tensor): Gradient tensor from the subsequent layer.
        y (torch.Tensor): Input tensor that was used in the forward pass.

    Returns:
        torch.Tensor: Gradient with respect to the input tensor, computed using the
            chain rule and the derivative of the SiLU activation function.
    """
    y_1, y_2 = torch.chunk(y, 2, -1)
    return torch.cat(
        (g * torch.sigmoid(y_1) * (1 + y_1 * (1 - torch.sigmoid(y_1))) * y_2, g * F.silu(y_1)), -1
    )


@jit_fuser
def bias_swiglu_back(g, y, bias):
    """Computes the gradient for the biased SwiGLU activation function.

    Args:
        g (torch.Tensor): Gradient tensor from the subsequent layer.
        y (torch.Tensor): Input tensor that was used in the forward pass.
        bias (torch.Tensor): Bias tensor that was added in the forward pass.

    Returns:
        torch.Tensor: Gradient with respect to the input tensor, computed after
            applying the bias addition.
    """
    y = y + bias
    return swiglu_back(g, y)


@jit_fuser
def weighted_swiglu_back(g, y, weights):
    input_dtype = y.dtype
    w_dtype = weights.dtype
    input_grad = swiglu_back(g * weights, y)
    # precison of w may be higher than y and g, so we need to cast g to w_dtype
    weights_grad = swiglu(y) * g.to(w_dtype)
    weights_grad = torch.sum(weights_grad, dim=-1, keepdim=True)
    return input_grad.to(input_dtype), weights_grad.to(w_dtype)


@jit_fuser
def clamped_swiglu_back(g, y, clamp_value):
    """Compute the input gradient for clamped SwiGLU."""
    dtype = y.dtype
    y_1, y_2 = torch.chunk(y.to(torch.float32), 2, -1)
    y_1c = y_1.clamp(min=None, max=clamp_value)
    y_2c = y_2.clamp(min=-clamp_value, max=clamp_value)
    if _clamp_includes_boundaries():
        gate_mask = y_1 <= clamp_value
        linear_mask = (y_2 >= -clamp_value) & (y_2 <= clamp_value)
    else:
        gate_mask = y_1 < clamp_value
        linear_mask = (y_2 > -clamp_value) & (y_2 < clamp_value)
    res = torch.cat(
        (
            g
            * torch.sigmoid(y_1c)
            * (1 + y_1c * (1 - torch.sigmoid(y_1c)))
            * y_2c
            * gate_mask.to(g.dtype),
            g * F.silu(y_1c) * linear_mask.to(g.dtype),
        ),
        -1,
    )
    return res.to(dtype)


@jit_fuser
def bias_clamped_swiglu_back(g, y, bias, clamp_value):
    """Compute the input gradient for clamped SwiGLU with bias."""
    return clamped_swiglu_back(g, y + bias, clamp_value)


@jit_fuser
def clamped_weighted_swiglu_back(g, y, weights, clamp_value):
    """Compute input and weight gradients for token-weighted clamped SwiGLU."""
    input_dtype = y.dtype
    w_dtype = weights.dtype
    input_grad = clamped_swiglu_back(g * weights, y, clamp_value)
    weights_grad = clamped_swiglu(y, clamp_value) * g.to(w_dtype)
    weights_grad = torch.sum(weights_grad, dim=-1, keepdim=True)
    return input_grad.to(input_dtype), weights_grad.to(w_dtype)


@jit_fuser
def _situ_glu_grads(g, y, gate_clamp_scale: float, linear_clamp_scale: Optional[float]):
    """Gradients of SiTU-GLU w.r.t. the two halves of ``y``, kept in fp32."""
    y_1, y_2 = torch.chunk(y, 2, -1)
    c, sech2 = _tanh_clamp_and_deriv(y_1, gate_clamp_scale)
    sig = torch.sigmoid(y_1)
    gate = c * sig
    if linear_clamp_scale is not None:
        lin, lin_sech2 = _tanh_clamp_and_deriv(y_2, linear_clamp_scale)
        dy_2 = lin_sech2 * gate * g
    else:
        lin = y_2
        dy_2 = gate * g
    dy_1 = (sech2 + c * (1 - sig)) * sig * lin * g
    return dy_1, dy_2


@jit_fuser
def situ_glu_back(g, y, gate_clamp_scale: float, linear_clamp_scale: Optional[float]):
    input_dtype = y.dtype
    dy_1, dy_2 = _situ_glu_grads(g, y, gate_clamp_scale, linear_clamp_scale)
    return torch.cat((dy_1, dy_2), -1).to(input_dtype)


@jit_fuser
def bias_situ_glu_back(g, y, bias, gate_clamp_scale: float, linear_clamp_scale: Optional[float]):
    return situ_glu_back(g, y + bias, gate_clamp_scale, linear_clamp_scale)


@jit_fuser
def weighted_situ_glu_back(
    g, y, weights, gate_clamp_scale: float, linear_clamp_scale: Optional[float]
):
    input_dtype = y.dtype
    w_dtype = weights.dtype
    dy_1, dy_2 = _situ_glu_grads(g * weights, y, gate_clamp_scale, linear_clamp_scale)
    input_grad = torch.cat((dy_1, dy_2), -1)
    # precison of w may be higher than y and g, so we need to cast g to w_dtype
    weights_grad = situ_glu(y, gate_clamp_scale, linear_clamp_scale) * g.to(w_dtype)
    weights_grad = torch.sum(weights_grad, dim=-1, keepdim=True)
    return input_grad.to(input_dtype), weights_grad.to(w_dtype)


class BiasSwiGLUFunction(torch.autograd.Function):
    """Custom autograd function for SwiGLU activation with bias support."""

    @staticmethod
    @nvtx_decorator()
    def forward(
        ctx,
        input,
        bias,
        fp8_input_store,
        cpu_offload_input,
        clamp_value,
        gate_clamp_scale,
        linear_clamp_scale,
    ):
        """Forward pass of biased SwiGLU activation.

        Args:
            ctx: Autograd context object for saving tensors for backward pass.
            input (torch.Tensor): Input tensor to apply SwiGLU to.
            bias (torch.Tensor): Bias tensor to be added to input before SwiGLU.
            fp8_input_store (bool): If True, stores intermediate values in FP8 format.
            clamp_value (Optional[float]): If set, hard-clamp both halves of the input before
                SwiGLU. Mutually exclusive with ``gate_clamp_scale``.
            gate_clamp_scale (Optional[float]): If set, use SiTU-GLU instead of SwiGLU, with the
                gate's linear factor soft-clamped to this scale.
            linear_clamp_scale (Optional[float]): If set, also soft-clamp the linear half to this
                scale. Requires ``gate_clamp_scale``.

        Returns:
            torch.Tensor: Result of applying bias addition followed by SwiGLU activation.
        """
        input_for_backward = input.to(torch.float8_e4m3fn) if fp8_input_store else input
        if cpu_offload_input:
            input_for_backward.activation_offloading = True
            bias.activation_offloading = True
        ctx.save_for_backward(input_for_backward, bias)
        ctx.ori_input_dtype = input.dtype
        ctx.fp8_input_store = fp8_input_store
        ctx.clamp_value = clamp_value
        ctx.gate_clamp_scale = gate_clamp_scale
        ctx.linear_clamp_scale = linear_clamp_scale
        _mark_feature_dim_static(input, bias)
        if gate_clamp_scale is not None:
            return bias_situ_glu(input, bias, gate_clamp_scale, linear_clamp_scale)
        if clamp_value is not None and clamp_value > 0:
            return bias_clamped_swiglu(input, bias, clamp_value)
        return bias_swiglu(input, bias)

    @staticmethod
    @nvtx_decorator()
    def backward(ctx, grad_output):
        """Backward pass of biased SwiGLU activation.

        Args:
            ctx: Autograd context object containing saved tensors from forward pass.
            grad_output (torch.Tensor): Gradient of the loss with respect to the output.

        Returns:
            tuple: Tuple containing:
                - Gradient with respect to the input tensor
                - Gradient with respect to the bias tensor
                - None for fp8_input_store parameter
        """
        input, bias = ctx.saved_tensors
        input = input.to(ctx.ori_input_dtype) if ctx.fp8_input_store else input
        _mark_feature_dim_static(grad_output, input, bias)
        if ctx.gate_clamp_scale is not None:
            tmp = bias_situ_glu_back(
                grad_output, input, bias, ctx.gate_clamp_scale, ctx.linear_clamp_scale
            )
        elif ctx.clamp_value is not None and ctx.clamp_value > 0:
            tmp = bias_clamped_swiglu_back(grad_output, input, bias, ctx.clamp_value)
        else:
            tmp = bias_swiglu_back(grad_output, input, bias)
        return tmp, tmp, None, None, None, None, None


class SwiGLUFunction(torch.autograd.Function):
    """Custom autograd function for SwiGLU activation without bias."""

    @staticmethod
    @nvtx_decorator()
    def forward(
        ctx,
        input,
        fp8_input_store,
        cpu_offload_input,
        clamp_value,
        gate_clamp_scale,
        linear_clamp_scale,
    ):
        """Forward pass of SwiGLU activation.

        Args:
            ctx: Autograd context object for saving tensors for backward pass.
            input (torch.Tensor): Input tensor to apply SwiGLU to.
            fp8_input_store (bool): If True, stores intermediate values in FP8 format.
            clamp_value (Optional[float]): If set, hard-clamp both halves of the input before
                SwiGLU. Mutually exclusive with ``gate_clamp_scale``.
            gate_clamp_scale (Optional[float]): If set, use SiTU-GLU instead of SwiGLU, with the
                gate's linear factor soft-clamped to this scale.
            linear_clamp_scale (Optional[float]): If set, also soft-clamp the linear half to this
                scale. Requires ``gate_clamp_scale``.

        Returns:
            torch.Tensor: Result of applying SwiGLU activation.
        """
        input_for_backward = input.to(torch.float8_e4m3fn) if fp8_input_store else input
        if cpu_offload_input:
            input_for_backward.activation_offloading = True
        ctx.save_for_backward(input_for_backward)
        ctx.ori_input_dtype = input.dtype
        ctx.fp8_input_store = fp8_input_store
        ctx.clamp_value = clamp_value
        ctx.gate_clamp_scale = gate_clamp_scale
        ctx.linear_clamp_scale = linear_clamp_scale
        _mark_feature_dim_static(input)
        if gate_clamp_scale is not None:
            return situ_glu(input, gate_clamp_scale, linear_clamp_scale)
        if clamp_value is not None and clamp_value > 0:
            return clamped_swiglu(input, clamp_value)
        return swiglu(input)

    @staticmethod
    @nvtx_decorator()
    def backward(ctx, grad_output):
        """Backward pass of SwiGLU activation.

        Args:
            ctx: Autograd context object containing saved tensors from forward pass.
            grad_output (torch.Tensor): Gradient of the loss with respect to the output.

        Returns:
            tuple: Tuple containing:
                - Gradient with respect to the input tensor
                - None for fp8_input_store parameter
        """
        input = ctx.saved_tensors[0]
        input = input.to(ctx.ori_input_dtype) if ctx.fp8_input_store else input
        _mark_feature_dim_static(grad_output, input)
        if ctx.gate_clamp_scale is not None:
            tmp = situ_glu_back(grad_output, input, ctx.gate_clamp_scale, ctx.linear_clamp_scale)
        elif ctx.clamp_value is not None and ctx.clamp_value > 0:
            tmp = clamped_swiglu_back(grad_output, input, ctx.clamp_value)
        else:
            tmp = swiglu_back(grad_output, input)
        return tmp, None, None, None, None, None


class WeightedSwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, input, weights, fp8_input_store, clamp_value, gate_clamp_scale, linear_clamp_scale
    ):
        # Lazy import avoids the TE extension -> MLP -> fusion import cycle.
        from megatron.core.extensions.transformer_engine import propagate_te_grouped_tensor_marker

        input_for_backward = input.to(torch.float8_e4m3fn) if fp8_input_store else input
        propagate_te_grouped_tensor_marker(input, input_for_backward)
        ctx.save_for_backward(input_for_backward, weights)
        ctx.ori_input_dtype = input.dtype
        ctx.fp8_input_store = fp8_input_store
        ctx.clamp_value = clamp_value
        ctx.gate_clamp_scale = gate_clamp_scale
        ctx.linear_clamp_scale = linear_clamp_scale
        _mark_feature_dim_static(input)
        if gate_clamp_scale is not None:
            return weighted_situ_glu(input, weights, gate_clamp_scale, linear_clamp_scale)
        if clamp_value is not None and clamp_value > 0:
            return clamped_weighted_swiglu(input, weights, clamp_value)
        return weighted_swiglu(input, weights)

    @staticmethod
    def backward(ctx, grad_output):
        input, weights = ctx.saved_tensors
        input = input.to(ctx.ori_input_dtype) if ctx.fp8_input_store else input
        _mark_feature_dim_static(grad_output, input)
        if ctx.gate_clamp_scale is not None:
            tmp, wgrad = weighted_situ_glu_back(
                grad_output, input, weights, ctx.gate_clamp_scale, ctx.linear_clamp_scale
            )
        elif ctx.clamp_value is not None and ctx.clamp_value > 0:
            tmp, wgrad = clamped_weighted_swiglu_back(grad_output, input, weights, ctx.clamp_value)
        else:
            tmp, wgrad = weighted_swiglu_back(grad_output, input, weights)
        return tmp, wgrad, None, None, None, None


def bias_swiglu_impl(
    input,
    bias,
    fp8_input_store=False,
    cpu_offload_input=False,
    clamp_value=None,
    gate_clamp_scale: Optional[float] = None,
    linear_clamp_scale: Optional[float] = None,
):
    """Implementation of biased SwiGLU that handles different input shapes.

    This function reshapes the input if necessary, applies the SwiGLU activation
    (with or without bias), and restores the original shape.

    Args:
        input (torch.Tensor): Input tensor to apply SwiGLU activation.
        bias (torch.Tensor, optional): Bias tensor to be added to input. If None,
            uses the bias-free SwiGLU variant.
        fp8_input_store (bool, optional): Whether to store intermediate values in FP8 format.
            Defaults to False.
        cpu_offload_input (bool, optional): Whether to mark saved activation inputs for CPU
            offloading. Defaults to False.
        clamp_value (float, optional): Maximum gate value and absolute linear value. When None,
            preserve the legacy unclamped SwiGLU behavior. Mutually exclusive with
            ``gate_clamp_scale``.
        gate_clamp_scale (Optional[float]): If set, compute SiTU-GLU instead of SwiGLU: the gate
            becomes ``s_g * tanh(x / s_g) * sigmoid(x)``, bounded by ``s_g``.
        linear_clamp_scale (Optional[float]): If set, also soft-clamp the linear half, bounding
            the output by ``gate_clamp_scale * linear_clamp_scale``. Requires ``gate_clamp_scale``.

    Returns:
        torch.Tensor: Result of biased SwiGLU activation.

    Raises:
        AssertionError: If input tensor does not have 2 or 3 dimensions.
    """
    ori_shape = input.shape
    assert len(ori_shape) in [2, 3]
    assert gate_clamp_scale is not None or linear_clamp_scale is None
    assert gate_clamp_scale is None or clamp_value is None
    input = input.view(-1, ori_shape[-1])
    if bias is not None:
        output = BiasSwiGLUFunction.apply(
            input,
            bias,
            fp8_input_store,
            cpu_offload_input,
            clamp_value,
            gate_clamp_scale,
            linear_clamp_scale,
        )
    elif _use_triton_swiglu(input, gate_clamp_scale, linear_clamp_scale):
        from megatron.core.fusions.fused_swiglu_triton import TritonSwiGLUFunction

        output = TritonSwiGLUFunction.apply(input, fp8_input_store, cpu_offload_input, clamp_value)
    else:
        output = SwiGLUFunction.apply(
            input,
            fp8_input_store,
            cpu_offload_input,
            clamp_value,
            gate_clamp_scale,
            linear_clamp_scale,
        )

    return output if len(ori_shape) == 2 else output.view(ori_shape[0], ori_shape[1], -1)


def weighted_bias_swiglu_impl(
    input,
    bias,
    weights,
    fp8_input_store=False,
    clamp_value=None,
    gate_clamp_scale: Optional[float] = None,
    linear_clamp_scale: Optional[float] = None,
):
    """
    Token-wise-weighted bias swiglu fusion.

    Args:
        clamp_value (float, optional): Maximum gate value and absolute linear value. When None,
            preserve the legacy unclamped SwiGLU behavior. Mutually exclusive with
            ``gate_clamp_scale``.
        gate_clamp_scale (Optional[float]): If set, compute SiTU-GLU instead of SwiGLU: the gate
            becomes ``s_g * tanh(x / s_g) * sigmoid(x)``, bounded by ``s_g``.
        linear_clamp_scale (Optional[float]): If set, also soft-clamp the linear half. Requires
            ``gate_clamp_scale``.
    """
    ori_shape = input.shape
    assert len(ori_shape) in [2, 3]
    assert gate_clamp_scale is not None or linear_clamp_scale is None
    assert gate_clamp_scale is None or clamp_value is None
    # Lazy import avoids the TE extension -> MLP -> fusion import cycle.
    from megatron.core.extensions.transformer_engine import propagate_te_grouped_tensor_marker

    input = propagate_te_grouped_tensor_marker(input, input.view(-1, ori_shape[-1]))
    if bias is not None:
        raise NotImplementedError("Bias is not supported for weighted swiglu fusion")
    elif _use_triton_swiglu(input, gate_clamp_scale, linear_clamp_scale):
        from megatron.core.fusions.fused_swiglu_triton import TritonWeightedSwiGLUFunction

        output = TritonWeightedSwiGLUFunction.apply(input, weights, fp8_input_store, clamp_value)
    else:
        output = WeightedSwiGLUFunction.apply(
            input, weights, fp8_input_store, clamp_value, gate_clamp_scale, linear_clamp_scale
        )

    return output if len(ori_shape) == 2 else output.view(ori_shape[0], ori_shape[1], -1)


# bias_swiglu_impl = BiasSwiGLUFunction.apply
# swiglu_impl = SwiGLUFunction.apply
