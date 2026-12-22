# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""MXFP8 tanh-clamped squared-ReLU MLP with the activation and quantize in GEMM epilogues.

A non-gated MXFP8 MLP with the fused tanh-clamped squared-ReLU runs ``linear_fc1`` (cuBLAS
MXFP8 GEMM, bf16 ``h``), the clamped squared-ReLU, the MXFP8 quantize of fc2's input and
``linear_fc2``; in the backward fc2's dgrad GEMM, the activation backward and the MXFP8
quantize of fc1's grad_output.

With ``TransformerConfig.mxfp8_squared_relu_gemm_epilogue`` the two GEMMs that feed the
activation run the CuTe DSL kernels of ``cute_dsl_squared_relu_gemm.py`` instead of cuBLAS,
inside the MLP's own Transformer Engine modules (``Linear`` / ``LayerNormLinear``, their
weights, saved tensors and wgrad paths unchanged):

- fc1's forward GEMM writes ``h`` (bf16, returned as fc1's output and saved by the activation
  as before) and the activation quantized to MXFP8 row- and column-wise with fc2's input
  quantizer. fc2 takes that tensor as a pre-quantized input, so no activation kernel and no
  quantize of fc2's input run. fc2 keeps only its column-wise half for its wgrad, as when it
  quantizes its own input.
- In the backward, fc2's grad_output is quantized by fc2's grad_output quantizer (the same
  cast fc2 runs otherwise, done one step earlier so the dgrad GEMM can be recognized), and
  fc2's dgrad GEMM reads ``h``, applies the activation backward and writes the result as MXFP8
  row- and column-wise with fc1's grad_output quantizer. fc1's backward takes it as a
  pre-quantized grad_output: no activation-backward kernel and no quantize of it run.

The GEMMs are routed by rebinding ``general_gemm`` in TE's ``linear`` and ``layernorm_linear``
modules. A call is taken only when this MLP's code armed it: the forward GEMM issued while fc1
runs under ``forward``, and the dgrad GEMM whose grad_output is the tensor this MLP's hook
quantized. Every other call goes to TE unchanged.

The math is the unfused path's (the kernel file states the terms), and the results are
bitwise identical. The configuration the flag requires is checked at startup by
``TransformerConfig``. MLPs that do not execute in MXFP8 (BF16 layers under a per-module
precision override) and routed experts (per-token scale) keep the unfused path by design. Any
other call the kernels cannot take at run time (a GPU other than SM100, a shape the kernels do
not tile, a GEMM or quantizer other than the expected MXFP8 E4M3 one) runs the unfused path,
and the first such call logs one warning. The first fused backward logs one warning saying
the epilogues engaged (rank 0).
"""

import logging
from typing import Optional

import torch

from megatron.core._rank_utils import log_single_rank

logger = logging.getLogger(__name__)

_KERNELS = None
_FWD = None  # the armed fc1 forward GEMM request, or None
_BWD = {}  # rowwise data pointer of an armed fc2 grad_output -> (h, clamp scale, quantizer)
_INSTALLED = False
_WARNED = False
_ENGAGED = False


def _warn_fallback(reason: str) -> None:
    """Log the first unfused fallback (one warning per process, on rank 0)."""
    global _WARNED
    if _WARNED:
        return
    _WARNED = True
    log_single_rank(
        logger,
        logging.WARNING,
        f"mxfp8_squared_relu_gemm_epilogue: {reason}; this MLP call runs the unfused "
        "activation and quantize (further fallbacks are not logged).",
    )


class _Request:
    """An armed fc1 forward GEMM: its clamp scale, fc2's input quantizer, and the result."""

    def __init__(self, clamp_scale: float, quantizer):
        self.clamp_scale = clamp_scale
        self.quantizer = quantizer
        self.act = None
        self.reason = "fc1's forward GEMM was not a plain MXFP8 E4M3 TN GEMM"


def _mxfp8(t) -> bool:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage

    return isinstance(t, MXFP8TensorStorage) and t._fp8_dtype == tex.DType.kFloat8E4M3


def _plain_call(kwargs) -> bool:
    """A GEMM with a bf16 output and no bias, epilogue, accumulation or comm overlap."""
    return (
        kwargs.get("out_dtype") == torch.bfloat16
        and kwargs.get("quantization_params") is None
        and kwargs.get("bias") is None
        and kwargs.get("out") is None
        and kwargs.get("ub") is None
        and kwargs.get("extra_output") is None
        and not kwargs.get("accumulate", False)
        and not kwargs.get("gelu", False)
    )


def _gemm_scales(t, rowwise: bool) -> torch.Tensor:
    """The row- (or column-) wise E8M0 scales of MXFP8 ``t`` in the GEMM-swizzled layout.

    Compact scales (FP8-gathered weights) go through TE's own swizzle, the kernel TE's
    ``general_gemm`` runs on that operand for cuBLAS, on a throwaway storage, so ``t`` keeps
    its compact scales."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage

    scale = t._rowwise_scale_inv if rowwise else t._columnwise_scale_inv
    if t._with_gemm_swizzled_scales:
        return scale.reshape(-1)
    if rowwise:
        tmp = MXFP8TensorStorage(t._rowwise_data, scale, None, None, t._fp8_dtype, None, False)
    else:
        tmp = MXFP8TensorStorage(None, None, t._columnwise_data, scale, t._fp8_dtype, None, False)
    tex.swizzle_scales_for_gemm_(tmp)
    return (tmp._rowwise_scale_inv if rowwise else tmp._columnwise_scale_inv).reshape(-1)


def _fc1_forward(req: _Request, weight, inp, kwargs):
    """fc1's forward GEMM ``inp @ weight^T`` with the activation epilogue, or None."""
    if not (
        kwargs.get("layout", "TN") == "TN"
        and not kwargs.get("grad", False)
        and _plain_call(kwargs)
        and _mxfp8(weight)
        and _mxfp8(inp)
        and weight._rowwise_data is not None
        and inp._rowwise_data is not None
    ):
        return None
    w = weight._rowwise_data
    n, k = w.shape
    x = inp._rowwise_data.reshape(-1, k)
    m = x.shape[0]
    if not _KERNELS.supports(m, n, k):
        req.reason = f"the kernels do not tile fc1's GEMM M={m} N={n} K={k}"
        return None
    quantizer = req.quantizer.copy()
    # A torch.Tensor (MXFP8Tensor): it crosses module and autograd boundaries.
    quantizer.internal = False
    quantizer.set_usage(rowwise=True, columnwise=True)
    out_shape = list(inp._rowwise_data.shape[:-1]) + [n]
    h = torch.empty(out_shape, dtype=torch.bfloat16, device=x.device)
    act = quantizer.make_empty(out_shape, dtype=torch.bfloat16, device=x.device)
    _KERNELS.fc1_fwd(
        x,
        _gemm_scales(inp, True),
        w,
        _gemm_scales(weight, True),
        req.clamp_scale,
        bool(quantizer.optimize_for_gemm),
        h.view(m, n),
        act._rowwise_data,
        act._rowwise_scale_inv,
        act._columnwise_data,
        act._columnwise_scale_inv,
    )
    req.act = act
    return h, None, None, None


def _fc2_dgrad(weight, grad_output, kwargs):
    """fc2's dgrad GEMM ``grad_output @ weight`` with the activation-backward epilogue, or
    None."""
    if not (_mxfp8(grad_output) and grad_output._rowwise_data is not None):
        return None
    entry = _BWD.pop(grad_output._rowwise_data.data_ptr(), None)
    if entry is None:
        return None
    h, clamp_scale, quantizer = entry
    if not (_plain_call(kwargs) and _mxfp8(weight) and weight._columnwise_data is not None):
        _warn_fallback("fc2's dgrad GEMM was not a plain MXFP8 E4M3 NN GEMM")
        return None
    w = weight._columnwise_data
    k, n = w.shape
    dy = grad_output._rowwise_data.reshape(-1, k)
    m = dy.shape[0]
    if not (_KERNELS.supports(m, n, k) and h.numel() == m * n):
        _warn_fallback(f"the kernels do not tile fc2's dgrad GEMM M={m} N={n} K={k}")
        return None
    quantizer = quantizer.copy()
    # A torch.Tensor (MXFP8Tensor): it crosses module and autograd boundaries.
    quantizer.internal = False
    quantizer.set_usage(rowwise=True, columnwise=True)
    dh = quantizer.make_empty(h.shape, dtype=torch.bfloat16, device=dy.device)
    _KERNELS.fc2_dgrad(
        dy,
        _gemm_scales(grad_output, True),
        w,
        _gemm_scales(weight, False),
        h.view(m, n),
        clamp_scale,
        bool(quantizer.optimize_for_gemm),
        dh._rowwise_data,
        dh._rowwise_scale_inv,
        dh._columnwise_data,
        dh._columnwise_scale_inv,
    )
    global _ENGAGED
    if not _ENGAGED:
        _ENGAGED = True
        log_single_rank(
            logger,
            logging.WARNING,
            "mxfp8_squared_relu_gemm_epilogue: fc1 forward and fc2 dgrad GEMMs run with the "
            "activation epilogues.",
        )
    return dh, None, None, None


def _routed(te_gemm):
    def general_gemm(A, B, *args, **kwargs):
        global _FWD
        if not args:
            if _FWD is not None:
                req, _FWD = _FWD, None
                out = _fc1_forward(req, A, B, kwargs)
                if out is not None:
                    return out
            elif _BWD and kwargs.get("layout") == "NN" and kwargs.get("grad", False):
                out = _fc2_dgrad(A, B, kwargs)
                if out is not None:
                    return out
        return te_gemm(A, B, *args, **kwargs)

    general_gemm.__wrapped__ = te_gemm
    return general_gemm


def _install() -> None:
    """Load the kernels and route TE ``Linear`` / ``LayerNormLinear`` GEMMs through
    ``_routed`` (once)."""
    global _INSTALLED, _KERNELS
    if _INSTALLED:
        return
    from transformer_engine.pytorch.module import layernorm_linear, linear

    from megatron.core.transformer import cute_dsl_squared_relu_gemm

    _KERNELS = cute_dsl_squared_relu_gemm
    for module in (linear, layernorm_linear):
        module.general_gemm = _routed(module.general_gemm)
    _INSTALLED = True


class _QuantizedActivation(torch.autograd.Function):
    """``clamped_squared_relu(h)`` whose value, already MXFP8, the fc1 epilogue produced.

    Saves ``h`` as the unfused activation does. The backward passes on the MXFP8 gradient
    the fc2 dgrad epilogue produced, or computes the activation backward from a bf16 one."""

    @staticmethod
    def forward(ctx, h, clamp_scale, holder, key):
        """Return the MXFP8 activation ``holder`` received, saving ``h``."""
        ctx.save_for_backward(h)
        ctx.clamp_scale = clamp_scale
        ctx.key = key
        act = holder.act
        holder.act = None
        # fc1's GEMM ran on its 2-D operand; h may carry fc1's leading dims.
        return act if act.shape == h.shape else act.view(h.shape)

    @staticmethod
    def backward(ctx, grad):
        """Pass on an MXFP8 gradient; compute the activation backward of a bf16 one."""
        from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import (
            MXFP8TensorStorage,
        )

        _BWD.pop(ctx.key[0], None)
        if isinstance(grad, MXFP8TensorStorage):
            return grad, None, None, None
        from megatron.core.fusions.fused_weighted_squared_relu import clamped_squared_relu_back

        (h,) = ctx.saved_tensors
        return clamped_squared_relu_back(grad, h, ctx.clamp_scale), None, None, None


def _module_reason(mlp) -> Optional[str]:
    """Why this MLP's modules or GPU cannot take the kernels (cached), or None."""
    if not hasattr(mlp, "_squared_relu_gemm_epilogue_reason"):
        import transformer_engine as te

        fc1, fc2 = mlp.linear_fc1, mlp.linear_fc2
        reason = None
        if torch.cuda.get_device_capability()[0] != 10:
            reason = "the kernels need an SM100 GPU"
        elif not (
            isinstance(fc1, (te.pytorch.Linear, te.pytorch.LayerNormLinear))
            and isinstance(fc2, te.pytorch.Linear)
        ):
            reason = "linear_fc1 / linear_fc2 are not Transformer Engine Linear modules"
        mlp._squared_relu_gemm_epilogue_reason = reason
    return mlp._squared_relu_gemm_epilogue_reason


def _quantizer(linear, forward: bool):
    """The module's MXFP8 E4M3 input (forward) or grad_output (backward) quantizer, or None
    before its first quantized call."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.constants import FP8BwdTensorIdx, FP8FwdTensorIdx
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    quantizers = getattr(linear, "quantizers", {}).get("scaling_fwd" if forward else "scaling_bwd")
    index = FP8FwdTensorIdx.GEMM1_INPUT if forward else FP8BwdTensorIdx.GRAD_OUTPUT1
    if not quantizers or len(quantizers) <= index:
        return None
    q = quantizers[index]
    if not (isinstance(q, MXFP8Quantizer) and q.dtype == tex.DType.kFloat8E4M3):
        return None
    return q


def forward(mlp, hidden_states: torch.Tensor, per_token_scale: Optional[torch.Tensor]):
    """Run ``mlp``'s fc1 -> activation -> fc2 with the epilogue GEMMs, or return None to take
    the MLP's own path.

    Args:
        mlp: the ``MLP`` (or ``SharedExpertMLP``) instance; its config has
            ``mxfp8_squared_relu_gemm_epilogue`` set.
        hidden_states: fc1's input, ``[s, b, h]`` or ``[t, h]``.
        per_token_scale: the MLP's per-token scale; the fused path requires None (routed
            experts run as MLPs with a per-token scale and are not covered).

    Returns:
        fc2's ``(output, bias)``, or None when the call is not covered.
    """
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

    from megatron.core.fusions.fused_weighted_squared_relu import weighted_squared_relu_impl
    from megatron.core.utils import nvtx_range_pop, nvtx_range_push

    if per_token_scale is not None:
        # Routed experts run as MLPs with a per-token scale; the flag covers shared-expert and
        # dense MLPs only.
        return None
    reason = _module_reason(mlp)
    if reason is not None:
        _warn_fallback(reason)
        return None
    fc1, fc2 = mlp.linear_fc1, mlp.linear_fc2
    ambient = FP8GlobalStateManager.is_fp8_enabled()
    if not (fc1.will_execute_quantized(ambient) and fc2.will_execute_quantized(ambient)):
        # A BF16 MLP under a per-module precision override has nothing to fuse.
        return None
    fc2_input_quantizer = _quantizer(fc2, True)
    if fc2_input_quantizer is None:
        # fc2 creates its quantizers on its first quantized call; the next call is covered.
        return None
    _install()
    global _FWD
    clamp_scale = float(mlp.config.activation_func_tanh_clamp_scale)
    req = _Request(clamp_scale, fc2_input_quantizer)

    nvtx_range_push(suffix="linear_fc1")
    _FWD = req
    try:
        h, _ = fc1(hidden_states)
    finally:
        _FWD = None
    nvtx_range_pop(suffix="linear_fc1")

    nvtx_range_push(suffix="activation")
    key = [None]
    fused = req.act is not None
    if fused:
        act = _QuantizedActivation.apply(h, clamp_scale, req, key)
    else:
        _warn_fallback(req.reason)
        act = weighted_squared_relu_impl(h, None, clamp_scale)
    nvtx_range_pop(suffix="activation")

    nvtx_range_push(suffix="linear_fc2")
    out, out_bias = fc2(act)
    nvtx_range_pop(suffix="linear_fc2")

    if fused:
        # fc2 saved the pre-quantized input whole; its wgrad reads the column-wise half.
        act.update_usage(rowwise_usage=False)
        if out.requires_grad and act.grad_fn is not None:
            node = act.grad_fn

            def quantize_grad(grad):
                grad_quantizer = _quantizer(fc2, False)
                fc1_grad_quantizer = _quantizer(fc1, False)
                if grad_quantizer is None or fc1_grad_quantizer is None:
                    _warn_fallback("fc1 or fc2 has no MXFP8 E4M3 grad_output quantizer")
                    return None
                grad_quantizer = grad_quantizer.copy()
                grad_quantizer.internal = False
                grad_quantizer.set_usage(rowwise=True, columnwise=True)
                grad_q = grad_quantizer(grad.contiguous())
                key[0] = grad_q._rowwise_data.data_ptr()
                _BWD[key[0]] = (node.saved_tensors[0], clamp_scale, fc1_grad_quantizer)
                return grad_q

            out.register_hook(quantize_grad)
    return out, out_bias
