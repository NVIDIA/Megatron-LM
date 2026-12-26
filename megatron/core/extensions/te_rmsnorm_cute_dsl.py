# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Route Transformer Engine's RMSNorm kernels to the CuTe DSL RMSNorm kernels.

On bf16 activations TE's ``rmsnorm_{fwd,bwd}_general_kernel`` run far below the DRAM rate,
especially with an SM margin. The kernels in ``rmsnorm_cute_dsl_kernels`` compute the same terms
in the same dtypes (fp32 statistics, same eps, bf16 output, fp32 dgamma partials rounded to the
weight dtype) at close to the copy rate. ``install`` makes every TE RMSNorm call site use them
by rebinding the names those call sites resolve:

* ``transformer_engine.pytorch.ops.basic.rmsnorm``'s imported ``rmsnorm_fwd`` / ``rmsnorm_bwd``
  (the te.ops fuser and the TE ``RMSNorm`` module, including its recompute);
* ``transformer_engine_torch.rmsnorm_fwd`` / ``rmsnorm_bwd`` and their
  ``transformer_engine.pytorch.cpp_extensions`` aliases (``LayerNormLinear`` and
  ``LayerNormMLP``, through ``apply_normalization`` and their backward).

With an MXFP8 quantizer the bf16 output is quantized with ``tex.quantize``, which is what TE's
own (unfused) normalization path does for MXFP8. A call the kernels do not cover runs TE's
kernel; the first such call for each reason logs one warning. TE's fused residual-add RMSNorm
backward (``rmsnorm_bwd_add``) is not rerouted.

Enabled by ``TransformerConfig.rmsnorm_cute_dsl_kernels``; a language model installs it when it
is built. The rebinding is process-wide and stays in place.
"""

import logging
from typing import Any, List, Optional

import torch

from megatron.core import parallel_state
from megatron.core.utils import log_on_each_pipeline_stage

logger = logging.getLogger(__name__)

_FLAG = "--rmsnorm-cute-dsl-kernels"
_kernels = None
_te_rmsnorm_fwd = None
_te_rmsnorm_bwd = None
_mxfp8_quantizer = None
_tex = None
_installed = False
_engaged = False
_warned: set = set()


def _fall_back(reason: str) -> None:
    if reason not in _warned:
        _warned.add(reason)
        logger.warning("%s: a Transformer Engine RMSNorm call runs TE's kernel: %s.", _FLAG, reason)


def _log_engaged() -> None:
    """Log once per process that the kernels ran (first rank of each pipeline stage)."""
    global _engaged
    if _engaged:
        return
    _engaged = True
    msg = "%s: Transformer Engine's RMSNorm runs on the CuTe DSL kernels."
    if parallel_state.model_parallel_is_initialized():
        log_on_each_pipeline_stage(logger, logging.WARNING, msg, _FLAG)
    else:
        logger.warning(msg, _FLAG)


def _fwd_reason(x, weight, out, quantizer, otype) -> Optional[str]:
    if out is not None:
        return "the caller passes an output buffer"
    if type(x) is not torch.Tensor or not x.is_contiguous():
        return "the input is not a contiguous plain tensor"
    if otype != _tex.DType.kBFloat16:
        return "the output is not bf16"
    if quantizer is not None and not isinstance(quantizer, _mxfp8_quantizer):
        return f"the output quantizer is {type(quantizer).__name__}, not MXFP8"
    if not _kernels.supports(x, weight):
        return "the input is not bf16, or the kernels do not take its width"
    return None


def rmsnorm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: Any,
    quantizer: Any,
    otype: Any,
    sm_margin: int,
    zero_centered_gamma: bool,
) -> List[Any]:
    """Drop-in for ``transformer_engine_torch.rmsnorm_fwd``: ``[y, None, rstd]``."""
    reason = _fwd_reason(x, weight, out, quantizer, otype)
    if reason is None:
        _log_engaged()
        y, rstd = _kernels.rmsnorm_fwd(x, weight, eps, sm_margin, zero_centered_gamma)
        if quantizer is not None:
            y = _tex.quantize(y, quantizer)
        return [y, None, rstd]
    _fall_back(reason)
    return _te_rmsnorm_fwd(x, weight, eps, out, quantizer, otype, sm_margin, zero_centered_gamma)


def rmsnorm_bwd(
    dz: torch.Tensor,
    x: torch.Tensor,
    rsigma: torch.Tensor,
    gamma: torch.Tensor,
    sm_margin: int,
    zero_centered_gamma: bool,
) -> List[torch.Tensor]:
    """Drop-in for ``transformer_engine_torch.rmsnorm_bwd``: ``[dx, dgamma]``."""
    if (
        type(dz) is torch.Tensor
        and type(x) is torch.Tensor
        and dz.dtype == torch.bfloat16
        and dz.shape == x.shape
        and rsigma.dtype == torch.float32
        and rsigma.numel() * gamma.numel() == x.numel()
    ):
        dz = dz.contiguous()
        x = x.contiguous()
        if dz.data_ptr() % 16 == 0 and _kernels.supports(x, gamma):
            _log_engaged()
            dx, dgamma = _kernels.rmsnorm_bwd(
                dz, x, rsigma.contiguous(), gamma, sm_margin, zero_centered_gamma
            )
            return [dx, dgamma]
    _fall_back("the backward input is not bf16, or the kernels do not take its width")
    return _te_rmsnorm_bwd(dz, x, rsigma, gamma, sm_margin, zero_centered_gamma)


def install() -> bool:
    """Rebind Transformer Engine's RMSNorm entry points to the CuTe DSL kernels.

    Idempotent. Needs an SM100 or newer GPU; on an older one it logs one warning, rebinds
    nothing and TE's kernels keep running.

    Returns:
        Whether the kernels are installed.

    Raises:
        ImportError: Transformer Engine or ``nvidia-cutlass-dsl`` lacks what the kernels need.
    """
    global _kernels, _te_rmsnorm_fwd, _te_rmsnorm_bwd, _mxfp8_quantizer, _tex, _installed
    if _installed:
        return True
    major, minor = torch.cuda.get_device_capability()
    if major < 10:
        logger.warning(
            "%s needs an SM100 or newer GPU, found SM%d%d; Transformer Engine's RMSNorm "
            "kernels keep running.",
            _FLAG,
            major,
            minor,
        )
        return False
    try:
        import transformer_engine.pytorch.cpp_extensions as te_cpp_extensions
        import transformer_engine.pytorch.ops.basic.rmsnorm as te_ops_rmsnorm
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

        from megatron.core.extensions import rmsnorm_cute_dsl_kernels
    except ImportError as e:
        raise ImportError(f"{_FLAG} requires Transformer Engine and nvidia-cutlass-dsl: {e}") from e
    _kernels = rmsnorm_cute_dsl_kernels
    _tex = tex
    _mxfp8_quantizer = MXFP8Quantizer
    _te_rmsnorm_fwd = tex.rmsnorm_fwd
    _te_rmsnorm_bwd = tex.rmsnorm_bwd
    for module in (te_ops_rmsnorm, te_cpp_extensions, tex):
        module.rmsnorm_fwd = rmsnorm_fwd
        module.rmsnorm_bwd = rmsnorm_bwd
    _installed = True
    return True
