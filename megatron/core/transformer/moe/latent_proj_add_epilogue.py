# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The shared-expert add of a latent MoE folded into ``fc2_latent_proj``'s GEMM (beta=1).

``MoELayer.postprocess`` computes ``fc2_latent_proj(combined) + shared_expert_output``: a GEMM
that writes a bf16 ``[T, hidden]`` tensor, then an add kernel that reads it and the shared
expert's output and writes a third tensor. With
``TransformerConfig.moe_fuse_shared_expert_add_into_latent_proj`` the GEMM takes the shared
expert's output as its C operand with ``accumulate=True`` (cuBLASLt beta=1) and writes the sum
over it in place: no add kernel, no third tensor.

The value is ``round_bf16(x @ W^T + s)`` where the unfused path computes
``round_bf16(round_bf16(x @ W^T) + s)``: one bf16 rounding instead of two. The backward is the
add's: the incoming gradient goes unchanged to both the projection's output and ``s``, so the
gradients are bitwise identical.

The GEMM is routed by rebinding ``general_gemm`` in TE's ``linear`` module. A call is taken only
while ``fc2_latent_proj`` runs under ``linear_add`` and only when it is a plain forward GEMM
(``TN``, no bias, output quantizer, output buffer, accumulation or comm overlap) whose bf16
output has the addend's shape; every other call goes to TE unchanged. A call that does not
qualify runs the unfused add, and the first such call logs one warning; the first call that
takes the epilogue logs one warning saying it engaged (rank 0). The shared expert's output is
overwritten: it must have no other reader, which holds in ``postprocess`` (no autograd node
saves it).
"""

import logging
from typing import Optional

import torch

from megatron.core._rank_utils import log_single_rank

logger = logging.getLogger(__name__)

_ADDEND = None  # the armed request, or None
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
        f"moe_fuse_shared_expert_add_into_latent_proj: {reason}; this layer adds the shared "
        "expert's output with a separate kernel (further fallbacks are not logged).",
    )


class _Request:
    """An armed forward GEMM: the addend (TE checks the output against the input's
    leading dims, so it keeps its own shape), and whether the GEMM took it."""

    def __init__(self, addend: torch.Tensor):
        self.out = addend.detach()
        self.taken = False


def _takes(req: _Request, kwargs) -> bool:
    return (
        kwargs.get("layout", "TN") == "TN"
        and not kwargs.get("grad", False)
        and kwargs.get("out_dtype") == req.out.dtype
        and kwargs.get("quantization_params") is None
        and kwargs.get("bias") is None
        and kwargs.get("out") is None
        and kwargs.get("ub") is None
        and kwargs.get("extra_output") is None
        and not kwargs.get("accumulate", False)
        and not kwargs.get("gelu", False)
    )


def _routed(te_gemm):
    def general_gemm(A, B, *args, **kwargs):
        global _ADDEND
        req = _ADDEND
        if req is not None and not args and _takes(req, kwargs):
            _ADDEND = None
            req.taken = True
            kwargs["out"] = req.out
            kwargs["accumulate"] = True
            return te_gemm(A, B, **kwargs)
        return te_gemm(A, B, *args, **kwargs)

    general_gemm.__wrapped__ = te_gemm
    return general_gemm


def _install() -> None:
    """Route TE ``Linear`` GEMMs through ``_routed`` (once)."""
    global _INSTALLED
    if _INSTALLED:
        return
    from transformer_engine.pytorch.module import linear

    linear.general_gemm = _routed(linear.general_gemm)
    _INSTALLED = True


class _AccumulatedAdd(torch.autograd.Function):
    """``total`` already holds ``proj + addend``; the backward is the add's."""

    @staticmethod
    def forward(ctx, total, addend):
        """Return ``total`` (a view, so autograd records this node)."""
        return total.view_as(total)

    @staticmethod
    def backward(ctx, grad):
        """The add's backward: the same gradient to both operands."""
        return grad, grad


def linear_add(proj: torch.nn.Module, x: torch.Tensor, addend: torch.Tensor) -> torch.Tensor:
    """``proj(x)[0] + addend`` with the add in ``proj``'s GEMM epilogue where it qualifies.

    Args:
        proj: the latent projection, a TE ``Linear`` (Megatron ``TELinear``) with no bias.
        x: the projection's input, ``[..., in_features]``.
        addend: the shared expert's output, with the projection output's shape; overwritten
            with the sum when the epilogue takes it.

    Returns:
        The sum (sharing ``addend``'s storage when the epilogue took it).
    """
    reason = _reason(proj, x, addend)
    if reason is not None:
        _warn_fallback(reason)
        return proj(x)[0] + addend
    _install()
    global _ADDEND
    req = _Request(addend)
    _ADDEND = req
    try:
        total, _ = proj(x)
    finally:
        _ADDEND = None
    if not req.taken:
        _warn_fallback("fc2_latent_proj's forward GEMM was not a plain bf16-output TN GEMM")
        return total + addend
    assert total.data_ptr() == addend.data_ptr() and total.shape == addend.shape
    global _ENGAGED
    if not _ENGAGED:
        _ENGAGED = True
        log_single_rank(
            logger,
            logging.WARNING,
            "moe_fuse_shared_expert_add_into_latent_proj: fc2_latent_proj adds the shared "
            "expert's output in its GEMM epilogue.",
        )
    return _AccumulatedAdd.apply(total, addend)


def _reason(proj: torch.nn.Module, x: torch.Tensor, addend: torch.Tensor) -> Optional[str]:
    """Why this call cannot take the epilogue, or None."""
    try:
        import transformer_engine as te
    except ImportError:
        return "Transformer Engine is not installed"
    if not (
        isinstance(proj, te.pytorch.Linear)
        and not getattr(proj, "use_bias", True)
        and not getattr(proj, "te_return_bias", False)
    ):
        return "fc2_latent_proj is not a bias-free Transformer Engine Linear"
    out_shape = tuple(x.shape[:-1]) + (proj.out_features,)
    if not (
        addend.dtype == torch.bfloat16
        and addend.is_contiguous()
        and tuple(addend.shape) == out_shape
        and addend.device == x.device
    ):
        return "the shared expert's output is not a contiguous bf16 tensor of the output's shape"
    return None
