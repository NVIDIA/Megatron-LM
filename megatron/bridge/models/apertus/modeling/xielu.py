# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Apertus xIELU state and optional fused CUDA execution."""

import importlib
import warnings
from functools import lru_cache
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig


def xielu(
    x: torch.Tensor,
    alpha_p: torch.Tensor,
    alpha_n: torch.Tensor,
    beta: torch.Tensor,
    eps: torch.Tensor,
) -> torch.Tensor:
    """Evaluate xIELU using unconstrained learned curvature parameters.

    ``alpha_p`` and ``alpha_n`` have shape ``[1]``; ``beta`` and ``eps`` are
    scalars. The negative exponential is bounded by ``eps`` before evaluation.
    All state remains in its stored dtype, including when loaded from a checkpoint.
    """
    positive = F.softplus(alpha_p) * x * x + beta * x
    negative = (torch.expm1(torch.minimum(x, eps)) - x) * (beta + F.softplus(alpha_n))
    return torch.where(x > 0, positive, negative + beta * x)


@lru_cache(maxsize=1)
def _cuda_kernel_available() -> bool:
    """Load the optional extension used by Transformers' XIELUActivation."""
    try:
        importlib.import_module("xielu.ops")
        # Check the API before selecting it; runtime kernel errors must propagate.
        torch.ops.xielu.forward_impl
        torch.ops.xielu.backward_impl
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        warnings.warn(
            f"Fused CUDA xIELU is unavailable ({exc}); Apertus will use PyTorch xIELU. "
            "Install the CUDA extension from https://github.com/rubber-duck-debug/xielu.",
            stacklevel=2,
        )
        return False
    return True


class _FusedXIELU(torch.autograd.Function):
    """Call the extension while retaining the eager clamp derivative at and above eps."""

    @staticmethod
    def forward(ctx, x, alpha_p, alpha_n, beta, eps):
        """Run the CUDA forward, retaining only inputs needed for first-order gradients."""
        ctx.save_for_backward(x, alpha_p, alpha_n)
        ctx.beta, ctx.eps = beta, eps
        return torch.ops.xielu.forward_impl(x, alpha_p, alpha_n, beta, eps, False)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        """Run CUDA backward and correct the derivative of the negative clamp."""
        x, alpha_p, alpha_n = ctx.saved_tensors
        grad_x, grad_p, grad_n = torch.ops.xielu.backward_impl(
            x, alpha_p, alpha_n, ctx.eps, ctx.beta, False, grad_output.contiguous()
        )[:3]
        # The extension differentiates exp(min(x, eps)) as exp(min(x, eps)).
        # PyTorch minimum instead has derivative 0 above eps and 1/2 at equality.
        n = F.softplus(alpha_n)
        slope = torch.where(
            x == ctx.eps, (ctx.beta + n) * x.new_tensor(ctx.eps).exp() * 0.5 - n, -n
        )
        grad_x = torch.where((x >= ctx.eps) & (x <= 0), grad_output * slope, grad_x)
        return grad_x, grad_p, grad_n, None, None


class XIELU(torch.nn.Module):
    """xIELU state replicated over tensor parallel ranks.

    Each rank evaluates a different slice of the MLP intermediate features, so
    learned scalar gradients must be summed over TP even without sequence parallelism.
    """

    def __init__(self, *, config: "TransformerConfig") -> None:
        super().__init__()
        if config.init_model_with_meta_device or torch.empty(0).is_meta:
            device = torch.device("meta")
        elif config.use_cpu_initialization:
            device = torch.device("cpu")
        else:
            device = torch.device("cuda", torch.cuda.current_device())
        options = dict(device=device, dtype=config.params_dtype)
        self.alpha_p = torch.nn.Parameter(torch.empty(1, **options))
        self.alpha_n = torch.nn.Parameter(torch.empty(1, **options))
        self.register_buffer("beta", torch.empty((), **options))
        self.register_buffer("eps", torch.empty((), **options))
        self._scalar_cache = None
        self._deterministic = config.deterministic_mode
        self._mark_tp_parameters()
        self.reset_parameters()

    def _mark_tp_parameters(self) -> None:
        for parameter in self.parameters():
            parameter.sum_gradients_across_tp_domain = True

    def _apply(self, fn, recurse=True):
        # Meta materialization replaces Parameter objects and their attached attributes.
        result = super()._apply(fn, recurse=recurse)
        self._scalar_cache = None
        self._mark_tp_parameters()
        return result

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._scalar_cache = None
        self._mark_tp_parameters()

    def reset_parameters(self) -> None:
        """Initialize state in its configured dtype, including after meta materialization."""
        self._scalar_cache = None
        with torch.no_grad():
            self.alpha_p.fill_(0.8).expm1_().log_()
            self.alpha_n.fill_(0.3).expm1_().log_()
            self.beta.fill_(0.5)
            self.eps.fill_(-1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Use CUDA for supported inputs, otherwise preserve the eager implementation.

        The extension uses atomic scalar-gradient reductions, so deterministic
        execution uses PyTorch. Compilation also uses PyTorch, as in Transformers.
        CUDA graph capture uses tensors so replay observes in-place buffer loads.
        """
        supported = (
            x.is_cuda
            and x.dtype in (torch.float32, torch.bfloat16)
            and all(
                t.dtype == x.dtype and t.device == x.device
                for t in (self.alpha_p, self.alpha_n, self.beta, self.eps)
            )
            and x.ndim > 0
            and x.shape[-1] % 8 == 0
            and 0 < x.numel() < 2**31
            and not self._deterministic
            and not torch.are_deterministic_algorithms_enabled()
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
        )
        if not supported or not _cuda_kernel_available():
            return xielu(x, self.alpha_p, self.alpha_n, self.beta, self.eps)

        # Refresh after checkpoint loads, in-place buffer updates, or device/dtype
        # changes. Steady-state forwards do not synchronize GPU buffers to the host.
        if self.beta.is_inference() or self.eps.is_inference():
            return xielu(x, self.alpha_p, self.alpha_n, self.beta, self.eps)
        key = (id(self.beta), self.beta._version, id(self.eps), self.eps._version)
        if self._scalar_cache is None or self._scalar_cache[0] != key:
            self._scalar_cache = (key, self.beta.item(), self.eps.item())
        _, beta, eps = self._scalar_cache
        shape = x.shape
        x = x.reshape(1, -1, shape[-1]).contiguous()
        return _FusedXIELU.apply(x, self.alpha_p, self.alpha_n, beta, eps).view(shape)
