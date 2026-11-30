# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Eager PyTorch xIELU with learnable positive and negative curvature."""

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
        self._mark_tp_parameters()
        self.reset_parameters()

    def _mark_tp_parameters(self) -> None:
        for parameter in self.parameters():
            parameter.sum_gradients_across_tp_domain = True

    def _apply(self, fn, recurse=True):
        # Meta materialization replaces Parameter objects and their attached attributes.
        result = super()._apply(fn, recurse=recurse)
        self._mark_tp_parameters()
        return result

    def reset_parameters(self) -> None:
        """Initialize state in its configured dtype, including after meta materialization."""
        with torch.no_grad():
            self.alpha_p.fill_(0.8).expm1_().log_()
            self.alpha_n.fill_(0.3).expm1_().log_()
            self.beta.fill_(0.5)
            self.eps.fill_(-1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply xIELU without caching checkpoint buffers as host scalars."""
        return xielu(x, self.alpha_p, self.alpha_n, self.beta, self.eps)
