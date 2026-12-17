# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Zero-sync native ``torch._grouped_mm`` fast path for BF16/FP16 TEGroupedMLP.

When Transformer Engine's fused grouped GEMM is unavailable (e.g. cuBLAS < 13.3 on
Blackwell SM100/SM103 or tiny per-expert FFN widths where TE falls back to a
per-expert loop), PyTorch's native ``torch._grouped_mm`` executes all experts in a
single kernel while consuming GPU-resident ``offs = cumsum(tokens_per_expert)``
without a blocking ``tokens_per_expert.tolist()`` host synchronization.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def _get_grouped_mm_fn():
    fn = getattr(torch, "_grouped_mm", None)
    if fn is None:
        fn = getattr(torch.nn.functional, "grouped_mm", None)
    return fn


def is_torch_grouped_mm_available() -> bool:
    """Return True if this PyTorch build exposes native grouped matmul."""
    return _get_grouped_mm_fn() is not None


def _accum_main_grad(w: torch.nn.Parameter, dw: torch.Tensor) -> torch.Tensor | None:
    """Follow Megatron DistributedOptimizer's ``main_grad`` contract when active."""
    mg = getattr(w, "main_grad", None)
    if mg is not None and getattr(w, "grad_added_to_main_grad", None) is not None:
        mg.add_(dw.to(mg.dtype))
        w.grad_added_to_main_grad = True
        return None
    return dw


def tokens_per_expert_to_offsets(
    tokens_per_expert: torch.Tensor | Sequence[int], device: torch.device
) -> torch.Tensor:
    """Compute exclusive-end int32 expert offsets on ``device`` without host sync."""
    if isinstance(tokens_per_expert, torch.Tensor):
        t = tokens_per_expert
        if t.device != device:
            t = t.to(device=device, dtype=torch.int32, non_blocking=True)
        elif t.dtype != torch.int32:
            t = t.to(dtype=torch.int32)
        return t.cumsum(0, dtype=torch.int32)
    return torch.tensor(tokens_per_expert, device=device, dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )


class _TorchGroupedLinearFn(torch.autograd.Function):
    """Exact BF16/FP16 grouped linear (``y_e = x_e @ w_e^T``) via 1-kernel ``torch._grouped_mm``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        offs: torch.Tensor,
        use_main_grad: bool,
        *weights: torch.Tensor,
    ) -> torch.Tensor:
        gmm = _get_grouped_mm_fn()
        if gmm is None:
            raise RuntimeError("torch._grouped_mm is not available in this PyTorch build")
        n_out, k_in = weights[0].shape
        m_tot = x.shape[0]
        ctx.use_main_grad = use_main_grad
        ctx.k_in = k_in
        if m_tot == 0:
            ctx.save_for_backward(x, offs, *weights)
            return x.new_empty((0, n_out))
        xc = x.contiguous()
        w_stack = torch.stack(weights, dim=0).to(xc.dtype)  # [E, N, K]
        out = gmm(xc, w_stack.transpose(-2, -1), offs=offs)
        ctx.save_for_backward(xc, offs, *weights)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved = ctx.saved_tensors
        x = saved[0]
        offs = saved[1]
        weights = saved[2:]
        if x.shape[0] == 0:
            dx = x.new_empty((0, ctx.k_in))
            dws = tuple(torch.zeros_like(w) for w in weights)
            if ctx.use_main_grad:
                dws = tuple(_accum_main_grad(w, dw) for w, dw in zip(weights, dws))
            return (dx, None, None, *dws)

        gmm = _get_grouped_mm_fn()
        dy = grad_output.contiguous()
        w_stack = torch.stack(weights, dim=0).to(dy.dtype)  # [E, N, K]
        dx = gmm(dy, w_stack, offs=offs)
        dw_stack = gmm(dy.transpose(0, 1), x, offs=offs)
        dws_list = list(dw_stack.unbind(0))
        if ctx.use_main_grad:
            out_dws = tuple(_accum_main_grad(w, dw) for w, dw in zip(weights, dws_list))
        else:
            out_dws = tuple(
                dw.to(w.dtype) if dw.dtype != w.dtype else dw for w, dw in zip(weights, dws_list)
            )
        return (dx, None, None, *out_dws)


def torch_grouped_linear(
    x: torch.Tensor,
    tokens_per_expert: torch.Tensor | Sequence[int],
    linear_module: torch.nn.Module,
    num_local_experts: int,
    use_main_grad: bool = False,
) -> tuple[torch.Tensor, None]:
    """Execute ``linear_module``'s ``weight0..weight{E-1}`` via ``torch._grouped_mm``."""
    weights = tuple(getattr(linear_module, f"weight{i}") for i in range(num_local_experts))
    offs = tokens_per_expert_to_offsets(tokens_per_expert, x.device)
    out = _TorchGroupedLinearFn.apply(x, offs, use_main_grad, *weights)
    return out, None
