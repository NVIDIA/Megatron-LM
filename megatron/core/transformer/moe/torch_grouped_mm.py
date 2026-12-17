# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Native ``torch._grouped_mm`` path for BF16 ``TEGroupedMLP`` experts.

When Transformer Engine's fused grouped GEMM is unavailable (e.g. cuBLAS < 13.3 on
Blackwell SM100/SM103, or small per-expert FFN widths where TE falls back to a
per-expert loop), PyTorch's native ``torch._grouped_mm`` runs all experts in one
kernel from device-resident ``offs = cumsum(tokens_per_expert)``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import torch

# torch._grouped_mm needs 16-byte aligned strides: 8 elements in BF16.
_GROUPED_MM_ALIGNMENT_ELEMS = 8


def _get_grouped_mm_fn():
    fn = getattr(torch, "_grouped_mm", None)
    if fn is None:
        fn = getattr(torch.nn.functional, "grouped_mm", None)
    return fn


def is_torch_grouped_mm_available() -> bool:
    """Return True if this PyTorch build exposes native grouped matmul."""
    return _get_grouped_mm_fn() is not None


_NATIVE_SUPPORT_CACHE: dict[tuple[int, torch.dtype], bool] = {}


def _grouped_mm_runs_without_host_sync(device_index: int, dtype: torch.dtype) -> bool:
    """Probe whether ``torch._grouped_mm`` has a native kernel for ``dtype`` on this GPU.

    Builds without a native kernel for the GPU/dtype pair fall back to copying the
    offsets to the host and looping over experts. That fallback is detected here with
    ``torch.cuda.set_sync_debug_mode("error")`` instead of a PyTorch/CUDA/arch table.
    """
    gmm = _get_grouped_mm_fn()
    if gmm is None:
        return False
    device = torch.device("cuda", device_index)
    e, m, k, n = 2, 2 * _GROUPED_MM_ALIGNMENT_ELEMS, 2 * _GROUPED_MM_ALIGNMENT_ELEMS, 16
    x = torch.zeros(m, k, device=device, dtype=dtype)
    w = torch.zeros(e, k, n, device=device, dtype=dtype)
    dy = torch.zeros(m, n, device=device, dtype=dtype)
    offs = torch.tensor([m // 2, m], device=device, dtype=torch.int32)
    previous = torch.cuda.get_sync_debug_mode()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.cuda.set_sync_debug_mode("error")
        with torch.cuda.device(device):
            gmm(x, w, offs=offs)  # forward / dgrad layout
            gmm(dy.transpose(0, 1), x, offs=offs)  # wgrad layout
        return True
    except RuntimeError:
        return False
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.cuda.set_sync_debug_mode(previous)


def is_torch_grouped_mm_supported(x: torch.Tensor, allow_probe: bool = True) -> bool:
    """True if ``torch._grouped_mm`` runs ``x``'s dtype natively (no host sync) on its GPU.

    The result is probed once per (device, dtype) and cached. With ``allow_probe=False``
    (e.g. during CUDA graph capture) an unprobed pair reports False instead of probing.
    """
    if not x.is_cuda or x.dtype != torch.bfloat16:
        return False
    key = (x.device.index, x.dtype)
    if key not in _NATIVE_SUPPORT_CACHE:
        if not allow_probe:
            return False
        _NATIVE_SUPPORT_CACHE[key] = _grouped_mm_runs_without_host_sync(*key)
    return _NATIVE_SUPPORT_CACHE[key]


def has_grouped_mm_aligned_shapes(*weights: torch.Tensor) -> bool:
    """True if every weight dimension meets ``torch._grouped_mm``'s 16-byte stride rule."""
    return all(dim % _GROUPED_MM_ALIGNMENT_ELEMS == 0 for w in weights for dim in w.shape)


def tokens_per_expert_to_offsets(
    tokens_per_expert: torch.Tensor | Sequence[int], device: torch.device
) -> torch.Tensor:
    """Compute exclusive-end int32 expert offsets on ``device`` without a host sync."""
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
    """Grouped linear ``y_e = x_e @ w_e^T`` via one ``torch._grouped_mm`` kernel.

    Weight gradients are returned through autograd (``param.grad``) in the weight dtype,
    like TE without ``fuse_wgrad_accumulation``. Experts that receive no tokens get zero
    weight gradients.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, offs: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        """Compute every expert's ``x_e @ w_e^T`` with one grouped GEMM."""
        gmm = _get_grouped_mm_fn()
        if gmm is None:
            raise RuntimeError("torch._grouped_mm is not available in this PyTorch build")
        n_out, k_in = weights[0].shape
        ctx.k_in = k_in
        xc = x.contiguous()
        ctx.save_for_backward(xc, offs, *weights)
        if xc.shape[0] == 0:
            return xc.new_empty((0, n_out))
        w_stack = torch.stack(weights, dim=0).to(xc.dtype)  # [E, N, K]
        return gmm(xc, w_stack.transpose(-2, -1), offs=offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Compute dgrad and per-expert wgrad with one grouped GEMM each."""
        x, offs, *weights = ctx.saved_tensors
        if x.shape[0] == 0:
            dx = x.new_empty((0, ctx.k_in))
            return (dx, None, *(torch.zeros_like(w) for w in weights))

        gmm = _get_grouped_mm_fn()
        dy = grad_output.contiguous()
        w_stack = torch.stack(weights, dim=0).to(dy.dtype)  # [E, N, K]
        dx = gmm(dy, w_stack, offs=offs)
        dw_stack = gmm(dy.transpose(0, 1), x, offs=offs)  # [E, N, K]
        dws = tuple(dw.to(w.dtype) for w, dw in zip(weights, dw_stack.unbind(0)))
        return (dx, None, *dws)


def torch_grouped_linear(
    x: torch.Tensor, offsets: torch.Tensor, linear_module: torch.nn.Module, num_local_experts: int
) -> tuple[torch.Tensor, None]:
    """Run ``linear_module``'s ``weight0..weight{E-1}`` with ``torch._grouped_mm``.

    ``offsets`` are the device-resident exclusive-end expert offsets from
    :func:`tokens_per_expert_to_offsets`; build them once and reuse them for FC1 and FC2.
    """
    weights = tuple(getattr(linear_module, f"weight{i}") for i in range(num_local_experts))
    return _TorchGroupedLinearFn.apply(x, offsets, *weights), None
