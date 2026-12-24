# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fused kernels for mHC (Manifold-Constrained Hyper-Connections).

Uses Triton and cuda.tile (cuTile) kernels according to an explicit backend
policy. With the default ``auto`` policy, unavailable accelerated operations
fall back to PyTorch reference implementations. Reference implementations live
in ``megatron.core.transformer.hyper_connection`` and are also used when the
``use_fused_mhc`` config flag is False.

Four fused operations:
  - sinkhorn:            Sinkhorn-Knopp projection to doubly stochastic matrix
  - h_aggregate:         weighted n-stream -> 1-stream aggregation
  - h_post_bda:          fused H_res.T @ residual + H_post * (x + bias)
  - proj_rms_compute_h:  fused projection + RMS normalization + compute_h

Determinism:
  The native, Triton, and cuTile backends are currently tagged ``unknown``.
  Numerical and gradient parity are covered, but bit-exact repeatability has
  not been certified. cuTile uses fixed launch configurations in deterministic mode.
"""

import logging
import math
import os
import shutil
import subprocess
import warnings
from typing import Literal, Optional, Tuple

import torch
from torch import Tensor

from megatron.core._rank_utils import log_single_rank, safe_get_rank
from megatron.core.tuning.policy import use_deterministic_mode

logger = logging.getLogger(__name__)
LOG2E = math.log2(math.e)


def _cutile_autotune_enabled(deterministic: bool) -> bool:
    """Use timed configurations only when both the model and runtime permit them."""
    return _CUTILE_EXPERIMENTAL_AVAILABLE and not (deterministic or use_deterministic_mode())


def _env_flag(name: str) -> bool:
    return os.getenv(name, "0").lower() in ("1", "true", "yes", "on")


def _forced_backend() -> Tuple[str, Optional[Exception]]:
    value = os.getenv("MHC_FORCE_BACKEND", "auto").strip().lower()
    value = value.replace("-", "_").replace("+", "_")
    aliases = {
        "auto": "auto",
        "mixed": "auto",
        "default": "auto",
        "native": "native",
        "torch": "native",
        "pytorch": "native",
        "none": "native",
        "triton": "triton",
        "triton_native": "triton",
        "cutile": "cutile",
        "cu_tile": "cutile",
        "cuda_tile": "cutile",
    }
    if value not in aliases:
        valid = ", ".join(sorted(aliases))
        return "auto", ValueError(
            f"Unsupported MHC_FORCE_BACKEND={value!r}; expected one of: {valid}"
        )
    return aliases[value], None


#: Bit-exact determinism status for each concrete mHC backend. This uses the
#: same three-value vocabulary proposed for operation-backend metadata while
#: the ops registry is unavailable. ``auto`` is a
#: per-operation selection policy, not a backend of its own.
MHC_BACKEND_DETERMINISM: dict[str, str] = {
    "native": "unknown",
    "triton": "unknown",
    "cutile": "unknown",
}

MHCBackend = Literal["auto", "native", "triton", "cutile"]
_VALID_MHC_BACKENDS = ("auto", "native", "triton", "cutile")


# ---------------------------------------------------------------------------
# Check cuTile availability
# ---------------------------------------------------------------------------
_CUTILE_AVAILABLE = False
_CUTILE_EXPERIMENTAL_AVAILABLE = False
_CUTILE_DEVICE_SUPPORT_CACHE: Optional[bool] = None
_CUTILE_DEVICE_SUPPORT_ERROR: Optional[str] = None
try:
    import cuda.tile as ct

    _CUTILE_AVAILABLE = True
    try:
        import cuda.tile_experimental as ct_experimental

        _CUTILE_EXPERIMENTAL_AVAILABLE = True
    except ImportError:
        pass
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Check Triton availability
# ---------------------------------------------------------------------------
_TRITON_AVAILABLE = False
try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    pass


_MHC_FORCED_BACKEND, _MHC_BACKEND_VALIDATION_ERROR = _forced_backend()


def _record_mhc_backend_validation_error(error: Exception) -> None:
    global _MHC_BACKEND_VALIDATION_ERROR
    if _MHC_BACKEND_VALIDATION_ERROR is None:
        _MHC_BACKEND_VALIDATION_ERROR = error


def _raise_mhc_backend_validation_error() -> None:
    if _MHC_BACKEND_VALIDATION_ERROR is not None:
        raise _MHC_BACKEND_VALIDATION_ERROR
    if _MHC_FORCED_BACKEND == "cutile" and not is_cutile_available():
        raise RuntimeError(
            "MHC_FORCE_BACKEND=cutile was requested, but cuTile does not support "
            f"the current device: {_CUTILE_DEVICE_SUPPORT_ERROR}"
        )


if _MHC_FORCED_BACKEND == "native":
    _TRITON_AVAILABLE = False
    _CUTILE_AVAILABLE = False
    _CUTILE_EXPERIMENTAL_AVAILABLE = False
elif _MHC_FORCED_BACKEND == "triton":
    if not _TRITON_AVAILABLE:
        _record_mhc_backend_validation_error(
            RuntimeError("MHC_FORCE_BACKEND=triton was requested, but Triton is not available")
        )
    _CUTILE_AVAILABLE = False
    _CUTILE_EXPERIMENTAL_AVAILABLE = False
elif _MHC_FORCED_BACKEND == "cutile":
    if not _CUTILE_AVAILABLE:
        _record_mhc_backend_validation_error(
            RuntimeError("MHC_FORCE_BACKEND=cutile was requested, but cuTile is not available")
        )
    _TRITON_AVAILABLE = False

if _env_flag("MHC_DISABLE_TRITON"):
    if _MHC_FORCED_BACKEND == "triton":
        _record_mhc_backend_validation_error(
            ValueError("MHC_FORCE_BACKEND=triton conflicts with MHC_DISABLE_TRITON=1")
        )
    _TRITON_AVAILABLE = False

if _env_flag("MHC_DISABLE_CUTILE"):
    if _MHC_FORCED_BACKEND == "cutile":
        _record_mhc_backend_validation_error(
            ValueError("MHC_FORCE_BACKEND=cutile conflicts with MHC_DISABLE_CUTILE=1")
        )
    _CUTILE_AVAILABLE = False
    _CUTILE_EXPERIMENTAL_AVAILABLE = False


def is_cutile_available() -> bool:
    """Return True if cuTile fused kernels are enabled."""
    return _CUTILE_AVAILABLE and _cutile_supports_current_device()


def _get_tileiras_path() -> Optional[str]:
    """Return the tileiras compiler path if it can be found."""
    tileiras = shutil.which("tileiras")
    if tileiras is not None:
        return tileiras

    cuda_home = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH") or "/usr/local/cuda"
    candidate = os.path.join(cuda_home, "bin", "tileiras")
    if os.path.exists(candidate):
        return candidate
    return None


def _cutile_supports_current_device() -> bool:
    """Return whether cuTile can compile for the current CUDA device."""
    global _CUTILE_DEVICE_SUPPORT_CACHE, _CUTILE_DEVICE_SUPPORT_ERROR

    if not _CUTILE_AVAILABLE:
        return False
    if _CUTILE_DEVICE_SUPPORT_CACHE is not None:
        return _CUTILE_DEVICE_SUPPORT_CACHE

    if not torch.cuda.is_available():
        _CUTILE_DEVICE_SUPPORT_ERROR = "CUDA is not available"
        _CUTILE_DEVICE_SUPPORT_CACHE = False
        return False

    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    tileiras = _get_tileiras_path()
    if tileiras is None:
        _CUTILE_DEVICE_SUPPORT_ERROR = "tileiras compiler was not found"
        _CUTILE_DEVICE_SUPPORT_CACHE = False
        return False

    try:
        result = subprocess.run(
            [tileiras, "--gpu-name", arch], capture_output=True, check=False, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError) as exc:
        _CUTILE_DEVICE_SUPPORT_ERROR = str(exc)
        _CUTILE_DEVICE_SUPPORT_CACHE = False
        return False

    output = f"{result.stdout}\n{result.stderr}"
    if "Cannot find option named" in output and arch in output:
        _CUTILE_DEVICE_SUPPORT_ERROR = output.strip().splitlines()[0]
        _CUTILE_DEVICE_SUPPORT_CACHE = False
        return False

    _CUTILE_DEVICE_SUPPORT_CACHE = True
    return True


def is_triton_available() -> bool:
    """Return True if Triton is enabled for supported mHC kernels."""
    return _TRITON_AVAILABLE


def _validate_mhc_backend(backend: MHCBackend) -> None:
    """Validate an explicit mHC backend policy before dispatch."""
    _raise_mhc_backend_validation_error()
    if backend not in _VALID_MHC_BACKENDS:
        raise ValueError(
            f"Unknown mHC fused backend {backend!r}; expected one of {_VALID_MHC_BACKENDS}."
        )
    if backend == "triton" and not is_triton_available():
        raise RuntimeError("mHC fused backend 'triton' was requested, but Triton is unavailable.")
    if backend == "cutile" and not is_cutile_available():
        detail = _CUTILE_DEVICE_SUPPORT_ERROR or "cuTile is unavailable"
        raise RuntimeError(
            "mHC fused backend 'cutile' was requested, but cuTile does not support "
            f"the current environment: {detail}."
        )


def _backend_uses_triton(backend: MHCBackend) -> bool:
    return backend in ("auto", "triton") and is_triton_available()


def _backend_uses_cutile(backend: MHCBackend) -> bool:
    return backend in ("auto", "cutile") and is_cutile_available()


def mhc_grad_sink_enabled() -> bool:
    """Whether fused mHC consumers may accumulate the residual-stream dX in place.

    See ``MHCStreamGradSink`` in ``megatron.core.transformer.hyper_connection``.
    ``MHC_DISABLE_GRAD_SINK=1`` restores the separate per-consumer gradients
    and the 3-way sum in ``BroadcastTensorFused.backward``.
    """
    return not _env_flag("MHC_DISABLE_GRAD_SINK")


def _check_accumulation_target(
    target: Tensor, shape: Tuple[int, ...], dtype: torch.dtype
) -> Tensor:
    """Validate a caller-owned gradient buffer and view it as ``shape``."""
    if target.dtype != dtype or target.numel() != math.prod(shape) or not target.is_contiguous():
        raise ValueError(
            f"mHC accumulation target {tuple(target.shape)}/{target.dtype} does not match "
            f"{tuple(shape)}/{dtype} or is not contiguous"
        )
    return target.view(shape)


def _claim_grad_sink(grad_sink, grad_like: Tensor, needs_grad: bool):
    """Decide how a sink-aware backward produces the gradient shaped like ``grad_like``.

    Returns ``(use_sink, target)``: ``use_sink`` is False when the producer must
    return its gradient through autograd as usual; otherwise ``target`` is the
    shared buffer to accumulate into, or None when this producer writes first.
    """
    if grad_sink is None or not needs_grad or not grad_sink.accepts(grad_like):
        return False, None
    return True, grad_sink.claim(grad_like.shape)


# ============================================================================
# Triton implementations (only defined when triton is available)
# ============================================================================

if _TRITON_AVAILABLE:
    TLOG2E = tl.constexpr(LOG2E)

    # ============================================================================
    # Sinkhorn-Knopp
    # ============================================================================

    @triton.autotune(
        configs=[triton.Config({}, num_warps=nw) for nw in (1, 2, 4, 8)], key=["HC", "NUM_ITERS"]
    )
    @triton.jit
    def _triton_sinkhorn_fwd_kernel(
        inp_ptr, out_ptr, M_init_ptr, N_batch, eps, HC: tl.constexpr, NUM_ITERS: tl.constexpr
    ):
        """Grid: (N_batch,). Each program handles one [HC, HC] matrix."""
        pid = tl.program_id(0)
        if pid >= N_batch:
            return

        base = pid * HC * HC
        offs_r = tl.arange(0, HC)
        offs_c = tl.arange(0, HC)
        mat_ptrs = base + offs_r[:, None] * HC + offs_c[None, :]

        logits = tl.load(inp_ptr + mat_ptrs).to(tl.float32)
        row_max = tl.max(logits, axis=1)
        # Subtract row_max before exp to keep the exponent numerically stable.
        M = tl.exp2((logits - row_max[:, None]) * TLOG2E)
        tl.store(M_init_ptr + mat_ptrs, M.to(M_init_ptr.dtype.element_ty))

        row_sum = tl.sum(M, axis=1)
        M = M / row_sum[:, None] + eps
        col_sum = tl.sum(M, axis=0)
        M = M / (col_sum[None, :] + eps)
        for _ in range(NUM_ITERS - 1):
            row_sum = tl.sum(M, axis=1)
            M = M / (row_sum[:, None] + eps)
            col_sum = tl.sum(M, axis=0)
            M = M / (col_sum[None, :] + eps)

        tl.store(out_ptr + mat_ptrs, M.to(out_ptr.dtype.element_ty))

    @triton.autotune(
        configs=[triton.Config({}, num_warps=nw) for nw in (1, 2, 4, 8)], key=["HC", "NUM_ITERS"]
    )
    @triton.jit
    def _triton_sinkhorn_bwd_kernel(
        grad_out_ptr,
        M_init_ptr,
        grad_inp_ptr,
        ws_M_ptr,
        ws_rs_ptr,
        ws_cs_ptr,
        N_batch,
        eps,
        HC: tl.constexpr,
        NUM_ITERS: tl.constexpr,
    ):
        """Grid: (N_batch,). Each program handles one [HC, HC] backward."""
        pid = tl.program_id(0)
        if pid >= N_batch:
            return

        base = pid * HC * HC
        M_ws_base = pid * 2 * NUM_ITERS * HC * HC
        v_ws_base = pid * NUM_ITERS
        offs_r = tl.arange(0, HC)
        offs_c = tl.arange(0, HC)
        mat_ptrs = base + offs_r[:, None] * HC + offs_c[None, :]

        M = tl.load(M_init_ptr + mat_ptrs).to(tl.float32)
        for t in range(NUM_ITERS):
            ws_off = M_ws_base + (2 * t) * HC * HC
            tl.store(ws_M_ptr + ws_off + offs_r[:, None] * HC + offs_c[None, :], M)

            row_sum = tl.sum(M, axis=1)
            tl.store(ws_rs_ptr + (v_ws_base + t) * HC + offs_r, row_sum)
            if t == 0:
                M = M / row_sum[:, None] + eps
            else:
                M = M / (row_sum[:, None] + eps)

            ws_off = M_ws_base + (2 * t + 1) * HC * HC
            tl.store(ws_M_ptr + ws_off + offs_r[:, None] * HC + offs_c[None, :], M)

            col_sum = tl.sum(M, axis=0)
            tl.store(ws_cs_ptr + (v_ws_base + t) * HC + offs_c, col_sum)
            M = M / (col_sum[None, :] + eps)

        # The reverse pass can read scratch written by another warp after layout
        # conversion. Publish all matrix and normalization stores before those reads.
        tl.debug_barrier()

        # M is the final forward output. It is the right value for the first VJP
        # through the last column-normalization step.
        grad = tl.load(grad_out_ptr + mat_ptrs).to(tl.float32)
        for t_rev in range(NUM_ITERS):
            t = NUM_ITERS - 1 - t_rev

            col_s = tl.load(ws_cs_ptr + (v_ws_base + t) * HC + offs_c).to(tl.float32)
            grad = grad / (col_s[None, :] + eps)
            col_corr = tl.sum(grad * M, axis=0)
            grad = grad - col_corr[None, :]
            M = tl.load(
                ws_M_ptr
                + M_ws_base
                + (2 * t + 1) * HC * HC
                + offs_r[:, None] * HC
                + offs_c[None, :]
            ).to(tl.float32)

            row_s = tl.load(ws_rs_ptr + (v_ws_base + t) * HC + offs_r).to(tl.float32)
            if t == 0:
                grad = grad / row_s[:, None]
                row_corr = tl.sum(grad * (M - eps), axis=1)
            else:
                grad = grad / (row_s[:, None] + eps)
                row_corr = tl.sum(grad * M, axis=1)
            grad = grad - row_corr[:, None]
            M = tl.load(
                ws_M_ptr + M_ws_base + (2 * t) * HC * HC + offs_r[:, None] * HC + offs_c[None, :]
            ).to(tl.float32)

        M_init = tl.load(M_init_ptr + mat_ptrs).to(tl.float32)
        grad = grad * M_init
        tl.store(grad_inp_ptr + mat_ptrs, grad.to(grad_inp_ptr.dtype.element_ty))

    def _triton_sinkhorn_fwd(
        input_logits: Tensor,
        num_iterations: int,
        eps: float = 1e-6,
        out_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[Tensor, Tensor]:
        original_shape = input_logits.shape
        hc = original_shape[-1]
        N_batch = input_logits.numel() // (hc * hc)
        dev = input_logits.device
        # The kernel iterates in fp32 and rounds once on the store, so emitting
        # ``out_dtype`` directly is bit-identical to ``out.to(out_dtype)``.
        out_dtype = input_logits.dtype if out_dtype is None else out_dtype
        out = torch.empty(N_batch, hc, hc, dtype=out_dtype, device=dev)
        M_init = torch.empty(N_batch, hc, hc, dtype=input_logits.dtype, device=dev)
        inp = input_logits.contiguous().view(N_batch, hc, hc)
        _triton_sinkhorn_fwd_kernel[(N_batch,)](inp, out, M_init, N_batch, eps, hc, num_iterations)
        return out.view(original_shape), M_init.view(original_shape)

    def _triton_sinkhorn_bwd(
        grad_output: Tensor, M_init: Tensor, num_iterations: int, eps: float = 1e-6
    ) -> Tensor:
        original_shape = grad_output.shape
        hc = original_shape[-1]
        N_batch = grad_output.numel() // (hc * hc)
        dev = grad_output.device
        # The input gradient follows the logits (M_init) dtype, not the output
        # dtype: the forward may emit a lower-precision output.
        grad_input = torch.empty(N_batch, hc, hc, dtype=M_init.dtype, device=dev)
        go = grad_output.contiguous().view(N_batch, hc, hc)
        mi = M_init.contiguous().view(N_batch, hc, hc)
        ws_M = torch.empty(N_batch * 2 * num_iterations * hc * hc, dtype=torch.float32, device=dev)
        ws_rs = torch.empty(N_batch * num_iterations * hc, dtype=torch.float32, device=dev)
        ws_cs = torch.empty(N_batch * num_iterations * hc, dtype=torch.float32, device=dev)
        _triton_sinkhorn_bwd_kernel[(N_batch,)](
            go, mi, grad_input, ws_M, ws_rs, ws_cs, N_batch, eps, hc, num_iterations
        )
        return grad_input.view(original_shape)

    class TritonFusedSinkhorn(torch.autograd.Function):
        """Autograd wrapper for Triton fused Sinkhorn."""

        @staticmethod
        def forward(
            ctx,
            input_logits: Tensor,
            num_iterations: int,
            eps: float = 1e-6,
            out_dtype: Optional[torch.dtype] = None,
        ):
            """Run Triton Sinkhorn forward and save initial matrix for backward."""
            out, M_init = _triton_sinkhorn_fwd(input_logits, num_iterations, eps, out_dtype)
            ctx.save_for_backward(M_init)
            ctx.num_iterations = num_iterations
            ctx.eps = eps
            return out

        @staticmethod
        def backward(ctx, grad_output: Tensor):
            """Run Triton Sinkhorn backward."""
            (M_init,) = ctx.saved_tensors
            grad_input = _triton_sinkhorn_bwd(grad_output, M_init, ctx.num_iterations, ctx.eps)
            return grad_input, None, None, None

    def triton_fused_sinkhorn(
        input_logits: Tensor,
        num_iterations: int,
        eps: float = 1e-6,
        out_dtype: Optional[torch.dtype] = None,
    ) -> Tensor:
        """Apply Triton fused Sinkhorn with autograd support.

        ``out_dtype`` (default: the input dtype) only changes the dtype of the
        returned matrix; the iterations run in fp32 and the input gradient keeps
        the input dtype.
        """
        return TritonFusedSinkhorn.apply(input_logits, num_iterations, eps, out_dtype)

    # ============================================================================
    # H_aggregate forward
    # ============================================================================

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_C": bc, "BLOCK_S": bs}, num_warps=nw)
            for bc in (64, 128, 256, 512)
            for bs in (1, 2, 4, 8)
            for nw in (2, 4, 8)
        ],
        key=["C", "N"],
    )
    @triton.jit
    def _triton_h_agg_fwd_kernel(
        x_ptr,
        h_ptr,
        out_ptr,
        sb,
        C: tl.constexpr,
        N: tl.constexpr,
        stride_x_s,
        stride_x_n,
        stride_x_c,
        BLOCK_C: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """out[s, c] = sum_i x[s, i, c] * h[s, i]."""
        pid_s = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_s = offs_s < sb
        mask_c = offs_c < C
        mask_2d = mask_s[:, None] & mask_c[None, :]

        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        for i in tl.static_range(N):
            x_i = tl.load(
                x_ptr + offs_s[:, None] * stride_x_s + i * stride_x_n + offs_c[None, :],
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)
            h_i = tl.load(h_ptr + offs_s * N + i, mask=mask_s, other=0.0).to(tl.float32)
            acc += h_i[:, None] * x_i
        tl.store(
            out_ptr + offs_s[:, None] * C + offs_c[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_2d,
        )

    def _triton_h_aggregate_fwd(x: Tensor, h_pre: Tensor, out: Optional[Tensor] = None) -> Tensor:
        s, b, n, C = x.shape
        sb = s * b
        if out is None:
            out = torch.empty(s, b, C, dtype=x.dtype, device=x.device)
        elif (
            out.shape != (s, b, C)
            or out.dtype != x.dtype
            or out.device != x.device
            or not out.is_contiguous()
        ):
            # Contiguity matters here too: out.view() below would either raise a
            # bare RuntimeError or, for a view-able but non-row-major stride,
            # write to the wrong addresses. Matches the Function wrappers so a
            # future caller that bypasses them fails the same way.
            raise ValueError("Invalid caller-owned Triton H-aggregate output")
        out_flat = out.view(sb, C)
        x_flat = x.contiguous().view(sb, n, C)
        h_flat = h_pre.contiguous().view(sb, n)

        grid = lambda META: (triton.cdiv(sb, META["BLOCK_S"]), triton.cdiv(C, META["BLOCK_C"]))
        _triton_h_agg_fwd_kernel[grid](
            x_flat, h_flat, out_flat, sb, C, n, x_flat.stride(0), x_flat.stride(1), x_flat.stride(2)
        )
        return out

    # ============================================================================
    # H_post BDA
    # ============================================================================

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_C": bc, "BLOCK_S": bs}, num_warps=nw)
            for bc in (64, 128, 256, 512)
            for bs in (1, 2, 4, 8)
            for nw in (2, 4, 8)
        ],
        key=["C", "N"],
    )
    @triton.jit
    def _triton_hpb_fwd_kernel(
        hr_ptr,
        orig_ptr,
        hp_ptr,
        x_ptr,
        bias_ptr,
        out_ptr,
        sb,
        C: tl.constexpr,
        N: tl.constexpr,
        stride_hr_s,
        stride_hr_i,
        stride_hr_j,
        stride_orig_s,
        stride_orig_n,
        stride_orig_c,
        stride_out_s,
        stride_out_n,
        stride_out_c,
        HAS_BIAS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """out = hr.T @ orig + hp * (x + bias)."""
        pid_s = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_s = offs_s < sb
        mask_c = offs_c < C
        mask_2d = mask_s[:, None] & mask_c[None, :]

        x_tile = tl.load(x_ptr + offs_s[:, None] * C + offs_c[None, :], mask=mask_2d, other=0.0).to(
            tl.float32
        )
        if HAS_BIAS:
            bias_tile = tl.load(bias_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            x_tile += bias_tile[None, :]

        for i in tl.static_range(N):
            hp_i = tl.load(hp_ptr + offs_s * N + i, mask=mask_s, other=0.0).to(tl.float32)
            out_i = hp_i[:, None] * x_tile

            for j in tl.static_range(N):
                hr_ji = tl.load(
                    hr_ptr + offs_s * stride_hr_s + j * stride_hr_i + i * stride_hr_j,
                    mask=mask_s,
                    other=0.0,
                ).to(tl.float32)
                orig_j = tl.load(
                    orig_ptr
                    + offs_s[:, None] * stride_orig_s
                    + j * stride_orig_n
                    + offs_c[None, :],
                    mask=mask_2d,
                    other=0.0,
                ).to(tl.float32)
                out_i += hr_ji[:, None] * orig_j

            tl.store(
                out_ptr + offs_s[:, None] * stride_out_s + i * stride_out_n + offs_c[None, :],
                out_i.to(out_ptr.dtype.element_ty),
                mask=mask_2d,
            )

    def _triton_h_post_bda_fwd(
        h_res: Tensor, original_residual: Tensor, h_post: Tensor, x: Tensor, bias: Optional[Tensor]
    ) -> Tensor:
        s, b, n, C = original_residual.shape
        sb = s * b
        dev = h_res.device
        out = torch.empty(sb, n, C, dtype=h_res.dtype, device=dev)
        hr_flat = h_res.contiguous().view(sb, n, n)
        orig_flat = original_residual.contiguous().view(sb, n, C)
        hp_flat = h_post.contiguous().view(sb, n)
        x_flat = x.contiguous().view(sb, C)

        grid = lambda META: (triton.cdiv(sb, META["BLOCK_S"]), triton.cdiv(C, META["BLOCK_C"]))
        _triton_hpb_fwd_kernel[grid](
            hr_flat,
            orig_flat,
            hp_flat,
            x_flat,
            bias if bias is not None else x_flat,
            out,
            sb,
            C,
            n,
            hr_flat.stride(0),
            hr_flat.stride(1),
            hr_flat.stride(2),
            orig_flat.stride(0),
            orig_flat.stride(1),
            orig_flat.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            HAS_BIAS=(bias is not None),
        )
        return out.view(s, b, n, C)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_C": bc, "BLOCK_S": bs}, num_warps=nw)
            for bc in (64, 128, 256, 512)
            for bs in (1, 2, 4, 8)
            for nw in (2, 4, 8)
        ],
        key=["C", "N"],
        # With ACCUMULATE the kernel reads g_orig back; every benchmarked config
        # must start from the caller's values, not from the previous trial.
        restore_value=["g_orig_ptr"],
    )
    @triton.jit
    def _triton_hpb_bwd_g_x_orig_kernel(
        go_ptr,
        hr_ptr,
        hp_ptr,
        g_orig_ptr,
        g_x_ptr,
        sb,
        C: tl.constexpr,
        N: tl.constexpr,
        stride_go_s,
        stride_go_n,
        stride_go_c,
        stride_hr_s,
        stride_hr_i,
        stride_hr_j,
        stride_orig_s,
        stride_orig_n,
        stride_orig_c,
        ACCUMULATE: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """g_x = hp @ go, g_orig = hr @ go (``g_orig += hr @ go`` with ACCUMULATE)."""
        pid_s = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_s = offs_s < sb
        mask_c = offs_c < C
        mask_2d = mask_s[:, None] & mask_c[None, :]

        g_x_acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        for j in tl.static_range(N):
            go_j = tl.load(
                go_ptr + offs_s[:, None] * stride_go_s + j * stride_go_n + offs_c[None, :],
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)
            hp_j = tl.load(hp_ptr + offs_s * N + j, mask=mask_s, other=0.0).to(tl.float32)
            g_x_acc += hp_j[:, None] * go_j
        tl.store(
            g_x_ptr + offs_s[:, None] * C + offs_c[None, :],
            g_x_acc.to(g_x_ptr.dtype.element_ty),
            mask=mask_2d,
        )

        for i in tl.static_range(N):
            g_orig_i = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            for j in tl.static_range(N):
                go_j = tl.load(
                    go_ptr + offs_s[:, None] * stride_go_s + j * stride_go_n + offs_c[None, :],
                    mask=mask_2d,
                    other=0.0,
                ).to(tl.float32)
                hr_ij = tl.load(
                    hr_ptr + offs_s * stride_hr_s + i * stride_hr_i + j * stride_hr_j,
                    mask=mask_s,
                    other=0.0,
                ).to(tl.float32)
                g_orig_i += hr_ij[:, None] * go_j
            g_orig_ptrs = (
                g_orig_ptr + offs_s[:, None] * stride_orig_s + i * stride_orig_n + offs_c[None, :]
            )
            if ACCUMULATE:
                g_orig_i += tl.load(g_orig_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
            tl.store(g_orig_ptrs, g_orig_i.to(g_orig_ptr.dtype.element_ty), mask=mask_2d)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_C": bc, "BLOCK_S": bs}, num_warps=nw)
            for bc in (64, 128, 256, 512)
            for bs in (1, 2, 4, 8)
            for nw in (2, 4, 8)
        ],
        key=["C", "N"],
    )
    @triton.jit
    def _triton_hpb_bwd_g_hp_hr_kernel(
        go_ptr,
        orig_ptr,
        x_ptr,
        bias_ptr,
        g_hr_ptr,
        g_hp_ptr,
        sb,
        C: tl.constexpr,
        N: tl.constexpr,
        stride_go_s,
        stride_go_n,
        stride_go_c,
        stride_orig_s,
        stride_orig_n,
        stride_orig_c,
        stride_hr_s,
        stride_hr_i,
        stride_hr_j,
        HAS_BIAS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """g_hp = sum_c go*(x+bias), g_hr = orig @ go.T."""
        pid_s = tl.program_id(0)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < sb

        g_hp_acc = tl.zeros((BLOCK_S, N), dtype=tl.float32)
        g_hr_acc = tl.zeros((BLOCK_S, N * N), dtype=tl.float32)

        for c_start in range(0, C, BLOCK_C):
            offs_c = c_start + tl.arange(0, BLOCK_C)
            mask_c = offs_c < C
            mask_2d = mask_s[:, None] & mask_c[None, :]

            x_tile = tl.load(
                x_ptr + offs_s[:, None] * C + offs_c[None, :], mask=mask_2d, other=0.0
            ).to(tl.float32)
            if HAS_BIAS:
                bias_tile = tl.load(bias_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
                x_tile += bias_tile[None, :]

            for i in tl.static_range(N):
                go_i = tl.load(
                    go_ptr + offs_s[:, None] * stride_go_s + i * stride_go_n + offs_c[None, :],
                    mask=mask_2d,
                    other=0.0,
                ).to(tl.float32)
                dot_hp = tl.sum(go_i * x_tile, axis=1)
                g_hp_acc += tl.where(
                    tl.arange(0, N)[None, :] == i,
                    dot_hp[:, None],
                    tl.zeros((BLOCK_S, N), dtype=tl.float32),
                )
                for j in tl.static_range(N):
                    orig_j = tl.load(
                        orig_ptr
                        + offs_s[:, None] * stride_orig_s
                        + j * stride_orig_n
                        + offs_c[None, :],
                        mask=mask_2d,
                        other=0.0,
                    ).to(tl.float32)
                    dot_hr = tl.sum(go_i * orig_j, axis=1)
                    g_hr_acc += tl.where(
                        tl.arange(0, N * N)[None, :] == j * N + i,
                        dot_hr[:, None],
                        tl.zeros((BLOCK_S, N * N), dtype=tl.float32),
                    )

        offs_n = tl.arange(0, N)
        tl.store(
            g_hp_ptr + offs_s[:, None] * N + offs_n[None, :],
            g_hp_acc.to(g_hp_ptr.dtype.element_ty),
            mask=mask_s[:, None],
        )

        # N is expected to stay small for mHC, so this simple extraction is acceptable.
        nn_offs = tl.arange(0, N * N)
        for i in tl.static_range(N):
            for j in tl.static_range(N):
                col_mask = (nn_offs == (i * N + j)).to(tl.float32)
                val = tl.sum(g_hr_acc * col_mask[None, :], axis=1)
                tl.store(
                    g_hr_ptr + offs_s * stride_hr_s + i * stride_hr_i + j * stride_hr_j,
                    val.to(g_hr_ptr.dtype.element_ty),
                    mask=mask_s,
                )

    def _triton_h_post_bda_bwd(
        grad_output: Tensor,
        h_res: Tensor,
        original_residual: Tensor,
        h_post: Tensor,
        x: Tensor,
        bias: Optional[Tensor],
        g_res_out: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
        """Backward of h_post_bda.

        When ``g_res_out`` is given, the residual gradient is accumulated into it
        in place (fp32 add, one rounding) and it is returned as ``g_res``.
        """
        s, b, n, C = original_residual.shape
        sb = s * b
        dev = h_res.device

        g_hr = torch.empty(sb, n, n, dtype=h_res.dtype, device=dev)
        accumulate = g_res_out is not None
        if accumulate:
            g_res = _check_accumulation_target(g_res_out, (sb, n, C), original_residual.dtype)
        else:
            g_res = torch.empty(sb, n, C, dtype=original_residual.dtype, device=dev)
        g_hp = torch.empty(sb, n, dtype=h_post.dtype, device=dev)
        g_x = torch.empty(sb, C, dtype=x.dtype, device=dev)

        go_flat = grad_output.contiguous().view(sb, n, C)
        hr_flat = h_res.contiguous().view(sb, n, n)
        orig_flat = original_residual.contiguous().view(sb, n, C)
        hp_flat = h_post.contiguous().view(sb, n)
        x_flat = x.contiguous().view(sb, C)

        grid_a = lambda META: (triton.cdiv(sb, META["BLOCK_S"]), triton.cdiv(C, META["BLOCK_C"]))
        _triton_hpb_bwd_g_x_orig_kernel[grid_a](
            go_flat,
            hr_flat,
            hp_flat,
            g_res,
            g_x,
            sb,
            C,
            n,
            go_flat.stride(0),
            go_flat.stride(1),
            go_flat.stride(2),
            hr_flat.stride(0),
            hr_flat.stride(1),
            hr_flat.stride(2),
            g_res.stride(0),
            g_res.stride(1),
            g_res.stride(2),
            ACCUMULATE=accumulate,
        )

        grid_b = lambda META: (triton.cdiv(sb, META["BLOCK_S"]),)
        _triton_hpb_bwd_g_hp_hr_kernel[grid_b](
            go_flat,
            orig_flat,
            x_flat,
            bias if bias is not None else x_flat,
            g_hr,
            g_hp,
            sb,
            C,
            n,
            go_flat.stride(0),
            go_flat.stride(1),
            go_flat.stride(2),
            orig_flat.stride(0),
            orig_flat.stride(1),
            orig_flat.stride(2),
            g_hr.stride(0),
            g_hr.stride(1),
            g_hr.stride(2),
            HAS_BIAS=(bias is not None),
        )

        g_bias = g_x.sum(dim=0).to(dtype=bias.dtype) if bias is not None else None
        return (
            g_hr.view(s, b, n, n),
            g_res.view(s, b, n, C),
            g_hp.view(s, b, n),
            g_x.view(s, b, C),
            g_bias,
        )


_TRITON_IMPLS = (
    {
        "sinkhorn": triton_fused_sinkhorn,
        "h_aggregate_fwd": _triton_h_aggregate_fwd,
        "h_post_bda_fwd": _triton_h_post_bda_fwd,
        "h_post_bda_bwd": _triton_h_post_bda_bwd,
    }
    if _TRITON_AVAILABLE
    else {"sinkhorn": None, "h_aggregate_fwd": None, "h_post_bda_fwd": None, "h_post_bda_bwd": None}
)


# ============================================================================
# CuTile implementations (only defined when cuda.tile is available)
# ============================================================================

if _CUTILE_AVAILABLE:
    ConstInt = ct.Constant[int]
    PAD_ZERO = ct.PaddingMode.ZERO

    # -- Sinkhorn kernels ----------------------------------------------------

    @ct.kernel
    def _ct_sinkhorn_fwd_kernel(
        inp, out, M_init_out, eps, HC: ConstInt, NUM_ITERS: ConstInt, TILE_SIZE: ConstInt
    ):
        pid = ct.bid(0)
        logits = ct.load(inp, index=(pid, 0, 0), shape=(TILE_SIZE, HC, HC)).astype(ct.float32)
        row_max = ct.max(logits, axis=2, keepdims=True)
        M = ct.exp2((logits - row_max) * LOG2E)
        ct.store(
            M_init_out,
            index=(pid, 0, 0),
            tile=ct.reshape(M.astype(M_init_out.dtype), (TILE_SIZE, HC, HC)),
        )
        row_sum = ct.sum(M, axis=2, keepdims=True)
        M = M / row_sum + eps
        col_sum = ct.sum(M, axis=1, keepdims=True)
        M = M / (col_sum + eps)
        for _ in range(NUM_ITERS - 1):
            row_sum = ct.sum(M, axis=2, keepdims=True)
            M = M / (row_sum + eps)
            col_sum = ct.sum(M, axis=1, keepdims=True)
            M = M / (col_sum + eps)
        ct.store(out, index=(pid, 0, 0), tile=ct.reshape(M.astype(out.dtype), (TILE_SIZE, HC, HC)))

    @ct.kernel
    def _ct_sinkhorn_bwd_kernel(
        grad_out,
        M_init,
        grad_inp,
        ws_M,
        ws_rs,
        ws_cs,
        eps,
        HC: ConstInt,
        NUM_ITERS: ConstInt,
        TILE_SIZE: ConstInt,
    ):
        pid = ct.bid(0)
        M_base = pid * (2 * NUM_ITERS)
        v_base = pid * NUM_ITERS

        M = ct.load(M_init, index=(pid, 0, 0), shape=(TILE_SIZE, HC, HC)).astype(ct.float32)
        for t in range(NUM_ITERS):
            ct.store(ws_M, index=(M_base + 2 * t, 0, 0), tile=M)
            row_sum = ct.sum(M, axis=2, keepdims=True)
            ct.store(ws_rs, index=(v_base + t, 0, 0), tile=row_sum)
            if t == 0:
                M = M / row_sum + eps
            else:
                M = M / (row_sum + eps)
            ct.store(ws_M, index=(M_base + 2 * t + 1, 0, 0), tile=M)
            col_sum = ct.sum(M, axis=1, keepdims=True)
            ct.store(ws_cs, index=(v_base + t, 0, 0), tile=col_sum)
            M = M / (col_sum + eps)

        grad = ct.load(grad_out, index=(pid, 0, 0), shape=(TILE_SIZE, HC, HC)).astype(ct.float32)
        for t_rev in range(NUM_ITERS):
            t = NUM_ITERS - 1 - t_rev
            col_s = ct.load(ws_cs, index=(v_base + t, 0, 0), shape=(TILE_SIZE, 1, HC))
            grad = grad / (col_s + eps)
            col_corr = ct.sum(grad * M, axis=1, keepdims=True)
            grad = grad - col_corr
            M = ct.load(ws_M, index=(M_base + 2 * t + 1, 0, 0), shape=(TILE_SIZE, HC, HC))
            row_s = ct.load(ws_rs, index=(v_base + t, 0, 0), shape=(TILE_SIZE, HC, 1))
            if t == 0:
                grad = grad / row_s
                row_corr = ct.sum(grad * (M - eps), axis=2, keepdims=True)
            else:
                grad = grad / (row_s + eps)
                row_corr = ct.sum(grad * M, axis=2, keepdims=True)
            grad = grad - row_corr
            M = ct.load(ws_M, index=(M_base + 2 * t, 0, 0), shape=(TILE_SIZE, HC, HC))
        grad = grad * M
        ct.store(grad_inp, index=(pid, 0, 0), tile=grad.astype(grad_inp.dtype))

    def _sinkhorn_autotune_tile_sizes(N_batch):
        """Generate autotune search space for sinkhorn kernels."""
        for ts in (1, 2, 4, 8, 16, 32, 64, 128):
            if ts <= N_batch:
                yield ts

    _sinkhorn_fwd_best_cfg: dict = {}
    _sinkhorn_bwd_best_cfg: dict = {}

    def _cutile_sinkhorn_fwd(
        input_logits: Tensor,
        num_iterations: int,
        eps: float = 1e-6,
        out_dtype: Optional[torch.dtype] = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        original_shape = input_logits.shape
        hc = original_shape[-1]
        N_batch = input_logits.numel() // (hc * hc)
        dev = input_logits.device
        stream = torch.cuda.current_stream()
        # Iterations run in fp32 and round once on the store (see the Triton path).
        out_dtype = input_logits.dtype if out_dtype is None else out_dtype
        out = torch.empty(N_batch, hc, hc, dtype=out_dtype, device=dev)
        M_init = torch.empty(N_batch, hc, hc, dtype=input_logits.dtype, device=dev)
        inp = input_logits.view(N_batch, hc, hc)

        cache_key = (N_batch, hc, num_iterations)
        autotune = _cutile_autotune_enabled(deterministic)
        cached = _sinkhorn_fwd_best_cfg.get(cache_key) if autotune else None

        if cached is not None or not autotune:
            ts = cached if cached is not None else math.gcd(N_batch, 128)
            ct.launch(
                stream,
                (math.ceil(N_batch / ts), 1, 1),
                _ct_sinkhorn_fwd_kernel,
                (inp, out, M_init, eps, hc, num_iterations, ts),
            )
        else:
            from types import SimpleNamespace

            configs = [
                SimpleNamespace(TILE_SIZE=ts) for ts in _sinkhorn_autotune_tile_sizes(N_batch)
            ]
            tuned = ct_experimental.autotune_launch(
                stream,
                grid_fn=lambda cfg: (math.ceil(N_batch / cfg.TILE_SIZE), 1, 1),
                kernel=_ct_sinkhorn_fwd_kernel,
                args_fn=lambda cfg: (inp, out, M_init, eps, hc, num_iterations, cfg.TILE_SIZE),
                search_space=configs,
            )
            best_ts = tuned.tuned_config.TILE_SIZE
            _sinkhorn_fwd_best_cfg[cache_key] = best_ts
            ct.launch(
                stream,
                (math.ceil(N_batch / best_ts), 1, 1),
                _ct_sinkhorn_fwd_kernel,
                (inp, out, M_init, eps, hc, num_iterations, best_ts),
            )

        return out.view(original_shape), M_init.view(original_shape)

    def _cutile_sinkhorn_bwd(
        grad_output: Tensor,
        M_init: Tensor,
        num_iterations: int,
        eps: float = 1e-6,
        deterministic: bool = False,
    ) -> Tensor:
        original_shape = grad_output.shape
        hc = original_shape[-1]
        N_batch = grad_output.numel() // (hc * hc)
        dev = grad_output.device
        stream = torch.cuda.current_stream()
        # Follow the logits dtype; the forward output may be lower precision.
        grad_input = torch.empty(N_batch, hc, hc, dtype=M_init.dtype, device=dev)
        go = grad_output.view(N_batch, hc, hc)
        mi = M_init.view(N_batch, hc, hc)

        cache_key = (N_batch, hc, num_iterations)
        autotune = _cutile_autotune_enabled(deterministic)
        cached = _sinkhorn_bwd_best_cfg.get(cache_key) if autotune else None

        def _alloc_and_launch(ts):
            ws_M = torch.empty(
                N_batch * 2 * num_iterations, hc, hc, dtype=torch.float32, device=dev
            )
            ws_rs = torch.empty(N_batch * num_iterations, hc, 1, dtype=torch.float32, device=dev)
            ws_cs = torch.empty(N_batch * num_iterations, 1, hc, dtype=torch.float32, device=dev)
            ct.launch(
                stream,
                (math.ceil(N_batch / ts), 1, 1),
                _ct_sinkhorn_bwd_kernel,
                (go, mi, grad_input, ws_M, ws_rs, ws_cs, eps, hc, num_iterations, ts),
            )

        if cached is not None or not autotune:
            ts = cached if cached is not None else math.gcd(N_batch, 128)
            _alloc_and_launch(ts)
        else:
            from types import SimpleNamespace

            configs = [
                SimpleNamespace(TILE_SIZE=ts) for ts in _sinkhorn_autotune_tile_sizes(N_batch)
            ]
            # Allocate workspace for largest tile size (all configs share same workspace shape).
            ws_M = torch.empty(
                N_batch * 2 * num_iterations, hc, hc, dtype=torch.float32, device=dev
            )
            ws_rs = torch.empty(N_batch * num_iterations, hc, 1, dtype=torch.float32, device=dev)
            ws_cs = torch.empty(N_batch * num_iterations, 1, hc, dtype=torch.float32, device=dev)
            tuned = ct_experimental.autotune_launch(
                stream,
                grid_fn=lambda cfg: (math.ceil(N_batch / cfg.TILE_SIZE), 1, 1),
                kernel=_ct_sinkhorn_bwd_kernel,
                args_fn=lambda cfg: (
                    go,
                    mi,
                    grad_input,
                    ws_M,
                    ws_rs,
                    ws_cs,
                    eps,
                    hc,
                    num_iterations,
                    cfg.TILE_SIZE,
                ),
                search_space=configs,
            )
            best_ts = tuned.tuned_config.TILE_SIZE
            _sinkhorn_bwd_best_cfg[cache_key] = best_ts
            # Re-launch with best config.
            _alloc_and_launch(best_ts)

        return grad_input.view(original_shape)

    # -- H_aggregate kernels -------------------------------------------------

    @ct.kernel
    def _ct_h_agg_fwd_kernel(x, h_pre, out, N: ConstInt, TILE_M: ConstInt, TILE_C: ConstInt):
        pid = ct.bid(0)
        num_tiles = ct.num_tiles(x, axis=2, shape=(TILE_M, N, TILE_C))
        h_tile = ct.load(h_pre, index=(pid, 0), shape=(TILE_M, N), padding_mode=PAD_ZERO)
        h_tile = ct.expand_dims(h_tile, axis=2)
        for j in range(num_tiles):
            x_tile = ct.load(x, index=(pid, 0, j), shape=(TILE_M, N, TILE_C), padding_mode=PAD_ZERO)
            acc = ct.sum(x_tile * h_tile, axis=1).astype(ct.float32)
            ct.store(out, index=(pid, j), tile=acc.astype(out.dtype))

    def _ct_h_agg_bwd_kernel_impl(
        go, x, h_pre, gx, gh, N: ConstInt, TILE_M: ConstInt, TILE_C: ConstInt, ACCUMULATE: ConstInt
    ):
        """gx = go * h_pre (``gx += go * h_pre`` in fp32 with ACCUMULATE), gh = sum_c go * x."""
        pid = ct.bid(0)
        num_c_tiles = ct.num_tiles(go, axis=1, shape=(TILE_M, TILE_C))
        h_tile = ct.load(h_pre, index=(pid, 0), shape=(TILE_M, N), padding_mode=PAD_ZERO)
        h_expanded = ct.expand_dims(h_tile, axis=2)
        gh_acc = ct.full((TILE_M, N), 0, dtype=ct.float32)
        for ct_idx in range(num_c_tiles):
            go_tile = ct.load(
                go, index=(pid, ct_idx), shape=(TILE_M, TILE_C), padding_mode=PAD_ZERO
            )
            go_expanded = ct.expand_dims(go_tile, axis=1)
            x_tile = ct.load(
                x, index=(pid, 0, ct_idx), shape=(TILE_M, N, TILE_C), padding_mode=PAD_ZERO
            )
            if ACCUMULATE:
                gx_prev = ct.load(
                    gx, index=(pid, 0, ct_idx), shape=(TILE_M, N, TILE_C), padding_mode=PAD_ZERO
                )
                gx_acc = go_expanded.astype(ct.float32) * h_expanded.astype(ct.float32)
                gx_acc = gx_acc + gx_prev.astype(ct.float32)
                ct.store(gx, index=(pid, 0, ct_idx), tile=gx_acc.astype(gx.dtype))
            else:
                gx_tile = go_expanded * h_expanded
                ct.store(gx, index=(pid, 0, ct_idx), tile=gx_tile.astype(gx.dtype))
            # Reduce in fp32: the torch reference evaluates this product in fp32
            # under torch.compile, and a bf16 product makes grad_h ~3x noisier.
            gh_acc += ct.sum(go_expanded.astype(ct.float32) * x_tile.astype(ct.float32), axis=2)
        ct.store(gh, index=(pid, 0), tile=gh_acc.astype(gh.dtype))

    _ct_h_agg_bwd_kernel = ct.kernel(_ct_h_agg_bwd_kernel_impl)
    # The accumulating launch moves 1.5x the bytes of the plain one, but with
    # the plain launch's (4 rows x 1024) tiles it ran ~2x the cost of that extra
    # read on GB200 (DSv4: sb=4096, n=4, C=7168; 87 us plain, 150 us
    # accumulating). One row per block with wider C tiles and 4 resident CTAs
    # per SM keeps enough loads in flight: 115 us. The plain launch does not
    # gain from it.
    _ct_h_agg_bwd_acc_kernel = ct.kernel(_ct_h_agg_bwd_kernel_impl, occupancy=4)

    def _cutile_h_aggregate_fwd(x: Tensor, h_pre: Tensor, out: Optional[Tensor] = None) -> Tensor:
        s, b, n, C = x.shape
        sb = s * b
        stream = torch.cuda.current_stream()
        if out is None:
            out = torch.empty(s, b, C, dtype=x.dtype, device=x.device)
        elif (
            out.shape != (s, b, C)
            or out.dtype != x.dtype
            or out.device != x.device
            or not out.is_contiguous()
        ):
            # Contiguity matters here too: out.view() below would either raise a
            # bare RuntimeError or, for a view-able but non-row-major stride,
            # write to the wrong addresses. Matches the Function wrappers so a
            # future caller that bypasses them fails the same way.
            raise ValueError("Invalid caller-owned cuTile H-aggregate output")
        out_flat = out.view(sb, C)
        x_flat = x.view(sb, n, C)
        h_flat = h_pre.view(sb, n)

        # Autotune disabled — causes cudaErrorLaunchFailure during training.
        tm, tc = math.gcd(sb, 4), math.gcd(C, 1024)
        ct.launch(
            stream,
            (math.ceil(sb / tm),),
            _ct_h_agg_fwd_kernel,
            (x_flat, h_flat, out_flat, n, tm, tc),
        )

        return out

    def _cutile_h_aggregate_bwd(
        grad_output: Tensor, x: Tensor, h_pre: Tensor, gx_out: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """Backward of h_aggregate; accumulates into ``gx_out`` in place when given."""
        s, b, n, C = x.shape
        sb = s * b
        stream = torch.cuda.current_stream()
        accumulate = gx_out is not None
        if accumulate:
            gx = _check_accumulation_target(gx_out, (sb, n, C), x.dtype)
        else:
            gx = torch.empty(sb, n, C, dtype=x.dtype, device=x.device)
        gh = torch.empty(sb, n, dtype=h_pre.dtype, device=x.device)
        go_flat = grad_output.view(sb, C)
        x_flat = x.view(sb, n, C)
        h_flat = h_pre.view(sb, n)

        # Autotune disabled — causes cudaErrorLaunchFailure during training.
        if accumulate:
            # Partial C tiles are fine: loads pad with zeros, stores drop
            # out-of-bounds elements.
            kernel, tm, tc = _ct_h_agg_bwd_acc_kernel, 1, min(2048, _next_power_of_2(C))
        else:
            kernel, tm, tc = _ct_h_agg_bwd_kernel, math.gcd(sb, 4), math.gcd(C, 1024)
        ct.launch(
            stream,
            (math.ceil(sb / tm),),
            kernel,
            (go_flat, x_flat, h_flat, gx, gh, n, tm, tc, int(accumulate)),
        )

        return gx.view(s, b, n, C), gh.view(s, b, n)

    # -- H_post BDA kernels --------------------------------------------------

    @ct.kernel
    def _ct_hpb_fwd_kernel(
        hr, orig, hp, x, out, N: ConstInt, TILE_C: ConstInt, TILE_SIZE: ConstInt
    ):
        pid = ct.bid(0)
        num_c_tiles = ct.num_tiles(x, axis=1, shape=(TILE_SIZE, TILE_C))
        hp_tile = ct.load(hp, index=(pid, 0), shape=(TILE_SIZE, N), padding_mode=PAD_ZERO)
        hp_exp = ct.expand_dims(hp_tile, axis=2)  # (TILE_SIZE, N, 1)
        hr_tile = ct.load(hr, index=(pid, 0, 0), shape=(TILE_SIZE, N, N), padding_mode=PAD_ZERO)
        for ct_idx in range(num_c_tiles):
            orig_tile = ct.load(
                orig, index=(pid, 0, ct_idx), shape=(TILE_SIZE, N, TILE_C), padding_mode=PAD_ZERO
            )
            x_tile = ct.load(
                x, index=(pid, ct_idx), shape=(TILE_SIZE, TILE_C), padding_mode=PAD_ZERO
            )
            x_exp = ct.expand_dims(x_tile, axis=1)  # (TILE_SIZE, 1, TILE_C)
            out_tile = hp_exp * x_exp  # (TILE_SIZE, N, TILE_C)
            for j in range(N):
                hr_row = ct.extract(hr_tile, (0, j, 0), shape=(TILE_SIZE, 1, N))
                hr_col = ct.reshape(hr_row, (TILE_SIZE, N, 1))
                orig_row = ct.extract(orig_tile, (0, j, 0), shape=(TILE_SIZE, 1, TILE_C))
                out_tile = out_tile + hr_col * orig_row
            ct.store(out, index=(pid, 0, ct_idx), tile=out_tile.astype(out.dtype))

    @ct.kernel
    def _ct_hpb_fwd_bias_kernel(
        hr, orig, hp, x, bias, out, N: ConstInt, TILE_C: ConstInt, TILE_SIZE: ConstInt
    ):
        pid = ct.bid(0)
        num_c_tiles = ct.num_tiles(x, axis=1, shape=(TILE_SIZE, TILE_C))
        hp_tile = ct.load(hp, index=(pid, 0), shape=(TILE_SIZE, N), padding_mode=PAD_ZERO)
        hp_exp = ct.expand_dims(hp_tile, axis=2)  # (TILE_SIZE, N, 1)
        hr_tile = ct.load(hr, index=(pid, 0, 0), shape=(TILE_SIZE, N, N), padding_mode=PAD_ZERO)
        for ct_idx in range(num_c_tiles):
            orig_tile = ct.load(
                orig, index=(pid, 0, ct_idx), shape=(TILE_SIZE, N, TILE_C), padding_mode=PAD_ZERO
            )
            x_tile = ct.load(
                x, index=(pid, ct_idx), shape=(TILE_SIZE, TILE_C), padding_mode=PAD_ZERO
            )
            bias_tile = ct.load(bias, index=(ct_idx,), shape=(TILE_C,), padding_mode=PAD_ZERO)
            xb_exp = ct.expand_dims(x_tile + bias_tile, axis=1)  # (TILE_SIZE, 1, TILE_C)
            out_tile = hp_exp * xb_exp  # (TILE_SIZE, N, TILE_C)
            for j in range(N):
                hr_row = ct.extract(hr_tile, (0, j, 0), shape=(TILE_SIZE, 1, N))
                hr_col = ct.reshape(hr_row, (TILE_SIZE, N, 1))
                orig_row = ct.extract(orig_tile, (0, j, 0), shape=(TILE_SIZE, 1, TILE_C))
                out_tile = out_tile + hr_col * orig_row
            ct.store(out, index=(pid, 0, ct_idx), tile=out_tile.astype(out.dtype))

    @ct.kernel
    def _ct_hpb_bwd_g_x_orig_kernel(
        go,
        hr,
        hp,
        g_orig,
        g_x,
        N: ConstInt,
        TILE_C: ConstInt,
        TILE_SIZE: ConstInt,
        ACCUMULATE: ConstInt,
    ):
        """Compute g_x = hp @ go and g_orig = hr @ go (``g_orig +=`` with ACCUMULATE).

        Grid: (ceil(sb / TILE_SIZE), ceil(C / TILE_C)).
        2D grid — no loop, no accumulators.
        """
        pid = ct.bid(0)
        ct_idx = ct.bid(1)
        hp_tile = ct.load(hp, index=(pid, 0), shape=(TILE_SIZE, N), padding_mode=PAD_ZERO)
        hr_tile = ct.load(hr, index=(pid, 0, 0), shape=(TILE_SIZE, N, N), padding_mode=PAD_ZERO)
        go_tile = ct.load(
            go, index=(pid, 0, ct_idx), shape=(TILE_SIZE, N, TILE_C), padding_mode=PAD_ZERO
        )
        g_x_tile = ct.full((TILE_SIZE, 1, TILE_C), 0, dtype=ct.float32)
        g_orig_tile = ct.full((TILE_SIZE, N, TILE_C), 0, dtype=ct.float32)
        for j in range(N):
            hp_j = ct.extract(hp_tile, (0, j), shape=(TILE_SIZE, 1))
            hp_j_exp = ct.expand_dims(hp_j, axis=2)  # [TS, 1, 1]
            go_j = ct.extract(go_tile, (0, j, 0), shape=(TILE_SIZE, 1, TILE_C))
            g_x_tile = g_x_tile + hp_j_exp * go_j
            hr_col_j = ct.extract(hr_tile, (0, 0, j), shape=(TILE_SIZE, N, 1))
            g_orig_tile = g_orig_tile + hr_col_j * go_j
        ct.store(
            g_x,
            index=(pid, ct_idx),
            tile=ct.reshape(g_x_tile, (TILE_SIZE, TILE_C)).astype(g_x.dtype),
        )
        if ACCUMULATE:
            g_orig_prev = ct.load(
                g_orig, index=(pid, 0, ct_idx), shape=(TILE_SIZE, N, TILE_C), padding_mode=PAD_ZERO
            )
            g_orig_acc = g_orig_tile + g_orig_prev.astype(ct.float32)
            ct.store(g_orig, index=(pid, 0, ct_idx), tile=g_orig_acc.astype(g_orig.dtype))
        else:
            ct.store(g_orig, index=(pid, 0, ct_idx), tile=g_orig_tile.astype(g_orig.dtype))

    @ct.kernel
    def _ct_hpb_bwd_g_hp_hr_kernel(
        go, orig, x, g_hr, g_hp, N: ConstInt, TILE_C: ConstInt, TILE_SIZE: ConstInt
    ):
        """Compute g_hp = sum(go * x) and g_hr = orig @ go.T (no bias).

        Grid: (ceil(sb / TILE_SIZE),).  Loops over C-tiles.
        """
        pid = ct.bid(0)
        num_c_tiles = ct.cdiv(go.shape[2], TILE_C)
        acc_g_hp = ct.full((TILE_SIZE, N, 1), 0, dtype=ct.float32)
        acc_g_hr = ct.full((TILE_SIZE, N, N), 0, dtype=ct.float32)
        for ct_idx in range(num_c_tiles):
            x_tile = ct.load(
                x, index=(pid, ct_idx), shape=(TILE_SIZE, TILE_C), padding_mode=PAD_ZERO
            )
            x_exp = ct.expand_dims(x_tile, axis=1)  # [TS, 1, TC]
            go_tile = ct.load(
                go, index=(pid, 0, ct_idx), shape=(TILE_SIZE, N, TILE_C), padding_mode=PAD_ZERO
            )
            orig_tile = ct.load(
                orig, index=(pid, 0, ct_idx), shape=(TILE_SIZE, N, TILE_C), padding_mode=PAD_ZERO
            )
            acc_g_hp = acc_g_hp + ct.sum(go_tile * x_exp, axis=2, keepdims=True)
            acc_g_hr = acc_g_hr + ct.sum(
                ct.expand_dims(orig_tile, axis=2) * ct.expand_dims(go_tile, axis=1), axis=3
            )
        ct.store(g_hp, index=(pid, 0), tile=ct.reshape(acc_g_hp, (TILE_SIZE, N)).astype(g_hp.dtype))
        ct.store(g_hr, index=(pid, 0, 0), tile=acc_g_hr.astype(g_hr.dtype))

    @ct.kernel
    def _ct_hpb_bwd_g_hp_hr_bias_kernel(
        go, orig, x, bias, g_hr, g_hp, N: ConstInt, TILE_C: ConstInt, TILE_SIZE: ConstInt
    ):
        """Compute g_hp = sum(go * (x+bias)) and g_hr = orig @ go.T (with bias).

        Grid: (ceil(sb / TILE_SIZE),).  Loops over C-tiles.
        """
        pid = ct.bid(0)
        num_c_tiles = ct.cdiv(go.shape[2], TILE_C)
        acc_g_hp = ct.full((TILE_SIZE, N, 1), 0, dtype=ct.float32)
        acc_g_hr = ct.full((TILE_SIZE, N, N), 0, dtype=ct.float32)
        for ct_idx in range(num_c_tiles):
            x_tile = ct.load(
                x, index=(pid, ct_idx), shape=(TILE_SIZE, TILE_C), padding_mode=PAD_ZERO
            )
            bias_tile = ct.load(bias, index=(ct_idx,), shape=(TILE_C,), padding_mode=PAD_ZERO)
            xb_exp = ct.expand_dims(x_tile + bias_tile, axis=1)  # [TS, 1, TC]
            go_tile = ct.load(
                go, index=(pid, 0, ct_idx), shape=(TILE_SIZE, N, TILE_C), padding_mode=PAD_ZERO
            )
            orig_tile = ct.load(
                orig, index=(pid, 0, ct_idx), shape=(TILE_SIZE, N, TILE_C), padding_mode=PAD_ZERO
            )
            acc_g_hp = acc_g_hp + ct.sum(go_tile * xb_exp, axis=2, keepdims=True)
            acc_g_hr = acc_g_hr + ct.sum(
                ct.expand_dims(orig_tile, axis=2) * ct.expand_dims(go_tile, axis=1), axis=3
            )
        ct.store(g_hp, index=(pid, 0), tile=ct.reshape(acc_g_hp, (TILE_SIZE, N)).astype(g_hp.dtype))
        ct.store(g_hr, index=(pid, 0, 0), tile=acc_g_hr.astype(g_hr.dtype))

    # -- H_post BDA autotune configs & caches --------------------------------

    def _hpb_autotune_configs(sb, C):
        """Generate TILE_SIZE × TILE_C search space for h_post_bda kernels."""
        for tile_size in (1, 2, 4, 8):
            for tile_c in (32, 64, 128, 256, 512, 1024):
                if tile_c <= C and tile_size <= sb:
                    yield {"TILE_SIZE": tile_size, "TILE_C": tile_c}

    _hpb_fwd_best_cfg: dict = {}
    _hpb_bwd_g_x_orig_best_cfg: dict = {}
    _hpb_bwd_g_hp_hr_best_cfg: dict = {}

    def _cutile_h_post_bda_fwd(
        h_res: Tensor,
        original_residual: Tensor,
        h_post: Tensor,
        x: Tensor,
        bias: Optional[Tensor],
        deterministic: bool = False,
    ) -> Tensor:
        s, b, n, C = original_residual.shape
        sb = s * b
        stream = torch.cuda.current_stream()
        out = torch.empty(sb, n, C, dtype=h_res.dtype, device=h_res.device)
        hr_flat = h_res.view(sb, n, n)
        orig_flat = original_residual.view(sb, n, C)
        hp_flat = h_post.view(sb, n)
        x_flat = x.view(sb, C)

        cache_key = (sb, n, C, bias is not None)
        autotune = _cutile_autotune_enabled(deterministic)
        cached = _hpb_fwd_best_cfg.get(cache_key) if autotune else None
        kernel = _ct_hpb_fwd_bias_kernel if bias is not None else _ct_hpb_fwd_kernel

        # Autotune disabled — causes cudaErrorLaunchFailure during training.
        if cached is not None:
            ts, tc = cached
        else:
            ts, tc = 1, math.gcd(C, 1024)
        args = (hr_flat, orig_flat, hp_flat, x_flat)
        if bias is not None:
            args = args + (bias,)
        args = args + (out, n, tc, ts)
        ct.launch(stream, (math.ceil(sb / ts),), kernel, args)

        return out.view(s, b, n, C)

    def _cutile_h_post_bda_bwd(
        grad_output: Tensor,
        h_res: Tensor,
        original_residual: Tensor,
        h_post: Tensor,
        x: Tensor,
        bias: Optional[Tensor],
        g_res_out: Optional[Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
        """Backward of h_post_bda; accumulates g_res into ``g_res_out`` when given."""
        s, b, n, C = original_residual.shape
        sb = s * b
        stream = torch.cuda.current_stream()
        g_hr = torch.empty(sb, n, n, dtype=h_res.dtype, device=h_res.device)
        accumulate = g_res_out is not None
        if accumulate:
            g_res = _check_accumulation_target(g_res_out, (sb, n, C), original_residual.dtype)
        else:
            g_res = torch.empty(sb, n, C, dtype=original_residual.dtype, device=h_res.device)
        g_hp = torch.empty(sb, n, dtype=h_post.dtype, device=h_res.device)
        g_x = torch.empty(sb, C, dtype=x.dtype, device=h_res.device)
        go_flat = grad_output.view(sb, n, C)
        hr_flat = h_res.view(sb, n, n)
        orig_flat = original_residual.view(sb, n, C)
        hp_flat = h_post.view(sb, n)
        x_flat = x.view(sb, C)

        # --- Kernel A: g_x, g_orig (2D grid, no loop) ---
        cache_key_a = ('hpb_bwd_g_x_orig', sb, n, C)
        autotune = _cutile_autotune_enabled(deterministic)
        cached_a = _hpb_bwd_g_x_orig_best_cfg.get(cache_key_a) if autotune else None

        if cached_a is not None or not autotune:
            if cached_a is not None:
                ts, tc = cached_a
            else:
                ts, tc = 1, math.gcd(C, 1024)
            ct.launch(
                stream,
                (math.ceil(sb / ts), math.ceil(C / tc)),
                _ct_hpb_bwd_g_x_orig_kernel,
                (go_flat, hr_flat, hp_flat, g_res, g_x, n, tc, ts, int(accumulate)),
            )
        else:
            from types import SimpleNamespace

            configs = [SimpleNamespace(**c) for c in _hpb_autotune_configs(sb, C)]
            # Autotuning launches every config; an accumulating launch must run
            # exactly once on the real buffer, so tune against a scratch copy.
            g_res_tune = torch.empty_like(g_res) if accumulate else g_res
            tuned = ct_experimental.autotune_launch(
                stream,
                grid_fn=lambda cfg: (math.ceil(sb / cfg.TILE_SIZE), math.ceil(C / cfg.TILE_C)),
                kernel=_ct_hpb_bwd_g_x_orig_kernel,
                args_fn=lambda cfg: (
                    go_flat,
                    hr_flat,
                    hp_flat,
                    g_res_tune,
                    g_x,
                    n,
                    cfg.TILE_C,
                    cfg.TILE_SIZE,
                    int(accumulate),
                ),
                search_space=configs,
            )
            best = tuned.tuned_config
            _hpb_bwd_g_x_orig_best_cfg[cache_key_a] = (best.TILE_SIZE, best.TILE_C)
            ct.launch(
                stream,
                (math.ceil(sb / best.TILE_SIZE), math.ceil(C / best.TILE_C)),
                _ct_hpb_bwd_g_x_orig_kernel,
                (
                    go_flat,
                    hr_flat,
                    hp_flat,
                    g_res,
                    g_x,
                    n,
                    best.TILE_C,
                    best.TILE_SIZE,
                    int(accumulate),
                ),
            )

        # --- Kernel B: g_hp, g_hr (1D grid, loops C-tiles) ---
        cache_key_b = ('hpb_bwd_g_hp_hr', sb, n, C, bias is not None)
        cached_b = _hpb_bwd_g_hp_hr_best_cfg.get(cache_key_b) if autotune else None
        hp_hr_kernel = (
            _ct_hpb_bwd_g_hp_hr_bias_kernel if bias is not None else _ct_hpb_bwd_g_hp_hr_kernel
        )

        if cached_b is not None or not autotune:
            if cached_b is not None:
                ts, tc = cached_b
            else:
                ts, tc = 1, math.gcd(C, 1024)
            args = (go_flat, orig_flat, x_flat)
            if bias is not None:
                args = args + (bias,)
            args = args + (g_hr, g_hp, n, tc, ts)
            ct.launch(stream, (math.ceil(sb / ts),), hp_hr_kernel, args)
        else:
            from types import SimpleNamespace

            configs = [SimpleNamespace(**c) for c in _hpb_autotune_configs(sb, C)]

            def _hp_hr_args_fn(cfg):
                args = (go_flat, orig_flat, x_flat)
                if bias is not None:
                    args = args + (bias,)
                return args + (g_hr, g_hp, n, cfg.TILE_C, cfg.TILE_SIZE)

            tuned = ct_experimental.autotune_launch(
                stream,
                grid_fn=lambda cfg: (math.ceil(sb / cfg.TILE_SIZE),),
                kernel=hp_hr_kernel,
                args_fn=_hp_hr_args_fn,
                search_space=configs,
            )
            best = tuned.tuned_config
            _hpb_bwd_g_hp_hr_best_cfg[cache_key_b] = (best.TILE_SIZE, best.TILE_C)
            args = (go_flat, orig_flat, x_flat)
            if bias is not None:
                args = args + (bias,)
            args = args + (g_hr, g_hp, n, best.TILE_C, best.TILE_SIZE)
            ct.launch(stream, (math.ceil(sb / best.TILE_SIZE),), hp_hr_kernel, args)

        g_bias = g_x.sum(dim=0).to(dtype=bias.dtype) if bias is not None else None
        return (
            g_hr.view(s, b, n, n),
            g_res.view(s, b, n, C),
            g_hp.view(s, b, n),
            g_x.view(s, b, C),
            g_bias,
        )

    # -- Proj RMS kernels ----------------------------------------------------

    @ct.kernel
    def _ct_proj_rms_fwd_kernel(
        A,
        B,
        PROJ,
        NORM,
        R,
        M: int,
        N: int,
        K: int,
        eps: float,
        TILE_M: ConstInt,
        TILE_N: ConstInt,
        TILE_K: ConstInt,
        SPLIT_K: ConstInt,
    ):
        '''
        Grid: (num_tiles_m, num_tiles_k).
        Fused matmul + norm + r: proj, norm, r in one pass over K.
        R is a retained signature placeholder; r is computed after split-K
        reduction from NORM.
        '''
        tile_m_id = ct.bid(0)
        split_k_id = ct.bid(1)
        num_m_tiles = ct.cdiv(M, TILE_M)
        num_k_tiles = ct.cdiv(K, TILE_K)
        num_k_tiles_per_split = ct.cdiv(num_k_tiles, SPLIT_K)
        tile_k_id_start = split_k_id * num_k_tiles_per_split
        tile_k_id_end = ct.minimum(tile_k_id_start + num_k_tiles_per_split, num_k_tiles)
        acc = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)
        sum_sq = ct.full((TILE_M, 1), 0.0, dtype=ct.float32)
        for tile_k_id in range(tile_k_id_start, tile_k_id_end):
            a_tile = ct.load(
                A, index=(tile_m_id, tile_k_id), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO
            )
            b_tile = ct.load(B, index=(0, tile_k_id), shape=(TILE_N, TILE_K), padding_mode=PAD_ZERO)
            acc = ct.mma(
                a_tile.astype(ct.tfloat32), b_tile.transpose().astype(ct.tfloat32), acc=acc
            )
            # Square in fp32: a bf16 square/reduction loses ~2e-3 relative on the
            # RMS scale, which native (fp32) does not.
            a_tile_f32 = a_tile.astype(ct.float32)
            sum_sq += ct.sum(a_tile_f32 * a_tile_f32, axis=1, keepdims=True)

        bid_m_k = tile_m_id + split_k_id * num_m_tiles
        ct.store(PROJ, index=(bid_m_k, 0), tile=acc.astype(PROJ.dtype))
        ct.store(NORM, index=(bid_m_k, 0), tile=sum_sq.astype(NORM.dtype))

    # -- Sigmoid helper for cuTile kernels ------------------------------------

    @ct.function
    def _ct_sigmoid(x):
        """Sigmoid via exp2: σ(x) = 1 / (1 + 2^(-x * log2(e)))."""
        return 1.0 / (1.0 + ct.exp2(-x * LOG2E))

    # -- Reduce split-K + compute_h kernel ------------------------------------

    @ct.kernel
    def _ct_reduce_compute_h_kernel(
        Y_acc,
        R_acc,
        Bias,
        Alpha_pre,
        Alpha_post,
        Alpha_res,
        H_PRE,
        H_POST,
        H_RES,
        R,
        PROJ_OUT,
        H_PRE_LP,
        H_POST_LP,
        M: int,
        N: int,
        K: int,
        n: ConstInt,
        eps: float,
        compute_h_eps: float,
        TILE_SIZE_M: ConstInt,
        TILE_SIZE_N: ConstInt,
        SPLIT_K: ConstInt,
        STORE_LP: ConstInt,
    ):
        """Reduce split-K partial proj/norm, compute r, and apply compute_h activations.

        Grid: (ceil(M / TILE_SIZE_M),).
        TILE_SIZE_N = next_power_of_2(N) so one tile covers the full N dimension.
        Alpha_{pre,post,res} are [1] tensors (scalar parameters).
        When STORE_LP is set, h_pre/h_post are also stored in H_PRE_LP/H_POST_LP
        (the activation dtype). Both stores round the same fp32 value once, so
        the low-precision copy is bit-identical to casting H_PRE/H_POST.
        """
        bid_m = ct.bid(0)
        num_bid_m = ct.cdiv(M, TILE_SIZE_M)

        alpha_pre = ct.load(Alpha_pre, index=(0,), shape=(1,)).item()
        alpha_post = ct.load(Alpha_post, index=(0,), shape=(1,)).item()
        alpha_res = ct.load(Alpha_res, index=(0,), shape=(1,)).item()

        # 1. Reduce split-K partials for each logical output segment.
        pre_accum = ct.full((TILE_SIZE_M, n), 0.0, dtype=ct.float32)
        post_accum = ct.full((TILE_SIZE_M, n), 0.0, dtype=ct.float32)
        r_accum = ct.full((TILE_SIZE_M, 1), 0.0, dtype=ct.float32)

        for split_idx in ct.static_iter(range(SPLIT_K)):
            bid_m_k = bid_m + split_idx * num_bid_m
            pre_tile = ct.load(
                Y_acc, index=(bid_m_k, 0), shape=(TILE_SIZE_M, n), padding_mode=PAD_ZERO
            )
            post_tile = ct.load(
                Y_acc, index=(bid_m_k, 1), shape=(TILE_SIZE_M, n), padding_mode=PAD_ZERO
            )
            pre_accum = pre_accum + ct.astype(pre_tile, ct.float32)
            post_accum = post_accum + ct.astype(post_tile, ct.float32)

            r_tile = ct.load(
                R_acc, index=(bid_m_k, 0), shape=(TILE_SIZE_M, 1), padding_mode=PAD_ZERO
            )
            r_accum = r_accum + ct.astype(r_tile, ct.float32)

        # Store reduced projection segments for backward.
        ct.store(PROJ_OUT, index=(bid_m, 0), tile=pre_accum.astype(PROJ_OUT.dtype))
        ct.store(PROJ_OUT, index=(bid_m, 1), tile=post_accum.astype(PROJ_OUT.dtype))

        # 2. Compute r = norm / sqrt(K)
        denom = ct.full((TILE_SIZE_M, 1), K * 1.0, dtype=ct.float32)
        r_val = ct.sqrt(ct.truediv(r_accum, denom))

        ct.store(R, index=(bid_m, 0), tile=r_val.astype(R.dtype))

        # 3. Apply compute_h directly into split outputs.
        inv_r_eps = 1.0 / (r_val + eps)
        bias_pre = ct.load(Bias, index=(0, 0), shape=(1, n), padding_mode=PAD_ZERO)
        bias_post = ct.load(Bias, index=(0, 1), shape=(1, n), padding_mode=PAD_ZERO)
        bias_pre = ct.astype(bias_pre, ct.float32)
        bias_post = ct.astype(bias_post, ct.float32)

        h_pre_linear = pre_accum * alpha_pre * inv_r_eps + bias_pre
        h_post_linear = post_accum * alpha_post * inv_r_eps + bias_post
        h_pre = _ct_sigmoid(h_pre_linear) + compute_h_eps
        h_post = _ct_sigmoid(h_post_linear) * 2.0

        ct.store(H_PRE, index=(bid_m, 0), tile=h_pre.astype(H_PRE.dtype))
        ct.store(H_POST, index=(bid_m, 0), tile=h_post.astype(H_POST.dtype))
        if STORE_LP:
            ct.store(H_PRE_LP, index=(bid_m, 0), tile=h_pre.astype(H_PRE_LP.dtype))
            ct.store(H_POST_LP, index=(bid_m, 0), tile=h_post.astype(H_POST_LP.dtype))

        for res_chunk in ct.static_iter(range(n)):
            res_accum = ct.full((TILE_SIZE_M, n), 0.0, dtype=ct.float32)
            for split_idx in ct.static_iter(range(SPLIT_K)):
                bid_m_k = bid_m + split_idx * num_bid_m
                res_tile = ct.load(
                    Y_acc,
                    index=(bid_m_k, 2 + res_chunk),
                    shape=(TILE_SIZE_M, n),
                    padding_mode=PAD_ZERO,
                )
                res_accum = res_accum + ct.astype(res_tile, ct.float32)

            bias_res = ct.load(Bias, index=(0, 2 + res_chunk), shape=(1, n), padding_mode=PAD_ZERO)
            bias_res = ct.astype(bias_res, ct.float32)
            h_res = res_accum * alpha_res * inv_r_eps + bias_res
            ct.store(PROJ_OUT, index=(bid_m, 2 + res_chunk), tile=res_accum.astype(PROJ_OUT.dtype))
            ct.store(H_RES, index=(bid_m, res_chunk), tile=h_res.astype(H_RES.dtype))

    def _next_power_of_2(n: int) -> int:
        n -= 1
        n |= n >> 1
        n |= n >> 2
        n |= n >> 4
        n |= n >> 8
        n |= n >> 16
        n |= n >> 32
        n += 1
        return n

    def _proj_rms_fwd_autotune_configs(N):
        """Generate autotune search space for proj_rms forward kernel."""
        TILE_N = _next_power_of_2(N)
        tile_ms = (32, 64, 128)
        tile_ks = (32, 64, 128)
        split_ks = (1, 2, 4, 8, 16)
        for tile_m in tile_ms:
            for tile_k in tile_ks:
                for split_k in split_ks:
                    yield {"TILE_M": tile_m, "TILE_N": TILE_N, "TILE_K": tile_k, 'SPLIT_K': split_k}

    def _default_tile_m(M: int) -> int:
        """Pick a tile size that avoids unmasked stores past the M dimension."""
        for tile_m in (128, 64, 32, 16, 8, 4, 2, 1):
            if tile_m <= M and M % tile_m == 0:
                return tile_m
        return 1

    def _default_proj_rms_fwd_config(M: int, K: int, TILE_N: int):
        """Static fallback for skinny MHC projection when autotune cache is absent."""
        split_k = 16 if K >= 16384 else 8 if K >= 8192 else 1
        return _default_tile_m(M), TILE_N, min(128, K), split_k

    # Cache the best config across calls (keyed by M, N, K).
    _proj_rms_fwd_best_cfg: dict = {}

    # -- Reduce + compute_h launcher ------------------------------------------

    def _reduce_compute_h_autotune_configs(M):
        """Generate autotune search space for reduce_compute_h kernel."""
        min_tile_m = 16 if M >= 16 else 1
        for tile_m in (128, 64, 32, 16, 8, 4, 2, 1):
            if tile_m < min_tile_m:
                continue
            if tile_m <= M and M % tile_m == 0:
                yield tile_m

    def _default_reduce_compute_h_tile_m(M: int) -> int:
        """Pick a reduce tile size with enough blocks to cover the GPU."""
        try:
            num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
        except Exception:
            num_sms = 128

        valid = [tm for tm in _reduce_compute_h_autotune_configs(M)]
        for tm in valid:
            if math.ceil(M / tm) >= num_sms:
                return tm
        return valid[-1] if valid else 1

    _reduce_compute_h_best_cfg: dict = {}

    def _cutile_reduce_compute_h(
        proj_acc: Tensor,
        norm_acc: Tensor,
        bias: Tensor,
        alpha_pre: Tensor,
        alpha_post: Tensor,
        alpha_res: Tensor,
        n: int,
        M: int,
        N: int,
        K: int,
        eps: float,
        compute_h_eps: float,
        _proj_tile_m: int,
        tile_n: int,
        split_k: int,
        out_dtype: torch.dtype,
        lp_dtype: Optional[torch.dtype] = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
        """Launch reduce split-K + compute_h kernel.

        Returns:
            h_pre: [M, n] sigmoid-activated pre weights
            h_post: [M, n] 2*sigmoid-activated post weights
            h_res: [M, n*n] residual logits
            r: [M, 1]  r = norm / sqrt(K)
            proj_reduced: [M, N] reduced projection (for backward)
            h_pre_lp: [M, n] h_pre in ``lp_dtype``, or None when not requested
            h_post_lp: [M, n] h_post in ``lp_dtype``, or None when not requested
        """
        dev = proj_acc.device
        stream = torch.cuda.current_stream()

        bias_2d = bias.unsqueeze(0).contiguous()  # [1, N]

        # Mapping outputs follow the promoted input/parameter dtype (fp32 for
        # mHC's keep_in_fp32 parameters); the reduced projection is kept in the
        # fp32 accumulator dtype because the backward consumes it.
        h_pre_out = torch.empty(M, n, dtype=out_dtype, device=dev)
        h_post_out = torch.empty(M, n, dtype=out_dtype, device=dev)
        h_res_out = torch.empty(M, N - 2 * n, dtype=out_dtype, device=dev)
        r_out = torch.empty(M, 1, dtype=out_dtype, device=dev)
        proj_out = torch.empty(M, N, dtype=proj_acc.dtype, device=dev)
        # Optional activation-dtype copies of h_pre/h_post, written by the same
        # kernel so the caller does not launch separate cast kernels.
        store_lp = lp_dtype is not None and lp_dtype != out_dtype
        if store_lp:
            h_pre_lp = torch.empty(M, n, dtype=lp_dtype, device=dev)
            h_post_lp = torch.empty(M, n, dtype=lp_dtype, device=dev)
        else:
            h_pre_lp = h_post_lp = None

        default_tm = _default_reduce_compute_h_tile_m(M)
        cache_key = (M, N, K, n, split_k)
        autotune = _cutile_autotune_enabled(deterministic)
        cached = _reduce_compute_h_best_cfg.get(cache_key) if autotune else None

        def _make_args(tm):
            return (
                proj_acc,
                norm_acc,
                bias_2d,
                alpha_pre,
                alpha_post,
                alpha_res,
                h_pre_out,
                h_post_out,
                h_res_out,
                r_out,
                proj_out,
                # Unused placeholders when the low-precision copies are off.
                h_pre_lp if store_lp else h_pre_out,
                h_post_lp if store_lp else h_post_out,
                M,
                N,
                K,
                n,
                eps,
                compute_h_eps,
                tm,
                tile_n,
                split_k,
                int(store_lp),
            )

        if cached is not None or not autotune:
            tm = cached if cached is not None else default_tm
            ct.launch(stream, (math.ceil(M / tm),), _ct_reduce_compute_h_kernel, _make_args(tm))
        else:
            from types import SimpleNamespace

            configs = [SimpleNamespace(TILE_M=tm) for tm in _reduce_compute_h_autotune_configs(M)]
            tuned = ct_experimental.autotune_launch(
                stream,
                grid_fn=lambda cfg: (math.ceil(M / cfg.TILE_M),),
                kernel=_ct_reduce_compute_h_kernel,
                args_fn=lambda cfg: _make_args(cfg.TILE_M),
                search_space=configs,
            )
            best_tm = tuned.tuned_config.TILE_M
            _reduce_compute_h_best_cfg[cache_key] = best_tm
            ct.launch(
                stream, (math.ceil(M / best_tm),), _ct_reduce_compute_h_kernel, _make_args(best_tm)
            )

        return h_pre_out, h_post_out, h_res_out, r_out, proj_out, h_pre_lp, h_post_lp

    # -- Combined proj_rms + compute_h forward --------------------------------

    def _cutile_proj_rms_compute_h_fwd(
        x: Tensor,
        weight: Tensor,
        bias: Tensor,
        alpha_pre: Tensor,
        alpha_post: Tensor,
        alpha_res: Tensor,
        n: int,
        eps: float,
        compute_h_eps: float,
        lp_dtype: Optional[torch.dtype] = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
        """Fused proj_rms + compute_h forward.

        Launches the existing _ct_proj_rms_fwd_kernel (split-K matmul + partial norm),
        then _ct_reduce_compute_h_kernel (reduce + r + activations).

        Returns:
            h_pre: [M, n] activated pre weights
            h_post: [M, n] activated post weights
            h_res: [M, n*n] residual logits
            r: [M, 1] r = norm / sqrt(K)
            proj_reduced: [M, N] reduced projection (for backward)
            h_pre_lp: [M, n] h_pre in ``lp_dtype`` (None unless requested and different)
            h_post_lp: [M, n] h_post in ``lp_dtype`` (None unless requested and different)
        """
        M, K = x.shape
        N = weight.shape[0]
        TILE_N = _next_power_of_2(N)
        dev = x.device
        # The mHC mapping is a keep_in_fp32 computation (see
        # HyperConnectionModule._projection_and_get_norm): keep the split-K
        # partials and the mapping outputs in fp32 even when the activations
        # arrive in bf16, otherwise this path is ~170x less accurate than native.
        acc_dtype = torch.float32
        stream = torch.cuda.current_stream()

        cache_key = (M, N, K)
        autotune = _cutile_autotune_enabled(deterministic)
        cached = _proj_rms_fwd_best_cfg.get(cache_key) if autotune else None

        if cached is not None or not autotune:
            if cached is not None:
                tm, tn, tk, split_k = cached
            else:
                tm, tn, tk, split_k = _default_proj_rms_fwd_config(M, K, TILE_N)

            proj_acc = torch.empty(split_k * M, N, dtype=acc_dtype, device=dev)
            norm_acc = torch.empty(split_k * M, 1, dtype=acc_dtype, device=dev)
            # _ct_proj_rms_fwd_kernel keeps R in its signature; reduce_compute_h
            # computes r from norm_acc.
            r_placeholder = torch.empty(split_k * M, 1, dtype=acc_dtype, device=dev)

            ct.launch(
                stream,
                (math.ceil(M / tm), split_k),
                _ct_proj_rms_fwd_kernel,
                (x, weight, proj_acc, norm_acc, r_placeholder, M, N, K, eps, tm, tn, tk, split_k),
            )
        else:
            from types import SimpleNamespace

            configs = [SimpleNamespace(**c) for c in _proj_rms_fwd_autotune_configs(N)]
            configs = [cfg for cfg in configs if cfg.TILE_K <= K and M % cfg.TILE_M == 0]
            if len(configs) == 0:
                tm, tn, tk, split_k = _default_proj_rms_fwd_config(M, K, TILE_N)
                proj_acc = torch.empty(split_k * M, N, dtype=acc_dtype, device=dev)
                norm_acc = torch.empty(split_k * M, 1, dtype=acc_dtype, device=dev)
                # Signature placeholder for the cuTile kernel; not read.
                r_placeholder = torch.empty(split_k * M, 1, dtype=acc_dtype, device=dev)
                ct.launch(
                    stream,
                    (math.ceil(M / tm), split_k),
                    _ct_proj_rms_fwd_kernel,
                    (
                        x,
                        weight,
                        proj_acc,
                        norm_acc,
                        r_placeholder,
                        M,
                        N,
                        K,
                        eps,
                        tm,
                        tn,
                        tk,
                        split_k,
                    ),
                )
            else:
                mx_split_k = max(cfg.SPLIT_K for cfg in configs)
                proj_acc = torch.empty(mx_split_k * M, N, dtype=acc_dtype, device=dev)
                norm_acc = torch.empty(mx_split_k * M, 1, dtype=acc_dtype, device=dev)
                # Signature placeholder for autotune launches; not read.
                r_placeholder = torch.empty(mx_split_k * M, 1, dtype=acc_dtype, device=dev)
                tuned = ct_experimental.autotune_launch(
                    stream,
                    grid_fn=lambda cfg: (math.ceil(M / cfg.TILE_M), cfg.SPLIT_K),
                    kernel=_ct_proj_rms_fwd_kernel,
                    args_fn=lambda cfg: (
                        x,
                        weight,
                        proj_acc,
                        norm_acc,
                        r_placeholder,
                        M,
                        N,
                        K,
                        eps,
                        cfg.TILE_M,
                        cfg.TILE_N,
                        cfg.TILE_K,
                        cfg.SPLIT_K,
                    ),
                    search_space=configs,
                )
                best = tuned.tuned_config
                _proj_rms_fwd_best_cfg[cache_key] = (
                    best.TILE_M,
                    best.TILE_N,
                    best.TILE_K,
                    best.SPLIT_K,
                )
                tm, tn, tk, split_k = best.TILE_M, best.TILE_N, best.TILE_K, best.SPLIT_K

                proj_acc = torch.empty(split_k * M, N, dtype=acc_dtype, device=dev)
                norm_acc = torch.empty(split_k * M, 1, dtype=acc_dtype, device=dev)
                # Signature placeholder for the cuTile kernel; not read.
                r_placeholder = torch.empty(split_k * M, 1, dtype=acc_dtype, device=dev)
                ct.launch(
                    stream,
                    (math.ceil(M / tm), split_k),
                    _ct_proj_rms_fwd_kernel,
                    (
                        x,
                        weight,
                        proj_acc,
                        norm_acc,
                        r_placeholder,
                        M,
                        N,
                        K,
                        eps,
                        tm,
                        tn,
                        tk,
                        split_k,
                    ),
                )

        # Launch reduce + compute_h kernel
        return _cutile_reduce_compute_h(
            proj_acc,
            norm_acc,
            bias,
            alpha_pre,
            alpha_post,
            alpha_res,
            n,
            M,
            N,
            K,
            eps,
            compute_h_eps,
            tm,
            TILE_N,
            split_k,
            torch.promote_types(x.dtype, weight.dtype),
            lp_dtype,
            deterministic=deterministic,
        )

    # -- Fused compute_h + proj_rms backward kernels ----------------------------

    @ct.kernel
    def _ct_fused_grad_h_proj_kernel(
        GRAD_H_PRE,  # [M, n]
        GRAD_H_POST,  # [M, n]
        GRAD_H_RES,  # [M, n*n]
        H_PRE,  # [M, n]
        H_POST,  # [M, n]
        PROJ,  # [M, N]
        R,  # [M, 1]
        GRAD_R_EXT,  # [M, 1]
        Alpha_pre,  # [1]
        Alpha_post,  # [1]
        Alpha_res,  # [1]
        GRAD_H,  # [M, TILE_SIZE_N] output
        GRAD_PROJ,  # [M, TILE_SIZE_N] output
        GRAD_R_TOTAL,  # [M, 1] output
        M: int,
        N: int,
        n: ConstInt,
        eps: float,
        compute_h_eps: float,
        TILE_SIZE_M: ConstInt,
        TILE_SIZE_N: ConstInt,
        HAS_GRAD_H_PRE: ConstInt,
        HAS_GRAD_H_POST: ConstInt,
        HAS_GRAD_H_RES: ConstInt,
        HAS_GRAD_R_EXT: ConstInt,
    ):
        """Precompute grad_h, grad_proj, and grad_r_total for downstream backward kernels.

        Grid: (ceil(M / TILE_SIZE_M),).
        """
        tile_m_id = ct.bid(0)

        alpha_pre = ct.load(Alpha_pre, index=(0,), shape=(1,)).item()
        alpha_post = ct.load(Alpha_post, index=(0,), shape=(1,)).item()
        alpha_res = ct.load(Alpha_res, index=(0,), shape=(1,)).item()

        r_tile = ct.load(R, index=(tile_m_id, 0), shape=(TILE_SIZE_M, 1), padding_mode=PAD_ZERO)
        r_tile = ct.astype(r_tile, ct.float32)

        r_eps = r_tile + eps
        inv_r_eps = 1.0 / r_eps
        grad_r_from_h = ct.full((TILE_SIZE_M, 1), 0.0, dtype=ct.float32)

        # Clear the padded columns once inside this kernel.  Valid columns are
        # overwritten by the segment stores below.
        zero_full = ct.full((TILE_SIZE_M, TILE_SIZE_N), 0.0, dtype=ct.float32)
        ct.store(GRAD_H, index=(tile_m_id, 0), tile=zero_full.astype(GRAD_H.dtype))
        ct.store(GRAD_PROJ, index=(tile_m_id, 0), tile=zero_full.astype(GRAD_PROJ.dtype))

        if HAS_GRAD_H_PRE:
            gy_pre = ct.load(
                GRAD_H_PRE, index=(tile_m_id, 0), shape=(TILE_SIZE_M, n), padding_mode=PAD_ZERO
            )
            gy_pre = ct.astype(gy_pre, ct.float32)
        else:
            gy_pre = ct.full((TILE_SIZE_M, n), 0.0, dtype=ct.float32)
        h_pre = ct.load(H_PRE, index=(tile_m_id, 0), shape=(TILE_SIZE_M, n), padding_mode=PAD_ZERO)
        h_pre = ct.astype(h_pre, ct.float32)
        proj_pre = ct.load(
            PROJ, index=(tile_m_id, 0), shape=(TILE_SIZE_M, n), padding_mode=PAD_ZERO
        )
        proj_pre = ct.astype(proj_pre, ct.float32)
        sigmoid_pre = h_pre - compute_h_eps
        grad_h_pre = gy_pre * sigmoid_pre * (1.0 - sigmoid_pre)
        grad_proj_pre = grad_h_pre * alpha_pre * inv_r_eps
        grad_r_from_h += ct.sum(
            grad_h_pre * proj_pre * alpha_pre * (-inv_r_eps * inv_r_eps), axis=1, keepdims=True
        )
        ct.store(GRAD_H, index=(tile_m_id, 0), tile=grad_h_pre.astype(GRAD_H.dtype))
        ct.store(GRAD_PROJ, index=(tile_m_id, 0), tile=grad_proj_pre.astype(GRAD_PROJ.dtype))

        if HAS_GRAD_H_POST:
            gy_post = ct.load(
                GRAD_H_POST, index=(tile_m_id, 0), shape=(TILE_SIZE_M, n), padding_mode=PAD_ZERO
            )
            gy_post = ct.astype(gy_post, ct.float32)
        else:
            gy_post = ct.full((TILE_SIZE_M, n), 0.0, dtype=ct.float32)
        h_post = ct.load(
            H_POST, index=(tile_m_id, 0), shape=(TILE_SIZE_M, n), padding_mode=PAD_ZERO
        )
        h_post = ct.astype(h_post, ct.float32)
        proj_post = ct.load(
            PROJ, index=(tile_m_id, 1), shape=(TILE_SIZE_M, n), padding_mode=PAD_ZERO
        )
        proj_post = ct.astype(proj_post, ct.float32)
        sigmoid_post = h_post * 0.5
        grad_h_post = gy_post * sigmoid_post * (1.0 - sigmoid_post) * 2.0
        grad_proj_post = grad_h_post * alpha_post * inv_r_eps
        grad_r_from_h += ct.sum(
            grad_h_post * proj_post * alpha_post * (-inv_r_eps * inv_r_eps), axis=1, keepdims=True
        )
        ct.store(GRAD_H, index=(tile_m_id, 1), tile=grad_h_post.astype(GRAD_H.dtype))
        ct.store(GRAD_PROJ, index=(tile_m_id, 1), tile=grad_proj_post.astype(GRAD_PROJ.dtype))

        for res_chunk in ct.static_iter(range(n)):
            if HAS_GRAD_H_RES:
                grad_h_res = ct.load(
                    GRAD_H_RES,
                    index=(tile_m_id, res_chunk),
                    shape=(TILE_SIZE_M, n),
                    padding_mode=PAD_ZERO,
                )
                grad_h_res = ct.astype(grad_h_res, ct.float32)
            else:
                grad_h_res = ct.full((TILE_SIZE_M, n), 0.0, dtype=ct.float32)
            proj_res = ct.load(
                PROJ,
                index=(tile_m_id, 2 + res_chunk),
                shape=(TILE_SIZE_M, n),
                padding_mode=PAD_ZERO,
            )
            proj_res = ct.astype(proj_res, ct.float32)
            grad_proj_res = grad_h_res * alpha_res * inv_r_eps
            grad_r_from_h += ct.sum(
                grad_h_res * proj_res * alpha_res * (-inv_r_eps * inv_r_eps), axis=1, keepdims=True
            )
            ct.store(GRAD_H, index=(tile_m_id, 2 + res_chunk), tile=grad_h_res.astype(GRAD_H.dtype))
            ct.store(
                GRAD_PROJ,
                index=(tile_m_id, 2 + res_chunk),
                tile=grad_proj_res.astype(GRAD_PROJ.dtype),
            )

        if HAS_GRAD_R_EXT:
            grad_r_ext_tile = ct.load(
                GRAD_R_EXT, index=(tile_m_id, 0), shape=(TILE_SIZE_M, 1), padding_mode=PAD_ZERO
            )
            grad_r_ext_tile = ct.astype(grad_r_ext_tile, ct.float32)
        else:
            grad_r_ext_tile = ct.full((TILE_SIZE_M, 1), 0.0, dtype=ct.float32)
        grad_r_total = grad_r_from_h + grad_r_ext_tile

        ct.store(GRAD_R_TOTAL, index=(tile_m_id, 0), tile=grad_r_total.astype(GRAD_R_TOTAL.dtype))

    @ct.kernel(occupancy=2)
    def _ct_fused_grad_x_weight_kernel(
        X,  # [M, K]
        WEIGHT,  # [N, K]
        GRAD_PROJ,  # [M, TILE_SIZE_N] precomputed
        GRAD_R_TOTAL,  # [M, 1] precomputed
        R,  # [M, 1]
        GRAD_X,  # [M, K] output
        GRAD_WEIGHT,  # [M_SPLITS, N, K] output (per-split partial sums)
        M: int,
        N: int,
        K: int,
        TILE_SIZE_M: ConstInt,
        TILE_SIZE_N: ConstInt,
        TILE_SIZE_K: ConstInt,
        ACCUMULATE: ConstInt,
    ):
        """Compute grad_x and grad_weight simultaneously.

        Grid: (ceil(K / TILE_SIZE_K), M_SPLITS); M_SPLITS must divide the
        number of M-tiles. Each block handles one K-tile and loops over its
        contiguous share of the M-tiles. Per M-tile: computes and stores
        grad_x, accumulates grad_weight; each split stores its grad_weight
        partial sum to GRAD_WEIGHT[split] for the host to reduce.
        With ACCUMULATE, grad_x is added (in fp32) to the values already in GRAD_X.
        """
        tile_k_id = ct.bid(0)
        split = ct.bid(1)
        tiles_per_split = ct.cdiv(M, TILE_SIZE_M) // ct.num_blocks(1)
        first_tile = split * tiles_per_split

        # Load weight tile once — only depends on K-tile
        weight_tile = ct.load(
            WEIGHT, index=(0, tile_k_id), shape=(TILE_SIZE_N, TILE_SIZE_K), padding_mode=PAD_ZERO
        )

        acc_grad_weight = ct.full((TILE_SIZE_K, TILE_SIZE_N), 0.0, dtype=ct.float32)

        for i in range(tiles_per_split):
            tile_m_id = first_tile + i
            # Issue the two [TILE_SIZE_M, TILE_SIZE_K] streams first: the loop is
            # latency-bound, and loading the old grad_x next to the store (after
            # the MMA) left the accumulating launch ~25% slower than the plain one.
            x_tile = ct.load(
                X,
                index=(tile_m_id, tile_k_id),
                shape=(TILE_SIZE_M, TILE_SIZE_K),
                padding_mode=PAD_ZERO,
            )
            if ACCUMULATE:
                grad_x_prev = ct.load(
                    GRAD_X,
                    index=(tile_m_id, tile_k_id),
                    shape=(TILE_SIZE_M, TILE_SIZE_K),
                    padding_mode=PAD_ZERO,
                )
            grad_proj_tile = ct.load(
                GRAD_PROJ,
                index=(tile_m_id, 0),
                shape=(TILE_SIZE_M, TILE_SIZE_N),
                padding_mode=PAD_ZERO,
            )
            grad_r_total = ct.load(
                GRAD_R_TOTAL, index=(tile_m_id, 0), shape=(TILE_SIZE_M, 1), padding_mode=PAD_ZERO
            )
            r_tile = ct.load(R, index=(tile_m_id, 0), shape=(TILE_SIZE_M, 1), padding_mode=PAD_ZERO)
            r_tile = ct.astype(r_tile, ct.float32)

            # grad_x = grad_proj @ weight + grad_r_total * x / (r * K) [+ grad_x_prev]
            inv_rK = 1.0 / (r_tile * K)
            acc_grad_x = (grad_r_total * inv_rK) * ct.astype(x_tile, ct.float32)
            if ACCUMULATE:
                acc_grad_x = acc_grad_x + ct.astype(grad_x_prev, ct.float32)
            acc_grad_x = ct.mma(
                grad_proj_tile.astype(ct.tfloat32), weight_tile.astype(ct.tfloat32), acc=acc_grad_x
            )
            ct.store(GRAD_X, index=(tile_m_id, tile_k_id), tile=acc_grad_x.astype(GRAD_X.dtype))

            # Accumulate grad_weight += x.T @ grad_proj
            acc_grad_weight = ct.mma(
                x_tile.transpose().astype(ct.tfloat32),
                grad_proj_tile.astype(ct.tfloat32),
                acc=acc_grad_weight,
            )

        ct.store(
            GRAD_WEIGHT,
            index=(split, 0, tile_k_id),
            tile=ct.reshape(acc_grad_weight.transpose(), (1, TILE_SIZE_N, TILE_SIZE_K)).astype(
                GRAD_WEIGHT.dtype
            ),
        )

    @ct.kernel
    def _ct_scalar_grads_partials_kernel(
        GRAD_H,  # [M, TILE_SIZE_N] precomputed
        PROJ,  # [M, N]
        R,  # [M, 1]
        GRAD_ALPHA_PRE_PARTIALS,  # [num_m_blocks, 1] output
        GRAD_ALPHA_POST_PARTIALS,  # [num_m_blocks, 1] output
        GRAD_ALPHA_RES_PARTIALS,  # [num_m_blocks, 1] output
        GRAD_BIAS_PARTIALS,  # [num_m_blocks, TILE_SIZE_N] output
        M: int,
        N: int,
        n: int,
        eps: float,
        TILE_SIZE_M: ConstInt,
        TILE_SIZE_N: ConstInt,
    ):
        """Compute per-M-tile scalar-gradient partials.

        Grid: (ceil(M / TILE_SIZE_M),).  Each block processes one M-tile.
        """
        bid_m = ct.bid(0)

        offsets = ct.arange(TILE_SIZE_N, dtype=ct.int32)
        one = ct.full((TILE_SIZE_N,), 1.0, dtype=ct.float32)
        zero = ct.full((TILE_SIZE_N,), 0.0, dtype=ct.float32)
        mask_pre = ct.where(ct.less(offsets, n), one, zero)
        mask_post = ct.where(ct.less(offsets, 2 * n), one, zero) - mask_pre
        mask_res = one - mask_pre - mask_post

        mask_pre_2d = ct.reshape(mask_pre, (1, TILE_SIZE_N))
        mask_post_2d = ct.reshape(mask_post, (1, TILE_SIZE_N))
        mask_res_2d = ct.reshape(mask_res, (1, TILE_SIZE_N))

        grad_h = ct.load(
            GRAD_H, index=(bid_m, 0), shape=(TILE_SIZE_M, TILE_SIZE_N), padding_mode=PAD_ZERO
        )
        proj_tile = ct.load(
            PROJ, index=(bid_m, 0), shape=(TILE_SIZE_M, TILE_SIZE_N), padding_mode=PAD_ZERO
        )
        proj_tile = ct.astype(proj_tile, ct.float32)
        r_tile = ct.load(R, index=(bid_m, 0), shape=(TILE_SIZE_M, 1), padding_mode=PAD_ZERO)
        r_tile = ct.astype(r_tile, ct.float32)

        r_eps = r_tile + eps
        inv_r_eps = 1.0 / r_eps

        ga_all = grad_h * proj_tile * inv_r_eps
        ga_pre = ct.reshape(ct.sum(ga_all * mask_pre_2d), (1, 1))
        ga_post = ct.reshape(ct.sum(ga_all * mask_post_2d), (1, 1))
        ga_res = ct.reshape(ct.sum(ga_all * mask_res_2d), (1, 1))
        partial_gb = ct.sum(grad_h, axis=0, keepdims=False)
        ct.store(
            GRAD_ALPHA_PRE_PARTIALS,
            index=(bid_m, 0),
            tile=ga_pre.astype(GRAD_ALPHA_PRE_PARTIALS.dtype),
        )
        ct.store(
            GRAD_ALPHA_POST_PARTIALS,
            index=(bid_m, 0),
            tile=ga_post.astype(GRAD_ALPHA_POST_PARTIALS.dtype),
        )
        ct.store(
            GRAD_ALPHA_RES_PARTIALS,
            index=(bid_m, 0),
            tile=ga_res.astype(GRAD_ALPHA_RES_PARTIALS.dtype),
        )
        ct.store(
            GRAD_BIAS_PARTIALS,
            index=(bid_m, 0),
            tile=ct.reshape(partial_gb, (1, TILE_SIZE_N)).astype(GRAD_BIAS_PARTIALS.dtype),
        )

    @ct.kernel
    def _ct_scalar_grads_reduce_kernel(
        GRAD_ALPHA_PRE_PARTIALS,  # [num_m_blocks, 1]
        GRAD_ALPHA_POST_PARTIALS,  # [num_m_blocks, 1]
        GRAD_ALPHA_RES_PARTIALS,  # [num_m_blocks, 1]
        GRAD_BIAS_PARTIALS,  # [num_m_blocks, TILE_SIZE_N]
        GRAD_ALPHA_PRE,  # [1, 1] output
        GRAD_ALPHA_POST,  # [1, 1] output
        GRAD_ALPHA_RES,  # [1, 1] output
        GRAD_BIAS,  # [1, TILE_SIZE_N] output
        NUM_M_BLOCKS: int,
        TILE_SIZE_N: ConstInt,
    ):
        """Reduce scalar-gradient partials and write final dtype outputs."""
        acc_pre = ct.full((1, 1), 0.0, dtype=ct.float32)
        acc_post = ct.full((1, 1), 0.0, dtype=ct.float32)
        acc_res = ct.full((1, 1), 0.0, dtype=ct.float32)
        acc_bias = ct.full((1, TILE_SIZE_N), 0.0, dtype=ct.float32)

        for bid_m in range(NUM_M_BLOCKS):
            acc_pre += ct.load(
                GRAD_ALPHA_PRE_PARTIALS, index=(bid_m, 0), shape=(1, 1), padding_mode=PAD_ZERO
            ).astype(ct.float32)
            acc_post += ct.load(
                GRAD_ALPHA_POST_PARTIALS, index=(bid_m, 0), shape=(1, 1), padding_mode=PAD_ZERO
            ).astype(ct.float32)
            acc_res += ct.load(
                GRAD_ALPHA_RES_PARTIALS, index=(bid_m, 0), shape=(1, 1), padding_mode=PAD_ZERO
            ).astype(ct.float32)
            acc_bias += ct.load(
                GRAD_BIAS_PARTIALS, index=(bid_m, 0), shape=(1, TILE_SIZE_N), padding_mode=PAD_ZERO
            ).astype(ct.float32)

        ct.store(GRAD_ALPHA_PRE, index=(0, 0), tile=acc_pre.astype(GRAD_ALPHA_PRE.dtype))
        ct.store(GRAD_ALPHA_POST, index=(0, 0), tile=acc_post.astype(GRAD_ALPHA_POST.dtype))
        ct.store(GRAD_ALPHA_RES, index=(0, 0), tile=acc_res.astype(GRAD_ALPHA_RES.dtype))
        ct.store(GRAD_BIAS, index=(0, 0), tile=acc_bias.astype(GRAD_BIAS.dtype))

    @ct.kernel
    def _ct_fused_compute_h_proj_rms_bwd_small_k_kernel(
        X,  # [M, K]
        WEIGHT,  # [N, K]
        GRAD_PROJ,  # [M, TILE_N] precomputed
        GRAD_R_TOTAL,  # [M, 1] precomputed
        R,  # [M, 1]
        GRAD_X,  # [M, K] output
        GRAD_WEIGHT,  # [N, K] output
        M: int,
        N: int,
        K: int,
        TILE_N_SIZE: ConstInt,
        ACCUMULATE: ConstInt,
    ):
        """Fused backward (small K path) with work-stealing.

        Grid: (num_sms, 2).
        bid(1)==0: grad_weight via work-stealing over K-tiles, loops M.
        bid(1)==1: grad_x via work-stealing over (M×K) tiles; with ACCUMULATE,
        added (in fp32) to the values already in GRAD_X.
        Scalar gradients are computed by the separate partial/reduce kernels.
        """
        zero_pad = ct.PaddingMode.ZERO

        TILE_DB_SIZE_M = 128
        TILE_DB_SIZE_K = 64
        NUM_M_TILES = ct.cdiv(M, TILE_DB_SIZE_M)
        NUM_K_TILES = ct.cdiv(K, TILE_DB_SIZE_K)

        if ct.bid(1) == 0:
            # --- grad_weight path ---
            for tile_id in range(ct.bid(0), NUM_K_TILES, ct.num_blocks(0)):
                accumulator_db = ct.full((TILE_DB_SIZE_K, TILE_N_SIZE), 0.0, dtype=ct.float32)
                for m_tile in range(NUM_M_TILES):
                    x_tile = ct.load(
                        X,
                        index=(m_tile, tile_id),
                        shape=(TILE_DB_SIZE_M, TILE_DB_SIZE_K),
                        padding_mode=zero_pad,
                    )
                    grad_proj_tile = ct.load(
                        GRAD_PROJ,
                        index=(m_tile, 0),
                        shape=(TILE_DB_SIZE_M, TILE_N_SIZE),
                        padding_mode=zero_pad,
                    )

                    accumulator_db = ct.mma(
                        x_tile.transpose().astype(ct.tfloat32),
                        grad_proj_tile.astype(ct.tfloat32),
                        acc=accumulator_db,
                    )

                ct.store(
                    GRAD_WEIGHT,
                    index=(0, tile_id),
                    tile=accumulator_db.transpose().astype(GRAD_WEIGHT.dtype),
                    allow_tma=False,
                )

        TILE_DA_SIZE_M = 128
        TILE_DA_SIZE_K = 256
        NUM_DA_TILES = ct.cdiv(M, TILE_DA_SIZE_M) * ct.cdiv(K, TILE_DA_SIZE_K)
        NUM_DA_K_TILES = ct.cdiv(K, TILE_DA_SIZE_K)

        if ct.bid(1) == 1:
            # --- grad_x path ---
            for tile_id in range(ct.bid(0), NUM_DA_TILES, ct.num_blocks(0)):
                b_tile_idx = tile_id % NUM_DA_K_TILES
                dd_tile_idx = tile_id // NUM_DA_K_TILES

                grad_proj_tile = ct.load(
                    GRAD_PROJ,
                    index=(dd_tile_idx, 0),
                    shape=(TILE_DA_SIZE_M, TILE_N_SIZE),
                    padding_mode=zero_pad,
                )
                grad_r_total = ct.load(
                    GRAD_R_TOTAL,
                    index=(dd_tile_idx, 0),
                    shape=(TILE_DA_SIZE_M, 1),
                    padding_mode=zero_pad,
                )
                r_tile = ct.load(
                    R, index=(dd_tile_idx, 0), shape=(TILE_DA_SIZE_M, 1), padding_mode=zero_pad
                )
                r_tile = ct.astype(r_tile, ct.float32)

                x_tile = ct.load(
                    X,
                    index=(dd_tile_idx, b_tile_idx),
                    shape=(TILE_DA_SIZE_M, TILE_DA_SIZE_K),
                    padding_mode=zero_pad,
                )
                inv_rK = 1.0 / (r_tile * K)
                accumulator_da = (grad_r_total * inv_rK) * ct.astype(x_tile, ct.float32)

                weight_tile = ct.load(
                    WEIGHT,
                    index=(0, b_tile_idx),
                    shape=(TILE_N_SIZE, TILE_DA_SIZE_K),
                    padding_mode=zero_pad,
                )
                accumulator_da = ct.mma(
                    grad_proj_tile.astype(ct.tfloat32),
                    weight_tile.astype(ct.tfloat32),
                    acc=accumulator_da,
                )
                if ACCUMULATE:
                    grad_x_prev = ct.load(
                        GRAD_X,
                        index=(dd_tile_idx, b_tile_idx),
                        shape=(TILE_DA_SIZE_M, TILE_DA_SIZE_K),
                        padding_mode=zero_pad,
                    )
                    grad_x_sum = accumulator_da + ct.astype(grad_x_prev, ct.float32)
                    ct.store(
                        GRAD_X,
                        index=(dd_tile_idx, b_tile_idx),
                        tile=grad_x_sum.astype(GRAD_X.dtype),
                    )
                else:
                    ct.store(
                        GRAD_X,
                        index=(dd_tile_idx, b_tile_idx),
                        tile=accumulator_da.astype(GRAD_X.dtype),
                    )

    def _fused_grad_x_weight_m_splits(M: int, tile_m: int, max_splits: int = 4) -> int:
        """Largest power-of-two M-split count <= ``max_splits`` dividing the M-tiles.

        With one block per K-tile the grid is too small to cover the SMs (224
        blocks for K=28672), so the M loop is split across the grid's second
        axis. Every split must own the same whole number of M-tiles.
        """
        num_m_tiles = math.ceil(M / tile_m)
        splits = max_splits
        while splits > 1 and num_m_tiles % splits != 0:
            splits //= 2
        return splits

    def _fused_grad_x_weight_autotune_configs(M, N):
        """Autotune search space for fused grad_x + grad_weight kernel."""
        TILE_N = _next_power_of_2(N)
        tile_ms = (32, 64, 128)
        tile_ks = (32, 64, 128, 256)
        for tile_m in tile_ms:
            for tile_k in tile_ks:
                for splits in sorted({1, _fused_grad_x_weight_m_splits(M, tile_m)}):
                    yield {
                        "TILE_SIZE_M": tile_m,
                        "TILE_SIZE_N": TILE_N,
                        "TILE_SIZE_K": tile_k,
                        "M_SPLITS": splits,
                    }

    _fused_grad_x_weight_best_cfg: dict = {}

    def _cutile_fused_compute_h_proj_rms_bwd(
        x: Tensor,
        weight: Tensor,
        grad_h_pre: Tensor,
        grad_h_post: Tensor,
        grad_h_res: Tensor,
        h_pre: Tensor,
        h_post: Tensor,
        h_res: Tensor,
        proj: Tensor,
        r: Tensor,
        grad_r_ext: Tensor,
        alpha_pre: Tensor,
        alpha_post: Tensor,
        alpha_res: Tensor,
        bias: Tensor,
        n: int,
        eps: float,
        compute_h_eps: float,
        grad_x_out: Optional[Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Fused compute_h + proj_rms backward.

        When ``grad_x_out`` is given, grad_x is accumulated into it in place
        (fp32 add, one rounding) and it is returned as ``grad_x``.

        Returns:
            grad_x: [M, K]
            grad_weight: [N, K]
            grad_alpha_pre: [1]
            grad_alpha_post: [1]
            grad_alpha_res: [1]
            grad_bias: [N]
        """
        M, K = x.shape
        N = weight.shape[0]
        TILE_N = _next_power_of_2(N)
        assert TILE_N <= 256, f"TILE_SIZE_N too large: {TILE_N}"
        dev = x.device
        stream = torch.cuda.current_stream()

        accumulate = grad_x_out is not None
        if accumulate:
            grad_x = _check_accumulation_target(grad_x_out, (M, K), x.dtype)
        else:
            grad_x = torch.empty_like(x)
        grad_weight = torch.empty_like(weight)
        has_grad_r_ext = grad_r_ext is not None
        has_grad_r_ext_flag = int(has_grad_r_ext)
        grad_r_ext_arg = grad_r_ext if has_grad_r_ext else r
        has_grad_h_pre = grad_h_pre is not None
        has_grad_h_post = grad_h_post is not None
        has_grad_h_res = grad_h_res is not None
        grad_h_pre_arg = grad_h_pre if has_grad_h_pre else h_pre
        grad_h_post_arg = grad_h_post if has_grad_h_post else h_post
        grad_h_res_arg = grad_h_res if has_grad_h_res else h_res

        # 0. Precompute grad_h, grad_proj, grad_r_total
        grad_h_buf = torch.empty(M, TILE_N, dtype=torch.float32, device=dev)
        grad_proj_buf = torch.empty(M, TILE_N, dtype=torch.float32, device=dev)
        grad_r_total_buf = torch.empty(M, 1, dtype=torch.float32, device=dev)

        tile_m_precomp = _default_tile_m(M)
        ct.launch(
            stream,
            (math.ceil(M / tile_m_precomp),),
            _ct_fused_grad_h_proj_kernel,
            (
                grad_h_pre_arg,
                grad_h_post_arg,
                grad_h_res_arg,
                h_pre,
                h_post,
                proj,
                r,
                grad_r_ext_arg,
                alpha_pre,
                alpha_post,
                alpha_res,
                grad_h_buf,
                grad_proj_buf,
                grad_r_total_buf,
                M,
                N,
                n,
                eps,
                compute_h_eps,
                tile_m_precomp,
                TILE_N,
                int(has_grad_h_pre),
                int(has_grad_h_post),
                int(has_grad_h_res),
                has_grad_r_ext_flag,
            ),
        )

        if K >= 8192:
            # 1. Fused grad_x + grad_weight kernel — 2D grid (K-tiles, M-splits), loops M
            def launch_grad_x_weight(tm, tn, tk, splits, grad_x_dst):
                # One split writes grad_weight directly; more splits write fp32
                # partials that are summed below in a fixed order (deterministic).
                if splits == 1:
                    grad_weight_dst = grad_weight.view(1, N, K)
                else:
                    grad_weight_dst = torch.empty(splits, N, K, dtype=torch.float32, device=dev)
                ct.launch(
                    stream,
                    (math.ceil(K / tk), splits),
                    _ct_fused_grad_x_weight_kernel,
                    (
                        x,
                        weight,
                        grad_proj_buf,
                        grad_r_total_buf,
                        r,
                        grad_x_dst,
                        grad_weight_dst,
                        M,
                        N,
                        K,
                        tm,
                        tn,
                        tk,
                        int(accumulate),
                    ),
                )
                return grad_weight_dst

            cache_key = ('grad_x_weight', M, N, K)
            autotune = _cutile_autotune_enabled(deterministic)
            cached = _fused_grad_x_weight_best_cfg.get(cache_key) if autotune else None

            if cached is None and autotune:
                from types import SimpleNamespace

                configs = [
                    SimpleNamespace(**c) for c in _fused_grad_x_weight_autotune_configs(M, N)
                ]
                # Autotuning launches every config; an accumulating launch must run
                # exactly once on the real buffer, so tune against a scratch copy.
                grad_x_tune = torch.empty_like(grad_x) if accumulate else grad_x
                tuned = ct_experimental.autotune_launch(
                    stream,
                    grid_fn=lambda cfg: (math.ceil(K / cfg.TILE_SIZE_K), cfg.M_SPLITS),
                    kernel=_ct_fused_grad_x_weight_kernel,
                    args_fn=lambda cfg: (
                        x,
                        weight,
                        grad_proj_buf,
                        grad_r_total_buf,
                        r,
                        grad_x_tune,
                        torch.empty(cfg.M_SPLITS, N, K, dtype=torch.float32, device=dev),
                        M,
                        N,
                        K,
                        cfg.TILE_SIZE_M,
                        cfg.TILE_SIZE_N,
                        cfg.TILE_SIZE_K,
                        int(accumulate),
                    ),
                    search_space=configs,
                )
                best = tuned.tuned_config
                cached = (best.TILE_SIZE_M, best.TILE_SIZE_N, best.TILE_SIZE_K, best.M_SPLITS)
                _fused_grad_x_weight_best_cfg[cache_key] = cached
            if cached is None:
                # Best on GB200 at the DSv4 shape (M=4096, K=28672) with and without
                # ACCUMULATE: 206 -> 91 us plain, 253 -> 157 us accumulating, versus
                # the former single-split (128, 128) default.
                tm = 64
                cached = (tm, TILE_N, 128, _fused_grad_x_weight_m_splits(M, tm))
            grad_weight_dst = launch_grad_x_weight(*cached, grad_x)
            if grad_weight_dst.shape[0] > 1:
                if grad_weight.dtype == torch.float32:
                    torch.sum(grad_weight_dst, dim=0, out=grad_weight)
                else:
                    grad_weight.copy_(grad_weight_dst.sum(dim=0))
        else:
            num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
            ct.launch(
                stream,
                (num_sms, 2, 1),
                _ct_fused_compute_h_proj_rms_bwd_small_k_kernel,
                (
                    x,
                    weight,
                    grad_proj_buf,
                    grad_r_total_buf,
                    r,
                    grad_x,
                    grad_weight,
                    M,
                    N,
                    K,
                    TILE_N,
                    int(accumulate),
                ),
            )

        # 2. Separate lightweight kernel for scalar gradients (grad_alpha, grad_bias)
        tile_m_scalar = min(128, M)
        num_m_blocks = math.ceil(M / tile_m_scalar)
        grad_alpha_pre_partials = torch.empty(num_m_blocks, 1, dtype=torch.float32, device=dev)
        grad_alpha_post_partials = torch.empty(num_m_blocks, 1, dtype=torch.float32, device=dev)
        grad_alpha_res_partials = torch.empty(num_m_blocks, 1, dtype=torch.float32, device=dev)
        grad_bias_partials = torch.empty(num_m_blocks, TILE_N, dtype=torch.float32, device=dev)
        grad_alpha_pre = torch.empty(1, 1, dtype=alpha_pre.dtype, device=dev)
        grad_alpha_post = torch.empty(1, 1, dtype=alpha_post.dtype, device=dev)
        grad_alpha_res = torch.empty(1, 1, dtype=alpha_res.dtype, device=dev)
        grad_bias = torch.empty(1, TILE_N, dtype=bias.dtype, device=dev)

        ct.launch(
            stream,
            (num_m_blocks,),
            _ct_scalar_grads_partials_kernel,
            (
                grad_h_buf,
                proj,
                r,
                grad_alpha_pre_partials,
                grad_alpha_post_partials,
                grad_alpha_res_partials,
                grad_bias_partials,
                M,
                N,
                n,
                eps,
                tile_m_scalar,
                TILE_N,
            ),
        )
        ct.launch(
            stream,
            (1,),
            _ct_scalar_grads_reduce_kernel,
            (
                grad_alpha_pre_partials,
                grad_alpha_post_partials,
                grad_alpha_res_partials,
                grad_bias_partials,
                grad_alpha_pre,
                grad_alpha_post,
                grad_alpha_res,
                grad_bias,
                num_m_blocks,
                TILE_N,
            ),
        )

        return (
            grad_x,
            grad_weight,
            grad_alpha_pre.view_as(alpha_pre),
            grad_alpha_post.view_as(alpha_post),
            grad_alpha_res.view_as(alpha_res),
            grad_bias.view(-1)[:N],
        )


# ============================================================================
# Unified public dispatch
# ============================================================================
# The public fused API chooses the fastest validated backend per operation:
#
#   sinkhorn fwd/bwd:       Triton -> cuTile -> torch
#   h_post_bda fwd/bwd:     Triton -> cuTile -> torch
#   h_aggregate fwd:        Triton -> cuTile -> torch
#   h_aggregate bwd:        cuTile -> torch
#   proj_rms/proj_rms_compute_h: cuTile -> torch
#
# Runtime CUDA launch failures are intentionally not swallowed; after such an
# error the CUDA context may not be safely reusable for fallback work.
# ============================================================================

from megatron.core.transformer.hyper_connection import (
    native_fused_add_3,
    native_h_aggregate,
    native_h_post_bda,
    native_sinkhorn,
)

_BACKEND_INFO_LOGGED: set[str] = set()


def _select_triton_cutile_native(triton_impl, backend: MHCBackend) -> str:
    if triton_impl is not None:
        return "triton"
    if _backend_uses_cutile(backend):
        return "cutile"
    return "native"


def _mhc_backend_status(backend: MHCBackend = "auto") -> Tuple[str, bool]:
    """Return backend description and whether every backend is native."""
    _validate_mhc_backend(backend)
    sinkhorn = _select_triton_cutile_native(_get_triton_sinkhorn(backend), backend)
    h_aggregate_fwd = _select_triton_cutile_native(_get_triton_h_aggregate_fwd(backend), backend)
    h_aggregate_bwd = "cutile" if _backend_uses_cutile(backend) else "native"
    h_post_bda_fwd = _select_triton_cutile_native(_get_triton_h_post_bda_fwd(backend), backend)
    h_post_bda_bwd = _select_triton_cutile_native(_get_triton_h_post_bda_bwd(backend), backend)
    proj_rms_compute_h = "cutile" if _backend_uses_cutile(backend) else "native"
    selected = (
        sinkhorn,
        h_aggregate_fwd,
        h_aggregate_bwd,
        h_post_bda_fwd,
        h_post_bda_bwd,
        proj_rms_compute_h,
    )
    message = (
        f"policy={backend}; "
        f"sinkhorn={sinkhorn}; "
        f"h_aggregate=fwd:{h_aggregate_fwd},bwd:{h_aggregate_bwd}; "
        f"h_post_bda=fwd:{h_post_bda_fwd},bwd:{h_post_bda_bwd}; "
        f"proj_rms_compute_h={proj_rms_compute_h}"
    )
    return message, all(backend == "native" for backend in selected)


def _mhc_backend_selection(backend: MHCBackend = "auto") -> str:
    """Return a concise description of the selected mHC fused backends."""
    message, _ = _mhc_backend_status(backend)
    return message


def log_fused_mhc_backend_once(backend: MHCBackend = "auto") -> None:
    """Log each configured fused mHC backend policy once per process."""
    if backend in _BACKEND_INFO_LOGGED:
        return
    backend_selection, all_native = _mhc_backend_status(backend)
    _BACKEND_INFO_LOGGED.add(backend)
    log_single_rank(
        logger,
        logging.WARNING if all_native and backend == "auto" else logging.INFO,
        f"[mHC] fused backend selection: {backend_selection}",
    )
    if all_native and backend == "auto" and safe_get_rank() == 0:
        warnings.warn(
            "[mHC] No accelerated mHC backend is available; falling back to native torch "
            "implementations. The fallback is functionally equivalent, but may not provide "
            "the performance benefits of fused mHC backends.",
            UserWarning,
            stacklevel=2,
        )


def fused_add_3(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """Add three tensors using the native torch.compile-backed implementation."""
    return native_fused_add_3(a, b, c)


def _get_triton_sinkhorn(backend: MHCBackend = "auto"):
    if not _backend_uses_triton(backend):
        return None
    return _TRITON_IMPLS["sinkhorn"]


def _get_triton_h_aggregate_fwd(backend: MHCBackend = "auto"):
    if not _backend_uses_triton(backend):
        return None
    return _TRITON_IMPLS["h_aggregate_fwd"]


def _get_triton_h_post_bda_fwd(backend: MHCBackend = "auto"):
    if not _backend_uses_triton(backend):
        return None
    return _TRITON_IMPLS["h_post_bda_fwd"]


def _get_triton_h_post_bda_bwd(backend: MHCBackend = "auto"):
    if not _backend_uses_triton(backend):
        return None
    return _TRITON_IMPLS["h_post_bda_bwd"]


def _torch_h_aggregate_bwd(grad_output: Tensor, x: Tensor, h_pre: Tensor) -> Tuple[Tensor, Tensor]:
    grad_output_expanded = grad_output.unsqueeze(2)
    grad_x = grad_output_expanded * h_pre.unsqueeze(-1)
    # Upcast both operands before the product. torch.sum already accumulates a
    # bf16 input in fp32, so `dtype=torch.float32` alone would change nothing --
    # what costs accuracy is rounding each go*x product to bf16 before a reduction
    # spanning the whole hidden dimension (the cuTile kernel's comment puts the
    # result at ~3x noisier). _ct_h_agg_bwd_kernel and
    # NativeHAggregateInto.backward upcast for the same reason, and this fallback
    # is reachable whenever cuTile is absent -- including Triton-present builds --
    # so it has to agree with them.
    #
    # Compatibility note: this function is also FusedHAggregate.backward, which
    # use_fused_mhc has selected since before this change, so --use-fused-mhc runs
    # on a cuTile-less stack get a different (less noisy) grad_h than prior
    # releases and will not reproduce their loss curves. No functional case sets
    # --use-fused-mhc, so no golden value flags it; a mismatch on such a run is
    # expected and attributable here.
    #
    # This does allocate fp32 temporaries, and a batched matmul would avoid them
    # by accumulating bf16 products in fp32 registers. Not taken: the precision of
    # that form depends on torch.backends.cuda.matmul.allow_bf16_reduced_precision
    # _reduction, a global the caller can flip, and grad_h feeds the residual
    # mixing coefficients where the error compounds across every layer.
    grad_h = torch.sum(grad_output_expanded.float() * x.float(), dim=-1)
    return grad_x.to(dtype=x.dtype), grad_h.to(dtype=h_pre.dtype)


@torch.compile
def _torch_h_post_bda_bwd(
    grad_output: Tensor,
    h_res: Tensor,
    original_residual: Tensor,
    h_post: Tensor,
    x: Tensor,
    bias: Optional[Tensor],
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
    s, b, n, C = original_residual.shape
    sb = s * b
    go = grad_output.reshape(sb, n, C)
    hr = h_res.reshape(sb, n, n)
    orig = original_residual.reshape(sb, n, C)
    hp = h_post.reshape(sb, n)
    x_flat = x.reshape(sb, C)

    g_hr = torch.bmm(orig, go.transpose(1, 2)).view(s, b, n, n)
    g_res = torch.bmm(hr, go).view(s, b, n, C)
    g_x = torch.sum(go * hp.unsqueeze(-1), dim=1).view(s, b, C)
    xb = x_flat if bias is None else x_flat + bias.view(1, C)
    g_hp = torch.sum(go * xb.unsqueeze(1), dim=2).view(s, b, n)
    g_bias = g_x.reshape(sb, C).sum(dim=0).to(dtype=bias.dtype) if bias is not None else None
    return (
        g_hr.to(dtype=h_res.dtype),
        g_res.to(dtype=original_residual.dtype),
        g_hp.to(dtype=h_post.dtype),
        g_x.to(dtype=x.dtype),
        g_bias,
    )


@torch.compile
def _torch_proj_rms_compute_h(
    x: Tensor,
    weight: Tensor,
    alpha_pre: Tensor,
    alpha_post: Tensor,
    alpha_res: Tensor,
    bias: Tensor,
    n: int,
    eps: float,
    compute_h_eps: float = 1e-6,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    # compute_mappings() hands us activations in the activation dtype while the
    # mapping parameters are keep_in_fp32, so matmul would reject the pair.
    # Compute in the wider of the two, matching the unfused path's fp32 upcast
    # without letting a lower-precision parameter downcast the activations.
    x = x.to(torch.promote_types(x.dtype, weight.dtype))
    proj = torch.matmul(x, weight.t())
    r = x.norm(dim=-1, keepdim=True) / math.sqrt(x.shape[-1])
    alpha = torch.cat(
        [alpha_pre.expand(n), alpha_post.expand(n), alpha_res.expand(weight.shape[0] - 2 * n)],
        dim=-1,
    )
    h = proj * alpha.unsqueeze(0) / (r + eps) + bias.unsqueeze(0)
    h_pre = h[..., :n].sigmoid() + compute_h_eps
    h_post = h[..., n : 2 * n].sigmoid() * 2
    h_res = h[..., 2 * n :]
    return h_pre, h_post, h_res, r


if _CUTILE_AVAILABLE:

    class CutileSinkhornKnopp(torch.autograd.Function):
        """cuTile Sinkhorn-Knopp projection fallback."""

        @staticmethod
        def forward(
            ctx,
            input_logits: Tensor,
            num_iterations: int,
            eps: float = 1e-6,
            out_dtype: Optional[torch.dtype] = None,
            deterministic: bool = False,
        ):
            """Run cuTile Sinkhorn forward and save initial matrix for backward."""
            output, M_init = _cutile_sinkhorn_fwd(
                input_logits, num_iterations, eps, out_dtype, deterministic=deterministic
            )
            ctx.save_for_backward(M_init)
            ctx.num_iterations = num_iterations
            ctx.eps = eps
            ctx.deterministic = deterministic
            return output

        @staticmethod
        def backward(ctx, grad_output):
            """Run cuTile Sinkhorn backward."""
            (M_init,) = ctx.saved_tensors
            grad_input = _cutile_sinkhorn_bwd(
                grad_output, M_init, ctx.num_iterations, ctx.eps, deterministic=ctx.deterministic
            )
            return grad_input, None, None, None, None

    class CutileHAggregate(torch.autograd.Function):
        """cuTile n-stream weighted aggregation."""

        @staticmethod
        def forward(ctx, x: Tensor, h_pre: Tensor):
            """Run cuTile h_aggregate forward."""
            output = _cutile_h_aggregate_fwd(x, h_pre)
            ctx.save_for_backward(x, h_pre)
            return output

        @staticmethod
        def backward(ctx, grad_output):
            """Run cuTile h_aggregate backward."""
            x, h_pre = ctx.saved_tensors
            return _cutile_h_aggregate_bwd(grad_output, x, h_pre)

    class CutileProjRmsComputeH(torch.autograd.Function):
        """cuTile projection + RMS norm + compute_h activations."""

        @staticmethod
        def forward(
            ctx,
            x: Tensor,
            weight: Tensor,
            alpha_pre: Tensor,
            alpha_post: Tensor,
            alpha_res: Tensor,
            bias: Tensor,
            n: int,
            eps: float = 1e-6,
            compute_h_eps: float = 1e-6,
            out_dtype: Optional[torch.dtype] = None,
            grad_sink=None,
            deterministic: bool = False,
        ):
            """Run fused cuTile projection, RMS normalization, and compute_h forward.

            ``out_dtype`` selects the dtype of the returned h_pre/h_post. The
            full-precision values are still saved for backward, which needs
            them for the sigmoid derivatives. ``grad_sink`` is an optional
            ``MHCStreamGradSink`` that receives the x gradient.
            """
            h_pre, h_post, h_res, r, proj_reduced, h_pre_lp, h_post_lp = (
                _cutile_proj_rms_compute_h_fwd(
                    x,
                    weight,
                    bias,
                    alpha_pre,
                    alpha_post,
                    alpha_res,
                    n,
                    eps,
                    compute_h_eps,
                    lp_dtype=out_dtype,
                    deterministic=deterministic,
                )
            )
            ctx.save_for_backward(
                x,
                weight,
                h_pre,
                h_post,
                h_res,
                proj_reduced,
                r,
                alpha_pre,
                alpha_post,
                alpha_res,
                bias,
            )
            ctx.n = n
            ctx.eps = eps
            ctx.compute_h_eps = compute_h_eps
            ctx.grad_sink = grad_sink
            ctx.deterministic = deterministic
            if h_pre_lp is not None:
                # The backward kernel upcasts the incoming h_pre/h_post grads to
                # fp32 on load, so low-precision grads need no cast node either.
                return h_pre_lp, h_post_lp, h_res, r
            return h_pre, h_post, h_res, r

        @staticmethod
        def backward(ctx, grad_h_pre, grad_h_post, grad_h_res, grad_r_ext):
            """Run fused cuTile projection, RMS normalization, and compute_h backward."""
            (
                x,
                weight,
                h_pre,
                h_post,
                h_res,
                proj,
                r,
                alpha_pre,
                alpha_post,
                alpha_res,
                bias_param,
            ) = ctx.saved_tensors

            use_sink, grad_x_out = _claim_grad_sink(ctx.grad_sink, x, ctx.needs_input_grad[0])
            grad_x, grad_weight, grad_ap, grad_apo, grad_ar, grad_bias = (
                _cutile_fused_compute_h_proj_rms_bwd(
                    x,
                    weight,
                    grad_h_pre,
                    grad_h_post,
                    grad_h_res,
                    h_pre,
                    h_post,
                    h_res,
                    proj,
                    r,
                    grad_r_ext,
                    alpha_pre,
                    alpha_post,
                    alpha_res,
                    bias_param,
                    ctx.n,
                    ctx.eps,
                    ctx.compute_h_eps,
                    grad_x_out=grad_x_out,
                    deterministic=ctx.deterministic,
                )
            )
            if use_sink:
                ctx.grad_sink.publish(grad_x)
                grad_x = None

            return (
                grad_x,
                grad_weight,
                grad_ap,
                grad_apo,
                grad_ar,
                grad_bias,
                None,
                None,
                None,
                None,
                None,
                None,
            )


class FusedHAggregate(torch.autograd.Function):
    """H_aggregate dispatched according to the configured backend policy."""

    @staticmethod
    def forward(ctx, x: Tensor, h_pre: Tensor, backend: MHCBackend, grad_sink=None):
        """Run h_aggregate forward using the best available backend."""
        triton_fwd = _get_triton_h_aggregate_fwd(backend)
        if triton_fwd is not None:
            output = triton_fwd(x, h_pre)
        elif _backend_uses_cutile(backend):
            output = _cutile_h_aggregate_fwd(x, h_pre)
        else:
            output = native_h_aggregate(x, h_pre)
        ctx.save_for_backward(x, h_pre)
        ctx.backend = backend
        ctx.grad_sink = grad_sink
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Run h_aggregate backward using the best available backend."""
        x, h_pre = ctx.saved_tensors
        grad_x, grad_h_pre = _h_aggregate_bwd(ctx, grad_output, x, h_pre)
        return grad_x, grad_h_pre, None, None


def _h_aggregate_bwd(ctx, grad_output: Tensor, x: Tensor, h_pre: Tensor):
    """Shared backward of the h_aggregate Functions, with optional dX sink."""
    if not _backend_uses_cutile(ctx.backend):
        # The torch fallback cannot accumulate in place; it returns dX through
        # autograd and BroadcastTensorFused adds it to the sink buffer.
        return _torch_h_aggregate_bwd(grad_output, x, h_pre)
    use_sink, gx_out = _claim_grad_sink(ctx.grad_sink, x, ctx.needs_input_grad[0])
    sink_kwargs = {} if gx_out is None else {"gx_out": gx_out}
    grad_x, grad_h_pre = _cutile_h_aggregate_bwd(grad_output, x, h_pre, **sink_kwargs)
    if use_sink:
        ctx.grad_sink.publish(grad_x)
        grad_x = None
    return grad_x, grad_h_pre


class FusedHAggregateInto(torch.autograd.Function):
    """H-aggregate that writes into a fixed-address caller-owned tensor."""

    @staticmethod
    def forward(ctx, x: Tensor, h_pre: Tensor, out: Tensor, backend: MHCBackend, grad_sink=None):
        """Aggregate into caller-owned ``out`` using the best available backend."""
        expected_shape = x.shape[:2] + x.shape[3:]
        if out.shape != expected_shape:
            raise ValueError(
                f"H-aggregate output shape {tuple(out.shape)} does not match "
                f"{tuple(expected_shape)}"
            )
        if out.dtype != x.dtype or out.device != x.device:
            raise ValueError("H-aggregate output dtype/device must match x")
        if not out.is_contiguous():
            raise ValueError("H-aggregate caller-owned output must be contiguous")
        if out.requires_grad:
            raise ValueError("H-aggregate caller-owned output must be a detached tensor")
        ctx.mark_dirty(out)
        triton_fwd = _get_triton_h_aggregate_fwd(backend)
        if triton_fwd is not None:
            output = triton_fwd(x, h_pre, out)
        elif _backend_uses_cutile(backend):
            output = _cutile_h_aggregate_fwd(x, h_pre, out)
        else:
            torch.sum(x * h_pre.unsqueeze(-1), dim=2, out=out)
            output = out
        ctx.save_for_backward(x, h_pre)
        ctx.backend = backend
        ctx.grad_sink = grad_sink
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Run h_aggregate backward; the caller-owned output needs no grad slot."""
        x, h_pre = ctx.saved_tensors
        grad_x, grad_h = _h_aggregate_bwd(ctx, grad_output, x, h_pre)
        return grad_x, grad_h, None, None, None


class FusedHPostBDA(torch.autograd.Function):
    """H_post_bda dispatched according to the configured backend policy."""

    @staticmethod
    def forward(
        ctx,
        h_res: Tensor,
        original_residual: Tensor,
        h_post: Tensor,
        x: Tensor,
        bias: Optional[Tensor],
        backend: MHCBackend,
        grad_sink=None,
        deterministic: bool = False,
    ):
        """Run h_post_bda forward using the best available backend."""
        triton_fwd = _get_triton_h_post_bda_fwd(backend)
        if triton_fwd is not None:
            output = triton_fwd(h_res, original_residual, h_post, x, bias)
        elif _backend_uses_cutile(backend):
            output = _cutile_h_post_bda_fwd(
                h_res, original_residual, h_post, x, bias, deterministic=deterministic
            )
        else:
            output = native_h_post_bda(h_res, original_residual, h_post, x, bias)
        if bias is not None:
            ctx.save_for_backward(h_res, original_residual, h_post, x, bias)
            ctx.has_bias = True
        else:
            ctx.save_for_backward(h_res, original_residual, h_post, x)
            ctx.has_bias = False
        ctx.backend = backend
        ctx.grad_sink = grad_sink
        ctx.deterministic = deterministic
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Run h_post_bda backward using the best available backend."""
        if ctx.has_bias:
            h_res, orig_res, h_post, x, bias = ctx.saved_tensors
        else:
            h_res, orig_res, h_post, x = ctx.saved_tensors
            bias = None

        triton_bwd = _get_triton_h_post_bda_bwd(ctx.backend)
        if triton_bwd is not None or _backend_uses_cutile(ctx.backend):
            use_sink, g_res_out = _claim_grad_sink(ctx.grad_sink, orig_res, ctx.needs_input_grad[1])
            accel_bwd = triton_bwd if triton_bwd is not None else _cutile_h_post_bda_bwd
            # Only pass the accumulation target when there is one, so the call
            # without a sink stays exactly the pre-sink call.
            sink_kwargs = {} if g_res_out is None else {"g_res_out": g_res_out}
            if triton_bwd is None:
                sink_kwargs["deterministic"] = ctx.deterministic
            grads = accel_bwd(grad_output, h_res, orig_res, h_post, x, bias, **sink_kwargs)
            if use_sink:
                ctx.grad_sink.publish(grads[1])
                grads = (grads[0], None, *grads[2:])
        else:
            # The torch fallback returns the residual gradient through autograd.
            grads = _torch_h_post_bda_bwd(grad_output, h_res, orig_res, h_post, x, bias)
        return (*grads, None, None, None)


def fused_sinkhorn(
    input_logits: Tensor,
    num_iterations: int,
    eps: float = 1e-6,
    *,
    backend: MHCBackend = "auto",
    out_dtype: Optional[torch.dtype] = None,
    deterministic: bool = False,
) -> Tensor:
    """Project logits according to the configured backend policy.

    Args:
        out_dtype: Optional dtype of the returned matrix (default: the logits
            dtype). The accelerated kernels emit it directly from their fp32
            iterations, which is bit-identical to casting the full-precision
            result, and skip a separate cast kernel in forward and backward.
            The input gradient keeps the logits dtype either way.
    """
    _validate_mhc_backend(backend)
    triton_sinkhorn = _get_triton_sinkhorn(backend)
    if triton_sinkhorn is not None:
        return triton_sinkhorn(input_logits, num_iterations, eps, out_dtype)
    if _backend_uses_cutile(backend):
        return CutileSinkhornKnopp.apply(
            input_logits, num_iterations, eps, out_dtype, deterministic
        )
    output = native_sinkhorn(input_logits, num_iterations, eps)
    return output if out_dtype is None else output.to(out_dtype)


def fused_h_aggregate(
    x: Tensor, h_pre: Tensor, *, backend: MHCBackend = "auto", grad_sink=None
) -> Tensor:
    """Aggregate n streams into one according to the configured backend policy.

    ``grad_sink`` is an optional ``MHCStreamGradSink`` that receives the x
    gradient when the backward kernel can accumulate in place; otherwise the
    gradient is returned through autograd as usual.
    """
    _validate_mhc_backend(backend)
    if _backend_uses_triton(backend) or _backend_uses_cutile(backend):
        return FusedHAggregate.apply(x, h_pre, backend, grad_sink)
    return native_h_aggregate(x, h_pre)


def fused_h_aggregate_into(
    x: Tensor, h_pre: Tensor, out: Tensor, *, backend: MHCBackend = "auto", grad_sink=None
) -> Tensor:
    """Weighted aggregation that writes directly to fixed-address ``out``.

    ``grad_sink`` behaves as in ``fused_h_aggregate``.
    """
    _validate_mhc_backend(backend)
    if _backend_uses_triton(backend) or _backend_uses_cutile(backend):
        return FusedHAggregateInto.apply(x, h_pre, out, backend, grad_sink)
    from megatron.core.transformer.hyper_connection import native_h_aggregate_into

    return native_h_aggregate_into(x, h_pre, out)


def fused_h_post_bda(
    h_res: Tensor,
    original_residual: Tensor,
    h_post: Tensor,
    x: Tensor,
    bias: Optional[Tensor],
    *,
    backend: MHCBackend = "auto",
    grad_sink=None,
    deterministic: bool = False,
) -> Tensor:
    """Compute H_res.T @ residual + H_post * (x + bias) using the backend policy.

    ``grad_sink`` is an optional ``MHCStreamGradSink`` that receives the
    ``original_residual`` gradient (see ``fused_h_aggregate``).
    """
    _validate_mhc_backend(backend)
    if _backend_uses_triton(backend) or _backend_uses_cutile(backend):
        return FusedHPostBDA.apply(
            h_res, original_residual, h_post, x, bias, backend, grad_sink, deterministic
        )
    return native_h_post_bda(h_res, original_residual, h_post, x, bias)


def fused_proj_rms_compute_h(
    x: Tensor,
    weight: Tensor,
    alpha_pre: Tensor,
    alpha_post: Tensor,
    alpha_res: Tensor,
    bias: Tensor,
    n: int,
    eps: float = 1e-6,
    compute_h_eps: float = 1e-6,
    *,
    backend: MHCBackend = "auto",
    out_dtype: Optional[torch.dtype] = None,
    grad_sink=None,
    deterministic: bool = False,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute projection, RMS norm, and H outputs using the backend policy.

    Args:
        out_dtype: Optional dtype for the returned ``h_pre``/``h_post`` (default:
            the promoted input/parameter dtype). The cuTile kernel emits both
            precisions from one fp32 value, which is bit-identical to casting
            the full-precision outputs, and saves the cast kernels in forward
            and backward. ``h_res`` (pre-Sinkhorn logits) and ``r`` keep full
            precision.
        grad_sink: Optional ``MHCStreamGradSink`` that receives the x gradient
            (cuTile only; the torch fallback returns it through autograd).
    """
    _validate_mhc_backend(backend)
    if _backend_uses_cutile(backend):
        return CutileProjRmsComputeH.apply(
            x,
            weight,
            alpha_pre,
            alpha_post,
            alpha_res,
            bias,
            n,
            eps,
            compute_h_eps,
            out_dtype,
            grad_sink,
            deterministic,
        )
    h_pre, h_post, h_res, r = _torch_proj_rms_compute_h(
        x, weight, alpha_pre, alpha_post, alpha_res, bias, n, eps, compute_h_eps
    )
    if out_dtype is not None:
        h_pre, h_post = h_pre.to(out_dtype), h_post.to(out_dtype)
    return h_pre, h_post, h_res, r
