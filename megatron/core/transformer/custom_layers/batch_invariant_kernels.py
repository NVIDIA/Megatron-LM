# Copyright 2025 Thinking Machines Lab
# The following code has been adapted
# from the following repo: https://github.com/thinking-machines-lab/batch_invariant_ops


import contextlib
import importlib
import importlib.util
import logging
import warnings
from collections import namedtuple
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, Dict, List, Optional

import torch
from packaging.version import Version

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    from unittest.mock import MagicMock

    from megatron.core.utils import null_decorator

    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()
    HAVE_TRITON = False

__all__ = [
    "set_batch_invariant_mode",
    "is_batch_invariant_mode_enabled",
    "disable_batch_invariant_mode",
    "enable_batch_invariant_mode",
    "assert_te_supports_batch_invariant_attention",
    "te_supports_batch_invariant_attention",
]


_LOGGER = logging.getLogger(__name__)
_TE_BATCH_INVARIANT_COMMIT = "cb4a45fd"
_TE_BATCH_INVARIANT_MIN_VERSION = Version("2.18")


def te_supports_batch_invariant_attention() -> bool:
    """Return whether TE supports explicit FlashAttention version selection."""
    import transformer_engine

    te_version = Version(transformer_engine.__version__)
    te_revision = te_version.local or ""
    return te_version >= _TE_BATCH_INVARIANT_MIN_VERSION or te_revision.startswith(
        _TE_BATCH_INVARIANT_COMMIT
    )


def assert_te_supports_batch_invariant_attention() -> None:
    """Require TE's explicit FlashAttention version selection."""
    import transformer_engine

    te_version = Version(transformer_engine.__version__)
    assert te_supports_batch_invariant_attention(), (
        "Batch-invariant attention requires TransformerEngine PR #3204 "
        f"({_TE_BATCH_INVARIANT_COMMIT}) or TransformerEngine >= "
        f"{_TE_BATCH_INVARIANT_MIN_VERSION}; found {te_version}."
    )


def _matmul_launch_metadata(
    grid: Callable[..., Any], kernel: Any, args: Dict[str, Any]
) -> Dict[str, Any]:
    """Build launch metadata for Triton matmul kernels used in BIK matmul."""
    ret = {}
    m, n, k = args["M"], args["N"], args["K"]
    ret["name"] = f"{kernel.name} [M={m}, N={n}, K={k}]"
    if "tiles_per_update" in args:
        ret["name"] = (
            f"{kernel.name} [M={m}, N={n}, K={k}, tiles_per_update={args['tiles_per_update']:02}]"
        )
    if "c_ptr" in args:
        bytes_per_elem = args["c_ptr"].element_size()
    else:
        bytes_per_elem = 1 if args["FP8_OUTPUT"] else 2
    ret[f"flops{bytes_per_elem * 8}"] = 2.0 * m * n * k
    ret["bytes"] = bytes_per_elem * (m * k + n * k + m * n)
    return ret


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit(launch_metadata=_matmul_launch_metadata)
def matmul_kernel_persistent(
    a_ptr,
    b_ptr,
    c_ptr,  #
    bias_ptr,
    M,
    N,
    K,  #
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,  #
    BLOCK_SIZE_N: tl.constexpr,  #
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
    NUM_SMS: tl.constexpr,  #
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """Persistent matmul Triton kernel backing `matmul_persistent`."""
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    tile_id_c = start_pid - NUM_SMS

    offs_k_for_mask = tl.arange(0, BLOCK_SIZE_K)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m, pid_n = _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS)
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
        if A_LARGE:
            offs_am = offs_am.to(tl.int64)
        if B_LARGE:
            offs_bn = offs_bn.to(tl.int64)
        offs_am = tl.where(offs_am < M, offs_am, 0)
        offs_bn = tl.where(offs_bn < N, offs_bn, 0)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            if A_LARGE or B_LARGE:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
            else:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
            b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

            a = tl.load(a_ptrs, mask=offs_k_for_mask[None, :] < K - ki * BLOCK_SIZE_K, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k_for_mask[:, None] < K - ki * BLOCK_SIZE_K, other=0.0)
            accumulator = tl.dot(a, b, accumulator)

        tile_id_c += NUM_SMS
        pid_m, pid_n = _compute_pid(tile_id_c, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS)
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if C_LARGE:
            offs_cm = offs_cm.to(tl.int64)
            offs_cn = offs_cn.to(tl.int64)
        c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        if HAS_BIAS:
            bias_ptrs = bias_ptr + offs_cn
            bias = tl.load(bias_ptrs, mask=offs_cn < N, other=0.0).to(tl.float32)
            accumulator += bias
        c = accumulator.to(c_ptr.dtype.element_ty)
        tl.store(c_ptrs, c, mask=c_mask)


def get_compute_units():
    """
    Returns the number of streaming multiprocessors (SMs) or equivalent compute units
    for the available accelerator. Assigns the value to NUM_SMS.
    """
    NUM_SMS = None
    device_type = getattr(torch.accelerator.current_accelerator(), "type", "cpu")

    # Use match/case for device-specific logic (Python 3.10+)
    match device_type:
        case "cuda":
            device_properties = torch.cuda.get_device_properties(0)
            NUM_SMS = device_properties.multi_processor_count
        case "xpu":
            device_properties = torch.xpu.get_device_properties(0)
            NUM_SMS = device_properties.max_compute_units
        case _:
            _LOGGER.warning("No CUDA or XPU device available. Using CPU.")
            # For CPU, you might want to use the number of CPU cores
            NUM_SMS = torch.get_num_threads()

    return NUM_SMS


def matmul_persistent(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
):
    """Persistent matmul kernel used by batch-invariant GEMM.

    With ``out`` (a 2-D [M, N] tensor of ``a``'s dtype, any strides), the result is written
    there, e.g. straight into a symmetric-memory buffer; the bits do not depend on it.
    """
    # Check constraints.
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.dtype == b.dtype, "Incompatible dtypes"
    assert (
        bias is None or bias.dim() == 1
    ), "Currently assuming bias is 1D, let Horace know if you run into this"

    NUM_SMS = get_compute_units()
    M, K = a.shape
    K, N = b.shape
    dtype = a.dtype
    if out is None:
        c = torch.empty((M, N), device=a.device, dtype=dtype)
    else:
        assert out.shape == (M, N) and out.dtype == dtype, "out must be [M, N] of a's dtype"
        c = out

    # 1D launch kernel where each block gets its own program.
    def grid(META):
        blocks_m = triton.cdiv(M, META["BLOCK_SIZE_M"])
        blocks_n = triton.cdiv(N, META["BLOCK_SIZE_N"])
        return (min(NUM_SMS, blocks_m * blocks_n),)

    configs = {
        torch.bfloat16: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
        torch.float16: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
        torch.float32: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
    }
    matmul_kernel_persistent[grid](
        a,
        b,
        c,  #
        bias,
        M,
        N,
        K,  #
        a.stride(0),
        a.stride(1),  #
        b.stride(0),
        b.stride(1),  #
        c.stride(0),
        c.stride(1),  #
        NUM_SMS=NUM_SMS,  #
        A_LARGE=a.numel() > 2**31,
        B_LARGE=b.numel() > 2**31,
        C_LARGE=c.numel() > 2**31,
        HAS_BIAS=bias is not None,
        **configs[dtype],
    )
    return c


@triton.jit
def _log_softmax_kernel(
    input_ptr, output_ptr, input_row_stride, output_row_stride, n_cols, BLOCK_SIZE: tl.constexpr
):
    """
    Compute log_softmax along the last dimension of a 2D tensor.
    Each block handles one row of the input tensor.
    """
    # Get the row index for this block
    row_idx = tl.program_id(0).to(tl.int64)

    # Compute base pointers for input and output rows
    row_start_ptr = input_ptr + row_idx * input_row_stride
    output_row_start_ptr = output_ptr + row_idx * output_row_stride

    # Step 1: Find maximum value in the row for numerical stability
    max_val = -float("inf")
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        # Load values
        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=-float("inf"))

        # Update maximum
        max_val = tl.max(tl.maximum(vals, max_val))

    # Step 2: Compute sum of exp(x - max_val)
    sum_exp = 0.0
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        # Load values
        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)

        # Compute exp(x - max_val) and accumulate
        exp_vals = tl.exp(vals - max_val)
        sum_exp += tl.sum(tl.where(mask, exp_vals, 0.0))

    # Compute log(sum_exp)
    log_sum_exp = tl.log(sum_exp)

    # Step 3: Compute final log_softmax values: x - max_val - log_sum_exp
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        # Load values
        vals = tl.load(row_start_ptr + col_idx, mask=mask)

        # Compute log_softmax
        output = vals - max_val - log_sum_exp

        # Store results
        tl.store(output_row_start_ptr + col_idx, output, mask=mask)


def log_softmax(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Compute log_softmax using Triton kernel.

    Args:
        input: Input tensor
        dim: Dimension along which to compute log_softmax (only -1 or last dim supported)

    Returns:
        Tensor with log_softmax applied along the specified dimension
    """
    if dim != -1 and dim != input.ndim - 1:
        raise ValueError("This implementation only supports log_softmax along the last dimension")
    # Flatten all dimensions except the last one
    original_shape = input.shape
    input_2d = input.reshape(-1, input.shape[-1])
    input_2d = input_2d.contiguous()

    n_rows, n_cols = input_2d.shape

    # Allocate output tensor
    output = torch.empty_like(input_2d)

    # Choose block size based on the number of columns
    BLOCK_SIZE = 1024

    # Launch kernel with one block per row
    grid = (n_rows,)
    _log_softmax_kernel[grid](
        input_2d, output, input_2d.stride(0), output.stride(0), n_cols, BLOCK_SIZE=BLOCK_SIZE
    )
    # Reshape output back to original shape
    return output.reshape(original_shape)


@triton.jit
def mean_kernel(
    input_ptr,
    output_ptr,
    input_stride0,
    input_stride1,
    input_stride2,
    output_stride0,
    output_stride1,
    M,  # size before reduction dims
    N,  # size of reduction dims
    K,  # size after reduction dims
    BLOCK_SIZE: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    INT64_OFFSETS: tl.constexpr,
):
    """
    Kernel for computing mean along one or more adjacent dimensions.
    Input is viewed as (M, N, K) where N is the dimensions being reduced. Each program sums
    its N elements in ACC_DTYPE in the same order whatever M and K are.
    """
    # Program ID gives us which output element we're computing
    pid = tl.program_id(0)

    # Compute output indices
    m_idx = pid // K
    k_idx = pid % K

    # Bounds check
    if m_idx >= M or k_idx >= K:
        return

    # Input element offsets, or the loop counter, reach 2**31 or more
    n_begin = 0
    if INT64_OFFSETS:
        m_idx = m_idx.to(tl.int64)
        k_idx = k_idx.to(tl.int64)
        # An int64 start makes the loop counter, and so n_offsets, int64
        n_begin = tl.zeros((), dtype=tl.int64)

    # Accumulate sum across reduction dimension
    acc = tl.zeros((), dtype=ACC_DTYPE)
    for n_start in range(n_begin, N, BLOCK_SIZE):
        n_offsets = n_start + tl.arange(0, BLOCK_SIZE)
        mask = n_offsets < N

        # Calculate input indices
        input_idx = m_idx * input_stride0 + n_offsets * input_stride1 + k_idx * input_stride2

        # Load and accumulate. tl.sum keeps bf16/fp16 in their own dtype, so widen first.
        vals = tl.load(input_ptr + input_idx, mask=mask, other=0.0)
        acc += tl.sum(vals.to(ACC_DTYPE))

    # Compute mean and store
    mean_val = acc / N
    output_idx = m_idx * output_stride0 + k_idx * output_stride1
    tl.store(output_ptr + output_idx, mean_val)


def mean_dim(
    input: torch.Tensor,
    dim: int | Sequence[int] | None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Triton implementation of torch.mean over one or more dimensions.

    Each mean is summed in one order that depends only on the sizes of the reduced
    dimensions, so its bits do not depend on the sizes or values of the other dimensions.

    Args:
        input: Input tensor
        dim: Dimension or dimensions along which to compute mean; None or an empty
            sequence reduces every dimension
        keepdim: Whether to keep the reduced dimensions
        dtype: Output dtype. If None, uses input dtype (or float32 for integer inputs).
            As in torch.mean, the input is cast to it first and bf16/fp16 are summed in fp32.

    Returns:
        Tensor with mean values along specified dimensions
    """
    # Validate inputs
    assert input.is_cuda, "Input must be a CUDA tensor"
    # As in torch, a 0-dim tensor reduces like a 1-dim tensor of one element.
    shape = list(input.shape) or [1]
    ndim = len(shape)
    if dim is None:
        dim = []
    elif isinstance(dim, int):
        dim = [dim]
    dims = []
    for d in dim:
        if not -ndim <= d < ndim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}],"
                f" but got {d})"
            )
        if d % ndim in dims:
            raise RuntimeError(f"dim {d % ndim} appears multiple times in the list of dims")
        dims.append(d % ndim)
    # No dimension means every dimension.
    dims = sorted(dims) or list(range(ndim))

    # Handle dtype
    if dtype is None:
        if input.dtype in [torch.int8, torch.int16, torch.int32, torch.int64]:
            dtype = torch.float32
        else:
            dtype = input.dtype

    # Convert input to appropriate dtype if needed
    if input.dtype != dtype:
        input = input.to(dtype)

    # View the input as (M, N, K) with N the reduced dimensions: they move next to each
    # other, after the kept dimensions before the first of them (no move for a single
    # dimension or adjacent ones). Their elements are summed in row-major order.
    before = list(range(dims[0]))
    after = [d for d in range(dims[0], ndim) if d not in dims]
    M = torch.Size([shape[d] for d in before]).numel()
    N = torch.Size([shape[d] for d in dims]).numel()
    K = torch.Size([shape[d] for d in after]).numel()
    input_3d = input.reshape(shape).permute(before + dims + after).reshape(M, N, K)
    # 64-bit offsets only for an input whose last element lies 2**31 or more elements from its
    # first. Judged from the strides: a strided view can hold fewer elements and span more.
    max_offset = sum(
        max(size - 1, 0) * stride for size, stride in zip((M, N, K), input_3d.stride())
    )

    # Create output shape: the kept dimensions keep their order
    if input.ndim == 0:
        output_shape = []
    elif keepdim:
        output_shape = [1 if d in dims else size for d, size in enumerate(shape)]
    else:
        output_shape = [size for d, size in enumerate(shape) if d not in dims]

    # Create output tensor
    output = torch.empty(output_shape, dtype=dtype, device=input.device)

    # Reshape output for kernel
    output_2d = output.view(M, K)

    # Launch kernel
    grid = (M * K,)
    BLOCK_SIZE = 1024

    mean_kernel[grid](
        input_3d,
        output_2d,
        input_3d.stride(0),
        input_3d.stride(1),
        input_3d.stride(2),
        output_2d.stride(0),
        output_2d.stride(1),
        M,
        N,
        K,
        BLOCK_SIZE,
        ACC_DTYPE=tl.float64 if dtype == torch.float64 else tl.float32,
        # The loop over N also steps its counter up to a block past the last element.
        INT64_OFFSETS=max(max_offset, N + BLOCK_SIZE - 1) >= 2**31,
    )

    return output


_BATCH_INVARIANT_BACKENDS = ("triton", "te_native")
# Deprecated: the DeepGEMM dense backend runs as "te_native" (see _resolve_backend).
_DEPRECATED_BACKENDS = {"deepgemm": "te_native"}
_BATCH_INVARIANT_BACKEND: str = "te_native"


def _resolve_backend(backend: str) -> str:
    """Map a deprecated backend name to its replacement, with a DeprecationWarning."""
    replacement = _DEPRECATED_BACKENDS.get(backend)
    if replacement is None:
        return backend
    warnings.warn(
        f"batch_invariant_backend={backend!r} is deprecated and runs as {replacement!r}: the "
        f"DeepGEMM dense GEMM backend is removed. Set batch_invariant_backend={replacement!r}.",
        DeprecationWarning,
        stacklevel=3,
    )
    return replacement


def mm_batch_invariant(a, b):
    """Batch-invariant replacement for `aten::mm` (the "triton" backend)."""
    return matmul_persistent(a, b)


def mm_out_batch_invariant(a, b, *, out):
    """Batch-invariant replacement for `aten::mm.out`: same bits as `mm_batch_invariant`,
    written into ``out`` (so `torch.matmul(..., out=buffer)` needs no extra copy)."""
    return matmul_persistent(a, b, out=out)


def addmm_batch_invariant(bias, a, b):
    """Batch-invariant replacement for `aten::addmm` (the "triton" backend)."""
    return matmul_persistent(a, b, bias=bias)


def _log_softmax_batch_invariant(input, dim, _half_to_float):
    assert not _half_to_float, "not implemented"
    return log_softmax(input, dim=dim)


def mean_batch_invariant(input, dim, keepdim=False, dtype: torch.dtype | None = None):
    """Batch-invariant replacement for `aten::mean.dim` over one or more dimensions.

    As aten, the output dtype is `dtype` if given, else the input's, and must be floating
    point or complex. A full reduction (`x.mean()`, `torch.mean(x)`) arrives with an empty
    dim list.
    """
    out_dtype = input.dtype if dtype is None else dtype
    if out_dtype.is_complex:
        # The mean of complex numbers is the mean of their real and imaginary parts.
        input = input.to(out_dtype)
        return torch.complex(
            mean_dim(input.real, dim, keepdim=keepdim), mean_dim(input.imag, dim, keepdim=keepdim)
        )
    if not out_dtype.is_floating_point:
        raise RuntimeError(
            f"mean(): could not infer output dtype. {'Input' if dtype is None else 'Optional'}"
            f" dtype must be either a floating point or complex dtype. Got: {out_dtype}"
        )
    return mean_dim(input, dim, keepdim=keepdim, dtype=out_dtype)


AttentionBlockSize = namedtuple("AttentionBlockSize", ["block_m", "block_n"])


def get_batch_invariant_attention_block_size() -> AttentionBlockSize:
    """Return the (block_m, block_n) tiling used for batch-invariant attention."""
    return AttentionBlockSize(block_m=16, block_n=16)


_batch_invariant_MODE = False
_batch_invariant_LIB = None
_TE_GENERAL_GEMM_ORIG = None
_TE_RMSNORM_ORIG_FWD = None
_MEG_TE_GENERAL_GEMM_ORIG = None
_TE_RMSNORM_FUNC_ORIGS: Dict[str, Any] = {}
_TE_GEMM_FUNC_ORIGS: Dict[str, Any] = {}
_TE_APPLY_NORM_ORIGS: Dict[str, Any] = {}


def _import_module_if_available(name: str):
    try:
        spec = importlib.util.find_spec(name)
    except ModuleNotFoundError:
        # find_spec on a submodule raises when the parent package is absent.
        return None
    if spec is None:
        return None
    return importlib.import_module(name)


def _te_patch_for_batch_invariant(skip_gemm: bool = False, skip_rmsnorm: bool = False):
    """Patch Transformer Engine modules to use batch-invariant GEMM and RMSNorm.

    This monkey-patches TE's GEMM and RMSNorm entry points to dispatch to the
    batch-invariant implementations when batch-invariant mode is enabled.
    Safe no-op if TE is unavailable.

    Args:
        skip_gemm: leave TE's native general_gemm in place (used by the "te_native"
            backend, where GEMM batch invariance comes from cuBLASLt workspace
            starvation rather than kernel substitution). TE's grouped GEMMs are never
            substituted; both backends make them batch-invariant through the same
            workspace starvation.
        skip_rmsnorm: leave TE's native normalization in place (RMSNorm
            class/module functions and the fused-module apply_normalization
            entry). Used by "te_native", where the norm's M%32 reduction
            bit-class is held constant by the 64-multiple alignment
            discipline instead of kernel substitution.
    """
    global _TE_GENERAL_GEMM_ORIG, _TE_RMSNORM_ORIG_FWD, _MEG_TE_GENERAL_GEMM_ORIG
    import transformer_engine.pytorch as te
    import transformer_engine.pytorch.cpp_extensions as te_cpp

    if not skip_gemm:
        # Patch general_gemm once
        if _TE_GENERAL_GEMM_ORIG is None and hasattr(te_cpp, "general_gemm"):
            _TE_GENERAL_GEMM_ORIG = te_cpp.general_gemm
            te_cpp.general_gemm = _te_general_gemm_patched

        # Also patch the symbol imported inside TE's module.linear
        # (from ..cpp_extensions import general_gemm)
        import transformer_engine.pytorch.module.linear as te_linear_mod

        if hasattr(te_linear_mod, "general_gemm"):
            if "module.linear.general_gemm" not in _TE_GEMM_FUNC_ORIGS:
                _TE_GEMM_FUNC_ORIGS["module.linear.general_gemm"] = te_linear_mod.general_gemm
                te_linear_mod.general_gemm = _te_general_gemm_patched

        # Also patch the symbol imported inside TE's module.layernorm_linear
        import transformer_engine.pytorch.module.layernorm_linear as te_layernorm_linear_mod

        if hasattr(te_layernorm_linear_mod, "general_gemm"):
            if "module.layernorm_linear.general_gemm" not in _TE_GEMM_FUNC_ORIGS:
                _TE_GEMM_FUNC_ORIGS["module.layernorm_linear.general_gemm"] = (
                    te_layernorm_linear_mod.general_gemm
                )
                te_layernorm_linear_mod.general_gemm = _te_general_gemm_patched

        # Also patch the symbol imported into Megatron's TE wrapper module
        import megatron.core.extensions.transformer_engine as meg_te

        if _MEG_TE_GENERAL_GEMM_ORIG is None and hasattr(meg_te, "general_gemm"):
            _MEG_TE_GENERAL_GEMM_ORIG = meg_te.general_gemm
            meg_te.general_gemm = _te_general_gemm_patched

    if skip_rmsnorm:
        # Everything below patches normalization only (RMSNorm class/module
        # functions and the fused-module apply_normalization entry).
        return

    # Patch RMSNorm.forward once (class may be on te or te.pytorch)
    rms_cls = getattr(te, "RMSNorm", None)
    if rms_cls is None:
        rms_cls = getattr(te, "pytorch", None)
        rms_cls = getattr(rms_cls, "RMSNorm", None)
    if rms_cls is not None and _TE_RMSNORM_ORIG_FWD is None and hasattr(rms_cls, "forward"):
        _TE_RMSNORM_ORIG_FWD = rms_cls.forward
        rms_cls.forward = _te_rmsnorm_forward_patched

    # Patch TE module-level RMSNorm functions used by fused LayerNormLinear
    import transformer_engine.pytorch.module.layernorm as te_layernorm_mod

    def _make_rmsnorm_patched(orig_func):
        # Module-level helpers (e.g. transformer_engine.pytorch.module.layernorm.rmsnorm)
        # do not go through the RMSNorm class, so we also wrap those functions here.
        def _patched(*args, **kwargs):
            # If batch-invariant mode is off, use original
            if not is_batch_invariant_mode_enabled():
                return orig_func(*args, **kwargs)

            # Extract x, weight, eps from args/kwargs per TE signatures
            x = args[0] if len(args) > 0 else kwargs.get("x")
            weight = args[1] if len(args) > 1 else kwargs.get("weight")
            eps = (args[2] if len(args) > 2 else None) if "eps" not in kwargs else kwargs.get("eps")
            if eps is None:
                eps = 1e-5
            if x is None or weight is None:
                return orig_func(*args, **kwargs)

            y = rmsnorm_batch_invariant(x, weight, float(eps))
            # Match TE behavior: cast output to parameter dtype
            return y.to(weight.dtype)

        return _patched

    for name in ("rmsnorm", "rmsnorm_forward", "rmsnorm_fwd"):
        if hasattr(te_layernorm_mod, name) and name not in _TE_RMSNORM_FUNC_ORIGS:
            orig = getattr(te_layernorm_mod, name)
            _TE_RMSNORM_FUNC_ORIGS[name] = orig
            setattr(te_layernorm_mod, name, _make_rmsnorm_patched(orig))

    # Patch the fused-module normalization entry (`apply_normalization`). TE's
    # fused LayerNormLinear / LayerNormMLP call this instead of RMSNorm.forward,
    # so without this patch their internal RMSNorm runs TE's tex kernel, whose
    # within-row reduction strategy depends on the total row count — i.e. it is
    # NOT batch-invariant (observed: same rows, different output at 928 vs 2274
    # rows on GB200, 1 bf16 ulp per layer, amplifying across depth).
    import transformer_engine.pytorch.module._common as te_common

    for mod_name, mod in (
        ("module._common", te_common),
        (
            "module.layernorm_linear",
            _import_module_if_available("transformer_engine.pytorch.module.layernorm_linear"),
        ),
        (
            "module.layernorm_mlp",
            _import_module_if_available("transformer_engine.pytorch.module.layernorm_mlp"),
        ),
    ):
        key = f"{mod_name}.apply_normalization"
        if (
            mod is not None
            and hasattr(mod, "apply_normalization")
            and key not in _TE_APPLY_NORM_ORIGS
        ):
            _TE_APPLY_NORM_ORIGS[key] = mod.apply_normalization
            mod.apply_normalization = _te_apply_normalization_patched


def _te_unpatch_for_batch_invariant():
    """Restore original Transformer Engine functions if they were patched."""
    global _TE_GENERAL_GEMM_ORIG, _TE_RMSNORM_ORIG_FWD, _MEG_TE_GENERAL_GEMM_ORIG
    te_cpp = _import_module_if_available("transformer_engine.pytorch.cpp_extensions")
    te = _import_module_if_available("transformer_engine.pytorch")
    if te_cpp is None or te is None:
        _TE_GENERAL_GEMM_ORIG = None
        _TE_RMSNORM_ORIG_FWD = None
        _MEG_TE_GENERAL_GEMM_ORIG = None
        return

    if _TE_GENERAL_GEMM_ORIG is not None and hasattr(te_cpp, "general_gemm"):
        te_cpp.general_gemm = _TE_GENERAL_GEMM_ORIG
        _TE_GENERAL_GEMM_ORIG = None

    rms_cls = getattr(te, "RMSNorm", None)
    if rms_cls is None:
        rms_cls = getattr(te, "pytorch", None)
        rms_cls = getattr(rms_cls, "RMSNorm", None)
    if rms_cls is not None and _TE_RMSNORM_ORIG_FWD is not None:
        rms_cls.forward = _TE_RMSNORM_ORIG_FWD
        _TE_RMSNORM_ORIG_FWD = None

    meg_te = _import_module_if_available("megatron.core.extensions.transformer_engine")
    if (
        meg_te is not None
        and _MEG_TE_GENERAL_GEMM_ORIG is not None
        and hasattr(meg_te, "general_gemm")
    ):
        meg_te.general_gemm = _MEG_TE_GENERAL_GEMM_ORIG
        _MEG_TE_GENERAL_GEMM_ORIG = None
    elif meg_te is None:
        _MEG_TE_GENERAL_GEMM_ORIG = None

    # Restore fused-module apply_normalization entries
    for key, orig in list(_TE_APPLY_NORM_ORIGS.items()):
        mod_name = key.rsplit(".apply_normalization", 1)[0]
        mod = _import_module_if_available(f"transformer_engine.pytorch.{mod_name}")
        if mod is not None and hasattr(mod, "apply_normalization"):
            mod.apply_normalization = orig
        _TE_APPLY_NORM_ORIGS.pop(key, None)

    # Restore TE module-level RMSNorm functions
    te_layernorm_mod = _import_module_if_available("transformer_engine.pytorch.module.layernorm")
    if te_layernorm_mod is not None:
        for name, orig in list(_TE_RMSNORM_FUNC_ORIGS.items()):
            if hasattr(te_layernorm_mod, name):
                setattr(te_layernorm_mod, name, orig)
            _TE_RMSNORM_FUNC_ORIGS.pop(name, None)
    else:
        _TE_RMSNORM_FUNC_ORIGS.clear()

    # Restore TE module.linear imported symbol for general_gemm if patched
    te_linear_mod = _import_module_if_available("transformer_engine.pytorch.module.linear")
    key = "module.linear.general_gemm"
    if (
        te_linear_mod is not None
        and key in _TE_GEMM_FUNC_ORIGS
        and hasattr(te_linear_mod, "general_gemm")
    ):
        te_linear_mod.general_gemm = _TE_GEMM_FUNC_ORIGS[key]
        _TE_GEMM_FUNC_ORIGS.pop(key, None)
    else:
        _TE_GEMM_FUNC_ORIGS.pop(key, None)

    # Restore TE module.layernorm_linear imported symbol for general_gemm if patched
    te_layernorm_linear_mod = _import_module_if_available(
        "transformer_engine.pytorch.module.layernorm_linear"
    )
    key = "module.layernorm_linear.general_gemm"
    if (
        te_layernorm_linear_mod is not None
        and key in _TE_GEMM_FUNC_ORIGS
        and hasattr(te_layernorm_linear_mod, "general_gemm")
    ):
        te_layernorm_linear_mod.general_gemm = _TE_GEMM_FUNC_ORIGS[key]
        _TE_GEMM_FUNC_ORIGS.pop(key, None)
    else:
        _TE_GEMM_FUNC_ORIGS.pop(key, None)


def _extract_te_gemm_args(args: tuple, kwargs: Dict[str, Any]):
    """Utility to parse TE general_gemm flexible signature.

    Returns (A, B, out_dtype, layout, out, bias, grad).
    """
    A = args[0] if len(args) > 0 else kwargs.get("A")
    B = args[1] if len(args) > 1 else kwargs.get("B")
    out_dtype = kwargs.get("out_dtype")
    layout = kwargs.get("layout", "TN")
    out = kwargs.get("out")
    bias = kwargs.get("bias")
    grad = kwargs.get("grad", False)
    return A, B, out_dtype, layout, out, bias, grad


def _is_supported_dtype_for_bik(t: torch.dtype) -> bool:
    return t in {torch.float16, torch.bfloat16, torch.float32}


class BatchInvariantTEGemmFn(torch.autograd.Function):
    """Autograd function implementing batch-invariant TE GEMM."""

    @staticmethod
    def forward(
        ctx,
        A: torch.Tensor,
        B: torch.Tensor,
        bias: Optional[torch.Tensor],
        out_dtype: Optional[torch.dtype],
        layout: str,
    ):
        """Forward pass computing batch-invariant TE GEMM.

        Respects TE's flexible `layout` semantics, flattens leading dimensions of
        the input as needed, applies optional bias, and casts to `out_dtype`.
        """
        assert isinstance(layout, str) and len(layout) == 2, f"Unsupported layout: {layout}"
        transa = layout[0].upper() == "T"
        transb = layout[1].upper() == "T"

        # TE flattens the outer dims of both operands before applying the layout's transposes,
        # and its output keeps B's leading dims unless B is transposed.
        if A.dim() < 2 or B.dim() < 2:
            raise ValueError(
                f"TE GEMM operands must have at least two dimensions: {A.shape}, {B.shape}"
            )
        A_2d = A.reshape(-1, A.shape[-1]) if A.dim() > 2 else A
        B_2d = B.reshape(-1, B.shape[-1]) if B.dim() > 2 else B

        opA = A_2d.transpose(0, 1) if transa else A_2d  # [K, O] or [I, O]
        # Triton's persistent GEMM consumes the operand strides directly. A
        # contiguous copy here materializes large TE projection weights on
        # every forward, including each CUDA-graph replay. Non-transposed
        # layouts retain their existing behavior.
        if not transa:
            opA = opA.contiguous()
        opB_2d = B_2d.transpose(0, 1).contiguous() if transb else B_2d.contiguous()  # [N, K]
        leading_shape = opB_2d.shape[:-1] if transb else B.shape[:-1]

        # Perform GEMM: (N_total, K) @ (K, O) -> (N_total, O)
        base_2d = mm_batch_invariant(opB_2d, opA)

        # Reshape back to original leading dims with output features at the end
        out = base_2d.reshape(*leading_shape, base_2d.shape[-1])

        # Add bias after reshaping to match output structure
        if bias is not None:
            out = out + bias

        if out_dtype is not None:
            out = out.to(out_dtype)

        # Save for backward
        ctx.transa = transa
        ctx.transb = transb
        ctx.leading_shape = leading_shape
        ctx.bias_present = bias is not None
        ctx.save_for_backward(A, B)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Backward pass for batch-invariant TE GEMM.

        Computes gradients w.r.t. A, B, and optional bias while mirroring the
        reshaping/layout logic used in the forward pass.
        """
        A, B = ctx.saved_tensors
        transa = ctx.transa
        transb = ctx.transb
        leading_shape = ctx.leading_shape

        # Reconstruct opA/opB for gradients, flattening outer dims first as in forward
        A_2d = A.reshape(-1, A.shape[-1]) if A.dim() > 2 else A
        B_2d = B.reshape(-1, B.shape[-1]) if B.dim() > 2 else B
        opA = A_2d.transpose(0, 1).contiguous() if transa else A_2d  # [K, O]
        opB = B_2d.transpose(0, 1).contiguous() if transb else B_2d  # [N, K]

        # Flatten grad_output to 2D to mirror forward flatten
        if grad_output.dim() >= 2 and isinstance(leading_shape, tuple) and len(leading_shape) > 0:
            N_total = 1
            for s in leading_shape:
                N_total *= s
            grad_out_2d = grad_output.reshape(N_total, grad_output.shape[-1])
        else:
            grad_out_2d = grad_output

        # Y = B_flat @ A -> dB_flat = dY @ A^T ; dA = B_flat^T @ dY
        d_opB_2d = grad_out_2d.matmul(opA.transpose(0, 1).contiguous())
        d_opA = opB.reshape(-1, opB.shape[-1]).transpose(0, 1).contiguous().matmul(grad_out_2d)

        # Map back to dA, dB based on trans flags, then restore the operands' outer dims
        if transa:
            dA = d_opA.transpose(0, 1).contiguous()
        else:
            dA = d_opA

        if transb:
            dB = d_opB_2d.transpose(0, 1).contiguous()
        else:
            dB = d_opB_2d

        if A.dim() > 2:
            dA = dA.reshape(A.shape)
        if B.dim() > 2:
            dB = dB.reshape(B.shape)

        # Bias grad along last dimension of Y, if bias was added in forward
        if ctx.bias_present:
            dbias = grad_output.reshape(-1, grad_output.shape[-1]).sum(dim=0)
        else:
            dbias = None

        return dA, dB, dbias, None, None


def _te_apply_normalization_patched(
    inputmat,
    ln_out,
    ln_weight,
    ln_bias,
    eps,
    output_quantizer,
    output_dtype,
    normalization,
    fwd_ln_sm_margin,
    zero_centered_gamma,
):
    """Batch-invariant replacement for TE's fused-module `apply_normalization`.

    Routes RMSNorm through the batch-invariant implementation (fp32 stats via
    `mean_dim`, deterministic within-row reduction independent of row count).
    Falls back to the original TE kernel for configurations the BI path does
    not cover (LayerNorm, fp8 quantized output).

    Returns `(ln_out, mu, rsigma)` like TE: `mu` is None for RMSNorm and
    `rsigma` is fp32 with shape [rows], which TE's rmsnorm backward consumes.
    """
    orig = _TE_APPLY_NORM_ORIGS.get("module._common.apply_normalization")
    if (
        not is_batch_invariant_mode_enabled()
        or normalization != "RMSNorm"
        or output_quantizer is not None
        or ln_bias is not None
    ):
        assert orig is not None, "TE apply_normalization original not captured"
        return orig(
            inputmat,
            ln_out,
            ln_weight,
            ln_bias,
            eps,
            output_quantizer,
            output_dtype,
            normalization,
            fwd_ln_sm_margin,
            zero_centered_gamma,
        )

    x_fp32 = inputmat.float()
    w_fp32 = ln_weight.float()
    if zero_centered_gamma:
        w_fp32 = w_fp32 + 1.0
    ms = mean_dim(x_fp32 * x_fp32, dim=-1, keepdim=True)
    rsigma = torch.rsqrt(ms + eps)
    out_fp32 = (x_fp32 * rsigma) * w_fp32

    # The fused-module callers (layernorm_linear / layernorm_mlp) pass a torch.dtype
    # output_dtype (inputmat.dtype); assert that so we never silently ignore a TE
    # DType or other unexpected value here.
    assert isinstance(output_dtype, torch.dtype), (
        "batch-invariant apply_normalization expects a torch.dtype output_dtype, got "
        f"{type(output_dtype)}"
    )
    if ln_out is not None:
        # copy_ casts to ln_out.dtype in place, avoiding an intermediate allocation.
        ln_out.copy_(out_fp32)
    else:
        ln_out = out_fp32.to(output_dtype)
    # TE's rmsnorm backward requires a 1-D [rows] rsigma, whatever the input's rank.
    return ln_out, None, rsigma.reshape(-1)


def _te_general_gemm_patched(*args, **kwargs) -> List[torch.Tensor]:
    """
    Batch-invariant replacement for TE general_gemm.
    Returns a list of tensors to match TE's API: (gemm_out, bias_grad, gelu_input, extra_output)
    """
    global _TE_GENERAL_GEMM_ORIG
    # If original not captured, do nothing
    if _TE_GENERAL_GEMM_ORIG is None:
        raise RuntimeError("TE general_gemm original not captured; patching order issue")

    A, B, out_dtype, layout, out, bias, grad = _extract_te_gemm_args(args, kwargs)
    extra_output = kwargs.get("extra_output", None)
    ub = kwargs.get("ub", None)
    ub_type = kwargs.get("ub_type", None)
    bulk_overlap = kwargs.get("bulk_overlap", False)

    # Guardrails: validate inputs
    if A is None or B is None:
        raise ValueError("Batch-invariant GEMM requires A and B tensors.")
    if (not A.is_cuda) or (not B.is_cuda):
        raise RuntimeError("Batch-invariant GEMM requires CUDA tensors.")
    if not _is_supported_dtype_for_bik(A.dtype) or not _is_supported_dtype_for_bik(B.dtype):
        raise RuntimeError(f"Unsupported dtype for batch-invariant GEMM: {A.dtype}, {B.dtype}")

    # Disallow GEMM-comm overlap in batch-invariant mode
    if extra_output is not None or ub is not None or ub_type is not None or bulk_overlap:
        raise RuntimeError(
            "Batch-invariant GEMM does not support Userbuffers/overlap "
            "(extra_output/ub/ub_type/bulk_overlap)."
        )

    if grad and layout.upper() == "NT":
        # Weight gradients reduce over tokens rather than the forward's K axis.
        # Keep TE's native backward, including FP32 main_grad and accumulation;
        # the replacement below rounds to the input dtype and overwrites out.
        # Native GEMMs retain the workspace pin installed by this mode.
        return _TE_GENERAL_GEMM_ORIG(*args, **kwargs)

    # Compute via autograd-aware function matching TE's layout semantics
    result = BatchInvariantTEGemmFn.apply(A, B, bias if not grad else None, out_dtype, layout)

    bias_grad = None
    if grad and bias is not None:
        # Flatten B to 2D and sum over batch/sequence dimension (first dim)
        B_flat = B.reshape(-1, B.shape[-1]) if B.dim() > 2 else B
        bias_grad = B_flat.sum(dim=0)  # Sum over batch/sequence, keeping output dim

    if out is not None:
        out.copy_(result)
        # TE expects (gemm_out, bias_grad, gelu_input, extra_output)
        return (out, bias_grad, None, extra_output)
    return (result, bias_grad, None, extra_output)


class BatchInvariantRMSNormFn(torch.autograd.Function):
    """Autograd function implementing batch-invariant RMSNorm."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, zero_centered_gamma: bool):
        """Forward pass for batch-invariant RMSNorm.

        Normalizes `x` using an RMSNorm-style statistic computed via `mean_dim`,
        applies affine `weight`, and stores intermediate rsigma for backward.
        """
        if not x.is_cuda:
            raise RuntimeError("Batch-invariant RMSNorm requires CUDA tensors.")
        if not _is_supported_dtype_for_bik(x.dtype):
            raise RuntimeError(f"Unsupported dtype for batch-invariant RMSNorm: {x.dtype}")

        # We do everything in rmsnorm_batch_invariant manually here so that we can
        # save rsigma in full precision for backward to match the TE behavior.
        x_dtype = x.dtype
        x_fp32 = x.float()
        w_fp32 = weight.to(device=x.device, dtype=torch.float32)
        if zero_centered_gamma:
            w_fp32 = w_fp32 + 1.0
        ms = mean_dim(x_fp32 * x_fp32, dim=-1, keepdim=True)
        rsigma = torch.rsqrt(ms + eps)
        out_fp32 = (x_fp32 * rsigma) * w_fp32
        out = out_fp32.to(x_dtype)

        # Save for backward
        ctx.eps = eps
        ctx.zero_centered_gamma = zero_centered_gamma
        ctx.rsigma = rsigma

        ctx.save_for_backward(x, weight, rsigma)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Backward pass for batch-invariant RMSNorm.

        Computes gradients w.r.t. input and weight while matching TE's fp32
        accumulation and reduction behavior for numerical stability.
        """
        x, weight, rsigma = ctx.saved_tensors
        go_fp32 = grad_output.float()
        x_fp32 = x.float()
        w_fp32 = weight.to(device=x.device, dtype=torch.float32)
        if ctx.zero_centered_gamma:
            w_fp32 = w_fp32 + 1.0
        r = rsigma
        r3 = r * r * r
        D = x.shape[-1]

        red_dims = tuple(range(0, go_fp32.ndim - 1))
        g_w = (go_fp32 * x_fp32 * r).sum(dim=red_dims).to(weight.dtype)

        s = (go_fp32 * x_fp32 * w_fp32).sum(dim=-1, keepdim=True)
        dx = go_fp32 * (w_fp32 * r) - r3 * (s * x_fp32) / D
        dx = dx.to(x.dtype)

        return dx, g_w, None, None


def rmsnorm_batch_invariant(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Batch-invariant RMSNorm wrapper that delegates to autograd-aware implementation.

    This provides a simple functional interface while using the optimized BatchInvariantRMSNormFn
    which has better numerics (fp32 precision in forward/backward).
    """
    # Delegate to the autograd function with zero_centered_gamma=False (standard RMSNorm)
    return BatchInvariantRMSNormFn.apply(x, weight, eps, False)


def _te_rmsnorm_forward_patched(self, x: torch.Tensor) -> torch.Tensor:
    """Patched TE RMSNorm.forward that routes to batch-invariant
    implementation with autograd support.
    """
    weight = getattr(self, "weight", None)
    if weight is None:
        raise RuntimeError("Batch-invariant RMSNorm requires affine weight.")
    eps = getattr(self, "eps", 1e-5)
    zero_centered_gamma = getattr(self, "zero_centered_gamma", False)
    return BatchInvariantRMSNormFn.apply(x, weight, eps, zero_centered_gamma)


def is_batch_invariant_mode_enabled():
    """Return True if global batch-invariant mode is currently enabled."""
    return _batch_invariant_MODE


_TE_NATIVE_WORKSPACE_BYTES = 1024

# Originals saved by _enable_te_native_workspace_starvation for restoration.
_TE_WORKSPACE_SIZE_FN_ORIG = None
_TE_GROUPED_WORKSPACE_FN_ORIG = None

# Originals saved by _enable_aten_gemm_workspace_starvation for restoration.
_ATEN_GEMM_ENV_ORIG: dict = {}
_ATEN_GEMM_CUBLASLT_WORKSPACE_ORIG = None
_ATEN_GEMM_BLAS_ORIG = None
_ATEN_GEMM_FALLBACK_FILTER = None
# How PyTorch's warning starts when cuBLASLt fails a GEMM and PyTorch reruns it on cuBLAS.
_CUBLASLT_FALLBACK_WARNING = "bgemm_internal_cublaslt error"


def te_supports_batch_invariant_grouped_gemm(device: int | None = None) -> bool:
    """Whether TE device-metadata GEMM has been validated on this GPU/library pair.

    This path cannot use workspace starvation. Keep the numerical validation
    boundary explicit; aligned expert padding alone does not guarantee invariance.
    """
    import transformer_engine_torch as tex

    return (
        torch.cuda.get_device_capability(device) == (10, 0) and tex.get_cublasLt_version() == 130501
    )


@lru_cache(maxsize=None)
def _get_te_native_grouped_workspace(device: int, layout: str) -> torch.Tensor:
    """Keep TE's required full workspace only on the validated grouped-GEMM path."""
    if not te_supports_batch_invariant_grouped_gemm(device):
        raise RuntimeError(
            "Batch-invariant TE device-metadata grouped GEMM requires SM100 and "
            "cuBLASLt 13.5.1. Use moe_use_grouped_tensor=False on other versions."
        )
    # Keep TN/NN/NT allocations separate: cuBLAS retains layout-specific metadata
    # in this workspace, and sharing it can corrupt forward/backward graph replay.
    return torch.empty(_TE_WORKSPACE_SIZE_FN_ORIG(), dtype=torch.uint8, device=device)


def _enable_aten_gemm_workspace_starvation():
    """Keep the aten GEMMs that a backend leaves native from splitting K.

    cuBLAS(Lt) selects split-K reduction variants per M (the co-batch token count),
    which changes the fp32 accumulation order across batch compositions. Split-K
    variants require workspace; starving the workspace disqualifies them, pinning
    every M to the same serial-K reduction recipe with the native kernels. (Tile shape
    selection may still vary with M, but M/N tiling does not affect bits: bf16
    products are exact in fp32, so only the K-reduction order matters.)

    te_native leaves every aten GEMM native; triton replaces aten::mm and aten::addmm
    but leaves aten::bmm and aten::baddbmm, which einsum lowers to.
    Three knobs must all land:
    - A zero cuBLASLt workspace. PyTorch >= 2.14 looks the size up at every GEMM, so
      setting it with torch.backends.cuda.cublaslt_workspace_size holds however late
      the mode is enabled. Earlier versions read CUBLASLT_WORKSPACE_SIZE once, at
      cuBLASLt's first GEMM, so there the mode must be enabled before the first GEMM.
      The env var is pinned on every version, which also covers child processes.
    - PyTorch's preferred BLAS library: on CUDA it defaults to cuBLAS, whose workspace
      the env pin does not starve. Prefer cuBLASLt. This relies on
      torch.backends.cuda.preferred_blas_library, which PyTorch marks experimental.
    - When cuBLASLt fails a GEMM, PyTorch warns and reruns it on cuBLAS with its full
      workspace. Raise that warning as an error while the mode is on, so a GEMM cannot
      lose invariance silently.

    Not covered: fp32 and fp64 matrix-vector and dot products (torch.mv, a matmul
    with a 1-D operand), which PyTorch always runs on cuBLAS.
    """
    import logging
    import os

    global _ATEN_GEMM_CUBLASLT_WORKSPACE_ORIG, _ATEN_GEMM_BLAS_ORIG, _ATEN_GEMM_FALLBACK_FILTER
    logger = logging.getLogger(__name__)

    cublaslt_workspace_size = getattr(torch.backends.cuda, "cublaslt_workspace_size", None)
    if not torch.cuda.is_available():
        cublaslt_workspace_size = None
    if cublaslt_workspace_size is not None and _ATEN_GEMM_CUBLASLT_WORKSPACE_ORIG is None:
        # Read the size before the env pin below, so disabling the mode restores what
        # cuBLASLt used before it. The explicit size takes precedence over the env var.
        _ATEN_GEMM_CUBLASLT_WORKSPACE_ORIG = cublaslt_workspace_size()
        cublaslt_workspace_size(0)
    # CUBLASLT_WORKSPACE_SIZE must be pinned (not setdefault): a preset value
    # (e.g. from a determinism launcher) large enough for split-K would make
    # the mode silently non-invariant on the aten GEMM path.
    for var, pinned in (("CUBLASLT_WORKSPACE_SIZE", "0"),):
        prev = os.environ.get(var)
        if prev is not None and prev != pinned:
            logger.warning(
                "Batch-invariant mode overriding %s=%s with %s "
                "(split-K disqualification requires a starved workspace).",
                var,
                prev,
                pinned,
            )
        _ATEN_GEMM_ENV_ORIG[var] = prev
        os.environ[var] = pinned
    if cublaslt_workspace_size is None and torch.cuda.is_initialized():
        logger.warning(
            "Batch-invariant mode enabled after CUDA initialization on a PyTorch "
            "without torch.backends.cuda.cublaslt_workspace_size: if cuBLASLt already "
            "ran a GEMM, it keeps its workspace, and aten GEMMs may split K and remain "
            "batch-variant. Enable batch-invariant mode before the first GEMM."
        )
    if _ATEN_GEMM_BLAS_ORIG is None and torch.cuda.is_available():
        _ATEN_GEMM_BLAS_ORIG = torch.backends.cuda.preferred_blas_library()
        torch.backends.cuda.preferred_blas_library("cublaslt")
    if _ATEN_GEMM_FALLBACK_FILTER is None:
        caller_filters = list(warnings.filters)
        warnings.filterwarnings("error", message=_CUBLASLT_FALLBACK_WARNING, category=UserWarning)
        _ATEN_GEMM_FALLBACK_FILTER = warnings.filters[0]
        # filterwarnings drops an equal rule the caller installed before prepending its own.
        # Keep the caller's rules as they were, behind the mode's, so that disabling the mode
        # removes only the mode's rule and the caller's policy and precedence survive.
        warnings.filters[1:] = caller_filters


def _disable_aten_gemm_workspace_starvation():
    """Restore the warning filters, BLAS library, workspace and env set for native aten GEMMs."""
    import os

    global _ATEN_GEMM_CUBLASLT_WORKSPACE_ORIG, _ATEN_GEMM_BLAS_ORIG, _ATEN_GEMM_FALLBACK_FILTER
    if _ATEN_GEMM_FALLBACK_FILTER is not None:
        # Match by identity: a caller's rule can equal the mode's, and must stay.
        for i, rule in enumerate(warnings.filters):
            if rule is _ATEN_GEMM_FALLBACK_FILTER:
                del warnings.filters[i]
                break
        _ATEN_GEMM_FALLBACK_FILTER = None
    if _ATEN_GEMM_BLAS_ORIG is not None:
        torch.backends.cuda.preferred_blas_library(_ATEN_GEMM_BLAS_ORIG)
        _ATEN_GEMM_BLAS_ORIG = None
    if _ATEN_GEMM_CUBLASLT_WORKSPACE_ORIG is not None:
        torch.backends.cuda.cublaslt_workspace_size(_ATEN_GEMM_CUBLASLT_WORKSPACE_ORIG)
        _ATEN_GEMM_CUBLASLT_WORKSPACE_ORIG = None
    for var, prev in _ATEN_GEMM_ENV_ORIG.items():
        if prev is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = prev
    _ATEN_GEMM_ENV_ORIG.clear()


def _enable_te_native_workspace_starvation(workspace_bytes: int = _TE_NATIVE_WORKSPACE_BYTES):
    """Make Transformer Engine's NATIVE cuBLASLt GEMMs batch-invariant via workspace starvation.

    The mechanism of _enable_aten_gemm_workspace_starvation (a starved workspace
    disqualifies split-K), applied to TE's own workspace: TE (<= 2.15 verified)
    hardcodes 32MiB in get_cublas_workspace_size_bytes() and ignores
    CUBLASLT_WORKSPACE_SIZE, so the env pin alone never engages for TE-launched
    GEMMs — patch the size fn and clear its lru_cache.
    """
    global _TE_GROUPED_WORKSPACE_FN_ORIG, _TE_WORKSPACE_SIZE_FN_ORIG
    try:
        import transformer_engine.pytorch.cpp_extensions.gemm as _te_gemm_mod

        if _TE_WORKSPACE_SIZE_FN_ORIG is None and hasattr(
            _te_gemm_mod, "get_cublas_workspace_size_bytes"
        ):
            _TE_WORKSPACE_SIZE_FN_ORIG = _te_gemm_mod.get_cublas_workspace_size_bytes
            _te_gemm_mod.get_cublas_workspace_size_bytes = lambda: workspace_bytes
            if hasattr(getattr(_te_gemm_mod, "get_cublas_workspace", None), "cache_clear"):
                _te_gemm_mod.get_cublas_workspace.cache_clear()
        # Only device-metadata grouped GEMM needs the full workspace. Gate that
        # exception at dispatch, including BF16 modules in a mixed recipe; dense
        # and legacy grouped GEMMs retain their restricted workspace.
        if _TE_GROUPED_WORKSPACE_FN_ORIG is None and hasattr(
            _te_gemm_mod, "_get_grouped_cublas_workspace"
        ):
            _TE_GROUPED_WORKSPACE_FN_ORIG = _te_gemm_mod._get_grouped_cublas_workspace
            if hasattr(_TE_GROUPED_WORKSPACE_FN_ORIG, "cache_clear"):
                _TE_GROUPED_WORKSPACE_FN_ORIG.cache_clear()
            _get_te_native_grouped_workspace.cache_clear()
            _te_gemm_mod._get_grouped_cublas_workspace = _get_te_native_grouped_workspace
    except ImportError:
        pass


def _disable_te_native_workspace_starvation():
    """Restore the TE workspace functions patched by the te_native backend."""
    global _TE_GROUPED_WORKSPACE_FN_ORIG, _TE_WORKSPACE_SIZE_FN_ORIG
    if _TE_GROUPED_WORKSPACE_FN_ORIG is not None:
        _get_te_native_grouped_workspace.cache_clear()
        try:
            import transformer_engine.pytorch.cpp_extensions.gemm as _te_gemm_mod

            _te_gemm_mod._get_grouped_cublas_workspace = _TE_GROUPED_WORKSPACE_FN_ORIG
            if hasattr(_TE_GROUPED_WORKSPACE_FN_ORIG, "cache_clear"):
                _TE_GROUPED_WORKSPACE_FN_ORIG.cache_clear()
        except ImportError:
            pass
        _TE_GROUPED_WORKSPACE_FN_ORIG = None
    if _TE_WORKSPACE_SIZE_FN_ORIG is not None:
        try:
            import transformer_engine.pytorch.cpp_extensions.gemm as _te_gemm_mod

            _te_gemm_mod.get_cublas_workspace_size_bytes = _TE_WORKSPACE_SIZE_FN_ORIG
            if hasattr(getattr(_te_gemm_mod, "get_cublas_workspace", None), "cache_clear"):
                _te_gemm_mod.get_cublas_workspace.cache_clear()
        except ImportError:
            pass
        _TE_WORKSPACE_SIZE_FN_ORIG = None


_BATCH_INVARIANT_COLLECTIVE = "ordered"


def get_batch_invariant_collective() -> str:
    """Return the active batch-invariant cross-rank combine collective."""
    return _BATCH_INVARIANT_COLLECTIVE


def get_batch_invariant_backend() -> str:
    """Return the active batch-invariant GEMM backend name."""
    return _BATCH_INVARIANT_BACKEND


def enable_batch_invariant_mode(backend: str = "te_native", collective: str = "ordered"):
    """Enable global batch-invariant mode and patch Aten/TE kernels.

    Args:
        backend: which kernel to dispatch `aten::mm`/`aten::addmm` through.
            "te_native" (default) keeps the native cuBLASLt kernels (aten and TE)
            and obtains invariance via workspace starvation instead of kernel
            substitution. "triton" routes dense GEMMs through the batch-invariant
            Triton `matmul_persistent` kernel (works for bf16/fp16/fp32 and on any
            CUDA device). Both keep TE's native grouped GEMMs under the same
            workspace starvation. "deepgemm" is deprecated and runs as "te_native".
            The aten GEMMs a backend leaves native (all of them for "te_native";
            `aten::bmm`/`aten::baddbmm`, which einsum lowers to, for "triton")
            run on cuBLASLt with a starved workspace.
    """
    global _batch_invariant_MODE, _batch_invariant_LIB, _BATCH_INVARIANT_BACKEND
    global _BATCH_INVARIANT_COLLECTIVE
    if _batch_invariant_MODE:
        return
    assert collective in ("ordered", "multimem"), f"Unknown collective {collective!r}"
    _BATCH_INVARIANT_COLLECTIVE = collective
    backend = _resolve_backend(backend)
    if backend not in _BATCH_INVARIANT_BACKENDS:
        raise ValueError(
            f"Unknown batch-invariant backend {backend!r}; "
            f"expected one of {_BATCH_INVARIANT_BACKENDS}."
        )
    _BATCH_INVARIANT_BACKEND = backend
    dispatch_key = getattr(torch.accelerator.current_accelerator(), "type", "cpu").upper()
    _batch_invariant_MODE = True
    _batch_invariant_LIB = torch.library.Library("aten", "IMPL")
    # Every backend leaves aten GEMMs native: te_native all of them, triton aten::bmm
    # and aten::baddbmm. Keep those from splitting K.
    _enable_aten_gemm_workspace_starvation()
    # TE's native cuBLASLt GEMMs are batch-invariant under a starved workspace too (split-K
    # disqualified => fixed K-reduction recipe at every M). te_native relies on it for
    # every TE GEMM; under "triton" it covers the TE GEMMs not substituted, the grouped GEMMs.
    _enable_te_native_workspace_starvation()
    if backend != "te_native":
        _batch_invariant_LIB.impl("aten::mm", mm_batch_invariant, dispatch_key)
        _batch_invariant_LIB.impl("aten::mm.out", mm_out_batch_invariant, dispatch_key)
        _batch_invariant_LIB.impl("aten::addmm", addmm_batch_invariant, dispatch_key)
    _batch_invariant_LIB.impl("aten::_log_softmax", _log_softmax_batch_invariant, dispatch_key)
    _batch_invariant_LIB.impl("aten::mean.dim", mean_batch_invariant, dispatch_key)
    # Also patch Transformer Engine kernels when available. Under te_native
    # BOTH skips are set, so no TE kernel is substituted: dense GEMMs stay
    # native under the starved workspace, device-metadata grouped GEMMs keep
    # their required full workspace only on validated GPU/library versions, and norms
    # stay native under the 64-multiple alignment discipline. (The TE attention
    # version gate is a separate standalone assert, not part of this patch.)
    if backend == "te_native":
        # te_native also keeps TE's NATIVE RMSNorm: its M%32 reduction
        # bit-class is held constant by the 64-multiple alignment discipline
        # (CUDA-graph bucket floor + eager TOKEN_ROUNDER + scoring-side
        # sequence-length rounding), so no kernel substitution is needed.
        _te_patch_for_batch_invariant(skip_gemm=True, skip_rmsnorm=True)
    else:
        _te_patch_for_batch_invariant()
    # Pin the Mamba autotuners so rollout and training processes can't end
    # up on different tile configs (and therefore different fp32 reduction
    # orders) through autotune timing noise.
    _pin_mamba_autotuners()


def disable_batch_invariant_mode():
    """Disable global batch-invariant mode and restore original kernels."""
    global _batch_invariant_MODE, _batch_invariant_LIB
    if _batch_invariant_LIB is not None:
        _batch_invariant_LIB._destroy()
    _batch_invariant_MODE = False
    _batch_invariant_LIB = None
    # Restore Transformer Engine kernels if previously patched
    _te_unpatch_for_batch_invariant()
    _disable_te_native_workspace_starvation()
    _disable_aten_gemm_workspace_starvation()
    _unpin_mamba_autotuners()


# (autotuner, original configs list) pairs saved by _pin_mamba_autotuners.
_PINNED_AUTOTUNERS: list = []

# Rollout uses the repo kernels while training uses mamba_ssm. Pin a config
# present in both copies so autotune timing cannot change the reduction order.
_PINNED_MAMBA_CONFIGS = {
    "_bmm_chunk_fwd_kernel": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32},
    "_chunk_scan_fwd_kernel": {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
    "_chunk_state_fwd_kernel": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32},
    "_chunk_cumsum_fwd_kernel": {"BLOCK_SIZE_H": 8},
    "_state_passing_fwd_kernel": {"BLOCK_SIZE": 1024},
}


def _pin_mamba_autotuners():
    """Pin the Mamba chunked-scan forward kernels to fixed tile configs.

    BLOCK sizes determine the fp32 reduction grouping inside tl.dot loops,
    so rollout/train parity needs the inference process (repo ssd_* kernels)
    and the training process (mamba_ssm package kernels) to pick the same
    config. Triton's autotuner re-benchmarks per process and timing noise
    can flip the winner; we've seen that break parity in practice. Pinning
    both sides to the same config removes the benchmark from the loop.

    Only the five forward kernels matter for parity; backward kernels only
    affect gradients.
    """
    global _PINNED_AUTOTUNERS
    try:
        from triton.runtime.autotuner import Autotuner
    except ImportError:
        return

    kernels = []
    try:
        from megatron.core.ssm.ops.mamba2 import ssd_bmm as r_bmm
        from megatron.core.ssm.ops.mamba2 import ssd_chunk_scan as r_scan
        from megatron.core.ssm.ops.mamba2 import ssd_chunk_state as r_state
        from megatron.core.ssm.ops.mamba2 import ssd_state_passing as r_pass

        kernels += [
            r_bmm._bmm_chunk_fwd_kernel,
            r_scan._chunk_scan_fwd_kernel,
            r_state._chunk_cumsum_fwd_kernel,
            r_state._chunk_state_fwd_kernel,
            r_pass._state_passing_fwd_kernel,
        ]
    except ImportError:
        pass
    try:
        from mamba_ssm.ops.triton import ssd_bmm as p_bmm
        from mamba_ssm.ops.triton import ssd_chunk_scan as p_scan
        from mamba_ssm.ops.triton import ssd_chunk_state as p_state
        from mamba_ssm.ops.triton import ssd_state_passing as p_pass

        kernels += [
            p_bmm._bmm_chunk_fwd_kernel,
            p_scan._chunk_scan_fwd_kernel,
            p_state._chunk_cumsum_fwd_kernel,
            p_state._chunk_state_fwd_kernel,
            p_pass._state_passing_fwd_kernel,
        ]
    except (ImportError, AttributeError):
        pass

    for kernel in kernels:
        if not isinstance(kernel, Autotuner) or len(kernel.configs) <= 1:
            continue
        name = getattr(getattr(kernel, "fn", None), "__name__", "")
        expected = _PINNED_MAMBA_CONFIGS[name]
        chosen = next(
            cfg
            for cfg in kernel.configs
            if all(cfg.kwargs.get(key) == value for key, value in expected.items())
        )
        _PINNED_AUTOTUNERS.append((kernel, kernel.configs))
        kernel.configs = [chosen]
        if hasattr(kernel, "cache"):
            kernel.cache.clear()


def _unpin_mamba_autotuners():
    """Restore the original autotune config lists saved by _pin_mamba_autotuners."""
    global _PINNED_AUTOTUNERS
    for kernel, original in _PINNED_AUTOTUNERS:
        kernel.configs = original
        if hasattr(kernel, "cache"):
            kernel.cache.clear()
    _PINNED_AUTOTUNERS = []


@contextlib.contextmanager
def set_batch_invariant_mode(enabled: bool = True, backend: Optional[str] = None):
    """Context manager to toggle global batch-invariant mode.

    When `enabled` is True, batch-invariant kernels are enabled for the duration of
    the context; when False, they are disabled for the duration. This implementation
    is re-entrant and correctly restores the previous state even under nesting.
    The helper default remains "triton" for tests that exercise non-bf16 operators.
    """
    global _batch_invariant_MODE, _batch_invariant_LIB
    # Save the previous on/off state so we can correctly restore it, even under
    # nested usage or when toggling from True->False inside an outer True scope.
    prev_enabled = _batch_invariant_MODE
    prev_backend = _BATCH_INVARIANT_BACKEND
    if backend is not None:
        backend = _resolve_backend(backend)

    # Apply the requested state only if it differs from the current one.
    if enabled and not prev_enabled:
        enable_batch_invariant_mode(backend=backend or "triton")
    elif enabled and prev_enabled and backend is not None and backend != prev_backend:
        raise RuntimeError(
            "Cannot switch batch-invariant backend inside an active context "
            f"(active={prev_backend!r}, requested={backend!r})."
        )
    elif not enabled and prev_enabled:
        disable_batch_invariant_mode()

    try:
        yield
    finally:
        # Restore the previous state. If we turned batch-invariant mode on at
        # entry, turn it off here. If we turned it off at entry (inside an
        # outer True scope), turn it back on.
        if enabled and not prev_enabled:
            disable_batch_invariant_mode()
        elif not enabled and prev_enabled:
            enable_batch_invariant_mode(backend=prev_backend)
