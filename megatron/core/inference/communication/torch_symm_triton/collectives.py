# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from typing import Optional
from unittest.mock import MagicMock

import torch

from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl

    from megatron.core.inference.triton_pdl import gdc_wait, pdl_kwargs

    HAVE_TRITON = True
except ImportError:
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()
    HAVE_TRITON = False
try:
    from torch._C._distributed_c10d import _SymmetricMemory
except ImportError:
    _SymmetricMemory = MagicMock()

from .barrier import symm_mem_sync
from .kernel_config import SYMM_MEM_KERNEL_CONFIG
from .multimem_asm import ld_128, st_128
from .utils import are_tensors_nvls_eligible, get_flat_tid, sync_threads


@triton.jit
def _ag_phase(
    local_ptr, multicast_ptr, byte_offset, numel, BLOCK_SIZE, NUMEL_PER_THREAD, RANK, WORLD_SIZE
):
    """
    Core all-gather phase: load from local memory, multicast-store to symmetric buffer.
    This is the building block for both single-tensor and fused multi-tensor all-gathers.

    Each thread handles 128-bit (NUMEL_PER_THREAD elements) at a time.
    byte_offset locates the tensor within the multicast buffer.

    """
    pid = tl.program_id(axis=0)
    tid = get_flat_tid()

    numel_128 = numel // NUMEL_PER_THREAD
    numel_per_rank = tl.cdiv(numel_128, WORLD_SIZE)
    block_start = pid * BLOCK_SIZE

    while block_start < numel_per_rank:
        offsets = block_start + tid
        mask = offsets < numel_per_rank

        # byte_offset // 8 -> converts byte offset to uint64 offset
        # RANK * numel_per_rank -> start of our rank's segment
        # * 2 -> each 128-bit pack is 2 uint64s
        multicast_ptrs = (
            multicast_ptr.to(tl.pointer_type(tl.uint64))
            + byte_offset // 8
            + (RANK * numel_per_rank + offsets) * 2
        )
        local_ptrs = local_ptr.to(tl.pointer_type(tl.uint64)) + offsets * 2
        x, y, z, w = ld_128(local_ptrs, mask=mask, multicast_op=False)
        st_128(multicast_ptrs, x, y, z, w, mask=mask, multicast_op=True)

        block_start += tl.num_programs(axis=0) * BLOCK_SIZE


@triton.jit
def _multimem_all_gather_kernel(
    local_ptr,
    multicast_ptr,
    signal_pad_ptrs,
    numel,
    byte_offset,
    BLOCK_SIZE: tl.constexpr,
    NUMEL_PER_THREAD: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BARRIER_BEFORE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Single-tensor multicast all-gather kernel."""
    if USE_PDL:
        gdc_wait()
    if BARRIER_BEFORE:
        # Ensure every rank has finished reading the previous contents before
        # this all-gather reuses the symmetric buffer. The usual RS -> AG
        # sequence gets this ordering from the reduce-scatter; consecutive AGs
        # must request it explicitly.
        symm_mem_sync(
            signal_pad_ptrs,
            None,
            RANK,
            WORLD_SIZE,
            hasPreviousMemAccess=True,
            hasSubsequentMemAccess=True,
        )
        sync_threads()

    _ag_phase(
        local_ptr, multicast_ptr, byte_offset, numel, BLOCK_SIZE, NUMEL_PER_THREAD, RANK, WORLD_SIZE
    )
    sync_threads()
    symm_mem_sync(
        signal_pad_ptrs,
        None,
        RANK,
        WORLD_SIZE,
        hasPreviousMemAccess=True,
        hasSubsequentMemAccess=True,
    )


@triton.jit
def _multimem_all_gather_3_kernel(
    local_ptr_0,
    local_ptr_1,
    local_ptr_2,
    multicast_ptr,
    signal_pad_ptrs,
    numel_0,
    byte_offset_0,
    numel_1,
    byte_offset_1,
    numel_2,
    byte_offset_2,
    BLOCK_SIZE: tl.constexpr,
    NUMEL_PER_THREAD: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
):
    """
    Fused 3-tensor multicast all-gather. Processes three tensors in sequence
    then synchronizes once, eliminating 2 kernel launches and 2 barriers
    compared to three separate multimem_all_gather calls.
    """
    _ag_phase(
        local_ptr_0,
        multicast_ptr,
        byte_offset_0,
        numel_0,
        BLOCK_SIZE,
        NUMEL_PER_THREAD,
        RANK,
        WORLD_SIZE,
    )
    _ag_phase(
        local_ptr_1,
        multicast_ptr,
        byte_offset_1,
        numel_1,
        BLOCK_SIZE,
        NUMEL_PER_THREAD,
        RANK,
        WORLD_SIZE,
    )
    _ag_phase(
        local_ptr_2,
        multicast_ptr,
        byte_offset_2,
        numel_2,
        BLOCK_SIZE,
        NUMEL_PER_THREAD,
        RANK,
        WORLD_SIZE,
    )
    sync_threads()
    symm_mem_sync(
        signal_pad_ptrs,
        None,
        RANK,
        WORLD_SIZE,
        hasPreviousMemAccess=True,
        hasSubsequentMemAccess=True,
    )


@triton.jit
def _multimem_reduce_scatter_kernel(
    local_ptr,
    multicast_ptr,
    signal_pad_ptrs,
    numel,
    byte_offset,
    BLOCK_SIZE: tl.constexpr,
    NUMEL_PER_THREAD: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    REDUCE_F32: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    """
    Triton kernel to perform multicast reduce-scatter over nvlink using multimem instructions.
    When REDUCE_F32=True, uses fp32 reduction instead of bf16x2 reduction.
    """
    if USE_PDL:
        gdc_wait()
    symm_mem_sync(
        signal_pad_ptrs,
        None,
        RANK,
        WORLD_SIZE,
        hasPreviousMemAccess=False,
        hasSubsequentMemAccess=False,
    )
    sync_threads()

    pid = tl.program_id(axis=0)
    tid = get_flat_tid()

    # From this point on, we pretend each element is 128-bit
    numel = numel // NUMEL_PER_THREAD
    numel_per_rank = tl.cdiv(numel, WORLD_SIZE)
    block_start = pid * BLOCK_SIZE

    while block_start < numel_per_rank:
        offsets = block_start + tid
        mask = offsets < numel_per_rank

        # Each pointer points to a 128-bit bit pack; byte_offset // 8 locates the input
        # tensor within the multicast buffer (in uint64 units).
        multicast_ptrs = (
            multicast_ptr.to(tl.pointer_type(tl.uint64))
            + byte_offset // 8
            + (RANK * numel_per_rank + offsets) * 2
        )
        local_ptrs = local_ptr.to(tl.pointer_type(tl.uint64)) + offsets * 2
        x, y, z, w = ld_128(multicast_ptrs, mask=mask, multicast_op=True, reduce_f32=REDUCE_F32)
        st_128(local_ptrs, x, y, z, w, mask=mask, multicast_op=False)

        block_start += tl.num_programs(axis=0) * BLOCK_SIZE


# ── Python wrappers ─────────────────────────────────────────────────────────

# Do not autotune BLOCK_SIZE or the number of blocks with Triton. The grid is derived from
# BLOCK_SIZE, and every rank must launch the same grid of at most max_num_blocks blocks, or
# the barrier overflows the signal pad or hangs. See kernel_config.py.
_DEFAULT_KERNEL_CONFIG = {
    "max_num_blocks": SYMM_MEM_KERNEL_CONFIG.max_num_blocks,
    "num_warps": SYMM_MEM_KERNEL_CONFIG.max_block_size // SYMM_MEM_KERNEL_CONFIG.warp_size,
    "BLOCK_SIZE": SYMM_MEM_KERNEL_CONFIG.max_block_size,
}


def _kernel_launch_config(element_size: int, max_numel: int, world_size: int, **kwargs):
    """Compute kernel launch config shared by all collective wrappers.

    Args:
        element_size: bytes per element (e.g. 2 for bf16).
        max_numel: largest tensor numel (determines grid size).
        world_size: number of ranks.

    Returns:
        (numel_per_thread, num_blocks, config) tuple.
    """
    config = {k: kwargs.get(k, v) for k, v in _DEFAULT_KERNEL_CONFIG.items()}
    numel_per_thread = 128 // (element_size * 8)
    num_threads = triton.cdiv(max_numel // numel_per_thread, world_size)
    num_blocks = min(triton.cdiv(num_threads, config["BLOCK_SIZE"]), config["max_num_blocks"])
    SYMM_MEM_KERNEL_CONFIG.check_num_blocks(num_blocks)
    return numel_per_thread, num_blocks, config


def symm_mem_byte_offset(
    tensor: torch.Tensor,
    symm_mem_hdl: _SymmetricMemory,
    byte_offset: Optional[int] = None,
    alignment: int = 16,
    name: str = "tensor",
) -> int:
    """Return the byte offset of ``tensor`` within this rank's symmetric buffer.

    The multimem kernels address the symmetric buffer through its multicast (or peer)
    pointers plus a byte offset, so the offset must be the one of the tensor the caller
    passes in; otherwise a view that does not start at the beginning of the buffer is
    silently read from, or written to, the wrong bytes.

    Args:
        tensor: a contiguous view into the symmetric buffer of ``symm_mem_hdl``.
        symm_mem_hdl: symmetric memory handle of the buffer.
        byte_offset: offset passed explicitly by the caller, if any. It must equal the
            tensor's own offset.
        alignment: required alignment of the offset in bytes (16 for 128-bit NVLS access).
        name: the tensor's name in error messages.

    Raises:
        ValueError: if ``tensor`` is not contiguous, does not lie entirely inside the
            symmetric buffer, its offset is not ``alignment``-byte aligned, or it does not
            match an explicit ``byte_offset``.
    """
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be a contiguous view into the symmetric memory buffer.")
    offset = tensor.data_ptr() - symm_mem_hdl.buffer_ptrs[symm_mem_hdl.rank]
    nbytes = tensor.numel() * tensor.element_size()
    if offset < 0 or offset + nbytes > symm_mem_hdl.buffer_size:
        raise ValueError(
            f"{name} ({nbytes} bytes at byte offset {offset}) does not lie inside the "
            f"symmetric memory buffer ({symm_mem_hdl.buffer_size} bytes)."
        )
    if offset % alignment != 0:
        raise ValueError(
            f"{name} starts at byte offset {offset} in the symmetric memory buffer, which is "
            f"not {alignment}-byte aligned as NVLS multimem access requires."
        )
    if byte_offset is not None and byte_offset != offset:
        raise ValueError(
            f"byte_offset={byte_offset} does not match the offset of {name} in the symmetric "
            f"memory buffer ({offset})."
        )
    return offset


def multimem_all_gather(
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    symm_mem_hdl: _SymmetricMemory,
    byte_offset: Optional[int] = None,
    barrier_before: bool = False,
    **kwargs,
) -> torch.Tensor:
    """
    Multicast all-gather for a single tensor.
    Output tensor must be a contiguous, 16-byte aligned view into the symmetric memory
    buffer; the gather writes to its location in the buffer. ``byte_offset`` is optional:
    when given, it must equal the output tensor's offset in the buffer.
    Input tensor can be a regular torch tensor.

    ``barrier_before`` inserts a pre-all-gather barrier so every rank has finished
    reading the buffer's previous contents before this all-gather overwrites them.
    It must be set by the caller whenever this all-gather directly follows another
    all-gather on the same symmetric buffer with no reduce-scatter in between (a
    reduce-scatter already establishes that ordering inside its own kernel).
    """
    assert HAVE_TRITON, "Triton is required for multimem all-gather."
    assert are_tensors_nvls_eligible(
        input_tensor
    ), "Input tensor must be 16-byte divisible on Hopper+ for NVLS."
    assert (
        output_tensor.numel() % input_tensor.numel() == 0
        and output_tensor.numel() // input_tensor.numel() == symm_mem_hdl.world_size
    ), "Output numel must be exactly world_size * input numel for all-gather."
    byte_offset = symm_mem_byte_offset(output_tensor, symm_mem_hdl, byte_offset, name="output")

    numel_per_thread, num_blocks, config = _kernel_launch_config(
        input_tensor.element_size(), output_tensor.numel(), symm_mem_hdl.world_size, **kwargs
    )
    _multimem_all_gather_kernel[(num_blocks, 1, 1)](
        input_tensor.data_ptr(),
        symm_mem_hdl.multicast_ptr,
        symm_mem_hdl.signal_pad_ptrs_dev,
        numel=output_tensor.numel(),
        byte_offset=byte_offset,
        BLOCK_SIZE=config["BLOCK_SIZE"],
        NUMEL_PER_THREAD=numel_per_thread,
        RANK=symm_mem_hdl.rank,
        WORLD_SIZE=symm_mem_hdl.world_size,
        BARRIER_BEFORE=barrier_before,
        num_warps=config["num_warps"],
        **pdl_kwargs(),
    )

    return output_tensor


def multimem_all_gather_fused(
    output_0: torch.Tensor,
    input_0: torch.Tensor,
    byte_offset_0: int,
    output_1: torch.Tensor,
    input_1: torch.Tensor,
    byte_offset_1: int,
    output_2: torch.Tensor,
    input_2: torch.Tensor,
    byte_offset_2: int,
    symm_mem_hdl: _SymmetricMemory,
    **kwargs,
) -> None:
    """
    Fused 3-tensor multicast all-gather. Equivalent to calling multimem_all_gather
    three times but with a single kernel launch and a single barrier.

    All tensors must share the same symmetric memory handle. Each output must be a
    contiguous, 16-byte aligned view into the symmetric memory buffer, and each
    byte_offset_i must equal output_i's offset in the buffer.
    """
    assert HAVE_TRITON, "Triton is required for multimem all-gather."
    assert are_tensors_nvls_eligible(
        input_0, input_1, input_2
    ), "All input tensors must be 16-byte divisible on Hopper+ for NVLS."
    for inp, out in [(input_0, output_0), (input_1, output_1), (input_2, output_2)]:
        assert (
            out.numel() % inp.numel() == 0 and out.numel() // inp.numel() == symm_mem_hdl.world_size
        ), "Output numel must be exactly world_size * input numel for all-gather."
    byte_offset_0 = symm_mem_byte_offset(output_0, symm_mem_hdl, byte_offset_0, name="output_0")
    byte_offset_1 = symm_mem_byte_offset(output_1, symm_mem_hdl, byte_offset_1, name="output_1")
    byte_offset_2 = symm_mem_byte_offset(output_2, symm_mem_hdl, byte_offset_2, name="output_2")

    max_numel = max(output_0.numel(), output_1.numel(), output_2.numel())

    numel_per_thread, num_blocks, config = _kernel_launch_config(
        input_0.element_size(), max_numel, symm_mem_hdl.world_size, **kwargs
    )
    _multimem_all_gather_3_kernel[(num_blocks, 1, 1)](
        input_0.data_ptr(),
        input_1.data_ptr(),
        input_2.data_ptr(),
        symm_mem_hdl.multicast_ptr,
        symm_mem_hdl.signal_pad_ptrs_dev,
        numel_0=output_0.numel(),
        byte_offset_0=byte_offset_0,
        numel_1=output_1.numel(),
        byte_offset_1=byte_offset_1,
        numel_2=output_2.numel(),
        byte_offset_2=byte_offset_2,
        BLOCK_SIZE=config["BLOCK_SIZE"],
        NUMEL_PER_THREAD=numel_per_thread,
        RANK=symm_mem_hdl.rank,
        WORLD_SIZE=symm_mem_hdl.world_size,
        num_warps=config["num_warps"],
    )


def multimem_reduce_scatter(
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    symm_mem_hdl: _SymmetricMemory,
    **kwargs,
) -> torch.Tensor:
    """
    Multicast reduce-scatter for a single tensor.
    Input tensor must be a contiguous, 16-byte aligned view into the symmetric memory
    buffer; the reduction reads it at its location in the buffer.
    Output tensor can be a regular torch tensor.
    Supports bfloat16 and float32 dtypes.
    """
    assert HAVE_TRITON, "Triton is required for multimem reduce-scatter."
    assert input_tensor.dtype in (
        torch.bfloat16,
        torch.float32,
    ), f"Only bfloat16 and float32 are supported, got {input_tensor.dtype}"
    assert (
        input_tensor.dtype == output_tensor.dtype
    ), f"Input and output dtypes must match: {input_tensor.dtype} vs {output_tensor.dtype}"
    assert are_tensors_nvls_eligible(
        output_tensor
    ), "Output tensor must be 16-byte divisible on Hopper+ for NVLS."
    assert (
        input_tensor.numel() % output_tensor.numel() == 0
        and input_tensor.numel() // output_tensor.numel() == symm_mem_hdl.world_size
    ), "Input numel must be exactly world_size * output numel for reduce-scatter."

    byte_offset = symm_mem_byte_offset(input_tensor, symm_mem_hdl, name="input")

    reduce_f32 = input_tensor.dtype == torch.float32
    numel_per_thread, num_blocks, config = _kernel_launch_config(
        output_tensor.element_size(), input_tensor.numel(), symm_mem_hdl.world_size, **kwargs
    )
    _multimem_reduce_scatter_kernel[(num_blocks, 1, 1)](
        output_tensor.data_ptr(),
        symm_mem_hdl.multicast_ptr,
        symm_mem_hdl.signal_pad_ptrs_dev,
        numel=input_tensor.numel(),
        byte_offset=byte_offset,
        BLOCK_SIZE=config["BLOCK_SIZE"],
        NUMEL_PER_THREAD=numel_per_thread,
        RANK=symm_mem_hdl.rank,
        WORLD_SIZE=symm_mem_hdl.world_size,
        num_warps=config["num_warps"],
        REDUCE_F32=reduce_f32,
        **pdl_kwargs(),
    )

    return output_tensor
