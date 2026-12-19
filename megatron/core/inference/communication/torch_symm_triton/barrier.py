# Copyright (c) Meta Platforms, Inc. and affiliates.

# Adapted from:
# https://github.com/meta-pytorch/kraken/blob/819d403b439c7fcb2ca15319dfb3ca9b63f5baee/kraken/_ptx_utils/symm_mem_barrier.py

from unittest.mock import MagicMock

import torch

from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = MagicMock()
    tl = MagicMock()
    triton.jit = null_decorator

from .utils import get_flat_bid, get_flat_tid


@triton.jit
def _send_signal(addrs, sem: tl.constexpr):
    tl.inline_asm_elementwise(
        f"""
        {{
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.{sem}.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }}
        """,
        "=r, l",
        [addrs],
        dtype=addrs.dtype,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal(addrs, sem: tl.constexpr):
    tl.inline_asm_elementwise(
        f"""
        {{
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.{sem}.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }}
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def symm_mem_sync(
    signal_pad_ptrs,
    block_id,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    hasPreviousMemAccess: tl.constexpr = False,
    hasSubsequentMemAccess: tl.constexpr = False,
):
    """
    Synchronizes blocks with matching block_id across participating devices.

    Note: the function itself is not a system level barrier/fence. It is a
    building block for expressing different synchronization patterns.

    Pattern 0: Ensures that all writes to symm_mem buffers from previous
    kernels across all devices are visible to the current kernel:

        symm_mem_sync(..., hasPreviousMemAccess=False, hasSubsequentMemAccess=True)

    Pattern 1: Ensures that all writes to symm_mem buffers from the current
    block are visible to all remote blocks with matching blockIdx:

        symm_mem_sync(..., hasPreviousMemAccess=True, hasSubsequentMemAccess=True)

    Pattern 2: Ensures that symm_mem buffers read by the current kernel are safe
    for writing by subsequent kernels across all devices.

        symm_mem_sync(..., hasPreviousMemAccess=True, hasSubsequentMemAccess=False)

    CUDA graph friendliness:

        This barrier operates through atomic operations on a zero-filled signal
        pad, which resets to a zero-filled state after each successful
        synchronization. This design eliminates the need for incrementing a
        flag from host.
    """
    if block_id is None:
        block_id = get_flat_bid()
    flat_tid = get_flat_tid()

    # tl.arange needs a power-of-two length, so pad the rank vector for any other world size
    # (e.g. TP 3). Lane i is held by thread i and only threads below world_size signal (see
    # below), so the padded lanes never touch a signal pad; their loads are masked.
    remote_ranks = tl.arange(0, triton.next_power_of_2(world_size))
    signal_pad_ptrs = signal_pad_ptrs.to(tl.pointer_type(tl.uint64))
    remote_signal_pad_addrs = tl.load(
        signal_pad_ptrs + remote_ranks, mask=remote_ranks < world_size, other=0
    ).to(tl.pointer_type(tl.uint32))
    send_addrs = remote_signal_pad_addrs + block_id * world_size + rank

    local_signal_pad_addr = tl.load(signal_pad_ptrs + rank).to(tl.pointer_type(tl.uint32))
    wait_addrs = local_signal_pad_addr + block_id * world_size + remote_ranks

    if flat_tid < world_size:
        _send_signal(send_addrs, "release" if hasPreviousMemAccess else "relaxed")
        _wait_signal(wait_addrs, "acquire" if hasSubsequentMemAccess else "relaxed")


@triton.jit
def symm_mem_sync_if(
    enabled: tl.constexpr,
    signal_pad_ptrs,
    block_id,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    hasPreviousMemAccess: tl.constexpr = False,
    hasSubsequentMemAccess: tl.constexpr = False,
):
    """Run `symm_mem_sync` only when `enabled` is true.

    Normally every block of a collective waits at a cross-GPU barrier. When prefill and
    decode run collectives on the same GPU at the same time, the waiting blocks of one can
    hold the SMs the other needs, and the GPUs deadlock. With ``decoupled_barriers=True``
    the launcher passes ``enabled=False`` and calls ``symm_mem_hdl.barrier()`` before and
    after the kernel instead. That barrier is a one-block kernel on the current stream. It
    makes earlier writes visible to peers and peer writes visible to later work. Each thread
    then has at most one waiting block at a time.
    """
    if enabled:
        symm_mem_sync(
            signal_pad_ptrs,
            block_id,
            rank,
            world_size,
            hasPreviousMemAccess=hasPreviousMemAccess,
            hasSubsequentMemAccess=hasSubsequentMemAccess,
        )


def _default_group_timeout_ms() -> int:
    """Return the default process group's timeout in milliseconds, or 0 if there is none.

    PyTorch has no public way to read a group's timeout, so this reads the CUDA backend's
    options. A world without a CUDA backend (for example gloo only) gives 0.
    """
    if not torch.distributed.is_initialized():
        return 0
    try:
        backend = torch.distributed.group.WORLD._get_backend(torch.device("cuda"))
    except RuntimeError:
        return 0
    return int(backend.options._timeout.total_seconds() * 1000)


def decoupled_barrier(symm_mem_hdl) -> None:
    """Run the one-block barrier kernel used for decoupled barriers (see `symm_mem_sync_if`).

    Like an NCCL collective under its watchdog, it does not wait for a peer forever. After
    the default process group's timeout it traps on the device, which fails the
    process with a CUDA error. This catches a peer process that has died.
    """
    symm_mem_hdl.barrier(timeout_ms=_default_group_timeout_ms())
