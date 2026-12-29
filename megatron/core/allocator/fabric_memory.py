# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Memory pools whose allocations a process on another node can import.

Transports that read peer GPU memory through CUDA IPC handles (for example UCX's
``cuda_ipc`` transport under NIXL) export whichever handle the allocation supports:

* ``cudaMalloc`` memory (the default PyTorch caching allocator) only has a legacy
  CUDA IPC handle, which a process on another node cannot open. Across nodes the
  transport then falls back to the network (RDMA), even when both GPUs share a
  multi-node NVLink (MNNVL) domain such as a GB200/GB300 NVL72 rack.
* CUDA VMM memory created with ``CU_MEM_HANDLE_TYPE_FABRIC`` can be imported by any
  process in the same NVLink domain (through an IMEX channel), so the read runs over
  NVLink.

``create_fabric_mem_pool`` returns a ``torch.cuda.MemPool`` backed by Megatron's VMM
allocator (``vmm_symm_allocator``), which requests FABRIC handles when the device
supports them.
"""

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# CUDA discovers IMEX channel device nodes at this driver-defined path. A different
# directory would change our probe without changing which channels CUDA can use.
_IMEX_CHANNEL_DIR = "/dev/nvidia-caps-imex-channels"


def fabric_handles_available(device: Optional[int] = None) -> bool:
    """Whether this process can create and share CUDA FABRIC memory handles.

    Requires an IMEX channel device (cross-node FABRIC handle import goes through the
    IMEX daemon) and, when ``cuda-python`` is installed, a device that reports
    ``CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED``. Without ``cuda-python`` the
    device check is left to the VMM allocator, which drops FABRIC if ``cuMemCreate``
    rejects it.
    """
    try:
        if not os.listdir(_IMEX_CHANNEL_DIR):
            return False
    except OSError:
        return False
    try:
        from cuda.bindings import driver  # type: ignore[import-not-found]
    except ImportError:
        return True
    ordinal = torch.cuda.current_device() if device is None else device
    err, cu_device = driver.cuDeviceGet(ordinal)
    if err != driver.CUresult.CUDA_SUCCESS:
        return False
    err, supported = driver.cuDeviceGetAttribute(
        driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, cu_device
    )
    return err == driver.CUresult.CUDA_SUCCESS and bool(supported)


def create_fabric_mem_pool(required: Optional[bool] = None) -> Optional[torch.cuda.MemPool]:
    """Return a VMM pool with FABRIC-exportable allocations, or None.

    Args:
        required: ``False`` returns None (use the default allocator). ``True`` always
            builds the pool and raises if the VMM allocator is unavailable. ``None``
            (auto) builds it only when fabric handles are available, and falls back to
            None with a warning if the allocator cannot be built (no nvcc, or an
            unwritable extension build directory on a read-only install).

    Returns:
        A plain (non-symmetric) ``torch.cuda.MemPool``, or ``None`` for the default
        allocator.
    """
    if required is False:
        return None
    if required is None and not fabric_handles_available():
        return None
    from megatron.core.allocator import vmm_symm_allocator

    try:
        return vmm_symm_allocator.create_vmm_mem_pool(symmetric=False)
    except (RuntimeError, OSError) as e:
        # OSError: the allocator extension's build directory can be unwritable (read-only
        # install). Auto mode falls back; an explicit request still fails loudly.
        if required:
            raise
        logger.warning(
            "FABRIC memory pool unavailable (%s); using the default allocator. Peers on "
            "other nodes of the NVLink domain cannot import this memory, so reads from "
            "them use the network instead of NVLink.",
            e,
        )
        return None
