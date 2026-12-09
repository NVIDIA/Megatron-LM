# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Memory for the state buffers that a disaggregated peer reads over NIXL.

NIXL's UCX backend moves GPU-to-GPU reads over NVLink through UCX's ``cuda_ipc``
transport, which shares the source buffer with the reader via a CUDA IPC handle.
UCX exports whichever handle the allocation supports:

* ``cudaMalloc`` memory (the default PyTorch caching allocator) only has a legacy
  CUDA IPC handle, which a process on another node cannot open. Across nodes UCX
  then falls back to the network (RDMA), even when both GPUs share a multi-node
  NVLink (MNNVL) domain such as a GB200/GB300 NVL72 rack.
* CUDA VMM memory created with ``CU_MEM_HANDLE_TYPE_FABRIC`` can be imported by any
  process in the same NVLink domain (through an IMEX channel), so UCX selects
  ``cuda_ipc`` and the read runs over NVLink.

``create_transfer_mem_pool`` returns a ``torch.cuda.MemPool`` backed by Megatron's
VMM allocator (``megatron.core.allocator.vmm_symm_allocator``), which requests
FABRIC handles when the device supports them. The KV cache, DSA indexer-key cache,
and Mamba state buffers are allocated inside it so they are readable over MNNVL.
"""

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

IMEX_CHANNEL_DIR = "/dev/nvidia-caps-imex-channels"


def fabric_handles_available(device: Optional[int] = None) -> bool:
    """Whether this process can create and share CUDA FABRIC memory handles.

    Requires an IMEX channel device (cross-node FABRIC handle import goes through the
    IMEX daemon) and, when ``cuda-python`` is installed, a device that reports
    ``CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED``. Without ``cuda-python`` the
    device check is left to the VMM allocator, which drops FABRIC if ``cuMemCreate``
    rejects it.
    """
    try:
        if not os.listdir(IMEX_CHANNEL_DIR):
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


def create_transfer_mem_pool(
    fabric_memory: Optional[bool], role: Optional[str], transport_backend: str
) -> Optional[torch.cuda.MemPool]:
    """Return a FABRIC-capable pool for disaggregated transfer buffers, or None.

    Args:
        fabric_memory: ``InferenceConfig.kv_transfer_fabric_memory``. ``False`` disables
            the pool; ``True`` requires it (raises if the VMM allocator is unavailable);
            ``None`` enables it when fabric handles are available and otherwise keeps
            the default allocator.
        role: The engine's disaggregation role; ``None`` (not disaggregated) disables
            the pool.
        transport_backend: ``InferenceConfig.kv_transport_backend``. Only NIXL reads
            peer memory through CUDA IPC handles.

    Returns:
        A ``torch.cuda.MemPool`` to allocate the transfer buffers in, or ``None`` to use
        the default allocator.
    """
    if fabric_memory is False or role is None or transport_backend != "nixl":
        return None
    if fabric_memory is None and not fabric_handles_available():
        return None
    from megatron.core.allocator import vmm_symm_allocator

    try:
        return vmm_symm_allocator.create_vmm_mem_pool(symmetric=False)
    except (RuntimeError, OSError) as e:
        # OSError: the allocator extension's build directory can be unwritable (read-only
        # install). Auto mode falls back; an explicit request still fails loudly.
        if fabric_memory:
            raise
        logger.warning(
            "Disaggregated transfer buffers use the default allocator (%s); NIXL reads "
            "between nodes of one NVLink domain will use the network instead of NVLink.",
            e,
        )
        return None
