# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Memory for the state buffers that a disaggregated peer reads over NIXL.

NIXL's UCX backend reads peer GPU memory over NVLink through UCX's ``cuda_ipc``
transport. Across nodes of one multi-node NVLink domain that needs FABRIC-exportable
VMM memory (see ``megatron.core.allocator.fabric_memory``); the KV cache, DSA
indexer-key cache, and Mamba state buffers are allocated in such a pool.
"""

from typing import Optional

import torch

from megatron.core.allocator import fabric_memory


def create_transfer_mem_pool(
    fabric_memory_mode: Optional[bool], role: Optional[str], transport_backend: str
) -> Optional[torch.cuda.MemPool]:
    """Return a FABRIC-capable pool for disaggregated transfer buffers, or None.

    Args:
        fabric_memory_mode: ``InferenceConfig.kv_transfer_fabric_memory``. ``False``
            disables the pool; ``True`` requires it (raises if the VMM allocator is
            unavailable); ``None`` enables it when fabric handles are available and
            otherwise keeps the default allocator.
        role: The engine's disaggregation role; ``None`` (not disaggregated) disables
            the pool.
        transport_backend: ``InferenceConfig.kv_transport_backend``. Only NIXL reads
            peer memory through CUDA IPC handles.

    Returns:
        A ``torch.cuda.MemPool`` to allocate the transfer buffers in, or ``None`` to use
        the default allocator.
    """
    if role is None or transport_backend != "nixl":
        return None
    return fabric_memory.create_fabric_mem_pool(required=fabric_memory_mode)
