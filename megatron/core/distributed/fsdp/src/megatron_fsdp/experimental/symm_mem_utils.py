# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Symmetric-memory addressing and LSA domain helpers for DBuffer collectives."""

import ctypes
import functools
import socket

import torch
import torch.distributed as dist
from torch.distributed import distributed_c10d

_GROUP_FULL_LSA: dict[str, bool] = {}


def view_offset(tensor: torch.Tensor) -> int:
    """Element offset of ``tensor`` from the start of its storage."""
    return (tensor.data_ptr() - tensor.untyped_storage().data_ptr()) // tensor.element_size()


def window_offset(handle, tensor: torch.Tensor, start: int) -> int:
    """Element offset of ``tensor[start:]`` from the start of ``handle``'s symmetric window."""
    # get_buffer() offsets count from the window start, so all three offsets are added:
    #
    #   window start --handle.offset--> storage --view_offset(tensor)--> tensor[0] --start--> slice
    #   |<------------------------------------- offset ----------------------------------------->|
    return handle.offset // tensor.element_size() + view_offset(tensor) + start


def has_full_lsa_coverage(handle) -> bool:
    """Whether every peer in ``handle``'s process group is LSA (Load/Store Accessible).

    The handle maps a peer's buffer only if this rank can reach it with memory loads and
    stores, as over NVLink; peers in another NVLink domain have a null ``buffer_ptrs`` entry.
    """
    peers = getattr(handle, "buffer_ptrs", None)
    return peers is not None and len(peers) == handle.world_size and all(peers)


@functools.cache
def _local_nvlink_domain_id(dev_idx: int) -> str:
    """Return this GPU's MNNVL fabric domain ID, or the local hostname if unavailable."""
    try:
        import pynvml  # pylint: disable=import-outside-toplevel

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByUUID(
                f"GPU-{torch.cuda.get_device_properties(dev_idx).uuid}"
            )
            info_cls = getattr(pynvml, "c_nvmlGpuFabricInfoV_t", None) or (
                pynvml.c_nvmlGpuFabricInfo_v2_t
            )
            info = info_cls()
            info.version = pynvml.nvmlGpuFabricInfo_v2
            pynvml.nvmlDeviceGetGpuFabricInfoV(handle, ctypes.byref(info))
            uuid_len = getattr(pynvml, "NVML_GPU_FABRIC_UUID_LEN", 16)
            cluster_uuid = ctypes.string_at(
                ctypes.addressof(info) + info_cls.clusterUuid.offset, uuid_len
            )
            if info.status == 0 and info.state == 3 and any(cluster_uuid):
                return f"fabric:{cluster_uuid.hex()}:{info.cliqueId}"
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    return f"host:{socket.gethostname()}"


def is_group_lsa(group: dist.ProcessGroup, device: torch.device) -> bool:
    """Return whether all ranks in ``group`` share one NVLink/MNNVL fabric domain.

    Checked once per process group via the distributed CPU store before invoking
    ``symm_mem.rendezvous`` so cross-domain groups fall back to standard NCCL.
    """
    group_name = group.group_name
    if group_name in _GROUP_FULL_LSA:
        return _GROUP_FULL_LSA[group_name]
    group_ranks = dist.get_process_group_ranks(group)
    if len(group_ranks) <= 1:
        _GROUP_FULL_LSA[group_name] = True
        return True

    if device.type == "cuda":
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        domain = _local_nvlink_domain_id(dev_idx)
    else:
        domain = f"host:{socket.gethostname()}"
    # Exchange over the CPU store rather than dist.all_gather_object to avoid launching
    # GPU/NCCL kernels that perturb profiler traces or require an initialized NCCL comm.
    store = distributed_c10d._get_default_store()  # pylint: disable=protected-access
    prefix = f"megatron_fsdp_lsa/{group_name}/{group_ranks[0]}"
    store.set(f"{prefix}/{dist.get_rank(group)}", domain)
    keys = [f"{prefix}/{peer}" for peer in range(len(group_ranks))]
    store.wait(keys)
    is_lsa = len({store.get(key) for key in keys}) == 1
    _GROUP_FULL_LSA[group_name] = is_lsa
    return is_lsa
