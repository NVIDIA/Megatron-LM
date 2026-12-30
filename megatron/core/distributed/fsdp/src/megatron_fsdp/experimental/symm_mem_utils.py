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

"""Symmetric-memory addressing helpers shared by the uneven DBuffer collectives."""

import logging

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

logger = logging.getLogger(__name__)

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


def _has_full_lsa_coverage(handle) -> bool:
    """Whether every peer in ``handle``'s process group is LSA (Load/Store Accessible).

    The handle maps a peer's buffer only if this rank can reach it with memory loads and
    stores, as over NVLink; peers in another NVLink domain have a null ``buffer_ptrs`` entry.
    """
    peers = getattr(handle, "buffer_ptrs", None)
    return peers is not None and len(peers) == handle.world_size and all(peers)


def group_has_full_lsa_coverage(tensor: torch.Tensor, group: dist.ProcessGroup) -> bool:
    """Return whether every peer in ``group`` is LSA-accessible via symmetric memory.

    Probes once per process group via ``symm_mem.rendezvous`` and caches the result so
    subsequent uneven buffers on a non-LSA group skip window registration and fall back
    directly to standard NCCL collectives.
    """
    group_name = group.group_name
    cached = _GROUP_FULL_LSA.get(group_name)
    if cached is not None:
        return cached
    handle = symm_mem.rendezvous(tensor, group=group_name)
    full_lsa = _has_full_lsa_coverage(handle)
    if not full_lsa and dist.get_rank() == 0:
        logger.warning(
            "Process group %s does not have full LSA coverage; falling back to standard "
            "NCCL collectives for uneven symmetric-memory operations.",
            getattr(group, "group_desc", None) or group_name,
        )
    _GROUP_FULL_LSA[group_name] = full_lsa
    return full_lsa
