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

"""Uneven all-gather transport for DBuffer shards."""

from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem


class _DevicePointer:
    """Expose a raw device address to ``torch.as_tensor`` as a byte array without copying."""

    def __init__(self, address: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            # One dimension of nbytes elements; no "strides" key means C-contiguous.
            "shape": (nbytes,),
            # One unsigned byte per element; callers view() the tensor as their dtype.
            "typestr": "|u1",
            # The device address, and False for "not read-only" so it can be written.
            "data": (address, False),
            # Interface version 3. Without a "stream" key, consumers need not synchronize.
            "version": 3,
        }


def _view_offset(tensor: torch.Tensor) -> int:
    """Element offset of ``tensor`` from the start of its storage.

    A rendezvous handle describes the storage, so it ignores views into it.
    """
    return (tensor.data_ptr() - tensor.untyped_storage().data_ptr()) // tensor.element_size()


def _multicast_to_peers(handle, shard: torch.Tensor, out: torch.Tensor, start: int) -> None:
    """Write ``shard`` once to ``out[start:]``'s NVLS multicast address, reaching every peer.

    NVSwitch replicates the write into every peer's ``out``, including this rank's own, so
    this rank issues a single copy and sends its shard over NVLink once, whatever the
    group size. Requires NVLS multicast, i.e. a non-null ``handle.multicast_ptr``.
    """
    # An empty shard has nothing to send; a zero-byte view of a non-null address is invalid.
    if not shard.numel():
        return
    # The handle maps a symmetric window: the registered memory block holding out's
    # torch storage. multicast_ptr already points at the storage:
    #
    #   window start --handle.offset--> storage --_view_offset(out)--> out[0] --start--> shard
    #   |<------ in multicast_ptr ------>|<----------- added here ------------------------>|
    address = handle.multicast_ptr + (_view_offset(out) + start) * out.element_size()
    # The symmetric-memory handle gives the NVLS multicast address only as an integer.
    # torch.as_tensor() wraps any object exposing the CUDA Array Interface as a tensor
    # over that memory without copying or allocating, so copy_() can write through it.
    # See https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html.
    multicast = torch.as_tensor(
        _DevicePointer(address, shard.numel() * out.element_size()), device=out.device
    )
    multicast.view(out.dtype).copy_(shard)


def _copy_to_peers(handle, shard: torch.Tensor, out: torch.Tensor, start: int) -> None:
    """Copy ``shard`` into ``out[start:]`` on every peer, one copy per peer buffer.

    Needs only each peer's buffer mapping, but this rank sends its shard over NVLink once
    to each of the ``world_size - 1`` peers, so the cost grows with the group size.
    """
    numel = shard.numel()
    if not numel:
        return
    # get_buffer() offsets count from the window start, so all three offsets are added:
    #
    #   window start --handle.offset--> storage --_view_offset(out)--> out[0] --start--> shard
    #   |<--------------------------------- offset ------------------------------------->|
    offset = handle.offset // out.element_size() + _view_offset(out) + start
    for peer in range(handle.world_size):
        if peer == handle.rank:
            dst = out.narrow(0, start, numel)
            # A multi-axis gather's intermediate input already sits in out.
            if dst.data_ptr() == shard.data_ptr():
                continue
        else:
            dst = handle.get_buffer(peer, (numel,), out.dtype, offset)
        dst.copy_(shard)


def _has_full_lsa_coverage(handle) -> bool:
    """Whether every peer in ``handle``'s process group is LSA (Load/Store Accessible).

    The handle maps a peer's buffer only if this rank can reach it with memory loads and
    stores, as over NVLink; peers in another NVLink domain have a null ``buffer_ptrs`` entry.
    """
    peers = getattr(handle, "buffer_ptrs", None)
    return peers is not None and len(peers) == handle.world_size and all(peers)


def _allgather_uneven_staged(
    shard: torch.Tensor, peer_chunks: list[torch.Tensor], group: dist.ProcessGroup
) -> None:
    """Gather uneven shards into ``peer_chunks`` through a regular padded NCCL temporary buffer.

    ``peer_chunks`` are the destinations of each peer's shard, in group-rank order. Works for
    any group, including one spanning NVLink domains, at the cost of temporary buffers and
    a copy-in and copy-out around the padded all-gather.
    """
    sizes = [chunk.numel() for chunk in peer_chunks]
    width = max(sizes, default=0)
    if not width:
        return
    send = shard.new_empty(width)
    send[: shard.numel()].copy_(shard)
    received = shard.new_empty(width * len(peer_chunks))
    dist.all_gather_into_tensor(received, send, group=group)
    destinations = []
    sources = []
    for peer, (chunk, size) in enumerate(zip(peer_chunks, sizes, strict=True)):
        if size:
            destinations.append(chunk)
            sources.append(received.narrow(0, peer * width, size))
    torch._foreach_copy_(destinations, sources)


def uneven_all_gather(
    shard: torch.Tensor,
    out: torch.Tensor,
    start: int,
    group: dist.ProcessGroup,
    peer_chunks: Callable[[], list[torch.Tensor]],
) -> None:
    """All-gather uneven shards into the caller's output.

    Ordinary output buffers use PyTorch's list all-gather. For symmetric-memory
    output, ``out[start:]`` is the local shard's destination on every peer.
    The temporary symmetric-memory implementation uses one of:

    - ``_multicast_to_peers``: one write to the NVLS multicast address reaches every peer.
    - ``_copy_to_peers``: one write into each peer's buffer, without NVLS multicast.
    - ``_allgather_uneven_staged``: padded NCCL all-gather into ``peer_chunks()``, for groups
      not fully LSA-accessible, e.g. spanning NVLink domains.

    Direct writes do not need the peer views supplied by ``peer_chunks``.
    """
    if not hasattr(symm_mem, "is_symm_mem_tensor") or not symm_mem.is_symm_mem_tensor(out):
        dist.all_gather(peer_chunks(), shard, group=group)
        return

    handle = symm_mem.rendezvous(out, group=group.group_name)
    if not _has_full_lsa_coverage(handle):
        _allgather_uneven_staged(shard, peer_chunks(), group)
        return
    handle.barrier(channel=0)
    # Multicast sends the shard once whatever the group size, but multicast_ptr is null
    # without NVLS (no NVLS-capable NVSwitch, or NVLS disabled in NCCL), and a one-rank
    # group has no peers to reach. Per-peer copies need only the mappings checked above.
    if handle.world_size > 1 and getattr(handle, "multicast_ptr", 0):
        _multicast_to_peers(handle, shard, out, start)
    else:
        _copy_to_peers(handle, shard, out, start)
    handle.barrier(channel=0)
