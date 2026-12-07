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

"""Collectives on DBuffers."""

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.distributed.tensor import Partial, Replicate, Shard
from torch.distributed.tensor.placement_types import Placement

from .placement import validate_placements
from .range import Range

if TYPE_CHECKING:
    from .dbuffer import DBuffer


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


def uneven_allgather_to_symmetric_peers(
    shard: torch.Tensor,
    out: torch.Tensor,
    start: int,
    group: dist.ProcessGroup,
    peer_chunks: Callable[[], list[torch.Tensor]],
) -> None:
    """All-gather uneven shards: copy ``shard`` into ``out[start:]`` on every peer of ``group``.

    ``out`` is a symmetric-memory buffer holding the same range on every peer. Uses one of:

    - ``_multicast_to_peers``: one write to the NVLS multicast address reaches every peer.
    - ``_copy_to_peers``: one write into each peer's buffer, without NVLS multicast.
    - ``_allgather_uneven_staged``: padded NCCL all-gather into ``peer_chunks()``, for groups
      not fully LSA-accessible, e.g. spanning NVLink domains. Only this path calls
      ``peer_chunks``.
    """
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


def _get_reduce_op(partial_placement: Partial) -> dist.ReduceOp.RedOpType:
    """Convert a DTensor Partial reduction name to a torch.distributed op."""
    reduce_ops = {"sum": dist.ReduceOp.SUM, "avg": dist.ReduceOp.AVG}
    return reduce_ops[partial_placement.reduce_op]


def peer_chunks(
    src: "DBuffer", buffer: "DBuffer", placements: Iterable[Placement], mesh_axis: int
) -> list[torch.Tensor]:
    """Slice ``buffer`` into each peer's range under ``placements`` along ``mesh_axis``.

    Ranges come from ``src``'s layout and mesh. Peers are the ranks of this rank's
    ``mesh_axis`` process group, in group-rank order.
    """
    placements = tuple(placements)
    ranges = [
        src.layout.get_rank_range(src.mesh, placements, peer)
        for peer in dist.get_process_group_ranks(src.mesh.get_group(mesh_axis))
    ]
    local_buffer = buffer.local_buffer
    start = buffer.offset
    end = start + local_buffer.numel()

    def _is_ranges_contiguous(parts: list[Range]) -> bool:
        """Whether ``parts``, in order, cover ``[start, end)`` back to back."""
        offset = start
        for part in parts:
            if part.start != offset:
                return False
            offset += part.numel
        return offset == end

    # Peer ranges tile the buffer in process-group order, so one split replaces per-peer
    # narrow calls. Behavior-preserving; see https://github.com/NVIDIA/Megatron-LM/pull/10146.
    if _is_ranges_contiguous(ranges):
        return list(local_buffer.split([part.numel for part in ranges]))
    return [local_buffer.narrow(0, part.start - start, part.numel) for part in ranges]


def allgather(
    src: "DBuffer", mesh_axis: int | Iterable[int], *, out: "DBuffer | None" = None
) -> "DBuffer":
    """Gather one or more sharded axes into Replicate placements.

    Gather outer-to-inner, writing each intermediate into a view of the final
    output. This reuses existing mesh groups without allocating scratch storage.
    """
    axes = (mesh_axis,) if isinstance(mesh_axis, int) else tuple(sorted(mesh_axis))
    assert axes, "allgather() requires at least one mesh axis."
    if len(set(axes)) != len(axes):
        raise ValueError(f"All-gather axes must be distinct, got {axes}.")
    placements = list(src.placements)
    for axis in axes:
        if not isinstance(placements[axis], Shard):
            raise ValueError(f"allgather() requires a Shard placement on axis {axis}.")
        placements[axis] = Replicate()
    out = src._create_or_validate_out(out, placements=placements)
    inp = src
    placements = list(src.placements)
    # DBuffer requires sharded axes to form a suffix (see validate_placements).
    # GlobalLayout.get_local_range() partitions the global buffer from the last
    # mesh axis to the first. For a (2, 2) (outer, inner) mesh with both axes
    # sharded, this assigns:
    #             inner 0   inner 1
    #   outer 0    [0, 1]    [4, 5]
    #   outer 1    [2, 3]    [6, 7]
    # Gather in the opposite order, outer before inner, so each intermediate
    # remains a contiguous global range: [0, 1, 2, 3] and [4, 5, 6, 7].
    # The inner gather then concatenates them in order. Inner first would give
    # [0, 1, 4, 5] and [2, 3, 6, 7], requiring rearrangement afterward.

    # A single all-gather over a flattened mesh may be faster. For now, reuse
    # existing axis groups for simplicity until we have a clear owner for
    # the combined process group's lifetime and cleanup. Revisit this as a
    # potential performance optimization.
    for axis in axes:
        input_placements = tuple(placements)
        placements[axis] = Replicate()
        view = out.view(placements)
        group = src.mesh.get_group(axis)
        if src.layout.has_equal_shard_sizes:
            # Symmetric-memory registration is scoped to the collective's process
            # group, so rendezvous both buffers on the all-gather's mesh axis.
            if out.is_symmetric_memory:
                out.rendezvous(axis)
            if inp.is_symmetric_memory:
                inp.rendezvous(axis)
            dist.all_gather_into_tensor(
                output_tensor=view.local_buffer, input_tensor=inp.local_buffer, group=group
            )
        elif out.is_symmetric_memory:
            uneven_allgather_to_symmetric_peers(
                inp.local_buffer,
                out.local_buffer,
                inp.offset - out.offset,
                group,
                lambda: peer_chunks(src, view, input_placements, axis),
            )
        else:
            chunks = peer_chunks(src, view, input_placements, axis)
            dist.all_gather(chunks, inp.local_buffer, group=group)
        inp = view
    return out


def allreduce(src: "DBuffer", mesh_axis: int, *, out: "DBuffer | None" = None) -> "DBuffer":
    """All-reduce a Partial axis into Replicate placement."""
    axis = mesh_axis
    partial_placement = src.placements[axis]
    if not isinstance(partial_placement, Partial):
        raise ValueError(f"allreduce() requires Partial placement on axis {mesh_axis!r}.")

    placements = list(src.placements)
    placements[axis] = Replicate()
    out = src._create_or_validate_out(out, placements=placements)
    out.local_buffer.copy_(src.local_buffer)
    dist.all_reduce(
        out.local_buffer, op=_get_reduce_op(partial_placement), group=src.mesh.get_group(axis)
    )
    return out


def reduce_scatter(
    src: "DBuffer", mesh_axis: int, new_placement: Placement, *, out: "DBuffer | None" = None
) -> "DBuffer":
    """Reduce-scatter a Partial axis into ``new_placement``."""
    axis = mesh_axis
    if not isinstance(new_placement, Shard):
        raise NotImplementedError("DBuffer currently supports reduce_scatter() to Shard only.")
    partial_placement = src.placements[axis]
    if not isinstance(partial_placement, Partial):
        raise ValueError(f"reduce_scatter() requires Partial placement on axis {mesh_axis!r}.")

    placements = list(src.placements)
    placements[axis] = new_placement
    validate_placements(placements)
    out = src._create_or_validate_out(out, placements=placements)
    reduce_op = _get_reduce_op(partial_placement)
    group = src.mesh.get_group(axis)
    if src.is_symmetric_memory:
        # Uneven reduce_scatter uses grouped NCCL reduces, which cannot use
        # symmetric-memory kernels: https://github.com/pytorch/pytorch/issues/198344.
        if not src.layout.has_equal_shard_sizes:
            raise NotImplementedError(
                "Symmetric-memory reduce_scatter() requires equal shard sizes."
            )
        src.rendezvous(axis)
        # NCCL symmetric-memory reduce-scatter selects its symmetric kernel
        # for SUM. Preserve the placement's AVG semantics by scaling the
        # SUM result after the collective.
        if reduce_op == dist.ReduceOp.AVG:
            reduce_op = dist.ReduceOp.SUM

    if src.layout.has_equal_shard_sizes:
        dist.reduce_scatter_tensor(
            output=out.local_buffer, input=src.local_buffer, op=reduce_op, group=group
        )
    else:
        chunks = peer_chunks(src, src, placements, axis)
        dist.reduce_scatter(out.local_buffer, chunks, op=reduce_op, group=group)

    if src.is_symmetric_memory and partial_placement.reduce_op == "avg":
        out.local_buffer.div_(src.mesh.size(axis))
    return out
