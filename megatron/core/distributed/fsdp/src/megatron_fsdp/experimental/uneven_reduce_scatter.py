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

"""Uneven reduce-scatter transport for DBuffer shards."""

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from . import multi_mem_kernel
from .symm_mem_utils import has_full_lsa_coverage, view_offset


def _pull_from_peers(handle, src: torch.Tensor, out: torch.Tensor, start: int) -> None:
    """Sum ``src[start:start + out.numel()]`` over every peer into ``out`` by copying.

    Copy engines read each peer's partial over NVLink into a ``world_size x numel``
    temporary, then the rows are summed locally, in fp32 for 16-bit dtypes, and rounded once.
    Needs only each peer's buffer mapping; the result repeats bit for bit.
    """
    numel = out.numel()
    if not numel:
        return
    # get_buffer() offsets count from the window start, as in
    # uneven_all_gather._copy_to_peers.
    offset = handle.offset // src.element_size() + view_offset(src) + start
    parts = src.new_empty((handle.world_size, numel))
    for peer in range(handle.world_size):
        parts[peer].copy_(handle.get_buffer(peer, (numel,), src.dtype, offset))
    acc_dtype = torch.float32 if out.dtype in (torch.float16, torch.bfloat16) else out.dtype
    out.copy_(parts.sum(dim=0, dtype=acc_dtype))


def _multimem_from_peers(handle, src: torch.Tensor, out: torch.Tensor, start: int) -> None:
    """Sum ``src[start:start + out.numel()]`` over every peer into ``out`` with NVLS.

    NVSwitch sums each 16-byte vector of the peers' partials (``multimem.ld_reduce``), so
    this rank reads back one result per vector, whatever the group size. That covers the
    16-byte-aligned middle of the range; the unaligned ends use ``_pull_from_peers``.
    Requires ``multi_mem_kernel.supports()``.
    """
    lo, hi = multi_mem_kernel.reduce_aligned(handle, src, out, start)
    _pull_from_peers(handle, src, out.narrow(0, 0, lo), start)
    _pull_from_peers(handle, src, out.narrow(0, hi, out.numel() - hi), start + hi)


def _reduce_scatter_uneven_staged(
    peer_chunks: list[torch.Tensor], out: torch.Tensor, group: dist.ProcessGroup
) -> None:
    """Sum each peer's ``peer_chunks`` entry into its ``out`` through a padded NCCL buffer.

    ``peer_chunks`` are this rank's partials of each peer's range, in group-rank order. Works
    for any group, including one spanning NVLink domains, at the cost of temporary buffers and
    a copy-in and copy-out around the padded reduce-scatter.
    """
    sizes = [chunk.numel() for chunk in peer_chunks]
    width = max(sizes, default=0)
    if not width:
        return
    send = out.new_zeros(width * len(peer_chunks))
    destinations = []
    sources = []
    for peer, (chunk, size) in enumerate(zip(peer_chunks, sizes, strict=True)):
        if size:
            destinations.append(send.narrow(0, peer * width, size))
            sources.append(chunk)
    torch._foreach_copy_(destinations, sources)
    received = out.new_empty(width)
    dist.reduce_scatter_tensor(received, send, op=dist.ReduceOp.SUM, group=group)
    out.copy_(received.narrow(0, 0, out.numel()))


def symmetric_reduce_scatter(
    src: torch.Tensor, out: torch.Tensor, start: int, group: dist.ProcessGroup
) -> bool:
    """Sum ``src[start:start + out.numel()]`` over every peer of ``group`` into ``out``.

    ``src`` is a symmetric-memory buffer holding each peer's partial at the same range, and
    ``out`` may alias this rank's range of it. Returns False without communicating when
    that is not possible. Uses one of:

    - ``_multimem_from_peers``: NVSwitch sums the peers' partials, one 16-byte vector per
      ``multimem.ld_reduce``. Needs Triton and NVLS multicast.
    - ``_pull_from_peers``: copy every peer's partial of ``out``'s range, then sum locally.
    """
    if not hasattr(symm_mem, "is_symm_mem_tensor") or not symm_mem.is_symm_mem_tensor(src):
        return False
    handle = symm_mem.rendezvous(src, group=group.group_name)
    if not has_full_lsa_coverage(handle):
        return False
    handle.barrier(channel=0)
    # Each rank reads every peer's partial of its own range and writes only that range,
    # so out may alias src. The second barrier keeps peers from overwriting src while
    # others still read it.
    if multi_mem_kernel.supports(handle, out.dtype):
        _multimem_from_peers(handle, src, out, start)
    else:
        _pull_from_peers(handle, src, out, start)
    handle.barrier(channel=0)
    return True


def uneven_reduce_scatter(
    src: torch.Tensor,
    out: torch.Tensor,
    peer_chunks: list[torch.Tensor],
    group: dist.ProcessGroup,
    op: dist.ReduceOp.RedOpType,
) -> None:
    """Reduce-scatter ``peer_chunks``, this rank's partials of each peer's range, into ``out``."""
    if hasattr(symm_mem, "is_symm_mem_tensor") and symm_mem.is_symm_mem_tensor(src):
        assert op == dist.ReduceOp.SUM, "Symmetric-memory uneven reduce-scatter only sums."
        _reduce_scatter_uneven_staged(peer_chunks, out, group)
    else:
        dist.reduce_scatter(out, peer_chunks, op=op, group=group)
