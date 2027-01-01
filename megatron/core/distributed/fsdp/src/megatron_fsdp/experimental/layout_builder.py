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

"""Build global tensor layouts for DBuffer."""

import bisect
import math
from collections.abc import Iterable

import torch

from .layout import GlobalLayout, Shape, non_leading_numel
from .placement import ShardLayout

# Align GEMM operands to at least 64 bytes even for one-byte elements.
TENSOR_ALIGNMENT = 64


def build_row_atomic_layout(
    shapes: Iterable[Shape],
    dp_size: int | tuple[int, ...],
    *,
    block_size: int = 1,
    shard_layout: ShardLayout,
) -> GlobalLayout:
    """Build a RowAtomic/BlockAtomic layout with the builder selected by ``shard_layout``.

    ``dp_size`` may be a total shard count or a ``DeviceMesh.shape`` tuple. Two-dimensional
    ``(outer_size, inner_size)`` shapes allow ``ShardLayout.HYBRID`` to equalize inner shards.
    """
    mesh_shape = (dp_size,) if isinstance(dp_size, int) else tuple(dp_size)
    total_dp = math.prod(mesh_shape)

    if shard_layout is ShardLayout.PADDED:
        return build_for_row_atomic(shapes, dp_size=total_dp, block_size=block_size)
    if shard_layout is ShardLayout.HYBRID and len(mesh_shape) == 2:
        return build_for_row_atomic_hybrid(
            shapes, (mesh_shape[0], mesh_shape[1]), block_size=block_size
        )
    if shard_layout in (ShardLayout.UNPADDED, ShardLayout.HYBRID):
        return build_for_row_atomic_unpadding(shapes, dp_size=total_dp, block_size=block_size)
    raise ValueError(f"Unsupported shard layout: {shard_layout!r}.")


def build_for_row_atomic(
    shapes: Iterable[Shape], dp_size: int, *, block_size: int = 1
) -> GlobalLayout:
    """Build equal-size rank segments for RowAtomic or BlockAtomic placements.

    This is a DBuffer-specific reimplementation of
    ``param_and_grad_buffer.build_data_parallel_buffer_index``. It keeps only
    the global offset construction and final padding so each rank-local shard
    size is a multiple of ``chunk_size``; DBuffer derives rank-local slices
    later through DTensor placements.

    ``chunk_size`` is the least common multiple of each tensor's row size
    (``shape[1:].numel()``), additionally multiplied by ``block_size`` for
    ``BlockAtomic``. For shapes (2, 96), (4, 64), (4, 64), (1, 32), (1, 96),
    the chunk size is 192. The diagram shows a five-rank layout in units of
    16 elements.

    ```
    rank 0 [ 0, 12): | P0 row 0              | P0 row 1               |
    rank 1 [12, 24): | P1 row 0      | P1 row 1      | P1 row 2       |
    rank 2 [24, 36): | P1 row 3      | P3    | gap   | P2 row 0       |
    rank 3 [36, 48): | P2 row 1      | P2 row 2      | P2 row 3       |
    rank 4 [48, 60): | P4                    | pad                    |
    ```

    The diagram uses four character columns per unit. Segment widths are
    proportional. Every chunk boundary is aligned to each tensor's row size,
    so each DP shard owns full rows even when fragments fill regular-tensor
    padding gaps.

    Args:
        shapes: Logical tensor shapes in tensor-id order.
        dp_size: Data-parallel shard count for this global layout.
        block_size: Number of consecutive rows kept on one rank. Defaults to
            one for RowAtomic; larger values build a BlockAtomic layout.

    Returns:
        Global layout with row-aligned tensor offsets and a total size padded
        to a multiple of ``chunk_size * dp_size``, so every rank-local shard
        length is a multiple of ``chunk_size``.
    """

    if dp_size <= 0:
        raise ValueError(f"DP size must be positive, got {dp_size}.")
    tensor_shapes = tuple(torch.Size(shape) for shape in shapes)
    alignments = _row_atomic_alignments(tensor_shapes, block_size)
    chunk_size = math.lcm(1, *alignments)
    # Align tensor starts without increasing the minimum shard size.
    start_alignments = [math.lcm(TENSOR_ALIGNMENT, a) for a in alignments]

    # chunk_size is the packing granularity. Since every tensor row size divides it,
    # DP shard boundaries that are multiples of chunk_size avoid splitting dim-0 rows.
    UNASSIGNED_OFFSET = -1
    tensor_to_offset: list[int] = [UNASSIGNED_OFFSET] * len(tensor_shapes)
    fragment_items = []
    regular_items = []
    for tensor_id, shape in enumerate(tensor_shapes):
        if shape.numel() < chunk_size:
            fragment_items.append((tensor_id, shape))
        else:
            regular_items.append((tensor_id, shape))

    # Regular tensors anchor the layout. Fragments are held back to fill padding
    # gaps left by regular tensors that end inside a chunk.
    fragment_items.sort(key=lambda id_shape: id_shape[1].numel(), reverse=True)

    next_offset = 0
    while regular_items:
        tensor_id, shape = regular_items.pop(0)
        tensor_numel = shape.numel()
        start = _pad_to_multiple(next_offset, start_alignments[tensor_id])
        tensor_to_offset[tensor_id] = start
        gap_offset = start + tensor_numel
        next_offset = _pad_to_multiple(gap_offset, chunk_size)
        if gap_offset == next_offset:
            continue

        fragment_gap_end = next_offset
        remainder = gap_offset % chunk_size

        # Try to pair this regular tensor with a conjugate regular
        # tensor whose remainder fits in the same chunk_size interval. The
        # conjugate starts in the gap and then continues with full chunk_size
        # intervals after this one.
        conjugate_item = None
        for candidate_item in regular_items[:]:
            _, candidate_shape = candidate_item
            candidate_numel = candidate_shape.numel()
            candidate_remainder = candidate_numel % chunk_size
            if candidate_remainder == 0 or (next_offset - candidate_remainder) % TENSOR_ALIGNMENT:
                continue
            if remainder + candidate_remainder <= chunk_size:
                conjugate_item = candidate_item
                regular_items.remove(candidate_item)
                break

        if conjugate_item is not None:
            conjugate_id, conjugate_shape = conjugate_item
            conjugate_numel = conjugate_shape.numel()
            conjugate_remainder = conjugate_numel % chunk_size
            conjugate_offset = next_offset - conjugate_remainder
            tensor_to_offset[conjugate_id] = conjugate_offset
            fragment_gap_end = conjugate_offset
            next_offset += (conjugate_numel // chunk_size) * chunk_size

        # Fill any remaining gap with fragments, keeping each fragment aligned to
        # its own row size so dim-0 rows remain contiguous within DP shards.
        for fragment in fragment_items[:]:
            frag_id, frag_shape = fragment
            frag_numel = frag_shape.numel()
            aligned_gap_offset = _pad_to_multiple(gap_offset, start_alignments[frag_id])
            if frag_numel == 0 or aligned_gap_offset + frag_numel > fragment_gap_end:
                continue
            tensor_to_offset[frag_id] = aligned_gap_offset
            gap_offset = aligned_gap_offset + frag_numel
            fragment_items.remove(fragment)

    # Fragments that did not fit into regular-tensor gaps are appended at the tail.
    for frag_id, frag_shape in fragment_items:
        next_offset = _pad_to_multiple(next_offset, start_alignments[frag_id])
        tensor_to_offset[frag_id] = next_offset
        next_offset += frag_shape.numel()

    size = _pad_to_multiple(next_offset, chunk_size * dp_size)
    segment = size // dp_size
    layout = GlobalLayout(
        tensor_shapes=tensor_shapes,
        tensor_to_offset=tensor_to_offset,
        size=size,
        rank_to_offset=(segment * rank for rank in range(dp_size)),
    )
    layout.validate_for_row_atomic(block_size=block_size)
    return layout


def build_for_row_atomic_unpadding(
    shapes: Iterable[Shape], dp_size: int, *, block_size: int = 1
) -> GlobalLayout:
    """Build unequal rank segments with aligned tensor starts.

    Choose whole-row or whole-block boundaries by data size, excluding alignment
    gaps. Then map each boundary to its offset in the aligned buffer.

    Args:
        shapes: Logical tensor shapes in tensor-id order.
        dp_size: Data-parallel shard count for this global layout.
        block_size: Number of consecutive rows kept on one rank. Defaults to
            one for RowAtomic; larger values build a BlockAtomic layout.

    Returns:
        Global layout whose ``size`` includes the gaps between tensors and
        whose rank boundaries never split a row or block.
    """
    if dp_size <= 0:
        raise ValueError(f"DP size must be positive, got {dp_size}.")
    tensor_shapes = tuple(torch.Size(shape) for shape in shapes)
    alignments = _row_atomic_alignments(tensor_shapes, block_size)

    tensor_to_offset: list[int] = []
    # (data_start, buffer_start, numel, alignment) of each nonempty tensor.
    tensor_anchors: list[tuple[int, int, int, int]] = []
    data_size = next_offset = 0
    for shape, alignment in zip(tensor_shapes, alignments):
        next_offset = _pad_to_multiple(next_offset, TENSOR_ALIGNMENT)
        tensor_to_offset.append(next_offset)
        numel = shape.numel()
        if numel > 0:
            tensor_anchors.append((data_size, next_offset, numel, alignment))
            data_size += numel
        next_offset += numel
    size = next_offset

    def nearest_aligned_boundary(data_target: int) -> int:
        # Snap ``data_target`` to the closest row/block boundary of its tensor.
        idx = bisect.bisect_right(tensor_anchors, data_target, key=lambda anchor: anchor[0]) - 1
        data_start, buffer_start, numel, alignment = tensor_anchors[idx]
        offset = data_target - data_start
        lower = (offset // alignment) * alignment
        upper = min(lower + alignment, numel)
        return buffer_start + (lower if offset - lower <= upper - offset else upper)

    rank_to_offset = [0]
    if tensor_anchors:
        for rank in range(1, dp_size):
            # Round the even split to the nearest element before snapping.
            target = (data_size * rank + dp_size // 2) // dp_size
            rank_to_offset.append(nearest_aligned_boundary(target))
    else:
        rank_to_offset.extend([0] * (dp_size - 1))

    layout = GlobalLayout(
        tensor_shapes=tensor_shapes,
        tensor_to_offset=tensor_to_offset,
        size=size,
        rank_to_offset=rank_to_offset,
    )
    layout.validate_for_row_atomic(block_size=block_size)
    return layout


_HYBRID_MAX_PADDING_RATIO = 0.2


def build_for_row_atomic_hybrid(
    shapes: Iterable[Shape], mesh_shape: tuple[int, int], *, block_size: int = 1
) -> GlobalLayout:
    """Pad for equal inner shards (up to 20%) and split each across outer ranks."""
    outer_size, inner_size = mesh_shape
    tensor_shapes = tuple(shapes)
    compact = build_for_row_atomic_unpadding(
        tensor_shapes, outer_size * inner_size, block_size=block_size
    )
    # Skip padding if there is no inner sharding or any tensor is empty (padded
    # layout does not pack mixed empty and nonempty tensors).
    if inner_size == 1 or any(shape.numel() == 0 for shape in compact.tensor_shapes):
        return compact

    # Pad only for equal inner shards (which run every microbatch); fall back to
    # compact when padding a small or skewed group would exceed the 20% budget.
    inner = build_for_row_atomic(tensor_shapes, inner_size, block_size=block_size)
    if inner.size > compact.size * (1.0 + _HYBRID_MAX_PADDING_RATIO):
        return compact

    # Index each tensor's (start, end, row/block stride) in buffer order so
    # outer cuts that fall inside a tensor can snap to a valid row/block boundary.
    spans = sorted(
        (start, start + shape.numel(), block_size * non_leading_numel(shape))
        for start, shape in zip(inner.tensor_to_offset, inner.tensor_shapes)
    )
    starts = [span[0] for span in spans]

    # Keep inner boundaries verbatim and split each inner segment across outer ranks.
    # Measure targets in whole block_size units so cuts in padding stay divisible by
    # block_size (required for MXFP8 scale planes, whose offsets divide by 32).
    inner_blocks = inner.size // inner_size // block_size
    offsets = []
    for inner_start in inner.rank_to_offset:
        offsets.append(inner_start)
        for outer_rank in range(1, outer_size):
            target = (
                inner_start
                + (inner_blocks * outer_rank + outer_size // 2) // outer_size * block_size
            )
            # If the target falls inside a tensor, snap to its nearest row/block boundary.
            pos = bisect.bisect_right(starts, target) - 1
            if pos >= 0 and target < spans[pos][1]:
                start, _, stride = spans[pos]
                target = start + (target - start + stride // 2) // stride * stride
            offsets.append(target)

    layout = GlobalLayout(inner.tensor_shapes, inner.tensor_to_offset, inner.size, offsets)
    layout.validate_for_row_atomic(block_size=block_size)
    return layout


def build_for_tensor_atomic(
    shapes: Iterable[Shape], dp_size: int, *, tensor_owners: Iterable[int]
) -> GlobalLayout:
    """Compute global tensor element offsets from a per-tensor owner-rank list.

    Pack tensors by ascending owner rank, preserving tensor-id order within each
    rank, and start every tensor at a multiple of ``TENSOR_ALIGNMENT``. Logical
    tensor IDs and shapes stay in their original order; only their offsets reflect
    the packing. Rank ``r``'s segment contains its owned tensors and any alignment
    gaps before the next tensor, so each owned tensor also starts at a multiple of
    ``TENSOR_ALIGNMENT`` within its owner's local shard. Tensors are never split
    across ranks, ranks that own no tensors get empty segments, and no padding is
    added after the last tensor.

    For example, with shapes P0=(4, 64), P1=(2, 96), P2=(1, 32) and
    ``tensor_owners=(0, 1, 1)`` on 2 ranks, the diagram shows the layout in
    units of 16 elements:

    ```
    rank 0 [ 0, 16): | P0                      |
    rank 1 [16, 30): | P1             | P2     |
    ```

    Args:
        shapes: Logical tensor shapes in tensor-id order.
        dp_size: Data-parallel shard count for this global layout.
        tensor_owners: Owner rank of each tensor, in tensor-id order. Every rank
            must be an integer in ``[0, dp_size)``.

    Returns:
        Global layout whose tensor starts are aligned to ``TENSOR_ALIGNMENT`` both
        globally and within each owner's shard, and whose ``size`` includes the
        inter-tensor alignment gaps.
    """
    if dp_size <= 0:
        raise ValueError(f"DP size must be positive, got {dp_size}.")
    tensor_shapes = tuple(torch.Size(shape) for shape in shapes)
    tensor_owners = tuple(tensor_owners)
    if len(tensor_owners) != len(tensor_shapes):
        raise ValueError(
            "For TensorAtomic placement, the number of tensors "
            f"({len(tensor_shapes)}) must equal the number of tensor owners "
            f"({len(tensor_owners)})."
        )
    for rank in tensor_owners:
        if not isinstance(rank, int) or isinstance(rank, bool) or not 0 <= rank < dp_size:
            raise ValueError(
                "In planning a layout for TensorAtomic placement, the owner of each tensor "
                f"must be an integer within the range of data parallel size [0, {dp_size}), "
                f"but got {rank!r}."
            )

    tensors_by_owner: list[list[int]] = [[] for _ in range(dp_size)]
    for tensor_id, owner in enumerate(tensor_owners):
        tensors_by_owner[owner].append(tensor_id)

    tensor_to_offset = [0] * len(tensor_shapes)
    next_offset = 0
    for owned_tensors in tensors_by_owner:
        for tensor_id in owned_tensors:
            next_offset = _pad_to_multiple(next_offset, TENSOR_ALIGNMENT)
            tensor_to_offset[tensor_id] = next_offset
            next_offset += tensor_shapes[tensor_id].numel()
    size = next_offset

    rank_to_offset = [0] * dp_size
    boundary = size
    for rank in reversed(range(dp_size)):
        if tensors_by_owner[rank]:
            boundary = tensor_to_offset[tensors_by_owner[rank][0]]
        rank_to_offset[rank] = boundary

    layout = GlobalLayout(
        tensor_shapes=tensor_shapes,
        tensor_to_offset=tensor_to_offset,
        size=size,
        rank_to_offset=rank_to_offset,
    )
    layout.validate_for_tensor_atomic()
    return layout


def _row_atomic_alignments(
    tensor_shapes: tuple[torch.Size, ...], block_size: int
) -> tuple[int, ...]:
    """Return each tensor's row/block alignment, ``block_size * row_size``, in elements."""
    if block_size <= 0:
        raise ValueError(f"Block size must be positive, got {block_size}.")
    alignments = []
    for shape in tensor_shapes:
        row_size = non_leading_numel(shape)
        if row_size <= 0:
            raise ValueError(f"Cannot compute a layout for zero-sized non-leading dims: {shape}.")
        if shape[0] % block_size != 0:
            raise ValueError(
                f"Tensor dim 0 ({shape[0]}) must be divisible by block size {block_size}."
            )
        alignments.append(block_size * row_size)
    return tuple(alignments)


def _pad_to_multiple(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple
