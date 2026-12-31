# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pure topology helpers shared by dynamic CP initialization and scheduling."""

from typing import List, Optional, Tuple


def get_valid_dynamic_context_parallel_group_sizes(total_size: int) -> List[int]:
    """Return runtime CP sizes that can partition a DPxCP rank list exactly.

    Power-of-two subgroups are used when they evenly divide the rank list. The
    full DPxCP group is always valid and reuses the existing communicator.
    """
    if total_size < 1:
        raise ValueError(f"Dynamic CP group size must be positive, got {total_size}")

    group_sizes = []
    group_size = 1
    while group_size < total_size:
        if total_size % group_size == 0:
            group_sizes.append(group_size)
        group_size *= 2
    group_sizes.append(total_size)
    return group_sizes


def get_dynamic_context_parallel_layout(
    total_size: int,
    min_size: int = 1,
    max_size: Optional[int] = None,
    block_size: Optional[int] = None,
) -> Tuple[List[int], int]:
    """Return the runtime CP sizes to create and the scheduling block size.

    The scheduling block is the unit of packing: an aligned run of ``block_size``
    ranks of the DPxCP rank list schedules the samples its ranks loaded on its
    own. A runtime CP group does not span blocks, so a block smaller than the
    domain is also the largest CP group and ``max_size`` may not exceed it.
    Both default to the full DPxCP domain; one block over the full domain may
    hold CP groups smaller than itself.
    """
    valid_sizes = get_valid_dynamic_context_parallel_group_sizes(total_size)
    block_size = total_size if block_size is None else block_size
    if max_size is None:
        max_size = block_size
    for name, size in (
        ("min_dynamic_context_parallel_size", min_size),
        ("dynamic_context_parallel_block_size", block_size),
        ("max_dynamic_context_parallel_size", max_size),
    ):
        if size not in valid_sizes:
            raise ValueError(
                f"{name}={size} is not a valid group size for DPxCP size {total_size}; "
                f"expected one of {valid_sizes}"
            )
    # A block smaller than the domain is itself the largest CP group.
    block_fits = block_size == total_size or block_size == max_size
    if not (min_size <= max_size and min_size <= block_size and block_fits):
        raise ValueError(
            "Dynamic CP requires min_dynamic_context_parallel_size <= "
            "max_dynamic_context_parallel_size, and a dynamic_context_parallel_block_size "
            "below the DPxCP size to equal max_dynamic_context_parallel_size (or leave that "
            f"unset), got {min_size}, {block_size}, {max_size}"
        )
    return [size for size in valid_sizes if min_size <= size <= max_size], block_size
