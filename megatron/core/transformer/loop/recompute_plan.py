# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Checkpoint selection for the four visits of a fixed two-pass native GLM decoder."""

import re
from functools import lru_cache
from itertools import groupby


@lru_cache(maxsize=128)
def selected_depths(selection: str, count: int) -> frozenset[int]:
    """Decode one-based inclusive ranges. The returned depth indices are zero-based."""
    if selection == "-":
        return frozenset()
    if selection == "*":
        return frozenset(range(count))
    result = set()
    for term in selection.split(","):
        match = re.fullmatch(r"([1-9][0-9]*)(?:-([1-9][0-9]*))?", term)
        if match is None:
            raise ValueError(f"Invalid checkpoint range {term!r} in {selection!r}")
        first = int(match[1])
        last = int(match[2] or first)
        if not first <= last <= count:
            raise ValueError(f"Checkpoint range {term!r} must be within 1..{count}")
        values = range(first - 1, last)
        if result.intersection(values):
            raise ValueError(f"Overlapping checkpoint ranges in {selection!r}")
        result.update(values)
    return frozenset(result)


def visit_spans(config):
    """Make physical [start,end) sublayer runs, each with one activation policy."""
    selection = getattr(config, "loop_standard_recompute_blocks", None)
    if selection is None:
        return None
    sections = selection.split("/")
    if len(sections) != 4:
        raise ValueError("loop_standard_recompute_blocks requires pre/core1/core2/coda")
    pre = config.loop_prelude_sublayers
    end_core = config.num_layers - config.loop_coda_sublayers
    bounds = ((0, pre), (pre, end_core), (pre, end_core), (end_core, config.num_layers))
    visits = []
    for section, (start, end) in zip(sections, bounds):
        if (end - start) % 2:
            raise ValueError("Checkpoint selections require complete DSA/FFN pairs")
        count = (end - start) // 2
        selected = selected_depths(section, count)
        runs = []
        for replay, indices in groupby(range(count), key=selected.__contains__):
            blocks = list(indices)
            runs.append((start + 2 * blocks[0], start + 2 * (blocks[-1] + 1), replay))
        visits.append(tuple(runs))
    return tuple(visits)


def replay_mtp_depth(config, depth, *, tv=False):
    """A depth is a zero-based absolute repeated-layer visit."""
    if tv:
        subset = getattr(config, "mtp_recompute_tv_depths", None)
        default = getattr(config, "mtp_recompute_tv_heads", False)
    else:
        subset = getattr(config, "mtp_recompute_block_depths", None)
        default = getattr(config, "recompute_granularity", None) == "full"
    return default if subset is None else depth in selected_depths(subset, config.mtp_num_layers)
