# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared module selection for freezing and adapter insertion."""

from collections.abc import Sequence
from fnmatch import fnmatchcase


def matches(pattern: str, path: str) -> bool:
    """Match a full path or an unqualified leaf name."""
    return fnmatchcase(path, pattern) or (
        "." not in pattern and fnmatchcase(path.rsplit(".", 1)[-1], pattern)
    )


def matching_patterns(
    paths: Sequence[str], target_modules: Sequence[str], exclude_modules: Sequence[str]
) -> tuple[set[str], set[str]]:
    """Return the matching targets and exclusions for one candidate.

    Freezing checks the parameter and its ancestors. LoRA checks the physical
    projection and, when applicable, its logical component.
    """
    targets = {p for p in target_modules if any(matches(p, path) for path in paths)}
    excluded = {p for p in exclude_modules if any(matches(p, path) for path in paths)}
    return targets, excluded
