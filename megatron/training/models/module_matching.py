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
    paths: Sequence[str],
    target_modules: Sequence[str],
    exclude_modules: Sequence[str] = (),
    *,
    seen: set[str] | None = None,
) -> set[str]:
    """Match a candidate's native paths and aliases, giving exclusions precedence.

    A freeze candidate includes the parameter and its ancestors. A LoRA candidate
    includes the physical projection and, if applicable, its logical component.
    Track targets before exclusions so intentional exclusions aren't reported as typos.
    """
    matched = {p for p in target_modules if any(matches(p, path) for path in paths)}
    if seen is not None:
        seen.update(matched)
    if matched and any(matches(p, path) for p in exclude_modules for path in paths):
        return set()
    return matched
