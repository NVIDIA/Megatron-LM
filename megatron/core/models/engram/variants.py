# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Official conventions of each supported n-gram memory variant.

The baseline memory follows the tokenizer-remapped DeepSeek variant.
"""

from __future__ import annotations

from dataclasses import dataclass

DEEPSEEK_VARIANT_NAME = "deepseek"


@dataclass(frozen=True)
class EngramVariant:
    """Immutable description of one n-gram memory variant.

    Args:
        name: Value accepted by ``--engram-variant``.
    """

    name: str


DEEPSEEK_VARIANT = EngramVariant(name=DEEPSEEK_VARIANT_NAME)

ENGRAM_VARIANTS = {DEEPSEEK_VARIANT_NAME: DEEPSEEK_VARIANT}


def resolve_variant(name: str) -> EngramVariant:
    """Return the variant descriptor for ``name``, or raise with the supported names."""
    try:
        return ENGRAM_VARIANTS[name]
    except KeyError:
        supported = ", ".join(repr(key) for key in ENGRAM_VARIANTS)
        raise ValueError(f"engram_variant must be one of {supported}; got {name!r}.") from None
