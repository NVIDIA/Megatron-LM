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
        uses_tokenizer_artifact: Hash constants and the raw-to-hash token map come from a
            versioned offline artifact rather than being generated in process. Variants
            without an artifact hash raw token IDs directly.
        resets_windows_at_boundary_token: Suffix windows restart at every occurrence of the
            boundary token, so n-grams never span two documents. Variants without it only
            pad the window at the start of the sequence.
        projection_bias: Dense value/key projections carry a bias term.
        zero_centered_gamma: Group RMSNorms store ``gamma - 1`` and scale by ``1 + weight``.
        boundary_token_flag: CLI flag that supplies the boundary token, used in errors.
    """

    name: str
    uses_tokenizer_artifact: bool
    resets_windows_at_boundary_token: bool
    projection_bias: bool
    zero_centered_gamma: bool
    boundary_token_flag: str


DEEPSEEK_VARIANT = EngramVariant(
    name=DEEPSEEK_VARIANT_NAME,
    uses_tokenizer_artifact=True,
    resets_windows_at_boundary_token=False,
    projection_bias=True,
    zero_centered_gamma=False,
    boundary_token_flag="engram_pad_token_id",
)

ENGRAM_VARIANTS = {DEEPSEEK_VARIANT_NAME: DEEPSEEK_VARIANT}


def resolve_variant(name: str) -> EngramVariant:
    """Return the variant descriptor for ``name``, or raise with the supported names."""
    try:
        return ENGRAM_VARIANTS[name]
    except KeyError:
        supported = ", ".join(repr(key) for key in ENGRAM_VARIANTS)
        raise ValueError(f"engram_variant must be one of {supported}; got {name!r}.") from None
