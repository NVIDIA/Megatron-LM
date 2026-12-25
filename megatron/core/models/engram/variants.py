# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Addressing, boundary and fusion choices for Engram memories."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

DEEPSEEK_VARIANT_NAME = "deepseek"

GATED_CONV_FUSION = "gated_conv"


@dataclass(frozen=True)
class EngramVariant:
    """Compose a memory without changing the shared row lookup.

    ``build_multipliers`` takes vocabulary size, n-gram order, zero-based memory
    ordinal and seed. Supply it to hash raw token IDs. Leaving it unset loads
    both the remap and multipliers from the tokenizer artifact.
    ``shared_vocab_base`` requires equal row budgets across n-gram orders.
    ``resets_windows_at_boundary_token`` restarts hash windows at EOS.
    Gated convolution uses grouped RMSNorm gates and a causal short convolution.
    """

    name: str
    fusion: str = GATED_CONV_FUSION
    build_multipliers: Callable[[int, int, int, int], tuple[int, ...]] | None = None
    shared_vocab_base: bool = False
    resets_windows_at_boundary_token: bool = False
    projection_bias: bool = False
    zero_centered_gamma: bool = False

    def __post_init__(self) -> None:
        if self.fusion != GATED_CONV_FUSION:
            raise ValueError(f"Unsupported Engram fusion {self.fusion!r}.")

    @property
    def uses_tokenizer_artifact(self) -> bool:
        """Read remap and multipliers from an offline artifact."""
        return self.build_multipliers is None

    @property
    def boundary_token_flag(self) -> str:
        """The boundary ID is independent of the source of the multipliers."""
        return (
            "engram_eos_token_id"
            if self.resets_windows_at_boundary_token
            else "engram_pad_token_id"
        )

    @property
    def has_short_convolution(self) -> bool:
        """Whether the fusion runs the causal short convolution."""
        return self.fusion == GATED_CONV_FUSION


DEEPSEEK_VARIANT = EngramVariant(DEEPSEEK_VARIANT_NAME, GATED_CONV_FUSION, projection_bias=True)

ENGRAM_VARIANTS = {variant.name: variant for variant in (DEEPSEEK_VARIANT,)}


def resolve_variant(name: str | EngramVariant) -> EngramVariant:
    """Return the variant descriptor for ``name``, or raise with the supported names."""
    if isinstance(name, EngramVariant):
        if ENGRAM_VARIANTS.get(name.name, name) != name:
            raise ValueError(f"Custom Engram variant conflicts with registered name {name.name!r}.")
        return name
    try:
        return ENGRAM_VARIANTS[name]
    except KeyError:
        supported = ", ".join(repr(key) for key in ENGRAM_VARIANTS)
        raise ValueError(f"engram_variant must be one of {supported}; got {name!r}.") from None
