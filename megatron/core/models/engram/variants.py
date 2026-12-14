# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright 2026 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
#
# The Qwen multiplier generator is adapted from Hugging Face Transformers
# (src/transformers/models/qwen4_exp/modeling_qwen4_exp.py),
# https://github.com/huggingface/transformers at revision
# fd3cf0140de03f7619ac95b5cfed05b711ff9e22, licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0).

"""Addressing, boundary and fusion choices for Engram memories."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

DEEPSEEK_VARIANT_NAME = "deepseek"
DEEPSEEK_V41_VARIANT_NAME = "deepseek_v41"
QWEN_VARIANT_NAME = "qwen"

GATED_CONV_FUSION = "gated_conv"
GATED_FUSION = "gated"


# Constants of the official Qwen splitmix64 hash-constant generator.
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_QWEN_LAYER_SEED_PRIME = 10007


def _splitmix64(value: int) -> int:
    """One official splitmix64 step over unsigned 64-bit integers."""
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_qwen_layer_multipliers(
    unigram_vocab_size: int, max_ngram_order: int, ple_layer_index: int, seed: int
) -> tuple[int, ...]:
    """Generate the official Qwen odd multipliers for one PLE layer.

    Multipliers are bounded by ``int64_max // unigram_vocab_size`` so ``token_id * multiplier``
    never overflows signed int64, mirroring the reference implementation exactly.
    """
    half_bound = max(1, (((1 << 63) - 1) // max(unigram_vocab_size, 1)) // 2)
    base_seed = seed + _QWEN_LAYER_SEED_PRIME * ple_layer_index
    multipliers = []
    for index in range(max_ngram_order):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return tuple(multipliers)


@dataclass(frozen=True)
class EngramVariant:
    """Compose a memory without changing the shared row lookup.

    ``build_multipliers`` takes vocabulary size, n-gram order, zero-based memory
    ordinal and seed. Supply it to hash raw token IDs. Leaving it unset loads
    both the remap and multipliers from the tokenizer artifact.
    ``shared_vocab_base`` requires equal row budgets across n-gram orders.
    ``resets_windows_at_boundary_token`` restarts hash windows at EOS.
    ``fusion`` selects either per-channel gates or grouped RMSNorm gates with
    a short convolution. Only the latter uses projection bias and shifted gamma.
    """

    name: str
    fusion: str = GATED_CONV_FUSION
    build_multipliers: Callable[[int, int, int, int], tuple[int, ...]] | None = None
    shared_vocab_base: bool = False
    resets_windows_at_boundary_token: bool = False
    projection_bias: bool = False
    zero_centered_gamma: bool = False

    def __post_init__(self) -> None:
        if self.fusion not in (GATED_CONV_FUSION, GATED_FUSION):
            raise ValueError(f"Unsupported Engram fusion {self.fusion!r}.")
        if not self.has_short_convolution and (self.projection_bias or self.zero_centered_gamma):
            raise ValueError("Projection bias and zero-centered gamma require gated_conv fusion.")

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
DEEPSEEK_V41_VARIANT = EngramVariant(DEEPSEEK_V41_VARIANT_NAME, GATED_FUSION)
QWEN_VARIANT = EngramVariant(
    QWEN_VARIANT_NAME,
    GATED_CONV_FUSION,
    build_multipliers=build_qwen_layer_multipliers,
    shared_vocab_base=True,
    resets_windows_at_boundary_token=True,
    zero_centered_gamma=True,
)

ENGRAM_VARIANTS = {
    variant.name: variant for variant in (DEEPSEEK_VARIANT, DEEPSEEK_V41_VARIANT, QWEN_VARIANT)
}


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
