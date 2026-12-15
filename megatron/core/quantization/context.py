# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Backend-neutral quantization contexts and alignment requirements.

Model code calls these entry points without choosing a quantization backend. FP8 and FP4
dispatch to :mod:`megatron.core.fp8_utils` and :mod:`megatron.core.fp4_utils`; custom recipes
and the Transformer Engine specifics live in :mod:`megatron.core.extensions.te_quantization`.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, ContextManager

from megatron.core.extensions.te_quantization import (
    get_te_custom_recipe_context,
    get_te_quantization_disabled_context,
    get_te_quantization_recipe,
)
from megatron.core.quantization.utils import is_custom_recipe_selected

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig


def get_quantization_alignment(config: TransformerConfig) -> int:
    """Return the required tensor alignment without probing an opaque factory."""
    if is_custom_recipe_selected(config):
        # Canonical and legacy custom spellings share the recipe's declared alignment;
        # the legacy FP8 enum would otherwise fall through to the 16-byte FP8 default.
        recipe = get_te_quantization_recipe(config)
        return getattr(recipe, "quantization_alignment", 128)
    if config.fp8:
        from megatron.core.fp8_utils import get_fp8_align_size

        return get_fp8_align_size(config.fp8_recipe)
    if config.fp4:
        from megatron.core.fp4_utils import get_fp4_align_size

        return get_fp4_align_size(config.fp4_recipe)
    return 0


def get_dense_gemm_alignment(config: TransformerConfig) -> int | None:
    """Return the feature-dimension alignment a quantized dense GEMM needs, if known up front.

    Unlike :func:`get_quantization_alignment`, which pads tokens for grouped operations, this
    is the requirement on a dense projection's own dimensions: 16 for FP8 tensor/delayed/block
    scaling, and 32 for MXFP8 and NVFP4 (16-byte aligned FP4/scale layouts).

    Returns ``None`` for custom recipes: the factory selects each projection's format (or keeps
    it in high precision) only when it runs, so no fixed value is correct at construction time.
    Transformer Engine validates every GEMM against the quantizer actually selected.
    """
    if is_custom_recipe_selected(config):
        return None
    if config.fp8:
        from megatron.core.fp8_utils import get_fp8_align_size

        return get_fp8_align_size(config.fp8_recipe)
    if config.fp4:
        return 32
    return None


def get_quantization_context(
    config: TransformerConfig, layer_no: int = -1, is_init: bool = False
) -> ContextManager[Any]:
    """Return the quantization context for the selected global recipe.

    Args:
        config: Transformer configuration containing the global recipe selection.
        layer_no: Zero-based global layer index, or -1 for a context covering all layers.
        is_init: Whether the context is used during parameter initialization.

    Returns:
        The backend context for the selected mode, or a no-op context.
    """
    if config.custom_recipe is None:
        if config.fp8:
            from megatron.core.fp8_utils import get_fp8_context

            return get_fp8_context(config, layer_no, is_init)
        if config.fp4:
            from megatron.core.fp4_utils import get_fp4_context

            return get_fp4_context(config, layer_no, is_init)
        return nullcontext()

    return get_te_custom_recipe_context(config, layer_no, is_init)


def get_quantization_disabled_context(
    config: TransformerConfig, is_init: bool = False
) -> ContextManager[Any]:
    """Return a context that disables the active quantization mode.

    Args:
        config: Transformer configuration containing the global recipe selection.
        is_init: Whether to disable quantized parameter initialization instead of compute.

    Returns:
        A context that disables quantization, or a no-op context when nothing is active.
    """
    return get_te_quantization_disabled_context(config, is_init)
