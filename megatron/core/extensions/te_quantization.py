# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Transformer Engine quantization integration.

Custom-recipe construction, the selected Transformer Engine recipe, TE autocast contexts and
TE capability checks. Model code should prefer the backend-neutral entry points in
:mod:`megatron.core.quantization.context`, which delegate here for Transformer Engine.
"""

from __future__ import annotations

import importlib
import inspect
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Callable, ContextManager

from megatron.core.enums import Fp8Recipe
from megatron.core.quantization.utils import is_custom_recipe_selected, is_quantization_enabled
from megatron.core.utils import is_te_min_version

if TYPE_CHECKING:
    from transformer_engine.common.recipe import CustomRecipe

    from megatron.core.transformer.transformer_config import TransformerConfig

try:
    import transformer_engine.pytorch as te
    from transformer_engine.common import recipe as te_recipe

    HAVE_TE = True
except ImportError:
    te = None
    te_recipe = None
    HAVE_TE = False


_CUSTOM_RECIPE_CACHE_ATTRIBUTE = "_mcore_custom_recipe_cache"


def resolve_quantizer_factory(dotted_path: str) -> Callable[..., Any]:
    """Resolve a dotted Python import path to a quantizer factory.

    Args:
        dotted_path: Import path in ``package.module.callable`` form.

    Returns:
        The resolved callable.

    Raises:
        ValueError: If the path is malformed or does not resolve to a callable.
    """
    if not isinstance(dotted_path, str) or not dotted_path.strip():
        raise ValueError(
            "quantizer_factory must be a non-empty string with format 'package.module.callable'."
        )

    module_path, separator, attribute = dotted_path.rpartition(".")
    if not separator or not module_path or not attribute:
        raise ValueError(
            f"Invalid quantizer_factory '{dotted_path}'. Expected 'package.module.callable'."
        )

    try:
        module = importlib.import_module(module_path)
    except Exception as exc:
        raise ValueError(
            f"Failed to import module '{module_path}' for quantizer_factory '{dotted_path}': {exc}"
        ) from exc

    try:
        factory = getattr(module, attribute)
    except AttributeError as exc:
        raise ValueError(
            f"Attribute '{attribute}' not found in module '{module_path}' for "
            f"quantizer_factory '{dotted_path}'."
        ) from exc
    if not callable(factory):
        raise ValueError(f"Resolved quantizer_factory '{dotted_path}' is not callable.")
    return factory


def build_custom_recipe(
    quantizer_factory: Callable[..., Any], *, fp8_dpa: bool = False, fp8_mha: bool = False
) -> CustomRecipe:
    """Construct a Transformer Engine ``CustomRecipe``.

    Args:
        quantizer_factory: Callable that creates a fresh quantizer for each requested tensor role.
        fp8_dpa: Whether to quantize dot-product attention through Transformer Engine.
        fp8_mha: Whether to quantize multi-head attention through Transformer Engine.

    Returns:
        A Transformer Engine custom recipe.

    Raises:
        ValueError: If Transformer Engine lacks ``CustomRecipe`` or the requested attention flags.
    """
    if te_recipe is None or not hasattr(te_recipe, "CustomRecipe"):
        raise ValueError(
            "CustomRecipe is not available in this Transformer Engine version. "
            "Please use Transformer Engine >= 2.9."
        )
    if not callable(quantizer_factory):
        raise ValueError("quantizer_factory must be callable.")

    recipe_class = te_recipe.CustomRecipe
    recipe_parameters = inspect.signature(recipe_class).parameters
    kwargs: dict[str, Any] = {"qfactory": quantizer_factory}
    for name, enabled in (("fp8_dpa", fp8_dpa), ("fp8_mha", fp8_mha)):
        if name in recipe_parameters:
            kwargs[name] = enabled
        elif enabled:
            raise ValueError(
                f"CustomRecipe with {name}=True requires a Transformer Engine version that "
                f"supports the '{name}' constructor argument."
            )

    return recipe_class(**kwargs)


def get_cached_custom_recipe(
    owner: Any, quantizer_factory_path: str, *, fp8_dpa: bool = False, fp8_mha: bool = False
) -> CustomRecipe:
    """Resolve and materialize one custom recipe per owning configuration.

    Custom factories may be stateful, and TE associates module recipe state with
    the recipe object. Reconstructing the recipe for every layer or forward pass
    would therefore repeatedly invoke the factory and reset that association.
    """
    key = (quantizer_factory_path, fp8_dpa, fp8_mha)
    cache = getattr(owner, _CUSTOM_RECIPE_CACHE_ATTRIBUTE, None)
    if cache is None:
        cache = {}
        setattr(owner, _CUSTOM_RECIPE_CACHE_ATTRIBUTE, cache)
    if key not in cache:
        cache[key] = build_custom_recipe(
            resolve_quantizer_factory(quantizer_factory_path), fp8_dpa=fp8_dpa, fp8_mha=fp8_mha
        )
    return cache[key]


def get_te_quantization_recipe(config: TransformerConfig) -> Any:
    """Build the selected global Transformer Engine quantization recipe.

    Args:
        config: Transformer configuration containing the global recipe selection.

    Returns:
        The selected Transformer Engine recipe, or ``None`` when quantization is disabled.
    """
    if config.custom_recipe is not None:
        return get_cached_custom_recipe(
            config,
            config.custom_recipe,
            fp8_dpa=config.fp8_dot_product_attention,
            fp8_mha=config.fp8_multi_head_attention,
        )
    if config.fp8:
        from megatron.core.fp8_utils import get_fp8_recipe

        return get_fp8_recipe(config)
    if config.fp4:
        from megatron.core.fp4_utils import get_fp4_recipe

        return get_fp4_recipe(config)
    return None


def get_te_custom_recipe_context(
    config: TransformerConfig, layer_no: int = -1, is_init: bool = False
) -> ContextManager[Any]:
    """Return the Transformer Engine autocast context for the selected custom recipe.

    Args:
        config: Transformer configuration with ``custom_recipe`` selected.
        layer_no: Zero-based global layer index, or -1 for a context covering all layers.
        is_init: Whether the context is used during parameter initialization.

    Returns:
        A Transformer Engine autocast context, or a no-op context for BF16 boundary layers
        and parameter initialization.
    """
    if not HAVE_TE:
        raise RuntimeError("--custom-recipe requires Transformer Engine.")
    if is_init:
        # Canonical custom parameter storage is intentionally not supported yet.
        # Materialize now so invalid import paths fail during model construction
        # and the same recipe object is reused by every forward context.
        get_te_quantization_recipe(config)
        return nullcontext()

    from megatron.core import parallel_state
    from megatron.core.fp8_utils import is_first_last_bf16_layer

    if is_first_last_bf16_layer(config, layer_no):
        return nullcontext()

    amax_group = None
    if parallel_state.model_parallel_is_initialized():
        # Compatibility point while quantization contexts still use MPU global groups.
        amax_group = parallel_state.get_amax_reduction_group(
            with_context_parallel=True, tp_only_amax_red=config.tp_only_amax_red
        )
    return te.autocast(
        enabled=True, recipe=get_te_quantization_recipe(config), amax_reduction_group=amax_group
    )


def get_te_quantization_disabled_context(
    config: TransformerConfig, is_init: bool = False
) -> ContextManager[Any]:
    """Return a context that disables the active Transformer Engine quantization mode."""
    if not HAVE_TE:
        return nullcontext()
    if is_init:
        if not (config.fp8_param or config.fp4_param):
            return nullcontext()
        if config.custom_recipe is not None:
            return te.quantized_model_init(enabled=False)
        return te.fp8_model_init(enabled=False)
    if not is_quantization_enabled(config):
        return nullcontext()
    if config.custom_recipe is not None:
        return te.autocast(enabled=False)
    return te.fp8_autocast(enabled=False)


def _te_validates_save_original_input() -> bool:
    """Feature-detect Transformer Engine's per-quantizer validation of ``save_original_input``."""
    if not HAVE_TE:
        return False
    try:
        from transformer_engine.pytorch.module._common import (  # noqa: F401
            can_reconstruct_wgrad_input_from_original,
        )
    except ImportError:
        return False
    return True


def te_supports_save_original_input(config: TransformerConfig) -> bool:
    """Return whether TE linears may keep their original input instead of a quantized copy.

    Megatron enables ``save_original_input`` on linears whose input is already retained by an
    upstream operation, such as the attention output projection consuming the saved
    dot-product-attention output. Built-in recipes keep their existing gates: delayed scaling
    cannot requantize deterministically, and older TE lacks the option. For custom recipes,
    Transformer Engine validates the resolved input quantizer at runtime and downgrades
    delayed-scaling, unsafe Hybrid, and stochastic-rounding NVFP4 quantizers with a warning,
    so the optimization is enabled only on TE builds that ship that validation.
    """
    if is_custom_recipe_selected(config):
        return _te_validates_save_original_input()
    if config.fp8:
        return config.fp8_recipe != Fp8Recipe.delayed and is_te_min_version("2.6.0dev0")
    if config.fp4:
        return is_te_min_version("2.7.0.dev0")
    return False
