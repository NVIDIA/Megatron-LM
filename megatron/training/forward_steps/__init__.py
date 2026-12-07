# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared forward steps for Megatron-LM training."""

import sys
from collections.abc import Callable

from megatron.training.config import PretrainConfigContainer
from megatron.training.config.instantiate_utils import _resolve_target


def resolve_forward_step(
    config: PretrainConfigContainer, forward_step_func: Callable | None = None
) -> Callable:
    """Return the forward step to train ``config`` with, as recorded in ``config.forward_step``.

    A step passed explicitly takes precedence. It is recorded as its importable
    ``module:qualname``, or as ``None`` when it has none (a lambda or a partial, for example).
    Otherwise the ``module:function`` reference in ``config.forward_step`` is loaded through the
    config target allowlist, which allows ``megatron.training.`` by default.

    Args:
        config: Training configuration.
        forward_step_func: Step to train with instead of ``config.forward_step``.

    Returns:
        The forward step.

    Raises:
        TypeError: ``forward_step_func`` is not callable.
        ValueError: No step is passed and ``config.forward_step`` is unset or malformed.
        InstantiationException: The reference is outside the allowlist, cannot be loaded or
            does not name a callable.
    """
    if forward_step_func is not None:
        if not callable(forward_step_func):
            raise TypeError(f"forward_step_func must be callable, got {forward_step_func!r}")
        config.forward_step = _reference(forward_step_func)
        return forward_step_func
    reference = config.forward_step
    if reference is None:
        raise ValueError(
            "No forward step: set config.forward_step to a module:function reference "
            "or pass forward_step_func"
        )
    parts = reference.split(":") if isinstance(reference, str) else []
    if len(parts) != 2 or not all(parts):
        raise ValueError(
            f"config.forward_step must be a module:function reference, got {reference!r}"
        )
    return _resolve_target(".".join(parts), full_key="forward_step")


def _reference(step: Callable) -> str | None:
    """Name ``step`` as ``module:qualname`` if that name finds the same object, else None."""
    module = getattr(step, "__module__", None)
    qualname = getattr(step, "__qualname__", None)
    if not isinstance(module, str) or not isinstance(qualname, str):
        return None
    found = sys.modules.get(module)
    for name in qualname.split("."):
        found = getattr(found, name, None)
    return f"{module}:{qualname}" if found is step else None
