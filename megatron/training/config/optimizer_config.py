# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Recipe integration for Core's existing optimizer override mappings."""

import json
import math
from collections.abc import Callable
from dataclasses import fields, replace
from typing import Any, Literal, cast

from megatron.core.optimizer import (
    OptimizerConfig,
    get_mup_config_overrides,
    get_standard_config_overrides,
    merge_config_overrides,
)
from megatron.core.optimizer.optimizer_config import ParamKey
from megatron.core.optimizer_param_scheduler import (
    ParamGroupOverride,
    combine_param_group_overrides,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import unwrap_model

OptimizerConfigOverrides = dict[ParamKey, ParamGroupOverride]
OptimizerConfigOverrideHook = Callable[..., OptimizerConfigOverrides]


def parse_optimizer_config_overrides(spec: str) -> OptimizerConfigOverrides:
    """Convert CLI JSON keyed by parameter-name globs to Core's recipe mapping."""

    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = value
        return result

    try:
        # All numeric fields in ParamGroupOverride are floats.
        rules = json.loads(spec, object_pairs_hook=unique_keys, parse_int=float)
    except ValueError as error:
        raise ValueError(f"Invalid --optimizer-config-overrides JSON: {error}") from error
    if not isinstance(rules, dict):
        raise ValueError("--optimizer-config-overrides expects a JSON object keyed by name pattern")

    overrides: OptimizerConfigOverrides = {}
    for pattern, settings in rules.items():
        if not pattern.strip() or not isinstance(settings, dict):
            raise ValueError(
                f"Expected a parameter name pattern and an object of overrides: {pattern!r}"
            )
        for field, value in settings.items():
            if field not in ParamGroupOverride.__annotations__:
                raise ValueError(f"Unknown optimizer group field {field!r} for {pattern!r}")
            if field == "optimizer":
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{pattern!r}: optimizer must be a nonempty string")
            elif not isinstance(value, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{pattern!r}: {field} must be a finite nonnegative number")
        if (
            "min_lr" in settings
            and "max_lr" in settings
            and settings["min_lr"] > settings["max_lr"]
        ):
            raise ValueError(f"{pattern!r}: min_lr cannot exceed max_lr")
        overrides[ParamKey(name=pattern)] = cast(ParamGroupOverride, settings)
    return overrides


def build_optimizer_config_overrides(
    optimizer_config: OptimizerConfig,
    model: list[MegatronModule],
    overrides: OptimizerConfigOverrides | OptimizerConfigOverrideHook | None = None,
    *,
    mode: Literal["extend", "replace"] = "extend",
) -> OptimizerConfigOverrides:
    """Resolve a mapping or callable after the actual model has been constructed.

    Callables receive keyword arguments ``optimizer_config`` and ``model`` and return a
    ParamKey-to-ParamGroupOverride dictionary. Dataclass callables need no base class and
    can use the training configuration's existing serialization/target allowlist.

    Extend mode retains standard WD/decoupled-LR rules; replace mode replaces those rules
    explicitly. An empty mapping in extend mode makes no changes. Enabled model features
    (muP and LSQ) are composed in either mode and conflicts raise rather than taking the
    value from the last dictionary. Feature policy comes from the constructed model.
    """
    if mode not in ("extend", "replace"):
        raise ValueError(f"Unknown optimizer override mode: {mode!r}; use 'extend' or 'replace'.")
    custom = (
        overrides(optimizer_config=optimizer_config, model=model)
        if callable(overrides)
        else overrides
    )
    if custom is None and overrides is None:
        custom = {}
    if not isinstance(custom, dict):
        raise TypeError("Optimizer override hooks must return a ParamKey-to-override dictionary.")
    if any(not isinstance(key, ParamKey) for key in custom):
        raise TypeError("Optimizer override dictionary keys must be ParamKey objects.")

    standard = get_standard_config_overrides(optimizer_config) if mode == "extend" else {}
    model_chunks = unwrap_model(model)
    # Core's MIMO entry point delegates to per-module factories and does not consume
    # the ordinary config_overrides argument. Do not silently discard a recipe hook.
    from megatron.core.models.mimo.model.base import MimoModel

    if isinstance(model_chunks[0], MimoModel) and (custom or mode == "replace"):
        raise NotImplementedError("MIMO optimizer overrides must be configured per module.")
    # Plain torch modules have no model-specific policy; retain the standard rules.
    model_config = getattr(model_chunks[0], "config", None)
    mup = (
        get_mup_config_overrides(
            optimizer_config, model_config.mup_width_mult, optimizer_config.optimizer
        )
        if getattr(model_config, "use_mup", False)
        else {}
    )
    # Flextron and other model builders may use a transform config different from cfg.model.
    # The LSQ hook records the actual setting on the model without a process-global patch.
    from megatron.post_training.optimizer import get_lsq_config_overrides

    lsq = []
    for chunk in model_chunks:
        scale_wd_mult = getattr(chunk, "_lsq_scale_wd_mult", None)
        lsq.append(
            get_lsq_config_overrides(
                getattr(chunk, "_lsq_scale_lr", None),
                base_lr=optimizer_config.lr,
                scale_min_lr=getattr(chunk, "_lsq_scale_min_lr", None),
                base_min_lr=optimizer_config.min_lr,
                scale_wd_mult=1.0 if scale_wd_mult is None else scale_wd_mult,
            )
        )
    combined = merge_config_overrides(standard, mup, *lsq, custom)
    # Validate overlapping selectors before removing no-op fields: explicitly asking
    # for the base LR must still conflict with a matching muP/custom LR rule.
    for chunk in model_chunks:
        for name, param in chunk.named_parameters():
            if param.requires_grad:
                effective = combine_param_group_overrides(
                    [value for selector, value in combined.items() if selector.matches(param, name)]
                )
                maximum = effective.get("max_lr", optimizer_config.lr)
                minimum = effective.get("min_lr", optimizer_config.min_lr)
                if maximum is not None and minimum is not None and minimum > maximum:
                    raise ValueError(
                        f"Optimizer minimum learning rate exceeds its maximum for {name}: "
                        f"{minimum} > {maximum}."
                    )
    defaults = {
        "max_lr": optimizer_config.lr,
        "min_lr": optimizer_config.min_lr,
        "wd_mult": 1.0,
        "lr_mult": 1.0,
        "is_decoupled_lr": False,
        "is_dsa_indexer": False,
    }
    # Core groups by the raw override tuple, while checkpoints use effective values.
    # Canonicalize this new recipe API without changing legacy factory callers' groups.
    normalized = {}
    for selector, values in combined.items():
        values = {
            key: value
            for key, value in values.items()
            if key not in defaults or value != defaults[key]
        }
        if values:
            normalized[selector] = values
    return normalized


def optimizer_config_overrides_from_entries(entries: list) -> OptimizerConfigOverrides:
    """Reconstruct a mapping whose dataclass selectors cannot be YAML mapping keys.

    This is an ordinary importable config target. JSON/YAML turn tuples into lists;
    normalize ParamKey collections back to tuples so the selectors remain hashable.
    """
    mappings = []
    for selector, overrides in entries:
        selector = replace(
            selector,
            **{
                field.name: tuple(getattr(selector, field.name))
                for field in fields(selector)
                if isinstance(getattr(selector, field.name), list)
            },
        )
        mappings.append({selector: overrides})
    return merge_config_overrides(*mappings)


def serialize_optimizer_config_overrides(overrides: OptimizerConfigOverrides) -> dict:
    """Encode Core selector keys using the configuration system's existing targets."""
    from megatron.training.config.utils import serialize_dataclass, serialize_value

    return {
        "_target_": f"{__name__}.optimizer_config_overrides_from_entries",
        "entries": [
            [serialize_dataclass(key, encode_callables=True), serialize_value(value)]
            for key, value in overrides.items()
        ],
    }
