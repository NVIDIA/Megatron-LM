# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import functools
import inspect
import logging
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from enum import Enum
from functools import lru_cache
from typing import TYPE_CHECKING, Any, get_args, get_type_hints

from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.spec_utils import ModuleSpec

if TYPE_CHECKING:
    from megatron.training.config.container import ConfigContainerBase

logger = logging.getLogger(__name__)

# Runtime services attached after construction are not checkpoint configuration.
_TRANSFORMER_RUNTIME_FIELDS = frozenset(
    {
        "timers", "finalize_model_grads_func", "grad_scale_func", "moe_grad_scale_func",
        "mtp_grad_scale_func", "no_sync_func", "grad_sync_func", "param_sync_func",
        "experimental_attention_variant_loss_scale_func",
    }
)


def apply_config_overrides(config: "ConfigContainerBase", overrides: list[str]) -> None:
    """Apply dotted KEY=VALUE overrides to existing public dataclass fields in place.

    Preserve native objects and callbacks; framework startup still owns finalization.
    Config sections and callables must be specified in the Python recipe rather
    than replaced by a CLI leaf assignment. Config classes own normalization and
    derivation of dependent fields during finalization, after all overrides.

    Args:
        config: Native configuration to update.
        overrides: Ordered KEY=VALUE strings; repeated keys use the last value.

    Raises:
        ValueError: An override is malformed or does not name an editable field.
    """
    import torch
    from omegaconf import OmegaConf

    for override in overrides:
        path, separator, literal = override.partition("=")
        if not separator:
            raise ValueError(f"Expected KEY=VALUE, got {override!r}")
        names = path.split(".")
        owner = config
        for index, name in enumerate(names):
            if (
                not name
                or name.startswith("_")
                or not is_dataclass(owner)
                or isinstance(owner, type)
                or name not in {field.name for field in dataclass_fields(owner) if field.init}
            ):
                raise ValueError(f"Not an editable config field: {path!r}")
            if index < len(names) - 1:
                owner = getattr(owner, name)
        current = getattr(owner, names[-1])
        if is_dataclass(current):
            raise ValueError(f"Override a field within {path!r}, not the entire config section")
        if callable(current):
            raise ValueError(f"Define the Python callable or class {path!r} in the recipe")
        value = OmegaConf.to_container(OmegaConf.from_dotlist([f"value={literal}"]), resolve=True)[
            "value"
        ]
        # OmegaConf leaves dtype/enum names as strings; preserve the recipe's typed leaves.
        annotation = get_type_hints(type(owner)).get(names[-1])
        field_types = get_args(annotation) or (annotation,)
        enum_type = next(
            (t for t in field_types if isinstance(t, type) and issubclass(t, Enum)),
            type(current) if isinstance(current, Enum) else None,
        )
        field = next(field for field in dataclass_fields(owner) if field.name == names[-1])
        if value is None and (type(None) in field_types or field.default is None):
            pass
        elif isinstance(current, torch.dtype) or torch.dtype in field_types:
            dtype = (
                getattr(torch, value.removeprefix("torch."), None)
                if isinstance(value, str)
                else None
            )
            if not isinstance(dtype, torch.dtype):
                raise ValueError(f"Invalid torch dtype for {path!r}: {value!r}")
            value = dtype
        elif enum_type is not None:
            try:
                value = (
                    enum_type[value]
                    if isinstance(value, str) and value in enum_type.__members__
                    else enum_type(value)
                )
            except (ValueError, TypeError) as error:
                raise ValueError(f"Invalid {enum_type.__name__} for {path!r}: {value!r}") from error
        setattr(owner, names[-1], value)


def serialize_dataclass(
    config: Any, *, skip_fields: frozenset[str] = frozenset(), encode_callables: bool = False
) -> dict[str, Any]:
    """Serialize dataclass fields recursively, with an importable class target.

    Args:
        config: Dataclass instance to serialize.
        skip_fields: Runtime-only field names to omit throughout this subtree.
        encode_callables: Encode importable callables for dictionary round trips.
            Unresolvable callable fields are omitted. Otherwise callables pass
            through unchanged for the existing YAML representers.

    Returns:
        The dataclass fields and their class's ``_target_``.
    """
    if isinstance(config, TransformerConfig):
        skip_fields = skip_fields | _TRANSFORMER_RUNTIME_FIELDS
        encode_callables = True
    if isinstance(config, ModuleSpec):
        # Specs contain partials whose keyword arguments can themselves be dataclasses.
        encode_callables = True
    convert = functools.partial(
        serialize_value, skip_fields=skip_fields, encode_callables=encode_callables
    )
    result = {"_target_": f"{config.__class__.__module__}.{config.__class__.__qualname__}"}
    for field in dataclass_fields(config):
        if field.name.startswith("_") or field.name in skip_fields:
            continue
        value = getattr(config, field.name)
        if (
            field.name == "linear_cp_layout"
            and isinstance(config, TransformerConfig)
            and getattr(config, "_linear_cp_layout_explicit", True) is False
            and value == "zigzag"
        ):
            # TransformerConfig fills an unset linear_cp_layout with zigzag and records that
            # it was implicit in a private field, which is not serialized. Emit the unset value
            # so deserialization re-derives the implicit layout instead of making zigzag
            # explicit, which would change hybrid CP behavior or fail chunkwise validation.
            value = None
        if encode_callables and callable(value) and (
            isinstance(value, type) or not is_dataclass(value)
        ):
            encoded = _encode_callable(value, convert)
            if encoded is not None:
                result[field.name] = encoded
        else:
            result[field.name] = convert(value)
    return result


def serialize_value(
    value: Any, *, skip_fields: frozenset[str] = frozenset(), encode_callables: bool = False
) -> Any:
    """Recursively serialize configs, dataclasses, collections, and model-spec inputs."""
    # Imported lazily: the container and model configs also use these helpers.
    from megatron.training.config.container import ConfigContainerBase
    from megatron.training.models.base import Serializable

    convert = functools.partial(
        serialize_value, skip_fields=skip_fields, encode_callables=encode_callables
    )
    if not isinstance(value, type):
        if isinstance(value, ConfigContainerBase):
            return value.to_dict()
        if isinstance(value, Serializable):
            return value.as_dict()
        if hasattr(value, "to_cfg_dict"):
            return value.to_cfg_dict()
        if is_dataclass(value):
            return serialize_dataclass(
                value, skip_fields=skip_fields, encode_callables=encode_callables
            )
    if encode_callables and callable(value):
        encoded = _encode_callable(value, convert)
        return value if encoded is None else encoded
    if isinstance(value, (list, tuple)):
        return [convert(item) for item in value]
    if isinstance(value, dict):
        return {key: convert(item) for key, item in value.items()}
    return value


def _encode_callable(value, convert):
    """Encode only callables whose import paths resolve back to the original object."""
    if isinstance(value, functools.partial):
        inner = _encode_callable(value.func, convert)
        if inner is None:
            return None
        encoded = {
            "_target_": inner["_target_"],
            "_partial_": True,
            "_args_": [convert(arg) for arg in value.args],
        }
        encoded.update({key: convert(arg) for key, arg in value.keywords.items()})
        return encoded
    module = inspect.getmodule(value)
    qualname = getattr(value, "__qualname__", None)
    if module is None or qualname is None:
        return None
    resolved = module
    for part in qualname.split("."):
        resolved = getattr(resolved, part, None)
    if resolved != value:
        return None
    return {"_target_": f"{module.__name__}.{qualname}", "_call_": False}


def sanitize_dataclass_config(
    config: dict[str, Any], _visited: set | None = None
) -> dict[str, Any]:
    """Remove init=False fields from a dataclass config dict for backward compatibility.

    This function automatically detects fields with init=False by inspecting the
    target class specified in the config's _target_ field. This handles cases where
    older checkpoints serialized computed fields that should not be passed to __init__.

    The function recursively processes nested dicts that may also be dataclass configs. A target
    class may define a static ``upgrade_cfg_dict(config) -> config`` hook, applied first
    (``DataConfig`` upgrades the sections of older SFT checkpoints).

    Args:
        config: A configuration dictionary, potentially with a _target_ field.
        _visited: Internal set to track visited objects and prevent infinite recursion.

    Returns:
        The sanitized configuration with init=False fields removed.
    """
    if not isinstance(config, dict):
        return config

    if _visited is None:
        _visited = set()
    config_id = id(config)
    if config_id in _visited:
        return config
    _visited.add(config_id)

    target = config.get("_target_")
    init_false_fields: frozenset[str] = frozenset()

    if isinstance(target, str):
        target_class = _resolve_target_class(target)
        if target_class is not None:
            init_false_fields = _get_init_false_fields(target_class)
            upgrade = getattr(target_class, "upgrade_cfg_dict", None)
            if upgrade is not None:
                config = upgrade(config)

    # Process all values, filtering init=False fields and recursing into nested dicts
    sanitized = {}
    for key, value in config.items():
        if key in init_false_fields:
            if target_class is not None:
                logger.debug(
                    f"Removing derived field '{key}' (init=False or a property) from {target_class.__name__} config for backward compatibility"
                )
            continue

        # Recursively sanitize nested dicts (which may be nested dataclass configs)
        if isinstance(value, dict):
            value = sanitize_dataclass_config(value, _visited)
        elif isinstance(value, list):
            value = [
                sanitize_dataclass_config(item, _visited) if isinstance(item, dict) else item
                for item in value
            ]

        sanitized[key] = value

    return sanitized


def _resolve_target_class(target: str) -> type | None:
    """Resolve a _target_ string to a class.

    Args:
        target: A fully qualified class path (e.g., "module.submodule.ClassName").

    Returns:
        The resolved class, or None if resolution fails or the target is not a class.
    """
    from megatron.training.config.instantiate_utils import (
        InstantiationException,
        _resolve_target,
        _validate_target_name,
        target_allowlist,
    )

    # Keep legacy handling for absent optional packages, but never suppress a
    # policy rejection or import a target outside the shared resolver.
    if not target_allowlist.is_allowed(target):
        logger.warning(f"Target '{target}' is not in the allowlist. Skipping resolution.")
        return None
    _validate_target_name(target=target, full_key="")
    try:
        resolved = _resolve_target(target, full_key="", check_callable=False)
    except InstantiationException as exc:
        if isinstance(exc.__cause__, (ImportError, ValueError)):
            cause = exc.__cause__
            while cause.__cause__ is not None:
                cause = cause.__cause__
            logger.warning(f"Could not resolve target '{target}': {cause}")
            return None
        raise
    # Non-class targets, such as the ``Cls.from_dict`` calls the YAML writer emits for
    # Hugging Face configs, have no init=False fields to drop.
    return resolved if isinstance(resolved, type) else None


@lru_cache(maxsize=128)
def _get_init_false_fields(target_class: type) -> frozenset[str]:
    """Get the names a dataclass config dict may carry that its constructor does not take.

    Fields with init=False, and read-only properties: derived state that older files serialized as
    fields (for example ``mock`` and ``split_matrix`` of the Megatron Core dataset configs).

    Args:
        target_class: A dataclass type to inspect.

    Returns:
        A frozenset of the init=False field names and the property names.
    """
    if not is_dataclass(target_class):
        return frozenset()

    properties = {
        name for name in dir(target_class) if isinstance(getattr(target_class, name, None), property)
    }
    return frozenset(f.name for f in dataclass_fields(target_class) if not f.init) | frozenset(
        properties
    )
