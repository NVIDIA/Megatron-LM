# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Static per-layer activation recomputation policy definitions and pure resolver."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional, Union

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig

RecomputeMode = Literal["none", "selective", "full"]
IndexSpec = Union[int, str, Sequence[int], None]
LayerTypeSpec = Union[str, Sequence[str], None]

_VALID_MODES = frozenset(("none", "selective", "full"))


def _normalize_index_spec(value: IndexSpec, field_name: str) -> Union[str, tuple[int, ...], None]:
    """Validate and canonicalize an index/slice selector field."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{field_name} cannot be a bool.")
    if isinstance(value, int):
        return (value,)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} slice string cannot be empty.")
        _parse_slice_string(stripped, field_name)
        return stripped
    if isinstance(value, Sequence):
        items: list[int] = []
        for elem in value:
            if isinstance(elem, bool) or not isinstance(elem, int):
                raise TypeError(f"{field_name} sequence entries must be ints, got {elem!r}.")
            items.append(elem)
        if not items:
            raise ValueError(f"{field_name} sequence cannot be empty.")
        return tuple(items)
    raise TypeError(
        f"{field_name} must be None, int, slice string, or sequence of ints; got {type(value)!r}."
    )


def _parse_slice_string(spec: str, field_name: str) -> slice:
    """Parse a Python-style slice string ``start:stop[:step]``."""
    parts = spec.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(
            f"{field_name} string must be a slice like 'start:stop' or 'start:stop:step', "
            f"got {spec!r}."
        )
    parsed: list[Optional[int]] = []
    for part in parts:
        token = part.strip()
        if token == "":
            parsed.append(None)
        else:
            try:
                parsed.append(int(token))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid integer {token!r} in {field_name} slice {spec!r}."
                ) from exc
    if len(parsed) == 2:
        parsed.append(None)
    if parsed[2] == 0:
        raise ValueError(f"Slice step cannot be 0 in {field_name}: {spec!r}.")
    return slice(parsed[0], parsed[1], parsed[2])


def _resolve_index_spec(spec: Union[str, tuple[int, ...], None], length: int) -> Optional[set[int]]:
    """Resolve a canonical index/slice specification against an axis of size ``length``."""
    if spec is None:
        return None
    if length <= 0:
        return set()
    if isinstance(spec, str):
        sl = _parse_slice_string(spec, "slice")
        return set(range(*sl.indices(length)))
    resolved: set[int] = set()
    for idx in spec:
        norm = idx + length if idx < 0 else idx
        if 0 <= norm < length:
            resolved.add(norm)
    return resolved


def _normalize_layer_types(value: LayerTypeSpec) -> Optional[tuple[str, ...]]:
    """Validate and canonicalize layer type predicates."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("layer_types cannot contain empty strings.")
        return (stripped,)
    if isinstance(value, Sequence):
        normalized: list[str] = []
        for elem in value:
            if not isinstance(elem, str) or not elem.strip():
                raise ValueError(f"layer_types entries must be non-empty strings, got {elem!r}.")
            token = elem.strip()
            if token not in normalized:
                normalized.append(token)
        if not normalized:
            raise ValueError("layer_types sequence cannot be empty.")
        return tuple(normalized)
    raise TypeError(f"layer_types must be None, str, or sequence of str; got {type(value)!r}.")


@dataclass(frozen=True)
class LayerRecomputePolicy:
    """Resolved activation recomputation policy for a single physical layer."""

    mode: RecomputeMode = "none"
    modules: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(
                f"Invalid recompute policy mode {self.mode!r}; "
                f"expected one of {sorted(_VALID_MODES)}."
            )
        if isinstance(self.modules, str):
            raw_modules: Iterable[str] = (self.modules,)
        elif isinstance(self.modules, Iterable):
            raw_modules = self.modules
        else:
            raise TypeError(
                f"modules must be an iterable of module names, got {type(self.modules)!r}."
            )

        deduped: list[str] = []
        for mod in raw_modules:
            if not isinstance(mod, str) or not mod.strip():
                raise ValueError(
                    f"Selective recompute module names must be non-empty strings, got {mod!r}."
                )
            name = mod.strip()
            if name not in deduped:
                deduped.append(name)
        object.__setattr__(self, "modules", tuple(deduped))

        if self.mode == "selective" and not self.modules:
            raise ValueError("LayerRecomputePolicy(mode='selective') requires at least one module.")
        if self.mode != "selective" and self.modules:
            raise ValueError(
                f"LayerRecomputePolicy(mode={self.mode!r}) cannot specify selective modules: "
                f"{self.modules!r}."
            )


@dataclass(frozen=True)
class LayerSelector:
    """Static predicate matching physical layers by topology, type, and position.

    Axis semantics:
      - ``pp_ranks``: pipeline stage rank index (resolved against ``pp_size`` when provided).
      - ``vp_stages``: virtual pipeline chunk index (resolved against ``vp_size`` when provided).
      - ``layer_types``: physical layer type tag (e.g., ``'dense'``, ``'moe'``, ``'attention'``,
        ``'mlp'``, ``'mamba'``, ``'gdn'``).
      - ``global_layers``: 0-based global decoder layer index over ``[0, total_num_layers)``.
      - ``local_layers``: 0-based local layer index within each ``(pp_rank, vp_stage)`` chunk.
      - ``matched_layers``: 0-based index among layers in each ``(pp_rank, vp_stage)`` chunk that
        matched all other predicates (useful for selecting the first/last N matching layers per
        chunk).
    """

    pp_ranks: IndexSpec = None
    vp_stages: IndexSpec = None
    layer_types: LayerTypeSpec = None
    global_layers: IndexSpec = None
    local_layers: IndexSpec = None
    matched_layers: IndexSpec = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "pp_ranks", _normalize_index_spec(self.pp_ranks, "pp_ranks"))
        object.__setattr__(self, "vp_stages", _normalize_index_spec(self.vp_stages, "vp_stages"))
        object.__setattr__(self, "layer_types", _normalize_layer_types(self.layer_types))
        object.__setattr__(
            self, "global_layers", _normalize_index_spec(self.global_layers, "global_layers")
        )
        object.__setattr__(
            self, "local_layers", _normalize_index_spec(self.local_layers, "local_layers")
        )
        object.__setattr__(
            self, "matched_layers", _normalize_index_spec(self.matched_layers, "matched_layers")
        )


@dataclass(frozen=True)
class RecomputeRule:
    """Ordered policy override rule evaluated with last-match-wins precedence."""

    selector: LayerSelector
    policy: LayerRecomputePolicy

    def __post_init__(self) -> None:
        if not isinstance(self.selector, LayerSelector):
            raise TypeError(f"selector must be a LayerSelector, got {type(self.selector)!r}.")
        if not isinstance(self.policy, LayerRecomputePolicy):
            raise TypeError(f"policy must be a LayerRecomputePolicy, got {type(self.policy)!r}.")


@dataclass(frozen=True)
class RecomputePolicyConfig:
    """Declarative per-layer activation recomputation policy."""

    default: LayerRecomputePolicy = LayerRecomputePolicy()
    rules: tuple[RecomputeRule, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.default, LayerRecomputePolicy):
            raise TypeError(f"default must be a LayerRecomputePolicy, got {type(self.default)!r}.")
        if not isinstance(self.rules, Sequence) or isinstance(self.rules, (str, bytes)):
            raise TypeError(f"rules must be a sequence of RecomputeRule, got {type(self.rules)!r}.")
        normalized_rules: list[RecomputeRule] = []
        for rule in self.rules:
            if not isinstance(rule, RecomputeRule):
                raise TypeError(f"rules entries must be RecomputeRule, got {type(rule)!r}.")
            normalized_rules.append(rule)
        object.__setattr__(self, "rules", tuple(normalized_rules))

    def all_policies(self) -> tuple[LayerRecomputePolicy, ...]:
        """Return the default policy and all rule policies."""
        return (self.default, *(rule.policy for rule in self.rules))

    def has_full_mode(self) -> bool:
        """Return whether any declared default or rule uses whole-layer ``'full'`` recompute."""
        return any(policy.mode == "full" for policy in self.all_policies())

    def all_selective_modules(self) -> frozenset[str]:
        """Return the union of selective module names declared across default and rules."""
        modules: set[str] = set()
        for policy in self.all_policies():
            if policy.mode == "selective":
                modules.update(policy.modules)
        return frozenset(modules)


@dataclass(frozen=True)
class LayerMetadata:
    """Topology and layer-kind metadata for one physical layer."""

    global_layer_idx: int
    local_layer_idx: int
    pp_rank: int
    vp_stage: int
    layer_type: str


def resolve_recompute_policy(
    policy_config: RecomputePolicyConfig,
    layers: Sequence[LayerMetadata],
    *,
    total_num_layers: Optional[int] = None,
    pp_size: Optional[int] = None,
    vp_size: Optional[int] = None,
) -> tuple[LayerRecomputePolicy, ...]:
    """Resolve a static per-layer recomputation policy for ``layers``.

    Rules are evaluated in order with last-match-wins semantics starting from
    ``policy_config.default``.
    """
    if not isinstance(policy_config, RecomputePolicyConfig):
        raise TypeError(
            f"policy_config must be a RecomputePolicyConfig, got {type(policy_config)!r}."
        )
    if not layers:
        return ()

    inferred_total_layers = (
        total_num_layers
        if total_num_layers is not None
        else max(layer.global_layer_idx for layer in layers) + 1
    )
    inferred_pp_size = (
        pp_size if pp_size is not None else max(layer.pp_rank for layer in layers) + 1
    )
    inferred_vp_size = (
        vp_size if vp_size is not None else max(layer.vp_stage for layer in layers) + 1
    )

    chunk_groups: dict[tuple[int, int], list[int]] = {}
    for pos, meta in enumerate(layers):
        chunk_groups.setdefault((meta.pp_rank, meta.vp_stage), []).append(pos)

    resolved: list[LayerRecomputePolicy] = [policy_config.default] * len(layers)

    for rule in policy_config.rules:
        sel = rule.selector
        allowed_pp = _resolve_index_spec(sel.pp_ranks, inferred_pp_size)
        allowed_vp = _resolve_index_spec(sel.vp_stages, inferred_vp_size)
        allowed_global = _resolve_index_spec(sel.global_layers, inferred_total_layers)
        allowed_types = set(sel.layer_types) if sel.layer_types is not None else None

        for (pp_rank, vp_stage), positions in chunk_groups.items():
            if allowed_pp is not None and pp_rank not in allowed_pp:
                continue
            if allowed_vp is not None and vp_stage not in allowed_vp:
                continue

            chunk_len = max(layers[pos].local_layer_idx for pos in positions) + 1
            allowed_local = _resolve_index_spec(sel.local_layers, chunk_len)

            candidates: list[int] = []
            for pos in positions:
                meta = layers[pos]
                if allowed_types is not None and meta.layer_type not in allowed_types:
                    continue
                if allowed_global is not None and meta.global_layer_idx not in allowed_global:
                    continue
                if allowed_local is not None and meta.local_layer_idx not in allowed_local:
                    continue
                candidates.append(pos)

            if sel.matched_layers is not None:
                allowed_matched = _resolve_index_spec(sel.matched_layers, len(candidates))
                assert allowed_matched is not None
                matched_positions = [
                    pos for idx, pos in enumerate(candidates) if idx in allowed_matched
                ]
            else:
                matched_positions = candidates

            for pos in matched_positions:
                resolved[pos] = rule.policy

    return tuple(resolved)


def format_recompute_policy_summary(
    layers: Sequence[LayerMetadata], policies: Sequence[LayerRecomputePolicy]
) -> str:
    """Format a compact startup summary of resolved per-layer policies grouped by chunk."""
    if len(layers) != len(policies):
        raise ValueError(
            f"layers ({len(layers)}) and policies ({len(policies)}) must have the same length."
        )
    if not layers:
        return "recompute_policy: <empty>"

    def _tag(policy: LayerRecomputePolicy) -> str:
        if policy.mode == "none":
            return "N"
        if policy.mode == "full":
            return "F"
        return f"S({','.join(policy.modules)})"

    grouped: dict[tuple[int, int], list[tuple[LayerMetadata, LayerRecomputePolicy]]] = {}
    for meta, policy in zip(layers, policies):
        grouped.setdefault((meta.pp_rank, meta.vp_stage), []).append((meta, policy))

    lines: list[str] = []
    for pp_rank, vp_stage in sorted(grouped):
        entries = grouped[(pp_rank, vp_stage)]
        num_full = sum(1 for _, p in entries if p.mode == "full")
        num_sel = sum(1 for _, p in entries if p.mode == "selective")
        num_none = sum(1 for _, p in entries if p.mode == "none")
        seq = " ".join(f"{m.global_layer_idx}:{_tag(p)}" for m, p in entries)
        lines.append(
            f"pp={pp_rank} vp={vp_stage} (full={num_full}, selective={num_sel}, none={num_none}): "
            f"[{seq}]"
        )
    return "\n".join(lines)


def apply_layer_recompute_policy_to_config(
    base_config: "TransformerConfig", policy: LayerRecomputePolicy, *, clone: bool = True
) -> "TransformerConfig":
    """Project a resolved ``LayerRecomputePolicy`` onto a layer-local ``TransformerConfig``.

    Uses shallow copying (``copy.copy``) rather than ``dataclasses.replace`` to avoid
    re-running the full ``TransformerConfig.__post_init__`` normalization pipeline while
    still validating all recomputation invariants on the projected layer config.
    """
    layer_config = copy.copy(base_config) if clone else base_config
    layer_config.recompute_policy = None
    if policy.mode == "none":
        layer_config.recompute_granularity = None
        layer_config.recompute_method = None
        layer_config.recompute_num_layers = None
        layer_config.recompute_modules = []
    elif policy.mode == "selective":
        layer_config.recompute_granularity = "selective"
        layer_config.recompute_method = None
        layer_config.recompute_num_layers = None
        layer_config.recompute_modules = list(policy.modules)
    elif policy.mode == "full":
        layer_config.recompute_granularity = "full"
        layer_config.recompute_method = "block"
        layer_config.recompute_num_layers = 1
        layer_config.recompute_modules = []
    else:
        raise ValueError(f"Unsupported recompute policy mode: {policy.mode!r}")

    layer_config._validate_recompute_settings(check_moe_fuse_input_grad=True)
    return layer_config
