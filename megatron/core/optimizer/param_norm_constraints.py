# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Declare post-step L2 norm constraints on vectors of trainable parameters."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import torch


class ParamNormRule(ABC):
    """Map each complete vector's L2 norm to the scale applied to that vector."""

    @abstractmethod
    def validation_key(self) -> tuple:
        """Return the settings that peers sharing a vector must agree on."""

    @abstractmethod
    def multipliers(self, norms: torch.Tensor) -> torch.Tensor:
        """Return one multiplier per norm, with the same shape and device."""


class EmbeddingMinNormStats:
    """Interval totals of the embedding floor on its reporting optimizer."""

    def __init__(self) -> None:
        self._totals: torch.Tensor | None = None

    def record(self, norms: torch.Tensor, rows_to_scale: torch.Tensor, target_norm: float) -> None:
        """Accumulate rows scaled, rows checked, squared norm delta, and exact-zero rows."""
        if self._totals is None:
            self._totals = norms.new_zeros((4,), dtype=torch.float64)
        self._totals[0].add_(rows_to_scale.sum())
        self._totals[1].add_(norms.numel())
        norm_delta = torch.where(rows_to_scale, target_norm - norms, 0.0)
        self._totals[2].add_(norm_delta.square().sum())
        self._totals[3].add_((norms == 0.0).sum())

    def consume(self) -> torch.Tensor | None:
        """Return this interval's totals and start a new interval."""
        totals = self._totals
        self._totals = None
        return totals


@dataclass(frozen=True)
class EmbeddingMinNorm(ParamNormRule):
    """Rescale nonzero rows below the threshold to twice the threshold."""

    threshold: float
    stats: EmbeddingMinNormStats | None = field(
        default=None, kw_only=True, compare=False, repr=False
    )

    def validation_key(self) -> tuple:
        """Only the threshold changes the multipliers."""
        return (self.threshold,)

    def multipliers(self, norms: torch.Tensor) -> torch.Tensor:
        """Return one multiplier per row and record the pre-projection norms in ``stats``."""
        rows_to_scale = (norms > 0.0) & (norms < self.threshold)
        target_norm = 2.0 * self.threshold
        if self.stats is not None:
            self.stats.record(norms, rows_to_scale, target_norm)
        return torch.where(
            rows_to_scale, target_norm / norms.clamp_min(torch.finfo(norms.dtype).tiny), 1.0
        )


@dataclass(frozen=True, eq=False)
class ParamNormConstraint:
    """Declare which vectors of a parameter a rule normalizes.

    With ``vector_axis="rows"`` each matrix row is one vector. Every axis needs an entry in
    ``_NORM_LAYOUT_BY_VECTOR_AXIS``; only rows are implemented.
    """

    parameter: torch.nn.Parameter
    rule: ParamNormRule
    vector_axis: Literal["rows"] = field(kw_only=True)
    name: str = field(default="", kw_only=True)

    @classmethod
    def rows(cls, parameter: torch.nn.Parameter, rule: ParamNormRule) -> "ParamNormConstraint":
        """Apply ``rule`` to each row of ``parameter``."""
        return cls(parameter, rule, vector_axis="rows")

    def validation_key(self) -> tuple:
        """Identify the vector axis, rule type and rule settings."""
        rule_type = type(self.rule)
        return (
            self.vector_axis,
            rule_type.__module__,
            rule_type.__qualname__,
            self.rule.validation_key(),
        )


class ParamNormRecipe(ABC):
    """Select the parameters, vector axes and rules for a model chunk."""

    @abstractmethod
    def __call__(self, model_chunk: torch.nn.Module) -> Iterable[ParamNormConstraint]:
        """Return the constraints on this chunk's parameters."""


class EmbeddingMinNormRecipe(ParamNormRecipe):
    """Floor the rows of trainable word-embedding tables, including tied pipeline copies."""

    def __init__(self, threshold: float) -> None:
        self.rule = EmbeddingMinNorm(threshold)

    def __call__(self, model_chunk: torch.nn.Module) -> list[ParamNormConstraint]:
        return [
            ParamNormConstraint.rows(parameter, self.rule)
            for parameter in model_chunk.parameters()
            if parameter.requires_grad and getattr(parameter, "is_word_embedding_parameter", False)
        ]


def get_param_norm_recipe(config) -> ParamNormRecipe | None:
    """Return the norm recipe that an optimizer config selects, or None.

    Optimizers, their Megatron FSDP rejections and the factory's setup check resolve it here.
    """
    if config.embedding_min_norm is None:
        return None
    return EmbeddingMinNormRecipe(config.embedding_min_norm)


def collect_param_norm_constraints(
    model_chunks: Sequence[torch.nn.Module],
    recipe: ParamNormRecipe,
    params: Sequence[torch.nn.Parameter] | None = None,
) -> list[ParamNormConstraint]:
    """Evaluate the recipe, then name, deduplicate and sort its declarations by name.

    With ``params``, keep only constraints on those parameters. The recipe also sees any of
    them that no chunk enumerates, named by position. Sorting by name gives peers the same
    reduction order.
    """
    declarations, named = {}, {}

    def declare(chunk, names):
        for constraint in recipe(chunk):
            name = names.get(constraint.parameter)
            if name is None or not constraint.parameter.requires_grad:
                raise ValueError("A norm recipe must select trainable parameters of its chunk")
            first = declarations.setdefault(constraint.parameter, replace(constraint, name=name))
            if first.validation_key() != constraint.validation_key():
                raise ValueError(f"Conflicting norm constraints for {name}")

    for index, chunk in enumerate(model_chunks):
        prefix = f"chunk{index}." if len(model_chunks) > 1 else ""
        names = {param: prefix + name for name, param in chunk.named_parameters()}
        declare(chunk, names)
        for param, name in names.items():
            named.setdefault(param, name)
    if params is not None:
        unnamed = [param for param in params if param not in named]
        if unnamed:
            declare(
                torch.nn.ParameterList(unnamed),
                {param: f"<unnamed parameter {i}>" for i, param in enumerate(unnamed)},
            )
        kept = set(params)
        declarations = {p: c for p, c in declarations.items() if p in kept}
    return sorted(declarations.values(), key=lambda constraint: constraint.name)
