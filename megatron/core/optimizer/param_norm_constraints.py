# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Post-step L2 norm constraints on vectors of trainable parameters.

DistributedOptimizer uses ParamNormPlan to bind and apply constraints.
get_megatron_optimizer uses ParamNormCheck to validate setup across ranks.
"""

import logging
import math
import numbers
import sys
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import torch
import torch.distributed as dist
from torch.distributed.tensor import Placement, Replicate, Shard

from .. import tensor_parallel
from ..fp8_utils import is_grouped_tensor

logger = logging.getLogger(__name__)


class ParamNormRule(ABC):
    """Map each complete vector's L2 norm deterministically to its scale without collectives."""

    @abstractmethod
    def validation_key(self) -> tuple:
        """Return a tuple of every setting that changes ``multipliers``.

        Setup treats two rules of one class with equal keys as one rule. It compares settings
        by type and value, so 1, 1.0 and True differ, as do 0.0 and -0.0. Each setting must be
        None or exactly a bool, int, non-NaN float or str, so subclasses and NumPy scalars are
        rejected. A subclass that adds a setting must extend its parent's key.
        """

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
        """Return the threshold as a float, so 1, 1.0 and np.float64(1.0) are one rule."""
        if not isinstance(self.threshold, numbers.Real):
            raise TypeError(
                "EmbeddingMinNorm threshold must be a real number, "
                f"not {type(self.threshold).__name__}"
            )
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("EmbeddingMinNorm requires a finite positive threshold")
        return (float(self.threshold),)

    def multipliers(self, norms: torch.Tensor) -> torch.Tensor:
        """Return one multiplier per row and record the pre-projection norms in ``stats``."""
        threshold = float(self.threshold)
        rows_to_scale = (norms > 0.0) & (norms < threshold)
        target_norm = 2.0 * threshold
        if self.stats is not None:
            self.stats.record(norms, rows_to_scale, target_norm)
        return torch.where(
            rows_to_scale, target_norm / norms.clamp_min(torch.finfo(norms.dtype).tiny), 1.0
        )


class NormZeroEvent:
    """Count vectors whose computed norm is zero since the last read."""

    def __init__(self) -> None:
        self.count: torch.Tensor | None = None

    def record(self, norms: torch.Tensor) -> None:
        """Accumulate one event for each zero norm, including underflow of the squared values."""
        zeros = (norms == 0).sum()
        if self.count is None:
            self.count = zeros
        else:
            self.count.add_(zeros)

    def consume(self) -> torch.Tensor | None:
        """Start a new interval and return the prior count, if any vectors were checked."""
        count, self.count = self.count, None
        return count


@dataclass(frozen=True)
class UnitNorm(ParamNormRule):
    """Normalize a vector whose computed FP32 L2 norm is finite and positive.

    Squared values can underflow or their sum can overflow. A zero or non-finite computed
    norm leaves the vector unchanged. A sum of squares that underflows to zero is counted as
    a zero event. For n entries, the approximate ordinary FP32 range of norms is
    sqrt(n) * 2**-63 through (but below) 2**64. Subnormal squares lose relative accuracy.
    """

    _zero_events: NormZeroEvent | None = field(
        default=None, kw_only=True, compare=False, repr=False
    )

    def validation_key(self) -> tuple:
        """Unit normalization has no configurable settings."""
        return ()

    def multipliers(self, norms: torch.Tensor) -> torch.Tensor:
        """Return reciprocal finite positive norms and one elsewhere."""
        if self._zero_events is not None:
            self._zero_events.record(norms)
        return torch.where(torch.isfinite(norms) & (norms > 0), norms, 1.0).reciprocal()


@dataclass(frozen=True, eq=False)
class ParamNormConstraint:
    """Apply a rule to each logical row or column of a parameter."""

    parameter: torch.nn.Parameter
    rule: ParamNormRule
    vector_axis: Literal["rows", "columns"] = field(kw_only=True)
    name: str = field(default="", kw_only=True)

    @classmethod
    def rows(cls, parameter: torch.nn.Parameter, rule: ParamNormRule) -> "ParamNormConstraint":
        """Apply ``rule`` to each row of ``parameter``."""
        return cls(parameter, rule, vector_axis="rows")

    @classmethod
    def columns(cls, parameter: torch.nn.Parameter, rule: ParamNormRule) -> "ParamNormConstraint":
        """Apply ``rule`` to each column of ``parameter``."""
        return cls(parameter, rule, vector_axis="columns")

    def validation_key(self) -> tuple:
        """Identify the vector axis, rule type and rule settings."""
        # A str subclass can match a layout key but fail to pickle during the plan exchange.
        if type(self.vector_axis) is not str:
            raise ValueError("vector_axis must be a plain string")

        rule_type = type(self.rule)
        # Local or shadowed classes can share a qualified name but apply different multipliers.
        module = sys.modules.get(rule_type.__module__)
        if module is None or vars(module).get(rule_type.__qualname__) is not rule_type:
            raise ValueError(
                f"Define {rule_type.__qualname__} at module scope under a unique name."
            )

        settings = self.rule.validation_key()
        # Reject invalid keys locally so every rank can report the same setup error.
        if type(settings) is not tuple or any(
            type(value) not in (type(None), bool, int, float, str)
            or (type(value) is float and math.isnan(value))
            for value in settings
        ):
            raise ValueError(
                f"{rule_type.__qualname__}.validation_key() must return a tuple of "
                "None, bool, int, non-NaN float or str settings"
            )
        # Python equates False, 0 and 0.0, and treats the two floating-point zeros as equal.
        typed_settings = tuple(
            (type(value).__name__, repr(value) if type(value) is float else value)
            for value in settings
        )
        return self.vector_axis, rule_type.__module__, rule_type.__qualname__, typed_settings


class ParamNormRecipe(ABC):
    """Select trainable parameters, vector axes and rules deterministically without collectives.

    The optimizer builder calls an explicit recipe once per caller-supplied model chunk.
    Declarations sharing a parameter must agree on its vector axis, rule type and settings.
    """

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


def _collect_param_norm_constraints(
    model_chunks: Sequence[torch.nn.Module],
    recipe: Callable[[torch.nn.Module], Iterable[ParamNormConstraint]],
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
            first_key, key = first.validation_key(), constraint.validation_key()
            if first_key != key:
                raise ValueError(f"Conflicting norm constraints for {name}: {first_key} != {key}")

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


ProcessGroups = tuple[torch.distributed.ProcessGroup, ...]


@dataclass(frozen=True)
class _LocalTile:
    """Resolved local context of one constraint on this rank.

    ``shape`` is the TP/GTP-local matrix, including ``pad_rows`` trailing GTP padding rows. The
    optimizer owns the flat range [start, end). ``end`` stops after the last valid element, so a
    range of padding only has ``end == start``. A mapping may use ``constraint`` to select
    vectors; a coordinate added here later must be one that all reduction peers share.
    """

    constraint: ParamNormConstraint
    shape: tuple[int, int]
    pad_rows: int
    start: int
    end: int


@dataclass(frozen=True)
class _LocalNormMapping(ABC):
    """Map each element of the local range [start, end) to the norm slot of its vector.

    Reduction peers allocate ``num_vectors`` slots in the same vector order. A peer with an
    empty range adds zeros.
    """

    start: int
    end: int
    num_vectors: int

    @abstractmethod
    def add_square_sums(self, sums: torch.Tensor, shard: torch.Tensor) -> None:
        """Add the squares of the local elements to their vector slots."""

    @abstractmethod
    def scale_(self, shard: torch.Tensor, scales: torch.Tensor) -> None:
        """Multiply each local element in place by the scale of its vector."""


@dataclass(frozen=True)
class _RowNormMapping(_LocalNormMapping):
    """Map a flat shard of a row-major matrix to one slot per valid row.

    With width 3 and flat range [2, 7), dots mark elements owned by other ranks.

        row 0   . . 1    adds 1² = 1
        row 1   2 3 4    adds 2² + 3² + 4² = 29
        row 2   5 . .    adds 5² = 25

    Doubling row 1 changes the local shard from [1, 2, 3, 4, 5] to [1, 4, 6, 8, 5].
    """

    width: int

    @classmethod
    def bind(cls, tile: _LocalTile) -> "_RowNormMapping":
        """Keep a slot for every valid local row, including rows this rank owns only in part."""
        num_rows, width = tile.shape
        return cls(tile.start, tile.end, num_vectors=num_rows - tile.pad_rows, width=width)

    def add_square_sums(self, sums: torch.Tensor, shard: torch.Tensor) -> None:
        """Sum squared shard values by row, including partial first and last rows."""
        row, offset = divmod(self.start, self.width)
        position = 0
        if offset:
            head = min(self.width - offset, shard.numel())
            sums[row] += shard[:head].square().sum()
            position = head
            row += 1
        num_full_rows = (shard.numel() - position) // self.width
        if num_full_rows:
            full_end = position + num_full_rows * self.width
            sums[row : row + num_full_rows] += (
                shard[position:full_end].view(num_full_rows, self.width).square().sum(dim=1)
            )
            position = full_end
            row += num_full_rows
        if position < shard.numel():
            sums[row] += shard[position:].square().sum()

    def scale_(self, shard: torch.Tensor, scales: torch.Tensor) -> None:
        """Multiply each shard element in place by the scale of its row."""
        rows = torch.arange(self.start, self.end, dtype=torch.int64, device=shard.device).div_(
            self.width, rounding_mode="floor"
        )
        shard.mul_(scales[rows])


@dataclass(frozen=True)
class _ColumnNormMapping(_LocalNormMapping):
    """Use local column order on every peer, including owners with no valid elements."""

    @classmethod
    def bind(cls, tile: _LocalTile) -> "_ColumnNormMapping":
        """Keep one norm slot per local column, even on a fully padded tile."""
        return cls(tile.start, tile.end, num_vectors=tile.shape[1])

    def _blocks(self, shard: torch.Tensor) -> Iterable[tuple[torch.Tensor, slice]]:
        """Yield each partial row or block of whole rows with its slice of column slots."""
        width = self.num_vectors
        first_column = self.start % width
        head_end = min(width - first_column, shard.numel()) if first_column else 0
        if head_end:
            yield shard[:head_end], slice(first_column, first_column + head_end)
        full_rows, tail = divmod(shard.numel() - head_end, width)
        full_end = head_end + full_rows * width
        if full_rows:
            yield shard[head_end:full_end].view(full_rows, width), slice(None)
        if tail:
            yield shard[full_end:], slice(0, tail)

    def add_square_sums(self, sums: torch.Tensor, shard: torch.Tensor) -> None:
        for block, columns in self._blocks(shard):
            squares = block.square()
            sums[columns].add_(squares.sum(dim=0) if block.ndim == 2 else squares)

    def scale_(self, shard: torch.Tensor, scales: torch.Tensor) -> None:
        for block, columns in self._blocks(shard):
            block.mul_(scales[columns])


@dataclass(frozen=True, eq=False)
class _ParamNormPlanEntry:
    """A constraint bound to this rank's mapping, its reusable FP32 sums and its groups.

    ``reduction_groups`` hold parts of the same vectors and are reduced in order, starting
    with the optimizer's DP shard group when it has more than one rank. ``replica_groups``
    hold copies of these vectors and ``partition_groups`` hold the parameter's other vectors.
    Setup compares peers in all three roles. Rank 0 of the reduction and replica groups reports
    metrics.
    """

    constraint: ParamNormConstraint
    mapping: _LocalNormMapping
    square_sums: torch.Tensor
    reduction_groups: ProcessGroups
    replica_groups: ProcessGroups
    partition_groups: ProcessGroups

    def local_master_shard(self) -> torch.Tensor | None:
        """Return a writable view of this rank's FP32 values, or None if the range is empty.

        An FP32 parameter is scaled in place. A BF16 or FP16 parameter is scaled through its
        FP32 ``main_param`` shard, which starts at the range's start.
        """
        start, end = self.mapping.start, self.mapping.end
        if start == end:
            return None
        parameter = self.constraint.parameter
        if parameter.dtype == torch.float32:
            return parameter.view(-1)[start:end]
        if parameter.main_param is None:
            raise RuntimeError(f"Could not find the FP32 master shard of {self.constraint.name}")
        return parameter.main_param[: end - start]


@dataclass(frozen=True, eq=False)
class ParamNormPlan:
    """Bind one optimizer's constraints and apply them after each successful step."""

    entries: tuple[_ParamNormPlanEntry, ...]
    _stats: EmbeddingMinNormStats = field(default_factory=EmbeddingMinNormStats, repr=False)
    _unit_zero_events: NormZeroEvent = field(default_factory=NormZeroEvent, repr=False)

    @classmethod
    def build(
        cls,
        constraints: Sequence[ParamNormConstraint],
        model_chunks: Sequence[torch.nn.Module],
        *,
        local_range: Callable[[torch.nn.Parameter], tuple[int, int]],
        data_parallel_group: torch.distributed.ProcessGroup,
        report_metrics: bool,
    ) -> "ParamNormPlan":
        """Bind the named constraints selected for this optimizer in reduction order.

        When the optimizer reports metrics, each embedding partition contributes once, from
        rank zero of its reduction and replica groups. Tied copies marked ``shared`` skip reporting.
        """
        chunk_of = {p: chunk for chunk in reversed(model_chunks) for p in chunk.parameters()}
        entries = []
        stats = EmbeddingMinNormStats()
        zero_events = NormZeroEvent()
        for constraint in constraints:
            entry = _bind_param_norm_constraint(
                constraint,
                chunk=chunk_of.get(constraint.parameter, model_chunks[0]),
                local_range=local_range,
                data_parallel_group=data_parallel_group,
            )
            rule = constraint.rule
            # Custom rules own their constructor and state. Only the built-in rules use the
            # plan's interval counters, with one reporter for each logical vector partition.
            if type(rule) in (UnitNorm, EmbeddingMinNorm):
                reports = (
                    report_metrics
                    and not getattr(constraint.parameter, "shared", False)
                    and all(g.rank() == 0 for g in entry.reduction_groups + entry.replica_groups)
                )
                if type(rule) is UnitNorm:
                    rule = replace(rule, _zero_events=zero_events if reports else None)
                else:
                    rule = replace(rule, stats=stats if reports else None)
                entry = replace(entry, constraint=replace(constraint, rule=rule))
            entries.append(entry)
        return cls(tuple(entries), _stats=stats, _unit_zero_events=zero_events)

    def consume_stats(self) -> torch.Tensor | None:
        """Return and clear this plan's embedding floor totals for the logging interval."""
        return self._stats.consume()

    def consume_zero_norm_skip_count(self) -> torch.Tensor | None:
        """Return and clear this plan's count of vectors skipped by UnitNorm for a zero norm."""
        return self._unit_zero_events.consume()

    @torch.no_grad()
    def apply_(self) -> None:
        """Compute each vector's full norm and scale the elements this rank owns."""
        for entry in self.entries:
            if not entry.square_sums.numel():
                continue  # Every reduction peer holds the same padding-only tile.
            sums = entry.square_sums.zero_()
            shard = entry.local_master_shard()
            if shard is not None:
                entry.mapping.add_square_sums(sums, shard)
            # A rank that owns none of the parameter still joins each reduction.
            for group in entry.reduction_groups:
                torch.distributed.all_reduce(sums, group=group)
            scales = entry.constraint.rule.multipliers(sums.sqrt())
            if shard is not None:
                entry.mapping.scale_(shard, scales)


@dataclass(frozen=True)
class _NormLayout:
    """A vector axis's local mapping and the TP/GTP placements it implements.

    A placement's role says how the ranks of its group share vectors: "reduction" (parts of
    each vector, so the group is reduced after the DP shard group), "replica" (copies) or
    "partition" (distinct vectors). Placements that are not listed are not implemented.
    """

    bind_mapping: Callable[[_LocalTile], _LocalNormMapping]
    placement_roles: dict[Placement, Literal["reduction", "replica", "partition"]]


_NORM_LAYOUT_BY_VECTOR_AXIS = {
    # Rows are whole on each TP and GTP rank: vocabulary-parallel and GTP shards own distinct
    # rows. Rows split by TP Shard(1) would add a TP reduction and are not implemented yet.
    "rows": _NormLayout(_RowNormMapping.bind, {Replicate(): "replica", Shard(0): "partition"}),
    # TP or GTP Shard(0) splits each column, so its group reduces after DP. Shard(1)
    # assigns distinct columns to each rank.
    "columns": _NormLayout(
        _ColumnNormMapping.bind,
        {Replicate(): "replica", Shard(0): "reduction", Shard(1): "partition"},
    ),
}


def _model_parallel_placements(parameter: torch.nn.Parameter, chunk, name: str) -> tuple:
    """Return (axis, placement, group) for the TP and GTP axes of a TP/GTP-local weight.

    The groups come from the DDP-wrapped chunk, or from the weight itself when GTP shards it. A
    chunk may omit a group whose axis has one rank.
    """
    tp, tp_group = Replicate(), getattr(chunk, "tp_group", None)
    if tp_group is None and chunk.config.tensor_model_parallel_size > 1:
        raise ValueError(f"Missing tp group of a tensor-parallel model chunk for {name}")
    if getattr(parameter, "tensor_model_parallel", False):
        partition_dim = getattr(parameter, "partition_dim", None)
        if partition_dim not in (0, 1):
            raise ValueError(f"A TP-sharded matrix must have partition_dim 0 or 1: {name}")
        if tp_group is not None and tp_group.size() > 1:
            tp = Shard(partition_dim)
    if getattr(parameter, "is_gtp_weight_remat", False):
        # Weight rematerialization shards dimension 0 of the TP-local weight.
        gtp_group = getattr(parameter, "group", None)
        if gtp_group is None:
            raise ValueError(f"Missing gtp_remat group of the GTP-sharded weight {name}")
        gtp = Shard(0)
    else:
        gtp, gtp_group = Replicate(), getattr(chunk, "gtp_remat_group", None)
        if gtp_group is None and chunk.config.gtp_weight_remat_size > 1:
            raise ValueError(f"Missing gtp_remat group of a GTP-parallel model chunk for {name}")
    return (("TP", tp, tp_group), ("GTP", gtp, gtp_group))


def _bind_param_norm_constraint(
    constraint: ParamNormConstraint,
    *,
    chunk,
    local_range: Callable[[torch.nn.Parameter], tuple[int, int]],
    data_parallel_group: torch.distributed.ProcessGroup,
) -> _ParamNormPlanEntry:
    """Build this rank's vector mapping and process groups for one norm constraint.

    ``local_range(parameter)`` gives the optimizer's flat slice of the TP/GTP-local weight.
    The vector axis selects how its unpadded elements map to norm slots. The DP group sums
    shard contributions first. A TP or GTP group joins the reduction only if its placement
    splits a vector across ranks.
    """
    parameter, name = constraint.parameter, constraint.name
    if (
        is_grouped_tensor(parameter)
        or parameter.ndim > 2
        or not getattr(parameter, "allreduce", True)
    ):
        raise NotImplementedError(
            f"Parameter norm layouts for grouped, N-D or expert weights are not implemented: {name}"
        )
    # finalize_model_grads can keep weights with these markers equal across pipeline stages and
    # virtual chunks. Setup does not compare the rules of such copies, and a marker does not say
    # whether copies exist, so marked weights are rejected at any pipeline size.
    if getattr(parameter, "pipeline_parallel", False) or getattr(
        parameter, "flextron_router_pp_sync", False
    ):
        raise NotImplementedError(
            "Parameter norm constraints on weights marked for pipeline-stage gradient sync "
            f"(pipeline_parallel or flextron_router_pp_sync) are not implemented: {name}"
        )
    if parameter.ndim < 2 or parameter.shape[1] == 0:
        raise ValueError(f"Parameter norm constraints need a 2-D weight with nonempty rows: {name}")
    if parameter.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError(f"Parameter norm constraints need an FP32, FP16 or BF16 weight: {name}")
    placements = _model_parallel_placements(parameter, chunk, name)
    layout = _NORM_LAYOUT_BY_VECTOR_AXIS.get(constraint.vector_axis)
    if layout is None or any(p not in layout.placement_roles for _, p, _ in placements):
        described = ", ".join(f"{axis} {placement!r}" for axis, placement, _ in placements)
        raise NotImplementedError(
            f"Parameter norm layout for {name} is not implemented: "
            f"vector_axis={constraint.vector_axis!r}, {described}"
        )
    # Apply in DP, TP, GTP order. Only axes that split a vector contribute to its norm.
    groups = {"reduction": [], "replica": [], "partition": []}
    if data_parallel_group.size() > 1:
        groups["reduction"].append(data_parallel_group)
    for _, placement, group in placements:
        if group is not None and group.size() > 1:
            groups[layout.placement_roles[placement]].append(group)

    num_rows, width = parameter.shape
    padding = tensor_parallel.gtp_local_pad_zero_count(parameter, 0, parameter.numel())
    pad_rows, remainder = divmod(padding, width)
    if remainder:
        raise RuntimeError(f"GTP padding of {name} must contain complete rows")
    start, end = local_range(parameter)
    if not 0 <= start <= end <= parameter.numel():
        raise ValueError(f"The optimizer's range [{start}, {end}) lies outside {name}")
    # A range of padding only keeps its start, where the FP32 master shard begins.
    valid_end = (num_rows - pad_rows) * width
    tile = _LocalTile(
        constraint, (num_rows, width), pad_rows, start, max(start, min(end, valid_end))
    )
    mapping = layout.bind_mapping(tile)
    return _ParamNormPlanEntry(
        constraint,
        mapping,
        torch.zeros(mapping.num_vectors, dtype=torch.float32, device=parameter.device),
        reduction_groups=tuple(groups["reduction"]),
        replica_groups=tuple(groups["replica"]),
        partition_groups=tuple(groups["partition"]),
    )


_ERROR_TYPES = (ValueError, TypeError, NotImplementedError, RuntimeError)


class ParamNormCheck:
    """One coordinated setup check per ``get_megatron_optimizer`` call.

    The first parameter-group exchange collects declarations across all caller chunks. Each
    optimizer binds its subset, and validation compares the same declarations across owners.
    The factory calls ``require_distributed_optimizer`` for parameter groups assigned to other
    optimizers and ``record_distributed_optimizer`` for each distributed optimizer it builds.
    All construction peers (``process_group``) enter the same collectives. ``_get_param_groups``
    exchanges whether any peer has a recipe, so peers without one still join, and raises errors
    recorded so far on every peer. Once all optimizers exist, ``validate`` raises the first
    recorded error or failed check on every peer:

    - each selected parameter has exactly one DistributedOptimizer owner;
    - for each optimizer and group, every expected peer reports the same ordered entries (an
      empty report is data), and no stub peer skips a reduction that an active peer schedules;
    - per embedding group, all trainable tied copies agree on selection and, if selected,
      on the vector axis, rule class and settings.

    Tied copies use the model's ``embd_group`` or the optimizer's ``pg_collection.embd``.
    When both identify a group, their member ranks must agree. An active tied group must lie
    inside the construction group, as must groups that reduce or replicate constrained vectors.
    Vocabulary partitions hold distinct rows and are compared within the construction group.
    """

    def __init__(
        self, model_chunks, config, pg_collection, process_group, *, param_norm_recipe=None
    ) -> None:
        self.model_chunks = model_chunks
        self._explicit = param_norm_recipe is not None
        self.recipe = param_norm_recipe if self._explicit else get_param_norm_recipe(config)
        self._constraints: list[ParamNormConstraint] | None = [] if self.recipe is None else None
        self.pg_collection = pg_collection
        self.process_group = process_group
        self.required = False
        self.error: tuple[type, str] | None = None
        self._cause: Exception | None = None
        self._optimizer_records = []
        if self._explicit and config.embedding_min_norm is not None:
            self.record_error(
                ValueError("param_norm_recipe and embedding_min_norm cannot both be set")
            )
        elif config.embedding_min_norm is not None:
            try:
                config.validate_embedding_min_norm()
            except Exception as error:
                self.record_error(error)
        elif self._explicit and config.optimizer_cuda_graph:
            self.record_error(
                ValueError("A parameter norm recipe does not support optimizer_cuda_graph")
            )

    def validate_mimo(self) -> None:
        """Agree on norm errors before ranks split into per-module optimizer groups."""
        size = dist.get_world_size(self.process_group) if dist.is_initialized() else 1
        reports = []
        if size > 1:
            # Every rank participates, even if it has no recipe or no trainable module.
            reports = [None] * size
            report = (dist.get_rank(), self._explicit, self.error)
            dist.all_gather_object(reports, report, group=self.process_group)

        if self._explicit or any(explicit for _, explicit, _ in reports):
            raise NotImplementedError("param_norm_recipe is not supported by the MIMO optimizer")
        if reports:
            _raise_first_error([(rank, error) for rank, _, error in reports], self._cause)
        elif self._cause is not None:
            raise self._cause

    def constraints_for(self, params: Iterable[torch.nn.Parameter]) -> list[ParamNormConstraint]:
        """Filter the cached declarations in their canonical order by parameter identity."""
        assert self._constraints is not None
        owned = set(params)
        return [c for c in self._constraints if c.parameter in owned]

    @staticmethod
    def _unsupported_owner_error(selected, owner) -> ValueError | None:
        if selected:
            return ValueError(
                "A parameter norm recipe requires the distributed optimizer, but "
                f"{selected[0].name} is optimized by {owner}"
            )
        return None

    @staticmethod
    def owner_error(config, model_chunks, param_groups, owner: str) -> ValueError | None:
        """Return a direct caller's local ownership error without using a process group."""
        recipe = get_param_norm_recipe(config)
        if recipe is None:
            return None
        params = [p for group in param_groups for p in group["params"]]
        selected = _collect_param_norm_constraints(model_chunks, recipe, params)
        return ParamNormCheck._unsupported_owner_error(selected, owner)

    def require_distributed_optimizer(self, param_groups, owner: str) -> None:
        """Record a selection assigned to an unsupported optimizer on this rank."""
        if self.recipe is None:
            return
        selected = self.constraints_for(p for group in param_groups for p in group["params"])
        if (error := self._unsupported_owner_error(selected, owner)) is not None:
            self.record_error(error)

    def record_error(self, error: Exception) -> None:
        """Keep the first local error for every peer to raise.

        Peers raise it as the first ``_ERROR_TYPES`` class in its MRO, or else as ValueError.
        """
        if self.error is None:
            kind = next((t for t in type(error).__mro__ if t in _ERROR_TYPES), ValueError)
            self.error, self._cause = (kind, str(error)), error

    def record_distributed_optimizer(self, plan, data_parallel_group, *, stub: bool) -> None:
        """Record the plan, DP group and stub status so peers can compare optimizers in order."""
        self._optimizer_records.append((plan, data_parallel_group, stub))

    def exchange_state(self) -> tuple:
        """Collect once across all caller chunks, before any optimizer binds a subset."""
        if self._constraints is None and self.error is None:
            try:
                self._constraints = _collect_param_norm_constraints(self.model_chunks, self.recipe)
            except Exception as error:
                self.record_error(error)
        return dist.get_rank(), self.recipe is not None, self._explicit, self.error

    def merge_exchange(self, states) -> None:
        """Agree to validate if any peer has a recipe, and raise errors recorded by now."""
        states = [state for state in states if state is not None]
        _raise_first_error([(rank, error) for rank, _, _, error in states], self._cause)
        if len({explicit for _, _, explicit, _ in states}) > 1:
            raise ValueError("param_norm_recipe must be supplied on all construction peers or none")
        self.required |= any(has_recipe for _, has_recipe, _, _ in states)

    def validate(self) -> None:
        """Raise the same error on every construction peer if any peer's setup is invalid."""
        if not self.required:
            return
        tables, tied, declarations = {}, None, []
        if self.error is None:
            try:
                self._check_owners(self._constraints)
                tables, tied = self._tables(), self._tied_report(self._constraints)
                if self._explicit:
                    declarations = [(c.name, c.validation_key()) for c in self._constraints]
            except Exception as error:  # Peers wait for this rank in the gather below.
                self.record_error(error)
        reports = [None] * dist.get_world_size(self.process_group)
        report = (dist.get_rank(), self.error, tables, tied, declarations)
        dist.all_gather_object(reports, report, group=self.process_group)
        _raise_first_error([(rank, error) for rank, error, *_ in reports], self._cause)
        domain = dist.get_process_group_ranks(self.process_group or dist.group.WORLD)
        _compare(reports, set(domain))
        if self._explicit and dist.get_rank(self.process_group) == 0:
            # Include stage-local names and singleton groups that have no peer-validation rows.
            selections = defaultdict(list)
            for rank, _, _, _, declarations in reports:
                selections[tuple(declarations)].append(rank)
            if any(selections):
                logger.info(
                    "Parameter norm recipe declarations by rank: %s",
                    [(ranks, declarations) for declarations, ranks in selections.items()],
                )
            else:
                logger.info(
                    "Parameter norm recipe selected no parameters in the construction group"
                )

    def _check_owners(self, constraints) -> None:
        owners = defaultdict(int)
        for plan, _, _ in self._optimizer_records:
            for entry in plan.entries if plan is not None else ():
                owners[entry.constraint.parameter] += 1
        for constraint in constraints:
            if owners[constraint.parameter] != 1:
                raise ValueError(
                    f"{constraint.name} has a norm constraint, so exactly one "
                    f"DistributedOptimizer must own it; found {owners[constraint.parameter]}"
                )

    def _tables(self) -> dict:
        """Map (kind, optimizer index, group) to members, stub status and scheduled rows."""
        tables = {}
        full_dp = self.pg_collection.dp_cp or self.pg_collection.dp

        def rows(kind, optimizer_index, group, stub=False):
            key = (kind, optimizer_index, group.group_name)
            if key not in tables:
                tables[key] = (tuple(dist.get_process_group_ranks(group)), stub, [])
            return tables[key][2]

        for optimizer_index, (plan, dp_group, stub) in enumerate(self._optimizer_records):
            if dp_group.size() > 1:
                rows("reduction", optimizer_index, dp_group, stub)  # Report even when empty.
            for entry in plan.entries if plan is not None else ():
                name, rule = entry.constraint.name, entry.constraint.validation_key()
                # Equal buffer sizes can describe different partitions of the same matrix.
                partition = tuple(group.rank() for group in entry.partition_groups)
                for index, group in enumerate(entry.reduction_groups):
                    rows("reduction", optimizer_index, group).append(
                        (name, rule, index, entry.square_sums.numel(), partition)
                    )
                for kind, groups in (
                    ("replica", entry.replica_groups),
                    ("partition", entry.partition_groups),
                ):
                    for group in groups:
                        rows(kind, optimizer_index, group).append((name, rule))
                # Ranks of other distributed-optimizer instances hold copies of this shard.
                if full_dp is not None and full_dp.size() > dp_group.size():
                    rows("replica", optimizer_index, full_dp).append((name, rule))
        return tables

    def _tied_report(self, constraints):
        """Return the embedding group and one constraint key per trainable tied copy, or None.

        Setup cannot match this rank's copies to copies on other ranks, so every trainable tied
        copy here needs the same axis and rule, or the recipe must skip them all. Frozen copies
        such as a distillation teacher's are left out. A selected copy needs a known embedding
        group.
        """
        constrained = {c.parameter: c for c in constraints}
        copies = {}  # Each trainable tied copy, named as recipe declarations are named.
        for index, chunk in enumerate(self.model_chunks):
            prefix = f"chunk{index}." if len(self.model_chunks) > 1 else ""
            for name, param in chunk.named_parameters():
                if param.requires_grad and getattr(param, "shared_embedding", False):
                    copies.setdefault(param, prefix + name)
        if not copies:
            return None
        rules = [constrained[p].validation_key() if p in constrained else None for p in copies]
        if any(rule != rules[0] for rule in rules):
            listed = "; ".join(
                f"{name}: {'unselected' if rule is None else rule}"
                for name, rule in zip(copies.values(), rules)
            )
            raise ValueError(
                "Trainable tied copies on one rank must share the same axis and rule or all be "
                "unselected, because setup cannot match them to copies on other ranks; "
                f"here they do not ({listed})"
            )
        model_groups = _model_embedding_groups(self.model_chunks, copies)
        embd = self.pg_collection.embd
        groups = set(model_groups.values())
        if embd is not None:
            groups.add(embd)
        else:
            for param in copies:
                if param in constrained and param not in model_groups:
                    name = constrained[param].name
                    raise ValueError(
                        f"Cannot find the embedding group of the tied copy {name}. "
                        "Pass get_megatron_optimizer a pg_collection with embd"
                    )
            copies = model_groups
        # Tied rules are compared on the construction group. Only the endpoint ranks matter.
        memberships = {tuple(sorted(dist.get_process_group_ranks(group))) for group in groups}
        if len(memberships) > 1:
            raise ValueError(
                f"Tied embedding groups disagree on member ranks: {sorted(memberships)}"
            )
        if not memberships:
            return None
        # One entry per copy in the group, so peers also compare how many copies they train.
        return memberships.pop(), [rules[0]] * len(copies)


def _model_embedding_groups(model_chunks, copies):
    """Return the innermost model embedding group known for each trainable tied copy."""
    groups = {}
    for chunk in model_chunks:
        for module in chunk.modules():  # Outer modules come first, so the innermost holder wins.
            group = getattr(module, "embd_group", None)
            if group is not None:
                groups.update((param, group) for param in module.parameters() if param in copies)
    return groups


def _raise_first_error(errors, cause: Exception | None) -> None:
    """Raise the first recorded error, chained to the original exception on its own rank."""
    for rank, error in errors:
        if error is not None:
            kind, message = error
            original = cause if rank == dist.get_rank() else None
            raise kind(f"Parameter norm setup failed on rank {rank}: {message}") from original


def _compare(reports, domain: set[int]) -> None:
    """Raise if a group misses a peer, differs, or leaves the domain with an entry or rule.

    A tied copy without a rule reports None, which must match its peers but may leave the domain.
    """
    by_key = defaultdict(list)
    for rank, _, tables, tied, _ in reports:
        for key, value in tables.items():
            by_key[key].append((rank, value))
        if tied is not None:
            members, rules = tied
            by_key[("tied", -1, members)].append((rank, (members, False, rules)))
    for key in sorted(by_key, key=repr):
        kind, optimizer_index, _ = key
        participants = by_key[key]
        expected = set(participants[0][1][0])
        group = f"{kind} group {sorted(expected)}"
        if optimizer_index >= 0:
            group += f" of DistributedOptimizer {optimizer_index}"
        if kind == "partition":
            expected &= domain
        elif not expected <= domain:
            if all(row is None for _, (_, _, rows) in participants for row in rows):
                continue  # No peer here schedules work on this group or ties a rule through it.
            raise ValueError(
                f"Parameter norm {group} extends outside the optimizer construction group "
                f"{sorted(domain)}; pass a param_group_process_group that contains it"
            )
        reported = {rank for rank, _ in participants}
        if reported != expected:
            raise ValueError(
                f"Parameter norm plans differ in {group}: ranks {sorted(expected - reported)} "
                f"did not report the plan that ranks {sorted(reported)} reported"
            )
        stubs = [rank for rank, (_, stub, _) in participants if stub]
        active = [(rank, rows) for rank, (_, stub, rows) in participants if not stub]
        if stubs and any(rows for _, rows in active):
            raise ValueError(
                f"Parameter norm {group}: the stub optimizer on rank {stubs[0]} would skip "
                "reductions that its peers schedule"
            )
        for rank, rows in active[1:]:
            if rows != active[0][1]:
                raise ValueError(
                    f"Parameter norm plans differ in {group}: rank {active[0][0]} has "
                    f"{active[0][1]}, rank {rank} has {rows}"
                )
