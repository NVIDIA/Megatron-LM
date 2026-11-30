# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bind parameter norm constraints to an optimizer's local shards and apply them after steps."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch.distributed.tensor import Placement, Replicate, Shard

from .. import tensor_parallel
from ..fp8_utils import is_grouped_tensor
from .param_norm_constraints import ParamNormConstraint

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


@dataclass(frozen=True, eq=False)
class _ParamNormPlanEntry:
    """A constraint bound to this rank's mapping, its reusable FP32 sums and its groups.

    ``reduction_groups`` hold parts of the same vectors and are reduced in order, starting
    with the optimizer's DP shard group. ``replica_groups`` hold copies of these vectors and
    ``partition_groups`` hold the parameter's other vectors. Setup compares peers in all of
    them; metrics come from rank 0 of the reduction and replica groups.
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
    """Apply one optimizer's constraints, in parameter-name order, after each successful step."""

    entries: tuple[_ParamNormPlanEntry, ...]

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
    "rows": _NormLayout(_RowNormMapping.bind, {Replicate(): "replica", Shard(0): "partition"})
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
        tp = Shard(partition_dim)
    if getattr(parameter, "is_gtp_weight_remat", False):
        # Weight rematerialization shards dimension 0 of the TP-local weight.
        gtp, gtp_group = Shard(0), getattr(parameter, "group", None)
        if gtp_group is None:
            raise ValueError(f"Missing gtp_remat group of the GTP-sharded weight {name}")
    else:
        gtp, gtp_group = Replicate(), getattr(chunk, "gtp_remat_group", None)
        if gtp_group is None and chunk.config.gtp_weight_remat_size > 1:
            raise ValueError(f"Missing gtp_remat group of a GTP-parallel model chunk for {name}")
    return (("TP", tp, tp_group), ("GTP", gtp, gtp_group))


def bind_param_norm_constraint(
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
    # ParamNormPlan.apply_() reduces over DP first, then any TP or GTP group assigned the
    # "reduction" role below. For complete rows, TP and GTP are replicas or partitions,
    # so only DP combines the row sums.
    groups = {"reduction": [data_parallel_group], "replica": [], "partition": []}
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
