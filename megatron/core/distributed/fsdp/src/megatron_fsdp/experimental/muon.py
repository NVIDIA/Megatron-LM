# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Muon with sharded momentum and owner-compute updates for MFSDP v2."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from functools import cached_property
from typing import Any, cast

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

try:
    import emerging_optimizers  # pylint: disable=unused-import
except ImportError as error:
    # CI's import checker recognizes "UnavailableError" as a missing optional dependency.
    raise ImportError(
        "UnavailableError: FsdpMuon requires Emerging-Optimizers. "
        "Install it with `pip install 'megatron-fsdp[emerging-optimizers]'`."
    ) from error

from emerging_optimizers import utils as eo_utils
from emerging_optimizers.orthogonalized_optimizers import muon_utils
from emerging_optimizers.orthogonalized_optimizers.muon import Muon, get_muon_scale_factor

from .dbuffer import DBuffer
from .gather_scatter import build_gather_ops, build_scatter_ops
from .owner_planning import assign_owner_work
from .parameter_group import FsdpParameterGroup, get_containing_parameter_group
from .range import intersect_ranges

# Avoid SYRK launch overhead for small Gram products when the backend is enabled.
# This crossover is a performance heuristic; all smaller shapes retain the GEMM path.
_SYRK_MIN_DIM = 3072


@dataclass(frozen=True)
class _FsdpGroupAssignment:
    """An FSDP group and its cached optimizer-group and owner-rank assignments."""

    fsdp_group: FsdpParameterGroup
    tensor_to_optimizer_group_index: dict[int, int]
    tensor_to_owner_rank: dict[int, int]

    @cached_property
    def shard_world_size(self) -> int:
        """Number of ranks sharing this FSDP group's parameter buffer."""
        buffer = self.fsdp_group.main_weight
        return len(buffer.layout.get_sorted_rank_ranges(buffer.mesh, buffer.placements))

    @cached_property
    def requires_communication(self) -> bool:
        """Whether any of the optimized tensors has shards on several ranks."""
        buffer = self.fsdp_group.main_weight
        layout = buffer.layout
        rank_ranges = layout.get_sorted_rank_ranges(buffer.mesh, buffer.placements)
        return any(
            sum(
                intersect_ranges(layout.get_tensor_range(i), rank_range).numel > 0
                for rank_range in rank_ranges.values()
            )
            > 1
            for i in self.tensor_to_optimizer_group_index
        )


def _schedule(pipelines: list["_GroupPipeline"]) -> None:
    """Reorder the groups in place: spread those that need no communication over the others.

    The last of them goes at the end. Their Newton-Schulz hides the transfers in flight, which the
    other groups' own may be too short for.
    """
    free = [p for p in pipelines if not p.assignment.requires_communication]
    comm = [p for p in pipelines if p.assignment.requires_communication]
    position = {p: (k + 1) / len(free) for k, p in enumerate(free)}
    position |= {p: (i + 0.5) / len(comm) for i, p in enumerate(comm)}
    pipelines.sort(key=lambda p: (position[p], p.assignment.requires_communication))


def _build_comm_batches(
    pipelines: list["_GroupPipeline"], max_batch_size: int
) -> list[list["_GroupPipeline"]]:
    """Group communicating pipelines of matching shard size into batched P2P chunks.

    Posting one group per ``batch_isend_irecv`` can serialize transfers to each owner.
    Group up to ``max_batch_size`` consecutive groups of the same shard world size,
    so their P2P ops can run together.
    """
    if max_batch_size <= 1:
        _schedule(pipelines)
        return [[p] for p in pipelines]

    free = [[p] for p in pipelines if not p.assignment.requires_communication]
    comm_by_size: dict[int, list[_GroupPipeline]] = {}
    for p in pipelines:
        if p.assignment.requires_communication:
            comm_by_size.setdefault(p.assignment.shard_world_size, []).append(p)

    comm_batches: list[list[_GroupPipeline]] = []
    for size in sorted(comm_by_size):
        group_list = comm_by_size[size]
        for start in range(0, len(group_list), max_batch_size):
            comm_batches.append(group_list[start : start + max_batch_size])

    if not free:
        return comm_batches
    if not comm_batches:
        return free

    tagged: list[tuple[float, bool, list[_GroupPipeline]]] = []
    for k, batch in enumerate(free):
        tagged.append(((k + 1) / len(free), False, batch))
    for i, batch in enumerate(comm_batches):
        tagged.append(((i + 0.5) / len(comm_batches), True, batch))
    tagged.sort(key=lambda item: (item[0], item[1]))
    return [batch for _, _, batch in tagged]


class _PipelineStage(Enum):
    """Host-side progress; a posted stage may still be executing on the GPU."""

    IDLE = auto()
    GATHER_POSTED = auto()
    ORTHO_POSTED = auto()
    SCATTER_POSTED = auto()


class _GroupPipeline:
    """Own one assignment's transfers and scratch storage across optimizer steps.

    The scheduler selects stages; this object enqueues their dependencies and releases
    their inputs. Optimizer configuration and math remain on FsdpMuon, passed explicitly
    to the stages that need them. No optimizer reference or callback is retained.
    Gradient availability stays fixed while an optimizer step is in flight.
    """

    assignment: _FsdpGroupAssignment
    _stage: _PipelineStage
    # Gather input: sharded momentum, released by wait_for_gather().
    _momentum_inputs: DBuffer | None
    # Gather output -> orthogonalize input: full matrices on their owners, consumed by ortho.
    _full_inputs: dict[int, torch.Tensor]
    # Gather output -> wait_for_gather(): completion handles.
    _gather_works: list[dist.Work]
    # Orthogonalize output -> scatter input; also supplies owner-local shards in apply_updates().
    _full_updates: dict[int, torch.Tensor]
    # Scatter output -> apply_updates input: received shards of remotely owned matrices.
    _local_updates: DBuffer | None
    # Scatter output -> wait_for_scatter(): completion handles.
    _scatter_works: list[dist.Work]

    def __init__(self, assignment: _FsdpGroupAssignment) -> None:
        self.assignment = assignment
        self._stage = _PipelineStage.IDLE
        self._momentum_inputs = None
        self._full_inputs = {}
        self._gather_works = []
        self._full_updates = {}
        self._local_updates = None
        self._scatter_works = []

    @property
    def has_grad(self) -> bool:
        """Whether this assignment participates in the current optimizer step."""
        group = self.assignment.fsdp_group
        return any(
            group.fsdp_parameters[i].sharded.grad is not None
            for i in self.assignment.tensor_to_optimizer_group_index
        )

    def _active_owners(self) -> dict[int, int]:
        """Derive owners from the assignment and this step's gradient availability."""
        group = self.assignment.fsdp_group
        return {
            i: self.assignment.tensor_to_owner_rank[i]
            for i in self.assignment.tensor_to_optimizer_group_index
            if group.fsdp_parameters[i].sharded.grad is not None
        }

    def prepare_gather(self, optimizer: "FsdpMuon") -> list[dist.P2POp]:
        """Build sharded momentum and return P2P gather ops without launching them."""
        assert self._stage is _PipelineStage.IDLE
        group = self.assignment.fsdp_group
        owners = self._active_owners()
        assert owners
        active = {i: self.assignment.tensor_to_optimizer_group_index[i] for i in owners}
        self._momentum_inputs = optimizer._compute_momentum_inputs(group, active)
        buffer = group.main_weight
        owned = [i for i, owner in owners.items() if owner == group.mesh.get_rank()]
        ops: list[dist.P2POp] = []
        if self.assignment.requires_communication:
            self._full_inputs = {
                i: torch.empty(
                    buffer.layout.tensor_shapes[i], dtype=buffer.dtype, device=buffer.device
                )
                for i in owned
            }
            ops = build_gather_ops(self._momentum_inputs, self._full_inputs, tensor_to_owner=owners)
        else:
            self._full_inputs = {i: self._momentum_inputs.get_tensor_view(i) for i in owned}
        self._gather_works = []
        self._stage = _PipelineStage.GATHER_POSTED
        return ops

    def gather(self, optimizer: "FsdpMuon") -> None:
        """Build sharded momentum from gradients; gather it into owners' full inputs.

        A group without communication has nothing to gather: the owner of a tensor is the only
        rank holding it, so its momentum input already is the full tensor.
        """
        ops = self.prepare_gather(optimizer)
        if ops:
            self._gather_works = dist.batch_isend_irecv(ops)

    def wait_for_gather(self) -> None:
        """Make the caller's stream wait for gather, then release its source buffer."""
        assert self._stage is _PipelineStage.GATHER_POSTED
        for work in self._gather_works:
            work.wait()
        self._gather_works.clear()
        self._momentum_inputs = None

    def orthogonalize(self, optimizer: "FsdpMuon") -> None:
        """Consume gathered full inputs and produce orthogonalized full updates."""
        self.wait_for_gather()
        self._full_updates = optimizer._orthogonalize_updates(self.assignment, self._full_inputs)
        self._stage = _PipelineStage.ORTHO_POSTED

    def prepare_scatter(self, optimizer: "FsdpMuon") -> list[dist.P2POp]:
        """Allocate local update shards and return P2P scatter ops without launching them."""
        assert self._stage is _PipelineStage.ORTHO_POSTED
        ops: list[dist.P2POp] = []
        if self.assignment.requires_communication:
            buffer = self.assignment.fsdp_group.main_weight
            self._local_updates = DBuffer(
                buffer.mesh,
                buffer.placements,
                buffer.layout,
                optimizer._update_dtype(self.assignment),
                buffer.device,
            )
            ops = build_scatter_ops(
                self._full_updates, self._local_updates, tensor_to_owner=self._active_owners()
            )
        self._scatter_works = []
        self._stage = _PipelineStage.SCATTER_POSTED
        return ops

    def scatter(self, optimizer: "FsdpMuon") -> None:
        """Scatter full updates into local update shards; retain owner-local sources.

        A group without communication has nothing to scatter: its owners hold all its updates.
        """
        ops = self.prepare_scatter(optimizer)
        if ops:
            self._scatter_works = dist.batch_isend_irecv(ops)

    def wait_for_scatter(self) -> None:
        """Make the caller's stream wait until received update shards are ready."""
        assert self._stage is _PipelineStage.SCATTER_POSTED
        for work in self._scatter_works:
            work.wait()
        self._scatter_works.clear()

    def apply_updates(self, optimizer: "FsdpMuon") -> None:
        """Apply received shards and owner-local full updates, then release both."""
        self.wait_for_scatter()
        optimizer._apply_local_updates(self.assignment, self._full_updates, self._local_updates)
        self._full_updates.clear()
        self._local_updates = None
        self._stage = _PipelineStage.IDLE


# Design choice: integrating Emerging Optimizers (EO) into FsdpMuon.
#
# 1. Inherit from EO's Muon (chosen).
#    Reuse its constructor, configuration, orthogonalize(), and update hooks.
#    Keep state, parameter groups, and checkpointing on one optimizer instance.
# 2. Contain an EO Muon instance (composition).
#    The main problem is state ownership across two optimizer instances. One must
#    own the sharded momentum and parameter groups; updates and checkpoint
#    save/load must all use that same state, even when loading replaces it.
# 3. Call EO kernels from a standalone torch.optim.Optimizer.
#    Use Newton-Schulz and scaling functions directly, but maintain Muon's
#    configuration, defaults, and validation in FsdpMuon.
#
# We use inheritance for now. Composition (2) makes optimizer state ownership
# unclear, while direct kernel calls (3) duplicate EO optimizer code.
# Revisit this decision as the inheritance tax grows, such as when EO changes
# require more overrides or workarounds in FsdpMuon.
# See https://media.pragprog.com/titles/tpp20/inheritance-tax.pdf.
class FsdpMuon(Muon):
    """Muon for 2-D parameters with sharded optimizer buffers.

    Momentum remains sharded. Owner assignments balance orthogonalization across a
    fixed set of buffers and are computed during initialization. Each step gathers,
    orthogonalizes, and scatters each buffer. Transfers are asynchronous: the gathers of the next
    ``num_groups_in_flight`` buffers are posted before the current one is orthogonalized, and a
    buffer's updates are applied after ``num_groups_in_flight`` later buffers have been scattered,
    so each scatter overlaps their Newton-Schulz. Buffers whose tensors all sit on one rank need
    no communication; they are spread over the pipeline, the last one at the end, where their
    Newton-Schulz hides the transfers in flight.
    Full matrices exist only on their assigned owners.
    The FSDP groups may use different meshes; owners are planned jointly across all ranks, so
    every rank must construct FsdpMuon.
    Parameters and optimizer groups must have the same order on every DP rank, and
    ranks must agree on which parameters have gradients. Parameter membership and
    optimizer-group order must remain fixed after construction.

    This optimizer updates only the main weights. Wrap it with ``fully_shard_optimizer``, using
    ``precision_aware=True`` because it casts gradients itself, or with an MCore
    ``FullyShardedOptimizer`` to refresh the FSDP model weights after each step.
    Momentum is initialized lazily as DTensors in the standard optimizer state.

    Limitations:
        - Non-2D parameters are skipped. Use a separate optimizer for them and for
          matrices you exclude from Muon, such as embeddings and output projections.
        - Tensor parallelism is unsupported.

    Args:
        *args: Positional arguments passed unchanged to EO's ``Muon``.
        num_groups_in_flight: Number of buffers whose gathers are posted ahead of the one being
            orthogonalized, and whose scatters are posted before a buffer's updates are applied.
            Each buffer in flight adds its momentum inputs, full tensors, and received updates to
            the peak memory. Zero gives the non-overlapped order.
        **kwargs: Keyword arguments passed unchanged to EO's ``Muon``.
    """

    _fsdp_group_assignments: list[_FsdpGroupAssignment]

    def __init__(self, *args: Any, num_groups_in_flight: int = 8, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if num_groups_in_flight < 0:
            raise ValueError(
                f"num_groups_in_flight must be non-negative, got {num_groups_in_flight}."
            )
        self.num_groups_in_flight = num_groups_in_flight

        # Preserve discovery order: communication must be posted identically on every rank.
        fsdp_groups: dict[FsdpParameterGroup, None] = {}
        param_to_optimizer_group_index: dict[torch.nn.Parameter, int] = {}
        for group_index, group in enumerate(self.param_groups):
            for param in group["params"]:
                # Callers may include biases and other non-matrices for another optimizer.
                if param.ndim != 2:
                    continue
                fsdp_group: FsdpParameterGroup | None = get_containing_parameter_group(param)
                if fsdp_group is None:
                    raise ValueError("FsdpMuon requires parameters sharded by MFSDP v2.")
                fsdp_groups[fsdp_group] = None
                param_to_optimizer_group_index[param] = group_index
        self._fsdp_group_assignments = []
        for fsdp_group, tensor_to_owner_rank in zip(
            fsdp_groups, assign_owner_work(group.main_weight for group in fsdp_groups), strict=True
        ):
            self._fsdp_group_assignments.append(
                _FsdpGroupAssignment(
                    fsdp_group=fsdp_group,
                    tensor_to_optimizer_group_index={
                        i: param_to_optimizer_group_index[fp.sharded]
                        for i, fp in enumerate(fsdp_group.fsdp_parameters)
                        if fp.sharded in param_to_optimizer_group_index
                    },
                    tensor_to_owner_rank=tensor_to_owner_rank,
                )
            )
        self._validate_parameter_groups()
        self._group_pipelines = [
            _GroupPipeline(assignment) for assignment in self._fsdp_group_assignments
        ]
        self._warmed_orthogonalization_keys: set[tuple[Any, ...]] = set()

    def _validate_parameter_groups(self) -> None:
        """Validate optimizer parameters and the FSDP buffers that contain them."""
        for assignment in self._fsdp_group_assignments:
            fsdp_group: FsdpParameterGroup = assignment.fsdp_group
            for buffer in (fsdp_group.main_weight, fsdp_group.main_grad):
                if not isinstance(buffer, DBuffer):
                    raise ValueError("FsdpMuon requires non-quantized main weights and gradients.")

    def _gather_batch(self, batch: list[_GroupPipeline]) -> None:
        ops: list[dist.P2POp] = []
        for pipeline in batch:
            ops.extend(pipeline.prepare_gather(self))
        if ops:
            batch[0]._gather_works = dist.batch_isend_irecv(ops)

    def _orthogonalize_batch(self, batch: list[_GroupPipeline]) -> None:
        for pipeline in batch:
            pipeline.wait_for_gather()
        for pipeline in batch:
            pipeline._full_updates = self._orthogonalize_updates(
                pipeline.assignment, pipeline._full_inputs
            )
            pipeline._stage = _PipelineStage.ORTHO_POSTED

    def _scatter_batch(self, batch: list[_GroupPipeline]) -> None:
        ops: list[dist.P2POp] = []
        for pipeline in batch:
            ops.extend(pipeline.prepare_scatter(self))
        if ops:
            batch[0]._scatter_works = dist.batch_isend_irecv(ops)

    def _has_default_weight_update_hooks(self) -> bool:
        """Whether pre/post weight update hooks are the inherited no-ops."""
        return (
            getattr(self.pre_weight_update_fn_inplace, "__func__", None)
            is Muon.pre_weight_update_fn_inplace
            and getattr(self.post_weight_update_fn_inplace, "__func__", None)
            is Muon.post_weight_update_fn_inplace
        )

    def _apply_batch(self, batch: list[_GroupPipeline]) -> None:
        if (
            not self._has_default_weight_update_hooks()
            or len({pipeline.assignment.fsdp_group.main_weight.device for pipeline in batch}) > 1
        ):
            for pipeline in batch:
                pipeline.apply_updates(self)
            return
        for pipeline in batch:
            pipeline.wait_for_scatter()
        self._apply_local_updates_batched(batch)
        for pipeline in batch:
            pipeline._full_updates.clear()
            pipeline._local_updates = None
            pipeline._stage = _PipelineStage.IDLE

    def _apply_local_updates_batched(self, batch: list[_GroupPipeline]) -> None:
        """Apply a batch of FSDP group updates with foreach operations."""
        # Collect (weight, update, scale_factor, lr) for unscaled BF16 -> FP32 updates
        # into one fused foreach pass; fall back per tensor for any other dtype/mode.
        unscaled_weights: list[torch.Tensor] = []
        unscaled_raw: list[torch.Tensor] = []
        unscaled_scales: list[float] = []
        unscaled_lrs: list[float] = []
        total_numel = 0
        device: torch.device | None = None

        for pipeline in batch:
            assignment = pipeline.assignment
            fsdp_group = assignment.fsdp_group
            buffer: DBuffer = fsdp_group.main_weight
            unscaled = self._update_dtype(assignment) == torch.bfloat16
            full_updates = pipeline._full_updates
            local_updates = pipeline._local_updates
            for i, group_index in assignment.tensor_to_optimizer_group_index.items():
                param: DTensor = cast(DTensor, fsdp_group.fsdp_parameters[i].sharded)
                if param.grad is None:
                    continue
                weight: torch.Tensor = param.to_local()
                if weight.numel() == 0:
                    continue
                if i in full_updates:
                    offset: int = max(buffer.offset - buffer.layout.get_tensor_range(i).start, 0)
                    update: torch.Tensor = (
                        full_updates[i].view(-1).narrow(0, offset, weight.numel())
                    )
                elif local_updates is not None:
                    update = local_updates.get_tensor_view(i)
                else:
                    continue
                lr = float(self.param_groups[group_index]["lr"])
                if unscaled and weight.dtype == torch.float32:
                    rows, cols = buffer.layout.tensor_shapes[i][-2:]
                    scale_factor = float(get_muon_scale_factor(rows, cols, mode=self._scale_mode))
                    unscaled_weights.append(weight)
                    unscaled_raw.append(update.reshape(weight.shape))
                    unscaled_scales.append(scale_factor)
                    unscaled_lrs.append(lr)
                    total_numel += weight.numel()
                    device = weight.device
                else:
                    if unscaled:
                        rows, cols = buffer.layout.tensor_shapes[i][-2:]
                        scale_factor = get_muon_scale_factor(rows, cols, mode=self._scale_mode)
                        update = update.float() * scale_factor * self._extra_scale_factor
                    update = update.reshape(weight.shape).to(weight.dtype)
                    weight.add_(update, alpha=-lr)

        if not unscaled_weights:
            return

        # Single contiguous FP32 scratch allocation + fused foreach cast, scale, and add_.
        # Preserve float(bf16) * scale_factor * extra_scale_factor, followed by
        # weight.add_(scaled, alpha=-lr).
        scratch = torch.empty(total_numel, dtype=torch.float32, device=device)
        views_fp32: list[torch.Tensor] = []
        cursor = 0
        for weight in unscaled_weights:
            n = weight.numel()
            views_fp32.append(scratch.narrow(0, cursor, n).view(weight.shape))
            cursor += n

        torch._foreach_copy_(views_fp32, unscaled_raw)
        torch._foreach_mul_(views_fp32, unscaled_scales)
        if self._extra_scale_factor != 1.0:
            torch._foreach_mul_(views_fp32, float(self._extra_scale_factor))

        by_lr: dict[float, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for weight, view, lr in zip(unscaled_weights, views_fp32, unscaled_lrs, strict=True):
            entry = by_lr.get(lr)
            if entry is None:
                by_lr[lr] = ([weight], [view])
            else:
                entry[0].append(weight)
                entry[1].append(view)
        for lr, (ws, us) in by_lr.items():
            torch._foreach_add_(ws, us, alpha=-lr)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> None:
        """Update the sharded main weights."""
        if closure is not None:
            raise ValueError("closure is not supported")

        pipelines = [pipeline for pipeline in self._group_pipelines if pipeline.has_grad]
        self._warm_up_orthogonalization(pipelines)
        if self.num_groups_in_flight == 0:
            batch_size = 1
            in_flight_batches = 0
        else:
            batch_size = min(4, self.num_groups_in_flight)
            in_flight_batches = max(1, self.num_groups_in_flight // batch_size)
        batches = _build_comm_batches(pipelines, max_batch_size=batch_size)

        # n = in_flight_batches; N: Newton-Schulz, G: batched gather, S: batched scatter, A: apply.
        #
        #   G(batches[:n]) | for each batch i: G(i + n), N(i), S(i), A(i - n)
        #
        # Every rank builds the same batches and posts transfers in the same order.
        for batch in batches[:in_flight_batches]:
            self._gather_batch(batch)
        for i, batch in enumerate(batches):
            if i + in_flight_batches < len(batches):
                self._gather_batch(batches[i + in_flight_batches])
            self._orthogonalize_batch(batch)
            self._scatter_batch(batch)
            if i >= in_flight_batches:
                self._apply_batch(batches[i - in_flight_batches])
        for batch in batches[max(0, len(batches) - in_flight_batches) :]:
            self._apply_batch(batch)

    def _warm_up_orthogonalization(self, pipelines: list[_GroupPipeline]) -> None:
        """Run each owned orthogonalization shape once before any optimizer P2P is posted.

        Triton autotuning (used by the SYRK Newton-Schulz kernels) synchronizes the device on
        the first call for each shape. Inside the pipelined step that synchronization waits on
        gathers posted for later batches, whose peers may be blocked in their own first-call
        tuning before posting the matching sends. Owners differ per rank, so tuning first on
        random inputs, outside the pipeline, keeps every rank's P2P posting order unblocked.
        """
        if (
            not getattr(self, "_use_syrk", False)
            or getattr(self.orthogonalize, "__func__", None) is not Muon.orthogonalize
        ):
            return
        generators: dict[torch.device, torch.Generator] = {}
        for pipeline in pipelines:
            assignment = pipeline.assignment
            fsdp_group = assignment.fsdp_group
            buffer: DBuffer = fsdp_group.main_weight
            rank = fsdp_group.mesh.get_rank()
            unscaled = self._update_dtype(assignment) == torch.bfloat16
            for i, group_index in assignment.tensor_to_optimizer_group_index.items():
                if (
                    assignment.tensor_to_owner_rank.get(i) != rank
                    or fsdp_group.fsdp_parameters[i].sharded.grad is None
                ):
                    continue
                shape = tuple(buffer.layout.tensor_shapes[i])
                key = (
                    buffer.device,
                    buffer.dtype,
                    shape,
                    unscaled,
                    group_index,
                    self.fp32_matmul_prec,
                )
                if key in self._warmed_orthogonalization_keys:
                    continue
                generator = generators.get(buffer.device)
                if generator is None:
                    # A private generator leaves the training RNG streams untouched.
                    generator = torch.Generator(device=buffer.device).manual_seed(0)
                    generators[buffer.device] = generator
                sample = torch.randn(
                    shape, dtype=buffer.dtype, device=buffer.device, generator=generator
                )
                self._orthogonalize_updates(assignment, {i: sample})
                self._warmed_orthogonalization_keys.add(key)

    def _compute_momentum_inputs(
        self, fsdp_group: FsdpParameterGroup, tensor_to_optimizer_group_index: dict[int, int]
    ) -> DBuffer:
        """Apply local weight decay, update momentum, and build inputs for orthogonalization."""
        buffer: DBuffer = fsdp_group.main_weight
        momentum_inputs: DBuffer = DBuffer(
            buffer.mesh, buffer.placements, buffer.layout, buffer.dtype, buffer.device
        )
        # Batch tensors by optimizer group to reduce GPU kernel-launch overhead.
        tensor_indices_by_optimizer_group: dict[int, list[int]] = {}
        for i, group_index in tensor_to_optimizer_group_index.items():
            tensor_indices_by_optimizer_group.setdefault(group_index, []).append(i)
        for group_index, indices in tensor_indices_by_optimizer_group.items():
            group: dict[str, Any] = self.param_groups[group_index]
            weights: list[torch.Tensor] = []
            momenta: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            local_inputs: list[torch.Tensor] = []
            for i in indices:
                param: DTensor = cast(DTensor, fsdp_group.fsdp_parameters[i].sharded)
                assert isinstance(param.grad, DTensor)
                state: dict[str, Any] = self.state[param]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(param)
                momentum: torch.Tensor = state["momentum_buffer"].to_local()
                momenta.append(momentum)
                grads.append(param.grad.to_local().to(momentum.dtype))
                weights.append(param.to_local())
                local_inputs.append(momentum_inputs.get_tensor_view(i))
            # Match EO's decay before momentum without calling its private helper.
            weight_decay: float = group["weight_decay"]
            if weight_decay != 0:
                lr: float = group["lr"]
                match self.weight_decay_method:
                    case "decoupled":
                        torch._foreach_add_(weights, weights, alpha=-(weight_decay * lr))
                    case "independent":
                        torch._foreach_add_(weights, weights, alpha=-weight_decay)
                    case "l2":
                        torch._foreach_add_(grads, weights, alpha=weight_decay)
                    case "palm":
                        torch._foreach_add_(weights, weights, alpha=-(weight_decay * lr * lr))
                    case _:
                        raise ValueError(f"Invalid weight decay method: {self.weight_decay_method}")
            # EO's OrthogonalizedOptimizer.step implements momentum inline, without a helper.
            torch._foreach_lerp_(momenta, grads, 1 - group["momentum"])
            if self.nesterov:
                # lerp(grad, momentum, momentum coefficient), written in place.
                torch._foreach_copy_(local_inputs, grads)
                torch._foreach_lerp_(local_inputs, momenta, group["momentum"])
            else:
                torch._foreach_copy_(local_inputs, momenta)
        return momentum_inputs

    def _update_dtype(self, assignment: _FsdpGroupAssignment) -> torch.dtype:
        """Dtype in which this group's orthogonalized updates travel and wait to be applied.

        With ``fp32_matmul_prec="medium"``, EO's Newton-Schulz iterates in BF16 and returns BF16
        values in FP32; EO's Muon then multiplies them by its shape scale and extra scale. Every
        value before that scaling is exact in BF16, so the updates are scattered in BF16, which
        halves the transfer, and scaled where they are applied, with the same FP32 operations
        in the same order: the applied updates are unchanged bit for bit. Other precisions, a
        custom ``orthogonalize`` and split fused (QKV) parameters keep FP32 updates scaled by
        the owner. Every rank derives the same answer from the configuration.
        """
        fsdp_group = assignment.fsdp_group
        if (
            self.fp32_matmul_prec != "medium"
            or getattr(self.orthogonalize, "__func__", None) is not Muon.orthogonalize
            or not all(
                hasattr(self, name)
                for name in (
                    "_num_ns_steps",
                    "_coefficient_type",
                    "_scale_mode",
                    "_extra_scale_factor",
                    "_use_syrk",
                )
            )
        ):
            return torch.float32
        for i, group_index in assignment.tensor_to_optimizer_group_index.items():
            if getattr(fsdp_group.fsdp_parameters[i].sharded, "is_qkv", False) or (
                self.param_groups[group_index].get("is_qkv", False)
            ):
                return torch.float32
        return torch.bfloat16

    def _orthogonalize_updates(
        self, assignment: _FsdpGroupAssignment, full_inputs: dict[int, torch.Tensor]
    ) -> dict[int, torch.Tensor]:
        """Consume this rank's gathered inputs and produce its full updates."""
        fsdp_group = assignment.fsdp_group
        full_updates = {}
        unscaled = self._update_dtype(assignment) == torch.bfloat16
        with eo_utils.fp32_matmul_precision(self.fp32_matmul_prec):
            for i in tuple(full_inputs):
                update = full_inputs.pop(i)
                param: torch.nn.Parameter = fsdp_group.fsdp_parameters[i].sharded
                if unscaled:
                    # EO's Muon orthogonalization without its final scaling, which
                    # _apply_local_updates() applies (see _update_dtype).
                    # Only dispatch to Triton SYRK when the smaller matrix side is large
                    # enough to beat cuBLAS GEMM; smaller dense projections stay on cuBLAS.
                    use_syrk = self._use_syrk and (
                        update.ndim < 2 or min(update.shape[-2], update.shape[-1]) >= _SYRK_MIN_DIM
                    )
                    orthogonalized = muon_utils.newton_schulz(
                        update.float(),
                        steps=self._num_ns_steps,
                        coefficient_type=self._coefficient_type,
                        use_syrk=use_syrk,
                    )
                    full_updates[i] = orthogonalized.to(torch.bfloat16).contiguous()
                    continue
                group: dict[str, Any] = self.param_groups[
                    assignment.tensor_to_optimizer_group_index[i]
                ]
                kwargs: dict[str, Any] = {k: v for k, v in group.items() if k != "params"}
                full_updates[i] = self.orthogonalize(param, update.float(), **kwargs).contiguous()
        return full_updates

    def _apply_local_updates(
        self,
        assignment: _FsdpGroupAssignment,
        full_updates: dict[int, torch.Tensor],
        local_updates: DBuffer | None,
    ) -> None:
        """Apply owned result slices and received updates to local parameter shards."""
        fsdp_group = assignment.fsdp_group
        buffer: DBuffer = fsdp_group.main_weight
        for i, group_index in assignment.tensor_to_optimizer_group_index.items():
            param: DTensor = cast(DTensor, fsdp_group.fsdp_parameters[i].sharded)
            if param.grad is None:
                continue
            weight: torch.Tensor = param.to_local()
            if i in full_updates:
                # Scatter writes only remote-owned shards; owners keep their full result.
                offset: int = max(buffer.offset - buffer.layout.get_tensor_range(i).start, 0)
                update: torch.Tensor = (
                    full_updates[i].view(-1).narrow(0, offset, weight.numel()).view_as(weight)
                )
            elif local_updates is not None:
                update = local_updates.get_tensor_view(i)
            else:
                # In a group without communication, only the owner holds the tensor.
                continue
            if self._update_dtype(assignment) == torch.bfloat16:
                rows, cols = buffer.layout.tensor_shapes[i][-2:]
                scale = get_muon_scale_factor(rows, cols, mode=self._scale_mode)
                update = update.float() * scale * self._extra_scale_factor
            update = update.to(weight.dtype)
            # These hooks are inherited from EO's OrthogonalizedOptimizer, via Muon.
            self.pre_weight_update_fn_inplace(weight, update)
            weight.add_(update, alpha=-self.param_groups[group_index]["lr"])
            self.post_weight_update_fn_inplace(weight)
