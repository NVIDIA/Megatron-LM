# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Distributed tensor buffers for Megatron-FSDP."""

import dataclasses
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.distributed import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor.placement_types import Placement

from . import layout_builder
from .layout import GlobalLayout, Shape, non_leading_numel
from .mesh_utils import barrier_channel
from .placement import BlockAtomic, ShardLayout, TensorAtomic
from .range import Range, intersect_ranges
from .uneven_all_gather import symmetric_all_gather
from .uneven_reduce_scatter import symmetric_reduce_scatter

if TYPE_CHECKING:
    from .quantized_dbuffer import QuantizedDBuffer


@dataclasses.dataclass(frozen=True)
class _OwnedRange:
    numel: int
    tensor_relative_offset: int
    buffer_relative_offset: int


def _validate_placements(placements: Sequence[Placement]) -> None:
    """Validate DBuffer placements form a supported contiguous local layout."""
    seen_shard = False
    for placement in placements:
        if not isinstance(placement, (Replicate, Partial, Shard)):
            raise TypeError(f"Unsupported DBuffer placement: {placement!r}.")

        if isinstance(placement, TensorAtomic) and len(placements) > 1:
            raise NotImplementedError(
                f"TensorAtomic requires a 1-D device mesh, got ndim={len(placements)}."
            )

        if isinstance(placement, Shard):
            if placement.dim != 0:
                raise NotImplementedError(
                    f"DBuffer supports only dim-0 Shard placements, got {placement!r}."
                )
            seen_shard = True
        elif seen_shard:
            raise ValueError(
                "Shard placements must be a suffix of the placement list so each "
                "local buffer is a contiguous global-buffer range."
            )


def _get_reduce_op(partial_placement: Partial) -> dist.ReduceOp.RedOpType:
    """Convert a DTensor Partial reduction name to a torch.distributed op."""
    reduce_ops = {"sum": dist.ReduceOp.SUM, "avg": dist.ReduceOp.AVG}
    return reduce_ops[partial_placement.reduce_op]


def _validate_layout(layout: GlobalLayout, placements: Iterable[Placement]) -> None:
    """Check layout coordinates satisfy each requested shard placement."""
    for placement in placements:
        if isinstance(placement, TensorAtomic):
            layout.validate_for_tensor_atomic()
        elif isinstance(placement, Shard):
            block_size = placement.block_size if isinstance(placement, BlockAtomic) else 1
            layout.validate_for_row_atomic(block_size=block_size)


class _UnevenAllGatherPlan:
    """Reuse the row views of an equal-width staging buffer across uneven gathers.

    Release the temporary storage after each collective. Only the views and
    storage descriptors live as long as the destination buffer.
    """

    def __init__(self, chunks: list[torch.Tensor], storage: tuple) -> None:
        self.storage = storage
        self.width = max(chunk.numel() for chunk in chunks)
        reference = chunks[0]
        self.send = reference.new_empty(self.width)
        self.staging = reference.new_empty(self.width * len(chunks))
        rows = self.staging.view(len(chunks), self.width)
        pairs = [
            (chunk, rows[peer, : chunk.numel()])
            for peer, chunk in enumerate(chunks)
            if chunk.numel()
        ]
        self.destinations = [chunk for chunk, _ in pairs]
        self.sources = [row for _, row in pairs]
        self._release()

    def _release(self) -> None:
        for tensor in (self.send, self.staging):
            tensor.untyped_storage().resize_(0)

    def prepare(self, local_buffer: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Allocate staging buffers and pack ``local_buffer`` for an equal-size all-gather."""
        if self.width == 0:
            return None
        for tensor in (self.send, self.staging):
            tensor.untyped_storage().resize_(tensor.numel() * tensor.element_size())
        self.send[: local_buffer.numel()].copy_(local_buffer)
        return self.staging, self.send

    def finish(self) -> None:
        """Unpack gathered staging chunks into destinations and release temporary storage."""
        if self.width == 0:
            return
        torch._foreach_copy_(self.destinations, self.sources)
        # Like dropping temporaries: the caching allocator keeps the memory until the
        # collective that recorded these buffers on its stream completes.
        self._release()


class DBuffer:
    """A distributed buffer holding a group of logical tensors.

    DBuffer is analogous to DTensor, but manages a group of logical tensors in
    one local storage tensor. It stores enough metadata to return per-tensor
    views, redistribute the buffer across mesh axes, and materialize per-tensor
    DTensors for optimizer state or distributed checkpointing.
    """

    # DBuffer owns only the data-parallel sub-mesh. Higher-level callers, such as
    # FsdpParameterGroup, should extend returned DTensors with tensor-parallel mesh axes
    # because TP sharding metadata lives on nn.Parameter in MCore/TransformerEngine.
    mesh: DeviceMesh
    placements: tuple[Placement, ...]
    layout: GlobalLayout
    offset: int
    local_buffer: torch.Tensor

    def __init__(
        self,
        mesh: DeviceMesh,
        placements: Iterable[Placement],
        layout: GlobalLayout,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        """Create a DBuffer and allocate its local buffer.

        Args:
            mesh: Device mesh whose dimensions correspond to ``placements``.
            placements: Per-mesh-axis DBuffer placements.
            layout: Global shapes, offsets, and allocation size for this buffer.
            dtype: Dtype for the local buffer.
            device: Device for the local buffer.
        """
        placements = tuple(placements)
        if len(placements) != mesh.ndim:
            raise ValueError(
                f"Expected {mesh.ndim} placements for device mesh, got {len(placements)}."
            )
        _validate_placements(placements)
        _validate_layout(layout, placements)
        self.mesh = mesh
        self.placements = placements

        self.layout = layout
        local_range = self.layout.get_local_range(self.mesh, self.placements)
        self.offset = local_range.start
        self.local_buffer = torch.empty(local_range.numel, dtype=dtype, device=device)

    @classmethod
    def empty(
        cls,
        mesh: DeviceMesh,
        placements: Iterable[Placement],
        tensor_shapes: Iterable[Shape],
        dtype: torch.dtype,
        device: torch.device | str,
        *,
        block_size: int = 1,
        shard_layout: ShardLayout = ShardLayout.PADDED,
    ) -> "DBuffer":
        """Build a RowAtomic or BlockAtomic layout and allocate its local buffer.

        For TensorAtomic, use ``layout_builder.build_for_tensor_atomic`` and pass
        the resulting layout to the DBuffer constructor.

        Args:
            mesh: Device mesh whose dimensions correspond to ``placements``.
            placements: Per-mesh-axis DBuffer placements.
            tensor_shapes: Logical shapes that the DBuffer manages.
            dtype: Dtype for the local buffer.
            device: Device for the local buffer.
            block_size: Number of consecutive rows kept together on one rank.
            shard_layout: ``ShardLayout.PADDED`` pads to equal segments;
                ``ShardLayout.UNPADDED`` packs without padding into
                generally unequal segments.
        """
        layout = layout_builder.build_row_atomic_layout(
            tensor_shapes, dp_size=mesh.size(), block_size=block_size, shard_layout=shard_layout
        )
        return cls(mesh, placements, layout, dtype, device)

    @property
    def dtype(self) -> torch.dtype:
        """Dtype of the local buffer."""
        return self.local_buffer.dtype

    @property
    def device(self) -> torch.device:
        """Device of the local buffer."""
        return self.local_buffer.device

    @property
    def is_symmetric_memory(self) -> bool:
        """Whether the local buffer is allocated from symmetric memory."""
        return hasattr(symm_mem, "is_symm_mem_tensor") and symm_mem.is_symm_mem_tensor(
            self.local_buffer
        )

    @property
    def is_allocated(self) -> bool:
        """Whether the local buffer has backing storage.

        ``release_storage()`` clears this and ``reallocate_storage()`` restores it.
        Empty local buffers are always allocated.
        """
        return self.local_buffer.numel() == 0 or self.local_buffer.untyped_storage().nbytes() > 0

    def reallocate_storage(self) -> None:
        """Restore the local buffer's backing storage to its logical size."""
        # The allocator may hand back a different address than release_storage() freed.
        # Tensors sharing this Storage read its pointer on each access, so views into the
        # buffer -- including ones autograd saved -- follow it to the new allocation.
        self._resize_storage(self.local_buffer.numel())

    def release_storage(self) -> None:
        """Release local buffer storage without replacing the Storage object."""
        # Autograd may save views that share this Storage object. Resizing the
        # existing Storage releases the allocation while preserving those aliases
        # for a later reallocate_storage().
        self._resize_storage(0)

    def rendezvous(self, mesh_axis: int) -> None:
        """Rendezvous this local buffer for symmetric-memory collectives."""
        group = self.mesh.get_group(mesh_axis)
        symm_mem.rendezvous(self.local_buffer, group=group.group_name)

    def _resize_storage(self, numel: int) -> None:
        self.local_buffer.untyped_storage().resize_(numel * self.local_buffer.element_size())

    def _peer_chunks(
        self, buffer: "DBuffer", placements: Iterable[Placement], mesh_axis: int
    ) -> list[torch.Tensor]:
        """Slice ``buffer`` into each peer's range under ``placements`` along ``mesh_axis``.

        Peers are the ranks of this rank's ``mesh_axis`` process group, in group-rank order.
        """
        placements = tuple(placements)
        ranges = [
            self.layout.get_rank_range(self.mesh, placements, peer)
            for peer in dist.get_process_group_ranks(self.mesh.get_group(mesh_axis))
        ]
        local_buffer = buffer.local_buffer
        start = buffer.offset
        end = start + local_buffer.numel()

        def _is_ranges_contiguous(parts: list[Range]) -> bool:
            """Whether ``parts``, in order, cover ``[start, end)`` back to back."""
            offset = start
            for part in parts:
                if part.start != offset:
                    return False
                offset += part.numel
            return offset == end

        # Peer ranges tile the buffer in process-group order, so one split replaces per-peer
        # narrow calls. Behavior-preserving; see https://github.com/NVIDIA/Megatron-LM/pull/10146.
        if _is_ranges_contiguous(ranges):
            return list(local_buffer.split([part.numel for part in ranges]))
        return [local_buffer.narrow(0, part.start - start, part.numel) for part in ranges]

    def _get_owned_range(self, tensor_index: int) -> _OwnedRange | None:
        """Return this buffer's owned range for logical tensor ``tensor_index``."""
        tensor_range = self.layout.get_tensor_range(tensor_index)
        owned_range = intersect_ranges(tensor_range, Range(self.offset, self.local_buffer.numel()))
        if owned_range.numel == 0:
            return None

        return _OwnedRange(
            numel=owned_range.numel,
            tensor_relative_offset=owned_range.start - tensor_range.start,
            buffer_relative_offset=owned_range.start - self.offset,
        )

    @classmethod
    def from_local(
        cls,
        local_buffer: torch.Tensor,
        mesh: DeviceMesh,
        placements: Iterable[Placement],
        layout: GlobalLayout,
    ) -> "DBuffer":
        """Create a DBuffer from an existing local buffer.

        Args:
            local_buffer: Contiguous local tensor storage for this rank. DBuffer
                uses it directly in collectives such as all-gather and
                reduce-scatter, which are efficient with contiguous tensors.
            mesh: Device mesh whose dimensions correspond to ``placements``.
            placements: Per-mesh-axis DBuffer placements.
            layout: Existing global layout for the logical tensors in this buffer.

        Returns:
            A DBuffer that reuses ``local_buffer`` without allocating storage.
        """
        placements = tuple(placements)
        if len(placements) != mesh.ndim:
            raise ValueError(
                f"Expected {mesh.ndim} placements for device mesh, got {len(placements)}."
            )
        _validate_placements(placements)
        _validate_layout(layout, placements)

        if local_buffer.dim() != 1:
            raise ValueError("local_buffer must be a flat 1D tensor.")
        if not local_buffer.is_contiguous():
            raise ValueError("local_buffer must be contiguous for collective operations.")

        local_range = layout.get_local_range(mesh, placements)
        if local_buffer.numel() != local_range.numel:
            raise ValueError(
                f"Expected local_buffer with {local_range.numel} elements, got "
                f"{local_buffer.numel()}."
            )

        buffer = cls.__new__(cls)
        buffer.mesh = mesh
        buffer.placements = placements
        buffer.layout = layout
        buffer.offset = local_range.start
        buffer.local_buffer = local_buffer
        return buffer

    def can_redistribute_locally(self, placements: Iterable[Placement]) -> bool:
        """Whether a local view preserves the values required by the target placements.

        Singleton axes need no communication. On larger axes, only unchanged
        placements and Replicate-to-Shard transitions preserve values through a view.
        """
        return all(
            old == new or self.mesh.size(axis) == 1 or (old.is_replicate() and new.is_shard())
            for axis, (old, new) in enumerate(zip(self.placements, placements, strict=True))
        )

    def view(self, placements: Iterable[Placement]) -> "DBuffer":
        """View a contained local range with the requested ``placements``.

        This only slices and relabels storage; it performs no communication.
        When changing Partial placements, callers must populate the view with
        values appropriate to its new placements before reading it.
        """
        placements = tuple(placements)
        if len(placements) != self.mesh.ndim:
            raise ValueError(
                f"Expected {self.mesh.ndim} placements for device mesh, got {len(placements)}."
            )

        _validate_placements(placements)
        if self.placements == placements:
            return self
        local_range = self.layout.get_local_range(self.mesh, placements)
        local_offset = local_range.start - self.offset
        if local_offset < 0 or local_offset + local_range.numel > self.local_buffer.numel():
            raise ValueError("DBuffer.view() requires a range contained in its local buffer.")
        return DBuffer.from_local(
            self.local_buffer.narrow(0, local_offset, local_range.numel),
            self.mesh,
            placements,
            self.layout,
        )

    def is_alias_of(self, other: "DBuffer | QuantizedDBuffer") -> bool:
        """Whether local buffers share storage; different representations never alias."""
        return (
            isinstance(other, DBuffer)
            and self.local_buffer.untyped_storage() is other.local_buffer.untyped_storage()
        )

    @classmethod
    def distribute_tensors(
        cls,
        tensors: Iterable[torch.Tensor],
        mesh: DeviceMesh,
        placements: Iterable[Placement],
        *,
        layout: GlobalLayout | None = None,
    ) -> "DBuffer":
        """Distribute full local tensors into a DBuffer.

        Args:
            tensors: Full tensors available on this rank. Meta tensors contribute
                shape and dtype metadata but no values.
            mesh: Device mesh whose dimensions correspond to ``placements``.
            placements: Per-mesh-axis DBuffer placements.
            layout: Prebuilt layout matching the input tensor shapes and order. If
                omitted, build a RowAtomic layout. Use the functions in ``layout_builder``
                to supply a TensorAtomic or BlockAtomic layout.

        Returns:
            A DBuffer whose real local storage matches ``placements``. Ranges
            corresponding to meta tensors are left uninitialized.
        """
        tensors = tuple(tensors)
        if not tensors:
            raise ValueError("DBuffer.distribute_tensors() requires at least one tensor.")

        dtype = tensors[0].dtype
        for tensor in tensors:
            if tensor.dtype != dtype:
                raise ValueError("All tensors in a DBuffer must have the same dtype.")

        tensor_shapes = tuple(tensor.shape for tensor in tensors)
        if layout is None:
            layout = layout_builder.build_for_row_atomic(tensor_shapes, dp_size=mesh.size())
        elif layout.tensor_shapes != tensor_shapes:
            raise ValueError("Layout tensor shapes must match the input tensors in order.")
        buffer = cls(
            mesh=mesh, placements=placements, layout=layout, dtype=dtype, device=mesh.device_type
        )
        for index, tensor in enumerate(tensors):
            buffer.copy_from(index, tensor)
        return buffer

    def copy_from(self, index: int, tensor: torch.Tensor) -> None:
        """Copy a full logical tensor's local owned range into this buffer.

        Meta tensors leave their owned range unspecified. Padding and layout gaps
        are not observable through ``get_tensor_view()`` and remain unspecified.
        """
        owned_range = self._get_owned_range(index)
        if owned_range is None or tensor.is_meta:
            return
        tensor = tensor.detach().contiguous()
        source_slice = tensor.view(-1).narrow(
            0, owned_range.tensor_relative_offset, owned_range.numel
        )
        self.local_buffer.narrow(0, owned_range.buffer_relative_offset, owned_range.numel).copy_(
            source_slice
        )

    def _create_or_validate_out(
        self,
        out: "DBuffer | None",
        *,
        placements: Iterable[Placement] | None = None,
        dtype: torch.dtype | None = None,
    ) -> "DBuffer":
        if placements is None:
            placements = self.placements
        else:
            placements = tuple(placements)
        if dtype is None:
            dtype = self.dtype
        if out is None:
            return DBuffer(
                mesh=self.mesh,
                placements=placements,
                layout=self.layout,
                dtype=dtype,
                device=self.device,
            )

        if out.mesh != self.mesh:
            raise ValueError(f"Expected out mesh {self.mesh!r}, got {out.mesh!r}.")
        if out.placements != placements:
            raise ValueError(f"Expected out placements {placements!r}, got {out.placements!r}.")
        if out.layout != self.layout:
            raise ValueError(f"Expected out layout {self.layout!r}, got {out.layout!r}.")
        if out.dtype != dtype:
            raise ValueError(f"Expected out dtype {dtype}, got {out.dtype}.")
        if out.device != self.device:
            raise ValueError(f"Expected out device {self.device}, got {out.device}.")
        return out

    def cast(self, dtype: torch.dtype, *, out: "DBuffer | None" = None) -> "DBuffer":
        """Return this buffer with the same layout and placements in ``dtype``."""
        if self.dtype == dtype and out is None:
            return self

        destination = self._create_or_validate_out(out, dtype=dtype)
        destination.local_buffer.copy_(self.local_buffer)
        return destination

    def redistribute(
        self, new_placements: Iterable[Placement], *, out: "DBuffer | None" = None
    ) -> "DBuffer":
        """Redistribute with multi-axis gathers/views or a single-axis reduction.

        Only Shard-to-Replicate gathers and Replicate-to-Shard views may change
        multiple axes. Reductions and other transitions must change one axis.
        Without ``out``, sharding returns a view and unchanged placements return
        ``self``. Other transitions allocate the destination as needed.
        """
        new_placements = tuple(new_placements)
        changed_axes = [
            axis
            for axis, (old, new) in enumerate(zip(self.placements, new_placements))
            if old != new
        ]
        # all() is True for an empty changed_axes, so unchanged placements also
        # use this path. view() then returns self, avoiding allocation/copying
        # when out is omitted; an explicit out still receives a copy.
        if all(
            self.placements[axis].is_replicate() and new_placements[axis].is_shard()
            for axis in changed_axes
        ):
            view = self.view(new_placements)
            if out is None:
                return view
            out = self._create_or_validate_out(out, placements=new_placements)
            out.local_buffer.copy_(view.local_buffer)
            return out
        out = self._create_or_validate_out(out, placements=new_placements)
        if all(
            self.placements[axis].is_shard() and new_placements[axis].is_replicate()
            for axis in changed_axes
        ):
            return self.allgather(changed_axes, out=out)
        if len(changed_axes) != 1:
            raise NotImplementedError(
                "Only all-gather and sharding views support multiple changed placement axes."
            )

        changed_axis = changed_axes[0]
        old, new = self.placements[changed_axis], new_placements[changed_axis]
        if isinstance(old, Partial) and isinstance(new, Replicate):
            return self.allreduce(changed_axis, out=out)
        if isinstance(old, Partial) and isinstance(new, Shard):
            return self.reduce_scatter(changed_axis, new, out=out)
        if isinstance(old, Replicate) and isinstance(new, Partial):
            # Relabeling replicas preserves AVG, but SUM would multiply the value.
            if new.reduce_op != "avg":
                raise NotImplementedError(
                    "Replicate -> Partial redistribute supports AVG only, got "
                    f"{new.reduce_op!r}."
                )
            out.local_buffer.copy_(self.local_buffer)
            return out
        raise NotImplementedError(
            f"Unsupported DBuffer placement transition on axis {changed_axis}: {old!r} -> {new!r}."
        )

    def _gather_plan(
        self,
        view: "DBuffer",
        placements: tuple[Placement, ...],
        axis: int,
        *,
        bounded: bool = False,
    ) -> _UnevenAllGatherPlan | list[torch.Tensor]:
        """Cache one plan per output axis. Return peer views for a list fallback."""
        target = view.local_buffer
        storage = (
            target.untyped_storage(),
            target.storage_offset(),
            target.numel(),
            placements,
            bounded,
        )
        plans = self.__dict__.setdefault("_gather_plans", {})
        plan = plans.get(axis)
        if plan is None or plan.storage != storage:
            chunks = self._peer_chunks(view, placements, axis)
            if bounded:
                width = max(chunk.numel() for chunk in chunks)
                # Keep the list path when even the temporary buffer would be large.
                if not width or width * len(chunks) * target.element_size() > 8 * 1024**2:
                    return chunks
            plan = plans[axis] = _UnevenAllGatherPlan(chunks, storage)
        return plan

    def allgather(
        self, mesh_axis: int | Iterable[int], *, out: "DBuffer | None" = None
    ) -> "DBuffer":
        """Gather one or more sharded axes into Replicate placements.

        Gather outer-to-inner, writing each intermediate into a view of the final
        output. This reuses existing mesh groups without allocating scratch storage.
        """
        axes = (mesh_axis,) if isinstance(mesh_axis, int) else tuple(sorted(mesh_axis))
        assert axes, "allgather() requires at least one mesh axis."
        if len(set(axes)) != len(axes):
            raise ValueError(f"All-gather axes must be distinct, got {axes}.")
        placements = list(self.placements)
        for axis in axes:
            if not isinstance(placements[axis], Shard):
                raise ValueError(f"allgather() requires a Shard placement on axis {axis}.")
            placements[axis] = Replicate()
        out = self._create_or_validate_out(out, placements=placements)
        inp: DBuffer = self
        placements = list(self.placements)
        # DBuffer requires sharded axes to form a suffix (see _validate_placements).
        # GlobalLayout.get_local_range() partitions the global buffer from the last
        # mesh axis to the first. For a (2, 2) (outer, inner) mesh with both axes
        # sharded, this assigns:
        #             inner 0   inner 1
        #   outer 0    [0, 1]    [4, 5]
        #   outer 1    [2, 3]    [6, 7]
        # Gather in the opposite order, outer before inner, so each intermediate
        # remains a contiguous global range: [0, 1, 2, 3] and [4, 5, 6, 7].
        # The inner gather then concatenates them in order. Inner first would give
        # [0, 1, 4, 5] and [2, 3, 6, 7], requiring rearrangement afterward.

        # A single all-gather over a flattened mesh may be faster. For now, reuse
        # existing axis groups for simplicity until we have a clear owner for
        # the combined process group's lifetime and cleanup. Revisit this as a
        # potential performance optimization.
        for axis in axes:
            input_placements = tuple(placements)
            placements[axis] = Replicate()
            view = out.view(placements)
            group = self.mesh.get_group(axis)
            if self.layout.has_equal_shard_sizes:
                # Symmetric-memory registration is scoped to the collective's process
                # group, so rendezvous both buffers on the all-gather's mesh axis.
                if out.is_symmetric_memory:
                    out.rendezvous(axis)
                if inp.is_symmetric_memory:
                    inp.rendezvous(axis)
                dist.all_gather_into_tensor(
                    output_tensor=view.local_buffer, input_tensor=inp.local_buffer, group=group
                )
            elif out.is_symmetric_memory:
                symmetric_all_gather(
                    inp.local_buffer,
                    out.local_buffer,
                    inp.offset - out.offset,
                    group,
                    barrier_channel(self.mesh, axis),
                )
            else:
                plan = out._gather_plan(view, input_placements, axis, bounded=True)
                if isinstance(plan, list):
                    dist.all_gather(plan, inp.local_buffer, group=group)
                else:
                    prepared = plan.prepare(inp.local_buffer)
                    assert prepared is not None
                    received, send = prepared
                    send[inp.local_buffer.numel() :].zero_()
                    dist.all_gather_into_tensor(received, send, group=group)
                    plan.finish()
            inp = view
        return out

    def allreduce(self, mesh_axis: int, *, out: "DBuffer | None" = None) -> "DBuffer":
        """All-reduce a Partial axis into Replicate placement."""
        axis = mesh_axis
        partial_placement = self.placements[axis]
        if not isinstance(partial_placement, Partial):
            raise ValueError(f"allreduce() requires Partial placement on axis {mesh_axis!r}.")

        placements = list(self.placements)
        placements[axis] = Replicate()
        out = self._create_or_validate_out(out, placements=placements)
        out.local_buffer.copy_(self.local_buffer)
        dist.all_reduce(
            out.local_buffer, op=_get_reduce_op(partial_placement), group=self.mesh.get_group(axis)
        )
        return out

    def reduce_scatter(
        self, mesh_axis: int, new_placement: Placement, *, out: "DBuffer | None" = None
    ) -> "DBuffer":
        """Reduce-scatter a Partial axis into ``new_placement``."""
        axis = mesh_axis
        if not isinstance(new_placement, Shard):
            raise NotImplementedError("DBuffer currently supports reduce_scatter() to Shard only.")
        partial_placement = self.placements[axis]
        if not isinstance(partial_placement, Partial):
            raise ValueError(f"reduce_scatter() requires Partial placement on axis {mesh_axis!r}.")

        placements = list(self.placements)
        placements[axis] = new_placement
        _validate_placements(placements)
        out = self._create_or_validate_out(out, placements=placements)
        group = self.mesh.get_group(axis)
        symmetric = self.is_symmetric_memory
        reduce_op = _get_reduce_op(partial_placement)
        # Symmetric-memory reduce-scatters sum: NCCL selects its symmetric kernel
        # for SUM, and the uneven transport only sums. Run AVG as SUM and scale
        # the result afterwards.
        scale_after = symmetric and reduce_op == dist.ReduceOp.AVG
        if scale_after:
            reduce_op = dist.ReduceOp.SUM

        if self.layout.has_equal_shard_sizes:
            if symmetric:
                self.rendezvous(axis)
            dist.reduce_scatter_tensor(
                output=out.local_buffer, input=self.local_buffer, op=reduce_op, group=group
            )
        else:
            if symmetric:
                symmetric_reduce_scatter(
                    self.local_buffer,
                    out.local_buffer,
                    out.offset - self.offset,
                    group,
                    barrier_channel(self.mesh, axis),
                )
            else:
                chunks = self._peer_chunks(self, placements, axis)
                dist.reduce_scatter(out.local_buffer, chunks, op=reduce_op, group=group)

        if scale_after:
            out.local_buffer.div_(self.mesh.size(axis))
        return out

    def get_tensor_view(self, index: int) -> torch.Tensor:
        """Return this rank's local view for logical tensor ``index``.

        RowAtomic placements shard dim 0, so the returned view preserves all
        non-leading dimensions and only changes the leading dimension.
        """
        shape = self.layout.tensor_shapes[index]
        rows = self.get_owned_rows(index)
        if rows.numel == 0:
            empty_shape = torch.Size((0, *shape[1:]))
            return torch.empty(empty_shape, dtype=self.dtype, device=self.device)

        row_size = non_leading_numel(shape)
        buffer_offset = (
            self.layout.get_tensor_range(index).start + rows.start * row_size - self.offset
        )
        local_shape = torch.Size((rows.numel, *shape[1:]))
        return self.local_buffer.narrow(0, buffer_offset, rows.numel * row_size).view(local_shape)

    def get_owned_rows(self, index: int) -> Range:
        """Return the dim-0 rows of logical tensor ``index`` that this rank holds.

        Every placement a DBuffer accepts is at least row-atomic, so a rank holds whole,
        contiguous dim-0 rows of each tensor.
        Returns ``Range(0, 0)`` when this rank holds none of the tensor.
        """
        owned_range = self._get_owned_range(index)
        if owned_range is None:
            return Range(0, 0)
        row_size = non_leading_numel(self.layout.tensor_shapes[index])
        if owned_range.tensor_relative_offset % row_size != 0 or owned_range.numel % row_size != 0:
            raise RuntimeError(
                f"Local tensor shard for tensor {index} does not preserve dim-0 boundaries."
            )
        return Range(owned_range.tensor_relative_offset // row_size, owned_range.numel // row_size)

    def get_dtensor(self, index: int) -> DTensor:
        """Return logical tensor ``index`` as a DTensor."""
        local_tensor = self.get_tensor_view(index)
        tensor_shape = self.layout.tensor_shapes[index]
        # Keep internal storage details (e.g. RowAtomic and BlockAtomic) out of DTensor placements.
        dtensor_placements = tuple(
            Shard(placement.dim) if isinstance(placement, Shard) else placement
            for placement in self.placements
        )
        return DTensor.from_local(
            local_tensor=local_tensor,
            device_mesh=self.mesh,
            placements=dtensor_placements,
            run_check=False,
            shape=tensor_shape,
            stride=local_tensor.stride(),
        )
