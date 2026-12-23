# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Placement-specific transport behind the shared GTP gather/reduce-scatter lifecycle."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch

try:
    from transformer_engine.pytorch.distributed import (
        _NVFP4AllGatherAsyncHandle,
        gather_along_first_dim,
        reduce_scatter_along_first_dim,
    )
    from transformer_engine.pytorch.tensor import NVFP4TensorStorage
except (ImportError, ModuleNotFoundError):
    from unittest.mock import MagicMock

    _NVFP4AllGatherAsyncHandle = MagicMock()
    gather_along_first_dim = MagicMock()
    reduce_scatter_along_first_dim = MagicMock()
    NVFP4TensorStorage = MagicMock()

from megatron.core.tensor_parallel.gtp_whole_matrix import (
    gather_whole_matrices,
    initialize_whole_matrix_storage,
    reduce_whole_matrices,
)
from megatron.core.utils import get_pg_rank, get_pg_size


@dataclass
class GTPCollectiveResult:
    """Placement-agnostic result of a GTP all-gather or reduce-scatter collective.

    Attributes:
        outputs: Materialized weight tensors (all-gather) or reduced gradient shards
            (reduce-scatter), index-aligned with the input weights.
        handle: Optional completion handle for deferred work (e.g., FP32-accumulating
            reduce-scatter). ``None`` means the collective and any unpacking are already
            enqueued on the issuing CUDA stream (not that GPU execution has finished);
            otherwise ``handle.wait()`` must order all remaining work onto the waiting stream.
        scratch_buffers: Optional temporary workspace buffers (e.g., all-to-all receive
            buffers from the wgrad pool for FP32-accumulating reduce-scatter) held alive
            until collective completion and
            retired by the GTP scheduler once the completion event is recorded.
    """

    outputs: list
    handle: object = None
    scratch_buffers: list[torch.Tensor] = field(default_factory=list)


@dataclass(frozen=True)
class GTPPlacement(ABC):
    """Transport, geometry, and storage contract for a GTP parameter placement."""

    name: str = ""
    shards_param_dim0: bool = True
    has_local_shard: bool = True
    uses_direct_symm_ag: bool = True
    uses_per_weight_symm_wgrad: bool = True

    def unsharded_shape_padded(self, param) -> tuple[int, ...]:
        """Full unsharded shape including any GTP padding rows."""
        out_shape = list(param.size())
        out_shape[0] = out_shape[0] * param.group.size()
        return tuple(out_shape)

    def apply_checkpoint_offsets(
        self,
        param,
        new_offsets: list,
        *,
        tp_axis: int,
        tp_rank: int,
        tp_size: int,
        prepend_axis_num: int,
    ) -> None:
        """Apply placement-specific GTP sharding offsets to checkpoint ``new_offsets``."""
        if not self.shards_param_dim0:
            return
        gtp_rank = get_pg_rank(param.group)
        gtp_remat_size = get_pg_size(param.group)
        if tp_axis == 0:
            # same axis as TP → one composite axis-0 offset
            new_offsets[0] = (
                prepend_axis_num,
                tp_rank * gtp_remat_size + gtp_rank,
                tp_size * gtp_remat_size,
            )
        else:
            # GTP shards axis 0, TP shards a different axis → add a separate axis-0 offset
            new_offsets.append((prepend_axis_num, gtp_rank, gtp_remat_size))

    def initialize_module(self, module) -> None:
        """Optional post-attach storage redistribution for a module."""

    @abstractmethod
    def all_gather(self, weights, outputs, *, fwd) -> GTPCollectiveResult:
        """Materialize full weight matrices from their placement-specific shards."""

    @abstractmethod
    def reduce_scatter(
        self, weights, grads, outputs, *, fp32_accumulation, alloc_scratch=None
    ) -> GTPCollectiveResult:
        """Reduce full weight gradients into their placement-specific shards."""


@dataclass(frozen=True)
class RowShardPlacement(GTPPlacement):
    """Assemble each matrix from row shards; reduce gradients back into those shards."""

    name: str = "row_shard"

    def all_gather(self, weights, outputs, *, fwd) -> GTPCollectiveResult:
        """Materialize full matrices on the caller stream without a deferred handle."""
        quantizers = [getattr(weight, "_gtp_gather_quantizer", None) for weight in weights]
        if getattr(weights[0], "_gtp_native_fp8", False):
            for quantizer in quantizers:
                quantizer.set_usage(rowwise=fwd, columnwise=not fwd)
            inputs = [weight.quantized for weight in weights]
        else:
            inputs = [weight.get_padded_shard() for weight in weights]
        if len(weights) > 1:
            gathered = grouped_gather_along_first_dim(
                inputs, weights[0].group, quantizers=quantizers, output_tensors=outputs
            )
        else:
            gathered, _ = gather_along_first_dim(
                inputs[0],
                weights[0].group,
                async_op=False,
                quantizer=quantizers[0],
                output_tensor=outputs[0] if outputs is not None else None,
            )
            gathered = [gathered]
        return GTPCollectiveResult(gathered)

    def reduce_scatter(
        self, weights, grads, outputs, *, fp32_accumulation, alloc_scratch=None
    ) -> GTPCollectiveResult:
        """Enqueue gradient reductions and return any deferred completion to the scheduler."""
        group = weights[0].group
        if fp32_accumulation:
            return self._reduce_scatter_fp32(grads, outputs, group, alloc_scratch=alloc_scratch)
        if len(grads) == 1:
            output, _ = reduce_scatter_along_first_dim(
                grads[0], group, async_op=False, output=outputs[0]
            )
            return GTPCollectiveResult([output])

        reduced = []
        with torch.distributed._coalescing_manager(group=group, async_ops=False):
            for grad, output in zip(grads, outputs):
                value, _ = reduce_scatter_along_first_dim(grad, group, output=output)
                reduced.append(value)
        return GTPCollectiveResult(reduced)

    @staticmethod
    def _reduce_scatter_fp32(grads, outputs, group, *, alloc_scratch=None) -> GTPCollectiveResult:
        """Keep the grouped all-to-all and deferred FP32 sums under one completion handle."""
        from megatron.core.distributed.reduce_scatter_with_fp32_accumulation import (
            reduce_scatter_with_fp32_accumulation,
        )

        reduced, sum_handles, scratch_buffers = [], [], []

        def issue(grad, output):
            grad = grad.contiguous()
            if output is None:
                shape = (grad.shape[0] // group.size(), *grad.shape[1:])
                output = torch.empty(shape, dtype=torch.float32, device=grad.device)
            elif output.dtype != torch.float32:
                raise RuntimeError(
                    "[GTP] fp32-accumulating reduce-scatter needs an FP32 output buffer"
                )
            if alloc_scratch is not None:
                buffer = alloc_scratch(tuple(grad.shape), grad.dtype, grad.device)
            else:
                buffer = torch.empty(tuple(grad.shape), dtype=grad.dtype, device=grad.device)
            handle = reduce_scatter_with_fp32_accumulation(
                output,
                grad,
                op=torch.distributed.ReduceOp.SUM,
                group=group,
                async_op=True,
                all_to_all_output_tensor=buffer,
            )
            reduced.append(output)
            sum_handles.append(handle)
            scratch_buffers.append(buffer)

        if len(grads) > 1:
            with torch.distributed._coalescing_manager(
                group=group, device=grads[0].device, async_ops=True
            ) as manager:
                for grad, output in zip(grads, outputs):
                    issue(grad, output)
            # Only the coalescing manager owns real collective completion. Sums run afterward.
            for handle in sum_handles:
                handle.all_to_all_handle = None
            handle = GTPCompositeWorkHandle([manager, *sum_handles])
        else:
            issue(grads[0], outputs[0])
            handle = sum_handles[0]
        return GTPCollectiveResult(reduced, handle, scratch_buffers)


def grouped_gather_along_first_dim(
    weights: list, process_group, quantizers: list = None, output_tensors: list = None
):
    """All-gather multiple weights directly on the active stream in one coalesced op."""
    # Determine device from first weight.
    inp = weights[0]
    if isinstance(inp, NVFP4TensorStorage):
        device = (
            inp._rowwise_data.device
            if inp._rowwise_data is not None
            else inp._columnwise_data.device
        )
    else:
        device = inp.device

    weights_all = []
    weight_handles = []
    with torch.distributed._coalescing_manager(group=process_group, device=device, async_ops=False):
        for i, weight in enumerate(weights):
            weight_all, weight_handle = gather_along_first_dim(
                weight,
                process_group,
                quantizer=quantizers[i],
                output_tensor=output_tensors[i] if output_tensors is not None else None,
                external_coalescing=True,
            )
            weights_all.append(weight_all)
            weight_handles.append(weight_handle)

    for wh in weight_handles:
        if isinstance(wh, _NVFP4AllGatherAsyncHandle):
            wh.wait()

    return weights_all


@dataclass(frozen=True)
class WholeMatrixPlacement(GTPPlacement):
    """Assemble expert matrices from owners; reduce complete gradients onto those owners."""

    has_local_shard: bool = True
    matrix_shape: tuple[int, int] | None = None
    name: str = "whole_matrix"
    shards_param_dim0: bool = False
    uses_direct_symm_ag: bool = False
    uses_per_weight_symm_wgrad: bool = False

    def unsharded_shape_padded(self, param) -> tuple[int, ...]:
        """Return the logical full matrix shape for both owners and empty placeholders."""
        del param
        if self.matrix_shape is None:
            raise ValueError("WholeMatrixPlacement requires matrix_shape for unsharded shape")
        return self.matrix_shape

    def initialize_module(self, module) -> None:
        """Redistribute initialized row shards into per-owner whole matrices."""
        initialize_whole_matrix_storage(module)

    def all_gather(self, weights, outputs, *, fwd) -> GTPCollectiveResult:
        """Materialize full matrices by gathering complete experts from their owners."""
        # Packing, collective and unpacking are ordered on the caller's GTP stream.
        return GTPCollectiveResult(gather_whole_matrices(weights, outputs, fwd=fwd))

    def reduce_scatter(
        self, weights, grads, outputs, *, fp32_accumulation, alloc_scratch=None
    ) -> GTPCollectiveResult:
        """Reduce the expert stack into complete gradients on the matrix owners."""
        del alloc_scratch
        return GTPCollectiveResult(
            reduce_whole_matrices(weights, grads, outputs, fp32_accumulation=fp32_accumulation)
        )


_ROW_SHARD_PLACEMENT = RowShardPlacement()
_WHOLE_MATRIX_PLACEMENT = WholeMatrixPlacement()
_PLACEMENTS: dict[str, GTPPlacement] = {
    _ROW_SHARD_PLACEMENT.name: _ROW_SHARD_PLACEMENT,
    _WHOLE_MATRIX_PLACEMENT.name: _WHOLE_MATRIX_PLACEMENT,
}


def get_gtp_placement(storage_placement: str | GTPPlacement) -> GTPPlacement:
    """Resolve a GTP storage placement name or descriptor to a ``GTPPlacement`` instance."""
    if isinstance(storage_placement, GTPPlacement):
        return storage_placement
    placement = _PLACEMENTS.get(storage_placement)
    if placement is None:
        raise ValueError(f"Unknown GTP storage placement: {storage_placement!r}")
    return placement


class GTPCompositeWorkHandle:
    """Waits on several collective handles as one, so GTPShardHandle still sees one handle."""

    def __init__(self, handles):
        self.handles = [h for h in handles if h is not None]

    def wait(self):
        """Wait on every underlying handle, in issue order."""
        for handle in self.handles:
            handle.wait()
