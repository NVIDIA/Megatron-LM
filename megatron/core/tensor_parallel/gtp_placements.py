# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Placement-specific transport behind the shared GTP gather/reduce-scatter lifecycle."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict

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


class GTPPlacement(ABC):
    """Transport contract for a GTP parameter placement."""

    name: str

    @abstractmethod
    def all_gather(self, weights, outputs, *, fwd) -> GTPCollectiveResult:
        """Materialize full weight matrices from their placement-specific shards."""

    @abstractmethod
    def reduce_scatter(
        self, weights, grads, outputs, *, fp32_accumulation, alloc_scratch=None
    ) -> GTPCollectiveResult:
        """Reduce full weight gradients into their placement-specific shards."""


class RowShardPlacement(GTPPlacement):
    """Assemble each matrix from row shards; reduce gradients back into those shards."""

    name = "row_shard"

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
            # Every FP32 sum must be ordered after its all-to-all, or it reads unwritten
            # scratch (NaN under full-iteration CUDA graphs, stale gradients in eager
            # mode). Which handle gives that ordering depends on the backend: keep the
            # per-op handles only where they are the completion, and drop them where the
            # manager's grouped work is and they must not be waited.
            if not _coalesced_per_op_handles_complete(group):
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


_COALESCED_PER_OP_COMPLETION: Dict[int, bool] = {}


def _coalesced_per_op_handles_complete(group) -> bool:
    """Which handle of a device-coalesced region is the completion of its collectives.

    Both backends return a grouped work from the coalescing manager and a handle per collective
    issued inside the region, but only one of the two orders the waiting stream after the
    collectives, and it is not the same one:

    * ``ProcessGroupNCCL`` records the completion event on the grouped work. The per-op
      handles carry an event that is never recorded; waiting one orders nothing and, depending
      on the CUDA driver, fails with "Event is not valid".
    * ``ProcessGroupNCCL2`` records it per collective. Waiting the grouped work returns while
      the collectives are still running.

    A consumer that reads a coalesced collective's output on its own stream must wait the
    handle that this returns ``True`` or ``False`` for, or it reads unwritten memory.
    """
    key = id(group)
    if key not in _COALESCED_PER_OP_COMPLETION:
        backend = group._get_backend(torch.device("cuda", torch.cuda.current_device()))
        # TORCH_DISTRIBUTED_DEBUG=DETAIL wraps the backend in a _ProcessGroupWrapper, which
        # forwards every collective, and returns the works, of the backend it wraps.
        while hasattr(backend, "wrapped_pg"):
            backend = backend.wrapped_pg
        _COALESCED_PER_OP_COMPLETION[key] = type(backend).__name__ == "ProcessGroupNCCL2"
    return _COALESCED_PER_OP_COMPLETION[key]


class GTPCompositeWorkHandle:
    """Waits on several collective handles as one, so GTPShardHandle still sees one handle."""

    def __init__(self, handles):
        self.handles = [h for h in handles if h is not None]

    def wait(self):
        """Wait on every underlying handle, in issue order."""
        for handle in self.handles:
            handle.wait()
