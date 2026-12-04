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

    try:
        from transformer_engine.pytorch.tensor.utils import (
            _nvfp4_2d_multi_tensor_transpose as nvfp4_2d_multi_tensor_transpose,
        )
    except ImportError:
        # Older TE: keep the columnwise NVFP4 shards and gather them (see GTPRematConfig).
        nvfp4_2d_multi_tensor_transpose = None
except (ImportError, ModuleNotFoundError):
    from unittest.mock import MagicMock

    _NVFP4AllGatherAsyncHandle = MagicMock()
    gather_along_first_dim = MagicMock()
    reduce_scatter_along_first_dim = MagicMock()
    NVFP4TensorStorage = MagicMock()
    nvfp4_2d_multi_tensor_transpose = None


def _gtp_transpose_gathered_nvfp4(gathered_rowwise, out_buffers):
    """Fill each ``out_buffers[i]``'s columnwise storage from ``gathered_rowwise[i]``.

    ``gathered_rowwise`` are the full weights just all-gathered in rowwise form;
    ``out_buffers`` are the persistent backward gather buffers, which hold columnwise storage
    only. The transpose kernel writes straight into that storage, so the buffers keep their
    addresses across calls (and CUDA-graph replays).
    """
    for src, out in zip(gathered_rowwise, out_buffers):
        src._columnwise_data = out._columnwise_data
        src._columnwise_scale_inv = out._columnwise_scale_inv
        src._amax_columnwise = out._amax_columnwise
    nvfp4_2d_multi_tensor_transpose(gathered_rowwise)
    for src, out in zip(gathered_rowwise, out_buffers):
        out._amax_columnwise = src._amax_columnwise
    return out_buffers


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
        native_fp8 = getattr(weights[0], "_gtp_native_fp8", False)
        # NVFP4 shards that keep no columnwise half (GTP_CONFIG.nvfp4_rowwise_only_shards):
        # backward gathers the rowwise shards into scratch and transposes the gathered weight
        # into the backward buffer, which holds columnwise storage as before.
        transpose_after_gather = (
            native_fp8
            and not fwd
            and all(getattr(weight, "_gtp_nvfp4_rowwise_only", False) for weight in weights)
        )
        if native_fp8:
            for quantizer in quantizers:
                quantizer.set_usage(
                    rowwise=fwd or transpose_after_gather,
                    columnwise=not (fwd or transpose_after_gather),
                )
            inputs = [weight.quantized for weight in weights]
        else:
            inputs = [weight.get_padded_shard() for weight in weights]

        gather_outputs = outputs
        if transpose_after_gather:
            # Checking the buffers out of the cache may have set the quantizers to the
            # columnwise layout of the backward buffers; the gather itself is rowwise.
            # The scratch is allocated on the stream the gather and the transpose run on
            # and released when this call returns, so the next gather can take it over.
            gather_outputs = [
                quantizer.make_empty(
                    weight._unsharded_shape_padded,
                    dtype=torch.bfloat16,
                    device=torch.cuda.current_device(),
                )
                for quantizer, weight in zip(quantizers, weights)
            ]

        if len(weights) > 1:
            gathered = grouped_gather_along_first_dim(
                inputs, weights[0].group, quantizers=quantizers, output_tensors=gather_outputs
            )
        else:
            gathered, _ = gather_along_first_dim(
                inputs[0],
                weights[0].group,
                async_op=False,
                quantizer=quantizers[0],
                output_tensor=gather_outputs[0] if gather_outputs is not None else None,
            )
            gathered = [gathered]

        if transpose_after_gather:
            # Behind the gather on this stream and ahead of the completion event, so a
            # consumer that waits the event sees the columnwise weight.
            gathered = _gtp_transpose_gathered_nvfp4(gathered, outputs)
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


class GTPCompositeWorkHandle:
    """Waits on several collective handles as one, so GTPShardHandle still sees one handle."""

    def __init__(self, handles):
        self.handles = [h for h in handles if h is not None]

    def wait(self):
        """Wait on every underlying handle, in issue order."""
        for handle in self.handles:
            handle.wait()
