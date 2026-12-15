# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Placement-specific transport behind the shared GTP gather/reduce-scatter lifecycle."""

from dataclasses import dataclass

import torch

from megatron.core.tensor_parallel.gtp_whole_matrix import (
    gather_whole_matrices,
    reduce_whole_matrices,
)


@dataclass
class GTPCollectiveResult:
    """Collective outputs and completion, independent of parameter placement.

    A None handle means all collective work and postprocessing are ordered on the
    issuing stream, not that the GPU is idle. Otherwise wait() must order the complete
    operation, including deferred postprocessing, onto the waiting stream.
    ``scratch`` contains pooled buffers to retire after completion.
    """

    outputs: list
    handle: object = None
    scratch: tuple = ()


class RowShardPlacement:
    """Assemble each matrix from row shards; reduce gradients back into those shards."""

    name = "row_shard"

    @staticmethod
    def gather(weights, outputs, *, fwd, async_op) -> GTPCollectiveResult:
        """Materialize full matrices through the existing dense or quantized row gather."""
        # These helpers also depend on the GTP runtime; defer the import to avoid a cycle.
        from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp

        quantizers = [getattr(weight, "_gtp_gather_quantizer", None) for weight in weights]
        if getattr(weights[0], "_gtp_native_fp8", False):
            for quantizer in quantizers:
                quantizer.set_usage(rowwise=fwd, columnwise=not fwd)
            inputs = [weight.quantized for weight in weights]
        else:
            inputs = [weight.get_padded_shard() for weight in weights]
        if len(weights) > 1:
            gathered, handle = gtp.grouped_gather_along_first_dim(
                inputs,
                weights[0].group,
                async_op=async_op,
                quantizers=quantizers,
                output_tensors=outputs,
            )
        else:
            gathered, handle = gtp.gather_along_first_dim(
                inputs[0],
                weights[0].group,
                async_op=async_op,
                quantizer=quantizers[0],
                output_tensor=outputs[0] if outputs is not None else None,
            )
            gathered = [gathered]
        return GTPCollectiveResult(gathered, handle)

    @staticmethod
    def reduce_scatter(
        weights, grads, outputs, *, async_op, fp32_accumulation
    ) -> GTPCollectiveResult:
        """Reduce each matrix's full gradient into its local row shard."""
        from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp

        group = weights[0].group
        if fp32_accumulation:
            return _reduce_row_shards_fp32(grads, outputs, group, async_op=async_op)
        if len(grads) == 1:
            output, handle = gtp.reduce_scatter_along_first_dim(
                grads[0], group, async_op=async_op, output=outputs[0]
            )
            return GTPCollectiveResult([output], handle)

        reduced = []
        with torch.distributed._coalescing_manager(group=group, async_ops=async_op) as manager:
            for grad, output in zip(grads, outputs):
                value, _ = gtp.reduce_scatter_along_first_dim(grad, group, output=output)
                reduced.append(value)
        return GTPCollectiveResult(reduced, manager if async_op else None)


def _reduce_row_shards_fp32(grads, outputs, group, *, async_op):
    """Keep the grouped all-to-all and deferred FP32 sums under one completion handle."""
    from megatron.core.distributed.reduce_scatter_with_fp32_accumulation import (
        reduce_scatter_with_fp32_accumulation,
    )
    from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp

    reduced, sums, scratch = [], [], []

    def issue(grad, output):
        grad = grad.contiguous()
        if output is None:
            shape = (grad.shape[0] // group.size(), *grad.shape[1:])
            output = torch.empty(shape, dtype=torch.float32, device=grad.device)
        elif output.dtype != torch.float32:
            raise RuntimeError("[GTP] fp32-accumulating reduce-scatter needs an FP32 output buffer")
        buffer = gtp._wgrad_pool_get(tuple(grad.shape), grad.dtype, grad.device)
        handle = reduce_scatter_with_fp32_accumulation(
            output,
            grad,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
            async_op=True,
            all_to_all_output_tensor=buffer,
        )
        reduced.append(output)
        sums.append(handle)
        scratch.append(buffer)

    if len(grads) > 1:
        with torch.distributed._coalescing_manager(
            group=group, device=grads[0].device, async_ops=True
        ) as manager:
            for grad, output in zip(grads, outputs):
                issue(grad, output)
        # Only the coalescing manager owns real collective completion. Sums run afterward.
        for handle in sums:
            handle.all_to_all_handle = None
        handle = gtp._GTPCompositeWorkHandle([manager, *sums])
    else:
        issue(grads[0], outputs[0])
        handle = sums[0]
    if not async_op:
        handle.wait()
        handle = None
    return GTPCollectiveResult(reduced, handle, tuple(scratch))


class WholeMatrixPlacement:
    """Assemble expert matrices from owners; reduce complete gradients onto those owners."""

    name = "whole_matrix"

    @staticmethod
    def gather(weights, outputs, *, fwd, async_op) -> GTPCollectiveResult:
        """Materialize full matrices by gathering complete experts from their owners."""
        # Packing, collective and unpacking are ordered on the caller's GTP stream.
        del async_op
        return GTPCollectiveResult(gather_whole_matrices(weights, outputs, fwd=fwd))

    @staticmethod
    def reduce_scatter(
        weights, grads, outputs, *, async_op, fp32_accumulation
    ) -> GTPCollectiveResult:
        """Reduce the expert stack into complete gradients on the matrix owners."""
        del async_op
        return GTPCollectiveResult(
            reduce_whole_matrices(weights, grads, outputs, fp32_accumulation=fp32_accumulation)
        )


_PLACEMENTS = {"row_shard": RowShardPlacement(), "whole_matrix": WholeMatrixPlacement()}


def get_gtp_placement(weight):
    """Select transport without changing scheduling or storage representation."""
    return _PLACEMENTS[getattr(weight, "gtp_storage_placement", "row_shard")]
