# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Placement-specific transport behind the shared GTP gather/reduce-scatter lifecycle."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from types import MethodType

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

from megatron.core.utils import get_pg_rank, get_pg_size

# ---------------------------------------------------------------------------
# Placement contract and collective result types
# ---------------------------------------------------------------------------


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


class GTPCompositeWorkHandle:
    """Waits on several collective handles as one, so GTPShardHandle still sees one handle."""

    def __init__(self, handles):
        self.handles = [h for h in handles if h is not None]

    def wait(self):
        """Wait on every underlying handle, in issue order."""
        for handle in self.handles:
            handle.wait()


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


# ---------------------------------------------------------------------------
# Row-shard placement (default)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Whole-matrix placement
# ---------------------------------------------------------------------------

_SINGLE_GROUPED_CLASSES: dict = {}


def is_whole_matrix_single_grouped(param) -> bool:
    """Whether a GTP weight uses whole-matrix storage backed by one GroupedTensor."""
    placement = getattr(param, "gtp_placement", None)
    return isinstance(placement, WholeMatrixPlacement) and bool(
        getattr(param, "gtp_single_grouped", False)
    )


class _WholeMatrixSingleGroupedMixin:
    """Mixin for a single GroupedTensor parameter owning k = E/G whole experts."""

    def materialize_group_for_forward(self):
        """Return the gathered [E, m, n] GroupedTensor for forward GEMM."""
        result = self.all_gather_and_prefetch(fwd=True)
        return result[0] if isinstance(result, list) else result

    def materialize_group_for_backward(self, nvtx_label=None):
        """Return the gathered [E, m, n] GroupedTensor for backward GEMMs."""
        result = self.all_gather_and_prefetch_bwd(nvtx_label=nvtx_label)
        return result[0] if isinstance(result, list) else result

    def finalize_group_grads(self, wgrads, nvtx_label=None):
        """Reduce-scatter the materialized [E, m, n] gradient into [k, m, n] main_grad."""
        if isinstance(wgrads, (list, tuple)):
            (wgrads,) = wgrads
        return self.wgrad_reduce_scatter([wgrads], nvtx_label=nvtx_label)

    def checkpoint_expert_views(self):
        """Expose the k owned experts as per-expert views with GTP/TP metadata."""
        from megatron.core.tensor_parallel.layers import (
            copy_gtp_attributes,
            copy_tensor_model_parallel_attributes,
        )

        if getattr(self, "_gtp_native_fp8", False):
            views = list(self.split_into_quantized_tensors())
        else:
            views = list(self.rowwise_data.view(self.shape).unbind(0))
        for view in views:
            copy_gtp_attributes(view, self)
            copy_tensor_model_parallel_attributes(view, self)
            view.gtp_placement = WholeMatrixPlacement(
                has_local_shard=True, matrix_shape=tuple(view.shape)
            )
            view.gtp_remat_size = self.gtp_remat_size
            view.pad_length = 0
        return views


def _single_grouped_subclass(base_cls: type) -> type:
    """Cached subclass adding GTPShardedParam and whole-matrix single-grouped methods."""
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        _gtp_native_fp8_subclass,
    )

    sub = _SINGLE_GROUPED_CLASSES.get(base_cls)
    if sub is None:
        gtp_cls = _gtp_native_fp8_subclass(base_cls)
        sub = type(
            f"GTPWholeMatrixSingleGrouped_{base_cls.__name__}",
            (_WholeMatrixSingleGroupedMixin, gtp_cls),
            {},
        )
        _SINGLE_GROUPED_CLASSES[base_cls] = sub
    return sub


@dataclass(frozen=True)
class WholeMatrixPlacement(GTPPlacement):
    """Assemble expert matrices from owners; reduce complete gradients onto those owners."""

    matrix_shape: tuple[int, ...] | None = None
    name: str = "whole_matrix"
    shards_param_dim0: bool = False
    uses_direct_symm_ag: bool = False
    uses_per_weight_symm_wgrad: bool = False

    def unsharded_shape_padded(self, param) -> tuple[int, ...]:
        """Return the logical full matrix shape for both full and empty local shards."""
        del param
        if self.matrix_shape is None:
            raise ValueError("WholeMatrixPlacement requires matrix_shape for unsharded shape")
        return self.matrix_shape

    @torch.no_grad()
    def initialize_module(self, module) -> None:
        """Redistribute initialized row shards into BF16 or native MXFP8 owner storage.

        Run once after TE initialization, preserving the row-shard initializer and RNG ordering.
        Only parameter construction depends on the storage representation.
        """
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import _GTP_PARAMS

        old_weights = list(module.weight0.weight_list)
        owned_values = self._gather_initial_owned_matrices(old_weights)

        old_ids = {id(weight) for weight in old_weights}
        _GTP_PARAMS[:] = [param for param in _GTP_PARAMS if id(param) not in old_ids]

        new_weights = [
            self._make_storage_parameter(old, owned_values.get(idx), expert_idx=idx)
            for idx, old in enumerate(old_weights)
        ]
        for idx, param in enumerate(new_weights):
            module._parameters[f"weight{idx}"] = param
        new_weights[0].weight_list = new_weights
        module.register_load_state_dict_pre_hook(self._fill_empty_local_shards_on_load)

    @torch.no_grad()
    def initialize_single_grouped_module(self, module, group, pad_length, replica_group):
        """Redistribute a presharded GroupedTensor [E, m_shard, n] into [E/G, m, n] owners."""
        from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor

        from megatron.core.extensions.te_batched_linear import (
            _clear_high_precision_init_val,
            _get_high_precision_init_val,
        )
        from megatron.core.fp8_utils import is_grouped_mxfp8tensor
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
            _gtp_attach_attrs,
            _init_gtp_runtime_attrs,
        )
        from megatron.core.tensor_parallel.layers import copy_tensor_model_parallel_attributes

        old = module.weight
        assert isinstance(old, GroupedTensor), f"Expected GroupedTensor weight, got {type(old)}"
        num_experts, shard_rows, cols = old.shape
        group_size = group.size()
        assert num_experts % group_size == 0, (
            f"Whole-matrix single-grouped storage requires num_local_experts ({num_experts}) "
            f"to be divisible by expert_gtp_weight_remat_size ({group_size})."
        )
        owned_count = num_experts // group_size
        rows = shard_rows * group_size - pad_length
        is_mxfp8 = is_grouped_mxfp8tensor(old)

        hp_init = None
        if is_mxfp8:
            getter = getattr(old, "get_high_precision_init_val", None)
            hp_init = getter() if getter is not None else None
            if hp_init is not None:
                send = hp_init.to(device=old.device).contiguous()
            else:
                send = old.dequantize().to(device=old.device).contiguous()
        else:
            send = old.rowwise_data.view(old.shape).detach().contiguous()

        received = torch.empty_like(send)
        torch.distributed.all_to_all_single(received, send, group=group)
        # received has shape [E, shard_rows, cols]: chunk r holds rank r's rows for owned experts.
        complete = (
            received.unflatten(0, (group_size, owned_count))
            .transpose(0, 1)
            .flatten(1, 2)[:, :rows, :]
            .contiguous()
        )

        if is_mxfp8:
            quantizer = old.quantizer.copy()
            quantizer.set_usage(rowwise=True, columnwise=True)
            quantizer.internal = False
            quantizer.optimize_for_gemm = False
            grouped = GroupedTensor.make_grouped_tensor_with_shapes(
                num_tensors=owned_count,
                shapes=[(rows, cols)] * owned_count,
                quantizer=quantizer,
                dtype=old.dtype,
                device=old.device,
            )
            for idx in range(owned_count):
                quantizer.update_quantized(complete[idx], grouped.quantized_tensors[idx])
            param = torch.nn.Parameter(grouped, requires_grad=old.requires_grad)
            if hp_init is not None:
                param._high_precision_init_val = complete.cpu()
                param.get_high_precision_init_val = MethodType(_get_high_precision_init_val, param)
                param.clear_high_precision_init_val = MethodType(
                    _clear_high_precision_init_val, param
                )
        else:
            grouped = GroupedTensor.make_grouped_tensor_from_rowwise_data(
                num_tensors=owned_count,
                tensor_shape=(rows, cols),
                rowwise_data=complete.reshape(-1),
                dtype=old.dtype,
            )
            param = torch.nn.Parameter(grouped, requires_grad=old.requires_grad)

        param.__class__ = _single_grouped_subclass(type(param))
        _init_gtp_runtime_attrs(param)
        if is_mxfp8:
            param._gtp_native_fp8 = True
            param._quantizer = quantizer
            param.quantized = param
            gather_q = quantizer.copy()
            gather_q.internal = False
            gather_q.optimize_for_gemm = False
            param._gtp_gather_quantizer = gather_q
        else:
            param._gtp_native_fp8 = False
            param._gtp_gather_quantizer = None

        copy_tensor_model_parallel_attributes(param, old)
        param.pad_length = 0
        param.gtp_placement = WholeMatrixPlacement(
            has_local_shard=True, matrix_shape=(num_experts, rows, cols)
        )
        param.gtp_single_grouped = True
        param.gtp_total_num_experts = num_experts
        owned_start = group.rank() * owned_count
        param.gtp_owned_experts = (owned_start, owned_start + owned_count)
        _gtp_attach_attrs(param, group, is_grouped=True, expert_idx=0, replica_group=replica_group)
        param.weight_list = [param]
        module._parameters["weight"] = param
        return param

    def all_gather(self, weights, outputs, *, fwd) -> GTPCollectiveResult:
        """All-gather the expert stack into per-expert consumer views, in stream order.

        Dense tensors contribute their values; native MXFP8 contributes data and scales for
        one direction. Packing, collective and unpacking are ordered on the caller's GTP stream.
        """
        if is_whole_matrix_single_grouped(weights[0]):
            return self._all_gather_single_grouped(weights[0], outputs[0], fwd=fwd)
        group = weights[0].group
        sources = [
            part
            for weight in weights[self._owned(weights)]
            for part in self._gather_components(weight, fwd=fwd)
        ]
        targets = [part for out in outputs for part in self._gather_components(out, fwd=fwd)]
        slot_bytes = sum(t.numel() for t in sources)
        # Match row_shard's ordinary AG outputs; registering the packed AG buffer slows it down.
        packed = torch.empty(
            (slot_bytes * group.size(),), dtype=torch.uint8, device=weights[0].device
        )
        slot = packed[group.rank() * slot_bytes : (group.rank() + 1) * slot_bytes]
        torch.cat(sources, out=slot)
        torch.distributed.all_gather_into_tensor(packed, slot, group=group)
        pieces = packed.split([t.numel() for t in targets])
        torch._foreach_copy_(targets, pieces)
        return GTPCollectiveResult(outputs)

    def reduce_scatter(
        self, weights, grads, outputs, *, fp32_accumulation, alloc_scratch=None
    ) -> GTPCollectiveResult:
        """Reduce-scatter the expert wgrad stack so each owner receives complete matrices.

        ``outputs`` are the per-expert result buffers (``None`` to allocate); nonowners'
        results have zero rows, matching their empty local shard parameters. With
        ``fp32_accumulation`` the stack is exchanged with one all-to-all and summed locally in
        FP32 (the one-shot path ``row_shard`` uses), and the owners' results are FP32.
        """
        del alloc_scratch
        if is_whole_matrix_single_grouped(weights[0]):
            return self._reduce_scatter_single_grouped(
                weights[0], grads[0], outputs[0], fp32_accumulation=fp32_accumulation
            )
        group = weights[0].group
        owned = self._owned(weights)
        if fp32_accumulation and any(
            out is not None and out.dtype != torch.float32 for out in outputs[owned]
        ):
            raise RuntimeError("[GTP] fp32-accumulating reduce-scatter needs an FP32 output buffer")
        device = grads[0].device
        stacked = self._rs_buffer((len(grads), *grads[0].shape), grads[0].dtype, device, group)
        torch.stack(grads, out=stacked)
        shape = (owned.stop - owned.start, *stacked.shape[1:])
        if fp32_accumulation:
            from megatron.core.distributed.reduce_scatter_with_fp32_accumulation import (
                reduce_scatter_with_fp32_accumulation,
            )

            reduced = torch.empty(shape, dtype=torch.float32, device=stacked.device)
            reduce_scatter_with_fp32_accumulation(
                reduced, stacked, op=torch.distributed.ReduceOp.SUM, group=group, async_op=False
            )
        else:
            reduced = self._rs_buffer(shape, stacked.dtype, device, group)
            torch.distributed.reduce_scatter_tensor(reduced, stacked, group=group)
        outputs = [
            torch.empty(w.shape, dtype=reduced.dtype, device=stacked.device) if out is None else out
            for w, out in zip(weights, outputs)
        ]
        torch._foreach_copy_(outputs[owned], list(reduced.unbind(0)))
        self._release(stacked, reduced)
        return GTPCollectiveResult(outputs)

    @staticmethod
    def _all_gather_single_grouped(weight, output, *, fwd) -> GTPCollectiveResult:
        """Zero-copy all-gather of a single GroupedTensor [E/G, m, n] into [E, m, n]."""
        group = weight.group
        group_size = group.size()
        if getattr(weight, "_gtp_native_fp8", False):
            if fwd:
                src_data, dst_data = weight.rowwise_data, output.rowwise_data
                src_scale, dst_scale = weight.scale_inv, output.scale_inv
            else:
                src_data, dst_data = weight.columnwise_data, output.columnwise_data
                src_scale, dst_scale = weight.columnwise_scale_inv, output.columnwise_scale_inv
            assert dst_data.numel() == src_data.numel() * group_size, (
                f"GroupedTensor data size mismatch: dst={dst_data.numel()}, "
                f"src={src_data.numel()} * {group_size}."
            )
            assert dst_scale.numel() == src_scale.numel() * group_size, (
                f"GroupedTensor scale size mismatch: dst={dst_scale.numel()}, "
                f"src={src_scale.numel()} * {group_size}."
            )
            with torch.distributed._coalescing_manager(group=group, async_ops=False):
                torch.distributed.all_gather_into_tensor(dst_data, src_data, group=group)
                torch.distributed.all_gather_into_tensor(dst_scale, src_scale, group=group)
        else:
            src_data, dst_data = weight.rowwise_data, output.rowwise_data
            assert dst_data.numel() == src_data.numel() * group_size, (
                f"GroupedTensor BF16 data size mismatch: dst={dst_data.numel()}, "
                f"src={src_data.numel()} * {group_size}."
            )
            torch.distributed.all_gather_into_tensor(dst_data, src_data, group=group)
        return GTPCollectiveResult([output])

    @classmethod
    def _reduce_scatter_single_grouped(
        cls, weight, wgrad, output, *, fp32_accumulation=False
    ) -> GTPCollectiveResult:
        """Reduce-scatter a contiguous [E, m, n] wgrad into this rank's [E/G, m, n] owner slice."""
        from megatron.core.tensor_parallel.gtp_symmetric_memory import uses_gtp_symm_pool

        group = weight.group
        device = wgrad.device
        wgrad = wgrad.contiguous()
        if fp32_accumulation:
            if output is not None and output.dtype != torch.float32:
                raise RuntimeError(
                    "[GTP] fp32-accumulating reduce-scatter needs an FP32 output buffer"
                )
            from megatron.core.distributed.reduce_scatter_with_fp32_accumulation import (
                reduce_scatter_with_fp32_accumulation,
            )

            reduced = (
                torch.empty(weight.shape, dtype=torch.float32, device=device)
                if output is None
                else output
            )
            reduce_scatter_with_fp32_accumulation(
                reduced, wgrad, op=torch.distributed.ReduceOp.SUM, group=group, async_op=False
            )
            return GTPCollectiveResult([reduced])

        if uses_gtp_symm_pool(group, collective="rs"):
            send = cls._rs_buffer(wgrad.shape, wgrad.dtype, device, group)
            send.copy_(wgrad)
            reduced = cls._rs_buffer(weight.shape, wgrad.dtype, device, group)
            torch.distributed.reduce_scatter_tensor(reduced, send, group=group)
            if output is None:
                output = torch.empty(weight.shape, dtype=wgrad.dtype, device=device)
            output.copy_(reduced)
            cls._release(send, reduced)
            return GTPCollectiveResult([output])

        reduced = (
            torch.empty(weight.shape, dtype=wgrad.dtype, device=device)
            if output is None
            else output
        )
        torch.distributed.reduce_scatter_tensor(reduced, wgrad, group=group)
        return GTPCollectiveResult([reduced])

    @staticmethod
    def _owned(weights) -> slice:
        """Experts whose complete matrices this rank stores."""
        group = weights[0].group
        if len(weights) % group.size():
            raise ValueError(
                f"whole_matrix requires local experts ({len(weights)}) divisible by "
                f"EGTP size ({group.size()})."
            )
        experts_per_rank = len(weights) // group.size()
        return slice(group.rank() * experts_per_rank, (group.rank() + 1) * experts_per_rank)

    @classmethod
    def _gather_initial_owned_matrices(cls, old_weights) -> dict[int, torch.Tensor]:
        """All-to-all row-sharded init weights into ``{expert_idx: matrix}`` for owned experts."""
        group = old_weights[0].group
        rows = old_weights[0]._unsharded_shape[0]
        # Experts are owner-major, so chunk r of the stack is exactly what rank r owns.
        send = torch.stack([cls._initial_value(weight) for weight in old_weights])
        received = torch.empty_like(send)
        torch.distributed.all_to_all_single(received, send, group=group)
        # received[source, j] holds the source rank's rows of owned expert j.
        complete = received.unflatten(0, (group.size(), -1)).transpose(0, 1).flatten(1, 2)[:, :rows]
        owned = cls._owned(old_weights)
        return {
            idx: matrix.contiguous()
            for idx, matrix in zip(range(owned.start, owned.stop), complete)
        }

    @staticmethod
    def _initial_value(weight):
        """Read dense initial values without dequantizing an already rounded MXFP8 shard."""
        if not getattr(weight, "_gtp_native_fp8", False):
            return weight.detach()
        if getattr(weight, "_gtp_gather_quantizer", None) is None:
            raise ValueError("whole_matrix requires a gather quantizer for native MXFP8 parameters")
        value = weight.get_high_precision_init_val()
        if value is None:
            raise ValueError("whole_matrix requires preserved high-precision initial values")
        return value.to(device=weight.device)

    @staticmethod
    def _make_storage_parameter(old, value, *, expert_idx: int):
        """Construct one full or empty local shard parameter and attach GTP/TP metadata."""
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
            GTPShardedParam,
            _gtp_attach_attrs,
            _gtp_reclass_native_fp8_shard,
        )
        from megatron.core.tensor_parallel.layers import copy_tensor_model_parallel_attributes

        shape = (0, old.shape[1])
        if not getattr(old, "_gtp_native_fp8", False):
            tensor = old.new_empty(shape) if value is None else value
            param = GTPShardedParam(tensor, requires_grad=old.requires_grad)
        else:
            from megatron.core.extensions.te_batched_linear import (
                _clear_high_precision_init_val,
                _get_high_precision_init_val,
            )

            # Consumer views need compact scales, while owners retain both GEMM orientations.
            quantizer = old._gtp_gather_quantizer.copy()
            quantizer.set_usage(rowwise=True, columnwise=True)
            tensor = (
                quantizer.make_empty(shape, dtype=old.dtype, device=old.device)
                if value is None
                else quantizer(value)
            )
            param = _gtp_reclass_native_fp8_shard(
                torch.nn.Parameter(tensor, requires_grad=old.requires_grad)
            )
            if value is not None:
                param._high_precision_init_val = value.cpu()
                param.get_high_precision_init_val = MethodType(_get_high_precision_init_val, param)
                param.clear_high_precision_init_val = MethodType(
                    _clear_high_precision_init_val, param
                )

        copy_tensor_model_parallel_attributes(param, old)
        param.pad_length = 0
        param.gtp_placement = WholeMatrixPlacement(
            has_local_shard=value is not None, matrix_shape=tuple(old._unsharded_shape)
        )
        _gtp_attach_attrs(
            param,
            old.group,
            is_grouped=True,
            expert_idx=expert_idx,
            replica_group=old.gtp_replica_group,
        )
        return param

    @staticmethod
    def _fill_empty_local_shards_on_load(
        module,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Supply omitted empty local shards so strict checkpoint load validates real shards."""
        from megatron.core.tensor_parallel.gtp_api import is_gtp_empty_local_shard

        for name, param in module.named_parameters(recurse=False):
            if is_gtp_empty_local_shard(param):
                state_dict.setdefault(prefix + name, param.detach())

    @staticmethod
    def _rs_buffer(shape, dtype, device, group):
        """Recycle registered RS buffers via symmetric_wgrad_pool when enabled."""
        from megatron.core.tensor_parallel.gtp_symmetric_memory import (
            symmetric_wgrad_pool,
            uses_gtp_symm_pool,
        )

        if not uses_gtp_symm_pool(group, collective="rs"):
            return torch.empty(shape, dtype=dtype, device=device)
        return symmetric_wgrad_pool.alloc(shape, dtype, device, group)

    @staticmethod
    def _release(*buffers):
        """Return registered RS buffers to symmetric_wgrad_pool with a completion event."""
        from megatron.core.tensor_parallel.gtp_symmetric_memory import symmetric_wgrad_pool

        event = None
        for buf in buffers:
            if getattr(buf, "_gtp_symm_group", None) is not None:
                if event is None:
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream(buf.device))
                symmetric_wgrad_pool.free(buf, ready_event=event)

    @staticmethod
    def _gather_components(tensor, *, fwd):
        """Expose dense storage or one MXFP8 orientation as contiguous byte views."""
        if hasattr(tensor, "get_metadata"):
            usage = "rowwise" if fwd else "columnwise"
            metadata = tensor.get_metadata()
            tensors = [metadata[f"{usage}_data"], metadata[f"{usage}_scale_inv"]]
        else:
            tensors = [tensor]
        return [part.view(torch.uint8).view(-1) for part in tensors]


# ---------------------------------------------------------------------------
# Placement registry
# ---------------------------------------------------------------------------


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
