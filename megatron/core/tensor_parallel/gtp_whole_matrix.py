# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Whole-matrix storage layout for routed-expert GTP weights.

GTP normally shards every expert matrix by rows: with ``E`` local experts of shape
``[m, n]`` and ``G`` EGTP ranks, each rank stores rows ``[r*m/G, (r+1)*m/G)`` of all ``E``
matrices. The ``whole_matrix`` layout shards the expert stack ``[E, m, n]`` along the
expert axis instead: rank ``r`` stores the complete matrices of experts
``[r*k, (r+1)*k)``, ``k = E/G``, and a zero-row placeholder for the others. Each rank
stores the same bytes as before, but every Muon matrix is now local to one rank, so the
optimizer step needs no matrix communication.

Both layouts materialize the expert stack with one all-gather and reduce its gradients
with one reduce-scatter; only the payload order differs. Prefetch chains, the buffer
cache, streams, gradient finalization and DDP readiness are unchanged.
"""

import collections
import math
from copy import copy
from dataclasses import replace
from types import MethodType

import torch


_SINGLE_GROUPED_CLASSES: dict = {}


def is_whole_matrix(param) -> bool:
    """Whether a GTP weight uses the whole-matrix layout."""
    placement = getattr(param, "gtp_placement", None)
    return getattr(placement, "name", None) == "whole_matrix"


def is_whole_matrix_single_grouped(param) -> bool:
    """Whether a GTP weight uses whole-matrix storage backed by one GroupedTensor."""
    return is_whole_matrix(param) and bool(getattr(param, "gtp_single_grouped", False))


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
            view.gtp_remat_size = self.gtp_remat_size
            view.gtp_is_owner = True
            view.pad_length = 0
        return views


def _owned(weights) -> slice:
    """Experts whose complete matrices this rank stores."""
    group = weights[0].group
    if len(weights) % group.size():
        raise ValueError(
            f"whole_matrix requires local experts ({len(weights)}) divisible by "
            f"EGTP size ({group.size()})."
        )
    per_rank = len(weights) // group.size()
    return slice(group.rank() * per_rank, (group.rank() + 1) * per_rank)


def _initial_value(weight):
    """Read dense initial values without dequantizing an already rounded MXFP8 shard."""
    if not getattr(weight, "_gtp_native_fp8", False):
        return weight.detach()
    if getattr(weight, "_gtp_gather_quantizer", None) is None:
        raise ValueError("whole_matrix requires a gather quantizer for native MXFP8 parameters")
    getter = getattr(weight, "get_high_precision_init_val", None)
    value = getter() if getter is not None else None
    if value is None:
        return weight.dequantize().to(device=weight.device)
    return value.to(device=weight.device)


def _make_storage_parameter(old, value):
    """Construct one owner parameter or empty placeholder in the original representation."""
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        GTPShardedParam,
        _gtp_reclass_native_fp8_shard,
    )

    shape = (0, old.shape[1])
    if not getattr(old, "_gtp_native_fp8", False):
        tensor = old.new_empty(shape) if value is None else value
        return GTPShardedParam(tensor, requires_grad=old.requires_grad)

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
        param.clear_high_precision_init_val = MethodType(_clear_high_precision_init_val, param)
    return param


@torch.no_grad()
def initialize_whole_matrix_storage(module) -> None:
    """Redistribute initialized row shards, then construct BF16 or native MXFP8 owner storage.

    Run once after TE initialization, preserving the row-shard initializer and RNG ordering.
    Only parameter construction depends on the storage representation.
    """
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        _GTP_PARAMS,
        _gtp_attach_attrs,
    )
    from megatron.core.tensor_parallel.gtp_placements import WholeMatrixPlacement
    from megatron.core.tensor_parallel.layers import copy_tensor_model_parallel_attributes

    old_weights = list(module.weight0.weight_list)
    group = old_weights[0].group
    rows, cols = old_weights[0]._unsharded_shape
    # Experts are owner-major, so chunk r of the stack is exactly what rank r owns.
    send = torch.stack([_initial_value(weight) for weight in old_weights])
    received = torch.empty_like(send)
    torch.distributed.all_to_all_single(received, send, group=group)
    # received[source, j] holds the source rank's rows of owned expert j.
    complete = received.unflatten(0, (group.size(), -1)).transpose(0, 1).flatten(1, 2)[:, :rows]

    owned = _owned(old_weights)
    old_ids = {id(weight) for weight in old_weights}
    _GTP_PARAMS[:] = [param for param in _GTP_PARAMS if id(param) not in old_ids]
    new_weights = []
    for idx, old in enumerate(old_weights):
        is_owner = owned.start <= idx < owned.stop
        value = complete[idx - owned.start].contiguous() if is_owner else None
        param = _make_storage_parameter(old, value)
        copy_tensor_model_parallel_attributes(param, old)
        param.pad_length = 0
        param.gtp_placement = WholeMatrixPlacement()
        param.gtp_is_owner = is_owner
        param.gtp_matrix_shape = (rows, cols)
        _gtp_attach_attrs(
            param, group, is_grouped=True, expert_idx=idx, replica_group=old.gtp_replica_group
        )
        module._parameters[f"weight{idx}"] = param
        new_weights.append(param)
    new_weights[0].weight_list = new_weights


def _single_grouped_subclass(base_cls: type) -> type:
    """Cached subclass adding GTPShardedParam and whole-matrix single-grouped methods."""
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import _gtp_native_fp8_subclass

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


def initialize_whole_matrix_single_grouped_storage(module, group, pad_length, replica_group):
    """Redistribute a presharded single GroupedTensor [E, m_shard, n] into [E/G, m, n] owners."""
    from megatron.core.fp8_utils import is_grouped_mxfp8tensor
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        _gtp_attach_attrs,
        _init_gtp_runtime_attrs,
    )
    from megatron.core.tensor_parallel.gtp_placements import WholeMatrixPlacement
    from megatron.core.tensor_parallel.layers import copy_tensor_model_parallel_attributes
    from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor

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
    # received has shape [E, shard_rows, cols] where chunk r holds rank r's rows for our owned experts.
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
            param.get_high_precision_init_val = MethodType(
                lambda self: self._high_precision_init_val, param
            )
            param.clear_high_precision_init_val = MethodType(
                lambda self: setattr(self, "_high_precision_init_val", None), param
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
    param.gtp_placement = WholeMatrixPlacement()
    param.gtp_is_owner = True
    param.gtp_single_grouped = True
    param.gtp_total_num_experts = num_experts
    owned_start = group.rank() * owned_count
    param.gtp_owned_experts = (owned_start, owned_start + owned_count)
    param.gtp_matrix_shape = (num_experts, rows, cols)
    _gtp_attach_attrs(
        param, group, is_grouped=True, expert_idx=0, replica_group=replica_group
    )
    param.weight_list = [param]
    param.needs_nccl_mem = False
    module._parameters["weight"] = param
    return param


def make_whole_matrix_single_grouped_checkpoint_factory(param, expert_shards):
    """Build a ShardedTensorFactory mapping owned slices of a single GroupedTensor to per-expert keys."""
    from megatron.core.dist_checkpointing import ShardedTensor
    from megatron.core.dist_checkpointing.mapping import ShardedTensorFactory

    if not expert_shards:
        raise ValueError("expert_shards must be non-empty.")

    def _build_sharded_state_dict(tensor: torch.Tensor):
        if tensor.ndim == 1:
            # Flattened optimizer state (e.g. AdamW exp_avg/exp_avg_sq) for the k owned experts.
            num_owned = len(expert_shards)
            assert tensor.numel() % num_owned == 0, (
                f"Expected flattened single-grouped tensor ({tensor.numel()}) to divide evenly "
                f"across {num_owned} owned experts."
            )
            per_expert_numel = tensor.numel() // num_owned
            sharded = {}
            for local_idx, (_, base_sharded) in enumerate(expert_shards):
                start = local_idx * per_expert_numel
                stop = start + per_expert_numel
                expert_view = tensor[start:stop]
                sharded[base_sharded.key] = replace(
                    base_sharded,
                    data=expert_view,
                    dtype=expert_view.dtype,
                    local_shape=expert_view.shape,
                    global_shape=(base_sharded.global_shape[0], per_expert_numel)
                    if len(base_sharded.global_shape) > 1
                    else (base_sharded.global_shape[0] * per_expert_numel,),
                    global_offset=(base_sharded.global_offset[0], 0)
                    if len(base_sharded.global_offset) > 1
                    else base_sharded.global_offset,
                    axis_fragmentations=(base_sharded.axis_fragmentations[0], 1)
                    if len(base_sharded.axis_fragmentations) > 1
                    else base_sharded.axis_fragmentations,
                )
            return sharded

        if hasattr(tensor, "checkpoint_expert_views"):
            views = tensor.checkpoint_expert_views()
        elif hasattr(tensor, "split_into_quantized_tensors"):
            views = list(tensor.split_into_quantized_tensors())
        elif hasattr(tensor, "rowwise_data") and tensor.rowwise_data is not None:
            views = list(tensor.rowwise_data.view(tensor.shape).unbind(0))
        else:
            views = list(tensor.unbind(0))

        assert len(views) == len(expert_shards), (
            f"Expected {len(expert_shards)} owned expert views, got {len(views)}."
        )
        return {
            base_sharded.key: replace(base_sharded, data=view, dtype=view.dtype)
            for view, (_, base_sharded) in zip(views, expert_shards)
        }

    def _merge_sharded_state_dict(state_dict):
        loaded = [state_dict[base_sharded.key] for _, base_sharded in expert_shards]
        if loaded[0].ndim == 1:
            return torch.cat(loaded, dim=0)
        return torch.stack(loaded, dim=0)

    first_key = expert_shards[0][1].key
    return ShardedTensorFactory(
        first_key,
        param,
        _build_sharded_state_dict,
        _merge_sharded_state_dict,
        replica_id=expert_shards[0][1].replica_id,
    )


# Keep registered RS buffers stream-local so recycling needs no cross-stream waits.
_STREAM_BUFFERS: dict = collections.defaultdict(list)


def clear_whole_matrix_buffers() -> None:
    """Drop recycled stream-local RS buffers before symmetric memory pools tear down."""
    _STREAM_BUFFERS.clear()


def _buffer(shape, dtype, device, group, collective):
    """Use ordinary AG memory and recycle registered RS buffers on their issuing stream."""
    from megatron.core.tensor_parallel.gtp_symmetric_memory import (
        gtp_symm_pool_ctx,
        uses_gtp_symm_pool,
    )

    # Match row_shard's ordinary AG outputs; registering the packed AG buffer slows it down.
    if collective != "rs" or not uses_gtp_symm_pool(group, collective="rs"):
        return torch.empty(shape, dtype=dtype, device=device)
    stream = torch.cuda.current_stream(device)
    numel = int(math.prod(shape))
    key = (stream.cuda_stream, numel, dtype, group.group_name)
    free = _STREAM_BUFFERS[key]
    if free:
        flat = free.pop()
    else:
        with gtp_symm_pool_ctx(group):
            flat = torch.empty(numel, dtype=dtype, device=device)
    out = flat.view(shape)
    out._gtp_wm_key = key
    return out


def _release(*buffers):
    """Recycle registered buffers on the stream that used them; stream order protects reuse."""
    for buf in buffers:
        key = getattr(buf, "_gtp_wm_key", None)
        if key is not None:
            assert key[0] == torch.cuda.current_stream(buf.device).cuda_stream
            _STREAM_BUFFERS[key].append(buf.view(-1))


def _gather_components(tensor, *, fwd):
    """Expose dense storage or one MXFP8 orientation as contiguous byte views."""
    if hasattr(tensor, "get_metadata"):
        usage = "rowwise" if fwd else "columnwise"
        metadata = tensor.get_metadata()
        tensors = [metadata[f"{usage}_data"], metadata[f"{usage}_scale_inv"]]
    else:
        tensors = [tensor]
    return [part.view(torch.uint8).view(-1) for part in tensors]


def _gather_whole_matrix_single_grouped(weight, output, *, fwd):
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
    return [output]


def gather_whole_matrices(weights, outputs, *, fwd):
    """All-gather the expert stack into per-expert consumer views, in stream order.

    Dense tensors contribute their values; native MXFP8 contributes data and scales for
    one direction. Ownership, byte packing and collective ordering are representation-independent.
    """
    if is_whole_matrix_single_grouped(weights[0]):
        return _gather_whole_matrix_single_grouped(weights[0], outputs[0], fwd=fwd)
    group = weights[0].group
    sources = [
        part for weight in weights[_owned(weights)] for part in _gather_components(weight, fwd=fwd)
    ]
    targets = [part for out in outputs for part in _gather_components(out, fwd=fwd)]
    slot_bytes = sum(t.numel() for t in sources)
    packed = _buffer((slot_bytes * group.size(),), torch.uint8, weights[0].device, group, "ag")
    slot = packed[group.rank() * slot_bytes : (group.rank() + 1) * slot_bytes]
    torch.cat(sources, out=slot)
    torch.distributed.all_gather_into_tensor(packed, slot, group=group)
    pieces = packed.split([t.numel() for t in targets])
    torch._foreach_copy_(targets, pieces)
    _release(packed)
    return outputs


def _reduce_whole_matrix_single_grouped(weight, wgrad, output, fp32_accumulation=False):
    """Reduce-scatter a contiguous [E, m, n] wgrad into this rank's [E/G, m, n] owner slice."""
    from megatron.core.tensor_parallel.gtp_symmetric_memory import uses_gtp_symm_pool

    group = weight.group
    device = wgrad.device
    wgrad = wgrad.contiguous()
    if fp32_accumulation:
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
        return [reduced]

    if uses_gtp_symm_pool(group, collective="rs"):
        send = _buffer(wgrad.shape, wgrad.dtype, device, group, "rs")
        send.copy_(wgrad)
        reduced = _buffer(weight.shape, wgrad.dtype, device, group, "rs")
        torch.distributed.reduce_scatter_tensor(reduced, send, group=group)
        if output is None:
            output = torch.empty(weight.shape, dtype=wgrad.dtype, device=device)
        output.copy_(reduced)
        _release(send, reduced)
        return [output]

    reduced = (
        torch.empty(weight.shape, dtype=wgrad.dtype, device=device) if output is None else output
    )
    torch.distributed.reduce_scatter_tensor(reduced, wgrad, group=group)
    return [reduced]


def reduce_whole_matrices(weights, wgrads, outputs, fp32_accumulation=False):
    """Reduce-scatter the expert wgrad stack so each owner receives complete matrices.

    ``outputs`` are the per-expert result buffers (``None`` to allocate); nonowners'
    results have zero rows, matching their placeholder parameters. With
    ``fp32_accumulation`` the stack is exchanged with one all-to-all and summed locally in
    FP32 (the one-shot path ``row_shard`` uses), and the owners' results are FP32.
    """
    if is_whole_matrix_single_grouped(weights[0]):
        return _reduce_whole_matrix_single_grouped(
            weights[0], wgrads[0], outputs[0], fp32_accumulation=fp32_accumulation
        )
    group = weights[0].group
    owned = _owned(weights)
    device = wgrads[0].device
    stacked = _buffer((len(wgrads), *wgrads[0].shape), wgrads[0].dtype, device, group, "rs")
    torch.stack(wgrads, out=stacked)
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
        reduced = _buffer(shape, stacked.dtype, device, group, "rs")
        torch.distributed.reduce_scatter_tensor(reduced, stacked, group=group)
    outputs = [
        torch.empty(w.shape, dtype=reduced.dtype, device=stacked.device) if out is None else out
        for w, out in zip(weights, outputs)
    ]
    torch._foreach_copy_(outputs[owned], list(reduced.unbind(0)))
    _release(stacked, reduced)
    return outputs
