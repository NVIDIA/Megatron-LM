# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Whole-matrix storage layout for routed-expert GTP weights.

GTP normally shards every expert matrix by rows: with ``E`` local experts of shape
``[m, n]`` and ``G`` EGTP ranks, each rank stores rows ``[r*m/G, (r+1)*m/G)`` of all ``E``
matrices. The ``whole_matrix`` layout shards the expert stack ``[E, m, n]`` along the
expert axis instead: rank ``r`` stores the complete matrices of experts
``[r*k, (r+1)*k)``, ``k = E/G``, and an empty zero-row local shard for the others. Each rank
stores the same bytes as before, but every Muon matrix is now local to one rank, so the
optimizer step needs no matrix communication.

Both layouts materialize the expert stack with one all-gather and reduce its gradients
with one reduce-scatter; only the payload order differs. Prefetch chains, the buffer
cache, streams, gradient finalization and DDP readiness are unchanged.
"""

from types import MethodType

import torch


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
    value = weight.get_high_precision_init_val()
    if value is None:
        raise ValueError("whole_matrix requires preserved high-precision initial values")
    return value.to(device=weight.device)


def _make_storage_parameter(old, value):
    """Construct one full or empty local shard parameter in the original representation."""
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


def _fill_empty_local_shards_on_load(
    module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
):
    """Supply omitted empty local shards so strict checkpoint loading validates only real shards."""
    from megatron.core.tensor_parallel.gtp_api import is_gtp_empty_local_shard

    for name, param in module.named_parameters(recurse=False):
        if is_gtp_empty_local_shard(param):
            state_dict.setdefault(prefix + name, param.detach())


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
        has_local_shard = owned.start <= idx < owned.stop
        value = complete[idx - owned.start].contiguous() if has_local_shard else None
        param = _make_storage_parameter(old, value)
        copy_tensor_model_parallel_attributes(param, old)
        param.pad_length = 0
        param.gtp_placement = WholeMatrixPlacement(
            has_local_shard=has_local_shard, matrix_shape=(rows, cols)
        )
        _gtp_attach_attrs(
            param, group, is_grouped=True, expert_idx=idx, replica_group=old.gtp_replica_group
        )
        module._parameters[f"weight{idx}"] = param
        new_weights.append(param)
    new_weights[0].weight_list = new_weights
    module.register_load_state_dict_pre_hook(_fill_empty_local_shards_on_load)


def _rs_buffer(shape, dtype, device, group):
    """Recycle registered RS buffers via symmetric_wgrad_pool when enabled."""
    from megatron.core.tensor_parallel.gtp_symmetric_memory import (
        symmetric_wgrad_pool,
        uses_gtp_symm_pool,
    )

    if not uses_gtp_symm_pool(group, collective="rs"):
        return torch.empty(shape, dtype=dtype, device=device)
    return symmetric_wgrad_pool.alloc(shape, dtype, device, group)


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


def _gather_components(tensor, *, fwd):
    """Expose dense storage or one MXFP8 orientation as contiguous byte views."""
    if hasattr(tensor, "get_metadata"):
        usage = "rowwise" if fwd else "columnwise"
        metadata = tensor.get_metadata()
        tensors = [metadata[f"{usage}_data"], metadata[f"{usage}_scale_inv"]]
    else:
        tensors = [tensor]
    return [part.view(torch.uint8).view(-1) for part in tensors]


def gather_whole_matrices(weights, outputs, *, fwd):
    """All-gather the expert stack into per-expert consumer views, in stream order.

    Dense tensors contribute their values; native MXFP8 contributes data and scales for
    one direction. Ownership, byte packing and collective ordering are representation-independent.
    """
    group = weights[0].group
    sources = [
        part for weight in weights[_owned(weights)] for part in _gather_components(weight, fwd=fwd)
    ]
    targets = [part for out in outputs for part in _gather_components(out, fwd=fwd)]
    slot_bytes = sum(t.numel() for t in sources)
    # Match row_shard's ordinary AG outputs; registering the packed AG buffer slows it down.
    packed = torch.empty((slot_bytes * group.size(),), dtype=torch.uint8, device=weights[0].device)
    slot = packed[group.rank() * slot_bytes : (group.rank() + 1) * slot_bytes]
    torch.cat(sources, out=slot)
    torch.distributed.all_gather_into_tensor(packed, slot, group=group)
    pieces = packed.split([t.numel() for t in targets])
    torch._foreach_copy_(targets, pieces)
    return outputs


def reduce_whole_matrices(weights, wgrads, outputs, fp32_accumulation=False):
    """Reduce-scatter the expert wgrad stack so each owner receives complete matrices.

    ``outputs`` are the per-expert result buffers (``None`` to allocate); nonowners'
    results have zero rows, matching their empty local shard parameters. With
    ``fp32_accumulation`` the stack is exchanged with one all-to-all and summed locally in
    FP32 (the one-shot path ``row_shard`` uses), and the owners' results are FP32.
    """
    group = weights[0].group
    owned = _owned(weights)
    device = wgrads[0].device
    stacked = _rs_buffer((len(wgrads), *wgrads[0].shape), wgrads[0].dtype, device, group)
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
        reduced = _rs_buffer(shape, stacked.dtype, device, group)
        torch.distributed.reduce_scatter_tensor(reduced, stacked, group=group)
    outputs = [
        torch.empty(w.shape, dtype=reduced.dtype, device=stacked.device) if out is None else out
        for w, out in zip(weights, outputs)
    ]
    torch._foreach_copy_(outputs[owned], list(reduced.unbind(0)))
    _release(stacked, reduced)
    return outputs
