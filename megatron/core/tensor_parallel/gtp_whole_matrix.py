# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Whole-matrix placement for GTP's existing parameter, cache and prefetch scheduler.

Only initialization and placement-specific collectives live here. The caller supplies
groups; neither DDP nor the optimizer determines ownership or schedules communication.
"""

import math

import torch

from megatron.core.tensor_parallel.gtp_owner_plan import (
    GTPMatrixDescriptor,
    GTPOwnerLoad,
    plan_gtp_matrix_owners,
)


def is_whole_matrix(param):
    """Whether a distributed weight uses complete-matrix owner storage."""
    return getattr(param, "gtp_storage_placement", "row_shard") == "whole_matrix"


def plan_module_owners(config, group, replica_group, shape, count, name, expert_offset=0):
    """Plan before TE allocates initial shards; use caller-supplied GTP/EP domains."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    if config.tensor_model_parallel_size != 1 or config.expert_tensor_parallel_size != 1:
        raise ValueError("whole_matrix currently requires TP=ETP=1")
    if config.pipeline_model_parallel_size != 1 or config.context_parallel_size != 1:
        raise ValueError("whole_matrix currently requires PP=CP=1")
    if group is None or group.size() < 2 or replica_group is None or replica_group.size() != 1:
        raise ValueError("whole_matrix requires EGTP>1 and one outer expert replica")
    if config.fp8_recipe != "mxfp8" or not config.fp8_param or config.fp4:
        raise ValueError("whole_matrix requires native MXFP8 parameters; NVFP4 is unsupported")
    if config.params_dtype != torch.bfloat16 or not config.bf16:
        raise ValueError("whole_matrix requires BF16 compute with native MXFP8 storage")
    if getattr(config, "cuda_graph_impl", "none") != "none" or config.recompute_granularity:
        raise ValueError("whole_matrix currently requires eager execution without recompute")
    if config.cpu_offloading or config.gtp_expert_remat_nccl_ub:
        raise ValueError("whole_matrix currently excludes CPU offload and EGTP symmetric buffers")
    if config.moe_single_grouped_weight or config.moe_single_grouped_bias:
        raise ValueError("whole_matrix requires separate expert matrices")
    if config.add_bias_linear or config.use_cpu_initialization:
        raise ValueError("whole_matrix currently requires bias-free GPU initialization")
    if not name:
        raise ValueError("whole_matrix requires the module's stable logical name")
    if any(dim % 32 for dim in shape):
        raise ValueError("whole_matrix MXFP8 dimensions must be multiples of 32")
    ranks = tuple(torch.distributed.get_process_group_ranks(group))
    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3)
    # Both FP8 orientations + compact padded scales + FP32 master/gradient/momentum.
    size = 14 * math.prod(shape) + sum(
        math.prod(quantizer.get_scale_shape(shape, columnwise=columnwise))
        for columnwise in (False, True)
    )
    matrices = [
        GTPMatrixDescriptor(
            f"{name}.weight{expert_offset + idx}", shape, ranks, size, min(shape) * math.prod(shape)
        )
        for idx in range(count)
    ]
    explicit = config.gtp_whole_matrix_owners
    if explicit is not None:
        explicit = {matrix.matrix_id: explicit[matrix.matrix_id] for matrix in matrices}
    # Reuse GTP's registry to account for previously constructed matrices, including
    # FC1 when constructing FC2. Never move an already allocated parameter.
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import _GTP_PARAMS

    loads = {rank: [0, 0, 0] for rank in ranks}
    for param in _GTP_PARAMS:
        if is_whole_matrix(param) and param.group is group:
            load = loads[param.gtp_owner_rank]
            load[0] += param.gtp_matrix_descriptor.resident_bytes
            load[1] += param.gtp_matrix_descriptor.compute_cost
            load[2] += 1
    # Construction tracks placement cost; it does not query free GPU memory or claim
    # transient compute buffers fit. The planner API also accepts hard caller budgets.
    budget = sum(load[0] for load in loads.values()) + count * size
    plan = plan_gtp_matrix_owners(
        matrices,
        dict.fromkeys(ranks, budget),
        owner_by_matrix=explicit,
        initial_loads=[GTPOwnerLoad(rank, *load) for rank, load in loads.items()],
    )
    plans = [None] * group.size()
    torch.distributed.all_gather_object(plans, plan, group=group)
    if any(other != plan for other in plans):
        raise ValueError("GTP whole-matrix owner plans differ across participating ranks")
    return plan


@torch.no_grad()
def attach_module_owners(module, plan):
    """Consolidate initialized row shards once, then retain only owner storage.

    Using the ordinary initializer preserves baseline RNG consumption and high-precision
    initial values. Construction needs one temporary gathered matrix per rank, not a
    replicated expert module. Steady-state consumer views use the existing GTP cache.
    """
    from transformer_engine.pytorch.distributed import gather_along_first_dim
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        _GTP_PARAMS,
        _gtp_attach_attrs,
        _gtp_reclass_native_fp8_shard,
    )
    from megatron.core.tensor_parallel.layers import copy_tensor_model_parallel_attributes

    entries = sorted(
        plan.assignments, key=lambda entry: int(entry.matrix.matrix_id.rsplit("weight", 1)[1])
    )
    weights = []
    for idx, entry in enumerate(entries):
        name = f"weight{idx}"
        old = getattr(module, name)
        if not isinstance(old._quantizer, MXFP8Quantizer):
            raise ValueError("whole_matrix supports only native MXFP8 expert weights")
        group = old.group
        owner = torch.distributed.get_rank() == entry.owner_rank
        q = old._gtp_gather_quantizer.copy()
        q.set_usage(rowwise=True, columnwise=True)
        full, _ = gather_along_first_dim(old, group, quantizer=q)
        full = old._strip_padding(full)
        # Preserve the BF16 initializer rather than initializing masters from lossy FP8.
        initial = old.get_high_precision_init_val()
        if initial is None:
            raise ValueError("whole_matrix requires preserved high-precision initialization")
        initial = initial.to(device=old.device)
        initial_parts = [torch.empty_like(initial) for _ in range(group.size())] if owner else None
        torch.distributed.gather(initial, initial_parts, dst=entry.owner_rank, group=group)
        if owner:
            full_initial = torch.cat(initial_parts)[: entry.matrix.shape[0]].cpu()
        else:
            # A zero-size tensor remains a TE DistributedWeight participant; no persistent
            # data, scales, master, momentum or reduced gradient are allocated here.
            full = q.make_empty((0, entry.matrix.shape[1]), dtype=old.dtype, device=old.device)
        param = torch.nn.Parameter(full)
        param = _gtp_reclass_native_fp8_shard(param)
        copy_tensor_model_parallel_attributes(param, old)
        param.pad_length = 0
        param.gtp_storage_placement = "whole_matrix"
        param.gtp_owner_rank = entry.owner_rank
        param.gtp_is_owner = owner
        param.gtp_matrix_shape = entry.matrix.shape
        param.gtp_matrix_id = entry.matrix.matrix_id
        param.gtp_matrix_descriptor = entry.matrix
        param._gtp_gradient_scale = 1.0
        if owner:
            param._high_precision_init_val = full_initial
            # TE installs these methods on the original parameter instance.
            param.get_high_precision_init_val = lambda p=param: p._high_precision_init_val
            param.clear_high_precision_init_val = lambda p=param: setattr(
                p, "_high_precision_init_val", None
            )
        _GTP_PARAMS[:] = [param for param in _GTP_PARAMS if param is not old]
        _gtp_attach_attrs(
            param, group, is_grouped=True, expert_idx=idx, replica_group=old.gtp_replica_group
        )
        module._parameters[name] = param
        weights.append(param)
    weights[0].weight_list = weights


def broadcast_weights(weights, outputs, *, fwd, async_op):
    """Broadcast TE-native data and compact scales into existing GTP consumer views."""
    group = weights[0].group
    by_owner = {rank: [] for rank in torch.distributed.get_process_group_ranks(group)}
    direction = "rowwise" if fwd else "columnwise"
    for param, output in zip(weights, outputs):
        destination = output.get_metadata()
        source = param.get_metadata() if param.gtp_is_owner else None
        for suffix in ("data", "scale_inv"):
            key = f"{direction}_{suffix}"
            by_owner[param.gtp_owner_rank].append(
                (destination[key], source[key] if source is not None else None)
            )
    byte_counts = [sum(dst.numel() for dst, _ in items) for items in by_owner.values()]
    if (
        byte_counts[0] > 0
        and len(set(byte_counts)) == 1
        and all(
            dst.dtype == torch.uint8 and dst.is_contiguous()
            for items in by_owner.values()
            for dst, _ in items
        )
    ):
        # Equal owner payloads need one collective, irrespective of matrix boundaries.
        # Packing is local to this existing prefetch group, not a model-level bucket.
        local = torch.cat([src.reshape(-1) for _, src in by_owner[torch.distributed.get_rank()]])
        gathered = torch.empty(local.numel() * group.size(), dtype=local.dtype, device=local.device)
        handle = torch.distributed.all_gather_into_tensor(
            gathered, local, group=group, async_op=async_op
        )
        destinations, sources = [], []
        offset = 0
        for items in by_owner.values():
            for dst, _ in items:
                destinations.append(dst)
                sources.append(gathered[offset : offset + dst.numel()].view_as(dst))
                offset += dst.numel()
        work = _OwnerTransportWork([handle], (local, gathered), (destinations, sources))
        if not async_op:
            work.wait()
        return outputs, work
    # Copies must precede the group: NCCL launches at context exit, and cannot
    # order an intervening copy against a collective on its private stream.
    for items in by_owner.values():
        for dst, src in items:
            if src is not None:
                dst.copy_(src)
    with torch.distributed._coalescing_manager(
        group=group, device=weights[0].device, async_ops=async_op
    ) as work:
        for owner, items in by_owner.items():
            for dst, _ in items:
                torch.distributed.broadcast(dst, src=owner, group=group, async_op=True)
    return outputs, _OwnerTransportWork([work] if async_op else [])


class _OwnerTransportWork:
    """Finish owner transport and retain scratch until the consumer stream is ready."""

    def __init__(self, handles, sends=(), copies=()):
        self.handles, self.sends, self.copies = handles, sends, copies

    def wait(self):
        """Complete transport on the caller stream and retire temporary inputs."""
        for handle in self.handles:
            if handle is not None:
                handle.wait()
        if self.copies:
            torch._foreach_copy_(*self.copies)
        for send in self.sends:
            send.record_stream(torch.cuda.current_stream())
        self.handles, self.sends, self.copies = (), (), ()


def reduce_gradients(anchor, wgrads, async_op):
    """SUM in FP32 to each owner; retain GTP's cache, streams and finalization."""
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        GTP_CONFIG,
        get_global_GTP_cache,
        get_rs_stream,
    )

    wgrads, release_bufs = anchor._prepare_wgrad_reduce_scatter_inputs(wgrads)
    stream = (
        get_rs_stream(anchor.chain_id, anchor.group) if async_op else torch.cuda.current_stream()
    )
    stream.wait_stream(torch.cuda.current_stream())
    outputs, sends = [], []
    cache = get_global_GTP_cache()
    with torch.cuda.stream(stream):
        for param, grad in zip(anchor._weights, wgrads):
            if async_op:
                if param._rs_ticket is None:
                    param._rs_ticket = cache.reserve(
                        param, torch.float32, fwd=False, reduce_scatter=True
                    )
                output = cache.get(param._rs_ticket)
            else:
                output = torch.empty_like(param.main_grad)
            if param.gtp_is_owner:
                # Reduce directly into the owner's cache, avoiding a second full
                # FP32 matrix and a deferred copy after communication.
                send = output.copy_(grad)
            else:
                # Prepared scratch remains live until GTP finalizes this work.
                # As on the row-sharded path, its contents may be scaled in place.
                send = grad.to(dtype=torch.float32)
            scale = param._gtp_gradient_scale
            if not GTP_CONFIG.calculate_per_token_loss:
                scale /= param.group.size()
            send.mul_(scale)
            grad.record_stream(stream)
            outputs.append(output)
            sends.append(send)
        with torch.distributed._coalescing_manager(
            group=anchor.group, device=anchor.device, async_ops=True
        ) as collective:
            for param, send in zip(anchor._weights, sends):
                torch.distributed.reduce(
                    send, dst=param.gtp_owner_rank, group=anchor.group, async_op=True
                )
        work = _OwnerTransportWork([collective], sends)
        if not async_op:
            work.wait()
    return outputs, work if async_op else None, release_bufs
