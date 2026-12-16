# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist

from megatron.core.fp8_utils import is_float8tensor, is_mxfp8tensor
from megatron.core.tensor_parallel import gtp_api
from megatron.core.transformer.module import MegatronModule

from .copy_services.base import CopyService
from .transforms import ReshardTransform, _ensure_sendable
from .utils import (
    ReshardPlan,
    TransferOp,
    get_refit_tensor_dict,
    invalidate_refit_tensor_cache,
    named_persistent_buffers,
)

logger = logging.getLogger(__name__)


def refresh_module_caches(
    dst_module: torch.nn.Module | list[torch.nn.Module] | tuple[torch.nn.Module, ...] | None,
) -> None:
    """Refresh parameter-derived caches in the destination module(s).

    Lists and tuples let external refit callers, including Megatron Bridge,
    pass virtual-pipeline model chunks directly. ``None`` is a no-op for
    send-only ranks. The ``dst_module`` parameter name remains stable for
    callers that use keyword arguments.
    """
    if dst_module is None:
        return
    roots = dst_module if isinstance(dst_module, (list, tuple)) else (dst_module,)
    for root in roots:
        for module in root.modules():
            if isinstance(module, MegatronModule):
                module.refresh_cache()


@dataclass
class _Writeback:
    """Tagged-union for what to do with a received tensor after service.run().

    Exactly one of the three kinds applies; the other fields are unused for
    that kind.  ``direct`` means the data landed in its final destination
    during recv and there's nothing to copy.  ``copy`` copies a staging
    ``recv_buffer`` into a slice of ``dst_param`` (deferring to quantized
    accumulation when the dest is quantized).  ``transform`` hands the
    received buffers to a ``ReshardTransform.finalize_recv`` call.
    """

    kind: str  # 'direct' | 'copy' | 'transform'
    recv_buffer: Optional[torch.Tensor] = None
    dst_param: Optional[torch.Tensor] = None
    dst_slice: Optional[tuple] = None
    param_name: Optional[str] = None
    recv_bufs: Optional[list[torch.Tensor]] = None


def _requires_bf16_staging(param: torch.Tensor) -> bool:
    """Return whether refit must materialize this parameter in BF16.

    Quantized source storage is dequantized before slicing for transfer. On the
    destination, updating quantized storage slice-by-slice is unsafe because
    scale blocks can cross slice boundaries, so refit assembles the complete
    local BF16 weight and quantizes it once after all receives finish.
    """
    is_gtp = gtp_api.HAVE_GTP and gtp_api.is_gtp_param(param)
    # Ordinary params retain the existing MXFP8 path. GTP also accepts TE's
    # generic quantized tensor type, which includes native NVFP4 weights.
    return is_mxfp8tensor(param) or (is_gtp and is_float8tensor(param))


def _collect_source_buffer_dtypes(
    plan: ReshardPlan, src_module: torch.nn.Module | None
) -> dict[int, torch.dtype]:
    """Map local send tasks for persistent buffers to their source dtype."""
    if src_module is None:
        return {}
    source_buffers = {name: buf.dtype for name, _, _, buf in named_persistent_buffers(src_module)}
    return {
        op.task_id: source_buffers[op.param_name]
        for op in plan.send_ops
        if op.task_id is not None and op.param_name in source_buffers
    }


def _collect_destination_receive_info(
    plan: ReshardPlan,
    dst_module: torch.nn.Module | None,
    transform: Optional[ReshardTransform] = None,
) -> dict[int, tuple[bool, torch.dtype, str]]:
    """Map local recv tasks to their canonical destination dtype."""
    dst_tensors = get_refit_tensor_dict(dst_module) if dst_module is not None else {}
    destination_buffers = (
        {name for name, _, _, _ in named_persistent_buffers(dst_module)}
        if dst_module is not None
        else set()
    )
    local_receives: dict[int, tuple[bool, torch.dtype, str]] = {}
    for op in plan.recv_ops:
        transformed = transform is not None and transform.should_transform(op.param_name)
        if op.task_id is None or transformed:
            continue
        dst_tensor = dst_tensors.get(op.param_name)
        if dst_tensor is None:
            continue
        receive_dtype = torch.bfloat16 if _requires_bf16_staging(dst_tensor) else dst_tensor.dtype
        local_receives[op.task_id] = (
            op.param_name in destination_buffers,
            receive_dtype,
            op.param_name,
        )
    return local_receives


def _resolve_refit_dtypes(gathered) -> dict[int, torch.dtype]:
    """Resolve each transfer task's dtype from all ranks."""
    source_dtype_info, destination_dtype_info = zip(*gathered)
    source_buffer_dtypes: dict[int, torch.dtype] = {}
    for rank_dtypes in source_dtype_info:
        for task_id, dtype in rank_dtypes.items():
            previous = source_buffer_dtypes.setdefault(task_id, dtype)
            if previous != dtype:
                # Safeguard for improper tasks / plans.
                raise ValueError(f"Source task {task_id} has conflicting buffer dtypes.")

    task_dtypes: dict[int, torch.dtype] = {}
    for rank_receives in destination_dtype_info:
        rank_buffer_dtypes: dict[str, torch.dtype] = {}
        for task_id, (is_buffer, receive_dtype, param_name) in rank_receives.items():
            if is_buffer:
                # For buffers, use the source dtype for the destination dtype.
                receive_dtype = source_buffer_dtypes.get(task_id, receive_dtype)
                previous_buffer_dtype = rank_buffer_dtypes.setdefault(param_name, receive_dtype)
                if previous_buffer_dtype != receive_dtype:
                    # Validate N-to-1 sends globally so every participating rank
                    # fails before any destination buffer is modified.
                    raise ValueError(f"Source shards disagree on buffer dtype for {param_name}.")
            # Track the destination dtype by task for source dtype casting.
            previous = task_dtypes.setdefault(task_id, receive_dtype)
            if previous != receive_dtype:
                # Safeguard for improper tasks / plans.
                raise ValueError(
                    f"Receive task {task_id} has conflicting wire dtypes across ranks."
                )

    return task_dtypes


def _apply_wire_dtypes(plan: ReshardPlan, task_dtypes: dict[int, torch.dtype]) -> None:
    """
    Attach each destination's resolved receive dtype to local sends.
    Used to map source and destination model dtype disparities.
    """
    for op in plan.send_ops:
        op.wire_dtype = task_dtypes.get(op.task_id)


def _apply_buffer_dtypes(
    plan: ReshardPlan, dst_module: torch.nn.Module | None, task_dtypes: dict[int, torch.dtype]
) -> None:
    """Apply resolved dtypes to local destination buffers."""
    if dst_module is None:
        return
    destination_buffers = {name for name, _, _, _ in named_persistent_buffers(dst_module)}
    buffer_dtypes: dict[str, torch.dtype] = {}
    for op in plan.recv_ops:
        if op.param_name not in destination_buffers:
            continue
        receive_dtype = task_dtypes.get(op.task_id)
        if receive_dtype is None:
            continue
        buffer_dtypes[op.param_name] = receive_dtype

    invalidated = False
    for full_name, sub, buf_name, dst_buf in named_persistent_buffers(dst_module):
        expected = buffer_dtypes.get(full_name)
        if expected is not None and dst_buf.dtype != expected:
            # Cast destination buffer dtype to expected source dtype.
            sub._buffers[buf_name] = dst_buf.to(expected)
            invalidated = True
    if invalidated:
        invalidate_refit_tensor_cache(dst_module)


def _prepare_refit_dtypes(
    plan: ReshardPlan,
    src_module: torch.nn.Module | None,
    dst_module: torch.nn.Module | None,
    group=None,
    transform: Optional[ReshardTransform] = None,
) -> None:
    """
    Synchronize the reshard dtype for model parameters and buffers between
    the source and destination models.

    Source parameters are cast to the destination parameter dtype, while
    destination buffers are cast to source buffer dtypes. (Except for
    quantized parameters that are staged and communicated unquantized.)
    Custom transforms manage their own wire format.
    """
    # Collect source and destination dtype information for reshard.
    local_dtype_info = (
        _collect_source_buffer_dtypes(plan, src_module),
        _collect_destination_receive_info(plan, dst_module, transform),
    )

    # Synchronize dtype information across all reshard ranks.
    if group is None and not dist.is_initialized():
        gathered = [local_dtype_info]
    else:
        world_size = group.size() if group is not None else dist.get_world_size()
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_dtype_info, group=group)
    task_dtypes = _resolve_refit_dtypes(gathered)

    # Cast destination buffers to source dtypes.
    _apply_buffer_dtypes(plan, dst_module, task_dtypes)
    # Set reshard dtype to the destination dtype.
    _apply_wire_dtypes(plan, task_dtypes)


def _get_quantized_accumulator(pending: dict[int, tuple], dst_param: torch.Tensor) -> torch.Tensor:
    """Get or lazily allocate the BF16 accumulation buffer for a quantized destination.

    All slices for the same dst_param land in this buffer; ``quantize_`` is
    called once after all slices have been written.
    """
    param_id = id(dst_param)
    entry = pending.get(param_id)
    if entry is None:
        has_gtp_padding = bool(
            gtp_api.HAVE_GTP
            and gtp_api.is_gtp_param(dst_param)
            and getattr(dst_param, "pad_length", 0)
        )
        # GTP padding receives no data. Zero it so uninitialized values cannot
        # distort a quantization block shared with logical weight values.
        allocate = torch.zeros if has_gtp_padding else torch.empty
        full_bf16 = allocate(dst_param.shape, dtype=torch.bfloat16, device=dst_param.device)
        entry = (dst_param, full_bf16)
        pending[param_id] = entry
    return entry[1]


def _native_gtp_load_context(module: torch.nn.Module | None, pending: dict[int, tuple]):
    """Return the special update context required by native quantized GTP params."""
    if not gtp_api.HAVE_GTP:
        return nullcontext()

    if module is None or not any(
        gtp_api.is_gtp_param(param) for param, _buffer in pending.values()
    ):
        return nullcontext()

    return gtp_api.gtp_native_fp8_load_context(module)


def _validate_execution_batches(plan: ReshardPlan) -> None:
    """Validate locally checkable invariants of a batched reshard plan."""
    if plan.num_batches < 1:
        raise ValueError(f"ReshardPlan.num_batches must be positive, got {plan.num_batches}")

    recv_batch_by_param: dict[str, int] = {}
    for op in (*plan.send_ops, *plan.recv_ops):
        if not 0 <= op.batch_id < plan.num_batches:
            raise ValueError(
                f"Transfer task_id={op.task_id} has batch_id={op.batch_id}, but the plan has "
                f"{plan.num_batches} batches"
            )
        if op.is_send:
            continue
        previous_batch = recv_batch_by_param.setdefault(op.param_name, op.batch_id)
        if previous_batch != op.batch_id:
            raise ValueError(
                f"Receive operations for {op.param_name!r} span batches "
                f"{previous_batch} and {op.batch_id}; complete parameters must stay together"
            )


def _get_execution_batches(
    plan: ReshardPlan,
) -> tuple[tuple[int, list[TransferOp], list[TransferOp]], ...]:
    """Return the plan's validated batch grouping, building it only once."""
    if plan._cached_execution_batches is None:
        _validate_execution_batches(plan)
        send_ops_by_batch: list[list[TransferOp]] = [[] for _ in range(plan.num_batches)]
        recv_ops_by_batch: list[list[TransferOp]] = [[] for _ in range(plan.num_batches)]
        for op in plan.send_ops:
            send_ops_by_batch[op.batch_id].append(op)
        for op in plan.recv_ops:
            recv_ops_by_batch[op.batch_id].append(op)
        plan._cached_execution_batches = tuple(
            (batch_id, send_ops_by_batch[batch_id], recv_ops_by_batch[batch_id])
            for batch_id in range(plan.num_batches)
        )
    return plan._cached_execution_batches


def _execute_batch(
    send_ops: list[TransferOp],
    recv_ops: list[TransferOp],
    src_params: dict[str, torch.Tensor],
    dst_params: dict[str, torch.Tensor],
    service: CopyService,
    dst_module: torch.nn.Module | None,
    transform: Optional[ReshardTransform],
    prefetch_stream: Optional[torch.cuda.Stream],
) -> bool:
    """Submit, execute, and finalize one memory-bounded operation batch."""
    # Cache dequantized BF16 views of quantized source params so that multiple
    # send ops for the same param reuse one dequant instead of repeating it.
    # Issue all dequants on a side stream and record per-param events so each
    # send op only waits on its own dequant (later dequants can overlap with
    # earlier sends' slicing on the default stream). The cache is scoped to
    # this batch so it cannot grow to the full model.
    sendable_cache: dict[str, torch.Tensor] = {}
    sendable_events: dict[str, torch.cuda.Event] = {}

    quantized_param_names: set[str] = set()
    for op in send_ops:
        if transform is not None and transform.should_transform(op.param_name):
            continue
        src_param = src_params.get(op.param_name)
        if src_param is not None and _requires_bf16_staging(src_param):
            quantized_param_names.add(op.param_name)

    if quantized_param_names:
        assert prefetch_stream is not None
        # Dequantized buffers are allocated on the prefetch stream and consumed
        # on the current stream. Order the next allocation round behind those
        # consumers so the caching allocator cannot recycle storage too early.
        # This is a device-side stream dependency, not a host synchronization.
        prefetch_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(prefetch_stream):
            for param_name in quantized_param_names:
                sendable_cache[param_name] = _ensure_sendable(src_params[param_name])
                ev = torch.cuda.Event()
                ev.record()
                sendable_events[param_name] = ev

    def get_sendable(param_name: str, param: torch.Tensor) -> torch.Tensor:
        if param_name not in sendable_cache:
            sendable_cache[param_name] = _ensure_sendable(param)
        return sendable_cache[param_name]

    for op in send_ops:
        src_param = src_params.get(op.param_name)
        if src_param is None:
            continue
        if transform is not None and transform.should_transform(op.param_name):
            tensors = transform.prepare_send(op.param_name, op.my_slice, src_param)
            for t in tensors:
                service.submit_send(t.contiguous(), op.peer_rank, task_id=op.task_id)
        else:
            ev = sendable_events.get(op.param_name)
            if ev is not None:
                torch.cuda.current_stream().wait_event(ev)
            sendable = get_sendable(op.param_name, src_param)
            src_view = sendable[op.my_slice]
            if op.wire_dtype is not None and src_view.dtype != op.wire_dtype:
                # Cast source to destination dtype to bridge dtype disparities
                # between the source and destination tensors.
                src_view = src_view.to(op.wire_dtype)
            if not src_view.is_contiguous():
                src_view = src_view.contiguous()
            service.submit_send(src_view, op.peer_rank, task_id=op.task_id)

    writebacks: list[_Writeback] = []
    # Quantized destinations are assembled in BF16 and quantized once all
    # logical slices have arrived.
    pending_quantized: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    for op in recv_ops:
        if transform is not None and transform.should_transform(op.param_name):
            recv_bufs = transform.prepare_recv(op.param_name, op.my_slice)
            for buf in recv_bufs:
                service.submit_recv(buf, op.peer_rank, task_id=op.task_id)
            writebacks.append(
                _Writeback(
                    kind='transform',
                    param_name=op.param_name,
                    dst_slice=op.my_slice,
                    recv_bufs=recv_bufs,
                )
            )
            continue

        dst_param = dst_params.get(op.param_name)
        if dst_param is None:
            continue

        dst_requires_staging = _requires_bf16_staging(dst_param)
        if dst_requires_staging:
            # Quantized parameter: recv directly into pre-allocated BF16 accumulation
            # buffer to avoid per-slice BF16 allocations.
            full_bf16 = _get_quantized_accumulator(pending_quantized, dst_param)
            accum_view = full_bf16[op.my_slice]
            if accum_view.is_contiguous():
                service.submit_recv(accum_view, op.peer_rank, task_id=op.task_id)
                writebacks.append(_Writeback(kind='direct'))
                continue
            staged_view = accum_view
        else:
            # Receive directly into a contiguous plain-tensor slice to avoid
            # allocating a separate buffer and writeback copy.
            dst_slice_view = dst_param.data[op.my_slice]
            if dst_slice_view.is_contiguous():
                service.submit_recv(dst_slice_view, op.peer_rank, task_id=op.task_id)
                writebacks.append(_Writeback(kind='direct'))
                continue
            staged_view = dst_slice_view

        # Fallback: stage into a temporary BF16 buffer (non-contiguous slice).
        recv_buffer = torch.empty_like(staged_view.contiguous())
        service.submit_recv(recv_buffer, op.peer_rank, task_id=op.task_id)
        writebacks.append(
            _Writeback(
                kind='copy', recv_buffer=recv_buffer, dst_param=dst_param, dst_slice=op.my_slice
            )
        )

    service.run()
    sendable_cache.clear()
    sendable_events.clear()

    # Write back received buffers into their destination parameter slices.
    #
    # For quantized destination params (fp8_param=true on receiver),
    # accumulate ALL BF16 slices per-param before calling quantize_() once.
    # This avoids corrupting block scales through partial updates. The planner
    # keeps all slices of a logical parameter in one batch, so its fresh BF16
    # buffer can be released before the next batch. Padded GTP rows are zeroed
    # to keep values outside the logical weight neutral during quantization.
    for i in range(len(writebacks)):
        wb = writebacks[i]
        writebacks[i] = None  # Drop reference eagerly so recv buffers can free.
        with torch.no_grad():
            if wb.kind == 'direct':
                continue
            if wb.kind == 'transform':
                assert transform is not None
                transform.finalize_recv(wb.param_name, wb.dst_slice, wb.recv_bufs)
                continue
            # 'copy' — direct buffer copy, with deferred quantization if needed.
            if _requires_bf16_staging(wb.dst_param):
                full_bf16 = _get_quantized_accumulator(pending_quantized, wb.dst_param)
                full_bf16[wb.dst_slice].copy_(wb.recv_buffer)
            else:
                wb.dst_param.data[wb.dst_slice].copy_(wb.recv_buffer)
    writebacks.clear()

    # Finalize deferred quantized param updates.
    had_quantized_staging = bool(pending_quantized)
    with _native_gtp_load_context(dst_module, pending_quantized), torch.no_grad():
        for dst_param, full_bf16 in pending_quantized.values():
            dst_param.quantize_(full_bf16)
    pending_quantized.clear()
    return had_quantized_staging


def execute_reshard_plan(
    plan: ReshardPlan,
    src_module: torch.nn.Module,
    dst_module: torch.nn.Module,
    service: CopyService,
    group=None,
    transform: Optional[ReshardTransform] = None,
) -> None:
    """
    Execute a reshard plan (built locally on each rank).
    A communication service must be provided to abstract transport.
    Expected service API: submit_send(tensor, dest_rank, task_id),
    submit_recv(tensor, src_rank, task_id), run().

    Supports None for src_module and/or dst_module to allow ranks in non-collocated mode:
    - src_module=None: Rank only receives data (destination-only)
    - dst_module=None: Rank only sends data (source-only)
    - Both provided: Rank participates in both send and recv (collocated mode)

    When *transform* is provided, parameters for which
    ``transform.should_transform(param_name)`` returns True use the
    transform's prepare_send / prepare_recv / finalize_recv methods instead
    of the default slice-and-copy logic.

    Failure semantics are deliberately non-transactional. An exception from a
    transport is propagated, but batches completed before that exception may
    already be visible in ``dst_module``; cache refresh and the final barrier
    are not run. The caller must keep the destination quiesced, discard its
    partially updated state, call ``service.close()`` (plus any backend-specific
    recovery), and retry from a known-good weight generation with a new service.
    """
    # Extract parameters and persistent buffers from models if present.
    # Persistent buffers carry training state (e.g. MoE router expert_bias)
    # and must be refit alongside parameters.  Cached on each module so the
    # named_modules() walk happens once per model, not per refit.
    _prepare_refit_dtypes(plan, src_module, dst_module, group=group, transform=transform)
    src_params = get_refit_tensor_dict(src_module) if src_module is not None else {}
    dst_params = get_refit_tensor_dict(dst_module) if dst_module is not None else {}
    _execute_reshard_plan_with_tensors(
        plan,
        src_params,
        dst_params,
        service,
        dst_module=dst_module,
        group=group,
        transform=transform,
    )


def _execute_reshard_plan_with_tensors(
    plan: ReshardPlan,
    src_params: dict[str, torch.Tensor],
    dst_params: dict[str, torch.Tensor],
    service: CopyService,
    *,
    dst_module: torch.nn.Module | None = None,
    group=None,
    transform: Optional[ReshardTransform] = None,
) -> None:
    """Execute into live destination views. Their owning process refreshes module caches."""
    service.set_plan(plan, transform=transform)
    if service.execute_plan(plan, src_params, dst_params, transform=transform):
        logger.info("Executing native reshard plan")
        torch.cuda.synchronize()
        if service.requires_process_group_barrier:
            dist.barrier(group=group)
        refresh_module_caches(dst_module)
        torch.cuda.synchronize()
        logger.info("Reshard complete")
        return

    batches: tuple[tuple[int | None, list[TransferOp], list[TransferOp]], ...]
    if service.supports_multiple_runs_per_plan and plan.num_batches > 1:
        batches = _get_execution_batches(plan)
    else:
        # NIXL registers the complete receive address map once and requires the
        # same map on later refits. The default one-batch path also avoids
        # regrouping every operation on each refit.
        batches = ((None, plan.send_ops, plan.recv_ops),)

    # _execute_batch still selects only the quantized parameters used by that
    # batch. Inspect the tensor dictionary here so large plans are not walked
    # an extra time merely to decide whether a shared prefetch stream is needed.
    prefetch_stream = (
        torch.cuda.Stream()
        if any(_requires_bf16_staging(param) for param in src_params.values())
        else None
    )

    had_quantized_staging = False
    for batch_id, send_ops, recv_ops in batches:
        batch_label = "all" if batch_id is None else f"{batch_id + 1}/{plan.num_batches}"
        logger.info(
            "Executing reshard batch %s: %d sends + %d recvs",
            batch_label,
            len(send_ops),
            len(recv_ops),
        )
        had_quantized_staging |= _execute_batch(
            send_ops,
            recv_ops,
            src_params,
            dst_params,
            service,
            dst_module,
            transform,
            prefetch_stream,
        )

    # Multiple-run services make each run visible to subsequent work on the
    # current stream. Keep the device-wide synchronization outside the loop so
    # each staging batch avoids a host sync.
    torch.cuda.synchronize()
    if service.requires_process_group_barrier:
        dist.barrier(group=group)

    refresh_module_caches(dst_module)

    # Ensure all cache-refresh copies are visible to subsequent CUDA ops (e.g.
    # CUDA graph warmup). The synchronize() above fires before cache refresh, so
    # without this second sync those copies may still be async when
    # execute_reshard_plan returns.
    torch.cuda.synchronize()

    # Release transient BF16 recv/accumulation buffers back to the CUDA driver.
    # Without this the caching allocator retains the peak allocation, which can
    # be significant for quantized destinations (one bounded batch in BF16).
    # Skip the (expensive) empty_cache walk when no staging happened.
    if had_quantized_staging:
        torch.cuda.empty_cache()

    logger.info("Reshard complete")
