# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
from __future__ import annotations

import dataclasses
import logging
import math
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from megatron.core.utils import unwrap_model

from .shard_planner import plan_sharded_transfer
from .utils import (
    _EXPERT_PARAM_RE,
    ParameterMetadata,
    ReshardPlan,
    ShardingDescriptor,
    TensorReshardSpec,
    TransferOp,
    _build_layer_module_prefix_map,
    _get_rank_in_group,
    extract_param_metadata,
    named_refit_tensors,
    select_src_metadata_balanced,
)

logger = logging.getLogger(__name__)

# Default number of logical parameters per lockstep execution batch, for copy
# services that support multiple runs per plan (currently NCCL). Submitting the
# whole model as one ncclGroup deadlocks NCCL once the group is large enough to
# be split into several kernel plans (https://github.com/pytorch/pytorch/issues/174288),
# so the transfer is issued in small, globally agreed batches instead. Override
# with MEGATRON_REFIT_MAX_PARAMS_PER_BATCH; 0 disables the cap.
DEFAULT_MAX_PARAMS_PER_BATCH = 32


@dataclass(frozen=True)
class _NativeParameterPart:
    global_shape: tuple[int, ...]
    src_local_shape: tuple[int, ...]
    dst_local_shape: tuple[int, ...]
    src_slice: tuple[slice, ...] | None
    dst_slice: tuple[slice, ...] | None


def _find_source_metadata(
    src_param_metadata: dict[str, list[ParameterMetadata]], resolved_name: str
) -> list[ParameterMetadata] | None:
    """Find source metadata, including the tied-output embedding alias."""
    src_meta_list = src_param_metadata.get(resolved_name)
    if not src_meta_list and resolved_name.endswith("output_layer.weight"):
        prefix = resolved_name.removesuffix("output_layer.weight")
        for suffix in ("embedding.word_embeddings.weight", "word_embeddings.weight"):
            embedding_name = prefix + suffix
            src_meta_list = src_param_metadata.get(embedding_name)
            if src_meta_list:
                break
    return src_meta_list


def _sort_ops_by_dst_offset(ops, dim):
    """Sort transfer ops by destination offset on the sharded dimension."""
    ops.sort(key=lambda op: op[2][dim].start if isinstance(op[2][dim], slice) else 0)


def _build_descriptors_for_param(
    src_metadata: ParameterMetadata, dst_metadata: ParameterMetadata
) -> list[ShardingDescriptor]:
    """Construct sharding descriptors (currently TP) for this parameter based on actual layout.
    Guard TP descriptor with size conservation so we don't mis-classify replicated tensors.
    """
    descriptors: list[ShardingDescriptor] = []

    # TP descriptor: allow when either side participates in TP
    if src_metadata.is_tp or dst_metadata.is_tp:
        # Prefer destination partition_dim, else source
        tp_dim = dst_metadata.partition_dim if dst_metadata.is_tp else src_metadata.partition_dim
        src_tp_ranks = src_metadata.tensor_parallel_group_ranks
        dst_tp_ranks = dst_metadata.tensor_parallel_group_ranks
        if src_tp_ranks is None or dst_tp_ranks is None:
            # Not enough context to build TP descriptor
            return descriptors
        src_stride = src_metadata.partition_stride if src_metadata.is_tp else 1
        dst_stride = dst_metadata.partition_stride if dst_metadata.is_tp else 1

        # Size conservation check on partition dim
        src_world = len(src_tp_ranks)
        dst_world = len(dst_tp_ranks)
        src_local = src_metadata.shape[tp_dim]
        dst_local = dst_metadata.shape[tp_dim]
        if src_world * src_local != dst_world * dst_local:
            raise RuntimeError(
                f"Cannot build TP descriptor for {dst_metadata.name} dim{tp_dim}: "
                f"src_world*src_local={src_world}*{src_local} != {dst_world}*{dst_local}. "
                "This usually means the param is marked TP but is effectively replicated on that "
                "dim or partition_dim/metadata is inconsistent between source and destination."
            )

        descriptors.append(
            ShardingDescriptor(
                name="tp",
                dim=tp_dim,
                src_stride=src_stride,
                dst_stride=dst_stride,
                src_dim_ranks=src_tp_ranks,
                dst_dim_ranks=dst_tp_ranks,
            )
        )
    return descriptors


def _emit_lcm_block_ops(
    *,
    param_name: str,
    src_shape: tuple[int, ...],
    dst_shape: tuple[int, ...],
    dim: int,
    src_world: int,
    dst_world: int,
    src_stride: int,
    dst_stride: int,
    full_block_len: int,
    dst_local_rank: int,
    src_dim_ranks: list[int],
    src_block_offset: int,
    dst_block_offset: int,
    block_label: str,
    ops: list,
) -> None:
    """Emit (src_rank, src_slice, dst_slice) ops for one LCM-tiled block.

    Used both by the single-block stride-aware TP planner and by the
    per-block loop of the block-interleaved planner.
    """
    Ns = src_world * max(1, src_stride)
    Nd = dst_world * max(1, dst_stride)
    L = math.lcm(Ns, Nd)
    if full_block_len % L != 0:
        raise RuntimeError(
            f"{param_name}: {block_label} length {full_block_len} not divisible by LCM {L} "
            f"(Ns={Ns}, Nd={Nd})"
        )
    unit = full_block_len // L
    cps = L // Ns
    cpd = L // Nd
    seg_src = cps * unit
    seg_dst = cpd * unit

    for k in range(max(1, dst_stride)):
        g_dst_seg = dst_local_rank + k * dst_world
        for off in range(cpd):
            g_micro = g_dst_seg * cpd + off
            s_idx = g_micro // cps
            in_seg = g_micro % cps
            src_global_rank = src_dim_ranks[s_idx % src_world]
            src_local_seg_idx = s_idx // src_world
            src_start = src_block_offset + src_local_seg_idx * seg_src + in_seg * unit
            dst_start = dst_block_offset + k * seg_dst + off * unit
            src_slice = [slice(None)] * len(src_shape)
            dst_slice = [slice(None)] * len(dst_shape)
            src_slice[dim] = slice(src_start, src_start + unit)
            dst_slice[dim] = slice(dst_start, dst_start + unit)
            ops.append((src_global_rank, tuple(src_slice), tuple(dst_slice)))


def _tp_block_layout(
    param_name: str,
    src_metadata: ParameterMetadata,
    dst_metadata: ParameterMetadata,
    descriptor: ShardingDescriptor,
    src_shape: tuple[int, ...],
    dst_shape: tuple[int, ...],
) -> list[tuple[int, int, int, int, int, str]]:
    """Compute the per-block layout for a TP transfer.

    Returns a list of ``(src_offset, dst_offset, full_block_len, src_stride,
    dst_stride, label)`` tuples that the LCM micro-tiler iterates.

    - Plain TP (no ``partition_sizes``): single block covering the full
      partition dim with the descriptor's strides.
    - Block-interleaved TP (``partition_sizes`` present, e.g. Mamba ``in_proj``):
      one block per packed component, each independently sharded with stride=1.
    """
    d = descriptor
    dim = d.dim
    src_world = len(d.src_dim_ranks)
    dst_world = len(d.dst_dim_ranks)
    src_sizes = src_metadata.partition_sizes
    dst_sizes = dst_metadata.partition_sizes

    if src_sizes is None and dst_sizes is None:
        src_local = src_shape[dim]
        dst_local = dst_shape[dim]
        if src_world * src_local != dst_world * dst_local:
            raise RuntimeError(
                f"{param_name}: size mismatch on TP dim{dim} "
                f"(src_world={src_world}, src_local={src_local}, "
                f"dst_world={dst_world}, dst_local={dst_local})"
            )
        return [(0, 0, dst_local * dst_world, d.src_stride, d.dst_stride, f"TP dim{dim}")]

    if src_sizes is not None:
        num_blocks = len(src_sizes)
        full_sizes = [s * src_world for s in src_sizes]
    else:
        num_blocks = len(dst_sizes)
        full_sizes = [s * dst_world for s in dst_sizes]
    if src_sizes is None:
        src_sizes = [f // src_world for f in full_sizes]
    if dst_sizes is None:
        dst_sizes = [f // dst_world for f in full_sizes]

    blocks: list[tuple[int, int, int, int, int, str]] = []
    src_off = 0
    dst_off = 0
    for i in range(num_blocks):
        if src_sizes[i] * src_world != dst_sizes[i] * dst_world:
            raise RuntimeError(
                f"{param_name}: block {i} size mismatch: "
                f"src_sizes[{i}]={src_sizes[i]}*{src_world} != "
                f"dst_sizes[{i}]={dst_sizes[i]}*{dst_world}"
            )
        blocks.append((src_off, dst_off, full_sizes[i], 1, 1, f"block {i}"))
        src_off += src_sizes[i]
        dst_off += dst_sizes[i]
    return blocks


def _plan_tp(
    param_name: str,
    src_metadata: ParameterMetadata,
    dst_metadata: ParameterMetadata,
    descriptors: list[ShardingDescriptor],
    my_global_rank: int,
) -> list[tuple[int, tuple[slice, ...], tuple[slice, ...]]]:
    """Plan TP transfers via LCM tiling, supporting both plain and block-interleaved TP.

    The block layout is derived once by ``_tp_block_layout`` — the inner
    LCM micro-tile math (``_emit_lcm_block_ops``) is identical for both cases,
    so the single-block plain-TP path is just a special case of the
    multi-block partitioned path.
    """
    if not descriptors:
        return []
    if len(descriptors) != 1 or descriptors[0].name != "tp":
        raise NotImplementedError(f"{param_name}: _plan_tp supports TP-only (one descriptor)")
    d = descriptors[0]
    if my_global_rank not in d.dst_dim_ranks:
        return []

    src_shape = tuple(src_metadata.shape)
    dst_shape = tuple(dst_metadata.shape)
    src_world = len(d.src_dim_ranks)
    dst_world = len(d.dst_dim_ranks)
    dst_local_rank = _get_rank_in_group(my_global_rank, d.dst_dim_ranks)

    blocks = _tp_block_layout(param_name, src_metadata, dst_metadata, d, src_shape, dst_shape)

    ops: list[tuple[int, tuple[slice, ...], tuple[slice, ...]]] = []
    for src_off, dst_off, full_len, src_stride, dst_stride, label in blocks:
        _emit_lcm_block_ops(
            param_name=param_name,
            src_shape=src_shape,
            dst_shape=dst_shape,
            dim=d.dim,
            src_world=src_world,
            dst_world=dst_world,
            src_stride=src_stride,
            dst_stride=dst_stride,
            full_block_len=full_len,
            dst_local_rank=dst_local_rank,
            src_dim_ranks=d.src_dim_ranks,
            src_block_offset=src_off,
            dst_block_offset=dst_off,
            block_label=label,
            ops=ops,
        )
    _sort_ops_by_dst_offset(ops, d.dim)
    return ops


def _finalize_dp_transfers(
    param_name: str,
    src_metadata: ParameterMetadata,
    dst_metadata: ParameterMetadata,
    my_global_rank: int,
) -> list[tuple[int, tuple[slice, ...], tuple[slice, ...]]]:
    """Return receiver-side transfer for a parameter that is not TP-sharded.

    This is reached when we cannot build a TP sharding descriptor for the parameter
    (i.e., it is effectively replicated with respect to sharding).  We use this when the
    destination and source mode have no TP or the parameter is replicted on all ranks
    such as layernorm. If the source and destination DP groups match, we return a local
    full-tensor copy; otherwise we pick a source rank from the source DP group in a
    deterministic round-robin manner based on the receiver's global rank for better load
    distribution.
    """
    dst_dp_ranks = dst_metadata.data_parallel_group_ranks
    src_dp_ranks = src_metadata.data_parallel_group_ranks
    if my_global_rank not in dst_dp_ranks:
        return []

    dst_shape = dst_metadata.shape

    # Same DP layout - local copy (only if this rank has the source parameter)
    if src_dp_ranks == dst_dp_ranks and my_global_rank in src_dp_ranks:
        full_slice = tuple(slice(None) for _ in range(len(dst_shape)))
        return [(my_global_rank, full_slice, full_slice)]

    # Use the owner of the metadata picked by select_src_metadata_balanced.
    # That selection already handles DP round-robin and non-collocated cases
    # (where some src DP ranks don't actually own the source model).
    full_slice = tuple(slice(None) for _ in range(len(dst_shape)))
    return [(src_metadata.owner_rank, full_slice, full_slice)]


def _determine_source_ranks_for_dst_param(
    param_name: str,
    src_metadata: ParameterMetadata,
    dst_metadata: ParameterMetadata,
    my_global_rank: int,
) -> list[tuple[int, tuple[slice, ...], tuple[slice, ...]]]:
    """Route to dimension-specific planner based on parameter sharding type."""

    # Regular TP/DP planning with EP-resolved metadata.  _plan_tp handles both
    # plain TP and block-interleaved TP (partition_sizes-driven) layouts.
    descriptors = _build_descriptors_for_param(src_metadata=src_metadata, dst_metadata=dst_metadata)
    if descriptors:
        return _plan_tp(
            param_name=param_name,
            src_metadata=src_metadata,
            dst_metadata=dst_metadata,
            descriptors=descriptors,
            my_global_rank=my_global_rank,
        )
    # DP / replicated fallback
    return _finalize_dp_transfers(param_name, src_metadata, dst_metadata, my_global_rank)


def _iter_global_transfer_ops(
    dst_param_metadata_by_rank: dict[int, dict[str, ParameterMetadata]],
    src_param_metadata: dict[str, list[ParameterMetadata]],
):
    """Yield the whole reshard schedule in a deterministic order.

    The iteration order (dst rank ascending, then that rank's dst params in
    gathered order, then per-source sub-ops) depends only on the rosters, so
    replaying this on any rank produces the same sequence and assigns the same
    task_id to the same transfer. That's what lets each rank build its own
    send/recv ops while sender and receiver still agree on task_id.

    Ranks are taken from the roster keys rather than range(world_size), so a
    sparse or growing rank set (nodes added later) rebuilds identically.

    Yields (task_id, dst_rank, src_rank, src_slice, dst_slice, src_metadata,
    dst_metadata). PP is handled implicitly: each rank contributes metadata only
    for the params it owns, and any source holding the same resolved_name can
    serve as sender (with DP balancing).
    """
    # Shared between a send and its recv; NVSHMEM builds a schedule from it and
    # local copies match on it.
    next_task_id = 0
    for dst_rank in sorted(dst_param_metadata_by_rank):
        dst_rank_params = dst_param_metadata_by_rank[dst_rank]
        for resolved_name, dst_metadata in dst_rank_params.items():
            src_meta_list = _find_source_metadata(src_param_metadata, resolved_name)
            if not src_meta_list:
                raise RuntimeError(
                    f"Destination parameter '{resolved_name}' on rank {dst_rank} "
                    "not found in source model."
                )
            # Choose a representative source metadata with DP round-robin balancing.
            src_metadata = select_src_metadata_balanced(src_meta_list, dst_metadata, dst_rank)
            if dst_metadata.is_gtp or any(metadata.is_gtp for metadata in src_meta_list):
                # A GTP shard is an additional dim-0 partition layered on top
                # of the TP layout. Plan in logical global coordinates so TP,
                # packed parameters, GTP padding, and their combinations compose.
                sources = plan_sharded_transfer(
                    resolved_name, src_meta_list, src_metadata, dst_metadata
                )
            else:
                # Preserve the established TP/DP lowering for non-GTP models.
                sources = _determine_source_ranks_for_dst_param(
                    resolved_name, src_metadata, dst_metadata, dst_rank
                )
            for src_rank, src_slice, dst_slice in sources:
                task_id = next_task_id
                next_task_id += 1
                yield task_id, dst_rank, src_rank, src_slice, dst_slice, src_metadata, dst_metadata


def _build_execution_batch_ids(
    dst_param_metadata_by_rank: dict[int, dict[str, ParameterMetadata]],
    src_param_metadata: dict[str, list[ParameterMetadata]],
    max_batch_bytes: int | None = None,
) -> tuple[dict[str, int], int]:
    """Assign complete logical parameters to deterministic memory-bounded batches.

    The planner is replayed from the same global metadata roster on every rank,
    so these IDs let the generic executor call ``CopyService.run()`` in lockstep
    without another collective. Source and destination bytes are accumulated per
    rank; starting a new batch when any rank would cross the soft limit bounds
    both sender-side dequantization and receiver-side staging. All replicas and
    shards of one resolved parameter stay in one batch. ``None`` disables the byte
    limit; batches are then bounded only by the per-batch parameter cap
    (``DEFAULT_MAX_PARAMS_PER_BATCH`` / ``MEGATRON_REFIT_MAX_PARAMS_PER_BATCH``), which
    keeps every rank's NCCL P2P group small enough to stay in a single kernel plan.
    """
    parameter_order: list[str] = []
    destination_bytes: dict[str, dict[int, int]] = {}
    for dst_rank in sorted(dst_param_metadata_by_rank):
        for resolved_name, metadata in dst_param_metadata_by_rank[dst_rank].items():
            if resolved_name not in destination_bytes:
                parameter_order.append(resolved_name)
                destination_bytes[resolved_name] = {}
            # MXFP8 tensors are materialized/received as logical BF16 by the
            # generic executor, so their one-byte physical element size would
            # underestimate transient memory. Plain wider dtypes keep their
            # actual element size.
            tensor_bytes = math.prod(metadata.shape) * max(metadata.element_size, 2)
            destination_bytes[resolved_name][metadata.owner_rank] = max(
                destination_bytes[resolved_name].get(metadata.owner_rank, 0), tensor_bytes
            )

    # Cap on logical parameters per batch. A byte budget alone can still pack
    # thousands of small tensors (norm weights, biases, router expert_bias) into
    # one batch_isend_irecv; NCCL splits such large groups into kernel plans at
    # rank-dependent points, and matching sends/recvs that land in different plans
    # deadlock (https://github.com/pytorch/pytorch/issues/174288). Every rank
    # evaluates this from the same roster and environment, so batches agree.
    max_batch_params_env = os.environ.get("MEGATRON_REFIT_MAX_PARAMS_PER_BATCH")
    max_batch_params: int | None = (
        int(max_batch_params_env) if max_batch_params_env else DEFAULT_MAX_PARAMS_PER_BATCH
    )
    if max_batch_params <= 0:
        max_batch_params = None

    if max_batch_bytes is None and max_batch_params is None:
        return {resolved_name: 0 for resolved_name in parameter_order}, 1
    if max_batch_bytes is not None and max_batch_bytes <= 0:
        raise ValueError("max_batch_bytes must be positive or None")
    byte_limit = float("inf") if max_batch_bytes is None else max_batch_bytes

    source_bytes: dict[str, dict[int, int]] = {}
    for resolved_name in parameter_order:
        rank_bytes: dict[int, int] = {}
        for metadata in _find_source_metadata(src_param_metadata, resolved_name) or ():
            tensor_bytes = math.prod(metadata.shape) * max(metadata.element_size, 2)
            rank_bytes[metadata.owner_rank] = max(
                rank_bytes.get(metadata.owner_rank, 0), tensor_bytes
            )
        source_bytes[resolved_name] = rank_bytes

    batch_ids: dict[str, int] = {}
    batch_id = 0
    current_rank_bytes: dict[int, int] = {}
    current_params = 0
    for resolved_name in parameter_order:
        parameter_rank_bytes = dict(source_bytes[resolved_name])
        for rank, tensor_bytes in destination_bytes[resolved_name].items():
            parameter_rank_bytes[rank] = parameter_rank_bytes.get(rank, 0) + tensor_bytes

        over_bytes = any(
            current_rank_bytes.get(rank, 0) + tensor_bytes > byte_limit
            for rank, tensor_bytes in parameter_rank_bytes.items()
        )
        over_params = max_batch_params is not None and current_params >= max_batch_params
        if current_rank_bytes and (over_bytes or over_params):
            batch_id += 1
            current_rank_bytes.clear()
            current_params = 0

        batch_ids[resolved_name] = batch_id
        current_params += 1
        for rank, tensor_bytes in parameter_rank_bytes.items():
            current_rank_bytes[rank] = current_rank_bytes.get(rank, 0) + tensor_bytes

    return batch_ids, batch_id + 1 if batch_ids else 1


def tensor_mesh(metadata: ParameterMetadata) -> tuple[int, ...]:
    """Return the TP mesh that owns a local parameter shard or replica."""
    ranks = metadata.tensor_parallel_group_ranks
    return tuple(ranks) if ranks else (metadata.owner_rank,)


def global_shape_for_mesh(metadata: ParameterMetadata, mesh: tuple[int, ...]) -> tuple[int, ...]:
    """Reconstruct the global tensor shape from one TP shard's metadata and its mesh."""
    shape = list(metadata.shape)
    if metadata.is_tp:
        shape[metadata.partition_dim] *= len(mesh)
    return tuple(shape)


def _strided_as_packed(metadata: ParameterMetadata) -> ParameterMetadata:
    """Describe a strided TP shard (e.g. GLU fc1, stride 2) as equal packed components.

    With ``partition_stride=s`` each TP rank stores ``s`` equal blocks along the
    partition dim, block ``j`` being the rank's shard of global component ``j``
    (for GLU: ``[gate_i; up_i]``). That is exactly the packed layout described by
    ``partition_sizes=[local/s] * s``, which native resharding already handles.
    """
    stride = metadata.partition_stride
    if stride <= 1 or metadata.partition_sizes is not None:
        return metadata
    local = metadata.shape[metadata.partition_dim]
    if local % stride:
        return metadata
    return dataclasses.replace(
        metadata, partition_stride=1, partition_sizes=[local // stride] * stride
    )


def validate_native_mesh_metadata(
    resolved_name: str,
    side: str,
    mesh: tuple[int, ...],
    metadata_by_rank: dict[int, ParameterMetadata],
) -> str | None:
    """Return why a parameter mesh cannot use whole-tensor native resharding."""
    if not mesh:
        return f"{resolved_name}: {side} TP mesh is empty"
    if set(metadata_by_rank) != set(mesh):
        missing = sorted(set(mesh) - set(metadata_by_rank))
        extra = sorted(set(metadata_by_rank) - set(mesh))
        return (
            f"{resolved_name}: {side} TP metadata does not cover its mesh "
            f"(missing={missing}, extra={extra})"
        )

    first = metadata_by_rank[mesh[0]]
    for rank in mesh:
        metadata = metadata_by_rank[rank]
        if tuple(metadata.shape) != tuple(first.shape):
            return f"{resolved_name}: {side} TP ranks have different local shapes"
        if metadata.dtype != first.dtype:
            return f"{resolved_name}: {side} TP ranks have different dtypes"
        if metadata.is_tp != first.is_tp:
            return f"{resolved_name}: {side} TP ranks disagree on sharding"
        if metadata.is_tp and metadata.partition_dim != first.partition_dim:
            return f"{resolved_name}: {side} TP ranks disagree on the shard dimension"
        if metadata.partition_sizes != first.partition_sizes:
            return f"{resolved_name}: {side} TP ranks disagree on packed component sizes"
        if metadata.partition_stride != 1:
            return f"{resolved_name}: partition_stride={metadata.partition_stride} is unsupported"
    return None


def _native_parameter_parts(
    resolved_name: str,
    src_metadata: ParameterMetadata,
    dst_metadata: ParameterMetadata,
    src_mesh: tuple[int, ...],
    dst_mesh: tuple[int, ...],
) -> tuple[list[_NativeParameterPart] | None, str | None]:
    """Split a packed TP parameter into regular tensors for native resharding.

    Mamba-style projections concatenate several components that are each
    independently TP-sharded. The concatenation itself is not a regular
    sharded tensor, but each component is. Plain parameters remain a single
    full-tensor part.
    """
    src_global_shape = global_shape_for_mesh(src_metadata, src_mesh)
    dst_global_shape = global_shape_for_mesh(dst_metadata, dst_mesh)
    src_sizes = src_metadata.partition_sizes
    dst_sizes = dst_metadata.partition_sizes
    if src_sizes is None and dst_sizes is None:
        if src_global_shape != dst_global_shape:
            return None, (
                f"{resolved_name}: source global shape {src_global_shape} does not match "
                f"destination global shape {dst_global_shape}"
            )
        return [
            _NativeParameterPart(
                global_shape=src_global_shape,
                src_local_shape=tuple(src_metadata.shape),
                dst_local_shape=tuple(dst_metadata.shape),
                src_slice=None,
                dst_slice=None,
            )
        ], None

    partition_dim = (
        src_metadata.partition_dim
        if src_sizes is not None or src_metadata.is_tp
        else dst_metadata.partition_dim
    )
    if (src_sizes is not None or src_metadata.is_tp) and (
        dst_sizes is not None or dst_metadata.is_tp
    ):
        if src_metadata.partition_dim != dst_metadata.partition_dim:
            return None, (
                f"{resolved_name}: packed source and destination use different partition "
                "dimensions"
            )

    src_shards = len(src_mesh) if src_metadata.is_tp else 1
    dst_shards = len(dst_mesh) if dst_metadata.is_tp else 1
    if src_sizes is not None:
        full_sizes = [size * src_shards for size in src_sizes]
    else:
        full_sizes = [size * dst_shards for size in dst_sizes]
    if src_sizes is None:
        if any(size % src_shards for size in full_sizes):
            return None, f"{resolved_name}: packed source component is not TP-divisible"
        src_sizes = [size // src_shards for size in full_sizes]
    if dst_sizes is None:
        if any(size % dst_shards for size in full_sizes):
            return None, f"{resolved_name}: packed destination component is not TP-divisible"
        dst_sizes = [size // dst_shards for size in full_sizes]
    if len(src_sizes) != len(dst_sizes):
        return None, f"{resolved_name}: source and destination packed component counts differ"
    for index, (src_size, dst_size, full_size) in enumerate(zip(src_sizes, dst_sizes, full_sizes)):
        if src_size * src_shards != full_size or dst_size * dst_shards != full_size:
            return None, f"{resolved_name}: packed component {index} has inconsistent TP sizes"
    if sum(src_sizes) != src_metadata.shape[partition_dim]:
        return None, f"{resolved_name}: source packed component sizes do not match its shape"
    if sum(dst_sizes) != dst_metadata.shape[partition_dim]:
        return None, f"{resolved_name}: destination packed component sizes do not match its shape"

    src_other_shape = list(src_global_shape)
    dst_other_shape = list(dst_global_shape)
    src_other_shape[partition_dim] = dst_other_shape[partition_dim] = 0
    if src_other_shape != dst_other_shape or sum(full_sizes) != src_global_shape[partition_dim]:
        return None, f"{resolved_name}: source and destination packed shapes do not match"
    if sum(full_sizes) != dst_global_shape[partition_dim]:
        return None, f"{resolved_name}: source and destination packed shapes do not match"

    parts = []
    src_offset = 0
    dst_offset = 0
    for src_size, dst_size, full_size in zip(src_sizes, dst_sizes, full_sizes):
        global_shape = list(src_global_shape)
        src_local_shape = list(src_metadata.shape)
        dst_local_shape = list(dst_metadata.shape)
        global_shape[partition_dim] = full_size
        src_local_shape[partition_dim] = src_size
        dst_local_shape[partition_dim] = dst_size
        src_slice = [slice(None)] * len(src_metadata.shape)
        dst_slice = [slice(None)] * len(dst_metadata.shape)
        src_slice[partition_dim] = slice(src_offset, src_offset + src_size)
        dst_slice[partition_dim] = slice(dst_offset, dst_offset + dst_size)
        parts.append(
            _NativeParameterPart(
                global_shape=tuple(global_shape),
                src_local_shape=tuple(src_local_shape),
                dst_local_shape=tuple(dst_local_shape),
                src_slice=tuple(src_slice),
                dst_slice=tuple(dst_slice),
            )
        )
        src_offset += src_size
        dst_offset += dst_size
    return parts, None


_STACK_EXPERTS_ENV = "MEGATRON_NCCL_M2N_STACK_EXPERTS"


def _expert_family(resolved_name: str) -> str:
    """``...experts.linear_fc1.weight17`` -> ``...experts.linear_fc1.weight``."""
    head, _, tail = resolved_name.rpartition('.')
    m = _EXPERT_PARAM_RE.match(tail)
    if m is None:
        return resolved_name
    return f"{head}.{m.group(1)}" if head else m.group(1)


def _is_stackable_expert(metadata: ParameterMetadata) -> bool:
    """A per-expert, non-TP-sharded (ETP=1), unpacked, unstrided EP parameter."""
    return (
        metadata.is_ep
        and metadata.global_expert_index is not None
        and bool(metadata.expert_parallel_group_ranks)
        and tensor_mesh(metadata) == (metadata.owner_rank,)
        and metadata.partition_sizes is None
        and metadata.partition_stride == 1
        and not metadata.is_gtp
    )


def _local_stack_names(
    ep_ranks: tuple[int, ...],
    by_expert: dict[int, ParameterMetadata],
    experts_per_rank: int,
    rank: int,
) -> tuple[str, ...] | None:
    """Local parameter names of ``rank``'s experts in one family, in expert order."""
    if rank not in ep_ranks:
        return None
    first = ep_ranks.index(rank) * experts_per_rank
    return tuple(by_expert[e].name for e in range(first, first + experts_per_rank))


def _build_stacked_expert_specs(
    dst_groups: dict[tuple[str, tuple[int, ...]], dict[int, ParameterMetadata]],
    src_param_metadata: dict[str, list[ParameterMetadata]],
    my_global_rank: int,
) -> tuple[list[TensorReshardSpec], set[tuple[str, tuple[int, ...]]]]:
    """Describe each expert family as one EP-sharded tensor per destination EP group.

    Megatron assigns experts to EP ranks in contiguous blocks
    (EP rank ``i`` owns global experts ``[i*k, (i+1)*k)``), so the experts of one
    layer projection form a regular ``[E, *shape]`` tensor sharded on dim 0
    over the EP mesh on both sides. One native call then replaces ``E``
    single-rank copies. Families that do not satisfy every condition keep the
    per-expert path. Returns the specs and the consumed ``dst_groups`` keys.
    """
    families: dict[tuple[str, tuple[int, ...]], dict[int, ParameterMetadata]] = {}
    keys_by_family: dict[tuple[str, tuple[int, ...]], list] = {}
    for key, dst_by_rank in dst_groups.items():
        resolved_name, dst_mesh = key
        if len(dst_mesh) != 1:
            continue
        meta = dst_by_rank[dst_mesh[0]]
        if not _is_stackable_expert(meta):
            continue
        fam = (_expert_family(resolved_name), tuple(meta.expert_parallel_group_ranks))
        families.setdefault(fam, {})[meta.global_expert_index] = meta
        keys_by_family.setdefault(fam, []).append(key)

    # Spread destination EP groups over source EP replicas round-robin.
    dst_groups_by_family_name: dict[str, list[tuple[int, ...]]] = {}
    for family_name, dst_ep in sorted(families):
        dst_groups_by_family_name.setdefault(family_name, []).append(dst_ep)

    specs: list[TensorReshardSpec] = []
    consumed: set = set()
    for (family_name, dst_ep), dst_by_expert in sorted(families.items()):
        any_meta = next(iter(dst_by_expert.values()))
        num_experts = any_meta.num_experts
        if not num_experts or num_experts % len(dst_ep):
            continue
        kd = num_experts // len(dst_ep)
        shape = tuple(any_meta.shape)
        if set(dst_by_expert) != set(range(num_experts)) or any(
            tuple(m.shape) != shape or m.dtype != any_meta.dtype or m.owner_rank != dst_ep[e // kd]
            for e, m in dst_by_expert.items()
        ):
            continue
        # Source EP replicas that hold every expert of this family whole.
        src_by_group: dict[tuple[int, ...], dict[int, ParameterMetadata]] = {}
        for e in range(num_experts):
            for m in src_param_metadata.get(f"{family_name}{e}", ()) or ():
                if _is_stackable_expert(m) and m.global_expert_index == e:
                    src_by_group.setdefault(tuple(m.expert_parallel_group_ranks), {})[e] = m
        candidates = []
        for src_ep, by_e in sorted(src_by_group.items()):
            if num_experts % len(src_ep) or set(by_e) != set(range(num_experts)):
                continue
            ks = num_experts // len(src_ep)
            if all(
                tuple(m.shape) == shape
                and m.dtype == any_meta.dtype
                and m.owner_rank == src_ep[e // ks]
                for e, m in by_e.items()
            ) and not set(src_ep) & set(dst_ep):
                candidates.append((src_ep, by_e))
        if not candidates:
            continue
        order = dst_groups_by_family_name[family_name].index(dst_ep)
        src_ep, src_by_expert = candidates[order % len(candidates)]
        ks = num_experts // len(src_ep)

        specs.append(
            TensorReshardSpec(
                resolved_name=f"{family_name}[experts]",
                src_ranks=src_ep,
                dst_ranks=dst_ep,
                global_shape=(num_experts,) + shape,
                src_local_shape=(ks,) + shape,
                dst_local_shape=(kd,) + shape,
                dtype=any_meta.dtype,
                src_shard_dim=0,
                dst_shard_dim=0,
                src_param_shape=(ks,) + shape,
                dst_param_shape=(kd,) + shape,
                src_stack_names=_local_stack_names(src_ep, src_by_expert, ks, my_global_rank),
                dst_stack_names=_local_stack_names(dst_ep, dst_by_expert, kd, my_global_rank),
            )
        )
        consumed.update(keys_by_family[(family_name, dst_ep)])
    return specs, consumed


def build_tensor_reshard_specs(
    dst_param_metadata_by_rank: dict[int, dict[str, ParameterMetadata]],
    src_param_metadata: dict[str, list[ParameterMetadata]],
    my_global_rank: int,
    *,
    sort_key: Callable[[TensorReshardSpec], Any] | None = None,
) -> tuple[list[TensorReshardSpec] | None, str | None]:
    """Build backend-neutral native mesh reshard specs from preassembled rosters."""
    dst_groups: dict[tuple[str, tuple[int, ...]], dict[int, ParameterMetadata]] = {}
    for dst_rank in sorted(dst_param_metadata_by_rank):
        for resolved_name, metadata in dst_param_metadata_by_rank[dst_rank].items():
            mesh = tensor_mesh(metadata)
            dst_groups.setdefault((resolved_name, mesh), {})[metadata.owner_rank] = metadata

    specs: list[TensorReshardSpec] = []
    consumed: set = set()
    if os.environ.get(_STACK_EXPERTS_ENV, "1") != "0":
        specs, consumed = _build_stacked_expert_specs(
            dst_groups, src_param_metadata, my_global_rank
        )
    for (resolved_name, dst_mesh), dst_by_rank in dst_groups.items():
        if (resolved_name, dst_mesh) in consumed:
            continue
        src_meta_list = _find_source_metadata(src_param_metadata, resolved_name)
        if not src_meta_list:
            # The generic schedule raises the authoritative missing-weight
            # error. Keep this helper side-effect free for callers that invoke
            # it independently in tests.
            return None, f"{resolved_name}: source parameter metadata is missing"
        if any(metadata.is_gtp for metadata in src_meta_list) or any(
            metadata.is_gtp for metadata in dst_by_rank.values()
        ):
            return None, f"{resolved_name}: GTP shards are unsupported by native resharding"

        src_groups: dict[tuple[int, ...], dict[int, ParameterMetadata]] = {}
        for metadata in src_meta_list:
            mesh = tensor_mesh(metadata)
            src_groups.setdefault(mesh, {})[metadata.owner_rank] = metadata
        # Validate the same packed representation used for native transfers;
        # validating raw destination metadata rejects supported GLU strides.
        packed_dst_by_rank = {r: _strided_as_packed(m) for r, m in dst_by_rank.items()}
        error = validate_native_mesh_metadata(
            resolved_name, "destination", dst_mesh, packed_dst_by_rank
        )
        if error is not None:
            return None, error
        dst_metadata = dst_by_rank[dst_mesh[0]]
        selected_src = select_src_metadata_balanced(src_meta_list, dst_metadata, dst_mesh[0])
        src_mesh = tensor_mesh(selected_src)
        # A plain multi-rank shard is contiguous in the global tensor, not in
        # each GLU component. Inferring packed sizes would silently reorder it.
        src_stride = selected_src.partition_stride
        dst_stride = dst_metadata.partition_stride
        if (
            selected_src.partition_sizes is None
            and dst_metadata.partition_sizes is None
            and src_stride != dst_stride
            and (
                (selected_src.is_tp and len(src_mesh) > 1 and src_stride == 1)
                or (dst_metadata.is_tp and len(dst_mesh) > 1 and dst_stride == 1)
            )
        ):
            return None, f"{resolved_name}: mixed strided/plain TP layouts are unsupported"
        src_by_rank = {r: _strided_as_packed(m) for r, m in src_groups[src_mesh].items()}
        dst_by_rank = packed_dst_by_rank
        dst_metadata = dst_by_rank[dst_mesh[0]]

        error = validate_native_mesh_metadata(resolved_name, "source", src_mesh, src_by_rank)
        if error is not None:
            return None, error
        if set(src_mesh) & set(dst_mesh):
            return None, f"{resolved_name}: source and destination meshes overlap"

        src_metadata = src_by_rank[src_mesh[0]]
        if src_metadata.dtype != dst_metadata.dtype:
            return None, (
                f"{resolved_name}: source dtype {src_metadata.dtype} does not match "
                f"destination dtype {dst_metadata.dtype}"
            )
        if (src_metadata.is_ep and src_metadata.global_expert_index is None) or (
            dst_metadata.is_ep and dst_metadata.global_expert_index is None
        ):
            return None, (
                f"{resolved_name}: fused expert tensors are not supported by native resharding"
            )

        parts, error = _native_parameter_parts(
            resolved_name, src_metadata, dst_metadata, src_mesh, dst_mesh
        )
        if error is not None:
            return None, error
        assert parts is not None

        local_src = src_by_rank.get(my_global_rank)
        local_dst = dst_by_rank.get(my_global_rank)
        for part_index, part in enumerate(parts):
            specs.append(
                TensorReshardSpec(
                    resolved_name=resolved_name,
                    src_ranks=src_mesh,
                    dst_ranks=dst_mesh,
                    global_shape=part.global_shape,
                    src_local_shape=part.src_local_shape,
                    dst_local_shape=part.dst_local_shape,
                    dtype=src_metadata.dtype,
                    src_shard_dim=src_metadata.partition_dim if src_metadata.is_tp else None,
                    dst_shard_dim=dst_metadata.partition_dim if dst_metadata.is_tp else None,
                    src_param_name=local_src.name if local_src is not None else None,
                    dst_param_name=local_dst.name if local_dst is not None else None,
                    src_param_shape=tuple(src_metadata.shape),
                    dst_param_shape=tuple(dst_metadata.shape),
                    src_slice=part.src_slice,
                    dst_slice=part.dst_slice,
                    part_index=part_index,
                    part_count=len(parts),
                )
            )

    key_fn = (
        sort_key
        if sort_key is not None
        else lambda spec: (spec.src_ranks, spec.dst_ranks, spec.resolved_name, spec.part_index)
    )
    specs.sort(key=key_fn)
    if not specs:
        return None, "the reshard plan contains no parameters"
    return specs, None


def collapse_2d_dst_specs(specs: list[TensorReshardSpec]) -> list[TensorReshardSpec]:
    """Merge replicated 1-D TP destination specs of a parameter part into a 2-D ``dst_mesh`` spec.

    In NCCL M2N, emitting two grouped entries that read from the same source buffer fails with
    ``overlapping buffers``; collapsing replicated TP destination rows into one 2-D
    ``(Replicate, Shard)`` mesh avoids overlap and broadcasts across replicas in a single call.

    Eligible row specs are matched independent of input adjacency (so default planner ordering
    and multi-part packed weights collapse cleanly) and emitted at each group's first position.
    Destination-local metadata (``dst_param_name``, ``dst_stack_names``, ``dst_param_shape``,
    ``dst_slice``) is carried from whichever row belongs to the current rank.
    """
    groups: dict[tuple[Any, ...], list[int]] = {}
    for index, spec in enumerate(specs):
        if spec.dst_shard_dim is None or spec.dst_mesh is not None:
            continue
        key = (
            spec.resolved_name,
            spec.part_index,
            spec.part_count,
            spec.dtype,
            spec.global_shape,
            spec.src_shard_dim,
            spec.dst_shard_dim,
            spec.src_local_shape,
            spec.dst_local_shape,
            spec.src_slice,
            spec.dst_slice,
            len(spec.src_ranks),
            len(spec.dst_ranks),
        )
        groups.setdefault(key, []).append(index)

    merged_at: dict[int, TensorReshardSpec] = {}
    dropped: set[int] = set()
    for indices in groups.values():
        if len(indices) <= 1:
            continue
        items = [specs[i] for i in indices]
        dst_mesh = tuple(s.dst_ranks for s in items)
        flat_dst = tuple(rank for row in dst_mesh for rank in row)
        if len(set(flat_dst)) != len(flat_dst):
            continue

        first = items[0]
        local_dst = next(
            (s for s in items if s.dst_param_name is not None or s.dst_stack_names is not None),
            first,
        )
        merged_at[indices[0]] = dataclasses.replace(
            first,
            dst_ranks=flat_dst,
            dst_mesh=dst_mesh,
            dst_param_name=local_dst.dst_param_name,
            dst_stack_names=local_dst.dst_stack_names,
            dst_param_shape=local_dst.dst_param_shape,
            dst_slice=local_dst.dst_slice,
        )
        dropped.update(indices[1:])

    return [merged_at.get(index, spec) for index, spec in enumerate(specs) if index not in dropped]


def _extract_module_metadata(
    module, owner_rank, num_experts, rank_offset, rank_list_cache
) -> list[ParameterMetadata]:
    """Extract metadata with native or model-declared names and ownership."""
    if module is None:
        return []
    provider = getattr(module, "refit_modules", None)
    components = provider() if provider else [("", module, getattr(module, "pg_collection", None))]
    paths = {id(child): name for name, child in module.named_modules()} if provider else {}
    metadata = []
    for label, child, pg in components:
        storage_prefix = ""
        if provider:
            child = unwrap_model(child)
            path = paths.get(id(child))
            if path is None:
                raise ValueError("Refit modules must belong to the original model")
            storage_prefix = path + "." if path else ""
            experts = getattr(getattr(child, "config", None), "num_moe_experts", None)
        else:
            experts = num_experts
        if pg is None:
            raise ValueError("Module must have pg_collection")
        layer_prefix_map = _build_layer_module_prefix_map(child)
        for name, tensor in named_refit_tensors(child):
            entry = extract_param_metadata(
                tensor,
                name,
                owner_rank,
                pg,
                num_experts=experts,
                layer_module_prefix_map=layer_prefix_map,
                rank_offset=rank_offset,
                _rank_list_cache=rank_list_cache,
            )
            if label:
                entry.resolved_name = label + "." + (entry.resolved_name or entry.name)
            entry.name = storage_prefix + entry.name
            metadata.append(entry)
    if provider:
        names = {entry.name for entry in metadata}
        if len(names) != len(metadata) or names != {
            name for name, _ in named_refit_tensors(module)
        }:
            raise ValueError("Refit metadata must cover every parameter and persistent buffer once")
        if len({entry.resolved_name for entry in metadata}) != len(metadata):
            raise ValueError("Refit metadata contains duplicate matching tensor names")
    return metadata


def index_metadata_rosters(gathered_pairs: list):
    """Turn a rank-ordered list of ``(src_meta, dst_meta)`` (index == rank) into the
    two rosters the plan builder consumes: dst params keyed by rank, and src params
    keyed by resolved_name. The list may come from the all-gather, or be reassembled
    in rank order as nodes are added, before calling build_plan_from_rosters.
    """
    dst_param_metadata_by_rank: dict[int, dict[str, ParameterMetadata]] = {}
    src_param_metadata: dict[str, list[ParameterMetadata]] = {}
    for rank_id, (src_meta_list, dst_meta_list) in enumerate(gathered_pairs):
        dst_param_metadata_by_rank[rank_id] = {m.resolved_name: m for m in dst_meta_list}
        for metadata in src_meta_list:
            src_param_metadata.setdefault(metadata.resolved_name, []).append(metadata)
    return dst_param_metadata_by_rank, src_param_metadata


def build_plan_from_rosters(
    dst_param_metadata_by_rank: dict[int, dict[str, ParameterMetadata]],
    src_param_metadata: dict[str, list[ParameterMetadata]],
    my_global_rank: int,
    execution_batch_bytes: int | None = None,
) -> ReshardPlan:
    """Replay the deterministic global schedule and keep only this rank's ops.

    Pure and collective-free, so it can be tested or reused with preassembled
    rosters without touching the process group. Live membership orchestration
    is intentionally outside this module. ``execution_batch_bytes`` is an optional
    soft per-rank limit; a single complete parameter may exceed it. ``None`` keeps
    the model-wide submission behavior.
    """
    batch_ids, num_batches = _build_execution_batch_ids(
        dst_param_metadata_by_rank, src_param_metadata, max_batch_bytes=execution_batch_bytes
    )
    my_plan = ReshardPlan(
        [], [], num_batches=num_batches, execution_batch_bytes=execution_batch_bytes
    )
    total_tasks = 0
    for (
        task_id,
        dst_rank,
        src_rank,
        src_slice,
        dst_slice,
        src_metadata,
        dst_metadata,
    ) in _iter_global_transfer_ops(dst_param_metadata_by_rank, src_param_metadata):
        total_tasks = task_id + 1
        if dst_rank == my_global_rank:
            my_plan.recv_ops.append(
                TransferOp(
                    param_name=dst_metadata.name,
                    peer_rank=src_rank,
                    is_send=False,
                    my_slice=dst_slice,
                    peer_slice=src_slice,
                    task_id=task_id,
                    batch_id=batch_ids[dst_metadata.resolved_name or dst_metadata.name],
                )
            )
        if src_rank == my_global_rank:
            my_plan.send_ops.append(
                TransferOp(
                    param_name=src_metadata.name,
                    peer_rank=dst_rank,
                    is_send=True,
                    my_slice=src_slice,
                    peer_slice=dst_slice,
                    task_id=task_id,
                    batch_id=batch_ids[dst_metadata.resolved_name or dst_metadata.name],
                )
            )

    my_plan.total_tasks = total_tasks
    logger.info(
        f"Rank {my_global_rank}: Built plan locally - {len(my_plan.recv_ops)} recvs, "
        f"{len(my_plan.send_ops)} sends"
    )
    my_plan.tensor_reshard_specs, my_plan.tensor_reshard_error = build_tensor_reshard_specs(
        dst_param_metadata_by_rank, src_param_metadata, my_global_rank
    )
    return my_plan


def build_local_reshard_plan(
    src_module: torch.nn.Module,
    dst_module: torch.nn.Module,
    num_experts: int | None = None,
    group=None,
    src_rank_offset: int = 0,
    dst_rank_offset: int = 0,
    execution_batch_bytes: int | None = None,
) -> ReshardPlan:
    """
    Build this rank's reshard plan locally: all-gather the parameter metadata,
    replay the global schedule (see _iter_global_transfer_ops), and keep only the
    ops where this rank is the sender or receiver. No rank-0 bottleneck and no
    scatter, since sender and receiver derive matching task_ids from the same
    metadata.

    The metadata gather (the one collective) and the plan build are split into
    index_metadata_rosters + build_plan_from_rosters, so the deterministic build
    can also be tested against preassembled rosters without a process group.

    src_module/dst_module may be None for non-collocated ranks (destination-only,
    source-only, or idle). Each rank contributes metadata only for the models it
    owns, including its parallel-group membership. ``execution_batch_bytes`` is
    an optional soft per-rank limit for transient generic-executor staging;
    ``None`` keeps the model-wide submission behavior.
    """
    # group.rank()/size() (not dist.get_rank(group)) support cross-cluster PGs
    # whose members have independent default PGs.
    my_global_rank = group.rank() if group is not None else dist.get_rank()
    world_size = group.size() if group is not None else dist.get_world_size()

    # Dedup rank lists so params sharing a group reuse one list object; shrinks
    # the pickled all-gather ~75%.
    rank_list_cache: dict = {}
    my_src_metadata = _extract_module_metadata(
        src_module, my_global_rank, num_experts, src_rank_offset, rank_list_cache
    )
    my_dst_metadata = _extract_module_metadata(
        dst_module, my_global_rank, num_experts, dst_rank_offset, rank_list_cache
    )

    # One all-gather gives every rank the full (src, dst) picture, replacing the
    # gather-to-0 + scatter. Include each rank's configured staging limit so a
    # heterogeneous source/destination cluster deterministically uses the
    # smallest configured value and every rank derives matching batches. None
    # means that rank does not request a cap; all None preserves one model-wide
    # submission.
    gathered_entries = [None] * world_size
    dist.all_gather_object(
        gathered_entries, (my_src_metadata, my_dst_metadata, execution_batch_bytes), group=group
    )
    del my_src_metadata, my_dst_metadata

    configured_limits = [entry[2] for entry in gathered_entries if entry[2] is not None]
    execution_batch_bytes = min(configured_limits) if configured_limits else None
    gathered_pairs = [(entry[0], entry[1]) for entry in gathered_entries]
    del gathered_entries
    dst_param_metadata_by_rank, src_param_metadata = index_metadata_rosters(gathered_pairs)
    del gathered_pairs
    return build_plan_from_rosters(
        dst_param_metadata_by_rank,
        src_param_metadata,
        my_global_rank,
        execution_batch_bytes=execution_batch_bytes,
    )


def build_centralized_reshard_plan(
    src_module: torch.nn.Module,
    dst_module: torch.nn.Module,
    num_experts: int | None = None,
    group=None,
    src_rank_offset: int = 0,
    dst_rank_offset: int = 0,
    execution_batch_bytes: int | None = None,
) -> ReshardPlan:
    """Deprecated compatibility wrapper for :func:`build_local_reshard_plan`."""
    warnings.warn(
        "build_centralized_reshard_plan is deprecated; use build_local_reshard_plan instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return build_local_reshard_plan(
        src_module,
        dst_module,
        num_experts=num_experts,
        group=group,
        src_rank_offset=src_rank_offset,
        dst_rank_offset=dst_rank_offset,
        execution_batch_bytes=execution_batch_bytes,
    )
