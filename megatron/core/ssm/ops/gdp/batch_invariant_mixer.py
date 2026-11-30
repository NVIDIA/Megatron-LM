# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Canonical GDP mixer integration shared by training and serving."""

from dataclasses import dataclass

import torch

from megatron.core.ssm.ops.common.intermediate_extraction import scatter_intermediate_conv
from megatron.core.ssm.ops.gdp.batch_invariant import (
    GDPCache,
    append,
    append_packed,
    prefill,
    train,
)
from megatron.core.ssm.ops.gdp.batch_invariant_conv import causal_conv
from megatron.core.ssm.packed_seq_helpers import get_cu_seqlens


def validate_config(mixer) -> None:
    """Reject configurations without a shared, supported forward contract."""
    config = mixer.config
    if config.gdp_cutedsl_kernel or config.fp8 or config.fp4:
        raise ValueError('Canonical GDP requires BF16 and gdp_cutedsl_kernel=False in both modes')
    if mixer.pg_collection.cp.size() != 1:
        raise NotImplementedError('Canonical GDP currently requires CP=1')
    if mixer.d_conv != 4:
        raise NotImplementedError('Canonical GDP currently supports convolution width four')
    if mixer.recompute_in_proj or mixer.recompute_qkv or mixer.offload_gdp_qkv:
        raise NotImplementedError(
            'Canonical GDP supports whole-layer checkpointing, not selective GDP offload/recompute'
        )


def _cache(mixer, storage):
    return GDPCache.from_storage(
        storage,
        mixer.nheads_local_cp,
        mixer.d_state,
        mixer.headdim,
        mixer.config.gdp_batch_invariant_block_size,
    )


def _prepare(
    mixer,
    zvkqba,
    conv_state=None,
    slots=None,
    cu=None,
    *,
    runtime_cp,
    snapshot_metadata=None,
    conv_snapshots=None,
):
    from fla.modules.l2norm import l2_norm

    z, x, ba = mixer._preprocess(zvkqba, runtime_cp=runtime_cp)
    if conv_snapshots is not None:
        # Engine extraction offsets align to the SSM chunk quantum (>=64),
        # so each four-token history is contained in this request's current slice.
        scatter_intermediate_conv(
            x,
            snapshot_metadata.intermediate_abs_positions,
            snapshot_metadata.intermediate_real_count,
            conv_snapshots,
            mixer.d_conv,
        )
    x = causal_conv(
        x.contiguous(),
        runtime_cp.helper.get_conv1d_weight(),
        runtime_cp.helper.get_conv1d_bias(),
        initial_state=conv_state,
        slots=slots,
        cu_seqlens=cu,
        update_state=conv_state is not None,
    )
    b, t, _ = x.shape
    r, h, groups, d, w = (
        mixer.num_householder,
        runtime_cp.nheads,
        runtime_cp.ngroups,
        mixer.d_state,
        mixer.headdim,
    )
    value, key, query = torch.split(x, [r * h * w, r * groups * d, groups * d], dim=-1)
    q = l2_norm(query.reshape(b, t, groups, d).contiguous())
    k = l2_norm(key.reshape(b, t, r, groups, d).contiguous())
    if h != groups:
        q = q.repeat_interleave(h // groups, dim=-2)
        k = k.repeat_interleave(h // groups, dim=-2)
    v = value.reshape(b, t, r, h, w).contiguous()
    beta, g = mixer._compute_gating(ba, runtime_cp=runtime_cp)
    return z, (
        q.contiguous(),
        k.contiguous(),
        v,
        g.float().contiguous(),
        beta.reshape(b, t, r, h).float().contiguous(),
    )


@dataclass
class GDPPackedTrainingPlan:
    """Fixed-layout length buckets shared by the GDP layers of one microbatch.

    Each bucket pads sequences by less than 2x. Preparation synchronizes offsets
    once; later layers reuse the device indices. Warm up before CUDA capture.
    Graph replay requires unchanged offsets, checked on device during capture.
    """

    source: torch.Tensor
    version: int | None
    total: int
    cu: torch.Tensor
    buckets: tuple[tuple[int, int], ...]
    gather: torch.Tensor | None
    valid: torch.Tensor | None
    restore: torch.Tensor | None
    source_values: torch.Tensor


def _packed_plan(params, total):
    source = get_cu_seqlens(params)
    # Inference tensors have no version counter and cannot safely cache a plan.
    try:
        version = source._version
    except RuntimeError:
        version = None
    plan = params._gdp_packed_plan
    capturing = source.is_cuda and torch.cuda.is_current_stream_capturing()
    if (
        plan is not None
        and version is not None
        and plan.source is source
        and plan.version == version
        and plan.total == total
    ):
        if capturing:
            torch._assert_async(
                (source == plan.source_values).all(),
                "Packed GDP graph replay requires fixed offsets; warm up and recapture",
            )
        return plan
    if capturing:
        raise ValueError("Warm up packed GDP with fixed offsets before CUDA graph capture")
    if source.ndim != 1 or source.dtype not in (torch.int32, torch.int64) or total < 1:
        raise ValueError("Packed GDP requires integer offsets and a nonempty token stream")
    bounds = source.tolist()
    if (
        not bounds
        or bounds[0] != 0
        or bounds[-1] > total
        or any(end < start for start, end in zip(bounds, bounds[1:]))
    ):
        raise ValueError("Packed GDP offsets must partition the input in order")
    cu = source.to(dtype=torch.int32).contiguous()
    if bounds[-1] < total:
        bounds.append(total)
        cu = torch.cat([cu, cu.new_tensor([total])])
    groups = {}
    for seq, (start, end) in enumerate(zip(bounds, bounds[1:])):
        length = end - start
        if length:
            groups.setdefault((length - 1).bit_length(), []).append((seq, start, length))
    buckets = tuple(
        (len(sequences), max(length for _, _, length in sequences)) for sequences in groups.values()
    )
    gather = valid = restore = None
    if len(buckets) != 1 or buckets[0][0] * buckets[0][1] != total:
        indices, masks, row_bases, base = [], [], [0] * (len(bounds) - 1), 0
        for (batch, width), sequences in zip(buckets, groups.values()):
            starts = torch.tensor([start for _, start, _ in sequences], device=source.device)
            lengths = torch.tensor([length for _, _, length in sequences], device=source.device)
            columns = torch.arange(width, device=source.device)
            index = starts[:, None] + columns[None, :]
            indices.append(index.clamp_max(total - 1).flatten())
            masks.append((columns[None, :] < lengths[:, None]).flatten())
            for row, (seq, _, _) in enumerate(sequences):
                row_bases[seq] = base + row * width
            base += batch * width
        gather, valid = torch.cat(indices), torch.cat(masks)
        rows = torch.arange(total, device=source.device)
        seq = torch.bucketize(rows, cu[1:], right=True)
        restore = torch.tensor(row_bases, device=source.device)[seq] + rows - cu[seq]
    plan = GDPPackedTrainingPlan(
        source, version, total, cu, buckets, gather, valid, restore, source.clone()
    )
    params._gdp_packed_plan = plan if version is not None else None
    return plan


def _packed_train(xs, plan, block_size):
    """Gather once, run existing recurrence on bucket views, and restore token order."""
    if plan.gather is None:
        # Uniform packs already have the recurrence's dense layout. Views avoid
        # both data movement and scatter-based indexing gradients in this case.
        batch, width = plan.buckets[0]
        dense = tuple(x.reshape(batch, width, *x.shape[2:]) for x in xs)
        output, _ = train(*dense, block_size=block_size)
        return output.reshape(1, plan.total, *output.shape[2:])
    counts = [batch * width for batch, width in plan.buckets]
    split_inputs = []
    for x in xs:
        value = x.flatten(0, 1).index_select(0, plan.gather)
        mask = plan.valid.reshape(-1, *([1] * (value.ndim - 1)))
        split_inputs.append(value.masked_fill(~mask, 0).split(counts))
    outputs = []
    for (batch, width), bucket_inputs in zip(plan.buckets, zip(*split_inputs)):
        dense = tuple(x.view(batch, width, *x.shape[1:]) for x in bucket_inputs)
        output, _ = train(*dense, block_size=block_size)
        outputs.append(output.flatten(0, 1))
    return torch.cat(outputs).index_select(0, plan.restore).unsqueeze(0)


def chunk_forward(
    mixer, hidden_states, conv_state=None, ssm_state=None, packed_seq_params=None, *, runtime_cp
):
    """Run common projection/preparation/recurrence for training or static prefill."""
    if runtime_cp.group.size() != 1:
        raise NotImplementedError("Batch-invariant GDP requires runtime CP=1")
    # Native TE normalization requires a contiguous token matrix.
    projection, _ = mixer.in_proj(hidden_states.contiguous())
    # Column-parallel projection gathers SP token shards before the recurrence;
    # the output projection reduce-scatters them afterwards. Packed boundaries
    # describe this complete sequence, not the rank-local hidden-state shard.
    sequence_length = projection.shape[0]
    cu = None
    plan = None
    if packed_seq_params is not None:
        if hidden_states.shape[1] != 1 or ssm_state is not None:
            raise ValueError('Packed training requires B=1 and no inference state')
        plan = _packed_plan(packed_seq_params, sequence_length)
        cu = plan.cu
    z, xs = _prepare(mixer, projection, conv_state=conv_state, cu=cu, runtime_cp=runtime_cp)
    if ssm_state is not None:
        core, _ = prefill(
            *xs,
            cache=_cache(mixer, ssm_state),
            block_size=mixer.config.gdp_batch_invariant_block_size,
        )
    elif cu is not None:
        core = _packed_train(xs, plan, mixer.config.gdp_batch_invariant_block_size)
    else:
        core, _ = train(*xs, block_size=mixer.config.gdp_batch_invariant_block_size)
    return mixer._postprocess(core, z, packed_seq_params=packed_seq_params, runtime_cp=runtime_cp)


def decode(
    mixer,
    projected,
    conv_state,
    ssm_state,
    slots,
    intermediate_conv_state=None,
    intermediate_ssm_state=None,
):
    """Continue slot-indexed requests through the same preparation and recurrence."""
    if intermediate_conv_state is not None or intermediate_ssm_state is not None:
        raise NotImplementedError('Canonical GDP serving does not yet support speculative buffers')
    runtime_cp = mixer._resolve_runtime_cp(None)
    z, xs = _prepare(
        mixer, projected.transpose(0, 1), conv_state=conv_state, slots=slots, runtime_cp=runtime_cp
    )
    core = append(*xs, _cache(mixer, ssm_state), slots=slots)
    return mixer._postprocess(core, z, runtime_cp=runtime_cp).transpose(0, 1)


def packed_prefill(mixer, projected, conv_state, ssm_state, context):
    """Run graph-safe packed prefill, including continuation of partial GDP blocks."""
    runtime_cp = mixer._resolve_runtime_cp(None)
    metadata = context.mamba_metadata
    slots = metadata.batch_indices_prefill
    cu = metadata.cu_seqlens
    snapshots = None
    conv_snapshots = None
    if metadata.intermediate_ssm_out is not None:
        layer = context.layer_map[mixer.layer_number - mixer.pp_layer_offset - 1]
        snapshots = _cache(mixer, metadata.intermediate_ssm_out[layer])
        conv_snapshots = metadata.intermediate_conv_out[layer]
    z, xs = _prepare(
        mixer,
        projected,
        conv_state=conv_state,
        slots=slots,
        cu=cu,
        runtime_cp=runtime_cp,
        snapshot_metadata=metadata,
        conv_snapshots=conv_snapshots,
    )
    core = append_packed(
        *xs,
        _cache(mixer, ssm_state),
        cu,
        slots,
        snapshots=snapshots,
        snapshot_positions=metadata.intermediate_abs_positions if snapshots is not None else None,
        snapshot_count=metadata.intermediate_real_count if snapshots is not None else None,
    )
    return mixer._postprocess(core, z, runtime_cp=runtime_cp)
