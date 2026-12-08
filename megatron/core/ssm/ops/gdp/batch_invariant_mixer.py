# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Canonical GDP mixer integration shared by training and serving."""

from dataclasses import dataclass, replace

import torch

from megatron.core.inference.contexts.attention_context.triton.tensor_ops import (
    tensor_masked_update,
)
from megatron.core.ssm.causal_conv1d import assert_causal_conv1d_deterministic
from megatron.core.ssm.ops.common.causal_conv1d_triton import causal_conv1d_update
from megatron.core.ssm.ops.common.causal_conv1d_varlen import (
    causal_conv1d_varlen_carry_states,
    causal_conv1d_varlen_fn,
)
from megatron.core.ssm.ops.common.intermediate_extraction import scatter_intermediate_conv
from megatron.core.ssm.ops.gdp.batch_invariant import (
    GDPCache,
    append,
    append_packed,
    prefill,
    train,
)
from megatron.core.ssm.packed_seq_helpers import get_cu_seqlens
from megatron.core.transformer.custom_layers.batch_invariant_kernels import mean_dim

# Largest input whose element offsets fit the pinned causal_conv1d kernel's uint32 math.
_CONV_MAX_ELEMENTS = 2**32


def validate_config(mixer) -> None:
    """Reject configurations without a shared, supported forward contract."""
    config = mixer.config
    # gdp_backend does not apply: the canonical path runs its own kernels.
    if config.fp8 or config.fp4:
        raise ValueError("Canonical GDP requires BF16 in both modes")
    if config.linear_cp_mode == "chunkwise" and (
        mixer.pg_collection.cp.size() > 1 or config.dynamic_context_parallel
    ):
        raise NotImplementedError(
            "Canonical GDP supports headwise context parallelism, not linear_cp_mode='chunkwise'"
        )
    if mixer.d_conv != 4:
        raise NotImplementedError("Canonical GDP currently supports convolution width four")
    if mixer.recompute_in_proj or mixer.recompute_qkv or mixer.offload_gdp_qkv:
        raise NotImplementedError(
            "Canonical GDP supports whole-layer checkpointing, not selective GDP offload/recompute"
        )


def _cache(mixer, storage):
    return GDPCache.from_storage(
        storage,
        mixer.nheads_local_cp,
        mixer.d_state,
        mixer.headdim,
        mixer.config.gdp_batch_invariant_block_size,
    )


def _causal_conv(
    x,
    weight,
    bias=None,
    *,
    state=None,
    slots=None,
    seq_idx=None,
    static_prefill=False,
    prefill_metadata=None,
):
    """Adapt the existing training and serving convolutions to the BF16 GDP contract."""
    assert weight.dtype == torch.bfloat16 and (
        bias is None or bias.dtype == torch.bfloat16
    ), "Batch-invariant GDP requires BF16 convolution weights and bias"
    assert x.dtype == torch.bfloat16, "Batch-invariant GDP requires BF16 convolution inputs"
    weight = weight.reshape(x.shape[-1], weight.shape[-1])
    requires_grad = torch.is_grad_enabled() and any(
        value.requires_grad for value in (x, weight, bias) if value is not None
    )
    if requires_grad and (state is not None or slots is not None):
        raise ValueError("Convolution cache and slot mapping are inference-only")
    if state is not None:
        assert state.dtype == x.dtype, "GDP convolution history must use the input dtype"
    if state is None or static_prefill:
        if slots is not None or prefill_metadata is not None:
            raise ValueError("Convolution slot mapping and updates require a cache")
        from causal_conv1d import causal_conv1d_fn

        # The pinned CUDA kernel forms batch and token offsets in 32-bit unsigned
        # arithmetic. Larger inputs would wrap onto earlier rows on read and write.
        if x.numel() > _CONV_MAX_ELEMENTS:
            raise ValueError(
                "Batch-invariant GDP convolution supports at most 2**32 elements per rank "
                f"(batch x tokens x channels), got {tuple(x.shape)}; use fewer tokens per "
                "microbatch or a larger tensor-parallel size"
            )
        if requires_grad:
            assert_causal_conv1d_deterministic(True)
        # Use one CUDA forward/backward specialization for packed and dense
        # inputs; its sequence-boundary branch also changes gradient rounding.
        if seq_idx is None:
            seq_idx = torch.zeros(x.shape[:2], device=x.device, dtype=torch.int32)
        output = causal_conv1d_fn(
            x.transpose(1, 2), weight, bias, activation="silu", seq_idx=seq_idx
        ).transpose(1, 2)
        if static_prefill:
            # Seed decode from the raw prompt tail, left-padding short prompts.
            state.copy_(
                torch.nn.functional.pad(x.transpose(1, 2), (weight.shape[-1] - x.shape[1], 0))
            )
        return output
    if prefill_metadata is None:
        return causal_conv1d_update(x, state, weight, bias, "silu", slots, batch_invariant=True)
    slots = prefill_metadata.batch_indices_prefill
    cu = prefill_metadata.cu_seqlens
    previous = state[slots]
    output = causal_conv1d_varlen_fn(
        x[0].contiguous(),
        weight,
        bias,
        cu,
        initial_states=previous[:, :, 1:],
        precomputed_seq_idx=prefill_metadata.conv_seq_idx,
        precomputed_seq_start=prefill_metadata.conv_seq_start,
    )
    updated = causal_conv1d_varlen_carry_states(x[0], cu, previous)
    tensor_masked_update(state, slots, updated)
    # The packed recurrence reads only live tokens and skips inactive slots.
    return output.unsqueeze(0)


class _BatchInvariantL2Norm(torch.autograd.Function):
    """FLA's L2 normalization with a fixed reduction order.

    FLA's ``l2_norm`` autotunes its warp count and row block, keyed on a row-count
    bucket. The per-row sum is then rounded according to a timing-selected config:
    it can differ between the trainer and the generator, and between a short decode
    and a large packed prefill. The row sums here use ``mean_dim``, one program per
    row with a fixed block, so each row's result depends only on that row. The
    formulas, eps placement, FP32 compute and saved rounded output match FLA.
    """

    @staticmethod
    def forward(ctx, x, eps):
        """Normalize in FP32; save the output rounded to the input dtype, as FLA does."""
        x_float = x.float()
        d = x.shape[-1]
        rstd = 1.0 / torch.sqrt(mean_dim(x_float * x_float, dim=-1, keepdim=True) * d + eps)
        y = (x_float * rstd).to(x.dtype)
        ctx.save_for_backward(y, rstd)
        return y

    @staticmethod
    def backward(ctx, dy):
        """FLA's saved-output gradient, with the same fixed-order row sums."""
        y, rstd = ctx.saved_tensors
        y_float, dy_float = y.float(), dy.float()
        d = y.shape[-1]
        row_dot = mean_dim(dy_float * y_float, dim=-1, keepdim=True) * d
        dx = dy_float * rstd - row_dot * y_float * rstd
        return dx.to(y.dtype), None


def _l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Row-wise L2 normalization over the last dimension, invariant to the row count."""
    return _BatchInvariantL2Norm.apply(x, eps)


def _prepare(
    mixer,
    zvkqba,
    conv_state=None,
    slots=None,
    *,
    seq_idx=None,
    static_prefill=False,
    runtime_cp,
    prefill_metadata=None,
    conv_snapshots=None,
):
    z, x, ba = mixer._preprocess(zvkqba, runtime_cp=runtime_cp)
    if conv_snapshots is not None:
        # Engine extraction offsets align to the SSM chunk quantum (>=64),
        # so each four-token history is contained in this request's current slice.
        scatter_intermediate_conv(
            x,
            prefill_metadata.intermediate_abs_positions,
            prefill_metadata.intermediate_real_count,
            conv_snapshots,
            mixer.d_conv,
        )
    x = _causal_conv(
        # A one-token slice can count as contiguous while keeping the projection's
        # row stride. The channel-last convolution needs compact outer strides.
        x.clone(memory_format=torch.contiguous_format),
        runtime_cp.helper.get_conv1d_weight(),
        runtime_cp.helper.get_conv1d_bias(),
        state=conv_state,
        slots=slots,
        seq_idx=seq_idx,
        static_prefill=static_prefill,
        prefill_metadata=prefill_metadata,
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
    q = _l2_norm(query.reshape(b, t, groups, d).contiguous())
    k = _l2_norm(key.reshape(b, t, r, groups, d).contiguous())
    if h != groups:
        q = q.repeat_interleave(h // groups, dim=-2)
        k = k.repeat_interleave(h // groups, dim=-2)
    v = value.reshape(b, t, r, h, w).contiguous()
    # The canonical kernels consume the FLA gating layout, whatever gdp_backend is.
    beta, g = mixer._compute_gating(ba, backend="fla", runtime_cp=runtime_cp)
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
    Graph replay requires unchanged offsets: the graph runner checks them on the
    host before launch, and the captured graph keeps a device-side guard.
    """

    source: torch.Tensor
    version: int | None
    total: int
    seq_idx: torch.Tensor
    buckets: tuple[tuple[int, int], ...]
    gather: torch.Tensor | None
    valid: torch.Tensor | None
    restore: torch.Tensor | None
    source_values: torch.Tensor

    def bind_graph_input(self, params):
        """Carry the recorded layout through ArgMetadata and onto capture-owned offsets."""
        source = get_cu_seqlens(params)
        # The graph manager first maps tensors to metadata, then to static buffers.
        # Bucket indices and the replay guard's offset snapshot are immutable and
        # can be shared by every layer capturing this layout.
        params._gdp_packed_plan = (
            replace(self, source=source, version=source._version)
            if isinstance(source, torch.Tensor)
            else self
        )

    def matches(self, params) -> bool:
        """Check on the host, before graph launch, that params carry the recorded offsets.

        A match binds this plan to params, so later layers sharing the same offset
        tensor skip the device-to-host comparison.
        """
        source = get_cu_seqlens(params)
        if not isinstance(source, torch.Tensor):
            return False
        try:
            version = source._version
        except RuntimeError:
            version = None
        bound = params._gdp_packed_plan
        if (
            bound is not None
            and version is not None
            and bound.source_values is self.source_values
            and bound.source is source
            and bound.version == version
        ):
            return True
        expected = self.source_values
        if (
            source.shape != expected.shape
            or source.dtype != expected.dtype
            or source.device != expected.device
            or not torch.equal(source, expected)
        ):
            return False
        if version is not None:
            params._gdp_packed_plan = replace(self, source=source, version=version)
        return True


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
    cu = source.contiguous()
    if bounds[-1] < total:
        bounds.append(total)
    groups = {}
    for seq, (start, end) in enumerate(zip(bounds, bounds[1:])):
        length = end - start
        if length:
            groups.setdefault((length - 1).bit_length(), []).append((seq, start, length))
    buckets = tuple(
        (len(sequences), max(length for _, _, length in sequences)) for sequences in groups.values()
    )
    rows = torch.arange(total, device=source.device)
    seq_idx = torch.bucketize(rows, cu[1:], right=True, out_int32=True)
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
        restore = torch.tensor(row_bases, device=source.device)[seq_idx] + rows - cu[seq_idx]
    plan = GDPPackedTrainingPlan(
        source, version, total, seq_idx[None], buckets, gather, valid, restore, source.clone()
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
    if runtime_cp.chunkwise:
        raise NotImplementedError(
            "Batch-invariant GDP does not support chunkwise context parallelism"
        )
    if runtime_cp.group.size() != 1 and (conv_state is not None or ssm_state is not None):
        raise NotImplementedError("Batch-invariant GDP inference requires runtime CP=1")
    # Native TE normalization requires a contiguous token matrix.
    projection, _ = mixer.in_proj(hidden_states.contiguous())
    if runtime_cp.group.size() > 1:
        assert runtime_cp.helper is not None
        projection = runtime_cp.helper.pre_conv_ssm(projection, packed_seq_params=packed_seq_params)
    # Column-parallel projection gathers SP token shards and headwise CP gathers
    # the full sequence across CP ranks before the recurrence; the output
    # projection and post_conv_ssm scatter them back afterwards. Packed boundaries
    # describe this complete sequence, not the rank-local hidden-state shard.
    sequence_length = projection.shape[0]
    plan = None
    if packed_seq_params is not None:
        if hidden_states.shape[1] != 1 or ssm_state is not None:
            raise ValueError("Packed training requires B=1 and no inference state")
        plan = _packed_plan(packed_seq_params, sequence_length)
    z, xs = _prepare(
        mixer,
        projection,
        conv_state=conv_state,
        seq_idx=plan.seq_idx if plan is not None else None,
        static_prefill=conv_state is not None,
        runtime_cp=runtime_cp,
    )
    if ssm_state is not None:
        core, _ = prefill(
            *xs,
            cache=_cache(mixer, ssm_state),
            block_size=mixer.config.gdp_batch_invariant_block_size,
        )
    elif plan is not None:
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
        raise NotImplementedError("Canonical GDP serving does not yet support speculative buffers")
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
        runtime_cp=runtime_cp,
        prefill_metadata=metadata,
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
