# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fused wide-residual write, read and RMSNorm with call-local autograd and replay."""

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from .residual_replay import ActivationSlot, ColumnSlot, ReplayInterval


def resolve_handoff_formats(routed, reads):
    """Apply the linked consumers' row requirements to this microbatch."""
    outputs = tuple(read.output_format for read in reads)
    compact = tuple(read.compact_scales_for_tp for read in reads)
    rows = routed.shape[:-1].numel()
    if torch.is_grad_enabled():
        if rows < 2048 and any("mxfp8" in fmt for fmt in outputs):
            raise ValueError(f"MXFP8 training handoff requires at least 2048 tokens, got {rows}")
    elif rows % 32 and any(read.requires_aligned_rows for read in reads):
        # TE requires complete row groups. MCore accepts a partial final group.
        outputs = tuple(
            "bf16" if read.requires_aligned_rows else read.output_format for read in reads
        )
        compact = (False,) * len(reads)
    return outputs, compact


def validate_input(residual, hidden_size, num_streams, *, inference=False, require_fp32=False):
    """Validate the local flattened token layout before launching fused work."""
    if type(hidden_size) is not int or not 32 <= hidden_size <= 16384 or hidden_size % 32:
        raise ValueError("shortcut fusion requires H in [32, 16384], divisible by 32")
    width = num_streams * hidden_size
    dtypes = (torch.float32,) if require_fp32 else (torch.float32, torch.bfloat16)
    valid_shape = residual.ndim >= 2 and residual.shape[-1] == width and width > 0
    if not valid_shape or residual.dtype not in dtypes or not residual.is_contiguous():
        required = "an FP32 residual" if require_fp32 else "FP32 or BF16 residuals"
        raise ValueError(
            f"Fused seam requires {required} with contiguous shape [..., {width}]. "
            f"Got {tuple(residual.shape)}, {residual.dtype}, stride {residual.stride()}."
        )
    tokens = residual.numel() // residual.shape[-1]
    maximum = 65536 if hidden_size <= 4096 else 16384
    granularity = 1 if inference else 1024
    if not 0 < tokens <= maximum or tokens % granularity:
        raise ValueError(
            f"local token count must be a positive multiple of {granularity} "
            f"up to {maximum} for H={hidden_size}, got {tokens}"
        )
    return tokens


class _Boundary(torch.autograd.Function):
    """One seam; its tensors and MXFP8 handoff are call-local, never stored on a module."""

    @staticmethod
    def forward(ctx, options, residual, routed, shared, write, retain, *reader_params):
        """Run the seam; ``ctx`` None is an inference call without autograd state."""
        from .forward_kernel import forward

        (
            replay_interval,
            previous_replay_interval,
            uses,
            mxfp8_columnwise_slots,
            bf16_replay_slots,
            fuse,
            forward_options,
            backward_options,
        ) = options
        streams = forward_options["wr_num_streams"]
        count = len(uses)
        reads, gammas = reader_params[:count], reader_params[count:]
        wr_updates = (routed,) if shared is None else (routed, shared)
        hidden = routed.shape[-1]
        leading = residual.shape[:-1]
        if any(t.shape != (*leading, hidden) for t in wr_updates):
            raise ValueError("shortcut updates must have the residual's leading dimensions")
        current, saved, outputs = forward(
            residual.view(-1, streams * hidden),
            tuple(t.contiguous().view(-1, hidden) for t in wr_updates),
            wr_write_logits=write,
            wr_retain_logits=retain,
            wr_read_logits=reads,
            rmsnorm_gammas=gammas,
            outputs=tuple(use[0] if len(use) == 1 else "both" for use in uses),
            inference=ctx is None,
            **forward_options,
        )
        result = [current.view_as(residual)]
        for use, output, mxfp8_columnwise_slot, bf16_replay_slot in zip(
            uses, outputs, mxfp8_columnwise_slots, bf16_replay_slots
        ):
            mx, plain = output if isinstance(output, tuple) else (output, output)
            if ctx is not None and mxfp8_columnwise_slot is not None:
                # Detached views survive checkpointed GEMM recomputation. Pin the slot
                # to the underlying rowwise data they all share.
                data = mx._rowwise_data
                base = data if data._base is None else data._base
                base._shortcut_columns = mxfp8_columnwise_slot
            if ctx is not None and bf16_replay_slot is not None:
                plain_base = plain if plain._base is None else plain._base
                plain_base._shortcut_bf16 = bf16_replay_slot
            for fmt in use:
                tensor = mx if fmt == "mxfp8" else plain
                result.append(tensor.view(*leading, hidden))
        result = tuple(result)
        if ctx is None:
            return result
        ctx.replay_before_backward = (
            previous_replay_interval.take() if previous_replay_interval is not None else None
        )
        # Only save the input residual directly when replay won't supply it.
        ctx.predecessor = None
        if replay_interval is not None:
            ctx.predecessor = replay_interval.record(
                residual, current, saved, mxfp8_columnwise_slots, bf16_replay_slots
            )
            residual = None
        ctx.save_for_backward(
            saved.update, saved.coefficients, *saved.gammas, *saved.rstd, residual
        )
        # Autograd owns the saved tensors. Keep only the other SavedWrite fields here.
        ctx.write_metadata = (
            saved.controller_sizes,
            streams,
            saved.has_retention,
            len(wr_updates),
            saved.compact_scales_for_tp,
        )
        ctx.leading, ctx.reader_count = leading, count
        ctx.backward_options = backward_options
        # Controller and norm weight parameters whose gradients may accumulate in the kernel.
        ctx.parameters = (
            (write, retain, *reader_params) if fuse else (None,) * (2 + len(reader_params))
        )
        ctx.set_materialize_grads(False)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, carry, *flat):
        """Fused seam backward; the replay interval supplies the predecessor."""
        from .backward_kernel import backward
        from .kernel_utils import SavedWrite

        if not hasattr(ctx, "predecessor"):
            raise RuntimeError("fused seams do not support a retained graph's second backward")
        if ctx.replay_before_backward is not None:
            ctx.replay_before_backward.materialize()
            del ctx.replay_before_backward
        update, coefficients, *readers, previous = ctx.saved_tensors
        count = ctx.reader_count
        saved = SavedWrite(
            update,
            coefficients,
            tuple(readers[:count]),
            tuple(readers[count:]),
            *ctx.write_metadata,
        )
        hidden = update.shape[1]
        streams, leading = saved.num_streams, ctx.leading
        if ctx.predecessor is not None:
            previous = ctx.predecessor.residual
            if previous is None:
                raise RuntimeError("seam backward ran before its closing residual write")
        del ctx.predecessor
        previous = previous.view(-1, streams * hidden)
        dy = [g.contiguous().view(-1, hidden) if g is not None else None for g in flat]
        # Only the last reader can have two outputs. The kernel adds their live gradients in FP32.
        if len(dy) > count:
            second = dy.pop()
            if dy[-1] is None:
                dy[-1] = second
            elif second is not None:
                dy[-1] = (dy[-1], second)
        dc = None if carry is None else carry.contiguous().view_as(previous)
        # A missing reader gets no read or norm weight gradient (its parameters' main_grad stays
        # untouched), although the kernel materializes a zero dy for it.
        active = (True, True) + tuple(g is not None for g in dy) * 2
        targets = tuple(
            _main_grad_target(p) if used else None for p, used in zip(ctx.parameters, active)
        )
        grads = backward(
            saved, previous, dy, dc, grid="auto", main_grads=targets, **ctx.backward_options
        )
        routed = grads[1].view(*leading, hidden)
        shared = None
        if saved.update_count == 2:
            # A shortcut add shares one gradient tensor when both producers use the same format.
            shared = routed if grads[2] is grads[1] else grads[2].view(*leading, hidden)
        param_grads = list(grads[1 + saved.update_count :])
        for j, (parameter, target, used) in enumerate(zip(ctx.parameters, targets, active)):
            if not used:
                param_grads[j] = None
            elif target is not None:
                param_grads[j] = _accumulated(parameter)
        grads = (grads[0].view(*leading, streams * hidden), routed, shared, *param_grads)
        return (None,) + tuple(
            g if needed else None for g, needed in zip(grads, ctx.needs_input_grad[1:])
        )


def _main_grad_target(parameter):
    """``(main_grad, dtype)`` when the kernel may accumulate ``parameter``'s gradient itself: the
    Megatron DDP contract Transformer Engine's fused weight-gradient accumulation follows (a
    ``main_grad`` and the ``grad_added_to_main_grad`` flag, without overwrite or FSDP), else
    None."""
    if (
        parameter is None
        or not parameter.requires_grad
        or getattr(parameter, "main_grad", None) is None
        or not parameter.main_grad.is_contiguous()
        or not hasattr(parameter, "grad_added_to_main_grad")
        or getattr(parameter, "overwrite_main_grad", False)
        or hasattr(parameter, "__fsdp_param__")
    ):
        return None
    return parameter.main_grad, parameter.dtype


def _accumulated(parameter):
    """Mark ``parameter``'s gradient as accumulated and return a placeholder, which DDP's hook
    drops (zeros when it adds it anyway, ``zero_out_wgrad``)."""
    parameter.grad_added_to_main_grad = True
    zero = getattr(parameter, "zero_out_wgrad", False)
    try:
        from transformer_engine.pytorch.module.base import get_dummy_wgrad
    except ImportError:
        if zero:
            return torch.zeros(parameter.shape, dtype=parameter.dtype, device=parameter.device)
        return torch.empty(parameter.shape, dtype=parameter.dtype, device=parameter.device)
    return get_dummy_wgrad(list(parameter.shape), parameter.dtype, zero=zero)


@lru_cache
def _trains_on(device_index: int) -> bool:
    from .configs import qualified_device

    return qualified_device(torch.cuda.get_device_properties(device_index))


def fused_seam(
    pending_write,
    wr_read_logits,
    rmsnorm_gammas,
    *,
    wr_num_streams,
    reader_output_formats,
    fp32_residual_connection,
    return_last_reader_pair,
    reader_compact_scales_for_tp,
    wr_update_grad_formats,
    wr_update_grad_compact_scales_for_tp,
    replay_interval,
    previous_replay_interval,
    rmsnorm_epsilon,
    batch_invariant,
    fuse_wgrad_accumulation,
):
    """Write one branch's update and prepare the next branch inputs in one kernel.

    A seam joins a deferred wide-residual (WR) write to one or two reads. Each reader
    mixes the updated streams in FP32 before the residual is rounded for storage.
    For each token, RMSNorm maps that mix x to gamma * x / sqrt(mean(x**2) + epsilon).
    MXFP8 readers quantize this result directly from FP32. With two readers, the
    compute branch comes first and the shortcut branch second.

    S is the number of streams, H is the hidden width of one stream, and ... denotes
    the shared token and batch dimensions. Only the first S entries of a logit vector
    of length P >= S are used.

    pending_write [PendingWideResidualWrites]: Incoming residual [..., S * H], one or
        two BF16 updates [..., H], write logits [P] and optional retention logits [P].
        The write logits control how much of the update each stream adds. Without
        retention logits, each stream keeps its full prior value. A shortcut add
        sums the routed and shared updates and rounds to BF16 before the write.
    wr_read_logits [Sequence[Tensor]]: One BF16 or FP32 vector [P] per reader. Its S active logits
        pass through sigmoid to weight the streams in that reader's sum.
    rmsnorm_gammas [Sequence[Tensor]]: One learned BF16 scale [H] per reader, in the
        same order as wr_read_logits. Each scale multiplies the normalized features.
    wr_num_streams [int]: Number of residual streams S packed into the last dimension.
    reader_output_formats [Sequence[str | tuple[str, ...]]]: One format per reader,
        "bf16" or rowwise "mxfp8". The last reader can request a pair in consumer
        order. The aliases "both" and "mxfp8_bf16" return (BF16, MXFP8) for the
        router and shared expert, respectively.
    fp32_residual_connection [bool]: Require an FP32 residual if True. Otherwise accept
        BF16 or FP32. The write preserves the input dtype.
    return_last_reader_pair [bool]: When both consumers use the same format, return
        the last reader's tensor twice. A mixed-format request always returns a pair.
    reader_compact_scales_for_tp [Sequence[bool]]: One flag per reader. True lays out
        MXFP8 scales for a tensor-parallel all-gather, including during replay.
        False keeps the local GEMM layout.
    wr_update_grad_formats [Sequence[str] | None]: Gradient format ("bf16" or "mxfp8")
        for each producer, routed then shared if present. None disables MXFP8 gradient
        handoff and sends BF16 gradients to all producers.
    wr_update_grad_compact_scales_for_tp [bool]: Lay out MXFP8 update-gradient scales
        for a tensor-parallel all-gather instead of a local GEMM.
    replay_interval [ReplayInterval | None]: Record this write for backward to rebuild
        checkpointed residuals or columnwise MXFP8 inputs for weight gradients.
        Required for MXFP8 readers when gradients are enabled.
    previous_replay_interval [ReplayInterval | None]: Interval closed by this write.
        Its replay runs at the start of this seam's backward. The loss must depend
        on the closing write for replay to run.
    rmsnorm_epsilon [float]: Add this to each reader's mean square before taking the
        reciprocal square root.
    batch_invariant [bool]: Use the same inference kernel schedule across batch sizes.
    fuse_wgrad_accumulation [bool]: Accumulate eligible WR logit and RMSNorm weight
        gradients directly into Megatron DDP's main_grad buffers.

    Returns:
        (updated_residual, *reader_outputs). The residual has shape [..., S * H].
        Each reader returns one normalized activation [..., H] or, for the last
        reader with two consumers, a pair of activations of that shape.
    """
    residual = pending_write.residual
    with_grad = torch.is_grad_enabled()
    validate_input(
        residual,
        pending_write.routed.shape[-1],
        wr_num_streams,
        inference=not with_grad,
        require_fp32=fp32_residual_connection,
    )
    count = len(wr_read_logits)
    uses = tuple(
        _consumer_formats(fmt, last=i == count - 1) for i, fmt in enumerate(reader_output_formats)
    )
    if not 1 <= count == len(rmsnorm_gammas) == len(uses) <= 2:
        raise ValueError(
            f"expected one or two readers with matching arguments, got {count} read logits, "
            f"{len(rmsnorm_gammas)} norm weights and {len(uses)} output formats"
        )
    if len(uses[-1]) == 2 and uses[-1][0] == uses[-1][1]:
        return_last_reader_pair = True
        uses = (*uses[:-1], uses[-1][:1])
    mxfp8_columnwise_slots = tuple(
        ColumnSlot() if with_grad and "mxfp8" in use else None for use in uses
    )
    bf16_replay_slots = tuple(
        (
            ActivationSlot()
            if with_grad
            and replay_interval is not None
            and replay_interval.checkpoint_residuals
            and "bf16" in use
            else None
        )
        for use in uses
    )
    forward_options = dict(
        wr_num_streams=wr_num_streams,
        rmsnorm_epsilon=rmsnorm_epsilon,
        batch_invariant=batch_invariant,
        output_fp8_compact_scales_for_tp=reader_compact_scales_for_tp,
    )
    backward_options = dict(
        wr_update_grad_formats=wr_update_grad_formats,
        output_fp8_compact_scales_for_tp=wr_update_grad_compact_scales_for_tp,
    )
    options = (
        replay_interval,
        previous_replay_interval,
        uses,
        mxfp8_columnwise_slots,
        bf16_replay_slots,
        fuse_wgrad_accumulation,
        forward_options,
        backward_options,
    )
    write_inputs = (
        residual,
        pending_write.routed,
        pending_write.shared,
        pending_write.write,
        pending_write.retain,
    )
    if with_grad:
        if replay_interval is not None and not isinstance(replay_interval, ReplayInterval):
            raise ValueError("replay_interval must be a ReplayInterval or None")
        if replay_interval is None and any(mxfp8_columnwise_slots):
            raise ValueError("MXFP8 training readers require a ReplayInterval")
        if residual.is_cuda and not _trains_on(residual.device.index):
            raise ValueError(
                "training through the fused shortcut seams requires a qualified GB300 (SM 10.3) "
                f"or Rubin (SM 10.7) GPU; got {torch.cuda.get_device_name(residual.device)}"
            )
        flat = _Boundary.apply(options, *write_inputs, *wr_read_logits, *rmsnorm_gammas)
        for fmt, tensor in zip((fmt for use in uses for fmt in use), flat[1:]):
            if fmt == "mxfp8":
                # TE caches requires_grad before autograd attaches this seam.
                tensor.requires_grad_(True)
    else:
        flat = _Boundary.forward(None, options, *write_inputs, *wr_read_logits, *rmsnorm_gammas)

    if len(uses[-1]) == 2:
        return (*flat[:-2], flat[-2:])
    if return_last_reader_pair:
        return (*flat[:-1], (flat[-1], flat[-1]))
    return flat


def _consumer_formats(fmt, *, last):
    """Expand a reader format into operands in caller order."""
    if isinstance(fmt, str):
        fmt = ("bf16", "mxfp8") if fmt in ("both", "mxfp8_bf16") else (fmt,)
    use = tuple(fmt)
    if not 1 <= len(use) <= (2 if last else 1) or any(f not in ("bf16", "mxfp8") for f in use):
        raise ValueError(
            f"invalid output formats {use!r}. Each consumer takes BF16 or MXFP8, "
            "and only the last reader may have two consumers"
        )
    return use


@dataclass(frozen=True)
class PendingWideResidualWrites:
    """A branch output not yet written to the wide residual.

    The next seam kernel writes it together with that layer's read/RMSNorm(s). A MoE output is
    a shortcut add of ``routed`` and ``shared``; a single branch update (a lone layer's output)
    leaves ``shared`` None. ``write``/``retain`` are the writing connection's logits
    (``retain`` None is fixed identity retention).
    """

    residual: torch.Tensor
    routed: torch.Tensor
    shared: torch.Tensor | None
    write: torch.Tensor
    retain: torch.Tensor | None
