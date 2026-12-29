# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Preserve the ordering of received expert rows under non-reentrant checkpointing."""

from copy import copy

import torch


def save_routing(ctx, buffer, offsets, mark_not_offload) -> None:
    """Save the dispatch mapping with the operands that it indexes.

    EP can deliver tokens within an expert in a different order on replay.
    Keeping a forward-only buffer reference silently pairs the recomputed
    operands with the original permutation, even when expert counts agree.
    """
    if (
        ctx.buffer is not buffer
        or ctx.expert_token_offsets is not offsets
        or not ctx.to_save
        or buffer.eager
        or buffer.zero_copy
    ):
        raise RuntimeError("Unsupported FusedMoE routing context or receive mode")
    handle = buffer.handle_mem
    if (
        handle.dtype != torch.uint8
        or offsets.dtype != torch.int64
        or handle.device != offsets.device
    ):
        raise RuntimeError("Invalid FusedMoE dispatch handle or expert offsets")

    # TE and MCore offload each consult their own marker. Only the original
    # activation payload should be copied to host.
    mark_not_offload(handle, offsets)
    handle._do_not_offload = True
    offsets._do_not_offload = True
    ctx.save_for_backward(*ctx.to_save, handle, offsets)
    # Dispatch and combine may still hold this buffer. Strip the references
    # only from the holder saved in this invocation's autograd context.
    ctx.buffer = copy(buffer)
    ctx.buffer.handle_mem = None
    ctx.expert_token_offsets = None


def restore_routing(ctx):
    """Bind the matching handle and offsets in a backward-local copy of the context."""
    if ctx.buffer.handle_mem is not None or ctx.expert_token_offsets is not None:
        raise RuntimeError("Stale FusedMoE routing state before unpack")
    if not ctx.saved_tensors or len(ctx.saved_tensors) < 3:
        raise RuntimeError("Missing FusedMoE operands or routing state")
    restored = copy(ctx)
    restored.buffer = copy(ctx.buffer)
    restored.saved_tensors = ctx.saved_tensors[:-2]
    restored.buffer.handle_mem, restored.expert_token_offsets = ctx.saved_tensors[-2:]
    return restored
