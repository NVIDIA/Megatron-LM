# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GTP lifecycle adapter for symmetric-memory token-routed embedding lookup.

Delegates the symmetric-memory kernels, barriers, and shard window management to
:mod:`megatron.core.ops.embedding.symm_embedding`, while adapting GTP-specific parameter
metadata (``group``, ``_unsharded_shape``, ``_wgrad_accum_window``, ``main_grad``, and
DDP ``_handle_megatron_grad_accum``) and GTP iteration/backward fences.
"""

from __future__ import annotations

from typing import Optional

import torch

from megatron.core.ops.embedding.symm_embedding import (
    HAVE_SYMM_MEM,
    HAVE_TRITON,
    SymmShardedEmbedding,
)

__all__ = [
    "HAVE_SYMM_MEM",
    "HAVE_TRITON",
    "end_symm_embedding_forward_iteration",
    "finalize_symm_embedding_grads",
    "flush_symm_embedding_grad",
    "get_or_init_symm_embedding_state",
    "reset_symm_embedding_state",
    "symm_embedding_backward",
    "symm_embedding_forward",
]


# Keyed by id(sharded_weight). Maps to SymmShardedEmbedding, or None if ineligible/unsupported.
_SYMM_EMBED_STATES: dict[int, Optional[SymmShardedEmbedding]] = {}
_PENDING_SYMM_EMBED_GRADS: set = set()


def get_or_init_symm_embedding_state(
    sharded_weight: torch.Tensor,
) -> Optional[SymmShardedEmbedding]:
    """Return the symmetric-memory table for ``sharded_weight``, or None to fall back to AG+RS."""
    if not (HAVE_TRITON and HAVE_SYMM_MEM):
        return None
    key = id(sharded_weight)
    if key in _SYMM_EMBED_STATES:
        return _SYMM_EMBED_STATES[key]

    # Do not allocate symmetric windows during CUDA-graph capture; warmup initializes them first.
    if sharded_weight.is_cuda and torch.cuda.is_current_stream_capturing():
        return None

    group = getattr(sharded_weight, "group", None)
    orig_shape = getattr(sharded_weight, "_unsharded_shape", None)
    if orig_shape is None:
        orig_shape = getattr(sharded_weight, "_original_shape", None)
    if (
        orig_shape is None
        or len(orig_shape) != 2
        or int(sharded_weight.shape[1]) != int(orig_shape[1])
    ):
        _SYMM_EMBED_STATES[key] = None
        return None

    table = SymmShardedEmbedding.try_create(
        sharded_weight,
        group,
        total_vocab=int(orig_shape[0]),
        debug_name=getattr(sharded_weight, "_debug_name", "embedding"),
        nvtx_prefix="gtp_symm_embedding",
    )
    _SYMM_EMBED_STATES[key] = table
    if table is not None:
        sharded_weight._need_weight_prefetch = False
        sharded_weight._need_weight_prefetch_bwd = False
    return table


def symm_embedding_forward(
    ids: torch.Tensor, sharded_weight: torch.Tensor, state: SymmShardedEmbedding
) -> torch.Tensor:
    """Lookup ``ids`` directly from peers' symmetric weight shards."""
    return state.forward(ids, sharded_weight)


def symm_embedding_backward(
    ids: torch.Tensor,
    grad_output: torch.Tensor,
    sharded_weight: torch.Tensor,
    state: SymmShardedEmbedding,
    *,
    calculate_per_token_loss: bool,
) -> Optional[torch.Tensor]:
    """Scatter-accumulate ``grad_output`` into peer symmetric FP32 grad shards."""
    can_accum = sharded_weight._can_accumulate_wgrad()
    if can_accum:
        sharded_weight._wgrad_accum_window.record_backward()

    was_dirty = state.grad_dirty
    state.backward(ids, grad_output)
    if not was_dirty and state.grad_dirty:
        _PENDING_SYMM_EMBED_GRADS.add(sharded_weight)

    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        has_inflight_wgrad_reduce_scatters,
    )

    defer_to_fence = (
        getattr(sharded_weight, "main_grad", None) is not None
        and has_inflight_wgrad_reduce_scatters()
    )

    if not can_accum:
        if defer_to_fence:
            return None
        return flush_symm_embedding_grad(
            sharded_weight, calculate_per_token_loss=calculate_per_token_loss
        )

    if (
        sharded_weight._wgrad_accum_window.ready_to_reduce
        and sharded_weight._wgrad_accum_buf is None
        and not defer_to_fence
    ):
        flush_symm_embedding_grad(sharded_weight, calculate_per_token_loss=calculate_per_token_loss)
    return None


def flush_symm_embedding_grad(
    sharded_weight: torch.Tensor, *, calculate_per_token_loss: bool, fire_grad_ready: bool = True
) -> Optional[torch.Tensor]:
    """Wait for all peers' remote gradient scatters and fold into ``main_grad`` (or return it)."""
    state = _SYMM_EMBED_STATES.get(id(sharded_weight))
    if state is None or not state.grad_dirty:
        _PENDING_SYMM_EMBED_GRADS.discard(sharded_weight)
        return None

    scale = 1.0 if calculate_per_token_loss else (1.0 / state.world_size)
    main_grad = getattr(sharded_weight, "main_grad", None)
    ret = None
    if main_grad is not None:
        state.flush_grad(dst=main_grad, scale=scale, accumulate=True)
        if fire_grad_ready:
            sharded_weight._handle_megatron_grad_accum(sharded_weight)
    else:
        ret = state.flush_grad(scale=scale, out_dtype=sharded_weight.dtype)

    _PENDING_SYMM_EMBED_GRADS.discard(sharded_weight)
    return ret


def end_symm_embedding_forward_iteration() -> None:
    """Mark published weight shards stale after a step (or eval pass) ends."""
    for state in _SYMM_EMBED_STATES.values():
        if state is not None:
            state.mark_weight_stale()


def finalize_symm_embedding_grads(*, calculate_per_token_loss: bool) -> None:
    """Flush any outstanding symmetric embedding gradients at the GTP backward fence."""
    for param in list(_PENDING_SYMM_EMBED_GRADS):
        # If the parameter also accumulated into _wgrad_accum_buf (e.g. tied output weight),
        # let flush_accumulated_wgrad() fire grad_ready once after adding both contributions.
        fire_ready = getattr(param, "_wgrad_accum_buf", None) is None
        flush_symm_embedding_grad(
            param, calculate_per_token_loss=calculate_per_token_loss, fire_grad_ready=fire_ready
        )
        window = getattr(param, "_wgrad_accum_window", None)
        if fire_ready and window is not None:
            window.reset()
    _PENDING_SYMM_EMBED_GRADS.clear()


def reset_symm_embedding_state() -> None:
    """Clear per-weight symmetric embedding state on model teardown / reset."""
    for state in _SYMM_EMBED_STATES.values():
        if state is not None:
            state.destroy()
    _SYMM_EMBED_STATES.clear()
    _PENDING_SYMM_EMBED_GRADS.clear()
