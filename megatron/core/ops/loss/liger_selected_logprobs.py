# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Selected-token log-probabilities fused with the vocab-parallel output projection.

``liger_selected_logprobs`` is a GPT ``output_processor``: it takes the final hidden states
and the output layer's local vocabulary shard and returns ``log p(label)`` per token without
materializing logits. Liger's tensor-parallel fused linear cross entropy projects and reduces
the vocabulary in token chunks (or in one CUTLASS kernel on Hopper/Blackwell when its native
extension is installed) and recomputes the projection in backward, so neither the
``[tokens, vocab / tp]`` logits nor their gradient are ever stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Optional

import torch

from megatron.core.ops._backends import require
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region


@cache
def _fused_linear_ce():
    library = require(
        "liger_kernel.ops.fused_linear_scaled_cross_entropy",
        "LigerFusedLinearScaledCrossEntropyTPFunction",
        min_version="0.8.6",
        dist="liger-kernel",
        needed_by="Liger fused selected-token log-probabilities",
    )
    return library.LigerFusedLinearScaledCrossEntropyTPFunction


@cache
def _configure_api():
    return require(
        "liger_kernel.ops.configure",
        "configure",
        min_version="0.8.6",
        dist="liger-kernel",
        needed_by="Liger fused selected-token log-probabilities",
    )


# Per-call token capacity reserved for Liger's native (CUTLASS + NVSHMEM) path, or None when the
# native path was not configured and Liger runs its chunked torch fallback.
_native_tokens: Optional[int] = None


def configure_liger_selected_logprobs(
    *, tp_group, max_tokens: int, hidden_size: int, local_vocab_size: int, bootstrap_group=None
) -> bool:
    """Set up Liger's native kernel for ``liger_selected_logprobs``; collective, call at setup.

    The native path (bf16 on Hopper/Blackwell with liger-cute-kernels installed) bootstraps
    NVSHMEM and sizes its symmetric workspace up front; that capacity cannot grow later. Every
    rank of ``bootstrap_group`` (default: WORLD) must call this with the same capacities, passing
    its own tensor-parallel group. ``max_tokens`` is the largest per-rank token count of one call
    after the sequence-parallel gather; larger calls run in chunks of that size.

    Returns False, with a warning from Liger, when liger-cute-kernels is missing or the GPU is
    unsupported; the fused path then uses Liger's torch fallback, which needs no setup.
    """
    global _native_tokens
    api = _configure_api()
    configured = api.configure(
        process_groups={"tp": tp_group},
        bootstrap_group=bootstrap_group,
        flsce=api.FusedLinearCrossEntropyConfig(
            max_tokens=max_tokens,
            hidden_size=hidden_size,
            local_vocab_size=local_vocab_size,
            group="tp",
        ),
    )
    if configured:
        _native_tokens = max_tokens
    return configured


def check_liger_selected_logprobs_available() -> None:
    """Raise ImportError now, rather than in the first forward, when Liger is missing."""
    _fused_linear_ce()


@dataclass
class SelectedLogprobsContext:
    """``output_processor_context`` for ``liger_selected_logprobs``.

    Attributes:
        labels: global token ids ``[b, s]``, one per hidden state, in the model's
            batch-major layout.
        out_dtype: dtype of the returned log-probabilities.
    """

    labels: torch.Tensor
    out_dtype: torch.dtype


def liger_selected_logprobs(
    *, hidden_states, output_layer, output_weight, context, config, **unused
) -> torch.Tensor:
    """Return ``log p(labels)`` as ``[b, s]`` from hidden states ``[s(/tp), b, h]``.

    The input gradient leaves Liger already reduced over the tensor-parallel group, which
    is what the output layer's own ``copy_to_tensor_model_parallel_region`` would produce;
    under sequence parallelism the all-gather here therefore splits the gradient instead of
    reduce-scattering it. The weight gradient is this rank's vocabulary shard.
    """
    del unused
    if getattr(config, "use_mup", False) and getattr(config, "mup_output_mult", 1.0) != 1.0:
        raise ValueError("Liger selected log-probabilities do not support MuP output scaling")
    if getattr(output_layer, "bias", None) is not None:
        raise ValueError("Liger selected log-probabilities require a bias-free output layer")
    tp_group = output_layer.tp_group
    weight = output_weight if output_weight is not None else output_layer.weight

    if output_layer.sequence_parallel:
        hidden_states = gather_from_sequence_parallel_region(
            hidden_states, tensor_parallel_output_grad=False, group=tp_group
        )
    labels = context.labels
    s, b, h = hidden_states.shape
    if labels.shape != (b, s):
        raise ValueError(
            f"labels {tuple(labels.shape)} do not match hidden states {(s, b, h)} as [b, s]"
        )
    # Batch-major token order so the result reshapes straight to [b, s].
    tokens = hidden_states.transpose(0, 1).reshape(b * s, h)
    if tokens.dtype != weight.dtype:
        tokens = tokens.to(weight.dtype)
    labels = labels.reshape(-1).to(torch.int64)
    # Only bf16 inputs take the native path; the fallback has no capacity limit.
    capacity = _native_tokens if tokens.dtype == torch.bfloat16 else None
    fused = _fused_linear_ce()
    if capacity is None or b * s <= capacity:
        nll = fused.apply(tokens, weight, labels, tp_group)
    else:
        nll = torch.cat(
            [
                fused.apply(tokens[i : i + capacity], weight, labels[i : i + capacity], tp_group)
                for i in range(0, b * s, capacity)
            ]
        )
    return (-nll).view(b, s).to(context.out_dtype)
