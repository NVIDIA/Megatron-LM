# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Backbone freezing, optimizer parameter filtering, and QKV warm-start for MemT-1.0-Pro."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from megatron.bridge.models.memt.modeling.memory_block import MemTMemoryBlock

MEMT_MODULE_ATTR = "memt_memory"
MEMT_PARAM_MARKER = f".{MEMT_MODULE_ATTR}."


def is_memt_parameter_name(name: str) -> bool:
    """Return ``True`` if ``name`` belongs to a :class:`MemTMemoryBlock` parameter."""
    return MEMT_PARAM_MARKER in name or name.startswith(f"{MEMT_MODULE_ATTR}.")


def iter_memt_blocks(
    model: nn.Module | list[nn.Module] | tuple[nn.Module, ...],
) -> Iterator[tuple[str, MemTMemoryBlock]]:
    """Yield ``(module_name, block)`` for every :class:`MemTMemoryBlock` inside ``model``."""
    modules = model if isinstance(model, (list, tuple)) else [model]
    for root in modules:
        for name, sub in root.named_modules():
            if isinstance(sub, MemTMemoryBlock):
                yield name, sub


def freeze_backbone_except_memt(
    model: nn.Module | list[nn.Module] | tuple[nn.Module, ...],
) -> tuple[int, int]:
    """Freeze all non-MemT parameters while keeping every MemT memory parameter trainable.

    Call before constructing the DDP wrapper or distributed optimizer so Megatron builds
    gradient buffers only for trainable memory parameters.

    Args:
        model: A single model chunk or list/tuple of virtual pipeline chunks.

    Returns:
        Tuple ``(trainable_numel, frozen_numel)`` across ``model``.
    """
    modules = model if isinstance(model, (list, tuple)) else [model]
    memt_param_ids = {
        id(param) for _, block in iter_memt_blocks(modules) for param in block.parameters()
    }
    trainable = 0
    frozen = 0
    seen: set[int] = set()
    for root in modules:
        for param in root.parameters():
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            is_memt = pid in memt_param_ids
            param.requires_grad_(is_memt)
            if is_memt:
                trainable += param.numel()
            else:
                frozen += param.numel()
    return trainable, frozen


def get_memt_param_groups(
    model: nn.Module | list[nn.Module] | tuple[nn.Module, ...],
    *,
    weight_decay: float = 0.01,
    lr: float | None = None,
) -> list[dict[str, Any]]:
    """Build optimizer parameter groups containing only trainable MemT parameters.

    Parameters marked with ``_no_weight_decay = True`` (decay scales, decay biases,
    normalization gains, and biases) are placed into a zero-weight-decay group.
    """
    modules = model if isinstance(model, (list, tuple)) else [model]
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()
    for _, block in iter_memt_blocks(modules):
        for param in block.parameters():
            pid = id(param)
            if pid in seen or not param.requires_grad:
                continue
            seen.add(pid)
            if getattr(param, "_no_weight_decay", False) or param.ndim <= 1:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    groups: list[dict[str, Any]] = []
    if decay_params:
        group: dict[str, Any] = {"params": decay_params, "weight_decay": weight_decay}
        if lr is not None:
            group["lr"] = lr
        groups.append(group)
    if no_decay_params:
        group = {"params": no_decay_params, "weight_decay": 0.0}
        if lr is not None:
            group["lr"] = lr
        groups.append(group)
    return groups


@torch.no_grad()
def seed_memt_from_self_attention(attention: nn.Module) -> bool:
    """Warm-start ``attention.memt_memory`` Q/K/V weights from ``attention.linear_qkv``.

    Supports TP=1 grouped-query attention where ``linear_qkv.weight`` packs
    ``[q_group, k_group, v_group]`` per KV group.

    Returns:
        ``True`` if seeding was performed, ``False`` if ``attention`` has no ``memt_memory``.
    """
    block = getattr(attention, MEMT_MODULE_ATTR, None)
    if not isinstance(block, MemTMemoryBlock):
        return False
    linear_qkv = getattr(attention, "linear_qkv", None)
    if linear_qkv is None or not hasattr(linear_qkv, "weight"):
        raise ValueError("Cannot seed MemT QKV: attention module lacks linear_qkv.weight.")

    config = attention.config
    num_heads = config.num_attention_heads
    num_groups = config.num_query_groups
    head_dim = config.kv_channels
    hidden_size = config.hidden_size
    if block.num_kv_heads % num_groups != 0:
        raise ValueError(
            f"MemT num_kv_heads ({block.num_kv_heads}) must be a multiple of backbone "
            f"num_query_groups ({num_groups}) for QKV seeding."
        )
    weight = linear_qkv.weight.detach()
    expected_rows = (num_heads + 2 * num_groups) * head_dim
    if weight.shape != (expected_rows, hidden_size):
        raise ValueError(
            f"Unexpected linear_qkv.weight shape {tuple(weight.shape)}; "
            f"expected {(expected_rows, hidden_size)} (TP=1 without attention output gate)."
        )
    q_per_group = (num_heads // num_groups) * head_dim
    grouped = weight.view(num_groups, q_per_group + 2 * head_dim, hidden_size)
    q_w, k_w, v_w = grouped.split((q_per_group, head_dim, head_dim), dim=1)
    repeats = block.num_kv_heads // num_groups
    block.seed_qkv_from_backbone(
        q_w.reshape(-1, hidden_size),
        k_w.repeat_interleave(repeats, dim=0).reshape(-1, hidden_size),
        v_w.repeat_interleave(repeats, dim=0).reshape(-1, hidden_size),
    )
    return True


@torch.no_grad()
def seed_all_memt_from_backbone(
    model: nn.Module | list[nn.Module] | tuple[nn.Module, ...],
) -> list[str]:
    """Warm-start every attached :class:`MemTMemoryBlock` in ``model`` from its parent attention."""
    modules = model if isinstance(model, (list, tuple)) else [model]
    seeded: list[str] = []
    for root in modules:
        for name, sub in root.named_modules():
            if isinstance(getattr(sub, MEMT_MODULE_ATTR, None), MemTMemoryBlock):
                if seed_memt_from_self_attention(sub):
                    seeded.append(name)
    return seeded
