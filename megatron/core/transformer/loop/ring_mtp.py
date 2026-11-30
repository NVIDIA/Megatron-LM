# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The differentiable activation crossing a repeated-MTP depth boundary."""

import torch

from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region


def pack_mtp_prefix(states, canonical_kv, cp_group):
    """Send one copy of the CP-global key distributed over the pipeline lanes."""
    rows, batch, _ = states[0].shape
    if canonical_kv.shape[:3] != (rows * cp_group.size(), batch, 1):
        raise ValueError("Repeated MTP requires a canonical CP-global single-head latent KV")
    if canonical_kv.dtype != states[0].dtype:
        raise ValueError("Repeated MTP states and latent KV must share a wire dtype")
    shard = canonical_kv.narrow(0, cp_group.rank() * rows, rows).squeeze(2)
    return torch.cat([*states, shard], dim=-1)


def unpack_mtp_prefix(packet, depth, hidden_size, kv_width, cp_group):
    """Recover earlier drafts and canonical KV, with a reduce-scatter KV adjoint."""
    if packet.size(-1) != (1 + depth) * hidden_size + kv_width:
        raise ValueError("Invalid repeated-MTP prefix packet width")
    *states, shard = packet.split([hidden_size] * (1 + depth) + [kv_width], dim=-1)
    key = shard.contiguous().unsqueeze(2)
    if cp_group.size() > 1:
        key = gather_from_sequence_parallel_region(key, group=cp_group)
    return [state.contiguous() for state in states], key
