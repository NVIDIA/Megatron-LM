# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Checkpoint mappings for GTP weight shards."""

from dataclasses import replace

import torch

from megatron.core.dist_checkpointing.mapping import ReplicaId, ShardedTensor, ShardedTensorFactory
from megatron.core.transformer.utils import cat_with_oom_fallback


def make_gtp_swiglu_sharded_factory(
    original_sh_ten: ShardedTensor,
    sharded_offsets: tuple,
    singleton_local_shards: bool,
    gtp_size: int,
) -> ShardedTensorFactory:
    """Map contiguous GTP slices of a TP-local gate/up pair to checkpoint regions.

    Each local tile can belong to either half. Only unpadded shards with even
    local row counts are supported; merging restores the original row slice.
    """
    prepend_axis_num = len(sharded_offsets)
    local_axis_size = original_sh_ten.local_shape[0]
    rank_offset = original_sh_ten.global_offset[prepend_axis_num] // local_axis_size
    axis_frag = original_sh_ten.axis_fragmentations[prepend_axis_num]
    pad_length = getattr(original_sh_ten, "gtp_pad_length", 0)
    tp_rank, gtp_rank = divmod(rank_offset, gtp_size)
    tp_size = axis_frag // gtp_size

    @torch.no_grad()
    def build(
        key: str, tensor: torch.Tensor, replica_id: ReplicaId, flattened_range: slice | None
    ) -> list[ShardedTensor]:
        assert not pad_length, "SwiGLU checkpoint mapping requires unpadded GTP FC1 shards."
        assert local_axis_size % 2 == 0, (
            "GTP checkpoint mapping requires two equal row tiles; "
            f"got {local_axis_size} local rows."
        )
        pieces = []
        for tile_idx, tile in enumerate(torch.chunk(tensor, 2, dim=0)):
            # Two tiles per rank; each TP-local gate/up half contains gtp_size tiles.
            half_idx, half_offset = divmod(2 * gtp_rank + tile_idx, gtp_size)
            # Position within the selected gate/up half across all TP ranks.
            tile_rank = tp_rank * gtp_size + half_offset
            if singleton_local_shards:
                tile_key = key + ("_w" if half_idx == 0 else "_v")
                tile_frag = axis_frag
            else:
                tile_key = key
                # A shared key stores all gate tiles before all up tiles.
                tile_rank += half_idx * tp_size * gtp_size
                tile_frag = axis_frag * 2
            pieces.append(
                ShardedTensor.from_rank_offsets(
                    tile_key,
                    tile,
                    *sharded_offsets,
                    (prepend_axis_num, tile_rank, tile_frag),
                    replica_id=replica_id,
                    prepend_axis_num=prepend_axis_num,
                )
            )
        return pieces

    return ShardedTensorFactory(
        original_sh_ten.key,
        original_sh_ten.data,
        build,
        cat_with_oom_fallback,
        original_sh_ten.replica_id,
        flattened_range=original_sh_ten.flattened_range,
    )


def make_whole_matrix_single_grouped_checkpoint_factory(
    param, expert_shards, *, swiglu_factories=None
) -> ShardedTensorFactory:
    """Map owned single-GroupedTensor slices to canonical per-expert checkpoint keys."""
    if not expert_shards:
        raise ValueError("expert_shards must be non-empty.")

    first_key = expert_shards[0][1].key

    def _derive_key_prefix(key: str) -> str:
        if key == first_key:
            return ""
        if key.endswith(f".{first_key}"):
            return key[: -len(first_key)]
        return f"{key}."

    def _build(
        key: str, tensor: torch.Tensor, replica_id: ReplicaId, flattened_range: slice | None
    ):
        if flattened_range is not None:
            raise NotImplementedError(
                "Single-grouped whole_matrix checkpoint factory does not support "
                "flattened_range; use distrib_optim_sharding_type='fully_reshardable'."
            )
        if tensor.ndim == 1:
            tensor = tensor.view(len(expert_shards), *expert_shards[0][1].local_shape)

        if hasattr(tensor, "checkpoint_expert_views"):
            views = tensor.checkpoint_expert_views()
        elif hasattr(tensor, "split_into_quantized_tensors"):
            views = list(tensor.split_into_quantized_tensors())
        elif hasattr(tensor, "rowwise_data") and tensor.rowwise_data is not None:
            views = list(tensor.rowwise_data.view(tensor.shape).unbind(0))
        else:
            views = list(tensor.unbind(0))

        if getattr(tensor, "_gtp_native_fp8", False):
            from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
                dequantize_gtp_native_fp8,
            )

            views = [dequantize_gtp_native_fp8(v) for v in views]

        assert len(views) == len(
            expert_shards
        ), f"Expected {len(expert_shards)} owned expert views, got {len(views)}."
        key_prefix = _derive_key_prefix(key)
        sharded = {}
        for view, (gemm_idx, base_sharded) in zip(views, expert_shards):
            sharded_key = f"{key_prefix}{base_sharded.key}"
            if swiglu_factories is not None:
                sharded[f"weight{gemm_idx}"] = swiglu_factories[gemm_idx].build_fn(
                    sharded_key, view, replica_id, None
                )
            else:
                sharded[f"weight{gemm_idx}"] = replace(
                    base_sharded,
                    key=sharded_key,
                    data=view,
                    dtype=view.dtype,
                    replica_id=replica_id,
                )
        return sharded

    def _merge(state_dict):
        loaded = []
        for gemm_idx, _ in expert_shards:
            sub_key = f"weight{gemm_idx}"
            if sub_key not in state_dict:
                continue
            entry = state_dict[sub_key]
            if swiglu_factories is not None:
                entry = swiglu_factories[gemm_idx].merge_fn(entry)
            loaded.append(entry)
        return torch.stack(loaded, dim=0)

    factory = ShardedTensorFactory(
        first_key, param, _build, _merge, replica_id=expert_shards[0][1].replica_id
    )
    factory._is_whole_matrix_single_grouped = True
    factory._expert_shards = expert_shards
    return factory


def apply_swiglu_to_whole_matrix_single_grouped_factory(
    factory,
    sharded_offsets,
    singleton_local_shards: bool = False,
    num_global_experts: int = 1,
    local_expert_indices_offset: int = 0,
    tp_group=None,
    dp_group=None,
) -> ShardedTensorFactory:
    """Wrap each owned expert in a single-grouped whole_matrix factory with SwiGLU splitting."""
    from megatron.core.transformer.mlp import apply_swiglu_sharded_factory

    expert_shards = factory._expert_shards
    ep_axis = len(sharded_offsets)
    swiglu_factories = {}
    for gemm_idx, base_sharded in expert_shards:
        new_sharded_offsets = (
            sharded_offsets
            if singleton_local_shards
            else (
                *sharded_offsets,
                (ep_axis, local_expert_indices_offset + gemm_idx, num_global_experts),
            )
        )
        swiglu_factories[gemm_idx] = apply_swiglu_sharded_factory(
            base_sharded,
            new_sharded_offsets,
            singleton_local_shards,
            tp_group=tp_group,
            dp_group=dp_group,
        )
    return make_whole_matrix_single_grouped_checkpoint_factory(
        factory.data, expert_shards, swiglu_factories=swiglu_factories
    )
