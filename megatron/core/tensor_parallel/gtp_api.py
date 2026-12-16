# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Generalized Tensor Parallelism (GTP) public API.

Thin facade over the core implementation in ``generalized_tensor_parallelism`` and CUDA-graph
lifecycle support in ``gtp_cuda_graphs``. GTP depends on TransformerEngine: if TE is missing or
too old the core module imports cleanly but reports ``HAVE_TE = False``, mirrored here as
``HAVE_GTP = False``. Consumers gate every GTP code path behind ``if HAVE_GTP:``, so no core
module uses GTP symbols without TE.
"""

try:
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        GTP_CONFIG,
        HAVE_TE,
        GTPChain,
        GTPEmbeddingLookup,
        GTPEmbeddingWeight,
    )
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        _chain_is_graphed as is_graphed_chain,
    )
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        attach_gtp_to_presharded_module,
        classify_gtp_remat_chains,
        configure_gtp_remat_from_recipe,
        dequantize_gtp_native_fp8,
        finalize_gtp_forward_counts,
        get_ag_stream,
        get_graphed_chain_ids,
        get_rs_stream,
        gtp_native_fp8_load_context,
        gtp_remat_shard_dim0,
        gtp_remat_slice_rows,
        gtp_replica_rank,
        initialize_graph_wgrad_rings,
        is_gtp_param,
        make_sharded_tensors_for_checkpoint_with_gtp_remat,
        move_gtp_weights_to_symm_pool,
        register_prefetch_chain,
        wait_async_comms,
        wait_for_gtp_all_gather_on_current_stream,
        wait_for_gtp_grad_reduction_on_current_stream,
        wrap_module_params_gtp,
    )
    from megatron.core.tensor_parallel.gtp_cuda_graphs import (
        preserve_gtp_prefetch_state,
        set_cuda_graph_mempool,
        track_gtp_capture_comms,
    )
    from megatron.core.tensor_parallel.gtp_symmetric_memory import (
        deregister_and_clear_gtp_symm_pools,
        register_gtp_symm_pool,
    )

    HAVE_GTP = HAVE_TE
except ImportError:
    # Defensive fallback for any unexpected inner-import failure; consumers import
    # the other symbols lazily under an ``if HAVE_GTP:`` guard, so no stubs needed.
    HAVE_GTP = False

    def deregister_and_clear_gtp_symm_pools() -> None:
        """No-op stub: shutdown calls this unconditionally, and without the GTP
        surface no pool can have been registered."""

    def wait_for_gtp_all_gather_on_current_stream() -> None:
        """No-op stub: full-iteration validation calls this unconditionally."""


def is_gtp_row_sharded(param) -> bool:
    """True when ``param``'s dim 0 is split across its GTP group."""
    if not getattr(param, "is_gtp_weight_remat", False):
        return False
    placement = getattr(param, "gtp_placement", None)
    return True if placement is None else placement.shards_param_dim0


def is_gtp_empty_local_shard(param) -> bool:
    """True when ``param`` is a GTP tensor whose local shard on this rank is empty."""
    placement = getattr(param, "gtp_placement", None)
    return placement is not None and not placement.has_local_shard


def apply_gtp_checkpoint_offsets(
    param, new_offsets: list, *, tp_axis: int, tp_rank: int, tp_size: int, prepend_axis_num: int
) -> None:
    """Apply ``param``'s GTP placement sharding offsets to checkpoint ``new_offsets``."""
    placement = getattr(param, "gtp_placement", None)
    if placement is None:
        from megatron.core.tensor_parallel.gtp_placements import _ROW_SHARD_PLACEMENT

        placement = _ROW_SHARD_PLACEMENT
    placement.apply_checkpoint_offsets(
        param,
        new_offsets,
        tp_axis=tp_axis,
        tp_rank=tp_rank,
        tp_size=tp_size,
        prepend_axis_num=prepend_axis_num,
    )


__all__ = [
    "HAVE_GTP",
    "deregister_and_clear_gtp_symm_pools",
    "register_gtp_symm_pool",
    "GTP_CONFIG",
    "GTPChain",
    "GTPEmbeddingLookup",
    "GTPEmbeddingWeight",
    "apply_gtp_checkpoint_offsets",
    "attach_gtp_to_presharded_module",
    "classify_gtp_remat_chains",
    "configure_gtp_remat_from_recipe",
    "dequantize_gtp_native_fp8",
    "finalize_gtp_forward_counts",
    "get_ag_stream",
    "get_graphed_chain_ids",
    "is_graphed_chain",
    "get_rs_stream",
    "gtp_native_fp8_load_context",
    "gtp_remat_shard_dim0",
    "gtp_remat_slice_rows",
    "gtp_replica_rank",
    "is_gtp_empty_local_shard",
    "is_gtp_param",
    "is_gtp_row_sharded",
    "initialize_graph_wgrad_rings",
    "make_sharded_tensors_for_checkpoint_with_gtp_remat",
    "move_gtp_weights_to_symm_pool",
    "register_prefetch_chain",
    "preserve_gtp_prefetch_state",
    "set_cuda_graph_mempool",
    "track_gtp_capture_comms",
    "wait_async_comms",
    "wait_for_gtp_all_gather_on_current_stream",
    "wait_for_gtp_grad_reduction_on_current_stream",
    "wrap_module_params_gtp",
]
