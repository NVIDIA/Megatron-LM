# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""MFSDPv2 construction for the long-context vision-language recipe."""

from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
    PrefetchOrder,
    RuntimePolicy,
    fully_shard_context,
)


def wrap_sft_model(model, transformer_config, ddp_config, pg_collection):
    """Record the actual training trace for a frozen vision tower and recomputed decoder."""
    # The tower runs before the decoder and has no backward. Module registration
    # order cannot describe this trace. MFSDPv2 validates all subsequent replays.
    policy = RuntimePolicy(
        prefetch_order=PrefetchOrder.RECORDED,
        use_symmetric_memory=ddp_config.nccl_ub,
        overlap_outer_communication=ddp_config.overlap_outer_communication,
    )
    context = FsdpContext(
        gradient_finalization_mode=GradientFinalizationMode.REDUCE_OUTER, runtime_policy=policy
    )
    with fully_shard_context(context):
        return FullyShardedDataParallelV2(
            config=transformer_config,
            ddp_config=ddp_config,
            module=model,
            pg_collection=pg_collection,
        )
