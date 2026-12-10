# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import gc

import pytest
import torch

from megatron.core.dist_checkpointing.exchange_utils import (
    ShardDistribution,
    exchange_loaded_tensors_broadcast,
)
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize('destination_device', ['cpu', 'cuda'])
def test_broadcast_releases_unneeded_receive_buffers(destination_device):
    """Ranks outside a shard's replica set must release their receive storage on return."""
    if Utils.world_size < 3:
        pytest.skip('An unneeded receiver requires at least three ranks')
    Utils.initialize_distributed()
    group = torch.distributed.group.WORLD
    rank = torch.distributed.get_rank(group)
    # Warm the communicator before measuring PyTorch tensor allocations.
    warmup = torch.zeros(1, device='cuda')
    torch.distributed.broadcast(warmup, src=0, group=group)
    del warmup

    shard_bytes = 4 * 1024 * 1024
    loaded_tensors, unloaded_shards, metadata = {}, {}, {}
    for index in range(48):
        shard = ShardedTensor.from_rank_offsets(
            f'shard_{index}', torch.full((shard_bytes // 4,), float(index))
        )
        shard_id = (shard.key, shard.global_offset, None)
        metadata[shard_id] = shard.without_data()
        if rank == 0:
            loaded_tensors[shard_id] = shard.data
        elif rank == 1:
            shard.data = torch.empty_like(shard.data, device=destination_device)
            unloaded_shards[shard_id] = shard
    distribution = ShardDistribution(
        {shard_id: 0 for shard_id in metadata},
        set(metadata),
        metadata,
        {shard_id: [0, 1] for shard_id in metadata},
    )
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    exchanged = exchange_loaded_tensors_broadcast(
        loaded_tensors, unloaded_shards, distribution, group
    )
    # A new NCCL collective can release the leaked Work storage, so measure before
    # any barrier or other operation on this process group.
    torch.cuda.synchronize()
    gc.collect()
    retained = torch.cuda.memory_allocated() - before

    if rank >= 2:
        assert not exchanged
        assert retained < 2 * shard_bytes, f'Unneeded broadcast buffers retained {retained} bytes'
    else:
        assert exchanged.keys() == metadata.keys()
        for index, tensor in enumerate(exchanged.values()):
            torch.testing.assert_close(
                tensor, torch.full_like(tensor, float(index)), rtol=0, atol=0
            )
            assert tensor.device.type == ('cpu' if rank == 0 else destination_device)
