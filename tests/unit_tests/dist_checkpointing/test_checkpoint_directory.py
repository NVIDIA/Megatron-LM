# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from megatron.core.dist_checkpointing import ShardedTensor, save
from megatron.core.dist_checkpointing.strategies.fully_parallel import (
    FullyParallelSaveStrategyWrapper,
)
from megatron.core.dist_checkpointing.strategies.torch import TorchDistSaveShardedStrategy


@pytest.fixture
def root(tmp_path_dist_ckpt):
    if not dist.is_initialized():
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_distributed()
    owner = TemporaryDirectory(dir=tmp_path_dist_ckpt) if dist.get_rank() == 0 else None
    name = [owner.name if owner else None]
    dist.broadcast_object_list(name)
    yield Path(name[0])
    dist.barrier()
    if owner:
        owner.cleanup()


def _state():
    rank, world = dist.get_rank(), dist.get_world_size()
    data = torch.arange(2 * rank, 2 * rank + 2)
    return {"weight": ShardedTensor.from_rank_offsets("weight", data, (0, rank, world))}


def _save(path, asynchronous, **kwargs):
    request = save(_state(), path, async_sharded_save=asynchronous, **kwargs)
    if asynchronous:
        request.execute_sync()


def _check_tensor(path):
    expected = torch.arange(2 * dist.get_world_size())
    restored = {"weight": torch.full_like(expected, -1)}
    dcp.load(restored, checkpoint_id=path)
    assert torch.equal(restored["weight"], expected)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("layout", ["shared", "declared", "existing", "per_node", "private"])
def test_directory_per_mount(root, asynchronous, layout):
    rank, world = dist.get_rank(), dist.get_world_size()
    domains = {"private": world, "per_node": min(2, world)}.get(layout, 1)
    paths = [root / str(i) / "nested" / "weights" for i in range(domains)]
    path = paths[rank % domains]
    if rank == 0 and layout == "existing":
        path.mkdir(parents=True)
        (path / "previous").touch()
    dist.barrier()

    original_is_dir = Path.is_dir

    def is_dir(item):
        if layout == "declared" and rank and item == path:
            pytest.fail("A non-coordinator probed a declared shared root")
        return original_is_dir(item)

    with patch.object(os, "mkdir", wraps=os.mkdir) as mkdir, patch.object(Path, "is_dir", is_dir):
        _save(path, asynchronous, shared_checkpoint_directory=layout == "declared")
    calls = sum(Path(call.args[0]) == path for call in mkdir.call_args_list)
    counts = [None] * world
    dist.all_gather_object(counts, calls)
    assert counts == [int(layout != "existing" and i < domains) for i in range(world)]
    if layout == "existing":
        assert (path / "previous").is_file()

    # A node-local save distributes the files over independent storage roots.
    # Collect them before checking the global metadata and every rank's tensor.
    if rank == 0:
        for other in paths[1:]:
            for shard in other.iterdir():
                target = paths[0] / shard.name
                assert not target.exists()
                shutil.copyfile(shard, target)
    dist.barrier()
    _check_tensor(paths[0])


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("failing_owner", [0, 1])
def test_directory_failure_reaches_every_rank(root, asynchronous, failing_owner):
    rank, world = dist.get_rank(), dist.get_world_size()
    if failing_owner >= world:
        pytest.skip("Requires a non-coordinator")
    path = root / str(rank) / "weights" if failing_owner else root / "weights"
    if rank == failing_owner:
        path.parent.mkdir(exist_ok=True)
        path.write_text("keep")
    dist.barrier()
    with pytest.raises(RuntimeError, match=f"Rank {failing_owner} .*FileExistsError") as caught:
        _save(path, asynchronous)
    messages = [None] * world
    dist.all_gather_object(messages, str(caught.value))
    assert len(set(messages)) == 1
    if rank == failing_owner:
        assert path.read_text() == "keep"
    _save(root / "retry", asynchronous)
    _check_tensor(root / "retry")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_cached_fully_parallel_new_directory(root, asynchronous):
    strategy = FullyParallelSaveStrategyWrapper(
        TorchDistSaveShardedStrategy(cached_metadata=True), do_cache_distribution=True
    )
    for step in range(3):
        path = root / f"step-{step}"
        with patch.object(os, "mkdir", wraps=os.mkdir) as mkdir:
            _save(path, asynchronous, sharded_strategy=strategy)
        count = sum(Path(call.args[0]) == path for call in mkdir.call_args_list)
        assert count == int(dist.get_rank() == 0)
        _check_tensor(path)
