# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import datetime
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from megatron.core.tensor_parallel.data import _build_key_size_numel_dictionaries, broadcast_data
from tests.unit_tests.test_utilities import Utils


def test_broadcast_data():
    Utils.initialize_model_parallel(2, 4)
    input_data = {
        0: torch.ones((8, 8)).cuda() * 0.0,
        1: torch.ones((8, 8)).cuda() * 1.0,
        2: torch.ones((8, 8)).cuda() * 2.0,
        3: torch.ones((8, 8)).cuda() * 3.0,
        4: torch.ones((8, 8)).cuda() * 4.0,
        5: torch.ones((8, 8)).cuda() * 5.0,
        6: torch.ones((8, 8)).cuda() * 6.0,
        7: torch.ones((8, 8)).cuda() * 7.0,
    }
    dtype = torch.float32
    actual_output = broadcast_data([0, 1], input_data, dtype)
    assert torch.equal(actual_output[0], input_data[0])
    assert torch.equal(actual_output[1], input_data[1])

    # A custom process group must be used for both shape metadata and payload.
    world_input = (
        {"value": torch.arange(12, dtype=dtype, device="cuda").reshape(3, 4)}
        if torch.distributed.get_rank() == 0
        else None
    )
    world_output = broadcast_data(
        ["value"], world_input, dtype, tp_group=torch.distributed.group.WORLD
    )
    expected = torch.arange(12, dtype=dtype, device="cuda").reshape(3, 4)
    assert torch.equal(world_output["value"], expected)
    Utils.destroy_model_parallel()


def _gloo_broadcast_worker(rank: int, world_size: int, root_dir: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    store = dist.FileStore(os.path.join(root_dir, "filestore"), world_size)
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        group = dist.group.WORLD

        # Empty keys list returns an empty dict cleanly on all ranks.
        assert broadcast_data([], {}, torch.float32, tp_group=group) == {}

        # Broadcast only zero-sized tensors (total_numel == 0).
        zero_only_input = (
            {
                "empty_2d": torch.empty((0, 4), dtype=torch.float32),
                "empty_3d": torch.empty((2, 0, 3), dtype=torch.float32),
            }
            if rank == 0
            else None
        )
        zero_only_out = broadcast_data(
            ["empty_2d", "empty_3d"], zero_only_input, torch.float32, tp_group=group
        )
        assert zero_only_out["empty_2d"].shape == (0, 4)
        assert zero_only_out["empty_3d"].shape == (2, 0, 3)
        assert zero_only_out["empty_2d"].dtype == torch.float32

        # Mixed batch: zero-sized dims, 0-D scalar, full 5D tensor (== _MAX_DATA_DIM),
        # non-contiguous transposed tensor, and trailing zero-sized tensor.
        mixed_input = None
        if rank == 0:
            mixed_input = {
                "empty": torch.empty((0, 4), dtype=torch.float32),
                "scalar": torch.tensor(7.5, dtype=torch.float32),
                "five_d": torch.arange(4, dtype=torch.float32).reshape(1, 2, 1, 2, 1),
                "non_contig": torch.arange(12, dtype=torch.float32).reshape(3, 4).t(),
                "trailing_empty": torch.empty((2, 0, 1), dtype=torch.float32),
            }
        keys = ["empty", "scalar", "five_d", "non_contig", "trailing_empty"]
        out = broadcast_data(keys, mixed_input, torch.float32, tp_group=group)
        assert out["empty"].shape == (0, 4)
        assert out["scalar"].shape == () and out["scalar"].item() == 7.5
        assert out["five_d"].shape == (1, 2, 1, 2, 1)
        assert torch.equal(
            out["five_d"], torch.arange(4, dtype=torch.float32).reshape(1, 2, 1, 2, 1)
        )
        assert out["non_contig"].shape == (4, 3)
        assert torch.equal(
            out["non_contig"], torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
        )
        assert out["trailing_empty"].shape == (2, 0, 1)

        # > _MAX_DATA_DIM still fails with the documented assertion message.
        solo_group = dist.new_group([rank])
        too_high_rank = {"six_d": torch.zeros((1, 1, 1, 1, 1, 1), dtype=torch.float32)}
        with pytest.raises(AssertionError, match="MAX_DATA_DIM"):
            _build_key_size_numel_dictionaries(["six_d"], too_high_rank, tp_group=solo_group)
    finally:
        dist.destroy_process_group()


def test_broadcast_data_gloo_cpu(tmp_path):
    """Two-rank Gloo CPU regression test for 0-dim, 0-D scalar, 5D, non-contiguous, and empty keys."""
    mp.spawn(_gloo_broadcast_worker, args=(2, str(tmp_path)), nprocs=2, join=True)
