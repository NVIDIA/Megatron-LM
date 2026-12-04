# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared fixtures for the ordered tensor-parallel tests."""

import pytest
import torch.distributed as dist


@pytest.fixture(autouse=True)
def release_test_process_groups():
    # c10d retains each NCCL subgroup and its watchdog after Megatron drops its handle.
    registered = dist.distributed_c10d._world.pg_map
    existing = set(registered)
    yield
    for group in reversed(list(registered)):
        if group is not dist.group.WORLD and group not in existing:
            dist.destroy_process_group(group)
