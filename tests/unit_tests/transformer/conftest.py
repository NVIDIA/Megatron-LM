# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest

from tests.unit_tests.test_utilities import Utils


@pytest.fixture(scope="package", autouse=True)
def destroyed_nccl_process_groups():
    """Destroy each test's NCCL groups when its model parallelism is torn down.

    torch keeps a group, and the watchdog thread it starts, until destroy_process_group(). The
    transformer bucket runs about 2,600 tests in one process per rank, most of them initializing
    model parallelism, so without this each rank holds over 18,000 groups by the end and can run
    out of threads ("Process group watchdog thread terminated with exception: Resource
    temporarily unavailable").
    """
    default = Utils.destroy_nccl_process_groups
    Utils.destroy_nccl_process_groups = True
    yield
    Utils.destroy_nccl_process_groups = default
