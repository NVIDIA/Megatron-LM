# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""A direct srun launch gets the torch.distributed variables that torchrun would export."""

import os
from unittest import mock

from megatron.bridge.utils.slurm import configure_slurm_distributed_env

SLURM = {
    "SLURM_NTASKS": "8",
    "SLURM_PROCID": "5",
    "SLURM_LOCALID": "1",
    "SLURM_JOB_NODELIST": "node[03-04]",
    "SLURM_JOB_ID": "123456",
}
DISTRIBUTED = ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")


def _configured(environment):
    with mock.patch.dict(os.environ, environment, clear=True):
        configure_slurm_distributed_env()
        return {name: os.environ.get(name) for name in DISTRIBUTED}


def test_srun_tasks_get_their_rank_and_the_first_node_as_master():
    assert _configured(SLURM) == {
        "WORLD_SIZE": "8",
        "RANK": "5",
        "LOCAL_RANK": "1",
        "MASTER_ADDR": "node03",
        "MASTER_PORT": "18456",
    }
    # What a batch script exports for the whole job is kept, except a rank: each task has its own.
    exported = {"WORLD_SIZE": "4", "MASTER_ADDR": "node04", "MASTER_PORT": "29500"}
    configured = _configured({**SLURM, **exported, "RANK": "0"})
    assert configured == {**exported, "RANK": "5", "LOCAL_RANK": "1"}


def test_torchrun_and_local_launches_are_left_alone():
    # torchrun inside an allocation has already exported its own values.
    torchrun = {**SLURM, "WORLD_SIZE": "2", "RANK": "1", "LOCAL_RANK": "1"}
    assert _configured(torchrun) == {
        "WORLD_SIZE": "2",
        "RANK": "1",
        "LOCAL_RANK": "1",
        "MASTER_ADDR": None,
        "MASTER_PORT": None,
    }
    assert set(_configured({}).values()) == {None}
