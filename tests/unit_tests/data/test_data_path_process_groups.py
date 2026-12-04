# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The data path uses the process groups of the model or run it serves, not the global grid.

Each test either makes every global parallel_state accessor fail, or gives the code groups whose
layout differs from the global grid, so a read of the global grid cannot pass unnoticed.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.datasets.utils import Split
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training import training
from megatron.training.config import TrainingConfig, ValidationConfig
from megatron.training.config.dataset_config import DataloaderConfig
from megatron.training.datasets import data_samplers
from megatron.training.state import TrainState
from tests.unit_tests.test_utilities import Utils


class _FakeGroup:
    """Process-group stand-in with a rank, a size and the global ranks it spans."""

    def __init__(self, rank, ranks) -> None:
        self._rank = rank
        self.ranks = list(ranks)

    def rank(self):
        return self._rank

    def size(self):
        return len(self.ranks)


def _forbid_global_process_groups(monkeypatch):
    """Fail the test on any read of the global groups, ranks, sizes or pipeline stages."""

    def fail(*args, **kwargs):
        pytest.fail("the data path must not read the global parallel state")

    for name, value in list(vars(parallel_state).items()):
        if name.startswith(("get_", "is_pipeline_")) and callable(value):
            monkeypatch.setattr(parallel_state, name, fail)
    monkeypatch.setattr(
        ProcessGroupCollection,
        "use_mpu_process_groups",
        Mock(side_effect=AssertionError("supplied groups must not be rebuilt from globals")),
    )


def _use_fake_groups(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: group.ranks)


def _destroy_group(group):
    """Destroy this rank's ``group`` once every rank has finished its collectives."""
    torch.cuda.synchronize()
    torch.distributed.barrier()
    torch.distributed.destroy_process_group(group)


class _Dataset(torch.utils.data.Dataset):
    def __init__(self, num_samples, split=None) -> None:
        self.num_samples = num_samples
        if split is not None:
            self.split = split

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return idx


def _use_loader(run_config, dataloader_type):
    """Select the sampler through the run's loader settings, without worker processes."""
    run_config.data.dataloader = DataloaderConfig(dataloader_type=dataloader_type, num_workers=0)


@pytest.mark.parametrize("field", ["dp_gtp_remat", "dp"])
def test_pretraining_sampler_shards_over_the_supplied_data_parallel_group(
    monkeypatch, run_config, field
):
    _forbid_global_process_groups(monkeypatch)
    _use_fake_groups(monkeypatch)
    run_config.train.micro_batch_size = 1
    _use_loader(run_config, "single")
    pgs = ProcessGroupCollection(**{field: _FakeGroup(1, [4, 6])})

    loader = data_samplers.build_pretraining_data_loader(
        _Dataset(8), consumed_samples=2, pg_collection=pgs
    )

    assert list(loader.batch_sampler) == [[3], [5], [7]]


def test_random_sampler_shards_over_the_supplied_data_parallel_group(monkeypatch, run_config):
    _forbid_global_process_groups(monkeypatch)
    _use_fake_groups(monkeypatch)
    run_config.train.micro_batch_size = 1
    _use_loader(run_config, "cyclic")
    # The GTP-inclusive group decides the sharding when the collection carries both.
    pgs = ProcessGroupCollection(dp_gtp_remat=_FakeGroup(2, [4, 5, 6]), dp=_FakeGroup(0, [4]))

    loader = data_samplers.build_pretraining_data_loader(
        _Dataset(9), consumed_samples=0, pg_collection=pgs
    )

    assert loader.batch_sampler.data_parallel_rank == 2
    assert loader.batch_sampler.data_parallel_size == 3


def test_full_validation_sampler_shards_over_the_supplied_data_parallel_group(
    monkeypatch, run_config
):
    _forbid_global_process_groups(monkeypatch)
    _use_fake_groups(monkeypatch)
    run_config.validation.full_validation = True
    _use_loader(run_config, "single")
    pgs = ProcessGroupCollection(dp_gtp_remat=_FakeGroup(1, [4, 6]))

    loader = data_samplers.build_pretraining_data_loader(
        _Dataset(5, split=Split.valid), consumed_samples=0, pg_collection=pgs
    )

    assert list(loader.batch_sampler) == [[1], [3]]


def test_pretraining_sampler_rejects_a_collection_without_a_data_parallel_group(
    monkeypatch, run_config
):
    _forbid_global_process_groups(monkeypatch)
    run_config.train.micro_batch_size = 1
    _use_loader(run_config, "single")

    with pytest.raises(ValueError, match="dp_gtp_remat"):
        data_samplers.build_pretraining_data_loader(
            _Dataset(8), consumed_samples=0, pg_collection=ProcessGroupCollection(tp=None)
        )


def test_data_iterators_use_the_run_groups(monkeypatch, run_config):
    world_size = Utils.world_size
    if world_size < 4 or world_size % 2:
        pytest.skip("needs an even world size of at least 4")
    Utils.initialize_model_parallel()
    pair_group = None
    try:
        rank = torch.distributed.get_rank()
        # Pairs of adjacent ranks; the global data-parallel group spans every rank here.
        pair_group, _ = torch.distributed.new_subgroups(group_size=2)
        pgs = ProcessGroupCollection(tp=_FakeGroup(0, [rank]), dp_cp_gtp_remat=pair_group)
        run_config.train = TrainingConfig(train_samples=1, train_iters=1, global_batch_size=1)
        run_config.validation = ValidationConfig(
            eval_interval=1, eval_iters=1, eval_global_batch_size=1, full_validation=True
        )
        args = SimpleNamespace(dataloader_type="single", phase_transition_iterations=None)
        loader_groups = []

        def build_loader(dataset, consumed_samples, pg_collection=None):
            loader_groups.append(pg_collection)
            return dataset

        def datasets_provider(train_valid_test_num_samples):
            return range(1), range(rank + 1), range(1)

        with monkeypatch.context() as patch:
            _forbid_global_process_groups(patch)
            patch.setattr(training, "get_args", lambda: args)
            patch.setattr(training, "get_train_state", lambda: TrainState())
            patch.setattr(training, "build_pretraining_data_loader", build_loader)
            training.build_train_valid_test_data_iterators(datasets_provider, pg_collection=pgs)

        assert loader_groups == [pgs, pgs, pgs]
        # Full validation runs as many iterations as the longest loader of the pair.
        assert run_config.validation.eval_iters == rank // 2 * 2 + 2
    finally:
        if pair_group is not None:
            _destroy_group(pair_group)
        Utils.destroy_model_parallel()
