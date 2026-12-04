# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Checkpoint helpers use their owner's groups; an omitted group falls back with a warning.

Called without groups, the sharded-tensor helpers and ``ensure_metadata_has_dp_cp_group`` use
the global tensor-parallel and DP x CP groups. A TE layer built without the replica group of its
GTP shards leaves the choice of each shard's writer to the global grid at checkpoint time. On a
model with its own grid, replica ids then span another grid's ranks. Each of these fallbacks emits
a ``ProcessGroupFallbackWarning``.
"""

import contextlib
import re
import warnings
from types import SimpleNamespace

import pytest
import torch

from megatron.core import parallel_state, process_groups_config
from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.extensions.transformer_engine import _gtp_replica_group
from megatron.core.process_groups_config import (
    MultiModuleProcessGroupCollection,
    ProcessGroupCollection,
    ProcessGroupFallbackWarning,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    make_sharded_object_for_checkpoint,
    make_sharded_tensors_for_checkpoint,
)
from megatron.core.utils import (
    make_sharded_tensor_for_checkpoint,
    make_tp_sharded_tensor_for_checkpoint,
)
from tests.unit_tests.test_utilities import (
    Utils,
    forbid_global_process_groups,
    new_group_with_same_ranks,
)

VERSIONS = "deprecated since Megatron Core 0.21 and will be removed in 0.23"
_FALLBACK_MESSAGE = re.compile(r"^(.+) was called without `([^`]+)`")

needs_tp2 = pytest.mark.skipif(
    Utils.world_size < 2 or Utils.world_size % 2 != 0, reason="needs an even number of ranks"
)


@pytest.fixture(autouse=True)
def fresh_warning_registry(monkeypatch):
    """Each test observes the first fallback warning of every owner."""
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())


@pytest.fixture
def tp2_grid():
    """The global grid with TP=2; yields the global TP group and GTP-inclusive DP x CP group."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    model_parallel_cuda_manual_seed(123)
    yield (
        parallel_state.get_tensor_model_parallel_group(),
        parallel_state.get_data_parallel_group(with_context_parallel=True),
    )
    Utils.destroy_model_parallel()


@pytest.fixture
def owner_groups(tp2_grid):
    """Communicators with the ranks of the global TP and DP x CP groups, but not those groups."""
    groups = tuple(new_group_with_same_ranks(group) for group in tp2_grid)
    yield groups
    for group in groups:
        torch.distributed.destroy_process_group(group)


@contextlib.contextmanager
def _no_fallback():
    """Turn every process-group fallback warning into an error inside the block."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ProcessGroupFallbackWarning)
        yield


def _fallbacks(record):
    """Return (owner, argument) for each process-group fallback warning in ``record``."""
    found = []
    for warning in record:
        if not issubclass(warning.category, ProcessGroupFallbackWarning):
            continue
        message = str(warning.message)
        assert VERSIONS in message, message
        # The warning points at the code that omitted the groups, not at Megatron Core.
        assert warning.filename == __file__
        found.append(_FALLBACK_MESSAGE.match(message).groups())
    return found


def _shard_ids(entries):
    """``(key, global_shape, global_offset, replica_id)`` of every sharded entry, sorted."""
    if isinstance(entries, dict):
        entries = nested_values(entries)
    return sorted(
        (entry.key, tuple(entry.global_shape), tuple(entry.global_offset), entry.replica_id)
        for entry in entries
    )


def _state(tensor):
    return {'weight': tensor, 'bias': tensor[0], '_extra_state': None}


def _config(**overrides):
    config = dict(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=4,
        use_cpu_initialization=True,
        tensor_model_parallel_size=2,
    )
    config.update(overrides)
    return TransformerConfig(**config)


@needs_tp2
class TestShardedHelpers:
    def test_given_groups_are_used_without_reading_the_global_grid(self, owner_groups):
        tp_group, dp_cp_group = owner_groups
        tensor = torch.zeros(4, 4, device='cuda')

        with forbid_global_process_groups(), _no_fallback():
            tp_sharded = make_tp_sharded_tensor_for_checkpoint(
                tensor, 'w', 0, tp_group=tp_group, dp_cp_group=dp_cp_group
            )
            replicated = make_sharded_tensor_for_checkpoint(
                tensor, 'b', tp_group=tp_group, dp_cp_group=dp_cp_group
            )
            sharded_state_dict = make_sharded_tensors_for_checkpoint(
                _state(tensor), 'p.', {'weight': 0}, tp_group=tp_group, dp_cp_group=dp_cp_group
            )
            sharded_object = make_sharded_object_for_checkpoint(None, 'o', replica_id=(0, 1, 2))
            metadata = ensure_metadata_has_dp_cp_group(None, dp_cp_group)

        assert tp_sharded.global_offset == (tp_group.rank() * 4, 0)
        assert tp_sharded.replica_id == (0, 0, dp_cp_group.rank())
        assert replicated.replica_id == (0, tp_group.rank(), dp_cp_group.rank())
        assert sharded_state_dict['p._extra_state'].replica_id == (
            0,
            tp_group.rank(),
            dp_cp_group.rank(),
        )
        assert sharded_object.replica_id == (0, 1, 2)
        assert metadata == {'dp_cp_group': dp_cp_group}

    def test_omitted_groups_warn_and_use_the_global_groups(self, tp2_grid):
        tp_group, dp_cp_group = tp2_grid
        tensor = torch.arange(16.0, device='cuda').view(4, 4)
        groups = dict(tp_group=tp_group, dp_cp_group=dp_cp_group)
        expected = _shard_ids(
            [
                make_tp_sharded_tensor_for_checkpoint(tensor, 'w', 0, **groups),
                make_sharded_tensor_for_checkpoint(tensor, 'b', **groups),
                *make_sharded_tensors_for_checkpoint(
                    _state(tensor), 'p.', {'weight': 0}, **groups
                ).values(),
            ]
        )

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            sharded = [
                make_tp_sharded_tensor_for_checkpoint(tensor, 'w', 0),
                make_sharded_tensor_for_checkpoint(tensor, 'b'),
                *make_sharded_tensors_for_checkpoint(_state(tensor), 'p.', {'weight': 0}).values(),
            ]
            # Each helper warns once per process.
            make_tp_sharded_tensor_for_checkpoint(tensor, 'w', 0)

        assert _shard_ids(sharded) == expected
        assert _fallbacks(record) == [
            ("make_tp_sharded_tensor_for_checkpoint", "tp_group/dp_cp_group"),
            ("make_sharded_tensor_for_checkpoint", "tp_group/dp_cp_group"),
            ("make_sharded_tensors_for_checkpoint", "tp_group/dp_cp_group"),
        ]

    def test_omitted_replica_id_warns_and_uses_the_global_ranks(self, tp2_grid):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            sharded_object = make_sharded_object_for_checkpoint(None, 'o')

        assert sharded_object.replica_id == (
            0,
            parallel_state.get_tensor_model_parallel_rank(),
            parallel_state.get_data_parallel_rank(with_context_parallel=True),
        )
        assert _fallbacks(record) == [("make_sharded_object_for_checkpoint", "replica_id")]

    def test_metadata_without_a_group_warns_and_names_the_caller(self, tp2_grid):
        _, dp_cp_group = tp2_grid

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            metadata = ensure_metadata_has_dp_cp_group(None)
            # A group already in the metadata wins, so nothing falls back.
            assert ensure_metadata_has_dp_cp_group(metadata) is metadata

        assert metadata['dp_cp_group'] is dp_cp_group
        caller = type(self).test_metadata_without_a_group_warns_and_names_the_caller.__qualname__
        assert _fallbacks(record) == [
            (f"ensure_metadata_has_dp_cp_group (from {caller})", "dp_cp_group")
        ]


class TestGTPReplicaGroup:
    """The replica group that TE layers stamp on their GTP weight shards.

    No global group is read here: without the group, ``gtp_replica_rank`` falls back to the
    global grid when the checkpoint is saved.
    """

    @staticmethod
    def _gtp_remat_group(size):
        return SimpleNamespace(size=lambda: size)

    def test_layer_without_gtp_needs_no_group(self):
        with _no_fallback():
            for gtp_remat_group in (None, self._gtp_remat_group(1)):
                assert (
                    _gtp_replica_group(None, "dp_cp", gtp_remat_group, owner="TELinearLike") is None
                )

    def test_collection_supplies_the_group(self):
        dense, expert = object(), object()
        pg_collection = ProcessGroupCollection(dp_cp=dense, expt_dp=expert)
        multi_module = MultiModuleProcessGroupCollection(
            module_pgs={"language": pg_collection}, language_model_module_name="language"
        )
        gtp_remat_group = self._gtp_remat_group(2)

        with forbid_global_process_groups(), _no_fallback():
            for collection in (pg_collection, multi_module):
                assert _gtp_replica_group(collection, "dp_cp", gtp_remat_group, owner="X") is dense
                assert (
                    _gtp_replica_group(collection, "expt_dp", gtp_remat_group, owner="X") is expert
                )

    def test_missing_group_warns_and_leaves_the_shards_to_the_global_fallback(self):
        gtp_remat_group = self._gtp_remat_group(2)

        with forbid_global_process_groups(), warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            groups = [
                _gtp_replica_group(
                    ProcessGroupCollection(tp=None), "dp_cp", gtp_remat_group, owner="UnsetLayer"
                ),
                _gtp_replica_group(
                    ProcessGroupCollection(dp_cp=None), "dp_cp", gtp_remat_group, owner="NoneLayer"
                ),
                _gtp_replica_group(None, "expt_dp", gtp_remat_group, owner="ExpertLayer"),
            ]

        assert groups == [None, None, None]
        assert _fallbacks(record) == [
            ("UnsetLayer", "pg_collection.dp_cp"),
            ("NoneLayer", "pg_collection.dp_cp"),
            ("ExpertLayer", "pg_collection.expt_dp"),
        ]
