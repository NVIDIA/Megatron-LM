# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Rank-local LayerWise optimizer state round trips through the public factory."""

import io
import os
from functools import partial

import pytest
import torch
from packaging.version import Version

from megatron.core.optimizer.emerging_optimizers import HAVE_EMERGING_OPTIMIZERS
from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
from tests.unit_tests.test_layer_wise_optimizer import (
    ExpertModel,
    _assert_params_equal,
    _create,
    _train_step,
)
from tests.unit_tests.test_utilities import Utils

ngc_version = os.getenv('NVIDIA_PYTORCH_VERSION')
pytestmark = [
    pytest.mark.skipif(not HAVE_EMERGING_OPTIMIZERS, reason='Requires emerging_optimizers'),
    pytest.mark.skipif(
        ngc_version is not None and Version(ngc_version) <= Version('25.05'),
        reason='Skip layer-wise optimizer for LTS test',
    ),
]


def _assert_state_equal(actual, expected):
    """Compare master weights, optimizer tensors, and group metadata exactly."""
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_state_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            _assert_state_equal(actual_item, expected_item)
    else:
        assert actual == expected


@pytest.mark.skipif(
    int(os.getenv('WORLD_SIZE', '1')) < 2 or int(os.getenv('WORLD_SIZE', '1')) % 2 != 0,
    reason='Requires an even number of ranks for expert parallelism of size two',
)
@pytest.mark.parametrize(
    'expert_mode,indexed_dict,child_count',
    [
        pytest.param(None, False, 1, id='single-child'),
        pytest.param(None, True, 1, id='single-child-legacy-master-dict'),
        pytest.param('blockwise', False, 2, id='hybrid-list'),
        pytest.param('blockwise', True, 2, id='hybrid-indexed-dict'),
    ],
)
def test_layer_wise_state_dict_resume(expert_mode, indexed_dict, child_count):
    """Restoring local optimizer state must preserve the next two real DDP updates.

    Different dense/expert Muon modes create two LayerWise children. Its plain
    state_dict() returns a list, whereas sharded callers use indexed dictionaries.
    The dictionary case also restores legacy indexed FP32 master groups.
    This checks those loader inputs; it is not a distributed checkpoint I/O test.
    """
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        # With no biases, every parameter belongs to Muon. There is no sibling
        # DistOpt whose separately sharded tensor state would need its own loader.
        create = partial(
            _create,
            partial(ExpertModel, bias=False),
            muon_expert_tp_mode=expert_mode,
            grad_reduce_in_fp32=True,
        )
        model, optimizer, _ = create()
        assert isinstance(optimizer, LayerWiseDistributedOptimizer)
        assert len(optimizer.chained_optimizers) == child_count
        _train_step(model, optimizer, step=0)
        # Whole-parameter sharding can leave a rank with no local matrices.
        # Require real initialized state for every child somewhere in the world.
        initialized_children = torch.tensor(
            [bool(child.optimizer.state) for child in optimizer.chained_optimizers],
            dtype=torch.int32,
            device='cuda',
        )
        torch.distributed.all_reduce(initialized_children, op=torch.distributed.ReduceOp.MAX)
        assert initialized_children.all().item(), 'Each child must have initialized optimizer state'

        saved_optimizer = optimizer.state_dict()
        if child_count > 1:
            assert isinstance(saved_optimizer, list)
        if indexed_dict:
            child_states = [saved_optimizer] if child_count == 1 else saved_optimizer
            for child_state in child_states:
                child_state['fp32_from_fp16_params'] = dict(
                    reversed(list(enumerate(child_state['fp32_from_fp16_params'])))
                )
            if child_count > 1:
                saved_optimizer = dict(reversed(list(enumerate(saved_optimizer))))
        with io.BytesIO() as checkpoint:
            torch.save(
                {'model': model.module.state_dict(), 'optimizer': saved_optimizer}, checkpoint
            )
            checkpoint.seek(0)
            restored_state = torch.load(checkpoint, weights_only=True)

        restored_model, restored_optimizer, _ = create(seed=9876)
        restored_model.module.load_state_dict(restored_state['model'])
        restored_optimizer.load_state_dict(restored_state['optimizer'])
        _assert_state_equal(restored_optimizer.state_dict(), optimizer.state_dict())
        _assert_params_equal(restored_model, model)

        for step in (1, 2):
            expected_norm = _train_step(model, optimizer, step)
            actual_norm = _train_step(restored_model, restored_optimizer, step)
            assert actual_norm == expected_norm
            _assert_params_equal(restored_model, model)
            _assert_state_equal(restored_optimizer.state_dict(), optimizer.state_dict())
    finally:
        Utils.destroy_model_parallel()
