# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Dense whole-matrix initialization preserves logical values, ownership and GTP metadata."""

import pytest
import torch

from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.gtp_placements import WholeMatrixPlacement
from megatron.core.tensor_parallel.gtp_whole_matrix import initialize_whole_matrix_storage
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _torchrun_dist_init,
    reset_gtp_globals,
)


@pytest.mark.parametrize("shape", [(33, 17), (64, 32)])
@torch.no_grad()
def test_bf16_initialization_from_row_shards(shape):
    group = torch.distributed.group.WORLD
    if group.size() < 2:
        pytest.skip("requires at least two ranks")
    rows, cols = shape
    shard_rows = (rows + group.size() - 1) // group.size()
    padded_rows = shard_rows * group.size()
    module = torch.nn.Module()
    module.num_gemms = group.size() * 2
    expected = []
    for index in range(module.num_gemms):
        full = (
            torch.arange(rows * cols, device="cuda").reshape(shape).remainder(11) / 8 + index
        ).to(torch.bfloat16)
        expected.append(full)
        padded = torch.nn.functional.pad(full, (0, 0, 0, padded_rows - rows), value=-99)
        shard = padded.narrow(0, group.rank() * shard_rows, shard_rows).clone()
        module.register_parameter(f"weight{index}", torch.nn.Parameter(shard))
    gtp.attach_gtp_to_presharded_module(
        module, group, padded_rows - rows, is_grouped=True, replica_group=group
    )
    old_ids = {id(param) for param in module.parameters()}
    initialize_whole_matrix_storage(module)
    weights = module.weight0.weight_list
    assert {id(param) for param in module.parameters()} == {id(param) for param in weights}
    assert not old_ids.intersection(id(param) for param in gtp._GTP_PARAMS)
    for index, param in enumerate(weights):
        assert param.gtp_is_owner == (index // 2 == group.rank())
        assert tuple(param._unsharded_shape) == shape
        assert param.pad_length == 0
        assert param.gtp_replica_group is group
        assert param.requires_grad
        if param.gtp_is_owner:
            torch.testing.assert_close(param, expected[index], rtol=0, atol=0)
        else:
            assert tuple(param.shape) == (0, cols)
    assert isinstance(weights[0].gtp_placement, WholeMatrixPlacement)
    for fwd in (True, False):
        outputs = [torch.empty_like(value) for value in expected]
        collective = weights[0].gtp_placement.all_gather(weights, outputs, fwd=fwd)
        assert collective.handle is None
        for actual, reference in zip(outputs, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
