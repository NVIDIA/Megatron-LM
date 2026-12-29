# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

import megatron.core.tensor_parallel.utils as util
from megatron.core.process_groups_config import ProcessGroupCollection
from tests.unit_tests.test_utilities import Utils

rank = Utils.rank


def test_logical_frobenius_reduces_shared_group_once_and_excludes_padding():
    """A shared TP/GTP group contributes each valid row exactly once."""
    Utils.initialize_distributed()
    group = torch.distributed.group.WORLD
    groups = ProcessGroupCollection(tp=group, gtp_remat=group)
    weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cpu")
    weight.tensor_model_parallel = True
    weight.partition_dim = 0
    weight.is_gtp_weight_remat = True
    weight.pad_length = 1
    if group.rank() == group.size() - 1:
        weight[-1].fill_(float("nan"))

    product = util.logical_frobenius_inner_product(weight, torch.ones_like(weight), weight, groups)
    norm = util.logical_frobenius_norm(weight, weight, groups)
    torch.testing.assert_close(product, weight.new_tensor(10 * group.size() - 7))
    torch.testing.assert_close(norm, weight.new_tensor(30 * group.size() - 25).sqrt())


@pytest.mark.parametrize("axis", ["TP", "GTP-remat"])
def test_logical_frobenius_rejects_missing_expert_shard_group(axis):
    """Missing expert groups must not silently fall back to dense groups or local norms."""
    weight = torch.ones(2, 2)
    weight.allreduce = False
    weight.tensor_model_parallel = axis == "TP"
    weight.partition_dim = 0
    weight.is_gtp_weight_remat = axis == "GTP-remat"
    with pytest.raises(RuntimeError, match=f"Missing {axis} group"):
        util.logical_frobenius_norm(weight, weight, ProcessGroupCollection())


def test_split_tensor_along_last_dim():
    input_tensor = torch.rand((3, 4))
    chunks = util.split_tensor_along_last_dim(input_tensor, 2)
    assert torch.equal(chunks[0], input_tensor[:, 0:2])
    assert torch.equal(chunks[1], input_tensor[:, 2:4])


def test_split_tensor_into_1d_equal_chunks():
    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=4)
    input_tensor = torch.rand((3, 4))
    output_tensor = util.split_tensor_into_1d_equal_chunks(input_tensor)
    if rank % 2 == 0:
        start = 0
        end = int(input_tensor.numel() / 2)
    else:
        start = int(input_tensor.numel() / 2)
        end = input_tensor.numel()

    assert torch.equal(output_tensor, input_tensor.flatten()[start:end])
    Utils.destroy_model_parallel()


def test_gather_split_1d_tensor():
    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=4)
    input_tensor = torch.ones((2, 4)).cuda() * rank
    actual_output_tensor = util.gather_split_1d_tensor(input_tensor)
    if rank % 2 == 0:
        expected_output_tensor = torch.concat((input_tensor.flatten(), input_tensor.flatten() + 1))
    else:
        expected_output_tensor = torch.concat((input_tensor.flatten() - 1, input_tensor.flatten()))
    assert torch.equal(actual_output_tensor, expected_output_tensor)
    Utils.destroy_model_parallel()


def test_vocab():
    global_vocab_size = 1600
    per_partition_vocab_size = 1600 / Utils.world_size
    assert (rank * per_partition_vocab_size, (rank + 1) * per_partition_vocab_size) == (
        util.VocabUtility.vocab_range_from_per_partition_vocab_size(
            global_vocab_size // Utils.world_size, rank, Utils.world_size
        )
    )
    assert (rank * per_partition_vocab_size, (rank + 1) * per_partition_vocab_size) == (
        util.VocabUtility.vocab_range_from_global_vocab_size(
            global_vocab_size, rank, Utils.world_size
        )
    )
