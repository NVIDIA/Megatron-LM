# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""NVFP4 GTP shards that keep only their rowwise half.

NVFP4 weights use 2D quantization, so the columnwise form of a weight holds the same values
and scales as the rowwise one, transposed. With ``GTPRematConfig.nvfp4_rowwise_only_shards``
a rank stores the rowwise half of its shard only, and backward all-gathers the rowwise shards
and transposes the gathered weight, where it used to all-gather the columnwise shards and
re-interleave them. The weight the backward GEMM reads must come out the same, bit for bit.

Needs NVFP4 (Blackwell) and a world size of 4; skips otherwise.
"""

import pytest
import torch
import torch.distributed as dist

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

import transformer_engine.pytorch as te
from transformer_engine.common.recipe import NVFP4BlockScaling

import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.gtp_api import attach_gtp_to_presharded_module
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (
    _requires_nvfp4,
    _run_distributed,
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)

# Shard rows and input width are multiples of the 16-element NVFP4 tile, as GTP pads them.
_SHARD_ROWS, _IN_FEATURES = 64, 96


def _make_nvfp4_shard_linear(rank, gtp_remat_group, rowwise_only):
    """Build this rank's pre-sharded native-NVFP4 linear and attach GTP to its weight."""
    torch.manual_seed(1234 + rank)  # one shard per rank, the same in both storage modes
    with te.fp8_model_init(enabled=True, recipe=NVFP4BlockScaling()):
        layer = te.Linear(
            _IN_FEATURES, _SHARD_ROWS, bias=False, params_dtype=torch.bfloat16, device="cuda"
        )
    layer.gtp_remat_size = gtp_remat_group.size()
    gtp.update_gtp_config(nvfp4_rowwise_only_shards=rowwise_only)
    attach_gtp_to_presharded_module(layer, gtp_remat_group, pad_length=0)
    return layer


def _gather_for_backward(weight, async_op):
    result, _ = weight._all_gather_weight(async_op=async_op, fwd=False)
    if async_op:
        weight.ag_event.wait()
    torch.cuda.synchronize()
    return result


def _worker_backward_gather_is_unchanged(rank, world_size, port, async_op):
    gtp_remat_group = dist.new_group(list(range(world_size)))
    default = gtp.GTP_CONFIG.nvfp4_rowwise_only_shards
    gathered = {}
    try:
        for rowwise_only in (False, True):
            weight = _make_nvfp4_shard_linear(rank, gtp_remat_group, rowwise_only).weight
            assert getattr(weight, "_gtp_nvfp4_rowwise_only", False) == rowwise_only
            # The stored shard: the columnwise half is gone, the rowwise half is untouched.
            assert (weight._columnwise_data is None) == rowwise_only
            assert (weight._columnwise_scale_inv is None) == rowwise_only
            assert weight._rowwise_data is not None

            result = _gather_for_backward(weight, async_op)
            assert result._rowwise_data is None
            gathered[rowwise_only] = (
                result._columnwise_data.clone(),
                result._columnwise_scale_inv.clone(),
            )
            # A second backward gather reuses the same buffer and reproduces the same bytes.
            if rowwise_only:
                again = _gather_for_backward(weight, async_op)
                assert again._columnwise_data.data_ptr() == result._columnwise_data.data_ptr()
                assert torch.equal(again._columnwise_data, gathered[True][0])
    finally:
        gtp.update_gtp_config(nvfp4_rowwise_only_shards=default)

    (stored_data, stored_scales), (rowwise_only_data, rowwise_only_scales) = (
        gathered[False],
        gathered[True],
    )
    assert rowwise_only_data.shape == stored_data.shape
    assert torch.equal(rowwise_only_data, stored_data)
    assert rowwise_only_scales.shape == stored_scales.shape
    assert torch.equal(rowwise_only_scales, stored_scales)


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("async_op", [False, True], ids=["sync", "async"])
def test_backward_gather_matches_stored_columnwise_shards(async_op):
    """Gathering rowwise and transposing gives the weight that gathering columnwise gave."""
    _requires_nvfp4()
    _run_distributed(_worker_backward_gather_is_unchanged, 4, async_op)


def _worker_backward_gather_replays_in_a_cuda_graph(rank, world_size, port):
    gtp_remat_group = dist.new_group(list(range(world_size)))
    default = gtp.GTP_CONFIG.nvfp4_rowwise_only_shards
    try:
        reference = _make_nvfp4_shard_linear(rank, gtp_remat_group, False).weight
        weight = _make_nvfp4_shard_linear(rank, gtp_remat_group, True).weight

        # Warm up on a side stream, then capture the rowwise gather, scratch and transpose once.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            weight._all_gather_weight(async_op=False, fwd=False)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured, _ = weight._all_gather_weight(async_op=False, fwd=False)
        data_ptr = captured._columnwise_data.data_ptr()
        scale_ptr = captured._columnwise_scale_inv.data_ptr()

        previous = None
        for step in range(3):
            # New shard values every replay, the same on both weights.
            torch.manual_seed(4321 + 17 * step + rank)
            values = torch.randn(_SHARD_ROWS, _IN_FEATURES, device="cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                reference.copy_(values)
                weight.copy_(values)
            assert weight._columnwise_data is None
            graph.replay()
            expected = _gather_for_backward(reference, async_op=False)
            assert captured._columnwise_data.data_ptr() == data_ptr
            assert captured._columnwise_scale_inv.data_ptr() == scale_ptr
            assert torch.equal(captured._columnwise_data, expected._columnwise_data)
            assert torch.equal(captured._columnwise_scale_inv, expected._columnwise_scale_inv)
            if previous is not None:
                assert not torch.equal(captured._columnwise_data, previous)
            previous = captured._columnwise_data.clone()
    finally:
        torch.cuda.synchronize()
        gtp.update_gtp_config(nvfp4_rowwise_only_shards=default)


@pytest.mark.launch_on_gb200
def test_backward_gather_replays_in_a_cuda_graph():
    """A captured rowwise-only backward gather replays bit-exactly as shard values change."""
    _requires_nvfp4()
    _run_distributed(_worker_backward_gather_replays_in_a_cuda_graph, 4)
