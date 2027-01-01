# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.optimizer.clip_grads import count_zeros_fp32
from megatron.core.optimizer.optimizer import ChainedOptimizer, FP32Optimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from tests.unit_tests.test_utilities import Utils


def test_grad_norm_skip_threshold_config():
    """Test that grad_norm_skip_threshold config has correct default."""
    config = OptimizerConfig()
    assert config.grad_norm_skip_threshold == float('inf')


@pytest.mark.skipif(Utils.world_size < 2, reason="Requires separate main and MTP shards")
def test_grad_norm_skip_on_mtp_only_ranks() -> None:
    """All shards follow the reduced main norm, including ranks with only MTP parameters."""
    Utils.initialize_model_parallel()
    try:
        # Model the local parameters owned by each rank after optimizer sharding.
        param = torch.nn.Parameter(torch.ones(1, device='cuda'))
        owns_main = torch.distributed.get_rank() == 0
        if not owns_main:
            param.grad_norm_group = 'mtp'
        config = OptimizerConfig(clip_grad=0.0, grad_norm_skip_threshold=1.0)
        child = FP32Optimizer(
            torch.optim.SGD([param], lr=0.25), config, init_state_fn=lambda _: None
        )
        child.grad_stats_parallel_group = torch.distributed.group.WORLD
        optimizer = ChainedOptimizer([child])

        # Large MTP gradients alone must not skip a step at the main threshold.
        param.grad = torch.full_like(param, 1.0 if owns_main else 4.0)
        accepted, main_norm, _ = optimizer.step()
        after_update = param.detach().clone()
        param.grad = torch.full_like(param, 2.0 if owns_main else 4.0)
        updated, large_norm, _ = optimizer.step()

        assert accepted and main_norm == 1.0
        assert after_update.item() == (0.75 if owns_main else 0.0)
        assert not updated and large_norm == 2.0
        torch.testing.assert_close(param, after_update, rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()


class TestCountZerosFp32GtpPadding:
    """count_zeros_fp32 must exclude GTP alignment-padding rows: they are structural zeros
    (never written by the wgrad GEMM, see generalized_tensor_parallelism), not real zero
    gradients, so counting them inflates GTP's num_zeros relative to 3D. The distributed
    optimizer stamps the per-shard pad-element count onto `.gtp_pad_zeros`
    (tensor_parallel.gtp_local_pad_zero_count) for count_zeros_fp32 to subtract."""

    def setup_method(self):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

    def teardown_method(self):
        Utils.destroy_model_parallel()

    def _make_param(self, grad, gtp_pad_zeros=0):
        param = torch.nn.Parameter(torch.zeros_like(grad))
        param.grad = grad
        if gtp_pad_zeros:
            param.gtp_pad_zeros = gtp_pad_zeros
        return param

    def test_padding_elements_excluded_from_zero_count(self):
        grad = torch.zeros(8, 4, device='cuda')
        grad[0, 0] = 1.0
        # Last 3 rows (12 elements) are structural GTP padding, not real zero gradient.
        param = self._make_param(grad, gtp_pad_zeros=12)

        num_zeros = count_zeros_fp32(
            [param], grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )

        assert num_zeros == grad.numel() - 1 - 12

    def test_no_gtp_pad_zeros_attribute_counts_all_zeros(self):
        """Non-GTP params (no .gtp_pad_zeros stamped) are unaffected by the correction."""
        grad = torch.zeros(8, 4, device='cuda')
        grad[0, 0] = 1.0
        param = self._make_param(grad)

        num_zeros = count_zeros_fp32(
            [param], grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )

        assert num_zeros == grad.numel() - 1
