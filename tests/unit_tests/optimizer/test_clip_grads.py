# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.optimizer.clip_grads import (
    all_reduce_sum_fixed_order,
    count_zeros_fp32,
    get_grad_norm_fp32,
)
from megatron.core.optimizer.optimizer import MegatronOptimizer, _deterministic_grad_norm
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from tests.unit_tests.test_utilities import Utils


def test_grad_norm_skip_threshold_config():
    """Test that grad_norm_skip_threshold config has correct default."""
    config = OptimizerConfig()
    assert config.grad_norm_skip_threshold == float('inf')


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


class TestFixedOrderGradNormReduction:
    """In deterministic mode the grad-norm partials are summed in a fixed order, so the
    total does not depend on the NCCL ring order. The ring order follows the node
    placement, and a one-ULP change in the norm changes the clip factor."""

    def setup_method(self):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

    def teardown_method(self):
        Utils.destroy_model_parallel()

    @staticmethod
    def _partials(world_size, shape):
        # Same values on every rank. Values in [0.5, 2) keep the fp64 sum of a few dozen
        # fp32 values exact, so the reference sum does not depend on the order.
        generator = torch.Generator().manual_seed(1234)
        values = 0.5 + 1.5 * torch.rand((world_size, *shape), generator=generator)
        return values.to(torch.float32).cuda()

    @staticmethod
    def _rank_order_fp64_sum(partials):
        total = torch.zeros(partials.shape[1:], dtype=torch.float64, device=partials.device)
        for rank in range(partials.shape[0]):
            total += partials[rank].to(torch.float64)
        return total.to(torch.float32)

    @staticmethod
    def _gather(tensor):
        out = [torch.empty_like(tensor) for _ in range(Utils.world_size)]
        torch.distributed.all_gather(out, tensor.contiguous())
        return out

    @pytest.mark.parametrize("shape", [(1,), (), (3,)])
    def test_matches_rank_order_fp64_sum(self, shape):
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        partials = self._partials(world_size, shape)
        local = partials[rank].clone()

        total = all_reduce_sum_fixed_order(local)

        assert total.shape == local.shape
        assert total.dtype == torch.float32
        assert torch.equal(total, self._rank_order_fp64_sum(partials))
        # The input is not modified in place.
        assert torch.equal(local, partials[rank])

    def test_identical_when_partials_permuted(self):
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        partials = self._partials(world_size, (1,))
        expected = self._rank_order_fp64_sum(partials)

        permutations = [
            list(range(world_size)),
            list(reversed(range(world_size))),
            [(r + 1) % world_size for r in range(world_size)],
        ]
        for permutation in permutations:
            total = all_reduce_sum_fixed_order(partials[permutation[rank]].clone())
            assert torch.equal(total, expected), permutation
            # Every rank gets the same bits.
            for other in self._gather(total):
                assert torch.equal(other, expected), permutation

    def test_get_grad_norm_fp32_deterministic(self):
        rank = torch.distributed.get_rank()

        def grads_for(owner):
            generator = torch.Generator().manual_seed(100 + owner)
            return [
                torch.randn(17, 5, generator=generator).cuda(),
                torch.randn(64, generator=generator).cuda(),
            ]

        def norm(owner, deterministic):
            # The world group stands in for the distributed optimizer's grad-stats group.
            value = get_grad_norm_fp32(
                grads_for(owner), grad_stats_parallel_group=None, deterministic=deterministic
            )
            return torch.as_tensor(value, dtype=torch.float32, device='cuda').reshape(1)

        world_size = torch.distributed.get_world_size()
        if world_size == 1:
            pytest.skip("needs more than one rank")

        reference = norm(rank, deterministic=False)
        fixed = norm(rank, deterministic=True)
        torch.testing.assert_close(fixed, reference, rtol=1e-6, atol=0.0)
        for other in self._gather(fixed):
            assert torch.equal(other, fixed)

        # Move each rank's gradients to another rank: the fixed-order norm keeps its bits.
        shifted = norm((rank + 1) % world_size, deterministic=True)
        assert torch.equal(shifted, fixed)

    @pytest.mark.parametrize("deterministic_mode", [False, True])
    def test_optimizer_get_grad_norm_uses_config_flag(self, monkeypatch, deterministic_mode):
        if torch.distributed.get_world_size() == 1:
            pytest.skip("needs more than one rank")

        class MockOptimizer:
            _filter_grads_for_norm = MegatronOptimizer._filter_grads_for_norm
            get_grads_for_grad_norm = MegatronOptimizer.get_grads_for_grad_norm
            get_grad_norm = MegatronOptimizer.get_grad_norm
            get_grad_stats_parallel_group = MegatronOptimizer.get_grad_stats_parallel_group
            _uses_decoupled_grad = MegatronOptimizer._uses_decoupled_grad

            def __init__(self, params, config):
                self.params = params
                self.config = config
                # The distributed optimizer reduces over (close to) the whole world.
                self.grad_stats_parallel_group = torch.distributed.group.WORLD

            def get_parameters(self):
                return self.params

        rank = torch.distributed.get_rank()
        generator = torch.Generator().manual_seed(7 + rank)
        param = torch.nn.Parameter(torch.zeros(9, 4, device='cuda'))
        param.grad = torch.randn(9, 4, generator=generator).cuda()

        gathers = []
        real_gather = torch.distributed.all_gather_into_tensor

        def counting_gather(*args, **kwargs):
            gathers.append(1)
            return real_gather(*args, **kwargs)

        monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", counting_gather)
        config = OptimizerConfig(optimizer='adam', lr=0.01, deterministic_mode=deterministic_mode)
        norm = MockOptimizer([param], config).get_grad_norm()
        monkeypatch.undo()

        assert len(gathers) == (1 if deterministic_mode else 0)
        local_sq = param.grad.double().pow(2).sum().reshape(1)
        torch.distributed.all_reduce(local_sq)
        expected = float(local_sq.sqrt())
        assert abs(float(norm) - expected) <= 1e-5 * expected

    def test_optimizer_reads_deterministic_mode_from_config(self):
        assert OptimizerConfig().deterministic_mode is False
        enabled = SimpleNamespace(config=OptimizerConfig(deterministic_mode=True))
        disabled = SimpleNamespace(config=OptimizerConfig())
        no_config = SimpleNamespace(config=None)
        assert _deterministic_grad_norm(enabled) is True
        assert _deterministic_grad_norm(disabled) is False
        assert _deterministic_grad_norm(no_config) is False
