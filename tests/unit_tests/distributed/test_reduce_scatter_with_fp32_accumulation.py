# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.


import pytest
import torch

# Import our reduce_scatter implementation and shard_buffer (used for
# checks in the test).
from megatron.core.distributed.param_and_grad_buffer import (
    reduce_scatter_with_fp32_accumulation,
    shard_buffer,
)
from tests.unit_tests.test_utilities import Utils


def get_non_matching_values(tensor1_shard, tensor2_shard):
    mask = torch.isclose(tensor1_shard, tensor2_shard)
    indices = (~mask).nonzero()
    return indices, tensor1_shard[indices], tensor2_shard[indices]


class TestReduceScatterWithFP32Accumulation:
    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel()

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("async_op", [True, False])
    @pytest.mark.parametrize("baseline_reduce_scatter_in_fp32", [True, False])
    def test_reduce_scatter_with_fp32_accumulation(
        self, async_op: bool, baseline_reduce_scatter_in_fp32: bool
    ):
        num_tests = 20
        rank = Utils.rank
        world_size = Utils.world_size
        for _ in range(num_tests):
            # Initialize input tensors.
            tensor1 = torch.rand(100000, device='cuda', dtype=torch.bfloat16)
            tensor2 = tensor1.clone()

            # Make sure the two APIs are *identical*.
            kwargs = {"op": torch.distributed.ReduceOp.SUM, "group": None, "async_op": async_op}

            # Reduce-scatter with all-to-alls.
            args = [
                shard_buffer(tensor1, world_size)[rank],
                tensor1,
            ]  # Output tensor is view into original input.
            handle = reduce_scatter_with_fp32_accumulation(*args, **kwargs)
            if async_op:
                assert handle is not None
                handle.wait()
            tensor1_shard = shard_buffer(tensor1, world_size)[rank]

            if baseline_reduce_scatter_in_fp32:
                tensor2 = tensor2.float()

            # Reduce-scatter with reduce-scatter API.
            args = [
                shard_buffer(tensor2, world_size)[rank],
                tensor2,
            ]  # Output tensor is view into original input.
            handle = torch.distributed.reduce_scatter_tensor(*args, **kwargs)
            if async_op:
                assert handle is not None
                handle.wait()
            tensor2_shard = shard_buffer(tensor2, world_size)[rank]
            if baseline_reduce_scatter_in_fp32:  # Cast result back to bfloat16.
                tensor2_shard = tensor2_shard.bfloat16()

            # Compare results: results should match when doing FP32 reduction and not match when
            # doing direct BF16 reduction. We only look at relevant shard of tensor1 and tensor2.
            assert (
                torch.allclose(tensor1_shard, tensor2_shard) == baseline_reduce_scatter_in_fp32
            ), f"{get_non_matching_values(tensor1_shard, tensor2_shard)}"

    @pytest.mark.parametrize("axis_size", [2, 4, 8, 16])
    def test_power_of_two_prescale_equals_scaling_the_fp32_sum(self, axis_size: int):
        """Pre-scaling BF16 by 1/2^k is exact, which is why GTP pre-scales its 1/gtp_remat mean
        onto the wgrad instead of accumulating it here. Local arithmetic only, no collective."""
        scale = 1.0 / axis_size
        contributions = (torch.randn(axis_size, 100000, device='cuda') * 1e-3).bfloat16()

        prescaled = (contributions * scale).sum(dim=0, dtype=torch.float32).bfloat16()
        scaled_sum = (contributions.sum(dim=0, dtype=torch.float32) * scale).bfloat16()

        assert torch.equal(prescaled, scaled_sum), (
            f"1/{axis_size} pre-scale is not exact: "
            f"{(prescaled != scaled_sum).sum().item()} elements differ"
        )

    def test_caller_provided_all_to_all_output_tensor(self):
        """A caller-supplied scratch (GTP passes one from its wgrad pool) must be honored.

        A mis-sized one must be rejected before the all-to-all: bailing out mid-flight
        desynchronizes the group.
        """
        rank, world_size = Utils.rank, Utils.world_size
        kwargs = {"op": torch.distributed.ReduceOp.SUM, "group": None, "async_op": False}
        tensor = torch.rand(100000, device='cuda', dtype=torch.bfloat16)

        internal = tensor.clone()
        reduce_scatter_with_fp32_accumulation(
            shard_buffer(internal, world_size)[rank], internal, **kwargs
        )
        provided = tensor.clone()
        reduce_scatter_with_fp32_accumulation(
            shard_buffer(provided, world_size)[rank],
            provided,
            all_to_all_output_tensor=torch.empty_like(tensor),
            **kwargs,
        )
        torch.testing.assert_close(
            shard_buffer(provided, world_size)[rank],
            shard_buffer(internal, world_size)[rank],
            rtol=0,
            atol=0,
        )

        with pytest.raises(AssertionError):
            reduce_scatter_with_fp32_accumulation(
                shard_buffer(tensor, world_size)[rank],
                tensor,
                all_to_all_output_tensor=torch.empty_like(tensor)[:-world_size],
                **kwargs,
            )


class TestReduceOnCommStream:
    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel()

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
    def test_matches_the_wait_side_reduction_bitwise(self, out_dtype: torch.dtype):
        """The reduction run on the reduction stream right after the all-to-all is the same
        arithmetic as the one wait() runs on the caller's stream."""
        world_size = Utils.world_size
        kwargs = {"op": torch.distributed.ReduceOp.SUM, "group": None, "async_op": True}
        for _ in range(5):
            tensor = torch.rand(100000, device='cuda', dtype=torch.bfloat16)
            reference = torch.empty(100000 // world_size, device='cuda', dtype=out_dtype)
            reduce_scatter_with_fp32_accumulation(reference, tensor.clone(), **kwargs).wait()
            out = torch.empty_like(reference)
            handle = reduce_scatter_with_fp32_accumulation(
                out, tensor.clone(), reduce_on_comm_stream=True, **kwargs
            )
            handle.wait()
            torch.testing.assert_close(out, reference, rtol=0, atol=0)

    def test_wait_orders_the_caller_stream(self):
        """A reader on the caller's stream after wait() sees the reduced shard."""
        rank, world_size = Utils.rank, Utils.world_size
        kwargs = {"op": torch.distributed.ReduceOp.SUM, "group": None, "async_op": True}
        tensor = torch.full((world_size * 1024,), float(rank + 1), device='cuda').bfloat16()
        out = torch.zeros(1024, device='cuda', dtype=torch.bfloat16)
        handle = reduce_scatter_with_fp32_accumulation(
            out, tensor, reduce_on_comm_stream=True, **kwargs
        )
        handle.wait()
        expected = float(world_size * (world_size + 1) // 2)
        assert torch.all(out.float() == expected)

    def test_rejects_caller_scratch(self):
        kwargs = {"op": torch.distributed.ReduceOp.SUM, "group": None, "async_op": True}
        tensor = torch.rand(Utils.world_size * 8, device='cuda', dtype=torch.bfloat16)
        if Utils.world_size == 1:
            pytest.skip("the one-rank identity takes no scratch")
        with pytest.raises(AssertionError):
            reduce_scatter_with_fp32_accumulation(
                tensor[:8],
                tensor,
                all_to_all_output_tensor=torch.empty_like(tensor),
                reduce_on_comm_stream=True,
                **kwargs,
            )
