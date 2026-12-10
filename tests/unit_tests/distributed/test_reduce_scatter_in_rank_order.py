# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Bit-exact tests for the rank-order gradient reduce-scatter of deterministic_mode.

Each test builds every rank's contribution from a seed, so every rank can rebuild the inputs of
its peers. The expected shard is a left fold on the CPU, (((c_0 + c_1) + c_2) + ...) in FP32 in
group-rank order, and the GPU result must match it bit for bit.
"""

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.param_and_grad_buffer import partition_buckets, shard_buffer
from megatron.core.distributed.reduce_scatter_with_fp32_accumulation import (
    reduce_scatter_in_rank_order,
)
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils

SUM = torch.distributed.ReduceOp.SUM
AVG = torch.distributed.ReduceOp.AVG


def _contribution(global_rank: int, tag: int, numel: int, dtype: torch.dtype) -> torch.Tensor:
    """Return the contribution of global_rank, with a wide exponent range.

    Values from 2^-12 to 2^12 make the FP32 sum depend on the order of the additions.
    """
    generator = torch.Generator(device="cuda")
    generator.manual_seed(1000003 * (tag + 1) + global_rank)
    mantissa = torch.randn(numel, device="cuda", generator=generator)
    exponent = torch.randint(-12, 13, (numel,), device="cuda", generator=generator)
    return (mantissa * torch.exp2(exponent.float())).to(dtype)


def _cpu_rank_order_sum(chunks, average: bool, dtype: torch.dtype) -> torch.Tensor:
    """Left fold of the chunks on the CPU, in FP32, in list order.

    AVG multiplies the FP32 sum by FP32(1 / W), as the implementation defines it.
    """
    accumulator = chunks[0].cpu().float().clone()
    for chunk in chunks[1:]:
        accumulator += chunk.cpu().float()
    if average:
        accumulator *= 1.0 / len(chunks)
    return accumulator.to(dtype)


def _expected_shard(group, tag, numel, dtype, op, scaling_factor=1.0):
    """CPU rank-order reduction of this rank's shard over the given group."""
    group_ranks = torch.distributed.get_process_group_ranks(group)
    world_size = len(group_ranks)
    shard_index = group.rank()
    chunks = []
    for global_rank in group_ranks:
        contribution = _contribution(global_rank, tag, numel, dtype)
        if scaling_factor != 1.0:
            # Same in-place op as start_grad_sync applies before the collective.
            contribution *= scaling_factor
        chunks.append(shard_buffer(contribution, world_size)[shard_index])
    return _cpu_rank_order_sum(chunks, average=(op == AVG), dtype=dtype)


def _assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor, what: str):
    actual = actual.cpu()
    mismatches = (actual.view(-1) != expected.view(-1)).sum().item()
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected), f"{what}: {mismatches}/{actual.numel()} elements differ"


class TestReduceScatterInRankOrder:
    """Direct tests of reduce_scatter_in_rank_order."""

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel()

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("group_size", [None, 6])
    @pytest.mark.parametrize("op", [SUM, AVG])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("async_op", [False, True])
    def test_matches_cpu_rank_order_sum(self, group_size, op, dtype, async_op):
        """The shard equals the CPU left fold in group-rank order, bit for bit.

        A group of 6 checks a non-power-of-two size, where FP32(1/6) is inexact.
        """
        world_size = torch.distributed.get_world_size()
        if group_size is None:
            group = torch.distributed.new_group(list(range(world_size)))
        else:
            if world_size < group_size:
                pytest.skip(f"needs {group_size} ranks")
            group = torch.distributed.new_group(list(range(group_size)))
        if torch.distributed.get_rank() not in torch.distributed.get_process_group_ranks(group):
            return
        group_world_size = group.size()

        numel = group_world_size * 40961
        tag = 10 + (group_size or 0)
        grads = _contribution(torch.distributed.get_rank(), tag, numel, dtype)
        output = shard_buffer(grads, group_world_size)[group.rank()]
        handle = reduce_scatter_in_rank_order(output, grads, op=op, group=group, async_op=async_op)
        if async_op:
            assert handle is not None
            handle.wait()
        else:
            assert handle is None

        expected = _expected_shard(group, tag, numel, dtype, op)
        _assert_bitwise_equal(output, expected, f"rank-order reduce-scatter ({op}, {dtype})")

    def test_inputs_are_order_sensitive(self):
        """Guard: with these inputs, the reverse rank order gives a different FP32 sum.

        Without this, a bit-exact match would not show that the order is fixed.
        """
        group = torch.distributed.group.WORLD
        world_size = torch.distributed.get_world_size()
        if world_size < 3:
            pytest.skip("two addends commute exactly")
        numel = world_size * 40961
        chunks = [
            shard_buffer(_contribution(rank, 99, numel, torch.float32), world_size)[group.rank()]
            for rank in range(world_size)
        ]
        forward = _cpu_rank_order_sum(chunks, average=False, dtype=torch.float32)
        backward = _cpu_rank_order_sum(chunks[::-1], average=False, dtype=torch.float32)
        assert not torch.equal(forward, backward)

    def test_rejects_unsupported_op(self):
        grads = torch.zeros(torch.distributed.get_world_size() * 8, device="cuda")
        output = shard_buffer(grads, torch.distributed.get_world_size())[
            torch.distributed.get_rank()
        ]
        with pytest.raises(AssertionError, match="SUM and AVG"):
            reduce_scatter_in_rank_order(
                output, grads, op=torch.distributed.ReduceOp.MAX, group=None, async_op=False
            )


class _DenseAndExpertModel(torch.nn.Module):
    """Dense layers, plus expert layers whose params use the expert data-parallel group."""

    def __init__(self, hidden: int, num_dense_layers: int, num_expert_layers: int):
        super().__init__()
        self.dense_layers = torch.nn.ModuleList(
            [torch.nn.Linear(hidden, hidden, bias=True) for _ in range(num_dense_layers)]
        )
        self.expert_layers = torch.nn.ModuleList(
            [torch.nn.Linear(hidden, hidden, bias=True) for _ in range(num_expert_layers)]
        )
        for layer in self.expert_layers:
            for param in layer.parameters():
                param.allreduce = False


def _build_ddp(
    *,
    num_expert_layers: int,
    overlap_grad_reduce: bool,
    average_in_collective: bool,
    grad_reduce_in_fp32: bool,
    num_distributed_optimizer_instances: int = 1,
):
    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=grad_reduce_in_fp32,
        use_distributed_optimizer=True,
        overlap_grad_reduce=overlap_grad_reduce,
        bucket_size=6000,  # Several buckets per buffer when overlap_grad_reduce=True.
        average_in_collective=average_in_collective,
        num_distributed_optimizer_instances=num_distributed_optimizer_instances,
        deterministic_mode=True,
    )
    module = _DenseAndExpertModel(
        hidden=48, num_dense_layers=6, num_expert_layers=num_expert_layers
    ).bfloat16()
    return DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config=ddp_config, module=module
    )


def _fill_buckets(bucket_groups, tag_base):
    """Write each rank's seeded contribution into every bucket; return the tags."""
    tags = {}
    for group_index, bucket_group in enumerate(bucket_groups):
        for bucket_index, bucket in enumerate(bucket_group.buckets):
            tag = tag_base + 100 * group_index + bucket_index
            bucket.grad_data.copy_(
                _contribution(
                    torch.distributed.get_rank(),
                    tag,
                    bucket.grad_data.numel(),
                    bucket.grad_data.dtype,
                )
            )
            tags[id(bucket)] = tag
    return tags


def _check_buckets(bucket_groups, tags, op, what):
    for bucket_group in bucket_groups:
        group = bucket_group.intra_distributed_optimizer_instance_group
        for bucket in bucket_group.buckets:
            actual = shard_buffer(bucket.grad_data, group.size())[group.rank()]
            expected = _expected_shard(
                group,
                tags[id(bucket)],
                bucket.grad_data.numel(),
                bucket.grad_data.dtype,
                op,
                scaling_factor=bucket.gradient_scaling_factor,
            )
            _assert_bitwise_equal(actual, expected, f"{what} bucket {bucket.bucket_id}")


@pytest.mark.parametrize("mode", ["sync", "overlap", "multi_bucket_group"])
@pytest.mark.parametrize("average_in_collective", [False, True])
@pytest.mark.parametrize("grad_reduce_in_fp32", [True, False])
def test_ddp_dense_and_expert_grads_match_cpu_rank_order_sum(
    mode: str, average_in_collective: bool, grad_reduce_in_fp32: bool
):
    """DDP reduce-scatters dense and expert grads in rank order, bit for bit.

    sync: overlap_grad_reduce=False, one bucket per buffer.
    overlap: several single-bucket groups in flight; each group drains its predecessor.
    multi_bucket_group: one bucket group holds several buckets.
    """
    world_size = torch.distributed.get_world_size()
    if world_size % 2 != 0:
        pytest.skip("needs an even world size for expert parallelism")
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    op = AVG if average_in_collective else SUM

    model = _build_ddp(
        num_expert_layers=4,
        overlap_grad_reduce=(mode != "sync"),
        average_in_collective=average_in_collective,
        grad_reduce_in_fp32=grad_reduce_in_fp32,
    )
    assert model.buffers and model.expert_parallel_buffers
    dense_dp = model.bucket_groups[0].intra_distributed_optimizer_instance_group.size()
    expert_dp = model.expert_parallel_bucket_groups[0].intra_distributed_optimizer_instance_group
    assert expert_dp.size() == dense_dp // 2

    if mode == "multi_bucket_group":
        dense_groups = partition_buckets(model.buffers, force_single_bucket_group=True)
        expert_groups = partition_buckets(
            model.expert_parallel_buffers, force_single_bucket_group=True
        )
        assert len(dense_groups[0].buckets) > 1 and len(expert_groups[0].buckets) > 1
    else:
        dense_groups = model.bucket_groups
        expert_groups = model.expert_parallel_bucket_groups
        if mode == "overlap":
            assert len(dense_groups) > 1 and len(expert_groups) > 1

    dense_tags = _fill_buckets(dense_groups, tag_base=1000)
    expert_tags = _fill_buckets(expert_groups, tag_base=5000)

    if mode == "multi_bucket_group":
        for bucket_group in dense_groups + expert_groups:
            bucket_group.finish_grad_sync()
    else:
        if mode == "overlap":
            # Dispatch every group first, so several all-to-alls are in flight.
            model.start_grad_sync()
        model.finish_grad_sync()

    _check_buckets(dense_groups, dense_tags, op, "dense")
    _check_buckets(expert_groups, expert_tags, op, "expert")

    Utils.destroy_model_parallel()


@pytest.mark.parametrize("overlap_grad_reduce", [False, True])
@pytest.mark.parametrize("average_in_collective", [False, True])
def test_ddp_rank_order_with_two_optimizer_instances(
    overlap_grad_reduce: bool, average_in_collective: bool
):
    """Rank-order reduce-scatter inside each instance, then the 2-way inter-instance sum.

    Two addends commute exactly, so the result is still independent of the ring.
    """
    world_size = torch.distributed.get_world_size()
    if world_size % 4 != 0:
        pytest.skip("needs a world size divisible by 4")
    Utils.initialize_model_parallel(num_distributed_optimizer_instances=2)
    op = AVG if average_in_collective else SUM

    model = _build_ddp(
        num_expert_layers=0,
        overlap_grad_reduce=overlap_grad_reduce,
        average_in_collective=average_in_collective,
        grad_reduce_in_fp32=True,
        num_distributed_optimizer_instances=2,
    )
    tags = _fill_buckets(model.bucket_groups, tag_base=9000)
    model.finish_grad_sync()

    # Rank lists of every instance's intra group, to rebuild the partial sums of the peer.
    intra_group = model.bucket_groups[0].intra_distributed_optimizer_instance_group
    inter_group = model.bucket_groups[0].inter_distributed_optimizer_instance_group
    all_intra_ranks = [None] * world_size
    torch.distributed.all_gather_object(
        all_intra_ranks, torch.distributed.get_process_group_ranks(intra_group)
    )
    shard_index = intra_group.rank()
    intra_size = intra_group.size()

    for bucket_group in model.bucket_groups:
        for bucket in bucket_group.buckets:
            numel = bucket.grad_data.numel()
            partials = []
            for peer in torch.distributed.get_process_group_ranks(inter_group):
                chunks = []
                for global_rank in all_intra_ranks[peer]:
                    contribution = _contribution(
                        global_rank, tags[id(bucket)], numel, torch.float32
                    )
                    if bucket.gradient_scaling_factor != 1.0:
                        contribution *= bucket.gradient_scaling_factor
                    chunks.append(shard_buffer(contribution, intra_size)[shard_index])
                partials.append(_cpu_rank_order_sum(chunks, op == AVG, torch.float32))
            assert len(partials) == 2
            expected = partials[0] + partials[1]
            if op == AVG:
                expected /= 2
            actual = shard_buffer(bucket.grad_data, intra_size)[shard_index]
            _assert_bitwise_equal(actual, expected, f"bucket {bucket.bucket_id}")

    Utils.destroy_model_parallel()
