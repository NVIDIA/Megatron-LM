# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import contextlib
import dataclasses
import math
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.distributed import (
    DistributedDataParallel,
    DistributedDataParallelConfig,
    param_and_grad_buffer,
)
from megatron.core.distributed.param_and_grad_buffer import (
    _ParamAndGradBucketGroup,
    _ParamAndGradBuffer,
    partition_buckets,
)
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import TestModel, Utils


class TestModelWithExperts(torch.nn.Module):
    """Model with both dense and expert-parallel parameters.

    Dense layers have the default allreduce=True. Expert layers have
    allreduce=False on their parameters, which routes them to a separate
    buffer with a different data-parallel group.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_dense_layers: int,
        num_expert_layers: int,
        bias: bool,
    ):
        super().__init__()
        self.dense_layers = torch.nn.ModuleList(
            [torch.nn.Linear(input_dim, output_dim, bias) for _ in range(num_dense_layers)]
        )
        self.expert_layers = torch.nn.ModuleList(
            [torch.nn.Linear(input_dim, output_dim, bias) for _ in range(num_expert_layers)]
        )
        for layer in self.expert_layers:
            for param in layer.parameters():
                param.allreduce = False


def get_model_and_buffers(
    input_dim: int,
    output_dim: int,
    num_layers: int,
    bias: bool,
    shared_embedding: bool,
    bucket_size: int,
    use_distributed_optimizer: bool,
    overlap_grad_reduce: bool,
    average_in_collective: bool,
    num_distributed_optimizer_instances: int = 1,
    grad_reduce_in_fp32: bool = True,
    param_name_patterns_for_fp32_local_accumulation: tuple = (),
):
    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=grad_reduce_in_fp32,
        use_distributed_optimizer=use_distributed_optimizer,
        overlap_grad_reduce=overlap_grad_reduce,
        bucket_size=bucket_size,
        average_in_collective=average_in_collective,
        num_distributed_optimizer_instances=num_distributed_optimizer_instances,
        param_name_patterns_for_fp32_local_accumulation=param_name_patterns_for_fp32_local_accumulation,
    )
    model = TestModel(
        input_dim=input_dim,
        output_dim=output_dim,
        num_layers=num_layers,
        bias=bias,
        shared_embedding=shared_embedding,
    ).bfloat16()

    # Wrap with DistributedDataParallel, and get underlying buffer.
    # Use dummy TransformerConfig with mostly default values. Avoid divide-by-zero
    # errors for num_attention_heads and num_layers.
    # Pre-compute parameter layouts for the distributed optimizer. Size the layout by the group
    # the optimizer shards over, which is the intra-instance group when there are several
    # optimizer instances. This is the same group DDP hands to the buffer below.
    full_param_layout = None
    if use_distributed_optimizer:
        all_params = [p for p in model.parameters() if p.requires_grad]
        full_param_layout = DistributedOptimizer.compute_full_param_layout(
            all_params,
            bucket_size,
            parallel_state.get_data_parallel_world_size(
                with_context_parallel=True, partial_data_parallel=True
            ),
            ddp_config,
        )
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1),
        ddp_config=ddp_config,
        module=model,
        full_param_layout=full_param_layout,
    )
    assert len(model.buffers) == 1
    param_and_grad_buffer = model.buffers[0]
    bucket_groups = model.bucket_groups

    return model, param_and_grad_buffer, bucket_groups


@pytest.mark.parametrize("bucket_size", [None, 9000, 9025, 9050, 18000, 18050, 20000])
@pytest.mark.parametrize("use_distributed_optimizer", [False, True])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("shared_embedding", [False, True])
def test_bucket_sizes(
    bucket_size: Optional[int], use_distributed_optimizer: bool, bias: bool, shared_embedding: bool
):
    Utils.initialize_model_parallel()

    if shared_embedding and bias:
        # Don't bother running shared_embedding + bias since gold values are trickier to compute.
        return

    input_dim = 95
    output_dim = 95
    num_layers = 10
    _, param_and_grad_buffer, _ = get_model_and_buffers(
        input_dim=input_dim,
        output_dim=output_dim,
        num_layers=num_layers,
        bias=bias,
        shared_embedding=shared_embedding,
        bucket_size=bucket_size,
        use_distributed_optimizer=use_distributed_optimizer,
        overlap_grad_reduce=True,
        average_in_collective=False,
    )

    actual_numel_in_each_bucket = [
        bucket.numel_unpadded for bucket in param_and_grad_buffer.buckets
    ]
    actual_numel_padded_in_each_bucket = [
        bucket.grad_data.numel() for bucket in param_and_grad_buffer.buckets
    ]

    def _pad_if_needed(numel_unpadded, divisor):
        if use_distributed_optimizer:
            return math.ceil(numel_unpadded / divisor) * divisor
        return numel_unpadded

    def _pad_bucket_if_needed(numel_unpadded):
        # Want 128-byte alignment for distributed optimizer.
        divisor = math.lcm(parallel_state.get_data_parallel_world_size(), 128)
        return _pad_if_needed(numel_unpadded, divisor)

    def _pad_param(param_start_index):
        # Every param starts on a 64-element boundary of the buffer.
        return math.ceil(param_start_index / 64) * 64

    if bucket_size is None:
        # If bucket_size is infinite (None), number of buckets should be 1.
        if shared_embedding and use_distributed_optimizer:
            assert len(param_and_grad_buffer.buckets) == 2
        else:
            assert len(param_and_grad_buffer.buckets) == 1
    else:
        # Else, compute number of buckets.
        numel_in_each_bucket = []
        numel_padded_in_each_bucket = []
        numel_in_last_bucket = 0
        param_sizes = []
        for _ in range(num_layers):
            param_sizes.append(input_dim * output_dim)
            if bias:  # Include bias term.
                param_sizes.append(output_dim)
        # Create separate bucket for first parameter from reverse direction.
        if shared_embedding and use_distributed_optimizer:
            numel_in_each_bucket.append(param_sizes[-1])
            numel_padded_in_each_bucket.append(_pad_bucket_if_needed(param_sizes[-1]))
            param_sizes = param_sizes[:-1]
        # Iterate through params in backward direction. Without the distributed optimizer,
        # buckets are not padded, so a bucket can start off a 64-element boundary: align each
        # param's offset in the buffer, not in its bucket.
        bucket_start = sum(numel_padded_in_each_bucket)
        for param_size in param_sizes[::-1]:
            numel_in_last_bucket = _pad_param(bucket_start + numel_in_last_bucket) - bucket_start
            numel_in_last_bucket += param_size
            if numel_in_last_bucket >= bucket_size:
                numel_in_each_bucket.append(numel_in_last_bucket)
                numel_padded_in_each_bucket.append(_pad_bucket_if_needed(numel_in_last_bucket))
                bucket_start += numel_padded_in_each_bucket[-1]
                numel_in_last_bucket = 0
        if numel_in_last_bucket > 0:
            numel_in_each_bucket.append(numel_in_last_bucket)
            numel_padded_in_each_bucket.append(_pad_bucket_if_needed(numel_in_last_bucket))

        assert len(param_and_grad_buffer.buckets) == len(
            numel_in_each_bucket
        ), f"Buckets don't match (got {actual_numel_in_each_bucket} but should be {numel_in_each_bucket})"
        assert actual_numel_in_each_bucket == numel_in_each_bucket, (
            f"Number of parameters in each bucket should be {numel_in_each_bucket}, "
            f"but is {actual_numel_in_each_bucket}"
        )
        if use_distributed_optimizer:
            assert all(
                [
                    x % parallel_state.get_data_parallel_world_size() == 0
                    for x in actual_numel_padded_in_each_bucket
                ]
            ), (
                f"Size of each padded bucket should be divisible by "
                f"{parallel_state.get_data_parallel_world_size()}"
            )
        assert actual_numel_padded_in_each_bucket == numel_padded_in_each_bucket, (
            f"Number of parameters in each padded bucket should be {numel_padded_in_each_bucket}, "
            f"but is {actual_numel_padded_in_each_bucket}"
        )

    Utils.destroy_model_parallel()


def test_param_to_index_alignment_with_padding():
    """Ensure bucket-local param offsets honor padding when DistOpt pads params."""
    Utils.initialize_model_parallel()

    # With input_dim=4, output_dim=4:
    #   - weight: 4*4 = 16 elements
    #   - bias: 4 elements
    # Since 16 % 64 != 0, the bias must be padded away from the weight,
    # making padding observable.
    input_dim = 4
    output_dim = 4
    model, param_and_grad_buffer, _ = get_model_and_buffers(
        input_dim=input_dim,
        output_dim=output_dim,
        num_layers=1,
        bias=True,
        shared_embedding=False,
        bucket_size=None,  # single bucket
        use_distributed_optimizer=True,  # enforces 64-element alignment
        overlap_grad_reduce=True,
        average_in_collective=False,
    )

    bucket = param_and_grad_buffer.buckets[0]
    naive_offset = 0
    padding_observed = False

    for param in bucket.params_list:
        global_start, global_end, _ = param_and_grad_buffer.param_index_map[param]
        expected_local_start = global_start - bucket.offset
        expected_local_end = global_end - bucket.offset
        local_start, local_end = bucket.param_to_index[param]

        # param_to_index should match the padded offsets used in the global buffer.
        assert (local_start, local_end) == (expected_local_start, expected_local_end)

        # At least one param should have been padded relative to naive packing.
        if local_start != naive_offset:
            padding_observed = True
        naive_offset = local_end

        # Verify the slice retrieved via param_to_index matches param.data view.
        param_slice = bucket.param_data.view(-1)[local_start:local_end]
        torch.testing.assert_close(param_slice, param.data.view(-1))

    assert padding_observed, (
        "Expected padding to be applied between params. "
        "Ensure model dimensions are chosen such that param sizes are not multiples of 64."
    )

    Utils.destroy_model_parallel()


@pytest.mark.parametrize("bucket_size", [None, 10])
@pytest.mark.parametrize("grad_reduce_in_fp32", [False, True])
@pytest.mark.parametrize("use_distributed_optimizer", [False, True])
def test_main_grads_are_16_byte_aligned(
    bucket_size: Optional[int], grad_reduce_in_fp32: bool, use_distributed_optimizer: bool
):
    """Every param.main_grad view starts on a 16-byte boundary.

    Kernels that write gradients straight into main_grad require that, e.g. Transformer
    Engine's grouped GEMM for MoE expert weights. With 3x3 weights and 3-element biases,
    packing the params back to back would leave most main_grads off 16-byte boundaries.
    """
    Utils.initialize_model_parallel()

    model, _, _ = get_model_and_buffers(
        input_dim=3,
        output_dim=3,
        num_layers=4,
        bias=True,
        shared_embedding=False,
        bucket_size=bucket_size,
        use_distributed_optimizer=use_distributed_optimizer,
        overlap_grad_reduce=True,
        average_in_collective=False,
        grad_reduce_in_fp32=grad_reduce_in_fp32,
    )

    for name, param in model.module.named_parameters():
        offset = param.main_grad.data_ptr() % 16
        assert offset == 0, f"main_grad of {name} starts {offset} bytes past a 16-byte boundary"

    Utils.destroy_model_parallel()


@pytest.mark.parametrize("use_distributed_optimizer", [False, True])
@pytest.mark.parametrize("overlap_grad_reduce", [False, True])
@pytest.mark.parametrize("average_in_collective", [False, True])
@pytest.mark.parametrize("num_distributed_optimizer_instances", [1, 2])
def test_grad_sync(
    use_distributed_optimizer: bool,
    overlap_grad_reduce: bool,
    average_in_collective: bool,
    num_distributed_optimizer_instances: int,
):
    Utils.initialize_model_parallel(
        num_distributed_optimizer_instances=num_distributed_optimizer_instances
    )
    # Skip test if num_distributed_optimizer_instances > 1 and not using distributed optimizer
    if num_distributed_optimizer_instances > 1 and not use_distributed_optimizer:
        pytest.skip("Multiple optimizer instances require distributed optimizer to be enabled")

    input_dim = 100
    output_dim = 100
    num_layers = 10
    model, param_and_grad_buffer, bucket_groups = get_model_and_buffers(
        input_dim=input_dim,
        output_dim=output_dim,
        num_layers=num_layers,
        bias=True,
        shared_embedding=False,
        bucket_size=None,  # Group all params into single bucket.
        use_distributed_optimizer=use_distributed_optimizer,
        overlap_grad_reduce=overlap_grad_reduce,
        average_in_collective=average_in_collective,
        num_distributed_optimizer_instances=num_distributed_optimizer_instances,
    )
    param_to_bucket_group = {}
    for bucket_group in bucket_groups:
        for param in bucket_group.params:
            assert param not in param_to_bucket_group
            param_to_bucket_group[param] = bucket_group

    param_and_grad_buffer.grad_data.data.fill_(1.0)
    expected_grad_data_value_after_collective = 1
    # Data in param_and_grad_buffer.grad_data[0] is 1/DP.
    # When average_in_collective=False, the grad data is always first scaled by 1/DP and then
    # summed by AR/RS.
    # When use_distributed_optimizer=True, only rank0's param_and_grad_buffer.grad_data[0] is
    # updated; other ranks update another shard of grad_data while keeping
    # param_and_grad_buffer.grad_data[0] unchanged (=1/DP).
    if (
        use_distributed_optimizer
        and (not average_in_collective)
        and parallel_state.get_data_parallel_rank(
            with_context_parallel=True, partial_data_parallel=True
        )
        != 0
    ):
        expected_grad_data_value_after_collective /= parallel_state.get_data_parallel_world_size()

    register_grad_sync_context = (
        contextlib.nullcontext() if overlap_grad_reduce else pytest.raises(AssertionError)
    )

    # Call register_grad_ready for all params before starting test to seed tracking
    # data structures.
    params = list(model.parameters())
    for param in params:
        with register_grad_sync_context:
            bucket_group = param_to_bucket_group[param]
            bucket_group.register_grad_ready(param)
    # Call reset to set .is_first_batch to False.
    for param in params:
        bucket_group = param_to_bucket_group[param]
        bucket_group.reset()

    for i, param in enumerate(params):
        assert param in param_to_bucket_group
        bucket_group = param_to_bucket_group[param]
        finish_grad_sync_context = contextlib.nullcontext()
        if (
            i < (len(params) - 1)
            and overlap_grad_reduce
            and num_distributed_optimizer_instances == 1
        ):
            # Can't finish grad sync until all params have been registered ready.
            finish_grad_sync_context = pytest.raises(AssertionError)

        with register_grad_sync_context:
            bucket_group.register_grad_ready(param)

        with finish_grad_sync_context:
            # When overlap_grad_reduce is True, this should throw an assertion error until all
            # params in the model have registered their grad above.
            # When overlap_grad_reduce is False, the collective is forced through.
            bucket_group.finish_grad_sync()

        expected_grad_data_value = expected_grad_data_value_after_collective
        if overlap_grad_reduce and i < (len(params) - 1):
            expected_grad_data_value = 1
        assert param_and_grad_buffer.grad_data[0] == expected_grad_data_value

        if not overlap_grad_reduce:
            # Reset grad_data for subsequent collectives.
            param_and_grad_buffer.grad_data.data.fill_(1.0)

    Utils.destroy_model_parallel()


@pytest.mark.parametrize("force_all_reduce", [False, True])
def test_force_all_reduce_uses_correct_collective(force_all_reduce: bool):
    """Test that force_all_reduce=True causes all-reduce to be used instead of reduce-scatter."""
    Utils.initialize_model_parallel()

    input_dim = 100
    output_dim = 100
    num_layers = 2
    model, param_and_grad_buffer, _ = get_model_and_buffers(
        input_dim=input_dim,
        output_dim=output_dim,
        num_layers=num_layers,
        bias=True,
        shared_embedding=False,
        bucket_size=None,
        use_distributed_optimizer=True,  # This normally uses reduce-scatter.
        overlap_grad_reduce=False,
        average_in_collective=False,
    )

    # Mock the collective operations to track which one is called.
    with (
        mock.patch('torch.distributed.all_reduce') as mock_all_reduce,
        mock.patch(
            'megatron.core.distributed.param_and_grad_buffer.dist_reduce_scatter_func'
        ) as mock_reduce_scatter,
    ):
        # Set up the mocks to be no-ops.
        mock_all_reduce.return_value = None
        mock_reduce_scatter.return_value = None

        # Trigger the grad sync via the DDP model's finish_grad_sync method.
        model.finish_grad_sync(force_all_reduce=force_all_reduce)

        if force_all_reduce:
            # When force_all_reduce=True, all_reduce should be called.
            assert (
                mock_all_reduce.called
            ), "Expected all_reduce to be called when force_all_reduce=True"
            assert (
                not mock_reduce_scatter.called
            ), "Expected reduce_scatter NOT to be called when force_all_reduce=True"
        else:
            # When force_all_reduce=False with distributed optimizer, reduce_scatter should be called.
            assert (
                mock_reduce_scatter.called
            ), "Expected reduce_scatter to be called when force_all_reduce=False"
            assert (
                not mock_all_reduce.called
            ), "Expected all_reduce NOT to be called when force_all_reduce=False"

    Utils.destroy_model_parallel()


def test_start_param_sync_dp_size_1():
    """When dp_size == 1 (e.g., expt_dp_size == 1), start_param_sync should set
    param_gather_dispatched=True and return immediately without launching any
    all-gather collective."""
    world_size = Utils.world_size
    Utils.initialize_model_parallel(tensor_model_parallel_size=world_size)

    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=True,
        use_distributed_optimizer=False,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        bucket_size=None,
    )
    module = TestModel(
        input_dim=32, output_dim=32, num_layers=2, bias=False, shared_embedding=False
    ).bfloat16()
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config=ddp_config, module=module
    )

    # Confirm dp_size == 1 in the test environment.
    for bg in model.bucket_groups:
        assert bg.intra_distributed_optimizer_instance_size == 1

    with mock.patch('torch.distributed.all_gather') as mock_all_gather:
        for bg in model.bucket_groups:
            assert not bg.param_gather_dispatched
            bg.start_param_sync()
            assert (
                bg.param_gather_dispatched
            ), "param_gather_dispatched should be True after start_param_sync with dp_size=1"
        # No all-gather should have been called.
        assert not mock_all_gather.called, "all_gather should not be called when dp_size == 1"

    Utils.destroy_model_parallel()


@pytest.mark.parametrize("model_kind", ["dense", "experts", "mixed_dtype"])
def test_param_gather_in_forward_order(model_kind: str):
    """With param_gather_in_forward_order, start_param_sync dispatches the bucket groups in
    layer order (the first layer first), also when BF16 and FP32 layers alternate and so sit in
    different buffers, and the gathered parameters are identical to the default order."""
    Utils.initialize_model_parallel()
    bucket_size = 10000  # One Linear(95, 95) layer per bucket.
    with_experts = model_kind == "experts"

    def run(forward_order: bool):
        ddp_config = DistributedDataParallelConfig(
            grad_reduce_in_fp32=True,
            use_distributed_optimizer=True,
            overlap_grad_reduce=True,
            overlap_param_gather=True,
            bucket_size=bucket_size,
            param_gather_in_forward_order=forward_order,
        )
        torch.manual_seed(1234)
        if with_experts:
            module = TestModelWithExperts(95, 95, 4, 3, bias=True).bfloat16()
            layers = list(module.dense_layers) + list(module.expert_layers)
        else:
            module = TestModel(95, 95, 5, bias=True, shared_embedding=False).bfloat16()
            layers = list(module.layers)
            if model_kind == "mixed_dtype":
                # Layers 1 and 3 in FP32: two buffers that interleave across the layers.
                for layer in layers[1::2]:
                    layer.float()
        param_layer = {param: i for i, layer in enumerate(layers) for param in layer.parameters()}
        all_params = [p for p in module.parameters() if p.requires_grad]
        full_param_layout = DistributedOptimizer.compute_full_param_layout(
            all_params,
            bucket_size,
            parallel_state.get_data_parallel_world_size(
                with_context_parallel=True, partial_data_parallel=True
            ),
            ddp_config,
        )
        model = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1),
            ddp_config=ddp_config,
            module=module,
            full_param_layout=full_param_layout,
        )
        assert len(model.bucket_groups) > 1
        if with_experts:
            assert len(model.expert_parallel_bucket_groups) > 1
        if model_kind == "mixed_dtype":
            assert len(model.buffers) == 2
        bucket_groups = model.bucket_groups + model.expert_parallel_bucket_groups

        # Every rank writes its own shard of each bucket with values that depend on the
        # position and the bucket ID, and garbage elsewhere, so the result depends on every
        # rank's shard and a swap of two buckets' shards changes it. All values are integers
        # of at most 125 in magnitude, so they are exact in BF16.
        expected = []
        bucket_id = 0
        for bucket_group in bucket_groups:
            rank = bucket_group.intra_distributed_optimizer_instance_rank
            size = bucket_group.intra_distributed_optimizer_instance_size
            for bucket in bucket_group.buckets:
                bucket_id += 1
                flat = bucket.param_data.view(-1)
                values = (
                    torch.arange(flat.numel(), device=flat.device, dtype=torch.float32)
                    .add(37 * bucket_id)
                    .remainder(251)
                    .sub(125)
                    .to(flat.dtype)
                )
                expected.append(values)
                flat.fill_(-1000.0 - rank)
                shard = flat.numel() // size
                flat[rank * shard : (rank + 1) * shard].copy_(
                    values[rank * shard : (rank + 1) * shard]
                )

        dispatched = []
        original = _ParamAndGradBucketGroup.start_param_sync

        def record(bucket_group, *args, **kwargs):
            dispatched.append(bucket_group)
            return original(bucket_group, *args, **kwargs)

        with mock.patch.object(_ParamAndGradBucketGroup, "start_param_sync", record):
            model.start_param_sync()
        for bucket_group in bucket_groups:
            bucket_group.finish_param_sync(skip_next_bucket_dispatch=True)
        torch.cuda.synchronize()

        assert sorted(map(id, dispatched)) == sorted(map(id, bucket_groups))
        assert dispatched == model.param_gather_bucket_groups()
        if forward_order:
            # The actual layer order: the first layer of each dispatched group increases.
            first_layers = [
                min(param_layer[p] for bucket in g.buckets for p in bucket.params_list)
                for g in dispatched
            ]
            assert first_layers == sorted(first_layers), first_layers
            assert first_layers[0] == 0
            # One list drives the dispatch and the prefetch chain.
            chain = [g.next_param_gather_bucket_group for g in dispatched]
            assert chain == dispatched[1:] + [None]
        else:
            assert dispatched == bucket_groups
        gathered = [
            bucket.param_data.view(-1).clone()
            for bucket_group in bucket_groups
            for bucket in bucket_group.buckets
        ]
        for got, want in zip(gathered, expected):
            assert torch.equal(got, want)
        return gathered

    default_order = run(False)
    forward_order = run(True)
    assert len(default_order) == len(forward_order)
    for a, b in zip(default_order, forward_order):
        assert torch.equal(a, b)

    Utils.destroy_model_parallel()


def test_param_gather_in_forward_order_must_agree_across_ranks():
    """DDP setup fails on every rank when the ranks of a data-parallel group disagree on
    param_gather_in_forward_order: their all-gathers would pair different bucket groups."""
    Utils.initialize_model_parallel()
    if parallel_state.get_data_parallel_world_size(with_context_parallel=True) == 1:
        Utils.destroy_model_parallel()
        pytest.skip("needs a data-parallel group with more than one rank")

    def build(forward_order: bool):
        ddp_config = DistributedDataParallelConfig(
            grad_reduce_in_fp32=True,
            use_distributed_optimizer=True,
            overlap_grad_reduce=True,
            overlap_param_gather=True,
            bucket_size=10000,
            param_gather_in_forward_order=forward_order,
        )
        return DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1),
            ddp_config=ddp_config,
            module=TestModel(95, 95, 2, bias=True).bfloat16(),
        )

    with pytest.raises(AssertionError, match="param_gather_in_forward_order"):
        build(forward_order=torch.distributed.get_rank() == 0)
    for forward_order in (False, True):  # Agreeing ranks build without error.
        build(forward_order)
    Utils.destroy_model_parallel()


def test_param_gather_in_forward_order_is_keyword_only():
    """The option does not shift the positional arguments of DistributedDataParallelConfig."""
    config_fields = {f.name: f for f in dataclasses.fields(DistributedDataParallelConfig)}
    assert config_fields["param_gather_in_forward_order"].kw_only
    positional_names = [name for name, f in config_fields.items() if not f.kw_only]
    index = positional_names.index("use_distributed_optimizer")
    config = DistributedDataParallelConfig(*([False] * index + [True]))
    assert config.use_distributed_optimizer
    assert not config.param_gather_in_forward_order


class TestFreeOverlapBuffers:
    """Tests for free_overlap_buffers() which releases GPU memory before async checkpoint saves."""

    @staticmethod
    def _make_model():
        """Create a DDP-wrapped model with overlap_param_gather enabled."""
        Utils.initialize_model_parallel()
        ddp_config = DistributedDataParallelConfig(
            grad_reduce_in_fp32=True,
            use_distributed_optimizer=False,
            overlap_grad_reduce=True,
            overlap_param_gather=True,
            bucket_size=None,
        )
        module = TestModel(
            input_dim=32, output_dim=32, num_layers=2, bias=False, shared_embedding=False
        ).bfloat16()
        model = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1),
            ddp_config=ddp_config,
            module=module,
        )
        return model

    def test_bucket_group_clears_buffers(self):
        """free_overlap_buffers on a bucket group should None-out per-bucket layerwise buffers."""
        model = self._make_model()

        for bg in model.bucket_groups:
            # Simulate buffers that would be allocated by start_param_sync.
            for bucket in bg.buckets:
                bucket.layerwise_gather_list = [torch.empty(8), torch.empty(8)]

            bg.free_overlap_buffers()

            for bucket in bg.buckets:
                assert (
                    bucket.layerwise_gather_list is None
                ), "layerwise_gather_list should be None after free_overlap_buffers"

        Utils.destroy_model_parallel()

    def test_bucket_group_waits_on_pending_handle(self):
        """free_overlap_buffers should wait() on any pending param_gather_handle."""
        model = self._make_model()

        for bg in model.bucket_groups:
            mock_handle = mock.MagicMock()
            bg.param_gather_handle = mock_handle

            bg.free_overlap_buffers()

            mock_handle.wait.assert_called_once()
            assert (
                bg.param_gather_handle is None
            ), "param_gather_handle should be None after free_overlap_buffers"

        Utils.destroy_model_parallel()

    def test_bucket_group_noop_when_no_buffers(self):
        """free_overlap_buffers should be safe to call when no buffers are allocated."""
        model = self._make_model()

        for bg in model.bucket_groups:
            assert bg.param_gather_handle is None
            for bucket in bg.buckets:
                assert bucket.layerwise_gather_list is None

            # Should not raise.
            bg.free_overlap_buffers()

        Utils.destroy_model_parallel()

    def test_ddp_free_overlap_buffers_delegates(self):
        """DDP.free_overlap_buffers should call free_overlap_buffers on all bucket groups."""
        model = self._make_model()

        with mock.patch.object(type(model.bucket_groups[0]), 'free_overlap_buffers') as mock_free:
            model.free_overlap_buffers()
            assert mock_free.call_count == len(
                model.bucket_groups + model.expert_parallel_bucket_groups
            ), "free_overlap_buffers should be called on every bucket group"

        Utils.destroy_model_parallel()


class TestFP32LocalGradAccumulation:
    """Tests for the FP32 local gradient accumulation feature
    (param_name_patterns_for_fp32_local_accumulation)."""

    @staticmethod
    def _make_model(patterns, bucket_size=None):
        """Create a DDP-wrapped model with FP32 local grad accumulation patterns."""
        return get_model_and_buffers(
            input_dim=100,
            output_dim=100,
            num_layers=3,
            bias=True,
            shared_embedding=False,
            bucket_size=bucket_size,
            use_distributed_optimizer=False,
            overlap_grad_reduce=False,
            average_in_collective=False,
            grad_reduce_in_fp32=False,
            param_name_patterns_for_fp32_local_accumulation=patterns,
        )

    def test_config_validation_with_grad_reduce_in_fp32(self):
        """param_name_patterns_for_fp32_local_accumulation and grad_reduce_in_fp32 are
        mutually exclusive."""
        with pytest.raises(AssertionError):
            DistributedDataParallelConfig(
                grad_reduce_in_fp32=True, param_name_patterns_for_fp32_local_accumulation=('all',)
            ).validate()

    def test_pattern_matching_creates_fp32_main_grad(self):
        """Params matching patterns should get a float32 main_grad and a
        main_grad_copy_in_grad_buffer; non-matching params should not."""
        Utils.initialize_model_parallel()
        # Match only weight params (not bias).
        model, buf, _ = self._make_model(patterns=('*.weight',))

        for name, param in model.module.named_parameters():
            if 'weight' in name:
                assert param.main_grad.dtype == torch.float32, f"{name} main_grad should be float32"
                assert hasattr(param, 'main_grad_copy_in_grad_buffer')
                assert param.main_grad_copy_in_grad_buffer is not None
                # The copy in grad buffer should be in the buffer's grad dtype (bf16).
                assert param.main_grad_copy_in_grad_buffer.dtype == buf.grad_dtype
            else:
                # Bias params should not be promoted.
                assert (
                    param.main_grad.dtype == buf.grad_dtype
                ), f"{name} main_grad should remain in grad_dtype"
                assert getattr(param, 'main_grad_copy_in_grad_buffer', None) is None

        Utils.destroy_model_parallel()

    def test_all_pattern_matches_every_param(self):
        """The 'all' pattern should match every parameter."""
        Utils.initialize_model_parallel()
        model, buf, _ = self._make_model(patterns=('all',))

        for name, param in model.module.named_parameters():
            assert (
                param.main_grad.dtype == torch.float32
            ), f"{name} main_grad should be float32 with 'all' pattern"
            assert getattr(param, 'main_grad_copy_in_grad_buffer', None) is not None

        Utils.destroy_model_parallel()

    def test_bucket_tracks_params_with_extra_main_grads(self):
        """Each bucket's params_with_extra_main_grads should contain exactly
        the params that matched the patterns."""
        Utils.initialize_model_parallel()
        model, buf, _ = self._make_model(patterns=('*.weight',))

        promoted_params = set()
        for name, param in model.module.named_parameters():
            if 'weight' in name:
                promoted_params.add(param)

        bucket_promoted = set()
        for bucket in buf.buckets:
            for param in bucket.params_with_extra_main_grads:
                bucket_promoted.add(param)
            # Every param in params_with_extra_main_grads should also be in bucket.params.
            assert bucket.params_with_extra_main_grads == [] or set(
                bucket.params_with_extra_main_grads
            ).issubset(bucket.params)

        assert (
            bucket_promoted == promoted_params
        ), "Bucket-tracked promoted params should match the set of pattern-matched params"

        Utils.destroy_model_parallel()

    def test_no_patterns_means_no_extra_main_grads(self):
        """With no patterns, no params should have extra main_grads."""
        Utils.initialize_model_parallel()
        _, buf, _ = self._make_model(patterns=())

        assert len(buf.extra_main_grads) == 0
        for bucket in buf.buckets:
            assert len(bucket.params_with_extra_main_grads) == 0

        Utils.destroy_model_parallel()

    def test_reset_zeros_extra_main_grads(self):
        """reset() should zero out both grad_data and all extra main_grads."""
        Utils.initialize_model_parallel()
        _, buf, _ = self._make_model(patterns=('all',))

        # Fill extra main_grads and grad_data with non-zero values.
        buf.grad_data.fill_(1.0)
        for grad in buf.extra_main_grads:
            grad.fill_(42.0)

        buf.reset()

        assert torch.all(buf.grad_data == 0), "grad_data should be zeroed after reset"
        for grad in buf.extra_main_grads:
            assert torch.all(grad == 0), "extra main_grads should be zeroed after reset"

        Utils.destroy_model_parallel()

    def test_scale_gradients_scales_extra_main_grads(self):
        """scale_gradients() should scale both grad_data and extra main_grads."""
        Utils.initialize_model_parallel()
        _, buf, _ = self._make_model(patterns=('all',))

        buf.grad_data.fill_(2.0)
        for grad in buf.extra_main_grads:
            grad.fill_(4.0)

        buf.scale_gradients(torch.tensor(0.5, device=buf.grad_data.device, dtype=torch.float32))

        assert torch.allclose(
            buf.grad_data, torch.tensor(1.0, dtype=buf.grad_data.dtype)
        ), "grad_data should be scaled"
        for grad in buf.extra_main_grads:
            assert torch.allclose(
                grad, torch.tensor(2.0, dtype=grad.dtype)
            ), "extra main_grads should be scaled"

        Utils.destroy_model_parallel()

    def test_grad_sync_copies_to_and_from_comm_buffer(self):
        """During grad sync, values in FP32 main_grad should be copied to the comm buffer
        before the collective, and the reduced result should be copied back afterward."""
        Utils.initialize_model_parallel()
        model, buf, bucket_groups = self._make_model(patterns=('all',))

        # Simulate accumulated gradients in FP32 main_grad.
        for param in model.parameters():
            param.main_grad.fill_(1.0)

        # Run grad sync (non-overlapped, so finish_grad_sync triggers start + wait).
        model.finish_grad_sync()

        # After sync, main_grad should contain the reduced result (not the original 1.0,
        # since the collective may have scaled / averaged). The key invariant is that
        # main_grad should equal main_grad_copy_in_grad_buffer (the comm buffer slice)
        # after the copy-back.
        for param in model.parameters():
            if getattr(param, 'main_grad_copy_in_grad_buffer', None) is not None:
                torch.testing.assert_close(
                    param.main_grad,
                    param.main_grad_copy_in_grad_buffer.float(),
                    msg="main_grad should equal comm buffer after grad sync copy-back",
                )

        Utils.destroy_model_parallel()


class TestNVFP4IndexMaps:
    """Tests for NVFP4 dual index map (param_index_map and nvfp4_packed_param_index_map).

    These tests mock NVFP4 functions and CUDA so they run on CPU without GPUs.
    The mocking replaces is_nvfp4tensor (to treat regular bf16 params as NVFP4),
    get_nvfp4_rowwise_packed_shape (to halve last dim), modify_nvfp4_rowwise_storage
    (no-op), and torch.cuda.current_device (to allocate on CPU).
    """

    @staticmethod
    def _make_buffer(
        param_shapes,
        nvfp4_param_indices=None,
        use_distributed_optimizer=False,
        bucket_size=None,
        dp_world_size=1,
    ):
        """Create a _ParamAndGradBuffer with some params mocked as NVFP4.

        Args:
            param_shapes: List of (name, shape) tuples for each parameter.
            nvfp4_param_indices: Set of indices into param_shapes to treat as NVFP4.
            use_distributed_optimizer: Whether to use distributed optimizer.
            bucket_size: Bucket size for splitting.
            dp_world_size: Simulated data parallel world size.

        Returns:
            (buffer, params) where params is the ordered list of nn.Parameters.
        """
        params = []
        params_with_names = []
        param_to_name = {}
        for name, shape in param_shapes:
            param = torch.nn.Parameter(torch.randn(shape, dtype=torch.bfloat16))
            params.append(param)
            params_with_names.append((param, name))
            param_to_name[param] = name

        if nvfp4_param_indices is None:
            nvfp4_param_indices = set()
        nvfp4_params = {params[i] for i in nvfp4_param_indices}
        has_nvfp4 = len(nvfp4_params) > 0

        def mock_is_nvfp4(t):
            return any(t is p for p in nvfp4_params)

        def mock_packed_shape(shape):
            packed = list(shape)
            packed[-1] = packed[-1] // 2
            return torch.Size(packed)

        mock_dp_group = mock.MagicMock()
        mock_dp_group.size.return_value = dp_world_size
        mock_pg = mock.MagicMock()

        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=use_distributed_optimizer,
            overlap_grad_reduce=False,
            bucket_size=bucket_size,
            average_in_collective=False,
        )

        # Pre-compute layout for distributed optimizer (with bucket padding);
        # otherwise use default (param starts padded, buckets not padded).
        param_layout = None
        if use_distributed_optimizer:
            param_layout = DistributedOptimizer._compute_per_buffer_param_layout(
                params, bucket_size, dp_world_size, ddp_config, list(range(len(params)))
            )

        with (
            mock.patch(
                'megatron.core.distributed.param_and_grad_buffer.is_nvfp4tensor',
                side_effect=mock_is_nvfp4,
            ),
            mock.patch(
                'megatron.core.distributed.param_and_grad_buffer.get_nvfp4_rowwise_packed_shape',
                side_effect=mock_packed_shape,
            ),
            mock.patch(
                'megatron.core.distributed.param_and_grad_buffer.modify_nvfp4_rowwise_storage'
            ),
            mock.patch('torch.cuda.current_device', return_value='cpu'),
        ):
            buffer = _ParamAndGradBuffer(
                ddp_config=ddp_config,
                param_dtype=torch.uint8 if has_nvfp4 else torch.bfloat16,
                grad_dtype=torch.bfloat16,
                params_with_names=params_with_names,
                data_parallel_group=mock_dp_group,
                bucket_size=bucket_size,
                param_to_name=param_to_name,
                gradient_scaling_factor=1.0,
                param_indices=list(range(len(params))),
                nccl_ub=False,
                pg_collection=mock_pg,
                param_layout=param_layout,
            )

        return buffer, params

    def test_exact_index_values_without_distributed_optimizer(self):
        """Verify exact index map values for a simple case without distributed optimizer."""
        param_shapes = [('layer0.weight', (100, 100)), ('layer1.weight', (100, 100))]
        buffer, params = self._make_buffer(param_shapes, nvfp4_param_indices={0, 1})

        # Buffer processes params in reverse order: params[1] first, params[0] second, at the
        # next 64-element boundary. The packed map only serves the param buffer, which only the
        # distributed optimizer allocates, and is not padded here.
        assert buffer.param_index_map[params[1]] == (0, 10000, 0)
        assert buffer.param_index_map[params[0]] == (10048, 20048, 0)
        assert buffer.nvfp4_packed_param_index_map[params[1]] == (0, 5000, 0)
        assert buffer.nvfp4_packed_param_index_map[params[0]] == (5000, 10000, 0)

        assert buffer.numel == 20048
        assert buffer.nvfp4_packed_numel == 10000

    def test_non_nvfp4_exact_values_match_original(self):
        """Non-NVFP4 param_index_map values should be identical to original behavior."""
        param_shapes = [('layer0.weight', (100, 100)), ('layer1.weight', (100, 100))]
        buffer, params = self._make_buffer(param_shapes)

        # Without NVFP4 or distributed optimizer, params start on 64-element boundaries.
        assert buffer.param_index_map[params[1]] == (0, 10000, 0)
        assert buffer.param_index_map[params[0]] == (10048, 20048, 0)
        assert buffer.numel == 20048

    def test_nvfp4_multi_bucket_param_to_index(self):
        """param_to_index in each bucket should be relative to that bucket's full-numel offset."""
        param_shapes = [
            ('layer0.weight', (100, 100)),
            ('layer1.weight', (100, 100)),
            ('layer2.weight', (100, 100)),
            ('layer3.weight', (100, 100)),
        ]
        # bucket_size=15000: each param is 10000 full numel, so 2 params per bucket.
        buffer, params = self._make_buffer(
            param_shapes, nvfp4_param_indices={0, 1, 2, 3}, bucket_size=15000
        )

        assert len(buffer.buckets) == 2
        for bucket in buffer.buckets:
            for param in bucket.params_list:
                global_start, global_end, _ = buffer.param_index_map[param]
                local_start, local_end = bucket.param_to_index[param]
                assert local_start == global_start - bucket.offset
                assert local_end == global_end - bucket.offset
                assert local_end - local_start == param.data.nelement()

    @pytest.mark.parametrize("dp_world_size", [1, 2, 4, 8])
    def test_nvfp4_with_distributed_optimizer(self, dp_world_size):
        """With distributed optimizer, both packed and unpacked indices should be padded."""
        param_shapes = [('layer0.weight', (98, 101)), ('layer1.weight', (98, 101))]
        buffer, params = self._make_buffer(
            param_shapes,
            nvfp4_param_indices={0, 1},
            use_distributed_optimizer=True,
            dp_world_size=dp_world_size,
        )

        # Param starts should be 64-aligned in both maps.
        for param in params:
            start, end, _ = buffer.param_index_map[param]
            assert start % 64 == 0, f"Unpacked start {start} should be 64-aligned"
            assert end - start == param.data.nelement()

        for param in params:
            start, end, _ = buffer.nvfp4_packed_param_index_map[param]
            assert start % 64 == 0, f"Packed start {start} should be 64-aligned"
            assert end - start == param.data.nelement() // 2

        # Buffer numel should be divisible by dp_world_size.
        assert buffer.numel % dp_world_size == 0
        assert buffer.nvfp4_packed_numel % dp_world_size == 0

    def test_nvfp4_mixed_params(self):
        """Test buffer with a mix of NVFP4 and non-NVFP4 params."""
        param_shapes = [
            ('linear.weight', (100, 100)),  # NVFP4.
            ('layernorm.weight', (100,)),  # Non-NVFP4 (bf16).
        ]
        buffer, params = self._make_buffer(param_shapes, nvfp4_param_indices={0})

        # Non-NVFP4 param should have same span in both maps.
        packed_start, packed_end, _ = buffer.nvfp4_packed_param_index_map[params[1]]
        unpacked_start, unpacked_end, _ = buffer.param_index_map[params[1]]
        assert packed_end - packed_start == unpacked_end - unpacked_start == 100

        # NVFP4 param should have half the span in packed map.
        packed_start, packed_end, _ = buffer.nvfp4_packed_param_index_map[params[0]]
        unpacked_start, unpacked_end, _ = buffer.param_index_map[params[0]]
        assert packed_end - packed_start == 5000  # numel // 2.
        assert unpacked_end - unpacked_start == 10000  # Full numel.

    def test_nvfp4_varied_param_sizes(self):
        """Test with different param sizes to verify offsets accumulate correctly."""
        param_shapes = [('small.weight', (10, 20)), ('large.weight', (100, 200))]
        buffer, params = self._make_buffer(param_shapes, nvfp4_param_indices={0, 1})

        # Reversed order: large (params[1]) processed first, then small (params[0]).
        large_packed_start = 0
        large_packed_end = 100 * 200 // 2  # 10000.
        small_packed_start = large_packed_end
        small_packed_end = small_packed_start + 10 * 20 // 2  # 10100.

        assert buffer.nvfp4_packed_param_index_map[params[1]] == (
            large_packed_start,
            large_packed_end,
            0,
        )
        assert buffer.nvfp4_packed_param_index_map[params[0]] == (
            small_packed_start,
            small_packed_end,
            0,
        )

        large_unpacked_start = 0
        large_unpacked_end = 100 * 200  # 20000.
        small_unpacked_start = 20032  # The next 64-element boundary.
        small_unpacked_end = small_unpacked_start + 10 * 20  # 20232.

        assert buffer.param_index_map[params[1]] == (large_unpacked_start, large_unpacked_end, 0)
        assert buffer.param_index_map[params[0]] == (small_unpacked_start, small_unpacked_end, 0)


@pytest.mark.parametrize("num_distributed_optimizer_instances", [1, 2])
def test_optimizer_shards_cover_every_param(num_distributed_optimizer_instances: int):
    """Every parameter must be owned by exactly one rank of the buffer's data-parallel group.

    ``DistributedOptimizer._build_model_gbuf_range`` splits each bucket into N shards and gives
    rank ``r`` the r-th one, while the reduce-scatter/all-gather runs over the buffer's
    ``data_parallel_group``. N must therefore equal that group's size. If N is larger (e.g. taken
    from a layout sized by the full DP world while the group is intra-optimizer-instance), the
    trailing shards belong to no rank: those params are never updated by the optimizer and vanish
    from grad-norm, num-zeros and params-norm, which are summed over owned shards only.
    """
    Utils.initialize_model_parallel(
        num_distributed_optimizer_instances=num_distributed_optimizer_instances
    )

    _, param_and_grad_buffer, _ = get_model_and_buffers(
        input_dim=100,
        output_dim=100,
        num_layers=2,
        bias=True,
        shared_embedding=False,
        bucket_size=None,
        use_distributed_optimizer=True,
        overlap_grad_reduce=False,
        average_in_collective=False,
        num_distributed_optimizer_instances=num_distributed_optimizer_instances,
    )

    # Sum the parameter elements this rank owns across every bucket.
    owned_numel = 0
    for bucket_index in range(len(param_and_grad_buffer.buckets)):
        param_map = DistributedOptimizer._build_model_gbuf_range(
            param_and_grad_buffer, bucket_index
        )["param_map"]
        for param_ranges in param_map.values():
            owned_numel += param_ranges["param"].size

    owned_total = torch.tensor([owned_numel], dtype=torch.long, device='cuda')
    torch.distributed.all_reduce(owned_total, group=param_and_grad_buffer.data_parallel_group)

    expected_numel = sum(param.numel() for param in param_and_grad_buffer.params)
    assert owned_total.item() == expected_numel, (
        f"Optimizer shards cover {owned_total.item()} of {expected_numel} param elements; "
        f"{expected_numel - owned_total.item()} elements are owned by no rank"
    )

    Utils.destroy_model_parallel()


@pytest.mark.parametrize("bucket_size", [None, 9000])
@pytest.mark.parametrize("num_distributed_optimizer_instances", [1, 2])
def test_grad_shard_range_matches_optimizer(
    bucket_size: Optional[int], num_distributed_optimizer_instances: int
):
    """``get_grad_shard_range`` is the part of each param that the distributed optimizer of this
    rank owns, and the union over the buffer's data-parallel group is the whole param.

    The optimizer's ranges, the reduce-scatter output and the all-gather input are all this rank's
    ``_ParamAndGradBucket.get_shard_range`` of each bucket."""
    Utils.initialize_model_parallel(
        num_distributed_optimizer_instances=num_distributed_optimizer_instances
    )

    _, param_and_grad_buffer, bucket_groups = get_model_and_buffers(
        input_dim=100,
        output_dim=100,
        num_layers=3,
        bias=True,
        shared_embedding=False,
        bucket_size=bucket_size,
        use_distributed_optimizer=True,
        overlap_grad_reduce=False,
        average_in_collective=False,
        num_distributed_optimizer_instances=num_distributed_optimizer_instances,
    )

    group = param_and_grad_buffer.data_parallel_group
    shard_ranges = {
        bucket.grad_data.data_ptr(): (bucket, bucket.get_shard_range(group.rank(), group.size()))
        for bucket in param_and_grad_buffer.buckets
    }

    owned = {}
    for bucket_index, bucket in enumerate(param_and_grad_buffer.buckets):
        shard_start, shard_end = bucket.get_shard_range(group.rank(), group.size())
        param_map = DistributedOptimizer._build_model_gbuf_range(
            param_and_grad_buffer, bucket_index
        )["param_map"]
        for param, param_ranges in param_map.items():
            owned[param] = (param_ranges["param"].start, param_ranges["param"].end)
            in_bucket = param_ranges["gbuf_world_in_bucket"]
            assert shard_start <= in_bucket.start < in_bucket.end <= shard_end

    # The reduce-scatter writes into, and the all-gather reads from, the same shard of each bucket.
    from megatron.core.distributed import param_and_grad_buffer as param_and_grad_buffer_module

    with (
        mock.patch.object(
            param_and_grad_buffer_module,
            "dist_reduce_scatter_func",
            wraps=param_and_grad_buffer_module.dist_reduce_scatter_func,
        ) as reduce_scatter,
        mock.patch.object(
            param_and_grad_buffer_module,
            "dist_all_gather_func",
            wraps=param_and_grad_buffer_module.dist_all_gather_func,
        ) as all_gather_into_tensor,
    ):
        for bucket_group in bucket_groups:
            bucket_group.finish_grad_sync()
            bucket_group.start_param_sync()
    assert reduce_scatter.call_count == len(param_and_grad_buffer.buckets)
    assert all_gather_into_tensor.call_count == len(param_and_grad_buffer.buckets)
    for call in reduce_scatter.call_args_list:
        local_view, bucket_data = call.args[0], call.args[1]
        bucket, (shard_start, shard_end) = shard_ranges[bucket_data.data_ptr()]
        expected = bucket.grad_data[shard_start:shard_end]
        assert local_view.data_ptr() == expected.data_ptr()
        assert local_view.numel() == expected.numel()
    for call in all_gather_into_tensor.call_args_list:
        bucket_data, local_view = call.args[0], call.args[1]
        bucket = next(b for b in param_and_grad_buffer.buckets if b.param_data is bucket_data)
        shard_start, shard_end = bucket.get_shard_range(group.rank(), group.size())
        expected = bucket.param_data[shard_start:shard_end]
        assert local_view.data_ptr() == expected.data_ptr()
        assert local_view.numel() == expected.numel()

    for param in param_and_grad_buffer.params:
        assert param_and_grad_buffer.get_grad_shard_range(param) == owned.get(param, (0, 0))
        assert param_and_grad_buffer.get_grad_shard_range_union(param, param.main_grad, group) == (
            0,
            param.numel(),
        )
        # The union is cached: a second call needs no collective.
        with mock.patch.object(torch.distributed, "all_gather") as all_gather:
            assert param_and_grad_buffer.get_grad_shard_range_union(
                param, param.main_grad, group
            ) == (0, param.numel())
            all_gather.assert_not_called()

    # A param that is not in the buffer has no shard range.
    assert param_and_grad_buffer.get_grad_shard_range(torch.nn.Parameter(torch.zeros(4))) is None

    Utils.destroy_model_parallel()


def test_grad_shard_range_without_distributed_optimizer():
    """Without a distributed optimizer the buffer is not sharded, so there is no shard range."""
    Utils.initialize_model_parallel()

    _, param_and_grad_buffer, _ = get_model_and_buffers(
        input_dim=100,
        output_dim=100,
        num_layers=2,
        bias=True,
        shared_embedding=False,
        bucket_size=None,
        use_distributed_optimizer=False,
        overlap_grad_reduce=False,
        average_in_collective=False,
    )
    group = param_and_grad_buffer.data_parallel_group
    for param in param_and_grad_buffer.params:
        assert param_and_grad_buffer.get_grad_shard_range(param) is None
        assert (
            param_and_grad_buffer.get_grad_shard_range_union(param, param.main_grad, group) is None
        )

    Utils.destroy_model_parallel()


@pytest.mark.parametrize("use_distributed_optimizer", [False, True])
def test_expert_parallel_params_get_separate_buffers(use_distributed_optimizer: bool):
    """Verify that expert-parallel params (allreduce=False) land in separate buffers
    with correctly scoped layouts and independent param_index_maps."""
    Utils.initialize_model_parallel()

    input_dim = 95
    output_dim = 95
    num_dense_layers = 3
    num_expert_layers = 2
    bucket_size = None  # Single bucket per buffer.

    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=True,
        use_distributed_optimizer=use_distributed_optimizer,
        overlap_grad_reduce=True,
        bucket_size=bucket_size,
        average_in_collective=False,
    )
    model = TestModelWithExperts(
        input_dim=input_dim,
        output_dim=output_dim,
        num_dense_layers=num_dense_layers,
        num_expert_layers=num_expert_layers,
        bias=True,
    ).bfloat16()

    full_param_layout = None
    if use_distributed_optimizer:
        all_params = [p for p in model.parameters() if p.requires_grad]
        full_param_layout = DistributedOptimizer.compute_full_param_layout(
            all_params,
            bucket_size,
            parallel_state.get_data_parallel_world_size(
                with_context_parallel=True, partial_data_parallel=True
            ),
            ddp_config,
        )

    ddp_model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1),
        ddp_config=ddp_config,
        module=model,
        full_param_layout=full_param_layout,
    )

    # Should have exactly one dense buffer and one expert buffer.
    assert len(ddp_model.buffers) == 1, f"Expected 1 dense buffer, got {len(ddp_model.buffers)}"
    assert (
        len(ddp_model.expert_parallel_buffers) == 1
    ), f"Expected 1 expert buffer, got {len(ddp_model.expert_parallel_buffers)}"

    dense_buffer = ddp_model.buffers[0]
    expert_buffer = ddp_model.expert_parallel_buffers[0]

    # Collect expected params for each buffer.
    expected_dense_params = set()
    expected_expert_params = set()
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if getattr(param, 'allreduce', True):
            expected_dense_params.add(param)
        else:
            expected_expert_params.add(param)

    # Verify each buffer contains exactly the right params.
    dense_buffer_params = set()
    for bucket in dense_buffer.buckets:
        dense_buffer_params.update(bucket.params)
    assert (
        dense_buffer_params == expected_dense_params
    ), "Dense buffer should contain exactly the dense params"

    expert_buffer_params = set()
    for bucket in expert_buffer.buckets:
        expert_buffer_params.update(bucket.params)
    assert (
        expert_buffer_params == expected_expert_params
    ), "Expert buffer should contain exactly the expert-parallel params"

    # Verify param_index_maps are scoped to their own buffer (no cross-contamination).
    assert set(dense_buffer.param_index_map.keys()) == expected_dense_params
    assert set(expert_buffer.param_index_map.keys()) == expected_expert_params

    # Verify both buffers have indices starting from 0 (independent index spaces).
    dense_starts = [s for s, _, _ in dense_buffer.param_index_map.values()]
    expert_starts = [s for s, _, _ in expert_buffer.param_index_map.values()]
    assert min(dense_starts) == 0, "Dense buffer indices should start at 0"
    assert min(expert_starts) == 0, "Expert buffer indices should start at 0"

    # Verify DP divisibility for distributed optimizer.
    if use_distributed_optimizer:
        dp_world_size = parallel_state.get_data_parallel_world_size()
        for buffer_name, buffer in [("dense", dense_buffer), ("expert", expert_buffer)]:
            assert buffer.numel % dp_world_size == 0, (
                f"{buffer_name} buffer numel ({buffer.numel}) should be "
                f"divisible by dp_world_size ({dp_world_size})"
            )

    Utils.destroy_model_parallel()


def _buffer_for_layout_test(param_dtype, layer_wise, num_optimizer_shards, ddp_config, group):
    params = [torch.nn.Parameter(torch.zeros(4)) for _ in range(2)]
    for param in params:
        param.is_managed_by_layer_wise_optimizer = layer_wise
    return SimpleNamespace(
        params=params,
        param_dtype=param_dtype,
        ddp_config=ddp_config,
        num_optimizer_shards=num_optimizer_shards,
        data_parallel_group=group,
        data_parallel_world_size=group.size(),
        buckets=[
            SimpleNamespace(
                params_list=[param],
                params_with_extra_main_grads=[],
                grad_data=torch.arange(4, dtype=torch.float32),
                gradient_scaling_factor=1.0,
            )
            for param in params
        ],
    )


@pytest.mark.parametrize("compact_first", [True, False])
@pytest.mark.parametrize("sharded_layer_wise", [True, False])
def test_bucket_groups_keep_the_layout_of_their_buffer(
    monkeypatch, compact_first, sharded_layer_wise
):
    """Shared config must not merge compact buffers with padded LayerWise or DistOpt buffers."""
    # Group construction temporarily selects the FP32-accumulating reduce-scatter function.
    monkeypatch.setattr(
        param_and_grad_buffer,
        "dist_reduce_scatter_func",
        param_and_grad_buffer.dist_reduce_scatter_func,
    )
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True, reduce_scatter_with_fp32_accumulation=True
    )
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    compact = _buffer_for_layout_test(torch.uint8, True, None, ddp_config, group)
    sharded = _buffer_for_layout_test(torch.bfloat16, sharded_layer_wise, 1, ddp_config, group)
    buffers = [compact, sharded] if compact_first else [sharded, compact]
    bucket_groups = partition_buckets(buffers, reduce_scatter_with_fp32_accumulation=True)

    assert sum(len(bucket_group.buckets) for bucket_group in bucket_groups) == 4
    for bucket_group in bucket_groups:
        (bucket,) = bucket_group.buckets
        (param,) = bucket.params_list
        assert bucket_group.ddp_config is ddp_config
        if any(param is candidate for candidate in compact.params):
            assert bucket_group.num_optimizer_shards is None
        else:
            assert bucket_group.num_optimizer_shards == 1


@pytest.mark.parametrize(
    ("num_optimizer_shards", "force_all_reduce", "expected_collective"),
    [(None, False, "ar"), (1, False, "rs"), (2, False, "rs"), (2, True, "ar")],
)
def test_bucket_group_grad_collective_follows_layout(
    num_optimizer_shards, force_all_reduce, expected_collective
):
    """Compact layouts all-reduce despite shared DistOpt config; one-shard layouts still use RS."""
    ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
    dp_size = num_optimizer_shards or 2
    group = SimpleNamespace(rank=lambda: 0, size=lambda: dp_size)
    buffer = _buffer_for_layout_test(torch.bfloat16, True, num_optimizer_shards, ddp_config, group)
    bucket_group = partition_buckets([buffer])[0]
    grad_data = bucket_group.buckets[0].grad_data
    with (
        mock.patch.object(torch.cuda, "current_stream"),
        mock.patch.object(torch.distributed, "get_rank", return_value=0),
        mock.patch.object(
            param_and_grad_buffer,
            "_coalescing_manager",
            side_effect=lambda *a, **kw: contextlib.nullcontext(),
        ),
        mock.patch.object(param_and_grad_buffer, "dist_reduce_scatter_func") as reduce_scatter,
        mock.patch.object(torch.distributed, "all_reduce") as all_reduce,
    ):
        bucket_group.start_grad_sync(force_all_reduce=force_all_reduce)

    if expected_collective == "rs":
        reduce_scatter.assert_called_once()
        all_reduce.assert_not_called()
        output, input_tensor = reduce_scatter.call_args.args
        assert input_tensor is grad_data
        assert output.numel() == grad_data.numel() // dp_size
    else:
        all_reduce.assert_called_once()
        reduce_scatter.assert_not_called()
        assert all_reduce.call_args.args[0] is grad_data


@pytest.mark.parametrize(
    ("num_optimizer_shards", "overlap", "reuse", "dispatch"),
    [
        (None, False, False, False),
        (None, True, False, True),
        (None, False, True, True),
        (1, False, False, True),
    ],
)
def test_bucket_group_param_sync_follows_layout(num_optimizer_shards, overlap, reuse, dispatch):
    """Compact temporary gather stays optimizer-owned; overlap/reuse and sharded layouts dispatch."""
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        overlap_grad_reduce=overlap,
        overlap_param_gather=overlap,
        fp8_param_gather=reuse,
        reuse_grad_buf_for_mxfp8_param_ag=reuse,
    )
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    buffer = _buffer_for_layout_test(torch.bfloat16, True, num_optimizer_shards, ddp_config, group)
    bucket_group = partition_buckets([buffer])[0]
    with (
        mock.patch.object(bucket_group, "start_param_sync") as start_sync,
        mock.patch.object(bucket_group, "_post_param_sync") as post_sync,
    ):
        DistributedDataParallel._start_bucket_group_param_sync(
            SimpleNamespace(ddp_config=ddp_config), bucket_group, force_sync=True
        )
    if dispatch:
        start_sync.assert_called_once_with(force_sync=True)
    else:
        start_sync.assert_not_called()
    assert post_sync.call_count == int(dispatch and not overlap)


class TestRegisterUbPoolHook:
    """The buffer hands its pool to each ``needs_nccl_mem`` param it remaps into param_data."""

    def _make_buffer(
        self,
        use_distributed_optimizer=True,
        nccl_ub=False,
        grad_buffer_offload=False,
        reuse_grad_buf=False,
        quantized=(),
        compact_layer_wise=False,
    ):
        params = [torch.nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16)) for _ in range(3)]
        for param in params:
            param.register_ub_pool = mock.MagicMock()
            param.is_managed_by_layer_wise_optimizer = compact_layer_wise
        params[0].needs_nccl_mem = True
        params[1].needs_nccl_mem = True
        params_with_names = [(param, f"p{i}") for i, param in enumerate(params)]
        dp_group = mock.MagicMock()
        dp_group.size.return_value = 1
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=use_distributed_optimizer,
            overlap_grad_reduce=False,
            bucket_size=None,
            average_in_collective=False,
            grad_buffer_offload=grad_buffer_offload,
            fp8_param_gather=reuse_grad_buf,
            reuse_grad_buf_for_mxfp8_param_ag=reuse_grad_buf,
        )
        param_layout = None
        if use_distributed_optimizer and not compact_layer_wise:
            param_layout = DistributedOptimizer._compute_per_buffer_param_layout(
                params, None, 1, ddp_config, list(range(len(params)))
            )
        nccl_pools = iter([object(), object()])
        pgb = "megatron.core.distributed.param_and_grad_buffer"
        with (
            mock.patch("torch.cuda.current_device", return_value="cpu"),
            mock.patch(
                "torch.cuda.use_mem_pool", side_effect=lambda pool: contextlib.nullcontext()
            ),
            mock.patch(f"{pgb}.vmm_symm_allocator.create_symm_mem_pool", return_value=object()),
            mock.patch(f"{pgb}.nccl_allocator.init"),
            mock.patch(
                f"{pgb}.nccl_allocator.create_nccl_mem_pool",
                side_effect=lambda **_: next(nccl_pools),
            ),
            mock.patch(
                f"{pgb}.nccl_allocator.nccl_mem",
                side_effect=lambda *_, **__: contextlib.nullcontext(),
            ),
            mock.patch.object(_ParamAndGradBuffer, "_register_nccl_mem_pool"),
            mock.patch("torch.distributed.barrier"),
            mock.patch("torch.distributed.all_reduce"),
            mock.patch(
                f"{pgb}._param_uses_quantized_storage",
                side_effect=lambda p: any(p is params[i] for i in quantized),
            ),
        ):
            buffer = _ParamAndGradBuffer(
                ddp_config=ddp_config,
                param_dtype=torch.bfloat16,
                grad_dtype=torch.bfloat16,
                params_with_names=params_with_names,
                data_parallel_group=dp_group,
                bucket_size=None,
                param_to_name={param: name for param, name in params_with_names},
                gradient_scaling_factor=1.0,
                param_indices=list(range(len(params))),
                nccl_ub=nccl_ub,
                pg_collection=mock.MagicMock(),
                param_layout=param_layout,
            )
        return buffer, params

    def _assert_hook_calls(self, params, pool):
        for param in params[:2]:
            param.register_ub_pool.assert_called_once_with(pool)
        params[2].register_ub_pool.assert_not_called()

    def test_no_hook_without_distributed_optimizer(self):
        buffer, params = self._make_buffer(use_distributed_optimizer=False)
        assert buffer.nccl_mem_pool is None and buffer.param_nccl_mem_pool is None
        for param in params:
            param.register_ub_pool.assert_not_called()

    def test_compact_layout_keeps_parameter_storage_outside_the_pool(self):
        buffer, params = self._make_buffer(compact_layer_wise=True)
        assert buffer.ddp_config.use_distributed_optimizer
        assert buffer.param_data is None and buffer.param_nccl_mem_pool is None
        for param in params:
            param.register_ub_pool.assert_not_called()

    def test_nccl_ub_shared_pool(self):
        buffer, params = self._make_buffer(nccl_ub=True)
        self._assert_hook_calls(params, buffer.nccl_mem_pool)

    def test_nccl_ub_offload_hands_persistent_param_pool(self):
        buffer, params = self._make_buffer(nccl_ub=True, grad_buffer_offload=True)
        assert buffer.param_nccl_mem_pool is not buffer.nccl_mem_pool
        self._assert_hook_calls(params, buffer.param_nccl_mem_pool)

    def test_no_hook_for_params_left_in_their_own_storage(self):
        # With grad-buffer reuse, DDP does not remap quantized params, so it has no pool to hand.
        buffer, params = self._make_buffer(reuse_grad_buf=True, quantized=(0,))
        params[0].register_ub_pool.assert_not_called()
        params[1].register_ub_pool.assert_called_once_with(buffer.param_nccl_mem_pool)


def _in_pool(tensor, pool):
    return any(
        seg["address"] <= tensor.data_ptr() < seg["address"] + seg["total_size"]
        for seg in pool.snapshot()
    )


@pytest.mark.parametrize("grad_buffer_offload", [False, True])
def test_ub_pool_hook_reaches_dense_and_expert_buffers(grad_buffer_offload):
    """Each buffer, dense and expert, backs only its param_data with its own pool and hands it
    to its stamped params; a frozen param, which DDP leaves out, gets none. Grads stay outside
    the pool, so gradient offload works without --use-nccl-ub."""
    Utils.initialize_model_parallel()
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        overlap_grad_reduce=True,
        bucket_size=None,
        average_in_collective=False,
        grad_buffer_offload=grad_buffer_offload,
    )
    model = TestModelWithExperts(
        input_dim=16, output_dim=16, num_dense_layers=2, num_expert_layers=2, bias=True
    ).bfloat16()
    for layer in (*model.dense_layers, *model.expert_layers):
        layer.weight.needs_nccl_mem = True
        layer.weight.register_ub_pool = mock.MagicMock()
    frozen = model.dense_layers[0].weight
    frozen.requires_grad_(False)
    full_param_layout = DistributedOptimizer.compute_full_param_layout(
        [p for p in model.parameters() if p.requires_grad],
        None,
        parallel_state.get_data_parallel_world_size(
            with_context_parallel=True, partial_data_parallel=True
        ),
        ddp_config,
    )
    with mock.patch(
        "megatron.core.distributed.param_and_grad_buffer.vmm_symm_allocator.create_symm_mem_pool",
        side_effect=torch.cuda.MemPool,
    ):
        ddp_model = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1),
            ddp_config=ddp_config,
            module=model,
            full_param_layout=full_param_layout,
        )

    (dense_buffer,) = ddp_model.buffers
    (expert_buffer,) = ddp_model.expert_parallel_buffers
    assert dense_buffer.param_nccl_mem_pool is not expert_buffer.param_nccl_mem_pool
    for buffer in (dense_buffer, expert_buffer):
        assert buffer.nccl_mem_pool is None
        assert _in_pool(buffer.param_data, buffer.param_nccl_mem_pool)
        assert not _in_pool(buffer.grad_data, buffer.param_nccl_mem_pool)
    frozen.register_ub_pool.assert_not_called()
    for layer in model.dense_layers[1:]:
        layer.weight.register_ub_pool.assert_called_once_with(dense_buffer.param_nccl_mem_pool)
    for layer in model.expert_layers:
        layer.weight.register_ub_pool.assert_called_once_with(expert_buffer.param_nccl_mem_pool)

    if grad_buffer_offload:
        ddp_model.offload_grad_buffers()
        assert dense_buffer.grad_data.untyped_storage().size() == 0
        ddp_model.restore_grad_buffers()
        assert dense_buffer.grad_data.untyped_storage().size() > 0
        assert _in_pool(dense_buffer.param_data, dense_buffer.param_nccl_mem_pool)

    Utils.destroy_model_parallel()


def _nvfp4_and_mxfp8_supported():
    try:
        from transformer_engine.pytorch.fp8 import check_mxfp8_support, check_nvfp4_support

        return check_nvfp4_support()[0] and check_mxfp8_support()[0]
    except Exception:
        return False


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _nvfp4_and_mxfp8_supported(), reason="Requires NVFP4 and MXFP8 support")
@pytest.mark.parametrize("reuse_grad_buf_for_mxfp8_param_ag", [True, False])
def test_fp4_model_mxfp8_and_nvfp4_params_get_separate_buffers(
    reuse_grad_buf_for_mxfp8_param_ag: bool,
):
    """An FP4 model with MXFP8 non-expert params (quant_recipe fp8_param) and experts on the dense
    data-parallel group (EP=1): NVFP4 and MXFP8 params are both stored as uint8, but need separate
    buffers. The MXFP8 params also require reuse_grad_buf_for_mxfp8_param_ag."""
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import MXFP8BlockScaling, NVFP4BlockScaling
    from transformer_engine.pytorch.fp8 import fp8_model_init

    from megatron.core.distributed.param_and_grad_buffer import group_params_for_buffers
    from megatron.core.fp4_utils import is_nvfp4tensor
    from megatron.core.fp8_utils import is_mxfp8tensor

    Utils.initialize_model_parallel()

    hidden = 256
    model = torch.nn.Module()
    # Experts with EP=1 keep allreduce=True, so they share the dense data-parallel group.
    with fp8_model_init(enabled=True, recipe=NVFP4BlockScaling()):
        model.expert_fc = te.Linear(hidden, hidden, bias=False, params_dtype=torch.bfloat16)
    with fp8_model_init(enabled=True, recipe=MXFP8BlockScaling()):
        model.linear_qkv = te.Linear(hidden, hidden, bias=False, params_dtype=torch.bfloat16)
    model.norm = torch.nn.LayerNorm(hidden, device="cuda", dtype=torch.bfloat16)
    nvfp4_params = {model.expert_fc.weight}
    mxfp8_params = {model.linear_qkv.weight}
    bf16_params = set(model.norm.parameters())
    assert all(is_nvfp4tensor(p) for p in nvfp4_params)
    assert all(is_mxfp8tensor(p) for p in mxfp8_params)

    all_params = [p for p in model.parameters() if p.requires_grad]
    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=True,
        use_distributed_optimizer=True,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        fp4_param_gather=True,
        reuse_grad_buf_for_mxfp8_param_ag=reuse_grad_buf_for_mxfp8_param_ag,
        bucket_size=None,
    )
    full_param_layout = DistributedOptimizer.compute_full_param_layout(
        all_params,
        None,
        parallel_state.get_data_parallel_world_size(
            with_context_parallel=True, partial_data_parallel=True
        ),
        ddp_config,
    )

    def make_ddp():
        return DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1),
            ddp_config=ddp_config,
            module=model,
            full_param_layout=full_param_layout,
        )

    if not reuse_grad_buf_for_mxfp8_param_ag:
        # Without it the optimizer would re-quantize only the NVFP4 params.
        with pytest.raises(ValueError, match="require reuse_grad_buf_for_mxfp8_param_ag"):
            make_ddp()
        Utils.destroy_model_parallel()
        return

    ddp_model = make_ddp()

    buffer_groups = group_params_for_buffers(all_params, grad_reduce_in_fp32=True)
    uint8_keys = [key for key in buffer_groups if key.param_dtype == torch.uint8]
    assert len(uint8_keys) == 2
    assert {key.is_nvfp4 for key in uint8_keys} == {True, False}
    for key in uint8_keys:
        assert set(buffer_groups[key][0]) == (nvfp4_params if key.is_nvfp4 else mxfp8_params)

    assert not ddp_model.expert_parallel_buffers
    buffers_by_params = {frozenset(buffer.params): buffer for buffer in ddp_model.buffers}
    assert set(buffers_by_params) == {
        frozenset(nvfp4_params),
        frozenset(mxfp8_params),
        frozenset(bf16_params),
    }
    nvfp4_buffer = buffers_by_params[frozenset(nvfp4_params)]
    mxfp8_buffer = buffers_by_params[frozenset(mxfp8_params)]
    bf16_buffer = buffers_by_params[frozenset(bf16_params)]
    assert nvfp4_buffer.param_dtype == mxfp8_buffer.param_dtype == torch.uint8
    assert nvfp4_buffer.has_nvfp4_params and not nvfp4_buffer.uses_mxfp8_grad_buf_ag
    assert not mxfp8_buffer.has_nvfp4_params and mxfp8_buffer.uses_mxfp8_grad_buf_ag
    assert not bf16_buffer.uses_mxfp8_grad_buf_ag

    # Every bucket lands in exactly one bucket group, and the param all-gather chain covers all.
    grouped_buckets = [bucket for group in ddp_model.bucket_groups for bucket in group.buckets]
    all_buckets = [bucket for buffer in ddp_model.buffers for bucket in buffer.buckets]
    assert len(grouped_buckets) == len(all_buckets)
    assert set(map(id, grouped_buckets)) == set(map(id, all_buckets))

    Utils.destroy_model_parallel()


def _fp4_model_ddp_config(**overrides):
    kwargs = dict(
        grad_reduce_in_fp32=True,
        use_distributed_optimizer=True,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        fp4_param_gather=True,
        reuse_grad_buf_for_mxfp8_param_ag=True,
        bucket_size=None,
    )
    kwargs.update(overrides)
    return DistributedDataParallelConfig(**kwargs)


def _make_fp4_model_ddp(model, ddp_config):
    all_params = [p for p in model.parameters() if p.requires_grad]
    full_param_layout = DistributedOptimizer.compute_full_param_layout(
        all_params,
        None,
        parallel_state.get_data_parallel_world_size(
            with_context_parallel=True, partial_data_parallel=True
        ),
        ddp_config,
    )
    return DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1),
        ddp_config=ddp_config,
        module=model,
        full_param_layout=full_param_layout,
    )


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _nvfp4_and_mxfp8_supported(), reason="Requires NVFP4 and MXFP8 support")
def test_fp4_model_fp8_buckets_follow_layer_order():
    """At EP=1 the NVFP4 expert and MXFP8 attention buckets are merged in layer order (last layer
    first, as within one buffer), so the forward param all-gather prefetch alternates between
    them the way forward does."""
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import MXFP8BlockScaling, NVFP4BlockScaling
    from transformer_engine.pytorch.fp8 import fp8_model_init

    Utils.initialize_model_parallel()
    hidden = 256
    model = torch.nn.Module()
    for layer in range(2):
        with fp8_model_init(enabled=True, recipe=MXFP8BlockScaling()):
            model.add_module(
                f"qkv{layer}", te.Linear(hidden, hidden, bias=False, params_dtype=torch.bfloat16)
            )
        with fp8_model_init(enabled=True, recipe=NVFP4BlockScaling()):
            model.add_module(
                f"expert{layer}", te.Linear(hidden, hidden, bias=False, params_dtype=torch.bfloat16)
            )
    model.norm = torch.nn.LayerNorm(hidden, device="cuda", dtype=torch.bfloat16)

    # A small bucket size splits the weights over several buckets.
    ddp_model = _make_fp4_model_ddp(model, _fp4_model_ddp_config(bucket_size=1000))
    names = ("qkv0", "expert0", "qkv1", "expert1")  # registration (= layer) order
    fp8_weights = {id(getattr(model, name).weight): name for name in names}
    groups = []
    for group in ddp_model.bucket_groups:
        group_names = {
            fp8_weights[id(p)] for b in group.buckets for p in b.params if id(p) in fp8_weights
        }
        if group_names:
            groups.append(group_names)
    assert set().union(*groups) == set(names)
    # Each bucket group holds one fp8 bucket; they run from the last layer to the first across
    # both buffers. The MXFP8 buffer comes first among the buffers, so without the merge
    # qkv1 would lead.
    last_index = [max(names.index(n) for n in group_names) for group_names in groups]
    assert last_index == sorted(last_index, reverse=True)
    assert "expert1" in groups[0]
    Utils.destroy_model_parallel()


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _nvfp4_and_mxfp8_supported(), reason="Requires NVFP4 and MXFP8 support")
def test_fp4_param_gather_rejects_other_quantized_params():
    """With fp4_param_gather only NVFP4 and MXFP8 params can be refreshed from the main params;
    a tensorwise FP8 param (e.g. from an earlier quant_recipe matcher) is rejected up front."""
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import DelayedScaling, NVFP4BlockScaling
    from transformer_engine.pytorch.fp8 import fp8_model_init

    Utils.initialize_model_parallel()
    hidden = 256
    model = torch.nn.Module()
    with fp8_model_init(enabled=True, recipe=NVFP4BlockScaling()):
        model.expert_fc = te.Linear(hidden, hidden, bias=False, params_dtype=torch.bfloat16)
    with fp8_model_init(enabled=True, recipe=DelayedScaling()):
        model.tensorwise_fc = te.Linear(hidden, hidden, bias=False, params_dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="quantized params must be NVFP4 or MXFP8"):
        _make_fp4_model_ddp(model, _fp4_model_ddp_config())
    Utils.destroy_model_parallel()


class _RunnableMLP(torch.nn.Module):
    """Minimal multi-layer module with a real forward() for DDP backward/sync tests."""

    def __init__(self, dim: int = 32, num_layers: int = 4):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [torch.nn.Linear(dim, dim, bias=True) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def test_overlap_grad_scaling_config_validation():
    """overlap_grad_scaling defaults to False, is kw_only, and requires overlap_grad_reduce."""
    default_cfg = DistributedDataParallelConfig()
    default_cfg.finalize()
    assert default_cfg.overlap_grad_scaling is False

    # Existing positional callers must keep their exact field mapping.
    pos_cfg = DistributedDataParallelConfig(False, True, False, False, False, True)
    assert pos_cfg.grad_reduce_in_fp32 is False
    assert pos_cfg.overlap_grad_reduce is True
    assert pos_cfg.overlap_param_gather is False
    assert pos_cfg.align_param_gather is False
    assert pos_cfg.gtp_remat_reduce_scatter_with_fp32_accumulation is False
    assert pos_cfg.use_distributed_optimizer is True
    assert pos_cfg.overlap_grad_scaling is False

    with pytest.raises(ValueError, match="overlap_grad_scaling requires overlap_grad_reduce"):
        DistributedDataParallelConfig(
            overlap_grad_reduce=False, overlap_grad_scaling=True
        ).finalize()

    valid_cfg = DistributedDataParallelConfig(overlap_grad_reduce=True, overlap_grad_scaling=True)
    valid_cfg.finalize()
    assert valid_cfg.overlap_grad_scaling is True


def test_overlap_grad_scaling_bitwise_and_stream_ordering():
    """overlap_grad_scaling runs grad prescaling on communication_stream and matches bitwise."""
    Utils.initialize_model_parallel()
    try:
        common_kwargs = dict(
            use_distributed_optimizer=True,
            overlap_grad_reduce=True,
            bucket_size=1500,
            average_in_collective=False,
        )
        ref_cfg = DistributedDataParallelConfig(**common_kwargs, overlap_grad_scaling=False)
        opt_cfg = DistributedDataParallelConfig(**common_kwargs, overlap_grad_scaling=True)

        torch.manual_seed(42)
        ref_model = _RunnableMLP(dim=32, num_layers=4).cuda().bfloat16()
        torch.manual_seed(42)
        opt_model = _RunnableMLP(dim=32, num_layers=4).cuda().bfloat16()

        ref_ddp = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1),
            ddp_config=ref_cfg,
            module=ref_model,
        )
        opt_ddp = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1),
            ddp_config=opt_cfg,
            module=opt_model,
        )

        # Force non-unit scaling so prescaling actually executes even at DP=1.
        for buf in ref_ddp.buffers + opt_ddp.buffers:
            for bucket in buf.buckets:
                bucket.gradient_scaling_factor = 0.125

        assert len(opt_ddp.bucket_groups) >= 2
        assert all(bg.communication_stream is None for bg in ref_ddp.bucket_groups)
        assert all(bg.communication_stream is not None for bg in opt_ddp.bucket_groups)

        x = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16)
        ref_ddp.zero_grad_buffer()
        ref_ddp(x).sum().backward()
        ref_ddp.finish_grad_sync()

        opt_ddp.zero_grad_buffer()
        opt_ddp(x).sum().backward()
        opt_ddp.finish_grad_sync()

        for ref_buf, opt_buf in zip(ref_ddp.buffers, opt_ddp.buffers):
            assert torch.equal(ref_buf.grad_data, opt_buf.grad_data)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("scaling_factor", [0.125, 1.0])
def test_overlap_grad_scaling_executes_on_comm_stream_with_mock(scaling_factor):
    """Verify scaling runs on communication_stream only when scaling_factor != 1.0."""
    from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup

    events = []
    compute_stream = mock.MagicMock(name="compute_stream")
    comm_stream = mock.MagicMock(name="comm_stream")
    comm_stream.wait_stream.side_effect = lambda s: events.append(("comm_wait", s))
    compute_stream.wait_stream.side_effect = lambda s: events.append(("compute_wait", s))

    class _StreamCtx:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            events.append(("enter_stream", self.stream))

        def __exit__(self, *args):
            events.append(("exit_stream", self.stream))

    class _FakeGrad:
        def __init__(self, value):
            self.value = value

        def record_stream(self, stream):
            events.append(("record_stream", stream))

        def __imul__(self, factor):
            events.append(("scale", factor))
            self.value *= factor
            return self

    bucket = mock.MagicMock()
    bucket.params_list = []
    bucket.params_with_extra_main_grads = []
    bucket.gradient_scaling_factor = scaling_factor
    bucket.grad_data = _FakeGrad(8.0)

    group = object.__new__(_ParamAndGradBucketGroup)
    group.buckets = [bucket]
    group.ddp_config = DistributedDataParallelConfig(
        overlap_grad_reduce=True,
        overlap_grad_scaling=True,
        use_distributed_optimizer=False,
        average_in_collective=False,
    )
    group.num_optimizer_shards = None
    group.communication_stream = comm_stream
    group.is_first_batch = False
    group.previous_grad_reduce_bucket_group = None
    group.grad_reduce_handle = None
    group.grad_reduce_finished = False
    group.param_gather_dispatched = False
    group.data_parallel_group = mock.MagicMock()
    group.intra_distributed_optimizer_instance_group = None

    fake_cm = mock.MagicMock()
    fake_cm.__enter__.return_value = fake_cm
    fake_cm.__exit__.return_value = None
    fake_cm.wait.side_effect = lambda: events.append(("handle_wait",))

    with (
        mock.patch("torch.cuda.current_stream", return_value=compute_stream),
        mock.patch("torch.cuda.stream", side_effect=_StreamCtx),
        mock.patch("torch.distributed.get_rank", return_value=0),
        mock.patch(
            "megatron.core.distributed.param_and_grad_buffer._coalescing_manager",
            return_value=fake_cm,
        ),
        mock.patch(
            "torch.distributed.all_reduce",
            side_effect=lambda *args, **kwargs: events.append(("all_reduce",)),
        ),
    ):
        group.start_grad_sync()
        group.finish_grad_sync()

    if scaling_factor != 1.0:
        assert bucket.grad_data.value == 8.0 * scaling_factor
        assert events == [
            ("comm_wait", compute_stream),
            ("enter_stream", comm_stream),
            ("record_stream", comm_stream),
            ("scale", scaling_factor),
            ("exit_stream", comm_stream),
            ("enter_stream", comm_stream),
            ("all_reduce",),
            ("exit_stream", comm_stream),
            ("handle_wait",),
            ("compute_wait", comm_stream),
        ]
    else:
        assert bucket.grad_data.value == 8.0
        assert events == [("all_reduce",), ("handle_wait",)]


@pytest.mark.parametrize("overlap_grad_scaling", [False, True])
def test_multi_distopt_instance_waits_after_compute_stream_scaling(overlap_grad_scaling):
    """With num_distributed_optimizer_instances > 1, comm_stream must wait after compute-stream
    scaling when overlap_grad_scaling=False, and wait before comm-stream scaling when True."""
    from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup

    events = []
    compute_stream = mock.MagicMock(name="compute_stream")
    comm_stream = mock.MagicMock(name="comm_stream")
    comm_stream.wait_stream.side_effect = lambda s: events.append(("comm_wait", s))
    compute_stream.wait_stream.side_effect = lambda s: events.append(("compute_wait", s))

    class _StreamCtx:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            events.append(("enter_stream", self.stream))

        def __exit__(self, *args):
            events.append(("exit_stream", self.stream))

    class _FakeGrad:
        def __init__(self, value):
            self.value = value

        def record_stream(self, stream):
            events.append(("record_stream", stream))

        def __imul__(self, factor):
            events.append(("scale", factor))
            self.value *= factor
            return self

    bucket = mock.MagicMock()
    bucket.params_list = []
    bucket.params_with_extra_main_grads = []
    bucket.gradient_scaling_factor = 0.125
    bucket.grad_data = _FakeGrad(8.0)

    group = object.__new__(_ParamAndGradBucketGroup)
    group.buckets = [bucket]
    group.ddp_config = DistributedDataParallelConfig(
        overlap_grad_reduce=True,
        overlap_grad_scaling=overlap_grad_scaling,
        use_distributed_optimizer=True,
        num_distributed_optimizer_instances=2,
        average_in_collective=False,
    )
    group.num_optimizer_shards = 2
    group.communication_stream = comm_stream
    group.is_first_batch = False
    group.previous_grad_reduce_bucket_group = None
    group.grad_reduce_handle = None
    group.grad_reduce_finished = False
    group.param_gather_dispatched = False
    group.data_parallel_group = mock.MagicMock()
    group.intra_distributed_optimizer_instance_group = mock.MagicMock()
    group.intra_distributed_optimizer_instance_rank = 0
    group.intra_distributed_optimizer_instance_size = 2
    group.inter_distributed_optimizer_instance_group = mock.MagicMock()
    group._local_shard_view = mock.MagicMock(return_value="local_shard")
    group.cached_grad_buffer_shard_list = ["local_shard"]

    fake_cm = mock.MagicMock()
    fake_cm.__enter__.return_value = fake_cm
    fake_cm.__exit__.return_value = None
    fake_cm.wait.side_effect = lambda: events.append(("handle_wait",))

    with (
        mock.patch("torch.cuda.current_stream", return_value=compute_stream),
        mock.patch("torch.cuda.stream", side_effect=_StreamCtx),
        mock.patch("torch.distributed.get_rank", return_value=0),
        mock.patch(
            "megatron.core.distributed.param_and_grad_buffer._coalescing_manager",
            return_value=fake_cm,
        ),
        mock.patch(
            "megatron.core.distributed.param_and_grad_buffer.dist_reduce_scatter_func",
            side_effect=lambda *args, **kwargs: events.append(("reduce_scatter",)),
        ),
        mock.patch(
            "torch.distributed.all_reduce",
            side_effect=lambda *args, **kwargs: events.append(("all_reduce",)),
        ),
    ):
        group.start_grad_sync()
        group.finish_grad_sync()

    assert bucket.grad_data.value == 1.0
    scale_idx = events.index(("scale", 0.125))
    wait_idx = events.index(("comm_wait", compute_stream))
    rs_idx = events.index(("reduce_scatter",))
    if overlap_grad_scaling:
        assert wait_idx < scale_idx < rs_idx
        assert ("record_stream", comm_stream) in events
    else:
        assert scale_idx < wait_idx < rs_idx
        assert ("record_stream", comm_stream) not in events
