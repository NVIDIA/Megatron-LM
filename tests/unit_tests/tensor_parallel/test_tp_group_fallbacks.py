# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tensor-parallel helpers warn when they fall back to the global tensor-parallel group."""

import contextlib
import warnings

import pytest
import torch

from megatron.core import parallel_state, process_groups_config
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.ops.loss import cross_entropy
from megatron.core.process_groups_config import ProcessGroupCollection, ProcessGroupFallbackWarning
from megatron.core.tensor_parallel.layers import RowParallelLinear, _initialize_affine_weight_cpu
from megatron.core.tensor_parallel.random import checkpoint, model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils, new_group_with_same_ranks

# The accessors behind the fallbacks of get_tensor_model_parallel_group_if_none and
# vocab_parallel_cross_entropy.
_GLOBAL_TP_ACCESSORS = (
    "get_tensor_model_parallel_group",
    "get_tensor_model_parallel_rank",
    "get_tensor_model_parallel_world_size",
    "get_expert_tensor_parallel_group",
)


@pytest.fixture(autouse=True)
def fresh_warning_registry(monkeypatch):
    """Each test observes the first fallback warning of every owner."""
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())


def _forbid_global_tp_group(monkeypatch):
    """Make every read of the global tensor-parallel groups raise."""

    def forbid(*args, **kwargs):
        raise AssertionError("read the global tensor-parallel group")

    for name in _GLOBAL_TP_ACCESSORS:
        monkeypatch.setattr(parallel_state, name, forbid)
    monkeypatch.setattr(cross_entropy, "get_tensor_model_parallel_group", forbid)


def _destroy_group(group):
    """Destroy a group that a test created, once every rank has finished its collectives."""
    torch.cuda.synchronize()
    torch.distributed.barrier()
    torch.distributed.destroy_process_group(group)


@contextlib.contextmanager
def _distinct_tp_group():
    """A communicator with this rank's global TP ranks that is not the global TP group.

    It is destroyed when the block ends.
    """
    tp_group = parallel_state.get_tensor_model_parallel_group()
    group = new_group_with_same_ranks(tp_group)
    try:
        assert group is not tp_group
        assert torch.distributed.get_process_group_ranks(
            group
        ) == torch.distributed.get_process_group_ranks(tp_group)
        yield group
    finally:
        _destroy_group(group)


def _config(**kwargs):
    return TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        use_cpu_initialization=True,
        tensor_model_parallel_size=2,
        **kwargs,
    )


def test_initialize_affine_weight_cpu_takes_the_tp_rank_from_its_caller():
    master_weight = torch.arange(64, dtype=torch.float32).view(8, 8)

    def init_method(weight):
        weight.copy_(master_weight)

    with pytest.raises(TypeError, match="rank"):
        _initialize_affine_weight_cpu(torch.empty(4, 8), 8, 8, 4, 0, init_method)

    for rank in range(2):
        weight = torch.empty(4, 8)
        _initialize_affine_weight_cpu(
            weight,
            8,
            8,
            4,
            0,
            init_method,
            rank=rank,
            world_size=2,
            skip_set_tensor_parallel_attributes=True,
        )
        assert torch.equal(weight, master_weight[4 * rank : 4 * (rank + 1)])


@pytest.mark.skipif(Utils.world_size < 2, reason="needs at least 2 ranks for TP=2")
class TestTensorParallelCallersPassTheirGroup:
    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_row_parallel_linear_forward_uses_its_group(self, monkeypatch):
        Utils.initialize_model_parallel(tensor_model_parallel_size=2)
        with _distinct_tp_group() as group:
            layer = RowParallelLinear(
                8,
                4,
                config=_config(),
                init_method=torch.nn.init.normal_,
                bias=True,
                input_is_parallel=True,
                skip_bias_add=False,
                tp_group=group,
            ).cuda()
            inputs = torch.randn(3, 2, 4, device="cuda", requires_grad=True)

            _forbid_global_tp_group(monkeypatch)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ProcessGroupFallbackWarning)
                output, _ = layer(inputs)
                output.sum().backward()
        assert inputs.grad is not None

    def test_checkpoint_splits_the_saved_input_over_the_given_group(self, monkeypatch):
        # The global TP group has one rank; tp_group spans the world, so a global read would
        # keep the whole input instead of 1 / world_size of it.
        Utils.initialize_model_parallel(tensor_model_parallel_size=1)
        group = torch.distributed.new_group(ranks=list(range(Utils.world_size)))

        def forward(first, second):
            return first + second

        first = torch.ones((4, 4), device="cuda", requires_grad=True)
        second = torch.full((4, 4), 2.0, device="cuda")

        _forbid_global_tp_group(monkeypatch)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ProcessGroupFallbackWarning)
                output = checkpoint(forward, True, first, second, tp_group=group)
                assert first.data.shape == (16 // Utils.world_size,)
                output.sum().backward()
        finally:
            _destroy_group(group)
        assert torch.equal(output, torch.full((4, 4), 3.0, device="cuda"))
        assert torch.equal(first.grad, torch.ones((4, 4), device="cuda"))

    @pytest.mark.parametrize(
        "layer_spec",
        [get_gpt_layer_local_spec, get_gpt_layer_with_transformer_engine_spec],
        ids=["local", "transformer_engine"],
    )
    def test_full_recompute_with_distributed_activations_uses_the_block_group(
        self, monkeypatch, layer_spec
    ):
        Utils.initialize_model_parallel(tensor_model_parallel_size=2)
        model_parallel_cuda_manual_seed(123)
        config = _config(
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
            distribute_saved_activations=True,
        )
        block = TransformerBlock(
            config, layer_spec(), pg_collection=ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        hidden_states = torch.randn(32, 2, config.hidden_size, device="cuda", requires_grad=True)
        attention_mask = torch.ones((1, 1, 32, 32), dtype=bool, device="cuda")

        _forbid_global_tp_group(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ProcessGroupFallbackWarning)
            output = block(hidden_states=hidden_states, attention_mask=attention_mask)
            output.sum().backward()
        assert hidden_states.grad is not None
