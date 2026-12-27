# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared-outer adapters preserve mixed expert layouts and synchronized updates."""

import math

import pytest
import torch
from torch.nn import functional as F

from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing.mapping import ShardedTensorFactory
from megatron.core.optimizer import OptimizerConfig
from megatron.core.optimizer.optimizer import FP32Optimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.peft import utils as peft_utils
from megatron.core.transformer.peft.adapters import ParallelLinearAdapter
from megatron.core.transformer.peft.shared_outer import SharedOuterGroupedExpertAdapter
from megatron.core.transformer.peft.utils import enable_expert_parallel_grad_sync_in_finalize
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.utils.common_utils import calc_params_l2_norm
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("tp_size", [1, 2])
def test_ep_shared_adapters_count_once_in_gradient_and_parameter_norms(run_config, tp_size):
    if Utils.world_size < 2:
        pytest.skip("Requires two expert-parallel ranks")
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp_size,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=1,
    )
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        model_parallel_cuda_manual_seed(123)
        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            num_moe_experts=4,
            tensor_model_parallel_size=tp_size,
            expert_model_parallel_size=2,
            expert_tensor_parallel_size=1,
            use_cpu_initialization=True,
        )
        adapter = ParallelLinearAdapter(
            8,
            16,
            4,
            base_linear_name="mlp.experts.linear_fc1",
            is_expert=True,
            model_parallel_config=cfg,
            pg_collection=groups,
        ).cuda()
        parameters = list(adapter.parameters())
        with torch.no_grad():
            for parameter in parameters:
                parameter.fill_(1)
                # Finalization has already summed the logical gradient across EP.
                parameter.grad = torch.ones_like(parameter)
        optimizer = FP32Optimizer(
            torch.optim.SGD(parameters, lr=0.1), OptimizerConfig(), init_state_fn=None
        )
        optimizer.tp_group, optimizer.expert_tp_group = groups.tp, groups.expt_tp
        optimizer.grad_stats_parallel_group = groups.tp_ep_pp
        expected = math.sqrt(sum(parameter.numel() for parameter in parameters))
        assert float(optimizer.get_grad_norm()) == pytest.approx(expected)
        assert calc_params_l2_norm(adapter, pg_collection=groups) == pytest.approx(expected)
    finally:
        Utils.destroy_model_parallel()


def test_shared_expert_gradients_and_checkpoint_with_empty_rank(tmp_path_dist_ckpt, monkeypatch):
    if Utils.world_size < 2:
        pytest.skip("Requires two expert-parallel ranks")
    Utils.initialize_model_parallel(expert_model_parallel_size=2, expert_tensor_parallel_size=1)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            num_moe_experts=4,
            expert_model_parallel_size=2,
            expert_tensor_parallel_size=1,
            gated_linear_unit=True,
            gradient_accumulation_fusion=False,
        )
        adapter = ParallelLinearAdapter(
            8,
            16,
            4,
            alpha=8,
            base_linear_name="mlp.experts.linear_fc1",
            is_expert=True,
            activation="identity",
            row_init_method="normal",
            model_parallel_config=config,
            pg_collection=groups,
        ).cuda()
        assert enable_expert_parallel_grad_sync_in_finalize(adapter) == 2
        x = torch.randn(0 if groups.ep.rank() == 0 else 5, 8, device="cuda", requires_grad=True)
        ref_x = x.detach().clone().requires_grad_()
        a = adapter.linear_in.weight.detach().clone().requires_grad_()
        b = adapter.linear_out.weight.detach().clone().requires_grad_()
        expected = F.linear(F.linear(ref_x, a), b) * 2
        actual = adapter(x)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        # No DDP wrapper here; exercise the production extra EP reduction separately.
        monkeypatch.setattr(peft_utils, "finalize_model_grads", lambda *args, **kwargs: None)
        peft_utils.finalize_model_grads_with_expert_adapter_sync(
            [adapter], pg_collection=ProcessGroupCollection(), ep_group=groups.ep
        )
        torch.distributed.all_reduce(a.grad, group=groups.ep)
        torch.distributed.all_reduce(b.grad, group=groups.ep)
        torch.testing.assert_close(x.grad, ref_x.grad)
        torch.testing.assert_close(adapter.linear_in.weight.grad, a.grad)
        torch.testing.assert_close(adapter.linear_out.weight.grad, b.grad)
        torch.optim.SGD(adapter.parameters(), lr=0.01).step()

        metadata = {"dp_cp_group": groups.expt_dp}
        state = adapter.sharded_state_dict(metadata=metadata)
        for name in ("linear_in.weight", "linear_out.weight"):
            assert isinstance(state[name], ShardedTensorFactory)
            assert all(shard.global_shape[0] == 4 for shard in state[name].build())
        saved = {name: p.detach().clone() for name, p in adapter.named_parameters()}
        expected_after_step = adapter(x).detach()
        dist_checkpointing.save(state, str(tmp_path_dist_ckpt))
        with torch.no_grad():
            for parameter in adapter.parameters():
                parameter.zero_()
        loaded = dist_checkpointing.load(
            adapter.sharded_state_dict(metadata=metadata), str(tmp_path_dist_ckpt)
        )
        adapter.load_state_dict(loaded)
        for name, parameter in adapter.named_parameters():
            torch.testing.assert_close(parameter, saved[name], rtol=0, atol=0)
        torch.testing.assert_close(adapter(x), expected_after_step, rtol=0, atol=0)
    finally:
        torch.set_float32_matmul_precision(precision)
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("input_is_parallel", [False, True])
@pytest.mark.parametrize("empty_rank", [False, True])
def test_shared_outer_gradients_and_checkpoint(
    input_is_parallel, empty_rank, tmp_path_dist_ckpt, monkeypatch
):
    if Utils.world_size < 2:
        pytest.skip("Requires two ranks for expert-parallel synchronization")
    Utils.initialize_model_parallel(expert_model_parallel_size=2, expert_tensor_parallel_size=1)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        model_parallel_cuda_manual_seed(123)
        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            num_moe_experts=4,
            expert_model_parallel_size=2,
            expert_tensor_parallel_size=1,
            params_dtype=torch.bfloat16,
            bf16=True,
            gated_linear_unit=True,
            gradient_accumulation_fusion=False,
        )
        adapter = SharedOuterGroupedExpertAdapter(
            32,
            64,
            16,
            num_local_experts=2,
            base_linear_name=(
                "mlp.experts.linear_fc2" if input_is_parallel else "mlp.experts.linear_fc1"
            ),
            input_is_parallel=input_is_parallel,
            model_parallel_config=cfg,
            activation="identity",
            alpha=32,
            row_init_method="xavier",
            params_device=torch.device("cuda"),
            params_dtype=torch.bfloat16,
            pg_collection=groups,
        ).cuda()
        shared = adapter.linear_out.weight if input_is_parallel else adapter.linear_in.weight
        gathered = [torch.empty_like(shared) for _ in range(2)]
        torch.distributed.all_gather(gathered, shared.detach(), group=groups.ep)
        assert torch.equal(gathered[0], gathered[1])
        # Exercise the training finalization path, not the eager gradient-hook fallback.
        assert enable_expert_parallel_grad_sync_in_finalize(adapter) == 1
        splits = [0, 0] if empty_rank and groups.ep.rank() == 0 else [8, 24]
        x = torch.randn(sum(splits), 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        a = adapter.linear_in.weight.detach().clone().requires_grad_()
        b = adapter.linear_out.weight.detach().clone().requires_grad_()
        ref_x = x.detach().clone().requires_grad_()
        refs = []
        for index, chunk in enumerate(ref_x.split(splits)):
            a_i = a[index] if input_is_parallel else a
            b_i = b if input_is_parallel else b[index]
            refs.append(F.linear(F.linear(chunk, a_i) * 2, b_i))
        expected = torch.cat(refs)
        actual = adapter(x, splits)
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        # This bare-module test has no DDP gradient reduction. Exercise the extra
        # EP reduction with the schedule's reduced collection (which has no EP group).
        monkeypatch.setattr(peft_utils, "finalize_model_grads", lambda *args, **kwargs: None)
        peft_utils.finalize_model_grads_with_expert_adapter_sync(
            [adapter], pg_collection=ProcessGroupCollection(), ep_group=groups.ep
        )
        ref_shared = b if input_is_parallel else a
        torch.distributed.all_reduce(ref_shared.grad, group=groups.ep)
        for actual_grad, expected_grad in (
            (x.grad, ref_x.grad),
            (adapter.linear_in.weight.grad, a.grad),
            (adapter.linear_out.weight.grad, b.grad),
        ):
            torch.testing.assert_close(actual_grad, expected_grad, atol=0.125, rtol=0.04)
        optimizer = torch.optim.SGD(adapter.parameters(), lr=0.01)
        optimizer.step()
        torch.distributed.all_gather(gathered, shared.detach(), group=groups.ep)
        assert torch.equal(gathered[0], gathered[1])

        expected_after_step = adapter(x, splits).detach()
        saved = {name: p.detach().clone() for name, p in adapter.named_parameters()}
        state = adapter.sharded_state_dict()
        shared_key = "linear_out.weight" if input_is_parallel else "linear_in.weight"
        assert state[shared_key].global_shape == shared.shape
        if not input_is_parallel:
            assert isinstance(state["linear_out.weight"], ShardedTensorFactory)
        dist_checkpointing.save(state, str(tmp_path_dist_ckpt))
        with torch.no_grad():
            for param in adapter.parameters():
                param.zero_()
        loaded = dist_checkpointing.load(adapter.sharded_state_dict(), str(tmp_path_dist_ckpt))
        for name, param in adapter.named_parameters():
            torch.testing.assert_close(loaded[name], saved[name], rtol=0, atol=0)
            with torch.no_grad():
                param.copy_(loaded[name])
        torch.testing.assert_close(adapter(x, splits), expected_after_step, rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()
