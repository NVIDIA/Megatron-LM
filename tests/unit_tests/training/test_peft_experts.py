# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Per-expert adapters match independent linear projections, including empty ranks."""

import pytest
import torch
from torch.nn import functional as F

from megatron.core import dist_checkpointing
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.peft.expert_adapters import GroupedExpertLinearAdapter
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("input_is_parallel", [False, True], ids=["fc1", "fc2"])
@pytest.mark.parametrize("empty_rank", [False, True])
def test_per_expert_gradients_and_checkpoint(input_is_parallel, empty_rank, tmp_path_dist_ckpt):
    if Utils.world_size < 2:
        pytest.skip("Requires two expert-parallel ranks")
    Utils.initialize_model_parallel(expert_model_parallel_size=2, expert_tensor_parallel_size=1)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        torch.manual_seed(123 + groups.ep.rank())
        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            num_moe_experts=4,
            expert_model_parallel_size=2,
            expert_tensor_parallel_size=1,
            gated_linear_unit=True,
        )
        adapter = GroupedExpertLinearAdapter(
            8,
            16,
            4,
            num_local_experts=2,
            base_linear_name=(
                "mlp.experts.linear_fc2" if input_is_parallel else "mlp.experts.linear_fc1"
            ),
            input_is_parallel=input_is_parallel,
            activation="identity",
            alpha=8,
            model_parallel_config=cfg,
            row_init_method="xavier",
            pg_collection=groups,
        ).cuda()
        splits = [0, 0] if empty_rank and groups.ep.rank() == 0 else [2, 5]
        x = torch.randn(sum(splits), 8, device="cuda", requires_grad=True)
        ref_x = x.detach().clone().requires_grad_()
        a = adapter.linear_in.weight.detach().clone().requires_grad_()
        b = adapter.linear_out.weight.detach().clone().requires_grad_()
        expected = torch.cat(
            [
                F.linear(F.linear(chunk, a[i]) * 2, b[i])
                for i, chunk in enumerate(ref_x.split(splits))
            ]
        )
        actual = adapter(x, splits)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        for actual_grad, expected_grad in (
            (adapter.linear_in.weight.grad, a.grad),
            (adapter.linear_out.weight.grad, b.grad),
        ):
            torch.testing.assert_close(actual_grad, expected_grad)
        if x.numel():
            torch.testing.assert_close(x.grad, ref_x.grad)
        torch.optim.SGD(adapter.parameters(), lr=0.01).step()
        saved = {name: p.detach().clone() for name, p in adapter.named_parameters()}
        expected_after_step = adapter(x, splits).detach()
        dist_checkpointing.save(adapter.sharded_state_dict(), str(tmp_path_dist_ckpt))
        with torch.no_grad():
            for param in adapter.parameters():
                param.zero_()
        loaded = dist_checkpointing.load(adapter.sharded_state_dict(), str(tmp_path_dist_ckpt))
        adapter.load_state_dict(loaded)
        for name, param in adapter.named_parameters():
            torch.testing.assert_close(param, saved[name], rtol=0, atol=0)
        torch.testing.assert_close(adapter(x, splits), expected_after_step, rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()
