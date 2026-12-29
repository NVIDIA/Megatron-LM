# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Per-expert adapters match independent linear projections, including empty ranks."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from megatron.core import dist_checkpointing
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.peft.expert_adapters import GroupedExpertLinearAdapter
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.checkpointing import apply_peft_adapter_filter_to_state_dict
from megatron.training.peft import LoRAConfig
from megatron.training.peft.transform import apply_lora
from megatron.training.peft.utils import checkpoint_kwargs
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize(
    "scope,bias_space",
    [("micro_batch", "score"), ("global_batch", "score"), ("global_batch", "logit")],
)
def test_adapter_resume_preserves_quantile_router_state(scope, bias_space, tmp_path_dist_ckpt):
    Utils.initialize_model_parallel()
    try:
        torch.manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        transformer = TransformerConfig(
            num_layers=1,
            hidden_size=4,
            num_attention_heads=1,
            num_moe_experts=2,
            moe_router_topk=1,
            moe_router_score_function="sigmoid",
            moe_router_load_balancing_type="quantile_balancing",
            moe_router_quantile_balancing_estimation_scope=scope,
            moe_router_qb_bias_space=bias_space,
            moe_aux_loss_coeff=0.0,
            add_bias_linear=False,
        )
        peft = LoRAConfig(target_modules=["linear_fc1"], dim=2)
        config = SimpleNamespace(model=SimpleNamespace(transformer=transformer, peft=peft))

        def build():
            model = MegatronModule(transformer)
            model.tp_group = groups.tp
            model.router = TopKRouter(transformer, pg_collection=groups)
            model.linear_fc1 = nn.Linear(4, 4, bias=False)
            apply_lora(model, peft, pg_collection=groups)
            return model.cuda()

        model = build()
        with torch.no_grad():
            model.router.weight[0].fill_(0.5)
            model.router.weight[1].zero_()
        base = deepcopy(model.state_dict())
        # A completed training batch has changed routing away from the frozen base.
        with torch.no_grad():
            if scope == "micro_batch":
                model.router.qb_beta.copy_(torch.tensor([4.0, 0.0], device="cuda"))
            else:
                model.router.expert_bias.copy_(torch.tensor([-4.0, 4.0], device="cuda"))
                model.router.qb_bin_bounds.copy_(torch.tensor([-8.0, 8.0], device="cuda"))
            hidden = torch.ones(1, 1, 4, device="cuda")
            expected = model.router(hidden)
        router_state = deepcopy(model.router.state_dict())
        metadata = {"dp_cp_group": groups.dp_cp}

        def adapter_state(chunk):
            select = checkpoint_kwargs(chunk, config)["adapter_key_filter"]
            return apply_peft_adapter_filter_to_state_dict(
                {"model": chunk.sharded_state_dict(metadata=metadata)}, select
            )

        dist_checkpointing.save(adapter_state(model), str(tmp_path_dist_ckpt))
        resumed = build()
        resumed.load_state_dict(base)
        with torch.no_grad():
            assert not torch.equal(resumed.router(hidden)[1], expected[1])
        restored = dist_checkpointing.load(adapter_state(resumed), str(tmp_path_dist_ckpt))
        resumed.load_state_dict(restored["model"], strict=False)
        torch.testing.assert_close(resumed.router.state_dict(), router_state, rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(resumed.router(hidden), expected, rtol=0, atol=0)
        assert all(not p.requires_grad for p in resumed.router.parameters())
    finally:
        Utils.destroy_model_parallel()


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
