# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay the optional grouped and operation-fused LoRA compute paths."""

import pytest
import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.peft.expert_adapters import GroupedExpertLinearAdapter
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.peft import LoRAConfig
from megatron.training.peft.transform import apply_lora
from tests.unit_tests.determinism.kernels.harness import assert_module_replays_bit_exact, seeded
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.training.test_peft_backends import make_fused_layer


@pytest.mark.parametrize("backend", ["grouped_bf16", "grouped_fp8", "fused", "fused_merge"])
def test_lora_backends_replay(backend):
    Utils.initialize_model_parallel()
    try:
        seeded()
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        if backend.startswith("fused"):
            layer = make_fused_layer(groups, merge_only=backend == "fused_merge")
            inputs = (
                torch.randn(256, 1, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True),
            )
        else:
            config = TransformerConfig(num_layers=1, hidden_size=64, num_attention_heads=4)
            layer = GroupedExpertLinearAdapter(
                64,
                128,
                32,
                num_local_experts=3,
                base_linear_name="mlp.experts.linear_fc1",
                activation="identity",
                row_init_method="normal",
                model_parallel_config=config,
                params_device=torch.device("cuda"),
                params_dtype=torch.bfloat16,
                pg_collection=groups,
            )
            inputs = (
                torch.randn(512, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True),
                [128, 0, 384],
            )
            if backend == "grouped_bf16" and not layer._can_use_grouped_mm(inputs[0]):
                pytest.skip("BF16 grouped GEMM unavailable")
            if backend == "grouped_fp8":
                import transformer_engine.pytorch as te
                from transformer_engine.common.recipe import Float8CurrentScaling

                class FP8Adapter(torch.nn.Module):
                    def __init__(self, adapter):
                        super().__init__()
                        self.adapter = adapter

                    def forward(self, *args):
                        with te.autocast(enabled=True, recipe=Float8CurrentScaling()):
                            return self.adapter(*args)

                layer = FP8Adapter(layer)
        assert_module_replays_bit_exact(layer, inputs, contention=True, what=backend)
    finally:
        Utils.destroy_model_parallel()


def test_router_lora_replays():
    Utils.initialize_model_parallel()
    try:
        seeded()
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_load_balancing_type="none",
        )
        model = torch.nn.Module()
        model.router = TopKRouter(config=config, pg_collection=groups).cuda()
        apply_lora(
            model,
            LoRAConfig(target_modules=["router"], dim=8, lora_B_init_method="normal"),
            pg_collection=groups,
        )
        model.cuda()
        x = torch.randn(256, 2, 64, device="cuda", requires_grad=True)
        assert_module_replays_bit_exact(model.router, (x,), contention=True, what="router LoRA")
    finally:
        Utils.destroy_model_parallel()
