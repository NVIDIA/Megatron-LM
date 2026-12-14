# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Mixed-precision accumulation for the router's global auxiliary loss."""

import pytest
import torch

from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("wrapped", [True, False])
def test_global_aux_loss_counters_survive_model_cast(dtype, wrapped):
    """Test one real routing step at the BF16 increment and FP16 overflow boundaries."""
    Utils.initialize_model_parallel()
    try:
        config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_load_balancing_type="global_aux_loss",
            moe_aux_loss_coeff=0.01,
            moe_router_dtype="fp32",
            fp16=dtype == torch.float16,
            bf16=dtype == torch.bfloat16,
            params_dtype=dtype,
        )
        router = TopKRouter(config, pg_collection=get_default_pg_collection()).cuda()
        if wrapped:
            Float16Module(config, router)
            assert router.global_tokens_per_expert.dtype == torch.float32
            assert router.ga_steps.dtype == torch.float32
        else:
            router.to(dtype=dtype)

        # Preload representable history to avoid running hundreds of microbatches.
        router.ga_steps.fill_(256)
        router.global_tokens_per_expert.fill_(65504 if dtype == torch.float16 else 65536)
        previous = router.global_tokens_per_expert.float().clone()
        hidden = torch.ones(64, 1, 16, device="cuda", dtype=dtype, requires_grad=True)
        probs, routing_map = router(hidden)
        (probs.sum() * 0).backward()
        counts = routing_map.sum(dim=0).float()
        torch.distributed.all_reduce(counts, group=router.tp_dp_cp_group)
        assert router.ga_steps.dtype == torch.float32
        assert router.ga_steps.item() == 257
        torch.testing.assert_close(
            router.global_tokens_per_expert, previous + counts, rtol=0, atol=0
        )
        assert torch.isfinite(router.weight.grad).all()
        router.reset_global_aux_loss_tracker()
        assert router.ga_steps.item() == 0
        assert torch.count_nonzero(router.global_tokens_per_expert) == 0
        assert "global_tokens_per_expert" not in router.state_dict()
        assert "ga_steps" not in router.state_dict()
    finally:
        Utils.destroy_model_parallel()
