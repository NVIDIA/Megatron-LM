# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replay the complete TE MoE operation, including distributed forward and backward."""

import pytest
import torch

from tests.unit_tests.determinism.kernels.harness import (
    assert_module_replays_bit_exact,
    deterministic_algorithms,
    seeded,
)
from tests.unit_tests.transformer.moe.test_te_fused_moe_op import te_config


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("routing_preprocessed", [False, True])
def test_te_fused_moe_op_replay(routing_preprocessed, monkeypatch):
    """Compare output, input, router, and expert gradients byte-for-byte across replays."""
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_submodules,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.spec_utils import get_submodules
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available() or Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("requires an even number of CUDA ranks, at least two")
    ops = pytest.importorskip("transformer_engine.pytorch.ops")
    if not all(hasattr(ops, name) for name in ("MoeDispatch", "MoeCombine")):
        pytest.skip("requires TE with NCCL EP dispatch/combine operations")

    # Use the EP overlap kernel for deterministic BF16 routing gradients.
    monkeypatch.setenv("NVTE_MOE_OVERLAP", "1")
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(1234)
        config = te_config(deterministic_mode=True, moe_expert_rank_capacity_factor=8.0)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                num_experts=4, moe_grouped_gemm=True
            ).mlp
        )
        layer = MoELayer(config, submodules, pg_collection=groups).cuda()
        if routing_preprocessed:
            # Exercise the same tensor boundary consumed after partial graph replay.
            # Actual graph capture and eager equivalence are covered by the module tests.
            def prepare_inputs(module, args, kwargs):
                return module.prepare_inputs(*args), dict(kwargs, routing_preprocessed=True)

            layer.megakernel_experts.register_forward_pre_hook(prepare_inputs, with_kwargs=True)
        seeded(1234 + Utils.rank)
        hidden = torch.randn(
            512, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        with deterministic_algorithms(True):
            _, gradients = assert_module_replays_bit_exact(
                layer,
                (hidden,),
                grad_output=torch.randn_like(hidden),
                replays=3,
                contention=True,
                what="TE MoE routing, NCCL EP dispatch, grouped MLP, and combine",
            )
        # BF16 training does not track microbatches. Neither routing path should
        # consume the linear wrappers' initial cache flags during replay.
        assert layer.experts.linear_fc1.is_first_microbatch is True
        assert layer.experts.linear_fc2.is_first_microbatch is True
        assert "in[0]" in gradients
        for name, parameter in layer.named_parameters():
            if parameter.requires_grad:
                assert f"chunk0.{name}" in gradients, name
    finally:
        Utils.destroy_model_parallel()
