# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay the optional grouped and operation-fused LoRA compute paths."""

from contextlib import nullcontext

import pytest
import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.peft.adapters import ParallelLinearAdapter
from megatron.core.transformer.peft.expert_adapters import GroupedExpertLinearAdapter
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.determinism.kernels.harness import assert_module_replays_bit_exact, seeded
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.training.test_peft_backends import (
    make_fc1_overlap_disabled_lora,
    make_fused_layer,
    make_te_lora_output_head,
)


@pytest.mark.parametrize("input_regather", [False, True])
def test_fc1_overlap_disabled_lora_replay(input_regather):
    if Utils.world_size < 2:
        pytest.skip("Requires two TP ranks")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        seeded()
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        layer = make_fc1_overlap_disabled_lora(groups, input_regather)
        x = torch.randn(16, 1, 64, device="cuda", requires_grad=True)
        assert_module_replays_bit_exact(
            layer, (x,), contention=True, what="FC1 overlap-disabled LoRA"
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("sequence_parallel_override", [False, True])
def test_te_output_head_adapter_gather_replay(monkeypatch, sequence_parallel_override):
    if Utils.world_size < 2:
        pytest.skip("Requires two TP ranks")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        seeded()
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        # Communication replay is independent of the MXFP8 quantizer/hardware.
        monkeypatch.setattr(
            "megatron.core.fp8_utils.get_fp8_context", lambda *a, **k: nullcontext()
        )
        layer = make_te_lora_output_head(groups, sequence_parallel=sequence_parallel_override)
        if sequence_parallel_override:
            # Inference already gathered/sliced these inputs before the head.
            layer.sequence_parallel = False
        x = torch.randn(16, 1, 64, device="cuda", requires_grad=True)
        assert_module_replays_bit_exact(layer, (x,), contention=True, what="TE head LoRA gather")
        if sequence_parallel_override:
            layer.sequence_parallel = True
            assert not layer.adapter.disable_sequence_parallel_comm
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("backend", ["ordinary", "input_regather", "row_a2a"])
def test_parallel_lora_replay(backend):
    if Utils.world_size < 2:
        pytest.skip("Requires two tensor-parallel ranks")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        seeded()
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        row_parallel = backend == "row_a2a"
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            tensor_model_parallel_size=2,
            sequence_parallel=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            gradient_accumulation_fusion=False,
        )
        # Exercise adapter-local isolation from the embedding's deferred-gradient
        # policy without building the pipeline's embedding/output stages.
        config.defer_embedding_wgrad_compute = True
        adapter = ParallelLinearAdapter(
            64,
            64,
            32,
            input_is_parallel=row_parallel,
            activation="identity",
            base_linear_name="linear_fc2" if row_parallel else "linear_fc1",
            row_init_method="normal",
            model_parallel_config=config,
            pg_collection=groups,
            sequence_parallel_input_regather=backend == "input_regather",
            a2a_experimental=row_parallel,
            disable_sequence_parallel_comm=False,
        ).cuda()
        x = torch.randn(
            128,
            1,
            32 if row_parallel else 64,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        if backend == "input_regather":
            assert adapter._sequence_parallel_input_regather_eligibility(x) == (True, None)
        assert_module_replays_bit_exact(adapter, (x,), contention=True, what=backend)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("backend", ["grouped_bf16", "grouped_fp8", "fused", "fused_merge"])
def test_lora_backends_replay(backend):
    Utils.initialize_model_parallel()
    try:
        seeded()
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        if backend.startswith("fused"):
            # The factory selects fusion via TransformerConfig, as native recipes do.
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


@pytest.mark.parametrize("counts", [(32, 32), (64, 0)])
def test_packed_multi_lora_projection_replays(counts):
    from megatron.core.transformer.peft.multi_lora import _dense_multi_lora_mm
    from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact

    seeded()
    x = torch.randn(64, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weights = torch.randn(2, 16, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    offsets = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
    assert_replays_bit_exact(
        lambda x, w: _dense_multi_lora_mm(x, w, token_splits=counts, offsets=offsets),
        (x, weights),
        contention=True,
        what="packed MultiLoRA projection",
    )
