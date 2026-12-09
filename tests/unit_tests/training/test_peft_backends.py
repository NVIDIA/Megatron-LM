# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Restored LoRA backends preserve the unfused calculation and routing."""

import pytest
import torch
from torch import nn

from megatron.core.extensions.transformer_engine import TELinear
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.peft.expert_adapters import GroupedExpertLinearAdapter
from megatron.core.transformer.peft.fused_lora import TEFusedLoRALinear, TEFusedLoRAMergeLinear
from megatron.core.transformer.peft.lora import LoRALinear
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.peft import LoRAConfig
from megatron.training.peft.transform import apply_lora
from tests.unit_tests.test_utilities import Utils


@pytest.fixture
def groups(request):
    Utils.initialize_model_parallel(getattr(request, "param", 1), 1)
    model_parallel_cuda_manual_seed(123)
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield ProcessGroupCollection.use_mpu_process_groups()
    finally:
        torch.set_float32_matmul_precision(precision)
        Utils.destroy_model_parallel()


def make_fused_layer(groups, merge_only=False, dtype=torch.bfloat16):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        bf16=dtype == torch.bfloat16,
        params_dtype=dtype,
        gradient_accumulation_fusion=False,
    )
    model = nn.Module()
    model.proj = TELinear(
        64,
        64,
        config=config,
        parallel_mode="duplicated",
        bias=False,
        init_method=config.init_method,
        skip_bias_add=False,
        skip_weight_param_allocation=False,
        tp_group=None,
    )
    apply_lora(
        model,
        LoRAConfig(
            target_modules=["proj"],
            dim=32,
            alpha=48,
            lora_B_init_method="normal",
            use_transformer_engine_op_fuser=True,
        ),
        pg_collection=groups,
    )
    layer = model.proj.cuda()
    assert isinstance(layer, TEFusedLoRALinear)
    if merge_only:
        layer = TEFusedLoRAMergeLinear(layer.to_wrap, layer.adapter, pg_collection=groups)
    return layer


@pytest.mark.parametrize("merge_only", [False, True], ids=["dense", "shared_expert"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_lora_matches_unfused_and_preserves_hooks(groups, merge_only, dtype):
    layer = make_fused_layer(groups, merge_only, dtype)
    if dtype == torch.float32:
        # TE may use TF32 independently of PyTorch's matmul precision setting.
        # Binary fractions keep this exact-arithmetic check valid on both paths.
        with torch.no_grad():
            for parameter in layer.parameters():
                parameter.copy_(torch.randint_like(parameter, -2, 3) / 16)
    reference_layer = make_fused_layer(groups, merge_only, dtype)
    reference_layer.load_state_dict(layer.state_dict())
    reference = LoRALinear(reference_layer.to_wrap, reference_layer.adapter, pg_collection=groups)
    x = torch.randn(16, 1, 64, device="cuda", dtype=dtype, requires_grad=True)
    if dtype == torch.float32:
        with torch.no_grad():
            x.copy_(torch.randint_like(x, -2, 3) / 4)
    ref_x = x.detach().clone().requires_grad_()
    actual = layer(x)[0]
    expected = reference(ref_x)[0]

    def compare(actual, expected):
        if dtype == torch.float32:
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        else:
            # Fusing B + scale + residual avoids the intermediate BF16 rounding
            # in the unfused path. Check normalized error, including cancellation.
            error = torch.linalg.vector_norm(actual.float() - expected.float())
            norm = torch.linalg.vector_norm(expected.float())
            assert error <= 0.01 * norm + 1e-6, (error.item(), norm.item())

    compare(actual, expected)
    grad = (
        torch.randint_like(actual, -2, 3) / 4
        if dtype == torch.float32
        else torch.randn_like(actual)
    )
    actual.backward(grad)
    expected.backward(grad)
    compare(x.grad, ref_x.grad)
    for param, ref_param in zip(layer.adapter.parameters(), reference.adapter.parameters()):
        compare(param.grad, ref_param.grad)
    assert layer.to_wrap.weight.grad is None
    # Cached fused branches must see newly installed distributed-optimizer hooks.
    calls = []
    hook = layer.adapter.linear_in.register_forward_pre_hook(lambda *_: calls.append(True))
    layer(x)
    assert calls == [True]
    hook.remove()
    assert set(layer.state_dict()) == set(reference.state_dict()) | {"adapter._fused_extra_state"}
    layer.disable_adapter_layers()
    torch.testing.assert_close(layer(x)[0], layer.to_wrap(x)[0], rtol=0, atol=0)


def test_grouped_bf16_matches_per_expert_math(groups, monkeypatch):
    config = TransformerConfig(num_layers=1, hidden_size=32, num_attention_heads=4)
    adapter = GroupedExpertLinearAdapter(
        32,
        64,
        16,
        num_local_experts=3,
        base_linear_name="mlp.experts.linear_fc1",
        activation="identity",
        row_init_method="normal",
        model_parallel_config=config,
        params_device=torch.device("cuda"),
        params_dtype=torch.bfloat16,
        pg_collection=groups,
    )
    if not adapter._can_use_grouped_mm(torch.empty(16, 32, device="cuda", dtype=torch.bfloat16)):
        pytest.skip("BF16 grouped GEMM is not available")
    x = torch.randn(24, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    splits = [8, 0, 16]
    expected = adapter._forward_per_expert(ref_x, expert_splits=splits, expert_tp_size=1)
    # A fallback would make this comparison pass without exercising the restored backend.
    monkeypatch.setattr(
        adapter, "_forward_per_expert", lambda *a, **k: pytest.fail("Grouped GEMM was not selected")
    )
    actual = adapter(x, splits)
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.02)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    actual_grads = [p.grad.detach().clone() for p in adapter.parameters()]
    adapter.zero_grad(set_to_none=True)
    expected.backward(gradient)
    torch.testing.assert_close(x.grad, ref_x.grad, atol=0.002, rtol=0.02)
    for actual_grad, param in zip(actual_grads, adapter.parameters()):
        torch.testing.assert_close(actual_grad, param.grad, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("groups", [1, 2], indirect=True, ids=["tp1", "tp2_sp"])
def test_router_lora_preserves_routing_and_updates_adapters(groups):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_moe_experts=4,
        add_bias_linear=False,
        moe_router_topk=2,
        moe_router_load_balancing_type="none",
        tensor_model_parallel_size=groups.tp.size(),
        sequence_parallel=groups.tp.size() > 1,
    )
    model = nn.Module()
    model.router = TopKRouter(config=config, pg_collection=groups).cuda()
    x = torch.randn(8, 2, 32, device="cuda", requires_grad=True)
    padding_mask = torch.zeros(8, 2, device="cuda", dtype=torch.bool)
    padding_mask[-1] = True
    expected = model.router(x, padding_mask=padding_mask)
    apply_lora(model, LoRAConfig(target_modules=["router"], dim=4), pg_collection=groups)
    model.cuda()
    actual = model.router(x, padding_mask=padding_mask)
    for output, reference in zip(actual, expected):
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
    actual[0].square().sum().backward()
    assert model.router.to_wrap.weight.grad is None
    assert model.router.adapter.linear_out.weight.grad.abs().sum() > 0
    torch.optim.SGD(model.router.adapter.parameters(), lr=1).step()
    # Different token shards must never be mixed by TP collectives inside the
    # router adapter. Compare its replicated projection with explicit local math.
    probe = (torch.randint_like(x, -2, 3) + groups.tp.rank()) / 4
    adapter = model.router.adapter
    with torch.no_grad():
        adapter.linear_in.weight.fill_(0.125)
        adapter.linear_out.weight.copy_(
            torch.arange(1, 5, device="cuda").unsqueeze(1).expand(4, 4) / 4
        )
    logits = model.router.to_wrap.gating(probe)
    delta = probe.sum(-1, keepdim=True) * torch.arange(1, 5, device="cuda")
    reference = model.router.to_wrap.forward_from_logits(logits + delta)
    for output, expected_output in zip(model.router(probe), reference):
        torch.testing.assert_close(output, expected_output)
    model.router.disable_adapter_layers()
    disabled = model.router(x, padding_mask=padding_mask)
    for output, reference in zip(disabled, expected):
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
