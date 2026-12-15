# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Synthetic checks for the numerical and distributed boundaries of the Ergo decoder."""

from types import SimpleNamespace

import torch
from torch import nn

from megatron.bridge.models.ergo.modeling.attention import (
    ErgoRotaryEmbedding,
    ErgoSelfAttention,
    _RotaryDotProductAttention,
    _RotaryInputNorm,
    _ScaledQKNorm,
)
from megatron.bridge.models.ergo.modeling.layer_specs import ergo_stack_spec
from megatron.bridge.models.ergo.modeling.moe import ErgoExperts, ErgoMoE, _ExpertOutput
from megatron.bridge.models.ergo.modeling.norms import ErgoResidual, ErgoRMSNorm
from megatron.core.distributed.fsdp.mcore_adapter_v2 import _materialize_meta_module
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.transformer_layer import TransformerLayer


def config():
    return SimpleNamespace(
        hidden_size=4, params_dtype=torch.bfloat16, sequence_parallel=False, layernorm_epsilon=1e-12
    )


def test_residual_gate_forward_and_backward():
    module = ErgoResidual(config())
    residual = torch.tensor([[0.2, 4.1, -2.3, -0.7]], requires_grad=True)
    branch = torch.tensor([[1.0, -2.0, 2.0, 0.5]], dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        module.scale.copy_(torch.tensor([-3.0, -0.5, 1.5, 3.0]))
        module.post_norm.weight.copy_(torch.tensor([0.5, 1.5, 2.0, -0.5]))

    actual = module(False, False)((branch, None), residual, 0)
    gate = module.scale.sigmoid()
    normalized = branch.float() * branch.float().square().mean(-1, keepdim=True).rsqrt()
    expected = residual * (1 - gate.square()).sqrt() + normalized * module.post_norm.weight * gate
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)
    params = (module.scale, module.post_norm.weight, residual, branch)
    for left, right in zip(
        torch.autograd.grad(actual.sum(), params),
        torch.autograd.grad(expected.sum(), params),
        strict=True,
    ):
        torch.testing.assert_close(left, right)


def test_expert_gains_and_probabilities_follow_dispatch_order(monkeypatch):
    # Isolate the operations following grouped GEMM. Expert 1 receives zero tokens.
    monkeypatch.setattr(TEGroupedMLP, "forward", lambda _, x, counts, p: (x, None))
    experts = ErgoExperts.__new__(ErgoExperts)
    nn.Module.__init__(experts)
    experts.local_experts = nn.ModuleList(_ExpertOutput(config()) for _ in range(3))
    with torch.no_grad():
        experts.local_experts[0].post_norm.weight.fill_(2)
        experts.local_experts[2].post_norm.weight.fill_(3)
    x = torch.full((3, 4), 0.5, dtype=torch.bfloat16, requires_grad=True)
    probs = torch.tensor([0.25, 0.5, 0.125], requires_grad=True)
    actual, bias = experts(x, torch.tensor([2, 0, 1]), probs)
    expected = torch.tensor([0.5, 1.0, 0.375])
    assert bias is None
    torch.testing.assert_close(actual, expected[:, None].expand_as(actual))
    actual.sum().backward()
    torch.testing.assert_close(probs.grad, torch.tensor([8.0, 8.0, 12.0]))
    assert all(expert.post_norm.weight.grad is not None for expert in experts.local_experts)


def test_long_position_rope_preserves_phase():
    rotary = ErgoRotaryEmbedding.__new__(ErgoRotaryEmbedding)
    nn.Module.__init__(rotary)
    rotary.inv_freq = 1 / 1_000_000 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128)
    positions = torch.arange(1_048_560, 1_048_576, dtype=torch.float64)
    reference = torch.outer(positions, rotary.inv_freq.double())
    actual = rotary.get_freqs_non_repeated(len(positions), int(positions[0]))
    torch.testing.assert_close(actual.cos(), reference.cos().float(), atol=4e-7, rtol=0)
    torch.testing.assert_close(actual.sin(), reference.sin().float(), atol=4e-7, rtol=0)


def test_meta_materialization_preserves_ergo_initializers():
    with torch.device("meta"):
        residual = ErgoResidual(config())
    for module in residual.modules():
        _materialize_meta_module(module, torch.device("cpu"))
    assert isinstance(residual.post_norm, ErgoRMSNorm)
    torch.testing.assert_close(residual.scale, torch.zeros(4))
    torch.testing.assert_close(residual.post_norm.weight, torch.ones(4))


def test_hybrid_layers_separate_attention_and_feed_forward_gates(monkeypatch):
    cfg = config()
    cfg.no_rope_freq = [0, 0, 0, 0, 0, 0, 1, 0] * 2
    cfg.ergo_global_attention_scale = 9.0
    spec = ergo_stack_spec(cfg)
    assert spec.module is HybridStack
    sub = spec.submodules
    assert sub.final_norm is ErgoRMSNorm
    assert (
        sub.attention_layer.module
        is sub.mlp_layer.module
        is sub.moe_layer.module
        is TransformerLayer
    )
    attn = sub.attention_layer.submodules
    assert attn.self_attention is ErgoSelfAttention and attn.input_layernorm is ErgoRMSNorm
    assert attn.self_attn_bda.module is ErgoResidual and attn.mlp is IdentityOp
    for ffn in (sub.mlp_layer.submodules, sub.moe_layer.submodules):
        assert ffn.self_attention is IdentityOp and ffn.pre_mlp_layernorm is ErgoRMSNorm
        assert ffn.mlp_bda.module is ErgoResidual
    assert sub.moe_layer.submodules.mlp.func is ErgoMoE

    # Physical Hybrid slots 7 and 15 are source attention depths 4 and 8.
    def capture(module, *, submodules, **kwargs):
        nn.Module.__init__(module)
        module.spec = submodules

    monkeypatch.setattr(SelfAttention, "__init__", capture)
    for number in range(1, 17, 2):
        attention = ErgoSelfAttention(cfg, number).spec
        if number in (7, 15):
            assert attention.core_attention is TEDotProductAttention
            assert attention.q_layernorm.func is _ScaledQKNorm
            assert attention.q_layernorm.keywords == {"scale": 3.0}
        else:
            assert attention.core_attention is _RotaryDotProductAttention
            assert attention.q_layernorm is _RotaryInputNorm
        assert attention.q_layernorm is attention.k_layernorm
