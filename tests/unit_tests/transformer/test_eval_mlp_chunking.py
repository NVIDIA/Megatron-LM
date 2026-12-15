# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.moe.token_dispatcher import _HybridEPManager
from megatron.core.transformer.moe.virtual_expert_load_balancer import VirtualExpertLoadBalancer
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import MoETransformerLayer


class _ProbeMLP(torch.nn.Module):
    """Exercise the real layer orchestration with a small CPU computation."""

    def __init__(self, check) -> None:
        super().__init__()
        self.check = check
        self.lengths = []

    def forward(self, hidden_states, **kwargs):
        self.lengths.append(hidden_states.shape[0])
        self.check(hidden_states)
        return hidden_states.square(), None


def _make_layer(check=lambda _hidden: None):
    layer = object.__new__(MoETransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.config = TransformerConfig(num_layers=1, hidden_size=4, num_attention_heads=1)
    layer.config.mlp_chunks_for_prefill = 4
    layer.is_moe_layer = True
    layer.recompute_mlp = False
    layer.use_partial_cudagraphs = False
    layer.mlp = _ProbeMLP(check)
    layer._pre_mlp_layernorm_and_residual = lambda hidden: (hidden, hidden, ())
    layer._maybe_unflatten_for_moe = lambda hidden, mask, ids, packed: (hidden, mask, ids, None)
    layer._apply_mlp_bda_step = lambda output, residual, state: output[0]
    return layer.eval()


@pytest.mark.single_rank
def test_no_context_eval_preserves_hybridep_rank_capacity():
    """Whole EP2 routing fits, but splitting the clustered routes would overflow."""
    manager = object.__new__(_HybridEPManager)
    layer = _make_layer()
    config = layer.config
    config.moe_expert_rank_capacity_factor = 1.0
    config.moe_router_topk = 1
    config.moe_use_grouped_tensor = True
    config.moe_hybridep_pad_uneven_dispatch_inputs = False
    manager.config = config
    manager.num_experts = 2
    manager.router_topk = 1
    manager.capacity_factor = None
    manager.moe_expert_rank_capacity_factor = 1.0
    manager.drop_and_pad = False
    manager.dense_routing_supported = True
    # Each source rank routes its first half to rank 0, its second half to rank 1.
    inputs = torch.cat((torch.zeros(512, 1, 4), torch.ones(512, 1, 4)))

    def check_budget(hidden):
        routes = hidden[:, 0, 0].to(torch.int64)
        ids = routes[:, None]
        probs = torch.nn.functional.one_hot(routes, num_classes=2).float()
        manager.setup_metadata(ids, probs)
        received = 2 * torch.bincount(routes, minlength=2)
        assert received.max().item() <= manager.num_permuted_tokens

    layer.mlp.check = check_budget
    # Establish that the adversarial chunk itself overflows the real metadata budget.
    with pytest.raises(AssertionError):
        check_budget(inputs[:256])
    with torch.no_grad():
        actual = layer._forward_mlp(inputs)
    assert layer.mlp.lengths == [1024]
    torch.testing.assert_close(actual, inputs.square(), rtol=0, atol=0)


@pytest.mark.single_rank
def test_no_context_eval_preserves_bound_moonep_token_count():
    """Use the real already-bound runtime guard without allocating expert arenas."""
    runtime = object.__new__(VirtualExpertLoadBalancer)
    runtime._plan = None
    runtime.virtual_experts = object()
    runtime.num_tokens = 512
    layer = _make_layer(runtime._runtime_init)
    layer.config.moe_virtual_expert_load_balance = True
    inputs = torch.randn(512, 1, 4)
    with pytest.raises(ValueError, match="expected 512, got 128"):
        runtime._runtime_init(inputs[:128])
    with torch.no_grad():
        actual = layer._forward_mlp(inputs)
    assert layer.mlp.lengths == [512]
    torch.testing.assert_close(actual, inputs.square(), rtol=0, atol=0)


@pytest.mark.single_rank
@pytest.mark.parametrize("decode", [False, True])
def test_moe_subclass_preserves_inference_context(decode):
    """The subclass must retain the prefill/decode distinction."""
    layer = _make_layer()
    inputs = torch.randn(1 if decode else 8, 1, 4)
    context = SimpleNamespace(is_decode_only=lambda: decode)
    with torch.no_grad():
        actual = layer._forward_mlp(inputs, inference_context=context)
    assert layer.mlp.lengths == ([1] if decode else [2, 2, 2, 2])
    torch.testing.assert_close(actual, inputs.square(), rtol=0, atol=0)


@pytest.mark.single_rank
@pytest.mark.parametrize("is_moe", [False, True])
def test_no_context_eval_still_chunks_dense_and_dropless_mlp(is_moe):
    """The compatibility guards must preserve the intended evaluation feature."""
    layer = _make_layer()
    layer.is_moe_layer = is_moe
    inputs = torch.randn(8, 1, 4)
    with torch.no_grad():
        actual = layer._forward_mlp(inputs)
    assert layer.mlp.lengths == [2, 2, 2, 2]
    torch.testing.assert_close(actual, inputs.square(), rtol=0, atol=0)


@pytest.mark.single_rank
def test_no_context_eval_accepts_empty_dense_input():
    """A dense layer with no local rows must avoid splitting into zero chunks."""
    layer = _make_layer()
    layer.is_moe_layer = False
    inputs = torch.empty(0, 1, 4)
    with torch.no_grad():
        actual = layer._forward_mlp(inputs)
    assert layer.mlp.lengths == [0]
    torch.testing.assert_close(actual, inputs)


@pytest.mark.single_rank
@pytest.mark.parametrize("seq_len", [3, 8])
def test_no_context_eval_keeps_quantile_routing_on_one_call(seq_len):
    """Short and long EP ranks must agree on one call without masked padding."""
    layer = _make_layer()
    layer.config.moe_router_load_balancing_type = "quantile_balancing"
    layer.mlp.router = SimpleNamespace(routing_type="quantile_balancing")
    inputs = torch.randn(seq_len, 1, 4)
    with torch.no_grad():
        actual = layer._forward_mlp(inputs)
    assert layer.mlp.lengths == [seq_len]
    torch.testing.assert_close(actual, inputs.square(), rtol=0, atol=0)
