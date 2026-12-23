# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.moe.moe_utils import apply_router_token_dropping
from megatron.core.transformer.moe.shared_experts import FusedSharedExpertMLP
from megatron.core.transformer.moe.token_dispatcher import _HybridEPManager, _NCCLEPManager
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

    def forward_interface(self, hidden_states, aux_inputs):
        output, bias = self(hidden_states)
        return output, SimpleNamespace(bias=bias)


def _make_layer(check=lambda _hidden: None):
    layer = object.__new__(MoETransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.config = TransformerConfig(num_layers=1, hidden_size=4, num_attention_heads=1)
    layer.config.mlp_chunks_for_prefill = 4
    layer.is_moe_layer = True
    layer._moe_input_num_reads = 0
    layer.recompute_mlp = False
    layer.use_partial_cudagraphs = False
    layer.mlp = _ProbeMLP(check)
    layer._pre_mlp_layernorm_and_residual = lambda hidden: (hidden, hidden, ())
    layer._maybe_unflatten_for_moe = lambda hidden, mask, ids, packed: (hidden, mask, ids, None)
    layer._apply_mlp_bda_step = lambda output, residual, state: output[0]
    return layer.eval()


@pytest.mark.single_rank
@pytest.mark.parametrize("with_context", [False, True])
def test_no_context_eval_preserves_hybridep_rank_capacity(with_context):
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
    context = SimpleNamespace(is_decode_only=lambda: False) if with_context else None
    with torch.no_grad():
        actual = layer._forward_mlp(inputs, inference_context=context)
    assert layer.mlp.lengths == [1024]
    torch.testing.assert_close(actual, inputs.square(), rtol=0, atol=0)


@pytest.mark.single_rank
@pytest.mark.parametrize("with_context", [False, True])
def test_no_context_eval_preserves_bound_moonep_token_count(with_context):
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
    context = SimpleNamespace(is_decode_only=lambda: False) if with_context else None
    with torch.no_grad():
        actual = layer._forward_mlp(inputs, inference_context=context)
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
@pytest.mark.parametrize("with_context", [False, True])
def test_no_context_eval_keeps_quantile_routing_on_one_call(seq_len, with_context):
    """Short and long EP ranks must agree on one call without masked padding."""
    layer = _make_layer()
    layer.config.moe_router_load_balancing_type = "quantile_balancing"
    layer.mlp.router = SimpleNamespace(routing_type="quantile_balancing")
    inputs = torch.randn(seq_len, 1, 4)
    context = SimpleNamespace(is_decode_only=lambda: False) if with_context else None
    with torch.no_grad():
        actual = layer._forward_mlp(inputs, inference_context=context)
    assert layer.mlp.lengths == [seq_len]
    torch.testing.assert_close(actual, inputs.square(), rtol=0, atol=0)


@pytest.mark.single_rank
@pytest.mark.parametrize("decode", [False, True])
def test_context_moe_ep_ranks_keep_one_dispatch(decode):
    """Prefill and decode ranks must execute matching EP collective counts."""
    layer = _make_layer()
    layer.config.expert_model_parallel_size = 2
    inputs = torch.randn(1 if decode else 8, 1, 4)
    with torch.no_grad():
        actual = layer._forward_mlp(
            inputs, inference_context=SimpleNamespace(is_decode_only=lambda: decode)
        )
    assert layer.mlp.lengths == [inputs.shape[0]]
    torch.testing.assert_close(actual, inputs.square(), rtol=0, atol=0)


@pytest.mark.single_rank
@pytest.mark.parametrize("with_context", [False, True])
def test_eval_preserves_expert_capacity(with_context):
    """Clustered routes fit whole but lose half their tokens when chunked."""
    layer = _make_layer()
    layer.config.moe_expert_capacity_factor = 1.0
    inputs = torch.cat((torch.zeros(4, 1, 4), torch.ones(4, 1, 4)))

    def surviving_routes(hidden):
        routes = torch.nn.functional.one_hot(hidden[:, 0, 0].long(), num_classes=2).bool()
        _, kept = apply_router_token_dropping(routes.float(), routes, 1, 1.0)
        return kept.sum().item()

    assert surviving_routes(inputs) == 8
    assert sum(surviving_routes(chunk) for chunk in inputs.tensor_split(4)) == 4

    def check(hidden):
        assert surviving_routes(hidden) == hidden.shape[0]

    layer.mlp.check = check
    context = SimpleNamespace(is_decode_only=lambda: False) if with_context else None
    with torch.no_grad():
        actual = layer._forward_mlp(inputs, inference_context=context)
    assert layer.mlp.lengths == [8]
    torch.testing.assert_close(actual, inputs.square(), rtol=0, atol=0)


@pytest.mark.single_rank
@pytest.mark.parametrize("with_context", [False, True])
def test_eval_keeps_fused_shared_expert_alignment(with_context):
    """A valid 256-token shared-expert input must not become 64-token calls."""
    shared = object.__new__(FusedSharedExpertMLP)
    inputs = torch.randn(256, 1, 4)
    with pytest.raises(ValueError, match="divisible by 256"):
        shared._fused_grouped_swiglu_no_comm(inputs[:64])
    layer = _make_layer()
    layer.config.use_grouped_gemm_for_shared_expert = True
    context = SimpleNamespace(is_decode_only=lambda: False) if with_context else None
    with torch.no_grad():
        actual = layer._forward_mlp(inputs, inference_context=context)
    assert layer.mlp.lengths == [256]
    torch.testing.assert_close(actual, inputs.square(), rtol=0, atol=0)


@pytest.mark.single_rank
@pytest.mark.parametrize("with_context", [False, True])
def test_eval_before_training_preserves_ncclep_bound(with_context):
    """The first evaluation must size NCCL EP for a subsequent whole batch."""
    manager = object.__new__(_NCCLEPManager)
    manager._is_thd = False
    manager._max_tokens_per_rank = None
    manager._ensure_bootstrap = lambda: None

    def check(hidden):
        manager.num_local_tokens = hidden.shape[0]
        if manager._max_tokens_per_rank is None:
            manager._max_tokens_per_rank = manager._dispatch_token_bound()

    layer = _make_layer(check)
    layer.config.moe_token_dispatcher_type = "flex"
    layer.config.moe_flex_dispatcher_backend = "ncclep"
    inputs = torch.randn(512, 1, 4)
    context = SimpleNamespace(is_decode_only=lambda: False) if with_context else None
    with torch.no_grad():
        actual = layer._forward_mlp(inputs, inference_context=context)
    # Use the real dispatch guard to demonstrate why a first 128-token call is unsafe.
    bound = manager._max_tokens_per_rank
    manager._max_tokens_per_rank = 128
    with pytest.raises(RuntimeError, match="above the 128"):
        manager.dispatch(inputs.view(-1, 4))
    manager._max_tokens_per_rank = bound
    assert bound == 512
    layer.train()
    trained = layer._forward_mlp(inputs)
    assert layer.mlp.lengths == [512, 512]
    torch.testing.assert_close(actual, trained, rtol=0, atol=0)
