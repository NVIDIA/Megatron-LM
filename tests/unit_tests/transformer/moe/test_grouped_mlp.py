# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import argparse
import os
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import megatron.core.extensions.transformer_engine as te_extension
import megatron.core.transformer.moe.experts as experts_module
from megatron.core.activations import squared_relu
from megatron.core.extensions import transformer_engine as te_ext
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_submodules,
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_te_min_version
from megatron.training.arguments import _add_network_size_args, parse_args
from megatron.training.initialize import _set_random_seed
from tests.unit_tests.test_utilities import Utils, te_reads_legacy_grouped_env


def test_op_fuser_transformer_config_args_are_exposed():
    parser = argparse.ArgumentParser()
    _add_network_size_args(parser)

    args = parser.parse_args(
        [
            "--use-transformer-engine-op-fuser",
            "--moe-mlp-glu-interleave-size",
            "16",
            "--moe-use-grouped-tensor",
        ]
    )

    assert args.use_transformer_engine_op_fuser is True
    assert args.moe_mlp_glu_interleave_size == 16
    assert args.moe_use_grouped_tensor is True


def test_op_fuser_enables_grouped_tensor():
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        use_transformer_engine_op_fuser=True,
    )

    assert config.moe_use_grouped_tensor is True


def test_grouped_tensor_requires_grouped_gemm():
    with pytest.raises(ValueError, match="requires moe_grouped_gemm=True"):
        TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            num_moe_experts=2,
            moe_grouped_gemm=False,
            moe_use_grouped_tensor=True,
            moe_token_dispatcher_type="alltoall",
        )


def test_paged_stash_allows_non_fused_grouped_tensor_hybridep():
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_grouped_gemm=True,
        moe_use_grouped_tensor=True,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_expert_rank_capacity_factor=1.5,
        moe_paged_stash=True,
        use_transformer_engine_op_fuser=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        bias_activation_fusion=True,
    )

    assert config.moe_paged_stash is True
    assert config.moe_use_grouped_tensor is True
    assert config.use_transformer_engine_op_fuser is False


def _construct_grouped_mlp_with_gtp_weights(
    monkeypatch, *, moe_paged_stash, te_supports_sharded_weights, native_fp8_gather
):
    from megatron.core.tensor_parallel import gtp_api

    modules = []

    class FakeGroupedLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight0 = SimpleNamespace(_gtp_native_fp8=native_fp8_gather)
            self.use_grouped_tensor = True

    def build_grouped_linear(*args, **kwargs):
        module = FakeGroupedLinear()
        modules.append(module)
        return module

    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_ffn_hidden_size=256,
        moe_grouped_gemm=True,
        moe_use_grouped_tensor=True,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_expert_rank_capacity_factor=1.5,
        moe_paged_stash=moe_paged_stash,
        use_transformer_engine_op_fuser=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        bias_activation_fusion=True,
        bias_dropout_fusion=False,
    )
    monkeypatch.setattr(gtp_api, "HAVE_GTP", True)
    monkeypatch.setattr(gtp_api, "is_gtp_param", lambda weight: True)
    monkeypatch.setattr(experts_module, "HAVE_TE", True)
    monkeypatch.setattr(
        experts_module,
        "Fp8Padding",
        lambda num_experts, align_size: SimpleNamespace(
            num_experts=num_experts, align_size=align_size
        ),
    )
    monkeypatch.setattr(
        experts_module,
        "Fp8Unpadding",
        lambda num_experts, align_size: SimpleNamespace(
            num_experts=num_experts, align_size=align_size
        ),
    )
    monkeypatch.setattr(
        experts_module,
        "_te_grouped_tensor_supports_sharded_weights",
        lambda: te_supports_sharded_weights,
    )

    submodules = SimpleNamespace(
        linear_fc1=build_grouped_linear, linear_fc2=build_grouped_linear, activation_func=None
    )
    pg_collection = SimpleNamespace(ep=None, expt_tp=None)
    module = TEGroupedMLP(
        num_local_experts=2, config=config, submodules=submodules, pg_collection=pg_collection
    )
    return module, modules


@pytest.mark.parametrize(
    "te_supports_sharded_weights,native_fp8_gather",
    [pytest.param(False, False, id="te-unsupported"), pytest.param(True, True, id="native-fp8")],
)
def test_paged_stash_rejects_gtp_split_quantize_fallback(
    monkeypatch, te_supports_sharded_weights, native_fp8_gather
):
    with pytest.raises(RuntimeError, match="requires GroupedTensor execution"):
        _construct_grouped_mlp_with_gtp_weights(
            monkeypatch,
            moe_paged_stash=True,
            te_supports_sharded_weights=te_supports_sharded_weights,
            native_fp8_gather=native_fp8_gather,
        )


@pytest.mark.parametrize(
    "te_supports_sharded_weights,native_fp8_gather",
    [pytest.param(False, False, id="te-unsupported"), pytest.param(True, True, id="native-fp8")],
)
def test_gtp_split_quantize_fallback_remains_available_without_paged_stash(
    monkeypatch, te_supports_sharded_weights, native_fp8_gather
):
    module, grouped_linears = _construct_grouped_mlp_with_gtp_weights(
        monkeypatch,
        moe_paged_stash=False,
        te_supports_sharded_weights=te_supports_sharded_weights,
        native_fp8_gather=native_fp8_gather,
    )

    assert module._use_grouped_tensor is False
    assert all(linear.use_grouped_tensor is False for linear in grouped_linears)


def test_paged_stash_keeps_supported_gtp_grouped_tensor(monkeypatch):
    module, grouped_linears = _construct_grouped_mlp_with_gtp_weights(
        monkeypatch, moe_paged_stash=True, te_supports_sharded_weights=True, native_fp8_gather=False
    )

    assert module._use_grouped_tensor is True
    assert all(linear.use_grouped_tensor is True for linear in grouped_linears)


@pytest.mark.parametrize(
    "invalid_fused_activation_config",
    [
        pytest.param({"bias_activation_fusion": False}, id="fusion-disabled"),
        pytest.param({"gated_linear_unit": False}, id="not-gated"),
        pytest.param({"activation_func": F.gelu}, id="unsupported-activation"),
        pytest.param({"moe_mlp_glu_interleave_size": 16}, id="glu-interleaved"),
    ],
)
def test_non_fused_grouped_tensor_paged_stash_requires_fused_bias_activation(
    invalid_fused_activation_config,
):
    kwargs = {
        "num_layers": 1,
        "hidden_size": 128,
        "num_attention_heads": 4,
        "num_moe_experts": 2,
        "moe_grouped_gemm": True,
        "moe_use_grouped_tensor": True,
        "moe_token_dispatcher_type": "flex",
        "moe_flex_dispatcher_backend": "hybridep",
        "moe_expert_rank_capacity_factor": 1.5,
        "moe_paged_stash": True,
        "use_transformer_engine_op_fuser": False,
        "gated_linear_unit": True,
        "activation_func": F.silu,
        "bias_activation_fusion": True,
    }
    kwargs.update(invalid_fused_activation_config)

    with pytest.raises(
        ValueError, match="non-op-fuser GroupedTensor path requires fused SwiGLU or QuickGeGLU"
    ):
        TransformerConfig(**kwargs)


def test_paged_stash_marking_delegates_to_transformer_engine(monkeypatch):
    marked = []
    tensors = (torch.zeros(2, 4), None, torch.ones(2, 1))

    monkeypatch.setattr(te_ext, "_te_mark_grouped_tensor", lambda *args: marked.append(args))
    te_ext.mark_grouped_tensor(*tensors)

    assert len(marked) == 1
    assert marked[0][0] is tensors[0]
    assert marked[0][1] is tensors[2]


@pytest.mark.parametrize("source_marked", [False, True])
def test_fused_activation_marker_propagation_uses_te_adapter(monkeypatch, source_marked):
    marked = []
    source = torch.zeros(2, 4)
    target = torch.ones(2, 4)
    if source_marked:
        source.grouped_tensor_scale_inv = False

    monkeypatch.setattr(te_ext, "_te_mark_grouped_tensor", lambda *args: marked.append(args))

    assert te_ext.propagate_te_grouped_tensor_marker(source, target) is target
    assert marked == ([(target,)] if source_marked else [])


def test_grouped_tensor_marking_ignores_absent_operands_without_te(monkeypatch):
    monkeypatch.setattr(te_ext, "_te_mark_grouped_tensor", None)
    te_ext.mark_grouped_tensor()
    te_ext.mark_grouped_tensor(None, None)
    with pytest.raises(RuntimeError, match="mark_grouped_tensor utility"):
        te_ext.mark_grouped_tensor(torch.zeros(1), None)


def test_clamped_swiglu_allows_te_op_fuser():
    config = TransformerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        gated_linear_unit=True,
        activation_func=F.silu,
        activation_func_clamp_value=10.0,
        use_transformer_engine_op_fuser=True,
    )

    assert config.activation_func_clamp_value == 10.0
    assert config.use_transformer_engine_op_fuser is True


def test_remove_glu_interleaving_restores_contiguous_gate_and_linear_halves():
    interleaved = torch.tensor([[1, 2, 5, 6, 3, 4, 7, 8], [11, 12, 15, 16, 13, 14, 17, 18]])
    expected = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [11, 12, 13, 14, 15, 16, 17, 18]])

    output = TEGroupedMLP._remove_glu_interleaving(interleaved, interleave_size=2)

    torch.testing.assert_close(output, expected)


def test_make_fused_ops_reuses_grouped_linear_weights_on_meta_device(monkeypatch):
    class FakeGroupedLinear(torch.nn.Module):
        def __init__(
            self,
            num_gemms,
            in_features,
            out_features,
            *,
            bias,
            device,
            dtype,
            accumulate_into_main_grad,
            single_grouped_weight,
            single_grouped_bias=False,
            delay_wgrad_compute=False,
            scale_bias=False,
        ):
            super().__init__()
            self.num_gemms = num_gemms
            self.in_features = in_features
            self.out_features = out_features
            self.use_bias = bias
            self.device = device
            self.dtype = dtype
            self.fuse_wgrad_accumulation = accumulate_into_main_grad
            self.single_grouped_weight = single_grouped_weight
            self.single_grouped_bias = single_grouped_bias
            self.delay_wgrad_compute = delay_wgrad_compute
            self.wgrad_store = object()
            self.scale_bias = scale_bias

        def need_backward_dw(self):
            return False

    class FakeScaledSwiGLU(torch.nn.Module):
        def __init__(self, glu_interleave_size, *, activation_recompute_in_mlp=False):
            super().__init__()
            self.glu_interleave_size = glu_interleave_size
            self.activation_recompute_in_mlp = activation_recompute_in_mlp

    class FakeSequential(list):
        def register_forward_pre_hook(self, hook):
            self.forward_pre_hook = hook

    fake_te = SimpleNamespace(
        pytorch=SimpleNamespace(
            GroupedLinear=FakeGroupedLinear,
            ops=SimpleNamespace(
                GroupedLinear=FakeGroupedLinear,
                ScaledSwiGLU=FakeScaledSwiGLU,
                Sequential=FakeSequential,
            ),
        )
    )
    monkeypatch.setattr(experts_module, "te", fake_te)

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    # __new__ bypasses the compatibility check cached by TEGroupedMLP.__init__.
    module._grouped_linear_kwargs = {}
    module.config = SimpleNamespace(
        moe_mlp_glu_interleave_size=16,
        delay_wgrad_compute=False,
        activation_func_clamp_value=None,
        activation_func_tanh_clamp_scale=None,
        activation_func=F.silu,
    )
    module.activation_func = F.silu
    module.config.gated_linear_unit = True
    module.linear_fc1 = FakeGroupedLinear(
        2,
        4,
        8,
        bias=True,
        device="cuda",
        dtype=torch.bfloat16,
        accumulate_into_main_grad=True,
        single_grouped_weight=False,
    )
    module.linear_fc2 = FakeGroupedLinear(
        2,
        8,
        4,
        bias=False,
        device="cuda",
        dtype=torch.bfloat16,
        accumulate_into_main_grad=False,
        single_grouped_weight=True,
    )
    module.linear_fc1.weight0 = torch.nn.Parameter(torch.ones(8, 4))
    module.linear_fc1.weight1 = torch.nn.Parameter(torch.ones(8, 4) * 2)
    module.linear_fc1.bias0 = torch.nn.Parameter(torch.zeros(8))
    module.linear_fc1.bias1 = torch.nn.Parameter(torch.ones(8))
    module.linear_fc2.weight = torch.nn.Parameter(torch.ones(4, 8))

    ops = module._make_fused_ops()

    assert len(ops) == 3
    assert ops[0].device == "meta"
    assert ops[0].weight0 is module.linear_fc1.weight0
    assert ops[0].weight1 is module.linear_fc1.weight1
    assert ops[0].bias0 is module.linear_fc1.bias0
    assert ops[0].bias1 is module.linear_fc1.bias1
    assert ops[0].scale_bias is False
    assert ops[1].glu_interleave_size == 16
    assert ops[2].device == "meta"
    assert ops[2].weight is module.linear_fc2.weight
    assert ops[2].scale_bias is False
    assert hasattr(ops, "forward_pre_hook")


@pytest.mark.parametrize("fc2_bias", [False, True], ids=["no_fc2_bias", "fc2_bias"])
def test_fused_forward_caches_ops_and_forwards_expected_arguments(fc2_bias):
    class FakeFusedOps:
        def __call__(self, *args):
            self.args = args
            return args[0] + 1

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    # `_fused_forward` calls `skip_routed_expert_padding(config)` (added by PR 4071), which
    # reads `moe_token_dispatcher_type` and `moe_flex_dispatcher_backend` after the
    # `moe_router_padding_for_quantization` short-circuit fails.
    module.config = SimpleNamespace(
        deterministic_mode=False,
        fp8=False,
        fp4=False,
        moe_router_padding_for_quantization=False,
        moe_token_dispatcher_type=None,
        moe_flex_dispatcher_backend=None,
        moe_use_grouped_tensor=True,
        moe_paged_stash=False,
    )
    module._use_grouped_tensor = True
    module.quantization_padding = lambda tensor, token_counts: (tensor, token_counts)
    module.quantization_unpadding = lambda tensor, token_counts: tensor
    module._fused_ops = None
    module.linear_fc1 = SimpleNamespace(te_quant_params=None, training=True)
    module.linear_fc2 = SimpleNamespace(use_bias=fc2_bias, te_quant_params=None, training=True)
    fused_ops = FakeFusedOps()
    module._make_fused_ops = lambda: fused_ops
    hidden_states = torch.zeros(2, 4)
    tokens_per_expert = torch.tensor([1, 1])
    probs = torch.ones(2)

    output = module._fused_forward(hidden_states, tokens_per_expert, probs)

    torch.testing.assert_close(output, torch.ones_like(hidden_states))
    assert module._fused_ops[0] is fused_ops
    assert fused_ops.args[0] is hidden_states
    torch.testing.assert_close(fused_ops.args[1], tokens_per_expert)
    torch.testing.assert_close(fused_ops.args[2], probs)
    torch.testing.assert_close(fused_ops.args[3], tokens_per_expert)
    if fc2_bias:
        torch.testing.assert_close(fused_ops.args[4], probs)
    else:
        assert len(fused_ops.args) == 4


def test_non_fused_forward_wraps_compute_in_paged_stash_scope(monkeypatch):
    events = []

    class FakeStashContext:
        def __enter__(self):
            events.append("enter")

        def __exit__(self, exc_type, exc_value, traceback):
            events.append("exit")

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    module.config = SimpleNamespace(
        fp8=False, fp4=False, moe_paged_stash=True, moe_expert_rank_capacity_factor=1.5
    )
    module._with_fused_impl = False
    module._use_grouped_tensor = True

    monkeypatch.setattr(experts_module, "skip_routed_expert_padding", lambda _config: True)

    def group_start(hidden_states):
        events.append("start")
        return hidden_states

    def get_context(**kwargs):
        events.append("context")
        assert kwargs["name"] == "grouped_mlp"
        assert kwargs["max_num_tokens"] == 2
        torch.testing.assert_close(kwargs["num_tokens_tensor"], torch.tensor(2))
        assert kwargs["avg_num_tokens"] == 1
        return FakeStashContext()

    def group_commit(output, *, name):
        events.append("commit")
        assert name == "grouped_mlp"
        return output

    monkeypatch.setattr(experts_module, "paged_stash_group_start", group_start)
    monkeypatch.setattr(experts_module, "get_paged_stash_context", get_context)
    monkeypatch.setattr(experts_module, "paged_stash_group_commit", group_commit)

    def unfused_forward(hidden_states, tokens_per_expert, permuted_probs):
        events.append("compute")
        assert isinstance(tokens_per_expert, torch.Tensor)
        return hidden_states + permuted_probs

    module._unfused_forward = unfused_forward

    hidden_states = torch.zeros(2, 4)
    tokens_per_expert = torch.tensor([1, 1])
    probs = torch.ones(2)
    output, output_bias = module.forward(hidden_states, tokens_per_expert, probs)

    torch.testing.assert_close(output, torch.ones_like(hidden_states))
    assert output_bias is None
    assert events == ["start", "context", "enter", "compute", "exit", "commit"]


def _make_precision_fused_forward_module(monkeypatch, *, fc2_bias=False):
    """Record the TE call while retaining MCore's actual precision and hook handling."""
    state = SimpleNamespace(enabled=True, calls=[], hooks=[], builds=0)

    @contextmanager
    def autocast(*, enabled, **kwargs):
        previous = state.enabled
        state.enabled = enabled
        try:
            yield
        finally:
            state.enabled = previous

    monkeypatch.setattr(
        te_extension,
        "FP8GlobalStateManager",
        SimpleNamespace(is_fp8_enabled=lambda: state.enabled),
        raising=False,
    )
    monkeypatch.setattr(te_extension, "fp8_autocast", autocast, raising=False)
    monkeypatch.setattr(experts_module, "GRAD_INPUT_BUFFER_KEY", "grad_input")
    monkeypatch.setattr(experts_module, "OUTPUT_BUFFER_KEY", "output")

    class RecordingFusedOps(torch.nn.Module):
        def forward(self, hidden_states, *extra_inputs, op_kwargs=None):
            state.calls.append(
                SimpleNamespace(
                    enabled=state.enabled,
                    grad_enabled=torch.is_grad_enabled(),
                    extra_inputs=extra_inputs,
                    kwargs=op_kwargs or {},
                )
            )
            output = hidden_states + 1
            output_buffer = (op_kwargs or {}).get(-1, {}).get("output")
            if output_buffer is not None:
                output_buffer.copy_(output)
                return output_buffer
            return output

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module.config = SimpleNamespace(
        fp8="e4m3",
        fp4=False,
        deterministic_mode=False,
        moe_router_padding_for_quantization=True,
        moe_use_grouped_tensor=True,
        moe_paged_stash=False,
    )
    module._with_fused_impl = True
    module._use_grouped_tensor = True
    module._fused_ops = None
    for name in ("fc1", "fc2"):
        linear = torch.nn.Linear(4, 4, bias=False)
        linear.use_bias = fc2_bias and name == "fc2"
        linear.te_quant_params = None
        linear.register_forward_pre_hook(lambda original, args, name=name: state.hooks.append(name))
        setattr(module, f"linear_{name}", linear)

    def make_ops():
        state.builds += 1
        ops = RecordingFusedOps()
        ops.register_forward_pre_hook(module._make_fused_impl_pre_forward_hook())
        return ops

    module._make_fused_ops = make_ops
    return module, state


@pytest.mark.parametrize("fc2_bias", [False, True])
@pytest.mark.parametrize("use_buffers", [False, True])
def test_fused_forward_honors_late_bf16_overrides(monkeypatch, fc2_bias, use_buffers):
    module, state = _make_precision_fused_forward_module(monkeypatch, fc2_bias=fc2_bias)
    hidden_states = torch.zeros(2, 4)
    token_splits = torch.tensor([1, 1])
    probs = torch.tensor([0.25, 0.75])
    original_params = tuple(module.parameters())
    module._fused_forward(hidden_states, token_splits, probs)
    ops = module._fused_ops[0]
    state.calls.clear()
    state.hooks.clear()
    # Full-model finish_init may install these overrides after the expert is constructed.
    for linear in (module.linear_fc1, module.linear_fc2):
        linear.te_quant_params = te_extension.TEQuantizationParams(
            training_recipe=te_extension.TEQuantizationRecipe(), evaluation_recipe=None
        )
    output_buffer = torch.empty_like(hidden_states) if use_buffers else None
    grad_buffer = torch.empty_like(hidden_states) if use_buffers else None
    output = module._fused_forward(hidden_states, token_splits, probs, output_buffer, grad_buffer)
    torch.testing.assert_close(output, torch.ones_like(hidden_states))
    assert state.enabled is True, "The outer MXFP8 context must be restored"
    assert module._with_fused_impl is True
    assert module._fused_ops[0] is ops and state.builds == 1
    assert tuple(map(id, module.parameters())) == tuple(map(id, original_params))
    assert state.hooks == ["fc1", "fc2"]
    assert len(state.calls) == 1 and state.calls[0].enabled is False
    call = state.calls[0]
    assert call.extra_inputs[0] is token_splits
    assert call.extra_inputs[1] is probs
    assert call.extra_inputs[2] is token_splits
    assert len(call.extra_inputs) == (4 if fc2_bias else 3)
    if fc2_bias:
        assert call.extra_inputs[3] is probs
    assert call.kwargs == (
        {0: {"grad_input": grad_buffer}, -1: {"output": output_buffer}} if use_buffers else {}
    )
    if use_buffers:
        assert output is output_buffer


@pytest.mark.parametrize("bf16_fc", [1, 2])
@pytest.mark.parametrize("warm_cache", [False, True])
def test_fused_forward_rejects_different_precision_before_te_calls(
    monkeypatch, bf16_fc, warm_cache
):
    module, state = _make_precision_fused_forward_module(monkeypatch)
    args = (torch.zeros(2, 4), torch.tensor([1, 1]), torch.ones(2))
    if warm_cache:
        module._fused_forward(*args)
    previous_builds = state.builds
    state.calls.clear()
    state.hooks.clear()
    getattr(module, f"linear_fc{bf16_fc}").te_quant_params = te_extension.TEQuantizationParams(
        training_recipe=te_extension.TEQuantizationRecipe(), evaluation_recipe=None
    )
    with pytest.raises(ValueError, match="same precision override"):
        module._fused_forward(*args)
    assert state.builds == previous_builds
    assert state.calls == [] and state.hooks == []
    assert state.enabled is True and module._with_fused_impl is True


def test_fused_forward_rereads_precision_for_train_eval_and_recompute(monkeypatch):
    module, state = _make_precision_fused_forward_module(monkeypatch)
    args = (torch.zeros(2, 4), torch.tensor([1, 1]), torch.ones(2))
    for linear in (module.linear_fc1, module.linear_fc2):
        linear.te_quant_params = te_extension.TEQuantizationParams(
            training_recipe=te_extension.TEQuantizationRecipe(),
            evaluation_recipe=te_extension.TEQuantizationRecipe(override_quantized_autocast=False),
        )
    for training, grad_enabled, expected in (
        (True, True, False),
        (False, False, True),
        (True, False, False),
        (True, True, False),
    ):
        module.train(training)
        state.calls.clear()
        with torch.set_grad_enabled(grad_enabled):
            module._fused_forward(*args)
        assert state.calls[0].enabled is expected
        assert state.calls[0].grad_enabled == grad_enabled
        assert state.enabled is True
    for linear in (module.linear_fc1, module.linear_fc2):
        linear.te_quant_params = None
    for enabled in (True, False):
        state.enabled = enabled
        state.calls.clear()
        module._fused_forward(*args)
        assert state.calls[0].enabled is enabled and state.enabled is enabled
    assert state.builds == 1 and module._with_fused_impl is True


def test_apply_bias_returns_input_unchanged_when_bias_is_none():
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    module.config = SimpleNamespace(moe_paged_stash=False)
    intermediate = torch.arange(6, dtype=torch.float32).view(3, 2)

    output = module._apply_bias(
        intermediate, bias_parallel=None, tokens_per_expert=[2, 1], permuted_probs=torch.ones(3)
    )

    assert output is intermediate


def _fused_forward_shell(config, fused_ops, use_bias):
    """A TEGroupedMLP with only the state `_fused_forward` reads."""
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    module.config = config
    module._use_grouped_tensor = True
    module._fused_ops = (fused_ops,)
    module.linear_fc1 = SimpleNamespace(te_quant_params=None, training=True)
    module.linear_fc2 = SimpleNamespace(use_bias=use_bias, te_quant_params=None, training=True)
    return module


@pytest.mark.parametrize("global_mode", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("unsupported", [None, "output_buffer", "mxfp8_combine_bwd"])
def test_deterministic_fused_forward_probability_gradients(global_mode, use_bias, unsupported):
    """The real dispatch method moves probability gradients outside the fused activation."""
    seen = []
    bias = 3.0 if use_bias else 0.0

    def fused_ops(hidden, _tokens, probabilities, _fc2_tokens, *bias_scale, **_kwargs):
        seen.extend(value.detach().clone() for value in (probabilities, *bias_scale))
        output = hidden.square() + 1
        # Stand-in for FC2's scaled bias: a constant bias times the per-token scale.
        for scale in bias_scale:
            output = output + bias * scale.unsqueeze(-1)
        return output

    module = _fused_forward_shell(
        SimpleNamespace(
            deterministic_mode=True,
            fp8=False,
            fp4=False,
            moe_router_padding_for_quantization=True,
            moe_paged_stash=False,
            moe_combine_bwd_dtype="mxfp8" if unsupported == "mxfp8_combine_bwd" else "bf16",
        ),
        fused_ops,
        use_bias=use_bias,
    )
    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4).requires_grad_()
    probabilities = torch.tensor([0.25, 0.75], requires_grad=True)
    kwargs = {"output_buffer": torch.empty_like(hidden)} if unsupported == "output_buffer" else {}
    prior = torch.are_deterministic_algorithms_enabled()
    prior_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    results = []
    try:
        torch.use_deterministic_algorithms(global_mode)
        if unsupported is not None:
            message = {
                "output_buffer": "zero-copy",
                "mxfp8_combine_bwd": "moe_combine_bwd_dtype='bf16'",
            }[unsupported]
            with pytest.raises(RuntimeError, match=message):
                TEGroupedMLP._fused_forward(
                    module, hidden, torch.tensor([1, 1]), probabilities, **kwargs
                )
            assert not seen
            return
        for _ in range(2):
            output = TEGroupedMLP._fused_forward(
                module, hidden, torch.tensor([1, 1]), probabilities
            )
            grads = torch.autograd.grad(output.sum(), (hidden, probabilities))
            results.append((output.detach(), *grads))
    finally:
        torch.use_deterministic_algorithms(prior, warn_only=prior_warn_only)

    # Independent formula for p * (FC2(act) + bias) and its input/probability gradients.
    fc2_output = hidden.detach().square() + 1 + bias
    expected = (
        fc2_output * probabilities.detach().unsqueeze(-1),
        2 * hidden.detach() * probabilities.detach().unsqueeze(-1),
        fc2_output.sum(dim=-1),
    )
    for first, second, reference in zip(*results, expected):
        torch.testing.assert_close(first, reference, rtol=0, atol=0)
        assert torch.equal(
            first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8)
        )
    # The fused activation and, with a bias, FC2's bias scale both receive unit probabilities.
    assert len(seen) == 2 * (2 if use_bias else 1)
    assert all(torch.equal(value, torch.ones_like(probabilities)) for value in seen)


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("zero_copy", [False, True])
def test_torch_flag_alone_preserves_fused_forward(use_bias, zero_copy):
    """The torch flag alone preserves FC2 bias, probabilities, and zero-copy output storage."""
    seen = {}
    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    probabilities = torch.tensor([0.25, 0.75])
    output_buffer = torch.empty_like(hidden) if zero_copy else None

    def fused_ops(inputs, _tokens, probs, *_args, **kwargs):
        seen.update(probs=probs, kwargs=kwargs)
        if output_buffer is not None:
            output_buffer.copy_(inputs)
            return output_buffer
        return inputs

    module = _fused_forward_shell(
        SimpleNamespace(
            deterministic_mode=False,
            fp8=False,
            fp4=False,
            moe_router_padding_for_quantization=True,
            moe_paged_stash=False,
        ),
        fused_ops,
        use_bias=use_bias,
    )
    prior = torch.are_deterministic_algorithms_enabled()
    prior_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        output = TEGroupedMLP._fused_forward(
            module, hidden, torch.tensor([1, 1]), probabilities, output_buffer=output_buffer
        )
    finally:
        torch.use_deterministic_algorithms(prior, warn_only=prior_warn)
    assert seen["probs"] is probabilities
    assert output is (output_buffer if zero_copy else hidden)
    if zero_copy:
        assert output_buffer is next(iter(seen["kwargs"]["op_kwargs"][-1].values()))


def test_apply_bias_combines_per_expert_bias_and_probs():
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    module.config = SimpleNamespace(moe_paged_stash=False)
    intermediate = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float32)
    bias_parallel = [torch.tensor([10.0, 20.0]), torch.tensor([100.0, 200.0])]
    tokens_per_expert = [2, 1]
    permuted_probs = torch.tensor([0.5, 0.5, 1.0])
    expected = torch.tensor([[6.0, 12.0], [8.0, 14.0], [105.0, 206.0]], dtype=torch.float32)

    output = module._apply_bias(intermediate, bias_parallel, tokens_per_expert, permuted_probs)

    torch.testing.assert_close(output, expected)
    assert output.dtype == intermediate.dtype


def test_apply_bias_combines_packed_grouped_bias_and_accumulates_gradient():
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    module.config = SimpleNamespace(moe_paged_stash=False)
    intermediate = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    packed_bias = torch.tensor([[10.0, 20.0], [100.0, 200.0]], requires_grad=True)
    tokens_per_expert = torch.tensor([2, 1], dtype=torch.int64)
    permuted_probs = torch.tensor([0.25, 0.5, 1.5])
    expected = torch.tensor([[3.5, 7.0], [8.0, 14.0], [155.0, 306.0]])

    output = module._apply_bias(intermediate, packed_bias, tokens_per_expert, permuted_probs)
    output.sum().backward()

    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(packed_bias.grad, torch.tensor([[0.75, 0.75], [1.5, 1.5]]))


@pytest.mark.parametrize("paged_stash", [False, True])
def test_apply_packed_bias_marks_saved_operands_from_config(monkeypatch, paged_stash):
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    module.config = SimpleNamespace(moe_paged_stash=paged_stash)
    marked = []
    monkeypatch.setattr(te_ext, "_te_mark_grouped_tensor", lambda *args: marked.append(args))

    intermediate = torch.zeros(3, 2)
    packed_bias = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    tokens_per_expert = torch.tensor([2, 1], dtype=torch.int64)
    # Deliberately leave this tensor unmarked: paged-stash intent comes from config, not an
    # attribute that selective recompute may have placed on a detached tensor object.
    permuted_probs = torch.tensor([0.25, 0.5, 1.0])

    module._apply_bias(intermediate, packed_bias, tokens_per_expert, permuted_probs)

    assert len(marked) == (2 if paged_stash else 0)
    if paged_stash:
        assert marked[0][0].shape == (3, 1)
        assert marked[1][0].shape == (3, 2)


def test_make_fused_impl_pre_forward_hook_dispatches_submodule_hooks():
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    fc1_child = torch.nn.Linear(2, 2)
    fc2_child = torch.nn.Linear(2, 2)
    module.linear_fc1 = torch.nn.Sequential(fc1_child)
    module.linear_fc2 = torch.nn.Sequential(fc2_child)

    calls = []

    def fc1_hook(submodule, _inp):
        calls.append(("fc1", submodule))
        return None

    def fc2_hook(submodule, _inp):
        calls.append(("fc2", submodule))
        return None

    fc1_child.register_forward_pre_hook(fc1_hook)
    fc2_child.register_forward_pre_hook(fc2_hook)

    hook = module._make_fused_impl_pre_forward_hook()
    hook(object())

    visited = {label for label, _ in calls}
    assert visited == {"fc1", "fc2"}


def test_make_fused_impl_pre_forward_hook_rejects_input_modifying_hook():
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    fc1_child = torch.nn.Linear(2, 2)
    module.linear_fc1 = torch.nn.Sequential(fc1_child)
    module.linear_fc2 = torch.nn.Sequential(torch.nn.Linear(2, 2))

    fc1_child.register_forward_pre_hook(lambda submodule, _inp: torch.zeros(1))

    hook = module._make_fused_impl_pre_forward_hook()

    with pytest.raises(RuntimeError, match="modifies the input tensor"):
        hook(object())


@pytest.mark.parametrize("overwrite_main_grad", [None, False, True])
def test_make_fused_impl_pre_forward_hook_exposes_fsdp_main_grad_for_fused_wgrad(
    overwrite_main_grad,
):
    class FakeGroupedLinear(torch.nn.Module):
        def __init__(self, *, fuse_wgrad_accumulation):
            super().__init__()
            self.fuse_wgrad_accumulation = fuse_wgrad_accumulation
            self.weight = torch.nn.Parameter(torch.ones(2, 2))
            self.bias = torch.nn.Parameter(torch.zeros(2))

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module.linear_fc1 = FakeGroupedLinear(fuse_wgrad_accumulation=True)
    module.linear_fc2 = FakeGroupedLinear(fuse_wgrad_accumulation=False)

    fc1_main_grad = torch.empty_like(module.linear_fc1.weight)
    module.linear_fc1.weight.get_main_grad = lambda: fc1_main_grad
    if overwrite_main_grad is not None:
        module.linear_fc1.weight.overwrite_main_grad = overwrite_main_grad

    existing_main_grad = torch.empty_like(module.linear_fc1.bias)
    module.linear_fc1.bias.main_grad = existing_main_grad
    module.linear_fc1.bias.get_main_grad = pytest.fail
    if overwrite_main_grad is not None:
        module.linear_fc1.bias.overwrite_main_grad = overwrite_main_grad

    fc2_main_grad = torch.empty_like(module.linear_fc2.weight)
    module.linear_fc2.weight.get_main_grad = lambda: fc2_main_grad
    module.linear_fc2.weight.overwrite_main_grad = False

    hook = module._make_fused_impl_pre_forward_hook()
    hook(object())

    assert module.linear_fc1.weight.main_grad is fc1_main_grad
    assert getattr(module.linear_fc1.weight, "overwrite_main_grad", None) is overwrite_main_grad
    assert module.linear_fc1.bias.main_grad is existing_main_grad
    assert getattr(module.linear_fc1.bias, "overwrite_main_grad", None) is overwrite_main_grad
    assert getattr(module.linear_fc2.weight, "main_grad", None) is None
    assert module.linear_fc2.weight.overwrite_main_grad is False

    module.linear_fc1.weight.get_main_grad = pytest.fail
    fc1_main_grad.fill_(5)
    hook(object())
    assert module.linear_fc1.weight.main_grad is fc1_main_grad
    torch.testing.assert_close(fc1_main_grad, torch.full_like(fc1_main_grad, 5))
    assert getattr(module.linear_fc1.weight, "overwrite_main_grad", None) is overwrite_main_grad


def test_make_fused_ops_handles_single_grouped_weight_for_fc1(monkeypatch):
    class FakeGroupedLinear(torch.nn.Module):
        def __init__(
            self,
            num_gemms,
            in_features,
            out_features,
            *,
            bias,
            device,
            dtype,
            accumulate_into_main_grad,
            single_grouped_weight,
            single_grouped_bias=False,
            delay_wgrad_compute=False,
            scale_bias=False,
        ):
            super().__init__()
            self.num_gemms = num_gemms
            self.in_features = in_features
            self.out_features = out_features
            self.use_bias = bias
            self.device = device
            self.dtype = dtype
            self.fuse_wgrad_accumulation = accumulate_into_main_grad
            self.single_grouped_weight = single_grouped_weight
            self.single_grouped_bias = single_grouped_bias
            self.delay_wgrad_compute = delay_wgrad_compute
            self.wgrad_store = object()
            self.scale_bias = scale_bias

        def need_backward_dw(self):
            return False

    class FakeScaledSwiGLU(torch.nn.Module):
        def __init__(self, glu_interleave_size, *, activation_recompute_in_mlp=False):
            super().__init__()
            self.glu_interleave_size = glu_interleave_size
            self.activation_recompute_in_mlp = activation_recompute_in_mlp

    class FakeSequential(list):
        def register_forward_pre_hook(self, hook):
            self.forward_pre_hook = hook

    fake_te = SimpleNamespace(
        pytorch=SimpleNamespace(
            GroupedLinear=FakeGroupedLinear,
            ops=SimpleNamespace(
                GroupedLinear=FakeGroupedLinear,
                ScaledSwiGLU=FakeScaledSwiGLU,
                Sequential=FakeSequential,
            ),
        )
    )
    monkeypatch.setattr(experts_module, "te", fake_te)

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module._grouped_linear_kwargs = {}
    module.config = SimpleNamespace(
        moe_mlp_glu_interleave_size=8,
        delay_wgrad_compute=False,
        activation_func_clamp_value=None,
        activation_func_tanh_clamp_scale=None,
        activation_func=F.silu,
        gated_linear_unit=True,
    )
    module.activation_func = F.silu
    module.activation_recompute = True
    module.linear_fc1 = FakeGroupedLinear(
        2,
        4,
        8,
        bias=False,
        device="cuda",
        dtype=torch.bfloat16,
        accumulate_into_main_grad=False,
        single_grouped_weight=True,
    )
    module.linear_fc2 = FakeGroupedLinear(
        2,
        8,
        4,
        bias=True,
        device="cuda",
        dtype=torch.bfloat16,
        accumulate_into_main_grad=True,
        single_grouped_weight=False,
    )
    module.linear_fc1.weight = torch.nn.Parameter(torch.ones(2, 8, 4))
    module.linear_fc2.weight0 = torch.nn.Parameter(torch.ones(4, 8))
    module.linear_fc2.weight1 = torch.nn.Parameter(torch.ones(4, 8) * 2)
    module.linear_fc2.bias0 = torch.nn.Parameter(torch.zeros(4))
    module.linear_fc2.bias1 = torch.nn.Parameter(torch.ones(4))

    ops = module._make_fused_ops()

    assert ops[0].weight is module.linear_fc1.weight
    assert ops[0].weight0 is None
    assert ops[0].weight1 is None
    fc1_named_params = dict(ops[0].named_parameters())
    assert fc1_named_params["weight"] is module.linear_fc1.weight
    assert "weight0" not in fc1_named_params
    assert "weight1" not in fc1_named_params
    assert ops[1].glu_interleave_size == 8
    assert ops[1].activation_recompute_in_mlp is True
    assert ops[2].weight0 is module.linear_fc2.weight0
    assert ops[2].weight1 is module.linear_fc2.weight1
    assert ops[2].bias0 is module.linear_fc2.bias0
    assert ops[2].bias1 is module.linear_fc2.bias1
    assert ops[2].scale_bias is True


def _make_fake_te_namespace():
    """Build a fake TE namespace with the activation classes _make_fused_ops uses."""

    class FakeGroupedLinear(torch.nn.Module):
        def __init__(
            self,
            num_gemms,
            in_features,
            out_features,
            *,
            bias,
            device,
            dtype,
            accumulate_into_main_grad,
            single_grouped_weight,
            single_grouped_bias=False,
            delay_wgrad_compute=False,
            scale_bias=False,
        ):
            super().__init__()
            self.num_gemms = num_gemms
            self.in_features = in_features
            self.out_features = out_features
            self.use_bias = bias
            self.device = device
            self.dtype = dtype
            self.fuse_wgrad_accumulation = accumulate_into_main_grad
            self.single_grouped_weight = single_grouped_weight
            self.single_grouped_bias = single_grouped_bias
            self.delay_wgrad_compute = delay_wgrad_compute
            self.wgrad_store = object()
            self.scale_bias = scale_bias

        def need_backward_dw(self):
            return False

    class FakeScaledSwiGLU(torch.nn.Module):
        def __init__(self, glu_interleave_size, *, activation_recompute_in_mlp=False):
            super().__init__()
            self.glu_interleave_size = glu_interleave_size
            self.activation_recompute_in_mlp = activation_recompute_in_mlp

    class FakeScaledClampedQGeGLU(torch.nn.Module):
        def __init__(
            self,
            glu_interleave_size,
            *,
            activation_recompute_in_mlp=False,
            limit=None,
            alpha=1.702,
            glu_linear_offset=1.0,
        ):
            super().__init__()
            self.glu_interleave_size = glu_interleave_size
            self.activation_recompute_in_mlp = activation_recompute_in_mlp
            self.limit = limit
            self.alpha = alpha
            self.glu_linear_offset = glu_linear_offset

    class FakeScaledSReLU(torch.nn.Module):
        def __init__(self, *, activation_recompute_in_mlp=False):
            super().__init__()
            self.activation_recompute_in_mlp = activation_recompute_in_mlp

    class FakeScaledTanhSReLU(torch.nn.Module):
        def __init__(self, *, tanh_clamp_scale, activation_recompute_in_mlp=False):
            super().__init__()
            self.tanh_clamp_scale = tanh_clamp_scale
            self.activation_recompute_in_mlp = activation_recompute_in_mlp

    class FakeSequential(list):
        def register_forward_pre_hook(self, hook):
            self.forward_pre_hook = hook

    return (
        SimpleNamespace(
            pytorch=SimpleNamespace(
                GroupedLinear=FakeGroupedLinear,
                ops=SimpleNamespace(
                    GroupedLinear=FakeGroupedLinear,
                    ScaledSwiGLU=FakeScaledSwiGLU,
                    ScaledClampedQGeGLU=FakeScaledClampedQGeGLU,
                    ScaledSReLU=FakeScaledSReLU,
                    ScaledTanhSReLU=FakeScaledTanhSReLU,
                    Sequential=FakeSequential,
                ),
            )
        ),
        FakeGroupedLinear,
    )


@pytest.mark.parametrize(
    ("activation_func", "clamp", "offset", "expected_alpha"),
    [(quick_gelu, 3.5, 0.5, 1.702), (quick_gelu, None, 0.0, 1.702), (F.silu, 7.0, 0.0, 1.0)],
    ids=("clamped-quick-geglu", "quick-geglu", "clamped-swiglu"),
)
def test_make_fused_ops_uses_clamped_qgeglu(
    monkeypatch, activation_func, clamp, offset, expected_alpha
):
    """Pass the configured clamp and offset explicitly, including for unclamped Quick-GeGLU."""
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module._grouped_linear_kwargs = {}
    module.config = SimpleNamespace(
        moe_mlp_glu_interleave_size=4,
        delay_wgrad_compute=False,
        activation_func_clamp_value=clamp,
        activation_func_tanh_clamp_scale=None,
        glu_linear_offset=offset,
        activation_func=activation_func,
        gated_linear_unit=True,
    )
    module.activation_func = activation_func
    module.activation_recompute = True
    common = dict(
        device="cuda",
        dtype=torch.bfloat16,
        accumulate_into_main_grad=False,
        single_grouped_weight=False,
    )
    module.linear_fc1 = FakeGroupedLinear(2, 4, 8, bias=False, **common)
    module.linear_fc2 = FakeGroupedLinear(2, 8, 4, bias=False, **common)
    module.linear_fc1.weight0 = torch.nn.Parameter(torch.ones(8, 4))
    module.linear_fc1.weight1 = torch.nn.Parameter(torch.ones(8, 4))
    module.linear_fc2.weight0 = torch.nn.Parameter(torch.ones(4, 8))
    module.linear_fc2.weight1 = torch.nn.Parameter(torch.ones(4, 8))

    ops = module._make_fused_ops()

    activation = ops[1]
    assert type(activation).__name__ == "FakeScaledClampedQGeGLU"
    assert activation.glu_interleave_size == 4
    assert activation.activation_recompute_in_mlp is True
    assert activation.limit == (float("inf") if clamp is None else clamp)
    assert activation.alpha == expected_alpha
    assert activation.glu_linear_offset == offset


def test_make_scaled_activation_with_fixed_offset_te(monkeypatch):
    """Older TE can represent only the original Quick-GeGLU offset."""
    fake_te, _ = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)

    def fixed_offset_glu(*, glu_interleave_size, alpha, limit):
        return alpha, limit

    fake_te.pytorch.ops.ScaledClampedQGeGLU = fixed_offset_glu
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module.config = SimpleNamespace(
        activation_func=quick_gelu,
        gated_linear_unit=True,
        activation_func_clamp_value=7.0,
        activation_func_tanh_clamp_scale=None,
        glu_linear_offset=1.0,
        moe_mlp_glu_interleave_size=None,
    )
    assert module._make_scaled_activation() == (1.702, 7.0)
    module.config.glu_linear_offset = 0.0
    with pytest.raises(RuntimeError, match="glu_linear_offset=1"):
        module._make_scaled_activation()


def test_make_scaled_activation_requires_exact_situ_glu(monkeypatch):
    """A scaled SwiGLU alone cannot represent SiTU-GLU."""
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)
    monkeypatch.setattr(experts_module, "HAVE_TE", True)
    monkeypatch.setattr(experts_module, "is_te_min_version", lambda _: True)
    _install_fake_te_ops_modules(monkeypatch, fake_te)
    module = _make_fused_impl_support_module(
        FakeGroupedLinear,
        activation_func=F.silu,
        gated_linear_unit=True,
        activation_func_tanh_clamp_scale=2.5,
    )
    module.config.activation_func_tanh_clamp_scale_linear = 11.0
    module.config.glu_linear_offset = 0.0
    module.config.moe_mlp_glu_interleave_size = 16
    module.config.moe_megakernel_backend = "te"
    assert not module._is_fused_impl_supported()
    with pytest.raises(RuntimeError, match="ScaledSiTUGLU"):
        module._make_scaled_activation()

    def scaled_situ_glu(*, beta1, beta2, glu_interleave_size):
        return beta1, beta2, glu_interleave_size

    fake_te.pytorch.ops.ScaledSiTUGLU = scaled_situ_glu
    assert module._is_fused_impl_supported()
    assert module._make_scaled_activation() == (2.5, 11.0, 16)
    module.config.moe_megakernel_backend = None
    assert not module._is_fused_impl_supported()


def test_make_fused_ops_uses_scaled_srelu_for_weighted_squared_relu(monkeypatch):
    """squared_relu + weighted squared-ReLU fusion -> ScaledSReLU."""
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module._grouped_linear_kwargs = {}
    module.config = SimpleNamespace(
        moe_mlp_glu_interleave_size=None,
        delay_wgrad_compute=False,
        activation_func_clamp_value=None,
        activation_func_tanh_clamp_scale=None,
        activation_func=squared_relu,
        gated_linear_unit=False,
        use_fused_weighted_squared_relu=True,
    )
    module.activation_func = squared_relu
    module.activation_recompute = True
    common = dict(
        device="cuda",
        dtype=torch.bfloat16,
        accumulate_into_main_grad=False,
        single_grouped_weight=False,
    )
    module.linear_fc1 = FakeGroupedLinear(2, 4, 8, bias=False, **common)
    module.linear_fc2 = FakeGroupedLinear(2, 8, 4, bias=False, **common)
    module.linear_fc1.weight0 = torch.nn.Parameter(torch.ones(8, 4))
    module.linear_fc1.weight1 = torch.nn.Parameter(torch.ones(8, 4))
    module.linear_fc2.weight0 = torch.nn.Parameter(torch.ones(4, 8))
    module.linear_fc2.weight1 = torch.nn.Parameter(torch.ones(4, 8))

    ops = module._make_fused_ops()

    assert type(ops[1]).__name__ == "FakeScaledSReLU"
    assert ops[1].activation_recompute_in_mlp is True


def test_make_fused_ops_uses_scaled_tanh_srelu_when_clamp_is_set(monkeypatch):
    """A clamp scale selects ScaledTanhSReLU and is passed through to it."""
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module._grouped_linear_kwargs = {}
    module.config = SimpleNamespace(
        moe_mlp_glu_interleave_size=None,
        delay_wgrad_compute=False,
        activation_func_clamp_value=None,
        activation_func_tanh_clamp_scale=16.0,
        activation_func=squared_relu,
        gated_linear_unit=False,
        use_fused_weighted_squared_relu=True,
    )
    module.activation_func = squared_relu
    module.activation_recompute = True
    common = dict(
        device="cuda",
        dtype=torch.bfloat16,
        accumulate_into_main_grad=False,
        single_grouped_weight=False,
    )
    module.linear_fc1 = FakeGroupedLinear(2, 4, 8, bias=False, **common)
    module.linear_fc2 = FakeGroupedLinear(2, 8, 4, bias=False, **common)
    module.linear_fc1.weight0 = torch.nn.Parameter(torch.ones(8, 4))
    module.linear_fc1.weight1 = torch.nn.Parameter(torch.ones(8, 4))
    module.linear_fc2.weight0 = torch.nn.Parameter(torch.ones(4, 8))
    module.linear_fc2.weight1 = torch.nn.Parameter(torch.ones(4, 8))

    ops = module._make_fused_ops()

    assert type(ops[1]).__name__ == "FakeScaledTanhSReLU"
    assert ops[1].tanh_clamp_scale == 16.0
    assert ops[1].activation_recompute_in_mlp is True


def test_make_fused_ops_rejects_scaled_srelu_with_gated_linear_unit(monkeypatch):
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module._grouped_linear_kwargs = {}
    module.config = SimpleNamespace(
        moe_mlp_glu_interleave_size=None,
        delay_wgrad_compute=False,
        activation_func_clamp_value=None,
        activation_func_tanh_clamp_scale=None,
        activation_func=squared_relu,
        gated_linear_unit=True,
        use_fused_weighted_squared_relu=True,
    )
    module.activation_func = squared_relu
    common = dict(
        device="cuda",
        dtype=torch.bfloat16,
        accumulate_into_main_grad=False,
        single_grouped_weight=False,
    )
    module.linear_fc1 = FakeGroupedLinear(2, 4, 8, bias=False, **common)
    module.linear_fc2 = FakeGroupedLinear(2, 8, 4, bias=False, **common)
    module.linear_fc1.weight0 = torch.nn.Parameter(torch.ones(8, 4))
    module.linear_fc1.weight1 = torch.nn.Parameter(torch.ones(8, 4))
    module.linear_fc2.weight0 = torch.nn.Parameter(torch.ones(4, 8))
    module.linear_fc2.weight1 = torch.nn.Parameter(torch.ones(4, 8))

    with pytest.raises(RuntimeError, match="expected SwiGLU, quick_gelu"):
        module._make_fused_ops()


def _install_fake_te_ops_modules(
    monkeypatch,
    fake_te,
    *,
    include_clamped_qgeglu=True,
    include_scaled_srelu=True,
    include_scaled_tanh_srelu=False,
):
    transformer_engine = ModuleType("transformer_engine")
    pytorch = ModuleType("transformer_engine.pytorch")
    ops = ModuleType("transformer_engine.pytorch.ops")
    ops.GroupedLinear = fake_te.pytorch.GroupedLinear
    ops.ScaledSwiGLU = fake_te.pytorch.ops.ScaledSwiGLU
    if include_clamped_qgeglu:
        ops.ScaledClampedQGeGLU = fake_te.pytorch.ops.ScaledClampedQGeGLU
    if include_scaled_srelu:
        ops.ScaledSReLU = fake_te.pytorch.ops.ScaledSReLU
    if include_scaled_tanh_srelu:
        ops.ScaledTanhSReLU = fake_te.pytorch.ops.ScaledTanhSReLU
    pytorch.ops = ops
    transformer_engine.pytorch = pytorch
    monkeypatch.setitem(sys.modules, "transformer_engine", transformer_engine)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", pytorch)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.ops", ops)


def _make_fused_impl_support_module(
    FakeGroupedLinear,
    *,
    activation_func,
    gated_linear_unit,
    use_fused_weighted_squared_relu=False,
    activation_func_clamp_value=None,
    activation_func_tanh_clamp_scale=None,
):
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module.config = SimpleNamespace(
        activation_func=activation_func,
        activation_func_clamp_value=activation_func_clamp_value,
        activation_func_tanh_clamp_scale=activation_func_tanh_clamp_scale,
        moe_megakernel_backend=None,
        gated_linear_unit=gated_linear_unit,
        use_fused_weighted_squared_relu=use_fused_weighted_squared_relu,
        moe_apply_probs_on_input=False,
    )
    module.activation_func = object()
    module.tp_group = SimpleNamespace(size=lambda: 1)
    module.offload_expert_fc1 = False
    module.offload_moe_act = False
    common = dict(
        device="cuda",
        dtype=torch.bfloat16,
        accumulate_into_main_grad=False,
        single_grouped_weight=False,
    )
    module.linear_fc1 = FakeGroupedLinear(2, 4, 8, bias=False, **common)
    module.linear_fc2 = FakeGroupedLinear(2, 8, 4, bias=False, **common)
    return module


def test_is_fused_impl_supported_uses_config_activation_for_swiglu(monkeypatch):
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)
    monkeypatch.setattr(experts_module, "HAVE_TE", True)
    monkeypatch.setattr(experts_module, "is_te_min_version", lambda _: True)
    _install_fake_te_ops_modules(monkeypatch, fake_te)

    module = _make_fused_impl_support_module(
        FakeGroupedLinear, activation_func=F.silu, gated_linear_unit=True
    )

    assert module._is_fused_impl_supported() is True


def test_is_fused_impl_supported_ignores_offload_knobs(monkeypatch):
    """expert_fc1/moe_act offload must not push a fusable GroupedMLP onto the unfused path;
    the knobs are reconciled per instance in __init__ instead."""
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)
    monkeypatch.setattr(experts_module, "HAVE_TE", True)
    monkeypatch.setattr(experts_module, "is_te_min_version", lambda _: True)
    _install_fake_te_ops_modules(monkeypatch, fake_te)

    module = _make_fused_impl_support_module(
        FakeGroupedLinear, activation_func=F.silu, gated_linear_unit=True
    )
    module.offload_expert_fc1 = True
    module.offload_moe_act = True

    assert module._is_fused_impl_supported() is True


def test_is_fused_impl_supported_requires_scaled_fc2_bias(monkeypatch):
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()

    class FakeGroupedLinearWithoutScaleBias(FakeGroupedLinear):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

    fake_te.pytorch.GroupedLinear = FakeGroupedLinearWithoutScaleBias
    fake_te.pytorch.ops.GroupedLinear = FakeGroupedLinearWithoutScaleBias
    monkeypatch.setattr(experts_module, "te", fake_te)
    monkeypatch.setattr(experts_module, "HAVE_TE", True)
    monkeypatch.setattr(experts_module, "is_te_min_version", lambda _: True)
    _install_fake_te_ops_modules(monkeypatch, fake_te)

    module = _make_fused_impl_support_module(
        FakeGroupedLinearWithoutScaleBias, activation_func=F.silu, gated_linear_unit=True
    )
    module.linear_fc2.use_bias = True

    assert module._is_fused_impl_supported() is False


@pytest.mark.parametrize(
    ("te_217_or_later", "include_clamped_qgeglu", "expected"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_is_fused_impl_supported_gates_clamped_swiglu(
    monkeypatch, te_217_or_later, include_clamped_qgeglu, expected
):
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)
    monkeypatch.setattr(experts_module, "HAVE_TE", True)
    monkeypatch.setattr(
        experts_module, "is_te_min_version", lambda version: version == "2.14.0" or te_217_or_later
    )
    _install_fake_te_ops_modules(
        monkeypatch, fake_te, include_clamped_qgeglu=include_clamped_qgeglu
    )

    module = _make_fused_impl_support_module(
        FakeGroupedLinear,
        activation_func=F.silu,
        gated_linear_unit=True,
        activation_func_clamp_value=10.0,
    )

    assert module._is_fused_impl_supported() is expected


@pytest.mark.parametrize(
    ("use_fused_weighted_squared_relu", "gated_linear_unit", "expected"),
    [(True, False, True), (False, False, False), (True, True, False)],
)
def test_is_fused_impl_supported_gates_scaled_srelu_on_weighted_flag_and_non_glu(
    monkeypatch, use_fused_weighted_squared_relu, gated_linear_unit, expected
):
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)
    monkeypatch.setattr(experts_module, "HAVE_TE", True)
    monkeypatch.setattr(experts_module, "is_te_min_version", lambda _: True)
    _install_fake_te_ops_modules(monkeypatch, fake_te)

    module = _make_fused_impl_support_module(
        FakeGroupedLinear,
        activation_func=squared_relu,
        gated_linear_unit=gated_linear_unit,
        use_fused_weighted_squared_relu=use_fused_weighted_squared_relu,
    )

    assert module._is_fused_impl_supported() is expected


@pytest.mark.parametrize(
    ("activation_func", "gated_linear_unit", "te_has_tanh_srelu", "expected"),
    [
        (squared_relu, False, True, True),
        (squared_relu, False, False, False),
        (F.silu, True, True, False),
    ],
    ids=["srelu-te-has-op", "srelu-te-lacks-op", "gated-clamp-is-situ-glu"],
)
def test_is_fused_impl_supported_gates_tanh_clamp_on_te_capability(
    monkeypatch, activation_func, gated_linear_unit, te_has_tanh_srelu, expected
):
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)
    monkeypatch.setattr(experts_module, "HAVE_TE", True)
    monkeypatch.setattr(experts_module, "is_te_min_version", lambda _: True)
    _install_fake_te_ops_modules(monkeypatch, fake_te, include_scaled_tanh_srelu=te_has_tanh_srelu)

    module = _make_fused_impl_support_module(
        FakeGroupedLinear,
        activation_func=activation_func,
        gated_linear_unit=gated_linear_unit,
        use_fused_weighted_squared_relu=not gated_linear_unit,
        activation_func_tanh_clamp_scale=16.0,
    )

    assert module._is_fused_impl_supported() is expected


@pytest.mark.parametrize(
    ("tanh_clamp_scale", "te_has_tanh_srelu", "raises"),
    [(16.0, False, True), (16.0, True, False), (None, False, False)],
    ids=["clamp-te-lacks-op", "clamp-te-has-op", "unclamped"],
)
def test_require_te_tanh_clamp_support(monkeypatch, tanh_clamp_scale, te_has_tanh_srelu, raises):
    fake_te, _ = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)
    monkeypatch.setattr(experts_module, "HAVE_TE", True)
    _install_fake_te_ops_modules(monkeypatch, fake_te, include_scaled_tanh_srelu=te_has_tanh_srelu)

    config = SimpleNamespace(
        activation_func_tanh_clamp_scale=tanh_clamp_scale, gated_linear_unit=False
    )
    if raises:
        with pytest.raises(RuntimeError, match="ScaledTanhSReLU"):
            experts_module._require_te_tanh_clamp_support(config)
    else:
        experts_module._require_te_tanh_clamp_support(config)


def test_is_fused_impl_supported_requires_scaled_srelu_op(monkeypatch):
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)
    monkeypatch.setattr(experts_module, "HAVE_TE", True)
    monkeypatch.setattr(experts_module, "is_te_min_version", lambda _: True)
    _install_fake_te_ops_modules(monkeypatch, fake_te, include_scaled_srelu=False)

    module = _make_fused_impl_support_module(
        FakeGroupedLinear,
        activation_func=squared_relu,
        gated_linear_unit=False,
        use_fused_weighted_squared_relu=True,
    )

    assert module._is_fused_impl_supported() is False


def test_make_fused_ops_attaches_single_grouped_bias_for_fc1(monkeypatch):
    """single_grouped_bias=True → bias attached as `bias` (not `bias{idx}`)."""
    fake_te, FakeGroupedLinear = _make_fake_te_namespace()
    monkeypatch.setattr(experts_module, "te", fake_te)

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module._grouped_linear_kwargs = {}
    module.config = SimpleNamespace(
        moe_mlp_glu_interleave_size=2,
        delay_wgrad_compute=False,
        activation_func_clamp_value=None,
        activation_func_tanh_clamp_scale=None,
        activation_func=F.silu,
        gated_linear_unit=True,
    )
    module.activation_func = F.silu
    common = dict(device="cuda", dtype=torch.bfloat16, accumulate_into_main_grad=False)
    # FC1 stores bias as a single grouped tensor; weights still per-GEMM.
    module.linear_fc1 = FakeGroupedLinear(
        2, 4, 8, bias=True, single_grouped_weight=False, single_grouped_bias=True, **common
    )
    module.linear_fc2 = FakeGroupedLinear(
        2, 8, 4, bias=False, single_grouped_weight=False, single_grouped_bias=False, **common
    )
    module.linear_fc1.weight0 = torch.nn.Parameter(torch.ones(8, 4))
    module.linear_fc1.weight1 = torch.nn.Parameter(torch.ones(8, 4))
    module.linear_fc1.bias = torch.nn.Parameter(torch.zeros(2, 8))
    module.linear_fc2.weight0 = torch.nn.Parameter(torch.ones(4, 8))
    module.linear_fc2.weight1 = torch.nn.Parameter(torch.ones(4, 8))

    ops = module._make_fused_ops()

    assert ops[0].weight0 is module.linear_fc1.weight0
    assert ops[0].weight1 is module.linear_fc1.weight1
    assert ops[0].bias is module.linear_fc1.bias
    assert ops[0].bias0 is None
    assert ops[0].bias1 is None
    fc1_named_params = dict(ops[0].named_parameters())
    assert fc1_named_params["bias"] is module.linear_fc1.bias
    assert "bias0" not in fc1_named_params
    assert "bias1" not in fc1_named_params


def test_backward_dw_dispatches_fused_children_in_fc2_then_fc1_order():
    """delay_wgrad_compute=True (via wrapper) → backward_dw calls fused [2] then [0],
    then triggers the wrapper-side wgrad/reduce hooks (PR 4311) so DDP's reduce-scatter
    fires on the original linear_fc1/fc2 modules."""

    class _Recorder:
        def __init__(self, label):
            self.label = label
            self.calls = []

        def backward_dw(self):
            self.calls.append("backward_dw")

    class _FakeWrapper:
        def __init__(self, label):
            self.label = label
            self.delay_wgrad_compute = True
            self.backward_dw_calls = 0
            self.trigger_calls = 0

        def backward_dw(self):
            self.backward_dw_calls += 1

        def _trigger_wgrad_accumulation_and_reduce_hooks(self):
            self.trigger_calls += 1

    class _FakeSequential:
        def __init__(self, children):
            self._children = children

        def children(self):
            return iter(self._children)

    fc1_op = _Recorder("fc1")
    activation_op = _Recorder("activation")
    fc2_op = _Recorder("fc2")
    fake_seq = _FakeSequential([fc1_op, activation_op, fc2_op])

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module._with_fused_impl = True
    module._fused_ops = (fake_seq,)
    module.linear_fc1 = _FakeWrapper("fc1_wrapper")
    module.linear_fc2 = _FakeWrapper("fc2_wrapper")
    module.config = SimpleNamespace(delay_wgrad_compute=False)  # config flag is irrelevant

    module.backward_dw()

    assert fc2_op.calls == ["backward_dw"]
    assert fc1_op.calls == ["backward_dw"]
    assert activation_op.calls == [], "activation op must not be invoked"
    assert module.linear_fc1.backward_dw_calls == 0, "wrapper backward_dw must be skipped"
    assert module.linear_fc2.backward_dw_calls == 0
    # PR 4311: DDP reduce-scatter hooks live on the original wrappers and must be triggered
    # explicitly because the fused path's backward_dw runs on the new GroupedLinear instances.
    assert module.linear_fc2.trigger_calls == 1
    assert module.linear_fc1.trigger_calls == 1


def test_backward_dw_falls_back_to_wrappers_when_delay_wgrad_off():
    """delay_wgrad_compute=False on wrappers → use the original wrapper backward_dw path."""

    class _FakeWrapper:
        def __init__(self):
            self.delay_wgrad_compute = False
            self.backward_dw_calls = 0

        def backward_dw(self):
            self.backward_dw_calls += 1

    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module._with_fused_impl = True
    module._fused_ops = None
    module.linear_fc1 = _FakeWrapper()
    module.linear_fc2 = _FakeWrapper()
    module.config = SimpleNamespace(delay_wgrad_compute=False)

    module.backward_dw()

    assert module.linear_fc1.backward_dw_calls == 1
    assert module.linear_fc2.backward_dw_calls == 1


@pytest.mark.skipif(
    not is_te_min_version("1.9.0.dev0"),
    reason="TE Grouped MLP is only supported in TE 1.9.0.dev0 and later.",
)
class TestTEGroupedMLP:

    def setup_method(self, method, use_cpu_initialization=False, swiglu=True):
        Utils.initialize_model_parallel(1, 1)
        num_layers = 1
        self.hidden_size = 16
        self.num_experts = 2
        self.gated_linear_unit = swiglu
        self.activation_func = F.silu if swiglu else F.gelu
        self.use_cpu_initialization = use_cpu_initialization

        tf_config = TransformerConfig(
            num_layers=num_layers,
            hidden_size=self.hidden_size,
            num_attention_heads=4,
            num_moe_experts=self.num_experts,
            use_cpu_initialization=self.use_cpu_initialization,
            add_bias_linear=False,
            gated_linear_unit=self.gated_linear_unit,
            activation_func=self.activation_func,
            bias_activation_fusion=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            moe_router_load_balancing_type="sinkhorn",
            moe_router_topk=1,
            moe_token_dispatcher_type="alltoall",
        )

        self.fc1_ffn_hidden_size = tf_config.ffn_hidden_size
        self.fc2_ffn_hidden_size = tf_config.ffn_hidden_size
        # If using swiglu double the output width, see https://arxiv.org/pdf/2002.05202.pdf
        if self.gated_linear_unit:
            self.fc1_ffn_hidden_size *= 2

        ## Vanilla sequential GEMM
        # Set random seed for reproducability
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        sequential_submodules = get_submodules(
            get_gpt_layer_local_submodules(self.num_experts, moe_grouped_gemm=False).mlp
        )
        assert isinstance(sequential_submodules, MoESubmodules)
        self.sequential_mlp = MoELayer(tf_config, sequential_submodules)

        self.args = parse_args(ignore_unknown_args=True)
        self.args.bf16 = True
        # Bias is not supported in grouped gemm currently, thus we disable the
        # bias in the linear layer.
        self.args.add_bias_linear = False
        self.sequential_mlp = Float16Module(self.sequential_mlp.config, self.sequential_mlp).module

        ## Grouped GEMM
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        tf_config.moe_grouped_gemm = True
        grouped_submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                self.num_experts, moe_grouped_gemm=True
            ).mlp
        )
        assert isinstance(grouped_submodules, MoESubmodules)
        self.grouped_mlp = MoELayer(tf_config, grouped_submodules)
        assert isinstance(self.grouped_mlp.experts, TEGroupedMLP)
        self.grouped_mlp = Float16Module(self.grouped_mlp.config, self.grouped_mlp).module

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    def test_constructor(self):
        assert isinstance(self.sequential_mlp, MoELayer)
        assert isinstance(self.grouped_mlp, MoELayer)

        num_weights_smm = sum([p.numel() for p in self.sequential_mlp.parameters()])
        num_weights_gmm = sum([p.numel() for p in self.grouped_mlp.parameters()])

        # For the same hyper-parm model configs except the `moe_grouped_gemm`,
        # GroupedGEMM and sequential GEMMs should hold the same number of parms.
        assert num_weights_smm == num_weights_gmm
        # expected num weights: router linear weights+bias + MLP weights(no bias) of all experts
        expected_num_weights = (
            self.hidden_size * self.num_experts
            + self.hidden_size
            * (self.fc1_ffn_hidden_size + self.fc2_ffn_hidden_size)
            * self.num_experts
        )
        assert num_weights_smm == expected_num_weights

        assert torch.equal(self.sequential_mlp.router.weight, self.grouped_mlp.router.weight)

        # weights of linear_fc1: [fc1_ffn_hidden_size, hidden_size]
        # weights of linear_fc2: [hidden_size, fc2_ffn_hidden_size]
        for i in range(self.num_experts):
            assert getattr(self.grouped_mlp.experts.linear_fc1, f"weight{i}").shape == (
                self.fc1_ffn_hidden_size,
                self.hidden_size,
            )
            assert getattr(self.grouped_mlp.experts.linear_fc2, f"weight{i}").shape == (
                self.hidden_size,
                self.fc2_ffn_hidden_size,
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    def test_gpu_forward_backward(self):
        self.sequential_mlp.cuda()
        self.grouped_mlp.cuda()
        # Copy the weights to ensure the same init value
        with torch.no_grad():
            for i in range(self.num_experts):
                self.sequential_mlp.experts.local_experts[i].linear_fc1.weight.copy_(
                    getattr(self.grouped_mlp.experts.linear_fc1, f"weight{i}")
                )
                self.sequential_mlp.experts.local_experts[i].linear_fc2.weight.copy_(
                    getattr(self.grouped_mlp.experts.linear_fc2, f"weight{i}")
                )
        # [sequence length, batch size, hidden size]
        seq_len = 32
        batch_size = 2
        hidden_states = torch.rand(
            (seq_len, batch_size, self.hidden_size),
            dtype=torch.bfloat16,
            device="cuda",
            requires_grad=True,
        )
        hidden_states.retain_grad()

        output_smm, _ = self.sequential_mlp(hidden_states)
        output_smm.mean().backward()
        smm_results = [output_smm, hidden_states.grad]
        for i in range(self.num_experts):
            smm_results.append(self.sequential_mlp.experts.local_experts[i].linear_fc1.weight.grad)
            smm_results.append(self.sequential_mlp.experts.local_experts[i].linear_fc2.weight.grad)

        hidden_states.grad = None
        output_gmm, _ = self.grouped_mlp(hidden_states)
        output_gmm.mean().backward()
        gmm_results = [output_gmm, hidden_states.grad]
        for i in range(self.num_experts):
            gmm_results.append(getattr(self.grouped_mlp.experts.linear_fc1, f"weight{i}").grad)
            gmm_results.append(getattr(self.grouped_mlp.experts.linear_fc2, f"weight{i}").grad)

        for smm_result, gmm_result in zip(smm_results, gmm_results):
            torch.testing.assert_close(smm_result, gmm_result)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    def test_gpu_forward_backward_with_no_tokens_allocated(self):
        """Test the case when no token is allocated for groupedGEMM kernels."""
        self.grouped_mlp.cuda()
        num_allocated_tokens = 0
        tokens_per_expert = torch.zeros(self.num_experts, dtype=torch.int32)
        hidden_states = torch.rand((num_allocated_tokens, self.hidden_size), dtype=torch.bfloat16)
        hidden_states = hidden_states.cuda()
        probs = torch.rand((num_allocated_tokens,), dtype=torch.float32)
        probs = probs.cuda()
        output, _ = self.grouped_mlp.experts(
            hidden_states, tokens_per_expert=tokens_per_expert, permuted_probs=probs
        )
        assert torch.equal(output, torch.zeros_like(output))
        assert output.shape == (num_allocated_tokens, self.hidden_size)

        output.mean().backward()
        for i in range(self.num_experts):
            assert getattr(self.grouped_mlp.experts.linear_fc1, f"weight{i}").grad is not None
            assert getattr(self.grouped_mlp.experts.linear_fc2, f"weight{i}").grad is not None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    def test_gpu_unweighted_forward_backward_matches_unit_probs(self):
        """permuted_probs=None is bitwise the multiply by FP32 ones and the cast back it skips."""
        self.grouped_mlp.cuda()
        experts = self.grouped_mlp.experts
        num_tokens = 64
        tokens_per_expert = torch.tensor([24, 40], dtype=torch.int32)
        hidden_states = torch.rand(
            (num_tokens, self.hidden_size), dtype=torch.bfloat16, device="cuda"
        )
        unit_probs = torch.ones(num_tokens, dtype=torch.float32, device="cuda")

        results = []
        for permuted_probs in (unit_probs, None):
            experts.zero_grad()
            hidden = hidden_states.clone().requires_grad_()
            output, _ = experts(
                hidden, tokens_per_expert=tokens_per_expert, permuted_probs=permuted_probs
            )
            output.float().square().sum().backward()
            grads = [param.grad.clone() for param in experts.parameters()]
            results.append([output, hidden.grad, *grads])

        weighted, unweighted = results
        assert len(weighted) > 2
        for weighted_result, unweighted_result in zip(weighted, unweighted):
            assert torch.equal(weighted_result, unweighted_result)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    def test_gpu_make_fused_ops_constructs_with_real_te(self):
        """Verify `_make_fused_ops` builds a working TE op-fuser pipeline.

        Regression guard for the `device="meta"` shell + weight-reattachment
        sequence — a TE-side change that allocates state in the constructor
        would break this without any of the mock-based unit tests catching it.
        """
        try:
            from transformer_engine.pytorch.ops import GroupedLinear, ScaledSwiGLU
        except ImportError:
            pytest.skip("TE op fuser API not available")
        import inspect

        if "single_grouped_weight" not in inspect.signature(GroupedLinear.__init__).parameters:
            pytest.skip(
                "Installed TE op fuser GroupedLinear lacks `single_grouped_weight` kwarg; "
                "_make_fused_ops requires a TE build that exposes it."
            )

        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(1, 1)

        tf_config = TransformerConfig(
            num_layers=1,
            hidden_size=self.hidden_size,
            num_attention_heads=4,
            num_moe_experts=self.num_experts,
            use_cpu_initialization=False,
            add_bias_linear=False,
            gated_linear_unit=True,
            activation_func=F.silu,
            bias_activation_fusion=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            moe_router_load_balancing_type="sinkhorn",
            moe_router_topk=1,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=True,
            use_transformer_engine_op_fuser=True,
        )
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                self.num_experts, moe_grouped_gemm=True
            ).mlp
        )
        assert isinstance(submodules, MoESubmodules)
        layer = MoELayer(tf_config, submodules)
        layer = Float16Module(layer.config, layer).module
        layer.cuda()
        experts = layer.experts
        assert isinstance(experts, TEGroupedMLP)
        assert experts._with_fused_impl

        ops = experts._make_fused_ops()

        assert len(ops) == 3
        assert isinstance(ops[0], GroupedLinear)
        assert isinstance(ops[1], ScaledSwiGLU)
        assert isinstance(ops[2], GroupedLinear)
        # Weights of the wrapper ops must alias the underlying GroupedLinear
        # parameters so optimizer updates are visible to the fused path.
        for idx in range(experts.linear_fc1.num_gemms):
            if not getattr(experts.linear_fc1, "single_grouped_weight", False):
                assert getattr(ops[0], f"weight{idx}") is getattr(
                    experts.linear_fc1, f"weight{idx}"
                )
        for idx in range(experts.linear_fc2.num_gemms):
            if not getattr(experts.linear_fc2, "single_grouped_weight", False):
                assert getattr(ops[2], f"weight{idx}") is getattr(
                    experts.linear_fc2, f"weight{idx}"
                )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.launch_on_gb200
    def test_gpu_split_alignment_enables_fusion_without_env(self, monkeypatch):
        """Explicit split alignment enables the real fused kernels without the legacy env var."""
        import inspect

        import transformer_engine.pytorch as te

        try:
            from transformer_engine.pytorch.ops import GroupedLinear
        except ImportError:
            pytest.skip("TE op fuser API not available")
        if "split_alignment" not in inspect.signature(GroupedLinear).parameters:
            pytest.skip("Installed TE op fuser GroupedLinear lacks split_alignment")
        monkeypatch.delenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", raising=False)

        mxfp8_available, reason = te.is_mxfp8_available(return_reason=True)
        if not mxfp8_available:
            pytest.skip(reason)
        fused_cls = te.ops.fused.GroupedMLP_CuTeGEMMGLU
        if not fused_cls.is_supported():
            pytest.skip("Fused grouped MLP requires supported GPU and cuDNN frontend kernels")

        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            ffn_hidden_size=256,
            num_attention_heads=4,
            num_moe_experts=self.num_experts,
            add_bias_linear=False,
            gated_linear_unit=True,
            activation_func=F.silu,
            bias_activation_fusion=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            moe_router_load_balancing_type="sinkhorn",
            moe_router_topk=1,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=True,
            use_transformer_engine_op_fuser=True,
            moe_mlp_glu_interleave_size=32,
            fp8="e4m3",
            fp8_recipe="mxfp8",
        )
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                self.num_experts, moe_grouped_gemm=True
            ).mlp
        )
        with get_fp8_context(config, is_init=True):
            layer = MoELayer(config, submodules)
        experts = layer.experts.cuda()
        tokens_per_expert = torch.full((self.num_experts,), 256, dtype=torch.long, device="cuda")
        hidden = torch.randn(
            (256 * self.num_experts, config.hidden_size),
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        probs = torch.rand(hidden.size(0), device="cuda", dtype=torch.float32, requires_grad=True)
        with get_fp8_context(config):
            output, _ = experts(hidden, tokens_per_expert, probs)
        output.backward(torch.randn_like(output))

        (sequential,) = experts._fused_ops
        assert sequential[0].split_alignment == 256
        assert sequential[2].split_alignment == 256
        (fuser,) = sequential._module_groups
        assert len(fuser._forward_ops) == 1
        assert len(fuser._backward_ops) == 1
        assert isinstance(fuser._forward_ops[0][0], fused_cls)
        assert fuser._backward_ops[0][0] is fuser._forward_ops[0][0]
        assert torch.isfinite(output).all()
        for tensor in (hidden, probs, *experts.parameters()):
            assert tensor.grad is not None
            assert torch.isfinite(tensor.grad).all()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.parametrize("override_pattern", (None, "*experts*", "*linear_fc1", "*linear_fc2"))
    def test_gpu_precision_override_is_resolved_without_disabling_ops(self, override_pattern):
        """Resolve per-linear overrides while leaving execution precision to forward.

        Matching BF16 overrides can use TE basic operations. Different FC1/FC2 overrides
        are rejected at execution, as covered by the fused-forward precision tests.
        """
        try:
            from transformer_engine.pytorch.ops import GroupedLinear
        except ImportError:
            pytest.skip("TE op fuser API not available")

        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(1, 1)

        quant_recipe = None
        if override_pattern is not None:
            quant_recipe = RecipeConfig.from_config_dict(
                {
                    "configs": {
                        "high_precision": {
                            "transformer_engine_config_type": "TEQuantizationParams",
                            "training_recipe": {},
                        }
                    },
                    "matchers": {
                        "experts_high_precision": {
                            "type": "glob",
                            "enabled": True,
                            "pattern": override_pattern,
                            "config": "high_precision",
                        }
                    },
                }
            )

        tf_config = TransformerConfig(
            num_layers=1,
            hidden_size=self.hidden_size,
            num_attention_heads=4,
            num_moe_experts=self.num_experts,
            use_cpu_initialization=False,
            add_bias_linear=False,
            gated_linear_unit=True,
            activation_func=F.silu,
            bias_activation_fusion=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            moe_router_load_balancing_type="sinkhorn",
            moe_router_topk=1,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=True,
            use_transformer_engine_op_fuser=True,
            quant_recipe=quant_recipe,
        )
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                self.num_experts, moe_grouped_gemm=True
            ).mlp
        )
        # The override is resolved by module path, so the layer needs its name populated.
        layer = MoELayer(tf_config, submodules, name="mlp")
        layer = Float16Module(layer.config, layer).module
        layer.cuda()
        experts = layer.experts
        assert isinstance(experts, TEGroupedMLP)

        assert experts._with_fused_impl
        for name, linear in (
            ("linear_fc1", experts.linear_fc1),
            ("linear_fc2", experts.linear_fc2),
        ):
            overridden = override_pattern in ("*experts*", f"*{name}")
            assert linear.will_execute_quantized(True) is not overridden

    @staticmethod
    def _mxfp8_override_recipe(pattern):
        """A te-precision-config recipe keeping `pattern` quantized, but with MXFP8."""
        return RecipeConfig.from_config_dict(
            {
                "configs": {
                    "mxfp8": {
                        "transformer_engine_config_type": "TEQuantizationParams",
                        "training_recipe": {"fp8_quantization_recipe": "mxfp8"},
                    }
                },
                "matchers": {
                    "experts_mxfp8": {
                        "type": "glob",
                        "enabled": True,
                        "pattern": pattern,
                        "config": "mxfp8",
                    }
                },
            }
        )

    def _build_quantized_override_layer(self, quant_recipe, *, hidden, ffn):
        """Build the weighted squared-ReLU expert path with MXFP8-compatible dimensions."""
        tf_config = TransformerConfig(
            num_layers=1,
            hidden_size=hidden,
            ffn_hidden_size=ffn,
            num_attention_heads=4,
            num_moe_experts=self.num_experts,
            use_cpu_initialization=False,
            add_bias_linear=False,
            gated_linear_unit=False,
            activation_func=squared_relu,
            use_fused_weighted_squared_relu=True,
            bias_activation_fusion=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            moe_router_load_balancing_type="sinkhorn",
            moe_router_topk=1,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=True,
            use_transformer_engine_op_fuser=True,
            quant_recipe=quant_recipe,
        )
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                self.num_experts, moe_grouped_gemm=True
            ).mlp
        )
        # The override is resolved by module path, so the layer needs its name populated.
        layer = MoELayer(tf_config, submodules, name="mlp")
        layer = Float16Module(layer.config, layer).module
        return layer.cuda()

    def _skip_unless_quantized_override_testable(self):
        try:
            import transformer_engine.pytorch as te
            from transformer_engine.pytorch.ops import GroupedLinear  # noqa: F401
        except ImportError:
            pytest.skip("TE op fuser API not available")
        for probe in (te.is_mxfp8_available, te.is_nvfp4_available):
            available, reason = probe(return_reason=True)
            if not available:
                pytest.skip(reason)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.launch_on_gb200
    def test_gpu_quantized_precision_override_runs_fused_with_module_recipe(
        self, monkeypatch, request
    ):
        """MXFP8 experts under NVFP4 autocast match a global-MXFP8 reference exactly.

        Check the recipe at the real TE sequence boundary, its selected fused kernel and
        quantizers, and the resulting output and gradients.
        """
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import MXFP8BlockScaling, NVFP4BlockScaling
        from transformer_engine.pytorch import MXFP8Quantizer
        from transformer_engine.pytorch.quantization import FP8GlobalStateManager

        self._skip_unless_quantized_override_testable()
        request.getfixturevalue("require_te_fused_srelu_mlp")
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(1, 1)
        hidden, ffn = 128, 256

        overridden = self._build_quantized_override_layer(
            self._mxfp8_override_recipe("*experts*"), hidden=hidden, ffn=ffn
        )
        reference = self._build_quantized_override_layer(None, hidden=hidden, ffn=ffn)
        self._copy_params(dst=reference, src=overridden)
        for layer in (overridden, reference):
            assert isinstance(layer.experts, TEGroupedMLP)
            assert layer.experts._with_fused_impl, "a quantized override must retain TE ops"

        def record_execution_recipe(experts):
            contexts = []
            make_ops = experts._make_fused_ops

            def record_context(_ops, _inputs):
                contexts.append(
                    (
                        FP8GlobalStateManager.is_fp8_enabled(),
                        type(FP8GlobalStateManager.get_fp8_recipe()),
                    )
                )

            def make_ops_with_precision_probe():
                ops = make_ops()
                ops.register_forward_pre_hook(record_context)
                return ops

            monkeypatch.setattr(experts, "_make_fused_ops", make_ops_with_precision_probe)
            return contexts

        override_contexts = record_execution_recipe(overridden.experts)
        reference_contexts = record_execution_recipe(reference.experts)
        torch.manual_seed(1234)
        hidden_states = torch.randn((64, 2, hidden), dtype=torch.bfloat16, device="cuda")

        def run(layer, recipe):
            x = hidden_states.clone().requires_grad_(True)
            with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                out, _ = layer(x)
                assert FP8GlobalStateManager.is_fp8_enabled()
                assert FP8GlobalStateManager.get_fp8_recipe() is recipe
            out.float().sum().backward()
            grads = [p.grad.detach().clone() for p in layer.experts.parameters()]
            return out.detach(), x.grad.detach(), grads

        out, dx, grads = run(overridden, NVFP4BlockScaling())
        ref_out, ref_dx, ref_grads = run(reference, MXFP8BlockScaling())
        assert override_contexts == [(True, MXFP8BlockScaling)]
        assert reference_contexts == [(True, MXFP8BlockScaling)]
        for layer in (overridden, reference):
            self._assert_fused_op_selected(layer.experts)

        # The overridden fused op quantized with MXFP8, not the ambient NVFP4.
        (sequential,) = overridden.experts._fused_ops
        fused_op = sequential._module_groups[0]._forward_ops[0][0]
        for fc in (fused_op.basic_ops[0], fused_op.basic_ops[-1]):
            assert isinstance(fc.get_quantizer("forward", 1), MXFP8Quantizer)
        torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
        torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)
        assert len(grads) == len(ref_grads)
        for got, want in zip(grads, ref_grads):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.launch_on_gb200
    def test_gpu_quantized_precision_override_must_cover_fc1_and_fc2(self):
        """The TE sequence rejects a quantized override matching only one of its linears."""
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import NVFP4BlockScaling

        self._skip_unless_quantized_override_testable()
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(1, 1)

        layer = self._build_quantized_override_layer(
            self._mxfp8_override_recipe("*linear_fc2"), hidden=128, ffn=256
        )
        assert layer.experts._with_fused_impl
        x = torch.randn((64, 2, 128), dtype=torch.bfloat16, device="cuda")
        with te.fp8_autocast(enabled=True, fp8_recipe=NVFP4BlockScaling()):
            with pytest.raises(ValueError, match="same precision override"):
                layer(x)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.parametrize(
        "use_op_fuser,offload_modules",
        [
            (False, ["expert_fc1", "moe_act"]),
            (False, ["moe_act"]),
            (True, ["expert_fc1", "moe_act"]),
            (True, ["fused_group_mlp"]),
            (True, ["moe_act"]),
        ],
        ids=("module_both", "module_partial", "ops_both", "ops_fused", "ops_partial"),
    )
    @pytest.mark.parametrize("override_pattern", (None, "*experts*"), ids=("inherit", "bf16"))
    def test_gpu_offload_knobs_follow_the_experts_path(
        self, override_pattern, offload_modules, use_op_fuser
    ):
        """'fused_group_mlp' and 'expert_fc1' + 'moe_act' are equivalent spellings; each
        GroupedMLP maps whichever is given onto its own path. A fused instance offloads the
        block input (a partial 'expert_fc1'/'moe_act' selection is widened to that, with a
        warning), an unfused instance offloads the fc1 and activation inputs. Listing the
        unfused knobs or selecting BF16 must not force fusable experts onto the unfused path.
        """
        try:
            from transformer_engine.pytorch.ops import GroupedLinear  # noqa: F401
        except ImportError:
            pytest.skip("TE op fuser API not available")

        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(1, 1)

        quant_recipe = None
        if override_pattern is not None:
            quant_recipe = RecipeConfig.from_config_dict(
                {
                    "configs": {
                        "high_precision": {
                            "transformer_engine_config_type": "TEQuantizationParams",
                            "training_recipe": {},
                        }
                    },
                    "matchers": {
                        "experts_high_precision": {
                            "type": "glob",
                            "enabled": True,
                            "pattern": override_pattern,
                            "config": "high_precision",
                        }
                    },
                }
            )

        tf_config = TransformerConfig(
            num_layers=1,
            hidden_size=self.hidden_size,
            num_attention_heads=4,
            num_moe_experts=self.num_experts,
            use_cpu_initialization=False,
            add_bias_linear=False,
            gated_linear_unit=True,
            activation_func=F.silu,
            bias_activation_fusion=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            moe_router_load_balancing_type="sinkhorn",
            moe_router_topk=1,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=True,
            use_transformer_engine_op_fuser=use_op_fuser,
            quant_recipe=quant_recipe,
            fine_grained_activation_offloading=True,
            offload_modules=offload_modules,
        )
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                self.num_experts, moe_grouped_gemm=True
            ).mlp
        )
        fused_instance = use_op_fuser
        partial = offload_modules == ["moe_act"]
        if fused_instance and partial:
            with pytest.warns(UserWarning, match=r"partial 'expert_fc1' or 'moe_act' selection"):
                layer = MoELayer(tf_config, submodules, name="mlp")
        else:
            import warnings as _warnings

            with _warnings.catch_warnings():
                _warnings.simplefilter("error", UserWarning)
                layer = MoELayer(tf_config, submodules, name="mlp")
        experts = layer.experts
        assert isinstance(experts, TEGroupedMLP)

        if fused_instance:
            assert experts._with_fused_impl
            assert experts._is_fused_impl_supported()
            assert experts.offload_fused_group_mlp
            assert not experts.offload_expert_fc1
            assert not experts.offload_moe_act
        else:
            assert not experts._with_fused_impl
            assert not experts.offload_fused_group_mlp
            assert experts.offload_expert_fc1 == (not partial)
            assert experts.offload_moe_act

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.parametrize("single_grouped_bias", (False, True))
    def test_gpu_fused_path_scales_fc2_bias(self, monkeypatch, single_grouped_bias):
        """FC2 bias and its gradients must use the per-token router probability."""
        try:
            from transformer_engine.pytorch.ops import GroupedLinear
        except ImportError:
            pytest.skip("TE op fuser API not available")
        import inspect

        if "scale_bias" not in inspect.signature(GroupedLinear.__init__).parameters:
            pytest.skip("Installed TE op fuser GroupedLinear lacks `scale_bias` support")
        if single_grouped_bias and te_reads_legacy_grouped_env():
            monkeypatch.setenv("NVTE_GROUPED_LINEAR_SINGLE_PARAM", "1")

        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(1, 1)

        tf_config = TransformerConfig(
            num_layers=1,
            hidden_size=self.hidden_size,
            num_attention_heads=4,
            num_moe_experts=self.num_experts,
            use_cpu_initialization=False,
            add_bias_linear=True,
            gated_linear_unit=True,
            activation_func=F.silu,
            bias_activation_fusion=False,
            bias_dropout_fusion=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            moe_router_load_balancing_type="sinkhorn",
            moe_router_topk=1,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=True,
            use_transformer_engine_op_fuser=True,
            moe_single_grouped_bias=single_grouped_bias,
        )
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                self.num_experts, moe_grouped_gemm=True
            ).mlp
        )
        layer = MoELayer(tf_config, submodules)
        layer = Float16Module(layer.config, layer).module
        layer.cuda()
        experts = layer.experts
        assert isinstance(experts, TEGroupedMLP)

        with torch.no_grad():
            for linear in (experts.linear_fc1, experts.linear_fc2):
                for expert_idx in range(self.num_experts):
                    getattr(linear, f"weight{expert_idx}").zero_()
                    if not single_grouped_bias:
                        getattr(linear, f"bias{expert_idx}").zero_()
                if single_grouped_bias:
                    linear.bias.rowwise_data.zero_()
            if single_grouped_bias:
                packed_fc2_bias = experts.linear_fc2.bias.rowwise_data.view(
                    self.num_experts, self.hidden_size
                )
                packed_fc2_bias[0].fill_(2.0)
                packed_fc2_bias[1].fill_(4.0)
            else:
                experts.linear_fc2.bias0.fill_(2.0)
                experts.linear_fc2.bias1.fill_(4.0)

        hidden_states = torch.zeros(
            3, self.hidden_size, dtype=torch.bfloat16, device="cuda", requires_grad=True
        )
        tokens_per_expert = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
        probs = torch.tensor(
            [0.25, 0.5, 0.125], dtype=torch.bfloat16, device="cuda", requires_grad=True
        )

        output, _ = experts(hidden_states, tokens_per_expert, probs)
        expected_output = torch.cat(
            (
                probs[:2, None] * torch.full_like(output[:2], 2.0),
                probs[2:, None] * torch.full_like(output[2:], 4.0),
            )
        )
        torch.testing.assert_close(output, expected_output)

        output.sum().backward()
        expected_prob_grad = (
            torch.tensor([2.0, 2.0, 4.0], dtype=torch.bfloat16, device="cuda") * self.hidden_size
        )
        torch.testing.assert_close(probs.grad, expected_prob_grad)
        if single_grouped_bias:
            assert experts.linear_fc2.bias.grad is not None
            packed_dbias = experts.linear_fc2.bias.grad.view(self.num_experts, self.hidden_size)
            torch.testing.assert_close(
                packed_dbias[0], torch.ones_like(packed_dbias[0]) * probs[:2].detach().sum()
            )
            torch.testing.assert_close(
                packed_dbias[1], torch.ones_like(packed_dbias[1]) * probs[2:].detach().sum()
            )
            assert experts._fused_ops[0][2].bias is experts.linear_fc2.bias
        else:
            torch.testing.assert_close(
                experts.linear_fc2.bias0.grad,
                torch.ones_like(experts.linear_fc2.bias0) * probs[:2].detach().sum(),
            )
            torch.testing.assert_close(
                experts.linear_fc2.bias1.grad,
                torch.ones_like(experts.linear_fc2.bias1) * probs[2:].detach().sum(),
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.parametrize("use_op_fuser", (False, True), ids=("module", "op-fuser"))
    @pytest.mark.parametrize(
        "single_grouped_weight,single_grouped_bias",
        ((True, False), (False, True), (True, True)),
        ids=("single-weight", "single-bias", "single-weight-and-bias"),
    )
    def test_gpu_single_grouped_parent_gradient_parity(
        self, monkeypatch, use_op_fuser, single_grouped_weight, single_grouped_bias
    ):
        """Single grouped parents must receive the same gradients as discrete parameters.

        This is an integration test over the real MCore TEGroupedMLP wrapper. It covers both
        gradient ownership mechanisms:

        * the module path returns the packed FC2 bias to ``_apply_packed_bias``, where normal
          PyTorch autograd must update the registered grouped parent;
        * the op-fuser path reattaches the same wrapper parameters to TE op shells, whose custom
          backward must return packed wgrad/dbias in the corresponding parent slots.

        Comparing gradients directly is intentional. A forward or dgrad-only check would not
        catch a disconnected grouped parent that the optimizer can never update.
        """
        try:
            from transformer_engine.pytorch.module import GroupedLinear as ModuleGroupedLinear
            from transformer_engine.pytorch.ops import GroupedLinear as OpGroupedLinear
        except ImportError:
            pytest.skip("Required TE GroupedLinear APIs are not available")
        import inspect

        module_parameters = inspect.signature(ModuleGroupedLinear.__init__).parameters
        op_parameters = inspect.signature(OpGroupedLinear.__init__).parameters
        if (
            "use_grouped_tensor" not in module_parameters
            or "single_grouped_bias" not in module_parameters
            or "single_grouped_bias" not in op_parameters
        ):
            pytest.skip("Installed TE lacks native single grouped bias support")

        if te_reads_legacy_grouped_env():
            monkeypatch.setenv("NVTE_GROUPED_LINEAR_SINGLE_PARAM", "1")

        def build_experts(single_weight, single_bias):
            config = TransformerConfig(
                num_layers=1,
                hidden_size=self.hidden_size,
                num_attention_heads=4,
                num_moe_experts=self.num_experts,
                use_cpu_initialization=False,
                add_bias_linear=True,
                gated_linear_unit=True,
                activation_func=F.silu,
                bias_activation_fusion=False,
                bias_dropout_fusion=False,
                bf16=True,
                params_dtype=torch.bfloat16,
                moe_router_load_balancing_type="sinkhorn",
                moe_router_topk=1,
                moe_token_dispatcher_type="alltoall",
                moe_grouped_gemm=True,
                moe_use_grouped_tensor=True,
                use_transformer_engine_op_fuser=use_op_fuser,
                moe_single_grouped_weight=single_weight,
                moe_single_grouped_bias=single_bias,
            )
            submodules = get_submodules(
                get_gpt_layer_with_transformer_engine_submodules(
                    self.num_experts, moe_grouped_gemm=True
                ).mlp
            )
            assert isinstance(submodules, MoESubmodules)
            layer = MoELayer(config, submodules)
            layer = Float16Module(layer.config, layer).module
            layer.cuda()
            assert isinstance(layer.experts, TEGroupedMLP)
            return layer.experts

        def copy_linear_params(reference_linear, target_linear):
            reference_weights = torch.stack(
                [
                    getattr(reference_linear, f"weight{idx}").detach()
                    for idx in range(self.num_experts)
                ]
            )
            reference_biases = torch.stack(
                [
                    getattr(reference_linear, f"bias{idx}").detach()
                    for idx in range(self.num_experts)
                ]
            )
            with torch.no_grad():
                if target_linear.single_grouped_weight:
                    target_linear.weight.rowwise_data.view_as(reference_weights).copy_(
                        reference_weights
                    )
                else:
                    for idx in range(self.num_experts):
                        getattr(target_linear, f"weight{idx}").copy_(reference_weights[idx])

                if target_linear.single_grouped_bias:
                    target_linear.bias.rowwise_data.view_as(reference_biases).copy_(
                        reference_biases
                    )
                else:
                    for idx in range(self.num_experts):
                        getattr(target_linear, f"bias{idx}").copy_(reference_biases[idx])

        def packed_grad(linear, name):
            if getattr(linear, f"single_grouped_{name}"):
                grad = getattr(linear, name).grad
                assert grad is not None, f"Grouped {name} parent did not receive a gradient"
                return grad.float()
            grads = [getattr(linear, f"{name}{idx}").grad for idx in range(self.num_experts)]
            assert all(grad is not None for grad in grads)
            return torch.stack(grads).float()

        torch.manual_seed(1234)
        reference = build_experts(False, False)
        torch.manual_seed(5678)
        target = build_experts(single_grouped_weight, single_grouped_bias)
        copy_linear_params(reference.linear_fc1, target.linear_fc1)
        copy_linear_params(reference.linear_fc2, target.linear_fc2)

        tokens_per_expert = torch.tensor([256, 256], dtype=torch.int64, device="cuda")
        num_tokens = int(tokens_per_expert.sum().item())
        base_input = 0.1 * torch.randn(
            num_tokens, self.hidden_size, dtype=torch.bfloat16, device="cuda"
        )
        base_probs = torch.rand(num_tokens, dtype=torch.bfloat16, device="cuda")
        grad_output = 0.1 * torch.randn(
            num_tokens, self.hidden_size, dtype=torch.bfloat16, device="cuda"
        )

        reference_input = base_input.detach().clone().requires_grad_(True)
        reference_probs = base_probs.detach().clone().requires_grad_(True)
        reference_output, _ = reference(reference_input, tokens_per_expert, reference_probs)
        reference_output.backward(grad_output)

        target_input = base_input.detach().clone().requires_grad_(True)
        target_probs = base_probs.detach().clone().requires_grad_(True)
        target_output, _ = target(target_input, tokens_per_expert, target_probs)
        target_output.backward(grad_output)

        tolerances = {"rtol": 1e-2, "atol": 1e-2}
        torch.testing.assert_close(target_output, reference_output, **tolerances)
        torch.testing.assert_close(target_input.grad, reference_input.grad, **tolerances)
        torch.testing.assert_close(target_probs.grad, reference_probs.grad, **tolerances)

        for target_linear, reference_linear in (
            (target.linear_fc1, reference.linear_fc1),
            (target.linear_fc2, reference.linear_fc2),
        ):
            torch.testing.assert_close(
                packed_grad(target_linear, "weight"),
                packed_grad(reference_linear, "weight"),
                **tolerances,
            )
            torch.testing.assert_close(
                packed_grad(target_linear, "bias"),
                packed_grad(reference_linear, "bias"),
                **tolerances,
            )

        if use_op_fuser:
            ops = target._fused_ops[0]
            fc1_op = ops[0]
            fc2_op = ops[2]
            # The fused-op shells must register MCore's original parent parameters, not
            # detached copies or member views, so autograd and the optimizer update the same objects.
            if single_grouped_weight:
                assert fc1_op.weight is target.linear_fc1.weight
                assert fc2_op.weight is target.linear_fc2.weight
            if single_grouped_bias:
                assert fc1_op.bias is target.linear_fc1.bias
                assert fc2_op.bias is target.linear_fc2.bias

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    def test_gpu_fused_path_loss_decreases(self):
        """End-to-end signal that the Megatron op-fuser wrapper actually trains.

        Builds a small grouped-MLP MoE layer with `use_transformer_engine_op_fuser=True`,
        runs a few Adam steps driving the output toward a fixed target, and asserts the
        loss decreases and stays finite. This catches regressions in the Megatron-side
        wrapper plumbing — `_make_fused_ops` op-sequence construction, the fused-impl
        pre-forward hook, weight aliasing into the TE op wrappers, and (delayed-)wgrad
        backward — failure modes that pass our mock-based unit tests but break real
        training.

        IMPORTANT: this test does NOT verify that TE's underlying cuDSL fused grouped
        MLP kernel is actually invoked. That kernel additionally requires SM100
        (Blackwell) compute capability, plus 256-row expert split alignment, plus
        a fusion-registration that happens at TE module import. On H100/A100 hardware
        (which is the current CI matrix) the kernel is unavailable regardless and TE
        falls back to its basic-op path — the Megatron wrapper still runs end-to-end
        and the loss still decreases. So this test covers the wrapper code this PR
        adds; it does not cover the cuDSL kernel selection. The functional test
        `moe/gpt3_mcore_te_tp1_pp1_te_4experts_groupedGEMM_op_fuser` also runs basic-op
        on current CI hardware.
        """
        try:
            from transformer_engine.pytorch.ops import GroupedLinear  # noqa: F401
        except ImportError:
            pytest.skip("TE op fuser API not available")
        import inspect

        if "single_grouped_weight" not in inspect.signature(GroupedLinear.__init__).parameters:
            pytest.skip("Installed TE op fuser GroupedLinear lacks `single_grouped_weight` kwarg")

        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(1, 1)

        tf_config = TransformerConfig(
            num_layers=1,
            hidden_size=self.hidden_size,
            num_attention_heads=4,
            num_moe_experts=self.num_experts,
            use_cpu_initialization=False,
            add_bias_linear=False,
            gated_linear_unit=True,
            activation_func=F.silu,
            bias_activation_fusion=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            moe_router_load_balancing_type="sinkhorn",
            moe_router_topk=1,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=True,
            use_transformer_engine_op_fuser=True,
        )
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                self.num_experts, moe_grouped_gemm=True
            ).mlp
        )
        layer = MoELayer(tf_config, submodules)
        layer = Float16Module(layer.config, layer).module
        layer.cuda()
        assert isinstance(layer.experts, TEGroupedMLP)
        assert layer.experts._with_fused_impl

        seq_len = 32
        batch_size = 2
        torch.manual_seed(7)
        hidden_states = torch.rand(
            (seq_len, batch_size, self.hidden_size), dtype=torch.bfloat16, device="cuda"
        )
        # MoE blocks with small-init weights produce near-zero output in bf16,
        # so a `||output||^2`-style loss starts at zero and never moves the
        # weights. Drive the output toward a fixed non-zero target so the
        # gradient is non-trivial even when the initial output is tiny.
        with torch.no_grad():
            init_output, _ = layer(hidden_states)
        target = torch.full_like(init_output, 0.5, dtype=torch.float32)
        # Adam (not SGD) because bf16 weights quantize SGD updates of tiny
        # gradients down to zero. Adam's per-parameter adaptive step keeps
        # the update large enough to move bf16 weights regardless of grad
        # magnitude — without it, even a working fused path produces only
        # ~1e-6 loss movement per step, which is below trustable noise.
        optimizer = torch.optim.Adam(layer.parameters(), lr=0.05)

        losses = []
        for _ in range(16):
            optimizer.zero_grad(set_to_none=True)
            output, _ = layer(hidden_states)
            loss = (output.float() - target).pow(2).mean()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())

        assert all(
            l == l and l != float("inf") for l in losses
        ), f"Fused-path produced non-finite loss: {losses}"
        # Require a meaningful relative drop. If the fused path silently no-ops
        # weight updates (the historical wgrad-hook bug PR #4311 fixed) the
        # loss is constant and this fires.
        assert losses[-1] < losses[0] * 0.5, (
            f"Fused-path training did not reduce loss enough: "
            f"initial={losses[0]:.6f}, final={losses[-1]:.6f}, full={losses}"
        )

    # MXFP8 needs every dimension and the per-expert token count to be multiples of 32, and TE
    # only fuses under a quantized recipe.
    CLAMP_HIDDEN, CLAMP_FFN, CLAMP_EXPERTS, CLAMP_PER_EXPERT = 128, 256, 2, 32

    @staticmethod
    def _skip_unless_clamped_fusion_available(request, tanh_clamp_scale):
        if torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("Fused cuDSL grouped MLP requires SM100+")
        try:
            from transformer_engine.pytorch.ops.fused import grouped_mlp as te_grouped_mlp
        except ImportError:
            pytest.skip("TE fused grouped MLP module not available")
        fused_cls = getattr(te_grouped_mlp, "GroupedMLP_CuTeGEMMUnary", None)
        if fused_cls is None:
            pytest.skip("Installed TE has no fused unary grouped MLP")
        if tanh_clamp_scale is not None and not experts_module._te_supports_scaled_tanh_srelu():
            pytest.skip("Installed TE has no ScaledTanhSReLU")
        # A successful capability probe does not restore an import-time fusion registration.
        request.getfixturevalue("require_te_fused_srelu_mlp")

    def _build_clamp_experts(self, tanh_clamp_scale, use_op_fuser):
        tf_config = TransformerConfig(
            num_layers=1,
            hidden_size=self.CLAMP_HIDDEN,
            ffn_hidden_size=self.CLAMP_FFN,
            num_attention_heads=4,
            num_moe_experts=self.CLAMP_EXPERTS,
            use_cpu_initialization=False,
            add_bias_linear=False,
            gated_linear_unit=False,
            activation_func=squared_relu,
            use_fused_weighted_squared_relu=True,
            activation_func_tanh_clamp_scale=tanh_clamp_scale,
            bias_activation_fusion=False,
            use_transformer_engine_op_fuser=use_op_fuser,
            moe_grouped_gemm=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            moe_router_load_balancing_type="sinkhorn",
            moe_router_topk=1,
            moe_token_dispatcher_type="alltoall",
            fp8="e4m3",
            fp8_recipe="mxfp8",
        )
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(
                self.CLAMP_EXPERTS, moe_grouped_gemm=True
            ).mlp
        )
        with get_fp8_context(tf_config, is_init=True):
            layer = MoELayer(tf_config, submodules)
        experts = layer.experts.cuda()
        assert experts._with_fused_impl is use_op_fuser
        return experts

    @staticmethod
    def _copy_params(dst, src):
        with torch.no_grad():
            for (_, d), (_, s) in zip(dst.named_parameters(), src.named_parameters()):
                d.copy_(s)

    @staticmethod
    def _mxfp8_autocast():
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import MXFP8BlockScaling

        return te.fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling())

    def _clamp_inputs(self, fill=None):
        tokens = self.CLAMP_PER_EXPERT * self.CLAMP_EXPERTS
        shape = (tokens, self.CLAMP_HIDDEN)
        if fill is None:
            hidden = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        else:
            hidden = torch.full(shape, fill, device="cuda", dtype=torch.bfloat16)
        probs = torch.rand(tokens, device="cuda", dtype=torch.bfloat16)
        tokens_per_expert = torch.tensor(
            [self.CLAMP_PER_EXPERT] * self.CLAMP_EXPERTS, dtype=torch.long
        )
        return hidden, probs, tokens_per_expert

    @staticmethod
    def _assert_fused_op_selected(experts):
        """When the cuDSL kernel is unavailable TE computes the same numbers on its basic-op
        path, so the op type has to be checked directly (after the lazy first forward)."""
        (sequential,) = experts._fused_ops
        selected = [
            type(entry[0] if isinstance(entry, (tuple, list)) else entry).__name__
            for group in sequential._module_groups
            for entry in group._forward_ops
        ]
        assert "GroupedMLP_CuTeGEMMUnary" in selected, selected

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize("tanh_clamp_scale", [None, 2.0])
    def test_gpu_fused_clamp_matches_unfused_reference(self, request, tanh_clamp_scale):
        """Fused cuDNN epilogue vs MCore's unfused path: forward and both gradients, MXFP8."""
        self._skip_unless_clamped_fusion_available(request, tanh_clamp_scale)
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(1, 1)

        fused = self._build_clamp_experts(tanh_clamp_scale, use_op_fuser=True)
        unfused = self._build_clamp_experts(tanh_clamp_scale, use_op_fuser=False)
        self._copy_params(dst=unfused, src=fused)
        torch.manual_seed(1234)
        hidden, probs, tokens_per_expert = self._clamp_inputs()

        def run(experts):
            x = hidden.clone().requires_grad_(True)
            p = probs.clone().requires_grad_(True)
            with self._mxfp8_autocast():
                out, _ = experts(x, tokens_per_expert, p)
            out.sum().backward()
            return out.detach(), x.grad, p.grad

        fused_results = run(fused)
        unfused_results = run(unfused)
        self._assert_fused_op_selected(fused)

        # The fused path quantizes the fp32 activation once; the unfused path materialises a bf16
        # activation and quantizes it again into fc2. Bounded by the reference's own RMS; measured
        # ~21% of RMS on GB300, clamped and unclamped alike.
        for got, want in zip(fused_results, unfused_results):
            scale = want.float().pow(2).mean().sqrt()
            assert (got.float() - want.float()).abs().max() <= 0.5 * scale

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.internal
    @pytest.mark.launch_on_gb200
    def test_gpu_clamp_scale_reaches_the_kernel(self, request):
        """Saturated, the output scales as s^2: s=8 vs s=1 gives ~64x. An ignored scale gives
        ~1x and a scale applied without the square ~8x."""
        self._skip_unless_clamped_fusion_available(request, 2.0)
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(1, 1)

        _, probs, tokens_per_expert = self._clamp_inputs()
        hidden, _, _ = self._clamp_inputs(fill=400.0)
        loose = self._build_clamp_experts(1.0, use_op_fuser=True)
        tight = self._build_clamp_experts(8.0, use_op_fuser=True)
        self._copy_params(dst=tight, src=loose)

        def peak(experts):
            with self._mxfp8_autocast():
                out, _ = experts(hidden.clone().requires_grad_(True), tokens_per_expert, probs)
            return out.float().abs().max()

        ratio = (peak(tight) / peak(loose).clamp_min(1e-6)).item()
        self._assert_fused_op_selected(loose)
        self._assert_fused_op_selected(tight)
        assert 16.0 < ratio < 256.0, ratio


class _RecordingCheckpoint:
    """Stand-in for tensor_parallel.CheckpointWithoutOutput that records its use.

    checkpoint() runs the function eagerly so the forward still produces real
    outputs, while construction and discard calls are counted so a test can assert
    whether the moe_act checkpoint path was taken at all.
    """

    instances: list = []

    def __init__(self, *args, **kwargs):
        self.discard_calls = 0
        type(self).instances.append(self)

    def checkpoint(self, run_function, *args):
        return run_function(*args)

    def discard_output_and_register_recompute(self, hook_tensor):
        self.discard_calls += 1


class _DoublingGroupedLinear(torch.nn.Module):
    """Minimal stand-in for TEGroupedLinear returning (output, bias)."""

    def forward(self, hidden_states, tokens_per_expert):
        return hidden_states * 2.0, None


def _build_moe_act_recompute_module():
    """TEGroupedMLP wired for the unfused moe_act path with recompute enabled.

    Built via __new__ to skip TEGroupedMLP.__init__, which would require TE, CUDA and
    an initialized distributed group. nn.Module.__init__ still has to run so that
    submodules can be assigned and so that module.training is set to True, which the
    grad-disabled test relies on.
    """
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(module)
    module._with_fused_impl = False
    module._use_grouped_tensor = False
    module.offload_expert_fc1 = False
    module.offload_moe_act = False
    # The flag under test: moe_act selective recompute is configured on.
    module.activation_recompute = True
    module.activation_func = F.gelu
    module.linear_fc1 = _DoublingGroupedLinear()
    module.linear_fc2 = _DoublingGroupedLinear()
    module.config = SimpleNamespace(
        fp8=False,
        fp4=False,
        moe_paged_stash=False,
        moe_router_padding_for_quantization=False,
        moe_token_dispatcher_type=None,
        moe_flex_dispatcher_backend=None,
        moe_use_grouped_tensor=False,
        moe_permute_fusion=False,
        moe_apply_probs_on_input=False,
        moe_mlp_glu_interleave_size=None,
        moe_router_topk=1,
        delay_offload_until_cuda_graph=False,
        gated_linear_unit=False,
        use_te_activation_func=False,
        bias_activation_fusion=False,
        use_fused_weighted_squared_relu=False,
        # Every activation_func_* field read by bias_act_func is defined here, including
        # ones only reached on branches this stub does not take, so that a future edit to
        # a neighbouring branch fails on the assertion rather than on AttributeError.
        activation_func=F.gelu,
        activation_func_clamp_value=None,
        activation_func_fp8_input_store=False,
        activation_func_tanh_clamp_scale=None,
        activation_func_tanh_clamp_scale_linear=None,
        glu_linear_offset=0.0,
    )
    return module


def _run_moe_act_forward(monkeypatch):
    """Run TEGroupedMLP.forward with CheckpointWithoutOutput swapped for a spy."""
    _RecordingCheckpoint.instances = []
    monkeypatch.setattr(
        experts_module.tensor_parallel, "CheckpointWithoutOutput", _RecordingCheckpoint
    )
    module = _build_moe_act_recompute_module()
    hidden_states = torch.ones(4, 8, requires_grad=True)
    tokens_per_expert = torch.tensor([2, 2])
    permuted_probs = torch.ones(4)

    output, _ = module.forward(hidden_states, tokens_per_expert, permuted_probs)
    return output, _RecordingCheckpoint.instances, module


def test_moe_act_recompute_is_set_up_when_grad_enabled(monkeypatch):
    """With grad enabled, the moe_act checkpoint is created and its recompute registered."""
    with torch.enable_grad():
        output, instances, _ = _run_moe_act_forward(monkeypatch)

    assert len(instances) == 1, "expected exactly one CheckpointWithoutOutput to be constructed"
    assert instances[0].discard_calls == 1, (
        "discard_output_and_register_recompute must be called so the discarded "
        "activation has a recompute hook"
    )
    assert output.requires_grad


def test_moe_act_recompute_is_skipped_when_grad_disabled(monkeypatch):
    """Under torch.no_grad() the checkpoint must not be set up.

    CheckpointWithoutOutput discards the activation and relies on a grad hook to
    recompute it. With grad disabled the output does not require grad, so the hook is
    never registered and the discard is left without its counterpart. Guarding on
    self.training is not enough: when "moe" is also in recompute_modules,
    CheckpointFunction invokes this same forward once under no_grad and again under
    enable_grad during backward, and self.training is True in both cases.
    """
    with torch.no_grad():
        output, instances, module = _run_moe_act_forward(monkeypatch)

    assert instances == [], (
        "CheckpointWithoutOutput must not be constructed under torch.no_grad(); "
        "its recompute hook cannot be registered and the discard would be orphaned"
    )
    assert not output.requires_grad
    # The module is still in train mode here, so a `self.training` guard would have
    # taken the checkpoint path. Only torch.is_grad_enabled() separates the two passes.
    assert module.training is True
    assert module.activation_recompute is True


def test_moe_act_recompute_paths_are_numerically_equivalent(monkeypatch):
    """Skipping the checkpoint under no_grad must not change the forward result."""
    with torch.enable_grad():
        grad_output, _, _ = _run_moe_act_forward(monkeypatch)
    with torch.no_grad():
        nograd_output, _, _ = _run_moe_act_forward(monkeypatch)

    torch.testing.assert_close(grad_output.detach(), nograd_output)


def _build_unfused_module(**config_overrides):
    """The unfused stub without moe_act recompute, with config fields overridden."""
    module = _build_moe_act_recompute_module()
    module.activation_recompute = False
    for name, value in config_overrides.items():
        setattr(module.config, name, value)
    module.activation_func = module.config.activation_func
    return module


def _grad_fn_names(tensor):
    """Names of the autograd nodes behind a tensor."""
    names, pending, seen = [], [tensor.grad_fn], set()
    while pending:
        node = pending.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        names.append(node.name())
        pending.extend(next_node for next_node, _ in node.next_functions)
    return names


def _forward_and_input_grad(module, hidden_states, permuted_probs):
    hidden_states = hidden_states.clone().requires_grad_()
    output, _ = module.forward(hidden_states, torch.tensor([3, 1]), permuted_probs)
    output.square().sum().backward()
    return output, hidden_states.grad


# Activations that multiply by the probs eagerly; fused weighted kernels are covered below.
_EAGERLY_WEIGHTED_ACTIVATIONS = {
    "default": {},
    "default_glu": {"gated_linear_unit": True, "activation_func": F.silu},
    "te_activation": {"use_te_activation_func": True, "activation_func": torch.nn.GELU()},
    "interleaved_glu": {
        "bias_activation_fusion": True,
        "gated_linear_unit": True,
        "activation_func": F.silu,
        "moe_mlp_glu_interleave_size": 2,
    },
}


@pytest.mark.parametrize("activation", sorted(_EAGERLY_WEIGHTED_ACTIVATIONS))
@pytest.mark.parametrize("recompute", [False, True])
def test_unweighted_forward_matches_unit_probs(monkeypatch, activation, recompute):
    """permuted_probs=None is bitwise the multiply by ones and the cast back that it skips."""
    monkeypatch.setattr(
        experts_module.tensor_parallel, "CheckpointWithoutOutput", _RecordingCheckpoint
    )
    module = _build_unfused_module(**_EAGERLY_WEIGHTED_ACTIVATIONS[activation])
    module.activation_recompute = recompute
    hidden_states = torch.randn(4, 8)
    # Probs wider than the activation, as with an FP32 router and BF16 experts.
    unit_probs = torch.ones(4, dtype=torch.float64)

    weighted, weighted_grad = _forward_and_input_grad(module, hidden_states, unit_probs)
    unweighted, unweighted_grad = _forward_and_input_grad(module, hidden_states, None)

    assert unweighted.dtype == hidden_states.dtype
    assert torch.equal(unweighted, weighted)
    assert torch.equal(unweighted_grad, weighted_grad)


@pytest.mark.parametrize("activation", ["default", "te_activation"])
def test_unweighted_forward_skips_the_multiply_and_cast(activation):
    module = _build_unfused_module(**_EAGERLY_WEIGHTED_ACTIVATIONS[activation])
    hidden_states = torch.randn(4, 8, requires_grad=True)
    tokens_per_expert = torch.tensor([3, 1])

    weighted, _ = module.forward(
        hidden_states, tokens_per_expert, torch.ones(4, dtype=torch.float64)
    )
    unweighted, _ = module.forward(hidden_states, tokens_per_expert, None)

    # The stub's fc1 and fc2 are one multiply each.
    assert _grad_fn_names(weighted).count("MulBackward0") == 3
    assert "ToCopyBackward0" in _grad_fn_names(weighted)
    assert _grad_fn_names(unweighted).count("MulBackward0") == 2
    assert "ToCopyBackward0" not in _grad_fn_names(unweighted)


@pytest.mark.parametrize("activation", sorted(_EAGERLY_WEIGHTED_ACTIVATIONS))
def test_apply_probs_on_input_runs_the_experts_unweighted(activation):
    """Probs applied on the input are not multiplied in again as ones after the activation."""
    overrides = _EAGERLY_WEIGHTED_ACTIVATIONS[activation]
    module = _build_unfused_module(moe_apply_probs_on_input=True, **overrides)
    hidden_states = torch.randn(4, 8)
    probs = torch.rand(4, dtype=torch.float64)

    hidden = hidden_states.clone().requires_grad_()
    output, _ = module.forward(hidden, torch.tensor([3, 1]), probs)
    output.square().sum().backward()

    # The reference scales the input itself and then weights the activation by ones.
    reference_module = _build_unfused_module(**overrides)
    reference_hidden = hidden_states.clone().requires_grad_()
    scaled_hidden = (probs.unsqueeze(-1) * reference_hidden).to(hidden_states.dtype)
    reference, _ = reference_module.forward(
        scaled_hidden, torch.tensor([3, 1]), torch.ones_like(probs)
    )
    reference.square().sum().backward()

    assert torch.equal(output, reference)
    assert torch.equal(hidden.grad, reference_hidden.grad)
    # One multiply fewer than the reference, and only the input scaling casts.
    multiplies = _grad_fn_names(reference).count("MulBackward0")
    assert _grad_fn_names(output).count("MulBackward0") == multiplies - 1
    assert _grad_fn_names(output).count("ToCopyBackward0") == 1


def _record_fused_weighted_activations(monkeypatch):
    """Swap the fused weighted activations for eager ones that record their weights."""
    recorded = []

    def weighted_swiglu(intermediate, bias, weights, *args, **kwargs):
        recorded.append(weights)
        gate, linear = torch.chunk(intermediate, 2, dim=-1)
        return (F.silu(gate) * linear * weights).to(intermediate.dtype)

    def weighted_squared_relu(intermediate, weights, tanh_clamp_scale):
        recorded.append(weights)
        return (squared_relu(intermediate) * weights).to(intermediate.dtype)

    monkeypatch.setattr(experts_module, "weighted_bias_swiglu_impl", weighted_swiglu)
    monkeypatch.setattr(experts_module, "weighted_squared_relu_impl", weighted_squared_relu)
    return recorded


_FUSED_WEIGHTED_ACTIVATIONS = {
    "swiglu": {
        "bias_activation_fusion": True,
        "gated_linear_unit": True,
        "activation_func": F.silu,
    },
    "squared_relu": {"activation_func": squared_relu, "use_fused_weighted_squared_relu": True},
}


@pytest.mark.parametrize("activation", sorted(_FUSED_WEIGHTED_ACTIVATIONS))
def test_apply_probs_on_input_keeps_unit_probs_for_fused_weighted_activations(
    monkeypatch, activation
):
    """A fused weighted activation takes the probs as an operand, so it still gets ones."""
    recorded = _record_fused_weighted_activations(monkeypatch)
    module = _build_unfused_module(
        moe_apply_probs_on_input=True, **_FUSED_WEIGHTED_ACTIVATIONS[activation]
    )

    module.forward(torch.randn(4, 8), torch.tensor([3, 1]), torch.rand(4, dtype=torch.float64))

    (weights,) = recorded
    assert weights.shape == (4, 1) and weights.dtype == torch.float64
    assert torch.equal(weights, torch.ones_like(weights))


@pytest.mark.parametrize("activation", sorted(_FUSED_WEIGHTED_ACTIVATIONS))
def test_unweighted_forward_gives_fused_weighted_activations_unit_probs(monkeypatch, activation):
    recorded = _record_fused_weighted_activations(monkeypatch)
    module = _build_unfused_module(**_FUSED_WEIGHTED_ACTIVATIONS[activation])
    hidden_states = torch.randn(4, 8)

    unweighted, _ = module.forward(hidden_states, torch.tensor([3, 1]), None)
    weighted, _ = module.forward(hidden_states, torch.tensor([3, 1]), torch.ones(4))

    assert recorded[0].shape == (4, 1) and recorded[0].dtype == hidden_states.dtype
    assert torch.equal(recorded[0], torch.ones_like(recorded[0]))
    assert torch.equal(unweighted, weighted)


def test_apply_probs_on_input_requires_probs():
    module = _build_unfused_module(moe_apply_probs_on_input=True)

    with pytest.raises(ValueError, match="requires the router probabilities"):
        module.forward(torch.randn(4, 8), torch.tensor([3, 1]), None)


def test_unweighted_forward_is_rejected_by_the_op_fuser():
    module = _build_unfused_module()
    module._with_fused_impl = True

    with pytest.raises(ValueError, match="operation fuser"):
        module.forward(torch.randn(4, 8), torch.tensor([3, 1]), None)


def test_unweighted_forward_pads_only_the_hidden_states(monkeypatch):
    module = _build_unfused_module(fp8="e4m3")
    monkeypatch.setattr(experts_module, "skip_routed_expert_padding", lambda _config: False)
    padded = []

    def quantization_padding(tensor, tokens_per_expert):
        padded.append(tensor)
        return tensor, tokens_per_expert

    module.quantization_padding = quantization_padding
    module.quantization_unpadding = lambda output, tokens_per_expert: output
    hidden_states = torch.randn(4, 8)

    module.forward(hidden_states, torch.tensor([3, 1]), None)

    assert len(padded) == 1 and padded[0] is hidden_states


def test_apply_bias_adds_per_expert_bias_unscaled_without_probs():
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    module.config = SimpleNamespace(moe_paged_stash=False)
    intermediate = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float32)
    bias_parallel = [torch.tensor([10.0, 20.0]), torch.tensor([100.0, 200.0])]
    tokens_per_expert = [2, 1]
    expected = torch.tensor([[11.0, 22.0], [13.0, 24.0], [105.0, 206.0]], dtype=torch.float32)

    output = module._apply_bias(intermediate, bias_parallel, tokens_per_expert, None)

    assert torch.equal(output, expected)
    unit_probs = torch.ones(3, 1, dtype=torch.float64)
    assert torch.equal(
        output, module._apply_bias(intermediate, bias_parallel, tokens_per_expert, unit_probs)
    )


@pytest.mark.parametrize("paged_stash", [False, True])
def test_apply_bias_adds_packed_bias_unscaled_without_probs(monkeypatch, paged_stash):
    module = TEGroupedMLP.__new__(TEGroupedMLP)
    module.config = SimpleNamespace(moe_paged_stash=paged_stash)
    marked = []
    monkeypatch.setattr(te_ext, "_te_mark_grouped_tensor", lambda *args: marked.append(args))
    intermediate = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    packed_bias = torch.tensor([[10.0, 20.0], [100.0, 200.0]], requires_grad=True)
    tokens_per_expert = torch.tensor([2, 1], dtype=torch.int64)
    expected = torch.tensor([[11.0, 22.0], [13.0, 24.0], [105.0, 206.0]])

    output = module._apply_bias(intermediate, packed_bias, tokens_per_expert, None)
    output.sum().backward()

    assert torch.equal(output, expected)
    assert torch.equal(packed_bias.grad, torch.tensor([[2.0, 2.0], [1.0, 1.0]]))
    # Without the multiply by the probs, autograd saves no token-shaped operand to mark.
    assert marked == []
