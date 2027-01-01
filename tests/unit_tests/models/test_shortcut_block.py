# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import gc
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import transformer_engine as te
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor

from megatron.core.fusions.wide_residual_shortcut import replay_kernel
from megatron.core.inference.contexts import StaticInferenceContext
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.hybrid import hybrid_layer_specs as specs
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols as LayerSymbols
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.hybrid.shortcut_block import (
    ShortcutMoEBlock,
    group_layers_into_shortcut_blocks,
)
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.layer_interface import AuxInputs, LayerAuxOutputs, RecomputeInputs
from megatron.core.transformer.module import TwoStageAttentionLayer
from megatron.core.transformer.residual_recompute import build_residual_stream_recompute_plan
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.transformer.wide_residual import (
    StreamwiseSigmoidWideResidualConnection,
    WriteReadNorm,
)
from megatron.core.transformer.wide_residual_config import WideResidualConfig
from megatron.core.utils import PARAM_READY_CALLBACK_ATTR
from tests.unit_tests.determinism.kernels.harness import bytes_equal
from tests.unit_tests.fusions import test_wide_residual_shortcut as seam
from tests.unit_tests.test_utilities import Utils

model_parallel = seam.model_parallel

# The shortcut-owned norms are Transformer Engine norms, which need a full TransformerConfig to
# build and a GPU to run.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="shortcut norms are Transformer Engine norms"
)


def _shortcut_config(*, parallel: bool = False, wide_residual: WideResidualConfig | None = None):
    return TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        normalization="RMSNorm",
        # Sequence parallelism is what marks the norm parameters, and TransformerConfig only
        # allows it alongside tensor parallelism.
        tensor_model_parallel_size=2,
        sequence_parallel=True,
        num_moe_experts=1,
        moe_shortcut_connection=True,
        moe_shortcut_post_norm=True,
        moe_shortcut_parallel=parallel,
        moe_token_dispatcher_type="alltoall",
        add_bias_linear=False,
        wide_residual=wide_residual,
    )


class _FakeCompute(torch.nn.Module, TwoStageAttentionLayer):
    def __init__(self, config, *, supports_two_stage: bool = True):
        super().__init__()
        self.config = config
        self.layer_number = 1
        self.is_first_layer = True
        self.is_last_layer = False
        self.supports_two_stage = supports_two_stage

    def supports_two_stage_attention(self) -> bool:
        return self.supports_two_stage

    def core_interface(self, hidden_states, aux_inputs):
        return (hidden_states,)

    def forward_post_core_attn(self, hidden_states, **kwargs):
        return hidden_states


class _FakeMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.tp_group = None


class _FakeNorm:
    def __new__(cls, *, config, hidden_size, eps):
        norm_cls = {"LayerNorm": torch.nn.LayerNorm, "RMSNorm": torch.nn.RMSNorm}[
            config.normalization
        ]
        norm = norm_cls(hidden_size, eps=eps)
        for parameter in norm.parameters():
            setattr(parameter, "sequence_parallel", config.sequence_parallel)
        return norm


class _FakeMoE(torch.nn.Module):
    is_moe_layer = True
    _maybe_unflatten_for_moe = TransformerLayer._maybe_unflatten_for_moe
    _maybe_reflatten_from_moe = TransformerLayer._maybe_reflatten_from_moe

    def __init__(self, config, *, layer_number: int = 2):
        super().__init__()
        self.config = config
        self.layer_number = layer_number
        self.is_first_layer = layer_number == 1
        self.is_last_layer = False
        self.pre_mlp_layernorm = _FakeNorm(
            config=config, hidden_size=config.hidden_size, eps=config.layernorm_epsilon
        )
        self.mlp = _FakeMLP()
        if config.wide_residual is not None:
            self.residual_read_mlp = StreamwiseSigmoidWideResidualConnection(
                config, self.layer_number, "test", operation="read"
            )
            self.residual_write_mlp = StreamwiseSigmoidWideResidualConnection(
                config, layer_number, "mlp", operation="write"
            )

    def _pre_mlp_layernorm_and_residual(self, hidden_states):
        """Stand-in for the layer protocol: norm output, residual, and an empty payload."""
        return hidden_states, hidden_states, ()

    def _get_residual_connection_for_mlp(self, operation):
        if self.config.wide_residual is None:
            return None
        match operation:
            case "read":
                return self.residual_read_mlp
            case "write":
                return self.residual_write_mlp
            case _:
                raise ValueError(f"Unsupported residual connection operation: {operation}.")


@pytest.mark.parametrize(
    ("compute_symbol", "parallel"),
    [
        pytest.param(LayerSymbols.MAMBA, False, id="mamba-serial"),
        pytest.param(LayerSymbols.GDN, True, id="gdn-overlap"),
        pytest.param(LayerSymbols.ATTENTION, False, id="attention-serial"),
        pytest.param(LayerSymbols.DS_ATTENTION, False, id="dsa-serial"),
        pytest.param(LayerSymbols.MLA, True, id="mla-overlap"),
    ],
)
def test_group_layers_into_shortcut_blocks(compute_symbol, parallel):
    """Supported pairs are registered together while an initial MoE keeps its normal path."""
    config = _shortcut_config(parallel=parallel)
    leading_moe = _FakeMoE(config, layer_number=1)
    compute = _FakeCompute(config)
    paired_moe = _FakeMoE(config, layer_number=3)
    trailing_layer = torch.nn.Identity()

    grouped = group_layers_into_shortcut_blocks(
        torch.nn.ModuleList([leading_moe, compute, paired_moe, trailing_layer]),
        [
            LayerSymbols.LAYER_CONFIG_MAP[symbol].from_config(config)
            for symbol in (LayerSymbols.MOE, compute_symbol, LayerSymbols.MOE, LayerSymbols.MLP)
        ],
        config,
    )

    assert len(grouped) == 3
    assert grouped[0] is leading_moe
    assert grouped[2] is trailing_layer
    shortcut = grouped[1]
    assert isinstance(shortcut, ShortcutMoEBlock)
    assert shortcut.compute_layer is compute
    assert shortcut.moe_layer is paired_moe
    assert shortcut.attn_layer_idx == compute.layer_number - 1
    assert shortcut.moe_layer_idx == paired_moe.layer_number - 1
    assert shortcut.attn_local_idx == 1
    assert shortcut.moe_local_idx == 2
    assert shortcut.overlap_mode is parallel
    assert shortcut.shortcut_pre_mlp_layernorm is not paired_moe.pre_mlp_layernorm
    assert isinstance(shortcut.shortcut_post_norm, te.pytorch.RMSNorm)
    for norm in (shortcut.shortcut_pre_mlp_layernorm, shortcut.shortcut_post_norm):
        assert all(parameter.sequence_parallel for parameter in norm.parameters())

    state_keys = set(grouped.state_dict())
    assert "1.shortcut_pre_mlp_layernorm.weight" in state_keys
    assert "1.shortcut_post_norm.weight" in state_keys


def test_wide_shortcut_owns_independent_registered_read():
    """The routed shortcut reads wide X_l through its own ordinary-width controller."""

    config = _shortcut_config(wide_residual=WideResidualConfig(num_streams=3))
    compute = _FakeCompute(config)
    compute.residual_stream_hidden_size = config.wide_residual.num_streams * config.hidden_size
    moe = _FakeMoE(config)
    block = ShortcutMoEBlock(compute, moe, overlap_a2a=False).cuda()

    state_keys = set(block.state_dict())
    assert "shortcut_residual_read.read_map.logit" in state_keys
    assert "moe_layer.residual_read_mlp.read_map.logit" in state_keys
    assert (
        block.shortcut_residual_read.read_map.logit
        is not block.moe_layer.residual_read_mlp.read_map.logit
    )

    wide_hidden = torch.randn(
        5, 3 * config.hidden_size, device=torch.cuda.current_device(), requires_grad=True
    )
    shortcut_hidden = block._read_shortcut_hidden(wide_hidden, recompute_context=None)

    assert shortcut_hidden.shape == (5, config.hidden_size)
    shortcut_hidden.square().mean().backward()
    gradient = block.shortcut_residual_read.read_map.logit.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient[: config.wide_residual.num_streams]) > 0
    assert wide_hidden.grad is not None


def test_wide_shortcut_mtp_pair_stays_ordinary_width():
    """MTP auxiliary stacks do not inherit the decoder's wide residual stream."""

    config = _shortcut_config(wide_residual=WideResidualConfig(num_streams=3))
    compute = _FakeCompute(config)
    compute.is_mtp_layer = True
    moe = _FakeMoE(config)
    moe.is_mtp_layer = True

    block = ShortcutMoEBlock(compute, moe, overlap_a2a=False)
    ordinary_hidden = torch.randn(3, config.hidden_size)

    assert block.is_mtp_layer
    assert block.shortcut_residual_read is None
    assert block._read_shortcut_hidden(ordinary_hidden, recompute_context=None) is ordinary_hidden
    assert not any("shortcut_residual_read" in key for key in block.state_dict())


def test_shortcut_pair_rejects_mixed_mtp_ownership():
    config = _shortcut_config()
    compute = _FakeCompute(config)
    compute.is_mtp_layer = True

    with pytest.raises(ValueError, match="agree.*MTP"):
        ShortcutMoEBlock(compute, _FakeMoE(config), overlap_a2a=False)


@pytest.mark.parametrize("residual_replay", [False, True], ids=["eager", "replay"])
def test_shortcut_preserves_residual_layout_metadata(monkeypatch, residual_replay):
    config = _shortcut_config()
    attn_layer = _FakeCompute(config)
    moe_layer = _FakeMoE(config)
    block = ShortcutMoEBlock(
        attn_layer, moe_layer, overlap_a2a=False, attn_local_idx=4, moe_local_idx=5
    )
    observed = {}
    attn_context, moe_context = (
        build_residual_stream_recompute_plan(2, 2) if residual_replay else (None, None)
    )
    expected_layer_kwargs = (
        {"residual_stream_recompute_context": attn_context} if residual_replay else {}
    )
    input_padding_mask = torch.tensor([[False, True]])
    moe_padding_mask = input_padding_mask

    def attn_forward(hidden_states, aux_inputs, **kwargs):
        observed["attn_packed"] = aux_inputs.packed_seq_params
        observed["cp_metadata"] = aux_inputs.packed_sequence_cp_metadata
        assert aux_inputs.quant_context_factory is None
        assert aux_inputs.recompute.residual_stream_plan == ()
        assert aux_inputs.attention_mask is attention_mask
        assert aux_inputs.recompute.residual_stream_context is attn_context
        return (hidden_states,)

    def attn_post(hidden_states, **kwargs):
        assert kwargs == expected_layer_kwargs
        return hidden_states

    def route(shortcut_hidden, aux_inputs):
        assert aux_inputs.recompute.residual_stream_context is attn_context
        observed["route_packed"] = aux_inputs.packed_seq_params
        assert aux_inputs.padding_mask is moe_padding_mask
        return shortcut_hidden, shortcut_hidden

    def shared(hidden_states, aux_inputs):
        assert aux_inputs.recompute.residual_stream_context is moe_context
        observed["shared_packed"] = aux_inputs.packed_seq_params
        assert aux_inputs.padding_mask is moe_padding_mask
        return torch.zeros_like(hidden_states), None, hidden_states, ()

    def postprocess(residual, combined_output, shared_expert_output, aux_inputs, **kwargs):
        assert aux_inputs.recompute.residual_stream_context is moe_context
        observed["postprocess_packed"] = aux_inputs.packed_seq_params
        return residual

    @contextmanager
    def quant_context_factory(*_args):
        yield

    monkeypatch.setattr(attn_layer, "core_interface", attn_forward)
    monkeypatch.setattr(attn_layer, "forward_post_core_attn", attn_post)
    monkeypatch.setattr(block, "_moe_router_preprocess", route)
    monkeypatch.setattr(block, "_launch_dispatch", lambda hidden, probs, **_: (hidden, probs))
    monkeypatch.setattr(
        moe_layer.mlp, "routed_experts_compute", lambda hidden, probs: (hidden, None), raising=False
    )
    monkeypatch.setattr(block, "_launch_combine", lambda output, **_: output)
    monkeypatch.setattr(block, "_moe_shared_experts", shared)
    monkeypatch.setattr(block, "_postprocess", postprocess)

    cp_metadata = object()
    hidden_states = torch.zeros(2, 1, config.hidden_size)
    attention_mask = torch.zeros(2, 2)
    schedules = []

    def capture_schedule(module, args, kwargs):
        _, inputs = args
        assert inputs.recompute.residual_stream_plan == ()
        assert inputs.quant_context_factory is None
        schedules.append(kwargs)

    block.register_forward_pre_hook(capture_schedule, with_kwargs=True)
    output, _ = block.forward_interface(
        hidden_states,
        AuxInputs(
            attention_mask=attention_mask,
            packed_seq_params="packed-input",
            packed_sequence_cp_metadata=cp_metadata,
            quant_context_factory=quant_context_factory,
            recompute=RecomputeInputs(
                residual_stream_plan=[None] * 4 + [attn_context, moe_context]
            ),
            padding_mask=input_padding_mask,
        ),
    )

    (schedule,) = schedules
    assert schedule["attn_recompute_context"] is attn_context
    assert schedule["moe_recompute_context"] is moe_context
    assert schedule["quant_context_factory"] is quant_context_factory
    assert observed == {
        "attn_packed": "packed-input",
        "cp_metadata": cp_metadata,
        "route_packed": "packed-input",
        "shared_packed": "packed-input",
        "postprocess_packed": "packed-input",
    }
    torch.testing.assert_close(output, hidden_states)


def test_inference_runs_paired_layer_atomically(monkeypatch):
    """Inference routes on the pair input and runs the paired layer's ordinary forward.

    The two-stage training path never updates KV-cache or recurrent state, so inference must
    not use it; it must also select the MoE layer's inference token dispatcher first.
    """
    config = _shortcut_config()
    compute_layer = _FakeCompute(config)
    moe_layer = _FakeMoE(config)
    block = ShortcutMoEBlock(compute_layer, moe_layer, overlap_a2a=False)
    inference_context = SimpleNamespace(
        config=SimpleNamespace(inference_shortcut_moe_overlap=False)
    )
    observed = {}

    def compute_forward(hidden_states, aux_inputs, **kwargs):
        assert aux_inputs.attention_bias is bias
        assert aux_inputs.quant_context_factory is None
        observed["compute_context"] = aux_inputs.inference_context
        return hidden_states + 1, LayerAuxOutputs()

    def two_stage(*_args, **_kwargs):
        raise AssertionError("inference must not use the two-stage training path")

    def route(shortcut_hidden, aux_inputs):
        assert aux_inputs.attention_bias is bias
        observed["route_input"] = shortcut_hidden
        return shortcut_hidden, shortcut_hidden

    def shared(hidden_states, aux_inputs):
        assert aux_inputs.attention_bias is bias
        observed["shared_input"] = hidden_states
        return torch.zeros_like(hidden_states), None, hidden_states, ()

    def postprocess(residual, combined_output, shared_expert_output, **_kwargs):
        return residual + combined_output

    @contextmanager
    def quant_context_factory(*_args):
        yield

    monkeypatch.setattr(compute_layer, "forward_interface", compute_forward, raising=False)
    monkeypatch.setattr(compute_layer, "core_interface", two_stage)
    monkeypatch.setattr(
        moe_layer.mlp,
        "select_token_dispatcher",
        lambda: observed.setdefault("dispatcher_selected", True),
        raising=False,
    )
    monkeypatch.setattr(block, "_moe_router_preprocess", route)
    monkeypatch.setattr(block, "_launch_dispatch", lambda hidden, probs, **_: (hidden, probs))
    monkeypatch.setattr(
        moe_layer.mlp, "routed_experts_compute", lambda hidden, probs: (hidden, None), raising=False
    )
    monkeypatch.setattr(block, "_launch_combine", lambda output, **_: output)
    monkeypatch.setattr(block, "_moe_shared_experts", shared)
    monkeypatch.setattr(block, "_postprocess", postprocess)

    hidden_states = torch.zeros(2, 1, config.hidden_size)
    bias = torch.ones(2, 2)
    InferenceMode.set_active()
    try:
        output, _ = block.forward_interface(
            hidden_states=hidden_states,
            aux_inputs=AuxInputs(
                attention_bias=bias,
                inference_context=inference_context,
                quant_context_factory=quant_context_factory,
            ),
        )
    finally:
        InferenceMode.unset_active()

    assert observed["dispatcher_selected"]
    assert observed["compute_context"] is inference_context
    torch.testing.assert_close(observed["route_input"], hidden_states)
    torch.testing.assert_close(observed["shared_input"], hidden_states + 1)
    torch.testing.assert_close(output, hidden_states + 1 + hidden_states)


def test_parallel_stream_is_initialized_once(monkeypatch):
    streams = []

    def make_stream(*, priority):
        stream = SimpleNamespace(priority=priority)
        streams.append(stream)
        return stream

    monkeypatch.setattr(ShortcutMoEBlock, "_parallel_stream", None)
    monkeypatch.setattr(torch.cuda, "Stream", make_stream)

    first = ShortcutMoEBlock._get_a2a_overlap_stream()
    second = ShortcutMoEBlock._get_a2a_overlap_stream()

    assert first is second
    assert streams == [first]
    assert first.priority == -1


@pytest.mark.parametrize(
    ("compute_symbol", "compute", "error"),
    [
        pytest.param(
            LayerSymbols.MLP,
            lambda config: _FakeCompute(config),
            "must be preceded",
            id="unsupported-predecessor",
        ),
        pytest.param(
            LayerSymbols.MAMBA,
            lambda config: _FakeCompute(config, supports_two_stage=False),
            "does not support two-stage attention",
            id="atomic-forward-only",
        ),
    ],
)
def test_group_layers_rejects_invalid_shortcut_pair(compute_symbol, compute, error):
    config = _shortcut_config()
    with pytest.raises(ValueError, match=error):
        group_layers_into_shortcut_blocks(
            torch.nn.ModuleList([compute(config), _FakeMoE(config)]),
            [
                LayerSymbols.LAYER_CONFIG_MAP[symbol].from_config(config)
                for symbol in (compute_symbol, LayerSymbols.MOE)
            ],
            config,
        )


def test_group_layers_rejects_pair_split_across_pipeline_stages():
    """A stage that starts with an MoE has lost its shortcut partner to the previous stage."""
    config = _shortcut_config()
    with pytest.raises(ValueError, match="cannot cross pipeline-stage boundaries"):
        group_layers_into_shortcut_blocks(
            torch.nn.ModuleList([_FakeMoE(config, layer_number=5), _FakeCompute(config)]),
            [
                LayerSymbols.LAYER_CONFIG_MAP[symbol].from_config(config)
                for symbol in (LayerSymbols.MOE, LayerSymbols.MAMBA)
            ],
            config,
            pp_layer_offset=4,
        )


@pytest.mark.parametrize("tokens_per_sample", [None, 2])
def test_shared_experts_propagates_the_layers_residual_and_mlp_state(tokens_per_sample):
    """The layer owns the unpack and the payload; the block must carry both through."""
    config = _shortcut_config()
    moe_layer = _FakeMoE(config)
    block = ShortcutMoEBlock(_FakeCompute(config), moe_layer, overlap_a2a=False)

    hidden_states = torch.arange(4 * config.hidden_size).float().reshape(4, 1, config.hidden_size)
    normalized = hidden_states * 2
    # Distinct objects, so reusing hidden_states or dropping the payload is detectable.
    layer_residual = hidden_states.clone()
    layer_mlp_state = ("h_res", "h_post")
    moe_layer._pre_mlp_layernorm_and_residual = lambda states: (
        normalized,
        layer_residual,
        layer_mlp_state,
    )
    moe_layer.mlp.shared_experts_compute = lambda states: states

    packed = SimpleNamespace(tokens_per_sample=tokens_per_sample)
    shared_expert_output, mbs, residual, mlp_state = block._moe_shared_experts(
        hidden_states, AuxInputs(packed_seq_params=packed)
    )
    expected = normalized
    if tokens_per_sample is not None:
        expected = normalized.view(2, 2, config.hidden_size).transpose(0, 1).contiguous()
    assert mbs == (None if tokens_per_sample is None else 2)

    assert torch.equal(shared_expert_output, expected)
    assert residual is layer_residual
    assert mlp_state is layer_mlp_state


def _fake_shortcut_pair(config, assert_quant_layer):
    """A compute layer and an MoE layer whose stages are simple, differentiable maps."""

    class FakeCompute(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.layer_number = 1
            self.input_scale = torch.nn.Parameter(torch.tensor(2.0))
            self.output_scale = torch.nn.Parameter(torch.tensor(3.0))

        def core_interface(self, hidden_states, aux_inputs):
            assert_quant_layer(0)
            return hidden_states * self.input_scale, hidden_states

        def forward_post_core_attn(self, projected, residual, **kwargs):
            assert_quant_layer(0)
            return projected * self.output_scale

    class FakeMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tp_group = None
            self.dispatch_scale = torch.nn.Parameter(torch.tensor(5.0))
            self.expert_scale = torch.nn.Parameter(torch.tensor(7.0))
            self.combine_scale = torch.nn.Parameter(torch.tensor(11.0))

        def dispatch(self, route_input, route_probs):
            assert_quant_layer(1)
            return route_input * self.dispatch_scale, route_probs

        def routed_experts_compute(self, dispatched_input, dispatched_probs):
            assert_quant_layer(1)
            return dispatched_input + dispatched_probs * self.expert_scale, None

        def combine(self, routed_output):
            assert_quant_layer(1)
            return routed_output * self.combine_scale

        def postprocess(self, combined_output, shared_expert_output):
            assert_quant_layer(1)
            return combined_output + shared_expert_output

    class FakeMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.layer_number = 2
            self.route_scale = torch.nn.Parameter(torch.tensor(13.0))
            self.prob_scale = torch.nn.Parameter(torch.tensor(17.0))
            self.shared_scale = torch.nn.Parameter(torch.tensor(19.0))
            self.mlp = FakeMLP()

        def shortcut_route_preprocess(self, shortcut_hidden, aux_inputs):
            assert aux_inputs.recompute.residual_stream_context is None
            assert_quant_layer(1)
            return shortcut_hidden * self.route_scale, shortcut_hidden * self.prob_scale

        def shortcut_shared_experts(self, hidden_states, aux_inputs):
            assert aux_inputs.recompute.residual_stream_context is None
            assert_quant_layer(1)
            return hidden_states * self.shared_scale, None, hidden_states, ()

        @staticmethod
        def _maybe_reflatten_from_moe(output, packed_seq_params, mbs):
            return output

        def _apply_mlp_bda_step(self, output_with_bias, residual, mlp_state=()):
            assert_quant_layer(1)
            return output_with_bias[0] + residual

    return FakeCompute(), FakeMoE()


def test_eager_overlap_matches_serial_output_and_gradients(monkeypatch):
    """Schedules preserve numerics while each physical layer uses its own quant context."""
    config = TransformerConfig(num_layers=2, hidden_size=4, num_attention_heads=1)
    active_quant_layers = []

    def assert_quant_layer(layer_number):
        assert active_quant_layers[-1] == layer_number

    @contextmanager
    def quant_context_factory(config, layer_number):
        active_quant_layers.append(layer_number)
        try:
            yield
        finally:
            active_quant_layers.pop()

    def run(overlap):
        block = ShortcutMoEBlock(
            *_fake_shortcut_pair(config, assert_quant_layer), overlap_a2a=overlap
        )
        monkeypatch.setattr(
            block, "_moe_router_preprocess", block.moe_layer.shortcut_route_preprocess
        )
        monkeypatch.setattr(block, "_moe_shared_experts", block.moe_layer.shortcut_shared_experts)
        if overlap:
            monkeypatch.setattr(
                block,
                "_launch_dispatch",
                lambda route_input, route_probs, async_op=False: block.moe_layer.mlp.dispatch(
                    route_input, route_probs
                ),
            )
            monkeypatch.setattr(
                block,
                "_wait_dispatch",
                lambda dispatched_input, dispatched_probs: (dispatched_input, dispatched_probs),
            )
            monkeypatch.setattr(
                block,
                "_launch_combine",
                lambda output, async_op=False: block.moe_layer.mlp.combine(output),
            )
            monkeypatch.setattr(block, "_wait_combine", lambda combined_output: combined_output)

        hidden_states = torch.arange(1.0, 5.0, requires_grad=True)
        output, _ = block.forward_interface(
            hidden_states=hidden_states,
            aux_inputs=AuxInputs(quant_context_factory=quant_context_factory),
        )
        output.sum().backward()
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in block.named_parameters()
            if parameter.grad is not None
        }
        gradients["hidden_states"] = hidden_states.grad.detach().clone()
        return output, gradients

    monkeypatch.setattr(
        torch.cuda, "Event", lambda *args, **kwargs: SimpleNamespace(record=lambda stream: None)
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    serial_output, serial_gradients = run(overlap=False)
    overlap_output, overlap_gradients = run(overlap=True)

    torch.testing.assert_close(overlap_output, serial_output)
    assert overlap_gradients.keys() == serial_gradients.keys()
    for name in overlap_gradients:
        torch.testing.assert_close(overlap_gradients[name], serial_gradients[name])


def test_shortcut_norm_recompute_and_offload(monkeypatch):
    """The shortcut path wires pre-norm recompute and post-norm offload together."""
    from megatron.core.models.hybrid import shortcut_block as shortcut_block_module

    calls = {}

    class RecordingCheckpoint:
        def checkpoint(self, run_function, hidden_states):
            calls["checkpoint_input"] = hidden_states
            calls["checkpoint_output"] = run_function(hidden_states)
            return calls["checkpoint_output"]

        def discard_output_and_register_recompute(self, hook_tensor):
            calls["recompute_hook"] = hook_tensor

    class RecordingOffload:
        def __init__(self, enabled, tensor, name):
            calls["offload_enabled"] = enabled
            calls["offload_input"] = tensor
            calls["offload_name"] = name
            self.tensor = tensor

        def __enter__(self):
            calls["offload_entered"] = True
            return self.tensor

        def __exit__(self, *_args):
            calls["offload_exited"] = True

        def group_offload(self, tensor, forced_released_tensors=None):
            calls["offloaded_tensor"] = tensor
            calls["forced_released_tensors"] = forced_released_tensors
            return tensor

    monkeypatch.setattr(shortcut_block_module, "CheckpointWithoutOutput", RecordingCheckpoint)
    monkeypatch.setattr(
        shortcut_block_module, "_get_offloading_interface", lambda: RecordingOffload
    )

    config = _shortcut_config()
    config.recompute_granularity = "selective"
    config.recompute_modules = ["shortcut_pre_mlp_layernorm"]
    config.fine_grained_activation_offloading = True
    config.offload_modules = ["shortcut_post_norm"]

    moe_layer = _FakeMoE(config)
    mlp = moe_layer.mlp
    mlp.route = lambda hidden_states, padding_mask=None, packed_seq_params=None: (
        torch.ones_like(hidden_states),
        torch.ones_like(hidden_states, dtype=torch.bool),
    )
    mlp.preprocess = (
        lambda hidden_states, probs, routing_map, padding_mask=None, packed_seq_params=None: (
            hidden_states,
            probs,
        )
    )
    mlp.dispatch = lambda hidden_states, probs: (hidden_states, probs)
    mlp.routed_experts_compute = lambda hidden_states, probs: (hidden_states + probs, None)

    def combine(routed_output):
        calls["combined_output"] = routed_output * 2
        return calls["combined_output"]

    mlp.combine = combine
    mlp.shared_experts_compute = torch.zeros_like
    mlp.postprocess = lambda combined_output, shared_expert_output: combined_output
    moe_layer._apply_mlp_bda_step = (
        lambda output_with_bias, residual, mlp_state=(): output_with_bias[0] + residual
    )

    block = ShortcutMoEBlock(_FakeCompute(config), moe_layer, overlap_a2a=False).cuda()
    hidden_states = torch.randn(
        2, 1, config.hidden_size, device=torch.cuda.current_device(), requires_grad=True
    )

    @contextmanager
    def quant_context_factory(*_args):
        yield

    output, _ = block.forward_interface(
        hidden_states=hidden_states,
        aux_inputs=AuxInputs(quant_context_factory=quant_context_factory),
    )
    output.sum().backward()

    assert calls["checkpoint_input"] is hidden_states
    assert calls["recompute_hook"] is calls["combined_output"]
    assert block.shortcut_pre_mlp_layernorm_checkpoint is None
    assert calls["offload_enabled"]
    assert calls["offload_name"] == "shortcut_post_norm"
    assert calls["offload_input"] is calls["combined_output"]
    assert calls["offload_entered"] and calls["offload_exited"]
    assert calls["forced_released_tensors"][0] is calls["offload_input"]
    assert hidden_states.grad is not None


# ------------------------------------------- fused residual seams (moe_shortcut_wide_residual_norm_fusion)


def _fused_config(**overrides):
    options = dict(
        normalization="RMSNorm",
        params_dtype=torch.bfloat16,
        bf16=True,
        fp32_residual_connection=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        add_bias_linear=False,
        moe_shortcut_connection=True,
        moe_shortcut_wide_residual_norm_fusion=True,
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_token_dispatcher_type="alltoall",
        moe_shared_expert_intermediate_size=128,
        wide_residual=WideResidualConfig(num_streams=3, learned_retention=True),
    )
    return TransformerConfig(**(options | overrides))


# Overrides for a stack without shortcut blocks: every MoE layer is standalone.
NO_SHORTCUT = dict(moe_shortcut_connection=False, moe_shortcut_parallel=False)
BF16_RESIDUAL = dict(fp32_residual_connection=False)
MXFP8 = dict(fp8="e4m3", fp8_recipe="mxfp8")
GDP = "gated_delta_product"
GDP_DIMS = dict(hidden=2048, mamba_num_heads=8, mamba_state_dim=64)


def _residual_replay(interval=None, *other_modules):
    return dict(
        recompute_granularity="selective",
        recompute_modules=["residual_stream", *other_modules],
        residual_stream_recompute_num_layers=interval,
    )


def _hybrid_model(
    pattern, *, stack="hybrid", spec_module=specs, hidden=3072, optimized=False, **overrides
):
    """Build the requested stack using the training or inference variant of its spec."""
    from megatron.training.argument_utils import _hybrid_inference_stack_spec
    from megatron.training.models.hybrid import HybridModelConfig, resolve_hybrid_stack_spec

    options = dict(
        num_layers=len(pattern.split("/")[0]),
        hidden_size=hidden,
        num_attention_heads=hidden // 64,
        mamba_num_heads=4,
        mamba_head_dim=64,
        mamba_num_groups=2,
        mamba_state_dim=32,
        linear_key_head_dim=32,
        linear_value_head_dim=64,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        ffn_hidden_size=256,
        moe_router_topk=2,
        moe_router_pre_softmax=True,
        moe_router_dtype="fp32",
        inference_grouped_gemm_backend="torch",
        moe_shared_expert_intermediate_size=256,
        moe_grouped_gemm=True,
        gated_linear_unit=True,
        activation_func=F.silu,
        moe_shortcut_parallel=True,
        transformer_impl="inference_optimized" if optimized else "transformer_engine",
    )
    config = _fused_config(**(options | overrides))
    name = f"wide_residual_{stack}_stack_spec"
    if optimized:
        base = _hybrid_inference_stack_spec([spec_module.__name__, name], wide_residual=True)
        assert base is not None
    else:
        base = getattr(spec_module, name)
    spec = resolve_hybrid_stack_spec(HybridModelConfig(transformer=config, hybrid_stack_spec=base))
    model = HybridModel(
        config, spec, vocab_size=128, max_sequence_length=2048, hybrid_layer_pattern=pattern
    )
    fused = config.moe_shortcut_wide_residual_norm_fusion
    assert any(isinstance(m, WriteReadNorm) for m in model.decoder.modules()) == fused
    blocks = [b for b in model.decoder.layers if isinstance(b, ShortcutMoEBlock)]
    assert bool(blocks) == (config.moe_shortcut_connection and "E" in pattern.split("/")[0])
    assert all(b.fuses_residual_seams == fused for b in blocks)
    return model.cuda()


def _unfused_keys(model, tensors):
    """Use the checkpoint mappings for both parameter gradients and state dicts."""
    mapped = tensors.copy()
    for path, module in model.named_modules():
        spec = getattr(module, "submodules_config", module)
        for src, dst in getattr(spec, "sharded_state_dict_keys_map", {}).items():
            prefix = f"{path}.{src}"
            for key in tuple(mapped):
                if key.startswith(prefix):
                    mapped[f"{path}.{dst}" + key.removeprefix(prefix)] = mapped.pop(key)
    assert len(mapped) == len(tensors)
    return mapped


def _unfused_twin(fused, pattern, **options):
    """Copy the fused weights using the unfused checkpoint keys."""
    plain = _hybrid_model(pattern, **options, moe_shortcut_wide_residual_norm_fusion=False)
    plain.load_state_dict(_unfused_keys(fused, fused.state_dict()), strict=True)
    return plain


def _model_pair(pattern, **options):
    fused = _hybrid_model(pattern, **options)
    return fused, _unfused_twin(fused, pattern, **options)


def _train_step(model, ids, *, positions=None, **kwargs):
    """Return logits and gradients under the common checkpoint names."""
    model.zero_grad(set_to_none=True)
    if positions is None:
        positions = torch.arange(ids.size(1), device=ids.device)[None]
    logits = model(ids, positions, None, **kwargs)
    logits.float().square().mean().backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    if model.config.moe_shortcut_wide_residual_norm_fusion:
        grads = _unfused_keys(model, grads)
    return logits.detach(), grads


def _assert_same_step(actual, expected):
    logits, grads = actual
    ref_logits, ref_grads = expected
    assert grads.keys() == ref_grads.keys()
    assert bytes_equal(logits, ref_logits)
    for name, grad in grads.items():
        assert bytes_equal(grad, ref_grads[name]), name


def _perturb_embedding(_module, _inputs, output):
    """Measure rounding sensitivity with one relative BF16 ulp on the unfused input."""
    return output * (1 + 2**-7)


def _compare_training_step(model, plain, ids, **kwargs):
    """Compare identical training inputs and return the fused step for exact checks."""
    actual = _train_step(model, ids, **kwargs)
    reference, grads = _train_step(plain, ids, **kwargs)
    tp = model.config.tensor_model_parallel_size

    def errors(logits, gradients):
        assert gradients.keys() == grads.keys()
        # Controller gradients nearly cancel at init. Kernel tests check them against FP64.
        relative = []
        for name, grad in gradients.items():
            assert torch.isfinite(grad).all(), name
            if name.endswith(("map.logit", "retention_logit")):
                continue
            ref = grads[name].float()
            scale = ref.norm().clamp_min(1e-12 if tp > 1 else 1e-20)
            relative.append((grad.float() - ref).norm() / scale)
        return logits.float() - reference.float(), torch.stack(relative)

    diff, relative = errors(*actual)
    if tp > 1:
        # Compare the full vocabulary across shards and the gradients local to this rank.
        norms = torch.stack((diff.square().sum(), reference.float().square().sum()))
        torch.distributed.all_reduce(norms, group=model.output_layer.tp_group)
        assert (norms[0] / norms[1]).sqrt() < 0.06
        assert relative.max() < 0.20
    else:
        with plain.embedding.register_forward_hook(_perturb_embedding):
            noise, grad_noise = errors(*_train_step(plain, ids, **kwargs))
        assert diff.abs().max() <= 2 * noise.abs().max()
        assert relative.median() <= 2 * grad_noise.median()
        assert relative.max() <= 2 * grad_noise.max()
    return actual


@pytest.mark.parametrize("mxfp8", [False, True], ids=["bf16", "mxfp8"])
@seam.REQUIRES_FUSED_BACKWARD
def test_replay_isolated_between_forwards(model_parallel, mxfp8):
    """Two pending training graphs survive evaluation and backward in reverse order."""
    model = _hybrid_model(
        "----", hidden=2048 if mxfp8 else 256, **_residual_replay(2), **(MXFP8 if mxfp8 else {})
    )
    first, *_, last = model.decoder.layers
    fc1 = last.mlp.linear_fc1
    positions = torch.arange(2048, device="cuda")[None]
    inputs = [((positions + offset) % 128, positions, None) for offset in (0, 1)]

    def gradients(output):
        weights = first.mlp.linear_fc1.weight, fc1.weight
        return torch.autograd.grad(output.float().square().mean(), weights)

    expected = [gradients(model(*args)) for args in inputs]
    assert not torch.equal(expected[0][-1], expected[1][-1])
    activations = []
    fc1.register_forward_hook(lambda _, args, output: activations.append(output[0]))
    last.eval()
    logits = [model(*args) for args in inputs]
    if mxfp8:
        # A loss upstream of the closing write cannot supply replayed columns.
        with pytest.raises(RuntimeError, match="before the closing residual write"):
            torch.autograd.grad(activations[-1].float().sum(), fc1.weight, retain_graph=True)
    with torch.no_grad(), patch.object(seam.ReplayInterval, "record", side_effect=AssertionError):
        model.eval()(*inputs[0])
    for output, reference in reversed(list(zip(logits, expected, strict=True))):
        torch.testing.assert_close(gradients(output), reference, rtol=0, atol=0)


@seam.REQUIRES_FUSED_BACKWARD
def test_nested_stacks_keep_separate_intervals(model_parallel):
    outer, inner = [_hybrid_model("---", hidden=256, **_residual_replay()) for _ in range(2)]
    ids = torch.randint(128, (1, 1024), device="cuda")
    expected = _train_step(outer, ids)
    nested = []
    outer.decoder.layers[1].register_forward_hook(
        lambda *_: nested.append(inner(ids, torch.arange(1024, device="cuda")[None], None))
    )
    _assert_same_step(_train_step(outer, ids), expected)
    nested[0].float().square().mean().backward()


def test_fusion_leaves_ordinary_width_mtp_unfused(model_parallel):
    """A fused decoder's MTP stack (ordinary-width shortcut pairs) builds with plain seams."""
    recipe = _gemm_recipe("mtp.*.compute_layer.self_attention.linear_proj", mxfp8=False)
    model = _hybrid_model(
        "M*E-/*E/*E", hidden=256, mtp_num_layers=2, mtp_use_repeated_layer=True, quant_recipe=recipe
    )
    mtp_blocks = [m for m in model.mtp.modules() if isinstance(m, ShortcutMoEBlock)]
    assert mtp_blocks and not any(block.fuses_residual_seams for block in mtp_blocks)
    assert all(b.compute_layer.self_attention.linear_proj.te_quant_params for b in mtp_blocks)


def _inference_logits(model, context, ids, positions):
    return model(
        ids, positions, None, inference_context=context, runtime_gather_output=True
    ).clone()


def _static_prefill_decode(model, batch=2, prefill=96, decode=3):
    length = prefill + decode
    ids = torch.randint(0, 128, (batch, length), device="cuda")
    positions = torch.arange(length, device="cuda").expand(batch, -1)
    context = StaticInferenceContext(batch, 128)
    outputs = []
    for start in (0, *range(prefill, length)):
        context.sequence_len_offset = start
        if start:
            context.enable_decode_mode()
        step = slice(start, start + 1 if start else prefill)
        outputs.append(_inference_logits(model, context, ids[:, step], positions[:, step]))
    return outputs


def _dynamic_prefill_decode(model):
    from megatron.core.inference.config import InferenceConfig, MambaInferenceStateConfig
    from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
    from megatron.core.inference.inference_request import DynamicInferenceRequest
    from megatron.core.inference.sampling_params import SamplingParams

    torch.manual_seed(0)
    prompts = [torch.randint(0, 128, (length,), device="cuda") for length in (64, 96)]
    context = DynamicInferenceContext(
        model_config=model.config,
        inference_config=InferenceConfig(
            max_sequence_length=128,
            buffer_size_gb=0.1,
            block_size_tokens=256,
            max_requests=4,
            max_tokens=256,
            materialize_only_last_token_logits=True,
            mamba_inference_state_config=MambaInferenceStateConfig.from_model(model),
        ),
    )

    def request(index, prompt, tokens):
        sampling = SamplingParams(num_tokens_to_generate=tokens)
        request = DynamicInferenceRequest(
            request_id=index, prompt_tokens=prompt, sampling_params=sampling
        )
        context.add_request(request)

    for index, prompt in enumerate(prompts):
        request(index, prompt, 4)
    outputs = []
    for step in range(4):
        context.initialize_attention_state()
        outputs.append(_inference_logits(model, context, *context.current_input_and_position_ids()))
        active = context.get_active_request_count()
        if step < 3:
            tokens = torch.tensor([17, 23, 29])[:active]
            context.update_requests(torch.ones(active, dtype=torch.bool), tokens)
        if step == 0:  # decode and prefill requests in one step
            request(2, prompts[0][:32], 3)
    return outputs


def _track_mxfp8_inputs(model):
    """Return the set of expected consumers that haven't seen their activation yet."""
    pending = set()
    tp = model.config.tensor_model_parallel_size

    def watch(module, dtype=MXFP8Tensor):
        def check(module, args):
            activation = args[0]
            assert type(activation) is dtype
            if tp > 1 and dtype is MXFP8Tensor:
                gathered = module.parallel_mode == "column" and module.sequence_parallel
                assert activation._with_gemm_swizzled_scales == (not gathered)
            pending.discard(module)

        pending.add(module)
        module.register_forward_pre_hook(check)

    for layer in model.decoder.layers[1:]:
        if isinstance(layer, ShortcutMoEBlock):
            mlp = layer.moe_layer.mlp
            watch(mlp.router, torch.Tensor)
            watch(mlp.fc1_latent_proj)
            watch(mlp.shared_experts.linear_fc1)
            layer = layer.compute_layer
        (consumer,) = layer.seam_read_consumers()
        watch(consumer, torch.Tensor if getattr(layer, "is_moe_layer", False) else MXFP8Tensor)
    return pending


@pytest.mark.parametrize(
    "pattern,execute,options",
    [
        pytest.param(
            "-M-",
            partial(_static_prefill_decode, batch=1, prefill=32, decode=1),
            dict(optimized=True, fp8_param=True, stack=GDP, **GDP_DIMS, **MXFP8),
            marks=seam.QUALIFIED,
            id="mxfp8",
        ),
        ("M-MMEMEM-M-", _static_prefill_decode, BF16_RESIDUAL),
        ("M*EME", _static_prefill_decode, {}),
        ("MEME*", _dynamic_prefill_decode, dict(stack=GDP, optimized=True)),
        ("GEGE*", _dynamic_prefill_decode, {}),
        ("M*E-EEME", _dynamic_prefill_decode, dict(optimized=True, **NO_SHORTCUT)),
    ],
)
def test_fused_seams_inference_matches_unfused(model_parallel, pattern, execute, options):
    model, plain = _model_pair(pattern, **options)
    if model.config.fp8:
        from megatron.core.inference.quantization.utils import quantize_model_to_mxfp8

        for m in (model, plain):
            quantize_model_to_mxfp8(m.eval(), backend="triton")
    pending = _track_mxfp8_inputs(model) if model.config.fp8 else set()

    def run(m):
        torch.manual_seed(1)
        return execute(m.eval())

    with torch.inference_mode(), InferenceMode.active():
        fused, unfused = run(model), run(plain)
    assert not pending
    for a, b in zip(fused, unfused, strict=True):
        # Fused reads normalize the FP32 mix, while unfused reads round to BF16 first.
        if model.config.fp8:
            # Quantization can move individual values across FP8 rounding boundaries.
            assert a.shape == b.shape
            assert (a.float() - b.float()).norm() < 0.1 * b.float().norm()
        else:
            torch.testing.assert_close(a.float(), b.float(), rtol=0, atol=0.1)


@pytest.mark.parametrize(
    "pattern,interval,depths,overrides",
    [
        ("M-MMEMEM-M-", 2, [2, 1, 2, 2, 2, 1], {}),
        ("M-MEMMEM-M-", 4, [4, 4, 2], BF16_RESIDUAL),
        ("MEME", 2, [2, 1], dict(stack=GDP, gdp_backend="fla")),
        ("*GE-*E", 3, [3, 2], {}),
        ("M*E-EEME", 2, [2, 2, 2, 1], NO_SHORTCUT),
        ("*EE-E*", None, [5], BF16_RESIDUAL | NO_SHORTCUT),
        ("-*E-", 1, [1, 2], {}),
    ],
)
@seam.REQUIRES_FUSED_BACKWARD
def test_fused_seams_training_matches_unfused(model_parallel, pattern, interval, depths, overrides):
    """Compare with BF16 rounding noise and require bitwise parity with replay enabled."""
    options = dict(layernorm_epsilon=1e-6, **overrides)
    model, plain = _model_pair(pattern, **options)
    reads = [m for m in model.decoder.modules() if isinstance(m, WriteReadNorm)]
    assert all(read.eps == 1e-6 for read in reads)
    moved = {read.norm for read in reads if read.norm is not None}
    ready = set()
    for norm in moved:
        setattr(norm.weight, PARAM_READY_CALLBACK_ATTR, lambda norm=norm: ready.add(norm))
    ids = torch.randint(0, 128, (1, 1024), device="cuda")

    replay_model = _hybrid_model(pattern, **_residual_replay(interval), **options)
    replay_model.load_state_dict(model.state_dict())
    with patch.object(
        replay_kernel, "replay_interval", wraps=replay_kernel.replay_interval
    ) as replay:
        fused = _compare_training_step(model, plain, ids)
        assert ready == moved and not replay.called
        replayed = _train_step(replay_model, ids)
        # The final write has no following read. Backward replays intervals in reverse order.
        assert [len(call.args[1]) for call in reversed(replay.call_args_list)] == depths
    _assert_same_step(replayed, fused)


@seam.QUALIFIED
def test_fused_seams_distributed_optimizer_steps(model_parallel):
    """Compare next-token losses and learned RMSNorm updates across two distributed Adam steps."""
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads

    torch.manual_seed(77)
    pattern = "-*E-"
    options = dict(hidden=2048, moe_latent_size=256, gradient_accumulation_fusion=True, **MXFP8)
    fused = _hybrid_model(pattern, **options, **_residual_replay(2))
    unfused = _unfused_twin(fused, pattern, **options)
    control = _unfused_twin(fused, pattern, **options)
    # Adam amplifies sign changes in small gradients.
    control.embedding.register_forward_hook(_perturb_embedding)
    norm = fused.decoder.layers[-1].residual_read_mlp.weight
    rng = torch.Generator(device="cuda").manual_seed(71 + Utils.rank)
    batches = torch.randint(128, (2, 1, 2049), device="cuda", generator=rng)
    positions = torch.arange(2048, device="cuda")[None]

    def train(model, weight):
        ddp = DistributedDataParallel(
            model.config,
            DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=True),
            model,
        )
        ddp.broadcast_params()
        # One BF16 ulp at the norm's initial weight of 1 makes its updates observable.
        config = OptimizerConfig(
            bf16=True, lr=2**-7, weight_decay=0, use_distributed_optimizer=True
        )
        optimizer = get_megatron_optimizer(config, [ddp])
        steps = []
        for tokens in batches:
            before = weight.detach().float().clone()
            ddp.zero_grad_buffer()
            optimizer.zero_grad()
            loss = ddp(tokens[:, :-1], positions, None, labels=tokens[:, 1:]).float().mean()
            loss.backward()
            finalize_model_grads([ddp])
            success, _, _ = optimizer.step()
            assert success
            steps.append((loss.detach(), weight.detach().float() - before))
        return steps

    actual = train(fused, norm)
    reference = train(unfused, unfused.decoder.layers[-1].mlp.linear_fc1.layer_norm_weight)
    perturbed = train(control, control.decoder.layers[-1].mlp.linear_fc1.layer_norm_weight)
    for (loss, update), (expected_loss, expected), (_, noisy) in zip(actual, reference, perturbed):
        torch.testing.assert_close(loss, expected_loss, rtol=0.005, atol=0)
        assert (update - expected).norm() <= (noisy - expected).norm() < expected.norm()


def _gemm_recipe(pattern, *, mxfp8):
    from megatron.core.quantization.quant_config import GlobMatcher, RecipeConfig

    training = {}
    if mxfp8:
        training = dict(fp8_quantization_recipe="mxfp8", override_nonquantized_autocast=True)
    params = dict(transformer_engine_config_type="TEQuantizationParams", training_recipe=training)
    return RecipeConfig(matchers=[GlobMatcher(pattern, "gemm")], config_dict={"gemm": params})


def test_shortcut_quant_names_follow_grouped_layers(model_parallel):
    """A pair occupies one recipe index, including for layers after the pair."""
    model = _hybrid_model("*E-*E", hidden=256)
    for path in (
        "decoder.layers.0.compute_layer.self_attention.linear_proj",
        "decoder.layers.0.moe_layer.mlp.shared_experts.linear_fc1",
        "decoder.layers.1.mlp.linear_fc1",
        "decoder.layers.2.compute_layer.self_attention.linear_proj",
    ):
        assert model.get_submodule(path).quant_module_name == path


def test_stack_links_with_grouped_precision_names(model_parallel):
    path = "layers.1.compute_layer.self_attention.linear_proj"
    recipe = _gemm_recipe("decoder." + path, mxfp8=True)
    stack = _hybrid_model("-*E", hidden=2048, quant_recipe=recipe).decoder
    assert stack.get_submodule(path).te_quant_params is not None
    read = stack.layers[1].compute_layer.residual_read_self_attn
    next_read = stack.layers[1].moe_layer.residual_read_mlp
    assert read.output_format == "bf16"
    assert next_read.update_formats == ("mxfp8",)


def test_seams_use_finalized_model_recipe(model_parallel):
    from megatron.core.models.hybrid.hybrid_layer_allocation import validate_segment_layers

    config = _fused_config(hidden_size=2048)
    layers = validate_segment_layers("--", config)
    layers[1].quant_recipe = _gemm_recipe("decoder.layers.1.mlp.linear_fc1", mxfp8=True)
    spec = specs.wide_residual_hybrid_stack_spec
    stack = HybridModel(
        config, spec, vocab_size=128, max_sequence_length=32, hybrid_layer_config_list=layers
    ).decoder

    # The model-wide BF16 recipe takes precedence over the layer's MXFP8 override.
    assert stack.layers[1].mlp.linear_fc1.te_quant_params is None
    assert stack.layers[1].residual_read_mlp.output_format == "bf16"


@pytest.mark.parametrize(
    "options,middle_format,outer_format",
    [
        (dict(**MXFP8, fp8_recipe_attrs={"backward_override": "high_precision"}), "bf16", "bf16"),
        ({}, "mxfp8", "bf16"),
        (MXFP8, "bf16", "mxfp8"),
    ],
)
@seam.REQUIRES_FUSED_BACKWARD
def test_precision_overrides_match_unfused(model_parallel, options, middle_format, outer_format):
    """Check both sides of a precision boundary, including the high-precision backward override."""
    if middle_format != outer_format:
        recipe = _gemm_recipe("*layers.1.mlp.linear_fc*", mxfp8=middle_format == "mxfp8")
        options = dict(**options, quant_recipe=recipe)
    model, plain = _model_pair("---", hidden=2048, **options)
    _, middle, last = model.decoder.layers
    middle_read, last_read = middle.residual_read_mlp, last.residual_read_mlp
    assert middle_read.update_formats == (last_read.output_format,) == (outer_format,)
    assert last_read.update_formats == (middle_read.output_format,) == (middle_format,)
    ids = torch.randint(128, (1, 2048), device="cuda")
    _compare_training_step(model, plain, ids)
    assert torch.isfinite(middle.mlp.linear_fc1.weight.grad).all()


@pytest.mark.parametrize(
    "model_parallel,sequence_parallel,pattern,options",
    [
        (1, False, "-*E*E-", BF16_RESIDUAL),
        (1, False, "-*E*E-", _residual_replay(2)),
        (1, False, "-*E*E-", BF16_RESIDUAL | _residual_replay(2, "shared_experts")),
        (1, False, "-*E-EE*E", NO_SHORTCUT | _residual_replay()),
        (2, True, "---", NO_SHORTCUT | _residual_replay(2)),
        (2, False, "---", NO_SHORTCUT | _residual_replay(2)),
        (2, True, "-*E-", _residual_replay(2)),
        (4, True, "-*E-", _residual_replay(2)),
    ],
    indirect=["model_parallel"],
)
@seam.REQUIRES_FUSED_BACKWARD
def test_mxfp8_training_matches_unfused(model_parallel, sequence_parallel, pattern, options):
    """Check actual GEMM operands, logits and gradients across TP and replay configurations."""
    tp = model_parallel
    if options.get("moe_shortcut_connection", True):
        options = dict(moe_latent_size=256, **options)
    model, plain = _model_pair(
        pattern,
        hidden=2048,
        tensor_model_parallel_size=tp,
        sequence_parallel=sequence_parallel,
        **MXFP8,
        **options,
    )
    pending = _track_mxfp8_inputs(model)
    tokens = 2048 * tp if sequence_parallel else 2048
    # All TP ranks need the same inputs, with distinct tokens on each sequence shard.
    positions = torch.arange(tokens, device="cuda")[None]
    ids = (positions * 17 + positions // 97) % 128
    fused = _compare_training_step(model, plain, ids)
    assert not pending

    # Disabling fused gradient handoff makes TE cast the same gradients itself.
    if tp == 1:
        reads = [m for m in model.decoder.modules() if isinstance(m, WriteReadNorm)]
        if model.config.moe_shortcut_connection:
            assert any(read.update_formats == ("mxfp8", "mxfp8") for read in reads)
        for read in reads:
            read.update_formats = None
        _assert_same_step(fused, _train_step(model, ids))


_BLOCK_GRAPH = dict(cuda_graph_impl="local", inference_cuda_graph_scope="block")


@pytest.mark.parametrize(
    "overrides,message",
    [
        (dict(recompute_granularity="selective", recompute_modules=[m]), f"{m}'] recompute")
        for m in ("layernorm", "shortcut_pre_mlp_layernorm")
    ]
    + [
        (dict(moe_shortcut_post_norm=True), "moe_shortcut_post_norm"),
        (dict(add_bias_linear=True), "add_bias_linear"),
        (dict(wide_residual=WideResidualConfig(num_streams=7)), "num_streams"),
        (dict(residual_stream_recompute_num_layers=2), "requires selective recomputation"),
        (_residual_replay() | _BLOCK_GRAPH, "requires cuda_graph_impl='none'"),
        (dict(**MXFP8, hidden_size=1536), "MXFP8 at a hidden_size"),
        (dict(moe_shared_expert_intermediate_size=None), "shortcut blocks without a shared expert"),
        (dict(**_BLOCK_GRAPH, cuda_graph_modules=["mamba"]), "per-layer CUDA graphs"),
    ]
    + [
        (MXFP8 | {flag: True}, f"MXFP8 shortcut blocks with {flag}")
        for flag in ("moe_shared_expert_gate", "use_grouped_gemm_for_shared_expert")
    ],
)
def test_fusion_rejects_unsupported_config(overrides, message):
    with pytest.raises(ValueError, match=message):
        _fused_config(**overrides)
    if "shortcut blocks" in message:
        # A standalone MoE layer takes its read whole (BF16): no shortcut-block requirement.
        _fused_config(**(overrides | NO_SHORTCUT | {"hidden_size": 2048}))


def test_fusion_rejects_batch_first_mamba_mxfp8(model_parallel):
    with pytest.raises(ValueError, match="batch-first Mamba training"):
        _hybrid_model("-M-", hidden=2048, mamba_num_heads=32, mamba_state_dim=64, **MXFP8)


def test_fusion_preserves_norm_checkpoints_and_optimizer_groups(model_parallel):
    """Compare every distributed key (including TE state) and load a plain checkpoint."""

    from megatron.core.optimizer import _get_param_groups, get_standard_config_overrides

    def keys(model):
        return {
            v.key: getattr(v, "local_shape", None)
            for v in model.sharded_state_dict().values()
            if hasattr(v, "key")
        }

    fused, plain = _model_pair("M-G*EMEM-", hidden=256)
    assert keys(fused) == keys(plain)
    params = dict(fused.named_parameters())
    weights = {
        name: p
        for name, p in _unfused_keys(fused, params).items()
        if name not in params and name.endswith("weight")
    }
    assert len(weights) == 10  # Eight incoming reads and two shortcut router norms.
    for multiplier in (None, 0.5):
        config = OptimizerConfig(lr=0.1, rmsnorm_weight_decay_mult=multiplier)
        groups = _get_param_groups([fused, plain], config, get_standard_config_overrides(config))
        decay = {p: group["wd_mult"] for group in groups for p in group["params"]}
        for name, weight in weights.items():
            assert decay[weight] == decay[plain.get_parameter(name)] == (multiplier or 0.0)

    with torch.no_grad():
        for index, name in enumerate(weights, start=2):
            plain.get_parameter(name).fill_(index)
    fused.load_state_dict(plain.state_dict(), strict=True)
    for name, weight in weights.items():
        torch.testing.assert_close(weight, plain.get_parameter(name))


@pytest.mark.parametrize("optimized", [False, True], ids=["training", "inference"])
@seam.QUALIFIED
def test_gdp_dsa_fuses_residuals_with_shared_indexer_input(model_parallel, optimized):
    from megatron.core.transformer.experimental_attention_variant import dsa_layer_specs

    model = _hybrid_model(
        "-M*",
        stack="gdp_dsa",
        spec_module=dsa_layer_specs,
        optimized=optimized,
        num_attention_heads=16,
        num_query_groups=1,
        gated_linear_unit=False,
        activation_func=F.gelu,
        gdp_num_householder=3,
        gdp_backend="fla",
        experimental_attention_variant="dsa",
        dsa_indexer_mode="simplified",
        dsa_kernel_backend="reference",
        dsa_indexer_topk=16,
        dsa_indexer_head_dim=64,
        **GDP_DIMS,
        **({} if optimized else MXFP8),
    ).train(not optimized)
    _, gdp, dsa = model.decoder.layers
    assert isinstance(gdp.residual_read, WriteReadNorm)
    read = dsa.residual_read_self_attn
    assert isinstance(read, WriteReadNorm) and read.output_format == "bf16"
    qkv, indexer = dsa.self_attention.linear_qkv, dsa.self_attention.core_attention.indexer
    assert not hasattr(qkv, "layer_norm_weight")
    inputs = []
    for linear in (qkv, indexer.linear_q):
        linear.register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach()))
    if optimized:
        with torch.inference_mode(), InferenceMode.active():
            (logits,) = _static_prefill_decode(model, batch=1, prefill=64, decode=0)
    else:
        logits, _ = _train_step(model, torch.randint(128, (1, 2048), device="cuda"))
        assert torch.isfinite(read.weight.grad).all() and read.weight.grad.count_nonzero()
    assert torch.isfinite(logits).all()
    qkv_input, indexer_input = inputs
    assert type(indexer_input) is torch.Tensor and indexer_input.dtype == torch.bfloat16
    assert qkv_input.data_ptr() == indexer_input.data_ptr()


def test_fusion_links_shortcut_across_precision_boundary(model_parallel):
    """The compute layer is BF16 but its shortcut feeds the next layer's MXFP8 projection."""
    model = _hybrid_model(
        "-*EE-",
        hidden=2048,
        moe_latent_size=64,
        first_last_layers_bf16=True,
        num_layers_at_start_in_bf16=2,
        num_layers_at_end_in_bf16=0,
        **MXFP8,
    )
    _, block, lone_moe, _ = model.decoder.layers
    assert block.compute_layer.residual_read_self_attn.output_format == "bf16"
    assert block.shortcut_residual_read.output_format == "mxfp8_bf16"
    assert block.moe_layer.residual_read_mlp.output_format == "mxfp8"
    assert lone_moe.residual_read_mlp.output_format == "bf16"


def test_fusion_rejects_unsupported_specs(model_parallel, monkeypatch):
    recipe = _gemm_recipe("*layers.1.mlp.linear_fc*", mxfp8=True)
    with pytest.raises(ValueError, match="MXFP8 at a hidden_size"):
        _hybrid_model("---", hidden=256, quant_recipe=recipe)
    with pytest.raises(ValueError, match="at least two layers"):
        _hybrid_model("M", hidden=256)
    layers = specs.wide_residual_hybrid_stack_spec.submodules
    monkeypatch.setattr(layers, "attention_layer", layers.mla_layer)
    with pytest.raises(ValueError, match="cannot fuse layer 2"):
        _hybrid_model("-*-", hidden=256)


@seam.REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize("mxfp8", [False, True])
def test_packed_shortcut_keeps_expert_rows_in_residual_order(model_parallel, mxfp8):
    tokens = 2048 if mxfp8 else 1024
    options = dict(**MXFP8, moe_latent_size=256) if mxfp8 else {}
    model, plain = _model_pair("-*E-", hidden=2048 if mxfp8 else 256, **options)
    ids = torch.randint(0, 128, (1, tokens), device="cuda")
    length = tokens // 4
    offsets = torch.arange(0, tokens + 1, length, dtype=torch.int32, device="cuda")
    rows = torch.arange(tokens, device="cuda")[None]
    positions = rows % length
    mask = (positions > length // 2) & (rows < tokens // 2)
    router_batches = []
    router = model.decoder.layers[1].moe_layer.mlp.router
    router.register_forward_pre_hook(lambda _, args: router_batches.append(args[0].shape[:2]))
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=offsets,
        cu_seqlens_kv=offsets,
        max_seqlen_q=length,
        max_seqlen_kv=length,
    )

    # Same documents, padding and token order. Only the router's logical batch changes.
    inputs = dict(positions=positions, padding_mask=mask)
    reference, grads = _train_step(model, ids, packed_seq_params=packed, **inputs)
    inputs["packed_seq_params"] = replace(packed, tokens_per_sample=tokens // 2)
    actual, packed_grads = _compare_training_step(model, plain, ids, **inputs)
    key = "embedding.word_embeddings.weight"
    ref_grad, grad = grads[key], packed_grads[key]
    assert torch.count_nonzero(ref_grad) and torch.count_nonzero(grad)
    assert router_batches == [(tokens, 1), (tokens // 2, 2)]
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(grad, ref_grad, rtol=0.02, atol=1e-6)


def test_shortcut_rejects_bf16_residual_before_fused_read(model_parallel):
    first, block = _hybrid_model("-*E", hidden=256).decoder.layers
    write = first.residual_write_mlp
    update = torch.zeros(1, 1, 256, device="cuda", dtype=torch.bfloat16)
    residual = update.repeat(1, 1, write.num_streams)
    with torch.no_grad():
        write((update, None), state=(residual,), dropout_probability=0.0, training=False)
        with pytest.raises(ValueError, match="requires an FP32 residual"):
            block._read_shortcut_hidden(residual, recompute_context=None)


def _overlap_block_stub(cuda_graph_impl: str):
    """The few attributes the overlap stream helpers read, without building a model."""
    stream = torch.cuda.Stream()
    block = SimpleNamespace(
        config=SimpleNamespace(cuda_graph_impl=cuda_graph_impl),
        overlap_mode=True,
        moe_layer=SimpleNamespace(mlp=SimpleNamespace(combine=lambda output: output * 2)),
        _get_a2a_overlap_stream=lambda: stream,
    )
    return block, stream


@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "full_iteration_capture"])
def test_overlap_stream_use_marks(monkeypatch, capturing):
    """Which tensors shared between the main and the side stream get a ``record_stream`` mark.

    The dispatch outputs are marked in every mode: they belong to the side stream, whose next
    dispatch does not wait for the whole main stream. The combine input is never marked: a
    reference keeps it alive until the side stream has been joined, which protects it without
    making the allocator hold the block past that point."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    recorded = []
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda tensor, stream: recorded.append((tensor, stream))
    )
    block, _ = _overlap_block_stub("full_iteration")
    main_stream = torch.cuda.current_stream()

    dispatched_input = torch.ones(8, device="cuda")
    dispatched_probs = torch.ones(8, device="cuda")
    returned = ShortcutMoEBlock._wait_dispatch(block, dispatched_input, dispatched_probs)
    assert returned[0] is dispatched_input and returned[1] is dispatched_probs
    assert [(t is dispatched_input or t is dispatched_probs, s) for t, s in recorded] == [
        (True, main_stream),
        (True, main_stream),
    ]

    recorded.clear()
    expert_output = torch.ones(8, device="cuda")
    combined = ShortcutMoEBlock._launch_combine(block, expert_output, async_op=True)
    assert not recorded
    assert ShortcutMoEBlock._wait_combine(block, combined) is combined
    assert len(recorded) == 1 and recorded[0][0] is combined
    torch.testing.assert_close(combined, torch.full_like(combined, 2))


def test_overlapped_combine_input_lives_until_the_join(monkeypatch):
    """forward keeps the combine input referenced until the side stream has been joined.

    The input has no record_stream mark, so dropping the reference before _wait_combine would
    let the main stream reuse its memory while the combine still reads it."""
    monkeypatch.setattr(
        torch.cuda, "Event", lambda *args, **kwargs: SimpleNamespace(record=lambda stream: None)
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    config = TransformerConfig(num_layers=2, hidden_size=4, num_attention_heads=1)
    block = ShortcutMoEBlock(
        *_fake_shortcut_pair(config, lambda layer_number: None), overlap_a2a=True
    )
    monkeypatch.setattr(block, "_moe_router_preprocess", block.moe_layer.shortcut_route_preprocess)
    monkeypatch.setattr(block, "_moe_shared_experts", block.moe_layer.shortcut_shared_experts)
    monkeypatch.setattr(
        block,
        "_launch_dispatch",
        lambda route_input, route_probs, async_op=False: block.moe_layer.mlp.dispatch(
            route_input, route_probs
        ),
    )
    monkeypatch.setattr(
        block,
        "_wait_dispatch",
        lambda dispatched_input, dispatched_probs: (dispatched_input, dispatched_probs),
    )
    combine_input = []
    alive_at_join = []

    def launch_combine(output, async_op=False):
        assert async_op
        combine_input.append(weakref.ref(output))
        return block.moe_layer.mlp.combine(output)

    def wait_combine(combined_output):
        gc.collect()
        alive_at_join.append(combine_input[0]() is not None)
        return combined_output

    monkeypatch.setattr(block, "_launch_combine", launch_combine)
    monkeypatch.setattr(block, "_wait_combine", wait_combine)

    # Without autograd the caller's reference is the only one to the combine input.
    with torch.no_grad():
        block(
            hidden_states=torch.arange(1.0, 5.0),
            attention_mask=None,
            inference_context=None,
            rotary_pos_emb=None,
            sequence_len_offset=None,
            packed_seq_params=None,
            padding_mask=None,
            quant_context_factory=lambda config, layer_number: nullcontext(),
        )
    assert alive_at_join == [True]
    gc.collect()
    assert combine_input[0]() is None
