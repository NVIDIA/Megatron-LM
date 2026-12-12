# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import transformer_engine as te
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor

from megatron.core.fusions.wide_residual_shortcut import ColumnSlot, forward_kernel, replay_kernel
from megatron.core.inference.contexts import StaticInferenceContext
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.hybrid import hybrid_layer_specs as specs
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols as LayerSymbols
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.hybrid.shortcut_block import (
    ShortcutMoEBlock,
    group_layers_into_shortcut_blocks,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.mamba_layer import MambaLayer
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import residual_connection, wide_residual
from megatron.core.transformer.module import TwoStageAttentionLayer
from megatron.core.transformer.residual_connection import ResidualBranchInput, residual_endpoints
from megatron.core.transformer.residual_recompute import build_residual_stream_recompute_plan
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.transformer.wide_residual import (
    StreamwiseSigmoidWideResidualConnection,
    WriteReadNorm,
)
from megatron.core.transformer.wide_residual_config import WideResidualConfig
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

    def forward_pre_attn_and_core_attn(self, hidden_states, **kwargs):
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
def test_shortcut_owns_cp_layout_transitions(monkeypatch, residual_replay):
    config = _shortcut_config()
    attn_layer = _FakeCompute(config)
    moe_layer = _FakeMoE(config)
    block = ShortcutMoEBlock(
        attn_layer, moe_layer, overlap_a2a=False, attn_local_idx=4, moe_local_idx=5
    )
    calls = []
    observed = {}
    attn_context, moe_context = (
        build_residual_stream_recompute_plan(2, 2) if residual_replay else (None, None)
    )
    expected_layer_kwargs = (
        {"residual_stream_recompute_context": attn_context} if residual_replay else {}
    )
    input_padding_mask = torch.tensor([[False, True]])
    moe_padding_mask = torch.tensor([[True, False]])
    masks_by_layout = {"zigzag": moe_padding_mask}

    class RecordingCPLayoutState:
        def prepare_layer(self, layer_idx, hidden_states):
            calls.append(("prepare", layer_idx))
            return hidden_states + layer_idx, f"packed-{layer_idx}"

        def finalize_layer(self, layer_idx, hidden_states):
            calls.append(("finalize", layer_idx))
            return hidden_states + layer_idx

        def get_layer_padding_mask(self, layer_idx, padding_mask, padding_mask_by_layout):
            assert layer_idx == 5
            assert padding_mask is input_padding_mask
            assert padding_mask_by_layout is masks_by_layout
            return moe_padding_mask

    def attn_forward(hidden_states, packed_seq_params=None, **kwargs):
        observed["attn_packed"] = packed_seq_params
        observed["cp_metadata"] = kwargs.get("packed_sequence_cp_metadata")
        assert {
            key: value
            for key, value in kwargs.items()
            if key == "residual_stream_recompute_context"
        } == expected_layer_kwargs
        return (hidden_states,)

    def attn_post(hidden_states, **kwargs):
        assert kwargs == expected_layer_kwargs
        return hidden_states

    def route(shortcut_hidden, padding_mask=None, packed_seq_params=None, recompute_context=None):
        assert recompute_context is attn_context
        observed["route_packed"] = packed_seq_params
        assert padding_mask is moe_padding_mask
        return shortcut_hidden, shortcut_hidden

    def shared(hidden_states, padding_mask=None, packed_seq_params=None, recompute_context=None):
        assert recompute_context is moe_context
        observed["shared_packed"] = packed_seq_params
        assert padding_mask is moe_padding_mask
        return torch.zeros_like(hidden_states), None, hidden_states, ()

    def postprocess(
        residual,
        combined_output,
        shared_expert_output,
        packed_seq_params=None,
        moe_unflatten_mbs=None,
        mlp_state=(),
        recompute_context=None,
    ):
        assert recompute_context is moe_context
        observed["postprocess_packed"] = packed_seq_params
        return residual

    @contextmanager
    def quant_context_factory(*_args):
        yield

    monkeypatch.setattr(attn_layer, "forward_pre_attn_and_core_attn", attn_forward)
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
    output = block(
        hidden_states=hidden_states,
        attention_mask=None,
        inference_context=None,
        rotary_pos_emb=None,
        sequence_len_offset=None,
        packed_seq_params="packed-input",
        padding_mask=input_padding_mask,
        quant_context_factory=quant_context_factory,
        cp_layout_state=RecordingCPLayoutState(),
        packed_sequence_cp_metadata=cp_metadata,
        attn_recompute_context=attn_context,
        moe_recompute_context=moe_context,
        padding_mask_by_layout=masks_by_layout,
    )

    assert calls == [("prepare", 4), ("prepare", 5), ("prepare", 5), ("finalize", 5)]
    assert observed == {
        "attn_packed": "packed-4",
        "cp_metadata": cp_metadata,
        "route_packed": "packed-5",
        "shared_packed": "packed-5",
        "postprocess_packed": "packed-5",
    }
    torch.testing.assert_close(output, hidden_states + 14)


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

    def compute_forward(hidden_states, **kwargs):
        observed["compute_context"] = kwargs["inference_context"]
        return hidden_states + 1, None

    def two_stage(*_args, **_kwargs):
        raise AssertionError("inference must not use the two-stage training path")

    def route(shortcut_hidden, padding_mask=None, packed_seq_params=None, recompute_context=None):
        observed["route_input"] = shortcut_hidden
        return shortcut_hidden, shortcut_hidden

    def shared(hidden_states, padding_mask=None, packed_seq_params=None, recompute_context=None):
        observed["shared_input"] = hidden_states
        return torch.zeros_like(hidden_states), None, hidden_states, ()

    def postprocess(residual, combined_output, shared_expert_output, **_kwargs):
        return residual + combined_output

    @contextmanager
    def quant_context_factory(*_args):
        yield

    monkeypatch.setattr(compute_layer, "forward", compute_forward)
    monkeypatch.setattr(compute_layer, "forward_pre_attn_and_core_attn", two_stage)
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
    InferenceMode.set_active()
    try:
        output = block(
            hidden_states=hidden_states,
            attention_mask=None,
            inference_context=inference_context,
            rotary_pos_emb=None,
            sequence_len_offset=None,
            packed_seq_params=None,
            padding_mask=None,
            quant_context_factory=quant_context_factory,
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
        hidden_states, packed_seq_params=packed
    )
    expected = normalized
    if tokens_per_sample is not None:
        expected = normalized.view(2, 2, config.hidden_size).transpose(0, 1).contiguous()
    assert mbs == (None if tokens_per_sample is None else 2)

    assert torch.equal(shared_expert_output, expected)
    assert residual is layer_residual
    assert mlp_state is layer_mlp_state


def test_eager_overlap_matches_serial_output_and_gradients(monkeypatch):
    """Schedules preserve numerics while each physical layer uses its own quant context."""
    config = TransformerConfig(num_layers=2, hidden_size=4, num_attention_heads=1)
    active_quant_layers = []

    def assert_quant_layer(layer_number):
        assert active_quant_layers[-1] == layer_number

    class FakeCompute(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.layer_number = 1
            self.input_scale = torch.nn.Parameter(torch.tensor(2.0))
            self.output_scale = torch.nn.Parameter(torch.tensor(3.0))

        def forward_pre_attn_and_core_attn(self, hidden_states, **kwargs):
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

        def shortcut_route_preprocess(
            self, shortcut_hidden, padding_mask=None, packed_seq_params=None, recompute_context=None
        ):
            assert recompute_context is None
            assert_quant_layer(1)
            return shortcut_hidden * self.route_scale, shortcut_hidden * self.prob_scale

        def shortcut_shared_experts(
            self, hidden_states, padding_mask=None, packed_seq_params=None, recompute_context=None
        ):
            assert recompute_context is None
            assert_quant_layer(1)
            return hidden_states * self.shared_scale, None, hidden_states, ()

        @staticmethod
        def _maybe_reflatten_from_moe(output, packed_seq_params, mbs):
            return output

        def _apply_mlp_bda_step(self, output_with_bias, residual, mlp_state=()):
            assert_quant_layer(1)
            return output_with_bias[0] + residual

    @contextmanager
    def quant_context_factory(config, layer_number):
        active_quant_layers.append(layer_number)
        try:
            yield
        finally:
            active_quant_layers.pop()

    def run(overlap):
        block = ShortcutMoEBlock(FakeCompute(), FakeMoE(), overlap_a2a=overlap)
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
        output = block(
            hidden_states=hidden_states,
            attention_mask=None,
            inference_context=None,
            rotary_pos_emb=None,
            sequence_len_offset=None,
            packed_seq_params=None,
            padding_mask=None,
            quant_context_factory=quant_context_factory,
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

    output = block(
        hidden_states=hidden_states,
        attention_mask=None,
        inference_context=None,
        rotary_pos_emb=None,
        sequence_len_offset=None,
        packed_seq_params=None,
        padding_mask=None,
        quant_context_factory=quant_context_factory,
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
        moe_shared_expert_intermediate_size=128,
        wide_residual=WideResidualConfig(num_streams=3, learned_retention=True),
    )
    return TransformerConfig(**(options | overrides))


# Overrides for a stack without shortcut blocks: every MoE layer is standalone.
NO_SHORTCUT = dict(moe_shortcut_connection=False, moe_shortcut_parallel=False)
MXFP8 = dict(fp8="e4m3", fp8_recipe="mxfp8")


def _residual_replay(interval=None, *other_modules):
    return dict(
        recompute_granularity="selective",
        recompute_modules=["residual_stream", *other_modules],
        residual_stream_recompute_num_layers=interval,
    )


def _hybrid_model(pattern, mixer="mamba", hidden=3072, optimized=False, blocks=None, **overrides):
    """A small fused HybridModel: M Mamba (GDP with mixer="gdp"), G GDN, * attention, E MoE,
    - MLP-only. ``blocks`` is the expected shortcut-block count (every E's by default, none
    without shortcut connections)."""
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
    family = "gated_delta_product" if mixer == "gdp" else "hybrid"
    spec = getattr(specs, f"wide_residual_{family}{'_inference' * optimized}_stack_spec")
    model = HybridModel(
        config, spec, vocab_size=128, max_sequence_length=128, hybrid_layer_pattern=pattern
    )
    expected = pattern.split("/")[0].count("E") if blocks is None else blocks
    expected = expected if config.moe_shortcut_connection else 0
    blocks = [b for b in model.decoder.layers if isinstance(b, ShortcutMoEBlock)]
    fused = config.moe_shortcut_wide_residual_norm_fusion
    assert len(blocks) == expected and all(
        type(b) is ShortcutMoEBlock and b.fuses_residual_seams == fused for b in blocks
    )
    return model.cuda()


def _backward_logits(model, ids):
    positions = torch.arange(ids.size(1), device=ids.device)[None]
    logits = model(ids, positions, None)
    logits.float().square().mean().backward()
    return logits.detach()


def _train_step(model, tokens):
    _backward_logits(model, torch.randint(0, 128, (1, tokens), device="cuda"))


def _relative_error(actual, expected, floor=1e-12):
    return (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(floor)


@seam.REQUIRES_FUSED_BACKWARD
def test_nested_stacks_keep_separate_replay_intervals(model_parallel, monkeypatch):
    outer, inner = [_hybrid_model("---", hidden=256, **_residual_replay()) for _ in range(2)]
    tokens = torch.randint(128, (1, 1024), device="cuda")
    positions = torch.arange(1024, device="cuda")[None]
    outputs, replays = [], []
    seam.spy(
        monkeypatch, replay_kernel, "replay_interval", lambda *a, **k: replays.append(len(a[1]))
    )
    # Run the inner stack between the outer stack's two writes in the same replay interval.
    outer.decoder.layers[1].register_forward_hook(
        lambda *args: outputs.append(inner(tokens, positions, None))
    )
    outputs.append(outer(tokens, positions, None))
    for logits in outputs:
        logits.float().square().mean().backward()
    assert replays == [2, 2]


@seam.REQUIRES_FUSED_BACKWARD
def test_last_linear_requires_closing_write_for_replay(model_parallel, monkeypatch):
    """Only a downstream closing write may trigger replay, even with two live forwards."""
    model = _hybrid_model("----", hidden=2048, **MXFP8, **_residual_replay(2))
    fc1 = model.decoder.layers[-1].mlp.linear_fc1
    activations, replays = [], []
    fc1.register_forward_hook(lambda _, args, output: activations.append(output[0]))
    seam.spy(
        monkeypatch, replay_kernel, "replay_interval", lambda *a, **k: replays.append(len(a[1]))
    )
    positions = torch.arange(2048, device="cuda")[None]
    weights = (model.decoder.layers[0].mlp.linear_fc1.weight, fc1.weight)
    inputs = [((positions + offset) % 128, positions, None) for offset in (0, 1)]

    def gradients(output):
        return torch.autograd.grad(output.float().square().mean(), weights)

    expected = [gradients(model(*args)) for args in inputs]
    assert replays == [1, 2, 1, 2]
    assert not torch.equal(expected[0][-1], expected[1][-1])
    activations.clear()
    replays.clear()
    logits = [model(*args) for args in inputs]
    assert not replays
    with pytest.raises(RuntimeError, match="before the closing residual write"):
        torch.autograd.grad(activations[-1].float().square().mean(), fc1.weight, retain_graph=True)
    assert not replays
    for output, reference in reversed(list(zip(logits, expected, strict=True))):
        for gradient, want in zip(gradients(output), reference, strict=True):
            torch.testing.assert_close(gradient, want, rtol=0, atol=0)
    assert replays == [1, 2, 1, 2]


@pytest.mark.parametrize("mxfp8", [False, True], ids=["bf16", "mxfp8"])
@seam.REQUIRES_FUSED_BACKWARD
def test_evaluation_skips_replay_with_training_backward_pending(model_parallel, monkeypatch, mxfp8):
    model = _hybrid_model(
        "----", hidden=2048 if mxfp8 else 256, **_residual_replay(2), **(MXFP8 if mxfp8 else {})
    )
    last_layer = model.decoder.layers[-1]
    positions = torch.arange(2048, device="cuda")[None]
    weights = (model.decoder.layers[0].mlp.linear_fc1.weight, last_layer.mlp.linear_fc1.weight)

    def loss():
        return model(positions % 128, positions, None).float().square().mean()

    def unexpected(*args, **kwargs):
        pytest.fail("evaluation touched replay state")

    reference = torch.autograd.grad(loss(), weights)
    last_layer.eval()
    training_loss = loss()
    model.eval()
    with torch.no_grad(), monkeypatch.context() as patch:
        patch.setattr(seam.ReplayInterval, "record", unexpected)
        patch.setattr(seam.ReplayInterval, "take", unexpected)
        assert not loss().requires_grad
    for actual, expected in zip(
        torch.autograd.grad(training_loss, weights), reference, strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_disabled_fusion_skips_seam_setup(model_parallel, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("disabled fusion entered seam setup")

    hook = specs.wide_residual_hybrid_stack_spec.build_hook
    monkeypatch.setattr(residual_connection, "apply_residual_fusion_specs", unexpected)
    monkeypatch.setitem(hook.keywords, "make_binder", unexpected)
    model = _hybrid_model("M-*E", hidden=256, moe_shortcut_wide_residual_norm_fusion=False)
    _train_step(model, 128)
    assert not any(isinstance(module, WriteReadNorm) for module in model.modules())


def test_fusion_leaves_ordinary_width_mtp_unfused(model_parallel):
    """A fused decoder's MTP stack (ordinary-width shortcut pairs) builds with plain seams."""
    recipe = _gemm_recipe("mtp.*.compute_layer.self_attention.linear_proj", mxfp8=False)
    model = _hybrid_model(
        "M*E-/*E/*E", hidden=256, mtp_num_layers=2, mtp_use_repeated_layer=True, quant_recipe=recipe
    )
    mtp_blocks = [m for m in model.mtp.modules() if isinstance(m, ShortcutMoEBlock)]
    assert mtp_blocks and not any(block.fuses_residual_seams for block in mtp_blocks)
    assert all(b.compute_layer.self_attention.linear_proj.te_quant_params for b in mtp_blocks)


def _unfused_names(model):
    """Map the fused model's parameter names to the unfused model's, through the fusion specs'
    sharded checkpoint key maps (the moved norm weights keep their unfused checkpoint keys)."""
    renames = {}
    for prefix, module in model.named_modules():
        keys_map = getattr(module, "sharded_state_dict_keys_map", None) or getattr(
            getattr(module, "submodules_config", None), "sharded_state_dict_keys_map", {}
        )
        renames.update({f"{prefix}.{src}": f"{prefix}.{dst}" for src, dst in keys_map.items()})
    return {name: renames.get(name, name) for name in model.state_dict()}


def _unfused_twin(model, pattern, mixer="mamba", hidden=3072, optimized=False, **overrides):
    """The same model built without fusion, holding the fused model's weights."""
    twin = _hybrid_model(
        pattern, mixer, hidden, optimized, moe_shortcut_wide_residual_norm_fusion=False, **overrides
    )
    names = _unfused_names(model)
    state = {names[name]: value for name, value in model.state_dict().items()}
    missing, unexpected = twin.load_state_dict(state, strict=False)
    assert not unexpected and all(name.endswith("_extra_state") for name in missing), missing
    return twin.train(model.training)


@pytest.mark.parametrize("multiplier", [None, 0.5])
def test_fused_norm_keeps_optimizer_group(model_parallel, multiplier):
    from megatron.core.optimizer import (
        OptimizerConfig,
        _get_param_groups,
        get_standard_config_overrides,
    )

    model = _hybrid_model("---", hidden=256)
    twin = _unfused_twin(model, "---", hidden=256)
    config = OptimizerConfig(lr=0.1, rmsnorm_weight_decay_mult=multiplier)
    groups = _get_param_groups([model, twin], config, get_standard_config_overrides(config))
    decay = {p: group["wd_mult"] for group in groups for p in group["params"]}
    read = model.decoder.layers[1].residual_read_mlp
    name = next(name for name, p in model.named_parameters() if p is read.weight)
    original = twin.get_parameter(_unfused_names(model)[name])
    assert decay[read.weight] == decay[original] == (multiplier or 0.0)


def _static_prefill_decode(model):
    ids = torch.randint(0, 128, (2, 99), device="cuda")
    positions = torch.arange(99, device="cuda").expand(2, -1)
    context = StaticInferenceContext(2, 128)
    outputs = []
    for start, end in [(0, 96), (96, 97), (97, 98), (98, 99)]:
        context.sequence_len_offset = start
        if start:
            context.enable_decode_mode()
        outputs.append(
            model(
                ids[:, start:end],
                positions[:, start:end],
                None,
                inference_context=context,
                runtime_gather_output=True,
            ).clone()
        )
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
        ids, positions = context.current_input_and_position_ids()
        outputs.append(
            model(ids, positions, None, inference_context=context, runtime_gather_output=True)
        )
        active = context.get_active_request_count()
        if step < 3:
            tokens = torch.tensor([17, 23, 29])[:active]
            context.update_requests(torch.ones(active, dtype=torch.bool), tokens)
        if step == 0:  # decode and prefill requests in one step
            request(2, prompts[0][:32], 3)
    return outputs


@seam.QUALIFIED
def test_standalone_inference_uses_linked_mxfp8_seam(model_parallel, monkeypatch):
    """The format bound at construction feeds the converted GEMM in prefill and one-token decode."""
    from unittest.mock import Mock

    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor as MCoreMXFP8Tensor
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.inference import utils

    model = _hybrid_model(
        "-M-",
        mixer="gdp",
        hidden=2048,
        optimized=True,
        fp8_param=True,
        mamba_num_heads=8,
        mamba_state_dim=64,
        **MXFP8,
    )
    args = SimpleNamespace(
        transformer_impl="inference_optimized",
        fp8_recipe="mxfp8",
        inference_grouped_gemm_backend="torch",
        inference_ckpt_non_strict=False,
    )
    cfg = SimpleNamespace(model=None, checkpoint=SimpleNamespace(load="fixture"), tokenizer=None)
    monkeypatch.setattr(utils, "get_args", lambda: args)
    monkeypatch.setattr(utils, "get_run_config", lambda: cfg)
    monkeypatch.setattr(utils, "load_checkpoint", lambda **kwargs: None)
    builder = SimpleNamespace(build_distributed_models=lambda **kwargs: [model])
    monkeypatch.setattr(utils, "get_model_builder", lambda *a, **kw: builder)
    serving = utils.get_model_for_inference(ProcessGroupCollection.use_mpu_process_groups())

    quantize = Mock(wraps=MCoreMXFP8Tensor.from_bf16)
    monkeypatch.setattr(MCoreMXFP8Tensor, "from_bf16", quantize)
    projections = [
        serving.decoder.layers[1].mixer.in_proj,
        serving.decoder.layers[-1].mlp.linear_fc1,
    ]
    seen = []

    def check_operand(_, args):
        assert isinstance(args[0], MXFP8Tensor)
        quantize.reset_mock()

    def check_gemm(module, args, output):
        quantize.assert_not_called()
        seen.append(module)

    for projection in projections:
        projection.register_forward_pre_hook(check_operand)
        projection.register_forward_hook(check_gemm)
    context = StaticInferenceContext(1, 33)
    with torch.inference_mode(), InferenceMode.active():
        for start, end in [(0, 32), (32, 33)]:
            if start:
                context.sequence_len_offset = start
                context.enable_decode_mode()
            positions = torch.arange(start, end, device="cuda")[None]
            logits = serving(
                positions, positions, None, inference_context=context, runtime_gather_output=True
            )
            assert logits.isfinite().all()
            assert seen == projections
            seen.clear()


# Expected update counts per fused launch across prefill and decode.
@pytest.mark.parametrize(
    "pattern,mixer,launches,dynamic,optimized,hidden,fp32_residual,shortcut",
    [
        ("M-MMEMEM-M-", "mamba", [1, 1, 1, 1, 2, 1, 2, 1, 1, 1], False, False, 3072, False, True),
        ("MEME", "mamba", [1, 2, 1], False, False, 256, True, True),
        ("M*EME", "mamba", [1, 1, 2, 1], False, False, 3072, True, True),
        ("MEME*", "gdp", [1, 2, 1, 2], True, True, 3072, True, True),
        ("GEGE*", "gdn", [1, 2, 1, 2], True, False, 3072, True, True),
        ("M*E-EEME", "mamba", [1] * 7, True, True, 3072, True, False),
    ],
)
def test_fused_seams_inference_matches_unfused(
    model_parallel,
    monkeypatch,
    pattern,
    mixer,
    launches,
    dynamic,
    optimized,
    hidden,
    fp32_residual,
    shortcut,
):
    """Prefill/decode (static or dynamic batching) runs one fused kernel per linked seam and
    matches the same model with every seam unfused within BF16 noise."""
    options = dict(fp32_residual_connection=fp32_residual, **({} if shortcut else NO_SHORTCUT))
    model = _hybrid_model(pattern, mixer, hidden, optimized, **options).eval()
    twin = _unfused_twin(model, pattern, mixer, hidden, optimized, **options)
    execute = _dynamic_prefill_decode if dynamic else _static_prefill_decode
    calls = []  # each fused launch's update count
    seam.spy(monkeypatch, forward_kernel, "forward", lambda r, u, *a, **k: calls.append(len(u)))
    with torch.inference_mode(), InferenceMode.active():
        torch.manual_seed(1)
        fused = execute(model)
        assert calls == launches * 4
        torch.manual_seed(1)
        unfused = execute(twin)
    assert len(calls) == len(launches) * 4  # the unfused model launches no fused kernel
    for a, b in zip(fused, unfused, strict=True):
        # The fused reader norms the unrounded FP32 mix; the unfused read rounds to BF16 first.
        torch.testing.assert_close(a.float(), b.float(), rtol=0, atol=0.1)


@pytest.mark.parametrize(
    "pattern,mixer,fp32_residual,interval,shortcut",
    [
        ("M-MMEMEM-M-", "mamba", True, 2, True),
        ("M-MEMMEM-M-", "mamba", False, 4, True),
        ("MEME", "gdp", True, 2, True),
        ("*GE-*E", "gdn", True, 3, True),
        # Standalone MoE layers: each read feeds the router, shared expert and dispatcher.
        ("M*E-EEME", "mamba", True, 2, False),
        ("*EE-E*", "mamba", False, None, False),
        ("-*E-", "mamba", True, 1, True),
    ],
)
@seam.REQUIRES_FUSED_BACKWARD
def test_fused_seams_training_matches_unfused(
    model_parallel, monkeypatch, pattern, mixer, fp32_residual, interval, shortcut
):
    """Training forward/backward through every fused seam matches the unfused model: outputs and
    parameter gradients within BF16 noise. The kernels apply each norm's epsilon and run its
    forward pre-hooks (DDP's overlapped parameter all-gather waits there), and checkpoint replay
    every ``interval`` layers reproduces outputs and gradients bit for bit."""
    options = dict(
        fp32_residual_connection=fp32_residual, layernorm_epsilon=1e-6, gdp_backend="fla"
    )
    options |= {} if shortcut else NO_SHORTCUT
    model = _hybrid_model(pattern, mixer, **options).train()
    twin = _unfused_twin(model, pattern, mixer, **options)
    epsilons, replays = set(), []
    seam.spy(
        monkeypatch, forward_kernel, "forward", lambda *a, **k: epsilons.add(k["rmsnorm_epsilon"])
    )
    seam.spy(
        monkeypatch, replay_kernel, "replay_interval", lambda *a, **k: replays.append(len(a[1]))
    )
    norms = {
        n: m
        for n, m in model.decoder.named_modules()
        if isinstance(m, (te.pytorch.RMSNorm, WriteReadNorm))
    }
    hooked = set()
    for name, norm in norms.items():
        norm.register_forward_pre_hook(lambda m, args, name=name: hooked.add(name))
    ids = torch.randint(0, 128, (1, 1024), device="cuda")

    def step(model):
        model.zero_grad(set_to_none=True)
        logits = _backward_logits(model, ids)
        names = _unfused_names(model)  # compare gradients under the unfused names
        grads = {
            names[n]: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }
        return logits, grads

    fused = step(model)
    # BF16 training keeps the predecessor directly when residual recompute is disabled.
    assert epsilons == {1e-6} and hooked == set(norms) and not replays
    replays.clear()
    replay_model = _hybrid_model(pattern, mixer, **_residual_replay(interval), **options).train()
    replay_model.load_state_dict(model.state_dict())
    replayed = step(replay_model)
    if interval is None:
        assert replays == [len(pattern) - 1]
    elif interval == 1:  # The *E pair stays in one block.
        assert replays == [2, 1]
    else:
        assert 1 < max(replays) <= interval
    assert torch.equal(replayed[0], fused[0])
    assert replayed[1].keys() == fused[1].keys()
    assert all(bytes_equal(g, fused[1][n]) for n, g in replayed[1].items())
    unfused = step(twin)
    hook = twin.embedding.register_forward_hook(lambda module, args, out: out * (1 + 2**-7))
    perturbed = step(twin)
    hook.remove()

    def deviation(run):
        """Max logit difference and median/max relative gradient error against unfused."""
        (logits, grads), (reference, reference_grads) = run, unfused
        assert grads.keys() == reference_grads.keys()
        assert all(torch.isfinite(g).all() for g in grads.values())
        errors = torch.stack(
            [
                _relative_error(g, reference_grads[name], floor=1e-20)
                for name, g in grads.items()
                # Controller-logit gradients nearly cancel at init (kernel tests check them).
                if not name.endswith(("map.logit", "retention_logit"))
            ]
        )
        return (logits.float() - reference.float()).abs().max(), errors.median(), errors.max()

    # The fused seams move outputs and gradients no more than a one-ulp BF16 perturbation of the
    # embedding output does (the fused reader norms the unrounded FP32 mix).
    for actual, noise in zip(deviation(fused), deviation(perturbed)):
        assert actual <= 2 * noise, (actual, noise)


@seam.QUALIFIED
def test_fused_seams_distributed_optimizer_steps(model_parallel):
    """Compare next-token losses and learned RMSNorm updates across two distributed Adam steps."""
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer

    torch.manual_seed(77)
    pattern = "-*E-"
    options = dict(hidden=2048, moe_latent_size=256, gradient_accumulation_fusion=True, **MXFP8)
    fused = _hybrid_model(pattern, **options, **_residual_replay(2))
    unfused = _unfused_twin(fused, pattern, **options)
    control = _unfused_twin(fused, pattern, **options)
    # Adam amplifies sign changes in small gradients. Measure the effect of perturbing the
    # unfused embedding by one BF16 relative ulp, as in the forward/backward parity test.
    control.embedding.register_forward_hook(lambda _, args, out: out * (1 + 2**-7))
    norm = fused.decoder.layers[-1].residual_read_mlp.weight
    name = next(n for n, p in fused.named_parameters() if p is norm)
    unfused_name = _unfused_names(fused)[name]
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
    reference = train(unfused, unfused.get_parameter(unfused_name))
    perturbed = train(control, control.get_parameter(unfused_name))
    for (loss, update), (expected_loss, expected), (_, noisy) in zip(actual, reference, perturbed):
        torch.testing.assert_close(loss, expected_loss, rtol=0.005, atol=0)
        assert (update - expected).norm() <= (noisy - expected).norm() < expected.norm()


@seam.REQUIRES_FUSED_BACKWARD
def test_mxfp8_high_precision_backward_uses_bf16_handoffs(model_parallel):
    model = _hybrid_model(
        "---", hidden=2048, **MXFP8, fp8_recipe_attrs={"backward_override": "high_precision"}
    ).train()
    read = model.decoder.layers[1].residual_read_mlp
    next_read = model.decoder.layers[2].residual_read_mlp
    assert (read.output_format,) == next_read.update_formats == ("bf16",)
    _train_step(model, 2048)
    assert torch.isfinite(model.decoder.layers[1].mlp.linear_fc1.weight.grad).all()


def _gemm_recipe(pattern, *, mxfp8):
    from megatron.core.quantization.quant_config import GlobMatcher, RecipeConfig

    training = {}
    if mxfp8:
        training = dict(fp8_quantization_recipe="mxfp8", override_nonquantized_autocast=True)
    params = dict(transformer_engine_config_type="TEQuantizationParams", training_recipe=training)
    return RecipeConfig(matchers=[GlobMatcher(pattern, "gemm")], config_dict={"gemm": params})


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
    stack = HybridModel(
        config,
        specs.wide_residual_hybrid_stack_spec,
        vocab_size=128,
        max_sequence_length=32,
        hybrid_layer_config_list=layers,
    ).decoder

    # The model-wide BF16 recipe takes precedence over the layer's MXFP8 override.
    assert stack.layers[1].mlp.linear_fc1.te_quant_params is None
    assert stack.layers[1].residual_read_mlp.output_format == "bf16"


@pytest.mark.parametrize("stack_mxfp8", [False, True])
@seam.REQUIRES_FUSED_BACKWARD
def test_mxfp8_handoff_uses_gemm_override(model_parallel, stack_mxfp8):
    """The middle layer's GEMMs opt into or out of MXFP8 independently of the stack."""
    recipe = _gemm_recipe("*layers.1.mlp.linear_fc*", mxfp8=not stack_mxfp8)
    options = MXFP8 if stack_mxfp8 else {}
    if not stack_mxfp8:
        with pytest.raises(ValueError, match="MXFP8 at a hidden_size"):
            _hybrid_model("---", hidden=256, quant_recipe=recipe)
    model = _hybrid_model("---", hidden=2048, quant_recipe=recipe, **options).train()
    _, middle, last = model.decoder.layers
    inherited, overridden = ("mxfp8", "bf16") if stack_mxfp8 else ("bf16", "mxfp8")
    middle_read = middle.residual_read_mlp
    last_read = last.residual_read_mlp
    assert middle_read.update_formats == (last_read.output_format,) == (inherited,)
    assert last_read.update_formats == (middle_read.output_format,) == (overridden,)
    _train_step(model, 2048)
    assert torch.isfinite(middle.mlp.linear_fc1.weight.grad).all()


def _expected_read_inputs(model):
    """Actual projection call sites in the MXFP8 attention/MLP/MoE training fixtures."""
    for layer in model.decoder.layers[1:]:
        if isinstance(layer, ShortcutMoEBlock):
            mlp = layer.moe_layer.mlp
            yield mlp.router, torch.Tensor
            yield mlp.fc1_latent_proj, MXFP8Tensor
            yield mlp.shared_experts.linear_fc1, MXFP8Tensor
            layer = layer.compute_layer
        if getattr(layer, "is_moe_layer", False):
            yield layer.mlp, torch.Tensor
        elif hasattr(layer, "self_attention") and hasattr(layer.self_attention, "linear_qkv"):
            yield layer.self_attention.linear_qkv, MXFP8Tensor
        else:
            yield layer.mlp.linear_fc1, MXFP8Tensor


def _observe_read_consumers(model):
    received = {module: [] for module, _ in _expected_read_inputs(model)}
    for module in received:
        module.register_forward_pre_hook(lambda mod, args: received[mod].append(type(args[0])))
    return received


@pytest.mark.parametrize("recompute_shared_experts", [False, True])
@seam.REQUIRES_FUSED_BACKWARD
def test_mxfp8_training_absorbs_every_read_quantization(
    model_parallel, monkeypatch, recompute_shared_experts
):
    """MXFP8 training (latent projection, checkpoint replay, optionally a recomputed shared
    expert): every linked consumer Linear takes its read as the seam's MXFP8 operand on every
    call, so TE quantizes no seam read, while the router reads BF16; each MXFP8 read's
    ColumnSlot is filled by its interval's replay for all its consumers."""
    other_modules = ["shared_experts"] if recompute_shared_experts else []
    model = _hybrid_model(
        "-*E*E-", hidden=2048, moe_latent_size=256, **MXFP8, **_residual_replay(2, *other_modules)
    ).train()
    received = _observe_read_consumers(model)
    slots = []
    monkeypatch.setattr(
        wide_residual, "ColumnSlot", lambda: slots.append(ColumnSlot()) or slots[-1]
    )
    _train_step(model, 2048)
    calls = 2 if recompute_shared_experts else 1  # a recomputed shared expert runs twice
    shared = {block.moe_layer.mlp.shared_experts.linear_fc1 for block in model.decoder.layers
              if isinstance(block, ShortcutMoEBlock)}  # fmt: skip
    for module, dtype in _expected_read_inputs(model):
        assert received[module] == [dtype] * (calls if module in shared else 1), module
    # One slot per MXFP8 read, filled by its replay for all of its consumers.
    assert len(slots) == 7 and all(slot.columns is not None for slot in slots)


@pytest.mark.parametrize("fp32_residual,recompute", [(False, False), (True, False), (False, True)])
@seam.REQUIRES_FUSED_BACKWARD
def test_mxfp8_update_gradients_match_te_quantization(
    model_parallel, monkeypatch, fp32_residual, recompute
):
    """MXFP8 training hands every seam's update gradient to its producer Linears already
    quantized (a shortcut add's latent projection and shared expert fc2, also a recomputed one,
    and each lone layer's output projection), and every gradient matches the model leaving those
    Linears to quantize the BF16 gradient themselves, bit for bit."""
    import transformer_engine.pytorch.module.base as te_base

    options = dict(**MXFP8, moe_latent_size=256, fp32_residual_connection=fp32_residual)
    if recompute:
        options.update(recompute_granularity="selective", recompute_modules=["shared_experts"])
    model = _hybrid_model("-*E*E-", hidden=2048, **options).train()
    reads = [m for m in model.decoder.modules() if isinstance(m, WriteReadNorm)]
    shortcut_adds = [read for read in reads if read.update_formats == ("mxfp8", "mxfp8")]
    assert len(shortcut_adds) == 2
    lone = [read for read in reads if read.update_formats == ("mxfp8",)]
    assert lone
    twin = _hybrid_model("-*E*E-", hidden=2048, **options).train()
    twin.load_state_dict(model.state_dict())
    for read in twin.decoder.modules():  # the twin's producers quantize their BF16 gradients
        if isinstance(read, WriteReadNorm):
            read.update_formats = None

    seen = []
    seam.spy(
        monkeypatch,
        te_base.TransformerEngineBaseModule,
        "grad_output_preprocess",
        lambda ctx, grad, *a: seen.append(type(grad)),
    )

    def step(model):
        torch.manual_seed(5)
        model.zero_grad(set_to_none=True)
        _train_step(model, 2048)
        return {n: p.grad for n, p in model.named_parameters() if p.grad is not None}

    fused = step(model)
    quantized = seen.count(MXFP8Tensor)
    seen.clear()
    reference = step(twin)
    assert quantized == 2 * len(shortcut_adds) + len(lone) and MXFP8Tensor not in seen
    assert fused.keys() == reference.keys()
    for name, grad in fused.items():
        assert bytes_equal(grad, reference[name]), name


@seam.REQUIRES_FUSED_BACKWARD
def test_mxfp8_training_with_standalone_moe_layers(model_parallel):
    """Without shortcut blocks, MXFP8 training (with whole-stack replay) hands each attention and
    MLP read to its Linear as the seam's MXFP8 operand, while each MoE layer, consecutive ones
    included, takes its read as one BF16 tensor (its router, shared expert and dispatcher share
    it; its Linears quantize it themselves)."""
    model = _hybrid_model("-*E-EE*E", hidden=2048, **MXFP8, **_residual_replay(), **NO_SHORTCUT)
    received = _observe_read_consumers(model)
    assert all(not r.return_two_outputs for r in model.modules() if isinstance(r, WriteReadNorm))
    _train_step(model, 2048)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    for module, dtype in _expected_read_inputs(model):
        assert set(received[module]) == {dtype}


@pytest.mark.parametrize(
    "tp,sequence_parallel,pattern",
    [(2, True, "---"), (2, False, "---"), (2, True, "-*E-"), (4, True, "-*E-")],
)
@seam.REQUIRES_FUSED_BACKWARD
def test_mxfp8_tensor_parallel_matches_unfused(tp, sequence_parallel, pattern):
    """Compare full-vocabulary logits and TP-local gradients after a multi-write replay interval."""
    if Utils.world_size % tp:
        pytest.skip(f"requires a multiple of {tp} GPUs")
    Utils.initialize_model_parallel(tp, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        opts = dict(
            hidden=2048,
            **MXFP8,
            tensor_model_parallel_size=tp,
            sequence_parallel=sequence_parallel,
            # The latent projection is local, while the shared expert uses TP collectives.
            **({"moe_latent_size": 256} if "E" in pattern else NO_SHORTCUT),
        )
        model = _hybrid_model(pattern, **_residual_replay(2), **opts)
        twin = _unfused_twin(model, pattern, **opts)
        layouts = []

        def check_layout(module, args):
            operand = args[0]
            assert isinstance(operand, MXFP8Tensor)
            layouts.append(operand._with_gemm_swizzled_scales)
            assert layouts[-1] == (
                not (module.parallel_mode == "column" and module.sequence_parallel)
            )

        for module, dtype in _expected_read_inputs(model):
            if dtype is MXFP8Tensor:
                module.register_forward_pre_hook(check_layout)
        tokens = 2048 * tp if sequence_parallel else 2048
        positions = torch.arange(tokens, device="cuda")[None]
        ids = (positions * 17 + positions // 97) % 128

        out, reference = _backward_logits(model, ids), _backward_logits(twin, ids)
        assert set(layouts) == ({False, True} if "E" in pattern else {not sequence_parallel})
        # Each rank owns a vocabulary shard. Reduce squared norms to measure all logits.
        logit_norms = torch.stack(
            ((out.float() - reference.float()).square().sum(), reference.float().square().sum())
        )
        torch.distributed.all_reduce(logit_norms, group=model.output_layer.tp_group)
        names = _unfused_names(model)
        parameters = dict(twin.named_parameters())
        for name, param in model.named_parameters():
            grad = parameters[names[name]].grad
            assert (grad is None) == (param.grad is None), name
            if grad is not None:
                assert torch.isfinite(param.grad).all(), name
            if grad is not None and not name.endswith(("map.logit", "retention_logit")):
                assert _relative_error(param.grad, grad) < 0.20, name
        assert (logit_norms[0] / logit_norms[1]).sqrt() < 0.06
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"recompute_granularity": "selective", "recompute_modules": [m]}, f"{m}'] recompute")
        for m in ("layernorm", "shortcut_pre_mlp_layernorm")
    ]
    + [
        ({"moe_shortcut_post_norm": True}, "moe_shortcut_post_norm"),
        ({"add_bias_linear": True}, "add_bias_linear"),
        ({"wide_residual": WideResidualConfig(num_streams=7)}, "num_streams"),
        ({"residual_stream_recompute_num_layers": 2}, "requires selective recomputation"),
        (
            {
                "recompute_granularity": "selective",
                "recompute_modules": ["residual_stream"],
                "cuda_graph_impl": "local",
                "inference_cuda_graph_scope": "block",
            },
            "requires cuda_graph_impl='none'",
        ),
        ({"fp8": "e4m3", "fp8_recipe": "mxfp8", "hidden_size": 1536}, "MXFP8 at a hidden_size"),
        (
            {"fp8": "e4m3", "fp8_recipe": "mxfp8", "moe_shared_expert_gate": True},
            "MXFP8 shortcut blocks with moe_shared_expert_gate",
        ),
        (
            {"fp8": "e4m3", "fp8_recipe": "mxfp8", "use_grouped_gemm_for_shared_expert": True},
            "MXFP8 shortcut blocks with use_grouped_gemm_for_shared_expert",
        ),
        ({"moe_shared_expert_intermediate_size": None}, "shortcut blocks without a shared expert"),
        (
            {
                "cuda_graph_impl": "local",
                "inference_cuda_graph_scope": "block",
                "cuda_graph_modules": ["mamba"],
            },
            "per-layer CUDA graphs",
        ),
    ],
)
def test_fusion_rejects_unsupported_config(overrides, message):
    with pytest.raises(ValueError, match=message):
        _fused_config(**overrides)
    if "shortcut blocks" in message:
        # A standalone MoE layer takes its read whole (BF16): no shortcut-block requirement.
        _fused_config(**(overrides | NO_SHORTCUT | {"hidden_size": 2048}))


def test_fusion_spec_keeps_sharded_checkpoint_keys(model_parallel):
    """The split input norms keep the unsplit stack's sharded checkpoint keys."""

    def keys(fused):
        model = _hybrid_model("M-G*EMEM-", hidden=256, moe_shortcut_wide_residual_norm_fusion=fused)
        return {
            value.key: tuple(value.local_shape)
            for value in model.sharded_state_dict().values()
            if hasattr(value, "local_shape")
        }

    assert keys(True) == keys(False)


def test_fusion_rejects_batch_first_mamba_mxfp8(model_parallel):
    with pytest.raises(ValueError, match="batch-first Mamba training"):
        _hybrid_model("-M-", hidden=2048, mamba_num_heads=32, mamba_state_dim=64, **MXFP8)


def test_fusion_loads_unfused_norm_weights(model_parallel):
    pattern = "-M*E-"
    fused = _hybrid_model(pattern, hidden=256)
    plain = _hybrid_model(pattern, hidden=256, moe_shortcut_wide_residual_norm_fusion=False)
    weights = {
        name: original
        for name, original in _unfused_names(fused).items()
        if name != original and name.endswith(".weight")
    }
    assert len(weights) == 5  # Mamba, QKV, MoE, shortcut and dense FC1
    with torch.no_grad():
        for index, original in enumerate(weights.values(), start=2):
            plain.get_parameter(original).fill_(index)
    fused.load_state_dict(plain.state_dict(), strict=True)
    for name, original in weights.items():
        torch.testing.assert_close(fused.get_parameter(name), plain.get_parameter(original))


@pytest.mark.parametrize("optimized", [False, True], ids=["training", "inference"])
@seam.QUALIFIED
def test_gdp_dsa_fuses_residuals_with_shared_indexer_input(model_parallel, optimized):
    from megatron.core.transformer.experimental_attention_variant import dsa_layer_specs
    from megatron.training.argument_utils import _hybrid_inference_stack_spec
    from megatron.training.models.hybrid import HybridModelConfig, resolve_hybrid_stack_spec

    base = dsa_layer_specs.wide_residual_gdp_dsa_stack_spec
    if optimized:
        base = _hybrid_inference_stack_spec(
            [dsa_layer_specs.__name__, "wide_residual_gdp_dsa_stack_spec"], wide_residual=True
        )
    config = _fused_config(
        num_layers=3,
        hidden_size=2048,
        num_attention_heads=16,
        num_query_groups=1,
        mamba_num_heads=8,
        mamba_head_dim=64,
        mamba_num_groups=2,
        mamba_state_dim=64,
        gdp_num_householder=3,
        gdp_backend="fla",
        ffn_hidden_size=256,
        moe_router_dtype="fp32",
        experimental_attention_variant="dsa",
        dsa_indexer_mode="simplified",
        dsa_kernel_backend="reference",
        dsa_indexer_topk=16,
        dsa_indexer_head_dim=64,
        transformer_impl="inference_optimized" if optimized else "transformer_engine",
        **({} if optimized else MXFP8),
    )
    spec = resolve_hybrid_stack_spec(HybridModelConfig(transformer=config, hybrid_stack_spec=base))
    model = (
        HybridModel(
            config, spec, vocab_size=128, max_sequence_length=2048, hybrid_layer_pattern="-M*"
        )
        .cuda()
        .train(not optimized)
    )
    _, gdp, dsa = model.decoder.layers
    assert isinstance(gdp.residual_read, WriteReadNorm)
    read = dsa.residual_read_self_attn
    assert isinstance(read, WriteReadNorm) and read.output_format == "bf16"
    qkv, indexer = dsa.self_attention.linear_qkv, dsa.self_attention.core_attention.indexer
    assert not hasattr(qkv, "layer_norm_weight")
    inputs = []
    for linear in (qkv, indexer.linear_q):
        linear.register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach()))
    tokens = 64 if optimized else 2048
    ids = torch.randint(128, (1, tokens), device="cuda")
    positions = torch.arange(tokens, device="cuda")[None]
    if optimized:
        with torch.inference_mode(), InferenceMode.active():
            logits = model(
                ids,
                positions,
                None,
                inference_context=StaticInferenceContext(1, tokens),
                runtime_gather_output=True,
            )
    else:
        logits = model(ids, positions, None)
        logits.float().square().mean().backward()
        assert torch.isfinite(read.weight.grad).all() and read.weight.grad.count_nonzero()
    assert torch.isfinite(logits).all()
    qkv_input, indexer_input = inputs
    assert type(indexer_input) is torch.Tensor and indexer_input.dtype == torch.bfloat16
    assert qkv_input.data_ptr() == indexer_input.data_ptr()


def test_fusion_spec_links_every_seam(model_parallel, monkeypatch):
    """Every write but the last defers to the next layer's fused read and every read but the first
    is fused. Each fused read is linked to its consumers: a layer's input projection (MXFP8 when
    eligible), a block's MoE read to the shared expert's fc1, its shortcut read to the router
    (BF16) and the latent projection (MXFP8: both formats); a lone MoE layer's read to the MoE
    layer (BF16, also under MXFP8 and without shortcut blocks). Building rejects an unfused layer
    (with its reason) and a one-layer stack."""

    def check_read(read, fmt, *projections):
        assert read.output_format == fmt
        assert read.return_two_outputs == (len(projections) == 2)
        for i, projection in enumerate(projections):
            takes_mx = fmt == "mxfp8" or (fmt == "mxfp8_bf16" and i == 1)
            hook = WriteReadNorm._install_replayed_columns_for_wgrad
            assert (hook in getattr(projection, "_forward_hooks", {}).values()) == takes_mx

    model = _hybrid_model("M-*EME-", hidden=2048, mamba_num_heads=16, **MXFP8)
    # The shortcut read runs in the BF16 compute layer and feeds the MXFP8 MoE layer.
    latent = _hybrid_model(
        "-*E",
        hidden=2048,
        moe_latent_size=64,
        first_last_layers_bf16=True,
        num_layers_at_start_in_bf16=2,
        num_layers_at_end_in_bf16=0,
        **MXFP8,
    )
    for block in (b for b in model.decoder.layers if isinstance(b, ShortcutMoEBlock)):
        compute, moe = block.compute_layer, block.moe_layer
        branch = compute.mixer if isinstance(compute, MambaLayer) else compute.self_attention
        projection = getattr(branch, "in_proj", None) or branch.linear_qkv
        check_read(residual_endpoints(compute)[0][0], "mxfp8", projection)
        fc1 = moe.mlp.shared_experts.linear_fc1
        check_read(moe.residual_read_mlp, "mxfp8", fc1)
        # The router and the dispatcher: two BF16 consumers sharing the same output.
        dispatcher = moe.mlp.token_dispatcher
        shortcut = block.shortcut_residual_read
        assert shortcut.handoff is None
        check_read(shortcut, "bf16", moe.mlp.router, dispatcher)
    plain = [layer for layer in model.decoder.layers if not isinstance(layer, ShortcutMoEBlock)]
    mlp_read = plain[1].residual_read_mlp  # an MLP layer
    check_read(mlp_read, "mxfp8", plain[1].mlp.linear_fc1)
    block = latent.decoder.layers[-1]
    mlp, shortcut = block.moe_layer.mlp, block.shortcut_residual_read
    check_read(shortcut, "mxfp8_bf16", mlp.router, mlp.fc1_latent_proj)
    for hidden, precision in [(256, {}), (2048, MXFP8)]:
        lone_moe = _hybrid_model("-*EE-", hidden=hidden, blocks=1, **precision).decoder.layers[2]
        assert not isinstance(lone_moe, ShortcutMoEBlock)
        check_read(lone_moe.residual_read_mlp, "bf16", lone_moe.mlp)
    standalone = _hybrid_model("M*EE-", hidden=256, **NO_SHORTCUT)
    for layer in standalone.decoder.layers[1:]:
        ((read, _),) = residual_endpoints(layer)
        moe = getattr(layer, "mlp", None)
        if layer.layer_number in (3, 4):  # the two E layers
            check_read(read, "bf16", moe)
        else:
            assert not read.return_two_outputs
    layers = []
    for layer in model.decoder.layers:
        if isinstance(layer, ShortcutMoEBlock):
            layers.extend((layer.compute_layer, layer.moe_layer))
        else:
            layers.append(layer)
    reads, writes = zip(*(pair for layer in layers for pair in residual_endpoints(layer)))
    assert not isinstance(reads[0], WriteReadNorm)
    assert all(isinstance(read, WriteReadNorm) for read in reads[1:])
    assert all(write.handoff is read.handoff for write, read in zip(writes, reads[1:]))
    assert isinstance(writes[-1], wide_residual.FinalWideResidualWrite)

    with pytest.raises(ValueError, match="at least two layers"):
        _hybrid_model("M", hidden=256)
    stock = specs.wide_residual_hybrid_stack_spec

    # A custom layer kind keeps its constructor. An unsupported input norm fails during the build.
    class CustomMLP(specs.WideResidualTransformerLayer):
        pass

    submodules = replace(
        stock.submodules, mlp_layer=replace(stock.submodules.mlp_layer, module=CustomMLP)
    )
    monkeypatch.setattr(
        specs, "wide_residual_hybrid_stack_spec", replace(stock, submodules=submodules)
    )
    assert all(
        type(layer) is CustomMLP for layer in _hybrid_model("---", hidden=256).decoder.layers
    )
    submodules = replace(stock.submodules, attention_layer=stock.submodules.mla_layer)
    monkeypatch.setattr(
        specs, "wide_residual_hybrid_stack_spec", replace(stock, submodules=submodules)
    )
    with pytest.raises(
        ValueError, match="cannot fuse layer 2.*must be fused into self_attention's linear_qkv"
    ):
        _hybrid_model("-*-", hidden=256)


@pytest.mark.parametrize("training", [False, True])
def test_deferred_writes_are_consumed_within_one_forward(model_parallel, training):
    """Each forward consumes every deferred write exactly once and leaves all reads empty."""
    from megatron.core.utils import PARAM_READY_CALLBACK_ATTR

    model = _hybrid_model("M-*E-ME", hidden=256).train(training)
    compute_read = next(
        residual_endpoints(block.compute_layer)[0][0]
        for block in model.decoder.layers
        if isinstance(block, ShortcutMoEBlock) and block.fused_shortcut_read
    )
    events = []
    setattr(compute_read.weight, PARAM_READY_CALLBACK_ATTR, lambda: events.append("weight ready"))

    def observe_read(module, args):
        assert isinstance(args[0], torch.Tensor)
        events.append("compute read")

    compute_read.register_forward_pre_hook(observe_read)
    reads = [
        read
        for layer in model.decoder.physical_layers()[1:]
        for read, _ in residual_endpoints(layer)
    ]
    handoff = reads[0].handoff
    tensor = torch.zeros(1)
    prepared = ResidualBranchInput(tensor, (tensor,))
    with pytest.raises(ValueError, match="requires a value"):
        handoff.put(None)
    handoff.put(prepared)
    with pytest.raises(RuntimeError, match="has not been consumed"):
        handoff.put(prepared)
    assert handoff.take() is prepared
    with pytest.raises(RuntimeError, match="no residual stream handoff"):
        handoff.take()

    tokens = 1024 if training else 64  # training seams need a multiple of 1024 tokens
    ids = torch.randint(0, 128, (1, tokens), device="cuda")
    positions = torch.arange(tokens, device="cuda")
    for attempt in range(2):
        with torch.set_grad_enabled(training):
            mask = positions[None] >= tokens // 2 if attempt else None
            out = model(ids, positions[None], None, padding_mask=mask)
        assert events == ["weight ready", "compute read"]
        events.clear()
        for read in reads:
            with pytest.raises(RuntimeError, match="no residual stream handoff"):
                read.handoff.take()
    if training:
        out.float().sum().backward()


@seam.REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize("mxfp8", [False, True])
def test_packed_shortcut_keeps_expert_rows_in_residual_order(model_parallel, mxfp8):
    tokens = 2048 if mxfp8 else 1024
    options = dict(**MXFP8, moe_latent_size=256) if mxfp8 else {}
    model = _hybrid_model("-*E-", hidden=2048 if mxfp8 else 256, **options).train()
    ids = torch.randint(0, 128, (1, tokens), device="cuda")
    offsets = torch.arange(0, tokens + 1, tokens // 4, dtype=torch.int32, device="cuda")
    positions = torch.arange(tokens, device="cuda")[None] % (tokens // 4)
    mask = (positions > tokens // 8) & (torch.arange(tokens, device="cuda")[None] < tokens // 2)
    router_batches = []
    router = model.decoder.layers[1].moe_layer.mlp.router
    router.register_forward_pre_hook(lambda _, args: router_batches.append(args[0].shape[:2]))
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=offsets,
        cu_seqlens_kv=offsets,
        max_seqlen_q=tokens // 4,
        max_seqlen_kv=tokens // 4,
    )

    # Same documents, padding and token order. Only the router's logical batch changes.
    def step(params):
        model.zero_grad(set_to_none=True)
        logits = model(ids, positions, None, packed_seq_params=params, padding_mask=mask)
        logits.float().square().mean().backward()
        grad = model.embedding.word_embeddings.weight.grad
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad)
        return logits.detach(), grad.clone()

    reference, ref_grad = step(packed)
    actual, grad = step(replace(packed, tokens_per_sample=tokens // 2))
    assert router_batches == [(tokens, 1), (tokens // 2, 2)]
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(grad, ref_grad, rtol=0.02, atol=1e-6)


def test_shortcut_rejects_bf16_residual_before_fused_read(model_parallel):
    model = _hybrid_model("-*E", hidden=256, fp32_residual_connection=True)
    first, block = model.decoder.layers
    write = first.residual_write_mlp
    update = torch.zeros(1, 1, 256, device="cuda", dtype=torch.bfloat16)
    residual = update.repeat(1, 1, write.num_streams)
    with torch.no_grad():
        write((update, None), state=(residual,), dropout_probability=0.0, training=False)
        with pytest.raises(ValueError, match="requires an FP32 residual"):
            block._read_shortcut_hidden(residual, recompute_context=None)
