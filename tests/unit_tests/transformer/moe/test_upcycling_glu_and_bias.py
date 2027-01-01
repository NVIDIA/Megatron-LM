# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unit tests for fine-grained MoE upcycling with GLU activations and linear biases."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.transformer.moe import upcycling_utils
from megatron.core.transformer.moe.experts import SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import BaseMoELayer


def squared_relu(x: torch.Tensor) -> torch.Tensor:
    """Squared ReLU activation function."""
    return torch.pow(F.relu(x), 2)


class _DummyDenseMLP(torch.nn.Module):
    def __init__(self, ffn_hidden_size: int):
        super().__init__()
        self.config = SimpleNamespace(ffn_hidden_size=ffn_hidden_size)


class _DummyDenseModel(torch.nn.Module):
    def __init__(self, ffn_hidden_size: int, state: dict):
        super().__init__()
        self.mlp = _DummyDenseMLP(ffn_hidden_size)
        self._state = state

    def state_dict(self, *args, **kwargs):
        return self._state


class _DummySequentialExperts(SequentialMLP):
    def __init__(self):
        torch.nn.Module.__init__(self)


class _DummyTEGroupedExperts(TEGroupedMLP):
    def __init__(self):
        torch.nn.Module.__init__(self)


class _DummyMoELayer(BaseMoELayer):
    def __init__(
        self,
        *,
        num_experts: int,
        num_local_experts: int,
        moe_ffn_hidden_size: int,
        gated_linear_unit: bool,
        activation_func,
        moe_router_topk: int = 2,
        moe_router_pre_softmax: bool = False,
        ep_rank: int = 0,
        use_te_grouped: bool = False,
    ):
        torch.nn.Module.__init__(self)
        self.num_local_experts = num_local_experts
        self.config = SimpleNamespace(
            num_moe_experts=num_experts,
            gated_linear_unit=gated_linear_unit,
            moe_router_topk=moe_router_topk,
            moe_router_pre_softmax=moe_router_pre_softmax,
            moe_ffn_hidden_size=moe_ffn_hidden_size,
            activation_func=activation_func,
        )
        self.ep_group = SimpleNamespace(rank=lambda: ep_rank)
        self.experts = _DummyTEGroupedExperts() if use_te_grouped else _DummySequentialExperts()

    def forward(self, hidden_states):
        return hidden_states


class _DummyMoEModel(torch.nn.Module):
    def __init__(self, mlp: _DummyMoELayer, state: dict):
        super().__init__()
        self.mlp = mlp
        self._state = state

    def state_dict(self, *args, **kwargs):
        return self._state


def _build_dummy_pair(
    *,
    activation_func,
    gated_linear_unit: bool,
    granularity: int,
    num_experts: int,
    ep_size: int = 1,
    ep_rank: int = 0,
    hidden_size: int = 16,
    dense_ffn: int = 16,
    add_bias: bool = True,
    use_te_grouped: bool = False,
    moe_router_topk: int = 2,
    moe_router_pre_softmax: bool = False,
):
    torch.manual_seed(0)
    moe_ffn = dense_ffn // granularity
    num_local_experts = num_experts // ep_size
    fc1_rows = 2 * dense_ffn if gated_linear_unit else dense_ffn
    moe_fc1_rows = 2 * moe_ffn if gated_linear_unit else moe_ffn

    dense_state = {
        "layer.mlp.linear_fc1.weight": torch.arange(
            fc1_rows * hidden_size, dtype=torch.float32
        ).reshape(fc1_rows, hidden_size),
        "layer.mlp.linear_fc2.weight": torch.arange(
            hidden_size * dense_ffn, dtype=torch.float32
        ).reshape(hidden_size, dense_ffn),
    }
    if add_bias:
        dense_state["layer.mlp.linear_fc1.bias"] = torch.arange(fc1_rows, dtype=torch.float32) + 1.0
        dense_state["layer.mlp.linear_fc2.bias"] = (
            torch.arange(hidden_size, dtype=torch.float32) + 0.5
        )

    moe_state = {
        "layer.mlp.router.weight": torch.arange(
            num_experts * hidden_size, dtype=torch.float32
        ).reshape(num_experts, hidden_size)
    }
    if add_bias:
        moe_state["layer.mlp.router.bias"] = torch.arange(num_experts, dtype=torch.float32) + 0.25
    for idx in range(num_local_experts):
        if use_te_grouped:
            moe_state[f"layer.mlp.experts.linear_fc1.weight{idx}"] = torch.zeros(
                moe_fc1_rows, hidden_size
            )
            moe_state[f"layer.mlp.experts.linear_fc2.weight{idx}"] = torch.zeros(
                hidden_size, moe_ffn
            )
            if add_bias:
                moe_state[f"layer.mlp.experts.linear_fc1.bias{idx}"] = torch.zeros(moe_fc1_rows)
                moe_state[f"layer.mlp.experts.linear_fc2.bias{idx}"] = torch.zeros(hidden_size)
        else:
            moe_state[f"layer.mlp.experts.local_experts.{idx}.linear_fc1.weight"] = torch.zeros(
                moe_fc1_rows, hidden_size
            )
            moe_state[f"layer.mlp.experts.local_experts.{idx}.linear_fc2.weight"] = torch.zeros(
                hidden_size, moe_ffn
            )
            if add_bias:
                moe_state[f"layer.mlp.experts.local_experts.{idx}.linear_fc1.bias"] = torch.zeros(
                    moe_fc1_rows
                )
                moe_state[f"layer.mlp.experts.local_experts.{idx}.linear_fc2.bias"] = torch.zeros(
                    hidden_size
                )

    dense_model = _DummyDenseModel(dense_ffn, dense_state)
    moe_layer = _DummyMoELayer(
        num_experts=num_experts,
        num_local_experts=num_local_experts,
        moe_ffn_hidden_size=moe_ffn,
        gated_linear_unit=gated_linear_unit,
        activation_func=activation_func,
        moe_router_topk=moe_router_topk,
        moe_router_pre_softmax=moe_router_pre_softmax,
        ep_rank=ep_rank,
        use_te_grouped=use_te_grouped,
    )
    moe_model = _DummyMoEModel(moe_layer, moe_state)
    return dense_model, moe_model


@pytest.mark.parametrize("activation_func,expected_exp", [(F.gelu, 1 / 3), (squared_relu, 1 / 4)])
@pytest.mark.parametrize("use_te_grouped", [False, True])
def test_glu_upcycling_splits_gate_and_up_halves_for_non_silu(
    activation_func, expected_exp, use_te_grouped
):
    """Non-SiLU GLU activations (GEGLU, Squared-ReGLU) must split gate and up halves per expert."""
    granularity, num_experts, dense_ffn = 2, 4, 8
    dense_model, moe_model = _build_dummy_pair(
        activation_func=activation_func,
        gated_linear_unit=True,
        granularity=granularity,
        num_experts=num_experts,
        dense_ffn=dense_ffn,
        add_bias=True,
        use_te_grouped=use_te_grouped,
    )
    upcycled = upcycling_utils.upcycle_state_dict([moe_model], [dense_model])["model"]

    scale = granularity**expected_exp
    gate_w, up_w = torch.chunk(dense_model.state_dict()["layer.mlp.linear_fc1.weight"], 2, dim=0)
    gate_b, up_b = torch.chunk(dense_model.state_dict()["layer.mlp.linear_fc1.bias"], 2, dim=0)
    gate_w_slices = torch.tensor_split(gate_w * scale, granularity, dim=0)
    up_w_slices = torch.tensor_split(up_w * scale, granularity, dim=0)
    gate_b_slices = torch.tensor_split(gate_b * scale, granularity, dim=0)
    up_b_slices = torch.tensor_split(up_b * scale, granularity, dim=0)

    for idx in range(num_experts):
        slice_id = idx % granularity
        expected_w = torch.cat([gate_w_slices[slice_id], up_w_slices[slice_id]], dim=0)
        expected_b = torch.cat([gate_b_slices[slice_id], up_b_slices[slice_id]], dim=0)
        if use_te_grouped:
            w_key = f"layer.mlp.experts.linear_fc1.weight{idx}"
            b_key = f"layer.mlp.experts.linear_fc1.bias{idx}"
        else:
            w_key = f"layer.mlp.experts.local_experts.{idx}.linear_fc1.weight"
            b_key = f"layer.mlp.experts.local_experts.{idx}.linear_fc1.bias"
        torch.testing.assert_close(upcycled[w_key], expected_w)
        torch.testing.assert_close(upcycled[b_key], expected_b)

    # Expanded expert copies must not share underlying storage.
    if use_te_grouped:
        w0 = upcycled["layer.mlp.experts.linear_fc1.weight0"]
        w2 = upcycled["layer.mlp.experts.linear_fc1.weight2"]
    else:
        w0 = upcycled["layer.mlp.experts.local_experts.0.linear_fc1.weight"]
        w2 = upcycled["layer.mlp.experts.local_experts.2.linear_fc1.weight"]
    assert w0.data_ptr() != w2.data_ptr()


@pytest.mark.parametrize("pre_softmax", [False, True])
def test_te_grouped_mlp_upcycling_converts_biases_matching_sequential(pre_softmax):
    """TEGroupedMLP upcycling must convert fc1/fc2 biases identically to SequentialMLP."""
    common = dict(
        activation_func=F.gelu,
        gated_linear_unit=False,
        granularity=2,
        num_experts=4,
        dense_ffn=8,
        add_bias=True,
        moe_router_topk=2,
        moe_router_pre_softmax=pre_softmax,
    )
    dense_seq, moe_seq = _build_dummy_pair(use_te_grouped=False, **common)
    dense_te, moe_te = _build_dummy_pair(use_te_grouped=True, **common)

    sd_seq = upcycling_utils.upcycle_state_dict([moe_seq], [dense_seq])["model"]
    sd_te = upcycling_utils.upcycle_state_dict([moe_te], [dense_te])["model"]

    for idx in range(4):
        te_b1 = sd_te[f"layer.mlp.experts.linear_fc1.bias{idx}"]
        seq_b1 = sd_seq[f"layer.mlp.experts.local_experts.{idx}.linear_fc1.bias"]
        te_b2 = sd_te[f"layer.mlp.experts.linear_fc2.bias{idx}"]
        seq_b2 = sd_seq[f"layer.mlp.experts.local_experts.{idx}.linear_fc2.bias"]
        assert te_b1.abs().max() > 0
        assert te_b2.abs().max() > 0
        torch.testing.assert_close(te_b1, seq_b1)
        torch.testing.assert_close(te_b2, seq_b2)
        expected_b2_scale = (4 / 2) if pre_softmax else 1.0
        torch.testing.assert_close(
            te_b2, dense_te.state_dict()["layer.mlp.linear_fc2.bias"] * expected_b2_scale
        )


def test_router_bias_replicated_across_granularity_and_1d_bias_preserved():
    """Router bias must be replicated per granular group, and size-1 fc1 bias must stay 1D."""
    dense_model, moe_model = _build_dummy_pair(
        activation_func=F.gelu,
        gated_linear_unit=False,
        granularity=2,
        num_experts=4,
        dense_ffn=2,  # moe_ffn = 1 -> fc1 bias per expert has shape (1,)
        add_bias=True,
        use_te_grouped=True,
    )
    orig_router_bias = moe_model.state_dict()["layer.mlp.router.bias"].clone()
    upcycled = upcycling_utils.upcycle_state_dict([moe_model], [dense_model])["model"]

    expected_router_bias = orig_router_bias[:2].repeat_interleave(2, dim=0)
    torch.testing.assert_close(upcycled["layer.mlp.router.bias"], expected_router_bias)
    assert upcycled["layer.mlp.experts.linear_fc1.bias0"].shape == (1,)


def test_squared_reglu_with_bias_is_exact_function_preserving_on_cpu():
    """Squared-ReGLU with biases must be exact function-preserving after upcycling."""
    torch.manual_seed(7)
    granularity, num_experts, hidden_size, dense_ffn = 2, 4, 16, 16
    dense_model, moe_model = _build_dummy_pair(
        activation_func=squared_relu,
        gated_linear_unit=True,
        granularity=granularity,
        num_experts=num_experts,
        hidden_size=hidden_size,
        dense_ffn=dense_ffn,
        add_bias=True,
        use_te_grouped=True,
    )
    # Use small normal weights to check exact forward parity.
    dsd = dense_model.state_dict()
    for k in dsd:
        dsd[k] = torch.randn_like(dsd[k]) * 0.2
    msd = moe_model.state_dict()
    msd["layer.mlp.router.weight"] = torch.randn_like(msd["layer.mlp.router.weight"])
    msd["layer.mlp.router.bias"] = torch.randn_like(msd["layer.mlp.router.bias"])

    upcycled = upcycling_utils.upcycle_state_dict([moe_model], [dense_model])["model"]

    x = torch.randn(12, hidden_size)
    # Dense Squared-ReGLU forward
    h = F.linear(x, dsd["layer.mlp.linear_fc1.weight"], dsd["layer.mlp.linear_fc1.bias"])
    h_gate, h_up = torch.chunk(h, 2, dim=-1)
    y_dense = F.linear(
        squared_relu(h_gate) * h_up,
        dsd["layer.mlp.linear_fc2.weight"],
        dsd["layer.mlp.linear_fc2.bias"],
    )

    # MoE top-2 forward using upcycled TEGroupedMLP weights, biases, and router
    logits = F.linear(x, upcycled["layer.mlp.router.weight"], upcycled["layer.mlp.router.bias"])
    topk_vals, topk_idx = torch.topk(logits, k=2, dim=-1)
    probs = torch.softmax(topk_vals, dim=-1)
    y_moe = torch.zeros_like(y_dense)
    for token_i in range(x.shape[0]):
        for slot in range(2):
            e = topk_idx[token_i, slot].item()
            eh = F.linear(
                x[token_i],
                upcycled[f"layer.mlp.experts.linear_fc1.weight{e}"],
                upcycled[f"layer.mlp.experts.linear_fc1.bias{e}"],
            )
            eg, eu = torch.chunk(eh, 2, dim=-1)
            ey = F.linear(
                squared_relu(eg) * eu,
                upcycled[f"layer.mlp.experts.linear_fc2.weight{e}"],
                upcycled[f"layer.mlp.experts.linear_fc2.bias{e}"],
            )
            y_moe[token_i] += probs[token_i, slot] * ey

    torch.testing.assert_close(y_moe, y_dense, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("ep_rank", [0, 1, 2, 3])
def test_ep_rank_slicing_te_grouped_with_glu_and_bias(ep_rank):
    """Each EP rank receives the exact local slice of GLU weights and biases for TEGroupedMLP."""
    granularity, num_experts, ep_size, dense_ffn = 4, 8, 4, 16
    dense_model, moe_model = _build_dummy_pair(
        activation_func=F.gelu,
        gated_linear_unit=True,
        granularity=granularity,
        num_experts=num_experts,
        ep_size=ep_size,
        ep_rank=ep_rank,
        dense_ffn=dense_ffn,
        add_bias=True,
        use_te_grouped=True,
    )
    upcycled = upcycling_utils.upcycle_state_dict([moe_model], [dense_model])["model"]

    scale = granularity ** (1 / 3)
    gate_w, up_w = torch.chunk(dense_model.state_dict()["layer.mlp.linear_fc1.weight"], 2, dim=0)
    gate_b, up_b = torch.chunk(dense_model.state_dict()["layer.mlp.linear_fc1.bias"], 2, dim=0)
    gate_w_slices = torch.tensor_split(gate_w * scale, granularity, dim=0)
    up_w_slices = torch.tensor_split(up_w * scale, granularity, dim=0)
    gate_b_slices = torch.tensor_split(gate_b * scale, granularity, dim=0)
    up_b_slices = torch.tensor_split(up_b * scale, granularity, dim=0)

    num_local = num_experts // ep_size
    for local_idx in range(num_local):
        global_idx = ep_rank * num_local + local_idx
        slice_id = global_idx % granularity
        expected_w = torch.cat([gate_w_slices[slice_id], up_w_slices[slice_id]], dim=0)
        expected_b = torch.cat([gate_b_slices[slice_id], up_b_slices[slice_id]], dim=0)
        torch.testing.assert_close(
            upcycled[f"layer.mlp.experts.linear_fc1.weight{local_idx}"], expected_w
        )
        torch.testing.assert_close(
            upcycled[f"layer.mlp.experts.linear_fc1.bias{local_idx}"], expected_b
        )
        torch.testing.assert_close(
            upcycled[f"layer.mlp.experts.linear_fc2.bias{local_idx}"],
            dense_model.state_dict()["layer.mlp.linear_fc2.bias"],
        )


def test_upcycle_packed_te_bias_load():
    """A packed target must load both nonzero biases from this EP rank's experts."""
    dense_model, moe_model = _build_dummy_pair(
        activation_func=F.gelu,
        gated_linear_unit=True,
        granularity=4,
        num_experts=8,
        ep_size=4,
        ep_rank=1,
        use_te_grouped=True,
    )
    indexed = upcycling_utils.upcycle_state_dict([moe_model], [dense_model])["model"]
    moe_model.mlp.config.moe_single_grouped_bias = True
    state = moe_model.state_dict()
    prefix = "layer.mlp.experts."
    target = torch.nn.Module()
    for name in ("linear_fc1", "linear_fc2"):
        linear = torch.nn.Module()
        target.add_module(name, linear)
        key = f"{prefix}{name}."
        for i in range(2):
            linear.register_parameter(f"weight{i}", torch.nn.Parameter(state[key + f"weight{i}"]))
        bias = torch.stack([state.pop(key + f"bias{i}") for i in range(2)])
        linear.register_parameter("bias", torch.nn.Parameter(bias))
        state[key + "bias"] = bias

    converted = upcycling_utils.upcycle_state_dict([moe_model], [dense_model])["model"]
    target.load_state_dict(
        {k.removeprefix(prefix): v for k, v in converted.items() if k.startswith(prefix)},
        strict=True,
    )
    for name, linear in target.named_children():
        expected = torch.stack([indexed[f"{prefix}{name}.bias{i}"] for i in range(2)])
        torch.testing.assert_close(linear.bias, expected)
