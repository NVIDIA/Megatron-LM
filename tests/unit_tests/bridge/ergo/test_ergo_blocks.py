# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Each Ergo block of the bridge-built toy model and its RoPE against transformers' modules."""

import copy

import pytest
import torch
import torch.nn.functional as F

from tests.unit_tests.bridge.ergo import bridge_harness as bh
from tests.unit_tests.bridge.ergo import ergo_testing as et

pytestmark = [pytest.mark.single_rank]

HF_LAYER = 1  # the first MoE layer
# Megatron positions: HF layer i is attention at 2 * i and FFN at 2 * i + 1.
ATTN, FFN = f"decoder.layers.{2 * HF_LAYER}", f"decoder.layers.{2 * HF_LAYER + 1}"


# A fresh build per test: the tests overwrite weights with the HF module's under test.
@pytest.fixture
def megatron_fp32(toy_bridge, megatron_single_rank):
    return bh.unwrap(bh.build_model(toy_bridge, dtype=torch.float32, load_weights=False))


@pytest.fixture
def local_fp32(toy_bridge, megatron_single_rank):
    """The local backend, whose GEMMs ``bh.ieee_fp32`` keeps in IEEE FP32."""
    return bh.unwrap(bh.build_model(toy_bridge, backend="local", load_weights=False))


@pytest.fixture
def megatron_bf16(toy_bridge, megatron_single_rank):
    return bh.unwrap(bh.build_model(toy_bridge, dtype=torch.bfloat16, load_weights=False))


def param(module, name: str) -> torch.Tensor:
    return {**dict(module.named_parameters()), **dict(module.named_buffers())}[name]


@torch.no_grad()
def copy_into(module, name: str, value: torch.Tensor) -> None:
    target = param(module, name)
    assert target.shape == value.shape, f"{name}: {tuple(target.shape)} != {tuple(value.shape)}"
    target.copy_(value.to(target.dtype))


@et.requires_cuda
def test_spec_builds_ergo_blocks(megatron_fp32):
    from megatron.bridge.models.ergo.modeling import blocks
    from megatron.bridge.models.ergo.modeling.rope import ErgoRotaryEmbedding

    expected = {
        f"{ATTN}.self_attn_bda": blocks.ErgoResidualGate,
        f"{FFN}.mlp_bda": blocks.ErgoResidualGate,
        "decoder.layers.1.mlp_bda": blocks.ErgoResidualGate,
        f"{FFN}.mlp.experts": blocks.ErgoExperts,
        f"{FFN}.mlp.shared_experts": blocks.ErgoSharedExpertMLP,
        f"{FFN}.mlp.router": blocks.ErgoRouter,
        "rotary_pos_emb": ErgoRotaryEmbedding,
    }
    wrong = {
        name: type(megatron_fp32.get_submodule(name)).__name__
        for name, cls in expected.items()
        if not isinstance(megatron_fp32.get_submodule(name), cls)
    }
    assert not wrong, wrong
    assert megatron_fp32.rotary_pos_emb.rotary_interleaved


@et.requires_cuda
@pytest.mark.parametrize("spec", ["default", "factory", "module_spec"])
def test_every_stack_spec_form_builds_ergo_blocks_with_local_attention(
    toy_bridge, megatron_single_rank, spec
):
    """A default, factory or ``ModuleSpec`` ``hybrid_stack_spec`` honours the local backend."""
    from megatron.bridge.models.ergo.modeling.blocks import (
        ErgoResidualGate,
        get_ergo_hybrid_stack_spec,
    )
    from megatron.core.transformer.dot_product_attention import DotProductAttention

    overrides = {}
    if spec == "factory":
        overrides["hybrid_stack_spec"] = lambda config: get_ergo_hybrid_stack_spec(config)
    elif spec == "module_spec":
        # A TE spec: the local backend must still swap in local core attention.
        te_config = toy_bridge.get_model_config()
        bh.apply_settings(te_config, bh.one_rank_settings())
        overrides["hybrid_stack_spec"] = get_ergo_hybrid_stack_spec(te_config)
    model = bh.unwrap(bh.build_model(toy_bridge, backend="local", load_weights=False, **overrides))
    attention = model.get_submodule(f"{ATTN}.self_attention.core_attention")
    assert isinstance(attention, DotProductAttention), type(attention)
    assert isinstance(model.get_submodule(f"{FFN}.mlp_bda"), ErgoResidualGate)


class _DynamicBatchingContext:
    def is_dynamic_batching(self) -> bool:
        return True


@et.requires_cuda
@pytest.mark.parametrize("by_keyword", [True, False], ids=["keyword", "positional"])
def test_attention_refuses_dynamic_batching(megatron_fp32, by_keyword):
    attention = megatron_fp32.get_submodule(f"{ATTN}.self_attention")
    hidden = torch.zeros(3, 1, megatron_fp32.config.hidden_size)
    args, kwargs = (hidden, None), {"inference_context": _DynamicBatchingContext()}
    if not by_keyword:
        args, kwargs = (*args, None, _DynamicBatchingContext()), {}
    with pytest.raises(ValueError, match="dynamic-batching inference"):
        attention(*args, **kwargs)


@et.requires_cuda
@pytest.mark.parametrize(
    "kwargs", [{"split_qkv": False}, {"output_gate": True}], ids=["fused_qkv", "output_gate"]
)
def test_attention_refuses_fused_qkv_and_an_output_gate(megatron_fp32, kwargs):
    attention = megatron_fp32.get_submodule(f"{ATTN}.self_attention")
    hidden = torch.zeros(3, 1, megatron_fp32.config.hidden_size, device=et.module_device(attention))
    with pytest.raises(ValueError, match=r"split Q/K/V without an output gate"):
        attention.get_query_key_value_tensors(hidden, **kwargs)


@et.requires_cuda
def test_experts_refuse_zero_copy_buffers(megatron_fp32):
    """Megatron-Core's MoE layer passes these when the dispatcher provides them."""
    experts = megatron_fp32.get_submodule(f"{FFN}.mlp.experts")
    device = et.module_device(experts)
    hidden = torch.zeros(2, megatron_fp32.config.hidden_size, device=device)
    tokens_per_expert = torch.tensor([2] + [0] * (experts.num_local_experts - 1))
    with pytest.raises(ValueError, match=r"zero-copy expert buffers \(\['output_buffer'\]\)"):
        experts(hidden, tokens_per_expert, torch.ones(2, device=device), output_buffer=hidden)


@pytest.mark.parametrize("base", ["other_class", "not_a_partial"])
def test_experts_refuse_another_backend_class(base):
    from functools import partial

    from megatron.bridge.models.ergo.modeling.blocks import _ergo_experts

    experts = {"other_class": partial(torch.nn.Linear, 4, 4), "not_a_partial": torch.nn.Linear}
    with pytest.raises(TypeError, match=r"Ergo expects TEGroupedMLP or SequentialMLP"):
        _ergo_experts(experts[base])


class _FusedResidualNorm(torch.nn.Module):
    returns_residual = True

    def __init__(self, config, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))


class _BiasedNorm(_FusedResidualNorm):
    returns_residual = False

    def __init__(self, config, hidden_size: int, eps: float) -> None:
        super().__init__(config, hidden_size, eps)
        self.bias = torch.nn.Parameter(torch.zeros(hidden_size))


@pytest.mark.parametrize(
    ("norm_cls", "message"),
    [
        (_FusedResidualNorm, r"fused residual RMSNorm"),
        (_BiasedNorm, r"without a bias; _BiasedNorm has one"),
    ],
    ids=["fused_residual", "bias"],
)
def test_ergo_norm_refuses_a_fused_residual_or_biased_norm(norm_cls, message):
    from megatron.bridge.models.ergo.modeling.blocks import ergo_norm

    with pytest.raises(ValueError, match=message):
        ergo_norm(None, 8, 1e-5, norm_cls=norm_cls)


def test_builder_refuses_a_config_that_is_not_ergo():
    from types import SimpleNamespace

    from megatron.bridge.models.ergo.ergo_builder import ErgoModelBuilder

    with pytest.raises(TypeError, match=r"Expected ErgoModelConfig, got SimpleNamespace"):
        ErgoModelBuilder(SimpleNamespace())


def test_builder_refuses_a_virtual_pipeline_stage(toy_bridge):
    from megatron.bridge.models.ergo.ergo_builder import ErgoModelBuilder

    builder = ErgoModelBuilder(copy.deepcopy(toy_bridge.get_model_config()))
    with pytest.raises(ValueError, match=r"does not support virtual pipeline stages"):
        builder.build_model(None, vp_stage=1)


# ErgoResidualGate (BDA slot: .gate, .post_norm)


def run_bda(gate, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    target = et.module_device(gate)
    output = gate(gate.training, False)((branch.to(target), None), residual.to(target), 0.0)
    return output.cpu()


def gate_inputs(hidden: int, dtype: torch.dtype, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    branch = torch.randn(5, 2, hidden, generator=generator).to(dtype)  # [s, b, h]
    residual = torch.randn(5, 2, hidden, generator=generator) * 3.0  # the FP32 residual stream
    return branch, residual


@et.requires_cuda
@pytest.mark.parametrize(
    ("bias", "dropout", "message"),
    [
        (True, 0.0, r"bias-free; the residual gate received a bias"),
        (False, 0.1, r"hidden_dropout=0"),
    ],
    ids=["bias", "dropout"],
)
def test_residual_gate_refuses_a_bias_and_dropout(megatron_fp32, bias, dropout, message):
    gate = megatron_fp32.get_submodule(f"{FFN}.mlp_bda")
    target = et.module_device(gate)
    branch, residual = (
        t.to(target) for t in gate_inputs(megatron_fp32.config.hidden_size, torch.float32)
    )
    with pytest.raises(ValueError, match=message):
        gate(True, False)((branch, torch.zeros_like(branch) if bias else None), residual, dropout)


@et.requires_cuda
@pytest.mark.parametrize("case", ["fp32", "fp32_extreme_logits", "bf16"])
def test_residual_gate_matches_hf(request, toy_hf_config, case):
    """sigmoid(s) * post_norm(branch) + sqrt(1 + g) * exp(-softplus(s) / 2) * residual, in FP32."""
    dtype = torch.bfloat16 if case == "bf16" else torch.float32
    model = request.getfixturevalue("megatron_bf16" if case == "bf16" else "megatron_fp32")
    hf_layer = request.getfixturevalue("hf_bf16" if case == "bf16" else "hf_fp32").model.layers[1]
    hf_norm, hf_gate = hf_layer.post_attention_layernorm, copy.deepcopy(
        hf_layer.attention_residual_gate
    )
    if case == "fp32_extreme_logits":
        # Where FP32 sigmoid rounds to 1, sqrt(1 - g^2) and clamps lose the residual weight.
        with torch.no_grad():
            hf_gate.weight.copy_(torch.linspace(-60.0, 60.0, toy_hf_config.hidden_size))
    gate = model.get_submodule(f"{ATTN}.self_attn_bda")
    copy_into(gate, "post_norm.weight", hf_norm.weight)
    copy_into(gate, "gate", hf_gate.weight)
    branch, residual = gate_inputs(toy_hf_config.hidden_size, dtype)
    with torch.no_grad():
        actual = run_bda(gate, branch, residual)
        normed = hf_norm(branch.float())
        expected = hf_gate(normed, residual)
        # The TE post-norm differs by an ulp, which cancellation amplifies; measure the error
        # against |g * branch| + |r * residual| instead of |output|.
        terms = hf_gate(normed, 0 * residual).abs() + hf_gate(0 * normed, residual).abs()
    assert actual.dtype == torch.float32, actual.dtype
    scale = torch.maximum(terms, expected.abs())
    error = ((actual.double() - expected.double()).abs() / scale.double().clamp_min(1e-300)).max()
    assert error <= 1e-6, f"max relative {error:.3e}"


@et.requires_cuda
def test_residual_gate_gradients_are_finite_at_extreme_logits(megatron_fp32, toy_hf_config):
    gate = megatron_fp32.get_submodule(f"{ATTN}.self_attn_bda")
    copy_into(gate, "gate", torch.linspace(-60.0, 60.0, toy_hf_config.hidden_size))
    branch, residual = (
        t.requires_grad_(True) for t in gate_inputs(toy_hf_config.hidden_size, torch.float32)
    )
    run_bda(gate, branch, residual).square().sum().backward()
    grads = [
        param(gate, "gate").grad,
        param(gate, "post_norm.weight").grad,
        branch.grad,
        residual.grad,
    ]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


# Experts, shared expert, router


def random_routes(tokens: int, num_experts: int, top_k: int, seed: int = 3):
    """Distinct top-k experts per token (the last expert empty), weights in [0.25, 1.25).

    Returns HF's [T, k] indices and weights and the one-rank permuted order (by expert, then token).
    """
    generator = torch.Generator().manual_seed(seed)
    index = torch.stack(
        [torch.randperm(num_experts - 1, generator=generator)[:top_k] for _ in range(tokens)]
    )
    weights = torch.rand(tokens, top_k, generator=generator) + 0.25
    order = torch.argsort(index.flatten() * tokens + torch.arange(tokens).repeat_interleave(top_k))
    token = torch.arange(tokens).repeat_interleave(top_k)[order]
    tokens_per_expert = torch.bincount(index.flatten(), minlength=num_experts)
    return index, weights, token, tokens_per_expert, weights.flatten()[order]


def reference_expert_norm(norm, hidden_states, tokens_per_expert):
    """transformers' one-shot ``ErgoExpertNorm``: one gathered FP32 scale per row, no recompute."""
    counts = torch.as_tensor(tokens_per_expert, device=hidden_states.device)
    expert_ids = torch.repeat_interleave(torch.arange(norm.num_local_experts), counts.cpu())
    weights = torch.stack([getattr(norm, f"weight{e}") for e in range(norm.num_local_experts)])
    normalized = F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), eps=norm.eps)
    return (normalized * weights[expert_ids.to(hidden_states.device)]).to(hidden_states.dtype)


EXPERT_COUNTS = {
    "list": lambda counts: counts,
    "pageable": torch.tensor,
    "pinned": lambda counts: torch.tensor(counts).pin_memory(),
    "device": lambda counts: torch.tensor(counts, device="cuda"),
}


@pytest.mark.parametrize("chunk_rows", [7, None], ids=["chunked", "one_chunk"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("counts_as", sorted(EXPERT_COUNTS))
def test_expert_norm_is_bitwise_the_gathered_norm(monkeypatch, dtype, counts_as, chunk_rows):
    """Forward, input and weight gradients match the one-shot gather, empty experts included."""
    from types import SimpleNamespace

    from megatron.bridge.models.ergo.modeling import blocks

    if counts_as in ("pinned", "device") and not torch.cuda.is_available():
        pytest.skip(f"{counts_as} counts need CUDA")
    counts, hidden = [5, 0, 17, 1, 0, 33, 2, 6], 48
    if chunk_rows is not None:  # chunk boundaries inside and between expert segments
        monkeypatch.setattr(blocks, "EXPERT_SCALE_CHUNK_ELEMENTS", chunk_rows * hidden)
    norm = blocks.ErgoExpertNorm(
        len(counts), hidden, 1e-3, SimpleNamespace(use_cpu_initialization=True)
    ).to(et.device())
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for weight in norm.parameters():
            weight.copy_(torch.randn(weight.shape, generator=generator) * 0.3 + 1.0)
    x = (torch.randn(sum(counts), hidden, generator=generator) * 3.0).to(dtype)
    grad = torch.randn(x.shape, generator=generator).to(dtype)
    results = []
    for forward in (reference_expert_norm, type(norm).__call__):
        # A fresh leaf per forward: on the CPU, x.to(device) is x itself.
        inputs = x.to(et.device()).detach().clone().requires_grad_(True)
        norm.zero_grad()
        output = forward(norm, inputs, EXPERT_COUNTS[counts_as](counts))
        output.backward(grad.to(et.device()))
        grads = [inputs.grad, *(w.grad for w in norm.parameters())]
        results.append([output.detach().clone(), *(g.detach().clone() for g in grads)])
    names = ["output", "input grad", *(f"weight{e} grad" for e in range(len(counts)))]
    differ = [name for name, *pair in zip(names, *results) if not et.same_bits(*pair)]
    assert not differ, differ
    assert not results[1][3].any()  # weight1 has no rows


def test_expert_norm_refuses_checkpointing_without_process_groups():
    from types import SimpleNamespace

    from megatron.bridge.models.ergo.modeling.blocks import ErgoExpertNorm

    norm = ErgoExpertNorm(4, 8, 1e-5, SimpleNamespace(use_cpu_initialization=True))
    with pytest.raises(ValueError, match="needs the experts' process groups"):
        norm.sharded_state_dict(metadata={"dp_cp_group": None})


@et.requires_cuda
def test_experts_match_hf(local_fp32, hf_fp32, toy_hf_config):
    """Each route is MLP'd by its expert, normalized with that expert's scale, then weighted."""
    experts = local_fp32.get_submodule(f"{FFN}.mlp.experts")
    hf_experts = hf_fp32.model.layers[HF_LAYER].mlp.experts
    for e in range(hf_experts.num_experts):
        mlp = f"local_experts.{e}"
        copy_into(experts, f"{mlp}.linear_fc1.weight", hf_experts.up_proj[e].T)  # [H, I] in x out
        copy_into(experts, f"{mlp}.linear_fc2.weight", hf_experts.down_proj[e].T)
        copy_into(experts, f"linear_fc2_norm.weight{e}", hf_experts.post_expert_norm.weight[e])
    index, weights, token, tokens_per_expert, probs = random_routes(11, 8, 2)
    x = torch.randn(11, toy_hf_config.hidden_size, generator=torch.Generator().manual_seed(5))
    target = et.module_device(experts)
    with torch.no_grad(), bh.ieee_fp32():
        rows, bias = et.to_device(
            experts(x[token].to(target), tokens_per_expert, probs.to(target)), "cpu"
        )
        expected = hf_experts(x, index, weights)
    assert bias is None
    actual = torch.zeros_like(x).index_add_(0, token, rows)
    assert et.max_relative(actual, expected) <= 1e-5


@et.requires_cuda
def test_shared_expert_matches_hf(local_fp32, hf_fp32, toy_hf_config):
    shared = local_fp32.get_submodule(f"{FFN}.mlp.shared_experts")
    hf_shared = hf_fp32.model.layers[HF_LAYER].mlp.shared_experts
    copy_into(shared, "linear_fc1.weight", hf_shared.up_proj.weight)
    copy_into(shared, "linear_fc2.weight", hf_shared.down_proj.weight)
    copy_into(shared, "post_norm.weight", hf_shared.norm.weight)
    x = torch.randn(5, 2, toy_hf_config.hidden_size, generator=torch.Generator().manual_seed(5))
    with torch.no_grad(), bh.ieee_fp32():
        actual, expected = et.call_on_device(shared, x), hf_shared(x)
    actual = actual[0] if isinstance(actual, tuple) else actual
    assert et.max_relative(actual, expected) <= 1e-5


def load_router(router, hf_router) -> None:
    copy_into(router, "weight", hf_router.linear.weight)
    copy_into(router, "expert_bias", hf_router.e_score_correction_bias)


def router_input(hidden: int) -> torch.Tensor:
    return torch.randn(24, 1, hidden, generator=torch.Generator().manual_seed(7))


@et.requires_cuda
def test_router_matches_hf(local_fp32, hf_fp32, toy_hf_config):
    """Selection is topk(sigmoid(logits) + bias); weights are the normalized, scaled scores."""
    router = local_fp32.get_submodule(f"{FFN}.mlp.router").eval()
    hf_router = hf_fp32.model.layers[HF_LAYER].mlp.gate
    load_router(router, hf_router)
    x = router_input(toy_hf_config.hidden_size)
    with torch.no_grad(), bh.ieee_fp32():
        probs, routing_map = et.call_on_device(router, x)
        _, hf_weights, hf_index = hf_router(x.reshape(-1, x.shape[-1]))
    assert torch.equal(
        routing_map.bool(), torch.zeros_like(routing_map.bool()).scatter_(1, hf_index, True)
    )
    gathered = probs.gather(1, hf_index).double()
    assert ((gathered - hf_weights.double()).abs() / hf_weights.double().abs()).max() <= 1e-6


@et.requires_cuda
def test_router_bias_survives_module_moves(megatron_bf16):
    """``.to(bfloat16)`` and device moves keep ``expert_bias`` an FP32 buffer with its values."""
    router = megatron_bf16.get_submodule(f"{FFN}.mlp.router")
    bias = param(router, "expert_bias")
    values = (torch.linspace(-1, 1, bias.numel()) + 1e-4).to(bias.device)  # not BF16-representable
    copy_into(router, "expert_bias", values)
    router.to(torch.bfloat16)
    router._apply(lambda t: t.clone())  # as .cuda() / .to(device) do to every buffer
    router.bfloat16()
    assert param(router, "expert_bias").dtype == torch.float32
    assert torch.equal(param(router, "expert_bias"), values)
    assert param(router, "weight").dtype == torch.bfloat16
    assert "expert_bias" not in dict(router.named_parameters())


@et.requires_cuda
def test_router_bias_is_frozen_through_backward_and_bias_update(
    megatron_fp32, hf_fp32, toy_hf_config
):
    """HF never updates ``router_bias``; Megatron-Core's bias-update hook must leave it alone."""
    from megatron.core.distributed.finalize_model_grads import _update_router_expert_bias

    router = megatron_fp32.get_submodule(f"{FFN}.mlp.router").train()
    load_router(router, hf_fp32.model.layers[HF_LAYER].mlp.gate)
    before = param(router, "expert_bias").clone()
    try:
        probs, _ = et.call_on_device(router, router_input(toy_hf_config.hidden_size))
        probs.square().sum().backward()
        _update_router_expert_bias([router], router.config)
    finally:
        router.eval()
    assert param(router, "weight").grad is not None
    et.assert_bitwise_equal(param(router, "expert_bias"), before, "expert_bias")


def default_router(megatron_fp32, default_hf_config, device: str):
    """An ErgoRouter at ``ErgoConfig``'s default experts, top-k and scaling factor.

    With a random FP32 bias.
    """
    from megatron.bridge.models.ergo.modeling import blocks
    from megatron.core.process_groups_config import ProcessGroupCollection

    config = copy.copy(megatron_fp32.get_submodule(f"{FFN}.mlp.router").config)
    config.num_moe_experts = default_hf_config.num_experts
    config.moe_router_topk = default_hf_config.num_experts_per_tok
    config.moe_router_topk_scaling_factor = default_hf_config.moe_routed_scaling_factor
    groups = ProcessGroupCollection.use_mpu_process_groups()
    router = blocks.ErgoRouter(config, pg_collection=groups).eval().to(device)
    bias = torch.randn(config.num_moe_experts, generator=torch.Generator().manual_seed(3)) / 50
    copy_into(router, "expert_bias", bias)
    return router


def mixed_logits(num_experts: int, device: str) -> torch.Tensor:
    """[4096, 1, num_experts] FP32 logits whose magnitudes span 1e-3 to 10."""
    generator = torch.Generator().manual_seed(11)
    logits = torch.randn(4096, 1, num_experts, generator=generator)
    return (logits * 10.0 ** torch.randint(-3, 2, logits.shape, generator=generator)).to(device)


def sorted_topk_routing(logits, bias, topk: int, scaling_factor: float):
    """(probs, routing_map): sigmoid top-k weights summed in sorted order of the biased scores."""
    logits = logits.view(-1, logits.shape[-1])
    scores = torch.sigmoid(logits.float())
    order = (scores + bias.float()).topk(topk, dim=1, sorted=True).indices
    picked = scores.gather(1, order)
    probs = (picked / (picked.sum(dim=-1, keepdim=True) + 1e-20) * scaling_factor).type_as(logits)
    routing_map = torch.zeros_like(logits, dtype=torch.bool).scatter(1, order, True)
    return torch.zeros_like(logits).scatter(1, order, probs), routing_map


DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs CUDA.")
    ),
]


@et.requires_cuda
@pytest.mark.parametrize("device", DEVICES)
def test_router_weights_do_not_depend_on_grad_mode(megatron_fp32, default_hf_config, device):
    """Full recompute routes the first forward under no_grad; the weights must not change."""
    router = default_router(megatron_fp32, default_hf_config, device)
    logits = mixed_logits(default_hf_config.num_experts, device)
    with torch.enable_grad():
        with_grad = router.routing(logits)
    with torch.no_grad():
        without_grad = router.routing(logits)
    expected = sorted_topk_routing(
        logits, router.expert_bias, router.topk, router.config.moe_router_topk_scaling_factor
    )
    for name, actual, grad_on, reference in zip(
        ("probs", "routing_map"), without_grad, with_grad, expected
    ):
        et.assert_bitwise_equal(actual, grad_on, f"{name} without grad against with grad")
        et.assert_bitwise_equal(grad_on, reference, f"{name} against the sorted reference")


@et.requires_cuda
@pytest.mark.parametrize("device", DEVICES)
def test_sorted_order_probs_are_bitwise_megatron_cores(megatron_fp32, default_hf_config, device):
    """With grad enabled the recomputation repeats Megatron-Core's ops in its order."""
    from megatron.core.transformer.moe.router import TopKRouter

    router = default_router(megatron_fp32, default_hf_config, device)
    logits = mixed_logits(default_hf_config.num_experts, device)
    probs, routing_map = TopKRouter.routing(router, logits)
    et.assert_bitwise_equal(router._probs_in_sorted_order(logits, routing_map), probs, "probs")


# FP32 norms: Megatron position -> (HF module, input dtype in a BF16 run)

NORMS = {
    f"{ATTN}.input_layernorm": (f"model.layers.{HF_LAYER}.input_layernorm", torch.float32),
    f"{FFN}.pre_mlp_layernorm": (
        f"model.layers.{HF_LAYER}.pre_feedforward_layernorm",
        torch.float32,
    ),
    "decoder.layers.1.pre_mlp_layernorm": (
        "model.layers.0.pre_feedforward_layernorm",
        torch.float32,
    ),
    f"{ATTN}.self_attention.q_layernorm": (
        f"model.layers.{HF_LAYER}.self_attn.q_norm",
        torch.bfloat16,
    ),
    f"{ATTN}.self_attention.k_layernorm": (
        f"model.layers.{HF_LAYER}.self_attn.k_norm",
        torch.bfloat16,
    ),
    "decoder.final_norm": ("model.norm", torch.float32),
}


@et.requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("position", sorted(NORMS))
def test_norm_matches_hf(request, position, dtype):
    """RMSNorm in FP32 with eps = rms_norm_eps; a BF16 build rounds the output to BF16 once."""
    bf16 = dtype == torch.bfloat16
    norm = request.getfixturevalue("megatron_bf16" if bf16 else "megatron_fp32").get_submodule(
        position
    )
    hf_path, input_dtype = NORMS[position]
    hf_norm = request.getfixturevalue("hf_bf16" if bf16 else "hf_fp32").get_submodule(hf_path)
    copy_into(norm, "weight", hf_norm.weight)
    x = torch.randn(6, 2, hf_norm.weight.numel(), generator=torch.Generator().manual_seed(9)) * 2.5
    x = x.to(input_dtype if bf16 else torch.float32)
    with torch.no_grad():
        actual, expected = et.call_on_device(norm, x), hf_norm(x).to(dtype)
    assert actual.dtype == dtype, actual.dtype
    if bf16:
        ulps = et.bf16_ulps(actual, expected)
        assert (ulps == 0).float().mean() >= 0.999 and ulps.max() <= 1
    else:
        error = ((actual.double() - expected.double()).abs() / expected.double().abs()).max()
        assert error <= 1e-5, f"max relative {error:.3e}"


# ErgoRotaryEmbedding past position one million

# 576 far positions, where FP32 angles differ from FP64. The head_dim and theta are made up for the
# test that runs without transformers' Ergo; the others read ErgoConfig's defaults.
POSITIONS = torch.arange(1_100_000, 1_100_576)
HEAD_DIM, THETA = 96, 250_000.0


def default_rope(default_hf_config) -> tuple[int, float]:
    """(head_dim, theta) of ``ErgoConfig``'s defaults."""
    theta = default_hf_config.rope_parameters["sliding_attention"]["rope_theta"]
    return default_hf_config.hidden_size // default_hf_config.num_attention_heads, theta


def far_embedding(head_dim: int, theta: float) -> torch.Tensor:
    """``forward``'s [s, 1, 1, d] embedding: FP64 angles interleaved as [f0, f0, f1, f1, ...]."""
    from megatron.bridge.models.ergo.modeling.rope import ErgoRotaryEmbedding

    rope = ErgoRotaryEmbedding(kv_channels=head_dim, rotary_base=theta, use_cpu_initialization=True)
    return rope(POSITIONS.numel(), offset=int(POSITIONS[0])).cpu()


def test_inv_freq_is_bitwise_hf_on_the_model_device(default_hf_config):
    """``inv_freq`` on CUDA when available (the builder's default), else on the CPU."""
    from transformers.models.ergo.modeling_ergo import ErgoRotaryEmbedding as HFRotaryEmbedding

    from megatron.bridge.models.ergo.modeling.rope import ErgoRotaryEmbedding

    on_cuda = torch.cuda.is_available()
    hf_rope = HFRotaryEmbedding(default_hf_config).to(et.device())
    head_dim, theta = default_rope(default_hf_config)
    rope = ErgoRotaryEmbedding(head_dim, rotary_base=theta, use_cpu_initialization=not on_cuda)
    assert rope.inv_freq.device == et.device(), rope.inv_freq.device
    et.assert_bitwise_equal(rope.inv_freq, hf_rope.sliding_attention_inv_freq, "inv_freq")


@pytest.fixture(scope="module")
def embedding(bridge_runtime):
    return far_embedding(HEAD_DIM, THETA)


@et.requires_cuda
def test_angles_are_fp64_and_bitwise_hf(embedding):
    expected = torch.repeat_interleave(et.rope_angles_fp64(POSITIONS, HEAD_DIM, THETA), 2, -1)
    et.assert_bitwise_equal(embedding, expected[:, None, None, :], "RoPE embedding")


@et.requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_rotation_matches_hf_near_1m_positions(bridge_runtime, default_hf_config, dtype):
    """``ErgoSelfAttention``'s rotation (FP32 q/k, unfused interleaved RoPE, one rounding)."""
    from megatron.core.models.common.embeddings.rope_utils import _apply_rotary_pos_emb_bshd

    head_dim, theta = default_rope(default_hf_config)
    embedding = far_embedding(head_dim, theta)
    generator = torch.Generator().manual_seed(0)
    q = torch.randn(POSITIONS.numel(), 1, 8, head_dim, generator=generator).to(dtype)
    actual = _apply_rotary_pos_emb_bshd(q.float(), embedding, rotary_interleaved=True).to(dtype)
    violation = et.rope_bar_violation(actual, et.hf_rope(q, theta, POSITIONS), reference=q)
    assert violation is None, violation


def test_meta_expert_norm_and_gate_materialize_with_initial_values():
    """MFSDP resets each module independently, including the nonstandard gain names."""
    from types import SimpleNamespace

    from megatron.bridge.models.ergo.modeling.blocks import ErgoExpertNorm, ErgoResidualGate
    from megatron.core.distributed.fsdp.mcore_adapter_v2 import _materialize_meta_module

    config = SimpleNamespace(
        init_model_with_meta_device=True,
        hidden_size=64,
        sequence_parallel=False,
        layernorm_epsilon=1e-5,
    )

    def norm_cls(config, hidden_size, eps):
        return torch.nn.RMSNorm(hidden_size, eps=eps)

    with torch.device("meta"):
        gate = ErgoResidualGate(config, norm_cls=norm_cls)
        norm = ErgoExpertNorm(2, 64, 1e-5, config)
    for module in (gate, norm):
        assert all(p.is_meta for p in module.parameters(recurse=False))
        _materialize_meta_module(module, torch.device("cpu"))
    assert torch.equal(gate.gate, torch.zeros(64))
    assert gate.gate.keep_in_fp32 and not gate.gate.sequence_parallel
    for gain in norm.parameters():
        assert torch.equal(gain, torch.ones(64))
        assert gain.keep_in_fp32 and not gain.allreduce and not gain.sequence_parallel
