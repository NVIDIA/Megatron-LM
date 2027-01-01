# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""moe_expert_width_pad_multiple: experts built with padded hidden / FFN widths (GPT-OSS 2880 ->
2944) behind the EP=1 HybridEP dispatch (tokens gathered into zero-padded rows) and local combine
(logical columns only, optionally with the fused residual add).

The padded model must be the unpadded model: same logical initial weights, bitwise equal outputs,
input / residual gradients and logical weight gradients, exactly zero padding gradients, the
padding stays zero through Adam(W) steps and the logical weights stay bitwise equal, also under
CUDA graph capture. Under NVFP4 the padded experts run (the grouped NVFP4 RHT quantize needs
widths that are multiples of 128)."""

import dataclasses

import pytest
import torch

import megatron.core.transformer.moe.fused_a2a as fused_a2a
from megatron.core import parallel_state
from megatron.core.fp4_utils import get_fp4_context
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.fusions.fused_hybridep_row_to_token import (
    _gather_rows_padded_torch,
    hybridep_local_gather_rows,
)
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.transformer.moe.experts import _expert_tensors, _ExpertWidthPadding
from megatron.core.transformer.moe.fused_a2a import reset_hybrid_ep_buffer
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.moe_utils import get_moe_expert_padded_width
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.initialize import _set_random_seed
from tests.unit_tests.test_utilities import Utils

HIDDEN, NUM_EXPERTS, TOPK, MULTIPLE = 2880, 8, 4, 128
PADDED = 2944


def _hybridep_available():
    return fused_a2a.HAVE_HYBRIDEP and fused_a2a.HAVE_TE_MOE_UNPERMUTE_RESIDUAL


def _sm100():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


def _bits(t):
    return t.view({torch.bfloat16: torch.int16, torch.float32: torch.int32}[t.dtype])


def _assert_bitwise(actual, expected, msg=""):
    assert actual.shape == expected.shape, (msg, actual.shape, expected.shape)
    mismatch = _bits(actual.contiguous()) != _bits(expected.contiguous())
    assert not mismatch.any(), f"{msg}: {int(mismatch.sum())}/{mismatch.numel()} elements differ"


def _base_config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=HIDDEN,
        ffn_hidden_size=HIDDEN,
        moe_ffn_hidden_size=HIDDEN,
        num_attention_heads=64,
        num_moe_experts=NUM_EXPERTS,
        moe_router_topk=TOPK,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_router_dtype="fp32",
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_hybridep_routing_map_mode="indices",
        moe_expert_rank_capacity_factor=4.0,
        moe_grouped_gemm=True,
        moe_use_grouped_tensor=True,
        moe_hybridep_ep1_local_combine=True,
        gated_linear_unit=True,
        activation_func=quick_gelu,
        activation_func_clamp_value=7.0,
        glu_linear_offset=1.0,
        add_bias_linear=False,
        hidden_dropout=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
        init_method_std=0.008,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _recipe_kwargs(recipe):
    if recipe == "mxfp8":
        return dict(fp8="e4m3", fp8_recipe="mxfp8")
    if recipe == "nvfp4":
        return dict(fp4="e2m1", fp4_recipe="nvfp4")
    return {}


def _context(config):
    if config.fp4:
        return get_fp4_context(config)
    return get_fp8_context(config)


def _new_layer(config, seed=123):
    _set_random_seed(seed_=seed, data_parallel_random_init=False)
    mlp_spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=config.num_moe_experts, moe_grouped_gemm=True
    ).submodules.mlp
    layer = MoELayer(config, get_submodules(mlp_spec)).cuda()
    layer.set_layer_number(0)
    return layer


class _ZeroGrad(torch.autograd.Function):
    """Identity in the forward; the backward passes an all-zero gradient."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return torch.zeros_like(grad)


def _zero_routing_prob_grads(layer):
    """Make the gradient that reaches the routing probabilities of ``layer`` exactly zero.

    TE's fused grouped MLP (op fuser, MXFP8) accumulates the activation-scale gradient (dprob) with
    atomics, so even one unpadded layer does not reproduce its input and router gradients bitwise
    from run to run, and TE has no deterministic mode for it. With dprob replaced by zeros every
    compared tensor is deterministic: the output, the input and residual gradients and every
    expert weight gradient (the probabilities still scale the expert outputs in the forward)."""
    route = layer.route

    def route_zero_prob_grads(*args, **kwargs):
        probs, routing_map = route(*args, **kwargs)
        return _ZeroGrad.apply(probs), routing_map

    layer.route = route_zero_prob_grads
    return layer


def _logical(padding, tensor):
    """The logical [rows, cols] block of a padded expert weight (or gradient)."""
    return torch.cat(
        [tensor[dst : dst + n, : padding.cols] for dst, _, n in padding.segments], dim=0
    )


def _padding_values(padding, tensor):
    """All padding entries of a padded expert weight (or gradient), flattened."""
    parts = [tensor[:, padding.cols :].reshape(-1)]
    for start, end in padding.padding_row_ranges(tensor.shape[0]):
        parts.append(tensor[start:end, : padding.cols].reshape(-1))
    return torch.cat(parts)


def _expert_pairs(ref_layer, var_layer, attr="weight"):
    """(name, padding, ref tensor, padded tensor) for every expert weight (or its gradient)."""
    pairs = []
    for fc, padding in zip(("linear_fc1", "linear_fc2"), var_layer.experts._expert_width_padding):
        ref_linear = getattr(ref_layer.experts, fc)
        var_linear = getattr(var_layer.experts, fc)
        refs = _expert_tensors(ref_linear, "weight")
        vars_ = _expert_tensors(var_linear, "weight")
        for idx, (r, v) in enumerate(zip(refs, vars_)):
            if attr == "grad":
                r = _param_grad(ref_linear, idx)
                v = _param_grad(var_linear, idx)
            pairs.append((f"{fc}.{idx}", padding, r, v))
    return pairs


def _param_grad(linear, idx):
    param = getattr(linear, f"weight{idx}", None)
    if param is not None:
        return param.main_grad if getattr(param, "main_grad", None) is not None else param.grad
    grouped = linear.weight
    grad = grouped.main_grad if getattr(grouped, "main_grad", None) is not None else grouped.grad
    if hasattr(grad, "split_into_quantized_tensors"):
        return grad.split_into_quantized_tensors()[idx]
    return grad.reshape(linear.num_gemms, linear.out_features, linear.in_features)[idx]


@pytest.fixture
def model_parallel():
    Utils.initialize_model_parallel(1, 1)
    yield
    reset_hybrid_ep_buffer()
    Utils.destroy_model_parallel()


# ------------------------------------------------------------------------------------------------
def test_config_validation():
    ok = dict(moe_expert_width_pad_multiple=MULTIPLE)
    assert _base_config(**ok).moe_expert_width_pad_multiple == MULTIPLE
    assert _base_config().moe_expert_width_pad_multiple is None
    with pytest.raises(ValueError, match="moe_hybridep_ep1_local_combine"):
        _base_config(**ok, moe_hybridep_ep1_local_combine=False)
    with pytest.raises(ValueError, match="moe_expert_rank_capacity_factor"):
        _base_config(**ok, moe_expert_rank_capacity_factor=None)
    with pytest.raises(ValueError, match="quantized_dispatch"):
        _base_config(
            **ok,
            moe_hybridep_ep1_quantized_dispatch=True,
            use_transformer_engine_op_fuser=True,
            fp8="e4m3",
            fp8_recipe="mxfp8",
        )
    with pytest.raises(ValueError, match="positive"):
        _base_config(moe_expert_width_pad_multiple=0)
    cfg = _base_config(**ok)
    assert get_moe_expert_padded_width(2880, cfg) == PADDED
    assert get_moe_expert_padded_width(2944, cfg) == PADDED
    assert get_moe_expert_padded_width(2880, _base_config()) == 2880


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("interleave", [None, 32])
def test_padded_init_reproduces_unpadded_random_numbers(interleave):
    """init_method on the padded weight draws exactly the unpadded weight's random numbers."""
    F = H = HIDDEN
    init = lambda w: torch.nn.init.normal_(w, mean=0.0, std=0.008)  # noqa: E731
    segments = ((0, 0, 2 * F),) if interleave else ((0, 0, F), (PADDED, F, F))
    padding = _ExpertWidthPadding((2 * F, H), segments)
    for seed in (1, 2):
        torch.cuda.manual_seed(seed)
        ref = torch.empty(2 * F, H, dtype=torch.bfloat16, device="cuda")
        init(ref)
        after_ref = torch.rand(4, device="cuda")
        torch.cuda.manual_seed(seed)
        var = torch.full((2 * PADDED, PADDED), 7.0, dtype=torch.bfloat16, device="cuda")
        padding.init_method(init)(var)
        after_var = torch.rand(4, device="cuda")
        _assert_bitwise(_logical(padding, var), ref, "logical init")
        assert not _padding_values(padding, var).any()
        _assert_bitwise(after_var, after_ref, "RNG state after init")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gather_rows_padded_kernel():
    gen = torch.Generator(device="cuda").manual_seed(0)
    num_tokens, rows = 1000, 3000
    wide = torch.randn(num_tokens, PADDED, device="cuda", generator=gen).to(torch.bfloat16)
    src = wide[:, :HIDDEN]  # strided rows
    row_to_token = torch.randint(-1, num_tokens + 3, (rows,), device="cuda", generator=gen)
    row_to_token = row_to_token.to(torch.int32)
    out = hybridep_local_gather_rows(src, row_to_token, PADDED)
    ref = _gather_rows_padded_torch(src, row_to_token, PADDED)
    _assert_bitwise(out, ref, "gather")
    assert not out[:, HIDDEN:].any()
    invalid = (row_to_token < 0) | (row_to_token >= num_tokens)
    assert invalid.any() and not out[invalid].any()
    same = hybridep_local_gather_rows(src.contiguous(), row_to_token, HIDDEN)
    _assert_bitwise(same, ref[:, :HIDDEN], "gather without padding")


# ------------------------------------------------------------------------------------------------
PARITY_CASES = [
    # (recipe, op fuser, single grouped weight, fused residual add)
    ("bf16", False, False, True),
    ("mxfp8", True, False, True),
    ("mxfp8", True, True, True),
    ("mxfp8", True, False, False),
    ("mxfp8", False, False, True),
]


@pytest.mark.skipif(not _sm100(), reason="needs SM100+ (MXFP8)")
@pytest.mark.parametrize("recipe,op_fuser,single_weight,fused_residual", PARITY_CASES)
def test_padded_layer_bitwise_unpadded(
    model_parallel, recipe, op_fuser, single_weight, fused_residual
):
    """Padded vs unpadded MoE layer: initial weights, three training steps (fwd, bwd, AdamW on fp32
    masters) bitwise equal on the logical entries, the padding stays exactly zero."""
    if not _hybridep_available():
        pytest.skip("HybridEP / TE moe_unpermute(residual=) not available")
    overrides = dict(
        **_recipe_kwargs(recipe),
        use_transformer_engine_op_fuser=op_fuser,
        moe_mlp_glu_interleave_size=32 if op_fuser else None,
        moe_single_grouped_weight=single_weight,
        moe_hybridep_ep1_fused_residual_add=fused_residual,
    )
    ref_cfg = _base_config(**overrides)
    var_cfg = dataclasses.replace(ref_cfg, moe_expert_width_pad_multiple=MULTIPLE)
    ref_layer, var_layer = _new_layer(ref_cfg), _new_layer(var_cfg)
    assert var_layer.experts.expert_hidden_size == PADDED
    assert var_layer.experts.linear_fc1.in_features == PADDED
    assert var_layer.experts.linear_fc2.out_features == PADDED
    if op_fuser and recipe != "bf16":
        assert var_layer.experts._with_fused_impl and ref_layer.experts._with_fused_impl
        # (the fused grouped MLP's dprob is not deterministic: see _zero_routing_prob_grads)
        _zero_routing_prob_grads(ref_layer)
        _zero_routing_prob_grads(var_layer)
    for name, padding, r, v in _expert_pairs(ref_layer, var_layer):
        _assert_bitwise(_logical(padding, v), r, f"initial {name}")
        assert not _padding_values(padding, v).any(), name
    for (n_r, p_r), (n_v, p_v) in zip(
        ref_layer.router.named_parameters(), var_layer.router.named_parameters()
    ):
        _assert_bitwise(p_v, p_r, f"router {n_r}")

    gen = torch.Generator(device="cuda").manual_seed(42)
    padded_dispatches = []
    padded_fn = fused_a2a.HybridEPLocalPaddedDispatch.apply

    def counting(*args):
        padded_dispatches.append(1)
        return padded_fn(*args)

    def masters(layer):
        return {n: p.detach().float().clone() for n, p in layer.named_parameters()}

    ref_master = var_master = None
    opts = [None, None]
    if not single_weight:
        ref_master, var_master = masters(ref_layer), masters(var_layer)
        opts = [
            torch.optim.AdamW(list(m.values()), lr=1e-3, weight_decay=0.1, foreach=False)
            for m in (ref_master, var_master)
        ]
    fused_a2a.HybridEPLocalPaddedDispatch.apply = counting
    try:
        for step in range(3):
            x = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
            residual = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
            out_grad = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
            results = []
            for layer in (ref_layer, var_layer):
                inp = x.clone().requires_grad_(True)
                res = residual.clone().requires_grad_(True)
                with _context(layer.config):
                    if fused_residual:
                        out, _ = layer(inp, residual=res)
                    else:
                        out = res + layer(inp)[0]
                out.backward(out_grad)
                results.append((out.detach(), inp.grad, res.grad))
            for what, a, b in zip(("output", "input grad", "residual grad"), *results):
                _assert_bitwise(b, a, f"step {step} {what}")
            for name, padding, r, v in _expert_pairs(ref_layer, var_layer, attr="grad"):
                _assert_bitwise(_logical(padding, v), r, f"step {step} grad {name}")
                assert not _padding_values(padding, v).any(), f"step {step} padding grad {name}"
            if single_weight:
                # (grouped-tensor parameters: forward / backward only, same weights every step)
                for layer in (ref_layer, var_layer):
                    for p in layer.parameters():
                        p.grad = None
                continue
            # AdamW on fp32 masters (elementwise, as MCore's optimizers): same logical results,
            # the padding stays zero.
            for layer, master, opt in zip((ref_layer, var_layer), (ref_master, var_master), opts):
                for n, p in layer.named_parameters():
                    grad = p.main_grad if getattr(p, "main_grad", None) is not None else p.grad
                    master[n].grad = grad.detach().float().reshape(master[n].shape)
                opt.step()
                with torch.no_grad():
                    for n, p in layer.named_parameters():
                        p.copy_(master[n].to(p.dtype).reshape(p.shape))
                        p.grad = None
            for name, padding, r, v in _expert_pairs(ref_layer, var_layer):
                _assert_bitwise(_logical(padding, v), r, f"step {step} updated {name}")
                assert not _padding_values(padding, v).any(), f"step {step} padding {name}"
    finally:
        fused_a2a.HybridEPLocalPaddedDispatch.apply = padded_fn
    assert len(padded_dispatches) == 3, "the padded dispatch did not engage"


@pytest.mark.skipif(not _sm100(), reason="needs SM100+")
def test_grad_norm_of_padded_grads(model_parallel):
    """The padding adds exact zeros to the sum of squares, so the fp32 norm of the expert
    gradients (used by gradient clipping) matches the unpadded norm to fp32 rounding: only the
    reduction order of the longer tensors differs."""
    if not _hybridep_available():
        pytest.skip("HybridEP not available")
    ref_cfg = _base_config(
        **_recipe_kwargs("mxfp8"),
        use_transformer_engine_op_fuser=True,
        moe_mlp_glu_interleave_size=32,
        moe_hybridep_ep1_fused_residual_add=True,
    )
    var_cfg = dataclasses.replace(ref_cfg, moe_expert_width_pad_multiple=MULTIPLE)
    layers = [_new_layer(ref_cfg), _new_layer(var_cfg)]
    x = torch.randn(32, 8, HIDDEN, device="cuda").to(torch.bfloat16)
    for layer in layers:
        with _context(layer.config):
            out, _ = layer(x.clone().requires_grad_(True), residual=torch.zeros_like(x))
        out.float().square().sum().backward()
    norms = []
    try:
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.optimizers import multi_tensor_applier

        for layer in layers:
            grads = [p.grad.float() for p in layer.experts.parameters()]
            overflow = torch.zeros(1, dtype=torch.int, device="cuda")
            norm, _ = multi_tensor_applier(tex.multi_tensor_l2norm, overflow, [grads], False)
            norms.append(norm)
    except ImportError:
        norms = [
            torch.linalg.vector_norm(
                torch.stack([p.grad.float().norm() for p in layer.experts.parameters()])
            )
            for layer in layers
        ]
    torch.testing.assert_close(norms[1], norms[0], rtol=1e-6, atol=0)


# ------------------------------------------------------------------------------------------------
GRAPH_CASES = [("mxfp8", True), ("nvfp4", True), ("nvfp4", False)]


@pytest.mark.skipif(not _sm100(), reason="needs SM100+ (MXFP8 / NVFP4)")
@pytest.mark.parametrize("recipe,op_fuser", GRAPH_CASES)
def test_padded_layer_cuda_graph(model_parallel, recipe, op_fuser):
    """The padded layer (fwd + bwd) captures into a CUDA graph and replays. MXFP8: the replay is
    bitwise the eager result. NVFP4 (only runnable padded): finite outputs and zero padding
    gradients, eager and replayed."""
    if not _hybridep_available():
        pytest.skip("HybridEP not available")
    cfg = _base_config(
        **_recipe_kwargs(recipe),
        use_transformer_engine_op_fuser=op_fuser,
        moe_mlp_glu_interleave_size=32 if op_fuser else None,
        moe_hybridep_ep1_fused_residual_add=True,
        moe_expert_width_pad_multiple=MULTIPLE,
    )
    layer = _new_layer(cfg)
    if op_fuser:
        assert layer.experts._with_fused_impl
        if recipe == "mxfp8":
            # (bitwise eager vs replay: the fused grouped MLP's dprob is not deterministic)
            _zero_routing_prob_grads(layer)
    gen = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    res = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    g = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    static_x = x.clone().requires_grad_(True)
    static_res = res.clone().requires_grad_(True)

    def step():
        with _context(cfg):
            out, _ = layer(static_x, residual=static_res)
        out.backward(g)
        return out

    def snapshot(out):
        grads = {n: p.grad.clone() for n, p in layer.named_parameters()}
        return out.detach().clone(), static_x.grad.clone(), static_res.grad.clone(), grads

    def check_padding(grads):
        for fc, padding in zip(("linear_fc1", "linear_fc2"), layer.experts._expert_width_padding):
            linear = getattr(layer.experts, fc)
            for idx in range(linear.num_gemms):
                grad = grads[f"experts.{fc}.weight{idx}"]
                assert torch.isfinite(grad).all()
                assert not _padding_values(padding, grad).any(), f"{fc}.{idx}"

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            for p in layer.parameters():
                p.grad = None
            static_x.grad = static_res.grad = None
            eager = snapshot(step())
    torch.cuda.current_stream().wait_stream(side)
    for p in layer.parameters():
        p.grad = None
    static_x.grad = static_res.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()
    graph.replay()
    torch.cuda.synchronize()
    replay = snapshot(out)
    for t in (eager[0], replay[0], eager[1], replay[1]):
        assert torch.isfinite(t.float()).all()
    check_padding(eager[3])
    check_padding(replay[3])
    if recipe == "mxfp8":
        for what, a, b in zip(("output", "input grad", "residual grad"), eager[:3], replay[:3]):
            _assert_bitwise(b, a, f"replay {what}")
        for name, grad in eager[3].items():
            _assert_bitwise(replay[3][name], grad, f"replay grad {name}")
    del graph


@pytest.mark.skipif(not _sm100(), reason="needs SM100+ (NVFP4)")
@pytest.mark.parametrize("op_fuser", [True, False])
def test_nvfp4_needs_the_padding(model_parallel, op_fuser):
    """At width 2880 TE's graph-safe grouped NVFP4 RHT quantize rejects the expert input; padded
    to 2944 the same layer runs."""
    if not _hybridep_available():
        pytest.skip("HybridEP not available")
    base = dict(
        **_recipe_kwargs("nvfp4"),
        use_transformer_engine_op_fuser=op_fuser,
        moe_mlp_glu_interleave_size=32 if op_fuser else None,
        moe_hybridep_ep1_fused_residual_add=True,
    )
    x = torch.randn(32, 8, HIDDEN, device="cuda").to(torch.bfloat16)
    unpadded = _new_layer(_base_config(**base))
    with pytest.raises(RuntimeError, match="128"):
        with _context(unpadded.config):
            unpadded(x, residual=torch.zeros_like(x))
    torch.cuda.synchronize()
    padded = _new_layer(_base_config(**base, moe_expert_width_pad_multiple=MULTIPLE))
    inp = x.clone().requires_grad_(True)
    with _context(padded.config):
        out, _ = padded(inp, residual=torch.zeros_like(x))
    out.float().square().mean().backward()
    assert torch.isfinite(out.float()).all() and torch.isfinite(inp.grad.float()).all()
