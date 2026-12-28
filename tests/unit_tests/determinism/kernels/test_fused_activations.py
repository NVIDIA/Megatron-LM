# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the ``jit_fuser`` / ``torch.compile`` fused elementwise kernels.

Covers every compiled function under ``megatron/core/fusions/`` that is not a Triton or CUDA
kernel, plus the compiled activations and helpers scattered through ``megatron/core``
(``activations.py``, ``transformer/utils.py``, ``ops/norm/torch_norm.py``,
``transformer/attention.py``). Inductor picks reduction tilings per shape; the row
reductions in the weighted backward passes (``torch.sum(weights_grad, dim=-1)``) are the
only non-elementwise math, so shapes are sized to make those reductions wide.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import megatron.core.extensions.transformer_engine as te_ext
from megatron.core import activations, parallel_state
from megatron.core.fusions import fused_swiglu_triton
from megatron.core.fusions.fused_bias_dropout import (
    bias_dropout_add_fused_inference,
    bias_dropout_add_fused_train,
    get_bias_dropout_add,
)
from megatron.core.fusions.fused_bias_geglu import bias_geglu_impl, weighted_bias_quick_geglu_impl
from megatron.core.fusions.fused_bias_gelu import bias_gelu_impl
from megatron.core.fusions.fused_bias_swiglu import bias_swiglu_impl, weighted_bias_swiglu_impl
from megatron.core.fusions.fused_weighted_squared_relu import weighted_squared_relu_impl
from megatron.core.ops.loss.cross_entropy import vocab_parallel_cross_entropy
from megatron.core.ops.loss.fused_cross_entropy import fused_vocab_parallel_cross_entropy
from megatron.core.ops.norm.torch_norm import L2Norm, WrappedTorchNorm
from megatron.core.transformer.attention import Attention
from megatron.core.transformer.custom_layers.batch_invariant_kernels import set_batch_invariant_mode
from megatron.core.transformer.utils import erf_gelu, gelu_impl
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_module_replays_bit_exact,
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)
from tests.unit_tests.test_utilities import Utils

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.single_rank,
]

TOKENS = CONTENTION_TOKENS
FFN = 8192
# MoE expert width: short rows take the multi-row Triton SwiGLU kernels.
FFN_SHORT = 768
DTYPE = torch.bfloat16


def _act(shape, dtype=DTYPE, grad=True):
    return torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=grad)


def _weights(rows):
    return torch.rand(rows, 1, device="cuda", dtype=torch.float32, requires_grad=True)


# --- gated / weighted MLP fusions ----------------------------------------------------------

GATED_CASES = {
    "bias_swiglu": lambda: (bias_swiglu_impl, (_act((TOKENS, 2 * FFN)), _act((2 * FFN,)))),
    "swiglu_no_bias": lambda: (bias_swiglu_impl, (_act((TOKENS, 2 * FFN)), None)),
    "clamped_swiglu": lambda: (
        lambda x, b: bias_swiglu_impl(x, b, clamp_value=7.0),
        (_act((TOKENS, 2 * FFN)), _act((2 * FFN,))),
    ),
    "situ_glu": lambda: (
        lambda x, b: bias_swiglu_impl(x, b, gate_clamp_scale=10.0, linear_clamp_scale=3.0),
        (_act((TOKENS, 2 * FFN)), None),
    ),
    "weighted_swiglu": lambda: (
        weighted_bias_swiglu_impl,
        (_act((TOKENS, 2 * FFN)), None, _weights(TOKENS)),
    ),
    "weighted_clamped_swiglu": lambda: (
        lambda x, b, w: weighted_bias_swiglu_impl(x, b, w, clamp_value=7.0),
        (_act((TOKENS, 2 * FFN)), None, _weights(TOKENS)),
    ),
    "weighted_situ_glu": lambda: (
        lambda x, b, w: weighted_bias_swiglu_impl(
            x, b, w, gate_clamp_scale=10.0, linear_clamp_scale=3.0
        ),
        (_act((TOKENS, 2 * FFN)), None, _weights(TOKENS)),
    ),
    "swiglu_no_bias_short_rows": lambda: (bias_swiglu_impl, (_act((TOKENS, 2 * FFN_SHORT)), None)),
    "clamped_swiglu_short_rows": lambda: (
        lambda x: bias_swiglu_impl(x, None, clamp_value=7.0),
        (_act((TOKENS, 2 * FFN_SHORT)),),
    ),
    "weighted_swiglu_short_rows": lambda: (
        weighted_bias_swiglu_impl,
        (_act((TOKENS, 2 * FFN_SHORT)), None, _weights(TOKENS)),
    ),
    "weighted_clamped_swiglu_short_rows": lambda: (
        lambda x, b, w: weighted_bias_swiglu_impl(x, b, w, clamp_value=7.0),
        (_act((TOKENS, 2 * FFN_SHORT)), None, _weights(TOKENS)),
    ),
    "bias_geglu": lambda: (bias_geglu_impl, (_act((TOKENS, 2 * FFN)), _act((2 * FFN,)))),
    "geglu_no_bias": lambda: (bias_geglu_impl, (_act((TOKENS, 2 * FFN)), None)),
    "weighted_quick_geglu": lambda: (
        lambda x, b, w: weighted_bias_quick_geglu_impl(x, b, w, linear_offset=1.0),
        (_act((TOKENS, 2 * FFN)), None, _weights(TOKENS)),
    ),
    "weighted_clamped_quick_geglu": lambda: (
        lambda x, b, w: weighted_bias_quick_geglu_impl(x, b, w, clamp_value=10.0),
        (_act((TOKENS, 2 * FFN)), None, _weights(TOKENS)),
    ),
    # Bias is added before the clamps, so this exercises the add + clamp + kernel backward chain.
    "weighted_clamped_quick_geglu_bias": lambda: (
        lambda x, b, w: weighted_bias_quick_geglu_impl(x, b, w, clamp_value=10.0),
        (_act((TOKENS, 2 * FFN)), _act((2 * FFN,)), _weights(TOKENS)),
    ),
    "bias_gelu": lambda: (bias_gelu_impl, (_act((TOKENS, FFN)), _act((FFN,)))),
    "weighted_squared_relu": lambda: (
        weighted_squared_relu_impl,
        (_act((TOKENS, FFN)), _weights(TOKENS)),
    ),
    "weighted_clamped_squared_relu": lambda: (
        lambda x, w: weighted_squared_relu_impl(x, w, clamp_scale=10.0),
        (_act((TOKENS, FFN)), _weights(TOKENS)),
    ),
    # Unweighted clamped path (weights=None) used by the dense MLP; saves only x for backward.
    "clamped_squared_relu": lambda: (
        lambda x: weighted_squared_relu_impl(x, None, clamp_scale=10.0),
        (_act((TOKENS, FFN)),),
    ),
}


@pytest.mark.parametrize("case", sorted(GATED_CASES))
def test_mlp_activation_fusions_replay_bit_exactly(case):
    seeded()
    fn, inputs = GATED_CASES[case]()
    assert_replays_bit_exact(fn, inputs, replays=3, what=case)


@pytest.mark.parametrize(
    "case",
    ["bda", "bda_fp32_residual", "bias_gelu", "bias_swiglu", "bias_geglu", "weighted_quick_geglu"],
)
def test_fused_bias_fp32_main_grad_replays(case: str) -> None:
    """Replay the FP32 buffer itself, because the fused bias leaf gradient is zero."""
    seeded()
    x = _act((2048, 256), grad=False)
    bias = torch.nn.Parameter(_act((256,), grad=False))
    bias.grad_added_to_main_grad = False
    bda = get_bias_dropout_add(training=True, fused=True, gradient_accumulation_fusion=True)
    residual_dtype = torch.float32 if case == "bda_fp32_residual" else DTYPE
    residual = _act(x.shape, dtype=residual_dtype, grad=False)
    weights = _weights(x.shape[0]).detach()
    output_width = x.shape[-1] if case in {"bda", "bda_fp32_residual", "bias_gelu"} else 128
    dy = _act((x.shape[0], output_width), grad=False)

    def run() -> torch.Tensor:
        bias.grad = None
        bias.main_grad = torch.zeros_like(bias, dtype=torch.float32)
        if case.startswith("bda"):
            out = bda((x, bias), residual, 0.1)
        elif case == "weighted_quick_geglu":
            out = weighted_bias_quick_geglu_impl(
                x, bias, weights, gradient_accumulation_fusion=True
            )
        else:
            activation = {
                "bias_gelu": bias_gelu_impl,
                "bias_swiglu": bias_swiglu_impl,
                "bias_geglu": bias_geglu_impl,
            }[case]
            out = activation(x, bias, gradient_accumulation_fusion=True)
        out.backward(dy.to(out.dtype))
        assert bias.grad is not None and torch.count_nonzero(bias.grad) == 0
        assert torch.count_nonzero(bias.main_grad) > 0
        return bias.main_grad

    assert_replays_bit_exact(
        run,
        (),
        backward=False,
        contention=True,
        restore_rng=case.startswith("bda"),
        what=f"{case} FP32 main_grad",
    )


@pytest.mark.parametrize(
    "n_cols,multi_row",
    [(FFN_SHORT, True), (fused_swiglu_triton.MR_DISPATCH_MAX_COLS, True), (FFN, False)],
)
def test_triton_swiglu_dispatch_by_row_length(n_cols, multi_row):
    """The SwiGLU cases above cover both Triton kernel layouts; short rows use the multi-row ones."""
    fwd, bwd = fused_swiglu_triton._kernels(n_cols)
    if multi_row:
        assert (fwd, bwd) == (fused_swiglu_triton.swiglu_fwd_mr, fused_swiglu_triton.swiglu_bwd_mr)
    else:
        assert (fwd, bwd) == (fused_swiglu_triton.swiglu_fwd, fused_swiglu_triton.swiglu_bwd)


@pytest.mark.skipif(
    te_ext._te_mark_grouped_tensor is None,
    reason="Transformer Engine does not provide mark_grouped_tensor",
)
@pytest.mark.parametrize(
    "name,activation",
    [("swiglu", weighted_bias_swiglu_impl), ("quick_geglu", weighted_bias_quick_geglu_impl)],
)
@pytest.mark.parametrize(
    "bf16_override",
    [False, pytest.param(True, marks=pytest.mark.launch_on_gb200)],
    ids=["bf16", "bf16_override_under_mxfp8"],
)
def test_paged_stash_marked_activation_fusions_replay_bit_exactly(name, activation, bf16_override):
    """Marked activations retain bit-exact outputs and gradients under BF16 overrides."""
    if bf16_override:
        from transformer_engine.common.recipe import MXFP8BlockScaling

        available, reason = te_ext.FP8GlobalStateManager.is_mxfp8_available()
        if not available:
            pytest.skip(reason)

    seeded()
    x = _act((TOKENS, 2 * FFN))
    weights = _weights(TOKENS)

    def fn(x, weights):
        te_ext.mark_grouped_tensor(x)
        return activation(x, None, weights)

    reference = assert_replays_bit_exact(fn, (x, weights), replays=3, what=f"marked_{name}")
    if not bf16_override:
        return

    qparams = te_ext.TEQuantizationParams(
        training_recipe=te_ext.TEQuantizationRecipe(), evaluation_recipe=None
    )
    initial_fp8_enabled = te_ext.FP8GlobalStateManager.is_fp8_enabled()

    def with_bf16_override(x, weights):
        with te_ext.fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()):
            assert te_ext.FP8GlobalStateManager.is_fp8_enabled()
            with te_ext._get_fp8_autocast_for_quant_params(qparams, training=True):
                assert not te_ext.FP8GlobalStateManager.is_fp8_enabled()
                output = fn(x, weights)
            assert te_ext.FP8GlobalStateManager.is_fp8_enabled()
        assert te_ext.FP8GlobalStateManager.is_fp8_enabled() == initial_fp8_enabled
        return output

    overridden = assert_replays_bit_exact(
        with_bf16_override, (x, weights), replays=3, what=f"marked_{name}[BF16 override]"
    )
    for actual, expected in zip(overridden, reference):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert bytes_equal(actual[key], expected[key]), f"BF16 override changed {name}: {key}"


@pytest.mark.parametrize("weighted", [False, True])
def test_clamped_swiglu_boundaries_replay_bit_exactly(weighted):
    seeded()
    # Include both endpoints and their adjacent BF16 values in each clamp branch.
    bounds = torch.tensor(
        [-10.0625, -10.0, -9.9375, 9.9375, 10.0, 10.0625], device="cuda", dtype=DTYPE
    )
    x = torch.cat((bounds, bounds)).repeat(32, 1).requires_grad_(True)
    if weighted:
        fn = lambda x, w: weighted_bias_swiglu_impl(x, None, w, clamp_value=10.0)
        inputs = (x, _weights(32) + 1.0)
    else:
        fn = lambda x: bias_swiglu_impl(x, None, clamp_value=10.0)
        inputs = (x,)
    _, grads = assert_replays_bit_exact(fn, inputs, replays=3, what="clamped SwiGLU boundaries")

    # Replay alone would also accept a consistently wrong endpoint derivative.
    # Compare its zero mask with the installed PyTorch scalar-clamp contract.
    reference_x = x.detach().clone().requires_grad_(True)
    gate, linear = reference_x.float().chunk(2, dim=-1)
    reference = (F.silu(gate.clamp(max=10.0)) * linear.clamp(-10.0, 10.0)).to(DTYPE)
    if weighted:
        reference = (reference * inputs[1]).to(DTYPE)
    reference_grad = torch.autograd.grad(reference.sum(), reference_x)[0]
    assert torch.equal(grads["in[0]"] == 0, reference_grad == 0)


# --- plain compiled activations -----------------------------------------------------------

ACTIVATION_CASES = {
    "squared_relu": lambda x: activations.squared_relu(x),
    "quick_gelu": lambda x: activations.quick_gelu(x),
    "fast_gelu": lambda x: activations.fast_gelu(x),
    "tanh_soft_clamp": lambda x: activations.tanh_soft_clamp(x, 5.0),
    "situ": lambda x: activations.situ(x, 5.0),
    "situ_glu": lambda x: activations.situ_glu(x, 5.0, 3.0),
    "openai_gelu": gelu_impl,
    "erf_gelu": erf_gelu,
}


@pytest.mark.parametrize("case", sorted(ACTIVATION_CASES))
def test_compiled_activations_replay_bit_exactly(case):
    seeded()
    x = _act((TOKENS, FFN)) * 5.0
    x = x.detach().requires_grad_(True)
    assert_replays_bit_exact(ACTIVATION_CASES[case], (x,), replays=3, what=case)


@pytest.mark.parametrize("tokens", [5, 13])
def test_unfused_fast_gelu_replays_bit_exactly(tokens):
    """Variable-length projector activation preserves output and gradient bits on replay."""
    seeded()
    x = _act((tokens, 96))
    assert_replays_bit_exact(
        activations.unfused_fast_gelu, (x,), replays=3, what="unfused_fast_gelu"
    )


def test_attention_output_gate_replays_bit_exactly():
    """``Attention._apply_output_gate`` is a compiled method; ``self`` is unused."""
    seeded()
    x = _act((2048, 4, 4096))
    gate = _act((2048, 4, 4096))
    assert_replays_bit_exact(
        lambda x, gate: Attention._apply_output_gate(None, x, gate),
        (x, gate),
        replays=3,
        what="attention output gate",
    )


def test_l2norm_replays_bit_exactly():
    """QK L2 norm: compiled row reduction (``pow(2).mean(-1)``) over head_dim."""
    seeded()
    norm = L2Norm(hidden_size=128).cuda()
    x = _act((4096, 2, 32, 128))
    assert_replays_bit_exact(norm, (x,), replays=3, what="L2Norm")


@pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
def test_wrapped_torch_norm_gamma_replays(normalization):
    """Replay outputs and gamma gradients after the constructor marks RMSNorm weights."""
    seeded()
    config = SimpleNamespace(
        normalization=normalization,
        layernorm_zero_centered_gamma=False,
        persist_layer_norm=False,
        sequence_parallel=False,
        memory_efficient_layer_norm=False,
    )
    norm = WrappedTorchNorm(config=config, hidden_size=2048).cuda().to(dtype=DTYPE)
    assert getattr(norm.weight, "is_rmsnorm_weight", False) == (normalization == "RMSNorm")
    x = _act((4096, 2, 2048))
    assert_module_replays_bit_exact(
        norm, (x,), replays=3, contention=True, what=f"WrappedTorchNorm[{normalization}]"
    )


# --- bias + dropout + residual --------------------------------------------------------------


@pytest.mark.parametrize("residual_dtype", [torch.bfloat16, torch.float32])
def test_bias_dropout_add_fused_train_replays_under_restored_rng(residual_dtype):
    """Dropout consumes the CUDA RNG: identical mask, output and grads when the RNG is restored."""
    seeded()
    x = _act((2048, 4, 4096))
    bias = _act((4096,))
    residual = _act((2048, 4, 4096), dtype=residual_dtype, grad=False)

    def fn(x, bias, residual):
        return bias_dropout_add_fused_train((x, bias), residual, 0.1)

    assert_replays_bit_exact(
        fn, (x, bias, residual), replays=3, restore_rng=True, what="bias_dropout_add_fused_train"
    )


def test_bias_dropout_add_fused_inference_replays_bit_exactly():
    seeded()
    x = _act((2048, 4, 4096), grad=False)
    bias = _act((4096,), grad=False)
    residual = _act((2048, 4, 4096), grad=False)
    assert_replays_bit_exact(
        lambda x, b, r: bias_dropout_add_fused_inference((x, b), r, 0.1),
        (x, bias, residual),
        replays=3,
        backward=False,
        what="bias_dropout_add_fused_inference",
    )


# --- fused vocab-parallel cross entropy ------------------------------------------------------


class TestFusedCrossEntropy:
    """``--cross-entropy-loss-fusion`` is rejected by ``--deterministic-mode``; this records
    whether the compiled kernel itself replays bit-exactly (op catalog: non-deterministic)."""

    def setup_method(self, method):
        Utils.initialize_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
    @pytest.mark.xfail(
        strict=False,
        reason="op-catalog lists the fused cross entropy as non-deterministic; recorded, not gated",
    )
    def test_fused_vocab_parallel_cross_entropy_replays(self, dtype):
        """Both logits dtypes: fp32 logits skip the internal upcast, and the backward must
        hand back a gradient in the logits dtype rather than a hardcoded one."""
        seeded()
        tp_group = parallel_state.get_tensor_model_parallel_group()
        logits = _act((TOKENS, 32768), dtype=dtype)
        target = torch.randint(0, 32768 * tp_group.size(), (TOKENS,), device="cuda")
        _, grads = assert_replays_bit_exact(
            lambda l, t: fused_vocab_parallel_cross_entropy(l, t, tp_group),
            (logits, target),
            replays=4,
            what="fused_vocab_parallel_cross_entropy",
        )
        assert grads["in[0]"].dtype == dtype

    def test_fused_vocab_parallel_cross_entropy_batch_invariant_replays(self):
        """Batch-invariant mode: fixed-order vocab-shard sum and the ordered TP fold."""
        seeded()
        tp_group = parallel_state.get_tensor_model_parallel_group()
        logits = _act((TOKENS, 32768), dtype=torch.float32)
        target = torch.randint(0, 32768 * tp_group.size(), (TOKENS,), device="cuda")
        with set_batch_invariant_mode(True):
            assert_replays_bit_exact(
                lambda l, t: fused_vocab_parallel_cross_entropy(l, t, tp_group),
                (logits, target),
                replays=3,
                what="fused_vocab_parallel_cross_entropy (batch-invariant)",
            )

    @staticmethod
    def _peak_bytes(fn, logits, target):
        """Peak allocation of one forward + backward beyond what is live before it."""
        fn(logits, target).sum().backward()  # warm up compilation outside the measurement
        logits.grad = None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        live = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn(logits, target).sum().backward()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - live

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
    def test_fused_vocab_parallel_cross_entropy_needs_no_logits_sized_temporary(self, dtype):
        """The compiled pieces are split so that Inductor keeps the exp / gradient scaling in
        place: the fused path must not need more transient memory than the unfused one. With
        the reductions and the target scatter inside the compiled graphs Inductor copied the
        mutated [s, b, v] tensor into a fresh buffer, one extra logits-sized allocation."""
        seeded()
        tp_group = parallel_state.get_tensor_model_parallel_group()
        logits = _act((TOKENS, 32768), dtype=dtype)
        target = torch.randint(0, 32768 * tp_group.size(), (TOKENS,), device="cuda")
        logits_bytes = logits.numel() * logits.element_size()
        fused = self._peak_bytes(
            lambda l, t: fused_vocab_parallel_cross_entropy(l, t, tp_group), logits, target
        )
        unfused = self._peak_bytes(
            lambda l, t: vocab_parallel_cross_entropy(l, t, 0.0, tp_group), logits, target
        )
        assert fused <= unfused + logits_bytes // 8, (
            f"fused cross entropy peaked at {fused / logits_bytes:.2f}x the logits size, unfused "
            f"at {unfused / logits_bytes:.2f}x: a logits-sized temporary is back"
        )


# --- DeepSeek-V4 hybrid attention: compiled query RMS norm -----------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("layout", ["contiguous", "transposed"])
def test_dsv4_q_rms_norm_replays(dtype, layout):
    """``_q_rms_norm`` (weightless RMS norm, ``torch.compile``) on a [s, b, heads, dim] query.

    Inductor reduces ``q.square().mean(-1)`` per row; the transposed layout exercises the
    strided-input specialisation the compiler guards on separately.
    """
    try:
        from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
            _q_rms_norm,
        )
    except ImportError as e:  # pragma: no cover - depends on optional dependencies
        pytest.skip(f"DeepSeek-V4 hybrid attention unavailable: {e}")

    seeded()
    seq, batch, heads, dim = 1024, 4, 32, 128
    if layout == "contiguous":
        q = _act((seq, batch, heads, dim), dtype=dtype)
    else:
        q = _act((batch, seq, heads, dim), dtype=dtype).transpose(0, 1)
    assert_replays_bit_exact(
        lambda q: _q_rms_norm(q, 1e-6), (q,), replays=3, contention=True, what="_q_rms_norm"
    )


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("layout", ["contiguous", "transposed"])
@pytest.mark.parametrize("dim", [128, 576])
def test_dsv4_q_rms_norm_grad_mode_parity(dtype, layout, dim):
    """Deterministic query norm preserves forward bytes when AOTAutograd saves intermediates."""
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        _q_rms_norm_deterministic,
    )

    seeded()
    torch.compiler.reset()
    try:
        q = (
            _act((16, 2, 4, dim), dtype=dtype)
            if layout == "contiguous"
            else _act((2, 16, 4, dim), dtype=dtype).transpose(0, 1)
        )
        grad = torch.randn_like(q)
        outputs, gradients = [], []
        for grad_enabled in (False, True, False, True):
            with torch.set_grad_enabled(grad_enabled):
                output = _q_rms_norm_deterministic(q, 1e-5)
            outputs.append(output.detach().clone())
            if grad_enabled:
                (dq,) = torch.autograd.grad(output, q, grad)
                gradients.append(dq)
        assert all(torch.isfinite(output).all() for output in outputs)
        assert all(torch.isfinite(dq).all() for dq in gradients)
        for output in outputs[1:]:
            assert torch.equal(
                outputs[0].contiguous().view(torch.uint8), output.contiguous().view(torch.uint8)
            ), "grad mode changed deterministic query norm bytes"
        assert torch.equal(
            gradients[0].contiguous().view(torch.uint8), gradients[1].contiguous().view(torch.uint8)
        ), "deterministic query norm gradients changed across replays"
    finally:
        torch.compiler.reset()


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("grad_enabled", [False, True])
def test_dsv4_q_rms_norm_fp32_uses_eager_operators(monkeypatch, grad_enabled):
    """FP32 must not re-enter the compiler path that differs across grad modes on H100."""
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4,
    )

    def unexpected_compilation(*args, **kwargs):
        raise AssertionError("Deterministic FP32 query norm must not use the compiled path")

    monkeypatch.setattr(dsv4, "_q_rms_norm_deterministic_compiled", unexpected_compilation)
    q = _act((2, 3, 128), dtype=torch.float32)
    with torch.set_grad_enabled(grad_enabled):
        actual = dsv4._q_rms_norm_deterministic(q, 1e-5)
        expected = dsv4._q_rms_norm_impl(q, 1e-5)
    assert torch.equal(actual, expected)
    assert actual.requires_grad == grad_enabled
