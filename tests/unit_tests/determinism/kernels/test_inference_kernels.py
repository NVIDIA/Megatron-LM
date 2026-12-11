# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the single-GPU inference Triton kernels.

Inference kernels do not feed the training loss, but RL rollouts and batch-invariant
inference depend on them replaying bit-exactly. Covered here: KV-cache tensor ops and the
fused KV append, the inference MoE activations and MXFP8 quantisation, the inference MoE
permute/unpermute (batch-invariant path bit-exact; the atomic default path is the negative
control), the FlashInfer per-token NVFP4 quantizer and MoE, the vLLM-derived fused MoE GEMM
and top-k sum, the batch-invariant GEMM / log-softmax / mean kernels, the CUDA-graph
routing-map padding mask, and the zeroing of padding-token rows. Multi-rank NVLS
symmetric-memory collectives are exempted in the manifest (they need NVLink peers).
"""

import inspect
from types import SimpleNamespace

import pytest
import torch

from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    count_differing_replays,
    seeded,
)

try:
    import triton  # noqa: F401

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

pytestmark = [
    pytest.mark.skipif(
        not (torch.cuda.is_available() and HAVE_TRITON), reason="needs a GPU and Triton"
    ),
    pytest.mark.single_rank,
]


def _dev_scalar(value, dtype=torch.int32):
    return torch.tensor([value], dtype=dtype, device="cuda")


@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
def test_expert_weight_build_protects_source_storage(precision, monkeypatch):
    """Record source allocations before the builder can rebind their storage."""
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
    from megatron.core.inference.utils import InferenceMode
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    weight = torch.ones(32, 32, device="cuda", dtype=torch.bfloat16)
    if precision == "mxfp8":
        weight = MXFP8Tensor.from_bf16(weight, backend="triton")
    sources = (weight.data, weight.scale) if precision == "mxfp8" else (weight,)
    recorded = []
    record_stream = torch.Tensor.record_stream

    def record(tensor, stream):
        recorded.append((tensor.data_ptr(), stream))
        record_stream(tensor, stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", record)
    side = torch.cuda.Stream()

    def build():
        assert recorded == [(tensor.data_ptr(), side) for tensor in sources]

    experts = SimpleNamespace(
        _concatenated_weights_built=False,
        _EXPERT_WEIGHT_GROUPS=(("linear_fc1", "_fc1_weight"),),
        num_local_experts=1,
        linear_fc1=SimpleNamespace(weight0=weight),
        _unwrap_mxfp8_weight=InferenceGroupedMLP._unwrap_mxfp8_weight,
        _build_flashinfer_clamp_limit=lambda device: None,
        _build_concatenated_mxfp8_weights=build,
        _build_concatenated_weights=build,
        _nvfp4_recipe=None,
    )
    monkeypatch.setattr(
        InferenceGroupedMLP, "_expert_weights_use_mxfp8", lambda _: precision == "mxfp8"
    )
    with pytest.raises(RuntimeError, match="requires InferenceMode"):
        InferenceGroupedMLP.build_inference_weights(experts)
    side.wait_stream(torch.cuda.current_stream())
    with InferenceMode.active(), torch.cuda.stream(side):
        InferenceGroupedMLP.build_inference_weights(experts)
        InferenceGroupedMLP.build_inference_weights(experts)
    torch.cuda.current_stream().wait_stream(side)
    assert len(recorded) == len(sources)


@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
@pytest.mark.parametrize("ep_rank", [0, 1])
def test_flashinfer_clamped_relu2_replays(precision, ep_rank):
    """Replay the MCore adapter, including graph capture and local-EP expert offsets.

    Top-k=1 avoids the fused finalize atomic top-k reduction: this test does not
    claim determinism for the default multi-expert atomic reduction.
    """
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("ClampedRelu2 requires SM10x")
    fi = pytest.importorskip("flashinfer.fused_moe")
    from flashinfer.fused_moe import ActivationType

    if not hasattr(ActivationType, "ClampedRelu2") or "clamped_relu2_limit" not in (
        inspect.signature(fi.cutlass_fused_moe).parameters
    ):
        pytest.skip("requires FlashInfer #5696")

    from megatron.core.inference.moe.flashinfer_mxfp8 import prepare_cutlass_mxfp8_weights
    from megatron.core.inference.moe.fused_moe import ActivationType as MCoreActivationType
    from megatron.core.inference.moe.fused_moe import mcore_fused_moe
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    seeded()
    rows, hidden, local_experts = 32, 512, 2
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    canonical_weights, execution_weights = [], []
    for _ in range(2):
        weights = torch.randn(local_experts, hidden, hidden, device="cuda") / hidden**0.5
        # Vary scales across experts and 32-element blocks so a scale-order bug
        # cannot hide behind the uniform scales of identity weights.
        block_scales = 2.0 ** torch.randint(
            -2, 2, (local_experts, hidden, hidden // 32), device="cuda"
        )
        weights = (weights * block_scales.repeat_interleave(32, dim=-1)).to(torch.bfloat16)
        if precision == "mxfp8":
            parts = [MXFP8Tensor.from_bf16(w, backend="triton") for w in weights]
            weights = MXFP8Tensor(
                data=torch.stack([w.data for w in parts]),
                scale=torch.stack([w.scale for w in parts]),
                backend="triton",
                dtype=torch.bfloat16,
            )
        canonical_weights.append(weights)
        execution_weights.append(
            prepare_cutlass_mxfp8_weights(weights) if precision == "mxfp8" else weights
        )
    clamp_scale = 0.5
    module = SimpleNamespace(
        _uses_mxfp8_weights=precision == "mxfp8",
        _nvfp4_weights=None,
        _fc1_weight=execution_weights[0],
        _fc2_weight=execution_weights[1],
        _flashinfer_activation_type=ActivationType.ClampedRelu2,
        _activation_clamp_scale=clamp_scale,
        _flashinfer_clamp_limit=torch.full((1,), clamp_scale, device="cuda", dtype=torch.float32),
        _nvls_dispatcher=False,
        ep_group=SimpleNamespace(size=lambda: 2, rank=lambda: ep_rank),
    )
    routing = (torch.arange(rows, device="cuda", dtype=torch.int32) % 4).view(rows, 1)
    probabilities = torch.ones(rows, 1, device="cuda", dtype=torch.float32)

    def run(x):
        return InferenceGroupedMLP._flashinfer_forward(module, x, routing, probabilities)[0]

    # Warm up compilation and allocations outside capture, on a side stream.
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            expected = run(x)
    torch.cuda.current_stream().wait_stream(warmup)
    assert torch.isfinite(expected).all()
    local_rows = (routing[:, 0] // local_experts) == ep_rank
    assert torch.count_nonzero(expected[local_rows]) > 0
    assert torch.count_nonzero(expected[~local_rows]) == 0
    reference = mcore_fused_moe(
        x,
        probabilities,
        *canonical_weights,
        activation_type=MCoreActivationType.SQUARED_RELU,
        num_local_experts=local_experts,
        local_expert_start=ep_rank * local_experts,
        valid_tokens=_dev_scalar(rows),
        routing_map=routing,
        activation_clamp_scale=clamp_scale,
    )
    # MCore materializes BF16 FC1 output; CUTLASS applies the activation to FP32
    # accumulators. MXFP8 additionally rounds/requantizes the activated values.
    # Check aggregate relative error as well as elementwise error near zero.
    rtol, atol, relative_l2 = (0.1, 0.03, 0.06) if precision == "mxfp8" else (0.02, 0.01, 0.02)
    difference = expected.float() - reference.float()
    error_l2 = torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(reference.float())
    # CUTLASS returns BF16; MCore's unpermute returns FP32. Compare values in
    # FP32 without rounding the reference down or relaxing numerical tolerances.
    assert expected.dtype == torch.bfloat16
    torch.testing.assert_close(expected.float(), reference.float(), rtol=rtol, atol=atol)
    assert error_l2 <= relative_l2
    assert_replays_bit_exact(run, (x,), backward=False, what=f"clamped_relu2_{precision}")

    # Exercise the shortcut stream fork/join inside the existing graph replay test.
    side = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            captured = run(x)
        main.wait_stream(side)

    def replay():
        graph.replay()
        return captured

    assert_replays_bit_exact(replay, (), backward=False, what=f"clamped_relu2_graph_{precision}")
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


# --- KV-cache tensor ops ---------------------------------------------------------------------


def test_tensor_ops_replay():
    from megatron.core.inference.contexts.attention_context.triton import tensor_ops

    seeded()
    src = torch.randn(4096, 8192, device="cuda", dtype=torch.bfloat16)
    pos = _dev_scalar(1533)

    def get_slice(src):
        out = torch.zeros_like(src)
        tensor_ops.tensor_get_slice_after(src, out, pos)
        return out

    assert_replays_bit_exact(get_slice, (src,), backward=False, what="tensor_get_slice_after")

    a = torch.randn(4096, 8192, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 8192, device="cuda", dtype=torch.bfloat16)

    def merge(a, b):
        out = torch.zeros_like(a)
        tensor_ops.tensor_merge(a, b, pos, output_tensor=out)
        return out

    assert_replays_bit_exact(merge, (a, b), backward=False, what="tensor_merge")

    states = torch.randn(512, 8, 64, 128, device="cuda")
    idx = torch.randperm(512, device="cuda").to(torch.int64)
    idx[torch.rand(512, device="cuda") < 0.25] = -1
    new_states = torch.randn(512, 8, 64, 128, device="cuda")

    def masked_update(states, new_states):
        tensor_ops.tensor_masked_update(states, idx, new_states)
        return states

    assert_replays_bit_exact(
        masked_update, (states, new_states), backward=False, what="tensor_masked_update"
    )


def test_fused_kv_append_replays():
    from megatron.core.inference.contexts.fused_kv_append_kernel import (
        triton_append_key_value_cache,
    )

    seeded()
    n_tokens, heads, dim, block, blocks, layers = 8192, 8, 128, 64, 2048, 2
    key = torch.randn(n_tokens, 1, heads, dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn(n_tokens, 1, heads, dim, device="cuda", dtype=torch.bfloat16)
    slots = torch.randperm(blocks * block, device="cuda")[:n_tokens]
    token_to_block = (slots // block).to(torch.int32)
    token_to_pos = (slots % block).to(torch.int32)
    dummy_block = blocks - 1
    token_to_block[torch.rand(n_tokens, device="cuda") < 0.1] = dummy_block
    memory = torch.zeros(
        2, layers + 1, blocks, block, heads, dim, device="cuda", dtype=torch.bfloat16
    )

    def fn(key, value, memory):
        triton_append_key_value_cache(
            1, key, value, memory, n_tokens, token_to_block, token_to_pos, dummy_block
        )
        return memory

    assert_replays_bit_exact(
        fn, (key, value, memory), backward=False, what="triton_append_key_value_cache"
    )


# --- inference MoE activations / quantisation ------------------------------------------------


def _padded_layout(rows, ffn, n_used):
    perm = torch.arange(rows, device="cuda", dtype=torch.int32)
    perm[torch.rand(rows, device="cuda") < 0.1] = -1
    return perm, _dev_scalar(n_used)


def _all_glu_options():
    """Every SwiGLU option at once (config validation keeps clamp and offset apart)."""
    from megatron.core.inference.moe.activations import GLUOptions

    return GLUOptions(clamp_value=0.5, linear_offset=1.0, interleave_size=64)


def test_inference_moe_activations_replay():
    from megatron.core.inference.moe import activations

    seeded()
    rows, ffn, n_used = 8192, 2688, 6000
    perm, n_used_t = _padded_layout(rows, ffn, n_used)
    x2 = torch.randn(rows, 2 * ffn, device="cuda", dtype=torch.bfloat16)
    x1 = torch.randn(rows, ffn, device="cuda", dtype=torch.bfloat16) * 5

    def live(out):
        # Rows beyond n_used / padding rows are left uninitialised by design.
        return out[:n_used][perm[:n_used] >= 0]

    assert_replays_bit_exact(
        lambda x: live(activations.padded_squared_relu(x, perm, n_used_t, clamp_scale=10.0)),
        (x1,),
        backward=False,
        what="padded_squared_relu",
    )
    assert_replays_bit_exact(
        lambda x: live(activations.padded_swiglu(x, perm, n_used_t)),
        (x2,),
        backward=False,
        what="padded_swiglu",
    )
    assert_replays_bit_exact(
        lambda x: activations.bounded_silu_mul(x, n_used_t)[:n_used],
        (x2,),
        backward=False,
        what="bounded_silu_mul",
    )
    glu = _all_glu_options()
    assert_replays_bit_exact(
        lambda x: live(activations.padded_swiglu(x, perm, n_used_t, glu_options=glu)),
        (x2,),
        backward=False,
        what="padded_swiglu (GLU options)",
    )
    assert_replays_bit_exact(
        lambda x: activations.bounded_silu_mul(x, n_used_t, glu_options=glu)[:n_used],
        (x2,),
        backward=False,
        what="bounded_silu_mul (GLU options)",
    )
    # Every row live, without a device row count (the fused shared expert under inference).
    assert_replays_bit_exact(
        lambda x: activations.bounded_silu_mul(x, None, glu_options=glu),
        (x2,),
        backward=False,
        what="bounded_silu_mul (GLU options, every row live)",
    )
    # Gated squared ReLU: the same kernels with relu(gate)^2 in place of SiLU.
    assert_replays_bit_exact(
        lambda x: live(
            activations.padded_swiglu(x, perm, n_used_t, glu_options=glu, squared_relu_gate=True)
        ),
        (x2,),
        backward=False,
        what="padded_swiglu (squared-ReLU gate)",
    )
    assert_replays_bit_exact(
        lambda x: activations.bounded_silu_mul(x, n_used_t, squared_relu_gate=True)[:n_used],
        (x2,),
        backward=False,
        what="bounded_silu_mul (squared-ReLU gate)",
    )
    if hasattr(torch, "float8_e8m0fnu"):

        def quant(x):
            q = activations.squared_relu_and_quantize_mxfp8(x, perm, n_used_t)
            return live(q.data.view(torch.uint8)), q.scale.view(torch.uint8)

        assert_replays_bit_exact(
            quant, (x1,), backward=False, what="squared_relu_and_quantize_mxfp8"
        )


def test_batch_invariant_swiglu_matches_training():
    """Exercise rounding boundaries that sigmoid-based SiLU evaluates differently."""
    from megatron.core.fusions.fused_bias_swiglu import weighted_swiglu
    from megatron.core.inference.moe.batch_invariant import swiglu_with_probs

    gate = torch.tensor(
        [0.032470703125, -1.078125, -5.0625, -12.0625], device="cuda", dtype=torch.bfloat16
    )
    up = torch.tensor(
        [-0.0186767578125, 0.150390625, -3.875, 39.5], device="cuda", dtype=torch.bfloat16
    )
    probs = torch.tensor(
        [0.688609778881073, 0.0012366651790216565, 0.2819514572620392, 0.7739971280097961],
        device="cuda",
    )
    x = torch.cat((gate[:, None].expand(-1, 768), up[:, None].expand(-1, 768)), dim=-1)
    perm = torch.arange(4, device="cuda", dtype=torch.int32)
    used = _dev_scalar(4)
    expected = weighted_swiglu(x, probs[:, None])
    actual = swiglu_with_probs(x, perm, used, probs, zero_padding=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_batch_invariant_clamped_swiglu_matches_training():
    """activation_func_clamp_value keeps both batch-invariant SwiGLU kernels bit-identical to
    training's fused clamped weighted-swiglu, which clamps the FP32 inputs first."""
    from megatron.core.fusions.fused_bias_swiglu import clamped_weighted_swiglu
    from megatron.core.inference.moe.activations import GLUOptions
    from megatron.core.inference.moe.batch_invariant import (
        swiglu_with_probs,
        weighted_silu_mul_bounded,
    )

    seeded()
    rows, ffn, clamp_value = 512, 768, 0.5
    # Wide enough that the clamp bites on both halves and on both signs of the linear half.
    x = (torch.randn(rows, 2 * ffn, device="cuda") * 2).to(torch.bfloat16)
    probs = torch.rand(rows, device="cuda")
    perm = torch.arange(rows, device="cuda", dtype=torch.int32)
    glu = GLUOptions(clamp_value=clamp_value)

    expected = clamped_weighted_swiglu(x, probs[:, None], clamp_value)
    actual = swiglu_with_probs(x, perm, _dev_scalar(rows), probs, glu_options=glu)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual = weighted_silu_mul_bounded(x, probs, _dev_scalar(rows * ffn), glu_options=glu)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("weighted", [True, False], ids=["weighted", "unweighted"])
@pytest.mark.parametrize("options", [False, True], ids=["plain", "glu_options"])
def test_batch_invariant_gated_squared_relu_matches_training(options, weighted):
    """Both batch-invariant GLU kernels gate with relu(gate)^2 bit-identically to training's
    only path for it, the unfused GLU of TEGroupedMLP: BF16 torch ops on the de-interleaved
    FC1 output, then the FP32 probability (1 with moe_apply_probs_on_input)."""
    from megatron.core.activations import squared_relu
    from megatron.core.inference.moe.activations import GLUOptions
    from megatron.core.inference.moe.batch_invariant import (
        swiglu_with_probs,
        weighted_silu_mul_bounded,
    )

    seeded()
    rows, ffn = 512, 768
    x = torch.randn(rows, 2 * ffn, device="cuda", dtype=torch.bfloat16)
    probs = torch.rand(rows, device="cuda") if weighted else torch.ones(rows, device="cuda")
    perm = torch.arange(rows, device="cuda", dtype=torch.int32)
    # Neither is a BF16 number, so the clamp bound and linear + offset round.
    glu = GLUOptions(clamp_value=0.3, linear_offset=0.7, interleave_size=64)
    glu = glu if options else GLUOptions()

    # The GLU of TEGroupedMLP._unfused_forward, on BF16 tensors.
    fc1 = x
    if glu.interleave_size is not None:
        fc1 = fc1.reshape(rows, -1, 2, glu.interleave_size).transpose(1, 2).reshape(x.shape)
    gate, linear = torch.chunk(fc1, 2, dim=-1)
    if glu.clamp_value is not None:
        gate = gate.clamp(min=None, max=glu.clamp_value)
        linear = linear.clamp(min=-glu.clamp_value, max=glu.clamp_value)
    expected = squared_relu(gate) * (linear + glu.linear_offset)
    expected = (expected * probs[:, None]).to(torch.bfloat16)

    actual = swiglu_with_probs(
        x, perm, _dev_scalar(rows), probs, glu_options=glu, squared_relu_gate=True
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual = weighted_silu_mul_bounded(
        x,
        probs if weighted else None,
        _dev_scalar(rows * ffn),
        glu_options=glu,
        squared_relu_gate=True,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("clamp_scale", [None, 8.0], ids=["unclamped", "clamped"])
def test_batch_invariant_squared_relu_matches_training(clamp_scale):
    """Exercise the FP32 intermediates the training squared-ReLU fusion rounds only once."""
    from megatron.core.fusions.fused_weighted_squared_relu import weighted_squared_relu_impl
    from megatron.core.inference.moe.batch_invariant import squared_relu_with_probs

    seeded()
    rows, ffn = 512, 768
    # Centred on zero so both sides of the ReLU are exercised.
    x = torch.randn(rows, ffn, device="cuda", dtype=torch.bfloat16)
    # FP32 probabilities, as moe_router_dtype=fp32 delivers them.
    probs = torch.rand(rows, device="cuda")
    perm = torch.arange(rows, device="cuda", dtype=torch.int32)
    used = _dev_scalar(rows)

    expected = weighted_squared_relu_impl(x.clone(), probs[:, None], clamp_scale)
    actual = squared_relu_with_probs(x.clone(), perm, used, probs, clamp_scale)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_batch_invariant_inference_activations_replay():
    from megatron.core.inference.moe import batch_invariant

    seeded()
    rows, ffn, n_used = 16384, 5120, 12000
    perm, n_used_t = _padded_layout(rows, ffn, n_used)
    probs = torch.rand(rows, device="cuda")
    x2 = torch.randn(rows, 2 * ffn, device="cuda", dtype=torch.bfloat16)
    x1 = torch.randn(rows, ffn, device="cuda", dtype=torch.bfloat16) * 5

    def live(out):
        return out[:n_used][perm[:n_used] >= 0]

    assert_replays_bit_exact(
        lambda x: live(batch_invariant.swiglu_with_probs(x, perm, n_used_t, probs)),
        (x2,),
        backward=False,
        what="swiglu_with_probs",
    )
    assert_replays_bit_exact(
        lambda x: live(
            batch_invariant.squared_relu_with_probs(x, perm, n_used_t, probs, clamp_scale=10.0)
        ),
        (x1,),
        backward=False,
        what="squared_relu_with_probs",
    )
    bound_elems = _dev_scalar(n_used * ffn)
    assert_replays_bit_exact(
        lambda x: batch_invariant.weighted_silu_mul_bounded(x, probs, bound_elems)[:n_used],
        (x2,),
        backward=False,
        what="weighted_silu_mul_bounded",
    )
    assert_replays_bit_exact(
        lambda x: batch_invariant.weighted_silu_mul_bounded(x, probs, bound_elems, xblock=2048)[
            :n_used
        ],
        (x2,),
        backward=False,
        what="weighted_silu_mul_bounded (larger block)",
    )
    glu = _all_glu_options()
    assert_replays_bit_exact(
        lambda x: live(
            batch_invariant.swiglu_with_probs(x, perm, n_used_t, probs, glu_options=glu)
        ),
        (x2,),
        backward=False,
        what="swiglu_with_probs (GLU options)",
    )
    # Unweighted variants: moe_apply_probs_on_input applied the probabilities to the input.
    assert_replays_bit_exact(
        lambda x: batch_invariant.weighted_silu_mul_bounded(x, None, bound_elems, glu_options=glu)[
            :n_used
        ],
        (x2,),
        backward=False,
        what="weighted_silu_mul_bounded (GLU options, no weights)",
    )
    assert_replays_bit_exact(
        lambda x: live(batch_invariant.squared_relu_with_probs(x, perm, n_used_t, None)),
        (x1,),
        backward=False,
        what="squared_relu_with_probs (no probabilities)",
    )
    # Gated squared ReLU: the same kernels with relu(gate)^2 in place of SiLU.
    assert_replays_bit_exact(
        lambda x: live(
            batch_invariant.swiglu_with_probs(
                x, perm, n_used_t, probs, glu_options=glu, squared_relu_gate=True
            )
        ),
        (x2,),
        backward=False,
        what="swiglu_with_probs (squared-ReLU gate)",
    )
    assert_replays_bit_exact(
        lambda x: batch_invariant.weighted_silu_mul_bounded(
            x, probs, bound_elems, squared_relu_gate=True
        )[:n_used],
        (x2,),
        backward=False,
        what="weighted_silu_mul_bounded (squared-ReLU gate)",
    )


@pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason="needs torch float8 e8m0 dtype")
def test_batch_invariant_squared_relu_quantize_replays():
    """The fused BI activation + MXFP8 quantize replays and equals the two-kernel path."""
    from megatron.core.inference.moe import batch_invariant
    from megatron.core.inference.moe.fused_moe import _quantize_mxfp8_used_rows

    seeded()
    rows, ffn, n_used = 16384, 1856, 12000
    perm, n_used_t = _padded_layout(rows, ffn, n_used)
    probs = torch.rand(rows, device="cuda")
    x = torch.randn(rows, ffn, device="cuda", dtype=torch.bfloat16) * 5

    def fn(x):
        out = batch_invariant.squared_relu_with_probs_quantize_mxfp8(x, perm, n_used_t, probs)
        return out.data[:n_used].view(torch.uint8), out.scale.view(torch.uint8)

    assert_replays_bit_exact(fn, (x,), backward=False, what="squared_relu_with_probs_quantize")
    data, scale = fn(x)
    ref = _quantize_mxfp8_used_rows(
        batch_invariant.squared_relu_with_probs(x, perm, n_used_t, probs, zero_padding=True),
        n_used_t,
    )
    assert torch.equal(data, ref.data[:n_used].view(torch.uint8))
    assert torch.equal(scale, ref.scale.view(torch.uint8))


@pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason="needs torch float8 e8m0 dtype")
@pytest.mark.parametrize("transpose", [False, True], ids=["contiguous", "transposed"])
def test_mxfp8_quantize_replays(transpose):
    from megatron.core.inference.quantization.mxfp8_quantize import mxfp8_quantize

    seeded()
    x = torch.randn(16384, 8192, device="cuda", dtype=torch.bfloat16)
    if transpose:
        x = x.t()

    def fn(x):
        data, scale = mxfp8_quantize(x)
        return data.view(torch.uint8), scale.view(torch.uint8)

    assert_replays_bit_exact(fn, (x,), backward=False, contention=True, what="mxfp8_quantize")


@pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason="needs torch float8 e8m0 dtype")
def test_mxfp8_quantize_rows_replays():
    """Live-row MXFP8 quantization replays and matches the whole-buffer kernel on live rows."""
    from megatron.core.inference.quantization.mxfp8_quantize import (
        mxfp8_quantize,
        mxfp8_quantize_rows,
    )

    seeded()
    rows, K, n_rows = 16384, 2688, 4992  # 39 full 128-row scale tiles
    x = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16)
    n_rows_t = _dev_scalar(n_rows)
    n_scale_bytes = n_rows // 128 * ((K // 32 + 3) // 4) * 512

    def fn(x):
        data, scale = mxfp8_quantize_rows(x, n_rows_t)
        return data[:n_rows].view(torch.uint8), scale.view(torch.uint8)[:n_scale_bytes]

    assert_replays_bit_exact(fn, (x,), backward=False, what="mxfp8_quantize_rows")
    data, scale = fn(x)
    ref_data, ref_scale = mxfp8_quantize(x)
    assert torch.equal(data, ref_data[:n_rows].view(torch.uint8))
    assert torch.equal(scale, ref_scale.view(torch.uint8)[:n_scale_bytes])


@pytest.mark.skipif(
    not hasattr(torch, "float8_e8m0fnu") or torch.cuda.get_device_capability()[0] < 10,
    reason="MXFP8 parameter storage needs Blackwell",
)
def test_mixed_precision_parameter_conversion_replays():
    """Converting MXFP8 storage replays exactly while BF16 parameters remain unchanged."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    from megatron.core.inference.quantization.utils import quantize_model_to_mxfp8

    seeded()
    attention = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    expert = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)

    def convert(attention, expert):
        root = torch.nn.Module()
        root.attention = torch.nn.Module()
        root.attention.weight = torch.nn.Parameter(attention.clone(), requires_grad=False)
        root.mlp = torch.nn.Module()
        root.mlp.experts = torch.nn.Module()
        root.mlp.experts.linear_fc1 = torch.nn.Module()
        root.mlp.experts.linear_fc1.weight = torch.nn.Parameter(
            quantizer(expert), requires_grad=False
        )
        quantize_model_to_mxfp8(root, backend="triton")
        selected = root.mlp.experts.linear_fc1.weight
        return (
            root.attention.weight,
            selected.data.view(torch.uint8),
            selected.scale.view(torch.uint8),
        )

    assert_replays_bit_exact(
        convert, (attention, expert), backward=False, what="selective MXFP8 parameter conversion"
    )


@pytest.mark.skipif(
    not hasattr(torch, "float8_e8m0fnu") or torch.cuda.get_device_capability()[0] < 10,
    reason="FlashInfer routed MXFP8 needs Blackwell",
)
def test_flashinfer_routed_mxfp8_writeback_replays():
    """Refit writes through to FlashInfer's routed MXFP8 layout bit-exactly."""
    from megatron.core.inference.moe.flashinfer_mxfp8 import (
        HAVE_FLASHINFER_ROUTED_MXFP8,
        attach_routed_mxfp8_writeback,
        prepare_routed_mxfp8_weights,
    )
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

    if not HAVE_FLASHINFER_ROUTED_MXFP8:
        pytest.skip("needs FlashInfer routed MXFP8")
    seeded()
    initial, update = (
        torch.randn(2, 96, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    )

    def refit(initial, update):
        experts = [MXFP8Tensor.from_bf16(w, backend="triton") for w in initial]
        routed = prepare_routed_mxfp8_weights(
            MXFP8Tensor(
                data=torch.stack([e.data for e in experts]),
                scale=torch.stack([e.scale for e in experts]),
                backend="triton",
            )
        )
        for i, (expert, value) in enumerate(zip(experts, update)):
            attach_routed_mxfp8_writeback(expert, routed, i)
            expert.copy_(value)
        return routed.data.view(torch.uint8), routed.scale

    assert_replays_bit_exact(
        refit, (initial, update), backward=False, contention=True, what="routed MXFP8 writeback"
    )


# --- inference MoE permute / unpermute --------------------------------------------------------


def _permute_case(num_tokens=8192, hidden=4096, topk=8, num_local=8):
    hidden_states = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    routing_map = torch.randint(0, 32, (num_tokens, topk), device="cuda")
    probs = torch.rand(num_tokens, topk, device="cuda")
    valid = _dev_scalar(num_tokens)
    return hidden_states, probs, routing_map, valid, num_local


_INT_VIEW = {
    torch.float64: torch.int64,
    torch.float32: torch.int32,
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
}


def _bit_pattern(t):
    """Unsigned bit pattern of every element of a float tensor, as int64."""
    bits = t.contiguous().view(_INT_VIEW[t.dtype]).to(torch.int64)
    return bits & ((1 << (8 * t.element_size())) - 1)


def _row_keys(tokens, prob_bits):
    """Canonical sorted keys ``token << 32 | bits(prob)`` for a set of permuted rows."""
    return ((tokens.to(torch.int64) << 32) | prob_bits).sort().values


def _expected_rows_per_expert(probs, routing_map, num_local, prob_dtype):
    """For each local expert: the multiset of (token, probability) rows it must receive."""
    prob_bits = _bit_pattern(probs.to(prob_dtype))
    expected = []
    for expert in range(num_local):
        tokens, slots = (routing_map == expert).nonzero(as_tuple=True)
        expected.append(_row_keys(tokens, prob_bits[tokens, slots]))
    return expected


def test_inference_permute_row_order_is_a_permutation_per_expert():
    """The permute kernel claims rows with ``tl.atomic_add``: row order inside an expert block
    is scheduling-dependent, but the per-expert multiset of (token, probability) rows, the
    expert offsets and the gathered hidden states must not change -- and must match what
    ``routing_map`` / ``probs`` prescribe, so a corrupted probability is caught even though
    the rows may legitimately be reordered."""
    from megatron.core.inference.moe.permute import permute_tokens

    seeded()
    hidden_states, probs, routing_map, valid, num_local = _permute_case()
    runs = []
    for _ in range(3):
        perm_h, perm_p, perm_map, offs = permute_tokens(
            hidden_states, probs, routing_map, 0, num_local, valid
        )
        # Rows beyond the last expert offset are never written (the consumers skip them).
        n_used = int(offs[-1].item())
        runs.append(
            (
                perm_h[:n_used].clone(),
                perm_p[:n_used].clone(),
                perm_map[:n_used].clone(),
                offs.clone(),
            )
        )

    expected_offs = torch.stack([(routing_map == e).sum() for e in range(num_local)]).cumsum(0)
    expected_rows = _expected_rows_per_expert(probs, routing_map, num_local, runs[0][1].dtype)
    for perm_h, perm_p, perm_map, offs in runs:
        assert torch.equal(offs.to(torch.int64), expected_offs.to(offs.device))
        start = 0
        for expert, end in enumerate(offs.tolist()):
            live = perm_map[start:end] >= 0  # padding rows (alignment > 1) carry no token
            actual = _row_keys(perm_map[start:end][live], _bit_pattern(perm_p[start:end][live]))
            assert torch.equal(
                actual, expected_rows[expert]
            ), f"expert {expert}: (token, probability) rows differ from routing_map/probs"
            start = end
        live = perm_map >= 0
        assert torch.equal(perm_h[live], hidden_states[perm_map[live].long()])


def test_batch_invariant_mxfp8_permute_replays():
    """Replay logical token/expert rows, independent of atomic physical row order."""
    from megatron.core.inference.moe.permute import permute_and_quantize_mxfp8

    seeded()
    num_tokens, hidden, topk, num_local = 4096, 1024, 4, 16
    hidden_states = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    probs = torch.rand(num_tokens, topk, device="cuda")
    tokens = torch.arange(num_tokens, device="cuda", dtype=torch.int32)[:, None]
    routes = torch.arange(topk, device="cuda", dtype=torch.int32)[None, :]
    routing_map = (tokens + routes) % num_local
    valid = _dev_scalar(num_tokens - 37)

    def scale_bytes(tensor, rows):
        scale_cols = tensor.data.shape[1] // 32
        n_col_blocks = (scale_cols + 3) // 4
        rows = rows[:, None]
        cols = torch.arange(scale_cols, device="cuda")[None, :]
        offsets = (
            (rows // 128 * n_col_blocks + cols // 4) * 512
            + rows % 32 * 16
            + (rows % 128) // 32 * 4
            + cols % 4
        )
        return tensor.scale.view(torch.uint8)[offsets]

    def logical_rows(hidden_states, probs):
        quantized, permuted_probs, permutation_map, offs, inverse_map = permute_and_quantize_mxfp8(
            hidden_states,
            probs,
            routing_map,
            0,
            num_local,
            valid,
            alignment=128,
            zero_padding=True,
            return_batch_invariant_inverse_map=True,
        )
        live_rows = inverse_map[inverse_map >= 0].long()
        n_used = int(offs[-1].item())
        padding = permutation_map[:n_used] < 0
        return (
            quantized.data[live_rows].view(torch.uint8),
            scale_bytes(quantized, live_rows),
            permuted_probs[live_rows],
            quantized.data[:n_used][padding].view(torch.uint8),
            scale_bytes(quantized, padding.nonzero().flatten()),
        )

    assert_replays_bit_exact(
        logical_rows,
        (hidden_states, probs),
        replays=4,
        backward=False,
        what="batch_invariant permute_and_quantize_mxfp8",
    )
    # Padding rows are zeroed by a kernel over the live rows, not a whole-buffer memset.
    _, _, _, padding_data, padding_scales = logical_rows(hidden_states, probs)
    assert not padding_data.any() and not padding_scales.any()


def _unpermute_case():
    from megatron.core.inference.moe import permute

    seeded()
    num_tokens, hidden, topk, num_local = 8192, 4096, 8, 8
    hidden_states, probs, routing_map, valid, _ = _permute_case(num_tokens, hidden, topk, num_local)
    perm_h, perm_p, perm_map, offs, inverse_map = permute.permute_tokens(
        hidden_states,
        probs,
        routing_map,
        0,
        num_local,
        valid,
        return_batch_invariant_inverse_map=True,
    )
    n_used = offs[-1:].to(torch.int32)
    expert_output = torch.randn_like(perm_h)
    return expert_output, perm_p, perm_map, inverse_map, n_used, valid, num_tokens


def test_inference_unpermute_batch_invariant_path_replays():
    from megatron.core.inference.moe import batch_invariant

    expert_output, _, _, inverse_map, _, valid, _ = _unpermute_case()

    def bi(expert_output):
        return batch_invariant.unpermute_tokens_in_expert_order(
            expert_output, inverse_map, valid, None
        )

    assert_replays_bit_exact(
        bi, (expert_output,), replays=4, backward=False, what="unpermute_tokens_in_expert_order"
    )


def test_inference_unpermute_batch_invariant_live_tokens_replay():
    """The fixed grid strides over only the live tokens; tokens past the count stay untouched."""
    from megatron.core.inference.moe import batch_invariant

    seeded()
    num_tokens, hidden, num_local, topk = 8192, 1024, 16, 4
    valid = 3000  # more live tokens than the 1024-program grid, so programs stride
    rows = valid * topk + 128 * num_local
    expert_output = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    inverse_map = torch.full((num_tokens, num_local), -1, device="cuda", dtype=torch.int32)
    positions = torch.randperm(rows, device="cuda")[: valid * topk].view(valid, topk).int()
    experts = torch.stack([torch.randperm(num_local, device="cuda")[:topk] for _ in range(valid)])
    inverse_map[torch.arange(valid, device="cuda")[:, None], experts] = positions
    valid_t = _dev_scalar(valid)

    def bi(expert_output):
        out = torch.full((num_tokens, hidden), 7.0, device="cuda", dtype=torch.float32)
        return batch_invariant.unpermute_tokens_in_expert_order(
            expert_output, inverse_map, valid_t, out
        )

    assert_replays_bit_exact(
        bi,
        (expert_output,),
        replays=4,
        backward=False,
        what="unpermute_tokens_in_expert_order (live tokens)",
    )
    assert torch.all(bi(expert_output)[valid:] == 7.0)


def test_inference_unpermute_batch_invariant_path_accumulates_in_fp64():
    """The combine must equal an fp64 sum rounded once to fp32, as training's batch-invariant
    unpermute does; an fp32 accumulator drops small contributions next to a large one."""
    from megatron.core.inference.moe import batch_invariant

    seeded()
    num_tokens, hidden, num_local = 256, 1536, 8
    valid_tokens = num_tokens - 13
    routed = torch.rand(num_tokens, num_local, device="cuda") < 0.75
    inverse_map = torch.full((num_tokens, num_local), -1, device="cuda", dtype=torch.int32)
    inverse_map[routed] = torch.randperm(int(routed.sum()), device="cuda", dtype=torch.int32)
    # Outlier tokens and channels: each row is scaled by its token's and channel's magnitude.
    row_token = torch.empty(int(routed.sum()), device="cuda", dtype=torch.long)
    row_token[inverse_map[routed].long()] = routed.nonzero()[:, 0]
    token_scale = torch.randn(num_tokens, 1, device="cuda").exp()
    channel_scale = (0.5 * torch.randn(1, hidden, device="cuda")).exp()
    expert_output = torch.randn(row_token.numel(), hidden, device="cuda")
    expert_output = (expert_output * token_scale[row_token] * channel_scale).to(torch.bfloat16)
    # Token 0: one 2**24 contribution and seven 1.0s. fp32 accumulation gives 2**24; the
    # fp64 sum 2**24 + 7 rounds to 2**24 + 8.
    inverse_map[0] = torch.arange(num_local, device="cuda", dtype=torch.int32)
    expert_output[:num_local] = 1.0
    expert_output[0] = 2.0**24
    valid = _dev_scalar(valid_tokens)

    out = batch_invariant.unpermute_tokens_in_expert_order(expert_output, inverse_map, valid, None)

    gathered = expert_output.double()[inverse_map.clamp(min=0).long()]
    expected = (gathered * (inverse_map >= 0)[..., None]).sum(dim=1).float()
    assert torch.equal(out[:valid_tokens], expected[:valid_tokens])
    assert torch.all(out[0] == 2.0**24 + 8)


@pytest.mark.xfail(
    strict=False,
    reason="Negative control: the default combine accumulates with fp32 tl.atomic_add, whose "
    "order is hardware dependent (it raced on GB300); recorded, not gated.",
)
def test_inference_default_unpermute_is_the_racy_path():
    from megatron.core.inference.moe import permute

    expert_output, perm_p, perm_map, _, n_used, valid, num_tokens = _unpermute_case()

    def default(expert_output):
        return permute.unpermute_tokens(expert_output, perm_p, perm_map, num_tokens, n_used, valid)

    differing = count_differing_replays(default, (expert_output,), replays=8, backward=False)
    assert differing > 0, (
        "the fp32 tl.atomic_add combine replayed bit-exactly 7 times; if upstream made it "
        "deterministic, drop this control and register the kernel as tested"
    )


# --- vLLM-derived fused MoE ---------------------------------------------------------------


def test_vllm_fused_moe_and_moe_sum_replay():
    from megatron.core.inference.moe.fused_moe import ActivationType
    from megatron.core.inference.moe.vllm_fused_moe import _moe_sum, vllm_fused_moe

    seeded()
    max_tokens, hidden, ffn, topk, experts = 4096, 4096, 2048, 8, 32
    hidden_states = torch.randn(max_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    probs = torch.rand(max_tokens, topk, device="cuda")
    routing_map = torch.randint(0, experts, (max_tokens, topk), device="cuda")
    fc1 = torch.randn(experts, ffn, hidden, device="cuda", dtype=torch.bfloat16) * 0.02
    fc2 = torch.randn(experts, hidden, ffn, device="cuda", dtype=torch.bfloat16) * 0.02
    valid = _dev_scalar(max_tokens - 100)

    # Ordinary inference applies the routing probabilities in the FC2 GEMM epilogue (fp32
    # accumulator, before the bf16 store) and then reduces over top-k without weights.
    def fn(h, p):
        out = vllm_fused_moe(
            h, p, fc1, fc2, ActivationType.SQUARED_RELU, experts, 0, valid, routing_map
        )
        return out[: max_tokens - 100]

    assert_replays_bit_exact(
        fn, (hidden_states, probs), replays=4, backward=False, what="vllm_fused_moe"
    )

    # Decode-sized steps at Nemotron 3.5 Lightning expert shapes: the multi-CTA
    # indirection-table builder with 2 (8 tokens) and 24 (128 tokens) working
    # CTAs, an 8-token hint for 256 valid tokens and, on GB300, the measured
    # launch configs.
    decode_hidden, decode_ffn, decode_topk = 2688, 1856, 6
    decode_routing = torch.rand(256, 128, device="cuda").topk(decode_topk, dim=1).indices
    decode_hidden_states = torch.randn(256, decode_hidden, device="cuda", dtype=torch.bfloat16)
    decode_probs = torch.rand(256, decode_topk, device="cuda")
    decode_fc1 = torch.randn(experts, decode_ffn, decode_hidden, device="cuda").bfloat16() * 0.02
    decode_fc2 = torch.randn(experts, decode_hidden, decode_ffn, device="cuda").bfloat16() * 0.02
    # Overestimated prefill hints on either side of the multi-CTA builder's pair
    # limit: both use 128-row tiles and the multi-kernel builder, with the same
    # valid prefix and reusable buffers.
    for decode_tokens, hint in ((8, 8), (128, 128), (256, 8), (256, 1025), (256, 2049)):
        decode_valid = _dev_scalar(decode_tokens)

        def decode_fn(h, p, decode_valid=decode_valid, decode_tokens=decode_tokens, hint=hint):
            out = vllm_fused_moe(
                h,
                p,
                decode_fc1,
                decode_fc2,
                ActivationType.SQUARED_RELU,
                experts,
                0,
                decode_valid,
                decode_routing,
                num_tokens_hint=hint,
            )
            return out[:decode_tokens]

        assert_replays_bit_exact(
            decode_fn,
            (decode_hidden_states, decode_probs),
            replays=4,
            backward=False,
            what=f"vllm_fused_moe (decode, {decode_tokens} tokens, hint {hint})",
        )

    inp = torch.randn(max_tokens * topk, 2688, device="cuda", dtype=torch.bfloat16)

    # The top-k sum both ways: weighted (apply_weights=True) and the unweighted sum that
    # vllm_fused_moe now uses after the FC2 epilogue has applied the weights.
    for apply_weights in (True, False):

        def moe_sum(inp, p, apply_weights=apply_weights):
            out = _moe_sum(
                inp,
                p,
                max_tokens,
                topk,
                2688,
                valid,
                routing_map,
                0,
                experts,
                apply_weights=apply_weights,
            )
            return out[: max_tokens - 100]

        assert_replays_bit_exact(
            moe_sum,
            (inp, probs),
            replays=4,
            backward=False,
            what=f"_moe_sum(apply_weights={apply_weights})",
        )


@pytest.mark.parametrize("activation", ["SWIGLU", "GATED_SQUARED_RELU"])
def test_vllm_fused_moe_glu_options_replay(activation):
    """GLU options and input-side routing weights (moe_apply_probs_on_input, top-1)."""
    from megatron.core.inference.moe.fused_moe import ActivationType
    from megatron.core.inference.moe.vllm_fused_moe import vllm_fused_moe

    seeded()
    max_tokens, hidden, ffn, experts = 2048, 2048, 1024, 16
    hidden_states = torch.randn(max_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    probs = torch.rand(max_tokens, 1, device="cuda")
    routing_map = torch.randint(0, experts, (max_tokens, 1), device="cuda")
    fc1 = torch.randn(experts, 2 * ffn, hidden, device="cuda", dtype=torch.bfloat16) * 0.02
    fc2 = torch.randn(experts, hidden, ffn, device="cuda", dtype=torch.bfloat16) * 0.02
    valid = _dev_scalar(max_tokens - 100)
    glu = _all_glu_options()

    def fn(h, p):
        out = vllm_fused_moe(
            h,
            p,
            fc1,
            fc2,
            ActivationType[activation],
            experts,
            0,
            valid,
            routing_map,
            glu_options=glu,
            apply_probs_on_input=True,
        )
        return out[: max_tokens - 100]

    assert_replays_bit_exact(
        fn,
        (hidden_states, probs),
        replays=4,
        backward=False,
        what=f"vllm_fused_moe ({activation}, GLU options, probabilities on input)",
    )


def test_vllm_moe_align_block_size_replays():
    """The counters are zeroed inside the init kernel, so a fresh ``torch.empty`` buffer that
    reuses the previous replay's memory must still count from zero on every replay."""
    from megatron.core.inference.moe.vllm_fused_moe import _moe_align_block_size_cuda_graphable

    seeded()
    max_tokens, topk, experts, num_local, local_start = 4096, 8, 64, 16, 16
    routing_map = torch.randint(0, experts, (max_tokens, topk), device="cuda")
    valid = _dev_scalar(max_tokens - 100)

    def fn(routing_map):
        sorted_token_ids, expert_ids, num_tokens_post_padded = _moe_align_block_size_cuda_graphable(
            routing_map, 64, num_local, local_start, valid
        )
        # Atomic slot order within an expert may differ between replays; the multiset may not.
        return torch.sort(sorted_token_ids).values, expert_ids, num_tokens_post_padded

    assert_replays_bit_exact(
        fn,
        (routing_map,),
        replays=4,
        backward=False,
        contention=True,
        what="_moe_align_block_size_cuda_graphable",
    )


@pytest.mark.parametrize(
    "num_experts,topk,scaling_factor",
    [(128, 6, 2.5), (512, 6, 5.0), (512, 22, 5.0)],
    ids=["nano", "512-experts", "super-ultra"],
)
@pytest.mark.parametrize("num_tokens", [2, 2048])
def test_sigmoid_topk_routing_replay(num_experts, topk, scaling_factor, num_tokens):
    from megatron.core.inference.moe.sigmoid_topk import sigmoid_topk_routing

    seeded()
    logits = torch.randn(num_tokens, num_experts, device="cuda")
    expert_bias = torch.randn(num_experts, device="cuda") * 0.05
    assert_replays_bit_exact(
        lambda lg, b: sigmoid_topk_routing(lg, b, topk, scaling_factor),
        (logits, expert_bias),
        replays=4,
        backward=False,
        what=f"sigmoid_topk_routing[tokens={num_tokens}, experts={num_experts}, topk={topk}]",
    )


# --- batch-invariant kernels -----------------------------------------------------------------


def test_batch_invariant_kernels_replay():
    from megatron.core.transformer.custom_layers import batch_invariant_kernels as bik

    seeded()
    a = torch.randn(8192, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
    assert_replays_bit_exact(
        lambda a, b: bik.matmul_persistent(a, b, bias),
        (a, b),
        replays=4,
        backward=False,
        what="matmul_persistent",
    )
    logits = torch.randn(8192, 32768, device="cuda")
    assert_replays_bit_exact(
        lambda x: bik.log_softmax(x, dim=-1),
        (logits,),
        replays=4,
        backward=False,
        what="bik log_softmax",
    )
    x = torch.randn(8192, 4096, device="cuda")
    assert_replays_bit_exact(
        lambda x: bik.mean_dim(x, 1), (x,), replays=4, backward=False, what="bik mean_dim"
    )


@pytest.mark.parametrize("zero_centered_gamma", [False, True], ids=["gamma", "zero_centered_gamma"])
def test_batch_invariant_rmsnorm_replays_and_matches_reference(zero_centered_gamma):
    """Replay the batch-invariant RMSNorm autograd function and check it against fp32 torch.

    The weight is random on purpose. At ``weight == 1`` the input gradient with the weight
    factor applied twice equals the correct one, and under zero-centred gamma a forward that
    forgets the ``+ 1`` returns exactly zero at ``weight == 0`` -- so either default init hides
    one of the two defects this function has had. Only a non-unit, non-zero weight sees both.
    """
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        BatchInvariantRMSNormFn,
    )

    seeded()
    rows, hidden, eps = 4096, 2048, 1e-5
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    grad_output = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)

    def run(x, weight):
        return BatchInvariantRMSNormFn.apply(x, weight, eps, zero_centered_gamma)

    assert_replays_bit_exact(
        run,
        (x.clone().requires_grad_(True), weight.clone().requires_grad_(True)),
        replays=3,
        grad_outputs={"out": grad_output},
        what=f"bik rmsnorm[zero_centered_gamma={zero_centered_gamma}]",
    )

    # fp32 reference, the same arithmetic TE's RMSNorm defines. Its gradients come from
    # autograd, so the two defects (a dropped ``+ 1`` in forward, a duplicated weight factor in
    # the input gradient) each show up as a mismatch here and nowhere in the replay above.
    x_bik = x.clone().requires_grad_(True)
    w_bik = weight.clone().requires_grad_(True)
    out_bik = BatchInvariantRMSNormFn.apply(x_bik, w_bik, eps, zero_centered_gamma)
    out_bik.backward(grad_output)

    x_ref = x.float().requires_grad_(True)
    w_ref = weight.float().requires_grad_(True)
    w_eff = w_ref + 1.0 if zero_centered_gamma else w_ref
    out_ref = x_ref * torch.rsqrt((x_ref * x_ref).mean(dim=-1, keepdim=True) + eps) * w_eff
    out_ref.backward(grad_output.float())

    # The function computes in fp32 and rounds once to the input dtype, so compare after the
    # same rounding of the reference; the only remaining difference is reduction order.
    torch.testing.assert_close(out_bik, out_ref.to(out_bik.dtype))
    torch.testing.assert_close(x_bik.grad, x_ref.grad.to(x_bik.dtype))
    torch.testing.assert_close(w_bik.grad, w_ref.grad.to(w_bik.dtype))


def test_mask_routing_padding_replays():
    from megatron.core.transformer.moe.inference_routing_mask_kernel import mask_routing_padding

    seeded()
    routing_map = torch.randint(0, 64, (8192, 8), device="cuda", dtype=torch.int64)
    real = _dev_scalar(37 + 8192)

    def fn(routing_map):
        mask_routing_padding(routing_map, real, tp_rank=1)
        return routing_map

    assert_replays_bit_exact(fn, (routing_map,), backward=False, what="mask_routing_padding")


def test_zero_padding_rows_replays():
    from megatron.core.inference.contexts.zero_padding_rows_kernel import zero_padding_rows

    seeded()
    activations = torch.randn(2048, 1, 1024, device="cuda", dtype=torch.bfloat16)
    real = _dev_scalar(37 + 2048)

    def fn(activations):
        zero_padding_rows(activations, real, first_token_idx=2048)
        return activations

    assert_replays_bit_exact(fn, (activations,), backward=False, what="zero_padding_rows")


@pytest.mark.launch_on_gb200
def test_mxfp8_swiglu_moe_replays():
    """SwiGLU must select separate MXFP8 quantization without a caller override."""
    from megatron.core.inference.moe.fused_moe import (
        HAVE_SCALED_GMM,
        ActivationType,
        mcore_fused_moe,
    )
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

    if not HAVE_SCALED_GMM or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("MXFP8 scaled_grouped_mm requires PyTorch 2.10+ and Blackwell")
    seeded()
    tokens, hidden = 72, 128

    def weight(rows):
        q = MXFP8Tensor.from_bf16(
            torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16), backend="triton"
        )
        return MXFP8Tensor(
            data=q.data.unsqueeze(0),
            scale=q.scale.unsqueeze(0),
            dtype=torch.bfloat16,
            backend="triton",
        )

    fc1, fc2 = weight(2 * hidden), weight(hidden)
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    probs = torch.ones(tokens, 1, device="cuda")
    routes = torch.zeros(tokens, 1, device="cuda", dtype=torch.int64)
    valid = _dev_scalar(tokens)

    def run(x):
        return mcore_fused_moe(x, probs, fc1, fc2, ActivationType.SWIGLU, 1, 0, valid, routes)

    # One route per token also makes the non-batch-invariant atomic combine exact.
    assert_replays_bit_exact(run, (x,), replays=3, backward=False, what="MXFP8 SwiGLU MoE")


@pytest.mark.launch_on_gb200
def test_mxfp8_topk2_moe_eager_matches_cuda_graph():
    from megatron.core.inference.moe.fused_moe import (
        HAVE_SCALED_GMM,
        ActivationType,
        mcore_fused_moe,
    )
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

    if not HAVE_SCALED_GMM or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("MXFP8 scaled_grouped_mm requires PyTorch 2.10+ and Blackwell")

    seeded()
    capacity, live_tokens, hidden, experts = 128, 11, 128, 2

    def weight():
        quantized = [
            MXFP8Tensor.from_bf16(
                0.02 * torch.randn(hidden, hidden, device="cuda", dtype=torch.bfloat16),
                backend="triton",
            )
            for _ in range(experts)
        ]
        return MXFP8Tensor(
            data=torch.stack([item.data for item in quantized]).contiguous(),
            scale=torch.stack([item.scale for item in quantized]).contiguous(),
            dtype=torch.bfloat16,
            backend="triton",
        )

    fc1, fc2 = weight(), weight()
    hidden_states = torch.randn(capacity, hidden, device="cuda", dtype=torch.bfloat16)
    probs = torch.softmax(torch.randn(capacity, experts, device="cuda"), dim=-1)
    routes = torch.arange(experts, device="cuda").expand(capacity, -1).contiguous()
    valid = _dev_scalar(live_tokens)

    def run():
        return mcore_fused_moe(
            hidden_states, probs, fc1, fc2, ActivationType.SQUARED_RELU, experts, 0, valid, routes
        )

    eager = run()[:live_tokens].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.cuda.synchronize()
    replay = captured[:live_tokens].clone()
    torch.testing.assert_close(replay, eager, rtol=0, atol=5.0e-3)

    hidden_states.copy_(torch.randn_like(hidden_states))
    eager = run()[:live_tokens].clone()
    graph.replay()
    torch.cuda.synchronize()
    replay = captured[:live_tokens].clone()
    torch.testing.assert_close(replay, eager, rtol=0, atol=5.0e-3)


@pytest.mark.launch_on_gb200
def test_torch_mxfp8_moe_is_batch_invariant():
    """A routed token must be bitwise stable as its expert loads change."""
    from megatron.core.inference.moe.fused_moe import (
        HAVE_SCALED_GMM,
        ActivationType,
        mcore_fused_moe,
    )
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        set_batch_invariant_mode,
    )

    if not HAVE_SCALED_GMM or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("MXFP8 scaled_grouped_mm requires PyTorch 2.10+ and Blackwell")

    torch.manual_seed(1234)
    num_experts, hidden_size, topk = 4, 256, 2

    def _stack_weights() -> MXFP8Tensor:
        quantized = [
            MXFP8Tensor.from_bf16(
                torch.randn(hidden_size, hidden_size, device="cuda", dtype=torch.bfloat16),
                backend="triton",
            )
            for _ in range(num_experts)
        ]
        return MXFP8Tensor(
            data=torch.stack([weight.data for weight in quantized]).contiguous(),
            scale=torch.stack([weight.scale for weight in quantized]).contiguous(),
            backend="triton",
            dtype=torch.bfloat16,
        )

    fc1_weight = _stack_weights()
    fc2_weight = _stack_weights()
    target = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
    target_experts = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    target_probs = torch.tensor([0.625, 0.375], device="cuda", dtype=torch.float32)

    def _run(num_tokens: int, target_row: int) -> torch.Tensor:
        hidden_states = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
        routing_map = torch.empty(num_tokens, topk, device="cuda", dtype=torch.int64)
        # Route the co-batch through the target's experts so their padded GEMM
        # row counts grow from 128 to 256. This exercises the M-dependent case
        # that batch invariance must stabilize, rather than only unrelated experts.
        routing_map.copy_(target_experts)
        probs = torch.full((num_tokens, topk), 0.5, device="cuda", dtype=torch.float32)
        hidden_states[target_row].copy_(target)
        routing_map[target_row].copy_(target_experts)
        probs[target_row].copy_(target_probs)
        return mcore_fused_moe(
            hidden_states,
            probs,
            fc1_weight,
            fc2_weight,
            ActivationType.SQUARED_RELU,
            num_experts,
            0,
            _dev_scalar(num_tokens),
            routing_map,
        )[target_row]

    with torch.no_grad(), set_batch_invariant_mode(True, backend="te_native"):
        output_alone = _run(1, 0)
        output_batched = _run(193, 73)

    assert torch.equal(output_alone, output_batched), (
        "Torch MXFP8 MoE output changed with the batch; max abs diff: "
        f"{(output_alone - output_batched).abs().max().item()}"
    )


# --- FlashInfer per-token NVFP4 MoE ----------------------------------------------------------


def _require_flashinfer_nvfp4():
    from megatron.core.inference.moe.flashinfer_nvfp4 import HAVE_FLASHINFER_ROUTED_NVFP4

    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("per-token NVFP4 MoE requires Blackwell")
    if not HAVE_FLASHINFER_ROUTED_NVFP4:
        pytest.skip("FlashInfer >= 0.7.0 per-token NVFP4 MoE is unavailable")


def _nvfp4_expert_weights(num_experts, hidden_size, intermediate_size, gated):
    from megatron.core.inference.moe.flashinfer_nvfp4 import prepare_routed_nvfp4_weights

    fc1_rows = 2 * intermediate_size if gated else intermediate_size
    fc1 = torch.randn(num_experts, fc1_rows, hidden_size, device="cuda") * 0.05
    fc2 = torch.randn(num_experts, hidden_size, intermediate_size, device="cuda") * 0.05
    return prepare_routed_nvfp4_weights(fc1.bfloat16(), fc2.bfloat16())


def test_per_token_nvfp4_quantize_replays():
    from megatron.core.inference.moe.flashinfer_nvfp4 import quantize_routed_nvfp4_input

    _require_flashinfer_nvfp4()
    seeded()
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    x *= torch.logspace(-2, 2, x.shape[0], device="cuda", dtype=torch.bfloat16).unsqueeze(1)

    def fn(x):
        data, scale, per_token_scale = quantize_routed_nvfp4_input(x, x.shape[-1])
        return data.view(torch.uint8), scale.view(torch.uint8), per_token_scale

    assert_replays_bit_exact(fn, (x,), backward=False, what="per-token nvfp4_quantize")


def _nvfp4_activation_type(gated):
    from flashinfer import ActivationType

    return (ActivationType.Swiglu if gated else ActivationType.Relu2).value


@pytest.mark.parametrize("gated", [False, True], ids=["squared_relu", "swiglu"])
def test_flashinfer_nvfp4_moe_replays(gated):
    """Batch-invariant mode selects an order-fixed top-k combine, so replays are exact."""
    from megatron.core.inference.moe.flashinfer_nvfp4 import flashinfer_routed_nvfp4_moe
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        set_batch_invariant_mode,
    )

    _require_flashinfer_nvfp4()
    seeded()
    num_experts, tokens, topk = 8, 384, 4
    weights = _nvfp4_expert_weights(num_experts, 512, 512, gated)
    x = torch.randn(tokens, 512, device="cuda", dtype=torch.bfloat16)
    routes = torch.stack(
        [torch.randperm(num_experts, device="cuda")[:topk] for _ in range(tokens)]
    ).to(torch.int32)
    probs = torch.rand(tokens, topk, device="cuda")

    def run(x):
        return flashinfer_routed_nvfp4_moe(
            x,
            routes,
            probs,
            weights,
            num_experts=num_experts,
            local_expert_offset=0,
            activation_type=_nvfp4_activation_type(gated),
        )

    with torch.no_grad(), set_batch_invariant_mode(True):
        assert_replays_bit_exact(run, (x,), replays=3, backward=False, what="FlashInfer NVFP4 MoE")


@pytest.mark.parametrize("gated", [False, True], ids=["squared_relu", "swiglu"])
def test_flashinfer_nvfp4_moe_is_batch_invariant(gated):
    """A routed token must be bitwise stable as the batch and its expert loads change.

    Unlike a fixed-size buffer with inactive rows, the batch size itself changes here, so
    kernel tactic and tile selection see a different M.
    """
    from megatron.core.inference.moe.flashinfer_nvfp4 import flashinfer_routed_nvfp4_moe
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        set_batch_invariant_mode,
    )

    _require_flashinfer_nvfp4()
    torch.manual_seed(1234)
    num_experts, hidden_size, topk = 4, 512, 2
    weights = _nvfp4_expert_weights(num_experts, hidden_size, hidden_size, gated)
    target = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
    target_experts = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    target_probs = torch.tensor([0.625, 0.375], device="cuda", dtype=torch.float32)

    def _run(num_tokens: int, target_row: int) -> torch.Tensor:
        # 100x larger co-batch rows would dominate a tensor-wide activation scale.
        hidden_states = (
            torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16) * 100
        )
        routing_map = torch.empty(num_tokens, topk, device="cuda", dtype=torch.int32)
        routing_map.copy_(target_experts)
        probs = torch.full((num_tokens, topk), 0.5, device="cuda", dtype=torch.float32)
        hidden_states[target_row].copy_(target)
        probs[target_row].copy_(target_probs)
        return flashinfer_routed_nvfp4_moe(
            hidden_states,
            routing_map,
            probs,
            weights,
            num_experts=num_experts,
            local_expert_offset=0,
            activation_type=_nvfp4_activation_type(gated),
        )[target_row]

    with torch.no_grad(), set_batch_invariant_mode(True):
        output_alone = _run(1, 0)
        output_batched = _run(193, 73)
        output_large = _run(1024, 517)

    for name, output in (("193", output_batched), ("1024", output_large)):
        assert torch.equal(output_alone, output), (
            f"FlashInfer NVFP4 MoE output changed at batch {name}; max abs diff: "
            f"{(output_alone.float() - output.float()).abs().max().item()}"
        )


def _ep_invariant_case(num_tokens=4096, valid=3000, hidden=512, num_local=24, topk=6):
    """Fixed routing over 24 local experts (8 leaves of 3), some slots routed elsewhere,
    tokens past ``valid`` dead; expert-grouped rows with their inverse map."""
    seeded()
    start = 24
    routing = torch.stack([torch.randperm(96, device="cuda")[:topk] for _ in range(num_tokens)]).to(
        torch.int64
    )
    inverse_map = torch.full((num_tokens, num_local), -1, device="cuda", dtype=torch.int32)
    lid = routing[:valid] - start
    local = (lid >= 0) & (lid < num_local)
    tok = torch.arange(valid, device="cuda")[:, None].expand_as(lid)[local]
    n_rows = int(local.sum())
    inverse_map[tok, lid[local]] = torch.randperm(n_rows, device="cuda").int()
    rows = torch.randn(n_rows + 64, hidden, device="cuda", dtype=torch.bfloat16)
    return rows, inverse_map, routing, start, num_local, _dev_scalar(valid), valid


def test_ep_invariant_dense_map_replays():
    """moe_ep_invariant_combine on the torch backend (dense inverse map, 8 leaves of 3
    experts): live rows replay bit-exactly and rows past the valid prefix stay untouched."""
    from megatron.core.inference.moe import batch_invariant

    rows, inverse_map, _, _, _, valid_t, valid = _ep_invariant_case()

    def fn(rows):
        out = torch.full((inverse_map.shape[0], rows.shape[1]), 7.0, device="cuda")
        return batch_invariant.unpermute_tokens_in_expert_order(
            rows, inverse_map, valid_t, out, ep_invariant_leaves=8
        )

    ref, _ = assert_replays_bit_exact(
        fn, (rows,), backward=False, contention=True, what="EP-invariant dense-map combine"
    )
    assert torch.all(next(iter(ref.values()))[valid:] == 7.0)


def test_ep_invariant_topk_replays():
    """moe_ep_invariant_combine on the top-k layout (vLLM, and mcore at expert TP > 1):
    the slot reorder and the subtree replay bit-exactly; rows past the prefix stay untouched."""
    from megatron.core.inference.moe.fused_moe import _rows_in_topk_order
    from megatron.core.transformer.moe import ep_invariant_combine as eic

    rows, inverse_map, routing, start, num_local, valid_t, valid = _ep_invariant_case()

    def fn(rows):
        slot_rows = _rows_in_topk_order(rows, inverse_map, routing, start, num_local)
        out = torch.full((routing.shape[0], rows.shape[1]), 7.0, device="cuda")
        eic.tree_combine_topk_forward(slot_rows, routing, start, num_local, 8, valid_t, out)
        return slot_rows, out

    ref, _ = assert_replays_bit_exact(
        fn, (rows,), backward=False, contention=True, what="EP-invariant top-k combine"
    )
    assert torch.all(list(ref.values())[1][valid:] == 7.0)


@pytest.mark.parametrize(
    "topk,hidden", [(6, 2688), (22, 1024), (22, 2048), (22, 4096), (22, 8192), (3, 129)]
)
@pytest.mark.parametrize("apply_weights", [False, True])
def test_vllm_tiled_sum_matches_original_bits(topk, hidden, apply_weights):
    """Keep the original slot arithmetic across layouts, sparse routes and graph replays."""
    from megatron.core.inference.moe.vllm_fused_moe import _get_num_sms, _moe_sum, _moe_sum_kernel
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        set_batch_invariant_mode,
    )

    seeded()
    capacity = 33
    inp = torch.randn(capacity * topk, hidden, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(capacity, topk, device="cuda")
    routing = torch.randint(-1, 130, (capacity, topk), device="cuda")
    routing[0] = -1
    routing[1] = 64
    inp[0::7] = float("nan")  # Includes undefined non-local slots.
    inp[1::11] = -0.0
    valid = _dev_scalar(capacity)
    expected = torch.full((capacity, hidden), -123.0, device="cuda")
    actual = torch.full_like(expected, -123.0)
    block_k = min(1 << (hidden - 1).bit_length(), 1024)
    sms = _get_num_sms(inp.device)

    def original():
        _moe_sum_kernel[(sms,)](
            inp,
            expected,
            weights,
            valid,
            routing,
            64,
            64,
            hidden,
            topk=topk,
            BLOCK_M=sms,
            BLOCK_K=block_k,
            NUM_K_BLOCKS=(hidden + block_k - 1) // block_k,
            APPLY_WEIGHTS=apply_weights,
            ACC_FP64=False,
        )

    def candidate():
        return _moe_sum(
            inp,
            weights,
            capacity,
            topk,
            hidden,
            valid,
            routing,
            64,
            64,
            out=actual,
            apply_weights=apply_weights,
        )

    with set_batch_invariant_mode(False):
        original()
        candidate()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            candidate()
        for tokens in (0, 1, 7, 16, 31, capacity):
            valid.fill_(tokens)
            weights.neg_()
            inp[2::13].neg_()
            expected.fill_(-123.0)
            actual.fill_(-123.0)
            original()
            graph.replay()
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        assert_replays_bit_exact(
            lambda x: candidate(),
            (inp,),
            replays=3,
            backward=False,
            what=f"ordinary tiled MoE sum topk={topk} hidden={hidden}",
        )


# --- DSA-over-GQA inference ------------------------------------------------------------------


@pytest.mark.parametrize(
    "query_lengths,kv_lengths,num_decode",
    [
        ([1, 1, 1, 1], [700, 4096, 33, 1], 4),
        ([300, 45], [300, 900], 0),
        ([1, 1, 300], [2600, 9, 900], 2),
    ],
    ids=["decode", "prefill", "mixed"],
)
def test_dsa_gqa_deterministic_rows_replay(query_lengths, kv_lengths, num_decode, monkeypatch):
    """Deterministic DSA inference selects every row's keys, decode rows included, with
    FlashInfer's deterministic ragged top-k over Triton scores instead of GVR2 top-k.

    The layer's backend dispatch (``dsa_inference_attention``) routes ``dsa_backend="triton"``
    here. The indexer keys take four distinct values, so most scores tie at the top-k cutoff.
    Eager calls and CUDA-graph replays at the static context bound, with the score buffer split
    into windows, must be bit-exact.
    """
    from megatron.core.inference.contexts.attention_context.dsa_metadata import DSAMetadata
    from megatron.core.transformer.experimental_attention_variant import dsa_gqa_inference
    from megatron.core.transformer.experimental_attention_variant.dsa_gqa import (
        dsa_inference_attention,
    )
    from megatron.core.tuning import policy as tuning_policy

    monkeypatch.setattr(tuning_policy, "_deterministic_override", True)
    seeded()
    heads, groups, head_dim, index_dim, topk = 16, 2, 128, 128, 512
    page_size, bound = 256, 4096
    # About 100 score rows per window at the graph bound, so prefill windows split requests.
    monkeypatch.setattr(dsa_gqa_inference, "SCORE_BUFFER_BYTES", 100 * bound * 4)
    requests, tokens = len(query_lengths) + 1, sum(query_lengths) + 3
    max_pages = bound // page_size
    num_pages = requests * max_pages
    table = torch.randperm(num_pages, device="cuda").view(requests, max_pages).to(torch.int32)
    keys = torch.randn(num_pages, page_size, groups, head_dim, device="cuda", dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    distinct = torch.randn(4, index_dim, device="cuda", dtype=torch.bfloat16)
    index_keys = distinct[torch.randint(0, 4, (num_pages, page_size), device="cuda")]
    query = torch.randn(tokens, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    index_query = torch.randn(tokens, 1, 1, index_dim, device="cuda", dtype=torch.bfloat16)

    metadata = DSAMetadata(max_requests=requests, max_tokens=tokens)
    metadata.update(
        query_lengths,
        kv_lengths,
        num_decode_requests=num_decode,
        padded_tokens=tokens,
        padded_requests=requests,
        decode_only=num_decode == len(query_lengths),
    )
    metadata.transfer(table, non_blocking=False)
    graphed = [False]
    context = SimpleNamespace(
        dsa_backend="triton",
        num_speculative_tokens=0,
        dsa_metadata=metadata,
        max_sequence_length=bound,
        using_cuda_graph_this_step=lambda: graphed[0],
    )

    dynamic_sparse_attention = dsa_inference_attention(context.dsa_backend)
    assert dynamic_sparse_attention is dsa_gqa_inference.dynamic_sparse_attention

    def attend():
        return dynamic_sparse_attention(
            query=query,
            key_cache=keys,
            value_cache=values,
            index_query=index_query,
            index_key_cache=index_keys,
            inference_context=context,
            index_topk=topk,
            softmax_scale=head_dim**-0.5,
        )

    assert_replays_bit_exact(attend, (), backward=False, contention=True, what="DSA rows eager")

    graphed[0] = True
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        attend()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = attend()

    def replay():
        graph.replay()
        return captured

    assert_replays_bit_exact(replay, (), backward=False, what="DSA rows graph")
    # Native decode's FlashInfer scratch is never allocated.
    assert metadata.topk_workspace is None
