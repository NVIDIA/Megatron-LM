# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GEMM-swizzled MXFP8 weight scales cached once per step (``MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE``)
against Transformer Engine's swizzle inside every GEMM.

Every comparison runs the same training steps twice from the same MXFP8 weight bytes, with the
switch off (the reference) and on. A step is several microbatches of forward and backward of a
Megatron TE linear wrapper with an MXFP8 primary weight (``fp8_param``) and fused FP32 wgrad
accumulation; between steps the weight is overwritten in place the way the optimizer's copy-back
does it (``copy_tensor_to_quantized_param``), by more than a power of two, so its scales change
and a cache that missed a refresh would hand the GEMMs stale scales. Outputs, input gradients
(including LayerNorm weight and bias gradients) and the FP32 main gradient must be bit-identical
in every microbatch.

With the switch on, every forward and dgrad GEMM must read the cached operand (aliasing the
weight's FP8 data, scales marked swizzled) instead of the weight, and the cache must be
refreshed exactly once per step, on the first microbatch. ``test_missing_refresh_is_detected``
shows that these comparisons catch stale scales. ``test_full_iteration_cuda_graph`` captures
all microbatches' forward and backward in one CUDA graph, as ``cuda_graph_impl="full_iteration"``
does, and replays it after each in-place update; a graph captured without the first-microbatch
refresh is the negative control there.
"""

import contextlib
import importlib
from types import SimpleNamespace

import pytest
import torch

from megatron.core import fp8_utils
from megatron.core.enums import Fp8Recipe
from megatron.core.extensions import mxfp8_weight_swizzle_cache as swizzle_cache
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fp8_utils import get_fp8_context, is_mxfp8tensor
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import init_method_normal
from tests.unit_tests.determinism.kernels.harness import bytes_equal
from tests.unit_tests.test_utilities import Utils

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TELayerNormColumnParallelLinear,
        TELinear,
        TERowParallelLinear,
    )


def _mxfp8_available():
    if not (torch.cuda.is_available() and HAVE_TE and swizzle_cache.HAVE_TE_MXFP8_SWIZZLE):
        return False, "needs a GPU and Transformer Engine with MXFP8 tensors"
    import transformer_engine.pytorch as te

    return te.is_mxfp8_available(return_reason=True)


MXFP8_AVAILABLE, MXFP8_REASON = _mxfp8_available()
pytestmark = [
    pytest.mark.internal,
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(not MXFP8_AVAILABLE, reason=str(MXFP8_REASON)),
]

STEPS = 3
MICROBATCHES = 3
SEQ, BATCH = 128, 2
# Magnitudes of the in-place updates before steps 1 and 2 (the initial weights have std 0.02):
# each moves the MXFP8 block scales by several powers of two.
UPDATE_SCALES = (None, 0.25, 0.004)


@pytest.fixture(autouse=True)
def model_parallel(monkeypatch):
    """One rank, deterministic GEMM algorithms, and TE's quantize_weight restored afterwards."""
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    for name in swizzle_cache._TE_MODULES:
        module = importlib.import_module(name)
        # Records the current function, so that teardown removes the wrapper the switch installs.
        monkeypatch.setattr(module, "quantize_weight", module.quantize_weight)
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    yield
    Utils.destroy_model_parallel()


@contextlib.contextmanager
def _switch(on: bool):
    saved = swizzle_cache.MXFP8_WEIGHT_SWIZZLE_CACHE
    swizzle_cache.MXFP8_WEIGHT_SWIZZLE_CACHE = on
    try:
        yield
    finally:
        swizzle_cache.MXFP8_WEIGHT_SWIZZLE_CACHE = saved


class _GemmSpy:
    """Records the GEMMs of TE Linear and LayerNormLinear whose first operand is ``weight`` or
    reads its FP8 data: (layout, operand is the weight, scales marked swizzled, operand)."""

    def __init__(self):
        self.weight = None
        self.calls = []

    def wrap(self, general_gemm):
        def spy(A, B, *args, **kwargs):
            weight = self.weight
            if weight is not None and (
                A is weight
                or (
                    is_mxfp8tensor(A)
                    and getattr(A, "_rowwise_data", None) is weight._rowwise_data
                    and getattr(A, "_columnwise_data", None) is weight._columnwise_data
                )
            ):
                self.calls.append(
                    (kwargs.get("layout", "TN"), A is weight, bool(A._with_gemm_swizzled_scales), A)
                )
            return general_gemm(A, B, *args, **kwargs)

        return spy


@pytest.fixture
def gemm_spy(monkeypatch):
    spy = _GemmSpy()
    for name in swizzle_cache._TE_MODULES:
        module = importlib.import_module(name)
        monkeypatch.setattr(module, "general_gemm", spy.wrap(module.general_gemm))
    return spy


@pytest.fixture
def refreshes(monkeypatch):
    """The weights the cache refreshed, in order."""
    calls = []
    refresh = swizzle_cache._refresh

    def spy(cache, weight):
        calls.append(weight)
        return refresh(cache, weight)

    monkeypatch.setattr(swizzle_cache, "_refresh", spy)
    return calls


def _config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=1024,
        num_attention_heads=8,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        fp8="e4m3",
        fp8_recipe=Fp8Recipe.mxfp8,
        fp8_param=True,
        gradient_accumulation_fusion=True,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _build(kind, config, in_features, out_features):
    """A Megatron TE linear wrapper as DSv4.1 attention builds them, with an MXFP8 weight."""
    init_method = init_method_normal(0.02)
    with get_fp8_context(config, 0, is_init=True):
        if kind == "duplicated":  # q_down and the indexer projections (backend.linear())
            module = TELinear(
                in_features,
                out_features,
                parallel_mode="duplicated",
                config=config,
                init_method=init_method,
                bias=False,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
                is_expert=False,
                tp_group=None,
            )
        elif kind == "column":  # q_up and kv
            module = TEColumnParallelLinear(
                in_features,
                out_features,
                config=config,
                init_method=init_method,
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
            )
        elif kind == "row":  # the output projection
            module = TERowParallelLinear(
                in_features,
                out_features,
                config=config,
                init_method=init_method,
                bias=False,
                input_is_parallel=True,
                skip_bias_add=True,
                is_expert=False,
            )
        else:
            assert kind == "layernorm_column"
            module = TELayerNormColumnParallelLinear(
                in_features,
                out_features,
                config=config,
                init_method=init_method,
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
            )
    module = module.cuda()
    weight = module.weight
    assert is_mxfp8tensor(weight) and not weight._with_gemm_swizzled_scales
    assert weight._rowwise_data is not None and weight._columnwise_data is not None
    weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")
    weight.grad_added_to_main_grad = False
    return module


def _make_data(in_features, out_features):
    """Per step: the microbatches' (input, output gradient) and the update applied before it."""
    generator = torch.Generator(device="cuda").manual_seed(2026)

    def randn(*shape, std=1.0):
        values = torch.randn(*shape, device="cuda", generator=generator, dtype=torch.float32)
        return (values * std).to(torch.bfloat16)

    data = [
        [
            (randn(SEQ, BATCH, in_features), randn(SEQ, BATCH, out_features))
            for _ in range(MICROBATCHES)
        ]
        for _ in range(STEPS)
    ]
    updates = [
        None if scale is None else randn(out_features, in_features, std=scale)
        for scale in UPDATE_SCALES
    ]
    return data, updates


def _raw(weight):
    """Everything an MXFP8 cast writes: FP8 data and compact scales, row- and column-wise."""
    return (
        weight._rowwise_data,
        weight._rowwise_scale_inv,
        weight._columnwise_data,
        weight._columnwise_scale_inv,
    )


def _snapshot(weight):
    return tuple(t.detach().clone() for t in _raw(weight))


def _restore(weight, snapshot):
    with torch.no_grad():
        for t, saved in zip(_raw(weight), snapshot):
            t.copy_(saved)


def _run_steps(module, data, updates, refreshes=None, first_microbatch_steps=None):
    """Train ``len(data)`` steps; returns, per microbatch, the output, the input gradients and
    a copy of the FP32 main gradient, and the refreshes that happened in each microbatch.

    ``first_microbatch_steps`` limits the steps that start by flagging their first microbatch
    (``MegatronModule.set_is_first_microbatch``); by default every step does.
    """
    weight = module.weight
    leaves = [p for p in module.parameters() if p is not weight and p.requires_grad]
    results, refreshed = [], []
    for step, (microbatches, update) in enumerate(zip(data, updates)):
        if update is not None:
            # The optimizer's copy-back of the updated main parameters, in place.
            fp8_utils.copy_tensor_to_quantized_param(weight, update)
        if first_microbatch_steps is None or step in first_microbatch_steps:
            module.is_first_microbatch = True
        for x, grad_output in microbatches:
            before = len(refreshes) if refreshes is not None else 0
            x = x.detach().clone().requires_grad_(True)
            with get_fp8_context(module.config):
                out, _ = module(x)
            # The weight's gradient goes to main_grad (fused wgrad accumulation).
            grads = torch.autograd.grad(out, [x] + leaves, grad_output, allow_unused=True)
            results.append(
                [out.detach().clone()]
                + [g.detach().clone() for g in grads if g is not None]
                + [weight.main_grad.clone()]
            )
            refreshed.append((len(refreshes) if refreshes is not None else 0) - before)
    torch.cuda.synchronize()
    return results, refreshed


def _assert_bit_identical(reference, actual):
    assert len(reference) == len(actual)
    for index, (expected_tensors, actual_tensors) in enumerate(zip(reference, actual)):
        step, microbatch = divmod(index, MICROBATCHES)
        for slot, (expected, got) in enumerate(zip(expected_tensors, actual_tensors)):
            assert bytes_equal(expected, got), (
                f"step {step} microbatch {microbatch}: tensor {slot} (0 = output, last = main "
                "grad) differs with the cached swizzled scales"
            )


@pytest.mark.parametrize(
    "kind,in_features,out_features",
    [
        # Narrow K (40 row-wise scale columns), like DSv4.1's wq_b.
        ("column", 1280, 4096),
        # 320 rows pad the row-wise scales to 384 and the column-wise scales to 12 x 1024.
        ("duplicated", 1024, 320),
        # Neither dimension is a multiple of 128 for the column-wise scales (1056 = 33 x 32).
        ("row", 2048, 1056),
        ("layernorm_column", 1056, 512),
    ],
)
def test_matches_per_gemm_swizzle_across_weight_updates(
    kind, in_features, out_features, gemm_spy, refreshes
):
    config = _config()
    module = _build(kind, config, in_features, out_features)
    weight = module.weight
    data, updates = _make_data(in_features, out_features)
    initial = _snapshot(weight)
    gemm_spy.weight = weight

    with _switch(False):
        reference, reference_refreshed = _run_steps(module, data, updates, refreshes)
    reference_calls = list(gemm_spy.calls)
    reference_weight = _snapshot(weight)
    assert getattr(weight, swizzle_cache.CACHE_ATTR, None) is None
    # The updates change the block scales, so stale cached scales could not go unnoticed.
    assert not torch.equal(initial[1], reference_weight[1])
    assert not torch.equal(initial[3], reference_weight[3])

    _restore(weight, initial)
    gemm_spy.calls.clear()
    with _switch(True):
        cached, cached_refreshed = _run_steps(module, data, updates, refreshes)
    cached_calls = list(gemm_spy.calls)

    _assert_bit_identical(reference, cached)
    # The cache never writes the weight: the same bytes as after the reference run.
    for expected, got in zip(reference_weight, _snapshot(weight)):
        assert torch.equal(expected, got)

    # Reference: each forward (TN) and dgrad (NN) GEMM reads the weight and swizzles its scales.
    layouts = ["TN", "NN"] * (STEPS * MICROBATCHES)
    assert [call[0] for call in reference_calls] == layouts
    assert all(is_weight and not swizzled for _, is_weight, swizzled, _ in reference_calls)
    assert reference_refreshed == [0] * (STEPS * MICROBATCHES)

    # Switch on: every one of them reads the cached operand, refreshed on each first microbatch.
    cache = getattr(weight, swizzle_cache.CACHE_ATTR)
    assert [call[0] for call in cached_calls] == layouts
    assert all(
        not is_weight and swizzled and operand is cache.operand
        for _, is_weight, swizzled, operand in cached_calls
    )
    assert cached_refreshed == ([1] + [0] * (MICROBATCHES - 1)) * STEPS
    assert all(refreshed is weight for refreshed in refreshes)
    # Active only inside the wrapper's forward.
    assert not cache.active
    # The operand aliases the weight's FP8 data and owns persistent swizzled scales of the same
    # shapes as the compact ones.
    operand = cache.operand
    assert operand._rowwise_data is weight._rowwise_data
    assert operand._columnwise_data is weight._columnwise_data
    for buffer, compact in (
        (operand._rowwise_scale_inv, weight._rowwise_scale_inv),
        (operand._columnwise_scale_inv, weight._columnwise_scale_inv),
    ):
        assert buffer.shape == compact.shape and buffer.data_ptr() != compact.data_ptr()


def test_missing_refresh_is_detected(gemm_spy, refreshes):
    """Sensitivity of the comparison: a step that does not flag its first microbatch keeps the
    previous step's swizzled scales, and the outputs no longer match the reference."""
    config = _config()
    module = _build("column", config, 1280, 4096)
    weight = module.weight
    data, updates = _make_data(1280, 4096)
    initial = _snapshot(weight)
    with _switch(False):
        reference, _ = _run_steps(module, data, updates)
    _restore(weight, initial)
    with _switch(True):
        stale, refreshed = _run_steps(module, data, updates, refreshes, first_microbatch_steps={0})
    assert refreshed == [1] + [0] * (STEPS * MICROBATCHES - 1)
    for microbatch in range(MICROBATCHES):
        assert bytes_equal(reference[microbatch][0], stale[microbatch][0])
        assert not bytes_equal(
            reference[MICROBATCHES + microbatch][0], stale[MICROBATCHES + microbatch][0]
        )


def test_eval_and_inference_forwards_read_the_live_weight(gemm_spy, refreshes):
    """Only training forwards use the cache. Inference and evaluation callers may update a
    weight in place without flagging a first microbatch (an RL weight refit, for example); their
    GEMMs read the weight itself, as without the switch, and inference mode creates no cache
    buffers."""
    config = _config()
    module = _build("column", config, 1280, 4096)
    weight = module.weight
    gemm_spy.weight = weight
    data, updates = _make_data(1280, 4096)
    x = data[0][0][0]
    with _switch(True):
        _run_steps(module, data[:1], updates[:1], refreshes)
    cache = getattr(weight, swizzle_cache.CACHE_ATTR)
    assert cache.operand is not None and not cache.active
    # An in-place update that no first microbatch follows.
    fp8_utils.copy_tensor_to_quantized_param(weight, updates[1])
    assert not module.is_first_microbatch
    with _switch(False), torch.no_grad(), get_fp8_context(config):
        reference = module(x)[0]

    refreshes.clear()
    gemm_spy.calls.clear()
    with _switch(True):
        module.eval()
        with torch.no_grad(), get_fp8_context(config):
            evaluated = module(x)[0]
        module.train()
        with torch.no_grad(), get_fp8_context(config):
            no_grad = module(x)[0]
        with torch.inference_mode(), get_fp8_context(config):
            inferred = module(x)[0]
    for output in (evaluated, no_grad, inferred):
        assert bytes_equal(reference, output)
    assert len(gemm_spy.calls) == 3
    assert all(is_weight and not swizzled for _, is_weight, swizzled, _ in gemm_spy.calls)
    assert not refreshes and not cache.active

    # A fresh weight seen first in inference mode gets a cache only in a training forward.
    fresh = _build("column", config, 1280, 4096)
    with _switch(True), torch.inference_mode(), get_fp8_context(config):
        fresh(x)
    assert getattr(fresh.weight, swizzle_cache.CACHE_ATTR, None) is None


def test_full_iteration_cuda_graph(gemm_spy, refreshes, monkeypatch):
    """All microbatches' forward and backward in one CUDA graph, as the full-iteration graph
    captures them, replayed after each in-place weight update outside the graph.

    The graph captured with the switch on contains the refresh of the first microbatch, so its
    replays match the graph captured with the switch off bit for bit. A graph captured with the
    switch on but without a first microbatch (no refresh inside) reads the scales of the last
    refresh, and its outputs stop matching once the weight changes.
    """
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

    # TE's per-layer graphs would hand the forward a device skip flag instead.
    monkeypatch.setattr(
        FP8GlobalStateManager.quantization_state, "skip_fp8_weight_update_tensor", None
    )
    config = _config()
    module = _build("column", config, 1280, 4096)
    weight = module.weight
    gemm_spy.weight = weight
    data, updates = _make_data(1280, 4096)
    static_inputs = [x.detach().clone().requires_grad_(True) for x, _ in data[0]]
    static_grad_outputs = [grad_output.clone() for _, grad_output in data[0]]

    def iteration(inputs, first_microbatch):
        module.is_first_microbatch = first_microbatch
        outputs, input_grads = [], []
        for x, grad_output in zip(inputs, static_grad_outputs):
            with get_fp8_context(config):
                out, _ = module(x)
            (input_grad,) = torch.autograd.grad(out, x, grad_output)
            outputs.append(out)
            input_grads.append(input_grad)
        return outputs + input_grads

    def capture(on, first_microbatch=True):
        with _switch(on):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    warmup = [x.detach().clone().requires_grad_(True) for x in static_inputs]
                    iteration(warmup, first_microbatch)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            gemm_spy.calls.clear()
            captured_refreshes = len(refreshes)
            with torch.cuda.graph(graph):
                outputs = iteration(static_inputs, first_microbatch)
            torch.cuda.synchronize()
            return graph, outputs, list(gemm_spy.calls), len(refreshes) - captured_refreshes

    reference_graph, reference_outputs, reference_calls, reference_refreshes = capture(False)
    stale_graph, stale_outputs, stale_calls, stale_refreshes = capture(True, first_microbatch=False)
    cached_graph, cached_outputs, cached_calls, cached_refreshes = capture(True)

    cache = getattr(weight, swizzle_cache.CACHE_ATTR)
    assert len(reference_calls) == 2 * MICROBATCHES
    assert all(is_weight and not swizzled for _, is_weight, swizzled, _ in reference_calls)
    assert reference_refreshes == 0
    for calls in (stale_calls, cached_calls):
        assert len(calls) == 2 * MICROBATCHES
        assert all(
            not is_weight and swizzled and operand is cache.operand
            for _, is_weight, swizzled, operand in calls
        )
    assert stale_refreshes == 0
    assert cached_refreshes == 1

    for step, (microbatches, update) in enumerate(zip(data, updates)):
        if update is not None:
            fp8_utils.copy_tensor_to_quantized_param(weight, update)
        with torch.no_grad():
            for (x, grad_output), static_x, static_grad_output in zip(
                microbatches, static_inputs, static_grad_outputs
            ):
                static_x.copy_(x)
                static_grad_output.copy_(grad_output)
        reference_graph.replay()
        expected = [t.clone() for t in reference_outputs] + [weight.main_grad.clone()]
        # Before the cached graph, so that the buffers still hold the previous step's scales.
        stale_graph.replay()
        stale = [t.clone() for t in stale_outputs[:MICROBATCHES]]
        cached_graph.replay()
        actual = [t.clone() for t in cached_outputs] + [weight.main_grad.clone()]
        torch.cuda.synchronize()

        for slot, (want, got) in enumerate(zip(expected, actual)):
            assert bytes_equal(want, got), f"step {step}: graph output {slot} differs"
        # Outputs only: without the first microbatch the stale graph also accumulates main_grad.
        stale_matches = all(bytes_equal(want, got) for want, got in zip(expected, stale))
        assert stale_matches == (step == 0), f"step {step}: stale graph matched {stale_matches}"


def test_tracks_only_eligible_primary_mxfp8_weights():
    """No cache for BF16 weights, FSDP-managed weights, per-layer CUDA graphs or
    batch-invariant mode."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    def mxfp8_weight():
        quantizer = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        return quantizer(torch.randn(256, 512, device="cuda", dtype=torch.bfloat16))

    def module(weight, cuda_graph_impl="none", batch_invariant_mode=False):
        return SimpleNamespace(
            config=SimpleNamespace(
                cuda_graph_impl=cuda_graph_impl, batch_invariant_mode=batch_invariant_mode
            ),
            weight_names=["weight"],
            weight=weight,
        )

    def tracked(weight):
        return getattr(weight, swizzle_cache.CACHE_ATTR, None) is not None

    for impl in ("none", "full_iteration"):
        weight = mxfp8_weight()
        swizzle_cache.track_module_weights(module(weight, impl))
        assert tracked(weight)
    for impl in ("local", "transformer_engine"):
        weight = mxfp8_weight()
        swizzle_cache.track_module_weights(module(weight, impl))
        assert not tracked(weight)
    weight = mxfp8_weight()
    swizzle_cache.track_module_weights(module(weight, batch_invariant_mode=True))
    assert not tracked(weight)
    bf16_weight = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    swizzle_cache.track_module_weights(module(bf16_weight))
    assert not tracked(bf16_weight)
    for marker in ("__fsdp_param__", "_megatron_fsdp_model"):
        weight = mxfp8_weight()
        setattr(weight, marker, True)
        swizzle_cache.track_module_weights(module(weight))
        assert not tracked(weight)


def test_bf16_weights_keep_te_weight_cache():
    """Without primary MXFP8 weights TE quantizes its own pre-swizzled weight copy; the switch
    leaves that path alone."""
    config = _config(fp8_param=False)
    with get_fp8_context(config, 0, is_init=True):
        module = TEColumnParallelLinear(
            512,
            256,
            config=config,
            init_method=init_method_normal(0.02),
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()
    weight = module.weight
    assert not is_mxfp8tensor(weight)
    weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")
    weight.grad_added_to_main_grad = False
    x = torch.randn(SEQ, BATCH, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with _switch(True):
        with get_fp8_context(config):
            out, _ = module(x)
        out.backward(torch.ones_like(out))
    assert getattr(weight, swizzle_cache.CACHE_ATTR, None) is None


def test_switch_is_read_from_the_environment(monkeypatch):
    try:
        monkeypatch.delenv("MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE", raising=False)
        assert importlib.reload(swizzle_cache).MXFP8_WEIGHT_SWIZZLE_CACHE is False
        monkeypatch.setenv("MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE", "1")
        assert importlib.reload(swizzle_cache).MXFP8_WEIGHT_SWIZZLE_CACHE is True
    finally:
        monkeypatch.undo()
        importlib.reload(swizzle_cache)
