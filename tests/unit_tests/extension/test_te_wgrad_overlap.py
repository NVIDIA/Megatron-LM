# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""A TE Linear's wgrad GEMM on a side stream next to its dgrad GEMM (``te_wgrad_overlap``, which
``MCORE_DSV4_WQB_WGRAD_OVERLAP`` applies to DSv4's query up-projection, wq_b).

Every comparison runs the same microbatches through the same Megatron TE linear wrapper twice,
before ``te_wgrad_overlap.enable`` (the reference) and after it: outputs, input gradients and the
FP32 main gradient (fused wgrad accumulation; an MXFP8 primary weight's first microbatch overwrites
it) must be bit-identical, eagerly and replayed from a CUDA graph that captures all microbatches'
forward and backward, as ``cuda_graph_impl="full_iteration"`` does. A spy on TE's
``general_gemm`` records the stream and the cuBLAS workspace of every GEMM: with the overlap, the
layer's wgrad must run on the side stream with the side workspace, and its dgrad and every other
GEMM on the backward stream with TE's workspace.
"""

import contextlib
import importlib

import pytest
import torch

from megatron.core.enums import Fp8Recipe
from megatron.core.extensions import mxfp8_weight_swizzle_cache as swizzle_cache
from megatron.core.extensions import te_wgrad_overlap
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import init_method_normal
from tests.unit_tests.determinism.kernels.harness import bytes_equal
from tests.unit_tests.test_utilities import Utils

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TERowParallelLinear,
    )


def _mxfp8_available():
    if not (torch.cuda.is_available() and HAVE_TE):
        return False
    import transformer_engine.pytorch as te

    return bool(te.is_mxfp8_available())


MXFP8_AVAILABLE = _mxfp8_available()
pytestmark = [
    pytest.mark.internal,
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and HAVE_TE), reason="needs a GPU and Transformer Engine"
    ),
]
PRECISIONS = [
    "bf16",
    pytest.param(
        "mxfp8", marks=pytest.mark.skipif(not MXFP8_AVAILABLE, reason="MXFP8 needs SM10x")
    ),
]

MICROBATCHES = 3
TOKENS = 4096  # DSv4.1's tokens per rank and microbatch at 64K and CP16


@pytest.fixture(autouse=True)
def model_parallel(monkeypatch):
    """One rank, deterministic GEMM algorithms, TE's module functions restored afterwards."""
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    linear_module = importlib.import_module(te_wgrad_overlap._TE_LINEAR_MODULE)
    # Records the current functions, so that teardown removes the wrappers tests install.
    monkeypatch.setattr(linear_module, "general_gemm", linear_module.general_gemm)
    for name in swizzle_cache._TE_MODULES:
        module = importlib.import_module(name)
        monkeypatch.setattr(module, "quantize_weight", module.quantize_weight)
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    yield
    Utils.destroy_model_parallel()


class _GemmSpy:
    """Records TE Linear GEMMs: (layout, rows of the given output buffer or None, stream,
    pointer of the cuBLAS workspace general_gemm fetches). A wgrad into main_grad has the
    layer's output features as rows."""

    def __init__(self):
        self.calls = []

    def install(self):
        linear_module = importlib.import_module(te_wgrad_overlap._TE_LINEAR_MODULE)
        gemm_module = importlib.import_module(te_wgrad_overlap._TE_GEMM_MODULE)
        general_gemm = linear_module.general_gemm

        def spy(A, B, *args, **kwargs):
            device = torch.cuda.current_device()
            workspace = gemm_module.get_cublas_workspace(device, False, False)
            out = kwargs.get("out")
            self.calls.append(
                (
                    kwargs.get("layout", "TN"),
                    out.shape[0] if isinstance(out, torch.Tensor) else None,
                    torch.cuda.current_stream(),
                    workspace.data_ptr(),
                )
            )
            return general_gemm(A, B, *args, **kwargs)

        linear_module.general_gemm = spy


@pytest.fixture
def gemm_spy():
    spy = _GemmSpy()
    spy.install()
    return spy


@contextlib.contextmanager
def _swizzle_cache(on: bool):
    saved = swizzle_cache.MXFP8_WEIGHT_SWIZZLE_CACHE
    swizzle_cache.MXFP8_WEIGHT_SWIZZLE_CACHE = on
    try:
        yield
    finally:
        swizzle_cache.MXFP8_WEIGHT_SWIZZLE_CACHE = saved


def _config(precision, **overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=1024,
        num_attention_heads=8,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=True,
    )
    if precision == "mxfp8":
        kwargs.update(fp8="e4m3", fp8_recipe=Fp8Recipe.mxfp8, fp8_param=True)
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _build(kind, config, in_features, out_features):
    """A Megatron TE linear wrapper as DSv4.1 attention builds wq_b (column) and wo_b (row)."""
    init_method = init_method_normal(0.02)
    with get_fp8_context(config, 0, is_init=True):
        if kind == "column":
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
        else:
            assert kind == "row"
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
    module = module.cuda()
    if config.gradient_accumulation_fusion:
        module.weight.main_grad = torch.zeros(
            module.weight.shape, dtype=torch.float32, device="cuda"
        )
        module.weight.grad_added_to_main_grad = False
    return module


def _make_data(in_features, out_features, microbatches=MICROBATCHES, tokens=TOKENS):
    generator = torch.Generator(device="cuda").manual_seed(2026)

    def randn(*shape, std=1.0):
        values = torch.randn(*shape, device="cuda", generator=generator, dtype=torch.float32)
        return (values * std).to(torch.bfloat16)

    return [
        (randn(tokens, in_features), randn(tokens, out_features, std=1e-3))
        for _ in range(microbatches)
    ]


def _run(modules, data):
    """Microbatches through ``modules`` in sequence, the first flagged as a step's first.

    Returns per microbatch the output, the input gradient, copies of the FP32 main gradients of
    the weights with fused wgrad accumulation and the microbatch's gradients of the others.
    """
    for module in modules:
        module.is_first_microbatch = True
        if hasattr(module.weight, "main_grad"):
            module.weight.main_grad.zero_()
    fused = [m.weight for m in modules if hasattr(m.weight, "main_grad")]
    unfused = [m.weight for m in modules if not hasattr(m.weight, "main_grad")]
    results = []
    for x, grad_output in data:
        x = x.detach().clone().requires_grad_(True)
        out = x
        for module in modules:
            with get_fp8_context(module.config):
                out, _ = module(out)
        # Fused weights get their gradient in main_grad; the others return it.
        input_grad, *weight_grads = torch.autograd.grad(out, [x] + unfused, grad_output)
        results.append(
            [out.detach().clone(), input_grad.clone()]
            + [w.main_grad.clone() for w in fused]
            + [g.clone() for g in weight_grads]
        )
    torch.cuda.synchronize()
    return results


def _assert_bit_identical(reference, actual, what):
    assert len(reference) == len(actual)
    for microbatch, (expected_tensors, actual_tensors) in enumerate(zip(reference, actual)):
        assert len(expected_tensors) == len(actual_tensors)
        for slot, (expected, got) in enumerate(zip(expected_tensors, actual_tensors)):
            assert bytes_equal(expected, got), (
                f"{what}: microbatch {microbatch} tensor {slot} (0 = output, 1 = input gradient, "
                "then weight gradients) differs with the wgrad on the side stream"
            )


def _side(device=None):
    index = torch.cuda.current_device() if device is None else device
    return te_wgrad_overlap._SIDE_STREAMS[index], te_wgrad_overlap._SIDE_WORKSPACES[index]


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize(
    "kind,in_features,out_features",
    [
        # DSv4.1's wq_b at a quarter of its 32768 output features (same K-heavy dgrad).
        ("column", 1280, 8192),
        # An output projection with odd tile counts.
        ("row", 2048, 1056),
    ],
)
@pytest.mark.parametrize("swizzle", [False, True])
def test_matches_sequential_backward(precision, kind, in_features, out_features, swizzle, gemm_spy):
    if swizzle and precision != "mxfp8":
        pytest.skip("the swizzle cache applies to MXFP8 primary weights only")
    config = _config(precision)
    with _swizzle_cache(swizzle):
        module = _build(kind, config, in_features, out_features)
        data = _make_data(in_features, out_features)
        reference = _run([module], data)
        main = torch.cuda.current_stream()
        assert all(stream == main for _, _, stream, _ in gemm_spy.calls)

        assert te_wgrad_overlap.enable(module)
        assert getattr(module, te_wgrad_overlap.ENABLED_ATTR) is not None
        side, side_workspace = _side()
        gemm_spy.calls.clear()
        actual = _run([module], data)
    _assert_bit_identical(reference, actual, f"{precision} {kind} swizzle={swizzle}")
    assert te_wgrad_overlap._current_scope() is None

    # Per microbatch: forward (TN) on the main stream, dgrad (NN) on the main stream with TE's
    # workspace, then the wgrad (NT) on the side stream with the side workspace.
    layouts = [layout for layout, _, _, _ in gemm_spy.calls]
    assert layouts == ["TN", "NN", "NT"] * MICROBATCHES
    for layout, _, stream, workspace in gemm_spy.calls:
        if layout == "NT":
            assert stream == side and workspace == side_workspace.data_ptr()
        else:
            assert stream == main and workspace != side_workspace.data_ptr()


def test_scope_covers_only_the_opted_in_layer(gemm_spy):
    """Of two stacked layers only the opted-in one moves its wgrad; the scope closes after it."""
    config = _config("mxfp8" if MXFP8_AVAILABLE else "bf16")
    first = _build("column", config, 1280, 8192)  # opted in
    second = _build("row", config, 8192, 1024)
    data = _make_data(1280, 1024)
    reference = _run([first, second], data)
    assert te_wgrad_overlap.enable(first)
    side, _ = _side()
    gemm_spy.calls.clear()
    actual = _run([first, second], data)
    _assert_bit_identical(reference, actual, "two layers")
    assert te_wgrad_overlap._current_scope() is None
    main = torch.cuda.current_stream()
    for layout, out_features, stream, _ in gemm_spy.calls:
        on_side = layout == "NT" and out_features == 8192
        assert (stream == side) == on_side, (layout, out_features)
    assert sum(1 for layout, f, _, _ in gemm_spy.calls if layout == "NT" and f == 8192) == (
        MICROBATCHES
    )
    assert all(stream in (main, side) for _, _, stream, _ in gemm_spy.calls)


@pytest.mark.parametrize("precision", PRECISIONS)
def test_unfused_wgrad_stays_on_the_backward_stream(precision, gemm_spy):
    """Without fused main_grad accumulation the wgrad allocates its output: no overlap."""
    config = _config(precision, gradient_accumulation_fusion=False)
    module = _build("column", config, 1280, 4096)
    data = _make_data(1280, 4096)
    reference = _run([module], data)
    assert te_wgrad_overlap.enable(module)
    gemm_spy.calls.clear()
    actual = _run([module], data)
    _assert_bit_identical(reference, actual, f"{precision} unfused")
    main = torch.cuda.current_stream()
    assert gemm_spy.calls and all(stream == main for _, _, stream, _ in gemm_spy.calls)


@pytest.mark.parametrize("precision", PRECISIONS)
def test_full_iteration_cuda_graph(precision, gemm_spy, monkeypatch):
    """All microbatches' forward and backward in one CUDA graph, captured before and after
    ``enable``; the replays match bit for bit, for new inputs copied into the static buffers."""
    if precision == "mxfp8":
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        # TE's per-layer graphs would hand the forward a device skip flag instead.
        monkeypatch.setattr(
            FP8GlobalStateManager.quantization_state, "skip_fp8_weight_update_tensor", None
        )
    config = _config(precision)
    module = _build("column", config, 1280, 8192)
    weight = module.weight
    data = _make_data(1280, 8192)
    static_inputs = [x.detach().clone().requires_grad_(True) for x, _ in data]
    static_grad_outputs = [grad_output.clone() for _, grad_output in data]

    def iteration(inputs):
        module.is_first_microbatch = True
        outputs, input_grads = [], []
        for x, grad_output in zip(inputs, static_grad_outputs):
            with get_fp8_context(config):
                out, _ = module(x)
            (input_grad,) = torch.autograd.grad(out, x, grad_output)
            outputs.append(out)
            input_grads.append(input_grad)
        return outputs + input_grads

    def capture():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                iteration([x.detach().clone().requires_grad_(True) for x in static_inputs])
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        gemm_spy.calls.clear()
        with torch.cuda.graph(graph):
            outputs = iteration(static_inputs)
        torch.cuda.synchronize()
        return graph, outputs, list(gemm_spy.calls)

    reference_graph, reference_outputs, reference_calls = capture()
    assert te_wgrad_overlap.enable(module)
    side, side_workspace = _side()
    overlap_graph, overlap_outputs, overlap_calls = capture()
    assert te_wgrad_overlap._current_scope() is None
    assert [c[0] for c in reference_calls] == ["TN", "NN", "NT"] * MICROBATCHES
    assert [c[0] for c in overlap_calls] == ["TN", "NN", "NT"] * MICROBATCHES
    assert all(c[2] != side for c in reference_calls)
    for layout, _, stream, workspace in overlap_calls:
        assert (stream == side) == (layout == "NT")
        assert (workspace == side_workspace.data_ptr()) == (layout == "NT")

    for replay, scale in enumerate((1.0, 0.5, 4.0)):
        with torch.no_grad():
            for (x, grad_output), static_x, static_grad_output in zip(
                data, static_inputs, static_grad_outputs
            ):
                static_x.copy_(x * scale)
                static_grad_output.copy_(grad_output.roll(replay, dims=0))
        # A BF16 weight's first microbatch accumulates into main_grad (an MXFP8 primary
        # weight's overwrites it), so each replay starts from zero.
        weight.main_grad.zero_()
        reference_graph.replay()
        expected = [t.clone() for t in reference_outputs] + [weight.main_grad.clone()]
        weight.main_grad.zero_()
        overlap_graph.replay()
        actual = [t.clone() for t in overlap_outputs] + [weight.main_grad.clone()]
        torch.cuda.synchronize()
        for slot, (want, got) in enumerate(zip(expected, actual)):
            assert bytes_equal(want, got), f"replay {replay}: graph output {slot} differs"


def test_enable_leaves_unsupported_layers_unchanged():
    assert not te_wgrad_overlap.enable(torch.nn.Linear(16, 16).cuda())
    config = _config("bf16")
    module = _build("column", config, 256, 512)
    # A delayed wgrad runs outside the layer's backward (backward_dw).
    config.delay_wgrad_compute = True
    assert not te_wgrad_overlap.enable(module)
    assert getattr(module, te_wgrad_overlap.ENABLED_ATTR, None) is None
    config.delay_wgrad_compute = False
    config.batch_invariant_mode = True
    assert not te_wgrad_overlap.enable(module)
    config.batch_invariant_mode = False
    assert te_wgrad_overlap.enable(module)
