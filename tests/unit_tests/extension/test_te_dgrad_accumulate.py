# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""A TE Linear's input-gradient add folded into its dgrad GEMM (``te_dgrad_accumulate``, which
``MCORE_DSV4_WQA_DGRAD_ACCUMULATE`` applies to DSv4's Q down-projection, wq_a).

The module under test reads its input x as DSv4 attention does: first the Q down-projection
(a Megatron ``TELinear``), then the other readers: the KV projection over [halo rows; x]
(``torch.cat``, so x's gradient from it is a row view of the KV dgrad), an elementwise reader
in the CSA compressor's place (a masked copy scaled by a vector with -0.0 entries, so the other
readers' gradient sum holds signed zeros), and, in one case, a reader whose gradient comes back as
a broadcast (stride-0) view, which the GEMM cannot write into. Each case runs the same microbatches without routing (the
reference: autograd adds wq_a's dgrad to the other readers' sum) and with
``route_input_gradient`` (wq_a's dgrad GEMM accumulates into that sum, cuBLASLt beta = 1):
outputs, the input and halo gradients and the FP32 main_grads (fused wgrad accumulation) must be
bit-identical (``bytes_equal``: -0.0 differs from +0.0), eagerly and replayed from one CUDA graph
over all microbatches' forward and backward (as ``cuda_graph_impl="full_iteration"``). The
fallbacks (a GEMM the wrapper may not redirect, a sum that cannot be written in place, no other
gradient) and the stacking with ``te_wgrad_overlap``'s wrapper give the same bits.
"""

import importlib

import pytest
import torch

from megatron.core.enums import Fp8Recipe
from megatron.core.extensions import te_dgrad_accumulate, te_wgrad_overlap
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import init_method_normal
from tests.unit_tests.determinism.kernels.harness import bytes_equal
from tests.unit_tests.test_utilities import Utils

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import TELinear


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
_NEEDS_MXFP8 = pytest.mark.skipif(not MXFP8_AVAILABLE, reason="MXFP8 needs SM10x")
# bf16; MXFP8 with BF16 weights quantized per step; MXFP8 primary weights (--fp8-param-gather).
PRECISIONS = [
    "bf16",
    pytest.param("mxfp8", marks=_NEEDS_MXFP8),
    pytest.param("mxfp8-params", marks=_NEEDS_MXFP8),
]
MICROBATCHES = 2
# (tokens, hidden, q_lora_rank, KV width, halo rows): DSv4.1's per-rank proxy shape and a small one.
PROXY = (4096, 5120, 1280, 512, 128)
SMALL = (512, 256, 128, 64, 32)


@pytest.fixture(autouse=True)
def model_parallel(monkeypatch):
    """One rank, deterministic GEMM algorithms, TE's general_gemm restored afterwards."""
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    linear_module = importlib.import_module(te_dgrad_accumulate._TE_LINEAR_MODULE)
    # Records the current function, so that teardown removes the wrappers tests install.
    monkeypatch.setattr(linear_module, "general_gemm", linear_module.general_gemm)
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    yield
    Utils.destroy_model_parallel()


def _config(precision):
    kwargs = dict(
        num_layers=1,
        hidden_size=1024,
        num_attention_heads=8,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=True,
    )
    if precision.startswith("mxfp8"):
        kwargs.update(fp8="e4m3", fp8_recipe=Fp8Recipe.mxfp8)
        kwargs["fp8_param"] = precision == "mxfp8-params"
    return TransformerConfig(**kwargs)


def _linear(config, in_features, out_features):
    """A Megatron TELinear as DSv4 attention builds wq_a (duplicated, no bias), FP32 main_grad."""
    with get_fp8_context(config, 0, is_init=True):
        module = TELinear(
            in_features,
            out_features,
            parallel_mode="duplicated",
            config=config,
            init_method=init_method_normal(0.02),
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            is_expert=False,
            tp_group=None,
        ).cuda()
    module.weight.main_grad = torch.zeros(module.weight.shape, dtype=torch.float32, device="cuda")
    module.weight.grad_added_to_main_grad = False
    return module


class _AttentionInput(torch.nn.Module):
    """x read by wq_a first, then by the other readers (see the module docstring)."""

    def __init__(self, config, shape, readers):
        super().__init__()
        tokens, hidden, q_rank, kv_width, halo = shape
        self.config = config
        self.readers = readers
        self.halo = halo
        self.wq_a = _linear(config, hidden, q_rank)
        self.wkv = _linear(config, hidden, kv_width) if "kv" in readers else None
        generator = torch.Generator(device="cuda").manual_seed(31)
        scale = torch.randn(hidden, device="cuda", generator=generator).to(torch.bfloat16)
        scale[::7] = -0.0
        scale[3::11] = 0.0
        self.register_buffer("scale", scale)
        self.route = False

    def forward(self, x, halo_rows, mask):
        with get_fp8_context(self.config):
            q, _ = self.wq_a(x)
        others = x
        if self.route:
            others, q = te_dgrad_accumulate.route_input_gradient(x, q)
        outputs = [q]
        if self.wkv is not None:
            with get_fp8_context(self.config):
                kv, _ = self.wkv(torch.cat((halo_rows, others)))
            outputs.append(kv)
        if "elementwise" in self.readers:
            outputs.append(others.masked_fill(mask, 0.0) * self.scale)
        if "broadcast" in self.readers:
            # Row sums: their gradient is the output gradient expanded over the hidden dimension.
            outputs.append(others.sum(-1))
        return outputs


def _make_data(module, shape, microbatches=MICROBATCHES, zero_q_rows=True):
    tokens, hidden, q_rank, kv_width, halo = shape
    generator = torch.Generator(device="cuda").manual_seed(2026)

    def randn(*size, std=1.0):
        values = torch.randn(*size, device="cuda", generator=generator, dtype=torch.float32)
        return (values * std).to(torch.bfloat16)

    data = []
    for _ in range(microbatches):
        x = randn(tokens, 1, hidden)
        halo_rows = randn(halo, 1, hidden)
        mask = torch.zeros(tokens, 1, 1, dtype=torch.bool, device="cuda")
        mask[5::9] = True  # padding rows: the compressor's masked copy gives them +0.0
        with torch.no_grad():
            outputs = module(x, halo_rows, mask)
        grads = [randn(*o.shape, std=1e-2) for o in outputs]
        if zero_q_rows:
            grads[0][::6] = 0.0  # zero rows of wq_a's dgrad
        data.append((x, halo_rows, mask, grads))
    return data


def _run(module, data):
    """The microbatches through ``module``, the first flagged as a step's first. Returns per
    microbatch the outputs, x's and the halo rows' gradients and copies of the main_grads."""
    linears = [m for m in (module.wq_a, module.wkv) if m is not None]
    for linear in linears:
        linear.is_first_microbatch = True
        linear.weight.main_grad.zero_()
    results = []
    for x, halo_rows, mask, grads in data:
        x = x.detach().clone().requires_grad_(True)
        halo_rows = halo_rows.detach().clone().requires_grad_(True)
        outputs = module(x, halo_rows, mask)
        torch.autograd.backward(outputs, grads)
        results.append(
            [o.detach().clone() for o in outputs]
            + [x.grad.clone()]
            + ([halo_rows.grad.clone()] if halo_rows.grad is not None else [])
            + [linear.weight.main_grad.clone() for linear in linears]
        )
    torch.cuda.synchronize()
    return results


def _assert_bit_identical(reference, actual, what):
    assert len(reference) == len(actual)
    for microbatch, (expected_tensors, actual_tensors) in enumerate(zip(reference, actual)):
        assert len(expected_tensors) == len(actual_tensors)
        for slot, (expected, got) in enumerate(zip(expected_tensors, actual_tensors)):
            assert bytes_equal(expected, got), (
                f"{what}: microbatch {microbatch} tensor {slot} (outputs, then the input and halo "
                "gradients, then main_grads) differs with the routed input gradient"
            )


def _stats():
    return dict(te_dgrad_accumulate.STATS)


def _delta(before):
    return {key: te_dgrad_accumulate.STATS[key] - before[key] for key in before}


def _signed_zeros(tensor):
    return int(((tensor == 0) & torch.signbit(tensor)).sum())


def test_switch_is_off_by_default(monkeypatch):
    """Unset, MCORE_DSV4_WQA_DGRAD_ACCUMULATE keeps the default path."""
    from megatron.core.env_flags import env_flag

    monkeypatch.delenv("MCORE_DSV4_WQA_DGRAD_ACCUMULATE", raising=False)
    assert env_flag("MCORE_DSV4_WQA_DGRAD_ACCUMULATE", False) is False
    monkeypatch.setenv("MCORE_DSV4_WQA_DGRAD_ACCUMULATE", "1")
    assert env_flag("MCORE_DSV4_WQA_DGRAD_ACCUMULATE", False) is True


def test_route_leaves_other_producers_unchanged():
    """Only the output of a TE Linear node on x, with gradients on and the wrapper installed,
    is routed; anything else comes back unchanged."""
    config = _config("bf16")
    linear = _linear(config, 256, 128)
    x = torch.randn(64, 1, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    torch_linear = torch.nn.Linear(256, 128, device="cuda", dtype=torch.bfloat16)
    y = torch_linear(x)
    routed = te_dgrad_accumulate.route_input_gradient(x, y)
    assert routed[0] is x and routed[1] is y
    # A TE Linear, but the wrapper is not installed yet.
    y, _ = linear(x)
    routed = te_dgrad_accumulate.route_input_gradient(x, y)
    assert routed[0] is x and routed[1] is y
    assert not te_dgrad_accumulate.enable(torch_linear)
    assert te_dgrad_accumulate.enable(linear)
    with torch.no_grad():
        y, _ = linear(x)
    routed = te_dgrad_accumulate.route_input_gradient(x, y)
    assert routed[0] is x and routed[1] is y
    y, _ = linear(x)
    other = x.detach().requires_grad_(True)  # not y's input
    routed = te_dgrad_accumulate.route_input_gradient(other, y)
    assert routed[0] is other and routed[1] is y
    before = _stats()
    x_others, y_out = te_dgrad_accumulate.route_input_gradient(x, y)
    assert x_others is not x and y_out is not y
    assert x_others.data_ptr() == x.data_ptr() and y_out.data_ptr() == y.data_ptr()
    assert _delta(before)["routed"] == 1


@pytest.mark.parametrize(
    "parallel_mode,tp_size,sequence_parallel",
    [("column", 2, False), ("column", 2, True), ("column", 1, True)],
)
def test_column_parallel_linear_is_not_opted_in(parallel_mode, tp_size, sequence_parallel):
    """A column-parallel Linear reduces its dgrad across tensor-parallel ranks after the GEMM,
    so enable() leaves it unchanged (the other readers' sum must not be reduced with it)."""
    linear = _linear(_config("bf16"), 256, 128)
    original = (linear.parallel_mode, linear.tp_size, linear.sequence_parallel)
    assert original[0] != "column"  # wq_a's duplicated Linear
    linear.parallel_mode = parallel_mode
    linear.tp_size = tp_size
    linear.sequence_parallel = sequence_parallel
    assert not te_dgrad_accumulate.enable(linear)
    assert not getattr(linear, te_dgrad_accumulate.ENABLED_ATTR, False)
    linear.parallel_mode, linear.tp_size, linear.sequence_parallel = original
    assert te_dgrad_accumulate.enable(linear)


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize(
    "shape,readers",
    [
        (PROXY, ("kv",)),
        (PROXY, ("kv", "elementwise")),
        (SMALL, ("kv", "elementwise")),
        (SMALL, ("elementwise",)),
    ],
    ids=["proxy-kv", "proxy-kv-compressor", "small-kv-compressor", "small-compressor"],
)
def test_matches_autograd_add(precision, shape, readers):
    """The routed input gradient equals autograd's add bit for bit; the GEMM took every sum."""
    config = _config(precision)
    module = _AttentionInput(config, shape, readers)
    data = _make_data(module, shape)
    reference = _run(module, data)
    assert te_dgrad_accumulate.enable(module.wq_a)
    module.route = True
    before = _stats()
    actual = _run(module, data)
    _assert_bit_identical(reference, actual, f"{precision} {readers}")
    assert _delta(before) == {
        "routed": MICROBATCHES,
        "accumulated": MICROBATCHES,
        "returned": 0,
        "added": 0,
    }
    assert te_dgrad_accumulate._current_fold() is None


@pytest.mark.parametrize("precision", PRECISIONS)
def test_signed_zeros_reach_the_accumulating_gemm(precision):
    """The other readers' sum holds -0.0 (the compressor stand-in's -0.0 scale entries), also
    in rows where wq_a's dgrad is +0.0 (its output gradient's zero rows): the accumulating GEMM
    gives autograd's bits there (-0.0 + +0.0 = +0.0) and everywhere else."""
    shape = SMALL
    config = _config(precision)
    module = _AttentionInput(config, shape, ("elementwise",))
    data = _make_data(module, shape, microbatches=1)
    x, _, mask, grads = data[0]
    # The sum the routing node hands the GEMM: here the elementwise reader's gradient alone.
    probe = x.detach().clone().requires_grad_(True)
    (probe.masked_fill(mask, 0.0) * module.scale).backward(grads[1])
    zero_rows = grads[0].reshape(grads[0].shape[0], -1).eq(0).all(-1)
    assert zero_rows.any()
    assert _signed_zeros(probe.grad[zero_rows]) > 0, "no -0.0 where the dgrad is +0.0"
    assert _signed_zeros(probe.grad[~zero_rows]) > 0, "no -0.0 where the dgrad is not zero"
    reference = _run(module, data)
    assert te_dgrad_accumulate.enable(module.wq_a)
    module.route = True
    before = _stats()
    actual = _run(module, data)
    _assert_bit_identical(reference, actual, f"{precision} signed zeros")
    assert _delta(before)["accumulated"] == 1
    # x's gradient: +0.0 where the sum's -0.0 meets the dgrad's +0.0, as autograd's add gives.
    x_grad = actual[0][2]
    minus_zero = (probe.grad == 0) & probe.grad.signbit() & zero_rows.view(-1, 1, 1)
    assert minus_zero.any()
    assert not x_grad[minus_zero].signbit().any() and not x_grad[minus_zero].any()


@pytest.mark.parametrize("precision", PRECISIONS)
def test_full_iteration_cuda_graph(precision, monkeypatch):
    """All microbatches' forward and backward in one CUDA graph with the route; the replays
    match the eager unrouted run bit for bit, for new inputs copied into the static buffers."""
    if precision.startswith("mxfp8"):
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        # TE's per-layer graphs would hand the forward a device skip flag instead.
        monkeypatch.setattr(
            FP8GlobalStateManager.quantization_state, "skip_fp8_weight_update_tensor", None
        )
    shape = SMALL
    config = _config(precision)
    module = _AttentionInput(config, shape, ("kv", "elementwise"))
    data = _make_data(module, shape)
    assert te_dgrad_accumulate.enable(module.wq_a)
    module.route = True
    static = [
        (
            x.detach().clone().requires_grad_(True),
            h.detach().clone().requires_grad_(True),
            m.clone(),
            [g.clone() for g in grads],
        )
        for x, h, m, grads in data
    ]
    linears = [module.wq_a, module.wkv]

    def iteration():
        for linear in linears:
            linear.is_first_microbatch = True
        captured = []
        for x, halo_rows, mask, grads in static:
            x.grad = halo_rows.grad = None
            outputs = module(x, halo_rows, mask)
            input_grads = torch.autograd.grad(outputs, [x, halo_rows], grads)
            captured.append(list(outputs) + list(input_grads))
        return captured

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            iteration()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    before = _stats()
    with torch.cuda.graph(graph):
        captured = iteration()
    torch.cuda.synchronize()
    assert _delta(before)["accumulated"] == MICROBATCHES
    for replay, scale in enumerate((1.0, 0.5, 4.0)):
        new_data = [
            (x * scale, h * scale, m, [g.roll(replay, dims=0) for g in grads])
            for x, h, m, grads in data
        ]
        with torch.no_grad():
            for (x, h, m, grads), (sx, sh, sm, sgrads) in zip(new_data, static):
                sx.copy_(x)
                sh.copy_(h)
                sm.copy_(m)
                for g, sg in zip(grads, sgrads):
                    sg.copy_(g)
        for linear in linears:
            linear.weight.main_grad.zero_()
        graph.replay()
        torch.cuda.synchronize()
        actual = [[t.clone() for t in tensors] for tensors in captured]
        actual_main = [linear.weight.main_grad.clone() for linear in linears]
        module.route = False
        expected = _run(module, new_data)
        module.route = True
        for microbatch, (want, got) in enumerate(zip(expected, actual)):
            # _run: outputs, x grad, halo grad, main_grads; the graph: outputs, x and halo grads.
            for slot, (a, b) in enumerate(zip(want[: len(got)], got)):
                assert bytes_equal(a, b), f"replay {replay} microbatch {microbatch} slot {slot}"
        for a, b in zip(expected[-1][len(actual[-1]) :], actual_main):
            assert bytes_equal(a, b), f"replay {replay}: main_grad differs"


def test_gemm_it_may_not_redirect_falls_back_to_the_add(monkeypatch):
    """When the dgrad call cannot be redirected, the post-hook adds the sum (same bits)."""
    shape = SMALL
    config = _config("mxfp8" if MXFP8_AVAILABLE else "bf16")
    module = _AttentionInput(config, shape, ("kv", "elementwise"))
    data = _make_data(module, shape)
    reference = _run(module, data)
    assert te_dgrad_accumulate.enable(module.wq_a)
    module.route = True
    monkeypatch.setattr(te_dgrad_accumulate, "_redirectable", lambda kwargs, out: False)
    before = _stats()
    actual = _run(module, data)
    _assert_bit_identical(reference, actual, "not redirected")
    delta = _delta(before)
    assert delta["accumulated"] == 0 and delta["added"] == MICROBATCHES
    assert te_dgrad_accumulate._current_fold() is None


@pytest.mark.parametrize("precision", PRECISIONS)
def test_sum_that_cannot_be_written_in_place_goes_back_to_autograd(precision):
    """A broadcast (stride-0) sum is returned to autograd, which adds it (same bits)."""
    shape = SMALL
    config = _config(precision)
    module = _AttentionInput(config, shape, ("broadcast",))
    data = _make_data(module, shape)
    reference = _run(module, data)
    assert te_dgrad_accumulate.enable(module.wq_a)
    module.route = True
    before = _stats()
    actual = _run(module, data)
    _assert_bit_identical(reference, actual, f"{precision} broadcast reader")
    delta = _delta(before)
    assert delta["returned"] == MICROBATCHES and delta["accumulated"] == 0


def test_no_other_gradient_keeps_the_plain_dgrad():
    """Other readers whose outputs get no gradient leave nothing to accumulate into."""
    shape = SMALL
    config = _config("bf16")
    module = _AttentionInput(config, shape, ("kv",))
    data = _make_data(module, shape)
    linears = [module.wq_a, module.wkv]

    def run(route):
        module.route = route
        for linear in linears:
            linear.is_first_microbatch = True
            linear.weight.main_grad.zero_()
        results = []
        for x, halo_rows, mask, grads in data:
            x = x.detach().clone().requires_grad_(True)
            outputs = module(x, halo_rows, mask)
            # Only wq_a's output is differentiated.
            outputs[0].backward(grads[0])
            results.append([x.grad.clone(), module.wq_a.weight.main_grad.clone()])
        return results

    reference = run(False)
    assert te_dgrad_accumulate.enable(module.wq_a)
    before = _stats()
    actual = run(True)
    _assert_bit_identical(reference, actual, "no other gradient")
    delta = _delta(before)
    assert delta["routed"] == MICROBATCHES and delta["accumulated"] == 0
    assert delta["returned"] == 0 and delta["added"] == 0


@pytest.mark.parametrize("wgrad_first", [True, False])
def test_stacks_with_te_wgrad_overlap(wgrad_first):
    """te_wgrad_overlap's wrapper of the same general_gemm (here on the KV projection), installed
    before or after this one: the same bits, the overlap still on its side stream."""
    shape = SMALL
    config = _config("mxfp8" if MXFP8_AVAILABLE else "bf16")
    module = _AttentionInput(config, shape, ("kv", "elementwise"))
    data = _make_data(module, shape)
    reference = _run(module, data)
    if wgrad_first:
        assert te_wgrad_overlap.enable(module.wkv)
        assert te_dgrad_accumulate.enable(module.wq_a)
    else:
        assert te_dgrad_accumulate.enable(module.wq_a)
        assert te_wgrad_overlap.enable(module.wkv)
    linear_module = importlib.import_module(te_dgrad_accumulate._TE_LINEAR_MODULE)
    general_gemm = linear_module.general_gemm
    assert getattr(general_gemm, te_dgrad_accumulate._WRAPPER_ATTR, False)
    assert getattr(general_gemm, te_wgrad_overlap._WRAPPER_ATTR, False)
    # Enabling again installs nothing more.
    assert te_dgrad_accumulate.enable(module.wq_a) and te_wgrad_overlap.enable(module.wkv)
    assert linear_module.general_gemm is general_gemm
    module.route = True
    before = _stats()
    actual = _run(module, data)
    _assert_bit_identical(reference, actual, f"with te_wgrad_overlap (first: {wgrad_first})")
    assert _delta(before)["accumulated"] == MICROBATCHES
    assert te_wgrad_overlap._current_scope() is None
    assert te_dgrad_accumulate._current_fold() is None
