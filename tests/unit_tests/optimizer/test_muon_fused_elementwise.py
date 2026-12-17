# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fused Muon elementwise passes (``MCORE_MUON_FUSED_ELEMENTWISE``) against Emerging-Optimizers.

The fused path must be bit-identical to EO's step, not close: every comparison checks the bit
patterns of parameters and momentum buffers after several consecutive steps, run once with the
switch off (EO's step, the reference) and once on, from the same state.

* ``test_kernels_match_torch_ops``: each pass against the PyTorch operations it replaces, on
  matrices with values across the FP32 range, zeros of both signs and subnormals;
* ``test_step_matches_reference``: TensorParallelMuon steps for the proxy's matrix shapes
  (expert fc1 4608 x 5120, transposed fc2 5120 x 2304, router, mHC projection), odd and
  degenerate shapes, 3D batches, two parameter groups, every weight-decay method, Nesterov on
  and off, BF16 and FP32 Newton-Schulz, several coefficient schedules and SYRK steps;
* ``test_per_head_qkv``: per-head QKV splits, fused where the reference reshapes heads with a
  view, the reference elsewhere;
* ``test_degenerate_updates``: zero matrices (both masked_fill branches), gradients far below
  the Newton-Schulz epsilon, huge values;
* ``test_dispatch``: which parameters take the fused kernels; the others run EO's step in their
  original order;
* ``test_iterate_layout``: the prenormalized BF16 iterate has the reference's values and strides,
  so the Newton-Schulz GEMMs see identical operands;
* ``test_cuda_graph_capture``: the fused step captures in a CUDA graph and replays bit for bit.
"""

import contextlib

import pytest
import torch

from megatron.core.optimizer import emerging_optimizers as eo_mod
from megatron.core.optimizer import muon_fused, muon_step_order

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.skipif(not muon_fused.HAVE_TRITON, reason="needs Triton"),
    pytest.mark.skipif(
        not eo_mod.HAVE_EMERGING_OPTIMIZERS, reason="emerging_optimizers is not installed"
    ),
]

# The proxy's Muon matrices: routed and shared expert fc1 / fc2 (fc2 has more rows than
# columns, so Newton-Schulz runs on its transpose), output projection, router, mHC projection.
PROXY_SHAPES = [(4608, 5120), (5120, 2304), (5120, 8192), (48, 5120), (24, 20480)]
ODD_SHAPES = [(37, 7), (7, 37), (1, 5), (5, 1), (300, 4097), (1024, 1024), (129, 257)]


@pytest.fixture(autouse=True)
def _step_order_off(monkeypatch):
    """The order assertions below expect the parameter groups' order, whatever
    MCORE_MUON_STEP_REORDER is set to (its own tests: test_muon_step_order_clip_fold.py)."""
    monkeypatch.setattr(muon_step_order, "MUON_STEP_REORDER", False)


@contextlib.contextmanager
def _switch(on: bool):
    saved = muon_fused.MUON_FUSED_ELEMENTWISE
    muon_fused.MUON_FUSED_ELEMENTWISE = on
    try:
        yield
    finally:
        muon_fused.MUON_FUSED_ELEMENTWISE = saved


@pytest.fixture
def fused_calls(monkeypatch):
    """Shapes of the matrices the fused kernels orthogonalized and updated."""
    calls = []
    original = muon_fused.newton_schulz_rms_update

    def spy(param, x, **kwargs):
        calls.append(tuple(x.shape))
        return original(param, x, **kwargs)

    monkeypatch.setattr(muon_fused, "newton_schulz_rms_update", spy)
    return calls


def _bits(t):
    return t.view(torch.int32) if t.element_size() == 4 else t.view(torch.int16)


def _assert_bitwise(actual, expected, what):
    if actual is None or expected is None:
        assert actual is None and expected is None, what
        return
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, what
    differ = _bits(actual.contiguous()) != _bits(expected.contiguous())
    if differ.any():
        diff = (actual.double() - expected.double()).abs().max().item()
        raise AssertionError(
            f"{what}: {int(differ.sum())}/{actual.numel()} differ (max {diff:.3e})"
        )


def _optimizer(params, **kwargs):
    settings = dict(
        lr=2e-4,
        momentum=0.95,
        nesterov=True,
        weight_decay=0.1,
        use_decoupled_weight_decay=True,
        fp32_matmul_prec="medium",
        coefficient_type="deepseekv4",
        num_ns_steps=10,
        scale_mode="rms",
        extra_scale_factor=0.18,
    )
    settings.update(kwargs)
    return eo_mod.TensorParallelMuon(params, **settings)


def _grads(shapes, steps, seed, scales=(1e-3, 1.0, 30.0)):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return [
        [
            torch.randn(shape, device="cuda", generator=gen) * scales[step % len(scales)]
            for shape in shapes
        ]
        for step in range(steps)
    ]


def _run(fused, shapes, grads, *, groups=None, prepare=None, weight_decay_method=None, **kwargs):
    """Steps of a fresh optimizer on fresh parameters; per step (param, momentum) copies."""
    with _switch(fused):
        gen = torch.Generator(device="cuda").manual_seed(1234)
        params = [torch.nn.Parameter(torch.randn(s, device="cuda", generator=gen)) for s in shapes]
        if prepare is not None:
            prepare(params)
        if groups is None:
            # Two groups with their own learning rates, as LR overrides produce.
            half = len(params) // 2
            groups = [{"params": params[:half], "lr": 3e-3}, {"params": params[half:]}]
            groups = [g for g in groups if g["params"]]
        else:
            groups = groups(params)
        optimizer = _optimizer(groups, **kwargs)
        if weight_decay_method is not None:
            optimizer.weight_decay_method = weight_decay_method
        history = []
        for step_grads in grads:
            for param, grad in zip(params, step_grads):
                param.grad = None if grad is None else grad.clone()
            optimizer.step()
            history.append(
                [
                    (
                        param.detach().clone(),
                        (
                            optimizer.state[param]["momentum_buffer"].clone()
                            if "momentum_buffer" in optimizer.state[param]
                            else None
                        ),
                    )
                    for param in params
                ]
            )
        return history


def _compare(shapes, steps=3, seed=0, grads=None, **kwargs):
    grads = grads if grads is not None else _grads(shapes, steps, seed)
    reference = _run(False, shapes, grads, **kwargs)
    fused = _run(True, shapes, grads, **kwargs)
    for step, (ref_step, fused_step) in enumerate(zip(reference, fused)):
        for index, ((ref_p, ref_m), (fused_p, fused_m)) in enumerate(zip(ref_step, fused_step)):
            what = f"step {step} param {index} {tuple(ref_p.shape)}"
            _assert_bitwise(fused_m, ref_m, f"momentum, {what}")
            _assert_bitwise(fused_p, ref_p, f"parameter, {what}")
    return reference, fused


def _values(shape, seed, max_exponent=30):
    """FP32 values across the range: normal magnitudes 10^-e..10^e (e = ``max_exponent``),
    zeros of both signs, subnormals."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(shape, device="cuda", generator=gen)
    exponent = torch.randint(
        -max_exponent, max_exponent + 1, shape, device="cuda", generator=gen
    ).float()
    x = x * torch.pow(10.0, exponent)
    flat = x.view(-1)
    flat[::97] = 0.0
    flat[1::97] = -0.0
    flat[2::97] = 1e-40
    flat[3::97] = -3e-42
    return x


@pytest.mark.parametrize("shape", [(4608, 5120), (5120, 2304), (3, 129, 257), (37, 7)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_kernels_match_torch_ops(shape, dtype):
    """Every pass against the PyTorch operations it replaces, with the reference's scalars."""
    grad, momentum = _values(shape, 1), _values(shape, 2)
    for beta in (0.95, 0.3):
        ref_m = momentum.clone()
        ref_m.lerp_(grad, 1 - beta)
        ref_g = grad.lerp(ref_m, beta)
        m = momentum.clone()
        g = muon_fused.momentum_update(grad, m, beta, nesterov=True)
        _assert_bitwise(m, ref_m, f"momentum beta={beta}")
        _assert_bitwise(g, ref_g, f"Nesterov beta={beta}")

    # Magnitudes whose squares still sum to a finite Frobenius norm.
    x = _values(shape, 3, max_exponent=12)
    transpose = x.size(-2) > x.size(-1)
    view = x.mT if transpose else x
    norms = view.norm(2, (-2, -1), keepdim=True)
    reference = torch.nn.functional.normalize(view, p=2, dim=(-2, -1), eps=1e-15).to(dtype)
    batches = x.numel() // (x.shape[-1] * x.shape[-2])
    bits = torch.full((batches,), -1, dtype=torch.int32, device="cuda")
    out = muon_fused.prenormalize(x, norms.reshape(-1), 1e-15, dtype, bits)
    out = out.mT if transpose else out
    _assert_bitwise(out, reference, "prenormalize")
    assert out.stride() == reference.stride(), "prenormalized iterate layout"
    assert torch.equal(bits, torch.zeros_like(bits)), "absmax words not zeroed"

    iterate = _values(shape, 4).to(dtype)
    orth = iterate.to(torch.float32)
    orth = orth.mT if transpose else orth
    maximum = orth.abs().amax(dim=(-2, -1), keepdim=True)
    muon_fused.absmax(iterate, bits)
    _assert_bitwise(bits.view(torch.float32), maximum.reshape(-1), "absmax")
    normalized = orth / maximum.masked_fill(maximum == 0, 1)
    squares = muon_fused.square(iterate, bits)
    squares = squares.mT if transpose else squares
    _assert_bitwise(squares, normalized.square(), "square")
    assert squares.stride() == normalized.square().stride()
    mean = squares.mean(dim=(-2, -1), keepdim=True)
    rms = mean.sqrt()
    update = normalized / rms.masked_fill(rms == 0, 1) * 0.18

    param = _values(orth.shape, 5)
    for decay_alpha in (None, -0.1 * 2e-4):
        ref_p = param.clone()
        if decay_alpha is not None:
            ref_p.add_(ref_p, alpha=decay_alpha)
        ref_p.add_(update, alpha=-2e-4)
        fused_p = param.clone()
        muon_fused.update(
            fused_p,
            iterate,
            transpose,
            bits,
            mean.reshape(-1),
            scale=0.18,
            lr=2e-4,
            decay_alpha=decay_alpha,
        )
        _assert_bitwise(fused_p, ref_p, f"update decay={decay_alpha}")


@pytest.mark.parametrize("shapes", [PROXY_SHAPES, ODD_SHAPES], ids=["proxy", "odd"])
def test_step_matches_reference(shapes, fused_calls):
    """The recipe's settings: Nesterov 0.95, decoupled weight decay 0.1, DeepSeek-V4
    coefficients with 10 BF16 Newton-Schulz steps, RMS scaling to 0.18."""
    _compare(shapes, steps=4)
    assert len(fused_calls) == 4 * len(shapes)


@pytest.mark.parametrize(
    "settings",
    [
        dict(nesterov=False),
        dict(weight_decay=0.0),
        dict(weight_decay_method="independent"),
        dict(weight_decay_method="palm"),
        dict(fp32_matmul_prec="highest", coefficient_type="quintic", num_ns_steps=5),
        dict(fp32_matmul_prec="high", coefficient_type="polar_express", num_ns_steps=8),
        dict(coefficient_type="cubic5", num_ns_steps=5),
        dict(momentum=0.3, extra_scale_factor=1.0),
        dict(use_syrk=True),
    ],
    ids=lambda s: ",".join(f"{k}={v}" for k, v in s.items()),
)
def test_step_settings(settings, fused_calls):
    """Other optimizer settings the fused path covers (momentum below 0.5 takes the other
    lerp formula; FP32 Newton-Schulz keeps an FP32 iterate)."""
    if settings.get("use_syrk"):
        from megatron.core.optimizer.emerging_optimizers import _SYRK_MIN_EO_VERSION
        from megatron.core.utils import is_emerging_optimizers_min_version

        if not is_emerging_optimizers_min_version(_SYRK_MIN_EO_VERSION):
            pytest.skip("SYRK Newton-Schulz needs a newer emerging_optimizers")
        # SYRK autotunes every new shape (minutes): two shapes, one batched.
        shapes = [(256, 512), (512, 256), (2, 128, 64)]
    else:
        shapes = [(512, 384), (384, 512), (2, 96, 64), (2, 64, 96), (37, 7)]
    _compare(shapes, steps=3, **settings)
    assert len(fused_calls) == 3 * len(shapes)


def test_3d_batches(fused_calls):
    """3D parameters orthogonalize per matrix (batched Newton-Schulz, per-matrix norms, maxima
    and means), transposed or not."""
    _compare([(8, 256, 64), (8, 64, 256), (1, 300, 40), (5, 1, 9)], steps=3)
    assert fused_calls == [(8, 256, 64), (8, 64, 256), (1, 300, 40), (5, 1, 9)] * 3


def _qkv(split_shapes):
    def prepare(params):
        for param, shapes in zip(params, split_shapes):
            if shapes is not None:
                param.is_qkv = True
                param.qkv_split_shapes = shapes

    return prepare


def test_per_head_qkv(fused_calls):
    """Per-head splits of uniform heads reshape with a view and take the fused path (also a
    single transposed head); uneven heads and projection splits take the reference."""
    shapes = [(64 * 32, 160), (512, 2560), (96, 64), (4 * 64, 80), (3 * 32 + 16, 64)]
    splits = [[32] * 64, [512], [96], [64] * 4, [32, 32, 32, 16]]
    kwargs = dict(
        split_qkv=True,
        split_qkv_per_head=True,
        is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
        prepare=_qkv(splits),
    )
    _compare(shapes, steps=3, **kwargs)
    assert fused_calls == [(64, 32, 160), (1, 512, 2560), (1, 96, 64), (4, 64, 80)] * 3

    fused_calls.clear()
    kwargs.update(split_qkv_per_head=False, qkv_split_shapes=[16, 16, 32])
    _compare([(64, 96), (128, 96)], steps=2, **{**kwargs, "prepare": _qkv([None, [16, 16, 32]])})
    assert fused_calls == [(64, 96)] * 2


def test_per_head_qkv_reference_error():
    """Several transposed heads cannot be viewed back by the reference; the fused path leaves
    that to the reference, which raises with the switch on as well."""
    kwargs = dict(
        split_qkv=True,
        split_qkv_per_head=True,
        is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
        prepare=_qkv([[64, 64]]),
    )
    grads = _grads([(128, 32)], 1, 0)
    for fused in (False, True):
        with pytest.raises(RuntimeError):
            _run(fused, [(128, 32)], grads, **kwargs)


def test_degenerate_updates(fused_calls):
    """Zero gradients and momentum (a == 0 and r == 0 take masked_fill's 1), gradients whose
    norm is below the Newton-Schulz epsilon, a matrix that is zero after the first step, huge
    values."""
    shapes = [(64, 48), (48, 64), (300, 17), (8, 8)]
    zero = [torch.zeros(s, device="cuda") for s in shapes]
    tiny = [torch.full(s, 1e-38, device="cuda") for s in shapes]
    huge = _grads(shapes, 1, 3, scales=(1e17,))[0]
    _compare(shapes, grads=[zero, zero, tiny, huge, zero])
    # A momentum of zero and a nonzero gradient in the same matrix at different steps.
    mixed = _grads(shapes, 4, 7)
    mixed[1][0] = torch.zeros(shapes[0], device="cuda")
    _compare(shapes, grads=mixed)


def test_dispatch(fused_calls, monkeypatch):
    """Ineligible parameters run EO's step on a one-parameter group, in their original order;
    a parameter without a gradient is skipped as by EO."""
    order = []
    original = eo_mod.OrthogonalizedOptimizer.step

    def reference_step(self, closure=None):
        order.extend(tuple(p.shape) for group in self.param_groups for p in group["params"])
        return original(self, closure)

    monkeypatch.setattr(eo_mod.OrthogonalizedOptimizer, "step", reference_step)
    shapes = [(64, 48), (32, 16), (48, 64), (16, 8), (24, 40)]
    grads = _grads(shapes, 2, 0)
    for step_grads in grads:
        step_grads[3] = step_grads[3].t().contiguous().t()  # non-contiguous: reference
        step_grads[4] = None
    reference = _run(False, shapes, grads)
    order.clear()

    def prepare(params):
        params[1].is_qkv = True
        params[1].qkv_split_shapes = [8, 8]

    fused = _run(
        True,
        shapes,
        grads,
        prepare=prepare,
        split_qkv=True,
        is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
        qkv_split_shapes=[8, 8],
    )
    assert fused_calls == [(64, 48), (48, 64)] * 2
    assert order == [(32, 16), (16, 8)] * 2
    # The projection-split parameter and the non-contiguous gradient change the reference's
    # result only through the reference itself; compare the plain matrices.
    for ref_step, fused_step in zip(reference, fused):
        for index in (0, 2, 4):
            _assert_bitwise(fused_step[index][0], ref_step[index][0], f"param {index}")
            _assert_bitwise(fused_step[index][1], ref_step[index][1], f"momentum {index}")

    # L2 weight decay modifies the gradient before the momentum update: reference.
    fused_calls.clear()
    _compare([(64, 48)], steps=2, weight_decay_method="l2")
    assert not fused_calls

    # A weight-update hook or an overridden orthogonalize: reference.
    class Custom(eo_mod.TensorParallelMuon):
        def orthogonalize(self, p, grad, **kwargs):
            return super().orthogonalize(p, grad, **kwargs)

    with _switch(True):
        param = torch.nn.Parameter(torch.randn(64, 48, device="cuda"))
        param.grad = torch.randn(64, 48, device="cuda")
        Custom([param], scale_mode="rms", extra_scale_factor=0.18).step()
    assert not fused_calls

    # Spectral scaling: reference.
    _compare([(64, 48)], steps=1, scale_mode="spectral", extra_scale_factor=1.0)
    assert not fused_calls


def test_iterate_layout():
    """The prenormalized iterate equals the reference's ``F.normalize(x).to(bf16)`` in values
    and strides for a transposed matrix and a transposed batch, so the first Newton-Schulz
    GEMMs (whose kernel choice depends on the operand layouts) see identical operands."""
    for shape in [(512, 256), (4, 96, 32)]:
        x = torch.randn(shape, device="cuda")
        view = x.mT
        reference = torch.nn.functional.normalize(view, p=2, dim=(-2, -1), eps=1e-15)
        reference = reference.to(torch.bfloat16)
        bits = torch.empty(x.numel() // (shape[-1] * shape[-2]), dtype=torch.int32, device="cuda")
        norms = view.norm(2, (-2, -1), keepdim=True).reshape(-1)
        fused = muon_fused.prenormalize(x, norms, 1e-15, torch.bfloat16, bits).mT
        assert fused.stride() == reference.stride()
        _assert_bitwise(fused, reference, f"iterate {shape}")
        _assert_bitwise(fused @ fused.mT, reference @ reference.mT, f"first GEMM {shape}")


def test_cuda_graph_capture():
    """The fused step has no host synchronization: it captures in a CUDA graph and two replays
    reproduce two eager steps bit for bit."""
    shapes = [(256, 192), (192, 256)]
    grads = _grads(shapes, 1, 5)[0]

    def make():
        gen = torch.Generator(device="cuda").manual_seed(9)
        params = [torch.nn.Parameter(torch.randn(s, device="cuda", generator=gen)) for s in shapes]
        for param, grad in zip(params, grads):
            param.grad = grad.clone()
        return params, _optimizer(params)

    with _switch(True):
        eager_params, eager = make()
        for _ in range(3):
            eager.step()

        params, optimizer = make()
        optimizer.step()  # Compiles the kernels and creates the momentum buffers.
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            optimizer.step()
        torch.cuda.current_stream().wait_stream(stream)
        for _ in range(2):
            graph.replay()
        torch.cuda.synchronize()
    for got, expected in zip(params, eager_params):
        _assert_bitwise(got.detach(), expected.detach(), "graph replay")
        _assert_bitwise(
            optimizer.state[got]["momentum_buffer"],
            eager.state[expected]["momentum_buffer"],
            "momentum",
        )


def test_switch_default_off(monkeypatch):
    """Off unless MCORE_MUON_FUSED_ELEMENTWISE is set, and then the reference step runs."""
    import os

    if "MCORE_MUON_FUSED_ELEMENTWISE" not in os.environ:
        assert muon_fused.MUON_FUSED_ELEMENTWISE is False
    from megatron.core.env_flags import env_flag

    monkeypatch.setenv("MCORE_MUON_FUSED_ELEMENTWISE", "1")
    assert env_flag("MCORE_MUON_FUSED_ELEMENTWISE", False) is True
    monkeypatch.setenv("MCORE_MUON_FUSED_ELEMENTWISE", "maybe")
    with pytest.raises(ValueError):
        env_flag("MCORE_MUON_FUSED_ELEMENTWISE", False)
