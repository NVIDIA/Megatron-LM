# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Kernel and API contracts of the fused wide-residual shortcut seams.

One FP64 reference for the forward and every gradient; schedules, validation, configs,
checkpoint replay scopes, and the MXFP8 handoff to Transformer Engine (real GTP sharding under
``torchrun --nproc-per-node 2 -m pytest <this file> -k gtp``). Poisoned CUDA-graph replay and
the interval replay kernel live in ``tests/unit_tests/determinism/kernels/``.
"""

import gc
import itertools
import weakref
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import triton
from torch.multiprocessing.reductions import StorageWeakRef

from megatron.core.enums import Fp8Recipe
from megatron.core.fusions.wide_residual_shortcut import (
    PendingWideResidualWrites,
    backward_kernel,
    configs,
    forward_kernel,
    fused_seam,
    kernel_utils,
    replay_kernel,
)
from megatron.core.fusions.wide_residual_shortcut.residual_replay import (
    ColumnSlot,
    ReplayInterval,
    column_slot,
    install_columns,
)
from megatron.core.tensor_parallel.random import (
    CheckpointWithoutOutput,
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer import wide_residual
from megatron.core.transformer.residual_connection import ResidualStreamHandoff
from megatron.core.transformer.streamwise_residual_ops import streamwise_sigmoid_writeback
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    bytes_equal,
    clone_inputs,
)
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor
    from transformer_engine_torch import DType

    from megatron.core.extensions.transformer_engine import TELinear
except ImportError:  # BF16-only tests do not need Transformer Engine.
    te = None

# Host-only config tests run anywhere; every other test needs a GPU. Native schedules, the
# MXFP8 handoff and the fused backward (so every training round trip) need a qualified GB300.
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA shortcut fusion")
_GB300 = torch.cuda.is_available() and configs.qualified_device(torch.cuda.get_device_properties(0))
REQUIRES_FUSED_BACKWARD = pytest.mark.skipif(
    not _GB300, reason="the fused shortcut backward runs only on a qualified GB300"
)
QUALIFIED = pytest.mark.skipif(
    te is None or not _GB300, reason="qualified GB300 schedules and MXFP8 kernels"
)
F, T = False, True
BF16, F32 = torch.bfloat16, torch.float32
# (local token rows, hidden size)
NANO_SUPER_ULTRA_SHAPES = ((16384, 3072), (8192, 4096), (8192, 10240))
MX_SHAPES = [*NANO_SUPER_ULTRA_SHAPES, (2048, 2048), (2048, 16384), (16384, 2048), (6144, 12288)]
# Seams as (readers, updates): one reader, a shortcut add read twice, a single write read twice,
# a shortcut add read once (a fused block into a lone layer).
SEAMS = [(1, 1), (2, 2), (2, 1), (1, 2)]

# ---------------------------------------------------------------- shared inputs and runners


def inputs(
    streams,
    readers,
    hidden=96,
    tokens=1024,
    *,
    retention=True,
    seed=917,
    pad=2,
    updates=None,
    residual_dtype=F32,
    logit_dtype=F32,
):
    """Seeded leaves ``(residual, updates, controllers, gammas)``.

    ``updates`` defaults to one per reader; controllers carry ``pad`` unused trailing logits;
    retention=False drops the retain controller (static identity) after drawing it.
    """
    torch.manual_seed(seed)

    def leaf(*shape, dtype=F32):
        return torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)

    residual = leaf(tokens, streams * hidden, dtype=residual_dtype)
    updates = tuple(leaf(tokens, hidden, dtype=BF16) for _ in range(updates or readers))
    controllers = tuple(leaf(streams + pad, dtype=logit_dtype) for _ in range(2 + readers))
    gammas = tuple(leaf(hidden, dtype=BF16) for _ in range(readers))
    if not retention:
        controllers = (controllers[0], None, *controllers[2:])
    return residual, updates, controllers, gammas


def mx_inputs(m, h, readers, updates=None):
    """Three-stream MXFP8 handoff inputs with unpadded controllers."""
    return inputs(3, readers, h, m, seed=319, pad=0, updates=updates)


def run(raw, streams=3, epsilon=1e-5, **options):
    """Call one fused seam with the supplied replay and precision options."""
    residual, updates, controllers, gammas = raw
    options.update(num_streams=streams, epsilon=epsilon)
    shared = updates[1] if len(updates) == 2 else None
    pending = PendingWideResidualWrites(residual, updates[0], shared, *controllers[:2])
    return fused_seam(pending, tuple(controllers[2:]), tuple(gammas), **options)


def handoff(outputs, replay_interval):
    """Seam options for reader ``outputs`` as the stack wires them: a ColumnSlot per MXFP8 read,
    recorded into ``replay_interval``."""
    mxfp8_columnwise_slots = []
    for fmt in outputs:
        uses = ("bf16", "mxfp8") if fmt == "both" else (fmt,) if isinstance(fmt, str) else fmt
        mxfp8_columnwise_slots.append(ColumnSlot() if "mxfp8" in uses else None)
    return dict(
        outputs=tuple(outputs),
        mxfp8_columnwise_slots=tuple(mxfp8_columnwise_slots),
        replay_interval=replay_interval,
    )


def boundary(raw, *, mxfp8_handoff=True, replay_interval=None, previous_replay_interval=None):
    replay_interval = ReplayInterval() if replay_interval is None else replay_interval
    options = handoff(formats(len(raw[3]), mxfp8_handoff), replay_interval)
    return (
        run(raw, 3, previous_replay_interval=previous_replay_interval, **options),
        replay_interval,
    )


def backward_at_exit(interval, outputs, gradients, *, retain_graph=False):
    """Close a standalone seam at a downstream loss joining the specified output gradients."""
    loss = sum(
        out if grad is None else torch.dot(out.reshape(-1), grad.reshape(-1))
        for out, grad in zip(outputs, gradients, strict=True)
    )
    interval.close_on(loss)
    loss.backward(retain_graph=retain_graph)


def invoke(raw, quantized=False):
    """Run three streams with Megatron's [tokens, batch=1, hidden] layout (no gradients)."""
    residual, updates, controls, gammas = raw
    m, h = updates[0].shape
    raw = residual.view(m, 1, 3 * h), tuple(t.view(m, 1, h) for t in updates), controls, gammas
    return run(raw, 3, outputs=formats(len(gammas), quantized))


def formats(readers, quantized):
    """Reader output formats: a tuple passes through; True makes reader zero MXFP8 (the rest
    BF16), False every reader BF16."""
    if isinstance(quantized, tuple):
        return quantized
    return ("mxfp8" if quantized else "bf16",) + ("bf16",) * (readers - 1)


def fwd(raw, streams=3, *, mxfp8_handoff=False, **options):
    """Launch the forward kernel directly: (current, saved tape, reader operands).
    ``mxfp8_handoff`` is ``formats``' ``quantized``; ``outputs`` sets every format instead."""
    residual, updates, controllers, gammas = raw
    options = {
        "outputs": formats(len(gammas), mxfp8_handoff),
        "output_fp8_compact_scales_for_tp": None,
        "rmsnorm_epsilon": 1e-5,
        "inference": False,
        "batch_invariant": False,
        **options,
    }
    return forward_kernel.forward(
        residual,
        updates,
        *controllers[:2],
        controllers[2:],
        gammas,
        wr_num_streams=streams,
        **options,
    )


def bwd(saved, previous, dys, carry, **options):
    """Launch backward with BF16 update gradients unless a test requests other formats."""
    options = {
        "grid": "auto",
        "main_grads": None,
        "wr_update_grad_formats": None,
        "output_fp8_compact_scales_for_tp": False,
        **options,
    }
    return backward_kernel.backward(saved, previous, dys, carry, **options)


def backward_args(raw, streams=3, **options):
    """Forward, then random reader/carry gradients: (current, (saved, previous, dys, carry))."""
    current, saved, _ = fwd(raw, streams, **options)
    dys = tuple(torch.randn_like(raw[1][0]) for _ in raw[3])
    return current, (saved, raw[0], dys, torch.randn_like(current))


def buffers(outputs, *, columnwise=False):
    """Walk nested kernel outputs in order, exposing MXFP8 data and its scale bytes."""
    for tensor in outputs:
        if isinstance(tensor, tuple):
            yield from buffers(tensor, columnwise=columnwise)
        elif type(tensor) is torch.Tensor:
            yield tensor
        elif columnwise:
            if tensor is not None:  # Backward omits gradients and columns that were not requested.
                yield tensor._columnwise_data
                yield tensor._columnwise_scale_inv
        else:
            yield tensor._rowwise_data
            yield tensor._rowwise_scale_inv


def poison(tensors, integer=37):
    for tensor in tensors:
        tensor.fill_(float("nan") if tensor.dtype.is_floating_point else integer)


def poison_bytes(tensors, byte=0xA5):
    for tensor in tensors:
        tensor.view(torch.uint8).fill_(byte)


def all_bytes_equal(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        if a is None or b is None:
            assert a is b
        else:
            assert bytes_equal(a, b)


def replay_poisoned(graph, scratch, actual, expected, fill=poison):
    """Three times: poison ``scratch``, replay ``graph``, compare ``actual`` byte for byte."""
    scratch, actual = list(scratch), list(actual)
    for _ in range(3):
        fill(scratch)
        graph.replay()
        all_bytes_equal(actual, expected)


def backward_with_scratch(saved, previous, dys, carry, *, save_columns, grid):
    """Run a backward recording its CUDA allocations and last (non-warmup) kernel launch."""
    allocations, launches = [], []

    def launch(run, *args, **kwargs):
        kernel = run(*args, **kwargs)
        if not kwargs.get("warmup"):
            launches.append(kernel)
        return kernel

    with ExitStack() as stack:
        for owner, name in ((torch, "empty"), (torch, "empty_like"), (torch.Tensor, "new_empty")):

            def allocate(*args, factory=getattr(owner, name), **kwargs):
                tensor = factory(*args, **kwargs)
                if tensor.is_cuda:
                    allocations.append(tensor)
                return tensor

            stack.enter_context(patch.object(owner, name, allocate))
        for variant in backward_kernel.BACKWARD_KERNELS.values():
            stack.enter_context(patch.object(variant, "run", partial(launch, variant.run)))
        _, (columns,) = replay_kernel.replay_interval(
            previous, (saved,), prepare_columns=(save_columns,)
        )
        grads = bwd(saved, previous, dys, carry, grid=grid)
    # TE allocates column buffers in C++; include those through returned operands.
    outputs = list(buffers((grads, columns), columnwise=True))
    allocations.extend(outputs)
    allocations = list({t.untyped_storage().data_ptr(): t for t in allocations}.values())
    return SimpleNamespace(
        grads=grads, columns=columns, outputs=outputs, allocations=allocations, kernel=launches[-1]
    )


def written(current, saved, operands):
    """Every tensor a forward writes: residual, reader operands and the kernel-written tape."""
    tape = () if saved is None else (saved.coefficients, *saved.rstd)
    if saved is not None and saved.update_count == 2:
        tape += (saved.update,)
    return [current, *buffers(operands), *tape]


def forced_forward(cfg, raw, streams, **options):
    with patch.object(forward_kernel, "choose_forward_config", side_effect=lambda *a, **k: cfg):
        with torch.no_grad():
            return fwd(raw, streams, **options)


def spy(monkeypatch, owner, name, record):
    """Patch ``owner.name`` to pass each call's arguments to ``record``, then run it."""
    original = getattr(owner, name)
    monkeypatch.setattr(owner, name, lambda *a, **k: (record(*a, **k), original(*a, **k))[1])


# ---------------------------------------------------------------- the FP64 reference


def reference(raw, streams, epsilon=1e-5, coefficients=None, *, reader_dtype=BF16):
    """Compute the seam in FP64 and return its outputs and intermediate values.
    The residual is rounded to its dtype and the readers to ``reader_dtype`` (BF16 by default).

    ``mix`` is (write, retain, reads...) per stream from the logits (retain None is the static
    identity) or, as FP64 leaves, from a saved tape's ``coefficients`` table.
    """
    residual, updates, controllers, gammas = raw
    h = updates[0].shape[-1]
    if coefficients is None:
        mix = [2 * controllers[0][:streams].double().sigmoid(), None]
        if controllers[1] is not None:
            mix[1] = 1 - 0.1 * (-controllers[1][:streams].double()).sigmoid()
        mix += [read[:streams].double().sigmoid() for read in controllers[2:]]
    else:
        table = coefficients.detach().double().view(8, streams)[: 2 + len(gammas)]
        mix = [row.clone().requires_grad_() for row in table]
    u = updates[0] if len(updates) == 1 else (updates[0].float() + updates[1].float()).bfloat16()
    u, r = u.double(), residual.double().view(-1, streams, h)
    current = (r if mix[1] is None else mix[1][:, None] * r) + mix[0][:, None] * u[:, None]
    xs = [(read[:, None] * current).sum(1) for read in mix[2:]]
    readers = [
        ((x * (x.square().mean(-1, keepdim=True) + epsilon).rsqrt()) * g.double()).to(reader_dtype)
        for x, g in zip(xs, gammas)
    ]
    return (current.flatten(1).to(residual.dtype), *readers), (mix, u, current, xs)


def fp64_backward(raw, streams, dys, carry, *, epsilon=1e-5, tape=None):
    """FP64 gradients in the kernel's order (dR, du per update, write, retain or None, reads,
    gammas) for upstream ``carry``/``dys`` (None is zero), and per controller the sum of its
    absolute contributions, which bounds the error of any FP32 summation order."""
    leaf = lambda t: None if t is None else t.detach().double().requires_grad_()
    r, us, cs, gs = leaf(raw[0]), [*map(leaf, raw[1])], [*map(leaf, raw[2])], [*map(leaf, raw[3])]
    coefficients = None if tape is None else tape.coefficients
    # Low-level callers can supply FP32 dy directly. Differentiate the normalization
    # with that incoming precision, including when the public reader would be stored as BF16.
    outputs, (mix, u, current, xs) = reference(
        (r, us, cs, gs), streams, epsilon, coefficients, reader_dtype=torch.float64
    )
    upstream = [
        torch.zeros_like(o) if g is None else g.to(o.dtype) for o, g in zip(outputs, (carry, *dys))
    ]
    live = [m for m in mix if m is not None]
    targets = [r, *us, *live, *gs, current, *xs]
    grads = list(torch.autograd.grad(outputs, targets, upstream, retain_graph=True))
    dr, dus = grads.pop(0), [grads.pop(0) for _ in us]
    dmix, dgs = [grads.pop(0) for _ in live], [grads.pop(0) for _ in gs]
    if tape is not None:  # the saved update is the shortcut add's sum
        dus = dus * tape.update_count
    total, dxs = grads[0], grads[1:]
    with torch.no_grad():
        terms = [total * u[:, None], total * r.view_as(total)]
        terms += [current * dx[:, None] for dx in dxs]
    controllers, bounds = [], []
    for j, m in enumerate(mix):
        if m is None:
            controllers.append(None)
            bounds.append(None)
            continue
        if tape is None:  # d(coefficient)/d(logit): each coefficient reads only its own logit
            d, size = (
                torch.autograd.grad(m.sum(), cs[j], retain_graph=True)[0][:streams],
                cs[j].numel(),
            )
        else:
            d = tape.coefficients.double().view(8, streams)[4 + j]
            size = tape.controller_sizes[j]
        controllers.append(torch.zeros(size, dtype=d.dtype, device=d.device))
        controllers[-1][:streams] = dmix.pop(0) * d
        bounds.append(terms[j].abs().sum((0, 2)) * d.abs())
    return [dr, *dus, *controllers, *dgs], bounds


def assert_matches_fp64(actual, expected, bounds, streams, first=(2e-5, 2e-5), fp32=(5e-4, 2e-4)):
    """``assert_grads_close`` tolerances; FP32 controller gradients also stay within 3e-6 of
    their absolute-contribution bound and keep zero padding."""
    assert [a is None for a in actual] == [b is None for b in expected]
    cast = [None if a is None else b.to(a.dtype) for a, b in zip(actual, expected)]
    assert_grads_close(actual, cast, first=first, fp32=fp32)
    start = len(actual) - 2 * len(bounds) + 2
    for a, b, scale in zip(actual[start:], expected[start:], bounds):
        if a is not None and scale is not None:
            assert torch.count_nonzero(a[streams:]) == 0
            if a.dtype == F32:
                error = (a[:streams].double() - b[:streams]).abs()
                assert torch.all(error <= 3e-6 * scale + torch.finfo(F32).tiny)


def folded_reader(saved, previous, reader):
    """FP64 emulation of the forward's explicit FP32 RN/FMA boundaries."""
    m, h = saved.update.shape
    c = saved.coefficients.double().view(8, saved.num_streams)
    values = previous.double().view(m, saved.num_streams, h)
    x = torch.zeros_like(saved.update, dtype=F32)
    q = torch.zeros((), device=previous.device, dtype=F32)
    for stream in range(saved.num_streams):
        beta = c[2 + reader, stream]
        alpha = (beta * c[1, stream]).float().double()
        x = (alpha * values[:, stream] + x.double()).float()
        q = (beta * c[0, stream] + q.double()).float()
    return (q.double() * saved.update.double() + x.double()).float()


def normalized_reader(saved, previous, reader=0):
    """The exactly emulated FP32 normalized reader: the input of TE's MXFP8 encoding."""
    x = folded_reader(saved, previous, reader)
    return (x * saved.rstd[reader][:, None]) * saved.gammas[reader].float()


def reference_columns(saved, previous, reader=0, *, compact=False):
    """TE's columnwise MXFP8 encoding of the emulated normalized reader."""
    return reference_mxfp8(
        normalized_reader(saved, previous, reader), rowwise=False, compact=compact
    )


def mxfp8_quantizer(*, rowwise=True, columnwise=True, compact=False):
    quantizer = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=rowwise, columnwise=columnwise)
    quantizer.optimize_for_gemm = not compact
    return quantizer


def reference_mxfp8(x, *, rowwise=True, columnwise=True, compact=False):
    operand = mxfp8_quantizer(rowwise=rowwise, columnwise=columnwise, compact=compact)(x)
    # TE leaves unused compact scale bytes unspecified. The seam zeros its padding.
    if compact:
        rows, hidden = x.shape
        if rowwise:
            operand._rowwise_scale_inv[rows:].zero_()
            operand._rowwise_scale_inv[:, hidden // 32 :].zero_()
        if columnwise:
            operand._columnwise_scale_inv[rows // 32 :].zero_()
            operand._columnwise_scale_inv[:, hidden:].zero_()
    return operand


def assert_grads_close(actual, expected, first=(2e-5, 2e-5), fp32=(5e-4, 2e-4)):
    """FP32 residual (``first``), BF16 (1/128) and other (``fp32``; None skips) gradients."""
    for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
        bf16 = getattr(a, "dtype", None) == BF16
        tolerance = (1 / 128, 1 / 128) if bf16 else first if index == 0 else fp32
        if tolerance:
            torch.testing.assert_close(a, b, rtol=tolerance[0], atol=tolerance[1])


def assert_columns_equal(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert (a is None) == (b is None)
        if a is not None:
            assert bytes_equal(a._columnwise_data, b._columnwise_data)
            assert bytes_equal(a._columnwise_scale_inv, b._columnwise_scale_inv)


# ---------------------------------------------------------------- numerics


def seam(s, n, u, h, m, rd=F32, ld=F32, eps=1e-5, ctrl=T, ret=T, route=None, frozen=F):
    return s, n, u, h, m, rd, ld, eps, ctrl, ret, route, frozen


SEAM_CASES = [
    # All stream counts, all four reader/update topologies, and mixed residual/logit precision.
    seam(1, 1, 1, 32, 1024),
    seam(2, 2, 1, 288, 1024, BF16, F32),
    seam(3, 1, 2, 96, 1024, F32, BF16, ret=F),
    seam(4, 2, 2, 4128, 1024),
    seam(5, 1, 1, 128, 2048),
    seam(6, 2, 1, 288, 1024, BF16, BF16, ret=F),
    # Nano, Super and Ultra exercise production dispatch at their actual token counts.
    seam(3, 1, 1, 3072, 16384, eps=1e-3),
    seam(3, 2, 1, 4096, 8192, BF16, BF16),
    seam(3, 1, 2, 10240, 8192, ret=F),
    seam(6, 2, 1, 14336, 1024, ctrl=F),  # near-cancelling controller gradients
    seam(6, 2, 2, 96, 1024, ret=F, route=0, frozen=T),
]


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize(
    "streams,readers,updates,hidden,tokens,rd,ld,eps,ctrl,retention,route,frozen", SEAM_CASES
)
def test_seam_matches_fp64_and_replays_bit_exact(
    streams, readers, updates, hidden, tokens, rd, ld, eps, ctrl, retention, route, frozen
):
    """Outputs (in their own dtypes) and every autograd gradient (pruned outputs, frozen
    parameters) match the FP64 formula and replay bit for bit."""
    raw = inputs(
        streams, readers, hidden, tokens, retention=retention, updates=updates,
        residual_dtype=rd, logit_dtype=ld,
    )  # fmt: skip
    for parameter in (raw[2][1], raw[3][-1]) if frozen else ():
        if parameter is not None:
            parameter.requires_grad_(False)
    with torch.no_grad():
        expected, _ = reference(raw, streams, eps)
    keep = range(len(expected)) if route is None else [route]
    dys = [torch.randn_like(t) if i in keep else None for i, t in enumerate(expected)]
    outputs, grads = assert_replays_bit_exact(
        lambda *args: [y for i, y in enumerate(run(args, streams, eps)) if i in keep],
        raw,
        replays=2,
        grad_outputs={f"out[{k}]": dys[i] for k, i in enumerate(keep)},
    )
    # A BF16 residual is rounded once from FP32, FP64 rounds directly: at most one ulp apart.
    exact = (2e-6, 2e-6) if rd == F32 else (1 / 128, 1e-6)
    for k, i in enumerate(keep):
        rtol, atol = exact if i == 0 else (1 / 128, 1 / 128)
        torch.testing.assert_close(outputs[f"out[{k}]"], expected[i], rtol=rtol, atol=atol)
    want, bounds = fp64_backward(raw, streams, dys[1:], dys[0], epsilon=eps)
    # Frozen parameters get no gradient, nor do a pruned reader's controller and norm weight.
    names = ["in[0]"] + [f"in[{g}][{k}]" for g in (1, 2, 3) for k in range(len(raw[g]))]
    pruned = [i for i in range(readers) if dys[1 + i] is None]
    pruned = {f"in[2][{2 + i}]" for i in pruned} | {f"in[3][{i}]" for i in pruned}
    leaves = [raw[0], *raw[1], *raw[2], *raw[3]]
    live = [t is not None and t.requires_grad and n not in pruned for n, t in zip(names, leaves)]
    assert list(grads) == [n for n, on in zip(names, live) if on]
    got = [grads[n] if on else None for n, on in zip(names, live)]
    assert all(g is None or g.dtype == t.dtype for g, t in zip(got, leaves))
    want = [w if on else None for w, on in zip(want, live)]
    # Controller gradients are FP32 reductions with heavy cancellation; any valid summation
    # order is off by up to ~3e-4 against FP64 (the widest widths only meet the bound).
    first = (2e-5, 2e-5) if route is None else (5e-4, 2e-4)
    assert_matches_fp64(got, want, bounds, streams, first, (5e-4, 5e-4) if ctrl else None)


# fmt: off
# (streams, readers, updates, hidden, rows, columns, retention, grid, pruned input)
BACKWARD_CASES = [
    (6, 1, 1, 4096, 1024, F, T, "auto", None),  # six streams: unstaged dy
    (6, 2, 2, 10240, 1024, T, T, "auto", None),
    (2, 1, 1, 4096, 8192, T, T, "auto", "reader0"),  # model-size dynamic row admission
    (5, 2, 2, 4096, 8192, F, F, "auto", "reader1"),
    (3, 2, 2, 96, 1024, F, T, "auto", "carry"),
    (3, 1, 1, 3072, 128, T, F, 24, None),
    (3, 2, 1, 10240, 128, T, T, 80, None),
    (3, 1, 2, 16384, 2048, F, T, "auto", None),
    (1, 2, 2, 4096, 128, F, T, 32, None),
    (3, 1, 1, 3072, 128, F, T, 336, None),  # idle participant groups
]
# fmt: on


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize(
    "streams,readers,updates,hidden,rows,columns,retention,grid,pruned", BACKWARD_CASES
)
def test_backward_kernel_matches_fp64(
    streams, readers, updates, hidden, rows, columns, retention, grid, pruned
):
    """Every gradient (controllers within their absolute-contribution bound) and reader zero's
    MXFP8 columns match the FP64/TE reference."""
    if columns and te is None:
        pytest.skip("MXFP8 columns need Transformer Engine")
    raw = inputs(streams, readers, hidden, rows, retention=retention, updates=updates)
    with torch.no_grad():
        _, (saved, r, dys, carry) = backward_args(raw, streams, mxfp8_handoff=columns)
        if pruned == "carry":
            carry = None
        elif pruned is not None:
            dys = tuple(None if i == int(pruned[-1]) else dy for i, dy in enumerate(dys))
        _, (operands,) = replay_kernel.replay_interval(r, (saved,), prepare_columns=columns)
        actual = bwd(saved, r, dys, carry, grid=grid)
    expected, bounds = fp64_backward(raw, streams, dys, carry)
    # dR, one du per update (shared by a shortcut add), write, retain, reads, gammas.
    assert len(actual) == 3 + updates + 2 * readers
    if updates == 2:
        assert actual[1] is actual[2]
    elif readers == 2:  # A single write keeps the caller's update (no BF16 sum is saved).
        assert saved.update.data_ptr() == raw[1][0].data_ptr()
    assert_matches_fp64(actual, expected, bounds, streams, (5e-4, 2e-4) if pruned else (2e-5, 2e-5))
    reference = (reference_columns(saved, r) if columns else None,) + (None,) * (readers - 1)
    assert_columns_equal(operands, reference)


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize("reader_dtypes", [(BF16,), (None,), (F32,), (BF16, F32)])
def test_native_backward_input_dtypes(reader_dtypes):
    """A native FP32 update or reader gradient must not reuse a BF16 TMA landing slot."""
    raw = inputs(3, len(reader_dtypes), 352, 96, residual_dtype=BF16)
    with torch.no_grad():
        _, (saved, previous, dys, carry) = backward_args(raw)
        saved = replace(saved, update=saved.update.float())
        dys = tuple(
            None if dtype is None else torch.randn_like(dy, dtype=dtype)
            for dy, dtype in zip(dys, reader_dtypes)
        )
        grads = bwd(saved, previous, dys, carry)
    expected, bounds = fp64_backward(raw, 3, dys, carry)
    assert_matches_fp64(grads, expected, bounds, 3)


@REQUIRES_FUSED_BACKWARD
def test_retention_gradient_masks_the_next_stream():
    """A partial TMA tile can reach into the next stream, whose carry may be nonfinite."""
    hidden = 96
    _, (saved, previous, dys, carry) = backward_args(inputs(3, 1, hidden, 64))
    expected = bwd(saved, previous, dys, carry)[3]
    carry[:, 2 * hidden :] = torch.nan
    retain_grad = bwd(saved, previous, dys, carry)[3]
    assert torch.equal(retain_grad[:2], expected[:2])
    assert retain_grad[2].isnan()


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize("streams", [3, 6])
def test_backward_gradient_views(streams):
    _, (saved, previous, (a, b), carry) = backward_args(inputs(streams, 2, 128, 64), streams)
    reference = bwd(saved, previous, (a, (b, b)), carry)
    dys = (a.T.contiguous().T, (b, offset_view(b)))
    actual = bwd(saved, previous, dys, offset_view(carry))
    all_bytes_equal(actual, reference)


# ---------------------------------------------------------------- schedules


def heuristic_cases(cluster):
    """One representative shape per distinct (non-)cluster inference schedule."""
    if cluster:
        grid = ((3072, 4096, 5120, 7168, 10240, 16384), (1, 3, 6), (1, 4, 17, 32, 64))
    else:
        grid = ((3072, 4096, 6144, 10240, 16384), range(1, 7), (32, 96, 128, 192, 288, 640, 1024))
    seen = {}
    for hidden, streams, tokens, readers, quantized in itertools.product(*grid, (1, 2), (F, T)):
        if quantized and tokens % 32:
            continue
        cfg = configs.choose_forward_config(
            tokens, hidden, streams, readers, outputs=formats(readers, quantized), inference=True
        )
        if (cfg.CLUSTER > 1) == cluster and cfg.LOADS_FIRST:
            shape = (quantized, streams, readers, hidden, tokens if cluster else min(tokens, 128))
            seen.setdefault((cfg, quantized) if cluster else cfg, shape)
    return [
        pytest.param(
            "cluster" if cluster else "loads", key[0] if cluster else key, *shape, T,
            id=f"{'cluster' if cluster else 'tree'}{i}", marks=QUALIFIED if shape[0] else (),
        )
        for i, (key, shape) in enumerate(seen.items())
    ]  # fmt: skip


@GPU
@pytest.mark.parametrize(
    "variant,cfg,quantized,streams,readers,hidden,tokens,inference",
    [
        pytest.param(
            "loads", configs._ForwardConfig(w, NUM_WARPS=k, PARTS=p, SPLIT=split),
            F, 3, n, h, 33, inf, id=f"explicit-{h}-{w}",
        )
        for h, w, k, p, split, n, inf in [
            (96, 128, 1, 1, F, 1, F), (130, 256, 2, 1, F, 2, F),  # masked and scalar loads
            (3072, 4096, 8, 2, F, 1, T), (4096, 2048, 4, 1, T, 2, T),  # parts and split readers
            (10240, 4096, 16, 1, F, 2, F), (10240, 2048, 16, 2, T, 2, T),  # several segments
        ]
    ]
    + heuristic_cases(F)
    + heuristic_cases(T),
)  # fmt: skip
def test_schedule_variants_match(
    variant, cfg, quantized, streams, readers, hidden, tokens, inference
):
    """LOADS_FIRST only reorders loads, so results and saved state are bit-identical; a
    cluster's slices and partial-norm exchange match the same slices in one CTA per row."""
    raw = inputs(streams, readers, hidden, tokens)
    pair = (cfg._replace(LOADS_FIRST=F), cfg._replace(LOADS_FIRST=T))
    if variant == "cluster":
        pair = (cfg, cfg._replace(CLUSTER=1))
    options = dict(mxfp8_handoff=quantized, inference=inference)
    (current, saved, q), (current_b, saved_b, q_b) = (
        forced_forward(c, raw, streams, **options) for c in pair
    )
    if variant == "loads":
        all_bytes_equal(written(current, saved, q), written(current_b, saved_b, q_b))
        return
    assert bytes_equal(current, current_b)
    for a, b in zip(q, q_b, strict=True):
        if type(a) is torch.Tensor:
            # Only the partial-sum order differs: at most one BF16 ulp.
            torch.testing.assert_close(a.float(), b.float(), rtol=1 / 128, atol=1e-6)
        else:
            assert (a._rowwise_data != b._rowwise_data).float().mean() < 2e-3
            assert (a._rowwise_scale_inv != b._rowwise_scale_inv).float().mean() < 2e-3


# ---------------------------------------------------------------- validation and configs


def offset_view(tensor, offset=1):
    """A copy of ``tensor`` whose base is ``offset`` elements past an allocation start."""
    shifted = tensor.new_empty(tensor.numel() + offset)[offset:].view_as(tensor)
    with torch.no_grad():
        shifted.copy_(tensor)
    return shifted


@QUALIFIED
@pytest.mark.parametrize("rows,outputs", [(1, ("bf16",)), (128, ("bf16", "both"))])
def test_batch_invariant_inference_across_prefill(rows, outputs):
    raw = inputs(3, len(outputs), 4096, 1152, residual_dtype=BF16)
    small = raw[0][:rows], tuple(u[:rows] for u in raw[1]), *raw[2:]
    opts = dict(inference=True, batch_invariant=True, outputs=outputs)
    short = written(*fwd(small, **opts))
    long = written(*fwd(raw, **opts))
    # A whole 128-row tile is also a contiguous prefix of the swizzled MXFP8 scales.
    for a, b in zip(short, long, strict=True):
        assert bytes_equal(a.flatten(), b.flatten()[: a.numel()])


@QUALIFIED
@torch.no_grad()
@pytest.mark.parametrize("fmt", ["bf16", "mxfp8", "mxfp8_bf16"])
def test_two_decode_outputs(fmt):
    _, (router, projection) = run(mx_inputs(1, 2048, 1), outputs=(fmt,), return_two_outputs=True)
    if fmt == "mxfp8_bf16":
        assert type(router) is torch.Tensor and router.dtype == BF16
        assert isinstance(projection, MXFP8Tensor)
    else:
        assert router is projection
        assert isinstance(projection, MXFP8Tensor) == (fmt == "mxfp8")


@GPU
@torch.no_grad()
def test_split_inference_with_mixed_read_logit_dtypes():
    residual, updates, (write, retain, read0, read1), gammas = inputs(3, 2, 4096, 32)
    raw = residual, updates, (write, retain, read0, read1.bfloat16()), gammas
    actual = run(raw)
    expected, _ = reference(raw, 3)
    torch.testing.assert_close(actual[0], expected[0], rtol=2e-5, atol=2e-5)
    for reader, ref in zip(actual[1:], expected[1:], strict=True):
        torch.testing.assert_close(reader, ref, rtol=1 / 128, atol=1e-6)


@QUALIFIED
def test_rejects_invalid_inputs():
    """Inputs, shapes, alignment, grids and counter capacity are checked before any compile or
    launch."""
    r, us, cs, gs = inputs(3, 1, 128)
    with pytest.raises(ValueError, match="BF16 or FP32 CUDA residual"):
        fwd((r.half(), us, cs, gs), inference=True)
    for message, raw in [
        ("FP32 or BF16 residuals", (r.half(), us, cs, gs)),
        ("contiguous", (r.t().contiguous().t(), us, cs, gs)),
        ("update", (r, (us[0].float(),), cs, gs)),
        ("controllers require", (r, us, (cs[0][:2], *cs[1:]), gs)),
        ("gamma", (r, us, cs, (gs[0][:-1],))),
    ]:
        with torch.no_grad(), pytest.raises(ValueError, match=message):
            run(raw, 3)
    for grad_enabled in (True, False):
        with torch.set_grad_enabled(grad_enabled), pytest.raises(ValueError, match="only the last"):
            run(inputs(3, 2), outputs=(("bf16", "bf16"), "bf16"))
    for outputs in [("fp8",), ("bf16", "bf16"), ()]:
        with torch.no_grad(), pytest.raises(ValueError, match="output format"):
            fwd((r, us, cs, gs), outputs=outputs)
    shapes = [(m, 96, "rows") for m in (0, 1, 31, 65)]
    shapes += [(1024, h, "width|H") for h in (0, 1, 31, 48, 1025, 2052, 16416)]
    for m, h, match in shapes:
        saved = kernel_utils.SavedWrite(
            torch.empty((m, h), device="cuda", dtype=BF16), None, (None,), (None,), (3,) * 3
        )
        with pytest.raises(ValueError, match=match):
            bwd(saved, None, (None,), None)
    _, args = backward_args(inputs(3, 1, 4096, 128))
    strided = torch.zeros(8192, device=r.device)[::2]
    with pytest.raises(ValueError, match="main_grad must be contiguous"):
        bwd(*args, main_grads=(None, None, None, (strided, F32)))
    single_reader = backward_kernel.BACKWARD_KERNELS[1, False, "bf16"]
    with patch.object(single_reader, "run", side_effect=AssertionError("launch")):
        for grid in (None, 0, -32, 31, True):
            with pytest.raises(ValueError, match="grid"):
                bwd(*args, grid=grid)
        with pytest.raises(ValueError, match="counter"):
            bwd(*args, grid=2**31)

    # Inference accepts offset views except for the FP32 residual's packet loads; training also
    # needs aligned updates and residuals, which the backward reads through TMA descriptors.
    # Element offsets 1, 2 and 4 cover every alignment class of FP32 and BF16 operands.
    for i, (hidden, streams) in enumerate([(3072, 3), (4096, 3), (10240, 3), (128, 1), (288, 6)]):
        readers = 1 + i % 2
        for operand in range(3 + 2 * (i % 2)):
            quantized, offset = (i + operand) % 2 == 0, (1, 2, 4)[(i + operand) % 3]
            residual, updates, controllers, gammas = inputs(streams, readers, hidden, 128)
            values = [residual, *updates, *gammas]

            def execute(args, inference):
                raw = args[0], args[1 : readers + 1], controllers, tuple(args[readers + 1 :])
                options = dict(mxfp8_handoff=quantized, inference=inference)
                return written(*fwd(raw, streams, **options))

            expected = [execute(values, inference) for inference in (F, T)]
            values[operand] = offset_view(values[operand], offset)
            misaligned = values[operand].data_ptr() % 16 != 0
            packet_load = operand == 0 and values[0].dtype == F32
            for inference in (F, T):
                # 128 rows; the backward reads residuals and updates through TMA.
                tma = not inference and hidden % 32 == 0 and operand <= readers
                if misaligned and (packet_load or tma):
                    with pytest.raises(ValueError, match="16-byte aligned"):
                        execute(values, inference)
                else:
                    all_bytes_equal(execute(values, inference), expected[inference])


@QUALIFIED
@pytest.mark.parametrize(
    "dtype,readers,updates,inference",
    [(F32, 2, 1, F), (BF16, 2, 2, F), (BF16, 1, 1, T), (F32, 1, 2, T)],
)
def test_reader_formats_store_one_normalization(dtype, readers, updates, inference):
    """Under one schedule, each reader's BF16 and MXFP8 outputs are one normalized value: every
    format combination writes the bytes of the all-"both" launch, with the residual and tape
    unchanged, whatever the residual dtype."""
    raw = inputs(3, readers, 3072, 256, updates=updates, residual_dtype=dtype, logit_dtype=dtype)
    cfg = configs.choose_forward_config(
        256, 3072, 3, readers, outputs=("both",) * readers, inference=inference, updates=updates
    )
    launch = lambda outputs: forced_forward(cfg, raw, 3, outputs=outputs, inference=inference)
    current, saved, both = launch(("both",) * readers)
    tape = written(current, saved, ())
    for outputs in itertools.product(forward_kernel.OUTPUT_FORMATS, repeat=readers):
        actual_current, actual_saved, operands = launch(outputs)
        all_bytes_equal(written(actual_current, actual_saved, ()), tape)
        for fmt, operand, (quantized, plain) in zip(outputs, operands, both, strict=True):
            expected = {"bf16": [plain], "mxfp8": [quantized], "both": [quantized, plain]}[fmt]
            all_bytes_equal(buffers([operand]), buffers(expected))


def test_config_tables():
    """Forward schedules respect tile and hardware limits; backward grids have whole CTA groups."""
    choose = configs.choose_forward_config
    widths = (1, 31, 32, 48, 288, 1025, 2052, 3072, 3584, 4096, 5632, 9728, 10240, 13312)
    widths += (15872, 16384, 17408, 32768)
    rows = (1, 16, 17, 32, 33, 40, 41, 64, 65, 72, 73, 88, 89, 128, 129, 160, 161, 256, 257)
    rows += (448, 449, 512, 1024, 1025, 2048, 4096, 8192, 16384)
    for h, m, s, (n, u), mxfp8, inference, bf16 in itertools.product(
        widths, rows, range(1, 7), SEAMS, (F, T), (F, T), (F, T)
    ):
        outputs = formats(n, mxfp8)
        cfg = choose(
            m, h, s, n, outputs=outputs, inference=inference, updates=u, bf16_residual=bf16
        )
        assert cfg.WIDTH >= 32 and cfg.WIDTH & (cfg.WIDTH - 1) == 0
        assert 0 <= cfg.OFFLOAD_SEGMENTS <= (h + cfg.WIDTH - 1) // cfg.WIDTH
        assert cfg.REDUCE_VECTOR in (0, 1, 2, 4, 8, 16, 32) and cfg.NUM_WARPS in (4, 8, 16)
        assert cfg.MAXNREG is None or cfg.MAXNREG * 32 * cfg.NUM_WARPS <= 65536
        assert not (cfg.SPLIT or cfg.PAIRED_REDUCE) or n == 2
        assert cfg.PARTS == 1 or h % (32 * cfg.PARTS) == 0
        tuned = 2048 <= h <= 16384 and inference and m <= 1024
        assert cfg.LOADS_FIRST or not tuned
        if not inference or m > 1024:
            # Training and long prefill: one CTA per row, shared by one and two updates.
            assert (cfg.PARTS, cfg.SPLIT, cfg.CLUSTER) == (1, False, 1)
            if not bf16:
                assert cfg == choose(m, h, s, n, outputs=outputs, inference=inference)
        elif tuned:
            assert cfg.WIDTH >= 128 * cfg.NUM_WARPS and cfg.PARTS * (1 + cfg.SPLIT) in (1, 2, 4)
            if cfg.CLUSTER > 1:
                assert cfg.CLUSTER <= 8 and cfg.PARTS == 1 and (h // cfg.CLUSTER) % cfg.WIDTH == 0
        else:  # Untuned fallback: replicas by row count.
            replicas = min(8, 128 // triton.next_power_of_2(m)) if m <= 64 else 1
            assert cfg.SPLIT == (replicas > 1 and n == 2)
            assert cfg.PARTS * (1 + cfg.SPLIT) <= replicas
    for h, m, s, n in itertools.product(
        range(32, 16385, 32), (32, 1024, 65536), range(1, 7), (1, 2)
    ):
        grid = configs.get_backward_knobs(m, h, s, n).TARGET_CTAS
        assert grid > 0 and grid % ((h + 255) // 256) == 0
        assert configs.get_backward_knobs(m, h, s, n, grid=7).TARGET_CTAS == 7


# ---------------------------------------------------------------- checkpoint replay scopes

# Ops: A/W/R are fused seams with (readers, updates) (1, 1)/(2, 1)/(1, 2); N and M are native
# streamwise writes of an FP32 and a BF16 update, which (like a fused stack's last write) end the
# chain and are not replayed.
_OPS = {"A": (1, 1), "W": (2, 1), "R": (1, 2), "N": (0, 1), "M": (0, 1)}


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize(
    "ops,interval,dtype,streams,hidden,retention,pad",
    [
        ("W" * 40, 16, F32, 3, 96, T, 0),  # two full intervals and a partial tail
        ("R" * 40, 16, BF16, 3, 96, T, 0),
        ("AAAN", 2, F32, 3, 96, T, 0),  # a native last write after a sealed interval
    ]
    # Fused seams ending in a native write, over stream counts, with and without retention.
    + [("AAM", 16, F32, s, h, r, 2) for s, r, h in [(1, F, 96), (3, T, 128), (5, F, 96)]]
    + [("AAM", 16, F32, 6, 288, T, 2)],
)  # fmt: skip
def test_replay_matches_saved_states(ops, interval, dtype, streams, hidden, retention, pad):
    """Replay frees the seams' input residuals in forward, restores each bit for bit and
    reproduces every gradient; backward leaves the intervals holding no tensor, and a retained
    graph's second backward raises."""

    def execute(replay):
        torch.manual_seed(853)

        def leaf(*shape, dtype):
            return torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)

        m, size = 1024, streams + pad
        current = leaf(m, streams * hidden, dtype=dtype)
        leaves = [current]
        outputs, states, storages, intervals = [], [], [], []
        for op in ops:
            readers, updates = _OPS[op]
            logit_dtype = dtype if readers else F32
            us = [leaf(m, hidden, dtype=F32 if op == "N" else BF16) for _ in range(updates)]
            retain = torch.full((size,), -0.5, device="cuda", dtype=logit_dtype, requires_grad=True)
            controllers = [leaf(size, dtype=logit_dtype), retain if retention else None]
            controllers.extend(leaf(size, dtype=dtype) for _ in range(readers))
            gammas = [leaf(hidden, dtype=BF16) for _ in range(readers)]
            leaves.extend(t for t in (*us, *controllers, *gammas) if t is not None)
            if readers:
                options = {}
                if replay:  # every N seams start an interval, as a fused stack's reads do
                    if len(storages) % interval == 0:
                        if intervals:
                            options["previous_replay_interval"] = intervals[-1]
                        intervals.append(ReplayInterval())
                    options["replay_interval"] = intervals[-1]
                storages.append(StorageWeakRef(current.untyped_storage()))
                current, *ys = run((current, us, controllers, gammas), streams, **options)
                outputs += ys
            else:
                previous = current
                current = streamwise_sigmoid_writeback(
                    previous,
                    us[0],
                    controllers[0],
                    streams,
                    retention_logits=controllers[1],
                    retention_max_forget=0.1,
                )
                if replay:
                    intervals[-1].close_on(current)
                del previous
            states.append(current.detach().clone())
        # Replay frees the seams' intermediate input residuals; without it the seams keep them.
        assert any(storage.expired() for storage in storages) == replay
        loss = current.float().square().mean() + sum(y.float().square().mean() for y in outputs)
        if replay and readers:
            intervals[-1].close_on(loss)
        first = torch.autograd.grad(loss, leaves, retain_graph=True, allow_unused=True)
        if replay:
            # Each seam took its input residual, bit for bit (the gradients below match), and
            # the intervals hold no tensor although the graph's nodes stay alive.
            assert all(i.pending is None for i in intervals)
        with pytest.raises(RuntimeError, match="retained graph"):
            torch.autograd.grad(loss, leaves, allow_unused=True)
        return states + list(first)

    all_bytes_equal(execute(False), execute(True))


@GPU
def test_replay_interval_records_one_connected_chain():
    """An interval keeps one checkpoint and rejects a disconnected write."""
    interval = ReplayInterval()
    chain = [torch.zeros(1, device="cuda")]
    for _ in range(3):
        chain.append(chain[-1] + 1)
        interval.record(chain[-2], chain[-1], None, ())
    assert interval.pending.checkpoint.data_ptr() == chain[0].data_ptr()
    with pytest.raises(ValueError, match="one connected chain"):
        interval.record(chain[0], chain[0] + 1, None, ())


# ---------------------------------------------------------------- MXFP8 handoff


@pytest.fixture
def model_parallel():
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    yield
    Utils.destroy_model_parallel()


def linear(h, *, mcore=False, bias=False):
    if mcore:
        config = TransformerConfig(
            num_layers=1,
            hidden_size=h,
            num_attention_heads=1,
            params_dtype=BF16,
            gradient_accumulation_fusion=True,
        )
        layer = TELinear(
            h,
            128,
            parallel_mode="duplicated",
            config=config,
            init_method=torch.nn.init.normal_,
            bias=bias,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
        )
    else:
        layer = te.Linear(
            h, 128, bias=bias, params_dtype=BF16, device="cuda", fuse_wgrad_accumulation=True
        )
    layer.weight.main_grad = torch.zeros_like(layer.weight, dtype=F32)
    layer.weight.grad_added_to_main_grad = False
    layer.weight.zero_out_wgrad = True
    return layer


def consume(layer, q):
    """Run the MXFP8 consumer with the same saved-activation hook used by the stack."""
    with te.fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()):
        y = layer(q)[0] if isinstance(layer, TELinear) else layer(q)
        slot = column_slot(q)
        if slot is not None and torch.is_grad_enabled():
            install_columns(y, q, slot)
    return y


def observe_weight_grad(weight):
    """Record the gradient visible to a post-accumulation hook."""
    observed = []
    weight.register_post_accumulate_grad_hook(lambda p: observed.append(p.main_grad.clone()))
    return observed


def leaf_grads(raw, *extra):
    return [t.grad for t in (raw[0], *raw[1], *raw[2], *raw[3])] + list(extra)


def consumer_loss(layer, operand, checkpointed, *, detach_saved_input=False):
    """Return the GEMM output and its loss, optionally under a GDP-style checkpoint."""
    if not checkpointed:
        output = consume(layer, operand)
        return output, output.square().sum()
    hooks = (
        torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t)
        if detach_saved_input
        else nullcontext()
    )
    checkpoint = CheckpointWithoutOutput(fp8=MXFP8BlockScaling())
    with te.fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()), hooks:
        output = checkpoint.checkpoint(lambda value: consume(layer, value), operand)
    loss = output.square().sum()
    checkpoint.discard_output_and_register_recompute(loss)
    return output, loss


class _ReferenceQuantization(torch.autograd.Function):
    """Use independent FP32 normalization/TE encoding while preserving the dX edge."""

    @staticmethod
    def forward(ctx, operand, normalized):
        return mxfp8_quantizer()(normalized).to_dtype(BF16)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


def reference_operand(operand, raw):
    """Recreate both orientations independently; production emits only columns in backward."""
    r, us, _, gs = raw
    # The MXFP8 reader reconstructs its predecessor at interval close.
    _, coefficients, *norms, _ = operand.grad_fn.saved_tensors
    update = us[0] if len(us) == 1 else (us[0].float() + us[1].float()).bfloat16()
    tape = SimpleNamespace(
        update=update, coefficients=coefficients, num_streams=3, rstd=norms[len(gs) :], gammas=gs
    )
    with torch.no_grad():
        normalized = normalized_reader(tape, r)
    # TE caches requires_grad at quantization, before autograd attaches this function.
    return _ReferenceQuantization.apply(operand, normalized).requires_grad_(True)


@QUALIFIED
@pytest.mark.parametrize("m,h", MX_SHAPES)
@pytest.mark.parametrize("readers", [1, 2])
def test_fp32_bytes_and_te_weight_gradient(m, h, readers):
    raw = mx_inputs(m, h, readers)
    r, us, cs, gs = raw
    # Use the quantized path's statistics so TE receives identical FP32 inputs;
    # BF16-only schedules may use a different RMSNorm reduction order.
    current, saved, operands = fwd(raw, mxfp8_handoff=True)
    x = normalized_reader(saved, r)
    qref = mxfp8_quantizer()(x.detach()).to_dtype(BF16).requires_grad_(True)
    layer = linear(h)
    out, interval = boundary(raw)
    q, slot = out[1], column_slot(out[1])
    assert q._columnwise_data is None
    all_bytes_equal(buffers((q,)), buffers((qref,)))
    if readers == 2:
        assert torch.equal(out[2], operands[1])
    dy = torch.randn(m, 128, device="cuda", dtype=BF16)
    yref = consume(layer, qref)
    yref.backward(dy)
    wg = layer.weight.main_grad.clone()
    layer.weight.main_grad.zero_()
    y = consume(layer, q)
    assert torch.equal(y, yref)
    assert slot.columns is None  # filled by the replay, in backward
    backward_at_exit(
        interval,
        (y, out[0], *out[2:]),
        (dy, torch.zeros_like(out[0]), *(torch.zeros_like(value) for value in out[2:])),
    )
    assert_columns_equal((slot.columns,), (qref,))
    assert torch.equal(layer.weight.main_grad, wg)
    assert r.grad is not None and torch.isfinite(r.grad).all()


@QUALIFIED
@pytest.mark.parametrize("m,h,readers", [(2048, 2048, 1), (8192, 10240, 2)])
def test_mcore_fused_backward_matches_independent_columns(m, h, readers):
    records = []
    for exclusive in [False, True]:
        raw = mx_inputs(m, h, readers)
        layer = linear(h, mcore=True, bias=True)
        observed_wgrad = observe_weight_grad(layer.weight)
        out, interval = boundary(raw)
        q = out[1].view(1, m, h)  # Megatron's layout: the consumer takes a view of the read
        y = consume(layer, q if exclusive else reference_operand(out[1], raw).view(1, m, h))
        outputs = [y, *out[0:1], *out[2:]]
        backward_at_exit(interval, outputs, [torch.randn_like(t) for t in outputs])
        assert len(observed_wgrad) == 1
        assert torch.equal(observed_wgrad[0], layer.weight.main_grad)
        grads = leaf_grads(raw, layer.weight.main_grad, layer.bias.grad)
        records.append((y.detach().cpu(), [g.cpu() for g in grads]))
        # Keeping outputs/grad_fn alive must not keep the row allocation alive.
        storage = StorageWeakRef(q._rowwise_data.untyped_storage())
        del q, out, y, outputs, raw, layer, grads
        gc.collect()
        assert storage.expired()
    assert torch.equal(records[0][0], records[1][0])
    # Weight and bias gradients remain exact; the rest may change FP32 accumulation order.
    assert all(torch.equal(a, b) for a, b in zip(records[0][1][-2:], records[1][1][-2:]))
    assert_grads_close(records[0][1][:-2], records[1][1][:-2])


@QUALIFIED
@pytest.mark.parametrize("replay", [False, True])
def test_multiple_live_calls_and_replay(replay):
    raw = mx_inputs(2048, 128, 1)
    layer = linear(128, mcore=True)
    first, first_interval = boundary(raw)
    y0 = consume(layer, first[1])
    second, second_interval = boundary(
        (first[0], (y0,), *raw[2:]),
        replay_interval=first_interval if replay else None,
        previous_replay_interval=None if replay else first_interval,
    )
    y1 = consume(layer, second[1])
    outputs = (y0, y1, second[0])
    backward_at_exit(second_interval, outputs, tuple(torch.ones_like(t) for t in outputs))
    assert torch.isfinite(raw[0].grad).all() and torch.isfinite(layer.weight.main_grad).all()


@QUALIFIED
def test_frozen_seam_replays_columns_for_trainable_weight():
    raw = mx_inputs(2048, 128, 1)
    layer = linear(128, mcore=True)
    residual, updates, controllers, gammas = raw
    grads = []
    for trainable in (True, False):
        for tensor in (residual, *updates, *controllers, *gammas):
            tensor.requires_grad_(trainable)
        (_, x), interval = boundary(raw)
        y = consume(layer, x)
        layer.weight.main_grad.zero_()
        backward_at_exit(interval, (y,), (torch.ones_like(y),))
        grads.append(layer.weight.main_grad.clone())
    assert torch.equal(*grads) and torch.count_nonzero(grads[0])


@QUALIFIED
def test_handoff_rejects_missing_column_slots():
    """In training an MXFP8 read needs a ColumnSlot, and a BF16 one takes none."""
    raw = mx_inputs(2048, 2048, 1)
    for outputs, columns in ((("mxfp8",), (None,)), (("bf16",), (ColumnSlot(),))):
        with pytest.raises(ValueError, match="ColumnSlot"):
            run(raw, 3, outputs=outputs, mxfp8_columnwise_slots=columns)


@QUALIFIED
@pytest.mark.parametrize("native_fp8_weight", [False, True])
def test_saved_weight_keeps_identity_and_metadata(native_fp8_weight):
    # GTP's native FP8 parameter carries prefetch/communication state in Python attributes,
    # which a scope-wide saved-tensor hook would lose when autograd detaches the saved weight.
    raw = mx_inputs(1024, 4096, 1)
    with te.fp8_model_init(enabled=native_fp8_weight, recipe=MXFP8BlockScaling()):
        layer = linear(4096)
    layer.weight.prefetch_identity = object()
    out, interval = boundary(raw)
    y = consume(layer, out[1])
    assert column_slot(out[1]).columns is None
    loss = y.float().sum() + out[0].sum()
    interval.close_on(loss)

    def check_weight(_grad_outputs):
        assert column_slot(out[1]).columns is not None
        assert any(t is layer.weight for t in y.grad_fn.saved_tensors)
        assert layer.weight.prefetch_identity is not None

    loss.grad_fn.register_prehook(check_weight)
    loss.backward()
    assert torch.isfinite(layer.weight.main_grad).all()


@QUALIFIED
@pytest.mark.parametrize("m,h", NANO_SUPER_ULTRA_SHAPES)
@torch.no_grad()
def test_native_update_rebinding_and_captured_descriptors(m, h):
    """Each captured graph must retain the descriptor for its own saved update."""
    _, (saved, r, dys, carry) = backward_args(mx_inputs(m, h, 1))
    changed = replace(saved, update=-saved.update)
    grid = configs.get_backward_knobs(m, h, 3, 1).TARGET_CTAS
    options = dict(grid=grid, save_columns=(True,))

    def outputs(ws):
        column = ws.columns[0]
        return (*ws.grads, column._columnwise_data, column._columnwise_scale_inv)

    def capture(state):
        independent = backward_with_scratch(state, r, dys, carry, **options)
        expected = tuple(None if x is None else x.clone() for x in outputs(independent))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            workspace = backward_with_scratch(state, r, dys, carry, **options)
        return graph, workspace, expected

    original, rebound = capture(saved), capture(changed)
    for graph, workspace, expected in (original, rebound, rebound, original):
        replay_poisoned(graph, workspace.allocations, outputs(workspace), expected)
    assert not torch.equal(
        original[2][2], rebound[2][2]
    )  # The saved update affects this derivative.


@QUALIFIED
@pytest.mark.parametrize("native_fp8_weight", [False, True])
def test_checkpointed_handoff_publishes_one_weight_gradient(model_parallel, native_fp8_weight):
    """A consumer under a reentrant (GDP-style) checkpoint recomputes on the seam's MXFP8
    operand in its inner graph and publishes one weight gradient, equal to the uncheckpointed
    one: the handoff never touches the GEMMs or their gradient readiness.

    The last variant drops every reference to the seam's operand before backward and stashes the
    checkpoint input through a detaching saved-tensor hook, as a model does: the rebuild then
    consumes a detached alias, which must still find its read's ColumnSlot."""
    with te.fp8_model_init(enabled=native_fp8_weight, recipe=MXFP8BlockScaling()):
        layer = linear(4096, mcore=True)
    observed = []
    # Use the same AccumulateGrad-node hook that Megatron DDP registers.
    accumulator = torch.autograd.graph.get_gradient_edge(layer.weight).node
    accumulator.register_hook(lambda *unused: observed.append(layer.weight.main_grad.clone()))
    weight_grads = []
    for checkpointed, drop_operand in ((False, False), (True, False), (True, True)):
        observed.clear()
        layer.weight.main_grad.zero_()
        (current, q, router), interval = boundary(mx_inputs(8192, 4096, 2))
        _, loss = consumer_loss(layer, q, checkpointed, detach_saved_input=drop_operand)
        if drop_operand:
            # Only the checkpoint's detached alias remains; the rebuild must still find the
            # ColumnSlot (otherwise TE's backward lacks the columnwise operand).
            del q
            gc.collect()
        backward_at_exit(
            interval,
            (loss, current, router),
            (None, torch.ones_like(current), torch.ones_like(router)),
        )
        assert len(observed) == 1
        assert torch.equal(observed[0], layer.weight.main_grad)
        assert torch.count_nonzero(observed[0]) > 0
        weight_grads.append(observed[0])
    assert all(torch.equal(weight_grads[0], grad) for grad in weight_grads[1:])


@QUALIFIED
@pytest.mark.parametrize("checkpointed", [False, True])
def test_gtp_weight_gradient_matches_independent_columns(model_parallel, checkpointed):
    """A GTP consumer finalizes its own weight gradient from the replayed columns, also under
    a checkpoint, exactly as from independently encoded ones.

    Needs ``torchrun --nproc-per-node 2`` (real GTP sharding); skips with one rank.
    """
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        _GTP_PARAMS,
        reset_gtp_state,
    )
    from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import _make_gtp_linear

    world_size = torch.distributed.get_world_size()
    if world_size < 2:
        pytest.skip("requires at least two torchrun ranks for real GTP sharding")
    group = torch.distributed.new_group(list(range(world_size)))
    try:
        records = []
        for handoff in (False, True):
            reset_gtp_state()
            raw = mx_inputs(2048, 2048, 2)
            layer = _make_gtp_linear(2048, 128, group, fuse_wgrad_accumulation=True)
            weight = layer.weight
            assert weight.is_gtp_weight_remat and weight.is_distributed_weight
            weight.main_grad = torch.zeros(weight.shape, device="cuda", dtype=F32)
            weight.grad_added_to_main_grad = False
            weight.zero_out_wgrad = True
            (current, q, router), interval = boundary(raw)
            if not handoff:
                q = reference_operand(q, raw)
            output, loss = consumer_loss(layer, q, checkpointed)
            backward_at_exit(
                interval,
                (loss, current, router),
                (None, torch.ones_like(current), torch.ones_like(router)),
            )
            torch.cuda.synchronize()
            assert layer.weight is weight
            assert torch.count_nonzero(weight.main_grad) > 0
            grads = [g.cpu() for g in leaf_grads(raw)]
            records.append((output.detach().cpu(), weight.main_grad.cpu(), grads))

        torch.testing.assert_close(records[1][:2], records[0][:2], rtol=0, atol=0)
        assert_grads_close(records[1][2], records[0][2])
    finally:
        reset_gtp_state()
        _GTP_PARAMS.clear()
        torch.distributed.destroy_process_group(group)


@QUALIFIED
@pytest.mark.parametrize("hidden,compact", [(32, False), (96, True), (3072, False), (10240, True)])
def test_generic_norm_matches_unfused_oracle(hidden, compact):
    torch.manual_seed(947)
    rows = 96 if compact else 128
    x = torch.randn(rows, hidden, device="cuda")
    gamma = torch.randn(hidden, device="cuda", dtype=BF16)
    quantizer = mxfp8_quantizer(columnwise=False, compact=compact)
    expected_rs = (x.double().square().mean(-1) + 1.0e-5).rsqrt()
    # One identity-retained stream with zero update and a half-strength reader turns
    # residual=2*x into exactly x, isolating the production norm arithmetic.
    update = torch.zeros_like(x, dtype=BF16)
    wr_coefficients_for_bwd = torch.empty(8, device=x.device)
    zero_logits = torch.zeros(1, device=x.device)
    rmsnorm_inv_rms_for_bwd = torch.empty(rows, device=x.device, dtype=F32)
    actual = quantizer.make_empty(x.shape, dtype=BF16, device=x.device)
    actual._rowwise_scale_inv.zero_()
    if compact:
        actual._rowwise_scale_inv[rows:, : hidden // 32].fill_(0xA5)
    forward_kernel.FORWARD_KERNELS["mxfp8",][(rows,)](
        wr_input_residual=2 * x,
        wr_branch_update=update,
        wr_shortcut_addend=update,
        wr_write_logits=zero_logits,
        wr_retain_logits=None,
        wr_read_logits=(zero_logits,),
        rmsnorm_gammas=(gamma,),
        wr_output_residual=torch.empty_like(x),
        rmsnorm_bf16_outputs=(None,),
        rmsnorm_mxfp8_output_data=(actual._rowwise_data,),
        rmsnorm_mxfp8_output_scales=(actual._rowwise_scale_inv,),
        wr_shortcut_sum_for_bwd=None,
        wr_coefficients_for_bwd=wr_coefficients_for_bwd,
        rmsnorm_inv_rms_for_bwd=(rmsnorm_inv_rms_for_bwd,),
        H=hidden,
        WR_NUM_STREAMS=1,
        OUTPUT_FP8_COMPACT_SCALES_FOR_TP=(compact,),
        PAD_BLOCK=(
            triton.next_power_of_2(triton.cdiv(128 * triton.cdiv(hidden, 128), rows))
            if compact
            else 0
        ),
        CONFIG=configs._ForwardConfig(WIDTH=triton.next_power_of_2(hidden)),
        num_warps=4,
        enable_fp_fusion=False,
    )
    # Reduction order may change, but statistics must stay accurate against FP64.
    torch.testing.assert_close(rmsnorm_inv_rms_for_bwd.double(), expected_rs, rtol=2e-6, atol=0)
    # Isolate encoding: TE must receive the same FP32 prequantization values.
    expected = reference_mxfp8(
        (x * rmsnorm_inv_rms_for_bwd[:, None]) * gamma.float(), columnwise=False, compact=compact
    )
    all_bytes_equal(buffers((actual,)), buffers((expected,)))


@QUALIFIED
@pytest.mark.parametrize(
    "formats,counts", [(("both",), (2,)), (("mxfp8", "both"), (1, 1)), (("mxfp8",), (2,))]
)
def test_reads_feed_every_declared_linear_from_one_column_take(monkeypatch, formats, counts):
    """Declared Linears take each MXFP8 read directly (a "both" read is a (BF16, MXFP8) pair: BF16
    modules read its first half); per read the replay emits the columnwise operand once, every
    read in one launch, and every consumer's forward and weight gradient match TE's own
    quantization of the seam's FP32 values; a "both" read's seam backward receives its two
    halves' gradients separately (summed in the kernel)."""
    m, h = 2048, 2048
    raw = mx_inputs(m, h, len(formats))
    _, saved, _ = fwd(raw, outputs=formats)  # the same schedule's tape, for the FP32 oracle
    consumers = [tuple(linear(h, mcore=True) for _ in range(count)) for count in counts]
    reference = []
    for reader, linears in enumerate(consumers):
        x = normalized_reader(saved, raw[0], reader)
        dys = [torch.randn(m, 128, device="cuda", dtype=BF16) for _ in linears]
        outputs, weight_grads = [], []
        for layer, dy in zip(linears, dys):
            y = consume(layer, mxfp8_quantizer()(x.detach()).to_dtype(BF16).requires_grad_(True))
            y.backward(dy)
            outputs.append(y.detach())
            weight_grads.append(layer.weight.main_grad.clone())
            layer.weight.main_grad.zero_()
        reference.append((dys, outputs, weight_grads))

    launches, seam_dys = [], []
    kernel = replay_kernel.bwd_wr_writeread_recompute_mxfp8
    spy(monkeypatch, kernel, "run", lambda *a, **k: k.get("warmup") or launches.append(1))
    spy(monkeypatch, backward_kernel, "backward", lambda s, p, dys, *a, **k: seam_dys.append(dys))
    share = formats == ("mxfp8",)
    interval = ReplayInterval()
    out = run(raw, 3, return_two_outputs=share, **handoff(formats, interval))
    records = interval.pending
    slots, results, extra, halves = [], [], [], []
    for reader, (fmt, linears) in enumerate(zip(formats, consumers)):
        read = out[1 + reader]
        if share:
            assert read[0] is read[1]
            read = read[0]
        assert isinstance(read, tuple) == (fmt == "both")
        if fmt == "both":
            plain, read = read
            assert type(plain) is torch.Tensor and type(read) is not torch.Tensor
            extra.append(0.5 * plain.float())  # a BF16 module reading the same values
            halves.append((reader, [None, None]))
            plain.register_hook(lambda g, store=halves[-1][1]: store.__setitem__(0, g))
            read.register_hook(lambda g, store=halves[-1][1]: store.__setitem__(1, g))
        # Held weakly through the consumers' forwards, as a model holds it (not at all).
        slots.append(weakref.ref(column_slot(read)))
        # Megatron's [tokens, batch, hidden] layout: the consumer takes a view of the whole read.
        results.append([consume(layer, read.view(m, 1, h)).view(m, -1) for layer in linears])
    del read
    slots = [slot() for slot in slots]  # kept by the consumers' saved slots
    assert None not in slots and len(set(map(id, slots))) == len(formats)
    assert all(slot.columns is None for slot in slots) and not launches
    outputs = [y for ys in results for y in ys] + extra
    grads = [dy for dys, *_ in reference for dy in dys] + [torch.randn_like(z) for z in extra]
    backward_at_exit(interval, (*outputs, out[0]), (*grads, torch.zeros_like(out[0])))
    # One replay launch emitted every read's columns, shared by all of its consumers.
    assert len(launches) == 1 and all(slot.columns is not None for slot in slots)
    for linears, ys, (dys, y_ref, wg_ref) in zip(consumers, results, reference):
        for layer, y, expected_y, expected_wg in zip(linears, ys, y_ref, wg_ref):
            assert torch.equal(y, expected_y)
            assert torch.equal(layer.weight.main_grad, expected_wg)
    # A "both" read's seam backward got its two halves' gradients as a pair, unsummed.
    (dys,) = seam_dys
    for reader, (plain_grad, quantized_grad) in halves:
        assert plain_grad is not None and quantized_grad is not None
        first, second = dys[reader]
        assert torch.equal(first, plain_grad.reshape(m, h))
        assert torch.equal(second, quantized_grad.reshape(m, h))
    assert raw[0].grad is not None and torch.isfinite(raw[0].grad).all()
    # Backward leaves the replay interval holding no tensor, although the graph outlives it.
    assert interval.pending is None and records.checkpoint is None and not records.writes


@QUALIFIED
@pytest.mark.parametrize(
    "streams,readers,hidden,rows,residual,formats",
    [
        (3, 1, 3072, 1024, BF16, ("mxfp8",)),
        (3, 1, 1312, 1056, F32, ("bf16", "mxfp8")),  # padded scale rows and columns
        (2, 2, 160, 96, BF16, ("bf16", "mxfp8")),
        (3, 2, 4096, 2048, F32, ("bf16", "mxfp8")),
        (1, 2, 2592, 2080, BF16, ("mxfp8",)),
        (3, 2, 8192, 8192, BF16, ("mxfp8", "mxfp8")),  # keep both normalized reads for backward
    ],
)
@pytest.mark.parametrize("compact", [False, True])
def test_update_gradient_mxfp8_matches_te(
    streams, readers, hidden, rows, residual, formats, compact
):
    """The rowwise and columnwise MXFP8 update gradient, including its compact or GEMM-swizzled
    scales, matches TE quantization of the BF16 update gradient byte for byte for every update
    asking for it (a shortcut add may mix formats); the other gradients do not change."""
    updates = len(formats)
    raw = inputs(streams, readers, hidden, rows, updates=updates, residual_dtype=residual)
    with torch.no_grad():
        _, (saved, r, dys, carry) = backward_args(raw, streams)
        plain = bwd(saved, r, dys, carry)
        mixed = bwd(
            saved,
            r,
            dys,
            carry,
            wr_update_grad_formats=formats,
            output_fp8_compact_scales_for_tp=compact,
        )
    expected = reference_mxfp8(plain[1], compact=compact)
    for grad, fmt in zip(mixed[1 : 1 + updates], formats):
        if fmt == "bf16":
            assert bytes_equal(grad, plain[1])
        else:
            all_bytes_equal(buffers((grad,)), buffers((expected,)))
            assert_columns_equal((grad,), (expected,))
    all_bytes_equal((mixed[0], *mixed[1 + updates :]), (plain[0], *plain[1 + updates :]))


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize(
    "readers,retention,logits,main,missing",
    [
        (1, True, BF16, BF16, False),
        (1, False, F32, F32, False),
        (2, True, BF16, F32, False),
        (2, True, F32, BF16, True),
        (2, False, BF16, BF16, True),
    ],
)
def test_fused_wgrad_accumulation_matches_ddp(readers, retention, logits, main, missing):
    """With fuse_wgrad_accumulation the backward adds each controller and norm weight gradient
    into its parameter's DDP main_grad itself, bit for bit what autograd's cast to the parameter
    dtype and DDP's main_grad.add_ would; a missing reader's parameters stay untouched."""

    def step(fuse):
        raw = inputs(3, readers, 1280, 2048, retention=retention, logit_dtype=logits)
        params = [p for p in (*raw[2], *raw[3]) if p is not None]
        g = torch.Generator(device="cuda").manual_seed(9)
        for p in params:
            p.main_grad = torch.randn(p.shape, device="cuda", generator=g).to(main)
            p.grad_added_to_main_grad = False
        out = run(raw, 3, fuse_wgrad_accumulation=fuse)
        used = out[: readers if missing else readers + 1]
        torch.autograd.backward(used, [torch.ones_like(t) for t in used])
        for p in params:  # Megatron DDP's backward hook
            if p.grad is not None and not p.grad_added_to_main_grad:
                p.main_grad.add_(p.grad)
        return [p.main_grad for p in params], [p.grad_added_to_main_grad for p in params], raw

    plain, _, raw_plain = step(False)
    fused, flags, raw_fused = step(True)
    all_bytes_equal(plain, fused)
    assert torch.equal(raw_plain[0].grad, raw_fused[0].grad)
    # Every used parameter took the fused path; a missing reader's read and norm weight did not.
    expected = [True] * len(flags)
    if missing:  # the last reader's read logits (the last controller) and norm weight
        expected[sum(c is not None for c in raw_fused[2]) - 1] = expected[-1] = False
    assert flags == expected


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize("readers", [1, 2])
@pytest.mark.parametrize("dtype", [F32, BF16])
def test_shared_read_accumulates_both_gradients(dtype, readers):
    """Both uses of one BF16 operand contribute to its single autograd edge."""
    raw = inputs(3, readers, 2048, 2048, residual_dtype=dtype, logit_dtype=dtype, pad=0)
    out = run(raw, 3, return_two_outputs=True)
    first, second = out[readers]
    assert first is second
    g0, g1 = torch.randn_like(first), torch.randn_like(first)
    zeros = tuple(map(torch.zeros_like, out[1:readers]))
    torch.autograd.backward((*out[1:readers], first, second), (*zeros, g0, g1))
    paired = [t.grad.clone() for t in (raw[0], *raw[1])]

    raw_ref = clone_inputs(raw)
    ref = run(raw_ref, 3)
    torch.autograd.backward(ref[1 : readers + 1], (*zeros, g0 + g1))
    for actual, expected in zip(paired, (raw_ref[0].grad, *(u.grad for u in raw_ref[1]))):
        assert torch.equal(actual, expected)


@QUALIFIED
@pytest.mark.parametrize("checkpointed", [False, True])
def test_frozen_mxfp8_consumer_preserves_input_gradients(checkpointed):
    m, h = 2048, 2048
    layer = linear(h, mcore=True)
    layer.register_forward_hook(
        wide_residual.WriteReadNorm._install_replayed_columns_for_wgrad, with_kwargs=True
    )

    def project(x):
        with te.fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()):
            return layer(x)[0]

    dy = torch.randn(m, 128, device="cuda", dtype=BF16)
    gradients = []
    for trainable in (True, False):
        layer.weight.requires_grad_(trainable)
        raw = mx_inputs(m, h, 1)
        (_, x), interval = boundary(raw)
        if checkpointed:
            y = torch.utils.checkpoint.checkpoint(project, x, use_reentrant=True)
        else:
            y = project(x)
        layer.weight.main_grad.zero_()
        backward_at_exit(interval, (y,), (dy,))
        assert bool(torch.count_nonzero(layer.weight.main_grad)) == trainable
        gradients.append((raw[0].grad, raw[3][0].grad))  # Input residual and RMSNorm gamma.
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
    assert all(torch.count_nonzero(g) for g in gradients[1])


@QUALIFIED
def test_recomputed_consumer_and_retained_graph_backward():
    """A consumer re-run in backward (reentrant checkpoint) takes the read as an ordinary input and
    unpacks its replayed columns; a retained graph's second backward raises."""
    m, h = 2048, 2048
    layer = linear(h, mcore=True)
    dy = torch.randn(m, 128, device="cuda", dtype=BF16)
    consumer = lambda x: consume(layer, x)
    grads = []
    for checkpointed in (False, True):
        out, interval = boundary(mx_inputs(m, h, 1))
        if checkpointed:
            y = torch.utils.checkpoint.checkpoint(consumer, out[1], use_reentrant=True)
        else:
            y = consumer(out[1])
        layer.weight.main_grad.zero_()
        backward_at_exit(interval, (y, out[0]), (dy, torch.zeros_like(out[0])), retain_graph=T)
        grads.append(layer.weight.main_grad.clone())
        if checkpointed:  # TE re-runs inside the checkpoint: only the seam refuses
            with pytest.raises(RuntimeError, match="retained graph"):
                backward_at_exit(interval, (y, out[0]), (dy, torch.zeros_like(out[0])))
    assert torch.equal(grads[0], grads[1])


@pytest.mark.parametrize("eligible", [True, False])
def test_direct_mxfp8_consumer_selection(monkeypatch, eligible):
    """A read hooks each MXFP8 consumer once and requests its columns for replay."""

    def projection():
        linear = torch.nn.Linear(4, 4)
        linear.projection = True
        linear.parallel_mode = "column"
        linear.sequence_parallel = True
        return linear

    layers = {n: SimpleNamespace(layer_number=n) for n in range(1, 5)}

    def gemm_format(stack_config, module, layer):
        if eligible and hasattr(module, "projection") and layer.layer_number in (2, 3):
            return "mxfp8", True
        return "bf16", False

    def read(layer, *consumers):
        module = object.__new__(wide_residual.WriteReadNorm)
        torch.nn.Module.__init__(module)
        module.fuse_wgrad_accumulation = False
        monkeypatch.setattr(module, "_gemm_format", gemm_format)
        module.link_consumers(consumers, layer, None)
        return module

    with pytest.raises(RuntimeError, match="one or two linked consumers"):
        read(None)
    linear = projection()
    only = read(layers[2], linear)
    assert only.output_format == ("mxfp8" if eligible else "bf16")
    assert len(linear._forward_hooks) == eligible and not linear._forward_pre_hooks
    with pytest.raises(RuntimeError, match="at most one") if eligible else nullcontext():
        read(layers[3], linear)
    mixed = read(layers[3], torch.nn.Linear(4, 4), projection())
    assert mixed.return_two_outputs and mixed.output_format == (
        "mxfp8_bf16" if eligible else "bf16"
    )
    assert read(layers[4], projection()).output_format == "bf16"

    seen = []
    monkeypatch.setattr(wide_residual, "fused_seam", lambda *a, **k: seen.append(k))
    only.num_streams, only.eps, only.weight = 3, 1e-5, None
    only.read_map = lambda return_logits: None
    only.fp32_residual_connection = True
    only.replay_intervals = (ReplayInterval(checkpoint_residuals=False), None)
    routed = torch.empty(2048, 2048, device="meta")
    pending = PendingWideResidualWrites(None, routed, None, None, None)
    with torch.enable_grad():
        if eligible:
            short = PendingWideResidualWrites(None, routed[:1024], None, None, None)
            with pytest.raises(ValueError, match="at least 2048 tokens, got 1024"):
                only.apply_write(short)
        wide_residual.WriteReadNorm.apply_write(only, pending)
    (options,) = seen
    (slot,) = options["mxfp8_columnwise_slots"]
    assert options["outputs"] == (only.output_format,)
    assert options["fp32_residual_connection"] is True
    assert options["compact_scales_for_tp"] == (eligible,)
    assert isinstance(options["replay_interval"], ReplayInterval) == eligible
    assert (slot is not None) == eligible

    with torch.no_grad():
        only.apply_write(
            PendingWideResidualWrites(None, routed[:1], None, None, None),
            fp32_residual_connection=False,
        )
    assert seen[-1]["fp32_residual_connection"] is False
    assert seen[-1]["outputs"] == ("bf16",)
    assert seen[-1]["compact_scales_for_tp"] == (False,)


@QUALIFIED
def test_link_inference_handoff_from_weight_storage():
    from megatron.core.tensor_parallel.inference_layers import InferenceColumnParallelLinear

    config = SimpleNamespace(transformer_impl="inference_optimized", fp8_recipe="mxfp8")
    quantizer = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=False)
    weight = torch.randn(64, 128, device="cuda", dtype=BF16)

    def projection(tp_size, weight):
        linear = object.__new__(InferenceColumnParallelLinear)
        torch.nn.Module.__init__(linear)
        linear.tp_size = tp_size
        linear.weight = torch.nn.Parameter(weight)
        return linear

    local = projection(1, quantizer(weight))
    gathered = projection(2, quantizer(weight))
    plain = projection(1, weight)
    read = object.__new__(wide_residual.WriteReadNorm)
    torch.nn.Module.__init__(read)
    for consumer in (gathered, plain):
        read.link_consumers((consumer,), None, config)
        assert read.output_format == "bf16"
        read.link_consumers((consumer, local), None, config)
        assert read.output_format == "mxfp8_bf16" and read.return_two_outputs
        assert not read.requires_aligned_rows and not read.compact_scales_for_tp


def _recipe(**overrides):
    from megatron.core.extensions.transformer_engine import TEQuantizationRecipe

    return TEQuantizationRecipe(**{"fp8_quantization_recipe": Fp8Recipe.mxfp8, **overrides})


@pytest.mark.parametrize(
    "override,autocast_recipe,fmt,takes,takes_gradients",
    [
        (None, "mxfp8", "e4m3", True, True),  # no override: the layer's autocast
        (None, "mxfp8", "hybrid", True, False),  # hybrid gradients are E5M2
        (None, None, "e4m3", False, False),
        (dict(fp8_quantization_recipe=None), "mxfp8", "e4m3", False, False),  # override to BF16
        ({}, "mxfp8", "hybrid", True, True),  # MXFP8 E4M3 override inside a hybrid layer
        (dict(fp8_format="hybrid"), "mxfp8", "e4m3", True, False),
        (dict(fp8_quantization_recipe=Fp8Recipe.tensorwise), "mxfp8", "e4m3", False, False),
        (dict(recipe_attrs={"fp8_dpa": True}), "mxfp8", "e4m3", False, False),
        (dict(override_quantized_autocast=False), "mxfp8", "e4m3", True, True),  # inherits
        ({}, None, "e4m3", False, False),  # does not override a BF16 layer's autocast
        (dict(override_nonquantized_autocast=True), None, "e4m3", True, True),
        ({}, "tensorwise", "e4m3", True, True),
        (None, "tensorwise", "e4m3", False, False),
        ("evaluation", "mxfp8", "e4m3", False, False),  # another evaluation recipe
    ],
)
def test_gemm_format_follows_precision_overrides(
    monkeypatch, override, autocast_recipe, fmt, takes, takes_gradients
):
    """A seam hands a Linear MXFP8 (its read; its update gradient, which also needs E4M3) exactly
    where TE runs it MXFP8: under the layer's autocast, unless its --te-precision-config-file
    override applying there selects another recipe or precision."""
    from megatron.core.extensions import transformer_engine

    monkeypatch.setattr(transformer_engine, "TELinear", torch.nn.Linear)
    linear = torch.nn.Linear(4, 4)
    if override == "evaluation":
        evaluation = _recipe(fp8_quantization_recipe=Fp8Recipe.tensorwise)
        linear.te_quant_params = SimpleNamespace(
            training_recipe=_recipe(), evaluation_recipe=evaluation
        )
    elif override is not None:
        linear.te_quant_params = SimpleNamespace(
            training_recipe=_recipe(**override), evaluation_recipe=None
        )
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=1,
        fp8=fmt if autocast_recipe else None,
        fp8_recipe=autocast_recipe or Fp8Recipe.delayed,
    )
    layer = SimpleNamespace(config=config, layer_number=1)
    gemm_format = wide_residual.WriteReadNorm._gemm_format
    assert gemm_format(config, linear, layer) == ("mxfp8" if takes else "bf16", takes)
    assert gemm_format(config, linear, layer, output_grad=True) == (
        "mxfp8" if takes_gradients else "bf16",
        takes_gradients,
    )


def test_mxfp8_handoff_uses_effective_backward_override(monkeypatch):
    from transformer_engine.common.recipe import MXFP8BlockScaling

    from megatron.core.extensions import transformer_engine

    monkeypatch.setattr(transformer_engine, "TELinear", torch.nn.Linear)
    linear = torch.nn.Linear(4, 4)
    linear.te_quant_params = SimpleNamespace(
        training_recipe=_recipe(override_nonquantized_autocast=True), evaluation_recipe=None
    )
    # The module opens its own MXFP8 context, replacing the layer's recipe attributes.
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=1,
        fp8="e4m3",
        fp8_recipe=Fp8Recipe.mxfp8,
        fp8_recipe_attrs={"backward_override": "high_precision"},
    )
    layer = SimpleNamespace(config=config, layer_number=1)
    gemm_format = wide_residual.WriteReadNorm._gemm_format
    monkeypatch.setattr(MXFP8BlockScaling, "backward_override", None, raising=False)
    assert gemm_format(config, linear, layer) == ("mxfp8", True)
    # On a BF16 stack the new context still inherits TE's environment-derived default.
    monkeypatch.setattr(MXFP8BlockScaling, "backward_override", "high_precision")
    config.fp8 = None
    assert gemm_format(config, linear, layer) == ("bf16", False)
    assert gemm_format(config, linear, layer, output_grad=True) == ("bf16", False)


def test_write_read_norm_uses_linked_producer_format(monkeypatch):
    """Each update's declared producer determines its gradient format."""
    write = object.__new__(wide_residual.DeferredWrite)
    torch.nn.Module.__init__(write)
    write.layer_number, write.retention = 3, None
    write.write_map = lambda return_logits: None
    read = object.__new__(wide_residual.WriteReadNorm)
    torch.nn.Module.__init__(read)
    linear, layer = torch.nn.Linear(4, 4), SimpleNamespace(config=SimpleNamespace(fp8="e4m3"))
    linear.parallel_mode = "row"
    linear.sequence_parallel = True

    def gemm_format(stack_config, module, layer, *, output_grad):
        return ("mxfp8", True) if module is linear and output_grad else ("bf16", False)

    write.handoff = read.handoff = ResidualStreamHandoff()
    monkeypatch.setattr(read, "_gemm_format", gemm_format)
    read.link_producers((linear, None), layer, None)
    assert not linear._forward_hooks
    routed = linear(torch.randn(2, 4))
    shared = torch.randn_like(routed)
    write((routed, None), state=(routed,), dropout_probability=0.0, training=True, shared=shared)
    pending = read.handoff.take()
    assert pending.routed is routed and pending.shared is shared
    assert read.update_formats == ("mxfp8", "bf16")
    assert read.compact_grad_scales_for_tp
