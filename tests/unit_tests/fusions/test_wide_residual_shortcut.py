# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""FP64 and Transformer Engine parity for wide-residual shortcut fusion.

Run the GTP cases with two torchrun ranks. CUDA graph tests live in determinism/kernels.
"""

import gc
import weakref
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from megatron.core.enums import Fp8Recipe
from megatron.core.fusions.wide_residual_shortcut import (
    PendingWideResidualWrites,
    backward_kernel,
    configs,
    forward_kernel,
    fused_seam,
)
from megatron.core.fusions.wide_residual_shortcut.residual_replay import (
    ReplayInterval,
    bf16_replay_hooks,
    column_slot,
)
from megatron.core.tensor_parallel.random import (
    CheckpointWithoutOutput,
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer import wide_residual
from megatron.core.transformer.streamwise_residual_ops import streamwise_sigmoid_writeback
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    bytes_equal,
    clone_inputs,
    flatten_tensors,
)
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor

    DType = getattr(te, "DType", None)
    if DType is None or not hasattr(DType, "kFloat8E4M3"):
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


def mx_inputs(m, h, readers):
    """Three-stream MXFP8 handoff inputs with unpadded controllers."""
    return inputs(3, readers, h, m, seed=319, pad=0)


def run(raw, streams=3, epsilon=1e-5, **options):
    """Call one fused seam with the supplied replay and precision options."""
    residual, updates, controllers, gammas = raw
    shared = updates[1] if len(updates) == 2 else None
    pending = PendingWideResidualWrites(residual, updates[0], shared, *controllers[:2])
    options = {
        "reader_output_formats": ("bf16",) * len(gammas),
        "fp32_residual_connection": residual.dtype == F32,
        "return_last_reader_pair": False,
        "reader_compact_scales_for_tp": (False,) * len(gammas),
        "wr_update_grad_formats": ("bf16",) * len(updates),
        "wr_update_grad_compact_scales_for_tp": False,
        "replay_interval": None,
        "previous_replay_interval": None,
        "batch_invariant": False,
        "fuse_wgrad_accumulation": False,
        **options,
    }
    return fused_seam(
        pending, controllers[2:], gammas, wr_num_streams=streams, rmsnorm_epsilon=epsilon, **options
    )


def mx_formats(raw):
    """The projection receives MXFP8 and the optional router receives BF16."""
    return ("mxfp8", "bf16")[: len(raw[3])]


def boundary(raw):
    interval = ReplayInterval()
    return run(raw, reader_output_formats=mx_formats(raw), replay_interval=interval), interval


def backward_at_exit(interval, loss):
    interval.close_on(loss)
    loss.backward()


def fwd(raw, streams=3, **options):
    """Launch the kernel directly and return the residual, saved tape and reader operands."""
    residual, updates, controllers, gammas = raw
    options = {
        "outputs": None,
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


def backward_args(raw, streams=3):
    """Generate backward operands from a real forward and random incoming gradients."""
    current, saved, _ = fwd(raw, streams)
    dys = tuple(torch.randn_like(raw[1][0]) for _ in raw[3])
    return saved, raw[0], dys, torch.randn_like(current)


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


def all_bytes_equal(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        if a is None or b is None:
            assert a is b
        else:
            assert bytes_equal(a, b)


def written(current, saved, operands):
    """Every tensor a forward writes: residual, reader operands and the kernel-written tape."""
    tape = () if saved is None else (saved.coefficients, *saved.rstd)
    if saved is not None and saved.update_count == 2:
        tape += (saved.update,)
    return [current, *buffers(operands), *tape]


# ---------------------------------------------------------------- the FP64 reference


def reference(raw, streams, epsilon=1e-5, *, reader_dtype=BF16):
    """FP64 seam, rounded at the shortcut sum, residual and reader output boundaries."""
    residual, updates, controllers, gammas = raw
    h = updates[0].shape[-1]
    mix = [2 * controllers[0][:streams].double().sigmoid(), None]
    if controllers[1] is not None:
        mix[1] = 1 - 0.1 * (-controllers[1][:streams].double()).sigmoid()
    mix += [read[:streams].double().sigmoid() for read in controllers[2:]]
    u = updates[0] if len(updates) == 1 else (updates[0].float() + updates[1].float()).bfloat16()
    u, r = u.double(), residual.double().view(-1, streams, h)
    current = (r if mix[1] is None else mix[1][:, None] * r) + mix[0][:, None] * u[:, None]
    xs = [(read[:, None] * current).sum(1) for read in mix[2:]]
    readers = [
        ((x * (x.square().mean(-1, keepdim=True) + epsilon).rsqrt()) * g.double()).to(reader_dtype)
        for x, g in zip(xs, gammas)
    ]
    return (current.flatten(1).to(residual.dtype), *readers), (mix, u, current, xs)


def fp64_backward(raw, streams, dys, carry, *, epsilon=1e-5):
    """Differentiate in FP64 and bound cancellation in the controller reductions."""
    leaf = lambda t: None if t is None else t.detach().double().requires_grad_()
    r, us, cs, gs = leaf(raw[0]), [*map(leaf, raw[1])], [*map(leaf, raw[2])], [*map(leaf, raw[3])]
    # Low-level callers can supply FP32 dy directly. Differentiate the normalization
    # with that incoming precision, including when the public reader would be stored as BF16.
    outputs, (mix, u, current, xs) = reference(
        (r, us, cs, gs), streams, epsilon, reader_dtype=torch.float64
    )
    upstream = [
        torch.zeros_like(o) if g is None else g.to(o.dtype) for o, g in zip(outputs, (carry, *dys))
    ]
    for tensor in (current, *xs):
        tensor.retain_grad()
    torch.autograd.backward(outputs, upstream, retain_graph=True)
    with torch.no_grad():
        terms = [current.grad * u[:, None], current.grad * r.view_as(current)]
        terms += [current * x.grad[:, None] for x in xs]
    bounds = []
    for coefficient, logit, term in zip(mix, cs, terms, strict=True):
        if coefficient is None:
            bounds.append(None)
        else:
            (derivative,) = torch.autograd.grad(coefficient.sum(), logit)
            bounds.append(term.abs().sum((0, 2)) * derivative[:streams].abs())
    return [None if t is None else t.grad for t in (r, *us, *cs, *gs)], bounds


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


@torch.no_grad()
def normalized_reader(saved, previous, reader=0):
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
    x = (q.double() * saved.update.double() + x.double()).float()
    # Validate the RMS statistic before using it for a byte-exact TE cast.
    expected = (x.double().square().mean(-1) + 1e-5).rsqrt()
    torch.testing.assert_close(saved.rstd[reader].double(), expected, rtol=2e-6, atol=0)
    return (x * saved.rstd[reader][:, None]) * saved.gammas[reader].float()


def reference_mxfp8(x, *, columnwise=True, compact=False):
    quantizer = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=columnwise)
    quantizer.optimize_for_gemm = not compact
    operand = quantizer(x)
    # TE leaves unused compact scale bytes unspecified. The seam zeros its padding.
    if compact:
        rows, hidden = x.shape
        operand._rowwise_scale_inv[rows:].zero_()
        operand._rowwise_scale_inv[:, hidden // 32 :].zero_()
        if columnwise:
            operand._columnwise_scale_inv[rows // 32 :].zero_()
            operand._columnwise_scale_inv[:, hidden:].zero_()
    return operand


def assert_grads_close(actual, expected, first=(2e-5, 2e-5), fp32=(5e-4, 2e-4)):
    for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
        bf16 = getattr(a, "dtype", None) == BF16
        tolerance = (1 / 128, 1 / 128) if bf16 else first if index == 0 else fp32
        torch.testing.assert_close(a, b, rtol=tolerance[0], atol=tolerance[1])


def assert_columns_equal(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert (a is None) == (b is None)
        if a is not None:
            assert bytes_equal(a._columnwise_data, b._columnwise_data)
            assert bytes_equal(a._columnwise_scale_inv, b._columnwise_scale_inv)


# ---------------------------------------------------------------- numerics


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize(
    "streams,readers,updates,hidden,tokens,rd,ld,retention,eps",
    [
        (1, 1, 1, 32, 1024, F32, F32, T, 1e-5),
        (2, 2, 1, 288, 1024, BF16, F32, T, 1e-5),
        (3, 1, 2, 96, 1024, F32, BF16, F, 1e-5),
        (4, 2, 2, 4128, 1024, F32, F32, T, 1e-5),
        (5, 1, 1, 128, 2048, F32, F32, T, 1e-5),
        (6, 2, 1, 288, 1024, BF16, BF16, F, 1e-5),
        (3, 1, 1, 3072, 16384, F32, F32, T, 1e-3),
        (3, 2, 1, 4096, 8192, BF16, BF16, T, 1e-5),
        (3, 1, 2, 10240, 8192, F32, F32, F, 1e-5),
    ],
)
def test_seam_matches_fp64_and_replays_bit_exact(
    streams, readers, updates, hidden, tokens, rd, ld, retention, eps
):
    raw = inputs(
        streams, readers, hidden, tokens, retention=retention, updates=updates,
        residual_dtype=rd, logit_dtype=ld,
    )  # fmt: skip
    with torch.no_grad():
        expected, _ = reference(raw, streams, eps)
    dys = [torch.randn_like(t) for t in expected]
    outputs, grads = assert_replays_bit_exact(
        lambda *args: run(args, streams, eps),
        raw,
        replays=2,
        grad_outputs={f"out[{i}]": dy for i, dy in enumerate(dys)},
    )
    # FP32 to BF16 can round one ulp away from the direct FP64 cast.
    residual_tol = (2e-6, 2e-6) if rd == F32 else (1 / 128, 1e-6)
    for i, ref in enumerate(expected):
        rtol, atol = residual_tol if i == 0 else (1 / 128, 1 / 128)
        torch.testing.assert_close(outputs[f"out[{i}]"], ref, rtol=rtol, atol=atol)
    want, bounds = fp64_backward(raw, streams, dys[1:], dys[0], epsilon=eps)
    actual = [grads["in[0]"]]
    for group, tensors in enumerate(raw[1:], start=1):
        actual.extend(
            grads[f"in[{group}][{i}]"] if t is not None else None for i, t in enumerate(tensors)
        )
    assert_matches_fp64(actual, want, bounds, streams, fp32=(5e-4, 5e-4))


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize(
    "reader_dtypes,carry_grad,fp32_update",
    [
        ((None, BF16), T, F),
        ((BF16, None), T, F),
        ((BF16, BF16), F, F),
        ((F32,), T, T),
        ((BF16, F32), T, T),
        ((None,), T, T),
    ],
)
def test_backward_partial_and_fp32_gradients(reader_dtypes, carry_grad, fp32_update):
    raw = inputs(3, len(reader_dtypes), 352, 96, residual_dtype=BF16 if fp32_update else F32)
    saved, previous, dys, carry = backward_args(raw)
    if fp32_update:
        saved = replace(saved, update=saved.update.float())
    dys = tuple(dy.to(dtype) if dtype else None for dy, dtype in zip(dys, reader_dtypes))
    carry = carry if carry_grad else None
    actual = bwd(saved, previous, dys, carry)
    expected, bounds = fp64_backward(raw, 3, dys, carry)
    assert_matches_fp64(actual, expected, bounds, 3, first=(5e-4, 2e-4))


@REQUIRES_FUSED_BACKWARD
def test_retention_gradient_masks_the_next_stream():
    """A partial TMA tile can reach into the next stream, whose carry may be nonfinite."""
    hidden = 96
    saved, previous, dys, carry = backward_args(inputs(3, 1, hidden, 64))
    expected = bwd(saved, previous, dys, carry)[3]
    carry[:, 2 * hidden :] = torch.nan
    retain_grad = bwd(saved, previous, dys, carry)[3]
    assert torch.equal(retain_grad[:2], expected[:2])
    assert retain_grad[2].isnan()


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize("streams", [3, 6])
def test_backward_gradient_views(streams):
    saved, previous, (a, b), carry = backward_args(inputs(streams, 2, 128, 64), streams)
    reference = bwd(saved, previous, (a, (b, b)), carry)
    dys = (a.T.contiguous().T, (b, offset_view(b)))
    actual = bwd(saved, previous, dys, offset_view(carry))
    all_bytes_equal(actual, reference)


# ---------------------------------------------------------------- inference and validation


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
    _, (router, projection) = run(
        mx_inputs(1, 2048, 1), reader_output_formats=(fmt,), return_last_reader_pair=True
    )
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
    r, us, cs, gs = inputs(3, 1, 128)
    with pytest.raises(ValueError, match="ReplayInterval"):
        run((r, us, cs, gs), reader_output_formats=("mxfp8",))
    with torch.no_grad(), pytest.raises(ValueError, match="FP32 or BF16 residuals"):
        run((r.half(), us, cs, gs))
    with pytest.raises(ValueError, match="only the last"):
        run(inputs(3, 2), reader_output_formats=(("bf16", "bf16"), "bf16"))

    # Only backward's TMA loads require 16-byte alignment.
    expected = written(*fwd((r, us, cs, gs), inference=True))
    for shifted in ((offset_view(r), us, cs, gs), (r, (offset_view(us[0]),), cs, gs)):
        with pytest.raises(ValueError, match="16-byte aligned"):
            fwd(shifted)
        all_bytes_equal(written(*fwd(shifted, inference=True)), expected)


# ---------------------------------------------------------------- checkpoint replay scopes


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize("dtype", [F32, BF16])
def test_replay_matches_saved_states(dtype):
    """Two full intervals and a partial tail must reproduce every state and gradient."""

    def execute(replay):
        torch.manual_seed(853)
        current = torch.randn(1024, 3 * 96, device="cuda", dtype=dtype, requires_grad=True)
        leaves, outputs, states, storages = [current], [], [], []
        intervals = [ReplayInterval() for _ in range(3)] if replay else [None] * 3
        for step in range(40):
            readers, updates = SEAMS[step % len(SEAMS)]
            _, us, cs, gs = inputs(
                3, readers, updates=updates, seed=step, retention=step % 3 != 0, logit_dtype=dtype
            )
            leaves.extend(t for t in (*us, *cs, *gs) if t is not None)
            storages.append(StorageWeakRef(current.untyped_storage()))
            block, offset = divmod(step, 16)
            current, *ys = run(
                (current, us, cs, gs),
                replay_interval=intervals[block],
                previous_replay_interval=intervals[block - 1] if block and not offset else None,
            )
            states.append(current.detach().clone())
            outputs.extend(ys)
        assert any(storage.expired() for storage in storages) == replay
        # The stack closes its final interval on the ordinary streamwise write.
        update = torch.randn_like(us[0], dtype=dtype, requires_grad=True)
        logits = torch.randn(3, device="cuda", requires_grad=True)
        leaves.extend((update, logits))
        current = streamwise_sigmoid_writeback(current, update, logits, 3)
        if replay:
            intervals[-1].close_on(current)
        loss = sum(y.float().square().mean() for y in (*outputs, current))
        grads = torch.autograd.grad(loss, leaves, retain_graph=True)
        if replay:
            assert all(i.pending is None for i in intervals)
        with pytest.raises(RuntimeError, match="retained graph"):
            torch.autograd.grad(loss, leaves)
        return (*states, current, *grads)

    all_bytes_equal(execute(False), execute(True))


def test_bf16_replay_hooks_drops_abandoned_graphs_and_preserves_leaf_metadata():
    """Unmatched non-leaf tensors must not cycle-leak, while leaf parameters keep metadata."""
    output_refs, storage_refs = [], []
    with bf16_replay_hooks():
        for _ in range(10):
            x = torch.randn(32, 32, requires_grad=True)
            y = x.sigmoid()
            output_refs.append(weakref.ref(y))
            storage_refs.append(StorageWeakRef(y.untyped_storage()))
            del x, y
    gc.collect()
    assert all(ref() is None for ref in output_refs)
    assert all(storage.expired() for storage in storage_refs)

    observed = []

    class _ObservedMatmul(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h, w):
            ctx.save_for_backward(h, w)
            return torch.mm(h, w)

        @staticmethod
        def backward(ctx, grad_out):
            saved_h, saved_w = ctx.saved_tensors
            observed.append((saved_h, saved_w))
            return torch.mm(grad_out, saved_w.t()), torch.mm(saved_h.t(), grad_out)

    torch.manual_seed(41)
    x_ref = torch.randn(16, 32, requires_grad=True)
    w_ref = torch.nn.Parameter(torch.randn(32, 16))
    out_ref = torch.mm(x_ref.sigmoid(), w_ref)
    out_ref.square().sum().backward()

    x_hook = x_ref.detach().clone().requires_grad_(True)
    w_hook = torch.nn.Parameter(w_ref.detach().clone())
    w_hook.main_grad = torch.zeros_like(w_hook)
    w_hook.grad_added_to_main_grad = False
    with bf16_replay_hooks():
        h_hook = x_hook.sigmoid()
        out_hook = _ObservedMatmul.apply(h_hook, w_hook)
    out_hook.square().sum().backward()
    saved_h, saved_w = observed[0]
    assert saved_h is not h_hook and saved_h.grad_fn is None
    assert saved_w is w_hook
    assert w_hook.main_grad.shape == w_hook.shape and not w_hook.grad_added_to_main_grad
    assert torch.equal(out_hook.detach(), out_ref.detach())
    assert torch.equal(x_hook.grad, x_ref.grad)
    assert torch.equal(w_hook.grad, w_ref.grad)


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize("dtype,hidden", [(F32, 96), (BF16, 1536)])
def test_bf16_replay_hooks_end_to_end_and_activation_lifetime(dtype, hidden):
    """BF16 replay discards forward activations and reproduces outputs and gradients exactly."""

    def execute(use_hooks):
        torch.manual_seed(613)
        current = torch.randn(1024, 3 * hidden, device="cuda", dtype=dtype, requires_grad=True)
        leaves = [current]
        consumers = [
            torch.nn.Linear(hidden, hidden, bias=False, device="cuda", dtype=BF16) for _ in range(4)
        ]
        for layer in consumers:
            leaves.append(layer.weight)
        interval = ReplayInterval() if use_hooks else None
        saved_storages, forward_outputs = [], []
        consumer_idx = 0
        loss = 0
        for step in range(3):
            readers, updates = SEAMS[step]
            _, us, cs, gs = inputs(
                3,
                readers,
                hidden,
                1024,
                updates=updates,
                seed=700 + step,
                retention=step != 1,
                residual_dtype=dtype,
                logit_dtype=dtype,
            )
            leaves.extend(t for t in (*us, *cs, *gs) if t is not None)
            with bf16_replay_hooks() if use_hooks else nullcontext():
                current, *ys = run((current, us, cs, gs), replay_interval=interval)
                for idx, y in enumerate(ys):
                    forward_outputs.append(y.detach().clone())
                    # Leave the second reader on step 1 unsaved to verify ActivationSlot.used.
                    if step == 1 and idx == 1:
                        loss = loss + y.float().sum()
                    else:
                        saved_storages.append(StorageWeakRef(y.untyped_storage()))
                        out = consumers[consumer_idx](y)
                        consumer_idx += 1
                        forward_outputs.append(out.detach().clone())
                        loss = loss + out.float().square().mean()
            del ys
        del y, out
        gc.collect()
        if use_hooks:
            assert all(storage.expired() for storage in saved_storages)
        else:
            assert not any(storage.expired() for storage in saved_storages)
        loss = loss + current.float().square().mean()
        if interval is not None:
            interval.close_on(loss)
        grads = torch.autograd.grad(loss, leaves)
        return (*forward_outputs, current.detach(), *grads)

    all_bytes_equal(execute(False), execute(True))


@QUALIFIED
def test_mixed_mxfp8_and_bf16_replay_hooks_matches_reference():
    """Mixed MXFP8 and BF16 readers cooperate under bf16_replay_hooks and match reference grads."""

    def execute(use_hooks):
        torch.manual_seed(911)
        m, h = 2048, 2048
        raw0 = mx_inputs(m, h, 2)
        _, us1, cs1, gs1 = inputs(3, 1, h, m, seed=320, pad=0)
        te_layers = [linear(h, mcore=False) for _ in range(2)]
        bf16_layers = [
            torch.nn.Linear(h, 128, bias=False, device="cuda", dtype=BF16) for _ in range(2)
        ]
        interval = ReplayInterval()
        hook_ctx = bf16_replay_hooks() if use_hooks else nullcontext()
        bf16_storages = []
        with hook_ctx:
            current, mx0, bf0 = run(
                raw0, reader_output_formats=("mxfp8", "bf16"), replay_interval=interval
            )
            bf16_storages.append(StorageWeakRef(bf0.untyped_storage()))
            y_mx0 = consume(te_layers[0], mx0.view(1, m, h))
            y_bf0 = bf16_layers[0](bf0)
            current, (bf1, mx1) = run(
                (current, us1, cs1, gs1), reader_output_formats=("both",), replay_interval=interval
            )
            bf16_storages.append(StorageWeakRef(bf1.untyped_storage()))
            y_bf1 = bf16_layers[1](bf1)
            y_mx1 = consume(te_layers[1], mx1.view(1, m, h))
        del mx0, bf0, bf1, mx1
        gc.collect()
        if use_hooks:
            assert all(storage.expired() for storage in bf16_storages)
        else:
            assert not any(storage.expired() for storage in bf16_storages)
        loss = (
            current.float().square().mean()
            + y_mx0.float().square().mean()
            + y_bf0.float().square().mean()
            + y_bf1.float().square().mean()
            + y_mx1.float().square().mean()
        )
        backward_at_exit(interval, loss)
        grads = [
            *(t.grad for t in (raw0[0], *raw0[1], *raw0[2], *raw0[3], *us1, *cs1, *gs1)),
            *(layer.weight.main_grad.clone() for layer in te_layers),
            *(layer.weight.grad.clone() for layer in bf16_layers),
        ]
        return (
            current.detach(),
            y_mx0.detach(),
            y_bf0.detach(),
            y_bf1.detach(),
            y_mx1.detach(),
            *grads,
        )

    all_bytes_equal(execute(False), execute(True))


# ---------------------------------------------------------------- MXFP8 handoff


@pytest.fixture
def model_parallel(request):
    tp = getattr(request, "param", 1)
    if Utils.world_size % tp:
        pytest.skip(f"requires a multiple of {tp} GPUs")
    Utils.initialize_model_parallel(tp, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        yield tp
    finally:
        Utils.destroy_model_parallel()


def linear(h, *, mcore=True, bias=False, handoff=True):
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
    prepare_consumer(layer, handoff)
    return layer


def prepare_consumer(layer, handoff):
    """Use the production replay hook only on the fused side of the comparison."""
    layer.weight.main_grad = torch.zeros(layer.weight.shape, device="cuda", dtype=F32)
    layer.weight.grad_added_to_main_grad = False
    layer.weight.zero_out_wgrad = True
    if handoff:
        layer.register_forward_hook(
            wide_residual.WriteReadNorm._install_replayed_columns_for_wgrad, with_kwargs=True
        )


def consume(layer, q):
    with te.fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()):
        return layer(q)[0] if isinstance(layer, TELinear) else layer(q)


def leaf_grads(raw, *extra):
    return [t.grad for t in (raw[0], *raw[1], *raw[2], *raw[3])] + list(extra)


def consumer_loss(layer, operand, checkpointed):
    """Run a GDP-style checkpoint, closing it on a loss downstream of the GEMM."""
    if not checkpointed:
        output = consume(layer, operand)
        return output, output.square().sum()
    checkpoint = CheckpointWithoutOutput(fp8=MXFP8BlockScaling())
    with te.fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()):
        output = checkpoint.checkpoint(lambda x: consume(layer, x), operand)
    loss = output.square().sum()
    checkpoint.discard_output_and_register_recompute(loss)
    return output, loss


class _ReferenceQuantization(torch.autograd.Function):
    """Replace the fused activation with an independent TE cast while preserving dX."""

    @staticmethod
    def forward(ctx, operand, raw):
        _, tape, _ = fwd(raw, outputs=mx_formats(raw))
        return reference_mxfp8(normalized_reader(tape, raw[0])).to_dtype(BF16)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


@QUALIFIED
@pytest.mark.parametrize(
    "m,h,readers,mcore",
    [
        (2048, 2048, 1, T),
        (2048, 2048, 2, T),
        (16384, 3072, 2, F),
        (8192, 4096, 1, F),
        (8192, 10240, 2, T),
    ],
)
def test_mxfp8_handoff_matches_te(m, h, readers, mcore):
    """Check both MXFP8 orientations, GEMM output and all gradients against independent TE casts."""

    def step(handoff):
        raw = mx_inputs(m, h, readers)
        layer = linear(h, mcore=mcore, bias=True, handoff=handoff)
        observed = []
        layer.weight.register_post_accumulate_grad_hook(
            lambda p: observed.append(p.main_grad.clone())
        )
        (current, q, *others), interval = boundary(raw)
        slot = column_slot(q)
        assert q._columnwise_data is None and slot.columns is None
        operand = q if handoff else _ReferenceQuantization.apply(q, raw).requires_grad_(True)
        y = consume(layer, operand.view(1, m, h))
        loss = sum(
            torch.dot(t.flatten(), torch.randn_like(t).flatten()) for t in (y, current, *others)
        )
        backward_at_exit(interval, loss)
        if not handoff:
            all_bytes_equal(buffers((q,)), buffers((operand,)))
            assert_columns_equal((slot.columns,), (operand,))
        assert len(observed) == 1 and torch.equal(observed[0], layer.weight.main_grad)
        grads = leaf_grads(raw, layer.weight.main_grad, layer.bias.grad)
        return y.detach(), grads, StorageWeakRef(q._rowwise_data.untyped_storage())

    expected, ref_grads, _ = step(False)
    actual, grads, storage = step(True)
    assert torch.equal(actual, expected)
    all_bytes_equal(grads[-2:], ref_grads[-2:])
    assert_grads_close(grads[:-2], ref_grads[:-2])
    if m == 2048:
        gc.collect()
        assert storage.expired()
        all_bytes_equal(step(True)[1], grads)


@QUALIFIED
@pytest.mark.parametrize("native_fp8_weight", [False, True])
def test_checkpointed_handoff_publishes_one_weight_gradient(model_parallel, native_fp8_weight):
    """GDP checkpointing must publish the same gradient once, even from a detached alias."""
    with te.fp8_model_init(enabled=native_fp8_weight, recipe=MXFP8BlockScaling()):
        layer = linear(4096)
    observed = []
    # Use the same AccumulateGrad-node hook that Megatron DDP registers.
    accumulator = torch.autograd.graph.get_gradient_edge(layer.weight).node
    accumulator.register_hook(lambda *unused: observed.append(layer.weight.main_grad.clone()))
    weight_grads = []
    detached = torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t)
    for checkpointed, hooks in ((False, nullcontext()), (True, nullcontext()), (True, detached)):
        observed.clear()
        layer.weight.main_grad.zero_()
        (current, q, router), interval = boundary(mx_inputs(8192, 4096, 2))
        # Only the checkpoint may detach its input. The live GEMM owns its saved-tensor hook.
        with hooks:
            _, loss = consumer_loss(layer, q, checkpointed)
        del q
        if hooks is detached:
            gc.collect()
        backward_at_exit(interval, loss + current.sum() + router.sum())
        assert len(observed) == 1
        assert torch.equal(observed[0], layer.weight.main_grad)
        assert torch.count_nonzero(observed[0]) > 0
        weight_grads.append(observed[0])
    for grad in weight_grads[1:]:
        assert torch.equal(grad, weight_grads[0])


@QUALIFIED
@pytest.mark.parametrize("checkpointed", [False, True])
def test_gtp_weight_gradient_matches_independent_columns(model_parallel, checkpointed):
    """Compare sharded GTP gradients against independent TE casts on two ranks."""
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
            prepare_consumer(layer, handoff)
            (current, q, router), interval = boundary(raw)
            if not handoff:
                q = _ReferenceQuantization.apply(q, raw).requires_grad_(True)
            output, loss = consumer_loss(layer, q, checkpointed)
            backward_at_exit(interval, loss + current.sum() + router.sum())
            torch.cuda.synchronize()
            assert layer.weight is weight
            assert torch.count_nonzero(weight.main_grad) > 0
            records.append((output.detach(), weight.main_grad, leaf_grads(raw)))

        torch.testing.assert_close(records[1][:2], records[0][:2], rtol=0, atol=0)
        assert_grads_close(records[1][2], records[0][2])
    finally:
        reset_gtp_state()
        _GTP_PARAMS.clear()
        torch.distributed.destroy_process_group(group)


@QUALIFIED
def test_consumers_share_replayed_columns():
    """A single replay feeds two GEMMs and the BF16 router shares their input."""
    raw = mx_inputs(2048, 2048, 1)
    interval = ReplayInterval()
    current, (router, read) = run(raw, reader_output_formats=("both",), replay_interval=interval)
    slot = column_slot(read)
    assert slot.columns is None
    layers = [linear(2048) for _ in range(2)]
    outputs = [consume(layer, read.view(2048, 1, 2048)) for layer in layers]
    backward_at_exit(interval, current.sum() + router.sum() + sum(y.sum() for y in outputs))
    assert slot.columns is not None
    first, second = (layer.weight.main_grad for layer in layers)
    assert torch.count_nonzero(first) and torch.equal(first, second)
    assert torch.isfinite(raw[0].grad).all()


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
    """Each requested MXFP8 update gradient matches TE's cast of the BF16 gradient."""
    updates = len(formats)
    raw = inputs(streams, readers, hidden, rows, updates=updates, residual_dtype=residual)
    with torch.no_grad():
        args = backward_args(raw, streams)
        plain = bwd(*args)
        mixed = bwd(*args, wr_update_grad_formats=formats, output_fp8_compact_scales_for_tp=compact)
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
    """Fused accumulation matches DDP and leaves unused readers untouched."""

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
    out = run(raw, 3, return_last_reader_pair=True)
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
def test_frozen_and_checkpointed_mxfp8_consumer():
    """Freezing either side of a seam preserves the other side's gradient."""
    layer = linear(2048)

    def step(*, freeze_input=False, freeze_weight=False, checkpoint=False):
        layer.weight.requires_grad_(not freeze_weight)
        layer.weight.main_grad.zero_()
        raw = mx_inputs(2048, 2048, 1)
        if freeze_input:
            for t in flatten_tensors(raw).values():
                t.requires_grad_(False)
        (_, x), interval = boundary(raw)

        y = (
            torch.utils.checkpoint.checkpoint(lambda x: consume(layer, x), x, use_reentrant=True)
            if checkpoint
            else consume(layer, x)
        )
        backward_at_exit(interval, y.sum())
        assert bool(layer.weight.main_grad.count_nonzero()) == (not freeze_weight)
        return raw[0].grad, raw[3][0].grad, layer.weight.main_grad.clone()

    reference = step()
    assert all(torch.count_nonzero(g) for g in reference)
    all_bytes_equal(step(checkpoint=True), reference)
    assert torch.equal(step(freeze_input=True)[-1], reference[-1])
    for checkpoint in (False, True):
        all_bytes_equal(step(freeze_weight=True, checkpoint=checkpoint)[:2], reference[:2])


def test_mxfp8_handoff_row_requirements():
    from megatron.core.fusions.wide_residual_shortcut.api import resolve_handoff_formats

    read = SimpleNamespace(
        output_format="mxfp8", compact_scales_for_tp=True, requires_aligned_rows=True
    )
    routed = torch.empty(2048, 1, 128, device="meta")
    assert resolve_handoff_formats(routed, [read]) == (("mxfp8",), (True,))
    with pytest.raises(ValueError, match="at least 2048 tokens, got 1024"):
        resolve_handoff_formats(routed[:1024], [read])
    with torch.no_grad():
        assert resolve_handoff_formats(routed[:1], [read]) == (("bf16",), (False,))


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
    """Use the effective TE recipe. Only E4M3 supports fused update gradients."""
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


@pytest.mark.parametrize(
    "override,takes",
    [
        (None, False),  # only the custom factory knows the GEMM's format
        ({}, True),  # overrides a quantized (custom-recipe) autocast by default
        # A custom-recipe layer is quantized, so a BF16-only override does not apply.
        (dict(override_quantized_autocast=False, override_nonquantized_autocast=True), False),
    ],
)
def test_gemm_format_treats_custom_recipe_as_quantized_autocast(monkeypatch, override, takes):
    """A custom recipe runs layers under a quantized autocast, like FP8 and FP4."""
    from megatron.core.extensions import transformer_engine

    monkeypatch.setattr(transformer_engine, "TELinear", torch.nn.Linear)
    linear = torch.nn.Linear(4, 4)
    if override is not None:
        linear.te_quant_params = SimpleNamespace(
            training_recipe=_recipe(**override), evaluation_recipe=None
        )
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=1,
        custom_recipe="megatron.core.extensions.te_quantization.build_custom_recipe",
    )
    layer = SimpleNamespace(config=config, layer_number=1)
    gemm_format = wide_residual.WriteReadNorm._gemm_format
    expected = ("mxfp8" if takes else "bf16", takes)
    assert gemm_format(config, linear, layer) == expected
    assert gemm_format(config, linear, layer, output_grad=True) == expected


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
