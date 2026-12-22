# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CUDA graph and activation replay for wide-residual shortcut fusion."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from megatron.core.fusions.wide_residual_shortcut import configs, forward_kernel
from megatron.core.fusions.wide_residual_shortcut.replay_kernel import replay_interval
from megatron.core.fusions.wide_residual_shortcut.residual_replay import ReplayInterval
from megatron.core.inference.utils import InferenceMode
from tests.unit_tests.determinism.kernels.harness import seeded
from tests.unit_tests.fusions import test_wide_residual_shortcut as seam
from tests.unit_tests.fusions.test_wide_residual_shortcut import BF16, F32, GPU, QUALIFIED, F, T

pytestmark = GPU


def replay_poisoned(graph, outputs, expected, scratch=()):
    for byte in (0xA5, 0x5A, 0):
        for tensor in (*outputs, *scratch):
            tensor.view(torch.uint8).fill_(byte)
        graph.replay()
        seam.all_bytes_equal(outputs, expected)


def graph_replay(execute, expected):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = list(execute())
    replay_poisoned(graph, outputs, expected)


def taped_forward(*args, **kwargs):
    """Materialize the tape with the inference schedule (one CTA per row), as an oracle."""
    choose = configs.choose_forward_config

    def same_schedule(m, h, streams, readers=1, **options):
        cfg = choose(m, h, streams, readers, **(options | {"inference": True}))
        paired = cfg.PAIRED_REDUCE and not cfg.SPLIT
        return cfg._replace(PARTS=1, SPLIT=False, PAIRED_REDUCE=paired)

    with patch.object(forward_kernel, "choose_forward_config", side_effect=same_schedule):
        return seam.fwd(*args, **kwargs, inference=False)


# (rows, hidden, streams, output formats, updates, inference, residual dtype)
FORWARD = [
    (33, 48, 1, ("bf16", "bf16"), 1, T, F32),
    (64, 1025, 6, ("bf16", "bf16"), 2, F, F32),
    (64, 2052, 3, ("bf16",), 2, F, BF16),
    (33, 32768, 6, ("bf16",), 1, T, F32),
    pytest.param(8192, 4096, 3, ("mxfp8", "bf16"), 1, F, F32, marks=QUALIFIED),
    pytest.param(2048, 3072, 3, ("bf16", "both"), 2, F, BF16, marks=QUALIFIED),
    pytest.param(4, 3072, 3, ("mxfp8", "both"), 2, T, F32, marks=QUALIFIED),
    pytest.param(96, 10240, 3, ("mxfp8", "both"), 2, T, F32, marks=QUALIFIED),
    pytest.param(1056, 2048, 3, ("bf16", "mxfp8"), 2, T, BF16, marks=QUALIFIED),
]


@pytest.mark.skipif(seam.te is None, reason="requires Transformer Engine")
def test_mm_mxfp8_te_dtype_dispatch(monkeypatch):
    """TE MXFP8 input dispatch resolves kFloat8E4M3 across TE versions and rejects E5M2."""
    import transformer_engine.pytorch as te
    import transformer_engine_torch as tex

    from megatron.core.fusions.wide_residual_shortcut.kernel_utils import allocate_operand
    from megatron.core.inference.quantization import utils as qutils
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

    rows, hidden = 32, 128
    operand = allocate_operand((rows, hidden), device="cuda", rowwise=True, columnwise=False)
    operand._rowwise_data.fill_(0x3C)
    operand._rowwise_scale_inv.fill_(127)
    scale_dtype = getattr(torch, "float8_e8m0fnu", torch.uint8)
    weight = MXFP8Tensor(
        torch.empty((rows, hidden), device="cuda", dtype=torch.float8_e4m3fn),
        torch.empty((rows * (hidden // 32),), device="cuda", dtype=scale_dtype),
        backend="triton",
    )

    captured = []

    def fake_mm(x_mxfp8, w, out=None):
        captured.append((x_mxfp8.data, x_mxfp8.scale, w))
        return torch.zeros((rows, rows), device="cuda", dtype=BF16)

    monkeypatch.setattr(qutils, "HAVE_TORCH_SCALED_MM", True)
    monkeypatch.setattr(qutils, "_mm_mxfp8_torch", fake_mm)
    monkeypatch.setattr(
        MXFP8Tensor, "from_bf16", lambda *a, **k: pytest.fail("unexpected BF16 cast")
    )

    modes = [False, True] if hasattr(tex, "DType") else [False]
    for drop_te_dtype in modes:
        captured.clear()
        ctx = (
            patch.object(te, "DType", None, create=True)
            if drop_te_dtype
            else patch.object(qutils, "HAVE_TE", True)
        )
        with ctx:
            out = qutils.mm_mxfp8(operand.view(rows, 1, hidden), weight)
        assert out.shape == (rows, 1, rows)
        assert len(captured) == 1
        assert torch.equal(
            captured[0][0].view(torch.uint8), operand._rowwise_data.view(rows, hidden)
        )
        assert torch.equal(captured[0][1].view(torch.uint8), operand._rowwise_scale_inv.view(-1))

    e5m2 = getattr(getattr(te, "DType", None), "kFloat8E5M2", None)
    if e5m2 is None:
        e5m2 = tex.DType.kFloat8E5M2
    operand._fp8_dtype = e5m2
    with pytest.raises(ValueError, match="rowwise E4M3"):
        qutils.mm_mxfp8(operand.view(rows, 1, hidden), weight)


@QUALIFIED
@pytest.mark.parametrize("rows,hidden", [(1, 2048), (16, 3072), (33, 160), (128, 96), (129, 256)])
def test_inference_mxfp8_matches_fp32_cast(rows, hidden):
    """Check the fused cast against TE's FP32 quantizer, including the partial scale tile."""
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
    from megatron.core.inference.quantization.utils import mm_mxfp8

    raw = seam.inputs(3, 1, hidden, rows)

    weight = MXFP8Tensor.from_bf16(
        torch.randn(128, hidden, device="cuda", dtype=BF16), backend="triton"
    )

    def execute():
        _, _, (mx,) = seam.fwd(raw, outputs=("mxfp8",), inference=True)
        with patch.object(MXFP8Tensor, "from_bf16", side_effect=AssertionError("unexpected cast")):
            result = mm_mxfp8(mx.view(rows, 1, hidden), weight)
        return mx._rowwise_data, mx._rowwise_scale_inv, result

    # Recover the FP32 normalization before casting. Pad only the TE reference so its
    # quantizer accepts the shape and every unused scale corresponds to an all-zero group.
    _, saved, _ = taped_forward(raw)
    normalized = seam.normalized_reader(saved, raw[0])
    padded = torch.nn.functional.pad(normalized, (0, -hidden % 128, 0, -rows % 128))
    reference = seam.reference_mxfp8(padded, columnwise=False)
    data, scales = (
        reference._rowwise_data[:rows, :hidden].contiguous(),
        reference._rowwise_scale_inv,
    )
    operand = MXFP8Tensor(
        data.view(torch.float8_e4m3fn), scales.view(-1).view(weight.scale.dtype), backend="triton"
    )
    expected = [data, scales, mm_mxfp8(operand, weight)]
    seam.all_bytes_equal(execute(), expected)
    graph_replay(execute, expected)


@pytest.mark.parametrize("tokens,hidden,streams,formats,updates,inference,dtype", FORWARD)
@torch.no_grad()
def test_forward_graph_replay(tokens, hidden, streams, formats, updates, inference, dtype):
    raw = seam.inputs(
        streams,
        len(formats),
        hidden,
        tokens,
        updates=updates,
        residual_dtype=dtype,
        logit_dtype=dtype,
    )
    if hidden % 4:
        raw = (seam.offset_view(raw[0]), *raw[1:])

    def execute():
        return seam.fwd(raw, streams, inference=inference, outputs=formats)

    current, _, operands = execute()
    fp64 = seam.reference(raw, streams)[0]
    exact = (2e-6, 2e-6) if dtype == F32 else (1 / 128, 1e-6)
    torch.testing.assert_close(current, fp64[0], rtol=exact[0], atol=exact[1])
    for reader, expected in zip(operands, fp64[1:], strict=True):
        operands_for_reader = reader if isinstance(reader, tuple) else (reader,)
        for operand in operands_for_reader:
            if type(operand) is torch.Tensor:
                torch.testing.assert_close(operand, expected, rtol=1 / 128, atol=1 / 128)
            else:
                error = (operand.dequantize().float() - expected.float()).norm()
                assert error / expected.float().norm() < 0.04
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = seam.written(*execute())
    # Replay must pick up new inputs at the same addresses.
    for scale in (1, -0.125):
        raw[0].mul_(scale)
        replay_poisoned(graph, actual, seam.written(*execute()))


@pytest.mark.parametrize("quantized", [False, pytest.param(True, marks=QUALIFIED)])
def test_inference_graph_replay(monkeypatch, quantized):
    """The public inference path runs under graph capture without recording backward state."""

    monkeypatch.setattr(
        ReplayInterval, "record", lambda *a, **k: pytest.fail("recorded training state")
    )
    raw = seam.inputs(3, 2, 4096, 64)
    formats = seam.mx_formats(raw) if quantized else ("bf16", "bf16")
    with torch.inference_mode(), InferenceMode.active():
        actual = seam.run(raw, reader_output_formats=formats)
        assert all(not t.requires_grad and seam.column_slot(t) is None for t in actual)
        graph_replay(
            lambda: seam.buffers(seam.run(raw, reader_output_formats=formats)),
            list(seam.buffers(actual)),
        )


@QUALIFIED
@pytest.mark.parametrize(
    "rows,hidden,streams,routes,updates,dtype,grid,second",
    [
        (1024, 128, 2, (T, T), 2, F32, 64, F),
        (160, 96, 6, (T, F), 1, BF16, "auto", F),
        (2048, 3072, 3, (F, F), 2, F32, "auto", T),
        (8192, 4096, 3, (F, T), 2, F32, "auto", F),
        (8192, 10240, 3, (T,), 1, BF16, "auto", F),
    ],
)
@torch.no_grad()
def test_backward_graph_replay(rows, hidden, streams, routes, updates, dtype, grid, second):
    raw = seam.inputs(
        streams, len(routes), hidden, rows, updates=updates, residual_dtype=dtype, logit_dtype=dtype
    )
    saved, previous, dys, carry = seam.backward_args(raw, streams)
    if second:
        dys = (*dys[:-1], (dys[-1], torch.randn_like(dys[-1])))

    def execute(tape):
        _, (columns,) = replay_interval(previous, (tape,), prepare_columns=(routes,))
        grads = seam.bwd(tape, previous, dys, carry, grid=grid)
        assert tuple(c is not None for c in columns) == routes
        return list(seam.buffers((grads, columns), columnwise=True))

    def capture(tape):
        expected = execute(tape)
        graph = torch.cuda.CUDAGraph()
        scratch = []
        # Backward allocates its reduction buffers and counters from the saved coefficients.
        new_empty = tape.coefficients.new_empty

        def allocate(*args, **kwargs):
            tensor = new_empty(*args, **kwargs)
            scratch.append(tensor)
            return tensor

        with patch.object(tape.coefficients, "new_empty", allocate), torch.cuda.graph(graph):
            actual = execute(tape)
        assert scratch
        return graph, actual, expected, scratch

    original = capture(saved)
    if rows >= 8192:
        # Capturing a different update must leave the first graph's TMA descriptor intact.
        changed = replace(saved, update=-saved.update)  # Keep graph inputs live through replay.
        rebound = capture(changed)
        assert not torch.equal(original[2][1 + updates], rebound[2][1 + updates])
        replay_poisoned(*rebound)
    replay_poisoned(*original)


# ---------------------------------------------------------------- checkpoint interval replay


@pytest.mark.parametrize(
    "depth,streams,columns,hidden,dtype",
    [(3, 3, F, 96, F32), (16, 1, F, 96, F32), (3, 3, F, 1536, BF16), (3, 3, F, 1536, F32)]
    + [pytest.param(d, s, T, 96, F32, marks=QUALIFIED) for d, s in [(1, 3), (3, 6), (16, 6)]],
)
def test_interval_replay_matches_forward_bits(depth, streams, columns, hidden, dtype):
    """Mixed one-/two-reader intervals replay original states and, with ``columns``, every
    reader's MXFP8 columns from one launch, overwriting all MX padding."""
    seeded()
    checkpoint = torch.randn(128, streams * hidden, device="cuda", dtype=dtype)
    current, states, tapes, references = checkpoint, [checkpoint], [], []
    for step in range(depth):
        _, updates, controllers, gammas = seam.inputs(
            streams,
            1 + step % 2,
            hidden,
            128,
            retention=step % 3 != 0,
            seed=917 + step,
            residual_dtype=dtype,
            logit_dtype=dtype,
        )
        compact = tuple(columns and (step + r) % 2 == 0 for r in range(len(gammas)))
        current, saved, readers = seam.fwd(
            (current, updates, controllers, gammas),
            streams,
            outputs=("mxfp8",) * len(gammas) if columns else None,
            output_fp8_compact_scales_for_tp=compact,
        )
        if columns:
            references.append([])
            for r, operand in enumerate(readers):
                assert operand._with_gemm_swizzled_scales == (not compact[r])
                reference = seam.reference_mxfp8(
                    seam.normalized_reader(saved, states[-1], r), compact=compact[r]
                )
                references[-1].append(reference)
                seam.all_bytes_equal(seam.buffers((operand,)), seam.buffers((reference,)))
        tapes.append(saved)
        states.append(current)
    terminal = torch.empty_like(checkpoint)
    requests = tuple((columns,) * len(tape.rstd) for tape in tapes)
    previous, operands = replay_interval(
        checkpoint, tapes, prepare_columns=requests, terminal_output=terminal
    )
    assert previous[0] is checkpoint
    seam.all_bytes_equal((*previous, terminal), states)
    if columns:
        for actual, expected in zip(operands, references, strict=True):
            seam.assert_columns_equal(actual, expected)
    expected = [*states[1:], *(t.clone() for t in seam.buffers(operands, columnwise=True))]

    def execute():
        replay_interval(
            checkpoint,
            tapes,
            outputs=previous[1:],
            columns=operands,
            prepare_columns=requests,
            terminal_output=terminal,
        )
        return (*previous[1:], terminal, *seam.buffers(operands, columnwise=True))

    graph_replay(execute, expected)


@pytest.mark.parametrize(
    "mixed,hidden,dtype",
    [
        (False, 96, F32),
        (False, 1536, BF16),
        (False, 1536, F32),
        pytest.param(True, 256, F32, marks=QUALIFIED),
    ],
)
def test_interval_replay_bf16_and_mixed_readers_graph_replay(mixed, hidden, dtype):
    """BF16-only and mixed MXFP8/BF16 reader replay match forward bits under poisoned graph replay."""
    seeded()
    streams, m = 3, 128
    checkpoint = torch.randn(m, streams * hidden, device="cuda", dtype=dtype)
    current, states, tapes = checkpoint, [checkpoint], []
    bf16_refs, mx_refs = [], []
    col_reqs, bf16_reqs = [], []
    # Cover single-reader, two-reader, MXFP8-only, BF16-only, and dual ("both") readers.
    step_formats = (
        (("mxfp8", "bf16"), ("both",), ("bf16", "mxfp8"))
        if mixed
        else (("bf16",), ("bf16", "bf16"), ("bf16",))
    )
    for step, formats in enumerate(step_formats):
        _, updates, controllers, gammas = seam.inputs(
            streams,
            len(formats),
            hidden,
            m,
            retention=step != 1,
            seed=1100 + step,
            residual_dtype=dtype,
            logit_dtype=dtype,
        )
        compact = tuple(mixed and (step + r) % 2 == 0 for r in range(len(formats)))
        current, saved, readers = seam.fwd(
            (current, updates, controllers, gammas),
            streams,
            outputs=formats,
            output_fp8_compact_scales_for_tp=compact,
        )
        step_col_req, step_bf16_req = [], []
        step_mx_ref, step_bf16_ref = [], []
        for r, (fmt, operand) in enumerate(zip(formats, readers, strict=True)):
            want_col = fmt in ("mxfp8", "both")
            want_bf16 = fmt in ("bf16", "both") and not (not mixed and step == 1 and r == 1)
            step_col_req.append(want_col)
            step_bf16_req.append(want_bf16)
            mx_op, bf16_op = (
                operand
                if isinstance(operand, tuple)
                else ((operand, None) if fmt == "mxfp8" else (None, operand))
            )
            step_bf16_ref.append(bf16_op if want_bf16 else None)
            if want_col:
                assert mx_op._with_gemm_swizzled_scales == (not compact[r])
                ref = seam.reference_mxfp8(
                    seam.normalized_reader(saved, states[-1], r), compact=compact[r]
                )
                seam.all_bytes_equal(seam.buffers((mx_op,)), seam.buffers((ref,)))
                step_mx_ref.append(ref)
            else:
                step_mx_ref.append(None)
        col_reqs.append(tuple(step_col_req))
        bf16_reqs.append(tuple(step_bf16_req))
        mx_refs.append(step_mx_ref)
        bf16_refs.append(step_bf16_ref)
        tapes.append(saved)
        states.append(current)

    terminal = torch.empty_like(checkpoint)
    previous, operands, bf16_acts = replay_interval(
        checkpoint,
        tapes,
        prepare_columns=tuple(col_reqs),
        prepare_bf16=tuple(bf16_reqs),
        terminal_output=terminal,
    )
    assert previous[0] is checkpoint
    seam.all_bytes_equal((*previous, terminal), states)
    for actual_cols, expected_cols in zip(operands, mx_refs, strict=True):
        for col, ref in zip(actual_cols, expected_cols, strict=True):
            if ref is None:
                assert col is None
            else:
                seam.assert_columns_equal((col,), (ref,))
    for actual_bf16, expected_bf16 in zip(bf16_acts, bf16_refs, strict=True):
        seam.all_bytes_equal(actual_bf16, expected_bf16)

    bf16_buffers = [t for per_tape in bf16_acts for t in per_tape if t is not None]
    expected = [
        *states[1:],
        *(t.clone() for t in seam.buffers(operands, columnwise=True)),
        *(t.clone() for t in bf16_buffers),
    ]

    def execute():
        replay_interval(
            checkpoint,
            tapes,
            outputs=previous[1:],
            columns=operands,
            bf16_outputs=bf16_acts,
            prepare_columns=tuple(col_reqs),
            prepare_bf16=tuple(bf16_reqs),
            terminal_output=terminal,
        )
        return (*previous[1:], terminal, *seam.buffers(operands, columnwise=True), *bf16_buffers)

    graph_replay(execute, expected)


@pytest.mark.parametrize("columns", [False, pytest.param(True, marks=QUALIFIED)])
def test_interval_replay_preserves_exceptional_values(columns):
    """Replay must propagate nonfinite and subnormal residuals like the forward kernel."""
    initial, updates, controllers, gammas = seam.inputs(3, 1, 96, 32)
    with torch.no_grad():
        initial.fill_(2.0**-130)
        initial[:4, 0] = torch.tensor([torch.nan, torch.inf, -torch.inf, 3e38], device="cuda")
        updates[0].zero_()
        expected, tape, _ = seam.fwd((initial, updates, controllers, gammas))
        actual = torch.empty_like(initial)
        replay_interval(initial, [tape], prepare_columns=((columns,),), terminal_output=actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.count_nonzero(actual[4:])
