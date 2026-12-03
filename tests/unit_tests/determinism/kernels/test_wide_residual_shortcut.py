# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Bitwise determinism of the fused wide-residual shortcut seams.

Poisoned CUDA-graph replay of the forward, inference, backward and final reductions, backward
scratch ownership, the checkpoint interval replay kernel, and the deferred MXFP8 weight-gradient
order. Shared inputs, runners and the FP64 reference live in
``tests/unit_tests/fusions/test_wide_residual_shortcut.py``.
"""

from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

from megatron.core.fusions.wide_residual_shortcut import (
    api,
    backward_kernel,
    configs,
    forward_kernel,
    kernel_utils,
)
from megatron.core.fusions.wide_residual_shortcut.api import check_mxfp8_call
from megatron.core.fusions.wide_residual_shortcut.replay_kernel import replay_interval
from megatron.core.fusions.wide_residual_shortcut.residual_replay import ReplayInterval
from megatron.core.inference.utils import InferenceMode
from megatron.core.transformer.wide_residual import takes_mxfp8
from tests.unit_tests.determinism.kernels.harness import seeded
from tests.unit_tests.fusions import test_wide_residual_shortcut as seam
from tests.unit_tests.fusions.test_wide_residual_shortcut import (
    BF16,
    F32,
    GPU,
    QUALIFIED,
    REQUIRES_FUSED_BACKWARD,
    F,
    T,
)

pytestmark = GPU


def graph_replay(execute, expected, fill=seam.poison_bytes):
    """Poison every captured output and verify that replay restores its bytes."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = list(execute())
    seam.replay_poisoned(graph, outputs, outputs, expected, fill)


def taped_forward(*args, **kwargs):
    """Materialize the tape with the inference schedule (one CTA per row), as an oracle."""
    choose = configs.choose_forward_config

    def same_schedule(m, h, streams, readers=1, **options):
        cfg = choose(m, h, streams, readers, **(options | {"inference": True}))
        paired = cfg.PAIRED_REDUCE and not cfg.SPLIT
        return cfg._replace(PARTS=1, SPLIT=False, PAIRED_REDUCE=paired)

    with patch.object(forward_kernel, "choose_forward_config", side_effect=same_schedule):
        return seam.fwd(*args, **kwargs, inference=False)


def forbid_backward_state(monkeypatch):
    """Fail if inference enters autograd or allocates backward state; returns a list that
    gains one entry per non-warmup forward kernel launch."""

    def forbidden(*args, **kwargs):
        raise AssertionError("inference entered autograd or allocated backward state")

    monkeypatch.setattr(api._Boundary, "apply", forbidden)
    monkeypatch.setattr(ReplayInterval, "record", forbidden)
    monkeypatch.setattr(forward_kernel, "SavedWrite", forbidden)
    observed = []

    def inspect(*args, **kwargs):
        if not kwargs.get("warmup"):
            write, readers = args[0], kwargs["read_tensors"]
            assert kwargs["saved_coefficients"] is None and write.summed_update is None
            assert all(stat is None for stat in readers.rstd)
            observed.append(True)

    for kernel in forward_kernel.FORWARD_KERNELS.values():
        seam.spy(monkeypatch, kernel, "run", inspect)
    return observed


# ---------------------------------------------------------------- poisoned graph replay

# fmt: off
# (tokens, hidden, streams, output formats, updates, inference, retention, residual dtype, epsilon)
FORWARD = [
    (33 if inf else 64, h, s, ("bf16",) * n, u, inf, s % 2 == 0, F32, 1e-5)
    for h, s, n, u, inf in [
        # Offset scalar loads (1, 1025) and masked packets (48, 288).
        (1, 4, 1, 1, T), (48, 1, 2, 1, T), (288, 3, 2, 2, F), (1025, 6, 2, 2, F),
        # Partial tile at 2052: split and unsplit inference, one and two training readers.
        (2052, 2, 2, 1, T), (2052, 4, 1, 1, T), (2052, 3, 1, 2, F), (2052, 5, 2, 2, F),
        # Wide rows: split readers, replicated column parts, and both training schedules.
        (18432, 5, 2, 1, T), (32768, 6, 1, 1, T), (32768, 1, 1, 2, F), (18432, 4, 2, 2, F),
    ]
] + [
    # Production training, mixed outputs, and prefill with a partially filled MXFP8 scale tile.
    pytest.param(*case, marks=QUALIFIED)
    for case in [
        (16384, 3072, 3, ("mxfp8",), 1, F, F, F32, 1e-5),
        (8192, 4096, 3, ("mxfp8", "bf16"), 1, F, T, F32, 1e-5),
        (8192, 10240, 3, ("bf16",), 2, F, T, F32, 1e-3),
        (2048, 3072, 3, ("bf16", "both"), 2, F, T, BF16, 1e-5),
        (32, 32, 1, ("mxfp8", "bf16"), 1, T, T, F32, 1e-5),
        (4, 3072, 3, ("mxfp8", "both"), 2, T, T, F32, 1e-5),  # split decode clusters
        (96, 10240, 3, ("mxfp8", "both"), 2, T, T, F32, 1e-5),  # shared decode cluster
        (160, 18432, 6, ("mxfp8", "bf16"), 2, F, T, F32, 1e-5),
        (1024, 10240, 3, ("both",), 1, T, T, BF16, 1e-5),
        (1056, 2048, 3, ("bf16", "mxfp8"), 2, T, T, F32, 1e-5),
        (2048, 16384, 3, ("mxfp8", "mxfp8"), 2, T, F, BF16, 1e-5),
    ]
]
# (tokens, hidden, quantized, retention, readers, updates, residual dtype, TE consumer)
INFERENCE = [
    (1, 128, F, T, 1, 1, F32, F),         # single-token decode
    (17, 14336, F, F, 2, 1, F32, F),      # unaligned row count with two readers
    (65, 7168, F, T, 1, 2, BF16, F),
    (32, 3072, T, F, 1, 1, F32, T),       # partial MXFP8 scale tile
    (64, 4096, T, T, 2, 2, F32, T),        # inference_mode through a real TE consumer
    (160, 10240, T, T, 2, 1, BF16, F),     # partial last tile after a full tile
    (1024, 3072, T, T, 1, 2, F32, T),      # full scale tiles
    (1056, 2048, T, T, 2, 1, F32, F),      # prefill with no backward state
]
# (streams, readers, hidden, rows, retention, grid, column routes, updates, dtype, second gradient)
BACKWARD = [
    (1, 1, 32, 1024, F, 1, (F,), 1, F32, F),
    (2, 2, 128, 1024, T, 64, (T, T), 2, F32, F),    # idle participant groups
    (3, 1, 4128, 1024, T, 34, (T,), 1, BF16, F),     # partial hidden tile
    (6, 2, 96, 160, T, "auto", (T, F), 1, BF16, F),  # padded scale rows
    (3, 2, 4096, 8192, F, "auto", (F, T), 2, F32, F),
    (3, 1, 10240, 8192, T, "auto", (T,), 2, BF16, F),
    (3, 2, 3072, 2048, T, "auto", (F, F), 2, F32, T),  # two gradients for one reader
    (3, 2, 10240, 2048, T, "auto", (F, F), 1, BF16, T),
]
# fmt: on
# reduction: (streams, readers, retention)
REDUCTION = [(1, 1, F), (3, 2, T), (6, 1, T), (6, 2, F)]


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


@pytest.mark.parametrize(
    "tokens,hidden,streams,formats,updates,inference,retention,dtype,epsilon", FORWARD
)
def test_forward_graph_replay(
    tokens, hidden, streams, formats, updates, inference, retention, dtype, epsilon
):
    raw = seam.inputs(
        streams, len(formats), hidden, tokens, retention=retention, updates=updates,
        residual_dtype=dtype, logit_dtype=dtype,
    )  # fmt: skip
    if hidden % 4:
        raw = (seam.offset_view(raw[0]), *raw[1:])
    options = dict(inference=inference, outputs=formats, epsilon=epsilon)
    with torch.no_grad():
        current, _, operands = seam.fwd(raw, streams, **options)
        fp64 = seam.reference(raw, streams, epsilon)[0]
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
    execute = lambda: seam.written(*seam.fwd(raw, streams, **options))
    expected, replays = [value.clone() for value in execute()], iter(range(3))

    def refresh(actual):
        if replay := next(replays):
            # Mixed register/shared-memory fragments must use the new inputs, and
            # normalization replays at different activation magnitudes.
            with torch.no_grad():
                raw[0].mul_(0.125 if replay == 1 else -8.0)
                for value in (*raw[1], *raw[2]):
                    if value is not None:
                        value.add_(0.125)
                for gamma in raw[3]:
                    gamma.mul_(0.75)
            expected[:] = [value.clone() for value in execute()]
        seam.poison_bytes(actual, 0xA5 if replay % 2 else 0x5A)

    graph_replay(execute, expected, refresh)


@pytest.mark.parametrize(
    "tokens,hidden,quantized,retention,readers,updates,dtype,consumer",
    [pytest.param(*case, marks=QUALIFIED if case[2] else ()) for case in INFERENCE],
)
def test_inference_graph_replay(
    monkeypatch, tokens, hidden, quantized, retention, readers, updates, dtype, consumer
):
    raw = seam.inputs(
        3, readers, hidden, tokens, retention=retention, updates=updates,
        residual_dtype=dtype, logit_dtype=dtype,
    )  # fmt: skip
    current, _, operands = taped_forward(raw, mxfp8_handoff=quantized)
    taped = [t.clone() for t in seam.buffers((current, *operands))]
    layer = seam.linear(hidden, mcore=True).eval() if consumer else None
    observed = forbid_backward_state(monkeypatch)
    with ExitStack() as stack:
        stack.enter_context((torch.inference_mode if tokens % 64 == 0 else torch.no_grad)())
        stack.enter_context(InferenceMode.active())
        if consumer:
            from transformer_engine.common.recipe import MXFP8BlockScaling

            stack.enter_context(seam.te.fp8_autocast(fp8_recipe=MXFP8BlockScaling()))
            assert takes_mxfp8(layer, "mxfp8")
            check_mxfp8_call(raw[1][0])
        actual = seam.invoke(raw, quantized)
        assert all(not t.requires_grad and t.grad_fn is None for t in actual)
        assert all(seam.column_slot(t) is None for t in actual)
        assert actual[0].shape == (tokens, 1, 3 * hidden)
        seam.all_bytes_equal(
            (a.reshape(-1) for a in seam.buffers(actual)), (b.reshape(-1) for b in taped)
        )
        if consumer:
            result = seam.consume(layer, actual[1])
            assert torch.equal(result, seam.consume(layer, operands[0].view(tokens, 1, hidden)))
            assert not result.requires_grad and result.grad_fn is None
            assert torch.count_nonzero(layer.weight.main_grad) == 0
        graph_replay(
            lambda: seam.buffers(seam.invoke(raw, quantized)),
            [t.clone() for t in seam.buffers(actual)],
        )
    assert observed == [True, True]


@QUALIFIED
@pytest.mark.parametrize(
    "streams,readers,hidden,rows,retention,grid,routes,updates,dtype,second", BACKWARD
)
def test_backward_graph_replay(
    streams, readers, hidden, rows, retention, grid, routes, updates, dtype, second
):
    raw = seam.inputs(
        streams, readers, hidden, rows, retention=retention, updates=updates,
        residual_dtype=dtype, logit_dtype=dtype,
    )  # fmt: skip
    _, args = seam.backward_args(raw, streams)
    if second:
        saved, previous, dys, carry = args
        dys = (*dys[:-1], (dys[-1], torch.randn_like(dys[-1])))
        args = (saved, previous, dys, carry)
    options = dict(config=grid, save_columns=routes)
    execute = lambda: seam.backward_with_scratch(*args, **options)
    eager = execute()
    assert eager.kernel.metadata.launch_cooperative_grid is False
    assert [column is not None for column in eager.columns] == list(routes)
    # The workspace (handoff words, then the admission and row-tile counters) must be
    # poisoned and reset on replay.
    words = -(-rows // 16) * (16 + readers * 16 * -(-hidden // 256)) + 1
    assert any(t.dtype == torch.int64 and t.numel() == words for t in eager.allocations)
    expected = [t.clone() for t in eager.outputs]
    # Warm up and capture on a side stream, as production graph capture does.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        execute()
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        ws = execute()
    seam.replay_poisoned(graph, ws.allocations, ws.outputs, expected)


@pytest.mark.parametrize("streams,readers,retention", REDUCTION)
def test_reduction_graph_replay(streams, readers, retention):
    rows, hidden, chunks = 1024, 128, 5
    active = (True, retention, True, readers == 2)
    lengths = tuple(streams + 3 if on else 0 for on in active)
    # Dyadic values keep every sum and product exactly representable in FP32,
    # so the independent torch formula is a bitwise oracle for either tree.
    partial = torch.arange((1 + readers + retention) * streams * chunks, device="cuda")
    partial = (partial.remainder(7).float() / 8).reshape(-1, chunks)
    coefficients = (torch.arange(8 * streams, device="cuda").remainder(3).float() + 1) / 8
    base = torch.arange(rows // 32 * hidden, device="cuda").remainder(7).float()
    gamma_partial = tuple(((base + r) / 8).reshape(rows // 32, hidden) for r in range(readers))
    planes = (0, 1, 1 + retention, 2 + retention)
    for fused_gamma in (False, True):
        outputs = tuple(torch.empty(n, device="cuda") if n else None for n in lengths)
        gamma_grads = tuple(torch.empty(hidden, device="cuda") for _ in range(readers))
        jobs, expected = [], []
        for controller, output in enumerate(outputs):
            if output is not None:
                start = planes[controller] * streams
                factors = coefficients[(4 + controller) * streams : (5 + controller) * streams]
                jobs.append((partial[start : start + streams], output, 1, 1, 0, factors, None, 0))
                reference_ = torch.zeros_like(output)
                reference_[:streams] = partial[start : start + streams].sum(1) * factors
                expected.append((output, reference_))
        if fused_gamma:
            jobs = [
                (p, out, 0, 8, 0, None, None, 0) for p, out in zip(gamma_partial, gamma_grads)
            ] + jobs
            expected.extend((out, part.sum(0)) for out, part in zip(gamma_grads, gamma_partial))
        kernel_utils.reduce_jobs(jobs)
        actual, references = zip(*expected)

        def execute():
            kernel_utils.reduce_jobs(jobs)
            return actual

        graph_replay(execute, references, seam.poison)


@REQUIRES_FUSED_BACKWARD
@pytest.mark.parametrize("explicit_grid", [False, True])
@pytest.mark.parametrize("rows,hidden,columns", [(1024, 4096, False), (8192, 10240, True)])
def test_backward_owns_independent_scratch(explicit_grid, rows, hidden, columns):
    """Independent calls and captured graphs cannot alias inputs or each other's scratch."""
    current, args = seam.backward_args(seam.inputs(3, 2, hidden, rows))
    saved, _, dys, carry = args
    grid = hidden // 128 if explicit_grid else "auto"
    options = dict(save_columns=(columns, False), config=grid)
    protected = (current, carry, *dys, saved.update, saved.coefficients, *saved.rstd, *saved.gammas)
    originals = [tensor.clone() for tensor in protected]
    first = seam.backward_with_scratch(*args, **options)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        second = seam.backward_with_scratch(*args, **options)
    storage = lambda tensors: {tensor.untyped_storage().data_ptr() for tensor in tensors}
    first_storage, second_storage = (storage(ws.allocations) for ws in (first, second))
    assert not first_storage & second_storage
    assert not (first_storage | second_storage) & storage(protected)
    for workspace in (first, second):
        assert len(workspace.outputs) - len(storage(workspace.outputs)) == 1
        assert workspace.grads[1] is workspace.grads[2]
    seam.replay_poisoned(
        graph, second.allocations, [*second.outputs, *protected], first.outputs + originals
    )


# ---------------------------------------------------------------- checkpoint interval replay


@pytest.mark.parametrize(
    "depth,streams,columns",
    [(3, 3, F), (16, 1, F)]
    + [pytest.param(d, s, T, marks=QUALIFIED) for d, s in [(1, 3), (3, 6), (16, 6)]],
)
def test_interval_replay_matches_forward_bits(depth, streams, columns):
    """Mixed one-/two-reader intervals replay original states and, with ``columns``, every
    reader's MXFP8 columns from one launch, overwriting all MX padding."""
    seeded()
    checkpoint = torch.randn(128, streams * 96, device="cuda")
    current, states, tapes = checkpoint, [checkpoint], []
    for step in range(depth):
        _, updates, controllers, gammas = seam.inputs(
            streams, 1 + step % 2, 96, 128, seed=917 + step
        )
        retain = controllers[1] if step % 3 else None
        compact = tuple(columns and (step + r) % 2 == 0 for r in range(len(gammas)))
        current, saved, readers = seam.fwd(
            (current, updates, (controllers[0], retain, *controllers[2:]), gammas),
            streams,
            outputs=("mxfp8",) * len(gammas) if columns else None,
            compact_scales_for_tp=compact,
        )
        if columns:
            for r, operand in enumerate(readers):
                assert operand._with_gemm_swizzled_scales == (not compact[r])
                reference = seam.reference_mxfp8(
                    seam.normalized_reader(saved, states[-1], r),
                    columnwise=False,
                    compact=compact[r],
                )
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
    assert [len(per_tape) for per_tape in operands] == [len(tape.rstd) for tape in tapes]
    if columns:
        # TE independently quantizes the matched FP32 forward values of every reader.
        for before, tape, per_tape in zip(states, tapes, operands):
            expected = tuple(
                seam.reference_columns(tape, before, r, compact=tape.compact_scales_for_tp[r])
                for r in range(len(per_tape))
            )
            seam.assert_columns_equal(per_tape, expected)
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


def _advance(previous, tape):
    """Emulate the forward's residual write in FP64: an RN retain product, then one FMA."""
    m, h = tape.update.shape
    c = tape.coefficients.double().view(8, tape.num_streams)
    values = previous.double().view(m, tape.num_streams, h)
    retained = (values * c[1, :, None]).float().double()
    return (retained + tape.update.double()[:, None, :] * c[0, :, None]).float().flatten(1)


@pytest.mark.parametrize(
    "value,depth,retain,readers,columns",
    [
        pytest.param(v, 3, 0.3, 1, c, marks=QUALIFIED if c else ())
        for v in (float("nan"), float("inf"), -float("inf"), 3e38, "subnormal")
        for c in (F, T)
    ]
    # 16-step intervals: two full plus a partial tail.
    + [
        pytest.param(None, 40, r, n, F, marks=REQUIRES_FUSED_BACKWARD)
        for r, n in [(0.0, 1), (0.3, 2)]
    ],
)
def test_interval_replay_matches_emulated_writes(value, depth, retain, readers, columns):
    """Replay matches the FP64-emulated forward write: exceptional values keep their class,
    finite values (and IEEE subnormals) their bits. Deep intervals (retain 0, FP32 and
    zero updates) give FP64 gradients from the replayed predecessors (no inverse reference)."""
    torch.manual_seed(1317 if value is None else 29)
    m, h, streams = 32, 96, 3
    coefficients = torch.ones(8, streams, device="cuda")
    coefficients[0].fill_(0.75)
    coefficients[1].fill_(retain)
    if value is None:
        previous = torch.randn(m, streams * h, device="cuda")
    elif value == "subnormal":
        # Normal FP32 residuals near the subnormal boundary; retention pushes them below it.
        previous = (torch.rand(m, streams * h, device="cuda") + 1) * 2.0**-126
        update = torch.rand(m, h, device="cuda") * 2.0**-130
        update[:, ::2] = 0
    else:
        previous = torch.zeros(m, streams * h, device="cuda")
        previous[0, 0] = previous[31, h + 31] = value
        update = torch.ones(m, h, device="cuda")
        update[16, 64] = value
        coefficients[2].copy_(torch.tensor([0.3, 0.2, -0.1], device="cuda"))
    states, tapes = [previous], []
    for step in range(depth):
        if value is None:
            update = torch.randn(m, h, device="cuda", dtype=BF16 if step % 2 == 0 else F32)
            if step % 7 == 0:
                update.zero_()
            coefficients = torch.rand(8, streams, device="cuda")
            coefficients[0].mul_(2)
            coefficients[1].fill_(retain)
            gammas = tuple(torch.randn(h, device="cuda", dtype=BF16) for _ in range(readers))
            rstd = tuple(torch.empty(m, device="cuda") for _ in range(readers))
        elif not tapes:
            gammas, rstd = (torch.ones(h, device="cuda", dtype=BF16),), (
                torch.ones(m, device="cuda"),
            )
        tape = kernel_utils.SavedWrite(
            update,
            coefficients.flatten(),
            gammas,
            rstd,
            (streams,) * (2 + readers),
            num_streams=streams,
        )
        for reader in range(readers if value is None else 0):
            x = seam.folded_reader(tape, states[-1], reader)
            tape.rstd[reader].copy_((x.double().square().mean(-1) + 1e-5).rsqrt().float())
        tapes.append(tape)
        states.append(_advance(states[-1], tape))
    if value == "subnormal":
        assert (states[-1] != 0).any() and (states[-1].abs() < 2.0**-126).all()
    carry = torch.randn_like(previous)
    for begin in reversed(range(0, depth, 16)):
        end = min(begin + 16, depth)
        terminal = torch.empty_like(previous)
        predecessors, _ = replay_interval(
            states[begin], tapes[begin:end], prepare_columns=columns, terminal_output=terminal
        )
        for actual, expected in zip((*predecessors, terminal), states[begin : end + 1]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
            finite = torch.isfinite(expected)
            assert torch.equal(actual[finite].view(torch.uint8), expected[finite].view(torch.uint8))
        for offset in reversed(range(end - begin) if value is None else ()):
            tape, previous = tapes[begin + offset], predecessors[offset]
            dys = tuple(torch.randn(m, h, device="cuda", dtype=BF16) for _ in range(readers))
            raw = (previous, (tape.update,), (), tape.gammas)
            expected, bounds = seam.fp64_backward(raw, streams, dys, carry, tape=tape)
            actual, _ = backward_kernel.backward(tape, previous, dys, carry)
            seam.assert_matches_fp64(actual, expected, bounds, streams, first=(5e-4, 2e-4))
            carry = actual[0]


# ---------------------------------------------------------------- MXFP8 weight gradient


@QUALIFIED
@pytest.mark.parametrize("readers", [1, 2])
def test_unpacked_columns_weight_gradient_is_deterministic(readers):
    """The consumer's backward unpacks the replayed columns and publishes its weight gradient
    once; every gradient bit repeats across runs."""
    expected = None
    for _ in range(3):
        raw = seam.mx_inputs(2048, 2048, readers)
        layer = seam.linear(2048, mcore=True)
        out = seam.boundary(raw)
        y = seam.consume(layer, out[1])
        observed = seam.observe_weight_grad(layer.weight)
        outputs = (y, out[0], *out[2:])
        torch.autograd.backward(outputs, tuple(torch.ones_like(t) for t in outputs))
        assert len(observed) == 1 and torch.equal(observed[0], layer.weight.main_grad)
        assert torch.count_nonzero(observed[0]) > 0
        actual = seam.leaf_grads(raw, layer.weight.main_grad)
        if expected is None:
            expected = [t.clone() for t in actual]
        seam.all_bytes_equal(actual, expected)
