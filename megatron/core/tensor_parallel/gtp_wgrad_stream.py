# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Dense GTP wgrad GEMMs on a side stream.

A TE ``Linear`` / ``LayerNormLinear`` backward issues its wgrad GEMM on the autograd stream
right behind its dgrad, so the next layer's dgrad (and the norm backward) queue behind work
that does not gate them. After :func:`install` (``--gtp-remat-wgrad-side-stream``) the wgrad
GEMM of a GTP weight (one whose output is a buffer from
:meth:`GTPShardedParam.get_wgrad_tensor`) runs on one side stream instead, after the compute
stream's work so far:

- Its inputs keep their compute-stream allocation and are ``record_stream``-ed to the side
  stream, so the caching allocator forms no second pool for them and frees nothing the GEMM
  still reads. The output is the GTP wgrad buffer, which its own pool already fences.
- The GEMM gets its own cuBLAS workspace: TE hands every non-grouped GEMM one shared
  workspace, which two streams must not use at once.
- The weight's reduce-scatter joins the side stream (:func:`issue_context`), and the
  end-of-backward GTP fence joins it on the compute stream (:func:`join`).

With ``install(hold_deferred=True)`` as well (``--gtp-remat-hold-gdp-in-proj-wgrad``), a
weight tagged with ``DEFER_ATTR`` (the GDP in_proj) has its wgrad GEMM and reduce-scatter held
instead (:func:`hold`, :func:`hold_finalize`): the next GDP backward scan enqueues them on the
side stream, released right before its own launch (:func:`flush`), so
the two run side by side. With no later scan, the fence (:func:`join`) enqueues them.

The math is unchanged: same GEMM, same operands, same output dtype and accumulation.
"""

from contextlib import contextmanager
from typing import Callable, Iterable, Optional

import torch

BUFFER_ATTR = "_gtp_wgrad_buffer"
"""Set on every tensor ``GTPShardedParam.get_wgrad_tensor`` hands out (not ring views)."""
DEFER_ATTR = "_gtp_wgrad_defer"
"""On a weight: hold its wgrad GEMM for the next GDP backward scan. ``get_wgrad_tensor``
copies it onto the buffer it hands out."""
PREPARE_ATTR = "_gtp_wgrad_prepare"
"""On a held GEMM's output: what the stream that runs the GEMM enqueues first (the wait for
the recycled buffer's prior use). ``get_wgrad_tensor`` leaves it to :func:`flush`, so the
compute stream never waits for the previous holder's reduce-scatter."""

_ENABLED = False
_HOLD_DEFERRED = False
_INSTALLED = False
_STREAM: Optional[torch.cuda.Stream] = None
_WORKSPACE: Optional[torch.Tensor] = None
_ON_SIDE = False
# The held wgrad: [GEMM closure, its operands, its output, held finalizers].
_HELD: Optional[list] = None
# What ran since the last take_used(): "wgrad_side_stream" (a GEMM on the side stream) and
# "hold_gdp_in_proj_wgrad" (a held GEMM).
_USED: set = set()


def active() -> bool:
    """Return True when wgrad GEMMs go to the side stream now (installed, not capturing)."""
    return _ENABLED and _INSTALLED and not torch.cuda.is_current_stream_capturing()


def hold_deferred() -> bool:
    """Return True when a ``DEFER_ATTR`` weight's wgrad GEMM is held for the next GDP scan."""
    return _ENABLED and _HOLD_DEFERRED


def _side_stream() -> torch.cuda.Stream:
    global _STREAM
    if _STREAM is None:
        _STREAM = torch.cuda.Stream(device=torch.cuda.current_device())
    return _STREAM


def _record(tensors: Iterable, stream: torch.cuda.Stream) -> None:
    """``record_stream`` every CUDA storage of ``tensors`` (plain or quantized) on ``stream``."""
    from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage

    for t in tensors:
        if isinstance(t, QuantizedTensorStorage):
            for v in vars(t).values():
                if type(v) is torch.Tensor and v.is_cuda:
                    v.record_stream(stream)
        elif isinstance(t, torch.Tensor) and t.is_cuda:
            t.record_stream(stream)


def _launch(gemms: Callable[[], object], tensors: Iterable, side: torch.cuda.Stream):
    global _ON_SIDE
    with torch.cuda.stream(side):
        _ON_SIDE = True
        try:
            result = gemms()
        finally:
            _ON_SIDE = False
    _record(tensors, side)
    return result


def run(gemms: Callable[[], object], tensors: Iterable):
    """Run ``gemms`` on the side stream after the current stream's work.

    Args:
        gemms: The GEMM launches to run.
        tensors: Every operand and output they touch.

    Returns:
        What ``gemms`` returns.
    """
    side = _side_stream()
    side.wait_stream(torch.cuda.current_stream())
    _USED.add("wgrad_side_stream")
    return _launch(gemms, tensors, side)


def hold(gemm: Callable[[], object], operands: tuple, out: torch.Tensor) -> None:
    """Hold ``gemm`` (reading ``operands``, writing ``out``) for :func:`flush`, after flushing
    any earlier one.

    The operands keep their storage until the GEMM is enqueued: each one is marked so TE's
    ``clear_tensor_data`` (run right after the GEMM call) leaves it alone.
    """
    global _HELD
    if _HELD is not None:
        flush()
    _USED.update(("wgrad_side_stream", "hold_gdp_in_proj_wgrad"))
    for t in operands:
        t._do_not_clear = True
    prepare = getattr(out, PREPARE_ATTR, None)
    if prepare is not None:
        delattr(out, PREPARE_ATTR)
        held_gemm = gemm

        def gemm():
            prepare()
            return held_gemm()

    _HELD = [gemm, operands, out, []]


def holds(wgrad) -> bool:
    """Return True if ``wgrad`` is the output of the held GEMM."""
    return _HELD is not None and wgrad is _HELD[2]


def hold_finalize(finalize: Callable[[], object]) -> None:
    """Run ``finalize`` (the weight's reduce-scatter) right after the held GEMM is enqueued."""
    _HELD[3].append(finalize)


def flush() -> None:
    """Enqueue the held GEMM on the side stream, after the current stream's work so far, then
    its finalizers. Called where the next GDP backward scan is about to launch, so the two run
    side by side, and from :func:`join`."""
    global _HELD
    if _HELD is None:
        return
    gemm, operands, out, finalizers = _HELD
    _HELD = None
    side = _side_stream()
    side.wait_stream(torch.cuda.current_stream())
    _launch(gemm, (*operands, out), side)
    for t in operands:
        del t._do_not_clear
    for finalize in finalizers:
        finalize()


@contextmanager
def issue_context(async_op: bool):
    """Where a GTP reduce-scatter is issued, so it reads the finished wgrad.

    Async: on the side stream, after the current stream's work (the reduce-scatter's own
    stream then waits on the side stream's tail). Sync: on the current stream, joined to the
    side stream first.
    """
    if _STREAM is None or not active():
        yield
        return
    cur = torch.cuda.current_stream()
    if not async_op:
        cur.wait_stream(_STREAM)
        yield
        return
    _STREAM.wait_stream(cur)
    with torch.cuda.stream(_STREAM):
        yield


def take_used() -> set:
    """Return what ran since the last call (see ``_USED``) and start over."""
    used = set(_USED)
    _USED.clear()
    return used


def join() -> None:
    """Enqueue the held GEMM, then make the current stream wait for every wgrad GEMM."""
    flush()
    if _STREAM is not None:
        torch.cuda.current_stream().wait_stream(_STREAM)


def _is_wgrad_into_gtp_buffer(args, kwargs) -> bool:
    out = kwargs.get("out")
    return (
        not args
        and out is not None
        and getattr(out, BUFFER_ATTR, False)
        and kwargs.get("layout") == "NT"
        and kwargs.get("grad", False)
        and kwargs.get("ub") is None
        and kwargs.get("extra_output") is None
        and not kwargs.get("bulk_overlap", False)
    )


def _routed(te_gemm):
    def general_gemm(A, B, *args, **kwargs):
        if active() and _is_wgrad_into_gtp_buffer(args, kwargs):
            out = kwargs["out"]
            if getattr(out, DEFER_ATTR, False):
                hold(lambda: te_gemm(A, B, **kwargs), (A, B), out)
                return out, None, None, None
            return run(lambda: te_gemm(A, B, **kwargs), (A, B, out))
        return te_gemm(A, B, *args, **kwargs)

    general_gemm.__wrapped__ = te_gemm
    return general_gemm


def _workspace_routed(get_workspace):
    def get_cublas_workspace(device, ub, grouped_gemm):
        global _WORKSPACE
        if _ON_SIDE and not ub and not grouped_gemm:
            if _WORKSPACE is None:
                _WORKSPACE = torch.empty_like(get_workspace(device, ub, grouped_gemm))
            return _WORKSPACE
        return get_workspace(device, ub, grouped_gemm)

    get_cublas_workspace.__wrapped__ = get_workspace
    return get_cublas_workspace


def install(enabled: bool = True, hold_deferred: bool = False) -> None:
    """Route TE ``Linear`` / ``LayerNormLinear`` wgrad GEMMs to the side stream, or stop.

    The TE functions are wrapped once, on the first enabling call; ``enabled=False`` leaves
    the wrappers in place but passes every GEMM through.

    Args:
        enabled: Route the GTP wgrad GEMMs to the side stream.
        hold_deferred: Also hold a ``DEFER_ATTR`` weight's GEMM for the next GDP scan.
    """
    global _ENABLED, _HOLD_DEFERRED, _INSTALLED
    _ENABLED = enabled
    _HOLD_DEFERRED = enabled and hold_deferred
    if _INSTALLED or not enabled:
        return
    from transformer_engine.pytorch.cpp_extensions import gemm
    from transformer_engine.pytorch.module import layernorm_linear, linear

    gemm.get_cublas_workspace = _workspace_routed(gemm.get_cublas_workspace)
    for module in (linear, layernorm_linear):
        module.general_gemm = _routed(module.general_gemm)
    _INSTALLED = True


__all__ = [
    "BUFFER_ATTR",
    "DEFER_ATTR",
    "PREPARE_ATTR",
    "active",
    "flush",
    "hold",
    "hold_deferred",
    "hold_finalize",
    "holds",
    "install",
    "issue_context",
    "join",
    "run",
    "take_used",
]
