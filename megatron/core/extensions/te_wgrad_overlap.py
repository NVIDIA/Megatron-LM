# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Run the wgrad GEMM of selected TE ``Linear`` layers next to their dgrad GEMM.

Transformer Engine's ``Linear`` backward runs its dgrad GEMM (dx = dy W) and then its wgrad GEMM
(dW = dy^T x) on one stream. A dgrad with few output tiles and a long reduction leaves most of the
GPU idle in its last wave. DeepSeek-V4's query up-projection (wq_b, 1280 -> 32768 features) is the
case this was written for: at 4096 tokens per rank its MXFP8 dgrad (cuBLAS M=1280, N=4096,
K=32768) is 320 output tiles of 128x128, 2.1 waves on a GB300's 152 SMs, so for the last third
of the kernel 16 SMs work and 136 wait. cuBLASLt has nothing better for that shape: its own
split-K algorithms (with a reduction kernel) are 10-60% slower, and its other heuristic
candidates are no faster.

A layer opted in with ``enable(module)`` launches its wgrad GEMM on a side stream forked from the
backward stream just before the dgrad GEMM and joined right after the wgrad GEMM. The two GEMMs
read the same (already quantized) output gradient and write different tensors, so they can run
concurrently: the wgrad's tiles fill the SMs that the dgrad's last wave leaves idle. Both run the
same kernels on the same inputs as before, so outputs and gradients are bit-identical. Everything
after the layer's backward is ordered after both GEMMs, as before; only the order between the two
changes.

Scope: TE's autograd node of the layer gets a pre-hook and a post-hook (registered by a forward
hook on the module), which open and close a scope around exactly that node's backward; the
autograd engine runs a node's pre-hooks, the node and its post-hooks back to back on one thread.
Inside the scope, a wrapper of ``general_gemm`` in TE's ``linear`` module (TE's backward calls it
for both GEMMs) records the fork event at the dgrad (layout ``NN``) and runs the following wgrad
(layout ``NT``) on the side stream. GEMMs outside such a scope, and wgrads that would allocate
their output (no fused ``main_grad`` accumulation), take a bias gradient or use Userbuffers, run
as before. The side-stream wgrad reads tensors of the backward stream (the input, the output
gradient, ``main_grad``) and allocates nothing that outlives the call; the immediate join keeps
every later use and free of those tensors on the backward stream ordered after it.

The side stream has its own cuBLAS workspace (TE's workspace is shared by all its GEMMs, and the
dgrad may be using it concurrently): the size of TE's (32 MiB on Hopper and newer), allocated with
the side stream when the first layer opts in, outside any CUDA-graph capture.

CUDA graphs: the fork and the join are event waits, which stream capture turns into graph edges;
no host synchronization. The full-iteration graph (``cuda_graph_impl="full_iteration"``) captures
the two GEMMs as parallel branches.
"""

import contextlib
import functools
import importlib
import inspect
import logging
import threading
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# TE module whose backward calls ``general_gemm`` for its dgrad and wgrad GEMMs.
_TE_LINEAR_MODULE = "transformer_engine.pytorch.module.linear"
# TE module that defines ``general_gemm`` and the workspace it fetches per call.
_TE_GEMM_MODULE = "transformer_engine.pytorch.cpp_extensions.gemm"
# Class name of the autograd node of TE's ``_Linear`` function (torch appends "Backward").
_TE_LINEAR_NODE = "_LinearBackward"
# Marks the installed ``general_gemm`` wrapper.
_WRAPPER_ATTR = "_mcore_wgrad_overlap_wrapper"
# Set on a module that ``enable`` opted in (holds its forward-hook handle).
ENABLED_ATTR = "_mcore_wgrad_overlap"

# Side stream and its cuBLAS workspace, per device index.
_SIDE_STREAMS: Dict[int, torch.cuda.Stream] = {}
_SIDE_WORKSPACES: Dict[int, torch.Tensor] = {}

_warned = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(message)


class _Scope:
    """The backward of one opted-in layer: the fork point recorded at its dgrad GEMM."""

    __slots__ = ("fork",)

    def __init__(self) -> None:
        self.fork: Optional[Tuple[torch.cuda.Stream, torch.cuda.Event]] = None


# The open scope of the backward running on this thread (autograd runs a device's nodes on one
# thread; hooks, the node and its GEMM calls share it).
_state = threading.local()


def _current_scope() -> Optional[_Scope]:
    return getattr(_state, "scope", None)


def _enter_scope(grad_outputs):
    """Pre-hook of an opted-in layer's TE autograd node."""
    _state.scope = _Scope()


def _exit_scope(grad_inputs, grad_outputs):
    """Post-hook of an opted-in layer's TE autograd node."""
    _state.scope = None


@contextlib.contextmanager
def _side_workspace(device_index: int):
    """Hand TE's ``general_gemm`` the side stream's cuBLAS workspace instead of the shared one."""
    gemm_module = importlib.import_module(_TE_GEMM_MODULE)
    get_cublas_workspace = gemm_module.get_cublas_workspace
    workspace = _SIDE_WORKSPACES[device_index]

    def side_workspace(device, ub, grouped_gemm):
        if ub or grouped_gemm or device != device_index:
            return get_cublas_workspace(device, ub, grouped_gemm)
        return workspace

    gemm_module.get_cublas_workspace = side_workspace
    try:
        yield
    finally:
        gemm_module.get_cublas_workspace = get_cublas_workspace


def _plain_call(kwargs) -> bool:
    """A GEMM call without Userbuffers communication (the only kind the overlap handles)."""
    return (
        kwargs.get("grad", False)
        and kwargs.get("ub") is None
        and kwargs.get("ub_type") is None
        and kwargs.get("extra_output") is None
        and not kwargs.get("bulk_overlap", False)
    )


def _wrap_general_gemm(general_gemm):
    """Wrap TE's ``general_gemm`` to run an opted-in layer's wgrad next to its dgrad."""

    @functools.wraps(general_gemm)
    def wrapper(A, B, *args, **kwargs):
        scope = _current_scope()
        # TE's Linear backward passes everything but the two operands by keyword.
        if scope is None or args or not _plain_call(kwargs):
            return general_gemm(A, B, *args, **kwargs)
        layout = kwargs.get("layout", "TN")
        if layout == "NN":
            # dgrad: the output gradient is quantized; the wgrad may start from here on.
            main = torch.cuda.current_stream()
            fork = torch.cuda.Event()
            fork.record(main)
            scope.fork = (main, fork)
            return general_gemm(A, B, **kwargs)
        fork, scope.fork = scope.fork, None
        if (
            layout != "NT"
            or fork is None
            # The wgrad accumulates into (or overwrites) a given buffer: main_grad.
            or kwargs.get("out") is None
            or kwargs.get("bias") is not None
            or fork[0] != torch.cuda.current_stream()
        ):
            return general_gemm(A, B, **kwargs)
        main, fork_event = fork
        side = _SIDE_STREAMS.get(main.device.index)
        if side is None:
            return general_gemm(A, B, **kwargs)
        side.wait_event(fork_event)
        with torch.cuda.stream(side), _side_workspace(main.device.index):
            result = general_gemm(A, B, **kwargs)
        join = torch.cuda.Event()
        join.record(side)
        main.wait_event(join)
        return result

    setattr(wrapper, _WRAPPER_ATTR, True)
    return wrapper


def _install() -> bool:
    """Wrap ``general_gemm`` in TE's linear module (idempotent); False if TE does not fit."""
    try:
        linear_module = importlib.import_module(_TE_LINEAR_MODULE)
        gemm_module = importlib.import_module(_TE_GEMM_MODULE)
    except ImportError:
        return False
    general_gemm = getattr(linear_module, "general_gemm", None)
    if general_gemm is None or not all(
        hasattr(gemm_module, name)
        for name in ("get_cublas_workspace", "get_cublas_workspace_size_bytes")
    ):
        return False
    if getattr(general_gemm, _WRAPPER_ATTR, False):
        return True
    # TE versions whose general_gemm takes the workspace from its caller are not supported.
    if "workspace" in inspect.signature(general_gemm).parameters:
        return False
    linear_module.general_gemm = _wrap_general_gemm(general_gemm)
    return True


def _side_stream(device_index: int) -> torch.cuda.Stream:
    """The side stream of a device and its cuBLAS workspace (created on first use)."""
    stream = _SIDE_STREAMS.get(device_index)
    if stream is None:
        gemm_module = importlib.import_module(_TE_GEMM_MODULE)
        with torch.cuda.device(device_index):
            stream = torch.cuda.Stream(device=device_index)
            _SIDE_WORKSPACES[device_index] = torch.empty(
                gemm_module.get_cublas_workspace_size_bytes(),
                dtype=torch.uint8,
                device=f"cuda:{device_index}",
            )
        _SIDE_STREAMS[device_index] = stream
    return stream


def attach(output: torch.Tensor) -> bool:
    """Scope the backward of the TE ``Linear`` that produced ``output``; False if not one."""
    node = getattr(output, "grad_fn", None)
    if node is None or type(node).__name__ != _TE_LINEAR_NODE:
        return False
    node.register_prehook(_enter_scope)
    node.register_hook(_exit_scope)
    return True


def _forward_hook(module, args, output):
    if not torch.is_grad_enabled():
        return
    out = output[0] if isinstance(output, (tuple, list)) else output
    if isinstance(out, torch.Tensor) and out.requires_grad:
        attach(out)


def enable(module: torch.nn.Module) -> bool:
    """Opt a TE ``Linear`` in: its wgrad GEMM runs on a side stream next to its dgrad GEMM.

    Call it once, at construction (outside CUDA-graph capture). Returns whether the layer is
    opted in. Layers that are not TE ``Linear`` modules, layers that delay their wgrad
    (``delay_wgrad_compute``), batch-invariant mode, and TE versions this was not written for
    are left unchanged, with a warning.
    """
    if getattr(module, ENABLED_ATTR, None) is not None:
        return True
    try:
        import transformer_engine.pytorch as te
    except ImportError:
        te = None
    if te is None or not isinstance(module, te.Linear) or not torch.cuda.is_available():
        _warn_once(
            "module",
            "te_wgrad_overlap: only Transformer Engine Linear layers on CUDA can run their wgrad "
            "next to their dgrad; leaving the layer unchanged.",
        )
        return False
    config = getattr(module, "config", None)
    if getattr(config, "delay_wgrad_compute", False) or getattr(
        module, "delay_wgrad_compute", False
    ):
        _warn_once(
            "delay_wgrad_compute",
            "te_wgrad_overlap: the layer delays its wgrad (delay_wgrad_compute); leaving it "
            "unchanged.",
        )
        return False
    if getattr(config, "batch_invariant_mode", False):
        _warn_once("batch_invariant_mode", "te_wgrad_overlap is ignored in batch-invariant mode.")
        return False
    if not _install():
        _warn_once(
            "te",
            "te_wgrad_overlap: this Transformer Engine version has no general_gemm in its linear "
            "module that fetches its own cuBLAS workspace; leaving the layer unchanged.",
        )
        return False
    _side_stream(torch.cuda.current_device())
    setattr(module, ENABLED_ATTR, module.register_forward_hook(_forward_hook))
    logger.info(
        "te_wgrad_overlap: %s runs its wgrad GEMM on a side stream next to its dgrad GEMM.",
        getattr(module, "name", None) or type(module).__name__,
    )
    return True
