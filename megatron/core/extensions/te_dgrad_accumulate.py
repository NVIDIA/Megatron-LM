# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fold the add of a TE ``Linear``'s input gradient into its dgrad GEMM.

When a tensor x is read by a TE ``Linear`` and by other operations, autograd sums their input
gradients: the Linear's backward writes its dgrad GEMM (dx = dy W) into a new tensor, and
autograd adds it to the other readers' gradient sum, a full-size elementwise add. cuBLASLt can
add the product to an existing output instead (beta = 1), and with a BF16 output it rounds its
FP32 accumulator to BF16 before adding: TE's ``general_gemm(..., out=g, accumulate=True)`` gives
``g + dx``, the GEMM followed by the BF16 add, bit for bit, signed zeros included (checked on
GB300 for the MXFP8 and BF16 dgrads of DeepSeek-V4's Q down-projection and of the unit tests'
shapes). This module folds the add into the GEMM.

``route_input_gradient(x, y)``, with ``y`` the output of an opted-in Linear (``enable``) on
``x``, returns aliases ``(x_others, y_out)``: the caller hands ``x_others`` to every other reader
of ``x`` and passes ``y_out`` on in place of ``y``. Both are outputs of one autograd node
(_RouteInputGradient), so autograd runs that node's backward once the other readers' gradients
are summed (by autograd, as before, in the same order) and ``y``'s gradient is complete, and
the Linear's backward after it: its only incoming gradient passes through the node. The node
keeps the sum for the Linear and returns no gradient for ``x``. Inside the Linear's backward
(scoped by a pre-hook and a post-hook on its autograd node, as in ``te_wgrad_overlap``), a
wrapper of TE's ``general_gemm`` passes the sum to the dgrad GEMM as its output with
``accumulate=True``, and the Linear returns it as ``x``'s gradient: sum + dx, what autograd
computed before, provided autograd ran the other readers' backward before the Linear's anyway.
It does when the Linear is the first reader of ``x`` in forward (as DeepSeek-V4's wq_a is): of
two ready nodes, autograd runs the one created later first, and the Linear's node only becomes
ready after the backward of everything downstream of it. The node enforces that order (the
Linear cannot run before it), so the GEMM always sees the complete sum.

Fallbacks, with the same result: without a gradient for ``x_others`` there is nothing to fold
and the dgrad is the plain one. When the node gets no gradient for ``y``, or the sum is not a
plain dense contiguous CUDA tensor of ``x``'s shape and dtype (or ``x`` needs no gradient, or
the Linear already ran), it returns the sum to autograd, which adds it as before.
When the Linear's dgrad does not go through a ``general_gemm`` call this wrapper can redirect
(another layout, Userbuffers, a quantized or other-dtype output), the post-hook adds the sum to
the dgrad (sum + dx, as autograd did). Each fallback is counted in ``STATS`` and logged once.

The GEMM writes into the other readers' summed gradient in place. That needs each other reader
to return a gradient tensor of its own, not one it keeps or shares, as DeepSeek-V4 attention's
readers do (the KV projection's dgrad through views, the CSA compressor's masked-input
gradient); a sum autograd formed is such a tensor too.

CUDA graphs: Python-side decisions only, made once while a graph is captured; the accumulating
GEMM is the same cuBLASLt call with beta = 1. No stream and no host synchronization.
"""

import functools
import importlib
import inspect
import logging
import threading
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# TE module whose backward calls ``general_gemm`` for its dgrad and wgrad GEMMs.
_TE_LINEAR_MODULE = "transformer_engine.pytorch.module.linear"
# Class name of the autograd node of TE's ``_Linear`` function (torch appends "Backward").
_TE_LINEAR_NODE = "_LinearBackward"
# Marks the installed ``general_gemm`` wrapper (functools.wraps copies it to outer wrappers).
_WRAPPER_ATTR = "_mcore_dgrad_accumulate_wrapper"
# Set on a module that ``enable`` opted in.
ENABLED_ATTR = "_mcore_dgrad_accumulate"

# Counters for tests and diagnostics: inputs routed, dgrads accumulated in the GEMM, sums the
# routing node returned to autograd, and sums the post-hook added to a dgrad.
STATS = {"routed": 0, "accumulated": 0, "returned": 0, "added": 0}

_warned = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(message)


class _Fold:
    """One routed input: the other readers' gradient sum on its way to the Linear's dgrad."""

    __slots__ = ("pending", "linear_done", "input_index", "node_id")

    def __init__(self, input_index: int, node_id: int) -> None:
        # The sum (x-shaped), set by the routing node's backward until the GEMM takes it.
        self.pending: Optional[torch.Tensor] = None
        # Whether the Linear's backward ran (then the routing node keeps no sum).
        self.linear_done = False
        # Position of x's gradient among the Linear node's gradients (its forward inputs).
        self.input_index = input_index
        # id() of the Linear's autograd node (not a reference: the node holds this fold).
        self.node_id = node_id


def _running_node_id() -> Optional[int]:
    """id() of the autograd node running on this thread, if torch tells."""
    current = getattr(torch._C, "_current_autograd_node", None)
    node = current() if current is not None else None
    return None if node is None else id(node)


# The fold of the Linear backward running on this thread (autograd runs a device's nodes on one
# thread; the node's hooks, the node and its GEMM calls share it).
_state = threading.local()


def _current_fold() -> Optional[_Fold]:
    return getattr(_state, "fold", None)


def _hooks(fold: _Fold):
    """Pre- and post-hook of the Linear's autograd node: open and close the fold's scope."""

    def pre_hook(grad_outputs):
        _state.fold = fold

    def post_hook(grad_inputs, grad_outputs):
        _state.fold = None
        fold.linear_done = True
        pending, fold.pending = fold.pending, None
        if pending is None:
            return None
        # The GEMM did not take the sum: add the dgrad to it as autograd would have (sum + dx).
        STATS["added"] += 1
        _warn_once(
            "added",
            "te_dgrad_accumulate: the Linear's dgrad GEMM did not accumulate into the other "
            "readers' gradient; added it separately (same result).",
        )
        grads = list(grad_inputs)
        dgrad = grads[fold.input_index]
        grads[fold.input_index] = pending if dgrad is None else pending.add_(dgrad)
        return tuple(grads)

    return pre_hook, post_hook


def _redirectable(kwargs, out: torch.Tensor) -> bool:
    """Whether ``general_gemm(**kwargs)`` is a plain dgrad GEMM (layout NN, no Userbuffers, no
    fused epilogue, unquantized output of ``out``'s dtype) that may write into ``out``."""
    return (
        kwargs.get("layout") == "NN"
        and kwargs.get("grad", False)
        and kwargs.get("out") is None
        and not kwargs.get("accumulate", False)
        and kwargs.get("alpha", 1.0) == 1.0
        and kwargs.get("beta") is None
        and kwargs.get("quantization_params") is None
        and kwargs.get("bias") is None
        and not kwargs.get("gelu", False)
        and kwargs.get("ub") is None
        and kwargs.get("ub_type") is None
        and kwargs.get("extra_output") is None
        and not kwargs.get("bulk_overlap", False)
        and kwargs.get("out_dtype") == out.dtype
    )


def _wrap_general_gemm(general_gemm):
    """Wrap TE's ``general_gemm`` to accumulate a routed Linear's dgrad into the routed sum."""

    @functools.wraps(general_gemm)
    def wrapper(A, B, *args, **kwargs):
        fold = _current_fold()
        # TE's Linear backward passes everything but the two operands by keyword.
        if (
            fold is None
            or fold.pending is None
            or args
            or not _redirectable(kwargs, fold.pending)
            # Only inside the routed Linear's own node (never a scope left open by an error).
            or _running_node_id() != fold.node_id
        ):
            return general_gemm(A, B, *args, **kwargs)
        pending, fold.pending = fold.pending, None
        STATS["accumulated"] += 1
        out = pending.view(-1, pending.shape[-1])
        return general_gemm(A, B, **{**kwargs, "out": out, "accumulate": True})

    setattr(wrapper, _WRAPPER_ATTR, True)
    return wrapper


def _install() -> bool:
    """Wrap ``general_gemm`` in TE's linear module (idempotent); False if TE does not fit."""
    try:
        linear_module = importlib.import_module(_TE_LINEAR_MODULE)
    except ImportError:
        return False
    general_gemm = getattr(linear_module, "general_gemm", None)
    if general_gemm is None:
        return False
    if getattr(general_gemm, _WRAPPER_ATTR, False):
        return True
    parameters = inspect.signature(general_gemm).parameters
    if not all(name in parameters for name in ("out", "accumulate", "layout", "out_dtype")):
        return False
    linear_module.general_gemm = _wrap_general_gemm(general_gemm)
    return True


def enable(module: torch.nn.Module) -> bool:
    """Opt a TE ``Linear`` in: ``route_input_gradient`` may fold its input-gradient add into its
    dgrad GEMM. Call it once, at construction (outside CUDA-graph capture); returns whether the
    layer is opted in. Layers that are not TE ``Linear`` modules, batch-invariant mode and TE
    versions this was not written for are left unchanged, with a warning."""
    if getattr(module, ENABLED_ATTR, False):
        return True
    try:
        import transformer_engine.pytorch as te
    except ImportError:
        te = None
    if te is None or not isinstance(module, te.Linear) or not torch.cuda.is_available():
        _warn_once(
            "module",
            "te_dgrad_accumulate: only Transformer Engine Linear layers on CUDA can accumulate "
            "their dgrad into another gradient; leaving the layer unchanged.",
        )
        return False
    if getattr(getattr(module, "config", None), "batch_invariant_mode", False):
        _warn_once(
            "batch_invariant_mode", "te_dgrad_accumulate is ignored in batch-invariant mode."
        )
        return False
    # A column-parallel Linear reduces its dgrad across the tensor-parallel ranks after the GEMM
    # (all-reduce, or reduce-scatter under sequence parallelism): with the other readers' sum in
    # the GEMM's output, that sum would be reduced too. DeepSeek-V4's wq_a is not split
    # (parallel_mode None).
    if getattr(module, "parallel_mode", None) == "column" and (
        getattr(module, "tp_size", 1) > 1 or getattr(module, "sequence_parallel", False)
    ):
        _warn_once(
            "column_parallel",
            "te_dgrad_accumulate: a column-parallel Linear reduces its dgrad across tensor-"
            "parallel ranks after the GEMM; leaving the layer unchanged.",
        )
        return False
    if not _install():
        _warn_once(
            "te",
            "te_dgrad_accumulate: this Transformer Engine version has no general_gemm with out "
            "and accumulate arguments in its linear module; leaving the layer unchanged.",
        )
        return False
    setattr(module, ENABLED_ATTR, True)
    logger.info(
        "te_dgrad_accumulate: %s accumulates its dgrad GEMM into its input's other gradients.",
        getattr(module, "name", None) or type(module).__name__,
    )
    return True


def _input_index(node, x: torch.Tensor) -> Optional[int]:
    """The position of ``x``'s gradient among ``node``'s gradients, or None."""
    get_gradient_edge = getattr(torch.autograd.graph, "get_gradient_edge", None)
    if get_gradient_edge is None:
        return None
    edge = get_gradient_edge(x)
    for index, (function, output_nr) in enumerate(node.next_functions):
        if function is edge.node and output_nr == edge.output_nr:
            return index
    return None


def _dense(grad: torch.Tensor, shape: torch.Size, dtype: torch.dtype) -> bool:
    """Whether ``grad`` is a plain dense CUDA tensor of ``shape`` and ``dtype`` that the GEMM
    may write into."""
    return (
        type(grad) is torch.Tensor
        and not grad.requires_grad
        and not grad._is_zerotensor()
        and not grad.is_conj()
        and not grad.is_neg()
        and grad.is_cuda
        and grad.layout == torch.strided
        and grad.dtype == dtype
        and grad.shape == shape
        and grad.numel() > 0
        and grad.is_contiguous()
        and grad.data_ptr() != 0
    )


class _RouteInputGradient(torch.autograd.Function):
    """``(x, y)`` as aliases. Backward hands ``x``'s gradient (the other readers' sum) to the
    Linear that produced ``y``, whose backward runs next and accumulates its dgrad into it."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, y: torch.Tensor, fold: _Fold):
        """Alias both inputs."""
        ctx.set_materialize_grads(False)
        ctx.fold = fold
        ctx.x_shape, ctx.x_dtype = x.shape, x.dtype
        return x.view_as(x), y.view_as(y)

    @staticmethod
    def backward(ctx, grad_x, grad_y):
        """Keep the sum for the Linear's dgrad GEMM, or return it to autograd."""
        fold = ctx.fold
        if grad_x is None:
            return None, grad_y, None
        if (
            grad_y is None
            or fold.linear_done
            or not ctx.needs_input_grad[0]
            or torch.is_grad_enabled()  # double backward: autograd must see the add
            or not _dense(grad_x, ctx.x_shape, ctx.x_dtype)
        ):
            STATS["returned"] += 1
            _warn_once(
                "returned",
                "te_dgrad_accumulate: the input's other gradients cannot be handed to the "
                "Linear's dgrad GEMM; autograd adds them as usual.",
            )
            return grad_x, grad_y, None
        fold.pending = grad_x
        return None, grad_y, None


def route_input_gradient(x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Route ``x``'s other readers' gradient into the dgrad GEMM of the Linear ``y = linear(x)``.

    Returns ``(x_others, y_out)``: hand ``x_others`` to every other reader of ``x`` (not to
    the Linear) and pass ``y_out`` on in place of ``y``. Returns ``(x, y)`` unchanged when
    ``y`` is not the output of a TE ``Linear`` node on ``x`` (outside autograd, another module,
    no ``enable``d wrapper) or gradients are off.
    """
    node = getattr(y, "grad_fn", None)
    if (
        not torch.is_grad_enabled()
        or not x.requires_grad
        or node is None
        or type(node).__name__ != _TE_LINEAR_NODE
    ):
        return x, y
    linear_module = importlib.import_module(_TE_LINEAR_MODULE)
    if not getattr(getattr(linear_module, "general_gemm", None), _WRAPPER_ATTR, False):
        return x, y
    index = _input_index(node, x)
    if index is None or getattr(torch._C, "_current_autograd_node", None) is None:
        return x, y
    fold = _Fold(index, id(node))
    pre_hook, post_hook = _hooks(fold)
    node.register_prehook(pre_hook)
    node.register_hook(post_hook)
    STATS["routed"] += 1
    return _RouteInputGradient.apply(x, y, fold)
