# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Quantize an input to MXFP8 once for two TE ``Linear`` layers that read it (opt-in).

DeepSeek-V4 attention feeds the output h of its input norm to two TE linears: the query
down-projection (wq_a) reads h, and the KV projection (wkv) reads the same rows behind a few rows
in front of them. Under context parallelism these are the D_window (128) halo rows received from
the previous CP rank; with ``MCORE_DSV4_CP_HALO_KV_BUFFER`` [halo; h] is one buffer whose rows
D_window.. hold h. Without context parallelism wkv reads h itself. Each TE ``Linear`` quantizes
its own input to MXFP8, row-wise for its forward GEMM and column-wise for its weight-gradient
GEMM, with GEMM-swizzled scales, and keeps the column-wise copy for backward. So h is quantized
twice per layer and microbatch: [4096, 5120] for wq_a (12.8 us) and [4224, 5120] for wkv (19.6-20
us; h has left the L2 cache by then) in the profile of the measured configuration, and both
column-wise copies are kept for backward.

MXFP8 scales each cover a block of 32 elements. A row-wise scale covers 32 elements of one row,
so rows are independent; a column-wise scale covers 32 rows of one column, and the head rows are
a multiple of 128 (D_window = 128), so the blocks of [head; x] are those of head and of x. cuBLAS
reads the scales in tiles of 128 x 4 scales (512 bytes), row-major over (outer / 128,
inner / 4), the outer index being the row for the row-wise scales and the feature for the
column-wise ones. Hence the row-wise data, the column-wise data and the row-wise scales of x are
a contiguous row range of those of [head; x], and only the column-wise scales differ in layout:
the tiles of head and of x alternate per 128 features.

With ``enable(first, second, head_rows)``:

* the first layer's quantization of its input x writes into rows ``head_rows(x)``.. of buffers
  sized for [head; x], with x's own column-wise scales; the same TE call (``tex.quantize`` with
  the layer's quantizer and the usages TE asked for) on the same input as TE's own, only the
  output pointers differ;
* when the second layer next quantizes an input whose last rows are x's memory (checked by data
  pointer), only its head rows are quantized (the same TE call, into the buffers' first rows), the
  column-wise scale tiles of head and x are interleaved by one ``torch.cat`` (676 KB at the proxy
  shape), and the second layer gets [head; x]'s quantization from these buffers. With no head
  rows it gets x's quantization itself.

Every byte equals what TE's own quantization of each input would write (the kernels compute each
32-element block from its own elements, and TE dispatches the same kernel for x, head and
[head; x], whose rows are all multiples of 128), so the GEMMs read the same operands and all
results are bit-identical. The column-wise data of x is shared by both layers' saved copies, so
the activations kept for backward shrink by x's column-wise copy (20 MiB per layer and microbatch
at the proxy shape).

TE is handed the shared quantization without changing the autograd graph: both layers still get
their BF16 inputs, and their dgrads flow to them as before. A wrapper of ``_linear_forward_impl``
in TE's ``linear`` module replaces, for exactly one armed call, the input quantizer that TE uses
in the forward (``input_quantizer(inputmat)``) by a stand-in that forwards the usages TE sets to
the layer's own quantizer and returns the shared quantization; the layer's own quantizer is put
back before TE sets up its backward context. TE then drops the row-wise data after the forward
GEMM, keeps the column-wise data for the weight gradient and frees it after that GEMM, as with its
own quantization (each layer gets its own tensor objects, views of the shared buffers). Calls are
armed by forward pre-hooks of the two modules (cleared by always-called forward hooks) and must
quantize the input the pre-hook saw (same data pointer, shape and dtype), in TE's plain path:
MXFP8 with GEMM-swizzled scales, row- and column-wise usage, no input all-gather or Userbuffers,
no ``save_original_input`` or ``backward_override``, no debug, calibration, CPU offloading, FSDP
or delayed wgrad. Anything else quantizes as before. The caller guarantees that x is not modified
between the two forwards (DSv4 attention: nothing writes h between wq_a and wkv).

CUDA graphs: the stand-in only allocates (in the capture's pool) and launches TE's kernel and one
concatenation on the current stream; every decision is a Python check of shapes, data pointers
and flags, made while the full-iteration graph (``cuda_graph_impl="full_iteration"``) is captured.
"""

import dataclasses
import functools
import importlib
import inspect
import logging
import threading
from typing import Callable, Optional

import torch

try:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
    from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage

    HAVE_TE_MXFP8 = hasattr(tex, "quantize")
except ImportError:
    HAVE_TE_MXFP8 = False

logger = logging.getLogger(__name__)

# TE module whose ``_Linear.forward`` calls ``_linear_forward_impl(args)``.
_TE_LINEAR_MODULE = "transformer_engine.pytorch.module.linear"
# Marks the installed ``_linear_forward_impl`` wrapper.
_WRAPPER_ATTR = "_mcore_shared_input_quant_wrapper"
# Set on both modules of an opted-in pair (holds the pair).
ENABLED_ATTR = "_mcore_shared_input_quant"

# Head rows and features must be whole tiles of the swizzled scales (128 rows; 128 features =
# 4 row-wise scales per row, and no padding of either scale tensor).
_TILE = 128
# Bytes of one 128 x 4 scale tile.
_TILE_BYTES = 512

_warned = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(message)


class _Shared:
    """One forward's shared quantization: the first layer's input x, the rows reserved in front of
    it and, once the first layer quantized x, the buffers of [head; x]."""

    __slots__ = (
        "x",
        "head_rows",
        "quantizer_config",
        "rowwise",
        "rowwise_scales",
        "columnwise",
        "x_columnwise_scales",
    )

    def __init__(self, x: torch.Tensor, head_rows: int) -> None:
        # Holding x keeps its memory from being reused while the second layer's input is matched
        # against it by data pointer.
        self.x = x
        self.head_rows = head_rows
        self.quantizer_config = None
        self.rowwise = None
        self.rowwise_scales = None
        self.columnwise = None
        self.x_columnwise_scales = None

    @property
    def ready(self) -> bool:
        """Whether the first layer quantized x into the buffers."""
        return self.columnwise is not None

    def covers(self, t: torch.Tensor) -> bool:
        """Whether ``t`` is the head rows followed by x's memory."""
        x = self.x
        features = x.shape[-1]
        return (
            isinstance(t, torch.Tensor)
            and t.is_cuda
            and t.dtype == x.dtype
            and t.device == x.device
            and t.is_contiguous()
            and t.dim() >= 2
            and t.shape[-1] == features
            and t.numel() == x.numel() + self.head_rows * features
            and t.data_ptr() + self.head_rows * features * t.element_size() == x.data_ptr()
        )

    def release(self) -> None:
        """Drop the references (the layers' tensors keep what they still need)."""
        self.x = None
        self.rowwise = self.rowwise_scales = None
        self.columnwise = self.x_columnwise_scales = None


def _quantizer_config(quantizer) -> tuple:
    return (
        type(quantizer),
        quantizer.dtype,
        bool(quantizer.with_2d_quantization),
        bool(quantizer.optimize_for_gemm),
        bool(quantizer.internal),
    )


def _requested_both_usages(quantizer) -> bool:
    """TE asked for row-wise (fprop) and column-wise (wgrad, kept for backward) data."""
    return bool(quantizer.rowwise_usage and quantizer.columnwise_usage)


def _storage(rowwise, rowwise_scales, columnwise, columnwise_scales, quantizer, fake_dtype):
    """An MXFP8 storage with GEMM-swizzled scales, as TE's internal quantizers make them."""
    return MXFP8TensorStorage(
        rowwise_data=rowwise,
        rowwise_scale_inv=rowwise_scales,
        columnwise_data=columnwise,
        columnwise_scale_inv=columnwise_scales,
        fp8_dtype=quantizer.dtype,
        quantizer=quantizer,
        with_gemm_swizzled_scales=True,
        fake_dtype=fake_dtype,
    )


def _quantize_first(shared: _Shared, quantizer, x: torch.Tensor):
    """Quantize x into rows ``head_rows``.. of new [head; x] buffers; return its storage (None:
    let the layer quantize as before)."""
    if not _requested_both_usages(quantizer):
        return None
    features = x.shape[-1]
    rows = x.numel() // features
    head = shared.head_rows
    total = head + rows
    u8 = dict(dtype=torch.uint8, device=x.device)
    rowwise = torch.empty((total, features), **u8)
    columnwise = torch.empty((total, features), **u8)
    rowwise_scales = torch.empty(quantizer.get_scale_shape((total, features), False), **u8)
    x_columnwise_scales = torch.empty(quantizer.get_scale_shape((rows, features), True), **u8)
    # In the swizzled layout every 128 rows of the row-wise scales are one row of tiles.
    out = _storage(
        rowwise[head:].view(x.shape),
        rowwise_scales[head:],
        columnwise[head:].view(x.shape),
        x_columnwise_scales,
        quantizer,
        x.dtype,
    )
    out = tex.quantize(x, quantizer, out, None)
    shared.quantizer_config = _quantizer_config(quantizer)
    shared.rowwise, shared.rowwise_scales = rowwise, rowwise_scales
    shared.columnwise, shared.x_columnwise_scales = columnwise, x_columnwise_scales
    return out


def _quantize_second(shared: _Shared, quantizer, t: torch.Tensor):
    """[head; x]'s quantization from the shared buffers, quantizing only the head rows (None:
    let the layer quantize as before)."""
    try:
        if (
            not shared.ready
            or not _requested_both_usages(quantizer)
            or _quantizer_config(quantizer) != shared.quantizer_config
            or not shared.covers(t)
        ):
            return None
        features = t.shape[-1]
        head = shared.head_rows
        total = t.numel() // features
        x_columnwise_scales = shared.x_columnwise_scales
        if head:
            head_columnwise_scales = torch.empty(
                quantizer.get_scale_shape((head, features), True),
                dtype=torch.uint8,
                device=t.device,
            )
            head_out = _storage(
                shared.rowwise[:head],
                shared.rowwise_scales[:head],
                shared.columnwise[:head],
                head_columnwise_scales,
                quantizer,
                t.dtype,
            )
            tex.quantize(t.view(total, features)[:head], quantizer, head_out, None)
            # Column-wise scale tiles: per 128 features, head's tiles, then x's.
            tiles = features // _TILE
            columnwise_scales = torch.cat(
                (
                    head_columnwise_scales.view(tiles, -1, _TILE_BYTES),
                    x_columnwise_scales.view(tiles, -1, _TILE_BYTES),
                ),
                dim=1,
            ).view(quantizer.get_scale_shape((total, features), True))
        else:
            columnwise_scales = x_columnwise_scales.view(x_columnwise_scales.shape)
        # New tensor objects (views): TE drops and clears each layer's own.
        return _storage(
            shared.rowwise.view(t.shape),
            shared.rowwise_scales.view(shared.rowwise_scales.shape),
            shared.columnwise.view(t.shape),
            columnwise_scales,
            quantizer,
            t.dtype,
        )
    finally:
        shared.release()


class _Armed:
    """The quantization to hand the next TE Linear forward whose input is ``x``: the first
    layer's (quantize x into the shared buffers) or the second layer's ([head; x] from them)."""

    __slots__ = ("x", "shared", "first")

    def __init__(self, x: torch.Tensor, shared: _Shared, first: bool) -> None:
        self.x = x
        self.shared = shared
        self.first = first

    def quantize(self, quantizer, tensor: torch.Tensor):
        """The shared quantization of ``tensor`` with the layer's ``quantizer``, or None."""
        if self.first:
            return _quantize_first(self.shared, quantizer, tensor)
        return _quantize_second(self.shared, quantizer, tensor)

    def matches(self, args) -> bool:
        """Whether TE's forward with ``args`` quantizes ``x`` itself, in its plain path."""
        quantizer = getattr(args, "input_quantizer", None)
        inp = getattr(args, "inp", None)
        x = self.x
        return (
            type(quantizer) is MXFP8Quantizer
            and isinstance(inp, torch.Tensor)
            and not isinstance(inp, QuantizedTensorStorage)
            and inp.data_ptr() == x.data_ptr()
            and inp.shape == x.shape
            and inp.dtype == x.dtype
            and inp.is_contiguous()
            and bool(getattr(args, "fp8", False))
            and not getattr(args, "debug", False)
            and not getattr(args, "custom", False)
            and not getattr(args, "fp8_calibration", False)
            and not getattr(args, "save_original_input", True)
            and getattr(args, "backward_override", None) is None
            and bool(getattr(args, "is_grad_enabled", False))
            and bool(getattr(args, "weight_requires_grad", False))
            and not (
                getattr(args, "parallel_mode", None) == "column"
                and getattr(args, "sequence_parallel", False)
            )
            and not getattr(args, "ub_overlap_ag_fprop", False)
            and not getattr(args, "ub_overlap_rs_fprop", False)
            and not getattr(args, "cpu_offloading", False)
            and getattr(args, "fsdp_group", None) is None
            and getattr(args, "wgrad_store", None) is None
            and quantizer.internal
            and quantizer.optimize_for_gemm
            and not quantizer.with_2d_quantization
        )


class _StandInQuantizer:
    """The input quantizer of one armed TE forward: the usages TE sets go to the layer's own
    quantizer, and the call returns the shared quantization made with it (or, if that does not
    apply, the layer's own quantization)."""

    __slots__ = ("_quantizer", "_quantize")

    def __init__(self, quantizer, quantize: Callable) -> None:
        object.__setattr__(self, "_quantizer", quantizer)
        object.__setattr__(self, "_quantize", quantize)

    def set_usage(self, *, rowwise: Optional[bool] = None, columnwise: Optional[bool] = None):
        """Set the layer's quantizer's usages."""
        self._quantizer.set_usage(rowwise=rowwise, columnwise=columnwise)

    def __call__(self, tensor: torch.Tensor):
        out = self._quantize(self._quantizer, tensor)
        return self._quantizer(tensor) if out is None else out

    def __getattr__(self, name):
        return getattr(self._quantizer, name)

    def __setattr__(self, name, value):
        setattr(self._quantizer, name, value)


# The armed call of this thread (autograd runs a forward on the thread that calls it).
_state = threading.local()


def _wrap_linear_forward_impl(impl):
    """Wrap TE's ``_linear_forward_impl`` to hand an armed call the shared quantization."""

    @functools.wraps(impl)
    def wrapper(args):
        armed = getattr(_state, "armed", None)
        if armed is None or not armed.matches(args):
            return impl(args)
        _state.armed = None  # one call
        quantizer = args.input_quantizer
        args.input_quantizer = _StandInQuantizer(quantizer, armed.quantize)
        try:
            return impl(args)
        finally:
            # _linear_setup_ctx and the backward see the layer's own quantizer.
            args.input_quantizer = quantizer

    setattr(wrapper, _WRAPPER_ATTR, True)
    return wrapper


def _install() -> bool:
    """Wrap ``_linear_forward_impl`` in TE's linear module (idempotent); False if TE lacks it."""
    if not HAVE_TE_MXFP8:
        return False
    try:
        linear_module = importlib.import_module(_TE_LINEAR_MODULE)
    except ImportError:
        return False
    impl = getattr(linear_module, "_linear_forward_impl", None)
    args_type = getattr(linear_module, "LinearFwdArgs", None)
    if impl is None or args_type is None or not dataclasses.is_dataclass(args_type):
        return False
    if getattr(impl, _WRAPPER_ATTR, False):
        return True
    fields = {field.name for field in dataclasses.fields(args_type)}
    if not {"inp", "input_quantizer"} <= fields or len(inspect.signature(impl).parameters) != 1:
        return False
    linear_module._linear_forward_impl = _wrap_linear_forward_impl(impl)
    logger.info(
        "MCORE_DSV4_SHARED_INPUT_QUANT: %s._linear_forward_impl hands opted-in layers a shared "
        "MXFP8 input quantization.",
        _TE_LINEAR_MODULE,
    )
    return True


class _Pair:
    """An opted-in pair of layers and the shared quantization of the current forward."""

    __slots__ = ("head_rows", "pending")

    def __init__(self, head_rows: Callable[[torch.Tensor], Optional[int]]) -> None:
        self.head_rows = head_rows
        self.pending: Optional[_Shared] = None


def _input_of(args) -> Optional[torch.Tensor]:
    x = args[0] if args else None
    return x if isinstance(x, torch.Tensor) else None


def _first_pre_hook(pair: _Pair, module, args) -> None:
    if pair.pending is not None:  # not consumed by the previous forward
        pair.pending.release()
        pair.pending = None
    x = _input_of(args)
    if (
        x is None
        or not torch.is_grad_enabled()
        or not x.is_cuda
        or not x.is_contiguous()
        or x.dim() < 2
    ):
        return
    head = pair.head_rows(x)
    if head is None:
        return
    features = x.shape[-1]
    rows = x.numel() // max(features, 1)
    if head < 0 or head % _TILE or features % _TILE or rows % _TILE or rows == 0:
        return
    shared = _Shared(x, head)
    pair.pending = shared
    _state.armed = _Armed(x, shared, first=True)


def _first_hook(pair: _Pair, module, args, output) -> None:
    _state.armed = None
    if pair.pending is not None and not pair.pending.ready:
        # TE did not quantize x through the stand-in: nothing to share.
        pair.pending.release()
        pair.pending = None


def _second_pre_hook(pair: _Pair, module, args) -> None:
    shared, pair.pending = pair.pending, None
    if shared is None:
        return
    t = _input_of(args)
    if not shared.ready or t is None or not shared.covers(t):
        shared.release()
        return
    _state.armed = _Armed(t, shared, first=False)


def _second_hook(pair: _Pair, module, args, output) -> None:
    armed = getattr(_state, "armed", None)
    _state.armed = None
    if armed is not None:
        # TE did not quantize through the stand-in: drop the shared buffers.
        armed.shared.release()


def enable(
    first: torch.nn.Module,
    second: torch.nn.Module,
    head_rows: Callable[[torch.Tensor], Optional[int]],
) -> bool:
    """Quantize ``first``'s input once for ``first`` and ``second`` (TE ``Linear`` modules).

    In each forward, ``head_rows(x)`` (called with ``first``'s input x before its forward) gives
    the number of rows that ``second``'s next input has in front of x's memory (0: ``second``
    reads x itself), or None to quantize separately in this forward. Returns False (and
    changes nothing) if Transformer Engine does not fit.
    """
    if getattr(first, ENABLED_ATTR, None) is not None:
        return True
    if not _install():
        _warn_once(
            "install",
            "MCORE_DSV4_SHARED_INPUT_QUANT is set, but Transformer Engine's linear module has no "
            "_linear_forward_impl(args) to hook; each layer quantizes its own input.",
        )
        return False
    pair = _Pair(head_rows)
    hooks = (
        first.register_forward_pre_hook(functools.partial(_first_pre_hook, pair)),
        first.register_forward_hook(functools.partial(_first_hook, pair), always_call=True),
        second.register_forward_pre_hook(functools.partial(_second_pre_hook, pair)),
        second.register_forward_hook(functools.partial(_second_hook, pair), always_call=True),
    )
    setattr(first, ENABLED_ATTR, (pair, hooks))
    setattr(second, ENABLED_ATTR, (pair, hooks))
    return True
