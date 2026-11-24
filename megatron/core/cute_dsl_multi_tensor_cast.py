# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Route per-tensor casts, copies and adds over known tensor lists to table-driven launches.

Three call sites issue one small launch per tensor of a list they hold together:

* the MXFP8 re-quantize of a DDP param bucket after its all-gather
  (``fp8_utils.copy_tensors_to_quantized_params``): one TE cast per param;
* the distributed optimizer's per-bucket-group grad cast (bf16 -> fp32) and param staging
  (fp32 -> bf16) (``_run_param_update``): ``_foreach_copy_``, split by its 320-block cap;
* the small parameter vectors' grad adds into their main grads (the DDP backward hook) and the
  routers' expert-bias / bin-bound updates: one ``add_`` / ``copy_`` per tensor.

The CuTe DSL kernels in ``cute_dsl_multi_tensor_cast_kernels`` take each list as a tensor table
and cover it in one launch, with the same values: the MXFP8 cast is bitwise TE's
``quantize_mxfp8`` into each param's own buffers, the copies and adds are bitwise ATen's.

Nothing changes until ``enable`` succeeds (``DistributedDataParallelConfig.
use_cute_dsl_multi_tensor_cast``).
"""

import logging
import re
import weakref
from collections import Counter
from types import ModuleType
from typing import List, Optional

import torch

logger = logging.getLogger(__name__)

CALLS: Counter = Counter()
"""Launch counts per path: ``mxfp8_table``, ``mxfp8_te:<reason>`` (bucket lists left to TE),
``copy_table``, ``copy_aten`` (lists left to per-tensor copies), ``grad_add_table`` /
``grad_add_deferred`` (launches / adds folded into them)."""

_KERNELS: Optional[ModuleType] = None


def enable() -> bool:
    """Load the CuTe DSL kernels so the call sites start using them.

    Returns:
        True when the kernels are in use: CUDA is available, the GPU is SM100 or newer and
        ``nvidia-cutlass-dsl`` imports. Otherwise logs why and returns False, and every call
        site keeps its per-tensor path.
    """
    global _KERNELS
    if _KERNELS is not None:
        return True
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        logger.warning(
            "--use-cute-dsl-multi-tensor-cast is set but not applied: it needs an SM100+ GPU"
        )
        return False
    try:
        from megatron.core import cute_dsl_multi_tensor_cast_kernels
    except ImportError as e:
        logger.warning(
            "--use-cute-dsl-multi-tensor-cast is set but not applied: CuTe DSL kernels "
            "unavailable (%s)",
            e,
        )
        return False
    _KERNELS = cute_dsl_multi_tensor_cast_kernels
    return True


def enabled() -> bool:
    """Whether the CuTe DSL kernels are in use (``enable`` succeeded)."""
    return _KERNELS is not None


# ---------------------------------------------------------------------------
# MXFP8 param re-quantize
# ---------------------------------------------------------------------------

_MXFP8_CASTS: dict = {}
"""Prepared casts keyed by usage / layout and every buffer address their table holds, each with
weak references to its destination buffers: an entry dies with any of them, so buffers allocated
later at the same addresses get a table of their own (whose build zeroes their scale padding)."""
_MAX_MXFP8_CASTS = 512


def _mxfp8_item(src: torch.Tensor, dst, quantizer, te_types: tuple) -> tuple:
    """``(mode, signature, buffers)`` of one cast the kernel covers, or ``(None, reason)``.

    The quantizer decides, as TE's ``MXFP8Quantizer::convert_and_update_tensor``: its usages are
    the buffers written (``_coerce_mxfp8`` drops the others) and its ``optimize_for_gemm`` the
    scale layout. A usage whose buffers ``dst`` lacks is left to TE, which allocates them.
    """
    MXFP8Quantizer, MXFP8Tensor = te_types
    if not isinstance(quantizer, MXFP8Quantizer):
        return None, "quantizer:" + type(quantizer).__name__
    if getattr(quantizer, "with_2d_quantization", False):
        return None, "2d"
    # The class TE's update_quantized asserts.
    if not isinstance(dst, MXFP8Tensor):
        return None, "tensor:" + type(dst).__name__
    if "E4M3" not in getattr(quantizer.dtype, "name", ""):
        return None, "dtype"
    if not _KERNELS.mxfp8_supported(src):
        return None, "src"
    rowwise, colwise = bool(quantizer.rowwise_usage), bool(quantizer.columnwise_usage)
    if not (rowwise or colwise):
        return None, "usage"
    rd, rs = dst._rowwise_data, dst._rowwise_scale_inv
    cd, cs = dst._columnwise_data, dst._columnwise_scale_inv
    if (rowwise and (rd is None or rs is None)) or (colwise and (cd is None or cs is None)):
        return None, "alloc"
    if not rowwise:
        rd = rs = None
    if not colwise:
        cd = cs = None
    sig = (src.data_ptr(), tuple(src.shape)) + tuple(
        0 if buf is None else buf.data_ptr() for buf in (rd, rs, cd, cs)
    )
    return (rowwise, colwise, bool(quantizer.optimize_for_gemm)), sig, (src, rd, rs, cd, cs)


def _coerce_mxfp8(dst, quantizer, mode) -> None:
    """``dst``'s attributes after TE's cast: unused usages dropped, layout and dtype set."""
    rowwise, colwise, swizzled = mode
    if not rowwise:
        dst._rowwise_data = None
        dst._rowwise_scale_inv = None
    if not colwise:
        dst._columnwise_data = None
        dst._columnwise_scale_inv = None
    dst._with_gemm_swizzled_scales = swizzled
    dst._fp8_dtype = quantizer.dtype


def _watch(key: tuple, buffers: List[torch.Tensor]) -> list:
    """Weak references to ``buffers`` that drop the ``_MXFP8_CASTS`` entry of ``key`` once any of
    them is freed (if that entry is still the one they were made for)."""

    def evict(_):
        entry = _MXFP8_CASTS.get(key)
        if entry is not None and entry[1] is refs:
            del _MXFP8_CASTS[key]

    refs = [weakref.ref(buf, evict) for buf in buffers]
    return refs


def quantize_mxfp8(srcs: List[torch.Tensor], dsts: list, quantizers: list) -> bool:
    """Write ``quantizer.update_quantized(src, dst)`` for every triple in few launches.

    One launch per usage / scale-layout combination (one per bucket here). The launch's table
    is built once per set of buffers and reused while their addresses hold.

    Args:
        srcs: bf16 sources.
        dsts: The ``MXFP8Tensor`` destinations.
        quantizers: The quantizer of each destination; it decides the usages and the layout.

    Returns:
        False (nothing done) without the kernels or when a cast is not covered, counted per
        reason in ``CALLS["mxfp8_te:<reason>"]``: the caller then runs TE's casts.
    """
    if _KERNELS is None or not srcs:
        return False
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor

    te_types = (MXFP8Quantizer, MXFP8Tensor)
    groups: dict = {}
    modes = []
    for src, dst, quantizer in zip(srcs, dsts, quantizers):
        item = _mxfp8_item(src, dst, quantizer, te_types)
        if item[0] is None:
            CALLS["mxfp8_te:" + item[1]] += 1
            if CALLS["mxfp8_te:" + item[1]] == 1:
                logger.warning(
                    "--use-cute-dsl-multi-tensor-cast: an MXFP8 param bucket is re-quantized by "
                    "Transformer Engine, one cast per param (a cast the kernel does not take: %s)",
                    item[1],
                )
            return False
        mode, sig, buffers = item
        modes.append(mode)
        group = groups.setdefault(mode, ([], []))
        group[0].append(sig)
        group[1].append(buffers)
    for mode, (sigs, items) in groups.items():
        # The casts are independent: key the table on the buffers, not on the list order (a
        # bucket lists its params from a set).
        order = sorted(range(len(sigs)), key=sigs.__getitem__)
        key = (mode, tuple(sigs[i] for i in order))
        entry = _MXFP8_CASTS.get(key)
        if entry is None:
            if len(_MXFP8_CASTS) >= _MAX_MXFP8_CASTS:
                _MXFP8_CASTS.clear()
            ordered = [items[i] for i in order]
            entry = _MXFP8_CASTS[key] = (
                _KERNELS.PreparedMXFP8Cast(ordered, *mode),
                _watch(key, [buf for item in ordered for buf in item[1:] if buf is not None]),
            )
        entry[0]()
        CALLS["mxfp8_table"] += 1
    for dst, quantizer, mode in zip(dsts, quantizers, modes):
        _coerce_mxfp8(dst, quantizer, mode)
    return True


# ---------------------------------------------------------------------------
# Copies and adds
# ---------------------------------------------------------------------------


class PreparedCopy:
    """``dst (+)= src`` over fixed tensor lists in one launch (see ``prepare_copy``)."""

    __slots__ = ("_launch",)

    def __init__(self, launch):
        self._launch = launch

    def __call__(self, base: int = 0) -> None:
        """Launch on the current stream; offset destinations are relative to ``base``."""
        self._launch(base)
        CALLS["copy_table"] += 1


def prepare_copy(
    srcs: List[torch.Tensor],
    dsts: Optional[List[torch.Tensor]] = None,
    dst_offsets: Optional[List[int]] = None,
    dst_dtype: Optional[torch.dtype] = None,
) -> Optional[PreparedCopy]:
    """Build a one-launch copy whose table is uploaded now.

    Args:
        srcs: Contiguous fp32 or bf16 sources of one dtype on one CUDA device.
        dsts: Destinations of one dtype, one per source; or None to write ``dst_dtype``
            elements at ``dst_offsets``.
        dst_offsets: Byte offsets of the destinations from the base each call passes.
        dst_dtype: The destination dtype when ``dsts`` is None.

    Returns:
        A ``PreparedCopy``, or None without the kernels or for lists they do not cover. The
        tensors must stay in place while it is used.
    """
    if _KERNELS is None:
        return None
    launch = _KERNELS.prepare_copy(srcs, dsts, dst_offsets, dst_dtype)
    return None if launch is None else PreparedCopy(launch)


def copy_(dsts: List[torch.Tensor], srcs: List[torch.Tensor]) -> bool:
    """``dsts[i].copy_(srcs[i])`` for contiguous fp32 / bf16 tensors in one launch per dtype pair.

    Returns:
        False (nothing done) without the kernels or for tensors they do not cover, counted in
        ``CALLS["copy_aten"]``: the caller then copies per tensor.
    """
    if _KERNELS is None:
        return False
    if not _KERNELS.copy_(dsts, srcs):
        CALLS["copy_aten"] += 1
        if CALLS["copy_aten"] == 1:
            logger.warning(
                "--use-cute-dsl-multi-tensor-cast: a list of copies is left to one copy_ per "
                "tensor (a pair the kernel does not take: not contiguous fp32 / bf16 on one "
                "device, or of unequal numel)"
            )
        return False
    CALLS["copy_table"] += 1
    return True


def _layer_key(name: str) -> str:
    match = re.match(r"(.*?(?:^|\.)layers\.\d+)\.", name)
    return match.group(1) if match else name.rpartition(".")[0]


class DeferredGradAdds:
    """The DDP backward hook's ``main_grad.add_(grad)`` of 1-D params, batched per layer.

    ``add`` holds the grad (the caller drops its own reference) and queues the add; the queue is
    flushed as one add launch (addresses as kernel arguments, up to ``SLOTS`` adds) when a
    param of another layer arrives (or a second grad of the same param, another stream, another
    dtype pair, or a full launch), and by ``flush`` wherever the main grads are read: before a
    bucket group's grad sync and at the end of the backward. The values are bitwise ``add_``'s;
    only the launch is later, never after a reader.
    """

    def __init__(self, named_params):
        # 1-D params only: their layer, and whether their main grad is one the kernel adds into.
        self.layer_of = {
            param: _layer_key(name) for name, param in named_params if param.dim() == 1
        }
        self._main_grad_ok: dict = {}
        self._dsts: List[torch.Tensor] = []
        self._srcs: List[torch.Tensor] = []
        self._ids: set = set()
        self._layer = None
        self._stream = None
        self._kinds = None

    def covers(self, param: torch.nn.Parameter, grad: torch.Tensor) -> bool:
        """Whether ``param``'s add is deferred: a 1-D param whose main grad and grad the kernel
        adds (contiguous fp32 / bf16 of equal numel)."""
        if param not in self.layer_of:
            return False
        main_grad = param.main_grad
        ok = self._main_grad_ok.get(id(main_grad))
        if ok is None:
            ok = self._main_grad_ok[id(main_grad)] = _KERNELS.copy_supported(main_grad)
        return ok and _KERNELS.copy_supported(grad) and grad.numel() == main_grad.numel()

    def add(self, param: torch.nn.Parameter, grad: torch.Tensor) -> None:
        """Queue ``param.main_grad.add_(grad)``."""
        main_grad = param.main_grad
        layer = self.layer_of[param]
        stream = torch.cuda.current_stream()
        kinds = (grad.dtype, main_grad.dtype)
        if self._dsts and (
            layer != self._layer
            or id(main_grad) in self._ids
            or stream != self._stream
            or kinds != self._kinds
            or len(self._dsts) == _KERNELS.SLOTS
        ):
            self.flush()
        self._layer, self._stream, self._kinds = layer, stream, kinds
        self._dsts.append(main_grad)
        self._srcs.append(grad)
        self._ids.add(id(main_grad))
        CALLS["grad_add_deferred"] += 1

    def flush(self) -> None:
        """Issue the queued adds (on the stream they were queued on) as one launch."""
        if not self._dsts:
            return
        dsts, srcs, stream = self._dsts, self._srcs, self._stream
        self._dsts, self._srcs, self._ids = [], [], set()
        self._layer = self._stream = self._kinds = None
        with torch.cuda.stream(stream):
            _KERNELS.add_slots_(dsts, srcs)
        CALLS["grad_add_table"] += 1


def deferred_grad_adds(named_params) -> Optional[DeferredGradAdds]:
    """A ``DeferredGradAdds`` over these named params; None without the kernels."""
    return DeferredGradAdds(named_params) if _KERNELS is not None else None
