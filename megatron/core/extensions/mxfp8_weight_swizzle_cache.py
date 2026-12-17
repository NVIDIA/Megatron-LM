# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Swizzle the GEMM scales of MXFP8 primary weights once per step (opt-in).

cuBLAS reads MXFP8 scaling factors in a swizzled, GEMM-ready layout. Transformer Engine
quantizes activations and its own cached weight copies straight into that layout, but keeps
the scales of primary MXFP8 weights (``--fp8-param-gather``) compact, because dequantization
and parameter all-gathers expect the compact layout (``_enable_weight_preswizzle``). Every GEMM
that reads such a weight therefore swizzles its scales first: the row-wise scales before each
forward GEMM and the column-wise scales before each dgrad GEMM, two swizzles per weight and
microbatch, although the weight only changes at the optimizer step.

With ``MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE=1`` (read once at import, off by default), Megatron's TE
``Linear`` and ``LayerNormLinear`` wrappers give each primary MXFP8 weight a cache, used in
training forwards (module in training mode, gradients enabled). When TE prepares the weight on
the first microbatch of a step (``is_first_microbatch``, the signal that also refreshes TE's own
cached weight copies), TE's own swizzle (``swizzle_scales_for_gemm_``, the routine the GEMM
would run, on the same compact scales) writes both scale directions into persistent buffers.
Every GEMM of the step then reads an ``MXFP8Tensor`` that aliases the weight's FP8 data, points
at those buffers and is marked ``_with_gemm_swizzled_scales``, so the GEMM skips its swizzle.
The weight keeps its compact scales, so dequantization, checkpoints, the parameter all-gather
and the optimizer are unchanged. The GEMMs read the same swizzled bytes, made by the same kernel
from the same input; only how often they are made changes, so results are bit-identical. The
cost is a second copy of the scales (1/32 byte per weight element and direction) and one extra
device copy per direction and weight per step. Evaluation and inference forwards, whose callers
may update weights in place without flagging a first microbatch, read the weight as before.

The refresh follows the weight's re-quantization from the updated main parameters: that runs
in the optimizer step, or, with ``--overlap-param-gather``, in the module's forward pre-hook,
which precedes its forward on the first microbatch.

CUDA graphs: the buffers are allocated once and refreshed in place, without host
synchronization, so their addresses are static. A full-iteration graph
(``cuda_graph_impl="full_iteration"``) captures the refresh on the first microbatch, after the
captured pre-hook re-quantization, so every replay refreshes after each optimizer step.
Per-layer graphs (``"local"`` and ``"transformer_engine"``) replay forwards without running
Python, possibly one captured without the refresh, so the cache is not used with them.

The hook wraps ``quantize_weight`` in TE's ``linear`` and ``layernorm_linear`` modules: TE's
forward calls it to turn the weight parameter into its GEMM operand, which it also saves for
the dgrad GEMM. The wrapper only replaces the operand of weights whose cache is active (inside
``cached_weight_scales``), and only when the caller passed ``is_first_microbatch`` (TE's caching
contract).
"""

import contextlib
import functools
import importlib
import logging
from typing import List, Optional, Tuple

import torch

from megatron.core.env_flags import env_flag

try:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor
    from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage

    HAVE_TE_MXFP8_SWIZZLE = hasattr(tex, "swizzle_scales_for_gemm_")
except ImportError:
    HAVE_TE_MXFP8_SWIZZLE = False

logger = logging.getLogger(__name__)

# Read once at import; call sites read the module attribute, so tests can switch it.
MXFP8_WEIGHT_SWIZZLE_CACHE = env_flag("MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE", False)

# TE modules whose forward turns its weight into the GEMM operand with ``quantize_weight``.
_TE_MODULES = (
    "transformer_engine.pytorch.module.linear",
    "transformer_engine.pytorch.module.layernorm_linear",
)
# CUDA-graph implementations under which the refresh runs, or is captured, on every first
# microbatch.
_CUDA_GRAPH_IMPLS = ("none", "full_iteration")
# Attribute of a weight parameter that holds its cache.
CACHE_ATTR = "_mcore_mxfp8_swizzle_cache"
# Marks the installed ``quantize_weight`` wrappers.
_WRAPPER_ATTR = "_mcore_mxfp8_swizzle_cache_wrapper"

_warned = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(message)


def _sources(weight) -> Tuple[Optional[torch.Tensor], ...]:
    """The tensors a cache is built from: FP8 data and compact scales, row- and column-wise."""
    return (
        weight._rowwise_data,
        weight._rowwise_scale_inv,
        weight._columnwise_data,
        weight._columnwise_scale_inv,
    )


class SwizzledWeightScales:
    """GEMM-swizzled scales of one MXFP8 weight and the GEMM operand that reads them.

    ``buffers`` are the persistent row-wise and column-wise swizzled scales; ``operand``
    aliases the weight's FP8 data and points at them. ``sources`` keeps the weight's data and
    scale tensors seen at the last refresh: a weight whose storage was replaced since is
    refreshed again (holding them keeps their identities unique). ``active`` is set only while
    a training forward of a module that owns the weight runs (``cached_weight_scales``).
    """

    __slots__ = ("operand", "buffers", "sources", "active")

    def __init__(self) -> None:
        self.operand = None
        self.buffers = (None, None)
        self.sources = None
        self.active = False

    def is_stale(self, weight) -> bool:
        """Whether the cache was never filled or the weight's storage changed since."""
        if self.operand is None:
            return True
        return any(old is not new for old, new in zip(self.sources, _sources(weight)))

    # A copied or unpickled weight starts without a cache instead of sharing these buffers.
    def __deepcopy__(self, memo):
        return type(self)()

    def __reduce__(self):
        return (type(self), ())


def _refresh(cache: SwizzledWeightScales, weight) -> None:
    """Swizzle ``weight``'s current compact scales into ``cache``'s persistent buffers."""
    sources = _sources(weight)
    rowwise_data, rowwise_scale_inv, columnwise_data, columnwise_scale_inv = sources
    # TE's GEMM swizzle on a storage that aliases the weight's compact scales. It allocates the
    # swizzled scales and stores them in the staging object; the weight is not modified.
    staging = MXFP8TensorStorage(
        rowwise_data=rowwise_data,
        rowwise_scale_inv=rowwise_scale_inv if rowwise_data is not None else None,
        columnwise_data=columnwise_data,
        columnwise_scale_inv=columnwise_scale_inv if columnwise_data is not None else None,
        fp8_dtype=weight._fp8_dtype,
        quantizer=None,
        with_gemm_swizzled_scales=False,
    )
    tex.swizzle_scales_for_gemm_(staging)
    swizzled = (
        None if rowwise_data is None else staging._rowwise_scale_inv,
        None if columnwise_data is None else staging._columnwise_scale_inv,
    )
    buffers = []
    for buffer, scales in zip(cache.buffers, swizzled):
        if scales is None:
            buffers.append(None)
            continue
        if buffer is None or buffer.shape != scales.shape or buffer.dtype != scales.dtype:
            # Allocated once, on the first (eager) step, so CUDA graphs see a fixed address.
            buffer = torch.empty_like(scales)
        buffer.copy_(scales)
        buffers.append(buffer)
    cache.buffers = tuple(buffers)
    cache.sources = sources
    operand = cache.operand
    if operand is None or operand.shape != weight.shape or operand.dtype != weight.dtype:
        operand = MXFP8Tensor(
            shape=weight.shape,
            dtype=weight.dtype,
            rowwise_data=rowwise_data,
            rowwise_scale_inv=buffers[0],
            columnwise_data=columnwise_data,
            columnwise_scale_inv=buffers[1],
            fp8_dtype=weight._fp8_dtype,
            quantizer=weight._quantizer,
            with_gemm_swizzled_scales=True,
            requires_grad=False,
            device=weight.device,
        )
        # Saved for backward like a weight: activation offloading must leave it in place.
        operand._do_not_offload = True
        operand._TE_do_not_offload = True
        cache.operand = operand
    else:
        operand._rowwise_data, operand._rowwise_scale_inv = rowwise_data, buffers[0]
        operand._columnwise_data, operand._columnwise_scale_inv = columnwise_data, buffers[1]
        operand._fp8_dtype = weight._fp8_dtype


def _in_te_graphed_callable() -> bool:
    """Whether TE's ``make_graphed_callables`` is running the forward (warmup or capture).

    Not ``FP8GlobalStateManager.fp8_graph_capturing()``: that is also true during any stream
    capture, including the full-iteration graph, which must capture the cached path.
    """
    state = getattr(FP8GlobalStateManager, "quantization_state", None)
    return bool(getattr(state, "fp8_graph_capturing", False))


def _wrap_quantize_weight(quantize_weight):
    """Wrap TE's ``quantize_weight`` to hand GEMMs the cached operand of a cached weight."""

    @functools.wraps(quantize_weight)
    def wrapper(*args, **kwargs):
        weightmat, new_workspace = quantize_weight(*args, **kwargs)
        if not MXFP8_WEIGHT_SWIZZLE_CACHE or args:  # TE passes keyword arguments only.
            return weightmat, new_workspace
        weight = kwargs.get("tensor")
        # TE returns a primary quantized weight itself (after updating its usages).
        cache = getattr(weightmat, CACHE_ATTR, None) if weightmat is weight else None
        if (
            cache is None
            or not cache.active
            or new_workspace is not None
            # No is_first_microbatch: the caller makes no promise that the weight stays fixed
            # until the next first microbatch.
            or not kwargs.get("cache", False)
            # TE's per-layer graphs gate weight updates with a device flag instead.
            or kwargs.get("skip_update_flag") is not None
            or _in_te_graphed_callable()
            or kwargs.get("fsdp_group") is not None
            or not isinstance(weight, MXFP8Tensor)
            or weight._with_gemm_swizzled_scales
            or not isinstance(kwargs.get("quantizer"), MXFP8Quantizer)
            # Dequantizing backward overrides read the operand's scales as compact.
            or getattr(FP8GlobalStateManager.get_fp8_recipe(), "backward_override", None)
            is not None
        ):
            return weightmat, new_workspace
        if kwargs.get("update_workspace", True) or cache.is_stale(weight):
            _refresh(cache, weight)
        return cache.operand, None

    setattr(wrapper, _WRAPPER_ATTR, True)
    return wrapper


def _install() -> bool:
    """Wrap ``quantize_weight`` in the TE modules (idempotent); False if TE has none to wrap."""
    installed = False
    for name in _TE_MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        quantize_weight = getattr(module, "quantize_weight", None)
        if quantize_weight is None:
            continue
        if not getattr(quantize_weight, _WRAPPER_ATTR, False):
            module.quantize_weight = _wrap_quantize_weight(quantize_weight)
            logger.info(
                "MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE: %s.quantize_weight hands GEMMs MXFP8 primary "
                "weights with scales swizzled once per step.",
                name,
            )
        installed = True
    if not installed:
        _warn_once(
            "hook",
            "MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE is set, but Transformer Engine's linear modules "
            "have no quantize_weight to hook; GEMMs keep swizzling the weight scales.",
        )
    return installed


def track_module_weights(module: torch.nn.Module) -> List[SwizzledWeightScales]:
    """Give the primary MXFP8 weights of a TE ``Linear``/``LayerNormLinear`` a swizzle cache.

    Returns the caches of the module's weights. Weights that are not primary MXFP8 tensors,
    weights managed by FSDP (whose storage is re-gathered between forward and backward),
    modules under per-layer CUDA graphs and batch-invariant mode (whose GEMM substitutes may
    dequantize the operand) get none.
    """
    if not HAVE_TE_MXFP8_SWIZZLE:
        _warn_once(
            "te",
            "MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE is set, but Transformer Engine lacks MXFP8 "
            "tensors or swizzle_scales_for_gemm_; GEMMs keep swizzling the weight scales.",
        )
        return []
    config = module.config
    cuda_graph_impl = getattr(config, "cuda_graph_impl", "none")
    if cuda_graph_impl not in _CUDA_GRAPH_IMPLS:
        _warn_once(
            f"cuda_graph_impl:{cuda_graph_impl}",
            "MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE is ignored with cuda_graph_impl="
            f"{cuda_graph_impl!r}: per-layer graph replays would skip the refresh of the "
            "cached scales. Use 'none' or 'full_iteration'.",
        )
        return []
    if getattr(config, "batch_invariant_mode", False):
        _warn_once(
            "batch_invariant_mode",
            "MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE is ignored in batch-invariant mode.",
        )
        return []
    caches = []
    for name in getattr(module, "weight_names", ("weight",)):
        weight = getattr(module, name, None)
        cache = getattr(weight, CACHE_ATTR, None)
        if cache is None:
            if (
                not isinstance(weight, MXFP8Tensor)
                or weight._with_gemm_swizzled_scales
                or hasattr(weight, "__fsdp_param__")
                or hasattr(weight, "_megatron_fsdp_model")
                or not _install()
            ):
                continue
            cache = SwizzledWeightScales()
            setattr(weight, CACHE_ATTR, cache)
        caches.append(cache)
    return caches


@contextlib.contextmanager
def cached_weight_scales(module: torch.nn.Module):
    """Within this context, TE GEMMs of ``module``'s primary MXFP8 weights read cached scales.

    Megatron's TE wrappers enter it around their forward while the switch is on. Only training
    forwards (training mode, gradients enabled) use the cache: they belong to a schedule that
    flags each step's first microbatch, which is when the cache refreshes. Other forwards, and
    calls outside this context, read the weight as without the switch.
    """
    caches = track_module_weights(module) if module.training and torch.is_grad_enabled() else []
    for cache in caches:
        cache.active = True
    try:
        yield
    finally:
        for cache in caches:
            cache.active = False
