# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""OCP MXFP4 fake quantization kernel and MoE expert QAT parameter hooks.

Rounds routed MoE expert weights onto the OCP MXFP4 grid (E2M1 elements in 1x32
blocks with E8M0 power-of-two scales, ties to nearest even, block amax floored
at ``6 * 2**-126``) at the parameter publication boundary — right before
forward/backward consumes high-precision weights or right before MXFP8
quantization when ``fp8_param_gather`` + ``reuse_grad_buf_for_mxfp8_param_ag``
is enabled.
"""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

MXFP4_MAX = 6.0
MXFP4_BLOCK_SIZE = 32
# Block amaxes below this floor share the smallest normal power-of-two scale, 2**-126.
MXFP4_AMAX_FLOOR = MXFP4_MAX * 2.0**-126
MOE_EXPERT_FAKE_QUANT_MXFP4 = "mxfp4"
MOE_EXPERT_FAKE_QUANT_ATTR = "moe_expert_fake_quant"


if HAVE_TRITON:

    @triton.jit
    def _ceil_pow2(v):
        """Return ``2 ** ceil(log2(v))`` for positive normal fp32 values, exact at powers of two."""
        bits = v.to(tl.int32, bitcast=True)
        exponent = ((bits >> 23) & 0xFF) - 127
        has_mantissa = (bits & 0x7FFFFF) != 0
        exponent = exponent + has_mantissa.to(tl.int32)
        return ((exponent + 127) << 23).to(tl.float32, bitcast=True)

    @triton.jit
    def _fake_quant_mxfp4_kernel(
        x_ptr,
        out_ptr,
        n_rows,
        FMAX: tl.constexpr,
        INV_FMAX: tl.constexpr,
        AMAX_FLOOR: tl.constexpr,
        BLOCK: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * ROWS + tl.arange(0, ROWS).to(tl.int64)
        cols = tl.arange(0, BLOCK).to(tl.int64)
        mask = (rows < n_rows)[:, None]
        offs = rows[:, None] * BLOCK + cols[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), AMAX_FLOOR)
        scale = _ceil_pow2(amax * INV_FMAX)
        scaled = tl.minimum(tl.maximum(x / scale[:, None], -FMAX), FMAX)
        mag = tl.abs(scaled)
        step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))
        sign = tl.where(scaled > 0, 1.0, tl.where(scaled < 0, -1.0, 0.0))
        q = libdevice.rint(mag / step) * step * sign
        out = q * scale[:, None]
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def _fake_quant_mxfp4_torch(xc: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch fallback matching ``_fake_quant_mxfp4_kernel`` bit for bit."""
    blocks = xc.reshape(-1, MXFP4_BLOCK_SIZE).float()
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(MXFP4_AMAX_FLOOR)
    scaled_amax = amax * (1.0 / MXFP4_MAX)
    bits = scaled_amax.contiguous().view(torch.int32)
    scale = (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)) << 23
    scale = scale.view(torch.float32)
    scaled = (blocks / scale).clamp(-MXFP4_MAX, MXFP4_MAX)
    mag = scaled.abs()
    step = torch.where(mag < 2.0, 0.5, torch.where(mag < 4.0, 1.0, 2.0))
    sign = torch.where(scaled > 0, 1.0, torch.where(scaled < 0, -1.0, 0.0))
    q = torch.round(mag / step) * step * sign
    out.copy_((q * scale).reshape(xc.shape).to(out.dtype))
    return out


def fake_quant_mxfp4(x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Round ``x`` onto the MXFP4 grid with per-32 power-of-two scales, into ``out`` if given.

    ``out`` may be ``x`` itself: each program reads its rows before writing them back.
    """
    if x.ndim == 0 or x.shape[-1] % MXFP4_BLOCK_SIZE != 0:
        raise ValueError(
            f"Last dimension of input ({tuple(x.shape)}) must be divisible by "
            f"{MXFP4_BLOCK_SIZE} for MXFP4 fake quantization."
        )
    xc = x.contiguous()
    if out is None:
        out = torch.empty_like(xc)
    else:
        if not out.is_contiguous():
            raise ValueError("Output tensor for MXFP4 fake quantization must be contiguous.")
        if out.shape != xc.shape:
            raise ValueError(
                f"Output shape {tuple(out.shape)} does not match input shape {tuple(xc.shape)}."
            )
        if out.device != xc.device:
            raise ValueError(f"Output device {out.device} does not match input device {xc.device}.")
    if xc.numel() == 0:
        return out
    if HAVE_TRITON and xc.is_cuda:
        n_rows = xc.numel() // MXFP4_BLOCK_SIZE
        rows_per_prog = 64
        _fake_quant_mxfp4_kernel[(triton.cdiv(n_rows, rows_per_prog),)](
            xc,
            out,
            n_rows,
            FMAX=MXFP4_MAX,
            INV_FMAX=1.0 / MXFP4_MAX,
            AMAX_FLOOR=MXFP4_AMAX_FLOOR,
            BLOCK=MXFP4_BLOCK_SIZE,
            ROWS=rows_per_prog,
        )
        return out
    return _fake_quant_mxfp4_torch(xc, out)


def tag_moe_expert_fake_quant_params(experts_module: torch.nn.Module, mode: str) -> int:
    """Tag all routed expert linear weight parameters under ``experts_module`` for fake QAT."""
    if mode != MOE_EXPERT_FAKE_QUANT_MXFP4:
        raise ValueError(
            f"Unsupported moe_expert_fake_quant mode {mode!r}; "
            f"expected {MOE_EXPERT_FAKE_QUANT_MXFP4!r}."
        )
    tagged = 0
    for name, param in experts_module.named_parameters():
        leaf_name = name.rsplit(".", 1)[-1]
        if not leaf_name.startswith("weight") or param.ndim < 2:
            continue
        if param.shape[-1] % MXFP4_BLOCK_SIZE != 0:
            raise ValueError(
                f"Routed expert weight {name!r} has shape {tuple(param.shape)}, whose last "
                f"dimension must be divisible by {MXFP4_BLOCK_SIZE} for MXFP4 fake quantization."
            )
        setattr(param, MOE_EXPERT_FAKE_QUANT_ATTR, mode)
        tagged += 1
    if tagged == 0:
        raise RuntimeError(
            f"No routed expert weight parameters found under {type(experts_module).__name__} "
            f"to tag for moe_expert_fake_quant={mode!r}."
        )
    return tagged


def is_moe_expert_fake_quant_param(param: torch.Tensor) -> bool:
    """Return True if ``param`` is tagged for MoE expert fake quantization."""
    return getattr(param, MOE_EXPERT_FAKE_QUANT_ATTR, None) == MOE_EXPERT_FAKE_QUANT_MXFP4


def convert_main_param_to_model_param(
    src: torch.Tensor,
    dst: Optional[torch.Tensor] = None,
    *,
    param: torch.Tensor,
    shard_start: int = 0,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Convert an FP32 master tensor or aligned shard into a fake-quantized model/buffer tensor.

    Applies OCP MXFP4 fake quantization directly to ``src`` (typically FP32 master values)
    and casts directly to ``dst.dtype`` (or ``out_dtype``) in a single fused kernel launch
    without modifying ``src``.

    For sharded optimizers (e.g. ``DistributedOptimizer``), ``shard_start`` is the element
    offset of ``src`` within the flattened logical ``param``; both ``shard_start`` and
    ``src.numel()`` must be multiples of ``MXFP4_BLOCK_SIZE`` (32) so every 1x32 MXFP4 block
    is owned completely by a single rank.
    """
    if not is_moe_expert_fake_quant_param(param):
        raise ValueError(
            "convert_main_param_to_model_param() called on a parameter not tagged for "
            "MXFP4 fake quantization."
        )
    if hasattr(param, "__fsdp_param__"):
        raise RuntimeError("MXFP4 fake QAT does not support Megatron FSDP weights.")

    from megatron.core.fp4_utils import is_nvfp4tensor
    from megatron.core.fp8_utils import (
        is_float8tensor,
        is_grouped_tensor,
        is_grouped_tensor_with_quantized_storage,
    )

    if is_float8tensor(src) or is_nvfp4tensor(src) or is_grouped_tensor_with_quantized_storage(src):
        raise RuntimeError(
            "convert_main_param_to_model_param() expects a high-precision source tensor, "
            f"got quantized TE tensor ({type(src).__name__})."
        )
    if shard_start % MXFP4_BLOCK_SIZE != 0 or src.numel() % MXFP4_BLOCK_SIZE != 0:
        raise ValueError(
            "Sharded MXFP4 fake quantization requires 32-element block alignment: "
            f"got shard_start={shard_start}, shard_numel={src.numel()} "
            f"(param shape={tuple(param.shape)})."
        )

    with torch.no_grad():
        src_detached = src.detach().contiguous()
        if src_detached.numel() == 0:
            if dst is not None:
                return dst
            target_dtype = out_dtype if out_dtype is not None else src_detached.dtype
            return torch.empty(src_detached.shape, dtype=target_dtype, device=src_detached.device)

        src_blocks = src_detached.view(-1, MXFP4_BLOCK_SIZE)

        if dst is None:
            target_dtype = out_dtype if out_dtype is not None else src_detached.dtype
            out = torch.empty(src_detached.shape, dtype=target_dtype, device=src_detached.device)
            fake_quant_mxfp4(src_blocks, out=out.view(-1, MXFP4_BLOCK_SIZE))
            return out

        if (
            is_float8tensor(dst)
            or is_nvfp4tensor(dst)
            or is_grouped_tensor_with_quantized_storage(dst)
        ):
            raise RuntimeError(
                "convert_main_param_to_model_param() destination must be high-precision "
                f"storage (BF16/FP16/FP32), got quantized TE tensor ({type(dst).__name__})."
            )

        if is_grouped_tensor(dst):
            rowwise_data = getattr(dst, "rowwise_data", None)
            if rowwise_data is None:
                raise RuntimeError("High-precision GroupedTensor is missing rowwise_data.")
            dst_buf = rowwise_data.detach()
        else:
            dst_buf = dst.detach()

        if not dst_buf.is_contiguous():
            raise ValueError(
                "Destination tensor for MXFP4 master-to-model conversion must be contiguous."
            )
        if dst_buf.numel() != src_detached.numel():
            raise ValueError(
                f"Destination numel ({dst_buf.numel()}) does not match source numel "
                f"({src_detached.numel()})."
            )
        if dst_buf.device != src_detached.device:
            raise ValueError(
                f"Destination device ({dst_buf.device}) does not match source device "
                f"({src_detached.device})."
            )
        fake_quant_mxfp4(src_blocks, out=dst_buf.view(-1, MXFP4_BLOCK_SIZE))
        return dst


def maybe_fake_quantize_expert_weight(
    param: torch.Tensor, src: Optional[torch.Tensor] = None, *, in_place: bool = False
) -> Optional[torch.Tensor]:
    """Fake-quantize a tagged routed expert weight at the parameter publication boundary.

    When ``src`` is provided, rounds ``src`` (using ``param.shape`` for the 1x32 block axis)
    before quantization and returns the rounded tensor with ``src.shape``; ``in_place=True``
    mutates contiguous temporary gather buffers in place, while ``in_place=False`` leaves
    master weights untouched.

    When ``src`` is ``None``, rounds a high-precision (BF16/FP16 or high-precision TE
    ``GroupedTensor``) ``param`` in place.
    """
    if getattr(param, MOE_EXPERT_FAKE_QUANT_ATTR, None) != MOE_EXPERT_FAKE_QUANT_MXFP4:
        return src
    if hasattr(param, "__fsdp_param__"):
        raise RuntimeError("MXFP4 fake QAT does not support Megatron FSDP weights.")

    from megatron.core.fp4_utils import is_nvfp4tensor
    from megatron.core.fp8_utils import (
        is_float8tensor,
        is_grouped_tensor,
        is_grouped_tensor_with_quantized_storage,
    )

    with torch.no_grad():
        if src is not None:
            if (
                is_float8tensor(src)
                or is_nvfp4tensor(src)
                or is_grouped_tensor_with_quantized_storage(src)
            ):
                raise RuntimeError(
                    "MXFP4 fake QAT expects a high-precision source tensor before quantization, "
                    f"got quantized TE tensor ({type(src).__name__})."
                )
            if src.numel() != param.numel():
                raise ValueError(
                    f"Source tensor numel ({src.numel()}) does not match parameter numel "
                    f"({param.numel()}, shape={tuple(param.shape)}) for MXFP4 fake quantization."
                )
            src_detached = src.detach()
            if in_place and src_detached.is_contiguous():
                view = src_detached.view(param.shape)
                fake_quant_mxfp4(view, out=view)
                return src
            return fake_quant_mxfp4(src_detached.contiguous().view(param.shape)).view(src.shape)

        if (
            is_float8tensor(param)
            or is_nvfp4tensor(param)
            or is_grouped_tensor_with_quantized_storage(param)
        ):
            raise RuntimeError(
                "Cannot apply in-place MXFP4 fake quantization directly to a quantized TE "
                "parameter; round its high-precision source before quantization."
            )

        if is_grouped_tensor(param):
            rowwise_data = getattr(param, "rowwise_data", None)
            if rowwise_data is None:
                raise RuntimeError("High-precision GroupedTensor is missing rowwise_data.")
            buf = rowwise_data.detach()
            if not buf.is_contiguous():
                raise RuntimeError(
                    "MXFP4 fake QAT requires contiguous GroupedTensor rowwise_data for "
                    "in-place rounding."
                )
            view = buf.view(param.shape)
            fake_quant_mxfp4(view, out=view)
            return None

        detached = param.detach()
        if not detached.is_contiguous():
            raise RuntimeError(
                "MXFP4 fake QAT requires contiguous expert weight tensors for in-place rounding."
            )
        fake_quant_mxfp4(detached, out=detached)
        return None


__all__ = [
    "MOE_EXPERT_FAKE_QUANT_ATTR",
    "MOE_EXPERT_FAKE_QUANT_MXFP4",
    "MXFP4_AMAX_FLOOR",
    "MXFP4_BLOCK_SIZE",
    "MXFP4_MAX",
    "convert_main_param_to_model_param",
    "fake_quant_mxfp4",
    "is_moe_expert_fake_quant_param",
    "maybe_fake_quantize_expert_weight",
    "tag_moe_expert_fake_quant_params",
]
