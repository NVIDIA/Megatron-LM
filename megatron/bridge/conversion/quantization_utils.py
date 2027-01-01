# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b57951ad292e43209f1cc7d4b5500768365a20ac/src/megatron/bridge/models/conversion/quantization_utils.py
# DeepSeek-V4's FP8 and packed-MXFP4 helpers are adapted from
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/conversion/quantization_utils.py
# Source license: Apache-2.0.

import math
from collections.abc import Callable, Mapping

import torch
import torch.nn.functional as F

FP8_BLOCK_SIZE = 128
FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
FP8_E4M3_MAX = 448.0
FP4_E2M1_MAX = 6.0
MXFP4_BLOCK_SIZE = 32


def is_fp8_tensor(tensor: torch.Tensor) -> bool:
    """Return whether *tensor* uses one of PyTorch's FP8 dtypes."""
    return tensor.dtype in FP8_DTYPES


def is_float8_e8m0_dtype(dtype: torch.dtype) -> bool:
    """Return whether *dtype* is PyTorch's E8M0 scale dtype."""
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    return e8m0_dtype is not None and dtype == e8m0_dtype


def _smallest_positive_float(dtype: torch.dtype) -> float:
    """Return the smallest strictly positive representable value (subnormal) of *dtype*."""
    finfo = torch.finfo(dtype)
    return finfo.smallest_normal * finfo.eps


def scale_from_amax(
    amax: torch.Tensor, max_quantized_value: float, scale_dtype: torch.dtype
) -> torch.Tensor:
    """Build positive quantization scales in the same scale family as ``scale_dtype``."""
    if is_float8_e8m0_dtype(scale_dtype):
        scale = torch.where(amax > 0, amax / max_quantized_value, torch.ones_like(amax))
        scale = scale.clamp(min=2.0**-127, max=2.0**127)
        return torch.exp2(torch.ceil(torch.log2(scale)))
    # Clamp strictly positive blocks to the smallest representable positive value
    # (subnormal) of both amax.dtype and scale_dtype so subnormal amax / max_quantized_value
    # never underflows to 0.0 and produces 0 / 0 = NaN while preserving valid subnormal scales.
    min_scale = _smallest_positive_float(amax.dtype)
    if scale_dtype.is_floating_point:
        min_scale = max(min_scale, _smallest_positive_float(scale_dtype))
    return torch.where(
        amax > 0,
        (amax / max_quantized_value).clamp(min=min_scale),
        torch.ones_like(amax),
    )


def fp8_weight_block_size(hf_config: object) -> tuple[int, int] | None:
    """Return the ``quantization_config.weight_block_size`` an HF config declares, if any."""
    quantization_config = getattr(hf_config, "quantization_config", None)
    if hasattr(quantization_config, "to_dict"):
        quantization_config = quantization_config.to_dict()
    if (
        not isinstance(quantization_config, Mapping)
        or quantization_config.get("weight_block_size") is None
    ):
        return None
    rows, cols = quantization_config["weight_block_size"]
    return int(rows), int(cols)


def dequantize_fp8_scale_inv(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: tuple[int, int] | None = None,
    name: str = "",
) -> torch.Tensor:
    """Dequantize FP8 codes with their ``*_scale_inv`` companion into float32.

    Fine-grained FP8 checkpoints (``quant_method: "fp8"``, as in DeepSeek-V3 and Qwen3 FP8) store
    one scale per ``block_size`` block of the last two weight dimensions, with partial blocks at
    the edges (``ceil``-shaped grids), or a single scale for the whole tensor. The weight is
    ``weight.float() * scale_inv`` broadcast over each block. Leading dimensions, such as stacked
    experts, must match between the weight and its scale grid.

    Args:
        weight: FP8 tensor with at least two dimensions.
        scale_inv: Scale grid, or a tensor holding one scale.
        block_size: ``(rows, cols)`` of one block; defaults to ``FP8_BLOCK_SIZE`` squared.
        name: Tensor name for error messages.

    Raises:
        ValueError: If the scale grid does not match the weight shape and block size.
    """
    if scale_inv.numel() == 1:
        return weight.float() * scale_inv.float().reshape(())
    label = name or "<unnamed>"
    if weight.ndim < 2:
        raise ValueError(
            f"Cannot dequantize FP8 tensor {label} of shape {tuple(weight.shape)} with a scale_inv of shape "
            f"{tuple(scale_inv.shape)}: block scales need at least two weight dimensions."
        )
    rows, cols = block_size or (FP8_BLOCK_SIZE, FP8_BLOCK_SIZE)
    *leading, m, n = weight.shape
    expected = (*leading, math.ceil(m / rows), math.ceil(n / cols))
    if tuple(scale_inv.shape) != expected:
        raise ValueError(
            f"Cannot dequantize FP8 tensor {label} of shape {tuple(weight.shape)}: its scale_inv "
            f"has shape {tuple(scale_inv.shape)}, but {rows}x{cols} blocks need {expected}."
        )
    # Scale one row of blocks at a time so the only full-size temporary is the float32 result.
    out = weight.float()
    row_scales = scale_inv.float().repeat_interleave(cols, dim=-1)[..., :n]
    for i in range(expected[-2]):
        out[..., i * rows : (i + 1) * rows, :] *= row_scales[..., i : i + 1, :]
    return out


def dequantize_fp8_scale_inv_weights(
    hf_param: str | Mapping[str, str],
    hf_weights: torch.Tensor | Mapping[str, torch.Tensor],
    hf_state_dict: Mapping[str, torch.Tensor],
    *,
    block_size: tuple[int, int] | None = None,
) -> torch.Tensor | Mapping[str, torch.Tensor]:
    """Dequantize loaded FP8 tensors that have a ``<name>_scale_inv`` companion in the checkpoint.

    ``hf_weights`` is what a bridge's ``maybe_modify_loaded_hf_weight`` returned for ``hf_param``.
    Tensors that are not FP8 or have no companion are returned unchanged, and so is ``hf_weights``
    when nothing needs dequantizing.
    """

    def dequantize(name: str, tensor: torch.Tensor) -> torch.Tensor:
        scale_inv = hf_state_dict.get(f"{name}_scale_inv") if is_fp8_tensor(tensor) else None
        if scale_inv is None:
            return tensor
        return dequantize_fp8_scale_inv(tensor, scale_inv, block_size=block_size, name=name)

    if isinstance(hf_weights, torch.Tensor):
        return dequantize(hf_param, hf_weights) if isinstance(hf_param, str) else hf_weights
    if not isinstance(hf_param, Mapping) or not any(
        isinstance(tensor, torch.Tensor) and is_fp8_tensor(tensor) for tensor in hf_weights.values()
    ):
        return hf_weights
    return {
        key: (
            dequantize(hf_param[key], tensor)
            if key in hf_param and isinstance(tensor, torch.Tensor)
            else tensor
        )
        for key, tensor in hf_weights.items()
    }


def dequantize_fp8_e4m3fn_with_scale(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    name: str = "",
    block_size: int = FP8_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
    block_scales: bool = False,
) -> torch.Tensor:
    """Dequantize FP8 E4M3 weights with a companion scale tensor.

    Supports three common HF checkpoint scale layouts:
    1-D per-row or row-block scales, 2-D per-row K tiles, and 2-D block scales.
    A 2-D scale with one row per weight row is read as per-row K tiles. That is also the
    shape of a one-row weight's block grid, so callers whose checkpoint declares square
    ``block_size`` blocks set ``block_scales``, which reads every scale as that grid.
    """
    weight_f32 = weight.to(torch.float32)
    scale_f32 = scale.to(torch.float32)
    if scale_f32.dim() == 1 and not block_scales:
        if scale_f32.shape[0] == weight_f32.shape[0]:
            scale_exp = scale_f32.unsqueeze(1)
        else:
            scale_exp = scale_f32.repeat_interleave(block_size)[: weight_f32.shape[0]].unsqueeze(1)
        scale_exp = scale_exp.expand_as(weight_f32)
    elif scale_f32.dim() != 2:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(f"Unsupported FP8 scale rank{label}: scale={tuple(scale.shape)}")
    elif scale_f32.shape[0] == weight_f32.shape[0] and not block_scales:
        tile_k = weight_f32.shape[1] // scale_f32.shape[1]
        scale_exp = scale_f32.repeat_interleave(tile_k, dim=1)[:, : weight_f32.shape[1]]
    else:
        if block_scales:
            rows, cols = weight_f32.shape
            expected_shape = (
                (rows + block_size - 1) // block_size,
                (cols + block_size - 1) // block_size,
            )
            if tuple(scale_f32.shape) != expected_shape:
                label = f" for {name!r}" if name else ""
                raise RuntimeError(
                    f"Unsupported FP8 block scale geometry{label}: weight={tuple(weight.shape)} "
                    f"scale={tuple(scale.shape)} expected={expected_shape}"
                )
        scale_exp = scale_f32.repeat_interleave(block_size, dim=0)[: weight_f32.shape[0]]
        scale_exp = scale_exp.repeat_interleave(block_size, dim=1)[:, : weight_f32.shape[1]]
    if scale_exp.shape != weight_f32.shape:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"FP8 dequant shape mismatch{label}: "
            f"weight={tuple(weight_f32.shape)} scale={tuple(scale.shape)} "
            f"scale_exp={tuple(scale_exp.shape)}"
        )
    return (weight_f32 * scale_exp).to(dtype)


def _quantize_fp8_2d_blocks(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    name: str = "",
    block_size: int = FP8_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = weight.shape
    scale_rows, scale_cols = source_scale.shape
    expected_shape = ((rows + block_size - 1) // block_size, (cols + block_size - 1) // block_size)
    if (scale_rows, scale_cols) != expected_shape:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"Unsupported FP8 scale geometry{label}: "
            f"weight={tuple(weight.shape)} scale={tuple(source_scale.shape)} expected={expected_shape}"
        )

    weight_f32 = weight.to(torch.float32)
    pad_rows = scale_rows * block_size - rows
    pad_cols = scale_cols * block_size - cols
    if pad_rows or pad_cols:
        weight_f32 = F.pad(weight_f32, (0, pad_cols, 0, pad_rows))

    blocks = weight_f32.view(scale_rows, block_size, scale_cols, block_size).transpose(1, 2)
    scale_f32 = scale_from_amax(blocks.abs().amax(dim=(-1, -2)), FP8_E4M3_MAX, source_scale.dtype)
    q_blocks = (blocks / scale_f32[:, :, None, None]).to(torch.float8_e4m3fn)
    q_weight = q_blocks.transpose(1, 2).reshape(scale_rows * block_size, scale_cols * block_size)[
        :rows, :cols
    ]
    return q_weight.contiguous(), scale_f32.to(dtype=source_scale.dtype)


def _quantize_fp8_per_row_tiles(
    weight: torch.Tensor, source_scale: torch.Tensor, *, name: str = ""
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = weight.shape
    scale_rows, scale_cols = source_scale.shape
    if scale_rows != rows or scale_cols <= 0 or cols % scale_cols != 0:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"Unsupported per-row FP8 scale geometry{label}: "
            f"weight={tuple(weight.shape)} scale={tuple(source_scale.shape)}"
        )

    tile_cols = cols // scale_cols
    grouped = weight.to(torch.float32).reshape(rows, scale_cols, tile_cols)
    scale_f32 = scale_from_amax(grouped.abs().amax(dim=-1), FP8_E4M3_MAX, source_scale.dtype)
    q_weight = (grouped / scale_f32[:, :, None]).to(torch.float8_e4m3fn).reshape(rows, cols)
    return q_weight.contiguous(), scale_f32.to(dtype=source_scale.dtype)


def _quantize_fp8_1d_scale(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    name: str = "",
    block_size: int = FP8_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, _ = weight.shape
    scale_len = source_scale.numel()
    weight_f32 = weight.to(torch.float32)

    if scale_len == rows:
        scale_f32 = scale_from_amax(weight_f32.abs().amax(dim=1), FP8_E4M3_MAX, source_scale.dtype)
        q_weight = (weight_f32 / scale_f32[:, None]).to(torch.float8_e4m3fn)
        return q_weight.contiguous(), scale_f32.to(dtype=source_scale.dtype)

    expected_len = (rows + block_size - 1) // block_size
    if scale_len != expected_len:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"Unsupported 1-D FP8 scale geometry{label}: "
            f"weight={tuple(weight.shape)} scale={tuple(source_scale.shape)} expected_len={expected_len}"
        )

    q_weight = torch.empty_like(weight_f32, dtype=torch.float8_e4m3fn)
    scale_f32 = torch.empty(scale_len, dtype=torch.float32, device=weight.device)
    for block_idx in range(scale_len):
        row_start = block_idx * block_size
        row_end = min(row_start + block_size, rows)
        block = weight_f32[row_start:row_end]
        block_scale = scale_from_amax(
            block.abs().amax().reshape(()), FP8_E4M3_MAX, source_scale.dtype
        )
        q_weight[row_start:row_end] = (block / block_scale).to(torch.float8_e4m3fn)
        scale_f32[block_idx] = block_scale
    return q_weight.contiguous(), scale_f32.to(dtype=source_scale.dtype)


def quantize_fp8_e4m3fn_like_scale(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    name: str = "",
    block_size: int = FP8_BLOCK_SIZE,
    block_scales: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight to FP8 E4M3 using ``source_scale`` geometry and dtype.

    ``block_scales`` declares square ``block_size`` blocks, as in
    :func:`dequantize_fp8_e4m3fn_with_scale`.
    """
    if weight.ndim != 2:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(f"FP8 quantized export expects a 2-D weight{label}, got {weight.ndim}D")

    if source_scale.ndim == 1 and not block_scales:
        return _quantize_fp8_1d_scale(weight, source_scale, name=name, block_size=block_size)

    if source_scale.ndim != 2:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(f"Unsupported FP8 scale rank{label}: scale={tuple(source_scale.shape)}")

    if source_scale.shape[0] == weight.shape[0] and not block_scales:
        return _quantize_fp8_per_row_tiles(weight, source_scale, name=name)

    return _quantize_fp8_2d_blocks(weight, source_scale, name=name, block_size=block_size)


# FP4 E2M1 values indexed by their 4-bit code; the high bit is the sign.
_FP4_E2M1_TABLE_VALUES = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _fp4_e2m1_byte_pairs(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Map each byte to its two E2M1 values, low nibble first."""
    lut = torch.tensor(_FP4_E2M1_TABLE_VALUES, dtype=dtype, device=device)
    codes = torch.arange(256, device=device)
    return torch.stack((lut[codes & 0x0F], lut[codes >> 4]), dim=-1)


def dequantize_mxfp4(
    blocks: torch.Tensor,
    scales: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
    rows_per_chunk: int = 256 * 1024,
) -> torch.Tensor:
    """Dequantize GPT-OSS MXFP4 block/scales tensors.

    Each byte of ``blocks`` packs two FP4 E2M1 values (low nibble first). Each row of
    ``blocks`` shares one E8M0 exponent from ``scales``, stored with a bias of 127.

    Args:
        blocks: Packed values with shape ``(*prefix, groups, bytes_per_group)``.
        scales: Biased exponents with shape ``(*prefix, groups)``.
        dtype: Output dtype.
        rows_per_chunk: Rows dequantized per step, to bound temporary memory.

    Returns:
        Dequantized tensor with shape ``(*prefix, groups * bytes_per_group * 2)``.
    """
    assert blocks.shape[:-1] == scales.shape, f"{blocks.shape=} does not match {scales.shape=}"
    pairs = _fp4_e2m1_byte_pairs(dtype, blocks.device)

    *prefix_shape, G, B = blocks.shape
    rows_total = math.prod(prefix_shape) * G

    blocks = blocks.reshape(rows_total, B)
    scales = scales.reshape(rows_total, 1)

    out = torch.empty(rows_total, B * 2, dtype=dtype, device=blocks.device)

    for r0 in range(0, rows_total, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, rows_total)

        blk = blocks[r0:r1]
        exp = scales[r0:r1].to(torch.int32) - 127
        sub = out[r0:r1]
        # A packed byte selects both adjacent BF16/FP values in one lookup.
        torch.index_select(pairs, 0, blk.reshape(-1).int(), out=sub.view(-1, 2))
        torch.ldexp(sub, exp, out=sub)

    return out.reshape(*prefix_shape, G, B * 2).view(*prefix_shape, G * B * 2)


def dequantize_mxfp4_e2m1_packed(
    weight_packed: torch.Tensor, scale: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Dequantize MXFP4 E2M1 weights packed two values per byte.

    ``scale`` is expected to be one scale per row and per K tile. ``uint8``
    E8M0 tensors use exponent bias 127 and are decoded to powers of two.
    """
    pairs = _fp4_e2m1_byte_pairs(torch.float32, weight_packed.device)
    packed = weight_packed.view(torch.uint8).reshape(-1)
    logical = pairs.index_select(0, packed.int()).view(weight_packed.shape[0], -1)

    if scale.dtype == torch.uint8:
        scale_f32 = torch.ldexp(
            torch.ones_like(scale, dtype=torch.float32), scale.to(torch.int32) - 127
        )
    else:
        scale_f32 = scale.to(torch.float32)
    if (
        scale_f32.dim() != 2
        or scale_f32.shape[0] != logical.shape[0]
        or logical.shape[1] % scale_f32.shape[1] != 0
    ):
        raise RuntimeError(
            f"Unsupported MXFP4 scale geometry: "
            f"weight={tuple(weight_packed.shape)} logical={tuple(logical.shape)} scale={tuple(scale.shape)}"
        )
    block_size = logical.shape[1] // scale_f32.shape[1]
    logical.view(*scale_f32.shape, block_size).mul_(scale_f32.unsqueeze(-1))
    return logical.to(dtype)


def is_mxfp4_e2m1_scale_geometry(
    weight: torch.Tensor, source_scale: torch.Tensor, *, block_size: int = MXFP4_BLOCK_SIZE
) -> bool:
    """Return whether ``source_scale`` describes packed MXFP4 E2M1 K tiles."""
    return (
        weight.ndim == 2
        and source_scale.ndim == 2
        and source_scale.shape[0] == weight.shape[0]
        and source_scale.shape[1] * block_size == weight.shape[1]
    )


def quantize_mxfp4_e2m1_like_scale(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    name: str = "",
    block_size: int = MXFP4_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight to packed MXFP4 E2M1 using source scale geometry.

    Each value rounds to the nearest E2M1 code, and an exact midpoint rounds to the even code.
    """
    if weight.ndim != 2:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"MXFP4 quantized export expects a 2-D weight{label}, got {weight.ndim}D"
        )

    rows, cols = weight.shape
    if cols % 2 != 0 or cols % block_size != 0 or source_scale.shape != (rows, cols // block_size):
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"Unsupported MXFP4 geometry{label}: weight={tuple(weight.shape)} scale={tuple(source_scale.shape)}"
        )

    weight_f32 = weight.to(torch.float32)
    packed = torch.empty((rows, cols // 2), dtype=torch.uint8, device=weight.device)
    scale_f32 = torch.empty(tuple(source_scale.shape), dtype=torch.float32, device=weight.device)
    boundaries = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device=weight.device
    )

    max_chunk_elements = 16_000_000
    rows_per_chunk = max(1, min(rows, max_chunk_elements // max(cols, 1)))
    scale_cols = source_scale.shape[1]
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        chunk = weight_f32[row_start:row_end].reshape(-1, scale_cols, block_size)
        chunk_amax = chunk.abs().amax(dim=-1)
        if source_scale.dtype == torch.uint8:
            unrounded_scale = torch.where(
                chunk_amax > 0, chunk_amax / FP4_E2M1_MAX, torch.ones_like(chunk_amax)
            )
            chunk_scale = torch.exp2(
                torch.ceil(torch.log2(unrounded_scale)).clamp(min=-127, max=127)
            )
        else:
            chunk_scale = scale_from_amax(chunk_amax, FP4_E2M1_MAX, source_scale.dtype)
        scale_f32[row_start:row_end] = chunk_scale

        normalized = chunk / chunk_scale[:, :, None]
        magnitude = normalized.abs()
        codes = torch.bucketize(magnitude, boundaries)
        # bucketize puts a value equal to a midpoint in the lower code; round ties to the even code.
        lower_code_is_odd = codes % 2 == 1
        is_tie = magnitude == boundaries[codes.clamp(max=boundaries.numel() - 1)]
        codes = (codes + (lower_code_is_odd & is_tie).to(codes.dtype)).to(torch.uint8)
        codes = (codes | ((normalized < 0).to(torch.uint8) * 8)).reshape(row_end - row_start, cols)

        lo = codes[:, 0::2].to(torch.int16)
        hi = codes[:, 1::2].to(torch.int16)
        packed[row_start:row_end] = (lo | (hi << 4)).to(torch.uint8)

    if source_scale.dtype == torch.uint8:
        output_scale = (torch.log2(scale_f32).round() + 127).clamp(min=0, max=254).to(torch.uint8)
    else:
        output_scale = scale_f32.to(dtype=source_scale.dtype)
    return packed.contiguous().view(torch.int8), output_scale


def maybe_dequantize_hf_quantized_weight(
    hf_param: str | dict[str, str],
    hf_state_dict: Mapping[str, torch.Tensor],
    *,
    dtype: torch.dtype = torch.bfloat16,
    fp8_block_scales: bool = False,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Load and dequantize HF ``*.weight`` tensors that carry sibling ``*.scale`` tensors.

    ``fp8_block_scales`` declares that FP8 ``*.scale`` tensors hold square blocks; see
    :func:`dequantize_fp8_e4m3fn_with_scale`.
    """
    if isinstance(hf_param, dict):
        return {
            k: maybe_dequantize_hf_quantized_weight(
                v, hf_state_dict, dtype=dtype, fp8_block_scales=fp8_block_scales
            )
            for k, v in hf_param.items()
        }

    weight = hf_state_dict[hf_param]

    if weight.dtype == torch.int8:
        scale_key = hf_param[: -len(".weight")] + ".scale" if hf_param.endswith(".weight") else None
        if scale_key is None or scale_key not in hf_state_dict:
            return weight.to(dtype)
        return dequantize_mxfp4_e2m1_packed(weight, hf_state_dict[scale_key], dtype=dtype)

    if weight.dtype != torch.float8_e4m3fn:
        return weight

    if not hf_param.endswith(".weight"):
        return weight.to(dtype)

    scale_key = hf_param[: -len(".weight")] + ".scale"
    if scale_key not in hf_state_dict:
        return weight.to(dtype)

    return dequantize_fp8_e4m3fn_with_scale(
        weight, hf_state_dict[scale_key], name=hf_param, dtype=dtype, block_scales=fp8_block_scales
    )


def requantize_hf_weight_scale_pairs(
    converted_weights_dict: Mapping[str, torch.Tensor],
    hf_state_dict: Mapping[str, torch.Tensor],
    *,
    use_mxfp4: Callable[[str, torch.Tensor, torch.Tensor], bool] | None = None,
    fp8_block_scales: bool = False,
) -> dict[str, torch.Tensor]:
    """Recreate quantized HF ``*.weight``/``*.scale`` pairs using source scale layout.

    ``use_mxfp4`` lets model bridges opt specific parameters into packed MXFP4
    output. Other scaled weights are emitted as FP8 E4M3, over square blocks when
    ``fp8_block_scales`` is set (see :func:`dequantize_fp8_e4m3fn_with_scale`).
    """
    result: dict[str, torch.Tensor] = {}
    for hf_param, weight in converted_weights_dict.items():
        if not hf_param.endswith(".weight"):
            if hf_param.endswith(".scale"):
                weight_key = hf_param[: -len(".scale")] + ".weight"
                if weight_key in converted_weights_dict:
                    continue
            result[hf_param] = weight
            continue

        scale_key = hf_param[: -len(".weight")] + ".scale"
        if scale_key not in hf_state_dict:
            result[hf_param] = weight
            continue

        source_scale = hf_state_dict[scale_key]
        if use_mxfp4 is not None and use_mxfp4(hf_param, weight, source_scale):
            q_weight, q_scale = quantize_mxfp4_e2m1_like_scale(weight, source_scale, name=hf_param)
        else:
            q_weight, q_scale = quantize_fp8_e4m3fn_like_scale(
                weight, source_scale, name=hf_param, block_scales=fp8_block_scales
            )

        result[hf_param] = q_weight
        result[scale_key] = q_scale
    return result
