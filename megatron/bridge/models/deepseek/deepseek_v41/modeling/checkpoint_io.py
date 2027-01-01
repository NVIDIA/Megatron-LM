# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Reading and writing the quantized tensors of the released DeepSeek-V4.1 checkpoint.

Quantized weights carry a ``<name>.scale`` companion:

  ============================  ===========================  ============================
  Tensors                       Weight                       Scale
  ============================  ===========================  ============================
  attention, shared experts     FP8 E4M3                     E8M0 per 32x32 block
  routed experts                MXFP4 E2M1, two per byte     E8M0 per 32 columns of a row
  Engram tables                 FP8 E4M3                     E8M0 per 32 columns of a row
  ============================  ===========================  ============================

A scale is a power of two, so dequantizing to BF16 loses nothing, and quantizing an unchanged
weight back in the source layout reproduces its values exactly. The stored bytes can still
differ from the source's: a scale is recomputed from the largest magnitude it covers, and one
value can be written with more than one (scale, code) pair.
"""

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from typing import Any

import torch
from torch import Tensor

from megatron.bridge.conversion import quantization_utils
from megatron.bridge.models.deepseek.deepseek_v41.modeling import checkpoint_names as names

FP8_BLOCK_SIZE = 32
"""Rows and columns of one FP8 scale block in the released checkpoint."""

ENGRAM_CHUNK_BYTES = 64 << 20
"""FP32 bytes of Engram rows converted at a time."""


def _engram_chunk_rows(width: int) -> int:
    return max(1, ENGRAM_CHUNK_BYTES // (width * 4))


def dequantize_released_weight(
    name: str, hf_state_dict: Mapping[str, Tensor], dtype: torch.dtype = torch.bfloat16
) -> Tensor:
    """Load a released tensor, dequantizing it if it has a scale companion.

    Args:
        name: Released tensor name.
        hf_state_dict: Released tensors by name; a tensor is loaded when it is indexed.
        dtype: Dtype of a dequantized weight. Other tensors keep their stored dtype.
    """
    weight = hf_state_dict[name]
    scale_name = names.scale_name(name)
    if scale_name is None or scale_name not in hf_state_dict:
        return weight
    if weight.dtype == torch.int8:
        return quantization_utils.dequantize_mxfp4_e2m1_packed(
            weight, hf_state_dict[scale_name], dtype=dtype
        )
    if weight.dtype == torch.float8_e4m3fn:
        return quantization_utils.dequantize_fp8_e4m3fn_with_scale(
            weight,
            hf_state_dict[scale_name],
            name=name,
            block_size=FP8_BLOCK_SIZE,
            dtype=dtype,
            # An Engram table has one scale per 32 columns of a row, not per square block.
            block_scales=not names.is_engram_table(name),
        )
    return weight


def quantize_like_release(
    name: str, weight: Tensor, hf_state_dict: Mapping[str, Tensor]
) -> dict[str, Tensor]:
    """Quantize ``weight`` into the layout of the released tensor it replaces.

    Args:
        name: Released name of the weight.
        weight: The weight in a floating-point dtype.
        hf_state_dict: Released tensors by name, consulted for the scale's shape and dtype.

    Returns:
        The weight under ``name``, and its scale under the companion name when the released
        tensor is quantized. A tensor without a released scale is returned unchanged. A weight
        that still equals the dequantized release is returned as the released tensors
        themselves, byte for byte; a weight that changed gets scales recomputed from its values.
    """
    scale_name = names.scale_name(name)
    if scale_name is None or scale_name not in hf_state_dict:
        return {name: weight}
    if _equals_release(name, weight, hf_state_dict):
        # Untouched since import: the released bytes are the exact export.
        return {name: hf_state_dict[name], scale_name: hf_state_dict[scale_name]}
    source_scale = hf_state_dict[scale_name]
    if ".ffn.experts." in name and quantization_utils.is_mxfp4_e2m1_scale_geometry(
        weight, source_scale
    ):
        quantized, scale = quantization_utils.quantize_mxfp4_e2m1_like_scale(
            weight, source_scale, name=name
        )
    elif names.is_engram_table(name):
        quantized, scale = _quantize_engram_table(name, weight, source_scale)
    else:
        quantized, scale = quantization_utils.quantize_fp8_e4m3fn_like_scale(
            weight, source_scale, name=name, block_size=FP8_BLOCK_SIZE, block_scales=True
        )
    return {name: quantized, scale_name: scale}


def _quantize_engram_table(
    name: str, weight: Tensor, source_scale: Tensor
) -> tuple[Tensor, Tensor]:
    """Each row owns its scales, so only a chunk of the table needs to be in FP32."""
    rows, width = weight.shape
    chunk_rows = _engram_chunk_rows(width)
    if rows <= chunk_rows or source_scale.ndim != 2 or source_scale.size(0) != rows:
        return quantization_utils.quantize_fp8_e4m3fn_like_scale(weight, source_scale, name=name)

    quantized = weight.new_empty(weight.shape, dtype=torch.float8_e4m3fn)
    scale = weight.new_empty(source_scale.shape, dtype=source_scale.dtype)
    for start in range(0, rows, chunk_rows):
        chunk = slice(start, start + chunk_rows)
        quantized[chunk], scale[chunk] = quantization_utils.quantize_fp8_e4m3fn_like_scale(
            weight[chunk], source_scale[chunk], name=name
        )
    return quantized, scale


def _equals_release(name: str, weight: Tensor, hf_state_dict: Mapping[str, Tensor]) -> bool:
    """Whether ``weight`` is what importing the released tensor ``name`` gives.

    Import dequantizes to BF16 and casts to the parameter dtype, so that is the comparison. An
    Engram table is compared in row chunks; it does not fit in memory twice.
    """
    if name not in hf_state_dict:
        return False
    released = hf_state_dict[name]
    if not names.is_engram_table(name):
        imported = dequantize_released_weight(name, hf_state_dict)
        return imported.shape == weight.shape and torch.equal(
            imported.to(device=weight.device, dtype=weight.dtype), weight
        )
    if released.ndim != 2 or tuple(released.shape) != tuple(weight.shape):
        return False
    source = EngramRowSource(hf_state_dict, name)
    chunk_rows = _engram_chunk_rows(weight.size(1))
    buffer = torch.empty(chunk_rows, weight.size(1), dtype=torch.bfloat16)
    for start in range(0, weight.size(0), chunk_rows):
        rows = buffer[: min(chunk_rows, weight.size(0) - start)]
        source.copy_rows_into(rows, start)
        if not torch.equal(rows.to(weight.dtype), weight[start : start + rows.size(0)].cpu()):
            return False
    return True


class EngramRowSource:
    """Row-range reader of one released Engram table, dequantizing as it reads.

    A released table holds about 384M rows, so it is never loaded whole: a safetensors source
    is read through row slices of the file.

    Args:
        hf_state_dict: Released tensors by name. When it has a ``source`` with the local
            ``path`` of the checkpoint and its ``key_to_filename_map``, rows are sliced from
            the safetensors file; otherwise the tensor is indexed in memory.
        weight_name: Released name of the table.
    """

    def __init__(self, hf_state_dict: Mapping[str, Tensor], weight_name: str) -> None:
        self._state = hf_state_dict
        self._weight_name = weight_name
        scale_name = names.scale_name(weight_name)
        self._scale_name = scale_name if scale_name in hf_state_dict else None

    def copy_rows_into(self, target: Tensor, row_start: int) -> None:
        """Fill ``target`` with the table rows starting at ``row_start``.

        Rows are read and dequantized in bounded chunks, so neither the whole table nor the
        caller's whole row range is held twice.
        """
        rows, width = target.shape
        chunk_rows = _engram_chunk_rows(width)
        with ExitStack() as stack, torch.no_grad():
            read = self._slice_reader(stack)
            for start in range(0, rows, chunk_rows):
                stop = min(start + chunk_rows, rows)
                weight = read(self._weight_name, row_start + start, row_start + stop)
                if tuple(weight.shape) != (stop - start, width):
                    raise ValueError(
                        f"{self._weight_name}[{row_start + start}:{row_start + stop}] has shape "
                        f"{tuple(weight.shape)}, expected {(stop - start, width)}."
                    )
                if weight.dtype == torch.float8_e4m3fn:
                    if self._scale_name is None:
                        raise ValueError(f"FP8 table {self._weight_name} has no scale tensor.")
                    weight = quantization_utils.dequantize_fp8_e4m3fn_with_scale(
                        weight,
                        read(self._scale_name, row_start + start, row_start + stop),
                        name=self._weight_name,
                        dtype=target.dtype,
                    )
                target[start:stop].copy_(weight.to(device=target.device, dtype=target.dtype))

    def _slice_reader(self, stack: ExitStack) -> Callable[[str, int, int], Tensor]:
        source = getattr(self._state, "source", None)
        if not (hasattr(source, "path") and hasattr(source, "key_to_filename_map")):
            return lambda name, start, stop: self._state[name][start:stop]

        from safetensors import safe_open

        slices: dict[str, Any] = {}
        for name in filter(None, (self._weight_name, self._scale_name)):
            handle = stack.enter_context(
                safe_open(source.path / source.key_to_filename_map[name], framework="pt")
            )
            slices[name] = handle.get_slice(name)
        return lambda name, start, stop: slices[name][start:stop]
