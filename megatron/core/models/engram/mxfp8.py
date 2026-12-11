# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Rowwise Transformer Engine MXFP8 primary weights and Engram's lookup wire format."""

import torch
from torch import Tensor, nn

from megatron.core.fp8_utils import copy_tensor_to_quantized_param


def make_weight(source: nn.Parameter) -> nn.Parameter:
    """Quantize a CUDA row shard with linear E8M0 scales for random row access."""
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
    from transformer_engine_torch import DType

    quantizer = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=False)
    quantizer.optimize_for_gemm = False
    quantized = quantizer.make_empty(source.shape, dtype=source.dtype, device=source.device)
    with torch.no_grad():
        copy_tensor_to_quantized_param(quantized, source.detach())
    return nn.Parameter(quantized, requires_grad=source.requires_grad)


def rowwise_storage(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Return E4M3 data and the linear E8M0 scale plane, including its TE row pitch."""
    storage = weight if hasattr(weight, "_rowwise_data") else weight.data
    values = getattr(storage, "_rowwise_data", None)
    scales = getattr(storage, "_rowwise_scale_inv", None)
    if (
        getattr(storage, "_with_gemm_swizzled_scales", False)
        or values is None
        or scales is None
        or values.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or values.shape != weight.shape
        or scales.ndim != 2
        or scales.shape[0] < values.shape[0]
        or scales.shape[1] < values.shape[1] // 32
        or values.stride(1) != 1
        or scales.stride(1) != 1
    ):
        raise ValueError("Engram MXFP8 lookup requires rowwise E4M3 data and linear E8M0 scales.")
    return values, scales[:, : values.shape[1] // 32]


def gather_rows(weight: Tensor, row_ids: Tensor, logical_rows: int) -> Tensor:
    """Pack each requested row as D E4M3 bytes followed by D/32 E8M0 bytes."""
    values, scales = rowwise_storage(weight)
    return torch.cat(
        (
            values[:logical_rows].index_select(0, row_ids),
            scales[:logical_rows].index_select(0, row_ids),
        ),
        dim=-1,
    )


def decode_rows(values: Tensor, scales: Tensor, dtype: torch.dtype) -> Tensor:
    """Expand only the requested E4M3 rows using one E8M0 scale per 32 columns."""
    blocks = values.view(torch.float8_e4m3fn).reshape(*values.shape[:-1], scales.shape[-1], 32)
    scales = scales.view(torch.float8_e8m0fnu).float()
    return (blocks.float() * scales.unsqueeze(-1)).reshape(values.shape).to(dtype)
