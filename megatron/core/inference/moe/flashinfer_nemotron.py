# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Opt-in Nemotron local experts using FlashInfer's public fixed-bucket API."""

import torch

from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor


def require_flashinfer_nemotron():
    """Load the public native API without requiring unrelated CUTLASS cache wheels."""
    try:
        from flashinfer.fused_moe.nemotron_mxfp8 import (
            pack_nemotron_mxfp8_weights,
            prepare_nemotron_mxfp8_local_experts,
        )
    except ImportError as exc:
        raise RuntimeError("Native Nemotron experts require flashinfer-python>=0.7.7rc1") from exc
    return pack_nemotron_mxfp8_weights, prepare_nemotron_mxfp8_local_experts


def _raw_scales(weight: MXFP8Tensor) -> torch.Tensor:
    """Undo the canonical cuBLAS 128x4 scale swizzle without requantization."""
    experts, rows, cols = weight.data.shape
    scale_cols = cols // 32
    raw = weight.scale.contiguous().view(torch.uint8)
    if weight.scale.ndim == 3:
        if tuple(raw.shape) != (experts, rows, scale_cols):
            raise ValueError("Unexpected unswizzled Nemotron MXFP8 scale shape")
        return raw
    padded_rows = (rows + 127) // 128 * 128
    padded_cols = (scale_cols + 3) // 4 * 4
    if raw.numel() != experts * padded_rows * padded_cols:
        raise ValueError("Unexpected swizzled Nemotron MXFP8 scale size")
    return (
        raw.reshape(experts, padded_rows // 128, padded_cols // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(experts, padded_rows, padded_cols)[:, :rows, :scale_cols]
        .contiguous()
    )


def reject_nemotron_refit(*args, **kwargs):
    """The RC requires packed weights to remain immutable while plans live."""
    raise RuntimeError(
        "Native Nemotron supports fixed-weight inference only; rebuild the model to refit"
    )


def release_nemotron_canonical_weight(weight: MXFP8Tensor) -> None:
    """Retain refit metadata, release duplicate storage, and reject writes.

    As with routed-MXFP8 writeback placeholders, these tensors are metadata only
    after packing. Execution must read the packed owner, never these values.
    """
    weight.data = weight.data.new_empty(1).expand(weight.data.shape)
    weight.scale = weight.scale.new_empty(1).expand(weight.scale.shape)
    weight.writeback = reject_nemotron_refit


class FlashInferNemotronExperts:
    """Own packed weights and a plan per gathered bucket and execution stream.

    Prepare each bucket during warmup. Retain this owner until its CUDA graphs
    are destroyed. Calls on a given stream must be serialized, including graph
    replay. Plans are deliberately layer-owned: no private FlashInfer fields or
    process-global workspace rebinding is used.
    """

    def __init__(self, fc1: MXFP8Tensor, fc2: MXFP8Tensor, local_expert_offset: int):
        pack_nemotron_mxfp8_weights, prepare_nemotron_mxfp8_local_experts = (
            require_flashinfer_nemotron()
        )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare Nemotron weights before CUDA graph capture")
        if torch.cuda.get_device_capability(fc1.data.device) != (10, 3):
            raise ValueError("Native Nemotron experts require GB300 / SM103")
        if fc1.backend != "triton" or fc2.backend != "triton":
            raise ValueError("Nemotron experts require canonical Triton/cuBLAS MXFP8 weights")
        self._prepare = prepare_nemotron_mxfp8_local_experts
        self.weights = pack_nemotron_mxfp8_weights(
            fc1.data, _raw_scales(fc1), fc2.data, _raw_scales(fc2)
        )
        self.local_expert_offset = local_expert_offset
        self._plans: dict = {}

    def run(self, hidden_states, expert_ids, routing_weights, *, out):
        """Write FP32 local contributions into the caller's NVLS reduce buffer."""
        if out is None or out.dtype != torch.float32 or out.shape != hidden_states.shape:
            raise ValueError("Nemotron experts require an FP32 NVLS output matching hidden states")
        stream = torch.cuda.current_stream(hidden_states.device)
        key = (hidden_states.shape[0], stream.cuda_stream)
        plan = self._plans.get(key)
        if plan is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up this Nemotron bucket and stream before graph capture")
            plan = self._prepare(
                self.weights,
                max_tokens=hidden_states.shape[0],
                local_expert_offset=self.local_expert_offset,
            )
            self._plans[key] = plan
        plan.run(
            hidden_states.contiguous(),
            expert_ids.to(torch.int64).contiguous(),
            routing_weights.float().masked_fill(expert_ids < 0, 0).contiguous(),
            out=out,
        )
        return out
