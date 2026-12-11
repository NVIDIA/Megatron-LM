# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""FlashInfer Nemotron MXFP8 local experts."""

import warnings

import torch

from megatron.core.activations import squared_relu
from megatron.core.inference.moe import InferenceGroupedGemmBackend
from megatron.core.inference.moe.flashinfer_mxfp8 import select_routed_mxfp8_active_rows
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor


def supports_flashinfer_nemotron(config):
    """Select the FlashInfer Nemotron kernel only when it can serve and refit this configuration."""
    if not (
        config.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.FLASHINFER
        and getattr(config, "inference_flashinfer_backend", "auto") == "auto"
        and config.fp8
        and config.fp8_recipe == "mxfp8"
        and config.fp8_param
        and config.bf16
        and config.expert_tensor_parallel_size == 1
        and config.expert_model_parallel_size == 4
        and config.inference_moe_token_dispatcher_type == 'nvls'
        and config.num_moe_experts == 512
        and config.moe_router_topk == 10
        and config.activation_func == squared_relu
        and config.activation_func_tanh_clamp_scale == 16.0
        and not config.gated_linear_unit
        and not config.add_bias_linear
        and not config.batch_invariant_mode
        and (
            config.moe_latent_size or config.hidden_size,
            config.moe_ffn_hidden_size or config.ffn_hidden_size,
        )
        in ((768, 4096), (1536, 7168))
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 3)
    ):
        return False
    try:
        from flashinfer.fused_moe import nemotron_mxfp8
    except ImportError:
        nemotron_mxfp8 = None
    if not callable(getattr(nemotron_mxfp8, "refit_nemotron_mxfp8_weights", None)):
        warnings.warn(
            "This FlashInfer installation lacks Nemotron MXFP8 refit support. "
            "Nemotron MXFP8 refit requires FlashInfer 0.7.7 or later. "
            "Using the existing FlashInfer backend.",
            stacklevel=2,
        )
        return False
    return True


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


class FlashInferNemotronExperts:
    """Own packed weights and a plan per gathered bucket and execution stream.

    Refit retains the canonical weights alongside the packed execution buffers.
    Prepare each bucket during warmup. Retain this owner until its CUDA graphs
    are destroyed. Calls on a given stream must be serialized, including graph
    replay. Plans are deliberately layer-owned: no private FlashInfer fields or
    process-global workspace rebinding is used.
    """

    def __init__(self, fc1: MXFP8Tensor, fc2: MXFP8Tensor, local_expert_offset: int):
        from flashinfer.fused_moe.nemotron_mxfp8 import (
            pack_nemotron_mxfp8_weights,
            prepare_nemotron_mxfp8_local_experts,
        )

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare Nemotron weights before CUDA graph capture")
        if torch.cuda.get_device_capability(fc1.data.device) != (10, 3):
            raise ValueError("FlashInfer Nemotron experts require GB300 / SM103")
        if fc1.backend != "triton" or fc2.backend != "triton":
            raise ValueError("Nemotron experts require canonical Triton/cuBLAS MXFP8 weights")
        self._canonical = (fc1, fc2)
        self._prepare = prepare_nemotron_mxfp8_local_experts
        self.weights = pack_nemotron_mxfp8_weights(
            fc1.data, _raw_scales(fc1), fc2.data, _raw_scales(fc2)
        )
        self.local_expert_offset = local_expert_offset
        self._plans: dict = {}

    def refit(self):
        """Refresh the buffers referenced by every captured plan for this layer."""
        from flashinfer.fused_moe.nemotron_mxfp8 import refit_nemotron_mxfp8_weights

        fc1, fc2 = self._canonical
        refit_nemotron_mxfp8_weights(
            self.weights, fc1.data, _raw_scales(fc1), fc2.data, _raw_scales(fc2)
        )

    def run(
        self,
        hidden_states,
        expert_ids,
        routing_weights,
        *,
        out,
        token_capacity=None,
        use_bounded_rows=False,
    ):
        """Write FP32 local contributions into the caller's NVLS reduce buffer."""
        if out is None or out.dtype != torch.float32 or out.shape != hidden_states.shape:
            raise ValueError("Nemotron experts require an FP32 NVLS output matching hidden states")
        stream = torch.cuda.current_stream(hidden_states.device)
        rows, _ = select_routed_mxfp8_active_rows(
            hidden_states.shape[0], token_capacity=token_capacity, use_bounded_rows=use_bounded_rows
        )
        key = (rows, stream.cuda_stream)
        plan = self._plans.get(key)
        if plan is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up this Nemotron bucket and stream before graph capture")
            plan = self._prepare(
                self.weights, max_tokens=rows, local_expert_offset=self.local_expert_offset
            )
            self._plans[key] = plan
        expert_ids = expert_ids[:rows]
        plan.run(
            hidden_states[:rows].contiguous(),
            expert_ids.to(torch.int64).contiguous(),
            routing_weights[:rows].float().masked_fill(expert_ids < 0, 0).contiguous(),
            out=out[:rows],
        )
        return out
