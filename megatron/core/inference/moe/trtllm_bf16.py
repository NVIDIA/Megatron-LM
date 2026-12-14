# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""FlashInfer TRT-LLM routed MoE for inference, with BF16 or MXFP8 expert weights.

Adapted from nvcsathe/Megatron-LM@trtllm-fused-moe: packed (expert id << 16 | bf16 prob)
routing and a padding-aware finalize into the NVLS combine buffer. Here the finalize loops only
over the valid token prefix and also writes a BF16 combine buffer.

BF16 and MXFP8 experts share everything but the weight layout and the GEMM kernel: BF16 runs
trtllm_bf16_routed_moe on BlockMajorK weights; MXFP8 quantizes the gathered rows (the dispatch
moves BF16) and runs trtllm_fp8_block_scale_routed_moe on Major-K weights with UE8M0 block
scales. Both skip the kernel's finalize and use trtllm_finalize.

The kernel's cost scales with the rows it is handed even when they route to no expert, so
callers pass only a host-known bound on the gathered rows (see the NVLS dispatcher's
_host_valid_tokens_estimate), not the worst-case dispatch buffer.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import torch
import torch.nn.functional as F

from megatron.core.utils import null_decorator

try:
    from flashinfer.fused_moe import WeightLayout, trtllm_bf16_routed_moe
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        convert_to_block_layout,
        get_w2_permute_indices_with_cache,
    )

    HAVE_FLASHINFER_TRTLLM_BF16 = True
    _IMPORT_ERROR: ImportError | None = None
except ImportError as exc:
    HAVE_FLASHINFER_TRTLLM_BF16 = False
    _IMPORT_ERROR = exc

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

if not HAVE_TRITON:
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()

from megatron.core.inference.moe.flashinfer_mxfp8 import (
    FlashInferRoutedMXFP8Weight,
    prepare_routed_mxfp8_weights,
    quantize_routed_mxfp8_input,
    require_flashinfer_routed_mxfp8,
)
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

_TILE = 128


def require_flashinfer_trtllm_bf16() -> None:
    """Raise when FlashInfer's TRT-LLM BF16 routed MoE is unavailable."""
    if not HAVE_FLASHINFER_TRTLLM_BF16:
        raise RuntimeError(
            "inference_grouped_gemm_backend='trtllm_bf16_routed' requires a FlashInfer with "
            "flashinfer.fused_moe.trtllm_bf16_routed_moe and the BlockMajorK weight helpers."
        ) from _IMPORT_ERROR


def _pad_expert_weights(fc1, fc2, gated):
    """Zero-pad one expert's intermediate dimension to a multiple of 128."""
    intermediate_size = fc2.shape[1]
    padded = (intermediate_size + _TILE - 1) // _TILE * _TILE
    padding = padded - intermediate_size
    if padding == 0:
        return fc1, fc2, padded
    if gated:
        hidden_size = fc1.shape[1]
        fc1 = F.pad(fc1.reshape(2, intermediate_size, hidden_size), (0, 0, 0, padding))
        fc1 = fc1.reshape(2 * padded, hidden_size)
    else:
        fc1 = F.pad(fc1, (0, 0, 0, padding))
    return fc1, F.pad(fc2, (0, padding)), padded


def _convert_expert(w1, w2, gated, cache):
    """BlockMajorK uint8 copies of one expert's (already padded) fc1 / fc2."""
    w1 = w1.contiguous().view(torch.uint8)
    w2 = w2.contiguous().view(torch.uint8)
    idx1 = _maybe_get_cached_w3_w1_permute_indices(cache, w1, _TILE, is_gated_act_gemm=gated)
    idx2 = get_w2_permute_indices_with_cache(cache, w2, _TILE)
    return (
        convert_to_block_layout(w1[idx1].contiguous(), _TILE),
        convert_to_block_layout(w2[idx2].contiguous(), _TILE),
    )


@torch.no_grad()
def build_trtllm_weights(fc1, fc2, gated: bool):
    """Convert a layer's [E, fc1_out, H] / [E, H, I] expert weights to the TRT-LLM layout.

    BF16 tensors become BlockMajorK; stacked MXFP8Tensors (Triton/cuBLAS layout) are repacked to
    Major-K with interleaved block scales, without requantizing. Returns (fc1, fc2, the
    intermediate size padded to a multiple of 128).
    """
    mxfp8 = isinstance(fc1, MXFP8Tensor)
    # trtllm_finalize reads GEMM2 rows as hidden wide; the kernels pad hidden to 128.
    hidden_size = (fc1.data if mxfp8 else fc1).shape[-1]
    assert hidden_size % _TILE == 0, f"hidden size {hidden_size} must be a multiple of 128"
    if mxfp8:
        require_flashinfer_routed_mxfp8()
        assert not gated, "TRT-LLM routed MXFP8 supports non-gated experts only"
        w1, w2 = prepare_routed_mxfp8_weights(fc1), prepare_routed_mxfp8_weights(fc2)
        return w1, w2, w1.padded_rows
    return _build_bf16_weights(fc1, fc2, gated)


class Bf16RolloutWeights:
    """One allocation per linear, shared by the refit and BlockMajorK views."""

    @torch.no_grad()
    def __init__(self, fc1, fc2, gated):
        require_flashinfer_trtllm_bf16()
        hidden, intermediate = fc2[0].shape
        self.padded = (intermediate + _TILE - 1) // _TILE * _TILE
        self.gated = gated
        self.packed = False
        self.fc1, self.fc2 = fc1, fc2
        for weight in fc1:
            if weight.dtype != torch.bfloat16 or weight.shape != (
                intermediate * (1 + gated),
                hidden,
            ):
                raise ValueError("Unexpected BF16 FC1 expert shape or dtype")
        for weight in fc2:
            if weight.dtype != torch.bfloat16 or weight.shape != (hidden, intermediate):
                raise ValueError("Unexpected BF16 FC2 expert shape or dtype")
        if hidden % _TILE or len(fc1) != len(fc2):
            raise ValueError("Invalid dimensions for BlockMajorK expert weights")

        def allocate(weights, rows, cols):
            # FlashInfer tiles 128 bytes along K, or 64 BF16 elements.
            slot_width = _TILE // 2
            slots = weights[0].new_empty((len(weights), cols // slot_width, rows, slot_width))
            for param, slot in zip(weights, slots):
                canonical = slot.view(-1)[: param.numel()].view_as(param)
                canonical.copy_(param)
                param.data = canonical
            return slots

        self.w1 = allocate(fc1, self.padded * (1 + gated), hidden)
        self.w2 = allocate(fc2, hidden, self.padded)

    @torch.no_grad()
    def set_packed(self, packed):
        """Switch layout while the engine is idle. Both views keep their addresses."""
        if self.packed is None:
            raise RuntimeError("A BF16 layout conversion failed; reload the rollout model")
        if self.packed == packed:
            return
        self.packed = None
        self._convert_linear(self.fc1, self.w1, first=True, pack=packed)
        self._convert_linear(self.fc2, self.w2, first=False, pack=packed)
        self.packed = packed

    def _convert_linear(self, params, slots, *, first, pack):
        # One padded expert matrix of scratch across all experts in this linear.
        _, blocks, rows, width = slots.shape
        scratch = slots.new_zeros((rows, blocks * width))
        byte_view = scratch.view(torch.uint8)
        indices = (
            _maybe_get_cached_w3_w1_permute_indices(
                {}, byte_view, _TILE, is_gated_act_gemm=self.gated
            )
            if first
            else get_w2_permute_indices_with_cache({}, byte_view, _TILE)
        )
        groups = 2 if first and self.gated else 1
        param_rows, param_cols = params[0].shape
        logical = scratch.view(groups, rows // groups, -1)[:, : param_rows // groups, :param_cols]
        tiles = scratch.view(rows, blocks, width)
        for param, slot in zip(params, slots):
            canonical = param.view(groups, param_rows // groups, param_cols)
            # Transposing the slot expresses BlockMajorK as [row, K block, element].
            shuffled = slot.transpose(0, 1)
            if pack:
                logical.copy_(canonical)
                torch.index_select(tiles, 0, indices, out=shuffled)
            else:
                tiles.index_copy_(0, indices, shuffled)
                canonical.copy_(logical)


def _build_bf16_weights(fc1: torch.Tensor, fc2: torch.Tensor, gated: bool):
    """BlockMajorK copies of BF16 expert weights, converted expert by expert into a preallocated
    output, so the peak is one extra copy of the layer's experts (not two, as with stacking)."""
    require_flashinfer_trtllm_bf16()
    assert fc1.dtype == torch.bfloat16 and fc2.dtype == torch.bfloat16
    cache: dict = {}
    out1 = out2 = None
    intermediate_size = None
    for expert in range(fc1.shape[0]):
        w1, w2, intermediate_size = _pad_expert_weights(fc1[expert], fc2[expert], gated)
        b1, b2 = _convert_expert(w1, w2, gated, cache)
        if out1 is None:
            out1 = torch.empty((fc1.shape[0], *b1.shape), dtype=torch.uint8, device=fc1.device)
            out2 = torch.empty((fc2.shape[0], *b2.shape), dtype=torch.uint8, device=fc2.device)
        out1[expert].copy_(b1)
        out2[expert].copy_(b2)
    return out1.view(torch.bfloat16), out2.view(torch.bfloat16), intermediate_size


@triton.jit
def _finalize_kernel(
    gemm2_ptr,
    weights_ptr,
    inverse_map_ptr,
    output_ptr,
    valid_tokens_ptr,
    hidden_size,
    gemm2_rows,
    TOP_K: tl.constexpr,
    BLOCK_TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_TOKEN_BLOCKS: tl.constexpr,
    NUM_H_BLOCKS: tl.constexpr,
):
    """Sum each valid token's local expert outputs, weighted by its routing probs."""
    token_pid = tl.program_id(0)
    hidden_pid = tl.program_id(1)
    # The grid is fixed for CUDA graph replay; the device scalar bounds the live prefix.
    valid_tokens = tl.load(valid_tokens_ptr).to(tl.int32)
    top_k_offsets = tl.arange(0, BLOCK_TOP_K)
    top_k_mask = top_k_offsets < TOP_K

    for token in tl.range(token_pid, valid_tokens, NUM_TOKEN_BLOCKS):
        mapped_rows = tl.load(
            inverse_map_ptr + token * TOP_K + top_k_offsets, mask=top_k_mask, other=-1
        ).to(tl.int32)
        local_mask = top_k_mask & (mapped_rows >= 0) & (mapped_rows < gemm2_rows)
        has_local_expert = tl.sum(local_mask.to(tl.int32), axis=0) > 0
        for hidden_offset in tl.range(hidden_pid * BLOCK_H, hidden_size, NUM_H_BLOCKS * BLOCK_H):
            offsets = hidden_offset + tl.arange(0, BLOCK_H)
            offsets_mask = offsets < hidden_size
            accumulator = tl.zeros([BLOCK_H], dtype=tl.float32)
            # A token with no local expert still gets an explicit zero: the combine buffer
            # persists across steps.
            if has_local_expert:
                for top_k_idx in range(TOP_K):
                    mapped_row = tl.load(inverse_map_ptr + token * TOP_K + top_k_idx).to(tl.int32)
                    is_local = (mapped_row >= 0) & (mapped_row < gemm2_rows)
                    safe_row = tl.maximum(mapped_row, 0).to(tl.int64)
                    weight = tl.load(
                        weights_ptr + token * TOP_K + top_k_idx, mask=is_local, other=0.0
                    ).to(tl.float32)
                    value = tl.load(
                        gemm2_ptr + safe_row * hidden_size + offsets,
                        mask=is_local & offsets_mask,
                        other=0.0,
                    ).to(tl.float32)
                    accumulator += value * weight
            tl.store(
                output_ptr + token * hidden_size + offsets,
                accumulator.to(output_ptr.dtype.element_ty),
                mask=offsets_mask,
            )


def trtllm_finalize(
    gemm2_output: torch.Tensor,
    expert_weights: torch.Tensor,
    inverse_map: torch.Tensor,
    output: torch.Tensor,
    valid_tokens: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Finalize a TRT-LLM routed MoE kernel's do_finalize=False outputs into an FP32 or BF16 buffer.

    Args:
        gemm2_output: expert-grouped, tile-padded GEMM2 output [permuted rows, hidden].
        expert_weights: routing weights, rows * top_k elements.
        inverse_map: [token, top_k] -> GEMM2 row; negative for non-local or padding pairs.
        output: [rows, hidden] destination, normally the NVLS combine (RSV) buffer.
        valid_tokens: device int32[1], the live token prefix; rows past it are not written.
        top_k: routed experts per token.
    """
    assert HAVE_TRITON, "Triton is required for the TRT-LLM MoE finalize."
    assert gemm2_output.is_contiguous() and output.is_contiguous()
    assert output.dtype in (torch.float32, torch.bfloat16)
    assert valid_tokens.dtype == torch.int32 and valid_tokens.numel() == 1
    rows, hidden_size = output.shape
    assert gemm2_output.shape[1] == hidden_size
    assert expert_weights.numel() >= rows * top_k and inverse_map.numel() >= rows * top_k
    if rows == 0:
        return output
    block_h = 256
    num_token_blocks = min(rows, 128)
    num_h_blocks = min(triton.cdiv(hidden_size, block_h), 8)
    _finalize_kernel[(num_token_blocks, num_h_blocks)](
        gemm2_output,
        expert_weights,
        inverse_map,
        output,
        valid_tokens,
        hidden_size,
        gemm2_output.shape[0],
        TOP_K=top_k,
        BLOCK_TOP_K=triton.next_power_of_2(top_k),
        BLOCK_H=block_h,
        NUM_TOKEN_BLOCKS=num_token_blocks,
        NUM_H_BLOCKS=num_h_blocks,
        num_warps=4,
    )
    return output


@triton.jit
def _pack_routing_kernel(
    ids_ptr,
    probs_ptr,
    out_ptr,
    real_count_ptr,
    numel,
    row_offset,
    TOP_K: tl.constexpr,
    HAS_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """out = (expert id << 16) | bf16 bits of prob, for one rank's local [rows, TOP_K] routing.

    Rows whose global index (local row + row_offset) is at or past the real token count are
    CUDA-graph padding: they are not loaded and are written as expert -1, probability 0.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    if HAS_COUNT:
        real_count = tl.load(real_count_ptr)
        mask_live = mask & (offs // TOP_K + row_offset < real_count)
    else:
        mask_live = mask
    ids = tl.load(ids_ptr + offs, mask=mask_live, other=-1).to(tl.int32)
    probs = tl.load(probs_ptr + offs, mask=mask_live, other=0.0).to(tl.bfloat16)
    prob_bits = probs.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    tl.store(out_ptr + offs, (ids << 16) | prob_bits, mask=mask)


def pack_routing(
    routing_map: torch.Tensor,
    probs: torch.Tensor,
    real_token_count: torch.Tensor | None = None,
    row_offset: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack [rows, top_k] expert ids and probs into TRT-LLM's int32 (id << 16 | bf16 prob).

    One kernel in place of the torch cast / shift / bitcast / mask / or chain. Runs on each
    rank's local routing before the EP dispatch, so only the packed int32 is gathered. With
    real_token_count (device int32[1], in the global pre-SP frame) and row_offset (this rank's
    SP offset), padding rows are written as expert -1 -- the job mask_routing_padding does for
    the unpacked routing map.
    """
    assert routing_map.shape == probs.shape and routing_map.is_contiguous() and probs.is_contiguous()
    rows, top_k = routing_map.shape
    if out is None:
        out = torch.empty((rows, top_k), dtype=torch.int32, device=routing_map.device)
    numel = rows * top_k
    if numel == 0:
        return out
    block = 1024
    _pack_routing_kernel[(triton.cdiv(numel, block),)](
        routing_map,
        probs,
        out,
        real_token_count if real_token_count is not None else out,
        numel,
        row_offset,
        TOP_K=top_k,
        HAS_COUNT=real_token_count is not None,
        BLOCK=block,
    )
    return out


def trtllm_routed_moe_forward(
    hidden_states: torch.Tensor,
    packed_routing: torch.Tensor,
    fc1_weight,
    fc2_weight,
    *,
    num_experts: int,
    local_expert_offset: int,
    intermediate_size: int,
    activation_type: int,
    rows: int,
    clamp_limit: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    valid_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run TRT-LLM routed MoE on the first `rows` rows of packed routing (pack_routing).

    fc1_weight / fc2_weight come from build_trtllm_weights: BF16 BlockMajorK tensors, or
    FlashInferRoutedMXFP8Weight for MXFP8 experts. hidden_states are BF16 either way; MXFP8
    quantizes the `rows` it runs on.

    Every row in [0, rows) must carry this step's routing or expert -1. With `out` (the NVLS
    combine buffer) the kernel skips its own finalize and trtllm_finalize writes the valid prefix
    of `out`, which is returned. Without `out`, returns the kernel's finalized [rows, hidden].
    """
    assert hidden_states.dtype == torch.bfloat16, "TRT-LLM routed MoE takes BF16 input"
    assert packed_routing.dtype == torch.int32, "routing must be packed (pack_routing)"
    assert 0 < rows <= hidden_states.shape[0], f"rows={rows}, buffer {hidden_states.shape[0]}"
    top_k = packed_routing.shape[1]
    kernel_args = dict(
        topk_ids=packed_routing[:rows],
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=local_expert_offset,
        routed_scaling_factor=None,
        # Packed precomputed routing: weights are used as-is, no softmax/renormalization.
        routing_method_type=0,
        use_shuffled_weight=True,
        do_finalize=out is None,
        tune_max_num_tokens=rows,
        activation_type=activation_type,
    )
    if isinstance(fc1_weight, FlashInferRoutedMXFP8Weight):
        from megatron.core.inference.moe.flashinfer_mxfp8 import (
            Fp8QuantizationType,
            trtllm_fp8_block_scale_routed_moe,
        )

        hidden, hidden_scale = quantize_routed_mxfp8_input(
            hidden_states[:rows], fc1_weight.padded_cols
        )
        result = trtllm_fp8_block_scale_routed_moe(
            routing_bias=None,
            hidden_states=hidden,
            hidden_states_scale=hidden_scale,
            gemm1_weights=fc1_weight.data,
            gemm1_weights_scale=fc1_weight.scale,
            gemm2_weights=fc2_weight.data,
            gemm2_weights_scale=fc2_weight.scale,
            local_num_experts=fc1_weight.data.shape[0],
            weight_layout=WeightLayout.MajorK.value,
            fp8_quantization_type=Fp8QuantizationType.MxFp8,
            **kernel_args,
        )
    else:
        require_flashinfer_trtllm_bf16()
        if clamp_limit is not None:
            kernel_args["gemm1_clamp_limit"] = clamp_limit
        result = trtllm_bf16_routed_moe(
            hidden_states=hidden_states[:rows],
            gemm1_weights=fc1_weight,
            gemm2_weights=fc2_weight,
            local_num_experts=fc1_weight.shape[0],
            weight_layout=WeightLayout.BlockMajorK,
            **kernel_args,
        )
    if out is None:
        return result[0] if isinstance(result, (list, tuple)) else result
    assert valid_tokens is not None, "valid_tokens is required when writing to `out`"
    trtllm_finalize(
        gemm2_output=result[0],
        expert_weights=result[1],
        inverse_map=result[2],
        output=out[:rows],
        valid_tokens=valid_tokens,
        top_k=top_k,
    )
    return out
