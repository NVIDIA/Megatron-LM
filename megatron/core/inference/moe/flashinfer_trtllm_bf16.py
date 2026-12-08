# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""FlashInfer TRT-LLM routed MoE support for MCore BF16 expert weights."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn.functional as F

# UNWIND(flashinfer num_active_tokens): once flashinfer-ai/flashinfer#6784 ships, import
# trtllm_bf16_routed_moe from flashinfer.fused_moe instead, in the try block below.
from megatron.core.inference.moe.flashinfer_active_tokens import (
    HAVE_TRTLLM_BF16_ROUTED_MOE,
    trtllm_bf16_routed_moe,
)
from megatron.core.inference.moe.flashinfer_mxfp8 import (
    _round_up,
    pack_routed_mxfp8_routing,
    select_routed_mxfp8_active_rows,
)

logger = logging.getLogger(__name__)
_LOGGED_TOKEN_POLICIES: set[tuple[str, int, int]] = set()

try:
    from flashinfer.fused_moe import WeightLayout
    from flashinfer.utils import get_shuffle_matrix_a_row_indices

    HAVE_FLASHINFER_TRTLLM_BF16 = HAVE_TRTLLM_BF16_ROUTED_MOE
    _FLASHINFER_TRTLLM_BF16_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:
    HAVE_FLASHINFER_TRTLLM_BF16 = False
    _FLASHINFER_TRTLLM_BF16_IMPORT_ERROR = exc

# TRT-LLM-gen BF16 MoE: 128-row epilogue tiles fix the row shuffle, and BlockMajorK splits K
# into 128-byte blocks of 64 bf16 elements.
_EPILOGUE_TILE_M = 128
_BLOCK_K_BYTES = 128
_BLOCK_K = _BLOCK_K_BYTES // torch.bfloat16.itemsize
_ALIGNMENT = 128
# (padded_rows, device) -> row shuffle index on that device.
_ROW_SHUFFLE_INDICES: dict[tuple[int, torch.device], torch.Tensor] = {}


def require_flashinfer_trtllm_bf16() -> None:
    """Raise an error when the TRT-LLM routed BF16 MoE APIs are unavailable."""
    if not HAVE_FLASHINFER_TRTLLM_BF16:
        raise RuntimeError(
            "FlashInfer TRT-LLM BF16 MoE requires flashinfer.fused_moe.trtllm_bf16_routed_moe and "
            "WeightLayout, and flashinfer.utils.get_shuffle_matrix_a_row_indices. Upgrade "
            "flashinfer-python or set inference_flashinfer_bf16_backend='cutlass'."
        ) from _FLASHINFER_TRTLLM_BF16_IMPORT_ERROR


@dataclass(frozen=True)
class FlashInferTrtllmBF16Weight:
    """An expert-weight stack in TRT-LLM shuffled BlockMajorK BF16 layout.

    `data` is [experts, padded_cols // 64, padded_rows, 64]: each expert's zero-padded,
    row-shuffled [padded_rows, padded_cols] matrix split into 128-byte K blocks.
    """

    data: torch.Tensor
    logical_rows: int
    logical_cols: int
    padded_rows: int
    padded_cols: int

    @torch.no_grad()
    def commit_expert(self, expert: int, value: torch.Tensor) -> None:
        """Derive the canonical [M, K] bf16 `value` into `data[expert]` in place."""
        if not 0 <= expert < self.data.shape[0]:
            raise IndexError(f"expert {expert} out of range for {self.data.shape[0]} experts")
        logical = (self.logical_rows, self.logical_cols)
        if tuple(value.shape) != logical or value.dtype != torch.bfloat16:
            raise ValueError(
                f"expected a bf16 {logical} expert weight, got {value.dtype} {tuple(value.shape)}"
            )
        _derive_into(
            self.data[expert : expert + 1], value[None], self.padded_rows, self.padded_cols
        )

    @torch.no_grad()
    def canonical_expert(self, expert: int) -> torch.Tensor:
        """Reconstruct the canonical [M, K] bf16 weight of `expert`: a fresh, contiguous tensor."""
        # Blocks row-major, rows unshuffled, K blocks merged, padding stripped.
        rows = self.data[expert].permute(1, 0, 2)
        inverse = torch.argsort(_row_shuffle_indices(self.padded_rows, self.data.device))
        padded = rows.index_select(0, inverse).reshape(self.padded_rows, self.padded_cols)
        canonical = padded[: self.logical_rows, : self.logical_cols]
        return canonical.clone(memory_format=torch.contiguous_format)

    def canonical_view(self, expert: int) -> torch.Tensor:
        """The leading M * K elements of `data[expert]` as an [M, K] view."""
        elements = self.logical_rows * self.logical_cols
        return self.data[expert].view(-1)[:elements].view(self.logical_rows, self.logical_cols)


def _data_shape(experts: int, padded_rows: int, padded_cols: int) -> tuple[int, int, int, int]:
    """BlockMajorK shape [experts, K / block_k, M, block_k] of a padded [experts, M, K] stack."""
    return (experts, padded_cols // _BLOCK_K, padded_rows, _BLOCK_K)


def _row_shuffle_indices(padded_rows: int, device: torch.device) -> torch.Tensor:
    """`indices[new_row] = old_row` of the kernel's 128-row epilogue-tile shuffle, on `device`.

    The shuffle depends on the row count alone, so one index serves every expert of a stack;
    FlashInfer's shuffle_matrix_a applies this same index to each matrix.
    """
    key = (padded_rows, device)
    indices = _ROW_SHUFFLE_INDICES.get(key)
    if indices is None:
        template = torch.empty(padded_rows, 1, dtype=torch.uint8)
        indices = get_shuffle_matrix_a_row_indices(template, _EPILOGUE_TILE_M).to(device)
        _ROW_SHUFFLE_INDICES[key] = indices
    return indices


def _derive_into(
    data: torch.Tensor, weight: torch.Tensor, padded_rows: int, padded_cols: int
) -> None:
    """Pad, row-shuffle and K-block the [E, M, K] bf16 `weight` into `data` in place."""
    experts, logical_rows, logical_cols = weight.shape
    if (padded_rows, padded_cols) == (logical_rows, logical_cols):
        padded = weight
    else:
        padded = F.pad(weight, (0, padded_cols - logical_cols, 0, padded_rows - logical_rows))
    shuffled = padded.index_select(1, _row_shuffle_indices(padded_rows, weight.device))
    # [E, M_pad, K_pad] -> [E, M_pad, K_pad // 64, 64] -> [E, K_pad // 64, M_pad, 64].
    data.copy_(
        shuffled.view(experts, padded_rows, padded_cols // _BLOCK_K, _BLOCK_K).permute(0, 2, 1, 3)
    )


@torch.no_grad()
def prepare_trtllm_bf16_weights(weight: torch.Tensor) -> FlashInferTrtllmBF16Weight:
    """Derive the kernel's shuffled BlockMajorK copy of a stacked [experts, M, K] bf16 weight.

    Zero-pad M and K to multiples of 128 (padded M rows read as zero and padded K columns
    multiply zero inputs), shuffle the rows for the 128-row epilogue tile, and split K into
    128-byte blocks: the uint8 view [M_pad, 2 * K_pad] of each expert becomes
    [2 * K_pad // 128, M_pad, 128] uint8, i.e. [K_pad // 64, M_pad, 64] bf16. The stack is
    padded, shuffled and blocked as a whole: three kernels, two when M and K are already
    128-aligned.
    """
    require_flashinfer_trtllm_bf16()
    if weight.ndim != 3:
        raise ValueError(f"expected [experts, M, K] bf16 expert weights, got {tuple(weight.shape)}")
    if weight.dtype != torch.bfloat16:
        raise TypeError(
            f"FlashInfer TRT-LLM BF16 MoE expects bf16 expert weights, got {weight.dtype}"
        )
    experts, logical_rows, logical_cols = weight.shape
    padded_rows = _round_up(logical_rows, _ALIGNMENT)
    padded_cols = _round_up(logical_cols, _ALIGNMENT)
    data = torch.empty(
        _data_shape(experts, padded_rows, padded_cols), dtype=torch.bfloat16, device=weight.device
    )
    _derive_into(data, weight, padded_rows, padded_cols)
    return FlashInferTrtllmBF16Weight(
        data=data,
        logical_rows=logical_rows,
        logical_cols=logical_cols,
        padded_rows=padded_rows,
        padded_cols=padded_cols,
    )


def flashinfer_trtllm_bf16_moe(
    hidden_states: torch.Tensor,
    routing_map: torch.Tensor,
    probabilities: torch.Tensor,
    fc1_weight: FlashInferTrtllmBF16Weight,
    fc2_weight: FlashInferTrtllmBF16Weight,
    *,
    num_experts: int,
    local_expert_offset: int,
    activation_type: int,
    out: torch.Tensor | None = None,
    token_capacity: int | None = None,
    use_bounded_rows: bool = False,
    valid_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the FlashInfer TRT-LLM routed BF16 MoE kernel on a fixed-size token buffer.

    As for routed MXFP8, the host bound (token_capacity, when the controller marks the current
    graph safe) fixes the buffer prefix the kernel launches on, and the device count
    (valid_tokens) bounds the rows it routes and finalizes within it.

    Args:
        hidden_states: [rows, hidden_size] bf16 gathered tokens; only [0, valid_tokens) are live.
        routing_map: [rows, top_k] expert ids; -1 marks an unrouted slot.
        probabilities: [rows, top_k] fp32 routing weights.
        fc1_weight, fc2_weight: prepared TRT-LLM BlockMajorK expert weights.
        num_experts: global expert count.
        local_expert_offset: first global expert id owned by this rank.
        activation_type: FlashInfer ActivationType value.
        out: optional contiguous fp32 [rows, hidden_size] buffer, e.g. the reduce-scatter
            symmetric buffer; allocated when None.
        token_capacity: host bound on the rows launched on a bounded decode graph; None -> all.
        use_bounded_rows: whether the controller marked the current graph safe for the bound.
        valid_tokens: scalar int32 CUDA tensor with the live row count; None -> every row is live.

    Returns:
        `out`. Rows at or beyond valid_tokens are left untouched.
    """
    require_flashinfer_trtllm_bf16()
    if hidden_states.dtype != torch.bfloat16:
        raise TypeError(
            f"FlashInfer TRT-LLM BF16 MoE expects BF16 activations, got {hidden_states.dtype}."
        )
    if hidden_states.shape[-1] != fc1_weight.logical_cols:
        raise ValueError(
            f"hidden size {hidden_states.shape[-1]} does not match FC1 K "
            f"{fc1_weight.logical_cols}"
        )
    if (
        fc1_weight.padded_cols != fc1_weight.logical_cols
        or fc2_weight.padded_rows != fc2_weight.logical_rows
    ):
        raise ValueError(
            "FlashInfer TRT-LLM BF16 MoE needs a hidden size that is a multiple of 128; "
            f"got {fc1_weight.logical_cols}"
        )
    if fc2_weight.logical_rows != fc1_weight.logical_cols:
        raise ValueError("FC2 output size must match the model hidden size")
    if fc2_weight.logical_cols != fc1_weight.logical_rows:
        raise ValueError("FC2 K size must match the FC1 output size")
    if probabilities.dtype != torch.float32:
        raise TypeError(
            f"FlashInfer routed MoE requires FP32 probabilities; got {probabilities.dtype}"
        )

    full_rows, hidden_size = hidden_states.shape[0], fc2_weight.logical_rows
    active_rows, policy = select_routed_mxfp8_active_rows(
        full_rows, token_capacity=token_capacity, use_bounded_rows=use_bounded_rows
    )
    if token_capacity is not None:
        policy_key = (policy, token_capacity, full_rows)
        if policy_key not in _LOGGED_TOKEN_POLICIES:
            _LOGGED_TOKEN_POLICIES.add(policy_key)
            logger.info(
                "FlashInfer TRT-LLM BF16 token policy: %s active_rows=%d full_rows=%d "
                "configured_capacity=%d",
                policy,
                active_rows,
                full_rows,
                token_capacity,
            )
    if valid_tokens is None:
        valid_tokens = torch.full((1,), active_rows, dtype=torch.int32, device=hidden_states.device)
    if out is None:
        out = torch.empty(full_rows, hidden_size, dtype=torch.float32, device=hidden_states.device)
    elif (
        out.shape != (full_rows, hidden_size)
        or out.dtype != torch.float32
        or not out.is_contiguous()
    ):
        raise ValueError(
            f"out must be a contiguous fp32 [{full_rows}, {hidden_size}] buffer; got {out.dtype} "
            f"{tuple(out.shape)}"
        )

    # The host bound sets the problem size the kernel is launched with (its grids follow it);
    # the device count bounds the rows it touches within it.
    selected_hidden_states = hidden_states[:active_rows]
    selected_routing_map = routing_map[:active_rows]
    selected_probabilities = probabilities[:active_rows]
    packed_routing = pack_routed_mxfp8_routing(
        selected_routing_map, selected_probabilities, valid_tokens
    )
    trtllm_bf16_routed_moe(
        topk_ids=packed_routing,
        hidden_states=selected_hidden_states,
        gemm1_weights=fc1_weight.data,
        gemm2_weights=fc2_weight.data,
        num_experts=num_experts,
        top_k=packed_routing.shape[1],
        n_group=None,
        topk_group=None,
        intermediate_size=fc1_weight.padded_rows,
        local_expert_offset=local_expert_offset,
        local_num_experts=fc1_weight.data.shape[0],
        routed_scaling_factor=None,
        # Packed precomputed routing consumes these weights as-is; no routing
        # softmax or top-k renormalization is applied.
        routing_method_type=0,
        use_shuffled_weight=True,
        weight_layout=WeightLayout.BlockMajorK.value,
        do_finalize=True,
        output=out if active_rows == full_rows else out[:active_rows],
        num_active_tokens=valid_tokens,
        tune_max_num_tokens=max(active_rows, 128),
        activation_type=activation_type,
    )
    return out
