# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""FlashInfer MoE support for MCore MXFP8 expert weights."""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from packaging.version import InvalidVersion, Version

try:
    from flashinfer import mxfp8_quantize
    from flashinfer.fused_moe import cutlass_fused_moe

    HAVE_FLASHINFER_CUTLASS_MXFP8 = True
    _FLASHINFER_CUTLASS_MXFP8_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:
    HAVE_FLASHINFER_CUTLASS_MXFP8 = False
    _FLASHINFER_CUTLASS_MXFP8_IMPORT_ERROR = exc

try:
    from flashinfer import mxfp8_quantize, shuffle_matrix_a
    from flashinfer.fused_moe import (
        Fp8QuantizationType,
        WeightLayout,
        trtllm_fp8_block_scale_routed_moe,
    )
    from flashinfer.utils import get_shuffle_matrix_sf_a_row_indices

    HAVE_FLASHINFER_ROUTED_MXFP8 = True
    _FLASHINFER_ROUTED_MXFP8_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:
    HAVE_FLASHINFER_ROUTED_MXFP8 = False
    _FLASHINFER_ROUTED_MXFP8_IMPORT_ERROR = exc

from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

logger = logging.getLogger(__name__)
_LOGGED_TOKEN_POLICIES: set[tuple[str, int, int]] = set()

# First FlashInfer release whose TRT-LLM routed MXFP8 MoE fuses ClampedRelu2
# (FlashInfer PR #7496, per-local-expert gemm1_clamp_limit).
ROUTED_CLAMPED_RELU2_MIN_FLASHINFER_VERSION = Version("0.7.7rc1")


class FlashInferMoEKernel(str, enum.Enum):
    """MXFP8 MoE kernel selection for inference_grouped_gemm_backend='flashinfer'.

    The string values match the ``inference_flashinfer_moe_kernel`` config field.
    """

    AUTO = "auto"
    CUTLASS = "cutlass"
    TRTLLM = "trtllm"


def flashinfer_routed_mxfp8_supports_clamped_relu2() -> bool:
    """Whether the installed FlashInfer TRT-LLM routed MXFP8 MoE fuses ClampedRelu2.

    Detected from the release version, or, for source builds that carry a local
    version, from the ClampedRelu2 validator the feature added.
    """
    if not HAVE_FLASHINFER_ROUTED_MXFP8:
        return False
    import flashinfer
    import flashinfer.fused_moe.core as fused_moe_core
    from flashinfer.fused_moe.core import ActivationType

    if not hasattr(ActivationType, "ClampedRelu2"):
        return False
    try:
        if Version(flashinfer.__version__) >= ROUTED_CLAMPED_RELU2_MIN_FLASHINFER_VERSION:
            return True
    except (InvalidVersion, TypeError):
        pass
    return hasattr(fused_moe_core, "_validate_clamped_relu2_params")


def resolve_flashinfer_mxfp8_kernel(
    moe_kernel: str | FlashInferMoEKernel, clamped: bool
) -> FlashInferMoEKernel:
    """Resolve the MXFP8 MoE kernel an expert layer runs: CUTLASS or TRT-LLM routed.

    ``auto`` selects TRT-LLM routed, except for tanh-clamped squared ReLU when the
    installed FlashInfer's routed kernel cannot fuse ClampedRelu2 (before 0.7.7rc1);
    those layers keep CUTLASS.
    """
    moe_kernel = FlashInferMoEKernel(moe_kernel)
    if moe_kernel != FlashInferMoEKernel.AUTO:
        return moe_kernel
    if clamped and not flashinfer_routed_mxfp8_supports_clamped_relu2():
        return FlashInferMoEKernel.CUTLASS
    return FlashInferMoEKernel.TRTLLM


def require_flashinfer_mxfp8_kernel(moe_kernel: str | FlashInferMoEKernel, clamped: bool) -> None:
    """Raise an error when the selected MXFP8 MoE kernel is unavailable."""
    if resolve_flashinfer_mxfp8_kernel(moe_kernel, clamped) == FlashInferMoEKernel.CUTLASS:
        require_flashinfer_cutlass_mxfp8()
        return
    require_flashinfer_routed_mxfp8()
    if clamped and not flashinfer_routed_mxfp8_supports_clamped_relu2():
        raise RuntimeError(
            "inference_flashinfer_moe_kernel='trtllm' runs tanh-clamped squared ReLU on "
            "FlashInfer's TRT-LLM routed MXFP8 MoE, which requires flashinfer-python >= "
            f"{ROUTED_CLAMPED_RELU2_MIN_FLASHINFER_VERSION} (ClampedRelu2 with "
            "gemm1_clamp_limit). Upgrade FlashInfer or use "
            "inference_flashinfer_moe_kernel='cutlass' or 'auto'."
        )


def require_flashinfer_cutlass_mxfp8() -> None:
    """Raise an error when the CUTLASS MXFP8 APIs are unavailable."""
    if not HAVE_FLASHINFER_CUTLASS_MXFP8:
        raise RuntimeError(
            "FlashInfer CUTLASS MXFP8 MoE requires mxfp8_quantize and "
            "cutlass_fused_moe. Upgrade flashinfer-python or select a different "
            "inference_grouped_gemm_backend."
        ) from _FLASHINFER_CUTLASS_MXFP8_IMPORT_ERROR


def require_flashinfer_routed_mxfp8() -> None:
    """Raise an error when routed MXFP8 APIs are unavailable."""
    if not HAVE_FLASHINFER_ROUTED_MXFP8:
        raise RuntimeError(
            "FlashInfer routed MXFP8 MoE requires FlashInfer >= 0.6.4 which provides "
            "mxfp8_quantize, shuffled Major-K weights, and "
            "trtllm_fp8_block_scale_routed_moe. Upgrade flashinfer-python or select a "
            "different inference_grouped_gemm_backend."
        ) from _FLASHINFER_ROUTED_MXFP8_IMPORT_ERROR


@dataclass(frozen=True)
class FlashInferRoutedMXFP8Weight:
    """An expert-weight stack in TRT-LLM Major-K MXFP8 layout."""

    data: torch.Tensor
    scale: torch.Tensor
    logical_rows: int
    logical_cols: int
    padded_rows: int
    padded_cols: int


@dataclass(frozen=True)
class FlashInferCutlassMXFP8Weight:
    """An expert-weight stack in CUTLASS row-major MXFP8 layout."""

    data: torch.Tensor
    scale: torch.Tensor
    input_scale: torch.Tensor
    logical_rows: int
    logical_cols: int


def _round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _pack_cutlass_mxfp8_scale(
    scale: torch.Tensor, experts: int, rows: int, cols: int
) -> torch.Tensor:
    """Repackage existing MXFP8 scales for FlashInfer's CUTLASS interface.

    Each scale occupies one byte and applies to 32 weights. CUTLASS expects four
    adjacent scale bytes per int32 entry, with shape [experts, rows, cols // 128].
    Only the tensor view changes: scale values and byte order are preserved.
    """
    if rows % 128 or cols % 128:
        raise ValueError(
            "FlashInfer CUTLASS MXFP8 requires weight rows and columns divisible "
            f"by 128; got shape=({rows}, {cols})"
        )
    scale_cols = cols // 32
    if scale.ndim != 2 or scale.shape[0] != experts:
        raise ValueError(
            "FlashInfer CUTLASS requires 1D swizzled scales per expert, stacked "
            "as [experts, bytes]; unswizzled scale matrices are not supported."
        )
    scale_u8 = scale.contiguous().view(torch.uint8)
    expected = experts * rows * scale_cols
    if scale_u8.numel() != expected:
        raise ValueError(
            "unexpected MXFP8 scale size for FlashInfer CUTLASS: "
            f"got {scale_u8.numel()}, expected {expected} for "
            f"weight shape=({experts}, {rows}, {cols})"
        )
    # The bytes already have the GPU-required SWIZZLE_32_4_4 ordering; keep it intact.
    # view(int32) groups bytes without changing them; to(int32) would convert values.
    return scale_u8.reshape(experts, rows, scale_cols).view(torch.int32).contiguous()


def prepare_cutlass_mxfp8_weights(
    weight: MXFP8Tensor, out: FlashInferCutlassMXFP8Weight | None = None
) -> FlashInferCutlassMXFP8Weight:
    """View a canonical expert stack as CUTLASS weights, sharing its storage.

    Callers must retain canonical per-expert views for in-place refits. Neither
    the data nor the scale bytes need a layout conversion for this backend.
    """
    require_flashinfer_cutlass_mxfp8()
    if weight.backend != "triton":
        raise ValueError(
            "FlashInfer CUTLASS MXFP8 weights must use MCore's canonical "
            f"Triton/cuBLAS layout; got backend={weight.backend!r}."
        )
    if weight.data.ndim != 3:
        raise ValueError(f"expected [experts, M, K] MXFP8 data, got {weight.data.shape}")
    if out is None and (not weight.data.is_contiguous() or not weight.scale.is_contiguous()):
        raise ValueError(
            "FlashInfer CUTLASS shared weights require contiguous data and scales; "
            "copying them would disconnect execution weights from in-place refits."
        )

    experts, rows, cols = weight.data.shape
    packed_scale = _pack_cutlass_mxfp8_scale(weight.scale, experts, rows, cols)
    expected_scale_shape = (experts, rows, cols // 128)

    if out is None:
        return FlashInferCutlassMXFP8Weight(
            data=weight.data,
            scale=packed_scale,
            input_scale=torch.ones(experts, dtype=torch.float32, device=weight.data.device),
            logical_rows=rows,
            logical_cols=cols,
        )

    if (out.logical_rows, out.logical_cols) != (rows, cols):
        raise ValueError(
            "existing FlashInfer CUTLASS MXFP8 metadata changed across refit: "
            f"got {(out.logical_rows, out.logical_cols)}, expected {(rows, cols)}"
        )
    if tuple(out.data.shape) != tuple(weight.data.shape):
        raise ValueError(
            "existing FlashInfer CUTLASS MXFP8 data shape changed across refit: "
            f"got {tuple(out.data.shape)}, expected {tuple(weight.data.shape)}"
        )
    if tuple(out.scale.shape) != expected_scale_shape:
        raise ValueError(
            "existing FlashInfer CUTLASS MXFP8 scale shape changed across refit: "
            f"got {tuple(out.scale.shape)}, expected {expected_scale_shape}"
        )
    out.data.copy_(weight.data)
    out.scale.copy_(packed_scale)
    out.input_scale.fill_(1.0)
    return out


def _unshuffle_cublas_scale(
    scale: torch.Tensor, logical_rows: int, logical_cols: int
) -> torch.Tensor:
    """Undo MCore's 128x4 cuBLAS scale swizzle into a logical scale matrix."""
    if logical_cols % 32:
        raise ValueError(f"MXFP8 K dimension must be divisible by 32; got {logical_cols}")
    padded_rows = _round_up(logical_rows, 128)
    logical_scale_cols = logical_cols // 32
    padded_scale_cols = _round_up(logical_scale_cols, 4)
    expected = padded_rows * padded_scale_cols
    scale_u8 = scale.contiguous().view(torch.uint8).reshape(-1)
    if scale_u8.numel() != expected:
        raise ValueError(
            "unexpected MXFP8 scale size: "
            f"got {scale_u8.numel()}, expected {expected} for "
            f"weight shape=({logical_rows}, {logical_cols})"
        )
    logical = (
        scale_u8.reshape(padded_rows // 128, padded_scale_cols // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(padded_rows, padded_scale_cols)
    )
    return logical[:logical_rows, :logical_scale_cols]


def _block_scale_interleave(scale: torch.Tensor) -> torch.Tensor:
    """Apply TRT-LLM's architecture-independent 128x4 scale interleave."""
    rows, columns = scale.shape
    if rows % 128 or columns % 4:
        raise ValueError(
            "TRT-LLM scale interleave requires rows divisible by 128 and columns "
            f"divisible by 4; got shape={tuple(scale.shape)}"
        )
    return (
        scale.reshape(rows // 128, 4, 32, columns // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )


def _shuffle_routed_scale(scale: torch.Tensor) -> torch.Tensor:
    """Convert a logical UE8M0 scale matrix to TRT-LLM Major-K byte layout."""
    scale_u8 = scale.contiguous().view(torch.uint8)
    # Avoid FlashInfer's architecture-dispatched convenience wrapper: this
    # permutation and interleave are architecture-independent.
    row_indices = get_shuffle_matrix_sf_a_row_indices(scale_u8, 128).to(scale.device)
    return _block_scale_interleave(scale_u8[row_indices]).contiguous().view(torch.uint8)


def prepare_routed_mxfp8_weights(
    weight: MXFP8Tensor, out: FlashInferRoutedMXFP8Weight | None = None
) -> FlashInferRoutedMXFP8Weight:
    """Repack a stacked MCore MXFP8 expert weight without requantizing it.

    When `out` is provided, its data and scale tensors are refreshed in place.
    This preserves addresses captured by CUDA graphs across model refits.
    """
    require_flashinfer_routed_mxfp8()
    if weight.backend != "triton":
        raise ValueError(
            "FlashInfer routed MXFP8 weights must be repacked from the Triton/cublas "
            f"layout; got backend={weight.backend!r}."
        )
    if weight.data.ndim != 3:
        raise ValueError(f"expected [experts, M, K] MXFP8 data, got {weight.data.shape}")
    experts, logical_rows, logical_cols = weight.data.shape
    padded_rows = _round_up(logical_rows, 128)
    padded_cols = _round_up(logical_cols, 128)
    scale_cols = padded_cols // 32

    expected_data_shape = (experts, padded_rows, padded_cols)
    expected_scale_shape = (experts, padded_rows * scale_cols)
    if out is None:
        routed_data = torch.empty(
            expected_data_shape, dtype=weight.data.dtype, device=weight.data.device
        )
        routed_scale = torch.empty(
            expected_scale_shape, dtype=torch.uint8, device=weight.data.device
        )
    else:
        expected_metadata = (logical_rows, logical_cols, padded_rows, padded_cols)
        actual_metadata = (out.logical_rows, out.logical_cols, out.padded_rows, out.padded_cols)
        if actual_metadata != expected_metadata:
            raise ValueError(
                "existing FlashInfer routed MXFP8 weight metadata changed across refit: "
                f"got {actual_metadata}, expected {expected_metadata}"
            )
        if (
            tuple(out.data.shape) != expected_data_shape
            or tuple(out.scale.shape) != expected_scale_shape
        ):
            raise ValueError(
                "existing FlashInfer routed MXFP8 storage shape changed across refit: "
                f"data={tuple(out.data.shape)}, scale={tuple(out.scale.shape)}, "
                f"expected data={expected_data_shape}, scale={expected_scale_shape}"
            )
        routed_data = out.data
        routed_scale = out.scale

    # MCore and FlashInfer use different kernel-specific layouts for the same MXFP8
    # weights. MCore stores row-major MXFP8 data with cuBLAS-swizzled UE8M0 scales but TRT-LLM
    # kernels require 128-aligned Major-K data and its interleaved scale layout. Repack the data
    # and scales into TRT-LLM's 128-aligned Major-K layout without requantizing.
    for expert in range(experts):
        padded_data = torch.zeros(
            padded_rows, padded_cols, dtype=weight.data.dtype, device=weight.data.device
        )
        padded_data[:logical_rows, :logical_cols].copy_(weight.data[expert])
        routed_data[expert].copy_(
            shuffle_matrix_a(padded_data.view(torch.uint8), 128).view(weight.data.dtype)
        )

        logical_scale = torch.zeros(
            padded_rows, scale_cols, dtype=torch.uint8, device=weight.data.device
        )
        logical_scale[:logical_rows, : logical_cols // 32].copy_(
            _unshuffle_cublas_scale(weight.scale[expert], logical_rows, logical_cols)
        )
        routed_scale[expert].copy_(_shuffle_routed_scale(logical_scale))

    if out is not None:
        return out
    return FlashInferRoutedMXFP8Weight(
        data=routed_data,
        scale=routed_scale,
        logical_rows=logical_rows,
        logical_cols=logical_cols,
        padded_rows=padded_rows,
        padded_cols=padded_cols,
    )


def attach_routed_mxfp8_writeback(
    weight: MXFP8Tensor, routed: FlashInferRoutedMXFP8Weight, expert: int
) -> None:
    """Make an expert's canonical MXFP8 weight write through to its routed slot.

    Refit's quantize_/copy_ then requantizes with the canonical kernel and repacks into the
    routed stack in place (same bytes, same CUDA-graph addresses), so the canonical storage is
    released and replaced by broadcast placeholders: only the routed copy stays resident.

    After this call weight.data and weight.scale no longer hold the weights: reading them
    (dequantize, torch.stack, .contiguous(), ...) silently returns one uninitialized element
    broadcast to the full shape. Read the routed stack instead.
    """
    if weight.writeback is not None:
        raise RuntimeError("expert weight already writes through; its storage was released")
    slot = replace(
        routed, data=routed.data[expert : expert + 1], scale=routed.scale[expert : expert + 1]
    )

    def writeback(value: torch.Tensor) -> None:
        canonical = MXFP8Tensor.from_bf16(value, backend="triton")
        stacked = MXFP8Tensor(
            data=canonical.data[None], scale=canonical.scale[None], backend="triton"
        )
        prepare_routed_mxfp8_weights(stacked, out=slot)

    weight.data = torch.empty(1, dtype=weight.data.dtype, device=weight.device).expand(weight.shape)
    weight.scale = weight.scale.new_empty(1).expand(weight.scale.shape)
    weight.writeback = writeback


def pack_routed_mxfp8_routing(
    expert_ids: torch.Tensor, probabilities: torch.Tensor
) -> torch.Tensor:
    """Pack global expert IDs and BF16 routing weights for TRT-LLM MoE."""
    probability_bits = (
        probabilities.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int32)
    )
    return (expert_ids.to(torch.int32) << 16) | (probability_bits & 0xFFFF)


def _unwrap_output(output) -> torch.Tensor:
    """Normalize FlashInfer's 0.6.x tensor/list return variants."""
    if isinstance(output, (list, tuple)):
        return output[0]
    return output


def quantize_routed_mxfp8_input(
    hidden_states: torch.Tensor, padded_hidden_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad and quantize routed-MoE input, returning a 2D uint8 scale matrix."""
    require_flashinfer_routed_mxfp8()
    hidden_padding = padded_hidden_size - hidden_states.shape[-1]
    if hidden_padding < 0:
        raise ValueError(
            f"padded hidden size {padded_hidden_size} is smaller than input hidden size "
            f"{hidden_states.shape[-1]}"
        )
    padded_hidden = F.pad(hidden_states, (0, hidden_padding)) if hidden_padding else hidden_states
    quantized_hidden, hidden_scale = mxfp8_quantize(padded_hidden, False)
    hidden_scale = (
        hidden_scale.contiguous()
        .view(torch.uint8)
        .reshape(hidden_states.shape[0], padded_hidden.shape[1] // 32)
    )
    return quantized_hidden, hidden_scale


def select_routed_mxfp8_active_rows(
    full_rows: int, *, token_capacity: int | None, use_bounded_rows: bool
) -> tuple[int, str]:
    """Select the graph-stable row count for one routed-MoE invocation.

    The controller enables a bounded prefix only for a decode-only graph whose
    static EP-wide token bound fits the configured capacity. All other graphs
    retain the full dispatcher buffer so prompt tokens are never truncated.
    """
    if full_rows <= 0:
        raise ValueError(f"full_rows must be positive; got {full_rows}")
    if token_capacity is None:
        return full_rows, "full"
    if token_capacity <= 0:
        raise ValueError(f"token_capacity must be positive; got {token_capacity}")
    if use_bounded_rows:
        return min(token_capacity, full_rows), "bounded-decode"
    return full_rows, "full"


def flashinfer_cutlass_mxfp8_moe(
    hidden_states: torch.Tensor,
    routing_map: torch.Tensor,
    probabilities: torch.Tensor,
    fc1_weight: FlashInferCutlassMXFP8Weight,
    fc2_weight: FlashInferCutlassMXFP8Weight,
    *,
    ep_size: int,
    ep_rank: int,
    activation_type,
    out: torch.Tensor | None = None,
    activation_clamp_limit: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run full-row MXFP8 MoE through FlashInfer's CUTLASS backend."""
    require_flashinfer_cutlass_mxfp8()
    if hidden_states.dtype != torch.bfloat16:
        raise TypeError(
            "FlashInfer CUTLASS MXFP8 expects BF16 source activations, "
            f"got {hidden_states.dtype}."
        )
    if hidden_states.shape[-1] != fc1_weight.logical_cols:
        raise ValueError(
            f"hidden size {hidden_states.shape[-1]} does not match FC1 K "
            f"{fc1_weight.logical_cols}"
        )
    if fc2_weight.logical_rows != fc1_weight.logical_cols:
        raise ValueError("FC2 output size must match the model hidden size")
    if fc2_weight.logical_cols != fc1_weight.logical_rows:
        raise ValueError("FC2 K size must match the FC1 output size")
    if probabilities.dtype != torch.float32:
        raise TypeError(
            f"FlashInfer CUTLASS MXFP8 requires FP32 probabilities; got {probabilities.dtype}"
        )

    quantized_hidden, hidden_scale = mxfp8_quantize(hidden_states.contiguous(), True, 32)

    output = _unwrap_output(
        cutlass_fused_moe(
            quantized_hidden,
            routing_map.to(torch.int32).contiguous(),
            probabilities.contiguous(),
            fc1_weight.data,
            fc2_weight.data,
            hidden_states.dtype,
            quant_scales=[
                fc1_weight.scale,
                fc1_weight.input_scale,
                fc2_weight.scale,
                fc2_weight.input_scale,
            ],
            input_sf=hidden_scale,
            clamped_relu2_limit=activation_clamp_limit,
            ep_size=ep_size,
            ep_rank=ep_rank,
            use_mxfp8_act_scaling=True,
            activation_type=activation_type,
            swizzled_input_sf=True,
        )
    )

    if out is not None:
        if out.shape[0] < output.shape[0] or out.shape[1:] != output.shape[1:]:
            raise ValueError(
                f"output buffer shape {tuple(out.shape)} cannot hold {tuple(output.shape)}"
            )
        out[: output.shape[0]].copy_(output)
        return out
    return output


def flashinfer_routed_mxfp8_moe_prequantized(
    quantized_hidden: torch.Tensor,
    hidden_scale: torch.Tensor,
    packed_routing: torch.Tensor,
    fc1_weight: FlashInferRoutedMXFP8Weight,
    fc2_weight: FlashInferRoutedMXFP8Weight,
    *,
    num_experts: int,
    local_expert_offset: int,
    top_k: int,
    activation_type: int,
    activation_clamp_limit: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch routed MXFP8 MoE with prequantized input and packed routing.

    activation_clamp_limit: for ClampedRelu2, a [local_experts] FP32 tensor of tanh
    clamp scales (FlashInfer's gemm1_clamp_limit); None otherwise.
    """
    require_flashinfer_routed_mxfp8()
    # Pass the keyword only when set, so FlashInfer releases without ClampedRelu2
    # routed support keep their exact call signature.
    clamp_kwargs = (
        {"gemm1_clamp_limit": activation_clamp_limit} if activation_clamp_limit is not None else {}
    )
    output = trtllm_fp8_block_scale_routed_moe(
        topk_ids=packed_routing,
        routing_bias=None,
        hidden_states=quantized_hidden,
        hidden_states_scale=hidden_scale,
        gemm1_weights=fc1_weight.data,
        gemm1_weights_scale=fc1_weight.scale,
        gemm2_weights=fc2_weight.data,
        gemm2_weights_scale=fc2_weight.scale,
        num_experts=num_experts,
        top_k=top_k,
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
        weight_layout=WeightLayout.MajorK.value,
        do_finalize=True,
        tune_max_num_tokens=max(quantized_hidden.shape[0], 128),
        fp8_quantization_type=Fp8QuantizationType.MxFp8,
        activation_type=activation_type,
        **clamp_kwargs,
    )
    return _unwrap_output(output)[:, : fc2_weight.logical_rows]


def flashinfer_routed_mxfp8_moe(
    hidden_states: torch.Tensor,
    routing_map: torch.Tensor,
    probabilities: torch.Tensor,
    fc1_weight: FlashInferRoutedMXFP8Weight,
    fc2_weight: FlashInferRoutedMXFP8Weight,
    *,
    num_experts: int,
    local_expert_offset: int,
    activation_type: int,
    out: torch.Tensor | None = None,
    token_capacity: int | None = None,
    use_bounded_rows: bool = False,
    activation_clamp_limit: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the FlashInfer TRT-LLM routed MXFP8 MoE kernel.

    When token_capacity is set and the controller marks the current graph safe,
    only that fixed prefix is processed. Prefill, mixed steps, and too-large decode
    configurations process the full input.
    Invalid rows in the bounded prefix must already have expert ID -1.

    The row choice is made when each CUDA graph is built, so graph replay sees fixed
    shapes/addresses.
    """
    if hidden_states.shape[-1] != fc1_weight.logical_cols:
        raise ValueError(
            f"hidden size {hidden_states.shape[-1]} does not match FC1 K "
            f"{fc1_weight.logical_cols}"
        )
    if fc2_weight.logical_rows != fc1_weight.logical_cols:
        raise ValueError("FC2 output size must match the model hidden size")
    if fc2_weight.logical_cols != fc1_weight.logical_rows:
        raise ValueError("FC2 K size must match the FC1 output size")
    if probabilities.dtype != torch.float32:
        raise TypeError(
            f"FlashInfer routed MoE requires FP32 probabilities; got {probabilities.dtype}"
        )

    full_rows = hidden_states.shape[0]
    active_rows, policy = select_routed_mxfp8_active_rows(
        full_rows, token_capacity=token_capacity, use_bounded_rows=use_bounded_rows
    )
    if token_capacity is not None:
        policy_key = (policy, token_capacity, full_rows)
        if policy_key not in _LOGGED_TOKEN_POLICIES:
            _LOGGED_TOKEN_POLICIES.add(policy_key)
            logger.info(
                "FlashInfer MXFP8 token policy: %s active_rows=%d full_rows=%d "
                "configured_capacity=%d",
                policy,
                active_rows,
                full_rows,
                token_capacity,
            )

    selected_hidden_states = hidden_states[:active_rows]
    selected_routing_map = routing_map[:active_rows]
    selected_probabilities = probabilities[:active_rows]
    quantized_hidden, hidden_scale = quantize_routed_mxfp8_input(
        selected_hidden_states, fc1_weight.padded_cols
    )
    packed_routing = pack_routed_mxfp8_routing(selected_routing_map, selected_probabilities)
    output = flashinfer_routed_mxfp8_moe_prequantized(
        quantized_hidden,
        hidden_scale,
        packed_routing,
        fc1_weight,
        fc2_weight,
        num_experts=num_experts,
        local_expert_offset=local_expert_offset,
        top_k=selected_routing_map.shape[1],
        activation_type=activation_type,
        activation_clamp_limit=activation_clamp_limit,
    )

    if out is not None:
        if out.shape[0] < output.shape[0] or out.shape[1:] != output.shape[1:]:
            raise ValueError(
                f"output buffer shape {tuple(out.shape)} cannot hold {tuple(output.shape)}"
            )
        out[: output.shape[0]].copy_(output)
        return out
    return output
