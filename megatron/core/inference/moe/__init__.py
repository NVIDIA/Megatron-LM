# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from __future__ import annotations

import enum

from .fused_moe import ActivationType, mcore_fused_moe
from .vllm_fused_moe import vllm_fused_moe


class InferenceGroupedGemmBackend(enum.Enum):
    """Backend for grouped GEMM operations during inference.

    The string values match the ``inference_grouped_gemm_backend`` config field.
    """

    FLASHINFER = "flashinfer"
    TORCH = "torch"
    VLLM = "vllm"

    @classmethod
    def from_config(cls, value: str | InferenceGroupedGemmBackend) -> InferenceGroupedGemmBackend:
        """Convert a config value to a grouped-GEMM backend.

        Args:
            value: Backend name or an already-converted enum member.

        Returns:
            The corresponding grouped-GEMM backend.

        Raises:
            ValueError: If ``value`` is not a supported backend.
        """
        try:
            return cls(value)
        except ValueError as error:
            choices = ", ".join(repr(backend.value) for backend in cls)
            raise ValueError(
                f"inference_grouped_gemm_backend must be one of {choices}, got {value!r}"
            ) from error


class InferenceFlashInferBF16Backend(enum.Enum):
    """FlashInfer kernel for BF16 expert weights during inference.

    The string values match the ``inference_flashinfer_bf16_backend`` config field.
    """

    CUTLASS = "cutlass"
    TRTLLM = "trtllm"

    @classmethod
    def from_config(
        cls, value: str | InferenceFlashInferBF16Backend
    ) -> InferenceFlashInferBF16Backend:
        """Convert a config value to a FlashInfer BF16 expert backend.

        Args:
            value: Backend name or an already-converted enum member.

        Returns:
            The corresponding FlashInfer BF16 expert backend.

        Raises:
            ValueError: If ``value`` is not a supported backend.
        """
        try:
            return cls(value)
        except ValueError as error:
            choices = ", ".join(repr(backend.value) for backend in cls)
            raise ValueError(
                f"inference_flashinfer_bf16_backend must be one of {choices}, got {value!r}"
            ) from error
