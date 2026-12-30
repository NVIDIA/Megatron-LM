# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Native ERNIE 5.5 training recipes."""

from .ernie55 import (
    ERNIE55_FULL_SIZE_HF_CONFIG,
    ERNIE55_HF_PATH_ENV,
    ernie55_pretrain_256k_64gpu_gb300_bf16_config,
    ernie55_sft_64gpu_gb200_bf16_config,
    ernie55_sft_64gpu_gb300_bf16_config,
    ernie55_sft_128gpu_h100_bf16_config,
)

__all__ = [
    'ERNIE55_FULL_SIZE_HF_CONFIG',
    'ERNIE55_HF_PATH_ENV',
    'ernie55_pretrain_256k_64gpu_gb300_bf16_config',
    'ernie55_sft_64gpu_gb300_bf16_config',
    'ernie55_sft_64gpu_gb200_bf16_config',
    'ernie55_sft_128gpu_h100_bf16_config',
]
