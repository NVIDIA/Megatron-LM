# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0.
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek/vrnvl72/deepseek_v4.py

"""DeepSeek-V4-Pro pretraining on VR NVL72."""

from megatron.bridge.models.deepseek.deepseek_v4.recipes.gb300.deepseek_v4 import (
    deepseek_v4_pro_pretrain_256gpu_gb300_fp8mx_config,
)
from megatron.training.config import PretrainConfigContainer


def deepseek_v4_pro_pretrain_256gpu_vrnvl72_fp8mx_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Return the 65,536-token Pro recipe with 40 communication SMs for Rubin MoK."""
    cfg = deepseek_v4_pro_pretrain_256gpu_gb300_fp8mx_config(benchmark_mode=benchmark_mode)
    cfg.model.transformer.moe_megakernel_backend_config.update(
        fwd_num_comm_sms=40, bwd_num_comm_sms=40
    )
    return cfg


__all__ = ["deepseek_v4_pro_pretrain_256gpu_vrnvl72_fp8mx_config"]
