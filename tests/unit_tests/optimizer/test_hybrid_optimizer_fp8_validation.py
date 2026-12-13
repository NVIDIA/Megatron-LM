# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for quantized parameter validation with precision-aware CPU offload."""

from unittest.mock import patch

import pytest
import torch

from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer, Range
from megatron.core.optimizer.optimizer_config import OptimizerConfig


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_quantized_param_without_flat_view_raises_with_cpu_offload():
    """Quantized params lacking flat view must raise ValueError instead of inserting None."""
    param = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16, device="cuda"))
    config = OptimizerConfig(
        bf16=True,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=True,
        optimizer_cpu_offload=True,
        fp8_recipe="tensorwise",
    )
    param_range = Range(0, param.numel())
    gbuf_ranges = [
        {
            torch.bfloat16: [
                {"param_map": {param: {"param": param_range, "gbuf_world": param_range}}}
            ]
        }
    ]
    model_param_gbuf_map = {param: (0, torch.bfloat16, 0)}
    opt_group_ranges = [{"orig_group": {"params": [param]}, "params": [param]}]

    with patch.object(DistributedOptimizer, "_quantized_param_lacks_flat_view", return_value=True):
        with pytest.raises(ValueError, match="Quantized parameters without a flat view"):
            DistributedOptimizer._build_model_and_main_param_groups(
                gbuf_ranges, model_param_gbuf_map, opt_group_ranges, config
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_quantized_param_without_flat_view_builds_fp32_main_param_without_offload():
    """Without CPU offload, non-delayed FP8 quantized params build FP32 main param shards."""
    param = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16, device="cuda"))
    config = OptimizerConfig(
        bf16=True,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=True,
        optimizer_cpu_offload=False,
        fp8_recipe="tensorwise",
    )
    param_range = Range(0, param.numel())
    gbuf_ranges = [
        {
            torch.bfloat16: [
                {"param_map": {param: {"param": param_range, "gbuf_world": param_range}}}
            ]
        }
    ]
    model_param_gbuf_map = {param: (0, torch.bfloat16, 0)}
    opt_group_ranges = [{"orig_group": {"params": [param]}, "params": [param]}]

    with (
        patch.object(DistributedOptimizer, "_quantized_param_lacks_flat_view", return_value=True),
        patch.object(DistributedOptimizer, "_is_distopt_quantized_param", return_value=True),
    ):
        result = DistributedOptimizer._build_model_and_main_param_groups(
            gbuf_ranges, model_param_gbuf_map, opt_group_ranges, config
        )

    shard_float16_groups = result[2]
    shard_fp32_from_float16_groups = result[4]
    assert shard_float16_groups[0][0] is None
    assert shard_fp32_from_float16_groups[0][0].dtype == torch.float32
    assert opt_group_ranges[0]["orig_group"]["params"][0] is shard_fp32_from_float16_groups[0][0]


def test_validate_run_rejects_cpu_offload_with_fp4_param_gather():
    """OptimizerConfig.validate_run rejects CPU offload + fp4_param_gather."""
    config = OptimizerConfig(
        bf16=True,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=True,
        optimizer_cpu_offload=True,
    )
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True, fp4_param_gather=True
    )
    with pytest.raises(AssertionError, match="fp4-param-gather"):
        config.validate_run(ddp_config=ddp_config, use_torch_fsdp2=False, ckpt_format=None)
