# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import HAVE_FLA, GatedDeltaNet, GatedDeltaNet2
from megatron.core.ssm.gated_delta_net.common import GatedDeltaNetSubmodules
from megatron.core.transformer import TransformerConfig


@pytest.mark.skipif(not HAVE_FLA, reason="Gated DeltaNet requires flash-linear-attention.")
@pytest.mark.parametrize("gdn_cls", [GatedDeltaNet, GatedDeltaNet2])
def test_cpu_checkpoint_parameters(gdn_cls):
    group = torch.distributed.ProcessGroupGloo(torch.distributed.HashStore(), 0, 1)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        gdn_kernel_backend="torch",
        use_cpu_initialization=True,
        perform_initialization=False,
    )
    layer = gdn_cls(
        config,
        GatedDeltaNetSubmodules(),
        conv_bias=True,
        pg_collection=ProcessGroupCollection(tp=group, cp=group),
    )
    assert {name for name, _ in layer.named_parameters()} == {
        "conv1d.weight",
        "conv1d.bias",
        "dt_bias",
        "A_log",
    }
    for parameter in layer.parameters():
        assert parameter.device.type == "cpu"
        assert parameter.tensor_model_parallel and parameter.partition_dim == 0
