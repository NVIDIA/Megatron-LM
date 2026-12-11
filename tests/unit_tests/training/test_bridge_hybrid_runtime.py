# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exercise Bridge model types at the native training metrics boundary.

Parameter-free instances retain the real class hierarchy and estimator methods.
GPU construction and forward/backward belong to the model integration tests.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.training import (
    _hybrid_model_chunks_for_runtime_metrics,
    num_floating_point_operations,
)
from tests.unit_tests.test_utilities import make_flops_test_layer as _bare
from tests.unit_tests.test_utilities import make_hybrid_flops_test_chunk as _chunk


@pytest.fixture(params=["qwen35_vl", "nemotron_super_vl"])
def vl_types(request):
    if request.param == "qwen35_vl":
        from megatron.bridge.models.qwen.qwen35.modeling.hybrid_model import Qwen35VLHybridModel
        from megatron.bridge.models.qwen.qwen35.qwen35_vl_config import Qwen35VLModelConfig

        return Qwen35VLModelConfig, Qwen35VLHybridModel

    from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.modeling.modeling_super_vl import (
        Nemotron35SuperVLModel,
    )
    from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_config import (
        Nemotron35SuperVLModelConfig,
    )

    return Nemotron35SuperVLModelConfig, Nemotron35SuperVLModel


@pytest.mark.parametrize("add_decoder", [True, False], ids=["decoder", "encoder-only"])
def test_bridge_vl_training_metrics(vl_types, add_decoder, monkeypatch):
    config_type, model_type = vl_types
    config = config_type(
        transformer=config_type.transformer_config_class(
            num_layers=2, hidden_size=16, num_attention_heads=2
        ),
        hybrid_layer_pattern="*-",
        vocab_size=32,
    )
    pp_group = object()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "gloo")

    def reduce_peer(value, *, group):
        assert group is pp_group
        # A peer decoder contributes 1,000 FLOPs. Leave any status fields unchanged.
        value.view(-1)[0].add_(1000)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_peer)
    decoder = None
    if add_decoder:
        mlp = _bare(MLP, config.transformer, _fc1_dims=(16, 64), _fc2_dims=(64, 16))
        decoder = _chunk(config.transformer, [mlp], post_process=False, pp_group=pp_group)
    wrapper = _bare(
        model_type,
        config.transformer,
        language_model=decoder,
        add_decoder=add_decoder,
        pg_collection=SimpleNamespace(pp=pp_group),
    )
    wrapped = _bare(Float16Module, config.transformer, module=wrapper)
    chunks = _hybrid_model_chunks_for_runtime_metrics([wrapped], config)
    assert chunks == [wrapper]
    result = num_floating_point_operations(
        config, batch_size=1, sequence_length=7, hybrid_models=chunks
    )
    # Two dense projections: 6 * 7 * (16 * 64 + 64 * 16) training FLOPs.
    assert result == (86_016 if add_decoder else 0) + 1000


def test_stock_hybrid_training_metrics():
    from megatron.bridge.models.common.hybrid.model_config import BridgeHybridModelConfig

    transformer = TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=2)
    config = BridgeHybridModelConfig(
        transformer=transformer, vocab_size=32, hybrid_layer_pattern="-"
    )
    model = _chunk(transformer, [_bare(MLP, transformer, _fc1_dims=(16, 64), _fc2_dims=(64, 16))])
    chunks = _hybrid_model_chunks_for_runtime_metrics([model], config)
    assert (
        num_floating_point_operations(config, batch_size=1, sequence_length=7, hybrid_models=chunks)
        == 107_520
    )
