# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Model-defined attention geometry and CUDA graph helpers in native training."""

from copy import copy

import pytest

from megatron.core.transformer.cuda_graphs import TECudaGraphHelper
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.training.config import instantiate_utils
from megatron.training.models import HybridModelConfig
from megatron.training.training import _te_cuda_graph_helper_class, num_floating_point_operations


def test_mixed_hybrid_flops_use_distinct_dsa_geometry():
    """D layers in both the decoder and MTP use their own value width, independently of H."""
    stack = MLATransformerConfig(
        num_layers=2,
        hidden_size=16,
        num_attention_heads=2,
        output_projection_groups=2,
        output_projection_lora_rank=4,
        csa_window_size=4,
        dsa_indexer_n_heads=2,
        dsa_indexer_head_dim=4,
        dsa_indexer_topk=2,
    )
    dsa = copy(stack)
    dsa.num_attention_heads = 4
    dsa.kv_lora_rank = 8
    dsa.v_head_dim = 8

    class MixedStack(HybridModelConfig):
        def dsa_flops_config(self):
            return dsa

    kwargs = dict(transformer=stack, hybrid_layer_pattern="HD/D", vocab_size=32)
    with pytest.raises(AssertionError, match="Window/CSA/HCA"):
        num_floating_point_operations(HybridModelConfig(**kwargs), 1, sequence_length=128)

    model = MixedStack(**kwargs)
    before = num_floating_point_operations(model, 1, sequence_length=128)
    dsa.v_head_dim += 4
    after = num_floating_point_operations(model, 1, sequence_length=128)
    # Two D layers, 128 tokens, four heads and four extra columns in V and output.
    # Each weight costs two FLOPs per token in forward and each of two backward GEMMs.
    assert after - before == 2 * 128 * 4 * 4 * (8 + 16) * 6


class _GraphHelper(TECudaGraphHelper):
    """An importable test specialization that needs no device at class resolution."""


def test_graph_helper_requires_allowed_subclass(monkeypatch):
    """Resolve only class-level, allowed helper types and retain the default otherwise."""

    class Config:
        te_cuda_graph_helper = f"{__name__}._GraphHelper"

    allowed = instantiate_utils.TargetAllowlist()
    monkeypatch.setattr(instantiate_utils, "target_allowlist", allowed)
    assert _te_cuda_graph_helper_class(object()) is TECudaGraphHelper
    with pytest.raises(instantiate_utils.InstantiationException, match="allowlist"):
        _te_cuda_graph_helper_class(Config())
    allowed.add_exact(Config.te_cuda_graph_helper)
    assert _te_cuda_graph_helper_class(Config()) is _GraphHelper
    Config.te_cuda_graph_helper = "torch.Tensor"
    with pytest.raises(TypeError, match="subclass"):
        _te_cuda_graph_helper_class(Config())
