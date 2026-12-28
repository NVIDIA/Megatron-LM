# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Model-defined hybrid layer costs and CUDA graph helpers in native training."""

import pytest

from megatron.core.transformer.cuda_graphs import TECudaGraphHelper
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.training.config import instantiate_utils
from megatron.training.models import HybridModelConfig
from megatron.training.training import _te_cuda_graph_helper_class, num_floating_point_operations


def test_custom_hybrid_layer_cost_counts_decoder_and_mtp():
    """A layer override replaces only that symbol, once per execution, using real packed stats."""

    class MixedStack(HybridModelConfig):
        def hybrid_layer_flops(self, *, total_real_tokens_in_batch, seqlen_squared_sum_in_batch):
            return {"D": 2 * total_real_tokens_in_batch + seqlen_squared_sum_in_batch}

    stack = MLATransformerConfig(
        num_layers=2,
        hidden_size=16,
        num_attention_heads=2,
        ffn_hidden_size=64,
        output_projection_groups=2,
        output_projection_lora_rank=4,
        csa_window_size=4,
    )
    kwargs = dict(transformer=stack, hybrid_layer_pattern="HD/D", vocab_size=32)
    stats = dict(
        sequence_length=128,
        total_real_tokens_in_batch=96,
        seqlen_squared_sum_in_batch=32**2 + 64**2,
    )
    with pytest.raises(AssertionError, match="Window/CSA/HCA"):
        num_floating_point_operations(HybridModelConfig(**kwargs), 1, **stats)

    actual = num_floating_point_operations(MixedStack(**kwargs), 1, **stats)
    # Replace both custom layers by ordinary MLPs. The H layer, MTP and logits are unchanged.
    reference = HybridModelConfig(transformer=stack, hybrid_layer_pattern="H-/-", vocab_size=32)
    standard = num_floating_point_operations(reference, 1, **stats)
    mlp = 3 * 4 * 96 * 16 * 64
    assert actual - standard == 2 * (2 * 96 + 32**2 + 64**2 - mlp)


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
