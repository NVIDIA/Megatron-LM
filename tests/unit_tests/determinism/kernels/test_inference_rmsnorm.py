# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the inference-optimized layers' FlashInfer RMSNorm.

Covers the fused norm of InferenceLayerNormColumnParallelLinear, the InferenceTENorm module
(MTP, MoE latent, final and layer norms) and the dynamic DSA indexer's input norm, eager and
under CUDA-graph replay, with side-stream contention.
"""

import pytest
import torch

from megatron.core.extensions.transformer_engine import HAVE_TE
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    seeded,
)

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer RMSNorm needs CUDA"),
    pytest.mark.skipif(not HAVE_TE, reason="Requires Transformer Engine"),
]


def _require_flashinfer():
    from megatron.core.tensor_parallel import inference_layers

    if not inference_layers.HAVE_FLASHINFER_RMSNORM:
        pytest.skip("Requires FlashInfer")
    return inference_layers


@pytest.mark.parametrize("rows", [1, 6, CONTENTION_TOKENS])
@pytest.mark.parametrize("hidden_size", [768, 3072])
def test_inference_rms_norm_kernel_replay(rows, hidden_size):
    inference_layers = _require_flashinfer()
    seeded()
    x = torch.randn(rows, hidden_size, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
    assert inference_layers._flashinfer_rms_norm_eligible(x, weight)
    assert_replays_bit_exact(
        lambda x: inference_layers._inference_rms_norm_kernel(x, weight, 1e-5),
        (x,),
        backward=False,
        contention=True,
        what="inference FlashInfer RMSNorm",
    )


def _config(**overrides):
    from megatron.core.transformer.transformer_config import TransformerConfig

    return TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        normalization="RMSNorm",
        params_dtype=torch.bfloat16,
        bf16=True,
        **overrides,
    )


def test_inference_te_norm_module_replay():
    inference_layers = _require_flashinfer()
    seeded()
    norm = inference_layers.InferenceTENorm(config=_config(), hidden_size=3072, eps=1e-5)
    norm = norm.cuda().eval()
    assert isinstance(norm, inference_layers._InferenceTERMSNorm)
    x = torch.randn(CONTENTION_TOKENS, 1, 3072, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        assert_replays_bit_exact(
            norm, (x,), backward=False, contention=True, what="InferenceTENorm"
        )


def test_moe_latent_norm_replay():
    """The latent MoE's norm before the up projection, as the inference-optimized MoE builds it."""
    inference_layers = _require_flashinfer()
    from megatron.core.transformer.moe.moe_layer import latent_norm_module

    seeded()
    # The inference-optimized implementation has no linear biases.
    config = _config(transformer_impl="inference_optimized", add_bias_linear=False)
    norm = latent_norm_module(config)(config=config, hidden_size=768, eps=1e-5).cuda().eval()
    assert isinstance(norm, inference_layers._InferenceTERMSNorm)
    x = torch.randn(CONTENTION_TOKENS, 768, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        assert_replays_bit_exact(
            norm, (x,), backward=False, contention=True, what="MoE latent norm"
        )


def test_dsa_indexer_input_norm_replay():
    _require_flashinfer()
    from megatron.core.transformer.experimental_attention_variant.dsa_gqa import (
        _DSAIndexerInputNormSpec,
        _normalized_indexer_input_for_inference,
    )

    seeded()
    spec = _DSAIndexerInputNormSpec(
        normalization="RMSNorm",
        weight=torch.randn(3072, device="cuda", dtype=torch.bfloat16),
        bias=None,
        eps=1e-5,
        zero_centered_gamma=False,
    )
    x = torch.randn(CONTENTION_TOKENS, 1, 3072, device="cuda", dtype=torch.bfloat16)
    assert_replays_bit_exact(
        lambda x: _normalized_indexer_input_for_inference(x, spec),
        (x,),
        backward=False,
        contention=True,
        what="DSA indexer input norm",
    )


def test_cuda_graph_replay_matches_eager_bit_exact():
    inference_layers = _require_flashinfer()
    seeded()
    weight = torch.randn(3072, device="cuda", dtype=torch.bfloat16)
    static_x = torch.randn(64, 3072, device="cuda", dtype=torch.bfloat16)
    fn = lambda: inference_layers._inference_rms_norm_kernel(static_x, weight, 1e-5)
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = fn()
    for _ in range(3):
        static_x.copy_(torch.randn_like(static_x))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(static_out, fn())
