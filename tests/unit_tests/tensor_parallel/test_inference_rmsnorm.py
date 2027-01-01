# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""FlashInfer RMSNorm in the inference-optimized layers matches Transformer Engine's."""

import pytest
import torch

from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.transformer.transformer_config import TransformerConfig

if HAVE_TE:
    import transformer_engine as te
    import transformer_engine.pytorch.cpp_extensions as tex
    from transformer_engine.pytorch.constants import TE_DType

    from megatron.core.extensions.transformer_engine import TENorm
    from megatron.core.tensor_parallel import inference_layers
    from megatron.core.tensor_parallel.inference_layers import (
        HAVE_FLASHINFER_RMSNORM,
        InferenceTENorm,
        _inference_rms_norm_kernel,
    )
else:
    HAVE_FLASHINFER_RMSNORM = False

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.skipif(not HAVE_TE, reason="Requires Transformer Engine"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA"),
    pytest.mark.skipif(not HAVE_FLASHINFER_RMSNORM, reason="Requires FlashInfer"),
]

# One bf16/fp16 rounding step of the output: both kernels normalize in fp32 and round once.
TOLERANCE = {
    torch.bfloat16: dict(atol=1e-2, rtol=1.6e-2),
    torch.float16: dict(atol=2e-3, rtol=2e-3),
}


def _config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _te_rmsnorm(x, weight, eps):
    """TE's RMSNorm kernel, as the inference layers called it before FlashInfer."""
    out, _, _ = tex.rmsnorm_fwd(
        x.view(-1, x.size(-1)), weight, eps, None, None, TE_DType[x.dtype], 16, False
    )
    return out.view(x.shape)


def _norm_pair(config, hidden_size, eps=1e-5):
    """(TENorm, InferenceTENorm) with the same non-trivial weight, in eval mode."""
    reference = TENorm(config=config, hidden_size=hidden_size, eps=eps).cuda().eval()
    norm = InferenceTENorm(config=config, hidden_size=hidden_size, eps=eps).cuda().eval()
    with torch.no_grad():
        reference.weight.copy_(1.0 + 0.1 * torch.randn_like(reference.weight))
    norm.load_state_dict(reference.state_dict())
    return reference, norm


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hidden_size", [768, 3072])
@pytest.mark.parametrize("rows", [1, 2, 7, 64, 4096])
@torch.inference_mode()
def test_kernel_matches_te(dtype, hidden_size, rows):
    torch.manual_seed(0)
    x = 3.0 * torch.randn(rows, 1, hidden_size, device="cuda", dtype=dtype)
    weight = (1.0 + 0.1 * torch.randn(hidden_size, device="cuda")).to(dtype)
    out = _inference_rms_norm_kernel(x, weight, 1e-5)
    assert out.dtype == dtype and out.shape == x.shape
    torch.testing.assert_close(out, _te_rmsnorm(x, weight, 1e-5), **TOLERANCE[dtype])


@pytest.mark.parametrize("rows", [1, 3, 256])
@torch.inference_mode()
def test_module_matches_tenorm(rows):
    torch.manual_seed(0)
    config = _config()
    reference, norm = _norm_pair(config, 3072)
    assert type(norm) is not type(reference) and isinstance(norm, te.pytorch.RMSNorm)
    # Same parameters and checkpoint keys as TENorm.
    assert norm.state_dict().keys() == reference.state_dict().keys()
    x = torch.randn(rows, 1, 3072, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(norm(x), reference(x), **TOLERANCE[torch.bfloat16])


@torch.inference_mode()
def test_fp32_residual_input_keeps_te():
    """An fp32 residual stream (fp32_residual_connection) with bf16 weights runs TE unchanged."""
    torch.manual_seed(0)
    config = _config(fp32_residual_connection=True)
    reference, norm = _norm_pair(config, 3072)
    x = torch.randn(5, 1, 3072, device="cuda", dtype=torch.float32)
    expected = reference(x)
    out = norm(x)
    assert out.dtype == expected.dtype
    assert torch.equal(out, expected)


@torch.inference_mode()
def test_zero_centered_gamma_keeps_te():
    config = _config(layernorm_zero_centered_gamma=True)
    norm = InferenceTENorm(config=config, hidden_size=3072).cuda().eval()
    assert type(norm) is te.pytorch.RMSNorm


def test_training_runs_te():
    torch.manual_seed(0)
    config = _config()
    reference, norm = _norm_pair(config, 768)
    reference.train()
    norm.train()
    x = torch.randn(4, 1, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = norm(x)
    assert torch.equal(out, reference(x))
    out.sum().backward()
    assert x.grad is not None and norm.weight.grad is not None


@torch.inference_mode()
def test_batch_invariant_mode_keeps_its_kernels(monkeypatch):
    monkeypatch.setattr(inference_layers, "is_batch_invariant_mode_enabled", lambda: True)
    monkeypatch.setattr(inference_layers, "get_batch_invariant_backend", lambda: "triton")
    torch.manual_seed(0)
    x = torch.randn(9, 768, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(768, device="cuda", dtype=torch.bfloat16)
    expected = inference_layers.rmsnorm_batch_invariant(x, weight, 1e-5).to(x.dtype)
    assert torch.equal(_inference_rms_norm_kernel(x, weight, 1e-5), expected)


@torch.inference_mode()
def test_rows_are_batch_invariant():
    """A row's output does not depend on how many rows the batch holds."""
    torch.manual_seed(0)
    x = torch.randn(4096, 3072, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(3072, device="cuda", dtype=torch.bfloat16)
    full = _inference_rms_norm_kernel(x, weight, 1e-5)
    for rows in (1, 2, 33, 1000):
        assert torch.equal(_inference_rms_norm_kernel(x[:rows].clone(), weight, 1e-5), full[:rows])


@torch.inference_mode()
def test_cuda_graph_replay_without_host_sync():
    """The norm captures into a CUDA graph with no host sync and replays like eager."""
    torch.manual_seed(0)
    _, norm = _norm_pair(_config(), 3072)
    static_x = torch.randn(8, 1, 3072, device="cuda", dtype=torch.bfloat16)
    norm(static_x)  # warm up (kernel compilation) outside the capture
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        norm(static_x)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = norm(static_x)
    for _ in range(3):
        static_x.copy_(torch.randn_like(static_x))
        graph.replay()
        assert torch.equal(static_out, norm(static_x))


@torch.inference_mode()
def test_input_not_modified():
    torch.manual_seed(0)
    _, norm = _norm_pair(_config(), 768)
    x = torch.randn(6, 1, 768, device="cuda", dtype=torch.bfloat16)
    x_copy = x.clone()
    norm(x)
    assert torch.equal(x, x_copy)


@torch.inference_mode()
def test_dsa_indexer_input_norm_matches_reference():
    from megatron.core.transformer.experimental_attention_variant.dsa_gqa import (
        _DSAIndexerInputNormSpec,
        _normalized_indexer_input,
        _normalized_indexer_input_for_inference,
    )

    torch.manual_seed(0)
    weight = (1.0 + 0.1 * torch.randn(3072, device="cuda")).to(torch.bfloat16)
    spec = _DSAIndexerInputNormSpec(
        normalization="RMSNorm", weight=weight, bias=None, eps=1e-5, zero_centered_gamma=False
    )
    for rows in (1, 6, 1024):
        x = torch.randn(rows, 1, 3072, device="cuda", dtype=torch.bfloat16)
        out = _normalized_indexer_input_for_inference(x, spec)
        assert out.dtype == x.dtype and out.shape == x.shape
        torch.testing.assert_close(
            out, _normalized_indexer_input(x, spec), **TOLERANCE[torch.bfloat16]
        )


def test_inference_stack_norm_slots():
    """The hybrid inference stack names InferenceTENorm in its unfused norm slots (and the latent
    MoE norm follows the implementation); a norm backend replaces those slots as it does TENorm."""
    from megatron.core.models.hybrid.hybrid_layer_specs import (
        hybrid_inference_stack_spec,
        with_norm_backend,
    )
    from megatron.core.ops.norm.liger_norm import LigerRMSNorm
    from megatron.core.transformer.moe.moe_layer import latent_norm_module

    submodules = hybrid_inference_stack_spec.submodules
    assert submodules.final_norm is InferenceTENorm
    assert submodules.moe_layer.submodules.pre_mlp_layernorm is InferenceTENorm
    mtp_layer = submodules.mtp_block_spec.submodules.layer_specs[0].submodules
    assert mtp_layer.enorm is mtp_layer.hnorm is mtp_layer.layer_norm is InferenceTENorm
    assert (
        latent_norm_module(_config(transformer_impl="inference_optimized", add_bias_linear=False))
        is InferenceTENorm
    )
    assert latent_norm_module(_config()) is TENorm

    liger = with_norm_backend(hybrid_inference_stack_spec, "liger")
    assert "TENorm" not in repr(liger)
    assert liger.submodules.final_norm is LigerRMSNorm
