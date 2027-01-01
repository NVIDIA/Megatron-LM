# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the Ergo bridge's FP32 norms, expert output norm and residual gate.

``ergo_norm`` runs the backend RMSNorm (TE or Torch) in FP32 between dtype casts;
``ErgoExpertNorm`` gathers one FP32 scale per row by expert in row chunks, and its weight
gradient accumulates each chunk's rows into experts with ``index_put_``; ``ErgoResidualGate``
reduces the gate gradient over every row and runs an FP32 post-norm. ``ErgoExperts`` returns FP32
weighted routes, so the dispatcher's unpermute combines them in FP32 before ``ErgoMoELayer``
rounds once. ``ErgoModelBuilder`` keeps the word embedding FP32 in a BF16 model, so the embedding
backward accumulates FP32 rows. See transformers' ``modeling_ergo.py`` for the reference modules.
"""

import pytest
import torch

from megatron.bridge.models.ergo.modeling import blocks
from megatron.bridge.models.ergo.modeling.blocks import ErgoExpertNorm, ErgoResidualGate, ergo_norm
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.models.backends import get_backend
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_module_replays_bit_exact,
    assert_replays_bit_exact,
    deterministic_algorithms,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")

HIDDEN = 2048
# Uneven expert loads with an empty expert; they sum to 2 * CONTENTION_TOKENS rows.
TOKENS_PER_EXPERT = [1536, 0, 2048, 512, 1024, 1280, 768, 1024]

IMPLS = [
    pytest.param(
        "transformer_engine",
        marks=pytest.mark.skipif(not HAVE_TE, reason="Transformer Engine missing"),
    ),
    "local",
]


def _config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=16,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        normalization="RMSNorm",
        attention_dropout=0.0,
        hidden_dropout=0.0,
        deterministic_mode=True,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _norm_cls(impl):
    return get_backend(impl).layer_norm(rms_norm=True, for_qk=False)


class _ResidualMix(torch.nn.Module):
    """Call the gate through Megatron-Core's BDA convention, as ``TransformerLayer`` does."""

    def __init__(self, gate: ErgoResidualGate) -> None:
        super().__init__()
        self.gate = gate

    def forward(self, output: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.gate(True, False)((output, None), residual, 0.0)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize(
    "input_dtype,output_dtype",
    [
        (torch.float32, torch.bfloat16),  # branch and final norms on the FP32 residual
        (torch.bfloat16, None),  # Q/K and shared-expert norms
        (torch.float32, torch.float32),  # residual-gate post-norm
    ],
)
def test_ergo_norm_fp32_replays(impl, input_dtype, output_dtype):
    seeded()
    config = _config()
    norm = ergo_norm(config, HIDDEN, 1e-5, norm_cls=_norm_cls(impl), output_dtype=output_dtype)
    norm = norm.cuda()
    with torch.no_grad():
        norm.weight.copy_(torch.randn_like(norm.weight))
    assert norm.weight.dtype == torch.float32
    x = torch.randn(
        CONTENTION_TOKENS, 2, HIDDEN, device="cuda", dtype=input_dtype, requires_grad=True
    )
    outputs, grads = assert_module_replays_bit_exact(
        norm,
        (x,),
        grad_output=torch.randn(x.shape, device="cuda", dtype=output_dtype or input_dtype),
        contention=True,
        what=f"ergo_norm[{impl}]",
    )
    assert outputs["out"].dtype == (output_dtype or input_dtype)
    assert grads["chunk0.weight"].dtype == torch.float32


@pytest.mark.parametrize("det_algos", [True, False])
@pytest.mark.parametrize("counts_on", ["host", "device"])
def test_ergo_expert_norm_replays(monkeypatch, counts_on, det_algos):
    """The chunked expert scale and its index_put_ weight gradient replay, with and without
    deterministic algorithms (CUDA index_put_ with accumulate sorts in both)."""
    # 1000-row chunks: every chunk boundary falls inside an expert segment.
    monkeypatch.setattr(blocks, "EXPERT_SCALE_CHUNK_ELEMENTS", 1000 * HIDDEN)
    seeded()
    norm = ErgoExpertNorm(len(TOKENS_PER_EXPERT), HIDDEN, 1e-5, _config())
    with torch.no_grad():
        for weight in norm.parameters():
            weight.copy_(torch.randn_like(weight))
    rows = sum(TOKENS_PER_EXPERT)
    x = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    counts = TOKENS_PER_EXPERT
    if counts_on == "device":
        counts = torch.tensor(TOKENS_PER_EXPERT, device="cuda")
    with deterministic_algorithms(det_algos):
        outputs, grads = assert_module_replays_bit_exact(
            norm,
            (x, counts),
            grad_output=torch.randn_like(x),
            contention=True,
            what=f"ErgoExpertNorm[deterministic={det_algos}]",
        )
    assert outputs["out"].dtype == torch.bfloat16
    # Every expert with rows gets a weight gradient; the empty expert's is all zeros.
    assert len(grads) == len(TOKENS_PER_EXPERT) + 1
    assert not grads["chunk0.weight1"].any()


@pytest.mark.parametrize("impl", IMPLS)
def test_ergo_residual_gate_replays(impl):
    seeded()
    gate = ErgoResidualGate(_config(), norm_cls=_norm_cls(impl)).cuda()
    with torch.no_grad():
        gate.gate.copy_(torch.randn_like(gate.gate))
        gate.post_norm.weight.copy_(torch.randn_like(gate.post_norm.weight))
    output = torch.randn(
        CONTENTION_TOKENS, 2, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    residual = torch.randn(
        CONTENTION_TOKENS, 2, HIDDEN, device="cuda", dtype=torch.float32, requires_grad=True
    )
    outputs, grads = assert_module_replays_bit_exact(
        _ResidualMix(gate),
        (output, residual),
        grad_output=torch.randn_like(residual),
        contention=True,
        what=f"ErgoResidualGate[{impl}]",
    )
    assert outputs["out"].dtype == torch.float32
    assert set(grads) == {"chunk0.gate.gate", "chunk0.gate.post_norm.weight", "in[0]", "in[1]"}


def test_fused_expert_rmsnorm_replays():
    """Check the NCCL EP kernel and all three gradients, including an empty expert."""
    from megatron.bridge.models.ergo.modeling.ops.expert_rmsnorm import fused_expert_rmsnorm

    seeded()
    counts = torch.tensor([128, 0, 256], device="cuda", dtype=torch.int32)
    x = torch.randn(384, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gains = torch.randn(3, 1024, device="cuda", requires_grad=True)
    probs = torch.rand(384, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)
    outputs, grads = assert_replays_bit_exact(
        fused_expert_rmsnorm,
        dict(x=x, gains=gains, probs=probs, counts=counts, eps=1e-5, alignment=128),
        grad_outputs={"out": dy},
        contention=True,
    )
    normalized = torch.nn.functional.rms_norm(x.float(), (1024,), eps=1e-5)
    scaled = normalized * gains.repeat_interleave(counts, dim=0)
    expected = (scaled.bfloat16().float() * probs[:, None]).bfloat16()
    expected_grads = torch.autograd.grad(expected, (x, gains, probs), dy)
    assert not grads["in.gains"][1].count_nonzero()
    for actual, ref in zip(
        (outputs["out"], grads["in.x"], grads["in.gains"], grads["in.probs"]),
        (expected, *expected_grads),
        strict=True,
    ):
        # Parallel reductions may round differently before the BF16 casts.
        assert (actual.float() - ref.float()).norm() < 0.01 * ref.float().norm()
