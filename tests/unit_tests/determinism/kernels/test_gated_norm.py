# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Output-gating replay coverage adapted from Layali Rashid's PR #7368."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from megatron.core.fusions import fused_gated_norm
from megatron.core.ssm.gated_delta_net import kda as kda_module
from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
from megatron.core.ssm.gated_delta_net.kda import (
    KimiDeltaAttention,
    _causal_conv1d_packed_deterministic,
)
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_module_replays_bit_exact,
    assert_replays_bit_exact,
    seeded,
)

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
    pytest.mark.single_rank,
]


@pytest.mark.parametrize("zero_centered", [False, True])
@pytest.mark.parametrize("strided_gate", [False, True])
@pytest.mark.parametrize(
    "batch,length,heads,dim,cp", [(1, 1027, 16, 128, 1), (2, 37, 8, 64, 2), (3, 13, 4, 256, 4)]
)
def test_output_norm_replays(zero_centered, strided_gate, batch, length, heads, dim, cp):
    te = pytest.importorskip("transformer_engine.pytorch")
    seeded()
    norm = te.RMSNorm(
        dim, eps=1e-6, params_dtype=torch.bfloat16, zero_centered_gamma=zero_centered, device="cuda"
    )

    class GatedNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                deterministic_mode=False, gdn_gated_output_norm_fusion=True
            )
            self.cp_size = cp
            self.activation = "silu"
            self.out_norm = norm
            self.value_head_dim = dim

        def forward(self, x, gate):
            # The module entry checks the supported layout on every replay.
            result = GatedDeltaNet._apply_gated_norm(self, x, gate)
            assert result.shape == x.shape
            return result

    x = torch.randn(
        (batch, length, heads, dim), device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    projection = torch.randn((length, batch, heads * dim * 2 + 32), device="cuda", dtype=x.dtype)
    gate = (
        projection[..., 17 : 17 + heads * dim].view(length, batch, heads, dim).permute(1, 0, 2, 3)
    )
    if not strided_gate:
        gate = gate.contiguous()
    gate = gate.detach().requires_grad_()

    with patch.object(
        fused_gated_norm, "fused_gated_norm", wraps=fused_gated_norm.fused_gated_norm
    ) as fused:
        outputs, grads = assert_module_replays_bit_exact(
            GatedNorm(), (x, gate), replays=3, contention=True, what="GDN output RMSNorm/SiLU"
        )
        assert fused.call_count >= 3
    assert len(outputs) == 1 and len(grads) == 3


@pytest.mark.parametrize("zero_centered", [False, True])
@pytest.mark.parametrize("batch,length,heads,dim", [(1, 1027, 16, 128), (2, 37, 8, 64)])
def test_kda_deterministic_gated_norm_replays(zero_centered, batch, length, heads, dim):
    seeded()

    class KDAGatedNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                deterministic_mode=True,
                layernorm_zero_centered_gamma=zero_centered,
                layernorm_epsilon=1e-6,
            )
            self.two_stage_gates = True
            self.value_head_dim = dim
            self.out_norm = torch.nn.Module()
            self.out_norm.weight = torch.nn.Parameter(
                torch.randn(dim, device="cuda", dtype=torch.bfloat16)
            )

        def forward(self, x, gate):
            result = KimiDeltaAttention._apply_gated_norm(self, x, gate)
            assert result.shape == (batch * length * heads, dim)
            return result

    x = torch.randn(
        (batch, length, heads, dim), device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    gate = torch.randn(
        (batch, length, heads, dim), device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    grad_out = torch.randn((batch * length * heads, dim), device="cuda", dtype=torch.bfloat16)

    with (
        patch.object(
            kda_module,
            "_rms_norm_gated_deterministic",
            wraps=kda_module._rms_norm_gated_deterministic,
        ) as det_norm,
        patch.object(
            kda_module,
            "rms_norm_gated",
            side_effect=AssertionError("FLA rms_norm_gated must not run in deterministic mode"),
            create=True,
        ),
    ):
        outputs, grads = assert_module_replays_bit_exact(
            KDAGatedNorm(),
            (x, gate),
            replays=3,
            grad_output=grad_out,
            contention=True,
            what="KDA deterministic gated RMSNorm",
        )
        assert det_norm.call_count >= 3
    assert len(outputs) == 1 and len(grads) == 3


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("dilation", [1, 2])
def test_kda_packed_causal_conv1d_deterministic_replays(with_bias, dilation):
    seeded()
    seq_len = CONTENTION_TOKENS
    channels = 1024
    kernel_size = 4
    cu_seqlens = torch.tensor([0, 513, 1537, 2819, seq_len], device="cuda", dtype=torch.int32)
    qkv = torch.randn((1, seq_len, channels), device="cuda", dtype=torch.bfloat16).requires_grad_()
    weight = torch.randn(
        (channels, 1, kernel_size), device="cuda", dtype=torch.bfloat16
    ).requires_grad_()
    bias = (
        torch.randn((channels,), device="cuda", dtype=torch.bfloat16).requires_grad_()
        if with_bias
        else None
    )
    grad_out = torch.randn((1, seq_len, channels), device="cuda", dtype=torch.bfloat16)

    outputs, grads = assert_replays_bit_exact(
        _causal_conv1d_packed_deterministic,
        {
            "qkv": qkv,
            "weight": weight,
            "bias": bias,
            "cu_seqlens": cu_seqlens,
            "act_fn": F.silu,
            "dilation": dilation,
        },
        replays=3,
        grad_outputs={"out": grad_out},
        contention=True,
        what="KDA deterministic packed causal conv1d",
    )
    assert len(outputs) == 1
    assert len(grads) == (3 if with_bias else 2)
