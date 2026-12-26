# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Output-gating replay coverage adapted from Layali Rashid's PR #7368."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core.fusions import fused_gated_norm
from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
from tests.unit_tests.determinism.kernels.harness import (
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


# Qwen3-Next's GDN layer at TP 1: 16 key heads, 32 value heads, K = V = 128. On both inference
# paths the gate is a column view of the in_proj output (gdn.py _split_projection), so its token
# stride is the projection width.
_KEY_HEADS, _VALUE_HEADS, _HEAD_DIM = 16, 32, 128
_QK_DIM, _V_DIM = _KEY_HEADS * _HEAD_DIM, _VALUE_HEADS * _HEAD_DIM
# q, k and v; z (the gate); beta; alpha
_SPLIT = (2 * _QK_DIM + _V_DIM, _V_DIM, _VALUE_HEADS, _VALUE_HEADS)
_WIDTH = sum(_SPLIT)  # 12352


def test_output_norm_replays_past_int32_gate_offsets():
    """Forward replay at 173858 tokens, where the gate's offsets pass 2**31 elements.

    The last token's gate offsets reach (173858 - 1) * 12352 + 32 * 128 - 1 = 2147485759, which
    the kernel forms in int64; test_gated_norm_int64_offsets.py checks the values. About 14 GiB.
    """
    seeded()
    tokens = 173858
    projected = torch.randn((1, tokens, _WIDTH), device="cuda", dtype=torch.bfloat16)
    _, gate, _, _ = torch.split(projected, _SPLIT, dim=-1)
    gate = gate.reshape(1, tokens, _VALUE_HEADS, _HEAD_DIM)
    assert gate.stride() == (tokens * _WIDTH, _WIDTH, _HEAD_DIM, 1)
    assert (tokens - 1) * _WIDTH + _V_DIM - 1 > 2**31 - 1
    x = torch.randn((1, tokens, _VALUE_HEADS, _HEAD_DIM), device="cuda", dtype=torch.bfloat16)
    weight = (1 + 0.1 * torch.randn(_HEAD_DIM, device="cuda")).to(torch.bfloat16)

    def forward(x, gate):
        return fused_gated_norm.fused_gated_norm(x, gate, weight, 1e-6)

    assert_replays_bit_exact(
        forward,
        (x, gate),
        backward=False,
        contention=True,
        what="GDN output RMSNorm/SiLU past int32 gate offsets",
    )
