# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the Kimi K3 bridge's KDA dispatch (``megatron/bridge/models/kimi/kimi_k3_ops.py``).

``kimi_k3_ops.kda`` runs FLA's ``chunk_kda`` with q/k L2 normalization and the gate computed
in the kernel, the safe gate with K3's lower bound and the transposed state layout. Packed
sequences pass ``cu_seqlens``. On Hopper it first drops one config from the autotuner of
``chunk_kda_bwd_kernel_wy_dqkg_fused``. The forward output and the gradients of every input
are replayed on identical inputs, for a padded batch and for packed sequences.
"""

import pytest
import torch
import torch.nn.functional as F

from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytest.importorskip("fla", reason="Kimi K3 KDA needs flash-linear-attention")

from megatron.bridge.models.kimi.kimi_k3_ops import kda  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# Kimi K3's KDA head width and gate lower bound, with fewer heads than its 96.
_HEADS = 4
_HEAD_DIM = 128
_GATE_LOWER_BOUND = -5.0
# Sequence lengths that end inside a 64-token chunk.
_PACKED_LENGTHS = (137, 400, 487)


def _kda_inputs(batch: int, tokens: int) -> dict[str, torch.Tensor]:
    """KDA inputs with the shapes and dtypes that ``KimiK3Attention`` passes to ``kda``."""
    seeded(1234)
    shape = (batch, tokens, _HEADS, _HEAD_DIM)

    def leaf(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().requires_grad_()

    return {
        # q, k and v leave the SiLU short convolutions in BF16.
        "q": leaf(F.silu(torch.randn(shape, device="cuda")).to(torch.bfloat16)),
        "k": leaf(F.silu(torch.randn(shape, device="cuda")).to(torch.bfloat16)),
        "v": leaf(F.silu(torch.randn(shape, device="cuda")).to(torch.bfloat16)),
        # The forget-gate projection, which the kernel turns into the gate.
        "g": leaf(torch.randn(shape, device="cuda").to(torch.bfloat16)),
        # sigmoid(b_proj(x)) in FP32.
        "beta": leaf(torch.randn(batch, tokens, _HEADS, device="cuda").sigmoid()),
        # The FP32 A_log and dt_bias parameters.
        "a_log": leaf(torch.empty(_HEADS, device="cuda").uniform_(1.0, 16.0).log()),
        "dt_bias": leaf(0.5 * torch.randn(_HEADS * _HEAD_DIM, device="cuda")),
    }


@pytest.mark.parametrize("packed", [False, True], ids=["batched", "packed"])
def test_kimi_k3_kda_replays(packed):
    if packed:
        batch, tokens = 1, sum(_PACKED_LENGTHS)
        lengths = torch.tensor((0, *_PACKED_LENGTHS), device="cuda")
        # MCore's PackedSeqParams carries int32 offsets.
        cu_seqlens = lengths.cumsum(0).to(torch.int32)
    else:
        batch, tokens, cu_seqlens = 2, 512, None

    def run(q, k, v, g, beta, a_log, dt_bias):
        return kda(q, k, v, g, beta, a_log, dt_bias, _GATE_LOWER_BOUND, cu_seqlens=cu_seqlens)

    out, grads = assert_replays_bit_exact(
        run,
        _kda_inputs(batch, tokens),
        replays=4,
        what=f"Kimi K3 chunk_kda ({'packed' if packed else 'batched'})",
    )
    assert out["out"].shape == (batch, tokens, _HEADS, _HEAD_DIM)
    assert sorted(grads) == sorted(
        f"in.{name}" for name in ("q", "k", "v", "g", "beta", "a_log", "dt_bias")
    )
    assert all(torch.isfinite(t).all() for t in (*out.values(), *grads.values()))
