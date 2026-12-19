# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact determinism replay for MemT-1.0-Pro Triton WY scan kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from megatron.bridge.models.memt.modeling.kernels.triton_scan import (
    memt_memory_scan_triton,
    triton_available,
)
from megatron.bridge.models.memt.modeling.layout import build_fixed_token_layout
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(
    not triton_available(torch.device("cuda") if torch.cuda.is_available() else None),
    reason="requires CUDA + Triton",
)


@pytest.mark.parametrize("stable_mode", [True, False], ids=["stable_gdn2", "gdn2"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_memt_triton_scan_bit_exact_replay(stable_mode: bool, dtype: torch.dtype):
    """Triton WY forward and backward kernels replay bit-exactly under GPU stream contention."""
    device = torch.device("cuda")
    head_dim = 64
    num_q_heads = 4
    num_kv_heads = 2
    sample_offsets = torch.tensor([0, 192, 320, 448], dtype=torch.int32, device=device)
    layout = build_fixed_token_layout(sample_offsets, chunk_tokens=64, device=device)
    total_tokens = layout.total_tokens

    seeded(42)
    q = F.normalize(
        torch.randn(1, total_tokens, num_q_heads, head_dim, device=device, dtype=dtype), dim=-1
    ).requires_grad_(True)
    k = F.normalize(
        torch.randn(1, total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype), dim=-1
    ).requires_grad_(True)
    v = (
        torch.randn(1, total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype) * 0.25
    ).requires_grad_(True)
    g = (
        -0.01
        * F.softplus(
            torch.randn(1, total_tokens, num_kv_heads, head_dim, device=device, dtype=torch.float32)
        )
    ).requires_grad_(True)
    w = torch.sigmoid(
        torch.randn(1, total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)
    ).requires_grad_(True)
    m0 = (
        torch.randn(3, num_kv_heads, head_dim, head_dim, device=device, dtype=torch.float32) * 0.1
    ).requires_grad_(True)

    inputs: dict[str, torch.Tensor] = {"q": q, "k": k, "v": v, "g": g, "w": w, "m0": m0}
    if not stable_mode:
        inputs["b"] = torch.sigmoid(
            torch.randn(1, total_tokens, num_kv_heads, head_dim, device=device, dtype=dtype)
        ).requires_grad_(True)

    def _fn(**tensors: torch.Tensor) -> dict[str, torch.Tensor]:
        out, fin = memt_memory_scan_triton(
            tensors["q"],
            tensors["k"],
            tensors["v"],
            tensors["g"],
            tensors.get("b"),
            tensors["w"],
            sample_offsets=layout.sample_offsets,
            turn_offsets=layout.turn_offsets,
            commit_mask=layout.commit_mask,
            scale=head_dim**-0.5,
            initial_state=tensors["m0"],
            output_final_state=True,
            sub_chunk_size=32,
            precision="tf32",
        )
        assert fin is not None
        return {"out": out, "fin": fin}

    grad_outputs = {
        "out": torch.randn(1, total_tokens, num_q_heads, head_dim, device=device, dtype=dtype),
        "fin": (
            torch.randn(3, num_kv_heads, head_dim, head_dim, device=device, dtype=torch.float32)
            * 0.1
        ),
    }

    _, grads = assert_replays_bit_exact(
        _fn,
        inputs,
        grad_outputs=grad_outputs,
        contention=True,
        what=f"MemT Triton WY scan (stable={stable_mode}, dtype={dtype})",
    )
    expected_keys = {f"in.{name}" for name in inputs}
    assert set(grads) == expected_keys
