# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of MiniMax-M3's vision attention.

``MiniMaxM3VisionAttention`` (``modeling_minimax_m3_vl/model.py``) calls
``F.scaled_dot_product_attention`` once per image or video segment, which PyTorch dispatches to
its flash or memory-efficient kernels. Shapes follow the MiniMax-M3 release's vision tower: width
1280 with 16 heads of width 80, 3D rotary embeddings with base 10000, and 2x2 spatial merging.
"""

import contextlib

import pytest
import torch

from megatron.bridge.models.minimax_m3.modeling_minimax_m3_vl.model import (
    MiniMaxM3Vision3DRotaryEmbedding,
    MiniMaxM3VisionAttention,
)
from tests.unit_tests.determinism.kernels.harness import assert_module_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

WIDTH, HEADS, ROPE_THETA, SPATIAL_MERGE_SIZE = 1280, 16, 10000.0, 2
# (frames, height, width) patch grids of two images and a two-frame video segment.
GRIDS = ((1, 32, 32), (1, 24, 40), (2, 16, 16))


@contextlib.contextmanager
def _deterministic_mode():
    """``torch.use_deterministic_algorithms(True)``, as ``--deterministic-mode`` sets it.

    Non-deterministic kernels raise errors, not warnings.
    """
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def test_vision_attention_replay():
    """Attention within each image and video segment, with the input and parameter gradients."""
    seeded()
    attention = (
        MiniMaxM3VisionAttention({"hidden_size": WIDTH, "num_attention_heads": HEADS})
        .cuda()
        .bfloat16()
    )
    grid_thw = torch.tensor(GRIDS)
    segment_lengths = grid_thw.prod(dim=-1).tolist()
    tokens = sum(segment_lengths)
    hidden = torch.randn(1, tokens, WIDTH, device="cuda").bfloat16().requires_grad_()
    rotary = MiniMaxM3Vision3DRotaryEmbedding(
        WIDTH // HEADS, theta=ROPE_THETA, spatial_merge_size=SPATIAL_MERGE_SIZE
    )
    position_embeddings = rotary(grid_thw, device=hidden.device, dtype=hidden.dtype)

    with _deterministic_mode():
        _, grads = assert_module_replays_bit_exact(
            attention,
            {
                "hidden_states": hidden,
                "position_embeddings": position_embeddings,
                "segment_lengths": segment_lengths,
            },
            grad_output=torch.randn(1, tokens, WIDTH, device="cuda").bfloat16(),
            contention=True,
            what="vision attention",
        )
    # Four projections with weights and biases, and the input.
    assert len(grads) == 9
