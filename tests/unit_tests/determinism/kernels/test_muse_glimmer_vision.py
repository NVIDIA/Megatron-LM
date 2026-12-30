# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of Muse Glimmer's vision patch embedder.

The embedder adds a learned position table (``nn.Embedding``) read through half-pixel bilinear
interpolation: each patch gathers four table rows, and a grid larger than the table, the
frames of a video and neighbouring patches all read the same rows, so embedding backward
accumulates repeated indices into the table's gradient. Shapes follow Muse-Glimmer-30B's
vision tower: width 1536, a 32 x 32 table and 14-pixel patches over 2 frames.
"""

import contextlib

import pytest
import torch

from megatron.bridge.models.muse.muse_glimmer.modeling.model import MuseGlimmerVisionPatchEmbedder
from megatron.bridge.models.muse.muse_glimmer.muse_glimmer_config import (
    MuseGlimmerVisionModelConfig,
)
from tests.unit_tests.determinism.kernels.harness import assert_module_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@contextlib.contextmanager
def _deterministic_mode():
    """``torch.use_deterministic_algorithms(True)`` as ``--deterministic-mode`` sets it (errors, not warnings)."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.mark.parametrize("deterministic", [False, True], ids=("default", "deterministic_mode"))
@pytest.mark.parametrize("use_ij", [True, False], ids=("ij", "xy"))
def test_patch_embedder_replay(deterministic: bool, use_ij: bool) -> None:
    """Outputs and the patch-projection and position-table gradients, for images and a video."""
    seeded()
    config = MuseGlimmerVisionModelConfig(use_ij_pos_encoding=use_ij)
    embedder = MuseGlimmerVisionPatchEmbedder(config).cuda().bfloat16()
    # (frames, height, width) in patches: an image larger than the table, a smaller one, and a
    # two-frame video whose frames read the same rows.
    grid_thw = torch.tensor([[1, 48, 64], [1, 16, 20], [2, 32, 32]], device="cuda")
    tokens = int(grid_thw.prod(dim=-1).sum())
    patch_dim = config.patch_temporal * 3 * config.patch_size**2
    pixels = torch.randn(tokens, patch_dim, device="cuda").bfloat16()

    with _deterministic_mode() if deterministic else contextlib.nullcontext():
        _, grads = assert_module_replays_bit_exact(
            embedder,
            (pixels, grid_thw),
            grad_output=torch.randn(tokens, config.hidden_size, device="cuda").bfloat16(),
            contention=True,
            what="Muse Glimmer vision patch embedder",
        )
    assert set(grads) == {"chunk0.patch_embedding.weight", "chunk0.position_embedding_table.weight"}
    # Every table row is read, most of them by several patches.
    assert bool(grads["chunk0.position_embedding_table.weight"].abs().sum(dim=-1).gt(0).all())
