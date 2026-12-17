# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Bit-exact fused linear cross entropy loss, input and weight gradients under contention."""

import pytest
import torch

from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module", params=[1, 2], ids=["tp1", "tp2"])
def tp_group(request):
    size = request.param
    if Utils.world_size < size or Utils.world_size % size:
        pytest.skip(f"needs a world size divisible by TP={size}")
    with Utils.interleaved_group(size) as group:
        yield group


@pytest.mark.parametrize("sequence_parallel", [False, True], ids=["tp", "sp"])
def test_linear_cross_entropy_replays(tp_group, sequence_parallel, monkeypatch):
    from megatron.core.fusions.fused_linear_cross_entropy import linear_cross_entropy
    from megatron.core.fusions.linear_cross_entropy import generic

    if sequence_parallel and tp_group.size() == 1:
        pytest.skip("sequence parallelism needs TP > 1")
    # 8 token tiles in the forward; 8 vocabulary slices, each in 2 row blocks, in the backward
    monkeypatch.setattr(generic, "_TILE_ELEMENTS", 32 * 1024)
    group_index = Utils.rank % (Utils.world_size // tp_group.size())
    generator = torch.Generator().manual_seed(2026 + group_index)
    tokens = 256 // tp_group.size() if sequence_parallel else 256
    hidden = torch.randn(tokens, 256, generator=generator).to("cuda", torch.bfloat16)
    weight = torch.randn(1024, 256, generator=generator).to("cuda", torch.bfloat16)
    hidden.requires_grad_(True)
    weight.requires_grad_(True)
    labels = torch.randint(1024 * tp_group.size(), (256,), generator=generator).cuda()
    labels[::7] = -100

    def run(hidden, weight):
        return linear_cross_entropy(
            hidden, weight, labels, tp_group, reduction="none", sequence_parallel=sequence_parallel
        )

    assert_replays_bit_exact(
        run,
        (hidden, weight),
        contention=True,
        what=f"linear cross entropy[tp={tp_group.size()},sp={sequence_parallel}]",
    )
