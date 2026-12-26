# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact CuTe DSL cross-entropy loss and logits gradients under contention."""

import pytest
import torch

from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="needs an SM100+ GPU",
)


@pytest.fixture(scope="module", params=[1, 2, 4], ids=["tp1", "tp2", "tp4"])
def tp_group(request):
    size = request.param
    if Utils.world_size < size or Utils.world_size % size:
        pytest.skip(f"needs a world size divisible by TP={size}")
    with Utils.interleaved_group(size) as group:
        yield group


def test_cute_dsl_cross_entropy_replays(tp_group):
    pytest.importorskip("cutlass.experimental.primitives")
    from megatron.core.ops.loss.cute_dsl_cross_entropy import cute_dsl_cross_entropy

    generator = torch.Generator().manual_seed(
        1912 + Utils.rank % (Utils.world_size // tp_group.size())
    )
    logits = torch.randn(1024, 4, 1028, generator=generator).cuda().requires_grad_(True)
    labels = torch.randint(1028 * tp_group.size(), (1024, 4), generator=generator).cuda()
    upstream = torch.randn(4, 1024, generator=generator).cuda().t()

    def run(logits, labels):
        # The backward writes the gradient over its input, so each replay gets a copy.
        return cute_dsl_cross_entropy(logits * 1, labels, tp_group)

    outputs, gradients = assert_replays_bit_exact(
        run,
        (logits, labels),
        grad_outputs={"out": upstream},
        replays=4,
        contention=True,
        what=f"CuTe DSL CE[tp={tp_group.size()}]",
    )
    assert outputs["out"].shape == labels.shape and outputs["out"].dtype == torch.float32
    assert gradients["in[0]"].shape == logits.shape
