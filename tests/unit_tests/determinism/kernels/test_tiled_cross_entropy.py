# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact tiled TP1 cross entropy and private-gradient cast under contention."""

import pytest
import torch

from megatron.core.fusions.fused_cross_entropy_triton import triton_cross_entropy
from megatron.core.fusions.owned_gradient_cast import private_cast_statistics
from megatron.core.tensor_parallel.layers import LinearWithGradAccumulationAndAsyncCommunication
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

REPLAYS = 4


@pytest.fixture(scope="module")
def tp_group():
    with Utils.interleaved_group(1) as group:
        yield group


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("inplace_backward", [False, True], ids=["preserve", "inplace"])
def test_tiled_cross_entropy_replays(tp_group, dtype, inplace_backward):
    generator = torch.Generator().manual_seed(2104 + Utils.rank)
    # 9001 columns span three 4096-wide vocabulary tiles and 57 rows leave a partial row tile.
    logits = torch.randn(19, 3, 9001, generator=generator).to("cuda", dtype)
    logits.requires_grad_(True)
    labels = torch.randint(9001, (19, 3), generator=generator).cuda()
    upstream = torch.randn(19, 3, generator=generator).cuda()

    def run(logits, labels):
        # The in-place backward overwrites the storage of its input: give it a private copy.
        owned = logits.clone() if inplace_backward else logits
        return triton_cross_entropy(owned, labels, tp_group, inplace_backward=inplace_backward)

    outputs, gradients = assert_replays_bit_exact(
        run,
        (logits, labels),
        grad_outputs={"out": upstream},
        replays=REPLAYS,
        contention=True,
        what=f"tiled CE[dtype={dtype},inplace_backward={inplace_backward}]",
    )
    loss = outputs["out"]
    assert loss.shape == labels.shape and loss.dtype == torch.float32
    assert gradients["in[0]"].shape == logits.shape and gradients["in[0]"].dtype == dtype


def test_private_gradient_cast_replays(tp_group, monkeypatch):
    """The output head packs the private FP32 loss gradient to BF16 in its own storage."""
    monkeypatch.setenv("MEGATRON_OWNED_LOGIT_GRAD_CAST", "1")
    generator = torch.Generator().manual_seed(191 + Utils.rank)
    hidden = torch.randn(17, 3, 128, generator=generator).to("cuda", torch.bfloat16)
    weight = torch.randn(4097, 128, generator=generator).to("cuda", torch.bfloat16)
    hidden.requires_grad_(True)
    weight.requires_grad_(True)
    labels = torch.randint(4097, (17, 3), generator=generator).cuda()
    upstream = torch.randn(17, 3, generator=generator).cuda()

    def run(hidden, weight, labels):
        logits = LinearWithGradAccumulationAndAsyncCommunication.apply(
            hidden, weight, None, False, False, False, None, 0, tp_group, 1, torch.float32
        )
        return triton_cross_entropy(logits, labels, tp_group, inplace_backward=True)

    casts = private_cast_statistics()["casts"]
    _, gradients = assert_replays_bit_exact(
        run,
        (hidden, weight, labels),
        grad_outputs={"out": upstream},
        replays=REPLAYS,
        contention=True,
        what="private FP32-to-BF16 loss gradient cast",
    )
    # Every replay packed the registered gradient; none fell back to an out-of-place cast.
    statistics = private_cast_statistics()
    assert statistics["casts"] - casts == REPLAYS, statistics
    assert statistics["pending_storages"] == 0, statistics
    assert gradients["in[0]"].shape == hidden.shape and gradients["in[0]"].dtype == hidden.dtype
    assert gradients["in[1]"].shape == weight.shape and gradients["in[1]"].dtype == weight.dtype
