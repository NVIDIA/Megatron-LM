# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replay seeded CUDA draws under changing batch layouts."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference.sampling.request_seed_noise import (
    _request_seed_noise_kernel,
    fill_request_seed_noise,
)
from megatron.core.inference.sampling.torch_sampling import TorchSampling
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact

pytestmark = pytest.mark.single_rank


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_request_noise_replays_and_preserves_logical_coordinates():
    seeds = [0, 1 << 32, (1 << 63) - 1, None, 123]
    positions = [(1 << 32) + 19, 19, 20, 0, 19]

    def noise():
        result = torch.full((5, 4099), -1.0, device="cuda")
        fill_request_seed_noise(result, seeds, positions)
        return result

    reference, _ = assert_replays_bit_exact(
        noise, (), backward=False, contention=True, what="request_seed_noise"
    )
    full = reference["out"]
    assert torch.equal(full[3], torch.full_like(full[3], -1.0))
    metadata = torch.tensor(
        [[-1 if seed is None else seed for seed in seeds], positions],
        dtype=torch.int64,
        device="cuda",
    )
    # Changing launch tiling must not reassign logical RNG coordinates.
    for block in (256, 2048):
        retiled = torch.full_like(full, -1.0)
        _request_seed_noise_kernel[(5, (4099 + block - 1) // block)](
            retiled, metadata[0], metadata[1], 4099, False, block
        )
        assert torch.equal(full, retiled)
    for row in (0, 1, 2, 4):
        # Exercise the scalar-seed specialization and the masked last tile.
        alone = torch.empty((1, 4099), device="cuda")
        fill_request_seed_noise(alone, [seeds[row]], [positions[row]])
        assert torch.equal(full[row], alone[0])
    assert torch.isfinite(full).all()
    assert (full[[0, 1, 2, 4]] > 0).all()
    # High seed/position bits must not silently alias low-bit coordinates.
    changed = torch.empty((5, 4099), device="cuda")
    fill_request_seed_noise(changed, [0, 0, 0, None, 123], [19] * 5)
    for row in (0, 1, 2):
        assert not torch.equal(full[row], changed[row])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_uniform_greedy_rows_ignore_request_seeds():
    """An all-greedy batch takes per-row argmax, seeded or not, and never draws from the RNG.

    Only `is_greedy` decides: the rows' temperature, top-k and top-p do not matter.
    """
    count = 4
    context = SimpleNamespace(
        total_request_count=count,
        paused_request_count=0,
        config=SimpleNamespace(num_speculative_tokens=0),
        active_request_metadata={
            "seed": torch.tensor([7, -1, (1 << 63) - 1, 0], dtype=torch.int64),
            "temperature": torch.tensor([0.5, 1.0, 2.0, 1.0]),
            "top_k": torch.tensor([1, 0, 50, 1], dtype=torch.int32),
            "top_p": torch.tensor([0.0, 0.9, 0.0, 0.5]),
            "is_greedy": torch.ones(count, dtype=torch.bool),
        },
        get_active_sequence_lengths=lambda: torch.tensor([3, 5, 8, 13]),
    )
    sampling = TorchSampling(torch.Generator(device="cuda").manual_seed(3), 4099)
    logits = torch.randn(
        6, 4099, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1)
    )
    gather = torch.tensor([5, 0, 3, 1], device="cuda")
    rng_before = sampling._rng.get_state().clone()

    def sample(logits, gather):
        return sampling.sample_kernel(
            logits, count, context, no_top_k=False, no_top_p=False, gather_indices=gather
        )

    reference, _ = assert_replays_bit_exact(
        sample, (logits, gather), backward=False, contention=True, what="uniform_greedy_sampling"
    )
    assert torch.equal(reference["out"], logits[gather].argmax(dim=-1))
    assert torch.equal(rng_before, sampling._rng.get_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_seeded_top_k_top_p_rows_replay_and_ignore_batch_layout():
    """Seeded rows with both top-k and top-p, on bf16 logits scaled in fp32, replay bit-exact
    and draw the same token alone as in their batch."""
    vocab_size = 4099
    seeds = torch.tensor([11, 12, (1 << 63) - 1, 0], dtype=torch.int64)

    def context(rows):
        return SimpleNamespace(
            total_request_count=len(rows),
            paused_request_count=0,
            config=SimpleNamespace(num_speculative_tokens=0),
            active_request_metadata={
                "seed": seeds[rows],
                "temperature": torch.full((len(rows),), 0.7),
                "top_k": torch.full((len(rows),), 50, dtype=torch.int32),
                "top_p": torch.full((len(rows),), 0.9),
                "is_greedy": torch.zeros(len(rows), dtype=torch.bool),
            },
            get_active_sequence_lengths=lambda: torch.full((len(rows),), 19),
        )

    sampling = TorchSampling(torch.Generator(device="cuda").manual_seed(3), vocab_size)
    generator = torch.Generator(device="cuda").manual_seed(1)
    logits = (4 * torch.randn(4, vocab_size, device="cuda", generator=generator)).bfloat16()

    def sample(logits):
        return sampling.sample_kernel(
            logits, 4, context([0, 1, 2, 3]), no_top_k=False, no_top_p=False
        )

    reference, _ = assert_replays_bit_exact(
        sample, (logits,), backward=False, contention=True, what="seeded_top_k_top_p_sampling"
    )
    for row in range(4):
        alone = sampling.sample_kernel(
            logits[row : row + 1], 1, context([row]), no_top_k=False, no_top_p=False
        )
        assert torch.equal(alone, reference["out"][row : row + 1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_seeded_temperature_top_p_buckets_replay_and_ignore_batch_permutation(dtype):
    """Seeded rows across two temperature/top-p buckets replay bit-exact in FP32 for all dtypes
    and produce identical per-request tokens under batch permutation without drawing the shared RNG.
    """
    vocab_size = 4099
    count = 6
    seeds = torch.tensor([11, 12, (1 << 63) - 1, 0, 42, 99], dtype=torch.int64)
    temperatures = torch.tensor([0.1, 0.1, 0.1, 0.7, 0.7, 0.7])
    top_ps = torch.tensor([0.9, 0.9, 0.9, 0.85, 0.85, 0.85])
    seq_lens = torch.tensor([3, 5, 8, 13, 21, 34])

    def make_context(order):
        idx = list(order)
        return SimpleNamespace(
            total_request_count=len(idx),
            paused_request_count=0,
            config=SimpleNamespace(num_speculative_tokens=0),
            active_request_metadata={
                "seed": seeds[idx],
                "temperature": temperatures[idx],
                "top_k": torch.zeros(len(idx), dtype=torch.int32),
                "top_p": top_ps[idx],
                "is_greedy": torch.zeros(len(idx), dtype=torch.bool),
            },
            get_active_sequence_lengths=lambda: seq_lens[idx],
        )

    sampling = TorchSampling(torch.Generator(device="cuda").manual_seed(3), vocab_size)
    generator = torch.Generator(device="cuda").manual_seed(1)
    logits = (4 * torch.randn(count, vocab_size, device="cuda", generator=generator)).to(dtype)
    rng_before = sampling._rng.get_state().clone()

    def sample(batch_logits):
        return sampling.sample_kernel(
            batch_logits, count, make_context(range(count)), no_top_k=True, no_top_p=False
        )

    reference, _ = assert_replays_bit_exact(
        sample,
        (logits,),
        backward=False,
        contention=True,
        what=f"seeded_temperature_top_p_{dtype}",
    )
    assert torch.equal(rng_before, sampling._rng.get_state())

    perm = [4, 1, 5, 0, 3, 2]
    permuted = sampling.sample_kernel(
        logits[perm], count, make_context(perm), no_top_k=True, no_top_p=False
    )
    assert torch.equal(permuted, reference["out"][perm])
    assert torch.equal(rng_before, sampling._rng.get_state())
