# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""preserve_rng_state restores every training RNG stream without training-loop setup."""

import random

import numpy as np
import pytest
import torch

from megatron.core import tensor_parallel
from megatron.core.tensor_parallel.random import initialize_rng_tracker
from megatron.core.utils import is_te_min_version
from megatron.training.utils.rng import preserve_rng_state

try:
    import transformer_engine  # noqa: F401

    HAVE_TE = is_te_min_version("1.5.0")
except ImportError:
    HAVE_TE = False

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

TRACKERS = {
    "megatron": dict(te_rng_tracker=False, use_cudagraphable_rng=False),
    "graph_safe": dict(te_rng_tracker=False, use_cudagraphable_rng=True),
    "transformer_engine": pytest.param(
        dict(te_rng_tracker=True, use_cudagraphable_rng=False),
        marks=pytest.mark.skipif(not HAVE_TE, reason="needs Transformer Engine >= 1.5"),
    ),
}


@pytest.fixture(params=TRACKERS.values(), ids=TRACKERS.keys())
def seed_all(request):
    def seed():
        random.seed(1)
        np.random.seed(2)
        torch.manual_seed(3)
        tensor_parallel.model_parallel_cuda_manual_seed(
            4,
            tp_rank=0,
            ep_rank=0,
            etp_rank=0,
            gtp_remat_rank=0,
            egtp_remat_rank=0,
            gtp_remat_world_size=1,
            egtp_remat_world_size=1,
            force_reset_rng=True,
            **request.param,
        )

    seed()
    yield seed
    initialize_rng_tracker(force_reset=True)


def _draw():
    draws = [
        random.random(),
        np.random.rand(),
        torch.rand(1).item(),
        torch.rand(1, device="cuda").item(),
    ]
    tracker = tensor_parallel.get_cuda_rng_tracker()
    for name in sorted(tracker.get_states()):
        with tracker.fork(name):
            draws.append(torch.rand(1, device="cuda").item())
    return draws


def test_a_warmup_does_not_change_later_draws(seed_all):
    expected = _draw()
    seed_all()
    live_states = tensor_parallel.get_cuda_rng_tracker().get_states()

    with preserve_rng_state():
        assert _draw() == expected

    for name, state in tensor_parallel.get_cuda_rng_tracker().get_states().items():
        if isinstance(state, torch.Generator):
            assert state is live_states[name]
    assert _draw() == expected


def test_a_failed_warmup_does_not_change_later_draws(seed_all):
    expected = _draw()
    seed_all()

    with pytest.raises(RuntimeError, match="warmup failed"):
        with preserve_rng_state():
            _draw()
            raise RuntimeError("warmup failed")

    assert _draw() == expected


def test_a_warmup_inside_a_tracker_fork_does_not_change_later_draws(seed_all):
    tracker = tensor_parallel.get_cuda_rng_tracker()
    with tracker.fork():
        expected = [torch.rand(1, device="cuda").item() for _ in range(2)]
    seed_all()

    tracker = tensor_parallel.get_cuda_rng_tracker()
    with tracker.fork():
        with preserve_rng_state():
            _draw()
            torch.rand(1, device="cuda")
        assert [torch.rand(1, device="cuda").item() for _ in range(2)] == expected


def test_tracker_states_added_by_a_warmup_are_dropped(seed_all):
    tracker = tensor_parallel.get_cuda_rng_tracker()
    names = set(tracker.get_states())

    with preserve_rng_state():
        tracker.add("warmup-rng", 999)

    assert set(tracker.get_states()) == names
    tracker.add("warmup-rng", 999)


def test_an_uninitialized_tracker_stays_uninitialized():
    initialize_rng_tracker(force_reset=True)
    tracker = tensor_parallel.get_cuda_rng_tracker()
    try:
        with preserve_rng_state():
            tracker.add("warmup-rng", 999)

        assert not tracker.is_initialized()
        assert tracker.get_states() == {}
    finally:
        initialize_rng_tracker(force_reset=True)
