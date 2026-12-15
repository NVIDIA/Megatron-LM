# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""RNG helpers for training loops."""

import contextlib
import random
from typing import Iterator

import numpy as np
import torch

from megatron.core import tensor_parallel


@contextlib.contextmanager
def preserve_rng_state() -> Iterator[None]:
    """Leave every training RNG stream as it was on entry, even if the block raises.

    Covers Python ``random``, NumPy, the Torch CPU generator, the current CUDA device's
    generator, and the CUDA RNG tracker (its named states, seeds and initialization). Use it
    around work that must not perturb training randomness, such as warmups after an RNG
    restore. It needs no training-loop initialization.

    Graph-safe tracker states are live generators that captured CUDA graphs may reference,
    so they are rewound in place instead of replaced.
    """
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    tracker = tensor_parallel.get_cuda_rng_tracker()
    tracker_initialized = tracker.is_initialized()
    tracker_states = tracker.get_states()
    tracker_contents = {
        name: tensor_parallel.convert_cuda_rng_state(state).clone()
        for name, state in tracker_states.items()
    }
    tracker_seeds = set(getattr(tracker, "seeds_", ()))
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []

    with torch.random.fork_rng(devices=devices):
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            if not tracker_initialized:
                tracker.reset()
            else:
                for name, state in tracker_states.items():
                    if isinstance(state, torch.Generator):
                        state.set_state(tracker_contents[name])
                    else:
                        tracker_states[name] = tracker_contents[name]
                tracker.set_states(tracker_states)
                if hasattr(tracker, "seeds_"):
                    tracker.seeds_ = tracker_seeds
