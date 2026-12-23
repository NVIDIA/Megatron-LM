# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""RNG helpers for training loops."""

import contextlib
import random
from typing import Iterator

import numpy as np
import torch

from megatron.core.tensor_parallel import convert_cuda_rng_state
from megatron.core.tensor_parallel import random as tp_random


@contextlib.contextmanager
def preserve_rng_state() -> Iterator[None]:
    """Leave every training RNG stream as it was on entry, even if the block raises.

    Covers Python ``random``, NumPy, the Torch CPU generator, the current CUDA device's
    generator, and the CUDA RNG tracker: which tracker is installed (or that none is yet), its
    named states, seeds, initialization and active fork. Use it around work that must not
    perturb training randomness, such as warmups after an RNG restore. It needs no
    training-loop initialization.

    Graph-safe tracker states are live generators that captured CUDA graphs may reference,
    so they are rewound in place instead of replaced.
    """
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    installed = (tp_random._CUDA_RNG_STATE_TRACKER, tp_random._CUDA_RNG_STATE_TRACKER_INITIALIZED)
    tracker = installed[0]
    tracker_initialized = tracker is not None and tracker.is_initialized()
    if tracker_initialized:
        tracker_states = tracker.get_states()
        tracker_contents = {
            name: convert_cuda_rng_state(state).clone() for name, state in tracker_states.items()
        }
        tracker_seeds = set(getattr(tracker, "seeds_", ()))
        tracker_current = getattr(tracker, "_current_state_name", None)
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []

    with torch.random.fork_rng(devices=devices):
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            tp_random._CUDA_RNG_STATE_TRACKER, tp_random._CUDA_RNG_STATE_TRACKER_INITIALIZED = (
                installed
            )
            if tracker is not None and not tracker_initialized:
                tracker.reset()
            elif tracker_initialized:
                for name, state in tracker_states.items():
                    if isinstance(state, torch.Generator):
                        state.set_state(tracker_contents[name])
                    else:
                        tracker_states[name] = tracker_contents[name]
                tracker.set_states(tracker_states)
                if hasattr(tracker, "seeds_"):
                    tracker.seeds_ = tracker_seeds
                if tracker_current is not None:
                    tracker._current_state_name = tracker_current
