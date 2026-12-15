# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fixtures for replaying inference collectives."""

import pytest
import torch


@pytest.fixture
def symmetric_inference_tp():
    """Run the co-resident TP path on two GPUs with its own scratch buffer."""
    from megatron.core import parallel_state
    from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
    from megatron.core.inference.thread_state import reset_thread_state, thread_state_scope
    from megatron.core.inference.utils import InferenceMode
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available() or Utils.world_size % 2 or Utils.world_size < 2:
        pytest.skip("requires a multiple of two GPUs")
    Utils.initialize_model_parallel(2, 1)
    state = object()
    try:
        group = parallel_state.get_tensor_model_parallel_group()
        with thread_state_scope(state), InferenceMode.active():
            buf = SymmetricMemoryManager.get_buffer("tp", process_group=group, size_mb=16)
            if not buf.has_multicast:
                pytest.skip(buf.init_failure_reason)
            SymmetricMemoryManager.set_decoupled_barriers(True)
            yield group
    finally:
        torch.cuda.synchronize()
        torch.distributed.barrier()
        reset_thread_state(state)
        Utils.destroy_model_parallel()
