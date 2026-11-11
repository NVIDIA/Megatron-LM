# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Shared cleanup and optional-backend guards for MFSDP v2 MCore tests."""

import torch
from torch.distributed.tensor.debug import _clear_sharding_prop_cache

from tests.unit_tests.test_utilities import Utils


def destroy_model_parallel():
    """Reset model-parallel state; distributed_setup owns process-group teardown."""
    # TODO(#7322): Remove this workaround when runtime parameters become local tensors.
    # Clear both sharding caches so a mid-test reinitialization binds parameters
    # to the new groups instead of reusing cached meshes through detach().
    _clear_sharding_prop_cache()
    Utils.destroy_model_parallel()


def require_canonical_grouped_glu(precision):
    """Skip canonical grouped-GLU tests on hardware or optional backends without support."""
    import pytest

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Canonical grouped GLU requires SM100/103.")
    cudnn = pytest.importorskip("cudnn")
    grouped_mlp = pytest.importorskip("transformer_engine.pytorch.ops.fused.grouped_mlp")
    supports = getattr(grouped_mlp, "_cudnn_frontend_supports_gate_then_up", None)
    if supports is None or not supports(precision):
        pytest.skip(f"Installed TE/cuDNN does not advertise canonical {precision} grouped GLU.")
    return cudnn
