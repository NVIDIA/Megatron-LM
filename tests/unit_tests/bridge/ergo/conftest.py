# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fixtures for the Ergo tests: the toy checkpoint, HF references, bridges and one-rank state."""

import pytest
import torch

from tests.unit_tests.bridge.ergo import bridge_harness as bh
from tests.unit_tests.bridge.ergo import ergo_testing as et


def _world_size() -> int:
    import torch.distributed as dist

    from tests.unit_tests.test_utilities import Utils

    return dist.get_world_size() if dist.is_initialized() else Utils.world_size


@pytest.fixture(scope="session")
def default_hf_config():
    """transformers' full-size ``ErgoConfig`` defaults, read at run time."""
    return et.hf_config_from_dict(et.default_config_dict())


@pytest.fixture(scope="session")
def toy_config():
    et.skip_without_hf_ergo()
    return et.toy_config_dict()


@pytest.fixture(scope="session")
def toy_hf_config(toy_config):
    return et.hf_config_from_dict(toy_config)


@pytest.fixture(scope="session")
def toy_checkpoint(tmp_path_factory, toy_config):
    """A random Ergo checkpoint: raw names, FP32 norms, gates, router bias and embedding."""
    return et.write_toy_checkpoint(tmp_path_factory.mktemp("ergo_toy"), toy_config, seed=1234)


@pytest.fixture(scope="session")
def toy_tensors(toy_checkpoint):
    return et.read_checkpoint(toy_checkpoint)


@pytest.fixture(scope="session")
def hf_fp32(toy_checkpoint):
    return et.load_hf_reference(toy_checkpoint, torch.float32)


@pytest.fixture(scope="session")
def hf_bf16(toy_checkpoint):
    return et.load_hf_reference(toy_checkpoint, torch.bfloat16)


@pytest.fixture(scope="session")
def bridge_runtime():
    """``megatron.bridge.AutoBridge``; without Transformer Engine it skips on CPU, fails on CUDA."""
    et.import_transformer_engine_or_skip("Megatron Bridge")
    from megatron.bridge import AutoBridge

    return AutoBridge


@pytest.fixture(scope="session")
def toy_bridge(bridge_runtime, toy_checkpoint):
    return bridge_runtime.from_hf_pretrained(str(toy_checkpoint))


@pytest.fixture(scope="module")
def megatron_single_rank(bridge_runtime):
    """One-rank model-parallel state for a module, set up and torn down with ``Utils``."""
    from megatron.core import tensor_parallel
    from tests.unit_tests.test_utilities import Utils

    # AutoBridge writes HF files on global rank 0 only, so these models live in a one-rank world.
    if _world_size() != 1:
        pytest.skip(f"needs a one-rank world, got {_world_size()} ranks")
    # Utils clears NVTE_*_ATTN; keep the caller's values.
    with bh.isolated_attention_backend_env():
        Utils.initialize_model_parallel(1, 1)
    try:
        # Megatron-Core's GPU weight init forks the model-parallel CUDA RNG state created here.
        tensor_parallel.model_parallel_cuda_manual_seed(1234)
        yield
    finally:
        with bh.isolated_attention_backend_env():
            Utils.destroy_model_parallel()
