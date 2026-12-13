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

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.common import te_layers
from megatron.bridge.models.common.te_layers import TERowParallelLinearLayerNorm
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.unit


def test_post_layernorm_uses_the_configured_epsilon(monkeypatch):
    captured = {}

    def fake_linear_init(self, input_size, output_size, *, config, **kwargs):
        torch.nn.Module.__init__(self)

    def fake_norm(config, hidden_size, eps=1e-5):
        captured.update(hidden_size=hidden_size, eps=eps)
        return torch.nn.Identity()

    monkeypatch.setattr(te_layers.TERowParallelLinear, "__init__", fake_linear_init)
    monkeypatch.setattr(te_layers, "TENorm", fake_norm)

    TERowParallelLinearLayerNorm(8, 16, config=SimpleNamespace(layernorm_epsilon=1e-6))

    assert captured == {"hidden_size": 16, "eps": 1e-6}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestTERowParallelLinearLayerNormOnGPU:
    def setup_method(self):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(0)

    def teardown_method(self):
        Utils.destroy_model_parallel()

    def test_post_layernorm_matches_rmsnorm_with_the_configured_epsilon(self):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=1,
            normalization="RMSNorm",
            layernorm_epsilon=1e-6,
        )
        layer = TERowParallelLinearLayerNorm(
            16,
            16,
            config=config,
            init_method=config.init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
        ).cuda()
        # At this magnitude the mean square (about 7e-6) is comparable to the epsilon, so the
        # two candidate epsilons give clearly different outputs.
        x = torch.linspace(1e-3, 4e-3, 16, device="cuda").reshape(1, 16)

        out = layer.post_layernorm(x)

        mean_square = x.pow(2).mean(-1, keepdim=True)
        torch.testing.assert_close(out, x * torch.rsqrt(mean_square + 1e-6))
        assert not torch.allclose(out, x * torch.rsqrt(mean_square + 1e-5))
