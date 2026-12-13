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

from megatron.bridge.models.common import layers
from megatron.bridge.models.common.layers import LinearForLastLayer, TERowParallelLinearLayerNorm
from megatron.core.distributed.finalize_model_grads import (
    _allreduce_non_tensor_model_parallel_grads,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("output_in_fp32", [False, True])
def test_final_projection_values_and_gradients(output_in_fp32):
    head = LinearForLastLayer(
        2, 1, sequence_parallel=False, bias=True, output_in_fp32=output_in_fp32
    ).to(torch.bfloat16)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[2.0, -1.0]]))
        head.bias.fill_(0.5)
    inputs = torch.tensor([[1.0, 3.0], [4.0, 2.0]], dtype=torch.bfloat16, requires_grad=True)

    output, bias = head(inputs, weight=None, runtime_gather_output=True)

    assert bias is None
    assert output.dtype == (torch.float32 if output_in_fp32 else torch.bfloat16)
    torch.testing.assert_close(output.float(), torch.tensor([[-0.5], [6.5]]))
    output.sum().backward()
    torch.testing.assert_close(inputs.grad.float(), torch.tensor([[2.0, -1.0], [2.0, -1.0]]))
    torch.testing.assert_close(head.weight.grad.float(), torch.tensor([[5.0, 5.0]]))
    torch.testing.assert_close(head.bias.grad.float(), torch.tensor([2.0]))


def test_final_projection_initializes_after_meta_materialization():
    with torch.device("meta"):
        head = LinearForLastLayer(
            2,
            1,
            sequence_parallel=False,
            bias=True,
            init_method=lambda weight: torch.nn.init.constant_(weight, 0.25),
        )
    head.to_empty(device="cpu")
    head.reset_parameters()

    output, _ = head(torch.tensor([[2.0, 6.0]]))
    torch.testing.assert_close(output, torch.tensor([[2.0]]))
    with torch.no_grad():
        head.weight.fill_(0.75)
        head.bias.fill_(-0.5)
    head.perform_initialization = False
    head.reset_parameters()
    torch.testing.assert_close(head.weight, torch.full((1, 2), 0.75), rtol=0, atol=0)
    torch.testing.assert_close(head.bias, torch.full((1,), -0.5), rtol=0, atol=0)


def test_final_projection_sequence_gather_uses_explicit_group(monkeypatch):
    group = object()
    head = LinearForLastLayer(2, 1, sequence_parallel=True, bias=True, tp_group=group)
    with torch.no_grad():
        head.weight.fill_(1)
        head.bias.zero_()

    def gather(local, *, tensor_parallel_output_grad, group):
        assert tensor_parallel_output_grad is False
        assert group is head.tp_group
        return torch.cat([local, local + 10], dim=0)

    monkeypatch.setattr(layers.tensor_parallel, "gather_from_sequence_parallel_region", gather)
    output, _ = head(torch.tensor([[2.0, 3.0]]))
    torch.testing.assert_close(output, torch.tensor([[5.0], [15.0]]))
    assert head.weight.sequence_parallel and head.bias.sequence_parallel


def test_final_projection_accepts_gpt_postprocess_arguments():
    model = GPTModel.__new__(GPTModel)
    torch.nn.Module.__init__(model)
    model.config = TransformerConfig(num_layers=1, hidden_size=2, num_attention_heads=1)
    model.share_embeddings_and_output_weights = False
    model.post_process = True
    model.output_layer = LinearForLastLayer(2, 1, sequence_parallel=False).to(torch.bfloat16)
    with torch.no_grad():
        model.output_layer.weight.fill_(1)
    hidden = torch.tensor([[[2.0, 3.0]], [[4.0, 5.0]]], dtype=torch.bfloat16)

    logits = model._postprocess(
        hidden,
        input_ids=None,
        position_ids=None,
        labels=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
    )
    torch.testing.assert_close(logits, torch.tensor([[[5.0], [9.0]]]))
    explicit, _ = model.output_layer(hidden, output_dtype=torch.bfloat16)
    assert explicit.dtype == torch.bfloat16
    torch.testing.assert_close(explicit.float(), logits.transpose(0, 1))


@pytest.mark.parametrize("perform_initialization", [False, True])
def test_final_projection_materialization_preserves_gradient_reduction(
    monkeypatch, perform_initialization
):
    with torch.device("meta"):
        head = LinearForLastLayer(
            2, 1, sequence_parallel=True, bias=True, perform_initialization=perform_initialization
        )
    head.to_empty(device="cpu")
    assert head.weight.sequence_parallel and head.bias.sequence_parallel
    head.reset_parameters()
    head.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
    for param in head.parameters():
        param.main_grad = torch.ones_like(param)
    group = SimpleNamespace(size=lambda: 2)
    calls = []

    def all_reduce(tensor, *, op, group):
        assert op == torch.distributed.ReduceOp.SUM
        calls.append(group)
        # Simulate a peer whose three parameter gradients are each two.
        tensor.add_(torch.full((3,), 2.0))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    _allreduce_non_tensor_model_parallel_grads(
        [head], SimpleNamespace(sequence_parallel=True, qk_layernorm=False), tp_group=group
    )
    assert calls == [group]
    for param in head.parameters():
        torch.testing.assert_close(param.main_grad, torch.full_like(param, 3.0))


def test_post_layernorm_uses_the_configured_epsilon(monkeypatch):
    captured = {}

    def fake_linear_init(self, input_size, output_size, *, config, **kwargs):
        torch.nn.Module.__init__(self)

    def fake_norm(config, hidden_size, eps=1e-5):
        captured.update(hidden_size=hidden_size, eps=eps)
        return torch.nn.Identity()

    monkeypatch.setattr(layers.TERowParallelLinear, "__init__", fake_linear_init)
    monkeypatch.setattr(layers, "TENorm", fake_norm)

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
