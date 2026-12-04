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

"""Toy Ling 2.0 checkpoints convert to Megatron and back exactly."""

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from tests.unit_tests.bridge.bailing.test_bailing_moe2_bridge import (
    _AUTO_MAP,
    _checkpoint_tensor_shapes,
)
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def _toy_config(num_mtp_layers: int) -> PretrainedConfig:
    """A four-layer toy with the released checkpoints' config fields.

    Like Ling 2.0, layer 0 is dense, RoPE rotates half of each head, routing picks 4 of 16
    experts within 2 of 4 groups scored by their top-2 experts, and MTP layer i is stored as
    decoder layer num_hidden_layers + i.
    """
    return PretrainedConfig(
        **{
            "architectures": ["BailingMoeV2ForCausalLM"],
            "auto_map": _AUTO_MAP,
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 32,
            "moe_shared_expert_intermediate_size": 32,
            "num_hidden_layers": 4,
            "first_k_dense_replace": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000,
            "rope_scaling": None,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "n_group": 4,
            "topk_group": 2,
            "num_shared_experts": 1,
            "routed_scaling_factor": 2.5,
            "score_function": "sigmoid",
            "router_dtype": "fp32",
            "moe_router_enable_expert_bias": True,
            "norm_topk_prob": True,
            "use_qk_norm": True,
            "use_qkv_bias": False,
            "use_bias": False,
            "hidden_act": "silu",
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "num_nextn_predict_layers": num_mtp_layers,
            "pad_token_id": 0,
            "eos_token_id": 1,
            "torch_dtype": "bfloat16",
        }
    )


def _toy_state_dict(config: PretrainedConfig) -> dict[str, torch.Tensor]:
    """Random BF16 weights under the released checkpoints' tensor names, MTP layers included.

    Norm weights vary around 1 so that a swapped norm mapping changes the weights, and the
    router's expert bias stays FP32 as in the released checkpoints.
    """
    generator = torch.Generator().manual_seed(1234)
    state = {}
    for name, shape in _checkpoint_tensor_shapes(config).items():
        noise = torch.randn(shape, generator=generator)
        if name.endswith("expert_bias"):
            state[name] = noise.mul_(0.1)
        elif name.endswith("norm.weight"):
            state[name] = noise.mul_(0.1).add_(1.0).to(torch.bfloat16)
        else:
            state[name] = noise.mul_(0.05).to(torch.bfloat16)
    return state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestBailingMoeV2WeightRoundTrip:
    """Toy checkpoints with the released layout convert to Megatron and back exactly.

    The model is built like the conversion CLI builds it, without the BF16 module wrapper, so the
    FP32 router expert bias keeps its source precision.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("num_mtp_layers", [1, 0], ids=("mtp", "no_mtp"))
    @pytest.mark.parametrize(
        "tensor_parallel_size,pipeline_parallel_size,expert_parallel_size",
        [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 1, 2)],
        ids=("tp1", "tp2", "pp2", "ep2", "tp2_ep2"),
    )
    def test_checkpoint_round_trips_exactly(
        self,
        tmp_path_dist_ckpt,
        num_mtp_layers,
        tensor_parallel_size,
        pipeline_parallel_size,
        expert_parallel_size,
    ):
        ranks = tensor_parallel_size * pipeline_parallel_size * expert_parallel_size
        if Utils.world_size % ranks:
            pytest.skip(f"Needs a multiple of {ranks} ranks.")
        Utils.initialize_model_parallel(
            tensor_parallel_size,
            pipeline_parallel_size,
            expert_model_parallel_size=expert_parallel_size,
        )
        config = _toy_config(num_mtp_layers)
        expected = _toy_state_dict(config)

        name = (
            f"bailing_round_trip_mtp{num_mtp_layers}_tp{tensor_parallel_size}"
            f"_pp{pipeline_parallel_size}_ep{expert_parallel_size}"
        )
        with TempNamedDir(tmp_path_dist_ckpt / name) as hf_path:
            if torch.distributed.get_rank() == 0:
                save_file(expected, hf_path / "model.safetensors")
            torch.distributed.barrier()
            pretrained = PreTrainedCausalLM(hf_path, torch_dtype=torch.bfloat16)
            # The released config needs remote code; the toy sets the equivalent config directly.
            pretrained.config = config
            bridge = AutoBridge(pretrained)
            model_config = bridge.get_model_config()
            model_config.tensor_model_parallel_size = tensor_parallel_size
            model_config.pipeline_model_parallel_size = pipeline_parallel_size
            model_config.expert_model_parallel_size = expert_parallel_size
            models = bridge.get_model(
                model_config, wrap_with_ddp=False, mixed_precision_wrapper=None
            )
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            assert tensor.dtype == expected[name].dtype, name
            assert torch.equal(tensor, expected[name]), name
