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

"""Toy Ling 2.0 checkpoints: exact weight round trips and logits against saved reference values."""

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.bridge.bailing.test_bailing_moe2_bridge import (
    _AUTO_MAP,
    _checkpoint_tensor_shapes,
)
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def _toy_config(dtype: str, num_mtp_layers: int) -> PretrainedConfig:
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
            "torch_dtype": dtype,
        }
    )


def _toy_state_dict(config: PretrainedConfig, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Random weights under the released checkpoints' tensor names, MTP layers included.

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
            state[name] = noise.mul_(0.1).add_(1.0).to(dtype)
        else:
            state[name] = noise.mul_(0.05).to(dtype)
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
        config = _toy_config("bfloat16", num_mtp_layers)
        expected = _toy_state_dict(config, torch.bfloat16)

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


# Logits of the Hugging Face Ling 2.0 model for the FP32 toy checkpoint with one MTP layer and
# _INPUT_IDS: the values at _CHECKED_POSITIONS x _CHECKED_TOKENS, and the top token at each checked
# position, where the top two logits are at least 0.02 apart. They were computed on CPU with eager
# attention by the copy of the Hugging Face model classes that 4fe88395b added in
# megatron/bridge/models/bailing/modeling_bailing_moe_v2, for toy weights summing to _TOY_WEIGHT_SUM.
_TOY_WEIGHT_SUM = 1124.336
_INPUT_IDS = [(37 * i + 11) % 256 for i in range(24)]
_CHECKED_POSITIONS = (0, 1, 6, 12, 18, 23)
_CHECKED_TOKENS = (0, 64, 128, 192, 255)
_REFERENCE = {
    "logits": {
        "values": (
            (-0.196358, -0.619711, 0.217751, -0.008041, 0.267096),
            (0.158821, -0.820814, 0.169697, -0.041363, 0.221313),
            (0.701887, -0.383008, -0.035370, -0.518615, 0.004279),
            (0.580454, 0.044534, -0.012084, -0.422364, -0.330886),
            (0.600785, -0.078615, 0.018032, -0.287555, -0.304507),
            (0.372678, 0.040432, -0.202895, -0.623071, -0.248909),
        ),
        "top_tokens": (190, 190, 20, 13, 20, 173),
    },
    "mtp_logits": {
        "values": (
            (-0.451940, -0.578138, 0.170830, 0.010539, 0.029011),
            (-0.220262, -0.050498, -0.084560, -0.455596, 0.095752),
            (-0.725393, 0.176365, -0.321990, -0.193822, -0.112120),
            (-0.517560, -0.284156, 0.149831, -0.902763, -0.630470),
            (-0.509932, -0.378113, 0.523681, -0.089245, -0.568929),
            (-0.107194, -0.442667, -0.268295, 0.321571, -0.507143),
        ),
        "top_tokens": (55, 117, 55, 212, 42, 95),
    },
}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestBailingMoeV2ForwardMatchesReference:
    """FP32 logits of a toy checkpoint match saved Hugging Face logits, MTP head included.

    Two mappings that are swapped with each other still round-trip exactly; the logits catch them.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_logits_match_reference(self, tmp_path_dist_ckpt):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        config = _toy_config("float32", num_mtp_layers=1)
        state = _toy_state_dict(config, torch.float32)
        # CPUs differ in the last bits of these random weights, which moves their sum by about 5e-4.
        weight_sum = sum(tensor.double().sum() for tensor in state.values()).item()
        assert weight_sum == pytest.approx(
            _TOY_WEIGHT_SUM, abs=0.1
        ), "The saved logits are for other toy weights."
        input_ids = torch.tensor([_INPUT_IDS], device="cuda")

        with TempNamedDir(tmp_path_dist_ckpt / "bailing_forward") as hf_path:
            if torch.distributed.get_rank() == 0:
                save_file(state, hf_path / "model.safetensors")
            torch.distributed.barrier()
            pretrained = PreTrainedCausalLM(hf_path, torch_dtype=torch.float32)
            # The released config needs remote code; the toy sets the equivalent config directly.
            pretrained.config = config
            models = AutoBridge(pretrained).get_model(
                wrap_with_ddp=False, mixed_precision_wrapper=None
            )
            torch.distributed.barrier()
        model = models[0].eval()
        mtp_outputs = []
        model.mtp.register_forward_hook(lambda module, args, output: mtp_outputs.append(output))
        position_ids = torch.arange(input_ids.shape[1], device="cuda")[None]
        with torch.no_grad():
            logits = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
            # The MTP block returns the main and MTP hidden states stacked along the sequence.
            mtp_hidden = torch.chunk(mtp_outputs[0], 2, dim=0)[1]
            mtp_logits = model.output_layer(mtp_hidden)[0].transpose(0, 1)

        _assert_matches_reference(logits[0], _REFERENCE["logits"])
        _assert_matches_reference(mtp_logits[0], _REFERENCE["mtp_logits"])


def _assert_matches_reference(actual: torch.Tensor, reference: dict) -> None:
    """The checked logits agree to within 0.01, and the top tokens agree.

    FP32 matmuls may run in TF32 on the GPU, which moves these logits by up to about 2e-3. At
    each checked position the reference's top two logits are at least 0.02 apart.
    """
    rows = actual[list(_CHECKED_POSITIONS)]
    torch.testing.assert_close(
        rows[:, list(_CHECKED_TOKENS)].cpu(), torch.tensor(reference["values"]), rtol=0, atol=1e-2
    )
    assert rows.argmax(dim=-1).tolist() == list(reference["top_tokens"])
