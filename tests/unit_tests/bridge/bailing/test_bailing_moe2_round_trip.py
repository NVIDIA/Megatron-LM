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

"""Toy Ling 2.0 checkpoints: exact weight round trips and logits against the local HF model."""

import json
from unittest import mock

import pytest
import torch
from safetensors.torch import save_file

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.bailing.modeling_bailing_moe_v2 import modeling_bailing_moe_v2
from megatron.bridge.models.bailing.modeling_bailing_moe_v2.configuration_bailing_moe_v2 import (
    BailingMoeV2Config,
)
from megatron.bridge.models.bailing.modeling_bailing_moe_v2.modeling_bailing_moe_v2 import (
    BailingMoeV2ForCausalLM,
    BailingMoeV2RotaryEmbedding,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def _toy_config(dtype: str, num_mtp_layers: int) -> dict:
    """A four-layer toy with the released checkpoints' config fields.

    Like Ling 2.0, layer 0 is dense, RoPE rotates half of each head, routing picks 4 of 16
    experts within 2 of 4 groups scored by their top-2 experts, and MTP layer i is stored as
    decoder layer num_hidden_layers + i.
    """
    return {
        "architectures": ["BailingMoeV2ForCausalLM"],
        "model_type": "bailing_moe_v2",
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


def _toy_state_dict(config: dict, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Random weights under the local HF model's tensor names, MTP layers included.

    Norm weights vary around 1 so that a swapped norm mapping changes the weights, and the
    router's expert bias stays FP32 as in the released checkpoints.
    """
    values = {
        key: value
        for key, value in config.items()
        if key not in ("architectures", "model_type", "torch_dtype")
    }
    reference = BailingMoeV2ForCausalLM(BailingMoeV2Config(**values)).state_dict()
    generator = torch.Generator().manual_seed(1234)
    state = {}
    for name, tensor in reference.items():
        noise = torch.randn(tensor.shape, generator=generator)
        if name.endswith("expert_bias"):
            state[name] = noise.mul_(0.1)
        elif name.endswith("norm.weight"):
            state[name] = noise.mul_(0.1).add_(1.0).to(dtype)
        else:
            state[name] = noise.mul_(0.05).to(dtype)
    return state


def _write_checkpoint(path, config: dict, state: dict[str, torch.Tensor]) -> None:
    """Write the toy checkpoint on rank 0, then wait for it on every rank."""
    if torch.distributed.get_rank() == 0:
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps(config))
        save_file(state, path / "model.safetensors")
    torch.distributed.barrier()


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
            _write_checkpoint(hf_path, config, expected)
            bridge = AutoBridge.from_hf_pretrained(hf_path, torch_dtype=torch.bfloat16)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestBailingMoeV2ForwardMatchesTransformers:
    """FP32 logits of a toy checkpoint match the local HF model, MTP head included."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_logits_match_hf_model(self, tmp_path_dist_ckpt):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        config = _toy_config("float32", num_mtp_layers=1)
        input_ids = torch.randint(
            0, config["vocab_size"], (1, 24), generator=torch.Generator().manual_seed(7)
        ).cuda()
        with TempNamedDir(tmp_path_dist_ckpt / "bailing_forward") as hf_path:
            _write_checkpoint(hf_path, config, _toy_state_dict(config, torch.float32))
            hf_model = (
                BailingMoeV2ForCausalLM.from_pretrained(
                    hf_path, dtype=torch.float32, attn_implementation="eager"
                )
                .cuda()
                .eval()
            )
            # The released remote code rotates half of each head. Bridge's copy rotated every
            # channel on Transformers 5; the toy must tell the two apart.
            with mock.patch.object(
                modeling_bailing_moe_v2, "_partial_rotary_factor", return_value=1.0
            ):
                full_rope_model = (
                    BailingMoeV2ForCausalLM.from_pretrained(
                        hf_path, dtype=torch.float32, attn_implementation="eager"
                    )
                    .cuda()
                    .eval()
                )
            bridge = AutoBridge.from_hf_pretrained(hf_path, torch_dtype=torch.float32)
            models = bridge.get_model(wrap_with_ddp=False, mixed_precision_wrapper=None)
            torch.distributed.barrier()
        model = models[0].eval()
        mtp_outputs = []
        model.mtp.register_forward_hook(lambda module, args, output: mtp_outputs.append(output))
        position_ids = torch.arange(input_ids.shape[1], device="cuda")[None]
        with torch.no_grad():
            actual = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
            # The MTP block returns the main and MTP hidden states stacked along the sequence.
            mtp_hidden = torch.chunk(mtp_outputs[0], 2, dim=0)[1]
            actual_mtp = model.output_layer(mtp_hidden)[0].transpose(0, 1)
            expected = hf_model(input_ids=input_ids, use_cache=False)
            full_rope = full_rope_model(input_ids=input_ids, use_cache=False).logits

        assert actual.shape == expected.logits.shape
        torch.testing.assert_close(actual, expected.logits, rtol=1e-3, atol=1e-3)
        _assert_same_decided_tokens(actual, expected.logits)
        torch.testing.assert_close(actual_mtp, expected.mtp_logits[0], rtol=1e-3, atol=1e-3)
        _assert_same_decided_tokens(actual_mtp, expected.mtp_logits[0])
        assert not torch.allclose(full_rope, expected.logits, rtol=1e-2, atol=1e-2)


def _assert_same_decided_tokens(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Top tokens agree wherever the reference's top two logits are more than 0.01 apart.

    FP32 matmuls and attention differ slightly between Megatron Core and Transformers, so a
    near-tie in the random toy's logits can resolve either way.
    """
    top_two = expected.topk(2, dim=-1).values
    decided = top_two[..., 0] - top_two[..., 1] > 1e-2
    assert decided.float().mean() > 0.5
    assert torch.equal(actual.argmax(-1)[decided], expected.argmax(-1)[decided])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("num_positions", [16384, 32768, 65536])
def test_rotary_embedding_exact_when_tf32_allowed(num_positions: int) -> None:
    """Test that RoPE cos/sin stay fp32-exact when TF32 is allowed for fp32 matmuls."""
    rotary_embedding = BailingMoeV2RotaryEmbedding(BailingMoeV2Config(head_dim=128), device="cuda")
    positions = torch.arange(90000 - num_positions, 90000, device="cuda", dtype=torch.float32)
    x = torch.zeros(1, num_positions, 8, device="cuda")
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        outputs = {}
        for tf32 in (True, False):
            torch.backends.cuda.matmul.allow_tf32 = tf32
            outputs[tf32] = torch.cat(rotary_embedding(x, positions[None, :]), dim=-1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    angles = positions.double()[:, None] * rotary_embedding.inv_freq.double()[None, :]
    emb = torch.cat((angles, angles), dim=-1)
    expected = torch.cat((emb.cos(), emb.sin()), dim=-1) * rotary_embedding.attention_scaling
    torch.testing.assert_close(outputs[True][0].double(), expected, rtol=0, atol=1e-2)
    assert torch.equal(outputs[True], outputs[False])
