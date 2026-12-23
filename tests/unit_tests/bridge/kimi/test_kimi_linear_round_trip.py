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

"""HF -> Megatron -> HF weight round trip and forward pass of a toy Kimi-Linear checkpoint."""

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models import AutoBridge
from megatron.core import parallel_state
from megatron.core.tensor_parallel.mappings import gather_from_tensor_model_parallel_region
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

pytest.importorskip("fla", reason="Kimi-Linear KDA layers require flash-linear-attention.")

_HIDDEN = 64
_VOCAB = 256
_DENSE_FFN = 128
_KDA_HEADS = 2
_KDA_HEAD_DIM = 32
_CONV_KERNEL = 4
_MLA_HEADS = 2
_KV_LORA = 32
_QK_NOPE = 32
_QK_ROPE = 16
_V_HEAD = 32
_EXPERTS = 4
_EXPERT_FFN = 32


def _toy_config() -> PretrainedConfig:
    """Four layers as in Kimi-Linear-48B-A3B: KDA + dense, KDA + MoE, KDA + MoE, MLA (no RoPE) + MoE."""
    return PretrainedConfig(
        architectures=["KimiLinearForCausalLM"],
        model_type="kimi_linear",
        first_k_dense_replace=1,
        head_dim=72,
        hidden_act="silu",
        hidden_size=_HIDDEN,
        initializer_range=0.02,
        intermediate_size=_DENSE_FFN,
        kv_lora_rank=_KV_LORA,
        linear_attn_config={
            "full_attn_layers": [4],
            "head_dim": _KDA_HEAD_DIM,
            "kda_layers": [1, 2, 3],
            "num_heads": _KDA_HEADS,
            "short_conv_kernel_size": _CONV_KERNEL,
        },
        max_position_embeddings=512,
        mla_use_nope=True,
        moe_intermediate_size=_EXPERT_FFN,
        moe_layer_freq=1,
        moe_renormalize=True,
        moe_router_activation_func="sigmoid",
        num_attention_heads=_MLA_HEADS,
        num_expert_group=1,
        num_experts=_EXPERTS,
        num_experts_per_token=2,
        num_hidden_layers=4,
        num_key_value_heads=_MLA_HEADS,
        num_shared_experts=1,
        q_lora_rank=None,
        qk_nope_head_dim=_QK_NOPE,
        qk_rope_head_dim=_QK_ROPE,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        routed_scaling_factor=2.446,
        tie_word_embeddings=False,
        topk_group=1,
        dtype="bfloat16",
        v_head_dim=_V_HEAD,
        vocab_size=_VOCAB,
    )


def _toy_state_dict() -> dict[str, torch.Tensor]:
    """A checkpoint with the published tensor names, shapes (scaled down) and dtypes."""
    generator = torch.Generator().manual_seed(1234)

    def bf16(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).mul_(0.02).to(torch.bfloat16)

    def fp32(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator)

    projection = _KDA_HEADS * _KDA_HEAD_DIM
    state = {
        "model.embed_tokens.weight": bf16(_VOCAB, _HIDDEN),
        "lm_head.weight": bf16(_VOCAB, _HIDDEN),
        "model.norm.weight": bf16(_HIDDEN),
    }
    for index in range(4):
        layer = f"model.layers.{index}"
        state[f"{layer}.input_layernorm.weight"] = bf16(_HIDDEN)
        state[f"{layer}.post_attention_layernorm.weight"] = bf16(_HIDDEN)
        attention = f"{layer}.self_attn"
        if index < 3:
            for name in ("q_proj", "k_proj", "v_proj"):
                state[f"{attention}.{name}.weight"] = bf16(projection, _HIDDEN)
            for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
                state[f"{attention}.{name}.weight"] = bf16(projection, 1, _CONV_KERNEL)
            state[f"{attention}.A_log"] = fp32(1, 1, _KDA_HEADS, 1)
            state[f"{attention}.dt_bias"] = fp32(projection)
            state[f"{attention}.b_proj.weight"] = bf16(_KDA_HEADS, _HIDDEN)
            for gate in ("f", "g"):
                state[f"{attention}.{gate}_a_proj.weight"] = bf16(_KDA_HEAD_DIM, _HIDDEN)
                state[f"{attention}.{gate}_b_proj.weight"] = bf16(projection, _KDA_HEAD_DIM)
            state[f"{attention}.o_norm.weight"] = bf16(_KDA_HEAD_DIM)
            state[f"{attention}.o_proj.weight"] = bf16(_HIDDEN, projection)
        else:
            state[f"{attention}.q_proj.weight"] = bf16(_MLA_HEADS * (_QK_NOPE + _QK_ROPE), _HIDDEN)
            state[f"{attention}.kv_a_proj_with_mqa.weight"] = bf16(_KV_LORA + _QK_ROPE, _HIDDEN)
            state[f"{attention}.kv_a_layernorm.weight"] = bf16(_KV_LORA)
            state[f"{attention}.kv_b_proj.weight"] = bf16(
                _MLA_HEADS * (_QK_NOPE + _V_HEAD), _KV_LORA
            )
            state[f"{attention}.o_proj.weight"] = bf16(_HIDDEN, _MLA_HEADS * _V_HEAD)
        if index == 0:
            state[f"{layer}.mlp.gate_proj.weight"] = bf16(_DENSE_FFN, _HIDDEN)
            state[f"{layer}.mlp.up_proj.weight"] = bf16(_DENSE_FFN, _HIDDEN)
            state[f"{layer}.mlp.down_proj.weight"] = bf16(_HIDDEN, _DENSE_FFN)
            continue
        moe = f"{layer}.block_sparse_moe"
        state[f"{moe}.gate.weight"] = bf16(_EXPERTS, _HIDDEN)
        state[f"{moe}.gate.e_score_correction_bias"] = bf16(_EXPERTS)
        for name in ("gate_proj", "up_proj"):
            state[f"{moe}.shared_experts.{name}.weight"] = bf16(_EXPERT_FFN, _HIDDEN)
        state[f"{moe}.shared_experts.down_proj.weight"] = bf16(_HIDDEN, _EXPERT_FFN)
        for expert in range(_EXPERTS):
            state[f"{moe}.experts.{expert}.w1.weight"] = bf16(_EXPERT_FFN, _HIDDEN)
            state[f"{moe}.experts.{expert}.w3.weight"] = bf16(_EXPERT_FFN, _HIDDEN)
            state[f"{moe}.experts.{expert}.w2.weight"] = bf16(_HIDDEN, _EXPERT_FFN)
    return state


def _bridge_and_models(hf_path, tensor_parallel_size):
    pretrained = PreTrainedCausalLM(hf_path)
    # The published config needs remote code; the toy sets the equivalent config directly.
    pretrained.config = _toy_config()
    bridge = AutoBridge(pretrained)
    model_config = bridge.get_model_config()
    model_config.tensor_model_parallel_size = tensor_parallel_size
    model_config.sequence_parallel = tensor_parallel_size > 1
    return bridge, bridge.get_model(model_config, wrap_with_ddp=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestKimiLinearRoundTrip:
    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("tensor_parallel_size", [1, 2])
    def test_checkpoint_round_trips_exactly(self, tmp_path_dist_ckpt, tensor_parallel_size):
        if Utils.world_size % tensor_parallel_size:
            pytest.skip(
                f"TP{tensor_parallel_size} needs a multiple of {tensor_parallel_size} ranks."
            )
        Utils.initialize_model_parallel(tensor_parallel_size, 1)
        expected = _toy_state_dict()
        with TempNamedDir(
            tmp_path_dist_ckpt / f"kimi_linear_round_trip_tp{tensor_parallel_size}"
        ) as hf_path:
            if torch.distributed.get_rank() == 0:
                save_file(expected, hf_path / "model.safetensors")
            torch.distributed.barrier()
            bridge, models = _bridge_and_models(hf_path, tensor_parallel_size)
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert models[0].model_config.hybrid_layer_pattern == "K-KEKE+E"
        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            assert tensor.dtype == expected[name].dtype, name
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)

    def test_forward_is_finite_and_tensor_parallel_invariant(self, tmp_path_dist_ckpt):
        """The converted model runs end to end, and TP2 computes what TP1 computes (bf16 tolerance)."""
        if Utils.world_size % 2:
            pytest.skip("Needs an even number of ranks.")
        tokens = torch.randint(
            0, _VOCAB, (1, 64), generator=torch.Generator().manual_seed(7)
        ).cuda()
        positions = torch.arange(64, device="cuda")[None]
        logits = {}
        with TempNamedDir(tmp_path_dist_ckpt / "kimi_linear_forward") as hf_path:
            if torch.distributed.get_rank() == 0:
                save_file(_toy_state_dict(), hf_path / "model.safetensors")
            torch.distributed.barrier()
            for tp in (1, 2):
                Utils.initialize_model_parallel(tp, 1)
                model_parallel_cuda_manual_seed(123)
                _, models = _bridge_and_models(hf_path, tp)
                with torch.no_grad():
                    out = models[0].eval()(
                        input_ids=tokens, position_ids=positions, attention_mask=None
                    )
                    out = gather_from_tensor_model_parallel_region(
                        out, group=parallel_state.get_tensor_model_parallel_group()
                    )
                logits[tp] = out.float()[..., :_VOCAB].cpu()
                Utils.destroy_model_parallel()
            torch.distributed.barrier()
        assert torch.isfinite(logits[1]).all()
        torch.testing.assert_close(logits[2], logits[1], rtol=2e-2, atol=2e-2)
