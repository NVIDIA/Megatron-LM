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

"""Toy K-EXAONE checkpoints: exact weight round trips and logits against Transformers."""

import json
import types
from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import ExaoneMoeForCausalLM

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.exaone.exaone_moe.exaone_moe_bridge import ExaoneMoeBridge
from megatron.bridge.models.exaone.exaone_moe.exaone_moe_config import SLIDING_WINDOW_CP_COMM_TYPES
from megatron.core import parallel_state
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

# SwiGLU clamp of the K-EXAONE 2.0-style toy, low enough to clip part of its activations.
_TOY_SWIGLU_LIMIT = 0.25


def _toy_config(style: str, dtype: str) -> dict:
    """A four-layer toy with the released checkpoints' config fields and one MTP layer.

    ``k_exaone`` follows K-EXAONE-236B-A23B: LLLG attention with one window, a leading dense layer
    and a full-attention MTP layer; it declares the upstream architecture spelling
    ``ExaoneMoEForCausalLM``, which the bridge also registers. ``k_exaone_2`` follows
    K-EXAONE-2.0-750B-A37B: per-layer windows, two leading dense layers, SwiGLU clamps, and one
    sliding-window MTP layer repeated over two speculative steps.
    """
    config = {
        "architectures": ["ExaoneMoeForCausalLM"],
        "model_type": "exaone_moe",
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_shared_experts": 1,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "hidden_act": "silu",
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "initializer_range": 0.02,
        "attention_dropout": 0.0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
        "tie_word_embeddings": False,
        "num_nextn_predict_layers": 1,
        "dtype": dtype,
    }
    if style == "k_exaone":
        config.update(
            architectures=["ExaoneMoEForCausalLM"],
            first_k_dense_replace=1,
            is_moe_layer=[False, True, True, True],
            mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
            layer_types=["sliding_attention"] * 3 + ["full_attention"],
            sliding_window=8,
            sliding_window_pattern="LLLG",
            sliding_windows=[8, 8, 8, 0],
            mtp_layer_types=["full_attention"],
            mtp_sliding_windows=[0],
        )
    elif style == "k_exaone_2":
        config.update(
            mlp_layer_types=["dense", "dense", "sparse", "sparse"],
            layer_types=[
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            sliding_windows=[0, 16, 4, 0],
            swiglu_limits=[0.0, _TOY_SWIGLU_LIMIT, _TOY_SWIGLU_LIMIT, _TOY_SWIGLU_LIMIT],
            mtp_layer_types=["sliding_attention"],
            mtp_sliding_windows=[4],
            mtp_num_speculative_steps=2,
            mtp_loss_scaling_factor=0.05,
            topk_method="noaux_tc",
        )
    else:
        raise ValueError(f"Unknown toy style {style!r}.")
    return config


def _toy_state_dict(config: dict, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Random weights with the released checkpoints' tensor names and dtypes, MTP layer included."""
    hidden, head_dim = config["hidden_size"], config["head_dim"]
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    experts = config["num_experts"]
    generator = torch.Generator().manual_seed(1234)

    def matrix(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).mul_(0.05).to(dtype)

    def norm(size: int) -> torch.Tensor:
        return torch.randn(size, generator=generator).mul_(0.1).add_(1.0).to(dtype)

    def attention(prefix: str) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}.input_layernorm.weight": norm(hidden),
            f"{prefix}.post_attention_layernorm.weight": norm(hidden),
            f"{prefix}.self_attn.q_proj.weight": matrix(heads * head_dim, hidden),
            f"{prefix}.self_attn.k_proj.weight": matrix(kv_heads * head_dim, hidden),
            f"{prefix}.self_attn.v_proj.weight": matrix(kv_heads * head_dim, hidden),
            f"{prefix}.self_attn.o_proj.weight": matrix(hidden, heads * head_dim),
            f"{prefix}.self_attn.q_norm.weight": norm(head_dim),
            f"{prefix}.self_attn.k_norm.weight": norm(head_dim),
        }

    def mlp(prefix: str, intermediate: int) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}.gate_proj.weight": matrix(intermediate, hidden),
            f"{prefix}.up_proj.weight": matrix(intermediate, hidden),
            f"{prefix}.down_proj.weight": matrix(hidden, intermediate),
        }

    state = {
        "model.embed_tokens.weight": matrix(config["vocab_size"], hidden),
        "model.norm.weight": norm(hidden),
        "lm_head.weight": matrix(config["vocab_size"], hidden),
    }
    for index, mlp_type in enumerate(config["mlp_layer_types"]):
        prefix = f"model.layers.{index}"
        state.update(attention(prefix))
        if mlp_type == "dense":
            state.update(mlp(f"{prefix}.mlp", config["intermediate_size"]))
            continue
        state[f"{prefix}.mlp.gate.weight"] = matrix(experts, hidden)
        # The releases store the router's score correction bias in FP32.
        state[f"{prefix}.mlp.e_score_correction_bias"] = torch.randn(
            experts, generator=generator
        ).mul_(0.1)
        for expert in range(experts):
            state.update(mlp(f"{prefix}.mlp.experts.{expert}", config["moe_intermediate_size"]))
        state.update(
            mlp(
                f"{prefix}.mlp.shared_experts",
                config["moe_intermediate_size"] * config["num_shared_experts"],
            )
        )
    state.update(
        {
            "mtp.fc.weight": matrix(hidden, 2 * hidden),
            "mtp.pre_fc_norm_embedding.weight": norm(hidden),
            "mtp.pre_fc_norm_hidden.weight": norm(hidden),
            "mtp.norm.weight": norm(hidden),
        }
    )
    state.update(attention("mtp.layers.0"))
    state.update(mlp("mtp.layers.0.mlp", config["intermediate_size"]))
    return state


def _write_checkpoint(path, config: dict, state: dict[str, torch.Tensor]) -> None:
    """Write the toy checkpoint on rank 0, then wait for it on every rank."""
    if torch.distributed.get_rank() == 0:
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps(config))
        save_file(state, path / "model.safetensors")
    torch.distributed.barrier()


class TestExaoneMoeCheckpointCoverage:
    """Every tensor of a released-format checkpoint maps to a Megatron parameter."""

    @pytest.mark.parametrize("style", ["k_exaone", "k_exaone_2"])
    def test_every_source_tensor_has_a_mapping(self, style):
        config = _toy_config(style, "bfloat16")
        bridge = ExaoneMoeBridge()
        bridge.hf_config = types.SimpleNamespace(**config)
        registry = bridge.mapping_registry()

        unmapped = [
            key
            for key in _toy_state_dict(config, torch.bfloat16)
            if registry.hf_to_megatron_lookup(key) is None
        ]

        assert unmapped == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestExaoneMoeWeightRoundTrip:
    """Toy checkpoints with the released layout convert to Megatron and back exactly.

    The model is built like the conversion CLI builds it, without the BF16 module wrapper, so the
    FP32 router score correction bias keeps its source precision.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("style", ["k_exaone", "k_exaone_2"])
    @pytest.mark.parametrize(
        "tensor_parallel_size,pipeline_parallel_size,expert_parallel_size",
        [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 1, 2)],
        ids=("tp1", "tp2", "pp2", "ep2", "tp2_ep2"),
    )
    def test_checkpoint_round_trips_exactly(
        self,
        tmp_path_dist_ckpt,
        style,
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
        config = _toy_config(style, "bfloat16")
        expected = _toy_state_dict(config, torch.bfloat16)

        name = (
            f"exaone_moe_{style}_round_trip_tp{tensor_parallel_size}"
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


def _clamped_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    gate = self.gate_proj(x).clamp(min=None, max=self.swiglu_limit)
    up = self.up_proj(x).clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
    return self.down_proj(self.act_fn(gate) * up)


def _clamped_experts_forward(
    self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
) -> torch.Tensor:
    final = torch.zeros_like(hidden_states)
    with torch.no_grad():
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(mask[expert_idx])
        gate, up = F.linear(hidden_states[token_idx], self.gate_up_proj[expert_idx]).chunk(
            2, dim=-1
        )
        gate = gate.clamp(min=None, max=self.swiglu_limit)
        up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        current = F.linear(F.silu(gate) * up, self.down_proj[expert_idx])
        current = current * top_k_weights[token_idx, top_k_pos, None]
        final.index_add_(0, token_idx, current.to(final.dtype))
    return final


@contextmanager
def _swiglu_clamp(mlp: torch.nn.Module, limit: float):
    """Clamp the SwiGLU inputs of a Transformers EXAONE MoE layer's MLPs as K-EXAONE 2.0 does."""
    if not limit:
        yield
        return
    modules = [mlp] if not hasattr(mlp, "experts") else [mlp.experts, mlp.shared_experts]
    try:
        for module in modules:
            module.swiglu_limit = limit
            forward = (
                _clamped_experts_forward
                if hasattr(module, "gate_up_proj")
                else _clamped_mlp_forward
            )
            module.forward = types.MethodType(forward, module)
        yield
    finally:
        for module in modules:
            del module.forward
            del module.swiglu_limit


def _per_layer_reference_logits(hf_model, input_ids, sliding_windows, swiglu_limits):
    """Logits of Transformers' EXAONE MoE with per-layer windows and SwiGLU clamps.

    Transformers 5.23 applies one window to every sliding layer and no SwiGLU clamp. K-EXAONE 2.0
    sets both per layer, as LG's Transformers branch for it does: the gate is clamped from above
    and the up projection from both sides before the SiLU product. This runs Transformers' own
    modules layer by layer with those two changes.
    """
    model = hf_model.model
    seq_len = input_ids.shape[1]
    positions = torch.arange(seq_len, device=input_ids.device)
    hidden = model.embed_tokens(input_ids)
    position_embeddings = model.rotary_emb(hidden, positions[None])
    query, key = positions[:, None], positions[None, :]
    for layer, window, limit in zip(model.layers, sliding_windows, swiglu_limits):
        allowed = key <= query
        if window:
            allowed &= query - key < window
        mask = torch.zeros(seq_len, seq_len, dtype=hidden.dtype, device=hidden.device)
        mask = mask.masked_fill(~allowed, torch.finfo(hidden.dtype).min)[None, None]
        with _swiglu_clamp(layer.mlp, limit):
            hidden = layer(
                hidden,
                attention_mask=mask,
                position_embeddings=position_embeddings,
                position_ids=positions[None],
            )
    return hf_model.lm_head(model.norm(hidden))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestExaoneMoeForwardMatchesTransformers:
    """FP32 logits of toy checkpoints match Transformers' EXAONE MoE.

    The 24-token input is longer than the sliding windows, so window sizes and the NoPE
    full-attention layers both affect the logits.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _logits(self, tmp_path_dist_ckpt, style):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        config = _toy_config(style, "float32")
        input_ids = torch.randint(
            0, config["vocab_size"], (1, 24), generator=torch.Generator().manual_seed(7)
        ).cuda()
        with TempNamedDir(tmp_path_dist_ckpt / f"exaone_moe_{style}_forward") as hf_path:
            _write_checkpoint(hf_path, config, _toy_state_dict(config, torch.float32))
            hf_model = (
                ExaoneMoeForCausalLM.from_pretrained(
                    hf_path, dtype=torch.float32, attn_implementation="eager"
                )
                .cuda()
                .eval()
            )
            bridge = AutoBridge.from_hf_pretrained(hf_path, torch_dtype=torch.float32)
            models = bridge.get_model(wrap_with_ddp=False, mixed_precision_wrapper=None)
            torch.distributed.barrier()
        model = models[0].eval()
        position_ids = torch.arange(input_ids.shape[1], device="cuda")[None]
        with torch.no_grad():
            actual = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
        return config, hf_model, input_ids, actual

    def test_uniform_window_logits_match_transformers(self, tmp_path_dist_ckpt):
        _, hf_model, input_ids, actual = self._logits(tmp_path_dist_ckpt, "k_exaone")
        with torch.no_grad():
            expected = hf_model(input_ids=input_ids).logits

        assert actual.shape == expected.shape
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))

    def test_per_layer_windows_and_clamps_match_reference(self, tmp_path_dist_ckpt):
        config, hf_model, input_ids, actual = self._logits(tmp_path_dist_ckpt, "k_exaone_2")
        windows, limits = config["sliding_windows"], config["swiglu_limits"]
        with torch.no_grad():
            expected = _per_layer_reference_logits(hf_model, input_ids, windows, limits)
            unclamped = _per_layer_reference_logits(hf_model, input_ids, windows, [0.0] * 4)
            single_window = hf_model(input_ids=input_ids).logits

        assert actual.shape == expected.shape
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))
        # The toy is sensitive to both per-layer features.
        assert not torch.allclose(unclamped, expected, rtol=1e-2, atol=1e-2)
        assert not torch.allclose(single_window, expected, rtol=1e-2, atol=1e-2)


def _zigzag_positions(seq_len: int, context_parallel_size: int, rank: int) -> torch.Tensor:
    """Positions a context-parallel rank holds in Megatron Core's zigzag split."""
    chunk = seq_len // (2 * context_parallel_size)
    first = torch.arange(rank * chunk, (rank + 1) * chunk)
    second_start = (2 * context_parallel_size - 1 - rank) * chunk
    return torch.cat([first, torch.arange(second_start, second_start + chunk)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestExaoneMoeContextParallelForward:
    """Context parallelism keeps the per-layer sliding windows: CP2 logits match CP1's.

    The 256-token input spans windows of 96 and 24 tokens and each rank's zigzag chunks. Removing
    the windows changes these logits by about 50% (relative L2), so a context-parallel path that
    dropped them would fail.
    """

    SEQ_LEN = 256

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _logits(self, hf_path, input_ids, context_parallel_size, cp_comm_type=None):
        Utils.initialize_model_parallel(1, 1, context_parallel_size=context_parallel_size)
        model_parallel_cuda_manual_seed(123)
        bridge = AutoBridge.from_hf_pretrained(hf_path, torch_dtype=torch.bfloat16)
        model_config = bridge.get_model_config()
        model_config.context_parallel_size = context_parallel_size
        model_config.cp_comm_type = cp_comm_type
        model = bridge.get_model(model_config, wrap_with_ddp=False)[0].eval()
        rank = parallel_state.get_context_parallel_rank()
        positions = _zigzag_positions(self.SEQ_LEN, context_parallel_size, rank)
        with torch.no_grad():
            local = model(
                input_ids=input_ids[:, positions],
                position_ids=positions[None].cuda(),
                attention_mask=None,
            ).float()
        pieces = [torch.empty_like(local) for _ in range(context_parallel_size)]
        torch.distributed.all_gather(
            pieces, local.contiguous(), group=parallel_state.get_context_parallel_group()
        )
        logits = torch.empty(1, self.SEQ_LEN, local.shape[-1], device=local.device)
        for peer, piece in enumerate(pieces):
            logits[:, _zigzag_positions(self.SEQ_LEN, context_parallel_size, peer)] = piece
        return logits

    @pytest.mark.parametrize("cp_comm_type", SLIDING_WINDOW_CP_COMM_TYPES)
    def test_context_parallel_logits_match(self, tmp_path_dist_ckpt, cp_comm_type):
        if Utils.world_size % 2:
            pytest.skip("Needs a multiple of 2 ranks.")
        # TempNamedDir synchronizes the ranks, and the input goes to this rank's device.
        Utils.initialize_distributed()
        config = _toy_config("k_exaone_2", "bfloat16")
        config.update(
            head_dim=128,
            sliding_windows=[0, 96, 24, 0],
            num_nextn_predict_layers=0,
            mtp_layer_types=[],
            mtp_sliding_windows=[],
            mtp_num_speculative_steps=0,
        )
        state = {
            name: tensor
            for name, tensor in _toy_state_dict(config, torch.bfloat16).items()
            if not name.startswith("mtp.")
        }
        input_ids = torch.randint(
            0, config["vocab_size"], (1, self.SEQ_LEN), generator=torch.Generator().manual_seed(11)
        ).cuda()
        name = f"exaone_moe_context_parallel_{cp_comm_type}"
        with TempNamedDir(tmp_path_dist_ckpt / name) as hf_path:
            _write_checkpoint(hf_path, config, state)
            reference = self._logits(hf_path, input_ids, context_parallel_size=1)
            actual = self._logits(
                hf_path, input_ids, context_parallel_size=2, cp_comm_type=cp_comm_type
            )
            torch.distributed.barrier()

        relative_error = ((actual - reference).norm() / reference.norm()).item()
        agreement = (actual.argmax(-1) == reference.argmax(-1)).float().mean().item()
        assert relative_error < 0.02, relative_error
        assert agreement >= 0.98, agreement
