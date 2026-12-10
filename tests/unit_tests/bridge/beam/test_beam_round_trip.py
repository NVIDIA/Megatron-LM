# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""HF -> Megatron -> HF weight round trips of toy Beam checkpoints, BF16 and FP8_DYNAMIC."""

import pytest
import torch
from safetensors.torch import load_file, save_file

from megatron.bridge.models import AutoBridge
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

# Native Beam support ships in a newer Transformers release than the one this branch pins.
BeamConfig = pytest.importorskip("transformers.models.beam").BeamConfig

_FP8_MAX = 448.0
# Tensors the published FP8 checkpoint keeps unquantized, as its compressed-tensors ``ignore`` list says.
_FP8_IGNORED = ("model.embed_tokens.weight", "lm_head.weight", "mlp.gate.weight")
_QUANTIZATION_CONFIG = {
    "quant_method": "compressed-tensors",
    "format": "float-quantized",
    "quantization_status": "compressed",
    "config_groups": {
        "FP8_DYNAMIC": {
            "targets": ["Linear"],
            "weights": {"num_bits": 8, "type": "float", "strategy": "channel", "symmetric": True},
            "input_activations": {
                "num_bits": 8,
                "type": "float",
                "strategy": "token",
                "symmetric": True,
                "dynamic": True,
            },
        }
    },
    "ignore": ["lm_head", "model.embed_tokens", "re:.*mlp\\.gate$"],
}


def _toy_config() -> BeamConfig:
    """Four Beam layers: sliding RoPE and full NoPE attention, one dense MLP and three MoE layers."""
    return BeamConfig(
        architectures=["BeamForCausalLM"],
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        layer_types=["sliding_attention", "full_attention"] * 2,
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        sliding_window=8,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": None,
        },
        max_position_embeddings=512,
        dtype="bfloat16",
    )


def _toy_state_dict() -> dict[str, torch.Tensor]:
    """Random weights with the published tensor names and dtypes (FP32 router, one tensor per expert)."""
    config = _toy_config()
    hidden, vocab, head_dim = config.hidden_size, config.vocab_size, config.head_dim
    query_width = config.num_attention_heads * head_dim
    kv_width = config.num_key_value_heads * head_dim
    generator = torch.Generator().manual_seed(1234)

    def fp32(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).mul_(0.05)

    def bf16(*shape: int) -> torch.Tensor:
        return fp32(*shape).to(torch.bfloat16)

    def mlp(prefix: str, width: int) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}.gate_proj.weight": bf16(width, hidden),
            f"{prefix}.up_proj.weight": bf16(width, hidden),
            f"{prefix}.down_proj.weight": bf16(hidden, width),
        }

    state = {
        "model.embed_tokens.weight": bf16(vocab, hidden),
        "lm_head.weight": bf16(vocab, hidden),
        "model.norm.weight": bf16(hidden),
    }
    for index, mlp_type in enumerate(config.mlp_layer_types):
        layer = f"model.layers.{index}"
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            state[f"{layer}.{norm}.weight"] = bf16(hidden)
        state.update(
            {
                f"{layer}.self_attn.q_proj.weight": bf16(query_width, hidden),
                f"{layer}.self_attn.k_proj.weight": bf16(kv_width, hidden),
                f"{layer}.self_attn.v_proj.weight": bf16(kv_width, hidden),
                f"{layer}.self_attn.gate_proj.weight": bf16(query_width, hidden),
                f"{layer}.self_attn.gate_bias": bf16(config.num_attention_heads),
                f"{layer}.self_attn.q_norm.weight": bf16(head_dim),
                f"{layer}.self_attn.k_norm.weight": bf16(head_dim),
                f"{layer}.self_attn.o_proj.weight": bf16(hidden, query_width),
            }
        )
        if mlp_type == "dense":
            state.update(mlp(f"{layer}.mlp", config.intermediate_size))
            continue
        state[f"{layer}.mlp.gate.weight"] = fp32(config.num_experts, hidden)
        state[f"{layer}.mlp.gate.e_score_correction_bias"] = fp32(config.num_experts)
        for expert in range(config.num_experts):
            state.update(mlp(f"{layer}.mlp.experts.{expert}", config.moe_intermediate_size))
    return state


def _fp8_dynamic(
    state: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Quantize every linear weight per output channel like FP8_DYNAMIC.

    Returns the FP8 checkpoint and the BF16 weights it decodes to, ``bf16(fp32(code) * scale)``.
    """
    checkpoint, decoded = {}, {}
    for name, tensor in state.items():
        if tensor.ndim != 2 or name.endswith(_FP8_IGNORED):
            checkpoint[name] = decoded[name] = tensor
            continue
        scale = (tensor.float().abs().amax(dim=1, keepdim=True) / _FP8_MAX).to(torch.bfloat16)
        code = (tensor.float() / scale.float()).to(torch.float8_e4m3fn)
        checkpoint[name], checkpoint[f"{name}_scale"] = code, scale
        decoded[name] = (code.float() * scale.float()).to(torch.bfloat16)
    return checkpoint, decoded


def _write_checkpoint(path, state: dict[str, torch.Tensor], **config_fields) -> None:
    """Write the toy checkpoint on rank 0, then wait for it on every rank."""
    if torch.distributed.get_rank() == 0:
        config = _toy_config()
        for key, value in config_fields.items():
            setattr(config, key, value)
        config.save_pretrained(path)
        save_file(state, path / "model.safetensors")
    torch.distributed.barrier()


def _assert_same_tensors(
    actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]
) -> None:
    assert set(actual) == set(expected)
    for name, tensor in actual.items():
        assert tensor.dtype == expected[name].dtype, name
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestBeamWeightRoundTrip:
    """Toy checkpoints with the published Beam layout convert to Megatron and back exactly."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "tensor_parallel_size,expert_parallel_size",
        [(1, 1), (2, 1), (1, 2)],
        ids=("tp1", "tp2", "ep2"),
    )
    def test_checkpoint_round_trips_exactly(
        self, tmp_path_dist_ckpt, tensor_parallel_size, expert_parallel_size
    ):
        ranks = tensor_parallel_size * expert_parallel_size
        if Utils.world_size % ranks:
            pytest.skip(f"Needs a multiple of {ranks} ranks.")
        Utils.initialize_model_parallel(
            tensor_parallel_size, 1, expert_model_parallel_size=expert_parallel_size
        )
        expected = _toy_state_dict()

        name = f"beam_round_trip_tp{tensor_parallel_size}_ep{expert_parallel_size}"
        with TempNamedDir(tmp_path_dist_ckpt / name) as hf_path:
            _write_checkpoint(hf_path, expected)
            bridge = AutoBridge.from_hf_pretrained(hf_path, torch_dtype=torch.bfloat16)
            model_config = bridge.get_model_config()
            model_config.tensor_model_parallel_size = tensor_parallel_size
            model_config.sequence_parallel = tensor_parallel_size > 1
            model_config.expert_model_parallel_size = expert_parallel_size
            models = bridge.get_model(model_config, wrap_with_ddp=False)
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert models[0].model_config.hybrid_layer_pattern == "*-*E*E*E"
        _assert_same_tensors(exported, expected)

    def test_fp8_checkpoint_imports_dequantized_and_saves_without_scales(self, tmp_path_dist_ckpt):
        Utils.initialize_model_parallel(1, 1)
        checkpoint, decoded = _fp8_dynamic(_toy_state_dict())
        assert any(name.endswith(".weight_scale") for name in checkpoint)

        with TempNamedDir(tmp_path_dist_ckpt / "beam_fp8_source") as hf_path:
            with TempNamedDir(tmp_path_dist_ckpt / "beam_fp8_export") as export_path:
                _write_checkpoint(hf_path, checkpoint, quantization_config=_QUANTIZATION_CONFIG)
                bridge = AutoBridge.from_hf_pretrained(hf_path, torch_dtype=torch.bfloat16)
                models = bridge.get_model(bridge.get_model_config(), wrap_with_ddp=False)
                # Strict saving against the FP8 source must not wait for its weight scales.
                bridge.save_hf_weights(models, export_path, show_progress=False)
                torch.distributed.barrier()
                saved = load_file(export_path / "model.safetensors")
                torch.distributed.barrier()

        _assert_same_tensors(saved, decoded)
