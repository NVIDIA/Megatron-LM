# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""HF -> Megatron -> HF weight round trip of a toy Kimi K3 checkpoint through the Hybrid builder."""

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models import AutoBridge
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

pytest.importorskip("fla", reason="Kimi K3 KDA layers require flash-linear-attention.")

_HIDDEN = 64
_VOCAB = 256
_DENSE_FFN = 128
_LAYERS = 3
_KDA_LAYERS = [1, 2]
_KDA_HEADS = 2
_KDA_HEAD_DIM = 32
_KDA_PADDING = 2
_CONV_KERNEL = 4
_MLA_HEADS = 2
_Q_LORA = 32
_KV_LORA = 32
_QK_NOPE = 32
_QK_EXTRA = 16
_V_HEAD = 32
_EXPERTS = 4
_EXPERT_FFN = 64
_LATENT = 64
_SHARED_EXPERTS = 1
_MXFP4_BLOCK = 32


def _toy_config() -> PretrainedConfig:
    """Return a three-block K3 config: KDA + dense, KDA + MoE and MLA + MoE."""
    text_config = PretrainedConfig(
        attention_bias=False,
        attn_res_block_size=2,
        first_k_dense_replace=1,
        hidden_act="situ",
        hidden_size=_HIDDEN,
        initializer_range=0.02,
        intermediate_size=_DENSE_FFN,
        kv_lora_rank=_KV_LORA,
        latent_moe_use_norm=True,
        linear_attn_config={
            "gate_lower_bound": -5.0,
            "head_dim": _KDA_HEAD_DIM,
            "kda_layers": _KDA_LAYERS,
            "num_heads": _KDA_HEADS,
            "short_conv_kernel_size": _CONV_KERNEL,
        },
        max_position_embeddings=512,
        moe_intermediate_size=_EXPERT_FFN,
        moe_layer_freq=1,
        moe_router_activation_func="sigmoid",
        num_attention_heads=_MLA_HEADS,
        num_expert_group=1,
        num_experts=_EXPERTS,
        num_experts_per_token=2,
        num_hidden_layers=_LAYERS,
        num_key_value_heads=_MLA_HEADS,
        num_shared_experts=_SHARED_EXPERTS,
        q_lora_rank=_Q_LORA,
        qk_nope_head_dim=_QK_NOPE,
        qk_rope_head_dim=_QK_EXTRA,
        rms_norm_eps=1e-5,
        routed_expert_hidden_size=_LATENT,
        routed_scaling_factor=1.0,
        tie_word_embeddings=False,
        topk_group=1,
        dtype="bfloat16",
        use_grouped_topk=True,
        v_head_dim=_V_HEAD,
        vocab_size=_VOCAB,
    )
    return PretrainedConfig(
        architectures=["KimiK3ForConditionalGeneration"],
        text_config=text_config,
        tie_word_embeddings=False,
    )


def _mxfp4_expert(generator: torch.Generator, rows: int, columns: int) -> dict[str, torch.Tensor]:
    """Packed MXFP4 E2M1 codes whose blocks requantize to the same bytes.

    Every 32-value block holds a code of magnitude 6, so its scale is the smallest one that
    represents the block, and no code is a negative zero.
    """
    packed = torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8, generator=generator)
    low, high = packed & 0x0F, packed >> 4
    low = torch.where(low == 8, torch.zeros_like(low), low)
    high = torch.where(high == 8, torch.zeros_like(high), high)
    low[:, :: _MXFP4_BLOCK // 2] = 7
    scale = torch.randint(
        120, 128, (rows, columns // _MXFP4_BLOCK), dtype=torch.uint8, generator=generator
    )
    return {"weight_packed": (low | (high << 4)).contiguous(), "weight_scale": scale}


def _toy_state_dict() -> dict[str, torch.Tensor]:
    """Return a K3 checkpoint with the published tensor names, dtypes and MXFP4 experts."""
    generator = torch.Generator().manual_seed(1234)

    def bf16(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).mul_(0.02).to(torch.bfloat16)

    def fp32(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator)

    projection = _KDA_HEADS * _KDA_HEAD_DIM
    prefix = "language_model.model"
    state = {
        f"{prefix}.embed_tokens.weight": bf16(_VOCAB, _HIDDEN),
        "language_model.lm_head.weight": bf16(_VOCAB, _HIDDEN),
        f"{prefix}.norm.weight": bf16(_HIDDEN),
        f"{prefix}.output_attn_res_norm.weight": bf16(_HIDDEN),
        f"{prefix}.output_attn_res_proj.weight": bf16(1, _HIDDEN),
        # The vision tower and projector are not converted; export copies them from the source.
        "vision_tower.patch_embed.proj.weight": bf16(8, 4),
        "mm_projector.proj.0.weight": bf16(4, 4),
    }
    for index in range(_LAYERS):
        layer = f"{prefix}.layers.{index}"
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "self_attention_res_norm",
            "mlp_res_norm",
        ):
            state[f"{layer}.{name}.weight"] = bf16(_HIDDEN)
        state[f"{layer}.self_attention_res_proj.weight"] = bf16(1, _HIDDEN)
        state[f"{layer}.mlp_res_proj.weight"] = bf16(1, _HIDDEN)

        attention = f"{layer}.self_attn"
        if index + 1 in _KDA_LAYERS:
            for name in ("q_proj", "k_proj", "v_proj", "g_proj"):
                state[f"{attention}.{name}.weight"] = bf16(projection, _HIDDEN)
            for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
                state[f"{attention}.{name}.weight"] = fp32(projection, 1, _CONV_KERNEL)
            # The published checkpoint zero-pads A_log beyond the active heads.
            state[f"{attention}.A_log"] = torch.cat((fp32(_KDA_HEADS), torch.zeros(_KDA_PADDING)))
            state[f"{attention}.dt_bias"] = fp32(projection)
            state[f"{attention}.f_a_proj.weight"] = bf16(_KDA_HEAD_DIM, _HIDDEN)
            state[f"{attention}.f_b_proj.weight"] = bf16(projection, _KDA_HEAD_DIM)
            state[f"{attention}.b_proj.weight"] = bf16(_KDA_HEADS, _HIDDEN)
            state[f"{attention}.o_norm.weight"] = bf16(_KDA_HEAD_DIM)
            state[f"{attention}.o_proj.weight"] = bf16(_HIDDEN, projection)
        else:
            state[f"{attention}.q_a_proj.weight"] = bf16(_Q_LORA, _HIDDEN)
            state[f"{attention}.q_a_layernorm.weight"] = bf16(_Q_LORA)
            state[f"{attention}.q_b_proj.weight"] = bf16(
                _MLA_HEADS * (_QK_NOPE + _QK_EXTRA), _Q_LORA
            )
            state[f"{attention}.kv_a_proj_with_mqa.weight"] = bf16(_KV_LORA + _QK_EXTRA, _HIDDEN)
            state[f"{attention}.kv_a_layernorm.weight"] = bf16(_KV_LORA)
            state[f"{attention}.kv_b_proj.weight"] = bf16(
                _MLA_HEADS * (_QK_NOPE + _V_HEAD), _KV_LORA
            )
            state[f"{attention}.g_proj.weight"] = bf16(_MLA_HEADS * _V_HEAD, _HIDDEN)
            state[f"{attention}.o_proj.weight"] = bf16(_HIDDEN, _MLA_HEADS * _V_HEAD)

        if index == 0:
            state[f"{layer}.mlp.gate_proj.weight"] = bf16(_DENSE_FFN, _HIDDEN)
            state[f"{layer}.mlp.up_proj.weight"] = bf16(_DENSE_FFN, _HIDDEN)
            state[f"{layer}.mlp.down_proj.weight"] = bf16(_HIDDEN, _DENSE_FFN)
            continue
        moe = f"{layer}.block_sparse_moe"
        shared = _SHARED_EXPERTS * _EXPERT_FFN
        state[f"{moe}.gate.weight"] = bf16(_EXPERTS, _HIDDEN)
        state[f"{moe}.gate.e_score_correction_bias"] = fp32(_EXPERTS)
        state[f"{moe}.routed_expert_down_proj.weight"] = bf16(_LATENT, _HIDDEN)
        state[f"{moe}.routed_expert_norm.weight"] = bf16(_LATENT)
        state[f"{moe}.routed_expert_up_proj.weight"] = bf16(_HIDDEN, _LATENT)
        state[f"{moe}.shared_experts.gate_proj.weight"] = bf16(shared, _HIDDEN)
        state[f"{moe}.shared_experts.up_proj.weight"] = bf16(shared, _HIDDEN)
        state[f"{moe}.shared_experts.down_proj.weight"] = bf16(_HIDDEN, shared)
        for expert in range(_EXPERTS):
            for name, rows, columns in (
                ("w1", _EXPERT_FFN, _LATENT),
                ("w3", _EXPERT_FFN, _LATENT),
                ("w2", _LATENT, _EXPERT_FFN),
            ):
                for suffix, tensor in _mxfp4_expert(generator, rows, columns).items():
                    state[f"{moe}.experts.{expert}.{name}.{suffix}"] = tensor
    return state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestKimiK3WeightRoundTrip:
    """A toy checkpoint with the published K3 layout converts to Megatron and back exactly."""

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
            tmp_path_dist_ckpt / f"kimi_k3_round_trip_tp{tensor_parallel_size}"
        ) as hf_path:
            if torch.distributed.get_rank() == 0:
                save_file(expected, hf_path / "model.safetensors")
            torch.distributed.barrier()
            pretrained = PreTrainedCausalLM(hf_path)
            # The published config needs remote code; the toy sets the equivalent config directly.
            pretrained.config = _toy_config()
            bridge = AutoBridge(pretrained)
            model_config = bridge.get_model_config()
            model_config.tensor_model_parallel_size = tensor_parallel_size
            model_config.sequence_parallel = tensor_parallel_size > 1
            models = bridge.get_model(model_config, wrap_with_ddp=False)
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert models[0].model_config.hybrid_layer_pattern == "K-KE+E"
        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            assert tensor.dtype == expected[name].dtype, name
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)

    def test_plain_dtype_save_fails_before_writing_weights(self, tmp_path_dist_ckpt):
        """Saving MXFP4 experts with an explicit export dtype fails before any weight file is written."""
        Utils.initialize_model_parallel(1, 1)

        with TempNamedDir(tmp_path_dist_ckpt / "kimi_k3_plain_dtype_source") as hf_path:
            with TempNamedDir(tmp_path_dist_ckpt / "kimi_k3_plain_dtype_export") as export_path:
                if torch.distributed.get_rank() == 0:
                    save_file(_toy_state_dict(), hf_path / "model.safetensors")
                torch.distributed.barrier()
                pretrained = PreTrainedCausalLM(hf_path)
                pretrained.config = _toy_config()
                bridge = AutoBridge(pretrained)
                models = bridge.get_model(bridge.get_model_config(), wrap_with_ddp=False)
                with pytest.raises(ValueError, match="--export-weight-dtype"):
                    bridge.save_hf_weights(
                        models, export_path, show_progress=False, weight_dtype=torch.bfloat16
                    )
                torch.distributed.barrier()
                written = sorted(path.name for path in export_path.iterdir())

        assert written == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestKimiK3KVCacheExport:
    """ModelOpt K/V-cache scales of K3's MLA layer export under the names vLLM's K3 / K3.1 load."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("tensor_parallel_size", [1, 2])
    def test_mla_kv_cache_scales_export_on_attention_and_kv_projections(
        self, tmp_path_dist_ckpt, tensor_parallel_size
    ):
        mtq = pytest.importorskip("modelopt.torch.quantization")
        if Utils.world_size % tensor_parallel_size:
            pytest.skip(
                f"TP{tensor_parallel_size} needs a multiple of {tensor_parallel_size} ranks."
            )
        Utils.initialize_model_parallel(tensor_parallel_size, 1)
        fp8 = {"num_bits": (4, 3), "axis": None}
        recipe = {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {"quantizer_name": "*[kv]_bmm_quantizer", "cfg": fp8},
            ],
            "algorithm": "max",
        }

        with TempNamedDir(tmp_path_dist_ckpt / f"kimi_k3_kv_tp{tensor_parallel_size}") as hf_path:
            if torch.distributed.get_rank() == 0:
                save_file(_toy_state_dict(), hf_path / "model.safetensors")
            torch.distributed.barrier()
            pretrained = PreTrainedCausalLM(hf_path)
            pretrained.config = _toy_config()
            bridge = AutoBridge(pretrained)
            model_config = bridge.get_model_config()
            model_config.tensor_model_parallel_size = tensor_parallel_size
            model_config.sequence_parallel = tensor_parallel_size > 1
            models = bridge.get_model(model_config, wrap_with_ddp=False)
            for chunk in models:
                # Without a forward loop, "max" calibrates nothing; pin the K/V ranges instead.
                mtq.quantize(chunk, recipe)
                for name, module in chunk.named_modules():
                    if name.endswith(("k_bmm_quantizer", "v_bmm_quantizer")):
                        module.amax = torch.tensor(896.0 if "k_bmm" in name else 1792.0).cuda()
            scales = {
                name: tensor.item()
                for name, tensor in bridge.export_hf_weights_modelopt(
                    models, cpu=True, show_progress=False
                )
                if name.endswith("_scale")
            }
            torch.distributed.barrier()

        # Only the MLA layer (the third) has a KV cache; FP8 scales are amax / 448.
        attention = "language_model.model.layers.2.self_attn"
        assert scales == {
            f"{attention}.q_scale": 1.0,
            f"{attention}.k_scale": 2.0,
            f"{attention}.v_scale": 4.0,
            f"{attention}.k_proj.k_scale": 2.0,
            f"{attention}.v_proj.v_scale": 4.0,
        }
