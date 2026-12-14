# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Toy EXAONE 4.5 checkpoints: exact HF -> Megatron -> HF round trips and a forward against Transformers."""

import pytest
import torch
from safetensors.torch import save_file
from transformers import Exaone4_5_ForConditionalGeneration
from transformers.models.exaone4_5.configuration_exaone4_5 import Exaone4_5_Config

from megatron.bridge.models import AutoBridge
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

IMAGE, VIDEO, VISION_START, VISION_END = 67, 68, 73, 74


def _toy_config(dtype: str) -> Exaone4_5_Config:
    """Four LLLG decoder layers with llama3 RoPE and one MTP layer; a two-block windowed vision tower."""
    return Exaone4_5_Config(
        architectures=["Exaone4_5_ForConditionalGeneration"],
        text_config={
            "model_type": "exaone4",
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 512,
            "sliding_window": 8,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "rope_parameters": {
                "rope_type": "llama3",
                "rope_theta": 1000000.0,
                "factor": 16.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
            "num_nextn_predict_layers": 1,
            "mtp_loss_scaling_factor": 0.05,
            "mtp_share_layers": True,
            "dtype": dtype,
        },
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 8,
            "num_key_value_heads": 4,
            "in_channels": 3,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            # Windows of 16 // 2 // 4 = 2 x 2 merged patches; block 1 attends over the whole image.
            "window_size": 16,
            "out_hidden_size": 64,
            "fullatt_block_indexes": [1],
            "dtype": dtype,
        },
        tie_word_embeddings=False,
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        vision_start_token_id=VISION_START,
        vision_end_token_id=VISION_END,
        vision_token_id=IMAGE,
        dtype=dtype,
    )


def _toy_state_dict(config: Exaone4_5_Config, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Random weights with the released checkpoint's tensor names, MTP layer included."""
    text, vision = config.text_config, config.vision_config
    hidden, head_dim = text.hidden_size, text.hidden_size // text.num_attention_heads
    vision_hidden = vision.hidden_size
    vision_head_dim = vision_hidden // vision.num_heads
    merged = vision_hidden * vision.spatial_merge_size**2
    generator = torch.Generator().manual_seed(1234)

    def matrix(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).mul_(0.05).to(dtype)

    def norm(size: int) -> torch.Tensor:
        return torch.randn(size, generator=generator).mul_(0.1).add_(1.0).to(dtype)

    def decoder_layer(prefix: str) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}.self_attn.q_proj.weight": matrix(
                text.num_attention_heads * head_dim, hidden
            ),
            f"{prefix}.self_attn.k_proj.weight": matrix(
                text.num_key_value_heads * head_dim, hidden
            ),
            f"{prefix}.self_attn.v_proj.weight": matrix(
                text.num_key_value_heads * head_dim, hidden
            ),
            f"{prefix}.self_attn.o_proj.weight": matrix(
                hidden, text.num_attention_heads * head_dim
            ),
            f"{prefix}.self_attn.q_norm.weight": norm(head_dim),
            f"{prefix}.self_attn.k_norm.weight": norm(head_dim),
            f"{prefix}.post_attention_layernorm.weight": norm(hidden),
            f"{prefix}.post_feedforward_layernorm.weight": norm(hidden),
            f"{prefix}.mlp.gate_proj.weight": matrix(text.intermediate_size, hidden),
            f"{prefix}.mlp.up_proj.weight": matrix(text.intermediate_size, hidden),
            f"{prefix}.mlp.down_proj.weight": matrix(hidden, text.intermediate_size),
        }

    state = {
        "model.language_model.embed_tokens.weight": matrix(text.vocab_size, hidden),
        "model.language_model.norm.weight": norm(hidden),
        "lm_head.weight": matrix(text.vocab_size, hidden),
        "mtp.fc.weight": matrix(hidden, 2 * hidden),
        "mtp.pre_fc_norm_embedding.weight": norm(hidden),
        "mtp.pre_fc_norm_hidden.weight": norm(hidden),
        "mtp.norm.weight": norm(hidden),
        "model.visual.patch_embed.proj.weight": matrix(
            vision_hidden,
            vision.in_channels,
            vision.temporal_patch_size,
            vision.patch_size,
            vision.patch_size,
        ),
        "model.visual.merger.ln_q.weight": norm(vision_hidden),
        "model.visual.merger.mlp.0.weight": matrix(merged, merged),
        "model.visual.merger.mlp.0.bias": matrix(merged),
        "model.visual.merger.mlp.2.weight": matrix(vision.out_hidden_size, merged),
        "model.visual.merger.mlp.2.bias": matrix(vision.out_hidden_size),
    }
    for index in range(text.num_hidden_layers):
        state.update(decoder_layer(f"model.language_model.layers.{index}"))
    state.update(decoder_layer("mtp.layers.0"))
    qkv_width = (vision.num_heads + 2 * vision.num_key_value_heads) * vision_head_dim
    for index in range(vision.depth):
        prefix = f"model.visual.blocks.{index}"
        state.update(
            {
                f"{prefix}.norm1.weight": norm(vision_hidden),
                f"{prefix}.norm2.weight": norm(vision_hidden),
                f"{prefix}.attn.qkv.weight": matrix(qkv_width, vision_hidden),
                f"{prefix}.attn.qkv.bias": matrix(qkv_width),
                f"{prefix}.attn.proj.weight": matrix(vision_hidden, vision_hidden),
                f"{prefix}.attn.proj.bias": matrix(vision_hidden),
                f"{prefix}.mlp.gate_proj.weight": matrix(vision.intermediate_size, vision_hidden),
                f"{prefix}.mlp.gate_proj.bias": matrix(vision.intermediate_size),
                f"{prefix}.mlp.up_proj.weight": matrix(vision.intermediate_size, vision_hidden),
                f"{prefix}.mlp.up_proj.bias": matrix(vision.intermediate_size),
                f"{prefix}.mlp.down_proj.weight": matrix(vision_hidden, vision.intermediate_size),
                f"{prefix}.mlp.down_proj.bias": matrix(vision_hidden),
            }
        )
    return state


def _write_checkpoint(path, config: Exaone4_5_Config, state: dict[str, torch.Tensor]) -> None:
    """Write the toy checkpoint on rank 0, then wait for it on every rank."""
    if torch.distributed.get_rank() == 0:
        config.save_pretrained(path)
        save_file(state, path / "model.safetensors")
    torch.distributed.barrier()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestExaone45WeightRoundTrip:
    """A toy checkpoint with the released layout converts to Megatron and back exactly."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "tensor_parallel_size,pipeline_parallel_size",
        [(1, 1), (2, 1), (1, 2)],
        ids=("tp1", "tp2", "pp2"),
    )
    def test_checkpoint_round_trips_exactly(
        self, tmp_path_dist_ckpt, tensor_parallel_size, pipeline_parallel_size
    ):
        ranks = tensor_parallel_size * pipeline_parallel_size
        if Utils.world_size % ranks:
            pytest.skip(f"Needs a multiple of {ranks} ranks.")
        Utils.initialize_model_parallel(tensor_parallel_size, pipeline_parallel_size)
        config = _toy_config("bfloat16")
        expected = _toy_state_dict(config, torch.bfloat16)

        name = f"exaone45_round_trip_tp{tensor_parallel_size}_pp{pipeline_parallel_size}"
        with TempNamedDir(tmp_path_dist_ckpt / name) as hf_path:
            _write_checkpoint(hf_path, config, expected)
            bridge = AutoBridge.from_hf_pretrained(hf_path, torch_dtype=torch.bfloat16)
            model_config = bridge.get_model_config()
            model_config.tensor_model_parallel_size = tensor_parallel_size
            model_config.pipeline_model_parallel_size = pipeline_parallel_size
            models = bridge.get_model(model_config, wrap_with_ddp=False)
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            assert tensor.dtype == expected[name].dtype, name
            assert torch.equal(tensor, expected[name]), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestExaone45ForwardMatchesTransformers:
    """Image and text logits of a toy checkpoint match Transformers' EXAONE 4.5 in FP32."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_image_and_text_logits_match(self, tmp_path_dist_ckpt):
        Utils.initialize_model_parallel(1, 1)
        # Attention enters the model-parallel RNG tracker's fork even without dropout.
        model_parallel_cuda_manual_seed(123)
        config = _toy_config("float32")
        merge = config.vision_config.spatial_merge_size
        grid = torch.tensor([[1, 8, 8]])
        num_image_tokens = int(grid.prod()) // merge**2
        input_ids = torch.tensor(
            [[5, 6, VISION_START] + [IMAGE] * num_image_tokens + [VISION_END, 7, 8, 9]]
        ).cuda()
        patch_dim = (
            config.vision_config.in_channels
            * config.vision_config.temporal_patch_size
            * config.vision_config.patch_size**2
        )
        pixel_values = torch.randn(
            int(grid.prod()), patch_dim, generator=torch.Generator().manual_seed(7)
        ).cuda()
        image_grid_thw = grid.cuda()

        with TempNamedDir(tmp_path_dist_ckpt / "exaone45_forward") as hf_path:
            _write_checkpoint(hf_path, config, _toy_state_dict(config, torch.float32))
            hf_model = (
                Exaone4_5_ForConditionalGeneration.from_pretrained(
                    hf_path, dtype=torch.float32, attn_implementation="eager"
                )
                .cuda()
                .eval()
            )
            bridge = AutoBridge.from_hf_pretrained(hf_path, torch_dtype=torch.float32)
            models = bridge.get_model(wrap_with_ddp=False, mixed_precision_wrapper=None)
            torch.distributed.barrier()
        model = models[0].eval()

        with torch.no_grad():
            expected = hf_model(
                input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw
            ).logits
            actual = model(
                input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw
            )

        assert actual.shape == expected.shape
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))
