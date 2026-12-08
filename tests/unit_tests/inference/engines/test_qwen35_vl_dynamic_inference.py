# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Dynamic inference tests for Qwen3.5 / Qwen3.8-VL vision + hybrid language models."""

import pytest
import torch

from megatron.bridge.models.qwen_vl.qwen35_vl_bridge import Qwen35VLBridge
from megatron.bridge.models.qwen_vl.qwen35_vl_builder import Qwen35VLModelBuilder
from megatron.core.inference.config import InferenceConfig, MambaInferenceStateConfig
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.engines.dynamic_engine import DynamicInferenceEngine
from megatron.core.inference.model_inference_wrappers.multimodal.qwen35_vl_inference_wrapper import (
    Qwen35VLInferenceWrapper,
)
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.inference.utils import InferenceMode
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import HAVE_FLA
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.inference.engines.batch_invariant_test_utils import DummyTokenizer
from tests.unit_tests.test_utilities import Utils

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.skipif(not HAVE_FLA, reason="FLA is not installed."),
]

IMAGE_TOKEN_ID = 240
VIDEO_TOKEN_ID = 241
VISION_START_ID = 242
VISION_END_ID = 243
VOCAB_SIZE = 256


def _build_qwen35_vl_model():
    """Build a small Qwen3.5/3.8-VL dense model (GDN + Gated Attention + ViT)."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

    hf_config = Qwen3_5Config(
        text_config=dict(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            vocab_size=VOCAB_SIZE,
            full_attention_interval=4,
            dtype="bfloat16",
            rope_parameters={"partial_rotary_factor": 0.25, "rope_theta": 10000000.0},
            rope_scaling={"mrope_section": [2, 1, 1]},
        ),
        vision_config=dict(
            depth=2,
            hidden_size=144,
            intermediate_size=288,
            num_heads=2,
            out_hidden_size=128,
            patch_size=16,
            temporal_patch_size=2,
            in_channels=3,
            spatial_merge_size=2,
            num_position_embeddings=256,
        ),
        tie_word_embeddings=False,
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        vision_start_token_id=VISION_START_ID,
        vision_end_token_id=VISION_END_ID,
    )
    model_config = Qwen35VLBridge().hf_config_to_model_config(hf_config)
    model_config.transformer.gdn_kernel_backend = "fla"
    model_config.transformer.gdn_pre_gated_delta_rule_fusion = False
    model_config.transformer.gdn_gated_output_norm_fusion = False
    model_config.transformer.bf16 = True
    model_config.transformer.params_dtype = torch.bfloat16
    model_config.transformer.gradient_accumulation_fusion = False
    model_config.transformer.attention_dropout = 0.0
    model_config.transformer.hidden_dropout = 0.0
    model_config.vision_cuda_graph_impl = "none"

    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    model = Qwen35VLModelBuilder(model_config).build_model(
        pg_collection, pre_process=True, post_process=True
    )
    return model.cuda().eval()


def _make_engine(model):
    mamba_state_cfg = MambaInferenceStateConfig.from_model(model, ssm_states_dtype=torch.float32)
    assert mamba_state_cfg is not None
    context = DynamicInferenceContext(
        model.language_model.config,
        InferenceConfig(
            require_gpu_local_cpu_affinity=False,
            unified_memory_level=0,
            max_sequence_length=256,
            max_requests=16,
            max_tokens=256,
            block_size_tokens=64,
            buffer_size_gb=0.25,
            mamba_memory_ratio=0.5,
            mamba_inference_state_config=mamba_state_cfg,
            materialize_only_last_token_logits=False,
            num_cuda_graphs=None,
            vision_embedding_cache_max_bytes=1 << 20,
            async_sched_mode="legacy",
        ),
    )
    tokenizer = DummyTokenizer(VOCAB_SIZE, bos=1, eod=VOCAB_SIZE - 1)
    tokenizer.convert_tokens_to_ids = {
        "<|image_pad|>": IMAGE_TOKEN_ID,
        "<|video_pad|>": VIDEO_TOKEN_ID,
    }.get
    wrapper = Qwen35VLInferenceWrapper(model, context)
    return DynamicInferenceEngine(TextGenerationController(wrapper, tokenizer), context)


def _make_pixels(grids: list[tuple[int, int, int]], *, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    patch_dim = 3 * 2 * 16 * 16
    grid_thw = torch.tensor(grids, device="cuda", dtype=torch.int32)
    total_patches = int(grid_thw.prod(dim=-1).sum().item())
    pixels = torch.randn(
        total_patches, patch_dim, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    return pixels, grid_thw


def _drain(engine, max_steps=32):
    finished = {}
    for _ in range(max_steps):
        if not engine.has_unfinished_requests():
            break
        result = engine.step_modern()
        for req in result["finished_requests"]:
            finished[req.request_id] = req
    assert not engine.has_unfinished_requests(), "Engine did not drain within max_steps."
    return finished


def _reference_logprobs(model, full_tokens, pixels=None, grid_thw=None):
    was_active = InferenceMode.is_active()
    if was_active:
        InferenceMode.unset_active()
    try:
        with torch.no_grad():
            logits = model(
                input_ids=full_tokens.unsqueeze(0),
                position_ids=None,
                attention_mask=None,
                pixel_values=pixels,
                image_grid_thw=grid_thw.long() if grid_thw is not None else None,
            )[0]
    finally:
        if was_active:
            InferenceMode.set_active()
    log_probs = torch.log_softmax(logits[:-1].float(), dim=-1)
    targets = full_tokens[1:]
    return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def test_qwen35_vl_dynamic_inference_prefill_decode_matches_model_forward():
    """Prefill + autoregressive decode logprobs with images & 3D MRoPE match model.forward."""
    Utils.initialize_model_parallel(1, 1)
    try:
        torch.cuda.set_device(Utils.rank % torch.cuda.device_count())
        model_parallel_cuda_manual_seed(123)
        torch.manual_seed(123)
        model = _build_qwen35_vl_model()
        engine = _make_engine(model)

        # Single image (1x4x6 -> 6 visual tokens) + compact placeholder expansion.
        pix_a, grid_a = _make_pixels([(1, 4, 6)], seed=11)
        prompt_a = [1, 5, VISION_START_ID, IMAGE_TOKEN_ID, VISION_END_ID, 10, 11, 12, 13, 14]

        # Two images (1x4x4 -> 4 tokens, 1x6x4 -> 6 tokens) + pre-expanded prompt.
        pix_b, grid_b = _make_pixels([(1, 4, 4), (1, 6, 4)], seed=22)
        prompt_b = (
            [2, 7, VISION_START_ID]
            + [IMAGE_TOKEN_ID] * 4
            + [VISION_END_ID, 20, 21, VISION_START_ID]
            + [IMAGE_TOKEN_ID] * 6
            + [VISION_END_ID, 22, 23, 24]
        )

        # Co-batched pure-text request in the same dynamic inference batch.
        prompt_text = [3, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40]

        params = SamplingParams(
            num_tokens_to_generate=4, top_k=1, termination_id=-1, return_log_probs=True
        )
        engine.add_request(1, prompt_a, params, imgs=pix_a, imgs_sizes=grid_a)
        engine.add_request(
            2, prompt_b, params, imgs=pix_b, imgs_sizes=grid_b, media_tokens_preexpanded=True
        )
        engine.add_request(3, prompt_text, params)

        finished = _drain(engine)
        assert set(finished) == {1, 2, 3}

        expected_a_tokens = (
            [1, 5, VISION_START_ID] + [IMAGE_TOKEN_ID] * 6 + [VISION_END_ID, 10, 11, 12, 13, 14]
        )
        assert finished[1].prompt_tokens.tolist() == expected_a_tokens
        assert finished[2].prompt_tokens.tolist() == prompt_b
        assert finished[3].prompt_tokens.tolist() == prompt_text

        for req_id, pix, grid in ((1, pix_a, grid_a), (2, pix_b, grid_b), (3, None, None)):
            rec = finished[req_id]
            full_tokens = torch.tensor(
                rec.prompt_tokens.tolist() + list(rec.generated_tokens),
                device="cuda",
                dtype=torch.long,
            )
            ref_lp = _reference_logprobs(model, full_tokens, pixels=pix, grid_thw=grid)
            actual_lp = torch.tensor(
                list(rec.prompt_log_probs) + list(rec.generated_log_probs),
                device="cuda",
                dtype=torch.float32,
            )
            assert actual_lp.shape == ref_lp.shape
            torch.testing.assert_close(actual_lp, ref_lp, atol=4e-2, rtol=4e-2)

        # Mixed prefill + decode: step request 10 through prefill + 1 decode, then inject
        # request 11 (reusing cached image A) while request 10 is still decoding.
        engine.reset()
        engine.add_request(10, prompt_a, params, imgs=pix_a, imgs_sizes=grid_a)
        engine.step_modern()
        engine.step_modern()
        engine.add_request(
            11, prompt_b, params, imgs=pix_b, imgs_sizes=grid_b, media_tokens_preexpanded=True
        )
        mixed_finished = _drain(engine)
        assert set(mixed_finished) == {10, 11}
        for req_id, pix, grid in ((10, pix_a, grid_a), (11, pix_b, grid_b)):
            rec = mixed_finished[req_id]
            full_tokens = torch.tensor(
                rec.prompt_tokens.tolist() + list(rec.generated_tokens),
                device="cuda",
                dtype=torch.long,
            )
            ref_lp = _reference_logprobs(model, full_tokens, pixels=pix, grid_thw=grid)
            actual_lp = torch.tensor(
                list(rec.prompt_log_probs) + list(rec.generated_log_probs),
                device="cuda",
                dtype=torch.float32,
            )
            torch.testing.assert_close(actual_lp, ref_lp, atol=4e-2, rtol=4e-2)
    finally:
        Utils.destroy_model_parallel()
