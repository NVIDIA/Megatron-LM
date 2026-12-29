# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A warm prefix cache from image A must not change what image B generates.

Real (tiny, random-weight) LLaVA engine with prefix caching. Each trial runs, from an empty cache:

1. image A, then image B. B reuses the text-only blocks before the image that A cached;
2. image B alone.

B's output in (1) must match B's output in (2).

The prompt is sized so the tokens recomputed after the cache hit (the tail of the prompt, from
the cached prefix through the image and the end of the prompt) are long. Short tails can differ
at bf16 precision because the matmul and attention kernels are picked by token count, and that
is not what this test measures.
"""

import copy
import random

import pytest
import torch

from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.engines import DynamicInferenceEngine
from megatron.core.inference.model_inference_wrappers.multimodal.vlm_inference_wrapper import (
    VLMInferenceWrapper,
)
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.models.multimodal.llava_model import LLaVAModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import attention
from megatron.core.transformer.spec_utils import ModuleSpec, get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.single_rank

VOCAB = 4096
MEDIA_TOKEN = 4090
BLOCK_SIZE = 256
PATCH_DIM = 16
IMAGE_PATCHES = 1024  # a 32x32 grid of patches, so 1024 embeddings
TEXT_TOKENS = 3000  # the image starts mid-block, so the last text block is recomputed
NUM_GENERATED = 16
# The tail recomputed after the cache hit must be long enough for bitwise-stable kernels.
MIN_TAIL_TOKENS = 512


class _Tokenizer:
    """Prompts are token lists and nothing is detokenized, so only ids matter."""

    vocab_size = VOCAB
    bos = 1
    eod = VOCAB - 1
    pad = 0

    def convert_tokens_to_ids(self, token):
        return MEDIA_TOKEN

    def tokenize(self, prompt):
        return list(prompt)

    def detokenize(self, tokens, skip_special_tokens=False):
        return " ".join(str(int(t)) for t in tokens)


def _flash_attention_version():
    # FA4 cannot split the KV cache on Hopper (SM 9.x) and FA3 is not always installed.
    if torch.cuda.get_device_capability()[0] < 10:
        return 2
    return 4 if attention.HAVE_FA4 else 3


def _build_engine():
    def config(layers, hidden, heads):
        return TransformerConfig(
            num_layers=layers,
            hidden_size=hidden,
            num_attention_heads=heads,
            ffn_hidden_size=4 * hidden,
            params_dtype=torch.bfloat16,
            pipeline_dtype=torch.bfloat16,
            bf16=True,
            flash_attention_version=_flash_attention_version(),
            use_cpu_initialization=True,
            inference_rng_tracker=True,
            attention_dropout=0.0,
            hidden_dropout=0.0,
        )

    language = config(4, 256, 4)
    vision = config(2, 128, 4)
    projection = config(1, 256, 1)
    language.language_model_type = "dummy"
    vision.vision_model_type = "radio"

    max_sequence_length = -(-(TEXT_TOKENS + IMAGE_PATCHES + 64) // BLOCK_SIZE) * BLOCK_SIZE
    submodules = get_gpt_layer_with_transformer_engine_submodules()
    layer = ModuleSpec(module=TransformerLayer, submodules=submodules)
    torch.manual_seed(887)
    model = (
        LLaVAModel(
            language_transformer_config=language,
            language_transformer_layer_spec=layer,
            language_vocab_size=VOCAB,
            language_max_sequence_length=max_sequence_length,
            language_position_embedding_type="rope",
            vision_transformer_config=vision,
            vision_transformer_layer_spec=copy.deepcopy(layer),
            drop_vision_class_token=True,
            vision_projection_config=projection,
            vision_projection_layer_spec=copy.deepcopy(get_submodules(submodules.mlp)),
            img_h=PATCH_DIM * 2,
            img_w=PATCH_DIM * 2,
            patch_dim=PATCH_DIM,
            dynamic_resolution=True,
            class_token_len=0,
            radio_disable_cpe=True,
        )
        .cuda()
        .to(torch.bfloat16)
        .eval()
    )
    context = DynamicInferenceContext(
        language,
        InferenceConfig(
            max_sequence_length=max_sequence_length,
            buffer_size_gb=0.5,
            block_size_tokens=BLOCK_SIZE,
            max_requests=4,
            max_tokens=max_sequence_length,
            enable_prefix_caching=True,
            unified_memory_level=0,
        ),
    )
    wrapper = VLMInferenceWrapper(model, context)
    wrapper.prep_model_for_inference()
    return DynamicInferenceEngine(TextGenerationController(wrapper, _Tokenizer()), context)


def _image(seed):
    generator = torch.Generator().manual_seed(seed)
    side = int(IMAGE_PATCHES**0.5)
    return {
        "imgs": torch.randn(1, IMAGE_PATCHES, 3 * PATCH_DIM**2, generator=generator).to(
            torch.bfloat16
        ),
        "imgs_sizes": torch.tensor([[PATCH_DIM * side, PATCH_DIM * side]], dtype=torch.int32),
    }


def _generate(engine, request_id, prompt, media):
    """Run one request to completion; return (num_cached_tokens, tokens, log_probs)."""
    params = SamplingParams(
        num_tokens_to_generate=NUM_GENERATED,
        termination_id=-1,
        top_k=1,
        return_log_probs=True,
        skip_prompt_log_probs=True,
    )
    engine.add_request(request_id, list(prompt), params, **media)
    finished = None
    for _ in range(NUM_GENERATED + 1024):
        for request in engine.step_modern()["finished_requests"]:
            if request.request_id == request_id:
                finished = request
        if not engine.has_unfinished_requests():
            break
    assert finished is not None, "request did not finish"
    return (
        finished.num_cached_tokens,
        [int(token) for token in finished.generated_tokens],
        [float(x) for x in finished.generated_log_probs],
    )


class TestVLMPrefixCacheAccuracy:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)
        InferenceMode.set_active()
        self.engine = _build_engine()

    def teardown_method(self, method):
        InferenceMode.unset_active()
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_image_after_warm_cache_matches_cold_image(self, seed):
        engine = self.engine
        rng = random.Random(seed)
        prompt = [rng.randrange(10, 4000) for _ in range(TEXT_TOKENS)] + [MEDIA_TOKEN]
        image_a, image_b = _image(seed * 2 + 1), _image(seed * 2 + 2)

        cached_text_tokens = TEXT_TOKENS // BLOCK_SIZE * BLOCK_SIZE
        # The prompt's expanded length is the text plus one token per image embedding.
        tail = TEXT_TOKENS + IMAGE_PATCHES - cached_text_tokens
        assert tail >= MIN_TAIL_TOKENS

        with torch.inference_mode():
            engine.reset()
            cached, _, _ = _generate(engine, 1, prompt, image_a)
            assert cached == 0
            # B follows A on the same engine: it must reuse the text-only blocks A cached.
            cached, warm_tokens, warm_log_probs = _generate(engine, 2, prompt, image_b)
            assert cached == cached_text_tokens, (
                f"B should reuse exactly the {cached_text_tokens} text-only tokens before the "
                f"image, reused {cached}"
            )

            engine.reset()
            cached, cold_tokens, cold_log_probs = _generate(engine, 3, prompt, image_b)
            assert cached == 0

        assert len(cold_tokens) == NUM_GENERATED
        assert warm_tokens == cold_tokens
        torch.testing.assert_close(
            torch.tensor(warm_log_probs), torch.tensor(cold_log_probs), atol=1e-2, rtol=0
        )
