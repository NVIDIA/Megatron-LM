# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MTP speculative decoding of an MLA model with CUDA graphs, at TP=2 on exactly two ranks."""

from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.engines.dynamic_engine import DynamicInferenceEngine
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.backends import get_backend_from_config
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_inference_spec,
    get_gpt_mtp_block_spec_for_backend,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_config import MLATransformerConfig
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars


class TestMLAMTPCudaGraphInference:
    """MTP speculative decoding of an MLA model in the dynamic engine, at TP=2 with sequence
    parallelism and with CUDA graphs.

    Dynamic-batching MLA attends over its latent cache, so an MLA head drafts on the MTP draft KV
    plane: each draft appends its latent there and attends over the request's draft history,
    applying MLA's RoPE at the draft's position. A head whose one MLA layer drafts every depth
    gets the plane, whether repeated or of a single layer (as DeepSeek-V3 checkpoints have); a
    head with a layer per depth gets none, and the controller rejects it.
    """

    TP_SIZE = 2
    VOCAB_SIZE = 128
    MAX_SEQ_LEN = 256

    @classmethod
    def setup_class(cls):
        # The pairs profile allows skips, so a wrong world size must fail rather than skip.
        assert Utils.world_size == cls.TP_SIZE, f"runs at exactly {cls.TP_SIZE} ranks"
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=cls.TP_SIZE, pipeline_model_parallel_size=1
        )

    @classmethod
    def teardown_class(cls):
        delete_cuda_graphs()
        SymmetricMemoryManager.destroy()  # its buffers are registered on this TP group
        Utils.destroy_model_parallel()

    def teardown_method(self):
        InferenceMode.unset_active()  # the engine activates it
        delete_cuda_graphs()

    def _build_model(
        self, *, mtp_num_layers=1, mtp_use_repeated_layer=True, cache_mla_latents=True
    ):
        # The model sets the NVTE attention variables from its config; drop any set before.
        clear_nvte_env_vars()
        model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)
        config = MLATransformerConfig(
            num_layers=2,
            hidden_size=512,
            ffn_hidden_size=512,
            num_attention_heads=16,
            # FlashMLA decodes latents of kv_lora_rank 512 with a 64-dim RoPE part.
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_head_dim=64,
            qk_pos_emb_head_dim=64,
            v_head_dim=128,
            qk_layernorm=True,
            rope_type="rope",
            cache_mla_latents=cache_mla_latents,
            # Transformer Engine picks the backend of attention without an inference context.
            # Dynamic prefill runs the newest FlashAttention installed (no flash_attention_version
            # pinned).
            attention_backend=AttnBackend.auto,
            normalization="RMSNorm",
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            # The inference-optimized layers require sequence parallelism at TP > 1.
            transformer_impl="inference_optimized",
            tensor_model_parallel_size=self.TP_SIZE,
            sequence_parallel=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            mtp_num_layers=mtp_num_layers,
            mtp_use_repeated_layer=mtp_use_repeated_layer,
            cuda_graph_impl="local",
        )
        layer_spec = get_gpt_layer_with_inference_spec(
            qk_layernorm=True, multi_latent_attention=True
        )
        return GPTModel(
            config=config,
            transformer_layer_spec=layer_spec,
            vocab_size=self.VOCAB_SIZE,
            max_sequence_length=self.MAX_SEQ_LEN,
            parallel_output=True,
            pre_process=True,
            post_process=True,
            # The head's norms and projection come from the layers' (inference-optimized) backend.
            mtp_block_spec=get_gpt_mtp_block_spec_for_backend(
                config=config, spec=layer_spec, backend=get_backend_from_config(config)
            ),
            # MLA applies its own RoPE; GPTModel then builds none.
            position_embedding_type="rope",
        ).eval()

    def _build_engine(self, model, num_speculative_tokens=2):
        context = DynamicInferenceContext(
            model_config=model.config,
            inference_config=InferenceConfig(
                max_sequence_length=self.MAX_SEQ_LEN,
                buffer_size_gb=0.1,
                materialize_only_last_token_logits=False,
                num_speculative_tokens=num_speculative_tokens,
                block_size_tokens=64,  # required with cached MLA latents
                max_requests=16,
                max_tokens=512,
                num_cuda_graphs=2,
                unified_memory_level=0,
            ),
        )
        wrapped = GPTInferenceWrapper(model, context)
        wrapped.model_is_pipeline_parallel = False
        mock_tokenizer = mock.Mock(eod=self.VOCAB_SIZE - 1)
        ctrl = TextGenerationController(inference_wrapped_model=wrapped, tokenizer=mock_tokenizer)
        return DynamicInferenceEngine(ctrl, context)

    @torch.inference_mode()
    def test_head_with_a_layer_per_depth_is_rejected(self):
        """Each depth's own MLA layer would need a plane of its own, so such a head gets none,
        and an MLA head cannot draft without one."""
        model = self._build_model(mtp_num_layers=2, mtp_use_repeated_layer=False)
        with pytest.raises(ValueError, match="MLA MTP heads need the MTP draft KV cache"):
            self._build_engine(model, num_speculative_tokens=2)
