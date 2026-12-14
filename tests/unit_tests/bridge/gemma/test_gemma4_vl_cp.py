# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Distributed GPU regression tests for Gemma 4 VL context parallelism (#10333)."""

import os
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.gemma.gemma_vl.gemma4_vl_config import Gemma4VLTransformerConfig
from megatron.bridge.models.gemma.gemma_vl.modeling_gemma4_vl.model import Gemma4VLModel
from megatron.bridge.models.gemma.modeling_gemma4.model import Gemma4TEDotProductAttention
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnMaskType
from tests.unit_tests.test_utilities import Utils


def _make_gemma4_vl_config(*, cp_size: int, bidirectional: str | None) -> Gemma4VLTransformerConfig:
    """Build a minimal Gemma 4 MoE VL config for CP regression testing."""
    cfg = Gemma4VLTransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=2,
        num_query_groups=2,
        kv_channels=64,
        ffn_hidden_size=256,
        context_parallel_size=cp_size,
        window_size=1024,
        interleaved_attn_pattern=(1, 1),
        text_config=SimpleNamespace(
            use_bidirectional_attention=bidirectional, pad_token_id=0, hidden_size=128
        ),
        image_token_id=258880,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    cfg.finalize()
    return cfg


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestGemma4VLContextParallel:
    """Verify Gemma 4 MoE VL CP validation and causal sliding-window execution on GPU."""

    def setup_method(self):
        """Initialize distributed process groups with CP=2 when world_size >= 2."""
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        cp_size = 2 if world_size >= 2 else 1
        Utils.initialize_model_parallel(context_parallel_size=cp_size)
        model_parallel_cuda_manual_seed(42)

    def teardown_method(self):
        """Destroy model parallel process groups."""
        Utils.destroy_model_parallel()

    def test_vision_bidirectional_rejected_under_cp(self):
        """CP > 1 with use_bidirectional_attention='vision' fails fast at construction."""
        groups = ProcessGroupCollection.use_mpu_process_groups()
        cp_size = groups.cp.size()
        if cp_size < 2:
            pytest.skip("requires world_size >= 2 for context_parallel_size >= 2")

        config = _make_gemma4_vl_config(cp_size=cp_size, bidirectional="vision")

        with pytest.raises(ValueError, match="use_bidirectional_attention='vision'"):
            Gemma4TEDotProductAttention(
                config=config,
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                attention_type="self",
                pg_collection=groups,
            )

        with pytest.raises(ValueError, match="use_bidirectional_attention='vision'"):
            Gemma4VLModel(
                config=config,
                pre_process=False,
                post_process=False,
                build_language_model=lambda **kw: SimpleNamespace(
                    share_embeddings_and_output_weights=False,
                    shared_embedding_or_output_weight=lambda: None,
                ),
                pg_collection=groups,
            )

    def test_causal_vl_sliding_window_runs_under_cp(self):
        """CP >= 1 with causal vision attention runs TE sliding-window forward and backward."""
        groups = ProcessGroupCollection.use_mpu_process_groups()
        cp_size = groups.cp.size()
        config = _make_gemma4_vl_config(cp_size=cp_size, bidirectional=None)

        class _SingleSlidingLM(Gemma4TEDotProductAttention):
            """Minimal language-model wrapper forwarding decoder_input to TE sliding attention."""

            share_embeddings_and_output_weights = False
            shared_embedding_or_output_weight = staticmethod(lambda: None)

            def forward(
                self,
                input_ids=None,
                position_ids=None,
                attention_mask=None,
                decoder_input=None,
                **kwargs,
            ):
                """Run causal sliding-window TE attention over CP-sliced hidden states."""
                del input_ids, position_ids, kwargs
                seq_len, batch_size, _ = decoder_input.shape
                qkv = decoder_input.view(seq_len, batch_size, 2, 64)
                return super().forward(qkv, qkv, qkv, attention_mask, AttnMaskType.causal)

        attn = _SingleSlidingLM(
            config=config,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
            cp_comm_type="a2a",
            pg_collection=groups,
        ).cuda()
        model = Gemma4VLModel(
            config=config,
            pre_process=False,
            post_process=False,
            build_language_model=lambda **kw: attn,
            pg_collection=groups,
        )

        seq_len = 256
        ids = torch.full((1, seq_len), 2, dtype=torch.long, device="cuda")
        ids[:, 64:80] = config.image_token_id
        embeds = torch.randn(
            seq_len, 1, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True
        )
        out = model(input_ids=ids, inputs_embeds=embeds)
        assert out.shape == (seq_len // cp_size, 1, 128)
        assert torch.isfinite(out).all()
        out.float().sum().backward()
        assert embeds.grad is not None
        assert torch.isfinite(embeds.grad).all()
