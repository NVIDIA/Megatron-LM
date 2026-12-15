# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Build Amazon Ergo with the native Megatron Core HybridModel."""

from megatron.bridge.models.common.hybrid import BridgeHybridModelBuilder
from megatron.bridge.models.ergo.modeling.attention import ErgoRotaryEmbedding
from megatron.bridge.models.ergo.modeling.layer_specs import ergo_stack_spec
from megatron.core.transformer.module import mark_keep_in_fp32


class ErgoModelBuilder(BridgeHybridModelBuilder):
    """Build a Core HybridModel with Ergo's rotary precision and FP32 embeddings."""

    def _resolve_hybrid_stack_spec(self):
        return ergo_stack_spec(self._model_config.transformer)

    def build_model(self, pg_collection, pre_process=None, post_process=None, vp_stage=None):
        model_config = self._model_config
        cfg = model_config.transformer
        model = super().build_model(pg_collection, pre_process, post_process, vp_stage)
        model.rotary_pos_emb = ErgoRotaryEmbedding(
            kv_channels=cfg.kv_channels,
            rotary_percent=model_config.rotary_percent,
            rotary_interleaved=True,
            rotary_base=model_config.rotary_base,
            use_cpu_initialization=cfg.use_cpu_initialization,
            cp_group=pg_collection.cp,
        )
        if model.pre_process:
            embedding = model.embedding.word_embeddings.weight
            embedding.data = embedding.data.float()
            mark_keep_in_fp32(embedding)
        return model
