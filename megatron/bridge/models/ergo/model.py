# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Serializable decoder configuration and pipeline-stage builder for Amazon Ergo."""

import math
from copy import copy
from dataclasses import dataclass
from typing import ClassVar

import torch

from megatron.bridge.models.gpt.model_config import BridgeGPTModelConfig
from megatron.bridge.models.transformer_config import TransformerConfig
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.transformer.enums import LayerType
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.transformer_block import (
    TransformerBlockSubmodules,
    get_num_layers_to_build,
)
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
from megatron.core.transformer.utils import is_layer_window_attention
from megatron.training.models.gpt import GPTModelBuilder


@dataclass
class ErgoTransformerConfig(TransformerConfig):
    """Optional Q/K scaling applies only on the global NoPE layers."""

    ergo_global_attention_scale: float | None = None


@dataclass(kw_only=True)
class ErgoModelConfig(BridgeGPTModelConfig):
    """Build a mixed local/global, dense/MoE GPT decoder with Ergo's residual gates."""

    transformer_config_class: ClassVar[type] = ErgoTransformerConfig
    builder: ClassVar[str] = "megatron.bridge.models.ergo.model.ErgoModelBuilder"

    def finalize(self):
        cfg = self.transformer
        if cfg.context_parallel_size > 1 and cfg.cp_comm_type is None:
            cfg.cp_comm_type = "all_gather"
        super().finalize()
        if cfg.context_parallel_size > 1:
            for i in range(cfg.num_layers):
                comm = (
                    cfg.cp_comm_type[i] if isinstance(cfg.cp_comm_type, list) else cfg.cp_comm_type
                )
                local = is_layer_window_attention(cfg.window_size, cfg.window_attn_skip_freq, i + 1)
                if local and comm not in ("all_gather", "a2a"):
                    raise ValueError(
                        f"Ergo sliding-window layer {i + 1} requires all_gather or a2a CP."
                    )
        if cfg.expert_tensor_parallel_size != 1:
            raise ValueError(
                "Ergo's per-expert output RMSNorm requires expert_tensor_parallel_size=1."
            )
        if cfg.moe_shared_expert_overlap:
            raise ValueError(
                "Ergo's shared-expert post-normalization requires shared expert overlap off."
            )
        if cfg.transformer_impl != "transformer_engine" or not cfg.moe_grouped_gemm:
            raise ValueError("Ergo requires Transformer Engine attention and grouped expert GEMMs.")
        if not cfg.fp32_residual_connection or cfg.hidden_dropout or cfg.attention_dropout:
            raise ValueError("Ergo requires an FP32 residual stream and zero dropout.")
        if cfg.moe_apply_probs_on_input or cfg.moe_router_topk < 2:
            raise ValueError(
                "Ergo requires normalized top-k routing after expert output normalization."
            )


class ErgoRotaryEmbedding(RotaryEmbedding):
    """Preserve long-context phase accuracy while feeding FP32 angles to TE."""

    def get_freqs_non_repeated(self, max_seq_len: int, offset: int = 0):
        positions = torch.arange(
            offset, offset + max_seq_len, dtype=torch.float64, device=self.inv_freq.device
        )
        # Casting an unreduced angle to FP32 loses the low bits at long positions.
        # Reducing modulo 2π in FP64 preserves the reference sin/cos to FP32 accuracy.
        return torch.outer(positions, self.inv_freq.double()).remainder(2 * math.pi).float()


class ErgoModelBuilder(GPTModelBuilder):
    """Construct the local pipeline stage with Core's standard GPT training interface."""

    def build_model(self, pg_collection, pre_process=None, post_process=None, vp_stage=None):
        from megatron.bridge.models.ergo.layers import ErgoRMSNorm, ergo_layer_spec

        model_config = self._model_config
        cfg = model_config.transformer
        stage = {"vp_stage": vp_stage, "pp_rank": pg_collection.pp.rank()}
        if cfg.pipeline_model_parallel_layout is not None:
            layers = cfg.pipeline_model_parallel_layout.get_layer_id_list(
                layer_type=LayerType.decoder, **stage
            )
        else:
            offset = get_transformer_layer_offset(cfg, **stage)
            layers = range(offset, offset + get_num_layers_to_build(cfg, **stage))

        def layer_spec(index):
            if isinstance(cfg.moe_layer_freq, int):
                sparse = index % cfg.moe_layer_freq == 0
            else:
                sparse = cfg.moe_layer_freq[index]
            return ergo_layer_spec(
                cfg, sparse=sparse, global_attention=bool(cfg.no_rope_freq[index])
            )

        local_config = copy(model_config)
        local_config.transformer_layer_spec = TransformerBlockSubmodules(
            layer_specs=[layer_spec(index) for index in layers], layer_norm=ErgoRMSNorm
        )
        model = GPTModelBuilder(local_config).build_model(
            pg_collection, pre_process, post_process, vp_stage
        )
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
