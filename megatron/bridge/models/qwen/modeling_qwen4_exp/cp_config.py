# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Opt-in configuration for fully sharded Qwen4-Exp multimodal SFT."""

from copy import copy
from dataclasses import dataclass

import torch

from megatron.bridge.models.qwen.qwen4_exp_config import (
    Qwen4ExpTransformerConfig,
    Qwen4ExpVLModelConfig,
)


@dataclass
class Qwen4ExpContextParallelTransformerConfig(Qwen4ExpTransformerConfig):
    """Select the frozen EP table and the model-owned context layout."""

    qwen4_long_context: bool = True


@dataclass(kw_only=True)
class Qwen4ExpContextParallelVLModelConfig(Qwen4ExpVLModelConfig):
    """Released VLM architecture with static headwise CP and expert-parallel PLE."""

    builder = "megatron.bridge.models.qwen.modeling_qwen4_exp.sft_builder.Qwen4ExpSFTBuilder"
    transformer_config_class = Qwen4ExpContextParallelTransformerConfig

    @classmethod
    def from_release(
        cls,
        config: Qwen4ExpVLModelConfig,
        *,
        context_parallel_size: int,
        expert_model_parallel_size: int,
        seq_length: int,
    ) -> "Qwen4ExpContextParallelVLModelConfig":
        """Preserve the release architecture and checkpoint mapping, then select a topology."""
        if not isinstance(config, Qwen4ExpVLModelConfig):
            raise TypeError("A Qwen4-Exp vision-language checkpoint is required.")
        data = config.as_dict()
        data["_target_"] = f"{cls.__module__}.{cls.__name__}"
        data["_builder_"] = cls.builder
        nested = cls.transformer_config_class
        data["transformer"]["_target_"] = f"{nested.__module__}.{nested.__name__}"
        model = cls.from_dict(data)
        model.context_parallel_size = context_parallel_size
        model.expert_model_parallel_size = expert_model_parallel_size
        model.expert_tensor_parallel_size = 1
        model.tensor_model_parallel_size = model.pipeline_model_parallel_size = 1
        model.sequence_parallel = False
        model.seq_length = model.max_seq_length_per_sample = seq_length
        model.bf16 = True
        model.fp16 = False
        model.params_dtype = torch.bfloat16
        model.ple_freeze_ngram_embeddings = True
        model.ple_embedding_sharding = "ep"
        model.init_model_with_meta_device = True
        model.calculate_per_token_loss = True
        # Wide gated residuals and the routed MLP dominate saved activations at 131K.
        model.recompute_granularity = "full"
        model.recompute_method = "uniform"
        model.recompute_num_layers = 1
        model.finalize()
        return model

    def _validate_qwen4_exp(self) -> None:
        # The release validator bundles architecture checks with its CP1-only guard.
        # Validate its CP1 reference configuration, then check the execution topology
        # separately. The actual nested transformer has already finalized at its real CP.
        # HF preparation attaches process groups and checkpoint readers to pre-wrap
        # hooks. Only the scalar topology settings need an independent copy.
        reference = copy(self)
        reference.transformer = copy(self.transformer)
        reference.context_parallel_size = 1
        if self.recompute_granularity is not None:
            if (self.recompute_granularity, self.recompute_method, self.recompute_num_layers) != (
                "full",
                "uniform",
                1,
            ):
                raise ValueError("Use one-layer uniform recomputation for Qwen4-Exp SFT.")
            reference.recompute_granularity = None
        Qwen4ExpVLModelConfig._validate_qwen4_exp(reference)
        if self.tensor_model_parallel_size != 1 or self.sequence_parallel:
            raise ValueError("The Qwen4-Exp long-context recipe requires TP1 without SP.")
        size = self.context_parallel_size
        if size < 1 or self.seq_length < 1 or self.seq_length % (2 * size):
            raise ValueError("The physical sequence length must be a multiple of 2 * CP.")
        if self.linear_num_key_heads % size or self.linear_num_value_heads % size:
            raise ValueError("Each CP rank needs whole GDN key and value heads.")
        if self.params_dtype != torch.bfloat16 or not self.bf16:
            raise ValueError("The Qwen4-Exp long-context recipe requires BF16.")
        if self.ple_embedding_sharding != "ep" or not self.ple_freeze_ngram_embeddings:
            raise ValueError("The Qwen4-Exp long-context recipe requires a frozen EP n-gram table.")
