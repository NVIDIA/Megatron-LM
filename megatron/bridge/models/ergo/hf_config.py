# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Read the released Ergo metadata on versions of Transformers that predate Ergo."""

from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

if "ergo" in CONFIG_MAPPING:
    ErgoConfig = CONFIG_MAPPING["ergo"]
else:

    class ErgoConfig(PretrainedConfig):
        """Metadata-only configuration for the Amazon-FMR Ergo safetensors format."""

        model_type = "ergo"
        attribute_map = {"local_attention_window": "sliding_window"}

        # HF save_pretrained omits default-valued entries. These are the public
        # ErgoConfig defaults, including its shorter pre-extension context.
        vocab_size: int = 262144
        hidden_size: int = 8192
        num_hidden_layers: int = 64
        num_attention_heads: int = 64
        num_key_value_heads: int = 8
        first_dense_intermediate_size: int = 32768
        num_dense_blocks: int = 1
        moe_intermediate_size: int = 4096
        shared_intermediate_size: int = 8192
        num_experts: int = 256
        num_experts_per_tok: int = 8
        moe_routed_scaling_factor: float = 8**0.5
        max_position_embeddings: int = 524288
        initializer_range: float = 0.02
        rms_norm_eps: float = 1e-12
        sliding_window: int = 512
        global_attention_every_n_layers: int = 4
        global_attention_scale: float | None = None

    AutoConfig.register("ergo", ErgoConfig)
