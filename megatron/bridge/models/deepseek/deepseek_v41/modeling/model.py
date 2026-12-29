# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DeepSeek-V4.1 text backbone on the unmodified Megatron Core ``HybridModel``."""

from megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_config import (
    DeepSeekV41TransformerConfig,
)
from megatron.bridge.models.deepseek.deepseek_v41.modeling.layers import (
    get_deepseek_v41_layer_config_list,
)
from megatron.bridge.models.deepseek.deepseek_v41.modeling.stack import (
    get_deepseek_v41_hybrid_stack_spec,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossAutoScaler


class DeepSeekV41HybridModel(HybridModel):
    """Megatron Core's ``HybridModel`` with the DeepSeek-V4.1 layers and layer loop.

    ``HybridModel`` keeps the embedding, the output head, the pipeline-stage allocation and
    checkpointing. This class supplies the per-layer configs of the custom DeepSeek-V4.1 layers
    and the stack that runs them (:class:`~.stack.DeepSeekV41Stack`).

    The attention is causal within each document: a row of ``input_ids``, or with packed
    (``thd``) inputs each span of ``packed_seq_params``; ``attention_mask`` is not consulted.
    Vision inputs, the DSpark draft head and cached inference are not part of this model.
    """

    def __init__(
        self,
        config: DeepSeekV41TransformerConfig,
        *,
        vocab_size: int,
        max_sequence_length: int,
        pg_collection: ProcessGroupCollection,
        **kwargs: object,
    ) -> None:
        if (config.dsa_indexer_loss_coeff or 0.0) > 0:
            # The pipeline schedule gives the indexer loss the backward scale of the main loss.
            config.experimental_attention_variant_loss_scale_func = (
                DSAIndexerLossAutoScaler.set_loss_scale
            )
        super().__init__(
            config=config,
            hybrid_stack_spec=get_deepseek_v41_hybrid_stack_spec(),
            vocab_size=vocab_size,
            max_sequence_length=max_sequence_length,
            hybrid_layer_config_list=get_deepseek_v41_layer_config_list(config),
            position_embedding_type="none",
            pg_collection=pg_collection,
            **kwargs,
        )


__all__ = ["DeepSeekV41HybridModel"]
