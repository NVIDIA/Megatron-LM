# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DeepSeek-V4.1 text backbone on the unmodified Megatron Core ``HybridModel``."""

import torch

from megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_config import (
    DeepSeekV41TransformerConfig,
)
from megatron.bridge.models.deepseek.deepseek_v41.modeling.layers import (
    V41ForwardState,
    get_deepseek_v41_hybrid_stack_spec,
    get_deepseek_v41_layer_config_list,
)
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection


class DeepSeekV41HybridModel(HybridModel):
    """Embed, expand to the residual streams and run the DeepSeek-V4.1 hybrid layers.

    ``HybridModel`` keeps the embedding, the layer loop, the output head and checkpointing. This
    class supplies the per-layer configs of the custom DeepSeek-V4.1 layers and, around every
    forward pass, the state through which those layers hand tensors to each other.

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

    def _bind_forward_state(self, state: V41ForwardState | None) -> None:
        for layer in self.decoder.layers:
            layer.forward_state = state
        if self.post_process:
            self.decoder.final_norm.forward_state = state

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        decoder_input: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        inference_context: BaseInferenceContext | None = None,
        runtime_gather_output: bool | None = None,
        *,
        packed_seq_params: PackedSeqParams | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        """Run the language model on full sequences.

        The attention is causal within each document: a row of ``input_ids``, or with packed
        (``thd``) inputs each span of ``packed_seq_params``. ``attention_mask`` is not consulted.
        """
        if inference_context is not None or kwargs.get("inference_params") is not None:
            raise NotImplementedError("DeepSeek-V4.1 does not support cached inference yet.")
        if input_ids is None and self.config.engram_layers:
            raise ValueError("DeepSeek-V4.1 Engram requires input_ids, also with decoder_input.")

        self._bind_forward_state(V41ForwardState())
        try:
            if decoder_input is None:
                decoder_input = self.embedding(input_ids=input_ids, position_ids=position_ids)
            # Every residual stream starts as a copy of the token embedding.
            decoder_input = decoder_input.repeat(1, 1, self.config.mhc_num_residual_streams)
            return super().forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                decoder_input=decoder_input,
                labels=labels,
                runtime_gather_output=runtime_gather_output,
                packed_seq_params=packed_seq_params,
                **kwargs,
            )
        finally:
            # Do not keep a batch's activations alive between forward passes.
            self._bind_forward_state(None)
