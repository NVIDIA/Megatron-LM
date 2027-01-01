# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Thinker language stack receiving composed audio, image and text embeddings."""

from contextvars import ContextVar

import torch

from megatron.bridge.models.qwen.qwen3.modeling.utils import split_deepstack_embs
from megatron.bridge.models.qwen.qwen3_omni.modeling.deepstack import add_deepstack_rows
from megatron.bridge.models.qwen.qwen35.modeling.hybrid_model import Qwen35VLHybridLanguageModel
from megatron.core import tensor_parallel
from megatron.core.transformer.transformer_layer import MoETransformerLayer

# Core's layer interface does not carry the sparse vision rows. Scope their
# lifetime to one invocation, including nested forwards and exception paths.
_VISUAL: ContextVar[tuple[torch.Tensor, tuple[torch.Tensor, ...]] | None] = ContextVar(
    "qwen3_omni_visual", default=None
)


def _scatter_visual_rows(mask, features, group):
    """Split CP-local rows in batch order and restore their full gradients on each TP rank."""
    # Every rank computes the same merged features. Slicing alone drops gradients
    # from other sequence shards, including all rows on a text-only shard.
    replicated = [
        tensor_parallel.copy_to_tensor_model_parallel_region(rows, group=group) for rows in features
    ]
    return split_deepstack_embs(
        mask, replicated, tp_size=group.size(), tp_rank=group.rank(), sequence_parallel=True
    )


class ThinkerMoELayer(MoETransformerLayer):
    """Inject DeepStack outputs after each corresponding attention/MoE pair."""

    def forward_interface(self, hidden_states, aux_inputs):
        """Add the visual residual for this block and preserve the auxiliary output."""
        output, aux = super().forward_interface(hidden_states, aux_inputs)
        payload = _VISUAL.get()
        index = self.layer_number // 2 - 1
        if payload is None or index >= len(payload[1]):
            return output, aux
        indices, features = payload
        return add_deepstack_rows(output, indices, features[index]), aux


class ThinkerLanguageModel(Qwen35VLHybridLanguageModel):
    """Use absolute multimodal positions and the native Hybrid output processor."""

    def forward(
        self,
        input_ids,
        position_ids,
        attention_mask=None,
        *,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
        packed_seq_params=None,
        output_processor=None,
        output_processor_context=None,
        **kwargs,
    ):
        """Scope sparse visual features to this invocation of the language model."""
        if output_processor is None and output_processor_context is not None:
            raise ValueError("output_processor_context requires output_processor")
        if (visual_pos_masks is None) != (deepstack_visual_embeds is None):
            raise ValueError("DeepStack requires both visual positions and features")
        if position_ids.shape != (3, *input_ids.shape):
            raise ValueError("Expected absolute mRoPE positions [3, batch, sequence]")
        if (
            self.config.context_parallel_size > 1
            and getattr(packed_seq_params, "qkv_format", None) != "thd"
        ):
            raise NotImplementedError("Thinker CP requires pre-sharded THD positions")
        if self.config.sequence_parallel:
            group = self.pg_collection.tp
            if input_ids.size(1) % group.size():
                raise ValueError("Sequence length must be divisible by tensor parallel size")
            inputs = kwargs.get("decoder_input")
            if inputs is not None:
                if inputs.shape[:2] != (input_ids.size(1), input_ids.size(0)):
                    raise ValueError("Expected CP-local decoder inputs before sequence parallelism")
                kwargs["decoder_input"] = tensor_parallel.scatter_to_sequence_parallel_region(
                    inputs, group=group
                ).contiguous()
        payload = None
        if deepstack_visual_embeds is not None:
            if visual_pos_masks.dtype != torch.bool or visual_pos_masks.shape != input_ids.shape:
                raise ValueError("Expected one boolean visual flag per input token")
            if len(deepstack_visual_embeds) > self.config.num_layers // 2:
                raise ValueError("More DeepStack inputs than Thinker blocks")
            if self.config.recompute_granularity == "full":
                raise NotImplementedError(
                    "Full layer recomputation cannot restore DeepStack inputs"
                )
            indices = visual_pos_masks.flatten().nonzero(as_tuple=True)[0]
            expected = (indices.numel(), self.config.hidden_size)
            if any(feature.shape != expected for feature in deepstack_visual_embeds):
                raise ValueError(
                    "Expected one hidden vector per visual position and DeepStack layer"
                )
            if self.config.sequence_parallel:
                local_mask, deepstack_visual_embeds = _scatter_visual_rows(
                    visual_pos_masks, deepstack_visual_embeds, group
                )
                indices = local_mask.flatten().nonzero(as_tuple=True)[0]
            payload = indices, tuple(deepstack_visual_embeds)
        token = _VISUAL.set(payload)
        try:
            return super().forward(
                input_ids,
                position_ids,
                attention_mask,
                packed_seq_params=packed_seq_params,
                output_processor=output_processor,
                output_processor_context=output_processor_context,
                **kwargs,
            )
        finally:
            _VISUAL.reset(token)
