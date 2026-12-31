# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/inkling/inkling2_config.py
# Source license: Apache-2.0.

# Mini support adapted from:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/9881ba7165616907b072dc0147fb81b9e4e9772d/src/megatron/bridge/models/inkling/inkling2_config.py
# Source license: Apache-2.0.

"""Builder-backed configuration for the Inkling2 HybridModel integration."""

from dataclasses import dataclass, field
from typing import Any, ClassVar

from megatron.bridge.models.common.hybrid.model_config import BridgeHybridModelConfig
from megatron.bridge.models.common.transformer_config import TransformerConfig


@dataclass
class Inkling2TransformerConfig(TransformerConfig):
    """Transformer settings read by the Inkling2 attention, AttnRes, and MoE layers."""

    variable_seq_lengths: bool = True
    """Each layer passes the AttnRes bank packed with its partial block, so the width of the
    tensor between pipeline stages depends on the boundary and pipeline communication exchanges shapes."""

    hetereogenous_dist_checkpoint: bool = True
    """Save each layer's parameters under its own checkpoint key. The layers differ: full-attention
    layers carry three AttnRes queries and key and value input norms, and the first layer has no
    attention query, so the parameters cannot be stacked along a common layer axis."""

    inkling2_local_layers: tuple[int, ...] = ()
    """0-based indices of the sliding-window decoder blocks; the remaining blocks use full attention.
    Block ``i`` is Hybrid layers ``2 * i`` (attention) and ``2 * i + 1`` (MoE)."""

    inkling2_sliding_window: int = 1024
    """Local attention span, including the current token; also the local relative extent."""

    inkling2_rel_dim: int = 16
    """Width of the per-head query feature that produces relative logits."""

    inkling2_rel_extent: int = 1024
    """Number of causal distances with a learned relative logit in full-attention layers."""

    inkling2_qk_clip_threshold: float = 22.627416997969522
    inkling2_rel_clip_threshold: float = 8.0
    inkling2_value_norm: bool = False
    """Whether values pass through a weightless RMSNorm over the head dimension."""

    inkling2_log_scaling_n_floor: float = 128000.0
    inkling2_log_scaling_alpha: float = 0.1
    inkling2_sconv_kernel_size: int = 4
    inkling2_attn_res_block_size: int = 6
    """Number of decoder blocks whose outputs form one AttnRes block."""

    inkling2_attn_res_normalize_values: bool = False
    inkling2_final_logit_softcap: float | None = None
    inkling2_unpadded_vocab_size: int | None = None
    """Logits at and above this token ID are masked out of the softmax."""

    inkling2_loop_core_start: int = 0
    """First core decoder block; must align to an AttnRes block boundary."""

    inkling2_loop_core_end: int = 0
    """Decoder block after the looped core; a multiple of the AttnRes block size."""

    inkling2_loop_num_passes: int = 1
    """Fixed core pass count. One pass retains all checkpoint parameters."""

    inkling2_loop_gate_rank: int = 0
    """Rank of controllers mixing previous-pass outputs into each core sublayer."""

    inkling2_compile_ops: bool = False
    """Run the AttnRes mixtures, short convolutions, L2 clips, and residual additions through
    ``torch.compile`` as fused kernels. Dynamo compiles a graph for every new call signature, so this suits training
    at fixed sequence shapes; leave it off for inference over changing sequence lengths."""


@dataclass(kw_only=True)
class Inkling2ModelConfig(BridgeHybridModelConfig):
    """Inkling2 HybridModel with an optional image encoder on the embedding stage.

    Each decoder block is an attention layer followed by a MoE layer, so the
    Hybrid pattern repeats ``*E`` and ``num_layers`` is twice the block count.
    """

    builder: ClassVar[str] = (
        "megatron.bridge.models.inkling.inkling2.inkling2_builder.Inkling2ModelBuilder"
    )
    transformer_config_class: ClassVar[type[TransformerConfig]] = Inkling2TransformerConfig

    vision_config: dict[str, Any] = field(default_factory=dict)
    """HF ``vision_config`` of the checkpoint; empty for a text-only model."""

    image_token_id: int | None = None
    """Placeholder token ID replaced by image features: ``<|unused_200054|>`` (200054) in the release."""

    freeze_language_model: bool = False
    freeze_vision_model: bool = False
    freeze_vision_projection: bool = False

    @property
    def special_token_ids(self) -> dict[str, int]:
        """Return the media placeholder IDs for collators."""
        if self.hf_model_text_only or not self.vision_config or self.image_token_id is None:
            return {}
        return {"images": self.image_token_id}

    def finalize(self) -> None:
        """Reject execution paths that the Inkling2 layers do not implement."""
        config = self.transformer
        if config.hierarchical_context_parallel_sizes:
            raise ValueError(
                "Inkling2 gathers K and V over one CP group; hierarchical CP is not supported."
            )
        if config.dynamic_context_parallel:
            raise ValueError(
                "Inkling2 attention and short convolutions use the static CP group; "
                "dynamic context parallelism is not supported."
            )
        config._validate_cp_layouts()
        if config.context_parallel_size > 1 and any(
            layout != "zigzag"
            for layout in (
                config.global_cp_layout,
                config.linear_attention_cp_layout,
                config.attention_cp_layout,
            )
        ):
            raise ValueError(
                "Inkling2 context parallelism indexes tokens in the zigzag split; set "
                "global_cp_layout, linear_attention_cp_layout and attention_cp_layout to 'zigzag'."
            )
        if config.virtual_pipeline_model_parallel_size is not None:
            raise ValueError("Inkling2 does not support virtual pipeline parallelism yet.")
        if config.expert_tensor_parallel_size != 1:
            raise ValueError(
                "Inkling2 currently requires expert_tensor_parallel_size=1; its interleaved gate/up experts "
                "are validated only without expert tensor parallelism."
            )
        if config.transformer_impl != "transformer_engine":
            raise ValueError("Inkling2 uses Transformer Engine projections and grouped experts.")
        if config.mtp_num_layers:
            raise ValueError(
                "Inkling2's draft model is a separate DSpark network, not Megatron MTP layers."
            )
        if config.fp8 or config.fp4:
            raise ValueError("Validate the BF16 Inkling2 path before enabling FP8 or FP4 training.")
        if config.cuda_graph_impl != "none" or config.overlap_moe_expert_parallel_comm:
            raise ValueError(
                "Inkling2 layers are not integrated with CUDA graphs or EP overlap yet."
            )
        if (
            config.hidden_dropout
            or config.attention_dropout
            or config.add_bias_linear
            or config.add_qkv_bias
        ):
            raise ValueError("Inkling2 requires bias-free projections and zero dropout.")
        if config.moe_shared_expert_intermediate_size:
            raise ValueError("Inkling2 shared-expert sink routing is not implemented.")
        if config.enable_mhc_connections or config.wide_residual is not None:
            raise ValueError("Inkling2 uses its own Block Attention Residuals.")
        if config.num_layers % 2 or (self.hybrid_layer_pattern or "").replace("|", "") != "*E" * (
            config.num_layers // 2
        ):
            raise ValueError(
                "Inkling2 requires an alternating attention/MoE Hybrid pattern ('*E' per block)."
            )
        loop_fields = (
            config.inkling2_loop_core_start,
            config.inkling2_loop_core_end,
            config.inkling2_loop_num_passes,
            config.inkling2_loop_gate_rank,
        )
        if any(type(value) is not int for value in loop_fields):
            raise ValueError("Inkling2 loop bounds, num_passes and gate_rank must be integers.")
        if config.inkling2_loop_num_passes < 1:
            raise ValueError("Inkling2 loop num_passes must be positive.")
        if loop_fields != (0, 0, 1, 0):
            start, end = config.inkling2_loop_core_start, config.inkling2_loop_core_end
            block_size = config.inkling2_attn_res_block_size
            if (
                block_size <= 0
                or not 0 < start < end <= config.num_layers // 2
                or start % block_size
                or end % block_size
            ):
                raise ValueError(
                    f"Looped Inkling2 needs a core [{start}, {end}) of whole AttnRes blocks "
                    f"(size {block_size}) after the first block and within the decoder."
                )
            if config.moe_router_topk == 1:
                raise ValueError(
                    "Looped Inkling2 requires moe_router_topk > 1: "
                    "Core sigmoid top-1 routing is unnormalized."
                )
            if config.inkling2_loop_gate_rank <= 0:
                raise ValueError("Looped Inkling2 needs a positive inkling2_loop_gate_rank.")
            if config.pipeline_model_parallel_size > 1 or config.context_parallel_size > 1:
                raise ValueError(
                    "Looped Inkling2 does not support pipeline or context parallelism yet."
                )
        super().finalize()
