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

"""Serializable configuration for Ergo 1.0 on a Megatron-Core ``HybridModel``."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar

import torch

from megatron.bridge.models.common.hybrid.hybrid_builder import DEFAULT_MAMBA_CHUNK_SIZE
from megatron.bridge.models.common.hybrid.model_config import BridgeHybridModelConfig
from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.bridge.models.ergo.modeling.blocks import get_ergo_hybrid_stack_spec
from megatron.bridge.utils.activation_map import str_to_callable
from megatron.core.activations import squared_relu
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.transformer import ModuleSpec

_ERGO_PATTERN = re.compile(r"(?:\*[-E])+")


@dataclass
class ErgoTransformerConfig(TransformerConfig):
    """Ergo attention and routing defaults, serialized with the Hybrid model."""

    ergo_global_attention_scale: float | None = None
    """Multiplier on full-attention logits in context-extended Ergo checkpoints."""

    moe_router_load_balancing_type: str | list[str] = "none"
    """No auxiliary loss by default, as in transformers' Ergo."""

    moe_router_bias_update_rate: float = 0.0
    """The expert bias stays fixed by default, as transformers' ``ErgoTopkRouter`` buffer is."""


def ergo_pipeline_layer_pattern(pattern: str, num_stages: int) -> str:
    """Split an Ergo pattern into ``num_stages`` ``|``-separated segments at HF-layer pairs.

    Earlier stages take the remainder; existing ``|`` separators are dropped first.
    """
    flat = pattern.replace(Symbols.PIPE, "")
    if len(flat) % 2:
        raise ValueError(
            "Ergo hybrid patterns pair every attention position with an MLP position, got "
            f"{pattern!r}."
        )
    if num_stages <= 1:
        return flat
    blocks = [flat[i : i + 2] for i in range(0, len(flat), 2)]
    if len(blocks) < num_stages:
        raise ValueError(f"{len(blocks)} Ergo layers cannot fill {num_stages} pipeline stages.")
    base, extra = divmod(len(blocks), num_stages)
    segments, offset = [], 0
    for stage in range(num_stages):
        count = base + int(stage < extra)
        segments.append("".join(blocks[offset : offset + count]))
        offset += count
    return Symbols.PIPE.join(segments)


@dataclass(kw_only=True)
class ErgoModelConfig(BridgeHybridModelConfig):
    """``HybridModel`` config for Ergo 1.0.

    HF layer ``i`` is hybrid positions ``2i`` (attention ``*``) and ``2i + 1`` (MLP ``-`` or MoE
    ``E``); ``num_layers`` counts positions.
    """

    builder: ClassVar[str] = "megatron.bridge.models.ergo.ErgoModelBuilder"
    transformer_config_class: ClassVar[type[TransformerConfig]] = ErgoTransformerConfig
    hf_config: dict[str, Any] = field(default_factory=dict)
    """Source ``config.json`` keys, written back on export."""

    hybrid_stack_spec: (
        ModuleSpec
        | Callable[[], ModuleSpec]
        | Callable[[BridgeHybridModelConfig], ModuleSpec]
        | None
    ) = get_ergo_hybrid_stack_spec
    """Stack spec, or a factory that takes no arguments or this config; Ergo's blocks by default."""

    logit_dtype: torch.dtype | None = torch.float32
    """Logit dtype; FP32 as in transformers' ``ErgoForCausalLM``."""

    def validate(self) -> None:
        """Refuse settings the Ergo modules do not support, then run the Hybrid checks."""
        transformer = self.transformer
        if transformer.virtual_pipeline_model_parallel_size is not None:
            raise ValueError("Ergo does not support virtual pipeline stages.")
        if self.hybrid_stack_spec is None:
            raise ValueError(
                "Ergo needs its own stack spec; leave hybrid_stack_spec at "
                "get_ergo_hybrid_stack_spec or pass a spec built from it."
            )
        if self.mamba_chunk_size != DEFAULT_MAMBA_CHUNK_SIZE:
            raise ValueError(
                f"Ergo has no Mamba layers; leave mamba_chunk_size at {DEFAULT_MAMBA_CHUNK_SIZE}."
            )
        if self.should_pad_vocab:
            raise ValueError(
                "Ergo does not pad the vocabulary: a padded embedding does not reload in HF. "
                "Set should_pad_vocab=False."
            )
        tp_size = transformer.tensor_model_parallel_size or 1
        if self.vocab_size is not None and self.vocab_size % tp_size:
            raise ValueError(
                f"Ergo vocab_size={self.vocab_size} is not divisible by "
                f"tensor_model_parallel_size={tp_size}; use a tensor-parallel size that divides it."
            )
        if (
            transformer.num_layers_in_first_pipeline_stage is not None
            or transformer.num_layers_in_last_pipeline_stage is not None
            or transformer.pipeline_model_parallel_layout is not None
        ):
            raise ValueError(
                "Ergo splits hybrid_layer_pattern at HF-layer pairs itself; leave "
                "num_layers_in_first_pipeline_stage, num_layers_in_last_pipeline_stage and "
                "pipeline_model_parallel_layout unset."
            )
        num_stages = transformer.pipeline_model_parallel_size or 1
        num_hf_layers = len((self.hybrid_layer_pattern or "").replace(Symbols.PIPE, "")) // 2
        if self.hybrid_layer_pattern and num_hf_layers < num_stages:
            raise ValueError(
                f"{num_hf_layers} Ergo layers cannot fill {num_stages} pipeline stages."
            )
        self._validate_ergo()
        super().validate()

    def finalize(self) -> None:
        """Validate, finalize, then split the pattern at HF-layer pairs across the pipeline stages.

        Megatron-Core's post-init normalizes the routing-group and context-parallel layout
        fields, so those are checked again.
        """
        transformer = self.transformer
        # A restored run config can still carry the activation name when Ergo validates it.
        if isinstance(transformer.activation_func, str):
            transformer.activation_func = str_to_callable(transformer.activation_func)
        # A YAML round trip turns the window tuple into a list; Megatron-Core expects a tuple.
        if isinstance(transformer.window_size, list):
            transformer.window_size = tuple(transformer.window_size)
        if transformer.context_parallel_size != 1 and transformer.cp_comm_type is None:
            transformer.cp_comm_type = "all_gather"
        super().finalize()
        _check_routing_groups(transformer)
        _check_cp_layouts(transformer)
        if self.hybrid_layer_pattern:
            self.hybrid_layer_pattern = ergo_pipeline_layer_pattern(
                self.hybrid_layer_pattern, transformer.pipeline_model_parallel_size or 1
            )

    def _validate_ergo(self) -> None:
        """Refuse transformer settings the Ergo modules do not support."""
        config = self.transformer
        etp = config.expert_tensor_parallel_size
        if (etp if etp is not None else config.tensor_model_parallel_size) != 1:
            raise ValueError(
                "Ergo requires expert_tensor_parallel_size=1 (the per-expert norms are not "
                "TP-sharded)."
            )
        if config.transformer_impl not in ("transformer_engine", "local"):
            raise ValueError(
                "Ergo supports transformer_impl 'transformer_engine' or 'local', got "
                f"{config.transformer_impl!r}."
            )
        if config.rmsnorm_impl != "te":
            raise ValueError(
                "Ergo builds its own FP32 norms; rmsnorm_impl must stay 'te' (the backend default)."
            )
        if config.normalization != "RMSNorm":
            raise ValueError(
                f"Ergo uses RMSNorm everywhere, got normalization={config.normalization!r}."
            )
        if config.fused_residual_rmsnorm:
            raise ValueError(
                "Ergo norms do not fuse the residual add; set fused_residual_rmsnorm=False."
            )
        if not config.qk_layernorm or config.qk_l2_norm:
            raise ValueError(
                "Ergo uses RMSNorm Q/K norms: set qk_layernorm=True and qk_l2_norm=False."
            )
        if config.hidden_dropout:
            raise ValueError(
                "Ergo's residual gates have no dropout; set hidden_dropout=0, got "
                f"{config.hidden_dropout}."
            )
        if config.activation_func is not squared_relu or config.gated_linear_unit:
            raise ValueError(
                "Ergo MLPs use ungated squared ReLU: activation_func=squared_relu and "
                "gated_linear_unit=False."
            )
        ncclep = (
            config.moe_token_dispatcher_type == "flex"
            and config.moe_flex_dispatcher_backend == "ncclep"
        )
        if ncclep and (
            config.transformer_impl != "transformer_engine"
            or not config.moe_grouped_gemm
            or not config.moe_use_grouped_tensor
            or config.moe_expert_rank_capacity_factor is not None
            or config.moe_ncclep_zero_copy
            or config.params_dtype != torch.bfloat16
        ):
            raise ValueError(
                "Ergo NCCL EP requires eager dispatch and BF16 TE GroupedTensor experts."
            )
        # TE's fused router uses the same top-k operation in both grad modes.
        if (
            config.recompute_granularity == "full"
            and config.recompute_method == "uniform"
            and (config.recompute_num_layers or 0) >= 2
            and not config.moe_router_fusion
            and not config.moe_enable_routing_replay
        ):
            raise ValueError(
                "Ergo uniform recompute of recompute_num_layers >= 2 can select other experts "
                "than the forward; use recompute_method='block' or recompute_num_layers=1."
            )
        if config.mtp_num_layers or config.mtp_hybrid_override_pattern:
            raise ValueError(
                "Ergo has no multi-token prediction layers; leave mtp_num_layers unset."
            )
        if config.fp8 or config.fp4 or config.fp8_param:
            raise ValueError("Ergo supports BF16, FP16 and FP32; FP8 and FP4 are not validated.")
        if (
            config.use_kitchen
            or config.use_kitchen_attention
            or (config.use_transformer_engine_op_fuser and not ncclep)
        ):
            raise ValueError(
                "Ergo does not support use_kitchen, use_kitchen_attention or "
                "use_transformer_engine_op_fuser without NCCL EP."
            )
        if (
            config.cuda_graph_impl != "none"
            or config.enable_cuda_graph
            or config.external_cuda_graph
        ):
            raise ValueError(
                "Ergo's residual gates and expert norms are not validated with CUDA graphs."
            )
        if config.overlap_moe_expert_parallel_comm:
            raise ValueError(
                "Ergo's expert normalization is not integrated with EP communication overlap."
            )
        if config.inference_fuse_tp_communication or config.flash_decode:
            raise ValueError(
                "Ergo requires the unfused inference path (no fused TP communication, no flash "
                "decode)."
            )
        if config.dynamic_context_parallel:
            raise ValueError(
                "Ergo does not support dynamic_context_parallel; use a fixed context_parallel_size "
                "with cp_comm_type='all_gather'."
            )
        if config.context_parallel_size != 1:
            cp_comm_type = config.cp_comm_type if config.cp_comm_type is not None else "all_gather"
            comm_types = cp_comm_type if isinstance(cp_comm_type, list) else [cp_comm_type]
            if any(comm not in ("all_gather", "a2a") for comm in comm_types):
                raise ValueError(
                    "Ergo context parallelism requires cp_comm_type='all_gather' or 'a2a', got "
                    f"{config.cp_comm_type!r}."
                )
            if "a2a" in comm_types:
                kv_heads = config.num_query_groups or config.num_attention_heads
                if kv_heads % (config.context_parallel_size * config.tensor_model_parallel_size):
                    raise ValueError("Ergo a2a CP requires KV heads divisible by TP times CP.")
            # Resolve "auto" and the alias fields as Megatron-Core's post-init will, on a copy.
            resolved = copy.copy(config)
            resolved._validate_cp_layouts()
            _check_cp_layouts(resolved)
            if not (config.bf16 or config.fp16):
                raise ValueError(
                    "Ergo context parallelism requires BF16 or FP16 params: no Transformer Engine "
                    "attention backend supports context parallelism in FP32."
                )
            # kv_channels is None until Megatron-Core's post-init derives it.
            head_dim = config.kv_channels or config.hidden_size // config.num_attention_heads
            if head_dim % 8:
                raise ValueError(
                    "Ergo context parallelism requires head_dim % 8 == 0 (TE flash/fused "
                    f"attention), got kv_channels={config.kv_channels} (head_dim {head_dim})."
                )
        if config.window_size is not None and config.window_size[1] != 0:
            raise ValueError(
                "Ergo sliding windows look back only; set window_size[1]=0, got "
                f"{config.window_size}."
            )
        if (
            config.ergo_global_attention_scale is not None
            and config.ergo_global_attention_scale < 0
        ):
            raise ValueError("Ergo global_attention_scale must be nonnegative.")
        if config.attention_output_gate:
            raise ValueError("Ergo attention has no output gate; set attention_output_gate=False.")
        if config.attention_dropout:
            raise ValueError(
                "Ergo attention has no dropout; set attention_dropout=0, got "
                f"{config.attention_dropout}."
            )
        if config.use_mup:
            raise ValueError("Ergo uses standard parametrization; set use_mup=False.")
        head_dim = config.kv_channels or config.hidden_size // config.num_attention_heads
        if config.softmax_scale is not None and config.softmax_scale != head_dim**-0.5:
            raise ValueError(
                "Ergo scales attention scores by head_dim**-0.5; leave softmax_scale unset, got "
                f"{config.softmax_scale}."
            )
        if config.attn_logit_softcapping is not None:
            raise ValueError(
                "Ergo attention has no logit soft-capping; leave attn_logit_softcapping unset."
            )
        if config.qk_clip:
            raise ValueError("Ergo has no QK-clip weight update; set qk_clip=False.")
        if config.activation_func_tanh_clamp_scale is not None:
            raise ValueError(
                "Ergo's squared ReLU is unclamped; leave activation_func_tanh_clamp_scale unset."
            )
        if config.softmax_type != "vanilla":
            raise ValueError(
                "Ergo attention has no attention sinks; set softmax_type='vanilla', got "
                f"{config.softmax_type!r}."
            )
        if config.experimental_attention_variant is not None:
            raise ValueError(
                "Ergo uses standard self-attention; leave experimental_attention_variant unset, "
                f"got {config.experimental_attention_variant!r}."
            )
        if config.moe_shared_expert_overlap or config.moe_shared_expert_gate:
            raise ValueError(
                "Ergo's shared expert has a post norm and no gate; disable "
                "moe_shared_expert_overlap/gate."
            )
        if config.use_grouped_gemm_for_shared_expert:
            raise ValueError(
                "Ergo's shared expert is ErgoSharedExpertMLP; set "
                "use_grouped_gemm_for_shared_expert=False."
            )
        if config.moe_latent_size:
            raise ValueError("Ergo has no latent MoE projections; leave moe_latent_size unset.")
        if config.moe_router_score_function != "sigmoid":
            raise ValueError(
                "Ergo routes on sigmoid scores; set moe_router_score_function='sigmoid', got "
                f"{config.moe_router_score_function!r}."
            )
        _check_routing_groups(config)
        if config.moe_expert_capacity_factor is not None or config.moe_pad_expert_input_to_capacity:
            raise ValueError("Ergo routing is dropless; leave moe_expert_capacity_factor unset.")
        if config.moe_apply_probs_on_input:
            raise ValueError("Ergo applies routing probabilities after the expert output norm.")
        if config.moe_shortcut_connection:
            raise ValueError(
                "Ergo routes each MoE layer on its own input; set moe_shortcut_connection=False."
            )
        if config.moe_num_hash_layers:
            raise ValueError(
                "Ergo has no hash-routed MoE layers; set moe_num_hash_layers=0, got "
                f"{config.moe_num_hash_layers}."
            )
        if config.moe_input_jitter_eps:
            raise ValueError(
                "Ergo routers take no input jitter; leave moe_input_jitter_eps unset, got "
                f"{config.moe_input_jitter_eps}."
            )
        if (
            config.moe_router_force_load_balancing and not ncclep
        ) or config.moe_router_force_biased is not None:
            raise ValueError(
                "Ergo routes on the router logits; set moe_router_force_load_balancing=False and "
                "leave moe_router_force_biased unset."
            )
        if (config.moe_router_fusion and not ncclep) or config.moe_router_fused_aux_scores:
            raise ValueError(
                "ErgoRouter recomputes the routing weights in the unfused form so that the first "
                "forward under activation recompute equals the eager forward; set "
                "moe_router_fusion=False and moe_router_fused_aux_scores=False."
            )
        if not ncclep and config.moe_token_dispatcher_type not in ("alltoall", "allgather"):
            raise ValueError(
                "Ergo's FP32 routed combine is tested with moe_token_dispatcher_type 'alltoall' "
                f"or 'allgather', got {config.moe_token_dispatcher_type!r}."
            )
        if config.num_moe_experts and config.moe_router_topk < 2:
            raise ValueError(
                "Ergo requires moe_router_topk >= 2: Megatron-Core does not normalize top-1 "
                f"sigmoid routing weights as transformers' Ergo does, got {config.moe_router_topk}."
            )
        if config.enable_mhc_connections or config.wide_residual is not None:
            raise ValueError(
                "Ergo uses its own single-stream residual gates (no mHC, no wide residual)."
            )
        if not config.fp32_residual_connection:
            raise ValueError(
                "Ergo keeps the residual stream in FP32; set fp32_residual_connection=True."
            )
        if self.share_embeddings_and_output_weights:
            raise ValueError(
                "Ergo has a separate output layer; set share_embeddings_and_output_weights=False."
            )
        if config.add_bias_linear or config.add_qkv_bias:
            raise ValueError(
                "Ergo projections have no biases; set add_bias_linear=False and add_qkv_bias=False."
            )
        if (
            self.position_embedding_type != "rope"
            or not config.rotary_interleaved
            or config.apply_rope_fusion
            or config.fused_single_qkv_rope
        ):
            raise ValueError(
                "Ergo uses unfused interleaved RoPE with FP64 angles: "
                "position_embedding_type='rope', rotary_interleaved=True, apply_rope_fusion=False, "
                "fused_single_qkv_rope=False."
            )
        if self.seq_len_interpolation_factor is not None:
            raise ValueError(
                "Ergo RoPE has no sequence-length interpolation; leave "
                "seq_len_interpolation_factor unset."
            )
        if config.layernorm_zero_centered_gamma:
            raise ValueError(
                "Ergo RMSNorm weights are not zero-centered; set "
                "layernorm_zero_centered_gamma=False."
            )
        if self.rotary_percent != 1.0:
            raise ValueError(
                "Ergo rotates the full head dimension; set rotary_percent=1.0, got "
                f"{self.rotary_percent}."
            )
        balancing = config.moe_router_load_balancing_type
        balancing = balancing if isinstance(balancing, list) else [balancing]
        if not set(balancing) <= {"none", "aux_loss", "seq_aux_loss", "global_aux_loss"}:
            raise ValueError(
                f"moe_router_load_balancing_type={config.moe_router_load_balancing_type!r} "
                "replaces Ergo's top-k selection in the forward; use 'none', 'aux_loss', "
                "'seq_aux_loss' or 'global_aux_loss'."
            )
        if config.moe_router_dtype != "fp32":
            raise ValueError(
                "Ergo computes router logits in FP32; set moe_router_dtype='fp32', got "
                f"{config.moe_router_dtype!r}."
            )
        if config.num_moe_experts and not config.moe_router_enable_expert_bias:
            raise ValueError(
                "Ergo routers select experts with a score-correction bias; set "
                "moe_router_enable_expert_bias=True."
            )
        if config.num_moe_experts and not config.moe_router_topk_scaling_factor:
            # Megatron-Core skips a zero factor, while HF Ergo multiplies by it.
            raise ValueError(
                "Ergo scales its routing weights by moe_routed_scaling_factor; set a nonzero "
                f"moe_router_topk_scaling_factor, got {config.moe_router_topk_scaling_factor}."
            )
        if self.transformations is not None or self.restore_modelopt_state:
            raise ValueError(
                "Ergo has no ModelOpt layer spec; leave transformations and restore_modelopt_state "
                "unset."
            )
        flat = (self.hybrid_layer_pattern or "").replace(Symbols.PIPE, "")
        if not _ERGO_PATTERN.fullmatch(flat):
            raise ValueError(
                "Ergo requires a hybrid_layer_pattern that alternates attention '*' with a dense "
                f"'-' or MoE 'E' position, got {self.hybrid_layer_pattern!r}."
            )


def _check_routing_groups(config: TransformerConfig) -> None:
    if (
        config.moe_router_num_groups
        or config.moe_router_group_topk
        or config.moe_router_topk_limited_devices
    ):
        raise ValueError(
            "Ergo routing is not group-limited; leave moe_router_num_groups, "
            "moe_router_group_topk and moe_router_topk_limited_devices unset."
        )


def _check_cp_layouts(config: TransformerConfig) -> None:
    if config.context_parallel_size == 1:
        return
    layouts = (
        config.global_cp_layout,
        config.linear_attention_cp_layout,
        config.attention_cp_layout,
    )
    if any(layout != "zigzag" for layout in layouts):
        raise ValueError(
            "Ergo context parallelism supports only the zigzag layout; set global_cp_layout, "
            f"linear_attention_cp_layout and attention_cp_layout to 'zigzag', got {layouts}."
        )


__all__ = ["ErgoModelConfig", "ErgoTransformerConfig", "ergo_pipeline_layer_pattern"]
