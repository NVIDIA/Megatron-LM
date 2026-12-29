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
# See the License for the specific language governing permissions and limitations
# under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/glm5next/glm53flash_bridge.py
# Source license: Apache-2.0.

"""Unified bridge for GLM-5.3-Flash (model_type ``glm5_next``).

GLM-5.3-Flash is a VLM: a hybrid KDA/DSA + MoE + mHC language model paired with a
replicated HF vision tower. This bridge handles both the text and vision paths in a
single registered bridge and model — there is no separate "VL" split.
``AutoBridge.get_model_config()`` returns ``GLM53FlashModelConfig``, which
``GLM53FlashModelBuilder`` builds.

Each HF decoder layer maps to two physical layers: attention at 2N and FFN at 2N+1.
Checkpoint keys use ``model.language_model``; mixed FP8 weights are dequantized on
import. Vision weights (``model.visual.**``) are loaded replicated and stay BF16 even
under FP8. The VLM wrapper degrades to text-only when ``pixel_values`` is None.
"""

from collections.abc import Mapping
from typing import Any, Optional

import torch
from torch import nn
from torch.distributed._tensor import DTensor
from transformers import Glm5NextForConditionalGeneration

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    GatedMLPMapping,
    HCAlphaMapping,
    InitOnlyMapping,
    MegatronParamMapping,
    ReplicatedMapping,
    RowParallelMapping,
    _module_uses_fsdp_v1,
)
from megatron.bridge.conversion.utils import get_module_and_param_from_name
from megatron.bridge.models.glm.glm53flash.glm53flash_config import GLM53FlashModelConfig
from megatron.bridge.models.glm.glm53flash.modeling.model import (
    GLM53FlashModel,
    glm5next_hybrid_stack_spec,
)
from megatron.core import parallel_state
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.transformer.enums import AttnBackend

# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def _glm5next_text_config(hf_config):
    """Return the nested text_config for the GLM-5.3-Flash VLM."""
    text_config = getattr(hf_config, "text_config", None)
    return text_config if text_config is not None else hf_config


def _glm5next_layer_types(hf_config) -> list[str]:
    """Return the normalized per-layer attention types used by the bridge.

    Transformers 5.19 normalizes the DSA layer name from
    ``deepseek_sparse_attention`` to ``indexed_attention``.  Keep both spellings
    at the config boundary; the provider mapping below uses the canonical HF
    spelling.
    """
    text_config = _glm5next_text_config(hf_config)
    layer_types = list(getattr(text_config, "layer_types", []))
    num_layers = text_config.num_hidden_layers
    if len(layer_types) != num_layers:
        raise ValueError(
            f"layer_types has {len(layer_types)} entries, but num_hidden_layers is {num_layers}."
        )
    return [
        "deepseek_sparse_attention" if layer_type == "indexed_attention" else layer_type
        for layer_type in layer_types
    ]


def _glm5next_mlp_layer_types(hf_config) -> list[str]:
    """Per-HF-layer MLP type: 'dense' or 'sparse'."""
    text_config = _glm5next_text_config(hf_config)
    mlp_types = getattr(text_config, "mlp_layer_types", None)
    if mlp_types is None:
        first_k_dense = getattr(
            text_config, "first_k_dense_replace", min(3, text_config.num_hidden_layers)
        )
        mlp_types = ["dense"] * first_k_dense + ["sparse"] * (
            text_config.num_hidden_layers - first_k_dense
        )
    return list(mlp_types)


def _glm5next_hybrid_layout(hf_config) -> tuple[str, list[int]]:
    """Return the Hybrid layer pattern and MoE schedule of the main decoder.

    Each HF block becomes an attention layer (KDA or DSA) followed by an FFN layer (dense MLP or
    MoE). ``moe_layer_freq`` indexes those physical layers, as router replay does.
    """
    attn_sym = {"linear_attention": Symbols.KDA, "deepseek_sparse_attention": Symbols.DS_ATTENTION}
    ffn_sym = {"dense": Symbols.MLP, "sparse": Symbols.MOE}
    pattern_chars = []
    moe_layer_freq = []
    for attn_type, mlp_type in zip(
        _glm5next_layer_types(hf_config), _glm5next_mlp_layer_types(hf_config), strict=True
    ):
        if attn_type not in attn_sym:
            raise ValueError(f"Unsupported GLM-5.3-Flash attention layer type: {attn_type!r}")
        if mlp_type not in ffn_sym:
            raise ValueError(f"Unsupported GLM-5.3-Flash MLP layer type: {mlp_type!r}")
        pattern_chars.append(attn_sym[attn_type] + ffn_sym[mlp_type])
        moe_layer_freq.extend((0, 1 if mlp_type == "sparse" else 0))
    return "".join(pattern_chars), moe_layer_freq


def _glm5next_hf_layer_types(hybrid_layer_pattern: str) -> tuple[list[str], list[str]]:
    """Return the HF ``layer_types`` and ``mlp_layer_types`` of a main-decoder Hybrid pattern.

    The inverse of :func:`_glm5next_hybrid_layout`: each attention layer (KDA or DSA) and the FFN
    layer after it (dense MLP or MoE) form one HF block. Pipeline separators are skipped, and the
    MTP depths after the first MTP separator are not decoder blocks.
    """
    attn_types = {Symbols.KDA: "linear_attention", Symbols.DS_ATTENTION: "indexed_attention"}
    mlp_types = {Symbols.MLP: "dense", Symbols.MOE: "sparse"}
    main_pattern = hybrid_layer_pattern.split(Symbols.MTP_SEPARATOR)[0].replace(Symbols.PIPE, "")
    attn_layers, ffn_layers = main_pattern[0::2], main_pattern[1::2]
    if len(attn_layers) != len(ffn_layers) or not all(
        attn in attn_types and ffn in mlp_types for attn, ffn in zip(attn_layers, ffn_layers)
    ):
        raise ValueError(
            "A GLM-5.3-Flash decoder pattern alternates attention layers (KDA or DSA) with FFN layers "
            f"(MLP or MoE); got {hybrid_layer_pattern!r}."
        )
    return [attn_types[attn] for attn in attn_layers], [mlp_types[ffn] for ffn in ffn_layers]


def _glm5next_router_score_function(text_config) -> str:
    """Return the router score function, which is a sigmoid in Transformers' GLM-5.3-Flash router.

    The router applies a sigmoid unconditionally. Native configs have no ``scoring_func``; the
    released checkpoints' configs declare ``"sigmoid"``.
    """
    scoring_func = getattr(text_config, "scoring_func", "sigmoid")
    if scoring_func != "sigmoid":
        raise ValueError(
            "Transformers' GLM-5.3-Flash router scores experts with a sigmoid; "
            f"got scoring_func={scoring_func!r}."
        )
    return "sigmoid"


def _glm5next_kda_lower_bound(text_config) -> float:
    """Return the KDA forget-gate lower bound.

    Transformers stores the KDA geometry in ``linear_num_heads``, ``linear_head_dim``,
    ``linear_conv_kernel_dim`` and ``linear_lower_bound``, and reads the ``linear_attn_config``
    dictionary of the released checkpoints into those fields. A ``linear_lower_bound`` of None
    selects an unbounded softplus gate, which this conversion does not map.
    """
    lower_bound = text_config.linear_lower_bound
    if lower_bound is None:
        raise ValueError(
            "GLM-5.3-Flash conversion supports the bounded KDA forget gate only; "
            "text_config.linear_lower_bound is None."
        )
    return float(lower_bound)


def _glm5next_hf_kda_fields(model_config) -> dict[str, Any]:
    """Return the HF ``text_config`` KDA fields of a GLM-5.3-Flash model config.

    Transformers reads a ``linear_attn_config`` dictionary over the native fields when it builds the
    config, so the dictionary is written with the same values; export keeps it only where the
    reference config has one.
    """
    num_heads, head_dim = model_config.linear_num_key_heads, model_config.linear_key_head_dim
    value_heads, value_head_dim = (
        model_config.linear_num_value_heads,
        model_config.linear_value_head_dim,
    )
    if (value_heads, value_head_dim) != (num_heads, head_dim):
        raise ValueError(
            "GLM-5.3-Flash KDA layers use one head geometry for keys and values; got "
            f"{num_heads} key heads of {head_dim} and {value_heads} value heads of {value_head_dim}."
        )
    if not model_config.kda_safe_gate:
        raise ValueError(
            "GLM-5.3-Flash conversion supports the bounded KDA forget gate only; kda_safe_gate is False."
        )
    return {
        "linear_num_heads": num_heads,
        "linear_head_dim": head_dim,
        "linear_conv_kernel_dim": model_config.linear_conv_kernel_dim,
        "linear_lower_bound": model_config.kda_lower_bound,
        "linear_attn_config": {
            "num_heads": num_heads,
            "head_dim": head_dim,
            "short_conv_kernel_size": model_config.linear_conv_kernel_dim,
            "gate_lower_bound": model_config.kda_lower_bound,
        },
    }


# ---------------------------------------------------------------------------
# Custom param mappings
# ---------------------------------------------------------------------------


class _ColumnParallelConcatMapping(MegatronParamMapping[dict]):
    """Map separate HF Q/K/V tensors to rank-local [q_shard | k_shard | v_shard]."""

    def __init__(self, megatron_param: str, hf_params: list[str]):
        super().__init__(megatron_param, {str(i): p for i, p in enumerate(hf_params)})
        self._hf_order = hf_params
        self._tp_mapping = ColumnParallelMapping(megatron_param, megatron_param)

    def resolve(self, captures, *, from_hf: bool = False):
        resolved_mg, resolved_hf = self._resolve_names(captures)
        return _ColumnParallelConcatMapping(resolved_mg, list(resolved_hf.values()))

    def _shard_per_rank(self, merged: torch.Tensor, section_sizes: list[int]) -> list[torch.Tensor]:
        if any(size % self.tp_size for size in section_sizes):
            raise ValueError("Each KDA Q/K/V section must be divisible by tensor parallel size.")
        sections = merged.split(section_sizes, dim=0)
        return [
            torch.cat(shards, dim=0)
            for shards in zip(
                *(section.chunk(self.tp_size, dim=0) for section in sections), strict=True
            )
        ]

    def hf_to_megatron(self, hf_weights: dict, megatron_module: nn.Module) -> torch.Tensor:
        splits = None
        if self.tp_rank == 0:
            sections = [hf_weights[str(i)] for i in range(len(self._hf_order))]
            merged = torch.cat(sections, dim=0)
            if self.tp_size == 1:
                return merged
            splits = self._shard_per_rank(merged, [section.shape[0] for section in sections])

        normalized_param = self._tp_mapping._normalize_expert_param_name(self.megatron_param)
        _, target = get_module_and_param_from_name(megatron_module, normalized_param)
        shape = target.orig_param.shape if isinstance(target, DTensor) else target.shape
        return self._tp_mapping.scatter_to_tp_ranks(splits, shape, target.dtype, target.device)

    def megatron_to_hf(self, megatron_weights: Optional[torch.Tensor], megatron_module) -> dict:
        # Non-owning PP stages receive None; replicate the owner's tensor and layout so
        # every stage (including the saving rank) emits the HF tensors.
        owns_weights = megatron_weights is not None
        megatron_weights = self.broadcast_from_pp_rank(
            megatron_weights, cache_key=str(self.hf_param)
        )
        if megatron_weights is None:
            return {}
        local_layout = None
        if owns_weights:
            config = self._get_config(megatron_module) if megatron_module is not None else None
            local_layout = (self._section_sizes(config), _module_uses_fsdp_v1(megatron_module))
        sizes, materialized = self.broadcast_obj_from_pp_rank(
            local_layout, cache_key=f"{self.hf_param}:layout"
        )
        weights = self.maybe_dequantize(megatron_weights)

        if self.tp_size == 1:
            if sizes is None:
                sizes = self._equal_sections(weights.shape[0])
            parts = weights.split(sizes, dim=0)
            return dict(zip(self._hf_order, parts, strict=True))

        # Each TP rank holds [q_r | k_r | v_r]. A Megatron-FSDP tensor is already
        # materialized as those rank pieces concatenated in rank order; plain shards
        # need a TP gather. Either way, regroup the rank pieces section by section.
        if materialized:
            shards = list(weights.chunk(self.tp_size, dim=0))
        else:
            shards = self._tp_mapping.gather_from_tp_ranks(weights)
        if sizes is None:
            local_sizes = self._equal_sections(shards[0].shape[0])
        else:
            if any(size % self.tp_size for size in sizes):
                raise ValueError(
                    "Each KDA Q/K/V section must be divisible by tensor parallel size."
                )
            local_sizes = [size // self.tp_size for size in sizes]
        parts = [
            torch.cat(section_shards, dim=0)
            for section_shards in zip(
                *(shard.split(local_sizes, dim=0) for shard in shards), strict=True
            )
        ]
        return dict(zip(self._hf_order, parts, strict=True))

    def _equal_sections(self, rows: int) -> list[int]:
        if rows % len(self._hf_order):
            raise ValueError("Cannot infer unequal KDA Q/K/V sections without the model config.")
        return [rows // len(self._hf_order)] * len(self._hf_order)

    def _section_sizes(self, config):
        if config is None:
            return None
        qk = config.linear_key_head_dim * config.linear_num_key_heads
        v = config.linear_value_head_dim * config.linear_num_value_heads
        return [qk, qk, v]


class _EhProjSplitMapping(MegatronParamMapping[torch.Tensor]):
    """Split HF eh_proj [hidden, 2*hidden] into column-sharded Megatron e_proj/h_proj.

    Import: split along input dim (dim 1), shard column-parallel (dim 0).
    Export: gather both halves, concat along dim 1.
    """

    _export_cache: dict = {}

    def __init__(self, megatron_param: str, hf_param: str, index: int):
        super().__init__(megatron_param=megatron_param, hf_param=hf_param)
        self._index = index
        self.allow_hf_name_mismatch = True

    def resolve(self, captures, *, from_hf: bool = False):
        resolved_mg, resolved_hf = self._resolve_names(captures)
        return _EhProjSplitMapping(resolved_mg, resolved_hf, self._index)

    def hf_to_megatron(self, hf_weights, megatron_module):
        if hf_weights is None:
            return None
        half = hf_weights.shape[1] // 2
        chunk = hf_weights[:, self._index * half : (self._index + 1) * half]
        return self._shard_column(chunk, megatron_module)

    def _shard_column(self, weight, megatron_module):
        device = next(megatron_module.parameters()).device
        weight = weight.to(device=device)
        if self.tp_size == 1:
            return weight
        shard = weight.shape[0] // self.tp_size
        start = self.tp_rank * shard
        return weight[start : start + shard].contiguous()

    def megatron_to_hf(self, megatron_weights, megatron_module):
        # MTP lives on the last PP stage; replicate it so every stage emits eh_proj.
        owns_weights = megatron_weights is not None
        megatron_weights = self.broadcast_from_pp_rank(
            megatron_weights, cache_key=str(self.hf_param)
        )
        if megatron_weights is None:
            return {}
        materialized = self.broadcast_obj_from_pp_rank(
            _module_uses_fsdp_v1(megatron_module) if owns_weights else None,
            cache_key=f"{self.hf_param}:materialized",
        )
        megatron_weights = self.maybe_dequantize(megatron_weights)
        # A Megatron-FSDP tensor is already materialized across TP; gather plain shards only.
        if self.tp_size == 1 or materialized:
            full = megatron_weights
        else:
            full = torch.cat(self.gather_from_tp_ranks(megatron_weights), dim=0)
        cache = _EhProjSplitMapping._export_cache
        key = str(self.hf_param)
        cache[f"{key}#{self._index}"] = full
        other_key = f"{key}#{1 - self._index}"
        if other_key not in cache:
            return {}
        other_w = cache.pop(other_key)
        cache.pop(f"{key}#{self._index}", None)
        parts = [None, None]
        parts[self._index] = full
        parts[1 - self._index] = other_w
        return {key: torch.cat(parts, dim=1).contiguous()}


# ---------------------------------------------------------------------------
# Bridge
# ---------------------------------------------------------------------------


@MegatronModelBridge.register_bridge(
    source=Glm5NextForConditionalGeneration, target=GLM53FlashModel, model_type="glm5_next"
)
class GLM53FlashBridge(MegatronModelBridge):
    """Unified bridge for GLM-5.3-Flash: hybrid language model + replicated vision tower."""

    MODEL_CONFIG_CLASS = GLM53FlashModelConfig

    # FP8 source weights are dequantized on import and exported as plain weights; saved
    # artifacts drop quantization_config, so their inverse scales are not written back.
    DEQUANTIZED_SOURCE_KEY_SUFFIXES = ("_scale_inv",)
    # vLLM's GLM-5.3-Flash MLA loads K/V-cache scales only under k_proj / v_proj names.
    KV_SCALES_ON_KV_PROJECTIONS = True

    def _split_qkv_linear_out_weight(self, megatron_model, linear_out_weight):
        """Gathered KDA LoRA B contains [Q_rank, K_rank, V_rank] on each TP rank."""
        model = megatron_model[0] if isinstance(megatron_model, list) else megatron_model
        config = model.config
        if not config.kda_two_stage_gates:
            return super()._split_qkv_linear_out_weight(megatron_model, linear_out_weight)
        q_dim = config.linear_num_key_heads * config.linear_key_head_dim
        v_dim = config.linear_num_value_heads * config.linear_value_head_dim
        tp_size = parallel_state.get_tensor_model_parallel_world_size()
        shards = linear_out_weight.reshape(tp_size, -1, *linear_out_weight.shape[1:])
        q, k, v = shards.split((q_dim // tp_size, q_dim // tp_size, v_dim // tp_size), dim=1)
        return {"q_proj": q.flatten(0, 1), "k_proj": k.flatten(0, 1), "v_proj": v.flatten(0, 1)}

    def hf_config_to_model_config_kwargs(self, hf_config) -> dict[str, Any]:
        """Convert the Hugging Face GLM-5.3-Flash config to builder config kwargs.

        The language-model fields come from the nested ``text_config``; the vision config, the
        multimodal token IDs and ``tie_word_embeddings`` come from the top-level config.
        """
        text_config = _glm5next_text_config(hf_config)
        config_kwargs = super().hf_config_to_model_config_kwargs(text_config)
        # GLM-5.3-Flash applies no rotary embedding; its MLA rope settings are set below.
        config_kwargs.pop("_mla_rope_params", None)

        main_pattern, moe_layer_freq = _glm5next_hybrid_layout(hf_config)
        num_mtp = int(getattr(text_config, "num_nextn_predict_layers", 0) or 0)
        vision_config = getattr(hf_config, "vision_config", None)

        config_kwargs.update(
            normalization="RMSNorm",
            gated_linear_unit=True,
            add_bias_linear=False,
            share_embeddings_and_output_weights=bool(
                getattr(hf_config, "tie_word_embeddings", False)
            ),
            qk_layernorm=True,
            multi_latent_attention=True,
            sequence_parallel=True,
            # Megatron Bridge's HybridModelProvider defaults that differ from the builder config's.
            position_embedding_type="none",
            attention_backend=AttnBackend.flash,
            # ---- MoE ----
            moe_grouped_gemm=True,
            moe_router_pre_softmax=True,
            moe_token_dispatcher_type="alltoall",
            moe_flex_dispatcher_backend="hybridep",
            moe_flex_dispatcher_num_sms=16,
            moe_router_load_balancing_type="seq_aux_loss",
            moe_shared_expert_overlap=False,
            moe_router_score_function=_glm5next_router_score_function(text_config),
            moe_router_enable_expert_bias=True,
            moe_router_dtype="fp32",
            moe_permute_fusion=True,
            moe_router_topk=text_config.num_experts_per_tok,  # 8
            moe_router_topk_scaling_factor=getattr(
                text_config, "routed_scaling_factor", 1.0
            ),  # 2.5
            moe_aux_loss_coeff=getattr(text_config, "router_aux_loss_coef", 0.001),
            activation_func_clamp_value=getattr(text_config, "swiglu_limit", 0.0),  # 10.0
            moe_shared_expert_intermediate_size=text_config.moe_intermediate_size
            * text_config.n_shared_experts,
            # The shared expert is always on: the checkpoint has no per-token gate scalar.
            moe_shared_expert_gate=False,
            hidden_dropout=0.0,
            attention_softmax_in_fp32=False,
            make_vocab_size_divisible_by=1280,
            # ---- Hybrid layer pattern: each HF block is an attention and an FFN layer ----
            hybrid_layer_pattern=main_pattern,
            num_layers=len(main_pattern),
            hybrid_stack_spec=glm5next_hybrid_stack_spec,
            moe_layer_freq=moe_layer_freq,
            # ---- MLA geometry (NoPE): qk_rope_head_dim=0, qk_nope_head_dim=qk_head_dim ----
            qk_pos_emb_head_dim=text_config.qk_head_dim - text_config.qk_nope_head_dim,  # 0
            q_lora_rank=text_config.q_lora_rank,  # 1536
            kv_lora_rank=text_config.kv_lora_rank,  # 512
            v_head_dim=text_config.v_head_dim,  # 256
            qk_head_dim=text_config.qk_head_dim,  # 256
            num_attention_heads=text_config.num_attention_heads,  # 64
            mla_proj_use_quantization=False,
            # HF head_dim=0 is a NoPE sentinel, not a valid attention channel width.
            kv_channels=text_config.v_head_dim,  # 256
            rope_type="yarn",
            rotary_base=10000.0,
            rotary_scaling_factor=1.0,
            mscale=1.0,
            mscale_all_dim=1.0,
            apply_rope_fusion=False,
            rotary_interleaved=False,
            dsa_indexer_rope_interleaved=getattr(text_config, "indexer_rope_interleave", True),
            cp_comm_type="allgather",
            # ---- DSA indexer (kpool) ----
            experimental_attention_variant="dsa",
            dsa_indexer_head_dim=text_config.index_head_dim,  # 128
            dsa_indexer_n_heads=text_config.index_n_heads,  # 32
            dsa_indexer_topk=text_config.index_topk,  # 2048
            dsa_indexer_loss_coeff=0.0,
            dsa_indexer_use_sparse_loss=False,
            dsa_indexer_rotate_activation=False,
            dsa_indexer_qk_proj_use_quantization=False,
            dsa_indexer_kpool_use_quantization=True,
            dsa_indexer_k_norm_fp32=True,
            # vLLM computes this projection in FP32 because BF16 rounding can change
            # near-tie KPool rankings on long-context inputs.
            dsa_indexer_weights_proj_use_quantization=False,
            dsa_indexer_weights_proj_output_dtype="fp32",
            dsa_indexer_k_norm_epsilon=1e-6,
            dsa_indexer_kpool=int(getattr(text_config, "index_kpool", 1)),  # 4
            dsa_indexer_kpool_always_select_tail=bool(
                getattr(text_config, "index_kpool_always_select_tail", True)
            ),
            dsa_indexer_topk_freq=1,
            dsa_indexer_skip_topk_offset=0,
            # ---- KDA two-stage gates; query, key and value share one head geometry ----
            kda_disable_fp8=True,
            kda_two_stage_gates=True,
            kda_safe_gate=True,
            kda_lower_bound=_glm5next_kda_lower_bound(text_config),  # -5.0
            gdn_pre_gated_delta_rule_fusion=False,
            gdn_conv_pad_alignment=None,
            linear_num_key_heads=text_config.linear_num_heads,  # 64
            linear_num_value_heads=text_config.linear_num_heads,  # 64
            linear_key_head_dim=text_config.linear_head_dim,  # 128
            linear_value_head_dim=text_config.linear_head_dim,  # 128
            linear_conv_kernel_dim=text_config.linear_conv_kernel_dim,  # 4
            # ---- mHC (multi-stream hyper-connections) ----
            enable_mhc_connections=True,
            mhc_num_residual_streams=int(getattr(text_config, "hc_mult", 4)),
            mhc_sinkhorn_iterations=int(getattr(text_config, "hc_sinkhorn_iters", 20)),
            mhc_learned_output_contract=False,
            mhc_norm_eps_inside_sqrt=True,
            mhc_keep_mappings_in_fp32=True,
            # ---- MTP: one repeated DSA + MoE layer, excluded from num_layers and moe_layer_freq ----
            # A source without MTP gets no MTP pattern: finalize() would otherwise append one
            # repeated depth and infer mtp_num_layers=1.
            mtp_num_layers=num_mtp,
            mtp_hybrid_override_pattern="DE" if num_mtp else None,
            mtp_use_repeated_layer=bool(num_mtp),
            persist_layer_norm=True,
            gradient_accumulation_fusion=True,
            bias_dropout_fusion=True,
            # ---- Vision tower (replicated HF Glm5NextVisionModel) ----
            vision_config=vision_config,
            image_token_id=getattr(hf_config, "image_token_id", 154854),
            video_token_id=getattr(hf_config, "video_token_id", 154855),
            image_start_token_id=getattr(hf_config, "image_start_token_id", 154830),
            image_end_token_id=getattr(hf_config, "image_end_token_id", 154831),
            video_start_token_id=getattr(hf_config, "video_start_token_id", 154832),
            video_end_token_id=getattr(hf_config, "video_end_token_id", 154833),
            spatial_merge_size=getattr(vision_config, "spatial_merge_size", 2),
        )
        if num_mtp:
            config_kwargs["mtp_loss_scaling_factor"] = 0.1
        return config_kwargs

    # Multimodal token IDs, which ``Glm5NextConfig`` keeps at the top level.
    MULTIMODAL_TOKEN_FIELDS = (
        "image_token_id",
        "video_token_id",
        "image_start_token_id",
        "image_end_token_id",
        "video_start_token_id",
        "video_end_token_id",
    )

    @classmethod
    def megatron_to_hf_config(cls, provider) -> dict:
        """Return the HF config of a GLM-5.3-Flash model config.

        ``Glm5NextConfig`` keeps the language model's settings in ``text_config``, and export keeps only
        the keys the reference config has. So the language settings the import reads are written under
        ``text_config``; the vision config, the multimodal token IDs and ``tie_word_embeddings`` stay at
        the top level.

        Args:
            provider: GLM-5.3-Flash model config.

        Returns:
            HF config dict.

        Raises:
            ValueError: If the model config sets a KDA, shared-expert or DSA indexer layout that the HF
                config cannot describe.
        """
        text_config = super().megatron_to_hf_config(provider)
        # The outer config names the model. Transformers derives head_dim (the RoPE head dim, 0 here).
        for key in ("architectures", "model_type", "head_dim"):
            text_config.pop(key, None)
        layer_types, mlp_layer_types = _glm5next_hf_layer_types(provider.hybrid_layer_pattern)
        if provider.dsa_indexer_topk_freq != 1:
            raise ValueError(
                "GLM-5.3-Flash export describes DSA layers that each compute their own indexer top-k; "
                f"got dsa_indexer_topk_freq={provider.dsa_indexer_topk_freq}."
            )
        n_shared_experts, remainder = divmod(
            provider.moe_shared_expert_intermediate_size, provider.moe_ffn_hidden_size
        )
        if remainder:
            raise ValueError(
                "The shared-expert width must be a multiple of the routed-expert width; got "
                f"{provider.moe_shared_expert_intermediate_size} and {provider.moe_ffn_hidden_size}."
            )
        text_config.update(
            num_hidden_layers=len(layer_types),
            layer_types=layer_types,
            mlp_layer_types=mlp_layer_types,
            indexer_types=["full"] * len(layer_types),
            qk_head_dim=provider.qk_head_dim + provider.qk_pos_emb_head_dim,
            n_shared_experts=n_shared_experts,
            swiglu_limit=provider.activation_func_clamp_value,
            index_head_dim=provider.dsa_indexer_head_dim,
            index_n_heads=provider.dsa_indexer_n_heads,
            index_topk=provider.dsa_indexer_topk,
            index_kpool=provider.dsa_indexer_kpool,
            index_kpool_always_select_tail=provider.dsa_indexer_kpool_always_select_tail,
            indexer_rope_interleave=provider.dsa_indexer_rope_interleaved,
            hc_mult=provider.mhc_num_residual_streams,
            hc_sinkhorn_iters=provider.mhc_sinkhorn_iterations,
            **_glm5next_hf_kda_fields(provider),
        )
        hf_config = {
            "architectures": [cls.SOURCE_NAME],
            "model_type": cls.MODEL_TYPE,
            "text_config": text_config,
            "tie_word_embeddings": provider.share_embeddings_and_output_weights,
            **{name: getattr(provider, name) for name in cls.MULTIMODAL_TOKEN_FIELDS},
        }
        if provider.vision_config is not None:
            hf_config["vision_config"] = provider.vision_config.to_dict()
        return hf_config

    # ------------------------------------------------------------------
    # Import preprocessing (FP8 weights are dequantized by the base loader)
    # ------------------------------------------------------------------

    def maybe_modify_loaded_hf_weight(self, hf_param, hf_state_dict: Mapping[str, torch.Tensor]):
        # InitOnlyMapping declares a synthetic HF key ("<mg>...__init_only__") that
        # never exists in the checkpoint; skip the state-dict lookup so import keeps
        # the Megatron module's random initialization.
        if isinstance(hf_param, str) and hf_param.endswith(".__init_only__"):
            return None
        # The base loader dequantizes FP8 tensors that have a ``*_scale_inv`` companion, with the
        # checkpoint's declared ``weight_block_size``.
        return super().maybe_modify_loaded_hf_weight(hf_param, hf_state_dict)

    # ------------------------------------------------------------------
    # Weight mapping registry
    # ------------------------------------------------------------------

    def mapping_registry(self) -> MegatronMappingRegistry:
        hf_config = self.hf_config
        text_config = _glm5next_text_config(hf_config)
        attn_types = _glm5next_layer_types(hf_config)
        mlp_types = _glm5next_mlp_layer_types(hf_config)
        num_hf_layers = text_config.num_hidden_layers

        mapping_list = [
            AutoMapping(
                "embedding.word_embeddings.weight", "model.language_model.embed_tokens.weight"
            ),
            AutoMapping("decoder.final_norm.weight", "model.language_model.norm.weight"),
            AutoMapping("output_layer.weight", "lm_head.weight"),
        ]

        for hf_layer_idx in range(num_hf_layers):
            is_kda = attn_types[hf_layer_idx] == "linear_attention"
            is_moe = mlp_types[hf_layer_idx] == "sparse"
            attn_layer_idx = 2 * hf_layer_idx
            ffn_layer_idx = attn_layer_idx + 1
            hf_layer = f"model.language_model.layers.{hf_layer_idx}"
            attn_layer = f"decoder.layers.{attn_layer_idx}"
            ffn_layer = f"decoder.layers.{ffn_layer_idx}"

            # mHC hyper-connections wrap every non-MTP physical layer (attn + ffn).
            mapping_list.extend(self._mhc_mappings(attn_layer, hf_layer, "attn"))
            mapping_list.extend(self._mhc_mappings(ffn_layer, hf_layer, "ffn"))

            if is_kda:
                mapping_list.extend(self._kda_attn_mappings(attn_layer, hf_layer))
            else:
                mapping_list.extend(self._dsa_attn_mappings(attn_layer, hf_layer))

            if is_moe:
                mapping_list.extend(self._moe_ffn_mappings(ffn_layer, hf_layer))
            else:
                mapping_list.extend(self._dense_ffn_mappings(ffn_layer, hf_layer))

        # MTP uses split e/h projections and two inner layers without HF mHC weights.
        num_mtp = int(getattr(text_config, "num_nextn_predict_layers", 0) or 0)
        for mtp_idx in range(num_mtp):
            mtp_hf = f"model.language_model.layers.{mtp_idx + num_hf_layers}"
            mtp_mg = f"mtp.layers.{mtp_idx}"
            eh_proj = f"{mtp_hf}.eh_proj.weight"
            mapping_list.extend(
                [
                    AutoMapping(f"{mtp_mg}.enorm.weight", f"{mtp_hf}.enorm.weight"),
                    AutoMapping(f"{mtp_mg}.hnorm.weight", f"{mtp_hf}.hnorm.weight"),
                    # Split eh_proj [hidden, 2*hidden] along its input dimension.
                    _EhProjSplitMapping(f"{mtp_mg}.e_proj.weight", eh_proj, 0),
                    _EhProjSplitMapping(f"{mtp_mg}.h_proj.weight", eh_proj, 1),
                    AutoMapping(
                        f"{mtp_mg}.final_layernorm.weight", f"{mtp_hf}.shared_head.norm.weight"
                    ),
                ]
            )
            # Inner layer 0 is attention; layer 1 is MoE.
            mtp_attn_layer = f"{mtp_mg}.mtp_model_layer.layers.0"
            mtp_ffn_layer = f"{mtp_mg}.mtp_model_layer.layers.1"
            mapping_list.extend(self._mhc_init_only_mappings(mtp_attn_layer))
            mapping_list.extend(self._mhc_init_only_mappings(mtp_ffn_layer))
            mapping_list.extend(self._dsa_attn_mappings(mtp_attn_layer, mtp_hf))
            mapping_list.extend(self._moe_ffn_mappings(mtp_ffn_layer, mtp_hf))

        # The language model is a submodule of the VLM wrapper, so prefix every
        # Megatron param with ``language_model.`` and append the replicated vision weights.
        return self._prefix_mapping_registry(
            MegatronMappingRegistry(*mapping_list),
            "language_model.",
            ReplicatedMapping("visual.**", "model.visual.**"),
        )

    @staticmethod
    def _mhc_init_only_mappings(mg_layer: str) -> list:
        """Init-only mappings for an mHC hyper_connection with no HF source.

        Used for the MTP layer's inner physical layers, whose ``hyper_connection``
        params (mapping_proj, bias, alpha_pre/post/res) are created by MCore but
        have no counterpart in GLM-5.3-Flash's HF checkpoint.
        """
        hc = "hyper_connection"
        return [
            InitOnlyMapping(f"{mg_layer}.{hc}.mapping_proj.weight"),
            InitOnlyMapping(f"{mg_layer}.{hc}.bias"),
            InitOnlyMapping(f"{mg_layer}.{hc}.alpha_pre"),
            InitOnlyMapping(f"{mg_layer}.{hc}.alpha_post"),
            InitOnlyMapping(f"{mg_layer}.{hc}.alpha_res"),
        ]

    # ------------------------------------------------------------------
    # Sub-mapping builders
    # ------------------------------------------------------------------

    @staticmethod
    def _mhc_mappings(mg_layer: str, hf_layer: str, kind: str) -> list:
        """mHC hyper-connection mappings for one physical layer.

        ``kind`` is 'attn' or 'ffn'. With ``enable_mhc_connections`` MCore wraps
        each physical layer in a ``HyperConnectionHybridLayer`` exposing a single
        ``hyper_connection`` submodule (NOT separate ``self_attention_hyper_connection``
        / ``mlp_hyper_connection``). The checkpoint stores ``hc_{kind}_{fn,base,scale}``
        as bare parameters (no ``.weight`` suffix) on the HF layer.
        """
        hc = "hyper_connection"
        pre = f"{mg_layer}.{hc}.alpha_pre"
        post = f"{mg_layer}.{hc}.alpha_post"
        res = f"{mg_layer}.{hc}.alpha_res"
        scale = f"{hf_layer}.hc_{kind}_scale"
        return [
            ReplicatedMapping(f"{mg_layer}.{hc}.mapping_proj.weight", f"{hf_layer}.hc_{kind}_fn"),
            ReplicatedMapping(f"{mg_layer}.{hc}.bias", f"{hf_layer}.hc_{kind}_base"),
            HCAlphaMapping(pre, scale, 0),
            HCAlphaMapping(post, scale, 1),
            HCAlphaMapping(res, scale, 2),
        ]

    @staticmethod
    def _kda_attn_mappings(mg_layer: str, hf_layer: str) -> list:
        """KDA (linear attention, two-stage gates) weight mappings.

        MCore KDA fuses q|k|v into ``in_proj`` (order q|k|v along dim 0) and
        q|k|v conv into a single ``conv1d``; HF stores them separately.
        f_a/g_a are replicated; f_b/g_b, in_proj, beta_proj, conv1d, A_log,
        dt_bias are TP column-sharded.
        """
        sa = f"{mg_layer}.inner_layer.self_attention"
        hf_attn = f"{hf_layer}.self_attn"
        return [
            AutoMapping(
                f"{mg_layer}.inner_layer.input_layernorm.weight",
                f"{hf_layer}.input_layernorm.weight",
            ),
            # Fused QKV in_proj (q|k|v, column-parallel, no GQA interleave).
            _ColumnParallelConcatMapping(
                f"{sa}.in_proj.weight",
                [
                    f"{hf_attn}.q_proj.weight",
                    f"{hf_attn}.k_proj.weight",
                    f"{hf_attn}.v_proj.weight",
                ],
            ),
            # Beta projection (separate, column-parallel).
            ColumnParallelMapping(f"{sa}.beta_proj.weight", f"{hf_attn}.b_proj.weight"),
            # Two-stage low-rank forget gate: f_a replicated, f_b TP-sharded.
            ReplicatedMapping(f"{sa}.f_a_proj.weight", f"{hf_attn}.f_a_proj.weight"),
            ColumnParallelMapping(f"{sa}.f_b_proj.weight", f"{hf_attn}.f_b_proj.weight"),
            # Two-stage low-rank output gate: g_a replicated, g_b TP-sharded.
            ReplicatedMapping(f"{sa}.g_a_proj.weight", f"{hf_attn}.g_a_proj.weight"),
            ColumnParallelMapping(f"{sa}.g_b_proj.weight", f"{hf_attn}.g_b_proj.weight"),
            # Fused q|k|v conv1d (depthwise). [conv_dim, 1, kernel] -> concat dim 0.
            _ColumnParallelConcatMapping(
                f"{sa}.conv1d.weight",
                [
                    f"{hf_attn}.q_conv1d.weight",
                    f"{hf_attn}.k_conv1d.weight",
                    f"{hf_attn}.v_conv1d.weight",
                ],
            ),
            # Kernel parameters (TP-sharded along dim 0).
            ColumnParallelMapping(f"{sa}.A_log", f"{hf_attn}.A_log"),
            ColumnParallelMapping(f"{sa}.dt_bias", f"{hf_attn}.dt_bias"),
            # Output norm + projection.
            ReplicatedMapping(f"{sa}.out_norm.weight", f"{hf_attn}.o_norm.weight"),
            RowParallelMapping(f"{sa}.out_proj.weight", f"{hf_attn}.o_proj.weight"),
        ]

    @staticmethod
    def _dsa_attn_mappings(mg_layer: str, hf_layer: str) -> list:
        """DSA (MLA + kpool indexer) weight mappings."""
        sa = f"{mg_layer}.inner_layer.self_attention"
        idx = f"{sa}.core_attention.indexer"
        hf_attn = f"{hf_layer}.self_attn"
        hf_idx = f"{hf_attn}.indexer"
        return [
            AutoMapping(
                f"{mg_layer}.inner_layer.input_layernorm.weight",
                f"{hf_layer}.input_layernorm.weight",
            ),
            # MLA projections. The down-projections (q_a/kv_a) are TELinear with
            # parallel_mode="duplicated" → replicated. The up-projections (q_b/kv_b)
            # are TEColumnParallelLinear → column-parallel.
            ReplicatedMapping(f"{sa}.linear_q_down_proj.weight", f"{hf_attn}.q_a_proj.weight"),
            ColumnParallelMapping(f"{sa}.linear_q_up_proj.weight", f"{hf_attn}.q_b_proj.weight"),
            ReplicatedMapping(f"{sa}.q_layernorm.weight", f"{hf_attn}.q_a_layernorm.weight"),
            ReplicatedMapping(
                f"{sa}.linear_kv_down_proj.weight", f"{hf_attn}.kv_a_proj_with_mqa.weight"
            ),
            ColumnParallelMapping(f"{sa}.linear_kv_up_proj.weight", f"{hf_attn}.kv_b_proj.weight"),
            ReplicatedMapping(f"{sa}.kv_layernorm.weight", f"{hf_attn}.kv_a_layernorm.weight"),
            RowParallelMapping(f"{sa}.linear_proj.weight", f"{hf_attn}.o_proj.weight"),
            # DSA kpool indexer. All indexer projections are parallel_mode="duplicated"
            # (replicated) in MCore — see dsa.py build_module(..., parallel_mode="duplicated").
            ReplicatedMapping(f"{idx}.linear_wq_b.weight", f"{hf_idx}.wq_b.weight"),
            ReplicatedMapping(f"{idx}.linear_wk.weight", f"{hf_idx}.wk.weight"),
            ReplicatedMapping(f"{idx}.k_norm.weight", f"{hf_idx}.k_norm.weight"),
            ReplicatedMapping(f"{idx}.k_norm.bias", f"{hf_idx}.k_norm.bias"),
            ReplicatedMapping(f"{idx}.linear_weights_proj.weight", f"{hf_idx}.weights_proj.weight"),
            ReplicatedMapping(
                f"{idx}.index_kpool_compress_ape", f"{hf_idx}.index_kpool_compress_ape"
            ),
            ReplicatedMapping(
                f"{idx}.index_kpool_compress_gate", f"{hf_idx}.index_kpool_compress_gate"
            ),
        ]

    @staticmethod
    def _dense_ffn_mappings(mg_layer: str, hf_layer: str) -> list:
        """Dense MLP FFN mappings."""
        inner = f"{mg_layer}.inner_layer"
        hf_mlp = f"{hf_layer}.mlp"
        return [
            AutoMapping(
                f"{inner}.mlp.linear_fc1.layer_norm_weight",
                f"{hf_layer}.post_attention_layernorm.weight",
            ),
            RowParallelMapping(f"{inner}.mlp.linear_fc2.weight", f"{hf_mlp}.down_proj.weight"),
            GatedMLPMapping(
                f"{inner}.mlp.linear_fc1.weight",
                gate=f"{hf_mlp}.gate_proj.weight",
                up=f"{hf_mlp}.up_proj.weight",
            ),
        ]

    @staticmethod
    def _moe_ffn_mappings(mg_layer: str, hf_layer: str) -> list:
        """MoE FFN (router + shared expert + routed experts) mappings."""
        inner = f"{mg_layer}.inner_layer"
        mlp = f"{inner}.mlp"
        hf_mlp = f"{hf_layer}.mlp"
        return [
            AutoMapping(
                f"{inner}.pre_mlp_layernorm.weight", f"{hf_layer}.post_attention_layernorm.weight"
            ),
            AutoMapping(f"{mlp}.router.weight", f"{hf_mlp}.gate.weight"),
            AutoMapping(f"{mlp}.router.expert_bias", f"{hf_mlp}.gate.e_score_correction_bias"),
            # Shared expert (always-on; no per-token gate scalar in GLM-5.3-Flash).
            RowParallelMapping(
                f"{mlp}.shared_experts.linear_fc2.weight",
                f"{hf_mlp}.shared_experts.down_proj.weight",
            ),
            GatedMLPMapping(
                f"{mlp}.shared_experts.linear_fc1.weight",
                gate=f"{hf_mlp}.shared_experts.gate_proj.weight",
                up=f"{hf_mlp}.shared_experts.up_proj.weight",
            ),
            # Routed experts (grouped-GEMM + sequential fallback).
            RowParallelMapping(
                f"{mlp}.experts.linear_fc2.weight*", f"{hf_mlp}.experts.*.down_proj.weight"
            ),
            RowParallelMapping(
                f"{mlp}.experts.local_experts.*.linear_fc2.weight",
                f"{hf_mlp}.experts.*.down_proj.weight",
            ),
            GatedMLPMapping(
                f"{mlp}.experts.linear_fc1.weight*",
                gate=f"{hf_mlp}.experts.*.gate_proj.weight",
                up=f"{hf_mlp}.experts.*.up_proj.weight",
            ),
            GatedMLPMapping(
                f"{mlp}.experts.local_experts.*.linear_fc1.weight",
                gate=f"{hf_mlp}.experts.*.gate_proj.weight",
                up=f"{hf_mlp}.experts.*.up_proj.weight",
            ),
        ]
