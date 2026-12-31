# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tensor names of the released DeepSeek-V4.1 checkpoint and of the Megatron model.

The release names tensors by block (``layers.<i>.``); the Megatron model has two hybrid layers
per block, the attention layer ``decoder.layers.<2i>.`` and the MoE layer
``decoder.layers.<2i + 1>.``. The tables here are relative to those prefixes and free of
Megatron imports, so the correspondence can be checked without building a model.
"""

from typing import Any

SOURCE_ONLY_PREFIXES = ("vision.", "aligner.", "mtp.")
"""Released modules that the text model does not build: vision tower, aligner, DSpark head."""

SOURCE_ONLY_NAMES = ("image_start", "image_end", "image_newline")
"""Released image-delimiter embeddings that the text model does not build."""

SOURCE_ONLY_SUFFIXES = (".ffn.gate.bias_vl",)
"""Released per-block tensors that the text model does not build: the image routing bias."""

GLOBAL_NAMES = {
    "embedding.word_embeddings.weight": "embed.weight",
    "output_layer.weight": "head.weight",
    "decoder.final_norm.weight": "norm.weight",
}
"""Megatron parameter -> released tensor, for the parameters outside the blocks."""

HYPER_CONNECTION_NAMES = {
    "mapping_proj.weight": "fn",
    "bias": "base",
    # One released 3-vector holds the scales of the pre, post and stream-mixing logits.
    "alpha_pre": "scale",
    "alpha_post": "scale",
    "alpha_res": "scale",
}
"""Hyper-connection parameter -> suffix of the released ``hc_attn_`` / ``hc_ffn_`` tensor."""

MOE_NAMES = {
    "pre_mlp_layernorm.weight": "ffn_norm.weight",
    "mlp.router.weight": "ffn.gate.weight",
    # The selection bias of text tokens.
    "mlp.router.expert_bias": "ffn.gate.bias",
}
"""MoE-layer parameter (under ``inner_layer.``) -> released tensor, expert weights aside."""

MOE_EXPERT_PROJECTIONS = {"gate": "w1", "up": "w3", "down": "w2"}
"""Role of a SwiGLU projection -> released name, under ``ffn.experts.<e>.`` and
``ffn.shared_experts.``. Megatron fuses gate and up into ``linear_fc1``; down is ``linear_fc2``."""

ENGRAM_NAMES = {"wkv.weight": "wkv.weight", "q_weight": "q_weight", "k_weight": "k_weight"}
"""Engram parameter -> released tensor (under ``engram.``), the tables aside."""

ENGRAM_TABLE_NAME = "engram.embed.weight"
"""Released tensor that holds all hash tables of one Engram layer, back to back."""


def attention_names(
    compress_ratio: int, is_kv_source: bool, is_index_source: bool
) -> dict[str, str]:
    """Attention-layer parameter (under ``inner_layer.``) -> released tensor of the block.

    The CSA2 tensors exist only where the layer's role needs them: a KV source carries the
    compressor (with a gate only when it pools more than one token) and the index-key
    projection, and an index source carries the indexer's query and head-weight projections.

    Args:
        compress_ratio: Tokens per compressed position of the layer; 0 for window-only.
        is_kv_source: Whether the layer compresses its own input.
        is_index_source: Whether the layer selects compressed positions itself.
    """
    names = {
        "input_layernorm.weight": "attn_norm.weight",
        "self_attention.linear_q_down_proj.weight": "attn.wq_a.weight",
        "self_attention.q_layernorm.weight": "attn.q_norm.weight",
        "self_attention.linear_q_up_proj.weight": "attn.wq_b.weight",
        "self_attention.linear_kv_proj.weight": "attn.wkv.weight",
        "self_attention.kv_layernorm.weight": "attn.kv_norm.weight",
        "self_attention.linear_o_group_proj": "attn.wo_a.weight",
        "self_attention.linear_proj.weight": "attn.wo_b.weight",
        "self_attention.core_attention.attn_sink": "attn.attn_sink",
    }
    core = "self_attention.core_attention."
    if is_kv_source:
        names[core + "compressor.linear_wkv.weight"] = "attn.compressor.wkv.weight"
        names[core + "compressor.norm.weight"] = "attn.compressor.norm.weight"
        if compress_ratio > 1:
            names[core + "compressor.linear_wgate.weight"] = "attn.compressor.wgate.weight"
        names[core + "indexer.linear_wk.weight"] = "attn.indexer.wk.weight"
        names[core + "indexer.k_norm.weight"] = "attn.indexer.k_norm.weight"
    if is_index_source:
        names[core + "indexer.linear_wq_b.weight"] = "attn.indexer.wq_b.weight"
        names[core + "indexer.linear_weights_proj.weight"] = "attn.indexer.weights_proj.weight"
    return names


def scale_name(weight_name: str) -> str | None:
    """Name of the scale tensor that accompanies a quantized ``*.weight`` tensor."""
    return weight_name[: -len(".weight")] + ".scale" if weight_name.endswith(".weight") else None


def is_source_only(name: str) -> bool:
    """Whether a released tensor belongs to a part of the model that the text model omits."""
    return (
        name.startswith(SOURCE_ONLY_PREFIXES)
        or name in SOURCE_ONLY_NAMES
        or name.endswith(SOURCE_ONLY_SUFFIXES)
    )


def is_engram_table(name: str) -> bool:
    """Whether a released tensor is an Engram table or its scale."""
    return name.endswith((f".{ENGRAM_TABLE_NAME}", f".{scale_name(ENGRAM_TABLE_NAME)}"))


def _get(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def released_text_weight_names(text_config: Any) -> set[str]:
    """Every released tensor that the text model reads, scale companions excluded.

    Args:
        text_config: The language-model section of the released config, as an object or a dict.
    """
    depth = int(_get(text_config, "num_hidden_layers"))
    ratios = [int(ratio) for ratio in _get(text_config, "compress_ratios")][:depth]
    kv_sources = {int(block) for block in _get(text_config, "kv_source_layer_ids") or []}
    index_sources = {int(block) for block in _get(text_config, "index_source_layer_ids") or []}
    engram_blocks = {int(block) for block in _get(text_config, "engram_layer_ids") or []}
    num_experts = int(_get(text_config, "n_routed_experts"))

    names = set(GLOBAL_NAMES.values())
    for block in range(depth):
        prefix = f"layers.{block}."
        role = (ratios[block], block in kv_sources, block in index_sources)
        names.update(prefix + name for name in attention_names(*role).values())
        names.update(prefix + name for name in MOE_NAMES.values())
        for kind in ("attn", "ffn"):
            names.update(f"{prefix}hc_{kind}_{name}" for name in HYPER_CONNECTION_NAMES.values())
        for projection in MOE_EXPERT_PROJECTIONS.values():
            names.add(f"{prefix}ffn.shared_experts.{projection}.weight")
            names.update(
                f"{prefix}ffn.experts.{expert}.{projection}.weight" for expert in range(num_experts)
            )
        if block in engram_blocks:
            names.add(prefix + ENGRAM_TABLE_NAME)
            names.update(f"{prefix}engram.{name}" for name in ENGRAM_NAMES.values())
    return names
