# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The DeepSeek-V4.1 name tables against the released checkpoint's tensor inventory. CPU only."""

import re
from collections import Counter

from megatron.bridge.models.deepseek.deepseek_v41.modeling import checkpoint_names

# The architecture fields of deepseek-ai/DeepSeek-V4.1-Flash (revision 314113f8) that decide
# which tensors exist.
RELEASED_TEXT_CONFIG = {
    "num_hidden_layers": 40,
    "n_routed_experts": 384,
    # Two window-only blocks, 18 with ratio 2, 20 with ratio 1, then the three DSpark layers.
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
    "kv_source_layer_ids": [2, 8, 14, 20],
    "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "engram_layer_ids": [1, 14],
}

# Tensors per name pattern in that revision's model.safetensors.index.json, for every tensor
# outside the vision tower, the aligner, the DSpark head and the image tokens. ``N`` stands for
# a block and ``E`` for a routed expert.
RELEASED_TEXT_TENSOR_COUNTS = {
    "embed.weight": 1,
    "head.weight": 1,
    "norm.weight": 1,
    "layers.N.attn.attn_sink": 40,
    "layers.N.attn.compressor.norm.weight": 4,
    "layers.N.attn.compressor.wgate.weight": 3,
    "layers.N.attn.compressor.wkv.weight": 4,
    "layers.N.attn.indexer.k_norm.weight": 4,
    "layers.N.attn.indexer.weights_proj.weight": 8,
    "layers.N.attn.indexer.wk.weight": 4,
    "layers.N.attn.indexer.wq_b.scale": 8,
    "layers.N.attn.indexer.wq_b.weight": 8,
    "layers.N.attn.kv_norm.weight": 40,
    "layers.N.attn.q_norm.weight": 40,
    "layers.N.attn.wkv.scale": 40,
    "layers.N.attn.wkv.weight": 40,
    "layers.N.attn.wo_a.scale": 40,
    "layers.N.attn.wo_a.weight": 40,
    "layers.N.attn.wo_b.scale": 40,
    "layers.N.attn.wo_b.weight": 40,
    "layers.N.attn.wq_a.scale": 40,
    "layers.N.attn.wq_a.weight": 40,
    "layers.N.attn.wq_b.scale": 40,
    "layers.N.attn.wq_b.weight": 40,
    "layers.N.attn_norm.weight": 40,
    "layers.N.engram.embed.scale": 2,
    "layers.N.engram.embed.weight": 2,
    "layers.N.engram.k_weight": 2,
    "layers.N.engram.q_weight": 2,
    "layers.N.engram.wkv.scale": 2,
    "layers.N.engram.wkv.weight": 2,
    "layers.N.ffn.experts.E.w1.scale": 15360,
    "layers.N.ffn.experts.E.w1.weight": 15360,
    "layers.N.ffn.experts.E.w2.scale": 15360,
    "layers.N.ffn.experts.E.w2.weight": 15360,
    "layers.N.ffn.experts.E.w3.scale": 15360,
    "layers.N.ffn.experts.E.w3.weight": 15360,
    "layers.N.ffn.gate.bias": 40,
    "layers.N.ffn.gate.weight": 40,
    "layers.N.ffn.shared_experts.w1.scale": 40,
    "layers.N.ffn.shared_experts.w1.weight": 40,
    "layers.N.ffn.shared_experts.w2.scale": 40,
    "layers.N.ffn.shared_experts.w2.weight": 40,
    "layers.N.ffn.shared_experts.w3.scale": 40,
    "layers.N.ffn.shared_experts.w3.weight": 40,
    "layers.N.ffn_norm.weight": 40,
    "layers.N.hc_attn_base": 40,
    "layers.N.hc_attn_fn": 40,
    "layers.N.hc_attn_scale": 40,
    "layers.N.hc_ffn_base": 40,
    "layers.N.hc_ffn_fn": 40,
    "layers.N.hc_ffn_scale": 40,
}


def _pattern(name: str) -> str:
    name = re.sub(r"\.experts\.\d+\.", ".experts.E.", name)
    return re.sub(r"^layers\.\d+\.", "layers.N.", name)


def test_name_tables_cover_exactly_the_released_text_weights():
    mapped = checkpoint_names.released_text_weight_names(RELEASED_TEXT_CONFIG)
    released_weights = {
        pattern: count
        for pattern, count in RELEASED_TEXT_TENSOR_COUNTS.items()
        if not pattern.endswith(".scale")
    }
    assert dict(Counter(_pattern(name) for name in mapped)) == released_weights


def test_every_released_scale_accompanies_a_mapped_weight():
    mapped = Counter(
        _pattern(name) for name in checkpoint_names.released_text_weight_names(RELEASED_TEXT_CONFIG)
    )
    for pattern, count in RELEASED_TEXT_TENSOR_COUNTS.items():
        if pattern.endswith(".scale"):
            assert mapped[pattern[: -len(".scale")] + ".weight"] == count, pattern


def test_role_specific_tensors_sit_on_the_layers_of_that_role():
    mapped = checkpoint_names.released_text_weight_names(RELEASED_TEXT_CONFIG)

    def blocks(suffix):
        return sorted(
            int(name.split(".")[1])
            for name in mapped
            if name.endswith(suffix) and "layers." in name
        )

    assert blocks("attn.compressor.wkv.weight") == [2, 8, 14, 20]
    # Block 20 pools one token per position, so it has no gate.
    assert blocks("attn.compressor.wgate.weight") == [2, 8, 14]
    assert blocks("attn.indexer.wk.weight") == [2, 8, 14, 20]
    assert blocks("attn.indexer.wq_b.weight") == [2, 8, 14, 20, 24, 28, 32, 36]
    assert blocks("engram.embed.weight") == [1, 14]


def test_source_only_tensors_are_recognized():
    for name in (
        "vision.blocks.3.attn.wqkv.weight",
        "aligner.w1.bias",
        "mtp.0.ffn.experts.5.w1.weight",
        "mtp.2.markov_head.embed.weight",
        "image_newline",
        "layers.7.ffn.gate.bias_vl",
    ):
        assert checkpoint_names.is_source_only(name), name
    for name in ("layers.7.ffn.gate.bias", "embed.weight", "layers.1.engram.embed.weight"):
        assert not checkpoint_names.is_source_only(name), name


def test_scale_and_engram_table_names():
    assert checkpoint_names.scale_name("layers.0.attn.wq_a.weight") == "layers.0.attn.wq_a.scale"
    assert checkpoint_names.scale_name("layers.0.attn.attn_sink") is None
    assert checkpoint_names.is_engram_table("layers.1.engram.embed.weight")
    assert checkpoint_names.is_engram_table("layers.14.engram.embed.scale")
    assert not checkpoint_names.is_engram_table("layers.1.engram.wkv.weight")
    assert not checkpoint_names.is_engram_table("embed.weight")
