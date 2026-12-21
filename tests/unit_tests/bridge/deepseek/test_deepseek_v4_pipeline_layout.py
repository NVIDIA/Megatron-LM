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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/recipes/test_deepseek_v4_pipeline_layout.py
# Source license: Apache-2.0.

"""Native pipeline allocation for DeepSeek V4 attention/MoE pairs."""

from unittest.mock import patch

import pytest
from transformers import DeepseekV4Config

from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.bridge.models.common.transformer_config import MLATransformerConfig
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_bridge import (
    DeepSeekV4Bridge,
    set_deepseek_v4_pipeline_model_parallel_layout,
)
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_config import DeepSeekV4ModelConfig
from megatron.core.models.hybrid import hybrid_layer_allocation as allocation
from megatron.core.models.hybrid.hybrid_model import (
    _get_hash_moe_layer_threshold,
    _validate_hash_moe_pipeline_placement,
)
from megatron.core.transformer.enums import LayerType
from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout

# DeepSeek-V4-Flash's architecture: 43 logical layers plus one MTP layer.
_DEEPSEEK_V4_HF_CONFIG = {
    "hidden_size": 4096,
    "moe_intermediate_size": 2048,
    "num_hidden_layers": 43,
    "num_attention_heads": 64,
    "num_key_value_heads": 1,
    "head_dim": 512,
    "q_lora_rank": 1024,
    "qk_rope_head_dim": 64,
    "n_routed_experts": 256,
    "n_shared_experts": 1,
    "num_experts_per_tok": 6,
    "scoring_func": "sqrtsoftplus",
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.5,
    "vocab_size": 129280,
    "max_position_embeddings": 1048576,
    "rope_theta": 10000,
    "compress_rope_theta": 160000,
    "rope_scaling": {
        "type": "yarn",
        "factor": 16,
        "original_max_position_embeddings": 65536,
        "beta_fast": 32,
        "beta_slow": 1,
    },
    # Per-layer compression ratios plus the MTP layer.
    "compress_ratios": [0, 0] + [4, 128] * 20 + [4, 0],
    "num_hash_layers": 3,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "swiglu_limit": 10.0,
    "sliding_window": 128,
    "o_groups": 8,
    "o_lora_rank": 1024,
    "index_n_heads": 64,
    "index_head_dim": 128,
    "index_topk": 512,
    "num_nextn_predict_layers": 1,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "dtype": "bfloat16",
}


def _model_config(logical_layers, pp, vp=None):
    """A small DeepSeek-V4 model config with ``logical_layers`` attention/MoE pairs and one MTP depth."""
    pattern = "WEWE" + "".join("CE" if i % 2 == 0 else "HE" for i in range(logical_layers - 2))
    return DeepSeekV4ModelConfig(
        transformer=MLATransformerConfig(
            num_layers=2 * logical_layers,
            hidden_size=128,
            num_attention_heads=4,
            num_moe_experts=8,
            moe_ffn_hidden_size=256,
            ffn_hidden_size=256,
            moe_token_dispatcher_type="alltoall",
            mtp_num_layers=1,
            mtp_hybrid_override_pattern="WE",
            pipeline_model_parallel_size=pp,
            virtual_pipeline_model_parallel_size=vp,
        ),
        hybrid_layer_pattern=pattern,
        vocab_size=1280,
    )


def _flash_model_config(pp, vp=None):
    """DeepSeek-V4-Flash's model config, as the conversion CLI lays it out for ``pp`` and ``vp``."""
    hf_config = DeepseekV4Config(**_DEEPSEEK_V4_HF_CONFIG)
    hf_config.architectures = ["DeepseekV4ForCausalLM"]
    cfg = AutoBridge.from_hf_config(hf_config).get_model_config()
    cfg.pipeline_model_parallel_size = pp
    cfg.virtual_pipeline_model_parallel_size = vp
    set_deepseek_v4_pipeline_model_parallel_layout(cfg)
    return cfg


def _segment_lengths(cfg):
    return [len(segment) for segment in cfg.hybrid_layer_pattern.split("/")[0].split("|")]


@pytest.mark.parametrize(
    ("logical_layers", "pp", "vp", "counts"),
    [
        (43, 8, None, [6] * 3 + [5] * 5),
        (43, 4, 4, [3] * 11 + [2] * 5),
        (61, 4, None, [16, 15, 15, 15]),
    ],
)
def test_native_pipeline_segments_match_mcore_allocation(logical_layers, pp, vp, counts):
    cfg = _model_config(logical_layers, pp, vp)
    original_pattern = cfg.hybrid_layer_pattern
    set_deepseek_v4_pipeline_model_parallel_layout(cfg)

    segments = cfg.hybrid_layer_pattern.split("|")
    assert "".join(segments) == original_pattern
    assert [len(segment) for segment in segments] == [2 * count for count in counts]
    assert all(segment.endswith("E") for segment in segments)
    assert segments[0].count("E") >= 3
    layout = PipelineParallelLayerLayout(
        cfg.pipeline_model_parallel_layout, pipeline_model_parallel_size=pp
    )
    mtp_standalone = layout.validate_layer_layout(cfg.num_layers, cfg.mtp_num_layers)
    assert not mtp_standalone
    assert layout.layout[0][0][0] is LayerType.embedding
    assert layout.layout[-1][-1][-2:] == [LayerType.mtp, LayerType.loss]

    for index, segment in enumerate(segments):
        pp_rank, vp_rank = index % pp, index // pp
        with (
            patch.object(allocation.torch.distributed, "get_rank", return_value=pp_rank),
            patch.object(allocation.torch.distributed, "get_world_size", return_value=pp),
            patch.object(allocation, "log_on_each_pipeline_stage"),
        ):
            configs, offset = allocation.select_pipeline_segment(
                cfg.hybrid_layer_pattern, cfg, object(), vp_rank if vp else None
            )
        assert offset == 2 * sum(counts[:index])
        assert "".join(allocation.get_layer_type_list_from_layer_config_list(configs)) == segment
        assert layout.layout[pp_rank][vp_rank].count(LayerType.decoder) == len(configs)


def test_explicit_stage_counts_keep_last_stage_room_for_mtp():
    cfg = _model_config(61, 4, 4)
    set_deepseek_v4_pipeline_model_parallel_layout(cfg, logical_layers_per_stage=[4] * 15 + [1])
    assert [len(segment) for segment in cfg.hybrid_layer_pattern.split("|")] == [8] * 15 + [2]
    assert cfg.pipeline_model_parallel_layout[-1] == ["decoder", "decoder", "mtp", "loss"]


def test_native_pipeline_segments_keep_bracketed_groups():
    """EP-overlap brackets survive re-segmentation, and the segments count physical layers."""
    cfg = _model_config(6, 2)
    flat = cfg.hybrid_layer_pattern
    cfg.hybrid_layer_pattern = "".join(f"[{flat[i : i + 2]}]" for i in range(0, len(flat), 2))
    set_deepseek_v4_pipeline_model_parallel_layout(cfg)
    assert cfg.hybrid_layer_pattern.split("|") == ["[WE][WE][CE]", "[HE][CE][HE]"]
    cfg.validate()


def test_return_to_pp_one_removes_inherited_stage_boundaries_and_keeps_mtp():
    cfg = _model_config(43, 8)
    original_pattern = cfg.hybrid_layer_pattern
    cfg.hybrid_layer_pattern += "/WE"
    set_deepseek_v4_pipeline_model_parallel_layout(cfg)
    cfg.pipeline_model_parallel_size = 1
    set_deepseek_v4_pipeline_model_parallel_layout(cfg)
    assert cfg.pipeline_model_parallel_layout is None
    assert cfg.hybrid_layer_pattern == original_pattern + "/WE"


def test_reapplying_layout_is_idempotent():
    cfg = _model_config(43, 4, 4)
    set_deepseek_v4_pipeline_model_parallel_layout(cfg)
    expected = cfg.hybrid_layer_pattern, cfg.pipeline_model_parallel_layout
    set_deepseek_v4_pipeline_model_parallel_layout(cfg)
    assert (cfg.hybrid_layer_pattern, cfg.pipeline_model_parallel_layout) == expected


def test_finalize_keeps_mcore_even_split_for_pattern_without_pipes():
    cfg = _model_config(43, 1)
    cfg.pipeline_model_parallel_size = 2

    cfg.finalize()


@pytest.mark.parametrize(("pp", "vp"), [(1, None), (2, None), (8, None), (4, 2)])
def test_model_config_rejects_segments_left_from_another_topology(pp, vp):
    cfg = _flash_model_config(4)
    cfg.pipeline_model_parallel_size = pp
    cfg.virtual_pipeline_model_parallel_size = vp
    cfg.pipeline_model_parallel_layout = None

    with pytest.raises(ValueError, match="has 4 pipeline segments"):
        cfg.validate()


def test_model_config_rejects_layout_that_disagrees_with_segments():
    cfg = _flash_model_config(4)
    layout = [list(stage) for stage in cfg.pipeline_model_parallel_layout]
    # Move one attention/MoE pair to the first stage: same totals, different split from the segments.
    layout[0].extend(["decoder"] * 2)
    del layout[1][:2]
    cfg.pipeline_model_parallel_layout = layout

    with pytest.raises(ValueError, match="decoder layers per stage"):
        cfg.validate()


def test_model_config_checks_a_command_line_layout_string():
    cfg = _flash_model_config(4)
    lengths = _segment_lengths(cfg)
    stages = "|".join(f"t*{count}" for count in lengths)
    cfg.pipeline_model_parallel_layout = f"E{stages}mL"
    cfg.validate()

    shifted = [lengths[0] + 2, lengths[1] - 2, *lengths[2:]]
    cfg.pipeline_model_parallel_layout = "E" + "|".join(f"t*{count}" for count in shifted) + "mL"
    with pytest.raises(ValueError, match="decoder layers per stage"):
        cfg.validate()


def _layout_as(layout_form, cfg):
    """The config's explicit layout as a command-line string, a list, or a parsed layout."""
    if layout_form == "string":
        return "E" + "|".join(f"t*{count}" for count in _segment_lengths(cfg)) + "mL"
    if layout_form == "parsed":
        return PipelineParallelLayerLayout(
            layout=cfg.pipeline_model_parallel_layout,
            pipeline_model_parallel_size=cfg.pipeline_model_parallel_size,
        )
    return cfg.pipeline_model_parallel_layout


@pytest.mark.parametrize("layout_form", ["string", "list", "parsed"])
def test_finalize_infers_vpp_from_an_explicit_layout(layout_form):
    # An eight-stage PP4 layout implies VPP2, which MCore sets during finalization.
    cfg = _flash_model_config(4, 2)
    cfg.pipeline_model_parallel_layout = _layout_as(layout_form, cfg)
    cfg.virtual_pipeline_model_parallel_size = None

    cfg.finalize()

    assert cfg.virtual_pipeline_model_parallel_size == 2


@pytest.mark.parametrize("layout_form", ["string", "list", "parsed"])
def test_model_config_rejects_segments_that_do_not_match_the_layout_vpp(layout_form):
    # Four PP4 segments cannot fill the eight stages of a layout that implies VPP2.
    layout = _layout_as(layout_form, _flash_model_config(4, 2))
    cfg = _flash_model_config(4)
    cfg.pipeline_model_parallel_layout = layout

    with pytest.raises(ValueError, match="has 4 pipeline segments"):
        cfg.validate()


@pytest.mark.parametrize("counts", [[4] * 16, [4] * 14 + [5], [4] * 15 + [-1]])
def test_invalid_stage_counts_fail_before_model_construction(counts):
    cfg = _model_config(61, 4, 4)
    with pytest.raises(ValueError, match="stage counts"):
        set_deepseek_v4_pipeline_model_parallel_layout(cfg, logical_layers_per_stage=counts)


def _validate_hash_moe_placement(pattern, num_hash_layers):
    """Apply MCore's per-stage hash-MoE check to every pipe segment of ``pattern``."""
    threshold = _get_hash_moe_layer_threshold(pattern.replace("|", ""), num_hash_layers)
    offset = 0
    for index, segment in enumerate(pattern.split("|")):
        _validate_hash_moe_pipeline_placement(
            list(segment), offset, threshold, pre_process=index == 0
        )
        offset += len(segment)


def test_even_split_would_leave_hash_moe_layers_off_the_embedding_stage():
    # Four logical blocks with three hash-routed MoE layers: an even PP2 split puts the third on stage 1.
    with pytest.raises(ValueError, match="hash MoE layers must be in the same pipeline"):
        _validate_hash_moe_placement("WEWE|CEHE", num_hash_layers=3)


@pytest.mark.parametrize(
    ("logical_layers", "pp", "counts"),
    [(4, 2, [3, 1]), (43, 32, [3] + [2] * 9 + [1] * 22), (43, 8, [6] * 3 + [5] * 5)],
)
def test_default_split_keeps_hash_moe_layers_on_the_embedding_stage(logical_layers, pp, counts):
    cfg = _model_config(logical_layers, pp)
    cfg.moe_num_hash_layers = 3
    set_deepseek_v4_pipeline_model_parallel_layout(cfg)

    assert [len(segment) // 2 for segment in cfg.hybrid_layer_pattern.split("|")] == counts
    _validate_hash_moe_placement(cfg.hybrid_layer_pattern, cfg.moe_num_hash_layers)


def test_conversion_hook_lays_out_physical_layers_of_the_truncated_flash_model():
    # The GPU conversion check truncates DeepSeek-V4-Flash to four logical layers plus MTP.
    cfg = _model_config(4, 2)
    cfg.moe_num_hash_layers = 3
    DeepSeekV4Bridge.configure_pipeline_layout(cfg)

    assert cfg.hybrid_layer_pattern == "WEWECE|HE"
    assert cfg.pipeline_model_parallel_layout == [
        ["embedding"] + ["decoder"] * 6,
        ["decoder"] * 2 + ["mtp", "loss"],
    ]
    layout = PipelineParallelLayerLayout(
        cfg.pipeline_model_parallel_layout, pipeline_model_parallel_size=2
    )
    assert not layout.validate_layer_layout(cfg.num_layers, cfg.mtp_num_layers)
    _validate_hash_moe_placement(cfg.hybrid_layer_pattern, cfg.moe_num_hash_layers)
