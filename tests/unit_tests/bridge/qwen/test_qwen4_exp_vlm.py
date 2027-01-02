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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/tests/unit_tests/models/qwen/test_qwen4_exp_vlm.py
# Source license: Apache-2.0.

"""VLM/text-only conversion and per-document QSA multimodal rotary contracts."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

from megatron.bridge import AutoBridge
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.models.qwen.qwen4_exp.modeling.model import _Qwen4ExpMultimodalRotaryEmbedding
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QSAIndexer
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import (
    Qwen4ExpBridge,
    Qwen4ExpTextBridge,
)
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_builder import (
    Qwen4ExpModelBuilder,
    Qwen4ExpVLModelBuilder,
)
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import (
    Qwen4ExpModelConfig,
    Qwen4ExpVLModelConfig,
)
from megatron.core.packed_seq_params import PackedSeqParams
from tests.unit_tests.bridge.qwen.test_qwen4_exp_bridge import _text_config_dict

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("runtime_group", [False, True])
def test_hybrid_mrope_accepts_runtime_cp_group(runtime_group):
    rope = _Qwen4ExpMultimodalRotaryEmbedding.__new__(_Qwen4ExpMultimodalRotaryEmbedding)
    torch.nn.Module.__init__(rope)
    rope.inv_freq = torch.tensor([1.0, 0.1, 0.01])
    rope.seq_len_interpolation_factor = None
    rope.is_thd_format = False
    rope.mrope_section = [1, 1, 1]
    rope.cp_group = Mock()
    rope.cp_group.size.return_value = 1
    group = Mock() if runtime_group else None
    if group is not None:
        group.size.return_value = 1
    positions = torch.arange(4.0)
    rope.position_ids = torch.stack((positions, positions + 10, positions + 20))[:, None, :]

    result = rope(4, packed_seq=False, cp_group=group)

    angles = torch.stack((positions, (positions + 10) * 0.1, (positions + 20) * 0.01), dim=-1)
    torch.testing.assert_close(result, torch.cat((angles, angles), dim=-1)[:, None, None, :])
    (group if runtime_group else rope.cp_group).size.assert_called_once_with()
    if runtime_group:
        rope.cp_group.size.assert_not_called()


@pytest.fixture
def full_hf_config():
    text = PretrainedConfig(**_text_config_dict())
    text.model_type = "qwen4_exp_text"
    return PretrainedConfig(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config=text,
        vision_config=PretrainedConfig(
            depth=2,
            hidden_size=128,
            intermediate_size=256,
            num_heads=4,
            out_hidden_size=text.hidden_size,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            in_channels=3,
            num_position_embeddings=16,
            hidden_act="gelu_pytorch_tanh",
            deepstack_visual_indexes=[],
        ),
        image_token_id=248056,
        video_token_id=248057,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
        tie_word_embeddings=False,
    )


def test_text_projection_is_lazy_filters_vision_and_preserves_export_namespace(
    full_hf_config, tmp_path, monkeypatch
):
    tensors = {
        "model.language_model.embed_tokens.weight": torch.arange(12.0).reshape(3, 4),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": torch.arange(4.0),
        "lm_head.weight": torch.arange(12.0).reshape(3, 4) + 20,
        "model.visual.patch_embed.proj.weight": torch.ones(2, 2),
        "mtp.layers.0.weight": torch.ones(2, 2),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    pretrained = PreTrainedCausalLM(tmp_path, device="cpu", torch_dtype=torch.float32)
    pretrained.config = full_hf_config
    full_hf_config.tie_word_embeddings = True
    full_hf_config.text_config.tie_word_embeddings = False
    full_hf_config.text_config.auto_map = {"AutoModel": "custom.MultimodalModel"}
    loaded = []
    original_load = SafeTensorsStateSource.load_tensors

    def record_load(source, keys):
        loaded.extend(keys)
        return original_load(source, keys)

    monkeypatch.setattr(SafeTensorsStateSource, "load_tensors", record_load)
    projected = Qwen4ExpBridge().text_only_pretrained(pretrained)
    assert loaded == []
    assert projected.config.architectures == ["Qwen4ExpForCausalLM"]
    assert projected.config.tie_word_embeddings
    assert not hasattr(projected.config, "auto_map")
    assert projected._text_only
    projected_config = Qwen4ExpTextBridge().hf_config_to_model_config(projected.config)
    assert projected_config.hf_model_text_only
    assert Qwen4ExpModelConfig.from_dict(projected_config.as_dict()).hf_model_text_only
    source = projected.state.source
    assert set(source.get_all_keys()) == {
        "model.embed_tokens.weight",
        "model.hyper_connection_mixer.hc_norm.weight",
        "lm_head.weight",
    }
    assert loaded == []
    weights = source.load_tensors(["model.embed_tokens.weight", "lm_head.weight"])
    assert loaded == ["model.language_model.embed_tokens.weight", "lm_head.weight"]
    torch.testing.assert_close(weights["model.embed_tokens.weight"], tensors[loaded[0]])
    torch.testing.assert_close(weights["lm_head.weight"], tensors["lm_head.weight"])
    assert hasattr(full_hf_config.text_config, "auto_map")
    assert full_hf_config.text_config.tie_word_embeddings is False

    text_bridge = Qwen4ExpTextBridge()
    text_bridge.hf_pretrained = projected
    text_mapping = text_bridge.mapping_registry()
    assert (
        text_mapping.megatron_to_hf_lookup("embedding.word_embeddings.weight").hf_param
        == "model.embed_tokens.weight"
    )
    assert text_mapping.megatron_to_hf_lookup("output_layer.weight").hf_param == "lm_head.weight"
    assert text_mapping.megatron_to_hf_lookup("vision_model.pos_embed.weight") is None
    full_bridge = Qwen4ExpBridge()
    full_bridge.hf_pretrained = pretrained
    full_mapping = full_bridge.mapping_registry()
    assert full_mapping.megatron_to_hf_lookup(
        "language_model.embedding.word_embeddings.weight"
    ).hf_param == ("model.language_model.embed_tokens.weight")
    assert (
        full_mapping.megatron_to_hf_lookup("vision_model.pos_embed.weight").hf_param
        == "model.visual.pos_embed.weight"
    )


@pytest.mark.parametrize("packed", [False, True])
def test_qsa_mrope_uses_each_documents_actual_block_start_frequencies(packed):
    # Exercise the actual pooling and rotary operations without allocating TE projections.
    indexer = QSAIndexer.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.config = SimpleNamespace(
        sequence_parallel=False,
        qwen4_mrope=True,
        apply_rope_fusion=False,
        apply_rotary_pos_emb_in_fp32=False,
        rotary_interleaved=False,
    )
    indexer.pg_collection = SimpleNamespace(cp=None)
    indexer.n_heads = indexer.kv_heads = 1
    indexer.head_dim = 4
    indexer.compress_ratio = 2
    indexer.rotary_interleaved = False
    indexer.q_layernorm = torch.nn.Identity()
    indexer.k_layernorm = torch.nn.Identity()
    indexer.index_qk_proj = Mock(
        side_effect=lambda hidden: (torch.cat((hidden, hidden), dim=-1), None)
    )
    indexer._select_blocks = Mock(
        side_effect=lambda q, *args, **kwargs: (torch.zeros(q.shape[0], 1, dtype=torch.uint8), True)
    )
    # Two documents with identical hidden values and different multimodal positions.
    angles = torch.tensor([[0.0, 0.1, 0.2, 0.3], [1.0, 1.1, 1.2, 1.3]])
    seq, batch = (8, 1) if packed else (4, 2)
    hidden = torch.zeros(seq, batch, 4)
    hidden[..., 0] = 1.0
    token_angles = angles.reshape(seq, batch) if packed else angles.transpose(0, 1)
    frequencies = token_angles[:, :, None, None].expand(seq, batch, 1, 4).contiguous()
    packed_params = None
    if packed:
        boundaries = torch.tensor([0, 4, 8], dtype=torch.int32)
        packed_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=boundaries,
            cu_seqlens_kv=boundaries,
            max_seqlen_q=4,
            max_seqlen_kv=4,
        )

    indexer.forward(hidden, frequencies, packed_params)

    queries, pooled, valid, _, _ = indexer._select_blocks.call_args.args
    assert indexer._select_blocks.call_args.kwargs == {
        "unpacked_sequence_length": None if packed else seq
    }
    expected_queries = torch.zeros(8, 1, 4)
    expected_queries[:, 0, 0] = angles.flatten().cos()
    expected_queries[:, 0, 2] = angles.flatten().sin()
    torch.testing.assert_close(queries, expected_queries)
    expected_pooled = torch.zeros(2, 2, 4)
    block_angles = torch.tensor([[0.0, 0.2], [1.0, 1.2]])
    expected_pooled[:, :, 0] = block_angles.cos()
    expected_pooled[:, :, 2] = block_angles.sin()
    torch.testing.assert_close(pooled, expected_pooled)
    assert valid.all()


def test_qsa_selection_ignores_padding_between_packed_documents():
    """A packed document's queries and selected blocks do not depend on padding before it."""
    torch.manual_seed(0)
    head_dim, max_seqlen = 8, 16
    indexer = QSAIndexer.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.config = SimpleNamespace(
        sequence_parallel=False,
        qwen4_mrope=False,
        apply_rope_fusion=False,
        rotary_interleaved=False,
        multi_latent_attention=False,
    )
    cp_group = Mock()
    cp_group.size.return_value = 1
    cp_group.rank.return_value = 0
    indexer.pg_collection = SimpleNamespace(cp=cp_group)
    indexer.n_heads = indexer.kv_heads = 1
    indexer.head_dim = head_dim
    indexer.compress_ratio = 2
    indexer.block_topk = 2
    indexer.rotary_interleaved = False
    indexer.q_layernorm = torch.nn.Identity()
    indexer.k_layernorm = torch.nn.Identity()
    # The projection's query and key halves are the hidden state's two halves.
    indexer.index_qk_proj = lambda hidden: (hidden, None)
    queries = []
    select_blocks = indexer._select_blocks

    def recording_select_blocks(q, *args, **kwargs):
        queries.append(q)
        return select_blocks(q, *args, **kwargs)

    indexer._select_blocks = recording_select_blocks
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_seqlen).float(), inv_freq)
    rotary = torch.cat((angles, angles), dim=-1)[:, None, None, :]
    first, second = torch.randn(6, 1, 2 * head_dim), torch.randn(16, 1, 2 * head_dim)

    def second_document(padding):
        hidden = torch.cat((first, torch.randn(padding, 1, 2 * head_dim), second))
        unpadded = torch.tensor([0, 6, 22], dtype=torch.int32)
        padded = torch.tensor([0, 6 + padding, 22 + padding], dtype=torch.int32)
        params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=unpadded,
            cu_seqlens_kv=unpadded,
            cu_seqlens_q_padded=padded if padding else None,
            cu_seqlens_kv_padded=padded if padding else None,
            max_seqlen_q=max_seqlen,
            max_seqlen_kv=max_seqlen,
        )
        selection = indexer.forward(hidden, rotary, params)
        assert not selection.all_selected
        bits = selection.selected_bits.view(hidden.shape[0], selection.bits_per_row)
        return queries[-1][6 + padding :], bits[6 + padding :]

    padded_queries, padded_bits = second_document(padding=2)
    reference_queries, reference_bits = second_document(padding=0)
    torch.testing.assert_close(padded_queries, reference_queries, rtol=0, atol=0)
    assert torch.equal(padded_bits, reference_bits)


@pytest.mark.parametrize("text_only", [False, True])
@pytest.mark.parametrize("tied", [False, True])
def test_public_auto_bridge_selects_and_serializes_model_config(
    full_hf_config, tmp_path, text_only, tied
):
    full_hf_config.tie_word_embeddings = tied
    full_hf_config.text_config.tie_word_embeddings = not tied
    config_dict = full_hf_config.to_dict()
    config_dict["model_type"] = "qwen4_exp"
    config_dict["text_config"]["model_type"] = "qwen4_exp_text"
    (tmp_path / "config.json").write_text(json.dumps(config_dict))
    save_file(
        {
            "model.language_model.embed_tokens.weight": torch.ones(2, 2),
            "lm_head.weight": torch.ones(2, 2),
            "model.visual.pos_embed.weight": torch.ones(2, 2),
        },
        str(tmp_path / "model.safetensors"),
    )

    bridge = AutoBridge.from_hf_pretrained(str(tmp_path), text_only=text_only)
    config = bridge.get_model_config()
    expected_config = Qwen4ExpModelConfig if text_only else Qwen4ExpVLModelConfig
    expected_builder = Qwen4ExpModelBuilder if text_only else Qwen4ExpVLModelBuilder
    assert type(config) is expected_config
    assert config.get_builder_cls() is expected_builder
    assert config.hf_model_text_only is text_only
    assert config.share_embeddings_and_output_weights is tied
    config.finalize()
    restored = expected_config.from_dict(config.as_dict())
    assert restored.hf_model_text_only is text_only
    assert restored.get_builder_cls() is expected_builder
    assert restored.share_embeddings_and_output_weights is tied
    if not text_only:
        assert config.vision_config["depth"] == 2
        assert restored.vision_config == config.vision_config
        assert config.mrope_section == restored.transformer.mrope_section == [11, 11, 10]
        assert config.qwen4_mrope and not config.apply_rope_fusion
        assert not config.scatter_embedding_sequence_parallel
    keys = set(bridge.hf_pretrained.state.source.get_all_keys())
    assert "lm_head.weight" in keys
    assert ("model.visual.pos_embed.weight" in keys) is not text_only
    assert (
        "model.embed_tokens.weight" if text_only else "model.language_model.embed_tokens.weight"
    ) in keys
