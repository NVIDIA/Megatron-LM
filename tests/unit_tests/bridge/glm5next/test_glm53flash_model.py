# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/glm5next/test_glm53flash_model.py
# Source license: Apache-2.0.

"""Tests for the GLM-5.3-Flash VLM wrapper: pipeline stages, packed layouts and MTP depth."""

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.bridge.models.glm.glm53flash import glm53flash_bridge
from megatron.bridge.models.glm.glm53flash.glm53flash_bridge import GLM53FlashBridge
from megatron.bridge.models.glm.glm53flash.modeling.model import GLM53FlashModel
from megatron.core import utils as core_utils
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.packed_seq_params import PackedSeqParams

pytestmark = pytest.mark.unit

HIDDEN = 3
LABEL_OFFSET = 1000


class _Group:
    def __init__(self, size: int, rank: int = 0):
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank


class _StubLanguageModel:
    """Records the language-model call; embeds a token ID as a constant hidden vector."""

    def __init__(self):
        self.calls = []
        self.embedding_calls = 0
        self.input_tensor = None
        self.share_embeddings_and_output_weights = False
        self.shared_embedding_or_output_weight = None

    def embedding(self, input_ids, position_ids=None):
        self.embedding_calls += 1
        # [batch, seq] -> [seq, batch, hidden]
        return (
            input_ids.float()
            .unsqueeze(-1)
            .expand(*input_ids.shape, HIDDEN)
            .transpose(0, 1)
            .contiguous()
        )

    def set_input_tensor(self, input_tensor):
        self.input_tensor = input_tensor

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        return torch.zeros(1)


def _pg_collection(*, tp=1, cp=1, cp_rank=0):
    return SimpleNamespace(tp=_Group(tp), cp=_Group(cp, cp_rank), pp=_Group(1))


def _config(*, fp8=None, sequence_parallel=False):
    """Stand-in for the transformer config a builder passes: no process groups or LM factory."""
    return SimpleNamespace(
        fp8=fp8,
        sequence_parallel=sequence_parallel,
        params_dtype=None,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )


def _model(
    *, pre_process=True, post_process=True, tp=1, cp=1, cp_rank=0, **config_kwargs
) -> GLM53FlashModel:
    """Build the wrapper as ``GLM53FlashModelBuilder`` does, with a stub language model."""
    language_model = _StubLanguageModel()
    # Construct without the HF vision tower, then mark the stage that embeds tokens.
    model = GLM53FlashModel(
        _config(**config_kwargs),
        pre_process=False,
        post_process=post_process,
        build_language_model=lambda **_: language_model,
        pg_collection=_pg_collection(tp=tp, cp=cp, cp_rank=cp_rank),
    )
    model.pre_process = pre_process
    return model


def _dense_batch():
    """Two right-padded rows with valid lengths 2 and 3; labels and loss mask derive from IDs."""
    input_ids = torch.tensor([[11, 12, 0, 0], [21, 22, 23, 0]])
    attention_mask = input_ids != 0
    labels = torch.where(attention_mask, input_ids + LABEL_OFFSET, -100)
    loss_mask = attention_mask.float()
    return input_ids, attention_mask, labels, loss_mask


def _assert_aligned_supervision(call, loss_mask):
    """Packed labels, loss mask and embeddings must follow the packed token order exactly."""
    packed_ids = call["input_ids"]
    valid = packed_ids != 0
    torch.testing.assert_close(call["labels"], torch.where(valid, packed_ids + LABEL_OFFSET, 0))
    torch.testing.assert_close(loss_mask, valid.float())
    torch.testing.assert_close(call["loss_mask"], loss_mask)
    # Embeddings are [tokens, 1, hidden] and encode each packed token ID.
    torch.testing.assert_close(call["decoder_input"][:, 0, 0], packed_ids[0].float())


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


def test_non_preprocess_stage_constructs_and_forwards_without_vision_or_embedding():
    model = _model(pre_process=False, post_process=True)
    assert not hasattr(model, "visual")
    assert not hasattr(model, "get_image_features")

    activations = torch.randn(5, 1, HIDDEN)
    model.set_input_tensor(activations)
    input_ids, attention_mask, labels, loss_mask = _dense_batch()
    output, packed_loss_mask = model(
        input_ids=input_ids, labels=labels, loss_mask=loss_mask, attention_mask=attention_mask
    )

    language_model = model.language_model
    assert language_model.input_tensor is activations
    assert language_model.embedding_calls == 0
    assert len(language_model.calls) == 1
    call = language_model.calls[0]
    assert call["decoder_input"] is None
    torch.testing.assert_close(call["input_ids"], torch.tensor([[11, 12, 21, 22, 23]]))
    torch.testing.assert_close(
        call["packed_seq_params"].cu_seqlens_q, torch.tensor([0, 2, 5], dtype=torch.int32)
    )
    torch.testing.assert_close(call["labels"], torch.tensor([[1011, 1012, 1021, 1022, 1023]]))
    torch.testing.assert_close(packed_loss_mask, torch.ones(1, 5))


def test_dense_rows_reject_masks_other_than_a_keep_mask():
    """The KDA layers cannot apply an arbitrary mask, so a 4-D mask fails instead of being dropped."""
    model = _model()
    input_ids, attention_mask, _, _ = _dense_batch()
    four_d_mask = attention_mask[:, None, None, :].expand(-1, 1, input_ids.size(1), -1)
    with pytest.raises(ValueError, match=r"\[batch, seq\] keep mask"):
        model(input_ids=input_ids, attention_mask=four_d_mask)
    assert model.language_model.calls == []


def _vision_stand_in() -> torch.nn.Module:
    """A module with the children of Transformers' Glm5NextVisionModel, in its forward order."""
    visual = torch.nn.Module()
    visual.patch_embed = torch.nn.Linear(2, 2)
    visual.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
    visual.post_layernorm = torch.nn.LayerNorm(2)
    visual.downsample = torch.nn.Conv2d(2, 2, 1)
    visual.merger = torch.nn.Linear(2, 2)
    return visual


@pytest.mark.parametrize(
    ("freeze_vision_model", "freeze_vision_projection", "frozen"),
    [
        (True, False, {"patch_embed", "blocks", "post_layernorm"}),
        (False, True, {"downsample", "merger"}),
        (True, True, {"patch_embed", "blocks", "post_layernorm", "downsample", "merger"}),
    ],
)
def test_freeze_covers_every_vision_submodule(
    freeze_vision_model, freeze_vision_projection, frozen
):
    """The vision model is every vision submodule but the projection (spatial merge + merger)."""
    model = _model()
    model.visual = _vision_stand_in()
    model.freeze(
        freeze_language_model=False,
        freeze_vision_model=freeze_vision_model,
        freeze_vision_projection=freeze_vision_projection,
    )
    for name, module in model.visual.named_children():
        for param in module.parameters():
            assert param.requires_grad is (name not in frozen), name


def test_freezing_vision_model_and_projection_freezes_the_whole_hf_vision_tower():
    modeling = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    configuration = pytest.importorskip("transformers.models.glm5_next.configuration_glm5_next")
    vision_config = configuration.Glm5NextVisionConfig(
        depth=1, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=32
    )
    model = _model()
    model.visual = modeling.Glm5NextVisionModel._from_config(vision_config)
    model.freeze(
        freeze_language_model=False, freeze_vision_model=True, freeze_vision_projection=False
    )
    trainable = {
        name.split(".")[0] for name, p in model.visual.named_parameters() if p.requires_grad
    }
    assert trainable == set(GLM53FlashModel.VISION_PROJECTION_MODULES)
    model.freeze(
        freeze_language_model=False, freeze_vision_model=False, freeze_vision_projection=True
    )
    assert not any(p.requires_grad for p in model.visual.parameters())


def _thd_partitioned_indices(cu_seqlens, total_tokens, cp_size, cp_rank):
    """CPU stand-in for Transformer Engine's ``thd_get_partitioned_indices`` CUDA kernel.

    Each sequence splits into ``2 * cp_size`` equal chunks, and rank ``r`` keeps chunks ``r`` and
    ``2 * cp_size - 1 - r``.
    """
    bounds = cu_seqlens.tolist()
    pieces = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        chunk = (end - start) // (2 * cp_size)
        for index in (cp_rank, 2 * cp_size - 1 - cp_rank):
            pieces.append(torch.arange(start + index * chunk, start + (index + 1) * chunk))
    return torch.cat(pieces)


@pytest.mark.parametrize(
    ("cp_rank", "expected"), [(0, [0, 1, 6, 7, 8, 9, 14, 15]), (1, [2, 3, 4, 5, 10, 11, 12, 13])]
)
def test_packed_cp2_stream_reaches_the_language_model_through_core_partitioning(
    cp_rank, expected, monkeypatch
):
    """An already-packed CP2 stream is split by Megatron-Core's THD partitioning.

    Only Transformer Engine's CUDA index kernel and the process-group queries are replaced.
    """
    monkeypatch.setattr(
        core_utils, "tex", SimpleNamespace(thd_get_partitioned_indices=_thd_partitioned_indices)
    )
    get_world_size, get_rank = torch.distributed.get_world_size, torch.distributed.get_rank
    monkeypatch.setattr(
        torch.distributed,
        "get_world_size",
        lambda group=None: group.size() if isinstance(group, _Group) else get_world_size(group),
    )
    monkeypatch.setattr(
        torch.distributed,
        "get_rank",
        lambda group=None: group.rank() if isinstance(group, _Group) else get_rank(group),
    )
    model = _model(cp=2, cp_rank=cp_rank)
    # Two eight-token documents; each splits into four two-token chunks for CP2.
    input_ids = torch.arange(11, 27).unsqueeze(0)
    labels = input_ids + LABEL_OFFSET
    loss_mask = (input_ids % 3 != 0).float()
    cu_seqlens = torch.tensor([0, 8, 16], dtype=torch.int32)
    packed_seq_params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens,
        cu_seqlens_kv_padded=cu_seqlens,
        max_seqlen_q=8,
        max_seqlen_kv=8,
    )

    _, cp_loss_mask = model(
        input_ids=input_ids, labels=labels, loss_mask=loss_mask, packed_seq_params=packed_seq_params
    )

    index = torch.tensor(expected)
    call = model.language_model.calls[0]
    torch.testing.assert_close(call["input_ids"], input_ids[:, index])
    # Embeddings are [tokens, 1, hidden] and encode each selected token ID.
    torch.testing.assert_close(call["decoder_input"][:, 0, 0], input_ids[0, index].float())
    torch.testing.assert_close(call["labels"], labels[:, index])
    torch.testing.assert_close(call["loss_mask"], loss_mask[:, index])
    torch.testing.assert_close(cp_loss_mask, loss_mask[:, index])
    # Positions restart at each document start.
    torch.testing.assert_close(call["position_ids"], (torch.arange(16) % 8)[index].unsqueeze(0))
    assert call["packed_seq_params"] is packed_seq_params


def test_builder_supplies_language_model_and_process_groups():
    model = _model(tp=2)
    assert model._process_groups() is model.pg_collection
    assert model.share_embeddings_and_output_weights is False

    input_ids, attention_mask, _, _ = _dense_batch()
    model(input_ids=input_ids, attention_mask=attention_mask)
    # TP2 alignment from the builder's process groups pads the second sequence to four tokens.
    packed_seq_params = model.language_model.calls[0]["packed_seq_params"]
    torch.testing.assert_close(
        packed_seq_params.cu_seqlens_q, torch.tensor([0, 2, 6], dtype=torch.int32)
    )


# ---------------------------------------------------------------------------
# Builder config: MTP depth
# ---------------------------------------------------------------------------


def _glm_config(num_nextn_predict_layers: int):
    config_module = pytest.importorskip("transformers.models.glm5_next.configuration_glm5_next")
    return config_module.Glm5NextConfig(
        text_config={
            "scoring_func": "sigmoid",
            "num_nextn_predict_layers": num_nextn_predict_layers,
            "linear_attn_config": {"num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4},
        }
    )


def _language_config(config):
    """Return the builder-backed model config for a HF config."""
    return GLM53FlashBridge().hf_config_to_model_config(config)


def test_zero_depth_source_stays_mtp_free_after_repeated_finalize():
    config = _glm_config(0)
    language_config = _language_config(config)
    for _ in range(2):
        language_config.finalize()
        assert language_config.mtp_num_layers == 0
        assert language_config.mtp_hybrid_override_pattern is None
        assert Symbols.MTP_SEPARATOR not in language_config.hybrid_layer_pattern

    bridge = GLM53FlashBridge()
    bridge.hf_config = config
    assert not any(
        ".mtp." in mapping.megatron_param for mapping in bridge.mapping_registry().mappings
    )


@pytest.mark.parametrize("num_mtp", [1, 2])
def test_positive_depth_source_keeps_its_mtp_depth(num_mtp):
    config = _glm_config(num_mtp)
    language_config = _language_config(config)
    assert language_config.mtp_use_repeated_layer
    assert language_config.mtp_loss_scaling_factor == 0.1
    for _ in range(2):
        language_config.finalize()
        assert language_config.mtp_num_layers == num_mtp
        assert language_config.hybrid_layer_pattern.count(Symbols.MTP_SEPARATOR) == num_mtp
        assert language_config.hybrid_layer_pattern.endswith(Symbols.MTP_SEPARATOR + "DE")

    bridge = GLM53FlashBridge()
    bridge.hf_config = config
    mtp_params = {
        mapping.megatron_param
        for mapping in bridge.mapping_registry().mappings
        if ".mtp." in mapping.megatron_param
    }
    assert f"language_model.mtp.layers.{num_mtp - 1}.e_proj.weight" in mtp_params
