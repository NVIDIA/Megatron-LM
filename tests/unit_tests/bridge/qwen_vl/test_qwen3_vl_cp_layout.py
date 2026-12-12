# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.qwen.qwen3.modeling.model import (
    Qwen3VLModel,
    _get_cp_local_vision_embed_indices,
    _get_language_model_cp_layout,
    _is_packed_input_pre_sharded,
)
from megatron.core.packed_seq_params import PackedSeqParams

_MODEL_MODULE = "megatron.bridge.models.qwen.qwen3.modeling.model"


def _make_packed_seq_params(cu_seqlens, cu_seqlens_padded=None):
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32)
    cu_seqlens_padded = (
        cu_seqlens
        if cu_seqlens_padded is None
        else torch.tensor(cu_seqlens_padded, dtype=torch.int32)
    )
    max_seqlen = int((cu_seqlens_padded[1:] - cu_seqlens_padded[:-1]).max())
    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens_padded,
        cu_seqlens_kv_padded=cu_seqlens_padded,
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
    )


class _FakeHybridModel:
    """Stands in for ``HybridModel`` in the layout checks."""


@pytest.mark.parametrize("layout", ["zigzag", "contiguous"])
def test_language_model_cp_layout_follows_hybrid_boundary_layout(layout, monkeypatch):
    monkeypatch.setattr(f"{_MODEL_MODULE}.HybridModel", _FakeHybridModel)
    config = SimpleNamespace(linear_cp_layout=layout, attention_cp_layout=layout)

    assert _get_language_model_cp_layout(_FakeHybridModel(), config, cp_size=2) == layout
    # A GPT language model reads zigzag shards, and without CP there is no layout to follow.
    assert _get_language_model_cp_layout(object(), config, cp_size=2) == "zigzag"
    assert _get_language_model_cp_layout(_FakeHybridModel(), config, cp_size=1) == "zigzag"


def test_language_model_cp_layout_rejects_mixed_hybrid_layouts(monkeypatch):
    monkeypatch.setattr(f"{_MODEL_MODULE}.HybridModel", _FakeHybridModel)
    config = SimpleNamespace(linear_cp_layout="contiguous", attention_cp_layout="zigzag")

    with pytest.raises(ValueError, match="attention_cp_layout equal to linear_cp_layout"):
        _get_language_model_cp_layout(_FakeHybridModel(), config, cp_size=2)


def test_is_packed_input_pre_sharded_contiguous_accepts_any_segment_lengths():
    packed_seq_params = _make_packed_seq_params([0, 5, 16])
    local_input_ids = torch.zeros((1, 8), dtype=torch.long)

    assert _is_packed_input_pre_sharded(
        local_input_ids, packed_seq_params, cp_size=2, cp_layout="contiguous"
    )
    with pytest.raises(ValueError, match="divisible by 2 \\* cp_size"):
        _is_packed_input_pre_sharded(local_input_ids, packed_seq_params, cp_size=2)


@pytest.mark.parametrize(("cp_rank", "expected_indices"), [(0, [0, 1, 2]), (1, [3, 4])])
def test_get_cp_local_vision_embed_indices_contiguous(cp_rank, expected_indices, monkeypatch):
    packed_seq_params = _make_packed_seq_params([0, 5, 16])
    local_vision_masks = (
        torch.tensor([[1, 1, 0, 0, 0, 1, 0, 0]], dtype=torch.bool),
        torch.tensor([[0, 0, 1, 0, 0, 0, 0, 1]], dtype=torch.bool),
    )
    cp_group = SimpleNamespace(size=lambda: 2, rank=lambda: cp_rank)

    def fake_all_gather(outputs, local_count, group):
        assert group is cp_group
        assert local_count.tolist() == [int(local_vision_masks[cp_rank].sum())]
        for output, mask in zip(outputs, local_vision_masks):
            output.fill_(int(mask.sum()))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)

    indices = _get_cp_local_vision_embed_indices(
        local_vision_masks[cp_rank],
        packed_seq_params,
        vision_embed_count=5,
        cp_group=cp_group,
        embed_device=torch.device("cpu"),
        cp_layout="contiguous",
    )

    assert indices.tolist() == expected_indices


def _make_contiguous_cp_hybrid_model(monkeypatch, cp_group, vision_model=None):
    """A model whose Hybrid language model takes contiguous CP shards and records its inputs."""
    monkeypatch.setattr(
        f"{_MODEL_MODULE}.torch.cuda.nvtx.range_push", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        f"{_MODEL_MODULE}.torch.cuda.nvtx.range_pop", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        f"{_MODEL_MODULE}.get_packed_seq_cp_partition_indices",
        lambda *_args, **_kwargs: pytest.fail(
            "a contiguous shard must not be indexed in the zigzag layout"
        ),
    )

    class DummyHybridLanguageModel:
        def __init__(self):
            self.rotary_pos_emb = SimpleNamespace(is_thd_format=False)
            self.last_kwargs = None

        def embedding(self, input_ids, position_ids=None):
            del position_ids
            return torch.zeros((input_ids.size(1), input_ids.size(0), 2))

        def __call__(self, **kwargs):
            self.last_kwargs = kwargs
            return torch.ones(1)

    monkeypatch.setattr(f"{_MODEL_MODULE}.HybridModel", DummyHybridLanguageModel)
    model = SimpleNamespace(
        pre_process=True,
        square_merge_size=1,
        config=SimpleNamespace(
            vision_dp_when_cp=False,
            sequence_parallel=False,
            spatial_merge_size=1,
            linear_cp_layout="contiguous",
            attention_cp_layout="contiguous",
        ),
        pg_collection=SimpleNamespace(
            cp=cp_group, tp=SimpleNamespace(rank=lambda: 0, size=lambda: 1), pp=object()
        ),
        language_model=DummyHybridLanguageModel(),
        vision_model=vision_model,
        image_token_id=1,
        video_token_id=2,
        vision_start_token_id=3,
        use_dist_train=False,
    )
    # Two packed sequences of 3 and 5 physical tokens; the last token of the second is padding.
    return model, _make_packed_seq_params([0, 3, 7], [0, 3, 8])


def test_forward_selects_vision_embeds_and_padding_of_a_contiguous_cp_shard(monkeypatch):
    """A contiguous shard takes the vision rows after the earlier ranks' and its own padding."""
    local_vision_mask = torch.tensor([[True, False, True, False]])
    monkeypatch.setattr(
        f"{_MODEL_MODULE}.reorganize_inputs",
        lambda **_kwargs: (
            torch.ones((1, 2)),
            torch.tensor([[1, 1, 1]], dtype=torch.long),
            local_vision_mask,
        ),
    )
    cp_group = SimpleNamespace(size=lambda: 2, rank=lambda: 1)

    def fake_all_gather(outputs, _local_count, group):
        assert group is cp_group
        outputs[0].fill_(1)  # rank 0 holds the first vision token
        outputs[1].fill_(2)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)

    full_vision_embeds = torch.tensor([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    full_deepstack_embeds = full_vision_embeds + 100.0

    class DummyVisionModel:
        def __call__(self, **_kwargs):
            return full_vision_embeds, [full_deepstack_embeds]

    model, packed_seq_params = _make_contiguous_cp_hybrid_model(
        monkeypatch, cp_group, DummyVisionModel()
    )
    # Rank 1 holds tokens 4..7 of the packed row.
    input_ids = torch.tensor([[1, 11, 1, 12]], dtype=torch.long)
    position_ids = torch.arange(4, 8).reshape(1, 1, 4).expand(3, -1, -1).clone()

    Qwen3VLModel.forward(
        model,
        input_ids=input_ids,
        position_ids=position_ids,
        packed_seq_params=packed_seq_params,
        pixel_values=torch.ones(1),
        image_grid_thw=torch.tensor([[1, 1, 1]], dtype=torch.long),
    )

    language_model_kwargs = model.language_model.last_kwargs
    assert language_model_kwargs["input_ids"] is input_ids
    assert language_model_kwargs["position_ids"] is position_ids
    decoder_input = language_model_kwargs["decoder_input"].transpose(0, 1)
    torch.testing.assert_close(decoder_input[local_vision_mask], full_vision_embeds[[1, 2]])
    torch.testing.assert_close(
        language_model_kwargs["deepstack_visual_embeds"][0], full_deepstack_embeds[[1, 2]]
    )
    assert language_model_kwargs["padding_mask"].tolist() == [[False, False, False, True]]


def test_forward_rejects_a_full_row_for_a_contiguous_cp_language_model(monkeypatch):
    """The model's own CP split is zigzag, so a contiguous language model needs a pre-sharded row."""
    cp_group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    model, packed_seq_params = _make_contiguous_cp_hybrid_model(monkeypatch, cp_group)
    input_ids = torch.ones((1, 8), dtype=torch.long)

    with pytest.raises(ValueError, match="contiguous shard"):
        Qwen3VLModel.forward(
            model,
            input_ids=input_ids,
            position_ids=torch.arange(8).reshape(1, 1, 8).expand(3, -1, -1).clone(),
            packed_seq_params=packed_seq_params,
        )
