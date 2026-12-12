# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Native GPT target maps follow the shared LLM step's configurable CP views."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.context_parallel import get_batches_on_this_cp_rank
from megatron.training.distillation.v3_replay import layout_options, token_map


def _options(*, native=True, linear="zigzag", attention="zigzag", inter_document=False):
    return SimpleNamespace(
        native=native,
        transformer_config=SimpleNamespace(linear_cp_layout=linear, attention_cp_layout=attention),
        dataloader_inter_document_masking=inter_document,
        sft=False,
        tensor_model_parallel_size=2,
        sequence_parallel=True,
    )


@pytest.mark.parametrize("native,hybrid", [(True, False), (True, True), (False, True)])
@pytest.mark.parametrize(
    "linear,attention,inter_document,padded",
    [
        ("contiguous", "zigzag", False, False),
        ("zigzag", "contiguous", False, True),
        ("zigzag", "zigzag", True, True),
        ("zigzag", "zigzag", False, False),
    ],
)
def test_configurable_maps_choose_the_same_layout_policy_as_shared_batching(
    native, hybrid, linear, attention, inter_document, padded
):
    options = layout_options(
        _options(native=native, linear=linear, attention=attention, inter_document=inter_document),
        hybrid=hybrid,
    )
    assert options == {
        "layout": linear,
        "per_sequence": inter_document,
        "hybrid_padded_zigzag": padded,
        "tp_alignment": 2,
    }


def test_legacy_gpt_keeps_its_fixed_zigzag_map():
    options = layout_options(
        _options(native=False, linear="contiguous", attention="zigzag", inter_document=True)
    )
    assert options["layout"] == "zigzag"
    assert options["hybrid_padded_zigzag"] is False


class _FakeProcessGroup:
    def __init__(self, ranks: list[int], rank: int):
        self._ranks = list(ranks)
        self._rank = rank

    def size(self) -> int:
        return len(self._ranks)

    def rank(self) -> int:
        return self._rank


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("linear", ["contiguous", "zigzag"])
@pytest.mark.parametrize("inter_document", [False, True])
def test_native_packed_target_maps_match_core_batch_views(
    monkeypatch, rank, linear, inter_document
):
    # The middle segment needs padding in zigzag. Compare actual Core input
    # partitioning to the canonical indices used to gather teacher and student targets.
    cp_group = _FakeProcessGroup([0, 2], rank)
    tp_group = _FakeProcessGroup([0, 1] if rank == 0 else [2, 3], 0)
    tp_cp_group = _FakeProcessGroup([0, 1, 2, 3], rank * 2)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda g: list(g._ranks))
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda group=None: group.size() if group else 4
    )
    monkeypatch.setattr(
        torch.distributed, "get_rank", lambda group=None: group.rank() if group else rank * 2
    )
    attention = "contiguous" if linear == "zigzag" else "zigzag"
    args = _options(linear=linear, attention=attention, inter_document=inter_document)
    boundaries = torch.tensor([[0, 3, 12]], dtype=torch.int32)
    tokens = torch.arange(1, 13, dtype=torch.int64).unsqueeze(0)
    cp_batch = get_batches_on_this_cp_rank(
        {
            "tokens": tokens,
            "cu_seqlens": boundaries,
            "cu_seqlens_padded": boundaries.clone(),
            "max_seqlen": torch.tensor([9], dtype=torch.int32),
        },
        boundary_layout=linear,
        additional_layouts=[attention],
        dynamic_cp=False,
        cp_group=cp_group,
        use_per_sequence_balancing=inter_document,
        sequence_parallel=True,
        tp_group=tp_group,
        tp_cp_group=tp_cp_group,
        tokens_per_sample=12,
    )
    mapping = token_map(
        {"sample_offsets": torch.tensor([0, 12]), "cu_seqlens": [boundaries[0]]},
        rank,
        2,
        **layout_options(args),
    )
    expected_tokens = mapping + 1  # -1 in the map denotes Core's zero-filled padding.
    torch.testing.assert_close(cp_batch.get_batch()["tokens"].T, expected_tokens)
    assert cp_batch.get_packed_seq_params().cu_seqlens_q_padded is not None
