# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace

import torch

from megatron.bridge.models.gemma.modeling_gemma4.model import Gemma4TEDotProductAttention
from megatron.core.transformer.enums import AttnMaskType


def test_gemma4_sliding_mask_matches_cp_key_dimension(monkeypatch):
    """Under CP > 1, sliding-window mask must use full key length matching the CP-sliced mask."""
    import megatron.core.utils as mcore_utils

    captured = {}

    def _fake_te_forward(self, query, key, value, attention_mask, attn_mask_type, **kwargs):
        captured["mask"] = attention_mask
        captured["mask_type"] = attn_mask_type
        return query

    monkeypatch.setattr(Gemma4TEDotProductAttention.__mro__[1], "forward", _fake_te_forward, raising=False)
    monkeypatch.setattr(mcore_utils, "get_pg_rank", lambda group=None: 0)

    attn = Gemma4TEDotProductAttention.__new__(Gemma4TEDotProductAttention)
    attn.config = SimpleNamespace(context_parallel_size=2)
    attn.pg_collection = SimpleNamespace(cp="cp_group")
    attn._image_bidirectional_attention = True
    attn._left_window = 4

    # Total seq len = 12, CP = 2 -> local query/key len = 6, mask = [1, 1, 6, 12]
    query = torch.zeros(6, 1, 2, 4)
    key = torch.zeros(6, 1, 2, 4)
    value = torch.zeros(6, 1, 2, 4)
    cp_mask = torch.zeros(1, 1, 6, 12, dtype=torch.bool)

    attn.forward(query, key, value, cp_mask, AttnMaskType.arbitrary)

    assert captured["mask"].shape == (1, 1, 6, 12)
    assert captured["mask_type"] == AttnMaskType.arbitrary
    # On CP rank 0, query index 5 is global position 11 (second chunk [9..11]);
    # with left_window=4, keys <= 11 - 4 = 7 must be masked out.
    assert bool(captured["mask"][0, 0, 5, 7]) is True
    assert bool(captured["mask"][0, 0, 5, 8]) is False
