# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import itertools

import pytest
import torch

from megatron.core.datasets.gpt_dataset import _get_ltor_masks_and_position_ids

_EOD = 0


@pytest.mark.parametrize("flags", itertools.product([False, True], repeat=4))
@pytest.mark.parametrize(
    "tokens",
    [[5], [_EOD], [5, 6, 7, 8], [_EOD, _EOD, 5], [5, _EOD, 6, 7, _EOD, 8, 9], [5, 6, _EOD]],
)
def test_ltor_masks_and_position_ids(tokens, flags):
    reset_position_ids, reset_attention_mask, eod_mask_loss, create_attention_mask = flags

    # The expected values, built one position at a time
    document_starts = []
    start = 0
    for i, token in enumerate(tokens):
        document_starts.append(start)
        if token == _EOD:
            start = i + 1
    expected_position_ids = [
        i - document_starts[i] if reset_position_ids else i for i in range(len(tokens))
    ]
    expected_loss_mask = [0.0 if eod_mask_loss and token == _EOD else 1.0 for token in tokens]
    expected_attention_mask = [
        [j > i or (reset_attention_mask and j < document_starts[i]) for j in range(len(tokens))]
        for i in range(len(tokens))
    ]

    attention_mask, loss_mask, position_ids = _get_ltor_masks_and_position_ids(
        torch.tensor(tokens), _EOD, *flags
    )

    assert position_ids.dtype == torch.long
    assert position_ids.tolist() == expected_position_ids
    assert loss_mask.tolist() == expected_loss_mask
    if create_attention_mask:
        assert attention_mask.dtype == torch.bool
        assert attention_mask.tolist() == [expected_attention_mask]
    else:
        assert attention_mask is None
