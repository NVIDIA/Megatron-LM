# Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for ``get_ltor_masks_and_position_ids`` with distinct EOD and PAD tokens."""

import torch

from megatron.training.utils.common_utils import get_ltor_masks_and_position_ids


def test_distinct_eod_and_pad_unequal_counts():
    eod, pad = 0, 99
    # Row 0: two packed documents, no padding.
    # Row 1: one document followed by two padding tokens.
    data = torch.tensor([[10, 11, eod, 12, 13, eod], [20, 21, 22, eod, pad, pad]], dtype=torch.long)

    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        data,
        eod_token=eod,
        pad_token=pad,
        reset_position_ids=True,
        reset_attention_mask=True,
        eod_mask_loss=True,
        pad_mask_loss=True,
        create_attention_mask=True,
    )

    expected_position_ids = torch.tensor([[0, 1, 2, 0, 1, 2], [0, 1, 2, 3, 0, 1]], dtype=torch.long)
    assert torch.equal(position_ids, expected_position_ids)

    # Row 0: tokens after first EOD (indices 3..5) cannot attend to indices 0..2.
    assert torch.equal(
        attention_mask[0, 0],
        torch.tensor(
            [
                [False, True, True, True, True, True],
                [False, False, True, True, True, True],
                [False, False, False, True, True, True],
                [True, True, True, False, True, True],
                [True, True, True, False, False, True],
                [True, True, True, False, False, False],
            ]
        ),
    )
    # Row 1: positions after EOD at index 3 cannot attend to indices 0..3.
    assert torch.equal(
        attention_mask[1, 0],
        torch.tensor(
            [
                [False, True, True, True, True, True],
                [False, False, True, True, True, True],
                [False, False, False, True, True, True],
                [False, False, False, False, True, True],
                [True, True, True, True, False, True],
                [True, True, True, True, False, False],
            ]
        ),
    )

    expected_loss_mask = torch.tensor(
        [[1.0, 1.0, 0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]]
    )
    assert torch.equal(loss_mask, expected_loss_mask)


def test_single_eod_and_no_pad_does_not_broadcast_away_boundary():
    """One EOD and zero PADs previously broadcast (1,) & (0,) to empty, dropping the boundary."""
    eod, pad = 0, 99
    data = torch.tensor([[10, 11, eod, 12, 13]], dtype=torch.long)

    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        data,
        eod_token=eod,
        pad_token=pad,
        reset_position_ids=True,
        reset_attention_mask=True,
        eod_mask_loss=False,
        pad_mask_loss=True,
        create_attention_mask=True,
    )

    assert torch.equal(position_ids, torch.tensor([[0, 1, 2, 0, 1]], dtype=torch.long))
    assert torch.equal(attention_mask[0, 0, 3:5, :3], torch.ones((2, 3), dtype=torch.bool))
    assert torch.equal(loss_mask, torch.ones((1, 5), dtype=torch.float))


def test_distinct_eod_and_pad_equal_counts_does_not_bitwise_and():
    """Equal EOD and PAD counts previously triggered element-wise bitwise AND on positions."""
    eod, pad = 0, 99
    # Case 1: 1 EOD at index 3 and 1 PAD at index 4 (3 & 4 == 0 under the old bug).
    data_one = torch.tensor([[10, 11, 12, eod, pad]], dtype=torch.long)
    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        data_one,
        eod_token=eod,
        pad_token=pad,
        reset_position_ids=True,
        reset_attention_mask=True,
        eod_mask_loss=False,
        pad_mask_loss=True,
        create_attention_mask=True,
    )
    assert torch.equal(position_ids, torch.tensor([[0, 1, 2, 3, 0]], dtype=torch.long))
    assert torch.equal(attention_mask[0, 0, 4], torch.tensor([True, True, True, True, False]))
    assert torch.equal(loss_mask, torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]]))

    # Case 2: 2 EODs at indices 2, 5 and 2 PADs at indices 0, 3 (2 & 0 == 0, 5 & 3 == 1).
    data_two = torch.tensor([[pad, 10, eod, pad, 11, eod]], dtype=torch.long)
    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        data_two,
        eod_token=eod,
        pad_token=pad,
        reset_position_ids=True,
        reset_attention_mask=True,
        eod_mask_loss=False,
        pad_mask_loss=True,
        create_attention_mask=True,
    )
    assert torch.equal(position_ids, torch.tensor([[0, 1, 2, 0, 1, 2]], dtype=torch.long))
    assert torch.equal(attention_mask[0, 0, 1:3, :1], torch.zeros((2, 1), dtype=torch.bool))
    assert torch.equal(attention_mask[0, 0, 3:6, :3], torch.ones((3, 3), dtype=torch.bool))
    assert torch.equal(loss_mask, torch.tensor([[0.0, 1.0, 1.0, 0.0, 1.0, 1.0]]))


def test_reset_attention_mask_only_with_distinct_eod_and_pad():
    eod, pad = 0, 99
    data = torch.tensor([[10, 11, eod, 12, pad]], dtype=torch.long)

    attention_mask, _, position_ids = get_ltor_masks_and_position_ids(
        data,
        eod_token=eod,
        pad_token=pad,
        reset_position_ids=False,
        reset_attention_mask=True,
        eod_mask_loss=False,
        pad_mask_loss=False,
        create_attention_mask=True,
    )

    assert torch.equal(position_ids, torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long))
    assert torch.equal(attention_mask[0, 0, 3:5, :3], torch.ones((2, 3), dtype=torch.bool))


def test_reset_position_ids_only_ignores_pad_token_boundaries():
    eod, pad = 0, 99
    # Pad token appearing mid-sequence must not reset positions when only EOD ends a document.
    data = torch.tensor([[10, pad, 11, eod, 12, 13]], dtype=torch.long)

    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        data,
        eod_token=eod,
        pad_token=pad,
        reset_position_ids=True,
        reset_attention_mask=False,
        eod_mask_loss=False,
        pad_mask_loss=False,
        create_attention_mask=False,
    )

    assert attention_mask is None
    assert torch.equal(position_ids, torch.tensor([[0, 1, 2, 3, 0, 1]], dtype=torch.long))
    assert torch.equal(loss_mask, torch.ones_like(data, dtype=torch.float))


def test_shared_eod_and_pad_token_preserves_behavior():
    eod = 0
    data = torch.tensor([[10, 11, eod, 12, 13, eod]], dtype=torch.long)

    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        data,
        eod_token=eod,
        pad_token=eod,
        reset_position_ids=True,
        reset_attention_mask=True,
        eod_mask_loss=True,
        pad_mask_loss=True,
        create_attention_mask=True,
    )

    assert torch.equal(position_ids, torch.tensor([[0, 1, 2, 0, 1, 2]], dtype=torch.long))
    assert torch.equal(loss_mask, torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0, 0.0]]))
    assert torch.equal(attention_mask[0, 0, 3:, :3], torch.ones((3, 3), dtype=torch.bool))
    assert torch.equal(
        ~attention_mask[0, 0, :3, :3], torch.tril(torch.ones((3, 3), dtype=torch.bool))
    )
