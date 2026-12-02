# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.minicpmo.modeling_minicpmo.model import MiniCPMOModel


class _RecordingDecoder(torch.nn.Module):
    """Stand-in for the GPT decoder that records the call instead of running attention."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace()
        self.pre_process = True
        self.post_process = True
        self.share_embeddings_and_output_weights = False
        self.embedding = torch.nn.Module()
        self.embedding.word_embeddings = torch.nn.Embedding(16, 4)
        self.embedding.embedding_dropout = torch.nn.Identity()
        self.calls = []

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        return kwargs["decoder_input"]


class _NoMedia(torch.nn.Module):
    def forward(self, media, embeddings):
        return embeddings


def _model():
    return MiniCPMOModel(_RecordingDecoder(), _NoMedia())


def _causal(batch, sequence):
    mask = torch.ones(sequence, sequence, dtype=torch.bool).triu(1)
    return mask.expand(batch, 1, sequence, sequence)


INPUT_IDS = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
POSITIONS = torch.arange(4).expand(2, 4)


@pytest.mark.parametrize("mask_batch", [None, 1, 2])
def test_no_mask_or_the_causal_mask_reaches_the_decoder(mask_batch):
    model = _model()
    mask = None if mask_batch is None else _causal(mask_batch, 4)
    model(INPUT_IDS, POSITIONS, mask)
    (call,) = model.language_model.calls
    assert call["attention_mask"] is mask
    assert call["input_ids"] is None
    assert call["decoder_input"].shape == (4, 2, 4)


def _padding_mask():
    # Causal plus a left-padded first sample whose first key is padding.
    mask = _causal(2, 4).clone()
    mask[0, :, :, 0] = True
    return mask


def _document_mask():
    # Causal within two documents of two tokens each.
    mask = _causal(1, 4).clone()
    mask[..., 2:, :2] = True
    return mask


@pytest.mark.parametrize("mask_factory", [_padding_mask, _document_mask])
def test_masks_the_causal_decoder_cannot_apply_are_rejected(mask_factory):
    model = _model()
    with pytest.raises(ValueError, match="causal attention only"):
        model(INPUT_IDS, POSITIONS, mask_factory())
    assert model.language_model.calls == []


@pytest.mark.parametrize(
    "mask",
    [
        torch.ones(2, 4, dtype=torch.bool),
        _causal(2, 4).float(),
        _causal(2, 4)[:, :, :3, :3],
        _causal(2, 4).expand(2, 2, 4, 4),
        _causal(3, 4),
    ],
    ids=["hf_padding", "float", "short", "heads", "batch"],
)
def test_malformed_masks_are_rejected(mask):
    model = _model()
    with pytest.raises(ValueError, match="attention mask"):
        model(INPUT_IDS, POSITIONS, mask)
    assert model.language_model.calls == []
