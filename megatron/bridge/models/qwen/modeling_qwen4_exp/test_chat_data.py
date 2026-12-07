# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch

from .data import _assistant_mask, pack_documents


class Tokenizer:
    def convert_tokens_to_ids(self, token):
        return {"<|im_start|>": 1, "<|im_end|>": 2}[token]

    def encode(self, text, add_special_tokens):
        assert text == "assistant\n" and not add_special_tokens
        return [30, 10]


def test_chat_turns_train_only_assistant_content_and_terminator():
    tokens = torch.tensor([1, 20, 10, 41, 2, 1, 30, 10, 42, 43, 2, 10])
    mask = _assistant_mask(tokens, Tokenizer(), 1)
    assert mask.nonzero().flatten().tolist() == [8, 9, 10]
    with pytest.raises(ValueError, match="turns do not match"):
        _assistant_mask(tokens, Tokenizer(), 2)


def test_document_padding_preserves_media_and_excludes_cross_document_targets():
    first = (
        torch.tensor([5, 6, 7]),
        torch.tensor([False, True, True]),
        {"pixel_values": torch.tensor([[1.0], [2.0]])},
    )
    second = (
        torch.tensor([16, 17, 18, 19, 20]),
        torch.tensor([False, False, True, False, True]),
        {"pixel_values": torch.tensor([[3.0]])},
    )
    pack = pack_documents([first, second], capacity=16, cp_size=2, pad_id=99)
    assert pack["cu_seqlens_q"].tolist() == [0, 3, 8]
    assert pack["cu_seqlens_q_padded"].tolist() == [0, 4, 16]
    assert pack["input_ids"].tolist() == [[5, 6, 7, 99, 16, 17, 18, 19, 20] + [99] * 7]
    mask = pack["loss_mask"].bool()
    assert mask[0].nonzero().flatten().tolist() == [0, 1, 5, 7]
    assert pack["labels"][mask].tolist() == [6, 7, 18, 20]
    assert pack["visual_inputs"]["pixel_values"].flatten().tolist() == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="does not fit"):
        pack_documents([first, second], capacity=8, cp_size=2, pad_id=99)


def test_release_import_audits_all_expert_owners_and_rejects_extra_tensor(monkeypatch):
    from types import SimpleNamespace

    from .prepare import _verify_source

    keys = {
        "model.visual.patch.weight",
        "model.language_model.experts.0.weight",
        "model.language_model.experts.1.weight",
        "mtp.layers.0.weight",
    }
    bridge = SimpleNamespace(
        get_conversion_tasks=lambda models: [
            SimpleNamespace(
                required_hf_param_names=(
                    "model.visual.patch.weight",
                    "model.language_model.experts.0.weight",
                )
            )
        ],
        hf_pretrained=SimpleNamespace(
            state=SimpleNamespace(source=SimpleNamespace(get_all_keys=lambda: keys))
        ),
    )

    def gather(owners, local, group):
        owners[:] = [local, {"model.language_model.experts.1.weight"}]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    group = SimpleNamespace(size=lambda: 2)
    model = [object()]
    assert _verify_source(bridge, group, model) is model
    keys.add("model.language_model.ple.weight")
    with pytest.raises(ValueError, match=r"Unmapped.*ple\.weight"):
        _verify_source(bridge, group, model)
