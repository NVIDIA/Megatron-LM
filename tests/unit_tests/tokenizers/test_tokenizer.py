# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from packaging import version

from megatron.core.tokenizers import MegatronTokenizer
from megatron.core.tokenizers.text import MegatronTokenizerText
from megatron.core.tokenizers.text.libraries.bytelevel_tokenizer import ByteLevelTokenizer
from megatron.core.tokenizers.text.libraries.sft_tokenizer import IGNORE_INDEX
from megatron.core.tokenizers.utils import check_if_safe_class
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer

try:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from megatron.core.tokenizers.text.libraries.huggingface_tokenizer import (
        HAVE_TRANSFORMERS,
        HuggingFaceTokenizer,
    )
except Exception:
    HAVE_TRANSFORMERS = False
    HuggingFaceTokenizer = None

from megatron.training.config.training_config import TokenizerConfig


class CustomTokenizerClass(MegatronTokenizerText):
    pass


def get_conversation():
    return [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {
            "role": "user",
            "content": "Hi, can you help me understand how transformers work in machine learning?",
        },
        {
            "role": "assistant",
            "content": "Sure! Transformers are a type of deep learning model introduced in the paper \"Attention Is All You Need\". They rely heavily on self-attention mechanisms to process sequences of data in parallel, unlike RNNs which process data sequentially.",
        },
        {"role": "user", "content": "What is self-attention?"},
        {
            "role": "assistant",
            "content": "Self-attention is a mechanism that allows the model to weigh the importance of different words in a sentence when encoding each word. It helps the model capture relationships between words regardless of their distance in the sequence.",
        },
        {"role": "user", "content": "Thanks, that's really helpful!"},
        {"role": "assistant", "content": "You're welcome! Let me know if you have more questions."},
    ]


def get_chat_template():
    return """{% for message in messages %}
                    {% if message['role'] == 'system' %}
                <|system|>
                {{ message['content'].strip() }}
                    {% elif message['role'] == 'user' %}
                <|user|>
                {{ message['content'].strip() }}
                    {% elif message['role'] == 'assistant' %}
                <|assistant|>
                {{ message['content'].strip() }}
                    {% endif %}
                {% endfor %}
                {% if add_generation_prompt %}
                <|assistant|>
                {% endif %}"""


def test_sp_tokenizer():
    # Load SP tokenizer
    tokenizer = MegatronTokenizer.from_pretrained(
        "/opt/data/tokenizers/sentencepiece/tokenizer.model"
    )

    # Load SP tokenizer with custom metadata
    metadata = {"library": "sentencepiece"}

    chat_template = get_chat_template()
    tokenizer = MegatronTokenizer.from_pretrained(
        tokenizer_path="/opt/data/tokenizers/sentencepiece/tokenizer.model",
        metadata_path=metadata,
        chat_template=chat_template,
    )

    # Test chat template
    tokenizer.apply_chat_template(conversation=get_conversation(), chat_template=chat_template)

    # Test tokenization
    ids = tokenizer.tokenize("hi how are you?")
    assert ids == [
        7251,
        920,
        526,
        366,
        29973,
    ], f"[7251, 920, 526, 366, 29973] are expeted ids but got {ids}."

    # Test detokenization
    text = tokenizer.detokenize([306, 29915, 29885, 2691, 3969, 29889])
    assert text == "I'm fine thanks.", f"'I'm fine thanks.' is expeted output but got {text}."

    assert tokenizer.vocab_size == 32000
    assert tokenizer.eos_id == 2
    assert tokenizer.eod == 2
    assert tokenizer.pad == -1
    assert tokenizer.bos == 1


def test_hf_tokenizer():
    # Load HF tokenizer with custom metadata
    metadata = {"library": "huggingface"}
    chat_template = "test chat template"

    tokenizer = MegatronTokenizer.from_pretrained(
        "/opt/data/tokenizers/huggingface", metadata_path=metadata
    )

    # Load HF tokenizer with adding special tokens
    special_tokens = {"bos_token": "<TEST_BOS>", "eos_token": "<TEST_EOS>"}

    tokenizer = MegatronTokenizer.from_pretrained(
        "/opt/data/tokenizers/huggingface",
        metadata_path=metadata,
        chat_template=chat_template,
        include_special_tokens=False,
        **special_tokens,
    )

    assert tokenizer.chat_template == chat_template
    assert tokenizer.tokenize("<TEST_BOS><TEST_EOS>") == [128257, 128256]
    assert tokenizer.detokenize([3, 4, 5]) == "$%&"
    assert tokenizer.vocab_size == 128258


@pytest.fixture
def gigatoken_hf_pair(tmp_path: Path) -> tuple[HuggingFaceTokenizer, HuggingFaceTokenizer]:
    pytest.importorskip("gigatoken")
    from tokenizers import (  # type: ignore[import-untyped]
        Tokenizer,
        decoders,
        models,
        pre_tokenizers,
        processors,
        trainers,
    )
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ["Invoice 1234567 café 中文 ١٢٣٤٥٦٧ hello assistant user tool"] * 4,
        trainers.BpeTrainer(
            vocab_size=320,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<pad>", "<eos>", "<extra>"],
            show_progress=False,
        ),
    )
    backend.post_processor = processors.TemplateProcessing(
        single="<extra> $A <eos>",
        special_tokens=[(t, backend.token_to_id(t)) for t in ("<extra>", "<eos>")],
    )
    hf = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        model_input_names=["input_ids", "attention_mask"],
    )
    hf.add_special_tokens({"additional_special_tokens": ["<extra>"]})
    hf.add_tokens(["<ordinary>"])
    hf.chat_template = (
        "{% for m in messages %}{{ m.role }}:{{ m.content }}<eos>{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"
    )
    hf.save_pretrained(tmp_path)
    baseline = HuggingFaceTokenizer(str(tmp_path), include_special_tokens=False)
    native = HuggingFaceTokenizer(str(tmp_path), include_special_tokens=False, use_gigatoken=True)
    return baseline, native


def test_gigatoken_user_text_and_special_filtering(
    gigatoken_hf_pair: tuple[HuggingFaceTokenizer, HuggingFaceTokenizer],
) -> None:
    hf, native = gigatoken_hf_pair
    texts = ["Invoice 1234567", "x<eos>12345<extra>y", "<ordinary> café 中文 ١٢٣٤٥٦٧"]
    with patch.object(
        native.tokenizer._split_special_tokenizer.tokenizer,
        "encode",
        wraps=native.tokenizer._split_special_tokenizer.tokenizer.encode,
    ) as encode:
        for include_special_tokens in (False, True):
            hf.include_special_tokens = native.include_special_tokens = include_special_tokens
            for text in texts:
                assert native.text_to_ids(text) == hf.text_to_ids(text)
                assert (
                    native.tokenizer(
                        text,
                        add_special_tokens=native.include_special_tokens,
                        split_special_tokens=True,
                    ).input_ids
                    == hf.tokenizer(
                        text,
                        add_special_tokens=hf.include_special_tokens,
                        split_special_tokens=True,
                    ).input_ids
                )
                for remove in (False, True):
                    ids = hf.text_to_ids(text)
                    assert native.ids_to_text(ids, remove) == hf.ids_to_text(ids, remove)
        assert encode.call_count > 0


@pytest.mark.parametrize(
    "character",
    ["\u0295", "\ua7cf", "\u1acf", "\U00011de0", "\U00016ff4", "\U0002b73a", "\U00033479"],
)
def test_gigatoken_unicode_fallback(
    gigatoken_hf_pair: tuple[HuggingFaceTokenizer, HuggingFaceTokenizer], character: str
) -> None:
    hf, native = gigatoken_hf_pair
    with (
        patch.object(native.tokenizer, "_gigatoken") as encode,
        patch.object(native.tokenizer, "_split_special_tokenizer") as split_encode,
    ):
        for include in (False, True):
            hf.include_special_tokens = native.include_special_tokens = include
            for offset in (0, 15, 16, 31, 32, 63, 64):
                text = "x" * offset + f"aa{character}bb 12345{character}6789 <extra><ordinary>"
                assert native.text_to_ids(text) == hf.text_to_ids(text)
                assert (
                    native.tokenizer(
                        text,
                        add_special_tokens=native.include_special_tokens,
                        split_special_tokens=True,
                    ).input_ids
                    == hf.tokenizer(
                        text,
                        add_special_tokens=hf.include_special_tokens,
                        split_special_tokens=True,
                    ).input_ids
                )
        encode.assert_not_called()
        split_encode.assert_not_called()


@pytest.mark.parametrize("split_special_tokens", [False, True])
def test_gigatoken_unicode_batch_fallback(
    gigatoken_hf_pair: tuple[HuggingFaceTokenizer, HuggingFaceTokenizer], split_special_tokens: bool
) -> None:
    hf, native = gigatoken_hf_pair
    batch = ["Invoice 1234567 café 中文", "12345\U00011de06789 <extra><ordinary>"]
    name = "_split_special_tokenizer" if split_special_tokens else "_gigatoken"
    with patch.object(native.tokenizer, name) as encode:
        for values in (batch, tuple(batch)):
            kwargs = dict(add_special_tokens=False, split_special_tokens=split_special_tokens)
            assert native.tokenizer(values, **kwargs) == hf.tokenizer(values, **kwargs)
        encode.assert_not_called()


def test_gigatoken_unicode_chat_fallback(
    gigatoken_hf_pair: tuple[HuggingFaceTokenizer, HuggingFaceTokenizer],
) -> None:
    hf, native = gigatoken_hf_pair
    conversation = [{"role": "user", "content": "Invoice 1234567"}]
    # The rendered template can introduce an affected character absent from messages.
    template = "\U00011de0" + hf.tokenizer.chat_template
    with patch.object(native.tokenizer, "_gigatoken") as encode:
        assert native.apply_chat_template(
            conversation, chat_template=template, return_dict=False
        ) == hf.apply_chat_template(conversation, chat_template=template, return_dict=False)
        encode.assert_not_called()


@pytest.mark.parametrize("text", ["Invoice 1234567", "café e\u0301 中文 ١٢٣٤٥٦٧ １２３４５ 😀"])
def test_gigatoken_compatible_unicode_stays_native(
    gigatoken_hf_pair: tuple[HuggingFaceTokenizer, HuggingFaceTokenizer], text: str
) -> None:
    hf, native = gigatoken_hf_pair
    for split in (False, True):
        name = "_split_special_tokenizer" if split else "_gigatoken"
        with patch.object(native.tokenizer, name, wraps=getattr(native.tokenizer, name)) as encode:
            assert native.tokenizer(text, split_special_tokens=split) == hf.tokenizer(
                text, split_special_tokens=split
            )
            encode.assert_called_once()


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("return_dict", [False, True, None])
@pytest.mark.parametrize("tensor_type", [None, "np", "pt"])
def test_gigatoken_chat_template_parity(
    gigatoken_hf_pair: tuple[HuggingFaceTokenizer, HuggingFaceTokenizer],
    batched: bool,
    return_dict: bool | None,
    tensor_type: str | None,
) -> None:
    hf, native = gigatoken_hf_pair
    conversation: list[Any] = [{"role": "user", "content": "Invoice 1234567 <extra> café"}]
    if batched:
        conversation = [conversation, [{"role": "user", "content": "中文 ١٢٣٤٥٦٧"}]]
    kwargs = {"tokenize": True, "add_generation_prompt": True, "return_tensors": tensor_type}
    if tensor_type:
        kwargs["padding"] = True
    if return_dict is not None:
        kwargs["return_dict"] = return_dict
    with patch.object(
        native.tokenizer.tokenizer, "encode", wraps=native.tokenizer.tokenizer.encode
    ) as encode:
        expected = hf.apply_chat_template(conversation, chat_template=None, **kwargs)
        actual = native.apply_chat_template(conversation, chat_template=None, **kwargs)
        if not batched and tensor_type is None:
            assert encode.call_count > 0
    if hasattr(expected, "keys"):
        assert type(actual) is type(expected)
        assert actual.keys() == expected.keys()
        if tensor_type == "pt":
            assert actual.to("cpu") is actual
        for key in expected:
            if tensor_type:
                assert actual[key].dtype == expected[key].dtype
                assert np.array_equal(actual[key], expected[key])
            else:
                assert actual[key] == expected[key]
    elif tensor_type:
        assert actual.dtype == expected.dtype
        assert np.array_equal(actual, expected)
    else:
        assert actual == expected


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("truncation", [False, True])
def test_gigatoken_chat_padding_and_truncation(
    gigatoken_hf_pair: tuple[HuggingFaceTokenizer, HuggingFaceTokenizer],
    side: str,
    truncation: bool,
) -> None:
    hf, native = gigatoken_hf_pair
    for tokenizer in (hf.tokenizer, native.tokenizer):
        tokenizer.padding_side = tokenizer.truncation_side = side
    messages = [[{"role": "user", "content": text}] for text in ("hello", "Invoice 1234567 café")]
    kwargs = dict(return_dict=True, padding="max_length", truncation=truncation, max_length=32)
    assert native.apply_chat_template(
        messages, chat_template=None, **kwargs
    ) == hf.apply_chat_template(messages, chat_template=None, **kwargs)


@pytest.mark.parametrize("sanitize", [False, True], ids=["native", "hf_sanitization"])
def test_gigatoken_chat_control_tokens(
    gigatoken_hf_pair: tuple[HuggingFaceTokenizer, HuggingFaceTokenizer], sanitize: bool
) -> None:
    from inspect import signature

    hf, native = gigatoken_hf_pair
    if "sanitize_control_tokens" not in signature(hf.tokenizer.apply_chat_template).parameters:
        pytest.skip("Transformers does not support chat control-token sanitization")

    # The message contains <eos>, and the template adds its own <eos>.
    conversation = [{"role": "user", "content": "hello <eos> assistant"}]
    kwargs = dict(chat_template=None, return_dict=False, sanitize_control_tokens=sanitize)
    with patch.object(native.tokenizer, "_gigatoken", wraps=native.tokenizer._gigatoken) as encode:
        actual = native.apply_chat_template(conversation, **kwargs)
        assert actual == hf.apply_chat_template(conversation, **kwargs)
        assert actual.count(hf.tokenizer.eos_token_id) == (1 if sanitize else 2)
        if sanitize:
            encode.assert_not_called()
        else:
            encode.assert_called_once()


def test_gigatoken_chat_rendering_and_assistant_masks(
    gigatoken_hf_pair: tuple[HuggingFaceTokenizer, HuggingFaceTokenizer],
) -> None:
    hf, native = gigatoken_hf_pair
    conversation = [
        {"role": "user", "content": "Invoice 1234567"},
        {"role": "assistant", "content": "café 中文"},
    ]
    template = (
        "{% for m in messages %}{{ m.role }}:"
        "{% if m.role == \"assistant\" %}{% generation %}{{ m.content }}{% endgeneration %}"
        "{% else %}{{ m.content }}{% endif %}<eos>{% endfor %}"
    )
    cases: list[dict[str, Any]] = [
        {"tokenize": False},
        {"tokenize": True, "return_dict": False, "continue_final_message": True},
        {"tokenize": True, "return_dict": True, "return_assistant_tokens_mask": True},
        {
            "tokenize": True,
            "return_dict": True,
            "tokenizer_kwargs": {"return_offsets_mapping": True},
        },
    ]
    for kwargs in cases:
        assert native.apply_chat_template(
            conversation, chat_template=template, **kwargs
        ) == hf.apply_chat_template(conversation, chat_template=template, **kwargs)


def test_gigatoken_serving_worker_serialization(
    gigatoken_hf_pair: tuple[HuggingFaceTokenizer, HuggingFaceTokenizer],
) -> None:
    hf, native = gigatoken_hf_pair
    text = "Invoice 1234567 <extra> café"
    native.tokenizer(
        text, add_special_tokens=native.include_special_tokens, split_special_tokens=True
    ).input_ids  # Populate the ordinary-text cache before transfer.
    native.tokenizer.padding_side = "left"
    restored = pickle.loads(pickle.dumps(native))
    assert restored.tokenizer.padding_side == "left"
    assert restored.text_to_ids(text) == hf.text_to_ids(text)
    assert (
        restored.tokenizer(
            text, add_special_tokens=restored.include_special_tokens, split_special_tokens=True
        ).input_ids
        == hf.tokenizer(
            text, add_special_tokens=hf.include_special_tokens, split_special_tokens=True
        ).input_ids
    )
    messages = [{"role": "user", "content": text}]
    assert restored.apply_chat_template(
        messages, chat_template=None, return_dict=False
    ) == hf.apply_chat_template(messages, chat_template=None, return_dict=False)


def test_gigatoken_added_tokens_refresh_native_encoders(
    gigatoken_hf_pair: tuple[HuggingFaceTokenizer, HuggingFaceTokenizer], tmp_path: Path
) -> None:
    """Vocabulary mutations reach native encoding, HF fallback and serialization."""
    hf, native = gigatoken_hf_pair
    split = dict(add_special_tokens=False, split_special_tokens=True)
    mutations = [
        (["<new-ordinary>"], False, 1),
        (["<extra>", "<new-special>"], True, 1),
        (["<extra>", "<new-special>", "<ordinary>"], True, 0),
    ]
    text = "<new-ordinary> <new-special> <ordinary> <extra> Invoice 1234567 café"
    for step, (tokens, special, vocab_growth) in enumerate(mutations):
        for tokenizer in (hf, native):
            tokenizer.tokenizer.padding_side = "left"
        # Repopulate the cache before each mutation, including zero-ID reclassification.
        native.tokenizer(text, **split)
        added_counts = []
        for tokenizer in (hf, native):
            size_before = tokenizer.vocab_size
            if special:
                added = tokenizer.add_special_tokens({"additional_special_tokens": tokens})
            else:
                added = tokenizer.tokenizer.add_tokens(tokens)
            assert tokenizer.vocab_size == size_before + vocab_growth
            added_counts.append(added)
        assert added_counts[0] == added_counts[1]
        assert native.tokenizer.tokenizer.encode(text).tolist() == hf.text_to_ids(text)
        new_ordinary_id = hf.tokenizer.convert_tokens_to_ids("<new-ordinary>")
        ordinary_id = hf.tokenizer.convert_tokens_to_ids("<ordinary>")
        hf_path = tmp_path / f"hf-{step}"
        native_path = tmp_path / f"native-{step}"
        hf.save_pretrained(str(hf_path))
        native.save_pretrained(str(native_path))
        restored = pickle.loads(pickle.dumps(native))
        reloaded = HuggingFaceTokenizer(
            str(native_path), include_special_tokens=False, use_gigatoken=True
        )
        hf_reloaded = HuggingFaceTokenizer(str(hf_path), include_special_tokens=False)
        for reference, candidate in ((hf, native), (hf, restored), (hf_reloaded, reloaded)):
            for sample in (text, text + "\U00011de0"):
                ids = candidate.text_to_ids(sample)
                assert ids == reference.text_to_ids(sample)
                assert {new_ordinary_id, ordinary_id, hf.token_to_id("<extra>")} <= set(ids)
                split_ids = candidate.tokenizer(sample, **split).input_ids
                assert split_ids == reference.tokenizer(sample, **split).input_ids
                assert new_ordinary_id in split_ids
                assert hf.token_to_id("<extra>") not in split_ids
                assert (ordinary_id in split_ids) == (step < 2)
                if special:
                    special_id = hf.token_to_id("<new-special>")
                    assert special_id in ids and special_id not in split_ids
            assert candidate.tokenizer.all_special_tokens == reference.tokenizer.all_special_tokens
            assert candidate.tokenizer.padding_side == reference.tokenizer.padding_side
        assert json.loads(native.tokenizer.backend_tokenizer.to_str()) == json.loads(
            hf.tokenizer.backend_tokenizer.to_str()
        )
        assert (native_path / "tokenizer.json").read_text() == (
            hf_path / "tokenizer.json"
        ).read_text()


def test_gigatoken_streaming_preserves_hf_interface(
    gigatoken_hf_pair: tuple[HuggingFaceTokenizer, HuggingFaceTokenizer],
) -> None:
    from megatron.core.inference.text_generation_server.dynamic_text_gen_server.incremental_detokenizer import (
        HuggingFaceFastIncrementalDetokenizer,
    )

    hf, native = gigatoken_hf_pair
    original = HuggingFaceFastIncrementalDetokenizer(SimpleNamespace(_tokenizer=hf), [])
    fast = HuggingFaceFastIncrementalDetokenizer(SimpleNamespace(_tokenizer=native), [])
    ids = hf.text_to_ids("Invoice 1234567 café 中文 <extra>")
    for token in ids:
        assert fast.update([token]) == original.update([token])
    assert fast.text == original.text


# Uses same local path as test_hf_tokenizer; tests EOS stripping vs keeping in detokenized output (e.g. RL).
LOCAL_HF_TOKENIZER_PATH = "/opt/data/tokenizers/huggingface"


def _eos_in_text(text: str, eos_token: str) -> bool:
    return eos_token in text or text.endswith(eos_token.strip())


@pytest.mark.skipif(not HAVE_TRANSFORMERS, reason="transformers not installed")
@pytest.mark.parametrize("include_special_tokens", [True, False])
@pytest.mark.parametrize("remove_special_tokens", [True, False])
def test_hf_ids_to_text_eos_with_include_and_remove_special_tokens(
    include_special_tokens, remove_special_tokens
):
    """ids_to_text EOS presence: parametrized on include_special_tokens and remove_special_tokens.
    When remove_special_tokens=True, EOS is stripped; when False, EOS is kept (explicit overrides default).
    """
    try:
        tok = HuggingFaceTokenizer(
            LOCAL_HF_TOKENIZER_PATH, include_special_tokens=include_special_tokens
        )
    except Exception:
        pytest.skip("Could not load local HuggingFace tokenizer (path not available)")
    eos_id = tok.eos_id
    ids = tok.text_to_ids("hello") + [eos_id]
    text = tok.ids_to_text(ids, remove_special_tokens=remove_special_tokens)
    eos_expected = not remove_special_tokens
    if eos_expected:
        assert _eos_in_text(text, tok.tokenizer.eos_token), (
            f"Expected EOS in output for include_special_tokens={include_special_tokens}, "
            f"remove_special_tokens={remove_special_tokens}. Got: {text!r}"
        )
    else:
        assert tok.tokenizer.eos_token not in text, (
            f"Expected EOS stripped for include_special_tokens={include_special_tokens}, "
            f"remove_special_tokens={remove_special_tokens}. Got: {text!r}"
        )


@pytest.mark.skipif(not HAVE_TRANSFORMERS, reason="transformers not installed")
def test_hf_ids_to_text_removes_only_special_tokens(tmp_path):
    """Removal drops the special-tokens map, not every added token flagged special."""
    vocab = {"[UNK]": 0, "hello": 1, "world": 2, "<eos>": 3}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="<eos>"
    ).save_pretrained(tmp_path)
    tokenizer = HuggingFaceTokenizer(str(tmp_path), additional_special_tokens=["<extra>"])
    tokenizer.tokenizer.add_tokens(["<think>"], special_tokens=True)

    extra, think = tokenizer.tokens_to_ids(["<extra>", "<think>"])
    # The last id is outside the vocabulary, so it has no token.
    ids = [1, 3, extra, 2, think, 0, len(tokenizer.tokenizer) + 5]
    assert tokenizer.ids_to_text(ids, remove_special_tokens=True) == "hello world <think>"
    assert (
        tokenizer.ids_to_text(ids, remove_special_tokens=False)
        == "hello <eos> <extra> world <think> [UNK]"
    )


@pytest.mark.skipif(not HAVE_TRANSFORMERS, reason="transformers not installed")
@pytest.mark.parametrize("skip_special_tokens", [True, False])
def test_hf_detokenize_skip_special_tokens(skip_special_tokens):
    """Test that MegatronTokenizerText.detokenize forwards skip_special_tokens correctly."""
    try:
        tokenizer = MegatronTokenizer.from_pretrained(
            LOCAL_HF_TOKENIZER_PATH, metadata_path={"library": "huggingface"}
        )
    except Exception:
        pytest.skip("Could not load local HuggingFace tokenizer (path not available)")
    eos_id = tokenizer.eos_id
    ids = tokenizer.tokenize("hello") + [eos_id]
    text = tokenizer.detokenize(ids, skip_special_tokens=skip_special_tokens)
    eos_token = tokenizer._tokenizer.tokenizer.eos_token
    if skip_special_tokens:
        assert (
            eos_token not in text
        ), f"Expected EOS stripped when skip_special_tokens=True. Got: {text!r}"
    else:
        assert _eos_in_text(
            text, eos_token
        ), f"Expected EOS preserved when skip_special_tokens=False. Got: {text!r}"


def test_megatron_tokenizer():
    # Load tokenizer with additional special tokens
    special_tokens = {}
    special_tokens['additional_special_tokens'] = [f'<extra_id_{i}>' for i in range(100)]

    metadata = {"library": "megatron"}
    vocab_file = "/opt/data/tokenizers/megatron/gpt2-vocab.json"
    merges_file = "/opt/data/tokenizers/megatron/gpt2-vocab.json"
    tokenizer = MegatronTokenizer.from_pretrained(
        tokenizer_path="GPT2BPETokenizer",
        metadata_path=metadata,
        vocab_file=vocab_file,
        merges_file=merges_file,
        **special_tokens,
    )

    # Test tokenization
    ids = tokenizer.tokenize("hi how are you?")
    assert ids == [
        5303,
        703,
        389,
        345,
        30,
    ], f"[5303, 703, 389, 345, 30] are expeted ids but got {ids}."

    # Test detokenization
    text = tokenizer.detokenize([40, 1101, 3734, 5176, 13])
    assert text == "I'm fine thanks.", f"'I'm fine thanks.' is expeted output but got {text}."

    assert tokenizer.vocab_size == 50357
    assert tokenizer.eos_id == 50256
    assert tokenizer.eod == 50256

    assert tokenizer.vocab_file == vocab_file
    assert tokenizer.merges_file == merges_file


@pytest.mark.skipif(
    version.parse(torch.__version__) < version.parse('2.3.0'), reason="Not supported for LTS"
)
def test_tiktoken_tokenizer():
    # Load tiktoken tokenizer
    chat_template = get_chat_template()
    tokenizer = MegatronTokenizer.from_pretrained(
        tokenizer_path="/opt/data/tokenizers/tiktoken/tiktoken.vocab.json",
        chat_template=chat_template,
        vocab_size=131072,
    )

    # Test tokenization
    ids = tokenizer.tokenize("hi how are you?")
    assert ids == [
        8101,
        2606,
        1584,
        1636,
        1063,
    ], f"[8101, 2606, 1584, 1636, 1063] are expeted ids but got {ids}."

    # Test detokenization
    text = tokenizer.detokenize([1073, 4525, 7771, 14899, 1046])
    assert text == "I'm fine thanks.", f"'I'm fine thanks.' is expeted output but got {text}."

    text = tokenizer.detokenize([0, 1073, 2, 5])
    assert text == "<unk>I</s><cls>"

    ids = tokenizer.tokenize("<unk>I</s><mask>")
    assert ids == [0, 1073, 2, 3]

    # Test methods
    assert tokenizer.vocab_size == 131072
    assert tokenizer.eos_id == 2
    assert tokenizer.eod == 2
    assert tokenizer.unk == 0
    assert tokenizer.mask == 3
    assert tokenizer.cls == 5

    # Test chat template
    tokenizer.apply_chat_template(conversation=get_conversation(), chat_template=chat_template)


def test_null_tokenizer():
    metadata = {"library": "null-text"}
    tokenizer = MegatronTokenizer.from_pretrained(metadata_path=metadata, vocab_size=131072)

    ids = tokenizer.tokenize("11 325 97")

    assert ids == [11, 325, 97]
    assert tokenizer.vocab_size == 131072
    assert tokenizer.eod == 131071
    assert tokenizer.pad == -1


@pytest.mark.parametrize("skip_special_tokens", [True, False])
@pytest.mark.parametrize("library", ["null-text", "byte-level", "sentencepiece", "sft"])
def test_detokenize_skip_special_tokens_unsupported_backend(library, skip_special_tokens):
    """skip_special_tokens must not raise on backends whose ids_to_text lacks the parameter."""
    try:
        if library == "null-text":
            tokenizer = MegatronTokenizer.from_pretrained(
                metadata_path={"library": library}, vocab_size=131072
            )
            ids = tokenizer.tokenize("11 325 97")
            expected = "11 325 97"
        elif library == "byte-level":
            tokenizer = MegatronTokenizer.from_pretrained(
                metadata_path={"library": library}, vocab_size=1024, _bos_id=3, special_tokens=[]
            )
            ids = tokenizer.tokenize("Hello")
            expected = "Hello"
        elif library == "sentencepiece":
            tokenizer = MegatronTokenizer.from_pretrained(
                "/opt/data/tokenizers/sentencepiece/tokenizer.model"
            )
            ids = tokenizer.tokenize("I'm fine thanks.")
            expected = "I'm fine thanks."
        elif library == "sft":
            tokenizer = MegatronTokenizer.from_pretrained(
                tokenizer_path="/opt/data/tokenizers/multimodal",
                metadata_path={"library": "sft"},
                prompt_format="nemotron-nano-v2",
            )
            ids = tokenizer.tokenize("abc")
            expected = "abc"
    except Exception:
        pytest.skip(f"Could not load {library} tokenizer (path not available)")

    assert tokenizer.detokenize(ids, skip_special_tokens=skip_special_tokens) == expected


def test_bytelevel_tokenizer():
    metadata = {"library": "byte-level"}
    vocab_size = 1024
    special_tokens = ["<TEST1>", "<TEST2>"]
    tokenizer = MegatronTokenizer.from_pretrained(
        metadata_path=metadata, vocab_size=vocab_size, _bos_id=3, special_tokens=special_tokens
    )

    assert tokenizer.vocab_size == (vocab_size + len(special_tokens))
    assert tokenizer.tokenize("Hello") == [72, 101, 108, 108, 111]
    assert tokenizer.detokenize([72, 101, 108, 108, 111]) == "Hello"


def test_write_metadata_hf(tmp_path):
    tokenizer_dir = tmp_path / "huggingface"
    tokenizer_dir.mkdir()
    tokenizer_path = str(tokenizer_dir)
    metadata_path = f"{tokenizer_path}/tokenizer_metadata.json"
    chat_template = "test chat template"
    tokenizer_library = "huggingface"
    MegatronTokenizer.write_metadata(
        tokenizer_path=tokenizer_path,
        tokenizer_library=tokenizer_library,
        chat_template=chat_template,
        overwrite=True,
    )

    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    assert metadata['chat_template'] == chat_template
    assert metadata['library'] == tokenizer_library

    # When metadata already exists
    with pytest.raises(ValueError):
        MegatronTokenizer.write_metadata(
            tokenizer_path=tokenizer_path, tokenizer_library=tokenizer_library
        )

    MegatronTokenizer.write_metadata(
        tokenizer_path=tokenizer_path,
        tokenizer_library=tokenizer_library,
        tokenizer_class=CustomTokenizerClass,
        overwrite=True,
        trust_remote_class=True,
    )

    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    assert metadata['class_name'] == "CustomTokenizerClass"

    # Save metadata to specific path
    metadata_path = str(tmp_path / "test_metadata.json")
    MegatronTokenizer.write_metadata(
        tokenizer_path=tokenizer_path,
        metadata_path=metadata_path,
        tokenizer_library=tokenizer_library,
        overwrite=True,
    )

    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    assert metadata['class_name'] == "MegatronTokenizerText"


def test_write_metadata_sp(tmp_path):
    path = "/opt/data/tokenizers/sentencepiece"
    tokenizer_path = f"{path}/tokenizer.model"
    metadata_path = str(tmp_path / "test_metadata.json")
    tokenizer_library = "sentencepiece"
    MegatronTokenizer.write_metadata(
        tokenizer_path=tokenizer_path,
        metadata_path=metadata_path,
        tokenizer_library=tokenizer_library,
        overwrite=True,
    )

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    assert metadata['class_name'] == "MegatronTokenizerText"


def test_write_metadata_vision(tmp_path):
    tokenizer_path = "/opt/data/tokenizers/multimodal"
    metadata_path = str(tmp_path / "test_metadata.json")
    MegatronTokenizer.write_metadata(
        tokenizer_path=tokenizer_path,
        metadata_path=metadata_path,
        tokenizer_library="multimodal",
        overwrite=True,
    )
    with open(metadata_path, "r") as f:
        assert json.load(f)["class_name"] == "MegatronTokenizerVision"


def test_own_metadata_class(tmp_path):
    tokenizer_path = "/opt/data/tokenizers/huggingface"
    chat_template = "test chat template"
    tokenizer_library = "huggingface"

    metadata_path = str(tmp_path / "test_metadata.json")
    MegatronTokenizer.write_metadata(
        tokenizer_path=tokenizer_path,
        metadata_path=metadata_path,
        tokenizer_library=tokenizer_library,
        tokenizer_class=CustomTokenizerClass,
        overwrite=True,
        trust_remote_class=True,
    )

    # Load tokenizer with custom class
    tokenizer = MegatronTokenizer.from_pretrained(
        tokenizer_path=tokenizer_path, metadata_path=metadata_path, trust_remote_class=True
    )

    assert isinstance(tokenizer, CustomTokenizerClass)


def test_check_if_safe_class():
    safe_path = MegatronTokenizerText.__module__
    # Safe classes and a missing class (default is used) always pass.
    check_if_safe_class(MegatronTokenizerText)
    check_if_safe_class(None)
    check_if_safe_class("MegatronTokenizerText", tokenizer_class_path=safe_path)

    # Unsafe classes are rejected unless explicitly trusted.
    with pytest.raises(ValueError, match="CustomTokenizerClass"):
        check_if_safe_class(CustomTokenizerClass)
    with pytest.raises(ValueError, match="CustomTokenizerClass"):
        check_if_safe_class(
            "CustomTokenizerClass", tokenizer_class_path=CustomTokenizerClass.__module__
        )
    check_if_safe_class(CustomTokenizerClass, trust_remote_class=True)
    check_if_safe_class(
        "CustomTokenizerClass",
        trust_remote_class=True,
        tokenizer_class_path=CustomTokenizerClass.__module__,
    )

    # A safe class name from a different module must not be trusted.
    with pytest.raises(ValueError):
        check_if_safe_class("MegatronTokenizerText", tokenizer_class_path="evil.module")


@pytest.mark.parametrize("value", ["false", "False", "0", "true", 1, "yes"])
def test_non_bool_trust_remote_class_rejected(value):
    # Only a real ``True`` may enable custom classes; truthy strings/ints must be rejected.
    with pytest.raises(ValueError, match="CustomTokenizerClass"):
        check_if_safe_class(CustomTokenizerClass, trust_remote_class=value)
    with pytest.raises(ValueError, match="CustomTokenizerClass"):
        check_if_safe_class(
            "CustomTokenizerClass",
            trust_remote_class=value,
            tokenizer_class_path="nonexistent.module_should_not_import",
        )


def test_unsafe_class_requires_trust(tmp_path):
    tokenizer_path = str(tmp_path)
    metadata_path = str(tmp_path / "test_metadata.json")
    with pytest.raises(ValueError, match="not safe"):
        MegatronTokenizer.write_metadata(
            tokenizer_path=tokenizer_path,
            metadata_path=metadata_path,
            tokenizer_library="huggingface",
            tokenizer_class=CustomTokenizerClass,
        )

    # A metadata file naming an unsafe class cannot authorize itself.
    with open(metadata_path, "w") as f:
        json.dump(
            {
                "library": "huggingface",
                "class_name": "CustomTokenizerClass",
                "class_path": CustomTokenizerClass.__module__,
                "trust_remote_class": True,
            },
            f,
        )
    with pytest.raises(ValueError, match="not safe"):
        MegatronTokenizer.from_pretrained(
            tokenizer_path=tokenizer_path, metadata_path=metadata_path
        )


def test_multimodal_tokenizer():
    """Test MegatronMultimodalTokenizer."""
    from megatron.core.models.multimodal.llava_model import DEFAULT_IMAGE_TOKEN_INDEX

    prompt_format = "qwen2p0"
    special_tokens = ["<image>"]
    image_tag_type = "nvlm"
    tokenizer = MegatronTokenizer.from_pretrained(
        tokenizer_path="/opt/data/tokenizers/multimodal",
        metadata_path={"library": "multimodal"},
        prompt_format=prompt_format,
        special_tokens=special_tokens,
        image_tag_type=image_tag_type,
    )
    # Simple encode - decode roundtrip.
    assert (
        tokenizer.detokenize(tokenizer.tokenize("abc")) == "abc"
    ), "encode-decode roundtrip failed"
    assert tokenizer.image_token_index == DEFAULT_IMAGE_TOKEN_INDEX

    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello! Can you summarize this image for me?"},
        {"role": "user", "content": [{"type": "image"}]},
        {"role": "assistant", "content": "Sure! The image shows a sunset over a mountain range."},
        {"role": "user", "content": "Thanks! Can you also give a short poem about it?"},
    ]

    conv_tokens = tokenizer.tokenize_conversation(
        conversation, return_target=False, add_generation_prompt=False
    )
    assert len(conv_tokens) > 0, "failed to tokenize conversation"

    conv_tokens, target_tokens = tokenizer.tokenize_conversation(
        conversation, return_target=True, add_generation_prompt=False
    )
    assert len(conv_tokens) > 0 and len(conv_tokens) == len(
        target_tokens
    ), "failed to tokenize conversation and return target tokens"

    # Try converting tokens to ids.
    assert tokenizer.convert_tokens_to_ids("a"), "failed to convert tokens to ids."

    # Structured media parts keep the image sentinel between the configured tags.
    [image_index] = np.flatnonzero(conv_tokens == DEFAULT_IMAGE_TOKEN_INDEX)
    assert tokenizer.detokenize(conv_tokens[:image_index]).endswith("<Image>")
    assert tokenizer.detokenize(conv_tokens[image_index + 1 :]).startswith("</Image>")


def test_multimodal_gigatoken_tokenizer():
    """Test gigatoken MegatronMultimodalTokenizer."""
    prompt_format = "qwen2p0"
    special_tokens = ["<image>"]
    image_tag_type = "nvlm"
    tokenizer = MegatronTokenizer.from_pretrained(
        tokenizer_path="/opt/data/tokenizers/multimodal",
        metadata_path={"library": "multimodal"},
        prompt_format=prompt_format,
        special_tokens=special_tokens,
        image_tag_type=image_tag_type,
        use_gigatoken=True,
    )

    assert tokenizer._tokenizer.use_gigatoken == True, "use_gigatoken is not set to True."

    # Simple encode - decode roundtrip.
    assert (
        tokenizer.detokenize(tokenizer.tokenize("abc")) == "abc"
    ), "encode-decode roundtrip failed"

    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello! Can you summarize this image for me?"},
        {"role": "user", "content": [{"type": "image"}]},
        {"role": "assistant", "content": "Sure! The image shows a sunset over a mountain range."},
        {"role": "user", "content": "Thanks! Can you also give a short poem about it?"},
    ]

    conv_tokens = tokenizer.tokenize_conversation(
        conversation, return_target=False, add_generation_prompt=False
    )
    assert len(conv_tokens) > 0, "failed to tokenize conversation"

    conv_tokens, target_tokens = tokenizer.tokenize_conversation(
        conversation, return_target=True, add_generation_prompt=False
    )
    assert len(conv_tokens) > 0 and len(conv_tokens) == len(
        target_tokens
    ), "failed to tokenize conversation and return target tokens"

    # Try converting tokens to ids.
    assert tokenizer.convert_tokens_to_ids("a"), "failed to convert tokens to ids."

    [image_index] = np.flatnonzero(conv_tokens == tokenizer.image_token_index)
    assert tokenizer.detokenize(conv_tokens[:image_index]).endswith("<Image>")
    assert tokenizer.detokenize(conv_tokens[image_index + 1 :]).startswith("</Image>")


@pytest.mark.parametrize("structured_image", [False, True])
@pytest.mark.parametrize("skip_chat_template", [False, True])
def test_multimodal_matches_gigatoken_tokenizer(structured_image, skip_chat_template):
    """Test default MegatronMultimodalTokenizer matches gigatoken."""
    prompt_format = "qwen2p0"
    special_tokens = ["<image>"]
    image_tag_type = "nvlm"
    tokenizer_default = MegatronTokenizer.from_pretrained(
        tokenizer_path="/opt/data/tokenizers/multimodal",
        metadata_path={"library": "multimodal"},
        prompt_format=prompt_format,
        special_tokens=special_tokens,
        image_tag_type=image_tag_type,
        use_gigatoken=False,
    )
    tokenizer_gigatoken = MegatronTokenizer.from_pretrained(
        tokenizer_path="/opt/data/tokenizers/multimodal",
        metadata_path={"library": "multimodal"},
        prompt_format=prompt_format,
        special_tokens=special_tokens,
        image_tag_type=image_tag_type,
        use_gigatoken=True,
    )

    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello! Can you summarize this image for me?"},
        {"role": "user", "content": [{"type": "image"}]},
        {"role": "assistant", "content": "Sure! The image shows a sunset over a mountain range."},
        {"role": "user", "content": "Thanks! Can you also give a short poem about it?"},
    ]

    if not structured_image:
        conversation[2]["content"] = "An ordinary text message."

    original_conversation = json.loads(json.dumps(conversation))

    # Test tokenization with return_target=False
    conv_tokens_default = tokenizer_default.tokenize_conversation(
        conversation,
        return_target=False,
        add_generation_prompt=False,
        skip_chat_template=skip_chat_template,
    )
    conv_tokens_gigatoken = tokenizer_gigatoken.tokenize_conversation(
        conversation,
        return_target=False,
        add_generation_prompt=False,
        skip_chat_template=skip_chat_template,
    )
    assert (
        conv_tokens_default.tolist() == conv_tokens_gigatoken.tolist()
    ), "default and gigatoken tokenization do not match."

    # Test tokenization with add_generation_prompt=True
    conv_tokens_default = tokenizer_default.tokenize_conversation(
        conversation, return_target=False, add_generation_prompt=True
    )
    conv_tokens_gigatoken = tokenizer_gigatoken.tokenize_conversation(
        conversation, return_target=False, add_generation_prompt=True
    )
    assert (
        conv_tokens_default.tolist() == conv_tokens_gigatoken.tolist()
    ), "default and gigatoken tokenization do not match."

    # Test tokenization with return_target=True
    conv_tokens_default, target_tokens_default = tokenizer_default.tokenize_conversation(
        conversation,
        return_target=True,
        add_generation_prompt=False,
        skip_chat_template=skip_chat_template,
    )
    conv_tokens_gigatoken, target_tokens_gigatoken = tokenizer_gigatoken.tokenize_conversation(
        conversation,
        return_target=True,
        add_generation_prompt=False,
        skip_chat_template=skip_chat_template,
    )
    assert (
        conv_tokens_default.tolist() == conv_tokens_gigatoken.tolist()
    ), "default and gigatoken tokenization do not match."
    assert (
        target_tokens_default.tolist() == target_tokens_gigatoken.tolist()
    ), "default and gigatoken tokenization do not match."

    assert conversation == original_conversation, "Tokenization mutated the caller's input"


def test_null_multimodal_tokenizer():
    """Test MegatronNullMultimodalTokenizer."""
    from megatron.core.models.multimodal.llava_model import DEFAULT_IMAGE_TOKEN_INDEX

    vocab_size = 10000
    tokenizer = MegatronTokenizer.from_pretrained(
        metadata_path={"library": "null-multimodal"}, vocab_size=vocab_size
    )

    assert tokenizer.vocab_size == (vocab_size + 1), f"expected vocab size is {vocab_size + 1}."

    assert tokenizer.tokenize("1 22 333") == [1, 22, 333], "tokenization is failed."

    assert tokenizer.detokenize([1, 22, 333]) == "1 22 333", "detokenization is failed."
    assert tokenizer.image_token_index == DEFAULT_IMAGE_TOKEN_INDEX


def test_sft_tokenizer():
    """Test SFTTokenizer."""
    prompt_format = "nemotron-nano-v2"
    tokenizer = MegatronTokenizer.from_pretrained(
        tokenizer_path="/opt/data/tokenizers/multimodal",
        metadata_path={"library": "sft"},
        prompt_format=prompt_format,
    )

    # Simple encode - decode roundtrip.
    assert (
        tokenizer.detokenize(tokenizer.tokenize("abc")) == "abc"
    ), "encode-decode roundtrip failed"

    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello! Can you summarize this image for me?"},
        {"role": "user", "content": "<image>"},
        {"role": "assistant", "content": "Sure! The image shows a sunset over a mountain range."},
        {"role": "user", "content": "Thanks! Can you also give a short poem about it?"},
    ]

    conv_tokens = tokenizer.tokenize_conversation(
        conversation, return_target=False, add_generation_prompt=False
    )
    assert len(conv_tokens) > 0, "failed to tokenize conversation"

    conv_tokens, target_tokens = tokenizer.tokenize_conversation(
        conversation, return_target=True, add_generation_prompt=False
    )
    assert len(conv_tokens) > 0 and len(conv_tokens) == len(
        target_tokens
    ), "failed to tokenize conversation and return target tokens"


@pytest.mark.parametrize(
    ("prompt_format", "expect_masked_tokens"),
    [
        pytest.param("default", False, id="default"),
        pytest.param("nemotron-nano-v2", True, id="nemotron-nano-v2"),
        pytest.param("nemotron-h-aligned", True, id="nemotron-h-aligned"),
        pytest.param("identity", True, id="identity"),
    ],
)
def test_sft_tokenizer_target_masking(prompt_format, expect_masked_tokens):
    tokenizer = MegatronTokenizer.from_pretrained(
        tokenizer_path="/opt/data/tokenizers/multimodal",
        metadata_path={"library": "sft"},
        prompt_format=prompt_format,
    )
    conversation = [
        {"role": "system", "content": "You are a helpful assistant.\n"},
        {"role": "user", "content": "What is self-attention?\n"},
        {
            "role": "assistant",
            "content": "Self-attention relates each token to other tokens in the sequence.\n",
        },
    ]

    tokens, targets = tokenizer.tokenize_conversation(
        conversation, return_target=True, add_generation_prompt=False
    )
    sft_tokenizer = tokenizer._tokenizer
    expected_targets = np.asarray(tokens).copy()

    if expect_masked_tokens:
        turn_start = 0
        for turn_idx, turn in enumerate(conversation):
            turn_tokens = sft_tokenizer._extract_token_ids(
                sft_tokenizer._tokenizer.apply_chat_template(
                    [turn],
                    tokenize=True,
                    chat_template=sft_tokenizer._prompt_config.custom_chat_template,
                )
            )
            if sft_tokenizer._prompt_config.has_bos and turn_idx > 0:
                turn_tokens = turn_tokens[1:]

            turn_end = turn_start + len(turn_tokens)
            if turn["role"] in ("system", "user", "tool"):
                expected_targets[turn_start:turn_end] = IGNORE_INDEX
            else:
                assistant_content_start = (
                    turn_start + sft_tokenizer._prompt_config.assistant_prefix_len
                )
                expected_targets[turn_start:assistant_content_start] = IGNORE_INDEX
            turn_start = turn_end

        assert turn_start == len(tokens)

    np.testing.assert_array_equal(targets, expected_targets)


def test_sft_gigatoken_tokenizer():
    """Test gigatoken SFTTokenizer."""
    prompt_format = "nemotron-nano-v2"
    tokenizer = MegatronTokenizer.from_pretrained(
        tokenizer_path="/opt/data/tokenizers/multimodal",
        metadata_path={"library": "sft"},
        prompt_format=prompt_format,
        use_gigatoken=True,
    )

    assert tokenizer._tokenizer.use_gigatoken == True, "use_gigatoken is not set to True."

    # Simple encode - decode roundtrip.
    assert (
        tokenizer.detokenize(tokenizer.tokenize("abc")) == "abc"
    ), "encode-decode roundtrip failed"

    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello! Can you summarize this image for me?"},
        {"role": "user", "content": "<image>"},
        {"role": "assistant", "content": "Sure! The image shows a sunset over a mountain range."},
        {"role": "user", "content": "Thanks! Can you also give a short poem about it?"},
    ]

    conv_tokens = tokenizer.tokenize_conversation(
        conversation, return_target=False, add_generation_prompt=False
    )
    assert len(conv_tokens) > 0, "failed to tokenize conversation"

    conv_tokens, target_tokens = tokenizer.tokenize_conversation(
        conversation, return_target=True, add_generation_prompt=False
    )
    assert len(conv_tokens) > 0 and len(conv_tokens) == len(
        target_tokens
    ), "failed to tokenize conversation and return target tokens"


def test_sft_matches_gigatoken_tokenizer():
    """Test default SFTTokenizer matches gigatoken."""
    prompt_format = "nemotron-nano-v2"
    tokenizer_default = MegatronTokenizer.from_pretrained(
        tokenizer_path="/opt/data/tokenizers/multimodal",
        metadata_path={"library": "sft"},
        prompt_format=prompt_format,
        use_gigatoken=False,
    )
    tokenizer_gigatoken = MegatronTokenizer.from_pretrained(
        tokenizer_path="/opt/data/tokenizers/multimodal",
        metadata_path={"library": "sft"},
        prompt_format=prompt_format,
        use_gigatoken=True,
    )

    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello! Can you summarize this image for me?"},
        {"role": "user", "content": "<image>"},
        {"role": "assistant", "content": "Sure! The image shows a sunset over a mountain range."},
        {"role": "user", "content": "Thanks! Can you also give a short poem about it?"},
    ]

    # Test tokenization with return_target=False
    conv_tokens_default = tokenizer_default.tokenize_conversation(
        conversation, return_target=False, add_generation_prompt=False
    )
    conv_tokens_gigatoken = tokenizer_gigatoken.tokenize_conversation(
        conversation, return_target=False, add_generation_prompt=False
    )
    assert (
        conv_tokens_default.tolist() == conv_tokens_gigatoken.tolist()
    ), "default and gigatoken tokenization do not match."

    # Test tokenization with add_generation_prompt=True
    conv_tokens_default = tokenizer_default.tokenize_conversation(
        conversation, return_target=False, add_generation_prompt=True
    )
    conv_tokens_gigatoken = tokenizer_gigatoken.tokenize_conversation(
        conversation, return_target=False, add_generation_prompt=True
    )
    assert (
        conv_tokens_default.tolist() == conv_tokens_gigatoken.tolist()
    ), "default and gigatoken tokenization do not match."

    # Test tokenization with return_target=True
    conv_tokens_default, target_tokens_default = tokenizer_default.tokenize_conversation(
        conversation, return_target=True, add_generation_prompt=False
    )
    conv_tokens_gigatoken, target_tokens_gigatoken = tokenizer_gigatoken.tokenize_conversation(
        conversation, return_target=True, add_generation_prompt=False
    )
    assert (
        conv_tokens_default.tolist() == conv_tokens_gigatoken.tolist()
    ), "default and gigatoken tokenization do not match."
    assert (
        target_tokens_default.tolist() == target_tokens_gigatoken.tolist()
    ), "default and gigatoken target tokenization do not match."


# ------------------------------------------------------------------------
# Unit tests for TokenizerConfig
# ------------------------------------------------------------------------


class TestTokenizerConfig:
    def test_config_success(self):
        tokenizer_model = "/path/to/tokenizer"
        tokenizer_type = "HuggingFaceTokenizer"
        metadata_path = "/path/to/metadata.json"
        pad_vocab_size = False
        chat_template = get_chat_template()

        config = TokenizerConfig(
            tokenizer_model=tokenizer_model,
            tokenizer_type=tokenizer_type,
            metadata_path=metadata_path,
            pad_vocab_size=pad_vocab_size,
            chat_template=chat_template,
        )

        assert config.tokenizer_model == tokenizer_model
        assert config.metadata_path == metadata_path
        assert config.pad_vocab_size == pad_vocab_size
        assert config.chat_template == chat_template

    def test_config_failure(self):
        tokenizer_model = "/path/to/tokenizer"
        tokenizer_type = "HuggingFaceTokenizer"
        metadata_path = "/path/to/metadata.json"

        with pytest.raises(TypeError, match="got an unexpected keyword argument"):
            TokenizerConfig(
                tokenizer_model=tokenizer_model,
                tokenizer_type=tokenizer_type,
                metadata_path=metadata_path,
                random_arg=True,
            )


# ---------------------------------------------------------------------------
# Unit tests for build_tokenizer function
# ---------------------------------------------------------------------------


class TestBuildTokenizer:
    def test_build_hf_tokenizer(self):
        tokenizer_model = "/opt/data/tokenizers/huggingface"
        tokenizer_type = "HuggingFaceTokenizer"
        chat_template = get_chat_template()

        config = TokenizerConfig(
            tokenizer_model=tokenizer_model,
            tokenizer_type=tokenizer_type,
            pad_vocab_size=False,
            chat_template=chat_template,
        )

        tokenizer = build_tokenizer(config)

        assert tokenizer.library == "huggingface"
        assert tokenizer.chat_template == chat_template
        assert tokenizer._tokenizer.include_special_tokens == True

    def test_build_hf_tokenizer_fast(self):
        tokenizer_model = "/opt/data/tokenizers/huggingface"
        tokenizer_type = "HuggingFaceTokenizer"
        chat_template = get_chat_template()

        config = TokenizerConfig(
            tokenizer_model=tokenizer_model,
            tokenizer_type=tokenizer_type,
            pad_vocab_size=False,
            chat_template=chat_template,
            use_gigatoken=True,
        )

        tokenizer = build_tokenizer(config)

        assert tokenizer.library == "huggingface"
        assert tokenizer.chat_template == chat_template
        assert tokenizer._tokenizer.include_special_tokens == True

        config = TokenizerConfig(
            tokenizer_model=tokenizer_model,
            tokenizer_type=tokenizer_type,
            pad_vocab_size=False,
            chat_template=chat_template,
            use_gigatoken=False,
        )

        tokenizer_default = build_tokenizer(config)

        # Verify gigatoken matches with default implementation
        text = "Hi how are you? How was your day? :)"
        ids = [128000, 13347, 1268, 527, 499, 30, 2650, 574, 701, 1938, 30, 27046]
        assert tokenizer.tokenize(text) == tokenizer_default.tokenize(text)
        assert (
            tokenizer.detokenize(ids)
            == tokenizer_default.detokenize(ids)
            == f"<|begin_of_text|>{text}"
        )
        assert (
            tokenizer.additional_special_tokens_ids
            == tokenizer_default.additional_special_tokens_ids
        )
        assert tokenizer.eod == tokenizer_default.eod
        assert tokenizer.sep_id == tokenizer_default.sep_id
        assert tokenizer.vocab_size == tokenizer_default.vocab_size
        assert tokenizer.vocab == tokenizer_default.vocab

    def test_build_megatron_tokenizer(self):
        special_tokens = [f'<extra_id_{i}>' for i in range(100)]
        vocab_file = "/opt/data/tokenizers/megatron/gpt2-vocab.json"
        merges_file = "/opt/data/tokenizers/megatron/gpt2-vocab.json"

        config = TokenizerConfig(
            tokenizer_type="GPT2BPETokenizer",
            vocab_file=vocab_file,
            merge_file=merges_file,
            special_tokens=special_tokens,
            pad_vocab_size=False,
        )

        tokenizer = build_tokenizer(config)

        assert tokenizer.library == "megatron"
        assert tokenizer.chat_template == None

    def test_build_megatron_tokenizer_fast(self):
        special_tokens = [f'<extra_id_{i}>' for i in range(100)]
        vocab_file = "/opt/data/tokenizers/megatron/gpt2-vocab.json"
        merges_file = "/opt/data/tokenizers/megatron/gpt2-vocab.json"

        config = TokenizerConfig(
            tokenizer_type="GPT2BPETokenizer",
            vocab_file=vocab_file,
            merge_file=merges_file,
            special_tokens=special_tokens,
            pad_vocab_size=False,
            use_gigatoken=True,
        )

        tokenizer = build_tokenizer(config)

        assert tokenizer.library == "megatron"
        assert tokenizer.chat_template == None

        config = TokenizerConfig(
            tokenizer_type="GPT2BPETokenizer",
            vocab_file=vocab_file,
            merge_file=merges_file,
            special_tokens=special_tokens,
            pad_vocab_size=False,
            use_gigatoken=False,
        )

        tokenizer_default = build_tokenizer(config)

        # Verify gigatoken matches with default implemetation
        text = "Hi how are you? How was your day? :)"
        ids = [17250, 703, 389, 345, 30, 1374, 373, 534, 1110, 30, 14373]
        assert tokenizer.tokenize(text) == tokenizer_default.tokenize(text)
        assert tokenizer.detokenize(ids) == tokenizer_default.detokenize(ids) == f"{text}"
        assert (
            tokenizer.additional_special_tokens_ids
            == tokenizer_default.additional_special_tokens_ids
        )
        assert tokenizer.eod == tokenizer_default.eod
        assert tokenizer.sep_id == tokenizer_default.sep_id
        assert tokenizer.vocab_size == tokenizer_default.vocab_size
        assert tokenizer.vocab == tokenizer_default.vocab

    def test_build_sp_tokenizer(self):
        tokenizer_model = "/opt/data/tokenizers/sentencepiece/tokenizer.model"
        chat_template = get_chat_template()
        metadata_path = {"library": "sentencepiece", "chat_template": chat_template}

        config = TokenizerConfig(
            tokenizer_type="SentencePieceTokenizer",
            tokenizer_model=tokenizer_model,
            metadata_path=metadata_path,
            pad_vocab_size=False,
            tokenizer_sentencepiece_ignore_extra_whitespaces=False,
        )

        tokenizer = build_tokenizer(config)

        assert tokenizer.library == "sentencepiece"
        assert tokenizer.chat_template == chat_template
        assert tokenizer._tokenizer.legacy == False
        assert tokenizer._tokenizer.ignore_extra_whitespaces == False

    def test_build_tiktoken_tokenizer(self):
        chat_template = get_chat_template()
        vocab_size = 32000
        special_tokens = ["<unk>", "<s>", "</s>", "<mask>", "<pad>", "<cls>", "<sep>", "<test>"]

        config = TokenizerConfig(
            tokenizer_type="TikTokenizer",
            tokenizer_model="/opt/data/tokenizers/tiktoken/tiktoken.vocab.json",
            pad_vocab_size=False,
            tiktoken_pattern="v1",
            chat_template=chat_template,
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            tiktoken_num_special_tokens=len(special_tokens),
        )

        tokenizer = build_tokenizer(config)

        assert tokenizer.library == "tiktoken"
        assert tokenizer.chat_template == chat_template
        assert tokenizer.vocab_size == vocab_size
        assert tokenizer._tokenizer.special_tokens == special_tokens

    def test_build_null_tokenizer(self):
        vocab_size = 1000
        null_tokenizer_eod_id = 11
        null_tokenizer_pad_id = 111

        config = TokenizerConfig(
            tokenizer_type="NullTokenizer",
            vocab_size=vocab_size,
            null_tokenizer_eod_id=null_tokenizer_eod_id,
            null_tokenizer_pad_id=null_tokenizer_pad_id,
            pad_vocab_size=False,
        )

        tokenizer = build_tokenizer(config)

        assert tokenizer.library == "null-text"
        assert tokenizer.vocab_size == vocab_size
        assert tokenizer.eod == tokenizer._tokenizer._eod_id == null_tokenizer_eod_id
        assert tokenizer.pad_id == tokenizer._tokenizer._pad_id == null_tokenizer_pad_id

    def test_build_null_multimodal_tokenizer(self):
        vocab_size = 1111

        config = TokenizerConfig(
            tokenizer_type="NullMultimodalTokenizer", vocab_size=vocab_size, pad_vocab_size=False
        )

        tokenizer = build_tokenizer(config)

        assert tokenizer.library == "null-multimodal"
        assert tokenizer.vocab_size == (vocab_size + 1)

    def test_tokenizer_failure(self):
        config = TokenizerConfig(tokenizer_type="UnknownTokenizer")

        with pytest.raises(ValueError, match="tokenizer_type UnknownTokenizer is not supported"):
            tokenizer = build_tokenizer(config)

    @staticmethod
    def _build_hf_tokenizer_with_chat_template(tmp_path, chat_template):
        """`--tokenizer-type HuggingFaceTokenizer --chat-template <chat_template>`."""
        tokenizer_dir = tmp_path / "tokenizer"
        backend = Tokenizer(models.WordLevel(vocab={"[UNK]": 0, "<eos>": 1}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", eos_token="<eos>"
        ).save_pretrained(tokenizer_dir)
        config = TokenizerConfig(
            tokenizer_type="HuggingFaceTokenizer",
            tokenizer_model=str(tokenizer_dir),
            pad_vocab_size=False,
            chat_template=chat_template,
        )
        return build_tokenizer(config)

    @pytest.mark.skipif(not HAVE_TRANSFORMERS, reason="transformers not installed")
    def test_build_hf_tokenizer_reads_chat_template_file(self, tmp_path):
        template_file = tmp_path / "chatml.jinja"
        template_file.write_text(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
            "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )

        tokenizer = self._build_hf_tokenizer_with_chat_template(tmp_path, str(template_file))

        # The file's template renders the conversation; the path itself is not the template.
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 2+2?"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        assert prompt == "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n"

    @pytest.mark.skipif(not HAVE_TRANSFORMERS, reason="transformers not installed")
    def test_build_hf_tokenizer_rejects_missing_chat_template_path(self, tmp_path):
        # A path that names no file is refused at startup, rather than becoming the text of
        # every prompt.
        missing = str(tmp_path / "does" / "not" / "exist")

        with pytest.raises(ValueError, match="is not an existing file"):
            self._build_hf_tokenizer_with_chat_template(tmp_path, missing)


# ---------------------------------------------------------------------------
# Unit tests for SFTTokenizer._extract_token_ids (no GPU / real tokenizer needed)
# ---------------------------------------------------------------------------


try:
    from megatron.core.tokenizers.text.libraries.sft_tokenizer import SFTTokenizer

    HAVE_SFT_TOKENIZER = True
except Exception:
    HAVE_SFT_TOKENIZER = False

_IDS = [1, 2, 3, 4, 5]


@pytest.mark.skipif(not HAVE_SFT_TOKENIZER, reason="SFTTokenizer not importable")
class TestExtractTokenIds:
    """Covers every return-type branch of SFTTokenizer._extract_token_ids."""

    def _check(self, result):
        arr = SFTTokenizer._extract_token_ids(result)
        assert isinstance(arr, np.ndarray), "result must be ndarray"
        assert arr.ndim == 1, f"expected 1D, got shape {arr.shape}"
        assert arr.tolist() == _IDS

    # --- dict with 1D ids (plain list inside dict) ---
    def test_dict_1d_list(self):
        self._check({"input_ids": _IDS})

    # --- dict with 2D ids (transformers return_tensors="np" wrapped in dict) ---
    def test_dict_2d_ndarray(self):
        self._check({"input_ids": np.array([_IDS])})  # shape (1, 5)

    # --- BatchEncoding-like object with input_ids attribute, 2D ---
    def test_object_with_input_ids_attr_2d(self):
        obj = MagicMock()
        obj.__getitem__ = lambda self, k: np.array([_IDS]) if k == "input_ids" else None
        obj.input_ids = np.array([_IDS])
        self._check(obj)

    # --- Fast-tokenizer Encoding object with .ids attribute ---
    def test_object_with_ids_attr(self):
        obj = MagicMock(spec=["ids"])  # no input_ids, no dict behaviour
        obj.ids = _IDS
        self._check(obj)

    # --- plain list (transformers default / return_dict=False) ---
    def test_plain_list(self):
        self._check(list(_IDS))

    # --- 1D raw ndarray ---
    def test_1d_ndarray(self):
        self._check(np.array(_IDS))

    # --- 2D raw ndarray (1, seq_len) — the bug fixed in this PR ---
    def test_2d_ndarray_batch1(self):
        self._check(np.array([_IDS]))  # shape (1, 5)


class TestAbstractTokenizerSpecialIdAliases:
    """Regression tests for the special-id property aliases on
    ``MegatronTokenizerTextAbstract`` (cls_id / sep_id / pad_id / bos_id / eos_id / mask_id).

    Each alias previously checked ``hasattr(self, '<name>_id')`` and returned
    ``self.<name>_id`` — i.e. it re-entered itself — so accessing an alias that a
    subclass did not override raised ``RecursionError`` instead of returning the
    backing short-name attribute (``self.cls`` ...) or a clean ``AttributeError``.
    ``ByteLevelTokenizer`` overrides pad_id/bos_id/eos_id but not cls_id/sep_id/mask_id,
    so those reach the base implementation and exercise the shared fix.
    """

    def test_unoverridden_alias_raises_attributeerror_not_recursion(self):
        tok = ByteLevelTokenizer(vocab_size=512)
        # No backing short-name attribute -> a clean AttributeError, not RecursionError.
        for name in ("cls_id", "sep_id", "mask_id"):
            with pytest.raises(AttributeError):
                getattr(tok, name)

    def test_alias_returns_backing_short_name_attribute(self):
        tok = ByteLevelTokenizer(vocab_size=512)
        tok.cls, tok.sep, tok.mask = 5, 6, 7
        assert tok.cls_id == 5
        assert tok.sep_id == 6
        assert tok.mask_id == 7


@pytest.mark.skipif(not HAVE_TRANSFORMERS, reason="transformers not installed")
def test_load_generation_config_resolves_hub_model_id(tmp_path, monkeypatch):
    """Regression for a review comment on the multi-EOS PR: `tokenizer_path` can be
    a Hub model id, not just a local directory. The old `os.path.join` +
    `os.path.isfile` check only ever resolved a local directory, silently finding
    nothing for a Hub id -- generation_config.json (and therefore the multi-EOS
    termination set) was dead code for any Hub-id-based model. This verifies the
    fix actually resolves via HF's cached_file helper rather than a local path.
    """
    from megatron.core.tokenizers.text.libraries import huggingface_tokenizer as hf_mod

    gc_path = tmp_path / "generation_config.json"
    gc_path.write_text(json.dumps({"eos_token_id": [2, 11], "temperature": 0.6}))

    seen_args = {}

    def fake_cached_file(path_or_repo_id, filename, **kwargs):
        # A real Hub id, e.g. "org/model-name" -- not a local path that
        # os.path.isfile could ever have found.
        seen_args["path_or_repo_id"] = path_or_repo_id
        seen_args["filename"] = filename
        assert kwargs.get("_raise_exceptions_for_missing_entries") is False
        return str(gc_path)

    monkeypatch.setattr(hf_mod, "cached_file", fake_cached_file)

    result = hf_mod._load_generation_config("org/some-hub-model-id")

    assert seen_args["path_or_repo_id"] == "org/some-hub-model-id"
    assert seen_args["filename"] == "generation_config.json"
    assert result == {"eos_token_id": [2, 11], "temperature": 0.6}


@pytest.mark.skipif(not HAVE_TRANSFORMERS, reason="transformers not installed")
def test_load_generation_config_missing_file_returns_none(monkeypatch):
    from megatron.core.tokenizers.text.libraries import huggingface_tokenizer as hf_mod

    monkeypatch.setattr(hf_mod, "cached_file", lambda path_or_repo_id, filename, **kwargs: None)

    assert hf_mod._load_generation_config("org/some-hub-model-id-without-one") is None


@pytest.mark.skipif(not HAVE_TRANSFORMERS, reason="transformers not installed")
def test_load_generation_config_unreadable_file_degrades_gracefully(monkeypatch):
    from megatron.core.tokenizers.text.libraries import huggingface_tokenizer as hf_mod

    def raising_cached_file(path_or_repo_id, filename, **kwargs):
        raise OSError("network error")

    monkeypatch.setattr(hf_mod, "cached_file", raising_cached_file)

    # Must not raise -- graceful degradation to None, same as the pre-existing
    # behavior for a missing/unreadable local file.
    assert hf_mod._load_generation_config("org/unreachable-model") is None
