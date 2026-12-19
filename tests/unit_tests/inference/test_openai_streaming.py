# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import builtins
import json
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from megatron.core.inference.async_stream import AsyncStream
from megatron.core.inference.text_generation_server.dynamic_text_gen_server.endpoints.chat_completions import (
    _chat_logprobs_content,
    _sanitize_chat_template_kwargs,
    _sanitize_messages_for_template,
)
from megatron.core.inference.text_generation_server.dynamic_text_gen_server.endpoints.completions import (
    _completions_logprobs,
)
from megatron.core.inference.text_generation_server.dynamic_text_gen_server.incremental_detokenizer import (
    HuggingFaceFastIncrementalDetokenizer,
    detokenize_generated_tokens,
)
from megatron.core.inference.text_generation_server.dynamic_text_gen_server.openai_streaming import (
    JSON_SAFE_LOGPROB_FLOOR,
    StreamingChatParser,
    json_safe_logprob,
    json_safe_logprobs,
    json_safe_top_n_logprobs,
    openai_stream,
)
from megatron.core.tokenizers.text.parsers.deepseek_r1_reasoning_parser import (
    DeepSeekR1ReasoningParser,
)
from megatron.core.tokenizers.text.parsers.qwen3_coder_tool_parser import Qwen3CoderToolParser

NEG_INF = float("-inf")


class _Tokenizer:
    def detokenize(self, tokens):
        return "".join(chr(ord("a") + token - 1) for token in tokens)


class _IncrementalDetokenizer:
    def __init__(self):
        self._text = ""

    def update(self, tokens):
        delta = "".join(chr(ord("a") + token - 1) for token in tokens)
        self._text += delta
        return delta

    @property
    def text(self):
        return self._text

    @property
    def text_length(self):
        return len(self._text)

    def finish(self):
        return ""


def _make_byte_level_fast_tokenizer(byte_fallback=False, *, metaspace=False):
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    backend = Tokenizer(models.BPE(vocab={token: i for i, token in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    if byte_fallback:  # SentencePiece-style: ASCII pieces, and <0xNN> pieces decoded run by run
        vocab = {chr(i): i for i in range(32, 127)} | {f"<0x{i:02X}>": 128 + i for i in range(256)}
        backend = Tokenizer(models.BPE(vocab | {"▁world": 384}, [], byte_fallback=True))
        backend.decoder = decoders.ByteFallback()
    if metaspace:  # Llama-style: "▁" decodes to a space, and the text's first space is stripped
        steps = [decoders.Replace("▁", " "), backend.decoder, decoders.Fuse()]
        backend.decoder = decoders.Sequence(steps + [decoders.Strip(" ", 1, 0)])
    huggingface_tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    return SimpleNamespace(
        _tokenizer=SimpleNamespace(tokenizer=huggingface_tokenizer, include_special_tokens=True)
    )


@pytest.mark.asyncio
async def test_openai_stream_emits_delta_chunks_and_terminal_metadata():
    stream = AsyncStream(request_id=1, cancel=lambda: None)
    # The -inf logprobs ride the real wire path: formatters must clamp them to the
    # JSON-safe floor before json.dumps.
    stream.put(
        {
            "partial": {
                "request_id": 1,
                "new_tokens": [1, 2],
                "new_log_probs": [-0.1, NEG_INF],
                "new_top_n_logprobs": [{"a": -0.01}, {"b": NEG_INF}],
            }
        }
    )
    # Token 3 models a token completed before the engine's final reply and
    # therefore absent from its last partial frame.
    stream.put(
        {
            "final": {
                "prompt_tokens": [9, 9],
                "generated_tokens": [1, 2, 3],
                "generated_log_probs": [-0.1, NEG_INF, -0.3],
                "generated_top_n_logprobs": [{"a": -0.01}, {"b": -0.02}, {"c": -0.03}],
                "num_cached_tokens": 2,
                "sampling_params": {"num_tokens_to_generate": 3},
            }
        }
    )
    stream.finish()

    records = [
        record
        async for record in openai_stream(
            [stream],
            _Tokenizer(),
            [_IncrementalDetokenizer()],
            chat=False,
            return_log_probs=True,
            include_usage=True,
        )
    ]
    payloads = [json.loads(record.removeprefix("data: ")) for record in records[:-1]]

    first, reconciled, finished, usage = payloads
    assert first["choices"][0]["text"] == "ab"
    assert "generation_token_ids" not in first["choices"][0]
    assert "generation_log_probs" not in first["choices"][0]
    assert "generated_text" not in first["choices"][0]
    assert "generated_length" not in first["choices"][0]
    assert first["choices"][0]["logprobs"]["token_logprobs"] == [-0.1, JSON_SAFE_LOGPROB_FLOOR]
    assert first["choices"][0]["logprobs"]["top_logprobs"] == [
        {"a": -0.01},
        {"b": JSON_SAFE_LOGPROB_FLOOR},
    ]
    assert first["choices"][0]["logprobs"]["text_offset"] == [0, 1]
    assert reconciled["choices"][0]["text"] == "c"
    assert reconciled["choices"][0]["logprobs"]["top_logprobs"] == [{"c": -0.03}]
    assert "generation_token_ids" not in reconciled["choices"][0]
    assert "generation_log_probs" not in reconciled["choices"][0]
    assert "generated_text" not in reconciled["choices"][0]
    assert "generated_length" not in reconciled["choices"][0]
    assert finished["choices"][0]["finish_reason"] == "length"
    assert finished["choices"][0]["generation_token_ids"] == [1, 2, 3]
    assert finished["choices"][0]["generation_log_probs"] == [-0.1, JSON_SAFE_LOGPROB_FLOOR, -0.3]
    assert finished["choices"][0]["generated_text"] == "abc"
    assert finished["choices"][0]["generated_length"] == 3
    assert usage["usage"] == {
        "prompt_tokens": 2,
        "completion_tokens": 3,
        "total_tokens": 5,
        "prompt_tokens_details": {"cached_tokens": 2},
    }
    assert records[-1] == "data: [DONE]\n\n"


def test_huggingface_fast_incremental_detokenizer_requires_optional_dependencies(monkeypatch):
    original_import = builtins.__import__

    def import_without_transformers(name, *args, **kwargs):
        if name == "transformers":
            raise ImportError("transformers is unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_transformers)

    with pytest.raises(ImportError, match="requires the tokenizers and transformers packages"):
        HuggingFaceFastIncrementalDetokenizer(_Tokenizer(), [])


@pytest.mark.asyncio
async def test_openai_stream_echoes_completion_prompt_before_generated_text():
    stream = AsyncStream(request_id=1, cancel=lambda: None)
    stream.put(
        {
            "partial": {
                "request_id": 1,
                "new_tokens": [1],
                "new_log_probs": [-0.1],
                "new_top_n_logprobs": [{"a": -0.01}],
                "prompt_log_probs": [NEG_INF],
                "prompt_top_n_logprobs": [{"z": -0.04}],
            }
        }
    )
    stream.put(
        {
            "final": {
                "prompt_tokens": [26, 26],
                "generated_tokens": [1],
                "generated_log_probs": [-0.1],
                "generated_top_n_logprobs": [{"a": -0.01}],
                "sampling_params": {"num_tokens_to_generate": 2},
            }
        }
    )
    stream.finish()

    records = [
        record
        async for record in openai_stream(
            [stream],
            _Tokenizer(),
            [_IncrementalDetokenizer()],
            chat=False,
            return_log_probs=True,
            echo_prompts=["zz"],
            prompt_token_ids=[[26, 26]],
        )
    ]
    payloads = [json.loads(record.removeprefix("data: ")) for record in records[:-1]]

    echoed, generated, finished = payloads
    assert echoed["choices"][0]["text"] == "zz"
    assert echoed["choices"][0]["logprobs"] == {
        "tokens": ["z", "z"],
        "token_logprobs": [None, JSON_SAFE_LOGPROB_FLOOR],
        "top_logprobs": [None, {"z": -0.04}],
        "text_offset": [0, 1],
    }
    assert generated["choices"][0]["text"] == "a"
    assert generated["choices"][0]["logprobs"]["text_offset"] == [2]
    assert finished["choices"][0]["finish_reason"] == "stop"
    assert records[-1] == "data: [DONE]\n\n"


@pytest.mark.parametrize("drop,suffix", [(False, "<|im_end|>"), (True, "")], ids=("keep", "drop"))
@pytest.mark.asyncio
async def test_openai_stream_echo_follows_trailing_eos_policy(drop, suffix):
    tokenizer, huggingface_tokenizer = _with_chat_markers(eos_marker="<|im_end|>")
    token_ids = huggingface_tokenizer.encode("a<|im_end|>", add_special_tokens=False)
    stream = AsyncStream(request_id=1, cancel=lambda: None)
    stream.put(
        {"partial": {"request_id": 1, "new_tokens": token_ids, "new_log_probs": [-0.1, -0.2]}}
    )
    stream.put(
        {
            "final": {
                "prompt_tokens": [26, 26],
                "generated_tokens": token_ids,
                "generated_log_probs": [-0.1, -0.2],
                "sampling_params": {"num_tokens_to_generate": 3},
            }
        }
    )
    stream.finish()

    records = [
        record
        async for record in openai_stream(
            [stream],
            _Tokenizer(),
            [HuggingFaceFastIncrementalDetokenizer(tokenizer, [], remove_eos=drop)],
            chat=False,
            return_log_probs=True,
            echo_prompts=["zz"],
            prompt_token_ids=[[26, 26]],
        )
    ]
    payloads = [json.loads(record.removeprefix("data: ")) for record in records[:-1]]

    echoed, generated, *_, finished = payloads
    assert echoed["choices"][0]["text"] == "zz"
    assert generated["choices"][0]["text"] == "a"
    assert generated["choices"][0]["logprobs"]["text_offset"] == [2, 3]
    assert finished["choices"][0]["finish_reason"] == "stop"
    assert "".join(payload["choices"][0]["text"] for payload in payloads[1:-1]) == "a" + suffix
    assert finished["choices"][0]["generated_text"] == "a" + suffix
    assert records[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_openai_stream_surfaces_failed_final_without_success_terminator():
    stream = AsyncStream(request_id=1, cancel=lambda: None)
    stream.put(
        {
            "final": {
                "status": "FAILED",
                "events": [{"type": "ERROR_NONTRANSIENT", "payload": "context length exceeded"}],
            }
        }
    )
    stream.finish()

    records = [
        record
        async for record in openai_stream(
            [stream], _Tokenizer(), [_IncrementalDetokenizer()], chat=True
        )
    ]

    assert records == ['data: {"error": {"message": "context length exceeded"}}\n\n']


@pytest.mark.asyncio
async def test_openai_stream_preserves_chat_top_logprobs_with_parser():
    stream = AsyncStream(request_id=1, cancel=lambda: None)
    stream.put(
        {
            "partial": {
                "request_id": 1,
                "new_tokens": [1],
                "new_log_probs": [-0.1],
                "new_top_n_logprobs": [{"a": NEG_INF}],
            }
        }
    )
    stream.put(
        {
            "final": {
                "prompt_tokens": [9],
                "generated_tokens": [1],
                "generated_log_probs": [-0.1],
                "generated_top_n_logprobs": [{"a": NEG_INF}],
                "sampling_params": {"num_tokens_to_generate": 2},
            }
        }
    )
    stream.finish()
    parser = StreamingChatParser(lambda text, finished=False: (text, {}))

    records = [
        record
        async for record in openai_stream(
            [stream],
            _Tokenizer(),
            [_IncrementalDetokenizer()],
            chat=True,
            return_log_probs=True,
            chat_parsers=[parser],
        )
    ]
    payloads = [json.loads(record.removeprefix("data: ")) for record in records[:-1]]

    role, content, finished = payloads
    assert role["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert content["choices"][0]["delta"] == {"content": "a"}
    assert content["choices"][0]["logprobs"]["content"][0]["top_logprobs"] == [
        {"token": "a", "logprob": JSON_SAFE_LOGPROB_FLOOR, "bytes": [97]}
    ]
    assert finished["choices"][0]["finish_reason"] == "stop"
    assert records[-1] == "data: [DONE]\n\n"


def _chunked_stream(prompt_token_ids, token_ids, interval):
    """An engine stream sending `token_ids` `interval` at a time, and its final reply."""
    log_probs = [-1.0 - i for i in range(len(token_ids))]
    prompt_log_probs = [-0.5] * max(len(prompt_token_ids) - 1, 0)
    stream = AsyncStream(request_id=1, cancel=lambda: None)
    for start in range(0, len(token_ids), interval):
        partial = {
            "request_id": 1,
            "new_tokens": token_ids[start : start + interval],
            "new_log_probs": log_probs[start : start + interval],
            "prompt_log_probs": prompt_log_probs,
        }
        stream.put({"partial": partial})
    result = {
        "prompt_tokens": prompt_token_ids,
        "generated_tokens": token_ids,
        "generated_log_probs": log_probs,
        "prompt_log_probs": prompt_log_probs,
        "sampling_params": {"num_tokens_to_generate": len(token_ids)},
    }
    stream.put({"final": result})
    stream.finish()
    return stream, result


def _streamed_logprobs(records):
    """The `logprobs` blocks the stream's chunks carry, in order."""
    choices = [json.loads(record.removeprefix("data: "))["choices"][0] for record in records[:-1]]
    return [choice["logprobs"] for choice in choices if choice["logprobs"] is not None]


# The detokenizer holds back the first byte token of "é" until the second completes it, and an
# echoed prompt's token strings need not be as long as its text.
@pytest.mark.parametrize("echo", [False, True], ids=("generated", "echo"))
@pytest.mark.parametrize("interval", [1, 2])
@pytest.mark.asyncio
async def test_streamed_text_offsets_match_non_streamed(interval, echo):
    tokenizer = _make_byte_level_fast_tokenizer()
    huggingface_tokenizer = tokenizer._tokenizer.tokenizer
    tokenizer.detokenize = huggingface_tokenizer.decode
    prompt_token_ids = huggingface_tokenizer.encode("café", add_special_tokens=False)
    token_ids = huggingface_tokenizer.encode(" é ok", add_special_tokens=False)
    stream, result = _chunked_stream(prompt_token_ids, token_ids, interval)

    records = [
        record
        async for record in openai_stream(
            [stream],
            tokenizer,
            [HuggingFaceFastIncrementalDetokenizer(tokenizer, prompt_token_ids)],
            chat=False,
            return_log_probs=True,
            echo_prompts=["café"] if echo else None,
            prompt_token_ids=[prompt_token_ids] if echo else None,
        )
    ]

    non_streamed = _completions_logprobs(result, tokenizer, echo)
    keys = ("tokens", "token_logprobs", "text_offset")
    blocks = _streamed_logprobs(records)
    streamed = {key: [value for block in blocks for value in block[key]] for key in keys}
    assert streamed == {key: non_streamed[key] for key in keys}


_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
        },
    }
]


# The parser holds back reasoning markers (no delta) and a tool call's text (tool_calls deltas).
@pytest.mark.parametrize(
    "text,parse,markers",
    [
        ("<think>x</think>y", DeepSeekR1ReasoningParser.parse, ()),
        (
            "ok<tool_call><function=f><parameter=a>\n1\n</parameter></function></tool_call>",
            lambda text, finished=False: Qwen3CoderToolParser.parse(
                text, tools=_TOOLS, finished=finished
            ),
            Qwen3CoderToolParser.streaming_markers,
        ),
    ],
    ids=("reasoning", "tool-call"),
)
@pytest.mark.asyncio
async def test_streamed_chat_logprobs_cover_parser_held_tokens(text, parse, markers):
    tokenizer, huggingface_tokenizer = _with_chat_markers()
    tokenizer.detokenize = huggingface_tokenizer.decode
    token_ids = huggingface_tokenizer.encode(text, add_special_tokens=False)
    stream, result = _chunked_stream([], token_ids, interval=1)

    records = [
        record
        async for record in openai_stream(
            [stream],
            tokenizer,
            [HuggingFaceFastIncrementalDetokenizer(tokenizer, [])],
            chat=True,
            return_log_probs=True,
            chat_parsers=[StreamingChatParser(parse, marker_prefixes=markers)],
        )
    ]

    streamed = [entry for block in _streamed_logprobs(records) for entry in block["content"]]
    assert streamed == _chat_logprobs_content(result, tokenizer)


def test_streaming_chat_parser_emits_structured_stable_tool_call_deltas():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]

    def parse(text, finished=False):
        return Qwen3CoderToolParser.parse(text, tools=tools, finished=finished)

    parser = StreamingChatParser(parse, marker_prefixes=Qwen3CoderToolParser.streaming_markers)
    model_output = (
        "Checking. <tool_call><function=get_weather>"
        "<parameter=city>\nSF\n</parameter></function></tool_call>"
    )
    deltas = []
    for end in range(1, len(model_output) + 1):
        deltas.extend(parser.parse(model_output[:end]))
    deltas.extend(parser.parse(model_output, finished=True))

    assert "".join(delta.get("content", "") for delta in deltas) == "Checking. "
    tool_deltas = [tool_call for delta in deltas for tool_call in delta.get("tool_calls", [])]
    name_deltas = [
        tool_call
        for tool_call in tool_deltas
        if tool_call.get("function", {}).get("name") is not None
    ]
    assert len(name_deltas) == 1
    assert name_deltas[0]["index"] == 0
    assert name_deltas[0]["type"] == "function"
    assert name_deltas[0]["id"].startswith("call_")
    assert name_deltas[0]["function"] == {"name": "get_weather"}

    argument_text = "".join(
        tool_call.get("function", {}).get("arguments", "") for tool_call in tool_deltas
    )
    assert json.loads(argument_text) == {"city": "SF"}
    assert all(tool_call["index"] == 0 for tool_call in tool_deltas)
    assert (
        parser.finish_reason(
            {"generated_tokens": [1], "sampling_params": {"num_tokens_to_generate": 2}}
        )
        == "tool_calls"
    )


def test_streaming_chat_parser_handles_single_multi_turn_tool_call_request():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    request_payload = {
        "stream": True,
        "tools": tools,
        "messages": [
            {"role": "user", "content": "What is the weather in SF?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_previous",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_previous", "content": "62 F"},
            {"role": "user", "content": "What about NYC?"},
        ],
    }

    sanitized_messages = _sanitize_messages_for_template(request_payload["messages"])

    assert sanitized_messages[1]["tool_calls"][0]["function"]["arguments"] == {"city": "SF"}
    assert sanitized_messages[2] == {
        "role": "tool",
        "tool_call_id": "call_previous",
        "content": "62 F",
    }
    assert sanitized_messages[3] == {"role": "user", "content": "What about NYC?"}
    assert (
        request_payload["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"city": "SF"}'
    )

    parser = StreamingChatParser(
        lambda text, finished=False: Qwen3CoderToolParser.parse(
            text, tools=tools, finished=finished
        ),
        marker_prefixes=Qwen3CoderToolParser.streaming_markers,
    )
    model_output = (
        "<tool_call><function=get_weather>"
        "<parameter=city>\nNYC\n</parameter></function></tool_call>"
    )
    deltas = []
    for end in range(1, len(model_output) + 1):
        deltas.extend(parser.parse(model_output[:end]))
    deltas.extend(parser.parse(model_output, finished=True))

    tool_deltas = [tool_call for delta in deltas for tool_call in delta.get("tool_calls", [])]
    assert (
        sum(tool_call.get("function", {}).get("name") == "get_weather" for tool_call in tool_deltas)
        == 1
    )
    tool_call_ids = [tool_call["id"] for tool_call in tool_deltas if "id" in tool_call]
    assert len(tool_call_ids) == 1
    assert tool_call_ids[0].startswith("call_")
    assert all(tool_call["index"] == 0 for tool_call in tool_deltas)
    argument_text = "".join(
        tool_call.get("function", {}).get("arguments", "") for tool_call in tool_deltas
    )
    assert json.loads(argument_text) == {"city": "NYC"}
    assert (
        parser.finish_reason(
            {"generated_tokens": [1], "sampling_params": {"num_tokens_to_generate": 2}}
        )
        == "tool_calls"
    )


# ByteFallback: a prompt ending in the byte pieces of é, then 中 cut to its first byte.
@pytest.mark.parametrize("prompt,text", [("", "😀 café"), ("say hé", "中"), ("say hé", "中 world")])
def test_huggingface_fast_incremental_detokenizer_preserves_utf8_boundaries(prompt, text):
    tokenizer = _make_byte_level_fast_tokenizer(byte_fallback=bool(prompt))
    huggingface_tokenizer = tokenizer._tokenizer.tokenizer
    prompt_token_ids = huggingface_tokenizer.encode(prompt, add_special_tokens=False)
    token_ids = huggingface_tokenizer.encode(text, add_special_tokens=False)
    del token_ids[1 : 3 if prompt else 1]
    detokenizer = HuggingFaceFastIncrementalDetokenizer(tokenizer, prompt_token_ids)

    streamed_text = "".join(detokenizer.update([token_id]) for token_id in token_ids)
    streamed_text += detokenizer.finish()

    assert streamed_text == huggingface_tokenizer.decode(token_ids, skip_special_tokens=False)
    assert streamed_text == detokenize_generated_tokens(tokenizer, prompt_token_ids, token_ids)
    assert detokenizer.text == streamed_text
    assert detokenizer.text_length == len(streamed_text)


# ByteFallback byte runs. With a Llama-style decoder and an all-byte prompt, a cut 中 breaks the
# decoder's prefix before "▁world". And a withheld literal U+FFFD follows a context of the last 8
# byte pieces, which starts inside the first 中.
@pytest.mark.parametrize(
    "metaspace,prompt,pieces,text",
    [(True, "中中中中", ["<0xE4>", "▁world"], "� world"), (False, "", None, "中中中�")],
    ids=("restart-after-all-byte-context", "context-cut-inside-character"),
)
def test_byte_runs_decode_as_they_read_after_their_context(metaspace, prompt, pieces, text):
    tokenizer = _make_byte_level_fast_tokenizer(byte_fallback=True, metaspace=metaspace)
    huggingface_tokenizer = tokenizer._tokenizer.tokenizer
    prompt_token_ids = huggingface_tokenizer.encode(prompt, add_special_tokens=False)
    token_ids = huggingface_tokenizer.convert_tokens_to_ids(pieces or [])
    token_ids = token_ids or huggingface_tokenizer.encode(text, add_special_tokens=False)
    detokenizer = HuggingFaceFastIncrementalDetokenizer(tokenizer, prompt_token_ids)

    streamed_text = "".join(detokenizer.update([token_id]) for token_id in token_ids)
    streamed_text += detokenizer.finish()

    assert streamed_text == text
    assert detokenize_generated_tokens(tokenizer, prompt_token_ids, token_ids) == text


@pytest.mark.parametrize(
    "prompt,cut", [("say hello", None), ("say hello\ufffd", None), ("say hé", -1)]
)
def test_huggingface_fast_incremental_detokenizer_uses_prompt_context(prompt, cut):
    tokenizer = _make_byte_level_fast_tokenizer()
    huggingface_tokenizer = tokenizer._tokenizer.tokenizer
    prompt_token_ids = huggingface_tokenizer.encode(prompt, add_special_tokens=False)[:cut]
    generated_token_ids = huggingface_tokenizer.encode(" world", add_special_tokens=False)
    detokenizer = HuggingFaceFastIncrementalDetokenizer(tokenizer, prompt_token_ids)

    streamed_text = "".join(detokenizer.update([token_id]) for token_id in generated_token_ids)
    full_text = huggingface_tokenizer.decode(
        prompt_token_ids + generated_token_ids, skip_special_tokens=False
    )
    prompt_text = huggingface_tokenizer.decode(prompt_token_ids, skip_special_tokens=False)

    assert full_text.startswith(prompt_text)
    assert streamed_text == full_text[len(prompt_text) :]


def _make_wordpiece_fast_tokenizer():
    """A WordPiece tokenizer, whose decoder puts a space before each word but the first."""
    backend = Tokenizer(models.WordPiece(vocab={"[UNK]": 0, "hello": 1, "world": 2}))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.decoder = decoders.WordPiece(prefix="##", cleanup=False)
    huggingface_tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    return SimpleNamespace(
        _tokenizer=SimpleNamespace(tokenizer=huggingface_tokenizer, include_special_tokens=True),
        detokenize=huggingface_tokenizer.decode,
    )


def test_completed_generation_uses_streaming_prompt_context():
    tokenizer = _make_wordpiece_fast_tokenizer()
    huggingface_tokenizer = tokenizer._tokenizer.tokenizer

    text = detokenize_generated_tokens(tokenizer, [1], [2])

    assert huggingface_tokenizer.decode([2]) == "world"
    assert text == " world"


def test_huggingface_fast_incremental_detokenizer_skips_special_tokens():
    tokenizer = _make_byte_level_fast_tokenizer()
    huggingface_tokenizer = tokenizer._tokenizer.tokenizer
    huggingface_tokenizer.add_special_tokens({"additional_special_tokens": ["<special>"]})
    token_ids = huggingface_tokenizer.encode("a<special>b", add_special_tokens=False)
    detokenizer = HuggingFaceFastIncrementalDetokenizer(tokenizer, [])

    streamed_text = "".join(detokenizer.update([token_id]) for token_id in token_ids)

    assert streamed_text == huggingface_tokenizer.decode(token_ids, skip_special_tokens=True)
    assert streamed_text == "ab"


def _with_chat_markers(eos_marker=None, *, tokenizer=None):
    """A tokenizer, byte-level by default, whose chat markers are added tokens flagged `special`
    but kept out of the special-tokens map, as in chat tokenizers that mark reasoning and tool
    calls."""
    from tokenizers import AddedToken

    tokenizer = tokenizer or _make_byte_level_fast_tokenizer()
    huggingface_tokenizer = tokenizer._tokenizer.tokenizer
    markers = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>"]
    huggingface_tokenizer.add_tokens([AddedToken(marker, special=True) for marker in markers])
    if eos_marker is not None:
        tokenizer.eod = huggingface_tokenizer.convert_tokens_to_ids(eos_marker)
    return tokenizer, huggingface_tokenizer


def _non_streaming_text(huggingface_tokenizer, token_ids):
    """What the non-streaming response decodes: the special-tokens map is removed, nothing else."""
    tokens = huggingface_tokenizer.convert_ids_to_tokens(token_ids)
    kept = [token for token in tokens if token not in huggingface_tokenizer.all_special_tokens]
    return huggingface_tokenizer.convert_tokens_to_string(kept)


def test_huggingface_fast_incremental_detokenizer_keeps_chat_markers():
    tokenizer, huggingface_tokenizer = _with_chat_markers()
    text = "<think>plan</think>answer<tool_call>call</tool_call>"
    token_ids = huggingface_tokenizer.encode(text, add_special_tokens=False)
    detokenizer = HuggingFaceFastIncrementalDetokenizer(tokenizer, [])

    streamed_text = "".join(detokenizer.update([token_id]) for token_id in token_ids)

    # The reasoning and tool parsers see their markers, as they do without streaming.
    assert streamed_text == text
    assert streamed_text == _non_streaming_text(huggingface_tokenizer, token_ids)


def test_huggingface_fast_incremental_detokenizer_drops_eos_and_special_map_tokens():
    tokenizer, huggingface_tokenizer = _with_chat_markers(eos_marker="<|im_end|>")
    huggingface_tokenizer.add_special_tokens({"additional_special_tokens": ["<special>"]})
    token_ids = huggingface_tokenizer.encode(
        "<think>x</think>a<special>b<|im_end|>", add_special_tokens=False
    )
    prompt_ids = huggingface_tokenizer.encode("<special>hi<|im_end|>", add_special_tokens=False)
    detokenizer = HuggingFaceFastIncrementalDetokenizer(tokenizer, prompt_ids)

    streamed_text = "".join(detokenizer.update([token_id]) for token_id in token_ids)

    assert streamed_text == "<think>x</think>ab"


@pytest.mark.parametrize("eos_in_map", [False, True])
@pytest.mark.parametrize("remove_eos,cut", [(False, None), (True, None), (False, -1), (True, -1)])
def test_huggingface_fast_incremental_detokenizer_matches_trailing_eos_policy(
    remove_eos, cut, eos_in_map
):
    tokenizer, huggingface_tokenizer = _with_chat_markers(eos_marker="<|im_end|>")
    huggingface_tokenizer.add_special_tokens({"additional_special_tokens": ["<special>"]})
    huggingface_tokenizer.add_special_tokens({"eos_token": "<|im_end|>"} if eos_in_map else {})
    token_ids = huggingface_tokenizer.encode("a<special><|im_end|>bé", add_special_tokens=False)
    token_ids = token_ids[:cut] + [tokenizer.eod]  # cut=-1 ends inside "é"
    detokenizer = HuggingFaceFastIncrementalDetokenizer(tokenizer, [], remove_eos=remove_eos)

    held_text = detokenizer.update(token_ids[:3])  # The next offset counts the held EOS.
    assert detokenizer.text_length == len(_non_streaming_text(huggingface_tokenizer, token_ids[:3]))
    streamed_text = held_text + detokenizer.update(token_ids[3:]) + detokenizer.finish()
    expected_tokens = token_ids[:-1] if remove_eos else token_ids

    assert streamed_text == _non_streaming_text(huggingface_tokenizer, expected_tokens)


@pytest.mark.parametrize("remove_eos", [True, False])
def test_eos_before_a_filtered_special_token_is_not_trailing(remove_eos):
    tokenizer, huggingface_tokenizer = _with_chat_markers(eos_marker="<|im_end|>")
    huggingface_tokenizer.add_special_tokens({"additional_special_tokens": ["<special>"]})
    token_ids = huggingface_tokenizer.encode("a<|im_end|><special>", add_special_tokens=False)
    detokenizer = HuggingFaceFastIncrementalDetokenizer(tokenizer, [], remove_eos=remove_eos)

    streamed_text = "".join(detokenizer.update([token_id]) for token_id in token_ids)
    streamed_text += detokenizer.finish()

    assert streamed_text == "a<|im_end|>"
    completed_text = detokenize_generated_tokens(tokenizer, [], token_ids, remove_eos=remove_eos)
    assert completed_text == streamed_text


# With ignore_eos, generation goes on past EOS ids outside the special-tokens map, which the
# detokenizer holds; the stream reads `text_length` for the next offset before every update.
def test_held_eos_offset_keeps_its_spacing():
    wordpiece = _make_wordpiece_fast_tokenizer()
    tokenizer, _ = _with_chat_markers(eos_marker="<|im_end|>", tokenizer=wordpiece)
    detokenizer = HuggingFaceFastIncrementalDetokenizer(tokenizer, [])

    offsets = []
    for token_id in [1, tokenizer.eod, 2]:  # hello, <|im_end|>, world
        offsets.append(detokenizer.text_length)
        detokenizer.update([token_id])

    assert detokenizer.text == "hello <|im_end|> world"
    assert offsets == [0, len("hello"), len("hello <|im_end|>")]


def test_held_eos_offset_costs_bounded_work_per_token():
    tokenizer, _ = _with_chat_markers(eos_marker="<|im_end|>")
    detokenizer = HuggingFaceFastIncrementalDetokenizer(tokenizer, [])
    native_tokenizer, decoded_lengths = detokenizer._native_tokenizer, []

    def decode(token_ids, **kwargs):
        decoded_lengths.append(len(token_ids))
        return native_tokenizer.decode(token_ids, **kwargs)

    detokenizer._native_tokenizer = SimpleNamespace(
        decode=decode, id_to_token=native_tokenizer.id_to_token
    )
    work = []
    for count in range(1, 65):
        decoded_before = sum(decoded_lengths)
        detokenizer.update([tokenizer.eod])
        assert detokenizer.text_length == count * len("<|im_end|>")
        work.append(sum(decoded_lengths) - decoded_before)

    assert len(set(work[16:])) == 1  # The work per held id stops growing with the run.


def test_incremental_detokenizer_rejects_unsupported_tokenizer():
    with pytest.raises(
        ValueError, match="Streaming is currently supported only for Hugging Face fast tokenizers"
    ):
        HuggingFaceFastIncrementalDetokenizer(_Tokenizer(), [])


@pytest.mark.parametrize(
    "raw_kwargs,expected",
    [
        # A caller-supplied Jinja template must never survive sanitization: the
        # server renders it synchronously, so an expensive one (nested range(),
        # unbounded string multiplication) would pin the worker's event loop.
        (
            {
                "chat_template": (
                    "{% for _ in range(100000) %}{% for _ in range(100000) %}"
                    "{% endfor %}{% endfor %}"
                )
            },
            {},
        ),
        (
            {"chat_template": "{{ 'a' * 100000000 }}", "enable_thinking": False},
            {"enable_thinking": False},
        ),
        # Documented, template-consumed flags stay untouched.
        (
            {"enable_thinking": True, "force_nonempty_content": True},
            {"enable_thinking": True, "force_nonempty_content": True},
        ),
        ({}, {}),
        # Malformed bodies degrade to "no kwargs" rather than raising.
        (None, {}),
        ("chat_template", {}),
        ([{"chat_template": "x"}], {}),
    ],
)
def test_sanitize_chat_template_kwargs_strips_request_supplied_template(raw_kwargs, expected):
    assert _sanitize_chat_template_kwargs(raw_kwargs) == expected


def test_sanitize_chat_template_kwargs_does_not_mutate_caller_payload():
    raw_kwargs = {"chat_template": "{{ 'x' }}", "enable_thinking": False}

    sanitized = _sanitize_chat_template_kwargs(raw_kwargs)

    assert sanitized == {"enable_thinking": False}
    assert raw_kwargs["chat_template"] == "{{ 'x' }}"


def test_json_safe_helpers_clamp_only_non_finite():
    floor = JSON_SAFE_LOGPROB_FLOOR
    for value, expected in [
        (NEG_INF, floor),
        (float("inf"), floor),
        (float("nan"), floor),
        (0.0, 0.0),
        (-0.25, -0.25),
        # Values below the floor are already finite; they are not clamped.
        (floor - 1.0, floor - 1.0),
    ]:
        assert json_safe_logprob(value) == expected
    assert json_safe_logprobs([-0.5, NEG_INF]) == [-0.5, floor]
    assert json_safe_top_n_logprobs([{"a": -0.5, "b": NEG_INF}, None]) == [
        {"a": -0.5, "b": floor},
        None,
    ]
    # The hazard being guarded against: orjson encodes non-finite floats as null.
    orjson = pytest.importorskip("orjson")
    assert orjson.dumps(NEG_INF) == b"null"
    assert orjson.loads(orjson.dumps(json_safe_logprob(NEG_INF))) == floor


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["stop", "length"])
async def test_stream_preserves_engine_finish_reason_at_budget(reason):
    stream = AsyncStream(request_id=1, cancel=lambda: None)
    stream.put(
        {
            "final": {
                "prompt_tokens": [9],
                "generated_tokens": [1, 2],
                "generated_log_probs": [-0.1, -0.2],
                "finish_reason": reason,
                "sampling_params": {"num_tokens_to_generate": 2},
            }
        }
    )
    stream.finish()
    records = [
        record
        async for record in openai_stream(
            [stream], _Tokenizer(), [_IncrementalDetokenizer()], chat=False, return_log_probs=False
        )
    ]
    payloads = [json.loads(record.removeprefix("data: ")) for record in records[:-1]]
    assert payloads[-1]["choices"][0]["finish_reason"] == reason
