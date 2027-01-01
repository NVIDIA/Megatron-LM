# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Parity tests for the `<think>`/`</think>` reasoning parsers.

Ground truth for `NemotronV3ReasoningParser` is derived from vLLM's actual
implementation:

- Base extraction: `BaseThinkingReasoningParser.extract_reasoning` in
  `vllm/reasoning/basic_parsers.py` (used unmodified by `DeepSeekR1ReasoningParser`
  for non-streaming extraction). Notably `final_content = content or None`, so an
  empty string after a closing `</think>` collapses to `None`, same as a missing
  closing tag entirely.
- Override: `SuperV3ReasoningParser`/`UltraV3ReasoningParser.extract_reasoning` in
  `super_v3_reasoning_parser.py`/`ultra_v3_reasoning_parser.py` (from
  huggingface.co/nvidia/NVIDIA-Nemotron-3-{Super,Ultra}-*), which swaps all text
  into content when `final_content is None` and either `enable_thinking is False`
  or `force_nonempty_content is True`.

"""

import json
import time

import pytest

from megatron.core.tokenizers.text.parsers import PARSER_MAPPING
from megatron.core.tokenizers.text.parsers.deepseek_r1_reasoning_parser import (
    DeepSeekR1ReasoningParser,
)
from megatron.core.tokenizers.text.parsers.nemotron_v3_reasoning_parser import (
    NemotronV3ReasoningParser,
)
from megatron.core.tokenizers.text.parsers.qwen3_coder_tool_parser import (
    Qwen3CoderToolParser,
    _Qwen3CoderToolParser,
)

# (text, kwargs, expected_content, expected_info)
# `kwargs` is expanded into `parse(text, **kwargs)`; the override flags reach the
# parser inside `chat_template_kwargs`, exactly as the chat-completions endpoint
# forwards them from the request.
NEMOTRON_V3_CASES = [
    # No chat_template_kwargs override: behaves exactly like DeepSeekR1ReasoningParser.
    ("<think>hello", {}, "", {"reasoning": "hello"}),
    ("<think>hello</think>world", {}, "world", {"reasoning": "hello"}),
    # Closing tag present but nothing follows it: vLLM's `content or None` treats
    # this the same as a missing closing tag, so it is empty here too.
    ("<think>hello</think>", {}, "", {"reasoning": "hello"}),
    # No `<think>` tag at all: vLLM assumes the whole string is reasoning.
    ("just an answer", {}, "", {"reasoning": "just an answer"}),
    # enable_thinking=False surfaces would-be-empty content as the reasoning text,
    # for both the "unterminated" and "closes with nothing following" cases.
    ("<think>hello", {"chat_template_kwargs": {"enable_thinking": False}}, "hello", {}),
    ("<think>hello</think>", {"chat_template_kwargs": {"enable_thinking": False}}, "hello", {}),
    # force_nonempty_content=True has the same effect as enable_thinking=False.
    (
        "<think>hello</think>",
        {"chat_template_kwargs": {"force_nonempty_content": True}},
        "hello",
        {},
    ),
    ("<think>hello", {"chat_template_kwargs": {"force_nonempty_content": True}}, "hello", {}),
    # The override only fires when there would otherwise be no content.
    (
        "<think>hello</think>world",
        {"chat_template_kwargs": {"enable_thinking": False}},
        "world",
        {"reasoning": "hello"},
    ),
    # Text preceding `<think>` is discarded, override still applies past it.
    (
        "prefix<think>hello</think>",
        {"chat_template_kwargs": {"enable_thinking": False}},
        "hello",
        {},
    ),
    # enable_thinking=True (or omitted) must not trigger the override.
    (
        "<think>hello</think>",
        {"chat_template_kwargs": {"enable_thinking": True}},
        "",
        {"reasoning": "hello"},
    ),
]


@pytest.mark.parametrize("text,kwargs,expected_content,expected_info", NEMOTRON_V3_CASES)
def test_nemotron_v3_reasoning_parser_matches_vllm(text, kwargs, expected_content, expected_info):
    content, info = NemotronV3ReasoningParser.parse(text, **kwargs)
    assert content == expected_content
    assert info == expected_info


@pytest.mark.parametrize(
    "text", ["<think>hello", "<think>hello</think>world", "<think>hello</think>", "just an answer"]
)
def test_nemotron_v3_reasoning_parser_without_override_matches_deepseek_r1(text):
    """With no `enable_thinking`/`force_nonempty_content` kwargs, the Nemotron 3
    parser must be observably identical to the DeepSeek R1 parser it extends."""
    assert NemotronV3ReasoningParser.parse(text) == DeepSeekR1ReasoningParser.parse(text)


def test_parser_mapping_registers_nemotron_v3_reasoning():
    """Super and Ultra share identical reasoning-extraction logic upstream, so
    both models are served by a single consolidated parser and registry key."""
    assert PARSER_MAPPING["nemotron-v3-reasoning"] is NemotronV3ReasoningParser


def test_tool_call_marker_implicitly_ends_reasoning_for_combined_parser():
    tool_text = (
        "<tool_call><function=bash><parameter=command>echo hi</parameter>" "</function></tool_call>"
    )
    model_output = f"I should inspect this first.\n{tool_text}"
    tool_parser = PARSER_MAPPING["qwen3-coder-tool-combined"]

    content, reasoning_info = DeepSeekR1ReasoningParser.parse(
        model_output, implicit_reasoning_end_markers=tool_parser.implicit_reasoning_end_markers
    )
    parsed_content, tool_info = tool_parser.parse(
        content,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                },
            }
        ],
    )

    assert reasoning_info == {"reasoning": "I should inspect this first.\n"}
    assert parsed_content is None
    assert tool_info["tool_calls"][0]["function"] == {
        "name": "bash",
        "arguments": '{"command": "echo hi"}',
    }


def test_tool_call_marker_does_not_end_reasoning_unless_configured():
    model_output = "reasoning<tool_call>not enabled</tool_call>"

    assert DeepSeekR1ReasoningParser.parse(model_output) == ("", {"reasoning": model_output})


# With `enable_thinking=False`, chat templates such as Qwen3's end the prompt with a closed,
# empty reasoning block (`<think>\n\n</think>\n\n`), so a reply with neither tag is the answer.
THINKING_DISABLED = {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.mark.parametrize("text", ["2", ""])
def test_deepseek_r1_thinking_disabled_untagged_reply_is_content(text):
    assert DeepSeekR1ReasoningParser.parse(text, **THINKING_DISABLED) == (text, {})


@pytest.mark.parametrize("parser", [DeepSeekR1ReasoningParser, NemotronV3ReasoningParser])
def test_thinking_disabled_text_before_tool_call_is_content(parser):
    """With no reasoning to end, `<tool_call>` leaves the text before it as content."""
    model_output = "Let me check.\n<tool_call>"

    assert parser.parse(
        model_output, implicit_reasoning_end_markers=("<tool_call>",), **THINKING_DISABLED
    ) == (model_output, {})


@pytest.mark.parametrize(
    "text,kwargs,expected",
    [
        # A tag means the model reasoned anyway (e.g. its template ignores the flag): split it.
        ("<think>r</think>a", THINKING_DISABLED, ("a", {"reasoning": "r"})),
        ("r</think>a", THINKING_DISABLED, ("a", {"reasoning": "r"})),
        ("<think>r", THINKING_DISABLED, ("", {"reasoning": "r"})),
        # Thinking enabled or unspecified: an untagged reply is still unterminated reasoning.
        ("2", {"chat_template_kwargs": {"enable_thinking": True}}, ("", {"reasoning": "2"})),
        ("2", {"chat_template_kwargs": {}}, ("", {"reasoning": "2"})),
        ("2", {}, ("", {"reasoning": "2"})),
    ],
)
def test_deepseek_r1_tagged_or_thinking_enabled_reply_keeps_reasoning(text, kwargs, expected):
    assert DeepSeekR1ReasoningParser.parse(text, **kwargs) == expected


# ---------------------------------------------------------------------------
# Qwen3-Coder tool parser: argument coercion
# ---------------------------------------------------------------------------
# Expected values here are what vLLM 0.25.1 actually returned when the same
# inputs were run through it (`tool_parser: qwen3_coder`, which resolves to
# Qwen3EngineToolParser -> Qwen3ParserToolAdapter -> the ParserEngine in
# vllm/parser/qwen3.py), not values derived from reading the source.
#
# The engine strips each value in `_qwen3_arg_converter` and then applies
# `coerce_to_schema_type` from vllm/tool_parsers/utils.py, which tries the
# property's declared types in the order
# null > integer > number > boolean > object > array > string and falls back to
# a plain JSON parse, then to the raw string.

COERCION_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "t",
            "parameters": {
                "properties": {
                    "s": {"type": "string"},
                    "i": {"type": "integer"},
                    "n": {"type": "number"},
                    "b": {"type": "boolean"},
                    "o": {"type": "object"},
                    "maybe": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                    "choice": {"enum": ["a", "b", None]},
                }
            },
        },
    }
]


def coerce(param, value):
    """Run one parameter through the tool parser and return its argument value."""
    text = (
        f"<tool_call>\n<function=t>\n<parameter={param}>\n{value}\n"
        "</parameter>\n</function>\n</tool_call>"
    )
    info = _Qwen3CoderToolParser().extract_tool_calls(text, tools=COERCION_TOOLS)
    return json.loads(info["tool_calls"][0]["function"]["arguments"])[param]


@pytest.mark.parametrize(
    "param,value,expected",
    [
        # A "null" literal only becomes JSON null where the property admits
        # null. For a string property the model meant the four characters.
        ("s", "null", "null"),
        ("s", "NULL", "NULL"),
        ("maybe", "null", None),
        ("choice", "null", None),
        # An unconvertible boolean falls through to the raw string rather than
        # silently degenerating to False.
        ("b", "yes", "yes"),
        ("b", "true", True),
        ("b", "1", True),
        ("b", "0", False),
        # int() fails on "42.7", so the JSON fallback supplies the number.
        ("i", "42.7", 42.7),
        ("i", "7", 7),
        ("i", "abc", "abc"),
        # Values are stripped before coercion.
        ("i", "  7  ", 7),
        ("s", "   spaced   ", "spaced"),
        # A whole float collapses to an int.
        ("n", "5.0", 5),
        ("n", "2.5", 2.5),
        ("o", '{"a": 1}', {"a": 1}),
        ("maybe", '{"k": "v"}', {"k": "v"}),
    ],
)
def test_qwen3_coder_coercion_matches_vllm(param, value, expected):
    assert coerce(param, value) == expected


def test_qwen3_coder_arguments_are_always_valid_json():
    """inf/nan cannot be serialized as JSON, so such values stay strings.

    vllm/tool_parsers/utils.py guards this with _is_json_finite for the same
    reason: json.dumps(inf) emits `Infinity`, which no JSON reader accepts.
    """
    for value in ("NaN", "Infinity", "-Infinity", "1e400"):
        for param in ("n", "i", "o"):
            text = (
                f"<tool_call>\n<function=t>\n<parameter={param}>\n{value}\n"
                "</parameter>\n</function>\n</tool_call>"
            )
            info = _Qwen3CoderToolParser().extract_tool_calls(text, tools=COERCION_TOOLS)
            raw = info["tool_calls"][0]["function"]["arguments"]

            def _bare(constant):
                raise AssertionError(f"emitted bare {constant} in {raw}")

            json.loads(raw, parse_constant=_bare)


# ---------------------------------------------------------------------------
# Qwen3-Coder tool parser: grammar parity
# ---------------------------------------------------------------------------
# Coercion parity (above) left the surrounding grammar untouched. These cases
# cover the shapes where the two grammars visibly disagreed; every expectation
# is what vLLM 0.25.1 actually returned for the same input, measured by running
# both stacks over a shared corpus in one process.
#
# The reference implementation is vllm/parser/qwen3.py:
#
#     _PARAM_RE = r"<\s*parameter\s*=\s*([^>]*)>(.*?)"
#                 r"(?:<\s*/\s*parameter\s*>|(?=<\s*parameter\s*=))"
#     params[name] = value.strip()      # the NAME is deliberately not stripped

GRAMMAR_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {"properties": {"a": {"type": "string"}, "b": {"type": "integer"}}},
        },
    }
]


def call_args(body, tools=GRAMMAR_TOOLS):
    """Parse one tool call and return its arguments dict (None if no call)."""
    info = _Qwen3CoderToolParser().extract_tool_calls(body, tools=tools)
    calls = info.get("tool_calls") or []
    if not calls:
        return None
    return json.loads(calls[0]["function"]["arguments"])


@pytest.mark.parametrize(
    "body,expected",
    [
        # Whitespace is permitted anywhere inside the parameter tag. `\s*` after
        # `=` consumes leading whitespace in the name; `[^>]*` keeps trailing
        # whitespace, which vLLM also keeps.
        ("<function=f>\n< parameter = a >x</parameter>\n</function>", {"a ": "x"}),
        ("<function=f>\n<parameter =a>x</parameter>\n</function>", {"a": "x"}),
        ("<function=f>\n<parameter= a>x</parameter>\n</function>", {"a": "x"}),
        ("<function=f>\n<parameter=a >x</parameter>\n</function>", {"a ": "x"}),
        ("<function=f>\n<parameter= a >x</parameter>\n</function>", {"a ": "x"}),
        # ...and inside the closing tag.
        ("<function=f>\n<parameter=a>x</ parameter >\n</function>", {"a": "x"}),
        ("<function=f>\n<parameter=a>x</parameter >\n</function>", {"a": "x"}),
        # A parameter is only recognised when closed by </parameter> or followed
        # by another <parameter=>. An unclosed one is dropped, not salvaged.
        ("<function=f>\n<parameter=a>x\n</function>", {}),
        ("<function=f>\n<parameter=a>x\n<parameter=b>7\n</function>", {"a": "x"}),
    ],
)
def test_qwen3_coder_parameter_grammar_matches_vllm(body, expected):
    assert call_args(f"<tool_call>\n{body}\n</tool_call>") == expected


def test_qwen3_coder_tool_call_end_inside_value_does_not_terminate_the_call():
    """A </tool_call> written inside a parameter value belongs to the value.

    vLLM's engine tracks that it is inside a parameter; matching that here means
    consuming complete <parameter>...</parameter> blocks atomically.
    """
    body = (
        "<tool_call>\n<function=f>\n"
        "<parameter=a>see </tool_call> here</parameter>\n"
        "</function>\n</tool_call>"
    )
    assert call_args(body) == {"a": "see </tool_call> here"}


@pytest.mark.parametrize(
    "text,expected_name",
    [
        # Generation stopped before the function tag closed. vLLM still emits a
        # call named after the remaining text; dropping it instead left
        # "<tool_call>" in the post-parse content, which NeMo-Gym scores as
        # is_invalid_tool_call and converts into a -5.0 advantage.
        ("<tool_call>\n<function=f", "f"),
        ("text mentioning <function= but never closing", "but never closing"),
    ],
)
def test_qwen3_coder_truncated_function_tag_still_yields_a_call(text, expected_name):
    info = _Qwen3CoderToolParser().extract_tool_calls(text, tools=GRAMMAR_TOOLS)
    calls = info.get("tool_calls") or []
    assert [c["function"]["name"] for c in calls] == [expected_name]
    assert "<tool_call>" not in (info.get("content") or "")


def test_qwen3_coder_truncated_tool_call_without_function_yields_nothing():
    """`<tool_call>` with no `<function=` is not a call in either engine."""
    info = _Qwen3CoderToolParser().extract_tool_calls("<tool_call>\n", tools=GRAMMAR_TOOLS)
    assert not (info.get("tool_calls") or [])


def _unclosed_call(n_parameters: int) -> str:
    """`<tool_call><function=f>` plus N closed parameter blocks, deliberately
    missing the closing `</tool_call>` -- the shape that made a regex-based
    implementation backtrack exponentially: with no `</tool_call>` to match,
    it tried every way to partition the input between its parameter-block and
    plain-character alternatives before giving up.
    """
    body = "<tool_call><function=f>"
    for i in range(n_parameters):
        body += f"<parameter=a{i}>x</parameter>"
    return body


def test_qwen3_coder_unterminated_call_with_many_parameters_is_not_exponential():
    """Regression test for exponential backtracking on an unterminated call.

    20 closed parameter blocks with no closing `</tool_call>` exceeded 3s
    against an earlier regex-based implementation. Streaming hits this shape
    on every chunk before the closing tag arrives, so this has to stay fast,
    not just eventually finish. A generous absolute bound is used rather than
    asserting a precise linear ratio, since CI machines are shared and timing
    noise is real -- but 20 parameters completing anywhere near a second would
    still mean a regression back toward exponential, and this catches that.
    """
    text = _unclosed_call(20)
    start = time.perf_counter()
    _Qwen3CoderToolParser().extract_tool_calls(text, tools=GRAMMAR_TOOLS)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"took {elapsed:.3f}s on 20 parameters"

    # 16x the parameter count should not cost anywhere near 16x the time if
    # the fix is actually linear (let alone the "orders of magnitude worse" a
    # regression to exponential behavior would show).
    larger_text = _unclosed_call(320)
    start = time.perf_counter()
    _Qwen3CoderToolParser().extract_tool_calls(larger_text, tools=GRAMMAR_TOOLS)
    larger_elapsed = time.perf_counter() - start
    assert larger_elapsed < 2.0, f"took {larger_elapsed:.3f}s at 16x the parameter count"


def test_qwen3_coder_never_closing_parameters_in_a_row_is_not_quadratic():
    """A chain of parameters that never close (no `</parameter>` at all, each
    immediately followed by the next `<parameter=`) is a second shape the
    same fix has to handle without blowing up: finding each one's own close
    with an unbounded search would cost O(remaining length) per parameter,
    quadratic overall for a long chain. The search for a parameter's own
    close must stay bounded by the next parameter, not the end of the string.
    """
    text = "<tool_call><function=f>" + "".join(f"<parameter=a{i}>x" for i in range(20000))
    start = time.perf_counter()
    _Qwen3CoderToolParser().extract_tool_calls(text, tools=GRAMMAR_TOOLS)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"took {elapsed:.3f}s on 20000 never-closing parameters"


def test_qwen3_coder_tool_call_end_inside_value_of_abandoned_parameter_does_terminate():
    """The mirror image of `..._does_not_terminate_the_call`: a `</tool_call>`
    written where a parameter WOULD be if it ever closed, but that parameter
    is instead abandoned for another `<parameter=` before it closes, is the
    real terminator -- the parameter that would have "explained it away"
    never actually got recognised. Both cases have to be handled by whatever
    replaces the regex, since a fix that leans too far toward always
    absorbing `</tool_call>` near a `<parameter=` (to fix the first case)
    silently swallows real terminators in this one instead.
    """
    text = "<tool_call><function=f><parameter=a>x</tool_call>tail<parameter=b>y</parameter>"
    info = _Qwen3CoderToolParser().extract_tool_calls(text, tools=GRAMMAR_TOOLS)
    calls = info.get("tool_calls") or []
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "f"
    assert json.loads(calls[0]["function"]["arguments"]) == {}


@pytest.mark.parametrize(
    ("finished", "expect_call"),
    [
        # Generation is genuinely done: the truncated name is all there ever
        # will be, so vLLM parity requires emitting it.
        (True, True),
        # Mid-stream: `<function=get` is not "the model stopped after `get`",
        # it is "`get_weather` has not fully arrived in this chunk yet".
        # The streaming caller emits a tool call's name delta exactly once, on
        # the first non-None name it sees, so firing here would permanently
        # lock in a truncated name once more of the text does arrive.
        (False, False),
    ],
)
def test_qwen3_coder_truncated_function_name_fallback_is_gated_on_finished(finished, expect_call):
    text = "<tool_call>\n<function=get"
    info = Qwen3CoderToolParser.parse(text, tools=GRAMMAR_TOOLS, finished=finished)
    _, metadata = info
    calls = metadata.get("tool_calls") or []
    if expect_call:
        assert [c["function"]["name"] for c in calls] == ["get"]
    else:
        assert calls == []


def test_qwen3_coder_parse_defaults_to_finished():
    """Every non-streaming caller (chat_completions.py's finished-response path,
    completions.py, and any direct one-shot use) calls `.parse()` without a
    `finished` kwarg. The truncated-function-name fallback must still fire for
    them by default -- only the streaming path explicitly opts into
    `finished=False` per chunk.
    """
    text = "<tool_call>\n<function=get"
    _, metadata = Qwen3CoderToolParser.parse(text, tools=GRAMMAR_TOOLS)
    calls = metadata.get("tool_calls") or []
    assert [c["function"]["name"] for c in calls] == ["get"]


def test_strict_tool_parser_keeps_unterminated_reasoning_intact():
    tool_text = (
        "<tool_call><function=bash><parameter=command>echo hi</parameter>" "</function></tool_call>"
    )
    model_output = f"I should inspect this first.\n{tool_text}"
    tool_parser = PARSER_MAPPING["qwen3-coder-tool"]

    assert getattr(tool_parser, "implicit_reasoning_end_markers", ()) == ()

    content, reasoning_info = DeepSeekR1ReasoningParser.parse(
        model_output,
        implicit_reasoning_end_markers=getattr(tool_parser, "implicit_reasoning_end_markers", ()),
    )

    assert content == ""
    assert reasoning_info == {"reasoning": model_output}


def test_parser_mapping_registers_both_qwen3_coder_tool_parsers():
    strict = PARSER_MAPPING["qwen3-coder-tool"]
    combined = PARSER_MAPPING["qwen3-coder-tool-combined"]

    assert issubclass(combined, strict)
    assert combined.implicit_reasoning_end_markers == ("<tool_call>",)
    assert combined.streaming_markers == strict.streaming_markers


@pytest.mark.parametrize("parser", [DeepSeekR1ReasoningParser, NemotronV3ReasoningParser])
@pytest.mark.parametrize("text", ["", "</think>", "<think></think>"])
def test_empty_reasoning_metadata_preserves_parser_result(parser, text):
    assert parser.parse(text) == ("", {"reasoning": ""})


@pytest.mark.parametrize("text", ["", "</think>", "<think></think>"])
@pytest.mark.parametrize("kwargs", [{"enable_thinking": False}, {"force_nonempty_content": True}])
def test_empty_reasoning_explicit_fallback_clears_reasoning_marker(text, kwargs):
    assert NemotronV3ReasoningParser.parse(text, chat_template_kwargs=kwargs) == ("", {})


@pytest.mark.parametrize("parser", [DeepSeekR1ReasoningParser, NemotronV3ReasoningParser])
def test_empty_reasoning_before_final_content_preserves_parser_result(parser):
    assert parser.parse("<think></think>answer") == ("answer", {"reasoning": ""})


@pytest.mark.parametrize("name", ["t", " t", "t ", " t ", "\n\tt\t\n"])
def test_qwen3_coder_normalizes_function_name_before_schema_lookup(name):
    text = (
        f"<tool_call><function={name}><parameter=i>7</parameter>"
        "<parameter=b>false</parameter></function></tool_call>"
    )
    _, metadata = Qwen3CoderToolParser.parse(text, tools=COERCION_TOOLS)
    call = metadata["tool_calls"][0]["function"]
    assert call["name"] == "t"
    assert json.loads(call["arguments"]) == {"i": 7, "b": False}


@pytest.mark.parametrize("name", ["", " ", "\n\t"])
def test_qwen3_coder_does_not_emit_empty_function_name(name):
    text = f"<tool_call><function={name}></function></tool_call>"
    content, metadata = Qwen3CoderToolParser.parse(text, tools=COERCION_TOOLS)
    assert metadata == {}
    assert content == text


@pytest.mark.parametrize("name", [" t", "t ", "\n\tt\t\n"])
@pytest.mark.parametrize("finished", [False, True])
def test_qwen3_coder_truncated_whitespace_name_waits_until_finished(name, finished):
    _, metadata = Qwen3CoderToolParser.parse(
        f"<tool_call><function={name}", tools=COERCION_TOOLS, finished=finished
    )
    if finished:
        call = metadata["tool_calls"][0]["function"]
        assert call == {"name": "t", "arguments": "{}"}
    else:
        assert metadata == {}


def test_qwen3_coder_preserves_unknown_nonempty_function_name():
    _, metadata = Qwen3CoderToolParser.parse(
        "<tool_call><function=unknown><parameter=i>7</parameter></function></tool_call>",
        tools=COERCION_TOOLS,
    )
    assert metadata["tool_calls"][0]["function"] == {"name": "unknown", "arguments": '{"i": "7"}'}
