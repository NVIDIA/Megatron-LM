# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for :mod:`megatron.training.datasets.varlen_dataset`.

These tests cover the schema-detection and message-normalization helpers and
the :class:`VarlenLowLevelDataset` loader. The end-to-end SFTDataset packing
behavior is exercised by the existing SFT test suite; here we focus on the
varlen-specific contracts (auto-detect schema, normalize to messages,
ValueError on unsupported shapes).
"""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

# Import via the public module path so this test gets discovered through the
# regular pytest entry point. The functions under test are pure Python and do
# not require torch.distributed.
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.training.config import DataConfig, DataloaderConfig
from megatron.training.datasets.sft_dataset import (
    IGNORE_INDEX,
    MockSFTDataset,
    MockSFTLowLevelDataset,
)
from megatron.training.datasets.varlen_dataset import (
    ChatTemplateSample,
    MockVarlenDataset,
    VarlenDataset,
    VarlenLowLevelDataset,
    _alpaca_to_messages,
    _ensure_list_field,
    _is_eval_split,
    _looks_like_hf_id,
    _messages_passthrough,
    _raw_text_loader,
    _select_converter,
    _sharegpt_to_messages,
)

# ----------------------------------------------------------------------------
# _looks_like_hf_id heuristic
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path,expected",
    [
        ("Yukang/LongAlpaca-12k", True),
        ("HuggingFaceH4/no_robots", True),
        ("databricks/databricks-dolly-15k", True),
        ("/tmp/foo.jsonl", False),
        ("./local.jsonl", False),
        ("../up.jsonl", False),
        ("singlename", False),
        ("", False),
        (None, False),
    ],
)
def test_looks_like_hf_id(path, expected):
    assert _looks_like_hf_id(path) is expected


# ----------------------------------------------------------------------------
# Schema converters
# ----------------------------------------------------------------------------


def test_alpaca_canonical_with_input():
    out = _alpaca_to_messages(
        {"instruction": "Summarize.", "input": "Long passage", "output": "It says X."}
    )
    assert [m["role"] for m in out] == ["system", "user", "assistant"]
    assert out[1]["content"] == "Summarize.\n\nLong passage"
    assert out[2]["content"] == "It says X."


def test_alpaca_without_input():
    out = _alpaca_to_messages({"instruction": "Hi.", "output": "Hello."})
    assert out[0] == {"role": "system", "content": ""}
    assert out[1]["content"] == "Hi."
    assert out[2]["content"] == "Hello."


@pytest.mark.parametrize(
    "instr_key,out_key",
    [
        ("prompt", "response"),
        ("query", "answer"),
        ("question", "completion"),
        ("instruction", "answer"),
    ],
)
def test_alpaca_field_synonyms(instr_key, out_key):
    out = _alpaca_to_messages({instr_key: "Q?", out_key: "A."})
    assert out[1]["content"] == "Q?"
    assert out[2]["content"] == "A."


def test_dolly_instruction_context_response():
    """Dolly-15k: instruction + context + response, all via synonyms."""
    out = _alpaca_to_messages(
        {
            "instruction": "Who wrote 1984?",
            "context": "1984 was written in 1948.",
            "response": "George Orwell.",
        }
    )
    assert out[1]["content"] == "Who wrote 1984?\n\n1984 was written in 1948."
    assert out[2]["content"] == "George Orwell."


def test_sharegpt_human_gpt():
    out = _sharegpt_to_messages(
        {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]}
    )
    assert [m["role"] for m in out] == ["system", "user", "assistant"]
    assert out[1]["content"] == "hi"


def test_sharegpt_preserves_existing_system_turn():
    out = _sharegpt_to_messages(
        {
            "conversations": [
                {"from": "system", "value": "be terse"},
                {"from": "human", "value": "hi"},
                {"from": "gpt", "value": "hello"},
            ]
        }
    )
    assert [m["role"] for m in out] == ["system", "user", "assistant"]
    assert out[0]["content"] == "be terse"


@pytest.mark.parametrize(
    "speaker,expected_role",
    [
        ("human", "user"),
        ("user", "user"),
        ("gpt", "assistant"),
        ("assistant", "assistant"),
        ("model", "assistant"),
        ("chatgpt", "assistant"),
        ("tool", "tool"),
        ("function", "tool"),
        ("alien", "user"),  # unknown speakers fall back to user
    ],
)
def test_sharegpt_role_map(speaker, expected_role):
    out = _sharegpt_to_messages({"conversations": [{"from": speaker, "value": "x"}]})
    # First entry is the prepended system turn; second is the actual content.
    assert out[1]["role"] == expected_role


def test_messages_passthrough_prepends_system_when_missing():
    sample = _messages_passthrough(
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
    )
    out = sample.messages
    assert [m["role"] for m in out] == ["system", "user", "assistant"]
    assert sample.chat_template_kwargs == {}


def test_messages_passthrough_keeps_existing_system():
    sample = _messages_passthrough(
        {
            "messages": [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
            ]
        }
    )
    out = sample.messages
    assert [m["role"] for m in out] == ["system", "user", "assistant"]
    assert out[0]["content"] == "be terse"


def test_messages_passthrough_preserves_math_v3_template_fields():
    tools = [
        {
            "type": "function",
            "function": {"name": "stateful_python_code_exec", "parameters": {"type": "object"}},
        }
    ]
    sample = _messages_passthrough(
        {
            "tools": tools,
            "messages": [
                {"role": "user", "content": "solve"},
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "I should calculate this.",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "stateful_python_code_exec",
                                "arguments": '{"code":"1 + 1"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "name": "stateful_python_code_exec",
                    "tool_call_id": "call-1",
                    "content": "2",
                },
            ],
        }
    )
    assert sample.chat_template_kwargs == {"tools": tools}
    assert sample.messages[2]["content"] == ""
    assert sample.messages[2]["reasoning_content"] == "I should calculate this."
    assert sample.messages[2]["tool_calls"][0]["function"]["name"] == "stateful_python_code_exec"
    assert sample.messages[3]["name"] == "stateful_python_code_exec"
    assert sample.messages[3]["tool_call_id"] == "call-1"


def test_messages_passthrough_rejects_non_list_tools():
    with pytest.raises(ValueError, match="field 'tools' must be a list"):
        _messages_passthrough(
            {"messages": [{"role": "user", "content": "hi"}], "tools": {"name": "bad"}}
        )


def test_messages_passthrough_decodes_json_encoded_parquet_columns():
    messages = [
        {"role": "user", "content": "solve"},
        {"role": "assistant", "content": "2", "reasoning_content": "1 + 1"},
    ]
    tools = [{"type": "function", "function": {"name": "python"}}]
    sample = _messages_passthrough({"messages": json.dumps(messages), "tools": json.dumps(tools)})
    assert sample.messages == [{"role": "system", "content": ""}, *messages]
    assert sample.chat_template_kwargs == {"tools": tools}


def test_messages_passthrough_decodes_swe_v3_tool_calls():
    tool_calls = [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "execute_bash", "arguments": '{"command":"ls"}'},
        }
    ]
    sample = _messages_passthrough(
        {
            "messages": [
                {"role": "user", "content": "inspect"},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "I should inspect the repository.",
                    "tool_calls": json.dumps(tool_calls),
                },
            ]
        }
    )
    assert sample.messages[2]["tool_calls"] == tool_calls


def test_messages_passthrough_normalizes_opencode_tools_and_results():
    sample = _messages_passthrough(
        {
            "tools": [
                {
                    "id": "shell",
                    "description": "Run a command",
                    "inputSchema": {
                        "jsonSchema": {
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                        }
                    },
                }
            ],
            "messages": [
                {"role": "user", "content": "list files"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "shell", "arguments": '{"command":"ls"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "content": [
                        {
                            "type": "tool-result",
                            "toolCallId": "call-1",
                            "toolName": "shell",
                            "output": {"type": "text", "value": "a.txt"},
                        }
                    ],
                },
            ],
        }
    )
    assert sample.chat_template_kwargs["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "shell",
                "description": "Run a command",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
            },
        }
    ]
    assert sample.messages[3]["content"] == "a.txt"
    assert sample.messages[3]["tool_call_id"] == "call-1"
    assert sample.messages[3]["name"] == "shell"


def test_messages_passthrough_normalizes_legacy_roles_and_function_call():
    sample = _messages_passthrough(
        {
            "messages": [
                {"role": "developer", "content": "Use tools."},
                {"role": "user", "content": "calculate"},
                {
                    "role": "assistant",
                    "content": None,
                    "function_call": {"name": "python", "arguments": '{"code":"1+1"}'},
                },
            ]
        }
    )
    assert [message["role"] for message in sample.messages] == ["system", "user", "assistant"]
    assert sample.messages[2]["tool_calls"] == [
        {"type": "function", "function": {"name": "python", "arguments": '{"code":"1+1"}'}}
    ]


@pytest.mark.parametrize("result_role", ["function", "ipython"])
def test_messages_passthrough_maps_legacy_tool_results_to_tool(result_role):
    sample = _messages_passthrough(
        {
            "messages": [
                {"role": "user", "content": "calculate"},
                {
                    "role": "assistant",
                    "content": None,
                    "function_call": {"name": "python", "arguments": '{"code":"1+1"}'},
                },
                {"role": result_role, "name": "python", "content": "2"},
                {"role": "assistant", "content": "2"},
            ]
        }
    )
    assert [message["role"] for message in sample.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert sample.messages[3]["name"] == "python"


def test_messages_passthrough_drops_arrow_none_placeholders():
    # Arrow pads every message with the fields any message has, set to None.
    padding = {"tool_calls": None, "name": None, "tool_call_id": None}
    tool_call = {"type": "function", "function": {"name": "f", "arguments": "{}"}}
    result = {"type": "tool-result", "toolCallId": "call-1", "toolName": "f", "output": "ok"}
    sample = _messages_passthrough(
        {
            "messages": [
                {"role": "user", "content": "q", **padding},
                {**padding, "role": "assistant", "content": None, "tool_calls": [tool_call]},
                {"role": "tool", "content": [result], **padding},
            ],
            "chat_template_kwargs": {"thinking": True, "unused": None},
        }
    )
    assert set(sample.messages[1]) == {"role", "content"}
    assert sample.messages[2] == {"role": "assistant", "content": "", "tool_calls": [tool_call]}
    # Tool-result metadata now fills the keys Arrow had set to None.
    assert sample.messages[3]["tool_call_id"] == "call-1"
    assert sample.messages[3]["name"] == "f"
    assert sample.chat_template_kwargs == {"thinking": True}


def test_low_level_jsonl_messages_keep_only_present_fields(tmp_path):
    pytest.importorskip("datasets")
    pytest.importorskip("pandas")
    tool_call = {"type": "function", "function": {"name": "f", "arguments": "{}"}}
    path = _write_jsonl(
        tmp_path,
        [
            {
                "messages": [
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": "", "tool_calls": [tool_call]},
                ]
            }
        ],
    )
    sample = VarlenLowLevelDataset(path)[0]
    assert set(sample.messages[1]) == {"role", "content"}
    assert sample.messages[2]["tool_calls"][0]["function"]["name"] == "f"


def test_messages_passthrough_rejects_unknown_role():
    with pytest.raises(ValueError, match="unsupported messages"):
        _messages_passthrough({"messages": [{"role": "narrator", "content": "x"}]})


def test_messages_passthrough_preserves_agentic_chat_template_kwargs():
    sample = _messages_passthrough(
        {
            "messages": [{"role": "user", "content": "search"}],
            "chat_template_kwargs": json.dumps({"thinking": True}),
        }
    )
    assert sample.chat_template_kwargs == {"thinking": True}


def test_ensure_list_field_rejects_invalid_json():
    with pytest.raises(ValueError, match="contains invalid JSON"):
        _ensure_list_field("[broken", "messages")


# ----------------------------------------------------------------------------
# Shape validation: reject multi-modal / non-string content
# ----------------------------------------------------------------------------


def test_messages_rejects_multimodal_list_content():
    with pytest.raises(ValueError, match="unsupported.*type 'image'"):
        _messages_passthrough(
            {"messages": [{"role": "user", "content": [{"type": "image", "url": "x.png"}]}]}
        )


def test_alpaca_rejects_non_string_field():
    with pytest.raises(ValueError, match="must be a string"):
        _alpaca_to_messages({"instruction": ["a", "b"], "output": "x"})


def test_sharegpt_rejects_list_value():
    with pytest.raises(ValueError, match="must be a string"):
        _sharegpt_to_messages({"conversations": [{"from": "human", "value": [1, 2, 3]}]})


# ----------------------------------------------------------------------------
# Pretrain-text schema
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["text", "raw_content", "content"])
def test_raw_text_loader_returns_string(field):
    """Recognized pretraining columns are returned as plain strings (not messages)."""
    out = _raw_text_loader({field: "Once upon a time...", "id": "doc-1"})
    assert isinstance(out, str)
    assert out == "Once upon a time..."


def test_raw_text_loader_handles_empty():
    assert _raw_text_loader({"text": None}) == ""
    assert _raw_text_loader({}) == ""


def test_raw_text_loader_uses_first_non_empty_alias():
    sample = {"text": "", "raw_content": "RP2 body", "content": "CodeForge body"}
    assert _raw_text_loader(sample) == "RP2 body"


@pytest.mark.parametrize("field", ["text", "raw_content", "content"])
def test_raw_text_rejects_non_string(field):
    with pytest.raises(ValueError, match=rf"field '{field}' must be a string"):
        _raw_text_loader({field: [1, 2, 3]})


# ----------------------------------------------------------------------------
# Schema selector priority
# ----------------------------------------------------------------------------


def test_select_converter_alpaca():
    fn, name = _select_converter(["instruction", "output", "file"])
    assert name == "alpaca"
    assert fn is _alpaca_to_messages


def test_select_converter_alpaca_via_synonyms():
    fn, name = _select_converter(["prompt", "response"])
    assert name == "alpaca"


def test_select_converter_dolly_columns():
    fn, name = _select_converter(["instruction", "context", "response", "category"])
    assert name == "alpaca"


def test_select_converter_sharegpt():
    fn, name = _select_converter(["conversations", "id"])
    assert name == "sharegpt"
    assert fn is _sharegpt_to_messages


def test_select_converter_messages():
    fn, name = _select_converter(["messages"])
    assert name == "openai-messages"
    assert fn is _messages_passthrough


def test_select_converter_priority_messages_over_alpaca():
    # When both ``messages`` and alpaca-style columns are present, the more
    # explicit ``messages`` schema wins.
    fn, name = _select_converter(["messages", "instruction", "output"])
    assert name == "openai-messages"


def test_select_converter_unrecognized_columns():
    with pytest.raises(ValueError, match="cannot infer schema"):
        _select_converter(["foo", "bar"])


def test_select_converter_alpaca_missing_output():
    """Having an instruction column but no output column is not a match."""
    with pytest.raises(ValueError, match="cannot infer schema"):
        _select_converter(["instruction", "category"])


def test_select_converter_pretrain_text():
    fn, name = _select_converter(["text", "id"])
    assert name == "pretrain-text"
    assert fn is _raw_text_loader


def test_select_converter_pretrain_text_with_metadata():
    """Real corpora (e.g. Dolma) have ``text`` + ``url`` + ``metadata``."""
    fn, name = _select_converter(["text", "url", "metadata", "id"])
    assert name == "pretrain-text"


@pytest.mark.parametrize(
    "columns",
    [
        ["raw_content", "doc_id", "meta", "quality_signals"],
        ["content", "commit_id", "rel_path", "language"],
    ],
)
def test_select_converter_pretrain_text_dataset_aliases(columns):
    """RP2 and CodeForge expose non-canonical names for their document bodies."""
    fn, name = _select_converter(columns)
    assert name == "pretrain-text"
    assert fn is _raw_text_loader


@pytest.mark.parametrize("raw_text_field", ["text", "raw_content", "content"])
def test_select_converter_alpaca_beats_pretrain_text(raw_text_field):
    """Alpaca fields are more specific than any raw pretraining-text alias."""
    fn, name = _select_converter([raw_text_field, "instruction", "output"])
    assert name == "alpaca"


@pytest.mark.parametrize("raw_text_field", ["text", "raw_content", "content"])
def test_select_converter_messages_beats_pretrain_text(raw_text_field):
    fn, name = _select_converter([raw_text_field, "messages"])
    assert name == "openai-messages"


# ----------------------------------------------------------------------------
# VarlenLowLevelDataset on local jsonl (no HF Hub network needed)
# ----------------------------------------------------------------------------


def _write_jsonl(tmp_path: Path, rows):
    p = tmp_path / "data.jsonl"
    with p.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return str(p)


def test_low_level_loads_jsonl_alpaca(tmp_path):
    pytest.importorskip("datasets")
    path = _write_jsonl(
        tmp_path,
        [
            {"instruction": "i1", "output": "o1"},
            {"instruction": "i2", "output": "o2", "file": "extra"},
        ],
    )
    ll = VarlenLowLevelDataset(path)
    assert len(ll) == 2
    assert ll.schema_name == "alpaca"
    sample = ll[0]
    assert [m["role"] for m in sample] == ["system", "user", "assistant"]
    assert sample[1]["content"] == "i1"
    assert sample[2]["content"] == "o1"


def test_low_level_loads_jsonl_sharegpt(tmp_path):
    pytest.importorskip("datasets")
    path = _write_jsonl(
        tmp_path,
        [
            {"conversations": [{"from": "human", "value": "q1"}, {"from": "gpt", "value": "a1"}]},
            {"conversations": [{"from": "human", "value": "q2"}, {"from": "gpt", "value": "a2"}]},
        ],
    )
    ll = VarlenLowLevelDataset(path)
    assert len(ll) == 2
    assert ll.schema_name == "sharegpt"
    sample = ll[1]
    # system prepended + 2 turns from the conversation
    assert [m["role"] for m in sample] == ["system", "user", "assistant"]
    assert sample[1]["content"] == "q2"


def test_low_level_loads_jsonl_messages(tmp_path):
    pytest.importorskip("datasets")
    path = _write_jsonl(
        tmp_path,
        [
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ]
            }
        ],
    )
    ll = VarlenLowLevelDataset(path)
    assert ll.schema_name == "openai-messages"
    sample = ll[0]
    assert isinstance(sample, ChatTemplateSample)
    assert [m["role"] for m in sample.messages] == ["system", "user", "assistant"]


def test_low_level_jsonl_heterogeneous_columns(tmp_path):
    """Real datasets often mix rows that have / lack an optional field. Our
    loader must accept the union schema without ``CastError``."""
    pytest.importorskip("datasets")
    rows = [{"instruction": "a", "output": "x"}] * 100 + [
        {"instruction": "b", "output": "y", "file": "extra"}
    ] * 100
    path = _write_jsonl(tmp_path, rows)
    ll = VarlenLowLevelDataset(path)
    assert len(ll) == 200
    # Both halves should normalize to the same messages structure.
    assert [m["role"] for m in ll[0]] == ["system", "user", "assistant"]
    assert [m["role"] for m in ll[150]] == ["system", "user", "assistant"]


def test_low_level_rejects_unknown_schema(tmp_path):
    pytest.importorskip("datasets")
    path = _write_jsonl(tmp_path, [{"foo": "bar"}])
    with pytest.raises(ValueError, match="cannot infer schema"):
        VarlenLowLevelDataset(path)


def test_low_level_loads_jsonl_pretrain_text(tmp_path):
    """Pretrain-text corpora (Dolma / OLMo midtraining) typically have
    ``text`` + extra fields like ``id`` / ``url`` / ``metadata``."""
    pytest.importorskip("datasets")
    path = _write_jsonl(
        tmp_path,
        [
            {"text": "Doc one body...", "id": "1", "url": "https://x/1"},
            {"text": "Doc two body...", "id": "2", "url": "https://x/2"},
        ],
    )
    ll = VarlenLowLevelDataset(path)
    assert ll.schema_name == "pretrain-text"
    assert len(ll) == 2
    # Each item is a raw string, NOT a messages list.
    assert ll[0] == "Doc one body..."
    assert ll[1] == "Doc two body..."


@pytest.mark.parametrize(
    "rows,expected",
    [
        (
            [
                {
                    "raw_content": "RP2 document one",
                    "doc_id": "rp2-1",
                    "meta": "{}",
                    "quality_signals": "{}",
                },
                {
                    "raw_content": "RP2 document two",
                    "doc_id": "rp2-2",
                    "meta": "{}",
                    "quality_signals": "{}",
                },
            ],
            ["RP2 document one", "RP2 document two"],
        ),
        (
            [
                {
                    "content": "CodeForge source one",
                    "commit_id": "abc1234",
                    "rel_path": "one.py",
                    "language": "Python",
                },
                {
                    "content": "CodeForge source two",
                    "commit_id": "def5678",
                    "rel_path": "two.cpp",
                    "language": "C++",
                },
            ],
            ["CodeForge source one", "CodeForge source two"],
        ),
    ],
)
def test_low_level_loads_jsonl_pretrain_text_dataset_aliases(tmp_path, rows, expected):
    pytest.importorskip("datasets")
    pytest.importorskip("pandas")
    low_level = VarlenLowLevelDataset(_write_jsonl(tmp_path, rows))
    assert low_level.schema_name == "pretrain-text"
    assert [low_level[index] for index in range(len(low_level))] == expected


class _FakeHubDataset:
    def __init__(self, rows):
        self.rows = rows
        self.column_names = list(dict.fromkeys(key for row in rows for key in row))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def test_low_level_hub_loads_all_configs_and_thematic_splits(monkeypatch):
    datasets = pytest.importorskip("datasets")
    calls = []

    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda path: ["cfg-a", "cfg-b"])
    monkeypatch.setattr(datasets, "get_dataset_default_config_name", lambda path: None)
    monkeypatch.setattr(
        datasets,
        "get_dataset_split_names",
        lambda path, config: ["train", "validation"] if config == "cfg-a" else ["python", "cpp"],
    )

    def fake_load_dataset(path, name, split):
        calls.append((path, name, split))
        return _FakeHubDataset([{"messages": [{"role": "user", "content": f"{name}/{split}"}]}])

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    low_level = VarlenLowLevelDataset("nvidia/Nemotron-SFT-Test")

    assert calls == [
        ("nvidia/Nemotron-SFT-Test", "cfg-a", "train"),
        ("nvidia/Nemotron-SFT-Test", "cfg-b", "python"),
        ("nvidia/Nemotron-SFT-Test", "cfg-b", "cpp"),
    ]
    assert len(low_level) == 3
    assert low_level[0].messages[1]["content"] == "cfg-a/train"
    assert low_level[1].messages[1]["content"] == "cfg-b/python"
    assert low_level[-1].messages[1]["content"] == "cfg-b/cpp"
    with pytest.raises(IndexError):
        low_level[3]


def test_low_level_hub_loads_only_the_declared_default_config(monkeypatch):
    datasets = pytest.importorskip("datasets")
    calls = []

    # fineweb-edu layout: ``default`` holds every row, the others are subsets of it.
    monkeypatch.setattr(
        datasets,
        "get_dataset_config_names",
        lambda path: ["default", "sample-10BT", "CC-MAIN-2024-10"],
    )
    monkeypatch.setattr(datasets, "get_dataset_default_config_name", lambda path: "default")
    monkeypatch.setattr(datasets, "get_dataset_split_names", lambda path, config: ["train"])

    def fake_load_dataset(path, name, split):
        calls.append((path, name, split))
        return _FakeHubDataset([{"text": f"{name}/{split}"}])

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    low_level = VarlenLowLevelDataset("HuggingFaceFW/fineweb-edu")

    assert calls == [("HuggingFaceFW/fineweb-edu", "default", "train")]
    assert len(low_level) == 1


def test_low_level_hub_interleaves_components_with_seed(monkeypatch):
    datasets = pytest.importorskip("datasets")
    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda path: ["cfg-a", "cfg-b"])
    monkeypatch.setattr(datasets, "get_dataset_default_config_name", lambda path: None)
    monkeypatch.setattr(datasets, "get_dataset_split_names", lambda path, config: ["train"])
    monkeypatch.setattr(
        datasets,
        "load_dataset",
        lambda path, name, split: _FakeHubDataset([{"text": f"{name}/{i}"} for i in range(50)]),
    )
    rows = [VarlenLowLevelDataset("owner/two-configs", shuffle_seed=1234)[i] for i in range(100)]

    assert sorted(rows) == sorted(f"cfg-{c}/{i}" for c in "ab" for i in range(50))
    # The last 10% (a --split validation range) mixes both components.
    assert {row.split("/")[0] for row in rows[90:]} == {"cfg-a", "cfg-b"}
    # Same seed, same order on every rank; VarlenDataset passes the config's random seed.
    same_seed = VarlenDataset.build_low_level_dataset(
        "owner/two-configs", SimpleNamespace(random_seed=1234)
    )
    assert [same_seed[i] for i in range(100)] == rows


def test_low_level_single_component_keeps_row_order_with_seed(tmp_path):
    pytest.importorskip("datasets")
    pytest.importorskip("pandas")
    path = _write_jsonl(tmp_path, [{"text": f"row {i}"} for i in range(5)])
    low_level = VarlenLowLevelDataset(path, shuffle_seed=1234)
    assert [low_level[i] for i in range(5)] == [f"row {i}" for i in range(5)]


@pytest.mark.parametrize(
    ("split", "is_eval"),
    [
        ("test", True),
        ("test_sft", True),
        ("validation", True),
        ("val", True),
        ("dev", True),
        ("eval-2024", True),
        ("train_sft", False),
        ("python", False),
        ("text_to_sql", False),
        ("stem_de", False),
        ("reasoning_on", False),
    ],
)
def test_is_eval_split(split, is_eval):
    assert _is_eval_split(split) is is_eval


def _patch_single_config_hub(monkeypatch, datasets, splits, calls):
    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda path: ["default"])
    monkeypatch.setattr(datasets, "get_dataset_default_config_name", lambda path: "default")
    monkeypatch.setattr(datasets, "get_dataset_split_names", lambda path, config: splits)

    def fake_load_dataset(path, name, split):
        calls.append((path, name, split))
        return _FakeHubDataset([{"messages": [{"role": "user", "content": split}]}])

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)


def test_low_level_hub_skips_evaluation_splits(monkeypatch):
    datasets = pytest.importorskip("datasets")
    calls = []
    # ultrachat_200k layout: no ``train`` split, evaluation splits next to training ones.
    _patch_single_config_hub(
        monkeypatch, datasets, ["train_sft", "test_sft", "train_gen", "test_gen"], calls
    )
    low_level = VarlenLowLevelDataset("HuggingFaceH4/ultrachat_200k")

    assert calls == [
        ("HuggingFaceH4/ultrachat_200k", "default", "train_sft"),
        ("HuggingFaceH4/ultrachat_200k", "default", "train_gen"),
    ]
    assert len(low_level) == 2


def test_low_level_hub_rejects_repo_with_only_evaluation_splits(monkeypatch):
    datasets = pytest.importorskip("datasets")
    _patch_single_config_hub(monkeypatch, datasets, ["validation", "test"], [])
    with pytest.raises(ValueError, match="no config/split was found"):
        VarlenLowLevelDataset("owner/eval-only")


def test_low_level_hub_falls_back_to_raw_json_payload(monkeypatch, tmp_path):
    datasets = pytest.importorskip("datasets")
    from datasets.exceptions import DatasetGenerationError

    raw_path = _write_jsonl(
        tmp_path,
        [
            {
                "messages": [
                    {"role": "user", "content": "question"},
                    {"role": "assistant", "content": "answer"},
                ]
            },
            {"messages": [{"role": "user", "content": "not selected"}]},
        ],
    )
    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda path: ["default"])
    monkeypatch.setattr(datasets, "get_dataset_default_config_name", lambda path: "default")
    monkeypatch.setattr(datasets, "get_dataset_split_names", lambda path, config: ["train"])
    monkeypatch.setattr(
        datasets,
        "load_dataset_builder",
        lambda path, name: SimpleNamespace(
            config=SimpleNamespace(data_files={"train": [raw_path]})
        ),
    )

    def fake_load_dataset(path, name, split):
        raise DatasetGenerationError("incompatible nested JSON schema")

    def fake_from_generator(generator, features, gen_kwargs):
        assert list(features) == ["__varlen_json_payload__"]
        assert isinstance(gen_kwargs["data_files"], list)
        return _FakeHubDataset(list(generator(**gen_kwargs)))

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(datasets.Dataset, "from_generator", staticmethod(fake_from_generator))

    low_level = VarlenLowLevelDataset("nvidia/Nemotron-SFT-Math-v4")
    assert len(low_level) == 2
    assert low_level.schema_name == "json-payload"
    assert low_level[0].messages[2]["content"] == "answer"


# ----------------------------------------------------------------------------
# VarlenDataset / MockVarlenDataset __getitem__ (fake tokenizer, no GPU)
#
# These bypass the heavy SFTDataset.__init__ and inject the minimal attributes
# __getitem__ reads, so the EOD handling / position-based loss masking /
# pad-to-divisor / packing-metadata contracts can be unit tested without a
# real tokenizer or torch.distributed.
# ----------------------------------------------------------------------------


class _FakeTokenizer:
    """Minimal tokenizer for exercising VarlenDataset.__getitem__.

    ``tokenize`` maps each character to a non-zero id (so plain text never
    collides with ``eod``/``pad``); ``tokenize("")`` returns ``[]`` to exercise
    the empty-row guard. ``tokenize_conversation`` masks non-assistant turns
    with ``IGNORE_INDEX`` in the targets.
    """

    def __init__(self, eod: int = 0, pad=None, vocab_size: int | None = 128):
        self._eod = eod
        self._pad = pad
        self._vocab_size = vocab_size
        self.last_chat_template_kwargs = None

    @property
    def eod(self):
        return self._eod

    @property
    def pad(self):
        return self._pad

    @property
    def vocab_size(self):
        return self._vocab_size

    def tokenize(self, text):
        return [ord(c) % 100 + 1 for c in text]  # always >= 1, never eod (0)

    def tokenize_conversation(
        self, messages, return_target=True, add_generation_prompt=False, chat_template_kwargs=None
    ):
        self.last_chat_template_kwargs = chat_template_kwargs
        tokens, targets = [], []
        for m in messages:
            ids = self.tokenize(m["content"])
            tokens.extend(ids)
            # Only assistant turns contribute to the loss; prompt is masked.
            targets.extend(ids if m["role"] == "assistant" else [IGNORE_INDEX] * len(ids))
        return (torch.tensor(tokens, dtype=torch.int64), torch.tensor(targets, dtype=torch.int64))


def _make_config(tokenizer, seq_length=64, *, cp=1, dp=1, sp=1, dynamic_cp=False, sbhd=False):
    return SimpleNamespace(
        tokenizer=tokenizer,
        sequence_length=seq_length,
        reset_position_ids=False,
        create_attention_mask=False,
        reset_attention_mask=False,
        varlen_sbhd_validation=sbhd,
        dynamic_context_parallel=dynamic_cp,
        data_parallel_size=dp,
        context_parallel_size=cp,
        sequence_parallel_size=sp,
    )


def _make_varlen(items, config):
    ds = VarlenDataset.__new__(VarlenDataset)
    ds.config = config
    ds.dataset = items
    ds.indices = np.arange(len(items))
    return ds


def _make_mock_varlen(token_arrays, config):
    ds = MockVarlenDataset.__new__(MockVarlenDataset)
    ds.config = config
    ds.dataset = token_arrays  # each item exposes .tolist()
    ds.indices = np.arange(len(token_arrays))
    return ds


@pytest.mark.parametrize(
    ("dataset_cls", "mock_config_attr"),
    [
        (MockSFTDataset, "sft_mock_dataset_config_json"),
        (MockVarlenDataset, "varlen_mock_dataset_config_json"),
    ],
)
def test_generated_mock_tokens_stay_within_tokenizer_vocab(
    monkeypatch, dataset_cls, mock_config_attr
):
    """Long generated mock sequences must wrap before exceeding the tokenizer vocabulary."""
    monkeypatch.setattr(MockSFTLowLevelDataset, "size", 1)
    tokenizer = _FakeTokenizer(eod=0, pad=None, vocab_size=8)
    config = _make_config(tokenizer, seq_length=20)
    setattr(
        config,
        mock_config_attr,
        json.dumps(
            {
                "mode": "distribution",
                "type": "lognormal",
                "min_seq_len": 20,
                "max_seq_len": 20,
                "mean_seq_len": 20,
                "lognormal_sigma": 1.1,
            }
        ),
    )

    low_level_dataset = dataset_cls.build_low_level_dataset("", config)
    tokens = low_level_dataset[0]

    assert tokens.size == 20
    assert tokens.min() >= 1
    assert tokens.max() < tokenizer.vocab_size
    assert tokens[:9].tolist() == [1, 2, 3, 4, 5, 6, 7, 1, 2]


@pytest.mark.parametrize(
    ("dataset_cls", "mock_config_attr"),
    [
        (MockSFTDataset, "sft_mock_dataset_config_json"),
        (MockVarlenDataset, "varlen_mock_dataset_config_json"),
    ],
)
@pytest.mark.parametrize("tokenizer_vocab_size", [None, 32])
def test_mock_config_vocab_size_takes_precedence(
    monkeypatch, dataset_cls, mock_config_attr, tokenizer_vocab_size
):
    """An explicit JSON vocabulary works without, and overrides, the tokenizer value."""
    monkeypatch.setattr(MockSFTLowLevelDataset, "size", 1)
    tokenizer = _FakeTokenizer(eod=0, pad=None, vocab_size=tokenizer_vocab_size)
    config = _make_config(tokenizer, seq_length=20)
    setattr(
        config,
        mock_config_attr,
        json.dumps(
            {
                "mode": "distribution",
                "type": "lognormal",
                "min_seq_len": 20,
                "max_seq_len": 20,
                "mean_seq_len": 20,
                "lognormal_sigma": 1.1,
                "vocab_size": 8,
            }
        ),
    )

    tokens = dataset_cls.build_low_level_dataset("", config)[0]

    assert tokens.min() >= 1
    assert tokens.max() < 8
    assert tokens[:9].tolist() == [1, 2, 3, 4, 5, 6, 7, 1, 2]


def test_generated_mock_data_requires_available_vocab_size():
    """Missing tokenizer and JSON vocabulary values produce an actionable error."""
    tokenizer = _FakeTokenizer(eod=0, pad=None, vocab_size=None)
    config = _make_config(tokenizer, seq_length=20)
    config.sft_mock_dataset_config_json = json.dumps(
        {
            "mode": "distribution",
            "type": "lognormal",
            "min_seq_len": 20,
            "max_seq_len": 20,
            "mean_seq_len": 20,
            "lognormal_sigma": 1.1,
        }
    )

    with pytest.raises(ValueError, match="set vocab_size in the mock dataset config JSON"):
        MockSFTDataset.build_low_level_dataset("", config)


def test_getitem_thd_pretrain_text_keys_and_shapes():
    tok = _FakeTokenizer(eod=0, pad=7)
    ds = _make_varlen(["hello world"], _make_config(tok, seq_length=64))
    out = ds[0]
    assert set(out) == {
        "tokens",
        "labels",
        "loss_mask",
        "position_ids",
        "original_seq_len",
        "padded_seq_len",
    }
    n = out["tokens"].numel()
    assert out["labels"].numel() == n
    assert out["loss_mask"].numel() == n
    assert out["position_ids"].numel() == n
    assert int(out["padded_seq_len"].item()) == n


def test_getitem_thd_sft_prompt_is_masked():
    tok = _FakeTokenizer(eod=0, pad=7)
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]
    ds = _make_varlen([messages], _make_config(tok, seq_length=64))
    out = ds[0]
    # Prompt (user) tokens are IGNORE_INDEX in labels and must be masked out;
    # assistant tokens must contribute to the loss.
    labels = out["labels"]
    loss_mask = out["loss_mask"]
    assert torch.all(loss_mask[labels == IGNORE_INDEX] == 0.0)
    assert loss_mask.sum() > 0  # assistant span still contributes


def test_getitem_forwards_openai_chat_template_kwargs():
    tok = _FakeTokenizer(eod=0, pad=7)
    tools = [{"type": "function", "function": {"name": "python"}}]
    item = ChatTemplateSample(
        messages=[
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer", "reasoning_content": "reason"},
        ],
        chat_template_kwargs={"tools": tools},
    )
    ds = _make_varlen([item], _make_config(tok, seq_length=64))
    out = ds[0]
    assert tok.last_chat_template_kwargs == {"tools": tools}
    assert out["tokens"].numel() > 0


def test_getitem_thd_pad_masked_by_position_keeps_real_eod():
    """Regression: with pad falling back to eod, the real end-of-document EOD
    target must stay in the loss (masked by position, not by value)."""
    tok = _FakeTokenizer(eod=0, pad=None)  # pad falls back to eod
    # cp=2 -> pad divisor = cp*2 = 4, so a 3-token doc gets a padding tail.
    ds = _make_varlen(["abc"], _make_config(tok, seq_length=64, cp=2))
    out = ds[0]
    loss_mask = out["loss_mask"].tolist()
    labels = out["labels"].tolist()
    # tokens=[a,b,c,eod] padded to 4 -> labels=[b,c,eod,eod(pad)]
    assert len(loss_mask) == 4
    # index 2 is the real end-of-document EOD target -> kept (would be wrongly
    # dropped by value-based ``labels == pad`` masking).
    assert labels[2] == tok.eod and loss_mask[2] == 1.0
    # index 3 is the appended pad -> masked.
    assert loss_mask[3] == 0.0


def test_getitem_thd_padded_to_divisor():
    tok = _FakeTokenizer(eod=0, pad=7)
    ds = _make_varlen(["abcde"], _make_config(tok, seq_length=64, cp=2))  # divisor 4
    out = ds[0]
    assert int(out["padded_seq_len"].item()) % 4 == 0


def test_getitem_thd_empty_text_does_not_crash():
    """A blank pretrain-text row tokenizes to [] -> must not crash and must
    yield a valid (non-zero-length) sample."""
    tok = _FakeTokenizer(eod=0, pad=7)
    ds = _make_varlen([""], _make_config(tok, seq_length=64))
    out = ds[0]
    assert out["tokens"].numel() >= 1
    assert out["labels"].numel() == out["tokens"].numel()
    assert out["loss_mask"].numel() == out["tokens"].numel()


class _ArrayTokenizer(_FakeTokenizer):
    """Returns preset token / target ids for a conversation, keyed by its first message."""

    def __init__(self, conversations, eod: int = 0, pad=None):
        super().__init__(eod=eod, pad=pad)
        self._conversations = conversations

    def tokenize_conversation(
        self, messages, return_target=True, add_generation_prompt=False, chat_template_kwargs=None
    ):
        tokens, targets = self._conversations[messages[0]["content"]]
        return torch.tensor(tokens, dtype=torch.int64), torch.tensor(targets, dtype=torch.int64)


@pytest.mark.parametrize(
    ("tokens", "targets", "expected_tokens", "expected_labels", "expected_loss_mask"),
    [
        # The cut (sequence_length + 1 ids) ends on a non-EOD id: it becomes EOD
        # in both tokens and targets.
        ([5, 6, 7, 8, 9, 10], [-100, 6, 7, 8, 9, 10], [5, 6, 7, 8], [6, 7, 8, 0], [1, 1, 1, 1]),
        # The cut ends on EOD: kept as is, including an ignored target there.
        (
            [5, 6, 7, 8, 0, 10],
            [-100, 6, 7, 8, -100, 10],
            [5, 6, 7, 8],
            [6, 7, 8, -100],
            [1, 1, 1, 0],
        ),
    ],
)
def test_getitem_thd_truncates_to_sequence_length(
    tokens, targets, expected_tokens, expected_labels, expected_loss_mask
):
    tok = _ArrayTokenizer({"conversation": (tokens, targets)})
    ds = _make_varlen(
        [[{"role": "user", "content": "conversation"}]], _make_config(tok, seq_length=4)
    )
    out = ds[0]
    assert out["tokens"].tolist() == expected_tokens
    assert out["labels"].tolist() == expected_labels
    assert out["loss_mask"].tolist() == expected_loss_mask
    assert int(out["original_seq_len"].item()) == int(out["padded_seq_len"].item()) == 4
    # Every output owns a contiguous storage; labels is not a view of the tokens buffer.
    for value in out.values():
        assert value.is_contiguous() and value.storage_offset() == 0
        assert value.untyped_storage().nbytes() == value.numel() * value.element_size()
    assert out["tokens"].untyped_storage().data_ptr() != out["labels"].untyped_storage().data_ptr()


def test_getitem_sbhd_pads_to_seq_length_and_masks_tail():
    tok = _FakeTokenizer(eod=0, pad=None)
    ds = _make_varlen(["abc"], _make_config(tok, seq_length=8, sbhd=True))
    out = ds[0]
    # SBHD emits fixed [seq_length] samples with no packing metadata.
    assert set(out) == {"tokens", "labels", "loss_mask", "padding_mask", "position_ids"}
    assert out["tokens"].numel() == 8
    loss_mask = out["loss_mask"].tolist()
    padding_mask = out["padding_mask"].tolist()
    # tokens=[a,b,c,eod]: valid_len=3 -> first 3 kept (incl. real eod), rest masked.
    assert loss_mask[0:3] == [1.0, 1.0, 1.0]
    assert all(v == 0.0 for v in loss_mask[3:])
    assert padding_mask[0:3] == [False, False, False]
    assert all(padding_mask[3:])
    assert out["padding_mask"].dtype == torch.bool


def test_sbhd_padding_mask_is_partitioned_with_tokens(monkeypatch):
    """CP zigzag slicing must select identical token and padding-mask positions."""
    from megatron.core.utils import get_batch_on_this_cp_rank

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 1)

    tokens = torch.arange(16, dtype=torch.int64).view(1, 16)
    padding_mask = tokens >= 10
    batch = {"tokens": tokens.clone(), "padding_mask": padding_mask.clone()}
    # Main's DCP V2 API (ea99fdfce) makes dynamic_cp a required argument.
    result = get_batch_on_this_cp_rank(batch, dynamic_cp=False, cp_group=object())

    expected_indices = torch.tensor([2, 3, 12, 13])
    assert torch.equal(result["tokens"], tokens.index_select(1, expected_indices))
    assert torch.equal(result["padding_mask"], padding_mask.index_select(1, expected_indices))


def test_sbhd_get_batch_returns_dataset_padding_mask(monkeypatch):
    """The dataset padding mask must survive the pretrain_gpt batch handoff."""
    import pretrain_gpt
    from megatron.core.transformer.experimental_attention_variant import cp_balanced_indexer

    padding_mask = torch.tensor([[False, False, True, True]], dtype=torch.bool)
    # NOTE(nightly-sync 26_10_2026): main's DCP V2 rewrite (ea99fdfce) made get_batch return a
    # list in BATCH_KEYS order instead of dev's 7-tuple, so a TP receiver's batch must carry
    # every key. Dev's assertion is unchanged in intent -- the dataset padding mask must still
    # survive the handoff -- it is just addressed by name now that it is no longer last.
    source_batch = {
        **dict.fromkeys(pretrain_gpt.BATCH_KEYS),
        "tokens": torch.tensor([[1, 2, 0, 0]], dtype=torch.int64),
        "labels": torch.tensor([[2, 0, 0, 0]], dtype=torch.int64),
        "loss_mask": torch.tensor([[1.0, 1.0, 0.0, 0.0]]),
        "padding_mask": padding_mask,
        "attention_mask": None,
        "position_ids": torch.arange(4, dtype=torch.int64).view(1, 4),
    }
    args = SimpleNamespace(
        sequence_packing_scheduler=None,
        sft=False,
        use_varlen_dataset=True,
        varlen_sbhd_validation=True,
        dynamic_context_parallel=False,
        # Fields main's rewritten get_batch reads that dev's did not.
        context_parallel_size=1,
        dataloader_inter_document_masking=False,
        create_attention_mask_in_dataloader=False,
        micro_batch_size=1,
        seq_length=4,
        pipeline_model_parallel_size=2,
    )
    config = SimpleNamespace(
        virtual_pipeline_model_parallel_size=None,
        pad_packed_seq_alignment=None,
        pipeline_model_parallel_layout=None,
        mtp_num_layers=0,
        # Fields main's get_batch now reads from the normalized TransformerConfig.
        sequence_packing_scheduler=None,
        context_parallel_size=1,
        dynamic_context_parallel=False,
        pipeline_model_parallel_size=2,
        # NOTE(nightly-sync 29_12_2026): main's #9599 get_batch resolves the CP boundary and
        # the attention and linear-attention module layouts from the config.
        global_cp_layout="contiguous",
        attention_cp_layout="contiguous",
        linear_attention_cp_layout="contiguous",
        sequence_parallel=False,
    )

    monkeypatch.setattr(pretrain_gpt, "get_args", lambda: args)
    # NOTE(nightly-sync 2026-11-12): main's d8ef5cca9 made get_batch read the normalized
    # TransformerConfig from get_run_config() instead of core_transformer_config_from_args, so
    # stub the run config, as test_get_batch.py does for the hybrid entrypoint.
    # NOTE(nightly-sync 2026-11-24): main's 24afe41b2 (#8978) made get_batch read the data
    # section's predicates and the dataset length from get_run_config().data, and the micro
    # batch size from its train section, so the stub carries both: the same SBHD varlen data
    # section the loader tests below build, without inter-document masking (no cu_seqlens).
    stub_run_config = SimpleNamespace(
        model=SimpleNamespace(transformer=config), train=SimpleNamespace(micro_batch_size=1)
    )
    _loader_section(stub_run_config, seq_length=4, sbhd=True)
    monkeypatch.setattr(pretrain_gpt, "get_run_config", lambda: stub_run_config)
    # Exercise an intermediate PP stage: it must not take the legacy early return.
    monkeypatch.setattr(pretrain_gpt, "is_first_or_last_pipeline_stage", lambda _: False)
    # Merged pretrain_gpt carries main's aliased import, so patch the alias.
    monkeypatch.setattr(pretrain_gpt, "mtp_on_this_rank_func", lambda *args, **kwargs: False)
    # Main's rewrite reads the process groups in get_batch itself rather than leaving them to
    # the callee; stub them so this stays a single-process unit test. A non-zero TP rank keeps
    # the batch on the broadcast-receive path, which is what exercises needs_padding_mask.
    monkeypatch.setattr(pretrain_gpt.mpu, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(pretrain_gpt.mpu, "get_tensor_model_parallel_src_rank", lambda: 0)
    monkeypatch.setattr(pretrain_gpt.mpu, "get_tensor_model_parallel_group", lambda: None)
    # NOTE(nightly-sync 2026-11-18): main's 45c2e7193 (#6293) makes get_batch read the global
    # pipeline group for MTP placement when no pg_collection is passed; stub it as that commit
    # does for the hybrid entrypoint in test_get_batch.py.
    monkeypatch.setattr(pretrain_gpt.mpu, "get_pipeline_model_parallel_group", lambda: None)
    monkeypatch.setattr(pretrain_gpt.mpu, "is_pipeline_first_stage", lambda: False)
    monkeypatch.setattr(pretrain_gpt.mpu, "is_pipeline_last_stage", lambda: False)
    monkeypatch.setattr(pretrain_gpt, "get_context_parallel_group", lambda: None)

    def get_batch_on_this_tp_rank(*args, **kwargs):
        assert kwargs["needs_padding_mask"] is True
        return source_batch.copy()

    monkeypatch.setattr(pretrain_gpt, "get_batch_on_this_tp_rank", get_batch_on_this_tp_rank)
    # NOTE(nightly-sync 29_12_2026): main's #9599 replaced get_batch_on_this_cp_rank with
    # get_batches_on_this_cp_rank, which returns a ContextParallelBatch. The stub keeps dev's
    # pass-through: with cp_size 1 the batch is wrapped unchanged in its boundary layout.
    monkeypatch.setattr(
        pretrain_gpt,
        "get_batches_on_this_cp_rank",
        lambda batch, *, boundary_layout, **_kwargs: (
            pretrain_gpt.ContextParallelBatch.from_single_layout(boundary_layout, batch, None)
        ),
    )
    prebuild = MagicMock()
    monkeypatch.setattr(cp_balanced_indexer, "prebuild_balanced_layouts", prebuild)

    returned = pretrain_gpt.get_batch(iter(()))
    # #9599's get_batch returns the ContextParallelBatch; read the mask from its boundary batch.
    returned_padding_mask = returned.get_batch()["padding_mask"]
    assert torch.equal(returned_padding_mask, padding_mask)
    prebuild.assert_not_called()


def test_sbhd_dataset_is_built_on_intermediate_pipeline_stage(monkeypatch):
    """Every PP stage needs SBHD padding metadata for its local MoE layers."""
    import pretrain_gpt

    # NOTE(nightly-sync 26_10_2026): sequence_packing_scheduler is explicit now because the
    # merged is_dataset_built_on_rank keeps main's direct `args.sequence_packing_scheduler`
    # read rather than dev's getattr, matching pretrain_hybrid's resolution.
    args = SimpleNamespace(
        use_varlen_dataset=True, varlen_sbhd_validation=True, sequence_packing_scheduler=None
    )
    monkeypatch.setattr(pretrain_gpt, "get_args", lambda: args)
    monkeypatch.setattr(pretrain_gpt.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(pretrain_gpt, "is_first_or_last_pipeline_stage", lambda _: False)
    # Merged pretrain_gpt carries main's aliased import, so patch the alias. The restored
    # varlen-SBHD disjunct should short-circuit before this is consulted at all.
    monkeypatch.setattr(pretrain_gpt, "mtp_on_this_rank_func", lambda *args, **kwargs: False)
    # NOTE(nightly-sync 2026-11-03): main (831aa66d4) moved is_dataset_built_on_rank into
    # megatron.training.datasets.providers, which pretrain_gpt re-exports. It reads the arguments
    # and the transformer config at call time from global_vars, so patch those too.
    from megatron.training import global_vars

    monkeypatch.setattr(global_vars, "get_args", lambda: args)
    # NOTE(nightly-sync 2026-11-12): main now reads the placement inputs from
    # get_run_config().model.transformer instead of core_transformer_config_from_args (which
    # pretrain_gpt no longer imports). Stub a placement that would otherwise keep the dataset
    # off this intermediate stage, so only the varlen-SBHD disjunct can return True.
    monkeypatch.setattr(
        global_vars,
        "get_run_config",
        lambda: SimpleNamespace(
            model=SimpleNamespace(
                transformer=SimpleNamespace(
                    sequence_packing_scheduler=None,
                    pipeline_model_parallel_layout=None,
                    mtp_num_layers=0,
                )
            )
        ),
    )

    assert pretrain_gpt.is_dataset_built_on_rank() is True


def test_mock_getitem_thd_keys_and_pad_fallback():
    tok = _FakeTokenizer(eod=0, pad=None)  # exercise the eod fallback (no crash)
    ds = _make_mock_varlen([np.array([1, 2, 3, 4], dtype=np.int64)], _make_config(tok, cp=2))
    out = ds[0]
    assert set(out) == {
        "tokens",
        "labels",
        "loss_mask",
        "position_ids",
        "original_seq_len",
        "padded_seq_len",
    }
    n = out["tokens"].numel()
    assert out["labels"].numel() == n and out["loss_mask"].numel() == n
    assert int(out["padded_seq_len"].item()) % 4 == 0


def test_mock_getitem_truncates_long_sample():
    tok = _FakeTokenizer(eod=0, pad=None)
    ds = _make_mock_varlen([np.arange(1, 10, dtype=np.int64)], _make_config(tok, seq_length=4))
    out = ds[0]
    # Keeps sequence_length content ids plus EOD before the next-token shift.
    assert out["tokens"].tolist() == [1, 2, 3, 4]
    assert out["labels"].tolist() == [2, 3, 4, 0]
    assert out["loss_mask"].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert int(out["original_seq_len"].item()) == int(out["padded_seq_len"].item()) == 4


# ----------------------------------------------------------------------------
# THD handoff: _unpack_batch contract for VarlenDataset-style samples
#
# VarlenDataset already emits one unpacked sub-sample carrying ``padded_seq_len``,
# so _unpack_batch must short-circuit (no cu_seqlens slicing) and only normalize
# the collate batch dim. SFTDataset-style pre-packed samples (cu_seqlens, no
# padded_seq_len) still take the slicing path.
# ----------------------------------------------------------------------------


def test_unpack_batch_short_circuits_for_varlen_samples():
    from megatron.core.datasets.data_schedule_utils import _unpack_batch

    # Two VarlenDataset-style samples, each already a single sub-sample with a
    # leading batch dim (as added by the default collate_fn) and padded_seq_len.
    batch = [
        {
            "tokens": torch.arange(4, dtype=torch.int64).view(1, 4),
            "labels": torch.arange(4, dtype=torch.int64).view(1, 4),
            "loss_mask": torch.ones(1, 4),
            "position_ids": torch.arange(4, dtype=torch.int64).view(1, 4),
            "padded_seq_len": torch.tensor([4], dtype=torch.int32),
        },
        {
            "tokens": torch.arange(8, dtype=torch.int64).view(1, 8),
            "labels": torch.arange(8, dtype=torch.int64).view(1, 8),
            "loss_mask": torch.ones(1, 8),
            "position_ids": torch.arange(8, dtype=torch.int64).view(1, 8),
            "padded_seq_len": torch.tensor([8], dtype=torch.int32),
            "original_seq_len": torch.tensor([8], dtype=torch.int32),
        },
    ]
    out = _unpack_batch(batch)
    # Short-circuit: same number of samples (no slicing into sub-samples).
    assert len(out) == 2
    # Leading collate batch dim dropped.
    assert out[0]["tokens"].shape == (4,)
    assert out[1]["tokens"].shape == (8,)
    # Missing original_seq_len synthesized from padded_seq_len.
    assert "original_seq_len" in out[0]
    assert int(out[0]["original_seq_len"].item()) == 4
    # Existing original_seq_len preserved.
    assert int(out[1]["original_seq_len"].item()) == 8


def test_unpack_batch_slices_prepacked_cu_seqlens_samples():
    from megatron.core.datasets.data_schedule_utils import _unpack_batch

    # SFTDataset-style pre-packed sample: two sub-sequences [0:3) and [3:5),
    # described by cu_seqlens, NO padded_seq_len -> takes the slicing path.
    batch = [
        {
            "tokens": torch.arange(5, dtype=torch.int64),
            "labels": torch.arange(5, dtype=torch.int64),
            "loss_mask": torch.ones(5),
            "position_ids": torch.arange(5, dtype=torch.int64),
            "cu_seqlens": torch.tensor([0, 3, 5], dtype=torch.int32),
        }
    ]
    out = _unpack_batch(batch)
    # One packed sample with two sub-sequences -> two unpacked samples.
    assert len(out) == 2
    assert out[0]["tokens"].numel() == 3
    assert out[1]["tokens"].numel() == 2
    assert int(out[0]["padded_seq_len"].item()) == 3
    assert int(out[1]["padded_seq_len"].item()) == 2


# ----------------------------------------------------------------------------
# DataLoader collate selection (distributed; run under torch.distributed.run).
#
# Validates the build_pretraining_data_loader contract for the varlen paths:
#   * --varlen-sbhd-validation emits fixed-length [seq_length] samples that the
#     DEFAULT collate stacks into a [mbs, seq_length] batch.
#   * The THD path (--use-varlen-dataset without SBHD) uses the identity collate
#     (variable-length dicts are returned as a list, not stacked).
# ----------------------------------------------------------------------------


def _build_varlen_for_loader(items, config, num_samples):
    from megatron.core.datasets.utils import Split

    ds = VarlenDataset.__new__(VarlenDataset)
    ds.config = config
    ds.dataset = items
    ds.indices = np.arange(len(items))
    ds.num_samples = num_samples
    ds.index_split = Split.train
    return ds


def _loader_args(*, use_varlen, sbhd, scheduler, mbs, dynamic_cp=False, gbs=None, num_workers=0):
    """The legacy namespace these tests register (the runtime still expects one); the loader reads
    none of it: the loader-owned values come from the data section, the model-parallel values
    from the run config's model section."""
    return SimpleNamespace(
        dataloader_type='single',
        micro_batch_size=mbs,
        global_batch_size=mbs if gbs is None else gbs,
        full_validation=False,
        dynamic_context_parallel=dynamic_cp,
        num_workers=num_workers,
        context_parallel_size=1,
        pipeline_model_parallel_size=1,
        use_varlen_dataset=use_varlen,
        varlen_sbhd_validation=sbhd,
        sequence_packing_scheduler=scheduler,
    )


def _loader_section(run_config, *, seq_length, sbhd, num_workers=0):
    """The data section the loader reads: a varlen dataset config (a source, so the resolver
    accepts the real class) with the SBHD flag of the run, the single loader and, by default, no
    workers."""
    dataset = GPTDatasetConfig(
        sequence_length=seq_length,
        random_seed=1,
        blend=(["prefix"], None),
        split="9,1,0",
        varlen_sbhd_validation=sbhd,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
    )
    run_config.data = DataConfig(
        dataset=dataset,
        dataset_type=VarlenDataset,
        dataloader=DataloaderConfig(dataloader_type="single", num_workers=num_workers),
    )


@pytest.fixture
def loader_model_config(run_config):
    from megatron.core.transformer import TransformerConfig
    from megatron.training.models import GPTModelConfig

    run_config.model = GPTModelConfig(
        transformer=TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4),
        seq_length=64,
    )
    return run_config.model.transformer


def test_sbhd_validation_dataloader_uses_default_collate(run_config, loader_model_config):
    from megatron.core import parallel_state
    from megatron.training.datasets.data_samplers import build_pretraining_data_loader
    from megatron.training.global_vars import destroy_global_vars, set_args
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        tok = _FakeTokenizer(eod=0, pad=7)
        seq_len, mbs = 16, 2
        run_config.train.micro_batch_size = mbs
        run_config.train.global_batch_size = mbs
        # One global batch needs micro_batch_size * data_parallel_size samples;
        # size the dataset off the runtime DP world size so this passes under
        # any --nproc-per-node (the CI default is 8 ranks -> dp=8).
        dp = parallel_state.get_data_parallel_world_size()
        n = mbs * dp * 4
        cfg = _make_config(tok, seq_length=seq_len, sbhd=True)
        ds = _build_varlen_for_loader(["hello world"] * n, cfg, num_samples=n)
        _loader_section(run_config, seq_length=seq_len, sbhd=True)
        set_args(_loader_args(use_varlen=True, sbhd=True, scheduler=None, mbs=mbs))
        loader = build_pretraining_data_loader(ds, consumed_samples=0)
        batch = next(iter(loader))
        # Default collate stacks fixed-length SBHD samples into a tensor batch.
        assert isinstance(batch, dict)
        assert batch["tokens"].shape == (mbs, seq_len)
        assert batch["labels"].shape == (mbs, seq_len)
        assert batch["loss_mask"].shape == (mbs, seq_len)
        assert batch["padding_mask"].shape == (mbs, seq_len)
        assert batch["padding_mask"].dtype == torch.bool
    finally:
        destroy_global_vars()
        Utils.destroy_model_parallel()


def test_thd_dataloader_uses_identity_collate(run_config, loader_model_config):
    from megatron.core import parallel_state
    from megatron.training.datasets.data_samplers import build_pretraining_data_loader
    from megatron.training.global_vars import destroy_global_vars, set_args
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    loader_model_config.sequence_packing_scheduler = "dp_balanced"
    try:
        tok = _FakeTokenizer(eod=0, pad=7)
        mbs = 2
        run_config.train.micro_batch_size = mbs
        run_config.train.global_batch_size = mbs
        dp = parallel_state.get_data_parallel_world_size()
        n = mbs * dp * 4
        cfg = _make_config(tok, seq_length=64, sbhd=False)
        # Variable-length samples so identity collate is required.
        variable = ["a", "abcdef", "xy", "qwerty"]
        items = [variable[i % len(variable)] for i in range(n)]
        ds = _build_varlen_for_loader(items, cfg, num_samples=n)
        _loader_section(run_config, seq_length=64, sbhd=False)
        set_args(_loader_args(use_varlen=True, sbhd=False, scheduler="dp_balanced", mbs=mbs))
        loader = build_pretraining_data_loader(ds, consumed_samples=0)
        batch = next(iter(loader))
        # Identity collate returns the raw list of per-sample dicts (unstacked).
        assert isinstance(batch, list)
        assert len(batch) == mbs
        assert "padded_seq_len" in batch[0]
    finally:
        destroy_global_vars()
        Utils.destroy_model_parallel()


def test_dcp_dataloader_yields_microbatches_for_scheduler(run_config, loader_model_config):
    from megatron.core import parallel_state
    from megatron.training.datasets.data_samplers import build_pretraining_data_loader
    from megatron.training.global_vars import destroy_global_vars, set_args
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    # NOTE(nightly-sync 2026-11-12): main's d8ef5cca9 made the loader read the scheduler and
    # dynamic-CP settings from the run's model config, so set them there as main's tests do.
    loader_model_config.dynamic_context_parallel = True
    loader_model_config.sequence_packing_scheduler = "default_dynamic_cp"
    try:
        tok = _FakeTokenizer(eod=0, pad=7)
        mbs = 2
        num_microbatches = 3
        dp = parallel_state.get_data_parallel_world_size()
        gbs = mbs * dp * num_microbatches
        run_config.train.micro_batch_size = mbs
        run_config.train.global_batch_size = gbs
        n = gbs * 2
        cfg = _make_config(tok, seq_length=64, dp=dp, cp=1, dynamic_cp=True)
        variable = ["a", "abcdef", "xy", "qwerty"]
        items = [variable[i % len(variable)] for i in range(n)]
        ds = _build_varlen_for_loader(items, cfg, num_samples=n)
        set_args(
            _loader_args(
                use_varlen=True,
                sbhd=False,
                scheduler="default_dynamic_cp",
                mbs=mbs,
                dynamic_cp=True,
                gbs=gbs,
            )
        )
        loader = build_pretraining_data_loader(ds, consumed_samples=0)
        batch = next(iter(loader))
        # The DCP scheduler calls next(data_iterator) num_microbatches times;
        # each loader step must therefore be one local microbatch, not all
        # local samples from the global batch.
        assert isinstance(batch, list)
        assert len(batch) == mbs
        assert "padded_seq_len" in batch[0]
    finally:
        destroy_global_vars()
        Utils.destroy_model_parallel()


def test_packing_scheduler_dataloader_yields_microbatches(run_config, loader_model_config):
    from megatron.core import parallel_state
    from megatron.training.datasets.data_samplers import build_pretraining_data_loader
    from megatron.training.global_vars import destroy_global_vars, set_args
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    loader_model_config.sequence_packing_scheduler = "dp_balanced"
    try:
        tok = _FakeTokenizer(eod=0, pad=7)
        mbs = 2
        num_microbatches = 3
        dp = parallel_state.get_data_parallel_world_size()
        gbs = mbs * dp * num_microbatches
        run_config.train.micro_batch_size = mbs
        run_config.train.global_batch_size = gbs
        n = gbs * 2
        cfg = _make_config(tok, seq_length=64, dp=dp, cp=1)
        variable = ["a", "abcdef", "xy", "qwerty"]
        items = [variable[i % len(variable)] for i in range(n)]
        ds = _build_varlen_for_loader(items, cfg, num_samples=n)
        _loader_section(run_config, seq_length=64, sbhd=False)
        set_args(
            _loader_args(use_varlen=True, sbhd=False, scheduler="dp_balanced", mbs=mbs, gbs=gbs)
        )
        loader = build_pretraining_data_loader(ds, consumed_samples=0)
        batch = next(iter(loader))
        # The packing scheduler calls next(data_iterator) num_microbatches times;
        # each loader step must therefore be one local microbatch, not all
        # local samples from the global batch.
        assert isinstance(batch, list)
        assert len(batch) == mbs
        assert "padded_seq_len" in batch[0]
    finally:
        destroy_global_vars()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    ("scheduler", "expected_prefetch_factor"),
    [("dp_balanced", 5), ("default_dynamic_cp", 5), (None, 2)],
)
def test_packing_scheduler_dataloader_prefetches_next_global_batch(
    scheduler, expected_prefetch_factor, run_config, loader_model_config
):
    from megatron.core import parallel_state
    from megatron.core.datasets.utils import Split
    from megatron.training.datasets.data_samplers import build_pretraining_data_loader
    from megatron.training.global_vars import destroy_global_vars, set_args
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    # NOTE(nightly-sync 2026-11-24): main's 24afe41b2 (#8978) made the loader read the scheduler
    # and dynamic-CP settings from the run's model section and the worker count from its data
    # section, so set them there; the legacy args below are no longer read.
    dynamic_cp = scheduler == "default_dynamic_cp"
    loader_model_config.dynamic_context_parallel = dynamic_cp
    loader_model_config.sequence_packing_scheduler = scheduler
    try:
        tok = _FakeTokenizer(eod=0, pad=7)
        mbs, num_microbatches, num_workers = 2, 9, 2
        dp = parallel_state.get_data_parallel_world_size()
        gbs = mbs * dp * num_microbatches
        run_config.train.micro_batch_size = mbs
        run_config.train.global_batch_size = gbs
        run_config.validation.eval_micro_batch_size = mbs
        cfg = _make_config(tok, seq_length=64, dp=dp, dynamic_cp=dynamic_cp)
        ds = _build_varlen_for_loader(["abc"] * gbs * 2, cfg, num_samples=gbs * 2)
        _loader_section(run_config, seq_length=64, sbhd=False, num_workers=num_workers)
        set_args(
            _loader_args(
                use_varlen=True,
                sbhd=False,
                scheduler=scheduler,
                mbs=mbs,
                dynamic_cp=dynamic_cp,
                gbs=gbs,
                num_workers=num_workers,
            )
        )
        # A packing scheduler pulls num_microbatches items at the start of every
        # step, so the workers keep the next step's ceil(9 / 2) items per worker
        # in flight; without a scheduler the PyTorch default (2) is kept.
        loader = build_pretraining_data_loader(ds, consumed_samples=0)
        assert loader.prefetch_factor == expected_prefetch_factor
        # Evaluation loaders keep the default.
        ds.index_split = Split.valid
        assert build_pretraining_data_loader(ds, consumed_samples=0).prefetch_factor == 2
    finally:
        destroy_global_vars()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("entrypoint", ["pretrain_gpt", "pretrain_hybrid"])
@pytest.mark.parametrize(
    "sft, use_varlen_dataset, mock_data, expected_type, expected_packed",
    [
        (True, False, True, "MockSFTDataset", True),
        (True, False, False, "SFTDataset", True),
        (False, True, True, "MockVarlenDataset", True),
        (False, True, False, "VarlenDataset", True),
        (False, False, True, "MockGPTDataset", False),
        (False, False, False, "GPTDataset", False),
    ],
)
def test_datasets_provider_selects_dataset_type(
    monkeypatch, entrypoint, sft, use_varlen_dataset, mock_data, expected_type, expected_packed
):
    """GPT and Hybrid pretraining select the same dataset type for each data mode.

    Both scripts' providers delegate to ``providers.build_gpt_datasets`` (main #8341), which hands
    the builder the dataset class ``cfg.data`` resolved from the legacy family flags, together with
    the packed-sequence flag for that class.
    """
    from megatron.core.datasets import gpt_dataset
    from megatron.training import argument_utils, global_vars
    from megatron.training import utils as training_utils
    from megatron.training.config import dataset_config
    from megatron.training.datasets import providers, sft_dataset

    module = importlib.import_module(entrypoint)
    args = SimpleNamespace(
        sft=sft,
        use_varlen_dataset=use_varlen_dataset,
        mock_data=mock_data,
        varlen_sbhd_validation=False,
        fim_data=False,
    )
    family = argument_utils.requested_dataset_family(args)
    dataset = SimpleNamespace(
        tokenizer=object(), varlen_sbhd_validation=args.varlen_sbhd_validation
    )
    data = SimpleNamespace(
        dataset=dataset,
        dataset_type=dataset_config.dataset_type_from_family(family, mock=mock_data),
    )
    data.builder_inputs = lambda: dataset_config.DataConfig.builder_inputs(data)
    built = {}

    class _RecordingBuilder:
        def __init__(self, dataset_type, num_samples, is_built_on_rank, config):
            built.update(
                dataset_type=dataset_type, is_built_on_rank=is_built_on_rank, config=config
            )

        def build(self):
            return "train", "valid", "test"

    monkeypatch.setattr(global_vars, "get_run_config", lambda: SimpleNamespace(data=data))
    monkeypatch.setattr(providers, "BlendedMegatronDatasetBuilder", _RecordingBuilder)
    monkeypatch.setattr(training_utils, "print_rank_0", lambda *_args, **_kwargs: None)

    expected_classes = {
        "MockSFTDataset": MockSFTDataset,
        "SFTDataset": sft_dataset.SFTDataset,
        "MockVarlenDataset": MockVarlenDataset,
        "VarlenDataset": VarlenDataset,
        "MockGPTDataset": gpt_dataset.MockGPTDataset,
        "GPTDataset": gpt_dataset.GPTDataset,
    }
    assert module.train_valid_test_datasets_provider([1, 1, 1]) == ("train", "valid", "test")
    assert built["dataset_type"] is expected_classes[expected_type]
    assert built["config"] is dataset
    assert built["is_built_on_rank"].keywords["is_packed_sequence"] is expected_packed
