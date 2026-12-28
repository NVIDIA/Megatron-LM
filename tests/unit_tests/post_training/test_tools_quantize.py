# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for tools/post_training/dataset_utils.py and tools/post_training/quantize.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.post_training.dataset_utils import (
    _extract_text_from_sample,
    _pack_texts_into_tensor,
    _read_jsonl_files_fallback,
    _slice_random_offset,
    resolve_calibration_source,
)

_FAKE_SUPPORTED = {
    "cnn_dailymail": {"config": {"path": "abisee/cnn_dailymail", "name": "3.0.0", "split": ["train"]}},
    "nemotron-post-training-dataset-v2": {
        "config": {
            "path": "nvidia/Nemotron-Post-Training-Dataset-v2",
            "split": ["stem", "chat", "math", "code"],
        }
    },
    "c4": {"config": {"path": "allenai/c4", "name": "en", "split": ["train"]}},
}
_FAKE_COMBOS = {
    "cnn_nemotron_v2_mix": ["cnn_dailymail", "nemotron-post-training-dataset-v2"],
}


class _DummyTokenizer:
    eos_token_id = 2
    pad_token_id = 0
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) % 100 + 3 for c in text]


def test_resolve_local_files_by_extension(tmp_path: Path):
    for filename, expected_builder in [
        ("calib.jsonl", "json"),
        ("calib.JSONL", "json"),
        ("calib.json", "json"),
        ("calib.jsonl.gz", "json"),
        ("calib.parquet", "parquet"),
        ("calib.arrow", "arrow"),
    ]:
        f = tmp_path / filename
        f.write_text("{}\n")
        res = resolve_calibration_source(
            str(f), supported_datasets=_FAKE_SUPPORTED, dataset_combos=_FAKE_COMBOS
        )
        assert res.kind == "local_file"
        assert res.builder == expected_builder
        assert res.data_files == [str(f)]


def test_resolve_unsupported_local_file_raises(tmp_path: Path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    with pytest.raises(ValueError, match="Unsupported calibration file extension"):
        resolve_calibration_source(
            str(bad), supported_datasets=_FAKE_SUPPORTED, dataset_combos=_FAKE_COMBOS
        )


def test_resolve_missing_local_path_fails_fast():
    for missing in ("/nonexistent/path/calib.jsonl", "./does_not_exist/data", "missing.parquet"):
        with pytest.raises(FileNotFoundError, match="does not exist"):
            resolve_calibration_source(
                missing, supported_datasets=_FAKE_SUPPORTED, dataset_combos=_FAKE_COMBOS
            )


def test_resolve_local_arrow_save_to_disk(tmp_path: Path):
    arrow_dir = tmp_path / "my_saved_ds"
    arrow_dir.mkdir()
    (arrow_dir / "dataset_info.json").write_text("{}")
    res = resolve_calibration_source(
        str(arrow_dir), supported_datasets=_FAKE_SUPPORTED, dataset_combos=_FAKE_COMBOS
    )
    assert res.kind == "local_arrow"
    assert res.path == arrow_dir


def test_resolve_local_hf_mirror_case_insensitive_org_repo(tmp_path: Path):
    mirror = tmp_path / "nvidia" / "Nemotron-Post-Training-Dataset-v2"
    mirror.mkdir(parents=True)
    res = resolve_calibration_source(
        str(mirror), supported_datasets=_FAKE_SUPPORTED, dataset_combos=_FAKE_COMBOS
    )
    assert res.kind == "local_mirror"
    assert res.registered_key == "nemotron-post-training-dataset-v2"


def test_resolve_custom_dir_does_not_falsely_match_registered_basename(tmp_path: Path):
    # Custom directory named "c4" containing plain JSONL shards (no HF mirror metadata)
    custom = tmp_path / "custom_org" / "c4"
    custom.mkdir(parents=True)
    shard = custom / "part0.jsonl"
    shard.write_text('{"text": "hello"}\n')
    res = resolve_calibration_source(
        str(custom), supported_datasets=_FAKE_SUPPORTED, dataset_combos=_FAKE_COMBOS
    )
    assert res.kind == "local_dir"
    assert res.builder == "json"
    assert res.data_files == [str(shard)]


def test_resolve_local_dir_prefers_parquet_over_metadata_json(tmp_path: Path):
    d = tmp_path / "shards"
    d.mkdir()
    (d / "README.md").write_text("# readme")
    (d / "meta.json").write_text("{}")
    pq = d / "train-000.parquet"
    pq.write_bytes(b"PAR1")
    res = resolve_calibration_source(
        str(d), supported_datasets=_FAKE_SUPPORTED, dataset_combos=_FAKE_COMBOS
    )
    assert res.kind == "local_dir"
    assert res.builder == "parquet"
    assert res.data_files == [str(pq)]


def test_resolve_empty_local_dir_raises(tmp_path: Path):
    empty = tmp_path / "empty_dir"
    empty.mkdir()
    (empty / "README.md").write_text("docs only")
    with pytest.raises(ValueError, match="no supported data files"):
        resolve_calibration_source(
            str(empty), supported_datasets=_FAKE_SUPPORTED, dataset_combos=_FAKE_COMBOS
        )


def test_resolve_combo_with_offline_local_root(tmp_path: Path):
    (tmp_path / "abisee" / "cnn_dailymail").mkdir(parents=True)
    res = resolve_calibration_source(
        "cnn_nemotron_v2_mix",
        supported_datasets=_FAKE_SUPPORTED,
        dataset_combos=_FAKE_COMBOS,
        local_root=tmp_path,
    )
    assert res.kind == "combo"
    assert res.combo_members == [
        str(tmp_path / "abisee" / "cnn_dailymail"),
        "nemotron-post-training-dataset-v2",
    ]


def test_resolve_registered_case_insensitive_and_hf_hub():
    reg = resolve_calibration_source(
        "CNN_DailyMail", supported_datasets=_FAKE_SUPPORTED, dataset_combos=_FAKE_COMBOS
    )
    assert reg.kind == "registered"
    assert reg.registered_key == "cnn_dailymail"

    hub = resolve_calibration_source(
        "some-org/custom-dataset", supported_datasets=_FAKE_SUPPORTED, dataset_combos=_FAKE_COMBOS
    )
    assert hub.kind == "hf_hub"


def test_jsonl_fallback_and_packing(tmp_path: Path):
    f = tmp_path / "mixed.jsonl"
    rows = [
        {"text": "Hello world from calibration"},
        {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hey"}]},
        {"conversations": [{"from": "human", "value": "Q"}, {"from": "gpt", "value": "A"}]},
    ]
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    tok = _DummyTokenizer()
    texts = _read_jsonl_files_fallback([str(f)], num_samples=10, tokenizer=tok, apply_chat_template=False)
    assert len(texts) == 3
    assert "user: Hi" in texts[1]
    assert "assistant: A" in texts[2]

    sliced = _slice_random_offset(["x" * 200], max_sequence_length=30, seed=42)
    assert len(sliced[0]) == 40

    ids, mask = _pack_texts_into_tensor(texts, tok, num_samples=2, seq_length=16)
    assert ids.shape == (2, 16)
    assert mask.shape == (2, 16)

    empty_ids, empty_mask = _pack_texts_into_tensor([], tok, num_samples=2, seq_length=16)
    assert empty_ids.shape == (0, 16)
    assert empty_mask.shape == (0, 16)


def test_extract_text_rejects_unknown_schema():
    with pytest.raises(ValueError, match="Could not auto-detect text field"):
        _extract_text_from_sample({"foo": 123}, _DummyTokenizer())
