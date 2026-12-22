# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/tests/unit_tests/data/packing/test_parquet.py
# Source license: Apache-2.0.
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Integration tests for GPTSFTPackedParquetDataset.

These tests create real Parquet files and exercise the dataset end-to-end,
covering _locate_row, row-group caching, multi-file support, schema validation,
and the validate_row helper.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

# Optional dependency — skip the entire module when pyarrow is missing.
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from megatron.bridge.data.packing.parquet import GPTSFTPackedParquetDataset, write_packed_parquet
from megatron.bridge.data.packing.paths import _resolve_parquet_paths, is_packed_parquet_file

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tokenizer_mock():
    """Return a minimal tokenizer mock sufficient for GPTSFTPackedDataset."""
    tok = MagicMock()
    tok.eos_id = 0
    tok.eod = 0
    tok.pad_id = 0
    return tok


def _make_packed_row(n_tokens: int = 64, n_seqs: int = 2):
    """Build a single packed-row dict.

    Returns input_ids, loss_mask, and seq_start_id with valid invariants.
    """
    assert n_seqs >= 1
    tokens_per_seq = n_tokens // n_seqs
    seq_start_id = [i * tokens_per_seq for i in range(n_seqs)]
    return {
        "input_ids": list(range(1, n_tokens + 1)),
        "loss_mask": [1] * n_tokens,
        "seq_start_id": seq_start_id,
    }


def _write_parquet(path: str | Path, rows: list[dict], row_group_size: int = 500):
    """Write a list of packed-row dicts to a Parquet file."""
    table = pa.table(
        {
            "input_ids": [row["input_ids"] for row in rows],
            "loss_mask": [row["loss_mask"] for row in rows],
            "seq_start_id": [row["seq_start_id"] for row in rows],
        }
    )
    pq.write_table(table, str(path), row_group_size=row_group_size)


# ---------------------------------------------------------------------------
# Tests: write_packed_parquet
# ---------------------------------------------------------------------------


def test_long_packs_limit_random_read_size_and_preserve_rows(tmp_path):
    path = tmp_path / "long.idx.parquet"
    rows = [_make_packed_row(n_tokens=131072) for _ in range(9)]
    for i, row in enumerate(rows):
        row["input_ids"][0] = i
    write_packed_parquet(rows, path)

    packed = pq.ParquetFile(path)
    assert packed.num_row_groups == 2
    for group, offset in [(1, 8), (0, 0)]:
        table = packed.read_row_group(group)
        assert table.num_rows <= 8
        assert table.slice(0, 1).to_pylist() == [rows[offset]]


def test_write_packed_parquet_normalizes_mixed_loss_mask_types(tmp_path):
    rows = [_make_packed_row(n_tokens=4, n_seqs=1)]
    rows[0]["loss_mask"] = [True, False, 1, 0]
    path = tmp_path / "mixed-loss-mask.idx.parquet"

    write_packed_parquet(rows, path)

    table = pq.read_table(path)
    assert table.schema.field("loss_mask").type == pa.list_(pa.int8())
    assert table.column("loss_mask").to_pylist() == [[1, 0, 1, 0]]


@pytest.mark.parametrize("extension", ["npy", "idx.parquet"])
def test_single_packed_sample_with_optional_alignment(tmp_path, extension):
    from megatron.bridge.data.builders.gpt_sft import build_gpt_sft_split

    path = tmp_path / f"one.{extension}"
    rows = [_make_packed_row(n_tokens=8)]
    if extension == "npy":
        np.save(path, rows)
    else:
        write_packed_parquet(rows, path)
    dataset = build_gpt_sft_split(
        path,
        tokenizer=_make_tokenizer_mock(),
        seq_length=16,
        memmap_workers=1,
        seed=123,
        packed_sequence_size=16,
        pad_seq_to_mult=None,
        dataset_kwargs={"max_num_samples": 1, "pad_to_max_length": True},
    )
    assert len(dataset) == 1
    assert dataset.collate_fn([dataset[0]])["tokens"].shape == (1, 16)


@pytest.mark.parametrize("alignment", [1, 8])
@pytest.mark.parametrize("extension", ["npy", "idx.parquet"])
@pytest.mark.parametrize("answer_only", [False, True])
@pytest.mark.parametrize("add_eos", [False, True])
@pytest.mark.parametrize("completion", ["answer", ""])
def test_offline_packing_preserves_loss_with_shared_bos_eos(
    tmp_path, monkeypatch, alignment, extension, answer_only, add_eos, completion
):
    import torch

    from megatron.bridge.data.builders.gpt_sft import build_gpt_sft_split
    from megatron.bridge.data.packing.offline import prepare_gpt_sft_packed_data

    # Each distributed test rank has its own source directory. The JSONL dataset otherwise
    # indexes it on global rank 0 only and waits for the other ranks at barriers.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    tokenizer = SimpleNamespace(
        bos_id=0,
        eos_id=0,
        eod=0,
        pad_id=0,
        tokenize=lambda text: [
            {"hello": 10, "eos": 0, "answer": 20}[word] for word in text.split()
        ],
    )
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"input": "hello eos", "output": completion}) + "\n")
    options = {
        "add_bos": True,
        "add_eos": add_eos,
        "answer_only_loss": answer_only,
        "pad_to_max_length": True,
    }
    build_kwargs = dict(
        tokenizer=tokenizer, seq_length=16, memmap_workers=1, seed=123, dataset_kwargs=options
    )
    unpacked = build_gpt_sft_split(source, packed_sequence_size=-1, **build_kwargs)
    expected = unpacked.collate_fn([unpacked[0]])
    output = tmp_path / f"packed.{extension}"
    prepare_gpt_sft_packed_data(
        source,
        output,
        tmp_path / "metadata.json",
        packed_sequence_size=16,
        tokenizer=tokenizer,
        max_seq_length=16,
        seed=123,
        dataset_kwargs=options,
        pad_seq_to_mult=alignment,
        num_tokenizer_workers=1,
        dataset_builder=build_gpt_sft_split,
    )
    packed = build_gpt_sft_split(
        output, packed_sequence_size=16, pad_seq_to_mult=alignment, **build_kwargs
    )
    actual = packed.collate_fn([packed[0]])
    expected_labels = [10, 0] + ([20] if completion else []) + ([0] if add_eos else [])
    target_count = len(expected_labels)
    assert actual["labels"][0, :target_count].tolist() == expected_labels
    for name in ("tokens", "labels", "loss_mask"):
        assert actual[name][0, :target_count].tolist() == expected[name][0, :target_count].tolist()
    assert actual["loss_mask"][0, target_count:].sum() == 0
    expected_mask = ([0, 0] + [1] * (target_count - 2)) if answer_only else [1] * target_count
    assert actual["loss_mask"][0, :target_count].tolist() == expected_mask
    assert packed[0]["seq_lengths"] == [target_count]
    if alignment > 1:
        assert actual["cu_seqlens_q"][0, 1] == target_count
    assert packed.collate_fn([packed[-1]])["loss_mask"].sum() == 0
    packed.enable_global_batch_packing = True
    sequences = packed.collate_fn([packed[0]])
    assert len(sequences) == 1
    assert sequences[0]["labels"].tolist() == expected_labels
    assert sequences[0]["loss_mask"].tolist() == expected_mask


@pytest.mark.parametrize("alignment", [1, 8])
def test_offline_packing_caps_long_content_and_masks_alignment(tmp_path, alignment):
    from megatron.bridge.data.packing.offline import prepare_gpt_sft_packed_data

    class TokenizedRows:
        tokenizer = SimpleNamespace(eod=0)
        pad_seq_length_to_mult = alignment

        def __len__(self):
            return 2

        def __getitem__(self, index):
            if index == 0:
                # Legacy mask: prompt 10, answer 20, real EOS 0; alignment EOS is not a target.
                return {"input_ids": [10, 20, 0], "answer_start_idx": 1}
            return {"input_ids": list(range(1, 40)), "loss_mask": [1] * 39}

    output = tmp_path / "packed.idx.parquet"
    metadata = tmp_path / "packed.json"
    prepare_gpt_sft_packed_data(
        "unused",
        output,
        metadata,
        packed_sequence_size=16,
        tokenizer=SimpleNamespace(eos_id=0),
        max_seq_length=16,
        seed=123,
        pad_seq_to_mult=alignment,
        num_tokenizer_workers=1,
        dataset_builder=lambda *args, **kwargs: TokenizedRows(),
    )
    rows = pq.read_table(output).to_pylist()
    assert len(rows) == 2 and metadata.is_file()
    assert any(row["input_ids"] == list(range(1, 18)) for row in rows)
    short = next(row for row in rows if row["input_ids"][0] == 10)
    assert short["loss_mask"][:2] == [1, 1]
    if alignment == 8:
        assert short["loss_mask"][2:9] == [0] * 7
    assert all(len(row["input_ids"]) - len(row["seq_start_id"]) <= 16 for row in rows)


def test_packing_bounds_and_string_metadata(tmp_path):
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetBuilder, GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs

    config = GPTSFTDatasetConfig(
        dataset_root=str(tmp_path),
        seq_length=16,
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(packed_sequence_size=8),
        do_test=False,
    )
    with pytest.raises(ValueError, match="seq_length must not exceed"):
        config.validate()
    config.offline_packing_specs.max_single_sequence_length = 8
    config.offline_packing_specs.packed_metadata_path = str(tmp_path / "metadata.json")
    config.validate()
    builder = GPTSFTDatasetBuilder(config, _make_tokenizer_mock())
    assert builder.pack_metadata == tmp_path / "metadata.json"


@pytest.mark.flaky_in_dev  # Segfaults in a forked worker after the Beam tests; see #10927.
@pytest.mark.parametrize("template_source", ["dataset_kwargs", "tokenizer_metadata"])
def test_automatic_chat_packing_uses_split_local_template(tmp_path, monkeypatch, template_source):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from megatron.bridge.data.base import DatasetBuildContext
    from megatron.bridge.data.builders import gpt_sft
    from megatron.bridge.data.conversation_processing import get_processor_tokenizer
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.utils import get_dataset_provider
    from megatron.core.tokenizers.text.text_tokenizer import MegatronTokenizerText

    template = (
        "{% for message in messages %}{% if message['role'] == 'assistant' %}"
        "{% generation %}{{ 'original ' + message['content'] }}{% endgeneration %}"
        "{% else %}{{ message['content'] + ' ' }}{% endif %}{% endfor %}"
    )
    override = template.replace("original", "override")
    backend = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "[EOS]": 1, "hello": 2, "answer": 3, "original": 4, "override": 5},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    raw = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        eos_token="[EOS]",
        pad_token="[EOS]",
        chat_template=template,
    )
    tokenizer_path = tmp_path / "tokenizer"
    raw.save_pretrained(tokenizer_path)
    tokenizer = MegatronTokenizerText(
        str(tokenizer_path), {"library": "huggingface", "chat_template": template}
    )
    conversation = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "answer"},
    ]
    for split in ("training", "validation"):
        (tmp_path / f"{split}.jsonl").write_text(json.dumps({"messages": conversation}) + "\n")
    # Each rank owns a separate temporary dataset and its automatic-packing artifacts.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(gpt_sft, "get_rank_safe", lambda: 0)
    config = gpt_sft.GPTSFTDatasetConfig(
        dataset_root=str(tmp_path),
        seq_length=16,
        memmap_workers=1,
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(
            packed_sequence_size=16, num_tokenizer_workers=1, pad_seq_to_mult=1
        ),
        dataset_kwargs={"chat": True},
        do_test=False,
    )
    previous_paths = None
    for selected_template, expected_ids in ((template, [2, 4, 3]), (override, [2, 5, 3])):
        if template_source == "dataset_kwargs":
            config.dataset_kwargs["chat_template"] = selected_template
        else:
            tokenizer = MegatronTokenizerText(
                str(tokenizer_path), {"library": "huggingface", "chat_template": selected_template}
            )
        context = DatasetBuildContext(1, 1, 0, tokenizer=tokenizer)
        original_options = dict(config.dataset_kwargs)
        original_template = tokenizer.chat_template
        for build in range(2):  # Materialize both splits, then reload the cached artifacts.
            train, valid, disabled = get_dataset_provider(config)(
                context.sample_counts, config, native_context=context
            )
            assert disabled is None
            paths = [dataset._parquet_paths[0] for dataset in (train, valid)]
            if build == 0:
                assert paths != previous_paths
            else:
                assert paths == previous_paths
            previous_paths = paths
            for dataset in (train, valid):
                row = pq.read_table(dataset._parquet_paths[0]).to_pylist()[0]
                assert row["input_ids"] == expected_ids
                assert row["loss_mask"][:2] == [1, 1]
                batch = dataset.collate_fn([dataset[0]])
                assert batch["tokens"][0, :2].tolist() == expected_ids[:2]
                assert batch["labels"][0, :2].tolist() == expected_ids[1:]
            assert config.dataset_kwargs == original_options
            assert tokenizer.chat_template == original_template
            assert tokenizer._tokenizer.chat_template == template
            assert get_processor_tokenizer(tokenizer).chat_template == template


# ---------------------------------------------------------------------------
# Tests: is_packed_parquet_file
# ---------------------------------------------------------------------------


class TestIsPackedParquetFile:
    def test_direct_idx_parquet(self):
        assert is_packed_parquet_file("data.idx.parquet") is True

    def test_direct_idx_pq(self):
        assert is_packed_parquet_file("data.idx.pq") is True

    def test_glob_pattern(self):
        assert is_packed_parquet_file("shard_*.idx.parquet") is True

    def test_regular_parquet_rejected(self):
        assert is_packed_parquet_file("data.parquet") is False

    def test_case_insensitive(self):
        assert is_packed_parquet_file("DATA.IDX.PARQUET") is True


# ---------------------------------------------------------------------------
# Tests: _resolve_parquet_paths
# ---------------------------------------------------------------------------


class TestResolveParquetPaths:
    def test_single_file(self, tmp_path):
        f = tmp_path / "data.idx.parquet"
        _write_parquet(f, [_make_packed_row()])
        paths = _resolve_parquet_paths(str(f))
        assert paths == [str(f)]

    def test_glob_pattern(self, tmp_path):
        for i in range(3):
            f = tmp_path / f"shard_{i:03d}.idx.parquet"
            _write_parquet(f, [_make_packed_row()])
        paths = _resolve_parquet_paths(str(tmp_path / "shard_*.idx.parquet"))
        assert len(paths) == 3
        assert paths == sorted(paths)

    def test_directory(self, tmp_path):
        for i in range(2):
            _write_parquet(tmp_path / f"s{i}.idx.parquet", [_make_packed_row()])
        paths = _resolve_parquet_paths(str(tmp_path))
        assert len(paths) == 2

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(ValueError, match="not found"):
            _resolve_parquet_paths(str(tmp_path / "nonexistent.idx.parquet"))

    def test_empty_dir_raises(self, tmp_path):
        with pytest.raises(ValueError, match="No Parquet files found"):
            _resolve_parquet_paths(str(tmp_path))


# ---------------------------------------------------------------------------
# Tests: GPTSFTPackedParquetDataset
# ---------------------------------------------------------------------------


def _make_dataset(file_path, max_num_samples=None, **kwargs):
    """Construct a GPTSFTPackedParquetDataset with minimal config."""
    return GPTSFTPackedParquetDataset(
        file_path=str(file_path),
        tokenizer=_make_tokenizer_mock(),
        max_seq_length=4096,
        max_num_samples=max_num_samples,
        pad_to_max_length=False,
        add_bos=False,
        add_eos=False,
        add_sep=False,
        seed=42,
        answer_only_loss=True,
        truncation_field="input",
        prompt_template="{input} {answer}",
        return_cu_seqlen=True,
        **kwargs,
    )


class TestPackedParquetDatasetSingleFile:
    """Tests using a single Parquet file."""

    @pytest.fixture()
    def parquet_file(self, tmp_path):
        rows = [_make_packed_row(n_tokens=64, n_seqs=2) for _ in range(10)]
        path = tmp_path / "data.idx.parquet"
        _write_parquet(path, rows, row_group_size=5)
        return path

    def test_len(self, parquet_file):
        ds = _make_dataset(parquet_file)
        assert len(ds) == 10

    def test_getitem_returns_expected_keys(self, parquet_file):
        ds = _make_dataset(parquet_file)
        sample = ds[0]
        assert "input_ids" in sample
        assert "loss_mask" in sample
        assert "seq_boundaries" in sample

    def test_getitem_seq_boundaries(self, parquet_file):
        ds = _make_dataset(parquet_file)
        sample = ds[0]
        # seq_start_id was [0, 32], so boundaries should be [0, 32, 64]
        assert sample["seq_boundaries"] == [0, 32, 64]

    def test_getitem_all_rows(self, parquet_file):
        ds = _make_dataset(parquet_file)
        for i in range(len(ds)):
            sample = ds[i]
            assert len(sample["input_ids"]) == 64
            assert len(sample["loss_mask"]) == 64

    def test_negative_index_zeroes_loss_mask(self, parquet_file):
        ds = _make_dataset(parquet_file)
        sample = ds[-1]
        assert all(m == 0 for m in sample["loss_mask"])

    def test_max_num_samples(self, parquet_file):
        ds = _make_dataset(parquet_file, max_num_samples=5)
        assert len(ds) == 5

    def test_mapped_negative_index_zeroes_loss_mask(self, parquet_file):
        ds = _make_dataset(parquet_file, max_num_samples=5)

        sample = ds[-1]

        assert ds.samples_mapping is not None
        assert all(m == 0 for m in sample["loss_mask"])

    def test_oversampling(self, parquet_file):
        ds = _make_dataset(parquet_file, max_num_samples=25)
        assert len(ds) == 25
        # Should be able to iterate all
        for i in range(len(ds)):
            ds[i]


class TestPackedParquetDatasetMultiFile:
    """Tests using multiple Parquet files."""

    def test_optional_lengths_with_legacy_shards(self, tmp_path):
        legacy = _make_packed_row(n_tokens=8)
        explicit = {**legacy, "seq_lengths": [2, 3]}
        write_packed_parquet([legacy], tmp_path / "0.idx.parquet")
        write_packed_parquet([legacy, explicit], tmp_path / "1.idx.parquet")
        dataset = _make_dataset(str(tmp_path))
        assert dataset[0]["seq_lengths"] is None
        assert dataset[1]["seq_lengths"] is None
        assert dataset[2]["seq_lengths"] == [2, 3]

    @pytest.fixture()
    def multi_parquet(self, tmp_path):
        # 3 shards with 5, 10, 7 rows respectively
        counts = [5, 10, 7]
        for i, n in enumerate(counts):
            rows = [_make_packed_row(n_tokens=32, n_seqs=1) for _ in range(n)]
            _write_parquet(tmp_path / f"shard_{i:03d}.idx.parquet", rows, row_group_size=4)
        return tmp_path

    def test_total_len(self, multi_parquet):
        ds = _make_dataset(str(multi_parquet / "shard_*.idx.parquet"))
        assert len(ds) == 22

    def test_getitem_across_files(self, multi_parquet):
        ds = _make_dataset(str(multi_parquet / "shard_*.idx.parquet"))
        for i in range(len(ds)):
            sample = ds[i]
            assert len(sample["input_ids"]) == 32

    def test_locate_row_boundaries(self, multi_parquet):
        ds = _make_dataset(str(multi_parquet / "shard_*.idx.parquet"))
        # Row 0 -> file 0, row 4 -> file 0, row 5 -> file 1, row 15 -> file 2
        file_idx_0, _, _ = ds._locate_row(0)
        file_idx_4, _, _ = ds._locate_row(4)
        file_idx_5, _, _ = ds._locate_row(5)
        file_idx_15, _, _ = ds._locate_row(15)
        assert file_idx_0 == 0
        assert file_idx_4 == 0
        assert file_idx_5 == 1
        assert file_idx_15 == 2


class TestPackedParquetDatasetRowGroupCache:
    """Tests for row-group caching behavior."""

    @pytest.fixture()
    def parquet_file(self, tmp_path):
        rows = [_make_packed_row(n_tokens=16, n_seqs=1) for _ in range(20)]
        path = tmp_path / "data.idx.parquet"
        _write_parquet(path, rows, row_group_size=5)
        return path

    def test_cache_reuse_within_row_group(self, parquet_file):
        ds = _make_dataset(parquet_file)
        ds[0]  # Load row group 0
        cached_table = ds._cached_row_group_table
        ds[1]  # Same row group
        assert ds._cached_row_group_table is cached_table

    def test_cache_eviction_on_new_row_group(self, parquet_file):
        ds = _make_dataset(parquet_file)
        ds[0]  # Row group 0
        old_table = ds._cached_row_group_table
        ds[5]  # Row group 1
        assert ds._cached_row_group_table is not old_table


class TestPackedParquetSchemaValidation:
    """Tests for schema validation during _load_dataset."""

    def test_missing_column_raises(self, tmp_path):
        # Write a parquet file missing 'loss_mask'
        table = pa.table({"input_ids": [[1, 2, 3]], "seq_start_id": [[0]]})
        path = tmp_path / "bad.idx.parquet"
        pq.write_table(table, str(path))

        with pytest.raises(ValueError, match="missing required columns"):
            _make_dataset(path)

    def test_empty_file_raises(self, tmp_path):
        table = pa.table(
            {
                "input_ids": pa.array([], type=pa.list_(pa.int32())),
                "loss_mask": pa.array([], type=pa.list_(pa.int8())),
                "seq_start_id": pa.array([], type=pa.list_(pa.int32())),
            }
        )
        path = tmp_path / "empty.idx.parquet"
        pq.write_table(table, str(path))

        with pytest.raises(ValueError, match="empty"):
            _make_dataset(path)


class TestValidateRow:
    """Tests for the static validate_row method."""

    def test_valid_row(self):
        GPTSFTPackedParquetDataset.validate_row(
            idx=0, input_ids=[1, 2, 3, 4], loss_mask=[1, 1, 0, 1], seq_start_id=[0, 2]
        )

    def test_loss_mask_length_mismatch(self):
        with pytest.raises(ValueError, match="loss_mask length"):
            GPTSFTPackedParquetDataset.validate_row(
                idx=0, input_ids=[1, 2, 3], loss_mask=[1, 1], seq_start_id=[0]
            )

    def test_seq_start_id_not_starting_with_zero(self):
        with pytest.raises(ValueError, match="must start with 0"):
            GPTSFTPackedParquetDataset.validate_row(
                idx=0, input_ids=[1, 2, 3], loss_mask=[1, 1, 1], seq_start_id=[1]
            )

    def test_seq_start_id_empty(self):
        with pytest.raises(ValueError, match="must start with 0"):
            GPTSFTPackedParquetDataset.validate_row(
                idx=0, input_ids=[1, 2, 3], loss_mask=[1, 1, 1], seq_start_id=[]
            )

    def test_seq_start_id_out_of_bounds(self):
        with pytest.raises(ValueError, match=">="):
            GPTSFTPackedParquetDataset.validate_row(
                idx=0, input_ids=[1, 2, 3], loss_mask=[1, 1, 1], seq_start_id=[0, 5]
            )

    def test_seq_start_id_not_non_decreasing(self):
        with pytest.raises(ValueError, match="not non-decreasing"):
            GPTSFTPackedParquetDataset.validate_row(
                idx=0, input_ids=[1, 2, 3, 4], loss_mask=[1, 1, 1, 1], seq_start_id=[0, 3, 1]
            )


class TestPackedParquetClose:
    """Tests for resource cleanup."""

    def test_close_clears_state(self, tmp_path):
        path = tmp_path / "data.idx.parquet"
        _write_parquet(path, [_make_packed_row()])
        ds = _make_dataset(path)
        ds[0]  # Force reader open
        assert len(ds._parquet_files) > 0

        ds.close()
        assert len(ds._parquet_files) == 0
        assert ds._cached_row_group_table is None

    def test_double_close_safe(self, tmp_path):
        path = tmp_path / "data.idx.parquet"
        _write_parquet(path, [_make_packed_row()])
        ds = _make_dataset(path)
        ds.close()
        ds.close()  # Should not raise
