# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for the offline KD v3 format contract, codec, Arrow IPC, and golden fixtures."""

import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

from megatron.training.distillation import reader as replay
from megatron.training.distillation import saver as capture
from megatron.training.distillation import storage as v3_storage
from megatron.training.distillation.format import arrow
from megatron.training.distillation.format import contract as codec
from megatron.training.distillation.format import contract as format_contract
from tests.unit_tests.training.distillation.v3_test_helpers import (
    TEST_BLOCK_BYTES,
    TEST_VOCAB,
    Storage,
    flush_path,
    group_schema,
    groups,
    inputs,
    make_record,
    packed_capture,
    part_path,
    read_blocks,
    read_meta,
    read_part_index,
    reader,
    roundtrip,
    settings,
    tail_masked,
    write_cache,
)

FIXTURES = Path(__file__).resolve().parent / "v3_fixtures"

FIXTURE_VARIANTS = {
    # name: write_cache kwargs
    "u16_causal": dict(vocab_size=4096),
    "u16u8_packed_stripped": dict(
        packed=True, contract={"padding_divisor": 2}, source=tail_masked, gbs=4, mbs=1
    ),
}


def test_capture_owns_a_compact_snapshot():
    source = inputs([0, 1], packed=True)
    source["labels"][0, 0] = -100
    source["cu_seqlens"] = torch.tensor([[0, 4, 8, 8], [0, 2, 8, 8]])
    captured = capture.capture_batch(source)
    assert captured["tokens"].dtype == torch.int32
    assert captured["loss_mask"].dtype == torch.bool
    assert captured["labels"][0] == -100
    assert captured["cu_seqlens"][1].tolist() == [0, 2, 8]
    source["tokens"].fill_(999)
    assert captured["tokens"][0] == 0  # Owned snapshot, not an alias.


def test_fractional_mask_and_integer_overflow():
    source = inputs([0])
    source["loss_mask"][0, 2] = 0.25
    captured = capture.capture_batch(source)
    assert captured["loss_mask"].dtype == torch.float32
    assert captured["loss_mask"][2] == 0.25
    source["tokens"][0, 0] = 1 << 40
    with pytest.raises(ValueError, match="int32"):
        capture.capture_batch(source)


def test_files_are_plain_arrow_ipc_with_settings_in_the_schema(tmp_path):
    storage, metadata = write_cache(tmp_path, iterations=2)
    name = part_path(1, 0, 2)
    table = pa.ipc.open_file(storage.path(name)).read_all()
    assert table.schema.names == [
        "tokens",
        "labels",
        "position_ids",
        "loss_mask",
        "segments",
        "values",
        "indices_low",
        "indices_high",
        "tail",
    ]
    assert json.loads(table.schema.metadata[arrow.META_KEY]) == metadata
    assert table.num_rows == 8 and table.column("tokens")[0].as_py() == list(range(200, 208))
    index = read_part_index(storage, 1, 0, 2)
    assert index["size"] == storage.size(name) and len(index["blocks"]) > 1
    assert sum(block["rows"] for block in index["blocks"]) == 8
    assert read_meta(storage, (0, 2)) == metadata


def test_input_only_reads_fetch_one_prefix_range(tmp_path):
    storage, _ = write_cache(tmp_path, iterations=2)
    name = part_path(0, 0, 2)
    part = read_part_index(storage, 0, 0, 2)
    schema = arrow.load_schema(group_schema(storage, (0, 2), part))
    data = (tmp_path / name).read_bytes()
    for entry in part["blocks"]:
        assert entry["input_length"] < entry["length"]
        offset, size = arrow.block_range(entry, inputs_only=True)
        raw = data[offset : offset + size]
        batch = arrow.read_block_bytes(schema, raw, entry["length"], inputs_only=True)
        assert batch.schema.names == list(arrow.INPUT_COLUMNS)
        inputs_, targets = arrow.decode_block(batch)
        assert targets is None and inputs_["sample_offsets"].numel() == entry["rows"] + 1
        # The prefix alone cannot serve the targets: no other bytes are ever fetched.
        with pytest.raises(ValueError, match="bytes"):
            arrow.read_block_bytes(schema, raw, entry["length"])


def test_binary_and_fractional_loss_masks_share_one_file():
    batches = []
    for weight in (1.0, 0.25):
        source = inputs([0])
        source["loss_mask"][0, 2] = weight
        record = capture.finalize_record(
            capture.capture_batch(source),
            torch.zeros(8, 1),
            torch.zeros(8, 1, dtype=torch.long),
            torch.zeros(8),
            isolated=False,
        )
        batches.append(arrow.samples_batch(*record, vocab_size=8))
    assert batches[0].schema.field("loss_mask").type == pa.large_list(pa.bool_())
    data, _ = arrow.write_file(batches, settings())
    table = pa.ipc.open_file(pa.py_buffer(data)).read_all()
    assert table.schema.field("loss_mask").type == pa.large_list(pa.float32())
    assert table.column("loss_mask").to_pylist() == [
        [0, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 0.25, 1, 1, 1, 1, 1],
    ]


def test_oversized_sample_gets_its_own_block():
    values = torch.zeros(24, 1)  # All of each row's mass is retained.
    record = capture.finalize_record(
        capture.capture_batch(inputs([0, 1, 2])),
        values,
        torch.zeros(24, 1, dtype=torch.long),
        codec.tail_logprob(values),
        isolated=False,
    )
    _, index, decoded = roundtrip(*record, block_bytes=1)
    assert [block["rows"] for block in index["blocks"]] == [1, 1, 1]
    assert [block["supervised"] for block in index["blocks"]] == [7, 7, 7]
    assert [inputs_["tokens"].tolist() for inputs_, _ in decoded][1] == list(range(100, 108))


def test_tail_is_the_full_precision_mass_outside_retained_entries():
    full = torch.tensor([[3.0, 1.0, 0.5, -2.0, -4.0]]).log_softmax(-1)
    head = full[:, :3]
    assert torch.allclose(codec.tail_logprob(head), full[:, 3:].logsumexp(-1))
    # Sentinel entries are not retained, so their mass stays in the tail.
    masked = head.clone()
    masked[0, 2] = codec.LOGPROB_SENTINEL
    assert torch.allclose(codec.tail_logprob(masked), full[:, 2:].logsumexp(-1))
    # A fully retained distribution has no tail; a row with nothing retained is all tail.
    assert codec.tail_logprob(full).item() == codec.LOGPROB_SENTINEL
    assert codec.tail_logprob(torch.full((1, 2), codec.LOGPROB_SENTINEL)).item() == 0
    # Rounding the head to fp16 first distorts a small tail; the stored fp32 tail does not.
    confident = torch.tensor([[9.0, 5.0, 4.5, 4.0, 3.0, 2.0, 2.0]]).log_softmax(-1)
    exact = confident[:, 6:].logsumexp(-1)  # About 0.09% of the mass.
    rounded = codec.tail_logprob(confident[:, :6].to(torch.float16))
    assert (rounded - exact).abs() > 0.01  # Off by about 2% of the tail mass.
    assert torch.allclose(codec.tail_logprob(confident[:, :6]), exact, atol=1e-4)


@pytest.mark.parametrize(
    "case",
    [
        "tail_mass",
        "tail_nan_value",
        "tail_nan",
        "tail_dtype",
        "tail_shape",
        "target_bounds",
        "target_shape",
        "target_high_shape",
        "target_integer_values",
        "encode_below_sentinel",
        "encode_sentinel_with_real_value",
        "encode_above_vocab",
    ],
)
def test_malformed_targets_tails_and_ids_rejected(case):
    if case.startswith("tail_"):
        values = torch.tensor([[0.6, 0.3]]).log()
        indices = torch.tensor([[0, 1]])
        tail = torch.tensor([0.1]).log()
        stored = values.clone()
        codec.check_targets(values, indices, tail, vocab_size=4)
        assert torch.equal(values, stored)  # The check must not modify float32 values.
        if case == "tail_mass":
            tail = torch.tensor([0.5]).log()
        elif case == "tail_nan_value":
            values[0, 1] = float("nan")
        elif case == "tail_nan":
            tail = torch.tensor([float("nan")])
        elif case == "tail_dtype":
            tail = tail.double()
        else:
            tail = torch.zeros(2)
        with pytest.raises(ValueError, match="tail"):
            codec.check_targets(values, indices, tail, vocab_size=4)
    elif case.startswith("target_"):
        values, indices, tail = torch.zeros(1, 2), torch.tensor([[0, 65538]]), torch.zeros(1)
        if case == "target_bounds":  # ID 65538 is not a token of a 65537-entry tokenizer.
            with pytest.raises(ValueError, match="not a token"):
                codec.check_targets(values, indices, tail, vocab_size=65537)
            # An unselected (sentinel) entry may carry any index.
            values = torch.tensor([[0.0, codec.LOGPROB_SENTINEL]])
            codec.check_targets(
                values, indices, torch.full((1,), codec.LOGPROB_SENTINEL), vocab_size=65537
            )
        elif case == "target_shape":
            with pytest.raises(ValueError, match="Malformed"):
                codec.check_targets(values[:, :1], indices, tail, vocab_size=None)
        elif case == "target_high_shape":
            with pytest.raises(ValueError, match="Malformed"):
                codec.join_indices(np.zeros((1, 2), np.uint16), np.zeros((1, 1), np.uint8))
        else:
            with pytest.raises(ValueError, match="Malformed"):
                codec.check_targets(indices, indices, tail, vocab_size=None)
    else:
        index, value = {
            "encode_below_sentinel": (-2, -1000.0),
            "encode_sentinel_with_real_value": (-1, -1.0),
            "encode_above_vocab": (65537, -1.0),
        }[case]
        with pytest.raises(ValueError, match="vocabulary index"):
            codec.split_indices(np.array([[index]]), np.array([[value]]), vocab_size=65537)


def test_targets_outside_the_tokenizer_are_rejected(tmp_path):
    storage, metadata = write_cache(tmp_path, iterations=2, vocab_size=4096)
    full = reader(storage, metadata, vocab_size=4096)
    try:
        assert full.samples([1], 2)[0]["teacher_values"].min() > -1000
    finally:
        full.close()
    # Sample 1's targets are tokens 101..107, which a 104-entry tokenizer lacks (both u16).
    small = reader(storage, metadata, vocab_size=104)
    try:
        with pytest.raises(ValueError, match="not a token of the 104-entry tokenizer"):
            small.samples([0, 1], 2)
    finally:
        small.close()


def test_targets_are_stored_only_where_loss_is_applied():
    # A conversation: prompt (0), answer (1), next prompt (0), answer, trailing padding.
    weights = [0, 0, 1, 1, 0, 0, 1, 0]
    source = inputs([0])
    source["loss_mask"] = torch.tensor([weights], dtype=torch.float32)
    captured = capture.capture_batch(source)
    ids = captured["tokens"].long().reshape(-1, 1)
    values = (0.5 + (ids % 7).float() / 20).log()
    record, kept, kept_ids, kept_tail = capture.finalize_record(
        captured, values, ids, codec.tail_logprob(values), isolated=False
    )
    assert record["tokens"].tolist() == [0, 1, 2, 3, 4, 5, 6]  # Only the padding is stripped.
    assert kept_ids.reshape(-1).tolist() == [2, 3, 6]  # Context tokens carry no targets.
    _, _, [(inputs_, targets)] = roundtrip(record, kept, kept_ids, kept_tail)
    with pytest.raises(ValueError, match="one row per nonzero loss weight"):
        arrow.samples_batch(record, kept[:2], kept_ids[:2], kept_tail[:2], vocab_size=1 << 17)
    assert torch.equal(targets[1].reshape(-1), kept_ids.reshape(-1))
    sample = {field: inputs_[field] for field in capture.TOKEN_FIELDS}
    sample.update(
        segments=inputs_["segment_lengths"],
        sample_id=0,
        teacher_values=targets[0],
        teacher_indices=targets[1],
        teacher_tail=targets[2],
    )
    batch = replay.collate_samples([sample], 8)
    replayed = batch["_kd_indices"][0].reshape(-1)
    assert replayed.tolist() == [0, 0, 2, 3, 0, 0, 6, 0]
    tail = batch["_kd_tail"][0].reshape(-1)
    assert torch.equal(tail[[2, 3, 6]], kept_tail)
    assert (tail[[0, 1, 4, 5, 7]] == 0).all()
    assert (batch["_kd_values"][0].reshape(-1)[[0, 1, 4, 5, 7]] == codec.LOGPROB_SENTINEL).all()


@pytest.mark.parametrize(
    "vocab_size,encoding",
    [(1, "u16"), (65536, "u16"), (65537, "u16+u8"), (1 << 17, "u16+u8"), (1 << 24, "u16+u8")],
)
def test_index_encoding_roundtrip(vocab_size, encoding):
    indices = torch.tensor([[0, vocab_size - 1, -1, 0, vocab_size - 1]])
    values = torch.tensor([[-1.0, -2.0, -1000.0, -3.0, -4.0]])
    low, high = codec.split_indices(indices.numpy(), values.numpy(), vocab_size=vocab_size)
    assert low.dtype == np.uint16 and (high is None) == (encoding == "u16")
    if high is not None:
        assert high.dtype == np.uint8 and high.shape == indices.shape
    record = {
        "sample_offsets": torch.tensor([0, 1]),
        "tokens": torch.tensor([0]),
        "labels": torch.tensor([0]),
        "position_ids": torch.tensor([0]),
        "loss_mask": torch.tensor([True]),
        "segment_lengths": torch.tensor([1]),
        "segment_counts": torch.tensor([1]),
    }
    _, _, [(_, (restored, ids, _))] = roundtrip(
        record, values, indices, codec.tail_logprob(values), vocab_size=vocab_size
    )
    assert torch.equal(restored, values)
    keep = values != -1000.0
    assert torch.equal(ids[keep], indices[keep])
    # The -1 selection sentinel decodes to all ones; validity comes from the logprob sentinel.
    assert ids[0, 2] == (0xFFFF if encoding == "u16" else 0xFFFFFF)


@pytest.mark.parametrize("vocab_size", [0, -1, (1 << 24) + 1, 1.5, True])
def test_index_encoding_rejects_invalid_vocab_size(vocab_size):
    with pytest.raises(ValueError, match="vocabulary size"):
        codec.index_encoding_for_vocab(vocab_size)


@pytest.mark.parametrize(
    "kind,spec,match",
    [
        *[
            ("missing", key, f"missing required settings: {key}")
            for key in (*codec.REQUIRED_KEYS, *codec.REPLAY_KEYS)
        ],
        ("invalid", {"attention_mode": "unknown"}, None),
        ("invalid", {"prefix_stable": "yes"}, None),
        ("invalid", {"features": "images"}, None),
        ("invalid", {"features": ["images"]}, None),
        ("invalid", {"tokenizer": {}}, None),
        ("invalid", {"first_iteration": -1}, None),
        ("invalid", {"global_batch_size": 0}, None),
    ],
)
def test_metadata_contract_rejects_missing_or_invalid_required_settings(kind, spec, match):
    if kind == "missing":
        metadata = settings()
        del metadata["contract"][spec]
    else:
        metadata = settings(contract=spec)
    with pytest.raises(ValueError, match=match):
        codec.validate_metadata(metadata)


def test_recorded_settings_and_provenance_are_optional():
    metadata = settings()
    del metadata["recorded"], metadata["provenance"]
    codec.validate_metadata(metadata)
    # A corpus file (another producer) needs no replay layout.
    for key in codec.REPLAY_KEYS:
        del metadata["contract"][key]
    codec.validate_metadata(metadata, replay=False)


def test_required_and_recorded_comparisons():
    base = settings()
    assert codec.mismatched_settings(settings(provenance={"save_interval": 4}), base) == ([], [])
    assert codec.mismatched_settings(settings(contract={"seq_length": 16}), base) == (
        [],
        ["seq_length"],
    )
    assert codec.mismatched_settings(
        settings(contract={"writers": 4}, recorded={"teacher": "other", "seed": 1}), base
    ) == (["writers"], ["seed", "teacher"])


@pytest.mark.parametrize(
    "sft,inter_document,reset,create,expected",
    [
        (False, False, False, False, "causal"),
        (False, False, False, True, "causal"),
        (False, False, True, False, "causal"),
        (False, False, True, True, "causal_eod_reset"),
        (True, False, False, False, "isolated_segments"),
        (False, True, False, False, "isolated_segments"),
    ],
)
def test_effective_attention_mode(sft, inter_document, reset, create, expected):
    assert (
        capture.attention_mode_for_layout(
            sft=sft,
            inter_document_masking=inter_document,
            reset_attention_mask=reset,
            create_attention_mask=create,
        )
        == expected
    )
    codec.validate_metadata(settings(contract={"attention_mode": expected}))


def test_tokenizer_fingerprint_is_canonical():
    vocab = {"a": 0, "b": 1, "c": 2}
    first = codec.tokenizer_fingerprint(vocab, 3)
    assert first == codec.tokenizer_fingerprint(dict(reversed(vocab.items())), 3)
    assert first != codec.tokenizer_fingerprint({**vocab, "d": 3}, 4)
    assert first != codec.tokenizer_fingerprint(vocab, 4)

    class HF:
        bos_token_id, eos_token_id, pad_token_id, unk_token_id = None, 2, None, None

        def get_vocab(self):
            return vocab

        def __len__(self):
            return 3

    assert codec.hf_tokenizer_identity(HF()) == {"sha256": first}


def test_tokenizer_fingerprint_ignores_special_token_roles():
    """A student that assigns a pad token (commonly EOS) still matches its teacher."""

    class HF:
        bos_token_id, eos_token_id, pad_token_id, unk_token_id = 0, 2, None, None

        def get_vocab(self):
            return {"<s>": 0, "a": 1, "</s>": 2}

        def __len__(self):
            return 3

    padded = HF()
    padded.pad_token_id = padded.eos_token_id
    assert codec.hf_tokenizer_identity(padded) == codec.hf_tokenizer_identity(HF())


def test_finalize_strips_only_trailing_zero_weight_positions():
    captured = packed_capture([0, 1, 1, 0, 0, 1, 0, 0])
    targets = torch.arange(8).reshape(-1, 1)
    tail = -torch.arange(8, dtype=torch.float32)
    record, values, indices, kept_tail = capture.finalize_record(
        captured, targets.float(), targets, tail, isolated=True
    )
    # Leading prompts (positions 0 and 4) stay; trailing padding/masked tails go.
    assert record["tokens"].tolist() == [300, 301, 302, 304, 305]
    assert record["segment_lengths"].tolist() == [3, 2]
    assert record["segment_counts"].tolist() == [2]
    assert record["sample_offsets"].tolist() == [0, 5]
    # Prompt tokens keep their inputs but get no target rows.
    assert indices.reshape(-1).tolist() == [1, 2, 5]
    assert torch.equal(values, indices.float())
    assert kept_tail.tolist() == [-1, -2, -5]
    # Every token-aligned field is kept for the kept positions.
    assert record["position_ids"].tolist() == [0, 1, 2, 0, 1]
    assert record["loss_mask"].float().tolist() == [0, 1, 1, 0, 1]
    assert record["labels"].tolist() == captured["labels"][[0, 1, 2, 4, 5]].tolist()


def test_finalize_drops_fully_masked_segments_and_samples():
    captured = packed_capture([0, 0, 0, 0, 0, 1, 1, 1])
    targets = torch.arange(8).reshape(-1, 1)
    tail = torch.zeros(8)
    record, *_ = capture.finalize_record(captured, targets.float(), targets, tail, isolated=True)
    assert record["segment_lengths"].tolist() == [4]
    empty = packed_capture([0] * 8)
    record, values, _, kept_tail = capture.finalize_record(
        empty, targets.float(), targets, tail, isolated=True
    )
    assert record["sample_offsets"].tolist() == [0, 0]
    assert record["segment_counts"].tolist() == [0]
    assert values.shape == (0, 1)
    _, _, [(restored, (stored, *_))] = roundtrip(record, values, values.long(), kept_tail)
    assert restored["sample_offsets"].tolist() == [0, 0] and stored.shape == (0, 1)


def test_unpacked_samples_are_one_segment():
    source = inputs([0, 1])
    source["loss_mask"][1, 6:] = 0
    captured = capture.capture_batch(source)
    targets = torch.arange(16).reshape(-1, 1)
    record, *_ = capture.finalize_record(
        captured, targets.float(), targets, torch.zeros(16), isolated=False
    )
    assert record["sample_offsets"].tolist() == [0, 8, 14]
    assert record["segment_lengths"].tolist() == [8, 6]


@pytest.mark.parametrize("case", ["zero", "sum", "misaligned"])
def test_malformed_blocks_rejected(case):
    record = capture.finalize_record(
        packed_capture([0, 1, 1, 0, 0, 1, 0, 0]),
        torch.zeros(8, 1),
        torch.zeros(8, 1, dtype=torch.long),
        torch.zeros(8),
        isolated=True,
    )
    batch = arrow.samples_batch(*record, vocab_size=8)
    if case == "misaligned":
        name, values = "labels", [[1, 2, 3]]
    else:
        name, values = "segments", [[5, 0]] if case == "zero" else [[3, 3]]
    column = pa.array(values, pa.large_list(pa.int32()))
    batch = batch.set_column(batch.schema.get_field_index(name), name, column)
    with pytest.raises(ValueError, match="segments|aligned"):
        arrow.decode_block(batch)


def test_files_are_self_describing_and_published_as_groups(tmp_path):
    storage, metadata = write_cache(tmp_path)
    objects = v3_storage.flush_objects(storage, v3_storage.REPLAY)
    assert objects == sorted(
        [part_path(rank, a, b) for rank in range(2) for a, b in ((0, 2), (2, 4))]
        + [flush_path(a, b) for a, b in ((0, 2), (2, 4))]
    )
    assert v3_storage.published_spans(objects, v3_storage.REPLAY) == [(0, 2), (2, 4)]
    meta = read_meta(storage, (2, 4))
    assert codec.mismatched_settings(meta, metadata) == ([], [])
    # A part without an index (an interrupted attempt) is invisible and replaceable.
    orphan = part_path(0, 4, 6)
    storage.write(orphan, b"partial")
    objects = v3_storage.flush_objects(storage, v3_storage.REPLAY)
    assert v3_storage.object_spans(objects, v3_storage.REPLAY) == [(0, 2), (2, 4), (4, 6)]
    assert v3_storage.published_spans(objects, v3_storage.REPLAY) == [(0, 2), (2, 4)]
    assert replay.discover_groups(storage, metadata) == ([(0, 16), (16, 32)], None)
    storage.write(orphan, b"data")
    assert storage.read(orphan) == b"data"


def test_storage_lists_nested_names_relative_to_its_root(tmp_path):
    write_cache(tmp_path / "web" / "train", iterations=2)
    assert Storage(str(tmp_path)).list("*/*/replay-*/index.json") == [
        "web/train/" + flush_path(0, 2)
    ]
    assert Storage(str(tmp_path / "web" / "train")).list("replay-*/index.json") == [
        flush_path(0, 2)
    ]


def test_shared_schema_decodes_blocks_without_their_footer():
    files = []
    for ids, teacher in (([0, 1, 2], "/teacher@1"), ([3, 4], "/teacher@2")):
        metadata = settings(recorded={"teacher": teacher})
        batch = arrow.samples_batch(
            *make_record(capture.capture_batch(inputs(ids)), metadata["contract"]),
            vocab_size=len(TEST_VOCAB),
        )
        files.append(arrow.write_file([batch], metadata, block_bytes=TEST_BLOCK_BYTES))
    schemas, parts = arrow.share_schemas([part for _, part in files])
    assert len(schemas) == 1  # Files with different settings share their columns.
    assert [part["schema"] for part in parts] == [0, 0]
    schema = arrow.load_schema(schemas[0])
    assert schema.metadata is None  # Settings live once in the index, not in its schemas.
    for (data, _), part in zip(files, parts):
        footer = pa.ipc.open_file(pa.py_buffer(data))
        assert len(part["blocks"]) == footer.num_record_batches > 1
        shared = {**part, "schema": schemas[part["schema"]]}
        for inputs_only in (False, True):
            for block, batch in enumerate(read_blocks(data, shared, inputs_only=inputs_only)):
                expected = footer.get_batch(block)
                if inputs_only:
                    expected = expected.select(list(arrow.INPUT_COLUMNS))
                assert batch.equals(expected)


def _column_layout_batch():
    """One stored sample whose rows retain all their mass (u16+u8 indices)."""
    values = torch.zeros(8, 1)
    record = capture.finalize_record(
        capture.capture_batch(inputs([0])),
        values,
        torch.zeros(8, 1, dtype=torch.long),
        codec.tail_logprob(values),
        isolated=False,
    )
    return arrow.samples_batch(*record, vocab_size=1 << 17)


@pytest.mark.parametrize("change", [*arrow.INPUT_COLUMNS, "tail", "misplaced_input"])
def test_only_the_formats_column_layout_is_accepted(change):
    def encode(schema):
        return base64.b64encode(schema.serialize().to_pybytes()).decode()

    batch = _column_layout_batch()
    assert arrow.load_schema(encode(batch.schema)) == batch.schema
    # An optional column after targets is ignored by readers and excluded from inputs_only.
    entropy = pa.array([[0.5]], pa.large_list(pa.float32()))
    extra = batch.append_column("teacher_entropy", entropy)
    assert arrow.load_schema(encode(extra.schema)) == extra.schema
    assert "teacher_entropy" not in arrow.input_column_names(extra.schema)
    arrow.decode_block(extra, vocab_size=1 << 17)
    # Reordering input columns before target columns stays valid because access is by name.
    names = batch.schema.names
    reordered = batch.select([names[1], names[0], *names[2:]])
    assert arrow.load_schema(encode(reordered.schema)) == reordered.schema
    arrow.decode_block(reordered, vocab_size=1 << 17)
    if change == "misplaced_input":  # Required input columns must precede target columns.
        batch = batch.select([*names[1:], names[0]])
        with pytest.raises(ValueError, match="before target columns"):
            arrow.load_schema(encode(batch.schema))
    else:  # A missing input column, or a missing tail.
        batch = batch.drop_columns([change])
        with pytest.raises(ValueError, match="must include"):
            arrow.load_schema(encode(batch.schema))


def test_blocks_need_the_vocabulary_index_width():
    batch = _column_layout_batch()
    arrow.decode_block(batch, vocab_size=1 << 17)
    with pytest.raises(ValueError, match="index encoding"):
        arrow.decode_block(batch.drop_columns(["indices_high"]), vocab_size=1 << 17)


def test_eod_reset_documents_are_stored_as_segments():
    """Documents end right after each EOD; each loses its trailing zero-weight run."""
    tokens = torch.tensor([5, 2, 6, 7, 2, 8])
    captured = {
        "sample_offsets": torch.tensor([0, 6]),
        "tokens": tokens,
        "labels": torch.tensor([2, 6, 7, 2, 8, 9]),
        "position_ids": torch.arange(6),
        "loss_mask": torch.ones(6, dtype=torch.bool),
        "cu_seqlens": None,
    }
    values = torch.zeros(6, 1)
    targets = (values, tokens.reshape(-1, 1), codec.tail_logprob(values))
    record, rows, _, _ = capture.finalize_record(captured, *targets, isolated=False, eod_id=2)
    assert record["segment_lengths"].tolist() == [2, 3, 1] and rows.shape[0] == 6
    # With EOD tokens unscored (``--eod-mask-loss``), each document drops its EOD.
    captured["loss_mask"] = torch.tensor([True, False, True, True, False, True])
    record, rows, _, _ = capture.finalize_record(captured, *targets, isolated=False, eod_id=2)
    assert record["tokens"].tolist() == [5, 6, 7, 8]
    assert record["position_ids"].tolist() == [0, 2, 3, 5]  # Teacher positions are kept.
    assert record["segment_lengths"].tolist() == [1, 2, 1] and rows.shape[0] == 4
    # Without EOD resets, the whole sample is one segment.
    record, _, _, _ = capture.finalize_record(captured, *targets, isolated=False)
    assert record["segment_lengths"].tolist() == [6]


def test_format_contract_imports_without_megatron():
    path = Path(format_contract.__file__).resolve()
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('contract', {str(path)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "assert not any(name == 'megatron' or name.startswith('megatron.') for name in sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def _build_fixture(root, name):
    return write_cache(root, iterations=2, bundle=2, **FIXTURE_VARIANTS[name])


@pytest.mark.parametrize("name", sorted(FIXTURE_VARIANTS))
def test_golden_fixtures_decode(tmp_path, name):
    """Committed V3 dumps that other producers/consumers (e.g. ModelOpt) must also decode.

    Regenerate with ``OFFLINE_KD_V3_REGEN_FIXTURES=1``; review the diff before committing.
    """
    golden = FIXTURES / name
    if os.environ.get("OFFLINE_KD_V3_REGEN_FIXTURES"):
        shutil.rmtree(golden, ignore_errors=True)
        _build_fixture(golden, name)
    expected_storage, expected_meta = _build_fixture(tmp_path, name)
    storage = Storage(str(golden))
    first = v3_storage.published_spans(
        v3_storage.flush_objects(storage, v3_storage.REPLAY), v3_storage.REPLAY
    )[0]
    meta = read_meta(storage, first)
    codec.validate_metadata(meta)
    assert codec.mismatched_settings(meta, expected_meta) == ([], [])
    count = groups(storage, meta)[-1][1]
    got_reader, want_reader = reader(storage, meta), reader(expected_storage, expected_meta)
    try:
        got = got_reader.samples(list(range(count)), count)
        want = want_reader.samples(list(range(count)), count)
    finally:
        got_reader.close()
        want_reader.close()
    for a, b in zip(got, want):
        for key in (
            *capture.TOKEN_FIELDS,
            "segments",
            "teacher_values",
            "teacher_indices",
            "teacher_tail",
        ):
            assert torch.equal(a[key], b[key]), (name, key)
    path = f"{v3_storage.flush_dir(v3_storage.REPLAY, *first)}/" + (
        v3_storage.read_group(storage, first)["parts"][0]["path"]
    )
    schema = pa.ipc.open_file(storage.path(path)).schema
    assert schema.field("tail").type == pa.large_list(pa.float32())
    for sample in got:
        mass = sample["teacher_values"].exp().sum(-1) + sample["teacher_tail"].exp()
        assert torch.allclose(mass, torch.ones_like(mass))


def test_arrow_inputs_only_and_schema_validation_are_key_driven(tmp_path):
    """Extra input columns before target columns are included in single-GET inputs_only reads."""
    base = arrow.samples_batch(
        *make_record(capture.capture_batch(inputs([0, 1])), settings()["contract"]),
        vocab_size=1 << 17,
    )
    # Place extra input columns (e.g. future VLM metadata/payloads) before the target suffix.
    extra_grid = pa.array([[1, 2, 2], [1, 4, 4]], type=pa.large_list(pa.int32()))
    extra_blob = pa.array([b"img0", b"img1"], type=pa.large_binary())
    target_start = base.schema.get_field_index("values")
    fields = (
        list(base.schema)[:target_start]
        + [
            pa.field("image_grid_thw", extra_grid.type),
            pa.field("media_ref", extra_blob.type),
        ]
        + list(base.schema)[target_start:]
    )
    arrays = (
        [base.column(i) for i in range(target_start)]
        + [extra_grid, extra_blob]
        + [base.column(i) for i in range(target_start, base.num_columns)]
    )
    extended = pa.RecordBatch.from_arrays(arrays, schema=pa.schema(fields))

    # Exercise both write_file and IncrementalFileWriter.
    data, part = arrow.write_file([extended], settings())
    schema = arrow.load_schema(part["schema"])
    assert arrow.input_column_names(schema) == [
        *arrow.INPUT_COLUMNS,
        "image_grid_thw",
        "media_ref",
    ]
    block = part["blocks"][0]
    offset, size = arrow.block_range(block, inputs_only=True)
    inputs_only_batch = arrow.read_block_bytes(
        schema, data[offset : offset + size], block["length"], inputs_only=True
    )
    assert inputs_only_batch.schema.names == arrow.input_column_names(schema)
    assert inputs_only_batch["image_grid_thw"].to_pylist() == [[1, 2, 2], [1, 4, 4]]
    assert inputs_only_batch["media_ref"].to_pylist() == [b"img0", b"img1"]
    decoded_inputs, decoded_targets = arrow.decode_block(inputs_only_batch)
    assert decoded_targets is None
    assert decoded_inputs["tokens"].numel() == len(base["tokens"].values)

    inc_path = tmp_path / "inc.arrow"
    writer = arrow.IncrementalFileWriter(str(inc_path), settings(), extended.schema)
    writer.append(extended)
    inc_part = writer.finish()
    inc_data = inc_path.read_bytes()
    inc_block = inc_part["blocks"][0]
    inc_off, inc_sz = arrow.block_range(inc_block, inputs_only=True)
    inc_batch = arrow.read_block_bytes(
        arrow.load_schema(inc_part["schema"]),
        inc_data[inc_off : inc_off + inc_sz],
        inc_block["length"],
        inputs_only=True,
    )
    assert inc_batch["media_ref"].to_pylist() == [b"img0", b"img1"]

    # Columns placed after target columns are excluded from inputs_only (not treated as inputs).
    tail_extra = pa.schema(list(base.schema) + [pa.field("teacher_entropy", extra_grid.type)])
    tail_encoded = base64.b64encode(tail_extra.serialize().to_pybytes()).decode()
    assert "teacher_entropy" not in arrow.input_column_names(arrow.load_schema(tail_encoded))
