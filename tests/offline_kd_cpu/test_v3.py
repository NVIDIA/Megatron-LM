# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU tests of the v3 codec and replay, without Megatron/CUDA initialization.

Run with ``uv run --no-project --with torch --with numpy --with pyarrow
--with pytest python -m pytest tests/offline_kd_cpu``. Load the deliberately
runtime-independent modules under a private namespace to avoid importing the
Megatron package's GPU initialization code.
"""

import argparse
import ast
import base64
import collections
import importlib
import json
import sys
import threading
import time
import types
import typing
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

_namespace = "offline_kd_cpu"
_package = types.ModuleType(_namespace)
_package.__path__ = [str(Path(__file__).resolve().parents[2] / "megatron/training/distillation")]
sys.modules[_namespace] = _package
codec = importlib.import_module(f"{_namespace}.v3_format")
arrow = importlib.import_module(f"{_namespace}.format.arrow")
storage_module = importlib.import_module(f"{_namespace}.v3_storage")
replay = importlib.import_module(f"{_namespace}.v3_replay")
Storage = storage_module.Storage


def flush_path(begin, finish, name=storage_module.INDEX):
    """A replay flush object for teacher iterations ``[begin, finish)``."""
    return f"{storage_module.flush_dir(storage_module.REPLAY, begin, finish)}/{name}"


def part_path(rank, begin, finish):
    """One teacher DP writer's replay part."""
    return flush_path(begin, finish, storage_module.part_name(rank))


def _read_part_index(storage, rank, begin, finish):
    """One writer's part entry (``path``, ``schema``, ``size``, ``blocks``) of a flush."""
    return storage_module.read_group(storage, (begin, finish))["parts"][rank]


def _read_meta(storage, span):
    return storage_module.read_meta(storage, span)


def group_schema(storage, span, part):
    """The base64 Arrow schema a flush index shares with one of its parts."""
    return storage_module.read_group(storage, span)["schemas"][part["schema"]]


def inputs(ids, length=8, packed=False):
    tokens = torch.tensor(ids).reshape(-1, 1) * 100 + torch.arange(length)
    batch = {
        "tokens": tokens,
        "labels": tokens + 1,
        "position_ids": torch.arange(length).expand(len(ids), -1),
        "loss_mask": torch.ones_like(tokens, dtype=torch.float32),
    }
    batch["loss_mask"][:, 0] = 0
    if packed:
        batch["cu_seqlens"] = torch.tensor([[0, length // 2, length]]).expand(len(ids), -1)
    return batch


def settings(dp=2, mbs=2, gbs=8, *, contract=None, recorded=None, provenance=None):
    """Cache metadata shared by every file: required settings, recorded settings, provenance.

    Overrides of recorded keys may also be passed through ``contract`` for brevity.
    """
    required = {
        "first_iteration": 0,
        "global_batch_size": gbs,
        "attention_mode": "causal",
        "prefix_stable": True,
        "features": [],
        "tokenizer": {"sha256": "test"},
    }
    noted = {
        "teacher": "/teacher@100",
        "seq_length": 8,
        "padding_divisor": 1,
        "data": {"kind": "blend", "blend": [[1.0, "corpus"]]},
        "split": "99,1,0",
        "seed": 7,
        "train_samples": 1024,
        "builder": "GPTDataset",
    }
    for key, value in (contract or {}).items():
        (noted if key in codec.RECORDED_KEYS else required)[key] = value
    noted.update(recorded or {})
    return {
        "format_version": 3,
        "contract": required,
        "recorded": noted,
        "provenance": {"producer": "megatron", "save_interval": 2, **(provenance or {})},
    }


def scored(tokens, loss_mask):
    """Identity targets as replayed: rows exist only where the loss weight is nonzero."""
    return torch.where(loss_mask != 0, tokens.long(), 0)


def make_record(captured, contract):
    """Finalize captured inputs and targets exactly as the saver does.

    Each target row keeps one entry whose index is the token ID, with a genuine log
    probability and the fp32 tail of the remaining mass.
    Returns ``(record, values, indices, tail)``.
    """
    target_ids = captured["tokens"].to(torch.int64).reshape(-1, 1)
    values = (0.5 + (target_ids % 7).float() / 20).log()
    return codec.finalize_record(
        captured,
        values,
        target_ids,
        codec.tail_logprob(values),
        isolated=contract["attention_mode"] == "isolated_segments",
    )


# Small blocks so every file has several and block boundaries are exercised.
TEST_BLOCK_BYTES = 256
# The test tokenizer's vocabulary: large enough for the u16+u8 index encoding.
TEST_VOCAB = {f"t{i}": i for i in range(1 << 17)}


def write_flush(
    storage,
    metadata,
    rank,
    begin,
    finish,
    *,
    gbs=8,
    packed=False,
    source=None,
    block_bytes=TEST_BLOCK_BYTES,
    vocab_size=len(TEST_VOCAB),
    dp=2,
    mbs=2,
):
    """Write one writer's flush exactly as the saver does."""
    contract = metadata["contract"]
    batches = []
    for iteration in range(begin, finish):
        start = iteration * gbs
        ids = [
            start + (mb * dp + rank) * mbs + j
            for mb in range(gbs // (dp * mbs))
            for j in range(mbs)
        ]
        batch = (source or inputs)(ids, packed=packed)
        batches.append(
            arrow.samples_batch(
                *make_record(codec.capture_batch(batch), contract), vocab_size=vocab_size
            )
        )
    data, part = arrow.write_file(batches, metadata, block_bytes=block_bytes)
    storage.write(part_path(rank, begin, finish), data)
    return {"path": storage_module.part_name(rank), **part}


def write_cache(
    root,
    dp=2,
    mbs=2,
    gbs=8,
    iterations=4,
    bundle=2,
    packed=False,
    contract=None,
    provenance=None,
    metadata=None,
    start=0,
    source=None,
    vocab_size=len(TEST_VOCAB),
):
    storage = Storage(str(root))
    if metadata is None:
        mode = {"attention_mode": "isolated_segments"} if packed else {}
        metadata = settings(
            dp, mbs, gbs, contract={**mode, **(contract or {})}, provenance=provenance
        )
    metadata = json.loads(json.dumps(metadata))
    for begin in range(start, iterations, bundle):
        finish = min(begin + bundle, iterations)
        if storage.exists(flush_path(begin, finish)):
            continue
        parts = []
        for rank in range(dp):
            parts.append(
                write_flush(
                    storage,
                    metadata,
                    rank,
                    begin,
                    finish,
                    gbs=gbs,
                    packed=packed,
                    source=source,
                    vocab_size=vocab_size,
                    dp=dp,
                    mbs=mbs,
                )
            )
        schemas, parts = arrow.share_schemas(parts)
        storage.write(
            flush_path(begin, finish),
            json.dumps(
                {
                    "group_version": 1,
                    "start_iteration": begin,
                    "end_iteration": finish,
                    "writer_mbs": mbs,
                    "settings": metadata,
                    "schemas": schemas,
                    "parts": parts,
                }
            ).encode(),
        )
    return storage, metadata


def groups(storage, metadata):
    return replay.discover_groups(storage, metadata)[0]


def reader(storage, metadata, **kwargs):
    return replay.ReplayReader(storage, metadata, groups(storage, metadata), **kwargs)


def ids_of(samples):
    return [s["sample_id"] for s in samples]


def replay_order(start, end, gbs=8, writers=2, mbs=2):
    """Teacher sample ids of samples ``[start, end)`` in replay order.

    Within each teacher iteration, replay serves writer 0's rows, then writer 1's, ...
    """
    order = []
    for base in range(start, end, gbs):
        for writer in range(writers):
            order += [
                base + (mb * writers + writer) * mbs + j
                for mb in range(gbs // (writers * mbs))
                for j in range(mbs)
            ]
    return order


def test_capture_owns_a_compact_snapshot():
    source = inputs([0, 1], packed=True)
    source["labels"][0, 0] = -100
    source["cu_seqlens"] = torch.tensor([[0, 4, 8, 8], [0, 2, 8, 8]])
    captured = codec.capture_batch(source)
    assert captured["tokens"].dtype == torch.int32
    assert captured["loss_mask"].dtype == torch.bool
    assert captured["labels"][0] == -100
    assert captured["cu_seqlens"][1].tolist() == [0, 2, 8]
    source["tokens"].fill_(999)
    assert captured["tokens"][0] == 0  # Owned snapshot, not an alias.


def test_fractional_mask_and_integer_overflow():
    source = inputs([0])
    source["loss_mask"][0, 2] = 0.25
    captured = codec.capture_batch(source)
    assert captured["loss_mask"].dtype == torch.float32
    assert captured["loss_mask"][2] == 0.25
    source["tokens"][0, 0] = 1 << 40
    with pytest.raises(ValueError, match="int32"):
        codec.capture_batch(source)


def read_blocks(data, part, *, inputs_only=False):
    """Decode every block of a data file from its ranged bytes and part index."""
    schema = arrow.load_schema(part["schema"])
    batches = []
    for entry in part["blocks"]:
        offset, size = arrow.block_range(entry, inputs_only=inputs_only)
        raw = data[offset : offset + size]
        batches.append(
            arrow.read_block_bytes(schema, raw, entry["length"], inputs_only=inputs_only)
        )
    return batches


def roundtrip(record, values, indices, tail, *, vocab_size=1 << 17, block_bytes=1 << 20):
    """Write one file of these samples and decode every block back."""
    batch = arrow.samples_batch(record, values, indices, tail, vocab_size=vocab_size)
    data, part = arrow.write_file([batch], settings(), block_bytes=block_bytes)
    decoded = [arrow.decode_block(b, vocab_size=vocab_size) for b in read_blocks(data, part)]
    return data, part, decoded


def target_roundtrip(values, indices, tail, *, vocab_size):
    """Store target rows (one token each) in a file and decode them back."""
    rows = values.shape[0]
    record = {
        "sample_offsets": torch.tensor([0, rows]),
        **{key: torch.zeros(rows, dtype=torch.int32) for key in ("tokens", "labels")},
        "position_ids": torch.arange(rows),
        "loss_mask": torch.ones(rows, dtype=torch.bool),
        "segment_lengths": torch.tensor([rows] if rows else []),
        "segment_counts": torch.tensor([1 if rows else 0]),
    }
    _, _, [(_, targets)] = roundtrip(record, values, indices, tail, vocab_size=vocab_size)
    return targets


def batch_targets(batch):
    """Raw ``(values, indices, tail)`` columns of a sample batch, without validation."""
    values = arrow._flat(batch.column("values"))[1]
    high = (
        arrow._flat(batch.column("indices_high"))[1]
        if "indices_high" in batch.schema.names
        else None
    )
    indices = codec.join_indices(arrow._flat(batch.column("indices_low"))[1], high)
    tail = arrow._flat(batch.column("tail"))[1]
    return arrow._tensor(values), arrow._tensor(indices), tail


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
    index = _read_part_index(storage, 1, 0, 2)
    assert index["size"] == storage.size(name) and len(index["blocks"]) > 1
    assert sum(block["rows"] for block in index["blocks"]) == 8
    assert _read_meta(storage, (0, 2)) == metadata


def test_input_only_reads_fetch_one_prefix_range(tmp_path):
    storage, _ = write_cache(tmp_path, iterations=2)
    name = part_path(0, 0, 2)
    part = _read_part_index(storage, 0, 0, 2)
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
        record = codec.finalize_record(
            codec.capture_batch(source),
            torch.zeros(8, 1),
            torch.zeros(8, 1, dtype=torch.long),
            torch.zeros(8),
            isolated=False,
        )
        batches.append(arrow.samples_batch(*record, vocab_size=8))
    assert batches[0].schema.field("loss_mask").type == pa.large_list(pa.bool_())
    data, index = arrow.write_file(batches, settings())
    table = pa.ipc.open_file(pa.py_buffer(data)).read_all()
    assert table.schema.field("loss_mask").type == pa.large_list(pa.float32())
    assert table.column("loss_mask").to_pylist() == [
        [0, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 0.25, 1, 1, 1, 1, 1],
    ]


def test_oversized_sample_gets_its_own_block():
    values = torch.zeros(24, 1)  # All of each row's mass is retained.
    record = codec.finalize_record(
        codec.capture_batch(inputs([0, 1, 2])),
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


@pytest.mark.parametrize("case", ["mass", "nan_value", "nan", "dtype", "shape"])
def test_malformed_tail_rejected(case):
    values = torch.tensor([[0.6, 0.3]]).log()
    indices = torch.tensor([[0, 1]])
    tail = torch.tensor([0.1]).log()
    stored = values.clone()
    codec.check_targets(values, indices, tail, vocab_size=4)
    assert torch.equal(values, stored)  # The check must not modify float32 values.
    if case == "mass":
        tail = torch.tensor([0.5]).log()
    elif case == "nan_value":
        values[0, 1] = float("nan")
    elif case == "nan":
        tail = torch.tensor([float("nan")])
    elif case == "dtype":
        tail = tail.double()
    else:
        tail = torch.zeros(2)
    with pytest.raises(ValueError, match="tail"):
        codec.check_targets(values, indices, tail, vocab_size=4)


def test_targets_are_stored_only_where_loss_is_applied():
    # A conversation: prompt (0), answer (1), next prompt (0), answer, trailing padding.
    weights = [0, 0, 1, 1, 0, 0, 1, 0]
    source = inputs([0])
    source["loss_mask"] = torch.tensor([weights], dtype=torch.float32)
    captured = codec.capture_batch(source)
    ids = captured["tokens"].long().reshape(-1, 1)
    values = (0.5 + (ids % 7).float() / 20).log()
    record, kept, kept_ids, kept_tail = codec.finalize_record(
        captured, values, ids, codec.tail_logprob(values), isolated=False
    )
    assert record["tokens"].tolist() == [0, 1, 2, 3, 4, 5, 6]  # Only the padding is stripped.
    assert kept_ids.reshape(-1).tolist() == [2, 3, 6]  # Context tokens carry no targets.
    _, _, [(inputs_, targets)] = roundtrip(record, kept, kept_ids, kept_tail)
    with pytest.raises(ValueError, match="one row per nonzero loss weight"):
        arrow.samples_batch(record, kept[:2], kept_ids[:2], kept_tail[:2], vocab_size=1 << 17)
    assert torch.equal(targets[1].reshape(-1), kept_ids.reshape(-1))
    sample = {field: inputs_[field] for field in codec.TOKEN_FIELDS}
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


@pytest.mark.parametrize("case", ["bounds", "shape", "high_shape", "integer_values"])
def test_malformed_targets_rejected(case):
    values, indices, tail = torch.zeros(1, 2), torch.tensor([[0, 65538]]), torch.zeros(1)
    if case == "bounds":  # ID 65538 is not a token of a 65537-entry tokenizer.
        with pytest.raises(ValueError, match="not a token"):
            codec.check_targets(values, indices, tail, vocab_size=65537)
        # An unselected (sentinel) entry may carry any index.
        values = torch.tensor([[0.0, codec.LOGPROB_SENTINEL]])
        codec.check_targets(
            values, indices, torch.full((1,), codec.LOGPROB_SENTINEL), vocab_size=65537
        )
    elif case == "shape":
        with pytest.raises(ValueError, match="Malformed"):
            codec.check_targets(values[:, :1], indices, tail, vocab_size=None)
    elif case == "high_shape":
        with pytest.raises(ValueError, match="Malformed"):
            codec.join_indices(np.zeros((1, 2), np.uint16), np.zeros((1, 1), np.uint8))
    else:
        with pytest.raises(ValueError, match="Malformed"):
            codec.check_targets(indices, indices, tail, vocab_size=None)


@pytest.mark.parametrize("index,value", [(-2, -1000.0), (-1, -1.0), (65537, -1.0)])
def test_target_encoder_rejects_invalid_ids(index, value):
    with pytest.raises(ValueError, match="vocabulary index"):
        codec.split_indices(np.array([[index]]), np.array([[value]]), vocab_size=65537)


@pytest.mark.parametrize(
    "contract",
    [
        {"attention_mode": "unknown"},
        {"prefix_stable": "yes"},
        {"features": "images"},
        {"features": ["images"]},
        {"tokenizer": {}},
        {"first_iteration": -1},
        {"global_batch_size": 0},
    ],
)
def test_unsupported_required_metadata_rejected(contract):
    with pytest.raises(ValueError):
        codec.validate_metadata(settings(contract=contract))


@pytest.mark.parametrize("key", [*codec.REQUIRED_KEYS, *codec.REPLAY_KEYS])
def test_metadata_requires_every_required_key(key):
    metadata = settings()
    del metadata["contract"][key]
    with pytest.raises(ValueError, match=f"missing required settings: {key}"):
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
        codec.attention_mode_for_layout(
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


def packed_capture(weights, *, bounds=(0, 4, 8)):
    """One packed sample of 8 tokens with explicit loss weights."""
    source = inputs([3], packed=True)
    source["cu_seqlens"] = torch.tensor([list(bounds)])
    source["position_ids"] = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])  # SFT restarts per document.
    source["loss_mask"] = torch.tensor([weights], dtype=torch.float32)
    return codec.capture_batch(source)


def test_finalize_strips_only_trailing_zero_weight_positions():
    captured = packed_capture([0, 1, 1, 0, 0, 1, 0, 0])
    targets = torch.arange(8).reshape(-1, 1)
    tail = -torch.arange(8, dtype=torch.float32)
    record, values, indices, kept_tail = codec.finalize_record(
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
    record, *_ = codec.finalize_record(captured, targets.float(), targets, tail, isolated=True)
    assert record["segment_lengths"].tolist() == [4]
    empty = packed_capture([0] * 8)
    record, values, _, kept_tail = codec.finalize_record(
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
    captured = codec.capture_batch(source)
    targets = torch.arange(16).reshape(-1, 1)
    record, *_ = codec.finalize_record(
        captured, targets.float(), targets, torch.zeros(16), isolated=False
    )
    assert record["sample_offsets"].tolist() == [0, 8, 14]
    assert record["segment_lengths"].tolist() == [8, 6]


@pytest.mark.parametrize("case", ["zero", "sum", "misaligned"])
def test_malformed_blocks_rejected(case):
    record = codec.finalize_record(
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
    objects = storage_module.flush_objects(storage, storage_module.REPLAY)
    assert objects == sorted(
        [part_path(rank, a, b) for rank in range(2) for a, b in ((0, 2), (2, 4))]
        + [flush_path(a, b) for a, b in ((0, 2), (2, 4))]
    )
    assert storage_module.published_spans(objects, storage_module.REPLAY) == [(0, 2), (2, 4)]
    meta = _read_meta(storage, (2, 4))
    assert codec.mismatched_settings(meta, metadata) == ([], [])
    # A part without an index (an interrupted attempt) is invisible and replaceable.
    orphan = part_path(0, 4, 6)
    storage.write(orphan, b"partial")
    objects = storage_module.flush_objects(storage, storage_module.REPLAY)
    assert storage_module.object_spans(objects, storage_module.REPLAY) == [(0, 2), (2, 4), (4, 6)]
    assert storage_module.published_spans(objects, storage_module.REPLAY) == [(0, 2), (2, 4)]
    assert replay.discover_groups(storage, metadata) == ([(0, 16), (16, 32)], None)
    storage.write(orphan, b"data")
    assert storage.read(orphan) == b"data"


def test_flushes_are_named_by_teacher_iteration_and_parts_by_writer(tmp_path):
    assert storage_module.flush_dir(storage_module.REPLAY, 0, 2) == (
        "replay-000000000000-000000000002"
    )
    assert storage_module.flush_dir(storage_module.CHUNK, 12, 345) == (
        "chunk-000000000012-000000000345"
    )
    assert storage_module.part_name(3) == "part-000003.arrow"
    write_cache(tmp_path, iterations=2)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["replay-000000000000-000000000002"]
    assert sorted(
        path.name for path in (tmp_path / "replay-000000000000-000000000002").iterdir()
    ) == ["index.json", "part-000000.arrow", "part-000001.arrow"]


@pytest.mark.parametrize(
    "teacher_dp,teacher_mbs,student_dp,student_mbs", [(2, 2, 3, 1), (3, 1, 2, 2), (1, 4, 4, 1)]
)
def test_resharding_and_prefix_shortening(
    tmp_path, teacher_dp, teacher_mbs, student_dp, student_mbs
):
    gbs = 12
    storage, metadata = write_cache(tmp_path, dp=teacher_dp, mbs=teacher_mbs, gbs=gbs)
    all_ids = []
    for rank in range(student_dp):
        iterator = replay.ReplayIterator(
            reader(storage, metadata),
            consumed=0,
            dp_rank=rank,
            dp_size=student_dp,
            micro_batch_size=student_mbs,
            seq_length=4,
            num_microbatches=lambda: gbs // (student_dp * student_mbs),
        )
        try:
            for _ in range(2 * gbs // (student_dp * student_mbs)):
                batch = next(iterator)
                assert torch.equal(
                    scored(batch["tokens"], batch["loss_mask"]).T,
                    batch["_kd_indices"][0].squeeze(-1),
                )
                assert batch["tokens"].shape == (student_mbs, 4)
                all_ids.extend(batch["_kd_sample_ids"])
        finally:
            iterator.close()
    assert sorted(all_ids) == list(range(24))


def test_shortening_that_removes_all_supervision_is_reported(tmp_path, capsys):
    def late_supervision(ids, packed=False):
        batch = inputs(ids, packed=packed)
        batch["loss_mask"][:, :5] = 0
        return batch

    storage, metadata = write_cache(tmp_path, iterations=2, source=late_supervision)
    for seq_length, expected in ((4, 8), (8, 0)):
        iterator = replay.ReplayIterator(
            reader(storage, metadata),
            consumed=0,
            dp_rank=0,
            dp_size=1,
            micro_batch_size=2,
            seq_length=seq_length,
            num_microbatches=lambda: 4,
        )
        try:
            for _ in range(4):
                next(iterator)
        finally:
            iterator.close()
        assert iterator.unsupervised_samples == expected
        assert capsys.readouterr().out.count("no supervised tokens") == min(expected, 1)


def test_rampup_changes_iteration_size_without_skips(tmp_path):
    storage, metadata = write_cache(tmp_path)
    count = [1]

    def make(consumed, counter):
        return replay.ReplayIterator(
            reader(storage, metadata),
            consumed=consumed,
            dp_rank=0,
            dp_size=1,
            micro_batch_size=2,
            seq_length=8,
            num_microbatches=counter,
        )

    iterator = make(0, lambda: count[0])
    assert next(iterator)["_kd_sample_ids"] == [0, 1]
    count[0] = 3
    # Replay order within an iteration is writer-major: [0, 1, 4, 5] then [2, 3, 6, 7].
    assert [next(iterator)["_kd_sample_ids"] for _ in range(3)] == [[4, 5], [2, 3], [6, 7]]
    assert iterator.consumed == 8
    iterator.close()
    resumed = make(8, lambda: 3)
    assert next(resumed)["_kd_sample_ids"] == [8, 9]
    resumed.close()


def test_shuffle_is_deterministic_and_group_granular(tmp_path):
    storage, metadata = write_cache(tmp_path, iterations=8)
    first = reader(storage, metadata, shuffle=True, seed=7)
    second = reader(storage, metadata, shuffle=True, seed=7)
    assert first.groups == second.groups
    assert first.groups != groups(storage, metadata)
    ids = ids_of(first.samples(list(range(64)), 64))
    assert sorted(ids) == list(range(64))
    expected = [sid for span in first.groups for sid in replay_order(*span)]
    assert ids == expected  # Whole flushes move; each keeps its own replay order.
    first.close()
    second.close()


def test_fixed_microbatches_prefetch_the_next_iteration_within_the_cache(tmp_path):
    storage, metadata = write_cache(tmp_path, iterations=2)  # 16 samples
    source = reader(storage, metadata)
    iterator = replay.ReplayIterator(
        source,
        consumed=0,
        dp_rank=0,
        dp_size=1,
        micro_batch_size=4,
        seq_length=8,
        num_microbatches=lambda: 2,
        prefetch=True,
        fixed_microbatches=True,
    )
    try:
        seen = []
        # After the first iteration, the next one's first microbatch is prepared; after
        # the second, it would lie past the cache's agreed end, so it is not.
        for expected in ((8, 16), None):
            first = next(iterator)
            assert first["_kd_indices"][0].dtype == torch.int32
            seen += first["_kd_sample_ids"] + next(iterator)["_kd_sample_ids"]
            assert (iterator._prefetched and iterator._prefetched[0]) == expected
        assert sorted(seen) == list(range(16))
    finally:
        iterator.close()


def test_prefetch_stays_within_iteration_and_preserves_rampup(tmp_path):
    storage, metadata = write_cache(tmp_path)
    count = [2]
    iterator = replay.ReplayIterator(
        reader(storage, metadata),
        consumed=0,
        dp_rank=0,
        dp_size=1,
        micro_batch_size=2,
        seq_length=8,
        num_microbatches=lambda: count[0],
        prefetch=True,
    )
    try:
        assert next(iterator)["_kd_sample_ids"] == [0, 1]
        assert iterator._prefetched is not None
        assert next(iterator)["_kd_sample_ids"] == [4, 5]
        assert iterator._prefetched is None
        count[0] = 1
        assert next(iterator)["_kd_sample_ids"] == [2, 3]
        assert iterator._prefetched is None
    finally:
        iterator.close()


def test_range_is_published_only_when_every_writer_published(tmp_path):
    storage, metadata = write_cache(tmp_path)
    (tmp_path / flush_path(0, 2)).unlink()
    found, hole = replay.discover_groups(storage, metadata)
    assert found == []
    assert hole == (0, 16, 1)
    with pytest.raises(RuntimeError, match="exhausted"):
        reader(storage, metadata).samples([0], 1)


def test_hole_from_parallel_jobs_is_a_warning_until_filled(tmp_path):
    # The job owning iterations 2-4 finishes before the one owning 0-2.
    storage, metadata = write_cache(tmp_path, start=2)
    found, hole = replay.discover_groups(storage, metadata)
    assert found == [] and hole == (0, 16, 1)
    assert "parallel dump job may still be writing" in replay.describe_hole(hole)
    write_cache(tmp_path, iterations=2)
    found, hole = replay.discover_groups(storage, metadata)
    assert found == [(0, 16), (16, 32)] and hole is None
    sequential_root = tmp_path / "sequential"
    sequential, _ = write_cache(sequential_root)
    parallel_reader = reader(storage, metadata)
    sequential_reader = reader(sequential, metadata)
    try:
        for got, want in zip(
            parallel_reader.samples(list(range(32)), 32),
            sequential_reader.samples(list(range(32)), 32),
        ):
            assert got["sample_id"] == want["sample_id"]
            assert torch.equal(got["tokens"], want["tokens"])
            assert torch.equal(got["teacher_indices"], want["teacher_indices"])
    finally:
        parallel_reader.close()
        sequential_reader.close()


def test_overlapping_ranges_are_rejected(tmp_path):
    storage, metadata = write_cache(tmp_path)
    write_cache(tmp_path / "other", iterations=3, bundle=3)
    for path in list((tmp_path / "other").iterdir()):
        path.rename(tmp_path / path.name)
    with pytest.raises(ValueError, match="overlapping offline KD flush"):
        replay.discover_groups(storage, metadata)


def test_sequential_reader_extends_with_new_groups(tmp_path):
    storage, metadata = write_cache(tmp_path, iterations=2)
    live = reader(storage, metadata)
    assert ids_of(live.samples([0], 1)) == [0]
    write_cache(tmp_path, iterations=4)
    with pytest.raises(RuntimeError, match="exhausted at 16 samples; requested 17"):
        live.ensure_available(17)
    live.extend(groups(storage, metadata)[1:])
    assert ids_of(live.samples([16], 17)) == [16]
    assert live.total_samples == 32
    live.close()


def test_shuffled_reader_never_extends(tmp_path):
    storage, metadata = write_cache(tmp_path, iterations=2)
    shuffled = reader(storage, metadata, shuffle=True)
    with pytest.raises(RuntimeError, match="cannot extend"):
        shuffled.extend([(16, 32)])
    shuffled.close()


class _CountingStorage(Storage):
    """Local storage that records every ranged read."""

    def __init__(self, root):
        super().__init__(str(root))
        self.reads = []

    def read_range(self, name, offset, size):
        self.reads.append((name, offset, size))
        return super().read_range(name, offset, size)


@pytest.mark.parametrize("targets", [True, False])
def test_each_block_is_one_ranged_read(tmp_path, targets):
    write_cache(tmp_path)
    storage = _CountingStorage(tmp_path)
    metadata = _read_meta(storage, (0, 2))
    live = reader(storage, metadata, targets=targets)
    samples = live.samples(list(range(32)), 32)
    live.close()
    assert ids_of(samples) == replay_order(0, 32)
    assert ("teacher_values" in samples[0]) == targets
    expected = []
    for start, end in ((0, 2), (2, 4)):
        for rank in range(2):
            part = _read_part_index(storage, rank, start, end)
            expected += [
                (part_path(rank, start, end), *arrow.block_range(entry, inputs_only=not targets))
                for entry in part["blocks"]
            ]
    assert sorted(storage.reads) == sorted(expected)


def student_batches(live, rank, *, dp, mbs, gbs, iterations):
    """One student rank's sample ids per global batch, checking each sample's tokens."""
    iterator = replay.ReplayIterator(
        live,
        consumed=0,
        dp_rank=rank,
        dp_size=dp,
        micro_batch_size=mbs,
        seq_length=8,
        num_microbatches=lambda: gbs // (dp * mbs),
    )
    per_batch = []
    try:
        for _ in range(iterations):
            ids = []
            for _ in range(gbs // (dp * mbs)):
                batch = next(iterator)
                origins = (batch["tokens"][:, 0] // 100).tolist()
                assert origins == batch["_kd_sample_ids"]  # Each id names its own sample.
                ids += batch["_kd_sample_ids"]
            per_batch.append(ids)
    finally:
        iterator.close()
    return per_batch


def test_student_ranks_read_only_their_own_teacher_writers(tmp_path):
    # Teacher DP 4 and student DP 2 with the same global batch: rank r reads writers 2r, 2r+1.
    gbs, iterations = 16, 4
    write_cache(tmp_path, dp=4, mbs=2, gbs=gbs, iterations=iterations)
    batches = []
    for rank in range(2):
        storage = _CountingStorage(tmp_path)
        live = reader(storage, settings(gbs=gbs))
        batches.append(student_batches(live, rank, dp=2, mbs=2, gbs=gbs, iterations=iterations))
        writers = {2 * rank, 2 * rank + 1}
        assert set(live.lanes) == writers
        read = {name.rsplit("/", 1)[1] for name, _, _ in storage.reads}
        assert read == {storage_module.part_name(writer) for writer in writers}
        for iteration, ids in enumerate(batches[rank]):
            order = replay_order(iteration * gbs, (iteration + 1) * gbs, gbs, 4, 2)
            assert ids == order[rank * 8 : (rank + 1) * 8]
    # Each global batch holds exactly the teacher's samples of that iteration.
    for iteration, (first, second) in enumerate(zip(*batches)):
        assert sorted(first + second) == list(range(iteration * gbs, (iteration + 1) * gbs))


def test_writer_lanes_prefetch_across_flush_boundaries(tmp_path):
    write_cache(tmp_path, iterations=4)  # Flushes of iterations 0-2 and 2-4.
    storage = _CountingStorage(tmp_path)
    live = reader(storage, settings())
    try:
        assert ids_of(live.samples(list(range(16)), 16)) == replay_order(0, 16)
        lanes = dict(live.lanes)
        assert set(lanes) == {0, 1}
        # Without any request for the second flush, each lane streams into it.
        later = storage_module.flush_dir(storage_module.REPLAY, 2, 4)
        expected = {f"{later}/{storage_module.part_name(writer)}" for writer in lanes}
        deadline = time.monotonic() + 10
        while {name for name, _, _ in storage.reads} < expected | {
            part_path(writer, 0, 2) for writer in lanes
        }:
            assert time.monotonic() < deadline, "lanes did not prefetch the next flush"
            time.sleep(0.01)
        assert ids_of(live.samples(list(range(16, 32)), 32)) == replay_order(16, 32)
        # The same lane objects served both flushes.
        assert live.lanes.keys() == lanes.keys()
        assert all(live.lanes[writer] is lanes[writer] for writer in lanes)
    finally:
        live.close()


def test_teacher_dp_may_change_between_flushes(tmp_path):
    # Three dump jobs with teacher DP 2, then 4, then 2 again (same global batch size).
    gbs = 8
    _, metadata = write_cache(tmp_path, dp=2, mbs=2, iterations=2)
    write_cache(tmp_path, dp=4, mbs=1, start=2, iterations=4, metadata=metadata)
    write_cache(tmp_path, dp=2, mbs=2, start=4, iterations=6, metadata=metadata)
    storage = Storage(str(tmp_path))
    assert [
        len(storage_module.read_group(storage, span)["parts"]) for span in ((0, 2), (2, 4), (4, 6))
    ] == [2, 4, 2]
    live = reader(storage, metadata)
    try:
        assert ids_of(live.samples(list(range(48)), 48)) == (
            replay_order(0, 16) + replay_order(16, 32, gbs, 4, 1) + replay_order(32, 48)
        )
    finally:
        live.close()
    batches = [
        student_batches(reader(storage, metadata), rank, dp=2, mbs=2, gbs=gbs, iterations=6)
        for rank in range(2)
    ]
    seen = []
    for iteration, (first, second) in enumerate(zip(*batches)):
        assert sorted(first + second) == list(range(iteration * gbs, (iteration + 1) * gbs))
        seen += first + second
    assert sorted(seen) == list(range(48))  # Every flush is replayed exactly once.


def test_files_differing_in_recorded_settings_warn_and_in_required_ones_fail(tmp_path, capsys):
    storage, metadata = write_cache(tmp_path, iterations=2)
    write_cache(tmp_path, iterations=4, contract={"seq_length": 16, "teacher": "other"})
    write_cache(tmp_path, iterations=6, contract={"prefix_stable": False})
    live = reader(storage, metadata)
    try:
        assert ids_of(live.samples(list(range(32)), 32)) == replay_order(0, 32)
        assert (
            "recorded settings (seq_length, teacher); it is still used" in capsys.readouterr().out
        )
        with pytest.raises(ValueError, match="prefix_stable"):
            live.samples([32], 33)  # Rejected before any of its records is used.
    finally:
        live.close()


@pytest.mark.parametrize("field", ["size", "offset", "rows", "input_length"])
def test_invalid_group_block_ranges_are_rejected(tmp_path, field):
    storage, metadata = write_cache(tmp_path, iterations=2)
    path = tmp_path / flush_path(0, 2)
    group = json.loads(path.read_text())
    part = group["parts"][0]
    block = part["blocks"][0]
    if field == "size":
        part["size"] = 1
    elif field == "offset":
        block["offset"] = part["size"] + 1
    elif field == "rows":
        block["rows"] = 0
    else:
        block["input_length"] = block["length"] + 1
    path.write_text(json.dumps(group))
    live = reader(storage, metadata)
    try:
        with pytest.raises(ValueError, match="Invalid block rows or byte ranges in .* part-000000"):
            live.samples([0], 1)
    finally:
        live.close()


@pytest.mark.parametrize("case", ["path", "schema", "settings"])
def test_malformed_flush_indexes_are_rejected(tmp_path, case):
    storage, _ = write_cache(tmp_path, iterations=2)
    path = tmp_path / flush_path(0, 2)
    group = json.loads(path.read_text())
    if case == "path":  # A writer is its list position; its part must carry its name.
        group["parts"].reverse()
        message = "lists part part-000001.arrow as writer 0"
    elif case == "schema":
        group["parts"][1]["schema"] = len(group["schemas"])
        message = "unknown schema"
    else:
        del group["settings"]["contract"]["global_batch_size"]
        message = "global_batch_size"
    path.write_text(json.dumps(group))
    with pytest.raises(ValueError, match=message):
        storage_module.read_group(storage, (0, 2))


def test_replay_writers_must_split_every_teacher_iteration_evenly(tmp_path):
    storage, metadata = write_cache(tmp_path, dp=2, mbs=2, gbs=8, iterations=2)
    path = tmp_path / flush_path(0, 2)
    group = json.loads(path.read_text())
    group["writer_mbs"] = 3  # 2 writers x 3 do not divide an 8-sample iteration.
    path.write_text(json.dumps(group))
    with pytest.raises(ValueError, match="wrong number of samples"):
        storage_module.read_group(storage, (0, 2))


def test_packed_samples_must_fit_the_student_length(tmp_path):
    storage, metadata = write_cache(tmp_path, packed=True)
    live = reader(storage, metadata)
    samples = live.samples([0, 1], 2)
    live.close()
    with pytest.raises(ValueError, match="student sequence length"):
        replay.collate_samples(samples, 4, packed=True)
    result = replay.collate_samples(samples, 8, packed=True)
    assert result["cu_seqlens"].tolist() == [[0, 4, 8], [0, 4, 8]]


def tail_masked(ids, packed=False):
    """Packed samples whose documents end with a zero-weight position (padding-like)."""
    batch = inputs(ids, packed=packed)
    batch["position_ids"] = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]).expand(len(ids), -1)
    batch["loss_mask"][:, [3, 7]] = 0
    return batch


@pytest.mark.parametrize(
    "divisor,length,bounds,tokens",
    [
        (1, 8, [0, 3, 8], [0, 1, 2, 4, 5, 6, None, None]),
        (2, 8, [0, 4, 8], [0, 1, 2, None, 4, 5, 6, None]),
        (2, 12, [0, 4, 12], [0, 1, 2, None, 4, 5, 6, None, None, None, None, None]),
    ],
)
def test_stripped_segments_are_repadded_for_the_student(tmp_path, divisor, length, bounds, tokens):
    storage, metadata = write_cache(
        tmp_path, packed=True, contract={"padding_divisor": 2}, source=tail_masked
    )
    live = reader(storage, metadata)
    sample = live.samples([0], 1)[0]
    live.close()
    assert sample["segments"].tolist() == [3, 3]  # Stored without padding.
    batch = replay.collate_samples([sample], length, packed=True, divisor=divisor)
    assert batch["cu_seqlens"].tolist() == [bounds]
    expected = [0 if t is None else t for t in tokens]
    assert batch["tokens"][0].tolist() == expected
    padding = torch.tensor([t is None for t in tokens])
    assert (batch["loss_mask"][0][padding] == 0).all()
    values = batch["_kd_values"][0].reshape(-1)
    target = batch["loss_mask"][0] != 0  # Padding and zero-weight positions have no rows.
    assert (values[~target] == -1000).all()
    indices = batch["_kd_indices"][0].reshape(-1)
    assert (indices[target] == torch.tensor(expected)[target]).all()
    # Positions restart per segment and continue through each segment's padding.
    starts = torch.tensor(bounds[:-1])
    for a, b in zip(bounds[:-1], bounds[1:]):
        assert batch["position_ids"][0][a:b].tolist() == list(range(b - a))
    assert int(starts[-1]) < length


def test_missing_teacher_entries_preserve_scoring_mask():
    sample = {
        "tokens": torch.tensor([1, 2, 3], dtype=torch.int32),
        "labels": torch.tensor([2, 3, 4], dtype=torch.int32),
        "position_ids": torch.arange(3, dtype=torch.int32),
        "loss_mask": torch.ones(3, dtype=torch.bool),
        "segments": torch.tensor([3]),
        "sample_id": 0,
        "teacher_values": torch.tensor([[-1.0], [-1000.0], [-2.0]]),
        "teacher_indices": torch.tensor([[1], [0], [2]]),
        "teacher_tail": torch.zeros(3),
    }
    batch = replay.collate_samples([sample], 4)
    assert batch["loss_mask"][0].tolist() == [1.0, 1.0, 1.0, 0.0]


@pytest.mark.parametrize("packed", [False, True])
def test_collation_maps_targets_for_every_cp_rank(tmp_path, packed):
    storage, metadata = write_cache(tmp_path, packed=packed)
    live = reader(storage, metadata)
    samples = live.samples([0, 1], 2)
    live.close()
    result = replay.collate_samples(samples, 8, cp_size=2)
    captured = codec.capture_batch(
        {
            key: result[key]
            for key in ("tokens", "labels", "position_ids", "loss_mask", "cu_seqlens")
            if result[key] is not None
        }
    )
    for rank in range(2):
        mapping = replay.token_map(captured, rank, 2)
        assert torch.equal(
            result["_kd_indices"][rank].squeeze(-1),
            scored(captured["tokens"], captured["loss_mask"])[mapping],
        )


@pytest.mark.parametrize(
    "packed,layout",
    [(False, "zigzag"), (False, "contiguous"), (True, "zigzag"), (True, "contiguous")],
)
def test_cp_token_maps_cover_every_token_and_match_targets(packed, layout):
    captured = codec.capture_batch(inputs([0, 1], length=16, packed=packed))
    values = captured["tokens"].float().reshape(-1, 1)
    indices = captured["tokens"].long().reshape(-1, 1)
    maps = [replay.token_map(captured, rank, 4, layout=layout) for rank in range(4)]
    positions = torch.cat([m.reshape(-1) for m in maps])
    assert sorted(positions.tolist()) == list(range(32))
    for mapping in maps:
        tail = -captured["tokens"].float()
        local_values, local_indices, local_tail = replay.map_targets(values, indices, tail, mapping)
        assert torch.equal(local_values.long(), local_indices)
        assert torch.equal(local_tail, -local_values.squeeze(-1))
        assert torch.equal(local_indices.squeeze(-1), captured["tokens"][mapping].long())


def test_packed_cp_padding_validation():
    captured = codec.capture_batch(inputs([0], length=8, packed=True))
    captured["cu_seqlens"] = [torch.tensor([0, 2, 8])]
    with pytest.raises(ValueError, match="padding"):
        replay.token_map(captured, 0, 2)


@pytest.mark.parametrize(
    "packed,layout",
    [(False, "zigzag"), (True, "zigzag"), (False, "contiguous"), (True, "contiguous")],
)
def test_token_maps_match_megatron_cpu_partitioning(packed, layout, monkeypatch):
    """Compare against the actual entrypoint flattening and CP helpers."""
    root = Path(_package.__path__[0]).parents[1]
    namespace = {"torch": torch}
    names = {
        "_merge_cu_seqlens_across_micro_batch",
        "flatten_batch_for_packed_sequences",
        "_get_batch_on_this_cp_rank_per_sequence_balancing",
        "_get_batch_on_this_cp_rank_contiguous",
    }
    for path in (root / "core/utils.py", root / "core/context_parallel/utils.py"):
        nodes = [
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name in names
        ]
        future = ast.parse("from __future__ import annotations").body
        exec(
            compile(ast.Module(body=future + nodes, type_ignores=[]), str(path), "exec"), namespace
        )
    source = inputs([0, 1, 2], length=16, packed=packed)
    source["tokens"] = torch.arange(48).reshape(3, 16)
    captured = codec.capture_batch(source)
    full = namespace["flatten_batch_for_packed_sequences"](dict(source))
    helper = namespace[
        (
            "_get_batch_on_this_cp_rank_per_sequence_balancing"
            if layout == "zigzag"
            else "_get_batch_on_this_cp_rank_contiguous"
        )
    ]
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 4)
    for rank in range(4):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda group: rank)
        actual = helper(dict(full), None)["tokens"].T.contiguous()
        mapping = replay.token_map(captured, rank, 4, layout=layout, per_sequence=True)
        assert torch.equal(mapping, actual)


def test_discard_range_only_touches_its_own_range(tmp_path):
    storage, metadata = write_cache(tmp_path, iterations=6)
    (tmp_path / flush_path(2, 4)).unlink()  # An interrupted flush: parts but no index.
    staged = part_path(0, 2, 4) + ".0123456789abcdef0123456789abcdef.tmp"
    (tmp_path / staged).write_bytes(b"x")
    kind = storage_module.REPLAY
    objects = storage_module.flush_objects(storage, kind)
    assert storage_module.object_spans(objects, kind) == [(0, 2), (2, 4), (4, 6)]
    assert storage_module.published_spans(objects, kind) == [(0, 2), (4, 6)]
    removed = []
    remove = storage.remove
    storage.remove = lambda name: removed.append(name) or remove(name)
    assert storage_module.discard_range(storage, kind, objects, 2, 4) == [(2, 4)]
    assert sorted(removed) == sorted([part_path(0, 2, 4), staged, part_path(1, 2, 4)])
    assert not (tmp_path / storage_module.flush_dir(kind, 2, 4)).exists()
    # Another job's range (iterations 4-6) and an earlier one are untouched.
    assert storage_module.flush_objects(storage, kind) == sorted(
        [path for path in objects if not path.startswith(storage_module.flush_dir(kind, 2, 4))]
    )
    # Indexes go first, so an interrupted cleanup leaves only unpublished parts.
    removed.clear()
    objects = storage_module.flush_objects(storage, kind)
    assert storage_module.discard_range(storage, kind, objects, 0, 6) == [(0, 2), (4, 6)]
    assert [path.endswith("/" + storage_module.INDEX) for path in removed] == [True] * 2 + [
        False
    ] * 4
    assert not list(tmp_path.iterdir())


@pytest.fixture
def runtime_environment(monkeypatch):
    """Provide CPU process-group boundaries, retaining actual codec/replay code."""
    args = types.SimpleNamespace(
        logits_load_inputs=True,
        logits_save_inputs=False,
        logits_save_dir=None,
        logits_load_dir=None,
        logits_load_shuffle_shards=7,
        logits_load_decode_threads=2,
        logits_load_msc_prefetch_depth=2,
        logits_load_replay_end=None,
        seq_length=8,
        context_parallel_size=1,
        sequence_packing_scheduler=None,
        dynamic_context_parallel=False,
        use_varlen_dataset=False,
        consumed_train_samples=0,
        sft=False,
        dataloader_inter_document_masking=False,
        reset_attention_mask=False,
        create_attention_mask_in_dataloader=False,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        micro_batch_size=2,
        global_batch_size=8,
        logits_load_kd_loss_alpha=0.9,
        padded_vocab_size=1 << 17,
        save="/progress",
        save_interval=2,
        exit_interval=None,
        train_iters=128,
        train_samples=None,
        freeze_all_layers=True,
        load="original-weights",
        override_ckpt_iteration=None,
        iterations_to_skip=[],
        seed=1234,
        split="99,1,0",
        params_dtype=torch.bfloat16,
    )
    training = types.ModuleType("megatron.training")
    training.get_args = lambda: args
    training.get_tensorboard_writer = lambda: None
    training.get_tokenizer = lambda: types.SimpleNamespace(
        vocab=TEST_VOCAB, vocab_size=len(TEST_VOCAB), eod=2, pad=-1, bos=None, eos=None
    )
    core = types.ModuleType("megatron.core")
    core.parallel_state = types.SimpleNamespace(
        get_tensor_model_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_group=lambda: None,
        get_tensor_model_parallel_src_rank=lambda: 0,
        get_context_parallel_rank=lambda: 0,
        get_data_parallel_rank=lambda: 0,
        get_data_parallel_world_size=lambda: 2,
        is_pipeline_first_stage=lambda: True,
        is_pipeline_last_stage=lambda: True,
    )
    calculator = types.ModuleType("megatron.core.num_microbatches_calculator")
    calculator.get_num_microbatches = lambda: 2
    calculator.get_current_global_batch_size = lambda: args.global_batch_size
    for name, module in (
        ("megatron", types.ModuleType("megatron")),
        ("megatron.training", training),
        ("megatron.core", core),
        ("megatron.core.num_microbatches_calculator", calculator),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    legacy_saver = types.ModuleType(f"{_namespace}.logits_saver")
    legacy_saver.LogitsSaverHooks = object
    monkeypatch.setitem(sys.modules, legacy_saver.__name__, legacy_saver)
    utils = types.ModuleType(f"{_namespace}.utils")
    utils._broadcast_without_pp = lambda factory: factory()
    utils._blend_identifiers = lambda args: {"kind": "blend", "blend": [[1.0, "corpus"]]}
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    runtime = importlib.import_module(f"{_namespace}.v3_runtime")
    runtime._PLAN = None
    importlib.import_module(f"{_namespace}.corpus_runtime").reset_corpus_runtime()
    yield args, runtime, legacy_saver
    if runtime._PLAN is not None:
        for live in runtime._PLAN["readers"]:
            live.close()
    runtime._PLAN = None


@pytest.mark.parametrize("seed", [None, 0, 7, -5])
def test_single_shuffle_argument_parses_enablement_and_seed(seed):
    path = Path(_package.__path__[0]).parent / "arguments.py"
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_add_logits_distillation_args"
    )
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    parser = namespace["_add_logits_distillation_args"](argparse.ArgumentParser())
    argv = [] if seed is None else ["--logits-load-shuffle-shards", str(seed)]
    args = parser.parse_args(argv)
    assert args.logits_load_shuffle_shards == seed
    with pytest.raises(SystemExit):
        parser.parse_args(["--logits-load-shuffle-shards"])


@pytest.mark.parametrize("seed", [0, 7])
def test_shuffle_seed_requires_replay(runtime_environment, seed):
    args, runtime, _ = runtime_environment
    args.logits_load_shuffle_shards = seed
    args.logits_load_inputs = False
    with pytest.raises(ValueError, match="requires --logits-load-inputs"):
        runtime.validate_options(args)


def dump_args(args):
    args.logits_load_inputs = False
    args.logits_load_shuffle_shards = None
    args.logits_save_inputs = True
    args.logits_save_dir = "/dump"
    args.mtp_num_layers = None
    return args


@pytest.mark.parametrize(
    "change,message",
    [
        ({"iterations_to_skip": [5]}, "iterations-to-skip"),
        ({"allow_ambiguous_pad_tokens": True}, "ambiguous-pad"),
        ({"save_interval": None}, "save-interval"),
        ({"exit_interval": 3}, "exit-interval to be a multiple"),
        ({"override_ckpt_iteration": 3}, "override-ckpt-iteration to be a multiple"),
        ({"hidden_dropout": 0.1}, "deterministically; disable --hidden-dropout"),
        ({"attention_dropout": 0.1}, "--attention-dropout"),
        ({"moe_input_jitter_eps": 0.01}, "--moe-input-jitter-eps"),
        ({"moe_expert_capacity_factor": 1.0}, "--moe-expert-capacity-factor"),
        ({"moe_token_dropping": True}, "--moe-token-dropping"),
        ({"dynamic_context_parallel": True}, "dynamic CP"),
    ],
)
def test_dump_validation_rejects_unsafe_options(runtime_environment, change, message):
    args, runtime, _ = runtime_environment
    dump_args(args)
    args.exit_interval = 4
    args.override_ckpt_iteration = 4
    runtime.validate_options(args)
    for key, value in change.items():
        setattr(args, key, value)
    with pytest.raises(ValueError, match=message):
        runtime.validate_options(args)


def test_mixed_cp_layouts_are_accepted(runtime_environment):
    """Targets follow the linear (boundary) layout, so layouts may differ under CP."""
    args, runtime, _ = runtime_environment
    dump_args(args)
    args.exit_interval = args.override_ckpt_iteration = 4
    args.context_parallel_size = 2
    args.linear_cp_layout, args.attention_cp_layout = "zigzag", "contiguous"
    runtime.validate_options(args)


corpus = importlib.import_module(f"{_namespace}.corpus_runtime")


def corpus_args(args, tmp_path, name="web"):
    dump_args(args)
    args.logits_save_dir = str(tmp_path)
    args.logits_save_corpus_source = name
    args.save = str(tmp_path / "progress" / name)
    args.data_path, args.mock_data, args.eval_iters, args.train_samples = (
        ["web_text"],
        False,
        0,
        None,
    )
    return args


def test_corpus_dump_validation_sets_its_folder_and_one_epoch_budget(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    corpus_args(args, tmp_path)
    runtime.validate_options(args)
    assert args.logits_save_inputs and args.logits_save_corpus_root == str(tmp_path)
    assert args.logits_save_dir == str(tmp_path / "web")
    assert args.split == "100,0,0"  # The whole source; a corpus source is never split.
    assert args.train_iters * args.global_batch_size >= 1 << 39  # Until the epoch is known.
    runtime.validate_options(args)  # Idempotent.
    assert args.logits_save_dir == str(tmp_path / "web")


@pytest.mark.parametrize(
    "change,message",
    [
        ({"freeze_all_layers": False}, "frozen teacher"),
        ({"data_path": ["0.5", "a", "0.5", "b"]}, "exactly one unweighted"),
        ({"eval_iters": 10}, "--eval-iters 0"),
        ({"train_samples": 100}, "omit --train-samples"),
        ({"logits_save_corpus_source": "a/b"}, "plain directory name"),
        ({"valid_data_path": ["v"]}, "valid-data-path"),
        ({"dataloader_type": "cyclic"}, "dataloader-type single"),
    ],
)
def test_corpus_dump_validation_rejects_other_setups(
    tmp_path, runtime_environment, change, message
):
    args, runtime, _ = runtime_environment
    corpus_args(args, tmp_path)
    for key, value in change.items():
        setattr(args, key, value)
    with pytest.raises(ValueError, match=message):
        runtime.validate_options(args)


def test_corpus_epoch_preserves_dataset_order_and_pads_to_whole_batches():
    class Rows:
        """An SFT-like dataset: built with num_samples=None, its length is its rows."""

        num_samples = None
        indices = np.arange(10)

        def __len__(self):
            return self.num_samples

        def __getitem__(self, index):
            return {"row": index}

    epoch = corpus.CorpusEpoch(Rows(), global_batch_size=4)
    assert (epoch.num_samples, len(epoch)) == (10, 12)
    rows = [epoch[i]["row"] for i in range(12)]
    assert rows == [*range(10), 0, 1]  # Preserve source order; only filler positions repeat.


def test_corpus_epoch_length_sizes_the_run(runtime_environment):
    args, _, _ = runtime_environment
    args.logits_save_corpus_source, args.logits_save_corpus_samples = "web", 17
    corpus.agree_corpus_epoch(args)
    assert args.train_iters == 3  # 17 samples in global batches of 8.


def test_corpus_metadata_requires_the_epoch_size(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    corpus_args(args, tmp_path)
    runtime.validate_options(args)
    args.logits_save_corpus_samples = 20
    metadata = runtime._dump_settings(teacher_saver(runtime, tmp_path))
    assert metadata["contract"]["num_samples"] == 20 and "train_samples" not in metadata["recorded"]
    assert "split" not in metadata["recorded"]
    codec.validate_metadata(metadata, replay=False, corpus=True)
    del metadata["contract"]["num_samples"]
    with pytest.raises(ValueError, match="num_samples"):
        codec.validate_metadata(metadata, replay=False, corpus=True)


def test_corpus_sources_must_share_a_tokenizer(tmp_path, runtime_environment, capsys):
    args, runtime, _ = runtime_environment
    corpus_args(args, tmp_path, name="code")
    runtime.validate_options(args)
    args.logits_save_corpus_samples = 32
    metadata = runtime._dump_settings(teacher_saver(runtime, tmp_path))
    other = json.loads(json.dumps(metadata))
    other["contract"]["num_samples"] = 64  # Sources differ in size and data, but share a teacher.
    other["recorded"]["teacher"] = "/other@1"
    corpus_source(tmp_path, "web", samples=64, iterations=2, metadata=other)
    saver = teacher_saver(runtime, tmp_path / "code")
    runtime.initialize_dump_metadata(saver)
    assert "recorded settings (teacher)" in capsys.readouterr().out
    other["contract"]["tokenizer"] = {**other["contract"]["tokenizer"], "sha256": "different"}
    corpus_source(tmp_path, "math", samples=64, iterations=2, metadata=other)
    with pytest.raises(RuntimeError, match="source math uses a different tokenizer"):
        runtime.initialize_dump_metadata(saver)


def test_storage_lists_nested_names_relative_to_its_root(tmp_path):
    write_cache(tmp_path / "web" / "train", iterations=2)
    assert Storage(str(tmp_path)).list("*/*/replay-*/index.json") == [
        "web/train/" + flush_path(0, 2)
    ]
    assert Storage(str(tmp_path / "web" / "train")).list("replay-*/index.json") == [
        flush_path(0, 2)
    ]


blend = importlib.import_module(f"{_namespace}.format.blend")


def finalizing_saver(cls, dp_size=1):
    """A writer-rank saver with only the state the flush finalizer and writers use."""
    saver = cls.__new__(cls)
    saver.tp_rank = saver.cp_rank = saver.dp_rank = 0
    saver.dp_size = dp_size
    saver._results, saver._failure_event = {}, threading.Event()
    return saver


def test_flush_finalizer_confirms_every_writer_upload(runtime_environment):
    saver = finalizing_saver(importlib.import_module(f"{_namespace}.v3_saver").PairedLogitsSaver)
    saver._publish_flush = lambda *args: None  # Exercise writer agreement independently of storage.
    saver._last_flush = {"key": "k", "start": 0, "end": 2}
    saver._results["k"] = {"start": 0, "end": 2}
    saver.flush_finalize_fn(2)()
    assert not saver._results  # Each report confirms exactly one flush.
    with pytest.raises(RuntimeError, match="exited without a report"):
        saver.flush_finalize_fn(2)()
    saver._results["k"] = {"start": 0, "end": 2}
    with pytest.raises(RuntimeError, match="disagree on the flush"):
        saver.flush_finalize_fn(4)()
    saver.dp_size = 2  # The other data-parallel writer never reported.
    saver._results["k"] = {"start": 0, "end": 2}
    with pytest.raises(RuntimeError, match="Missing offline KD v3 writer reports"):
        saver.flush_finalize_fn(2)()
    saver._failure_event.set()
    with pytest.raises(RuntimeError, match="upload failed"):
        saver.flush_finalize_fn(2)()


def test_corpus_saver_drops_fillers_by_global_position(runtime_environment):
    args, _, _ = runtime_environment
    module = importlib.import_module(f"{_namespace}.corpus_saver")
    saver = module.CorpusLogitsSaver.__new__(module.CorpusLogitsSaver)
    saver.dp_rank, saver.dp_size = 1, 2
    # The last global batch (positions 16-23) of a 20-sample epoch; with MBS 2 this
    # writer holds positions 18, 19, 22 and 23, in that order.
    args.logits_save_corpus_samples, args.consumed_train_samples = 20, 16
    captured = codec.capture_batch(inputs([18, 19, 22, 23]))
    ids = captured["tokens"].long().reshape(-1, 1)
    kept, values, indices, tail = saver._prepare_record(
        captured, ids.float(), ids, torch.zeros(len(ids))
    )
    assert kept["sample_offsets"].tolist() == [0, 8, 16]
    assert (kept["tokens"][::8] // 100).tolist() == [18, 19]
    assert torch.equal(indices.reshape(-1), kept["tokens"].long())  # Targets stay aligned.
    assert values.shape == (16, 1) and tail.shape == (16,)


def test_corpus_writers_publish_chunks_that_jobs_rewrite_from_their_start(
    tmp_path, runtime_environment, capsys
):
    args, runtime, _ = runtime_environment
    corpus_args(args, tmp_path)
    runtime.validate_options(args)
    args.logits_save_corpus_samples, args.train_iters = 20, 3
    job = teacher_saver(runtime, tmp_path / "web", dp_size=1)
    metadata = runtime.initialize_dump_metadata(job)  # Empty source.
    saver = finalizing_saver(
        importlib.import_module(f"{_namespace}.corpus_saver").CorpusLogitsSaver
    )
    saver.save_dir, saver.metadata_dict = args.logits_save_dir, metadata
    saver._meta_bytes = json.dumps(metadata, sort_keys=True).encode()

    def stage(start, end):  # One writer's real samples of global samples [start, end).
        record = make_record(
            codec.capture_batch(inputs(list(range(start, end)))), metadata["contract"]
        )
        batch = arrow.samples_batch(*record, vocab_size=len(TEST_VOCAB))
        saver._pending_writes = collections.OrderedDict({(start, end): {"batch": batch}})

    stage(0, 16)
    request = saver.take_pending_data()
    finalize = saver.flush_finalize_fn(2)
    saver._write_batched_tar(*request)
    finalize()
    stage(16, 20)  # The final partial batch, its fillers already dropped.
    saver._pending_writes = collections.OrderedDict({(16, 24): saver._pending_writes[(16, 20)]})
    args.consumed_train_samples = 24
    saver.finish()
    assert Storage(args.save).read("latest_checkpointed_iteration.txt") == b"3"
    source = Storage(args.logits_save_dir)
    assert source.list("chunk-*/index.json") == [
        "chunk-000000000000-000000000002/index.json",
        "chunk-000000000002-000000000003/index.json",
    ]
    manifest = blend.plan(
        {"corpus": str(tmp_path), "sources": {"web": 1}, "seed": 1, "lanes": 1}, budget=20
    )
    live = replay.CorpusReader(str(tmp_path), manifest)
    try:
        origins = [int(sample["tokens"][0]) // 100 for sample in live.samples(list(range(20)), 20)]
    finally:
        live.close()
    assert sorted(origins) == list(range(20))
    # Restarting at iteration 2 (override or tracker) unpublishes and rewrites from there.
    capsys.readouterr()
    args.consumed_train_samples = 16
    assert source.list("chunk-000000000002-000000000003/*")
    runtime.initialize_dump_metadata(job)
    assert not source.list("chunk-000000000002-000000000003/*")  # Parts too, not just the index.
    assert "replacing 1 existing flushes (iterations 2-3)" in capsys.readouterr().out
    assert source.list("chunk-*/index.json") == ["chunk-000000000000-000000000002/index.json"]
    args.consumed_train_samples = 8  # Inside the published chunk of iterations 0-2.
    with pytest.raises(RuntimeError, match="only partly rewritten"):
        runtime.initialize_dump_metadata(job)
    args.global_batch_size, args.train_iters = 4, 5  # Kept chunks must agree,
    args.consumed_train_samples = 16
    with pytest.raises(RuntimeError, match="producer settings changed"):
        runtime.initialize_dump_metadata(job)
    args.consumed_train_samples = 0  # but a rewrite of the whole source may change them.
    runtime.initialize_dump_metadata(job)
    assert not source.list("chunk-*/index.json")


def corpus_source(root, name, *, samples, iterations, base=0, contract=None, metadata=None):
    """Write a corpus source whose sample ``i`` has tokens (base + i) * 100 + position."""
    chunks = importlib.import_module(f"{_namespace}.format.corpus")
    metadata = metadata or settings(contract=contract)
    metadata["recorded"].pop("train_samples", None)
    metadata["recorded"].pop("split", None)
    for key in codec.REPLAY_KEYS:
        metadata["contract"].pop(key, None)
    metadata["contract"]["num_samples"] = samples  # Required for corpus sources.
    storage = Storage(str(root / name))
    for begin in range(0, iterations, 2):
        end = min(begin + 2, iterations)
        directory = storage_module.flush_dir(storage_module.CHUNK, begin, end)
        if storage.exists(f"{directory}/index.json"):
            continue
        parts = []
        for rank in range(2):
            ids = [i for i in range(begin * 8, min(end * 8, samples)) if (i // 2) % 2 == rank]
            if not ids:
                continue
            captured = codec.capture_batch(
                inputs(
                    [base + i for i in ids],
                    packed=metadata["contract"]["attention_mode"] == "isolated_segments",
                )
            )
            batch = arrow.samples_batch(
                *make_record(captured, metadata["contract"]), vocab_size=len(TEST_VOCAB)
            )
            data, part = arrow.write_file([batch], metadata, block_bytes=TEST_BLOCK_BYTES)
            path = storage_module.part_name(rank)
            storage.write(f"{directory}/{path}", data)
            parts.append({"path": path, **part})
        schemas, parts = arrow.share_schemas(parts)
        chunks.publish_chunk(
            storage,
            directory,
            {
                "chunk_version": chunks.CHUNK_VERSION,
                "settings": metadata,
                "schemas": schemas,
                "parts": parts,
                "producer": {
                    "name": "megatron",
                    "start_iteration": begin,
                    "end_iteration": end,
                    "global_batch_size": 8,
                    "writers": 2,
                    "writer_mbs": 2,
                    "save_interval": 2,
                },
            },
        )
    return metadata


def blend_config(root, **overrides):
    return {"corpus": str(root), "seed": 1, "lanes": 4} | {
        "sources": {"web": 3, "math": 1},
        **overrides,
    }


def two_sources(root, **contract):
    corpus_source(root, "web", samples=32, iterations=4, contract=contract)
    corpus_source(root, "math", samples=16, iterations=2, base=500, contract=contract)


def test_blend_plan_is_deterministic_and_follows_the_weights(tmp_path):
    two_sources(tmp_path)
    manifest = blend.plan(blend_config(tmp_path), budget=38)
    assert (manifest["lanes"], manifest["lane_samples"]) == (4, 10)  # Whole lanes >= budget.
    assert {s["name"]: s["samples"] for s in manifest["sources"]} == {"web": 30, "math": 10}
    assert all(s["passes"] == 1 for s in manifest["sources"])
    pieces, starts = manifest["segments"], manifest["lane_starts"]
    lengths = np.add.reduceat(pieces["end"] - pieces["first"], starts[:-1])
    assert lengths.tolist() == [10, 10, 10, 10]
    # Compact tables: no per-file footers, one shared schema for identical columns.
    assert manifest["blocks"].dtype.itemsize == 28 and len(manifest["schemas"]) == 1
    assert len(manifest["files"]["path"]) == len(manifest["files"]["size"]) == 6
    assert blend.plan(blend_config(tmp_path), budget=38)["hash"] == manifest["hash"]
    assert blend.plan(blend_config(tmp_path, seed=2), budget=38)["hash"] != manifest["hash"]
    assert "web: weight 3, 30 samples (75.0%" in blend.describe(manifest)


def test_blend_upsamples_with_whole_passes(tmp_path):
    two_sources(tmp_path)
    manifest = blend.plan(blend_config(tmp_path, sources={"web": 1, "math": 1}), budget=64)
    math = next(s for s in manifest["sources"] if s["name"] == "math")
    assert (math["samples"], math["available"], math["passes"]) == (32, 16, 2)


def test_blend_excludes_filler_and_refuses_incomplete_sources(tmp_path):
    corpus_source(tmp_path, "web", samples=13, iterations=2)  # 16 positions, 3 filler.
    corpus_source(tmp_path, "math", samples=32, iterations=2, base=500)  # Half dumped.
    with pytest.raises(ValueError, match="math covers 16 of 32 samples; finish its dump"):
        blend.plan(blend_config(tmp_path), budget=8)
    corpus_source(tmp_path, "math", samples=32, iterations=4, base=500)  # Dump finished.
    manifest = blend.plan(blend_config(tmp_path), budget=8)
    available = {s["name"]: s["available"] for s in manifest["sources"]}
    assert available == {"web": 13, "math": 32}


def test_blend_rejects_overlapping_chunks_of_one_source(tmp_path):
    two_sources(tmp_path)
    source = Storage(str(tmp_path / "web"))
    first = json.loads(source.read("chunk-000000000000-000000000002/index.json"))
    first["producer"]["end_iteration"] = 3  # Overlaps the chunk starting at iteration 2.
    source.write("chunk-000000000000-000000000002/index.json", json.dumps(first).encode())
    with pytest.raises(ValueError, match="overlapping chunks"):
        blend.plan(blend_config(tmp_path), budget=40)


def test_blend_sources_must_agree_on_required_settings(tmp_path):
    corpus_source(tmp_path, "web", samples=32, iterations=4)
    corpus_source(tmp_path, "math", samples=16, iterations=2, contract={"prefix_stable": False})
    with pytest.raises(ValueError, match="differs on prefix_stable"):
        blend.plan(blend_config(tmp_path), budget=8)


def test_corpus_reader_serves_the_planned_samples(tmp_path):
    two_sources(tmp_path)
    manifest = blend.plan(blend_config(tmp_path), budget=40)
    live = replay.CorpusReader(str(tmp_path), manifest)
    try:
        samples = live.samples(list(range(40)), 40)
        with pytest.raises(RuntimeError, match="holds 40 samples"):
            live.samples([40], 41)
    finally:
        live.close()
    origin = [int(sample["tokens"][0]) // 100 for sample in samples]
    web = [o for o in origin if o < 500]
    math = [o - 500 for o in origin if o >= 500]
    assert len(web) == 30 and len(set(web)) == 30 and max(web) < 32
    assert len(math) == 10 and len(set(math)) == 10 and max(math) < 16
    for sample in samples:  # Identity targets: each scored token's target is the token.
        assert torch.equal(
            sample["teacher_indices"].reshape(-1), sample["tokens"][sample["loss_mask"] != 0].long()
        )
    # Sources are spread along the stream, so every lane mixes them.
    lane_origins = [{origin[p] >= 500 for p in range(lane, 40, 4)} for lane in range(4)]
    assert sum(len(found) == 2 for found in lane_origins) >= 2


def test_corpus_reader_only_opens_the_lanes_of_its_rank(tmp_path):
    two_sources(tmp_path)
    manifest = blend.plan(blend_config(tmp_path), budget=40)
    live = replay.CorpusReader(str(tmp_path), manifest, targets=False)
    try:
        # DP rank 1 of 2 with MBS 2 reads positions 2, 3, 6, 7, ...: lanes 2 and 3 only.
        positions = [p for p in range(40) if (p % 4) // 2 == 1]
        assert len(live.samples(positions, 40)) == 20
        assert sorted(live.lanes) == [2, 3]
    finally:
        live.close()


def test_plan_hash_identifies_the_schedule_not_the_budget(tmp_path):
    two_sources(tmp_path)
    manifest = blend.plan(blend_config(tmp_path), budget=40)
    assert blend.manifest_hash(manifest) == manifest["hash"]
    rounded = blend.plan(blend_config(tmp_path), budget=37)  # Also 4 lanes x 10 samples.
    assert rounded["budget"] != manifest["budget"] and rounded["hash"] == manifest["hash"]
    files = manifest["files"]
    for change in ({"size": files["size"] + 1}, {"path": [p + "x" for p in files["path"]]}):
        assert blend.manifest_hash({**manifest, "files": {**files, **change}}) != manifest["hash"]
    with pytest.raises(ValueError, match="cannot recompute"):
        blend.manifest_hash(blend.rank_plan(manifest, dp_rank=0, dp_size=2, micro_batch_size=2))


@pytest.mark.parametrize(
    "lanes,lane_samples,dp_size,mbs,start",
    [
        (4, 10, 2, 2, 0),
        (4, 10, 3, 1, 0),
        (8, 3, 2, 3, 0),
        (8, 1, 4, 4, 0),
        # A resume that changes DP or MBS keeps the old run's cursor (e.g. DP 2 x MBS 4
        # for 3 iterations), which need not be a multiple of the new D * MBS.
        (64, 8, 4, 4, 24),
        (8, 4, 3, 2, 10),
    ],
)
def test_rank_lanes_match_megatrons_positions(lanes, lane_samples, dp_size, mbs, start):
    total = lanes * lane_samples
    for rank in range(dp_size):
        positions = [
            start + (m * dp_size + rank) * mbs + j
            for m in range(total)
            for j in range(mbs)
            if start + (m * dp_size + rank) * mbs + j < total
        ]
        found = blend.rank_lanes(
            lanes, total, dp_rank=rank, dp_size=dp_size, micro_batch_size=mbs, start=start
        )
        assert found.tolist() == sorted({p % lanes for p in positions})


def test_rank_plan_holds_only_its_lanes_and_their_blocks(tmp_path):
    two_sources(tmp_path)
    manifest = blend.plan(blend_config(tmp_path), budget=40)
    local = blend.rank_plan(manifest, dp_rank=1, dp_size=2, micro_batch_size=2)
    assert local["lane_ids"].tolist() == [2, 3] and local["hash"] == manifest["hash"]

    def pieces(plan, lane):
        """A lane's pieces, independent of the plan's table numbering."""
        index = int(np.searchsorted(plan["lane_ids"], lane))
        rows = plan["segments"][plan["lane_starts"][index] : plan["lane_starts"][index + 1]]
        found = []
        for block, first, end in rows.tolist():
            entry = plan["blocks"][block]
            file = int(entry["file"])
            source = plan["sources"][plan["files"]["source"][file]]["name"]
            path = f"{source}/{plan['files']['path'][file]}"
            found.append((path, int(entry["offset"]), first, end))
        return found

    for lane in (2, 3):
        assert pieces(local, lane) == pieces(manifest, lane)
    assert sorted(set(local["segments"]["block"].tolist())) == list(range(len(local["blocks"])))
    assert sorted(set(local["blocks"]["file"].tolist())) == list(range(len(local["files"]["path"])))
    assert len(local["blocks"]) < len(manifest["blocks"])
    # Every rank's lanes together are the whole plan.
    other = blend.rank_plan(manifest, dp_rank=0, dp_size=2, micro_batch_size=2)
    assert other["lane_ids"].tolist() == [0, 1]
    every = blend.rank_plan(manifest, dp_rank=0, dp_size=3, micro_batch_size=1)
    assert every["lane_ids"].tolist() == [0, 1, 2, 3]  # 4 lanes are not a multiple of 3.


def test_rank_local_reader_serves_the_whole_plans_samples(tmp_path):
    two_sources(tmp_path)
    manifest = blend.plan(blend_config(tmp_path), budget=40)
    positions = [p for p in range(40) if (p % 4) // 2 == 1]
    for targets in (True, False):
        readers = [
            replay.CorpusReader(str(tmp_path), plan, targets=targets)
            for plan in (
                manifest,
                blend.rank_plan(manifest, dp_rank=1, dp_size=2, micro_batch_size=2),
            )
        ]
        try:
            whole, local = (reader.samples(positions, 40) for reader in readers)
            with pytest.raises(RuntimeError, match="lane 0 is not in this rank's plan"):
                readers[1].samples([0], 40)
        finally:
            for reader in readers:
                reader.close()
        assert len(whole) == len(local) == 20
        for expected, sample in zip(whole, local):
            assert expected.keys() == sample.keys() and ("teacher_values" in sample) == targets
            for key, value in expected.items():
                same = torch.equal if torch.is_tensor(value) else (lambda a, b: a == b)
                assert same(value, sample[key]), key


def test_shared_schema_decodes_blocks_without_their_footer():
    files = []
    for ids, teacher in (([0, 1, 2], "/teacher@1"), ([3, 4], "/teacher@2")):
        metadata = settings(recorded={"teacher": teacher})
        batch = arrow.samples_batch(
            *make_record(codec.capture_batch(inputs(ids)), metadata["contract"]),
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


def test_student_trains_on_a_corpus_blend_and_resumes_only_on_the_same_plan(
    tmp_path, runtime_environment
):
    args, runtime, _ = runtime_environment
    two_sources(tmp_path, tokenizer=runtime.tokenizer_identity())
    config = tmp_path / "blend.json"
    config.write_text(json.dumps(blend_config(tmp_path)))
    args.logits_load_inputs, args.logits_load_dir, args.logits_load_shuffle_shards = (
        False,
        None,
        None,
    )
    args.logits_load_corpus_blend = str(config)
    args.mtp_num_layers, args.dataloader_type, args.train_iters = None, "single", 5
    runtime.validate_options(args)
    assert args.logits_load_inputs and args.logits_load_dir == str(tmp_path)
    runtime.initialize_replay(args)
    assert runtime._PLAN["corpus"] and runtime._PLAN["available"] == 40
    planned = args.logits_load_corpus_manifest_hash
    iterator = build_loader_iterator(runtime, args, 0)
    try:
        batch = next(iterator)
        assert batch["tokens"].shape == (2, 8) and batch["_kd_sample_ids"] == [0, 1]
    finally:
        iterator.close()
    runtime.ensure_replay_frontier(args)  # 0 + 8 <= 40, no listing.
    args.consumed_train_samples = 40
    with pytest.raises(RuntimeError, match="exhausted at 40"):
        runtime.ensure_replay_frontier(args)
    # A resume plans the same schedule; a changed config is refused.
    runtime._PLAN, args.consumed_train_samples = None, 8
    runtime.initialize_replay(args)
    assert args.logits_load_corpus_manifest_hash == planned
    runtime._PLAN = None
    config.write_text(json.dumps(blend_config(tmp_path, seed=9)))
    with pytest.raises(RuntimeError, match="no longer plans the schedule"):
        runtime.initialize_replay(args)


@pytest.mark.parametrize(
    "change,message",
    [
        ({"logits_load_shuffle_shards": 3}, "ordered by its plan"),
        ({"logits_save_inputs": True}, "both dump and load"),
    ],
)
def test_corpus_blend_validation(tmp_path, runtime_environment, change, message):
    args, runtime, _ = runtime_environment
    config = tmp_path / "blend.json"
    config.write_text(json.dumps(blend_config(tmp_path)))
    args.logits_load_corpus_blend = str(config)
    args.logits_load_shuffle_shards = None
    for key, value in change.items():
        setattr(args, key, value)
    with pytest.raises(ValueError, match=message):
        runtime.validate_options(args)


def test_unfrozen_teacher_may_use_dropout(runtime_environment):
    # An unfrozen teacher's dump is a record of its training run, dropout included.
    args, runtime, _ = runtime_environment
    dump_args(args)
    args.freeze_all_layers = False
    args.hidden_dropout = args.attention_dropout = 0.1
    runtime.validate_options(args)


@pytest.mark.parametrize(
    "fp8,fp4,expected",
    [
        (None, None, "bf16"),
        ("e4m3", None, "bf16+fp8:e4m3/delayed"),
        (None, "e2m1", "bf16+fp4:e2m1/nvfp4"),
    ],
)
def test_teacher_identity_and_precision_are_recorded(
    tmp_path, runtime_environment, fp8, fp4, expected
):
    args, runtime, _ = runtime_environment
    args.fp8, args.fp8_recipe, args.fp4, args.fp4_recipe = fp8, "delayed", fp4, "nvfp4"
    args.load = str(tmp_path)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("2000\n")
    metadata = runtime._dump_settings(teacher_saver(runtime, tmp_path))
    assert metadata["provenance"]["teacher_precision"] == expected
    assert metadata["recorded"]["teacher"] == f"{tmp_path}@2000"
    assert metadata["recorded"]["train_samples"] == args.train_iters * args.global_batch_size


def test_format_contract_imports_without_megatron():
    import subprocess

    path = Path(_package.__path__[0]) / "format" / "contract.py"
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('contract', {str(path)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "assert not any(name == 'megatron' or name.startswith('megatron.') for name in sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def replay_cache(tmp_path, args, runtime, *, iterations=4):
    """Create a runtime-compatible cache."""
    contract = {"tokenizer": runtime.tokenizer_identity()}
    storage, metadata = write_cache(tmp_path, iterations=iterations, contract=contract)
    args.logits_load_dir = str(tmp_path)
    return storage, metadata


def build_loader_iterator(runtime, args, consumed):
    loader = runtime.build_replay_loader(args, consumed=consumed)
    return iter(loader.dataset)


def test_loader_enables_shuffling_with_seed_zero(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    args.logits_load_shuffle_shards = 0
    args.train_iters = 8  # Exactly the 64 cached samples: one pass.
    storage, metadata = replay_cache(tmp_path, args, runtime, iterations=8)
    runtime.initialize_replay(args)
    iterator = build_loader_iterator(runtime, args, 0)
    expected = reader(storage, metadata, shuffle=True, seed=0)
    try:
        assert iterator.reader.groups == expected.groups
        assert iterator.reader.groups != groups(storage, metadata)
        batch = next(iterator)
        assert batch["_kd_sample_ids"] == ids_of(expected.samples([0, 1], 4))
        assert torch.is_tensor(batch["_kd_values"])  # This CP rank's shard only.
    finally:
        iterator.close()
        expected.close()


def test_shuffled_resume_reuses_the_checkpointed_extent(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    storage, metadata = replay_cache(tmp_path, args, runtime)
    before = set(storage.list("*"))
    runtime.initialize_replay(args)
    assert args.logits_load_replay_end == 32
    expected_reader = reader(storage, metadata, shuffle=True, seed=7)
    expected = ids_of(expected_reader.samples([8, 9], 10))
    expected_reader.close()
    assert set(storage.list("*")) == before  # Students need only read access.
    # The teacher keeps publishing; a resume must still shuffle the original extent.
    replay_cache(tmp_path, args, runtime, iterations=8)
    args.consumed_train_samples = 8
    runtime._PLAN = None
    runtime.initialize_replay(args)
    assert runtime._PLAN["groups"] == [(0, 16), (16, 32)]
    iterator = build_loader_iterator(runtime, args, args.consumed_train_samples)
    try:
        assert next(iterator)["_kd_sample_ids"] == expected
    finally:
        iterator.close()


def test_shuffled_resume_requires_the_planned_extent(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    replay_cache(tmp_path, args, runtime)
    args.logits_load_replay_end = 48
    with pytest.raises(RuntimeError, match="planned over samples up to 48"):
        runtime.initialize_replay(args)


def test_shuffled_replay_repeats_whole_passes(tmp_path, runtime_environment, monkeypatch):
    args, runtime, _ = runtime_environment
    args.train_iters = 10  # 80 samples from a 32-sample cache: three passes.
    storage, metadata = replay_cache(tmp_path, args, runtime)
    runtime.initialize_replay(args)
    assert runtime._PLAN["passes"] == 3 and runtime._PLAN["available"] == 96
    single = reader(storage, metadata, shuffle=True, seed=7)
    full = reader(storage, metadata, shuffle=True, seed=7, passes=3)
    args.consumed_train_samples = 32  # The second pass starts here.
    iterator = build_loader_iterator(runtime, args, args.consumed_train_samples)
    try:
        assert iterator.reader.groups == full.groups
        passes = [full.groups[i : i + 2] for i in (0, 2, 4)]
        assert passes[0] == single.groups  # The first pass is the single-pass order.
        assert all(sorted(order) == groups(storage, metadata) for order in passes)
        assert next(iterator)["_kd_sample_ids"] == ids_of(full.samples([32, 33], 34))
    finally:
        iterator.close()
        single.close()
        full.close()
    # A fixed extent never lists again, and running past the last pass fails on every rank.
    monkeypatch.setattr(runtime, "discover_groups", lambda *a: pytest.fail("listed"))
    args.consumed_train_samples = 88
    runtime.ensure_replay_frontier(args)
    args.consumed_train_samples = 96
    with pytest.raises(RuntimeError, match="exhausted at 96 samples; requested 104"):
        runtime.ensure_replay_frontier(args)


def test_repeat_budget_growth_only_appends_passes(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    storage, metadata = replay_cache(tmp_path, args, runtime, iterations=8)
    short = reader(storage, metadata, shuffle=True, seed=7, passes=2)
    long = reader(storage, metadata, shuffle=True, seed=7, passes=5)
    try:
        assert long.groups[: len(short.groups)] == short.groups
        assert long.total_samples == 5 * 64
    finally:
        short.close()
        long.close()
    # A resumed cursor beyond the budget still gets enough passes.
    args.train_iters = 1
    args.consumed_train_samples = 100
    runtime.initialize_replay(args)
    assert runtime._PLAN["passes"] == 2


def test_sequential_replay_never_repeats(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    args.logits_load_shuffle_shards = None
    replay_cache(tmp_path, args, runtime)
    runtime.initialize_replay(args)  # Budget 1024 > 32 published samples.
    assert runtime._PLAN["passes"] == 1 and runtime._PLAN["available"] == 32


def test_sequential_resume_sees_new_groups(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    args.logits_load_shuffle_shards = None
    storage, metadata = replay_cache(tmp_path, args, runtime)
    runtime.initialize_replay(args)
    args.consumed_train_samples = 16
    replay_cache(tmp_path, args, runtime, iterations=6)
    runtime._PLAN = None
    runtime.initialize_replay(args)
    assert runtime._PLAN["available"] == 48
    assert args.logits_load_replay_end is None


def test_resume_validates_sample_cursor(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    args.logits_load_shuffle_shards = None  # A shuffled plan would repeat to cover it.
    replay_cache(tmp_path, args, runtime)
    args.consumed_train_samples = 40
    with pytest.raises(RuntimeError, match="cursor 40 exceeds"):
        runtime.initialize_replay(args)


def test_student_rejects_incompatible_cache(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    replay_cache(tmp_path, args, runtime)
    args.padded_vocab_size = 2  # Smaller than the 3-token tokenizer: real tokens would be lost.
    with pytest.raises(RuntimeError, match="smaller than the tokenizer"):
        runtime.initialize_replay(args)


@pytest.mark.parametrize("shuffle", [False, True])
def test_resume_can_switch_to_identically_dumped_replacement(
    tmp_path, runtime_environment, shuffle
):
    args, runtime, _ = runtime_environment
    args.logits_load_shuffle_shards = 7 if shuffle else None
    original, metadata = replay_cache(tmp_path / "original", args, runtime)
    runtime.initialize_replay(args)
    original_reader = reader(original, metadata, shuffle=shuffle, seed=7)
    expected = ids_of(original_reader.samples([8, 9], 10))
    original_reader.close()
    args.consumed_train_samples = 8
    replay_cache(tmp_path / "replacement", args, runtime)
    runtime._PLAN = None
    runtime.initialize_replay(args)
    iterator = build_loader_iterator(runtime, args, args.consumed_train_samples)
    try:
        batch = next(iterator)
        assert batch["_kd_sample_ids"] == expected
        assert torch.equal(
            scored(batch["tokens"], batch["loss_mask"]).T, batch["_kd_indices"].squeeze(-1)
        )
    finally:
        iterator.close()


def test_frontier_is_collective_and_errors_together(tmp_path, runtime_environment, monkeypatch):
    args, runtime, _ = runtime_environment
    args.logits_load_shuffle_shards = None
    storage, metadata = replay_cache(tmp_path, args, runtime, iterations=2)
    runtime.initialize_replay(args)
    live = reader(storage, metadata)
    runtime._PLAN["readers"].append(live)
    listings = []
    original = runtime.discover_groups
    monkeypatch.setattr(runtime, "discover_groups", lambda *a: listings.append(a) or original(*a))
    args.consumed_train_samples = 8
    runtime.ensure_replay_frontier(args)  # 8 + 8 <= 16: no listing.
    assert not listings
    replay_cache(tmp_path, args, runtime, iterations=4)
    args.consumed_train_samples = 16
    runtime.ensure_replay_frontier(args)
    assert len(listings) == 1
    assert runtime._PLAN["available"] == 32 and live.total_samples == 32
    # A hole: the next range's owner has not published yet; every rank raises the same error.
    write_cache(tmp_path, start=6, iterations=8, metadata=metadata)
    args.consumed_train_samples = 32
    payload = []

    def broadcast(result, src):
        if payload:
            result[:] = payload
        else:
            payload[:] = result

    monkeypatch.setattr(runtime.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(runtime.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(runtime.dist, "broadcast_object_list", broadcast)
    with pytest.raises(RuntimeError, match="exhausted at 32 samples; requested 40.*parallel dump"):
        runtime.ensure_replay_frontier(args)
    monkeypatch.setattr(runtime.dist, "get_rank", lambda: 1)  # A peer receives the same plan.
    with pytest.raises(RuntimeError, match="exhausted at 32 samples; requested 40"):
        runtime.ensure_replay_frontier(args)
    assert len(listings) == 2


def test_first_train_step_establishes_the_replay_plan(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    args.logits_load_shuffle_shards = None
    replay_cache(tmp_path, args, runtime)
    loader = runtime.build_replay_loader(args, consumed=0)  # Before any plan exists.
    assert runtime._PLAN is None
    assert not runtime.before_train_step(args)
    assert runtime._PLAN["available"] == 32
    iterator = iter(loader.dataset)
    try:
        assert next(iterator)["_kd_sample_ids"] == [0, 1]
    finally:
        iterator.close()


def test_targets_are_handed_from_get_batch_to_forward_step(runtime_environment, monkeypatch):
    args, runtime, _ = runtime_environment
    runtime._PLAN = {"metadata": {"tokenizer": {"eod": 2}}, "readers": []}
    mpu = sys.modules["megatron.core"].parallel_state
    mpu.is_pipeline_last_stage = lambda **kw: True
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cached = types.ModuleType(f"{_namespace}.cached_logits_loss")
    logits = iter(["logits-0", "logits-1"])
    cached.get_student_logits_capture = lambda: types.SimpleNamespace(pop=lambda: next(logits))
    monkeypatch.setitem(sys.modules, cached.__name__, cached)
    cached_batch = {
        "tokens": torch.zeros(1, 8, dtype=torch.long),
        "_kd_values": torch.ones(8, 1, 1),
        "_kd_indices": torch.zeros(8, 1, 1, dtype=torch.long),
        "_kd_tail": torch.zeros(8, 1),
        "_kd_sample_ids": [3],
    }
    for attempt in range(2):  # A rerun re-reads the same cached batch.
        model_batch = runtime.on_tp0_batch(cached_batch)
        assert set(model_batch) == {"tokens"}
        runtime.stage_targets()
        bound = runtime.take_targets()
        assert bound["sample_ids"] == [3] and bound["logits"] == f"logits-{attempt}"
        assert torch.equal(bound["values"], cached_batch["_kd_values"])
        assert runtime.take_targets() is None  # Consumed by exactly one forward.
    runtime.on_tp0_batch({"tokens": torch.zeros(1, 8, dtype=torch.long)})  # Validation data.
    runtime.stage_targets()
    assert runtime.take_targets() is None


def test_frontier_rejects_changed_published_prefix(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    args.logits_load_shuffle_shards = None
    replay_cache(tmp_path, args, runtime, iterations=2)
    runtime.initialize_replay(args)
    (tmp_path / flush_path(0, 2)).unlink()
    args.consumed_train_samples = 16
    with pytest.raises(RuntimeError, match="Previously published"):
        runtime.ensure_replay_frontier(args)


def test_context_parallel_replay_scatters_shards_and_errors(runtime_environment, monkeypatch):
    _, runtime, _ = runtime_environment
    mpu = sys.modules["megatron.core"].parallel_state
    mpu.get_context_parallel_group = lambda: "cp"
    monkeypatch.setattr(runtime.dist, "get_global_rank", lambda group, rank: 11)
    sent = []

    def scatter(output, payload, src, group):
        assert (src, group) == (11, "cp")
        if payload is not None:
            sent[:] = payload
        output[0] = sent[rank[0]]

    monkeypatch.setattr(runtime.dist, "scatter_object_list", scatter)
    batch = {"tokens": torch.zeros(1), "_kd_values": ["v0", "v1"], "_kd_indices": ["i0", "i1"]}
    rank = [0]
    sender = runtime._ContextParallelReplay(lambda: iter([batch]), 0, 2)
    assert next(sender)["_kd_values"] == "v0"
    rank[0] = 1
    receiver = runtime._ContextParallelReplay(None, 1, 2)
    assert next(receiver)["_kd_indices"] == "i1"

    def broken():
        raise ValueError("corrupt file")
        yield

    rank[0] = 0
    with pytest.raises(RuntimeError, match="corrupt file"):
        next(runtime._ContextParallelReplay(broken, 0, 2))
    rank[0] = 1
    with pytest.raises(RuntimeError, match="corrupt file"):
        next(receiver)


@pytest.mark.parametrize(
    "option", ["logits_load_inputs", "logits_load_shuffle_shards", "seq_length"]
)
def test_standard_checkpoint_arg_checks_reject_replay_option_changes(runtime_environment, option):
    args, _, _ = runtime_environment
    args.num_layers, args.hidden_size, args.num_attention_heads = 2, 8, 2  # Saved values.
    args.add_position_embedding = True
    args.phase_transition_iterations = None
    path = Path(_package.__path__[0]).parent / "checkpointing.py"
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "check_checkpoint_args"
    )
    section = types.SimpleNamespace
    config = section(
        checkpoint=section(ckpt_format="torch_dist"),
        model=section(
            seq_length=args.seq_length,
            transformer=section(
                num_layers=args.num_layers,
                hidden_size=args.hidden_size,
                num_attention_heads=args.num_attention_heads,
                gdp_num_householder=3,
                wide_residual=None,
            ),
        ),
        tokenizer=section(vocab_file=None),
        rng=section(data_parallel_random_init=False),
    )
    namespace = {
        "get_args": lambda: args,
        "get_run_config": lambda: config,
        "get_checkpoint_version": lambda: 3.0,
        "Optional": typing.Optional,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    saved = types.SimpleNamespace(**vars(args))
    namespace["check_checkpoint_args"](saved)
    value = getattr(saved, option)
    setattr(saved, option, not value if isinstance(value, bool) else value + 1)
    with pytest.raises(AssertionError, match=option):
        namespace["check_checkpoint_args"](saved)


def teacher_saver(runtime, tmp_path, dp_size=2):
    return types.SimpleNamespace(
        dp_size=dp_size,
        cp_size=1,
        metadata_dict={
            "saver": {"k": 1, "p": None, "min_k": 1, "save_dtype": "fp32"},
            "identifiers": {"seed": 7},
        },
        save_dir=str(tmp_path),
    )


def teacher_cache(tmp_path, runtime, args, **kwargs):
    saver = teacher_saver(runtime, tmp_path)
    shared = runtime._dump_settings(saver)
    shared["contract"]["first_iteration"] = kwargs.pop("first_iteration", 0)
    return write_cache(tmp_path, metadata=shared, **kwargs)


@pytest.mark.parametrize("create_attention_mask", [False, True])
def test_teacher_and_student_use_effective_attention_mode(
    tmp_path, runtime_environment, create_attention_mask
):
    args, runtime, _ = runtime_environment
    args.reset_attention_mask = True
    args.create_attention_mask_in_dataloader = create_attention_mask
    metadata = runtime._dump_settings(teacher_saver(runtime, tmp_path))
    metadata["contract"]["first_iteration"] = 0
    expected = "causal_eod_reset" if create_attention_mask else "causal"
    contract = metadata["contract"]
    assert contract["attention_mode"] == expected
    assert contract["prefix_stable"] is True
    assert set(contract) == {*codec.REQUIRED_KEYS, *codec.REPLAY_KEYS}
    assert set(metadata["recorded"]) == set(codec.RECORDED_KEYS)
    assert metadata["provenance"]["producer"] == "megatron"
    runtime._check_student_compatibility(args, metadata)
    args.create_attention_mask_in_dataloader = not create_attention_mask
    with pytest.raises(ValueError, match="attention_mode"):
        runtime._check_student_compatibility(args, metadata)


@pytest.mark.parametrize(
    "seq_length,prefix_stable,ok",
    [(4, True, True), (4, False, False), (8, False, True), (12, False, True)],
)
def test_prefix_shortening_is_checked_per_sample(tmp_path, seq_length, prefix_stable, ok):
    # Stored samples have 8 tokens; the producer's recorded seq_length plays no role.
    storage, metadata = write_cache(
        tmp_path, iterations=2, contract={"prefix_stable": prefix_stable, "seq_length": 64}
    )
    live = reader(storage, metadata)
    samples = live.samples([0, 1], 2)
    live.close()
    if ok:
        result = replay.collate_samples(samples, seq_length, prefix_stable=prefix_stable)
        assert result["tokens"].shape == (2, seq_length)
    else:
        with pytest.raises(ValueError, match="prefix-stable"):
            replay.collate_samples(samples, seq_length, prefix_stable=prefix_stable)


def column_layout_batch():
    """One stored sample whose rows retain all their mass (u16+u8 indices)."""
    values = torch.zeros(8, 1)
    record = codec.finalize_record(
        codec.capture_batch(inputs([0])),
        values,
        torch.zeros(8, 1, dtype=torch.long),
        codec.tail_logprob(values),
        isolated=False,
    )
    return arrow.samples_batch(*record, vocab_size=1 << 17)


@pytest.mark.parametrize("change", [*arrow.INPUT_COLUMNS, "tail", "order"])
def test_only_the_formats_column_layout_is_accepted(change):
    def encode(schema):
        return base64.b64encode(schema.serialize().to_pybytes()).decode()

    batch = column_layout_batch()
    assert arrow.load_schema(encode(batch.schema)) == batch.schema
    # An optional column a reader does not know is ignored; required data uses features.
    entropy = pa.array([[0.5]], pa.large_list(pa.float32()))
    extra = batch.append_column("teacher_entropy", entropy)
    assert arrow.load_schema(encode(extra.schema)) == extra.schema
    arrow.decode_block(extra, vocab_size=1 << 17)
    if change == "order":  # Input-only reads select the input columns by position.
        names = batch.schema.names
        batch = batch.select([names[1], names[0], *names[2:]])
    else:  # A missing input column, or a missing tail.
        batch = batch.drop_columns([change])
    with pytest.raises(ValueError, match="must start with"):
        arrow.load_schema(encode(batch.schema))


def test_blocks_need_the_vocabulary_index_width():
    batch = column_layout_batch()
    arrow.decode_block(batch, vocab_size=1 << 17)
    with pytest.raises(ValueError, match="index encoding"):
        arrow.decode_block(batch.drop_columns(["indices_high"]), vocab_size=1 << 17)


def eod_sample():
    """One stored EOD-reset sample of three documents: [5], [6, 7], [8]."""
    return {
        "tokens": torch.tensor([5, 6, 7, 8]),
        "labels": torch.tensor([2, 7, 2, 9]),
        "position_ids": torch.tensor([0, 2, 3, 5]),
        "loss_mask": torch.ones(4, dtype=torch.bool),
        "segments": torch.tensor([1, 2, 1]),
        "sample_id": 0,
    }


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
    record, rows, _, _ = codec.finalize_record(captured, *targets, isolated=False, eod_id=2)
    assert record["segment_lengths"].tolist() == [2, 3, 1] and rows.shape[0] == 6
    # With EOD tokens unscored (``--eod-mask-loss``), each document drops its EOD.
    captured["loss_mask"] = torch.tensor([True, False, True, True, False, True])
    record, rows, _, _ = codec.finalize_record(captured, *targets, isolated=False, eod_id=2)
    assert record["tokens"].tolist() == [5, 6, 7, 8]
    assert record["position_ids"].tolist() == [0, 2, 3, 5]  # Teacher positions are kept.
    assert record["segment_lengths"].tolist() == [1, 2, 1] and rows.shape[0] == 4
    # Without EOD resets, the whole sample is one segment.
    record, _, _, _ = codec.finalize_record(captured, *targets, isolated=False)
    assert record["segment_lengths"].tolist() == [6]


def test_student_dense_mask_follows_stored_segments(runtime_environment):
    args, runtime, _ = runtime_environment
    args.create_attention_mask_in_dataloader = True
    batch = replay.collate_samples([eod_sample()], 6)
    assert batch["_kd_segment_ids"].tolist() == [[0, 1, 1, 2, 3, 3]]  # Padding: its own.
    result, _ = runtime.prepare_replay_batch(batch)
    assert "_kd_segment_ids" not in result
    allowed = ~result["attention_mask"]
    assert allowed.shape == (1, 1, 6, 6)
    assert allowed[0, 0, 2].tolist() == [False, True, True, False, False, False]
    assert allowed[0, 0, 3].tolist() == [False, False, False, True, False, False]
    # A shorter student keeps a prefix of the documents.
    assert replay.collate_samples([eod_sample()], 2)["_kd_segment_ids"].tolist() == [[0, 1]]


def test_megatron_hf_tokenizer_fingerprint_matches_other_producers(
    runtime_environment, monkeypatch
):
    _, runtime, _ = runtime_environment

    class HF:
        bos_token_id, eos_token_id, pad_token_id, unk_token_id = 1, 2, None, 0

        def get_vocab(self):
            return {"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3}

        def __len__(self):
            return 4

    wrapper = types.SimpleNamespace(eod=2, _tokenizer=types.SimpleNamespace(tokenizer=HF()))
    monkeypatch.setattr(sys.modules["megatron.training"], "get_tokenizer", lambda: wrapper)
    assert runtime.tokenizer_identity() == codec.hf_tokenizer_identity(HF())


@pytest.mark.parametrize(
    "divisor,seq_length,ok",
    [
        (1, 8, True),
        (4, 8, True),  # Segments of 4 re-pad to 4 for a CP=2 student.
        (8, 8, False),  # A CP=4 student's padding no longer fits.
        (1, 16, True),  # Longer packs re-pad into more room.
        (8, 16, True),
        (1, 4, False),  # Two segments can't be shortened.
    ],
)
def test_packed_samples_are_checked_per_sample(tmp_path, divisor, seq_length, ok):
    # The producer recorded divisor 1 and a longer seq_length; neither is checked per file.
    storage, metadata = write_cache(
        tmp_path, packed=True, contract={"padding_divisor": 1, "seq_length": 64}
    )
    live = reader(storage, metadata)
    samples = live.samples([0, 1], 2)
    live.close()
    if ok:
        replay.collate_samples(samples, seq_length, packed=True, divisor=divisor)
    else:
        with pytest.raises(ValueError, match="student sequence length"):
            replay.collate_samples(samples, seq_length, packed=True, divisor=divisor)


@pytest.mark.parametrize("prefix_stable", [True, False])
def test_long_single_segment_packed_sample_is_prefix_shortened(prefix_stable):
    sample = {
        "tokens": torch.arange(8),
        "labels": torch.arange(1, 9),
        "position_ids": torch.arange(8),
        "loss_mask": torch.ones(8),
        "segments": torch.tensor([8]),
        "sample_id": 0,
    }
    if not prefix_stable:
        with pytest.raises(ValueError, match="prefix-stable"):
            replay.collate_samples([sample], 4, packed=True, prefix_stable=False)
        return
    result = replay.collate_samples([sample], 4, packed=True, divisor=2)
    assert result["tokens"].tolist() == [[0, 1, 2, 3]]
    assert result["cu_seqlens"].tolist() == [[0, 4]]


@pytest.mark.parametrize(
    "start,exit_interval,expected",
    [
        (0, None, (0, 128)),
        (4, 4, (4, 8)),
        (6, 4, (6, 8)),
        (124, 8, (124, 128)),
        (4, None, (4, 128)),
    ],
)
def test_dump_range_starts_at_the_restored_iteration(
    runtime_environment, start, exit_interval, expected
):
    args, runtime, _ = runtime_environment
    args.consumed_train_samples = start * args.global_batch_size  # Override, else tracker.
    args.exit_interval = exit_interval
    assert runtime.dump_range(args) == expected


def test_teacher_rewrites_its_range_like_a_checkpoint_resume(tmp_path, runtime_environment, capsys):
    args, runtime, _ = runtime_environment
    dump_args(args)
    args.logits_save_dir = str(tmp_path)
    args.exit_interval = 4
    saver = teacher_saver(runtime, tmp_path)
    metadata = runtime.initialize_dump_metadata(saver)  # Empty cache.
    assert metadata["contract"]["first_iteration"] == 0
    assert metadata["contract"]["global_batch_size"] == 8
    teacher_cache(tmp_path, runtime, args, iterations=8)  # Flushes of iterations 0-2, ..., 6-8.
    (tmp_path / flush_path(6, 8)).unlink()  # An interrupted flush.
    storage = storage_module.Storage(str(tmp_path))

    def spans():
        return storage_module.object_spans(
            storage_module.flush_objects(storage, storage_module.REPLAY), storage_module.REPLAY
        )

    # Restart at iteration 4 (to iteration 8): everything written there is rewritten,
    # including complete flushes, while earlier ranges are kept.
    args.consumed_train_samples = 4 * 8
    runtime.initialize_dump_metadata(saver)
    assert "replacing 2 existing flushes (iterations 4-8)" in capsys.readouterr().out
    assert not (tmp_path / storage_module.flush_dir(storage_module.REPLAY, 4, 6)).exists()
    assert not (tmp_path / storage_module.flush_dir(storage_module.REPLAY, 6, 8)).exists()
    assert spans() == [(0, 2), (2, 4)]
    # Another job's range (from iteration 8 on) is never touched.
    teacher_cache(tmp_path, runtime, args, start=8, iterations=10)
    runtime.initialize_dump_metadata(saver)
    assert spans() == [(0, 2), (2, 4), (8, 10)]
    # A start inside a published flush would leave half of it stale.
    args.consumed_train_samples = 3 * 8
    with pytest.raises(RuntimeError, match="only partly rewritten"):
        runtime.initialize_dump_metadata(saver)
    # Writer layout belongs to each group and may change for a later job.
    args.consumed_train_samples = 4 * 8
    args.micro_batch_size = 1
    runtime.initialize_dump_metadata(saver)
    args.consumed_train_samples, args.exit_interval = 0, None
    runtime.initialize_dump_metadata(saver)
    assert spans() == []


def test_unfrozen_teacher_recovers_first_iteration(tmp_path, runtime_environment):
    args, runtime, _ = runtime_environment
    dump_args(args)
    args.logits_save_dir = str(tmp_path)
    args.freeze_all_layers = False
    args.consumed_train_samples = 16
    saver = teacher_saver(runtime, tmp_path)
    assert runtime.initialize_dump_metadata(saver)["contract"]["first_iteration"] == 2
    teacher_cache(tmp_path, runtime, args, first_iteration=2, start=2, iterations=4)
    args.load = "resumed-training-checkpoint"
    args.consumed_train_samples = 32
    metadata = runtime.initialize_dump_metadata(saver)
    assert metadata["contract"]["first_iteration"] == 2
    assert metadata["recorded"]["teacher"] == "resumed-training-checkpoint"


def test_teacher_attempt_commit_discards_rerun_data(runtime_environment, monkeypatch):
    args, runtime, legacy = runtime_environment
    module = importlib.import_module(f"{_namespace}.v3_saver")
    monkeypatch.setattr(module, "get_args", lambda: args)
    monkeypatch.setattr(module, "get_num_microbatches", lambda: 2)
    args.global_batch_size = 4
    saver = module.PairedLogitsSaver.__new__(module.PairedLogitsSaver)
    saver.tp_rank = saver.cp_rank = saver.dp_rank = 0
    saver.cp_size = saver.dp_size = 1
    saver._initialized = True
    saver.metadata_dict = {"contract": {"attention_mode": "causal"}}
    saver._real_vocab_size = 1 << 17
    saver._captured = []
    saver._pending_writes = collections.OrderedDict()
    saver._process_single_microbatch = lambda logits: (
        logits.half(),
        logits.long(),
        torch.zeros(logits.shape[:2]),
    )

    def forward(ids):
        source = inputs(ids)
        saver.capture(source)
        saver._forward_hook(
            types.SimpleNamespace(training=True), (), source["tokens"].T.unsqueeze(-1)
        )

    saver.begin_attempt()
    forward([0, 1])
    forward([2, 3])
    assert not saver._pending_writes
    saver.begin_attempt()
    forward([4, 5])
    forward([6, 7])
    saver.commit_attempt()
    record = saver._pending_writes[(0, 4)]
    batch = record["batch"]
    assert "sample_ids" not in record and "sample_id" not in batch.schema.names
    restored, _ = arrow.decode_block(batch.select(list(arrow.INPUT_COLUMNS)))
    assert restored["tokens"][0] == 400
    # Identity targets are not log probabilities, so inspect the columns directly.
    values, indices, tail = batch_targets(batch)
    weights = restored["loss_mask"]
    assert torch.equal(restored["tokens"].long()[weights != 0], indices.squeeze(-1))
    assert torch.equal(values.long(), indices)
    assert tail.dtype == np.float32 and tail.shape == values.shape[:1]


def test_saver_writes_files_readable_by_replay(tmp_path, runtime_environment, monkeypatch):
    args, runtime, _ = runtime_environment
    module = importlib.import_module(f"{_namespace}.v3_saver")
    metadata = settings()
    writes = {}
    for iteration in (0, 1):
        start, end = iteration * 8, (iteration + 1) * 8
        for rank in (0, 1):
            ids = [start + (mb * 2 + rank) * 2 + j for mb in range(2) for j in range(2)]
            record = make_record(codec.capture_batch(inputs(ids)), metadata["contract"])
            writes.setdefault(rank, {})[(start, end)] = {
                "start": start,
                "end": end,
                "batch": arrow.samples_batch(*record, vocab_size=1 << 17),
            }
    results = {}
    for rank in (0, 1):
        task = {
            "key": rank,
            "start": 0,
            "end": 2,
            "directory": storage_module.flush_dir(storage_module.REPLAY, 0, 2),
            "writer": rank,
            "writers": 2,
            "writer_mbs": 2,
        }
        module.PairedLogitsSaver._write_batched_tar(
            str(tmp_path), writes[rank], json.dumps(metadata), task, results, None
        )
    assert [(report["start"], report["end"]) for report in results.values()] == [(0, 2), (0, 2)]
    assert [report["part"]["path"] for report in results.values()] == [
        storage_module.part_name(rank) for rank in (0, 1)
    ]
    saver = finalizing_saver(module.PairedLogitsSaver, dp_size=2)
    saver.save_dir, saver.metadata_dict = str(tmp_path), metadata
    saver._publish_flush(0, 2, list(results.values()))
    storage = Storage(str(tmp_path))
    assert storage_module.flush_objects(storage, storage_module.REPLAY) == [
        flush_path(0, 2),
        part_path(0, 0, 2),
        part_path(1, 0, 2),
    ]
    index = json.loads(storage.read(flush_path(0, 2)))
    assert {key: index[key] for key in index if key not in ("schemas", "parts")} == {
        "group_version": 1,
        "start_iteration": 0,
        "end_iteration": 2,
        "writer_mbs": 2,
        "settings": metadata,
    }
    assert len(index["schemas"]) == 1  # Both writers' files share their columns.
    assert [(part["path"], part["schema"]) for part in index["parts"]] == [
        (storage_module.part_name(rank), 0) for rank in (0, 1)
    ]
    assert _read_meta(storage, (0, 2)) == metadata
    live = reader(storage, metadata)
    assert ids_of(live.samples(list(range(16)), 16)) == replay_order(0, 16)
    live.close()


def _loss_namespace(monkeypatch):
    """Execute the real shared LM/KD loss helpers without importing GPU startup."""
    path = Path(_package.__path__[0]) / "cached_logits_loss.py"
    names = {"topk_kl_div", "masked_loss_sum", "lm_loss_and_report", "add_kd_loss"}
    nodes = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    dist = types.SimpleNamespace(
        all_reduce=lambda *a, **kw: None,
        ReduceOp=torch.distributed.ReduceOp,
        ProcessGroup=torch.distributed.ProcessGroup,
    )
    namespace = {
        "torch": torch,
        "dist": dist,
        "dist_nn": None,
        "CACHED_LOGITS_LOGPROB_SENTINEL": -1e3,
        "parallel_state": types.SimpleNamespace(get_tensor_model_parallel_group=lambda: None),
        **{name: getattr(typing, name) for name in ("Dict", "Optional", "Tuple")},
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    cached = types.ModuleType(f"{_namespace}.cached_logits_loss")
    for name in names:
        setattr(cached, name, namespace[name])
    monkeypatch.setitem(sys.modules, cached.__name__, cached)
    return cached


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_paired_loss_uses_explicit_targets_and_keeps_gradients(
    runtime_environment, monkeypatch, dtype
):
    args, runtime, legacy = runtime_environment
    cached = _loss_namespace(monkeypatch)
    logits = torch.randn(8, 2, 3, dtype=dtype, requires_grad=True)
    cached.get_student_logits_capture = lambda: types.SimpleNamespace(pop=lambda: logits)
    monkeypatch.delitem(sys.modules, f"{_namespace}.v3_loss", raising=False)
    module = importlib.import_module(f"{_namespace}.v3_loss")
    monkeypatch.setattr(module, "get_args", lambda: args)
    teacher = torch.randn(8, 2, 3).log_softmax(-1)
    sidecar = runtime.bind_student_logits(
        {
            "values": teacher,
            "indices": torch.arange(3).expand(8, 2, -1),
            "tail": codec.tail_logprob(teacher),
        }
    )
    mask = torch.ones(2, 8)
    mask[0, 0] = 0
    labels = torch.randint(3, (8, 2))
    lm_losses = (
        torch.nn.functional.cross_entropy(
            logits.reshape(-1, 3), labels.reshape(-1), reduction="none"
        )
        .reshape(8, 2)
        .T
    )
    total, count, report = module.paired_loss(
        mask, lm_losses, types.SimpleNamespace(training=True), sidecar
    )
    expected = (teacher.exp() * (teacher - logits.float().log_softmax(-1))).sum(-1).T
    assert torch.allclose(
        total,
        args.logits_load_kd_loss_alpha * (expected * mask).sum()
        + 0.1 * (lm_losses.float() * mask).sum(),
        atol=1e-5,
    )
    total.backward()
    assert torch.isfinite(logits.grad).all()
    assert count == 15
    assert list(report) == ["lm loss", "logits distillation loss", "total loss"]
    lm_only = module.paired_loss(mask, lm_losses, types.SimpleNamespace(training=False), None)
    assert list(lm_only[2]) == ["lm loss"]


@pytest.mark.parametrize("alpha", [0.0, 0.5])
@pytest.mark.parametrize("missing_rows", [[1], [0, 1]])
def test_missing_kd_targets_keep_ce_loss_and_gradients(
    runtime_environment, monkeypatch, alpha, missing_rows
):
    args, _, _ = runtime_environment
    args.logits_load_kd_loss_alpha = alpha
    _loss_namespace(monkeypatch)
    monkeypatch.delitem(sys.modules, f"{_namespace}.v3_loss", raising=False)
    module = importlib.import_module(f"{_namespace}.v3_loss")
    monkeypatch.setattr(module, "get_args", lambda: args)
    teacher = torch.tensor([[2.0, 0.0, -1.0], [0.0, 2.0, -1.0], [1.0, 1.0, 0.0]]).log_softmax(-1)
    values = teacher.clone()
    values[missing_rows] = codec.LOGPROB_SENTINEL
    sample = {
        "tokens": torch.tensor([0, 1, 2], dtype=torch.int32),
        "labels": torch.tensor([1, 2, 0], dtype=torch.int32),
        "position_ids": torch.arange(3, dtype=torch.int32),
        "loss_mask": torch.tensor([1, 1, 0], dtype=torch.bool),
        "segments": torch.tensor([3]),
        "sample_id": 0,
        "teacher_values": values,
        "teacher_indices": torch.arange(3).expand(3, -1),
        "teacher_tail": codec.tail_logprob(values),
    }
    batch = replay.collate_samples([sample], 4)
    logits = torch.tensor(
        [[[0.0, 1.0, -1.0]], [[1.0, 0.0, -1.0]], [[-1.0, 0.0, 1.0]], [[0.0, 0.0, 0.0]]],
        requires_grad=True,
    )
    ce = torch.nn.functional.cross_entropy(
        logits[:, 0], batch["labels"][0], reduction="none"
    ).unsqueeze(0)
    total, count, report = module.paired_loss(
        batch["loss_mask"],
        ce,
        types.SimpleNamespace(training=True),
        {
            "logits": logits,
            "values": batch["_kd_values"][0],
            "indices": batch["_kd_indices"][0],
            "tail": batch["_kd_tail"][0],
        },
    )
    expected_kd = (teacher.exp() * (teacher - logits[:3, 0].log_softmax(-1))).sum(-1)
    expected_kd[missing_rows] = 0
    expected = (1 - alpha) * ce[0, :2].sum() + alpha * expected_kd[:2].sum()
    assert torch.allclose(total, expected, atol=1e-6)
    assert torch.allclose(report["lm loss"][0], ce[0, :2].sum())
    assert count == 2
    total.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[1].abs().sum() > 0  # CE still trains the token with no KD entries.
    assert (logits.grad[2:] == 0).all()  # Original masking and inserted padding remain unscored.


def legacy_saver_methods():
    """Execute the inherited TP/top-P helpers without Megatron GPU imports."""
    path = Path(_package.__path__[0]) / "logits_saver.py"
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))
    names = {
        "_process_single_microbatch",
        "_topk_logprobs",
        "_compute_global_topk",
        "_apply_topp_truncation",
    }
    nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    nodes += [
        n
        for n in cls.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_max_vocab_size" for t in n.targets)
    ]
    namespace = {
        "torch": torch,
        "dist": torch.distributed,
        "CACHED_LOGITS_INDEX_SENTINEL": -1,
        "CACHED_LOGITS_LOGPROB_SENTINEL": -1e3,
    }
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=future + nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def test_only_v3_extracts_vocabularies_above_17_bits(runtime_environment):
    module = importlib.import_module(f"{_namespace}.v3_saver")
    helpers = legacy_saver_methods()
    method = helpers["_process_single_microbatch"]
    saver = types.SimpleNamespace(
        tp_size=1,
        tp_rank=0,
        k=2,
        p=None,
        _save_dtype=torch.float32,
        _max_vocab_size=helpers["_max_vocab_size"],
        _real_vocab_size=None,
    )
    saver._topk_logprobs = types.MethodType(helpers["_topk_logprobs"], saver)
    logits = torch.arange((1 << 17) + 1, dtype=torch.float32).reshape(1, 1, -1)
    with pytest.raises(AssertionError, match="maximum supported"):
        method(saver, logits)
    saver._max_vocab_size = module.PairedLogitsSaver._max_vocab_size
    values, indices = method(saver, logits)
    assert indices.tolist() == [[[1 << 17, (1 << 17) - 1]]]
    restored, ids, _ = target_roundtrip(
        values.reshape(1, 2),
        indices.reshape(1, 2),
        codec.tail_logprob(values.reshape(1, 2)),
        vocab_size=logits.shape[-1],
    )
    assert torch.equal(ids, indices.reshape(1, 2))
    assert torch.equal(restored, values.reshape(1, 2))


@pytest.mark.parametrize("local_vocab_size", [4, 1 << 23])
def test_tp_transport_preserves_wide_indices(local_vocab_size, monkeypatch):
    method = legacy_saver_methods()["_compute_global_topk"]
    remote_id = 2 * local_vocab_size - 1

    def gather(tensor, outputs, dst, group):
        assert tensor.dtype == torch.float32
        outputs[0].copy_(tensor)
        outputs[1].copy_(torch.tensor([[[[6.0, -0.5, remote_id]]]], dtype=torch.float32))

    monkeypatch.setattr(torch.distributed, "gather", gather)
    saver = types.SimpleNamespace(tp_rank=0, tp_size=2, _tp_dst_rank_global=0, tp_group=None)
    values, ids = method(
        saver,
        torch.tensor([[[5.0]]]),
        torch.tensor([[[-1.0]]]),
        torch.tensor([[[1]]]),
        1,
        local_vocab_size,
    )
    assert ids.item() == remote_id
    assert values.item() == -0.5
    assert values.dtype == torch.float32


@pytest.mark.parametrize("tp,real", [(1, 5), (2, 5), (2, 4)])
def test_saver_excludes_vocabulary_padding(tp, real, monkeypatch):
    """Padded IDs are never selected and carry no probability mass, under TP too.

    With TP=2 the second shard holds one real entry (``real=5``) or none (``real=4``).
    """
    helpers = legacy_saver_methods()
    full = torch.tensor([[[2.0, 5.0, 1.0, 4.0, 3.0, 9.0, 9.0, 9.0]]])  # IDs 5..7: padding.
    shards = full.chunk(tp, dim=-1)
    current, local_lses, candidates = [0], [], {}

    def saver(rank):
        ns = types.SimpleNamespace(
            tp_size=tp,
            tp_rank=rank,
            tp_group=object(),
            _tp_dst_rank_global=0,
            _max_vocab_size=helpers["_max_vocab_size"],
            _real_vocab_size=real,
            k=3,
            p=None,
            min_k=1,
            _save_dtype=torch.float32,
            _topp_kept_counts=[],
        )
        for name in ("_topk_logprobs", "_compute_global_topk"):
            setattr(ns, name, types.MethodType(helpers[name], ns))
        return ns

    def run(rank):
        current[0] = rank
        return helpers["_process_single_microbatch"](saver(rank), shards[rank])

    def record(tensor, op, group):
        if op == torch.distributed.ReduceOp.MAX:
            local_lses.append(tensor.clone())

    def no_gather(tensor, outputs, dst, group):
        for output in outputs or []:
            output.zero_()

    if tp > 1:
        # First learn each shard's local log-sum-exp, then run the real collectives.
        monkeypatch.setattr(torch.distributed, "all_reduce", record)
        monkeypatch.setattr(torch.distributed, "gather", no_gather)
        for rank in range(tp):
            run(rank)
        lses = torch.stack(local_lses)
        maximum = lses.max(0).values

        def reduce(tensor, op, group):
            maximum_op = op == torch.distributed.ReduceOp.MAX
            tensor.copy_(maximum if maximum_op else (lses - maximum).exp().sum(0))

        def gather(tensor, outputs, dst, group):
            candidates[current[0]] = tensor.clone()
            for rank, output in enumerate(outputs or []):
                output.copy_(candidates[rank])

        monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
        monkeypatch.setattr(torch.distributed, "gather", gather)
        for rank in reversed(range(1, tp)):
            assert run(rank) is None
    values, indices = run(0)
    expected = full[..., :real].log_softmax(-1).topk(3, dim=-1)
    assert indices.tolist() == expected.indices.tolist()
    assert torch.allclose(values, expected.values)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_inherited_tp_top_p_survives_v3_codec(dtype, monkeypatch):
    helpers = legacy_saver_methods()
    full = torch.tensor([[[5.0, 3.0, 1.0, 6.0, 4.0, 2.0]], [[2.0, 4.0, 6.0, 1.0, 3.0, 5.0]]])
    chunks = full.chunk(2, dim=-1)
    lses = torch.stack([torch.logsumexp(c, -1, keepdim=True) for c in chunks])
    maximum = lses.max(0).values
    global_lse = torch.logsumexp(full, -1, keepdim=True)
    calls = []

    def reduce(tensor, op, group):
        calls.append(op)
        tensor.copy_(
            maximum if op == torch.distributed.ReduceOp.MAX else (lses - maximum).exp().sum(0)
        )

    def gather(tensor, outputs, dst, group):
        for rank, chunk in enumerate(chunks):
            values, indices = chunk.topk(3, dim=-1)
            outputs[rank].copy_(
                torch.stack((values, values - global_lse, (indices + rank * 3).float()), -1)
            )

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    monkeypatch.setattr(torch.distributed, "gather", gather)
    saver = types.SimpleNamespace(
        tp_size=2,
        tp_rank=0,
        tp_group=object(),
        _tp_dst_rank_global=7,
        _max_vocab_size=helpers["_max_vocab_size"],
        _real_vocab_size=None,
        k=4,
        p=0.7,
        min_k=2,
        _save_dtype=dtype,
        _topp_kept_counts=[],
    )
    for name in ("_topk_logprobs", "_compute_global_topk", "_apply_topp_truncation"):
        setattr(saver, name, types.MethodType(helpers[name], saver))
    values, indices = helpers["_process_single_microbatch"](saver, chunks[0])
    assert calls == [torch.distributed.ReduceOp.MAX, torch.distributed.ReduceOp.SUM]
    # The tail is the full-precision mass outside the kept nucleus, before downcasting.
    fp32_values, _ = saver._topk_logprobs(chunks[0])
    tail = codec.tail_logprob(fp32_values)
    expected, expected_ids = full.log_softmax(-1).topk(4, dim=-1)
    probs = expected.exp()
    keep = (probs.cumsum(-1) - probs < 0.7) | (torch.arange(4) < 2)
    assert torch.equal(indices, torch.where(keep, expected_ids, -1))
    assert torch.allclose(values, torch.where(keep, expected, -1e3).to(dtype), atol=1e-6)
    kept_mass = (full.softmax(-1).topk(4, dim=-1).values * keep).sum(-1)
    assert torch.allclose(tail, (1 - kept_mass).log(), atol=1e-6)
    restored, restored_ids, restored_tail = target_roundtrip(
        values.reshape(-1, 4), indices.reshape(-1, 4), tail.reshape(-1), vocab_size=6
    )
    assert torch.equal(restored_tail, tail.reshape(-1))
    assert torch.equal(restored, values.reshape(-1, 4))
    assert torch.equal(
        restored_ids[keep.reshape(-1, 4)], expected_ids.reshape(-1, 4)[keep.reshape(-1, 4)]
    )
    assert (restored[~keep.reshape(-1, 4)] == -1e3).all()
    assert values.shape[-1] == 4  # Different nucleus sizes never change collective shapes.


def test_top_p_metric_is_committed_only_for_accepted_attempt(runtime_environment, monkeypatch):
    args, _, _ = runtime_environment
    module = importlib.import_module(f"{_namespace}.v3_saver")
    args.curr_iteration = 12
    events = []
    monkeypatch.setattr(module, "get_args", lambda: args)
    monkeypatch.setattr(
        module,
        "get_tensorboard_writer",
        lambda: types.SimpleNamespace(add_scalar=lambda *a: events.append(a)),
    )
    saver = module.PairedLogitsSaver.__new__(module.PairedLogitsSaver)
    saver.tp_rank = saver.cp_rank = saver.dp_rank = 0
    saver._initialized = True
    saver.metadata_dict = {}
    saver._captured = []
    saver._pending_writes = {}
    saver._topp_kept_counts = [99.0]
    saver.begin_attempt()
    saver._topp_kept_counts = [2.0, 4.0]
    saver._iteration_records = {"start": 0, "end": 4}
    saver.commit_attempt()
    assert events == [("avg-logprobs-kept", 3.0, 12)]
    assert not saver._topp_kept_counts


def test_msc_opt_in_and_worker_enable_are_preserved(runtime_environment, monkeypatch):
    _, _, _ = runtime_environment
    state = {"enabled": False}
    backend = types.SimpleNamespace()

    def enable():
        state["enabled"] = True

    def package():
        if not state["enabled"]:
            raise RuntimeError("pass --enable-msc")
        return backend

    msc = types.ModuleType("megatron.core.msc_utils")
    msc.MultiStorageClientFeature = types.SimpleNamespace(enable=enable, import_package=package)
    monkeypatch.setitem(sys.modules, msc.__name__, msc)
    with pytest.raises(RuntimeError, match="enable-msc"):
        Storage("msc://test/dump")
    calls = []
    backend.glob = lambda pattern: calls.append(pattern) or ["msc://test/dump/" + flush_path(0, 1)]
    module = importlib.import_module(f"{_namespace}.v3_saver")
    monkeypatch.setattr(module, "write_file", lambda *a: (b"", {}))
    monkeypatch.setattr(
        module, "Storage", lambda root: types.SimpleNamespace(write=lambda *a: None)
    )
    task = {"key": "k", "start": 0, "end": 1, "directory": "d", "writer": 0}
    module.PairedLogitsSaver._write_batched_tar(
        "msc://test/dump",
        {0: {"start": 0, "end": 8, "batch": types.SimpleNamespace(num_rows=8)}},
        "{}",
        task,
        {},
        None,
    )
    assert state["enabled"]
    storage = Storage("msc://test/dump")
    for _ in range(2):
        objects = storage_module.flush_objects(storage, storage_module.REPLAY)
        assert storage_module.published_spans(objects, storage_module.REPLAY) == [(0, 1)]
    assert len(calls) == 2  # Refreshes never reuse a stale application-level listing.


def test_v3_rejects_legacy_ignore_errors(runtime_environment):
    args, runtime, _ = runtime_environment
    args.logits_load_dir = "/test/dump"
    args.mtp_num_layers = None
    args.logits_load_ignore_errors = True
    with pytest.raises(ValueError, match="ignore-errors"):
        runtime.validate_options(args)


@pytest.mark.parametrize("packed", [False, True])
def test_cp_saver_reassembles_canonical_token_targets(runtime_environment, monkeypatch, packed):
    args, _, _ = runtime_environment
    module = importlib.import_module(f"{_namespace}.v3_saver")
    monkeypatch.setattr(module, "get_args", lambda: args)
    monkeypatch.setattr(module, "get_num_microbatches", lambda: 1)
    captured = codec.capture_batch(inputs([0, 1], packed=packed))
    maps = [replay.token_map(captured, rank, 2) for rank in range(2)]
    full_ids = captured["tokens"].long().reshape(-1, 1)
    full_values = -(full_ids.float() + 1) / 1000  # Distinct log probabilities per token.
    full_tail = codec.tail_logprob(full_values)
    mapped = [replay.map_targets(full_values, full_ids, full_tail, m) for m in maps]
    parts = [maps, *([part[field] for part in mapped] for field in range(3))]
    calls = []

    def gather(tensor, buffers, dst, group):
        for output, expected in zip(buffers, parts[len(calls)]):
            output.copy_(expected)
        calls.append(tensor)

    monkeypatch.setattr(module.dist, "gather", gather)
    saver = module.PairedLogitsSaver.__new__(module.PairedLogitsSaver)
    saver.cp_rank = saver.dp_rank = 0
    saver.cp_size = 2
    saver.dp_size = 1
    saver.cp_group = object()
    saver._cp_dst_rank_global = 9
    saver.metadata_dict = {
        "contract": {"attention_mode": "isolated_segments" if packed else "causal"}
    }
    saver._real_vocab_size = 1 << 17
    saver._captured = [(captured, maps[0], *mapped[0])]
    saver._serialize_attempt()
    values, indices, tail = batch_targets(saver._iteration_records["batch"])
    tail = arrow._tensor(tail)
    assert len(calls) == 4
    rows = captured["loss_mask"] != 0  # No trailing padding here, so only weights drop rows.
    assert torch.equal(values, full_values[rows])
    assert torch.equal(indices, full_ids[rows])
    assert torch.equal(tail, full_tail[rows])


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_tp_target_broadcast_preserves_shape_dtype_and_virtual_stage(
    runtime_environment, monkeypatch, dtype
):
    _, runtime, _ = runtime_environment
    mpu = sys.modules["megatron.core"].parallel_state
    stage = [False]
    mpu.is_pipeline_last_stage = (
        lambda **kw: stage[0] and kw["vp_stage"] == 2 and not kw["ignore_virtual"]
    )
    group = object()
    mpu.get_tensor_model_parallel_group = lambda: group
    mpu.get_tensor_model_parallel_src_rank = lambda: 7
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    pinned = []

    def pin(tensor):
        pinned.append(tensor)
        return tensor

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    monkeypatch.setattr(runtime.dist, "is_initialized", lambda: True)
    header, tensors = [], []
    receive = [False]

    def broadcast_object(result, src, group):
        assert src == 7
        if receive[0]:
            result[:] = header
        else:
            header[:] = result

    def broadcast(tensor, src, group):
        assert src == 7
        if receive[0]:
            tensor.copy_(tensors.pop(0))
        else:
            tensors.append(tensor.clone())

    monkeypatch.setattr(runtime.dist, "broadcast_object_list", broadcast_object)
    monkeypatch.setattr(runtime.dist, "broadcast", broadcast)
    source = {
        "values": torch.randn(4, 2, 3).to(dtype),
        "indices": torch.arange(24).reshape(4, 2, 3),
        "tail": -torch.rand(4, 2),
        "sample_ids": [2, 3],
    }
    assert runtime.broadcast_targets(source, vp_stage=2) is None
    assert not header and not tensors
    stage[0] = True
    sent = runtime.broadcast_targets(source, vp_stage=2)
    receive[0] = True
    received = runtime.broadcast_targets(None, vp_stage=2)
    assert torch.equal(sent["values"], received["values"])
    assert received["values"].dtype == dtype
    assert torch.equal(sent["indices"], received["indices"])
    assert received["indices"].dtype == torch.int64
    assert torch.equal(sent["tail"], received["tail"])
    assert received["tail"].dtype == torch.float32
    assert received["sample_ids"] == [2, 3]
    assert len(pinned) == 3


def test_hybrid_padded_cp_mapping_uses_core_metadata_and_masks_inserted_padding(monkeypatch):
    path = Path(_package.__path__[0]).parents[1] / "core/context_parallel/layout.py"
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_build_thd_zigzag_metadata"
    )
    namespace = {"torch": torch, "_THDZigzagMetadata": types.SimpleNamespace}
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=future + [node], type_ignores=[]), str(path), "exec"), namespace)
    module = types.ModuleType("megatron.core.context_parallel.layout")
    module._build_thd_zigzag_metadata = namespace[node.name]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    captured = codec.capture_batch(inputs([0, 1], length=8, packed=True))
    captured["cu_seqlens"] = [torch.tensor([0, 3, 8], dtype=torch.int32)] * 2
    full = torch.arange(16).reshape(-1, 1)
    seen = []
    for rank in range(2):
        mapping = replay.token_map(captured, rank, 2, hybrid_padded_zigzag=True, tp_alignment=4)
        values, indices, tail = replay.map_targets(
            full.float(), full, -full.float().squeeze(-1), mapping
        )
        assert (tail[mapping < 0] == 0).all()  # Inserted padding: no tail mass to match.
        assert mapping.numel() % 4 == 0
        assert (values.squeeze(-1)[mapping < 0] == -1e3).all()
        assert torch.equal(indices.squeeze(-1)[mapping >= 0], mapping[mapping >= 0])
        seen.extend(mapping[mapping >= 0].tolist())
    assert sorted(seen) == list(range(16))


def test_top_p_encoded_sentinel_is_excluded_from_kl_and_ghost_mass():
    path = Path(_package.__path__[0]) / "cached_logits_loss.py"
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "topk_kl_div"
    )
    namespace = {
        "torch": torch,
        "dist": torch.distributed,
        "CACHED_LOGITS_LOGPROB_SENTINEL": -1e3,
        "Optional": typing.Optional,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    # With a u16 encoding, -1 decodes as 65535, a real vocabulary ID at the limit.
    values = torch.tensor([[0.7, 0.0]]).log().clamp_min(-1e3)
    values, indices, tail = target_roundtrip(
        values, torch.tensor([[0, -1]]), codec.tail_logprob(values), vocab_size=1 << 16
    )
    assert torch.allclose(tail, torch.tensor([0.3]).log())
    assert indices[0, 1] == 65535
    logits = torch.linspace(-2, 2, 1 << 16).reshape(1, 1, -1).requires_grad_()
    actual = namespace["topk_kl_div"](
        logits.clone(), values.unsqueeze(0), indices.unsqueeze(0), 1, 0, None
    )
    logprobs = logits.log_softmax(-1)
    p = logprobs[..., 0].exp()
    expected = 0.7 * (torch.tensor(0.7).log() - logprobs[..., 0]) + 0.3 * (
        torch.tensor(0.3).log() - (1 - p).log()
    )
    assert torch.allclose(actual, expected, atol=1e-5)
    actual.sum().backward()
    assert torch.isfinite(logits.grad).all()
    # A stored tail replaces the derived ghost bucket.
    stored = namespace["topk_kl_div"](
        logits.detach().clone(),
        values.unsqueeze(0),
        indices.unsqueeze(0),
        1,
        0,
        None,
        teacher_tail_logprobs=tail.unsqueeze(0),
    )
    assert torch.allclose(stored, expected.detach(), atol=1e-5)


def test_v3_async_write_failure_sets_shared_event(runtime_environment, monkeypatch, tmp_path):
    module = importlib.import_module(f"{_namespace}.v3_saver")
    failures = []

    def broken(*args):
        raise OSError("failed publication")

    monkeypatch.setattr(module, "write_file", lambda *a: (b"", {}))
    monkeypatch.setattr(module, "Storage", lambda root: types.SimpleNamespace(write=broken))
    event = types.SimpleNamespace(set=lambda: failures.append(True))
    with pytest.raises(OSError, match="failed publication"):
        module.PairedLogitsSaver._write_batched_tar(
            str(tmp_path),
            {0: {"start": 0, "end": 8, "batch": types.SimpleNamespace(num_rows=8)}},
            "{}",
            {"key": "k", "start": 0, "end": 1, "directory": "d", "writer": 0},
            {},
            event,
        )
    assert failures == [True]


@pytest.mark.parametrize(
    "teacher_dp,teacher_mbs,teacher_gbs,student_dp,student_mbs",
    [(2, 2, 8, 3, 3), (3, 2, 12, 2, 3), (1, 3, 9, 4, 2), (4, 2, 16, 1, 3)],
)
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("shuffle", [False, True])
def test_dp_resharding_with_rampup_shuffle_and_resume(
    tmp_path, teacher_dp, teacher_mbs, teacher_gbs, student_dp, student_mbs, packed, shuffle
):
    storage, metadata = write_cache(
        tmp_path, dp=teacher_dp, mbs=teacher_mbs, gbs=teacher_gbs, iterations=12, packed=packed
    )
    prototype = reader(storage, metadata, shuffle=shuffle, seed=7)
    expected_order = [
        sid
        for span in prototype.groups
        for sid in replay_order(*span, teacher_gbs, teacher_dp, teacher_mbs)
    ]
    prototype.close()
    # A valid old student checkpoint need not align to teacher iterations,
    # saved microbatches, or the new student's batch size.
    consumed = 5
    count = [1]

    def iterator(rank, cursor):
        return replay.ReplayIterator(
            reader(storage, metadata, shuffle=shuffle, seed=7),
            consumed=cursor,
            dp_rank=rank,
            dp_size=student_dp,
            micro_batch_size=student_mbs,
            seq_length=8,
            num_microbatches=lambda: count[0],
            prefetch=True,
        )

    iterators = [iterator(rank, consumed) for rank in range(student_dp)]
    try:
        for num_mb in (1, 2, 3):
            count[0] = num_mb
            seen = []
            # Each student rank reads one contiguous slice of the global batch.
            for rank, stream in enumerate(iterators):
                for mb in range(num_mb):
                    batch = next(stream)
                    start = consumed + (rank * num_mb + mb) * student_mbs
                    expected = expected_order[start : start + student_mbs]
                    assert batch["_kd_sample_ids"] == expected
                    # Packed batches map to the flattened THD layout, others to [S, B].
                    targets = scored(batch["tokens"], batch["loss_mask"])
                    layout = targets.reshape(-1, 1) if packed else targets.T
                    assert torch.equal(layout, batch["_kd_indices"][0].squeeze(-1))
                    assert torch.equal(
                        batch["tokens"], torch.tensor(expected).unsqueeze(1) * 100 + torch.arange(8)
                    )
                    if packed:
                        assert torch.equal(
                            batch["cu_seqlens"],
                            torch.tensor([0, 4, 8], dtype=torch.int32).expand(student_mbs, -1),
                        )
                    seen.extend(expected)
            end = consumed + num_mb * student_dp * student_mbs
            assert seen == expected_order[consumed:end]
            assert all(stream.consumed == end for stream in iterators)
            consumed = end
        count[0] = 2
        for rank, stream in enumerate(iterators):
            resumed = iterator(rank, consumed)
            try:
                assert next(resumed)["_kd_sample_ids"] == next(stream)["_kd_sample_ids"]
            finally:
                resumed.close()
    finally:
        for stream in iterators:
            stream.close()


FIXTURES = Path(__file__).resolve().parent / "fixtures"


FIXTURE_VARIANTS = {
    # name: (write_cache kwargs)
    "u16_causal": dict(vocab_size=4096),
    "u16u8_packed_stripped": dict(
        packed=True, contract={"padding_divisor": 2}, source=tail_masked, gbs=4, mbs=1
    ),
}


def build_fixture(root, name):
    return write_cache(root, iterations=2, bundle=2, **FIXTURE_VARIANTS[name])


@pytest.mark.parametrize("name", sorted(FIXTURE_VARIANTS))
def test_golden_fixtures_decode(tmp_path, name):
    """Committed V3 dumps that other producers/consumers (e.g. ModelOpt) must also decode.

    Regenerate with ``OFFLINE_KD_V3_REGEN_FIXTURES=1``; review the diff before committing.
    """
    import os
    import shutil

    golden = FIXTURES / name
    if os.environ.get("OFFLINE_KD_V3_REGEN_FIXTURES"):
        shutil.rmtree(golden, ignore_errors=True)
        build_fixture(golden, name)
    expected_storage, expected_meta = build_fixture(tmp_path, name)
    storage = Storage(str(golden))
    first = storage_module.published_spans(
        storage_module.flush_objects(storage, storage_module.REPLAY), storage_module.REPLAY
    )[0]
    meta = _read_meta(storage, first)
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
            *codec.TOKEN_FIELDS,
            "segments",
            "teacher_values",
            "teacher_indices",
            "teacher_tail",
        ):
            assert torch.equal(a[key], b[key]), (name, key)
    path = f"{storage_module.flush_dir(storage_module.REPLAY, *first)}/" + (
        storage_module.read_group(storage, first)["parts"][0]["path"]
    )
    schema = pa.ipc.open_file(storage.path(path)).schema
    assert schema.field("tail").type == pa.large_list(pa.float32())
    for sample in got:
        mass = sample["teacher_values"].exp().sum(-1) + sample["teacher_tail"].exp()
        assert torch.allclose(mass, torch.ones_like(mass))
