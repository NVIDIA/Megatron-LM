# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for offline KD v3 replay, resharding, collation, CP mapping, and loss."""

import json
import shutil
import time
import types

import pytest
import torch
import torch.distributed as dist

import megatron.core.parallel_state as mpu
from megatron.core.context_parallel import get_batches_on_this_cp_rank
from megatron.core.context_parallel.layout import build_packed_cp_source_indices
from megatron.core.context_parallel.utils import _get_batch_on_this_cp_rank_contiguous
from megatron.core.utils import (
    _get_batch_on_this_cp_rank_per_sequence_balancing,
    flatten_batch_for_packed_sequences,
)
from megatron.training.distillation import loss as cached_logits_loss
from megatron.training.distillation import loss as v3_loss
from megatron.training.distillation import reader as replay
from megatron.training.distillation import runtime as v3_runtime
from megatron.training.distillation import saver as v3_saver
from megatron.training.distillation import storage as v3_storage
from megatron.training.distillation.format import arrow
from megatron.training.distillation.format import contract as format_contract
from tests.unit_tests.training.distillation.v3_test_helpers import (
    TEST_VOCAB,
    CountingStorage,
    Storage,
    build_loader_iterator,
    flush_path,
    groups,
    ids_of,
    inputs,
    part_path,
    read_meta,
    read_part_index,
    reader,
    replay_cache,
    replay_order,
    runtime_environment_context,
    scored,
    settings,
    tail_masked,
    target_roundtrip,
    write_cache,
)


@pytest.fixture
def runtime_environment(monkeypatch):
    with runtime_environment_context(monkeypatch) as args:
        yield args


@pytest.fixture(scope="module")
def shared_replay_cache(tmp_path_factory):
    """Create a 4-iteration replay cache once for read-only/resume replay tests."""
    root = tmp_path_factory.mktemp("shared_replay")
    contract = {
        "tokenizer": {"sha256": format_contract.tokenizer_fingerprint(TEST_VOCAB, len(TEST_VOCAB))}
    }
    storage, metadata = write_cache(root, iterations=4, contract=contract)
    return root, storage, metadata


def _student_batches(live, rank, *, dp, mbs, gbs, iterations):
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


def _eod_sample():
    """One stored EOD-reset sample of three documents: [5], [6, 7], [8]."""
    return {
        "tokens": torch.tensor([5, 6, 7, 8]),
        "labels": torch.tensor([2, 7, 2, 9]),
        "position_ids": torch.tensor([0, 2, 3, 5]),
        "loss_mask": torch.ones(4, dtype=torch.bool),
        "segments": torch.tensor([1, 2, 1]),
        "sample_id": 0,
    }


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


@pytest.mark.parametrize("targets", [True, False])
def test_each_block_is_one_ranged_read(tmp_path, targets):
    write_cache(tmp_path)
    storage = CountingStorage(tmp_path)
    metadata = read_meta(storage, (0, 2))
    live = reader(storage, metadata, targets=targets)
    samples = live.samples(list(range(32)), 32)
    live.close()
    assert ids_of(samples) == replay_order(0, 32)
    assert ("teacher_values" in samples[0]) == targets
    expected = []
    for start, end in ((0, 2), (2, 4)):
        for rank in range(2):
            part = read_part_index(storage, rank, start, end)
            expected += [
                (part_path(rank, start, end), *arrow.block_range(entry, inputs_only=not targets))
                for entry in part["blocks"]
            ]
    assert sorted(storage.reads) == sorted(expected)


def test_student_ranks_read_only_their_own_teacher_writers(tmp_path):
    # Teacher DP 4 and student DP 2 with the same global batch: rank r reads writers 2r, 2r+1.
    gbs, iterations = 16, 4
    write_cache(tmp_path, dp=4, mbs=2, gbs=gbs, iterations=iterations)
    batches = []
    for rank in range(2):
        storage = CountingStorage(tmp_path)
        live = reader(storage, settings(gbs=gbs))
        batches.append(_student_batches(live, rank, dp=2, mbs=2, gbs=gbs, iterations=iterations))
        writers = {2 * rank, 2 * rank + 1}
        assert set(live.lanes) == writers
        read = {name.rsplit("/", 1)[1] for name, _, _ in storage.reads}
        assert read == {v3_storage.part_name(writer) for writer in writers}
        for iteration, ids in enumerate(batches[rank]):
            order = replay_order(iteration * gbs, (iteration + 1) * gbs, gbs, 4, 2)
            assert ids == order[rank * 8 : (rank + 1) * 8]
    # Each global batch holds exactly the teacher's samples of that iteration.
    for iteration, (first, second) in enumerate(zip(*batches)):
        assert sorted(first + second) == list(range(iteration * gbs, (iteration + 1) * gbs))


def test_writer_lanes_prefetch_across_flush_boundaries(tmp_path):
    write_cache(tmp_path, iterations=4)  # Flushes of iterations 0-2 and 2-4.
    storage = CountingStorage(tmp_path)
    live = reader(storage, settings())
    try:
        assert ids_of(live.samples(list(range(16)), 16)) == replay_order(0, 16)
        lanes = dict(live.lanes)
        assert set(lanes) == {0, 1}
        # Without any request for the second flush, each lane streams into it.
        later = v3_storage.flush_dir(v3_storage.REPLAY, 2, 4)
        expected = {f"{later}/{v3_storage.part_name(writer)}" for writer in lanes}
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
        len(v3_storage.read_group(storage, span)["parts"]) for span in ((0, 2), (2, 4), (4, 6))
    ] == [2, 4, 2]
    live = reader(storage, metadata)
    try:
        assert ids_of(live.samples(list(range(48)), 48)) == (
            replay_order(0, 16) + replay_order(16, 32, gbs, 4, 1) + replay_order(32, 48)
        )
    finally:
        live.close()
    batches = [
        _student_batches(reader(storage, metadata), rank, dp=2, mbs=2, gbs=gbs, iterations=6)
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
        v3_storage.read_group(storage, (0, 2))


def test_replay_writers_must_split_every_teacher_iteration_evenly(tmp_path):
    storage, _ = write_cache(tmp_path, dp=2, mbs=2, gbs=8, iterations=2)
    path = tmp_path / flush_path(0, 2)
    group = json.loads(path.read_text())
    group["writer_mbs"] = 3  # 2 writers x 3 do not divide an 8-sample iteration.
    path.write_text(json.dumps(group))
    with pytest.raises(ValueError, match="wrong number of samples"):
        v3_storage.read_group(storage, (0, 2))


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
    captured = v3_saver.capture_batch(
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
    captured = v3_saver.capture_batch(inputs([0, 1], length=16, packed=packed))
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


def test_packed_cp_inserts_alignment_padding():
    captured = v3_saver.capture_batch(inputs([0], length=8, packed=True))
    captured["cu_seqlens"] = [torch.tensor([0, 2, 8], dtype=torch.int32)]
    mappings = torch.cat([replay.token_map(captured, rank, 2).flatten() for rank in range(2)])
    assert mappings.numel() == 12
    assert (mappings < 0).sum().item() == 4
    assert sorted(mappings[mappings >= 0].tolist()) == list(range(8))


@pytest.mark.parametrize(
    "packed,layout",
    [(False, "zigzag"), (True, "zigzag"), (False, "contiguous"), (True, "contiguous")],
)
def test_token_maps_match_megatron_cpu_partitioning(packed, layout, monkeypatch):
    """Compare against the actual entrypoint flattening and CP helpers."""
    source = inputs([0, 1, 2], length=16, packed=packed)
    source["tokens"] = torch.arange(48).reshape(3, 16)
    if packed:
        source["max_seqlen"] = torch.tensor([8, 8, 8], dtype=torch.int32)
    captured = v3_saver.capture_batch(source)
    full = flatten_batch_for_packed_sequences(dict(source))
    helper = (
        _get_batch_on_this_cp_rank_per_sequence_balancing
        if layout == "zigzag"
        else _get_batch_on_this_cp_rank_contiguous
    )
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
    for rank in range(4):
        monkeypatch.setattr(dist, "get_rank", lambda group=None: rank)
        group = types.SimpleNamespace(size=lambda: 4, rank=lambda: rank)
        if packed:
            producer = get_batches_on_this_cp_rank(
                dict(full),
                boundary_layout=layout,
                dynamic_cp=False,
                cp_group=group,
                tokens_per_sample=16,
            )
            actual = producer.get_batch()["tokens"].T.contiguous()
        else:
            actual = helper(dict(full), group)["tokens"].T.contiguous()
        mapping = replay.token_map(captured, rank, 4, layout=layout)
        assert torch.equal(mapping, actual)
        if packed:
            torch.testing.assert_close(
                mapping.flatten(), producer.source_token_indices[layout][rank]
            )


def test_packed_cp_mapping_uses_core_metadata_and_masks_inserted_padding():
    captured = v3_saver.capture_batch(inputs([0, 1], length=8, packed=True))
    captured["cu_seqlens"] = [torch.tensor([0, 3, 8], dtype=torch.int32)] * 2
    boundaries = torch.tensor([0, 3, 8, 11, 16], dtype=torch.int32)
    producer_indices = build_packed_cp_source_indices(boundaries, boundaries, cp_size=2, tp_size=4)
    full = torch.arange(16).reshape(-1, 1)
    seen = []
    for rank in range(2):
        mapping = replay.token_map(captured, rank, 2, tp_alignment=4)
        assert torch.equal(mapping.squeeze(-1), producer_indices[rank].to(torch.int64))
        values, indices, tail = replay.map_targets(
            full.float(), full, -full.float().squeeze(-1), mapping
        )
        assert (tail[mapping < 0] == 0).all()  # Inserted padding: no tail mass to match.
        assert mapping.numel() % 4 == 0
        assert (values.squeeze(-1)[mapping < 0] == -1e3).all()
        assert torch.equal(indices.squeeze(-1)[mapping >= 0], mapping[mapping >= 0])
        seen.extend(mapping[mapping >= 0].tolist())
    assert sorted(seen) == list(range(16))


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
        result = replay.collate_samples(samples, seq_length, packed=True, divisor=divisor)
        if (divisor, seq_length) == (1, 8):
            assert result["cu_seqlens"].tolist() == [[0, 4, 8], [0, 4, 8]]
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


def test_student_dense_mask_follows_stored_segments(runtime_environment):
    args = runtime_environment
    args.create_attention_mask_in_dataloader = True
    batch = replay.collate_samples([_eod_sample()], 6)
    assert batch["_kd_segment_ids"].tolist() == [[0, 1, 1, 2, 3, 3]]  # Padding: its own.
    result, _ = v3_runtime.prepare_replay_batch(batch)
    assert "_kd_segment_ids" not in result
    allowed = ~result["attention_mask"]
    assert allowed.shape == (1, 1, 6, 6)
    assert allowed[0, 0, 2].tolist() == [False, True, True, False, False, False]
    assert allowed[0, 0, 3].tolist() == [False, False, False, True, False, False]
    # A shorter student keeps a prefix of the documents.
    assert replay.collate_samples([_eod_sample()], 2)["_kd_segment_ids"].tolist() == [[0, 1]]


def test_loader_enables_shuffling_with_seed_zero(tmp_path, runtime_environment):
    args = runtime_environment
    args.logits_load_shuffle_shards = 0
    args.train_iters = 8  # Exactly the 64 cached samples: one pass.
    storage, metadata = replay_cache(tmp_path, args, iterations=8)
    v3_runtime.initialize_replay(args)
    iterator = build_loader_iterator(args, 0)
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
    args = runtime_environment
    storage, metadata = replay_cache(tmp_path, args)
    before = set(storage.list("*"))
    v3_runtime.initialize_replay(args)
    assert args.logits_load_replay_end == 32
    expected_reader = reader(storage, metadata, shuffle=True, seed=7)
    expected = ids_of(expected_reader.samples([8, 9], 10))
    expected_reader.close()
    assert set(storage.list("*")) == before  # Students need only read access.
    # The teacher keeps publishing; a resume must still shuffle the original extent.
    replay_cache(tmp_path, args, iterations=8)
    args.consumed_train_samples = 8
    v3_runtime._PLAN = None
    v3_runtime.initialize_replay(args)
    assert v3_runtime._PLAN["groups"] == [(0, 16), (16, 32)]
    iterator = build_loader_iterator(args, args.consumed_train_samples)
    try:
        assert next(iterator)["_kd_sample_ids"] == expected
    finally:
        iterator.close()


def test_sequential_replay_and_resume_validation(
    tmp_path, runtime_environment, shared_replay_cache
):
    """Sequential replay never repeats, validates cursors/extents, and sees newly published groups."""
    root, _, _ = shared_replay_cache
    args = runtime_environment
    args.logits_load_directory = str(root)

    # Shuffled resume requires the planned extent.
    args.logits_load_replay_end = 48
    with pytest.raises(RuntimeError, match="planned over samples up to 48"):
        v3_runtime.initialize_replay(args)
    args.logits_load_replay_end = None

    # Sequential replay never repeats even when budget exceeds published samples.
    args.logits_load_shuffle_shards = None
    v3_runtime.initialize_replay(args)  # Budget 1024 > 32 published samples.
    assert v3_runtime._PLAN["passes"] == 1 and v3_runtime._PLAN["available"] == 32

    # Cursor past published cache is rejected.
    v3_runtime._PLAN = None
    args.consumed_train_samples = 40
    with pytest.raises(RuntimeError, match="cursor 40 exceeds"):
        v3_runtime.initialize_replay(args)

    # Sequential resume sees newly published groups without fixing an end extent.
    growing = tmp_path / "growing"
    shutil.copytree(root, growing)
    args.logits_load_directory = str(growing)
    args.consumed_train_samples = 0
    v3_runtime._PLAN = None
    v3_runtime.initialize_replay(args)
    args.consumed_train_samples = 16
    replay_cache(growing, args, iterations=6)
    v3_runtime._PLAN = None
    v3_runtime.initialize_replay(args)
    assert v3_runtime._PLAN["available"] == 48
    assert args.logits_load_replay_end is None


def test_shuffled_replay_repeats_whole_passes(tmp_path, runtime_environment, monkeypatch):
    args = runtime_environment
    args.train_iters = 10  # 80 samples from a 32-sample cache: three passes.
    storage, metadata = replay_cache(tmp_path, args)
    v3_runtime.initialize_replay(args)
    assert v3_runtime._PLAN["passes"] == 3 and v3_runtime._PLAN["available"] == 96
    single = reader(storage, metadata, shuffle=True, seed=7)
    full = reader(storage, metadata, shuffle=True, seed=7, passes=3)
    args.consumed_train_samples = 32  # The second pass starts here.
    iterator = build_loader_iterator(args, args.consumed_train_samples)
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
    monkeypatch.setattr(v3_runtime, "discover_groups", lambda *a: pytest.fail("listed"))
    args.consumed_train_samples = 88
    v3_runtime.ensure_replay_frontier(args)
    args.consumed_train_samples = 96
    with pytest.raises(RuntimeError, match="exhausted at 96 samples; requested 104"):
        v3_runtime.ensure_replay_frontier(args)


def test_repeat_budget_growth_only_appends_passes(tmp_path, runtime_environment):
    args = runtime_environment
    storage, metadata = replay_cache(tmp_path, args, iterations=8)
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
    v3_runtime.initialize_replay(args)
    assert v3_runtime._PLAN["passes"] == 2


def test_student_rejects_incompatible_cache(runtime_environment, shared_replay_cache):
    root, _, _ = shared_replay_cache
    args = runtime_environment
    args.logits_load_directory = str(root)
    args.padded_vocab_size = 2  # Smaller than the tokenizer: real tokens would be lost.
    with pytest.raises(RuntimeError, match="smaller than the tokenizer"):
        v3_runtime.initialize_replay(args)


@pytest.mark.parametrize("shuffle", [False, True])
def test_resume_can_switch_to_identically_dumped_replacement(
    tmp_path, runtime_environment, shuffle
):
    args = runtime_environment
    args.logits_load_shuffle_shards = 7 if shuffle else None
    original, metadata = replay_cache(tmp_path / "original", args)
    v3_runtime.initialize_replay(args)
    original_reader = reader(original, metadata, shuffle=shuffle, seed=7)
    expected = ids_of(original_reader.samples([8, 9], 10))
    original_reader.close()
    args.consumed_train_samples = 8
    replay_cache(tmp_path / "replacement", args)
    v3_runtime._PLAN = None
    v3_runtime.initialize_replay(args)
    iterator = build_loader_iterator(args, args.consumed_train_samples)
    try:
        batch = next(iterator)
        assert batch["_kd_sample_ids"] == expected
        assert torch.equal(
            scored(batch["tokens"], batch["loss_mask"]).T, batch["_kd_indices"].squeeze(-1)
        )
    finally:
        iterator.close()


def test_frontier_is_collective_and_errors_together(tmp_path, runtime_environment, monkeypatch):
    args = runtime_environment
    args.logits_load_shuffle_shards = None
    storage, metadata = replay_cache(tmp_path, args, iterations=2)
    v3_runtime.initialize_replay(args)
    live = reader(storage, metadata)
    v3_runtime._PLAN["readers"].append(live)
    listings = []
    original = v3_runtime.discover_groups
    monkeypatch.setattr(
        v3_runtime, "discover_groups", lambda *a: listings.append(a) or original(*a)
    )
    args.consumed_train_samples = 8
    v3_runtime.ensure_replay_frontier(args)  # 8 + 8 <= 16: no listing.
    assert not listings
    replay_cache(tmp_path, args, iterations=4)
    args.consumed_train_samples = 16
    v3_runtime.ensure_replay_frontier(args)
    assert len(listings) == 1
    assert v3_runtime._PLAN["available"] == 32 and live.total_samples == 32
    # A hole: the next range's owner has not published yet; every rank raises the same error.
    write_cache(tmp_path, start=6, iterations=8, metadata=metadata)
    args.consumed_train_samples = 32
    payload = []

    def broadcast(result, src):
        if payload:
            result[:] = payload
        else:
            payload[:] = result

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)
    with pytest.raises(RuntimeError, match="exhausted at 32 samples; requested 40.*parallel dump"):
        v3_runtime.ensure_replay_frontier(args)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)  # A peer receives the same plan.
    with pytest.raises(RuntimeError, match="exhausted at 32 samples; requested 40"):
        v3_runtime.ensure_replay_frontier(args)
    assert len(listings) == 2


def test_frontier_rejects_changed_published_prefix(tmp_path, runtime_environment):
    args = runtime_environment
    args.logits_load_shuffle_shards = None
    replay_cache(tmp_path, args, iterations=2)
    v3_runtime.initialize_replay(args)
    (tmp_path / flush_path(0, 2)).unlink()
    args.consumed_train_samples = 16
    with pytest.raises(RuntimeError, match="Previously published"):
        v3_runtime.ensure_replay_frontier(args)


def test_first_train_step_establishes_the_replay_plan(runtime_environment, shared_replay_cache):
    root, _, _ = shared_replay_cache
    args = runtime_environment
    args.logits_load_shuffle_shards = None
    args.logits_load_directory = str(root)
    loader = v3_runtime.build_replay_loader(args, consumed=0)  # Before any plan exists.
    assert v3_runtime._PLAN is None
    assert not v3_runtime.before_train_step(args)
    assert v3_runtime._PLAN["available"] == 32
    iterator = iter(loader.dataset)
    try:
        assert next(iterator)["_kd_sample_ids"] == [0, 1]
    finally:
        iterator.close()


def test_targets_are_handed_from_get_batch_to_forward_step(runtime_environment, monkeypatch):
    v3_runtime._PLAN = {"metadata": {"tokenizer": {"eod": 2}}, "readers": []}
    monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda **kw: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    logits = iter(["logits-0", "logits-1"])
    monkeypatch.setattr(
        cached_logits_loss,
        "get_student_logits_capture",
        lambda: types.SimpleNamespace(pop=lambda: next(logits)),
    )
    cached_batch = {
        "tokens": torch.zeros(1, 8, dtype=torch.long),
        "_kd_values": torch.ones(8, 1, 1),
        "_kd_indices": torch.zeros(8, 1, 1, dtype=torch.long),
        "_kd_tail": torch.zeros(8, 1),
        "_kd_sample_ids": [3],
    }
    for attempt in range(2):  # A rerun re-reads the same cached batch.
        model_batch = v3_runtime.on_tp0_batch(cached_batch)
        assert set(model_batch) == {"tokens"}
        v3_runtime.stage_targets()
        bound = v3_runtime.take_targets()
        assert bound["sample_ids"] == [3] and bound["logits"] == f"logits-{attempt}"
        assert torch.equal(bound["values"], cached_batch["_kd_values"])
        assert v3_runtime.take_targets() is None  # Consumed by exactly one forward.
    v3_runtime.on_tp0_batch({"tokens": torch.zeros(1, 8, dtype=torch.long)})  # Validation data.
    v3_runtime.stage_targets()
    assert v3_runtime.take_targets() is None


def test_context_parallel_replay_scatters_shards_and_errors(runtime_environment, monkeypatch):
    monkeypatch.setattr(mpu, "get_context_parallel_group", lambda: "cp")
    monkeypatch.setattr(dist, "get_global_rank", lambda group, rank: 11)
    sent = []

    def scatter(output, payload, src, group):
        assert (src, group) == (11, "cp")
        if payload is not None:
            sent[:] = payload
        output[0] = sent[rank[0]]

    monkeypatch.setattr(dist, "scatter_object_list", scatter)
    batch = {"tokens": torch.zeros(1), "_kd_values": ["v0", "v1"], "_kd_indices": ["i0", "i1"]}
    rank = [0]
    sender = v3_runtime._ContextParallelReplay(lambda: iter([batch]), 0, 2)
    assert next(sender)["_kd_values"] == "v0"
    rank[0] = 1
    receiver = v3_runtime._ContextParallelReplay(None, 1, 2)
    assert next(receiver)["_kd_indices"] == "i1"

    def broken():
        raise ValueError("corrupt file")
        yield

    rank[0] = 0
    with pytest.raises(RuntimeError, match="corrupt file"):
        next(v3_runtime._ContextParallelReplay(broken, 0, 2))
    rank[0] = 1
    with pytest.raises(RuntimeError, match="corrupt file"):
        next(receiver)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_paired_loss_uses_explicit_targets_and_keeps_gradients(
    runtime_environment, monkeypatch, dtype
):
    logits = torch.randn(8, 2, 3, dtype=dtype, requires_grad=True)
    monkeypatch.setattr(
        cached_logits_loss,
        "get_student_logits_capture",
        lambda: types.SimpleNamespace(pop=lambda: logits),
    )
    teacher = torch.randn(8, 2, 3).log_softmax(-1)
    sidecar = v3_runtime.bind_student_logits(
        {
            "values": teacher,
            "indices": torch.arange(3).expand(8, 2, -1),
            "tail": format_contract.tail_logprob(teacher),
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
    total, count, report = v3_loss.paired_loss(
        mask, lm_losses, types.SimpleNamespace(training=True), sidecar, alpha=0.9
    )
    expected = (teacher.exp() * (teacher - logits.float().log_softmax(-1))).sum(-1).T
    assert torch.allclose(
        total, 0.9 * (expected * mask).sum() + 0.1 * (lm_losses.float() * mask).sum(), atol=1e-5
    )
    total.backward()
    assert torch.isfinite(logits.grad).all()
    assert count == 15
    assert list(report) == ["lm loss", "logits distillation loss", "total loss"]
    lm_only = v3_loss.paired_loss(
        mask, lm_losses, types.SimpleNamespace(training=False), None, alpha=0.9
    )
    assert list(lm_only[2]) == ["lm loss"]


@pytest.mark.parametrize("alpha", [0.0, 0.5])
@pytest.mark.parametrize("missing_rows", [[1], [0, 1]])
def test_missing_kd_targets_keep_ce_loss_and_gradients(runtime_environment, alpha, missing_rows):
    teacher = torch.tensor([[2.0, 0.0, -1.0], [0.0, 2.0, -1.0], [1.0, 1.0, 0.0]]).log_softmax(-1)
    values = teacher.clone()
    values[missing_rows] = format_contract.LOGPROB_SENTINEL
    sample = {
        "tokens": torch.tensor([0, 1, 2], dtype=torch.int32),
        "labels": torch.tensor([1, 2, 0], dtype=torch.int32),
        "position_ids": torch.arange(3, dtype=torch.int32),
        "loss_mask": torch.tensor([1, 1, 0], dtype=torch.bool),
        "segments": torch.tensor([3]),
        "sample_id": 0,
        "teacher_values": values,
        "teacher_indices": torch.arange(3).expand(3, -1),
        "teacher_tail": format_contract.tail_logprob(values),
    }
    batch = replay.collate_samples([sample], 4)
    logits = torch.tensor(
        [[[0.0, 1.0, -1.0]], [[1.0, 0.0, -1.0]], [[-1.0, 0.0, 1.0]], [[0.0, 0.0, 0.0]]],
        requires_grad=True,
    )
    ce = torch.nn.functional.cross_entropy(
        logits[:, 0], batch["labels"][0], reduction="none"
    ).unsqueeze(0)
    total, count, report = v3_loss.paired_loss(
        batch["loss_mask"],
        ce,
        types.SimpleNamespace(training=True),
        {
            "logits": logits,
            "values": batch["_kd_values"][0],
            "indices": batch["_kd_indices"][0],
            "tail": batch["_kd_tail"][0],
        },
        alpha=alpha,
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


def test_top_p_encoded_sentinel_is_excluded_from_kl_and_ghost_mass():
    # With a u16 encoding, -1 decodes as 65535, a real vocabulary ID at the limit.
    values = torch.tensor([[0.7, 0.0]]).log().clamp_min(-1e3)
    values, indices, tail = target_roundtrip(
        values, torch.tensor([[0, -1]]), format_contract.tail_logprob(values), vocab_size=1 << 16
    )
    assert torch.allclose(tail, torch.tensor([0.3]).log())
    assert indices[0, 1] == 65535
    logits = torch.linspace(-2, 2, 1 << 16).reshape(1, 1, -1).requires_grad_()
    actual = cached_logits_loss.topk_kl_div(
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
    stored = cached_logits_loss.topk_kl_div(
        logits.detach().clone(),
        values.unsqueeze(0),
        indices.unsqueeze(0),
        1,
        0,
        None,
        teacher_tail_logprobs=tail.unsqueeze(0),
    )
    assert torch.allclose(stored, expected.detach(), atol=1e-5)


@pytest.mark.parametrize(
    "teacher_dp,teacher_mbs,teacher_gbs,student_dp,student_mbs,packed,shuffle",
    [
        (2, 2, 8, 3, 3, False, False),
        (3, 2, 12, 2, 3, False, True),
        (1, 3, 9, 4, 2, True, False),
        (4, 2, 16, 1, 3, True, True),
    ],
)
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
