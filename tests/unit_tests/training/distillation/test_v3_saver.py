# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for offline KD v3 paired logits saving, top-K/top-P extraction, CP, and MSC."""

import collections
import json
import types

import numpy as np
import pytest
import torch
import torch.distributed as dist

from megatron.core import msc_utils
from megatron.core.context_parallel import get_batches_on_this_cp_rank
from megatron.training.distillation import reader as replay
from megatron.training.distillation import saver as v3_saver
from megatron.training.distillation import storage as v3_storage
from megatron.training.distillation.format import arrow
from megatron.training.distillation.format import contract as format_contract
from megatron.training.distillation.legacy import logits_saver
from tests.unit_tests.training.distillation.v3_test_helpers import (
    Storage,
    batch_targets,
    finalizing_saver,
    flush_path,
    ids_of,
    inputs,
    make_record,
    part_path,
    read_meta,
    reader,
    replay_order,
    runtime_environment_context,
    settings,
    shared_flush,
    target_roundtrip,
)


@pytest.fixture
def runtime_environment(monkeypatch):
    with runtime_environment_context(monkeypatch) as args:
        yield args


def _bare_saver(
    cls,
    *,
    tp_size: int = 1,
    tp_rank: int = 0,
    tp_group=None,
    tp_dst: int = 0,
    k: int = 2,
    p: float | None = None,
    min_k: int = 1,
    save_dtype: torch.dtype = torch.float32,
    real_vocab_size: int | None = None,
):
    """Build a minimal saver instance without registering hooks or starting mp.Manager."""
    saver = cls.__new__(cls)
    saver.tp_size = tp_size
    saver.tp_rank = tp_rank
    saver.tp_group = tp_group
    saver._tp_dst_rank_global = tp_dst
    saver.k = k
    saver.p = p
    saver.min_k = min_k
    saver._save_dtype = save_dtype
    saver._real_vocab_size = real_vocab_size
    saver._topp_kept_counts = []
    return saver


def test_flush_finalizer_confirms_every_writer_upload(runtime_environment):
    saver = finalizing_saver(v3_saver.PairedLogitsSaver)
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


@pytest.mark.parametrize("mtp_outputs", [0, 2])
def test_teacher_attempt_commit_discards_rerun_data(runtime_environment, monkeypatch, mtp_outputs):
    args = runtime_environment
    monkeypatch.setattr(v3_saver, "get_num_microbatches", lambda: 2)
    args.global_batch_size = 4
    saver = v3_saver.PairedLogitsSaver.__new__(v3_saver.PairedLogitsSaver)
    saver.tp_rank = saver.cp_rank = saver.dp_rank = 0
    saver.cp_size = saver.dp_size = 1
    saver._initialized = True
    saver.metadata_dict = {"contract": {"attention_mode": "causal"}}
    saver._real_vocab_size = 1 << 17
    saver._captured = []
    saver._pending_writes = collections.OrderedDict()
    saver._mtp_outputs = mtp_outputs
    saver._process_single_microbatch = lambda logits: (
        logits.half(),
        logits.long(),
        torch.zeros(logits.shape[:2]),
    )

    def forward(ids):
        source = inputs(ids)
        saver.capture(source)
        for _ in range(mtp_outputs):  # MTP heads project before the main head.
            saver._forward_hook(types.SimpleNamespace(training=True), (), None)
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
    batch = saver._iteration_records["batch"]
    saver.commit_attempt()
    record = saver._pending_writes[(0, 4)]
    assert "batch" not in record  # The accepted batch lives in shared memory now.
    assert "sample_ids" not in record and "sample_id" not in batch.schema.names
    saver.close()
    restored, _ = arrow.decode_block(batch.select(list(arrow.INPUT_COLUMNS)))
    assert restored["tokens"][0] == 400
    # Identity targets are not log probabilities, so inspect the columns directly.
    values, indices, tail = batch_targets(batch)
    weights = restored["loss_mask"]
    assert torch.equal(restored["tokens"].long()[weights != 0], indices.squeeze(-1))
    assert torch.equal(values.long(), indices)
    assert tail.dtype == np.float32 and tail.shape == values.shape[:1]


def test_saver_writes_files_readable_by_replay(tmp_path, runtime_environment):
    metadata = settings()
    writes = {}
    for iteration in (0, 1):
        start, end = iteration * 8, (iteration + 1) * 8
        for rank in (0, 1):
            ids = [start + (mb * 2 + rank) * 2 + j for mb in range(2) for j in range(2)]
            record = make_record(v3_saver.capture_batch(inputs(ids)), metadata["contract"])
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
            "directory": v3_storage.flush_dir(v3_storage.REPLAY, 0, 2),
            "writer": rank,
            "writers": 2,
            "writer_mbs": 2,
        }
        with shared_flush([record["batch"] for record in writes[rank].values()]) as shared:
            v3_saver.PairedLogitsSaver._write_batched_tar(
                str(tmp_path), shared, json.dumps(metadata), task, results, None
            )
    assert [(report["start"], report["end"]) for report in results.values()] == [(0, 2), (0, 2)]
    assert [report["part"]["path"] for report in results.values()] == [
        v3_storage.part_name(rank) for rank in (0, 1)
    ]
    saver = finalizing_saver(v3_saver.PairedLogitsSaver, dp_size=2)
    saver.save_dir, saver.metadata_dict = str(tmp_path), metadata
    saver._publish_flush(0, 2, list(results.values()))
    storage = Storage(str(tmp_path))
    assert v3_storage.flush_objects(storage, v3_storage.REPLAY) == [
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
        (v3_storage.part_name(rank), 0) for rank in (0, 1)
    ]
    assert read_meta(storage, (0, 2)) == metadata
    live = reader(storage, metadata)
    assert ids_of(live.samples(list(range(16)), 16)) == replay_order(0, 16)
    live.close()


def test_shared_memory_is_split_among_this_nodes_writers(monkeypatch):
    import megatron.core.parallel_state as mpu

    # (host, writer) for each last-stage rank: TP=2 and two hosts, so two writers per host.
    ranks = [("a", True), ("a", False), ("a", True), ("a", False), ("b", True), ("b", False)]
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: len(ranks))
    monkeypatch.setattr(
        dist, "all_gather_object", lambda out, obj, group=None: out.__setitem__(slice(None), ranks)
    )
    monkeypatch.setattr(mpu, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(mpu, "get_tensor_and_data_parallel_group", lambda **kw: None)
    monkeypatch.setattr(v3_saver.socket, "gethostname", lambda: "a")
    saver = v3_saver.PairedLogitsSaver.__new__(v3_saver.PairedLogitsSaver)
    saver.tp_rank = saver.cp_rank = 0
    assert saver._local_writer_count() == 2


def test_only_v3_extracts_vocabularies_above_17_bits():
    logits = torch.arange((1 << 17) + 1, dtype=torch.float32).reshape(1, 1, -1)
    legacy = _bare_saver(logits_saver.LogitsSaverHooks, k=2)
    with pytest.raises(AssertionError, match="maximum supported"):
        legacy._process_single_microbatch(logits)
    paired = _bare_saver(v3_saver.PairedLogitsSaver, k=2)
    values, indices, tail = paired._process_single_microbatch(logits)
    assert indices.tolist() == [[[1 << 17, (1 << 17) - 1]]]
    restored, ids, _ = target_roundtrip(
        values.reshape(1, 2), indices.reshape(1, 2), tail.reshape(1), vocab_size=logits.shape[-1]
    )
    assert torch.equal(ids, indices.reshape(1, 2))
    assert torch.equal(restored, values.reshape(1, 2))


@pytest.mark.parametrize("local_vocab_size", [4, 1 << 23])
def test_tp_transport_preserves_wide_indices(local_vocab_size, monkeypatch):
    remote_id = 2 * local_vocab_size - 1

    def gather(tensor, outputs, dst, group):
        assert tensor.dtype == torch.float32
        outputs[0].copy_(tensor)
        outputs[1].copy_(torch.tensor([[[[6.0, -0.5, remote_id]]]], dtype=torch.float32))

    monkeypatch.setattr(dist, "gather", gather)
    saver = _bare_saver(logits_saver.LogitsSaverHooks, tp_size=2, tp_rank=0)
    values, ids = saver._compute_global_topk(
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
    full = torch.tensor([[[2.0, 5.0, 1.0, 4.0, 3.0, 9.0, 9.0, 9.0]]])  # IDs 5..7: padding.
    shards = full.chunk(tp, dim=-1)
    current, local_lses, candidates = [0], [], {}

    def run(rank):
        current[0] = rank
        saver = _bare_saver(
            logits_saver.LogitsSaverHooks,
            tp_size=tp,
            tp_rank=rank,
            tp_group=object(),
            k=3,
            real_vocab_size=real,
        )
        return saver._topk_logprobs(shards[rank])

    def record(tensor, op, group):
        if op == dist.ReduceOp.MAX:
            local_lses.append(tensor.clone())

    def no_gather(tensor, outputs, dst, group):
        for output in outputs or []:
            output.zero_()

    if tp > 1:
        # First learn each shard's local log-sum-exp, then run the real collectives.
        monkeypatch.setattr(dist, "all_reduce", record)
        monkeypatch.setattr(dist, "gather", no_gather)
        for rank in range(tp):
            run(rank)
        lses = torch.stack(local_lses)
        maximum = lses.max(0).values

        def reduce(tensor, op, group):
            maximum_op = op == dist.ReduceOp.MAX
            tensor.copy_(maximum if maximum_op else (lses - maximum).exp().sum(0))

        def gather(tensor, outputs, dst, group):
            candidates[current[0]] = tensor.clone()
            for rank, output in enumerate(outputs or []):
                output.copy_(candidates[rank])

        monkeypatch.setattr(dist, "all_reduce", reduce)
        monkeypatch.setattr(dist, "gather", gather)
        for rank in reversed(range(1, tp)):
            assert run(rank) is None
    values, indices = run(0)
    expected = full[..., :real].log_softmax(-1).topk(3, dim=-1)
    assert indices.tolist() == expected.indices.tolist()
    assert torch.allclose(values, expected.values)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_inherited_tp_top_p_survives_v3_codec(dtype, monkeypatch):
    full = torch.tensor([[[5.0, 3.0, 1.0, 6.0, 4.0, 2.0]], [[2.0, 4.0, 6.0, 1.0, 3.0, 5.0]]])
    chunks = full.chunk(2, dim=-1)
    lses = torch.stack([torch.logsumexp(c, -1, keepdim=True) for c in chunks])
    maximum = lses.max(0).values
    global_lse = torch.logsumexp(full, -1, keepdim=True)
    calls = []

    def reduce(tensor, op, group):
        calls.append(op)
        tensor.copy_(maximum if op == dist.ReduceOp.MAX else (lses - maximum).exp().sum(0))

    def gather(tensor, outputs, dst, group):
        for rank, chunk in enumerate(chunks):
            values, indices = chunk.topk(3, dim=-1)
            outputs[rank].copy_(
                torch.stack((values, values - global_lse, (indices + rank * 3).float()), -1)
            )

    monkeypatch.setattr(dist, "all_reduce", reduce)
    monkeypatch.setattr(dist, "gather", gather)
    saver = _bare_saver(
        v3_saver.PairedLogitsSaver,
        tp_size=2,
        tp_rank=0,
        tp_group=object(),
        tp_dst=7,
        k=4,
        p=0.7,
        min_k=2,
        save_dtype=dtype,
    )
    # Tail is computed from fp32 values before downcasting to save_dtype.
    values, indices, tail = saver._process_single_microbatch(chunks[0])
    assert calls == [dist.ReduceOp.MAX, dist.ReduceOp.SUM]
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
    args = runtime_environment
    args.curr_iteration = 12
    events = []
    monkeypatch.setattr(
        v3_saver,
        "get_tensorboard_writer",
        lambda: types.SimpleNamespace(add_scalar=lambda *a: events.append(a)),
    )
    saver = v3_saver.PairedLogitsSaver.__new__(v3_saver.PairedLogitsSaver)
    saver.tp_rank = saver.cp_rank = saver.dp_rank = 0
    saver._initialized = True
    saver.metadata_dict = {}
    saver._captured = []
    saver._pending_writes = {}
    saver._topp_kept_counts = [99.0]
    saver.begin_attempt()
    saver._topp_kept_counts = [2.0, 4.0]
    saver._iteration_records = {"start": 0, "end": 4, "batch": types.SimpleNamespace(num_rows=0)}
    saver.commit_attempt()
    assert events == [("avg-logprobs-kept", 3.0, 12)]
    assert not saver._topp_kept_counts


def test_msc_opt_in_and_worker_enable_are_preserved(runtime_environment, monkeypatch, tmp_path):
    calls = []
    backend = types.SimpleNamespace(
        glob=lambda pattern: calls.append(pattern) or ["msc://test/dump/" + flush_path(0, 1)]
    )
    monkeypatch.setattr(msc_utils, "msc", backend)
    monkeypatch.setattr(msc_utils.MultiStorageClientFeature, "_enabled", False)
    with pytest.raises(RuntimeError, match="enable-msc"):
        Storage("msc://test/dump")
    from megatron.training.distillation import shm_buffer as v3_buffer

    staged = tmp_path / "staged.arrow"
    staged.write_bytes(b"test")
    monkeypatch.setattr(
        v3_buffer, "stage_shared_file", lambda *a: {"local_path": str(staged), "index": {}}
    )
    monkeypatch.setattr(
        v3_saver, "Storage", lambda root: types.SimpleNamespace(upload_file=lambda *a: None)
    )
    task = {"key": "k", "start": 0, "end": 1, "directory": "d", "writer": 0}
    v3_saver.PairedLogitsSaver._write_batched_tar(
        "msc://test/dump",
        {0: {"start": 0, "end": 8, "batch": types.SimpleNamespace(num_rows=8)}},
        "{}",
        task,
        {},
        None,
    )
    assert msc_utils.MultiStorageClientFeature.is_enabled()
    storage = Storage("msc://test/dump")
    for _ in range(2):
        objects = v3_storage.flush_objects(storage, v3_storage.REPLAY)
        assert v3_storage.published_spans(objects, v3_storage.REPLAY) == [(0, 1)]
    assert len(calls) == 2  # Refreshes never reuse a stale application-level listing.


@pytest.mark.parametrize("packed", [False, True])
def test_cp_saver_reassembles_canonical_token_targets(runtime_environment, monkeypatch, packed):
    monkeypatch.setattr(v3_saver, "get_num_microbatches", lambda: 1)
    captured = v3_saver.capture_batch(inputs([0, 1], packed=packed))
    maps = [replay.token_map(captured, rank, 2) for rank in range(2)]
    full_ids = captured["tokens"].long().reshape(-1, 1)
    full_values = -(full_ids.float() + 1) / 1000  # Distinct log probabilities per token.
    full_tail = format_contract.tail_logprob(full_values)
    mapped = [replay.map_targets(full_values, full_ids, full_tail, m) for m in maps]
    parts = [maps, *([part[field] for part in mapped] for field in range(3))]
    calls = []

    def gather(tensor, buffers, dst, group):
        for output, expected in zip(buffers, parts[len(calls)]):
            output.copy_(expected)
        calls.append(tensor)

    monkeypatch.setattr(dist, "gather", gather)
    saver = v3_saver.PairedLogitsSaver.__new__(v3_saver.PairedLogitsSaver)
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


def test_packed_saver_binds_real_producer_and_gathers_only_targets(
    runtime_environment, monkeypatch
):
    args = runtime_environment
    args.micro_batch_size = args.global_batch_size = 2
    monkeypatch.setattr(v3_saver, "get_num_microbatches", lambda: 1)
    cp_group = types.SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    groups = types.SimpleNamespace(cp=cp_group)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: group.size())
    monkeypatch.setattr(dist, "get_rank", lambda group=None: group.rank())
    tokens = torch.arange(1, 21).reshape(2, 10)
    raw = {
        "tokens": tokens,
        "labels": tokens + 1,
        "position_ids": torch.arange(10).expand(2, 10).clone(),
        "loss_mask": torch.ones(2, 10),
        "cu_seqlens": torch.tensor([[0, 3, 10], [0, 5, 10]], dtype=torch.int32),
    }
    saver = v3_saver.PairedLogitsSaver.__new__(v3_saver.PairedLogitsSaver)
    saver.tp_rank = saver.cp_rank = saver.dp_rank = 0
    saver.cp_size, saver.dp_size = 2, 1
    saver.cp_group, saver._cp_dst_rank_global = cp_group, 9
    saver.metadata_dict = {"contract": {"attention_mode": "isolated_segments"}}
    saver._real_vocab_size = 128
    saver._captured = []
    saver._attempt_microbatch = saver._curr_mtp_passes = saver._mtp_outputs = 0
    saver.capture(raw)
    captured, mapping = saver._pending_input
    assert mapping is None  # Raw capture must not infer the packed CP partition.
    raw["tokens"].fill_(999)
    raw["labels"].fill_(999)
    raw["loss_mask"].zero_()
    raw["cu_seqlens"].fill_(999)
    torch.testing.assert_close(captured["tokens"], torch.arange(1, 21, dtype=torch.int32))
    torch.testing.assert_close(captured["labels"], torch.arange(2, 22, dtype=torch.int32))
    assert captured["loss_mask"].all()
    torch.testing.assert_close(
        captured["cu_seqlens"][0], torch.tensor([0, 3, 10], dtype=torch.int32)
    )

    # Uneven IDM documents require both CP rounding and extra TP alignment:
    # Core produces 32 output slots for these 20 source tokens.
    boundaries = torch.tensor([[0, 3, 10, 15, 20]], dtype=torch.int32)
    producer = get_batches_on_this_cp_rank(
        {
            "tokens": captured["tokens"].reshape(1, -1),
            "cu_seqlens": boundaries,
            "cu_seqlens_padded": boundaries.clone(),
            "max_seqlen": torch.tensor([7], dtype=torch.int32),
        },
        boundary_layout="zigzag",
        dynamic_cp=False,
        cp_group=cp_group,
        sequence_parallel=True,
        tp_group=types.SimpleNamespace(size=lambda: 4),
        tokens_per_sample=10,
    )
    source_indices = producer.source_token_indices["zigzag"]
    assert source_indices.shape == (2, 16)
    assert (source_indices < 0).any()
    full_ids = captured["tokens"].long().reshape(-1, 1)
    full_values = -(full_ids.float() + 100) / 100
    full_tail = format_contract.tail_logprob(full_values)
    mapped = [
        replay.map_targets(full_values, full_ids, full_tail, row.reshape(-1, 1))
        for row in source_indices
    ]
    saver._process_single_microbatch = lambda _: mapped[0]
    with pytest.raises(RuntimeError, match="requires its current producer token mapping"):
        saver._forward_hook(types.SimpleNamespace(training=True), (), torch.empty(16, 1, 1))
    saver._attempt_microbatch = 0
    saver.bind_producer_layout(producer, pg_collection=groups)
    bound = saver._pending_input[1]
    assert bound.source_indices is source_indices
    assert bound.local_cpu_indices is None  # Teacher binding adds no per-rank CPU mapping copy.
    calls = []

    def gather(tensor, buffers, dst, group):
        assert dst == 9 and group is cp_group
        field = len(calls)
        torch.testing.assert_close(tensor, mapped[0][field])
        for rank, output in enumerate(buffers):
            output.copy_(mapped[rank][field])
        calls.append(tensor)

    monkeypatch.setattr(dist, "gather", gather)
    saver._forward_hook(types.SimpleNamespace(training=True), (), torch.empty(16, 1, 1))
    assert len(calls) == 3  # Values, vocabulary IDs and tails; never the producer's index table.
    batch = saver._iteration_records["batch"]
    restored, _ = arrow.decode_block(batch.select(list(arrow.INPUT_COLUMNS)))
    values, indices, tail = batch_targets(batch)
    torch.testing.assert_close(restored["tokens"].long(), full_ids.squeeze(-1))
    torch.testing.assert_close(values, full_values)
    torch.testing.assert_close(indices.long(), full_ids)
    torch.testing.assert_close(arrow._tensor(tail), full_tail)


def test_v3_async_write_failure_sets_shared_event(runtime_environment, monkeypatch, tmp_path):
    failures = []

    def broken(*args):
        raise OSError("failed publication")

    from megatron.training.distillation import shm_buffer as v3_buffer

    staged = tmp_path / "staged.arrow"
    staged.write_bytes(b"test")
    monkeypatch.setattr(
        v3_buffer, "stage_shared_file", lambda *a: {"local_path": str(staged), "index": {}}
    )
    monkeypatch.setattr(v3_saver, "Storage", lambda root: types.SimpleNamespace(upload_file=broken))
    event = types.SimpleNamespace(set=lambda: failures.append(True))
    with pytest.raises(OSError, match="failed publication"):
        v3_saver.PairedLogitsSaver._write_batched_tar(
            str(tmp_path),
            {0: {"start": 0, "end": 8, "batch": types.SimpleNamespace(num_rows=8)}},
            "{}",
            {"key": "k", "start": 0, "end": 1, "directory": "d", "writer": 0},
            {},
            event,
        )
    assert failures == [True]


@pytest.mark.parametrize(
    "mtp_layers,ce_weight,kl_weight,mtp_process,expected_mtp_calls",
    [
        (2, 1.0, 0.0, True, 2),
        (2, 1.0, 0.5, True, 3),
        (2, 0.0, 0.0, True, 0),
        (2, 1.0, 0.5, False, 0),
    ],
)
def test_attach_hooks_skips_mtp_outputs_only_when_stage_runs_mtp(
    runtime_environment,
    monkeypatch,
    tmp_path,
    mtp_layers,
    ce_weight,
    kl_weight,
    mtp_process,
    expected_mtp_calls,
):
    from megatron.core import parallel_state
    from megatron.training import global_vars

    args = runtime_environment
    args.global_batch_size = 2
    monkeypatch.setattr(v3_saver, "get_num_microbatches", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_src_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_context_parallel_group", lambda: None)
    monkeypatch.setattr(parallel_state, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_data_parallel_world_size", lambda: 1)
    monkeypatch.setattr(dist, "get_global_rank", lambda group, rank: 0)
    fake_manager = lambda: types.SimpleNamespace(
        Event=lambda: types.SimpleNamespace(is_set=lambda: False, set=lambda: None),
        dict=dict,
        shutdown=lambda: None,
    )
    monkeypatch.setattr(v3_saver.mp, "Manager", fake_manager)

    run_cfg = types.SimpleNamespace(
        train=types.SimpleNamespace(
            micro_batch_size=2, global_batch_size=2, freeze_all_layers=False
        ),
        model=types.SimpleNamespace(
            transformer=types.SimpleNamespace(
                mtp_num_layers=mtp_layers,
                mtp_ce_loss_weight=ce_weight,
                mtp_kl_loss_weight=kl_weight,
            )
        ),
        data=types.SimpleNamespace(),
    )
    monkeypatch.setattr(global_vars, "get_run_config", lambda: run_cfg)
    monkeypatch.setattr(v3_saver, "get_run_config", lambda: run_cfg)

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = torch.nn.Identity()
            self.mtp_process = mtp_process

    saver = v3_saver.PairedLogitsSaver(save_dir=str(tmp_path), k=1)
    try:
        model = _DummyModel()
        model.train()
        saver.attach_hooks(model)
        assert saver._mtp_outputs == expected_mtp_calls
        saver._initialized = True
        saver.metadata_dict = {"contract": {"attention_mode": "causal"}}
        saver._real_vocab_size = 1 << 17
        saver._process_single_microbatch = lambda logits: (
            logits.half(),
            logits.long(),
            torch.zeros(logits.shape[:2]),
        )
        source = inputs([0, 1])
        saver.begin_attempt()
        saver.capture(source)
        for _ in range(expected_mtp_calls):
            model.output_layer(torch.zeros_like(source["tokens"].T.unsqueeze(-1)))
        model.output_layer(source["tokens"].T.unsqueeze(-1))
        batch = saver._iteration_records["batch"]
        saver.commit_attempt()
        _, indices, _ = batch_targets(batch)
        restored, _ = arrow.decode_block(batch.select(list(arrow.INPUT_COLUMNS)))
        assert torch.equal(
            restored["tokens"].long()[restored["loss_mask"] != 0], indices.squeeze(-1)
        )
    finally:
        saver.close()
        v3_saver._ACTIVE_LOGITS_SAVER = None


@pytest.mark.parametrize(
    "queue,expected",
    [
        (None, True),
        (types.SimpleNamespace(persistent_caller=None), True),
        (types.SimpleNamespace(persistent_caller=types.SimpleNamespace(process=None)), True),
        (
            types.SimpleNamespace(
                persistent_caller=types.SimpleNamespace(
                    process=types.SimpleNamespace(is_alive=lambda: True)
                )
            ),
            True,
        ),
        (
            types.SimpleNamespace(
                persistent_caller=types.SimpleNamespace(
                    process=types.SimpleNamespace(is_alive=lambda: False)
                )
            ),
            False,
        ),
    ],
)
def test_checkpoint_worker_alive_inspects_persistent_caller(monkeypatch, queue, expected):
    from megatron.training import async_utils

    monkeypatch.setattr(async_utils, "_async_calls_queue", queue)
    assert v3_saver._checkpoint_worker_alive() is expected
