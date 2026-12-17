# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for offline KD v3 corpus dumps, blends, rank plans, and corpus replay."""

import collections
import json
import types

import numpy as np
import pytest
import torch

import megatron.training
from megatron.training.distillation import corpus_runtime as corpus
from megatron.training.distillation import reader as replay
from megatron.training.distillation import runtime as v3_runtime
from megatron.training.distillation import saver as corpus_saver
from megatron.training.distillation.format import arrow, blend
from megatron.training.distillation.format import contract as codec
from tests.unit_tests.training.distillation.v3_test_helpers import (
    TEST_VOCAB,
    Storage,
    blend_config,
    build_loader_iterator,
    corpus_args,
    corpus_source,
    finalizing_saver,
    inputs,
    make_record,
    runtime_environment_context,
    teacher_saver,
    two_sources,
)


@pytest.fixture
def runtime_environment(monkeypatch):
    with runtime_environment_context(monkeypatch) as args:
        yield args


@pytest.fixture(scope="module")
def shared_two_sources_plan(tmp_path_factory):
    """Build one read-only two-source corpus and its 40-sample blend plan for shared tests."""
    root = tmp_path_factory.mktemp("two_sources")
    two_sources(root)
    manifest = blend.plan(blend_config(root), budget=40)
    return root, manifest


def test_corpus_dump_validation_sets_its_folder_and_one_epoch_budget(tmp_path, runtime_environment):
    args = runtime_environment
    corpus_args(args, tmp_path)
    v3_runtime.validate_options(args)
    assert args.logits_save_inputs and args.logits_save_corpus_root == str(tmp_path)
    assert args.logits_save_directory == str(tmp_path / "web")
    assert args.split == "100,0,0"  # The whole source; a corpus source is never split.
    assert args.train_iters * args.global_batch_size >= 1 << 39  # Until the epoch is known.
    v3_runtime.validate_options(args)  # Idempotent.
    assert args.logits_save_directory == str(tmp_path / "web")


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
    args = runtime_environment
    corpus_args(args, tmp_path)
    for key, value in change.items():
        setattr(args, key, value)
    with pytest.raises(ValueError, match=message):
        v3_runtime.validate_options(args)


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
    args = runtime_environment
    args.logits_save_corpus_source, args.logits_save_corpus_samples = "web", 17
    corpus.agree_corpus_epoch(args)
    assert args.train_iters == 3  # 17 samples in global batches of 8.


def test_corpus_metadata_requires_the_epoch_size(tmp_path, runtime_environment):
    args = runtime_environment
    corpus_args(args, tmp_path)
    v3_runtime.validate_options(args)
    args.logits_save_corpus_samples = 20
    metadata = v3_runtime._dump_settings(teacher_saver(tmp_path))
    assert metadata["contract"]["num_samples"] == 20 and "train_samples" not in metadata["recorded"]
    assert "split" not in metadata["recorded"]
    codec.validate_metadata(metadata, replay=False, corpus=True)
    del metadata["contract"]["num_samples"]
    with pytest.raises(ValueError, match="num_samples"):
        codec.validate_metadata(metadata, replay=False, corpus=True)


def test_corpus_sources_must_share_a_tokenizer(tmp_path, runtime_environment, capsys):
    args = runtime_environment
    corpus_args(args, tmp_path, name="code")
    v3_runtime.validate_options(args)
    args.logits_save_corpus_samples = 32
    metadata = v3_runtime._dump_settings(teacher_saver(tmp_path))
    other = json.loads(json.dumps(metadata))
    other["contract"]["num_samples"] = 64  # Sources differ in size and data, but share a teacher.
    other["recorded"]["teacher"] = "/other@1"
    corpus_source(tmp_path, "web", samples=64, iterations=2, metadata=other)
    saver = teacher_saver(tmp_path / "code")
    v3_runtime.initialize_dump_metadata(saver)
    assert "recorded settings (teacher)" in capsys.readouterr().out
    other["contract"]["tokenizer"] = {**other["contract"]["tokenizer"], "sha256": "different"}
    corpus_source(tmp_path, "math", samples=64, iterations=2, metadata=other)
    with pytest.raises(RuntimeError, match="source math uses a different tokenizer"):
        v3_runtime.initialize_dump_metadata(saver)


def test_corpus_saver_drops_fillers_by_global_position(runtime_environment):
    args = runtime_environment
    saver = corpus_saver.CorpusLogitsSaver.__new__(corpus_saver.CorpusLogitsSaver)
    saver.dp_rank, saver.dp_size = 1, 2
    # The last global batch (positions 16-23) of a 20-sample epoch; with MBS 2 this
    # writer holds positions 18, 19, 22 and 23, in that order.
    args.logits_save_corpus_samples, args.consumed_train_samples = 20, 16
    captured = corpus_saver.capture_batch(inputs([18, 19, 22, 23]))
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
    args = runtime_environment
    corpus_args(args, tmp_path)
    v3_runtime.validate_options(args)
    args.logits_save_corpus_samples, args.train_iters = 20, 3
    job = teacher_saver(tmp_path / "web", dp_size=1)
    metadata = v3_runtime.initialize_dump_metadata(job)  # Empty source.
    saver = finalizing_saver(corpus_saver.CorpusLogitsSaver)
    saver.save_dir, saver.metadata_dict = args.logits_save_directory, metadata
    saver._meta_bytes = json.dumps(metadata, sort_keys=True).encode()

    def stage(start, end):  # One writer's real samples of global samples [start, end).
        record = make_record(
            corpus_saver.capture_batch(inputs(list(range(start, end)))), metadata["contract"]
        )
        batch = arrow.samples_batch(*record, vocab_size=len(TEST_VOCAB))
        saver._buffer_record({"start": start, "end": end, "batch": batch})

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
    source = Storage(args.logits_save_directory)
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
    v3_runtime.initialize_dump_metadata(job)
    assert not source.list("chunk-000000000002-000000000003/*")  # Parts too, not just the index.
    assert "replacing 1 existing flushes (iterations 2-3)" in capsys.readouterr().out
    assert source.list("chunk-*/index.json") == ["chunk-000000000000-000000000002/index.json"]
    args.consumed_train_samples = 8  # Inside the published chunk of iterations 0-2.
    with pytest.raises(RuntimeError, match="only partly rewritten"):
        v3_runtime.initialize_dump_metadata(job)
    args.global_batch_size, args.train_iters = 4, 5  # Kept chunks must agree,
    args.consumed_train_samples = 16
    with pytest.raises(RuntimeError, match="producer settings changed"):
        v3_runtime.initialize_dump_metadata(job)
    args.consumed_train_samples = 0  # but a rewrite of the whole source may change them.
    v3_runtime.initialize_dump_metadata(job)
    assert not source.list("chunk-*/index.json")


def test_blend_plan_is_deterministic_and_follows_the_weights(shared_two_sources_plan):
    root, _ = shared_two_sources_plan
    manifest = blend.plan(blend_config(root), budget=38)
    assert (manifest["lanes"], manifest["lane_samples"]) == (4, 10)  # Whole lanes >= budget.
    assert {s["name"]: s["samples"] for s in manifest["sources"]} == {"web": 30, "math": 10}
    assert all(s["passes"] == 1 for s in manifest["sources"])
    pieces, starts = manifest["segments"], manifest["lane_starts"]
    lengths = np.add.reduceat(pieces["end"] - pieces["first"], starts[:-1])
    assert lengths.tolist() == [10, 10, 10, 10]
    # Compact tables: no per-file footers, one shared schema for identical columns.
    assert manifest["blocks"].dtype.itemsize == 28 and len(manifest["schemas"]) == 1
    assert len(manifest["files"]["path"]) == len(manifest["files"]["size"]) == 6
    assert blend.plan(blend_config(root), budget=38)["hash"] == manifest["hash"]
    assert blend.plan(blend_config(root, seed=2), budget=38)["hash"] != manifest["hash"]
    assert "web: weight 3, 30 samples (75.0%" in blend.describe(manifest)


def test_blend_upsamples_with_whole_passes(shared_two_sources_plan):
    root, _ = shared_two_sources_plan
    manifest = blend.plan(blend_config(root, sources={"web": 1, "math": 1}), budget=64)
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


def test_corpus_reader_serves_the_planned_samples(shared_two_sources_plan):
    root, manifest = shared_two_sources_plan
    live = replay.CorpusReader(str(root), manifest)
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


def test_corpus_reader_only_opens_the_lanes_of_its_rank(shared_two_sources_plan):
    root, manifest = shared_two_sources_plan
    live = replay.CorpusReader(str(root), manifest, targets=False)
    try:
        # DP rank 1 of 2 with MBS 2 reads positions 2, 3, 6, 7, ...: lanes 2 and 3 only.
        positions = [p for p in range(40) if (p % 4) // 2 == 1]
        assert len(live.samples(positions, 40)) == 20
        assert sorted(live.lanes) == [2, 3]
    finally:
        live.close()


def test_plan_hash_identifies_the_schedule_not_the_budget(shared_two_sources_plan):
    root, manifest = shared_two_sources_plan
    assert blend.manifest_hash(manifest) == manifest["hash"]
    rounded = blend.plan(blend_config(root), budget=37)  # Also 4 lanes x 10 samples.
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


def test_rank_plan_holds_only_its_lanes_and_their_blocks(shared_two_sources_plan):
    _, manifest = shared_two_sources_plan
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


def test_rank_local_reader_serves_the_whole_plans_samples(shared_two_sources_plan):
    root, manifest = shared_two_sources_plan
    positions = [p for p in range(40) if (p % 4) // 2 == 1]
    for targets in (True, False):
        readers = [
            replay.CorpusReader(str(root), plan, targets=targets)
            for plan in (
                manifest,
                blend.rank_plan(manifest, dp_rank=1, dp_size=2, micro_batch_size=2),
            )
        ]
        try:
            whole, local = (live.samples(positions, 40) for live in readers)
            with pytest.raises(RuntimeError, match="lane 0 is not in this rank's plan"):
                readers[1].samples([0], 40)
        finally:
            for live in readers:
                live.close()
        assert len(whole) == len(local) == 20
        for expected, sample in zip(whole, local):
            assert expected.keys() == sample.keys() and ("teacher_values" in sample) == targets
            for key, value in expected.items():
                same = torch.equal if torch.is_tensor(value) else (lambda a, b: a == b)
                assert same(value, sample[key]), key


def test_student_trains_on_a_corpus_blend_and_resumes_only_on_the_same_plan(
    tmp_path, runtime_environment
):
    args = runtime_environment
    two_sources(tmp_path, tokenizer=v3_runtime.tokenizer_identity())
    config = tmp_path / "blend.json"
    config.write_text(json.dumps(blend_config(tmp_path)))
    args.logits_load_inputs, args.logits_load_directory, args.logits_load_shuffle_shards = (
        False,
        None,
        None,
    )
    args.logits_load_corpus_blend = str(config)
    args.mtp_num_layers, args.dataloader_type, args.train_iters = None, "single", 5
    v3_runtime.validate_options(args)
    assert args.logits_load_inputs and args.logits_load_directory == str(tmp_path)
    v3_runtime.initialize_replay(args)
    assert v3_runtime._PLAN["corpus"] and v3_runtime._PLAN["available"] == 40
    planned = args.logits_load_corpus_manifest_hash
    iterator = build_loader_iterator(args, 0)
    try:
        batch = next(iterator)
        assert batch["tokens"].shape == (2, 8) and batch["_kd_sample_ids"] == [0, 1]
    finally:
        iterator.close()
    v3_runtime.ensure_replay_frontier(args)  # 0 + 8 <= 40, no listing.
    args.consumed_train_samples = 40
    with pytest.raises(RuntimeError, match="exhausted at 40"):
        v3_runtime.ensure_replay_frontier(args)
    # A resume plans the same schedule; a changed config is refused.
    v3_runtime._PLAN, args.consumed_train_samples = None, 8
    v3_runtime.initialize_replay(args)
    assert args.logits_load_corpus_manifest_hash == planned
    v3_runtime._PLAN = None
    config.write_text(json.dumps(blend_config(tmp_path, seed=9)))
    with pytest.raises(RuntimeError, match="no longer plans the schedule"):
        v3_runtime.initialize_replay(args)


@pytest.mark.parametrize(
    "change,message",
    [
        ({"logits_load_shuffle_shards": 3}, "ordered by its plan"),
        ({"logits_save_inputs": True}, "both dump and load"),
        ({"logits_load_format": 2}, "is a V3 cache"),
    ],
)
def test_corpus_blend_validation(tmp_path, runtime_environment, change, message):
    args = runtime_environment
    config = tmp_path / "blend.json"
    config.write_text(json.dumps(blend_config(tmp_path)))
    args.logits_load_corpus_blend = str(config)
    args.logits_load_shuffle_shards = None
    for key, value in change.items():
        setattr(args, key, value)
    with pytest.raises(ValueError, match=message):
        v3_runtime.validate_options(args)


def test_megatron_hf_tokenizer_fingerprint_matches_other_producers(
    runtime_environment, monkeypatch
):
    class HF:
        bos_token_id, eos_token_id, pad_token_id, unk_token_id = 1, 2, None, 0

        def get_vocab(self):
            return {"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3}

        def __len__(self):
            return 4

    wrapper = types.SimpleNamespace(eod=2, _tokenizer=types.SimpleNamespace(tokenizer=HF()))
    monkeypatch.setattr(megatron.training, "get_tokenizer", lambda: wrapper)
    assert v3_runtime.tokenizer_identity() == codec.hf_tokenizer_identity(HF())
