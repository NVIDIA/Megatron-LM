# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU-only tests for the cgreuse backend of full-iteration CUDA graph persistence
(megatron/core/full_cuda_graph_cgreuse.py): the first-step check and its fault markers, the sweep
of what jobs leave in an archive directory and the publication's link, the workspaces it declares
(Megatron-FSDP's parameter buckets), the configurations it refuses (also on the config-only entry
point), strict mode, the result checks it carries from SAVE to LOAD, the archives it refuses
before LOAD (another number of microbatches, a damaged meta.json), a SAVE that fails after the
capture, and what the journal leaves out. No GPU, hook or process group is needed."""

import json
import math
import os
import sys
import threading
import time
import weakref
from functools import partial
from types import SimpleNamespace

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "cgreuse", "python"))  # the cgreuse package (files.py)

from megatron.core import full_cuda_graph_cgreuse as B  # noqa: E402


def _backend(archive, load=None, deterministic=True, strict=False):
    args = SimpleNamespace(
        cuda_graph_persist_mode="load",
        cuda_graph_archive_dir=str(archive),
        load=load and str(load),
        deterministic_mode=deterministic,
        cuda_graph_persist_strict=strict,
    )
    return B.CgreusePersistence(args)


def _loaded(archive, load, deterministic=True):
    """A backend whose LOAD of training has replayed once: its marker is there, the check due."""
    p = _backend(archive, load, deterministic)
    p._dirs["training"] = "training.job-0123456789ab"
    os.makedirs(p.stage_dir("training"), exist_ok=True)
    p._mark("training")
    p._first_replayed("training")
    return p


def _marker(p):
    """The text of `p`'s own fault marker of training, or None."""
    path = os.path.join(p.stage_dir("training"), p._marker)
    return open(path).read() if os.path.exists(path) else None


def test_first_step_reference_and_check(tmp_path):
    ckpt, archive = tmp_path / "ckpt", tmp_path / "archive"
    saver = _backend(archive)
    saver.on_checkpoint(5, str(ckpt))
    saver.after_step(5, {"lm loss": torch.tensor(9.0)}, 9.0)  # before the checkpoint: no reference
    saver.after_step(6, {"lm loss": torch.tensor(2.5)}, 1.25)
    saver.after_step(7, {"lm loss": torch.tensor(2.4)}, 1.5)  # only the next step is written
    ref = ckpt / B.STEPS_DIR / "iter_0000005.json"
    assert ref.exists()

    p = _loaded(archive, ckpt)  # the same step: passes, bit for bit; the marker goes
    assert _marker(p) is not None
    p.after_step(6, {"lm loss": torch.tensor(2.5)}, 1.25)
    assert _marker(p) is None and p._unchecked is None

    p = _loaded(archive, ckpt)  # another grad norm: fails, keeps the marker with the reason
    with pytest.raises(B.PersistError, match="grad norm"):
        p.after_step(6, {"lm loss": torch.tensor(2.5)}, 1.2500001)
    assert "first-step check failed: grad norm" in _marker(p)

    # not deterministic: within the default tolerances (grad norm, losses), and not beyond them
    grad_tol, loss_tol = B.FIRST_STEP_RTOL_GRAD_NORM, B.FIRST_STEP_RTOL_LOSSES
    p = _loaded(archive, ckpt, deterministic=False)
    p.after_step(6, {"lm loss": torch.tensor(2.5 * (1 + loss_tol / 2))}, 1.25 * (1 - grad_tol / 2))
    assert _marker(p) is None
    p = _loaded(archive, ckpt, deterministic=False)
    with pytest.raises(B.PersistError, match="grad norm"):
        p.after_step(6, {"lm loss": torch.tensor(2.5)}, 1.25 * (1 + 2 * grad_tol))
    assert "first-step check failed: grad norm" in _marker(p)
    p = _loaded(archive, ckpt, deterministic=False)
    with pytest.raises(B.PersistError, match="lm loss"):
        p.after_step(6, {"lm loss": torch.tensor(2.5 * (1 + 2 * loss_tol))}, 1.25)
    assert "first-step check failed: lm loss" in _marker(p)


def test_first_step_without_reference(tmp_path):
    p = _loaded(tmp_path / "archive", None)  # no checkpoint: finite is enough
    p.after_step(1, {"lm loss": torch.tensor(10.5)}, 3.0)
    assert _marker(p) is None
    p = _loaded(tmp_path / "archive", None)
    with pytest.raises(B.PersistError, match="lm loss is nan"):
        p.after_step(1, {"lm loss": torch.tensor(math.nan)}, 3.0)
    assert _marker(p) is not None
    p = _loaded(tmp_path / "archive", None)  # a loop that reports no steps: second replay
    p._second_replay("training")
    assert _marker(p) is None


def test_give_up_after_mapping(tmp_path):
    p = _backend(tmp_path / "archive")  # every rank gave the LOAD up: the stage captures natively
    p._dirs["training"] = "training.job-0123456789ab"
    os.makedirs(p.stage_dir("training"), exist_ok=True)
    p._mark("training")
    assert p._give_up("training", "NCCL's choices differ") is None
    assert _marker(p) is None and "training" in p._given_up
    strict = _backend(tmp_path / "archive", strict=True)  # an error, as a refusal is
    with pytest.raises(B.PersistError, match="given up on every rank: NCCL's choices differ"):
        strict._give_up("training", "NCCL's choices differ")


def test_reference_pending_and_saved_again(tmp_path):
    ckpt, archive = tmp_path / "ckpt", tmp_path / "archive"
    ref = ckpt / B.STEPS_DIR / "iter_0000005.json"
    saver = _backend(archive)
    saver.on_checkpoint(5, str(ckpt))  # a loop stopping now runs one more step for the reference
    assert saver.reference_pending(5) and not saver.reference_pending(4)
    saver.after_step(6, {"lm loss": torch.tensor(2.5)}, 1.25)
    assert ref.exists() and not saver.reference_pending(5)

    again = _backend(archive)  # another job saves iteration 5 again: the old reference goes
    again.on_checkpoint(5, str(ckpt))
    assert not ref.exists() and again.reference_pending(5)
    p = _loaded(archive, ckpt)  # no reference: finite is enough
    p.after_step(6, {"lm loss": torch.tensor(3.5)}, 2.0)
    assert _marker(p) is None


def test_sweep_deletes_old_leftovers_only(tmp_path):
    root = tmp_path / "archive"
    old = time.time() - B.LEFTOVER_AGE - 60
    names = {
        "training.1-0123456789ab": True,  # linked: kept
        "training.2-0123456789ab": False,  # unlinked, old: deleted
        "training.3-0123456789ab.tmp": False,  # never published, old: deleted
        "training.4-0123456789ab.tmp": "new",  # still being written: kept
        ".training.5-0123456789ab.1a2b3c4d.deleted": False,  # a deletion cut short: deleted
        "binaries": True,
        "notes": True,  # not the runtime's: kept
    }
    for name, keep in names.items():
        (root / name).mkdir(parents=True)
        if keep != "new":
            os.utime(root / name, (old, old))
    os.symlink("training.1-0123456789ab", root / "training")
    os.symlink("training.6-0123456789ab", root / ".training.6-0123456789ab.link")
    os.utime(root / ".training.6-0123456789ab.link", (old, old), follow_symlinks=False)
    _backend(root)._sweep()
    for t in threading.enumerate():  # the deletions run in the background
        if t.name == "fullcg-discard":
            t.join()
    left = set(os.listdir(root))
    for name, keep in names.items():
        assert (name in left) == bool(keep), name
    assert "training" in left and ".training.6-0123456789ab.link" not in left


def test_workspaces_are_megatron_fsdp_parameter_buckets(tmp_path):
    from megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer import (
        StorageResizeBasedBucketAllocator,
    )

    # A bucket that stays allocated (a module that is no FSDP unit) and one freed after its use.
    weights = StorageResizeBasedBucketAllocator()
    kept = weights.allocate(0, 1024, torch.bfloat16, torch.device("cpu")).data
    weights.allocate(1, 512, torch.bfloat16, torch.device("cpu"))
    weights.free(1)
    fsdp = torch.nn.Module()  # what the backend looks for in a MegatronFSDP module
    fsdp.param_and_grad_buffer = SimpleNamespace(
        weight_alloc=weights, transpose_weight_alloc=StorageResizeBasedBucketAllocator()
    )
    fsdp.all_gather_pipeline = object()
    chunk = torch.nn.Module()
    chunk.module = fsdp
    p = _backend(tmp_path / "archive")
    p.set_named_roots(model=[chunk])
    work = p._workspaces()
    assert sorted(work) == ["model0.weight_alloc[0]", "model0.weight_alloc[1]"]
    assert work["model0.weight_alloc[0]"] is kept
    assert work["model0.weight_alloc[1]"].untyped_storage().nbytes() == 0  # cgreuse skips it
    p.set_named_roots(model=[torch.nn.Linear(2, 2)])  # no Megatron-FSDP: no workspaces
    assert p._workspaces() == {}


@pytest.mark.parametrize(
    "flags, what",
    [
        (dict(nccl_ub=True), "--use-nccl-ub"),
        (dict(gtp_remat_nccl_ub=True), "--gtp-remat-nccl-ub"),
        (dict(gtp_expert_remat_nccl_ub=True), "--gtp-expert-remat-nccl-ub"),
        (
            dict(moe_token_dispatcher_type="flex", moe_flex_dispatcher_backend="deepepv2"),
            "deepepv2",
        ),
        (dict(moe_token_dispatcher_type="flex", moe_flex_dispatcher_backend="ncclep"), "ncclep"),
        (dict(moe_megakernel_backend="mok"), "MoE megakernel"),
        (dict(inprocess_restart=True), "--inprocess-restart"),
    ],
)
def test_unsupported_configurations_run_without_persistence(tmp_path, flags, what):
    args = SimpleNamespace(
        cuda_graph_persist_mode="auto",
        cuda_graph_archive_dir=str(tmp_path),
        load=None,
        deterministic_mode=True,
        **flags,
    )
    p = B.CgreusePersistence(args)
    assert not p.enabled and what in p._refused
    p.early_init()  # neither touches the hook
    p.after_comm_init()
    assert not p.enabled
    args.cuda_graph_persist_strict = True  # strict: an error
    with pytest.raises(B.PersistError, match="cannot run this job"):
        B.CgreusePersistence(args).after_comm_init()


def test_supported_configurations_keep_persistence(tmp_path):
    args = SimpleNamespace(
        cuda_graph_persist_mode="auto",
        cuda_graph_archive_dir=str(tmp_path),
        load=None,
        deterministic_mode=True,
        nccl_ub=False,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
    )
    p = B.CgreusePersistence(args)
    assert p.enabled and p._refused is None


def _checks(machine):
    """Deferred validations as pretrain_gpt's loss checks and DDP's gradient checks record them."""
    loss = torch.tensor(2.5)
    return [
        dict(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss",
            comparison_func=None,
            tolerance=0.0,
            fatal=True,
        ),
        dict(
            result=loss,
            rejection_func=partial(machine.is_unexpectedly_large, threshold=10, context="loss"),
            message="Spiky loss",
            comparison_func=None,
            tolerance=0.0,
            fatal=False,
        ),
        dict(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local grad norm",
            comparison_func=None,
            tolerance=0.001,
            fatal=True,
        ),
    ]


def test_result_checks_rebuilt_at_load():
    from megatron.core.rerun_state_machine import RerunStateMachine

    saver, loader = RerunStateMachine(), RerunStateMachine()  # the SAVE and the LOAD process's
    records = json.loads(json.dumps(B._validation_records(_checks(saver), saver)))  # meta.json
    nan = torch.tensor(float("nan"))
    rebuilt = [B._validation_from(r, nan, loader) for r in records]
    assert [c["message"] for c in rebuilt] == [c["message"] for c in _checks(saver)]
    assert rebuilt[0]["rejection_func"] is torch.isnan and rebuilt[0]["result"] is nan
    spiky = rebuilt[1]["rejection_func"]
    assert isinstance(spiky, partial) and spiky.func.__self__ is loader
    assert spiky.keywords == {"threshold": 10, "context": "loss"} and rebuilt[1]["fatal"] is False
    assert rebuilt[2]["rejection_func"] is torch.isinf and rebuilt[2]["tolerance"] == 0.001
    assert bool(rebuilt[0]["rejection_func"](rebuilt[0]["result"]))  # the check sees the NaN
    loader.set_deferred_validations("training", rebuilt)
    assert loader.deferred_validations("training") == rebuilt
    loader.clear_deferred_validations("training")
    assert loader.deferred_validations("training") == []


def test_result_checks_that_load_could_not_rebuild_fail_the_save():
    from megatron.core.rerun_state_machine import RerunStateMachine

    machine, other = RerunStateMachine(), RerunStateMachine()
    check = _checks(machine)[0]
    for fn in (
        lambda t: t.isnan(),
        partial(torch.isnan, torch.zeros(1)),
        other.is_unexpectedly_large,
    ):
        with pytest.raises(B.PersistError, match="result check 0"):
            B._validation_records([dict(check, rejection_func=fn)], machine)
    with pytest.raises(B.PersistError, match="arguments LOAD cannot rebuild"):
        B._validation_records([dict(check, retries=2)], machine)
    with pytest.raises(B.PersistError, match="no function torch.no_such_check"):
        B._validation_from(
            dict(
                B._validation_records([check], machine)[0],
                rejection_func={"function": ["torch", "no_such_check"]},
            ),
            None,
            machine,
        )


def test_load_refuses_another_number_of_microbatches(tmp_path):
    # A batch size ramp-up: the graph was captured with one microbatch, the resumed step runs two.
    p = _backend(tmp_path / "archive")
    p.set_microbatches("training", 2)
    meta = {"fingerprint": p.fingerprint_fields(), "num_microbatches": 1}
    why = p._archive_problem("training", str(tmp_path), meta)
    assert why == "the graph was captured with 1 microbatches, this step runs 2"


def _published_meta(archive, data: bytes, digest: bytes = None):
    """A published archive of training whose rank 0 has the meta.json `data`, and the
    meta.json.crc32 `digest` (default: the right one), the user's own whatever the umask."""
    rank = archive / "training.job-0123456789ab" / "rank0"
    rank.mkdir(parents=True)
    (rank / "meta.json").write_bytes(data)
    (rank / "meta.json.crc32").write_bytes(B._digest_line(data) if digest is None else digest)
    for path in (archive, rank.parent, rank):
        os.chmod(path, 0o700)
    for name in ("meta.json", "meta.json.crc32"):
        os.chmod(rank / name, 0o600)
    os.symlink("training.job-0123456789ab", archive / "training")


def test_damaged_meta_is_a_refusal_not_an_error(tmp_path):
    # Every rank must reach the preflight's agreement, also one whose meta.json is not an object,
    # or was damaged after SAVE wrote it (one digit of an index: still a valid object).
    _published_meta(tmp_path / "a", b"[1]")
    why, _ = _backend(tmp_path / "a")._preflight("training")
    assert why.startswith("the archive could not be checked") and "not an object" in why
    meta = b'{"result": {"t": "tensor", "i": 0}}'
    _published_meta(tmp_path / "b", meta.replace(b'"i": 0', b'"i": 1'), B._digest_line(meta))
    why, _ = _backend(tmp_path / "b")._preflight("training")
    assert why.startswith("the archive could not be checked") and "meta.json is damaged" in why


def test_markers_of_other_loads_and_unreadable_markers_refuse(tmp_path):
    # Two jobs LOAD one archive at once: one fails its first step, the other passes and removes
    # only its own marker, so the next LOAD still refuses. A marker that cannot be read (bytes
    # that are no text, a directory) refuses too, without an error.
    a, b = _loaded(tmp_path / "archive", None), _loaded(tmp_path / "archive", None)
    with pytest.raises(B.PersistError):
        a.after_step(1, {"lm loss": torch.tensor(math.nan)}, 3.0)
    b.after_step(1, {"lm loss": torch.tensor(2.0)}, 3.0)
    assert _marker(b) is None and "lm loss is nan" in _marker(a)

    def refusal():
        p = _backend(tmp_path / "archive")
        p._dirs["training"] = "training.job-0123456789ab"
        return p._earlier_load_failed("training")

    assert "lm loss is nan" in refusal()
    os.remove(os.path.join(a.stage_dir("training"), a._marker))
    assert refusal() is None
    other = os.path.join(a.stage_dir("training"), f"{B.MARKER}.other")
    with open(other, "wb") as f:
        f.write(b"\xff")
    assert refusal().startswith("an earlier LOAD of this archive did not pass")
    os.remove(other)
    os.mkdir(other)
    assert "cannot be read" in refusal()


def test_publish_replaces_only_an_archive(tmp_path, monkeypatch):
    # The link <stage> may name something that is no archive (a directory of the user's): the
    # first publication switches the link and leaves it alone; the next deletes the archive it
    # replaces.
    import cgreuse

    monkeypatch.setattr(cgreuse.hook, "window", lambda: 0)
    root = tmp_path / "archive"
    (root / "checkpoints").mkdir(parents=True)
    (root / "checkpoints" / "model.pt").write_bytes(b"weights")
    os.symlink("checkpoints", root / "training")
    names = ["training.job-0123456789ab", "training.job-ba9876543210"]
    for name in names:
        p = _backend(root)
        p._dirs["training"] = name + ".tmp"
        (root / p._dirs["training"] / "rank0").mkdir(parents=True)
        p._done["training"] = True
        p._publish("training")
        assert os.readlink(root / "training") == name
    for t in threading.enumerate():  # the deletions run in the background
        if t.name == "fullcg-discard":
            t.join()
    assert (root / "checkpoints" / "model.pt").read_bytes() == b"weights"
    assert sorted(os.listdir(root)) == ["checkpoints", "training", names[1]]


def test_strict_stops_when_the_archive_directory_cannot_be_used(tmp_path, monkeypatch):
    import cgreuse

    monkeypatch.setattr(cgreuse.hook, "require", lambda: None)
    archive = tmp_path / "archive"
    archive.mkdir()
    os.chmod(archive, 0o775)  # writable by the group
    p = _backend(archive)
    p.after_comm_init()  # not strict: the job runs without persistence
    assert not p.enabled
    with pytest.raises(B.PersistError, match="cannot be used"):
        _backend(archive, strict=True).after_comm_init()


def test_a_save_that_fails_after_the_capture_is_withdrawn(tmp_path, monkeypatch):
    # meta.json cannot be written (a full disk) at the end of the derived state's samples: this
    # rank's part is not done, so every rank withdraws the archive at the publication's agreement,
    # and the training step does not raise.
    import cgreuse

    def full(path, data):
        raise OSError(28, "No space left on device", path)

    monkeypatch.setattr(cgreuse, "keep_derived", lambda *args: None)
    monkeypatch.setattr(cgreuse, "write_file", full)
    p = _backend(tmp_path / "archive")
    p.mode = "save"
    p._dirs["training"] = "training.job-0123456789ab.tmp"
    p._pending["training"] = (p.stage_dir("training"), {"stage": "training"}, {}, [], {})
    p._finalize("training")
    assert p._done == {"training": False}


def test_config_only_entry_point_refuses_persistence(monkeypatch):
    # Persistence reads the argument namespace, which the config-only entry point does not make.
    from megatron.training import initialize

    monkeypatch.setattr(initialize, "get_args", lambda: None)
    monkeypatch.setattr(initialize, "get_run_config", lambda: SimpleNamespace())
    with pytest.raises(RuntimeError, match="config-only"):
        initialize._initialize_distributed(
            None, None, None, model_config=SimpleNamespace(cuda_graph_persist_mode="load")
        )


def test_journal_leaves_rotary_embedding_caches_out(monkeypatch):
    from megatron.core import full_cuda_graph_journal as J
    from megatron.core.models.common.embeddings import rotary_pos_embedding as R

    cache = R.RotaryEmbedding._embedding_cache
    saved = dict(cache)

    def journal_of_warmup():
        """The journal of a warmup that cached a positional embedding (its key holds a weak
        reference to the embedding module, which no journal can carry)."""
        cache.clear()
        rec = J.Recorder(None)
        rec.begin()
        owner = torch.nn.Module()
        key = R._RotaryCacheKey(
            weakref.ref(owner), 16, 0, False, None, torch.device("cpu"), torch.float32
        )
        cache[key] = (torch.zeros(16, 1, 1, 8), 1.0)
        return rec.record(lambda t: False, {})

    def cache_entries(journal):
        return [e for e in journal["entries"] if J.path_str(e[1]).endswith("._embedding_cache")]

    try:
        journal = journal_of_warmup()
        assert not cache_entries(journal) and journal["left_out"]["ignored"] >= 1
        monkeypatch.setattr(J, "_CACHES", ())  # without the rule, the journal would carry it
        assert cache_entries(journal_of_warmup())
    finally:
        cache.clear()
        cache.update(saved)
