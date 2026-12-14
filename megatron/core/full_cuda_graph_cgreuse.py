# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Persistence (SAVE/LOAD) of full-iteration CUDA graphs on cgreuse.

SAVE: the job warms up and captures as usual, with PyTorch's own capture. At the end of the
capture, the RNG records of the generators Megatron registers with the graph are taken (where the
kernels read the seed and the offset, and how far a replay moves the offset). Right after it, each
rank writes its graph with the memory the graph names, and the number of microbatches it runs:

* Megatron's state, by name: every device storage reachable from the model, its config, the
  optimizer and MoE's aux-loss scaler (``named_tensor_storages``);
* the static input buffers and the result, by position in their structures;
* the result checks the capture recorded (the rerun state machine's deferred validations: NaN,
  Inf and spiky-loss checks of the loss and the gradients), their snapshots by position and their
  functions by name;
* the journal (full_cuda_graph_journal.py): the Python state that warmup made, such as the MoE
  metrics tracker, as paths and values, with the tensors among them;
* other memory the graph reads that the capture did not make (constants of warmup), by content;
* the capture's pool, as scratch.

LOAD: a fresh job builds its model and optimizer (and loads its checkpoint) as usual, skips warmup
and capture, and at the first step maps that memory at the archived addresses in the other
address window. Its own state gets a second mapping of the same pages where the layout matches,
else it is moved there. Then the graph is rebuilt, and its NCCL calls are issued again on this
job's communicators. The result checks are rebuilt over the graph's memory and run after every
replay, as for a captured graph. A graph that the program captures after it to share its memory
pool (the optimizer's gradient conversion) gets a pool of its own, in SAVE as in LOAD.

Refused: a graph that draws random numbers from a generator Megatron does not name (SAVE fails
and the job trains on; LOAD advances only the named generators), result checks LOAD could not
rebuild (SAVE fails), an archive captured with another number of microbatches than the step runs
(LOAD refused), and configurations whose memory the runtime does not rebuild (_unsupported: NCCL
user buffers and symmetric memory, DeepEP v2, NCCL EP, the MoE megakernel; in-process restart;
persistence off). A graph runs the number of microbatches it was captured with: when the step's
number changes (a batch size schedule), FullCudaGraphWrapper drops the graph, and the stage warms
up and captures again.

Enable with ``--cuda-graph-persist-mode save|load|auto --cuda-graph-archive-dir DIR``, the
``cgreuse`` package's ``libcgreuse_hook.so`` preloaded (``LD_PRELOAD``; cgreuse/README.md). Before
its first device allocation, the process chooses the window it allocates in: the other one than
the published archive's SAVE did (the archive's ``<stage>/WINDOW`` file names it), so that a LOAD
maps the archive's addresses there.

``auto`` is a graph cache: a job LOADs the archive when it matches the job, and otherwise warms up,
captures and SAVEs it (into its own window), so the next job of the run starts without warmup.

The archive directory DIR holds, per stage, the archive of each SAVE in a directory of its own,
``<stage>.<tag>`` (the job's id and a random part, the same on every rank), and ``<stage>``, a
link to the published one. Every rank writes its part into ``<stage>.<tag>.tmp/rank<r>``. Once
every rank has finished it (the derived state decided, the audit done), the ranks agree, and rank
0 renames the directory to ``<stage>.<tag>`` and switches the link to it in one rename; the
archive it replaces is deleted. A LOAD reads the link once, on rank 0 for all ranks, and then
only that archive: two jobs that save the same stage at once publish one after the other, and no
LOAD mixes their ranks. DIR, and everything LOAD reads in it, must belong to the job's user and be
writable by no one else; otherwise the job runs without persistence (with
cuda_graph_persist_strict: it stops), or refuses that archive. SAVE makes what it writes readable
by its owner only. Each rank's meta.json has its size and CRC-32 in meta.json.crc32.
"""

import contextlib
import fnmatch
import functools
import json
import logging
import math
import os
import re
import shutil
import socket
import sys
import threading
import time
import types
import weakref
import zlib
from typing import NamedTuple, Optional

import torch

from megatron.core.full_cuda_graph_persist import (
    EAGER_GROW_TARGETS,
    EAGER_INIT_TARGETS,
    EagerInitRecorder,
    PersistError,
    apply_eager_init_recipe,
    count_tensors,
    eager_init_recipe_problems,
    env_info,
    fingerprint_matches,
    flatten_struct,
    named_generator_states,
    named_tensor_storages,
    select_fingerprint_fields,
    unflatten_struct,
)
from megatron.core.rerun_state_machine import get_rerun_state_machine

logger = logging.getLogger("megatron.core.full_cuda_graph_persist")

# SAVE with CGREUSE_AUDIT=1 at process start: the eager-access audit watches this many training
# iterations after the capture (MCORE_FULLCG_AUDIT_ITERS); with MCORE_FULLCG_AUDIT_STRICT=1 an
# archive with hits is withdrawn (LOAD then refuses it).
ENV_AUDIT_ITERS = "MCORE_FULLCG_AUDIT_ITERS"
ENV_AUDIT_STRICT = "MCORE_FULLCG_AUDIT_STRICT"
# Derived state: storages no checkpoint restores (not in the model's state dict, not held by the
# optimizer, which owns its master weights, moments and grad scaler), up to DERIVED_MAX bytes. SAVE
# keeps their bytes, and watches them for MCORE_FULLCG_DERIVED_SAMPLES iterations after the
# capture. LOAD restores SAVE's bytes into one only by policy: a name that DERIVED_CACHES or
# MCORE_FULLCG_DERIVED_CACHES (fnmatch patterns, comma separated) declares a cache warmup built,
# and that stayed unchanged after the capture. MCORE_FULLCG_DERIVED_STATE declares names training
# state (LOAD keeps its own value, as a native restart would). A storage that warmup changed, that
# then stayed unchanged in every sample, and that no policy names may be a cache LOAD would lack,
# or state that changes rarely: SAVE withdraws the archive and names it
# (MCORE_FULLCG_DERIVED_UNDECLARED=keep: keep the archive, LOAD keeps its own value).
DERIVED_MAX = 64 << 20
# Rotary embeddings' cos / sin caches, rebuilt in place on the first forward pass (YaRN). ("[["
# is fnmatch's literal "[".)
DERIVED_CACHES = (
    "*.rotary_pos_emb._buffers[[]cos_cached]",
    "*.rotary_pos_emb._buffers[[]sin_cached]",
)
# MoE's aux-loss scale: forward_step sets it inside the captured region, so every replay writes
# it before the backward pass reads it.
DERIVED_STATE = ("MoEAuxLossAutoScaler.main_loss_backward_scale",)
ENV_DERIVED_SAMPLES = "MCORE_FULLCG_DERIVED_SAMPLES"
# NCCL's choices (cgreuse's tuner plugin): a LOAD whose NCCL units did not make the saved choices
# (another algorithm or protocol, other kernels) sums in another order. With
# MCORE_FULLCG_NCCL_STRICT=1 (default in deterministic mode) every rank then gives the LOAD up and
# captures natively; otherwise it warns.
ENV_NCCL_STRICT = "MCORE_FULLCG_NCCL_STRICT"
# Library memory (HybridEP's buffers) up to this size per range is saved and restored at LOAD (its
# flags and counters); larger ranges are taken as scratch (token buffers).
LIBRARY_CONTENT_MAX = 256 << 20
# The fault marker: each rank of a LOAD writes one of its own (LOADING.<random part>) into its
# archive directory before LOAD builds anything, and removes it once the first training step has
# passed the first-step check (another stage: once its first replay has finished; a training loop
# that reports no steps: at the second replay). A LOAD that faults, hangs or fails the check leaves
# it, and every later LOAD of that archive refuses while any marker is there, also one that cannot
# be read (the graph cache then captures and saves anew). Another job's LOAD of the same archive
# removes only its own marker.
MARKER = "LOADING"
# What jobs leave in the archive directory (unpublished SAVEs, unlinked archives, deletions cut
# short) is deleted by the next job that publishes there, once it is this old (seconds).
LEFTOVER_AGE = 24 * 3600
# The first-step check. A job that saves a checkpoint of iteration N writes
# the loss and grad norm of its next step into <save>/fullcg_steps/iter_<N>.json. A job that
# resumes from that checkpoint and LOADs compares its first step with them: bit for bit in
# deterministic mode, else within a relative tolerance: FIRST_STEP_RTOL_GRAD_NORM for the grad
# norm, FIRST_STEP_RTOL_LOSSES for the losses, or MCORE_FULLCG_FIRST_STEP_RTOL for every value
# when set (also in deterministic mode). Without such a file, the step must be finite. A failure
# keeps the marker, naming the difference, and stops the job.
STEPS_DIR = "fullcg_steps"
ENV_FIRST_STEP_RTOL = "MCORE_FULLCG_FIRST_STEP_RTOL"
# The defaults come from runs without deterministic mode (Qwen3-8B, and a DeepSeek-V4 proxy with
# HybridEP and MXFP8, on up to 8 GPUs): ten times the largest relative difference between the first
# step of a native run resumed from a checkpoint and the step the saving job ran, rounded up to a
# power of ten. The losses come from the forward pass alone, which varies much less from run to run
# than the backward.
FIRST_STEP_RTOL_GRAD_NORM = 1e-2
FIRST_STEP_RTOL_LOSSES = 1e-3


class _StageEntry(NamedTuple):
    """What SAVE notes at a stage's entry, before its warmup."""

    refs: dict  # {name: (weak reference to the storage, address, nbytes)} of the state
    owned: set  # the names of the storages a checkpoint restores
    digests: dict  # {name: digest} of the small storages that no checkpoint restores


class _LoadedGraph:
    """What FullCudaGraphWrapper replays in place of a captured torch.cuda.CUDAGraph. After the
    first replay has finished on the GPU, ``after_first`` runs; before the second, ``before_second``
    (the fault marker's two exits)."""

    def __init__(self, loaded, after_first, before_second):
        self.loaded = loaded
        self.after_first, self.before_second = after_first, before_second

    def replay(self):
        """Replay the LOADed graph, with the fault marker's exits around the first replays."""
        if self.after_first is None and self.before_second is not None:
            self.before_second()
            self.before_second = None
        self.loaded.replay()
        if self.after_first is not None:
            torch.cuda.synchronize()  # a fault in the first replay ends the process here
            self.after_first()
            self.after_first = None

    def reset(self):
        """Drop the graph, as ``torch.cuda.CUDAGraph.reset`` does. The persistence object has
        released its memory already (``on_reset``), which the wrapper calls first."""
        self.loaded = None
        self.after_first = self.before_second = None


class CgreusePersistence:
    """Persistence on the cgreuse runtime: what full_cuda_graph.py and training.py call."""

    def __init__(self, args=None):
        self.mode = getattr(args, "cuda_graph_persist_mode", "none") or "none"
        self.auto = self.mode == "auto"
        if self.auto:
            self.mode = "load"  # becomes "save" if the archive does not match
        self.archive = getattr(args, "cuda_graph_archive_dir", None)
        self.enabled = self.mode in ("save", "load") and bool(self.archive)
        # Configurations whose memory the runtime does not rebuild run without persistence.
        self._refused = _unsupported(args) if self.enabled else None
        self.enabled = self.enabled and not self._refused
        self.strict = bool(getattr(args, "cuda_graph_persist_strict", False))
        self.deterministic = bool(getattr(args, "deterministic_mode", False))
        self._arg_fields = select_fingerprint_fields(vars(args)) if args is not None else {}
        self._microbatches = {}  # stage -> the number of microbatches its calls run
        self._roots = {}
        self._entry = {}  # stage -> what SAVE noted at its entry, before warmup (_StageEntry)
        self._pending = {}  # stage -> (dir, meta, {name: (digest before, at SAVE)}, samples, state)
        self._preflights = {}  # stage -> (why LOAD must refuse or None, meta.json) (LOAD)
        self._journals = {}  # stage -> journal Recorder (SAVE) or Applier (LOAD)
        # stage -> why every rank gave its LOAD up after mapping, or never LOADs it (LOAD)
        self._given_up = {}
        self._loaded = {}  # stage -> its LOADed graph (cgreuse.Loaded), until a reset (LOAD)
        self._owner = None  # the stage whose LOAD holds this process (library objects, mappings)
        self._library_files = {}  # stage -> {file: bytes} checked by the preflight (LOAD)
        self._recorder = None  # library constructor calls (EagerInitRecorder)
        self._library = {}  # stage -> None (replayed and checked) or why LOAD must refuse
        self._captures = {}  # id(graph) -> what capture_context() saw
        self._audits = {}  # stage -> iterations the running audit has seen
        self._marked = {}  # stage -> why an earlier LOAD's marker forbids LOAD, or None
        self._marker = f"{MARKER}.{os.urandom(6).hex()}"  # this process's fault marker
        # stage -> its directory in the archive directory: the archive LOAD reads (all ranks the
        # same), or the one this job's SAVE writes and then publishes
        self._dirs = {}
        self._done = {}  # stage -> whether this rank's part of its SAVE is complete (to publish)
        self._save_failed = set()  # stages whose SAVE failed on this rank (withdrawn on all)
        # The first-step check: the checkpoint the job resumed from (its directory), the one whose
        # next step this job writes as its reference ((iteration, directory)), and the LOADed
        # stage whose first step awaits the check.
        self._load_dir = getattr(args, "load", None)
        self._reference = None
        self._unchecked = None
        self.timings = {}

    # ---------------------------------------------------------------- small things
    def record_timing(self, stage: str, key: str, seconds: float):
        """Note and log how long a persistence step of `stage` took."""
        self.timings.setdefault(stage, {})[key] = seconds
        logger.info("[fullcg-timing] %s %s %.3f s", stage, key, seconds)

    def _rank(self) -> int:
        dist = torch.distributed
        return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

    def stage_dir(self, stage: str) -> str:
        """This rank's directory in the archive of `stage`."""
        return os.path.join(self.archive, self._dirs[stage], f"rank{self._rank()}")

    def _broadcast(self, text: str) -> str:
        """Rank 0's `text` (at most 255 bytes of UTF-8), on every rank."""
        dist = torch.distributed
        if not (dist.is_available() and dist.is_initialized()):
            return text
        data = text.encode()[:255]
        t = torch.zeros(256, dtype=torch.uint8, device="cuda")
        t[: len(data)] = torch.tensor(list(data), dtype=torch.uint8)
        dist.broadcast(t, 0)
        return bytes(t.tolist()).rstrip(b"\0").decode()

    def _published(self, stage: str) -> Optional[str]:
        """The directory of the published archive of `stage` (what the link ``<stage>`` names) as
        rank 0 reads it, on every rank: the ranks LOAD the same archive even while another job
        publishes a newer one. None when there is none."""
        name = ""
        if self._rank() == 0:
            with contextlib.suppress(OSError):
                name = os.readlink(os.path.join(self.archive, stage))
        name = self._broadcast(name)
        return name if _archive_name(stage, name) else None

    def _new_dir(self, stage: str) -> str:
        """The directory this job's SAVE of `stage` writes: ``<stage>.<tag>.tmp``, the tag being
        the job's id and a random part, the same on every rank."""
        job = re.sub(r"[^A-Za-z0-9_]", "", os.environ.get("SLURM_JOB_ID", "")) or "job"
        return f"{stage}.{job}-{self._broadcast(os.urandom(6).hex())}.tmp"

    def _all_ranks_agree(self, ok: bool) -> bool:
        dist = torch.distributed
        if not (dist.is_available() and dist.is_initialized()):
            return ok
        flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device="cuda")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item())

    def _earlier_load_failed(self, stage: str) -> Optional[str]:
        """Why this stage's archive must not be LOADed: an earlier LOAD of it left its marker on
        some rank (it faulted, hung or was killed before its first step passed its check, or
        failed the check), or a marker there cannot be read. All ranks agree; None when no rank
        has a marker."""
        if stage not in self._marked:
            mine = None
            if self._dirs.get(stage):
                try:
                    adir = self.stage_dir(stage)
                    names = sorted(n for n in os.listdir(adir) if n.split(".")[0] == MARKER)
                    if names:
                        with open(os.path.join(adir, names[0]), "rb") as f:
                            mine = f.read(400).decode(errors="replace").strip() or "a marker"
                except FileNotFoundError:
                    pass  # no rank directory: the preflight refuses the archive
                except OSError as e:
                    mine = f"a marker that cannot be read: {e.strerror or e}"
            ok = self._all_ranks_agree(mine is None)
            self._marked[stage] = (
                None
                if ok
                else (
                    "an earlier LOAD of this archive did not pass its first step "
                    f"({mine or 'on another rank'})"
                )
            )
        return self._marked[stage]

    def _mark(self, stage: str, why: str = ""):
        from cgreuse import write_file

        try:
            write_file(
                os.path.join(self.stage_dir(stage), self._marker),
                f"job {os.environ.get('SLURM_JOB_ID', '-')}, host {socket.gethostname()}, "
                f"pid {os.getpid()}, {time.strftime('%Y-%m-%d %H:%M:%S')}"
                f"{': ' + why if why else ''}\n".encode(),
            )
        except OSError as e:  # the archive was replaced since the checks: nothing LOADs it again
            logger.warning("[fullcg-persist] no fault marker for %s: %s", stage, e)

    def _unmark(self, stage: str):
        """Remove this process's marker of `stage` (another LOAD's stays)."""
        if self._dirs.get(stage):
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(self.stage_dir(stage), self._marker))

    def fingerprint_fields(self) -> dict:
        """What decides whether an archive matches this job: arguments, software versions, GPU
        and code (env_info()), runtime. Environment variables are not part of it."""
        fields = dict(self._arg_fields)
        fields.update(env_info())
        fields["runtime"] = "cgreuse"
        return fields

    def set_named_roots(self, **roots):
        """Objects that own state the graph uses (model chunks, optimizer), by name."""
        self._roots.update({k: v for k, v in roots.items() if v is not None})

    def set_microbatches(self, stage: str, num_microbatches: int):
        """The number of microbatches this call of `stage` runs. A graph reads the static buffers
        of as many microbatches as it was captured with, so SAVE records the number and LOAD
        refuses an archive of another one (with a batch size ramp-up, a job that resumes at
        another number captures anew, as a native one does)."""
        self._microbatches[stage] = int(num_microbatches)

    def _chunks(self) -> list:
        """The model chunks."""
        model = self._roots.get("model")
        return list(model) if isinstance(model, (list, tuple)) else [model] if model else []

    def _model_config(self):
        """The model's config, or None."""
        try:
            from megatron.core.utils import get_model_config

            return get_model_config(self._chunks()[0])
        except Exception:  # noqa: BLE001 - no model, or core without a model config
            return None

    def _state(self) -> dict:
        """{name: storage} of every device storage reachable from the named roots, in a fixed
        order (a storage reachable from several roots is named after the first)."""
        roots = {}
        model = self._roots.get("model")
        if model is not None:
            roots["model"] = model
            config = self._model_config()
            if config is not None:
                roots["config"] = config
        for key in sorted(self._roots):
            roots.setdefault(key, self._roots[key])
        moe_utils = sys.modules.get("megatron.core.transformer.moe.moe_utils")
        if moe_utils is not None and hasattr(moe_utils, "MoEAuxLossAutoScaler"):
            roots["MoEAuxLossAutoScaler"] = moe_utils.MoEAuxLossAutoScaler
        # megatron.core's module-level state (the journal's roots): a tensor that the graph uses
        # and that a module global holds is bound by name like the model's.
        from megatron.core.full_cuda_graph_journal import roots as journal_roots

        for name, mod in journal_roots(None).items():
            roots[name] = {
                k: v
                for k, v in vars(mod).items()
                if not k.startswith("__") and not callable(v) and not isinstance(v, type(sys))
            }
        keep = []
        # No depth limit, as the journal's walk has none: every storage its references find is
        # named (a limit cuts off what is first reached by a long path, and a shorter path to it
        # is then skipped).
        named = named_tensor_storages(roots, keep=keep, dtensor_local=True)
        return {name: storage for (name, _), storage in zip(named.values(), keep)}

    # ---------------------------------------------------------------- the call sites
    def early_init(self):
        """Before the process's first device allocation (Megatron calls this ahead of NCCL's
        init), so that the launch only preloads the hook: the window this process allocates in,
        the one the published archive of training was not saved in (window 0 without one; a
        LOAD must map the archive's addresses in the other window), and the hook offered to NCCL
        as its tuner. hook.require() reports a window that an earlier allocation fixed."""
        if self._refused:
            return
        from cgreuse import hook

        saved = None
        if self.archive:
            with (
                contextlib.suppress(OSError, ValueError),
                open(os.path.join(self.archive, "training", "WINDOW")) as f,
            ):
                saved = int(f.read())
        hook.choose_window(1 - saved if saved in (0, 1) else 0)

    def _install_library_placement(self):
        """Library constructors (HybridEP's and DeepEP's buffers, which they make through the
        driver and share with their peers) run with library placement, so that their memory, and
        the peers' memory they map, lands at the same addresses in every process that replays the
        same calls; EagerInitRecorder (full_cuda_graph_persist.py) records the calls for LOAD."""
        from cgreuse import hook

        self._recorder = EagerInitRecorder()
        self._recorder.install()

        def placed(fn):
            def wrapper(*args, **kwargs):
                with hook.library_placement():
                    return fn(*args, **kwargs)

            # a replay (apply_eager_init_recipe) calls the original, inside its own placement
            wrapper.__wrapped__ = getattr(fn, "__wrapped__", fn)
            return wrapper

        for mod_name, fn_name, _ in EAGER_INIT_TARGETS:
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, fn_name):
                setattr(mod, fn_name, placed(getattr(mod, fn_name)))
        for cls_mod, cls_name, method, *_ in EAGER_GROW_TARGETS:
            cls = getattr(sys.modules.get(cls_mod), cls_name, None)
            if cls is not None and method in cls.__dict__:
                setattr(cls, method, placed(cls.__dict__[method]))

    def after_comm_init(self):
        """Once the process groups exist: the checks that all ranks agree on (the hook, the
        archive directory)."""
        if self._refused:
            if self.strict:
                raise PersistError(f"persistence cannot run this job: {self._refused}")
            logger.error("[fullcg-persist] persistence is off for this job: %s", self._refused)
            return
        import cgreuse
        from cgreuse import hook

        hook.require()
        # The archive directory must belong to the job's user, and no one else may write it
        # (they could put an archive there for this job to LOAD); else the job runs without
        # persistence. A SAVE makes it (rank 0); one that does not exist is no archive to LOAD.
        why = None
        if self.enabled and self._rank() == 0:
            try:
                if self.mode == "save" or self.auto:
                    cgreuse.make_dirs(self.archive)
                cgreuse.owned_dir(self.archive)
            except FileNotFoundError:
                pass
            except OSError as e:
                why = str(e)
        if not self._all_ranks_agree(why is None):
            why = why or "rank 0 refused it"
            why = f"the archive directory {self.archive} cannot be used ({why})"
            if self.strict:
                raise PersistError(f"persistence cannot run this job: {why}")
            self.enabled = False
            logger.error("[fullcg-persist] persistence is off for this job: %s", why)
            return
        self._install_library_placement()
        logger.info(
            "[fullcg-persist] cgreuse runtime, mode %s, allocations in window %d, archive %s",
            self.mode,
            hook.window(),
            self.archive,
        )

    def _preflight(self, stage: str):
        """(why this stage's archive must not be LOADed, its meta.json), found before anything is
        replayed or mapped (_archive_problem), and an earlier LOAD's fault marker. An exception
        counts as a reason. All ranks agree (why is None on every rank, or on none), and they must
        have as many library constructor calls to replay; computed once per stage."""
        if stage in self._preflights:
            return self._preflights[stage]
        t0 = time.perf_counter()
        self._dirs[stage] = self._published(stage)  # a collective
        why = self._earlier_load_failed(stage)  # a collective of its own
        meta, n_calls = None, 0
        if why is None:
            # Nothing that reads the archive may raise past here: a rank that left before the
            # agreement below would strand the others in it.
            try:
                adir, meta = self._read_meta(stage)
                why = self._archive_problem(stage, adir, meta)
                n_calls = len((meta.get("eager_init") or {}).get("calls") or [])
            except FileNotFoundError as e:
                why = str(e)
            except Exception as e:  # noqa: BLE001 - a damaged archive is a refusal
                why = f"the archive could not be checked: {e!r}"[:400]
        ok = why is None
        dist = torch.distributed
        if dist.is_available() and dist.is_initialized():
            t = torch.tensor([1 if ok else 0, n_calls, -n_calls], dtype=torch.int64, device="cuda")
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            if ok and int(t[1]) != -int(t[2]):
                why = "library constructors differ between ranks"
            elif ok and int(t[0]) == 0:
                why = "another rank refused"
        if why is not None:
            self._library_files.pop(stage, None)
        self._preflights[stage] = (why, meta)
        self.record_timing(stage, "preflight", time.perf_counter() - t0)
        return self._preflights[stage]

    def _read_meta(self, stage: str):
        """(directory, meta.json) of this rank's part of the published archive of `stage`, whose
        directories and files must be the job's user's and writable by no one else."""
        import cgreuse

        if self._dirs[stage] is None:
            raise FileNotFoundError(f"no published archive of {stage} in {self.archive}")
        adir = self.stage_dir(stage)
        cgreuse.owned_dir(self.archive)
        cgreuse.owned_dir(os.path.dirname(adir))
        data = cgreuse.read_owned(os.path.join(adir, "meta.json"))
        if cgreuse.read_owned(os.path.join(adir, "meta.json.crc32")) != _digest_line(data):
            raise ValueError(
                "meta.json is damaged: its size or CRC-32 differs from meta.json.crc32"
            )
        meta = json.loads(data)
        if not isinstance(meta, dict):
            raise ValueError(f"meta.json holds a {type(meta).__name__}, not an object")
        return adir, meta

    def _archive_problem(self, stage: str, adir: str, meta: dict) -> Optional[str]:
        """The first reason this process must not LOAD the archive `adir` of `stage`, or None:
        the configuration matches (fingerprint), so does the number of microbatches, the library
        recipe was recorded without errors and calls only declared constructors, its library
        memory's files are whole, every path the journal writes to or refers to exists here,
        NCCL's choices can be made, and the runtime's own checks pass (state, files, memory).
        Keeps the journal and the library files for LOAD."""
        import cgreuse
        from megatron.core.full_cuda_graph_journal import Applier

        diffs = fingerprint_matches(meta["fingerprint"], self.fingerprint_fields())
        if diffs:
            return "the configuration differs: " + "; ".join(diffs[:6])
        captured, now = meta.get("num_microbatches"), self._microbatches.get(stage)
        if captured != now:
            return f"the graph was captured with {captured} microbatches, this step runs {now}"
        try:
            for rec in meta.get("validations", []):
                _validation_from(rec, None, get_rerun_state_machine())
        except (PersistError, KeyError, TypeError) as e:
            return f"the graph's result checks cannot be rebuilt here: {e}"
        recipe = meta.get("eager_init") or {}
        if recipe.get("errors"):
            return f"library constructors were not recorded: {recipe['errors'][:2]}"
        bad = eager_init_recipe_problems(recipe)  # only the declared constructors
        if bad:
            return f"the library recipe cannot be replayed: {bad[:2]}"
        state = self._state()
        applier = Applier(_read_journal(adir, meta.get("journal")), self._roots.get("model"), state)
        self._journals[stage] = applier
        problems = applier.check()
        if problems:
            return f"the journal does not fit this process: {problems[:3]}"
        files, bad = _read_library(adir, meta.get("library", []))
        self._library_files[stage] = files
        if bad:
            return f"{len(bad)} library files damaged or missing, e.g. {bad[0]}"
        if self._nccl_strict():
            # NCCL's choices can be made only if SAVE noted them and NCCL loaded the tuner here.
            summary = meta.get("summary") or {}
            if summary.get("nccl_units_without_choices"):
                n = summary["nccl_units_without_choices"]
                return f"SAVE noted no NCCL choices for {n} units (its tuner was not active)"
            if summary.get("nccl_choices") and not cgreuse.hook.nccl_tuner_inits():
                return "NCCL did not load cgreuse's tuner here (NCCL_TUNER_PLUGIN)"
        # Before the library replay: the library memory the graph names is checked after it.
        problems = cgreuse.check(
            os.path.join(adir, "graph"),
            state=state,
            generators=named_generator_states(),
            restore=meta.get("derived_restore", ()),
            library=False,
        )
        return "; ".join(problems[:3]) if problems else None

    def apply_eager_init(self, stage: str):
        """LOAD: once the archive passed the preflight on every rank, replay its library
        constructors with library placement, before the stage's first step; check that their
        memory came back at the archived addresses, and restore the local library memory's bytes
        (flags and counters warmup advanced). Every rank takes part (the constructors exchange
        handles): ranks agree on the preflight before any replays, and on the replay before any
        restores or returns."""
        if self.mode != "load" or stage in self._library or self._held_by_another(stage):
            return
        import cgreuse
        from cgreuse import hook

        why, meta = self._preflight(stage)
        if why is not None:
            self._library[stage] = why
            return
        calls = (meta.get("eager_init") or {}).get("calls") or []
        self._library[stage] = None
        if not calls:
            return
        t0 = time.perf_counter()
        self._owner = stage  # its library objects: no other stage replays or maps from here on
        self._mark(stage)  # from here on, a fault is this archive's
        error = None
        try:
            with hook.library_placement():
                apply_eager_init_recipe({"calls": calls})
        except Exception as e:  # noqa: BLE001 - agreed below, so that no rank waits alone
            error = f"replaying the library constructors failed: {e!r}"[:400]
        if self._recorder is not None:
            self._recorder.calls = list(calls)  # a later SAVE of this process lists them too
        if error is None:
            live = {(b, size) for b, size, _ in hook.library_ranges()}
            lost = [r for r in meta.get("library", []) if (r["base"], r["size"]) not in live]
            if lost:
                error = (
                    f"{len(lost)} library ranges not rebuilt at their addresses "
                    f"(first 0x{lost[0]['base']:x})"
                )
        if not self._all_ranks_agree(error is None):
            self._library[stage] = error or "another rank's library replay failed"
            self._library_files.pop(stage, None)
            self._unmark(stage)  # refused: the graph will not run
            logger.warning(
                "[fullcg-persist] LOAD of %s refused after the library replay: %s "
                "(the replayed constructors' objects stay)",
                stage,
                self._library[stage],
            )
            return
        # Local ranges (kinds 0 and 1) only: a peer's memory (kind 2) is on its GPU, and its owner
        # restores it.
        poison = os.environ.get("CGREUSE_POISON")  # a test: also the local ranges not restored
        files = self._library_files.pop(stage, {})
        for r in meta.get("library", []):
            if r["kind"] not in (0, 1):
                continue  # another GPU's memory: no tensor of this device can view it
            memory = cgreuse.ext().tensor_at(r["base"], [r["size"]], [1], torch.uint8)
            if "file" in r:
                memory.copy_(torch.frombuffer(bytearray(files[r["file"]]), dtype=torch.uint8))
            elif poison:
                memory.fill_(int(poison, 0))
        torch.cuda.synchronize()
        if torch.distributed.is_initialized():
            # every rank's library memory is restored before any graph runs
            torch.distributed.barrier()
        self.record_timing(stage, "library_replay", time.perf_counter() - t0)
        logger.info(
            "[fullcg-persist] LOAD %s: %d library constructor calls replayed, %d ranges " "rebuilt",
            stage,
            len(calls),
            len(meta.get("library", [])),
        )

    def enter_stage(self, stage: str):
        """The start of a call of `stage`: SAVE notes the state before the stage's warmup."""
        # SAVE: the state as it is before the stage's warmup. A storage that warmup makes or puts
        # in place of another (a cache built on the first forward) is not there in a LOAD process,
        # which skips warmup: the graph's view of it is saved by content instead.
        self._note_stage_entry(stage)

    def _journal_stop(self) -> list:
        """Objects the journal does not enter: what a checkpoint restores (the optimizers, the RNG
        trackers) and persistence itself."""
        out = list(self._optimizers()) + [self]
        rng = sys.modules.get("megatron.core.tensor_parallel.random")
        tracker = getattr(rng, "_CUDA_RNG_STATE_TRACKER", None)
        if tracker is not None:
            out.append(tracker)
        return out

    def _note_stage_entry(self, stage: str):
        """SAVE, at the stage's entry: the journal's first snapshot, and the state as it is."""
        if self.mode == "save" and stage not in self._entry:
            from megatron.core.full_cuda_graph_journal import Recorder

            rec = Recorder(
                self._roots.get("model"),
                self._journal_stop(),
                replayed=[(m, attr) for m, _, attr in EAGER_INIT_TARGETS],
            )
            rec.begin()
            self._journals[stage] = rec
            state = self._state()
            owned = self._checkpoint_owned()
            self._entry[stage] = _StageEntry(
                refs=_storage_refs(state),
                owned={k for k, v in state.items() if int(v.data_ptr()) in owned},
                digests={
                    k: _digest(v)
                    for k, v in state.items()
                    if int(v.data_ptr()) not in owned and int(v.nbytes()) <= DERIVED_MAX
                },
            )

    def _held_by_another(self, stage: str) -> bool:
        """Whether another stage's LOAD holds this process: its replayed library objects, or the
        state it mapped. Every stage's archive names the same state at the same addresses, which
        the hook does not map twice, and a second library replay would make again objects the
        first stage still uses. Until stages share their mappings, a second stage warms up and
        captures natively (not saved: this process LOADed)."""
        if self._owner in (None, stage):
            return False
        if stage not in self._given_up:
            self._given_up[stage] = f"the {self._owner} stage's LOAD holds this process"
            logger.info(
                "[fullcg-persist] %s not LOADed: %s; capturing natively, not saved",
                stage,
                self._given_up[stage],
            )
        return True

    def _nccl_strict(self) -> bool:
        """Whether NCCL's choices must be made as at SAVE (default: in deterministic mode)."""
        return os.environ.get(ENV_NCCL_STRICT, "1" if self.deterministic else "0") == "1"

    def _optimizers(self) -> list:
        """The optimizers the training loop steps: the one given as a root, and the one behind the
        model config's grad_scale_func (Megatron's optimizer, or its ChainedOptimizer)."""
        out = [o for o in [self._roots.get("optimizer")] if o is not None]
        owner = getattr(getattr(self._model_config(), "grad_scale_func", None), "__self__", None)
        if owner is not None and all(owner is not o for o in out):
            out.append(owner)
        return out

    def _checkpoint_owned(self) -> set:
        """Addresses of the storages a checkpoint restores: the model's parameters and persistent
        buffers, and every storage the optimizer holds (master weights, moments, the grad
        scaler's state). Their values at LOAD come from the checkpoint and are never replaced.
        The modules are read directly, not through state_dict(), whose hooks change the model
        (MoE's router moves its expert bias to float32, Megatron-FSDP swaps parameters in)."""
        out = set()
        for chunk in self._chunks():
            for m in chunk.modules():
                held = list(m._parameters.values()) + [
                    t for k, t in m._buffers.items() if k not in m._non_persistent_buffers_set
                ]
                for t in held:
                    t = getattr(t, "_local_tensor", t)  # Megatron-FSDP's parameters are DTensors
                    if isinstance(t, torch.Tensor) and t.is_cuda:
                        out.add(int(t.untyped_storage().data_ptr()))
        optimizers = self._optimizers()
        if optimizers:
            # Through DTensors too: Megatron-FSDP's moments are DTensors, like its parameters.
            roots = {f"optimizer{i}": o for i, o in enumerate(optimizers)}
            out |= set(named_tensor_storages(roots, dtensor_local=True))
        return out

    def _workspaces(self) -> dict:
        """Memory that every replay writes before reading it, as its owner declares:
        the archive leaves out its bytes, and LOAD fills it with 0xff. Megatron-FSDP's unsharded
        parameter buckets: every use of one begins with an all-gather into the whole bucket
        (AllGatherPipeline.async_bucket_gather). The buckets of the modules that are not FSDP units
        (the embedding, the output layer) stay allocated from warmup on, outside the capture's
        pool; the units' are freed after each use, so the graph allocates them in its pool."""
        out = {}
        for c, chunk in enumerate(self._chunks()):
            for m in chunk.modules():
                buf = getattr(m, "param_and_grad_buffer", None)
                if buf is None or not hasattr(m, "all_gather_pipeline"):  # not Megatron-FSDP
                    continue
                for kind in ("weight_alloc", "transpose_weight_alloc"):
                    alloc = getattr(buf, kind, None)
                    # The fixed-pool allocators (double buffering) take buckets from Megatron-FSDP's
                    # global memory buffer, not covered here; their backup allocator's are.
                    for a in (alloc, getattr(alloc, "backup_allocator", None)):
                        for k, bucket in getattr(a, "buckets", {}).items():
                            out[f"model{c}.{kind}[{k}]"] = bucket.data
        return out

    def _sample_derived(self, stage: str):
        """SAVE, once per iteration after the capture: the derived state's digests, until enough
        samples are taken; then the archive's last step (_finalize)."""
        if stage not in self._pending:
            return
        adir, meta, digests, samples, state = self._pending[stage]
        samples.append({k: _digest(state[k]) for k, (a, b) in digests.items() if a != b})
        if len(samples) >= max(1, int(os.environ.get(ENV_DERIVED_SAMPLES, "2"))):
            self._finalize(stage)

    def _finalize(self, stage: str):
        """This rank's last step of the archive, after the derived state's samples (_complete()).
        An error here withdraws the archive like a failed SAVE: this rank still reaches
        _publish's agreement, with its part not done."""
        if stage not in self._pending:
            return
        adir, meta, digests, samples, _ = self._pending.pop(stage)
        self._done[stage] = False  # until meta.json is written
        if meta is None:  # this rank's SAVE failed
            return
        try:
            self._done[stage] = self._complete(stage, adir, meta, digests, samples)
        except Exception as e:  # noqa: BLE001 - withdrawn on every rank at _publish
            logger.error(
                "[fullcg-persist] archive of %s withdrawn on rank %d: completing it failed: %r",
                stage,
                self._rank(),
                e,
            )

    def _complete(self, stage, adir, meta, digests, samples) -> bool:
        """Which derived state LOAD restores (by policy, see DERIVED_CACHES); then meta.json, with
        its size and CRC-32 in meta.json.crc32, which completes this rank's part: True. Undeclared
        derived state that warmup changed and that then stayed constant withdraws the archive (it
        is never published): False."""

        def declared(name, env, builtin):
            pats = list(builtin) + [p for p in os.environ.get(env, "").split(",") if p.strip()]
            return any(fnmatch.fnmatchcase(name, p.strip()) for p in pats)

        changed = {k for k, (a, b) in digests.items() if a != b}
        constant = {
            k for k in changed if samples and all(x.get(k) == digests[k][1] for x in samples)
        }
        cache = {k for k in digests if declared(k, "MCORE_FULLCG_DERIVED_CACHES", DERIVED_CACHES)}
        kept = {k for k in digests if declared(k, "MCORE_FULLCG_DERIVED_STATE", DERIVED_STATE)}
        restore = sorted((constant & cache) - kept)
        suspects = sorted(changed - cache - kept if not samples else constant - cache - kept)
        unsteady = sorted((changed - constant) & cache)
        meta["derived_restore"] = restore
        meta["derived_kept"] = sorted(set(digests) - set(restore))
        meta["derived_suspects"] = suspects
        meta["derived_samples"] = len(samples)
        if unsteady:
            logger.warning(
                "[fullcg-persist] SAVE %s: %d storages declared caches changed after "
                "the capture; LOAD keeps its own values: %s",
                stage,
                len(unsteady),
                unsteady[:5],
            )
        import cgreuse

        cgreuse.keep_derived(os.path.join(adir, "graph"), restore)  # the others' bytes are unused
        if meta.get("journal_problems"):
            logger.error(
                "[fullcg-persist] archive of %s withdrawn on rank %d: the journal cannot carry %d "
                "values warmup made (LOAD would lack them): %s. Name a path in "
                "MCORE_FULLCG_JOURNAL_IGNORE to leave it out on purpose",
                stage,
                self._rank(),
                len(meta["journal_problems"]),
                meta["journal_problems"],
            )
            return False
        if suspects and os.environ.get("MCORE_FULLCG_DERIVED_UNDECLARED", "refuse") != "keep":
            logger.error(
                "[fullcg-persist] archive of %s withdrawn on rank %d: %d storages that no "
                "checkpoint restores were changed by warmup and then stayed unchanged for %d "
                "iterations, and no policy says whether they are caches warmup built (LOAD would "
                "restore them) or training state (LOAD keeps its own): %s. Name them in "
                "MCORE_FULLCG_DERIVED_CACHES or MCORE_FULLCG_DERIVED_STATE (fnmatch patterns, "
                "comma separated)",
                stage,
                self._rank(),
                len(suspects),
                len(samples),
                suspects[:8],
            )
            return False
        data = json.dumps(meta, indent=1, default=repr).encode()
        cgreuse.write_file(os.path.join(adir, "meta.json"), data)
        cgreuse.write_file(os.path.join(adir, "meta.json.crc32"), _digest_line(data))
        logger.info(
            "[fullcg-persist] archive of %s complete on rank %d: %d derived storages "
            "restored at LOAD (caches warmup built), %d kept as training state",
            stage,
            self._rank(),
            len(restore),
            len(meta["derived_kept"]),
        )
        return True

    def _publish(self, stage: str):
        """Publish this job's archive of `stage` once every rank has finished its part (meta.json
        written, the audit done). The ranks agree, then rank 0 renames the
        directory ``<stage>.<tag>.tmp`` to ``<stage>.<tag>`` and switches the link ``<stage>`` to
        it, in one rename; the archive the link named before is deleted. An archive that some rank
        withdrew is deleted instead."""
        if stage not in self._done or stage in self._pending or stage in self._audits:
            return
        ok = self._all_ranks_agree(self._done.pop(stage))
        tmp = self._dirs[stage]
        name = tmp.removesuffix(".tmp")
        if self._rank() == 0 and not ok:
            self._discard(tmp)
            logger.error("[fullcg-persist] archive of %s withdrawn and deleted (%s)", stage, tmp)
        elif self._rank() == 0:
            import cgreuse
            from cgreuse import hook

            root, link = self.archive, os.path.join(self.archive, stage)
            try:
                cgreuse.write_file(os.path.join(root, tmp, "WINDOW"), f"{hook.window()}\n".encode())
                os.rename(os.path.join(root, tmp), os.path.join(root, name))
                old = os.readlink(link) if os.path.islink(link) else None
                os.symlink(name, os.path.join(root, f".{name}.link"))
                os.replace(os.path.join(root, f".{name}.link"), link)
                if old != name and _archive_name(stage, old):  # a link elsewhere: left alone
                    self._discard(old)
                logger.info(
                    "[fullcg-persist] archive of %s published: %s (replaced: %s)", stage, name, old
                )
                self._sweep()
            except OSError as e:
                logger.error("[fullcg-persist] archive of %s not published: %s", stage, e)
        self._dirs[stage] = name if ok else None

    def _discard(self, name: str):
        """Delete the directory `name` of the archive directory, in the background (it can be
        large); renamed first to a hidden name, so that what an interrupted deletion leaves looks
        like no archive."""
        trash = os.path.join(self.archive, f".{name}.{os.urandom(4).hex()}.deleted")
        try:
            os.rename(os.path.join(self.archive, name), trash)
        except OSError as e:
            logger.warning("[fullcg-persist] %s not deleted: %s", name, e)
            return
        _delete_in_background(trash)

    def _sweep(self):
        """Rank 0, after it published: delete what earlier jobs left in the archive directory more
        than LEFTOVER_AGE ago: a SAVE's directory that was never published (its job
        died first), an archive that no link names (two jobs switched a link at once), a link
        being made, and deletions cut short."""
        root, cutoff = self.archive, time.time() - LEFTOVER_AGE
        with contextlib.suppress(OSError):
            names = os.listdir(root)
            linked = {
                os.readlink(os.path.join(root, n))
                for n in names
                if not n.startswith(".") and os.path.islink(os.path.join(root, n))
            }
            for n in names:
                path = os.path.join(root, n)
                left = (
                    re.fullmatch(r"\w+\.\w+-[0-9a-f]{12}(\.tmp)?", n)
                    and n not in linked
                    or re.fullmatch(r"\..+\.(link|deleted)", n)
                )
                if not left or os.lstat(path).st_mtime > cutoff:
                    continue
                if os.path.islink(path):
                    os.remove(path)
                elif n.endswith(".deleted"):
                    _delete_in_background(path)
                else:
                    self._discard(n)
                logger.info("[fullcg-persist] deleted %s, which an earlier job left in %s", n, root)

    def on_reset(self, stage: Optional[str]):
        """The wrapper drops the graph of `stage` (every stage if None), as the paged stash does
        when it overflows. SAVE's audit reports first. A LOADed graph gives its memory back,
        except what this process still uses (its moved state, and the allocations its results,
        static buffers and journal tensors lie in), and the stage is not LOADed again: it warms
        up and captures natively, not saved (this process LOADed)."""
        if self.mode == "save":
            self.finish_audit(stage)
        for st in [stage] if stage is not None else list(self._loaded):
            loaded = self._loaded.pop(st, None)
            if loaded is not None:
                loaded.release(keep_io=True)
                self._given_up[st] = "its graph was reset"
                logger.info(
                    "[fullcg-persist] %s: the LOADed graph was reset and its memory "
                    "released (as at the end of training); a later step of the stage "
                    "would warm up and capture natively",
                    st,
                )

    # ---------------------------------------------------------------- the first-step check
    def on_checkpoint(self, iteration: int, save_dir: Optional[str]):
        """Megatron's training loop saved a checkpoint of `iteration` into `save_dir`: the next
        step's loss and grad norm are written next to it, as its reference. One written for an
        earlier save of that iteration is deleted now, so a reference always belongs to the
        checkpoint saved last."""
        if save_dir:
            self._reference = (int(iteration), save_dir)
            if self._writes_references():
                with contextlib.suppress(FileNotFoundError):
                    os.remove(_reference_path(save_dir, int(iteration)))

    def reference_pending(self, iteration: int) -> bool:
        """Whether the step after the checkpoint of `iteration` is still to write its reference."""
        return self._reference is not None and self._reference[0] == int(iteration)

    def after_step(self, iteration: int, losses: Optional[dict], grad_norm):
        """Megatron's training loop, after each step (`iteration` steps done; the losses as
        reduced on the last pipeline stage, empty elsewhere): the step after a checkpoint is
        written as its reference, and the first step of a LOADed graph is checked."""
        ref, stage = self._reference, self._unchecked
        writes = ref is not None and iteration == ref[0] + 1
        if not writes and stage is None:
            return
        values = {k: _number(v) for k, v in [("grad norm", grad_norm), *(losses or {}).items()]}
        if writes:
            self._reference = None
            self._write_reference(ref[1], ref[0], values)
        if stage is not None:
            self._unchecked = None
            self._check_first_step(stage, iteration, values)

    def _writes_references(self) -> bool:
        """The last rank writes the references: on the last pipeline stage, it has the losses
        as well as the grad norm."""
        dist = torch.distributed
        return not dist.is_initialized() or self._rank() == dist.get_world_size() - 1

    def _write_reference(self, save_dir: str, iteration: int, values: dict):
        """<save_dir>/fullcg_steps/iter_<iteration>.json, by the last rank."""
        if not self._writes_references():
            return
        if not all(v is not None and math.isfinite(v) for v in values.values()):
            return  # a skipped or diverged step is no reference
        path = _reference_path(save_dir, iteration)
        rec = {
            "iteration": iteration + 1,
            "values": values,
            "deterministic": self.deterministic,
            "job": os.environ.get("SLURM_JOB_ID", ""),
        }
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(f"{path}.{os.getpid()}.tmp", "w") as f:
                json.dump(rec, f)
            os.replace(f"{path}.{os.getpid()}.tmp", path)
        except OSError as e:
            logger.warning(
                "[fullcg-persist] the first-step reference %s was not written: %s", path, e
            )

    def _check_first_step(self, stage: str, iteration: int, values: dict):
        """The first step of the LOADed `stage` (`iteration`): finite, and as the job that saved
        the checkpoint ran it, if it wrote a reference. All ranks agree. On success the fault
        marker goes; otherwise it stays, naming the difference, and the job stops: its step may
        have changed the model wrongly, and the next start captures natively."""
        ref = None
        if self._load_dir:
            with contextlib.suppress(OSError, ValueError):
                with open(_reference_path(self._load_dir, iteration - 1)) as f:
                    ref = json.load(f)
            if not (
                isinstance(ref, dict)
                and ref.get("iteration") == iteration
                and isinstance(ref.get("values"), dict)
            ):
                ref = None
        rtol = os.environ.get(ENV_FIRST_STEP_RTOL)
        exact = rtol is None and self.deterministic and bool(ref and ref.get("deterministic"))
        why, diffs = None, {}
        for k, v in values.items():
            tol = (
                0.0
                if exact
                else (
                    float(rtol)
                    if rtol
                    else (FIRST_STEP_RTOL_GRAD_NORM if k == "grad norm" else FIRST_STEP_RTOL_LOSSES)
                )
            )
            r = _number(ref["values"].get(k)) if ref else None
            if v is not None and not math.isfinite(v):
                why = f"{k} is {v}"
            elif v is not None and r is not None:
                diffs[k] = 0.0 if v == r else abs(v - r) / max(abs(v), abs(r))
                if diffs[k] > tol:
                    why = (
                        f"{k} {v!r}, the reference {r!r} of job {ref.get('job') or '-'} "
                        f"(relative difference {diffs[k]:.2e}, tolerance {tol})"
                    )
            if why:
                break
        if self._all_ranks_agree(why is None):
            self._unmark(stage)
            logger.info(
                "[fullcg-persist] first-step check of %s passed (iteration %d): %s",
                stage,
                iteration,
                (
                    "no reference, finite"
                    if ref is None
                    else (
                        "bit for bit as the reference"
                        if exact
                        else "relative difference from the reference: "
                        + ", ".join(f"{k} {d:.2e}" for k, d in diffs.items())
                    )
                ),
            )
            return
        why = why or "another rank's first step differs"
        self._mark(stage, f"first-step check failed: {why}")
        raise PersistError(
            f"the first step after LOADing {stage} failed its check ({why}); the "
            "archive is marked bad, and the next start captures natively"
        )

    def _first_replayed(self, stage: str):
        if stage == "training":
            self._unchecked = stage  # the marker stays until after_step() checks the step
        else:
            self._unmark(stage)

    def _second_replay(self, stage: str):
        if self._unchecked == stage:  # the training loop reported no step: nothing to check
            self._unchecked = None
            self._unmark(stage)
            logger.warning(
                "[fullcg-persist] %s: no first-step check (the training loop reports " "no steps)",
                stage,
            )

    def audit_tick(self, stage: str):
        """SAVE, at every step after the capture (on every rank): the derived state's samples,
        the audit, and once both are done, the archive's publication."""
        self._sample_derived(stage)
        if stage in self._audits:
            self._audits[stage] += 1
            if self._audits[stage] > int(os.environ.get(ENV_AUDIT_ITERS, "2")):
                self.finish_audit(stage)
        self._publish(stage)

    def finish_audit(self, stage: Optional[str] = None):
        """Stop the eager-access audit and report: an eager kernel argument, copy, memset or NCCL
        buffer in graph memory that LOAD restores by content or leaves as scratch is state the
        archive misses (LOAD would let the eager code and the graph use different memory). Then
        publish the archive (at the end of training, or when the graph is reset, also one whose
        samples are not all taken)."""
        import cgreuse

        for st in [stage] if stage else list(self._pending):
            if st in self._pending:
                self._sample_derived(st)  # the state after the last iteration
            self._finalize(st)
        for st in [stage] if stage else list(self._audits):
            if self._audits.pop(st, None) is None:
                continue
            if st in self._save_failed:  # this rank's SAVE failed: it started no audit
                self._save_failed.discard(st)
                continue
            try:
                hits = cgreuse.audit_stop()
                seen = cgreuse.hook.audit_counts()
                adir = self.stage_dir(st)
                cgreuse.write_file(
                    os.path.join(adir, "audit.json"),
                    json.dumps({"seen": seen, "hits": hits}, indent=1).encode(),
                )
            except Exception as e:  # noqa: BLE001 - withdrawn on every rank at _publish
                self._done[st] = False
                logger.error(
                    "[fullcg-persist] archive of %s withdrawn on rank %d: its audit report "
                    "failed: %r",
                    st,
                    self._rank(),
                    e,
                )
                continue
            if not hits:
                logger.info(
                    "[fullcg-persist] audit of %s: no eager access to graph memory the "
                    "archive restores or leaves as scratch (it saw %s)",
                    st,
                    seen,
                )
                continue
            ops = sorted({h["operation"][:60] for h in hits})
            logger.warning(
                "[fullcg-persist] audit of %s: %d eager accesses to graph memory outside the state "
                "(%s); operations %s (it saw %s); first (operation, range, its bytes, argument, "
                "offset, count): %s",
                st,
                len(hits),
                os.path.join(adir, "audit.json"),
                ops[:8],
                seen,
                [
                    (
                        h["operation"][:40],
                        h["range"],
                        h["range_bytes"],
                        h["argument"],
                        h["offset"],
                        h["count"],
                    )
                    for h in hits[:6]
                ],
            )
            if os.environ.get(ENV_AUDIT_STRICT, "0") == "1":
                self._done[st] = False  # never published
                logger.error(
                    "[fullcg-persist] archive of %s withdrawn on rank %d", st, self._rank()
                )
        for st in [stage] if stage else list(self._done):
            self._publish(st)

    def new_graph(self):
        """A graph that SAVE can describe after its capture (``keep_graph=True``)."""
        return torch.cuda.CUDAGraph(keep_graph=True)

    def pool_after(self, graph):
        """The memory pool for a graph that the program captures after the full-iteration `graph`,
        to share its pool (the optimizer's gradient conversion, FullIterationGradCopy): a pool of
        its own. A LOADed graph has no PyTorch pool, since LOAD maps its memory outside the
        allocator; a SAVEd graph's pool is archive memory, and SAVE's audit would report the eager
        optimizer reading the gradients converted there. The conversion's results then take memory
        of their own instead of the graph's scratch."""
        return torch.cuda.graph_pool_handle()

    @contextlib.contextmanager
    def capture_context(self, cuda_graph, stream, pool, capture_error_mode="thread_local"):
        """torch.cuda.graph, plus what SAVE needs from the capture: the allocations it made (the
        graph's pool) and, before it ends, the RNG records of the registered generators."""
        from cgreuse import capture_rng, hook

        saving = self.mode == "save"
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = {b for b, _ in hook.allocations()} if saving else set()
        rng = []
        with torch.cuda.graph(
            cuda_graph, pool=pool, stream=stream, capture_error_mode=capture_error_mode
        ):
            yield
            if saving:
                rng = capture_rng(named_generator_states(), stream)
        if saving:
            pool_bases = [b for b, _ in hook.allocations() if b not in before]
            self._captures[id(cuda_graph)] = {"pool": pool_bases, "rng": rng}

    def save(
        self, stage: str, cuda_graph, result, static_buffers, generator_states: dict, validations=()
    ):
        """Archive the graph of `stage` just captured: `result` and `static_buffers` as the
        wrapper keeps them, and `validations`, the result checks the capture recorded (the rerun
        state machine's deferred validations), which LOAD rebuilds over the graph's memory."""
        import cgreuse

        if cgreuse.hook.other_window_mappings():
            # This process LOADed an archive (another stage's): state it moved lives in the other
            # window, so this graph would name both windows. It runs natively, unsaved; the next
            # fresh process captures and saves it.
            logger.warning(
                "[fullcg-persist] %s captured in a process that LOADed an archive: "
                "not saved (a fresh process will save it)",
                stage,
            )
            self._captures.pop(id(cuda_graph), None)
            return

        t0 = time.perf_counter()
        cap = self._captures.pop(id(cuda_graph), None)
        if cap is None:
            raise PersistError("save(): the graph was not captured in capture_context()")
        self._dirs[stage] = self._new_dir(stage)  # a collective: published when every rank is done
        try:
            self._write_archive(
                stage, cuda_graph, cap, result, static_buffers, generator_states, validations
            )
        except Exception as e:  # noqa: BLE001 - this rank's part failed (no collective in it)
            # The archive is withdrawn on every rank, and training goes on with the captured graph:
            # this rank keeps the other ranks' pace (derived-state samples, the audit), so that it
            # reaches _publish's agreement at the same step, with its part not done.
            logger.error(
                "[fullcg-persist] SAVE %s rank %d failed; the archive is withdrawn and "
                "training goes on with the captured graph: %r",
                stage,
                self._rank(),
                e,
            )
            if self._audits.pop(stage, None) is not None:  # started before the failure
                with contextlib.suppress(Exception):
                    cgreuse.audit_stop()
            self._pending[stage] = (self.stage_dir(stage), None, {}, [], {})
            if os.environ.get("CGREUSE_AUDIT", "0") == "1":
                self._audits[stage] = 0
                self._save_failed.add(stage)  # no audit runs on this rank
        self.record_timing(stage, "cgreuse_save", time.perf_counter() - t0)

    def _write_archive(
        self, stage, cuda_graph, cap, result, static_buffers, generator_states, validations
    ):
        """This rank's part of the archive of `stage` (all but meta.json, which _finalize writes
        once the derived state's samples are taken); then the samples and the audit begin."""
        import cgreuse

        checks = _validation_records(validations, get_rerun_state_machine())  # before any file
        adir = self.stage_dir(stage)
        cgreuse.make_dirs(os.path.join(adir, "library"))
        is_tensor = lambda x: isinstance(x, torch.Tensor)  # noqa: E731
        res_schema, res_tensors = flatten_struct(result, is_tensor)
        sb_schema, sb_tensors = flatten_struct(list(static_buffers), is_tensor)
        io = {f"result.{i}": t for i, t in enumerate(res_tensors)}
        io.update({f"static.{i}": t for i, t in enumerate(sb_tensors)})
        io.update({f"validation.{i}": v["result"] for i, v in enumerate(validations)})
        named = self._state()
        entry = self._entry.get(stage, _StageEntry(None, set(), {}))
        # State: the storages of the stage entry that the roots still lead to at the end of the
        # capture, under their names at the stage entry, which is where a LOAD process binds them.
        # A path that warmup pointed at another storage (Megatron-FSDP sets param.data) does not
        # rename one; the journal records the path's new reference.
        state = _same_storages(entry.refs, named) if entry.refs is not None else named
        kept = {id(st) for st in state.values()}
        warmup_made = sorted(k for k, v in named.items() if id(v) not in kept)
        # Derived state: storages no checkpoint restores. Their bytes are saved; one iteration
        # later, those that warmup changed and that then stay unchanged are caches warmup built,
        # which LOAD restores; the others are training state, which LOAD keeps as its own (as a
        # native restart would). Checkpoint-owned state is never replaced.
        owned = self._checkpoint_owned()
        derived = [
            k
            for k, v in state.items()
            if int(v.data_ptr()) not in owned and int(v.nbytes()) <= DERIVED_MAX
        ]
        # Checkpoint state that warmup made (the optimizer's moments, made at its first step) is
        # not the graph's: the optimizer steps outside the graph, and a LOAD process has its own
        # (from its checkpoint, or made at its first step). It shares the allocator's segments
        # with memory the graph uses, and SAVE leaves it out of the archive.
        others = {k: named[k] for k in warmup_made if int(named[k].data_ptr()) in owned}
        # The journal: Python state warmup made, as paths and values; its device tensors become
        # part of the archive (io "journal.<k>").
        rec = self._journals.pop(stage, None)
        state_names = {int(v.data_ptr()): k for k, v in state.items()}

        def in_window(t) -> bool:
            return t.is_cuda and cgreuse.hook.allocation_of(int(t.data_ptr())) is not None

        if rec is not None:
            journal = rec.record(in_window, state_names, entry.owned)
        else:
            journal = {
                "entries": [],
                "tensors": [],
                "left_out": {},
                "problems": ["the journal has no snapshot of the stage entry"],
            }
        io.update({f"journal.{i}": t for i, t in enumerate(journal["tensors"])})
        summary = cgreuse.save(
            os.path.join(adir, "graph"),
            cuda_graph,
            state=state,
            io=io,
            pool=cap["pool"],
            rng=cap["rng"],
            generators=generator_states,  # SAVE refuses a graph that registered another one
            binaries=os.path.join(self.archive, "binaries"),
            derived=derived,
            others=others,
            workspaces=self._workspaces(),
        )
        # The reference check: what the paths from the roots refer to in graph memory, and the
        # aliases on the way there.
        ranges = cgreuse.archived_ranges(os.path.join(adir, "graph"))
        journal["references"], journal["aliases"] = (
            rec.references(_in_ranges(ranges), state_names) if rec else ({}, [])
        )
        walked = (len(rec.after.path), rec.before.seconds + rec.after.seconds) if rec else (0, 0.0)
        recorder = self._recorder
        meta = {
            "stage": stage,
            "fingerprint": self.fingerprint_fields(),
            "result": res_schema,
            "static_buffers": sb_schema,
            "num_microbatches": self._microbatches.get(stage),
            "generators": sorted(generator_states),
            "validations": checks,
            "warmup_made_storages": warmup_made,
            "summary": summary,
            "journal": _write_journal(adir, journal),
            "eager_init": {
                "calls": recorder.calls if recorder else [],
                "errors": recorder.errors if recorder else [],
            },
            "library": _write_library(adir),
        }
        if journal["problems"]:
            meta["journal_problems"] = journal["problems"][:20]
        self._pending[stage] = (
            adir,
            meta,
            {k: (entry.digests.get(k), _digest(state[k])) for k in summary["derived_saved"]},
            [],
            {k: state[k] for k in summary["derived_saved"]},
        )
        if os.environ.get("CGREUSE_AUDIT", "0") == "1" and cgreuse.audit_start(
            os.path.join(adir, "graph")
        ):
            self._audits[stage] = 0
        _log_save(stage, self._rank(), summary, len(warmup_made), journal, walked)

    def _refuse(self, stage: str, why: str):
        if self.auto:
            # The graph cache: this job captures and saves the archive for the next one.
            from cgreuse import hook

            logger.info(
                "[fullcg-persist] no matching archive for %s (%s): warming up, capturing "
                "and saving it (window %d)",
                stage,
                why,
                hook.window(),
            )
            self.mode = "save"
            self._note_stage_entry(stage)
            return None
        if self.strict:
            raise PersistError(f"LOAD of {stage} refused: {why}")
        logger.warning(
            "[fullcg-persist] LOAD of %s refused (%s); warming up and capturing", stage, why
        )
        return None

    def _give_up(self, stage: str, why: str):
        """Every rank gives its LOAD of `stage` up after mapping, having released what it mapped:
        the stage warms up and captures natively, not saved (this process LOADed). With
        cuda_graph_persist_strict an error instead, as a refusal is."""
        self._unmark(stage)
        self._given_up[stage] = why
        if self.strict:
            raise PersistError(f"LOAD of {stage} given up on every rank: {why}")
        logger.warning(
            "[fullcg-persist] LOAD of %s given up on every rank: %s; capturing "
            "natively, not saved (this process LOADed)",
            stage,
            why,
        )
        return None

    def try_load(self, stage: str, generator_states: dict, machine):
        """(graph, result, static_buffers, validations) of the archived stage, or None (then the
        job warms up and captures as usual): `validations` are the result checks its capture
        recorded, over the LOADed graph's memory, with `machine` (the rerun state machine) for
        those that use its methods. Every rank loads, or none: the ranks agree on the preflight
        (before the library replay), on the checks after it (library memory, memory budget), and
        on NCCL's choices once the graph is built."""
        import cgreuse

        if stage in self._given_up or self._held_by_another(stage):
            return None  # given up after mapping, or another stage's LOAD holds this process
        t0 = time.perf_counter()
        why, meta = self._preflight(stage)  # cached: apply_eager_init asked first
        adir = self.stage_dir(stage) if why is None else None  # the archive the preflight read
        failed = self._earlier_load_failed(stage)
        if why is None and self._library.get(stage):
            why = self._library[stage]  # the library replay failed (agreed)
        t_state = time.perf_counter()
        state = self._state()
        python = {"state_names": time.perf_counter() - t_state}
        if why is None:
            try:
                # After the library replay: the library memory the graph names exists, and what
                # LOAD maps fits next to it.
                problems = cgreuse.check(
                    os.path.join(adir, "graph"),
                    state=state,
                    generators=dict(generator_states),
                    restore=meta.get("derived_restore", ()),
                )
                if problems:
                    why = "; ".join(problems[:3])
            except Exception as e:  # noqa: BLE001 - agreed below
                why = f"the archive could not be checked: {e!r}"[:400]
        if not self._all_ranks_agree(why is None):
            if failed is None:
                self._unmark(stage)  # (a marker that caused the refusal stays)
            return self._refuse(stage, why or "another rank refused")
        self._mark(stage)
        self._owner = stage
        poison = os.environ.get("CGREUSE_POISON")  # a test: see cgreuse.load
        loaded = cgreuse.load(
            os.path.join(adir, "graph"),
            state=state,
            generators=dict(generator_states),
            restore=meta.get("derived_restore", ()),
            poison=int(poison, 0) if poison else None,
        )
        # NCCL's choices: every unit issued again must have made the saved ones (else it sums in
        # another order than the graph that SAVE captured and the native runs make).
        nccl = loaded.nccl
        off = nccl["picked_otherwise"] or nccl["units_with_other_kernels"]
        if off:
            logger.warning(
                "[fullcg-persist] LOAD %s rank %d: NCCL did not make the saved choices " "(%s)",
                stage,
                self._rank(),
                nccl,
            )
        if not self._all_ranks_agree(not (off and self._nccl_strict())):
            loaded.release()
            return self._give_up(
                stage, f"NCCL's choices differ from the saved ones ({ENV_NCCL_STRICT}=1)"
            )
        # The journal: the Python state warmup made, then the reference check. A difference undoes
        # the journal on every rank, gives the LOAD up and captures natively.
        applier = self._journals.pop(stage)
        t_journal = time.perf_counter()
        error = _apply_journal(applier, loaded, state)
        python["journal"] = time.perf_counter() - t_journal
        if not self._all_ranks_agree(error is None):
            applier.undo()
            loaded.release()
            return self._give_up(stage, error or "another rank's journal failed")
        result = _loaded_struct(meta["result"], loaded, "result")
        static_buffers = _loaded_struct(meta["static_buffers"], loaded, "static")
        validations = [
            _validation_from(rec, loaded.tensor(f"validation.{i}"), machine)
            for i, rec in enumerate(meta.get("validations", []))
        ]
        logger.info(
            "[fullcg-persist] LOAD %s: journal applied (%d entries), references as at "
            "SAVE (%d, and %d aliases)",
            stage,
            len(applier.journal["entries"]),
            len(applier.journal["references"]),
            len(applier.journal["aliases"]),
        )
        self._loaded[stage] = loaded
        self.record_timing(stage, "cgreuse_load", time.perf_counter() - t0)
        logger.info(
            "[fullcg-persist] LOAD %s rank %d: state %s, steps %s, NCCL %s",
            stage,
            self._rank(),
            loaded.placed,
            {k: round(v, 3) for k, v in {**loaded.seconds, **python}.items()},
            {k: v for k, v in nccl.items() if k != "differences"},
        )
        if validations:
            logger.info(
                "[fullcg-persist] LOAD %s: %d result checks rebuilt (%s)",
                stage,
                len(validations),
                sorted({v["message"][:40] for v in validations})[:4],
            )
        graph = _LoadedGraph(
            loaded,
            after_first=lambda: self._first_replayed(stage),
            before_second=lambda: self._second_replay(stage),
        )
        return graph, result, static_buffers, validations


# The result checks a capture records (the rerun state machine's deferred validations, which run
# after every replay): validate_result()'s arguments, with `result` the snapshot each replay writes.
# SAVE keeps each as data: its tensor as archive io, and its functions as named functions (such as
# torch.isnan), methods of the rerun state machine, or functools.partial of these with plain
# arguments. LOAD rebuilds them over the graph's memory, its functions from this process's modules
# and rerun state machine, without running anything the archive names. A check of another kind, or
# with other arguments, fails the SAVE: a LOAD without it would skip the check without a word.
_VALIDATION_KEYS = ("result", "rejection_func", "message", "comparison_func", "tolerance", "fatal")


def _plain(v) -> bool:
    return v is None or isinstance(v, (bool, int, float, str))


def _validation_records(validations, machine) -> list:
    """The records of `validations` (dicts of validate_result()'s arguments) for meta.json."""
    out = []
    for i, v in enumerate(validations):
        if set(v) != set(_VALIDATION_KEYS) or not all(
            _plain(v[k]) for k in ("message", "tolerance", "fatal")
        ):
            raise PersistError(f"result check {i} has arguments LOAD cannot rebuild: {sorted(v)}")
        try:
            out.append(
                {
                    "message": v["message"],
                    "tolerance": v["tolerance"],
                    "fatal": v["fatal"],
                    "rejection_func": _function_record(v["rejection_func"], machine),
                    "comparison_func": _function_record(v["comparison_func"], machine),
                }
            )
        except PersistError as e:
            raise PersistError(f"result check {i} ({v['message']!r}): {e}") from None
    return out


def _function_record(fn, machine):
    """A check's function as data: None, {"function": [module, qualified name]}, {"method": name}
    of the rerun state machine, or {"partial": record, "args": [...], "keywords": {...}}."""
    if fn is None:
        return None
    if isinstance(fn, functools.partial):
        if not all(map(_plain, fn.args)) or not all(map(_plain, fn.keywords.values())):
            raise PersistError(f"{fn!r} has arguments that are not plain values")
        return {
            "partial": _function_record(fn.func, machine),
            "args": list(fn.args),
            "keywords": dict(fn.keywords),
        }
    if isinstance(fn, types.MethodType) and fn.__self__ is machine:
        if getattr(type(machine), fn.__name__, None) is not fn.__func__:
            raise PersistError(f"{fn!r} is not a method of the rerun state machine's class")
        return {"method": fn.__name__}
    # By its qualified name, or by its name for the builtins a module exposes (torch.isnan's
    # qualified name is its class's, torch._VariableFunctionsClass.isnan).
    module = getattr(fn, "__module__", None)
    for name in (getattr(fn, "__qualname__", ""), getattr(fn, "__name__", "")):
        if name and "<" not in name and _named_function(module, name) is fn:
            return {"function": [module, name]}
    raise PersistError(
        f"{fn!r} is neither a named function nor a method of the rerun state " "machine"
    )


def _named_function(module, qualname):
    """The function `module`.`qualname` of a module this process imported, or None."""
    obj = sys.modules.get(module) if isinstance(module, str) else None
    for part in qualname.split(".") if obj is not None else ():
        obj = getattr(obj, part, None)
    return obj if callable(obj) else None


def _function_from(rec, machine):
    """The function a _function_record() describes, in this process."""
    if rec is None:
        return None
    if "partial" in rec:
        if not all(map(_plain, rec["args"])) or not all(map(_plain, rec["keywords"].values())):
            raise PersistError(f"a partial with arguments that are not plain values: {rec}")
        return functools.partial(
            _function_from(rec["partial"], machine), *rec["args"], **rec["keywords"]
        )
    if "method" in rec:
        if not callable(getattr(type(machine), rec["method"], None)):
            raise PersistError(f"the rerun state machine has no method {rec['method']!r}")
        return getattr(machine, rec["method"])
    fn = _named_function(*rec["function"])
    if fn is None:
        raise PersistError(f"no function {'.'.join(rec['function'])} in this process")
    return fn


def _validation_from(rec, result, machine) -> dict:
    """validate_result()'s arguments of the check `rec` (_validation_records()), over `result`."""
    if not all(_plain(rec[k]) for k in ("message", "tolerance", "fatal")):
        raise PersistError(f"a result check with values that are not plain: {rec}")
    return {
        "result": result,
        "rejection_func": _function_from(rec["rejection_func"], machine),
        "message": rec["message"],
        "comparison_func": _function_from(rec["comparison_func"], machine),
        "tolerance": rec["tolerance"],
        "fatal": rec["fatal"],
    }


def _unsupported(args) -> Optional[str]:
    """Why persistence cannot run this configuration, or None. Memory that NCCL registers (user
    buffers, by default as symmetric windows: --use-nccl-ub for the data-parallel and Megatron-FSDP
    buffers; symmetric memory: --gtp-remat-nccl-ub and --gtp-expert-remat-nccl-ub for GTP's
    weight-gradient pool), which LOAD would have to register again at the archived addresses;
    communication buffers of MoE transports whose constructors LOAD does not replay (DeepEP v2's
    elastic buffer, NCCL EP, the MoE megakernel); and in-process restart, whose next attempt would
    start in a process whose window, library objects and persistence state the first one set."""
    why = [
        f"{what} ({flag})"
        for attr, flag, what in (
            ("nccl_ub", "--use-nccl-ub", "NCCL user buffers"),
            ("gtp_remat_nccl_ub", "--gtp-remat-nccl-ub", "NCCL symmetric memory"),
            ("gtp_expert_remat_nccl_ub", "--gtp-expert-remat-nccl-ub", "NCCL symmetric memory"),
        )
        if getattr(args, attr, False)
    ]
    backend = getattr(args, "moe_flex_dispatcher_backend", None)
    if getattr(args, "moe_token_dispatcher_type", None) == "flex" and backend in (
        "deepepv2",
        "ncclep",
    ):
        why.append(f"the MoE flex dispatcher backend {backend}")
    if getattr(args, "moe_megakernel_backend", None):
        why.append(f"the MoE megakernel ({args.moe_megakernel_backend})")
    if getattr(args, "inprocess_restart", False):
        why.append("in-process restart (--inprocess-restart)")
    return ", ".join(why) + " not supported by graph persistence" if why else None


def _storage_refs(state: dict) -> dict:
    """{name: (weak reference, address, nbytes)} of {name: storage}. PyTorch keeps one Python
    object per storage while the storage lives, so the weak reference tells later whether this
    same storage is still alive."""
    return {k: (weakref.ref(v), int(v.data_ptr()), int(v.nbytes())) for k, v in state.items()}


def _same_storages(refs: dict, now: dict) -> dict:
    """{name: storage} of the storages in `refs` that `now` ({name: storage}) still has: the
    same objects, at the same addresses. A storage that was freed is not among them, even when
    another one now has its address (the allocator hands a freed block to the next request of
    its size)."""
    found = {id(st) for st in now.values()}
    return {
        k: st
        for k, (ref, ptr, nbytes) in refs.items()
        for st in [ref()]
        if st is not None
        and id(st) in found
        and (int(st.data_ptr()), int(st.nbytes())) == (ptr, nbytes)
    }


def _in_ranges(ranges):
    """Whether a tensor lies in one of `ranges` ([(start, end)], the archive's graph memory)."""
    import bisect

    ranges = sorted(ranges)
    starts = [a for a, _ in ranges]

    def inside(t) -> bool:
        p = int(t.data_ptr())
        k = bisect.bisect_right(starts, p) - 1
        return k >= 0 and p < ranges[k][1]

    return inside


def _apply_journal(applier, loaded, state: dict) -> Optional[str]:
    """Apply the journal over the LOADed graph's memory, then the reference check: None, or what
    went wrong. State as SAVE named it, at the addresses LOAD put it (moving a storage repoints
    it)."""
    try:
        state_names = {int(v.data_ptr()): k for k, v in state.items() if k in loaded.meta["state"]}
        applier.apply(lambda k: loaded.tensor(f"journal.{k}"))
        diffs = applier.verify(_in_ranges(loaded.archived_ranges()), state_names)
        if diffs:
            return f"the reference check found {len(diffs)} differences, e.g. {diffs[:3]}"
    except Exception as e:  # noqa: BLE001 - the ranks agree on it
        return f"applying the journal failed: {e!r}"[:600]
    return None


def _loaded_struct(schema, loaded, prefix: str):
    """The structure `schema` (flatten_struct's) over the LOADed graph's io tensors
    `<prefix>.<i>`."""
    return unflatten_struct(
        schema, [loaded.tensor(f"{prefix}.{i}") for i in range(count_tensors(schema))]
    )


def _write_library(adir: str) -> list:
    """The library area's ranges, for meta.json. A local one (kinds 0 and 1) up to
    LIBRARY_CONTENT_MAX gets its bytes saved in library/<k>.bin (its flags and counters, which
    warmup advanced); a peer's memory (kind 2) is on its GPU, and its owner restores it."""
    import cgreuse

    library = []
    for base, size, kind in cgreuse.hook.library_ranges():
        lib = {"base": base, "size": size, "kind": kind}
        if kind in (0, 1) and size <= LIBRARY_CONTENT_MAX:
            lib["file"] = f"library/{len(library)}.bin"
            data = cgreuse.device_bytes(base, size)
            lib["bytes"], lib["crc32"] = len(data), _crc(data)
            cgreuse.write_file(os.path.join(adir, lib["file"]), data)
        library.append(lib)
    return library


def _read_library(adir: str, library: list):
    """({file: bytes} of the archive's library memory, [files missing or damaged])."""
    import cgreuse

    files, bad = {}, []
    for r in library:
        if "file" not in r:
            continue
        try:
            data = cgreuse.read_owned(os.path.join(adir, r["file"]))
        except OSError as e:
            bad.append(f"{r['file']}: {e.strerror or e}")
            continue
        if len(data) != r.get("bytes") or _crc(data) != r.get("crc32"):
            bad.append(f"{r['file']} is damaged ({len(data)} bytes)")
        files[r["file"]] = data
    return files, bad


def _log_save(stage: str, rank: int, summary: dict, warmup_made: int, journal: dict, walked):
    """SAVE's log line: what the archive holds, and what it does not."""
    outside = summary["addresses_outside_window"]
    logger.info(
        "[fullcg-persist] SAVE %s rank %d: %s nodes, %d NCCL calls, allocations %s, "
        "%d state storages (%d more made by warmup), %s MiB saved by content, %s MiB of "
        "workspaces (not saved; 0xff at LOAD), %s "
        "MiB of checkpoint state made by warmup left out, %s MiB "
        "of unnamed live blocks in state allocations, %d graph words in freed blocks outside "
        "the graph's pool, window addresses stored in saved memory %s, memory outside the "
        "window copied %s (%d more ranges reported), %d NCCL choices noted, binaries %s, graph "
        "file %s, RNG %s; "
        "journal: %d entries (%d tensors), %d references (%d aliases), left out %s, %d "
        "problems %s (%d objects, walked twice in %.1f s)",
        stage,
        rank,
        summary["nodes"],
        summary["nccl_calls"],
        summary["allocations"],
        summary["state_storages"],
        warmup_made,
        summary["content_MiB"],
        summary["workspaces_MiB"],
        summary["others_left_out_MiB"],
        summary["unnamed_live_MiB"],
        summary["graph_words_in_free_blocks"],
        summary["stored_words"],
        {k: r["size"] for k, r in outside.items() if "copy" in r},
        sum("copy" not in r for r in outside.values()),
        summary["nccl_choices"],
        summary["binaries"],
        summary["graph_file"],
        [(r["name"], r["increment"]) for r in summary["rng"]],
        len(journal["entries"]),
        len(journal["tensors"]),
        len(journal["references"]),
        len(journal["aliases"]),
        journal["left_out"],
        len(journal["problems"]),
        journal["problems"][:3],
        *walked,
    )
    if summary["stored_words_unrestored"]:
        logger.warning(
            "[fullcg-persist] SAVE %s rank %d: saved memory holds window addresses "
            "that LOAD does not build with their bytes (a pointer the graph "
            "follows there reads 0xff or faults; a word can also be data): %s",
            stage,
            rank,
            summary["stored_words_unrestored"],
        )


def _delete_in_background(path: str):
    """Delete the directory `path` in a daemon thread (an archive can be large)."""
    threading.Thread(
        target=shutil.rmtree,
        args=(path,),
        kwargs={"ignore_errors": True},
        name="fullcg-discard",
        daemon=True,
    ).start()


def _write_journal(adir: str, journal: dict) -> dict:
    """journal.data in the stage directory, in cgreuse's data format (its device tensors are
    archived io); returns its record for meta.json (size and CRC-32, which the preflight checks)."""
    import cgreuse
    from cgreuse import codec
    from megatron.core.full_cuda_graph_journal import to_data

    body = {k: v for k, v in journal.items() if k != "tensors"}
    body["tensors"] = len(journal["tensors"])
    try:
        data = codec.encode(body, other=to_data)
    except TypeError as e:  # a value no data can hold (a numpy scalar): the archive is withdrawn
        journal["problems"].append(f"the journal cannot be written: {e}")
        return {"file": None, "problems": len(journal["problems"])}
    cgreuse.write_file(os.path.join(adir, "journal.data"), data)
    return {
        "file": "journal.data",
        "bytes": len(data),
        "crc32": _crc(data),
        "entries": len(journal["entries"]),
        "references": len(journal["references"]),
        "aliases": len(journal["aliases"]),
        "left_out": journal["left_out"],
        "problems": len(journal["problems"]),
    }


def _read_journal(adir: str, rec: Optional[dict]) -> dict:
    import cgreuse
    from cgreuse import codec
    from megatron.core.full_cuda_graph_journal import from_data

    if not rec:
        raise PersistError("the archive has no journal")
    data = cgreuse.read_owned(os.path.join(adir, rec["file"]))
    if len(data) != rec["bytes"] or _crc(data) != rec["crc32"]:
        raise PersistError(f"{rec['file']} is damaged ({len(data)} bytes)")
    return codec.decode(data, other=from_data)


def _digest(storage) -> str:
    """Size and CRC-32 of a (small) storage's bytes."""
    t = torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage)
    data = t.cpu().numpy().tobytes()
    return f"{len(data)}:{_crc(data):08x}"


def _crc(data) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _digest_line(data: bytes) -> bytes:
    """meta.json.crc32's content for meta.json's bytes `data`: their size and CRC-32."""
    return f"{len(data)} {_crc(data):08x}\n".encode()


def _archive_name(stage: str, name: Optional[str]) -> bool:
    """Whether `name` is the name of an archive of `stage` that a SAVE published:
    ``<stage>.<job id>-<12 hex digits>`` (_new_dir() without its ``.tmp``)."""
    return bool(name) and re.fullmatch(re.escape(stage) + r"\.\w+-[0-9a-f]{12}", name) is not None


def _number(v) -> Optional[float]:
    """A step's loss or grad norm (a tensor of one value, a number, or None) as a float."""
    if isinstance(v, torch.Tensor):
        return float(v.item()) if v.numel() == 1 else None
    return float(v) if isinstance(v, (int, float)) else None


def _reference_path(save_dir: str, iteration: int) -> str:
    """The first-step reference of the checkpoint of `iteration` in `save_dir`."""
    return os.path.join(save_dir, STEPS_DIR, f"iter_{iteration:07d}.json")
