# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Small integration hooks for paired dumping, replay, and checkpoint resume."""

import copy
import json
import os
from typing import Any, Callable

import torch
import torch.distributed as dist

from .config import runtime_options
from .format.arrow import require_pyarrow
from .format.contract import (
    FORMAT_VERSION,
    hf_tokenizer_identity,
    mismatched_settings,
    tokenizer_fingerprint,
    validate_metadata,
)
from .reader import (
    CorpusReader,
    ReplayIterator,
    ReplayReader,
    describe_hole,
    discover_groups,
    layout_options,
)
from .saver import attention_mode_for_layout, segment_padding_divisor
from .storage import (
    INDEX,
    REPLAY,
    Storage,
    discard_range,
    flush_objects,
    has_legacy_tars,
    object_spans,
    published_spans,
    read_meta,
)

_PLAN = None
_HYBRID_LAYOUT = False
# One-slot handoff of the current forward's targets from get_batch to forward_step.
_PENDING_TARGETS = None
_STAGED_TARGETS = None
_ITERATORS: list["_ContextParallelReplay"] = []


def _broadcast_without_pp(factory: Callable[[], Any]) -> Any:
    """Run ``factory`` on this pipeline stage's TP×DP×CP src rank and broadcast."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return factory()
    from megatron.core import parallel_state as mpu

    group = mpu.get_tensor_and_data_parallel_group(with_context_parallel=True)
    src = dist.get_process_group_ranks(group)[0]
    payload = [factory() if dist.get_rank() == src else None]
    dist.broadcast_object_list(payload, src=src, group=group)
    return payload[0]


def _blend_identifiers(dataset: Any) -> dict[str, Any]:
    """Build a path-agnostic representation of the training data blend."""
    blend, blend_per_split = dataset.blend, dataset.blend_per_split

    def _normalise(blend_tuple: Any) -> list[list[Any]] | None:
        if blend_tuple is None:
            return None
        prefixes, weights = blend_tuple
        if weights is None:
            weights = [1.0] * len(prefixes)
        return [
            [float(w), os.path.splitext(os.path.basename(str(p)))[0]]
            for w, p in zip(weights, prefixes)
        ]

    if blend is not None:
        return {"kind": "blend", "blend": _normalise(blend)}
    if blend_per_split is not None:
        # Index 0 is the train split (see megatron.core.datasets.utils.Split).
        return {"kind": "blend_per_split", "train": _normalise(blend_per_split[0])}
    return {"kind": "mock", "mock": True}


class _ValidationConfig:
    """Suppress training while preserving the source config's validation boundaries.

    Core's split_matrix is now a derived property. A read-only view avoids changing
    split weights (which would move validation boundaries) or the run-owned config.
    """

    def __init__(self, source: Any):
        self.source = source

    @property
    def __class__(self) -> type:
        return type(object.__getattribute__(self, "source"))

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "source"), name)

    @property
    def split_matrix(self) -> Any:
        matrix = self.source.split_matrix
        return [None, *matrix[1:]] if matrix is not None else None

    @property
    def blend_per_split(self) -> Any:
        blends = self.source.blend_per_split
        return [None, *blends[1:]] if blends is not None else None


def build_validation_datasets(
    sample_counts: list, vp_stage: int | None, built_on_rank: Callable, *, hybrid: bool = False
) -> tuple:
    """Use the native GPT provider with the training split suppressed for V3."""
    from megatron.training.datasets.providers import build_gpt_datasets
    from megatron.training.global_vars import get_run_config

    config = get_run_config()
    if hybrid:
        use_hybrid_layout()
    if not config.validation.eval_iters and not config.validation.full_validation:
        return None, None, None
    if config.data.dataset is None:
        raise ValueError("V3 validation requires an explicit validation dataset")
    data = copy.copy(config.data)
    _, dataset, _ = data.builder_inputs()
    if not (dataset.mock or dataset.blend or dataset.blend_per_split):
        raise ValueError("V3 validation requires an explicit validation dataset or --mock-data")
    data.dataset = _ValidationConfig(dataset)
    return build_gpt_datasets(
        [0, *sample_counts[1:]], vp_stage, data_config=data, built_on_rank=built_on_rank
    )


def _is_pipeline_first_stage(mpu: Any, vp_stage: int | None) -> bool:
    if vp_stage is None:
        return bool(mpu.is_pipeline_first_stage())
    return bool(mpu.is_pipeline_first_stage(ignore_virtual=False, vp_stage=vp_stage))


def _is_pipeline_last_stage(mpu: Any, vp_stage: int | None) -> bool:
    if vp_stage is None:
        return bool(mpu.is_pipeline_last_stage())
    return bool(mpu.is_pipeline_last_stage(ignore_virtual=False, vp_stage=vp_stage))


def validate_options(args: Any) -> None:
    """Validate V3 dumping and loading; legacy (V1/V2) loading keeps its own semantics."""
    from .corpus_runtime import validate_corpus_blend, validate_corpus_dump

    validate_corpus_dump(args)
    validate_corpus_blend(args)
    saving = getattr(args, "logits_save_inputs", False)
    loading = getattr(args, "logits_load_inputs", False)
    if saving and (loading or getattr(args, "logits_load_directory", None)):
        raise ValueError("Offline KD dumping and loading cannot run together")
    shuffling = args.logits_load_shuffle_shards is not None
    if shuffling and not loading:
        raise ValueError("Shuffling requires a V3 cache (--logits-load-format 3)")
    if not (saving or loading):
        return
    require_pyarrow()
    if args.sequence_packing_scheduler or args.dynamic_context_parallel or args.use_varlen_dataset:
        raise ValueError(
            "Offline KD v3 does not yet support runtime packing, variable-length datasets, or dynamic CP"
        )
    if (
        getattr(args, "cuda_graph_impl", "none") != "none"
        or getattr(args, "enable_cuda_graph", False)
        or getattr(args, "overlap_moe_expert_parallel_comm", False)
    ):
        raise ValueError(
            "Offline KD v3 requires ordinary forward execution, without CUDA graphs or schedule-plan overlap"
        )
    if getattr(args, "allow_ambiguous_pad_tokens", False):
        raise ValueError(
            "Offline KD v3 does not support --allow-ambiguous-pad-tokens: replayed attention "
            "masks are rebuilt from tokens after pad replacement"
        )
    if saving:
        _validate_dump_options(args)
    if loading and getattr(args, "logits_load_ignore_errors", False):
        raise ValueError(
            "V3 paired input replay does not support --logits-load-ignore-errors; "
            "input/target failures must stop training"
        )
    if loading and args.dataloader_type != "single":
        raise ValueError("Offline KD v3 replay requires --dataloader-type single")
    if loading and getattr(args, "phase_transition_iterations", None):
        raise ValueError("Offline KD v3 replay does not yet support dataset phase transitions")
    if loading and getattr(args, "override_ckpt_iteration", None) is not None:
        raise ValueError("A v3 replay cursor cannot be rewound with --override-ckpt-iteration")


def _validate_dump_options(args: Any) -> None:
    if getattr(args, "iterations_to_skip", None):
        raise ValueError(
            "Paired teacher dumping does not support --iterations-to-skip (including iterations "
            "from --result-rejected-tracker-filename): skipped windows would leave holes"
        )
    if not getattr(args, "save", None) or not getattr(args, "save_interval", None):
        raise ValueError(
            "Paired teacher dumping requires --save and --save-interval (the flush interval)"
        )
    if args.exit_interval and args.exit_interval % args.save_interval:
        raise ValueError(
            "Paired teacher dumping requires --exit-interval to be a multiple of --save-interval"
        )
    frozen = getattr(args, "freeze_all_layers", False)
    if frozen:
        # A frozen teacher still runs in train mode (the saver hooks rely on it), so any
        # stochastic or batch-dependent layer would make its targets irreproducible.
        stochastic = [
            flag
            for flag, value in (
                ("--hidden-dropout", getattr(args, "hidden_dropout", 0)),
                ("--attention-dropout", getattr(args, "attention_dropout", 0)),
                ("--moe-input-jitter-eps", getattr(args, "moe_input_jitter_eps", None)),
                ("--moe-expert-capacity-factor", getattr(args, "moe_expert_capacity_factor", None)),
                ("--moe-token-dropping", getattr(args, "moe_token_dropping", False)),
            )
            if value
        ]
        if stochastic:
            raise ValueError(
                "A frozen offline KD teacher must score deterministically; disable "
                f"{', '.join(stochastic)} (dropout defaults to 0.1)"
            )
    start = getattr(args, "override_ckpt_iteration", None)
    if frozen and start is not None and start % args.save_interval:
        raise ValueError(
            "Paired teacher dumping requires --override-ckpt-iteration to be a multiple of "
            "--save-interval"
        )


def tokenizer_identity() -> dict[str, Any]:
    """Describe the tokenizer with the format's canonical fingerprint."""
    return _tokenizer_identity_and_size()[0]


def tokenizer_vocab_size() -> int:
    """The tokenizer's true (non-padded) vocabulary size, which bounds stored indices."""
    return _tokenizer_identity_and_size()[1]


def _tokenizer_identity_and_size() -> tuple[dict[str, Any], int]:
    """Return the tokenizer setting and the true (non-padded) vocabulary size.

    Hugging Face tokenizers (wrapped by Megatron) are fingerprinted exactly as a
    non-Megatron producer would, from ``get_vocab()`` and ``len(tokenizer)``.
    Other tokenizers use their vocabulary mapping in the same canonical form.
    """
    from megatron.training import get_tokenizer

    tokenizer = get_tokenizer()
    inner = getattr(tokenizer, "_tokenizer", None)
    for candidate in (
        getattr(inner, "tokenizer", None),
        getattr(inner, "_hf_tokenizer", None),  # SFTTokenizer, including the gigatoken path.
        inner,
    ):
        if (
            candidate is not None
            and hasattr(candidate, "get_vocab")
            and hasattr(candidate, "__len__")
        ):
            return hf_tokenizer_identity(candidate), len(candidate)
    try:
        vocab = tokenizer.vocab
    except NotImplementedError:
        if type(inner or tokenizer).__name__ != "NullTokenizer":
            raise ValueError("Offline KD v3 requires an explicit vocabulary mapping") from None
        vocab = {str(index): index for index in range(int(tokenizer.vocab_size))}
    if not isinstance(vocab, dict):
        raise ValueError("Offline KD v3 requires a tokenizer exposing its vocabulary mapping")
    return {"sha256": tokenizer_fingerprint(vocab, len(vocab))}, len(vocab)


def student_padding_divisor(args: Any) -> int:
    """Per-segment padding the student's packed (SFT) batches need for its CP/SP layout."""
    if not args.sft:
        return 1
    return segment_padding_divisor(
        context_parallel_size=args.context_parallel_size,
        sequence_parallel_tp=args.tensor_model_parallel_size * bool(args.sequence_parallel),
    )


def dump_range(args: Any) -> tuple[int, int]:
    """Return the ``(start, end)`` iterations this dump job (re)writes.

    Like a Megatron checkpoint resume, a job starts at ``--override-ckpt-iteration`` if
    given, else at the iteration in its ``--save`` progress tracker, else at zero; that
    is the restored sample cursor. It ends where Megatron stops it: at the next multiple
    of ``--exit-interval``, or at ``--train-iters``. Everything already published in that
    range is replaced.
    """
    start = args.consumed_train_samples // args.global_batch_size
    if not args.exit_interval:
        return start, args.train_iters
    return start, min((start // args.exit_interval + 1) * args.exit_interval, args.train_iters)


def check_rewrite_bounds(spans: list[tuple[int, int]], start: int, end: int, unit: str) -> None:
    """Reject published spans that a rewrite of ``[start, end)`` would only partly replace."""
    for a, b in spans:
        if any(a < edge < b for edge in (start, end)):
            raise ValueError(
                f"Published {unit} {a}-{b} would be only partly rewritten by this job ({unit} "
                f"{start}-{end}); start and end the job on flush boundaries"
            )


def _teacher_identity(args: Any) -> str:
    """The teacher checkpoint: ``--load`` plus the iteration it resolves to, if known."""
    step = getattr(args, "ckpt_step", None)
    if step is None and args.load:
        try:
            with Storage(args.load).open("latest_checkpointed_iteration.txt") as tracker:
                step = tracker.read().decode().strip()
        except Exception:
            step = None
    return f"{args.load}@{step}" if step is not None else str(args.load)


def _teacher_precision(args: Any) -> str:
    """The teacher's numerics, e.g. ``bf16`` or ``bf16+fp8:e4m3/delayed`` (provenance only)."""
    names = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
    precision = names.get(
        getattr(args, "params_dtype", None), str(getattr(args, "params_dtype", None))
    )
    for low in ("fp8", "fp4"):
        if getattr(args, low, None):
            precision += f"+{low}:{getattr(args, low)}/{getattr(args, f'{low}_recipe', None)}"
    return precision


def _dump_settings(saver: Any) -> dict[str, Any]:
    """This dump job's metadata: required settings (minus ``first_iteration``), recorded
    settings, and provenance."""
    from .config import get_args

    args = get_args()
    targets = (getattr(saver, "metadata_dict", None) or {}).get("saver") or {
        "k": saver.k,
        "p": saver.p,
        "min_k": saver.min_k,
        "save_dtype": getattr(saver, "_save_dtype_name", "fp16"),
    }
    settings = {
        "format_version": FORMAT_VERSION,
        "contract": {
            "tokenizer": tokenizer_identity(),
            "attention_mode": attention_mode_for_layout(
                sft=args.sft,
                inter_document_masking=args.dataloader_inter_document_masking,
                reset_attention_mask=args.reset_attention_mask,
                create_attention_mask=args.create_attention_mask_in_dataloader,
            ),
            # Megatron's position embeddings (learned, rope, yarn, mrope) depend only on
            # the position, so a causal teacher's row t never depends on later tokens.
            "prefix_stable": True,
            # Plain text only; see KNOWN_FEATURES.
            "features": [],
            "global_batch_size": args.global_batch_size,
        },
        "recorded": {
            "teacher": _teacher_identity(args),
            "seq_length": args.seq_length,
            "padding_divisor": student_padding_divisor(args),
            "data": _blend_identifiers(args),
            "split": getattr(args, "split", None),
            "seed": getattr(args, "random_seed", args.seed),
            "train_samples": args.train_samples or args.train_iters * args.global_batch_size,
            "builder": (
                "SFTDataset"
                if args.sft
                else "MockGPTDataset" if getattr(args, "mock_data", False) else "GPTDataset"
            ),
        },
        "provenance": {
            "producer": "megatron",
            "teacher_precision": _teacher_precision(args),
            "top_k": targets["k"],
            "top_p": targets["p"],
            "min_k": targets["min_k"],
            "save_dtype": targets["save_dtype"],
            "cp_size": saver.cp_size,
            "save_interval": args.save_interval,
        },
    }
    if getattr(args, "logits_save_corpus_source", None):
        # A corpus source's extent is part of its contract: it defines completeness.
        settings["recorded"].pop("train_samples")
        # A chunk index records the producer's batch size; corpus parts have no origin.
        settings["contract"].pop("global_batch_size")
        settings["contract"]["num_samples"] = args.logits_save_corpus_samples
        settings["recorded"].pop("split")  # A corpus source is never split.
        # A basename is useful provenance for replay, but insufficient to identify a
        # corpus source when appending another job's part of the same epoch.
        paths = getattr(args, "data_path", None) or []
        if paths and not getattr(args, "mock_data", False):
            path = str(paths[0])
            settings["recorded"]["data"] = {
                "kind": "corpus",
                "path": path if "://" in path else os.path.realpath(path),
            }
    # Compare exactly what a JSON round trip through the files' schema metadata preserves.
    return json.loads(json.dumps(settings))


def _report_recorded_differences(differing: list[str], where: str) -> None:
    """Warn (world rank 0) about recorded settings that differ; they never block."""
    if differing and (not dist.is_initialized() or dist.get_rank() == 0):
        print(
            f"WARNING: offline KD {where} differ in recorded settings ({', '.join(differing)}); "
            "files remain usable, but check this was intended",
            flush=True,
        )


def initialize_dump_metadata(saver: Any) -> dict:
    """Check this dump job against the cache and unpublish what it replaces, collectively."""
    from .config import get_args

    args = get_args()
    expected = _dump_settings(saver)
    if getattr(args, "logits_save_corpus_source", None):
        from .corpus_runtime import initialize_corpus_metadata

        return initialize_corpus_metadata(saver, expected)
    frozen = bool(getattr(args, "freeze_all_layers", False))

    def create():
        try:
            storage = Storage(saver.save_dir)
            if has_legacy_tars(storage):
                raise ValueError("Cannot mix legacy and v3 dumps in the same directory")
            start, end = dump_range(args)
            objects = flush_objects(storage, REPLAY)
            spans = object_spans(objects, REPLAY)
            check_rewrite_bounds(spans, start, end, "iterations")
            kept = [span for span in published_spans(objects, REPLAY) if not start <= span[0] < end]
            first_iteration = 0 if frozen else start
            differing = []
            if kept:
                existing = read_meta(storage, kept[0])
                first_iteration = existing["contract"]["first_iteration"]
                if start < first_iteration:
                    raise ValueError(
                        f"This job starts at iteration {start}, before the cache's first "
                        f"iteration {first_iteration}; use a new save directory"
                    )
                required, recorded = mismatched_settings(
                    existing,
                    {
                        **expected,
                        "contract": {**expected["contract"], "first_iteration": first_iteration},
                    },
                )
                if required:
                    raise ValueError(
                        f"Teacher settings differ from existing v3 files ({', '.join(required)}); "
                        "use a new save directory"
                    )
                differing += recorded
            report_replaced(discard_range(storage, REPLAY, objects, start, end), "iterations")
            return {
                "metadata": {
                    **expected,
                    "contract": {**expected["contract"], "first_iteration": first_iteration},
                },
                "differing": differing,
            }
        except Exception as error:
            return {"error": f"{type(error).__name__}: {error}"}

    result = _broadcast_without_pp(create)
    if "error" in result:
        raise RuntimeError(result["error"])
    _report_recorded_differences(result["differing"], "dump job and existing v3 files")
    return result["metadata"]


def report_replaced(spans: list, unit: str) -> None:
    """Say which existing flushes a dump job replaces (called on one rank per stage)."""
    if spans:
        print(
            f"Offline KD v3 dump: replacing {len(spans)} existing flushes ({unit} "
            f"{spans[0][0]}-{spans[-1][1]}) from this job's start iteration",
            flush=True,
        )


def _check_student_compatibility(args: Any, metadata: dict, *, replay: bool = True) -> None:
    validate_metadata(metadata, replay=replay)
    contract = metadata["contract"]
    student_tokenizer, student_tokenizer_size = _tokenizer_identity_and_size()
    if contract["tokenizer"]["sha256"] != student_tokenizer["sha256"]:
        raise ValueError("Offline KD v3 tokenizer/vocabulary mismatch")
    # Matching fingerprints imply the same tokenizer, hence the same true size.
    if args.padded_vocab_size < student_tokenizer_size:
        raise ValueError(
            f"Student vocabulary ({args.padded_vocab_size}) is smaller than the tokenizer "
            f"({student_tokenizer_size})"
        )
    mode = (
        contract["attention_mode"]
        if getattr(args, "native", False)
        else attention_mode_for_layout(
            sft=args.sft,
            inter_document_masking=args.dataloader_inter_document_masking,
            reset_attention_mask=args.reset_attention_mask,
            create_attention_mask=args.create_attention_mask_in_dataloader,
        )
    )
    if mode != contract["attention_mode"]:
        raise ValueError(
            f"Student attention_mode {mode} differs from the cache's {contract['attention_mode']}"
        )
    # Sample lengths are checked per sample at collation (see reader._layout_sample),
    # not against the producer's recorded sequence length or padding divisor.
    if args.context_parallel_size > 1 and args.seq_length % (2 * args.context_parallel_size):
        raise ValueError("Student sequence length must be divisible by 2 * CP")


def initialize_replay(args: Any) -> None:
    """Establish a common replay plan on all ranks before building datasets."""
    args = runtime_options(args)
    global _PLAN
    if not getattr(args, "logits_load_inputs", False) or _PLAN is not None:
        return
    if getattr(args, "logits_load_corpus_blend", None):
        _PLAN = _initialize_corpus(args)
        return
    shuffle = args.logits_load_shuffle_shards is not None
    rank = dist.get_rank() if dist.is_initialized() else 0
    result = [None]
    if rank == 0:
        try:
            storage = Storage(args.logits_load_directory)
            if has_legacy_tars(storage):
                raise ValueError(
                    "Found a legacy (V1/V2) cache; read it with --logits-load-format 2"
                )
            indexes = storage.list(f"{REPLAY}-*/{INDEX}")
            spans = published_spans(indexes, REPLAY)
            if not spans:
                raise FileNotFoundError("No v3 files found; input replay requires a v3 dump")
            metadata = read_meta(storage, spans[0])
            _check_student_compatibility(args, metadata)
            groups, hole = discover_groups(storage, metadata, indexes=indexes)
            contract = metadata["contract"]
            origin = contract["first_iteration"] * contract["global_batch_size"]
            replay_end = getattr(args, "logits_load_replay_end", None)
            if shuffle:
                if replay_end is None:
                    # Fix the shuffled extent at the first launch; resumes reuse it.
                    replay_end = groups[-1][1] if groups else origin
                published_end = groups[-1][1] if groups else origin
                if published_end < replay_end:
                    raise ValueError(
                        f"Shuffled replay was planned over samples up to {replay_end}, but only "
                        f"{published_end} are published"
                    )
                groups = [group for group in groups if group[1] <= replay_end]
                if not groups:
                    raise ValueError("No complete teacher shard group is available to shuffle")
            available = sum(end - start for start, end in groups)
            passes = 1
            if shuffle:
                # A fixed extent repeats in whole passes, each freshly shuffled, enough for the
                # student budget (and any resumed cursor); a larger budget on resume only
                # appends passes, keeping earlier ones intact.
                budget = args.train_samples or args.train_iters * args.global_batch_size
                needed = max(budget, args.consumed_train_samples)
                passes = max(1, -(-needed // available))
                available *= passes
            if args.consumed_train_samples > available:
                raise ValueError(
                    f"Checkpoint sample cursor {args.consumed_train_samples} exceeds the "
                    f"published offline KD cache ({available} samples)"
                )
            result[0] = {
                "metadata": metadata,
                "groups": groups,
                "hole": hole,
                "replay_end": replay_end,
                "passes": passes,
            }
        except Exception as error:
            result[0] = {"error": f"{type(error).__name__}: {error}"}
    if dist.is_initialized():
        dist.broadcast_object_list(result, src=0)
    if "error" in result[0]:
        raise RuntimeError(result[0]["error"])
    if shuffle:
        # Saved in TrainState so a resume shuffles the same groups.
        args.logits_load_replay_end = result[0]["replay_end"]
    passes = result[0]["passes"]
    _PLAN = {
        **result[0],
        "available": passes * sum(end - start for start, end in result[0]["groups"]),
        "readers": [],
    }
    if rank == 0 and result[0]["hole"] is not None:
        print(f"WARNING: offline KD v3 cache: {describe_hole(result[0]['hole'])}", flush=True)
    if rank == 0 and passes > 1:
        print(
            f"Offline KD v3 replay repeats its {_PLAN['available'] // passes} cached samples "
            f"{passes} times to cover the student budget",
            flush=True,
        )


def _initialize_corpus(args: Any) -> dict:
    """Plan the corpus blend on world rank 0 and share it (collective).

    The compact plan is broadcast once; each rank keeps only the part its data-parallel
    rank reads from the resumed cursor on (its lanes and their blocks, files and schemas),
    which carries the whole plan's hash.
    """
    from megatron.core import parallel_state as mpu

    from .format.blend import describe, load_config, plan, rank_plan

    rank = dist.get_rank() if dist.is_initialized() else 0
    result = [None]
    if rank == 0:
        try:
            config = load_config(args.logits_load_corpus_blend)
            budget = args.train_samples or args.train_iters * args.global_batch_size
            manifest = plan(config, budget=budget)
            metadata = {"format_version": FORMAT_VERSION, "contract": manifest["contract"]}
            _check_student_compatibility(args, metadata, replay=False)
            expected = getattr(args, "logits_load_corpus_manifest_hash", None)
            if expected is not None and expected != manifest["hash"]:
                raise ValueError(
                    "The corpus blend no longer plans the schedule this checkpoint was trained "
                    "on (its config, files or lane length changed); start a new run to change it"
                )
            if args.consumed_train_samples > manifest["lanes"] * manifest["lane_samples"]:
                raise ValueError(
                    f"Checkpoint sample cursor {args.consumed_train_samples} exceeds the corpus "
                    "blend"
                )
            print(describe(manifest), flush=True)
            result[0] = {"metadata": metadata, "manifest": manifest}
        except Exception as error:
            result[0] = {"error": f"{type(error).__name__}: {error}"}
    if dist.is_initialized():
        dist.broadcast_object_list(result, src=0)
    if "error" in result[0]:
        raise RuntimeError(result[0]["error"])
    manifest = rank_plan(
        result[0].pop("manifest"),
        dp_rank=mpu.get_data_parallel_rank(),
        dp_size=mpu.get_data_parallel_world_size(),
        micro_batch_size=args.micro_batch_size,
        start=args.consumed_train_samples,
    )
    # Saved in TrainState so a resume must replay the same schedule.
    args.logits_load_corpus_manifest_hash = manifest["hash"]
    return {
        **result[0],
        "manifest": manifest,
        "corpus": True,
        "available": manifest["lanes"] * manifest["lane_samples"],
        "groups": [],
        "hole": None,
        "passes": 1,
        "readers": [],
    }


def ensure_replay_frontier(args: Any) -> None:
    """Agree on all ranks that the next iteration's samples are published.

    Collective only when the next iteration would cross the known frontier: world
    rank 0 lists once and broadcasts newly published groups, so every rank either
    continues or raises the same exhaustion error. Never sleeps or polls.
    """
    args = runtime_options(args)
    from megatron.core.num_microbatches_calculator import get_current_global_batch_size

    need = args.consumed_train_samples + get_current_global_batch_size()
    if need <= _PLAN["available"]:
        return
    if args.logits_load_shuffle_shards is None and not _PLAN.get("corpus"):
        # Only a sequential replay plan grows.
        rank = dist.get_rank() if dist.is_initialized() else 0
        result = [None]
        if rank == 0:
            try:
                storage = Storage(args.logits_load_directory)
                groups, hole = discover_groups(storage, _PLAN["metadata"])
                known = _PLAN["groups"]
                if groups[: len(known)] != known:
                    raise RuntimeError("Previously published offline KD data changed during replay")
                result[0] = {"groups": groups[len(known) :], "hole": hole}
            except Exception as error:
                result[0] = {"error": f"{type(error).__name__}: {error}"}
        if dist.is_initialized():
            dist.broadcast_object_list(result, src=0)
        if "error" in result[0]:
            raise RuntimeError(result[0]["error"])
        new_groups = result[0]["groups"]
        _PLAN["groups"].extend(new_groups)
        _PLAN["available"] += sum(end - start for start, end in new_groups)
        for reader in _PLAN["readers"]:
            reader.extend(new_groups)
        if rank == 0 and result[0]["hole"] is not None and result[0]["hole"] != _PLAN["hole"]:
            print(f"WARNING: offline KD v3 cache: {describe_hole(result[0]['hole'])}", flush=True)
        _PLAN["hole"] = result[0]["hole"]
    if need > _PLAN["available"]:
        detail = describe_hole(_PLAN["hole"])
        raise RuntimeError(
            f"Offline KD cache exhausted at {_PLAN['available']} samples; requested {need}"
            + (f" ({detail})" if detail else "")
        )


def before_train_step(args: Any) -> None:
    """Agree on the replay frontier at the top of each training iteration (collective)."""
    args = runtime_options(args)
    initialize_replay(args)  # Once, collectively, before the first replay batch.
    ensure_replay_frontier(args)


def use_hybrid_layout() -> None:
    """Called by the hybrid entrypoint: replay must use its CP layouts."""
    global _HYBRID_LAYOUT
    _HYBRID_LAYOUT = True


class _ContextParallelReplay:
    """Serve replay batches to every CP rank while only CP rank 0 reads storage.

    CP rank 0 maps the teacher targets for every CP rank in its prefetch thread;
    this iterator scatters each rank its inputs and its own target shard. The
    reader is created on first use, after the replay plan has been agreed.
    """

    def __init__(self, source_factory: Callable[[], Any] | None, cp_rank: int, cp_size: int):
        self.source_factory = source_factory
        self._source = None
        self.cp_rank = cp_rank
        self.cp_size = cp_size
        if cp_size > 1:
            from megatron.core import parallel_state as mpu

            self.group = mpu.get_context_parallel_group()
            self.src = dist.get_global_rank(self.group, 0)

    @property
    def source(self) -> Any:
        """The replay iterator on CP rank 0, created on first use."""
        if self._source is None and self.source_factory is not None:
            self._source = self.source_factory()
        return self._source

    @property
    def reader(self) -> ReplayReader | None:
        """The underlying reader on CP rank 0."""
        return getattr(self.source, "reader", None)

    def __iter__(self) -> "_ContextParallelReplay":
        return self

    @staticmethod
    def _for_rank(batch: dict, rank: int) -> dict:
        local = dict(batch)
        for key in ("_kd_values", "_kd_indices", "_kd_tail"):
            if key in local:
                local[key] = local[key][rank]
        return local

    def __next__(self) -> dict:
        if self.cp_size == 1:
            return self._for_rank(next(self.source), 0)
        payload = None
        if self.cp_rank == 0:
            try:
                batch = next(self.source)
                payload = [self._for_rank(batch, rank) for rank in range(self.cp_size)]
            except Exception as error:
                # Fail every CP rank together instead of leaving peers in the collective.
                payload = [{"_kd_error": f"{type(error).__name__}: {error}"}] * self.cp_size
        received = [None]
        dist.scatter_object_list(received, payload, src=self.src, group=self.group)
        if "_kd_error" in received[0]:
            raise RuntimeError(received[0]["_kd_error"])
        return received[0]

    def close(self) -> None:
        """Stop the reader's streams."""
        if self._source is not None:
            self._source.close()


def _has_mtp_layers(args: Any, mpu: Any, vp_stage: int | None) -> bool:
    """Whether this stage holds MTP layers, which read the batch like Megatron's loaders."""
    if not getattr(args, "mtp_num_layers", None):
        return False
    from megatron.core.transformer.multi_token_prediction import mtp_on_this_rank

    return mtp_on_this_rank(
        layout=args.pipeline_model_parallel_layout,
        mtp_num_layers=args.mtp_num_layers,
        ignore_virtual=False,
        vp_stage=vp_stage,
        pp_group=mpu.get_pipeline_model_parallel_group(),
    )


def build_replay_loader(
    args: Any, consumed: int, vp_stage: int | None = None
) -> torch.utils.data.DataLoader | None:
    """Build already-batched replay without applying the ordinary sampler."""
    args = runtime_options(args)
    from megatron.core import parallel_state as mpu
    from megatron.core.num_microbatches_calculator import get_num_microbatches

    if mpu.get_tensor_model_parallel_rank() != 0:
        return None
    is_first_stage = _is_pipeline_first_stage(mpu, vp_stage)
    is_last_stage = _is_pipeline_last_stage(mpu, vp_stage)
    if not (
        is_first_stage
        or is_last_stage
        or args.sft
        or args.dataloader_inter_document_masking
        or _has_mtp_layers(args, mpu, vp_stage)
    ):
        return None
    cp_rank = mpu.get_context_parallel_rank()
    cp_size = args.context_parallel_size

    vocab_size = tokenizer_vocab_size()  # Every stored index is a real token.

    def source_factory() -> ReplayIterator:
        options = dict(
            targets=is_last_stage,
            decode_threads=args.logits_load_decode_threads,
            prefetch_depth=args.logits_load_msc_prefetch_depth,
            vocab_size=vocab_size,
        )
        if _PLAN.get("corpus"):
            manifest = _PLAN["manifest"]
            reader = CorpusReader(manifest["config"]["corpus"], manifest, **options)
        else:
            reader = ReplayReader(
                Storage(args.logits_load_directory),
                _PLAN["metadata"],
                _PLAN["groups"],
                shuffle=args.logits_load_shuffle_shards is not None,
                seed=args.logits_load_shuffle_shards or 0,
                passes=_PLAN["passes"],
                **options,
            )
        _PLAN["readers"].append(reader)
        return ReplayIterator(
            reader,
            consumed=consumed,
            dp_rank=mpu.get_data_parallel_rank(),
            dp_size=mpu.get_data_parallel_world_size(),
            micro_batch_size=args.micro_batch_size,
            seq_length=args.seq_length,
            num_microbatches=get_num_microbatches,
            prefetch=True,
            fixed_microbatches=getattr(args, "rampup_batch_size", None) is None,
            cp_size=cp_size,
            layout=layout_options(args, hybrid=_HYBRID_LAYOUT),
            divisor=student_padding_divisor(args),
        )

    iterator = _ContextParallelReplay(source_factory if cp_rank == 0 else None, cp_rank, cp_size)
    _ITERATORS.append(iterator)

    class Dataset(torch.utils.data.IterableDataset):
        def __iter__(self):
            return iterator

    # Iterator creation must not consume the default CPU RNG restored from a checkpoint.
    loader_generator = torch.Generator()
    loader_generator.manual_seed(torch.initial_seed())
    return torch.utils.data.DataLoader(
        Dataset(), batch_size=None, pin_memory=True, num_workers=0, generator=loader_generator
    )


def on_tp0_batch(batch: dict, *, hybrid: bool = False, vp_stage: int | None = None) -> dict:
    """Entrypoint hook on TP rank 0, right after ``next(data_iterator)``.

    Dumping captures the raw batch; replay strips this CP rank's targets from the
    model batch and holds them until :func:`stage_targets`.
    """
    global _PENDING_TARGETS
    from megatron.core import parallel_state as mpu

    from .config import get_args

    args = get_args()
    if getattr(args, "logits_save_inputs", False):
        capture_dump_batch(batch, hybrid=hybrid, vp_stage=vp_stage)
    if getattr(args, "logits_load_inputs", False) and "_kd_sample_ids" in batch:
        batch, sidecar = prepare_replay_batch(batch)
        if _is_pipeline_last_stage(mpu, vp_stage):
            _PENDING_TARGETS = sidecar
    return batch


def stage_targets(*, vp_stage: int | None = None) -> None:
    """Entrypoint hook at the end of ``get_batch`` on every rank that reaches it.

    Broadcasts the pending targets to the final stage's TP ranks and stages them
    for :func:`take_targets` in the same forward step.
    """
    global _PENDING_TARGETS, _STAGED_TARGETS
    from megatron.core import parallel_state as mpu

    if not _is_pipeline_last_stage(mpu, vp_stage):
        return
    pending, _PENDING_TARGETS = _PENDING_TARGETS, None
    _STAGED_TARGETS = broadcast_targets(pending, vp_stage=vp_stage)


def take_targets() -> dict | None:
    """Entrypoint hook in ``forward_step`` after the model call.

    Binds the staged targets to this forward's student logits for its loss closure.
    Reruns re-read the cached batch, so targets are re-staged rather than lost.
    """
    global _STAGED_TARGETS
    staged, _STAGED_TARGETS = _STAGED_TARGETS, None
    return bind_student_logits(staged)


def capture_dump_batch(batch: dict, *, hybrid: bool = False, vp_stage: int | None = None) -> None:
    """Call before the entrypoint mutates its CPU dataloader batch."""
    from megatron.core import parallel_state as mpu

    from .saver import get_logits_saver

    saver = get_logits_saver()
    if saver is not None and hasattr(saver, "capture") and _is_pipeline_last_stage(mpu, vp_stage):
        saver.capture(batch, hybrid=hybrid)


def bind_dump_layout(cp_batch, *, pg_collection, vp_stage: int | None = None) -> None:
    """Pair the raw teacher input with Core's actual output-boundary token indices."""
    from megatron.core import parallel_state as mpu

    from .saver import get_logits_saver

    if not _is_pipeline_last_stage(mpu, vp_stage) or mpu.get_tensor_model_parallel_rank() != 0:
        return
    saver = get_logits_saver()
    if saver is not None and hasattr(saver, "bind_producer_layout"):
        saver.bind_producer_layout(cp_batch, pg_collection=pg_collection)


def replay_batch_options() -> dict:
    """Native student batching derives its attention layout from the saved contract.

    Isolated documents use Core's SFT partition consistently for input and target
    views, even when the teacher originally used inter-document pretraining.
    """
    from .config import get_args

    if _PLAN is None:
        raise RuntimeError("Initialize V3 replay before requesting batch options")
    args = get_args()
    return {
        "seq_length": args.seq_length,
        "has_cu_seqlens": args.sft or args.dataloader_inter_document_masking,
        "create_attention_mask_in_dataloader": args.create_attention_mask_in_dataloader,
    }


def prepare_replay_batch(batch: dict) -> tuple[dict, dict | None]:
    """Separate this CP rank's already-mapped targets from the model batch fields."""
    from .config import get_args

    args = get_args()
    result = dict(batch)
    sidecar = None
    if "_kd_values" in batch:
        sidecar = {
            "values": batch["_kd_values"],
            "indices": batch["_kd_indices"],
            "tail": batch["_kd_tail"],
            "sample_ids": batch["_kd_sample_ids"],
        }
    segment_ids = result.pop("_kd_segment_ids", None)
    for key in ("_kd_values", "_kd_indices", "_kd_tail", "_kd_sample_ids"):
        result.pop(key, None)
    if args.create_attention_mask_in_dataloader:
        # Causal attention within the stored segments (EOD-reset documents, or one
        # segment per causal sample); True marks a masked pair, as in Megatron.
        length = segment_ids.shape[-1]
        causal = torch.ones(length, length, dtype=torch.bool).tril()
        allowed = causal & (segment_ids[:, :, None] == segment_ids[:, None, :])
        result["attention_mask"] = (~allowed).unsqueeze(1)
    return result, sidecar


def broadcast_targets(sidecar: dict | None, *, vp_stage: int | None = None) -> dict | None:
    """Broadcast targets only among the final pipeline stage's TP ranks."""
    from megatron.core import parallel_state as mpu

    if not _is_pipeline_last_stage(mpu, vp_stage):
        return None
    source = mpu.get_tensor_model_parallel_src_rank()
    group = mpu.get_tensor_model_parallel_group()
    fields = ("values", "indices", "tail")
    header = [
        (
            None
            if sidecar is None
            else (
                tuple(sidecar["values"].shape),
                [sidecar[field].dtype for field in fields],
                sidecar["sample_ids"],
            )
        )
    ]
    if dist.is_initialized():
        dist.broadcast_object_list(header, src=source, group=group)
    if header[0] is None:
        return None  # Ordinary validation data does not carry cached targets.
    shape, dtypes, ids = header[0]
    device = torch.cuda.current_device()
    if sidecar is None:
        shapes = (shape, shape, shape[:-1])
        sidecar = {
            field: torch.empty(size, dtype=dtype, device=device)
            for field, size, dtype in zip(fields, shapes, dtypes)
        }
        sidecar["sample_ids"] = ids
    else:
        sidecar = dict(sidecar)
        for field in fields:
            tensor = sidecar[field]
            if torch.cuda.is_available() and tensor.device.type == "cpu" and not tensor.is_pinned():
                tensor = tensor.pin_memory()
            sidecar[field] = tensor.to(device, non_blocking=True)
    if dist.is_initialized():
        for field in fields:
            dist.broadcast(sidecar[field], src=source, group=group)
    # Decoded indices travel as int32; torch.gather in the loss needs int64.
    sidecar["indices"] = sidecar["indices"].long()
    return sidecar


def bind_student_logits(sidecar: dict | None) -> dict | None:
    """Own the current forward's differentiable logits in its loss closure."""
    if sidecar is None:
        return None
    from .loss import get_student_logits_capture

    return {**sidecar, "logits": get_student_logits_capture().pop()}


def saver_class(args: Any) -> type:
    """The teacher saver for a dump: a corpus source, or a replay cache."""
    args = runtime_options(args)
    from .saver import CorpusLogitsSaver, PairedLogitsSaver

    if getattr(args, "logits_save_corpus_source", None):
        return CorpusLogitsSaver
    return PairedLogitsSaver


def begin_attempt() -> None:
    """Discard provisional saver data before a train-step attempt (rerun-safe dumps)."""
    from .saver import get_logits_saver

    saver = get_logits_saver()  # None off the last pipeline stage.
    if saver is not None:
        saver.begin_attempt()


def commit_attempt() -> None:
    """Commit the accepted train-step attempt's saver data."""
    from .saver import get_logits_saver

    saver = get_logits_saver()
    if saver is not None:
        saver.commit_attempt()


def finish_dump() -> None:
    """Flush the final teacher tail synchronously after draining async writes."""
    from .saver import get_logits_saver

    saver = get_logits_saver()  # None off the last pipeline stage.
    if saver is not None:
        saver.initialize()
        saver.finish()


def reset_runtime() -> None:
    """Clear replay state when Megatron is torn down or restarted in-process."""
    global _PLAN, _HYBRID_LAYOUT, _PENDING_TARGETS, _STAGED_TARGETS
    from .corpus_runtime import reset_corpus_runtime

    reset_corpus_runtime()
    _PENDING_TARGETS = _STAGED_TARGETS = None
    for iterator in _ITERATORS:
        try:
            iterator.close()
        except Exception:
            pass
    _ITERATORS.clear()
    if _PLAN is not None:
        for reader in _PLAN.get("readers", []):
            try:
                reader.close()
            except Exception:
                pass
    _PLAN = None
    _HYBRID_LAYOUT = False
    from . import loss, saver

    active_saver = getattr(saver, "_ACTIVE_LOGITS_SAVER", None)
    if hasattr(active_saver, "close"):  # Only paired savers own a result manager.
        try:
            active_saver.close()
        except Exception:
            pass
    saver._ACTIVE_LOGITS_SAVER = None
    loss._ACTIVE_STUDENT_LOGITS_CAPTURE = None
