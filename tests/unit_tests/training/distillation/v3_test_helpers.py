# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Shared helpers and fixtures for offline KD v3 unit tests."""

import collections
import contextlib
import json
import threading
import types

import torch
import torch.distributed as dist

import megatron.core.num_microbatches_calculator as num_microbatches_calculator
import megatron.core.parallel_state as mpu
import megatron.training
import megatron.training.global_vars as global_vars
from megatron.training.distillation import corpus_saver
from megatron.training.distillation import utils as distillation_utils
from megatron.training.distillation import v3_format as codec
from megatron.training.distillation import v3_replay as replay
from megatron.training.distillation import v3_runtime, v3_saver, v3_storage
from megatron.training.distillation.format import arrow
from megatron.training.distillation.format import corpus as corpus_format

Storage = v3_storage.Storage

# Small blocks so every file has several and block boundaries are exercised.
TEST_BLOCK_BYTES = 256
# The test tokenizer's vocabulary: large enough for the u16+u8 index encoding.
TEST_VOCAB = {f"t{i}": i for i in range(1 << 17)}


def flush_path(begin: int, finish: int, name: str = v3_storage.INDEX) -> str:
    """A replay flush object for teacher iterations ``[begin, finish)``."""
    return f"{v3_storage.flush_dir(v3_storage.REPLAY, begin, finish)}/{name}"


def part_path(rank: int, begin: int, finish: int) -> str:
    """One teacher DP writer's replay part."""
    return flush_path(begin, finish, v3_storage.part_name(rank))


def read_part_index(storage: Storage, rank: int, begin: int, finish: int) -> dict:
    """One writer's part entry (``path``, ``schema``, ``size``, ``blocks``) of a flush."""
    return v3_storage.read_group(storage, (begin, finish))["parts"][rank]


def read_meta(storage: Storage, span: tuple[int, int]) -> dict:
    return v3_storage.read_meta(storage, span)


def group_schema(storage: Storage, span: tuple[int, int], part: dict) -> str:
    """The base64 Arrow schema a flush index shares with one of its parts."""
    return v3_storage.read_group(storage, span)["schemas"][part["schema"]]


def inputs(ids: list[int], length: int = 8, packed: bool = False) -> dict:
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


def tail_masked(ids: list[int], packed: bool = False) -> dict:
    """Packed samples whose documents end with a zero-weight position (padding-like)."""
    batch = inputs(ids, packed=packed)
    batch["position_ids"] = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]).expand(len(ids), -1)
    batch["loss_mask"][:, [3, 7]] = 0
    return batch


def settings(
    dp: int = 2,
    mbs: int = 2,
    gbs: int = 8,
    *,
    contract: dict | None = None,
    recorded: dict | None = None,
    provenance: dict | None = None,
) -> dict:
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


def scored(tokens: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """Identity targets as replayed: rows exist only where the loss weight is nonzero."""
    return torch.where(loss_mask != 0, tokens.long(), 0)


def make_record(captured: dict, contract: dict) -> tuple:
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


def write_flush(
    storage: Storage,
    metadata: dict,
    rank: int,
    begin: int,
    finish: int,
    *,
    gbs: int = 8,
    packed: bool = False,
    source=None,
    block_bytes: int = TEST_BLOCK_BYTES,
    vocab_size: int = len(TEST_VOCAB),
    dp: int = 2,
    mbs: int = 2,
) -> dict:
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
    return {"path": v3_storage.part_name(rank), **part}


def write_cache(
    root,
    dp: int = 2,
    mbs: int = 2,
    gbs: int = 8,
    iterations: int = 4,
    bundle: int = 2,
    packed: bool = False,
    contract: dict | None = None,
    provenance: dict | None = None,
    metadata: dict | None = None,
    start: int = 0,
    source=None,
    vocab_size: int = len(TEST_VOCAB),
    block_bytes: int = TEST_BLOCK_BYTES,
) -> tuple[Storage, dict]:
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
                    block_bytes=block_bytes,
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


def groups(storage: Storage, metadata: dict) -> list[tuple[int, int]]:
    return replay.discover_groups(storage, metadata)[0]


def reader(storage: Storage, metadata: dict, **kwargs) -> replay.ReplayReader:
    return replay.ReplayReader(storage, metadata, groups(storage, metadata), **kwargs)


def ids_of(samples: list[dict]) -> list[int]:
    return [s["sample_id"] for s in samples]


def replay_order(start: int, end: int, gbs: int = 8, writers: int = 2, mbs: int = 2) -> list[int]:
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


def read_blocks(data: bytes, part: dict, *, inputs_only: bool = False) -> list:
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


def roundtrip(
    record: dict,
    values: torch.Tensor,
    indices: torch.Tensor,
    tail: torch.Tensor,
    *,
    vocab_size: int = 1 << 17,
    block_bytes: int = 1 << 20,
) -> tuple:
    """Write one file of these samples and decode every block back."""
    batch = arrow.samples_batch(record, values, indices, tail, vocab_size=vocab_size)
    data, part = arrow.write_file([batch], settings(), block_bytes=block_bytes)
    decoded = [arrow.decode_block(b, vocab_size=vocab_size) for b in read_blocks(data, part)]
    return data, part, decoded


def target_roundtrip(
    values: torch.Tensor, indices: torch.Tensor, tail: torch.Tensor, *, vocab_size: int
) -> tuple:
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


def batch_targets(batch) -> tuple:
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


def packed_capture(weights: list[float], *, bounds: tuple[int, ...] = (0, 4, 8)) -> dict:
    """One packed sample of 8 tokens with explicit loss weights."""
    source = inputs([3], packed=True)
    source["cu_seqlens"] = torch.tensor([list(bounds)])
    source["position_ids"] = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])  # SFT restarts per document.
    source["loss_mask"] = torch.tensor([weights], dtype=torch.float32)
    return codec.capture_batch(source)


class CountingStorage(Storage):
    """Local storage that records every ranged read."""

    def __init__(self, root):
        super().__init__(str(root))
        self.reads = []

    def read_range(self, name: str, offset: int, size: int) -> bytes:
        self.reads.append((name, offset, size))
        return super().read_range(name, offset, size)


def make_runtime_args() -> types.SimpleNamespace:
    """Default argument namespace for isolated v3 runtime/saver/corpus tests."""
    return types.SimpleNamespace(
        logits_load_inputs=True,
        logits_save_inputs=False,
        logits_save_directory=None,
        logits_load_directory=None,
        logits_save_corpus_source=None,
        logits_save_corpus_root=None,
        logits_load_corpus_blend=None,
        logits_load_corpus_manifest_hash=None,
        logits_load_shuffle_shards=7,
        logits_load_decode_threads=2,
        logits_load_msc_prefetch_depth=2,
        logits_load_replay_end=None,
        logits_load_ignore_errors=False,
        seq_length=8,
        context_parallel_size=1,
        sequence_packing_scheduler=None,
        dynamic_context_parallel=False,
        use_varlen_dataset=False,
        consumed_train_samples=0,
        sft=False,
        dataloader_type="single",
        dataloader_inter_document_masking=False,
        reset_attention_mask=False,
        create_attention_mask_in_dataloader=False,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        micro_batch_size=2,
        global_batch_size=8,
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
        mtp_num_layers=None,
        seed=1234,
        split="99,1,0",
        params_dtype=torch.bfloat16,
    )


@contextlib.contextmanager
def runtime_environment_context(monkeypatch):
    """Patch process-group/training boundaries cleanly via monkeypatch and reset v3 runtime."""
    args = make_runtime_args()
    tokenizer = types.SimpleNamespace(
        vocab=TEST_VOCAB, vocab_size=len(TEST_VOCAB), eod=2, pad=-1, bos=None, eos=None
    )

    monkeypatch.setattr(megatron.training, "get_args", lambda: args)
    monkeypatch.setattr(megatron.training, "get_tensorboard_writer", lambda: None)
    monkeypatch.setattr(megatron.training, "get_tokenizer", lambda: tokenizer)
    monkeypatch.setattr(global_vars, "is_run_config_initialized", lambda: False)
    monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", None)

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_src_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_context_parallel_group", lambda: None)
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_data_parallel_world_size", lambda: 2)
    monkeypatch.setattr(mpu, "is_pipeline_first_stage", lambda **kw: True)
    monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda **kw: True)

    monkeypatch.setattr(num_microbatches_calculator, "get_num_microbatches", lambda: 2)
    monkeypatch.setattr(
        num_microbatches_calculator, "get_current_global_batch_size", lambda: args.global_batch_size
    )

    monkeypatch.setattr(distillation_utils, "_broadcast_without_pp", lambda factory: factory())
    monkeypatch.setattr(
        distillation_utils,
        "_blend_identifiers",
        lambda _args: {"kind": "blend", "blend": [[1.0, "corpus"]]},
    )

    monkeypatch.setattr(v3_saver, "get_num_microbatches", lambda: 2)
    monkeypatch.setattr(v3_saver, "get_tensorboard_writer", lambda: None)
    monkeypatch.setattr(v3_saver, "get_tokenizer", lambda: tokenizer)
    monkeypatch.setattr(v3_saver, "get_args", lambda: args)
    monkeypatch.setattr(corpus_saver, "get_args", lambda: args)

    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **kw: None)

    v3_runtime.reset_runtime()
    try:
        yield args
    finally:
        v3_runtime.reset_runtime()


def dump_args(args: types.SimpleNamespace) -> types.SimpleNamespace:
    args.logits_load_inputs = False
    args.logits_load_shuffle_shards = None
    args.logits_save_inputs = True
    args.logits_save_directory = "/dump"
    args.mtp_num_layers = None
    return args


def corpus_args(args: types.SimpleNamespace, tmp_path, name: str = "web") -> types.SimpleNamespace:
    dump_args(args)
    args.logits_save_directory = str(tmp_path)
    args.logits_save_corpus_source = name
    args.save = str(tmp_path / "progress" / name)
    args.data_path = ["web_text"]
    args.mock_data = False
    args.eval_iters = 0
    args.train_samples = None
    return args


def teacher_saver(tmp_path, dp_size: int = 2) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        dp_size=dp_size,
        cp_size=1,
        metadata_dict={
            "saver": {"k": 1, "p": None, "min_k": 1, "save_dtype": "fp32"},
            "identifiers": {"seed": 7},
        },
        save_dir=str(tmp_path),
    )


def teacher_cache(tmp_path, args: types.SimpleNamespace, **kwargs) -> tuple[Storage, dict]:
    saver = teacher_saver(tmp_path)
    shared = v3_runtime._dump_settings(saver)
    shared["contract"]["first_iteration"] = kwargs.pop("first_iteration", 0)
    return write_cache(tmp_path, metadata=shared, **kwargs)


def replay_cache(
    tmp_path, args: types.SimpleNamespace, *, iterations: int = 4
) -> tuple[Storage, dict]:
    """Create a runtime-compatible cache."""
    contract = {"tokenizer": v3_runtime.tokenizer_identity()}
    storage, metadata = write_cache(tmp_path, iterations=iterations, contract=contract)
    args.logits_load_directory = str(tmp_path)
    return storage, metadata


def build_loader_iterator(args: types.SimpleNamespace, consumed: int):
    loader = v3_runtime.build_replay_loader(args, consumed=consumed)
    return iter(loader.dataset)


@contextlib.contextmanager
def shared_flush(batches):
    """Build the same small descriptor that a teacher hands to its async worker."""
    from megatron.training.distillation.v3_buffer import SharedFlushBuffer

    buffer = SharedFlushBuffer(max_bytes=16 << 20)
    try:
        for batch in batches:
            buffer.append(batch)
        yield buffer.take()
    finally:
        buffer.close()


def finalizing_saver(cls, dp_size: int = 1):
    """A writer-rank saver with only the state the flush finalizer and writers use."""
    saver = cls.__new__(cls)
    saver.tp_rank = saver.cp_rank = saver.dp_rank = 0
    saver.dp_size = dp_size
    saver._results, saver._failure_event = {}, threading.Event()
    saver._pending_writes = collections.OrderedDict()
    return saver


def corpus_source(
    root,
    name: str,
    *,
    samples: int,
    iterations: int,
    base: int = 0,
    contract: dict | None = None,
    metadata: dict | None = None,
) -> dict:
    """Write a corpus source whose sample ``i`` has tokens (base + i) * 100 + position."""
    metadata = metadata or settings(contract=contract)
    metadata["recorded"].pop("train_samples", None)
    metadata["recorded"].pop("split", None)
    for key in codec.REPLAY_KEYS:
        metadata["contract"].pop(key, None)
    metadata["contract"]["num_samples"] = samples  # Required for corpus sources.
    storage = Storage(str(root / name))
    for begin in range(0, iterations, 2):
        end = min(begin + 2, iterations)
        directory = v3_storage.flush_dir(v3_storage.CHUNK, begin, end)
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
            path = v3_storage.part_name(rank)
            storage.write(f"{directory}/{path}", data)
            parts.append({"path": path, **part})
        schemas, parts = arrow.share_schemas(parts)
        corpus_format.publish_chunk(
            storage,
            directory,
            {
                "chunk_version": corpus_format.CHUNK_VERSION,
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


def blend_config(root, **overrides) -> dict:
    return {"corpus": str(root), "seed": 1, "lanes": 4} | {
        "sources": {"web": 3, "math": 1},
        **overrides,
    }


def two_sources(root, **contract) -> None:
    corpus_source(root, "web", samples=32, iterations=4, contract=contract)
    corpus_source(root, "math", samples=16, iterations=2, base=500, contract=contract)
