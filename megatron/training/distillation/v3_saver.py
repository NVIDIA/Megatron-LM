# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Paired-input saver extending the existing sparse target hook and async queue."""

import json
import multiprocessing as mp
import os
import socket
import uuid
from collections import OrderedDict
from typing import Any, Callable

import torch
import torch.distributed as dist

from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.training import get_tensorboard_writer, get_tokenizer

from .format.arrow import samples_batch, share_schemas
from .format.contract import LOGPROB_SENTINEL
from .logits_saver import LogitsSaverHooks
from .v3_format import MAX_VOCAB_SIZE, capture_batch, finalize_record, join_inputs, tail_logprob
from .v3_options import get_args
from .v3_replay import layout_options, token_map
from .v3_storage import INDEX, REPLAY, Storage, flush_dir, part_name

TRACKER = "latest_checkpointed_iteration.txt"


def _checkpoint_worker_alive() -> bool:
    """Whether the persistent async checkpoint worker can still release shared memory."""
    from megatron.training import async_utils

    queue = getattr(async_utils, "_async_calls_queue", None)
    process = getattr(getattr(queue, "persistent_caller", None), "process", None)
    return process is None or process.is_alive()


class PairedLogitsSaver(LogitsSaverHooks):
    """Reuse teacher top-K extraction while persisting full CPU input records."""

    # Flush directories are ``<flush_kind>-<start>-<end>`` (see v3_storage).
    flush_kind = REPLAY

    _max_vocab_size = MAX_VOCAB_SIZE

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        from megatron.training.global_vars import get_run_config

        # MTP runs the output layer before the main head (see process_mtp_loss): once per
        # depth while an MTP loss is active, and once more for MTP self-distillation's
        # main-head targets. Only the main head's output is stored.
        transformer = get_run_config().model.transformer
        ce = getattr(transformer, "mtp_ce_loss_weight", 1.0) > 0
        kl = getattr(transformer, "mtp_kl_loss_weight", 0.0) > 0
        self._configured_mtp_outputs = (
            self._mtp_num_layers + int(kl) if self._mtp_num_layers and (ce or kl) else 0
        )
        self._mtp_outputs = self._configured_mtp_outputs
        # Hooks are installed before load_checkpoint restores the sample cursor.
        # Initialize the cache generation only when training is about to start.
        self._initialized = False
        self._captured = []
        self._pending_input = None
        self._iteration_records = None
        self._attempt_microbatch = 0
        # Writers report each upload through a Manager dict, which can travel through the
        # persistent worker's request queue; the flush finalizer collects the reports.
        self._result_manager = mp.Manager() if self.tp_rank == self.cp_rank == 0 else None
        self._results = self._result_manager.dict() if self._result_manager else None
        self._last_flush = None
        self._shared_buffer = None

    def attach_hooks(self, model: Any) -> None:
        """Attach output hooks and skip MTP outputs only when this stage runs MTP."""
        super().attach_hooks(model)
        # Under custom PP layouts, MTP can live on an earlier stage while the main
        # output_layer runs here with mtp_process=False (see GPTModel/HybridModel.forward).
        self._mtp_outputs = (
            self._configured_mtp_outputs if getattr(model, "mtp_process", False) else 0
        )

    def initialize(self) -> None:
        """Initialize metadata after checkpoint restoration, once per run."""
        if self._initialized:
            return
        from .v3_runtime import initialize_dump_metadata, tokenizer_vocab_size

        # Targets are normalized over the tokenizer's vocabulary, excluding padding.
        self._real_vocab_size = tokenizer_vocab_size()
        self.metadata_dict = initialize_dump_metadata(self)
        self._meta_bytes = json.dumps(self.metadata_dict, sort_keys=True).encode()
        # Size the shared-memory share before any writer on this node has allocated.
        local_writers = self._local_writer_count()
        if self.tp_rank == self.cp_rank == 0:
            from .v3_buffer import shared_memory_budget

            self._shared_memory_budget = shared_memory_budget(local_writers)
        self._initialized = True

    def _local_writer_count(self) -> int:
        """Count the writers on this node; every last-stage rank joins once per run."""
        if not dist.is_initialized():
            return 1
        from megatron.core import parallel_state as mpu

        if not mpu.model_parallel_is_initialized():
            return 1
        group = mpu.get_tensor_and_data_parallel_group(with_context_parallel=True)
        host = socket.gethostname()
        entries = [None] * dist.get_world_size(group)
        dist.all_gather_object(entries, (host, self.tp_rank == self.cp_rank == 0), group=group)
        return max(1, sum(1 for name, writer in entries if name == host and writer))

    def capture(self, batch: dict, *, hybrid: bool = False) -> None:
        """Capture the complete input before pipeline-stage fields are cleared."""
        if self.tp_rank != 0:
            return
        inputs = capture_batch(batch)
        mapping = token_map(inputs, self.cp_rank, self.cp_size, **self._layout_options(hybrid))
        self._pending_input = (inputs, mapping)

    def _process_single_microbatch(self, logits: torch.Tensor) -> tuple | None:
        """Also return each row's fp32 tail log probability, taken before downcasting."""
        result = self._topk_logprobs(logits)
        if result is None:
            return None
        values, indices = result
        return values.to(self._save_dtype), indices, tail_logprob(values)

    def _layout_options(self, hybrid: bool) -> dict:
        # The hybrid layouts come from a full TransformerConfig; build it once, not per microbatch.
        cache = self.__dict__.setdefault("_layout_cache", {})
        if hybrid not in cache:
            cache[hybrid] = layout_options(get_args(), hybrid=hybrid)
        return cache[hybrid]

    def begin_attempt(self) -> None:
        """Discard provisional data before an iteration execution or rerun."""
        self.initialize()
        self._captured.clear()
        self._iteration_records = None
        self._attempt_microbatch = 0
        self._pending_input = None
        self._curr_mtp_passes = 0
        self._topp_kept_counts = []

    def _forward_hook(self, module: Any, inputs: Any, output: Any) -> None:
        if not module.training:
            return
        if self._curr_mtp_passes < self._mtp_outputs:
            self._curr_mtp_passes += 1  # An MTP output; the main head's comes last.
            return
        self._curr_mtp_passes = 0
        logits = output[0] if isinstance(output, tuple) else output
        if self._attempt_microbatch >= get_num_microbatches():
            raise RuntimeError("Unexpected extra teacher output-layer call in one iteration")
        with torch.no_grad():
            result = self._process_single_microbatch(logits)
        self._attempt_microbatch += 1
        if result is None:
            return
        if self._pending_input is None:
            raise RuntimeError("Teacher v3 output was not paired with a captured input batch")
        captured, mapping = self._pending_input
        self._pending_input = None
        self._captured.append((captured, mapping, *result))
        if len(self._captured) == get_num_microbatches():
            self._serialize_attempt()

    def _serialize_attempt(self) -> None:
        batches, all_values, all_indices, all_tails = [], [], [], []
        for captured, mapping, values, indices, tail in self._captured:
            if tuple(mapping.shape) != tuple(values.shape[:2]):
                raise ValueError(
                    "Teacher output shape does not match its captured CP token mapping"
                )
            mapping = mapping.to(values.device)
            gathered = []
            for tensor in (mapping, values, indices, tail):
                parts = (
                    [torch.empty_like(tensor) for _ in range(self.cp_size)]
                    if self.cp_rank == 0
                    else None
                )
                if self.cp_size > 1:
                    dist.gather(tensor, parts, dst=self._cp_dst_rank_global, group=self.cp_group)
                else:
                    parts = [tensor]
                gathered.append(parts)
            if self.cp_rank != 0:
                continue
            k = values.shape[-1]
            full_values = torch.full(
                (captured["tokens"].numel(), k), LOGPROB_SENTINEL, dtype=values.dtype
            )
            full_indices = torch.zeros_like(full_values, dtype=torch.int64)
            full_tail = torch.zeros(full_values.shape[0], dtype=torch.float32)
            seen = torch.zeros(full_values.shape[0], dtype=torch.bool)
            for mapping_part, values_part, indices_part, tail_part in zip(*gathered):
                positions = mapping_part.cpu().reshape(-1)
                valid = positions >= 0
                positions = positions[valid]
                if seen[positions].any():
                    raise ValueError("Teacher CP mapping repeats cached token positions")
                seen[positions] = True
                full_values[positions] = values_part.cpu().reshape(-1, k)[valid]
                full_indices[positions] = indices_part.cpu().reshape(-1, k)[valid]
                full_tail[positions] = tail_part.cpu().reshape(-1)[valid]
            if ((~seen) & captured["loss_mask"].bool()).any():
                raise ValueError("Teacher CP output is missing unmasked target positions")
            batches.append(captured)
            all_values.append(full_values)
            all_indices.append(full_indices)
            all_tails.append(full_tail)
        if self.cp_rank == 0:
            args = get_args()
            contract = self.metadata_dict["contract"]
            joined = self._prepare_record(
                join_inputs(batches),
                torch.cat(all_values),
                torch.cat(all_indices),
                torch.cat(all_tails),
            )
            # Store the padding-free record, with target rows only where loss is applied.
            inputs, values, indices, tail = finalize_record(
                *joined,
                isolated=contract["attention_mode"] == "isolated_segments",
                eod_id=(
                    get_tokenizer().eod
                    if contract["attention_mode"] == "causal_eod_reset"
                    else None
                ),
            )
            start = args.consumed_train_samples
            end = start + get_num_microbatches() * self.dp_size * args.micro_batch_size
            self._iteration_records = {
                "start": start,
                "end": end,
                "batch": samples_batch(
                    inputs, values, indices, tail, vocab_size=self._real_vocab_size
                ),
            }
        self._captured.clear()

    def _prepare_record(self, inputs: dict, *targets: torch.Tensor) -> tuple:
        """Keep all replay samples; corpus writers remove batch fillers here."""
        return inputs, *targets

    def commit_attempt(self) -> None:
        """Commit only the final selected execution, before checkpoint flushing."""
        if self.tp_rank == 0 and self.cp_rank == 0:
            if self._iteration_records is None:
                raise RuntimeError("Teacher v3 iteration did not produce all paired records")
            if self._topp_kept_counts and (writer := get_tensorboard_writer()) is not None:
                args = get_args()
                iteration = getattr(args, "curr_iteration", None)
                if iteration is None:
                    iteration = args.iteration
                writer.add_scalar(
                    "avg-logprobs-kept",
                    sum(self._topp_kept_counts) / len(self._topp_kept_counts),
                    iteration,
                )
            record = self._iteration_records
            self._buffer_record(record)
            self._iteration_records = None
        self._topp_kept_counts.clear()

    def _flush_completed(self, key: str) -> bool:
        """Whether the worker has reported a completed upload for ``key``."""
        results = getattr(self, "_results", None)
        if results is None:
            return False
        try:
            return key in results
        except (EOFError, OSError):
            return False

    def _buffer_record(self, record: dict) -> None:
        """Keep iteration data in shared memory and only sample cursors in Python."""
        batch = record["batch"]
        if batch.num_rows:
            from .v3_buffer import SharedFlushBuffer, shared_memory_budget

            if getattr(self, "_shared_buffer", None) is None:
                budget = getattr(self, "_shared_memory_budget", None)
                self._shared_buffer = SharedFlushBuffer(
                    budget if budget is not None else shared_memory_budget(1),
                    failure_event=getattr(self, "_failure_event", None),
                    worker_alive=_checkpoint_worker_alive,
                    flush_done=self._flush_completed,
                )
            self._shared_buffer.append(batch)
        self._pending_writes[(record["start"], record["end"])] = {
            "start": record["start"],
            "end": record["end"],
        }

    def take_pending_data(self) -> tuple:
        """Transfer ownership of one flush to the existing persistent async checkpoint worker."""
        writes, self._pending_writes = self._pending_writes, OrderedDict()
        task = None
        if writes:
            gbs = get_args().global_batch_size
            start, end = min(a for a, _ in writes) // gbs, max(b for _, b in writes) // gbs
            task = {
                "key": uuid.uuid4().hex,
                "start": start,
                "end": end,
                "directory": flush_dir(self.flush_kind, start, end),
                "writer": self.dp_rank,
                "writers": self.dp_size,
                "writer_mbs": get_args().micro_batch_size,
            }
        buffer = getattr(self, "_shared_buffer", None)
        shared = buffer.take(key=task["key"]) if task is not None and buffer is not None else None
        self._last_flush = task
        return self.save_dir, shared, self._meta_bytes, task, self._results, self._failure_event

    @staticmethod
    def _write_batched_tar(
        root: str,
        shared: dict | None,
        metadata: bytes,
        task: dict | None,
        results: Any,
        failure_event: Any,
    ) -> None:
        """Stage and upload this writer's part, reporting only completed uploads.

        A writer with no rows (a corpus writer holding only final-batch fillers) reports
        no part.
        """
        if task is None:
            return
        staged = None
        try:
            if root.startswith("msc://"):
                # Persistent workers do not inherit the main process's feature flags.
                from megatron.core.msc_utils import MultiStorageClientFeature

                MultiStorageClientFeature.enable()
            part = None
            if shared is not None:
                from .v3_buffer import stage_shared_file

                staged = stage_shared_file(shared, metadata)
                path = part_name(task["writer"])
                Storage(root).upload_file(f"{task['directory']}/{path}", staged["local_path"])
                part = {"path": path, **staged["index"]}
                try:
                    os.unlink(staged["local_path"])
                except OSError as error:
                    print(f"WARNING: could not remove offline KD staging file: {error}", flush=True)
                staged = None
            results[task["key"]] = {**task, "part": part}
        except Exception:
            if staged is not None:
                print(f"Offline KD v3 retained failed upload: {staged['local_path']}", flush=True)
            if failure_event is not None:
                failure_event.set()
            raise

    def _publish_flush(self, start: int, end: int, reports: list[dict]) -> None:
        """Publish a replay flush's index once every writer has uploaded its part."""
        writers, mbs = reports[0]["writers"], reports[0]["writer_mbs"]
        if any((r["writers"], r["writer_mbs"]) != (writers, mbs) for r in reports):
            raise RuntimeError("Replay writers disagree on the writer layout")
        reports = sorted((r for r in reports if r["part"]), key=lambda report: report["writer"])
        if [report["writer"] for report in reports] != list(range(writers)):
            raise RuntimeError("Replay flush is missing writer parts")
        rows = (end - start) * get_args().global_batch_size // writers
        if any(sum(block["rows"] for block in r["part"]["blocks"]) != rows for r in reports):
            raise RuntimeError("Replay flush contains an unexpected writer row count")
        schemas, parts = share_schemas([report["part"] for report in reports])
        index = {
            "group_version": 1,
            "start_iteration": start,
            "end_iteration": end,
            "writer_mbs": mbs,
            "settings": self.metadata_dict,
            "schemas": schemas,
            "parts": parts,
        }
        Storage(self.save_dir).write(
            f"{reports[0]['directory']}/{INDEX}", json.dumps(index, separators=(",", ":")).encode()
        )

    def flush_finalize_fn(self, iteration: int) -> Callable[[], None]:
        """Confirm every writer's upload before the progress tracker advances.

        Every rank on the last pipeline stage calls this. Other stages enqueue a
        matching no-op request so the async queue's world synchronization still pairs.
        """
        task = self._last_flush
        group = src = None
        if dist.is_initialized():
            from megatron.core import parallel_state as mpu

            group = mpu.get_tensor_and_data_parallel_group(with_context_parallel=True)
            src = dist.get_process_group_ranks(group)[0]

        def finalize() -> None:
            local = None
            if self.tp_rank == self.cp_rank == 0:
                try:
                    if self._failure_event is not None and self._failure_event.is_set():
                        raise RuntimeError("Offline KD v3 upload failed")
                    if task is not None:
                        local = self._results.pop(task["key"], None)
                        if local is None:
                            raise RuntimeError("Offline KD v3 writer exited without a report")
                        buffer = getattr(self, "_shared_buffer", None)
                        if buffer is not None:
                            buffer.mark_completed(task["key"])
                except Exception as error:
                    local = {"error": f"{type(error).__name__}: {error}"}
            leader = group is None or dist.get_rank() == src
            gathered = [local]
            if group is not None:
                gathered = [None] * dist.get_world_size(group) if leader else None
                dist.gather_object(local, gathered, dst=src, group=group)
            outcome = [None]
            if leader:
                try:
                    reports = [report for report in gathered if report is not None]
                    errors = [report["error"] for report in reports if "error" in report]
                    if errors:
                        raise RuntimeError("; ".join(errors))
                    if reports:
                        if len(reports) != self.dp_size:
                            raise RuntimeError("Missing offline KD v3 writer reports")
                        starts = {report["start"] for report in reports}
                        if len(starts) != 1 or any(r["end"] != iteration for r in reports):
                            raise RuntimeError("Offline KD v3 writers disagree on the flush")
                        self._publish_flush(starts.pop(), iteration, reports)
                    outcome[0] = {}
                except Exception as error:
                    outcome[0] = {"error": f"{type(error).__name__}: {error}"}
            if group is not None:
                dist.broadcast_object_list(outcome, src=src, group=group)
            if "error" in outcome[0]:
                raise RuntimeError(outcome[0]["error"])

        return finalize

    def close(self) -> None:
        """Release registered hooks and shut down the result manager (idempotent)."""
        if getattr(self, "_hook_handles", None) or getattr(self, "_loss_overrides", None):
            self.remove_hooks()
        buffer = getattr(self, "_shared_buffer", None)
        if buffer is not None:
            self._shared_buffer = None
            buffer.close()
        manager = getattr(self, "_result_manager", None)
        if manager is not None:
            self._result_manager = None
            self._results = None
            try:
                manager.shutdown()
            except (EOFError, OSError):
                pass

    def finish(self) -> None:
        """Publish a final partial flush synchronously, then record a frozen dump's progress.

        A training teacher's tracker belongs to its weight checkpoints, so its final
        partial flush is simply rewritten on resume.
        """
        args = get_args()
        iteration = args.consumed_train_samples // args.global_batch_size
        request = self.take_pending_data()
        task = request[3]
        finalize = self.flush_finalize_fn(iteration)
        write_error = None
        try:
            if task is not None:
                try:
                    self._write_batched_tar(*request)
                except Exception as error:
                    write_error = error
                    if self._failure_event is not None:
                        self._failure_event.set()
            try:
                finalize()
            except Exception as error:
                if write_error is not None:
                    raise error from write_error
                raise
            if write_error is not None:
                raise write_error
            frozen = getattr(args, "freeze_all_layers", False)
            if frozen and task is not None and self.tp_rank == self.cp_rank == self.dp_rank == 0:
                Storage(args.save).write(TRACKER, str(iteration).encode())
        finally:
            self.close()
