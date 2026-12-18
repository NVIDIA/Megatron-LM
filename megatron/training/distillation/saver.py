# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Teacher-side paired input/target capture, TP top-K/top-P hooks, and async savers."""

import itertools
import json
import multiprocessing as mp
import os
import socket
import uuid
from collections import OrderedDict
from types import MethodType
from typing import Any, Callable, Optional, Tuple

import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.training import get_tensorboard_writer, get_tokenizer
from megatron.training.global_vars import get_run_config

from .config import get_args
from .format.arrow import TOKEN_COLUMNS, samples_batch, share_schemas
from .format.contract import LOGPROB_SENTINEL, MAX_VOCAB_SIZE, tail_logprob
from .format.corpus import CHUNK_VERSION, publish_chunk
from .packed import PackedLogitsLayout
from .reader import layout_options, token_map
from .storage import CHUNK, INDEX, REPLAY, Storage, flush_dir, part_name

TRACKER = "latest_checkpointed_iteration.txt"
TOKEN_FIELDS = TOKEN_COLUMNS
_INDEX_SENTINEL = -1

# Module-level reference so checkpoint/shutdown code can flush or check worker failures.
_ACTIVE_LOGITS_SAVER: Optional["TopKLogitsHooks"] = None


def get_logits_saver() -> Optional["TopKLogitsHooks"]:
    """Return the active logits saver instance, or ``None``."""
    return _ACTIVE_LOGITS_SAVER


def set_logits_saver(saver: Optional["TopKLogitsHooks"]) -> None:
    """Register (or clear) the active logits saver."""
    global _ACTIVE_LOGITS_SAVER
    _ACTIVE_LOGITS_SAVER = saver


def check_logits_saver_failure() -> None:
    """Raise if the async logits-saver background write has failed.

    ``_write_batched_tar`` runs in a persistent async worker process whose
    completion queue only ever reports "done", never "failed" -- an
    uncaught exception there silently kills the worker with no signal back
    to the main training process (see ``_failure_event`` on
    :class:`TopKLogitsHooks`). Call this once per iteration from the main
    training loop so a dead/broken logits-saver worker surfaces promptly.
    """
    saver = get_logits_saver()
    if saver is not None and saver._failure_event.is_set():
        raise RuntimeError(
            "Cached-logits saver background write failed (async worker for "
            f"save_dir='{saver.save_dir}' hit an unrecoverable error and "
            "exited). Check the worker process log for the original "
            "traceback. Aborting training rather than silently continuing "
            "with a stalled logits-saver worker."
        )


def _checkpoint_worker_alive() -> bool:
    """Whether the persistent async checkpoint worker can still release shared memory."""
    from megatron.training import async_utils

    queue = getattr(async_utils, "_async_calls_queue", None)
    process = getattr(getattr(queue, "persistent_caller", None), "process", None)
    return process is None or process.is_alive()


# ---------------------------------------------------------------------------
# Teacher-side batch capture and lossless record compaction
# ---------------------------------------------------------------------------


def attention_mode_for_layout(
    *,
    sft: bool,
    inter_document_masking: bool,
    reset_attention_mask: bool,
    create_attention_mask: bool,
) -> str:
    """Describe a Megatron dataset's effective attention path, excluding loss masking."""
    if sft or inter_document_masking:
        return "isolated_segments"
    if reset_attention_mask and create_attention_mask:
        return "causal_eod_reset"
    return "causal"


def segment_padding_divisor(*, context_parallel_size: int, sequence_parallel_tp: int) -> int:
    """Megatron SFT's per-segment padding divisor (``SFTDataset._calculate_padding_divisor``)."""
    cp_pad = 2 * context_parallel_size if context_parallel_size > 1 else 1
    return cp_pad * max(1, sequence_parallel_tp)


def int32(tensor: torch.Tensor) -> torch.Tensor:
    """Compact integers without silently wrapping values."""
    limits = torch.iinfo(torch.int32)
    if tensor.numel() and (tensor.min().item() < limits.min or tensor.max().item() > limits.max):
        raise ValueError("Offline KD input does not fit in int32")
    return tensor.detach().to(device="cpu", dtype=torch.int32).contiguous().clone()


def capture_batch(batch: dict[str, Any]) -> dict[str, Any]:
    """Own a CPU snapshot of a fixed-length dataset microbatch before TP/CP slicing.

    This is the teacher-side capture layout (dataset boundaries, padding included);
    :func:`finalize_record` converts joined captures into the stored layout.
    """
    shape = batch["tokens"].shape
    if len(shape) != 2:
        raise ValueError("Offline KD v3 initially requires fixed-length [batch, sequence] inputs")
    rows, length = shape
    payload = {"sample_offsets": torch.arange(rows + 1) * length}
    for key in TOKEN_FIELDS:
        tensor = batch[key]
        if tuple(tensor.shape) != tuple(shape):
            raise ValueError(f"Offline KD {key} shape does not match tokens")
        if key == "loss_mask":
            tensor = tensor.detach().to(device="cpu", dtype=torch.float32).clone()
            if not torch.isfinite(tensor).all() or (tensor < 0).any():
                raise ValueError("Offline KD loss weights must be finite and nonnegative")
            binary = bool(((tensor == 0) | (tensor == 1)).all())
            payload[key] = tensor.to(torch.bool) if binary else tensor
        else:
            payload[key] = int32(tensor)
        payload[key] = payload[key].reshape(-1)
    boundaries = batch.get("cu_seqlens")
    payload["cu_seqlens"] = None
    if boundaries is not None:
        if boundaries.ndim != 2 or boundaries.shape[0] != rows:
            raise ValueError("Offline KD cu_seqlens must retain its original per-sample rows")
        compact = []
        for row in boundaries:
            row = int32(row)
            # Default collate pads the metadata by repeating the final boundary.
            row = torch.unique_consecutive(row)
            if row.numel() < 2 or row[0] != 0 or row[-1] != length or (row[1:] <= row[:-1]).any():
                raise ValueError("Invalid offline KD cu_seqlens boundaries")
            compact.append(row)
        payload["cu_seqlens"] = compact
    return payload


def join_inputs(batches: list[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate captured samples without imposing teacher microbatch shapes."""
    if not batches:
        raise ValueError("Cannot serialize an empty offline KD iteration")
    result = {}
    offsets = [0]
    for batch in batches:
        offsets.extend((batch["sample_offsets"][1:] + offsets[-1]).tolist())
    result["sample_offsets"] = torch.tensor(offsets, dtype=torch.int64)
    for key in TOKEN_FIELDS:
        parts = [batch[key] for batch in batches]
        if len({part.dtype for part in parts}) > 1:
            parts = [part.float() for part in parts]  # Mixed binary/fractional weights.
        result[key] = torch.cat(parts)
    available = [batch["cu_seqlens"] is not None for batch in batches]
    if any(available) != all(available):
        raise ValueError("Mixed availability of cu_seqlens within a cache iteration")
    result["cu_seqlens"] = (
        [row for batch in batches for row in batch["cu_seqlens"]] if all(available) else None
    )
    return result


def finalize_record(
    inputs: dict[str, Any],
    values: torch.Tensor,
    indices: torch.Tensor,
    tail: torch.Tensor,
    *,
    isolated: bool,
    eod_id: int | None = None,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert joined teacher captures to the stored, padding-free record.

    Segments are the attention boundaries: each saved ``cu_seqlens`` segment when
    ``isolated``; with ``eod_id`` (EOD-reset attention), the documents ending right
    after each EOD token; else the whole sample. Within each segment, drop the trailing
    run of zero-weight positions. No kept position attends to them and they are never
    scored, so this is lossless; it removes dataset padding and trailing masked turns
    alike. Targets are kept only for the remaining positions with nonzero loss weight:
    context-only positions such as prompts need tokens but no target rows.
    """
    offsets = inputs["sample_offsets"].tolist()
    weights = inputs["loss_mask"].float()
    keep = torch.zeros(weights.numel(), dtype=torch.bool)
    segment_lengths, segment_counts = [], []
    for sample in range(len(offsets) - 1):
        start, end = offsets[sample], offsets[sample + 1]
        if isolated:
            bounds = inputs["cu_seqlens"][sample].tolist()
        elif eod_id is not None:
            ends = (torch.nonzero(inputs["tokens"][start:end] == eod_id).reshape(-1) + 1).tolist()
            bounds = [0, *(e for e in ends if e < end - start), end - start]
        else:
            bounds = [0, end - start]
        count = 0
        for a, b in zip(bounds[:-1], bounds[1:]):
            scored = torch.nonzero(weights[start + a : start + b]).reshape(-1)
            if scored.numel():
                kept = int(scored[-1]) + 1
                keep[start + a : start + a + kept] = True
                segment_lengths.append(kept)
                count += 1
        segment_counts.append(count)
    lengths = torch.tensor(segment_lengths, dtype=torch.int64)
    segment_ends = list(itertools.accumulate(segment_lengths))
    sample_ends = [segment_ends[c - 1] if c else 0 for c in itertools.accumulate(segment_counts)]
    record = {
        "sample_offsets": torch.tensor([0, *sample_ends], dtype=torch.int64),
        **{key: inputs[key][keep] for key in TOKEN_FIELDS},
        "segment_lengths": lengths.to(torch.int32),
        "segment_counts": torch.tensor(segment_counts, dtype=torch.int32),
    }
    rows = keep & (weights != 0)
    return record, values[rows], indices[rows], tail[rows]


# ---------------------------------------------------------------------------
# Shared TP-aware top-K / top-P extraction and model hook base
# ---------------------------------------------------------------------------


class TopKLogitsHooks:
    """Shared TP-aware top-K / top-P extraction and output-layer hook management."""

    _max_vocab_size = MAX_VOCAB_SIZE
    # When set, IDs at or above it (vocabulary padding) are excluded from the softmax
    # and the top-K selection, so targets are a distribution over real tokens only.
    _real_vocab_size: Optional[int] = None

    _DTYPE_MAP = {"fp16": torch.float16, "fp32": torch.float32}

    def __init__(
        self,
        save_dir: str,
        k: int,
        *,
        p: Optional[float] = None,
        min_k: int = 1,
        save_dtype: str = "fp16",
    ):
        assert k > 0, "Number of top log-probabilities to save must be positive"
        assert save_dir is not None, "Save directory must be provided"
        if save_dtype not in self._DTYPE_MAP:
            raise ValueError(
                f"save_dtype must be one of {list(self._DTYPE_MAP)}, got '{save_dtype}'"
            )
        self._save_dtype_name = save_dtype
        self._save_dtype = self._DTYPE_MAP[save_dtype]

        if p is not None and not (0.0 < p <= 1.0):
            raise ValueError(f"p must be in (0, 1] or None, got {p}")
        if min_k < 1:
            raise ValueError(f"min_k must be >= 1, got {min_k}")

        self.save_dir = save_dir
        self.k = k
        self.p = p
        self.min_k = min_k

        # Parallel state info
        self.tp_rank = parallel_state.get_tensor_model_parallel_rank()
        self.tp_size = parallel_state.get_tensor_model_parallel_world_size()
        self.tp_group = parallel_state.get_tensor_model_parallel_group()
        self.cp_rank = parallel_state.get_context_parallel_rank()
        self.cp_size = parallel_state.get_context_parallel_world_size()
        self.cp_group = parallel_state.get_context_parallel_group()
        self.dp_rank = parallel_state.get_data_parallel_rank()
        self.dp_size = parallel_state.get_data_parallel_world_size()
        self._tp_dst_rank_global = parallel_state.get_tensor_model_parallel_src_rank()
        self._cp_dst_rank_global = dist.get_global_rank(self.cp_group, 0)

        cfg = get_run_config()
        self._micro_batch_size = int(cfg.train.micro_batch_size)
        self._freeze_all_layers = cfg.train.freeze_all_layers
        self._mtp_num_layers = cfg.model.transformer.mtp_num_layers or 0
        self._curr_mtp_passes = 0

        self._hook_handles: list[Any] = []
        self._loss_overrides: list[tuple[torch.nn.Module, Any]] = []
        self._pending_writes: OrderedDict[Any, Any] = OrderedDict()
        self._topp_kept_counts: list[float] = []
        self._pending_cu_seqlens: Optional[torch.Tensor] = None

        # Manager-backed proxy so it can cross Queue.put() to PersistentAsyncCaller.
        self._failure_event: "mp.managers.EventProxy" = mp.Manager().Event()

        set_logits_saver(self)

    def set_current_cu_seqlens(
        self, cu_seqlens_padded: Optional[torch.Tensor], *, packed_layout=None
    ) -> None:
        """Record the document boundaries for the microbatch about to run."""
        self._pending_cu_seqlens = cu_seqlens_padded
        self._pending_packed_layout = packed_layout

    def _forward_hook(self, module: Any, inputs: Any, output: Any) -> None:
        raise NotImplementedError

    def attach_hooks(self, model: LanguageModule) -> None:
        """Attach logits-saving hooks to ``model`` (or its ``language_model``).

        When ``--freeze-all-layers`` is set, also replaces LM loss with a
        zero-valued tensor (avoids wasted CE when weights are frozen).
        """
        lm = getattr(model, "language_model", model)
        fwd_handle = lm.output_layer.register_forward_hook(self._forward_hook)
        self._hook_handles.append(fwd_handle)
        if self._freeze_all_layers:
            self._override_language_model_loss(lm)

    def _override_language_model_loss(self, model: LanguageModule) -> None:
        """Replace LM loss with a zero-valued tensor that preserves gradient edges."""

        def _compute_zero_language_model_loss(_self, _labels, logits):
            return (logits * 0).sum(dim=-1).transpose(0, 1).contiguous()

        original_loss = model.compute_language_model_loss
        self._loss_overrides.append((model, original_loss))
        model.compute_language_model_loss = MethodType(_compute_zero_language_model_loss, model)

    def remove_hooks(self) -> None:
        """Remove all registered hooks."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        for model_chunk, original_loss in self._loss_overrides:
            model_chunk.compute_language_model_loss = original_loss
        self._loss_overrides.clear()

    def _process_single_microbatch(
        self, logits: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Return top-K log-probabilities cast to ``save_dtype`` (see :meth:`_topk_logprobs`)."""
        result = self._topk_logprobs(logits)
        if result is None:
            return None
        values, indices = result
        return values.to(self._save_dtype), indices

    def _topk_logprobs(self, logits: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Process a single logits tensor and return fp32 top-K log-probability data."""
        local_vocab_size = logits.shape[-1]
        global_vocab_size = local_vocab_size * self.tp_size
        real_vocab_size = self._real_vocab_size or global_vocab_size

        max_vocab_size = self._max_vocab_size
        assert (
            real_vocab_size <= max_vocab_size
        ), f"Vocab size {real_vocab_size} exceeds maximum supported {max_vocab_size}"

        effective_k = min(self.k, real_vocab_size)
        local_k = min(effective_k, local_vocab_size)

        # Padding sits at the end of the vocabulary, so excluding it is a view of this
        # shard's real entries (possibly none), not a copy. Convert to fp32 to lessen
        # precision issues.
        real = min(local_vocab_size, max(0, real_vocab_size - self.tp_rank * local_vocab_size))
        logits = logits[..., :real].float()

        local_logit_vals, local_indices = torch.topk(logits, min(local_k, real), dim=-1)
        if real < local_k:
            # Keep every rank's candidate count equal for the gather; -inf is never chosen
            # because effective_k does not exceed the number of real entries.
            missing = local_k - real
            padding = local_logit_vals.new_full((*logits.shape[:-1], missing), -torch.inf)
            local_logit_vals = torch.cat((local_logit_vals, padding), dim=-1)
            local_indices = torch.cat(
                (local_indices, local_indices.new_zeros((*logits.shape[:-1], missing))), dim=-1
            )

        # Local log-sum-exp via PyTorch's fused CUDA kernel
        local_lse = torch.logsumexp(logits, dim=-1, keepdim=True)

        if self.tp_size > 1:
            max_lse = local_lse.clone()
            dist.all_reduce(max_lse, op=dist.ReduceOp.MAX, group=self.tp_group)
            sum_exp_lse = torch.exp(local_lse - max_lse)
            dist.all_reduce(sum_exp_lse, op=dist.ReduceOp.SUM, group=self.tp_group)
            global_lse = max_lse + torch.log(sum_exp_lse)
        else:
            global_lse = local_lse

        local_logprob_vals = local_logit_vals - global_lse

        if self.tp_size > 1:
            result = self._compute_global_topk(
                local_logit_vals, local_logprob_vals, local_indices, effective_k, local_vocab_size
            )
            if result is None:
                return None
            global_values, global_indices = result
        else:
            global_values, global_indices = local_logprob_vals, local_indices

        if self.p is not None:
            global_values, global_indices = self._apply_topp_truncation(
                global_values, global_indices
            )

        return global_values, global_indices

    def _compute_global_topk(
        self,
        local_logit_vals: torch.Tensor,
        local_logprob_vals: torch.Tensor,
        local_indices: torch.Tensor,
        k: int,
        local_vocab_size: int,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Gather local top-K candidates to rank 0 and compute global top-K."""
        vocab_offset = self.tp_rank * local_vocab_size
        global_indices = local_indices + vocab_offset

        # Pack logits, log-probs, and indices into a single tensor (fp32 exact up to 2^24).
        combined = torch.stack(
            [local_logit_vals, local_logprob_vals.float(), global_indices.float()], dim=-1
        )

        if self.tp_rank == 0:
            gather_list = [torch.empty_like(combined) for _ in range(self.tp_size)]
        else:
            gather_list = None
        dist.gather(combined, gather_list, dst=self._tp_dst_rank_global, group=self.tp_group)

        if self.tp_rank != 0:
            return None

        gathered = torch.cat(gather_list, dim=-2)
        gathered_logits = gathered[..., 0]
        gathered_logprobs = gathered[..., 1].to(local_logprob_vals.dtype)
        gathered_indices = gathered[..., 2].to(local_indices.dtype)

        _, topk_positions = torch.topk(gathered_logits, k, dim=-1)
        topk_logprobs = torch.gather(gathered_logprobs, -1, topk_positions)
        topk_global_indices = torch.gather(gathered_indices, -1, topk_positions)
        return topk_logprobs, topk_global_indices

    def _apply_topp_truncation(
        self, values: torch.Tensor, indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply top-P (nucleus) mask to already-sorted top-K log-probs."""
        probs = values.float().exp()
        cumprobs = probs.cumsum(dim=-1)
        keep_mask = (cumprobs - probs) < self.p

        k = values.size(-1)
        min_keep = min(self.min_k, k)
        arange = torch.arange(k, device=values.device)
        keep_mask = keep_mask | (arange < min_keep)

        kept_per_token = keep_mask.sum(dim=-1)
        self._topp_kept_counts.append(kept_per_token.float().mean().item())

        values = torch.where(keep_mask, values, LOGPROB_SENTINEL)
        indices = torch.where(keep_mask, indices, _INDEX_SENTINEL)
        return values, indices


# ---------------------------------------------------------------------------
# V3 paired replay & corpus savers
# ---------------------------------------------------------------------------


class PairedLogitsSaver(TopKLogitsHooks):
    """Reuse teacher top-K extraction while persisting full CPU input records."""

    # Flush directories are ``<flush_kind>-<start>-<end>`` (see storage).
    flush_kind = REPLAY

    _max_vocab_size = MAX_VOCAB_SIZE

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)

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
        lm = getattr(model, "language_model", model)
        self._mtp_outputs = self._configured_mtp_outputs if getattr(lm, "mtp_process", False) else 0

    def initialize(self) -> None:
        """Initialize metadata after checkpoint restoration, once per run."""
        if self._initialized:
            return
        from .runtime import initialize_dump_metadata, tokenizer_vocab_size

        # Targets are normalized over the tokenizer's vocabulary, excluding padding.
        self._real_vocab_size = tokenizer_vocab_size()
        self.metadata_dict = initialize_dump_metadata(self)
        self._meta_bytes = json.dumps(self.metadata_dict, sort_keys=True).encode()
        # Size the shared-memory share before any writer on this node has allocated.
        local_writers = self._local_writer_count()
        if self.tp_rank == self.cp_rank == 0:
            from .shm_buffer import shared_memory_budget

            self._shared_memory_budget = shared_memory_budget(local_writers)
        self._initialized = True

    def _local_writer_count(self) -> int:
        """Count the writers on this node; every last-stage rank joins once per run."""
        if not dist.is_initialized():
            return 1
        if not parallel_state.model_parallel_is_initialized():
            return 1
        group = parallel_state.get_tensor_and_data_parallel_group(with_context_parallel=True)
        host = socket.gethostname()
        entries = [None] * dist.get_world_size(group)
        dist.all_gather_object(entries, (host, self.tp_rank == self.cp_rank == 0), group=group)
        return max(1, sum(1 for name, writer in entries if name == host and writer))

    def capture(self, batch: dict, *, hybrid: bool = False) -> None:
        """Capture the complete input before pipeline-stage fields are cleared."""
        if self.tp_rank != 0:
            return
        inputs = capture_batch(batch)
        # Packed output positions are supplied by the live producer after CP batching.
        # Dense inputs have no source-index metadata and retain their SBHD mapping.
        mapping = (
            None
            if inputs["cu_seqlens"] is not None
            else token_map(inputs, self.cp_rank, self.cp_size, **self._layout_options(hybrid))
        )
        self._pending_input = (inputs, mapping)

    def bind_producer_layout(self, cp_batch, *, pg_collection) -> None:
        """Bind packed inputs to producer indices, without another layout calculation."""
        if self.tp_rank != 0 or self._pending_input is None:
            return
        inputs, mapping = self._pending_input
        if inputs["cu_seqlens"] is None:
            return  # Dense SBHD mapping was captured with the raw input.
        layout = PackedLogitsLayout.from_batch(
            cp_batch, pg_collection, batch_size=len(inputs["sample_offsets"]) - 1, for_student=False
        )
        expected = int(inputs["sample_offsets"][-1])
        if layout.sample_length * layout.batch_size != expected:
            raise ValueError("Teacher producer layout does not match its captured sample rows")
        self._pending_input = (inputs, layout)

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
        if mapping is None:
            raise RuntimeError("Packed teacher output requires its current producer token mapping")
        self._pending_input = None
        self._captured.append((captured, mapping, *result))
        if len(self._captured) == get_num_microbatches():
            self._serialize_attempt()

    def _serialize_attempt(self) -> None:
        batches, all_values, all_indices, all_tails = [], [], [], []
        for captured, mapping, values, indices, tail in self._captured:
            packed_layout = mapping if isinstance(mapping, PackedLogitsLayout) else None
            if packed_layout is not None:
                local_mapping = packed_layout.source_indices[self.cp_rank].reshape(-1, 1)
            else:
                local_mapping = mapping
            if tuple(local_mapping.shape) != tuple(values.shape[:2]):
                raise ValueError(
                    "Teacher output shape does not match its captured CP token mapping"
                )
            gathered = []
            # Packed producer metadata already holds every CP rank's source indices.
            # Only values, vocabulary IDs and tails need to cross the CP group.
            tensors = (values, indices, tail)
            if packed_layout is None:
                tensors = (local_mapping.to(values.device), *tensors)
            for tensor in tensors:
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
            if packed_layout is not None:
                gathered.insert(0, [row.reshape(-1, 1) for row in packed_layout.source_indices])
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

    def _buffer_record(self, record: dict) -> None:
        """Keep iteration data in shared memory and only sample cursors in Python."""
        batch = record["batch"]
        if batch.num_rows:
            from .shm_buffer import SharedFlushBuffer, shared_memory_budget

            if getattr(self, "_shared_buffer", None) is None:
                budget = getattr(self, "_shared_memory_budget", None)
                self._shared_buffer = SharedFlushBuffer(
                    budget if budget is not None else shared_memory_budget(1),
                    failure_event=getattr(self, "_failure_event", None),
                    worker_alive=_checkpoint_worker_alive,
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
        shared = buffer.take() if task is not None and buffer is not None else None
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
                from .shm_buffer import stage_shared_file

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
            group = parallel_state.get_tensor_and_data_parallel_group(with_context_parallel=True)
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


class CorpusLogitsSaver(PairedLogitsSaver):
    """Write real source rows into independent parts, then publish a chunk index."""

    flush_kind = CHUNK

    def _prepare_record(self, inputs: dict, *targets: torch.Tensor) -> tuple:
        """Remove artificial final-batch samples before sparsifying token targets."""
        args = get_args()
        offsets = inputs["sample_offsets"]
        rows = torch.arange(len(offsets) - 1)
        mbs = args.micro_batch_size
        positions = (
            args.consumed_train_samples
            + rows.div(mbs, rounding_mode="floor") * mbs * self.dp_size
            + self.dp_rank * mbs
            + rows.remainder(mbs)
        )
        keep = positions < args.logits_save_corpus_samples
        lengths = offsets[1:] - offsets[:-1]
        tokens = torch.repeat_interleave(keep, lengths)
        selected = {
            "sample_offsets": torch.cat(
                (torch.zeros(1, dtype=offsets.dtype), lengths[keep].cumsum(0))
            ),
            **{key: inputs[key][tokens] for key in TOKEN_FIELDS},
            "cu_seqlens": (
                [row for row, real in zip(inputs["cu_seqlens"], keep.tolist()) if real]
                if inputs["cu_seqlens"] is not None
                else None
            ),
        }
        return selected, *(target[tokens] for target in targets)

    def _publish_flush(self, start: int, end: int, reports: list[dict]) -> None:
        """Publish the chunk index once every writer has uploaded its part."""
        from .corpus_runtime import corpus_inventory, producer_settings

        settings = producer_settings(get_args())
        schemas, parts = share_schemas(
            sorted(
                [report["part"] for report in reports if report["part"] is not None],
                key=lambda part: part["path"],
            )
        )
        chunk = {
            "chunk_version": CHUNK_VERSION,
            "producer": {**settings, "start_iteration": start, "end_iteration": end},
            "settings": self.metadata_dict,
            "schemas": schemas,
            "parts": parts,
        }
        rows = sum(block["rows"] for part in parts for block in part["blocks"])
        total = self.metadata_dict["contract"]["num_samples"]
        gbs = settings["global_batch_size"]
        if rows != min(total, end * gbs) - min(total, start * gbs):
            raise RuntimeError("Corpus flush did not retain exactly its real source rows")
        inventory = corpus_inventory()
        directory = reports[0]["directory"]
        publish_chunk(inventory.storage, directory, chunk)
        inventory.add(directory, chunk)
