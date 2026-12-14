# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Storage helpers for cached-logit tar shards.

This module keeps object-storage and tar-format plumbing out of the cached
logits writer/reader code paths.  The helpers are intentionally small and
focused on the current batched tar layout.
"""

import concurrent.futures
import fnmatch
import glob
import hashlib
import io
import json
import logging
import math
import os
import re
import tarfile
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
import torch
import torch.distributed as dist

try:
    import zstandard

    HAVE_ZSTANDARD = True
except ImportError:
    HAVE_ZSTANDARD = False

from megatron.core import parallel_state as mpu
from megatron.core.msc_utils import MultiStorageClientFeature, maybe_msc
from megatron.training import get_train_state
from megatron.training.global_vars import get_run_config

if TYPE_CHECKING:
    from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
    from megatron.training.config import DataConfig, PretrainConfigContainer

logger = logging.getLogger(__name__)

MSC_PREFIX = "msc://"

# Matches v1 (legacy) batched tar filenames: ``cp{C}_dp{D}__{I}.tar``.
# Named groups:
#   cp   – saved CP rank
#   dp   – DP rank
#   iter – trailing iteration number *I*
BATCHED_TAR_RE = re.compile(r"^cp(?P<cp>\d+)_dp(?P<dp>\d+)__(?P<iter>\d+)\.tar$")

# v2 batched tar filenames: ``dp{D}__{start}-{end}.tar``, where ``start``
# (inclusive) / ``end`` (exclusive) are the global sample-count range this
# DP rank's shard covers -- the same "sample index" space
# ``LogprobsReshardPlan`` computes internally.  No CP prefix; v2 shards are
# always CP-agnostic.
V2_BATCHED_TAR_RE = re.compile(r"^dp(?P<dp>\d+)__(?P<start>\d+)-(?P<end>\d+)\.tar$")

# Name of the metadata member written as the first entry of every batched
# tar. Contains the dataset-identity hash and the fields that produced it.
META_TAR_MEMBER = "_meta.json"

LOGPROBS_TAR_MEMBER_SUFFIX = ".pt.zst"

# Matches compressed iteration payload members inside a v1 batched tar
# archive (legacy; kept for :class:`LegacyTeacherTarDataset`).
LOGPROBS_TAR_MEMBER_RE = re.compile(rf"^(?P<iter>\d+){re.escape(LOGPROBS_TAR_MEMBER_SUFFIX)}$")

# Matches compressed sample-range payload members inside a v2 batched tar
# archive: ``{start}-{end}.pt.zst``, mirroring ``V2_BATCHED_TAR_RE``.
V2_LOGPROBS_TAR_MEMBER_RE = re.compile(
    rf"^(?P<start>\d+)-(?P<end>\d+){re.escape(LOGPROBS_TAR_MEMBER_SUFFIX)}$"
)

# Suffix appended to a tar file to quarantine it as superseded/stale
# without deleting it outright.  Deliberately falls outside the ``*.tar``
# glob pattern used everywhere else, so no reader-side filtering changes
# are needed to ignore quarantined shards.
STALE_TAR_SUFFIX = ".stale"

CACHED_LOGITS_LOGPROB_SENTINEL = -1e3
CACHED_LOGITS_INDEX_SENTINEL = -1

# On-disk payload format version.  ``1`` is the legacy list-of-microbatches
# layout (``values: List[Tensor]``); ``2`` is the monolithic per-iter layout
# (``values: Tensor``) that supports flexible MBS / DP / GBS resharding.
LOGPROBS_FORMAT_VERSION = 2

# Cache to not have to re-run the glob operation for the same pattern, which is expensive for MSC.
_STORAGE_GLOB_CACHE: dict[str, List[str]] = {}


def is_msc_path(path: str) -> bool:
    """Return whether *path* is an MSC URL."""
    return str(path).startswith(MSC_PREFIX)


def is_remote_storage_path(path: str) -> bool:
    """Return whether *path* needs object-storage handling."""
    return is_msc_path(path)


def _require_msc():
    """Return the MSC package or raise a Megatron-style feature error."""
    return MultiStorageClientFeature.import_package()


def _msc_if_needed(path: str):
    if is_msc_path(path):
        return _require_msc()
    if MultiStorageClientFeature.is_enabled():
        return MultiStorageClientFeature.import_package()
    return None


def storage_basename(path: str) -> str:
    """Return the final path component for local paths and MSC URLs."""
    return os.path.basename(str(path).rstrip("/"))


def storage_makedirs(path: str, exist_ok: bool = True) -> None:
    """Create a local or MSC directory/prefix."""
    if not path:
        return
    maybe_msc.os.makedirs(path, exist_ok=exist_ok)


def storage_move(src: str, dst: str) -> None:
    """Atomically publish a local temporary file, or copy+delete for MSC objects.

    Local paths use ``os.replace``, atomic on POSIX filesystems.

    MSC paths use copy-then-delete instead: ``MultiStorageClient``'s
    ``MultiStoragePath.rename()`` is documented as unsupported for remote
    storage paths (object stores have no native rename).  This is still
    cheap, not a full data transfer: MSC's ``copy_object`` maps to each
    backend's native *server-side* copy API (S3 ``CopyObject`` / multipart
    ``UploadPartCopy``, GCS ``Blob.rewrite``, Azure
    ``start_copy_from_url``) -- verified against the provider source --
    none of which stream the object's bytes through the calling process,
    so the cost is independent of object size.

    Not atomic like a true rename: a crash between the copy and the
    delete could leave both *src* and *dst* present.  Callers relying on
    this purely for cleanup (like the v2 writer-side supersede cleanup,
    which moves a stale tar aside with :data:`STALE_TAR_SUFFIX`) are
    unaffected either way; callers needing true atomicity on MSC should
    not rely on this helper.

    *src* and *dst* must resolve to the same MSC profile (this is a
    same-profile move, not a cross-backend copy utility).
    """
    if is_msc_path(src) or is_msc_path(dst):
        msc = _require_msc()
        client, parsed_src = msc.resolve_storage_client(src)
        _, parsed_dst = msc.resolve_storage_client(dst)
        client.copy(parsed_src, parsed_dst)
        msc.delete(src)
        return

    os.replace(src, dst)


def storage_glob(pattern: str) -> List[str]:
    """Return paths matching *pattern* for local files or MSC URLs."""
    if is_msc_path(pattern):
        msc = _require_msc()
        return list(msc.glob(pattern))

    return glob.glob(pattern)


def _broadcast_without_pp(factory: Callable[[], Any]) -> Any:
    """Run *factory* on the TP×DP×CP group src rank and broadcast the result.

    Object-store traffic is expensive / rate-limited (e.g. Swiftstack), so only
    one rank per pipeline stage should list or open remote objects.  Uses the
    TP×DP×CP group (every rank on this stage) rather than WORLD, because the
    KD loader only runs on the last PP stage and a world-group broadcast would
    deadlock under PP>1.  All ranks on the calling stage must enter this
    collective.  On a single process, just calls *factory* locally.
    """
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return factory()
    group = mpu.get_tensor_and_data_parallel_group(with_context_parallel=True)
    src = dist.get_process_group_ranks(group)[0]
    payload = [factory() if dist.get_rank() == src else None]
    dist.broadcast_object_list(payload, src=src, group=group)
    return payload[0]


def _storage_glob_rank0(pattern: str, cached: bool = False) -> List[str]:
    """Run ``storage_glob`` once per pipeline stage and broadcast the result."""
    if cached:
        if (paths := _STORAGE_GLOB_CACHE.get(pattern)) is not None:
            return paths

    paths = list(_broadcast_without_pp(lambda: storage_glob(pattern)) or [])
    _STORAGE_GLOB_CACHE[pattern] = paths
    return paths


def storage_glob_with_caching(root: str, name_pattern: str, cached: bool = True) -> List[str]:
    """Glob under *root* and filter the result by basename."""
    if not is_remote_storage_path(root):
        return storage_glob(os.path.join(root, name_pattern))
    listing = _storage_glob_rank0(os.path.join(root, "*.tar"), cached=cached)

    return [
        str(path) for path in listing if fnmatch.fnmatch(storage_basename(str(path)), name_pattern)
    ]


def get_current_iteration() -> int:
    """Return the current iteration from the global TrainState."""
    return get_train_state().iteration


def is_packed_sequence_run(data: "DataConfig | None" = None) -> bool:
    """Return whether the current run packs multiple documents per sequence.

    ``get_batch``'s ``has_cu_seqlens``, read from the same source: the data section of the
    registered run config (the SFT family, or inter-document masking). Shared by the saver
    (``LogitsSaverHooks``, to know whether to capture/persist ``cu_seqlens_padded``) and the
    loader (``TeacherTarDataset``'s document-aware CP reslicing requirement, and
    ``CachedLogitsKDLoss``'s sequence-length-trim safety check) so the two can't drift out of
    sync with the batch path.
    """
    data = get_run_config().data if data is None else data
    return bool(data.has_cu_seqlens())


def uses_logical_idm_cache(cfg=None) -> bool:
    """Keep ordinary IDM caches in original sample order, independent of CP layout."""
    cfg = get_run_config() if cfg is None else cfg
    transformer = getattr(getattr(cfg, "model", None), "transformer", None)
    return (
        cfg.data.use_per_sequence_balancing()
        and getattr(transformer, "sequence_packing_scheduler", None) is None
        and not getattr(transformer, "dynamic_context_parallel", False)
    )


def unflatten_logit_samples(tensor: torch.Tensor, sample_length: int) -> torch.Tensor:
    """Restore sample columns, including older IDM payloads with flattened microbatches."""
    if tensor.ndim != 3 or sample_length <= 0 or tensor.size(0) % sample_length:
        raise ValueError("Cached logits do not match the original dataset sample length")
    if tensor.size(0) == sample_length:
        return tensor
    samples_per_column = tensor.size(0) // sample_length
    return (
        tensor.reshape(samples_per_column, sample_length, tensor.size(1), tensor.size(2))
        .permute(1, 2, 0, 3)
        .reshape(sample_length, -1, tensor.size(2))
        .contiguous()
    )


@dataclass
class PackedLogitsLayout:
    """IO adapter over indices prepared by the canonical batch producer.

    Ordinary IDM payloads retain logical sample rows. GPU activations can have padded
    per-sequence shards without changing that on-disk format. This is not a second
    layout planner or communication backend.
    """

    source_indices: torch.Tensor
    cu_seqlens: torch.Tensor
    sample_length: int
    batch_size: int
    local_cpu_indices: Optional[torch.Tensor] = None

    def select(self, tensor: torch.Tensor) -> torch.Tensor:
        """Select one CP shard before transferring the cached top-K tensors to GPU."""
        tensor = unflatten_logit_samples(tensor, self.sample_length)
        if tensor.size(1) != self.batch_size or self.local_cpu_indices is None:
            raise ValueError("Cached IDM samples or producer CP indices do not match this batch")
        full = tensor.transpose(0, 1).reshape(-1, 1, tensor.size(-1))
        indices = self.local_cpu_indices
        result = full.index_select(0, indices.clamp_min(0))
        return result.masked_fill((indices < 0).view(-1, 1, 1), 0)

    def restore(self, shards: List[torch.Tensor]) -> torch.Tensor:
        """Restore original logical sample rows without persisting newly inserted padding."""
        received = torch.cat(shards, dim=0)
        indices = self.source_indices.flatten()
        if received.size(0) != indices.numel() or received.size(1) != 1:
            raise ValueError("Cached IDM output shape disagrees with its producer indices")
        valid = indices >= 0
        full = received.new_zeros((self.sample_length * self.batch_size, 1, received.size(-1)))
        full.index_copy_(0, indices[valid], received[valid])
        return unflatten_logit_samples(full, self.sample_length)

    def sample_boundaries(self) -> torch.Tensor:
        """Persist logical document boundaries per original dataset sample."""
        boundaries = self.cu_seqlens.detach().cpu()
        rows = []
        for sample in range(self.batch_size):
            start, end = sample * self.sample_length, (sample + 1) * self.sample_length
            row = boundaries[(boundaries >= start) & (boundaries <= end)] - start
            if row.numel() < 2 or row[0] != 0 or row[-1] != self.sample_length:
                raise ValueError("IDM document boundaries must preserve dataset sample boundaries")
            rows.append(row.unsqueeze(0))
        return pad_and_stack_cu_seqlens(rows)


def prepare_cached_logits_batch(cp_batch, *, pg_collection, packed_seq_params=None) -> None:
    """Pair teacher/student IO with the current producer view before model forward."""
    from megatron.training.distillation.cached_logits_loss import get_student_logits_capture
    from megatron.training.distillation.logits_saver import get_logits_saver

    saver, capture = get_logits_saver(), get_student_logits_capture()
    if saver is None and capture is None:
        return
    cfg = get_run_config()
    params = cp_batch.get_packed_seq_params() if cp_batch is not None else packed_seq_params
    layout = None
    if uses_logical_idm_cache(cfg):
        if pg_collection is None:
            raise ValueError("Cached IDM requires the model's process-group collection")
        cp_group = pg_collection.cp
        if params is None or cp_batch is None or cp_batch.source_token_indices is None:
            raise ValueError("Cached IDM requires source indices from the canonical batch producer")
        indices = cp_batch.source_token_indices[cp_batch.boundary_layout]
        if indices.size(0) != cp_group.size() or params.tokens_per_sample is None:
            raise ValueError("Cached IDM producer topology or original sample length is missing")
        layout = PackedLogitsLayout(
            indices,
            params.cu_seqlens_q,
            params.tokens_per_sample,
            cfg.train.micro_batch_size,
            # One required metadata copy for CPU IO; reused for values and indices, not per layer.
            indices[cp_group.rank()].detach().cpu() if capture is not None else None,
        )
    if capture is not None:
        capture.set_packed_layout(layout)
    if saver is not None:
        boundaries = None
        if params is not None:
            boundaries = params.cu_seqlens_q_padded
            if boundaries is None:
                boundaries = params.cu_seqlens_q
        saver.set_current_cu_seqlens(boundaries, packed_layout=layout)


def get_consumed_train_samples() -> int:
    """Return the cumulative global sample count consumed so far.

    ``training.py`` only updates ``TrainState.consumed_train_samples`` **after**
    ``train_step()`` returns, so at forward-hook time (inside
    ``train_step``) this value is exactly the global sample count *before*
    the in-flight iteration's batch -- i.e. the v2 tar naming scheme's
    ``start_sample``, for free.
    """
    return get_train_state().consumed_train_samples


def _blend_identifiers(dataset: "GPTDatasetConfig") -> Dict[str, Any]:
    """Build a path-agnostic representation of the training data blend."""
    blend, blend_per_split = dataset.blend, dataset.blend_per_split

    def _normalise(blend_tuple) -> Optional[List[List[Any]]]:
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
        # Index 0 is the train split (see ``megatron.core.datasets.utils.Split``).
        return {"kind": "blend_per_split", "train": _normalise(blend_per_split[0])}
    return {"kind": "mock", "mock": True}


def compute_dataset_hash(
    cfg: "PretrainConfigContainer | None" = None,
) -> Tuple[str, Dict[str, Any]]:
    """Compute the dataset-identity hash for the current training run.

    The fields included are exactly those that determine the global sample
    stream itself: ``seed`` (the dataset's ``random_seed``), ``train_samples`` (with a fall-back to
    ``train_iters * global_batch_size``), and the data ``blend``.
    """
    cfg = get_run_config() if cfg is None else cfg
    train_samples = cfg.train.train_samples
    if train_samples is None:
        train_iters = cfg.train.train_iters
        global_batch_size = cfg.train.global_batch_size
        if train_iters is not None and global_batch_size is not None:
            train_samples = int(train_iters) * int(global_batch_size)

    identifiers = OrderedDict()
    identifiers["seed"] = cfg.data.dataset.random_seed
    identifiers["train_samples"] = train_samples
    identifiers["blend"] = _blend_identifiers(cfg.data.dataset)

    description = json.dumps(identifiers, sort_keys=False, separators=(',', ':'))
    md5_hex = hashlib.md5(description.encode("utf-8"), usedforsecurity=False).hexdigest()
    return md5_hex, dict(identifiers)


def batched_tar_filename(dp_rank: int, last_iter: int) -> str:
    """Return the canonical filename for a CP-agnostic DP batched tar shard (v1)."""
    return f"dp{dp_rank}__{last_iter}.tar"


def v2_batched_tar_filename(dp_rank: int, start_sample: int, end_sample: int) -> str:
    """Return the canonical v2 filename keyed by global sample range.

    *start_sample* is inclusive, *end_sample* is exclusive -- the shard
    covers global samples ``[start_sample, end_sample)``.
    """
    return f"dp{dp_rank}__{start_sample}-{end_sample}.tar"


def batched_tar_prefix(dp_rank: int) -> str:
    """Return the canonical glob prefix for CP-agnostic DP batched tar shards.

    Shared by v1 and v2 naming schemes -- only the suffix after ``dp{d}__``
    differs between them.
    """
    return f"dp{dp_rank}__"


def sorted_batched_tars(paths: List[str]) -> List[str]:
    """Sort v1 batched tar paths by their iteration number (numeric, ascending)."""
    keyed = []
    for path in paths:
        if match := BATCHED_TAR_RE.match(storage_basename(path)):
            keyed.append((int(match.group("iter")), path))
    keyed.sort()
    return [path for _, path in keyed]


def v2_sorted_batched_tars(paths: List[str]) -> List[str]:
    """Sort v2 batched tar paths by their sample range (numeric, ascending)."""
    keyed = []
    for path in paths:
        if match := V2_BATCHED_TAR_RE.match(storage_basename(path)):
            keyed.append(((int(match.group("start")), int(match.group("end"))), path))
    keyed.sort()
    return [path for _, path in keyed]


def _document_zigzag_index(
    cu_seqlens: torch.Tensor, cp_rank: int, cp_size: int, device: torch.device
) -> torch.Tensor:
    """Build the flat index tensor for one CP rank's per-document zigzag partition.

    Mirrors ``_get_batch_on_this_cp_rank_per_document_balancing``'s semantics
    (``megatron/core/utils.py``): each ``[cu_seqlens[i], cu_seqlens[i+1])``
    document is independently split into ``2 * cp_size`` equal chunks, and
    this rank gets chunks ``[cp_rank]`` and ``[2*cp_size-cp_rank-1]`` from
    every document, concatenated in document order. Zero-length "documents"
    (``end <= start``, from right-padding a batch of cu_seqlens rows to a
    common width) contribute nothing.
    """
    num_chunks = 2 * cp_size
    boundaries = cu_seqlens.tolist()
    pieces: List[torch.Tensor] = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if end <= start:
            continue
        doc_len = end - start
        if doc_len % num_chunks != 0:
            raise ValueError(
                f"Document length ({doc_len}) in range [{start}, {end}) must be "
                f"divisible by 2 * CP size ({num_chunks}) for per-document CP zigzag. "
                "This usually means the saved cu_seqlens_padded was computed for a "
                "smaller context-parallel size than this one (SFTDataset pads each "
                "document to a multiple of 2*context_parallel_size of the run that "
                "built it) -- TeacherTarDataset checks this up front from saved "
                "metadata when available, so seeing it here means that check was "
                "skipped or the metadata predates it."
            )
        chunk_size = doc_len // num_chunks
        chunks = torch.arange(start, end, device=device).view(num_chunks, chunk_size)
        pieces.append(chunks[cp_rank])
        pieces.append(chunks[num_chunks - cp_rank - 1])
    if not pieces:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.cat(pieces)


def pad_and_stack_cu_seqlens(cu_seqlens_list: List[torch.Tensor]) -> torch.Tensor:
    """Stack per-microbatch ``cu_seqlens_padded`` rows into one 2-D tensor.

    Each element of *cu_seqlens_list* is a ``(mbs_i, len_i)`` tensor (the
    dataloader's own per-microbatch layout, see
    ``get_batch_on_this_tp_rank``'s ``(micro_batch_size, padded_len)``
    convention). Rows are right-padded to the widest ``len_i`` by repeating
    each row's own final boundary -- the same "trailing padding" convention
    Megatron's own ``cu_seqlens_padded`` already uses internally, so a
    right-padded document is naturally zero-length and skipped by
    :func:`_document_zigzag_index`.
    """
    max_len = max(t.size(1) for t in cu_seqlens_list)
    rows = []
    for t in cu_seqlens_list:
        if t.size(1) < max_len:
            pad = t[:, -1:].expand(t.size(0), max_len - t.size(1))
            t = torch.cat([t, pad], dim=1)
        rows.append(t)
    return torch.cat(rows, dim=0)


def slice_tensor_for_cp_rank(
    tensor: torch.Tensor,
    cp_rank: int,
    cp_size: int,
    cu_seqlens: Optional[torch.Tensor] = None,
    cp_layout: str = "zigzag",
) -> torch.Tensor:
    """Return this CP rank's zigzag sequence slice from a full sequence tensor.

    With *cu_seqlens* ``None`` (unpacked runs), partitions the whole
    sequence as one zigzag chunk set. With *cu_seqlens* given, partitions
    each document independently instead, matching Megatron-Core's real
    per-document zigzag CP partitioning under packed/SFT data (see
    :func:`_document_zigzag_index`).

    *cu_seqlens*, when given, is either a 1-D tensor (one document layout
    shared by the whole tensor) or a 2-D ``(batch, num_boundaries)`` tensor
    giving each element along *tensor*'s dim-1 (sample) axis its own
    document layout -- required whenever different samples in the same
    saved iteration were packed differently.
    """
    if cp_layout not in ("zigzag", "contiguous"):
        raise ValueError(f"Unsupported CP layout: {cp_layout}")
    if cp_size <= 1:
        return tensor

    if cp_layout == "contiguous":
        if tensor.size(0) % cp_size:
            raise ValueError("Sequence length must be divisible by CP size")
        return tensor.chunk(cp_size, dim=0)[cp_rank].contiguous()

    if cu_seqlens is None:
        num_cp_chunks = 2 * cp_size
        if tensor.size(0) % num_cp_chunks != 0:
            raise ValueError(
                f"Sequence length ({tensor.size(0)}) must be divisible by "
                f"2 * CP size ({num_cp_chunks}) for CP zigzag slicing."
            )
        chunk_size = tensor.size(0) // num_cp_chunks
        view_shape = (2 * cp_size, chunk_size, *tensor.shape[1:])
        chunks = tensor.view(*view_shape)
        index = torch.tensor(
            [cp_rank, 2 * cp_size - cp_rank - 1], dtype=torch.long, device=tensor.device
        )
        local = chunks.index_select(0, index)
        return local.reshape(2 * chunk_size, *tensor.shape[1:]).contiguous()

    if cu_seqlens.dim() == 1:
        index = _document_zigzag_index(cu_seqlens, cp_rank, cp_size, tensor.device)
        return tensor.index_select(0, index).contiguous()

    if tensor.dim() < 2 or cu_seqlens.size(0) != tensor.size(1):
        raise ValueError(
            f"cu_seqlens batch dim ({cu_seqlens.size(0)}) must match tensor's "
            f"sample dim ({tensor.shape[1] if tensor.dim() > 1 else 'N/A'})."
        )
    per_sample = []
    for b in range(tensor.size(1)):
        index = _document_zigzag_index(cu_seqlens[b], cp_rank, cp_size, tensor.device)
        per_sample.append(tensor[:, b].index_select(0, index))
    return torch.stack(per_sample, dim=1).contiguous()


def reassemble_cp_sequence(
    local_tensors: List[torch.Tensor],
    cu_seqlens: Optional[torch.Tensor] = None,
    cp_layout: str = "zigzag",
) -> torch.Tensor:
    """Reassemble CP-rank zigzag sequence shards into full sequence order.

    With *cu_seqlens* ``None`` (unpacked runs), inverts the whole-sequence
    zigzag. With *cu_seqlens* given (see :func:`slice_tensor_for_cp_rank`
    for its shape conventions), inverts the per-document zigzag instead.
    """
    if cp_layout not in ("zigzag", "contiguous"):
        raise ValueError(f"Unsupported CP layout: {cp_layout}")
    cp_size = len(local_tensors)
    if cp_size == 1:
        return local_tensors[0]

    first = local_tensors[0]
    for cp_rank, tensor in enumerate(local_tensors):
        if tensor.shape != first.shape:
            raise ValueError(
                f"All CP shards must have matching shapes; got {tensor.shape} "
                f"for rank {cp_rank}, expected {first.shape}."
            )

    if cp_layout == "contiguous":
        return torch.cat(local_tensors, dim=0).contiguous()

    if cu_seqlens is None:
        if first.size(0) % 2 != 0:
            raise ValueError(
                f"Local CP sequence length ({first.size(0)}) must be divisible by 2 "
                "to reassemble zigzag CP shards."
            )
        chunk_size = first.size(0) // 2
        chunks: List[Optional[torch.Tensor]] = [None] * (2 * cp_size)
        for cp_rank, tensor in enumerate(local_tensors):
            local_chunks = tensor.view(2, chunk_size, *tensor.shape[1:])
            chunks[cp_rank] = local_chunks[0]
            chunks[2 * cp_size - cp_rank - 1] = local_chunks[1]

        return torch.cat([chunk for chunk in chunks if chunk is not None], dim=0).contiguous()

    full_seq_len = first.size(0) * cp_size

    if cu_seqlens.dim() == 1:
        out = torch.empty((full_seq_len, *first.shape[1:]), dtype=first.dtype, device=first.device)
        for cp_rank, tensor in enumerate(local_tensors):
            index = _document_zigzag_index(cu_seqlens, cp_rank, cp_size, first.device)
            out.index_copy_(0, index, tensor)
        return out.contiguous()

    if first.dim() < 2 or cu_seqlens.size(0) != first.size(1):
        raise ValueError(
            f"cu_seqlens batch dim ({cu_seqlens.size(0)}) must match tensor's "
            f"sample dim ({first.shape[1] if first.dim() > 1 else 'N/A'})."
        )
    batch = first.size(1)
    out = torch.empty(
        (full_seq_len, batch, *first.shape[2:]), dtype=first.dtype, device=first.device
    )
    for b in range(batch):
        for cp_rank, tensor in enumerate(local_tensors):
            index = _document_zigzag_index(cu_seqlens[b], cp_rank, cp_size, first.device)
            out[:, b].index_copy_(0, index, tensor[:, b])
    return out.contiguous()


def unpack_indices(low_bits: torch.Tensor, bit_17: torch.Tensor) -> torch.Tensor:
    """Reconstruct indices from uint16 lower bits + bool 17th bit.

    v1-legacy only: v1 tars store ``bit_17`` as a ``torch.bool`` tensor.
    v2 tars use :func:`v2_pack_indices` / :func:`v2_unpack_indices` instead.
    """
    return (bit_17.long() << 16) | low_bits.long()


def v2_pack_indices(indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split full-iteration v2 monolith indices into uint16 lower bits +
    bit-packed 17th bit.

    Must be called on the already-concatenated per-iteration monolith, not
    per-microbatch: splitting off ``low_bits`` is elementwise and would
    commute fine with concatenation, but ``numpy.packbits`` flattens and
    packs bits globally, so packing each microbatch separately and then
    concatenating the packed bytes would *not* reproduce the same bytes as
    packing the concatenated monolith once. Both steps are therefore done
    together here, at the monolith level, to match :func:`v2_unpack_indices`.
    """
    low_bits = (indices & 0xFFFF).to(torch.uint16)
    bit_17 = (indices >> 16).to(torch.uint8)
    packed_bit_17 = torch.from_numpy(np.packbits(bit_17.reshape(-1).numpy()))
    return low_bits, packed_bit_17


def v2_unpack_indices(low_bits: torch.Tensor, packed_bit_17: torch.Tensor) -> torch.Tensor:
    """Reconstruct v2 monolith indices from uint16 lower bits + bit-packed 17th bit.

    ``packed_bit_17`` is a 1-D uint8 tensor produced by ``numpy.packbits`` over
    the flattened 17th-bit flags (1 bit/element, instead of ``torch.bool``'s
    1 byte/element). Unlike v1's list-of-microbatches payload, v2 stores one
    monolith per iteration, so ``low_bits`` already carries the full
    ``(seq, samples_per_dp_per_iter, K)`` shape needed to reshape the unpacked
    bits -- no separate shape field is required.
    """
    bit_17 = (
        torch.from_numpy(np.unpackbits(packed_bit_17.numpy(), count=low_bits.numel()))
        .reshape(low_bits.shape)
        .long()
    )
    return (bit_17 << 16) | low_bits.long()


class LogprobsTarEntry(NamedTuple):
    """Raw cached-logits payload read from one v1 batched tar member."""

    iteration: int
    data: bytes


class V2LogprobsTarEntry(NamedTuple):
    """Raw cached-logits payload read from one v2 batched tar member."""

    start_sample: int
    end_sample: int
    data: bytes


def open_logit_file(path: str, mode: str = "rb", **kwargs):
    """Open a local or MSC file, filtering MSC-only kwargs for builtin open."""
    msc = _msc_if_needed(path)
    if msc is not None:
        return msc.open(path, mode, **kwargs)

    msc_open_kwargs = {
        "attributes",
        "check_source_version",
        "disable_read_cache",
        "memory_load_limit",
        "prefetch_file",
    }
    local_kwargs = {k: v for k, v in kwargs.items() if k not in msc_open_kwargs}
    return open(path, mode, **local_kwargs)


def parse_logprobs_metadata(data: bytes) -> Dict[str, Any]:
    """Parse the JSON metadata stored in the ``_meta.json`` member."""
    return json.loads(data)


def _verify_logprobs_metadata(
    data: bytes, *, tar_path: str, expected_hash: Optional[str]
) -> Dict[str, Any]:
    """Parse the per-tar ``_meta.json`` and validate its dataset hash.

    Returns the parsed metadata dict regardless of whether hash validation
    runs; the caller may consume fields like ``format_version`` or the
    saver-side ``mbs_save`` / ``dp_size_save`` / ``gbs_save`` records.
    """
    meta = parse_logprobs_metadata(data)
    if expected_hash is not None:
        saved_hash = meta.get("hash")
        if saved_hash != expected_hash:
            raise RuntimeError(
                f"Teacher tar {tar_path} was saved with hash {saved_hash} "
                f"but the current student run has hash {expected_hash}. "
                "Data does not align!"
            )
    return meta


def iter_logprobs_tar_entries(
    tar_path: str,
    *,
    start_iteration: int = 0,
    expected_hash: Optional[str] = None,
    metadata_out: Optional[List[Dict[str, Any]]] = None,
) -> Iterator[LogprobsTarEntry]:
    """Stream cached-logits payload members from a v1 (legacy) batched tar archive.

    The v1 tar format has a leading ``_meta.json`` member followed by
    ``{iteration}.pt.zst`` payloads keyed by iteration number.
    :class:`LogitsSaverHooks` no longer writes this format (it always
    writes v2); this reader exists for :class:`LegacyTeacherTarDataset`
    to read pre-existing v1 teacher caches.  See
    :func:`v2_iter_logprobs_tar_entries` for the current v2 format.
    Members before *start_iteration* are skipped before their payload bytes
    are materialized in Python.

    If *metadata_out* is provided, the parsed ``_meta.json`` dict is appended
    to it once during the scan so callers can read fields such as
    ``format_version`` without a second pass through the tar.
    """
    metadata_seen = False

    with open_logit_file(tar_path, "rb", prefetch_file=True) as stream:
        with tarfile.open(fileobj=stream, mode="r|*") as tar:
            for member in tar:
                if not member.isreg():
                    continue

                name = member.name
                if name == META_TAR_MEMBER:
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        raise RuntimeError(f"Could not read metadata member in '{tar_path}'")
                    meta = _verify_logprobs_metadata(
                        extracted.read(), tar_path=tar_path, expected_hash=expected_hash
                    )
                    if metadata_out is not None:
                        metadata_out.append(meta)
                    metadata_seen = True
                    continue

                match = LOGPROBS_TAR_MEMBER_RE.match(name)
                if match is None:
                    continue

                if expected_hash is not None and not metadata_seen:
                    raise RuntimeError(
                        f"Teacher tar {tar_path} does not contain leading "
                        f"{META_TAR_MEMBER}; cannot verify data alignment."
                    )

                iteration = int(match.group("iter"))
                if iteration < start_iteration:
                    continue

                extracted = tar.extractfile(member)
                if extracted is None:
                    raise RuntimeError(f"Could not read log-probs member '{name}' in '{tar_path}'")
                yield LogprobsTarEntry(iteration=iteration, data=extracted.read())

    if expected_hash is not None and not metadata_seen:
        raise RuntimeError(
            f"Teacher tar {tar_path} does not contain {META_TAR_MEMBER}; "
            "cannot verify data alignment."
        )


def v2_iter_logprobs_tar_entries(
    tar_path: str,
    *,
    start_sample: int = 0,
    expected_hash: Optional[str] = None,
    metadata_out: Optional[List[Dict[str, Any]]] = None,
) -> Iterator[V2LogprobsTarEntry]:
    """Stream cached-logits payload members from a v2 batched tar archive.

    Structurally mirrors :func:`iter_logprobs_tar_entries` (leading
    ``_meta.json`` handling and hash verification are identical) but
    matches :data:`V2_LOGPROBS_TAR_MEMBER_RE` and filters by sample range
    instead of by iteration number: members whose ``end_sample <=
    start_sample`` are skipped entirely, since they hold nothing the
    caller needs.
    """
    metadata_seen = False

    with open_logit_file(tar_path, "rb", prefetch_file=True) as stream:
        with tarfile.open(fileobj=stream, mode="r|*") as tar:
            for member in tar:
                if not member.isreg():
                    continue

                name = member.name
                if name == META_TAR_MEMBER:
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        raise RuntimeError(f"Could not read metadata member in '{tar_path}'")
                    meta = _verify_logprobs_metadata(
                        extracted.read(), tar_path=tar_path, expected_hash=expected_hash
                    )
                    if metadata_out is not None:
                        metadata_out.append(meta)
                    metadata_seen = True
                    continue

                match = V2_LOGPROBS_TAR_MEMBER_RE.match(name)
                if match is None:
                    continue

                if expected_hash is not None and not metadata_seen:
                    raise RuntimeError(
                        f"Teacher tar {tar_path} does not contain leading "
                        f"{META_TAR_MEMBER}; cannot verify data alignment."
                    )

                member_start = int(match.group("start"))
                member_end = int(match.group("end"))
                if member_end <= start_sample:
                    continue

                extracted = tar.extractfile(member)
                if extracted is None:
                    raise RuntimeError(f"Could not read log-probs member '{name}' in '{tar_path}'")
                yield V2LogprobsTarEntry(
                    start_sample=member_start, end_sample=member_end, data=extracted.read()
                )

    if expected_hash is not None and not metadata_seen:
        raise RuntimeError(
            f"Teacher tar {tar_path} does not contain {META_TAR_MEMBER}; "
            "cannot verify data alignment."
        )


def peek_logprobs_metadata(tar_path: str) -> Optional[Dict[str, Any]]:
    """Read the ``_meta.json`` member of *tar_path* without decoding payloads.

    Returns ``None`` when the tar exists but contains no metadata member
    (e.g. a malformed archive).  Useful for interactive inspection; the
    loader factory uses :func:`peek_first_logprobs_metadata` instead.

    Deliberately does **not** pass ``prefetch_file=True`` to
    :func:`open_logit_file`: the metadata member is at the head of the
    tar (written as the first member by the saver), and the streaming
    tarfile reader only needs enough bytes to reach it.  On MSC backends
    that support byte-range reads this turns a full-object download
    (potentially hundreds of MB) into a small header fetch, avoiding a
    multi-second stall on the loader's first ``__call__``.
    """
    with open_logit_file(tar_path, "rb") as stream:
        with tarfile.open(fileobj=stream, mode="r|*") as tar:
            for member in tar:
                if not member.isreg():
                    continue
                if member.name == META_TAR_MEMBER:
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        return None
                    return parse_logprobs_metadata(extracted.read())
                break
    return None


def peek_first_logprobs_metadata(logprobs_dir: str) -> Optional[Dict[str, Any]]:
    """Read ``_meta.json`` from any available tar in *logprobs_dir*.

    Listing goes through :func:`storage_glob_with_caching` (rank-0 object-store
    list + cache).  For remote storage the metadata peek itself is also rank-0
    on the TP×DP×CP group and broadcast to the rest of the stage, so only one
    rank opens the object.  Local paths read directly on every rank -- the
    collective exists only to limit object-store traffic, and (mirroring
    :func:`storage_glob_with_caching`) skipping it for local paths keeps this
    callable without an initialized ``parallel_state`` (e.g. single-process
    unit tests running under a multi-rank ``torch.distributed`` launcher).
    Returns ``None`` if no tars are present yet.
    """
    tars = storage_glob_with_caching(logprobs_dir, "*.tar")
    peek = lambda: peek_logprobs_metadata(tars[0]) if tars else None
    if not is_remote_storage_path(logprobs_dir):
        return peek()
    return _broadcast_without_pp(peek)


def decode_logprobs_payload(data: bytes) -> Tuple[Any, Any, Optional[torch.Tensor]]:
    """Decode one zstd-compressed cached-logits payload.

    Dispatches on the payload's ``format_version`` field:

    * v2 (``format_version >= 2``): returns ``(values, indices,
      cu_seqlens_padded)``. ``values``/``indices`` are monolithic
      per-iteration tensors of shape ``(seq, samples_per_dp_per_iter, K)``;
      slicing along the sample dim is a zero-copy (but non-contiguous)
      view, so callers should make slices contiguous before pinning
      them. ``cu_seqlens_padded`` is a
      ``(samples_per_dp_per_iter, max_boundaries)`` int tensor of
      per-sample document boundaries when the saving run had any
      (``--sft``), else ``None``.
    * v1 (legacy, no ``format_version``): returns ``(values_list,
      indices_list, None)`` mirroring the original saved
      list-of-microbatches structure. The v1 branch is slated for removal
      alongside :class:`LegacyTeacherTarDataset`, and never carries
      ``cu_seqlens_padded``.

    Each caller knows which format its tars are in (the loader factory
    inspects ``_meta.json`` up-front) and can treat the return type as
    fixed.
    """
    if not HAVE_ZSTANDARD:
        raise ImportError(
            "zstandard is required to decode cached-logits payloads. "
            "Install via `pip install zstandard`."
        )

    data = zstandard.ZstdDecompressor().decompress(data)
    tensors = torch.load(io.BytesIO(data), weights_only=True)
    if tensors.get("format_version", 1) >= 2:
        values = tensors["values"]
        indices = v2_unpack_indices(tensors["indices_low"], tensors["bit_17"])
        return values, indices, tensors.get("cu_seqlens_padded")
    # ---- v1 LEGACY (remove with LegacyTeacherTarDataset) ----
    indices_list = [
        unpack_indices(low, bit17) for low, bit17 in zip(tensors["indices_low"], tensors["bit_17"])
    ]
    return tensors["values"], indices_list, None


def detect_saved_dp_size(logprobs_dir: str) -> Optional[int]:
    """Scan *logprobs_dir* for batched tars and return the saved DP world size.

    Legacy prefixed shards are only considered compatible when the saved CP
    rank is 0.  Higher CP ranks imply old per-CP-rank payloads that cannot be
    safely re-sliced under a different CP size.
    """
    dp_ranks_found: set[int] = set()
    for path in storage_glob_with_caching(logprobs_dir, "*.tar"):
        fname = storage_basename(path)
        if match := BATCHED_TAR_RE.match(fname):
            cp_group = match.group("cp")
            if int(cp_group) > 0:
                raise ValueError(
                    f"Found cached-logits tar shards with saved CP rank {cp_group}. "
                    "Only legacy shards with cp0_ prefix are compatible."
                )
            dp_ranks_found.add(int(match.group("dp")))
    if not dp_ranks_found:
        return None
    return max(dp_ranks_found) + 1


def quarantine_contained_tars(
    tar_path: str, known_tars: Optional[List[str]] = None
) -> List[Tuple[str, str]]:
    """Quarantine existing v2 shards fully contained in *tar_path*'s range.

    Call this **before** writing *tar_path*.  An existing shard
    ``[old_start, old_end)`` is quarantined (renamed aside with
    :data:`STALE_TAR_SUFFIX`, not deleted) only if it's fully contained
    in *tar_path*'s range, i.e. ``old_start >= new_start and old_end <=
    new_end`` -- the narrowest condition under which the new write
    unambiguously supersedes it, so regenerating a few specific (e.g.
    corrupted) shards never touches unrelated ones.  Quarantining before
    the write means a crash in between leaves at worst a temporary hole
    (self-heals on resume) rather than two overlapping live shards.  No
    dataset-identity hash check is performed, since a wrong match is
    cheaply recoverable (renamed, not deleted), not destructive.

    An exact-range duplicate lives at *this exact path* (filenames are a
    deterministic function of ``(dp_rank, start, end)``) and gets
    overwritten in place by the imminent write anyway, so it's skipped
    too.  Scoped to *tar_path*'s own DP rank prefix -- no cross-rank
    coordination needed, since prefixes are disjoint across DP ranks.

    **Known gap**: doesn't handle reverse containment (an old shard's
    range properly containing the new one, e.g. from a shrinking
    checkpoint interval) -- left to the loader's sequential/no-overlap
    check as a safety net.

    Args:
        tar_path: Path of the tar about to be written.
        known_tars: Optional pre-fetched listing, already scoped to
            *tar_path*'s own DP rank prefix, used as-is instead of a
            fresh ``storage_glob`` call (avoids re-listing the remote
            directory from inside the async checkpoint worker on every
            flush, which can trip object-store rate limits). Passing an
            unscoped listing risks quarantining another DP rank's shard.

    Returns ``(old_path, quarantined_path)`` pairs for the caller to log;
    empty if nothing was quarantined.
    """
    save_dir = os.path.dirname(tar_path)
    match = V2_BATCHED_TAR_RE.match(storage_basename(tar_path))
    if match is None:
        return []
    dp_rank = int(match.group("dp"))
    new_start, new_end = int(match.group("start")), int(match.group("end"))

    if known_tars is not None:
        candidates = known_tars
    else:
        prefix = batched_tar_prefix(dp_rank)
        candidates = storage_glob(os.path.join(save_dir, f"*{prefix}*.tar"))

    quarantined_pairs: List[Tuple[str, str]] = []
    for path in candidates:
        if path == tar_path:
            # An exact-range duplicate lives at this exact path; the
            # imminent write overwrites it in place, so quarantining it
            # first would just leave never-cleaned-up .stale junk.
            continue

        other = V2_BATCHED_TAR_RE.match(storage_basename(path))
        if other is None:
            # Not a v2 sample-range shard (e.g. a legacy v1 tar sitting
            # in the same directory) — not ours to clean up.
            continue

        old_start, old_end = int(other.group("start")), int(other.group("end"))
        if not (old_start >= new_start and old_end <= new_end):
            continue  # not contained in the range about to be written

        # Move aside rather than delete: nothing is unrecoverably
        # destroyed if this containment check is ever wrong.  The .stale
        # suffix naturally falls outside the *.tar glob pattern used
        # everywhere else, so no reader-side filtering changes are needed.
        quarantined = f"{path}{STALE_TAR_SUFFIX}"
        storage_move(path, quarantined)
        quarantined_pairs.append((path, quarantined))

    return quarantined_pairs


# NOTE: This function is for interactive debugging purposes
def load_log_probs_from_tar(tar_path: str, iteration: int):
    """Load one saved iteration from a specific batched tar shard.

    *iteration* is the zero-indexed count of saved iterations (the Nth
    iteration this DP rank flushed), matching the pre-v2 numbering scheme.
    Returns ``(values, indices, cu_seqlens_padded)`` -- see
    :func:`decode_logprobs_payload`.

    Peeks the tar's ``_meta.json`` to detect ``format_version`` and picks
    the matching entry iterator.  v2 tars are keyed on disk by global
    sample range rather than iteration number, so *iteration* is
    translated via the saved ``gbs_save``
    (``start_sample = iteration * gbs_save``).
    """
    meta = peek_logprobs_metadata(tar_path)
    fmt = (meta or {}).get("saver", {}).get("format_version", 1)

    if fmt >= 2:
        gbs_save = (meta or {}).get("saver", {}).get("gbs_save")
        if gbs_save is None:
            raise RuntimeError(
                f"Tar '{tar_path}' is format_version={fmt} but its "
                "_meta.json is missing gbs_save; cannot translate the "
                "requested iteration into a sample range."
            )
        start_sample = iteration * int(gbs_save)
        for entry in v2_iter_logprobs_tar_entries(tar_path, start_sample=start_sample):
            if entry.start_sample == start_sample:
                return decode_logprobs_payload(entry.data)
            if entry.start_sample > start_sample:
                break
        raise FileNotFoundError(
            f"No log-probs member found for iteration {iteration} "
            f"(global sample {start_sample}) in '{tar_path}'"
        )

    for entry in iter_logprobs_tar_entries(tar_path, start_iteration=iteration):
        if entry.iteration == iteration:
            return decode_logprobs_payload(entry.data)
        if entry.iteration > iteration:
            break

    raise FileNotFoundError(f"No log-probs member found for iteration {iteration} in '{tar_path}'")


class TarShardPrefetcher:
    """Asynchronously materialize whole tar shards into the MSC cache."""

    def __init__(self, *, enabled: bool, depth: int = 2, max_workers: Optional[int] = None):
        self.enabled = bool(enabled and depth > 0)
        self.depth = depth

        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._futures: dict[str, concurrent.futures.Future] = {}

        if self.enabled:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=max(1, max_workers or self.depth),
                thread_name_prefix="logits-tar-prefetch",
            )

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self._futures.clear()

    def __enter__(self) -> "TarShardPrefetcher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def schedule_group(self, urls: Sequence[str]) -> None:
        for url in urls:
            if not self.enabled or url in self._futures:
                return
            assert self._executor is not None
            self._futures[url] = self._executor.submit(self._prefetch_url, url)

    def wait_group(self, urls: Sequence[str]) -> None:
        for url in urls:
            future = self._futures.pop(url, None)
            if future is None:
                return
            elapsed = future.result()
            logger.debug("Prefetch fetch time for %s: %.3fs", url, elapsed)

    def iter_prefetched(self, groups: Iterable[Sequence[str]]) -> Iterator[Tuple[str, ...]]:
        """Yield URL groups, waiting only when a prefetched group is not ready."""
        group_list = [tuple(group) for group in groups]
        if not self.enabled:
            yield from group_list
            return

        for idx in range(min(self.depth, len(group_list))):
            self.schedule_group(group_list[idx])

        for idx, group in enumerate(group_list):
            next_idx = idx + self.depth
            if next_idx < len(group_list):
                self.schedule_group(group_list[next_idx])
            self.wait_group(group)
            yield group

    def _prefetch_url(self, url: str) -> float:
        # Whole-object caching avoids tar-member range bookkeeping while still
        # keeping the object download ahead of the sequential tar reader.
        start = time.monotonic()
        with open_logit_file(url, "rb", prefetch_file=True) as stream:
            stream.read()
        return time.monotonic() - start


# ---------------------------------------------------------------------------
#  Resharding plan (MBS / DP / GBS change between save and load)
# ---------------------------------------------------------------------------


# Yielded by ``LogprobsReshardPlan.sources_for_microbatch``.
class _ReshardSource(NamedTuple):
    iter_save: int
    d_save: int
    row_start: int
    row_end: int


@dataclass(frozen=True)
class LogprobsReshardPlan:
    """Pure-arithmetic mapping from a load (iter, microbatch, DP rank) tuple to
    the saved (iter, DP rank, row range) tuples that supply its samples.

    Built once at loader init from the saved ``mbs_save / dp_save / gbs_save``
    metadata and the current ``mbs_load / dp_load / gbs_load`` settings.  Holds
    no tensors and no I/O state, so it is cheap to construct and trivial to
    unit-test.

    Construction validates the "integer multiples in either direction"
    restriction on MBS and GBS plus the Megatron ``gbs % (mbs * dp) == 0``
    invariant on both sides, raising :class:`ValueError` with a precise
    diagnostic on failure.  DP may change between any two sizes that satisfy
    those global-batch divisibility invariants.

    The math relies on ``MegatronPretrainingSampler``'s mapping: within a
    saved iteration, the monolith's row ``r`` at saved DP rank ``d_save``
    corresponds to within-iter sample index

    ``x = ((r // M_save) * D_save + d_save) * M_save + (r % M_save)``.

    Inverting that gives the ``d_save`` / ``row_offset`` for any required
    within-iter sample index.  Crossing an ``M_save`` boundary changes
    ``d_save``; crossing a ``gbs_save`` boundary changes ``iter_save``.
    """

    mbs_save: int
    dp_save: int
    gbs_save: int
    mbs_load: int
    dp_load: int
    gbs_load: int

    def __post_init__(self) -> None:
        if self.gbs_save % self.gbs_load != 0 and self.gbs_load % self.gbs_save != 0:
            raise ValueError(
                f"gbs_save ({self.gbs_save}) and gbs_load ({self.gbs_load}) must "
                "be integer multiples of one another for cached-logits resharding."
            )
        if self.mbs_save % self.mbs_load != 0 and self.mbs_load % self.mbs_save != 0:
            raise ValueError(
                f"mbs_save ({self.mbs_save}) and mbs_load ({self.mbs_load}) must "
                "be integer multiples of one another for cached-logits resharding."
            )
        if self.gbs_load % (self.mbs_load * self.dp_load) != 0:
            raise ValueError(
                f"gbs_load ({self.gbs_load}) must be divisible by mbs_load * "
                f"dp_load ({self.mbs_load} * {self.dp_load})."
            )
        if self.gbs_save % (self.mbs_save * self.dp_save) != 0:
            raise ValueError(
                f"gbs_save ({self.gbs_save}) must be divisible by mbs_save * "
                f"dp_save ({self.mbs_save} * {self.dp_save})."
            )

    @property
    def num_mb_load(self) -> int:
        """Number of microbatch steps per load iteration."""
        return self.gbs_load // (self.mbs_load * self.dp_load)

    @property
    def num_mb_save(self) -> int:
        """Number of microbatch steps per saved iteration."""
        return self.gbs_save // (self.mbs_save * self.dp_save)

    @property
    def samples_per_save_shard(self) -> int:
        """Sample count along the monolith's batch dim per saved (iter, DP)."""
        return self.gbs_save // self.dp_save

    def needed_d_saves(self, d_load: int) -> List[int]:
        """Sorted list of saved DP ranks that this load DP rank ever reads from.

        Source selection is ``gbs_save``-periodic in global-sample space.
        When ``gbs_load < gbs_save``, multiple load iterations can occupy
        different phases of one saved iteration, so enumerate a full phase
        period rather than assuming load iteration zero sees every source.
        """
        needed: set[int] = set()
        period = self.gbs_save // math.gcd(self.gbs_save, self.gbs_load)
        for i_load in range(period):
            for m_load in range(self.num_mb_load):
                needed.update(
                    src.d_save for src in self.sources_for_microbatch(i_load, m_load, d_load)
                )
        return sorted(needed)

    def sources_for_microbatch(
        self, i_load: int, m_load: int, d_load: int
    ) -> Iterator[_ReshardSource]:
        """Yield the saved (iter, DP rank, row range) tuples that cover one
        load microbatch's ``mbs_load`` contiguous global samples, in order.

        Each yielded fragment maps to a contiguous slice of one saved shard's
        monolith (``tensor[:, a:b, :]``), so the loader's per-step assembly is
        at worst a small ``torch.cat``.
        """
        b = (m_load * self.dp_load + d_load) * self.mbs_load
        g = i_load * self.gbs_load + b
        remaining = self.mbs_load
        while remaining > 0:
            i_save = g // self.gbs_save
            x_save = g % self.gbs_save
            d_save = (x_save // self.mbs_save) % self.dp_save
            row_offset = (x_save // self.mbs_save) // self.dp_save * self.mbs_save + (
                x_save % self.mbs_save
            )
            # Stop the fragment at the nearest M_save boundary (d_save changes
            # past it) or at the saved-iter boundary (i_save changes past it).
            chunk = min(remaining, self.mbs_save - (x_save % self.mbs_save), self.gbs_save - x_save)
            yield _ReshardSource(i_save, d_save, row_offset, row_offset + chunk)
            g += chunk
            remaining -= chunk
