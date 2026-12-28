# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/jingqiny-99/Megatron-Bridge
# Revision: 80890a212a6e7ed76d42721323967a1c22e3cfcd
# Source file: src/megatron/bridge/models/ernie/ernie55_step.py
# Source license: Apache-2.0.

"""ERNIE 5.5 training step: packed THD micro-batches, context parallelism and the per-row loss.

Pass :func:`forward_step` to the native Megatron pretraining loop.

1. The data iterator yields a dict with ``tokens`` and ``labels`` (``[b, T]``; ``labels[t]``
   is the target of position ``t``, ``-100`` for none), optionally ``loss_mask`` (``0`` also
   drops a target), ``cu_seqlens`` (the document boundaries of a ``b = 1`` row; without it
   every row is one document) and ``pad_token_id``.
   :class:`~megatron.bridge.models.ernie.ernie55_data.Ernie55SFTDatasetConfig` produces it,
   and so can any provider of Bridge's GPT batches (one document per row).
2. :func:`~ernie55_context_parallel.build_ernie55_thd_cp_batch` pads every document to a
   multiple of ``2 * CP`` (pad tokens with label ``-100``; a pack too short for the H layers'
   CP boundary exchange gets more pads on its last document), puts one ``cu_seqlens`` tensor
   in all four packed fields, prebuilds the context-parallel partition routes and slices this
   rank's rows of the model's ``cp_partition_mode``. When the H layers run in the zigzag
   partition (``cp_partition_mode="zigzag"`` with Megatron-Core's ``dsv4_cp_zigzag``), a
   single-document micro-batch uses ``2 * CP`` chunks of whole compression blocks of at least
   the H layers' window. A multi-document micro-batch uses per-document ``2 * CP`` alignment;
   the packed H attention path assembles partial compression blocks and halos across CP ranks
   (:func:`~megatron.bridge.models.ernie.ernie55_context_parallel.ernie55_cp_zigzag_chunk_rows`).
3. The model gets the labels with ``-100`` replaced by a valid id and the loss mask ``labels
   != -100`` (Megatron-Core masks the LM and MTP losses with ``loss_mask``).
4. The loss function follows the model config (:func:`ernie55_loss_function`):
   ``ernie_per_row_loss`` selects the reference's per-row loss
   (:func:`~ernie55_context_parallel.ernie55_per_row_lm_loss`) and requires
   ``calculate_per_token_loss=False``; otherwise the native ``language_model_loss``, which at
   context_parallel_size > 1 requires per-token loss. The MTP depths follow the same flag
   inside the model.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from megatron.bridge.models.ernie.ernie55_context_parallel import (
    IGNORE_LABEL,
    Ernie55ThdBatch,
    build_ernie55_thd_cp_batch,
    ernie55_cp_min_local_rows,
    ernie55_cp_zigzag_chunk_rows,
    ernie55_per_row_lm_loss,
    uses_h_layer_zigzag,
)
from megatron.bridge.models.ernie.ernie55_data import collate_ernie55_rows
from megatron.bridge.models.ernie.modeling_ernie55.expert_load import note_microbatch
from megatron.core.utils import (
    StragglerDetector,
    get_attr_wrapped_model,
    get_model_config,
    get_pg_size,
)
from megatron.training.config import RerunStateMachineConfig
from megatron.training.global_vars import get_run_config, get_timers, get_train_state
from megatron.training.losses import _checked_loss, language_model_loss

_stimer = StragglerDetector()

__all__ = ["ernie55_documents_from_batch", "ernie55_loss_function", "forward_step", "get_batch"]


def ernie55_documents_from_batch(batch: Mapping[str, Any]) -> list[tuple[Tensor, Tensor]]:
    """The documents of one micro-batch as ``(input_ids, labels)`` pairs on the host.

    Args:
        batch: ``tokens`` and ``labels`` ``[b, T]`` (labels aligned with the inputs, ``-100``
            for no target), optionally ``loss_mask`` ``[b, T]`` (where it is 0 the label
            becomes ``-100``) and ``cu_seqlens``, the ``n + 1`` document boundaries of a
            single row (``b = 1``). Rows after the last boundary are padding and are dropped.
            Without ``cu_seqlens`` every row is one document.

    Returns:
        One ``(input_ids, labels)`` pair of equal-length 1-D int64 CPU tensors per document.

    Raises:
        ValueError: If the shapes disagree, ``cu_seqlens`` comes with ``b > 1``, or the
            boundaries are not increasing from 0 within the row.
    """
    tokens = torch.as_tensor(batch["tokens"]).cpu().long()
    labels = torch.as_tensor(batch["labels"]).cpu().long()
    if tokens.ndim == 1:
        tokens, labels = tokens.unsqueeze(0), labels.unsqueeze(0)
    if tokens.ndim != 2 or labels.shape != tokens.shape:
        raise ValueError(
            "ERNIE 5.5 batches need tokens and labels of "
            f"one [b, T] shape, got {tuple(tokens.shape)} and "
            f"{tuple(labels.shape)}."
        )
    loss_mask = batch.get("loss_mask")
    if loss_mask is not None:
        loss_mask = torch.as_tensor(loss_mask).cpu().reshape(labels.shape)
        labels = labels.masked_fill(loss_mask == 0, IGNORE_LABEL)
    cu_seqlens = batch.get("cu_seqlens")
    if cu_seqlens is None:
        return list(zip(tokens.unbind(0), labels.unbind(0)))
    if tokens.size(0) != 1:
        raise ValueError(
            f"cu_seqlens describes one packed row; got a micro-batch of {tokens.size(0)} rows."
        )
    bounds = [int(value) for value in torch.as_tensor(cu_seqlens).flatten().tolist()]
    if (
        len(bounds) < 2
        or bounds[0] != 0
        or bounds[-1] > tokens.size(1)
        or any(end <= start for start, end in zip(bounds[:-1], bounds[1:]))
    ):
        raise ValueError(
            f"cu_seqlens must increase from 0 to at most {tokens.size(1)}, got {bounds}."
        )
    return [
        (tokens[0, start:end], labels[0, start:end]) for start, end in zip(bounds[:-1], bounds[1:])
    ]


def _token_loss(
    loss_mask: Tensor, output: Tensor, **checks: Any
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Apply the same per-rank checks to the ordinary native token loss."""
    return _checked_loss(
        loss_mask, output, loss_func=language_model_loss, checks=RerunStateMachineConfig(**checks)
    )


def ernie55_loss_function(
    loss_mask: Tensor,
    *,
    config: Any,
    cp_group: torch.distributed.ProcessGroup | None,
    check_for_nan_in_loss: bool,
    check_for_spiky_loss: bool,
    spiky_loss_factor: float = 10.0,
) -> partial:
    """The LM loss of the ERNIE 5.5 training step, selected from the model config.

    * ``ernie_per_row_loss``: :func:`~ernie55_context_parallel.ernie55_per_row_lm_loss` (the
      micro-batch's token mean over all of its CP ranks' tokens); requires
      ``calculate_per_token_loss=False``.
    * Otherwise the native ``language_model_loss``. At context_parallel_size > 1 it then needs
      ``calculate_per_token_loss=True``: a per-rank token mean would weight the ranks of a row
      equally whatever their supervised tokens.

    Args:
        loss_mask: This rank's loss mask of the micro-batch.
        config: Model (transformer) config.
        cp_group: Context-parallel group, or ``None``.
        check_for_nan_in_loss: Run the rerun state machine's NaN/Inf check.
        check_for_spiky_loss: Run the rerun state machine's spiky-loss check.
        spiky_loss_factor: Threshold multiplier for the spiky-loss check.

    Returns:
        ``loss_function(output_tensor)`` for Megatron-Core's schedule.

    Raises:
        ValueError: If the loss settings are inconsistent.
    """
    per_token = bool(getattr(config, "calculate_per_token_loss", False))
    if getattr(config, "ernie_per_row_loss", False):
        if per_token:
            raise ValueError("ernie_per_row_loss=True needs calculate_per_token_loss=False.")
        return partial(
            ernie55_per_row_lm_loss,
            loss_mask,
            cp_group=cp_group if get_pg_size(cp_group) > 1 else None,
            check_for_nan_in_loss=check_for_nan_in_loss,
            check_for_spiky_loss=check_for_spiky_loss,
            spiky_loss_factor=spiky_loss_factor,
        )
    if get_pg_size(cp_group) > 1 and not per_token:
        raise ValueError(
            "ERNIE 5.5 at context_parallel_size > 1 needs "
            "ernie_per_row_loss=True (the reference's per-row loss) or "
            "calculate_per_token_loss=True; a per-rank token "
            "mean would weight the ranks of a row equally."
        )
    return partial(
        _token_loss,
        loss_mask,
        check_for_nan_in_loss=check_for_nan_in_loss,
        check_for_spiky_loss=check_for_spiky_loss,
        spiky_loss_factor=spiky_loss_factor,
    )


def get_batch(
    data_iterator: Iterable,
    config: Any,
    *,
    cp_group: torch.distributed.ProcessGroup | None,
    device: torch.device | str,
) -> Ernie55ThdBatch:
    """Read one micro-batch and build this rank's packed THD batch.

    Args:
        data_iterator: Yields batches in the contract of :func:`ernie55_documents_from_batch`,
            optionally with an int ``pad_token_id`` (needed only when a document must be
            padded to a multiple of ``2
            * CP``, or to the zigzag chunks of the H layers).
        config: Model (transformer) config (``cp_partition_mode``, ``csa_compress_ratios``
            with ``csa_window_size`` for the fewest rows a CP rank, or a zigzag chunk of the H
            layers, may hold, and ``ernie_cp_key_gather_inverse_grad``, with which the batch
            prebuilds the inverse key permutation).
        cp_group: Context-parallel group, or ``None``.
        device: Device of the returned tensors.

    Returns:
        This rank's rows with the metadata of the whole pack.

    Raises:
        ValueError: If a document or the pack needs padding and the batch has no
            ``pad_token_id``.
    """
    batch = next(data_iterator)
    if isinstance(batch, list):
        # Megatron's variable-length loader leaves document lists unstacked.
        batch = collate_ernie55_rows(batch, pad_token_id=get_run_config().data.ernie55.pad_token_id)
    documents = ernie55_documents_from_batch(batch)
    cp_size = get_pg_size(cp_group)
    multiple = 2 * cp_size if cp_size > 1 else 1
    pad_token_id = batch.get("pad_token_id")
    # The one-document H fast path reads whole blocks and halo windows from neighbouring chunks.
    # Packed H attention builds its own document-local communication plan for shorter chunks.
    single_h_zigzag = len(documents) == 1 and uses_h_layer_zigzag(config, cp_size=cp_size)
    chunk_multiple, min_chunk_rows = (
        ernie55_cp_zigzag_chunk_rows(config) if single_h_zigzag else (1, 1)
    )
    if pad_token_id is None:
        if single_h_zigzag:
            needed = 2 * cp_size * chunk_multiple
            unaligned = [
                len(tokens)
                for tokens, _ in documents
                if len(tokens) % needed or len(tokens) < 2 * cp_size * min_chunk_rows
            ]
            requirement = (
                "2 * context_parallel_size chunks of whole "
                f"{chunk_multiple}-row blocks of at least {min_chunk_rows} "
                f"rows each (a multiple of {needed} rows) for the H layers' zigzag partition"
            )
        else:
            unaligned = [len(tokens) for tokens, _ in documents if len(tokens) % multiple]
            requirement = f"a multiple of 2 * context_parallel_size = {multiple}"
        if unaligned:
            raise ValueError(
                f"Documents of {unaligned} tokens need padding to "
                f"{requirement}, but the batch has no pad_token_id."
            )
        # No document is padded: the id is never used.
        pad_token_id = IGNORE_LABEL
    cp_partition_mode = (
        getattr(config, "cp_partition_mode", "contiguous") if cp_size > 1 else "contiguous"
    )
    min_local_rows = (
        ernie55_cp_min_local_rows(config)
        if cp_size > 1 and cp_partition_mode == "contiguous"
        else 1
    )
    pack_tokens = sum(len(tokens) for tokens, _ in documents)
    if batch.get("pad_token_id") is None and pack_tokens < cp_size * min_local_rows:
        raise ValueError(
            f"A pack of {pack_tokens} tokens needs padding "
            f"to at least {cp_size * min_local_rows} rows "
            f"(context_parallel_size={cp_size} x {min_local_rows} "
            "rows per rank for the H layers' boundary "
            "exchange), but the batch has no pad_token_id."
        )
    result = build_ernie55_thd_cp_batch(
        documents,
        pad_token_id=int(pad_token_id),
        cp_group=cp_group if cp_size > 1 else None,
        cp_partition_mode=cp_partition_mode,
        min_local_rows=min_local_rows,
        zigzag_chunk_multiple=chunk_multiple,
        zigzag_min_chunk_rows=min_chunk_rows,
        device=device,
        with_key_reorder_inverse=bool(getattr(config, "ernie_cp_key_gather_inverse_grad", False)),
    )
    capacity = getattr(config, "max_seq_length_per_sample", None)
    if capacity is not None and result.tokens.numel() * cp_size > capacity:
        raise ValueError(
            f"Padded ERNIE 5.5 row has {result.tokens.numel() * cp_size} tokens, "
            f"exceeding max_seq_length_per_sample={capacity}."
        )
    return result


def forward_step(
    data_iterator: Iterable, model: torch.nn.Module, return_schedule_plan: bool = False
) -> tuple[Tensor, partial]:
    """Forward training step of ERNIE 5.5.

    Args:
        data_iterator: The micro-batch iterator (see :func:`get_batch`).
        model: The (wrapped) ERNIE 5.5 model chunk.
        return_schedule_plan: Not supported (no EP communication overlap schedule for ERNIE
            5.5).

    Returns:
        The per-token losses and the loss function (:func:`ernie55_loss_function`).

    Raises:
        NotImplementedError: If a schedule plan is requested.
    """
    from megatron.training.training import update_seqlen_stats_from_cu_seqlens

    if return_schedule_plan:
        raise NotImplementedError("ERNIE 5.5 does not support the MoE A2A overlap schedule plan.")
    cfg = get_run_config()
    note_microbatch(
        SimpleNamespace(train_state=get_train_state(), cfg=cfg), training=model.training
    )
    config = get_model_config(model)
    cp_group = get_attr_wrapped_model(model, "pg_collection").cp
    timers = get_timers()
    timers("batch-generator", log_level=2).start()
    with _stimer(bdata=True):
        batch = get_batch(
            data_iterator, config, cp_group=cp_group, device=torch.cuda.current_device()
        )
    timers("batch-generator").stop()
    update_seqlen_stats_from_cu_seqlens(batch.packed_seq_params.cu_seqlens_q)
    with _stimer:
        output = model(
            input_ids=batch.tokens,
            position_ids=batch.position_ids,
            attention_mask=None,
            labels=batch.labels.clamp(min=0),
            loss_mask=batch.loss_mask,
            packed_seq_params=batch.packed_seq_params,
        )
    loss_function = ernie55_loss_function(
        batch.loss_mask,
        config=config,
        cp_group=cp_group,
        check_for_nan_in_loss=cfg.rerun_state_machine.check_for_nan_in_loss,
        check_for_spiky_loss=cfg.rerun_state_machine.check_for_spiky_loss,
        spiky_loss_factor=cfg.rerun_state_machine.spiky_loss_factor,
    )
    return output, loss_function
