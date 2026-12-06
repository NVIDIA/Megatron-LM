# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/megatron_mimo/sequence_pack.py
# Source license: Apache-2.0.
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

"""Sequence-packing assembly for MegatronMIMO language shards.

Concatenates the real (unpadded) tokens of a group of examples into a single
packed sequence — the Transformer Engine ``thd`` layout (total-tokens × heads × head-dim) —
with ``cu_seqlens`` boundaries. Downstream, the ``cu_seqlens`` make attention block-diagonal
per example (the qwen3-vl attention / flash-attn path already honors this), so packing does
not leak attention across examples.

Context and sequence parallelism shard a packed batch one sequence at a time, so each example
can be padded at its end to a length multiple (``pad_to_multiple_of``). ``cu_seqlens`` then
keep the real boundaries and ``cu_seqlens_padded`` the physical ones.

This module packs the **whole shard** as one group — there is no per-pack length budget here,
so the assembled pack is the entire shard.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch


def assemble_packed_sequence(
    group: List[int],
    tokens: Optional[torch.Tensor],
    lengths: List[int],
    *,
    labels: Optional[torch.Tensor] = None,
    loss_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    pad_to_multiple_of: int = 1,
) -> Dict[str, Any]:
    """Concatenate one group's real tokens into a single packed sequence (THD layout).

    ``tokens`` may be ``None`` on a non-first PP stage that has no ``input_ids`` but still must
    pack ``labels`` / ``loss_mask`` to the same ``[1, T]`` shape (F5, PP-consistent packing); in
    that case ``input_ids`` is ``None`` in the result and the device is taken from the first
    available tensor.

    Args:
        group: Row indices (into the source tensors) of the examples in this pack, in pack order.
        tokens: Padded ``[B, S]`` token ids, or ``None`` (last-stage label-only pack).
        lengths: Real (unpadded) length per row.
        labels: Optional padded ``[B, S]`` labels (pad value ``-100``).
        loss_mask: Optional padded ``[B, S]`` loss mask (pad value ``0``).
        position_ids: Optional padded position ids. Both 2-D ``[B, S]`` and Qwen-VL MRoPE
            3-D ``[3, B, S]`` are handled; each sample's real slice is concatenated, so the
            packed positions are per-sample-reset (each sample's positions already start at 0).
        pad_to_multiple_of: Length multiple for each sample's physical span. Padding follows
            the sample's real tokens: token ``0``, label ``-100``, loss mask ``0``, and positions
            that continue after the sample's largest real position. ``1`` packs tightly.

    Returns:
        Dict with ``input_ids`` / ``labels`` / ``loss_mask`` as packed ``[1, T]`` tensors
        (T = sum of the group's padded lengths; ``input_ids`` is ``None`` when ``tokens`` is
        ``None``), ``position_ids`` as ``[1, T]`` (2-D input) or ``[3, 1, T]`` (MRoPE input),
        ``cu_seqlens`` (real boundaries) and ``cu_seqlens_padded`` (physical boundaries), both
        ``int32`` with length ``len(group)+1``, and ``max_seqlen`` (int), the longest physical span.

    Raises:
        ValueError: If ``pad_to_multiple_of`` is below 1; if ``position_ids`` is neither 2-D
            ``[B, S]`` nor 3-D MRoPE ``[3, B, S]``; if none of ``tokens`` / ``labels`` /
            ``loss_mask`` / ``position_ids`` is a tensor (no device or shape to pack to); or if
            the group's segment lengths sum to zero (an empty packed shard cannot be built).
    """
    if pad_to_multiple_of < 1:
        raise ValueError(f"pad_to_multiple_of must be at least 1 (got {pad_to_multiple_of}).")
    if position_ids is not None and position_ids.dim() not in (2, 3):
        raise ValueError(
            f"position_ids must be 2-D [B, S] or 3-D MRoPE [3, B, S] (got {position_ids.dim()}-D)."
        )
    if position_ids is not None and position_ids.dim() == 3 and position_ids.size(0) != 3:
        raise ValueError(
            f"3-D position_ids must be MRoPE [3, B, S] (got leading dim {position_ids.size(0)})."
        )

    ref = next(
        (t for t in (tokens, labels, loss_mask, position_ids) if isinstance(t, torch.Tensor)), None
    )
    if ref is None:
        raise ValueError(
            "assemble_packed_sequence needs at least one of tokens/labels/loss_mask/position_ids."
        )
    device = ref.device
    seglens = [int(lengths[i]) for i in group]
    padded_seglens = [-(-seg // pad_to_multiple_of) * pad_to_multiple_of for seg in seglens]
    # Build the cumulative offsets in pure Python (seglens is already host-side), then move the
    # cu_seqlens tensors to device in one copy each — avoids per-element GPU scatter writes and
    # the blocking ``.item()`` D2H sync this runs on the per-step pack path.
    cu = [0]
    cu_padded = [0]
    for seg, padded_seg in zip(seglens, padded_seglens):
        cu.append(cu[-1] + seg)
        cu_padded.append(cu_padded[-1] + padded_seg)
    if cu[-1] <= 0:
        raise ValueError(
            "assemble_packed_sequence cannot build an empty packed shard; all segment lengths are zero."
        )
    total = cu_padded[-1]
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    cu_seqlens_padded = torch.tensor(cu_padded, dtype=torch.int32, device=device)

    def _concat(src: Optional[torch.Tensor], pad: int) -> Optional[torch.Tensor]:
        if src is None:
            return None
        out = torch.full((1, total), pad, dtype=src.dtype, device=device)
        for i, seg, start in zip(group, seglens, cu_padded):
            out[0, start : start + seg] = src[i, :seg]
        return out

    def _concat_position_ids(src: torch.Tensor) -> torch.Tensor:
        # [B, S] -> [1, T], or MRoPE [3, B, S] -> [3, 1, T]. Padding continues after the sample's
        # largest real position on every axis, as text that followed the sample would.
        mrope = src.dim() == 3
        out = torch.zeros((3, 1, total) if mrope else (1, total), dtype=src.dtype, device=device)
        rows = out[:, 0] if mrope else out  # [axes, T] view of out
        for i, seg, padded_seg, start in zip(group, seglens, padded_seglens, cu_padded):
            real = src[:, i, :seg] if mrope else src[i, :seg].unsqueeze(0)
            rows[:, start : start + seg] = real
            if padded_seg > seg:
                first_pad_position = real[:, -1].max() + 1
                rows[:, start + seg : start + padded_seg] = first_pad_position + torch.arange(
                    padded_seg - seg, dtype=src.dtype, device=device
                )
        return out

    return {
        "input_ids": _concat(tokens, 0),
        "labels": _concat(labels, -100),
        "loss_mask": _concat(loss_mask, 0),
        "position_ids": None if position_ids is None else _concat_position_ids(position_ids),
        "cu_seqlens": cu_seqlens,
        "cu_seqlens_padded": cu_seqlens_padded,
        "max_seqlen": max(padded_seglens) if padded_seglens else 0,
    }


def pack_language_shard(
    data_batch: Dict[str, Any], *, lengths: torch.Tensor | None = None, pad_to_multiple_of: int = 1
) -> "tuple[Dict[str, Any], Dict[str, Any]] | tuple[Dict[str, Any], None]":
    """Pack a per-DP-shard language batch ``[bs, S]`` into a single packed sequence ``[1, T]``.

    Concatenates the shard's real (unpadded) tokens — including image-placeholder tokens, so
    the downstream MIMO modality splice still fills them in order — into one packed sequence with
    ``cu_seqlens`` block-diagonal boundaries. This removes the per-sample padding compute (the
    LM no longer processes ``S``-padded sequences) and makes attention cost ∝ real tokens.

    ``forward_step`` passes the returned ``packing_kwargs`` to ``MimoModel.forward`` as
    ``cu_seqlens`` / ``cu_seqlens_padded`` / ``max_seqlen``; the model builds a THD
    ``PackedSeqParams`` (``qkv_format='thd'``) and threads ``cu_seqlens`` to the
    GPT decoder for block-diagonal attention. Non-LM tensors (``modality_inputs``, etc.) are
    carried through unchanged.

    The per-sample real length comes **only** from the caller-supplied ``lengths``
    (``forward_step`` derives it from the batch's ``attention_mask`` on every language stage,
    so all stages pack to an identical ``[1, T]``). ``None`` returns the batch unchanged.

    ``loss_mask`` is **not** used for length (it is a supervision mask, not a padding mask).

    Args:
        data_batch: This rank's sliced language batch with ``input_ids`` ``[bs, S]`` and/or
            ``labels`` / ``loss_mask`` ``[bs, S]``, plus optional ``position_ids`` (``[bs, S]``
            or MRoPE ``[3, bs, S]``).
        lengths: Per-sample real token lengths ``[bs]`` from the caller. When ``None`` the batch
            is returned unchanged (no supported length source).
        pad_to_multiple_of: Length multiple for each sample's physical span in the pack (see
            ``assemble_packed_sequence``). Language context and sequence parallelism need it;
            ``1`` packs tightly.

    Returns:
        ``(packed_batch, packing_kwargs)``. ``packing_kwargs`` is ``None`` (and the batch is
        returned unchanged) when ``lengths`` is ``None`` (no length source).

    Raises:
        ValueError: If ``lengths`` cannot be derived to a consistent ``[bs]`` shape (a
            mis-shaped pack would otherwise be silent).
    """
    input_ids = data_batch.get("input_ids")
    labels = data_batch.get("labels")
    loss_mask = data_batch.get("loss_mask")
    position_ids = data_batch.get("position_ids")

    # The caller-provided ``lengths`` (derived from the batch's ``attention_mask`` in
    # forward_step) is the only supported length source; without it there is nothing to pack.
    if lengths is None:
        return data_batch, None
    lengths_t = torch.as_tensor(lengths, dtype=torch.long)
    ref = next((t for t in (input_ids, labels, loss_mask) if isinstance(t, torch.Tensor)), None)
    if ref is not None:
        bs = ref.size(0)
    elif isinstance(position_ids, torch.Tensor) and position_ids.dim() in (2, 3):
        bs = position_ids.size(1 if position_ids.dim() == 3 else 0)
    else:
        bs = int(lengths_t.numel())

    if lengths_t.dim() != 1 or lengths_t.size(0) != bs:
        raise ValueError(
            f"pack_language_shard derived inconsistent per-sample lengths (shape {tuple(lengths_t.shape)}, "
            f"expected [{bs}]); refusing to produce a mis-shaped packed sequence."
        )
    lengths = lengths_t.tolist()
    group = list(range(bs))
    pack = assemble_packed_sequence(
        group,
        input_ids if isinstance(input_ids, torch.Tensor) else None,
        lengths,
        labels=labels,
        loss_mask=loss_mask,
        position_ids=position_ids,
        pad_to_multiple_of=pad_to_multiple_of,
    )

    packed_batch = dict(data_batch)
    if isinstance(input_ids, torch.Tensor):
        packed_batch["input_ids"] = pack["input_ids"]
    packed_batch["labels"] = pack["labels"]
    packed_batch["loss_mask"] = pack["loss_mask"]
    packed_batch["position_ids"] = pack["position_ids"]
    packed_batch["attention_mask"] = None  # block-diagonal attention comes from cu_seqlens

    cu = pack["cu_seqlens"]
    cu_padded = pack["cu_seqlens_padded"]
    max_seqlen = int(pack["max_seqlen"])
    # The padded boundaries equal the real ones unless pad_to_multiple_of pads a sample. Megatron-
    # Core's packed CP sharding splits each padded span, and attention then runs over the padded
    # spans, so max_seqlen is the longest padded span.
    packing_kwargs = {
        "cu_seqlens_q": cu,
        "cu_seqlens_kv": cu,
        "cu_seqlens_q_padded": cu_padded,
        "cu_seqlens_kv_padded": cu_padded,
        "max_seqlen_q": max_seqlen,
        "max_seqlen_kv": max_seqlen,
    }
    return packed_batch, packing_kwargs
