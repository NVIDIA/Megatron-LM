# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The plan of a shared-prefix packed batch, derived from the ``seq_prefix`` fields of
``PackedSeqParams``, and the checks that a model, a stack and a consumer of the pack call.
What a producer sets is stated in docs/developer/shared_prefix.md."""

import itertools
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from megatron.core.packed_seq_params import PackedSeqParams, require_flat

if TYPE_CHECKING:
    from megatron.core.inference.contexts import BaseInferenceContext
    from megatron.core.models.hybrid.hybrid_block import HybridStack
    from megatron.core.transformer.module import MegatronModule


@dataclass(frozen=True)
class SharedPrefixFork:
    """A head and the dependent segments that continue it, in the unsharded, padded token
    order."""

    # First row and number of rows of the head.
    head_start: int
    head_len: int
    # Rows of the dependent segments, one segment per line: [dependents, longest]. After the
    # end of a shorter segment the line repeats its first row and `real` is False.
    rows: Tensor
    real: Tensor
    # The entries of `rows.flatten()` where `real` holds, and the rows there: the stored rows
    # of the dependent segments, one segment after another.
    stored: Tensor
    own: Tensor


@dataclass(frozen=True)
class SharedPrefixForks:
    """What Mamba and the gated delta product read of a shared-prefix pack: every head with
    its dependent segments, and the index tensors that span all of them. A pack without a
    dependent segment has no fork."""

    # One fork per head: per first row of an independent segment and head length.
    by_head: tuple[SharedPrefixFork, ...]
    # The rows of every head, fork after fork, and their boundaries: the heads as a pack.
    head_rows: Tensor
    head_cu_seqlens: Tensor
    # Of every dependent segment, in the order of the forks: its stored rows, its segment
    # index and the index of its fork.
    dependent_rows: Tensor
    dependent_segments: Tensor
    dependent_forks: Tensor


@dataclass(frozen=True)
class SharedPrefixRankMajorRows:
    """The rows of a plan for a tensor in rank-major order: the rows of context-parallel rank
    0, then those of rank 1, and so on. The all-to-all from context-parallel to head-parallel
    returns its rows in this order, and the rows of rank `r` are the `r`-th of `cp_size` equal
    parts. At context-parallel size 1 it is the order of the plan."""

    q_index: Tensor
    kv_index: Tensor
    read_counts: Tensor


@dataclass(frozen=True)
class SharedPrefixPlan:
    """What the consumers of a shared-prefix pack read: the geometry of the gathered attention
    call, the number of readers of each row and the forks of Mamba and the gated delta product,
    in the unsharded, padded token order."""

    q_index: Tensor
    kv_index: Tensor
    # Segments that read each row of the padded layout. A head row counts the dependent
    # segments that read it too. A pad row counts 0.
    read_counts: Tensor
    cu_seqlens_q: Tensor
    cu_seqlens_kv: Tensor
    max_seqlen_q: int
    max_seqlen_kv: int
    # Rows the padded layout spans; every index above is below it.
    num_rows: int
    # The greatest common divisor of the slot lengths: every slot is a multiple of it.
    slot_multiple: int
    # The rows in rank-major order, by context-parallel size. `get_rank_major_rows` fills it.
    rank_major_rows: dict[int, SharedPrefixRankMajorRows] = field(
        default_factory=dict, repr=False, compare=False, kw_only=True
    )
    # Rotary positions the segments reach, the pad rows of their slots included.
    num_positions: int
    start_positions: Tensor
    # The heads with their dependent segments: what Mamba and the gated delta product read.
    forks: SharedPrefixForks

    @property
    def num_real_tokens(self) -> int:
        """Number of rows attention computes an output for."""
        return int(self.q_index.numel())


def capturing_cuda_graph() -> bool:
    """Whether a CUDA graph is being captured or warmed up. A graph would replay the plan of the
    batch it was captured with."""
    from megatron.core.transformer.cuda_graphs import is_graph_capturing, is_graph_warmup

    return (
        is_graph_capturing()
        or is_graph_warmup()
        # A capture of the whole iteration sets neither flag.
        or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    )


def _classes_without_support() -> tuple[type, ...]:
    """The `MegatronModule` classes of `megatron/core` that do not handle the fields of a
    shared-prefix pack: each would run it as a flat pack. `check_shared_prefix_support` refuses a
    module of one of them, or of a subclass, wherever the checked module holds it. The training
    forward of such a module calls `ensure_shared_prefix_support` on the module, which raises while
    the class is in this list, so the pack is refused also when the module is called outside a
    checked model. The packed DSv4 and CSA attention call `validate_packed_inputs` instead. A class
    leaves the list when it handles the fields, and states what it still cannot run in
    `shared_prefix_unsupported`. `supports_shared_prefix` cannot take the place of the list: the
    models, the stacks, the layers and the attention layers that handle the fields do not set it."""
    # Imported here: megatron.core.transformer imports this module when it is imported.
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet, GatedDeltaNet2, KimiDeltaAttention
    from megatron.core.transformer.experimental_attention_variant import (
        absorbed_mla,
        csa,
        deepseek_v4_hybrid_attention,
        dsa,
    )
    from megatron.core.transformer.multi_latent_attention import MultiLatentAttention

    return (
        absorbed_mla.AbsorbedMLASelfAttention,
        csa.CompressedSparseAttention,
        dsa.DSAIndexer,
        deepseek_v4_hybrid_attention.DSv4HybridAttention,
        GatedDeltaNet,
        GatedDeltaNet2,
        KimiDeltaAttention,
        MultiLatentAttention,
    )


def check_shared_prefix_support(model: torch.nn.Module) -> None:
    """Refuse, when a run is set up, a model that cannot run a shared-prefix batch.

    Call it on the module that receives the pack, after it is built. It covers that module and
    every module it holds. It raises for a module of a class that does not handle the fields
    (`_classes_without_support`), for the reasons that the modules state in
    `shared_prefix_unsupported`, and for the dropout of a LoRA adapter, which is not a
    `MegatronModule`. The forward refuses what this check does not see, such as what depends
    on the batch or on the call, CUDA graphs, and a custom hybrid layer that does not set
    `supports_shared_prefix` (docs/developer/shared_prefix.md).

    A model such as `LLaVAModel` hands the pack on to a language model it holds. Call the check
    on that language model. The vision encoder of `LLaVAModel` does not get the pack. The
    forward of `LLaVAModel` runs the check on the language model only."""
    # Imported here: megatron.core.transformer imports this module when it is imported.
    from megatron.core.transformer.module import MegatronModule
    from megatron.core.transformer.peft.wrappers import AdapterWrapper

    modules = [module for module in model.modules() if isinstance(module, MegatronModule)]
    # A call that raises leaves these flags cleared. A forward that calls
    # `ensure_shared_prefix_support` on one of these modules then runs the check again.
    for module in modules:
        module.shared_prefix_support_checked = False
    # No module states that its class does not handle the fields: one list names the class.
    classes = _classes_without_support()
    unsupported = [type(module).__name__ for module in modules if isinstance(module, classes)]
    unsupported += [reason for module in modules for reason in module.shared_prefix_unsupported()]
    # A LoRA adapter is not a MegatronModule, so it states nothing. One draw of its dropout on
    # a reused row would serve every sequence that reads it.
    if any(
        isinstance(dropout, torch.nn.Dropout) and dropout.p > 0
        for wrapper in model.modules()
        if isinstance(wrapper, AdapterWrapper)
        for dropout in wrapper.adapter.modules()
    ):
        unsupported.append("LoRA adapter dropout")
    if unsupported:
        # Every layer of one type gives the same reasons.
        raise NotImplementedError(
            "shared-prefix batches do not support " + ", ".join(dict.fromkeys(unsupported))
        )
    for module in modules:
        module.shared_prefix_support_checked = True


def ensure_shared_prefix_support(
    module: "MegatronModule", packed_seq_params: PackedSeqParams | None
) -> None:
    """Run `check_shared_prefix_support` on `module` when it gets a shared-prefix batch, unless
    the last such check on the module, or on a module that holds it, passed.

    A model that no producer checked is checked here, on its first shared-prefix batch. A
    module whose last check raised is checked again on every such batch: a module of a class
    without support that calls this in its forward is refused every time. A module whose last
    check passed is not checked: this call reads one flag."""
    if (
        packed_seq_params is not None
        and packed_seq_params.seq_prefix is not None
        and not module.shared_prefix_support_checked
    ):
        check_shared_prefix_support(module)


def check_shared_prefix_model_call(
    model: "MegatronModule",
    packed_seq_params: PackedSeqParams | None,
    inference_context: "BaseInferenceContext | None" = None,
    replaced: PackedSeqParams | None = None,
) -> None:
    """What `GPTModel` and `HybridModel` check on the pack that their layers get, in `forward`
    and in `build_schedule_plan`.

    `replaced` is the `packed_seq_params` argument of a forward whose `cp_batch` gave the pack.
    A pack without shared prefixes in the place of an argument that has them is refused: the
    layers would run the rows of the argument as a flat pack. On a shared-prefix pack, a model
    that no producer checked is checked, `check_shared_prefix_mtp` checks the halo and what
    else the batch and the call decide, and an inference context is refused."""
    if packed_seq_params is None or packed_seq_params.seq_prefix is None:
        require_flat(replaced, "a cp_batch whose pack has no shared prefixes")
        return
    # Imported here: megatron.core.transformer imports this module when it is imported.
    from megatron.core.transformer.multi_token_prediction import check_shared_prefix_mtp

    ensure_shared_prefix_support(model, packed_seq_params)
    check_shared_prefix_mtp(packed_seq_params, model.config)
    if inference_context is not None:
        require_flat(packed_seq_params, "inference")


def check_shared_prefix_stack_call(
    stack: "HybridStack",
    packed_seq_params: PackedSeqParams | None,
    cp_group: torch.distributed.ProcessGroup,
    replaced: PackedSeqParams | None = None,
) -> None:
    """What `HybridStack.forward` checks on the pack that its layers get.

    `replaced` is the `packed_seq_params` argument of a forward whose
    `packed_seq_params_by_layout` gave the pack. A pack without shared prefixes in the place of
    an argument that has them is refused: the layers would run the rows of the argument as a
    flat pack. On a shared-prefix pack, a stack that is called outside a checked model is
    checked: a layer can hold a dropout that the config does not show. Above context-parallel
    size 1, contiguous rows are refused: a layer without a compute module converts no layout,
    so a stack of such layers may hold no layer that refuses these rows. The pack names the
    layout of its rows, else the `boundary_layout` of the stack does. `cp_group` is the
    context-parallel group of the batch."""
    if packed_seq_params is None or packed_seq_params.seq_prefix is None:
        require_flat(replaced, "a packed_seq_params_by_layout without shared prefixes")
        return
    ensure_shared_prefix_support(stack, packed_seq_params)
    if (
        cp_group.size() > 1
        and (packed_seq_params.cp_partition_mode or stack.boundary_layout) == "contiguous"
    ):
        require_flat(packed_seq_params, "HybridStack (contiguous layout)")


def _check_slot_multiple(plan: SharedPrefixPlan, cp_size: int) -> None:
    """Refuse a layout that context parallelism cannot shard. The zigzag layout cuts every slot
    into `2 * cp_size` equal chunks and gives each rank two of them. With a slot of another
    length the rows of the ranks do not partition the pack."""
    if cp_size > 1 and plan.slot_multiple % (2 * cp_size) != 0:
        raise ValueError(
            f"context-parallel size {cp_size} needs every slot of a shared-prefix pack to be a "
            f"multiple of {2 * cp_size} tokens, but the slot lengths of this pack have the "
            f"greatest common divisor {plan.slot_multiple}"
        )


def check_shared_prefix_rows(
    plan: SharedPrefixPlan, rows: int, cp_size: int, consumer: str = "attention"
) -> None:
    """Refuse a tensor that does not hold exactly the rows of the padded layout, and a layout
    that context parallelism cannot shard. `rows` counts the rows of all context-parallel ranks
    and `cp_size` the ranks. `consumer` names the caller in the message.

    Fused RoPE takes the rows from the segment boundaries and does not compare them with the
    tensor. Past the last row of the tensor it can read and write out of bounds. A row after
    the last boundary is written neither in its output nor in its gradient."""
    if plan.num_rows != rows:
        raise ValueError(
            f"the shared-prefix layout spans {plan.num_rows} rows but {consumer} received "
            f"{rows} tokens; the last slot must end at the last token"
        )
    _check_slot_multiple(plan, cp_size)


def get_rank_major_rows(
    plan: SharedPrefixPlan, packed_seq_params: PackedSeqParams, cp_size: int
) -> SharedPrefixRankMajorRows:
    """The rows of `plan` for a tensor in rank-major order at context-parallel size `cp_size`.
    `packed_seq_params` is the pack the plan was derived from. The rows are derived once per
    plan and size, so a consumer moves no tensor to the unsharded order and back."""
    rows = plan.rank_major_rows.get(cp_size)
    if rows is None:
        # The permutation below is defined only for slots that the zigzag layout can cut.
        _check_slot_multiple(plan, cp_size)
        q_index, kv_index, read_counts = plan.q_index, plan.kv_index, plan.read_counts
        if cp_size > 1:
            from megatron.core.ssm.mamba_context_parallel import (
                _redo_attention_load_balancing,
                _undo_attention_load_balancing,
            )

            # Where each row of the unsharded order sits in rank-major order.
            position = _undo_attention_load_balancing(
                torch.arange(plan.num_rows, device=q_index.device), cp_size, packed_seq_params
            )
            q_index = position.index_select(0, q_index)
            kv_index = position.index_select(0, kv_index)
            read_counts = _redo_attention_load_balancing(read_counts, cp_size, packed_seq_params)
        rows = SharedPrefixRankMajorRows(
            q_index=q_index, kv_index=kv_index, read_counts=read_counts
        )
        plan.rank_major_rows[cp_size] = rows
    return rows


def _layout_key(
    layout: tuple[Tensor | None, ...], device: torch.device, halo: int, total_tokens: int | None
) -> tuple | None:
    """What a cached plan was derived from. The plan is derived again when the key differs.

    A layout tensor enters by identity and by its version counter. Every in-place write advances
    the counter, also a write through a view. The halo, ``total_tokens``, the device and whether
    inference mode is on enter by value. A plan derived in inference mode holds inference
    tensors, which a backward cannot save, so it is not reused outside inference mode.

    The key cannot see a write that leaves the version counter unchanged: a write through
    ``tensor.data``, through a NumPy or DLPack view, or through another tensor that shares the
    storage without being a view. Build a new pack after such a write.

    Returns None when a layout field has no version counter: a tensor created in inference mode,
    or a field that is not a tensor. The plan of such a pack is derived on every call.
    """
    if any(
        tensor is not None and (not isinstance(tensor, Tensor) or tensor.is_inference())
        for tensor in layout
    ):
        return None
    return (
        device,
        halo,
        total_tokens,
        torch.is_inference_mode_enabled(),
        tuple(id(tensor) for tensor in layout),
        # The counter that autograd checks its saved tensors with.
        tuple(None if tensor is None else tensor._version for tensor in layout),
    )


def _derive_forks(
    heads: dict[tuple[int, int], list[int]],
    padded: list[int],
    lengths: list[int],
    packed_seq_params: PackedSeqParams,
    device: torch.device,
) -> SharedPrefixForks:
    """The forks of a pack. `heads` maps the first row and the length of a head to the
    dependent segments that continue it, in pack order. `padded` holds the first row of every
    segment and `lengths` its stored rows.

    Every index is built on the host and copied to `device` once per pack, so no consumer
    waits for the device to find the stored rows."""
    grids, masks, entries = [], [], []
    for segments in heads.values():
        sizes = torch.tensor([lengths[s] for s in segments])
        columns = torch.arange(int(sizes.max()))
        mask = columns < sizes[:, None]
        # After its end a line repeats its first row.
        grids.append(torch.tensor([padded[s] for s in segments])[:, None] + columns * mask)
        masks.append(mask)
        # A host tensor: this `nonzero` reads no device.
        entries.append(mask.flatten().nonzero().squeeze(1))

    def on_device(parts: list[Tensor], dtype: torch.dtype) -> Tensor:
        """The host tensors `parts`, flattened and joined, as one tensor on `device`."""
        parts = [torch.empty(0, dtype=dtype), *(part.flatten() for part in parts)]
        return torch.cat(parts).to(device)

    def index(values: list[int], dtype: torch.dtype = torch.int64) -> Tensor:
        """`values` as an index tensor on `device`."""
        return torch.tensor(values, dtype=dtype, device=device)

    # One copy to the device per kind of tensor. A fork holds views of them.
    rows, real = on_device(grids, torch.int64), on_device(masks, torch.bool)
    stored = on_device(entries, torch.int64)
    dependent_rows = on_device(
        [grid.flatten()[entry] for grid, entry in zip(grids, entries)], torch.int64
    )
    cells = [0, *itertools.accumulate(grid.numel() for grid in grids)]
    stops = [0, *itertools.accumulate(entry.numel() for entry in entries)]
    # The scan of the heads takes boundaries of the dtype of the boundaries of the pack.
    boundaries = packed_seq_params.cu_seqlens_q_padded
    if boundaries is None:
        boundaries = packed_seq_params.cu_seqlens_q
    return SharedPrefixForks(
        by_head=tuple(
            SharedPrefixFork(
                head_start=start,
                head_len=length,
                rows=rows[cells[fork] : cells[fork + 1]].view(grids[fork].shape),
                real=real[cells[fork] : cells[fork + 1]].view(grids[fork].shape),
                stored=stored[stops[fork] : stops[fork + 1]],
                own=dependent_rows[stops[fork] : stops[fork + 1]],
            )
            for fork, (start, length) in enumerate(heads)
        ),
        head_rows=index([row for start, length in heads for row in range(start, start + length)]),
        head_cu_seqlens=index(
            [0, *itertools.accumulate(length for _, length in heads)],
            boundaries.dtype if isinstance(boundaries, Tensor) else torch.int32,
        ),
        dependent_rows=dependent_rows,
        dependent_segments=index([s for segments in heads.values() for s in segments]),
        dependent_forks=index(
            [fork for fork, segments in enumerate(heads.values()) for _ in segments]
        ),
    )


def get_shared_prefix_plan(
    packed_seq_params: PackedSeqParams, device: torch.device | str | None = None
) -> SharedPrefixPlan:
    """Derive and validate the plan on the host."""
    if packed_seq_params.seq_prefix is None:
        raise ValueError("packed_seq_params has no seq_prefix")
    halo = packed_seq_params.seq_prefix_halo
    if (
        packed_seq_params.qkv_format != "thd"
        or packed_seq_params.cu_seqlens_q is None
        or packed_seq_params.seq_prefix_len is None
        or not isinstance(halo, int)
        or halo < 1
    ):
        raise ValueError(
            "seq_prefix needs qkv_format 'thd', cu_seqlens_q, seq_prefix_len and an integer "
            f"seq_prefix_halo >= 1 (got {halo!r})"
        )
    device = torch.device(device if device is not None else packed_seq_params.cu_seqlens_q.device)
    layout = (
        packed_seq_params.cu_seqlens_q,
        packed_seq_params.cu_seqlens_q_padded,
        packed_seq_params.seq_prefix,
        packed_seq_params.seq_prefix_len,
    )
    key = _layout_key(layout, device, halo, packed_seq_params.total_tokens)
    cache = packed_seq_params.seq_prefix_cache
    if key is not None and cache is not None and cache[0] == key:
        return cache[1]

    real = packed_seq_params.cu_seqlens_q.tolist()
    padded = packed_seq_params.cu_seqlens_q_padded
    padded = real if padded is None else padded.tolist()
    prefix = packed_seq_params.seq_prefix.tolist()
    prefix_len = packed_seq_params.seq_prefix_len.tolist()
    n = len(real) - 1
    if len(padded) != n + 1 or len(prefix) != n or len(prefix_len) != n:
        raise ValueError("seq_prefix and seq_prefix_len need one entry per cu_seqlens_q segment")
    if real[0] != 0 or padded[0] != 0:
        # Boundaries are cumulative lengths. Rows before the first slot would be in no slot.
        # `_check_slot_multiple` reads only the slot lengths, so it does not see them.
        raise ValueError("cu_seqlens_q and cu_seqlens_q_padded must start at 0")
    total = packed_seq_params.total_tokens
    if total is not None and padded[-1] > total:
        raise ValueError(
            f"padded layout ends at {padded[-1]} but the batch has {total} tokens; total_tokens "
            "counts the tokens of all context-parallel ranks"
        )
    lengths = [real[s + 1] - real[s] for s in range(n)]
    # +1 at the first row of every run of rows that a segment reads, -1 after its last row.
    reads = [0] * (padded[-1] + 1)
    for s in range(n):
        p, slot = prefix[s], padded[s + 1] - padded[s]
        if not 0 <= lengths[s] <= slot:
            raise ValueError(f"segment {s} has {lengths[s]} tokens in a slot of {slot}")
        if p == -1:
            if prefix_len[s] != 0:
                raise ValueError(f"independent segment {s} has seq_prefix_len {prefix_len[s]}")
        elif not (0 <= p < n and prefix[p] == -1):
            raise ValueError(f"segment {s} must continue an independent segment, not {p}")
        elif not 1 <= prefix_len[s] <= lengths[p] - halo:
            raise ValueError(
                f"segment {s} continues {prefix_len[s]} of segment {p}'s {lengths[p]} tokens: the "
                f"head must be non-empty and leave {halo} halo tokens after it"
            )
        elif lengths[s] < halo:
            raise ValueError(f"segment {s} has {lengths[s]} tokens, fewer than the halo of {halo}")

    q_rows, kv_rows, cu_q, cu_kv, heads = [], [], [0], [0], {}
    for s in range(n):
        if lengths[s] == 0:
            continue
        p = prefix[s]
        head = range(padded[p], padded[p] + prefix_len[s]) if p >= 0 else ()
        own = range(padded[s], padded[s] + lengths[s])
        for run in (head, own):
            if run:
                reads[run.start] += 1
                reads[run.stop] -= 1
        q_rows.extend(own)
        kv_rows.extend(head)
        kv_rows.extend(own)
        cu_q.append(cu_q[-1] + len(own))
        cu_kv.append(cu_kv[-1] + len(head) + len(own))
        if p >= 0:
            heads.setdefault((padded[p], prefix_len[s]), []).append(s)
    plan = SharedPrefixPlan(
        q_index=torch.tensor(q_rows, dtype=torch.int64, device=device),
        kv_index=torch.tensor(kv_rows, dtype=torch.int64, device=device),
        # Counted on the host, so no consumer waits for the device to count the rows.
        read_counts=torch.tensor(
            list(itertools.accumulate(reads[:-1])), dtype=torch.int64, device=device
        ),
        cu_seqlens_q=torch.tensor(cu_q, dtype=torch.int32, device=device),
        cu_seqlens_kv=torch.tensor(cu_kv, dtype=torch.int32, device=device),
        max_seqlen_q=max(lengths, default=0),
        max_seqlen_kv=max((prefix_len[s] + lengths[s] for s in range(n)), default=0),
        num_rows=padded[-1],
        slot_multiple=math.gcd(*(padded[s + 1] - padded[s] for s in range(n))),
        num_positions=max((prefix_len[s] + padded[s + 1] - padded[s] for s in range(n)), default=0),
        start_positions=torch.tensor(prefix_len, dtype=torch.int32, device=device),
        forks=_derive_forks(heads, padded, lengths, packed_seq_params, device),
    )
    # The entry holds the layout tensors, so no other tensor takes their ids while it is cached.
    # A copy of the pack does not carry the entry (PackedSeqParams.__getstate__).
    packed_seq_params.seq_prefix_cache = None if key is None else (key, plan, layout)
    return plan


def find_shared_prefixes(
    tokens: Tensor, prefix_lengths: Tensor, halo: int
) -> tuple[list[int], list[int]]:
    """Per row: the first row with its prefix, and the tokens it may leave to a row holding it."""
    # A column at or past the longest prefix is -1 in every row and tells no two rows apart.
    width = int(prefix_lengths.max()) if prefix_lengths.numel() else 0
    tokens = tokens[:, : max(width, 1)]
    columns = torch.arange(tokens.shape[1], device=tokens.device)
    prefixes = tokens.masked_fill(columns >= prefix_lengths[:, None], -1)
    groups = torch.unique(prefixes, dim=0, return_inverse=True)[1].tolist()
    first = {}
    return (
        [first.setdefault(group, row) for row, group in enumerate(groups)],
        [max(length - halo, 0) for length in prefix_lengths.tolist()],
    )
