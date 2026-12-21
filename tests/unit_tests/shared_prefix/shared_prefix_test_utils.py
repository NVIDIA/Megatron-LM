# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The harness of the shared-prefix tests: two batches, one pack builder, one model builder, and
the helpers that run a pack and compare two runs.

A sequence is a prompt followed by a completion. The flat pack stores every sequence whole. The
shared pack stores the first sequence of a prompt, its holder, whole. A later one, a dependent,
reads its first tokens (its head) from the rows of the holder and stores the rest: at least ``halo``
prompt tokens and its completion. A slot is the rows of a segment: its stored tokens, then pad rows.
"""

import importlib
import itertools
import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from megatron.core import parallel_state
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import gdp_stack_spec, hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.gated_delta_product import HAVE_FLA
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.moe import moe_logging
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.multi_token_prediction import MTPLossAutoScaler, MTPLossLoggingHelper
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.utils import is_te_min_version
from tests.unit_tests.context_parallel.runtime.replay_test_utils import _zigzag_shard
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

# Relative tolerances by dtype mode: ``logits`` for the largest logit difference over the
# largest reference logit, ``grads`` for the gradient difference of a parameter over its
# reference norm. The loss and the MTP loss per depth take ``scalars``, which defaults to
# ``logits``. bf16 is bf16 parameters, autocast is fp32 parameters under bf16 autocast.
TOLERANCES = {
    "fp32": dict(logits=1e-4, grads=5e-3),
    "bf16": dict(logits=3e-2, grads=1e-1),
    "autocast": dict(logits=3e-2, grads=1e-1),
}
# Reading the shared buffer as a flat pack must move the logits by at least this much.
CONTROL_MINIMUM = 1e-1
HIDDEN, HEADS, KV_GROUPS, VOCAB, MAX_SEQUENCE_LENGTH = 128, 8, 2, 512, 4096


@dataclass(frozen=True)
class Row:
    """The model and the ranks of one row of the parity table or of the refusal table."""

    model: type = HybridModel  # GPTModel or HybridModel
    pattern: str = "*-*-"  # the main stack: * is an attention layer, - an MLP layer
    stack: ModuleSpec | None = None  # stack spec of a HybridModel; with None an M is a Mamba layer
    mtp: int = 0  # MTP depths, each one attention and one MLP layer; the halo is mtp + 1
    mode: str = "fp32"  # a key of TOLERANCES
    tp: int = 1  # tensor-parallel ranks; above 1 the model runs with sequence parallelism
    cp: int = 1  # context-parallel ranks
    batch: dict | None = None  # None: BATCH
    mask: bool = False  # the model gets the padding mask of the pack
    runtime_cp: bool = False  # the pack carries cp_group and local_cp_size, as megatron/rl's do
    config: dict = field(default_factory=dict)  # TransformerConfig overrides
    tolerance: dict = field(default_factory=dict)  # overrides of TOLERANCES[mode]
    gathered_calls: int | None = None  # calls of the gathered attention call, when counted
    rl: dict | None = None  # megatron/rl's packer builds the packs: the keys of run_rl_bins


def skip_unless_runnable(row: Row) -> None:
    """Skip a row that this session cannot run. Every rank of a CI job runs the same session
    and must collect the same tests, so a row is collected on every world size and skips here.
    A row takes ``tp * cp`` ranks; the other ranks of the job run it as data-parallel replicas."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if Utils.world_size % (row.tp * row.cp):
        pytest.skip(f"needs a world size divisible by {row.tp * row.cp}")
    if ("*" in row.pattern or row.mtp) and not is_te_min_version("2.15.0"):
        pytest.skip("the gathered attention call requires Transformer Engine >= 2.15")
    if "M" in row.pattern:
        pytest.importorskip("mamba_ssm")
        pytest.importorskip("causal_conv1d")
    if row.stack is gdp_stack_spec and not HAVE_FLA:
        pytest.skip("needs the flash-linear-attention kernels of the gated delta product")


def build_model(row: Row) -> torch.nn.Module:
    """Build the model of a row on the current TP and CP groups: seeded, without dropout, in
    training mode, with grouped-query attention and RoPE."""
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    cp_size = parallel_state.get_context_parallel_world_size()
    config = dict(
        num_layers=len(row.pattern),
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_query_groups=KV_GROUPS,
        kv_channels=HIDDEN // HEADS,
        ffn_hidden_size=4 * HIDDEN,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        normalization="RMSNorm",
        add_bias_linear=False,
        # Fused RoPE is what a launch from the command line runs.
        apply_rope_fusion=True,
        params_dtype=torch.bfloat16 if row.mode == "bf16" else torch.float32,
        bf16=row.mode == "bf16",
        attention_backend=AttnBackend.auto,
        use_cpu_initialization=True,
        tensor_model_parallel_size=tp_size,
        context_parallel_size=cp_size,
        # Collectives only: point-to-point attention next to the collectives of these tests on
        # the same group can keep NCCL from finalizing the group. Before 2.18 Transformer
        # Engine has no all-gather attention for thd packs.
        cp_comm_type="all_gather" if cp_size > 1 and is_te_min_version("2.18.0") else None,
        sequence_parallel=tp_size > 1,
        # With the default (0.02) attention is nearly uniform, and a wrong position or a lost
        # prefix barely moves the logits.
        init_method_std=0.1,
    )
    if row.model is GPTModel:
        # A GPT layer is one attention and one MLP layer: one "*-" of the pattern.
        config["num_layers"] = len(row.pattern) // 2
        if row.mtp:
            config["mtp_num_layers"] = row.mtp
    config.update(row.config)

    # set_attention_backend asserts that the process-wide NVTE switches are unset or equal to
    # what the model needs, and the conftest sets two of them before every test. Transformer
    # Engine also reuses its last backend choice while the attention parameters repeat.
    clear_nvte_env_vars()
    te_attention = "transformer_engine.pytorch.attention.dot_product_attention"
    te_attention = importlib.import_module(te_attention + ".dot_product_attention")
    te_attention._attention_backends["attention_params"] = None
    torch.manual_seed(0)
    config = TransformerConfig(**config)
    common = dict(
        config=config,
        vocab_size=VOCAB,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        position_embedding_type="rope",
        share_embeddings_and_output_weights=False,
    )
    if row.model is GPTModel:
        mtp_spec = get_gpt_layer_with_transformer_engine_spec()
        model = GPTModel(
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            mtp_block_spec=(
                get_gpt_mtp_block_spec(config, mtp_spec, use_transformer_engine=True)
                if row.mtp
                else None
            ),
            **common,
        )
    else:
        model = HybridModel(
            hybrid_stack_spec=row.stack or hybrid_stack_spec,
            hybrid_layer_pattern=row.pattern + "/*-" * row.mtp,
            **common,
        )
    return model.cuda().train()


@contextmanager
def model_parallel(row: Row):
    """Megatron parallel state of a row, and weight 1 for the MTP loss in the backward of the
    main loss: the scale is a class attribute that another test of the process may have set."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=row.tp, context_parallel_size=row.cp)
    previous = MTPLossAutoScaler.main_loss_backward_scale
    MTPLossAutoScaler.main_loss_backward_scale = torch.tensor(1.0, device="cuda")
    # The same for the router losses. The MoE tracker keeps the layer count of its first model.
    previous_moe = MoEAuxLossAutoScaler.main_loss_backward_scale
    MoEAuxLossAutoScaler.main_loss_backward_scale = torch.tensor(1.0, device="cuda")
    moe_logging.destroy_moe_metrics_tracker()
    try:
        model_parallel_cuda_manual_seed(123)
        yield
    finally:
        MTPLossAutoScaler.main_loss_backward_scale = previous
        MoEAuxLossAutoScaler.main_loss_backward_scale = previous_moe
        moe_logging.destroy_moe_metrics_tracker()
        Utils.destroy_model_parallel()


# The head of a dependent that reads its whole prompt but the halo.
WHOLE = "whole"
# The default batch of `build_batch`. A sequence is (prompt, completion tokens, head): the
# prompt is an index into ``prompts`` (prompt lengths), and the head is the number of prompt
# tokens the sequence reads from the first sequence of its prompt, None if it is stored whole.
# The sequences are listed in the segment order of both packs. The numbers are chosen so that:
# * the holder of prompt 0 (191 tokens) is longer than the Mamba scan chunk of 128, and the
#   heads of its dependents end before and after row 128;
# * a head of 2 tokens and, at halo 1, a dependent of 2 stored tokens are shorter than the 3
#   tokens that the causal convolution (width 4) reads back;
# * at halo 1 no stored length is a multiple of 4, so every slot of the shared pack has pad
#   rows; the slot of the dependent that reaches the last position (228) has them at halo 3 too;
# * the flat pack (874 tokens) and the unpadded shared buffer (478 at halo 1, 482 at halo 3)
#   have an even number of rows, which tensor-parallel size 2 splits.
BATCH = dict(
    prompts=(150, 5, 20),
    sequences=(
        (0, 41, None),  # read by dependents at two head lengths
        (1, 64, None),  # holder of a prompt of a few tokens
        (0, 1, WHOLE),  # a single-token completion, away from its holder
        (2, 9, None),  # shares nothing
        (1, 30, 2),  # a head shorter than the reach of the convolution
        (0, 78, WHOLE),  # the head of the single-token one, behind it and longer
        (0, 21, 96),  # a shorter head than its siblings
    ),
)
SLOT_MULTIPLE = 4  # of the shared pack, and of the flat pack under context parallelism
# The batch of the rows that pass no mask where a flat pack counts its pad rows, such as an MoE
# router above context-parallel size 1. Every sequence and every stored length is a multiple of
# 4: prompts of 3 modulo 4, completions of 1 modulo 4, and heads that leave 3 prompt tokens.
# Neither pack has a pad row.
ALIGNED_BATCH = dict(
    prompts=(151, 99, 3),
    sequences=(
        (0, 41, None),
        (0, 77, 148),
        (0, 21, 148),
        (1, 65, None),
        (1, 1, 96),
        (1, 29, 96),
        (2, 5, None),
        (2, 1, None),  # a prompt of 3 tokens, stored whole twice
    ),
)


def build_pack(
    lengths: list,
    slots: list | None = None,
    holders: list | None = None,
    heads: list | None = None,
    halo: int | None = None,
    *,
    max_seqlen: int | None = None,
    on: torch.device | str | None = None,
    **fields,
) -> PackedSeqParams:
    """A thd PackedSeqParams from lists with one entry per segment: the stored tokens, the rows
    of the slot (None: no padded boundaries) and, for a shared pack, the holder (-1 for none)
    and the head tokens read from it. ``fields`` sets other fields. Nothing is validated.

    A flat pack gets the key-value boundaries of its queries. A shared pack gets none: the
    gathered call does not read them."""

    def int32(values):
        return torch.tensor(values, dtype=torch.int32, device=on)

    real = int32([0, *itertools.accumulate(lengths)])
    padded = None if slots is None else int32([0, *itertools.accumulate(slots)])
    pack = dict(
        qkv_format="thd",
        cu_seqlens_q=real,
        cu_seqlens_q_padded=padded,
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
        total_tokens=sum(lengths if slots is None else slots),
        pad_between_seqs=slots is not None and list(slots) != list(lengths),
    )
    if holders is None:
        pack.update(cu_seqlens_kv=real, cu_seqlens_kv_padded=padded)
    else:
        pack.update(seq_prefix=int32(holders), seq_prefix_len=int32(heads), seq_prefix_halo=halo)
    return PackedSeqParams(**(pack | fields))


@dataclass
class Pack:
    """A token buffer with one entry per row, on the CPU, and the lists of its build_pack call."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    labels: torch.Tensor  # next-token target of a row, -1 where the row predicts no completion
    loss_mask: torch.Tensor  # 1 on a stored token, 0 on a pad row
    rows: torch.Tensor  # the row that stands for each token of each sequence, in batch order
    lists: dict  # lengths, slots, max_seqlen and, for a shared pack, holders, heads, halo

    @property
    def padding_mask(self) -> torch.Tensor:
        """True on a pad row and on the last token of every sequence. That token is a real row
        that no other segment reads, so only the mask gives it weight 0."""
        mask = self.loss_mask == 0
        lengths, slots = self.lists["lengths"], self.lists["slots"] or self.lists["lengths"]
        starts = torch.tensor([0, *itertools.accumulate(slots)][:-1])
        mask[starts + torch.tensor(lengths) - 1] = True
        return mask


def build_batch(halo: int, cp_size: int = 1, batch: dict = BATCH) -> tuple[Pack, Pack, Pack]:
    """The flat pack, the shared pack and the control pack of a batch.

    The flat pack is padded only under context parallelism: at fp32 Transformer Engine runs its
    unfused backend, which cuts a thd buffer by cu_seqlens_q alone. The shared pack always has
    padded slots. The control pack is the shared buffer without the shared-prefix fields,
    padded as the flat pack is: a dependent then lacks its head.
    """
    generator = torch.Generator().manual_seed(1)
    # Token 0 is the padding token, so no real token uses it.
    prompts = [torch.randint(1, VOCAB, (n,), generator=generator) for n in batch["prompts"]]
    first, sequences = {}, []
    for index, (prompt, completion, head) in enumerate(batch["sequences"]):
        completion = torch.randint(1, VOCAB, (completion,), generator=generator)
        holder = -1 if head is None else first[prompt]
        first.setdefault(prompt, index)
        head = 0 if head is None else len(prompts[prompt]) - halo if head == WHOLE else head
        assert holder < 0 or 1 <= head <= len(prompts[prompt]) - halo, "a head needs its halo"
        ids = torch.cat([prompts[prompt], completion])
        sequences.append((ids, len(prompts[prompt]), holder, head))

    def assemble(shared: bool, multiple: int) -> Pack:
        heads = [head if shared else 0 for _, _, _, head in sequences]
        lengths = [len(ids) - head for (ids, _, _, _), head in zip(sequences, heads)]
        slots = [-(-length // multiple) * multiple for length in lengths]
        starts = [0, *itertools.accumulate(slots)]
        input_ids = torch.zeros(starts[-1], dtype=torch.long)
        position_ids, loss_mask = torch.zeros_like(input_ids), torch.zeros(starts[-1])
        labels, rows = torch.full_like(input_ids, -1), []
        for (ids, prompt, holder, _), head, start, length in zip(sequences, heads, starts, lengths):
            stored = slice(start, start + length)
            input_ids[stored], position_ids[stored] = ids[head:], head + torch.arange(length)
            loss_mask[stored] = 1
            # The last stored prompt row predicts the first completion token, and every
            # completion row but the last predicts the next one.
            labels[start + prompt - head - 1 : start + length - 1] = ids[prompt:]
            rows += [starts[holder] + torch.arange(head), start + torch.arange(length)]
        lists = dict(
            lengths=lengths,
            slots=None if multiple == 1 else slots,
            max_seqlen=max(head + slot for head, slot in zip(heads, slots)),
        )
        if shared:
            lists.update(holders=[holder for _, _, holder, _ in sequences], heads=heads, halo=halo)
        return Pack(input_ids, position_ids, labels, loss_mask, torch.cat(rows), lists)

    flat_multiple = SLOT_MULTIPLE if cp_size > 1 else 1
    flat, shared = assemble(False, flat_multiple), assemble(True, SLOT_MULTIPLE)
    control = assemble(True, flat_multiple)
    for name in ("holders", "heads", "halo"):
        del control.lists[name]
    # A builder error would make the two packs agree on the wrong tokens.
    for name in ("input_ids", "position_ids", "labels"):
        assert torch.equal(getattr(shared, name)[shared.rows], getattr(flat, name)[flat.rows])
    return flat, shared, control


@dataclass
class RunResult:
    """What one forward (and backward) of a model produced, combined over the ranks."""

    logits: torch.Tensor  # [tokens of all sequences, vocab], float64, in batch order
    loss: float
    grads: dict | None  # parameter name -> float64 gradient
    mtp_loss: list  # the MTP loss of the model per depth
    mtp_tokens: list  # the tokens that the MTP acceptance rate counts, per depth
    router_losses: dict  # router metric name -> the logged value of every MoE layer
    expert_counts: list  # per router: the tokens per expert, or its quantile histogram


def _reduce(tensor: torch.Tensor, over_tp: bool = True) -> torch.Tensor:
    """Sum a per-rank quantity over the CP group and, when asked, over the TP group."""
    if over_tp and parallel_state.get_tensor_model_parallel_world_size() > 1:
        torch.distributed.all_reduce(tensor, group=parallel_state.get_tensor_model_parallel_group())
    if parallel_state.get_context_parallel_world_size() > 1:
        torch.distributed.all_reduce(tensor, group=parallel_state.get_context_parallel_group())
    return tensor


def model_inputs(row: Row, pack: Pack) -> tuple[dict, torch.Tensor | None]:
    """The forward arguments of this rank for a pack, and the rows of the pack that the rank
    holds (None without context parallelism)."""
    local = None
    if row.cp > 1:
        # Chunk r and chunk 2 * cp - 1 - r of every slot, as Transformer Engine partitions it.
        slots, cp_rank = pack.lists["slots"], parallel_state.get_context_parallel_rank()
        local = _zigzag_shard(torch.arange(sum(slots)), slots, row.cp, cp_rank)

    def shard(tensor: torch.Tensor) -> torch.Tensor:
        return (tensor if local is None else tensor.index_select(0, local)).cuda()

    inputs = dict(
        input_ids=shard(pack.input_ids)[None],
        position_ids=shard(pack.position_ids)[None],
        attention_mask=None,
        packed_seq_params=build_pack(**pack.lists, on="cuda"),
    )
    if row.mtp and row.cp > 1 and "holders" not in pack.lists:
        # Under context parallelism the MTP roll runs inside the slots, and without a mask a
        # flat pack would count its pad rows. A shared pack gets no mask: the MTP loss takes
        # its pad rows from the plan. On one rank the model gets no loss mask.
        inputs["loss_mask"] = shard(pack.loss_mask)[None]
    if row.tp > 1:
        # The model gathers the vocabulary, so every TP rank computes the same loss.
        inputs["runtime_gather_output"] = True
    if row.mask:
        inputs["padding_mask"] = shard(pack.padding_mask)[None]
    if row.runtime_cp:
        params, group = inputs["packed_seq_params"], parallel_state.get_context_parallel_group()
        params.local_cp_size, params.cp_group = row.cp, group
    return inputs, local


def collect(model: torch.nn.Module, row: Row, backward: bool) -> dict:
    """The gradients and the logged MTP values of the last forward, combined over the ranks.

    A rank holds the gradient of the rows it owns, and two packs give a rank different rows, so
    the gradients are summed over the CP group, and over the TP group unless the parameter is
    TP-sharded. A CP rank logs the MTP loss sum of its rows over the token count of the group,
    times the CP size, so the mean over the group compares.
    """
    grads = None
    if backward:
        grads = {}
        for name, param in model.named_parameters():
            grad = torch.zeros_like(param) if param.grad is None else param.grad
            sharded = bool(getattr(param, "tensor_model_parallel", False))
            grads[name] = _reduce(grad.detach().double().clone(), over_tp=not sharded)
    logged = {
        key: _reduce(value.detach().double().clone(), over_tp=False).tolist()
        for key, value in MTPLossLoggingHelper.tracker.items()
        if key in ("loss_values", "total_values")
    }
    # Summed over the ranks: a rank logs the router losses and counts the tokens of its rows.
    routers = [module for module in model.modules() if isinstance(module, TopKRouter)]
    layers = [router.layer_number - 1 for router in routers]
    counts = [
        router.local_tokens_per_expert if router.enable_expert_bias else router.qb_histogram
        for router in routers
    ]
    return dict(
        grads=grads,
        mtp_loss=[value / row.cp for value in logged.get("loss_values", [])],
        mtp_tokens=logged.get("total_values", []),
        router_losses={
            name: _reduce(entry.values[layers].double()).tolist()
            for name, entry in moe_logging.get_moe_metrics_tracker().metrics.items()
        },
        expert_counts=[_reduce(count.flatten().clone()).tolist() for count in counts],
    )


def reset_run_state(model: torch.nn.Module) -> None:
    """Clear the gradients and what a forward adds to: the MTP and MoE trackers and, in every
    router, the token counts, the quantile histogram, its logit range and the global-loss counts."""
    model.zero_grad(set_to_none=True)
    MTPLossLoggingHelper.tracker.clear()
    moe_logging.get_moe_metrics_tracker().clear()
    for router in (module for module in model.modules() if isinstance(module, TopKRouter)):
        for name in ("local_tokens_per_expert", "qb_histogram", "qb_logit_span"):
            if getattr(router, name) is not None:
                getattr(router, name).zero_()
        router.reset_global_aux_loss_tracker()


def run_pack(
    model: torch.nn.Module, row: Row, pack: Pack, backward: bool = True, change=None
) -> RunResult:
    """One forward of a pack, the cross entropy over its completion targets, and the backward.

    The loss is the sum over the rows that have a target, divided by the number of targets of
    the batch. With context parallelism this rank runs its own rows; the logits and the loss
    are then combined over the CP group. ``change`` edits the forward arguments in place: the
    refusal table passes it.
    """
    reset_run_state(model)
    inputs, local = model_inputs(row, pack)
    if change is not None:
        change(model, inputs)
    labels = (pack.labels if local is None else pack.labels.index_select(0, local)).cuda()
    with nullcontext() if backward else torch.no_grad():
        with torch.autocast("cuda", torch.bfloat16, enabled=row.mode == "autocast"):
            logits = model(**inputs)[0]
        targets = (labels >= 0).nonzero().flatten()
        loss = F.cross_entropy(
            logits.index_select(0, targets).double(), labels[targets], reduction="sum"
        ) / int((pack.labels >= 0).sum())
    if backward:
        loss.backward()

    values = logits.detach().double()
    if local is not None:
        # Put the rows of every rank back at their buffer rows.
        group, local = parallel_state.get_context_parallel_group(), local.cuda()
        parts = [torch.empty_like(values) for _ in range(row.cp)]
        torch.distributed.all_gather(parts, values.contiguous(), group=group)
        owners = [torch.empty_like(local) for _ in range(row.cp)]
        torch.distributed.all_gather(owners, local, group=group)
        values = values.new_empty(pack.input_ids.numel(), values.shape[-1])
        for part, owner in zip(parts, owners):
            values[owner] = part
    return RunResult(
        logits=values.index_select(0, pack.rows.cuda()),
        loss=float(_reduce(loss.detach().double().reshape(1).clone(), over_tp=False)),
        **collect(model, row, backward),
    )


def compare_runs(candidate: RunResult, reference: RunResult) -> dict:
    """Relative differences of two runs of one model on one batch: ``logits`` (the largest
    difference over the largest reference logit), ``loss``, ``mtp`` (the largest over the
    depths) and ``grads`` (per parameter, the norm of the difference over the norm of the
    reference gradient, for the parameters whose reference norm is at least 1e-4 of the largest).
    """
    for run in (candidate, reference):
        # A NaN compares false: its parameter would drop out of the comparison below.
        tensors = [run.logits, *(run.grads or {}).values()]
        assert all(map(math.isfinite, [run.loss, *run.mtp_loss]))
        assert all(map(math.isfinite, itertools.chain(*run.router_losses.values())))
        assert all(bool(tensor.isfinite().all()) for tensor in tensors)
    # ``router``: the largest difference of a router loss, over the metrics and the MoE layers.
    losses = [[*itertools.chain(*run.router_losses.values())] for run in (candidate, reference)]
    spread = float((candidate.logits - reference.logits).abs().max())
    diff = dict(
        logits=spread / float(reference.logits.abs().max()),
        loss=abs(candidate.loss - reference.loss) / abs(reference.loss),
        mtp=max(
            (abs(a - b) / abs(b) for a, b in zip(candidate.mtp_loss, reference.mtp_loss)),
            default=0.0,
        ),
        router=max((abs(a - b) / abs(b) for a, b in zip(*losses)), default=0.0),
    )
    if candidate.grads is not None and reference.grads is not None:
        norms = {name: float(grad.norm()) for name, grad in reference.grads.items()}
        floor = 1e-4 * max(norms.values())
        diff["grads"] = {
            name: float((candidate.grads[name] - reference.grads[name]).norm()) / norm
            for name, norm in norms.items()
            if norm >= floor and norm > 0.0
        }
    return diff


TAIL = 8  # pad rows behind the last slot of a row with one bin; its two runs get the same number
# max_sequences_per_bin: more than a bin holds, as in a run, so a bin ends in empty segments.
ROOM = 12


def rl_trajectories(batch: dict) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """The sequences of a batch as megatron/rl gets them: token rows padded with 0, the mask of
    the generated tokens and the lengths before padding."""
    flat = build_batch(1, batch=batch)[0]  # every sequence whole, back to back
    lengths = flat.lists["lengths"]
    # The row before a generated token has a label.
    generated = [F.pad(labels[:-1] >= 0, (1, 0)) for labels in flat.labels.split(lengths)]
    return pad_sequence(flat.input_ids.split(lengths), True), pad_sequence(generated, True), lengths


def rl_pack(
    trajs, masks, lengths, halo: int, bin_size: int, multiple: int = 1, on: str = "cpu"
) -> tuple:
    """Pack with megatron/rl's SequencePacker and build the PackedSeqParams of every bin on
    ``on``. Returns the tokens, the position ids, the loss mask, the PackingInfo and the params."""
    # megatron.rl is imported where it is used: its agents and servers load with rl_utils, and
    # the determinism tests that import this file do not need them.
    from megatron.rl import sequence_packing_utils as packing

    packer = packing.SequencePacker(bin_size, 0, ROOM, multiple, shared_prefix_halo=halo)
    with pytest.MonkeyPatch.context() as patch:
        # A run hands each data-parallel rank its bins. Here one rank gets them all.
        patch.setattr(packing, "get_tokenizer", lambda: None)
        patch.setattr(packing.mpu, "get_data_parallel_rank", lambda: 0)
        patch.setattr(packing.mpu, "get_data_parallel_world_size", lambda: 1)
        packed = packer.pack_sequences(trajs, masks, seq_lengths=lengths)
        packed = packing.distribute_packed_bins(*packed)
    params = [
        packing.create_packed_seq_params_for_bin(packed[3], index, bin_size, ROOM, on, multiple)
        for index in range(len(packed[0]))
    ]
    return *packed, params


class _RLModel(torch.nn.Module):
    """A model behind the call that get_logprobs makes, which is the call of Float16Module: it
    takes ``fp32_output``. The model runs under the autocast of the row."""

    def __init__(self, model: torch.nn.Module, row: Row) -> None:
        super().__init__()
        self.module, self.config, self.autocast = model, model.config, row.mode == "autocast"

    def forward(self, *args, fp32_output: bool = True, **kwargs) -> torch.Tensor:
        with torch.autocast("cuda", torch.bfloat16, enabled=self.autocast):
            logits = self.module(*args, **kwargs)
        return logits.float() if fp32_output else logits


def run_rl_bins(model: torch.nn.Module, row: Row, halo: int, control: bool = False) -> RunResult:
    """Pack the batch of a row with megatron/rl's packer and run every bin through get_logprobs
    and the GRPO loss, as its training step does. ``halo`` 0 packs flat bins. ``control`` reads
    the shared bins without the fields, forward only. The logits of the result are the
    next-token log-probabilities at every row of every sequence but its last, in batch order.
    ``row.rl`` holds ``dependents`` (of the shared run), ``bins`` (of the shared and of the flat
    run, default (1, 1)) and ``bin_size`` (default: one bin that ends in TAIL pad rows)."""
    from megatron.rl import rl_utils, sequence_packing_utils, training_setup
    from megatron.training.config import RLConfig

    sequences = trajs, masks, _ = rl_trajectories(row.batch or BATCH)
    multiple = 2 * row.cp if row.cp > 1 else 1  # as megatron/rl packs under context parallelism
    bin_size = row.rl.get("bin_size")
    if bin_size is None:
        # The end of the last slot of a bin with room for every sequence whole, plus TAIL.
        info = rl_pack(*sequences, halo, multiple * trajs.numel(), multiple)[3]
        bin_size = info.seq_starts[0][-1] + TAIL
    tokens, positions, mask, info, params = rl_pack(*sequences, halo, bin_size, multiple, "cuda")
    # The launch check of megatron/rl accepts the model that the row trains.
    training_setup.check_share_prefixes_model(model.config, [model])
    # Parity cannot see a packer that shares nothing.
    bins, found = row.rl.get("bins", (1, 1)), (len(params), len(info.seq_prefix))
    expected = (bins[0], row.rl["dependents"]) if halo else (bins[1], 0)
    assert found == expected, f"{found} bins and dependents, not {expected}"
    generator = torch.Generator().manual_seed(2)
    inference = [-torch.rand(int(generated.sum()), generator=generator) for generated in masks]
    inference = sequence_packing_utils.pack_inference_logprobs(inference, info, masks, bin_size)[0]
    advantages = torch.linspace(1, 2, len(trajs))  # of one sign: the terms of the loss add up
    wrapped, loss, logprobs_of = _RLModel(model, row), 0.0, {}
    with pytest.MonkeyPatch.context() as patch:
        # The process-wide state that get_logprobs reads.
        args = SimpleNamespace(fp16=False, bf16=row.mode == "bf16")
        patch.setattr(rl_utils, "get_args", lambda: args)
        patch.setattr(rl_utils, "get_run_config", lambda: SimpleNamespace(rl=RLConfig()))
        patch.setattr(rl_utils, "get_nvtx_range", lambda: lambda *_, **__: nullcontext())
        for index, pack in enumerate(params):
            indices, starts, one = info.bin_seq_indices[index], info.seq_starts[index], [index]
            stored = [info.seq_lengths[sequence] for sequence in indices]
            # A bin carries the fields only if it holds a dependent, and then the packer's halo.
            shares = any(sequence in info.seq_prefix for sequence in indices)
            fields = (pack.seq_prefix is not None, pack.seq_prefix_halo)
            assert fields == (shares, halo if shares else None), f"fields of bin {index}: {fields}"
            if control:
                pack.seq_prefix = pack.seq_prefix_len = pack.seq_prefix_halo = None
            call = dict(sequence_packing=True, packed_seq_params=pack)
            ids, position_ids = tokens[one].cuda(), positions[one].cuda()
            # The old log-probabilities, as logprobs_forward_step computes them. The reset drops
            # what the pass logged; a row with an MoE layer or MTP has one bin.
            model.eval()
            old = rl_utils.get_logprobs(wrapped, ids, position_ids, no_grad=True, **call)
            model.train()
            reset_run_state(model)
            logprobs = old if control else rl_utils.get_logprobs(wrapped, ids, position_ids, **call)
            # The old policy is also the reference policy, as in the first step of a run.
            grpo = dict(clamp_eps_lower=0.2, clamp_eps_upper=0.2, kl_beta=0.1, entropy_weight=0.01)
            grpo.update(inference_logprobs=inference[one].cuda(), seq_starts=starts)
            terms, *_ = rl_utils.calculate_grpo_loss(
                logprobs, old, old, advantages[indices], seq_lengths=stored, **grpo
            )
            loss = loss + (terms.double() * mask[one, 1:].cuda()).sum() / int(masks.sum())
            for sequence, start, length in zip(indices, starts, stored):
                holder, head = info.seq_prefix.get(sequence, (sequence, 0))
                own = start + torch.arange(length)
                # RoPE takes the start positions from the plan, so parity does not see these.
                found = positions[index, own].tolist()
                assert found == [*range(head, head + length)], f"position ids from {found[0]}"
                rows = torch.cat([starts[indices.index(holder)] + torch.arange(head), own[:-1]])
                logprobs_of[sequence] = logprobs[0, rows.cuda()].detach().double()
        if not control:
            loss.backward()
    return RunResult(
        logits=torch.cat([logprobs_of[sequence] for sequence in range(len(trajs))])[:, None],
        loss=float(loss),
        **collect(model, row, not control),
    )


def run_row(model: torch.nn.Module, row: Row) -> tuple[RunResult, RunResult, RunResult]:
    """The flat run, the shared run and the control run of a row. The shared pack runs first:
    the flat pack, which is the reference, then runs on modules that made a gathered call, as
    in a run that alternates the two. The control is forward only."""
    if row.rl is not None:
        shared_run = run_rl_bins(model, row, row.mtp + 1)
        flat_run = run_rl_bins(model, row, 0)
        return flat_run, shared_run, run_rl_bins(model, row, row.mtp + 1, control=True)
    flat, shared, control = build_batch(row.mtp + 1, row.cp, row.batch or BATCH)
    shared_run = run_pack(model, row, shared)
    return run_pack(model, row, flat), shared_run, run_pack(model, row, control, backward=False)


def assert_parity(row: Row) -> None:
    """Assert that the shared pack and the flat pack of the batch give, on the same weights,
    the same logits, loss, MTP loss and token count per depth, and gradient of every compared
    parameter. The control run must differ, or the batch would not test the prefix."""
    with model_parallel(row):
        model = build_model(row)
        flat, shared, control = run_row(model, row)
        diff = compare_runs(shared, flat)
        control_diff = compare_runs(control, flat)["logits"]

    tolerance = {**TOLERANCES[row.mode], **row.tolerance}
    scalars = tolerance.get("scalars", tolerance["logits"])
    assert diff["logits"] < tolerance["logits"], f"the logits differ by {diff['logits']:.3e}"
    assert diff["loss"] < scalars, f"the loss differs by {diff['loss']:.3e}"
    assert len(flat.mtp_loss) == len(shared.mtp_loss) == row.mtp, "no MTP loss per depth"
    assert diff["mtp"] < scalars, f"MTP loss {shared.mtp_loss} against {flat.mtp_loss}"
    # Without the read counts of the plan a reused prompt row would count once.
    assert (
        len(flat.mtp_tokens) == row.mtp and shared.mtp_tokens == flat.mtp_tokens
    ), f"MTP token counts {shared.mtp_tokens} against {flat.mtp_tokens}"
    for name, error in diff["grads"].items():
        assert error < tolerance["grads"], f"the gradient of {name} differs by {error:.3e}"
    if flat.expert_counts:
        # Both runs log into one tracker, the shared run first: each must log every loss itself.
        assert flat.router_losses and all(map(all, flat.router_losses.values())), flat.router_losses
        assert shared.router_losses.keys() == flat.router_losses.keys(), [*shared.router_losses]
        assert diff["router"] < scalars, f"{shared.router_losses} against {flat.router_losses}"
        # Without the token weights a router counts a reused row once and a pad row as a token.
        counts = f"expert counts {shared.expert_counts} against {flat.expert_counts}"
        assert all(map(any, flat.expert_counts)), counts
        assert shared.expert_counts == flat.expert_counts, counts
    assert control_diff > CONTROL_MINIMUM, (
        f"the shared buffer read as a flat pack differs from the flat pack by only "
        f"{control_diff:.3e}: the batch does not test the prefix"
    )
