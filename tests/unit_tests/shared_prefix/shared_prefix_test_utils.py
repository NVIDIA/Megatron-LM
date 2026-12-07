# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Models, batches and run/compare helpers of the shared-prefix tests.

Words used here:

* prompt, completion: a sequence is one prompt followed by one completion. Several sequences
  can have the same prompt.
* logical row: token ``t`` of sequence ``(r, g)`` (prompt ``r``, completion ``g``), counted in
  the order prompt 0 / completion 0, prompt 0 / completion 1, ... Every pack maps each logical
  row to the buffer row whose output stands for it (``Pack.logical_rows``).
* flat pack: every sequence is stored whole, as an ordinary thd pack.
* shared pack: the first sequence of a prompt (the holder) is stored whole. Every other sequence
  of that prompt (a dependent) stores its last ``halo`` prompt tokens and its completion, and
  names the holder in ``PackedSeqParams.seq_prefix``.

A parity test runs both packs on the same weights and compares the logits, the loss and the
gradient of every parameter.
"""

from __future__ import annotations

import importlib
import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core import parallel_state
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.multi_token_prediction import MTPLossAutoScaler, MTPLossLoggingHelper
from megatron.core.utils import is_te_min_version
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

# Largest logit difference over the largest reference logit, and largest relative gradient
# difference of a parameter, between the shared pack and the flat pack of an fp32 model with
# Mamba layers. The scan of a dependent starts from an empty state and gets the state of its
# head as a separate term, so its rows round differently.
LOGITS_TOLERANCE = 2e-3
GRADS_TOLERANCE = 2e-2
# The same for an fp32 model without Mamba layers. Every row runs the same operations in both
# packs; only the sums of the backward differ in order.
NO_MAMBA_LOGITS_TOLERANCE = 1e-4
NO_MAMBA_GRADS_TOLERANCE = 5e-3
# The same for runs in bf16 (bf16 parameters, or fp32 parameters under bf16 autocast).
MIXED_LOGITS_TOLERANCE = 3e-2
MIXED_GRADS_TOLERANCE = 1e-1
# Reading the shared buffer as a flat pack must move the logits by at least this much.
CONTROL_MINIMUM = 1e-1

requires_gathered_call = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_te_min_version("2.15.0")),
    reason="the gathered attention call requires CUDA and Transformer Engine >= 2.15",
)


def device() -> torch.device:
    """The current CUDA device, or the CPU when CUDA is absent."""
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


# ----------------------------------------------------------------------------- models

# One entry per model name. ``unit`` is repeated to fill the main stack: M is a Mamba layer,
# * an attention layer, - an MLP layer and E an MoE layer. ``mtp`` is the number of MTP depths;
# each depth is one attention and one MLP layer.
# ``gqa`` gives the attention layers fewer key-value heads than heads. ``gpt`` builds a GPTModel
# instead of a HybridModel.
MODEL_SPECS = {
    "attn": dict(unit="*-", gqa=False, moe=False, mtp=0, gpt=False),
    "attn_gqa": dict(unit="*-", gqa=True, moe=False, mtp=0, gpt=False),
    "attn_mtp1": dict(unit="*-", gqa=False, moe=False, mtp=1, gpt=False),
    "gpt_attn": dict(unit="*-", gqa=False, moe=False, mtp=0, gpt=True),
    "gpt_mtp1": dict(unit="*-", gqa=True, moe=False, mtp=1, gpt=True),
    "gpt_mtp2": dict(unit="*-", gqa=True, moe=False, mtp=2, gpt=True),
    "mamba": dict(unit="M-", gqa=False, moe=False, mtp=0, gpt=False),
    "hybrid": dict(unit="M-*-", gqa=True, moe=False, mtp=0, gpt=False),
    "hybrid_mtp2": dict(unit="M-*-", gqa=True, moe=False, mtp=2, gpt=False),
}

SIZES = {
    "tiny": dict(
        hidden=128,
        layers=4,
        heads=8,
        vocab=512,
        mamba_head_dim=32,
        mamba_state_dim=32,
        mamba_groups=4,
        max_sequence_length=4096,
    )
}

# With the default init std (0.02) attention is nearly uniform, and a wrong position or a lost
# prefix barely moves the logits.
INIT_STD = 0.1

TE_ATTENTION_MODULE = (
    "transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention"
)


@dataclass
class ModelHandle:
    """A built model and the facts the run helpers need about it."""

    model: torch.nn.Module
    has_mamba: bool
    has_moe: bool
    mtp_depth: int
    vocab_size: int

    @property
    def halo(self) -> int:
        """Prompt tokens a dependent sequence must repeat: MTP depth + 1."""
        return self.mtp_depth + 1


def clear_attention_env() -> None:
    """Remove the process-wide NVTE attention switches and TE's cached backend choice.

    ``set_attention_backend`` asserts that the switches are unset or already equal to what the
    model's ``attention_backend`` needs, and the unit-test conftest sets two of them before
    every test. TE reuses its last backend choice while the attention parameters repeat, even
    when the switches have changed since.
    """
    clear_nvte_env_vars()
    try:
        importlib.import_module(TE_ATTENTION_MODULE)._attention_backends["attention_params"] = None
    except Exception:
        pass


def build_model(
    name: str,
    size: str = "tiny",
    *,
    dtype: torch.dtype = torch.float32,
    edit_specs=None,
    **overrides,
) -> ModelHandle:
    """Build one model of MODEL_SPECS on the current TP/CP groups: seeded, dropout 0, training
    mode. ``dtype`` is the parameter dtype and ``overrides`` are TransformerConfig fields.
    ``edit_specs(layer_spec, mtp_layer_spec)`` changes the two layer specs of a GPTModel."""
    spec = MODEL_SPECS[name]
    if edit_specs is not None and not spec["gpt"]:
        raise ValueError("edit_specs applies to GPTModel specs only")
    dims = SIZES[size]
    unit = spec["unit"]
    if dims["layers"] % len(unit):
        raise ValueError(f"{dims['layers']} layers do not hold a whole number of '{unit}' units")
    main_pattern = unit * (dims["layers"] // len(unit))
    hidden, heads = dims["hidden"], dims["heads"]
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    cp_size = parallel_state.get_context_parallel_world_size()
    config = dict(
        num_layers=len(main_pattern),
        hidden_size=hidden,
        num_attention_heads=heads,
        num_query_groups=heads // 4 if spec["gqa"] else heads,
        kv_channels=hidden // heads,
        ffn_hidden_size=4 * hidden,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        normalization="RMSNorm",
        add_bias_linear=False,
        # Fused RoPE is what a launch from the command line runs.
        apply_rope_fusion=True,
        mamba_state_dim=dims["mamba_state_dim"],
        mamba_head_dim=dims["mamba_head_dim"],
        mamba_num_groups=dims["mamba_groups"],
        mamba_num_heads=2 * hidden // dims["mamba_head_dim"],
        params_dtype=dtype,
        bf16=dtype == torch.bfloat16,
        attention_backend=AttnBackend.auto,
        use_cpu_initialization=True,
        tensor_model_parallel_size=tp_size,
        context_parallel_size=cp_size,
        # Collectives only: point-to-point attention next to the collectives of these tests on
        # the same group can keep NCCL from finalizing the group. Before 2.18 Transformer
        # Engine has no all-gather attention for thd packs.
        cp_comm_type="all_gather" if cp_size > 1 and is_te_min_version("2.18.0") else None,
        sequence_parallel=tp_size > 1,
        init_method_std=INIT_STD,
    )
    if spec["moe"]:
        config.update(
            num_moe_experts=8,
            moe_router_topk=2,
            moe_ffn_hidden_size=2 * hidden,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=False,
            moe_router_dtype="fp32",
            moe_router_load_balancing_type="aux_loss",
            moe_aux_loss_coeff=1e-2,
            moe_z_loss_coeff=1e-3,
        )
    if spec["gpt"]:
        # A GPT layer is one attention and one MLP, so it stands for one "*-" unit.
        config["num_layers"] = len(main_pattern) // 2
        if spec["mtp"]:
            config["mtp_num_layers"] = spec["mtp"]
    config.update(overrides)

    clear_attention_env()
    torch.manual_seed(0)
    transformer_config = TransformerConfig(**config)
    if spec["gpt"]:
        layer_spec = get_gpt_layer_with_transformer_engine_spec()
        mtp_layer_spec = get_gpt_layer_with_transformer_engine_spec()
        if edit_specs is not None:
            edit_specs(layer_spec, mtp_layer_spec)
        model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=layer_spec,
            vocab_size=dims["vocab"],
            max_sequence_length=dims["max_sequence_length"],
            position_embedding_type="rope",
            share_embeddings_and_output_weights=False,
            mtp_block_spec=(
                get_gpt_mtp_block_spec(
                    transformer_config, mtp_layer_spec, use_transformer_engine=True
                )
                if spec["mtp"]
                else None
            ),
        )
    else:
        model = HybridModel(
            config=transformer_config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=dims["vocab"],
            max_sequence_length=dims["max_sequence_length"],
            hybrid_layer_pattern=main_pattern + "/*-" * spec["mtp"],
            position_embedding_type="rope",
            share_embeddings_and_output_weights=False,
        )
    return ModelHandle(
        model=model.to(device()).train(),
        has_mamba="M" in unit,
        has_moe=spec["moe"],
        mtp_depth=spec["mtp"],
        vocab_size=dims["vocab"],
    )


@contextmanager
def model_parallel(tp: int = 1, cp: int = 1, seed: int = 123):
    """Megatron parallel state for one test, as the distributed unit tests set it up."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=tp, context_parallel_size=cp)
    try:
        model_parallel_cuda_manual_seed(seed)
        yield
    finally:
        Utils.destroy_model_parallel()


@contextmanager
def unit_loss_scales():
    """Give the MTP loss and the MoE router losses weight 1 in the backward of the main loss.

    Both scales are class attributes that other tests of the same process may have changed.
    """
    previous = (
        MTPLossAutoScaler.main_loss_backward_scale,
        MoEAuxLossAutoScaler.main_loss_backward_scale,
    )
    one = torch.tensor(1.0, device=device())
    MTPLossAutoScaler.main_loss_backward_scale = one
    MoEAuxLossAutoScaler.main_loss_backward_scale = one
    try:
        yield
    finally:
        (
            MTPLossAutoScaler.main_loss_backward_scale,
            MoEAuxLossAutoScaler.main_loss_backward_scale,
        ) = previous


# ----------------------------------------------------------------------------- batches

# Names of the logical-row kinds, by the role the row has in the shared pack.
ROW_KINDS = (
    "holder_prompt",  # prompt row of the sequence that is stored whole
    "holder_completion",  # completion row of that sequence
    "dependent_shared_prompt",  # prompt row of a dependent: read from the holder's row
    "dependent_halo",  # last halo prompt rows of a dependent: stored again
    "dependent_completion",  # completion row of a dependent
)


class Problem:
    """Token ids of a set of prompts with their completions, and the logical row order."""

    def __init__(self, prompts, vocab_size: int, seed: int):
        generator = torch.Generator().manual_seed(seed)
        self.prompts = [
            (int(length), tuple(int(c) for c in completions)) for length, completions in prompts
        ]
        if any(length < 1 or not completions for length, completions in self.prompts):
            raise ValueError("every prompt needs one or more tokens and one or more completions")
        if any(c < 1 for _, completions in self.prompts for c in completions):
            raise ValueError("every completion needs one or more tokens")
        # Token 0 is the padding token, so no real token uses it.
        self.prompt_ids = [
            torch.randint(1, vocab_size, (length,), generator=generator)
            for length, _ in self.prompts
        ]
        self.completion_ids = [
            [torch.randint(1, vocab_size, (c,), generator=generator) for c in completions]
            for _, completions in self.prompts
        ]
        self.sequences = [
            (r, g)
            for r, (_, completions) in enumerate(self.prompts)
            for g in range(len(completions))
        ]
        self.num_logical = sum(self.sequence_length(r, g) for r, g in self.sequences)
        self.num_targets = sum(c for _, completions in self.prompts for c in completions)

    def sequence_length(self, r: int, g: int) -> int:
        """Tokens of sequence ``(r, g)``, prompt included."""
        return self.prompts[r][0] + self.prompts[r][1][g]

    def sequence_ids(self, r: int, g: int) -> torch.Tensor:
        """Token ids of sequence ``(r, g)``: its prompt followed by its completion."""
        return torch.cat([self.prompt_ids[r], self.completion_ids[r][g]])

    def logical_ids(self) -> torch.Tensor:
        """Token id of every logical row."""
        return torch.cat([self.sequence_ids(r, g) for r, g in self.sequences])

    def logical_positions(self) -> torch.Tensor:
        """Position of every logical row inside its sequence."""
        return torch.cat([torch.arange(self.sequence_length(r, g)) for r, g in self.sequences])

    def row_kinds(self, halo: int) -> torch.Tensor:
        """Index into ROW_KINDS of every logical row, for a shared pack with this halo."""
        kinds = []
        for r, g in self.sequences:
            prompt, completion = self.prompts[r][0], self.prompts[r][1][g]
            if g == 0:
                kinds += [0] * prompt + [1] * completion
            else:
                kinds += [2] * (prompt - halo) + [3] * halo + [4] * completion
        return torch.tensor(kinds, dtype=torch.long)


@dataclass
class Pack:
    """One packed token buffer with the metadata of its PackedSeqParams.

    Every tensor is on the CPU and has one entry per buffer row. A slot is the buffer range
    reserved for a segment: its real tokens followed by padding (token 0).
    """

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    loss_mask: torch.Tensor  # 1 on every stored token, 0 on a pad row
    labels: torch.Tensor  # next-token target of a row, -1 where the row predicts no completion
    real_lengths: list
    slot_lengths: list
    max_seqlen: int
    logical_rows: torch.Tensor  # buffer row that stands for each logical row
    num_targets: int
    seq_prefix: list | None = None  # per segment: index of its holder, -1 if stored whole
    seq_prefix_len: list | None = None  # per segment: leading holder tokens it reuses
    halo: int | None = None

    @property
    def total_tokens(self) -> int:
        """Buffer rows, padding included."""
        return int(self.input_ids.numel())

    @property
    def padded(self) -> bool:
        """Whether a slot is longer than its segment."""
        return self.real_lengths != self.slot_lengths

    def packed_seq_params(self, on: torch.device, cp_size: int = 1) -> PackedSeqParams:
        """A new PackedSeqParams for this pack.

        ``cu_seqlens_q`` holds cumulative real lengths and ``cu_seqlens_q_padded`` cumulative
        slot lengths. The padded tensors are set when a slot has padding, and always under
        context parallelism. ``total_tokens`` counts the rows of all context-parallel ranks.
        """

        def cumulative(lengths):
            values = [0]
            for length in lengths:
                values.append(values[-1] + length)
            return torch.tensor(values, dtype=torch.int32, device=on)

        real = cumulative(self.real_lengths)
        padded = cumulative(self.slot_lengths) if (self.padded or cp_size > 1) else None
        kwargs = dict(
            qkv_format="thd",
            cu_seqlens_q=real,
            cu_seqlens_kv=real,
            cu_seqlens_q_padded=padded,
            cu_seqlens_kv_padded=padded,
            max_seqlen_q=self.max_seqlen,
            max_seqlen_kv=self.max_seqlen,
            total_tokens=self.total_tokens,
            pad_between_seqs=self.padded,
        )
        if self.seq_prefix is not None:
            kwargs.update(
                seq_prefix=torch.tensor(self.seq_prefix, dtype=torch.int32, device=on),
                seq_prefix_len=torch.tensor(self.seq_prefix_len, dtype=torch.int32, device=on),
                seq_prefix_halo=self.halo,
            )
        return PackedSeqParams(**kwargs)


def _assemble(problem: Problem, segments: list, pad_multiple: int, **extra) -> tuple:
    """Lay segments out in slots and derive the per-row tensors.

    Each segment is a dict: ``key`` (r, g), ``ids`` stored tokens, ``first_position`` position
    of the first stored token, ``stored_prompt`` number of stored tokens that are prompt tokens.
    Returns the pack (without its logical row map) and the first buffer row of every segment.
    """
    slot_lengths = [-(-int(seg["ids"].numel()) // pad_multiple) * pad_multiple for seg in segments]
    starts, total = {}, 0
    for seg, slot in zip(segments, slot_lengths):
        starts[seg["key"]] = total
        total += slot
    input_ids = torch.zeros(total, dtype=torch.long)
    position_ids = torch.zeros(total, dtype=torch.long)
    loss_mask = torch.zeros(total, dtype=torch.float32)
    labels = torch.full((total,), -1, dtype=torch.long)
    for seg in segments:
        start, ids, prompt = starts[seg["key"]], seg["ids"], seg["stored_prompt"]
        length = int(ids.numel())
        input_ids[start : start + length] = ids
        position_ids[start : start + length] = seg["first_position"] + torch.arange(length)
        loss_mask[start : start + length] = 1
        # The last stored prompt row predicts the first completion token, and every completion
        # row but the last predicts the next one.
        labels[start + prompt - 1 : start + length - 1] = ids[prompt:]
    pack = Pack(
        input_ids=input_ids,
        position_ids=position_ids,
        loss_mask=loss_mask,
        labels=labels,
        real_lengths=[int(seg["ids"].numel()) for seg in segments],
        slot_lengths=slot_lengths,
        logical_rows=torch.empty(0, dtype=torch.long),
        num_targets=problem.num_targets,
        max_seqlen=0,
        **extra,
    )
    return pack, starts


def _check_pack(problem: Problem, pack: Pack) -> None:
    """Fail on a builder error: every logical row must map to a row with its token and position."""
    rows = pack.logical_rows
    if rows.numel() != problem.num_logical:
        raise AssertionError("the pack does not map every logical row")
    if not torch.equal(pack.input_ids[rows], problem.logical_ids()):
        raise AssertionError("a logical row maps to a buffer row with another token")
    if not torch.equal(pack.position_ids[rows], problem.logical_positions()):
        raise AssertionError("a logical row maps to a buffer row with another position")
    if int((pack.labels >= 0).sum()) != problem.num_targets:
        raise AssertionError("the pack does not hold one target per completion token")
    if int(pack.loss_mask.sum()) != sum(pack.real_lengths):
        raise AssertionError("the loss mask does not mark every stored token once")


def build_flat_pack(problem: Problem, pad_multiple: int = 1) -> Pack:
    """Every sequence stored whole, in logical order."""
    segments = [
        dict(
            key=(r, g),
            ids=problem.sequence_ids(r, g),
            first_position=0,
            stored_prompt=problem.prompts[r][0],
        )
        for r, g in problem.sequences
    ]
    pack, starts = _assemble(problem, segments, pad_multiple)
    pack.logical_rows = torch.cat(
        [starts[(r, g)] + torch.arange(problem.sequence_length(r, g)) for r, g in problem.sequences]
    )
    pack.max_seqlen = max(pack.slot_lengths)
    _check_pack(problem, pack)
    return pack


def build_shared_pack(
    problem: Problem, halo: int, pad_multiple: int = 1, order: list | None = None
) -> Pack:
    """The shared pack that ``get_shared_prefix_plan`` reads.

    Completion 0 of a prompt is the holder: stored whole, ``seq_prefix`` -1, ``seq_prefix_len``
    0. Every other completion ``g`` of that prompt stores the last ``halo`` prompt tokens and
    its completion, with ``seq_prefix`` the segment index of the holder and ``seq_prefix_len``
    the prompt length minus ``halo``. Its position ids start at that length.

    ``order`` lists the segments ``(r, g)`` in buffer order (default: logical order). The plan
    accepts a holder at any index, so an order may separate a dependent from its holder.

    ``max_seqlen`` is the largest ``seq_prefix_len`` plus slot length, so the rotary table
    covers the last position of every slot.
    """
    order = list(problem.sequences) if order is None else [tuple(key) for key in order]
    if sorted(order) != sorted(problem.sequences):
        raise ValueError("order must list every sequence once")
    segments = []
    for r, g in order:
        # A dependent stores the last halo prompt tokens and its completion.
        prompt = problem.prompts[r][0]
        skipped = 0 if g == 0 else prompt - halo
        if g and skipped < 1:
            raise ValueError(f"prompt {r} has {prompt} tokens: a dependent needs {halo + 1}")
        segments.append(
            dict(
                key=(r, g),
                ids=problem.sequence_ids(r, g)[skipped:],
                first_position=skipped,
                stored_prompt=prompt - skipped,
            )
        )
    index_of = {key: index for index, key in enumerate(order)}
    seq_prefix = [-1 if g == 0 else index_of[(r, 0)] for r, g in order]
    seq_prefix_len = [0 if g == 0 else problem.prompts[r][0] - halo for r, g in order]
    pack, starts = _assemble(
        problem,
        segments,
        pad_multiple,
        seq_prefix=seq_prefix,
        seq_prefix_len=seq_prefix_len,
        halo=halo,
    )
    rows = []
    for r, g in problem.sequences:
        # Row t of a dependent is row t of the holder for t < prompt - halo, and row
        # t - (prompt - halo) of its own segment after that.
        reused = 0 if g == 0 else problem.prompts[r][0] - halo
        rows.append(starts[(r, 0)] + torch.arange(reused))
        rows.append(starts[(r, g)] + torch.arange(problem.sequence_length(r, g) - reused))
    pack.logical_rows = torch.cat(rows)
    pack.max_seqlen = max(reused + slot for reused, slot in zip(seq_prefix_len, pack.slot_lengths))
    _check_pack(problem, pack)
    return pack


def without_prefix_fields(pack: Pack) -> Pack:
    """The same buffer as an ordinary pack: every segment independent, positions from 0.

    A dependent then lacks its prompt. Running it shows how far the outputs move when the
    shared-prefix fields are ignored, which is the scale a parity error is read against.
    """
    return replace(pack, seq_prefix=None, seq_prefix_len=None, halo=None)


# Batches of the parity tests. ``prompts`` holds (prompt length, completion lengths) per prompt.
# ``flat_pad_multiple`` and ``shared_pad_multiple`` are the slot multiples of the two packs
# (default 1: no padding). ``shared_order`` is the segment order of the shared pack.
#
# The lengths are chosen so that: packs are longer than the Mamba scan chunk (128), so sequences
# cross chunk boundaries; some completions are shorter than the causal convolution width (4);
# and prompts are longer than the largest halo plus the convolution width.
BATCHES = {
    "one_prompt_equal": dict(prompts=[(160, (48, 48, 48, 48))]),
    "one_prompt_unequal": dict(prompts=[(150, (40, 90, 1, 75))]),
    "two_prompts": dict(prompts=[(150, (40, 77, 21)), (97, (64, 1, 30))]),
    # Both holders first: every dependent is separated from its holder.
    "two_prompts_interleaved": dict(
        prompts=[(150, (40, 77, 21)), (97, (64, 1, 30))],
        shared_order=[(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)],
    ),
    # Padded slots in the shared pack only. The flat pack stays unpadded: at fp32 Transformer
    # Engine runs its unfused backend, which cuts a thd buffer by cu_seqlens_q alone and so
    # cannot run a pack with padding between sequences.
    "padded_slots": dict(prompts=[(150, (41, 78, 23)), (97, (62, 5))], shared_pad_multiple=4),
    # Context parallel size 2: every slot of both packs is a multiple of 2 * cp_size = 4.
    "cp_padded": dict(
        prompts=[(150, (41, 78, 23)), (97, (62, 5))], flat_pad_multiple=4, shared_pad_multiple=4
    ),
    # Tensor parallel size 2 with sequence parallelism: both packs have an even number of
    # tokens without padding (three sequences per prompt, even prompt plus completion total).
    "tp_even": dict(prompts=[(150, (40, 78, 22)), (96, (64, 31, 29))]),
}


def build_batch(name: str, vocab_size: int, halo: int, seed: int = 1) -> tuple:
    """The problem of a named batch with its flat pack and its shared pack."""
    spec = BATCHES[name]
    problem = Problem(spec["prompts"], vocab_size, seed)
    flat = build_flat_pack(problem, spec.get("flat_pad_multiple", 1))
    shared = build_shared_pack(
        problem, halo, spec.get("shared_pad_multiple", 1), spec.get("shared_order")
    )
    return problem, flat, shared


def cp_partition_rows(slot_lengths: list, cp_size: int, cp_rank: int) -> torch.Tensor:
    """Buffer rows that one context-parallel rank holds, in the order it holds them.

    Transformer Engine's thd partition cuts every slot in ``2 * cp_size`` equal chunks; rank
    ``r`` holds chunk ``r`` and then chunk ``2 * cp_size - 1 - r`` of every slot.
    """
    rows, start = [], 0
    for slot in slot_lengths:
        if slot % (2 * cp_size):
            raise ValueError(f"slot length {slot} is not a multiple of 2 * cp_size = {2 * cp_size}")
        chunk = slot // (2 * cp_size)
        back = 2 * cp_size - 1 - cp_rank
        rows.extend(range(start + cp_rank * chunk, start + (cp_rank + 1) * chunk))
        rows.extend(range(start + back * chunk, start + (back + 1) * chunk))
        start += slot
    return torch.tensor(rows, dtype=torch.long)


# ----------------------------------------------------------------------------- running a model


@dataclass
class RunResult:
    """What one forward (and backward) of a model produced."""

    logits: torch.Tensor  # [logical rows, vocab], float64, in logical row order
    loss: float
    grads: dict | None  # parameter name -> float64 gradient, reduced over CP and TP
    mtp_loss: list | None  # the model's MTP loss per depth
    moe_metrics: dict  # router metric name -> per-layer values
    expert_counts: list  # per router: expert-bias token counts


def parallel_info() -> SimpleNamespace:
    """Groups, ranks and sizes of the current TP and CP topology."""
    return SimpleNamespace(
        tp_group=parallel_state.get_tensor_model_parallel_group(),
        tp_rank=parallel_state.get_tensor_model_parallel_rank(),
        tp_size=parallel_state.get_tensor_model_parallel_world_size(),
        cp_group=parallel_state.get_context_parallel_group(),
        cp_rank=parallel_state.get_context_parallel_rank(),
        cp_size=parallel_state.get_context_parallel_world_size(),
    )


def _topk_routers(handle: ModelHandle) -> list:
    """The TopKRouter modules of a MoE model, in module order."""
    if not handle.has_moe:
        return []
    return [module for module in handle.model.modules() if isinstance(module, TopKRouter)]


def reset_run_state(handle: ModelHandle) -> None:
    """Clear gradients and the counters a forward accumulates into."""
    handle.model.zero_grad(set_to_none=True)
    routers = _topk_routers(handle)
    for router in routers:
        if getattr(router, "local_tokens_per_expert", None) is not None:
            router.local_tokens_per_expert.zero_()
    if routers:
        get_moe_metrics_tracker().clear()
    if handle.mtp_depth:
        MTPLossLoggingHelper.tracker.clear()


def _reduce(tensor: torch.Tensor, par: SimpleNamespace, over_tp: bool = True) -> torch.Tensor:
    """Sum a per-rank quantity over the CP group and, when asked, over the TP group."""
    if over_tp and par.tp_size > 1:
        torch.distributed.all_reduce(tensor, group=par.tp_group)
    if par.cp_size > 1:
        torch.distributed.all_reduce(tensor, group=par.cp_group)
    return tensor


def collect_grads(handle: ModelHandle, par: SimpleNamespace) -> dict:
    """Parameter gradients in float64, comparable between two packs.

    Every CP rank, and every TP rank for a parameter that tensor parallelism does not shard,
    holds the gradient of the rows it owns. Two packs give a rank different rows, so these
    gradients are summed over the group. A TP-sharded parameter keeps its local shard.
    """
    grads = {}
    for name, param in handle.model.named_parameters():
        if param.grad is None:
            grad = torch.zeros_like(param, dtype=torch.float64)
        else:
            grad = param.grad.detach().double().clone()
        sharded = bool(getattr(param, "tensor_model_parallel", False))
        grads[name] = _reduce(grad, par, over_tp=not sharded)
    return grads


def collect_side_outputs(handle: ModelHandle, par: SimpleNamespace) -> tuple:
    """MTP loss per depth, router metrics and expert-bias counts of the last forward."""
    mtp_loss = None
    if handle.mtp_depth:
        values = MTPLossLoggingHelper.tracker.get("loss_values")
        if values is not None:
            # A CP rank logs the loss sum of its own rows over the token count of the group,
            # times the CP size. Two packs give a rank different rows, so the mean over the
            # group is what compares. TP ranks log the same value.
            values = _reduce(values.detach().double().clone(), par, over_tp=False) / par.cp_size
            mtp_loss = values.cpu().tolist()
    moe_metrics, expert_counts = {}, []
    routers = _topk_routers(handle)
    if routers:
        for name, entry in get_moe_metrics_tracker().metrics.items():
            values = _reduce(entry.values.detach().double().clone(), par)
            moe_metrics[name] = values.cpu().tolist()
        for router in routers:
            counts = getattr(router, "local_tokens_per_expert", None)
            if counts is not None:
                counts = _reduce(counts.detach().double().clone(), par)
                expert_counts.append(counts.cpu().tolist())
    return mtp_loss, moe_metrics, expert_counts


def run_pack(
    handle: ModelHandle,
    pack: Pack,
    *,
    backward: bool = True,
    autocast_dtype: torch.dtype | None = None,
) -> RunResult:
    """One forward of a pack, the cross entropy over its completion targets, and the backward.

    The loss is the sum over the rows that have a target, divided by the number of targets of
    the whole problem. With context parallelism this rank runs its own rows; logits, loss and
    gradients are then combined over the CP group. With tensor parallelism the model gathers
    the vocabulary (``runtime_gather_output``), so every rank computes the same loss.
    """
    par = parallel_info()
    on = device()
    reset_run_state(handle)
    local = None
    if par.cp_size > 1:
        local = cp_partition_rows(pack.slot_lengths, par.cp_size, par.cp_rank)

    def shard(tensor: torch.Tensor) -> torch.Tensor:
        return (tensor if local is None else tensor.index_select(0, local)).to(on)

    labels = shard(pack.labels)
    kwargs = dict(
        input_ids=shard(pack.input_ids)[None],
        position_ids=shard(pack.position_ids)[None],
        attention_mask=None,
        packed_seq_params=pack.packed_seq_params(on, par.cp_size),
    )
    if handle.mtp_depth and par.cp_size > 1:
        # Under context parallelism the MTP loss rolls inside the slots, so without a mask it
        # counts their pad rows, which the two packs do not share. On one rank the model gets
        # no mask: the MTP loss counts every stored row, a head row once per segment that
        # reads it.
        kwargs["loss_mask"] = shard(pack.loss_mask)[None]
    if par.tp_size > 1:
        kwargs["runtime_gather_output"] = True

    autocast = (
        nullcontext()
        if autocast_dtype is None
        else torch.autocast(device_type=on.type, dtype=autocast_dtype)
    )
    with nullcontext() if backward else torch.no_grad():
        with autocast:
            logits = handle.model(**kwargs)[0]
        target_rows = (labels >= 0).nonzero().flatten()
        loss = (
            F.cross_entropy(
                logits.index_select(0, target_rows).double(),
                labels.index_select(0, target_rows),
                reduction="sum",
            )
            / pack.num_targets
        )
    if backward:
        loss.backward()

    values = logits.detach().double()
    if local is not None:
        # Put every rank's rows back at their buffer rows.
        local_on = local.to(on)
        parts = [torch.empty_like(values) for _ in range(par.cp_size)]
        torch.distributed.all_gather(parts, values.contiguous(), group=par.cp_group)
        owners = [torch.empty_like(local_on) for _ in range(par.cp_size)]
        torch.distributed.all_gather(owners, local_on, group=par.cp_group)
        values = torch.empty(pack.total_tokens, values.shape[-1], dtype=values.dtype, device=on)
        for part, owner in zip(parts, owners):
            values[owner] = part
    total_loss = _reduce(loss.detach().double().reshape(1).clone(), par, over_tp=False)
    mtp_loss, moe_metrics, expert_counts = collect_side_outputs(handle, par)
    return RunResult(
        logits=values.index_select(0, pack.logical_rows.to(on)),
        loss=float(total_loss.item()),
        grads=collect_grads(handle, par) if backward else None,
        mtp_loss=mtp_loss,
        moe_metrics=moe_metrics,
        expert_counts=expert_counts,
    )


# ----------------------------------------------------------------------------- comparing runs


def _relative(numerator: float, denominator: float) -> float:
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else float("inf")
    return numerator / denominator


def non_finite_values(run: RunResult) -> list:
    """Names of the values of a run that hold a NaN or an infinity."""
    bad = [] if bool(torch.isfinite(run.logits).all()) else ["logits"]
    if not math.isfinite(run.loss):
        bad.append("loss")
    for name, grad in (run.grads or {}).items():
        if not bool(torch.isfinite(grad).all()):
            bad.append(f"gradient of {name}")
    for name, values in {"mtp_loss": run.mtp_loss or [], **run.moe_metrics}.items():
        bad += [
            f"{name}[{index}]" for index, value in enumerate(values) if not math.isfinite(value)
        ]
    return bad


def compare_runs(
    candidate: RunResult, reference: RunResult, kinds: torch.Tensor | None = None
) -> dict:
    """Differences of two runs of the same model on the same problem.

    logits_max_rel  largest absolute logit difference over the largest absolute reference
                    logit, over all logical rows
    logits_by_kind  largest absolute logit difference per row kind (ROW_KINDS), with ``kinds``
    loss_rel_diff   relative difference of the loss
    grad_max_rel    largest relative error of a parameter gradient (norm of the difference
                    over the norm of the reference gradient), over the parameters whose
                    reference gradient norm is at least 1e-4 of the largest one
    grad_worst      the five parameters with the largest relative error
    mtp_loss_*      the MTP loss per depth of both runs, and the largest relative difference
    moe_metrics     per router metric: the per-layer values of both runs and max_rel_diff
    expert_count_*  largest difference of an expert-bias token count, and the candidate's
                    totals per router
    """
    # A NaN compares false: it would drop out of every maximum below and the runs would agree.
    for label, run in (("candidate", candidate), ("reference", reference)):
        bad = non_finite_values(run)
        assert not bad, f"the {label} run has non-finite values: {bad[:8]}"
    out = {}
    row_max = (candidate.logits - reference.logits).abs().amax(dim=1)
    out["logits_max_rel"] = _relative(float(row_max.max()), float(reference.logits.abs().max()))
    if kinds is not None:
        kinds = kinds.to(row_max.device)
        out["logits_by_kind"] = {
            name: float(row_max[kinds == code].max())
            for code, name in enumerate(ROW_KINDS)
            if bool((kinds == code).any())
        }
    out["loss_rel_diff"] = _relative(abs(candidate.loss - reference.loss), abs(reference.loss))

    if candidate.grads is not None and reference.grads is not None:
        rows = [
            (name, float((candidate.grads[name] - ref).norm()), float(ref.norm()))
            for name, ref in reference.grads.items()
        ]
        largest = max(row[2] for row in rows)
        significant = [row for row in rows if row[2] >= 1e-4 * largest and row[2] > 0.0]
        out["grad_max_rel"] = max((row[1] / row[2] for row in significant), default=0.0)
        out["grad_worst"] = [
            {"name": row[0], "rel": row[1] / row[2], "reference_norm": row[2]}
            for row in sorted(significant, key=lambda row: row[1] / row[2], reverse=True)[:5]
        ]

    if candidate.mtp_loss is not None and reference.mtp_loss is not None:
        out["mtp_loss_candidate"] = candidate.mtp_loss
        out["mtp_loss_reference"] = reference.mtp_loss
        out["mtp_loss_max_rel_diff"] = max(
            _relative(abs(a - b), abs(b)) for a, b in zip(candidate.mtp_loss, reference.mtp_loss)
        )
    if reference.moe_metrics:
        metrics = {}
        for name, ref in reference.moe_metrics.items():
            cand = candidate.moe_metrics.get(name)
            metrics[name] = {"reference": ref, "candidate": cand}
            if cand is not None:
                metrics[name]["max_rel_diff"] = max(
                    _relative(abs(a - b), abs(b)) for a, b in zip(cand, ref)
                )
        out["moe_metrics"] = metrics
    if reference.expert_counts and len(candidate.expert_counts) == len(reference.expert_counts):
        out["expert_count_max_abs_diff"] = max(
            abs(a - b)
            for cand, ref in zip(candidate.expert_counts, reference.expert_counts)
            for a, b in zip(cand, ref)
        )
        out["expert_count_totals_candidate"] = [sum(c) for c in candidate.expert_counts]
    return out


def assert_parity(
    case: str, model_name: str, batch_name: str, mode: str, tp: int = 1, cp: int = 1, **overrides
) -> None:
    """Run the flat pack and the shared pack of a batch on the same weights and assert that the
    logits, the loss, the model's MTP loss and the gradient of every parameter agree.

    ``mode`` is ``fp32``, ``bf16_params`` (bf16 parameters) or ``autocast`` (fp32 parameters
    under bf16 autocast). ``overrides`` are TransformerConfig fields. A third run, the control,
    reads the shared buffer without the shared-prefix fields, forward only: its logits must
    differ, or the batch would not test the prefix. ``case`` names the case in a failure.
    """
    spec = BATCHES[batch_name]
    with model_parallel(tp, cp), unit_loss_scales():
        dtype = torch.bfloat16 if mode == "bf16_params" else torch.float32
        handle = build_model(model_name, dtype=dtype, **overrides)
        autocast = torch.bfloat16 if mode == "autocast" else None
        problem, flat_pack, shared_pack = build_batch(batch_name, handle.vocab_size, handle.halo)
        flat = run_pack(handle, flat_pack, autocast_dtype=autocast)
        shared = run_pack(handle, shared_pack, autocast_dtype=autocast)
        # On one process the control has no slot padding, for the reason the flat pack has
        # none (see BATCHES["padded_slots"]).
        control_pack = without_prefix_fields(
            build_shared_pack(
                problem,
                handle.halo,
                spec.get("shared_pad_multiple", 1) if cp > 1 else 1,
                spec.get("shared_order"),
            )
        )
        control = run_pack(handle, control_pack, backward=False, autocast_dtype=autocast)
        diff = compare_runs(shared, flat, problem.row_kinds(handle.halo))
        control_diff = compare_runs(control, flat)["logits_max_rel"]

    if mode != "fp32":
        logits_tolerance, grads_tolerance = MIXED_LOGITS_TOLERANCE, MIXED_GRADS_TOLERANCE
    elif handle.has_mamba:
        logits_tolerance, grads_tolerance = LOGITS_TOLERANCE, GRADS_TOLERANCE
    else:
        logits_tolerance, grads_tolerance = NO_MAMBA_LOGITS_TOLERANCE, NO_MAMBA_GRADS_TOLERANCE
    assert diff["logits_max_rel"] < logits_tolerance, (
        f"{case}: logits differ by {diff['logits_max_rel']:.3e} (tolerance {logits_tolerance}); "
        f"by row kind {diff['logits_by_kind']}"
    )
    assert (
        diff["loss_rel_diff"] < logits_tolerance
    ), f"{case}: loss differs by {diff['loss_rel_diff']:.3e} (tolerance {logits_tolerance})"
    if handle.mtp_depth:
        assert (
            len(diff.get("mtp_loss_reference", ())) == handle.mtp_depth
        ), f"{case}: the model logged no MTP loss per depth"
        assert diff["mtp_loss_max_rel_diff"] < logits_tolerance, (
            f"{case}: MTP loss {diff['mtp_loss_candidate']} against "
            f"{diff['mtp_loss_reference']} (tolerance {logits_tolerance})"
        )
    assert diff["grad_max_rel"] < grads_tolerance, (
        f"{case}: gradients differ by {diff['grad_max_rel']:.3e} (tolerance {grads_tolerance}); "
        f"worst parameters {diff['grad_worst']}"
    )
    assert control_diff > CONTROL_MINIMUM, (
        f"{case}: the shared buffer read as a flat pack differs from the flat pack by only "
        f"{control_diff:.3e}: this batch does not test the prefix"
    )
