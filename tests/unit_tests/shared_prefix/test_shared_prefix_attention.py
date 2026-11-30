# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Shared-prefix attention, RoPE and MTP against the flat pack of the same sequences.

A parity case builds a tiny model and runs both packs on the same weights; the logits, the
loss, the MTP loss and the gradient of every parameter must agree (shared_prefix_test_utils).
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.models.common.embeddings.rope_utils import apply_rotary_pos_emb
from megatron.core.transformer.attention import Attention
from tests.unit_tests.shared_prefix.shared_prefix_test_utils import (
    assert_parity,
    build_batch,
    build_model,
    cp_partition_rows,
    model_parallel,
    requires_gathered_call,
    run_pack,
)
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.launch_on_gb200


@pytest.mark.parametrize("cp_size", [1, 2])
def test_rope_start_positions(cp_size):
    """A dependent segment is rotated by the positions its rows have in the whole sequence,
    on every context-parallel rank (unfused path, which needs no GPU)."""
    length, start, heads, dim = 16, 8, 2, 8
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))

    def angles(positions):
        return torch.outer(positions.double(), inv_freq).repeat(1, 2)[:, None, :]

    # The pack: a whole sequence, then its rows from `start` on as a dependent segment.
    whole = torch.randn(length, heads, dim, dtype=torch.float64)
    packed = torch.cat([whole, whole[start:]])
    angle = angles(torch.cat([torch.arange(length), torch.arange(start, length)]))
    half_turn = torch.cat((-packed[..., dim // 2 :], packed[..., : dim // 2]), dim=-1)
    expected = packed * angle.cos() + half_turn * angle.sin()

    config = SimpleNamespace(apply_rope_fusion=False, rotary_interleaved=False)
    for cp_rank in range(cp_size):
        rows = cp_partition_rows([length, length - start], cp_size, cp_rank)
        rotated = apply_rotary_pos_emb(
            packed[rows],
            angles(torch.arange(length))[:, None],
            config=config,
            cu_seqlens=torch.tensor([0, length, 2 * length - start]),
            cp_group=SimpleNamespace(size=lambda: cp_size, rank=lambda: cp_rank),
            max_seqlen=length,
            start_positions=torch.tensor([0, start]),
        )
        torch.testing.assert_close(rotated, expected[rows])


@requires_gathered_call
@pytest.mark.parametrize(
    "model_name, batch_name, mode",
    [
        ("attn", "one_prompt_equal", "fp32"),
        ("attn_gqa", "one_prompt_unequal", "fp32"),
        ("attn_gqa", "two_prompts_interleaved", "fp32"),
        ("attn_gqa", "padded_slots", "fp32"),
        ("gpt_attn", "two_prompts", "fp32"),
        ("gpt_mtp1", "two_prompts_interleaved", "fp32"),
        ("gpt_mtp2", "padded_slots", "fp32"),
        ("attn_gqa", "two_prompts", "bf16_params"),
        ("gpt_mtp2", "two_prompts", "bf16_params"),
    ],
)
def test_parity(model_name, batch_name, mode):
    """One rank: attention with and without GQA, GPTModel, and MTP depths 1 and 2."""
    assert_parity(f"{mode}-{model_name}-{batch_name}", model_name, batch_name, mode)


@requires_gathered_call
@pytest.mark.parametrize(
    "overrides, gathered_calls",
    [
        (dict(apply_rope_fusion=False), 2),
        (dict(recompute_granularity="selective", recompute_modules=["core_attn"]), 4),
        (dict(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1), 4),
    ],
    ids=["unfused_rope", "recompute_core_attention", "recompute_layers"],
)
def test_parity_with_config(monkeypatch, overrides, gathered_calls):
    """Unfused RoPE takes the start positions as the fused default does, and recomputation
    runs the gathered call of each of the two attention layers again in the backward."""
    calls = []
    gathered_call = Attention._shared_prefix_core_attention

    def counted(self, *args):
        calls.append(self)
        return gathered_call(self, *args)

    monkeypatch.setattr(Attention, "_shared_prefix_core_attention", counted)
    assert_parity(f"fp32-attn_gqa-{overrides}", "attn_gqa", "two_prompts", "fp32", **overrides)
    assert len(calls) == gathered_calls


@requires_gathered_call
@pytest.mark.parametrize("model_name", ["attn_gqa", "gpt_mtp1"])
def test_parity_context_parallel(model_name):
    """Context parallel size 2, slots padded to a multiple of 4. Transformer Engine has no fp32
    attention backend with context parallelism, so the model runs under bf16 autocast."""
    if Utils.world_size % 2:
        pytest.skip("needs a world size divisible by 2")
    assert_parity(f"cp2-{model_name}", model_name, "cp_padded", "autocast", cp=2)


@requires_gathered_call
@pytest.mark.parametrize("model_name", ["attn_gqa", "gpt_mtp2"])
def test_parity_tensor_parallel_with_sequence_parallel(model_name):
    """Tensor parallel size 2 with sequence parallelism."""
    if Utils.world_size % 2:
        pytest.skip("needs a world size divisible by 2")
    assert_parity(f"tp2-{model_name}", model_name, "tp_even", "fp32", tp=2)


@requires_gathered_call
@pytest.mark.parametrize(
    "model_name, batch_name, overrides, change, error, message",
    [
        ("attn", "two_prompts", {}, dict(halo=0), ValueError, "needs seq_prefix_halo >= 1"),
        (
            "gpt_mtp2",
            "two_prompts",
            {},
            dict(halo=2),
            ValueError,
            "MTP with 2 depths needs seq_prefix_halo >= 3",
        ),
        # The largest stored segment, as a flat pack sets it: too short for a dependent.
        (
            "gpt_attn",
            "two_prompts",
            {},
            dict(max_seqlen=190),
            ValueError,
            "rotary table covers 190 positions",
        ),
        # Long enough for the stored tokens, one short for the pad rows that fused RoPE reads.
        (
            "gpt_attn",
            "padded_slots",
            {},
            dict(max_seqlen=228),
            ValueError,
            "rotary table covers 228 positions",
        ),
        (
            "attn_gqa",
            "two_prompts",
            dict(attention_dropout=0.1),
            {},
            NotImplementedError,
            "attention dropout",
        ),
    ],
    ids=["hybrid_halo", "gpt_mtp_halo", "rotary_table", "rotary_table_pad_rows", "dropout"],
)
def test_model_refuses(model_name, batch_name, overrides, change, error, message):
    """HybridModel and GPTModel refuse a halo below MTP depth + 1, and attention refuses a
    rotary table shorter than the positions it reads and a feature it does not handle.
    ``change`` sets fields of the shared pack."""
    with model_parallel():
        handle = build_model(model_name, **overrides)
        _, _, shared_pack = build_batch(batch_name, handle.vocab_size, handle.halo)
        for name, value in change.items():
            setattr(shared_pack, name, value)
        with pytest.raises(error, match=message):
            run_pack(handle, shared_pack, backward=False)
