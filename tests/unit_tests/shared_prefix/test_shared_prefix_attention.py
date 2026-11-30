# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Shared-prefix attention, RoPE and MTP against the flat pack of the same sequences.

A parity case builds a tiny model and runs both packs on the same weights; the logits, the
loss, the MTP loss and the gradient of every parameter must agree (shared_prefix_test_utils).
"""

import contextlib
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TEDotProductAttention,
    TERowParallelLinear,
)
from megatron.core.models.common.embeddings import rope_utils
from megatron.core.models.common.embeddings.rope_utils import apply_rotary_pos_emb
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.shared_prefix import get_shared_prefix_plan, held_dropout
from megatron.core.transformer.attention import (
    Attention,
    CrossAttention,
    CrossAttentionSubmodules,
    SelfAttention,
)
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.shared_prefix.shared_prefix_test_utils import (
    NO_MAMBA_GRADS_TOLERANCE,
    NO_MAMBA_LOGITS_TOLERANCE,
    Pack,
    assert_parity,
    build_batch,
    build_model,
    compare_runs,
    cp_partition_rows,
    device,
    model_parallel,
    requires_gathered_call,
    run_pack,
    unit_loss_scales,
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


@contextlib.contextmanager
def deterministic_algorithms(enabled: bool):
    """Set torch's deterministic algorithms for one block, then restore the setting.

    Defined here because importing the helper of the determinism kernel tests would pin their
    process-wide settings for every test of this folder.
    """
    before = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(enabled, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before, warn_only=warn_only)


class _KeepsKeysAndValues(torch.nn.Module):
    """Stands in for core attention: keeps the gathered keys and values, returns the queries."""

    def forward(self, query, key, value, attention_mask, **kwargs):
        self.key, self.value = key, value
        return query.flatten(1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA index kernels are the subject")
@pytest.mark.parametrize("deterministic", [False, True], ids=["default", "deterministic"])
def test_key_value_gradient_of_512_readers(deterministic):
    """512 segments read the keys and values of one head. The gradient of a head row is the sum
    of what its readers send. In bf16 it must be that sum rounded once.

    Keys: every reader sends 1, so a head row gets 512, which bf16 holds exactly. Added one by
    one in bf16 the sum stops at 256, because 256 + 1 rounds back to 256. Values: random
    gradients of one sign, against their fp64 sum. One bf16 rounding gives a norm-wise error
    near 1.3e-3, and a bf16 running sum gives near 2.5e-2. Both index kernels of torch run: the
    atomic adds of the default mode, and the sorted kernel of its deterministic algorithms,
    which adds in the dtype of the tensor when a row has more than 32 elements.
    """
    readers, head, reused, own, halo = 512, 8, 6, 2, 1
    on = device()
    lengths = [head] + [own] * (readers - 1)
    cu_seqlens = torch.tensor([0] + lengths, device=on).cumsum(0).int()
    pack = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=reused + own,
        max_seqlen_kv=reused + own,
        seq_prefix=torch.tensor([-1] + [0] * (readers - 1), dtype=torch.int32, device=on),
        seq_prefix_len=torch.tensor([0] + [reused] * (readers - 1), dtype=torch.int32, device=on),
        seq_prefix_halo=halo,
    )
    plan = get_shared_prefix_plan(pack, device=on)
    counts = torch.bincount(plan.kv_index, minlength=plan.num_rows)
    assert counts[:reused].tolist() == [readers] * reused and int(counts[reused:].max()) == 1

    core = _KeepsKeysAndValues()
    layer = SimpleNamespace(pg_collection=SimpleNamespace(cp=None), core_attention=core)
    shape = (plan.num_rows, 2, 64)  # 128 elements per row
    torch.manual_seed(0)
    query = torch.randn(shape, dtype=torch.bfloat16, device=on)
    key = torch.randn(shape, dtype=torch.bfloat16, device=on, requires_grad=True)
    value = torch.randn(shape, dtype=torch.bfloat16, device=on, requires_grad=True)
    with deterministic_algorithms(deterministic):
        Attention._shared_prefix_core_attention(layer, query, key, value, pack)
        sent = ((torch.rand(core.value.shape, device=on) + 0.5) * 3e-5).to(torch.bfloat16)
        torch.autograd.backward([core.key, core.value], [torch.ones_like(core.key), sent])

    expected = counts.to(torch.bfloat16)[:, None, None].expand(shape)
    got = sorted(set(key.grad[:reused].flatten().tolist()))
    assert torch.equal(key.grad, expected), f"the key rows of the head got {got}, not {readers}"
    exact = torch.zeros(shape, dtype=torch.float64, device=on)
    exact.index_add_(0, plan.kv_index, sent.double())
    error = float((value.grad.double() - exact).norm() / exact.norm())
    assert error < 4e-3, f"the value gradient differs from the fp64 sum by {error:.2e}"


@requires_gathered_call
@pytest.mark.parametrize(
    "fused_rope, key_value_fields",
    [
        # Query slots and no key-value slots: the keys would rotate with the stored lengths.
        (True, dict(cu_seqlens_kv_padded=None)),
        (False, dict(cu_seqlens_kv=None, cu_seqlens_kv_padded=None)),
    ],
    ids=["fused_rope-no_key_value_slots", "unfused_rope-no_key_value_boundaries"],
)
def test_keys_rotate_with_the_query_boundaries(monkeypatch, fused_rope, key_value_fields):
    """The gathered call reads each key at the row of its query, so RoPE rotates the keys with
    the boundaries of the queries. A pack with padded slots gives the same logits and gradients
    with other key-value boundaries, through the forward and the backward of the model."""
    with model_parallel(), unit_loss_scales():
        handle = build_model("gpt_attn", apply_rope_fusion=fused_rope)
        _, _, shared_pack = build_batch("padded_slots", handle.vocab_size, handle.halo)
        assert shared_pack.padded
        as_built = run_pack(handle, shared_pack)
        build = Pack.packed_seq_params
        monkeypatch.setattr(
            Pack,
            "packed_seq_params",
            lambda self, on, cp_size=1: replace(build(self, on, cp_size), **key_value_fields),
        )
        changed = run_pack(handle, shared_pack)
        diff = compare_runs(changed, as_built)
    assert diff["logits_max_rel"] < NO_MAMBA_LOGITS_TOLERANCE, diff["logits_max_rel"]
    assert diff["grad_max_rel"] < NO_MAMBA_GRADS_TOLERANCE, diff["grad_worst"]


def _layer_with_recorded_fused_rope(monkeypatch, attention_class, submodules) -> tuple:
    """One bf16 attention layer with fused RoPE, its rotary table, and the rows and the
    boundaries of every call of the fused kernel. A recorder stands in for the kernel: a call
    that is not refused must not address rows out of bounds in the test process."""
    kernel_calls = []

    def record(t, cu_seqlens, *args, **kwargs):
        kernel_calls.append((t.shape[0], cu_seqlens.tolist()))
        return t

    monkeypatch.setattr(rope_utils, "fused_apply_rotary_pos_emb_thd", record)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=2,
        kv_channels=32,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        add_bias_linear=False,
        apply_rope_fusion=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=True,
    )
    layer = attention_class(
        config,
        submodules,
        layer_number=1,
        attn_mask_type=AttnMaskType.causal,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"]),
    ).to(device())
    rotary = RotaryEmbedding(kv_channels=32, rotary_percent=1.0, cp_group=layer.pg_collection.cp)(
        6, packed_seq=True
    )
    return layer, rotary, kernel_calls


def _two_segments(key_value_boundaries: tuple = (0, 4, 8)) -> PackedSeqParams:
    """Two segments of 4 rows. The second continues 2 tokens of the first."""

    def int32(values):
        return torch.tensor(values, dtype=torch.int32, device=device())

    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=int32([0, 4, 8]),
        cu_seqlens_kv=int32(key_value_boundaries),
        max_seqlen_q=6,
        max_seqlen_kv=6,
        seq_prefix=int32([-1, 0]),
        seq_prefix_len=int32([0, 2]),
        seq_prefix_halo=1,
    )


@requires_gathered_call
@pytest.mark.parametrize("rows", [6, 10], ids=["layout_past_the_rows", "rows_past_the_layout"])
def test_attention_checks_the_rows_before_fused_rope(monkeypatch, rows):
    """Fused RoPE takes the rows from the segment boundaries and does not compare them with the
    tensor. With boundaries [0, 4, 8] it can write rows 6 and 7 of a six-row tensor. It would
    leave rows 8 and 9 of a ten-row tensor unwritten, in the output and in the gradient. The
    attention forward refuses both tensors before the kernel runs, so there is no backward. The
    pack sets no total_tokens, so the plan cannot tell."""
    with model_parallel():
        layer, rotary, kernel_calls = _layer_with_recorded_fused_rope(
            monkeypatch,
            SelfAttention,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
        )
        hidden = torch.randn(rows, 1, 64, device=device(), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match=f"spans 8 rows but attention received {rows} tokens"):
            layer(hidden, None, rotary_pos_emb=rotary, packed_seq_params=_two_segments())
    assert kernel_calls == []


@requires_gathered_call
def test_cross_attention_keys_keep_their_boundaries(monkeypatch):
    """The keys of cross attention come from key_value_states and have rows of their own. Cross
    attention is refused after RoPE. Until then the keys rotate with the key-value boundaries of
    the pack: the query boundaries end past the last row of a shorter key tensor."""
    with model_parallel():
        layer, rotary, kernel_calls = _layer_with_recorded_fused_rope(
            monkeypatch,
            CrossAttention,
            CrossAttentionSubmodules(
                linear_q=TEColumnParallelLinear,
                linear_kv=TEColumnParallelLinear,
                core_attention=TEDotProductAttention,
                linear_proj=TERowParallelLinear,
            ),
        )
        hidden = torch.randn(8, 1, 64, device=device(), dtype=torch.bfloat16)
        key_value_states = torch.randn(4, 1, 64, device=device(), dtype=torch.bfloat16)
        with pytest.raises(NotImplementedError, match="cross attention"):
            layer(
                hidden,
                None,
                key_value_states=key_value_states,
                rotary_pos_emb=rotary,
                packed_seq_params=_two_segments(key_value_boundaries=(0, 2, 4)),
            )
    # The query call and the key call, each with its rows and its boundaries.
    assert kernel_calls == [(8, [0, 4, 8]), (4, [0, 2, 4])]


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
def test_parity_fewer_kv_groups_than_tensor_parallel_ranks():
    """Tensor parallel size 2 over one key-value group, context parallel size 2. A rank holds 4
    of the 8 query heads and the one key-value head. The head exchange gives each rank 2 whole
    query heads."""
    if Utils.world_size % 4:
        pytest.skip("needs a world size divisible by 4")
    assert_parity(
        "tp2cp2-one-kv-group", "attn", "cp_padded", "autocast", tp=2, cp=2, num_query_groups=1
    )


@requires_gathered_call
def test_refuses_split_heads_under_context_parallel():
    """Tensor parallel size 2 over one key-value group leaves a rank 1 of the 2 query heads,
    and context parallel size 2 cannot give each rank a whole head. Attention refuses the pack
    on the head count of the query tensor, before the head exchange."""
    if Utils.world_size % 4:
        pytest.skip("needs a world size divisible by 4")
    with model_parallel(tp=2, cp=2):
        handle = build_model("attn", num_attention_heads=2, num_query_groups=1, kv_channels=64)
        _, _, shared_pack = build_batch("cp_padded", handle.vocab_size, handle.halo)
        with pytest.raises(
            NotImplementedError, match="context-parallel size 2 with 1 heads over 1 key-value heads"
        ):
            run_pack(handle, shared_pack, backward=False, autocast_dtype=torch.bfloat16)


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


def _core_attention_dropout(layer_spec, mtp_layer_spec):
    attention = layer_spec.submodules.self_attention.submodules
    attention.core_attention = ModuleSpec(
        module=attention.core_attention, params=dict(attention_dropout=0.1)
    )


def _mtp_layer_dropout(layer_spec, mtp_layer_spec):
    mtp_layer_spec.params = dict(hidden_dropout=0.1)


@requires_gathered_call
@pytest.mark.parametrize(
    "edit_specs, holder, name, message",
    [
        (
            _core_attention_dropout,
            "decoder.layers.0.self_attention.core_attention",
            "attention_dropout",
            "attention dropout of the core attention module",
        ),
        (_mtp_layer_dropout, "mtp.layers.0.mtp_model_layer", "hidden_dropout", "hidden dropout"),
    ],
    ids=["core_attention", "mtp_layer"],
)
def test_model_refuses_dropout_of_a_spec(edit_specs, holder, name, message):
    """A layer spec can pass a dropout to its module while the config says zero: to the core
    attention of the decoder, and to the MTP layers, which are outside the decoder stack."""
    with model_parallel():
        handle = build_model("gpt_mtp2", edit_specs=edit_specs)
        config = handle.model.config
        assert config.attention_dropout == 0 and config.hidden_dropout == 0
        assert held_dropout(handle.model.get_submodule(holder), name) == 0.1
        _, _, shared_pack = build_batch("two_prompts", handle.vocab_size, handle.halo)
        with pytest.raises(NotImplementedError, match=message):
            run_pack(handle, shared_pack, backward=False)


@requires_gathered_call
@pytest.mark.parametrize("tp", [1, 2])
def test_model_refuses_precomputed_mtp_embeddings(tp):
    """HybridModel gives its MTP the decoder_input of the caller. MTP rolls these embeddings
    and fills their zero rows with the mean of the rows a rank stores, and a head row is stored
    once. The model refuses the pack at its entry, on one rank and under sequence parallelism."""
    if Utils.world_size % tp:
        pytest.skip("needs a world size divisible by 2")
    with model_parallel(tp=tp):
        handle = build_model("attn_mtp1")
        _, _, shared_pack = build_batch("tp_even", handle.vocab_size, handle.halo)
        on = device()
        tokens = dict(
            input_ids=shared_pack.input_ids.to(on)[None],
            position_ids=shared_pack.position_ids.to(on)[None],
        )
        with pytest.raises(NotImplementedError, match="MTP on precomputed embeddings"):
            handle.model(
                **tokens,
                attention_mask=None,
                decoder_input=handle.model.embedding(**tokens),
                loss_mask=shared_pack.loss_mask.to(on)[None],
                packed_seq_params=shared_pack.packed_seq_params(on),
            )
