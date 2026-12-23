# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""A shared-prefix pack against the flat pack of the same sequences, on a built model: the
parity table, the refusal table and the regression tests of the gathers that repeat rows."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import gdp_stack_spec
from megatron.core.shared_prefix import check_shared_prefix_support, get_shared_prefix_plan
from megatron.core.ssm.gated_delta_product import _shared_prefix_states
from megatron.core.transformer.attention import Attention, _GatherRows
from tests.unit_tests.shared_prefix.shared_prefix_test_utils import (
    Row,
    assert_parity,
    build_batch,
    build_model,
    build_pack,
    model_parallel,
    run_pack,
    skip_unless_runnable,
)

pytestmark = pytest.mark.launch_on_gb200

# The Mamba and gated delta product sizes of the rows with M layers.
MAMBA = dict(mamba_state_dim=32, mamba_head_dim=32, mamba_num_groups=4, mamba_num_heads=8)
# The scan of a dependent starts from an empty state and gets the state of its head as a
# separate term, so its rows round differently from the flat pack.
MAMBA_FP32 = dict(logits=2e-3)
# The gated delta product row. Only the flash-linear-attention backend takes a shared-prefix
# pack, and its kernel refuses fp32 tensors.
GDP_ROW = Row(
    pattern="M-M-", stack=gdp_stack_spec, mode="bf16", config=dict(MAMBA, gdp_backend="fla")
)


def case(name: str, row: Row, *values):
    """A row of a table. A row on one rank runs once, on one GPU of the job."""
    marks = [pytest.mark.single_rank] if row.tp * row.cp == 1 else []
    return pytest.param(row, *values, id=name, marks=marks)


# Config overrides of rows.
CORE_ATTENTION = dict(recompute_granularity="selective", recompute_modules=["core_attn"])
EVERY_LAYER = dict(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1)
TWO_HEADS = dict(num_attention_heads=2, num_query_groups=1, kv_channels=64)

# One row per case, sorted by id. The comment of a row says what the row is for.
PARITY = [
    # bf16 parameters: the gathered call on bf16 tensors without context parallelism.
    case("bf16", Row(GPTModel, mtp=2, mode="bf16")),
    # The head exchange, fused RoPE with a rank and start positions, the MTP roll across ranks.
    # The shared pack gets no loss mask: the MTP loss must take its pad rows from the plan, or
    # the last rows of a segment take them as targets and the MTP token counts differ.
    # Transformer Engine has no fp32 attention backend under context parallelism.
    case("cp2", Row(GPTModel, mtp=2, mode="autocast", cp=2)),
    # The gated delta product: its convolution redo, the scan of the heads, the initial states.
    case("gdp", GDP_ROW),
    # Its headwise context-parallel helper, which is separate code from Mamba's.
    case("gdp_cp2", replace(GDP_ROW, cp=2)),
    # GPTModel with MTP on one rank, at the fp32 tolerance.
    case("gpt", Row(GPTModel, mtp=2)),
    # The MTP loss as a sum over tokens, scaled by the weighted token count of the main loss.
    case("gpt_per_token_loss", Row(GPTModel, mtp=2, config=dict(calculate_per_token_loss=True))),
    # The entry of HybridModel and its MTP stacks.
    case("hybrid_mtp", Row(mtp=2)),
    # Mamba at its fp32 tolerance: the convolution redo for a head and a dependent of 2 tokens.
    case("mamba", Row(pattern="M-M-", config=MAMBA, tolerance=MAMBA_FP32)),
    # The casts between bf16 rows and fp32 scan steps; Mamba, attention and MTP on one plan.
    case("mamba_attn_mtp2_bf16", Row(pattern="M-*-", mtp=2, mode="bf16", config=MAMBA)),
    # The layout conversions around the scan. The local projection width is 388, which is not
    # a multiple of 8, so the scan takes the stride copy.
    case("mamba_cp2", Row(pattern="M-M-", cp=2, config=MAMBA, tolerance=MAMBA_FP32)),
    # The flag that tells the checkpointed core attention that the checks passed.
    case("recompute_core_attention", Row(config=CORE_ATTENTION, gathered_calls=4)),
    # A recomputed layer runs its checks, its rotation and the gathered call again in the backward.
    case("recompute_layers", Row(config=EVERY_LAYER, gathered_calls=4)),
    # A rank holds 4 of 8 query heads and the one key-value head, repeated before the head exchange.
    case("tp2_cp2_one_kv_group", Row(mode="autocast", tp=2, cp=2, config=dict(num_query_groups=1))),
    # Sequence parallelism.
    case("tp2_sp", Row(GPTModel, mtp=2, tp=2)),
    # The start positions of unfused RoPE.
    case("unfused_rope", Row(config=dict(apply_rope_fusion=False))),
    # The same on the rows of a context-parallel rank.
    case("unfused_rope_cp2", Row(mode="autocast", cp=2, config=dict(apply_rope_fusion=False))),
]


@pytest.mark.parametrize("row", PARITY)
def test_parity(row, monkeypatch):
    """The shared pack gives the logits, the losses and the gradients of the flat pack."""
    skip_unless_runnable(row)
    calls = []
    gathered_call = Attention._shared_prefix_core_attention
    monkeypatch.setattr(
        Attention,
        "_shared_prefix_core_attention",
        lambda self, *args: calls.append(self) or gathered_call(self, *args),
    )
    assert_parity(row)
    if row.gathered_calls is not None:
        # The comparison passes the same with recomputation off. The count shows that the
        # backward ran the gathered call of each of the two attention layers again.
        assert len(calls) == row.gathered_calls


def _decoder_input(model, inputs):
    """The embeddings of the tokens, as a caller that embeds outside the model passes them."""
    tokens = {name: inputs[name] for name in ("input_ids", "position_ids")}
    return dict(decoder_input=model.embedding(**tokens))


def _four_more_rows(model, inputs):
    """Four pad rows after the last slot. A flat pack accepts such rows."""
    return {name: F.pad(inputs[name], (0, 4)) for name in ("input_ids", "position_ids")}


# One row per refusal whose condition computes something and one for a require_flat call, sorted
# by id: the model and its ranks, the change, the error and its message. The keys of a change:
#   pack      fields of the PackedSeqParams of the shared pack; a list becomes an int32 tensor
#   forward   a function of the model and its forward arguments; it returns arguments to replace
#   module    the path of a submodule, an attribute and its value
#   at_setup  True: check_shared_prefix_support refuses the built model as the forward does
# A changed config field is in the row.
REFUSALS = [
    # The rows between the layers are contiguous and the attention layers compute in zigzag. Of
    # the entries of shared_prefix_unsupported, only the model settings state this layout.
    case(
        "global_contiguous_cp2",
        Row(mode="autocast", cp=2, config=dict(global_cp_layout="contiguous")),
        dict(at_setup=True),
        NotImplementedError,
        "the contiguous context-parallel layout",
    ),
    # The halo against the MTP depth.
    case(
        "halo_below_mtp_depth",
        Row(GPTModel, mtp=2),
        dict(pack=dict(seq_prefix_halo=2)),
        ValueError,
        "MTP with 2 depths needs seq_prefix_halo >= 3",
    ),
    # A layer spec can pass the core attention a dropout that the config does not show.
    case(
        "held_attention_dropout",
        Row(GPTModel),
        dict(
            module=("decoder.layers.0.self_attention.core_attention", "attention_dropout", 0.1),
            at_setup=True,
        ),
        NotImplementedError,
        "attention dropout of the core attention module",
    ),
    # With this layout a stack of Mamba and MLP layers converts none, so no layer refuses it.
    case(
        "linear_contiguous_cp2",
        Row(pattern="M-M-", cp=2, config=dict(MAMBA, linear_cp_layout="contiguous")),
        dict(at_setup=True),
        NotImplementedError,
        "the contiguous context-parallel layout",
    ),
    # A stack without attention layers gets the slot check from the mixer.
    case(
        "mixer_slot_not_a_multiple",
        Row(pattern="M-M-", cp=2, config=MAMBA),
        dict(pack=dict(cu_seqlens_q_padded=[0, 194, 264, 268, 300, 336, 416, 492])),
        ValueError,
        "multiple of 4 tokens",
    ),
    # The one row of a consumer whose refusal is a require_flat call.
    case(
        "mtp_on_decoder_input",
        Row(mtp=2),
        dict(forward=_decoder_input),
        NotImplementedError,
        "MTP on precomputed embeddings",
    ),
    # The pack says that its rows are contiguous while every layout of the config is zigzag.
    case(
        "pack_contiguous_cp2",
        Row(mode="autocast", cp=2),
        dict(pack=dict(cp_partition_mode="contiguous")),
        NotImplementedError,
        "the contiguous context-parallel layout",
    ),
    # The tokens reach position 227 and the pad rows of that slot position 228. Fused RoPE reads
    # the table for the pad rows too.
    case(
        "rotary_table_short",
        Row(GPTModel),
        dict(pack=dict(max_seqlen_q=228, max_seqlen_kv=228)),
        ValueError,
        "the rotary table covers 228 positions",
    ),
    # The rows of the tensor against the layout: four rows after the last slot.
    case(
        "rows_after_the_last_slot",
        Row(GPTModel),
        dict(forward=_four_more_rows),
        ValueError,
        "spans 492 rows but attention received 496 tokens",
    ),
    # The first boundary moved by 2 rows: slots of 194 and 70 rows cannot be cut in 4 chunks.
    case(
        "slot_not_a_multiple",
        Row(mode="autocast", cp=2),
        dict(pack=dict(cu_seqlens_q_padded=[0, 194, 264, 268, 300, 336, 416, 492])),
        ValueError,
        "multiple of 4 tokens",
    ),
    # A rank holds 1 of the 2 query heads: context parallelism cannot give each rank a whole head.
    case(
        "split_heads",
        Row(mode="autocast", tp=2, cp=2, config=TWO_HEADS),
        {},
        NotImplementedError,
        "context-parallel size 2 with 1 heads over 1 key-value heads",
    ),
    # The stack says that its rows are contiguous while every layout of the config is zigzag.
    case(
        "stack_contiguous_cp2",
        Row(mode="autocast", cp=2),
        dict(module=("decoder", "boundary_layout", "contiguous")),
        NotImplementedError,
        r"HybridStack \(contiguous layout\)",
    ),
]


@pytest.mark.parametrize("row, change, error, message", REFUSALS)
def test_refusal(row, change, error, message):
    """A built model refuses the changed shared pack."""
    skip_unless_runnable(row)

    def edit(model, inputs):
        for name, value in change.get("pack", {}).items():
            if isinstance(value, list):
                value = torch.tensor(value, dtype=torch.int32, device="cuda")
            setattr(inputs["packed_seq_params"], name, value)
        if "forward" in change:
            inputs.update(change["forward"](model, inputs))

    with model_parallel(row):
        model = build_model(row)
        if "module" in change:
            # The unchanged model passes first, which sets `shared_prefix_support_checked`. The
            # refused call below must clear it, or the forward skips the check.
            check_shared_prefix_support(model)
            path, name, value = change["module"]
            setattr(model.get_submodule(path), name, value)
        if change.get("at_setup"):
            with pytest.raises(error, match=message):
                check_shared_prefix_support(model)
        with pytest.raises(error, match=message):
            run_pack(model, row, build_batch(row.mtp + 1, row.cp)[1], backward=False, change=edit)


@pytest.mark.single_rank
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA index kernels are the subject")
@pytest.mark.parametrize("deterministic", [False, True], ids=["default", "deterministic"])
def test_gather_rows_adds_512_readers_in_fp32(deterministic):
    """512 segments read 6 rows. In bf16 the gradient of such a row must be the sum of what its
    readers send, rounded once.

    Keys: every reader sends 1, so the row gets 512, which bf16 holds exactly. Added one by one
    in bf16 the sum stops at 256, because 256 + 1 rounds back to 256. Values: random gradients
    of one sign, against their fp64 sum. One bf16 rounding gives a norm-wise error near 1.3e-3,
    a bf16 running sum near 2.5e-2. Both index kernels of torch run: the atomic adds of the
    default mode, and the sorted kernel of its deterministic algorithms, which adds in the
    dtype of the tensor when a row has more than 32 elements.
    """
    readers, rows, reused = 512, 8, 6
    index = torch.cat([torch.arange(rows), torch.arange(reused).repeat(readers - 1)]).cuda()
    shape = (rows, 2, 64)  # 128 elements per row
    torch.manual_seed(0)
    key = torch.randn(shape, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    value = torch.randn(shape, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    before = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    try:
        keys, values = _GatherRows.apply(key, index), _GatherRows.apply(value, index)
        sent = ((torch.rand(values.shape, device="cuda") + 0.5) * 3e-5).to(torch.bfloat16)
        torch.autograd.backward([keys, values], [torch.ones_like(keys), sent])
    finally:
        torch.use_deterministic_algorithms(before, warn_only=warn_only)

    counts = torch.tensor([readers] * reused + [1] * (rows - reused), device="cuda")
    assert torch.equal(key.grad, counts.to(torch.bfloat16)[:, None, None].expand(shape))
    exact = torch.zeros(shape, dtype=torch.float64, device="cuda")
    exact.index_add_(0, index, sent.double())
    error = float((value.grad.double() - exact).norm() / exact.norm())
    assert error < 4e-3, f"the value gradient differs from the fp64 sum by {error:.2e}"


@pytest.mark.single_rank
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA index kernels are the subject")
def test_shared_prefix_states_adds_512_forks_in_fp32():
    """512 dependents continue heads of 1 to 512 rows of segment 0, so the scan of the heads of
    the gated delta product reads row 0 of that segment 512 times. In bf16 the gradient of a row
    must be the sum of what these reads send, rounded once.

    Every read sends 1, so row 0 gets 512, which bf16 holds exactly. Added one by one in bf16
    the sum stops at 256, as in the backward of plain indexing: its sorted index kernel adds in
    the dtype of the tensor when a row has more than 32 elements, and these rows have 64 or 128.
    """
    forks = 512
    pack = build_pack(
        [forks + 1] + [1] * forks, None, [-1] + [0] * forks, list(range(forks + 1)), 1, on="cuda"
    )
    plan = get_shared_prefix_plan(pack)

    def rows(per_token: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """A leaf with `per_token` rows of 64 elements per token."""
        shape = (1, plan.num_rows * per_token, 64)
        return torch.zeros(shape, dtype=dtype, device="cuda", requires_grad=True)

    # Two householders: the keys, the values and beta hold 2 rows per token. `g` is fp32.
    inputs = dict(query=rows(1), key=rows(2), value=rows(2), g=rows(1, torch.float32), beta=rows(2))

    def kernel(q, k, v, g, beta, **_):
        """One state per head: the sum of all that the scan of the heads reads."""
        total = sum(part.float().sum() for part in (q, k, v, g, beta))
        return None, total.expand(forks, 1)

    states = _shared_prefix_states(kernel, **inputs, cu_seqlens=pack.cu_seqlens_q, forks=plan.forks)
    # Segment 1 takes the state of its head, which sends 1 to every row that was read.
    states[1].sum().backward()

    # Row `o` of segment 0 lies in the heads of more than `o` rows: in 512 - o of them.
    times = (forks - torch.arange(plan.num_rows, device="cuda")).clamp_min(0).float()
    for name, tensor in inputs.items():
        grad = tensor.grad[0].unflatten(0, (plan.num_rows, -1)).flatten(1)
        expected = times.to(grad.dtype)[:, None].expand_as(grad)
        assert torch.equal(grad, expected), f"row 0 of {name} got {float(grad[0, 0])}, not {forks}"
