# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of Megatron's own Triton kernels.

* ``fused_pad_routing_map`` / ``fused_indices_to_multihot``: integer routing bookkeeping with
  unique stores -- replay and agree with the torch reference.
* ``fused_tokens_per_expert``: per-expert token counts with integer atomics -- replays (also
  under side-stream contention) and agrees bit for bit with ``routing_map.sum(dim=0)``.
* ``fused_mtp_acceptance_counts``: MTP acceptance counts in one program with integer
  accumulation -- replay (also under side-stream contention) and agree bit for bit with the
  PyTorch reference.
* ``fused_row_copy``: copy with unique stores -- replays and agrees bit for bit with
  ``Tensor.contiguous`` on row-strided views.
* ``fused_float_upcast``: BF16/FP16 to FP32 conversion with unique stores -- replays and agrees
  bit for bit with ``Tensor.float()`` on storage ranges at unaligned offsets.
* ``fused_moe_residual_add``: elementwise with unique stores -- forward and backward replay and
  agree bit for bit with the two unfused adds it replaces.
* ``fused_multi_read_rmsnorm``: per-row ``tl.sum`` reductions; the weight gradient is reduced
  from per-program partials in a fixed order -- forward and backward replay with one to three
  reads, with and without the residual branch, at a row count the programs do not divide.
* MLA YaRN RoPE (``fused_mla_yarn_rope_apply``): elementwise rotations under a timing-based
  ``triton.autotune``; forward and backward replay in sbhd and thd layouts (the query kernels in
  both RoPE output layouts), at a head count the autotuned ``BLOCK_H`` divides and at one it does
  not, plus a check that the result does not
  depend on ``BLOCK_H`` at all -- a replay cannot see that, because Triton caches the config the
  first call chose.
* Fused QKV split + Q/K RMSNorm + RoPE (``fused_qkv_qknorm_rope``): per-head ``tl.sum``
  reductions in forward and backward, and the Q/K norm-weight grads reduced from per-program
  partials; forward and backward replay at both backward warp settings, at the automatic and a
  forced 16 tokens per backward program (a partial last block), and with a strided input.
* mHC hyper-connection kernels (``fused_mhc_kernels``): Sinkhorn, h-aggregate and h-post-BDA
  contain real ``tl.sum`` reductions under autotune, on the Triton, native (``torch.compile``)
  and, when available, cuTile backends.
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.core import config as mcore_config
from megatron.core.fusions import fused_mhc_kernels
from megatron.core.fusions.fused_float_upcast import upcast_storage_range_to_fp32
from megatron.core.fusions.fused_indices_converter import fused_indices_to_multihot
from megatron.core.fusions.fused_moe_residual_add import fused_moe_residual_add
from megatron.core.fusions.fused_mtp_acceptance_counts import (
    fused_mtp_acceptance_counts,
    mtp_acceptance_counts_reference,
)
from megatron.core.fusions.fused_multi_read_rmsnorm import multi_read_rmsnorm
from megatron.core.fusions.fused_pad_routing_map import fused_pad_routing_map
from megatron.core.fusions.fused_row_copy import cat_last_dim, contiguous_rows
from megatron.core.fusions.fused_tokens_per_expert import fused_tokens_per_expert
from megatron.core.transformer.experimental_attention_variant.csa_utils.csa_teacher_lse import (
    fused_csa_teacher_lse,
)
from megatron.core.transformer.moe.moe_utils import pad_routing_map
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)

try:
    import triton  # noqa: F401

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

try:
    from megatron.core.fusions import fused_qkv_qknorm_rope as fused_qkv_qknorm_rope_module
    from megatron.core.fusions.fused_qkv_qknorm_rope import fused_qkv_qknorm_rope
except ImportError:
    fused_qkv_qknorm_rope = fused_qkv_qknorm_rope_module = None

try:
    from megatron.core.fusions import fused_mla_yarn_rope_apply as fused_mla_rope_module
    from megatron.core.fusions.fused_mla_yarn_rope_apply import (
        fused_mla_rope_inplace,
        fused_mla_rope_kv_split,
        fused_mla_rope_kv_split_emb_grad,
        fused_mla_rope_out_of_place,
    )
except ImportError:
    fused_mla_rope_module = None
    fused_mla_rope_inplace = fused_mla_rope_kv_split = fused_mla_rope_out_of_place = None
    fused_mla_rope_kv_split_emb_grad = None

pytestmark = [
    pytest.mark.skipif(
        not (torch.cuda.is_available() and HAVE_TRITON), reason="needs a GPU and Triton"
    ),
    pytest.mark.single_rank,
]


def test_teacher_lse_reports_unsupported_cpu_inputs():
    """The public entry point keeps RuntimeError and reports the unsupported reason."""
    with pytest.raises(RuntimeError, match="teacher LSE is unavailable:.*(Triton|CUDA)"):
        fused_csa_teacher_lse(
            torch.zeros(4, 2, 16, device="cpu"),
            torch.zeros(4, 16, device="cpu"),
            torch.zeros(1, 16, device="cpu"),
            torch.zeros(2, device="cpu"),
            torch.zeros(4, 2, dtype=torch.int32, device="cpu"),
            softmax_scale=0.25,
            ratio=4,
        )


@pytest.fixture
def experimental_enabled():
    """Force the experimental flag on (the fused routing kernels are experimental features)."""
    prev = mcore_config.ENABLE_EXPERIMENTAL
    mcore_config.ENABLE_EXPERIMENTAL = True
    yield
    mcore_config.ENABLE_EXPERIMENTAL = prev


def test_csa_teacher_lse_replays():
    """Replay window/sink and compressed-key reductions in SBHD layout."""
    seeded()
    batch, seqlen, heads, dim, ratio, window = 2, 257, 64, 128, 4, 65
    query = torch.randn(seqlen * batch, heads, dim, device="cuda", dtype=torch.bfloat16)
    full_kv = torch.randn(seqlen * batch, dim, device="cuda", dtype=torch.bfloat16)
    compressed_kv = torch.randn(batch, seqlen // ratio, dim, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(heads, device="cuda")
    key_positions = torch.arange(seqlen, device="cuda")[:, None] - torch.arange(
        window, device="cuda"
    )
    global_indices = (
        key_positions[:, None, :] * batch + torch.arange(batch, device="cuda")[None, :, None]
    )
    window_indices = torch.where(key_positions[:, None, :] >= 0, global_indices, -1)
    window_indices = window_indices.reshape(seqlen * batch, window).to(torch.int32)

    def run(q, kv, compressed, attn_sink, indices):
        return fused_csa_teacher_lse(
            q,
            kv,
            compressed,
            attn_sink,
            indices,
            dim**-0.5,
            ratio,
            batch_size=batch,
            seqlen_q=seqlen,
        )

    outputs, _ = assert_replays_bit_exact(
        run,
        (query, full_kv, compressed_kv, sink, window_indices),
        replays=3,
        backward=False,
        contention=True,
        what="CSA teacher LSE",
    )
    assert torch.isfinite(outputs["out"]).all()


def test_csa_teacher_lse_query_offsets_beyond_int32():
    """CSA teacher LSE must widen query row offsets to int64 above 2^31 elements."""
    if torch.cuda.mem_get_info()[0] < 12 * 2**30:
        pytest.skip("Large-offset CSA teacher LSE regression requires 12 GiB of free GPU memory")

    seeded()
    total_q, heads, dim = 32769, 128, 512
    last_row = total_q - 1  # 32768 * (128 * 512) == 2**31 > INT32_MAX
    scale = dim**-0.5

    def _ref_row_lse(
        q_row: torch.Tensor,
        w_keys: torch.Tensor,
        c_keys: torch.Tensor,
        attn_sink: torch.Tensor,
    ) -> torch.Tensor:
        parts = [attn_sink.float().unsqueeze(-1)]
        if w_keys.shape[0] > 0:
            parts.append((q_row.float() @ w_keys.float().T) * scale)
        if c_keys.shape[0] > 0:
            parts.append((q_row.float() @ c_keys.float().T) * scale)
        return torch.logsumexp(torch.cat(parts, dim=-1), dim=-1)

    query = torch.zeros(total_q, heads, dim, device="cuda", dtype=torch.bfloat16)
    full_kv = torch.zeros(4, dim, device="cuda", dtype=torch.bfloat16)
    full_kv[0] = 0.5
    full_kv[1] = -0.25
    full_kv[2] = 0.75
    full_kv[3] = 0.25
    sink = torch.linspace(-0.5, 0.5, heads, device="cuda", dtype=torch.float32)

    # Case 1: SBHD (exercises _csa_window_lse_kernel + _csa_compressed_lse_sbhd_kernel).
    query[0] = torch.linspace(-0.2, 0.2, heads, device="cuda", dtype=torch.bfloat16)[:, None]
    query[last_row] = torch.linspace(0.3, 0.9, heads, device="cuda", dtype=torch.bfloat16)[:, None]
    window_indices = torch.full((total_q, 2), -1, device="cuda", dtype=torch.int32)
    window_indices[0, 0] = 0
    window_indices[last_row, 0] = 2
    window_indices[last_row, 1] = 3
    compressed_sbhd = torch.zeros(1, 2, dim, device="cuda", dtype=torch.bfloat16)
    compressed_sbhd[0, 0] = 0.5
    compressed_sbhd[0, 1] = 0.25

    sbhd_first = fused_csa_teacher_lse(
        query,
        full_kv,
        compressed_sbhd,
        sink,
        window_indices,
        softmax_scale=scale,
        ratio=16384,
        batch_size=1,
        seqlen_q=total_q,
    )
    sbhd_row0 = sbhd_first[0, 0].clone()
    sbhd_last = sbhd_first[0, last_row].clone()
    del sbhd_first

    sbhd_second = fused_csa_teacher_lse(
        query,
        full_kv,
        compressed_sbhd,
        sink,
        window_indices,
        softmax_scale=scale,
        ratio=16384,
        batch_size=1,
        seqlen_q=total_q,
    )
    assert bytes_equal(sbhd_last, sbhd_second[0, last_row])
    del sbhd_second

    expected_sbhd_row0 = _ref_row_lse(query[0], full_kv[0:1], compressed_sbhd[0, :0], sink)
    expected_sbhd_last = _ref_row_lse(query[last_row], full_kv[2:4], compressed_sbhd[0, :2], sink)
    torch.testing.assert_close(sbhd_row0, expected_sbhd_row0, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(sbhd_last, expected_sbhd_last, atol=2e-2, rtol=1e-2)

    # Case 2: THD with distinct sentinel values (exercises _csa_compressed_lse_thd_kernel).
    query[0].zero_()
    query[last_row].zero_()
    query[0] = torch.linspace(0.1, -0.3, heads, device="cuda", dtype=torch.bfloat16)[:, None]
    query[last_row] = torch.linspace(-0.8, -0.2, heads, device="cuda", dtype=torch.bfloat16)[
        :, None
    ]
    window_indices.fill_(-1)
    window_indices[0, 0] = 1
    window_indices[last_row, 0] = 0
    compressed_thd = torch.zeros(2, dim, device="cuda", dtype=torch.bfloat16)
    compressed_thd[0] = -0.5
    compressed_thd[1] = -0.75
    cu_seqlens_q = torch.tensor([0, last_row, total_q], device="cuda", dtype=torch.int32)
    cu_seqlens_k = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)

    thd_first = fused_csa_teacher_lse(
        query,
        full_kv,
        compressed_thd,
        sink,
        window_indices,
        softmax_scale=scale,
        ratio=1,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=last_row,
        max_seqlen_k=1,
    )
    thd_row0 = thd_first[0].clone()
    thd_last = thd_first[last_row].clone()
    del thd_first

    thd_second = fused_csa_teacher_lse(
        query,
        full_kv,
        compressed_thd,
        sink,
        window_indices,
        softmax_scale=scale,
        ratio=1,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=last_row,
        max_seqlen_k=1,
    )
    assert bytes_equal(thd_last, thd_second[last_row])
    del thd_second

    expected_thd_row0 = _ref_row_lse(query[0], full_kv[1:2], compressed_thd[0:1], sink)
    expected_thd_last = _ref_row_lse(query[last_row], full_kv[0:1], compressed_thd[1:2], sink)
    torch.testing.assert_close(thd_row0, expected_thd_row0, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(thd_last, expected_thd_last, atol=2e-2, rtol=1e-2)


def test_dsa_weights_projection_replays():
    """Replay the DSA weights projection GEMM dispatch under stream contention."""
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        _dsa_weights_proj_forward_gemm,
    )

    seeded()
    x = torch.randn(4096, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)

    outputs, _ = assert_replays_bit_exact(
        lambda hidden, proj_weight: _dsa_weights_proj_forward_gemm(hidden, proj_weight, None)[0],
        (x, weight),
        backward=False,
        contention=True,
        what="DSA weights projection",
    )
    assert outputs["out"].dtype == torch.float32


def test_dsa_kpool_chunked_selection_replays(monkeypatch):
    """Replay the fixed-memory KPool score and top-k path across query chunks."""
    from megatron.core.transformer.experimental_attention_variant import dsa

    seeded()
    monkeypatch.setattr(dsa, "_KPOOL_SCORE_CHUNK_BYTES", 128)
    q = torch.randn(9, 1, 2, 8, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(16, 1, 8, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(9, 1, 2, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(k)
    ape = torch.randn(4, 8, device="cuda")

    def run(query, key, head_weights, gate_score, positional_bias):
        _, topk = dsa.fused_qk_topk_kpool(
            query,
            key,
            head_weights,
            index_topk=8,
            pool_size=4,
            gate_score=gate_score,
            ape=positional_bias,
            rotate_activation_enabled=False,
            return_index_scores=False,
        )
        return topk

    assert_replays_bit_exact(
        run,
        (q, k, weights, gate, ape),
        backward=False,
        contention=True,
        what="DSA KPool chunked selection",
    )


@pytest.mark.parametrize("with_attention_mask", [False, True])
def test_dsa_index_share_support_replays_across_forward_scopes(with_attention_mask):
    """Interleaved forwards must replay their own indices and optional lengths bit for bit."""
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.experimental_attention_variant import dsa

    seeded()
    config = SimpleNamespace(
        dsa_indexer_topk=8,
        dynamic_context_parallel=False,
        attention_cp_layout="zigzag",
        dsa_indexer_topk_freq=4,
        dsa_indexer_skip_topk_offset=1,
        kv_channels=16,
    )
    attention = dsa.DSAttention(
        config=config,
        submodules=dsa.DSAttentionSubmodules(indexer=object()),
        layer_number=2,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        softmax_scale=1.0,
        pg_collection=SimpleNamespace(cp=None),
    )
    attention_mask = torch.empty(1, device="cuda") if with_attention_mask else None
    # Distinct candidate sets and lengths make cross-forward contamination visible.
    supports = (
        torch.arange(8, device="cuda", dtype=torch.int64).reshape(1, 2, 4),
        torch.arange(8, 16, device="cuda", dtype=torch.int64).reshape(1, 2, 4),
    )
    lengths = (
        torch.tensor([[1, 3]], device="cuda", dtype=torch.int32),
        torch.tensor([[2, 4]], device="cuda", dtype=torch.int32),
    )

    def run():
        carriers = (dsa._DSAIndexShareCarrier(), dsa._DSAIndexShareCarrier())
        # F1 -> F2 -> replay F1 -> replay F2, sharing the same mask/config fallback.
        for carrier, indices, valid_length in zip(carriers, supports, lengths):
            with dsa._dsa_index_share_carrier_scope(carrier):
                attention._get_index_share_topk_holder(None, attention_mask)[1] = indices
                attention._get_index_share_topk_length_holder(None, attention_mask)[
                    1
                ] = valid_length

        replayed = []
        for carrier, indices, valid_length in zip(carriers, supports, lengths):
            with dsa._dsa_index_share_carrier_scope(carrier):
                actual_indices = attention._get_index_share_topk_holder(None, attention_mask)[1]
                actual_length = attention._get_index_share_topk_length_holder(None, attention_mask)[
                    1
                ]
                assert bytes_equal(actual_indices, indices)
                assert bytes_equal(actual_length, valid_length)
                replayed.extend((actual_indices.clone(), actual_length.clone()))

        # Leaving the scope must restore the fallback without attaching holders to it.
        fallback = attention_mask if attention_mask is not None else config
        assert attention._get_index_share_carrier(None, attention_mask) is fallback
        for owner in (config, attention_mask):
            if owner is not None:
                assert not hasattr(owner, dsa.DSAttention._HOLDER_ATTR)
                assert not hasattr(owner, dsa.DSAttention._LENGTH_HOLDER_ATTR)
        return tuple(replayed)

    assert_replays_bit_exact(
        run, (), backward=False, contention=True, what="DSA per-forward index-share support"
    )


def _topk_routing_map(num_tokens, num_experts, topk):
    logits = torch.randn(num_tokens, num_experts, device="cuda")
    idx = logits.topk(topk, dim=-1).indices
    routing_map = torch.zeros(num_tokens, num_experts, dtype=torch.bool, device="cuda")
    routing_map.scatter_(1, idx, True)
    return routing_map


# --- routing map padding ------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens", [8192, 4097])
@pytest.mark.parametrize("pad_multiple", [32, 256])
def test_fused_pad_routing_map_replays_and_matches_torch(
    experimental_enabled, num_tokens, pad_multiple
):
    seeded()
    routing_map = _topk_routing_map(num_tokens, 64, 8)
    fused, _ = assert_replays_bit_exact(
        lambda m: fused_pad_routing_map(m, pad_multiple),
        (routing_map,),
        backward=False,
        what="fused_pad_routing_map",
    )
    torch_out, _ = assert_replays_bit_exact(
        lambda m: pad_routing_map(m, pad_multiple),
        (routing_map,),
        backward=False,
        what="pad_routing_map",
    )
    assert torch.equal(fused["out"].to(torch_out["out"].dtype), torch_out["out"])


# --- tokens per expert --------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens, num_experts", [(16384, 256), (4097, 72)])
def test_fused_tokens_per_expert_replays_and_matches_torch(num_tokens, num_experts):
    seeded()
    routing_map = _topk_routing_map(num_tokens, num_experts, 8)
    fused, _ = assert_replays_bit_exact(
        fused_tokens_per_expert,
        (routing_map,),
        backward=False,
        contention=True,
        what="fused_tokens_per_expert",
    )
    assert torch.equal(fused["out"], routing_map.sum(dim=0))


# --- MTP acceptance counts -----------------------------------------------------------------


@pytest.mark.parametrize("seq_len, batch", [(4096, 1), (8191, 2)])
@pytest.mark.parametrize("mask_dtype", [torch.float32, torch.bool])
def test_fused_mtp_acceptance_counts_replays_and_matches_torch(seq_len, batch, mask_dtype):
    seeded()
    preds = torch.randint(0, 129280, (seq_len, batch), device="cuda")
    labels = torch.randint(0, 129280, (batch, seq_len), device="cuda")
    labels[:, ::3] = preds.t()[:, ::3]
    loss_mask = (torch.rand(batch, seq_len, device="cuda") > 0.2).to(mask_dtype)
    fused, _ = assert_replays_bit_exact(
        fused_mtp_acceptance_counts,
        (preds, labels, loss_mask),
        backward=False,
        contention=True,
        what="fused_mtp_acceptance_counts",
    )
    ref_correct, ref_total = mtp_acceptance_counts_reference(preds, labels, loss_mask)
    assert bytes_equal(fused["out[0]"], ref_correct)
    assert bytes_equal(fused["out[1]"], ref_total)


# --- indices <-> multihot ----------------------------------------------------------------


def test_fused_indices_to_multihot_replays_fwd_bwd(experimental_enabled):
    seeded()
    num_tokens, topk, num_local_experts = 16384, 8, 32
    # Unique experts per row, a random subset of slots masked with -1.
    experts = torch.rand(num_tokens, 64, device="cuda").topk(topk, dim=-1).indices
    experts = experts.to(torch.int32)
    experts[experts >= num_local_experts] = -1
    probs = torch.rand(num_tokens, topk, device="cuda") * (experts != -1)
    probs.requires_grad_(True)

    def fn(indices, probs):
        multihot, probs_in_multihot = fused_indices_to_multihot(indices, probs, num_local_experts)
        return multihot, probs_in_multihot

    assert_replays_bit_exact(fn, (experts, probs), replays=3, what="fused_indices_to_multihot")


# --- row-strided contiguous copy -------------------------------------------------------------


@pytest.mark.parametrize(
    "width, start, stop", [(2112, 0, 1536), (2112, 1536, 2048), (576, 0, 512), (300, 7, 200)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_contiguous_rows_replays_and_matches_torch(width, start, stop, dtype):
    seeded()
    view = torch.randn(4096, 1, width, device="cuda", dtype=dtype)[..., start:stop]
    view.requires_grad_(True)
    outputs, _ = assert_replays_bit_exact(
        contiguous_rows, (view,), replays=3, contention=True, what="contiguous_rows"
    )
    assert outputs["out"].is_contiguous()
    assert bytes_equal(outputs["out"], view.detach().contiguous())


@pytest.mark.parametrize("widths", [(7168, 7168), (300, 77)])
def test_cat_last_dim_replays_and_matches_torch(widths):
    """cat_last_dim (torch.cat forward, contiguous_rows backward) replays and agrees bit for bit
    with torch.cat, forward and backward."""
    seeded()
    a = torch.randn(4096, 1, widths[0], device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(4096, 1, widths[1], device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(4096, 1, sum(widths), device="cuda", dtype=torch.bfloat16)
    outputs, grads = assert_replays_bit_exact(
        cat_last_dim,
        (a, b),
        replays=3,
        grad_outputs={"out": grad},
        contention=True,
        what="cat_last_dim",
    )
    assert bytes_equal(outputs["out"], torch.cat((a, b), -1).detach())
    ref_grads = [grad[..., : widths[0]].contiguous(), grad[..., widths[0] :].contiguous()]
    assert len(grads) == 2
    for got, want in zip(grads.values(), ref_grads):
        assert bytes_equal(got, want)


# --- BF16/FP16 to FP32 upcast ----------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("start, end", [(0, 1 << 20), (7, 300_013), (1_000_003, 1_048_570)])
def test_upcast_storage_range_replays_and_matches_torch(dtype, start, end):
    seeded()
    buffer = torch.randn(1 << 20, device="cuda", dtype=dtype)
    outputs, _ = assert_replays_bit_exact(
        lambda b: upcast_storage_range_to_fp32(b, start, end),
        (buffer,),
        replays=3,
        backward=False,
        contention=True,
        what="upcast_storage_range_to_fp32",
    )
    assert bytes_equal(outputs["out"], buffer[start:end].float())


# --- MoE output residual add ---------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fused_moe_residual_add_replays_and_matches_unfused_adds(dtype):
    seeded()
    # 4097 x 1024 elements: the last program covers a partial block.
    shape = (4097, 1, 1024)
    inputs = tuple(
        torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True) for _ in range(3)
    )
    grad_output = torch.randn(shape, device="cuda", dtype=dtype)
    outputs, grads = assert_replays_bit_exact(
        fused_moe_residual_add,
        inputs,
        grad_outputs={"out": grad_output},
        contention=True,
        what="fused_moe_residual_add",
    )
    expert_output, shared_expert_output, residual = inputs
    with torch.no_grad():
        reference = residual + (expert_output + shared_expert_output)
    assert bytes_equal(outputs["out"], reference)
    assert len(grads) == 3
    assert all(bytes_equal(grad, grad_output) for grad in grads.values())


@pytest.mark.parametrize("num_reads", [1, 2, 3])
@pytest.mark.parametrize("return_residual", [False, True])
def test_fused_multi_read_rmsnorm_replays(num_reads, return_residual):
    seeded()
    # 4097 rows: the persistent backward programs get unequal row counts.
    shape = (4097, 1, 7168)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(7168, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    num_outputs = num_reads + int(return_residual)
    grad_outputs = {f"out[{i}]": torch.randn_like(x.detach()) for i in range(num_outputs)}

    def fn(x, weight):
        return multi_read_rmsnorm(
            x, weight, 1e-6, num_reads, zero_centered_gamma=False, return_residual=return_residual
        )

    assert_replays_bit_exact(
        fn, (x, weight), grad_outputs=grad_outputs, contention=True, what="fused_multi_read_rmsnorm"
    )


# --- Fused QKV split + QK RMSNorm + RoPE ----------------------------------------------------


@pytest.mark.skipif(fused_qkv_qknorm_rope is None, reason="fused QKV QK-norm RoPE unavailable")
@pytest.mark.parametrize("num_query_heads_per_group", [8, 16])  # 1 and 2 backward warps
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("bwd_tokens", [None, 16])
def test_fused_qkv_qknorm_rope_replays(num_query_heads_per_group, strided, bwd_tokens, monkeypatch):
    monkeypatch.setattr(fused_qkv_qknorm_rope_module, "BWD_TOKENS", bwd_tokens)
    seeded()
    # 257 x 2 tokens: at 16 per program, the last backward program covers a partial block.
    sq, b, ng, hn = 257, 2, 2, 128
    row = (num_query_heads_per_group + 2) * hn
    pad = 64 if strided else 0
    mixed = torch.randn(sq, b, ng, row + pad, device="cuda", dtype=torch.bfloat16)[..., :row]
    mixed.requires_grad_(True)
    inv = 1.0 / (1e6 ** (torch.arange(0, hn, 2, device="cuda", dtype=torch.float32) / hn))
    angles = torch.outer(torch.arange(sq, device="cuda", dtype=torch.float32), inv)
    freqs = torch.cat((angles, angles), dim=-1)[:, None, None, :]
    weights = [
        (1 + 0.1 * torch.randn(hn, device="cuda")).to(torch.bfloat16).requires_grad_(True)
        for _ in range(2)
    ]
    inputs = {
        "mixed_qkv": mixed,
        "q_freqs": freqs,
        "k_freqs": freqs,
        "q_weight": weights[0],
        "k_weight": weights[1],
        "num_query_heads_per_group": num_query_heads_per_group,
        "eps": 1e-6,
    }
    shapes = ((sq, b, ng * num_query_heads_per_group, hn), (sq, b, ng, hn), (sq, b, ng, hn))
    grad_outputs = {
        f"out[{i}]": torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        for i, shape in enumerate(shapes)
    }
    _, grads = assert_replays_bit_exact(
        fused_qkv_qknorm_rope,
        inputs,
        grad_outputs=grad_outputs,
        contention=True,
        what="fused_qkv_qknorm_rope",
    )
    assert len(grads) == 3  # mixed_qkv and both norm weights


# --- MLA YaRN RoPE --------------------------------------------------------------------------


def _yarn_cos_sin(emb_dim, seqlen, dtype):
    from megatron.core.models.common.embeddings.yarn_rotary_pos_embedding import YarnRotaryEmbedding

    rope = YarnRotaryEmbedding(emb_dim, original_max_position_embeddings=seqlen)
    freqs, mscale = rope(seqlen, 0)
    return (torch.cos(freqs) * mscale).to(dtype), (torch.sin(freqs) * mscale).to(dtype)


@contextlib.contextmanager
def _pinned_block_h(block_h):
    """Leave every autotuned MLA RoPE kernel one ``BLOCK_H`` (head-block size) to choose from.

    ``BLOCK_H`` is chosen by timing, so it is not an input the caller controls. The replay tests
    below cannot vary it -- Triton caches the tuned config, so every replay reuses whatever the
    first call picked -- which is exactly why a result that moves with the tiling can look stable
    under replay and still move from run to run in a real job.
    """
    kernels = [
        fused_mla_rope_module._autotuned_mla_rope_fwd_inplace_kernel,
        fused_mla_rope_module._autotuned_mla_rope_bwd_inplace_kernel,
        fused_mla_rope_module._mla_rope_fwd_kv_split_kernel,
        fused_mla_rope_module._mla_rope_bwd_kv_split_kernel,
    ]
    saved = [(kernel, kernel.configs, kernel.cache) for kernel in kernels]
    try:
        for kernel in kernels:
            kernel.configs = [triton.Config({"BLOCK_H": block_h})]
            kernel.cache = {}
        yield
    finally:
        for kernel, configs, cache in saved:
            kernel.configs = configs
            kernel.cache = cache


# Every kernel here is launched over ``cdiv(head_num, BLOCK_H)`` head programs. 12 heads at the
# autotuned ``BLOCK_H=8`` leaves a final program covering four head rows that do not exist; 32 --
# the only count these tests used -- never leaves one while more than one program is launched.
@pytest.mark.skipif(fused_mla_rope_out_of_place is None, reason="fused MLA RoPE unavailable")
@pytest.mark.parametrize("layout", ["sbhd", "thd"])
@pytest.mark.parametrize("variant", ["out_of_place", "inplace"])
@pytest.mark.parametrize("heads", [32, 12])
@pytest.mark.parametrize("remove_interleaving", [False, True])
def test_fused_mla_rope_q_replays_fwd_bwd(layout, variant, heads, remove_interleaving):
    seeded()
    nope_dim, emb_dim = 128, 64
    dtype = torch.bfloat16
    if layout == "sbhd":
        seqlen, batch = 2048, 2
        cu_seqlens = None
        t = torch.randn(seqlen, batch, heads, nope_dim + emb_dim, device="cuda", dtype=dtype)
    else:
        bounds = [0, 1000, 1500, 2048, 4096]
        seqlen = max(b - a for a, b in zip(bounds, bounds[1:]))
        cu_seqlens = torch.tensor(bounds, dtype=torch.int32, device="cuda")
        t = torch.randn(bounds[-1], heads, nope_dim + emb_dim, device="cuda", dtype=dtype)
    cos, sin = _yarn_cos_sin(emb_dim, seqlen, dtype)
    t.requires_grad_(True)
    fn = fused_mla_rope_out_of_place if variant == "out_of_place" else fused_mla_rope_inplace

    def run(t):
        return fn(
            t,
            cos,
            sin,
            nope_dim,
            emb_dim,
            cu_seqlens_q=cu_seqlens,
            remove_interleaving=remove_interleaving,
        )

    outputs, _ = assert_replays_bit_exact(
        run,
        (t,),
        replays=3,
        what=f"fused_mla_rope_{variant}[{layout}, remove_interleaving={remove_interleaving}]",
    )
    assert torch.isfinite(outputs["out"]).all()


# Every kernel here is launched over ``cdiv(head_num, BLOCK_H)`` head programs. 12 heads at the
# autotuned ``BLOCK_H=8`` leaves a final program covering four head rows that do not exist; 32 --
# the only count these tests used -- never leaves one while more than one program is launched.
@pytest.mark.skipif(fused_mla_rope_kv_split is None, reason="fused MLA RoPE unavailable")
@pytest.mark.parametrize("layout", ["sbhd", "thd"])
@pytest.mark.parametrize("heads", [32, 12])
def test_fused_mla_rope_kv_split_replays_fwd_bwd(layout, heads):
    seeded()
    k_dim, v_dim, emb_dim = 128, 128, 64
    dtype = torch.bfloat16
    if layout == "sbhd":
        seqlen, batch = 2048, 2
        cu_seqlens = None
        kv = torch.randn(seqlen, batch, heads, k_dim + v_dim, device="cuda", dtype=dtype)
        k_pos_emb = torch.randn(seqlen, batch, 1, emb_dim, device="cuda", dtype=dtype)
    else:
        bounds = [0, 1000, 1500, 2048, 4096]
        seqlen = max(b - a for a, b in zip(bounds, bounds[1:]))
        cu_seqlens = torch.tensor(bounds, dtype=torch.int32, device="cuda")
        kv = torch.randn(bounds[-1], heads, k_dim + v_dim, device="cuda", dtype=dtype)
        k_pos_emb = torch.randn(bounds[-1], 1, emb_dim, device="cuda", dtype=dtype)
    cos, sin = _yarn_cos_sin(emb_dim, seqlen, dtype)
    kv.requires_grad_(True)
    k_pos_emb.requires_grad_(True)

    def run(kv, k_pos_emb):
        return fused_mla_rope_kv_split(
            kv, k_pos_emb, cos, sin, emb_dim, k_dim, v_dim, cu_seqlens_kv=cu_seqlens
        )

    assert_replays_bit_exact(
        run, (kv, k_pos_emb), replays=3, what=f"fused_mla_rope_kv_split[{layout}]"
    )


@pytest.mark.skipif(fused_mla_rope_kv_split is None, reason="fused MLA RoPE unavailable")
@pytest.mark.parametrize("heads", [32, 12])
def test_fused_mla_rope_kv_split_emb_grad_replays(heads):
    """The k_pos_emb-gradient-only launch of the key/value split backward kernel
    (STORE_D_KV=False), used by the fused up-projection gradient path of
    use_fused_mla_kv_rope_quant."""
    seeded()
    k_dim, v_dim, emb_dim = 128, 128, 64
    dtype = torch.bfloat16
    seqlen, batch = 2048, 2
    dk = torch.randn(seqlen, batch, heads, k_dim + emb_dim, device="cuda", dtype=dtype)
    cos, sin = _yarn_cos_sin(emb_dim, seqlen, dtype)

    def run(dk):
        return fused_mla_rope_kv_split_emb_grad(dk, cos, sin, emb_dim, k_dim, v_dim)

    assert_replays_bit_exact(
        run, (dk,), replays=3, backward=False, contention=True, what="kv_split_emb_grad"
    )


@pytest.mark.skipif(fused_mla_rope_kv_split is None, reason="fused MLA RoPE unavailable")
@pytest.mark.parametrize("block_h", [4, 8, 128])
def test_fused_mla_rope_kv_split_emb_grad_matches_full_backward(block_h):
    """At a given BLOCK_H, the k_pos_emb gradient of the d_emb-only launch is the one of the full
    key/value split backward, bit for bit (12 heads: BLOCK_H 8 leaves a partial head block)."""
    seeded()
    heads, k_dim, v_dim, emb_dim = 12, 128, 128, 64
    dtype = torch.bfloat16
    seqlen, batch = 512, 2
    kv = torch.randn(seqlen, batch, heads, k_dim + v_dim, device="cuda", dtype=dtype)
    k_pos_emb = torch.randn(seqlen, batch, 1, emb_dim, device="cuda", dtype=dtype)
    grad_k = torch.randn(seqlen, batch, heads, k_dim + emb_dim, device="cuda", dtype=dtype)
    grad_v = torch.randn(seqlen, batch, heads, v_dim, device="cuda", dtype=dtype)
    cos, sin = _yarn_cos_sin(emb_dim, seqlen, dtype)
    with _pinned_block_h(block_h):
        kv.requires_grad_(True)
        k_pos_emb.requires_grad_(True)
        k_out, v_out = fused_mla_rope_kv_split(kv, k_pos_emb, cos, sin, emb_dim, k_dim, v_dim)
        torch.autograd.backward((k_out, v_out), (grad_k, grad_v))
        d_emb = fused_mla_rope_kv_split_emb_grad(grad_k, cos, sin, emb_dim, k_dim, v_dim)
    assert d_emb.shape == k_pos_emb.shape
    assert torch.equal(d_emb.view(torch.int16), k_pos_emb.grad.view(torch.int16))


@pytest.mark.skipif(fused_mla_rope_kv_split is None, reason="fused MLA RoPE unavailable")
@pytest.mark.parametrize("path", ["q", "kv_split"])
def test_fused_mla_rope_is_independent_of_block_h(path):
    """One fixed input must give the same bits at both tilings.

    ``BLOCK_H`` is a tiling choice the autotuner makes on timing, so a result that depends on it is
    a result that depends on which config happened to win -- non-determinism reached through the
    tuner rather than through a reduction order, and invisible to a replay that reuses one config.
    """
    seeded()
    # 12 % 8 == 4: the second of two head programs covers four head rows that do not exist.
    # 12 % 4 == 0: every program is full. Same arithmetic, so the two must agree bit for bit.
    heads = 12
    block_heads_partial = 8
    block_heads_exact = 4
    nope_dim, k_dim, v_dim, emb_dim = 128, 128, 128, 64
    dtype = torch.bfloat16
    bounds = [0, 1000, 1500, 2048, 4096]
    seqlen = max(b - a for a, b in zip(bounds, bounds[1:]))
    cu_seqlens = torch.tensor(bounds, dtype=torch.int32, device="cuda")
    cos, sin = _yarn_cos_sin(emb_dim, seqlen, dtype)

    if path == "q":
        base = torch.randn(bounds[-1], heads, nope_dim + emb_dim, device="cuda", dtype=dtype)
        grad = torch.randn_like(base)

        def run():
            t = base.detach().clone().requires_grad_(True)
            out = fused_mla_rope_out_of_place(
                t, cos, sin, nope_dim, emb_dim, cu_seqlens_q=cu_seqlens
            )
            out.backward(grad.clone())
            return [out.detach(), t.grad]

    else:
        base_kv = torch.randn(bounds[-1], heads, k_dim + v_dim, device="cuda", dtype=dtype)
        base_emb = torch.randn(bounds[-1], 1, emb_dim, device="cuda", dtype=dtype)
        grad_k = torch.randn(bounds[-1], heads, k_dim + emb_dim, device="cuda", dtype=dtype)
        grad_v = torch.randn(bounds[-1], heads, v_dim, device="cuda", dtype=dtype)

        def run():
            kv = base_kv.detach().clone().requires_grad_(True)
            k_pos_emb = base_emb.detach().clone().requires_grad_(True)
            k_out, v_out = fused_mla_rope_kv_split(
                kv, k_pos_emb, cos, sin, emb_dim, k_dim, v_dim, cu_seqlens_kv=cu_seqlens
            )
            torch.autograd.backward((k_out, v_out), (grad_k.clone(), grad_v.clone()))
            # k_pos_emb.grad is the dEMB reduction -- the one output here built by summing over
            # head rows, so the only one a head row the mask should have dropped can reach.
            return [k_out.detach(), v_out.detach(), kv.grad, k_pos_emb.grad]

    results = []
    for block_h in (block_heads_partial, block_heads_exact):
        with _pinned_block_h(block_h):
            results.append(run())

    first, second = results
    for i, (a, b) in enumerate(zip(first, second)):
        torch.testing.assert_close(
            a,
            b,
            rtol=0,
            atol=0,
            msg=lambda m, i=i: (
                f"fused_mla_rope_{path} output {i} differs between "
                f"BLOCK_H={block_heads_partial} and BLOCK_H={block_heads_exact}: {m}"
            ),
        )


# --- mHC (hyper-connection) kernels -------------------------------------------------------

_MHC_BACKENDS = ["native", "triton"]
if fused_mhc_kernels.is_cutile_available():
    _MHC_BACKENDS.append("cutile")

S, B, N, C = 1024, 4, 4, 4096


def _mhc_rand(*shape, dtype=torch.bfloat16, grad=True):
    t = torch.empty(*shape, device="cuda", dtype=dtype).uniform_(-0.1, 0.1)
    return t.requires_grad_(grad)


@pytest.mark.parametrize("backend", _MHC_BACKENDS)
def test_mhc_sinkhorn_replays_fwd_bwd(backend):
    if backend == "triton" and not fused_mhc_kernels.is_triton_available():
        pytest.skip("Triton mHC backend unavailable")
    seeded()
    logits = _mhc_rand(S, B, N, N)
    assert_replays_bit_exact(
        lambda l: fused_mhc_kernels.fused_sinkhorn(l, 20, 1e-6, backend=backend),
        (logits,),
        replays=3,
        what=f"mhc sinkhorn[{backend}]",
    )


@pytest.mark.parametrize("compile_cache_limit", [1, 8])
def test_native_mhc_sinkhorn_checkpoint_replays_with_limited_compile_cache(compile_cache_limit):
    """Checkpointing must reuse the forward arithmetic even after compiler fallback."""
    from megatron.core.transformer.hyper_connection import native_sinkhorn

    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(cache_size_limit=compile_cache_limit):
            seeded()
            logits = _mhc_rand(8, 2, 4, 4, dtype=torch.float32)
            grad_output = torch.randn_like(logits)

            def run(x):
                # Mapping operations produce logits with requires_grad=False in the
                # checkpoint's no-grad forward, unlike the original forward.
                return native_sinkhorn(x * 1.0, 20, 1e-6)

            expected = run(logits)
            # At limit=1, this backward hits the recompile limit for a new grad-mode guard.
            expected.backward(grad_output)
            replay_logits = logits.detach().clone().requires_grad_(True)
            actual = checkpoint(run, replay_logits, use_reentrant=True)
            assert bytes_equal(actual, expected)
            actual.backward(grad_output)
            assert bytes_equal(replay_logits.grad, logits.grad)
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("backend", _MHC_BACKENDS)
def test_mhc_h_aggregate_replays_fwd_bwd(backend):
    if backend == "triton" and not fused_mhc_kernels.is_triton_available():
        pytest.skip("Triton mHC backend unavailable")
    seeded()
    x = _mhc_rand(S, B, N, C)
    h_pre = _mhc_rand(S, B, N)
    assert_replays_bit_exact(
        lambda x, h: fused_mhc_kernels.fused_h_aggregate(x, h, backend=backend),
        (x, h_pre),
        replays=3,
        what=f"mhc h_aggregate[{backend}]",
    )


@pytest.mark.parametrize("backend", _MHC_BACKENDS)
@pytest.mark.parametrize("with_bias", [False, True])
def test_mhc_h_post_bda_replays_fwd_bwd(backend, with_bias):
    if backend == "triton" and not fused_mhc_kernels.is_triton_available():
        pytest.skip("Triton mHC backend unavailable")
    seeded()
    h_res = _mhc_rand(S, B, N, N)
    orig = _mhc_rand(S, B, N, C)
    h_post = _mhc_rand(S, B, N)
    x = _mhc_rand(S, B, C)
    bias = _mhc_rand(C) if with_bias else None

    def run(h_res, orig, h_post, x, bias):
        return fused_mhc_kernels.fused_h_post_bda(h_res, orig, h_post, x, bias, backend=backend)

    assert_replays_bit_exact(
        run, (h_res, orig, h_post, x, bias), replays=3, what=f"mhc h_post_bda[{backend}]"
    )


@pytest.mark.parametrize("backend", [b for b in _MHC_BACKENDS if b != "triton"])
def test_mhc_proj_rms_compute_h_replays_fwd_bwd(backend):
    """Projection + RMS + compute-h: cuTile fused kernel or the native ``torch.compile`` path."""
    seeded()
    n = N
    x = _mhc_rand(S * B, n * C)
    weight = _mhc_rand(n * n + 2 * n, n * C, dtype=torch.float32)
    alpha_pre = _mhc_rand(1, dtype=torch.float32)
    alpha_post = _mhc_rand(1, dtype=torch.float32)
    alpha_res = _mhc_rand(1, dtype=torch.float32)
    bias = _mhc_rand(n * n + 2 * n, dtype=torch.float32)

    def run(x, weight, alpha_pre, alpha_post, alpha_res, bias):
        return fused_mhc_kernels.fused_proj_rms_compute_h(
            x, weight, alpha_pre, alpha_post, alpha_res, bias, n, backend=backend
        )

    assert_replays_bit_exact(
        run,
        (x, weight, alpha_pre, alpha_post, alpha_res, bias),
        replays=3,
        what=f"mhc proj_rms_compute_h[{backend}]",
    )


def test_contiguous_thd_rope_and_teacher_replay():
    """Replay explicit packed positions and the packed streaming teacher LSE."""
    seeded()
    cu = torch.tensor([0, 193, 193, 512], device="cuda", dtype=torch.int32)
    comp_cu = torch.tensor([0, 48, 48, 127], device="cuda", dtype=torch.int32)
    q = torch.randn(256, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(512, 1, 1, 64, device="cuda")
    cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

    def rope(x):
        return fused_mla_rope_inplace(
            x.clone(),
            cos,
            sin,
            64,
            64,
            cu_seqlens_q=cu,
            remove_interleaving=True,
            position_ids=torch.arange(256, 512, device="cuda", dtype=torch.int32) - 193,
        )

    assert_replays_bit_exact(rope, (q,), contention=True, what="contiguous THD RoPE")
    full_q = torch.randn(512, 64, 128, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(512, 128, device="cuda", dtype=torch.bfloat16)
    compressed = torch.randn(127, 128, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(64, device="cuda")
    rows = torch.arange(512, device="cuda")
    starts = torch.where(rows < 193, 0, 193)
    window = rows[:, None] - torch.arange(32, device="cuda")
    window = torch.where(window >= starts[:, None], window, -1).int()

    def teacher(query, keys, ck, bias):
        return fused_csa_teacher_lse(
            query,
            keys,
            ck,
            bias,
            window,
            128**-0.5,
            4,
            cu_seqlens_q=cu,
            cu_seqlens_k=comp_cu,
            max_seqlen_q=319,
            max_seqlen_k=79,
        )

    assert_replays_bit_exact(
        teacher,
        (full_q, kv, compressed, sink),
        backward=False,
        contention=True,
        what="packed CSA teacher",
    )


@pytest.mark.parametrize("eps_inside_sqrt", [False, True])
def test_native_mhc_dtype_casts_replay_fwd_bwd(eps_inside_sqrt):
    """Native mHC reductions and FP32 mapping projections replay bit-exactly."""
    from megatron.core.transformer.hyper_connection import (
        _proj_rms_impl,
        native_h_aggregate,
        native_h_post_bda,
        native_proj_rms,
    )

    seeded()
    s, b, n, c = 128, 2, 4, 128
    x = _mhc_rand(s, b, n, c)
    h_pre = _mhc_rand(s, b, n)
    assert_replays_bit_exact(
        native_h_aggregate, (x, h_pre), replays=3, what="native mHC h_aggregate"
    )

    h_res = _mhc_rand(s, b, n, n)
    original_residual = _mhc_rand(s, b, n, c)
    h_post = _mhc_rand(s, b, n)
    x_single = _mhc_rand(s, b, c)
    bias = _mhc_rand(c)
    assert_replays_bit_exact(
        lambda h_res, residual, h_post, x, bias: native_h_post_bda(
            h_res, residual, h_post, x, bias
        ),
        (h_res, original_residual, h_post, x_single, bias),
        replays=3,
        what="native mHC h_post_bda",
    )

    projection_input = _mhc_rand(s * b, n * c, dtype=torch.float32)
    projection_weight = _mhc_rand(n * n + 2 * n, n * c, dtype=torch.float32)
    assert_replays_bit_exact(
        lambda x, weight: native_proj_rms(x, weight, eps_inside_sqrt=eps_inside_sqrt),
        (projection_input, projection_weight),
        replays=3,
        what="native mHC proj_rms",
    )
    # The module uses eager FP32 projection for both the no-grad forward and replay.
    assert_replays_bit_exact(
        lambda x, weight: _proj_rms_impl(x, weight, eps_inside_sqrt=eps_inside_sqrt),
        (projection_input.to(torch.bfloat16).detach().requires_grad_(True), projection_weight),
        replays=3,
        what="eager mHC proj_rms with BF16 saved input",
    )
