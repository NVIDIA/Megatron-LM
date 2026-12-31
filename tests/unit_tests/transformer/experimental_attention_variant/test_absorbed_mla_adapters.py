# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Packed adapter parity through the absorbed MLA and DSA forward methods."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant import (
    absorbed_mla,
    dsa,
    dsa_cudnn_kernels,
)

pytestmark = pytest.mark.single_rank
HEADS, QK, VALUE, LATENT = 2, 3, 2, 4
SCALE = QK**-0.5


def _pack(device):
    offsets = torch.tensor([0, 3, 8], dtype=torch.int32, device=device)
    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=offsets,
        cu_seqlens_kv=offsets,
        max_seqlen_q=5,
        max_seqlen_kv=5,
    )


class _LatentAttention(nn.Module):
    """Caller expands V on this path."""

    def forward(self, query, key, *, packed_seq_params, **kwargs):
        positions = torch.arange(query.size(0), device=query.device)
        starts, ends = dsa.dsa_masking.generate_varlen_mask_params(packed_seq_params.cu_seqlens_q)
        output = dsa._unfused_absorbed_dsa_fn(
            query.unsqueeze(1),
            key.unsqueeze(1),
            topk_indices=positions.expand(1, query.size(0), -1),
            softmax_scale=SCALE,
            v_channels=LATENT,
            varlen_starts=starts,
            varlen_ends=ends,
            key_positions=positions,
        )
        return output.flatten(-2).squeeze(1)


class _Indexer(nn.Module):
    """Cover all legal keys so the reference needs no learned top-k selection."""

    def forward_before_topk(self, hidden, query, packed):
        rows = hidden.size(0)
        q = hidden.new_zeros(rows, 1, 1, 4)
        return q, q.squeeze(2), hidden.new_ones(rows, 1, 1)


class _DSA(dsa.DSAttention):
    def __init__(self):
        nn.Module.__init__(self)
        self.config = SimpleNamespace(
            kv_lora_rank=LATENT,
            qk_pos_emb_head_dim=0,
            sequence_parallel=False,
            dsa_indexer_loss_coeff=0.0,
            dsa_indexer_use_sparse_loss=False,
            dsa_indexer_scoring_relu=True,
            attention_backend="unfused",
            calculate_per_token_loss=False,
        )
        self.pg_collection = SimpleNamespace(cp=None, tp=None)
        self.cp_comm_type = None
        self.skip_topk = self.index_share = False
        self.indexer = _Indexer()
        self.index_topk = 8
        self.softmax_scale = SCALE


class _Linear(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class _Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(HEADS * (QK + VALUE), LATENT) * 0.2, requires_grad=False
        )
        self.a = nn.Parameter(torch.randn(2, 2, LATENT) * 0.3)
        self.b = nn.Parameter(torch.randn(2, HEADS, QK + VALUE, 2) * 0.3)
        self.register_buffer("absorbed_adapter_ids", torch.tensor([1, 0]))

    def absorbed_k_delta(self, query, ids):
        low = torch.einsum("thd,thdr->thr", query, self.b[ids, :, :QK])
        return torch.einsum("thr,trc->thc", low, self.a[ids])

    def absorbed_v_delta(self, context, ids):
        low = torch.einsum("thc,trc->thr", context, self.a[ids])
        return torch.einsum("thr,thdr->thd", low, self.b[ids, :, QK:])


class _MLA(absorbed_mla.AbsorbedMLASelfAttention):
    def __init__(self, consumes_v):
        nn.Module.__init__(self)
        self.config = SimpleNamespace(
            kv_lora_rank=LATENT,
            q_lora_rank=None,
            qk_head_dim=QK,
            qk_pos_emb_head_dim=0,
            v_head_dim=VALUE,
            mla_proj_use_quantization=False,
            sequence_parallel=False,
            tensor_model_parallel_size=1,
        )
        self.pg_collection = SimpleNamespace(cp=SimpleNamespace(size=lambda: 1, rank=lambda: 0))
        self.tp_group = None
        self.use_rope = self.cache_mla_latents = self.recompute_up_proj = False
        self.checkpoint_core_attention = False
        self.attn_mask_type = AttnMaskType.causal
        self.q_head_dim = QK
        self.num_attention_heads_per_partition = HEADS
        self.linear_q_proj = _Linear(6, HEADS * QK, bias=False)
        self.linear_kv_down_proj = _Linear(6, LATENT, bias=False)
        self.kv_layernorm = nn.Identity()
        self.linear_kv_up_proj = _Adapter()
        self.linear_proj = _Linear(HEADS * VALUE, 6, bias=False)
        self.core_attention = _DSA() if consumes_v else _LatentAttention()


def _reference(model, hidden):
    """Explicitly project K and V before separate causal attention on each document."""
    adapter = model.linear_kv_up_proj
    query = model.linear_q_proj(hidden)[0].reshape(-1, HEADS, QK)
    latent = model.linear_kv_down_proj(hidden)[0].squeeze(1)
    slots = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0], device=hidden.device)
    weight = (
        adapter.weight.view(HEADS, QK + VALUE, LATENT) + adapter.b[slots] @ adapter.a[slots, None]
    )
    key, value = torch.einsum("thdc,tc->thd", weight, latent).split([QK, VALUE], dim=-1)
    outputs = []
    for rows in (slice(0, 3), slice(3, 8)):
        logits = torch.einsum("thd,shd->hts", query[rows], key[rows]) * SCALE
        mask = torch.ones_like(logits, dtype=torch.bool).triu(1)
        probs = logits.masked_fill(mask, -torch.inf).softmax(-1)
        outputs.append(torch.einsum("hts,shd->thd", probs, value[rows]))
    return model.linear_proj(torch.cat(outputs).reshape(8, 1, -1))[0]


@pytest.mark.parametrize("path", ["caller", "dsa", "cudnn_dispatch"])
def test_packed_adapter_gradients(path, monkeypatch):
    torch.manual_seed(9445)
    model = _MLA(path != "caller").double()
    if path == "cudnn_dispatch":
        # Exercise the full fused dispatcher's early return with a CPU attention stand-in.
        model.core_attention.config.attention_backend = "auto"
        model.core_attention.config.dsa_kernel_backend = "cudnn"
        monkeypatch.setattr(
            dsa_cudnn_kernels, "_supports_flash_mla_value_layout", lambda *args: True
        )

        def attention(query, key, *args, **kwargs):
            output = dsa._unfused_absorbed_dsa_fn(
                query,
                key.unsqueeze(2),
                torch.arange(8).expand(1, 8, -1),
                SCALE,
                LATENT,
                varlen_starts=kwargs["varlen_starts"],
                varlen_ends=kwargs["varlen_ends"],
            )
            return output, None

        def unexpected_fallback(**kwargs):
            pytest.fail("Expected full fused dispatch")

        monkeypatch.setattr(dsa_cudnn_kernels, "fused_indexer_sparse_attn", attention)
        monkeypatch.setattr(dsa, "_run_sparse_attention", unexpected_fallback)

    adapter = model.linear_kv_up_proj
    hidden = torch.randn(8, 1, 6, dtype=torch.float64, requires_grad=True)
    cotangent = torch.randn_like(hidden)
    actual = model(hidden, None, packed_seq_params=_pack(hidden.device))[0]
    expected = _reference(model, hidden)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)
    for rows, active in ((slice(0, 3), 1), (slice(3, 8), 0)):
        params = (hidden, adapter.a, adapter.b)
        got = torch.autograd.grad(actual[rows], params, cotangent[rows], retain_graph=True)
        want = torch.autograd.grad(expected[rows], params, cotangent[rows], retain_graph=True)
        for grad, ref in zip(got, want):
            torch.testing.assert_close(grad, ref, atol=2e-7, rtol=2e-6)
        for grad in got[1:]:
            assert grad[active].count_nonzero() > 0
            assert grad[1 - active].count_nonzero() == 0


def test_reject_ambiguous_adapter_routes():
    model = _MLA(True)
    hidden = torch.randn(8, 1, 6)
    packed = _pack(hidden.device)
    with pytest.raises(ValueError, match="packed THD"):
        model(hidden, None)
    model.linear_kv_up_proj.absorbed_adapter_ids = torch.arange(8) % 2
    with pytest.raises(ValueError, match="one integer adapter ID"):
        model(hidden, None, packed_seq_params=packed)
    model.linear_kv_up_proj.absorbed_adapter_ids = torch.tensor([0, 1])
    model.core_attention.supports_absorbed_latent_output = False
    with pytest.raises(NotImplementedError, match="latent attention output"):
        model(hidden, None, packed_seq_params=packed)


def test_adapter_route_uses_padded_offsets_and_skips_empty_documents():
    model = _MLA(True)
    hidden = torch.randn(8, 1, 6)
    packed = _pack(hidden.device)
    offsets = torch.tensor([0, 4, 4, 7], dtype=torch.int32)
    packed.cu_seqlens_q_padded = offsets
    packed.cu_seqlens_kv_padded = offsets.clone()
    model.linear_kv_up_proj.absorbed_adapter_ids = torch.tensor([1, 1, 0])
    actual = model._packed_adapter_ids(hidden, packed)
    torch.testing.assert_close(actual, torch.tensor([1, 1, 1, 1, 0, 0, 0, 0]))
    packed.cu_seqlens_kv_padded[1] = 3
    with pytest.raises(RuntimeError, match="Mismatched Q and KV"):
        model._packed_adapter_ids(hidden, packed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Checkpointing needs CUDA RNG state")
def test_adapter_route_survives_selective_recompute():
    torch.manual_seed(9445)
    model = _MLA(True).cuda()
    model.recompute_up_proj = model.checkpoint_core_attention = True
    adapter = model.linear_kv_up_proj
    hidden = torch.randn(8, 1, 6, device="cuda", requires_grad=True)
    grad = torch.randn_like(hidden)
    params = (hidden, adapter.a, adapter.b)
    reference = torch.autograd.grad(_reference(model, hidden), params, grad)
    actual = model(hidden, None, packed_seq_params=_pack(hidden.device))[0]
    adapter.absorbed_adapter_ids.copy_(adapter.absorbed_adapter_ids.flip(0))
    actual.backward(grad)
    for param, ref in zip(params, reference):
        torch.testing.assert_close(param.grad, ref, atol=2e-6, rtol=2e-5)
