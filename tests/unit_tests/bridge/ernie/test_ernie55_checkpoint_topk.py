# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Exercise per-forward metadata with overlapping microbatches and reentrant checkpoints."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.bridge.models.ernie.modeling_ernie55.checkpoint_topk import (
    checkpoint_selections,
    prepare_checkpoint_topk,
    replay_checkpoint_topk,
    select_for_checkpoint,
)
from megatron.core.activation_policy.recompute import recompute
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels as cudnn


def test_mtp_and_decoder_share_only_their_own_microbatch():
    pack = PackedSeqParams(qkv_format="thd", cu_seqlens_q=torch.tensor([0, 32]))
    other = PackedSeqParams(qkv_format="thd")
    batch = SimpleNamespace(packed_seq_params_by_layout={"zigzag": pack, "contiguous": other})
    decoder, mtp = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    mtp.weight = decoder.weight
    calls = [dict(packed_seq_params=pack, cp_batch=batch) for _ in range(2)]
    for index, call in enumerate(calls):
        prepare_checkpoint_topk(call)
        local = call["packed_seq_params"]
        layouts = call["cp_batch"].packed_seq_params_by_layout
        assert local is layouts["zigzag"] and local is not pack
        assert local.cu_seqlens_q is pack.cu_seqlens_q
        saved = checkpoint_selections(local)
        saved[decoder] = (index, "decoder")
        saved[mtp] = (index, "mtp")
        assert checkpoint_selections(layouts["contiguous"]) is saved
    assert checkpoint_selections(pack) is checkpoint_selections(other) is None
    assert batch.packed_seq_params_by_layout["zigzag"] is pack
    for index in (1, 0):
        saved = checkpoint_selections(calls[index]["packed_seq_params"])
        assert saved[mtp] == (index, "mtp")
        assert saved[decoder] == (index, "decoder")


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("method", ["uniform", "block"])
def test_checkpoint_replay_uses_the_right_selection(monkeypatch, enabled, method):
    events = []

    class Layer(torch.nn.Module):
        def forward(self, hidden_states, packed_seq_params=None, **kwargs):
            cache = checkpoint_selections(packed_seq_params)
            value = hidden_states.detach().clone()
            if cache is not None:
                if not torch.is_grad_enabled():
                    assert self not in cache
                    cache[self] = value
                elif self in cache:
                    torch.testing.assert_close(cache[self], value, rtol=0, atol=0)
                    events.append(self)
            return hidden_states * value

    def cpu_checkpoint(function, _config, _tp_group, *args, **kwargs):
        return checkpoint(function, *args, use_reentrant=True)

    monkeypatch.setattr(recompute, "precision_aware_checkpoint", cpu_checkpoint)
    stack = SimpleNamespace(
        config=SimpleNamespace(
            enable_mhc_connections=False,
            fp8=False,
            fp4=False,
            distribute_saved_activations=False,
            recompute_method=method,
            recompute_num_layers=1,
        ),
        pg_collection=SimpleNamespace(tp=None),
        num_layers_per_pipeline_rank=2,
        layers=[Layer(), Layer()],
    )
    pack = PackedSeqParams(qkv_format="thd")
    xs = [torch.tensor([a], requires_grad=True) for a in (2.0, 3.0)]
    outputs = []
    for x in xs:
        kwargs = {"packed_seq_params": pack}
        if enabled:
            prepare_checkpoint_topk(kwargs)
        outputs.append(
            recompute.checkpointed_forward(
                stack,
                x,
                attention_mask=None,
                context=None,
                context_mask=None,
                rotary_pos_emb=None,
                attention_bias=None,
                use_inner_quantization_context=False,
                **kwargs,
            )
        )
    for output in reversed(outputs):
        output.sum().backward()
    assert checkpoint_selections(pack) is None
    for x in xs:
        torch.testing.assert_close(x.grad, x.detach() ** 3)
    expected = 4 if method == "uniform" else 2
    assert len(events) == (expected if enabled else 0)


@pytest.mark.parametrize("weights_dtype", [torch.bfloat16, torch.float32])
def test_packed_selection_and_loss_replay(monkeypatch, weights_dtype):
    """Attention uses physical order. Replays must retain loss order and scale each VJP once."""
    config = SimpleNamespace(
        dsa_indexer_scoring_relu=True,
        dsa_indexer_topk_tie_break="small",
        calculate_per_token_loss=False,
        kv_lora_rank=512,
    )
    q = torch.zeros(2, 1, 1, 1, dtype=torch.bfloat16, requires_grad=True)
    k = torch.zeros(4, 1, 1, dtype=torch.bfloat16, requires_grad=True)
    w = torch.full((2, 1, 1), 1.0 + 2**-10, dtype=weights_dtype, requires_grad=True)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=4, max_seqlen_kv=4
    )
    lengths = torch.tensor([[2, 1]], dtype=torch.int32)
    loss_ids = torch.tensor([[[1, 0], [2, -1]]], dtype=torch.int32)
    scores = torch.tensor([[[3.0, 1.0], [2.0, torch.finfo(torch.float32).min]]])
    expected = torch.tensor([[[0, 1], [2, -1]]], dtype=torch.int32)
    scans = []

    def score(q_idx, k_idx, weights, width, **kwargs):
        scans.append(width)
        assert kwargs["key_positions"] is None
        assert kwargs["return_topk_scores"] and not kwargs["return_scores"]
        assert kwargs["topk_tie_break"] == 1 and kwargs["packed_cp_size"] == 2
        assert kwargs["packed_cu_seqlens_q"] is kwargs["packed_cu_seqlens_k"] is cu
        torch.testing.assert_close(weights, w.permute(1, 0, 2), rtol=0, atol=0)
        return loss_ids.clone(), lengths.clone(), scores.clone()

    def flash(query, key, ids, scale, d_v, attn_sink, topk_length):
        assert d_v == 512 and torch.equal(ids, expected[0])
        assert torch.equal(topk_length, lengths[0])
        return query, torch.ones(2, 1)

    def sparse_loss(**kwargs):
        assert torch.equal(kwargs["topk_indices_cmp"], loss_ids)
        assert torch.equal(kwargs["topk_length_cmp"], lengths)
        assert torch.equal(kwargs["indexer_score_payload"], scores)
        assert kwargs["loss_coeff"] == 0.005 and kwargs["tp_group"] is group
        assert kwargs["w_bsh"].dtype == weights_dtype
        return (
            torch.tensor(4.0),
            torch.ones_like(q),
            torch.full_like(k, 2),
            torch.full_like(w, 3, dtype=torch.bfloat16),
        )

    group = object()
    monkeypatch.setattr(cudnn, "_indexer_topk_bshd", score)
    monkeypatch.setattr(cudnn, "_dsa_fwd_flash_mla", flash)
    monkeypatch.setattr(cudnn, "_compute_sparse_indexer_loss_and_grads", sparse_loss)
    with torch.no_grad():
        ids, selection = select_for_checkpoint(
            config,
            q,
            k,
            w,
            2,
            torch.tensor([0, 0]),
            torch.tensor([2, 3]),
            packed_seq_params=packed,
            cp_size=2,
            use_local_indexer_varlen=True,
        )
    assert torch.equal(ids, expected)
    replay, loss = replay_checkpoint_topk(
        config,
        q,
        k,
        w,
        2,
        selection=selection,
        query=torch.zeros(2, 1, 1, 512),
        key=torch.zeros(4, 1, 1, 512),
        softmax_scale=1.0,
        loss_coeff=0.005,
        tp_group=group,
    )
    assert scans == [2] and torch.equal(replay, ids) and loss.item() == 4.0
    for scale in (torch.tensor(1.0 + 2**-10), torch.tensor(0.5)):
        gradients = torch.autograd.grad(loss, (q, k, w), scale, retain_graph=True)
        for value, tensor, grad in zip((1, 2, 3), (q, k, w), gradients, strict=True):
            torch.testing.assert_close(grad, torch.full_like(tensor, value) * scale, rtol=0, atol=0)


@pytest.mark.parametrize(
    "invalid", ["shape", "ids", "lengths", "scores", "device", "width", "heads"]
)
def test_checkpoint_rejects_incompatible_selection(monkeypatch, invalid):
    ids = torch.zeros(1, 2, 2, dtype=torch.int32)
    lengths = torch.ones(1, 2, dtype=torch.int32)
    scores = torch.ones_like(ids, dtype=torch.float32)
    if invalid == "shape":
        scores = scores[..., :1]
    elif invalid == "ids":
        ids = ids.long()
    elif invalid == "lengths":
        lengths = lengths.float()
    elif invalid == "scores":
        scores = scores.bfloat16()
    elif invalid == "device":
        scores = scores.to("meta")
    elif invalid == "heads":
        monkeypatch.setattr(cudnn, "_flash_mla_supports_head_count", lambda query: False)

    config = SimpleNamespace(kv_lora_rank=256 if invalid == "width" else 512)
    error = "Unsupported FlashMLA" if invalid in ("heads", "width") else "Stored indexer selection"
    q = torch.zeros(2, 1, 1, 1)
    k = torch.zeros(4, 1, 1)
    with pytest.raises(ValueError, match=error):
        replay_checkpoint_topk(
            config,
            q,
            k,
            q.squeeze(2),
            2,
            selection=(ids, lengths, scores),
            query=torch.zeros(2, 1, 1, 512),
            key=torch.zeros(4, 1, 1, 512),
            softmax_scale=1.0,
            loss_coeff=0.005,
            tp_group=None,
        )
