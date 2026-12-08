# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Saver/loader round trip of cached-logits payloads for vocabularies above 2**17."""

import io
from collections import OrderedDict

import pytest
import torch

from megatron.training.distillation import logits_saver
from megatron.training.distillation.cached_logits_loss import topk_kl_div
from megatron.training.distillation.logits_saver import LogitsSaverHooks
from megatron.training.distillation.utils import (
    CACHED_LOGITS_INDEX_SENTINEL,
    CACHED_LOGITS_LOGPROB_SENTINEL,
    decode_logprobs_payload,
    v2_pack_indices,
)

zstandard = pytest.importorskip("zstandard")


def _bare_saver(**attrs) -> LogitsSaverHooks:
    saver = object.__new__(LogitsSaverHooks)
    saver._pending_writes = OrderedDict()
    saver._topp_kept_counts = []
    for name, value in attrs.items():
        setattr(saver, name, value)
    return saver


@pytest.mark.parametrize("vocab_size", [32_000, 2**17, 151_936, 248_320, 262_144])
def test_buffered_payload_round_trips_through_decoder(monkeypatch, vocab_size):
    monkeypatch.setattr(logits_saver, "get_consumed_train_samples", lambda: 0)
    monkeypatch.setattr(logits_saver, "get_num_microbatches", lambda: 1)
    saver = _bare_saver(dp_size=1, _micro_batch_size=2)

    torch.manual_seed(0)
    values = torch.randn(5, 2, 8).half()
    indices = torch.randint(0, vocab_size, (5, 2, 8), dtype=torch.long)
    indices[0, 0, 0] = vocab_size - 1
    indices_low, high_bits = v2_pack_indices(indices)
    saver._buffer_iteration(values, indices_low, high_bits, None)

    (payload,) = saver._pending_writes.values()
    decoded_values, decoded_indices, cu_seqlens = decode_logprobs_payload(
        zstandard.ZstdCompressor(level=1).compress(payload)
    )
    assert torch.equal(decoded_values, values)
    assert torch.equal(decoded_indices, indices)
    assert cu_seqlens is None

    raw = torch.load(io.BytesIO(payload), weights_only=True)
    if vocab_size <= 2**17:
        # Vocabularies up to 2**17 keep the original 1-D bit_17 v2 payload keys.
        assert "bit_17" in raw and raw["bit_17"].ndim == 1 and "index_high_planes" not in raw
    else:
        # Older readers fail fast on the missing bit_17 key rather than truncating indices.
        expected_planes = (vocab_size - 1).bit_length() - 16
        assert "bit_17" not in raw and "index_high_bits" not in raw
        assert raw["index_high_planes"].shape == (expected_planes, (indices.numel() + 7) // 8)


def test_mixed_17bit_and_large_vocab_iterations_and_legacy_compat(monkeypatch):
    """Per-iteration adaptive packing preserves legacy bit_17 when max < 2**17."""
    monkeypatch.setattr(logits_saver, "get_num_microbatches", lambda: 1)
    saver = _bare_saver(dp_size=1, _micro_batch_size=1)
    compressor = zstandard.ZstdCompressor(level=1)

    values = torch.randn(2, 1, 4).half()
    low_iter = torch.tensor([[[0, 42, 65_536, 131_071]], [[1, 2, 3, -1]]], dtype=torch.long)
    high_iter = torch.tensor([[[0, 131_072, 248_319, -1]], [[5, 6, 7, 8]]], dtype=torch.long)

    monkeypatch.setattr(logits_saver, "get_consumed_train_samples", lambda: 0)
    saver._buffer_iteration(values, *v2_pack_indices(low_iter), None)
    monkeypatch.setattr(logits_saver, "get_consumed_train_samples", lambda: 1)
    saver._buffer_iteration(values, *v2_pack_indices(high_iter), None)

    p0, p1 = saver._pending_writes.values()
    raw0 = torch.load(io.BytesIO(p0), weights_only=True)
    raw1 = torch.load(io.BytesIO(p1), weights_only=True)
    assert "bit_17" in raw0 and "index_high_planes" not in raw0
    assert "bit_17" not in raw1 and raw1["index_high_planes"].ndim == 2

    _, dec0, _ = decode_logprobs_payload(compressor.compress(p0))
    _, dec1, _ = decode_logprobs_payload(compressor.compress(p1))
    assert dec0[0, 0].tolist() == [0, 42, 65_536, 131_071]
    assert dec1[0, 0, :3].tolist() == [0, 131_072, 248_319]

    # A future payload with > 8 planes must fail fast rather than overflowing uint8.
    buf = io.BytesIO()
    torch.save(
        {
            "values": values,
            "indices_low": raw1["indices_low"],
            "index_high_planes": torch.zeros((9, 1), dtype=torch.uint8),
            "format_version": 2,
        },
        buf,
    )
    with pytest.raises(ValueError, match="plane count"):
        decode_logprobs_payload(compressor.compress(buf.getvalue()))


@pytest.mark.parametrize("vocab_size", [151_936, 248_320, 262_144])
def test_process_single_microbatch_accepts_vocab_above_2_pow_17(vocab_size):
    saver = _bare_saver(tp_size=1, k=4, p=None, _save_dtype=torch.float16)
    logits = torch.randn(3, 1, vocab_size)
    logits[0, 0, vocab_size - 1] = 100.0

    values, indices = saver._process_single_microbatch(logits)

    assert indices[0, 0, 0].item() == vocab_size - 1
    expected = torch.topk(torch.log_softmax(logits.float(), dim=-1), 4, dim=-1)
    assert torch.equal(indices, expected.indices)
    torch.testing.assert_close(values, expected.values.half())


def test_topp_sentinel_round_trip_and_kl_for_large_vocab(monkeypatch):
    """Top-P sentinel (-1) does not survive packing, but value sentinel masks it cleanly."""
    monkeypatch.setattr(logits_saver, "get_consumed_train_samples", lambda: 0)
    monkeypatch.setattr(logits_saver, "get_num_microbatches", lambda: 1)

    vocab_size = 248_320
    saver = _bare_saver(
        tp_size=1,
        tp_rank=0,
        cp_size=1,
        cp_rank=0,
        dp_size=1,
        _micro_batch_size=1,
        k=4,
        p=0.5,
        min_k=1,
        _save_dtype=torch.float32,
    )
    teacher_logits = torch.full((2, 1, vocab_size), -10.0)
    teacher_logits[0, 0, vocab_size - 1] = 10.0
    teacher_logits[1, 0, 131_072] = 10.0

    values, indices = saver._process_single_microbatch(teacher_logits)
    assert (indices[..., 1:] == CACHED_LOGITS_INDEX_SENTINEL).all()
    assert (values[..., 1:] == CACHED_LOGITS_LOGPROB_SENTINEL).all()

    saver._accumulated_results = [(values, indices)]
    saver._accumulated_cu_seqlens = [None]
    saver._save_accumulated_log_probs()

    (payload,) = saver._pending_writes.values()
    decoded_values, decoded_indices, _ = decode_logprobs_payload(
        zstandard.ZstdCompressor(level=1).compress(payload)
    )
    assert decoded_indices[0, 0, 0].item() == vocab_size - 1
    assert decoded_indices[1, 0, 0].item() == 131_072

    student_logits = torch.zeros((2, 1, vocab_size))
    kl = topk_kl_div(
        student_logits,
        decoded_values,
        decoded_indices,
        tp_size=1,
        tp_rank=0,
        tp_group=None,
        add_ghost_token=True,
    )
    assert torch.isfinite(kl).all()
    assert (kl > 0).all()


@pytest.mark.parametrize("global_vocab_size", [248_320, 262_144, 2**24])
def test_compute_global_topk_preserves_exact_indices_up_to_2_pow_24(monkeypatch, global_vocab_size):
    """Ensure fp32 gather in _compute_global_topk keeps exact indices across TP shards."""
    local_vocab_size = global_vocab_size // 2
    saver = _bare_saver(tp_size=2, tp_rank=0, tp_group=None, _tp_dst_rank_global=0)

    rank0_logits = torch.tensor([[[1.0, 0.5]]])
    rank0_logprobs = torch.tensor([[[-2.0, -2.5]]])
    rank0_indices = torch.tensor([[[0, local_vocab_size - 1]]], dtype=torch.long)

    rank1_logits = torch.tensor([[[5.0, 4.0]]])
    rank1_logprobs = torch.tensor([[[-0.5, -1.0]]])
    rank1_global_indices = torch.tensor(
        [[[global_vocab_size - 1, global_vocab_size - 2]]], dtype=torch.long
    )
    rank1_combined = torch.stack(
        [rank1_logits, rank1_logprobs, rank1_global_indices.float()], dim=-1
    )

    def _fake_gather(tensor, gather_list, dst, group):
        del dst, group
        gather_list[0].copy_(tensor)
        gather_list[1].copy_(rank1_combined)

    monkeypatch.setattr(logits_saver.dist, "gather", _fake_gather)
    _, topk_indices = saver._compute_global_topk(
        rank0_logits, rank0_logprobs, rank0_indices, k=2, local_vocab_size=local_vocab_size
    )
    assert topk_indices.tolist() == [[[global_vocab_size - 1, global_vocab_size - 2]]]


def test_process_single_microbatch_rejects_vocab_above_2_pow_24():
    saver = _bare_saver(tp_size=2, k=4, p=None, _save_dtype=torch.float16)
    logits = torch.empty((1, 1, 2**23 + 1), device="meta")
    with pytest.raises(ValueError, match="24 bits"):
        saver._process_single_microbatch(logits)
