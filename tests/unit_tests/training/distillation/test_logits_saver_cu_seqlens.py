# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for LogitsSaverHooks' cu_seqlens capture/persist plumbing (CP+packing fix).

These construct a bare LogitsSaverHooks via __new__ (bypassing __init__, which
needs an initialized parallel_state) and drive its cu_seqlens-related methods
directly at cp_size=1 -- the actual per-document CP zigzag math is covered
separately in test_logits_utils_packing.py against slice_tensor_for_cp_rank/
reassemble_cp_sequence, which _gather_full_cp_microbatch simply delegates to.
"""

import io
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
from megatron.training.config import DataConfig
from megatron.training.datasets.sft_dataset import MockSFTDataset
from megatron.training.distillation.legacy import logits_saver
from megatron.training.distillation.legacy.logits_saver import LogitsSaverHooks
from megatron.training.distillation.legacy.utils import PackedLogitsLayout

zstandard = pytest.importorskip("zstandard")
pytestmark = pytest.mark.skip(reason="V2 dumping is disabled; teachers write V3 caches")


def _run_config_for(sft: bool):
    """A run config whose data section has the family of the run (what is_packed_sequence_run
    reads: the SFT family packs documents, plain GPT does not)."""
    dataset = GPTDatasetConfig(
        sequence_length=16,
        random_seed=1,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
    )
    dataset_type = MockSFTDataset if sft else MockGPTDataset
    return SimpleNamespace(data=DataConfig(dataset=dataset, dataset_type=dataset_type))


def _bare_saver(cp_size=1, tp_rank=0, tp_size=1, dp_rank=0, dp_size=1):
    saver = LogitsSaverHooks.__new__(LogitsSaverHooks)
    saver.tp_rank = tp_rank
    saver.tp_size = tp_size
    saver.cp_rank = 0
    saver.cp_size = cp_size
    saver.cp_layout = "zigzag"
    saver._logical_idm_cache = False
    saver.dp_rank = dp_rank
    saver.dp_size = dp_size
    saver._micro_batch_size = 1
    saver._save_dtype = torch.float16
    saver.k = 4
    saver.p = None
    saver.min_k = 1
    saver._accumulated_results = []
    saver._accumulated_cu_seqlens = []
    saver._pending_cu_seqlens = None
    saver._pending_packed_layout = None
    saver._accumulated_packed_layouts = []
    saver._pending_writes = OrderedDict()
    saver._topp_kept_counts = []
    return saver


def _patch_buffer_deps(monkeypatch, *, consumed_samples=0, num_microbatches=1):
    monkeypatch.setattr(logits_saver, "get_consumed_train_samples", lambda: consumed_samples)
    monkeypatch.setattr(logits_saver, "get_num_microbatches", lambda: num_microbatches)


def _decode_buffered_payload(saver):
    assert len(saver._pending_writes) == 1
    (data,) = saver._pending_writes.values()
    return torch.load(io.BytesIO(data), weights_only=True)


# ---------------------------------------------------------------------------
# set_current_cu_seqlens / _forward_hook accumulator bookkeeping
# ---------------------------------------------------------------------------


def test_set_current_cu_seqlens_stores_pending():
    saver = _bare_saver()
    cu_seqlens = torch.tensor([0, 8, 24])
    saver.set_current_cu_seqlens(cu_seqlens)
    assert saver._pending_cu_seqlens is cu_seqlens


def test_set_current_cu_seqlens_none_for_unpacked_runs():
    saver = _bare_saver()
    saver.set_current_cu_seqlens(torch.tensor([0, 24]))
    saver.set_current_cu_seqlens(None)
    assert saver._pending_cu_seqlens is None


# ---------------------------------------------------------------------------
# _gather_full_cp_microbatch: cp_size == 1 passthrough (no collective needed)
# ---------------------------------------------------------------------------


def test_gather_full_cp_microbatch_cp_size_one_passes_through_ignoring_cu_seqlens():
    saver = _bare_saver(cp_size=1)
    values = torch.randn(4, 1, 2)
    indices = torch.randint(0, 4, (4, 1, 2))
    cu_seqlens = torch.tensor([0, 4])

    out_values, out_indices = saver._gather_full_cp_microbatch(values, indices, cu_seqlens)
    assert out_values is values
    assert out_indices is indices


def test_idm_saver_restores_logical_tokens_and_discards_physical_padding(monkeypatch):
    saver = _bare_saver(cp_size=2)
    saver.cp_group = object()
    saver._cp_dst_rank_global = 0
    full = torch.arange(8).reshape(8, 1, 1)
    source_indices = torch.tensor([[0, -1, 3, 4, -1, -1], [1, 2, 5, 6, 7, -1]])
    layout = PackedLogitsLayout(source_indices, torch.tensor([0, 3, 8]), 8, 1)
    shards = [
        full[row.clamp_min(0)].masked_fill((row < 0).view(-1, 1, 1), 999) for row in source_indices
    ]

    def gather(tensor, output, **kwargs):
        for destination, value in zip(output, shards):
            destination.copy_(value)

    monkeypatch.setattr(logits_saver.dist, "gather", gather)
    values, indices = saver._gather_full_cp_microbatch(
        shards[0], shards[0], torch.tensor([[0, 4, 12]]), packed_layout=layout
    )
    assert torch.equal(values, full)
    assert torch.equal(indices, full)


# ---------------------------------------------------------------------------
# _save_accumulated_log_probs -> _buffer_iteration: cu_seqlens_padded persisted
# ---------------------------------------------------------------------------


def test_buffered_payload_includes_cu_seqlens_padded(monkeypatch):
    saver = _bare_saver(cp_size=1)
    _patch_buffer_deps(monkeypatch, num_microbatches=1)

    values = torch.randn(4, 1, 2)
    indices = torch.randint(0, 4, (4, 1, 2))
    cu_seqlens = torch.tensor([[0, 4]])
    saver._accumulated_results = [(values, indices)]
    saver._accumulated_cu_seqlens = [cu_seqlens]
    saver._accumulated_packed_layouts = [None]

    saver._save_accumulated_log_probs()

    payload = _decode_buffered_payload(saver)
    assert torch.equal(payload["cu_seqlens_padded"], cu_seqlens)


def test_buffered_payload_cu_seqlens_padded_none_for_unpacked_run(monkeypatch):
    saver = _bare_saver(cp_size=1)
    _patch_buffer_deps(monkeypatch, num_microbatches=1)

    values = torch.randn(4, 1, 2)
    indices = torch.randint(0, 4, (4, 1, 2))
    saver._accumulated_results = [(values, indices)]
    saver._accumulated_cu_seqlens = [None]
    saver._accumulated_packed_layouts = [None]

    saver._save_accumulated_log_probs()

    payload = _decode_buffered_payload(saver)
    assert payload["cu_seqlens_padded"] is None


def test_buffered_payload_pads_and_stacks_across_microbatches(monkeypatch):
    saver = _bare_saver(cp_size=1)
    _patch_buffer_deps(monkeypatch, num_microbatches=2)

    values = torch.randn(4, 1, 2)
    indices = torch.randint(0, 4, (4, 1, 2))
    # Two microbatches with different document counts -> different row widths.
    cu_a = torch.tensor([[0, 8, 24]])
    cu_b = torch.tensor([[0, 24]])
    saver._accumulated_results = [(values, indices), (values, indices)]
    saver._accumulated_cu_seqlens = [cu_a, cu_b]
    saver._accumulated_packed_layouts = [None, None]

    saver._save_accumulated_log_probs()

    payload = _decode_buffered_payload(saver)
    assert payload["cu_seqlens_padded"].tolist() == [[0, 8, 24], [0, 24, 24]]


def test_buffered_payload_rejects_mixed_none_and_present_cu_seqlens(monkeypatch):
    saver = _bare_saver(cp_size=1)
    _patch_buffer_deps(monkeypatch, num_microbatches=2)

    values = torch.randn(4, 1, 2)
    indices = torch.randint(0, 4, (4, 1, 2))
    saver._accumulated_results = [(values, indices), (values, indices)]
    saver._accumulated_cu_seqlens = [torch.tensor([[0, 4]]), None]
    saver._accumulated_packed_layouts = [None, None]

    with pytest.raises(RuntimeError, match="[Ss]ome but not all"):
        saver._save_accumulated_log_probs()


# ---------------------------------------------------------------------------
# __init__: dump-time CP-compatibility note for packed (--sft) sequences
# ---------------------------------------------------------------------------


def _patch_init_deps(monkeypatch, *, cp_size, sft):
    fake_ps = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_group=lambda: None,
        get_context_parallel_rank=lambda: 0,
        get_context_parallel_world_size=lambda: cp_size,
        get_context_parallel_group=lambda: None,
        get_data_parallel_rank=lambda: 0,
        get_data_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_src_rank=lambda: 0,
    )
    monkeypatch.setattr(logits_saver, "parallel_state", fake_ps)
    monkeypatch.setattr(logits_saver.dist, "get_global_rank", lambda group, rank: 0)

    args = SimpleNamespace(
        mtp_num_layers=0,
        micro_batch_size=1,
        global_batch_size=4,
        sft=sft,
        dataloader_inter_document_masking=False,
        freeze_all_layers=False,
    )
    cfg = SimpleNamespace(
        train=args,
        model=SimpleNamespace(transformer=SimpleNamespace(mtp_num_layers=0)),
        data=_run_config_for(sft).data,
    )
    monkeypatch.setattr(logits_saver, "get_run_config", lambda: cfg)
    monkeypatch.setattr(logits_saver, "compute_dataset_hash", lambda cfg: ("hash", {}))
    monkeypatch.setattr(logits_saver, "storage_makedirs", lambda *a, **k: None)


def test_init_prints_cp_compatibility_note_for_packed_cp_gt_1(tmp_path, monkeypatch):
    _patch_init_deps(monkeypatch, cp_size=4, sft=True)
    messages = []
    monkeypatch.setattr(logits_saver, "print_rank_last", messages.append)

    LogitsSaverHooks(save_dir=str(tmp_path), k=4)

    assert any("context-parallel size 4" in m for m in messages)


def test_init_no_note_when_cp_size_one(tmp_path, monkeypatch):
    _patch_init_deps(monkeypatch, cp_size=1, sft=True)
    messages = []
    monkeypatch.setattr(logits_saver, "print_rank_last", messages.append)

    LogitsSaverHooks(save_dir=str(tmp_path), k=4)

    assert not any("context-parallel" in m for m in messages)


def test_init_no_note_when_not_packed(tmp_path, monkeypatch):
    _patch_init_deps(monkeypatch, cp_size=4, sft=False)
    messages = []
    monkeypatch.setattr(logits_saver, "print_rank_last", messages.append)

    LogitsSaverHooks(save_dir=str(tmp_path), k=4)

    assert not any("context-parallel" in m for m in messages)
