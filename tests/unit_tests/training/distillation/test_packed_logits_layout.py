# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Cached targets follow trusted producer indices, including old packed storage."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.context_parallel import ContextParallelBatch
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.training.distillation.packed import PackedLogitsLayout


def _batch(cp_size, *, sft):
    # Both samples retain eight original storage slots. SFT's existing padding
    # remains in those slots; the producer's newly inserted -1 rows are separate.
    physical = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)
    logical = torch.tensor([0, 3, 5, 9, 13], dtype=torch.int32) if sft else physical
    source = torch.arange(16).reshape(cp_size, -1)
    source = torch.cat((source, torch.full((cp_size, 4), -1)), dim=1)
    params = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=logical, cu_seqlens_kv=logical, tokens_per_sample=8
    )
    batch = ContextParallelBatch(
        boundary_layout="zigzag",
        batches_by_layout={"zigzag": {}},
        packed_seq_params_by_layout={"zigzag": params},
        source_token_indices={"zigzag": source},
        source_cu_seqlens=physical,
    )
    return batch, source


@pytest.mark.parametrize("cp_size", [1, 2])
@pytest.mark.parametrize("sft", [False, True])
@pytest.mark.parametrize("old_flattened_cache", [False, True])
def test_restore_and_select_preserve_sample_columns_and_original_padding(
    cp_size, sft, old_flattened_cache
):
    batch, source = _batch(cp_size, sft=sft)
    full = torch.arange(32).reshape(8, 2, 2)
    storage = full.transpose(0, 1).reshape(16, 1, 2)
    shards = [
        storage[row.clamp_min(0)].masked_fill((row < 0)[:, None, None], -99) for row in source
    ]
    for rank in range(cp_size):
        groups = SimpleNamespace(cp=SimpleNamespace(size=lambda: cp_size, rank=lambda: rank))
        adapter = PackedLogitsLayout.from_batch(batch, groups, batch_size=2, for_student=True)
        assert torch.equal(adapter.restore(shards), full)
        assert adapter.sample_boundaries().tolist() == [[0, 4, 8], [0, 4, 8]]
        assert torch.equal(adapter.local_indices, source[rank])
        cached = storage if old_flattened_cache else full
        selected = adapter.select(cached, fill_value=-99)
        assert torch.equal(selected, shards[rank])
        assert torch.equal(selected[source[rank] >= 0], storage[source[rank][source[rank] >= 0]])


def test_select_preserves_pinned_cpu_staging():
    if not torch.cuda.is_available():
        pytest.skip("Pinned-memory allocation requires the CUDA runtime")
    batch, source = _batch(2, sft=True)
    groups = SimpleNamespace(cp=SimpleNamespace(size=lambda: 2, rank=lambda: 1))
    adapter = PackedLogitsLayout.from_batch(batch, groups, batch_size=2, for_student=True)
    cache = torch.arange(32).reshape(16, 1, 2).pin_memory()
    selected = adapter.select(cache, fill_value=-7)
    assert selected.is_pinned()
    assert torch.equal(selected[source[1] >= 0], cache[source[1][source[1] >= 0]])
    assert (selected[source[1] < 0] == -7).all()


def test_evaluation_clears_mapping_without_reading_training_batch_geometry(monkeypatch):
    from megatron.training.distillation import loss, saver
    from megatron.training.distillation.legacy import utils

    capture = loss.StudentLogitsCapture()
    capture.set_packed_layout(object())
    monkeypatch.setattr(loss, "get_student_logits_capture", lambda: capture)
    monkeypatch.setattr(saver, "get_logits_saver", lambda: None)

    def unexpected_config():
        pytest.fail("Evaluation must not build a KD layout from training configuration")

    monkeypatch.setattr(utils, "get_run_config", unexpected_config)
    # Validation can use another microbatch size and has no training producer map.
    utils.prepare_cached_logits_batch(None, pg_collection=None, training=False)
    assert capture.pop_packed_layout() is None
