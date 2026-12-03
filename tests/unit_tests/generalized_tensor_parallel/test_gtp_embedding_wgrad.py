# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""``--gtp-remat-direct-embedding-wgrad``: the GTP embedding's table grad written straight into
its reduce-scatter send buffer.

The end-to-end cases launch with ``torchrun --nproc-per-node=4 -m pytest`` and train an MXFP8
GPT model with the dense embedding sharded GTP2 x DP2 and the symmetric-memory reduce-scatter,
with the flag on and off.
"""

import logging

import pytest
import torch

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp
from megatron.core.utils import is_te_min_version
from megatron.training.utils import get_device_arch_version
from tests.unit_tests.test_fp8_param import TestFP8Param as _FP8ParamHarness
from tests.unit_tests.test_fp8_param import fp8_available, reason_for_no_fp8
from tests.unit_tests.test_utilities import Utils

_FLAG = "gtp_remat_direct_embedding_wgrad"


def _flag_warnings(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and r.getMessage().startswith(f"{_FLAG}:")
    ]


def test_kernel_without_sm100_warns_and_builds_the_wgrad_with_aten(monkeypatch, caplog):
    monkeypatch.setattr(gtp, "_WARNED", set())
    monkeypatch.setattr(gtp, "_EMBEDDING_WGRAD_KERNEL", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    monkeypatch.setattr(gtp.GTP_CONFIG, "direct_embedding_wgrad", True)
    with caplog.at_level(logging.WARNING):
        assert gtp._embedding_wgrad_kernel() is None
        assert gtp._embedding_wgrad_kernel() is None
    assert len(_flag_warnings(caplog)) == 1


def test_a_step_without_a_kernel_write_warns_once(monkeypatch, caplog):
    monkeypatch.setattr(gtp, "_ENGAGED", set())
    monkeypatch.setattr(gtp, "_WARNED", set())
    monkeypatch.setattr(gtp.GTP_CONFIG, "direct_embedding_wgrad", True)
    with caplog.at_level(logging.WARNING):
        gtp._ENGAGED.add("direct_embedding_wgrad")
        gtp._check_engagement()
        assert not _flag_warnings(caplog), "the step used the kernel"
        gtp._check_engagement()
        gtp._check_engagement()
    assert len(_flag_warnings(caplog)) == 1


def _train(seq_length, **flags):
    harness = _FP8ParamHarness()
    harness.setup_method(None)
    harness.seq_length = seq_length
    harness.micro_batch_size = 1
    try:
        return harness._run_test_helper(
            recipe="mxfp8",
            fp8_param_gather=True,
            tp_size=1,
            num_steps=4,
            global_batch_size=8,
            overlap_param_gather=True,
            overlap_grad_reduce=True,
            tensor_parallel_num_weight_shards=2,
            untie_embeddings_and_output_weights=True,
            position_embedding_type="rope",
            grad_reduce_in_bf16=True,
            gtp_remat_nccl_ub=["rs"],
            **flags,
        )
    finally:
        harness.teardown_method(None)
        gtp.update_gtp_config(
            pad_for_alignment=16, calculate_per_token_loss=False, direct_embedding_wgrad=False
        )
        gtp._GTP_RS_GROUPS.clear()


def _e2e(test):
    """The 4-rank MXFP8 training marks."""
    for mark in (
        pytest.mark.skipif(not is_te_min_version("2.3.0.dev0"), reason="TE 2.3.0.dev0 is required"),
        pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8),
        pytest.mark.skipif(
            get_device_arch_version() < 10, reason="MXFP8 is supported since Blackwell architecture"
        ),
        pytest.mark.launch_on_gb200,
    ):
        test = mark(test)
    return test


@_e2e
def test_direct_embedding_wgrad_trains_identically(monkeypatch, caplog):
    """4096 tokens per lookup: every backward writes the table grad with the kernel, and training
    matches the ATen path bit for bit."""
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks")
    kernels = pytest.importorskip(
        "megatron.core.tensor_parallel.gtp_embedding_wgrad_kernel",
        reason="The embedding wgrad kernel needs nvidia-cutlass-dsl",
    )
    monkeypatch.setattr(gtp, "_WARNED", set())
    writes = []
    original = kernels.write_rows_

    def counting(*args):
        writes.append(True)
        return original(*args)

    monkeypatch.setattr(kernels, "write_rows_", counting)
    with caplog.at_level(logging.WARNING):
        on = _train(4096, **{_FLAG: True})
    assert len(writes) == 4, "one kernel write per step"
    messages = _flag_warnings(caplog)
    assert all(m.startswith(f"{_FLAG}: engaged") for m in messages), messages
    if torch.distributed.get_rank() == 0:
        assert messages, "rank 0 logs the engagement once"
    off = _train(4096)
    assert torch.isfinite(on).all(), on
    assert torch.equal(on, off), (on, off)


@_e2e
def test_short_lookups_fall_back_to_aten_with_one_warning(monkeypatch, caplog):
    """At most 3072 tokens per lookup ATen sums in another order, so the lookup takes ATen."""
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks")
    pytest.importorskip(
        "megatron.core.tensor_parallel.gtp_embedding_wgrad_kernel",
        reason="The embedding wgrad kernel needs nvidia-cutlass-dsl",
    )
    monkeypatch.setattr(gtp, "_WARNED", set())
    with caplog.at_level(logging.WARNING):
        on = _train(128, **{_FLAG: True})
    messages = _flag_warnings(caplog)
    if torch.distributed.get_rank() == 0:
        assert any("at most 3072 tokens" in m for m in messages), messages
        assert any("no embedding lookup" in m for m in messages), messages
    assert len(messages) == len(set(messages)), messages
    off = _train(128)
    assert torch.equal(on, off), (on, off)
