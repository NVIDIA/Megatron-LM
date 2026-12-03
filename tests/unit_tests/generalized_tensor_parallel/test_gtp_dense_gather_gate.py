# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Dense DP param all-gathers gated behind the latest routed-expert forward GTP gather.

Launch with ``torchrun --nproc-per-node=4 -m pytest``. The gate only orders collectives on
streams, so training must be bit-identical with
``--gtp-remat-dense-param-gather-after-expert-gather`` on and off. With the flag, dense bucket
groups' overlapped param all-gathers wait on a routed-expert forward gather's completion event;
expert groups never do, and recompute or backward gathers are never noted.
"""

import logging

import pytest
import torch

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

import megatron.core.distributed.param_and_grad_buffer as pgb
import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp
import megatron.core.utils as mcore_utils
from megatron.core.utils import is_te_min_version
from megatron.training.utils import get_device_arch_version
from tests.unit_tests.test_fp8_param import TestFP8Param as _FP8ParamHarness
from tests.unit_tests.test_fp8_param import fp8_available, reason_for_no_fp8
from tests.unit_tests.test_utilities import Utils

_COMMON = dict(
    tp_size=1,
    num_steps=4,
    global_batch_size=4,
    overlap_param_gather=True,
    overlap_grad_reduce=True,
    tensor_parallel_num_weight_shards=2,  # dense GTP 2
    untie_embeddings_and_output_weights=True,
    num_experts=2,
    moe_grouped_gemm=True,
    expert_model_parallel_size=2,
    expert_tensor_parallel_num_weight_shards=2,  # EGTP 2 under EP 2
    moe_token_dispatcher_type="alltoall",
    moe_router_topk=1,
    moe_router_pre_softmax=True,
    moe_router_load_balancing_type="none",
    moe_aux_loss_coeff=0.0,
    moe_ffn_hidden_size=128,
    moe_shared_expert_intermediate_size=128,
)


def _run(harness, notes, gates, flag):
    """Train the harness model; record noted gathers (routed?, fwd?) and gated bucket groups."""
    original_note = gtp.note_routed_forward_gather
    original_latest = pgb.latest_routed_forward_gather
    original_gather = gtp.GTPShardedParam._all_gather_weight

    current = {}

    def recording_gather(self, async_op, fwd, *args, **kwargs):
        current["param"] = (self.is_routed_expert, fwd, kwargs.get("recompute", False))
        try:
            return original_gather(self, async_op, fwd, *args, **kwargs)
        finally:
            current.pop("param", None)

    def recording_note(event):
        notes.append(current.get("param"))
        return original_note(event)

    def recording_latest():
        event = original_latest()
        gates.append(event is not None)
        return event

    patched = [gtp.GTPShardedParam, *gtp._GTP_NATIVE_FP8_SUBCLASSES.values()]
    for cls in patched:
        cls._all_gather_weight = recording_gather
    gtp.note_routed_forward_gather = recording_note
    pgb.latest_routed_forward_gather = recording_latest
    try:
        return harness._run_test_helper(
            recipe="mxfp8",
            fp8_param_gather=True,
            gtp_remat_dense_param_gather_after_expert_gather=flag,
            **_COMMON,
        )
    finally:
        for cls in [gtp.GTPShardedParam, *gtp._GTP_NATIVE_FP8_SUBCLASSES.values()]:
            cls._all_gather_weight = original_gather
        gtp.note_routed_forward_gather = original_note
        pgb.latest_routed_forward_gather = original_latest
        mcore_utils.reset_routed_forward_gather()


def test_note_and_latest():
    """The latest noted event is returned; reset forgets it."""
    mcore_utils.reset_routed_forward_gather()
    assert mcore_utils.latest_routed_forward_gather() is None
    if torch.cuda.is_available():
        first, second = torch.cuda.Event(), torch.cuda.Event()
        mcore_utils.note_routed_forward_gather(first)
        mcore_utils.note_routed_forward_gather(second)
        assert mcore_utils.latest_routed_forward_gather() is second
    mcore_utils.reset_routed_forward_gather()
    assert mcore_utils.latest_routed_forward_gather() is None


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    get_device_arch_version() < 10, reason="MXFP8 is supported since Blackwell architecture"
)
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.skipif(not is_te_min_version("2.3.0.dev0"), reason="TE 2.3.0.dev0 is required")
def test_gated_dense_param_gather_is_bit_identical(caplog):
    """Gated and ungated training match bit for bit; only routed forward gathers are noted and
    only dense bucket groups are gated, and rank 0 logs that the gate engaged."""
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks for GTP2 x DP2 and EP2 x EGTP2")

    harness = _FP8ParamHarness()
    harness.setup_method(None)
    harness.micro_batch_size = 1
    try:
        notes_on, gates_on, notes_off, gates_off = [], [], [], []
        with caplog.at_level(logging.WARNING, logger=pgb.logger.name):
            loss_gated = _run(harness, notes_on, gates_on, True)
        loss_ungated = _run(harness, notes_off, gates_off, False)
    finally:
        harness.teardown_method(None)
        gtp.update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)

    assert torch.isfinite(loss_gated).all(), loss_gated
    assert torch.equal(loss_gated, loss_ungated), (loss_gated, loss_ungated)
    assert notes_on, "no routed-expert forward gather was noted"
    for note in notes_on:
        if note is not None:  # None: noted from a batch or lookahead gather
            routed, fwd, recompute = note
            assert routed and fwd and not recompute, note
    assert any(gates_on), "no dense param all-gather waited on a routed-expert gather"
    assert not gates_off, "a param all-gather was gated with the flag off"
    expected = torch.distributed.get_rank() == 0
    engaged = "gtp_remat_dense_param_gather_after_expert_gather: dense" in caplog.text
    assert engaged == expected, caplog.text
