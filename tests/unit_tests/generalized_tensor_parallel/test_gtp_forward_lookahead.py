# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Forward-phase lookahead gathers (``begin_gtp_forward`` to the first output-layer consume).

Launch with ``torchrun --nproc-per-node=4 -m pytest``. A three-weight chain ``a -> b -> c`` is
consumed ``a, b, c, c`` per forward, so ``c``'s second consume is a re-consume no chain
neighbour prefetches (as a repeated MTP layer's) and gathers on demand. From the step after,
``c``'s first consume issues the gather of its second one consume ahead, and the second takes
it. Every consume reads the full weight bit for bit, and nothing is left in flight at the fence.
(The re-consumed weight is the chain's last, so it leaves no prefetch of a successor dangling
into the next step.)

Where ``c`` holds its forward cache slot alone (a shape no other weight gathers), the lookahead
gathers into that slot, so the tensor ``c``'s first consume returned (which a module may keep
for its backward) stays the only copy; where ``c`` shares its slot with ``a`` (the same shape
and buffer parity), it gathers into a transient buffer. With the option off, nothing is learned.
"""

import logging

import pytest
import torch
import torch.distributed as dist

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
    GTP_CONFIG,
    begin_gtp_forward,
    update_gtp_config,
    wait_for_gtp_grad_reduction_on_current_stream,
    wrap_module_params_gtp,
)
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _run_distributed,
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)

WORLD = 4
ROWS = 64
HIDDEN = 32


def _gtp_param(full: torch.Tensor, group, name: str):
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(full.clone())
    wrap_module_params_gtp(module, ["weight"], group)
    weight = module.weight
    weight._debug_name = name
    return weight


def _worker_lookahead(rank, world_size, port, c_rows, enabled):
    group = dist.new_group(list(range(world_size)))
    saved_pad = GTP_CONFIG.pad_for_alignment
    GTP_CONFIG.pad_for_alignment = 0
    update_gtp_config(forward_lookahead_gather=enabled)
    try:
        torch.manual_seed(0)
        fulls = [
            torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16)
            for rows in (ROWS, ROWS, c_rows)
        ]
        a, b, c = (_gtp_param(f, group, n) for f, n in zip(fulls, "abc"))
        order = [(a, fulls[0]), (b, fulls[1]), (c, fulls[2]), (c, fulls[2])]
        for step in range(4):
            begin_gtp_forward()
            for seq, (weight, full) in enumerate(order, start=1):
                if seq == 4:
                    # Learned from step 1's on-demand re-consume (links exist from its first
                    # consume), so from step 2 on c's first consume has issued it.
                    expect = enabled and step >= 1
                    assert (c._lookahead is not None) == expect, (step, c._lookahead)
                    if c._lookahead is not None:
                        assert c._lookahead[1] == 4
                out = weight.all_gather_and_prefetch(fwd=True)
                assert torch.equal(out, full), f"step {step} consume {seq} read stale data"
                if seq == 4 and enabled and step >= 1:
                    slot = gtp.get_global_GTP_cache().get(c._ag_ticket_fwd)
                    into_slot = out.data_ptr() == slot.data_ptr()
                    assert into_slot == (c_rows != ROWS), (c_rows, into_slot)
            assert c._lookahead is None, "the re-consume did not take its lookahead"
            wait_for_gtp_grad_reduction_on_current_stream()
            torch.cuda.synchronize()
            assert not gtp._GTP_LOOKAHEADS
        if enabled:
            assert [(i is c, t is c) for i, t in gtp._LOOKAHEAD_AT[3]] == [(True, True)]
        else:
            assert not gtp._LOOKAHEAD_AT
    finally:
        GTP_CONFIG.pad_for_alignment = saved_pad
        update_gtp_config(forward_lookahead_gather=False)
        gtp.reset_gtp_state()


@pytest.mark.parametrize("enabled", [True, False], ids=["on", "off"])
@pytest.mark.parametrize("c_rows", [ROWS, 2 * ROWS])
def test_reconsume_gathered_one_consume_ahead(c_rows, enabled):
    """The re-consume is gathered one consume ahead, into its own slot when it owns one."""
    _run_distributed(_worker_lookahead, WORLD, c_rows, enabled)


def _worker_idle_warning(rank, world_size, port, caplog, reconsume):
    """Chain ``a -> b`` consumed ``a, b`` (all prefetched) or ``a, b, b`` (a re-consume)."""
    group = dist.new_group(list(range(world_size)))
    update_gtp_config(forward_lookahead_gather=True)
    try:
        full = torch.randn(ROWS, HIDDEN, device="cuda", dtype=torch.bfloat16)
        a, b = (_gtp_param(full, group, n) for n in "ab")
        order = (a, b, b) if reconsume else (a, b)
        with caplog.at_level(logging.WARNING, logger=gtp.logger.name):
            for _ in range(3):
                begin_gtp_forward()
                for weight in order:
                    weight.all_gather_and_prefetch(fwd=True)
                wait_for_gtp_grad_reduction_on_current_stream()
        torch.cuda.synchronize()
        learned = bool(gtp._LOOKAHEAD_AT)
    finally:
        update_gtp_config(forward_lookahead_gather=False)
        gtp.reset_gtp_state()
    assert learned == reconsume
    warnings = caplog.text.count("gtp_remat_forward_lookahead_gather:")
    assert warnings == (rank == 0 and not reconsume), caplog.text


@pytest.mark.parametrize("reconsume", [True, False], ids=["reconsume", "prefetched"])
def test_warns_when_nothing_is_issued_ahead(caplog, reconsume):
    """Rank 0 warns once when two steps learn no lookahead (every gather is prefetched)."""
    _run_distributed(_worker_idle_warning, WORLD, caplog, reconsume)
