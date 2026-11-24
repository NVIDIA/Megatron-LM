# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Memoized GTP consume views.

Launch with ``torchrun --nproc-per-node=4 -m pytest``. A prefetched consume hands out the same
detached leaf for a gather-cache slot every step, built once per slot buffer. The gathers write
the slot in place, so the leaf must read each step's shards: here the shards change between
steps (as an optimizer step would), and every consume must read the new full weight. Training
an MXFP8 model with the memo and with it bypassed must give bit-identical losses.
"""

import pytest
import torch
import torch.distributed as dist

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
    GTP_CONFIG,
    wait_for_gtp_grad_reduction_on_current_stream,
    wrap_module_params_gtp,
)
from megatron.core.utils import is_te_min_version
from megatron.training.utils import get_device_arch_version
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _run_distributed,
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)
from tests.unit_tests.test_fp8_param import TestFP8Param as _FP8ParamHarness
from tests.unit_tests.test_fp8_param import fp8_available, reason_for_no_fp8
from tests.unit_tests.test_utilities import Utils

WORLD = 4
ROWS = 64
HIDDEN = 32


def _worker_memo(rank, world_size, port):
    group = dist.new_group(list(range(world_size)))
    saved_pad = GTP_CONFIG.pad_for_alignment
    GTP_CONFIG.pad_for_alignment = 0
    try:
        weights = []
        for name, rows in (("a", ROWS), ("b", 2 * ROWS), ("c", 3 * ROWS)):
            module = torch.nn.Module()
            module.weight = torch.nn.Parameter(
                torch.zeros(rows, HIDDEN, device="cuda", dtype=torch.bfloat16)
            )
            wrap_module_params_gtp(module, ["weight"], group)
            module.weight._debug_name = name
            weights.append(module.weight)
        leaves = {}
        for step in range(4):
            fulls = []
            for i, w in enumerate(weights):
                # The same full weight on every rank, new each step; each rank keeps its rows.
                full = torch.full(
                    (w.shape[0] * world_size, HIDDEN),
                    float(10 * step + i),
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                full += torch.arange(full.shape[0], device="cuda", dtype=torch.bfloat16)[:, None]
                with torch.no_grad():
                    w.copy_(full[rank * w.shape[0] : (rank + 1) * w.shape[0]])
                fulls.append(full)
            for i, (w, full) in enumerate(zip(weights, fulls)):
                out = w.all_gather_and_prefetch(fwd=True)
                assert torch.equal(out, full), f"step {step} weight {i} read stale data"
                if step >= 2 and i > 0:
                    # Prefetched from the second step on; its leaf is built once.
                    assert out is leaves[i], f"step {step} weight {i}: leaf rebuilt"
                leaves[i] = out
            wait_for_gtp_grad_reduction_on_current_stream()
            torch.cuda.synchronize()
    finally:
        GTP_CONFIG.pad_for_alignment = saved_pad
        gtp.reset_gtp_state()


def test_memoized_view_reads_each_steps_weights():
    """The same leaf comes back every step, and it reads that step's gathered weight."""
    _run_distributed(_worker_memo, WORLD)


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    get_device_arch_version() < 10, reason="MXFP8 is supported since Blackwell architecture"
)
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.skipif(not is_te_min_version("2.3.0.dev0"), reason="TE 2.3.0.dev0 is required")
def test_memoized_views_train_bit_identically():
    """MXFP8 training with the memo matches training with it bypassed, bit for bit."""
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks for GTP2 x DP2 and EP2 x EGTP2")
    kwargs = dict(
        tp_size=1,
        num_steps=4,
        global_batch_size=4,
        overlap_param_gather=True,
        overlap_grad_reduce=True,
        tensor_parallel_num_weight_shards=2,
        untie_embeddings_and_output_weights=True,
        num_experts=2,
        moe_grouped_gemm=True,
        expert_model_parallel_size=2,
        expert_tensor_parallel_num_weight_shards=2,
        moe_token_dispatcher_type="alltoall",
        moe_router_topk=1,
        moe_router_pre_softmax=True,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_ffn_hidden_size=128,
    )
    original = gtp.GTPShardedParam._consume_weights

    def unmemoized(self, buffers, tickets):
        return original(self, buffers, [None] * len(buffers))

    harness = _FP8ParamHarness()
    harness.setup_method(None)
    harness.micro_batch_size = 1
    patched = [gtp.GTPShardedParam, *gtp._GTP_NATIVE_FP8_SUBCLASSES.values()]
    try:
        loss_memo = harness._run_test_helper(recipe="mxfp8", fp8_param_gather=True, **kwargs)
        for cls in patched:
            cls._consume_weights = unmemoized
        loss_plain = harness._run_test_helper(recipe="mxfp8", fp8_param_gather=True, **kwargs)
    finally:
        for cls in [gtp.GTPShardedParam, *gtp._GTP_NATIVE_FP8_SUBCLASSES.values()]:
            cls._consume_weights = original
        harness.teardown_method(None)
        gtp.update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)

    assert torch.isfinite(loss_memo).all(), loss_memo
    assert torch.equal(loss_memo, loss_plain), (loss_memo, loss_plain)
