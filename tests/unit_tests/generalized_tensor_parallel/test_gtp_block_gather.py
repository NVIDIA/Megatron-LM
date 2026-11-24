# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Block-batched GTP weight prefetch: one all-gather per main-stack layer and process group.

Launch with ``torchrun --nproc-per-node=4 -m pytest``. The batched prefetch only regroups
collectives into buffers the per-weight prefetch already uses, so training must be
bit-identical with ``--gtp-remat-block-weight-gather`` on and off, and with
``--gtp-remat-block-entry-weight-gather`` issuing each layer's batch at the previous layer's
first consume (on layer-parity gather buffers). The model has same-shaped
weights in one layer (the attention projection and the shared-expert fc2), so the
buffer-sharing split is exercised; EGTP-sharded routed experts, so the fc1/fc2 partner batch
is too; and an MTP layer, whose forward re-consumes the embedding after layer 0 has run.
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
    mtp_num_layers=1,
    position_embedding_type="rope",  # MTP needs rope or none
)


def _run(harness, batches, entries, block_weight_gather, block_entry_weight_gather=False):
    """Train the harness model.

    Records (fwd, member names) of each batched prefetch in ``batches``, and (fwd, issuing
    weight, target weight) of each gather issued at a block entry in ``entries``.
    """
    original_batch = gtp.GTPShardedParam._all_gather_batch
    original_entry = gtp.GTPShardedParam._issue_block_entry_gather

    def recording_batch(self, members, fwd, nvtx_label=None):
        batches.append((fwd, [m._debug_name for m in members]))
        return original_batch(self, members, fwd, nvtx_label=nvtx_label)

    def recording_entry(self, fwd):
        handles = {id(w): w._prefetch_handle for w in gtp._GTP_PARAMS}
        original_entry(self, fwd)
        for w in gtp._GTP_PARAMS:
            if w._prefetch_handle is not None and w._prefetch_handle is not handles.get(id(w)):
                entries.append((fwd, self._debug_name, w._debug_name))

    # Native-FP8 GTP params use cached subclasses holding copies of GTPShardedParam's methods;
    # subclasses built later copy the patched one.
    patched = [gtp.GTPShardedParam, *gtp._GTP_NATIVE_FP8_SUBCLASSES.values()]
    for cls in patched:
        cls._all_gather_batch = recording_batch
        cls._issue_block_entry_gather = recording_entry
    try:
        return harness._run_test_helper(
            recipe="mxfp8",
            fp8_param_gather=True,
            gtp_remat_block_weight_gather=block_weight_gather,
            gtp_remat_block_entry_weight_gather=block_entry_weight_gather,
            **_COMMON,
        )
    finally:
        for cls in [gtp.GTPShardedParam, *gtp._GTP_NATIVE_FP8_SUBCLASSES.values()]:
            cls._all_gather_batch = original_batch
            cls._issue_block_entry_gather = original_entry
        gtp.update_gtp_config(block_weight_gather=False, block_entry_gather=False)


def test_main_stack_block():
    """Main-stack weights map to their layer; heads and MTP layers have no block."""
    assert gtp._main_stack_block("decoder.layers.3.mixer.in_proj.weight") == 3
    assert gtp._main_stack_block("module.decoder.layers.12.mlp.experts.linear_fc1.weight0") == 12
    assert gtp._main_stack_block("mtp.layers.0.transformer_layer.mlp.linear_fc1.weight") is None
    assert gtp._main_stack_block("output_layer.weight") is None
    assert gtp._main_stack_block("embedding.word_embeddings.weight") is None


@pytest.mark.parametrize("graphed", [True, False], ids=["graphed", "eager"])
def test_warns_without_eager_main_stack_weight(caplog, graphed):
    """With every main-stack layer CUDA-graphed nothing batches, and rank 0 warns (each flag)."""
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks")
    Utils.initialize_model_parallel()
    model = torch.nn.Module()
    model.decoder = torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList([torch.nn.Module()])
    mixer = model.decoder.layers[0].mixer = torch.nn.Linear(32, 64, bias=False, device="cuda")
    gtp.wrap_module_params_gtp(mixer, ["weight"], torch.distributed.new_group(list(range(4))))
    gtp.update_gtp_config(block_weight_gather=True, block_entry_gather=True)
    gtp.set_cuda_graph_modules(
        ["mamba"] if graphed else None, cuda_graph_impl="local" if graphed else "none"
    )
    try:
        with caplog.at_level(logging.WARNING, logger=gtp.logger.name):
            gtp.classify_gtp_chains(model)
    finally:
        gtp.update_gtp_config(block_weight_gather=False, block_entry_gather=False)
        gtp.set_cuda_graph_modules(None)
        gtp.reset_gtp_state()
        gtp._GTP_PARAMS.clear()
        Utils.destroy_model_parallel()
    assert (mixer.weight._gather_block is None) == graphed
    expected = graphed and torch.distributed.get_rank() == 0
    assert ("gtp_remat_block_weight_gather: no eager" in caplog.text) == expected, caplog.text
    assert ("gtp_remat_block_entry_weight_gather: no eager" in caplog.text) == expected


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    get_device_arch_version() < 10, reason="MXFP8 is supported since Blackwell architecture"
)
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.skipif(not is_te_min_version("2.3.0.dev0"), reason="TE 2.3.0.dev0 is required")
def test_block_batched_prefetch_is_bit_identical():
    """Batched and per-weight prefetch train identically; the batches cover fwd, bwd, experts."""
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks for GTP2 x DP2 and EP2 x EGTP2")

    harness = _FP8ParamHarness()
    harness.setup_method(None)
    harness.micro_batch_size = 1
    try:
        batches, unbatched, entries = [], [], []
        loss_batched = _run(harness, batches, entries, True)
        loss_per_weight = _run(harness, unbatched, entries, False)
    finally:
        harness.teardown_method(None)
        gtp.update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)

    assert not unbatched, f"batched prefetch issued with the flag off: {unbatched}"
    assert not entries, f"block-entry gather issued with its flag off: {entries}"
    assert torch.isfinite(loss_batched).all(), loss_batched
    assert torch.equal(loss_batched, loss_per_weight), (loss_batched, loss_per_weight)
    assert any(fwd for fwd, _ in batches), "no forward block batch was issued"
    assert any(not fwd for fwd, _ in batches), "no backward block batch was issued"
    assert any(
        any("linear_fc1" in n for n in names) and any("linear_fc2" in n for n in names)
        for _, names in batches
        if any(".experts." in n for n in names)
    ), f"no routed fc1+fc2 partner batch: {batches}"
    for _, names in batches:
        blocks = {gtp._main_stack_block(n) for n in names}
        assert len(blocks) == 1 and None not in blocks, f"batch spans blocks: {names}"


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    get_device_arch_version() < 10, reason="MXFP8 is supported since Blackwell architecture"
)
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.skipif(not is_te_min_version("2.3.0.dev0"), reason="TE 2.3.0.dev0 is required")
def test_block_entry_gather_is_bit_identical():
    """Issuing each layer's batch at the previous layer's entry trains identically.

    The four-layer model makes layer i+1's gather reuse layer i-1's parity buffers. The gathers
    issued at a layer's first consume target the next layer (forward and backward) and no other.
    """
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks for GTP2 x DP2 and EP2 x EGTP2")

    harness = _FP8ParamHarness()
    harness.setup_method(None)
    harness.micro_batch_size = 1
    try:
        batches, entries = [], []
        loss_entry = _run(harness, batches, entries, True, block_entry_weight_gather=True)
        loss_per_weight = _run(harness, [], [], False)
    finally:
        harness.teardown_method(None)
        gtp.update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)

    assert torch.isfinite(loss_entry).all(), loss_entry
    assert torch.equal(loss_entry, loss_per_weight), (loss_entry, loss_per_weight)
    assert any(fwd for fwd, _, _ in entries), "no forward block-entry gather was issued"
    assert any(not fwd for fwd, _, _ in entries), "no backward block-entry gather was issued"
    for fwd, issuer, target in entries:
        step = 1 if fwd else -1
        assert gtp._main_stack_block(target) == gtp._main_stack_block(issuer) + step, (
            fwd,
            issuer,
            target,
        )
