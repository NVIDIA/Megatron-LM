# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MCORE_DSV4_WQA_DGRAD_ACCUMULATE (deepseek_v4_hybrid_attention.py, te_dgrad_accumulate) against
the default path.

DSv4 attention's input (the normalized hidden states) is read by the Q down-projection wq_a, by
the KV projection (over [halo rows; hidden rows] under CP) and, in Full layers, by the CSA2
compressor; autograd adds wq_a's dgrad to the other readers' gradient sum. With the switch the
other readers read the hidden states through te_dgrad_accumulate's routing node, which hands
their sum to wq_a's backward, and wq_a's dgrad GEMM accumulates into it. Checked on chained V4.1
TransformerLayers (TE RMSNorm + DSv4 attention with the CSA2 core: Full, index source, SWA, Full
candidate source, Reindex and Reuse layers; TE linears with FP32 main_grad) on packed documents
that cross the CP cuts, with padding rows inside the halos, under CP 1, 2 and 4, MXFP8 and BF16,
compress ratios 1 and 2, with the halo switches (MCORE_DSV4_CP_HALO_ASYNC,
MCORE_DSV4_CP_HALO_KV_BUFFER with MCORE_DSV4_CP_SHARED_ROPE_POSITIONS),
MCORE_DSV4_WQB_WGRAD_OVERLAP (te_wgrad_overlap's wrapper of the same general_gemm) and the
measured config's CSA2 switches off and on, and mla_up_proj recompute: outputs, indexer losses,
every parameter gradient and main_grad and the input gradient match the switch off bit for bit,
eagerly and captured in one CUDA graph (as ``--cuda-graph-impl full_iteration``), while every
layer's wq_a accumulates its dgrad once.

Run with 2 ranks per node (CP1 as two data-parallel ranks, CP2); the CP4 cases need 4.
"""

import importlib

import pytest
import torch

from megatron.core.extensions import te_dgrad_accumulate
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.experimental_attention_variant import (
    deepseek_v4_hybrid_attention as attention,
)
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_copy_nodes import (
    _all_ranks_ok,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_early_compressor import (
    _RATIOS,
    _mismatches,
    _require_kernels,
    _set_csa2,
    _set_halo,
    _stack_case,
    _unstable,
)


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    """This switch and the wq_b wgrad overlap off unless a case turns them on (also when
    exported); TE's general_gemm restored afterwards; the compiled packed-layout helpers isolated
    between cases (as test_dsv4_packed_cp)."""
    monkeypatch.setattr(attention, "_WQA_DGRAD_ACCUMULATE", False)
    monkeypatch.setattr(attention, "_WQB_WGRAD_OVERLAP", False)
    linear_module = importlib.import_module(te_dgrad_accumulate._TE_LINEAR_MODULE)
    monkeypatch.setattr(linear_module, "general_gemm", linear_module.general_gemm)
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def test_switch_is_off_by_default(monkeypatch):
    """Unset, the switch keeps the default path; it parses like every MCORE_* switch."""
    from megatron.core.env_flags import env_flag

    monkeypatch.delenv("MCORE_DSV4_WQA_DGRAD_ACCUMULATE", raising=False)
    assert env_flag("MCORE_DSV4_WQA_DGRAD_ACCUMULATE", False) is False
    monkeypatch.setenv("MCORE_DSV4_WQA_DGRAD_ACCUMULATE", "1")
    assert env_flag("MCORE_DSV4_WQA_DGRAD_ACCUMULATE", False) is True


class _Switch:
    """Turns the switch on and off between runs of one built stack. The layers were built with
    the switch on, so TE's general_gemm is te_dgrad_accumulate's wrapper (over te_wgrad_overlap's
    when wq_b's overlap is on); off runs also take the wrapper out, so they run exactly the
    default path."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.module = importlib.import_module(te_dgrad_accumulate._TE_LINEAR_MODULE)
        self.wrapped = self.module.general_gemm
        assert getattr(self.wrapped, te_dgrad_accumulate._WRAPPER_ATTR, False)
        self.inner = self.wrapped.__wrapped__

    def __call__(self, on):
        self.monkeypatch.setattr(attention, "_WQA_DGRAD_ACCUMULATE", on)
        self.module.general_gemm = self.wrapped if on else self.inner


def _build(monkeypatch, groups, *, ratio, mxfp8, recompute=False, wqb_overlap=False):
    """The chained layers of test_csa2_early_compressor, built with the switch on (so that wq_a
    is opted in) and wq_b's wgrad overlap as given; returns ``run`` and the switch."""
    monkeypatch.setattr(attention, "_WQA_DGRAD_ACCUMULATE", True)
    monkeypatch.setattr(attention, "_WQB_WGRAD_OVERLAP", wqb_overlap)
    run = _stack_case(monkeypatch, groups, ratio=ratio, mxfp8=mxfp8, recompute=recompute)
    return run, _Switch(monkeypatch)


def _counted(run, sync=True):
    """``run`` with the routes, accumulations and fallbacks it made."""
    before = dict(te_dgrad_accumulate.STATS)
    result = run(sync=sync)
    counts = {k: te_dgrad_accumulate.STATS[k] - before[k] for k in before}
    return result, counts


def _expected(on):
    layers = len(_RATIOS)
    return {
        "routed": layers if on else 0,
        "accumulated": layers if on else 0,
        "returned": 0,
        "added": 0,
    }


@pytest.mark.parametrize(
    "cp_size,ratio,mxfp8,halo,measured,recompute,wqb_overlap",
    [
        (1, 1, True, "plain", True, False, True),
        (1, 2, False, "plain", False, False, False),
        (2, 1, True, "plain", False, False, False),
        (2, 1, True, "async+buffer", True, False, True),
        (2, 1, True, "async+buffer", True, False, False),
        (2, 2, False, "async", True, False, True),
        (2, 1, True, "buffer", True, False, True),
        (2, 1, False, "async", True, False, False),
        (2, 1, False, "async+buffer", True, True, True),
        (4, 1, True, "async+buffer", True, False, True),
        (4, 2, True, "plain", False, False, False),
        (4, 1, False, "async", True, False, True),
        (4, 2, True, "async+buffer", True, False, True),
    ],
    ids=[
        "cp1-r1-mxfp8-measured-wqb",
        "cp1-r2-bf16-default",
        "cp2-r1-mxfp8-plain-default",
        "cp2-r1-mxfp8-async+buffer-measured-wqb",
        "cp2-r1-mxfp8-async+buffer-measured",
        "cp2-r2-bf16-async-measured-wqb",
        "cp2-r1-mxfp8-buffer-measured-wqb",
        "cp2-r1-bf16-async-measured",
        "cp2-r1-bf16-async+buffer-measured-recompute-wqb",
        "cp4-r1-mxfp8-async+buffer-measured-wqb",
        "cp4-r2-mxfp8-plain-default",
        "cp4-r1-bf16-async-measured-wqb",
        "cp4-r2-mxfp8-async+buffer-measured-wqb",
    ],
)
def test_stack_bit_identical(
    monkeypatch, cp_size, ratio, mxfp8, halo, measured, recompute, wqb_overlap
):
    """Chained V4.1 TransformerLayers, the switch off (twice) and on (twice): the same outputs,
    indexer losses and gradients, bit for bit; on, each layer's wq_a accumulates once."""
    _require_kernels()
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        _set_halo(monkeypatch, halo)
        _set_csa2(monkeypatch, measured)
        run, switch = _build(
            monkeypatch,
            groups,
            ratio=ratio,
            mxfp8=mxfp8,
            recompute=recompute,
            wqb_overlap=wqb_overlap,
        )
        results, counts = {}, {}
        for name in ("off", "off again", "on", "on again"):
            switch(name.startswith("on"))
            results[name], counts[name] = _counted(run)
        switch(False)
        reference = results.pop("off")
        unstable = _unstable(reference, results["off again"])
        bad = []
        for name, result in results.items():
            bad += _mismatches(name, result, reference, unstable)
        for name, got in counts.items():
            if got != _expected(name.startswith("on")):
                bad.append(f"{name}: {got}, expected {_expected(name.startswith('on'))}")
        rank = torch.distributed.get_rank()
        print(
            f"rank {rank}: gradients not reproducible with the switches fixed: {sorted(unstable)}"
        )
        assert _all_ranks_ok(not bad), f"rank {rank}: {bad}"
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "cp_size,halo,measured,wqb_overlap",
    [
        (1, "plain", True, True),
        (2, "async+buffer", True, True),
        (2, "plain", False, False),
        (4, "async+buffer", True, True),
    ],
    ids=[
        "cp1-measured-wqb",
        "cp2-async+buffer-measured-wqb",
        "cp2-plain-default",
        "cp4-async+buffer-measured-wqb",
    ],
)
def test_stack_captures_in_one_cuda_graph(monkeypatch, cp_size, halo, measured, wqb_overlap):
    """With the switch on, the stack's forward and backward capture in one CUDA graph (as with
    ``--cuda-graph-impl full_iteration``: thread-local capture mode, the halo SendRecvs inside)
    and the replays reproduce the eager run with the switch off, bit for bit."""
    _require_kernels()
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        _set_halo(monkeypatch, halo)
        _set_csa2(monkeypatch, measured)
        run, switch = _build(monkeypatch, groups, ratio=1, mxfp8=True, wqb_overlap=wqb_overlap)
        switch(False)
        reference, again = run(), run()
        unstable = _unstable(reference, again)
        switch(True)
        eager, eager_counts = _counted(run)  # also the eager warm-up of the switch's path
        torch.distributed.barrier()
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        # Thread-local capture mode, as the full-iteration graph uses: NCCL's watchdog thread
        # queries events while the halo SendRecvs are captured.
        with (
            torch.cuda.stream(stream),
            torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"),
        ):
            captured, capture_counts = _counted(run, sync=False)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        bad = _mismatches("eager on", eager, reference, unstable)
        for name, got in (("eager on", eager_counts), ("capture", capture_counts)):
            if got != _expected(True):
                bad.append(f"{name}: {got}, expected {_expected(True)}")
        for index in range(2):
            graph.replay()
            torch.cuda.synchronize()
            replay = (
                [t.clone() for t in captured[0]],
                {k: g.clone() for k, g in captured[1].items()},
            )
            bad += _mismatches(f"replay {index}", replay, reference, unstable)
        del graph, captured
        switch(False)
        assert _all_ranks_ok(not bad), f"rank {torch.distributed.get_rank()}: {bad}"
    finally:
        Utils.destroy_model_parallel()
