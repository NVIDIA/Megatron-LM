# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MCORE_CSA2_DEFER_KV_GATHER_WAIT and MCORE_CSA2_EARLY_KV_REDUCE_SCATTER
(csa_utils/csa2_kv_gather.py) against the default path.

Under CP a CSA2 KV source all-gathers the indexer keys and then the global KV, and its backward
reduce-scatters their gradients. With MCORE_CSA2_DEFER_KV_GATHER_WAIT the forward joins the global
KV's gather after the indexer instead of before it; with MCORE_CSA2_EARLY_KV_REDUCE_SCATTER (which
implies it) the backward also launches the global KV's reduce-scatter asynchronously before the
indexer's projection backward and waits for it at its consumer. The same collectives carry the same
tensors in the same order and the kernels read the same values, so every output, indexer loss and
gradient must match the default bit for bit. Checked on 2 and 4 ranks:

* chained V4.1 TransformerLayers (TE RMSNorm + DSv4 attention with the CSA2 core: Full, Reindex,
  SWA, Full candidate source, Reindex and Reuse layers; test_csa2_copy_nodes' stack) on packed
  input crossing every CP cut, ratio 1 and 2, MXFP8 and BF16, with the CP halo switches
  (MCORE_DSV4_CP_HALO_ASYNC and friends), the measured CSA2 switches, MCORE_CSA2_SHARED_KV and the
  copy-kernel switches (MCORE_CSA2_COPY_KERNELS, MCORE_CSA2_FUSED_GROUP_MASKS) off and on: outputs,
  indexer losses, parameter gradients, main_grads and the input gradient, eagerly and replayed from
  one CUDA graph;
* the CSA2-only CP2 stack of test_csa2 (Full, Reindex, SWA, Reuse layers, candidates at ratio 1):
  every FlashMLA forward and cuDNN backward call receives bit-identical inputs;
* the order: the global KV's join comes after its layer's indexer call in the forward; with
  MCORE_CSA2_EARLY_KV_REDUCE_SCATTER its reduce-scatter is launched before the indexer query's
  backward and waited for after the indexer keys' reduce-scatter.

Run with 4 ranks per node (the CP2 cases use the first 2 ranks' groups; CP4 needs 4).
"""

import pytest
import torch

from megatron.core.env_flags import env_flag
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import mappings
from megatron.core.transformer.experimental_attention_variant import csa2
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    csa2_candidates,
    csa2_context_parallel,
    csa2_early_compressor,
    csa2_kv_gather,
    thd_utils,
)
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossAutoScaler
from tests.unit_tests.determinism.kernels.harness import bytes_equal
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.experimental_attention_variant import test_csa2 as csa2_tests
from tests.unit_tests.transformer.experimental_attention_variant import (
    test_csa2_copy_nodes as stack_tests,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and NCCL")

# (MCORE_CSA2_DEFER_KV_GATHER_WAIT, MCORE_CSA2_EARLY_KV_REDUCE_SCATTER)
MODES = {"off": (False, False), "defer": (True, False), "early": (False, True)}


def _set_mode(monkeypatch, name):
    defer, early = MODES[name.split()[0]]
    monkeypatch.setattr(csa2_kv_gather, "DEFER_KV_GATHER_WAIT", defer)
    monkeypatch.setattr(csa2_kv_gather, "EARLY_KV_REDUCE_SCATTER", early)


def _set_copy_kernels(monkeypatch, on):
    """MCORE_CSA2_COPY_KERNELS and MCORE_CSA2_FUSED_GROUP_MASKS (each imported by name into the
    modules listed, as their own tests set them)."""
    for module in (thd_utils, csa2, csa2_candidates):
        monkeypatch.setattr(module, "COPY_KERNELS", on)
    for module in (thd_utils, csa2, csa2_context_parallel):
        monkeypatch.setattr(module, "FUSED_GROUP_MASKS", on)


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    """Both switches and the copy-kernel switches off (also when exported) and a unit loss scale."""
    _set_mode(monkeypatch, "off")
    _set_copy_kernels(monkeypatch, False)
    # MCORE_CSA2_EARLY_COMPRESSOR changes the order checked here (test_csa2_early_compressor).
    monkeypatch.setattr(csa2_early_compressor, "EARLY_COMPRESSOR", False)
    monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0))


def test_switches_are_off_by_default(monkeypatch):
    """Unset, both switches keep the default path; they parse like every MCORE_* switch."""
    for name in ("MCORE_CSA2_DEFER_KV_GATHER_WAIT", "MCORE_CSA2_EARLY_KV_REDUCE_SCATTER"):
        monkeypatch.delenv(name, raising=False)
        assert env_flag(name, False) is False
        monkeypatch.setenv(name, "1")
        assert env_flag(name, False) is True


@pytest.mark.parametrize("mode", list(MODES))
def test_defers_only_index_sources(monkeypatch, mode):
    """Either switch defers the join of a KV source that also selects (the indexer is the work the
    gather then overlaps); a KV source without an indexer keeps the default path."""
    _set_mode(monkeypatch, mode)
    assert csa2_kv_gather.defers_kv_gather(True) is (mode != "off")
    assert csa2_kv_gather.defers_kv_gather(False) is False


# ---- chained V4.1 TransformerLayers under CP (test_csa2_copy_nodes' stack) -----------------------

# cp size, ratio, MXFP8, CP halo switches, measured CSA2 switches, shared KV, copy-kernel switches
CASES = {
    "cp2-r1-async+buffer": (2, 1, True, "async+buffer", True, True, False),
    "cp2-r2-async+buffer-noshkv": (2, 2, True, "async+buffer", True, False, False),
    "cp2-r1-bf16-default": (2, 1, False, "plain", False, False, False),
    "cp2-r2-copy-kernels": (2, 2, True, "plain", True, True, True),
    "cp4-r1-async+buffer-copy-kernels": (4, 1, True, "async+buffer", True, True, True),
    "cp4-r2-buffer-noshkv": (4, 2, True, "buffer", True, False, False),
    "cp4-r2-async+buffer": (4, 2, True, "async+buffer", True, True, False),
}


def _configure(monkeypatch, groups, case):
    """Set a case's switches and build its stack; return ``run``."""
    cp_size, ratio, mxfp8, halo, measured, shared_kv, copy_kernels = CASES[case]
    stack_tests._set_halo(monkeypatch, halo)
    stack_tests._set_csa2(monkeypatch, measured)
    monkeypatch.setattr(csa2, "SHARED_KV", shared_kv)
    _set_copy_kernels(monkeypatch, copy_kernels)
    return stack_tests._stack_case(monkeypatch, groups, ratio=ratio, mxfp8=mxfp8)


def _count_paths(monkeypatch):
    """Count the deferred joins and the gathers launched without an autograd node."""
    counts = {"joins": 0, "launched": 0}
    join, launched = csa2_kv_gather.join_shared_kv, csa2_kv_gather._LaunchedGather.__init__

    def counting_join(*args, **kwargs):
        counts["joins"] += 1
        return join(*args, **kwargs)

    def counting_launch(self, *args, **kwargs):
        counts["launched"] += 1
        return launched(self, *args, **kwargs)

    monkeypatch.setattr(csa2_kv_gather, "join_shared_kv", counting_join)
    monkeypatch.setattr(csa2_kv_gather._LaunchedGather, "__init__", counting_launch)
    return counts


@pytest.mark.parametrize("case", list(CASES))
def test_stack_bit_identical(monkeypatch, case):
    """The stack with both switches off (twice), MCORE_CSA2_DEFER_KV_GATHER_WAIT and
    MCORE_CSA2_EARLY_KV_REDUCE_SCATTER: the same outputs, indexer losses and gradients; the
    deferred path runs in both KV sources (and launches its gather without a node with the
    second switch)."""
    stack_tests._require_kernels()
    cp_size = CASES[case][0]
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        run = _configure(monkeypatch, groups, case)
        counts = _count_paths(monkeypatch)
        results, paths = {}, {}
        for name in ("off", "off again", "defer", "early", "early again"):
            _set_mode(monkeypatch, name)
            counts.update(joins=0, launched=0)
            results[name] = run()
            paths[name] = dict(counts)
        reference = results.pop("off")
        unstable = stack_tests._unstable(reference, results["off again"])
        bad = []
        for name, result in results.items():
            bad += stack_tests._mismatches(name, result, reference, unstable)
        kv_sources = len(stack_tests._KV_SOURCES)
        expected = {
            "off again": {"joins": 0, "launched": 0},
            "defer": {"joins": kv_sources, "launched": 0},
            "early": {"joins": kv_sources, "launched": kv_sources},
            "early again": {"joins": kv_sources, "launched": kv_sources},
        }
        bad += [f"{n}: paths {paths[n]}" for n, want in expected.items() if paths[n] != want]
        rank = groups.cp.rank()
        print(
            f"rank {rank}: gradients not reproducible with the switches fixed: {sorted(unstable)}"
        )
        assert stack_tests._all_ranks_ok(not bad), f"rank {rank}: {bad}"
    finally:
        Utils.destroy_model_parallel()


class _Mark(torch.autograd.Function):
    """A copy that logs its backward, to observe autograd's execution order."""

    @staticmethod
    def forward(ctx, x, log, name):
        ctx.log, ctx.name = log, name
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        ctx.log.append(f"{ctx.name} bwd")
        return grad, None, None


def _record_order(monkeypatch, log):
    """Log the CSA2 gathers' joins, the reduce-scatters, the indexer calls and the backward of the
    indexer queries, with the CSA2 layer they belong to."""
    current = {"layer": None}
    shared = csa2.CompressedSparseAttention2._shared_global_attention

    def tracked_shared(self, *args, **kwargs):
        current["layer"] = self.layer_idx
        try:
            return shared(self, *args, **kwargs)
        finally:
            current["layer"] = None

    wait = mappings._AsyncCollectiveHandle.wait

    def logged_wait(self):
        if self.work is not None and self.tensor is not None and self.tensor.ndim == 3:
            gathered = self.tensor.shape[0] > self._input_buffer.shape[0]
            log.append(f"{'ag-wait' if gathered else 'rs-wait'} {self.tensor.shape[-1]}")
        return wait(self)

    launched_wait = csa2_kv_gather._LaunchedGather.wait

    def logged_launched_wait(self):
        log.append(f"ag-wait {self.output.shape[-1]}")
        return launched_wait(self)

    reduce_scatter = mappings._reduce_scatter_along_first_dim

    def logged_reduce_scatter(input_, *args, **kwargs):
        if input_.ndim == 3:
            log.append(f"rs {input_.shape[-1]}")
        return reduce_scatter(input_, *args, **kwargs)

    async_reduce_scatter = csa2_kv_gather.async_reduce_scatter_along_first_dim

    def logged_async_reduce_scatter(input_, *args, **kwargs):
        log.append(f"rs-async {input_.shape[-1]}")
        return async_reduce_scatter(input_, *args, **kwargs)

    forward_with_scores = csa2.CSA2Indexer.forward_with_scores

    def logged_forward(self, *args, **kwargs):
        log.append(f"indexer {current['layer']}")
        return forward_with_scores(self, *args, **kwargs)

    project = csa2.CSA2Indexer._project_inputs

    def marked_project(self, *args, **kwargs):
        q, k, weights = project(self, *args, **kwargs)
        if torch.is_grad_enabled() and q.requires_grad:
            q = _Mark.apply(q, log, f"q{current['layer']}")
        return q, k, weights

    monkeypatch.setattr(csa2.CompressedSparseAttention2, "_shared_global_attention", tracked_shared)
    monkeypatch.setattr(mappings._AsyncCollectiveHandle, "wait", logged_wait)
    monkeypatch.setattr(csa2_kv_gather._LaunchedGather, "wait", logged_launched_wait)
    monkeypatch.setattr(mappings, "_reduce_scatter_along_first_dim", logged_reduce_scatter)
    monkeypatch.setattr(
        csa2_kv_gather, "async_reduce_scatter_along_first_dim", logged_async_reduce_scatter
    )
    monkeypatch.setattr(csa2.CSA2Indexer, "forward_with_scores", logged_forward)
    monkeypatch.setattr(csa2.CSA2Indexer, "_project_inputs", marked_project)


def _expected_order(mode):
    """The logged events of the stack (KV sources 0 and 3; index sources 0, 1, 3 and 4)."""
    forward = []
    for kv_source, reindex in ((0, 1), (3, 4)):
        own = ["ag-wait 128", "ag-wait 512", f"indexer {kv_source}"]
        if mode != "off":
            own = ["ag-wait 128", f"indexer {kv_source}", "ag-wait 512"]
        forward += own + [f"indexer {reindex}"]
    backward = []
    for kv_source, reindex in ((3, 4), (0, 1)):
        backward.append(f"q{reindex} bwd")
        if mode == "early":
            # The global KV's reduce-scatter launches before the indexer query's backward; the
            # indexer keys' (synchronous) follows; the consumer edge waits after it.
            backward += ["rs-async 512", f"q{kv_source} bwd", "rs 128", "rs-wait 512"]
        else:
            backward += [f"q{kv_source} bwd", "rs 512", "rs 128"]
    return forward + backward


@pytest.mark.parametrize("case", ["cp2-r1-async+buffer", "cp2-r2-copy-kernels"])
def test_stack_order(monkeypatch, case):
    """Where the global KV is joined and its reduce-scatter launched and waited for, per mode: the
    join after its layer's indexer call with either switch; with MCORE_CSA2_EARLY_KV_REDUCE_SCATTER
    the reduce-scatter launched before the indexer query's backward and waited for after the
    indexer keys' reduce-scatter."""
    stack_tests._require_kernels()
    if Utils.world_size < 2:
        pytest.skip("requires 2 ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        run = _configure(monkeypatch, groups, case)
        log = []
        _record_order(monkeypatch, log)
        bad = []
        for name in MODES:
            _set_mode(monkeypatch, name)
            log.clear()
            run()
            want = _expected_order(name)
            if log != want:
                bad.append(f"{name}: got {log}, want {want}")
        rank = groups.cp.rank()
        assert stack_tests._all_ranks_ok(not bad), f"rank {rank}: {bad}"
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "case", ["cp2-r1-async+buffer", "cp4-r1-async+buffer-copy-kernels", "cp2-r2-copy-kernels"]
)
def test_stack_captures_in_one_cuda_graph(monkeypatch, case):
    """With each switch, the stack's forward and backward (the deferred gather's join and the
    asynchronous reduce-scatter among the halo and CSA2 collectives) capture in one CUDA graph, as
    with ``--cuda-graph-impl full_iteration``, and the replays reproduce the eager run with both
    switches off."""
    stack_tests._require_kernels()
    cp_size = CASES[case][0]
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        run = _configure(monkeypatch, groups, case)
        reference, again = run(), run()
        unstable = stack_tests._unstable(reference, again)
        bad = []
        for name in ("defer", "early"):
            _set_mode(monkeypatch, name)
            eager = run()  # eager warmup of this path
            bad += stack_tests._mismatches(f"{name} eager", eager, reference, unstable)
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                captured = run(sync=False)
            torch.cuda.current_stream().wait_stream(stream)
            for index in range(2):
                graph.replay()
                torch.cuda.synchronize()
                replay = (
                    [t.clone() for t in captured[0]],
                    {k: g.clone() for k, g in captured[1].items()},
                )
                bad += stack_tests._mismatches(
                    f"{name} replay {index}", replay, reference, unstable
                )
            del graph, captured
            torch.cuda.synchronize()
        assert stack_tests._all_ranks_ok(not bad), f"rank {groups.cp.rank()}: {bad}"
    finally:
        Utils.destroy_model_parallel()


# ---- test_csa2's CSA2-only CP2 stack: the attention kernels' inputs ------------------------------


@pytest.mark.parametrize("switches", ["off", "both"])
@pytest.mark.parametrize("ratio", [1, 2])
def test_csa2_cp2_stack_kernel_inputs(monkeypatch, ratio, switches):
    """test_csa2's CP2 stack (left KV halo, all-gathered shared K; candidates at ratio 1) with
    MCORE_CSA2_REUSE_INDICES/MCORE_CSA2_SHARED_KV as ``switches``: with each of this module's
    switches every FlashMLA forward and cuDNN backward call receives bit-identical inputs, and
    the outputs, losses, selections and gradients match."""
    if Utils.world_size < 2:
        pytest.skip("requires 2 ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        run = csa2_tests._stack_case(
            monkeypatch,
            ratio=ratio,
            precision="mxfp8",
            candidates=ratio == 1,
            cudnn_loss=True,
            output_rope=True,
            cp=groups,
        )
        csa2_tests._set_switches(monkeypatch, switches)
        results, bad = {}, []
        for name in ("off", "off again", "defer", "early"):
            _set_mode(monkeypatch, name)
            try:
                results[name] = run()
            except Exception as error:  # keep every rank in step; report below
                bad.append(f"{name}: {error!r}")
        if not bad:
            reference = results.pop("off")
            unstable = {
                key
                for key, grad in reference[1].items()
                if not bytes_equal(grad, results["off again"][1][key])
            }
            for name, (forward, grads, recorded, compactify, asserts) in results.items():
                if len(forward) != len(reference[0]) or grads.keys() != reference[1].keys():
                    bad.append(f"{name}: result structure")
                    continue
                bad += [
                    f"{name}: forward tensor {i}"
                    for i, (got, want) in enumerate(zip(forward, reference[0]))
                    if not bytes_equal(got, want)
                ]
                for key, want in reference[1].items():
                    if key in unstable:
                        error = (grads[key].float() - want.float()).norm() / want.float().norm()
                        if error >= 1e-2:
                            bad.append(f"{name}: gradient {key}")
                    elif not bytes_equal(grads[key], want):
                        bad.append(f"{name}: gradient {key}")
                if [c[0] for c in recorded] != [c[0] for c in reference[2]]:
                    bad.append(f"{name}: kernel calls")
                    continue
                for index, (got, want) in enumerate(zip(recorded, reference[2])):
                    for position, (a, b) in enumerate(zip(got[2], want[2])):
                        if not ((a is None and b is None) or bytes_equal(a, b)):
                            bad.append(f"{name}: kernel call {index} ({got[0]}) input {position}")
                if (compactify, asserts) != (reference[3], reference[4]):
                    bad.append(f"{name}: compactify/assert counts")
        rank = groups.cp.rank()
        assert stack_tests._all_ranks_ok(not bad), f"rank {rank}: {bad}"
    finally:
        Utils.destroy_model_parallel()
