# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""MCORE_DSV4_CP_HALO_ASYNC: DSv4 attention joins its CP halo exchange at the first reader.

The asynchronous exchange sends the same rows in the same SendRecvs as the blocking one, so every
forward tensor and gradient must match bit for bit. Its forward SendRecv must be joined after the
Q projections, and its gradient SendRecv must start before their backward and be joined after
it. Eagerly and captured in one CUDA graph (as with ``--cuda-graph-impl full_iteration``). Run
with 2 ranks per node (CP2); the CP4 cases need 4.
"""

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.experimental_attention_variant import csa2
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    csa2_indexer,
    fused_sparse_attention,
    packed_sparse_attention,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper,
)
from tests.unit_tests.determinism.kernels.harness import bytes_equal
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and NCCL")


@pytest.fixture(autouse=True)
def fresh_compile_cache():
    """Isolate the compiled packed-layout helpers between cases, as test_dsv4_packed_cp does."""
    torch.compiler.reset()
    yield
    torch.compiler.reset()


class _Mark(torch.autograd.Function):
    """A copy that logs its forward and backward, to observe autograd's execution order."""

    @staticmethod
    def forward(ctx, x, log, name):
        ctx.log, ctx.name = log, name
        log.append(f"{name} fwd")
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        ctx.log.append(f"{ctx.name} bwd")
        return grad, None, None


def _record_exchanges(monkeypatch, log):
    """Log every launch and every join of an in-flight asynchronous exchange."""
    launch, wait = cp_utils._AsyncBoundaryState.launch, cp_utils._AsyncBoundaryState.wait

    def logged_launch(self, ops, tensors):
        log.append("launch")
        return launch(self, ops, tensors)

    def logged_wait(self):
        if self._works is not None:
            log.append("wait")
        return wait(self)

    monkeypatch.setattr(cp_utils._AsyncBoundaryState, "launch", logged_launch)
    monkeypatch.setattr(cp_utils._AsyncBoundaryState, "wait", logged_wait)


def _capture(fn):
    """Capture fn() in one CUDA graph on a side stream; return the graph and fn's result."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        result = fn()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, result


def test_switch_is_off_by_default(monkeypatch):
    """Unset, the switch keeps the blocking exchange; the variable is parsed like every switch."""
    from megatron.core.env_flags import env_flag

    monkeypatch.delenv("MCORE_DSV4_CP_HALO_ASYNC", raising=False)
    assert env_flag("MCORE_DSV4_CP_HALO_ASYNC", False) is False
    monkeypatch.setenv("MCORE_DSV4_CP_HALO_ASYNC", "1")
    assert env_flag("MCORE_DSV4_CP_HALO_ASYNC", False) is True


@pytest.mark.parametrize("capture", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize("cp_size", [2, 4])
def test_async_exchange_matches_blocking_and_overlaps(monkeypatch, cp_size, capture):
    """The exchange alone, with work in between and two readers of the halo (as the KV
    projection and the CSA2 compressor read it): the same rows and input gradient as the blocking
    exchange, and the forward and gradient SendRecvs each span the work in between."""
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        group = ProcessGroupCollection.use_mpu_process_groups().cp
        rank = group.rank()
        rows, hidden, window = 256, 64, 128

        def rank_input(r):
            generator = torch.Generator(device="cuda").manual_seed(1000 + r)
            return torch.randn(
                rows, 1, hidden, device="cuda", dtype=torch.bfloat16, generator=generator
            )

        weight = torch.randn(
            hidden,
            32,
            device="cuda",
            dtype=torch.bfloat16,
            generator=torch.Generator(device="cuda").manual_seed(7),
        )
        x = rank_input(rank).requires_grad_()
        log = []
        _record_exchanges(monkeypatch, log)

        def step(async_op):
            x.grad = None
            boundary = cp_utils.exchange_cp_boundary_hidden(x, 0, window, group, async_op=async_op)
            assert isinstance(boundary, cp_utils.PendingCPBoundary) == async_op
            # Work created after the launch, as the Q projections are.
            overlapped = _Mark.apply(x * 3, log, "overlapped")
            if async_op:
                pending, boundary = boundary, boundary.wait()
                assert pending.wait() is boundary, "wait() returns the joined tensor once"
            kv = torch.cat([boundary.squeeze(1), x.squeeze(1)], dim=0) @ weight
            tail = boundary[-4:] * 2
            loss = (
                overlapped.float().square().sum() + kv.float().square().sum() + tail.float().sum()
            )
            loss.backward()
            return boundary.detach().clone(), x.grad.clone()

        # Every collective runs before the first assertion, so that a rank that fails cannot
        # leave the others waiting in a SendRecv.
        reference = step(False)
        log.clear()
        actual = step(True)
        order = list(log)
        replays = []
        if capture:
            graph, captured = _capture(lambda: step(True))
            for _ in range(2):
                graph.replay()
                torch.cuda.synchronize()
                replays.append([t.clone() for t in captured])
        if rank > 0:
            assert bytes_equal(reference[0], rank_input(rank - 1)[-window:])
        else:
            assert not reference[0].any()
        assert order == ["launch", "overlapped fwd", "wait", "launch", "overlapped bwd", "wait"]
        for result in [actual] + replays:
            for got, want in zip(result, reference):
                assert bytes_equal(got, want)
    finally:
        Utils.destroy_model_parallel()


# ---- the real V4.1 attention (DSv4HybridSelfAttention + CSA2) under CP -------------------------

# Full (KV and index source), Reindex and SWA layers, chained: each layer's output is the next
# layer's input, so each backward's halo gradient exchange overlaps the work of the same layer.
_RATIOS = (1, 1, 0)

# The CSA2 switches of the measured configuration and the newer ones the halo meets in the
# same layer (all are read at import; set here as module attributes).
_SWITCH_SETS = {
    "default": {},
    "measured": {
        (csa2_indexer, "_CUDNN_INDEXER_LOSS"): True,
        (csa2_indexer, "_REINDEX_CHUNK_ROWS"): 1024,
        (csa2, "REUSE_INDICES"): True,
        (csa2, "SHARED_KV"): True,
    },
}


def _require_kernels():
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the fused CSA2 kernels need an SM10x GPU")
    pytest.importorskip("cudnn")
    pytest.importorskip("flash_mla.cuda")
    pytest.importorskip("transformer_engine")


def _attention_case(monkeypatch, groups, *, ratio, recompute, mxfp8, switches):
    """Build the stack once; return ``run()``: one forward and backward with a fresh CSA2State
    that returns the forward tensors (layer outputs, indexer losses) and every gradient."""
    from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
    from megatron.core.fp8_utils import get_fp8_context
    from megatron.core.transformer.experimental_attention_variant.csa2 import CSA2State
    from megatron.core.transformer.experimental_attention_variant.csa2_module_spec import (
        get_csa2_module_spec_for_backend,
    )
    from megatron.core.transformer.spec_utils import build_module
    from tests.unit_tests.transformer.experimental_attention_variant.test_csa2 import (
        _DeterministicRecordingDSA,
    )
    from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_hybrid_attention import (
        _make_config,
    )

    if mxfp8:
        import transformer_engine.pytorch as te

        available, reason = te.is_mxfp8_available(return_reason=True)
        if not available:
            pytest.skip(reason)
    for (module, name), value in _SWITCH_SETS[switches].items():
        monkeypatch.setattr(module, name, value)
    # cuDNN's deterministic sparse-attention and indexer backward, as test_csa2's stacks use: by
    # default they add dKV and dK with unordered FP32 atomics, and the chained layers spread
    # those run-to-run differences into almost every upstream gradient.
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    fused_sparse_attention._ensure_dsa_namespace()
    monkeypatch.setattr(
        fused_sparse_attention, "_DSA", _DeterministicRecordingDSA(fused_sparse_attention._DSA)
    )
    monkeypatch.setattr(packed_sparse_attention, "_DSA", packed_sparse_attention._DSA)
    losses = []
    monkeypatch.setattr(
        DSAIndexerLossLoggingHelper,
        "save_loss_to_tracker",
        lambda **kwargs: losses.append(kwargs["loss"].detach().clone()),
    )
    # A device scale: the indexer-loss backward would copy a host scale inside the capture.
    monkeypatch.setattr(
        DSAIndexerLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0, device="cuda")
    )
    cp_size = groups.cp.size()
    precision = {"fp8": "e4m3", "fp8_recipe": "mxfp8"} if mxfp8 else {}
    cfg = _make_config(
        num_layers=len(_RATIOS),
        hidden_size=256,
        num_attention_heads=64,
        v_head_dim=512,
        qk_pos_emb_head_dim=64,
        q_lora_rank=128,
        output_projection_groups=8,
        output_projection_lora_rank=64,
        csa_compress_ratios=[r * ratio for r in _RATIOS],
        csa_window_size=128,
        dsa_indexer_n_heads=32,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=32,
        dsa_indexer_loss_coeff=0.01,
        dsa_indexer_use_sparse_loss=True,
        dsa_indexer_rotate_activation=False,
        dsa_indexer_precision="mxfp8" if mxfp8 else "bf16",
        dsa_kernel_backend="cudnn",
        dsv4_version="v4.1",
        csa2_kv_source_layers=[0],
        csa2_index_source_layers=[0, 1],
        normalization="RMSNorm",
        qk_layernorm=True,
        apply_rope_fusion=True,
        context_parallel_size=cp_size,
        attention_cp_layout="contiguous",
        linear_cp_layout="contiguous",
        attention_dropout=0.0,
        hidden_dropout=0.0,
        recompute_granularity="selective" if recompute else None,
        recompute_modules=["mla_up_proj"] if recompute else [],
        **precision,
    )
    torch.manual_seed(1234)
    model_parallel_cuda_manual_seed(1234)
    spec = get_csa2_module_spec_for_backend(TESpecProvider())
    layers = torch.nn.ModuleList(
        build_module(spec, config=cfg, layer_number=i + 1, pg_collection=groups)
        for i in range(len(_RATIOS))
    ).cuda()
    # Two documents (360 and 640 real tokens in 384 and 640 rows); the second crosses every CP
    # cut, so the halo carries real rows of one document.
    prefix = lambda values: torch.tensor(values, dtype=torch.int32, device="cuda")
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=prefix([0, 360, 1000]),
        cu_seqlens_kv=prefix([0, 360, 1000]),
        cu_seqlens_q_padded=prefix([0, 384, 1024]),
        cu_seqlens_kv_padded=prefix([0, 384, 1024]),
        max_seqlen_q=640,
        max_seqlen_kv=640,
    )
    local = 1024 // cp_size
    rank = groups.cp.rank()
    generator = torch.Generator(device="cuda").manual_seed(99)
    whole = torch.randn(1024, 1, 256, device="cuda", dtype=torch.bfloat16, generator=generator)
    x = whole[rank * local : (rank + 1) * local].clone().requires_grad_()

    def run():
        losses.clear()
        layers.zero_grad(set_to_none=True)
        x.grad = None
        state = CSA2State()
        hidden, outputs = x, []
        with get_fp8_context(cfg):
            for layer in layers:
                hidden, _ = layer(
                    hidden, attention_mask=None, packed_seq_params=packed, csa2_state=state
                )
                outputs.append(hidden)
        sum(y.float().square().mean() for y in outputs).backward()
        grads = {n: p.grad.clone() for n, p in layers.named_parameters() if p.grad is not None}
        grads["input"] = x.grad.clone()
        assert len(losses) == 2, "each Full/Reindex layer reports an indexer loss"
        return [y.detach().clone() for y in outputs] + list(losses), grads

    return layers, run


def _unstable(reference, again):
    """Gradients that differ between two runs with the switch fixed, plus, with the Triton
    indexer loss, the indexer's K projection and norm: its relaxed atomics add their dK in any
    order, so two runs can also match by chance (test_csa2 treats them alike)."""
    unstable = {key for key, grad in reference[1].items() if not bytes_equal(grad, again[1][key])}
    if not csa2_indexer._CUDNN_INDEXER_LOSS:
        unstable |= {k for k in reference[1] if "indexer.linear_wk" in k or "indexer.k_norm" in k}
    return unstable


def _assert_same(results, reference, unstable):
    """Forward tensors bit for bit; gradients bit for bit, except those that already differ
    between two runs with the switch fixed (the Triton indexer loss adds the indexer dK with
    relaxed atomics, which feed only the indexer's K projection and norm), which get a
    tolerance."""
    for name, (forward, grads) in results.items():
        assert len(forward) == len(reference[0]), name
        for index, (got, want) in enumerate(zip(forward, reference[0])):
            assert bytes_equal(got, want), f"{name}: forward tensor {index}"
        assert grads.keys() == reference[1].keys(), name
        for key, want in reference[1].items():
            if key in unstable:
                error = (grads[key].float() - want.float()).norm() / want.float().norm()
                assert error < 1e-2, f"{name}: gradient {key}"
            else:
                assert bytes_equal(grads[key], want), f"{name}: gradient {key}"


@pytest.mark.parametrize(
    "cp_size,ratio,recompute,mxfp8,switches",
    [
        (2, 2, False, True, "measured"),  # the measured config's r2 layers and switches, MXFP8
        (2, 1, False, True, "default"),  # r1 layers, the CSA2 switches at their defaults
        (2, 2, True, False, "default"),  # mla_up_proj recompute: joined before the checkpoint
        (4, 1, False, True, "measured"),  # middle CP ranks both send and receive
    ],
    ids=["cp2-r2-mxfp8-measured", "cp2-r1-mxfp8", "cp2-r2-bf16-recompute", "cp4-r1-mxfp8-measured"],
)
def test_attention_halo_async_bit_identical(
    monkeypatch, cp_size, ratio, recompute, mxfp8, switches
):
    """Three chained V4.1 attention layers under CP, switch off (twice) and on (twice)."""
    _require_kernels()
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        _, run = _attention_case(
            monkeypatch, groups, ratio=ratio, recompute=recompute, mxfp8=mxfp8, switches=switches
        )
        log = []
        _record_exchanges(monkeypatch, log)
        results, logs = {}, {}
        for name in ("off", "off again", "on", "on again"):
            monkeypatch.setattr(cp_utils, "HALO_ASYNC", name.startswith("on"))
            log.clear()
            results[name] = run()
            torch.cuda.synchronize()
            logs[name] = list(log)
        for name, entries in logs.items():
            # One forward and one gradient exchange per layer, each launched and joined once.
            expected = [] if name.startswith("off") else ["launch", "wait"] * (2 * len(_RATIOS))
            assert entries == expected, (name, entries)
        reference = results.pop("off")
        unstable = _unstable(reference, results["off again"])
        print(f"gradients not reproducible with the switch fixed: {sorted(unstable)}")
        _assert_same(results, reference, unstable)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("recompute", [False, True], ids=["no-recompute", "mla_up_proj"])
def test_attention_halo_overlaps_q_projections(monkeypatch, recompute):
    """In the real attention, the forward SendRecv spans q_down_proj and (without recompute)
    q_up_proj, and the gradient SendRecv spans their backward."""
    _require_kernels()
    if Utils.world_size < 2:
        pytest.skip("requires 2 ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        layers, run = _attention_case(
            monkeypatch, groups, ratio=2, recompute=recompute, mxfp8=False, switches="default"
        )
        log = []
        _record_exchanges(monkeypatch, log)
        layer = layers[1]
        for name in ("linear_q_down_proj", "linear_q_up_proj"):
            module = getattr(layer, name)

            def mark(module, args, output, name=name):
                output, bias = output
                return _Mark.apply(output, log, name), bias

            module.register_forward_hook(mark)
        monkeypatch.setattr(cp_utils, "HALO_ASYNC", True)
        run()
        torch.cuda.synchronize()
        # Layer 2's entries: its forward exchange is the 2nd launch, its gradient exchange the
        # 2nd-to-last (backward runs the layers in reverse).
        launches = [i for i, entry in enumerate(log) if entry == "launch"]
        forward = log[launches[1] : launches[2]]
        backward = log[launches[-2] : launches[-1]]
        if recompute:
            # The checkpoint runs q_up_proj after the join, and recomputes it in backward.
            assert forward[:3] == ["launch", "linear_q_down_proj fwd", "wait"], forward
            assert "linear_q_down_proj bwd" in backward and backward[-1] == "wait", backward
            assert backward.index("linear_q_down_proj bwd") < backward.index("wait"), backward
        else:
            assert forward[:4] == [
                "launch",
                "linear_q_down_proj fwd",
                "linear_q_up_proj fwd",
                "wait",
            ], forward
            assert backward == [
                "launch",
                "linear_q_up_proj bwd",
                "linear_q_down_proj bwd",
                "wait",
            ], backward
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("cp_size,mxfp8", [(2, True), (2, False), (4, True)])
def test_attention_halo_async_captures_in_one_cuda_graph(monkeypatch, cp_size, mxfp8):
    """With the switch on, the stack's forward and backward, including the halo SendRecvs and
    the CSA2 collectives, capture in one CUDA graph (as with ``--cuda-graph-impl
    full_iteration``) and its replays reproduce the eager run with the switch off."""
    _require_kernels()
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        _, run = _attention_case(
            monkeypatch, groups, ratio=2, recompute=False, mxfp8=mxfp8, switches="measured"
        )
        monkeypatch.setattr(cp_utils, "HALO_ASYNC", False)
        reference, again = run(), run()
        unstable = _unstable(reference, again)
        monkeypatch.setattr(cp_utils, "HALO_ASYNC", True)
        run()  # eager warmup of the asynchronous path before the capture
        torch.cuda.synchronize()
        graph, captured = _capture(run)
        replays = {}
        for index in range(2):
            graph.replay()
            torch.cuda.synchronize()
            replays[f"replay {index}"] = (
                [t.clone() for t in captured[0]],
                {k: g.clone() for k, g in captured[1].items()},
            )
        _assert_same(replays, reference, unstable)
    finally:
        Utils.destroy_model_parallel()
