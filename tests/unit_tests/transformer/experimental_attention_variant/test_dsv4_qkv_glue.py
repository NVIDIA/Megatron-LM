# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MCORE_DSV4_CP_SHARED_ROPE_POSITIONS and MCORE_DSV4_CP_HALO_KV_BUFFER against the default path.

Both switches (deepseek_v4_hybrid_attention._CP_SHARED_ROPE_POSITIONS and _CP_HALO_KV_BUFFER, set
by monkeypatching in each test) remove glue of the DSv4 QKV projection under context parallelism
without changing any value a kernel computes:

* MCORE_DSV4_CP_SHARED_ROPE_POSITIONS: the KV rows' CP RoPE positions (halo rows, then local rows)
  are computed once per CSA2State; the Q rows' and the output RoPE's are views of them, instead of
  cp_utils._thd_cp_position_ids in every RoPE call of every layer.
* MCORE_DSV4_CP_HALO_KV_BUFFER: the layer's input RMSNorm writes into rows D_window.. of the KV
  projection's input buffer, the halo exchange receives into rows 0..D_window-1, and the KV
  projection reads the buffer in place instead of torch.cat((halo, hidden)).

Checked: the helpers (the shared positions equal the per-call ones and are views of one tensor;
the zero-copy row join equals torch.cat forward and backward; the norm into the buffer equals TE's
RMSNorm bit for bit, outputs and gradients); and chained TransformerLayers (TE RMSNorm input norm +
DSv4HybridSelfAttention with the CSA2 core and its fused kernels: Full, Reindex, Reuse and SWA
layers; TE linears, MXFP8 or BF16, FP32 main_grad accumulation) on packed input with padding rows
and a document crossing the CP cuts, CP 1, 2 and 4, with MCORE_DSV4_CP_HALO_ASYNC off and on,
with and without mla_up_proj recompute, eagerly and captured in one CUDA graph (as with
``--cuda-graph-impl full_iteration``): outputs, indexer losses and all parameter gradients,
main_grads and input gradients match the default path bit for bit, while the position builds and
the halo concatenations go away as intended. Run with 2 ranks per node (CP2; CP4 cases need 4).
The CSA2 switches of the measured configuration are taken from the environment.
"""

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.experimental_attention_variant import (
    deepseek_v4_hybrid_attention as attention,
)
from megatron.core.transformer.experimental_attention_variant.csa2 import CSA2State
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


@pytest.fixture(autouse=True)
def fresh_compile_cache():
    """Isolate the compiled packed-layout helpers between cases, as test_dsv4_packed_cp does."""
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _prefix(values, device="cpu"):
    return torch.tensor(values, dtype=torch.int32, device=device)


# ---- the helpers on the CPU ---------------------------------------------------------------------


def test_switches_are_off_by_default(monkeypatch):
    """Unset, both switches keep the default path; they parse like every MCORE_* switch."""
    from megatron.core.env_flags import env_flag

    for name in ("MCORE_DSV4_CP_SHARED_ROPE_POSITIONS", "MCORE_DSV4_CP_HALO_KV_BUFFER"):
        monkeypatch.delenv(name, raising=False)
        assert env_flag(name, False) is False
        monkeypatch.setenv(name, "1")
        assert env_flag(name, False) is True


def test_cp_rope_positions_are_shared_per_state():
    """The first call of a state computes the positions; calls for rows inside them return views
    equal to the per-call positions; other prefixes or rows compute their own."""
    cu = _prefix([0, 5, 13, 40, 64])
    state = CSA2State()
    # The KV rows of CP rank 1 of 2 (32 rows each) with an 8-row halo.
    kv = attention._cp_rope_positions(state, cu, 24, 40)
    assert bytes_equal(kv, cp_utils._thd_cp_position_ids(cu, 24, 40))
    q = attention._cp_rope_positions(state, cu, 32, 32)
    assert bytes_equal(q, cp_utils._thd_cp_position_ids(cu, 32, 32))
    assert q.data_ptr() == kv[8:].data_ptr(), "the Q rows' positions are a view of the KV rows'"
    assert attention._cp_rope_positions(state, cu, 24, 40).data_ptr() == kv.data_ptr()
    # Rank 0's halo lies before the packed buffer.
    first = CSA2State()
    halo = attention._cp_rope_positions(first, cu, -8, 40)
    assert bytes_equal(halo, cp_utils._thd_cp_position_ids(cu, -8, 40))
    assert not halo[:8].any()
    # Equal values in another tensor, rows outside the kept range, or no state: computed anew.
    other = attention._cp_rope_positions(state, cu.clone(), 32, 32)
    assert other.data_ptr() != q.data_ptr() and bytes_equal(other, q)
    outside = attention._cp_rope_positions(state, cu, 16, 32)
    assert bytes_equal(outside, cp_utils._thd_cp_position_ids(cu, 16, 32))
    no_state = attention._cp_rope_positions(None, cu, 32, 32)
    assert bytes_equal(no_state, q) and no_state.data_ptr() != q.data_ptr()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_join_adjacent_rows_matches_cat(dtype):
    """The zero-copy join of adjacent row blocks equals torch.cat, forward and backward, and is a
    view of their storage; non-adjacent blocks are recognized."""
    torch.manual_seed(3)
    buffer = torch.randn(12, 1, 6, dtype=dtype)
    head_leaf = buffer[:4].clone().requires_grad_()
    tail_leaf = buffer[4:].clone().requires_grad_()
    head, tail = buffer[:4], buffer[4:]
    assert attention._rows_adjacent(head, tail)
    assert not attention._rows_adjacent(tail, head)
    assert not attention._rows_adjacent(head, buffer[5:])
    assert not attention._rows_adjacent(head, tail.clone())
    assert not attention._rows_adjacent(head_leaf, tail_leaf)

    class _Probe(torch.autograd.Function):
        """Hands the two blocks of one buffer to autograd as separate tensors with their own
        history, as the halo exchange and the input norm do."""

        @staticmethod
        def forward(ctx, a, b):
            return buffer[:4], buffer[4:]

        @staticmethod
        def backward(ctx, ga, gb):
            return ga, gb

    a, b = _Probe.apply(head_leaf, tail_leaf)
    joined = attention._JoinAdjacentRows.apply(a, b)
    assert joined.data_ptr() == buffer.data_ptr() and joined.shape == buffer.shape
    assert bytes_equal(joined, torch.cat((head, tail)))
    weight = torch.randn(12, 1, 6, dtype=dtype)
    (joined * weight).sum().backward()
    ref_head = buffer[:4].detach().clone().requires_grad_()
    ref_tail = buffer[4:].detach().clone().requires_grad_()
    (torch.cat((ref_head, ref_tail)) * weight).sum().backward()
    assert bytes_equal(head_leaf.grad, ref_head.grad)
    assert bytes_equal(tail_leaf.grad, ref_tail.grad)


def test_receive_buffer_validates_its_shape():
    """A wrong receive buffer fails loudly instead of receiving into the wrong rows."""
    tensor = torch.zeros(16, 4)
    assert cp_utils._receive_buffer(tensor, 8, None).shape == (8, 4)
    recv = torch.ones(8, 4)
    assert cp_utils._receive_buffer(tensor, 8, recv) is recv
    for bad in (torch.ones(7, 4), torch.ones(8, 4, dtype=torch.float64), torch.ones(4, 8).t()):
        with pytest.raises(ValueError, match="receive buffer"):
            cp_utils._receive_buffer(tensor, 8, bad)


# ---- the norm into the buffer (one GPU) ---------------------------------------------------------


@pytest.mark.parametrize("zero_centered_gamma", [False, True])
@pytest.mark.parametrize("zero_head", [False, True])
def test_rmsnorm_into_halo_buffer_matches_te_rmsnorm(zero_centered_gamma, zero_head):
    """Output, input gradient and weight gradient equal transformer_engine.pytorch.RMSNorm's bit
    for bit; the output sits right behind the head rows of one buffer."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    te = pytest.importorskip("transformer_engine.pytorch")
    torch.manual_seed(5)
    hidden, rows, head_rows = 320, 96, 16
    norm = te.RMSNorm(
        hidden,
        eps=1e-6,
        params_dtype=torch.bfloat16,
        zero_centered_gamma=zero_centered_gamma,
        device="cuda",
    )
    with torch.no_grad():
        norm.weight.copy_(
            torch.randn(hidden, device="cuda") * 0.1 + (0 if zero_centered_gamma else 1)
        )
    x = torch.randn(rows, 1, hidden, device="cuda", dtype=torch.bfloat16) * 3
    grad = torch.randn(rows, 1, hidden, device="cuda", dtype=torch.bfloat16)
    assert attention._norm_into_halo_buffer_supported(norm, x)

    ref_x = x.clone().requires_grad_()
    ref = norm(ref_x)
    ref.backward(grad)
    ref_dw = norm.weight.grad.clone()
    norm.weight.grad = None

    got_x = x.clone().requires_grad_()
    margins = norm._sm_margins
    out, head = attention._RMSNormIntoHaloBuffer.apply(
        got_x,
        norm.weight,
        head_rows,
        zero_head,
        norm.eps,
        norm.zero_centered_gamma,
        margins["forward"],
        margins["backward"],
    )
    assert out.shape == x.shape and head.shape == (head_rows, 1, hidden)
    assert attention._rows_adjacent(head, out)
    if zero_head:
        assert not head.any()
    assert bytes_equal(out, ref)
    out.backward(grad)
    assert bytes_equal(got_x.grad, ref_x.grad)
    assert bytes_equal(norm.weight.grad, ref_dw)


# ---- chained TransformerLayers (TE RMSNorm + DSv4 attention with CSA2) under CP ---------------

# Full (KV and index source), Reindex, Reuse and SWA layers.
_RATIOS = (1, 1, 1, 0)

# (MCORE_DSV4_CP_SHARED_ROPE_POSITIONS, MCORE_DSV4_CP_HALO_KV_BUFFER)
_NEW = {"off": (False, False), "pos": (True, False), "buf": (False, True), "both": (True, True)}
# (MCORE_DSV4_CP_HALO_ASYNC,)
_HALO = {"plain": (False,), "async": (True,)}


def _set(monkeypatch, new, halo):
    positions, buffer = _NEW[new]
    (halo_async,) = _HALO[halo]
    monkeypatch.setattr(attention, "_CP_SHARED_ROPE_POSITIONS", positions)
    monkeypatch.setattr(attention, "_CP_HALO_KV_BUFFER", buffer)
    monkeypatch.setattr(cp_utils, "HALO_ASYNC", halo_async)


def _require_kernels():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the fused CSA2 kernels need an SM10x GPU")
    pytest.importorskip("cudnn")
    pytest.importorskip("flash_mla.cuda")
    pytest.importorskip("transformer_engine")


def _counting(monkeypatch, module, name, counts):
    original = getattr(module, name)

    def wrapper(*args, **kwargs):
        counts[name] = counts.get(name, 0) + 1
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, wrapper)


def _build_stack(monkeypatch, groups, *, mxfp8, recompute):
    """The chained layers (TE RMSNorm input norm + DSv4 attention with the CSA2 core: Full,
    Reindex, Reuse and SWA layers), their config, the indexer-loss recorder, the call counts, and
    this rank's rows of one packed input (two documents with padding rows; the second crosses
    every CP cut)."""
    from megatron.core.extensions.transformer_engine import TENorm
    from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
    from megatron.core.transformer.experimental_attention_variant.csa2_module_spec import (
        get_csa2_module_spec_for_backend,
    )
    from megatron.core.transformer.spec_utils import ModuleSpec, build_module
    from megatron.core.transformer.transformer_layer import (
        TransformerLayer,
        TransformerLayerSubmodules,
    )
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
    # cuDNN's deterministic sparse-attention and indexer backward (as test_csa2's stacks).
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
    counts = {}
    _counting(monkeypatch, cp_utils, "_thd_cp_position_ids", counts)
    _counting(monkeypatch, attention._JoinAdjacentRows, "apply", counts)
    _counting(monkeypatch, attention._RMSNormIntoHaloBuffer, "apply", counts)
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
        csa_compress_ratios=list(_RATIOS),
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
        layernorm_epsilon=1e-6,
        qk_layernorm=True,
        apply_rope_fusion=True,
        context_parallel_size=cp_size,
        attention_cp_layout="contiguous",
        linear_cp_layout="contiguous",
        attention_dropout=0.0,
        hidden_dropout=0.0,
        gradient_accumulation_fusion=True,
        recompute_granularity="selective" if recompute else None,
        recompute_modules=["mla_up_proj"] if recompute else [],
        **precision,
    )
    torch.manual_seed(1234)
    model_parallel_cuda_manual_seed(1234)
    spec = ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=TENorm,
            self_attention=get_csa2_module_spec_for_backend(TESpecProvider()),
            self_attn_bda=get_bias_dropout_add,
        ),
    )
    layers = torch.nn.ModuleList(
        build_module(spec, config=cfg, layer_number=i + 1, pg_collection=groups)
        for i in range(len(_RATIOS))
    ).cuda()
    for layer in layers:
        assert type(layer.input_layernorm).__name__ == "RMSNorm"
    # Two documents (360 and 640 real tokens in 384 and 640 rows); the second crosses every CP
    # cut, so the halo carries real rows of one document, and rank 0's halo lies before the
    # buffer.
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=_prefix([0, 360, 1000], "cuda"),
        cu_seqlens_kv=_prefix([0, 360, 1000], "cuda"),
        cu_seqlens_q_padded=_prefix([0, 384, 1024], "cuda"),
        cu_seqlens_kv_padded=_prefix([0, 384, 1024], "cuda"),
        max_seqlen_q=640,
        max_seqlen_kv=640,
        cp_group=groups.cp,
    )
    local = 1024 // cp_size
    rank = groups.cp.rank()
    generator = torch.Generator(device="cuda").manual_seed(99)
    whole = torch.randn(1024, 1, 256, device="cuda", dtype=torch.bfloat16, generator=generator)
    x = whole[rank * local : (rank + 1) * local].clone().requires_grad_()
    return layers, cfg, losses, counts, packed, x


def _stack_case(monkeypatch, groups, *, mxfp8, recompute):
    """Build the chained layers once; return ``run(sync=True)``: one forward and backward with a
    fresh CSA2State, returning forward tensors (layer outputs, indexer losses), every gradient
    (parameter grads, main_grads, input grad) and call counts."""
    from megatron.core.fp8_utils import get_fp8_context

    layers, cfg, losses, counts, packed, x = _build_stack(
        monkeypatch, groups, mxfp8=mxfp8, recompute=recompute
    )
    params = dict(layers.named_parameters())
    for parameter in params.values():
        parameter.main_grad = torch.zeros(parameter.shape, dtype=torch.float32, device="cuda")
        parameter.grad_added_to_main_grad = False

    def run(sync=True):
        losses.clear()
        counts.clear()
        layers.zero_grad(set_to_none=True)
        for parameter in params.values():
            parameter.main_grad.zero_()
            parameter.grad_added_to_main_grad = False
        x.grad = None
        state = CSA2State()
        hidden, outputs = x, []
        with get_fp8_context(cfg):
            for layer in layers:
                hidden, _ = layer(
                    hidden, attention_mask=None, packed_seq_params=packed, cross_layer_state=state
                )
                outputs.append(hidden)
        sum(y.float().square().mean() for y in outputs).backward()
        if sync:
            torch.cuda.synchronize()
        # A weight whose gradient went into main_grad (TE's fused wgrad accumulation, the
        # grouped projection) returns a placeholder .grad (TE's uninitialized cached dummy).
        grads = {
            n: p.grad.clone()
            for n, p in params.items()
            if p.grad is not None and not p.grad_added_to_main_grad
        }
        grads.update({f"{n}.main_grad": p.main_grad.clone() for n, p in params.items()})
        grads["input"] = x.grad.clone()
        assert len(losses) == 2, "each Full/Reindex layer reports an indexer loss"
        return [y.detach().clone() for y in outputs] + list(losses), grads, dict(counts)

    return run


def _unstable(reference, again):
    """Gradients that differ between two runs with the switches fixed, plus, with the Triton
    indexer loss, the indexer's K projection and norm: its relaxed atomics add their dK in any
    order, so two runs can also match by chance (as test_csa2 and test_dsv4_cp_halo_async)."""
    unstable = {key for key, grad in reference[1].items() if not bytes_equal(grad, again[1][key])}
    if not csa2_indexer._CUDNN_INDEXER_LOSS:
        unstable |= {k for k in reference[1] if "indexer.linear_wk" in k or "indexer.k_norm" in k}
    return unstable


def _assert_same(name, result, reference, unstable):
    forward, grads = result[:2]
    assert len(forward) == len(reference[0]), name
    for index, (got, want) in enumerate(zip(forward, reference[0])):
        assert bytes_equal(got, want), f"{name}: forward tensor {index}"
    assert grads.keys() == reference[1].keys(), name
    for key, want in reference[1].items():
        if key in unstable:
            scale = want.float().norm().clamp_min(1e-30)
            error = (grads[key].float() - want.float()).norm() / scale
            assert error < 1e-2, f"{name}: gradient {key}"
        else:
            assert bytes_equal(grads[key], want), f"{name}: gradient {key}"


def _assert_counts(name, counts, cp_size, recompute):
    """What the switches drop: the position builds (the norm-into-buffer and join counts are
    checked by the caller)."""
    positions, _ = _NEW[name]
    layers = len(_RATIOS)
    if cp_size == 1:
        assert counts.get("_thd_cp_position_ids", 0) == 0, name
        assert counts.get("apply", 0) == 0, name
        return
    # Q, KV and output RoPE per layer, plus the Q and KV RoPE again in the mla_up_proj
    # recompute; or once per forward.
    per_layer = 3 + (2 if recompute else 0)
    assert counts.get("_thd_cp_position_ids", 0) == (1 if positions else per_layer * layers), (
        name,
        counts,
    )


def _off_vs_on(monkeypatch, groups, *, mxfp8, recompute, halos, news=tuple(_NEW)):
    run = _stack_case(monkeypatch, groups, mxfp8=mxfp8, recompute=recompute)
    cp_size = groups.cp.size()
    results = {}
    joins = {}
    for halo in halos:
        for new in news:
            _set(monkeypatch, new, halo)
            results[(new, halo)] = run()
            if new == "off" and halo == halos[0]:
                results[("off again", halo)] = run()
            joins[(new, halo)] = results[(new, halo)][2]
    reference = results[("off", halos[0])]
    again = results.pop(("off again", halos[0]))
    unstable = _unstable(reference, again)
    print(f"gradients not reproducible with the switches fixed: {sorted(unstable)}")
    for (new, halo), result in results.items():
        _assert_same(f"{new}/{halo}", result, reference, unstable)
        _assert_counts(new, result[2], cp_size, recompute)
    return joins


@pytest.mark.parametrize(
    "cp_size,mxfp8,recompute",
    [(2, True, False), (2, False, False), (4, True, False), (2, False, True), (1, True, False)],
    ids=["cp2-mxfp8", "cp2-bf16", "cp4-mxfp8", "cp2-bf16-recompute", "cp1-mxfp8"],
)
def test_qkv_glue_bit_identical(monkeypatch, cp_size, mxfp8, recompute):
    """Chained V4.1 layers, every combination of the two switches with MCORE_DSV4_CP_HALO_ASYNC
    off and on."""
    _require_kernels()
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        halos = ("plain", "async") if cp_size > 1 else ("plain",)
        joins = _off_vs_on(monkeypatch, groups, mxfp8=mxfp8, recompute=recompute, halos=halos)
        for (new, halo), counts in joins.items():
            buffer = _NEW[new][1] and cp_size > 1
            # One norm into the buffer and one zero-copy join per layer (the recompute
            # checkpoint runs the KV projection again in backward), or none.
            expected = len(_RATIOS) if buffer else 0
            assert counts.get("apply", 0) == expected * (3 if recompute and buffer else 2), (
                new,
                halo,
                counts,
            )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("cp_size", [1, 2, 4])
def test_qkv_glue_captures_in_one_cuda_graph(monkeypatch, cp_size):
    """With both switches on, with MCORE_DSV4_CP_HALO_ASYNC on and off, the stack's forward and
    backward capture in one CUDA graph (as with ``--cuda-graph-impl full_iteration``) and its
    replays reproduce the eager run with everything off, bit for bit."""
    _require_kernels()
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        run = _stack_case(monkeypatch, groups, mxfp8=True, recompute=False)
        _set(monkeypatch, "off", "plain")
        reference, again = run(), run()
        # Every collective runs before the first assertion, so that a rank that fails cannot
        # leave the others waiting in a SendRecv.
        checks = []
        for halo in ("async", "plain"):
            _set(monkeypatch, "both", halo)
            checks.append((f"both/{halo} eager", run()))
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
                captured = run(sync=False)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            checks.append((f"both/{halo} capture counts", captured[2]))
            for index in range(2):
                graph.replay()
                torch.cuda.synchronize()
                checks.append(
                    (
                        f"both/{halo} replay {index}",
                        (
                            [t.clone() for t in captured[0]],
                            {k: g.clone() for k, g in captured[1].items()},
                        ),
                    )
                )
            del graph, captured
        unstable = _unstable(reference, again)
        for name, result in checks:
            if name.endswith("capture counts"):
                # Without CP the switches change nothing.
                positions = 1 if cp_size > 1 else 0
                assert result.get("_thd_cp_position_ids", 0) == positions, (name, result)
                applies = 2 * len(_RATIOS) if cp_size > 1 else 0
                assert result.get("apply", 0) == applies, (name, result)
            else:
                _assert_same(name, result, reference, unstable)
    finally:
        Utils.destroy_model_parallel()


def test_halo_kv_buffer_publishes_the_norm_weight_under_ddp(monkeypatch):
    """MCORE_DSV4_CP_HALO_KV_BUFFER under DDP with the distributed optimizer and an overlapped
    parameter all-gather (as the measured configuration): the norm into the halo buffer bypasses
    the norm module's __call__ and so DDP's forward pre-hook, the only thing that publishes the
    norm weight's bucket before te.RMSNorm reads it. After a simulated optimizer step (each rank
    updates only its own shard of the parameter buffers), the layer outputs must equal the default
    path's bit for bit; without ensure_params_ready the first layer's norm reads last step's
    weight on the ranks that do not own its shard (checked as the harness's negative control)."""
    _require_kernels()
    if Utils.world_size < 2:
        pytest.skip("requires 2 ranks")
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.distributed.param_and_grad_buffer import shard_buffer

    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        layers, cfg, _, counts, packed, x = _build_stack(
            monkeypatch, groups, mxfp8=False, recompute=False
        )
        ddp = DistributedDataParallel(
            cfg,
            DistributedDataParallelConfig(
                use_distributed_optimizer=True,
                overlap_param_gather=True,
                overlap_grad_reduce=True,
                grad_reduce_in_fp32=True,
                bucket_size=10**9,
            ),
            layers,
        )

        def forward():
            state = CSA2State()
            hidden, outputs = x, []
            for layer in layers:
                hidden, _ = layer(
                    hidden, attention_mask=None, packed_seq_params=packed, cross_layer_state=state
                )
                outputs.append(hidden.detach().clone())
            torch.cuda.synchronize()
            return outputs

        # Consistent parameters, then one warm-up forward (compilation, caches) on the default path.
        ddp.start_param_sync(force_sync=True)
        _set(monkeypatch, "off", "plain")
        forward()
        snapshots = [
            (bucket_group, bucket, bucket.param_data.detach().clone())
            for bucket_group in ddp.all_bucket_groups
            for bucket in bucket_group.buckets
            if bucket.param_data is not None
        ]

        def simulated_step():
            # As the distributed optimizer: each rank updates only its shard; the rest of the
            # buffer holds last step's values until the overlapped all-gather publishes it.
            for bucket_group, bucket, original in snapshots:
                bucket.param_data.copy_(original)
                shard = shard_buffer(
                    bucket.param_data, bucket_group.intra_distributed_optimizer_instance_size
                )[bucket_group.intra_distributed_optimizer_instance_rank]
                shard.add_(0.5)
            torch.cuda.synchronize()
            ddp.reset_param_sync_dispatch_state()

        outputs, buffer_norms = {}, {}
        for variant in ("off", "buf", "unpublished"):
            _set(monkeypatch, "off" if variant == "off" else "buf", "plain")
            if variant == "unpublished":
                monkeypatch.setattr(attention, "ensure_params_ready", lambda params: None)
            simulated_step()
            counts.clear()
            outputs[variant] = forward()
            buffer_norms[variant] = counts.get("apply", 0)
        assert buffer_norms["off"] == 0 and buffer_norms["buf"] > 0, buffer_norms
        differs = torch.tensor(
            [
                float(not all(bytes_equal(a, b) for a, b in zip(outputs[v], outputs["off"])))
                for v in ("buf", "unpublished")
            ],
            device="cuda",
        )
        torch.distributed.all_reduce(differs, op=torch.distributed.ReduceOp.MAX)
        buf_differs, unpublished_differs = (bool(f) for f in differs.tolist())
        assert not buf_differs, "the norm into the halo buffer read an unpublished weight"
        assert (
            unpublished_differs
        ), "harness: without ensure_params_ready the first norm should read last step's weight"
    finally:
        Utils.destroy_model_parallel()
