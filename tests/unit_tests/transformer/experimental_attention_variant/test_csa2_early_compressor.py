# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MCORE_CSA2_EARLY_COMPRESSOR (csa_utils/csa2_early_compressor.py) against the default path.

With MCORE_CSA2_EARLY_KV_REDUCE_SCATTER a CSA2 KV source's backward launches the global KV's
reduce-scatter asynchronously and waits for it before the RoPE and compressor backward, but the
DSv4 wrapper's Q and KV projections' backward ran only after that wait: their autograd nodes are
older than the compressor's. With MCORE_CSA2_EARLY_COMPRESSOR the QKV projection runs the
compressor, project_keys and the global KV's RoPE right after the query norm (before wq_b) and
launches both shared-K gathers there; the layer's CSA2 forward takes the masked inputs and the
launched gathers. The backward then launches both reduce-scatters (the indexer keys' now
asynchronous too), runs the KV and query up-projections' backward and only then waits. The same
kernels read the same values and the collectives keep their order, so every output, indexer loss
and gradient must match bit for bit. Checked on 2 and 4 ranks:

* chained V4.1 TransformerLayers (TE RMSNorm + DSv4 attention with the CSA2 core: Full, index
  source, SWA, Full candidate source, Reindex and Reuse layers on packed documents crossing the CP
  cuts with padding rows inside the halos), ratio 1 and 2, MXFP8 and BF16, with
  MCORE_CSA2_EARLY_KV_REDUCE_SCATTER, the CP halo switches (MCORE_DSV4_CP_HALO_ASYNC,
  MCORE_DSV4_CP_HALO_KV_BUFFER with MCORE_DSV4_CP_SHARED_ROPE_POSITIONS),
  MCORE_DSV4_SHARED_INPUT_QUANT, MCORE_DSV4_WQA_DGRAD_ACCUMULATE, MCORE_DSV4_WQB_WGRAD_OVERLAP, the
  measured CSA2 switches (MCORE_CSA2_FUSED_PAD_MASK among them) and the copy-kernel switches off and
  on: outputs, indexer losses, parameter gradients, main_grads and the input gradient, eagerly and
  replayed from one CUDA graph, against MCORE_CSA2_EARLY_KV_REDUCE_SCATTER alone (and everything
  off); the shared input quantization and wq_a's accumulating dgrad still happen in every layer;
* the order: the compressor stage before wq_b in the forward; in the backward both
  reduce-scatters launched before the KV and query up-projections' backward and waited for after
  it, then the compressor's backward; the CSA2 state each KV source leaves for its consumers.

Run with 4 ranks per node (the CP2 cases use the first 2 ranks' groups; CP4 needs 4).
"""

import importlib

import pytest
import torch

from megatron.core.extensions import te_dgrad_accumulate
from megatron.core.extensions import te_shared_input_quantization as shared_quant
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.experimental_attention_variant import csa2
from megatron.core.transformer.experimental_attention_variant import (
    deepseek_v4_hybrid_attention as attention,
)
from megatron.core.transformer.experimental_attention_variant.csa2 import CSA2State
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    csa2_early_compressor,
    csa2_indexer,
    csa2_kv_gather,
    fused_sparse_attention,
    packed_sparse_attention,
    thd_utils,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper,
)
from tests.unit_tests.determinism.kernels.harness import bytes_equal
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.experimental_attention_variant import (
    test_csa2_kv_gather_overlap as gather_tests,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_copy_nodes import (
    BLOCK_SIZE,
    BLOCKS,
    TOPK,
    _all_ranks_ok,
)

# (MCORE_CSA2_EARLY_KV_REDUCE_SCATTER, MCORE_CSA2_EARLY_COMPRESSOR); "base" is the reference.
MODES = {
    "base": (True, False),
    "early": (True, True),
    "default": (False, False),
    "compressor only": (False, True),  # needs the asynchronous reduce-scatter: no stage
}


def _set_mode(monkeypatch, name):
    early_reduce_scatter, early_compressor = MODES[name.split(" again")[0]]
    monkeypatch.setattr(csa2_kv_gather, "DEFER_KV_GATHER_WAIT", False)
    monkeypatch.setattr(csa2_kv_gather, "EARLY_KV_REDUCE_SCATTER", early_reduce_scatter)
    monkeypatch.setattr(csa2_early_compressor, "EARLY_COMPRESSOR", early_compressor)


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    """Every switch this module toggles off (also when exported) until a case sets it; a unit
    loss scale; NCCL_GRAPH_REGISTER=0 (as the launcher); TE's functions that the shared
    quantization, wq_a's accumulating dgrad and wq_b's wgrad overlap wrap restored afterwards; the
    compiled packed-layout helpers isolated between cases."""
    _set_mode(monkeypatch, "default")
    gather_tests._set_copy_kernels(monkeypatch, False)
    monkeypatch.setattr(attention, "_WQA_DGRAD_ACCUMULATE", False)
    monkeypatch.setattr(attention, "_SHARED_INPUT_QUANT", False)
    monkeypatch.setattr(attention, "_WQB_WGRAD_OVERLAP", False)
    monkeypatch.setenv("NCCL_GRAPH_REGISTER", "0")
    linear_module = importlib.import_module(te_dgrad_accumulate._TE_LINEAR_MODULE)
    monkeypatch.setattr(linear_module, "general_gemm", linear_module.general_gemm)
    monkeypatch.setattr(linear_module, "_linear_forward_impl", linear_module._linear_forward_impl)
    monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0))
    torch.compiler.reset()
    yield
    shared_quant._state.armed = None
    torch.compiler.reset()


def test_switch_is_off_by_default(monkeypatch):
    """Unset, the switch keeps the default path; it parses like every MCORE_* switch."""
    from megatron.core.env_flags import env_flag

    monkeypatch.delenv("MCORE_CSA2_EARLY_COMPRESSOR", raising=False)
    assert env_flag("MCORE_CSA2_EARLY_COMPRESSOR", False) is False
    monkeypatch.setenv("MCORE_CSA2_EARLY_COMPRESSOR", "1")
    assert env_flag("MCORE_CSA2_EARLY_COMPRESSOR", False) is True


def test_switch_without_the_early_reduce_scatter_is_logged(monkeypatch):
    """Without MCORE_CSA2_EARLY_KV_REDUCE_SCATTER the switch takes no layer (applies() needs
    both; MODES' "compressor only"): the module's import says so, once; set with it, or unset,
    the import says nothing. Runs fresh copies of the module (the imported one stays)."""
    import importlib.util
    import logging

    messages = []

    class _Collect(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    spec = importlib.util.find_spec(csa2_early_compressor.__name__)
    logger = logging.getLogger(csa2_early_compressor.__name__)
    handler, level = _Collect(level=logging.WARNING), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    logged = {}
    try:
        for early_compressor, early_reduce_scatter in (("1", False), ("1", True), ("0", False)):
            monkeypatch.setenv("MCORE_CSA2_EARLY_COMPRESSOR", early_compressor)
            monkeypatch.setattr(csa2_kv_gather, "EARLY_KV_REDUCE_SCATTER", early_reduce_scatter)
            del messages[:]
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            logged[early_compressor, early_reduce_scatter] = [
                m for m in messages if "MCORE_CSA2_EARLY_COMPRESSOR has no effect" in m
            ]
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    assert [len(logged[key]) for key in (("1", False), ("1", True), ("0", False))] == [1, 0, 0]
    assert "MCORE_CSA2_EARLY_KV_REDUCE_SCATTER" in logged["1", False][0]


class _State:
    """A stand-in for CSA2State (a plain attribute holder)."""


def test_stage_hand_off_is_checked():
    """A layer takes its stage only with the inputs the stage ran on, once, after taking its
    masked inputs; layers without a stage take nothing."""
    state = _State()
    x, qr = torch.zeros(4, 1, 8), torch.zeros(4, 6)
    stage = csa2_early_compressor._Stage(x, qr, "x masked", "qr masked", None, None, None)
    setattr(state, csa2_early_compressor.STAGES_ATTRIBUTE, {3: stage})
    assert csa2_early_compressor.masked_inputs(state, 2, x, qr.unsqueeze(1)) is None
    assert csa2_early_compressor.masked_inputs(None, 3, x, qr.unsqueeze(1)) is None
    assert csa2_early_compressor.take(state, 2) is None
    with pytest.raises(RuntimeError, match="did not take its masked inputs"):
        csa2_early_compressor.take(state, 3)
    setattr(state, csa2_early_compressor.STAGES_ATTRIBUTE, {3: stage})
    with pytest.raises(RuntimeError, match="other inputs"):
        csa2_early_compressor.masked_inputs(state, 3, x.clone(), qr.unsqueeze(1))
    stage.qr_masked = torch.zeros(4, 1, 6)
    assert csa2_early_compressor.masked_inputs(state, 3, x, qr.unsqueeze(1)) == (
        "x masked",
        stage.qr_masked,
    )
    with pytest.raises(RuntimeError, match="other inputs"):
        csa2_early_compressor.masked_inputs(state, 3, x, qr.unsqueeze(1))
    assert csa2_early_compressor.take(state, 3) is stage
    assert csa2_early_compressor.take(state, 3) is None


# ---- chained V4.1 TransformerLayers under CP (padding rows inside the halos) --------------------

# Full (KV and index source), index source, SWA, Full candidate source, Reindex and Reuse layers.
_RATIOS = (1, 1, 0, 1, 1, 1)
_KV_SOURCES, _INDEX_SOURCES, _CANDIDATE_SOURCE = [0, 3], [0, 1, 3, 4], 3

# 1024 rows in three documents of 224, 256 and 544 physical rows: the second and third cross the
# CP cuts (256, 512 and 768 under CP4; 512 under CP2), and the first two end in 10 padding rows
# that lie in the next ranks' halos (rows 214-223 in CP4 rank 1's, 470-479 in CP4 rank 2's and
# CP2 rank 1's), next to rows of the following document. At most 20 padding rows per rank (the
# measured config's MCORE_CSA2_PAD_ROW_CAPACITY=32).
_LOGICAL, _PHYSICAL, _MAX_SEQLEN, _ROWS = [0, 214, 460, 996], [0, 224, 480, 1024], 544, 1024

# (MCORE_DSV4_CP_HALO_ASYNC, MCORE_DSV4_CP_HALO_KV_BUFFER, MCORE_DSV4_CP_SHARED_ROPE_POSITIONS)
_HALOS = {
    "plain": (False, False, False),
    "async+buffer": (True, True, True),  # the measured config's
    "buffer": (False, True, True),
    "async": (True, False, False),
}


def _set_halo(monkeypatch, halo):
    halo_async, kv_buffer, positions = _HALOS[halo]
    monkeypatch.setattr(cp_utils, "HALO_ASYNC", halo_async)
    monkeypatch.setattr(attention, "_CP_HALO_KV_BUFFER", kv_buffer)
    monkeypatch.setattr(attention, "_CP_SHARED_ROPE_POSITIONS", positions)


def _set_csa2(monkeypatch, measured, sparse_pad_zero=True):
    """The measured config's CSA2 switches (all read at import; set as module attributes):
    MCORE_CSA2_CUDNN_INDEXER_LOSS, MCORE_CSA2_REUSE_INDICES, MCORE_CSA2_SHARED_KV,
    MCORE_CSA2_FUSED_PAD_MASK and MCORE_CSA2_REINDEX_CHUNK_ROWS=1024, all off unless ``measured``;
    and MCORE_CSA2_SPARSE_PAD_ZERO."""
    on = bool(measured)
    monkeypatch.setattr(csa2_indexer, "_CUDNN_INDEXER_LOSS", on)
    monkeypatch.setattr(csa2, "REUSE_INDICES", on)
    monkeypatch.setattr(csa2, "SHARED_KV", on)
    for module in (csa2, thd_utils, packed_sparse_attention, csa2_indexer):
        monkeypatch.setattr(module, "FUSED_PAD_MASK", on)
        monkeypatch.setattr(module, "SPARSE_PAD_ZERO", sparse_pad_zero)
    monkeypatch.setattr(csa2_indexer, "_REINDEX_CHUNK_ROWS", 1024 if on else None)


def _require_kernels():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the fused CSA2 kernels need an SM10x GPU")
    pytest.importorskip("cudnn")
    pytest.importorskip("flash_mla.cuda")
    pytest.importorskip("transformer_engine")


def _stack_case(monkeypatch, groups, *, ratio, mxfp8, recompute=False):
    """Build the chained layers once; return ``run(sync=True)``: one forward and backward with a
    fresh CSA2State, returning forward tensors (layer outputs, indexer losses) and every gradient
    (parameter grads, main_grads, input grad)."""
    from megatron.core.extensions.transformer_engine import TENorm
    from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
    from megatron.core.fp8_utils import get_fp8_context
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
        dsa_indexer_topk=TOPK,
        dsa_indexer_loss_coeff=0.01,
        dsa_indexer_use_sparse_loss=True,
        dsa_indexer_rotate_activation=False,
        dsa_indexer_precision="mxfp8" if mxfp8 else "bf16",
        dsa_kernel_backend="cudnn",
        dsv4_version="v4.1",
        csa2_kv_source_layers=_KV_SOURCES,
        csa2_index_source_layers=_INDEX_SOURCES,
        csa2_candidate_source_layer=_CANDIDATE_SOURCE,
        csa2_candidate_topk_blocks=BLOCKS,
        csa2_candidate_block_size=BLOCK_SIZE,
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

    def prefix(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=prefix(_LOGICAL),
        cu_seqlens_kv=prefix(_LOGICAL),
        cu_seqlens_q_padded=prefix(_PHYSICAL),
        cu_seqlens_kv_padded=prefix(_PHYSICAL),
        max_seqlen_q=_MAX_SEQLEN,
        max_seqlen_kv=_MAX_SEQLEN,
        cp_group=groups.cp,
    )
    local = _ROWS // cp_size
    rank = groups.cp.rank()
    generator = torch.Generator(device="cuda").manual_seed(99)
    whole = torch.randn(_ROWS, 1, 256, device="cuda", dtype=torch.bfloat16, generator=generator)
    x = whole[rank * local : (rank + 1) * local].clone().requires_grad_()
    params = dict(layers.named_parameters())
    for parameter in params.values():
        parameter.main_grad = torch.zeros(parameter.shape, dtype=torch.float32, device="cuda")
        parameter.grad_added_to_main_grad = False

    def run(sync=True):
        losses.clear()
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
        assert len(losses) == len(_INDEX_SOURCES), "each Full/Reindex layer reports a loss"
        return [y.detach().clone() for y in outputs] + list(losses), grads

    return run


def _unstable(reference, again):
    """Gradients that differ between two runs with the switches fixed, plus, with the Triton
    indexer loss, the indexer's K projection and norm (relaxed atomics; as test_csa2)."""
    unstable = {key for key, grad in reference[1].items() if not bytes_equal(grad, again[1][key])}
    if not csa2_indexer._CUDNN_INDEXER_LOSS:
        unstable |= {k for k in reference[1] if "indexer.linear_wk" in k or "indexer.k_norm" in k}
    return unstable


def _on_kv_path(key):
    """Gradients on the KV path (the KV projection, its norm and the input): always compared bit
    for bit, even if they varied between two runs with the switches fixed."""
    return key == "input" or "linear_kv_proj" in key or "kv_layernorm" in key


def _mismatches(name, result, reference, unstable):
    """The forward tensors and gradients of ``result`` that differ from ``reference``."""
    forward, grads = result[:2]
    bad = []
    if len(forward) != len(reference[0]):
        return [f"{name}: {len(forward)} forward tensors"]
    for index, (got, want) in enumerate(zip(forward, reference[0])):
        if not bytes_equal(got, want):
            bad.append(f"{name}: forward tensor {index}")
    if grads.keys() != reference[1].keys():
        return bad + [f"{name}: gradient keys"]
    for key, want in reference[1].items():
        if key in unstable and not _on_kv_path(key):
            scale = want.float().norm().clamp_min(1e-30)
            if (grads[key].float() - want.float()).norm() / scale >= 1e-2:
                bad.append(f"{name}: gradient {key}")
        elif not bytes_equal(grads[key], want):
            bad.append(f"{name}: gradient {key}")
    return bad


# cp size, ratio, MXFP8, CP halo switches (_HALOS) and the switches on: measured (the measured
# config's CSA2 switches), wqa (MCORE_DSV4_WQA_DGRAD_ACCUMULATE), sq
# (MCORE_DSV4_SHARED_INPUT_QUANT), wqb (MCORE_DSV4_WQB_WGRAD_OVERLAP), copy_kernels
# (MCORE_CSA2_COPY_KERNELS and MCORE_CSA2_FUSED_GROUP_MASKS).
_ALL = "measured wqa sq wqb copy_kernels"
CASES = {
    "cp2-r1-mxfp8-async+buffer-all": (2, 1, True, "async+buffer", _ALL),
    "cp2-r2-mxfp8-async+buffer-all": (2, 2, True, "async+buffer", _ALL),
    "cp2-r1-mxfp8-async+buffer-measured": (2, 1, True, "async+buffer", "measured"),
    "cp2-r1-bf16-async-wqa": (2, 1, False, "async", "measured wqa copy_kernels"),
    "cp2-r2-mxfp8-plain-default": (2, 2, True, "plain", ""),
    "cp2-r1-mxfp8-buffer-sq": (2, 1, True, "buffer", "measured sq wqb"),
    "cp4-r1-mxfp8-async+buffer-all": (4, 1, True, "async+buffer", _ALL),
    "cp4-r2-mxfp8-async-wqa": (4, 2, True, "async", "measured wqa wqb"),
    "cp4-r1-bf16-plain-wqa": (4, 1, False, "plain", "wqa"),
    "cp4-r2-mxfp8-async+buffer-all": (4, 2, True, "async+buffer", _ALL),
}


def _configure(monkeypatch, groups, case):
    """Set a case's switches and build its stack (wq_a's accumulating dgrad, the shared input
    quantization and wq_b's overlap opt their layers in at construction); return ``run``
    (_stack_case)."""
    _, ratio, mxfp8, halo, switches = CASES[case]
    on = set(switches.split())
    _set_halo(monkeypatch, halo)
    _set_csa2(monkeypatch, "measured" in on)
    gather_tests._set_copy_kernels(monkeypatch, "copy_kernels" in on)
    monkeypatch.setattr(attention, "_WQA_DGRAD_ACCUMULATE", "wqa" in on)
    monkeypatch.setattr(attention, "_SHARED_INPUT_QUANT", "sq" in on)
    monkeypatch.setattr(attention, "_WQB_WGRAD_OVERLAP", "wqb" in on)
    return _stack_case(monkeypatch, groups, ratio=ratio, mxfp8=mxfp8)


def _stages_expected(case, mode):
    """KV sources that take the stage per run: all but the forward's first CSA2 layer (layer 0:
    its own forward builds the packed layout)."""
    if MODES[mode.split(" again")[0]] != (True, True):
        return 0
    return len(_KV_SOURCES) - 1


def _counting(monkeypatch):
    """Count the stages taken, wq_a's routed and accumulated dgrads and the shared input
    quantizations (wq_a's into the shared buffers, wkv's from them) per run."""
    counts = {}
    run_stage = csa2_early_compressor.run

    def counted_run(*args, **kwargs):
        ran = run_stage(*args, **kwargs)
        counts["stages"] = counts.get("stages", 0) + int(ran)
        return ran

    monkeypatch.setattr(csa2_early_compressor, "run", counted_run)
    for role in ("first", "second"):
        original = getattr(shared_quant, f"_quantize_{role}")

        def counted_quantize(shared, quantizer, x, _original=original, _role=role):
            out = _original(shared, quantizer, x)
            if out is not None:
                counts[f"quant {_role}"] = counts.get(f"quant {_role}", 0) + 1
            return out

        monkeypatch.setattr(shared_quant, f"_quantize_{role}", counted_quantize)

    def counted(run, sync=True):
        counts.clear()
        before = dict(te_dgrad_accumulate.STATS)
        result = run(sync=sync)
        counts.update(
            {f"wqa {k}": te_dgrad_accumulate.STATS[k] - before[k] for k in before if k != "added"}
        )
        counts["wqa added"] = te_dgrad_accumulate.STATS["added"] - before["added"]
        return result, dict(counts)

    return counted


def _count_mismatches(case, mode, name, counts, reference):
    """The stage count expected for ``mode``; every other count (wq_a's routes, accumulations and
    fallbacks; the shared quantizations) as in the reference run, and nonzero where its switch
    acts."""
    bad = []
    want = _stages_expected(case, mode)
    if counts.get("stages", 0) != want:
        bad.append(f"{name}: {counts.get('stages', 0)} stages, expected {want}")
    others = {k: v for k, v in counts.items() if k != "stages"}
    if others != {k: v for k, v in reference.items() if k != "stages"}:
        bad.append(f"{name}: counts {others}, reference {reference}")
    _, _, mxfp8, halo, switches = CASES[case]
    on = set(switches.split())
    if "wqa" in on and counts.get("wqa accumulated", 0) != len(_RATIOS):
        bad.append(f"{name}: wq_a accumulated {counts.get('wqa accumulated', 0)} dgrads")
    if "sq" in on and mxfp8 and _HALOS[halo][1] and not counts.get("quant second"):
        bad.append(f"{name}: no shared input quantization")
    return bad


@pytest.mark.parametrize("case", list(CASES))
def test_stack_bit_identical(monkeypatch, case):
    """The stack with MCORE_CSA2_EARLY_KV_REDUCE_SCATTER alone (twice), with this switch (twice),
    with both off and with this switch alone: the same outputs, indexer losses and gradients, bit
    for bit; the stage runs in every KV source it should, and the shared input quantization and
    wq_a's accumulating dgrad act as without it."""
    _require_kernels()
    cp_size = CASES[case][0]
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        run = _configure(monkeypatch, groups, case)
        counted = _counting(monkeypatch)
        results, counts = {}, {}
        for name in ("base", "base again", "early", "early again", "default", "compressor only"):
            _set_mode(monkeypatch, name)
            results[name], counts[name] = counted(run)
        reference = results.pop("base")
        unstable = _unstable(reference, results["base again"])
        bad = []
        for name, result in results.items():
            bad += _mismatches(name, result, reference, unstable)
        for name, got in counts.items():
            bad += _count_mismatches(case, name, name, got, counts["base"])
        rank = groups.cp.rank()
        print(
            f"rank {rank}: gradients not reproducible with the switches fixed: {sorted(unstable)}"
        )
        assert _all_ranks_ok(not bad), f"rank {rank}: {bad}"
    finally:
        Utils.destroy_model_parallel()


# ---- the order of the forward stage, the reduce-scatters and the projections' backward ---------


def _record_projections(monkeypatch, log):
    """Log each layer's compressor stage, the forward and backward of its query up-projection
    (wq_b) and KV projection (wkv) and the backward of its compressor (its norm's node, the first
    of the compressor's nodes to run), on top of test_csa2_kv_gather_overlap's events (the
    gathers' joins, the reduce-scatters, the indexer calls and the indexer queries' backward)."""
    run_stage = csa2_early_compressor.run

    def logged_run(core, *args, **kwargs):
        ran = run_stage(core, *args, **kwargs)
        if ran:
            log.append(f"stage {core.layer_idx}")
        return ran

    monkeypatch.setattr(csa2_early_compressor, "run", logged_run)

    def hook(name, layer):
        def forward_hook(module, args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if name != "cmp":
                log.append(f"{name} {layer} fwd")
            if torch.is_grad_enabled() and tensor.grad_fn is not None:
                tensor.grad_fn.register_prehook(lambda grads: log.append(f"{name} {layer} bwd"))

        return forward_hook

    qkv = attention.DSv4HybridSelfAttention.get_query_key_value_tensors

    def hooked_qkv(self, *args, **kwargs):
        if not getattr(self, "_test_order_hooks", False):
            layer = self.core_attention.layer_idx
            self.linear_q_up_proj.register_forward_hook(hook("wqb", layer))
            self.linear_kv_proj.register_forward_hook(hook("wkv", layer))
            if self.core_attention.compressor is not None:
                self.core_attention.compressor.norm.register_forward_hook(hook("cmp", layer))
            self._test_order_hooks = True
        return qkv(self, *args, **kwargs)

    monkeypatch.setattr(
        attention.DSv4HybridSelfAttention, "get_query_key_value_tensors", hooked_qkv
    )


def _expected_order(mode, stage_layers):
    """The logged events of one forward and backward of the stack."""
    forward, backward = [], []
    for layer in range(len(_RATIOS)):
        if layer in stage_layers:
            forward.append(f"stage {layer}")
        forward += [f"wqb {layer} fwd", f"wkv {layer} fwd"]
        if layer in _KV_SOURCES:
            forward += ["ag-wait 128", f"indexer {layer}", "ag-wait 512"]
        elif layer in _INDEX_SOURCES:
            forward.append(f"indexer {layer}")
    for layer in reversed(range(len(_RATIOS))):
        projections = [f"wkv {layer} bwd", f"wqb {layer} bwd"]
        if layer in stage_layers:
            # Both reduce-scatters in flight while the KV and query up-projections' backward runs.
            backward += ["rs-async 512", f"q{layer} bwd", "rs-async 128"]
            backward += projections + ["rs-wait 128", "rs-wait 512", f"cmp {layer} bwd"]
        elif layer in _KV_SOURCES:
            backward += ["rs-async 512", f"q{layer} bwd", "rs 128", "rs-wait 512"]
            backward += [f"cmp {layer} bwd"] + projections
        elif layer in _INDEX_SOURCES:
            backward += [f"q{layer} bwd"] + projections
        else:
            backward += projections
    return forward + backward


_STATE_FIELDS = (
    "kv_source_layer",
    "index_source_layer",
    "candidate_source_layer",
    "fused_kv_owner",
    "global_kv",
    "global_kv_flat",
    "indexer_k",
    "indexer_k_flat",
    "global_indices",
    "candidates",
    "compressed_layout",
)


def _record_states(monkeypatch, snapshots):
    """Snapshot the CSA2 state each KV source leaves after _shared_global_attention."""
    shared = csa2.CompressedSparseAttention2._shared_global_attention

    def snapshot(self, x, qr, state, **kwargs):
        result = shared(self, x, qr, state, **kwargs)
        if self.is_kv_source:
            fields = {}
            for name in _STATE_FIELDS:
                value = getattr(state, name)
                if isinstance(value, torch.Tensor):
                    value = value.detach().clone()
                elif name == "compressed_layout" and value is not None:
                    value = (
                        type(value).__name__,
                        value.ratio,
                        value.capacity,
                        value.valid_groups.detach().clone(),
                        value.cu_seqlens_padded.detach().clone(),
                    )
                elif value is not None and not isinstance(value, int):
                    value = type(value).__name__
                fields[name] = value
            snapshots.append((self.layer_idx, fields))
        return result

    monkeypatch.setattr(csa2.CompressedSparseAttention2, "_shared_global_attention", snapshot)


def _same(a, b):
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return (
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and a.shape == b.shape
            and bytes_equal(a, b)
        )
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_same(u, v) for u, v in zip(a, b))
    return a == b


@pytest.mark.parametrize(
    "case", ["cp2-r1-mxfp8-async+buffer-all", "cp2-r2-mxfp8-plain-default", "cp2-r1-bf16-async-wqa"]
)
def test_stack_order(monkeypatch, case):
    """Where the stage runs and the reduce-scatters are launched and waited for: with the switch
    the compressor stage precedes wq_b in the forward, and in the backward both reduce-scatters
    are launched before the KV and query up-projections' backward and waited for after it, before
    the compressor's backward; without it, as MCORE_CSA2_EARLY_KV_REDUCE_SCATTER alone. Each KV
    source leaves the same CSA2 state for its consumers either way."""
    _require_kernels()
    if Utils.world_size < 2:
        pytest.skip("requires 2 ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        run = _configure(monkeypatch, groups, case)
        log, snapshots = [], {}
        gather_tests._record_order(monkeypatch, log)
        _record_projections(monkeypatch, log)
        states = []
        _record_states(monkeypatch, states)
        bad = []
        for name in ("base", "early"):
            _set_mode(monkeypatch, name)
            log.clear()
            states.clear()
            run()
            snapshots[name] = list(states)
            stages = _stages_expected(case, name)
            stage_layers = _KV_SOURCES[len(_KV_SOURCES) - stages :] if stages else []
            want = _expected_order(name, stage_layers)
            if log != want:
                bad.append(f"{name}: got {log}, want {want}")
        if [layer for layer, _ in snapshots["early"]] != [layer for layer, _ in snapshots["base"]]:
            bad.append(f"KV sources {snapshots}")
        for (layer, got), (_, want) in zip(snapshots["early"], snapshots["base"]):
            for field in _STATE_FIELDS:
                if not _same(got[field], want[field]):
                    bad.append(f"layer {layer}: state.{field} {got[field]} != {want[field]}")
        rank = groups.cp.rank()
        assert _all_ranks_ok(not bad), f"rank {rank}: {bad}"
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "case",
    [
        "cp2-r1-mxfp8-async+buffer-all",
        "cp4-r1-mxfp8-async+buffer-all",
        "cp2-r2-mxfp8-plain-default",
    ],
)
def test_stack_captures_in_one_cuda_graph(monkeypatch, case):
    """With the switch, the stack's forward and backward (the stage's gathers, the asynchronous
    reduce-scatters among the halo and CSA2 collectives) capture in one CUDA graph, as with
    ``--cuda-graph-impl full_iteration``, and the replays reproduce the eager run with
    MCORE_CSA2_EARLY_KV_REDUCE_SCATTER alone, bit for bit."""
    _require_kernels()
    cp_size = CASES[case][0]
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        run = _configure(monkeypatch, groups, case)
        counted = _counting(monkeypatch)
        _set_mode(monkeypatch, "base")
        (reference, reference_counts), (again, _) = counted(run), counted(run)
        unstable = _unstable(reference, again)
        _set_mode(monkeypatch, "early")
        eager, eager_counts = counted(run)  # also the eager warm-up of the stage's path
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
            captured, capture_counts = counted(run, sync=False)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        bad = _mismatches("eager", eager, reference, unstable)
        bad += _count_mismatches(case, "early", "eager", eager_counts, reference_counts)
        bad += _count_mismatches(case, "early", "capture", capture_counts, reference_counts)
        for index in range(2):
            graph.replay()
            torch.cuda.synchronize()
            replay = (
                [t.clone() for t in captured[0]],
                {k: g.clone() for k, g in captured[1].items()},
            )
            bad += _mismatches(f"replay {index}", replay, reference, unstable)
        del graph, captured
        rank = groups.cp.rank()
        assert _all_ranks_ok(not bad), f"rank {rank}: {bad}"
    finally:
        Utils.destroy_model_parallel()
