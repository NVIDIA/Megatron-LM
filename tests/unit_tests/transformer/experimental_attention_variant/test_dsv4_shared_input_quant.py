# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MCORE_DSV4_SHARED_INPUT_QUANT: DSv4 attention quantizes the input norm's output h to MXFP8 once
for its query down-projection (wq_a) and its KV projection (wkv).

wq_a reads h; wkv reads, under context parallelism, the 128 halo rows followed by h (with
MCORE_DSV4_CP_HALO_KV_BUFFER one buffer whose rows 128.. hold h), or h itself without it. With the
switch, the attention opts the two TE linears in to te_shared_input_quantization: wq_a's
quantization of h writes into rows 128.. of buffers sized for [halo; h], and wkv quantizes only
the halo rows and interleaves the two blocks' column-wise scale tiles. Every byte of both
quantizations equals TE's own, so everything downstream must be bit-identical. Checked on
chained V4.1 TransformerLayers (TE RMSNorm input norm, DSv4 attention with the CSA2 core and its
fused kernels; residual add) on packed documents that cross the CP cuts:

* a single Full layer and a stack of Full (KV and index source), index source, SWA, Full
  candidate source, Reindex and Reuse layers;
* CP 1, 2 and 4; MXFP8 primary weights (``--fp8-param-gather``) with
  MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE off and on, MXFP8 with BF16 weights, and BF16 (nothing to
  share); compress ratios 1 and 2;
* MCORE_DSV4_CP_HALO_KV_BUFFER and MCORE_DSV4_CP_HALO_ASYNC off and on (with the measured
  config's other halo and CSA2 switches); mla_up_proj recompute (no sharing);
* the switch off (twice) and on (twice): forward tensors (layer outputs, indexer losses),
  parameter gradients, main_grads and the input gradient match bit for bit, and on, every
  attention layer shares where it should (CP1 always, CP>1 with the halo KV buffer), eagerly and
  captured in one CUDA graph (as ``--cuda-graph-impl full_iteration``).

Run with 2 ranks per node (CP1 and CP2); the CP4 cases need 4. Run once with the measured
config's switches exported and once without (the norms: NVTE_NORM_FWD/BWD_USE_CUDNN=1).
"""

import dataclasses
import importlib

import pytest
import torch

from megatron.core.extensions import mxfp8_weight_swizzle_cache as swizzle_cache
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
    csa2_indexer,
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
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_copy_nodes import (
    BLOCK_SIZE,
    BLOCKS,
    TOPK,
    _all_ranks_ok,
)


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    """The switch off unless a case turns it on (also when exported); NCCL_GRAPH_REGISTER=0 (as
    the launcher); deterministic GEMMs; TE's functions restored afterwards (the switch and the
    swizzle cache wrap them); fresh compiled helpers."""
    monkeypatch.setattr(attention, "_SHARED_INPUT_QUANT", False)
    monkeypatch.setenv("NCCL_GRAPH_REGISTER", "0")
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    linear_module = importlib.import_module(shared_quant._TE_LINEAR_MODULE)
    monkeypatch.setattr(linear_module, "_linear_forward_impl", linear_module._linear_forward_impl)
    for name in swizzle_cache._TE_MODULES:
        module = importlib.import_module(name)
        monkeypatch.setattr(module, "quantize_weight", module.quantize_weight)
    torch.compiler.reset()
    yield
    shared_quant._state.armed = None
    torch.compiler.reset()


def test_switch_is_off_by_default(monkeypatch):
    """Unset, the switch keeps the default path; it parses like every MCORE_* switch."""
    from megatron.core.env_flags import env_flag

    monkeypatch.delenv("MCORE_DSV4_SHARED_INPUT_QUANT", raising=False)
    assert env_flag("MCORE_DSV4_SHARED_INPUT_QUANT", False) is False
    monkeypatch.setenv("MCORE_DSV4_SHARED_INPUT_QUANT", "1")
    assert env_flag("MCORE_DSV4_SHARED_INPUT_QUANT", False) is True


def test_head_rows_and_the_fallback_message(monkeypatch):
    """Where wq_a's input h lies in wkv's next input (_shared_input_head_rows): 0 without context
    parallelism, the halo rows where h sits behind them in the KV projection's buffer
    (MCORE_DSV4_CP_HALO_KV_BUFFER), else None (separate quantizations, the default path), which
    is logged once; None with the switch off and under mla_up_proj recompute."""
    import logging
    from types import SimpleNamespace

    def layer(cp_size, recompute=False):
        return SimpleNamespace(
            recompute_up_proj=recompute,
            pg_collection=SimpleNamespace(cp=SimpleNamespace(size=lambda: cp_size)),
            _dsv4_compress_ratio=4,
            config=SimpleNamespace(csa_window_size=128),
        )

    head_rows = attention.DSv4HybridSelfAttention._shared_input_head_rows
    rows = attention._cp_halo_rows(4, 128)
    in_buffer, copied = torch.zeros(rows + 6, 16)[rows:], torch.zeros(6, 16)
    messages = []

    class _Collect(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger(attention.__name__)
    handler, level = _Collect(level=logging.WARNING), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    attention._warn_shared_input_quant_unused.cache_clear()
    try:
        assert head_rows(layer(4), copied) is None  # the switch off (the fixture)
        monkeypatch.setattr(attention, "_SHARED_INPUT_QUANT", True)
        assert head_rows(layer(4, recompute=True), in_buffer) is None
        assert head_rows(layer(1), copied) == 0
        assert head_rows(layer(4), in_buffer) == rows
        assert not messages
        assert head_rows(layer(4), copied) is None  # torch.cat's copy: separate quantizations
        assert head_rows(layer(2), copied) is None
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        attention._warn_shared_input_quant_unused.cache_clear()
    assert len(messages) == 1
    assert "MCORE_DSV4_SHARED_INPUT_QUANT has no effect" in messages[0]


# ---- chained V4.1 TransformerLayers --------------------------------------------------------------

# name: (ratios, KV sources, index sources, candidate source)
_STACKS = {"single": ((1,), [0], [0], None), "stack": ((1, 1, 0, 1, 1, 1), [0, 3], [0, 1, 3, 4], 3)}

# 1024 rows in three documents of 224, 256 and 544 physical rows: the second and third cross the
# CP cuts (256, 512 and 768 under CP4; 512 under CP2), and the first two end in 10 padding rows
# that lie in the next ranks' halos. At most 20 padding rows per rank (the measured config's
# MCORE_CSA2_PAD_ROW_CAPACITY=32).
_LOGICAL, _PHYSICAL, _MAX_SEQLEN, _ROWS = [0, 214, 460, 996], [0, 224, 480, 1024], 544, 1024

# (MCORE_DSV4_CP_HALO_ASYNC, MCORE_DSV4_CP_HALO_KV_BUFFER, MCORE_DSV4_CP_SHARED_ROPE_POSITIONS)
_HALOS = {
    "plain": (False, False, False),
    "async+buffer": (True, True, True),  # the measured config's
    "async+positions": (True, False, True),
    "buffer": (False, True, True),
    "async+buffer-no-positions": (True, True, False),
}


def _set_halo(monkeypatch, halo):
    halo_async, kv_buffer, positions = _HALOS[halo]
    monkeypatch.setattr(cp_utils, "HALO_ASYNC", halo_async)
    monkeypatch.setattr(attention, "_CP_HALO_KV_BUFFER", kv_buffer)
    monkeypatch.setattr(attention, "_CP_SHARED_ROPE_POSITIONS", positions)
    return kv_buffer


def _set_csa2(monkeypatch, measured):
    """The measured config's CSA2 switches (read at import; set as module attributes):
    MCORE_CSA2_CUDNN_INDEXER_LOSS, MCORE_CSA2_REUSE_INDICES, MCORE_CSA2_SHARED_KV,
    MCORE_CSA2_FUSED_PAD_MASK and MCORE_CSA2_REINDEX_CHUNK_ROWS=1024; all off unless
    ``measured``."""
    on = bool(measured)
    monkeypatch.setattr(csa2_indexer, "_CUDNN_INDEXER_LOSS", on)
    monkeypatch.setattr(csa2, "REUSE_INDICES", on)
    monkeypatch.setattr(csa2, "SHARED_KV", on)
    for module in (csa2, thd_utils, packed_sparse_attention, csa2_indexer):
        monkeypatch.setattr(module, "FUSED_PAD_MASK", on)
    monkeypatch.setattr(csa2_indexer, "_REINDEX_CHUNK_ROWS", 1024 if on else None)


def _require_kernels():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the fused CSA2 kernels need an SM10x GPU")
    pytest.importorskip("cudnn")
    pytest.importorskip("flash_mla.cuda")
    pytest.importorskip("transformer_engine")


def _counting(monkeypatch, counts):
    """Count the shared quantizations that happened (first: wq_a into the shared buffers;
    second: wkv from them)."""
    for role in ("first", "second"):
        original = getattr(shared_quant, f"_quantize_{role}")

        def wrapper(shared, quantizer, x, _original=original, _role=role):
            out = _original(shared, quantizer, x)
            if out is not None:
                counts[_role] = counts.get(_role, 0) + 1
            return out

        monkeypatch.setattr(shared_quant, f"_quantize_{role}", wrapper)


def _flag_first_microbatch(modules):
    """As the schedule does at a step's first microbatch (its wgrads overwrite main_grad)."""
    for module in modules:
        if hasattr(module, "is_first_microbatch"):
            module.is_first_microbatch = True


def _stack_case(monkeypatch, groups, *, stack, ratio, precision, recompute=False):
    """Build the chained layers once, with the switch on at construction (the layers opt in;
    ``attention._SHARED_INPUT_QUANT`` is read again per forward, so runs can turn it off);
    return ``run(sync=True)``: one forward and backward with a fresh CSA2State, the first
    microbatch flagged, returning forward tensors (layer outputs, indexer losses), every gradient
    (parameter grads, main_grads, input grad) and the counts of shared quantizations."""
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

    ratios, kv_sources, index_sources, candidate_source = _STACKS[stack]
    mxfp8 = precision != "bf16"
    if mxfp8:
        import transformer_engine.pytorch as te

        available, reason = te.is_mxfp8_available(return_reason=True)
        if not available:
            pytest.skip(reason)
    # cuDNN's deterministic sparse-attention and indexer backward (as test_csa2's stacks).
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
    _counting(monkeypatch, counts)
    cp_size = groups.cp.size()
    quantization = {"fp8": "e4m3", "fp8_recipe": "mxfp8"} if mxfp8 else {}
    candidates = (
        dict(
            csa2_candidate_source_layer=candidate_source,
            csa2_candidate_topk_blocks=BLOCKS,
            csa2_candidate_block_size=BLOCK_SIZE,
        )
        if candidate_source is not None
        else {}
    )
    cfg = _make_config(
        num_layers=len(ratios),
        hidden_size=256,
        num_attention_heads=64,
        v_head_dim=512,
        qk_pos_emb_head_dim=64,
        q_lora_rank=128,
        output_projection_groups=8,
        output_projection_lora_rank=64,
        csa_compress_ratios=[r * ratio for r in ratios],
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
        csa2_kv_source_layers=kv_sources,
        csa2_index_source_layers=index_sources,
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
        **candidates,
        **quantization,
    )
    if precision == "mxfp8-param":
        # MXFP8 primary weights (--fp8-param-gather), built on the GPU as Megatron does.
        cfg = dataclasses.replace(cfg, use_cpu_initialization=False, fp8_param=True)
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        monkeypatch.setattr(
            FP8GlobalStateManager.quantization_state, "skip_fp8_weight_update_tensor", None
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
    # The layers opt in when they are built with the switch on.
    monkeypatch.setattr(attention, "_SHARED_INPUT_QUANT", True)
    with get_fp8_context(cfg, 0, is_init=True):
        layers = torch.nn.ModuleList(
            build_module(spec, config=cfg, layer_number=i + 1, pg_collection=groups)
            for i in range(len(ratios))
        ).cuda()
    monkeypatch.setattr(attention, "_SHARED_INPUT_QUANT", False)
    for layer in layers:
        self_attention = layer.self_attention
        for module in (self_attention.linear_q_down_proj, self_attention.linear_kv_proj):
            assert getattr(module, shared_quant.ENABLED_ATTR, None) is not None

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
        counts.clear()
        layers.zero_grad(set_to_none=True)
        for parameter in params.values():
            parameter.main_grad.zero_()
            parameter.grad_added_to_main_grad = False
        x.grad = None
        _flag_first_microbatch(layers.modules())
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
        # grouped projection) returns a placeholder .grad.
        grads = {
            n: p.grad.clone()
            for n, p in params.items()
            if p.grad is not None and not p.grad_added_to_main_grad
        }
        grads.update({f"{n}.main_grad": p.main_grad.clone() for n, p in params.items()})
        grads["input"] = x.grad.clone()
        assert len(losses) == len(index_sources), "each Full/Reindex layer reports a loss"
        return [y.detach().clone() for y in outputs] + list(losses), grads, dict(counts)

    return layers, run


def _unstable(reference, again):
    """Gradients that differ between two runs with the switches fixed, plus, with the Triton
    indexer loss, the indexer's K projection and norm (relaxed atomics; as test_csa2)."""
    unstable = {key for key, grad in reference[1].items() if not bytes_equal(grad, again[1][key])}
    if not csa2_indexer._CUDNN_INDEXER_LOSS:
        unstable |= {k for k in reference[1] if "indexer.linear_wk" in k or "indexer.k_norm" in k}
    return unstable


def _on_path(key):
    """Gradients on the switch's path (the two projections, the input norm and the input):
    always compared bit for bit, even if they varied between two runs with the switches fixed."""
    return (
        key == "input"
        or "linear_q_down_proj" in key
        or "linear_kv_proj" in key
        or "input_layernorm" in key
    )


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
        if key in unstable and not _on_path(key):
            scale = want.float().norm().clamp_min(1e-30)
            if (grads[key].float() - want.float()).norm() / scale >= 1e-2:
                bad.append(f"{name}: gradient {key}")
        elif not bytes_equal(grads[key], want):
            bad.append(f"{name}: gradient {key}")
    return bad


def _expected_counts(on, layers, cp_size, kv_buffer, precision, recompute):
    """Shared quantizations per run: one wq_a quantization into the shared buffers and one wkv
    quantization from them per attention layer, where the switch applies: MXFP8, no mla_up_proj
    recompute, and wkv's input is h itself (CP1) or the halo rows in front of h's memory (the
    halo KV buffer)."""
    shares = on and precision != "bf16" and not recompute and (cp_size == 1 or kv_buffer)
    return {"first": layers if shares else 0, "second": layers if shares else 0}


@pytest.mark.parametrize(
    "cp_size,stack,ratio,precision,swizzle,halo,measured,recompute",
    [
        # The measured config: MXFP8 primary weights with the swizzle cache and its halo switches.
        (2, "stack", 1, "mxfp8-param", True, "async+buffer", True, False),
        (2, "stack", 2, "mxfp8-param", True, "async+buffer", True, False),
        (2, "single", 1, "mxfp8-param", False, "async+buffer", True, False),
        (2, "stack", 1, "mxfp8", False, "buffer", False, False),
        (2, "stack", 1, "mxfp8-param", True, "async+buffer-no-positions", True, False),
        (2, "stack", 1, "mxfp8-param", True, "async+positions", True, False),
        (2, "stack", 2, "mxfp8", False, "plain", False, False),
        (2, "stack", 1, "bf16", False, "async+buffer", True, False),
        (2, "stack", 1, "mxfp8-param", True, "async+buffer", True, True),
        (1, "stack", 1, "mxfp8-param", True, "async+buffer", True, False),
        (1, "single", 2, "mxfp8", False, "plain", False, False),
        (4, "stack", 1, "mxfp8-param", True, "async+buffer", True, False),
        (4, "stack", 2, "mxfp8-param", False, "buffer", False, False),
        (2, "stack", 1, "mxfp8-param", False, "async+buffer", True, False),
        (4, "stack", 2, "mxfp8-param", True, "async+buffer", True, False),
    ],
    ids=[
        "cp2-r1-param-swizzle-async+buffer",
        "cp2-r2-param-swizzle-async+buffer",
        "cp2-single-param-async+buffer",
        "cp2-r1-mxfp8-buffer-default",
        "cp2-r1-param-swizzle-async+buffer-no-positions",
        "cp2-r1-param-swizzle-async+positions",
        "cp2-r2-mxfp8-plain-default",
        "cp2-r1-bf16-async+buffer",
        "cp2-r1-param-swizzle-async+buffer-recompute",
        "cp1-r1-param-swizzle-async+buffer",
        "cp1-single-r2-mxfp8-plain-default",
        "cp4-r1-param-swizzle-async+buffer",
        "cp4-r2-param-buffer-default",
        "cp2-r1-param-async+buffer",
        "cp4-r2-param-swizzle-async+buffer",
    ],
)
def test_stack_bit_identical(
    monkeypatch, cp_size, stack, ratio, precision, swizzle, halo, measured, recompute
):
    """Chained V4.1 layers, the switch off (twice) and on (twice): the same outputs, indexer
    losses and gradients, bit for bit; on, every attention layer shares h's quantization where
    the switch applies."""
    _require_kernels()
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        kv_buffer = _set_halo(monkeypatch, halo)
        _set_csa2(monkeypatch, measured)
        monkeypatch.setattr(swizzle_cache, "MXFP8_WEIGHT_SWIZZLE_CACHE", swizzle)
        layers, run = _stack_case(
            monkeypatch, groups, stack=stack, ratio=ratio, precision=precision, recompute=recompute
        )
        results = {}
        for name in ("off", "off again", "on", "on again"):
            monkeypatch.setattr(attention, "_SHARED_INPUT_QUANT", name.startswith("on"))
            results[name] = run()
        reference = results.pop("off")
        unstable = _unstable(reference, results["off again"])
        bad = []
        for name, result in results.items():
            bad += _mismatches(name, result, reference, unstable)
            expected = _expected_counts(
                name.startswith("on"), len(layers), cp_size, kv_buffer, precision, recompute
            )
            got = {key: result[2].get(key, 0) for key in expected}
            if got != expected:
                bad.append(f"{name}: shared quantizations {got}, expected {expected}")
        rank = groups.cp.rank()
        print(
            f"rank {rank}: gradients not reproducible with the switches fixed: {sorted(unstable)}"
        )
        assert _all_ranks_ok(not bad), f"rank {rank}: {bad}"
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "cp_size,precision,swizzle,halo",
    [
        (1, "mxfp8-param", True, "async+buffer"),
        (2, "mxfp8-param", True, "async+buffer"),
        (2, "mxfp8", False, "buffer"),
        (4, "mxfp8-param", True, "async+buffer"),
    ],
    ids=[
        "cp1-param-swizzle",
        "cp2-param-swizzle-async+buffer",
        "cp2-mxfp8-buffer",
        "cp4-async+buffer",
    ],
)
def test_stack_captures_in_one_cuda_graph(monkeypatch, cp_size, precision, swizzle, halo):
    """With the switch on, the stack's forward and backward capture in one CUDA graph (as with
    ``--cuda-graph-impl full_iteration``: thread-local capture mode, the halo SendRecvs inside)
    and the replays reproduce the eager run with the switch off, bit for bit."""
    _require_kernels()
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        kv_buffer = _set_halo(monkeypatch, halo)
        _set_csa2(monkeypatch, True)
        monkeypatch.setattr(swizzle_cache, "MXFP8_WEIGHT_SWIZZLE_CACHE", swizzle)
        layers, run = _stack_case(monkeypatch, groups, stack="stack", ratio=1, precision=precision)
        reference, again = run(), run()
        unstable = _unstable(reference, again)
        monkeypatch.setattr(attention, "_SHARED_INPUT_QUANT", True)
        eager = run()  # also the eager warm-up of the switch's path before the capture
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
        bad = _mismatches("eager on", eager, reference, unstable)
        expected = _expected_counts(True, len(layers), cp_size, kv_buffer, precision, False)
        for name, counts in (("eager on", eager[2]), ("capture", captured[2])):
            got = {key: counts.get(key, 0) for key in expected}
            if got != expected:
                bad.append(f"{name}: shared quantizations {got}, expected {expected}")
        for index in range(2):
            graph.replay()
            torch.cuda.synchronize()
            replay = (
                [t.clone() for t in captured[0]],
                {k: g.clone() for k, g in captured[1].items()},
            )
            bad += _mismatches(f"replay {index}", replay, reference, unstable)
        del graph, captured
        assert _all_ranks_ok(not bad), f"rank {groups.cp.rank()}: {bad}"
    finally:
        Utils.destroy_model_parallel()
