# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MCORE_CSA2_COPY_KERNELS and MCORE_CSA2_FUSED_GROUP_MASKS against the default path.

Both switches (read once at import; the tests set the module attributes) remove device-to-device
memcpy nodes from CSA2's captured CUDA graphs without changing a value:

* MCORE_CSA2_COPY_KERNELS (thd_utils.COPY_KERNELS, imported by name into csa2 and csa2_candidates)
  masks the integer metadata that the code has just computed in place instead of through
  masked_fill's copy (the packed token metadata, the compression layouts, the CP compression layout
  and projection maps, the indexer's visible counts), builds the backward lengths with one
  torch.where, copies the shared-KV buffer's head and tail, the packed causal offsets and the
  layout's prefix snapshots with a copy kernel, and lets the candidate source write each chunk's
  selections straight into its output rows.
* MCORE_CSA2_FUSED_GROUP_MASKS (thd_utils.FUSED_GROUP_MASKS, imported by name into csa2 and
  csa2_context_parallel) runs the compressor's and the indexer's own row masks with the MaskRows
  kernel of MCORE_CSA2_FUSED_PAD_MASK, forward and backward.

Checked, each against the default path bit for bit: the layouts and maps (CPU and GPU; packed
documents with padding rows and unassigned capacity, CP 1, 2 and 4 with stand-in groups, ratio 1
and 2), the sequence-major gather of the shared K and its gradient, the indexer inputs, the backward
lengths, the row masks (NaN, infinities and signed zeros in masked rows), the cuDNN ratio-2 pooling
with the fused masks and the candidate source writing in place; then CSA2 stacks with the real
kernels and the measured config's CSA2 switches (REUSE_INDICES, SHARED_KV, FUSED_PAD_MASK,
CUDNN_INDEXER_LOSS and REINDEX_CHUNK_ROWS), the indexer loss on: every attention kernel call gets
the same inputs and outputs, losses, selections and all gradients match with the switches off and
on, at CP 1 and CP 2, eagerly and replayed from one CUDA graph, whose memcpy nodes the switches
remove; and chained V4.1 TransformerLayers (TE norms and linears, DSv4 attention with the CP halo
switches, CP 2) eagerly and captured in one CUDA graph.
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from megatron.core.env_flags import env_flag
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
    csa2_candidates,
    csa2_context_parallel,
    csa2_indexer,
    fused_sparse_attention,
    packed_sparse_attention,
    thd_utils,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper,
)
from tests.unit_tests.determinism.kernels.harness import bytes_equal, seeded
from tests.unit_tests.test_utilities import Utils

COPY_MODULES = (thd_utils, csa2, csa2_candidates)
MASK_MODULES = (thd_utils, csa2, csa2_context_parallel)
# (MCORE_CSA2_COPY_KERNELS, MCORE_CSA2_FUSED_GROUP_MASKS)
SETTINGS = {
    "off": (False, False),
    "copy": (True, False),
    "masks": (False, True),
    "both": (True, True),
}


def _set(monkeypatch, name):
    copy, masks = SETTINGS[name.split()[0]]
    for module in COPY_MODULES:
        monkeypatch.setattr(module, "COPY_KERNELS", copy)
    for module in MASK_MODULES:
        monkeypatch.setattr(module, "FUSED_GROUP_MASKS", masks)


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    """Start from both switches off (also when exported) and a unit loss scale."""
    _set(monkeypatch, "off")
    monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0))


def test_switches_are_off_by_default(monkeypatch):
    for name in ("MCORE_CSA2_COPY_KERNELS", "MCORE_CSA2_FUSED_GROUP_MASKS"):
        monkeypatch.delenv(name, raising=False)
        assert env_flag(name, False) is False
        monkeypatch.setenv(name, "1")
        assert env_flag(name, False) is True


# ---- layouts, maps and indexer inputs ------------------------------------------------------------

# Packed inputs of 1024 physical rows: logical prefixes, physical prefixes, max_seqlen.
PACKINGS = {
    # Two documents with padding rows; the second crosses every CP cut.
    "two-docs": ([0, 360, 1000], [0, 384, 1024], 640),
    # Three documents with padding rows and 128 rows of unassigned capacity at the end.
    "tail": ([0, 200, 450, 830], [0, 224, 480, 896], 416),
    # Odd lengths: incomplete compression groups, odd padding and a one-token document.
    "odd": ([0, 37, 290, 291, 990], [0, 64, 320, 322, 1023], 701),
}
ROWS = 1024


def _params(packing, device, cp_group=None):
    logical, physical, max_seqlen = PACKINGS[packing]

    def prefix(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=prefix(logical),
        cu_seqlens_kv=prefix(logical),
        cu_seqlens_q_padded=prefix(physical),
        cu_seqlens_kv_padded=prefix(physical),
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
        cp_group=cp_group,
    )


def _layout(packing, cp, rank, device):
    group = SimpleNamespace(size=lambda: cp, rank=lambda: rank)
    return thd_utils.build_csa2_thd_layout(_params(packing, device), ROWS // cp, cp_group=group)


def _fields(value, prefix="layout"):
    """Every tensor (and host field) of a layout dataclass, recursively."""
    out = {}
    if dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            out.update(_fields(getattr(value, field.name), f"{prefix}.{field.name}"))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            out.update(_fields(item, f"{prefix}[{index}]"))
    else:
        out[prefix] = value
    return out


def _assert_same(got, want, what):
    got, want = _fields(got, what), _fields(want, what)
    assert got.keys() == want.keys()
    for key, value in want.items():
        if isinstance(value, torch.Tensor):
            assert bytes_equal(got[key], value), key
            assert got[key].shape == value.shape and got[key].dtype == value.dtype, key
        else:
            assert got[key] == value, key


def _cp_layouts(monkeypatch, packing, cp, rank, ratio, device, halo):
    """The token layout, its compression layout and (CP > 1) the CP compression layout."""
    layout = _layout(packing, cp, rank, device)
    compressed = layout.for_compression(ratio)
    cp_layout = (
        csa2_context_parallel.build_csa2_cp_compression_layout(layout, ratio, halo)
        if cp > 1
        else None
    )
    rows = torch.arange(-halo, layout.total_tokens, device=device) + layout.global_start
    metadata = thd_utils.get_thd_token_metadata(layout.cu_seqlens, layout.cu_seqlens_padded, rows)
    return layout, compressed, cp_layout, metadata


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("cp", [1, 2, 4])
@pytest.mark.parametrize("packing", list(PACKINGS))
def test_layouts_and_maps_match(monkeypatch, packing, cp, ratio, device):
    """MCORE_CSA2_COPY_KERNELS: the token layout, its compression layout, the CP compression layout
    with its gather map, the token metadata of halo rows and the CP projection maps."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from megatron.core.ops.attention.csa.compressor_projection import cp_projection_maps

    halo = 8
    for rank in range(cp):
        results = {}
        for name in ("off", "copy"):
            _set(monkeypatch, name)
            layout, compressed, cp_layout, metadata = _cp_layouts(
                monkeypatch, packing, cp, rank, ratio, device, halo
            )
            maps = None
            if cp_layout is not None:
                maps = cp_projection_maps(
                    cp_layout.local.source_indices,
                    cp_layout.local.valid_groups,
                    halo,
                    ratio,
                    layout.total_tokens,
                    inplace=csa2.COPY_KERNELS,
                )
            results[name] = (layout, compressed, cp_layout, metadata, maps)
        _assert_same(results["copy"], results["off"], f"cp{cp} rank {rank}")
        if cp_layout is not None:
            assert bool((cp_layout.local.valid_groups == 0).any()), "degenerate: no invalid group"


def _special_rows(shape, dtype, device="cuda"):
    """Random rows with NaN, infinities and signed zeros mixed in."""
    values = torch.randn(shape, device=device).to(dtype)
    flat = values.view(-1)
    special = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0], device=device)
    flat[::7] = special[torch.arange(flat[::7].numel(), device=device) % 4].to(dtype)
    return values


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("cp", [2, 4])
@pytest.mark.parametrize("packing", ["two-docs", "tail"])
def test_sequence_major_gather_matches(monkeypatch, packing, cp, ratio):
    """MCORE_CSA2_FUSED_GROUP_MASKS: the shared K's sequence-major gather (to_sequence_major),
    forward and backward, for the global KV [C, 1, 512] and the indexer K [C, 1, 128]."""
    pytest.importorskip("triton")
    seeded()
    for rank in range(cp):
        _, _, cp_layout, _ = _cp_layouts(monkeypatch, packing, cp, rank, ratio, "cuda", 8)
        for dim in (512, 128):
            gathered = _special_rows((cp * cp_layout.local.capacity, 1, dim), torch.bfloat16)
            upstream = _special_rows((cp_layout.global_layout.capacity, 1, dim), torch.bfloat16)
            results = {}
            for name in ("off", "masks"):
                _set(monkeypatch, name)
                leaf = gathered.clone().requires_grad_()
                out = cp_layout.to_sequence_major(leaf)
                out.backward(upstream)
                results[name] = (out.detach(), leaf.grad)
            for got, want in zip(results["masks"], results["off"]):
                assert bytes_equal(got, want), (rank, dim)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("cp", [1, 2])
def test_indexer_inputs_match(monkeypatch, cp, ratio, device):
    """MCORE_CSA2_COPY_KERNELS: prepare_csa2_indexer_inputs (visible counts) and the packed
    prefixes, causal offsets and compact Top-K metadata derived from them."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    seeded()
    for rank in range(cp):
        layout = _layout("tail", cp, rank, device)
        compressed = layout.for_compression(ratio)
        q = torch.randn(layout.total_tokens, 4, 16, device=device).bfloat16()
        w = torch.randn(layout.total_tokens, 4, device=device).bfloat16()
        k = torch.randn(compressed.capacity, 16, device=device).bfloat16()
        results = {}
        for name in ("off", "copy"):
            _set(monkeypatch, name)
            inputs = csa2_indexer.prepare_csa2_indexer_inputs(
                q, k, w, ratio, None, layout, compressed
            )
            results[name] = (
                inputs.starts,
                inputs.visible,
                inputs.valid,
                inputs.packed_metadata,
                inputs.packed_causal_offsets,
                inputs.compact_topk_metadata,
            )
        _assert_same(results["copy"], results["off"], f"rank {rank}")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_backward_lengths_match(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    seeded()
    lengths = torch.randint(0, 40, (300,), dtype=torch.int32, device=device)
    padding = torch.rand(300, device=device) < 0.3
    results = {}
    for name in ("off", "copy"):
        _set(monkeypatch, name)
        metadata = packed_sparse_attention.SparseIndexMetadata(
            torch.zeros(300, 8, dtype=torch.int32, device=device), lengths, padding
        )
        results[name] = metadata.backward_length()
        assert metadata.backward_length() is results[name], "built once"
    assert bytes_equal(results["copy"], results["off"])
    assert bytes_equal(lengths, lengths.clone()), "the input is not modified"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((257, 1, 512), torch.bfloat16),  # global KV / latents
        ((257, 1, 128), torch.bfloat16),  # indexer K
        ((129, 2, 1, 512), torch.bfloat16),  # ratio-2 pooling inputs
        ((3, 1, 5120), torch.bfloat16),  # CP halo rows
        ((65, 3), torch.float32),
        ((33, 5), torch.int8),
    ],
)
def test_group_row_mask_matches_masked_fill(shape, dtype):
    """thd_utils.mask_group_rows (MaskRows) against masked_fill, forward and backward, with NaN,
    infinities and signed zeros in the masked rows of the input and the upstream gradient; a
    non-contiguous input falls back to masked_fill."""
    pytest.importorskip("triton")
    seeded()
    valid = torch.rand(shape[0], device="cuda") < 0.6
    valid[0], valid[-1] = False, True
    values = (
        _special_rows(shape, dtype)
        if dtype.is_floating_point
        else (torch.randint(-9, 9, shape, device="cuda").to(dtype))
    )
    invalid = ~valid.view(-1, *[1] * (len(shape) - 1))
    if dtype.is_floating_point:
        upstream = _special_rows(shape, dtype)
        leaves = [values.clone().requires_grad_() for _ in range(2)]
        outs = [thd_utils.mask_group_rows(leaves[0], valid), leaves[1].masked_fill(invalid, 0)]
        for out in outs:
            out.backward(upstream)
        assert bytes_equal(outs[0].detach(), outs[1].detach())
        assert bytes_equal(leaves[0].grad, leaves[1].grad)
    else:
        assert bytes_equal(thd_utils.mask_group_rows(values, valid), values.masked_fill(invalid, 0))
    strided = values.transpose(0, -1) if len(shape) > 1 else values
    if not strided.is_contiguous():
        valid_t = torch.rand(strided.shape[0], device="cuda") < 0.5
        want = strided.masked_fill(~valid_t.view(-1, *[1] * (strided.ndim - 1)), 0)
        assert bytes_equal(thd_utils.mask_group_rows(strided, valid_t), want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("padded", [False, True])
def test_cudnn_r2_pool_with_fused_masks_matches(padded):
    """The cuDNN ratio-2 pooling with mask_rows=mask_group_rows: the same pooled values and
    projection gradients as its masked_fill path, forward and backward."""
    from megatron.core.ops.attention.csa.cudnn_pooling import get_cudnn_r2_pool

    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("cuDNN pooling needs SM100+")
    pytest.importorskip("cudnn")
    pool = get_cudnn_r2_pool()
    if pool is None:
        pytest.skip("cuDNN pooling unavailable")
    seeded()
    groups = 129
    kv = (
        _special_rows((2 * groups, 1, 512), torch.bfloat16)
        if padded
        else (torch.randn(2 * groups, 1, 512, device="cuda").bfloat16())
    )
    gate = torch.randn(2 * groups, 1, 512, device="cuda").bfloat16()
    valid = torch.rand(groups, device="cuda") < 0.7
    if padded:
        # Masked groups may hold anything; valid groups must stay finite for cuDNN's softmax.
        kv[valid.repeat_interleave(2)] = torch.randn(
            int(valid.sum()) * 2, 1, 512, device="cuda"
        ).bfloat16()
    upstream = torch.randn(groups, 1, 512, device="cuda").bfloat16()
    results = []
    for fused in (False, True):
        leaves = [kv.clone().requires_grad_(), gate.clone().requires_grad_()]
        kwargs = {"mask_rows": thd_utils.mask_group_rows} if fused else {}
        pooled = pool(*leaves, torch.bfloat16, valid, **kwargs)
        assert pooled is not None
        pooled.backward(upstream)
        results.append((pooled.detach(), leaves[0].grad, leaves[1].grad))
    for got, want in zip(results[1], results[0]):
        assert bytes_equal(got, want)


# ---- the candidate source writing each chunk's selections in place ------------------------------


def _require_selection_kernels():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the fused CSA2 selection kernels need an SM10x GPU")
    pytest.importorskip("cudnn")
    fused_sparse_attention._ensure_dsa_namespace()


@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("cp", [1, 2])
def test_candidate_source_writes_rows_in_place(monkeypatch, cp, ratio, precision):
    """MCORE_CSA2_COPY_KERNELS: fused_candidate_blocks' chunks (48 rows) write their token Top-K
    and candidate blocks straight into the output rows; the same bits as copying them."""
    _require_selection_kernels()
    if precision == "mxfp8":
        pytest.importorskip("transformer_engine")
    monkeypatch.setattr(csa2_indexer, "_QUERY_CHUNK_SIZE", 48)
    seeded()
    layout = _layout("two-docs", cp, cp - 1, "cuda")
    compressed = layout.for_compression(ratio)
    q = torch.randn(layout.total_tokens, 32, 128, device="cuda").bfloat16()
    w = torch.randn(layout.total_tokens, 32, device="cuda").bfloat16()
    k = torch.randn(compressed.capacity, 128, device="cuda").bfloat16()
    q[~layout.valid_tokens] = 0
    w[~layout.valid_tokens] = 0
    k[~compressed.valid_groups] = 0
    inputs = csa2_indexer.prepare_csa2_indexer_inputs(q, k, w, ratio, None, layout, compressed)
    results = {}
    for name in ("off", "copy"):
        _set(monkeypatch, name)
        tokens, blocks = csa2_candidates.fused_candidate_blocks(
            inputs, topk_blocks=8, block_size=8, precision=precision, token_topk=32
        )
        results[name] = (tokens, blocks.indices, blocks.lengths)
    assert bool((results["off"][0] >= 0).any()), "degenerate test: nothing selected"
    for got, want in zip(results["copy"], results["off"]):
        assert bytes_equal(got, want)


# ---- CSA2 stacks with the real kernels and the measured config's switches -----------------------


def _set_measured(monkeypatch):
    """The measured config's CSA2 switches: MCORE_CSA2_REUSE_INDICES, MCORE_CSA2_SHARED_KV,
    MCORE_CSA2_FUSED_PAD_MASK and MCORE_CSA2_REINDEX_CHUNK_ROWS=1024 (the stack sets
    MCORE_CSA2_CUDNN_INDEXER_LOSS, cudnn_loss)."""
    monkeypatch.setattr(csa2, "REUSE_INDICES", True)
    monkeypatch.setattr(csa2, "SHARED_KV", True)
    for module in (csa2, thd_utils, packed_sparse_attention, csa2_indexer):
        monkeypatch.setattr(module, "FUSED_PAD_MASK", True)
    monkeypatch.setattr(csa2_indexer, "_REINDEX_CHUNK_ROWS", 1024)


def _count_fused_calls(monkeypatch):
    """Count the copy kernels and MaskRows launches of the switched paths."""
    from megatron.core.ops.attention.csa import device_copy, padding_rows

    counts = {"copy": 0, "mask": 0}
    copy, apply = device_copy.copy_, padding_rows.MaskRows.apply

    def counting_copy(*args, **kwargs):
        counts["copy"] += 1
        return copy(*args, **kwargs)

    def counting_mask(*args, **kwargs):
        counts["mask"] += 1
        return apply(*args, **kwargs)

    monkeypatch.setattr(device_copy, "copy_", counting_copy)
    monkeypatch.setattr(padding_rows.MaskRows, "apply", counting_mask)
    return counts


def _graph_node_types(graph):
    runtime = pytest.importorskip("cuda.bindings.runtime")
    raw = graph.raw_cuda_graph()
    _, _, count = runtime.cudaGraphGetNodes(raw, numNodes=0)
    _, nodes, _ = runtime.cudaGraphGetNodes(raw, numNodes=count)
    types = {}
    for node in nodes:
        kind = str(runtime.cudaGraphNodeGetType(node)[1]).split(".")[-1]
        types[kind] = types.get(kind, 0) + 1
    return types


def _memcpy_nodes(types):
    return sum(n for kind, n in types.items() if "Memcpy" in kind)


def _all_ranks_ok(ok):
    """Whether ``ok`` holds on every rank (collect before asserting, so that a failing rank
    cannot leave its partner waiting in a SendRecv)."""
    flag = torch.tensor([1 if ok else 0], device="cuda")
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    return bool(flag.item())


def _core_stack_off_vs_on(monkeypatch, *, cp=None, **case):
    """test_csa2's CSA2 stack (Full, Reindex, SWA, Reuse, Full, Reindex, Reuse) with the measured
    switches (_set_measured), both switches off (twice), each on alone and both on (twice): every
    attention kernel call gets the same inputs, and outputs, losses, selections and gradients
    match bit for bit (gradients that differ run to run with the switches fixed keep test_csa2's
    tolerance)."""
    from tests.unit_tests.transformer.experimental_attention_variant import test_csa2 as base

    run = base._stack_case(monkeypatch, cp=cp, **case)
    _set_measured(monkeypatch)
    counts = _count_fused_calls(monkeypatch)
    results, fused = {}, {}
    for name in ("off", "off again", "copy", "masks", "both", "both again"):
        _set(monkeypatch, name)
        counts.update(copy=0, mask=0)
        results[name] = run()
        fused[name] = dict(counts)
    reference = results["off"]
    for selected in reference[0][len(base._RATIOS) + len(base._INDEX_SOURCES) :]:
        assert bool((selected >= 0).any()), "degenerate test: nothing selected"
    unstable = {
        name
        for name, grad in reference[1].items()
        if not bytes_equal(grad, results["off again"][1][name])
    }
    print(f"gradients not reproducible with the switches fixed: {sorted(unstable)}")
    bad = []
    for name, result in results.items():
        forward, grads, recorded, compactify, asserts = result
        if len(forward) != len(reference[0]):
            bad.append(f"{name}: {len(forward)} forward tensors")
            continue
        bad += [
            f"{name}: forward tensor {i}"
            for i, (got, want) in enumerate(zip(forward, reference[0]))
            if not bytes_equal(got, want)
        ]
        if [c[0] for c in recorded] != [c[0] for c in reference[2]]:
            bad.append(f"{name}: kernel calls")
        for index, (got, want) in enumerate(zip(recorded, reference[2])):
            for position, (a, b) in enumerate(zip(got[2], want[2])):
                if not ((a is None and b is None) or bytes_equal(a, b)):
                    bad.append(f"{name}: kernel call {index} ({got[0]}) input {position}")
        if (compactify, asserts) != (reference[3], reference[4]):
            bad.append(f"{name}: compactify/assert counts")
        for key, want in reference[1].items():
            if key not in grads:
                bad.append(f"{name}: gradient {key} missing")
            elif key in unstable:
                error = (grads[key].float() - want.float()).norm() / want.float().norm()
                if error >= 1e-2:
                    bad.append(f"{name}: gradient {key}")
            elif not bytes_equal(grads[key], want):
                bad.append(f"{name}: gradient {key}")
        copy, masks = SETTINGS[name.split()[0]]
        if bool(fused[name]["copy"]) != copy:
            bad.append(f"{name}: {fused[name]['copy']} copy kernels")
        if masks and fused[name]["mask"] <= fused["off"]["mask"]:
            bad.append(f"{name}: {fused[name]['mask']} MaskRows launches")
    print(f"launches per run: {fused}")
    return bad


@pytest.mark.parametrize(
    "ratio,precision,candidates",
    [(2, "mxfp8", False), (1, "mxfp8", True), (1, "bf16", True)],
    ids=["r2-mxfp8", "r1-mxfp8-candidates", "r1-bf16-candidates"],
)
def test_core_stack_bit_identical(monkeypatch, ratio, precision, candidates):
    """CP 1."""
    bad = _core_stack_off_vs_on(
        monkeypatch,
        ratio=ratio,
        precision=precision,
        candidates=candidates,
        cudnn_loss=True,
        output_rope=True,
    )
    assert not bad, bad


@pytest.mark.parametrize("ratio", [1, 2])
def test_core_cp2_stack_bit_identical(monkeypatch, ratio):
    """CP 2 on two ranks: left KV halo (all padding on the first rank), a sequence across the CP
    cut, all-gathered shared K."""
    if Utils.world_size < 2:
        pytest.skip("requires 2 ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        bad = _core_stack_off_vs_on(
            monkeypatch,
            ratio=ratio,
            precision="mxfp8",
            candidates=ratio == 1,
            cudnn_loss=True,
            output_rope=True,
            cp=groups,
        )
        assert _all_ranks_ok(not bad), f"rank {groups.cp.rank()}: {bad}"
    finally:
        Utils.destroy_model_parallel()


def _capture(run):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        captured = run(sync=False)
    torch.cuda.current_stream().wait_stream(stream)
    types = _graph_node_types(graph)
    graph.instantiate()
    return graph, captured, types


@pytest.mark.parametrize("cp_size", [1, 2])
def test_core_stack_captures_in_one_cuda_graph(monkeypatch, cp_size):
    """With both switches, the stack's forward and backward capture in one CUDA graph, its replays
    reproduce the eager run with the switches off, and the graph holds fewer memcpy nodes (counts
    printed per setting)."""
    from tests.unit_tests.transformer.experimental_attention_variant import test_csa2 as base

    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    groups = None
    if cp_size > 1:
        Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
        groups = ProcessGroupCollection.use_mpu_process_groups()
    try:
        run = base._stack_case(
            monkeypatch,
            ratio=1,
            precision="mxfp8",
            candidates=True,
            cudnn_loss=True,
            output_rope=True,
            cp=groups,
        )
        _set_measured(monkeypatch)
        monkeypatch.setattr(
            DSAIndexerLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0, device="cuda")
        )
        _set(monkeypatch, "off")
        default, default_again = run(), run()
        unstable = {
            name for name, g in default[1].items() if not bytes_equal(g, default_again[1][name])
        }
        nodes, bad = {}, []
        for name in ("off", "both"):
            _set(monkeypatch, name)
            run()  # eager warmup of this setting's kernels before the capture
            torch.cuda.synchronize()
            graph, captured, nodes[name] = _capture(run)
            for replay in range(2):
                graph.replay()
                torch.cuda.synchronize()
                bad += [
                    f"{name} replay {replay}: forward tensor {i}"
                    for i, (got, want) in enumerate(zip(captured[0], default[0]))
                    if not bytes_equal(got, want)
                ]
                for key, want in default[1].items():
                    got = captured[1][key]
                    if key in unstable:
                        error = (got.float() - want.float()).norm() / want.float().norm()
                        if error >= 1e-2:
                            bad.append(f"{name} replay {replay}: gradient {key}")
                    elif not bytes_equal(got, want):
                        bad.append(f"{name} replay {replay}: gradient {key}")
            del graph
        print(f"graph nodes by type: {nodes}")
        if _memcpy_nodes(nodes["both"]) >= _memcpy_nodes(nodes["off"]):
            bad.append(f"memcpy nodes not reduced: {nodes}")
        ok = not bad
        if cp_size > 1:
            ok = _all_ranks_ok(ok)
        assert ok, bad
    finally:
        if cp_size > 1:
            Utils.destroy_model_parallel()


# ---- chained V4.1 TransformerLayers (TE, DSv4 attention, CP halo switches) ----------------------

# Full (KV and index source), index source, SWA, Full candidate source, Reindex and Reuse layers.
_RATIOS = (1, 1, 0, 1, 1, 1)
_KV_SOURCES, _INDEX_SOURCES, _CANDIDATE_SOURCE = [0, 3], [0, 1, 3, 4], 3
TOPK, BLOCKS, BLOCK_SIZE = 32, 8, 8

# (MCORE_DSV4_CP_HALO_ASYNC, MCORE_DSV4_CP_HALO_KV_BUFFER, MCORE_DSV4_CP_SHARED_ROPE_POSITIONS)
_HALOS = {
    "plain": (False, False, False),
    "async": (True, False, False),
    "buffer": (False, True, True),
    "async+buffer": (True, True, True),  # the measured config's
}


def _set_halo(monkeypatch, halo):
    halo_async, kv_buffer, positions = _HALOS[halo]
    monkeypatch.setattr(cp_utils, "HALO_ASYNC", halo_async)
    monkeypatch.setattr(attention, "_CP_HALO_KV_BUFFER", kv_buffer)
    monkeypatch.setattr(attention, "_CP_SHARED_ROPE_POSITIONS", positions)


def _set_csa2(monkeypatch, measured):
    """The measured config's CSA2 switches (all read at import; set as module attributes):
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


def _stack_case(monkeypatch, groups, *, ratio, mxfp8):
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
    packed = _params("two-docs", "cuda", groups.cp)
    local = 1024 // cp_size
    rank = groups.cp.rank()
    generator = torch.Generator(device="cuda").manual_seed(99)
    whole = torch.randn(1024, 1, 256, device="cuda", dtype=torch.bfloat16, generator=generator)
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
        if key in unstable:
            scale = want.float().norm().clamp_min(1e-30)
            if (grads[key].float() - want.float()).norm() / scale >= 1e-2:
                bad.append(f"{name}: gradient {key}")
        elif not bytes_equal(grads[key], want):
            bad.append(f"{name}: gradient {key}")
    return bad


@pytest.mark.parametrize("capture", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize("ratio", [1, 2])
def test_layer_stack_bit_identical(monkeypatch, ratio, capture):
    """The chained TransformerLayers above on packed input under CP 2 with the measured CSA2 and CP
    halo switches: outputs, indexer losses, parameter gradients, main_grads and the input gradient
    match with both switches off and on, eagerly and replayed from one CUDA graph."""
    _require_kernels()
    if Utils.world_size < 2:
        pytest.skip("requires 2 ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        _set_measured(monkeypatch)
        _set_halo(monkeypatch, "async+buffer")
        _set_csa2(monkeypatch, True)
        run = _stack_case(monkeypatch, groups, ratio=ratio, mxfp8=True)
        _set(monkeypatch, "off")
        reference, again = run(), run()
        unstable = _unstable(reference, again)
        bad = []
        for name in ("both", "both again", "copy", "masks"):
            _set(monkeypatch, name)
            if capture and name == "both":
                run()  # eager warmup
                torch.cuda.synchronize()
                graph, captured, types = _capture(run)
                print(f"rank {groups.cp.rank()} graph nodes with both switches: {types}")
                for replay in range(2):
                    graph.replay()
                    torch.cuda.synchronize()
                    result = (
                        [t.clone() for t in captured[0]],
                        {k: g.clone() for k, g in captured[1].items()},
                    )
                    bad += _mismatches(f"replay {replay}", result, reference, unstable)
                del graph
            elif not capture:
                bad += _mismatches(name, run(), reference, unstable)
        assert _all_ranks_ok(not bad), f"rank {groups.cp.rank()}: {bad}"
    finally:
        Utils.destroy_model_parallel()
