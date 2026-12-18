# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Batch-invariant DSA over GQA: one routing and attention path for training and generation."""

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant import dsa_gqa_inference_kernels

pytestmark = [
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or not dsa_gqa_inference_kernels.HAVE_GLUON
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
        reason="Batch-invariant DSA requires Gluon on SM100 or SM103",
    ),
]

INDEX_DIM = 128
HEAD_DIM = 128
HEADS = 16
TOPK = 512
PAGE = 256


def _reference_canonical(scores: torch.Tensor, lengths: torch.Tensor, topk: int) -> torch.Tensor:
    rows = []
    for row, length in zip(scores, lengths.tolist()):
        # A stable sort keeps smaller positions first among equal scores.
        order = torch.argsort(-row[:length], stable=True)
        kept = order[:topk].sort().values.to(torch.int32)
        rows.append(torch.nn.functional.pad(kept, (0, topk - kept.numel()), value=-1))
    return torch.stack(rows)


def test_canonical_topk_breaks_ties_toward_smaller_positions():
    from megatron.core.transformer.experimental_attention_variant.dsa_gqa_batch_invariant import (
        canonicalize_topk,
    )

    torch.manual_seed(0)
    rows, width = 6, 3000
    # Four distinct values: most scores tie at the cutoff.
    scores = torch.randint(0, 4, (rows, width), device="cuda").float()
    lengths = torch.tensor([3000, 2049, 512, 300, 1, 0], device="cuda", dtype=torch.int32)
    expected = _reference_canonical(scores, lengths, TOPK)
    # Any exact top-k set, in any order: the ties at the cutoff are picked at random.
    selected = torch.full((rows, TOPK), -1, device="cuda", dtype=torch.int32)
    for row in range(rows):
        length = int(lengths[row])
        if length == 0:
            continue
        keep = min(TOPK, length)
        values = scores[row, :length]
        threshold = values.topk(keep).values.min()
        above = torch.nonzero(values > threshold).flatten()
        ties = torch.nonzero(values == threshold).flatten()
        ties = ties[torch.randperm(ties.numel(), device="cuda")[: keep - above.numel()]]
        chosen = torch.cat((above, ties))
        selected[row, :keep] = chosen[torch.randperm(keep, device="cuda")].to(torch.int32)
    out = torch.empty_like(selected)
    canonicalize_topk(scores, lengths, selected, out=out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def _paged_problem(lengths, groups=1, seed=0):
    torch.manual_seed(seed)
    requests = len(lengths)
    max_pages = -(-max(lengths) // PAGE)
    pages = requests * max_pages
    table = torch.randperm(pages, device="cuda").view(requests, max_pages).to(torch.int32)
    keys = torch.randn(pages, PAGE, groups, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    index_keys = torch.randn(pages, PAGE, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
    return table, keys, values, index_keys


def _rows_for(lengths, query_rows):
    """Row requests and causal lengths for the last ``query_rows[r]`` tokens of request r."""
    requests, row_lengths = [], []
    for request, (length, count) in enumerate(zip(lengths, query_rows)):
        requests += [request] * count
        row_lengths += list(range(length - count + 1, length + 1))
    as_int = lambda x: torch.tensor(x, device="cuda", dtype=torch.int32)
    return as_int(requests), as_int(row_lengths)


def _attend(rows, table, keys, values, index_keys, query, index_query, width):
    from megatron.core.transformer.experimental_attention_variant import dsa_gqa_batch_invariant

    requests, lengths = rows
    return dsa_gqa_batch_invariant.sparse_attention_rows(
        query=query,
        key_cache=keys,
        value_cache=values,
        index_query=index_query,
        index_key_cache=index_keys,
        block_table=table,
        row_requests=requests,
        row_lengths=lengths,
        width=width,
        index_topk=TOPK,
        softmax_scale=HEAD_DIM**-0.5,
        workspace=dsa_gqa_batch_invariant.gvr2_workspace(query.device),
    )


def test_rows_do_not_depend_on_the_batch():
    """A token's output is bitwise the same alone, in a decode batch, or in a prefill chunk."""
    lengths = [3000, 700, 1500]
    query_rows = [40, 1, 300]
    table, keys, values, index_keys = _paged_problem(lengths)
    requests, row_lengths = _rows_for(lengths, query_rows)
    num_rows = requests.numel()
    query = torch.randn(num_rows, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    index_query = torch.randn(num_rows, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
    problem = (table, keys, values, index_keys)

    full = _attend((requests, row_lengths), *problem, query, index_query, 4096)
    # A different width, a reversed order and single-row calls all reproduce it.
    order = torch.arange(num_rows - 1, -1, -1, device="cuda")
    reversed_rows = _attend(
        (requests[order], row_lengths[order]), *problem, query[order], index_query[order], 8192
    )
    assert torch.equal(reversed_rows, full[order])
    for row in (0, 39, 40, num_rows - 1):
        single = _attend(
            (requests[row : row + 1], row_lengths[row : row + 1]),
            *problem,
            query[row : row + 1],
            index_query[row : row + 1],
            4096,
        )
        assert torch.equal(single, full[row : row + 1])


def test_training_tiles_match_paged_rows():
    """SBHD training tiles reproduce generation's paged rows bitwise."""
    from megatron.core.transformer.experimental_attention_variant import dsa_gqa_batch_invariant

    torch.manual_seed(1)
    seq, batch, groups = 1300, 2, 2
    q_index = torch.randn(seq, batch, 1, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
    k_index = torch.randn_like(q_index)
    query = torch.randn(seq, batch, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(seq, batch, groups, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    q_start, q_end = 700, 1300
    positions = torch.arange(q_start, q_end, device="cuda")
    canonical = dsa_gqa_batch_invariant.route_training_tile(
        q_index[q_start:q_end], k_index, positions, TOPK
    )
    output = dsa_gqa_batch_invariant.attend_training_tile(
        query[q_start:q_end], key, value, canonical, positions, HEAD_DIM**-0.5
    )

    # The same sequences in a paged cache with a shuffled page table.
    max_pages = -(-seq // PAGE)
    table = torch.randperm(batch * max_pages, device="cuda").view(batch, max_pages).to(torch.int32)
    paged = lambda x: (
        x.new_zeros(batch * max_pages * PAGE, *x.shape[2:])
        .index_copy_(
            0,
            (table.long()[:, :, None] * PAGE + torch.arange(PAGE, device="cuda"))
            .flatten(1)[:, :seq]
            .flatten(),
            x.transpose(0, 1).reshape(batch * seq, *x.shape[2:]),
        )
        .view(batch * max_pages, PAGE, *x.shape[2:])
    )
    rows = _rows_for([seq] * batch, [q_end - q_start] * batch)
    paged_output = _attend(
        rows,
        table,
        paged(key),
        paged(value),
        paged(k_index[:, :, 0]),
        query[q_start:q_end].transpose(0, 1).reshape(-1, HEADS, HEAD_DIM),
        q_index[q_start:q_end, :, 0].transpose(0, 1).reshape(-1, INDEX_DIM),
        4096,
    )
    assert torch.equal(output.transpose(0, 1).reshape_as(paged_output), paged_output)

    support = dsa_gqa_batch_invariant.training_support(canonical, positions, TOPK)
    assert torch.equal(
        dsa_gqa_batch_invariant.canonical_from_support(support, positions, TOPK), canonical
    )


def _bi_cp_config(**overrides):
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.transformer_config import TransformerConfig

    kwargs = dict(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=HEADS,
        num_query_groups=1,
        kv_channels=HEAD_DIM,
        params_dtype=torch.bfloat16,
        bf16=True,
        add_bias_linear=False,
        attention_dropout=0.0,
        attention_backend=AttnBackend.flash,
        flash_attention_version=3,
        experimental_attention_variant="dsa",
        dsa_indexer_mode="simplified",
        dsa_kernel_backend="min-memory-triton",
        dsa_indexer_n_heads=1,
        dsa_indexer_head_dim=INDEX_DIM,
        dsa_indexer_topk=TOPK,
        dsa_indexer_loss_coeff=0.1,
        dsa_indexer_use_sparse_loss=True,
        batch_invariant_mode=True,
        context_parallel_size=1,
        cp_comm_type="all_gather",
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def test_dsa_gqa_cp_config_validation():
    from megatron.core.transformer.enums import CudaGraphModule
    from megatron.core.utils import is_te_min_version

    _bi_cp_config(context_parallel_size=2, cp_comm_type="all_gather")
    _bi_cp_config(context_parallel_size=4, cp_comm_type="allgather", batch_invariant_mode=False)
    with pytest.raises(AssertionError, match="all_?gather"):
        _bi_cp_config(context_parallel_size=2, cp_comm_type="p2p")
    with pytest.raises(AssertionError, match="allgather"):
        _bi_cp_config(context_parallel_size=2, cp_comm_type="p2p", batch_invariant_mode=False)
    with pytest.raises(AssertionError, match="min-memory"):
        _bi_cp_config(
            context_parallel_size=2,
            cp_comm_type="all_gather",
            dsa_kernel_backend="reference",
            batch_invariant_mode=False,
        )
    with pytest.raises(AssertionError, match="attention_cp_layout='zigzag'"):
        _bi_cp_config(
            context_parallel_size=2, cp_comm_type="all_gather", attention_cp_layout="contiguous"
        )
    with pytest.raises(AssertionError, match="CUDA graph capture"):
        _bi_cp_config(
            sequence_packing_scheduler="dp_balanced",
            max_seqlen_per_dp_cp_rank=1024,
            pad_packed_seq_alignment="max",
            cuda_graph_thd_max_packed_sequences=4,
            cuda_graph_impl="local",
            cuda_graph_modules=[CudaGraphModule.attn],
            batch_invariant_mode=False,
        )
    if is_te_min_version("2.18.0"):
        with pytest.raises(AssertionError, match="CUDA graph capture"):
            _bi_cp_config(
                sequence_packing_scheduler="dp_balanced",
                max_seqlen_per_dp_cp_rank=1024,
                pad_packed_seq_alignment="max",
                cuda_graph_thd_max_packed_sequences=4,
                cuda_graph_impl="transformer_engine",
                cuda_graph_modules=[CudaGraphModule.attn],
                batch_invariant_mode=False,
            )


def _build_core_attention(config, cp_comm_type="all_gather"):
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.experimental_attention_variant.dsa_gqa import (
        DSGQAAttentionSubmodules,
        DSGQACoreAttention,
    )
    from megatron.core.transformer.experimental_attention_variant.dsa_layer_specs import (
        _get_dsa_gqa_indexer_spec,
    )

    pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"])
    return DSGQACoreAttention(
        config=config,
        submodules=DSGQAAttentionSubmodules(indexer=_get_dsa_gqa_indexer_spec()),
        layer_number=1,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        cp_comm_type=cp_comm_type,
        pg_collection=pg_collection,
    ).cuda()


def _packed_thd_params(
    seq_lengths: list[int],
    device: torch.device,
    *,
    padded_lengths: list[int] | None = None,
    local_cp_size: int | None = None,
    cp_group=None,
):
    from megatron.core.packed_seq_params import PackedSeqParams

    cu_seqlens = torch.tensor([0] + seq_lengths, dtype=torch.int32, device=device).cumsum(
        0, dtype=torch.int32
    )
    if padded_lengths is None:
        cu_padded = cu_seqlens
        max_len = max(seq_lengths)
    else:
        cu_padded = torch.tensor([0] + padded_lengths, dtype=torch.int32, device=device).cumsum(
            0, dtype=torch.int32
        )
        max_len = max(padded_lengths)
    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_padded,
        cu_seqlens_kv_padded=cu_padded,
        max_seqlen_q=max_len,
        max_seqlen_kv=max_len,
        local_cp_size=local_cp_size,
        cp_group=cp_group,
    )


def _cp_local_indices(
    qkv_format: str, seq_len: int, cu_seqlens, cp_size: int, cp_rank: int, device: torch.device
) -> torch.Tensor:
    from megatron.core.transformer.experimental_attention_variant.dsa_layout import (
        build_packed_allgather_cp_local_positions,
        build_zigzag_cp_local_positions,
    )

    if qkv_format == "thd":
        return build_packed_allgather_cp_local_positions(cu_seqlens, cp_size, cp_rank, device)
    return build_zigzag_cp_local_positions(seq_len, cp_size, cp_rank, device)


def _cp_gather(local: torch.Tensor, cp_group, cu_seqlens=None) -> torch.Tensor:
    from megatron.core.transformer.experimental_attention_variant.dsa_layout import (
        build_packed_allgather_cp_query_positions_and_key_reorder,
        build_zigzag_allgather_cp_key_reorder,
    )

    cp_size = cp_group.size()
    shards = [torch.empty_like(local) for _ in range(cp_size)]
    torch.distributed.all_gather(shards, local.contiguous(), group=cp_group)
    gathered = torch.cat(shards, dim=0)
    if cu_seqlens is not None:
        _, reorder = build_packed_allgather_cp_query_positions_and_key_reorder(
            cu_seqlens,
            cu_seqlens,
            cp_size,
            cp_group.rank(),
            local.device,
            local_output_size=local.size(0),
            global_output_size=gathered.size(0),
        )
    else:
        reorder = build_zigzag_allgather_cp_key_reorder(local.size(0), cp_size, local.device)
    return gathered.index_select(0, reorder)


@pytest.mark.parametrize("qkv_format", ["sbhd", "thd"])
@pytest.mark.parametrize("cp_size", [2, 4])
@pytest.mark.parametrize("sparse_loss", [True, False], ids=["sparse-loss", "dense-loss"])
def test_dsa_gqa_all_gather_cp_matches_cp1(qkv_format, cp_size, sparse_loss):
    """All-gather CP forward is bitwise equal to CP=1 (SBHD and packed THD); grads agree."""
    from megatron.core import parallel_state
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        set_batch_invariant_mode,
    )
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
        DSAIndexerLossLoggingHelper,
    )
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size < cp_size:
        pytest.skip(f"CP={cp_size} requires at least {cp_size} ranks, got {Utils.world_size}")

    is_thd = qkv_format == "thd"
    seq_lengths = [640, 256, 768] if is_thd else [1024]
    total_len = sum(seq_lengths)
    hidden = 256
    mask_type = AttnMaskType.padding_causal if is_thd else AttnMaskType.causal

    # CP=1 reference (initialize first so torch.cuda.set_device selects this rank's GPU).
    Utils.initialize_model_parallel(context_parallel_size=1)
    try:
        device = torch.device("cuda")
        torch.manual_seed(123 if is_thd else 42)
        if is_thd:
            q_full = torch.randn(total_len, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
            k_full = torch.randn(total_len, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
            v_full = torch.randn(total_len, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
            h_full = torch.randn(total_len, 1, hidden, device=device, dtype=torch.bfloat16)
            grad_out_full = torch.randn(
                total_len, HEADS * HEAD_DIM, device=device, dtype=torch.bfloat16
            )
            packed_params = _packed_thd_params(seq_lengths, device)
        else:
            batch = 2
            q_full = torch.randn(
                total_len, batch, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16
            )
            k_full = torch.randn(total_len, batch, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
            v_full = torch.randn(total_len, batch, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
            h_full = torch.randn(total_len, batch, hidden, device=device, dtype=torch.bfloat16)
            grad_out_full = torch.randn(
                total_len, batch, HEADS * HEAD_DIM, device=device, dtype=torch.bfloat16
            )
            packed_params = None

        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
        torch.manual_seed(7)
        cfg1 = _bi_cp_config(context_parallel_size=1, dsa_indexer_use_sparse_loss=sparse_loss)
        core1 = _build_core_attention(cfg1)
        state = {k: v.detach().clone() for k, v in core1.state_dict().items()}
        with set_batch_invariant_mode(True):
            with torch.no_grad():
                ref_nograd = core1(
                    q_full,
                    k_full,
                    v_full,
                    None,
                    hidden_states=h_full,
                    use_indexer_rope=True,
                    attn_mask_type=mask_type,
                    packed_seq_params=packed_params,
                )
                if is_thd:
                    # Packed THD forward must match per-sequence unpacked SBHD bitwise.
                    sbhd_parts, offset = [], 0
                    for seq_len in seq_lengths:
                        out_seq = core1(
                            q_full[offset : offset + seq_len].unsqueeze(1),
                            k_full[offset : offset + seq_len].unsqueeze(1),
                            v_full[offset : offset + seq_len].unsqueeze(1),
                            None,
                            hidden_states=h_full[offset : offset + seq_len],
                            use_indexer_rope=True,
                            attn_mask_type=AttnMaskType.causal,
                        )
                        sbhd_parts.append(out_seq.squeeze(1))
                        offset += seq_len
                    assert torch.equal(ref_nograd, torch.cat(sbhd_parts, dim=0))

            q1 = q_full.detach().clone().requires_grad_(True)
            k1 = k_full.detach().clone().requires_grad_(True)
            v1 = v_full.detach().clone().requires_grad_(True)
            DSAIndexerLossAutoScaler.set_loss_scale(torch.ones((), device=device))
            ref_out = core1(
                q1,
                k1,
                v1,
                None,
                hidden_states=h_full,
                use_indexer_rope=True,
                attn_mask_type=mask_type,
                packed_seq_params=packed_params,
            )
            assert torch.equal(ref_out, ref_nograd)
            ref_loss = DSAIndexerLossLoggingHelper.tracker["values"][0].detach().clone()
            ref_out.backward(grad_out_full)
            ref_dq, ref_dk, ref_dv = (
                q1.grad.detach().clone(),
                k1.grad.detach().clone(),
                v1.grad.detach().clone(),
            )
            ref_dwq = core1.indexer.linear_q.weight.grad.detach().clone()
            ref_dwk = core1.indexer.linear_k.weight.grad.detach().clone()
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
    finally:
        DSAIndexerLossAutoScaler.main_loss_backward_scale = None
        Utils.destroy_model_parallel()

    # CP=cp_size run.
    Utils.initialize_model_parallel(context_parallel_size=cp_size)
    try:
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
        cp_group = parallel_state.get_context_parallel_group()
        device = torch.device("cuda")
        packed_params = _packed_thd_params(seq_lengths, device) if is_thd else None
        cu = packed_params.cu_seqlens_q_padded if is_thd else None
        local_idx = _cp_local_indices(qkv_format, total_len, cu, cp_size, cp_group.rank(), device)

        cfg = _bi_cp_config(context_parallel_size=cp_size, dsa_indexer_use_sparse_loss=sparse_loss)
        core = _build_core_attention(cfg)
        core.load_state_dict(state)

        q_loc = q_full.index_select(0, local_idx).contiguous()
        k_loc = k_full.index_select(0, local_idx).contiguous()
        v_loc = v_full.index_select(0, local_idx).contiguous()
        h_loc = h_full.index_select(0, local_idx).contiguous()
        grad_out_loc = grad_out_full.index_select(0, local_idx).contiguous()

        with set_batch_invariant_mode(True):
            with torch.no_grad():
                cp_nograd = core(
                    q_loc,
                    k_loc,
                    v_loc,
                    None,
                    hidden_states=h_loc,
                    use_indexer_rope=True,
                    attn_mask_type=mask_type,
                    packed_seq_params=packed_params,
                )
            assert torch.equal(_cp_gather(cp_nograd, cp_group, cu), ref_nograd)

            qc = q_loc.detach().clone().requires_grad_(True)
            kc = k_loc.detach().clone().requires_grad_(True)
            vc = v_loc.detach().clone().requires_grad_(True)
            # Mirror schedules.py:422, which scales the indexer loss backward by cp_size
            # to cancel DDP's 1/(dp_size * cp_size) gradient average.
            DSAIndexerLossAutoScaler.set_loss_scale(torch.tensor(float(cp_size), device=device))
            cp_out = core(
                qc,
                kc,
                vc,
                None,
                hidden_states=h_loc,
                use_indexer_rope=True,
                attn_mask_type=mask_type,
                packed_seq_params=packed_params,
            )
            assert torch.equal(_cp_gather(cp_out, cp_group, cu), ref_out)

            cp_loss = DSAIndexerLossLoggingHelper.tracker["values"][0].detach().clone()
            cp_out.backward(grad_out_loc)
            dq = _cp_gather(qc.grad, cp_group, cu)
            dk = _cp_gather(kc.grad, cp_group, cu)
            dv = _cp_gather(vc.grad, cp_group, cu)
            dwq = core.indexer.linear_q.weight.grad.detach().clone()
            dwk = core.indexer.linear_k.weight.grad.detach().clone()
            torch.distributed.all_reduce(cp_loss, op=torch.distributed.ReduceOp.AVG, group=cp_group)
            torch.distributed.all_reduce(dwq, op=torch.distributed.ReduceOp.AVG, group=cp_group)
            torch.distributed.all_reduce(dwk, op=torch.distributed.ReduceOp.AVG, group=cp_group)

        torch.testing.assert_close(cp_loss, ref_loss, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(dq, ref_dq, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(dk, ref_dk, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dv, ref_dv, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dwq, ref_dwq, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dwk, ref_dwk, rtol=2e-2, atol=2e-2)
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
    finally:
        DSAIndexerLossAutoScaler.main_loss_backward_scale = None
        Utils.destroy_model_parallel()


def _dsa_gpt_layer_spec():
    from dataclasses import replace

    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.transformer.experimental_attention_variant.dsa_gqa import (
        DSGQAAttentionSubmodules,
        DSGQACoreAttention,
        DSGroupedSelfAttention,
    )
    from megatron.core.transformer.experimental_attention_variant.dsa_layer_specs import (
        _get_dsa_gqa_indexer_spec,
    )
    from megatron.core.transformer.spec_utils import ModuleSpec

    layer_spec = get_gpt_layer_with_transformer_engine_spec()
    sa = layer_spec.submodules.self_attention
    core = ModuleSpec(
        module=DSGQACoreAttention,
        submodules=DSGQAAttentionSubmodules(
            indexer=_get_dsa_gqa_indexer_spec(), dense_core_attention=sa.submodules.core_attention
        ),
    )
    return replace(
        layer_spec,
        submodules=replace(
            layer_spec.submodules,
            self_attention=replace(
                sa,
                module=DSGroupedSelfAttention,
                submodules=replace(sa.submodules, core_attention=core),
            ),
        ),
    )


class _DummyTokenizer:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.bos = None
        self.eod = vocab_size - 1
        self.pad = 0

    def tokenize(self, prompt):
        return list(prompt)

    def detokenize(self, tokens, skip_special_tokens: bool = False):
        return " ".join(str(int(tok)) for tok in tokens)


def test_dsa_gqa_gpt_model_train_matches_dynamic_generation_logprobs():
    """Full DSA-GQA GPTModel: dynamic generation log-probs match SBHD, packed THD, and CP."""
    from megatron.core import parallel_state
    from megatron.core.inference.config import InferenceConfig
    from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
    from megatron.core.inference.engines.dynamic_engine import DynamicInferenceEngine
    from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
        GPTInferenceWrapper,
    )
    from megatron.core.inference.sampling_params import SamplingParams
    from megatron.core.inference.text_generation_controllers.text_generation_controller import (
        TextGenerationController,
    )
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        set_batch_invariant_mode,
    )
    from megatron.core.transformer.experimental_attention_variant.dsa_layout import (
        build_packed_allgather_cp_local_positions,
    )
    from megatron.core.transformer.module import Float16Module
    from megatron.rl.rl_utils import selective_log_softmax
    from tests.unit_tests.test_utilities import Utils

    vocab_size = 128
    max_seq_len = 1024
    num_layers = 2
    hidden_size = 256

    def _build_model(cp_size: int) -> Float16Module:
        cfg = _bi_cp_config(
            num_layers=num_layers,
            hidden_size=hidden_size,
            context_parallel_size=cp_size,
            normalization="RMSNorm",
            hidden_dropout=0.0,
            use_cpu_initialization=True,
            fp32_residual_connection=False,
            nccl_all_reduce_for_prefill=False,
        )
        model = GPTModel(
            config=cfg,
            transformer_layer_spec=_dsa_gpt_layer_spec(),
            vocab_size=vocab_size,
            max_sequence_length=max_seq_len,
            position_embedding_type="rope",
            rotary_percent=1.0,
            rotary_base=10000,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()
        return Float16Module(cfg, model).eval()

    # 1. Dynamic generation (prefill + mixed + decode) vs SBHD and packed THD training (CP=1).
    Utils.initialize_model_parallel(context_parallel_size=1)
    try:
        device = torch.device("cuda")
        torch.manual_seed(77)
        model_parallel_cuda_manual_seed(77)
        model1 = _build_model(cp_size=1)
        state = {
            k: v.detach().clone() if torch.is_tensor(v) else v
            for k, v in model1.state_dict().items()
        }

        ctx = DynamicInferenceContext(
            model_config=model1.config,
            inference_config=InferenceConfig(
                max_sequence_length=max_seq_len,
                buffer_size_gb=0.25,
                block_size_tokens=PAGE,
                num_cuda_graphs=None,
                materialize_only_last_token_logits=False,
                use_cuda_graphs_for_non_decode_steps=False,
                use_flashinfer_fused_rope=False,
                unified_memory_level=0,
            ),
        )
        wrapper = GPTInferenceWrapper(model1, ctx)
        tokenizer = _DummyTokenizer(vocab_size)
        controller = TextGenerationController(wrapper, tokenizer)
        engine = DynamicInferenceEngine(controller=controller, context=ctx)

        # Mix lengths > TOPK (512) and < TOPK so both sparse selection and -1 padding execute.
        prompt_lengths = [520, 240, 600]
        prompts = [
            [((req_idx * 17 + i) % (vocab_size - 2)) + 1 for i in range(length)]
            for req_idx, length in enumerate(prompt_lengths)
        ]
        sampling_params = SamplingParams(
            num_tokens_to_generate=12,
            temperature=1.0,
            top_k=1,
            top_p=0.0,
            add_BOS=False,
            return_log_probs=True,
            termination_id=tokenizer.eod,
        )

        finished = []
        with set_batch_invariant_mode(True):
            for req_id, prompt in enumerate(prompts, start=1):
                engine.add_request(req_id, prompt, sampling_params)
            while engine.has_unfinished_requests():
                step = engine.step_modern()
                finished.extend(step["finished_requests"])

            assert len(finished) == len(prompts)
            finished.sort(key=lambda r: r.request_id)

            gen_sequences = []
            gen_logprobs = []
            for req in finished:
                full_tokens = req.prompt_tokens.tolist() + req.generated_tokens
                seq_tensor = torch.tensor(full_tokens, dtype=torch.long, device=device).unsqueeze(0)
                pos_ids = torch.arange(seq_tensor.size(1), device=device).unsqueeze(0)
                with torch.no_grad():
                    sbhd_logits = model1(
                        input_ids=seq_tensor,
                        position_ids=pos_ids,
                        attention_mask=None,
                        runtime_gather_output=True,
                    )
                sbhd_lp = selective_log_softmax(sbhd_logits[:, :-1, :], seq_tensor[:, 1:]).squeeze(
                    0
                )
                inf_lp = torch.tensor(
                    req.prompt_log_probs + req.generated_log_probs,
                    dtype=sbhd_lp.dtype,
                    device=device,
                )
                assert torch.equal(
                    inf_lp, sbhd_lp
                ), f"Request {req.request_id}: generation log-probs diverged from SBHD training."
                gen_sequences.append(full_tokens)
                gen_logprobs.append(inf_lp)

            # Packed THD training (CP=1): pad each sequence to multiple of 2 * cp_check so the
            # same packed tensor can also be sharded cleanly for CP=4 below.
            cp_check = 4 if Utils.world_size >= 4 else (2 if Utils.world_size >= 2 else 1)
            pad_mult = max(2, 2 * cp_check)
            padded_lengths = [
                ((len(s) + pad_mult - 1) // pad_mult) * pad_mult for s in gen_sequences
            ]
            packed_tokens = []
            packed_pos = []
            for seq, pad_len in zip(gen_sequences, padded_lengths):
                packed_tokens.extend(seq + [0] * (pad_len - len(seq)))
                packed_pos.extend(range(pad_len))
            packed_ids = torch.tensor(packed_tokens, dtype=torch.long, device=device).unsqueeze(0)
            packed_pos_t = torch.tensor(packed_pos, dtype=torch.long, device=device).unsqueeze(0)
            packed_params = _packed_thd_params(padded_lengths, device)

            with torch.no_grad():
                thd_logits = model1(
                    input_ids=packed_ids,
                    position_ids=packed_pos_t,
                    attention_mask=None,
                    packed_seq_params=packed_params,
                    runtime_gather_output=True,
                )
            offset = 0
            for seq, pad_len, inf_lp in zip(gen_sequences, padded_lengths, gen_logprobs):
                valid_len = len(seq)
                seq_logits = thd_logits[:, offset : offset + valid_len - 1, :]
                seq_targets = packed_ids[:, offset + 1 : offset + valid_len]
                thd_lp = selective_log_softmax(seq_logits, seq_targets).squeeze(0)
                assert torch.equal(
                    thd_lp, inf_lp
                ), "Packed THD (CP=1) training log-probs diverged from generation."
                offset += pad_len
    finally:
        Utils.destroy_model_parallel()

    # 2. Packed THD training at CP=cp_check matches generation log-probs bitwise.
    if cp_check > 1:
        Utils.initialize_model_parallel(context_parallel_size=cp_check)
        try:
            device = torch.device("cuda")
            cp_group = parallel_state.get_context_parallel_group()
            cp_rank = cp_group.rank()
            model_cp = _build_model(cp_size=cp_check)
            model_cp.load_state_dict(state)

            packed_params = _packed_thd_params(padded_lengths, device)
            cu = packed_params.cu_seqlens_q_padded
            local_idx = build_packed_allgather_cp_local_positions(cu, cp_check, cp_rank, device)
            local_ids = packed_ids.index_select(1, local_idx).contiguous()
            local_pos = packed_pos_t.index_select(1, local_idx).contiguous()

            with set_batch_invariant_mode(True), torch.no_grad():
                cp_logits_local = model_cp(
                    input_ids=local_ids,
                    position_ids=local_pos,
                    attention_mask=None,
                    packed_seq_params=packed_params,
                    runtime_gather_output=True,
                )
                cp_logits = _cp_gather(cp_logits_local.squeeze(0), cp_group, cu).unsqueeze(0)

                offset = 0
                for seq, pad_len, inf_lp in zip(gen_sequences, padded_lengths, gen_logprobs):
                    valid_len = len(seq)
                    seq_logits = cp_logits[:, offset : offset + valid_len - 1, :]
                    seq_targets = packed_ids[:, offset + 1 : offset + valid_len]
                    cp_lp = selective_log_softmax(seq_logits, seq_targets).squeeze(0)
                    assert torch.equal(
                        cp_lp, inf_lp
                    ), f"Packed THD (CP={cp_check}) training log-probs diverged from generation."
                    offset += pad_len
        finally:
            Utils.destroy_model_parallel()


@pytest.mark.parametrize("sparse_loss", [True, False], ids=["sparse-loss", "dense-loss"])
def test_dsa_gqa_packed_padding_excluded_from_indexer_loss(sparse_loss):
    """Packed padding rows must not affect indexer loss or gradients (CP=1 and CP=2)."""
    from megatron.core import parallel_state
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        set_batch_invariant_mode,
    )
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
        DSAIndexerLossLoggingHelper,
    )
    from tests.unit_tests.test_utilities import Utils

    real_lengths = [160, 96]
    padded_lengths = [256, 128]
    real_total = sum(real_lengths)
    padded_total = sum(padded_lengths)
    hidden = 256

    def _embed_padded(real_tensor: torch.Tensor, pad_value: float = 0.0) -> torch.Tensor:
        out = torch.full(
            (padded_total, *real_tensor.shape[1:]),
            pad_value,
            dtype=real_tensor.dtype,
            device=real_tensor.device,
        )
        r_off = p_off = 0
        for r_len, p_len in zip(real_lengths, padded_lengths):
            out[p_off : p_off + r_len] = real_tensor[r_off : r_off + r_len]
            r_off += r_len
            p_off += p_len
        return out

    def _extract_real(padded_tensor: torch.Tensor) -> torch.Tensor:
        parts, p_off = [], 0
        for r_len, p_len in zip(real_lengths, padded_lengths):
            parts.append(padded_tensor[p_off : p_off + r_len])
            p_off += p_len
        return torch.cat(parts, dim=0)

    def _run_step(core, q, k, v, h, grad_out, packed_params, loss_scale: float = 1.0):
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
        DSAIndexerLossAutoScaler.set_loss_scale(torch.tensor(loss_scale, device=q.device))
        try:
            core.zero_grad(set_to_none=True)
            q_in = q.detach().clone().requires_grad_(True)
            k_in = k.detach().clone().requires_grad_(True)
            v_in = v.detach().clone().requires_grad_(True)
            out = core(
                q_in,
                k_in,
                v_in,
                None,
                hidden_states=h,
                use_indexer_rope=True,
                attn_mask_type=AttnMaskType.padding_causal,
                packed_seq_params=packed_params,
            )
            loss_val = DSAIndexerLossLoggingHelper.tracker["values"][0].detach().clone()
            out.backward(grad_out)
            dwq = core.indexer.linear_q.weight.grad.detach().clone()
            dwk = core.indexer.linear_k.weight.grad.detach().clone()
            return out.detach(), loss_val, dwq, dwk
        finally:
            DSAIndexerLossAutoScaler.main_loss_backward_scale = None
            DSAIndexerLossLoggingHelper.clean_loss_in_tracker()

    Utils.initialize_model_parallel(context_parallel_size=1)
    try:
        device = torch.device("cuda")
        torch.manual_seed(31)
        q_real = torch.randn(real_total, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
        k_real = torch.randn(real_total, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
        v_real = torch.randn(real_total, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
        h_real = torch.randn(real_total, 1, hidden, device=device, dtype=torch.bfloat16)
        g_real = torch.randn(real_total, HEADS * HEAD_DIM, device=device, dtype=torch.bfloat16)

        torch.manual_seed(37)
        core1 = _build_core_attention(
            _bi_cp_config(context_parallel_size=1, dsa_indexer_use_sparse_loss=sparse_loss)
        )
        state = {k: v.detach().clone() for k, v in core1.state_dict().items()}

        unpadded_params = _packed_thd_params(real_lengths, device)
        padded_params = _packed_thd_params(real_lengths, device, padded_lengths=padded_lengths)

        q_pad0, k_pad0, v_pad0, h_pad0, g_pad = (
            _embed_padded(q_real, 0.0),
            _embed_padded(k_real, 0.0),
            _embed_padded(v_real, 0.0),
            _embed_padded(h_real, 0.0),
            _embed_padded(g_real, 0.0),
        )
        q_pad1, k_pad1, v_pad1, h_pad1 = (
            _embed_padded(q_real, 50.0),
            _embed_padded(k_real, -40.0),
            _embed_padded(v_real, 30.0),
            _embed_padded(h_real, 25.0),
        )

        with set_batch_invariant_mode(True):
            ref_out, ref_loss, ref_dwq, ref_dwk = _run_step(
                core1, q_real, k_real, v_real, h_real, g_real, unpadded_params
            )
            pad0_out, pad0_loss, pad0_dwq, pad0_dwk = _run_step(
                core1, q_pad0, k_pad0, v_pad0, h_pad0, g_pad, padded_params
            )
            pad1_out, pad1_loss, pad1_dwq, pad1_dwk = _run_step(
                core1, q_pad1, k_pad1, v_pad1, h_pad1, g_pad, padded_params
            )

        # Real outputs match unpadded bitwise; padding values have zero effect on indexer loss
        # and gradients (teacher KL uses atomic_add across heads and sparse dW_k uses index_add_,
        # so allow FP32/BF16 atomic sum-order ULP drift).
        assert torch.equal(_extract_real(pad0_out), ref_out)
        assert torch.equal(_extract_real(pad1_out), ref_out)
        torch.testing.assert_close(pad0_loss, pad1_loss, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(pad0_dwq, pad1_dwq, rtol=1e-3, atol=1e-5)
        torch.testing.assert_close(pad0_dwk, pad1_dwk, rtol=1e-3, atol=1e-5)
        torch.testing.assert_close(pad0_loss, ref_loss, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(pad0_dwq, ref_dwq, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(pad0_dwk, ref_dwk, rtol=1e-3, atol=1e-3)

        # Also exercise the CP=1 batch builder, where cu_seqlens_q holds padded offsets for TE
        # compatibility and logical_cu_seqlens_q carries the unpadded lengths.
        from megatron.core.context_parallel import get_batches_on_this_cp_rank

        cu_real_b = torch.tensor(
            [[0, *torch.tensor(real_lengths).cumsum(0).tolist()]], dtype=torch.int32, device=device
        )
        cu_pad_b = torch.tensor(
            [[0, *torch.tensor(padded_lengths).cumsum(0).tolist()]],
            dtype=torch.int32,
            device=device,
        )
        cp1_batch = get_batches_on_this_cp_rank(
            {
                "cu_seqlens": cu_real_b,
                "cu_seqlens_padded": cu_pad_b,
                "max_seqlen": torch.tensor([max(padded_lengths)], dtype=torch.int32, device=device),
            },
            boundary_layout="contiguous",
            dynamic_cp=False,
            cp_group=parallel_state.get_context_parallel_group(),
        )
        builder_params = cp1_batch.get_packed_seq_params("contiguous")
        assert torch.equal(builder_params.cu_seqlens_q, cu_pad_b[0])
        assert torch.equal(builder_params.cu_seqlens_q_padded, cu_pad_b[0])
        assert torch.equal(builder_params.logical_cu_seqlens_q, cu_real_b[0])
        with set_batch_invariant_mode(True):
            b_out, b_loss, b_dwq, b_dwk = _run_step(
                core1, q_pad1, k_pad1, v_pad1, h_pad1, g_pad, builder_params
            )
        assert torch.equal(_extract_real(b_out), ref_out)
        torch.testing.assert_close(b_loss, ref_loss, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(b_dwq, ref_dwq, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(b_dwk, ref_dwk, rtol=1e-3, atol=1e-3)
    finally:
        Utils.destroy_model_parallel()

    if Utils.world_size >= 2:
        Utils.initialize_model_parallel(context_parallel_size=2)
        try:
            device = torch.device("cuda")
            cp_group = parallel_state.get_context_parallel_group()
            padded_params = _packed_thd_params(real_lengths, device, padded_lengths=padded_lengths)
            cu_pad = padded_params.cu_seqlens_q_padded
            local_idx = _cp_local_indices("thd", padded_total, cu_pad, 2, cp_group.rank(), device)

            core2 = _build_core_attention(
                _bi_cp_config(context_parallel_size=2, dsa_indexer_use_sparse_loss=sparse_loss)
            )
            core2.load_state_dict(state)

            with set_batch_invariant_mode(True):
                cp_out, cp_loss, cp_dwq, cp_dwk = _run_step(
                    core2,
                    q_pad1.index_select(0, local_idx).contiguous(),
                    k_pad1.index_select(0, local_idx).contiguous(),
                    v_pad1.index_select(0, local_idx).contiguous(),
                    h_pad1.index_select(0, local_idx).contiguous(),
                    g_pad.index_select(0, local_idx).contiguous(),
                    padded_params,
                    loss_scale=2.0,
                )

            assert torch.equal(_extract_real(_cp_gather(cp_out, cp_group, cu_pad)), ref_out)
            torch.distributed.all_reduce(cp_loss, op=torch.distributed.ReduceOp.AVG, group=cp_group)
            torch.distributed.all_reduce(cp_dwq, op=torch.distributed.ReduceOp.AVG, group=cp_group)
            torch.distributed.all_reduce(cp_dwk, op=torch.distributed.ReduceOp.AVG, group=cp_group)
            torch.testing.assert_close(cp_loss, ref_loss, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(cp_dwq, ref_dwq, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(cp_dwk, ref_dwk, rtol=2e-2, atol=2e-2)
        finally:
            Utils.destroy_model_parallel()


@pytest.mark.parametrize("sparse_loss", [True, False], ids=["sparse-loss", "dense-loss"])
def test_dsa_gqa_runtime_cp1_under_static_cp2(sparse_loss):
    """Static CP=2 with runtime local_cp_size=1 runs each rank's microbatch independently."""
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        set_batch_invariant_mode,
    )
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossLoggingHelper,
    )
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size < 2:
        pytest.skip(f"Static CP=2 test requires at least 2 ranks, got {Utils.world_size}")

    seq_lengths = [128, 64]
    total_len = sum(seq_lengths)
    hidden = 256

    # Build a rank-unique microbatch and its CP=1 reference on every rank.
    Utils.initialize_model_parallel(context_parallel_size=1)
    try:
        device = torch.device("cuda")
        torch.manual_seed(100 + Utils.rank)
        q_local = torch.randn(total_len, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
        k_local = torch.randn(total_len, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
        v_local = torch.randn(total_len, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
        h_local = torch.randn(total_len, 1, hidden, device=device, dtype=torch.bfloat16)
        g_local = torch.randn(total_len, HEADS * HEAD_DIM, device=device, dtype=torch.bfloat16)

        torch.manual_seed(55)
        core1 = _build_core_attention(
            _bi_cp_config(context_parallel_size=1, dsa_indexer_use_sparse_loss=sparse_loss)
        )
        state = {k: v.detach().clone() for k, v in core1.state_dict().items()}
        ref_params = _packed_thd_params(seq_lengths, device)

        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
        with set_batch_invariant_mode(True):
            q1 = q_local.detach().clone().requires_grad_(True)
            k1 = k_local.detach().clone().requires_grad_(True)
            v1 = v_local.detach().clone().requires_grad_(True)
            ref_out = core1(
                q1,
                k1,
                v1,
                None,
                hidden_states=h_local,
                use_indexer_rope=True,
                attn_mask_type=AttnMaskType.padding_causal,
                packed_seq_params=ref_params,
            )
            ref_loss = DSAIndexerLossLoggingHelper.tracker["values"][0].detach().clone()
            ref_out.backward(g_local)
            ref_dq, ref_dk, ref_dv = q1.grad.clone(), k1.grad.clone(), v1.grad.clone()
            ref_dwq = core1.indexer.linear_q.weight.grad.detach().clone()
            ref_dwk = core1.indexer.linear_k.weight.grad.detach().clone()
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
    finally:
        Utils.destroy_model_parallel()

    # Static CP=2, but PackedSeqParams overrides runtime CP to a singleton group (local_cp_size=1).
    Utils.initialize_model_parallel(context_parallel_size=2)
    try:
        device = torch.device("cuda")
        singleton_groups = [torch.distributed.new_group([r]) for r in range(Utils.world_size)]
        my_cp_group = singleton_groups[Utils.rank]
        runtime_params = _packed_thd_params(
            seq_lengths, device, local_cp_size=1, cp_group=my_cp_group
        )

        core2 = _build_core_attention(
            _bi_cp_config(context_parallel_size=2, dsa_indexer_use_sparse_loss=sparse_loss)
        )
        core2.load_state_dict(state)

        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
        with set_batch_invariant_mode(True):
            q2 = q_local.detach().clone().requires_grad_(True)
            k2 = k_local.detach().clone().requires_grad_(True)
            v2 = v_local.detach().clone().requires_grad_(True)
            out = core2(
                q2,
                k2,
                v2,
                None,
                hidden_states=h_local,
                use_indexer_rope=True,
                attn_mask_type=AttnMaskType.padding_causal,
                packed_seq_params=runtime_params,
            )
            loss = DSAIndexerLossLoggingHelper.tracker["values"][0].detach().clone()
            out.backward(g_local)
            dq, dk, dv = q2.grad.clone(), k2.grad.clone(), v2.grad.clone()
            dwq = core2.indexer.linear_q.weight.grad.detach().clone()
            dwk = core2.indexer.linear_k.weight.grad.detach().clone()
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()

        assert torch.equal(out, ref_out)
        torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(dq, ref_dq, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(dk, ref_dk, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dv, ref_dv, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dwq, ref_dwq, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dwk, ref_dwk, rtol=2e-2, atol=2e-2)
    finally:
        Utils.destroy_model_parallel()


def test_dsa_gqa_bi_skips_rescore_without_sparse_loss_and_chunks_torch_fallback(monkeypatch):
    """BI routing skips selected-key rescoring when sparse loss is off, and chunks torch fallback."""
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        set_batch_invariant_mode,
    )
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.experimental_attention_variant import dsa_min_memory
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossLoggingHelper,
    )
    from tests.unit_tests.test_utilities import Utils

    # 1. Chunked torch fallback in _simplified_selected_index_scores matches unchunked einsum.
    device = torch.device("cuda")
    torch.manual_seed(71)
    sq, batch, topk, dim = 130, 2, 192, INDEX_DIM
    q_index = torch.randn(sq, batch, 1, dim, device=device, dtype=torch.bfloat16)
    key = torch.randn(sq + 64, batch, 1, dim, device=device, dtype=torch.bfloat16)
    topk_indices = torch.randint(0, sq + 64, (batch, sq, topk), device=device, dtype=torch.int64)
    q_start = 17
    score_scale = dim**-0.5

    with dsa_min_memory._triton_dispatch_enabled(False):
        chunked = dsa_min_memory._simplified_selected_index_scores(
            q_index, key, topk_indices, score_scale, q_start
        )
    selected_key = dsa_min_memory._gather_simplified_selected_key(key, topk_indices)
    expected = (
        torch.einsum(
            "bqd,bqkd->bqk", q_index[:, :, 0, :].permute(1, 0, 2).float(), selected_key.float()
        )
        * score_scale
    )
    expected = expected.masked_fill(
        dsa_min_memory._selected_causal_invalid_mask(topk_indices, q_start), float("-inf")
    )
    torch.testing.assert_close(chunked, expected, rtol=1e-5, atol=1e-6)

    # 2. With dense indexer loss (sparse loss off) and in no_grad forward-only mode, BI routing
    # must not rescore selected keys at all.
    calls = [0]
    original = dsa_min_memory._simplified_selected_index_scores

    def _counting_rescore(*args, **kwargs):
        calls[0] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(dsa_min_memory, "_simplified_selected_index_scores", _counting_rescore)

    Utils.initialize_model_parallel(context_parallel_size=1)
    try:
        seq_len, hidden = 128, 256
        q = torch.randn(seq_len, 1, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
        k = torch.randn(seq_len, 1, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
        v = torch.randn(seq_len, 1, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
        h = torch.randn(seq_len, 1, hidden, device=device, dtype=torch.bfloat16)
        g = torch.randn(seq_len, 1, HEADS * HEAD_DIM, device=device, dtype=torch.bfloat16)

        core = _build_core_attention(
            _bi_cp_config(
                context_parallel_size=1,
                dsa_kernel_backend="min-memory-torch",
                dsa_indexer_use_sparse_loss=False,
            )
        )
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
        with set_batch_invariant_mode(True):
            with torch.no_grad():
                _ = core(q, k, v, None, hidden_states=h, attn_mask_type=AttnMaskType.causal)
            assert calls[0] == 0

            q_req = q.detach().clone().requires_grad_(True)
            k_req = k.detach().clone().requires_grad_(True)
            v_req = v.detach().clone().requires_grad_(True)
            out = core(
                q_req, k_req, v_req, None, hidden_states=h, attn_mask_type=AttnMaskType.causal
            )
            out.backward(g)
            assert calls[0] == 0
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    ("dense_warmup", "sparse_loss"),
    [(False, True), (False, False), (True, False)],
    ids=["sparse-fwd-sparse-loss", "sparse-fwd-dense-loss", "dense-warmup"],
)
def test_dsa_gqa_per_token_loss_gradients_and_normalized_logging(dense_warmup, sparse_loss):
    """Per-token loss scales indexer grads by valid token count while keeping logged loss mean."""
    from megatron.core import parallel_state
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        set_batch_invariant_mode,
    )
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
        DSAIndexerLossLoggingHelper,
    )
    from tests.unit_tests.test_utilities import Utils

    def _attach_dummy_dense_attn(core):
        if dense_warmup:
            core.dense_core_attention = lambda q, k, v, *args, **kwargs: q.reshape(
                *q.shape[:-2], -1
            )

    def _run_step(core, q, k, v, h, g, *, mask_type, packed_params=None):
        core.zero_grad(set_to_none=True)
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
        q_req = q.detach().clone().requires_grad_(True)
        k_req = k.detach().clone().requires_grad_(True)
        v_req = v.detach().clone().requires_grad_(True)
        with set_batch_invariant_mode(True):
            out = core(
                q_req,
                k_req,
                v_req,
                None,
                hidden_states=h,
                use_indexer_rope=True,
                attn_mask_type=mask_type,
                packed_seq_params=packed_params,
            )
            logged = DSAIndexerLossLoggingHelper.tracker["values"][0].detach().clone()
            raw_logged = DSAIndexerLossLoggingHelper.tracker["raw_values"][0].detach().clone()
            out.backward(g)
            dwq = core.indexer.linear_q.weight.grad.detach().clone()
            dwk = core.indexer.linear_k.weight.grad.detach().clone()
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
        return logged, raw_logged, dwq, dwk

    # 1. Single-rank SBHD: doubling identical rows doubles per-token grads but leaves logged
    # loss invariant and equal to calculate_per_token_loss=False.
    Utils.initialize_model_parallel(context_parallel_size=1)
    try:
        device = torch.device("cuda")
        seq_len, hidden = 128, 256
        torch.manual_seed(83)
        q1 = torch.randn(seq_len, 1, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
        k1 = torch.randn(seq_len, 1, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
        v1 = torch.randn(seq_len, 1, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
        h1 = torch.randn(seq_len, 1, hidden, device=device, dtype=torch.bfloat16)
        g1 = torch.randn(seq_len, 1, HEADS * HEAD_DIM, device=device, dtype=torch.bfloat16)

        torch.manual_seed(84)
        mean_core = _build_core_attention(
            _bi_cp_config(
                context_parallel_size=1,
                dsa_fwd_use_dense_attn=dense_warmup,
                dsa_indexer_use_sparse_loss=sparse_loss,
                calculate_per_token_loss=False,
            )
        )
        _attach_dummy_dense_attn(mean_core)
        state = {k: v.detach().clone() for k, v in mean_core.state_dict().items()}

        pt_core = _build_core_attention(
            _bi_cp_config(
                context_parallel_size=1,
                dsa_fwd_use_dense_attn=dense_warmup,
                dsa_indexer_use_sparse_loss=sparse_loss,
                calculate_per_token_loss=True,
            )
        )
        pt_core.load_state_dict(state)
        _attach_dummy_dense_attn(pt_core)

        DSAIndexerLossAutoScaler.set_loss_scale(torch.ones((), device=device))
        mean_loss, mean_raw, mean_dwq, mean_dwk = _run_step(
            mean_core, q1, k1, v1, h1, g1, mask_type=AttnMaskType.causal
        )
        pt_loss_1, pt_raw_1, pt_dwq_1, pt_dwk_1 = _run_step(
            pt_core, q1, k1, v1, h1, g1, mask_type=AttnMaskType.causal
        )

        # Double identical rows along the batch dimension.
        q2 = q1.repeat(1, 2, 1, 1)
        k2 = k1.repeat(1, 2, 1, 1)
        v2 = v1.repeat(1, 2, 1, 1)
        h2 = h1.repeat(1, 2, 1)
        g2 = g1.repeat(1, 2, 1)
        pt_loss_2, pt_raw_2, pt_dwq_2, pt_dwk_2 = _run_step(
            pt_core, q2, k2, v2, h2, g2, mask_type=AttnMaskType.causal
        )

        assert pt_loss_1.item() > 0.0
        torch.testing.assert_close(pt_loss_1, mean_loss, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(pt_raw_1, mean_raw, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(pt_loss_2, pt_loss_1, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(pt_raw_2, pt_raw_1, rtol=1e-5, atol=1e-6)

        torch.testing.assert_close(pt_dwq_1, mean_dwq * seq_len, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(pt_dwk_1, mean_dwk * seq_len, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(pt_dwq_2, pt_dwq_1 * 2, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(pt_dwk_2, pt_dwk_1 * 2, rtol=2e-2, atol=2e-2)

        # 2. Packed THD with padding: CP=1 reference for CP=2 check below.
        seq_lengths = [100, 50]
        padded_lengths = [128, 64]
        valid_tokens = sum(seq_lengths)
        total_padded = sum(padded_lengths)
        torch.manual_seed(85)
        qp_full = torch.randn(total_padded, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
        kp_full = torch.randn(total_padded, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
        vp_full = torch.randn(total_padded, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
        hp_full = torch.randn(total_padded, 1, hidden, device=device, dtype=torch.bfloat16)
        gp_full = torch.randn(total_padded, HEADS * HEAD_DIM, device=device, dtype=torch.bfloat16)
        packed_params = _packed_thd_params(seq_lengths, device, padded_lengths=padded_lengths)

        mean_thd_loss, mean_thd_raw, mean_thd_dwq, mean_thd_dwk = _run_step(
            mean_core,
            qp_full,
            kp_full,
            vp_full,
            hp_full,
            gp_full,
            mask_type=AttnMaskType.padding_causal,
            packed_params=packed_params,
        )
        pt_thd_loss, pt_thd_raw, pt_thd_dwq, pt_thd_dwk = _run_step(
            pt_core,
            qp_full,
            kp_full,
            vp_full,
            hp_full,
            gp_full,
            mask_type=AttnMaskType.padding_causal,
            packed_params=packed_params,
        )
        torch.testing.assert_close(pt_thd_loss, mean_thd_loss, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(pt_thd_raw, mean_thd_raw, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(pt_thd_dwq, mean_thd_dwq * valid_tokens, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(pt_thd_dwk, mean_thd_dwk * valid_tokens, rtol=2e-2, atol=2e-2)
    finally:
        Utils.destroy_model_parallel()

    if Utils.world_size < 2:
        return

    # 3. Packed THD with padding under CP=2 + calculate_per_token_loss=True:
    # schedules.py leaves loss_scale=1.0 (no CP factor) and DDP sums grads without 1/dp_cp.
    Utils.initialize_model_parallel(context_parallel_size=2)
    try:
        device = torch.device("cuda")
        cp_group = parallel_state.get_context_parallel_group()
        cp_rank = torch.distributed.get_rank(cp_group)
        packed_params_cp = _packed_thd_params(seq_lengths, device, padded_lengths=padded_lengths)
        local_idx = _cp_local_indices(
            "thd", total_padded, packed_params_cp.cu_seqlens_q_padded, 2, cp_rank, device
        )

        cp_core = _build_core_attention(
            _bi_cp_config(
                context_parallel_size=2,
                dsa_fwd_use_dense_attn=dense_warmup,
                dsa_indexer_use_sparse_loss=sparse_loss,
                calculate_per_token_loss=True,
            )
        )
        cp_core.load_state_dict(state)
        _attach_dummy_dense_attn(cp_core)

        DSAIndexerLossAutoScaler.set_loss_scale(torch.ones((), device=device))
        cp_loss, cp_raw, cp_dwq, cp_dwk = _run_step(
            cp_core,
            qp_full.index_select(0, local_idx),
            kp_full.index_select(0, local_idx),
            vp_full.index_select(0, local_idx),
            hp_full.index_select(0, local_idx),
            gp_full.index_select(0, local_idx),
            mask_type=AttnMaskType.padding_causal,
            packed_params=packed_params_cp,
        )
        # Tracker weighted by cp_size via reduce_group; reduce_loss_in_tracker sums & divides by cp.
        torch.distributed.all_reduce(cp_loss, group=cp_group)
        cp_loss /= 2
        torch.distributed.all_reduce(cp_raw, group=cp_group)
        cp_raw /= 2
        # DDP sums unaveraged per-token grads across CP ranks.
        torch.distributed.all_reduce(cp_dwq, group=cp_group)
        torch.distributed.all_reduce(cp_dwk, group=cp_group)

        torch.testing.assert_close(cp_loss, pt_thd_loss, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(cp_raw, pt_thd_raw, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(cp_dwq, pt_thd_dwq, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(cp_dwk, pt_thd_dwk, rtol=2e-2, atol=2e-2)
    finally:
        Utils.destroy_model_parallel()
