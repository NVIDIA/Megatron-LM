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


def _zigzag_shard(tensor: torch.Tensor, cp_size: int, cp_rank: int) -> torch.Tensor:
    chunk = tensor.size(0) // (2 * cp_size)
    front = tensor[cp_rank * chunk : (cp_rank + 1) * chunk]
    back = tensor[(2 * cp_size - cp_rank - 1) * chunk : (2 * cp_size - cp_rank) * chunk]
    return torch.cat((front, back), dim=0).contiguous()


def _zigzag_gather(local: torch.Tensor, cp_group) -> torch.Tensor:
    from megatron.core.transformer.experimental_attention_variant.dsa_layout import (
        build_zigzag_allgather_cp_key_reorder,
    )

    cp_size = cp_group.size()
    shards = [torch.empty_like(local) for _ in range(cp_size)]
    torch.distributed.all_gather(shards, local.contiguous(), group=cp_group)
    gathered = torch.cat(shards, dim=0)
    reorder = build_zigzag_allgather_cp_key_reorder(local.size(0), cp_size, local.device)
    return gathered.index_select(0, reorder)


@pytest.mark.parametrize("cp_size", [2, 4])
@pytest.mark.parametrize("sparse_loss", [True, False], ids=["sparse-loss", "dense-loss"])
def test_dsa_gqa_all_gather_cp_matches_cp1(cp_size, sparse_loss):
    """All-gather CP forward is bitwise equal to CP=1; backward gradients agree."""
    from megatron.core import parallel_state
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        set_batch_invariant_mode,
    )
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossLoggingHelper,
    )
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size < cp_size:
        pytest.skip(f"CP={cp_size} requires at least {cp_size} ranks, got {Utils.world_size}")

    # CP=1 reference (initialize first so torch.cuda.set_device selects this rank's GPU).
    Utils.initialize_model_parallel(context_parallel_size=1)
    try:
        seq_len, batch, hidden = 1024, 2, 256
        torch.manual_seed(42)
        q_full = torch.randn(seq_len, batch, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        k_full = torch.randn(seq_len, batch, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        v_full = torch.randn(seq_len, batch, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        h_full = torch.randn(seq_len, batch, hidden, device="cuda", dtype=torch.bfloat16)
        grad_out_full = torch.randn(
            seq_len, batch, HEADS * HEAD_DIM, device="cuda", dtype=torch.bfloat16
        )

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
                    attn_mask_type=AttnMaskType.causal,
                )
            q1 = q_full.detach().clone().requires_grad_(True)
            k1 = k_full.detach().clone().requires_grad_(True)
            v1 = v_full.detach().clone().requires_grad_(True)
            ref_out = core1(
                q1,
                k1,
                v1,
                None,
                hidden_states=h_full,
                use_indexer_rope=True,
                attn_mask_type=AttnMaskType.causal,
            )
            ref_out.backward(grad_out_full)
            ref_dq = q1.grad.detach().clone()
            ref_dk = k1.grad.detach().clone()
            ref_dv = v1.grad.detach().clone()
            ref_dwq = core1.indexer.linear_q.weight.grad.detach().clone()
            ref_dwk = core1.indexer.linear_k.weight.grad.detach().clone()
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
    finally:
        Utils.destroy_model_parallel()

    # CP=cp_size run.
    Utils.initialize_model_parallel(context_parallel_size=cp_size)
    try:
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
        cp_group = parallel_state.get_context_parallel_group()
        cp_rank = cp_group.rank()
        cfg = _bi_cp_config(context_parallel_size=cp_size, dsa_indexer_use_sparse_loss=sparse_loss)
        core = _build_core_attention(cfg)
        core.load_state_dict(state)

        q_loc = _zigzag_shard(q_full, cp_size, cp_rank)
        k_loc = _zigzag_shard(k_full, cp_size, cp_rank)
        v_loc = _zigzag_shard(v_full, cp_size, cp_rank)
        h_loc = _zigzag_shard(h_full, cp_size, cp_rank)
        grad_out_loc = _zigzag_shard(grad_out_full, cp_size, cp_rank)

        with set_batch_invariant_mode(True):
            with torch.no_grad():
                cp_nograd = core(
                    q_loc,
                    k_loc,
                    v_loc,
                    None,
                    hidden_states=h_loc,
                    use_indexer_rope=True,
                    attn_mask_type=AttnMaskType.causal,
                )
            assert torch.equal(_zigzag_gather(cp_nograd, cp_group), ref_nograd)

            qc = q_loc.detach().clone().requires_grad_(True)
            kc = k_loc.detach().clone().requires_grad_(True)
            vc = v_loc.detach().clone().requires_grad_(True)
            cp_out = core(
                qc,
                kc,
                vc,
                None,
                hidden_states=h_loc,
                use_indexer_rope=True,
                attn_mask_type=AttnMaskType.causal,
            )
            assert torch.equal(_zigzag_gather(cp_out, cp_group), ref_out)

            cp_out.backward(grad_out_loc)
            dq = _zigzag_gather(qc.grad, cp_group)
            dk = _zigzag_gather(kc.grad, cp_group)
            dv = _zigzag_gather(vc.grad, cp_group)
            dwq = core.indexer.linear_q.weight.grad.detach().clone()
            dwk = core.indexer.linear_k.weight.grad.detach().clone()
            torch.distributed.all_reduce(dwq, op=torch.distributed.ReduceOp.AVG, group=cp_group)
            torch.distributed.all_reduce(dwk, op=torch.distributed.ReduceOp.AVG, group=cp_group)

        torch.testing.assert_close(dq, ref_dq, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(dk, ref_dk, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dv, ref_dv, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dwq, ref_dwq, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dwk, ref_dwk, rtol=2e-2, atol=2e-2)
        DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
    finally:
        Utils.destroy_model_parallel()
