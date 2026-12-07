# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Context-parallel QSA selection, mask and attention gradient parity."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from megatron.bridge.models.qwen.modeling_qwen4_exp import qsa
from megatron.core.packed_seq_params import PackedSeqParams


def _check_packed_cp_sparse_attention(cp_group, device, backend, documents, tied_scores):
    """Compare local mask bytes, outputs and gradients with one global attention."""
    torch.manual_seed(51)
    lengths = [stop - start for start, stop in zip(documents, documents[1:])]
    length = documents[-1]
    boundaries = torch.tensor(documents, device=device, dtype=torch.int32)
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=boundaries,
        cu_seqlens_kv=boundaries,
        max_seqlen_q=max(lengths),
        max_seqlen_kv=max(lengths),
    )
    # The short document selects every complete block. CP cuts the longer documents
    # inside compression blocks, and MRoPE varies with the physical global token.
    rank = cp_group.rank()
    indices = torch.cat(
        [
            torch.arange(start, stop, device=device).chunk(4)[i]
            for start, stop in zip(documents, documents[1:])
            for i in (rank, 3 - rank)
        ]
    )
    width = 16
    hidden = torch.randn(length, 1, 3 * width, device=device)
    if tied_scores:
        hidden[..., : 2 * width] = 0
    rotary = torch.randn(length, 1, 1, width, device=device)

    def index(hidden, rotary, group):
        module = qsa.QSAIndexer.__new__(qsa.QSAIndexer)
        torch.nn.Module.__init__(module)
        module.config = SimpleNamespace(
            context_parallel_size=1 if group is None else group.size(),
            sequence_parallel=False,
            qwen4_mrope=True,
            apply_rope_fusion=False,
            apply_rotary_pos_emb_in_fp32=False,
            rotary_interleaved=False,
        )
        module.pg_collection = SimpleNamespace(cp=group)
        module.n_heads, module.kv_heads, module.head_dim = 2, 1, width
        module.compress_ratio, module.block_topk, module.rotary_interleaved = 4, 1, False
        module.q_layernorm = module.k_layernorm = torch.nn.Identity()
        module.index_qk_proj = lambda x: (x, None)
        if group is None:
            return module(hidden, rotary, params)
        pool = Mock(wraps=module._pool_keys)
        module._pool_keys = pool
        result = module(hidden, rotary, params)
        # Only sparse documents allocate pooled keys, individually at their own width.
        assert [call.args[3] for call in pool.call_args_list] == [n for n in lengths if n // 4 > 1]
        return result

    reference_selection = index(hidden, rotary, None)
    local_selection = index(hidden[indices], rotary[indices], cp_group)
    expected = reference_selection.selected_bits.view(length, -1)[indices]
    torch.testing.assert_close(local_selection.selected_bits.view_as(expected), expected)
    assert not local_selection.all_selected
    torch.testing.assert_close(
        qsa.build_qsa_dense_mask(local_selection, len(indices)),
        qsa.build_qsa_dense_mask(reference_selection, length)[:, indices],
    )

    def attend(tensors, selection, engine):
        module = qsa.QSACoreAttention.__new__(qsa.QSACoreAttention)
        torch.nn.Module.__init__(module)
        module.config = SimpleNamespace(qsa_force_sparse=True)
        module.softmax_scale, module.sparse_backend = width**-0.5, engine
        module.set_selection(selection)
        if engine == "flex":
            module._dense_masked_forward = Mock(
                side_effect=AssertionError("expected the FlexAttention kernel")
            )
        return module(*tensors, attention_mask=None, packed_seq_params=params)

    tensors = [torch.randn(length, h, width, device=device, requires_grad=True) for h in (2, 1, 1)]
    local = [x.detach()[indices].requires_grad_() for x in tensors]
    reference = attend(tensors, reference_selection, "dense_masked")
    actual = attend(local, local_selection, backend)
    grad = torch.randn_like(reference)
    reference.backward(grad)
    actual.backward(grad[indices])
    atol = 2e-3 if device.type == "cuda" else 2e-5
    torch.testing.assert_close(actual, reference[indices], atol=atol, rtol=atol)
    for operand, local_operand in zip(tensors, local):
        torch.testing.assert_close(local_operand.grad, operand.grad[indices], atol=atol, rtol=atol)

    # Compare identical CP kernel invocations byte for byte in addition to CP1
    # numerical parity. Include remote gradient contributions via reduce-scatter.
    replay_inputs = [x.detach().clone().requires_grad_() for x in local]
    replay = attend(replay_inputs, local_selection, backend)
    replay.backward(grad[indices])
    for first, second in zip(
        [actual, *(x.grad for x in local)], [replay, *(x.grad for x in replay_inputs)]
    ):
        assert torch.equal(
            first.detach().contiguous().view(torch.uint8),
            second.detach().contiguous().view(torch.uint8),
        )


def _distributed_worker(rank, rendezvous, use_cuda):
    if use_cuda:
        torch.cuda.set_device(rank)
    device = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    dist.init_process_group(
        "nccl" if use_cuda else "gloo", init_method=rendezvous, rank=rank, world_size=2
    )
    try:
        mixed = (0, 4, 16, 36)
        for documents, tied_scores in ((mixed, False), (mixed, True), ((0, 36), False)):
            _check_packed_cp_sparse_attention(
                dist.group.WORLD,
                device,
                "flex" if use_cuda else "dense_masked",
                documents,
                tied_scores,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("use_cuda", [False, True], ids=("gloo-reference", "nccl-flex"))
def test_packed_sparse_cp_forward_and_backward(tmp_path, use_cuda):
    if use_cuda and torch.cuda.device_count() < 2:
        pytest.skip("Distributed FlexAttention requires two GPUs.")
    mp.spawn(_distributed_worker, args=((tmp_path / "init").as_uri(), use_cuda), nprocs=2)


@pytest.mark.parametrize("ratio", [4, 65])
def test_direct_flex_mask_covers_selected_bytes_and_tails(monkeypatch, ratio):
    """Unaligned packed documents, byte intervals and partial final tiles."""

    def fail_dense(*args, **kwargs):
        pytest.fail("CP mask construction materialized a query-by-key predicate.")

    monkeypatch.setattr(qsa, "create_block_mask", fail_dense)
    nkeys = 752
    local_indices = torch.cat(
        [
            torch.arange(start, stop).chunk(4)[part]
            for start, stop in ((0, 292), (292, nkeys))
            for part in (0, 3)
        ]
    )
    docs = torch.cat((torch.zeros(292), torch.ones(nkeys - 292))).int().unsqueeze(0)
    positions = torch.cat((torch.arange(292), torch.arange(nkeys - 292))).int().unsqueeze(0)
    nbytes = ((nkeys - 292) // ratio + 8) // 8
    pos = positions[0, local_indices]
    visible = (pos + 1) // ratio
    selected = (visible.long() // 3).clamp_min(0)
    bits = torch.zeros(local_indices.numel(), nbytes, dtype=torch.uint8)
    bits[torch.arange(len(local_indices)), selected // 8] = (
        (visible > 0).long() << (selected % 8)
    ).byte()
    selection = qsa.QSASelection(
        docs,
        positions,
        bits.flatten(),
        nbytes,
        torch.tensor(nbytes),
        ratio,
        False,
        cp_layout=SimpleNamespace(indices=local_indices),
    )
    block_mask = qsa._qsa_block_mask(selection, 1, len(local_indices), nkeys)
    candidates = block_mask.to_dense()[0, 0].bool()
    assert not candidates.all()
    candidates = candidates.repeat_interleave(128, 0).repeat_interleave(128, 1)[
        : len(local_indices), :nkeys
    ]
    query, key = torch.arange(len(local_indices))[:, None], torch.arange(nkeys)[None]
    token_mask = block_mask.mask_mod(0, 0, query, key)
    expected = qsa.build_qsa_dense_mask(selection, len(local_indices))[0]
    torch.testing.assert_close(candidates & token_mask, expected)
    # Forward and backward metadata can be replayed from detached byte selections.
    replay = qsa._qsa_block_mask(selection, 1, len(local_indices), nkeys)
    for kind in ("kv", "q"):
        torch.testing.assert_close(
            getattr(replay, f"{kind}_num_blocks"), getattr(block_mask, f"{kind}_num_blocks")
        )
        torch.testing.assert_close(
            getattr(replay, f"{kind}_indices"), getattr(block_mask, f"{kind}_indices")
        )


def test_131072_token_direct_block_mask(monkeypatch):
    """Build actual CP8-shaped mask metadata for the released context length on CPU."""

    def fail_dense(*args, **kwargs):
        pytest.fail("Long-context QSA attempted a dense mask.")

    monkeypatch.setattr(qsa, "create_block_mask", fail_dense)
    length = 131072
    ratio = 4
    chunk = length // 16
    indices = torch.cat((torch.arange(chunk), torch.arange(length - chunk, length)))
    nbytes = (length // ratio + 8) // 8
    bits = torch.zeros(len(indices), nbytes, dtype=torch.uint8)
    # Late queries select the first historical compression block and their partial tail.
    bits[chunk:, 0] = 1
    positions = torch.arange(length, dtype=torch.int32).view(1, -1)
    selection = qsa.QSASelection(
        torch.zeros_like(positions),
        positions,
        bits.flatten(),
        nbytes,
        torch.tensor(nbytes),
        ratio,
        False,
        cp_layout=SimpleNamespace(indices=indices),
    )
    mask = qsa._qsa_block_mask(selection, 1, len(indices), length)
    assert mask.seq_lengths == (16384, 131072)
    candidates = mask.to_dense()[0, 0]
    assert candidates.shape == (128, 1024)
    assert candidates[-1].nonzero(as_tuple=True)[0].tolist() == [0, 1023]
