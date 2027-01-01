# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check the optional cuDNN indexer target independently of top-k selection."""

import pytest
import torch

from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact


@pytest.mark.parametrize("all_rows_nonempty", [False, True])
def test_dsa_backward_teacher_replays(all_rows_nonempty):
    pytest.importorskip("flash_mla")
    pytest.importorskip("cudnn")
    from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels as ops

    torch.manual_seed(42)
    q = torch.randn(4, 1, 32, 576, device="cuda", dtype=torch.bfloat16)
    if not ops.supports_indexer_loss_in_backward(q):
        pytest.skip("Requires cuDNN teacher output on SM90")
    kv = torch.randn(256, 1, 576, device="cuda", dtype=q.dtype)
    slots = torch.arange(256, device="cuda", dtype=torch.int32).expand(1, 4, -1).clone()
    lengths = torch.full((1, 4), 256, device="cuda", dtype=torch.int32)
    scale = 576**-0.5
    out, lse, query, key, sink, ids, counts = ops._run_sparse_attention_forward(
        q, kv, slots, scale, 512, topk_length=lengths
    )

    def teacher(dout):
        return ops._run_sparse_attention_backward(
            q_flat=query,
            kv_flat=key,
            attn_sink=sink,
            global_idxs=ids,
            out_flat=out,
            lse=lse,
            topk_length=counts,
            softmax_scale=scale,
            sq=4,
            b=1,
            num_heads=32,
            d=576,
            skv=256,
            grad_output=dout,
            all_rows_nonempty=all_rows_nonempty,
            return_cli_target=True,
        )[2]

    grad = torch.randn_like(out)
    target = teacher(grad)
    # Only the 32 real heads may contribute when the kernel pads to 64.
    logits = torch.einsum("shd,kd->shk", query.float(), key.float()) * scale
    expected = logits.softmax(-1).mean(dim=1)
    torch.testing.assert_close(target, expected, rtol=0.01, atol=1e-5)
    torch.testing.assert_close(target, teacher(torch.zeros_like(out)), rtol=0, atol=0)
    assert_replays_bit_exact(
        teacher,
        (grad,),
        backward=False,
        replays=3,
        contention=True,
        what="DSA sparse indexer backward teacher",
    )
