# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Test paired RoPE against Megatron, including storage shared with other consumers."""

import sys
from types import SimpleNamespace

import pytest
import torch

from megatron.core.models.common.embeddings.rope_utils import _apply_rotary_pos_emb_bshd
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
from megatron.core.ops.attention.rope.backends import select_paired_rope
from megatron.core.ops.attention.rope.liger_rope import apply_paired_rope
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def test_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "liger_kernel.ops.rope", None)
    assert select_paired_rope(False) is None
    with pytest.raises(ImportError, match="Liger paired RoPE"):
        select_paired_rope(True)


def test_in_place_only_release_is_not_selected(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "liger_kernel.ops.rope", SimpleNamespace(LigerRopeFunction=object)
    )
    with pytest.raises(ImportError, match="LigerStridedRopeFunction"):
        select_paired_rope(True)


def test_liger_rope_requires_strided_release(monkeypatch):
    # A pre-release source checkout can export the symbol before its version is bumped.
    monkeypatch.setitem(sys.modules, "liger_kernel", SimpleNamespace(__version__="0.8.6"))
    monkeypatch.setitem(
        sys.modules,
        "liger_kernel.ops.rope",
        SimpleNamespace(LigerStridedRopeFunction=torch.autograd.Function),
    )
    with pytest.raises(ImportError, match=r"liger_kernel\.ops\.rope>=0\.8\.7"):
        select_paired_rope(True)


def test_shared_projection_views_and_fp32_tables():
    q, k, _ = torch.randn(1, 3, 8, 16, dtype=torch.bfloat16).split([4, 2, 2], dim=2)
    angles = torch.randn(1, 1, 1, 4, dtype=torch.bfloat16)

    def kernel(query, key, cos, sin, width, seq_dim):
        assert query is q and key is k
        assert (width, seq_dim) == (8, 0)
        table = angles[:, 0, 0].float()
        torch.testing.assert_close(cos, table.cos() * 1.25)
        torch.testing.assert_close(sin, table.sin() * 1.25)
        return query, key

    apply_paired_rope(kernel, q, k, angles.repeat(1, 1, 1, 2), 1.25)


@pytest.mark.parametrize(
    "override",
    [{"apply_rope_fusion": True}, {"rotary_interleaved": True}, {"fused_single_qkv_rope": True}],
)
def test_conflicting_config(override):
    with pytest.raises(ValueError, match="Liger paired RoPE"):
        TransformerConfig(
            num_layers=1, hidden_size=64, num_attention_heads=4, use_liger_rope=True, **override
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Liger kernels need CUDA")
@pytest.mark.parametrize("seq,batch,width", [(17, 1, 16), (17, 2, 8), (1, 3, 8)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_paired_rope_parity(seq, batch, width, dtype):
    pytest.importorskip("liger_kernel.ops.rope")
    op = select_paired_rope(True)
    x = torch.randn(seq, batch, 8, 16, device="cuda", dtype=dtype, requires_grad=True)
    q, k, _ = x.split([4, 2, 2], dim=2)
    original = x.detach().clone()
    angles = torch.randn(seq, 1, 1, width // 2, device="cuda").repeat(1, 1, 1, 2)
    expected = tuple(_apply_rotary_pos_emb_bshd(v.float(), angles).to(dtype) for v in (q, k))
    actual = op(q, k, angles, 1.0)
    assert all(v.is_contiguous() for v in actual)
    grads = torch.randn_like(x).split([4, 2, 2], dim=2)[:2]
    originals = tuple(g.clone() for g in grads)
    expected_dx = torch.autograd.grad(expected, x, grads, retain_graph=True)[0]
    actual_dx = torch.autograd.grad(actual, x, grads)[0]
    tol = 0.01 if dtype == torch.bfloat16 else 1e-5
    for a, e in zip((*actual, actual_dx), (*expected, expected_dx)):
        torch.testing.assert_close(a, e, atol=tol, rtol=tol)
    assert torch.equal(x, original)
    assert all(torch.equal(g, og) for g, og in zip(grads, originals))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Liger kernels need CUDA")
def test_local_self_attention_with_multiple_batch_items():
    pytest.importorskip("liger_kernel.ops.rope")
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(17)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            transformer_impl="local",
            use_liger_rope=True,
            attention_dropout=0.0,
        )
        layer = SelfAttention(
            config,
            get_gpt_layer_local_submodules().self_attention.submodules,
            layer_number=1,
            attn_mask_type=AttnMaskType.no_mask,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"]),
        ).cuda()
        x = torch.randn(17, 2, 64, device="cuda", requires_grad=True)
        angles = torch.randn(17, 1, 1, 8, device="cuda").repeat(1, 1, 1, 2)
        y, _ = layer(x, None, rotary_pos_emb=angles)
        assert y.shape == x.shape
        assert torch.isfinite(torch.autograd.grad(y.sum(), x)[0]).all()
    finally:
        Utils.destroy_model_parallel()
