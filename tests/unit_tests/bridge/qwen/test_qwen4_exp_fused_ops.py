# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit and parity tests for Qwen4-Exp fused GDN norm, fused GatedResidual, and Engram offload."""

from __future__ import annotations

import os
import types
import weakref

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.bridge.models.qwen.qwen4_exp.modeling import (
    ep_ngram_embedding,
    fused_ops,
    gated_residual,
)
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import (
    Qwen4ExpModelConfig,
    Qwen4ExpTransformerConfig,
)
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.unit


def _base_transformer_kwargs(**overrides):
    kwargs = dict(
        num_layers=2,
        hidden_size=256,
        num_attention_heads=4,
        kv_channels=64,
        linear_attention_freq=2,
        mhc_num_residual_streams=4,
        mhc_gated_residual_rank=32,
        qsa_indexer_n_heads=2,
        qsa_indexer_head_dim=64,
        qsa_indexer_budget=16,
        qsa_indexer_compress_ratio=4,
        params_dtype=torch.bfloat16,
        bf16=True,
        sequence_parallel=False,
    )
    kwargs.update(overrides)
    return kwargs


def _make_offload_embedding(
    num_embeddings: int = 128,
    embedding_dim: int = 16,
    *,
    dtype: torch.dtype = torch.bfloat16,
    pin_memory: bool = True,
    device: str = "cpu",
) -> ep_ngram_embedding.FrozenEPNgramEmbedding:
    """Build a single-rank offloaded FrozenEPNgramEmbedding without initializing distributed."""
    mod = ep_ngram_embedding.FrozenEPNgramEmbedding.__new__(
        ep_ngram_embedding.FrozenEPNgramEmbedding
    )
    torch.nn.Module.__init__(mod)
    mod.ep_rank = 0
    mod.ep_size = 1
    mod.num_embeddings = mod.global_num_embeddings = num_embeddings
    mod.local_num_embeddings = num_embeddings
    mod.embedding_dim = embedding_dim
    mod.row_start = 0
    mod.row_end = num_embeddings
    mod.offload_to_cpu = True
    mod.pin_memory = pin_memory
    mod._compute_device = torch.device("cpu")
    if device == "meta":
        weight = torch.empty((num_embeddings, embedding_dim), dtype=dtype, device="meta")
    else:
        torch.manual_seed(42)
        weight = torch.randn((num_embeddings, embedding_dim), dtype=dtype, device="cpu")
        if pin_memory and torch.cuda.is_available():
            weight = ep_ngram_embedding._to_host(weight, pin=True)
    mod.weight = torch.nn.Parameter(weight, requires_grad=False)
    mod.weight.allreduce = False
    mod.weight.is_embedding_or_output_parameter = True
    return mod


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_ops.HAVE_TRITON, reason="needs CUDA + Triton"
)
@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
@pytest.mark.parametrize("zero_centered", [False, True])
@pytest.mark.parametrize("strided", [False, True], ids=("contig", "strided"))
def test_fused_gdn_gated_norm_parity(activation, zero_centered, strided):
    """Fused Triton GDN gated RMSNorm matches reference forward and gradients."""
    torch.manual_seed(11)
    if strided:
        x_base = torch.randn(2, 32, 4, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        g_base = torch.randn(2, 32, 4, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    else:
        x_base = torch.randn(2, 32, 4, 128, device="cuda", dtype=torch.bfloat16)
        g_base = torch.randn(2, 32, 4, 128, device="cuda", dtype=torch.bfloat16)
    w_base = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.1
    dy = torch.randn_like(x_base)
    eps = 1e-6

    x1 = x_base.clone().detach().requires_grad_()
    g1 = g_base.clone().detach().requires_grad_()
    w1 = w_base.clone().detach().requires_grad_()
    xf = x1.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    eff_w = (w1.float() + 1.0) if zero_centered else w1.float()
    normed = (xf * rstd * eff_w).to(x1.dtype).float()
    gate_act = torch.sigmoid(g1.float()) if activation == "sigmoid" else F.silu(g1.float())
    y_ref = (normed * gate_act).to(x1.dtype)
    y_ref.backward(dy)

    x2 = x_base.clone().detach().requires_grad_()
    g2 = g_base.clone().detach().requires_grad_()
    w2 = w_base.clone().detach().requires_grad_()
    y_tri = fused_ops.fused_gdn_gated_norm(
        x2, g2, w2, eps, zero_centered=zero_centered, activation=activation
    )
    y_tri.backward(dy)

    torch.testing.assert_close(y_tri, y_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x2.grad, x1.grad, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(g2.grad, g1.grad, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(w2.grad, w1.grad, atol=5e-2, rtol=3e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_ops.HAVE_TRITON, reason="needs CUDA + Triton"
)
@pytest.mark.parametrize("w_norm_dtype", [torch.bfloat16, torch.float32], ids=("bf16", "fp32"))
def test_fused_gated_residual_chain_and_lookahead_parity(w_norm_dtype):
    """Two chained GatedResidualHyperConnections + output mixer match reference with lookahead."""
    torch.manual_seed(17)
    cfg_ref = Qwen4ExpTransformerConfig(**_base_transformer_kwargs(qwen4_fused_ops=False))
    cfg_tri = Qwen4ExpTransformerConfig(**_base_transformer_kwargs(qwen4_fused_ops=True))

    def _build_chain(cfg):
        hc1 = gated_residual.GatedResidualHyperConnection(cfg, layer_number=1).cuda()
        hc2 = gated_residual.GatedResidualHyperConnection(cfg, layer_number=1).cuda()
        out_mix = gated_residual.GatedResidualOutputMixer(cfg).cuda()
        hc1._gr_next_hc = weakref.ref(hc2)
        hc2._gr_next_cross_layer_hc = weakref.ref(out_mix)
        return hc1, hc2, out_mix

    ref_mods = _build_chain(cfg_ref)
    tri_mods = _build_chain(cfg_tri)
    for r_m, t_m in zip(ref_mods, tri_mods):
        with torch.no_grad():
            r_m.hc_norm.weight = torch.nn.Parameter(
                torch.randn_like(r_m.hc_norm.weight, dtype=w_norm_dtype) * 0.1
            )
            t_m.hc_norm.weight = torch.nn.Parameter(r_m.hc_norm.weight.detach().clone())
        t_m.load_state_dict(r_m.state_dict())

    s, b, n, c = 32, 2, 4, 256
    x_init = torch.randn(s, b, n * c, device="cuda", dtype=torch.bfloat16)
    sub1 = torch.randn(s, b, c, device="cuda", dtype=torch.bfloat16) * 0.5
    sub2 = torch.randn(s, b, c, device="cuda", dtype=torch.bfloat16) * 0.5
    go = torch.randn(s, b, c, device="cuda", dtype=torch.bfloat16)

    def _run(mods):
        hc1, hc2, out_mix = mods
        x = x_init.clone().requires_grad_()
        s1 = sub1.clone().requires_grad_()
        s2 = sub2.clone().requires_grad_()
        in1, hres1, inj1, res1 = hc1(x, return_residual=True)
        h1 = hc1.fused_h_res_h_post_bda(hres1, res1, inj1, (in1 + s1, None), 0.0, True, False)
        in2, hres2, inj2, res2 = hc2(h1, return_residual=True)
        h2 = hc2.fused_h_res_h_post_bda(hres2, res2, inj2, (in2 + s2, None), 0.0, True, False)
        y = out_mix(h2)
        y.backward(go)
        grads = [x.grad, s1.grad, s2.grad] + [p.grad for m in mods for p in m.parameters()]
        return y.detach(), grads

    y_ref, grads_ref = _run(ref_mods)
    y_tri, grads_tri = _run(tri_mods)

    torch.testing.assert_close(y_tri, y_ref, atol=3e-2, rtol=2e-2)
    for g_tri, g_ref in zip(grads_tri, grads_ref):
        torch.testing.assert_close(g_tri, g_ref, atol=8e-2, rtol=5e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_ops.HAVE_TRITON, reason="needs CUDA + Triton"
)
def test_fused_gr_inject_large_hidden_parity():
    """fused_gr_inject with c > 2048 exercises the tiled _gr_inject_bwd_kernel path."""
    torch.manual_seed(23)
    s, b, n, c = 16, 2, 4, 2560
    scale = c**-0.5
    res_base = torch.randn(s, b, n * c, device="cuda", dtype=torch.bfloat16)
    inj_base = torch.randn(s, b, n, device="cuda", dtype=torch.bfloat16)
    x_base = (torch.randn(s, b, c, device="cuda", dtype=torch.float32) * scale).to(torch.bfloat16)
    dy = torch.randn_like(res_base)

    r1 = res_base.clone().requires_grad_()
    i1 = inj_base.clone().requires_grad_()
    x1 = x_base.clone().requires_grad_()
    y_ref = gated_residual.GatedResidualHyperConnection._inject(r1, i1, x1, None, n)
    y_ref.backward(dy)

    r2 = res_base.clone().requires_grad_()
    i2 = inj_base.clone().requires_grad_()
    x2 = x_base.clone().requires_grad_()
    y_tri = fused_ops.fused_gr_inject(r2, i2, x2, n)
    y_tri.backward(dy)

    torch.testing.assert_close(y_tri, y_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(r2.grad, r1.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(i2.grad, i1.grad, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(x2.grad, x1.grad, atol=3e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_ops.HAVE_TRITON, reason="needs CUDA + Triton"
)
@pytest.mark.parametrize(
    "grad_mode",
    ["dout_only", "dinj_only", "dres_only"],
    ids=("dinj_none", "dout_none", "both_none"),
)
def test_fused_gr_full_mix_partial_grads(grad_mode):
    """_FusedGRFullMix.backward handles dout=None, d_inj=None, and both None cleanly."""
    torch.manual_seed(29)
    cfg_ref = Qwen4ExpTransformerConfig(**_base_transformer_kwargs(qwen4_fused_ops=False))
    cfg_tri = Qwen4ExpTransformerConfig(**_base_transformer_kwargs(qwen4_fused_ops=True))
    hc_ref = gated_residual.GatedResidualHyperConnection(cfg_ref, layer_number=1).cuda()
    hc_tri = gated_residual.GatedResidualHyperConnection(cfg_tri, layer_number=1).cuda()
    with torch.no_grad():
        hc_ref.hc_norm.weight.normal_(0, 0.1)
    hc_tri.load_state_dict(hc_ref.state_dict())

    s, b, n, c = 16, 2, 4, 256
    x_init = torch.randn(s, b, n * c, device="cuda", dtype=torch.bfloat16)
    g_out = torch.randn(s, b, c, device="cuda", dtype=torch.bfloat16)
    g_inj = torch.randn(s, b, n, device="cuda", dtype=torch.bfloat16)
    g_res = torch.randn(s, b, n * c, device="cuda", dtype=torch.bfloat16)

    def _run(hc):
        x = x_init.clone().requires_grad_()
        block_in, _, inject, res = hc(x, return_residual=True)
        if grad_mode == "dout_only":
            loss = (block_in * g_out).sum()
        elif grad_mode == "dinj_only":
            loss = (inject * g_inj).sum() + (res * g_res).sum()
        else:
            loss = (res * g_res).sum()
        loss.backward()
        return [x.grad] + [p.grad for p in hc.parameters()]

    grads_ref = _run(hc_ref)
    grads_tri = _run(hc_tri)
    for g_tri, g_ref in zip(grads_tri, grads_ref):
        if g_ref is None:
            assert g_tri is None or torch.equal(g_tri, torch.zeros_like(g_tri))
        else:
            torch.testing.assert_close(g_tri, g_ref, atol=8e-2, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_frozen_ep_ngram_cpu_offload_exact_parity():
    """CPU-offloaded FrozenEPNgramEmbedding keeps weight on host and matches GPU lookup exactly."""
    Utils.initialize_distributed()
    ep_group = dist.group.WORLD
    cfg = Qwen4ExpTransformerConfig(
        **_base_transformer_kwargs(
            expert_tensor_parallel_size=1,
            ple_freeze_ngram_embeddings=True,
            ple_embedding_sharding="ep",
            ple_offload_ngram_embeddings=True,
            ple_offload_pin_memory=True,
        )
    )
    torch.manual_seed(31)
    emb_gpu = ep_ngram_embedding.FrozenEPNgramEmbedding(
        cfg,
        num_embeddings=1024,
        embedding_dim=32,
        init_method=lambda w: torch.nn.init.normal_(w, std=0.1),
        ep_group=ep_group,
        expt_dp_group=ep_group,
        offload_to_cpu=False,
    )
    torch.manual_seed(31)
    emb_cpu = ep_ngram_embedding.FrozenEPNgramEmbedding(
        cfg,
        num_embeddings=1024,
        embedding_dim=32,
        init_method=lambda w: torch.nn.init.normal_(w, std=0.1),
        ep_group=ep_group,
        expt_dp_group=ep_group,
        offload_to_cpu=True,
        pin_memory=True,
    )
    emb_cpu.weight.data.copy_(emb_gpu.weight.data.cpu())
    # .cuda() and .bfloat16() must keep the offloaded table pinned on CPU without GPU staging.
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    emb_cpu.cuda()
    emb_cpu.bfloat16()
    assert emb_cpu.weight.device.type == "cpu"
    assert emb_cpu.weight.is_pinned()
    assert torch.cuda.max_memory_allocated() - base_mem < emb_cpu.weight.nbytes

    row_ids = torch.randint(0, 1024, (2, 128, 4), device="cuda", dtype=torch.int64)
    out_gpu = emb_gpu(row_ids)
    out_cpu = emb_cpu(row_ids)
    assert out_cpu.device == row_ids.device
    assert torch.equal(out_cpu, out_gpu)

    # Dtype cast across two CUDA forward() calls must refresh _engram_val_cpu without crashing.
    emb_cpu.float()
    assert emb_cpu.weight.dtype == torch.float32
    assert emb_cpu._engram_val_cpu is None
    out_cpu_fp32 = emb_cpu(row_ids)
    assert out_cpu_fp32.dtype == torch.float32
    assert torch.equal(out_cpu_fp32, out_gpu.float())

    # Moving to .cpu() updates _compute_device so CPU lookup works, and .cuda() restores it.
    emb_cpu.cpu()
    assert emb_cpu._compute_device.type == "cpu"
    out_on_cpu = emb_cpu(row_ids.cpu())
    assert out_on_cpu.device.type == "cpu"
    assert torch.equal(out_on_cpu, out_gpu.float().cpu())
    emb_cpu.cuda()
    assert emb_cpu._compute_device.type == "cuda"
    assert torch.equal(emb_cpu(row_ids), out_gpu.float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_frozen_ep_ngram_offload_pin_memory_false_cuda():
    """pin_memory=False keeps host weights/buffers unpinned and moves CUDA weights back to CPU."""
    emb = _make_offload_embedding(num_embeddings=128, embedding_dim=16, pin_memory=False)
    emb.cuda()
    assert emb.weight.device.type == "cpu"
    assert not emb.weight.is_pinned()
    assert emb._compute_device.type == "cuda"

    # Manually place weight on CUDA, then _apply() must move it back to CPU even with pin_memory=False.
    emb.weight.data = emb.weight.data.cuda()
    assert emb.weight.device.type == "cuda"
    emb.cuda()
    assert emb.weight.device.type == "cpu"
    assert not emb.weight.is_pinned()

    row_ids = torch.randint(0, 128, (2, 16), device="cuda", dtype=torch.int64)
    out = emb(row_ids)
    assert out.device.type == "cuda"
    assert not emb._engram_req_cpu.is_pinned()
    assert not emb._engram_val_cpu.is_pinned()
    assert torch.equal(out.cpu(), emb.weight[row_ids.cpu()])


def test_frozen_ep_ngram_offload_dtype_cast_across_forwards():
    """Dtype cast between two forward() calls refreshes the cached host value buffer."""
    emb = _make_offload_embedding(
        num_embeddings=128, embedding_dim=16, dtype=torch.bfloat16, pin_memory=False
    )
    row_ids = torch.randint(0, 128, (2, 32), dtype=torch.int64)
    out_bf16 = emb(row_ids)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.equal(out_bf16, emb.weight[row_ids])

    emb.float()
    assert emb.weight.dtype == torch.float32
    assert emb._engram_val_cpu is None
    out_fp32 = emb(row_ids)
    assert out_fp32.dtype == torch.float32
    assert emb._engram_val_cpu.dtype == torch.float32
    assert torch.equal(out_fp32, emb.weight[row_ids])

    emb.bfloat16()
    out_bf16_again = emb(row_ids)
    assert out_bf16_again.dtype == torch.bfloat16
    assert torch.equal(out_bf16_again, emb.weight[row_ids])


@pytest.mark.parametrize("assign", [False, True], ids=("assign_false", "assign_true"))
def test_frozen_ep_ngram_offload_load_state_dict(assign):
    """_load_from_state_dict keeps weight on CPU, preserves metadata, and invalidates stale cache."""
    emb = _make_offload_embedding(
        num_embeddings=64, embedding_dim=16, dtype=torch.bfloat16, pin_memory=False
    )
    row_ids = torch.randint(0, 64, (2, 16), dtype=torch.int64)
    _ = emb(row_ids)
    assert emb._engram_val_cpu is not None

    new_weight = torch.randn((64, 16), dtype=torch.float32)
    emb.load_state_dict({"weight": new_weight}, assign=assign)
    assert emb.weight.device.type == "cpu"
    assert not emb.weight.requires_grad
    assert emb.weight.allreduce is False
    assert emb.weight.is_embedding_or_output_parameter is True
    expected_dtype = torch.float32 if assign else torch.bfloat16
    assert emb.weight.dtype == expected_dtype
    if assign:
        assert emb._engram_val_cpu is None
    out = emb(row_ids)
    assert out.dtype == expected_dtype
    assert torch.equal(out, emb.weight[row_ids])


def test_frozen_ep_ngram_offload_meta_tensor_handling():
    """Meta tensors stay on meta across dtype casts, .to('meta'), and strict=False loads."""
    emb = _make_offload_embedding(
        num_embeddings=64, embedding_dim=16, dtype=torch.float32, pin_memory=True, device="meta"
    )
    assert emb.weight.is_meta
    emb.bfloat16()
    assert emb.weight.is_meta
    assert emb.weight.dtype == torch.bfloat16
    emb.to("meta")
    assert emb.weight.is_meta

    # Missing key with strict=False must not crash trying to copy out of a meta tensor.
    missing, unexpected = emb.load_state_dict({}, strict=False)
    assert missing == ["weight"]
    assert unexpected == []
    assert emb.weight.is_meta

    # to_empty materializes the offloaded weight on CPU.
    emb.to_empty(device="cpu")
    assert emb.weight.device.type == "cpu"
    assert not emb.weight.is_meta
    assert emb._compute_device.type == "cpu"

    # Moving a materialized offloaded module back to meta must not leave it on CPU.
    emb.to("meta")
    assert emb.weight.is_meta


def test_frozen_ep_ngram_offload_invalid_row_ids():
    """Invalid row IDs (negative, out-of-range, wrong dtype) raise ValueError under offload."""
    emb = _make_offload_embedding(num_embeddings=64, embedding_dim=16, pin_memory=False)
    with pytest.raises(ValueError, match="Frozen EP lookup requires"):
        emb(torch.tensor([-1, 0, 1], dtype=torch.int64))
    with pytest.raises(ValueError, match="Frozen EP lookup requires"):
        emb(torch.tensor([0, 64], dtype=torch.int64))
    with pytest.raises(ValueError, match="Frozen EP lookup requires"):
        emb(torch.tensor([0, 1], dtype=torch.int32))


def test_frozen_ep_ngram_offload_pin_memory_fallback(monkeypatch):
    """RuntimeError from pin_memory=True falls back cleanly to pageable host RAM."""
    orig_empty = torch.empty

    def _failing_pin_empty(*args, **kwargs):
        if kwargs.get("pin_memory", False):
            raise RuntimeError("simulated pin_memory failure")
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "empty", _failing_pin_empty)

    host = ep_ngram_embedding._empty_host((8, 4), torch.bfloat16, pin=True)
    assert host.device.type == "cpu"
    assert host.shape == (8, 4)

    src = orig_empty((8, 4), dtype=torch.bfloat16, device="cpu")
    converted = ep_ngram_embedding._to_host(src, pin=True)
    assert converted.device.type == "cpu"
    assert converted.shape == (8, 4)


def test_engram_cpu_pool_recreated_after_fork(monkeypatch):
    """_get_engram_cpu_pool recreates the executor if os.getpid() changes after os.fork()."""
    ep_ngram_embedding._shutdown_engram_cpu_pool()
    fake_pid = [10001]
    monkeypatch.setattr(os, "getpid", lambda: fake_pid[0])
    try:
        pool1 = ep_ngram_embedding._get_engram_cpu_pool(2)
        assert ep_ngram_embedding._get_engram_cpu_pool(2) is pool1
        fake_pid[0] = 10002
        pool2 = ep_ngram_embedding._get_engram_cpu_pool(2)
        assert pool2 is not pool1
        pool1.shutdown(wait=False)
    finally:
        ep_ngram_embedding._shutdown_engram_cpu_pool()


def test_fused_ops_validation_and_guards(monkeypatch):
    """Direct fused_gdn_gated_norm validation, dy=None backward guards, and CUDA graph gate."""
    # Backward dy=None guards return None tuples without crashing.
    assert fused_ops._FusedGDNGatedNorm.backward(None, None) == (None, None, None, None, None, None)
    assert fused_ops._FusedGRInject.backward(None, None) == (None, None, None, None, None)

    # Cross-layer lookahead is gated off during CUDA graph capture.
    class _DummyHC:
        pass

    target = _DummyHC()
    src = types.SimpleNamespace(_gr_next_cross_layer_hc=weakref.ref(target))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert fused_ops.resolve_next_gr_hc(src) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert fused_ops.resolve_next_gr_hc(src) is target

    if fused_ops.HAVE_TRITON:
        x = torch.randn(2, 4, 128, dtype=torch.bfloat16)
        g = torch.randn_like(x)
        w = torch.randn(128, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="Unsupported GDN gate activation"):
            fused_ops.fused_gdn_gated_norm(x, g, w, 1e-6, activation="relu")
        with pytest.raises(ValueError, match="power-of-2"):
            fused_ops.fused_gdn_gated_norm(
                torch.randn(2, 4, 96, dtype=torch.bfloat16),
                torch.randn(2, 4, 96, dtype=torch.bfloat16),
                torch.randn(96, dtype=torch.bfloat16),
                1e-6,
            )
        with pytest.raises(ValueError, match="empty tensors"):
            fused_ops.fused_gdn_gated_norm(
                torch.empty(0, 4, 128, dtype=torch.bfloat16),
                torch.empty(0, 4, 128, dtype=torch.bfloat16),
                w,
                1e-6,
            )
        with pytest.raises(ValueError, match="CUDA tensors"):
            fused_ops.fused_gdn_gated_norm(x, g, w, 1e-6)


def test_fused_ops_and_engram_offload_config_validation():
    """Config validates ple_offload_ngram_embeddings prerequisites."""
    cfg = Qwen4ExpModelConfig(
        transformer=Qwen4ExpTransformerConfig(
            **_base_transformer_kwargs(
                qwen4_fused_ops=True,
                ple_embedding_sharding="ep",
                ple_freeze_ngram_embeddings=True,
                ple_offload_ngram_embeddings=True,
            )
        ),
        vocab_size=1024,
        seq_length=128,
    )
    cfg.finalize()
    assert cfg.qwen4_fused_ops is True
    assert cfg.ple_offload_ngram_embeddings is True

    with pytest.raises(ValueError, match="ple_offload_ngram_embeddings"):
        Qwen4ExpModelConfig(
            transformer=Qwen4ExpTransformerConfig(
                **_base_transformer_kwargs(
                    ple_embedding_sharding="tp",
                    ple_freeze_ngram_embeddings=True,
                    ple_offload_ngram_embeddings=True,
                )
            ),
            vocab_size=1024,
            seq_length=128,
        ).finalize()
