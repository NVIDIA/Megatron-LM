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

"""Unit and distributed CP=2 parity tests for Qwen4-Exp CP, recompute, and PLE halo conv."""

from __future__ import annotations

import contextlib
import gc
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from megatron.bridge.models.qwen.qwen4_exp.modeling import cp_utils, gated_residual
from megatron.bridge.models.qwen.qwen4_exp.modeling import model as qwen4_model
from megatron.bridge.models.qwen.qwen4_exp.modeling import per_layer_embedding, qsa, vl_model
from megatron.bridge.models.qwen.qwen4_exp.modeling.layer_specs import get_qwen4_exp_block_spec
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_kernels import HAVE_TRITON
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import (
    Qwen4ExpModelConfig,
    Qwen4ExpTransformerConfig,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection

pytestmark = pytest.mark.unit


class _DummyPG:
    """Minimal process-group double for CPU unit tests."""

    def __init__(self, size: int, rank: int = 0) -> None:
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank


@contextlib.contextmanager
def _patch_dummy_pg():
    """Let get_pg_size/get_pg_rank honor _DummyPG without initializing torch.distributed."""

    def _size(group):
        if group is None:
            return 1
        if isinstance(group, _DummyPG):
            return group.size()
        return dist.get_world_size(group) if dist.is_initialized() else 1

    def _rank(group):
        if group is None:
            return 0
        if isinstance(group, _DummyPG):
            return group.rank()
        return dist.get_rank(group) if dist.is_initialized() else 0

    with (
        patch.object(cp_utils, "get_pg_size", side_effect=_size),
        patch.object(cp_utils, "get_pg_rank", side_effect=_rank),
        patch.object(qsa, "get_pg_size", side_effect=_size),
        patch.object(vl_model, "get_pg_size", side_effect=_size),
        patch.object(vl_model, "get_pg_rank", side_effect=_rank),
        patch.object(per_layer_embedding, "get_pg_size", side_effect=_size),
    ):
        yield


def _base_transformer_kwargs(**overrides):
    kwargs = dict(
        num_layers=2,
        hidden_size=256,
        num_attention_heads=4,
        kv_channels=64,
        linear_attention_freq=2,
        mhc_num_residual_streams=2,
        mhc_gated_residual_rank=16,
        qsa_indexer_n_heads=2,
        qsa_indexer_head_dim=64,
        qsa_indexer_budget=16,
        qsa_indexer_compress_ratio=4,
    )
    kwargs.update(overrides)
    return kwargs


def test_config_unlocks_cp_and_recompute_but_guards_pp_and_cudagraph():
    """Config and block spec permit CP>1 and recompute while preserving PP=1 & CUDA graph guards."""
    cfg = Qwen4ExpModelConfig(
        transformer=Qwen4ExpTransformerConfig(
            **_base_transformer_kwargs(
                context_parallel_size=2,
                recompute_granularity="full",
                recompute_method="uniform",
                recompute_num_layers=1,
            )
        ),
        vocab_size=1024,
        seq_length=128,
    )
    cfg.finalize()
    spec = get_qwen4_exp_block_spec(cfg.transformer)
    assert len(spec.layer_specs) == 2

    with pytest.raises(NotImplementedError, match="PP=1"):
        Qwen4ExpModelConfig(
            transformer=Qwen4ExpTransformerConfig(
                **_base_transformer_kwargs(pipeline_model_parallel_size=2)
            ),
            vocab_size=1024,
            seq_length=128,
        ).finalize()

    with pytest.raises(NotImplementedError, match="CUDA graphs"):
        Qwen4ExpModelConfig(
            transformer=Qwen4ExpTransformerConfig(
                **_base_transformer_kwargs(cuda_graph_impl="local")
            ),
            vocab_size=1024,
            seq_length=128,
        ).finalize()


@pytest.mark.parametrize(
    "layout_override",
    [{"global_cp_layout": "contiguous"}, {"attention_cp_layout": "contiguous"}],
    ids=("global_cp_layout", "attention_cp_layout"),
)
def test_config_rejects_non_zigzag_cp_layout(layout_override):
    """CP>1 rejects non-zigzag global_cp_layout or attention_cp_layout."""
    with pytest.raises(NotImplementedError, match="zigzag"):
        Qwen4ExpModelConfig(
            transformer=Qwen4ExpTransformerConfig(
                **_base_transformer_kwargs(context_parallel_size=2, **layout_override)
            ),
            vocab_size=1024,
            seq_length=128,
        ).finalize()


def test_cu_seqlens_invalid_bounds_and_monotonicity_rejected():
    """get_cp_zigzag_meta_from_cu validates numel, start==0, end==s_full, and monotonicity."""
    cp_pg = _DummyPG(size=2, rank=0)
    dev = torch.device("cpu")

    with _patch_dummy_pg():
        with pytest.raises(ValueError, match="at least 2"):
            cp_utils.get_cp_zigzag_meta_from_cu(
                8, 1, torch.tensor([0], dtype=torch.int32), cp_pg, dev
            )
        with pytest.raises(ValueError, match="start at 0"):
            cp_utils.get_cp_zigzag_meta_from_cu(
                8, 1, torch.tensor([4, 16], dtype=torch.int32), cp_pg, dev
            )
        with pytest.raises(ValueError, match="full sequence length"):
            cp_utils.get_cp_zigzag_meta_from_cu(
                8, 1, torch.tensor([0, 12], dtype=torch.int32), cp_pg, dev
            )
        with pytest.raises(ValueError, match="non-decreasing"):
            cp_utils.get_cp_zigzag_meta_from_cu(
                8, 1, torch.tensor([0, 12, 8, 16], dtype=torch.int32), cp_pg, dev
            )
        with pytest.raises(ValueError, match="divisible by 2 \\* cp_size"):
            cp_utils.get_cp_zigzag_meta_from_cu(
                8, 1, torch.tensor([0, 6, 16], dtype=torch.int32), cp_pg, dev
            )

        # Valid zero-length interior document is accepted.
        meta = cp_utils.get_cp_zigzag_meta_from_cu(
            8, 1, torch.tensor([0, 8, 8, 16], dtype=torch.int32), cp_pg, dev
        )
        assert meta.s_full == 16
        assert meta.max_doc_len == 8


def test_cp_meta_cache_no_stale_hit_and_halo_plans_bounded():
    """Reusing a cu_seqlens buffer without bumping _version never returns stale CP metadata."""
    cp_utils.clear_cp_meta_cache()
    cp_pg = _DummyPG(size=2, rank=0)
    dev = torch.device("cpu")

    with _patch_dummy_pg():
        cu_buf = torch.tensor([0, 8, 16], dtype=torch.int32)
        params1 = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_buf,
            cu_seqlens_kv=cu_buf,
            max_seqlen_q=8,
            max_seqlen_kv=8,
        )
        meta1 = cp_utils.get_cp_zigzag_meta(8, 1, params1, cp_pg, dev)
        assert meta1.max_doc_len == 8

        # In-place mutation without bumping _version.
        cu_buf.data.copy_(torch.tensor([0, 4, 16], dtype=torch.int32))
        meta2 = cp_utils.get_cp_zigzag_meta(8, 1, params1, cp_pg, dev)
        assert meta2.max_doc_len == 12

        # _get_ple_halo_plan validates s_sp * tp_eff == meta.s_local and bounds halo_plans.
        with pytest.raises(ValueError, match="s_sp"):
            cp_utils._get_ple_halo_plan(
                meta2, 4, 2, s_sp=3, tp_eff=2, tp_rank_eff=0, logical_to_group=(0, 1, 2, 3)
            )

        for d in range(1, cp_utils._MAX_HALO_PLANS + 5):
            cp_utils._get_ple_halo_plan(
                meta2, 2, d, s_sp=8, tp_eff=1, tp_rank_eff=0, logical_to_group=(0, 1)
            )
        assert len(meta2.halo_plans) <= cp_utils._MAX_HALO_PLANS


def test_mrope_cache_shape_validation_and_gc_release():
    """CP QSA indexer validates rotary_pos_emb length and frees mrope_cache when rotary is GC'd."""
    cp_pg = _DummyPG(size=2, rank=0)
    single_pg = _DummyPG(size=1, rank=0)
    cfg = Qwen4ExpTransformerConfig(
        **_base_transformer_kwargs(
            hidden_size=32,
            num_attention_heads=4,
            kv_channels=16,
            qsa_indexer_n_heads=2,
            qsa_indexer_head_dim=16,
            qsa_indexer_budget=8,
            qsa_indexer_compress_ratio=4,
            qsa_force_sparse=True,
            qsa_sparse_backend="dense_masked",
            qwen4_mrope=True,
            mrope_section=[2, 3, 3],
            params_dtype=torch.float32,
            sequence_parallel=False,
        )
    )
    idx = qsa.QSAIndexer.__new__(qsa.QSAIndexer)
    torch.nn.Module.__init__(idx)
    idx.config = cfg
    idx.layer_number = 1
    idx.n_heads = 2
    idx.kv_heads = 1
    idx.head_dim = 16
    idx.token_budget = 8
    idx.compress_ratio = 4
    idx.block_topk = 2
    idx.rotary_interleaved = False
    idx.pg_collection = ProcessGroupCollection(tp=single_pg, cp=cp_pg, dp=single_pg)
    lin = torch.nn.Linear(32, 3 * 16, bias=False)
    idx.index_qk_proj = lambda x: (lin(x), None)
    idx.q_layernorm = torch.nn.RMSNorm(16)
    idx.k_layernorm = torch.nn.RMSNorm(16)
    idx.requires_grad_(False)

    s_local, b = 8, 1
    hs = torch.randn(s_local, b, 32)

    def _fake_gather(x_local, _pg, idx_unzigzag):
        return torch.cat([x_local, x_local], dim=0).index_select(0, idx_unzigzag)

    with _patch_dummy_pg():
        meta = cp_utils.get_cp_zigzag_meta(s_local, b, None, cp_pg, torch.device("cpu"))

        # Invalid intermediate rotary length (s_local < 12 < s_full=16) raises ValueError.
        bad_rotary = torch.randn(12, b, 1, 16)
        with (
            patch.object(qsa, "gather_unzigzag_nograd", side_effect=_fake_gather),
            patch.object(qsa, "apply_rotary_pos_emb_absolute", side_effect=lambda t, *a, **kw: t),
        ):
            with pytest.raises(ValueError, match="rotary_pos_emb length"):
                idx(hs, bad_rotary, None)

        # Valid s_local rotary caches freqs_for_keys and releases it on GC of rotary_pos_emb.
        good_rotary = torch.randn(s_local, b, 1, 16)
        with (
            patch.object(qsa, "gather_unzigzag_nograd", side_effect=_fake_gather),
            patch.object(qsa, "apply_rotary_pos_emb_absolute", side_effect=lambda t, *a, **kw: t),
        ):
            sel = idx(hs, good_rotary, None)
        assert sel.cp_meta is meta
        assert meta.mrope_cache is not None
        del good_rotary
        gc.collect()
        assert meta.mrope_cache is None


def test_model_packed_thd_padding_mask_validation():
    """Qwen4ExpHybridModel validates packed THD padding_mask and rejects non-THD padding_mask."""
    model = qwen4_model.Qwen4ExpHybridModel.__new__(qwen4_model.Qwen4ExpHybridModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        ple_layer_ids=[], sequence_parallel=False, mhc_num_residual_streams=2
    )
    model.pg_collection = ProcessGroupCollection(tp=_DummyPG(1), cp=_DummyPG(1))
    model.embedding = lambda input_ids, position_ids: torch.zeros(
        input_ids.shape[1], input_ids.shape[0], 8
    )
    model.rotary_pos_emb = None

    input_ids = torch.zeros(1, 8, dtype=torch.long)
    pos_ids = torch.arange(8).unsqueeze(0)
    cu = torch.tensor([0, 8], dtype=torch.int32)
    thd_params = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=8, max_seqlen_kv=8
    )

    # Non-THD padding_mask rejected.
    with pytest.raises(NotImplementedError, match="packed THD"):
        model(input_ids, pos_ids, None, padding_mask=torch.ones(1, 8, dtype=torch.bool))

    # Non-2D padding_mask rejected.
    with pytest.raises(ValueError, match="2D"):
        model(
            input_ids,
            pos_ids,
            None,
            packed_seq_params=thd_params,
            padding_mask=torch.ones(8, dtype=torch.bool),
        )

    # Wrong shape padding_mask rejected.
    with pytest.raises(ValueError, match="mismatches"):
        model(
            input_ids,
            pos_ids,
            None,
            packed_seq_params=thd_params,
            padding_mask=torch.ones(1, 12, dtype=torch.bool),
        )

    # Valid packed THD padding_mask is forwarded to HybridModel.forward.
    captured = {}

    def _fake_super_forward(self, **kwargs):
        captured.update(kwargs)
        return torch.zeros(1, 8)

    valid_pm = torch.ones(1, 8, dtype=torch.bool)
    with patch.object(qwen4_model.HybridModel, "forward", new=_fake_super_forward):
        model(input_ids, pos_ids, None, packed_seq_params=thd_params, padding_mask=valid_pm)
    assert captured["padding_mask"] is valid_pm


def test_vl_model_cp_slicing_guards_dynamic_cp_and_zero_local_vision_tokens():
    """Qwen4ExpVLModel respects resolve_cp_group, guards already-sliced tensors, and handles 0 local vision tokens."""
    vlm = vl_model.Qwen4ExpVLModel.__new__(vl_model.Qwen4ExpVLModel)
    torch.nn.Module.__init__(vlm)
    static_cp = _DummyPG(size=2, rank=1)
    single_pg = _DummyPG(size=1, rank=0)
    vlm.pg_collection = ProcessGroupCollection(tp=single_pg, cp=static_cp)
    vlm.model_config = SimpleNamespace(
        vision_config={"spatial_merge_size": 2},
        image_token_id=99,
        video_token_id=98,
        vision_start_token_id=97,
        sequence_parallel=False,
    )

    captured = {}

    class _StubLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rotary_pos_emb = SimpleNamespace(is_thd_format=False)

        def embedding(self, input_ids, position_ids=None):
            return torch.zeros(input_ids.shape[1], input_ids.shape[0], 4)

        def forward(self, input_ids, position_ids, attention_mask, **kwargs):
            captured["input_ids"] = input_ids
            captured["position_ids"] = position_ids
            captured["labels"] = kwargs["labels"]
            captured["padding_mask"] = kwargs["padding_mask"]
            captured["decoder_input"] = kwargs["decoder_input"]
            return torch.ones(input_ids.shape[0], input_ids.shape[1])

    vlm.language_model = _StubLM()
    vlm.vision_model = lambda hidden_states, grid_thw: (torch.ones(2, 4, dtype=torch.float32), None)

    with _patch_dummy_pg():
        # 1) Dynamic CP override (local_cp_size=1) uses CP=1 path and returns Tensor (not tuple).
        full_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
        full_pos = torch.zeros(3, 1, 8, dtype=torch.long)
        full_loss_mask = torch.ones(1, 8, dtype=torch.float32)
        dyn_cp1_params = PackedSeqParams(qkv_format="sbhd", local_cp_size=1, cp_group=single_pg)
        out_dyn = vlm(
            full_ids, full_pos, None, loss_mask=full_loss_mask, packed_seq_params=dyn_cp1_params
        )
        assert isinstance(out_dyn, torch.Tensor)
        assert captured["input_ids"].shape == (1, 8)

        # 2) CP=2 rank 1 with vision tokens ONLY on rank 0 (0 local vision tokens on rank 1),
        #    full loss_mask -> sliced and returned as (output, loss_mask).
        # Zigzag CP=2 for seq=8: rank 0 gets [0,1,6,7], rank 1 gets [2,3,4,5].
        vis_ids = torch.tensor([[99, 99, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
        vis_mask = vis_ids == 99
        with patch.object(
            vl_model,
            "reorganize_inputs",
            return_value=(torch.randn(8, 4), torch.tensor([[1, 2, 4]]), vis_mask),
        ):
            res = vlm(
                vis_ids,
                full_pos,
                None,
                labels=full_ids,
                loss_mask=full_loss_mask,
                padding_mask=torch.ones(1, 8, dtype=torch.bool),
            )
        assert isinstance(res, tuple) and len(res) == 2
        out_cp, lm_cp = res
        assert out_cp.shape == (1, 4)
        assert lm_cp.shape == (1, 4)
        assert captured["position_ids"].shape == (3, 1, 4)
        assert captured["labels"].shape == (1, 4)
        assert captured["padding_mask"].shape == (1, 4)

        # 3) Already-CP-sliced position_ids, labels, loss_mask, padding_mask must NOT be
        #    double-sliced, and return value must be output Tensor alone when loss_mask was not
        #    sliced.
        pre_pos = torch.zeros(3, 1, 4, dtype=torch.long)
        pre_labels = torch.zeros(1, 4, dtype=torch.long)
        pre_loss_mask = torch.ones(1, 4, dtype=torch.float32)
        pre_pad = torch.ones(1, 4, dtype=torch.bool)
        res_pre = vlm(
            full_ids,
            pre_pos,
            None,
            labels=pre_labels,
            loss_mask=pre_loss_mask,
            padding_mask=pre_pad,
        )
        assert isinstance(res_pre, torch.Tensor)
        assert captured["position_ids"] is pre_pos
        assert captured["labels"] is pre_labels
        assert captured["padding_mask"] is pre_pad


def test_ple_dynamic_cp_group_resolution():
    """PerLayerEmbedding.prepare resolves dynamic CP group from packed_seq_params."""
    static_cp = _DummyPG(size=2, rank=0)
    single_pg = _DummyPG(size=1, rank=0)
    ple = per_layer_embedding.PerLayerEmbedding.__new__(per_layer_embedding.PerLayerEmbedding)
    torch.nn.Module.__init__(ple)
    ple.config = SimpleNamespace(sequence_parallel=False)
    ple.tp_group = single_pg
    ple.cp_group = static_cp
    ple._tp_cp_group = None
    ple._active_cp_group = static_cp
    ple._active_tp_cp_group = None
    ple._cp_packed_seq_params = None
    ple.ple_embedding = SimpleNamespace(compute_ngram_ids=lambda tok, cu: tok.clone())
    tokens = torch.randint(1, 64, (1, 8), dtype=torch.long)

    with _patch_dummy_pg():
        # Static CP=2 -> deferred CP preparation
        ple.prepare(tokens, None, packed_seq_params=None)
        assert ple._active_cp_group is static_cp
        assert ple._cp_token_ids is tokens
        assert ple._ngram_ids is None

        # Dynamic CP=1 override -> immediate CP=1 preparation (no CP collectives!)
        dyn_cp1 = PackedSeqParams(qkv_format="sbhd", local_cp_size=1, cp_group=single_pg)
        ple.prepare(tokens, None, packed_seq_params=dyn_cp1)
        assert ple._active_cp_group is single_pg
        assert ple._cp_token_ids is None
        assert ple._ngram_ids is not None


def test_full_recompute_backward_parity_with_gated_residual_hyper_connection():
    """Full activation recompute matches non-recompute forward and gradients with GatedResidual."""
    torch.manual_seed(42)
    cfg = Qwen4ExpTransformerConfig(
        **_base_transformer_kwargs(
            hidden_size=32,
            num_attention_heads=4,
            kv_channels=8,
            mhc_num_residual_streams=2,
            mhc_gated_residual_rank=8,
            params_dtype=torch.float32,
            sequence_parallel=False,
            perform_initialization=False,
        )
    )
    hc_ref = gated_residual.GatedResidualHyperConnection(cfg, layer_number=1, use_combine=True)
    proj_ref = torch.nn.Linear(32, 32, bias=False)
    with torch.no_grad():
        torch.nn.init.normal_(hc_ref.hc_norm.weight, std=0.1)
        torch.nn.init.normal_(hc_ref.input_mix_weight_down.weight, std=0.1)
        torch.nn.init.normal_(hc_ref.input_mix_weight_up.weight, std=0.1)
        torch.nn.init.normal_(hc_ref.block_inject_weight.weight, std=0.1)
        torch.nn.init.normal_(proj_ref.weight, std=0.1)

    hc_rec = gated_residual.GatedResidualHyperConnection(cfg, layer_number=1, use_combine=True)
    proj_rec = torch.nn.Linear(32, 32, bias=False)
    hc_rec.load_state_dict(hc_ref.state_dict())
    proj_rec.load_state_dict(proj_ref.state_dict())

    def _run_block(hc, proj, x):
        block_in, h_res, h_post = hc(x)
        sub_out = proj(block_in)
        return hc.fused_h_res_h_post_bda(
            h_res, x, h_post, (sub_out, None), dropout_prob=0.0, training=True, fused=False
        )

    x_base = torch.randn(16, 2, 64)
    grad_out = torch.randn_like(x_base)

    x1 = x_base.clone().requires_grad_()
    y1 = _run_block(hc_ref, proj_ref, x1)
    y1.backward(grad_out)

    x2 = x_base.clone().requires_grad_()
    y2 = torch.utils.checkpoint.checkpoint(
        lambda t: _run_block(hc_rec, proj_rec, t), x2, use_reentrant=False
    )
    y2.backward(grad_out)

    torch.testing.assert_close(y2, y1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x2.grad, x1.grad, atol=1e-6, rtol=1e-6)
    for (n1, p1), (n2, p2) in zip(hc_ref.named_parameters(), hc_rec.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p2.grad, p1.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(proj_rec.weight.grad, proj_ref.weight.grad, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available() or not HAVE_TRITON, reason="needs CUDA + Triton")
def test_fused_ple_halo_conv_parity():
    """FusedPLEHaloConv matches reference causal dilated depthwise conv in forward and backward."""
    torch.manual_seed(0)
    s_out, batch, channels, kernel_size, dilation = 64, 2, 256, 4, 3
    x_ref = torch.randn(s_out, batch, channels, device="cuda", dtype=torch.bfloat16)
    w_ref = torch.randn(channels, kernel_size, device="cuda", dtype=torch.bfloat16)
    grad_out = torch.randn_like(x_ref)

    positions = torch.arange(s_out, device="cuda", dtype=torch.long).unsqueeze(1).expand(-1, batch)
    x1 = x_ref.clone().requires_grad_()
    w1 = w_ref.clone().requires_grad_()
    out_ref = torch.zeros_like(x1, dtype=torch.float32)
    for tap in range(kernel_size):
        offset = (kernel_size - 1 - tap) * dilation
        if offset == 0:
            src = x1
        else:
            src = torch.cat([torch.zeros_like(x1[:offset]), x1[:-offset]], dim=0)
        valid = (positions >= offset).unsqueeze(-1)
        out_ref = out_ref + torch.where(valid, src.float(), 0.0) * w1[:, tap].float()
    out_ref = out_ref.to(x1.dtype)
    out_ref.backward(grad_out)

    fwd_idx = torch.full((s_out, kernel_size), -1, dtype=torch.int32, device="cuda")
    bwd_idx = torch.full((s_out, kernel_size), -1, dtype=torch.int32, device="cuda")
    t_ar = torch.arange(s_out, dtype=torch.int32, device="cuda")
    for tap in range(kernel_size):
        offset = (kernel_size - 1 - tap) * dilation
        if offset == 0:
            fwd_idx[:, tap] = t_ar
            bwd_idx[:, tap] = t_ar
        else:
            valid = t_ar >= offset
            src_i = torch.where(valid, t_ar - offset, -1)
            fwd_idx[:, tap] = src_i
            bwd_idx[(t_ar[valid] - offset).long(), tap] = t_ar[valid]

    x2 = x_ref.clone().requires_grad_()
    w2 = w_ref.clone().requires_grad_()
    out_tri = cp_utils.FusedPLEHaloConv.apply(x2, w2, fwd_idx, bwd_idx, kernel_size)
    out_tri.backward(grad_out)

    torch.testing.assert_close(out_tri, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x2.grad, x1.grad, atol=4e-2, rtol=2e-2)
    torch.testing.assert_close(w2.grad, w1.grad, atol=5e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("recompute_granularity", [None, "full"])
def test_qsa_core_attention_releases_selection_under_full_recompute(recompute_granularity):
    """Under full recompute, QSACoreAttention frees _selection immediately after forward."""
    core = qsa.QSACoreAttention.__new__(qsa.QSACoreAttention)
    torch.nn.Module.__init__(core)
    core.config = type(
        "Config", (), {"qsa_force_sparse": False, "recompute_granularity": recompute_granularity}
    )()
    core._cp_group = None
    core.sparse_backend = "dense_masked"
    core.dense_core_attention = lambda q, k, v, mask, **kw: q.reshape(q.shape[0], q.shape[1], -1)
    core.set_selection(qsa._DENSE_QSA_SELECTION)

    q = torch.randn(4, 1, 2, 16, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(4, 1, 2, 16, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(4, 1, 2, 16, device="cuda", dtype=torch.bfloat16)
    core(q, k, v, None)
    if recompute_granularity == "full":
        assert core._selection is None
    else:
        assert core._selection is qsa._DENSE_QSA_SELECTION


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_TRITON or not dist.is_initialized(),
    reason="needs distributed CUDA + Triton (run with torchrun --nproc_per_node=2)",
)
@pytest.mark.parametrize("packed", [False, True], ids=("batched", "packed"))
def test_distributed_cp2_qsa_and_ple_parity(packed):
    """CP=2 zigzag QSA (Triton GQAK) and PLE match CP=1 in forward and backward."""
    world_size = dist.get_world_size()
    if world_size != 2:
        pytest.skip("test requires world_size == 2")
    rank = dist.get_rank()
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)

    cp_group = dist.group.WORLD
    single_group = dist.new_group(ranks=[rank])
    torch.manual_seed(2026)

    compress_ratio = 4
    block_topk = 8
    heads, kv_heads, head_dim = 8, 2, 64
    idx_heads, idx_dim = 4, 64
    hidden_size = 128

    if packed:
        doc_lens = (48, 80)
        b, s_full = 1, sum(doc_lens)
        cu = torch.tensor([0, 48, 128], dtype=torch.int32, device=device)
        params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            max_seqlen_q=max(doc_lens),
            max_seqlen_kv=max(doc_lens),
        )
    else:
        b, s_full = 2, 128
        params = None
    s_local = s_full // world_size
    meta = cp_utils.get_cp_zigzag_meta(s_local, b, params, cp_group, device)

    # 1. QSA CP=2 vs CP=1 parity (Triton GQAK + compact indexer)
    cfg = Qwen4ExpTransformerConfig(
        **_base_transformer_kwargs(
            hidden_size=hidden_size,
            num_attention_heads=heads,
            num_query_groups=kv_heads,
            kv_channels=head_dim,
            qsa_indexer_n_heads=idx_heads,
            qsa_indexer_head_dim=idx_dim,
            qsa_indexer_budget=block_topk * compress_ratio,
            qsa_indexer_compress_ratio=compress_ratio,
            qsa_force_sparse=True,
            qsa_sparse_backend="triton",
            params_dtype=torch.bfloat16,
            bf16=True,
            sequence_parallel=False,
        )
    )
    rotary_pos_emb = torch.randn(s_full, 1, 1, head_dim, device=device, dtype=torch.float32) * 0.1
    hidden_full = torch.randn(s_full, b, hidden_size, device=device, dtype=torch.bfloat16)

    def _build_indexer(pg_cp):
        pgc = ProcessGroupCollection(tp=single_group, cp=pg_cp, dp=single_group)
        idx = qsa.QSAIndexer.__new__(qsa.QSAIndexer)
        torch.nn.Module.__init__(idx)
        idx.config = cfg
        idx.layer_number = 1
        idx.n_heads = idx_heads
        idx.kv_heads = 1
        idx.head_dim = idx_dim
        idx.token_budget = block_topk * compress_ratio
        idx.compress_ratio = compress_ratio
        idx.block_topk = block_topk
        idx.rotary_interleaved = False
        idx.pg_collection = pgc
        lin = torch.nn.Linear(
            hidden_size, (idx_heads + 1) * idx_dim, bias=False, device=device, dtype=torch.bfloat16
        )
        idx.index_qk_proj = lambda x, _l=lin: (_l(x), None)
        idx.q_layernorm = torch.nn.RMSNorm(idx_dim, device=device, dtype=torch.bfloat16)
        idx.k_layernorm = torch.nn.RMSNorm(idx_dim, device=device, dtype=torch.bfloat16)
        idx.requires_grad_(False)
        return idx

    torch.manual_seed(99)
    idx_cp1 = _build_indexer(single_group)
    torch.manual_seed(99)
    idx_cp2 = _build_indexer(cp_group)

    sel_cp1 = idx_cp1(hidden_full, rotary_pos_emb, params)
    hidden_local = hidden_full.index_select(0, meta.local_to_global)
    sel_cp2 = idx_cp2(hidden_local, rotary_pos_emb, params)

    q_full_shape = (s_full, heads, head_dim) if packed else (s_full, b, heads, head_dim)
    kv_full_shape = (s_full, kv_heads, head_dim) if packed else (s_full, b, kv_heads, head_dim)
    q_full = (torch.randn(q_full_shape, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_()
    k_full = (
        torch.randn(kv_full_shape, device=device, dtype=torch.bfloat16) * 0.5
    ).requires_grad_()
    v_full = (
        torch.randn(kv_full_shape, device=device, dtype=torch.bfloat16) * 0.5
    ).requires_grad_()
    go_full = torch.randn(
        (s_full, heads * head_dim) if packed else (s_full, b, heads * head_dim),
        device=device,
        dtype=torch.bfloat16,
    )

    def _make_core(pg_cp, sel):
        core = qsa.QSACoreAttention.__new__(qsa.QSACoreAttention)
        torch.nn.Module.__init__(core)
        core.config = cfg
        core._cp_group = pg_cp
        core.softmax_scale = 1.0 / math.sqrt(head_dim)
        core.sparse_backend = "triton"
        core.triton_bwd_mode = "csr"
        core.set_selection(sel)
        return core

    core1 = _make_core(single_group, sel_cp1)
    out1 = core1(q_full, k_full, v_full, None, packed_seq_params=params)
    out1.backward(go_full)

    q_loc = q_full.detach().index_select(0, meta.local_to_global).requires_grad_()
    k_loc = k_full.detach().index_select(0, meta.local_to_global).requires_grad_()
    v_loc = v_full.detach().index_select(0, meta.local_to_global).requires_grad_()
    go_loc = go_full.index_select(0, meta.local_to_global)

    core2 = _make_core(cp_group, sel_cp2)
    out2 = core2(q_loc, k_loc, v_loc, None, packed_seq_params=params)
    out2.backward(go_loc)

    torch.testing.assert_close(
        out2, out1.detach().index_select(0, meta.local_to_global), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        q_loc.grad, q_full.grad.index_select(0, meta.local_to_global), atol=3e-2, rtol=3e-2
    )
    torch.testing.assert_close(
        k_loc.grad, k_full.grad.index_select(0, meta.local_to_global), atol=4e-2, rtol=4e-2
    )
    torch.testing.assert_close(
        v_loc.grad, v_full.grad.index_select(0, meta.local_to_global), atol=4e-2, rtol=4e-2
    )

    # 2. PLE CP=2 vs CP=1 parity (deferred gather + halo conv)
    n_streams = 2
    ple_cfg = Qwen4ExpTransformerConfig(
        **_base_transformer_kwargs(
            hidden_size=hidden_size,
            mhc_num_residual_streams=n_streams,
            ple_layer_ids=[1],
            ple_embed_dim=64,
            ple_conv_kernel_size=4,
            ple_ngram_size=3,
            ple_heads_per_ngram=2,
            ple_ngram_vocab_size_base=256,
            ple_ngram_vocab_divisible_by=8,
            ple_eos_token_id=0,
            ple_unigram_vocab_size=512,
            ple_freeze_ngram_embeddings=True,
            ple_embedding_sharding="tp",
            params_dtype=torch.bfloat16,
            bf16=True,
            sequence_parallel=False,
            perform_initialization=False,
        )
    )
    torch.manual_seed(77)
    ple1 = per_layer_embedding.PerLayerEmbedding(
        ple_cfg, 1, pg_collection=ProcessGroupCollection(tp=single_group, cp=single_group)
    ).to(device)
    with torch.no_grad():
        torch.nn.init.normal_(ple1.ple_embedding.ngram_embedding.weight, std=0.1)
        torch.nn.init.normal_(ple1.key_proj.weight, std=0.1)
        torch.nn.init.normal_(ple1.value_proj.weight, std=0.1)
        torch.nn.init.normal_(ple1.conv1d.weight, std=0.1)
    ple2 = per_layer_embedding.PerLayerEmbedding(
        ple_cfg, 1, pg_collection=ProcessGroupCollection(tp=single_group, cp=cp_group)
    ).to(device)
    ple2.load_state_dict(ple1.state_dict())

    tok_full = torch.randint(1, 500, (b, s_full), device=device, dtype=torch.long)
    cu_arg = params.cu_seqlens_q if packed else None
    hs_full = torch.randn(s_full, b, n_streams * hidden_size, device=device, dtype=torch.bfloat16)
    go_ple = torch.randn_like(hs_full)

    ple1.prepare(tok_full, cu_arg)
    hs1 = hs_full.clone().requires_grad_()
    y1 = ple1(hs1)
    y1.backward(go_ple)

    tok_loc = tok_full.index_select(1, meta.local_to_global)
    ple2.prepare(tok_loc, cu_arg)
    hs2 = hs_full.index_select(0, meta.local_to_global).clone().requires_grad_()
    y2 = ple2(hs2)
    y2.backward(go_ple.index_select(0, meta.local_to_global))
    dist.all_reduce(ple2.conv1d.weight.grad, group=cp_group)

    torch.testing.assert_close(
        y2, y1.detach().index_select(0, meta.local_to_global), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        hs2.grad, hs1.grad.index_select(0, meta.local_to_global), atol=3e-2, rtol=3e-2
    )
    torch.testing.assert_close(
        ple2.conv1d.weight.grad, ple1.conv1d.weight.grad, atol=5e-2, rtol=3e-2
    )
