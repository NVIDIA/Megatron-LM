# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CSA2 ownership, loss-gradient and packed-layout contracts on small reference inputs."""

import copy
import dataclasses
import inspect
import os
import unittest
from datetime import timedelta
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant import csa2
from megatron.core.transformer.experimental_attention_variant.csa import (
    CompressedSparseAttentionSubmodules,
    CompressorSubmodules,
)
from megatron.core.transformer.experimental_attention_variant.csa2 import (
    CompressedSparseAttention2,
    CSA2Compressor,
    CSA2Indexer,
    CSA2IndexerSubmodules,
    CSA2State,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    csa2_indexer,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    csa2_shared_state as shared_state,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    fused_sparse_attention,
    packed_layout,
    packed_sparse_attention,
    thd_utils,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper,
)
from megatron.core.transformer.transformer_config import MLATransformerConfig
from tests.unit_tests.determinism.kernels.harness import bytes_equal, seeded
from tests.unit_tests.test_utilities import Utils


@pytest.fixture(autouse=True)
def loss_scale(monkeypatch):
    """Keep the auxiliary-loss scale local to each reference test."""
    monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0))


class Group:
    def size(self):
        return 1

    def rank(self):
        return 0


class Linear(nn.Module):
    def __init__(self, input_size, output_size, *, config, init_method, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(output_size, input_size, dtype=config.params_dtype))
        init_method(self.weight)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight), None

    def backward_dw(self):
        pass


class Norm(nn.Module):
    def __init__(self, *, config, hidden_size, eps, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


class CpuRoPE(nn.Module):
    def forward(self, n, packed_seq=False):
        frequencies = torch.outer(
            torch.arange(n).float(), 1 / (10000 ** (torch.arange(0, 4, 2).float() / 4))
        )
        return torch.cat((frequencies, frequencies), -1)[:, None, None, :]


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("objective", ["attention", "indexer", "joint"])
def test_joint_output_rope_preserves_storage_padding_and_gradients(monkeypatch, rotate, objective):
    """Exercise the real joint autograd boundary with an analytic backend oracle."""
    from types import SimpleNamespace

    from megatron.core.transformer.experimental_attention_variant.csa_utils import csa2_indexer

    torch.manual_seed(610)
    padding = torch.tensor([False, False, False, False, True])
    signs = torch.tensor([1.0, 1.0, -1.0, -1.0])
    rope = (
        SimpleNamespace(apply_=lambda x: x.mul_(signs), undo=lambda x, out: out.copy_(x * signs))
        if rotate
        else None
    )
    seen = {}

    def attention(q, kv, _indices, _scale, *, attn_sink, **_kwargs):
        out = (q + kv.mean(0) + attn_sink[None, :, None]).tanh()
        seen['raw'] = out.clone().masked_fill(padding[:, None, None], 0)
        # Real sparse kernels may leave fully padded rows undefined.
        out[padding] = torch.nan
        seen['owned'] = out
        return out, torch.zeros_like(q[..., 0]), None

    def backward(q, kv, out, grad, _lse, sink, *_args, **_kwargs):
        torch.testing.assert_close(out, seen['raw'])
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad[padding]) == 0
        dpre = grad * (1 - out.square())
        return dpre, dpre.sum((0, 1)).expand_as(kv) / kv.shape[0], dpre.sum((0, 2))

    def indexer_loss(iq, ik, weights, *_args, **_kwargs):
        loss = (iq.sum() + 2 * ik.sum() + 3 * weights.sum()) / 4
        return loss, (
            torch.ones_like(iq) / 4,
            torch.ones_like(ik) / 2,
            torch.ones_like(weights) * 0.75,
        )

    monkeypatch.setattr(csa2_indexer.fused_sparse_attention, '_csa_fwd_flash_mla', attention)
    monkeypatch.setattr(
        csa2_indexer.fused_sparse_attention, '_csa_sparse_attention_backward', backward
    )
    monkeypatch.setattr(csa2_indexer, '_precompute_indexer_loss', indexer_loss)
    shapes = ((5, 2, 4), (3, 4), (2, 1, 4), (2,), (5, 1, 2), (2, 2), (5, 1))
    leaves = [torch.randn(shape, requires_grad=True) for shape in shapes]
    q, local, global_kv, sink, iq, ik, weights = leaves
    prepared = csa2_indexer.CSA2IndexerInputs(
        iq,
        ik,
        weights,
        1,
        torch.zeros(5, dtype=torch.int32),
        torch.full((5,), 2),
        ~padding,
        2,
        2,
        (5,),
        thd_layout=SimpleNamespace(cp_size=1),
    )
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        output, loss = csa2_indexer.fused_csa2_indexer_sparse_attn(
            prepared,
            q,
            local,
            global_kv,
            sink,
            torch.zeros(5, 1, dtype=torch.int32),
            torch.zeros(5, 1, dtype=torch.int32),
            1.0,
            0.25,
            True,
            attention_indices=torch.zeros(5, 2, dtype=torch.int32),
            attention_topk_length=torch.tensor([2, 2, 2, 2, 0]),
            q_padding_mask=padding,
            out_rope=rope,
        )
    assert output.data_ptr() == seen['owned'].data_ptr()
    assert any(t.data_ptr() == output.data_ptr() for t in saved)
    assert torch.count_nonzero(output[padding]) == 0
    snapshot = output.detach().clone()
    upstream = torch.randn_like(output).masked_fill(padding[:, None], torch.nan)
    upstream_snapshot = upstream.clone()

    reference = [t.detach().clone().requires_grad_() for t in leaves]
    rq, rl, rg, rs, riq, rik, rw = reference
    expected = (rq + torch.cat((rl, rg.squeeze(1))).mean(0) + rs[None, :, None]).tanh()
    expected = expected.masked_fill(padding[:, None, None], 0)
    if rotate:
        expected = expected * signs
    expected_loss = (riq.sum() + 2 * rik.sum() + 3 * rw.sum()) / 4
    torch.testing.assert_close(output, expected.flatten(1))
    actual_targets, expected_targets, probes = [], [], []
    if objective != 'indexer':
        actual_targets.append(output)
        expected_targets.append(expected.flatten(1))
        probes.append(upstream)
    if objective != 'attention':
        actual_targets.append(loss)
        expected_targets.append(expected_loss)
        probes.append(torch.tensor(2.0))
    actual = torch.autograd.grad(actual_targets, leaves, probes, allow_unused=True)
    expected = torch.autograd.grad(expected_targets, reference, probes, allow_unused=True)
    for observed, wanted in zip(actual, expected):
        if wanted is None:
            assert observed is None
        else:
            torch.testing.assert_close(observed, wanted)
    torch.testing.assert_close(output, snapshot)
    torch.testing.assert_close(upstream, upstream_snapshot, equal_nan=True)


@pytest.mark.parametrize('cp_size', [1, 2])
def test_packed_output_rope_uses_query_positions_without_post_attention_copy(monkeypatch, cp_size):
    """The optimized CSA2 return aliases its sanitized, rotated attention output."""
    from megatron.core.ops.attention.csa.output_rope import OutputRopeParams
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.experimental_attention_variant import csa2

    class CPGroup(Group):
        def size(self):
            return cp_size

        def rank(self):
            return cp_size - 1

    _, layers = _setup()
    layer = layers[0]
    layer.use_fused_kernels = True
    layer.eval()
    group = CPGroup()
    monkeypatch.setattr(csa2, 'get_pg_size', lambda group: group.size())
    layer.pg_collection.cp = group
    rows = 16 // cp_size
    logical = torch.tensor([0, 5, 12], dtype=torch.int32)
    physical = torch.tensor([0, 8, 16], dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format='thd',
        cu_seqlens_q=logical,
        cu_seqlens_kv=logical,
        cu_seqlens_q_padded=physical,
        cu_seqlens_kv_padded=physical,
        max_seqlen_q=8,
        max_seqlen_kv=8,
        cp_group=group,
    )
    params = OutputRopeParams(torch.ones(8, 4), torch.zeros(8, 4), 4, 4, physical)
    seen = {}

    def attention(query, *args, **kwargs):
        seen['rope'] = kwargs.get('out_rope', args[-1])
        seen['output'] = query.flatten(1)
        return seen['output'], None

    monkeypatch.setattr(
        layer, '_forward_thd_cp' if cp_size > 1 else '_forward_attention', attention
    )
    q = torch.randn(rows, 2, 8, requires_grad=True)
    kv = torch.randn(rows, 1, 8, requires_grad=True)
    boundary = (
        dict(boundary_hidden=torch.empty(3, 1, 16), boundary_kv=torch.empty(3, 1, 8))
        if cp_size > 1
        else {}
    )
    output = layer(
        q,
        kv,
        kv,
        None,
        x=torch.randn(rows, 1, 16),
        qr=torch.randn(rows, 1, 8),
        packed_seq_params=packed,
        csa2_state=CSA2State(),
        out_rope=params,
        **boundary,
    )
    assert output.data_ptr() == seen['output'].data_ptr()
    expected_positions = ([0, 1, 2, 3, 4, 0, 0, 0] if cp_size == 1 else []) + [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        0,
    ]
    assert seen['rope'].position_ids.tolist() == expected_positions
    assert (seen['rope'].cp_rank, seen['rope'].cp_size) == (0, 1)
    valid = torch.tensor(([True] * 5 + [False] * 3 if cp_size == 1 else []) + [True] * 7 + [False])
    assert torch.count_nonzero(output[~valid]) == 0


@pytest.mark.parametrize('rows', [0, 4])
def test_output_rope_native_and_empty_fallback_rotate_once(monkeypatch, rows):
    """Native THD fallback remains differentiable and empty outputs never launch RoPE."""
    from megatron.core.ops.attention.csa import output_rope

    _, layers = _setup()
    layer = layers[0]
    layer.compress_ratio = 0
    layer.use_fused_kernels = rows == 0
    q = torch.randn(rows, 2, 8, requires_grad=True)
    local = torch.randn(rows, 8, requires_grad=True)
    window = torch.arange(rows).view(rows, 1).expand(rows, 4).int()
    params = output_rope.OutputRopeParams(
        torch.ones(max(rows, 1), 4),
        torch.zeros(max(rows, 1), 4),
        4,
        4,
        cu_seqlens_q=torch.tensor([0, rows], dtype=torch.int32),
    )
    calls = []

    def rotate(x, *_args, **_kwargs):
        calls.append(x)
        return x * torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])

    monkeypatch.setattr(output_rope, 'fused_mla_rope_out_of_place', rotate)
    output, loss = layer._forward_attention(
        q, local, window, None, None, CSA2State(), False, params
    )
    assert loss is None and output.shape == (rows, 16)
    assert len(calls) == (1 if rows else 0)
    output.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def _setup():
    cfg = MLATransformerConfig(
        num_layers=3,
        hidden_size=16,
        num_attention_heads=2,
        params_dtype=torch.float32,
        use_cpu_initialization=True,
        multi_latent_attention=True,
        experimental_attention_variant='dsv4_hybrid',
        dsv4_version='v4.1',
        qk_layernorm=True,
        normalization='RMSNorm',
        q_lora_rank=8,
        v_head_dim=8,
        qk_head_dim=4,
        qk_pos_emb_head_dim=4,
        kv_lora_rank=4,
        csa_compress_ratios=[2, 2, 2],
        csa2_kv_source_layers=[0],
        csa2_index_source_layers=[0, 1],
        csa_window_size=4,
        dsa_indexer_n_heads=2,
        dsa_indexer_head_dim=8,
        dsa_indexer_topk=2,
        dsa_indexer_rotate_activation=False,
        dsa_kernel_backend='none',
        add_bias_linear=False,
        attention_dropout=0,
        hidden_dropout=0,
        dsa_indexer_loss_coeff=0.01,
    )
    g = Group()
    groups = ProcessGroupCollection(tp=g, cp=g, pp=g, dp=g, dp_cp=g, ep=g, expt_dp=g)
    rope = CpuRoPE()
    mods = CompressedSparseAttentionSubmodules(
        compressor=partial(
            CSA2Compressor,
            submodules=CompressorSubmodules(linear_wkv=Linear, linear_wgate=Linear, norm=Norm),
        ),
        indexer=partial(
            CSA2Indexer,
            submodules=CSA2IndexerSubmodules(
                linear_wq_b=Linear, linear_wk=Linear, k_norm=Norm, linear_weights_proj=Linear
            ),
        ),
    )
    layers = [
        CompressedSparseAttention2(
            cfg, mods, i + 1, AttnMaskType.causal, 'self', groups, rotary_pos_emb=rope
        )
        for i in range(3)
    ]
    return cfg, layers


def _muon_attention(monkeypatch, layer_number):
    """Construct real V4.1 attention modules with CPU projection implementations."""
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as attention,
    )
    from megatron.core.transformer.experimental_attention_variant.csa2_module_spec import (
        get_csa2_module_spec_for_backend,
    )
    from megatron.core.transformer.spec_utils import build_module

    class Backend:
        def linear(self):
            return Linear

        column_parallel_linear = linear
        row_parallel_linear = linear

        def layer_norm(self, **kwargs):
            return Norm

    cfg, _ = _setup()
    cfg.num_layers = 4
    cfg.csa_compress_ratios = [2, 2, 2, 0]
    cfg.num_attention_heads = 4
    cfg.dsa_indexer_n_heads = 3
    cfg.output_projection_groups = 2
    cfg.output_projection_lora_rank = 4
    monkeypatch.setattr(attention, 'YarnRotaryEmbedding', lambda *a, **kw: CpuRoPE())
    monkeypatch.setattr(attention, 'RotaryEmbedding', lambda *a, **kw: CpuRoPE())
    spec = get_csa2_module_spec_for_backend(Backend())
    spec.submodules.linear_o_group_proj = None
    g = Group()
    groups = ProcessGroupCollection(tp=g, cp=g, pp=g, dp=g, dp_cp=g, ep=g, expt_dp=g)
    return build_module(spec, config=cfg, layer_number=layer_number, pg_collection=groups)


@pytest.mark.parametrize('layer_number', [1, 2, 3, 4], ids=['full', 'reindex', 'reuse', 'swa'])
@pytest.mark.parametrize('per_head', [False, True])
@pytest.mark.parametrize('coefficients,steps', [('quintic', 5), ('deepseekv4', 10)])
def test_v41_muon_head_updates_and_resume(monkeypatch, layer_number, per_head, coefficients, steps):
    """Full Q heads (including RoPE) match separate optimizers and survive master copies."""
    pytest.importorskip('emerging_optimizers')
    from emerging_optimizers.orthogonalized_optimizers import Muon

    from megatron.core.optimizer.emerging_optimizers import (
        TensorParallelMuon,
        _get_qkv_split_shapes,
        get_supported_coefficient_types,
    )
    from megatron.core.tensor_parallel.layers import copy_tensor_model_parallel_attributes

    if coefficients not in get_supported_coefficient_types():
        pytest.skip(f'{coefficients} is unavailable in this emerging-optimizers release')
    torch.manual_seed(6326)
    model = _muon_attention(monkeypatch, layer_number)
    expected = {'linear_q_up_proj.weight': (4, 8), 'linear_kv_proj.weight': (1, 8)}
    if layer_number in (1, 2):
        expected['core_attention.indexer.linear_wq_b.weight'] = (3, 8)
    if layer_number == 1:
        expected['core_attention.indexer.linear_wk.weight'] = (1, 8)
    annotated = {
        name: param
        for name, param in model.named_parameters()
        if getattr(param, 'qkv_layout', None) is not None
    }
    assert annotated.keys() == expected.keys()

    for name, param in annotated.items():
        heads, head_dim = expected[name]
        layout = param.qkv_layout
        assert (layout.num_groups, layout.per_head_split_shapes) == (heads, (head_dim,))
        param.is_qkv = True
        param.qkv_split_shapes, param.qkv_split_shapes_global = _get_qkv_split_shapes(
            layout, split_qkv_per_head=per_head
        )
        # Same attribute-copy helper used by the BF16/FP8 master-weight wrapper.
        master = nn.Parameter(param.detach().clone().float())
        copy_tensor_model_parallel_attributes(master, param)
        kwargs = dict(
            lr=0.01,
            momentum=0.95,
            nesterov=True,
            weight_decay=0.1,
            fp32_matmul_prec='highest',
            scale_mode='spectral',
            extra_scale_factor=0.18,
            coefficient_type=coefficients,
            num_ns_steps=steps,
        )

        def make_optimizer(weight):
            return TensorParallelMuon(
                [weight],
                split_qkv=True,
                split_qkv_per_head=per_head,
                is_qkv_fn=lambda p: p.is_qkv,
                **kwargs,
            )

        optimizer = make_optimizer(master)
        split_size = head_dim if per_head else param.shape[0]
        references = [nn.Parameter(p.clone()) for p in master.detach().split(split_size)]
        reference = Muon(references, **kwargs)
        for step in range(3):
            grad = torch.randn_like(master)
            master.grad = grad.clone()
            for head, head_grad in zip(references, grad.split(split_size)):
                head.grad = head_grad.clone()
            optimizer.step()
            reference.step()
            torch.testing.assert_close(master, torch.cat(references), atol=2e-6, rtol=2e-5)
            if step == 0:
                state = copy.deepcopy(optimizer.state_dict())
                optimizer = make_optimizer(master)
                optimizer.load_state_dict(state)


def _forward(layers, state):
    outputs, inputs = [], []
    for layer in layers:
        x = torch.randn(8, 2, 16, requires_grad=True)
        qr = torch.randn(8, 2, 8, requires_grad=True)
        q = torch.randn(8, 2, 2, 8, requires_grad=True)
        kv = torch.randn(8, 2, 1, 8, requires_grad=True)
        inputs.append((x, qr, q, kv))
        outputs.append(layer(q, kv, kv, None, x=x, qr=qr, csa2_state=state))
    return outputs, inputs


def test_shared_owners_receive_main_and_auxiliary_gradients(monkeypatch):
    monkeypatch.setattr(DSAIndexerLossLoggingHelper, "save_loss_to_tracker", lambda **kwargs: None)
    DSAIndexerLossAutoScaler.set_loss_scale(torch.tensor(1.0))
    _, layers = _setup()
    first, first_inputs = _forward(layers, CSA2State())
    second, _ = _forward(layers, CSA2State())
    assert layers[2].indexer is None and layers[1].compressor is None
    sum(output.square().mean() for output in first + second).backward()
    assert layers[0].compressor.linear_wkv.weight.grad.abs().sum() > 0
    assert layers[0].indexer.linear_wk.weight.grad.abs().sum() > 0
    assert layers[1].indexer.linear_wq_b.weight.grad.abs().sum() > 0
    assert torch.isfinite(first_inputs[0][0].grad).all()


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "batch,dim,padded", [(1, 128, False), (1, 512, True), (2, 128, True), (2, 512, False)]
)
def test_cudnn_r2_pool_matches_fp32_reference_and_graph(monkeypatch, batch, dim, padded):
    """Exercise fused dispatch, padding gradients and warmed CUDA Graph replay."""
    import copy

    from tests.unit_tests.determinism.kernels.harness import deterministic_algorithms

    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("cuDNN compressor requires SM100 or newer")
    pytest.importorskip("cudnn.csa.compressor")
    cfg, _ = _setup()
    cfg.dsa_kernel_backend = "cudnn"
    cfg.params_dtype = torch.bfloat16
    cfg.v_head_dim = dim
    compressor = CSA2Compressor(
        cfg,
        CompressorSubmodules(linear_wkv=Linear, linear_wgate=Linear, norm=Norm),
        2,
        ProcessGroupCollection(tp=Group()),
    )
    assert compressor._fused_r2_pool is not None
    copy.deepcopy(compressor)
    monkeypatch.setattr(
        compressor,
        "_pool_r2_native",
        lambda *args: pytest.fail("the cuDNN pooling test must use the fused path"),
    )
    torch.manual_seed(790)
    kv = torch.randn(66, batch, dim, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(kv)
    valid = torch.arange(33, device="cuda") % 5 != 2 if padded else None
    if valid is not None:
        invalid = ~valid.repeat_interleave(2)[:, None, None]
        kv = kv.masked_fill(invalid, torch.nan)
        gate = gate.masked_fill(invalid, torch.nan)
    kv.requires_grad_()
    gate.requires_grad_()
    clean_kv = kv if valid is None else kv.masked_fill(invalid, 0)
    clean_gate = gate if valid is None else gate.masked_fill(invalid, 0)
    expected = (
        (
            clean_kv.float().reshape(33, 2, batch, dim)
            * clean_gate.float().reshape(33, 2, batch, dim).softmax(1)
        )
        .sum(1)
        .bfloat16()
    )
    if valid is not None:
        expected = expected.masked_fill(~valid[:, None, None], 0)
    probe = torch.randn_like(expected)
    if valid is not None:
        probe = probe.masked_fill(~valid[:, None, None], torch.nan)
    reference_grads = torch.autograd.grad(expected, (kv, gate), probe)

    def run(keys=kv, gates=gate):
        output = compressor._pool_r2(keys, gates, keys.dtype, valid)
        return output, *torch.autograd.grad(output, (keys, gates), probe)

    with deterministic_algorithms(False):
        actual = run()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            static_kv = kv.detach().clone().requires_grad_()
            static_gate = gate.detach().clone().requires_grad_()
            # Autograd leaves must warm up on the stream used for capture.
            run(static_kv, static_gate)
            run(static_kv, static_gate)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run(static_kv, static_gate)
        graph.replay()
        torch.cuda.synchronize()
    for observed, reference in zip(actual, (expected, *reference_grads)):
        assert torch.isfinite(observed).all()
        assert observed.dtype == torch.bfloat16
        cosine = torch.nn.functional.cosine_similarity(
            observed.float().flatten(), reference.float().flatten(), dim=0
        )
        assert cosine >= 0.999999
    for observed, reference in zip(captured, actual):
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)


def test_r2_pool_keeps_native_fallback(monkeypatch):
    """Unsupported inputs and strict determinism must not launch the frontend."""
    from megatron.core.ops.attention.csa.cudnn_pooling import _pool_r2

    def forbidden(*args, **kwargs):
        pytest.fail("native fallback must not launch a cuDNN kernel")

    kv = torch.randn(8, 2, 8)
    assert _pool_r2(kv, kv, kv.dtype, forward_fn=forbidden, backward_fn=forbidden) is None
    _, layers = _setup()
    compressor = layers[0].compressor
    compressor._fused_r2_pool = lambda *args: None
    expected = (kv.reshape(4, 2, 2, 8) * kv.reshape(4, 2, 2, 8).softmax(1)).sum(1)
    torch.testing.assert_close(compressor._pool_r2(kv, kv, kv.dtype), expected)


def test_auxiliary_objective_does_not_train_main_compressor(monkeypatch):
    monkeypatch.setattr(DSAIndexerLossLoggingHelper, "save_loss_to_tracker", lambda **kwargs: None)
    _, layers = _setup()
    state = CSA2State(defer_indexer_loss=True)
    _forward(layers[:1], state)
    state.indexer_loss.backward()
    assert layers[0].compressor.linear_wkv.weight.grad is None
    assert layers[0].indexer.linear_wk.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("ratio", [1, 2, 4, 128])
def test_compression_capacity_preserves_main_alignment(ratio):
    import math

    from megatron.core.transformer.experimental_attention_variant.csa_utils.cp_utils import (
        get_cp_compressor_capacity,
    )

    for rows in (1, 7, 128, 257):
        halo = 8 if ratio == 4 else ratio
        alignment = 32 // math.gcd(32, ratio)
        expected = max(1, (rows + halo) // ratio)
        expected = (expected + alignment - 1) // alignment * alignment
        assert get_cp_compressor_capacity(rows, ratio) == expected


def test_candidate_mask_does_not_change_tied_causal_prefix():
    from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_candidates import (
        candidate_blocks_from_scores,
    )

    short = torch.zeros(1, 3, 6)
    visible = torch.tensor([[1, 3, 6]])
    short.masked_fill_(torch.arange(6)[None, None, :] >= visible[..., None], -torch.inf)
    long = torch.nn.functional.pad(short, (0, 5), value=-torch.inf)
    a = candidate_blocks_from_scores(short, visible, 2, 2)
    b = candidate_blocks_from_scores(long, visible, 2, 2)
    assert torch.equal(a.indices, b.indices)
    assert torch.equal(a.lengths, b.lengths)


def test_window_teacher_includes_sink_and_ignores_invalid_keys():
    from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_teacher_lse import (
        fused_csa_window_lse,
    )

    query = torch.ones(3, 2, 4)
    keys = torch.ones(3, 4)
    sink = torch.tensor([0.0, 32.0])
    indices = torch.tensor([[0, -1], [0, 1], [-1, -1]], dtype=torch.int32)
    result = fused_csa_window_lse(query, keys, sink, indices, 0.5)
    expected = torch.stack(
        (
            torch.logaddexp(sink, torch.full_like(sink, 2.0)),
            torch.logaddexp(sink, torch.full_like(sink, 2.0 + torch.log(torch.tensor(2.0)).item())),
            sink,
        )
    )
    torch.testing.assert_close(result, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_window_teacher_gpu_parity_and_bit_exact_replay():
    from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_teacher_lse import (
        fused_csa_window_lse,
    )
    from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact

    query = torch.randn(32, 64, 512, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn(32, 512, device="cuda", dtype=torch.bfloat16)
    sink = torch.linspace(0, 32, 64, device="cuda")
    rows = torch.arange(32, device="cuda")[:, None]
    ids = rows - torch.arange(8, device="cuda")[None, :]
    ids = ids.clamp_min(-1).int()
    scale = 512**-0.5
    expected = fused_csa_window_lse(query.cpu(), keys.cpu(), sink.cpu(), ids.cpu(), scale)
    actual = fused_csa_window_lse(query, keys, sink, ids, scale)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-5)
    assert_replays_bit_exact(
        lambda q, k, s, indices: fused_csa_window_lse(q, k, s, indices, scale),
        (query, keys, sink, ids),
        backward=False,
        replays=3,
        contention=True,
        what="CSA2 window/sink teacher",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_candidate_score_and_compaction_gpu_parity_and_replay():
    pytest.importorskip("cudnn")
    from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_candidates import (
        _select_blocks,
        candidate_blocks_from_scores,
    )
    from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_indexer import (
        _score_chunk,
    )
    from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact

    q = torch.randn(16, 32, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros(16, 1, device="cuda", dtype=torch.int32)
    starts = torch.zeros(16, device="cuda", dtype=torch.int32)
    visible = torch.arange(16, device="cuda", dtype=torch.int32) * 2

    def score(query, keys, w):
        return _score_chunk(
            query,
            keys,
            w,
            ids,
            starts,
            starts,
            visible,
            width=32,
            stride=32,
            mode=0,
            block_size=1,
            selection=True,
        )

    scores = score(q, k, weights)
    scaled_weights = (weights.float() / 64).bfloat16().float()
    expected = (
        torch.einsum("qhd,kd->qhk", q.float(), k.float()).relu() * scaled_weights[..., None]
    ).sum(1)
    expected.masked_fill_(torch.arange(32, device="cuda")[None, :] >= visible[:, None], -torch.inf)
    torch.testing.assert_close(scores, expected, rtol=2e-4, atol=2e-4)
    blocks = _select_blocks(scores, visible, 2, 8)
    reference = candidate_blocks_from_scores(expected, visible, 2, 8)
    assert torch.equal(blocks.indices, reference.indices)
    assert torch.equal(blocks.lengths, reference.lengths)
    assert_replays_bit_exact(
        score,
        (q, k, weights),
        backward=False,
        replays=3,
        contention=True,
        what="CSA2 BF16 candidate scoring",
    )
    assert_replays_bit_exact(
        lambda s: (
            _select_blocks(s, visible, 2, 8).indices,
            _select_blocks(s, visible, 2, 8).lengths,
        ),
        (scores,),
        backward=False,
        replays=3,
        what="CSA2 candidate compaction",
    )


def test_cp_layout_uses_main_packed_metadata():
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.experimental_attention_variant.csa_utils.thd_utils import (
        build_csa2_thd_layout,
    )

    class CPGroup:
        def size(self):
            return 2

        def rank(self):
            return 1

    logical = torch.tensor([0, 5, 12], dtype=torch.int32)
    padded = torch.tensor([0, 8, 16], dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format='thd',
        cu_seqlens_q=logical,
        cu_seqlens_kv=logical,
        cu_seqlens_q_padded=padded,
        cu_seqlens_kv_padded=padded,
        max_seqlen_q=8,
        max_seqlen_kv=8,
    )
    layout = build_csa2_thd_layout(packed, 8, cp_group=CPGroup())
    assert layout.global_start == 8
    assert layout.valid_tokens.tolist() == [True] * 7 + [False]
    assert layout.position_ids.tolist() == list(range(7)) + [0]
    assert layout.for_compression(2).valid_groups.sum() == 5


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("output_rope", [False, True])
@pytest.mark.parametrize("indexer_loss", ["candidate", "sparse", "sparse_cudnn"])
def test_fused_shared_attention_and_indexer_gradients_match_native(
    monkeypatch, ratio, output_rope, indexer_loss
):
    """Exercise real Full/Reindex/Reuse kernels with shared producer gradients.

    ``sparse`` supervises each layer's Top-K with the Triton objective and
    ``sparse_cudnn`` with MCORE_CSA2_CUDNN_INDEXER_LOSS's cuDNN-FE kernels, both
    with the production H32 indexer.
    """
    import os
    import shutil
    import subprocess
    from dataclasses import replace

    from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
    from megatron.core.ops.attention.csa.output_rope import OutputRopeParams
    from megatron.core.transformer.experimental_attention_variant.csa_utils import csa2_indexer

    pytest.importorskip("cudnn")
    flash_mla_cuda = pytest.importorskip("flash_mla.cuda")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    cudnn_calls = []
    if indexer_loss == "sparse_cudnn":
        if torch.cuda.get_device_capability()[0] != 10:
            pytest.skip("the cuDNN sparse indexer loss requires an SM10x GPU")
        cudnn_loss = csa2_indexer._precompute_indexer_loss_cudnn

        def counted_cudnn_loss(*args):
            cudnn_calls.append(tuple(args[0].shape))
            return cudnn_loss(*args)

        monkeypatch.setattr(csa2_indexer, "_CUDNN_INDEXER_LOSS", True)
        monkeypatch.setattr(csa2_indexer, "_precompute_indexer_loss_cudnn", counted_cudnn_loss)
    if torch.cuda.get_device_capability()[0] == 9:
        # CI omits SM90 kernels. Check the binary before launching: a failed
        # FlashMLA call can leave CUDA errors behind even after pytest.skip.
        cuobjdump = shutil.which("cuobjdump")
        if cuobjdump is None:
            pytest.skip("cuobjdump is required to check FlashMLA's SM90 kernel availability")
        kernels = subprocess.check_output(
            [cuobjdump, "--list-elf", flash_mla_cuda.__file__], text=True, timeout=30
        )
        if ".sm_90" not in kernels:
            pytest.skip("FlashMLA was built without SM90 kernels")
    monkeypatch.setattr(DSAIndexerLossLoggingHelper, "save_loss_to_tracker", lambda **kwargs: None)
    cfg, _ = _setup()
    cfg = replace(
        cfg,
        params_dtype=torch.bfloat16,
        bf16=True,
        num_attention_heads=64,
        v_head_dim=512,
        q_lora_rank=128,
        qk_pos_emb_head_dim=64,
        csa_compress_ratios=[ratio] * 3,
        dsa_indexer_n_heads=64 if indexer_loss == "candidate" else 32,
        dsa_indexer_use_sparse_loss=indexer_loss != "candidate",
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=32,
        csa_window_size=8,
        csa2_candidate_source_layer=0,
        csa2_candidate_topk_blocks=4,
        csa2_candidate_block_size=8,
    )
    g = Group()
    groups = ProcessGroupCollection(tp=g, cp=g)
    modules = CompressedSparseAttentionSubmodules(
        compressor=partial(
            CSA2Compressor,
            submodules=CompressorSubmodules(linear_wkv=Linear, linear_wgate=Linear, norm=Norm),
        ),
        indexer=partial(
            CSA2Indexer,
            submodules=CSA2IndexerSubmodules(
                linear_wq_b=Linear, linear_wk=Linear, k_norm=Norm, linear_weights_proj=Linear
            ),
        ),
    )
    rope = RotaryEmbedding(64, rotary_percent=1.0, cp_group=g)
    native = (
        nn.ModuleList(
            [
                CompressedSparseAttention2(
                    cfg, modules, i + 1, AttnMaskType.causal, 'self', groups, rotary_pos_emb=rope
                )
                for i in range(3)
            ]
        )
        .cuda()
        .bfloat16()
    )
    fused = (
        nn.ModuleList(
            [
                CompressedSparseAttention2(
                    replace(cfg, dsa_kernel_backend='cudnn'),
                    modules,
                    i + 1,
                    AttnMaskType.causal,
                    'self',
                    groups,
                    rotary_pos_emb=rope,
                )
                for i in range(3)
            ]
        )
        .cuda()
        .bfloat16()
    )
    # Attention sinks are FP32 in the real module, including BF16 training.
    for layers in (native, fused):
        for layer in layers:
            layer.attn_sink.data = layer.attn_sink.data.float()
    fused.load_state_dict(native.state_dict())
    shapes = ((32, 2, 64, 512), (32, 2, 1, 512), (32, 2, 16), (32, 2, 128))
    inputs = [
        tuple(torch.randn(shape, device='cuda', dtype=torch.bfloat16) for shape in shapes)
        for _ in range(3)
    ]
    out_rope = None
    if output_rope:
        cos, sin = rope.get_cached_cos_sin(32, dtype=torch.bfloat16, mscale=1.0)
        out_rope = OutputRopeParams(cos, sin, 448, 64, sbhd_batch_size=2)
    results = []
    for layers in (native, fused):
        state, outputs, leaves = CSA2State(), [], []
        for layer, values in zip(layers, inputs):
            q, kv, x, qr = [v.detach().clone().requires_grad_() for v in values]
            leaves.extend((q, kv, x, qr))
            outputs.append(layer(q, kv, kv, None, x=x, qr=qr, csa2_state=state, out_rope=out_rope))
        sum(y.float().square().mean() for y in outputs).backward()
        grads = [p.grad for p in layers.parameters()] + [x.grad for x in leaves]
        results.append((outputs, grads))
    if indexer_loss == "sparse_cudnn":
        # The Full owner and the Reindex layer each ran the cuDNN objective; Reuse has none.
        assert len(cudnn_calls) == 2
    for actual, expected in zip(results[1][0], results[0][0]):
        cosine = torch.nn.functional.cosine_similarity(
            actual.float().flatten(), expected.float().flatten(), dim=0
        )
        assert cosine > 0.999
    for actual, expected in zip(results[1][1], results[0][1]):
        if expected is None:
            assert actual is None
            continue
        assert actual is not None and torch.isfinite(actual).all()
        norm = expected.float().norm()
        if norm < 1e-7:
            assert actual.float().norm() < 1e-6
            continue
        cosine = torch.nn.functional.cosine_similarity(
            actual.float().flatten(), expected.float().flatten(), dim=0
        )
        assert cosine > 0.99
        assert (actual.float() - expected.float()).norm() / norm < 0.03


def _sparse_indexer_loss_inputs(width, per_token, generator):
    """MODE 2 inputs: two packed sequences, padding rows and ids outside their key spans."""
    span, rows_per_sequence, padding_rows, heads, teacher_heads = 640, 128, 8, 32, 64
    rows, keys, device = 2 * rows_per_sequence + padding_rows, 2 * span, 'cuda'

    def randn(*shape, scale=1.0):
        values = torch.randn(shape, device=device, generator=generator) * scale
        return values.to(torch.bfloat16)

    sequence = torch.arange(rows, device=device) // rows_per_sequence
    position = torch.arange(rows, device=device) % rows_per_sequence
    real = sequence < 2
    starts = torch.where(real, sequence * span, 0).int()
    visible = torch.where(real, ((position + 1) * 5).clamp(max=span), 0).int()
    # Random Top-K among each row's visible keys: ascending physical ids, -1 tail.
    draw = torch.rand(rows, span, device=device, generator=generator)
    draw = draw.masked_fill(torch.arange(span, device=device) >= visible[:, None], 2.0)
    local = draw.topk(width, dim=-1, largest=False).indices
    sentinel = torch.iinfo(torch.int32).max
    ids = torch.where(draw.gather(1, local) < 2.0, local + starts[:, None], sentinel)
    ids = ids.sort(-1).values
    ids = ids.masked_fill(ids == sentinel, -1).int()
    # Ids just past a row's span, and padding rows with in-range ids, are not supervised.
    for row in (3, rows_per_sequence + 12):
        ids[row, -1] = starts[row] + visible[row]
    ids[~real] = 7
    q, k, weights = randn(rows, heads, 128), randn(keys, 128), randn(rows, heads)
    teacher_q, teacher_k = randn(rows, teacher_heads, 512, scale=0.5), randn(keys, 512)
    scale = 512**-0.5
    supervised = (ids >= starts[:, None]) & (ids < (starts + visible)[:, None])
    logits = torch.einsum(
        'rhd,rwd->rhw', teacher_q.float(), teacher_k[ids.clamp_min(0).long()].float()
    )
    logits = (logits * scale).masked_fill(~supervised[:, None, :], float('-inf'))
    # FlashMLA LSE over window and Top-K keys, plus the sink: some mass is outside Top-K.
    window = torch.randn(rows, teacher_heads, device=device, generator=generator) + 1.0
    lse = torch.logaddexp(torch.logsumexp(logits, -1), window)
    divisor = torch.ones((), device=device) if per_token else real.sum().float()
    options = (width, 2, 1, scale, 0.25)
    args = (q, k, weights, teacher_q, teacher_k, lse, ids, visible, starts, visible, divisor)
    return (*args, options), ~real


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [72, 512])
@pytest.mark.parametrize("per_token", [False, True])
def test_cudnn_sparse_indexer_loss_matches_triton_and_replays(width, per_token):
    """MCORE_CSA2_CUDNN_INDEXER_LOSS keeps Triton's MODE 2 objective and unit-loss gradients.

    The cuDNN backward rounds the score-gradient matrix to BF16 before the dQ/dK
    MMAs, where Triton keeps it in FP32, hence the 1% relative-norm tolerance.
    """
    pytest.importorskip("cudnn")
    from megatron.core.transformer.experimental_attention_variant.csa_utils import csa2_indexer

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the cuDNN sparse indexer loss requires an SM10x GPU")
    generator = torch.Generator(device='cuda').manual_seed(width + per_token)
    args, padding = _sparse_indexer_loss_inputs(width, per_token, generator)
    q, k, weights, teacher_q, teacher_k, lse, ids, *_, options = args
    assert csa2_indexer._cudnn_indexer_loss_unsupported(*args[:7], options) is None
    wide = q.repeat_interleave(2, dim=1)
    assert csa2_indexer._cudnn_indexer_loss_unsupported(wide, *args[1:7], options) is not None

    def relative_errors(actual, expected):
        return [
            ((a.float() - e.float()).norm() / e.float().norm()).item()
            for a, e in zip(actual, expected)
        ]

    expected_loss, expected = csa2_indexer._precompute_indexer_loss(*args, full_lse=True)
    loss, gradients = csa2_indexer._precompute_indexer_loss_cudnn(*args)
    torch.testing.assert_close(loss, expected_loss, rtol=2e-4, atol=1e-6)
    for actual, wanted in zip(gradients, expected):
        assert actual.shape == wanted.shape and actual.dtype == wanted.dtype
        assert torch.isfinite(actual).all()
    assert max(relative_errors(gradients, expected)) < 1e-2
    # Padding rows supervise no key, so their Q/W gradients stay exactly zero.
    assert gradients[0][padding].count_nonzero() == 0
    assert gradients[2][padding].count_nonzero() == 0

    # Capture after warmup, then replay on new values in the same storage.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        csa2_indexer._precompute_indexer_loss_cudnn(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_loss, captured = csa2_indexer._precompute_indexer_loss_cudnn(*args)
    for tensor in (q, k, weights, teacher_q, teacher_k):
        tensor.copy_(torch.randn(tensor.shape, device='cuda', generator=generator))
    lse.add_(torch.rand(lse.shape, device='cuda', generator=generator))
    graph.replay()
    replay_loss, replayed = captured_loss.clone(), [g.clone() for g in captured]
    eager_loss, eager = csa2_indexer._precompute_indexer_loss_cudnn(*args)
    torch.testing.assert_close(replay_loss, eager_loss, rtol=1e-6, atol=0)
    # dK accumulates with unordered FP32 bulk adds, so allow last-bit BF16 differences.
    assert max(relative_errors(replayed, eager)) < 1e-3
    assert max(relative_errors(eager, gradients)) > 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "ratio,heads,cp", [(r, h, c) for r in (1, 2) for h in (32, 64) for c in (1, 2)]
)
@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
def test_packed_selection_matches_scoring_precision(monkeypatch, ratio, heads, cp, precision):
    """Check compact/source/Reindex selection across empty, padded and CP-cut segments."""
    from dataclasses import replace
    from types import SimpleNamespace

    from megatron.core.ops.attention.csa.indexer_quantization import quantize_indexer_mxfp8_logical
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_candidates import (
        candidate_blocks_from_scores,
        fused_candidate_blocks,
    )
    from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_indexer import (
        fused_candidate_topk,
        fused_compact_topk,
        prepare_csa2_indexer_inputs,
    )
    from megatron.core.transformer.experimental_attention_variant.csa_utils.thd_utils import (
        build_csa2_thd_layout,
    )
    from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact

    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("Compact selection requires SM100")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.manual_seed(487)
    logical = torch.tensor([0, 65, 65, 322], dtype=torch.int32, device="cuda")
    physical = torch.tensor([0, 66, 66, 326], dtype=torch.int32, device="cuda")
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=logical,
        cu_seqlens_kv=logical,
        cu_seqlens_q_padded=physical,
        cu_seqlens_kv_padded=physical,
        max_seqlen_q=260,
        max_seqlen_kv=260,
    )
    group = SimpleNamespace(size=lambda: cp, rank=lambda: cp - 1)
    layout = build_csa2_thd_layout(params, 326 // cp, cp_group=group)
    compressed = layout.for_compression(ratio)
    q = torch.randn(326 // cp, heads, 128, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(compressed.capacity, 128, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(q.shape[0], heads, dtype=torch.bfloat16, device="cuda")
    inputs = prepare_csa2_indexer_inputs(q, k, w, ratio, None, layout, compressed)

    def dequantize(x):
        if precision == "bf16":
            return x.float()
        data, scales = quantize_indexer_mxfp8_logical(x)
        scale = torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
        return (data.float().reshape(-1, 128) * scale).reshape(x.shape)

    weights = (w.float() * (128**-0.5 * heads**-0.5)).bfloat16().float()
    scores = (
        torch.einsum('qhd,kd->qhk', dequantize(q), dequantize(k)).relu() * weights[..., None]
    ).sum(1)
    keys = torch.arange(k.shape[0], device=q.device)[None, :]
    valid = (keys >= inputs.starts[:, None]) & (keys < (inputs.starts + inputs.visible)[:, None])
    scores.masked_fill_(~valid | ~inputs.valid[:, None], -torch.inf)

    def topk(s):
        ids = s.argsort(dim=-1, descending=True, stable=True)[:, :7]
        sentinel = torch.iinfo(torch.int32).max
        ids = ids.masked_fill(~s.gather(1, ids).isfinite(), sentinel).sort(-1).values
        return ids.masked_fill(ids == sentinel, -1).int()

    expected = topk(scores)
    torch.testing.assert_close(fused_compact_topk(inputs, 7, precision), expected)
    selected, blocks = fused_candidate_blocks(
        inputs, topk_blocks=3, block_size=8, precision=precision, token_topk=7
    )
    torch.testing.assert_close(selected, expected)
    local_keys = inputs.starts[:, None] + torch.arange(inputs.max_keys, device=q.device)
    local_scores = scores.gather(1, local_keys.clamp_max(k.shape[0] - 1))
    local_scores.masked_fill_(local_keys >= (inputs.starts + inputs.visible)[:, None], -torch.inf)
    expected_blocks = candidate_blocks_from_scores(local_scores, inputs.visible, 3, 8)
    torch.testing.assert_close(blocks.indices, expected_blocks.indices)
    torch.testing.assert_close(blocks.lengths, expected_blocks.lengths)
    mask = blocks.to_mask(k.shape[0], thd_layout=layout, compressed_layout=compressed)
    torch.testing.assert_close(
        fused_candidate_topk(replace(inputs, candidates=blocks), 7, precision),
        topk(scores.masked_fill(~mask, -torch.inf)),
    )

    def select(query, keys, weights):
        prepared = prepare_csa2_indexer_inputs(
            query, keys, weights, ratio, None, layout, compressed
        )
        source_topk, candidates = fused_candidate_blocks(
            prepared, topk_blocks=3, block_size=8, precision=precision, token_topk=7
        )
        return (
            fused_compact_topk(prepared, 7, precision),
            source_topk,
            candidates.indices,
            fused_candidate_topk(replace(prepared, candidates=candidates), 7, precision),
        )

    assert_replays_bit_exact(
        select, (q, k, w), backward=False, replays=3, what=f"CSA2 {precision} packed selection"
    )
    # Compact cuDNN selection has an allocation-free output contract during
    # capture. The caller must supply slot-local outputs for both precisions.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused_compact_topk(inputs, 7, precision)
    for _ in range(3):
        graph.replay()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)


def _cp_compressor_tokens(rank, device="cpu"):
    """Include empty segments, padding and groups spanning a CP boundary."""
    from megatron.core.transformer.experimental_attention_variant.csa_utils.thd_utils import (
        CSA2THDLayout,
        get_thd_token_metadata,
    )

    logical = torch.tensor([0, 3, 3, 14, 25], dtype=torch.int32, device=device)
    padded = torch.tensor([0, 4, 4, 16, 32], dtype=torch.int32, device=device)
    rows = torch.arange(rank * 8, (rank + 1) * 8, device=device)
    seq, positions, valid = get_thd_token_metadata(logical, padded, rows)
    return CSA2THDLayout(8, 16, logical, padded, seq, positions, valid, rank, 4)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("rank", [0, 1, 2, 3])
@pytest.mark.parametrize("sanitized", [False, True])
def test_cp_compressor_projects_before_compaction_and_reuses_hidden(ratio, rank, sanitized):
    """Compare all gradients and saved hidden storage to the compact-hidden oracle."""
    import copy

    from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_context_parallel import (
        build_csa2_cp_compression_layout,
    )

    cfg, _ = _setup()
    compressor = CSA2Compressor(
        cfg,
        CompressorSubmodules(linear_wkv=Linear, linear_wgate=Linear, norm=Norm),
        ratio,
        ProcessGroupCollection(tp=Group()),
    )
    reference = copy.deepcopy(compressor)
    tokens = _cp_compressor_tokens(rank)
    layout = build_csa2_cp_compression_layout(tokens, ratio, 4)
    x = torch.randn(8, 1, cfg.hidden_size)
    boundary = torch.randn(4, 1, cfg.hidden_size)
    x[~tokens.valid_tokens] = 0 if sanitized else torch.nan
    x.requires_grad_()
    boundary.requires_grad_()
    xr, br = (t.detach().clone().requires_grad_() for t in (x, boundary))
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        output, actual_layout = compressor(
            x, thd_layout=tokens, boundary_hidden=boundary, input_is_sanitized=sanitized
        )
    joined = torch.cat((br, xr))
    inputs = joined[layout.local.source_indices].reshape(-1, 1, cfg.hidden_size)
    inputs = inputs.masked_fill(
        ~layout.local.valid_groups.repeat_interleave(ratio)[:, None, None], 0
    )
    latent, gate = reference._project(inputs)
    if ratio == 2:
        latent = reference._pool_r2(latent, gate, xr.dtype, layout.local.valid_groups)
    expected = reference._normalize_thd(latent, layout.local)
    probe = torch.randn_like(output)
    output.backward(probe)
    expected.backward(probe)
    torch.testing.assert_close(output, expected)
    for actual, wanted in [(x.grad, xr.grad), (boundary.grad, br.grad)]:
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, wanted)
    for actual, wanted in zip(compressor.parameters(), reference.parameters()):
        torch.testing.assert_close(actual.grad, wanted.grad)
    assert torch.equal(actual_layout.gather_indices, layout.gather_indices)
    hidden_saved = [t for t in saved if t.ndim >= 2 and t.shape[-1] == cfg.hidden_size]
    assert all(t.numel() <= x.numel() for t in hidden_saved)
    if sanitized:
        # Linear's [rows, hidden] view must retain the existing hidden storage,
        # never a compact hidden allocation with aligned CP capacity.
        assert any(
            t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for t in hidden_saved
        )
        assert all(
            t.shape[0] in (ratio, x.shape[0]) or t is compressor.linear_wkv.weight
            for t in hidden_saved
        )


@pytest.mark.parametrize(
    "strategy,fine_grained,overwrite,delayed,expected",
    [
        (None, False, False, False, False),
        (None, False, True, False, True),
        (None, False, False, True, True),
        ("no_shard", True, False, False, False),
        ("optim", False, False, False, True),
        ("optim_grads", False, False, False, True),
        ("optim_grads_params", True, False, False, True),
        ("optim_grads_params", False, False, False, False),
    ],
)
def test_cp_compressor_single_projection_contract(
    strategy, fine_grained, overwrite, delayed, expected
):
    """Catch overwrite requirements even before FSDP's late first-forward hook."""
    from types import SimpleNamespace

    cfg, _ = _setup()
    compressor = CSA2Compressor(
        cfg,
        CompressorSubmodules(linear_wkv=Linear, linear_wgate=Linear, norm=Norm),
        2,
        ProcessGroupCollection(tp=Group()),
    )
    cfg.delay_wgrad_compute = delayed
    weight = compressor.linear_wgate.weight
    weight.overwrite_main_grad = overwrite
    if strategy is not None:
        weight._megatron_fsdp_model = SimpleNamespace(
            data_parallel_sharding_strategy=strategy,
            enable_fine_grained_param_gather_hook=fine_grained,
        )
    calls = []
    hook = compressor.linear_wkv.register_forward_pre_hook(
        lambda _module, args: calls.append(args[0])
    )
    x = torch.randn(8, 1, cfg.hidden_size, requires_grad=True)
    output, _ = compressor(x, thd_layout=_cp_compressor_tokens(1), boundary_hidden=x[:4])
    output.sum().backward()
    hook.remove()
    assert compressor._cp_requires_single_projection() is expected
    assert len(calls) == (1 if expected else 2)
    assert torch.isfinite(compressor.linear_wkv.weight.grad).all()


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("late_overwrite", [False, True])
def test_cp_compressor_accumulates_both_gemms_on_each_microbatch(ratio, late_overwrite):
    """Model TE's first-microbatch overwrite and verify split GEMMs accumulate."""
    import copy
    from types import SimpleNamespace

    class FusedWgrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, overwrite):
            ctx.save_for_backward(x, weight)
            ctx.overwrite = overwrite
            return torch.nn.functional.linear(x, weight)

        @staticmethod
        def backward(ctx, grad):
            x, weight = ctx.saved_tensors
            dw = grad.flatten(0, -2).t() @ x.flatten(0, -2)
            if ctx.overwrite:
                weight.main_grad.copy_(dw)
            else:
                weight.main_grad.add_(dw)
            return grad @ weight, None, None

    class FusedLinear(Linear):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.disable_parameter_transpose_cache = False
            self.is_first_microbatch = True
            self.weight.main_grad = torch.zeros_like(self.weight)

        def forward(self, x):
            first = None if self.disable_parameter_transpose_cache else self.is_first_microbatch
            self.is_first_microbatch = False
            if late_overwrite:
                self.weight.overwrite_main_grad = True
            return FusedWgrad.apply(x, self.weight, first is True or late_overwrite), None

    cfg, _ = _setup()
    reference = CSA2Compressor(
        cfg,
        CompressorSubmodules(linear_wkv=Linear, linear_wgate=Linear, norm=Norm),
        ratio,
        ProcessGroupCollection(tp=Group()),
    )
    compressor = CSA2Compressor(
        copy.deepcopy(cfg),
        CompressorSubmodules(linear_wkv=FusedLinear, linear_wgate=FusedLinear, norm=Norm),
        ratio,
        ProcessGroupCollection(tp=Group()),
    )
    compressor.load_state_dict(reference.state_dict())
    if late_overwrite:
        for linear in (compressor.linear_wkv, compressor.linear_wgate):
            if linear is not None:
                linear.weight._megatron_fsdp_model = SimpleNamespace(
                    data_parallel_sharding_strategy="optim_grads",
                    enable_fine_grained_param_gather_hook=False,
                )
    for _ in range(2):
        if late_overwrite:
            # FSDP overwrites its per-microbatch buffer before reducing it.
            reference.zero_grad(set_to_none=True)
        x = torch.randn(8, 1, cfg.hidden_size, requires_grad=True)
        boundary = torch.randn(4, 1, cfg.hidden_size, requires_grad=True)
        xr, br = (t.detach().clone().requires_grad_() for t in (x, boundary))
        tokens = _cp_compressor_tokens(1)
        actual, _ = compressor(x, thd_layout=tokens, boundary_hidden=boundary)
        expected, _ = reference(xr, thd_layout=tokens, boundary_hidden=br)
        probe = torch.randn_like(actual)
        actual.backward(probe)
        expected.backward(probe)
        for linear, wanted in (
            (compressor.linear_wkv, reference.linear_wkv),
            (compressor.linear_wgate, reference.linear_wgate),
        ):
            if linear is not None:
                torch.testing.assert_close(linear.weight.main_grad, wanted.weight.grad)
                assert linear.disable_parameter_transpose_cache is False
        torch.testing.assert_close(x.grad, xr.grad)
        torch.testing.assert_close(boundary.grad, br.grad)


@pytest.mark.parametrize("local_rows,halo_rows", [(0, 0), (0, 2), (2, 0), (2, 2)])
@pytest.mark.parametrize("empty_compact", [False, True])
def test_cp_projection_empty_storage_and_backward(local_rows, halo_rows, empty_compact):
    """Never index an absent source or gradient tensor, including all-padding maps."""
    from megatron.core.ops.attention.csa.compressor_projection import (
        compact_cp_projection,
        cp_projection_maps,
    )

    total = local_rows + halo_rows
    count = 0 if empty_compact else max(total, 1) + 1
    source = torch.arange(count).reshape(-1, 1).clamp_max(max(total - 1, 0))
    valid = torch.arange(count) < total
    mapping, inverse = cp_projection_maps(source, valid, halo_rows, halo_rows, local_rows)
    local = torch.randn(local_rows, 1, 4, requires_grad=True)
    halo = torch.randn(halo_rows, 1, 4, requires_grad=True)
    output = compact_cp_projection(local, halo, mapping, inverse)
    expected = torch.zeros(count, 1, 4)
    if total and count:
        expected[:total] = torch.cat((halo, local))
    torch.testing.assert_close(output, expected)
    output.sum().backward()
    for value in (local, halo):
        expected_grad = torch.zeros_like(value) if empty_compact else torch.ones_like(value)
        torch.testing.assert_close(value.grad, expected_grad)


@pytest.mark.parametrize("ratio", [1, 2])
def test_cp_compressor_rejects_empty_shard_and_short_halo(ratio):
    """Keep the existing nonempty-CP contract and fail before projecting a short halo."""
    from dataclasses import replace

    cfg, _ = _setup()
    compressor = CSA2Compressor(
        cfg,
        CompressorSubmodules(linear_wkv=Linear, linear_wgate=Linear, norm=Norm),
        ratio,
        ProcessGroupCollection(tp=Group()),
    )
    tokens = _cp_compressor_tokens(1)
    x = torch.randn(8, 1, cfg.hidden_size)
    with pytest.raises(ValueError, match="compression halo"):
        compressor(x, thd_layout=tokens, boundary_hidden=x[: ratio - 1])
    empty = replace(
        tokens,
        total_tokens=0,
        sequence_ids=tokens.sequence_ids[:0],
        position_ids=tokens.position_ids[:0],
        valid_tokens=tokens.valid_tokens[:0],
    )
    with pytest.raises(ValueError, match="nonempty contiguous CP"):
        compressor(x[:0], thd_layout=empty, boundary_hidden=x[:4])


def test_padding_row_list_capacity_and_degenerate_inputs(monkeypatch):
    """The static padding-row list behind MCORE_CSA2_SPARSE_PAD_ZERO, on the host.

    Unused entries rewrite the first valid row unchanged, an all-padding input rewrites row 0,
    empty inputs are untouched, and more padding rows than MCORE_CSA2_PAD_ROW_CAPACITY trip
    the (device-side under CUDA) assert.
    """
    from megatron.core.transformer.experimental_attention_variant.csa_utils import thd_utils

    def bits(tensor):
        return tensor.view(torch.int32).tolist()

    monkeypatch.setattr(thd_utils, "PAD_ROW_CAPACITY", 4)
    invalid = torch.tensor([True, False, False, True, True, False])
    rows, keep = thd_utils.padding_rows(invalid)
    assert rows.tolist() == [0, 3, 4, 1] and keep.tolist() == [False, False, False, True]
    values = torch.tensor([[float("nan")], [1.0], [-2.0], [float("inf")], [-0.0], [5.0]])
    original = values.clone()
    saved = thd_utils.save_rows(values, rows)
    assert thd_utils.zero_rows_(values, rows, keep) is values
    assert bits(values) == bits(original.masked_fill(invalid[:, None], 0))
    thd_utils.restore_rows_(values, rows, saved)
    assert bits(values) == bits(original)

    rows, keep = thd_utils.padding_rows(torch.ones(2, dtype=torch.bool))
    assert rows.tolist() == [0, 1, 0, 0] and not keep.any()
    rows, keep = thd_utils.padding_rows(torch.zeros(3, dtype=torch.bool))
    assert rows.tolist() == [0] * 4 and keep.all()

    empty = torch.empty(0, 3)
    rows, keep = thd_utils.padding_rows(torch.zeros(0, dtype=torch.bool))
    assert thd_utils.zero_rows_(empty, rows, keep) is empty
    assert thd_utils.save_rows(empty, rows) is None
    assert thd_utils.restore_rows_(empty, rows, None) is empty

    with pytest.raises(RuntimeError, match="MCORE_CSA2_PAD_ROW_CAPACITY"):
        thd_utils.padding_rows(torch.ones(5, dtype=torch.bool))


@pytest.mark.parametrize(
    "value,expected", [(None, 512), ("64", 64), (" 8 ", 8), ("0", None), ("-3", None), ("x", None)]
)
def test_pad_row_capacity_parsing(monkeypatch, value, expected):
    """MCORE_CSA2_PAD_ROW_CAPACITY takes a positive integer and names itself in errors."""
    from megatron.core.transformer.experimental_attention_variant.csa_utils import thd_utils

    if value is None:
        monkeypatch.delenv("MCORE_CSA2_PAD_ROW_CAPACITY", raising=False)
    else:
        monkeypatch.setenv("MCORE_CSA2_PAD_ROW_CAPACITY", value)
    if expected is None:
        with pytest.raises(ValueError, match="MCORE_CSA2_PAD_ROW_CAPACITY"):
            thd_utils._pad_row_capacity()
    else:
        assert thd_utils._pad_row_capacity() == expected


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("cp", [1, 2])
def test_compact_topk_metadata_gives_padding_rows_empty_key_spans(cp, ratio):
    """Padding segments (MCORE_CSA2_TOPK_PAD_SEGMENTS) keep every real row's Q segment start,
    K span and causal offset, and give padding rows empty K spans, without new bounds."""
    from types import SimpleNamespace

    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_indexer import (
        prepare_csa2_indexer_inputs,
    )
    from megatron.core.transformer.experimental_attention_variant.csa_utils.thd_utils import (
        build_csa2_thd_layout,
    )

    logical = torch.tensor([0, 65, 65, 322], dtype=torch.int32)
    physical = torch.tensor([0, 66, 66, 326], dtype=torch.int32)
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=logical,
        cu_seqlens_kv=logical,
        cu_seqlens_q_padded=physical,
        cu_seqlens_kv_padded=physical,
        max_seqlen_q=260,
        max_seqlen_kv=260,
    )
    rows = 326 // cp
    group = SimpleNamespace(size=lambda: cp, rank=lambda: cp - 1)
    layout = build_csa2_thd_layout(params, rows, cp_group=group)
    compressed = layout.for_compression(ratio)
    inputs = prepare_csa2_indexer_inputs(
        torch.zeros(rows, 2, 8),
        torch.zeros(compressed.capacity, 8),
        torch.zeros(rows, 2),
        ratio,
        None,
        layout,
        compressed,
    )
    cu_q, cu_k, max_q, max_k = inputs.packed_metadata
    offsets = inputs.packed_causal_offsets
    new_q, new_k, new_max_q, new_max_k, new_offsets = inputs.compact_topk_metadata
    assert (new_max_q, new_max_k) == (max_q, max_k)
    assert new_q.numel() == new_k.numel() == new_offsets.numel() + 1
    assert bool((new_q.diff() >= 0).all()) and bool((new_k.diff() >= 0).all())
    assert new_q[0] == cu_q[0] and new_q[-1] == cu_q[-1]
    row_ids = torch.arange(rows, dtype=cu_q.dtype)
    old = torch.searchsorted(cu_q[1:], row_ids, right=True)
    new = torch.searchsorted(new_q[1:], row_ids, right=True)
    real = inputs.valid
    assert bool(real.any()) and bool((~real).any())
    assert torch.equal(new_q[new][real], cu_q[old][real])
    assert torch.equal(new_k[new][real], cu_k[old][real])
    assert torch.equal(new_k[new + 1][real], cu_k[old + 1][real])
    assert torch.equal(new_offsets[new][real], offsets[old][real])
    assert torch.equal(new_k[new + 1][~real], new_k[new][~real])


@pytest.mark.parametrize(
    "value,expected", [(None, 152), ("32", 32), (" 128 ", 128), ("0", None), ("1.5", None)]
)
def test_candidate_chunk_budget_parsing(monkeypatch, value, expected):
    """MCORE_CSA2_CANDIDATE_CHUNK_MIB takes a positive number of MiB and names itself in errors."""
    from megatron.core.transformer.experimental_attention_variant.csa_utils import csa2_candidates

    if value is None:
        monkeypatch.delenv("MCORE_CSA2_CANDIDATE_CHUNK_MIB", raising=False)
    else:
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_CHUNK_MIB", value)
    if expected is None:
        with pytest.raises(ValueError, match="MCORE_CSA2_CANDIDATE_CHUNK_MIB"):
            csa2_candidates._score_chunk_max_bytes()
    else:
        assert csa2_candidates._score_chunk_max_bytes() == expected << 20


@pytest.mark.parametrize("native", [False, True])
def test_mxfp8_selection_heads(monkeypatch, native):
    """MCORE_CSA2_MXFP8_NATIVE_H32 (on by default) only decides whether MXFP8 selection scores
    H32 natively or zero-padded to H64; H64 is always scored as is."""
    import os

    from megatron.core.transformer.experimental_attention_variant.csa_utils import csa2_candidates

    if os.environ.get("MCORE_CSA2_MXFP8_NATIVE_H32") is None:
        assert csa2_candidates._MXFP8_NATIVE_H32 is True
    monkeypatch.setattr(csa2_candidates, "_MXFP8_NATIVE_H32", native)
    assert csa2_candidates.mxfp8_selection_heads(32) == (32 if native else 64)
    assert csa2_candidates.mxfp8_selection_heads(64) == 64


# ---- MCORE_CSA2_REUSE_INDICES and MCORE_CSA2_SHARED_KV against the default path ---------------
#
# Both switches (csa2.REUSE_INDICES, csa2.SHARED_KV, set by monkeypatching in each test) only change
# where the attention kernels' inputs come from, never their values:
#
# * MCORE_CSA2_REUSE_INDICES gives every consumer of an index source the source's compact indices
#   and what the attention Functions derive from them (packed_sparse_attention.SparseIndexMetadata),
#   so Reuse layers skip a second cuDNN compaction and the padding-row list with its device
#   assert; forward() builds the packed layout's padding-row list once per CSA2State.
# * MCORE_CSA2_SHARED_KV gives the consumers of one shared global KV a buffer whose tail holds it;
#   each attention forward and backward copies its local KV into the head instead of
#   concatenating local and global KV.
#
# Checked: cuDNN compactify is idempotent (the compaction the Reuse layers skip returned its
# input); SparseIndexMetadata derives what the Functions derived per call; the packed Functions
# with FP64 stand-in kernels (CPU) give the same outputs and gradients through two consumers of
# one buffer; and CSA2 stacks with the real kernels on packed input (Full, Reindex, SWA and Reuse
# layers, two KV sources; CP 1, CP 2 and captured in one CUDA graph) hand every FlashMLA forward
# and cuDNN backward call bit-identical inputs and, with cuDNN's deterministic backward, give
# bit-identical outputs, losses, selections and gradients, with fewer compactify and assert
# launches.

# (MCORE_CSA2_REUSE_INDICES, MCORE_CSA2_SHARED_KV)
SWITCHES = {
    "off": (False, False),
    "indices": (True, False),
    "kv": (False, True),
    "both": (True, True),
}


def _set_switches(monkeypatch, name):
    reuse_indices, shared_kv = SWITCHES[name]
    monkeypatch.setattr(csa2, "REUSE_INDICES", reuse_indices)
    monkeypatch.setattr(csa2, "SHARED_KV", shared_kv)


def _require_compactify():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("cuDNN compactify needs an SM90+ GPU")
    pytest.importorskip("cudnn")
    try:
        fused_sparse_attention._ensure_dsa_namespace()
    except ImportError as error:
        pytest.skip(str(error))


# ---- the compaction the Reuse layers skip -------------------------------------------------------


@pytest.mark.parametrize("width", [64, 640, 1088])
def test_cudnn_compactify_is_idempotent(width):
    """Compacting compact indices again returns them and their lengths unchanged, bit for bit:
    the packed wrapper's second compaction of a source's indices was a no-op."""
    _require_compactify()
    seeded()
    rows = 4096
    indices = torch.randint(0, 1 << 20, (rows, width), device="cuda", dtype=torch.int32)
    holes = torch.rand(rows, width, device="cuda") < 0.4
    indices = indices.masked_fill(holes, -1)
    indices[::7] = -1  # padding rows: nothing valid
    indices[1::11] = torch.arange(width, device="cuda", dtype=torch.int32)  # everything valid
    once, lengths = fused_sparse_attention._compact_flat_topk_idxs(indices)
    twice, lengths_twice = fused_sparse_attention._compact_flat_topk_idxs(once)
    assert bytes_equal(twice, once) and bytes_equal(lengths_twice, lengths)
    # The first compaction moved the holes: the test would notice a non-idempotent kernel.
    assert not bytes_equal(once, indices)
    assert bool((once[lengths == 0] == -1).all())


def test_cudnn_compactify_is_idempotent_on_packed_attention_indices():
    """The same on the indices CSA2 lowers for packed attention (window, then selected keys)."""
    _require_compactify()
    seeded()
    cu = torch.tensor([0, 1000, 1000, 3000, 4096], device="cuda", dtype=torch.int32)
    real = torch.tensor([0, 990, 990, 2971, 4000], device="cuda", dtype=torch.int32)
    compressed = torch.tensor([0, 500, 500, 1500, 2048], device="cuda", dtype=torch.int32)
    topk = torch.randint(-1, 600, (4096, 512), device="cuda", dtype=torch.int64)
    indices, _, _, _ = packed_layout.build_attention_indices(
        cu,
        0,
        4096,
        0,
        128,
        2,
        512,
        compressed_topk=topk,
        cu_seqlens_compressed=compressed,
        seq_to_rank_row=torch.arange(2048, device="cuda"),
        compressed_rows=2048,
        cu_seqlens_unpadded=real,
        output_alignment=64,
    )
    once, lengths = fused_sparse_attention._compact_flat_topk_idxs(indices)
    twice, lengths_twice = fused_sparse_attention._compact_flat_topk_idxs(once)
    assert bytes_equal(twice, once) and bytes_equal(lengths_twice, lengths)
    assert bool((lengths > 0).any()) and bool((lengths == 0).any())


# ---- SparseIndexMetadata ------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("width", [40, 64])
@pytest.mark.parametrize("padding", [False, True])
def test_index_metadata_matches_per_call_derivation(device, width, padding):
    """What SparseIndexMetadata derives once equals what each Function derived per call, and a
    second request returns the same tensors instead of new ones."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    seeded()
    rows = 300
    indices = torch.randint(0, 5000, (rows, width), device=device, dtype=torch.int32)
    lengths = torch.randint(0, width + 1, (rows,), device=device, dtype=torch.int32)
    mask = None
    if padding:
        mask = torch.rand(rows, device=device) < 0.1
        lengths = lengths.masked_fill(mask, 0)
    indices = indices.masked_fill(
        torch.arange(width, device=device)[None, :] >= lengths[:, None], -1
    )
    metadata = packed_sparse_attention.SparseIndexMetadata(indices, lengths, mask)
    for alignment in (64, 128):
        padded = torch.nn.functional.pad(indices, (0, -width % alignment), value=-1)
        forward = metadata.forward_indices(alignment)
        assert bytes_equal(forward, padded)
        assert metadata.forward_indices(alignment) is forward
        assert (forward is indices) == (width % alignment == 0)
        backward = metadata.backward_indices(forward)
        assert bytes_equal(backward, padded.clamp_min(0))
        assert metadata.backward_indices(forward) is backward
    length = lengths.clone()
    if mask is not None:
        length.masked_fill_(mask, 1)
    assert bytes_equal(metadata.backward_length(), length)
    assert metadata.backward_length() is metadata.backward_length()
    if padding:
        rows_once = metadata.pad_rows()
        assert all(bytes_equal(a, b) for a, b in zip(rows_once, thd_utils.padding_rows(mask)))
        assert metadata.pad_rows() is rows_once


# ---- packed Functions with FP64 stand-in kernels -----------------------------------------------


def _reference_attention(q, kv, indices, scale, sink, topk_length):
    """Sparse attention over each row's valid index prefix, with sink, in the inputs' dtype."""
    width = indices.shape[-1]
    valid = (indices >= 0) & (torch.arange(width)[None, :] < topk_length[:, None])
    keys = kv[indices.long().clamp_min(0)]
    scores = torch.einsum("thd,tkd->thk", q, keys) * scale
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    sinks = sink.to(scores.dtype)[None, :, None].expand(q.shape[0], -1, 1)
    lse = torch.logsumexp(torch.cat((scores, sinks), -1), -1)
    out = torch.einsum("thk,tkd->thd", torch.exp(scores - lse[..., None]), keys)
    return out, lse


def _stand_in_kernels(monkeypatch, calls):
    """FP64 reference kernels for FlashMLA's forward and cuDNN's backward on the CPU, recording
    the inputs MCore hands them."""

    def forward(q, kv, indices, scale, *, attn_sink, topk_length=None, indexer_topk=0, **_):
        calls.append(("fwd", [t.clone() for t in (q, kv, indices, topk_length)]))
        out, lse = _reference_attention(
            q.double(), kv.double(), indices, scale, attn_sink, topk_length
        )
        return out.to(q.dtype), lse.float(), None

    def backward(q, kv, out, d_out, lse, sink, indices, softmax_scale, topk_length):
        calls.append(("bwd", [t.clone() for t in (q, kv, out, d_out, lse, indices, topk_length)]))
        # Autograd runs Function.backward with gradients disabled.
        with torch.enable_grad():
            leaves = [t.detach().double().requires_grad_() for t in (q, kv, sink)]
            result, _ = _reference_attention(
                leaves[0], leaves[1], indices, softmax_scale, leaves[2], topk_length
            )
            dq, dkv, dsink = torch.autograd.grad(result, leaves, d_out.double())
        return dq.to(q.dtype), dkv.to(kv.dtype), dsink.float()

    monkeypatch.setattr(packed_sparse_attention, "_csa_fwd_flash_mla", forward)
    monkeypatch.setattr(packed_sparse_attention, "_csa_sparse_attention_backward", backward)
    monkeypatch.setattr(packed_sparse_attention, "_ensure_dsa_namespace", lambda: None)
    monkeypatch.setattr(packed_sparse_attention, "get_flash_mla_topk_alignment", lambda: 8)


def _two_consumer_inputs(rows=24, halo=3, global_rows=10, heads=2, dim=8, window=4, topk=6):
    """Two layers' query/local KV, one shared global KV and compact indices with padding rows."""
    generator = torch.Generator().manual_seed(7)

    def randn(*shape):
        return torch.randn(*shape, generator=generator).bfloat16()

    local_rows = halo + rows
    position = torch.arange(rows)[:, None]
    window_ids = halo + position - torch.arange(window)[None, :]
    selected = torch.randint(-1, global_rows, (rows, topk), generator=generator)
    indices = torch.cat((window_ids, torch.where(selected >= 0, selected + local_rows, -1)), -1)
    padding = torch.zeros(rows, dtype=torch.bool)
    padding[[5, 17, 23]] = True
    indices = indices.masked_fill(padding[:, None], -1).int()
    indices, lengths = fused_sparse_attention._compact_flat_topk_idxs(indices)
    return dict(
        queries=[randn(rows, heads, dim) for _ in range(2)],
        locals=[randn(local_rows, dim) for _ in range(2)],
        global_kv=randn(global_rows, dim),
        sink=torch.randn(heads, generator=generator),
        indices=indices,
        lengths=lengths,
        padding=padding,
    )


def _run_two_consumers(monkeypatch, inputs, reuse_indices, shared_kv):
    calls = []
    _stand_in_kernels(monkeypatch, calls)
    queries = [q.clone().requires_grad_() for q in inputs["queries"]]
    locals_ = [kv.clone().requires_grad_() for kv in inputs["locals"]]
    global_kv = inputs["global_kv"].clone().requires_grad_()
    sink = inputs["sink"].clone().requires_grad_()
    metadata = None
    if reuse_indices:
        metadata = packed_sparse_attention.SparseIndexMetadata(
            inputs["indices"], inputs["lengths"], inputs["padding"]
        )
    buffer = None
    if shared_kv:
        buffer = global_kv.new_empty((locals_[0].shape[0] + global_kv.shape[0], global_kv.shape[1]))
        buffer[locals_[0].shape[0] :].copy_(global_kv.detach())
    outputs = []
    for q, local in zip(queries, locals_):
        kv = parts = shared = None
        if buffer is None:
            kv = torch.cat((local, global_kv))
            parts = (local[:0], local, global_kv)
        else:
            shared = (buffer, local, global_kv)
        outputs.append(
            packed_sparse_attention.csa_sparse_attn(
                q,
                kv,
                sink,
                inputs["indices"],
                0.25,
                topk_length=inputs["lengths"],
                kv_reconstruction_parts=parts,
                q_padding_mask=inputs["padding"],
                index_metadata=metadata,
                shared_kv=shared,
            )
        )
    # The second consumer's backward runs first and leaves its KV in the shared buffer's head.
    sum((y.float() * (i + 1)).square().sum() for i, y in enumerate(outputs)).backward()
    grads = [t.grad for t in (*queries, *locals_, global_kv, sink)]
    return [y.detach() for y in outputs], grads, calls


@pytest.mark.parametrize("switches", ["indices", "kv", "both"])
def test_packed_function_shared_inputs_match_default(monkeypatch, switches):
    """Two consumers of one global KV and one index source: the same kernel inputs, outputs
    and gradients (q, both local KVs, the accumulated global KV and the sink) as the default."""
    monkeypatch.setattr(packed_sparse_attention, "SPARSE_PAD_ZERO", True)
    inputs = _two_consumer_inputs()
    reference = _run_two_consumers(monkeypatch, inputs, False, False)
    result = _run_two_consumers(monkeypatch, inputs, *SWITCHES[switches])
    for got, want in zip(result[0], reference[0]):
        assert bytes_equal(got, want)
    for index, (got, want) in enumerate(zip(result[1], reference[1])):
        assert got is not None and bytes_equal(got, want), f"gradient {index}"
    assert [kind for kind, _ in result[2]] == [kind for kind, _ in reference[2]]
    for (kind, got), (_, want) in zip(result[2], reference[2]):
        assert all(bytes_equal(a, b) for a, b in zip(got, want)), kind
    assert bool(reference[1][4].abs().sum() > 0), "degenerate test: no global KV gradient"


def test_shared_kv_buffer_only_in_the_kv_source_state():
    """CSA2State.shared_kv_buffer copies the global KV into the tail once per KV source and local
    row count, and gives no buffer in a state the KV source did not run in (a state restored at a
    graph or recompute boundary is not shared by later layers) or for a mismatched local KV."""
    state = CSA2State()
    state.global_kv_flat = torch.randn(6, 4)
    state.kv_source_layer = 3
    local = torch.randn(5, 4)
    assert state.shared_kv_buffer(local) is None  # restored: the owner did not run here
    state.fused_kv_owner = 3
    buffer = state.shared_kv_buffer(local)
    assert buffer.shape == (11, 4) and bytes_equal(buffer[5:], state.global_kv_flat)
    assert state.shared_kv_buffer(torch.randn(5, 4)) is buffer
    assert state.shared_kv_buffer(torch.randn(7, 4)).shape == (13, 4)
    for other in (torch.randn(5, 3), torch.randn(5, 4).double(), torch.randn(5, 1, 4)):
        assert state.shared_kv_buffer(other) is None
    state.global_kv_flat, state.kv_source_layer = torch.randn(2, 4), 7  # the next KV source
    assert state.shared_kv_buffer(local) is None
    state.fused_kv_owner = 7
    replaced = state.shared_kv_buffer(local)
    assert replaced.shape == (7, 4) and bytes_equal(replaced[5:], state.global_kv_flat)


def test_shared_kv_function_rejects_mismatched_buffer():
    q = torch.zeros(4, 2, 8, dtype=torch.bfloat16)
    local = torch.zeros(5, 8, dtype=torch.bfloat16)
    global_kv = torch.zeros(3, 8, dtype=torch.bfloat16)
    indices = torch.zeros(4, 8, dtype=torch.int32)
    lengths = torch.ones(4, dtype=torch.int32)
    for buffer in (torch.zeros(7, 8, dtype=torch.bfloat16), torch.zeros(8, 8)):
        with pytest.raises(ValueError, match="shared KV buffer"):
            packed_sparse_attention.csa_sparse_attn(
                q,
                None,
                torch.zeros(2),
                indices,
                1.0,
                topk_length=lengths,
                shared_kv=(buffer, local, global_kv),
            )


# ---- CSA2 stacks with the real kernels ----------------------------------------------------------


class _DeterministicRecordingDSA:
    """cuDNN Frontend's DSA namespace with bitwise-reproducible backward kernels, counting the
    compactify launches."""

    def __init__(self, namespace):
        self._namespace = namespace
        self.compactify_calls = 0

    def __getattr__(self, name):
        return getattr(self._namespace, name)

    def _deterministic(self, name, *args, **kwargs):
        wrapper = getattr(self._namespace, name)
        if "deterministic" in inspect.signature(wrapper).parameters:
            kwargs["deterministic"] = True
        return wrapper(*args, **kwargs)

    def sparse_attention_backward_wrapper(self, *args, **kwargs):
        return self._deterministic("sparse_attention_backward_wrapper", *args, **kwargs)

    def indexer_backward_wrapper(self, *args, **kwargs):
        return self._deterministic("indexer_backward_wrapper", *args, **kwargs)

    def compactify_wrapper(self, *args, **kwargs):
        self.compactify_calls += 1
        return self._namespace.compactify_wrapper(*args, **kwargs)


def _instrument(monkeypatch):
    """Record every attention kernel call's inputs; count compactify and assert launches."""
    fused_sparse_attention._ensure_dsa_namespace()
    dsa = _DeterministicRecordingDSA(fused_sparse_attention._DSA)
    monkeypatch.setattr(fused_sparse_attention, "_DSA", dsa)
    monkeypatch.setattr(packed_sparse_attention, "_DSA", packed_sparse_attention._DSA)
    calls, counts = [], {"assert": 0}
    forward, backward = (
        fused_sparse_attention._csa_fwd_flash_mla,
        fused_sparse_attention._csa_sparse_attention_backward,
    )

    def record_forward(q, kv, indices, scale, **kwargs):
        length = kwargs.get("topk_length")
        calls.append(("fwd", kv.data_ptr(), [t.clone() for t in (q, kv, indices, length)]))
        return forward(q, kv, indices, scale, **kwargs)

    def record_backward(q, kv, out, d_out, lse, sink, indices, *args, **kwargs):
        length = kwargs.get("topk_length", args[1] if len(args) > 1 else None)
        tensors = (q, kv, out, d_out, lse, sink, indices, length)
        calls.append(("bwd", kv.data_ptr(), [t.clone() for t in tensors]))
        return backward(q, kv, out, d_out, lse, sink, indices, *args, **kwargs)

    for module in (fused_sparse_attention, packed_sparse_attention):
        monkeypatch.setattr(module, "_csa_fwd_flash_mla", record_forward)
        monkeypatch.setattr(module, "_csa_sparse_attention_backward", record_backward)
    assert_async = torch._assert_async

    def counting_assert(*args, **kwargs):
        counts["assert"] += 1
        return assert_async(*args, **kwargs)

    monkeypatch.setattr(torch, "_assert_async", counting_assert)
    return dsa, calls, counts


# Full (KV and index source), Reindex, SWA, Reuse, second Full, Reindex, Reuse.
_RATIOS = (1, 1, 0, 1, 1, 1, 1)
_KV_SOURCES, _INDEX_SOURCES = [0, 4], [0, 1, 4, 5]


def _build_stack(ratio, precision, candidates, groups, cp_size=1):
    from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding

    cfg, _ = _setup()
    cfg = dataclasses.replace(
        cfg,
        num_layers=len(_RATIOS),
        params_dtype=torch.bfloat16,
        bf16=True,
        num_attention_heads=64,
        v_head_dim=512,
        q_lora_rank=128,
        qk_pos_emb_head_dim=64,
        csa_compress_ratios=[r * ratio for r in _RATIOS],
        csa2_kv_source_layers=_KV_SOURCES,
        csa2_index_source_layers=_INDEX_SOURCES,
        dsa_indexer_n_heads=32,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=32,
        dsa_indexer_use_sparse_loss=True,
        dsa_indexer_precision=precision,
        csa_window_size=8,
        csa2_candidate_source_layer=4 if candidates else None,
        csa2_candidate_topk_blocks=4 if candidates else 0,
        csa2_candidate_block_size=8 if candidates else 0,
        dsa_kernel_backend="cudnn",
        apply_rope_fusion=True,
        context_parallel_size=cp_size,
        attention_cp_layout="contiguous",
        linear_cp_layout="contiguous",
    )
    modules = CompressedSparseAttentionSubmodules(
        compressor=partial(
            CSA2Compressor,
            submodules=CompressorSubmodules(linear_wkv=Linear, linear_wgate=Linear, norm=Norm),
        ),
        indexer=partial(
            CSA2Indexer,
            submodules=CSA2IndexerSubmodules(
                linear_wq_b=Linear, linear_wk=Linear, k_norm=Norm, linear_weights_proj=Linear
            ),
        ),
    )
    rope = RotaryEmbedding(64, rotary_percent=1.0, cp_group=groups.cp)
    layers = (
        torch.nn.ModuleList(
            [
                CompressedSparseAttention2(
                    cfg, modules, i + 1, AttnMaskType.causal, "self", groups, rotary_pos_emb=rope
                )
                for i in range(len(_RATIOS))
            ]
        )
        .cuda()
        .bfloat16()
    )
    # Attention sinks are FP32 in the real module, including BF16 training.
    for layer in layers:
        layer.attn_sink.data = layer.attn_sink.data.float()
    return layers, rope


def _packed_params(logical, physical, max_seqlen, cp_group=None):
    def prefix(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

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


def _stack_case(monkeypatch, *, ratio, precision, candidates, cudnn_loss, output_rope, cp=None):
    """Build the stack and return ``run(sync=True)``: one forward and backward with a fresh
    CSA2State, returning forward tensors (outputs, losses, selections), gradients, the recorded
    attention kernel inputs and the compactify and assert counts.

    Packed input of two sequences (113 and 114 valid tokens in 128 rows each; with ``cp``, 180
    and 312 valid tokens in 192 and 320 rows, the second one crossing the CP cut), H64 D512
    attention with a window of 8, H32 D128 indexer with Top-K 32, Reindex chunks of 48 rows.
    """
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the fused CSA2 kernels and cuDNN's deterministic backward need an SM10x GPU")
    pytest.importorskip("cudnn")
    pytest.importorskip("flash_mla.cuda")
    monkeypatch.setattr(csa2_indexer, "_CUDNN_INDEXER_LOSS", cudnn_loss)
    monkeypatch.setattr(csa2_indexer, "_QUERY_CHUNK_SIZE", 48)
    losses = []
    monkeypatch.setattr(
        DSAIndexerLossLoggingHelper,
        "save_loss_to_tracker",
        lambda **kwargs: losses.append(kwargs["loss"].detach().clone()),
    )
    dsa, calls, counts = _instrument(monkeypatch)
    seeded()
    if cp is None:
        g = Group()
        groups = ProcessGroupCollection(tp=g, cp=g)
        # Logical prefixes: 113 and 114 valid tokens. [0, 113, 242] gave the second sequence
        # 129 > 128 rows, against the layout's contract; its compact Top-K segment then ran one
        # row past Q, and the MXFP8 scale packing read past its source (compute-sanitizer).
        packed = _packed_params([0, 113, 227], [0, 128, 256], 128)
        rows, total = slice(0, 256), 256
    else:
        groups = cp
        packed = _packed_params([0, 180, 492], [0, 192, 512], 320, cp_group=groups.cp)
        rank, total = groups.cp.rank(), 512
        rows = slice(rank * 256, (rank + 1) * 256)
    layers, rope = _build_stack(ratio, precision, candidates, groups, 1 if cp is None else 2)
    shapes = ((total, 64, 512), (total, 1, 512), (total, 1, 16), (total, 1, 128))
    inputs = [
        tuple(torch.randn(shape, device="cuda", dtype=torch.bfloat16)[rows] for shape in shapes)
        for _ in layers
    ]
    out_rope = None
    if output_rope:
        from megatron.core.ops.attention.csa.output_rope import OutputRopeParams

        cos, sin = rope.get_cached_cos_sin(
            packed.max_seqlen_q, dtype=torch.bfloat16, packed_seq=True, mscale=1.0
        )
        out_rope = OutputRopeParams(cos, sin, 448, 64, packed.cu_seqlens_q_padded)

    def run(sync=True):
        losses.clear()
        calls.clear()
        dsa.compactify_calls = counts["assert"] = 0
        layers.zero_grad(set_to_none=True)
        state, outputs, leaves, selections = CSA2State(), [], [], []
        for layer, values in zip(layers, inputs):
            q, kv, x, qr = [v.detach().clone().requires_grad_() for v in values]
            leaves.extend((q, kv, x, qr))
            boundary = {}
            if cp is not None:
                with torch.no_grad():
                    boundary = {
                        name: cp_utils.exchange_cp_boundary_hidden(
                            value, layer.compress_ratio, 8, groups.cp
                        ).requires_grad_()
                        for name, value in (("boundary_hidden", x), ("boundary_kv", kv))
                    }
                leaves.extend(boundary.values())
            outputs.append(
                layer(
                    q,
                    kv,
                    kv,
                    None,
                    packed_seq_params=packed,
                    x=x,
                    qr=qr,
                    csa2_state=state,
                    out_rope=out_rope,
                    **boundary,
                )
            )
            if layer.is_index_source:
                selections.append(state.global_indices.clone())
        sum(y.float().square().mean() for y in outputs).backward()
        if sync:
            torch.cuda.synchronize()
        grads = {n: p.grad.clone() for n, p in layers.named_parameters() if p.grad is not None}
        for index, leaf in enumerate(leaves):
            if leaf.grad is not None:
                grads[f"input {index}"] = leaf.grad.clone()
        assert len(losses) == len(_INDEX_SOURCES), "each Full/Reindex layer reports a loss"
        forward = [y.detach().clone() for y in outputs] + list(losses) + selections
        recorded = [(kind, pointer, tensors) for kind, pointer, tensors in calls]
        return forward, grads, recorded, dsa.compactify_calls, counts["assert"]

    return run


def _stack_off_vs_on(monkeypatch, *, output_rope, cudnn_loss, **case):
    """Run the stack with each switch setting and compare with the default (section comment)."""
    run = _stack_case(monkeypatch, output_rope=output_rope, cudnn_loss=cudnn_loss, **case)
    results = {}
    for name in ("off", "off again", "indices", "kv", "both"):
        _set_switches(monkeypatch, name.split()[0])
        results[name] = run()
    reference = results["off"]
    for selected in reference[0][len(_RATIOS) + len(_INDEX_SOURCES) :]:
        assert bool((selected >= 0).any()), "degenerate test: nothing selected"
    # Gradients that unordered atomics outside the attention kernels change run to run with the
    # switches fixed get a tolerance: the Triton indexer loss adds the shared indexer dK with
    # relaxed atomics, which feed the K projection and norm weights. The kernel inputs recorded
    # below are bit-identical either way.
    unstable = {
        name
        for name, grad in reference[1].items()
        if not bytes_equal(grad, results["off again"][1][name])
        or (not cudnn_loss and ("indexer.linear_wk" in name or "indexer.k_norm" in name))
    }
    print(f"gradients not reproducible with the switches fixed: {sorted(unstable)}")
    _assert_same_gradients(results, reference, unstable)
    # Reuse layers skip their compaction and padding-row list, SWA layers the attention
    # wrapper's second compaction.
    reuse_layers = sum(1 for i, r in enumerate(_RATIOS) if r and i not in _INDEX_SOURCES)
    swa_layers = _RATIOS.count(0)
    for name in ("indices", "kv", "both"):
        forward, grads, recorded, compactify, asserts = results[name]
        assert len(forward) == len(reference[0])
        for index, (got, want) in enumerate(zip(forward, reference[0])):
            assert bytes_equal(got, want), f"{name}: forward tensor {index}"
        assert [c[0] for c in recorded] == [c[0] for c in reference[2]], name
        for index, (got, want) in enumerate(zip(recorded, reference[2])):
            for position, (a, b) in enumerate(zip(got[2], want[2])):
                same = (a is None and b is None) or bytes_equal(a, b)
                assert same, f"{name}: kernel call {index} ({got[0]}) input {position}"
        if SWITCHES[name][0]:
            assert compactify == reference[3] - reuse_layers - swa_layers, name
            # The layout's list is built once instead of per layer (twice per layer without
            # output RoPE: query/key and output), and Reuse layers build no attention list.
            per_layer = 1 if output_rope else 2
            assert asserts == reference[4] - (len(_RATIOS) * per_layer - 1) - reuse_layers, name
        else:
            assert (compactify, asserts) == (reference[3], reference[4]), name
        if SWITCHES[name][1]:
            # Every consumer of one KV source reads the same buffer (one forward call per layer).
            forward_calls = [c for c in recorded if c[0] == "fwd"]
            assert len(forward_calls) == len(_RATIOS)
            for first, last in zip(_KV_SOURCES, _KV_SOURCES[1:] + [len(_RATIOS)]):
                pointers = {forward_calls[i][1] for i in range(first, last) if _RATIOS[i]}
                assert len(pointers) == 1, (name, first, pointers)


def _assert_same_gradients(results, reference, unstable):
    """Every result's gradients equal the reference's: bit for bit, or within the tolerance of
    the unordered atomics for the ``unstable`` ones."""
    for name, result in results.items():
        grads = result[1]
        assert grads.keys() == reference[1].keys(), name
        for key, want in reference[1].items():
            if key in unstable:
                error = (grads[key].float() - want.float()).norm() / want.float().norm()
                assert error < 1e-2, f"{name}: gradient {key}"
            else:
                assert bytes_equal(grads[key], want), f"{name}: gradient {key}"


@pytest.mark.parametrize(
    "ratio,precision,candidates,cudnn_loss,output_rope",
    [
        (2, "mxfp8", False, True, True),  # measured r2 Full layers: compact Top-K, cuDNN loss
        (1, "mxfp8", True, True, True),  # measured r1 candidate source and Reindex layers
        (2, "mxfp8", True, False, False),  # Triton loss, no output RoPE
        (1, "bf16", False, False, False),
    ],
    ids=["r2-mxfp8-cudnn-rope", "r1-mxfp8-reindex-cudnn-rope", "r2-reindex-triton", "r1-bf16"],
)
def test_thd_stack_bit_identical(
    monkeypatch, ratio, precision, candidates, cudnn_loss, output_rope
):
    """CompressedSparseAttention2 end to end on packed input with the real kernels."""
    _stack_off_vs_on(
        monkeypatch,
        ratio=ratio,
        precision=precision,
        candidates=candidates,
        cudnn_loss=cudnn_loss,
        output_rope=output_rope,
    )


@pytest.mark.parametrize("ratio", [1, 2])
def test_thd_cp2_stack_bit_identical(monkeypatch, ratio):
    """The same through the CP path (left KV halo, all-gathered shared K) on two ranks."""
    if Utils.world_size < 2:
        pytest.skip("requires 2 ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        _stack_off_vs_on(
            monkeypatch,
            ratio=ratio,
            precision="mxfp8",
            candidates=ratio == 1,
            cudnn_loss=True,
            output_rope=True,
            cp=groups,
        )
    finally:
        Utils.destroy_model_parallel()


def test_thd_stack_with_both_switches_captures_in_one_cuda_graph(monkeypatch):
    """With both switches, the whole stack's forward and backward capture in one CUDA graph, as
    with ``--cuda-graph-impl full_iteration`` (no host synchronization, no data-dependent shapes),
    and its replays reproduce the eager run: the cached indices, padding-row lists and KV buffer
    are built and reused inside the graph."""
    run = _stack_case(
        monkeypatch, ratio=1, precision="mxfp8", candidates=True, cudnn_loss=True, output_rope=True
    )
    # A device scale: the indexer-loss backward would copy a host scale inside the capture.
    monkeypatch.setattr(
        DSAIndexerLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0, device="cuda")
    )
    _set_switches(monkeypatch, "both")
    eager, eager_again = run(), run()
    unstable = {name for name, g in eager[1].items() if not bytes_equal(g, eager_again[1][name])}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        captured = run(sync=False)
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        for index, (got, want) in enumerate(zip(captured[0], eager[0])):
            assert bytes_equal(got, want), f"replay: forward tensor {index}"
        _assert_same_gradients({"replay": captured}, eager, unstable)
    assert captured[3:] == eager[3:], "the capture launches the same compactify and asserts"


# ---- MCORE_CSA2_FUSED_PAD_MASK against the default path -----------------------------------------
#
# The switch (thd_utils.FUSED_PAD_MASK, imported by name into csa2, packed_sparse_attention and
# csa2_indexer; set by monkeypatching all four) runs CSA2's THD padding-row writes as one Triton
# launch each (megatron.core.ops.attention.csa.padding_rows): the padding-row lists, the zeroing
# of query/key, of the attention output and of the backward's q/dO/LSE with its save and restore,
# the gradient hooks, and the masked copies of x, qr and the CP boundary KV. It also skips the
# masked copies of x and qr in SWA and Reuse layers, which never read them. The stacks above
# (Full, Reindex, SWA, Reuse; CP 1 and 2) with MCORE_CSA2_REUSE_INDICES and MCORE_CSA2_SHARED_KV
# off and on, eager and captured in one CUDA graph, must hand every FlashMLA forward and cuDNN
# backward call bit-identical inputs and give bit-identical outputs, losses, selections and
# gradients, with the same compactify and assert counts. The kernels themselves are compared
# with the ATen ops in tests/unit_tests/determinism/kernels/test_csa_padding_rows.py.


def _set_fused(monkeypatch, on):
    for module in (csa2, thd_utils, packed_sparse_attention, csa2_indexer):
        monkeypatch.setattr(module, "FUSED_PAD_MASK", on)


def _count_masked_copies(monkeypatch):
    """Count the tensors CSA2 masks out of place through the fused path."""
    counts = {"copies": 0}
    mask = csa2.mask_padding_rows

    def counting(tensor, valid_rows):
        counts["copies"] += 1
        return mask(tensor, valid_rows)

    monkeypatch.setattr(csa2, "mask_padding_rows", counting)
    return counts


def _stack_fused_off_vs_on(monkeypatch, *, switches, output_rope, cudnn_loss, cp=None, **case):
    """Run the stack with FUSED_PAD_MASK off and on (the other switches as ``switches``) and
    compare the on runs with the off run bit for bit."""
    run = _stack_case(monkeypatch, output_rope=output_rope, cudnn_loss=cudnn_loss, cp=cp, **case)
    _set_switches(monkeypatch, switches)
    copies = _count_masked_copies(monkeypatch)
    results = {}
    for name in ("off", "off again", "on", "on again"):
        _set_fused(monkeypatch, name.startswith("on"))
        copies["copies"] = 0
        results[name] = run() + (copies["copies"],)
    reference = results["off"]
    for selected in reference[0][len(_RATIOS) + len(_INDEX_SOURCES) :]:
        assert bool((selected >= 0).any()), "degenerate test: nothing selected"
    unstable = {
        name
        for name, grad in reference[1].items()
        if not bytes_equal(grad, results["off again"][1][name])
        or (not cudnn_loss and ("indexer.linear_wk" in name or "indexer.k_norm" in name))
    }
    print(f"gradients not reproducible with the switches fixed: {sorted(unstable)}")
    _assert_same_gradients(results, reference, unstable)
    assert reference[5] == 0, "the default path masks x, qr and the boundary KV with masked_fill"
    for name in ("on", "on again"):
        forward, grads, recorded, compactify, asserts, masked = results[name]
        assert len(forward) == len(reference[0])
        for index, (got, want) in enumerate(zip(forward, reference[0])):
            assert bytes_equal(got, want), f"{name}: forward tensor {index}"
        assert [c[0] for c in recorded] == [c[0] for c in reference[2]], name
        for index, (got, want) in enumerate(zip(recorded, reference[2])):
            for position, (a, b) in enumerate(zip(got[2], want[2])):
                same = (a is None and b is None) or bytes_equal(a, b)
                assert same, f"{name}: kernel call {index} ({got[0]}) input {position}"
        assert (compactify, asserts) == (reference[3], reference[4]), name
        # x and qr in the Full and Reindex layers only, and each layer's CP boundary KV.
        assert masked == 2 * len(_INDEX_SOURCES) + (len(_RATIOS) if cp is not None else 0), name


@pytest.mark.parametrize("switches", ["off", "indices", "both"])
@pytest.mark.parametrize(
    "ratio,precision,candidates,cudnn_loss,output_rope",
    [
        (2, "mxfp8", False, True, True),
        (1, "mxfp8", True, True, True),
        (2, "mxfp8", True, False, False),
        (1, "bf16", False, False, False),
    ],
    ids=["r2-mxfp8-cudnn-rope", "r1-mxfp8-reindex-cudnn-rope", "r2-reindex-triton", "r1-bf16"],
)
def test_thd_stack_fused_pad_mask_bit_identical(
    monkeypatch, ratio, precision, candidates, cudnn_loss, output_rope, switches
):
    """The CSA2 stack on packed input with padding rows, FUSED_PAD_MASK off vs on."""
    _stack_fused_off_vs_on(
        monkeypatch,
        switches=switches,
        ratio=ratio,
        precision=precision,
        candidates=candidates,
        cudnn_loss=cudnn_loss,
        output_rope=output_rope,
    )


@pytest.mark.parametrize("switches", ["off", "both"])
@pytest.mark.parametrize("ratio", [1, 2])
def test_thd_cp2_stack_fused_pad_mask_bit_identical(monkeypatch, ratio, switches):
    """The same through the CP path on two ranks: masked boundary KV halos (all padding on the
    first rank), a sequence crossing the CP cut, all-gathered shared K."""
    if Utils.world_size < 2:
        pytest.skip("requires 2 ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        _stack_fused_off_vs_on(
            monkeypatch,
            switches=switches,
            ratio=ratio,
            precision="mxfp8",
            candidates=ratio == 1,
            cudnn_loss=True,
            output_rope=True,
            cp=groups,
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("switches", ["off", "both"])
def test_thd_stack_fused_pad_mask_captures_in_one_cuda_graph(monkeypatch, switches):
    """With FUSED_PAD_MASK, the whole stack's forward and backward capture in one CUDA graph
    (static launch shapes, no host synchronization) and its replays reproduce the eager run with
    the switch off bit for bit."""
    run = _stack_case(
        monkeypatch, ratio=1, precision="mxfp8", candidates=True, cudnn_loss=True, output_rope=True
    )
    # A device scale: the indexer-loss backward would copy a host scale inside the capture.
    monkeypatch.setattr(
        DSAIndexerLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0, device="cuda")
    )
    _set_switches(monkeypatch, switches)
    _set_fused(monkeypatch, False)
    default, default_again = run(), run()
    unstable = {
        name for name, g in default[1].items() if not bytes_equal(g, default_again[1][name])
    }
    _set_fused(monkeypatch, True)
    eager = run()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        captured = run(sync=False)
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        for index, (got, want) in enumerate(zip(captured[0], default[0])):
            assert bytes_equal(got, want), f"replay: forward tensor {index}"
        _assert_same_gradients({"replay": captured, "eager": eager}, default, unstable)
    assert captured[3:] == default[3:], "the capture launches the same compactify and asserts"


# Shared-state ownership and delayed restoration.


def _proxy_config(*, enabled=True):
    return SimpleNamespace(
        num_layers=80,
        csa_compress_ratios=[0 if layer < 4 or layer % 2 else 2 for layer in range(80)],
        csa2_kv_source_layers=[4, 16, 28, 40],
        csa2_index_source_layers=[4, 16, 28, 40, 48, 56, 64, 72],
        csa2_candidate_source_layer=40,
        dsv41_pipeline_cp_sharding=enabled,
    )


class TestCSA2SharedStatePlan(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(shared_state, "CSA2-owned shared-state planning is not implemented")

    def plan(self, start, end, *, cp_size=4, enabled=True):
        return shared_state.CSA2SharedStatePlan(
            _proxy_config(enabled=enabled), cp_size, stage_start=start, stage_end=end
        )

    def test_pure_forward_indexer_k_never_restores(self):
        for start, end in ((50, 56), (66, 70)):
            plan = self.plan(start, end)
            for boundary in range(start, end + 1):
                with self.subTest(stage=(start, end), boundary=boundary):
                    self.assertTrue(plan.is_sharded("indexer_k", boundary))
                    self.assertEqual(plan.tensor_shape("indexer_k", boundary, (9, 1, 3)), (3, 1, 3))
            self.assertFalse(any(plan.needs_gather("indexer_k", i) for i in range(start, end)))
            self.assertFalse(any(plan.needs_scatter("indexer_k", i) for i in range(start, end)))

    def test_kv_stays_full_only_between_first_and_last_local_consumers(self):
        plan = self.plan(50, 56)
        actual = [plan.is_sharded("global_kv", boundary) for boundary in range(50, 57)]
        self.assertEqual(actual, [True, False, False, False, False, True, True])
        self.assertEqual([i for i in range(50, 56) if plan.needs_gather("global_kv", i)], [50])
        self.assertEqual([i for i in range(50, 56) if plan.needs_scatter("global_kv", i)], [54])

    def test_delayed_indexer_restoration_occurs_at_reindex_not_earlier_reuse(self):
        plan = self.plan(44, 50)
        self.assertEqual([i for i in range(44, 50) if plan.needs_gather("indexer_k", i)], [48])
        self.assertEqual([i for i in range(44, 50) if plan.needs_scatter("indexer_k", i)], [48])
        self.assertTrue(all(plan.is_sharded("indexer_k", i) for i in range(44, 51)))
        self.assertEqual([i for i in range(44, 50) if plan.needs_gather("global_kv", i)], [44])
        self.assertEqual([i for i in range(44, 50) if plan.needs_scatter("global_kv", i)], [48])

    def test_source_replacement_does_not_restore_retired_owner_or_new_local_owner(self):
        plan = self.plan(26, 34)
        self.assertTrue(plan.needs_gather("global_kv", 26))
        self.assertFalse(plan.needs_scatter("global_kv", 26))
        self.assertFalse(plan.needs_gather("global_kv", 28))
        self.assertFalse(plan.needs_gather("indexer_k", 28))
        self.assertFalse(plan.is_sharded("global_kv", 29))
        self.assertTrue(plan.needs_scatter("global_kv", 32))
        self.assertTrue(plan.is_sharded("global_kv", 33))

    def test_full_source_exports_a_shard_after_its_last_local_use(self):
        plan = self.plan(40, 44)
        self.assertFalse(plan.needs_gather("global_kv", 40))
        self.assertFalse(plan.needs_gather("indexer_k", 40))
        self.assertTrue(plan.needs_scatter("indexer_k", 40))
        self.assertFalse(plan.is_sharded("global_kv", 41))
        self.assertTrue(plan.is_sharded("indexer_k", 41))
        self.assertTrue(plan.needs_scatter("global_kv", 42))

    def test_dead_shared_fields_are_not_scattered(self):
        plan = self.plan(70, 80)
        self.assertFalse(plan.needs_scatter("indexer_k", 72))
        self.assertFalse(plan.needs_scatter("global_kv", 78))

    def test_cp1_disabled_and_nonshared_fields_preserve_full_shape(self):
        for cp, enabled in ((1, True), (4, False)):
            plan = self.plan(50, 56, cp_size=cp, enabled=enabled)
            for key in ("global_kv", "indexer_k", "global_indices"):
                self.assertFalse(plan.is_sharded(key, 50))
                self.assertEqual(plan.tensor_shape(key, 50, (9, 1, 3)), (9, 1, 3))
                self.assertFalse(plan.needs_gather(key, 50))
                self.assertFalse(plan.needs_scatter(key, 54))
        plan = self.plan(50, 56)
        self.assertFalse(plan.is_sharded("global_indices", 50))
        self.assertEqual(plan.tensor_shape("global_indices", 50, (9, 3)), (9, 3))

    def test_small_capacity_layout_does_not_depend_on_shape_inequality(self):
        plan = self.plan(50, 56)
        self.assertTrue(plan.is_sharded("global_kv", 50))
        self.assertFalse(plan.is_sharded("global_kv", 51))
        self.assertEqual(plan.tensor_shape("global_kv", 50, (1, 1, 3)), (1, 1, 3))
        self.assertEqual(plan.tensor_shape("global_kv", 51, (1, 1, 3)), (1, 1, 3))

    def test_window_only_attention_does_not_capture_relayed_csa_fields(self):
        plan = self.plan(0, 80)
        self.assertTrue(callable(getattr(plan, "attention_fields", None)))
        for layer in (0, 2, 5, 41):
            with self.subTest(layer=layer):
                self.assertEqual(plan.attention_fields(layer), frozenset())

    def test_compressed_attention_captures_only_its_actual_shared_fields(self):
        plan = self.plan(0, 80)
        self.assertTrue(callable(getattr(plan, "attention_fields", None)))
        for layer, expected in (
            (4, {"global_kv", "global_indices", "indexer_k", "indexer_loss"}),
            (16, {"global_kv", "global_indices", "indexer_k", "indexer_loss"}),
            (28, {"global_kv", "global_indices", "indexer_k", "indexer_loss"}),
            (6, {"global_kv", "global_indices"}),
            (38, {"global_kv", "global_indices"}),
        ):
            with self.subTest(layer=layer):
                actual = plan.attention_fields(layer)
                self.assertIsInstance(actual, frozenset)
                self.assertEqual(actual, expected)

    def test_candidate_fields_are_captured_by_the_source_and_reindex_only(self):
        plan = self.plan(0, 80)
        self.assertTrue(callable(getattr(plan, "attention_fields", None)))
        indexer_fields = frozenset(
            (
                "global_kv",
                "global_indices",
                "indexer_k",
                "indexer_loss",
                "candidate_ids",
                "candidate_counts",
            )
        )
        for layer, expected in (
            (40, indexer_fields),
            (42, frozenset(("global_kv", "global_indices"))),
            (48, indexer_fields),
            (56, indexer_fields),
            (64, indexer_fields),
            (72, indexer_fields),
            (74, frozenset(("global_kv", "global_indices"))),
        ):
            with self.subTest(layer=layer):
                self.assertEqual(plan.attention_fields(layer), expected)

    def test_attention_consumption_is_independent_of_cp_representation(self):
        for cp, enabled in ((1, True), (4, False), (4, True)):
            plan = self.plan(44, 50, cp_size=cp, enabled=enabled)
            self.assertTrue(callable(getattr(plan, "attention_fields", None)))
            with self.subTest(cp=cp, enabled=enabled):
                self.assertEqual(
                    plan.attention_fields(44), frozenset(("global_kv", "global_indices"))
                )
                self.assertEqual(
                    plan.attention_fields(48),
                    frozenset(
                        (
                            "global_kv",
                            "global_indices",
                            "indexer_k",
                            "indexer_loss",
                            "candidate_ids",
                            "candidate_counts",
                        )
                    ),
                )

    def test_disabled_candidates_are_not_captured_by_later_reindex_layers(self):
        config = _proxy_config()
        config.csa2_candidate_source_layer = None
        plan = shared_state.CSA2SharedStatePlan(config, 4)
        self.assertTrue(callable(getattr(plan, "attention_fields", None)))
        self.assertEqual(
            plan.attention_fields(48),
            frozenset(("global_kv", "global_indices", "indexer_k", "indexer_loss")),
        )

    def test_scatter_drops_the_shared_kv_buffer(self):
        """MCORE_CSA2_SHARED_KV's [local; global] buffer (CSA2State.shared_kv_buffer) goes with
        the full KV at its last local consumer's scatter: the state carries only the shard on."""
        group = SimpleNamespace(size=lambda: 4, rank=lambda: 1)  # all the scatter asks for
        state = CSA2State()
        state.shared_state_plan = self.plan(40, 44)
        state.global_kv = torch.arange(24.0).view(8, 1, 3)
        state.global_kv_flat = state.global_kv.view(8, 3)
        state.fused_kv_buffer = torch.zeros(12, 3)
        state.fused_kv_buffer_source = state.global_kv_flat
        state.finish_shared_tensors(41, group)  # a window-only layer: nothing moves
        self.assertIs(state.fused_kv_buffer_source, state.global_kv_flat)
        self.assertEqual(state.shared_state_sharded_fields, frozenset())
        state.finish_shared_tensors(42, group)  # the full KV's last local consumer
        self.assertIsNone(state.fused_kv_buffer)
        self.assertIsNone(state.fused_kv_buffer_source)
        self.assertIsNone(state.global_kv_flat)
        self.assertEqual(state.shared_state_sharded_fields, frozenset({"global_kv"}))
        self.assertTrue(torch.equal(state.global_kv, torch.arange(6.0, 12.0).view(2, 1, 3)))


class TestCSA2DelayedRestoration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.owns_group = False
        if not dist.is_initialized():
            if int(os.environ.get("WORLD_SIZE", "1")) != 4:
                raise unittest.SkipTest("Run distributed cases under four-rank torchrun")
            dist.init_process_group("gloo", timeout=timedelta(seconds=45))
            cls.owns_group = True
        if dist.get_world_size() != 4:
            raise unittest.SkipTest("These fixtures require four ranks")
        cls.group = (
            dist.group.WORLD
            if dist.get_backend() == "gloo"
            else dist.new_group(ranks=list(range(4)), backend="gloo")
        )
        cls.rank = cls.group.rank()

    @classmethod
    def tearDownClass(cls):
        if cls.group is not dist.group.WORLD:
            dist.destroy_process_group(cls.group)
        if cls.owns_group:
            dist.destroy_process_group()

    def setUp(self):
        self.assertIsNotNone(shared_state, "CSA2-owned shared-state helpers are not implemented")

    def test_two_pure_relay_chunks_preserve_shard_until_actual_consumer(self):
        shard = torch.tensor([[self.rank + 1.0]], requires_grad=True)
        for start, end in ((50, 56), (66, 70)):
            plan = shared_state.CSA2SharedStatePlan(_proxy_config(), 4, start, end)
            for layer in range(start, end):
                # A nonconsumer has no reason to create a new tensor or an autograd edge.
                self.assertFalse(plan.needs_gather("indexer_k", layer))
                self.assertFalse(plan.needs_scatter("indexer_k", layer))
        consumer = shared_state.CSA2SharedStatePlan(_proxy_config(), 4, 70, 74)
        self.assertTrue(consumer.needs_gather("indexer_k", 72))
        full = shared_state.gather_shared_state(shard, (4, 1), self.group)
        torch.testing.assert_close(full, torch.tensor([[1.0], [2.0], [3.0], [4.0]]))
        ((self.rank + 1) * full.square().sum()).backward()
        torch.testing.assert_close(shard.grad, 20 * shard.detach())

    def test_one_restore_sums_multiple_local_consumers_and_downstream_once(self):
        shard = torch.tensor([[self.rank + 1.0]], dtype=torch.float64, requires_grad=True)
        first_chunk = shared_state.gather_shared_state(shard, (4, 1), self.group)
        first_loss = (self.rank + 1) * first_chunk.sum()
        second_loss = 2 * (self.rank + 1) * first_chunk.sum()
        forwarded = shared_state.scatter_shared_state(first_chunk, self.group)
        next_chunk = shared_state.gather_shared_state(forwarded, (4, 1), self.group)
        third_loss = 3 * (self.rank + 1) * next_chunk.sum()
        (first_loss + second_loss + third_loss).backward()
        torch.testing.assert_close(shard.grad, torch.tensor([[60.0]], dtype=torch.float64))

    def test_padded_restore_and_export_do_not_give_padding_rows_a_gradient(self):
        shard = torch.tensor([[self.rank + 1.0]], dtype=torch.float64, requires_grad=True)
        full = shared_state.gather_shared_state(shard, (3, 1), self.group)
        exported = shared_state.scatter_shared_state(full, self.group)
        (full.square().sum() + exported.sum()).backward()
        expected = 8 * (self.rank + 1.0) + 1 if self.rank < 3 else 0
        torch.testing.assert_close(shard.grad, torch.tensor([[expected]], dtype=torch.float64))


@unittest.skipUnless(
    os.environ.get("V41_TEST_CUDA_GRAPH") == "1" and torch.cuda.is_available(),
    "Set V41_TEST_CUDA_GRAPH=1 under four-GPU torchrun for NCCL capture/replay",
)
class TestCSA2ConsumerGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if int(os.environ.get("WORLD_SIZE", "1")) != 4:
            raise unittest.SkipTest("Capture fixtures require four GPU ranks")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        cls.owns_group = not dist.is_initialized()
        if cls.owns_group:
            dist.init_process_group("nccl", timeout=timedelta(seconds=90))
        cls.group = (
            dist.group.WORLD
            if dist.get_backend() == "nccl"
            else dist.new_group(ranks=list(range(4)), backend="nccl")
        )
        cls.rank = cls.group.rank()

    @classmethod
    def tearDownClass(cls):
        torch.cuda.synchronize()
        if cls.group is not dist.group.WORLD:
            dist.destroy_process_group(cls.group)
        if cls.owns_group:
            dist.destroy_process_group()

    def test_gather_consume_export_and_reduce_scatter_replay_with_fresh_inputs(self):
        group, rank = self.group, self.rank

        class Consumer(torch.nn.Module):
            def forward(self, hidden, shard):
                full = shared_state.gather_shared_state(shard, (4, 1), group)
                output = hidden + (rank + 1) * full.square().sum()
                return output, shared_state.scatter_shared_state(full, group)

        sample_hidden = torch.ones(1, device="cuda", requires_grad=True)
        sample_shard = torch.ones((1, 1), device="cuda", requires_grad=True)
        captured = torch.cuda.make_graphed_callables(
            Consumer(), (sample_hidden, sample_shard), num_warmup_iters=3
        )
        for multiplier in (1.0, 2.0):
            hidden = torch.tensor([2.0], device="cuda", requires_grad=True)
            shard = torch.tensor([[multiplier * (rank + 1)]], device="cuda", requires_grad=True)
            output, exported = captured(hidden, shard)
            (output.sum() + 0.5 * exported.sum()).backward()
            torch.testing.assert_close(
                output, output.new_tensor([2 + (rank + 1) * 30 * multiplier**2])
            )
            torch.testing.assert_close(exported, shard)
            torch.testing.assert_close(hidden.grad, torch.ones_like(hidden))
            torch.testing.assert_close(shard.grad, 20 * shard.detach() + 0.5)
        del captured
        torch.cuda.synchronize()


# Shared-state wire shapes and distributed gradient propagation.


class TestPipelineStateShape(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(shared_state, "The CP wire-state helper is not implemented")

    def test_shard_capacity_uses_ceiling_without_changing_other_dimensions(self):
        for shape, cp, expected in [
            ((3, 2), 4, (1, 2)),
            ((9, 1, 3), 4, (3, 1, 3)),
            ((8, 2), 4, (2, 2)),
            ((0, 2), 4, (0, 2)),
            ((3, 0), 4, (1, 0)),
            ((3, 2), 1, (3, 2)),
        ]:
            with self.subTest(shape=shape, cp=cp):
                self.assertEqual(shared_state.shared_state_shard_shape(shape, cp), expected)

    def test_rejects_geometry_without_a_valid_canonical_row_axis(self):
        for shape, cp in [((), 4), ((-1, 2), 4), ((3, -1), 4), ((3, 2), 0)]:
            with self.subTest(shape=shape, cp=cp):
                with self.assertRaises(ValueError):
                    shared_state.shared_state_shard_shape(shape, cp)

    def test_cp1_preserves_tensor_identity_and_autograd(self):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        self.assertIs(shared_state.scatter_shared_state(x, None), x)
        self.assertIs(shared_state.gather_shared_state(x, x.shape, None), x)
        shared_state.gather_shared_state(x, x.shape, None).sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_gather_rejects_a_shard_inconsistent_with_the_full_shape(self):
        with self.assertRaises(ValueError):
            shared_state.gather_shared_state(torch.zeros(3, 2), (2, 2), None)


class _ReferenceSourceGather(torch.autograd.Function):
    """Original owner CP gather, independently differentiated by all-reduce + slice."""

    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        ctx.rows = tensor.shape[0]
        parts = [torch.empty_like(tensor) for _ in range(group.size())]
        dist.all_gather(parts, tensor.contiguous(), group=group)
        return torch.cat(parts, dim=0)

    @staticmethod
    def backward(ctx, gradient):
        summed = gradient.contiguous().clone()
        dist.all_reduce(summed, op=dist.ReduceOp.SUM, group=ctx.group)
        return summed.narrow(0, ctx.group.rank() * ctx.rows, ctx.rows).contiguous(), None


class TestPipelineStateDistributed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.owns_group = False
        if not dist.is_initialized():
            if int(os.environ.get("WORLD_SIZE", "1")) != 4:
                raise unittest.SkipTest("Run distributed cases under four-rank torchrun")
            dist.init_process_group("gloo", timeout=timedelta(seconds=45))
            cls.owns_group = True
        if dist.get_world_size() != 4:
            raise unittest.SkipTest("These hand-checked fixtures require four ranks")
        cls.group = (
            dist.group.WORLD
            if dist.get_backend() == "gloo"
            else dist.new_group(ranks=list(range(4)), backend="gloo")
        )
        cls.rank = cls.group.rank()

    @classmethod
    def tearDownClass(cls):
        if cls.group is not dist.group.WORLD:
            dist.destroy_process_group(cls.group)
        if cls.owns_group:
            dist.destroy_process_group()

    def setUp(self):
        self.assertIsNotNone(shared_state, "The CP wire-state helper is not implemented")

    def test_scatter_backward_zero_fills_other_rows_without_cp_gather(self):
        full = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)
        shard = shared_state.scatter_shared_state(full, self.group)
        expected = [[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]], [[0.0, 0.0]]]
        torch.testing.assert_close(shard, torch.tensor(expected[self.rank]))
        ((self.rank + 1) * shard.sum()).backward()
        expected_grad = torch.zeros(3, 2)
        if self.rank < 3:
            expected_grad[self.rank] = self.rank + 1
        torch.testing.assert_close(full.grad, expected_grad)

    def test_gather_trims_padding_and_sums_rank_specific_consumer_gradients(self):
        for dtype in (torch.float64, torch.bfloat16):
            with self.subTest(dtype=dtype):
                local = torch.tensor(
                    [[[1, 2]], [[3, 4]], [[5, 6]], [[99, 99]]][self.rank],
                    dtype=dtype,
                    requires_grad=True,
                )
                full = shared_state.gather_shared_state(local, (3, 2), self.group)
                torch.testing.assert_close(
                    full, torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=dtype), rtol=0, atol=0
                )
                ((self.rank + 1) * full.sum()).backward()
                expected = [[10, 10]] if self.rank < 3 else [[0, 0]]
                torch.testing.assert_close(local.grad, torch.tensor(expected, dtype=dtype))

    def test_original_cp_owner_receives_local_and_two_downstream_contributions_once(self):
        source_values = torch.arange(1, 17, dtype=torch.float64).reshape(8, 2)
        source = source_values[self.rank * 2 : self.rank * 2 + 2].clone().requires_grad_()
        full = _ReferenceSourceGather.apply(source, self.group)[:7]
        downstream_a = shared_state.gather_shared_state(
            shared_state.scatter_shared_state(full, self.group), (7, 2), self.group
        )
        downstream_b = shared_state.gather_shared_state(
            shared_state.scatter_shared_state(full, self.group), (7, 2), self.group
        )
        local_loss = (self.rank + 1) * full.sum()
        loss = local_loss + 2 * (self.rank + 1) * downstream_a.sum()
        loss = loss + 3 * (self.rank + 1) * downstream_b.sum()
        self.assertEqual(loss.item(), 630 * (self.rank + 1))
        loss.backward()
        expected = torch.full((2, 2), 60.0, dtype=torch.float64)
        if self.rank == 3:
            expected[1] = 0
        torch.testing.assert_close(source.grad, expected, rtol=0, atol=0)

        baseline = source.detach().clone().requires_grad_()
        original_full = _ReferenceSourceGather.apply(baseline, self.group)[:7]
        (6 * (self.rank + 1) * original_full.sum()).backward()
        torch.testing.assert_close(source.grad, baseline.grad, rtol=0, atol=0)

    def test_multihop_relay_preserves_each_contribution_without_cp_multiplier(self):
        full = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)
        first = shared_state.gather_shared_state(
            shared_state.scatter_shared_state(full, self.group), (3, 2), self.group
        )
        second = shared_state.gather_shared_state(
            shared_state.scatter_shared_state(first, self.group), (3, 2), self.group
        )
        ((self.rank + 1) * first.sum() + 2 * (self.rank + 1) * second.sum()).backward()
        expected = torch.zeros(3, 2)
        if self.rank < 3:
            expected[self.rank] = 30
        torch.testing.assert_close(full.grad, expected, rtol=0, atol=0)

    def test_noncontiguous_input_preserves_canonical_row_order(self):
        full = torch.arange(18, dtype=torch.float64).reshape(3, 6)[:, ::2].requires_grad_()
        received = shared_state.gather_shared_state(
            shared_state.scatter_shared_state(full, self.group), (3, 3), self.group
        )
        torch.testing.assert_close(
            received, torch.tensor([[0, 2, 4], [6, 8, 10], [12, 14, 16]], dtype=torch.float64)
        )
        received.sum().backward()
        expected = torch.zeros_like(full)
        if self.rank < 3:
            expected[self.rank] = 4
        torch.testing.assert_close(full.grad, expected, rtol=0, atol=0)

    def test_zero_local_contribution_still_participates_in_consumer_gradient_sum(self):
        shard = torch.tensor([[float(self.rank)]], requires_grad=True)
        full = shared_state.gather_shared_state(shard, (4, 1), self.group)
        # Rank zero participates in backward while contributing an explicit zero.
        (self.rank * full.sum()).backward()
        torch.testing.assert_close(shard.grad, torch.tensor([[6.0]]), rtol=0, atol=0)

    def test_integer_state_round_trips_without_creating_an_autograd_edge(self):
        full = torch.tensor([[7, 8], [9, 10], [11, 12]], dtype=torch.int64)
        restored = shared_state.gather_shared_state(
            shared_state.scatter_shared_state(full, self.group), full.shape, self.group
        )
        torch.testing.assert_close(restored, full, rtol=0, atol=0)
        self.assertFalse(restored.requires_grad)

    def test_empty_rows_and_zero_width_keep_a_valid_zero_gradient(self):
        for shape in ((0, 2), (3, 0)):
            with self.subTest(shape=shape):
                full = torch.empty(shape, requires_grad=True)
                received = shared_state.gather_shared_state(
                    shared_state.scatter_shared_state(full, self.group), shape, self.group
                )
                self.assertEqual(tuple(received.shape), shape)
                received.sum().backward()
                self.assertIsNotNone(full.grad)
                self.assertEqual(tuple(full.grad.shape), shape)
                self.assertEqual(full.grad.numel(), 0)

    def test_none_group_is_cp1_even_with_a_four_rank_default_group(self):
        full = torch.tensor([[float(self.rank)]], requires_grad=True)
        self.assertIs(shared_state.scatter_shared_state(full, None), full)
        self.assertIs(shared_state.gather_shared_state(full, full.shape, None), full)

    def test_consistently_unused_gather_keeps_none_instead_of_a_synthetic_gradient(self):
        shard = torch.tensor([[float(self.rank)]], requires_grad=True)
        unused = shared_state.gather_shared_state(shard, (4, 1), self.group)
        self.assertTrue(unused.requires_grad)
        independent = torch.tensor(2.0, requires_grad=True)
        (gradient,) = torch.autograd.grad(independent.square(), (shard,), allow_unused=True)
        self.assertIsNone(gradient)
        dist.barrier(group=self.group)
