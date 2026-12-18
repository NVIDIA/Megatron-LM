# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fixed-capacity THD training graph, independent of the training-loop graph owner.

Run with FLA_DISABLE_TENSOR_CACHE=1 before Python starts, e.g.:
    torchrun --standalone --nproc-per-node=2 -m pytest -vs \
        tests/unit_tests/ssm/gated_delta_net/test_gdn_thd_cp_graph.py

The parametrized replay cases (`fla-headwise-cp2`, `te-headwise-cp2`, `fla-cp1`)
select the recurrence backend and CP size. Each case captures once and replays
the three packings in order 0,1,2,0.
"""

from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state as ps
from megatron.core.extensions.transformer_engine import HAVE_TE_GDN, TEGatedDeltaNetAttention
from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    get_experimental_attention_variant_module_spec,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import GatedDeltaNet, common
from megatron.core.ssm.gated_delta_net.common import HAVE_FLA
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.ssm.gated_delta_net.test_gdn import _make_gdn_config
from tests.unit_tests.test_utilities import Utils

# Fixed 256 physical tokens, no token padding (actual == padded). Empty capacity
# slots repeat the last offset. All active lengths are divisible by 2*CP. Pack 1
# ends a document at the contiguous cut; pack 2 straddles it with a ragged doc.
_PACKS = ((0, 256), (0, 128, 200, 256), (0, 44, 168, 204, 256))
_T = 256
_SLOTS = 4
_NAMES = ('out', 'dx', 'd_in_proj_weight', 'd_out_proj_weight')
# BF16 CP reductions can change summation order; compare both max absolute
# error (relative to the reference peak) and relative L2, including near zero.
_CP_TOL = (0.04, 0.02)
_REPLAY_TOL = (0.015, 0.008)


@contextmanager
def _groups(size):
    Utils.initialize_model_parallel(context_parallel_size=size)
    try:
        torch.manual_seed(6796)
        model_parallel_cuda_manual_seed(6796)
        cp = ps.get_context_parallel_group()
        assert cp.size() == size and dist.get_backend(cp) == 'nccl'
        yield ProcessGroupCollection(
            cp=cp,
            tp=ps.get_tensor_model_parallel_group(),
            tp_cp=ps.get_tensor_and_context_parallel_group(),
        )
    finally:
        Utils.destroy_model_parallel()


def _layer(backend, mode, pg, static=False, config_overrides=None):
    size = pg.cp.size()
    layout = 'contiguous' if mode == 'chunkwise' else 'zigzag'
    layouts = dict(cp_partition_mode=layout, attention_cp_layout=layout, linear_cp_layout=layout)
    layouts.update(config_overrides or {})
    cfg = _make_gdn_config(
        gdn_kernel_backend=backend,
        context_parallel_size=size,
        linear_cp_mode=mode,
        **layouts,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        params_dtype=torch.bfloat16,
        thd_max_packed_sequences=_SLOTS if static else None,
        max_seqlen_per_dp_cp_rank=_T // size,
    )
    layer = (
        GatedDeltaNet(
            cfg,
            submodules=get_experimental_attention_variant_module_spec(config=cfg).submodules,
            layer_number=1,
            bias=False,
            conv_bias=False,
            conv_init=1.0,
            use_qk_l2norm=True,
            pg_collection=pg,
        )
        .cuda()
        .bfloat16()
    )
    assert layer.gdn_backend == backend
    if backend == 'fla':
        assert layer.gated_delta_rule is common.chunk_gated_delta_rule
    else:
        assert isinstance(layer.gated_delta_rule, TEGatedDeltaNetAttention)
    return layer


def _positions(bounds, rank, size, layout):
    if size == 1 or layout == 'contiguous':
        width = _T // size
        return torch.arange(rank * width, (rank + 1) * width, device='cuda')
    # Native THD zigzag assigns opposite quarters *within each document*, not
    # within the entire packed tensor. Do not use the GDN permutation as oracle.
    indices = []
    for start, end in zip(bounds, bounds[1:]):
        assert (end - start) % (2 * size) == 0
        width = (end - start) // (2 * size)
        for quarter in (rank, 2 * size - 1 - rank):
            pos = start + width * quarter
            indices.extend(range(pos, pos + width))
    return torch.tensor(indices, device='cuda')


def _params(cu, layout):
    return PackedSeqParams(
        qkv_format='thd',
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=_T,
        max_seqlen_kv=_T,
        cp_partition_mode=layout,
    )


def _step(layer, x, dy, packed, tag):
    with torch.cuda.nvtx.range(f'{tag}/gdn_forward'):
        y, _ = layer(x, None, packed_seq_params=packed)
    with torch.cuda.nvtx.range(f'{tag}/gdn_backward'):
        grads = torch.autograd.grad(y, (x, layer.in_proj.weight, layer.out_proj.weight), dy)
    return (y.detach(), *grads)


def _compare(got, ref, tol, tag):
    for name, actual, expected in zip(_NAMES, got, ref, strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, (tag, name)
        a, b = actual.float(), expected.float()
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), (tag, name)
        err = a - b
        peak = err.abs().max().item()
        rel_l2 = (err.norm() / b.norm().clamp_min(1e-12)).item()
        print(f'{tag} {name}: max_abs={peak:.6g} rel_l2={rel_l2:.6g}', flush=True)
        assert peak <= 1e-5 + tol[0] * b.abs().max().item() and rel_l2 <= tol[1], (tag, name)


def _global_result(local, ownership, cp):
    by_rank = torch.cat(ownership)
    assert torch.equal(by_rank.sort().values, torch.arange(_T, device='cuda'))
    order = by_rank.argsort()
    result = []
    for tensor in local[:2]:
        gathered = [torch.empty_like(tensor) for _ in ownership]
        dist.all_gather(gathered, tensor.contiguous(), group=cp)
        result.append(torch.cat(gathered)[order])
    for tensor in local[2:]:
        # The backward seed is a shard of one global dy. Sum (not average)
        # TP1 replicated parameter contributions, without mutating local refs.
        total = tensor.float().clone()
        dist.all_reduce(total, group=cp)
        result.append(total.to(tensor.dtype))
    return result


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return 'unknown'


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA, reason='fla is not installed')
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@pytest.mark.parametrize(
    'backend,mode,size',
    [
        pytest.param('fla', 'headwise', 2, id='fla-headwise-cp2'),
        pytest.param('transformer_engine', 'headwise', 2, id='te-headwise-cp2'),
        pytest.param('fla', 'headwise', 1, id='fla-cp1'),
    ],
)
def test_gdn_thd_replay(backend, mode, size):
    if backend == 'transformer_engine' and not HAVE_TE_GDN:
        pytest.skip('TEGatedDeltaNetAttention is not available in this environment')
    if backend == 'fla' and not common.FLA_DISABLE_TENSOR_CACHE:
        pytest.skip('FLA THD CUDA graph replay requires FLA_DISABLE_TENSOR_CACHE=1 before Python starts')
    if Utils.world_size < size or torch.cuda.device_count() < size:
        pytest.skip(
            f'Requires at least {size} distributed ranks and CUDA devices, '
            f'found world_size={Utils.world_size}, devices={torch.cuda.device_count()}'
        )
    with _groups(size) as pg:
        cp = pg.cp
        rank = cp.rank()
        layout = 'contiguous' if mode == 'chunkwise' else 'zigzag'
        tag = f'{backend}/{mode}/{layout}/rank{dist.get_rank()}'
        static = _layer(backend, mode, pg, static=True)
        eager = _layer(backend, mode, pg)
        # Singleton TP1 group is a real NCCL group per rank. No group teardown
        # or fake rank is needed to run the full-sequence CP1 twin.
        single = ProcessGroupCollection(cp=pg.tp, tp=pg.tp, tp_cp=pg.tp)
        assert single.cp.size() == 1
        oracle = _layer(backend, mode, single)
        with torch.no_grad():
            for p in static.parameters():
                dist.broadcast(p, src=dist.get_global_rank(cp, 0), group=cp)
        for layer in (eager, oracle):
            layer.load_state_dict(static.state_dict())
        print(
            f'{tag} cp_members={dist.get_process_group_ranks(cp)} '
            f'device={torch.cuda.current_device()} recurrence={static.gated_delta_rule} '
            f'flash-linear-attention={_pkg_version("flash-linear-attention")} '
            f'fla-core={_pkg_version("fla-core")}',
            flush=True,
        )

        rng = torch.Generator(device='cuda').manual_seed(6921)
        shape = (_T, 1, static.config.hidden_size)
        x, dy = [
            torch.randn(shape, generator=rng, device='cuda', dtype=torch.bfloat16) for _ in range(2)
        ]
        refs, full_outputs, inputs = [], [], []
        for i, bounds in enumerate(_PACKS):
            cu = torch.tensor(bounds, device='cuda', dtype=torch.int32)
            packed = _params(cu, layout)
            full = _step(oracle, x.requires_grad_(), dy, packed, f'{tag}/cp1/pack{i}')
            if i == 0 and size == 1:
                sbhd = _step(oracle, x, dy, None, f'{tag}/sbhd')
                _compare(sbhd, full, _CP_TOL, f'{tag}/sbhd_vs_single_doc')
            # Same x, dy and weights: changing pack boundaries alone must be
            # visible in both outputs and dx in natural (not rank-local) order.
            for earlier in full_outputs:
                for before, after in zip(earlier, full[:2], strict=True):
                    assert not torch.allclose(before, after, rtol=0.02, atol=1e-5), (tag, i)
            full_outputs.append(full[:2])
            ownership = [_positions(bounds, r, size, layout) for r in range(size)]
            idx = ownership[rank]
            local_x = x.detach()[idx].requires_grad_()
            local_dy = dy[idx]
            # Matched CP eager sees replay's padded slots, but distinct buffers;
            # the independent CP1 oracle sees only the real document boundaries.
            padded = torch.tensor(
                bounds + (_T,) * (_SLOTS + 1 - len(bounds)), device='cuda', dtype=torch.int32
            )
            local = _step(eager, local_x, local_dy, _params(padded, layout), f'{tag}/eager/pack{i}')
            _compare(
                _global_result(local, ownership, cp), full, _CP_TOL, f'{tag}/cp_vs_cp1/pack{i}'
            )
            refs.append(local)
            inputs.append((local_x.detach(), local_dy, padded))

        x_buf, dy_buf, cu_buf = (v.clone() for v in inputs[0])
        x_buf.requires_grad_()
        params = _params(cu_buf, layout)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                _step(static, x_buf, dy_buf, params, f'{tag}/warmup')
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.nvtx.range('gdn_capture_replay'):
            with (
                torch.cuda.nvtx.range(f'{tag}/capture/pack0'),
                torch.cuda.graph(graph, stream=side),
            ):
                result = _step(static, x_buf, dy_buf, params, f'{tag}/capture')
            for step, i in enumerate((0, 1, 2, 0)):
                label = f'{tag}/step{step}/pack{i}'
                with torch.no_grad(), torch.cuda.nvtx.range(f'{label}/load'):
                    for dst, src in zip((x_buf, dy_buf, cu_buf), inputs[i], strict=True):
                        dst.copy_(src)
                with torch.cuda.nvtx.range(f'{label}/replay'):
                    graph.replay()
                    torch.cuda.synchronize()
                _compare(result, refs[i], _REPLAY_TOL, label)


@pytest.mark.parametrize('backend', ['fla', 'transformer_engine'])
def test_reject_headwise_contiguous(backend):
    with pytest.raises(
        ValueError, match="'contiguous' is incompatible with GDN-family linear_cp_mode='headwise'"
    ):
        _make_gdn_config(
            context_parallel_size=2,
            gdn_kernel_backend=backend,
            linear_cp_mode='headwise',
            cp_partition_mode='contiguous',
            sequence_packing_scheduler='dp_balanced',
            max_seqlen_per_dp_cp_rank=_T // 2,
        )


@pytest.mark.parametrize('hybrid_layer_pattern', [None, 'G*', 'K*'])
@pytest.mark.parametrize(
    'cuda_graph_impl,cuda_graph_modules',
    [
        pytest.param('transformer_engine', ['attn'], id='te-attn'),
        pytest.param('local', ['attn'], id='local-attn'),
        pytest.param('full_iteration', [], id='full-iter'),
    ],
)
def test_reject_chunkwise_cp_cuda_graph(cuda_graph_impl, cuda_graph_modules, hybrid_layer_pattern):
    overrides = dict(
        context_parallel_size=2,
        gdn_kernel_backend='fla',
        linear_cp_mode='chunkwise',
        cp_partition_mode='zigzag',
        linear_cp_layout='contiguous',
        sequence_packing_scheduler='dp_balanced',
        thd_max_packed_sequences=_SLOTS,
        cuda_graph_impl=cuda_graph_impl,
        cuda_graph_modules=cuda_graph_modules,
        max_seqlen_per_dp_cp_rank=_T // 2,
    )
    if hybrid_layer_pattern is not None:
        overrides.update(
            is_hybrid_model=True,
            hybrid_layer_pattern=hybrid_layer_pattern,
            experimental_attention_variant=None,
            linear_attention_freq=None,
            num_layers=len(hybrid_layer_pattern),
        )
    with pytest.raises(
        ValueError, match='not supported with GDN/KDA chunkwise context parallelism'
    ):
        _make_gdn_config(**overrides)


@pytest.mark.parametrize(
    'cuda_graph_impl,cuda_graph_modules',
    [
        pytest.param('transformer_engine', ['attn'], id='te-attn'),
        pytest.param('local', ['attn'], id='local-attn'),
        pytest.param('full_iteration', [], id='full-iter'),
    ],
)
def test_allow_headwise_zigzag_cp_thd_cuda_graph(cuda_graph_impl, cuda_graph_modules):
    cfg = _make_gdn_config(
        context_parallel_size=2,
        gdn_kernel_backend='fla',
        linear_cp_mode='headwise',
        cp_partition_mode='zigzag',
        attention_cp_layout='zigzag',
        linear_cp_layout='zigzag',
        sequence_packing_scheduler='dp_balanced',
        pad_packed_seq_alignment='max',
        thd_max_packed_sequences=_SLOTS,
        cuda_graph_impl=cuda_graph_impl,
        cuda_graph_modules=cuda_graph_modules,
        max_seqlen_per_dp_cp_rank=_T // 2,
    )
    assert cfg.linear_cp_mode == 'headwise'
    assert cfg.cp_partition_mode == 'zigzag'


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA, reason='fla is not installed')
@pytest.mark.skipif(not HAVE_TE_GDN, reason='TEGatedDeltaNetAttention is not available')
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
def test_reject_te_chunkwise():
    if Utils.world_size < 2 or torch.cuda.device_count() < 2:
        pytest.skip(
            f'Requires at least 2 distributed ranks and CUDA devices, '
            f'found world_size={Utils.world_size}, devices={torch.cuda.device_count()}'
        )
    with (
        _groups(2) as pg,
        pytest.raises(ValueError, match='requires static headwise context parallelism'),
    ):
        # The public chunkwise algorithm also accepts the legacy zigzag entry
        # layout. Isolate backend construction from THD input-provider guards.
        _layer(
            'transformer_engine',
            'chunkwise',
            pg,
            config_overrides=dict(
                cp_partition_mode='zigzag', attention_cp_layout='zigzag', linear_cp_layout=None
            ),
        )
