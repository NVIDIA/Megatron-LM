# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Hash, gate and real two-rank communication checks, runnable without CUDA fixtures."""

import copy
import os
import sys
import tempfile
import traceback
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from megatron.core import fp8_utils
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.param_and_grad_buffer import group_params_for_buffers
from megatron.core.enums import Fp8Recipe
from megatron.core.fp8_utils import (
    copy_back_gathered_bf16_into_fp8_params,
    copy_tensor_to_quantized_param,
    copy_tensors_to_quantized_params,
    get_fp8_context,
    is_mxfp8tensor,
)
from megatron.core.models.deepseek_v41.config import EngramConfig
from megatron.core.models.deepseek_v41.engram import Engram, EngramHasher
from megatron.core.models.deepseek_v41.engram_hash import EngramLayout
from megatron.core.models.engram import distributed_embedding as embedding_impl
from megatron.core.models.engram.distributed_embedding import EPShardedMultiTableEmbedding
from megatron.core.optimizer import (
    OptimizerConfig,
    _get_param_groups,
    get_standard_config_overrides,
)
from megatron.core.optimizer.emerging_optimizers import (
    Sinkhorn,
    _is_muon_excluded,
    _muon_param_overrides_factory,
)
from megatron.core.optimizer.layer_wise_optimizer import (
    LayerWiseDistributedOptimizer,
    tag_params_for_buffer_routing,
)
from megatron.core.optimizer.optimizer import (
    Float16OptimizerWithFloat16Params,
    copy_optimizer_param_metadata,
)
from megatron.core.optimizer.param_layout import BufferKey, FullParamLayout
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

_IS_BLACKWELL = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


def _report_engram_graph_cleanup(rank, case):
    """Expose the original failure before collective cleanup can block pytest."""
    error = sys.exception()
    print(
        f'ENGRAM_GRAPH_CLEANUP rank={rank} case={case} exception_active={error is not None}',
        file=sys.stderr,
        flush=True,
    )
    if error is not None:
        traceback.print_exception(error, file=sys.stderr)
        sys.stderr.flush()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('bins', [1, 7, 128, 3072, 8193])
@pytest.mark.parametrize('pattern', ['empty', 'skew', 'strided'])
def test_engram_fixed_bincount(device, bins, pattern):
    """Keep exact int64 counts for empty owners, hot bins and noncontiguous IDs."""
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    indices = torch.arange(4106, dtype=torch.int64) % bins
    if pattern == 'empty':
        indices = indices[:0]
    elif pattern == 'skew':
        indices[:4000] = bins - 1
        indices[0] = 0
    else:
        indices = indices[::2]
    expected = torch.bincount(indices, minlength=bins)
    # Preserve strides across the host-to-device copy.
    storage = torch.empty(indices.numel() * 2, device=device, dtype=torch.int64)
    actual_indices = storage[::2]
    actual_indices.copy_(indices)
    actual = embedding_impl._engram_fixed_bincount(actual_indices, bins)
    assert actual.dtype == torch.int64
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@pytest.mark.parametrize('bins', [7, 3072])
def test_engram_fixed_bincount_cuda_graph(bins):
    """Capture rejects implicit host reads; replay must reset the integer counts."""
    indices = torch.arange(4097, dtype=torch.int64, device='cuda') % bins
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            embedding_impl._engram_fixed_bincount(indices, bins)
        torch.cuda.current_stream().wait_stream(warmup)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            counts = embedding_impl._engram_fixed_bincount(indices, bins)
        for values in (torch.arange(4097) % bins, torch.full((4097,), bins - 1)):
            indices.copy_(values)
            graph.replay()
            expected = torch.bincount(values, minlength=bins)
            torch.testing.assert_close(counts.cpu(), expected, rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('ep_size', [1, 4])
@pytest.mark.parametrize('empty', [False, True])
def test_engram_local_requests_fixed_counts(device, ep_size, empty):
    """Uneven and empty shards retain stable request order and (owner, table) counts."""
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    module = SimpleNamespace(
        ep_size=ep_size,
        tables=[None] * 3,
        table_row_base=torch.tensor([1, 0, 4], device=device),
        table_row_remainder=torch.tensor([1, 3, 1], device=device),
    )
    table_ids = torch.tensor([0] * 4 + [1] * 4 + [2] * 6)
    rows = torch.tensor([0, 4, 0, 2, 2, 0, 1, 2, 16, 0, 4, 8, 12, 16])
    owners = torch.tensor([0, 3, 0, 1, 2, 0, 1, 2, 3, 0, 0, 1, 2, 3])
    local_rows = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 4, 3, 3, 3])
    if ep_size == 1:
        owners = torch.zeros_like(owners)
        local_rows = rows
    if empty:
        table_ids, rows, owners, local_rows = (
            values[:0] for values in (table_ids, rows, owners, local_rows)
        )
    expected_order = torch.argsort(owners, stable=True)
    expected_requests = torch.stack((table_ids, local_rows), dim=-1)[expected_order]
    expected_counts = torch.bincount(owners * 3 + table_ids, minlength=ep_size * 3)
    requests, order, counts = EPShardedMultiTableEmbedding._local_requests(
        module, rows.to(device), table_ids.to(device)
    )
    for actual, expected in zip(
        (requests, order, counts), (expected_requests, expected_order, expected_counts)
    ):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('ep_size', [1, 4, 32])
@pytest.mark.parametrize('pattern', ['empty', 'skew', 'strided'])
@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
@pytest.mark.parametrize('fixed_capacity', [False, True])
def test_engram_unique_requests(device, ep_size, pattern, dtype, fixed_capacity):
    """Deduplication preserves wire order and token mapping with empty/uneven shards."""
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    sizes = (5, 3, 17)
    ids = (torch.arange(4101).reshape(-1, 3) % torch.tensor(sizes)).to(dtype)
    if pattern == 'empty':
        ids = ids[:0]
    elif pattern == 'skew':
        ids[:1300] = ids[0].clone()
    storage = torch.empty((*ids.shape[:-1], 6), dtype=dtype, device=device)
    actual_ids = storage[:, ::2]
    actual_ids.copy_(ids)
    module = SimpleNamespace(
        ep_size=ep_size,
        tables=[None] * len(sizes),
        table_sizes=sizes,
        table_row_base=torch.tensor([size // ep_size for size in sizes], device=device),
        table_row_remainder=torch.tensor([size % ep_size for size in sizes], device=device),
    )
    module._local_requests = lambda rows, tables: EPShardedMultiTableEmbedding._local_requests(
        module, rows, tables
    )
    # Enumerate partition ranges independently of the vectorized owner formula.
    pairs = [(table, row) for token in ids.tolist() for table, row in enumerate(token)]
    routes = []
    for table, row in set(pairs):
        start = 0
        for owner in range(ep_size):
            count = sizes[table] // ep_size + int(owner < sizes[table] % ep_size)
            if start <= row < start + count:
                routes.append((owner, table, row, row - start))
                break
            start += count
    routes.sort()
    expected_requests = torch.tensor(
        [(table, local) for _, table, _, local in routes], dtype=torch.int64
    ).reshape(-1, 2)
    expected_counts = torch.zeros(ep_size * len(sizes), dtype=torch.int64)
    positions = {}
    for index, (owner, table, row, _) in enumerate(routes):
        expected_counts[owner * len(sizes) + table] += 1
        positions[table, row] = index
    expected_mapping = torch.tensor([positions[pair] for pair in pairs], dtype=torch.int64)
    for fused in (False, True):
        inverse, requests, order, counts = EPShardedMultiTableEmbedding._unique_requests(
            module, actual_ids, use_fused=fused, fixed_capacity=fixed_capacity
        )
        if fixed_capacity:
            assert requests.shape == (actual_ids.numel(), 2)
            assert order.shape == (actual_ids.numel(),)
            unique_count = int(counts.cpu().sum())
            requests, order = requests[:unique_count], order[:unique_count]
        inverse_order = torch.empty_like(order)
        inverse_order[order] = torch.arange(order.numel(), device=device)
        for actual, expected in zip(
            (requests, counts, inverse_order[inverse]),
            (expected_requests, expected_counts, expected_mapping),
        ):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        if fused and device == 'cuda' and ep_size > 1 and embedding_impl.HAVE_TRITON:
            torch.testing.assert_close(order, torch.arange(order.numel(), device=device))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('size', [2**62, 2**62 + 1])
@pytest.mark.parametrize('fixed_capacity', [False, True])
def test_engram_unique_requests_int64_boundary(device, size, fixed_capacity):
    """The largest valid key works; an overflowing owner prefix uses the native route."""
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    module = SimpleNamespace(
        ep_size=2,
        tables=[None],
        table_sizes=(size,),
        table_row_base=torch.tensor([size // 2], device=device),
        table_row_remainder=torch.tensor([size % 2], device=device),
    )
    module._local_requests = lambda rows, tables: EPShardedMultiTableEmbedding._local_requests(
        module, rows, tables
    )
    ids = torch.tensor([[size - 1], [0], [size // 2]], device=device)
    reference = EPShardedMultiTableEmbedding._unique_requests(module, ids, use_fused=False)
    actual = EPShardedMultiTableEmbedding._unique_requests(
        module, ids, fixed_capacity=fixed_capacity
    )
    if fixed_capacity:
        inverse, requests, order, counts = actual
        assert requests.shape == (ids.numel(), 2)
        unique_count = int(counts.cpu().sum())
        actual = inverse, requests[:unique_count], order[:unique_count], counts
    for result in (reference, actual):
        inverse, requests, order, counts = result
        inverse_order = torch.empty_like(order)
        inverse_order[order] = torch.arange(order.numel(), device=device)
        owners = torch.repeat_interleave(torch.arange(2, device=device), counts)
        global_rows = (
            requests[:, 1]
            + owners * (size // 2)
            + torch.minimum(owners, torch.tensor(size % 2, device=device))
        )
        torch.testing.assert_close(global_rows[inverse_order[inverse]], ids.flatten())
    for index in (1, 3):
        torch.testing.assert_close(actual[index], reference[index])


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_engram_unique_requests_overflowing_table_keys(device):
    """Distinct table/row tuples must stay distinct when their packed key overflows."""
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    sizes = (2**62 + 1, 2**62 + 3, 2**62 + 7)
    module = SimpleNamespace(
        ep_size=4,
        tables=[None] * len(sizes),
        table_sizes=sizes,
        table_row_base=torch.tensor([size // 4 for size in sizes], device=device),
        table_row_remainder=torch.tensor([size % 4 for size in sizes], device=device),
    )
    module._local_requests = lambda rows, tables: EPShardedMultiTableEmbedding._local_requests(
        module, rows, tables
    )
    ids = torch.tensor(
        [[0, sizes[1] - 1, 3], [sizes[0] - 1, 0, sizes[2] - 1], [0, sizes[1] - 1, 3]], device=device
    )
    for fused in (False, True):
        inverse, requests, order, counts = EPShardedMultiTableEmbedding._unique_requests(
            module, ids, use_fused=fused, fixed_capacity=True
        )
        unique_count = int(counts.cpu().sum())
        requests, order = requests[:unique_count], order[:unique_count]
        assert unique_count == 6
        inverse_order = torch.empty_like(order)
        inverse_order[order] = torch.arange(unique_count, device=device)
        owners = torch.repeat_interleave(
            torch.arange(4, device=device), counts.reshape(4, 3).sum(1)
        )
        tables = requests[:, 0]
        global_rows = (
            requests[:, 1]
            + owners * module.table_row_base[tables]
            + torch.minimum(owners, module.table_row_remainder[tables])
        )
        mapping = inverse_order[inverse]
        torch.testing.assert_close(global_rows[mapping], ids.flatten(), rtol=0, atol=0)
        torch.testing.assert_close(tables[mapping], torch.arange(3, device=device).repeat(3))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not embedding_impl.HAVE_TRITON,
    reason='CUDA and Triton are required',
)
@pytest.mark.parametrize('overflow', [False, True])
@pytest.mark.parametrize('ep_size', [1, 4, 32])
def test_engram_fixed_unique_requests_no_host_sync_replay(ep_size, overflow):
    """Every replay retains exact routes without unique/nonzero or scalar host reads."""
    sizes = (2**62 + 1, 2**62 + 3, 2**62 + 7) if overflow else (5, 3, 17)
    module = SimpleNamespace(
        ep_size=ep_size,
        tables=[None] * len(sizes),
        table_sizes=sizes,
        table_row_base=torch.tensor([size // ep_size for size in sizes], device='cuda'),
        table_row_remainder=torch.tensor([size % ep_size for size in sizes], device='cuda'),
    )
    module._local_requests = lambda rows, tables: EPShardedMultiTableEmbedding._local_requests(
        module, rows, tables
    )
    ids = torch.arange(4101).reshape(-1, 3) % torch.tensor(sizes)
    ids[:1300] = torch.tensor([0, sizes[1] - 1, sizes[2] - 1])
    initial_ids = ids.clone()
    ids = ids.cuda()
    source_order = torch.empty(ids.numel(), device='cuda', dtype=torch.int64)

    def run():
        return embedding_impl._engram_fixed_unique_requests(
            ids,
            module.table_row_base,
            module.table_row_remainder,
            ep_size,
            len(sizes),
            max(sizes),
            source_order=source_order,
        )

    # Compile and warm the static-shape sort before checking the hot path.
    reference = EPShardedMultiTableEmbedding._unique_requests(module, ids, fixed_capacity=True)
    run()
    torch.cuda.synchronize()
    sync_mode = torch.cuda.get_sync_debug_mode()
    replays = []
    try:
        torch.cuda.set_sync_debug_mode('error')
        for _ in range(3):
            replays.append(run())
    finally:
        torch.cuda.set_sync_debug_mode(sync_mode)
    unique_count = int(reference[3].cpu().sum())
    for replay in replays:
        for index, (actual, expected) in enumerate(zip(replay, reference)):
            if index in (1, 2):
                actual, expected = actual[:unique_count], expected[:unique_count]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        source_order, torch.argsort(reference[0], stable=True), rtol=0, atol=0
    )

    # The full source permutation includes duplicates, unlike the compact unique
    # order. It must refresh at the same fixed address on every graph replay.
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    address = source_order.data_ptr()
    try:
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
        for step in range(3):
            changed = initial_ids.roll(step * 17, dims=0)
            if step == 2:
                changed[:123] = torch.tensor([sizes[0] - 1, 0, 0])
            ids.copy_(changed)
            expected = EPShardedMultiTableEmbedding._unique_requests(
                module, ids, fixed_capacity=True
            )
            expected_order = torch.argsort(expected[0], stable=True)
            graph.replay()
            valid = int(expected[3].cpu().sum())
            for index, (actual, wanted) in enumerate(zip(captured, expected)):
                if index in (1, 2):
                    actual, wanted = actual[:valid], wanted[:valid]
                torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
            torch.testing.assert_close(source_order, expected_order, rtol=0, atol=0)
            assert source_order.data_ptr() == address
    finally:
        torch.cuda.synchronize()
        graph.reset()

    empty = embedding_impl._engram_fixed_unique_requests(
        ids[:0],
        module.table_row_base,
        module.table_row_remainder,
        ep_size,
        len(sizes),
        max(sizes),
        source_order=source_order[:0],
    )
    assert all(value.numel() == 0 for value in empty[:3])
    assert torch.equal(empty[3], torch.zeros_like(empty[3]))


def _hasher():
    args = SimpleNamespace(
        engram_layer_ids=[0],
        engram_num_embeddings=[0],
        engram_max_ngram_size=4,
        engram_vocab_size=11,
        engram_n_heads=2,
        engram_head_dim=3,
    )
    layout = EngramLayout.from_args(args)
    rows = sum(sum(primes) for primes in layout.primes[0])
    options = EngramConfig([0], [rows], 4, 11, 2, 3, 0, 20)
    return EngramHasher(options, torch.arange(20))


def _config():
    return SimpleNamespace(
        use_cpu_initialization=True,
        params_dtype=torch.float32,
        perform_initialization=True,
        sequence_parallel=False,
        deterministic_mode=True,
        init_method=lambda t: torch.nn.init.normal_(t, std=0.1),
        mhc_num_residual_streams=2,
        hidden_size=4,
        layernorm_epsilon=1e-6,
    )


def _cuda_mxfp8_engram(pg_collection, *, fp8_param=True, communication_backend="nccl"):
    """Small real TE module, also used by the kernel replay test."""
    config = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        ffn_hidden_size=128,
        num_attention_heads=4,
        mhc_num_residual_streams=2,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=False,
        gradient_accumulation_fusion=False,
        fp8='e4m3',
        fp8_recipe=Fp8Recipe.mxfp8,
        fp8_param=fp8_param,
        deterministic_mode=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    layout = EngramLayout(
        max_ngram_size=2,
        layer_ids=(0,),
        num_embeddings=(198,),
        primes=(((97, 101),),),
        n_heads=2,
        head_dim=32,
    )
    config.engram_config = EngramConfig(
        [0],
        [198],
        2,
        97,
        2,
        32,
        0,
        20,
        communication_backend=communication_backend,
        hybridep_chunk_size=64,
    )
    return Engram(config, layout, 0, pg_collection).cuda()


@pytest.mark.parametrize('backward_rounds', [1, 4])
def test_prepare_symmetric_lookup_rejects_cpu(backward_rounds):
    """A prepared graph must reject host storage before initializing communication."""
    config = _config()
    config.params_dtype = torch.bfloat16
    config.gradient_accumulation_fusion = True
    model = EPShardedMultiTableEmbedding(config, (17,), 32, config.init_method)
    # Select the graph API without loading the optional CUDA transport on this CPU test.
    model.communication.backend = 'symmetric'
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
    weight.grad_added_to_main_grad = False
    with pytest.raises((ValueError, RuntimeError), match='CUDA|cuda'):
        model.prepare_symmetric_lookup(
            torch.tensor([[0], [16]]),
            workspace_bytes=1024**2,
            backward_rounds=backward_rounds,
            owner_workspace=None,
        )


@pytest.mark.parametrize('rounds', [0, -1, True, 1.5, '4', None])
def test_prepare_symmetric_lookup_rejects_invalid_rounds(rounds):
    """Bad scheduling parameters fail before touching CUDA or collective state."""
    with pytest.raises(ValueError, match='backward_rounds.*positive integer'):
        EPShardedMultiTableEmbedding.prepare_symmetric_lookup(
            None, torch.tensor([[0]]), workspace_bytes=1024, backward_rounds=rounds
        )


@pytest.mark.parametrize('backward_rounds', [1, 4])
def test_engram_prepare_graph_rejects_cpu(backward_rounds):
    """Reject host graph inputs before creating streams or initializing communication."""
    config = _config()
    config.params_dtype = torch.bfloat16
    config.gradient_accumulation_fusion = True
    model = EPShardedMultiTableEmbedding(config, (17,), 32, config.init_method)
    runtime = embedding_impl.EngramRuntime(
        8, defer_grad_transfer=True, communication_workspace_mb=1
    )
    runtime.attach(model)
    # Keep the real CPU module/runtime without loading optional CUDA dependencies.
    model.communication.backend = 'symmetric'
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
    weight.grad_added_to_main_grad = False
    try:
        with pytest.raises((ValueError, RuntimeError), match='CUDA|cuda'):
            runtime.prepare_graph(
                [(model, torch.tensor([[0], [16]]), None, True)], backward_rounds=backward_rounds
            )
    finally:
        runtime.close()


@pytest.mark.parametrize('rounds', [0, -1, True, 1.5, '4', None])
def test_engram_prepare_graph_rejects_invalid_rounds(rounds):
    """Invalid schedules fail before accessing runtime or CUDA state."""
    with pytest.raises(ValueError, match='backward_rounds.*positive integer'):
        embedding_impl.EngramRuntime.prepare_graph(None, [], backward_rounds=rounds)


@pytest.mark.parametrize('schedule', [None, 'training', 'validation'])
def test_engram_prepare_graph_rejects_empty_schedule(schedule):
    with pytest.raises(ValueError, match='at least one lookup'):
        embedding_impl.EngramRuntime.prepare_graph(None, [], backward_rounds=4, schedule=schedule)


def test_engram_graph_schedule_selection_rejects_unprepared():
    """An unknown stage cannot silently retain another stage's hash inputs."""
    runtime = embedding_impl.EngramRuntime(8, defer_grad_transfer=True)
    with pytest.raises(KeyError, match='training'):
        runtime.select_graph_schedule('training')


def test_engram_prepare_graph_rejects_unhashable_schedule():
    """Bad keys fail before CUDA resources or collective state can be created."""
    with pytest.raises(ValueError, match='hashable'):
        embedding_impl.EngramRuntime.prepare_graph(None, [], schedule=[])


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='Symmetric transport needs Blackwell')
@pytest.mark.parametrize('fp8_storage', [False, True], ids=['bf16', 'mxfp8'])
@pytest.mark.parametrize('layout', ['unrestricted', 'columns', 'empty_owner', 'zero_tokens'])
@pytest.mark.parametrize('backward_rounds', [1, 4])
def test_prepared_symmetric_lookup_graph_replays(fp8_storage, layout, backward_rounds):
    """Round splitting and shared arenas preserve pending lookups and FP32 gradients."""
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    if fp8_storage:
        pytest.importorskip('transformer_engine.pytorch')
    Utils.initialize_distributed()
    size, rank = dist.get_world_size(), dist.get_rank()
    if size not in (2, 4):
        pytest.skip('Requires two or four row shards')
    config = _config()
    config.params_dtype = torch.bfloat16
    config.gradient_accumulation_fusion = True
    rows, width, heads = (size - 1 if layout == 'empty_owner' else 67), 32, 2
    tokens = 0 if layout == 'zero_tokens' else 35
    ranges = ((0, 31), (31, 36)) if layout == 'columns' else None
    modules = [
        EPShardedMultiTableEmbedding(
            config,
            (rows,),
            width,
            config.init_method,
            ep_group=dist.group.WORLD,
            fp8_storage=fp8_storage,
            communication_backend=backend,
            column_ranges=ranges,
        ).cuda()
        for backend in ('symmetric', 'nccl')
    ]
    model, reference = modules
    weights = [module.tables[0].weight for module in modules]

    def clear_dummy_gradient(parameter):
        # DDP clears param.grad after consuming the fused main_grad contract.
        # This lookup test covers that lifecycle, not DDP bucket scheduling.
        parameter.grad = None

    gradient_hooks = []
    for weight in weights:
        weight.main_grad = torch.zeros(weight.shape, device='cuda', dtype=torch.float32)
        weight.grad_added_to_main_grad = False
        gradient_hooks.append(weight.register_post_accumulate_grad_hook(clear_dummy_gradient))
    output_width = width * heads if fp8_storage else None
    hashes = torch.empty((tokens, heads, 1), device='cuda', dtype=torch.int64)
    grad_shape = (
        (max(32, (tokens + 31) // 32 * 32), width * heads)
        if fp8_storage
        else (*hashes.shape, width)
    )
    gradient = torch.zeros(grad_shape, device='cuda', dtype=torch.bfloat16)
    # The second slot keeps its own route while its forward overwrites the first
    # slot's owner arena. Both backwards run only after both forwards complete.
    slots = [(hashes, gradient)]
    if backward_rounds > 1:
        slots.append((torch.empty_like(hashes), torch.empty_like(gradient)))
    runtime = embedding_impl.EngramRuntime(8, defer_grad_transfer=True)
    runtime.attach(reference)
    graph = torch.cuda.CUDAGraph()
    observed, checks, errors = [], [], []

    def storage_addresses(weight):
        if fp8_storage:
            return weight._rowwise_data.data_ptr(), weight._rowwise_scale_inv.data_ptr()
        return (weight.data_ptr(),)

    addresses = [storage_addresses(weight) for weight in weights]

    def set_inputs(step):
        positions = torch.arange(tokens)[:, None].expand(-1, heads)
        columns = torch.arange(heads)[None, :]
        if step == 0:
            values = positions * 7 + columns * 11 + rank * 3
        elif step == 1:
            # At least 32 repeats cross the local reduction's 16-row blocks.
            values = torch.where(positions < 33, columns + rank, positions + rank)
        else:
            values = torch.zeros_like(positions)
        for slot, (slot_hashes, slot_gradient) in enumerate(slots):
            slot_values = values + slot * 5
            if ranges is None:
                slot_values = slot_values % rows
            else:
                offsets = torch.tensor([offset for offset, _ in ranges])
                lengths = torch.tensor([length for _, length in ranges])
                slot_values = slot_values % lengths + offsets
            slot_hashes.copy_(slot_values.unsqueeze(-1))
            generator = torch.Generator().manual_seed(913 + rank * 17 + step + slot * 101)
            grad = torch.randn((tokens, heads, width), generator=generator).bfloat16()
            # Nonzero padding must be discarded even with zero logical tokens.
            slot_gradient.fill_(7)
            if fp8_storage:
                slot_gradient[:tokens].copy_(grad.reshape(tokens, width * heads))
            else:
                slot_gradient.copy_(grad.unsqueeze(-2))
        full = torch.arange(rows * width).reshape(rows, width)
        full = (((full * 13 + step * 29) % 127 - 63).float() * (2**step / 16)).bfloat16()
        with torch.no_grad():
            for index, module in enumerate(modules):
                table = module.tables[0]
                local = torch.zeros(table.weight.shape, device='cuda', dtype=torch.bfloat16)
                local[: table.local_num_embeddings].copy_(full[table.row_start : table.row_end])
                if fp8_storage and local.numel():
                    copy_tensor_to_quantized_param(table.weight, local)
                elif not fp8_storage:
                    table.weight.copy_(local)
                checks.append(
                    (
                        f'fixed table storage {step}',
                        storage_addresses(table.weight) == addresses[index],
                    )
                )

    def snapshot(output):
        result = {'gradient': weights[0].main_grad.detach().cpu().clone()}
        if fp8_storage:
            result.update(
                (name, getattr(output, name).detach().cpu().clone())
                for name in (
                    '_rowwise_data',
                    '_rowwise_scale_inv',
                    '_columnwise_data',
                    '_columnwise_scale_inv',
                )
            )
            result['values'] = output.dequantize().detach().cpu()
        else:
            result['values'] = output.detach().cpu().clone()
        return result

    try:
        set_inputs(0)
        prepared = model.prepare_symmetric_lookup(
            hashes,
            workspace_bytes=8 * 1024**2,
            output_width=output_width,
            needs_wgrad=True,
            backward_rounds=backward_rounds,
        )
        plans = [prepared]
        for slot_hashes, _ in slots[1:]:
            plans.append(
                model.prepare_symmetric_lookup(
                    slot_hashes,
                    workspace_bytes=8 * 1024**2,
                    output_width=output_width,
                    needs_wgrad=True,
                    backward_rounds=backward_rounds,
                    owner_workspace=prepared.owner_workspace,
                )
            )
        for slot, plan in enumerate(plans):
            capacity = plan.owner_capacity
            round_capacity = max(
                1, min(capacity, (capacity + backward_rounds - 1) // backward_rounds + size - 1)
            )
            checks.append(
                (
                    f'slot {slot}: bounded owner gradient rows',
                    plan.owner_grad.shape[0] == round_capacity,
                )
            )
            checks.append(
                (
                    f'slot {slot}: shared arena',
                    plan.owner_workspace.data_ptr() == prepared.owner_workspace.data_ptr(),
                )
            )
            for name in ('owner_payload', 'owner_grad'):
                checks.append(
                    (
                        f'slot {slot}: {name} aliases arena',
                        getattr(plan, name).untyped_storage().data_ptr()
                        == prepared.owner_workspace.untyped_storage().data_ptr(),
                    )
                )
            arena_storage = plan.owner_workspace.untyped_storage().data_ptr()
            checks.append(
                (
                    f'slot {slot}: requester order retained outside owner arena',
                    plan.requester_order.numel() == plan.hash_ids.numel()
                    and (
                        not plan.requester_order.numel()
                        or plan.requester_order.untyped_storage().data_ptr() != arena_storage
                    )
                    and plan.buffer_bytes.get('requester_order')
                    == plan.requester_order.numel() * plan.requester_order.element_size(),
                )
            )
            for name, value in vars(plan).items():
                if (
                    isinstance(value, torch.Tensor)
                    and name != 'owner_workspace'
                    and value.untyped_storage().data_ptr() == arena_storage
                ):
                    checks.append(
                        (
                            f'slot {slot}: {name} not double counted',
                            plan.buffer_bytes.get(name, 0) == 0,
                        )
                    )
        if layout == 'unrestricted':
            arena_bytes = prepared.owner_workspace.numel()
            bad_workspaces = (
                ('undersized', prepared.owner_workspace[:0]),
                ('host', torch.empty(arena_bytes, dtype=torch.uint8)),
                ('dtype', torch.empty(arena_bytes, dtype=torch.float32, device='cuda')),
                ('strided', torch.empty(arena_bytes * 2, dtype=torch.uint8, device='cuda')[::2]),
                (
                    'misaligned',
                    torch.empty(arena_bytes + 8, dtype=torch.uint8, device='cuda')[
                        1 : arena_bytes + 1
                    ],
                ),
            )
            for label, workspace in bad_workspaces:
                try:
                    model.prepare_symmetric_lookup(
                        hashes,
                        workspace_bytes=8 * 1024**2,
                        output_width=output_width,
                        needs_wgrad=True,
                        backward_rounds=backward_rounds,
                        owner_workspace=workspace,
                    )
                except (ValueError, RuntimeError) as error:
                    if (
                        'workspace' not in str(error).lower()
                        and 'capacity' not in str(error).lower()
                    ):
                        errors.append(f'{label} arena: unexpected rejection: {error}')
                else:
                    errors.append(f'{label} owner arena was accepted')
            # Adequate, aligned storage must still not overwrite a live input.
            alias_hashes = prepared.owner_workspace[: hashes.numel() * 8].view(torch.int64)
            try:
                model.prepare_symmetric_lookup(
                    alias_hashes.view_as(hashes),
                    workspace_bytes=8 * 1024**2,
                    output_width=output_width,
                    needs_wgrad=True,
                    backward_rounds=backward_rounds,
                    owner_workspace=prepared.owner_workspace,
                )
            except ValueError as error:
                if 'alias' not in str(error):
                    errors.append(f'aliased input arena: unexpected rejection: {error}')
            else:
                errors.append('owner arena aliasing the hash input was accepted')

        def run_graph_slot_pair():
            outputs = [plan() for plan in plans]
            for output, (_, slot_gradient) in zip(outputs, slots):
                decoded = output.dequantize() if fp8_storage else output
                decoded.backward(slot_gradient)
            return outputs

        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(3):
                run_graph_slot_pair()
        torch.cuda.current_stream().wait_stream(warmup)
        torch.cuda.synchronize()
        # Use the warmup stream explicitly, including the first AccumulateGrad
        # calls above, so capture does not change the autograd stream lifecycle.
        with torch.cuda.graph(graph, stream=warmup):
            captured = run_graph_slot_pair()
        # Repeated complete sequences check deterministic replay, while the second
        # replay at each step checks accumulation without a main_grad reset.
        for repetition in range(2):
            for weight in weights:
                weight.main_grad.fill_(0.25)
            for step in range(3):
                set_inputs(step)
                for accumulation in range(2):
                    graph.replay()
                    actuals = [snapshot(output) for output in captured]
                    for slot, plan in enumerate(plans):
                        # The other slot has already fetched and used the shared
                        # arena; each pending backward must retain its own order.
                        mapping = plan.mapping.cpu()
                        if not torch.equal(
                            plan.requester_order.cpu(), torch.argsort(mapping, stable=True)
                        ):
                            errors.append(f'step={step}, slot={slot}: requester order changed')
                    tickets = runtime.prepare([(reference, ids) for ids, _ in slots])
                    expected_outputs = [
                        runtime.consume(ticket, output_width, needs_wgrad=True)
                        for ticket in tickets
                    ]
                    for output, (_, slot_gradient) in zip(expected_outputs, slots):
                        decoded = output.dequantize() if fp8_storage else output
                        decoded.backward(slot_gradient)
                        # Preserve lookup-by-lookup accumulation order in the oracle.
                        runtime.finish_deferred_gradients()
                    expected_gradient = weights[1].main_grad.detach().cpu().clone()
                    for slot, (actual, expected) in enumerate(zip(actuals, expected_outputs)):
                        decoded = expected.dequantize() if fp8_storage else expected
                        references = {
                            'values': decoded.detach().cpu(),
                            'gradient': expected_gradient,
                        }
                        if fp8_storage:
                            references.update(
                                (name, getattr(expected, name).detach().cpu())
                                for name in actual
                                if name.startswith('_')
                            )
                        label = f'repetition={repetition}, step={step}, accumulation={accumulation}, slot={slot}'
                        # Delay assertions until every rank has completed all transport.
                        for name in references:
                            if not torch.equal(actual[name], references[name]):
                                errors.append(f'{label}: NCCL oracle differs for {name}')
                        observed.append(actual)
                    runtime.reset()
        midpoint = len(observed) // 2
        for index, (first, second) in enumerate(zip(observed[:midpoint], observed[midpoint:])):
            for name in first:
                if not torch.equal(first[name], second[name]):
                    errors.append(f'replay {index}: nondeterministic {name}')

        # Destroy replay references before deliberately rebinding their storage.
        # Every rank runs the same rejection checks after all normal lookups.
        torch.cuda.synchronize()
        graph.reset()

        def check_rebinding(label):
            try:
                prepared()
            except RuntimeError as error:
                if 'storage changed' not in str(error):
                    errors.append(f'{label}: unexpected rejection: {error}')
            else:
                errors.append(f'{label}: rebound storage was accepted')

        table, weight = model.tables[0], weights[0]
        try:
            table.weight = torch.nn.Parameter(
                torch.empty(weight.shape, device=weight.device, dtype=weight.dtype)
            )
            check_rebinding('parameter')
        finally:
            table.weight = weight
        # An empty owner's zero-length tensor has no distinct storage address;
        # exercise same-shape target replacement on the other complete layouts.
        if layout != 'empty_owner':
            target = weight.main_grad
            try:
                weight.main_grad = target.clone()
                check_rebinding('main_grad')
            finally:
                weight.main_grad = target
        workspace = prepared.owner_workspace
        try:
            prepared.owner_workspace = workspace.clone()
            check_rebinding('owner_workspace')
        finally:
            prepared.owner_workspace = workspace
    finally:
        _report_engram_graph_cleanup(
            rank, f'prepared_lookup[rounds={backward_rounds},layout={layout},fp8={fp8_storage}]'
        )
        torch.cuda.synchronize()
        graph.reset()
        runtime.close()
        if model.communication.device_transport is not None:
            model.communication.device_transport.close()
        for hook in gradient_hooks:
            hook.remove()
    errors.extend(label for label, passed in checks if not passed)
    rank_errors = [None] * size
    dist.all_gather_object(rank_errors, errors)
    assert not any(rank_errors), rank_errors


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='Symmetric transport needs Blackwell')
@pytest.mark.parametrize('fp8_storage', [False, True], ids=['bf16', 'mxfp8'])
@pytest.mark.parametrize('backward_rounds', [1, 4])
def test_engram_graph_runtime_prefetch_and_deferred_replays(fp8_storage, backward_rounds):
    """Two tables reuse two ring slots without overwriting pending routes or gradients."""
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    if fp8_storage:
        pytest.importorskip('transformer_engine.pytorch')
    Utils.initialize_distributed()
    peers, rank = dist.get_world_size(), dist.get_rank()
    if peers not in (2, 4):
        pytest.skip('Requires two or four row shards')
    config = _config()
    config.params_dtype = torch.bfloat16
    config.gradient_accumulation_fusion = True
    sizes, column_ranges = (67, 97), (((0, 31), (31, 36)), ((0, 43), (43, 54)))
    width, tokens, heads, microbatches = 32, 35, 2, 4
    output_width = width * heads if fp8_storage else None
    runtimes = [
        embedding_impl.EngramRuntime(16, defer_grad_transfer=True, communication_workspace_mb=1)
        for _ in range(2)
    ]
    groups = []
    for runtime, backend in zip(runtimes, ('symmetric', 'nccl')):
        modules = []
        for size, ranges in zip(sizes, column_ranges):
            module = EPShardedMultiTableEmbedding(
                config,
                (size,),
                width,
                config.init_method,
                ep_group=dist.group.WORLD,
                fp8_storage=fp8_storage,
                communication_backend=backend,
                column_ranges=ranges,
            ).cuda()
            runtime.attach(module)
            modules.append(module)
        # As in training, attach the producer before DDP binds its FP32 targets.
        for module in modules:
            weight = module.tables[0].weight
            weight.main_grad = torch.zeros(weight.shape, device='cuda', dtype=torch.float32)
            weight.grad_added_to_main_grad = False
        groups.append(modules)
    runtime, reference_runtime = runtimes
    modules, references = groups
    parameters = [[module.tables[0].weight for module in group] for group in groups]
    sources = [
        torch.empty((tokens, heads, 1), device='cuda', dtype=torch.int64)
        for _ in range(microbatches * 2)
    ]
    grad_shape = (
        ((tokens + 31) // 32 * 32, width * heads) if fp8_storage else (tokens, heads, 1, width)
    )
    gradients = [torch.empty(grad_shape, device='cuda', dtype=torch.bfloat16) for _ in sources]
    compute = torch.cuda.Stream()
    compute.wait_stream(torch.cuda.current_stream())
    graphs = [torch.cuda.CUDAGraph() for _ in range(3)]
    errors, snapshots = [], []

    def check_rejection(label, operation):
        try:
            operation()
        except RuntimeError:
            pass
        else:
            errors.append(f'{label}: invalid graph state was accepted')

    def update_inputs(epoch):
        positions = torch.arange(tokens)[:, None]
        columns = torch.arange(heads)[None, :]
        for index, (source, gradient) in enumerate(zip(sources, gradients)):
            microbatch, table_id = divmod(index, 2)
            if epoch == 0:
                values = positions * 7 + columns + rank * 3 + microbatch * 5
            else:
                values = torch.where(positions < 33, columns + microbatch, positions + rank)
            ranges = column_ranges[table_id]
            offsets = torch.tensor([offset for offset, _ in ranges])
            lengths = torch.tensor([length for _, length in ranges])
            source.copy_((values % lengths + offsets).unsqueeze(-1))
            generator = torch.Generator().manual_seed(3101 + rank * 37 + index * 7 + epoch)
            values = torch.randn((tokens, heads, width), generator=generator).bfloat16()
            gradient.fill_(7)
            if fp8_storage:
                gradient[:tokens].copy_(values.reshape(tokens, width * heads))
            else:
                gradient.copy_(values.unsqueeze(-2))
        with torch.no_grad():
            for table_id, size in enumerate(sizes):
                full = torch.arange(size * width).reshape(size, width)
                full = (
                    ((full * 7 + table_id * 13 + epoch * 31) % 127 - 63).float() * (2**epoch / 16)
                ).bfloat16()
                for group in groups:
                    table = group[table_id].tables[0]
                    local = torch.zeros(table.weight.shape, device='cuda', dtype=torch.bfloat16)
                    local[: table.local_num_embeddings].copy_(full[table.row_start : table.row_end])
                    if fp8_storage:
                        copy_tensor_to_quantized_param(table.weight, local)
                    else:
                        table.weight.copy_(local)

    def output_snapshot(output, include_columnwise=True):
        result = {'values': (output.dequantize() if fp8_storage else output).detach().cpu()}
        if fp8_storage:
            names = ['_rowwise_data', '_rowwise_scale_inv']
            if include_columnwise:
                names.extend(('_columnwise_data', '_columnwise_scale_inv'))
            result.update((name, getattr(output, name).detach().cpu().clone()) for name in names)
        return result

    def reference_step(clear, backward=True):
        if clear:
            for weight in parameters[1]:
                weight.main_grad.fill_(0.25)
        tickets = reference_runtime.prepare(
            [(references[index % 2], source) for index, source in enumerate(sources)]
        )
        outputs = []
        for microbatch in range(microbatches):
            current = [
                reference_runtime.consume(
                    tickets[microbatch * 2 + table_id], output_width, needs_wgrad=True
                )
                for table_id in range(2)
            ]
            outputs.extend(current)
            if backward:
                for table_id in (1, 0):
                    output = current[table_id].dequantize() if fp8_storage else current[table_id]
                    output.backward(gradients[microbatch * 2 + table_id])
                    reference_runtime.finish_deferred_gradients()
        reference_runtime.finish_table_reads()
        observed = [output_snapshot(output, include_columnwise=backward) for output in outputs]
        grads = [weight.main_grad.detach().cpu().clone() for weight in parameters[1]]
        reference_runtime.reset()
        return observed, grads

    try:
        with torch.cuda.stream(compute):
            update_inputs(0)
            lookups = [
                (modules[index % 2], source, output_width, True)
                for index, source in enumerate(sources)
            ]
            original_budget = runtime.budget
            try:
                runtime.budget = 1
                try:
                    runtime.prepare_graph(lookups, backward_rounds=backward_rounds)
                except ValueError as error:
                    if 'exceeding budget' not in str(error):
                        errors.append(f'fixed buffer budget rejected for wrong reason: {error}')
                else:
                    errors.append('fixed buffers were accepted with a one-byte runtime budget')
            finally:
                runtime.budget = original_budget
            tickets = runtime.prepare_graph(lookups, backward_rounds=backward_rounds)

        if not runtime.used == runtime.resident == runtime.graph_buffer_bytes <= runtime.budget:
            errors.append('fixed buffer accounting did not match resident allocation/budget')

        slots = [runtime.graph_slots[module] for module in modules]
        plans = [plan for pair in slots for plan in pair]
        if len({plan.owner_workspace.data_ptr() for plan in plans}) != 1:
            errors.append('owner arena was not shared across both tables and ring slots')
        for table_id, pair in enumerate(slots):
            if len(pair) != 2 or pair[0].unique_grad.data_ptr() != pair[1].unique_grad.data_ptr():
                errors.append(f'table={table_id}: ring slots did not share one gradient source')
        if slots[0][0].unique_grad.data_ptr() == slots[1][0].unique_grad.data_ptr():
            errors.append('distinct tables incorrectly shared their gradient sources')
        for name in (
            'hash_ids',
            'mapping',
            'requester_order',
            'payload',
            'owner_rows',
            'owner_order',
        ):
            if len({getattr(plan, name).data_ptr() for plan in plans}) != len(plans):
                errors.append(f'live ring slots shared persistent {name} storage')

        def schedule(clear, validate_state=False):
            if clear:
                for weight in parameters[0]:
                    weight.main_grad.fill_(0.25)
            runtime.begin_graph_step()
            for index in range(2):
                runtime.prefetch_ticket(tickets[index])
            outputs = []
            for microbatch in range(microbatches):
                if microbatch + 1 < microbatches:
                    for table_id in range(2):
                        runtime.prefetch_ticket(tickets[(microbatch + 1) * 2 + table_id])
                if microbatch == 0:
                    # Leave delivery pending while the next microbatch approaches
                    # the shared gradient source; correctness has no timing threshold.
                    with torch.cuda.stream(runtime.stream):
                        torch.cuda._sleep(100_000)
                current = [
                    runtime.consume(
                        tickets[microbatch * 2 + table_id], output_width, needs_wgrad=True
                    )
                    for table_id in range(2)
                ]
                outputs.extend(current)
                if validate_state and microbatch == 0:
                    check_rejection(
                        'double consume',
                        lambda: runtime.consume(tickets[0], output_width, needs_wgrad=True),
                    )
                    check_rejection(
                        'ring reuse before backward', lambda: runtime.prefetch_ticket(tickets[4])
                    )
                for table_id in (1, 0):
                    output = current[table_id].dequantize() if fp8_storage else current[table_id]
                    output.backward(gradients[microbatch * 2 + table_id])
            runtime.finish_deferred_gradients()
            runtime.finish_table_reads()
            # Read immediately after finalization on compute: a later CPU copy
            # alone could conceal owner writes that were never joined here.
            grads = [weight.main_grad.clone() for weight in parameters[0]]
            return outputs, grads

        with torch.cuda.stream(compute):
            for warmup in range(3):
                schedule(True, validate_state=warmup == 0)
        torch.cuda.current_stream().wait_stream(compute)
        torch.cuda.synchronize()
        captured = []
        for graph, clear in zip(graphs, (True, False)):
            with torch.cuda.graph(graph, stream=compute):
                captured.append(schedule(clear))
        if runtime.stream is None or runtime.stream == compute:
            errors.append('lookup communication did not use a separate stream')
        for repetition in range(2):
            for epoch in range(2):
                with torch.cuda.stream(compute):
                    update_inputs(epoch)
                for index, clear in enumerate((True, False)):
                    with torch.cuda.stream(compute):
                        graphs[index].replay()
                    torch.cuda.current_stream().wait_stream(compute)
                    outputs, grads = captured[index]
                    actual_outputs = [output_snapshot(output) for output in outputs]
                    actual_grads = [grad.detach().cpu().clone() for grad in grads]
                    expected_outputs, expected_grads = reference_step(clear)
                    label = f'repetition={repetition}, epoch={epoch}, reset={clear}'
                    for lookup, (actual, expected) in enumerate(
                        zip(actual_outputs, expected_outputs)
                    ):
                        for name in expected:
                            if not torch.equal(actual[name], expected[name]):
                                errors.append(f'{label}, lookup={lookup}: NCCL differs for {name}')
                    for table_id, (actual, expected) in enumerate(
                        zip(actual_grads, expected_grads)
                    ):
                        if not torch.equal(actual, expected):
                            errors.append(f'{label}, table={table_id}: FP32 gradient differs')
                    snapshots.append((actual_outputs, actual_grads))
                    if any(weight.grad is not None for weight in parameters[0]):
                        errors.append(f'{label}: deferred backward materialized param.grad')
                    runtime.reset()
        midpoint = len(snapshots) // 2
        for index, (first, second) in enumerate(zip(snapshots[:midpoint], snapshots[midpoint:])):
            for lookup, (left, right) in enumerate(zip(first[0], second[0])):
                for name in left:
                    if not torch.equal(left[name], right[name]):
                        errors.append(f'sequence replay {index}, lookup={lookup}: {name} differs')
            for table_id, (left, right) in enumerate(zip(first[1], second[1])):
                if not torch.equal(left, right):
                    errors.append(f'sequence replay {index}, table={table_id}: gradient differs')

        def forward_only():
            for weight in parameters[0]:
                weight.main_grad.fill_(0.25)
            runtime.begin_graph_step()
            # With no explicit prefetch or autograd edge, consume must fetch on
            # demand and release a ring slot after its output has been produced.
            outputs = [
                runtime.consume(ticket, output_width, needs_wgrad=True) for ticket in tickets
            ]
            runtime.finish_table_reads()
            return outputs, [weight.main_grad.clone() for weight in parameters[0]]

        with torch.no_grad(), torch.cuda.stream(compute):
            for _ in range(3):
                forward_only()
        torch.cuda.synchronize()
        with torch.no_grad(), torch.cuda.graph(graphs[2], stream=compute):
            forward_outputs, forward_grads = forward_only()
        for epoch in range(2):
            with torch.cuda.stream(compute):
                update_inputs(epoch)
                graphs[2].replay()
            torch.cuda.current_stream().wait_stream(compute)
            actual_outputs = [
                output_snapshot(output, include_columnwise=False) for output in forward_outputs
            ]
            actual_grads = [gradient.detach().cpu().clone() for gradient in forward_grads]
            with torch.no_grad():
                expected_outputs, expected_grads = reference_step(True, backward=False)
            for lookup, (actual, expected) in enumerate(zip(actual_outputs, expected_outputs)):
                for name in expected:
                    if not torch.equal(actual[name], expected[name]):
                        errors.append(
                            f'forward-only epoch={epoch}, lookup={lookup}: {name} differs'
                        )
            if any(not torch.equal(a, b) for a, b in zip(actual_grads, expected_grads)):
                errors.append(f'forward-only epoch={epoch}: main_grad was modified')
            runtime.reset()

        # Destroy every graph before testing storage invalidation; no compiled
        # node may keep using a deliberately rebound input or gradient target.
        torch.cuda.synchronize()
        for graph in graphs:
            graph.reset()
        for label, owner, name in (
            ('source', tickets[0], 'hash_ids'),
            ('main_grad', parameters[0][0], 'main_grad'),
            ('shared gradient', slots[0][0], 'unique_grad'),
        ):
            original = getattr(owner, name)
            try:
                setattr(owner, name, original.clone())
                check_rejection(f'{label} rebinding', runtime.reset)
            finally:
                setattr(owner, name, original)
            runtime.reset()
    finally:
        _report_engram_graph_cleanup(
            rank, f'fixed_runtime[rounds={backward_rounds},fp8={fp8_storage}]'
        )
        torch.cuda.synchronize()
        for graph in graphs:
            graph.reset()
        for manager in runtimes:
            manager.close()
    rank_errors = [None] * peers
    dist.all_gather_object(rank_errors, errors)
    assert not any(rank_errors), rank_errors


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='Symmetric transport needs Blackwell')
@pytest.mark.parametrize('fp8_storage', [False, True], ids=['bf16', 'mxfp8'])
def test_engram_named_graph_schedules_replay(fp8_storage):
    """Train/eval graphs reuse two slots per table while retaining distinct inputs."""
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    Utils.initialize_distributed()
    peers, rank = dist.get_world_size(), dist.get_rank()
    if peers not in (2, 4):
        pytest.skip('Requires two or four row shards')
    config = _config()
    config.params_dtype = torch.bfloat16
    config.gradient_accumulation_fusion = True
    sizes, width, tokens, heads = (67, 97), 32, 35, 2
    output_width = width * heads if fp8_storage else None
    runtime = embedding_impl.EngramRuntime(
        16, defer_grad_transfer=True, communication_workspace_mb=1
    )
    modules = []
    graphs = {stage: torch.cuda.CUDAGraph() for stage in ('training', 'validation')}
    compute = torch.cuda.Stream()
    caller = torch.cuda.current_stream()
    compute.wait_stream(caller)
    errors = []

    def reject(label, operation, error_type=RuntimeError):
        try:
            operation()
        except error_type:
            pass
        else:
            errors.append(f'{label}: invalid schedule accepted')

    def ids_for(peer, epoch, index, table_id, stage):
        position = torch.arange(tokens)[:, None]
        head = torch.arange(heads)[None, :]
        offset = 19 if stage == 'validation' else 0
        return (
            (position * 3 + head + peer * 5 + index + epoch * 7 + offset) % sizes[table_id]
        ).unsqueeze(-1)

    try:
        with torch.cuda.stream(compute):
            for size in sizes:
                module = EPShardedMultiTableEmbedding(
                    config,
                    (size,),
                    width,
                    config.init_method,
                    ep_group=dist.group.WORLD,
                    fp8_storage=fp8_storage,
                    communication_backend='symmetric',
                ).cuda()
                runtime.attach(module)
                weight = module.tables[0].weight
                weight.main_grad = torch.zeros(weight.shape, device='cuda', dtype=torch.float32)
                weight.grad_added_to_main_grad = False
                modules.append(module)
            sources = {
                'training': [
                    torch.empty((tokens, heads, 1), device='cuda', dtype=torch.int64)
                    for _ in range(8)
                ],
                # Four views retain one allocation: charge its capacity only once.
                'validation': list(
                    torch.empty((4, tokens, heads, 1), device='cuda', dtype=torch.int64).unbind()
                ),
            }
            lookup = lambda stage: [
                (modules[i % 2], ids, output_width, True) for i, ids in enumerate(sources[stage])
            ]
            training = runtime.prepare_graph(lookup('training'), schedule='training')
            original_slots = {module: tuple(runtime.graph_slots[module]) for module in modules}
            original_stream, original_bytes, original_inputs = (
                runtime.stream,
                runtime.graph_buffer_bytes,
                runtime.graph_input_bytes,
            )
            budget = runtime.budget
            runtime.budget = 1
            try:
                reject(
                    'new stage budget',
                    lambda: runtime.prepare_graph(lookup('validation'), schedule='validation'),
                    ValueError,
                )
            finally:
                runtime.budget = budget
            if (
                runtime.graph_schedule != 'training'
                or runtime.graph_tickets is not training
                or runtime.graph_buffer_bytes != original_bytes
            ):
                errors.append('failed preparation modified the selected schedule or accounting')
            validation = runtime.prepare_graph(lookup('validation'), schedule='validation')
            extra = sources['validation'][0].untyped_storage().nbytes()
            if (
                runtime.graph_buffer_bytes != original_bytes + extra
                or runtime.graph_input_bytes != original_inputs + extra
            ):
                errors.append('named source storage was omitted or counted once per view')
            runtime.prepare_graph(lookup('validation'), schedule='validation_alias')
            if runtime.graph_buffer_bytes != original_bytes + extra:
                errors.append('aliased named inputs were counted twice')
            if runtime.stream is not original_stream or any(
                tuple(runtime.graph_slots[m]) != original_slots[m] for m in modules
            ):
                errors.append('a new schedule reallocated prepared slots/transport stream')
            reject(
                'duplicate key',
                lambda: runtime.prepare_graph(lookup('training'), schedule='training'),
            )
            reject(
                'different rounds',
                lambda: runtime.prepare_graph(
                    lookup('validation'), schedule='wrong_rounds', backward_rounds=1
                ),
                ValueError,
            )
            incompatible = [
                (modules[0], sources['validation'][0][:-1], output_width, True),
                (modules[1], sources['validation'][1], output_width, True),
            ]
            reject(
                'different shape',
                lambda: runtime.prepare_graph(incompatible, schedule='wrong_shape'),
                ValueError,
            )
            incompatible = [
                (m, ids[:-1] if rank == 0 else ids, w, needs_wgrad)
                for m, ids, w, needs_wgrad in lookup('validation')
            ]
            reject(
                'rank-dependent shape',
                lambda: runtime.prepare_graph(incompatible, schedule='rank_mismatch'),
                ValueError,
            )
            incompatible = [(m, ids, w, False) for m, ids, w, _ in lookup('validation')]
            reject(
                'different gradient format',
                lambda: runtime.prepare_graph(incompatible, schedule='wrong_gradient'),
                ValueError,
            )
            reject(
                'missing table',
                lambda: runtime.prepare_graph(lookup('validation')[:1], schedule='missing_table'),
                ValueError,
            )
            if runtime.select_graph_schedule('training') is not training:
                errors.append('selection replaced the training tickets')
            reject('unknown stage', lambda: runtime.select_graph_schedule('absent'), KeyError)

        def update(epoch):
            expected_tables = []
            with torch.no_grad():
                for table_id, module in enumerate(modules):
                    table = module.tables[0]
                    padded = (sizes[table_id] + 31) // 32 * 32
                    full = torch.zeros((padded, width), device='cuda', dtype=torch.bfloat16)
                    values = torch.arange(sizes[table_id] * width, device='cuda').view(
                        sizes[table_id], width
                    )
                    full[: sizes[table_id]].copy_(
                        ((values + epoch * 11 + table_id * 3) % 63 - 31).float() / 16
                    )
                    local = torch.zeros(table.weight.shape, device='cuda', dtype=torch.bfloat16)
                    local[: table.local_num_embeddings].copy_(full[table.row_start : table.row_end])
                    if fp8_storage:
                        copy_tensor_to_quantized_param(table.weight, local)
                        full = embedding_impl._mxfp8_quantizer()(full).dequantize()
                    else:
                        table.weight.copy_(local)
                    expected_tables.append(full)
                for stage, inputs in sources.items():
                    for index, ids in enumerate(inputs):
                        ids.copy_(ids_for(rank, epoch, index, index % 2, stage))
            return expected_tables

        def run(stage, check_state=False):
            tickets = runtime.graph_tickets
            for module in modules:
                module.tables[0].weight.main_grad.zero_()
            runtime.begin_graph_step()
            if check_state:
                reject('active switch', lambda: runtime.select_graph_schedule('validation'))
                reject('inactive ticket', lambda: runtime.prefetch_ticket(validation[0]))
            outputs = []
            for index, ticket in enumerate(tickets):
                value = runtime.consume(ticket, output_width, needs_wgrad=True)
                value = value.dequantize() if fp8_storage else value
                outputs.append(value.detach().clone())
                if stage == 'training':
                    value.backward(torch.full_like(value, (index + 1) / 8))
            runtime.finish_deferred_gradients()
            runtime.finish_table_reads()
            return outputs, [m.tables[0].weight.main_grad.clone() for m in modules]

        captured = {}
        for stage in graphs:
            runtime.select_graph_schedule(stage)
            with torch.cuda.stream(compute):
                update(0)
                with torch.no_grad() if stage == 'validation' else nullcontext():
                    for iteration in range(2):
                        run(stage, check_state=stage == 'training' and iteration == 0)
            torch.cuda.synchronize()
            with torch.no_grad() if stage == 'validation' else nullcontext():
                with torch.cuda.graph(graphs[stage], stream=compute):
                    reject('capture switch', lambda: runtime.select_graph_schedule(stage))
                    captured[stage] = run(stage)
        for epoch, stage in enumerate(
            ('training', 'validation', 'training', 'validation', 'training')
        ):
            runtime.select_graph_schedule(stage)
            compute.wait_stream(caller)
            with torch.cuda.stream(compute):
                expected_tables = update(epoch)
                graphs[stage].replay()
            caller.wait_stream(compute)
            outputs, gradients = captured[stage]
            for index, output in enumerate(outputs):
                table_id = index % 2
                ids = ids_for(rank, epoch, index, table_id, stage).reshape(-1)
                rows = expected_tables[table_id].cpu()[ids]
                expected = torch.zeros(output.shape, dtype=torch.bfloat16)
                if fp8_storage:
                    expected[:tokens].copy_(rows.reshape(tokens, width * heads))
                else:
                    expected.copy_(rows.reshape(tokens, heads, 1, width))
                if not torch.equal(output.cpu(), expected):
                    errors.append(
                        f'{stage}, epoch={epoch}, lookup={index}: stale inputs/weights or padding'
                    )
            for table_id, gradient in enumerate(gradients):
                table = modules[table_id].tables[0]
                expected = torch.zeros((sizes[table_id], width), dtype=torch.float32)
                if stage == 'training':
                    for peer in range(peers):
                        for index in range(table_id, len(sources[stage]), 2):
                            ids = ids_for(peer, epoch, index, table_id, stage).reshape(-1)
                            expected.index_add_(
                                0, ids, torch.full((ids.numel(), width), (index + 1) / 8)
                            )
                local = torch.zeros(table.weight.shape, dtype=torch.float32)
                local[: table.local_num_embeddings].copy_(expected[table.row_start : table.row_end])
                if not torch.equal(gradient.cpu(), local):
                    errors.append(f'{stage}, epoch={epoch}, table={table_id}: gradient differs')
            runtime.reset()
        torch.cuda.synchronize()
        for graph in graphs.values():
            graph.reset()
        runtime.select_graph_schedule('training')
        original = validation[0].hash_ids
        try:
            validation[0].hash_ids = original.clone()
            reject('inactive source rebound', lambda: runtime.select_graph_schedule('validation'))
            if runtime.graph_schedule != 'training':
                errors.append('failed selection changed the active key')
        finally:
            validation[0].hash_ids = original
        runtime.select_graph_schedule('validation')
    finally:
        _report_engram_graph_cleanup(rank, f'named_schedules[fp8={fp8_storage}]')
        torch.cuda.synchronize()
        for graph in graphs.values():
            graph.reset()
        runtime.close()
    rank_errors = [None] * peers
    dist.all_gather_object(rank_errors, errors)
    assert not any(rank_errors), rank_errors


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='MXFP8 and symmetric transport need Blackwell')
@pytest.mark.parametrize('prefetch', [False, True], ids=['on_demand', 'lookahead'])
def test_engram_full_graph_ddp_optimizer_replays(monkeypatch, prefetch):
    """Capture AG/copy-back, Engram F/B and replica RS; keep optimizer outside."""
    from functools import partial

    import megatron.core.distributed.param_and_grad_buffer as buffer_impl
    from megatron.core.full_cuda_graph import FullCudaGraphWrapper, get_shared_capture_stream
    from megatron.core.process_groups_config import create_row_parallel_groups
    from megatron.core.transformer.cuda_graphs import is_graph_capturing
    from tests.unit_tests.test_utilities import restore_process_state, snapshot_process_state

    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    pytest.importorskip('emerging_optimizers.orthogonalized_optimizers.sinkhorn_utils')
    Utils.initialize_distributed()
    if dist.get_world_size() != 4:
        pytest.skip('Requires exactly four GPUs: two row shards and two replicas')
    Utils.initialize_model_parallel(expert_model_parallel_size=4)
    rank = dist.get_rank()
    errors, branches = [], []
    wrapper = None
    caller = torch.cuda.current_stream()
    compute = get_shared_capture_stream()
    compute.wait_stream(caller)

    # No hybridEP backend. EP4 intentionally differs from the independent Engram grid.
    pg = ProcessGroupCollection.use_mpu_process_groups()
    pg.engram, pg.engram_dp = create_row_parallel_groups(
        pg.dp_cp, 2, world_group=dist.group.WORLD, name='ENGRAM_FULL_GRAPH_DDP_TEST'
    )
    pg.parameter_replica_groups = {'engram': pg.engram_dp}
    sizes, width, heads, tokens, microbatches = (129, 65), 32, 2, 35, 4
    output_width = width * heads
    config = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=False,
        gradient_accumulation_fusion=True,
        fp8='e4m3',
        fp8_recipe=Fp8Recipe.mxfp8,
        fp8_param=True,
        deterministic_mode=True,
        cuda_graph_impl='full_iteration',
    )

    def ids_for(peer, step, microbatch, table_id):
        position = torch.arange(tokens)[:, None]
        head = torch.arange(heads)[None, :]
        values = torch.where(position < 30, head + peer, position * 7 + head + peer)
        return ((values + microbatch * 3 + step * 5) % sizes[table_id]).unsqueeze(-1)

    def coefficient(peer, step, microbatch, table_id):
        # Exactly representable BF16 values make the independent sum oracle exact.
        return (peer + 1) * (step + 1) * (microbatch + 1) * (table_id + 1) / 16

    def snapshot(tensor):
        return tensor.detach().cpu().clone()

    def check_equal(label, left, right):
        if not torch.equal(left, right):
            errors.append(label)

    process_state = snapshot_process_state()
    try:
        with torch.cuda.stream(compute):
            # Match training's full-iteration graph RNG setup, even after another test.
            model_parallel_cuda_manual_seed(123, use_cudagraphable_rng=True, force_reset_rng=True)
            for backend in ('nccl', 'symmetric'):
                torch.manual_seed(123)
                model = torch.nn.Module()
                model.config = config
                model.embeddings = torch.nn.ModuleList(
                    [
                        EPShardedMultiTableEmbedding(
                            config,
                            (size,),
                            width,
                            config.init_method,
                            ep_group=pg.engram,
                            tp_group=pg.tp,
                            expt_dp_group=pg.engram_dp,
                            fp8_storage=True,
                            communication_backend=backend,
                        ).cuda()
                        for size in sizes
                    ]
                )
                runtime = embedding_impl.EngramRuntime(
                    16, defer_grad_transfer=True, communication_workspace_mb=1
                )
                weights = [module.tables[0].weight for module in model.embeddings]
                for module, weight in zip(model.embeddings, weights):
                    weight.parallel_domain = 'engram'
                    runtime.attach(module)
                tag_params_for_buffer_routing([model], use_sinkhorn_for_embeddings=True)
                ddp = DistributedDataParallel(
                    config,
                    DistributedDataParallelConfig(
                        grad_reduce_in_fp32=True,
                        overlap_grad_reduce=True,
                        overlap_param_gather=True,
                        use_distributed_optimizer=True,
                        use_layer_wise_param_layout=True,
                        fp8_param_gather=True,
                        reuse_grad_buf_for_mxfp8_param_ag=True,
                    ),
                    model,
                    disable_bucketing=True,
                    pg_collection=pg,
                )
                optimizer_config = OptimizerConfig(
                    optimizer='muon',
                    bf16=True,
                    lr=0.02,
                    weight_decay=0.0,
                    clip_grad=0.0,
                    muon_use_sinkhorn=True,
                    use_distributed_optimizer=True,
                    use_layer_wise_param_layout=True,
                    overlap_param_gather=True,
                )
                optimizer = LayerWiseDistributedOptimizer(
                    [
                        Sinkhorn(
                            [
                                {
                                    'params': weights,
                                    'parallel_domain': 'engram',
                                    'is_expert_parallel': False,
                                }
                            ],
                            lr=0.02,
                        )
                    ],
                    optimizer_config,
                    pg_collection=pg,
                    model_chunks=[ddp],
                )
                # Real optimizer-owned FP32 masters; no replacement main_grad tensors.
                for table_id, module in enumerate(model.embeddings):
                    table = module.tables[0]
                    main = getattr(table.weight, 'main_param', None)
                    if main is not None:
                        if main.dtype != torch.float32:
                            errors.append(f'{backend}: master is not FP32')
                        full = torch.arange(sizes[table_id] * width).view(sizes[table_id], width)
                        full = ((full * 7 + table_id * 13) % 127 - 63).float() / 16
                        with torch.no_grad():
                            main.zero_()
                            main[: table.local_num_embeddings].copy_(
                                full[table.row_start : table.row_end]
                            )
                    expected_owner = table_id % pg.engram_dp.size()
                    if (main is not None) != (pg.engram_dp.rank() == expected_owner):
                        errors.append(f'{backend}: unexpected optimizer owner for table {table_id}')
                sources = [
                    torch.zeros((tokens, heads, 1), device='cuda', dtype=torch.int64)
                    for _ in range(2 * microbatches)
                ]
                gradients = [
                    torch.empty((64, output_width), device='cuda', dtype=torch.bfloat16)
                    for _ in sources
                ]
                branch = dict(
                    name=backend,
                    model=model,
                    runtime=runtime,
                    ddp=ddp,
                    optimizer=optimizer,
                    weights=weights,
                    sources=sources,
                    gradients=gradients,
                )
                branches.append(branch)
                # Preparation may publish initialization. Do it ONCE, before the
                # warmup/capture step boundary; never consume a step's pending AG here.
                if backend == 'symmetric':
                    branch['tickets'] = runtime.prepare_graph(
                        [
                            (model.embeddings[i % 2], source, output_width, True)
                            for i, source in enumerate(sources)
                        ],
                        backward_rounds=4,
                    )
                ddp.finish_pending_param_sync()
                ddp.reset_param_sync_dispatch_state()
                branch['addresses'] = [
                    (
                        w._rowwise_data.data_ptr(),
                        w._rowwise_scale_inv.data_ptr(),
                        w.main_grad.data_ptr(),
                    )
                    for w in weights
                ]

        # Transparent instrumentation: every original collective/copy-back still runs.
        # The fixed CUDA counters are captured GPU operations, so replay increments
        # them without relying on Python call counters. This is not a perf benchmark.
        ag_targets, rs_inputs = {}, {}
        capture_calls = []
        for branch in branches:
            buckets = [
                b for g in branch['ddp'].bucket_groups_by_domain['engram'] for b in g.buckets
            ]
            branch['buckets'] = buckets
            branch['counters'] = torch.zeros((len(buckets), 3), device='cuda', dtype=torch.int64)
            indices = {id(bucket): index for index, bucket in enumerate(buckets)}
            for index, bucket in enumerate(buckets):
                if not bucket.reuse_grad_buffer_for_param_ag:
                    errors.append(f'{branch["name"]}: parameter gather did not reuse grad storage')
                if (
                    bucket.param_data.untyped_storage().data_ptr()
                    != bucket.grad_data.untyped_storage().data_ptr()
                ):
                    errors.append(f'{branch["name"]}: parameter and gradient buffers do not alias')
                # Use tensor start addresses: several buckets can share one storage.
                ag_targets[bucket.param_data.data_ptr()] = (branch, index)
                rs_inputs[bucket.grad_data.data_ptr()] = (branch, index)
            for group in branch['ddp'].bucket_groups_by_domain['engram']:
                original = group._post_param_sync
                rows = tuple(indices[id(bucket)] for bucket in group.buckets)

                def post_sync(*args, _original=original, _branch=branch, _rows=rows, **kwargs):
                    for index in _rows:
                        _branch['counters'][index, 1].add_(1)
                        capture_calls.append(
                            (
                                'copyback',
                                _branch['name'],
                                index,
                                torch.cuda.is_current_stream_capturing(),
                            )
                        )
                    return _original(*args, **kwargs)

                monkeypatch.setattr(group, '_post_param_sync', post_sync)
        real_ag, real_rs = buffer_impl.dist_all_gather_func, buffer_impl.dist_reduce_scatter_func

        def counted_ag(output, input, *args, **kwargs):
            entry = ag_targets.get(output.data_ptr())
            if entry is not None:
                branch, index = entry
                branch['counters'][index, 0].add_(1)
                capture_calls.append(
                    ('ag', branch['name'], index, torch.cuda.is_current_stream_capturing())
                )
            return real_ag(output, input, *args, **kwargs)

        def counted_rs(output, input, *args, **kwargs):
            entry = rs_inputs.get(input.data_ptr())
            if entry is not None:
                branch, index = entry
                branch['counters'][index, 2].add_(1)
                capture_calls.append(
                    ('rs', branch['name'], index, torch.cuda.is_current_stream_capturing())
                )
            return real_rs(output, input, *args, **kwargs)

        monkeypatch.setattr(buffer_impl, 'dist_all_gather_func', counted_ag)
        monkeypatch.setattr(buffer_impl, 'dist_reduce_scatter_func', counted_rs)

        def train_forward_backward(branch, **unused):
            runtime, ddp = branch['runtime'], branch['ddp']
            if branch['name'] == 'symmetric':
                # With FullCudaGraphWrapper, this callback runs during capture:
                # LayerWise master staging, real AG, TE copy-back, staging zero.
                runtime.begin_graph_step()
                tickets = branch['tickets']
            else:
                tickets = runtime.prepare(
                    [
                        (branch['model'].embeddings[i % 2], source)
                        for i, source in enumerate(branch['sources'])
                    ]
                )
            if prefetch:
                for ticket in tickets[:2]:
                    runtime.prefetch_ticket(ticket)
            outputs = []
            for microbatch in range(microbatches):
                if prefetch and microbatch + 1 < microbatches:
                    for ticket in tickets[(microbatch + 1) * 2 : (microbatch + 2) * 2]:
                        runtime.prefetch_ticket(ticket)
                current = [
                    runtime.consume(tickets[microbatch * 2 + table], output_width)
                    for table in range(2)
                ]
                decoded = [output.dequantize() for output in current]
                outputs.extend(value.detach().clone() for value in decoded)
                for table_id in (1, 0):
                    decoded[table_id].backward(branch['gradients'][microbatch * 2 + table_id])
                    # Keep the independent NCCL oracle's FP32 add order identical.
                    if branch['name'] == 'nccl':
                        runtime.finish_deferred_gradients()
            # Match finalize_model_grads inside the captured forward/backward schedule.
            # start alone must not launch deferred buckets. finish publishes them once.
            ddp.start_grad_sync()
            ddp.finish_grad_sync()
            runtime.finish_table_reads()
            owned_grads = {
                table_id: weight.main_grad.clone()
                for table_id, weight in enumerate(branch['weights'])
                if getattr(weight, 'main_param', None) is not None
            }
            return {'outputs': outputs, 'owned_grads': owned_grads}

        candidate = branches[1]
        wrapper = FullCudaGraphWrapper(
            partial(train_forward_backward, candidate), cuda_graph_warmup_steps=1
        )
        wrapper.reset_cuda_graph()
        if is_graph_capturing():
            errors.append('unexpected local/TE Python capture flag before full wrapper')

        def begin_step(branch, step):
            # This is train_step's wrapper-external lifecycle. LayerWise stages
            # masters inside DDP start_param_sync; do not add ensure_params_ready here.
            # Counter initialization and independent reference quantization run
            # on the caller stream. Join those before any following step work.
            compute.wait_stream(caller)
            branch['ddp'].zero_grad_buffer()
            branch['optimizer'].zero_grad()
            for index, (source, gradient) in enumerate(zip(branch['sources'], branch['gradients'])):
                microbatch, table_id = divmod(index, 2)
                source.copy_(ids_for(rank, step, microbatch, table_id))
                gradient.fill_(7)
                gradient[:tokens].fill_(coefficient(rank, step, microbatch, table_id))
            branch['counters'].zero_()
            if any(
                g.param_gather_handle is not None or g.param_gather_dispatched
                for g in branch['ddp'].all_bucket_groups
            ):
                errors.append(f'{branch["name"]}: AG already consumed/dispatched before step')

        def run_candidate():
            return wrapper(
                model=[candidate['ddp']],
                data_iterator=None,
                num_microbatches=microbatches,
                seq_length=tokens,
                forward_only=False,
            )

        # One real warmup (including DDP) establishes first-batch readiness counts.
        # No optimizer update here. The next call is capture + immediate replay.
        with torch.cuda.stream(compute):
            for branch in branches:
                begin_step(branch, 0)
                train_forward_backward(branch) if branch['name'] == 'nccl' else run_candidate()

        expected_counter = [
            torch.ones_like(branch['counters'], device='cpu') for branch in branches
        ]
        previous_quantized = {}
        for step in range(3):
            results = []
            for branch in branches:
                with torch.cuda.stream(compute):
                    begin_step(branch, step)
                    result = (
                        train_forward_backward(branch)
                        if branch['name'] == 'nccl'
                        else run_candidate()
                    )
                caller.wait_stream(compute)
                results.append(
                    {
                        'outputs': [snapshot(value) for value in result['outputs']],
                        'owned_grads': {
                            i: snapshot(value) for i, value in result['owned_grads'].items()
                        },
                    }
                )
                branch_id = int(branch['name'] == 'symmetric')
                check_equal(
                    f'{branch["name"]}, step={step}: AG/copyback/RS count',
                    snapshot(branch['counters']),
                    expected_counter[branch_id],
                )
                if any(weight.grad is not None for weight in branch['weights']):
                    errors.append(f'{branch["name"]}, step={step}: dummy parameter gradient')
                for table_id, module in enumerate(branch['model'].embeddings):
                    table, weight = module.tables[0], module.tables[0].weight
                    actual_addresses = (
                        weight._rowwise_data.data_ptr(),
                        weight._rowwise_scale_inv.data_ptr(),
                        weight.main_grad.data_ptr(),
                    )
                    if actual_addresses != branch['addresses'][table_id]:
                        errors.append(f'{branch["name"]}, step={step}: storage rebound')
                    # Independent fresh quantization of the current real owner master.
                    expected_master = torch.zeros(weight.shape, device='cuda', dtype=torch.bfloat16)
                    if getattr(weight, 'main_param', None) is not None:
                        expected_master.copy_(weight.main_param.detach())
                    dist.broadcast(
                        expected_master,
                        dist.get_global_rank(pg.engram_dp, table_id % 2),
                        group=pg.engram_dp,
                    )
                    expected_param = embedding_impl._mxfp8_quantizer()(expected_master)
                    check_equal(
                        f'{branch["name"]}, step={step}, table={table_id}: stale FP8 bytes',
                        snapshot(weight._rowwise_data),
                        snapshot(expected_param._rowwise_data),
                    )
                    nrows = weight.shape[0]
                    check_equal(
                        f'{branch["name"]}, step={step}, table={table_id}: stale FP8 scales',
                        snapshot(weight._rowwise_scale_inv[:nrows, : width // 32]),
                        snapshot(expected_param._rowwise_scale_inv[:nrows, : width // 32]),
                    )
                    # The complete logical quantized representation must change
                    # after each optimizer step. Exponents need not change when
                    # E4M3 bytes do; requiring either detects swallowed updates.
                    fresh_representation = (
                        snapshot(expected_param._rowwise_data[: table.local_num_embeddings]),
                        snapshot(
                            expected_param._rowwise_scale_inv[
                                : table.local_num_embeddings, : width // 32
                            ]
                        ),
                    )
                    representation_key = (branch['name'], table_id)
                    if step > 0 and all(
                        torch.equal(previous, current)
                        for previous, current in zip(
                            previous_quantized[representation_key], fresh_representation
                        )
                    ):
                        errors.append(
                            f'{branch["name"]}, step={step}, table={table_id}: '
                            'optimizer update invisible after MXFP8 quantization'
                        )
                    previous_quantized[representation_key] = fresh_representation

                    # Build the forward oracle exclusively from the fresh owner
                    # master, never from model FP8 storage. This catches both
                    # backends reading an old table before a late publication.
                    expected_table = torch.zeros(
                        (sizes[table_id], width), device='cuda', dtype=torch.bfloat16
                    )
                    expected_table[table.row_start : table.row_end].copy_(
                        expected_param.dequantize()[: table.local_num_embeddings]
                    )
                    dist.all_reduce(expected_table, group=pg.engram)
                    expected_table = snapshot(expected_table)
                    for microbatch in range(microbatches):
                        ids = ids_for(rank, step, microbatch, table_id).reshape(-1)
                        actual_output = results[-1]['outputs'][microbatch * 2 + table_id]
                        expected_output = torch.zeros_like(actual_output)
                        expected_output[:tokens].copy_(
                            expected_table[ids].reshape(tokens, output_width)
                        )
                        check_equal(
                            f'{branch["name"]}, step={step}, table={table_id}, '
                            f'microbatch={microbatch}: independent forward including zero padding',
                            actual_output,
                            expected_output,
                        )

                    if table_id in results[-1]['owned_grads']:
                        expected_full = torch.zeros((sizes[table_id], width), dtype=torch.float32)
                        for peer in range(4):
                            for microbatch in range(microbatches):
                                ids = ids_for(peer, step, microbatch, table_id).reshape(-1)
                                values = torch.full(
                                    (ids.numel(), width),
                                    coefficient(peer, step, microbatch, table_id),
                                )
                                expected_full.index_add_(0, ids, values)
                        expected_full.div_(4)  # DDP scales by global DP, not replica size.
                        expected_local = torch.zeros(weight.shape, dtype=torch.float32)
                        expected_local[: table.local_num_embeddings] = expected_full[
                            table.row_start : table.row_end
                        ]
                        check_equal(
                            f'{branch["name"]}, step={step}, table={table_id}: gradient counted incorrectly',
                            results[-1]['owned_grads'][table_id],
                            expected_local,
                        )
            for index, (left, right) in enumerate(
                zip(results[0]['outputs'], results[1]['outputs'])
            ):
                check_equal(f'step={step}, lookup={index}: eager/graph output', left, right)
            for table_id in results[0]['owned_grads']:
                check_equal(
                    f'step={step}, table={table_id}: eager/graph FP32 gradient',
                    results[0]['owned_grads'][table_id],
                    results[1]['owned_grads'][table_id],
                )
            if step < 2:
                # Exactly two optimizer steps, outside the graph. The third forward
                # proves that the SECOND update is also visible without recapture.
                previous_masters = [
                    {
                        table_id: snapshot(weight.main_param)
                        for table_id, weight in enumerate(branch['weights'])
                        if getattr(weight, 'main_param', None) is not None
                    }
                    for branch in branches
                ]
                compute.wait_stream(caller)
                for branch in branches:
                    with torch.cuda.stream(compute):
                        if branch['optimizer'].prepare_grads():
                            errors.append(f'{branch["name"]}, step={step}: nonfinite gradient')
                        if not branch['optimizer'].step_with_ready_grads():
                            errors.append(f'{branch["name"]}, step={step}: optimizer rejected step')
                caller.wait_stream(compute)
                for branch_id, branch in enumerate(branches):
                    for table_id, previous in previous_masters[branch_id].items():
                        if torch.equal(previous, snapshot(branch['weights'][table_id].main_param)):
                            errors.append(
                                f'{branch["name"]}, step={step}, table={table_id}: master did not change'
                            )
                for table_id in results[0]['owned_grads']:
                    check_equal(
                        f'step={step}, table={table_id}: FP32 master update',
                        snapshot(branches[0]['weights'][table_id].main_param),
                        snapshot(branches[1]['weights'][table_id].main_param),
                    )
            # Do NOT call finish_grad_sync outside replay: its reduction is already
            # in the graph even though replay does not mutate Python readiness flags.
        for kind in ('ag', 'copyback', 'rs'):
            for index in range(len(candidate['buckets'])):
                count = capture_calls.count((kind, 'symmetric', index, True))
                if count != 1:
                    errors.append(f'capture did not contain exactly one {kind} for bucket {index}')
    finally:
        _report_engram_graph_cleanup(rank, f'full_ddp_optimizer[prefetch={prefetch}]')
        try:
            torch.cuda.synchronize()
            if wrapper is not None:
                wrapper.reset_cuda_graph()
            for branch in branches:
                branch['runtime'].close()
            Utils.destroy_model_parallel()
        finally:
            restore_process_state(process_state)
    rank_errors = [None] * dist.get_world_size()
    dist.all_gather_object(rank_errors, errors)
    assert not any(rank_errors), rank_errors


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='TE MXFP8 needs Blackwell')
@pytest.mark.parametrize('width', [32, 256])
@pytest.mark.parametrize('counts', [(0,), (37,), (5, 0, 17)])
def test_mxfp8_fused_lookup_pack(width, counts):
    """Gather bytes/scales into request order, including strided IDs and empty owners."""
    pytest.importorskip('transformer_engine.pytorch')
    pytest.importorskip('triton')
    torch.manual_seed(123)
    quantizer = embedding_impl._mxfp8_quantizer()
    weights = [
        quantizer(torch.randn(128, width, device='cuda', dtype=torch.bfloat16)) for _ in counts
    ]
    requests = torch.randint(0, 128, (sum(counts), 2), device='cuda')
    requests[:5, 1] = 0
    order = torch.randperm(sum(counts), device='cuda') if len(counts) > 1 else None
    fused = embedding_impl._mxfp8_pack_lookup(weights, requests[:, 1], order, counts, width)
    native = embedding_impl._mxfp8_pack_lookup(
        weights, requests[:, 1], order, counts, width, use_fused=False
    )
    assert torch.equal(fused, native)


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='TE MXFP8 needs Blackwell')
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('needs_wgrad', [False, True])
@pytest.mark.parametrize(
    'tokens,dim,heads,permuted',
    [
        (0, 32, 1, True),
        (1, 32, 1, False),
        (35, 32, 3, True),
        (65, 256, 2, True),
        (129, 96, 2, True),
        (32, 256, 1, False),
    ],
)
def test_mxfp8_fused_activation_matches_te(tokens, dim, heads, permuted, needs_wgrad, dtype):
    """Bit parity with native repack + TE dequantization/columnwise quantization."""
    pytest.importorskip('transformer_engine.pytorch')
    pytest.importorskip('triton')
    torch.manual_seed(123)
    rows = tokens * heads
    values = torch.randn(max(32, (rows + 31) // 32 * 32), dim, device='cuda')
    values *= torch.exp2(
        torch.randint(-10, 10, (values.shape[0], dim // 32), device='cuda')
    ).repeat_interleave(32, dim=1)
    values[:1] = 0
    weight = embedding_impl._mxfp8_quantizer()(values.to(dtype))
    packed = torch.cat(
        (weight._rowwise_data[:rows], weight._rowwise_scale_inv[:rows, : dim // 32]), dim=-1
    )
    if (tokens, dim, heads) == (32, 256, 1):
        # Exercise signed zero, FP8 subnormals/ties, tiny logical values and the
        # upper finite range. Each 32-channel group retains its own scale range.
        raw = torch.arange(rows * dim, device='cuda').reshape(rows, dim)
        packed[:, :dim] = ((raw % 127) | ((raw // 127 % 2) * 128)).to(torch.uint8)
        scales = (
            [0, 1, 3, 20, 80, 123, 127, 245]
            if dtype == torch.bfloat16
            else [0, 1, 64, 103, 110, 123, 127, 134]
        )
        packed[:, dim:] = torch.tensor(scales, device='cuda', dtype=torch.uint8)
    order = torch.randperm(rows, device='cuda') if permuted else None
    fused = embedding_impl._mxfp8_lookup_activation(
        packed, dim, dim * heads, dtype, needs_wgrad, order
    )
    native = embedding_impl._mxfp8_lookup_activation(
        packed, dim, dim * heads, dtype, needs_wgrad, order, use_fused=False
    )
    assert torch.equal(fused._rowwise_data, native._rowwise_data)
    assert torch.equal(fused._rowwise_scale_inv, native._rowwise_scale_inv)
    torch.testing.assert_close(fused.dequantize(), native.dequantize(), rtol=0, atol=0)
    if needs_wgrad:
        assert torch.equal(fused._columnwise_data, native._columnwise_data)
        blocks, width = fused.shape[0] // 32, dim * heads
        assert torch.equal(
            fused._columnwise_scale_inv[:blocks, :width],
            native._columnwise_scale_inv[:blocks, :width],
        )
        assert torch.all(fused._columnwise_scale_inv[blocks:] == 127)
        assert torch.all(fused._columnwise_scale_inv[:, width:] == 127)
    else:
        assert fused._columnwise_data is None and fused._columnwise_scale_inv is None


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='MXFP8 GEMMs need Blackwell')
@pytest.mark.parametrize('ep_size', [1, 2])
@pytest.mark.parametrize("communication_backend", ["nccl", "hybridep"])
def test_mxfp8_engram_training_and_optimizer(ep_size, communication_backend):
    """Real TE storage, EP lookup, projection backward, masters and requantization."""
    if communication_backend == "hybridep" and ep_size > 1:
        pytest.importorskip("deep_ep", exc_type=ImportError)
    pytest.importorskip('transformer_engine.pytorch')
    pytest.importorskip('emerging_optimizers.orthogonalized_optimizers.sinkhorn_utils')
    from megatron.core.extensions.transformer_engine import te_checkpoint
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    Utils.initialize_distributed()
    if dist.get_world_size() % ep_size:
        pytest.skip('world size must be divisible by EP size')
    Utils.initialize_model_parallel(expert_model_parallel_size=ep_size)
    try:
        model_parallel_cuda_manual_seed(123)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        model = _cuda_mxfp8_engram(pg, communication_backend=communication_backend)
        table = model.embed.tables[0]
        weight = table.weight
        assert is_mxfp8tensor(weight) and is_mxfp8tensor(model.wkv.weight)
        assert weight._columnwise_data is None
        assert weight._columnwise_scale_inv is None
        assert not weight._with_gemm_swizzled_scales
        initial = weight.get_high_precision_init_val().cuda().float()

        # Compare the actual TE payload to complete-table high-precision embedding lookup.
        reference = torch.zeros(198, 32, device='cuda', dtype=torch.float32)
        reference[table.row_start : table.row_end] = (
            weight.detach().dequantize()[: table.local_num_embeddings].float()
        )
        dist.all_reduce(reference, group=pg.ep)
        reference.requires_grad_()
        tokens = 35 + pg.ep.rank()
        hashes = torch.randint(0, 198, (1, tokens, 1, 2), device='cuda')
        hashes[:, :3] = 0
        activation = model.embed.lookup_quantized(hashes[:, :, 0].unsqueeze(-1), 64)
        assert is_mxfp8tensor(activation) and activation._columnwise_data is not None
        decoded = activation.dequantize()
        expected = torch.nn.functional.embedding(hashes[:, :, 0], reference).reshape(tokens, 64)
        torch.testing.assert_close(decoded[:tokens].float(), expected, rtol=0, atol=0)
        assert torch.count_nonzero(decoded[tokens:]) == 0
        gradient = torch.randn(tokens, 64, device='cuda', dtype=torch.bfloat16)
        (decoded[:tokens] * gradient).sum().backward()
        (expected * gradient.float()).sum().backward()
        dist.all_reduce(reference.grad, group=pg.ep)
        torch.testing.assert_close(
            weight.grad[: table.local_num_embeddings],
            reference.grad[table.row_start : table.row_end].bfloat16(),
            rtol=0,
            atol=0,
        )
        assert torch.count_nonzero(weight.grad[table.local_num_embeddings :]) == 0
        model.zero_grad(set_to_none=True)

        optimizer = Float16OptimizerWithFloat16Params(
            Sinkhorn([weight], lr=0.01),
            OptimizerConfig(bf16=True, clip_grad=0.0),
            grad_scaler=None,
            init_state_fn=None,
        )
        master = optimizer.fp32_from_float16_groups[0][0]
        assert master.dtype == torch.float32
        torch.testing.assert_close(master, initial, rtol=0, atol=0)
        assert master.row_shard_local_rows == table.local_num_embeddings
        assert weight.get_high_precision_init_val() is None
        hidden = torch.randn(
            tokens, 1, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True
        )
        with get_fp8_context(model.config):
            output = model(hidden, hashes)
        output.float().square().mean().backward()
        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
        for parameter in model.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert model.wkv.weight.grad.abs().sum() > 0

        # The hybrid stack restores FP8 context inside the checkpointed region on replay.
        gradients = {name: p.grad.clone() for name, p in model.named_parameters()}
        input_gradient = hidden.grad.clone()
        model.zero_grad(set_to_none=True)
        hidden.grad = None

        def region(hidden_states, hash_ids):
            with get_fp8_context(model.config):
                return model(hidden_states, hash_ids)

        replayed = te_checkpoint(
            region, False, get_cuda_rng_tracker, pg.tp, hidden, hashes, use_reentrant=False
        )
        replayed.float().square().mean().backward()
        torch.testing.assert_close(replayed, output, rtol=0, atol=0)
        torch.testing.assert_close(hidden.grad, input_gradient, rtol=0, atol=0)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)

        assert not optimizer.prepare_grads()
        assert optimizer.step_with_ready_grads()
        assert not torch.equal(master, initial)
        state = optimizer.optimizer.state[master]
        assert state['momentum_buffer'].dtype == torch.float32
        assert torch.count_nonzero(master[table.local_num_embeddings :]) == 0
        assert weight._columnwise_data is None

        # Reuse the actual DDP copy-back helper: only GEMM weights get both orientations.
        bf16_master = master.detach().bfloat16()
        weight._get_quantizer().set_usage(rowwise=True, columnwise=True)
        copy_back_gathered_bf16_into_fp8_params([weight], [bf16_master])
        expected_weight = embedding_impl._mxfp8_quantizer()(bf16_master)
        assert torch.equal(weight._rowwise_data, expected_weight._rowwise_data)
        torch.testing.assert_close(
            weight.dequantize(), expected_weight.dequantize(), rtol=0, atol=0
        )
        assert weight._columnwise_data is None
        assert not weight._get_quantizer().columnwise_usage
        factory = table.sharded_state_dict()['weight']
        saved_model = factory.build()[0].data.clone()
        saved_master = factory.build_fn('master', master, (0, 0, 0), None)[0].data.clone()
        saved_momentum = factory.build_fn('momentum', state['momentum_buffer'], (0, 0, 0), None)[
            0
        ].data.clone()
        table.load_state_dict({'weight': factory.merge_fn([saved_model])})
        torch.testing.assert_close(factory.merge_fn([saved_master]), master, rtol=0, atol=0)
        torch.testing.assert_close(
            factory.merge_fn([saved_momentum]), state['momentum_buffer'], rtol=0, atol=0
        )
        assert weight._columnwise_data is None
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='MXFP8 needs Blackwell')
@pytest.mark.parametrize('cpu_initialization', [False, True])
def test_mxfp8_table_conversion_preserves_metadata(cpu_initialization):
    pytest.importorskip('transformer_engine.pytorch')
    config = _config()
    config.params_dtype = torch.bfloat16
    config.use_cpu_initialization = cpu_initialization
    config.sequence_parallel = True
    model = EPShardedMultiTableEmbedding(config, (97,), 32, config.init_method, fp8_storage=True)
    weight = model.tables[0].weight
    weight.lr_mult = 5.0
    initial = (
        weight.detach().clone() if cpu_initialization else weight.get_high_precision_init_val()
    )
    assert is_mxfp8tensor(weight) != cpu_initialization
    # get_model moves an already-CUDA model, then Float16Module converts its dtype.
    model.cuda()
    model.cuda()
    convert_module_to_dtype_except_fp32_marked(model, torch.bfloat16)
    old_data = model.tables[0].weight._rowwise_data
    model._apply(lambda tensor: tensor.clone())
    weight = model.tables[0].weight
    assert is_mxfp8tensor(weight)
    assert weight._rowwise_data.data_ptr() != old_data.data_ptr()
    torch.testing.assert_close(weight._rowwise_data, old_data, rtol=0, atol=0)
    assert weight.get_high_precision_init_val.__self__ is weight
    assert weight.clear_high_precision_init_val.__self__ is weight
    torch.testing.assert_close(weight.get_high_precision_init_val(), initial, rtol=0, atol=0)
    assert not weight.allreduce and weight.is_engram_embedding
    assert weight.is_embedding_or_output_parameter and weight.sequence_parallel
    assert weight.lr_mult == 5.0 and not weight.mxfp8_requires_columnwise
    assert weight.row_shard_group is None
    assert weight.row_shard_start == 0 and weight.row_shard_global_rows == 97
    assert weight.row_shard_local_rows == 97 and weight._columnwise_data is None
    tag_params_for_buffer_routing([model], use_sinkhorn_for_embeddings=True)
    assert weight.use_sinkhorn and _is_muon_excluded(weight)
    buffers = group_params_for_buffers([weight], grad_reduce_in_fp32=True)
    assert list(buffers) == [BufferKey(torch.uint8, torch.float32, True, True)]
    weight.clear_high_precision_init_val()
    assert weight.get_high_precision_init_val() is None


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='MXFP8 needs Blackwell')
@pytest.mark.parametrize('use_layout', [False, True])
@pytest.mark.parametrize('communication_backend', ['nccl', 'symmetric'])
def test_mxfp8_lookup_overlapped_param_gather(use_layout, communication_backend):
    """EP2 x replica-DP2 lookup must publish updated masters before reading FP8 bytes."""
    pytest.importorskip('emerging_optimizers.orthogonalized_optimizers.sinkhorn_utils')
    if communication_backend == 'symmetric':
        pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    Utils.initialize_distributed()
    if dist.get_world_size() < 4 or dist.get_world_size() % 2:
        pytest.skip('requires EP2 and at least two expert-DP replicas')
    Utils.initialize_model_parallel(expert_model_parallel_size=2)
    runtime = None
    try:
        torch.manual_seed(123)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=False,
            gradient_accumulation_fusion=False,
            fp8='e4m3',
            fp8_recipe=Fp8Recipe.mxfp8,
            fp8_param=True,
        )
        # These row counts produce different physical shard sizes on the two EP ranks.
        model = EPShardedMultiTableEmbedding(
            config,
            (129, 65),
            32,
            config.init_method,
            pg.ep,
            pg.tp,
            pg.expt_dp,
            fp8_storage=True,
            communication_backend=communication_backend,
        ).cuda()
        convert_module_to_dtype_except_fp32_marked(model, torch.bfloat16)
        weights = [table.weight for table in model.tables]
        for weight in weights:
            assert weight.row_shard_group is pg.ep and not weight.allreduce
            weight.lr_mult = 5.0
        if communication_backend == 'symmetric':
            # Keep real TE tensors/quantization, but force unaligned allocator
            # suballocations for both bytes and scales before optimizer/DDP setup.
            for weight in weights:
                for name in ('_rowwise_data', '_rowwise_scale_inv'):
                    original = getattr(weight, name)
                    parent = torch.empty(original.numel() + 4096, dtype=torch.uint8, device='cuda')
                    start = (512 - parent.data_ptr()) % 4096
                    replacement = torch.from_dlpack(parent[start : start + original.numel()])
                    replacement = replacement.view_as(original)
                    replacement.copy_(original)
                    setattr(weight, name, replacement)
                    assert replacement.untyped_storage().data_ptr() % 4096 == 512
            runtime = embedding_impl.EngramRuntime(8, defer_grad_transfer=True)
            runtime.attach(model)
        tag_params_for_buffer_routing([model], use_sinkhorn_for_embeddings=True)
        optimizer_config = OptimizerConfig(
            optimizer='muon',
            bf16=True,
            lr=0.02,
            clip_grad=0.0,
            muon_use_sinkhorn=True,
            use_distributed_optimizer=True,
            use_layer_wise_param_layout=use_layout,
        )
        overrides = get_standard_config_overrides(optimizer_config)
        overrides.update(_muon_param_overrides_factory())
        groups = _get_param_groups([model], optimizer_config, overrides)
        assert all(group['optimizer'] == 'sinkhorn' for group in groups if group['params'])
        assert all(group['lr_mult'] == 5.0 for group in groups if group['params'])
        ddp = DistributedDataParallel(
            config,
            DistributedDataParallelConfig(
                grad_reduce_in_fp32=True,
                overlap_grad_reduce=True,
                overlap_param_gather=True,
                use_distributed_optimizer=True,
                use_layer_wise_param_layout=use_layout,
                fp8_param_gather=True,
                reuse_grad_buf_for_mxfp8_param_ag=True,
            ),
            model,
            pg_collection=pg,
        )
        assert not ddp.buffers and ddp.expert_parallel_buffers
        optimizer = LayerWiseDistributedOptimizer(
            [Sinkhorn([{'params': weights, 'is_expert_parallel': True}], lr=0.02)],
            optimizer_config,
            pg_collection=pg,
            model_chunks=[ddp],
        )
        child = optimizer.chained_optimizers[0]
        masters = {
            id(weight): master
            for model_group, master_group in zip(
                child.float16_groups, child.fp32_from_float16_groups
            )
            for weight, master in zip(model_group, master_group)
        }
        rows = torch.arange(129, device='cuda')
        hashes = torch.stack((rows, rows % 65), dim=-1)
        previous = None
        for _ in range(3):
            ddp.zero_grad_buffer()
            optimizer.zero_grad()
            if runtime is not None:
                runtime.reset()
            optimizer.prepare_model_params_for_param_sync()
            references = []
            for index, table in enumerate(model.tables):
                expected_shard = torch.zeros(
                    table.weight.shape, device='cuda', dtype=torch.bfloat16
                )
                if id(table.weight) in masters:
                    expected_shard.copy_(masters[id(table.weight)].detach())
                dist.broadcast(
                    expected_shard, dist.get_global_rank(pg.expt_dp, index), group=pg.expt_dp
                )
                expected_shard = embedding_impl._mxfp8_quantizer()(expected_shard).dequantize()
                reference = torch.zeros(
                    table.global_num_embeddings, 32, device='cuda', dtype=torch.bfloat16
                )
                reference[table.row_start : table.row_end] = expected_shard[
                    : table.local_num_embeddings
                ]
                dist.all_reduce(reference, group=pg.ep)
                references.append(reference[hashes[:, index]])
            # Engram's FP8 path never calls table.forward(), where DDP installs its hooks.
            activation = (
                runtime.consume(runtime.prefetch(model, hashes), 64)
                if runtime is not None
                else model.lookup_quantized(hashes, 64)
            )
            actual = activation.dequantize()[:129]
            expected = torch.cat(references, dim=-1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if previous is not None:
                assert not torch.equal(actual, previous)
            previous = actual.detach().clone()
            actual.float().square().sum().backward()
            ddp.finish_grad_sync()
            assert not optimizer.prepare_grads()
            assert optimizer.step_with_ready_grads()
            assert all(weight._columnwise_data is None for weight in weights)
    finally:
        if runtime is not None:
            runtime.close()
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='MXFP8 needs Blackwell')
@pytest.mark.parametrize('rows', [128, 160, 416])
@pytest.mark.parametrize('width', [32, 256])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_mxfp8_chunked_weight_copy(monkeypatch, rows, width, dtype):
    """Chunk boundaries and padded scale views preserve TE bytes without reallocating."""
    monkeypatch.setattr(fp8_utils, '_MXFP8_QUANTIZE_CHUNK_ROWS', 128)
    quantizer = embedding_impl._mxfp8_quantizer()
    # Exercise a strided master and a last chunk with only 32 logical rows.
    source = torch.randn(rows, width * 2, dtype=dtype, device='cuda')[:, ::2]
    source[::7] = 0
    expected = quantizer(source.contiguous())
    weight = torch.nn.Parameter(
        quantizer.make_empty(source.shape, dtype=torch.bfloat16, device='cuda'), requires_grad=False
    )
    data_ptr = weight._rowwise_data.data_ptr()
    scale_ptr = weight._rowwise_scale_inv.data_ptr()
    for copy_weight in (
        lambda: copy_tensor_to_quantized_param(weight, source),
        lambda: copy_tensors_to_quantized_params([weight], [source.reshape(-1)]),
    ):
        weight._rowwise_data.zero_()
        weight._rowwise_scale_inv.zero_()
        copy_weight()
        torch.testing.assert_close(weight._rowwise_data, expected._rowwise_data, rtol=0, atol=0)
        torch.testing.assert_close(
            weight._rowwise_scale_inv[:rows, : width // 32],
            expected._rowwise_scale_inv[:rows, : width // 32],
            rtol=0,
            atol=0,
        )
        assert weight._rowwise_data.data_ptr() == data_ptr
        assert weight._rowwise_scale_inv.data_ptr() == scale_ptr
        assert weight._columnwise_data is None


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='MXFP8 needs Blackwell')
def test_mxfp8_engram_large_table_lifecycle():
    """Regress the real EP64 shard that exceeded TE's 65535-block grid.y limit."""
    config = _config()
    config.params_dtype = torch.bfloat16
    config.use_cpu_initialization = False
    config.init_method = lambda tensor: torch.nn.init.constant_(tensor, 0.5)
    logical_rows = 6000097
    model = EPShardedMultiTableEmbedding(
        config, (logical_rows,), 256, config.init_method, fp8_storage=True
    )
    table = model.tables[0]
    weight = table.weight
    assert weight.shape == (6000128, 256)
    data_ptr = weight._rowwise_data.data_ptr()
    scale_ptr = weight._rowwise_scale_inv.data_ptr()

    def check_weight(value):
        with torch.no_grad():
            decoded = weight.dequantize()
            assert (decoded[:logical_rows] == value).all()
            assert (decoded[logical_rows:] == 0).all()
        assert weight._rowwise_data.data_ptr() == data_ptr
        assert weight._rowwise_scale_inv.data_ptr() == scale_ptr
        assert weight._columnwise_data is None

    check_weight(0.5)
    optimizer = Float16OptimizerWithFloat16Params(
        torch.optim.SGD([weight], lr=0.01),
        OptimizerConfig(bf16=True, clip_grad=0.0),
        grad_scaler=None,
        init_state_fn=None,
    )
    master = optimizer.fp32_from_float16_groups[0][0]
    assert master.dtype == torch.float32 and weight.get_high_precision_init_val() is None
    with torch.no_grad():
        master[:logical_rows].fill_(0.75)
        optimizer._copy_main_params_to_model_params()
    check_weight(0.75)

    with torch.no_grad():
        master[:logical_rows].fill_(0.875)
        copy_back_gathered_bf16_into_fp8_params([weight], [master.bfloat16()])
    check_weight(0.875)

    # Save logical rows and load a CPU checkpoint through the parent Module.
    factory = table.sharded_state_dict()['weight']
    saved = factory.build()[0].data.cpu()
    state = {'tables.0.weight': factory.merge_fn([saved])}
    source = state['tables.0.weight']
    weight._rowwise_data.zero_()
    model.load_state_dict(state)
    check_weight(0.875)
    assert model.tables[0].weight is weight and state['tables.0.weight'] is source
    assert weight.row_shard_local_rows == logical_rows


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='MXFP8 needs Blackwell')
def test_mxfp8_chunked_checkpoint_validation(monkeypatch):
    """The custom weight copy retains ordinary state-dict key/shape validation."""
    monkeypatch.setattr(fp8_utils, '_MXFP8_QUANTIZE_CHUNK_ROWS', 128)
    config = _config()
    config.params_dtype = torch.bfloat16
    config.use_cpu_initialization = False
    model = EPShardedMultiTableEmbedding(config, (161,), 32, config.init_method, fp8_storage=True)
    weight = model.tables[0].weight
    with pytest.raises(RuntimeError, match='size mismatch'):
        model.load_state_dict({'tables.0.weight': torch.zeros(32, 32)})
    with pytest.raises(RuntimeError, match='Missing key'):
        model.load_state_dict({})
    with pytest.raises(RuntimeError, match='Unexpected key'):
        model.load_state_dict({'tables.0.weight': weight, 'extra': torch.zeros(1)})
    incompatible = model.load_state_dict({}, strict=False)
    assert incompatible.missing_keys == ['tables.0.weight']
    source = torch.randn(weight.shape, dtype=torch.bfloat16)
    model.load_state_dict({'tables.0.weight': source}, assign=True)
    expected = embedding_impl._mxfp8_quantizer()(source.cuda())
    assert model.tables[0].weight is weight
    torch.testing.assert_close(weight._rowwise_data, expected._rowwise_data, rtol=0, atol=0)


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='MXFP8 GEMMs need Blackwell')
def test_mxfp8_projection_with_bf16_table():
    pytest.importorskip('transformer_engine.pytorch')
    Utils.initialize_model_parallel()
    try:
        model_parallel_cuda_manual_seed(123)
        model = _cuda_mxfp8_engram(ProcessGroupCollection.use_mpu_process_groups(), fp8_param=False)
        assert not is_mxfp8tensor(model.embed.tables[0].weight)
        assert not is_mxfp8tensor(model.wkv.weight)
        hidden = torch.randn(64, 1, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        hashes = torch.randint(0, 198, (1, 64, 1, 2), device='cuda')
        with get_fp8_context(model.config):
            model(hidden, hashes).float().square().sum().backward()
        assert model.wkv.fp8
        assert model.embed.tables[0].weight.grad.abs().sum() > 0
    finally:
        Utils.destroy_model_parallel()


def test_hash_resets_and_memory_gradients():
    hasher = _hasher()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    sequence = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    hashes = hasher(ids, sequence_ids=sequence)
    torch.testing.assert_close(hashes[:, 4:], hasher(ids[:, 4:]))
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:, 3] = False
    torch.testing.assert_close(hasher(ids, mask)[:, 4:], hasher(ids[:, 4:]))
    model = Engram(_config(), hasher.layout, 0, SimpleNamespace(ep=None, tp=None, expt_dp=None))
    overrides = get_standard_config_overrides(OptimizerConfig())
    for name in ("q_weight", "k_weight"):
        parameter = getattr(model, name)
        assert _is_muon_excluded(parameter)
        assert any(
            key.matches(parameter, name) and override.get("wd_mult") == 0.0
            for key, override in overrides.items()
        )
    hidden = torch.randn(8, 1, 8, requires_grad=True)
    out = model(hidden, hashes, mask)
    torch.testing.assert_close(out[3], hidden[3])
    out.square().sum().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


@pytest.mark.parametrize('lr_multiplier', [1.0, 5.0])
@pytest.mark.parametrize('norm_decay', [False, True])
def test_engram_optimizer_groups_and_schedule(monkeypatch, lr_multiplier, norm_decay):
    """Only lookup tables get the Engram LR; fused norm vectors follow the norm policy."""
    monkeypatch.setattr(dist, 'get_world_size', lambda **kwargs: 1)
    monkeypatch.setattr(
        dist, 'all_gather_object', lambda out, value, **kwargs: out.__setitem__(0, value)
    )
    config = _config()
    config.engram_config = SimpleNamespace(embedding_lr_multiplier=lr_multiplier)
    model = torch.nn.ModuleDict(
        {
            'engram': Engram(
                config, _hasher().layout, 0, SimpleNamespace(ep=None, tp=None, expt_dp=None)
            ),
            'embedding': torch.nn.Embedding(20, 4),
        }
    )
    model['embedding'].weight.is_embedding_or_output_parameter = True
    tag_params_for_buffer_routing([model], use_sinkhorn_for_embeddings=True)
    optimizer_config = OptimizerConfig(
        optimizer='muon', lr=0.01, min_lr=0.001, apply_wd_to_norm=norm_decay
    )
    overrides = get_standard_config_overrides(optimizer_config)
    overrides.update(_muon_param_overrides_factory())
    groups = _get_param_groups([model], optimizer_config, overrides)
    scheduler = OptimizerParamScheduler(
        SimpleNamespace(param_groups=groups),
        init_lr=0.002,
        max_lr=0.01,
        min_lr=0.001,
        lr_warmup_steps=10,
        lr_decay_steps=100,
        lr_decay_style='cosine',
        start_wd=0.1,
        end_wd=0.1,
        wd_incr_steps=100,
        wd_incr_style='constant',
    )
    by_param = {id(p): group for group in groups for p in group['params']}
    table = model['engram'].embed.tables[0].weight
    for step in (0, 5, 10, 50, 100):
        scheduler.step(step - scheduler.num_steps)
        base_lr = by_param[id(model['embedding'].weight)]['lr']
        assert by_param[id(table)]['lr'] == pytest.approx(base_lr * lr_multiplier)
        assert by_param[id(table)]['optimizer'] == 'sinkhorn'
        assert by_param[id(table)]['weight_decay'] == 0
        for param in (model['engram'].q_weight, model['engram'].k_weight):
            assert by_param[id(param)]['optimizer'] == 'adam'
            assert by_param[id(param)]['lr'] == pytest.approx(base_lr)
            assert by_param[id(param)]['weight_decay'] == pytest.approx(0.1 if norm_decay else 0)
        assert by_param[id(model['engram'].wkv.weight)]['lr'] == pytest.approx(base_lr)
        assert by_param[id(model['engram'].wkv.weight)]['weight_decay'] == pytest.approx(0.1)


def _sinkhorn_distributed_worker(rank, path, use_layout, padded):
    """Compare EP2 x replica-DP2 updates/resume with complete-matrix EO updates."""
    dist.init_process_group(
        'gloo', init_method='file://' + path, rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    ep_groups = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3])]
    replica_groups = [dist.new_group(ranks) for ranks in ([0, 2], [1, 3])]
    ep = ep_groups[rank // 2]
    replica = replica_groups[rank % 2]
    try:
        torch.manual_seed(109)
        model = EPShardedMultiTableEmbedding(
            _config(), (17, 19), 5, _config().init_method, ep, expt_dp_group=replica
        )
        if padded:
            for table in model.tables:
                table.weight.data = torch.nn.functional.pad(table.weight.data, (0, 0, 0, 7))
        # Different local sizes deliberately perturb ordinary bin packing across EP peers.
        model.extra = torch.nn.Parameter(torch.zeros(8 if rank % 2 == 0 else 11, 5))
        model.extra.allreduce = False
        tag_params_for_buffer_routing([model], use_sinkhorn_for_embeddings=True)
        full_weights = [torch.nn.Parameter(torch.randn(rows, 5)) for rows in (17, 19)]
        references = [Sinkhorn([param], lr=0.02) for param in full_weights]
        for table, full in zip(model.tables, full_weights):
            table.weight.data[: table.local_num_embeddings].copy_(
                full[table.row_start : table.row_end]
            )
        optimizer = Sinkhorn(
            [{'params': [t.weight for t in model.tables], 'is_expert_parallel': True}], lr=0.02
        )
        extra_optimizer = torch.optim.SGD(
            [{'params': [model.extra], 'is_expert_parallel': True}], lr=0.02
        )
        owner = object.__new__(LayerWiseDistributedOptimizer)
        owner.dp_cp, owner.expt_dp = dist.group.WORLD, replica
        layouts = None
        if use_layout:
            layout = owner._compute_per_buffer_param_layout(
                list(model.parameters()),
                50,
                2,
                SimpleNamespace(pad_buckets_for_high_nccl_busbw=False),
            )
            layouts = [
                FullParamLayout({BufferKey(torch.float32, torch.float32, True, True): layout})
            ]
        owner.shard_params([optimizer, extra_optimizer], layouts)
        local_params = optimizer.param_groups[0]['params']
        assert len(local_params) == 1
        assert local_params[0] is model.tables[replica.rank()].weight
        restored = None
        generator = torch.Generator().manual_seed(311)
        for iteration in range(5):
            gradients = [torch.randn(p.shape, generator=generator) for p in full_weights]
            for table, grad, reference in zip(model.tables, gradients, references):
                grad[: table.global_num_embeddings // 2] *= torch.tensor([100, 1, 0.1, 0.01, 2])
                grad[0].zero_()
                grad[1].mul_(1e-7)
                if iteration == 1:
                    # A missing local gradient must still update old momentum globally.
                    grad[(table.global_num_embeddings + 1) // 2 :].zero_()
                absent = iteration == 3 or (iteration == 1 and ep.rank() == 1)
                local_grad = torch.zeros_like(table.weight)
                local_grad[: table.local_num_embeddings].copy_(
                    grad[table.row_start : table.row_end]
                )
                table.weight.grad = None if absent else local_grad
                reference.param_groups[0]['params'][0].grad = None if iteration == 3 else grad
                reference.step()
            optimizer.step()
            if restored is not None:
                for actual, resumed in zip(local_params, restored.param_groups[0]['params']):
                    resumed.grad = None if actual.grad is None else actual.grad.clone()
                restored.step()
                torch.testing.assert_close(
                    restored.param_groups[0]['params'][0], local_params[0], rtol=0, atol=0
                )
            for index, (table, full) in enumerate(zip(model.tables, full_weights)):
                # Mirror LayerWise's replica parameter synchronization after each update.
                dist.broadcast(
                    table.weight.data, dist.get_global_rank(replica, index), group=replica
                )
                torch.testing.assert_close(
                    table.weight[: table.local_num_embeddings],
                    full[table.row_start : table.row_end],
                    rtol=3e-6,
                    atol=3e-7,
                )
                assert torch.count_nonzero(table.weight[table.local_num_embeddings :]) == 0
            if iteration == 2:
                resumed_param = torch.nn.Parameter(local_params[0].detach().clone())
                copy_optimizer_param_metadata(resumed_param, local_params[0])
                assert resumed_param.row_shard_group is ep
                restored = Sinkhorn([{'params': [resumed_param], 'is_expert_parallel': True}])
                restored.load_state_dict(copy.deepcopy(optimizer.state_dict()))

        # A valid logical matrix may include an empty row shard.
        empty = torch.nn.Parameter(torch.ones(4 if ep.rank() == 0 else 0, 4))
        empty.row_shard_group = ep
        empty.row_shard_global_rows = 4
        empty.row_shard_start = 0 if ep.rank() == 0 else 4
        empty_optimizer = Sinkhorn([empty])
        empty.grad = torch.ones_like(empty) if ep.rank() == 0 else None
        empty_optimizer.step()
        torch.testing.assert_close(empty, torch.full_like(empty, 1 - 0.02 * 0.18))
        if ep.rank() == 1:
            assert empty.grad is None
        empty.row_shard_global_rows = 4 + ep.rank()
        with pytest.raises(ValueError, match='logical matrix metadata'):
            Sinkhorn([empty])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('use_layout', [False, True])
@pytest.mark.parametrize('padded', [False, True])
def test_sinkhorn_ep_and_replica_owners_match_complete_update(use_layout, padded):
    pytest.importorskip('emerging_optimizers.orthogonalized_optimizers.sinkhorn_utils')
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(
            _sinkhorn_distributed_worker,
            args=(directory + '/rendezvous', use_layout, padded),
            nprocs=4,
            join=True,
        )


def test_fp8_table_checkpoint_excludes_physical_padding():
    """Model and optimizer factory transformations preserve the unpadded global table."""
    config = _config()
    config.params_dtype = torch.bfloat16
    model = EPShardedMultiTableEmbedding(config, (97,), 32, config.init_method, fp8_storage=True)
    table = model.tables[0]
    assert table.weight.shape == (128, 32)
    assert table.local_num_embeddings == 97
    assert model.local_parameter_count == model.global_parameter_count == 97 * 32
    assert not table.weight.mxfp8_requires_columnwise
    assert torch.count_nonzero(table.weight[97:]) == 0
    factory = table.sharded_state_dict(sharded_offsets=((0, 1, 2),))['weight']
    shard = factory.build()[0]
    assert shard.local_shape == (97, 32)
    assert shard.global_shape == (2, 97, 32)
    assert shard.global_offset == (1, 0, 0)
    torch.testing.assert_close(factory.merge_fn([shard.data]), table.weight)
    # The optimizer replaces the factory data/key; no closure may read model values instead.
    momentum = torch.randn(128, 32)
    saved = factory.build_fn('optimizer.momentum', momentum, (0, 0, 0), None)[0]
    assert saved.key == 'optimizer.momentum'
    restored = factory.merge_fn([saved.data])
    torch.testing.assert_close(restored[:97], momentum[:97])
    assert torch.count_nonzero(restored[97:]) == 0
    with pytest.raises(ValueError, match='whole row-shard'):
        factory.build_fn('weight', momentum.flatten()[:32], (0, 0, 0), slice(0, 32))


def test_sinkhorn_padding_does_not_enter_statistics():
    pytest.importorskip('emerging_optimizers.orthogonalized_optimizers.sinkhorn_utils')
    torch.manual_seed(71)
    logical = torch.nn.Parameter(torch.randn(97, 32))
    padded = torch.nn.Parameter(torch.nn.functional.pad(logical.detach(), (0, 0, 0, 31)))
    padded.row_shard_local_rows = 97
    reference, optimizer = Sinkhorn([logical], lr=0.01), Sinkhorn([padded], lr=0.01)
    for _ in range(3):
        logical.grad = torch.randn_like(logical)
        # Poison padding so a wrong row mean, column norm or update cannot pass unnoticed.
        padded.grad = torch.full_like(padded, 1e5)
        padded.grad[:97] = logical.grad
        reference.step()
        optimizer.step()
        torch.testing.assert_close(padded[:97], logical, rtol=3e-6, atol=3e-7)
        assert torch.count_nonzero(padded[97:]) == 0


def _fp8_wire_worker(rank, path, num_tables, ep_size):
    """Real byte AllToAll/autograd, with only TE's GEMM-input wrapper replaced on CPU."""
    dist.init_process_group(
        'gloo', init_method='file://' + path, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        config = _config()
        model = EPShardedMultiTableEmbedding(
            config,
            (97, 101)[:num_tables],
            64,
            config.init_method,
            ep_group=dist.group.WORLD if ep_size > 1 else None,
        )
        generator = torch.Generator().manual_seed(918)
        reference_weights = []
        for table in model.tables:
            data = torch.randn(table.global_num_embeddings, 64, generator=generator).to(
                torch.float8_e4m3fn
            )
            scales = torch.randint(
                123, 132, (table.global_num_embeddings, 2), generator=generator, dtype=torch.uint8
            )
            values = data.float().view(-1, 2, 32) * torch.exp2(scales.float() - 127).unsqueeze(-1)
            reference_weights.append(values.flatten(-2).requires_grad_())
            table.weight._rowwise_data = data.view(torch.uint8)[table.row_start : table.row_end]
            table.weight._rowwise_scale_inv = scales[table.row_start : table.row_end]

        def cpu_activation(packed, embedding_dim, output_width, dtype, needs_wgrad, order=None):
            assert packed.dtype == torch.uint8
            assert packed.shape[1] == embedding_dim + embedding_dim // 32
            if order is not None:
                ordered = torch.empty_like(packed)
                ordered.index_copy_(0, order, packed)
                packed = ordered
            values = packed[:, :embedding_dim].contiguous().view(torch.float8_e4m3fn).float()
            scales = torch.exp2(packed[:, embedding_dim:].float() - 127)
            values = (values.view(-1, embedding_dim // 32, 32) * scales.unsqueeze(-1)).flatten(-2)
            tokens = values.numel() // output_width
            values = values.view(tokens, output_width)
            return torch.nn.functional.pad(
                values, (0, 0, 0, max(32, (tokens + 31) // 32 * 32) - tokens)
            )

        with (
            patch.object(embedding_impl, 'is_mxfp8tensor', lambda p: hasattr(p, '_rowwise_data')),
            patch.object(embedding_impl, '_mxfp8_lookup_activation', cpu_activation),
        ):
            for empty_requester in (False, True):
                tokens = 0 if empty_requester and rank == 0 else 3 + rank
                ids = torch.randint(0, 97, (tokens, 3, num_tables), generator=generator)
                if tokens:
                    ids[0] = 0  # duplicate rows in multiple heads
                output = model.lookup_quantized(ids, 3 * num_tables * 64)
                expected = torch.stack(
                    [
                        torch.nn.functional.embedding(ids[..., index], weight)
                        for index, weight in enumerate(reference_weights)
                    ],
                    dim=-2,
                ).reshape(tokens, 3 * num_tables * 64)
                torch.testing.assert_close(output[:tokens], expected, rtol=0, atol=0)
                assert torch.count_nonzero(output[tokens:]) == 0
                gradient = torch.randn(expected.shape, generator=generator)
                (expected * gradient).sum().backward()
                (output[:tokens] * gradient).sum().backward()
                for table, reference in zip(model.tables, reference_weights):
                    if ep_size > 1:
                        dist.all_reduce(reference.grad)
                    torch.testing.assert_close(
                        table.weight.grad,
                        reference.grad[table.row_start : table.row_end],
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    table.weight.grad = None
                    reference.grad = None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('num_tables', [1, 2])
@pytest.mark.parametrize('ep_size', [1, 2])
def test_two_rank_fp8_payload_and_embedding_gradients(num_tables, ep_size):
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(
            _fp8_wire_worker,
            args=(directory + '/rendezvous', num_tables, ep_size),
            nprocs=2,
            join=True,
        )


def _distributed_worker(rank, path):
    dist.init_process_group('gloo', init_method='file://' + path, rank=rank, world_size=2)
    group = dist.group.WORLD
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    model = EPShardedMultiTableEmbedding(_config(), (11, 13), 3, _config().init_method, group)
    assert torch.equal(before, torch.random.get_rng_state())
    full = [torch.arange(n * 3, dtype=torch.float32).reshape(n, 3) for n in (11, 13)]
    with torch.no_grad():
        for table, ref in zip(model.tables, full):
            table.weight.copy_(ref[table.row_start : table.row_end])
    ids = torch.tensor([[0, 12], [10, 0], [0, 12]])[: rank + 2]
    out = model(ids)
    expected = torch.stack([ref[ids[:, i]] for i, ref in enumerate(full)], 1)
    torch.testing.assert_close(out, expected)
    out.sum().backward()
    for i, table in enumerate(model.tables):
        counts = torch.bincount(ids[:, i], minlength=full[i].shape[0]).float()
        dist.all_reduce(counts)
        torch.testing.assert_close(
            table.weight.grad, counts[table.row_start : table.row_end, None].expand_as(table.weight)
        )
        shard = table.sharded_state_dict()['weight']
        assert shard.global_shape == tuple(full[i].shape)
    hasher = _hasher()
    # Check both normal halo exchange and tiny shards spanning multiple neighbors.
    for local_length in (4, 1):
        tokens = torch.arange(1, 2 * local_length + 1).unsqueeze(0)
        sequences = torch.arange(2 * local_length).unsqueeze(0) // 3
        local = slice(rank * local_length, (rank + 1) * local_length)
        actual = hasher(tokens[:, local], sequence_ids=sequences[:, local], cp_group=group)
        expected = hasher(tokens, sequence_ids=sequences)[:, local]
        torch.testing.assert_close(actual, expected)
    dist.destroy_process_group()


def test_two_rank_lookup_gradients_and_cp_hash_history():
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(_distributed_worker, args=(directory + '/rendezvous',), nprocs=2, join=True)


@pytest.mark.parametrize("size", [4, 64])
@pytest.mark.parametrize(
    "pattern", ["uniform", "uneven", "hotspot", "empty_requester", "empty", "tiny"]
)
def test_hybridep_engram_interleaved_plan(size, pattern):
    """Exact per-round capacities agree with independently enumerated routed rows."""
    counts = (torch.arange(size * size, device="cpu").reshape(size, size) * 37 + 17) % 133
    if pattern == "uniform":
        counts.fill_(128)
    elif pattern == "hotspot":
        counts.zero_()
        counts[:, 0] = 131 + torch.arange(size, device="cpu")
    elif pattern == "empty_requester":
        counts[0].zero_()
    elif pattern in ("empty", "tiny"):
        counts.zero_()
        if pattern == "tiny":
            counts[0, -1] = 1
    transport = embedding_impl._EngramAllToAll(None, "hybridep", 64)
    for matrix in (counts, counts.T):
        destinations = [
            [peer for peer, count in enumerate(row) for _ in range(count)]
            for row in matrix.tolist()
        ]
        max_rows = max(map(len, destinations))
        rounds = (max_rows + 63) // 64
        expected = [[0] * size for _ in range(rounds)]
        for rows in destinations:
            for round_id in range(rounds):
                targets = rows[round_id::rounds]
                assert len(targets) <= 64
                for peer in targets:
                    expected[round_id][peer] += 1
        for rank in range(size):
            with patch.object(transport, "rank", rank):
                plan = transport._hybridep_plan(matrix)
            assert plan.max_rows == max_rows
            assert plan.recv_rows == tuple(row[rank] for row in expected)
            assert sum(plan.recv_rows) == int(matrix[:, rank].sum())
            if pattern == "uniform":
                # Every rank receives work in every round, without a first-round hotspot.
                assert set(plan.recv_rows) == {64}


@pytest.fixture
def hybridep_group():
    """Exercise the installed HybridEP kernels on a real multi-rank CUDA group."""
    if not torch.cuda.is_available():
        pytest.skip("HybridEP needs CUDA")
    deep_ep = pytest.importorskip("deep_ep", exc_type=ImportError)
    if not hasattr(deep_ep, "HybridEPBuffer"):
        pytest.skip("DeepEP build has no HybridEPBuffer")
    Utils.initialize_distributed()
    if dist.get_world_size() < 2:
        pytest.skip("HybridEP transport test needs at least two ranks")
    yield dist.group.WORLD
    torch.cuda.synchronize()
    dist.barrier()


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("chunk_size", [64, 4096])
@pytest.mark.parametrize(
    "dtype,width",
    [(torch.int64, 2), (torch.uint8, 264), (torch.bfloat16, 256), (torch.float32, 256)],
)
def test_hybridep_engram_bytes_counts_and_empty_ranks(hybridep_group, dtype, width, chunk_size):
    """Byte-exact transport including BF16 NaN payloads, large IDs and all-to-one load."""
    group = hybridep_group
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    reference = embedding_impl._EngramAllToAll(group)
    transport = embedding_impl._EngramAllToAll(
        group, "hybridep", chunk_size, width * dtype.itemsize
    )
    for pattern in ("uneven", "hotspot", "empty_requester", "empty"):
        splits = [chunk_size + 1 + (rank + peer) % 3 for peer in range(size)]
        if pattern == "hotspot":
            splits = [2 * chunk_size + 1 + rank] + [0] * (size - 1)
        if pattern == "empty" or (pattern == "empty_requester" and rank == 0):
            splits = [0] * size
        # Two tables per peer ensure the count transpose preserves both axes.
        counts = torch.tensor([[n // 2, n - n // 2] for n in splits], device="cuda").flatten()
        sent, recv_splits, table_counts, _ = reference.exchange_counts(counts)
        assert sent == splits
        elements = torch.arange(sum(splits) * width, device="cuda").reshape(sum(splits), width)
        if dtype == torch.bfloat16:
            # Covers every 16-bit pattern, including NaNs/subnormals/signed zero.
            payload = (elements + rank).to(torch.int16).view(torch.bfloat16)
        elif dtype == torch.int64:
            payload = elements + (1 << 50) + rank * (1 << 40)
        else:
            payload = elements.to(dtype)
        expected = reference.exchange(payload, recv_splits, splits)
        with patch.object(dist, "all_to_all_single", side_effect=AssertionError("NCCL A2A used")):
            actual_sent, actual_recv, actual_tables, plans = transport.exchange_counts(counts)
            assert (actual_sent, actual_recv, actual_tables) == (splits, recv_splits, table_counts)
            actual = transport.exchange(payload, recv_splits, splits, plans[0])
            torch.testing.assert_close(
                actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
            )
            # Replaying a planned exchange must not synchronize max_rows again.
            with (
                patch.object(dist, "all_reduce", side_effect=AssertionError("max_rows all-reduce")),
                patch.object(
                    transport.buffer,
                    "dispatch_with_permute",
                    wraps=transport.buffer.dispatch_with_permute,
                ) as dispatch,
            ):
                replay = transport.exchange(payload, recv_splits, splits, plans[0])
            torch.testing.assert_close(
                replay.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
            )
            assert len(dispatch.call_args_list) == len(plans[0].recv_rows)
            for call, expected_rows in zip(dispatch.call_args_list, plans[0].recv_rows):
                assert call.kwargs["non_blocking"] is True
                assert call.kwargs["num_permuted_tokens"] == expected_rows
            restored = transport.exchange(actual, splits, recv_splits, plans[1])
            torch.testing.assert_close(
                restored.view(torch.uint8), payload.view(torch.uint8), rtol=0, atol=0
            )


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("fp8_storage", [False, True])
def test_hybridep_engram_lookup_and_gradients(hybridep_group, fp8_storage):
    """Two live lookups per module retain independent plans and match NCCL exactly."""
    if fp8_storage and not _IS_BLACKWELL:
        pytest.skip("MXFP8 needs Blackwell")
    group = hybridep_group
    rank = dist.get_rank(group)
    config = _config()
    config.params_dtype = torch.bfloat16
    config.use_cpu_initialization = False
    models = [
        EPShardedMultiTableEmbedding(
            config,
            (97, 101),
            256,
            config.init_method,
            group,
            fp8_storage=fp8_storage,
            communication_backend=backend,
            hybridep_chunk_size=64,
        )
        for backend in ("nccl", "hybridep", "hybridep")
    ]
    # The same initialized weights must survive two simultaneously live transports.
    for model in models[1:]:
        model.load_state_dict(models[0].state_dict())
    for pattern in ("uneven", "hotspot", "empty_requester", "empty"):
        tokens = (
            0 if pattern == "empty" or (pattern == "empty_requester" and rank == 0) else 37 + rank
        )
        ids = torch.randint(0, 97, (tokens, 3, 2), device="cuda")
        ids[:3] = 0
        if pattern == "hotspot":
            ids.zero_()
        gradient = torch.randn(tokens, 3 * 2 * 256, device="cuda", dtype=torch.bfloat16)
        outputs = []
        for model in models:
            model.zero_grad(set_to_none=True)
            context = patch.object(
                dist, "all_to_all_single", side_effect=AssertionError("NCCL A2A used")
            )
            # The reference must still exercise real NCCL A2A.
            if model is models[0]:
                context = nullcontext()
            with context:
                results, losses = [], []
                for lookup_ids, lookup_grad in ((ids, gradient), (ids.flip(0)[::2], gradient[::2])):
                    count = lookup_ids.shape[0]
                    if fp8_storage:
                        output = model.lookup_quantized(lookup_ids, 3 * 2 * 256)
                        results.extend(
                            (output._rowwise_data.clone(), output._rowwise_scale_inv.clone())
                        )
                        decoded = output.dequantize()[:count]
                    else:
                        decoded = model(lookup_ids).reshape(count, 3 * 2 * 256)
                        results.append(decoded.detach())
                    losses.append((decoded * lookup_grad).sum())
                # Backward for the first lookup runs after the second lookup has
                # installed different counts, including a different round count.
                for loss in losses:
                    loss.backward()
                outputs.append(results)
        for result, model in zip(outputs[1:], models[1:]):
            for actual, expected in zip(result, outputs[0]):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for actual, expected in zip(model.parameters(), models[0].parameters()):
                torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)
        assert models[1].communication.buffer is not models[2].communication.buffer


def test_engram_hybridep_single_rank_needs_no_extension():
    """Selecting HybridEP at EP1 stays a local lookup, including on CPU."""
    config = _config()
    model = EPShardedMultiTableEmbedding(
        config, (97,), 3, config.init_method, communication_backend="hybridep"
    )
    ids = torch.tensor([[0], [96], [0]])
    output = model(ids)
    torch.testing.assert_close(output, model.tables[0].weight[ids])
    output.sum().backward()
    torch.testing.assert_close(model.tables[0].weight.grad[0], torch.full((3,), 2.0))
    assert model.communication.buffer is None


@pytest.mark.parametrize('defer', [False, True])
@pytest.mark.parametrize('tables', [(13,), (13, 7)])
def test_prefetch_duplicate_rows_and_deferred_gradients(defer, tables):
    """Reordered microbatch backwards match dense lookup, without dense per-lookup wgrad."""
    torch.manual_seed(91)
    model = EPShardedMultiTableEmbedding(_config(), tables, 4, _config().init_method)
    reference = [table.weight.detach().clone().requires_grad_() for table in model.tables]
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=defer)
    runtime.attach(model)
    ids = torch.tensor([[0, 1, 1, 0, 2, 1], [3, 3, 0, 1, 3, 3]])[..., None].expand(
        -1, -1, len(tables)
    )
    tickets = [runtime.prefetch(model, ids), runtime.prefetch(model, ids.flip(1))]
    outputs = [runtime.consume(ticket) for ticket in tickets]
    for i in (1, 0):
        addresses = ids if i == 0 else ids.flip(1)
        expected = torch.stack(
            [weight[addresses[..., j]] for j, weight in enumerate(reference)], -2
        )
        torch.testing.assert_close(outputs[i], expected, rtol=0, atol=0)
        grad = torch.randn_like(expected)
        outputs[i].backward(grad)
        expected.backward(grad)
    if defer:
        assert all(table.weight.grad is None for table in model.tables)
        runtime.finish_deferred_gradients()
    for table, ref in zip(model.tables, reference):
        torch.testing.assert_close(table.weight.grad, ref.grad, rtol=1e-6, atol=2e-6)
    assert runtime.used == 0
    with pytest.raises(RuntimeError, match='already been consumed'):
        runtime.consume(tickets[0])


def test_prepared_routes_leave_payload_loading_bounded():
    """Bulk metadata preparation must not allocate every microbatch's payload."""
    model = EPShardedMultiTableEmbedding(_config(), (13, 7), 4, _config().init_method)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    ids = [torch.tensor([[1, 2], [1, 2], [0, 3]]), torch.tensor([[0, 0]])]
    tickets = runtime.prepare([(model, value) for value in ids])
    assert runtime.used == 0 and not runtime.cached
    assert all(ticket.payload is None for ticket in tickets)
    references = [table.weight.detach().clone().requires_grad_() for table in model.tables]
    for ticket, indices in zip(tickets, ids):
        runtime.prefetch_ticket(ticket)
        expected = torch.stack([weight[indices[:, j]] for j, weight in enumerate(references)], 1)
        actual = runtime.consume(ticket)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.sum().backward()
        expected.sum().backward()
    runtime.finish_deferred_gradients()
    for table, expected in zip(model.tables, references):
        torch.testing.assert_close(table.weight.grad, expected.grad, rtol=0, atol=0)
    runtime.reset()
    with pytest.raises(RuntimeError, match='earlier training step'):
        runtime.prefetch_ticket(tickets[0])


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='Symmetric transport needs Blackwell')
@pytest.mark.parametrize('defer', [False, True])
def test_managed_table_reads_survive_flush_and_end_before_mutation(defer):
    """Real managed tickets survive eviction/flush, but cannot read a retired version."""
    Utils.initialize_distributed()
    if dist.get_world_size() != 4:
        pytest.skip('Requires four row shards across two LSA domains')
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    sizes, width = (17, 7), 256
    config = _config()
    model = EPShardedMultiTableEmbedding(
        config,
        sizes,
        width,
        config.init_method,
        ep_group=dist.group.WORLD,
        communication_backend='symmetric',
    ).cuda()
    full_weights = [
        torch.arange(size)[:, None].float() * 11 + torch.arange(width) + table * 101
        for table, size in enumerate(sizes)
    ]
    with torch.no_grad():
        for table, full in zip(model.tables, full_weights):
            table.weight.copy_(full[table.row_start : table.row_end])
            if defer:
                table.weight.main_grad = torch.zeros_like(table.weight)
    positions = torch.tensor([0, 0, 1, 5, 9, 12])
    all_ids = [
        torch.stack(((positions + rank * 3) % sizes[0], (positions + rank) % sizes[1]), -1)
        for rank in range(4)
    ]
    ids_cpu = all_ids[dist.get_rank()]
    ids = ids_cpu.cuda()
    expected = torch.stack([full[ids_cpu[:, i]] for i, full in enumerate(full_weights)], 1)
    runtime = embedding_impl.EngramRuntime(4, defer_grad_transfer=defer)
    runtime.attach(model)
    checks, observed, errors = [], [], []

    def rejected(operation):
        try:
            operation()
        except RuntimeError as error:
            return str(error)
        return None

    try:
        tickets = runtime.prepare([(model, ids)] * 4, hold_table_reads=True)
        transport = model.communication.device_transport
        token = tickets[0].table_read_token
        checks.append(
            ('multi-domain transport', transport.has_gin and transport.comm.team_lsa.n_ranks == 2)
        )
        checks.append(('managed token', token is not None))
        checks.append(('all tickets held', all(t.table_read_token is token for t in tickets)))

        # Leave room for exactly one payload plus its transfer scratch. A
        # required second ticket must evict optional lookahead through _reserve.
        runtime.budget = runtime.used + tickets[0].payload_capacity + tickets[0].lookup_scratch
        runtime.prefetch_ticket(tickets[0])
        checks.append(('first payload loaded', tickets[0].payload is not None))
        second_output = runtime.consume(tickets[1])
        observed.append((second_output.detach(), expected))
        checks.append(('first payload evicted', tickets[0].payload is None))
        runtime.prefetch_ticket(tickets[0])
        checks.append(('first payload reloaded', tickets[0].payload is not None))
        first_output = runtime.consume(tickets[0])
        observed.append((first_output.detach(), expected))
        checks.append(('eviction did not release tables', transport.table_read_token is token))
        runtime.budget = 4 * 1024**2

        second_output.sum().backward()
        checks.append(('deferred mode honored', bool(runtime.pending) == defer))
        # This same operation is used by pressure-driven delivery. It must not
        # retire the read scope while later tickets can still fetch these rows.
        runtime.finish_deferred_gradients()
        checks.append(('flush drained gradients', not runtime.pending))
        checks.append(('flush kept read scope', transport.table_read_token is token))
        runtime.prefetch_ticket(tickets[2])
        checks.append(('lookup after flush', tickets[2].payload is not None))
        first_output.sum().backward()
        pending = list(runtime.pending)
        checks.append(('final pending gradient exists', bool(pending) == defer))

        runtime.finish_table_reads()
        runtime.finish_table_reads()
        checks.append(('final release ended scope', transport.table_read_token is None))
        checks.append(
            (
                'read release preserved pending gradients',
                len(runtime.pending) == len(pending)
                and all(a is c and b is d for (a, b), (c, d) in zip(runtime.pending, pending)),
            )
        )
        # Check both resident and unloaded tickets: a cached payload must not
        # bypass the explicit scope validation just because it needs no lookup.
        errors.append(rejected(lambda: runtime.consume(tickets[2])))
        errors.append(rejected(lambda: runtime.prefetch_ticket(tickets[3])))
        runtime.finish_deferred_gradients()
        checks.append(('delivery after release', not runtime.pending))
        gradients = [
            (table.weight.main_grad if defer else table.weight.grad).detach().clone()
            for table in model.tables
        ]

        runtime.reset()
        runtime.reset()
        checks.append(('reset is idempotent', runtime.used == runtime.resident))
        # The next parameter values reuse the same storage. Forward-only work
        # has no gradient producer to drive finalization, for either defer mode.
        with torch.no_grad():
            for table in model.tables:
                table.weight.add_(1000)
            forward_ticket = runtime.prepare([(model, ids)], hold_table_reads=True)[0]
            output = runtime.consume(forward_ticket, needs_wgrad=False)
            observed.append((output, expected + 1000))
            checks.append(('forward-only has no pending gradients', not runtime.pending))
            runtime.reset()
            runtime.reset()
            checks.append(('reset released active reads', transport.table_read_token is None))
            close_ticket = runtime.prepare([(model, ids)], hold_table_reads=True)[0]
            output = runtime.consume(close_ticket, needs_wgrad=False)
            observed.append((output, expected + 1000))
        runtime.close()
        runtime.close()
        checks.append(('close released active reads', transport.table_read_token is None))
        checks.append(('close destroyed transport once', transport.comm is None))
    finally:
        runtime.close()
    observed = [(actual.cpu(), reference) for actual, reference in observed]
    gradients = [gradient.cpu() for gradient in gradients]
    dist.barrier()
    assert all(value for _, value in checks), checks
    assert all(error is not None for error in errors), errors
    for actual, reference in observed:
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for index, (table, gradient) in enumerate(zip(model.tables, gradients)):
        counts = torch.bincount(torch.cat(all_ids)[:, index], minlength=sizes[index]).float()
        reference = (counts[table.row_start : table.row_end] * 2)[:, None].expand(-1, width)
        torch.testing.assert_close(gradient, reference, rtol=0, atol=0)


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='Symmetric transport needs Blackwell')
@pytest.mark.parametrize('hold_table_reads', [False, True])
def test_prepared_payload_waits_only_for_published_table_reads(hold_table_reads):
    """Managed prefetch overlaps later caller work; standalone lookups still join it."""
    Utils.initialize_distributed()
    if dist.get_world_size() != 4:
        pytest.skip('Requires four row shards')
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    config = _config()
    model = EPShardedMultiTableEmbedding(
        config,
        (17,),
        256,
        config.init_method,
        ep_group=dist.group.WORLD,
        communication_backend='symmetric',
    ).cuda()
    full = torch.arange(17)[:, None].float() * 11 + torch.arange(256)
    table = model.tables[0]
    with torch.no_grad():
        table.weight.copy_(full[table.row_start : table.row_end])
    ids_cpu = torch.tensor([[0], [0], [5], [16]])
    ids = ids_cpu.cuda()
    runtime = embedding_impl.EngramRuntime(8)
    runtime.attach(model)
    try:
        first, second = runtime.prepare([(model, ids)] * 2, hold_table_reads=hold_table_reads)
        runtime.prefetch_ticket(first)
        # Compile and finish the same transport shape before checking overlap.
        runtime.stream.synchronize()
        caller_done = torch.cuda.Event()
        torch.cuda._sleep(2_000_000_000)
        caller_done.record()
        runtime.prefetch_ticket(second)
        prefetched = torch.cuda.Event()
        prefetched.record(runtime.stream)
        prefetched.synchronize()
        assert caller_done.query() != hold_table_reads
        output = runtime.consume(second, needs_wgrad=False)
        torch.testing.assert_close(output.cpu(), full[ids_cpu], rtol=0, atol=0)
    finally:
        runtime.close()


@pytest.mark.parametrize('budget, can_prefetch', [(80, True), (79, False)])
def test_prefetch_delivers_pending_gradients_without_evicting_payloads(budget, can_prefetch):
    """Queued gradients yield to a payload only when delivery makes enough room."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 4, _config().init_method)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    runtime.budget = budget
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    ids = [torch.tensor([[1], [1], [3]]), torch.tensor([[5], [5], [7]])]
    ids.append(torch.tensor([[9], [10], [11]]))
    tickets = runtime.prepare([(model, value) for value in ids])
    runtime.prefetch_ticket(tickets[0])
    runtime.consume(tickets[0]).sum().backward()
    runtime.prefetch_ticket(tickets[1])
    nearer_payload = tickets[1].payload
    # Two FP32 rows of width four: 32 bytes of gradients and 32 of payload.
    assert runtime.used == 64 and len(runtime.pending) == 1

    runtime.prefetch_ticket(tickets[2])
    # Delivery frees 32 bytes; keeping both payloads needs exactly 32 + 48.
    assert (tickets[2].payload is not None) == can_prefetch
    assert tickets[1].payload is nearer_payload
    assert len(runtime.pending) == (0 if can_prefetch else 1)
    expected = torch.zeros_like(weight)
    if can_prefetch:
        expected[1], expected[3] = 2, 1
    torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)

    for ticket, indices in zip(tickets[1:], ids[1:]):
        actual = runtime.consume(ticket)
        torch.testing.assert_close(actual, weight[indices], rtol=0, atol=0)
        actual.sum().backward()
    runtime.finish_deferred_gradients()
    expected[1], expected[3], expected[5], expected[7], expected[9:12] = 2, 1, 2, 1, 1
    torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
    assert not runtime.cached and not runtime.pending
    assert runtime.used == 0 and runtime.peak <= budget


def _batched_route_counts_worker(rank, rendezvous):
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        transport = embedding_impl._EngramAllToAll(dist.group.WORLD, 'nccl', 64, 32)
        counts = [torch.tensor([2, 0]) * rank, torch.tensor([0, 3, 1, 0]) * (1 - rank)]
        expected = [transport.exchange_counts(value, global_counts=True) for value in counts]
        with patch.object(
            dist, 'all_gather_into_tensor', wraps=dist.all_gather_into_tensor
        ) as gather:
            actual = transport.exchange_counts_batch(counts)
        assert gather.call_count == 1
        for result, reference in zip(actual, expected):
            assert result[:3] == reference[:3]
            for plan, expected_plan in zip(result[3], reference[3]):
                assert plan.max_rows == expected_plan.max_rows
                torch.testing.assert_close(
                    plan.peer_counts, expected_plan.peer_counts, rtol=0, atol=0
                )
        model = EPShardedMultiTableEmbedding(
            _config(), (13, 7), 4, _config().init_method, dist.group.WORLD
        )
        runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
        runtime.attach(model)
        ids = [torch.tensor([[rank, 1], [rank, 1]]), torch.empty(0, 2, dtype=torch.long)]
        with patch.object(
            dist, 'all_gather_into_tensor', wraps=dist.all_gather_into_tensor
        ) as gather:
            tickets = runtime.prepare([(model, value) for value in ids])
        assert gather.call_count == 1
        for ticket, value in zip(tickets, ids):
            expected = model(value)
            actual = runtime.consume(ticket)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            actual.sum().backward()
        runtime.finish_deferred_gradients()
        runtime.close()
    finally:
        dist.destroy_process_group()


def test_batched_route_counts_preserve_skewed_and_empty_routes():
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(_batched_route_counts_worker, args=(directory + '/rendezvous',), nprocs=2)


def _batched_window_changes_worker(rank, rendezvous):
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        transport = embedding_impl._EngramAllToAll(dist.group.WORLD, 'nccl', 64, 32)
        transport.backend = 'symmetric'
        transport.device_transport = SimpleNamespace(
            _table_changes=lambda entries: [rank == 1, False]
        )
        counts = [
            torch.tensor([2, 1]) if rank == 0 else torch.tensor([0, 3]),
            torch.zeros(4, dtype=torch.int64),
        ]
        storage = [(object(), [torch.empty(1)], []), (object(), [torch.empty(1)], [])]
        with (
            patch.object(
                dist, 'all_gather_into_tensor', wraps=dist.all_gather_into_tensor
            ) as gather,
            patch.object(dist, 'all_reduce', side_effect=AssertionError('extra flag collective')),
        ):
            plans, changed = transport.exchange_counts_batch(counts, table_storage=storage)
        assert gather.call_count == 1
        assert changed == [True, False]
        forward, reverse = plans[0][3]
        expected = [[0, 2, 0, 2], [2, 1, 2, 0]] if rank == 0 else [[0, 0, 0, 1], [0, 3, 1, 3]]
        torch.testing.assert_close(forward.device_splits, torch.tensor(expected))
        torch.testing.assert_close(reverse.device_splits, torch.tensor(expected)[:, [2, 3, 0, 1]])
        assert forward.device_cache is None and reverse.device_cache is None
        forward.device_cache = object()
        assert reverse.device_cache is None
        for empty_plan in plans[1][3]:
            assert empty_plan.max_rows == 0
            torch.testing.assert_close(
                empty_plan.device_splits, torch.zeros(2, 4, dtype=torch.int64)
            )
    finally:
        dist.destroy_process_group()


def test_batched_counts_include_remote_window_changes_and_device_splits():
    """A storage change on one owner must invalidate every rank's matching window."""
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(_batched_window_changes_worker, args=(directory + '/rendezvous',), nprocs=2)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_prepare_compacts_routes_after_one_count_readback(monkeypatch, device):
    """Capacity-sized dedup outputs must not retain padded storage for the whole step."""
    if device == 'cuda' and (not torch.cuda.is_available() or not embedding_impl.HAVE_TRITON):
        pytest.skip('CUDA and Triton are required')
    model = EPShardedMultiTableEmbedding(_config(), (7,), 4, _config().init_method).to(device)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    ids = [
        torch.tensor([[3], [1], [3], [0]] * 32, device=device),
        torch.tensor([[6], [6], [2], [2]] * 32, device=device),
    ]
    count_batches = []
    exchange = model.communication.exchange_counts_batch

    def exchange_counts(values, **kwargs):
        count_batches.append(len(values))
        return exchange(values, **kwargs)

    monkeypatch.setattr(model.communication, 'exchange_counts_batch', exchange_counts)
    if device == 'cuda':

        def reject_dynamic_unique(*args, **kwargs):
            raise AssertionError('prepare must not read a dynamic unique length per lookup')

        monkeypatch.setattr(torch, 'unique', reject_dynamic_unique)
    try:
        tickets = runtime.prepare([(model, value) for value in ids])
        assert count_batches == [2]
        for ticket, value, count in zip(tickets, ids, (3, 2)):
            assert ticket.requests.shape == (count, 2)
            assert ticket.requests.untyped_storage().nbytes() == count * 2 * 8
            assert ticket.order.untyped_storage().nbytes() == count * 8
            output = runtime.consume(ticket)
            torch.testing.assert_close(output, model.tables[0].weight[value])
            output.sum().backward()
        runtime.finish_deferred_gradients()
        expected = torch.tensor([32, 32, 64, 64, 0, 0, 64], device=device)
        torch.testing.assert_close(
            model.tables[0].weight.grad, expected[:, None].expand(-1, 4).float()
        )
    finally:
        runtime.close()


def test_prepare_tables_retains_the_storage_used_for_change_detection():
    model = EPShardedMultiTableEmbedding(_config(), (7,), 4, _config().init_method)
    transport = model.communication
    transport.device_transport = SimpleNamespace(
        _initialize=lambda device, workspace_bytes: None,
        _register_tables_batch=lambda entries, *, changed: [entries[0][1][0]],
    )
    storage = [(model, *transport._table_storage(model))]
    original = model.tables[0].weight
    model.tables[0].weight = torch.nn.Parameter(torch.zeros_like(original))
    prepared = transport.prepare_tables([model], storage=storage, changed=[True])
    assert prepared[model][0][0] is original
    assert prepared[model][2] is original


def test_prepare_reserves_split_metadata_before_pending_gradient_flush(monkeypatch):
    """New descriptor storage must not coexist with an already full delivery budget."""
    model = EPShardedMultiTableEmbedding(_config(), (7,), 4, _config().init_method)
    model.ep_size = 2
    transport = model.communication
    transport.backend, transport.size = 'symmetric', 2
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    workspace = runtime.resident
    runtime.budget = workspace + 1024
    runtime.used = workspace + 768
    pending = SimpleNamespace(
        module=model, gradient_capacity=768, gradient_scratch=256, owner_requests=None
    )
    runtime.pending = [(pending, torch.empty(0))]
    events = []
    submit = runtime.submit_deferred_gradients

    def deliver():
        assert events == []  # The new arena has not been allocated yet.
        runtime.peak = max(runtime.peak, runtime.used + pending.gradient_scratch)
        runtime.used -= pending.gradient_capacity
        runtime.pending.clear()
        events.append('delivered')

    def prepare_counts(counts, *, table_storage):
        assert events == ['delivered']
        assert runtime.used == workspace + 512
        events.append('allocated')
        arena = torch.empty((2, 2, 4), dtype=torch.int64)
        peers = torch.tensor([[1, 0], [0, 0]])
        plans = tuple(
            embedding_impl._EngramRowExchangePlan(1, peers, arena[direction])
            for direction in range(2)
        )
        return [([1, 0], [1, 0], [1], plans)], [False]

    # Exercise the CUDA metadata budget on CPU; the transport boundary above
    # substitutes only allocation/communication, not the runtime reservation.
    counts = SimpleNamespace(is_cuda=True, element_size=lambda: 8)
    monkeypatch.setattr(
        model,
        '_local_requests',
        lambda rows, tables: (torch.tensor([[0, 1]]), torch.tensor([0]), counts),
    )
    monkeypatch.setattr(runtime, 'submit_deferred_gradients', deliver)
    monkeypatch.setattr(runtime, '_prepare_owner_routes', lambda tickets, headroom: None)
    monkeypatch.setattr(transport, 'exchange_counts_batch', prepare_counts)
    monkeypatch.setattr(transport, 'prepare_tables', lambda modules, **kwargs: {})
    ticket = runtime.prepare([(model, torch.tensor([[1]]))])[0]
    assert events == ['delivered', 'allocated']
    assert ticket.metadata_capacity == 512
    assert runtime.used == runtime.resident == workspace + 512
    assert runtime.peak <= runtime.budget
    monkeypatch.setattr(runtime, 'submit_deferred_gradients', submit)
    runtime.reset()
    assert runtime.used == runtime.resident == workspace


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA split storage')
@pytest.mark.parametrize('rank', [0, 1, 2])
def test_batched_gpu_split_descriptors_cover_multiple_table_counts(rank):
    transport = embedding_impl._EngramAllToAll(None)
    transport.size, transport.rank = 3, rank
    gathered = torch.tensor(
        [
            [2, 0, 1, 1, 0, 0, 0, 2, 1, 0, 1],
            [0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0],
            [3, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0],
        ]
    )
    expected = [
        [[[0, 2, 0, 2], [2, 0, 2, 0], [2, 1, 2, 3]], [[0, 1, 0, 1], [1, 0, 1, 0], [1, 3, 1, 2]]],
        [[[0, 0, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0]], [[0, 0, 0, 0], [0, 2, 0, 2], [2, 0, 2, 0]]],
        [[[0, 3, 0, 1], [3, 0, 1, 0], [3, 0, 1, 0]], [[0, 2, 0, 3], [2, 0, 3, 0], [2, 0, 3, 0]]],
    ]
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        device_counts = gathered.cuda()
        actual = transport._device_row_splits(device_counts, [3, 6])
        repeated = transport._device_row_splits(device_counts, [3, 6])
    # Match the caller's required producer dependency before consuming a new plan.
    torch.cuda.current_stream().wait_stream(producer)
    actual.record_stream(torch.cuda.current_stream())
    repeated.record_stream(torch.cuda.current_stream())
    forward = torch.tensor(expected[rank])
    torch.testing.assert_close(actual[:, 0].cpu(), forward)
    torch.testing.assert_close(actual[:, 1].cpu(), forward[:, :, [2, 3, 0, 1]])
    torch.testing.assert_close(actual, repeated, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA split storage')
def test_prepared_gpu_split_metadata_is_reserved_until_reset():
    model = EPShardedMultiTableEmbedding(_config(), (7,), 4, _config().init_method)
    model.ep_size = 2
    model.communication.backend = 'symmetric'
    runtime = embedding_impl.EngramRuntime(1)
    peers = torch.tensor([[1, 0], [0, 1]])
    arena = torch.empty((2, 2, 2, 4), dtype=torch.int64, device='cuda')
    tickets = []
    for index in range(2):
        plans = tuple(
            embedding_impl._EngramRowExchangePlan(1, peers, arena[index, direction])
            for direction in range(2)
        )
        tickets.append(
            runtime._make_ticket(
                model,
                (1, 1),
                torch.tensor([0]),
                torch.tensor([[0, 1]]),
                torch.tensor([0]),
                [1, 0],
                [1, 0],
                [1],
                plans,
                None,
            )
        )
    assert tickets[0].metadata_capacity >= arena.nbytes
    assert tickets[1].metadata_capacity == 0
    assert runtime.used == runtime.resident == tickets[0].metadata_capacity
    runtime.finish_deferred_gradients()
    assert runtime.used == tickets[0].metadata_capacity
    runtime.reset()
    assert runtime.used == runtime.resident == 0
    assert all(
        plan.device_splits is None and plan.device_cache is None
        for ticket in tickets
        for plan in ticket.plans
    )


def test_parameter_domains_have_stable_optimizer_groups(monkeypatch):
    from megatron.core.optimizer.optimizer import MegatronOptimizer
    from megatron.core.process_groups_config import get_parameter_parallel_domain

    monkeypatch.setattr(dist, 'get_world_size', lambda **kwargs: 1)
    monkeypatch.setattr(
        dist, 'all_gather_object', lambda out, value, **kwargs: out.__setitem__(0, value)
    )
    ordered = []
    for names in (['dense', 'engram'], ['engram', 'dense']):
        model = torch.nn.Module()
        for name in names:
            param = torch.nn.Parameter(torch.ones(2, 2))
            if name == 'engram':
                param.parallel_domain = name
                param.allreduce = False
            model.register_parameter(name, param)
        ordered.append(_get_param_groups([model], OptimizerConfig(lr=0.1), {}))
    assert [get_parameter_parallel_domain(group) for group in ordered[0]] == ['dense', 'engram']
    assert [get_parameter_parallel_domain(group) for group in ordered[1]] == ['dense', 'engram']
    saved = [
        {**group, '_tag': get_parameter_parallel_domain(group)} for group in reversed(ordered[0])
    ]
    restored = MegatronOptimizer._filter_and_reorder_param_groups(ordered[1], saved)
    assert [group['_tag'] for group in restored] == ['dense', 'engram']


def test_gradient_storage_reuses_coalesced_ranges_with_completion_dependencies():
    """Variable-size sources reuse physical bytes and retain every prior reader fence."""
    storage = embedding_impl._EngramGradientStorage(2048, torch.device('cpu'))
    first, second = storage.allocate(512), storage.allocate(1024)
    assert first[0] == 0 and second[0] == 512
    assert storage.allocate(1024) is None
    producer = object()
    first_ready = embedding_impl._EngramStreamEvent(object(), producer, 1)
    second_ready = embedding_impl._EngramStreamEvent(object(), producer, 2)
    storage.release(first[0], 512, first_ready)
    storage.release(second[0], 1024, second_ready)
    merged = storage.allocate(1536)
    assert merged[0] == 0
    assert merged[1].data_ptr() == first[1].data_ptr() == storage.buffer.data_ptr()
    assert merged[2] == (second_ready,)
    assert storage.buffer.untyped_storage().nbytes() == 2048
    merged[1].fill_(7)
    assert torch.equal(first[1], torch.full((512,), 7, dtype=torch.uint8))
    assert storage.allocate(1024) is None


def test_gradient_storage_unrelated_release_preserves_old_range_dependency():
    """Retiring B must not make a writer of A wait for B's later reader."""
    storage = embedding_impl._EngramGradientStorage(1536, torch.device('cpu'))
    first, occupied, last = [storage.allocate(512) for _ in range(3)]
    producer = object()
    older = embedding_impl._EngramStreamEvent(object(), producer, 1)
    newer = embedding_impl._EngramStreamEvent(object(), producer, 2)
    storage.release(first[0], 512, older)
    storage.release(last[0], 512, newer)
    reused = storage.allocate(512)
    assert reused[0] == first[0]
    assert reused[2] == (older,)
    assert storage.allocate(1024) is None  # The occupied middle must remain a gap.
    assert storage.allocate(512)[2] == (newer,)


def test_gradient_storage_partial_reuse_keeps_unconsumed_tail_dependency():
    """A small reuse may not inherit the dependency of an adjacent unused tail."""
    storage = embedding_impl._EngramGradientStorage(2048, torch.device('cpu'))
    first, second = storage.allocate(1024), storage.allocate(1024)
    producer = object()
    older = embedding_impl._EngramStreamEvent(object(), producer, 1)
    newer = embedding_impl._EngramStreamEvent(object(), producer, 2)
    storage.release(first[0], 1024, older)
    storage.release(second[0], 1024, newer)
    assert storage.largest_free_range() == 2048
    prefix = storage.allocate(512)
    assert prefix[0] == 0 and prefix[2] == (older,)
    spanning = storage.allocate(1024)
    assert spanning[0] == 512 and spanning[2] == (newer,)
    tail = storage.allocate(512)
    assert tail[0] == 1536 and tail[2] == (newer,)
    assert storage.allocate(512) is None
    assert storage.largest_free_range() == 0


def test_gradient_storage_spanning_ranges_keeps_independent_producers():
    """Use the latest touched fence per producer, excluding the unallocated tail."""
    storage = embedding_impl._EngramGradientStorage(2048, torch.device('cpu'))
    allocations = [storage.allocate(512) for _ in range(4)]
    first, second = object(), object()
    events = [
        embedding_impl._EngramStreamEvent(object(), producer, sequence)
        for sequence, producer in enumerate((first, second, first, second), start=1)
    ]
    for allocation, event in zip(allocations, events):
        storage.release(allocation[0], 512, event)
    spanning = storage.allocate(1536)
    assert spanning[0] == 0
    assert set(spanning[2]) == {events[2], events[1]}
    tail = storage.allocate(512)
    assert tail[0] == 1536 and tail[2] == (events[3],)


def test_gradient_storage_variable_reuse_matches_cell_ownership():
    """Fragmented allocation preserves first-fit addresses and exact prior readers."""
    storage = embedding_impl._EngramGradientStorage(32 * 512, torch.device('cpu'))
    occupied, readers, live = [False] * 32, [None] * 32, []
    producers = [object(), object()]
    generator = torch.Generator().manual_seed(7123)
    for sequence in range(1, 401):
        if live and int(torch.randint(3, (), generator=generator)) == 0:
            index = int(torch.randint(len(live), (), generator=generator))
            start, count = live.pop(index)
            event = embedding_impl._EngramStreamEvent(object(), producers[sequence % 2], sequence)
            storage.release(start * 512, count * 512, event)
            occupied[start : start + count] = [False] * count
            readers[start : start + count] = [event] * count
        else:
            count = int(torch.randint(1, 8, (), generator=generator))
            start = next((i for i in range(33 - count) if not any(occupied[i : i + count])), None)
            allocation = storage.allocate(count * 512)
            if start is None:
                assert allocation is None
                continue
            assert allocation[0] == start * 512
            expected = []
            for producer in producers:
                touched = [
                    event
                    for event in readers[start : start + count]
                    if event is not None and event.stream is producer
                ]
                if touched:
                    expected.append(max(touched, key=lambda event: event.sequence))
            assert set(allocation[2]) == set(expected)
            occupied[start : start + count] = [True] * count
            live.append((start, count))
        assert len(storage.free) <= 32
        assert sum(end - start for start, end, _ in storage.free) == occupied.count(False) * 512


@pytest.mark.parametrize('pool_state', ['absent', 'new', 'stable', 'resized'])
def test_prepare_owner_routes_reuses_only_stable_pool_join(monkeypatch, pool_state):
    """Keep publication/allocation joins; skip only the steady owner-route rejoin."""
    model = EPShardedMultiTableEmbedding(_config(), (7,), 4, _config().init_method)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    transport = model.communication
    transport.backend, transport.size = 'symmetric', 2
    monkeypatch.setattr(
        transport,
        'exchange_counts_batch',
        lambda counts, **kwargs: ([([2], [2], [2], (None, None))], None),
    )
    monkeypatch.setattr(transport, 'prepare_tables', lambda *args, **kwargs: {})
    contexts = []

    def context(device, *, wait_for_current=True):
        contexts.append(wait_for_current)
        return nullcontext()

    monkeypatch.setattr(runtime, '_stream_context', context)
    monkeypatch.setattr(runtime, '_prepare_owner_routes', lambda *args: None)
    if pool_state in ('stable', 'resized'):
        runtime.gradient_pool = object()
    if pool_state in ('new', 'resized'):
        monkeypatch.setattr(
            runtime,
            '_prepare_gradient_pool',
            lambda tickets: setattr(runtime, 'gradient_pool', object()),
        )
    runtime.prepare([(model, torch.tensor([[1], [2]]))])
    assert contexts == [True, pool_state != 'stable']


def test_runtime_finish_joins_once_per_consumer_until_new_work(monkeypatch):
    """Lifecycle boundaries may share a join, but every consumer needs its own."""
    runtime = embedding_impl.EngramRuntime(1)
    runtime.stream = object()
    first, second = object(), object()
    current, joins = [first], []
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *args: current[0])
    monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(
        runtime.dependencies, 'wait_stream', lambda dst, src: joins.append((dst, src))
    )
    runtime.finish_deferred_gradients()
    runtime.reset()
    runtime.finish_deferred_gradients()
    assert joins == [(first, runtime.stream)]
    current[0] = second
    runtime.reset()
    assert joins == [(first, runtime.stream), (second, runtime.stream)]
    with runtime._stream_context(torch.device('cuda'), wait_for_current=False):
        pass
    runtime.finish_deferred_gradients()
    runtime.reset()
    assert joins[-1] == (second, runtime.stream) and len(joins) == 3
    current[0] = first
    runtime.finish_deferred_gradients()
    assert joins[-1] == (first, runtime.stream) and len(joins) == 4


def test_runtime_finish_rejoins_after_nested_context_tail(monkeypatch):
    """A join inside a nested operation cannot cover the enclosing operation's tail."""
    runtime = embedding_impl.EngramRuntime(1)
    runtime.stream = object()
    consumer, joins = object(), []
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *args: consumer)
    monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(
        runtime.dependencies, 'wait_stream', lambda dst, src: joins.append((dst, src))
    )
    with runtime._stream_context(torch.device('cuda'), wait_for_current=False):
        with runtime._stream_context(torch.device('cuda'), wait_for_current=False):
            runtime.finish_deferred_gradients()
        runtime.finish_deferred_gradients()
    runtime.finish_deferred_gradients()
    assert len(joins) == 3
    runtime.reset()
    assert len(joins) == 3


def test_stream_dependencies_skip_only_ordered_producer_events(monkeypatch):
    """A frontier covers older events on one stream, never later or independent work."""

    class Stream:
        def __init__(self, handle):
            self.cuda_stream = handle
            self.device = torch.device('cuda', 0)
            self.events, self.streams = [], []

        def wait_event(self, event):
            self.events.append(event)

        def wait_stream(self, stream):
            self.streams.append(stream)

    class Event:
        def record(self, stream):
            self.stream = stream

    monkeypatch.setattr(torch.cuda, 'Event', Event)
    dependencies = embedding_impl._EngramStreamDependencies()
    first, second, consumer, other_consumer = [Stream(i) for i in range(4)]
    older, newer = dependencies.record(first), dependencies.record(first)
    independent = dependencies.record(second)
    dependencies.wait(consumer, newer)
    dependencies.wait(consumer, older)
    dependencies.wait(consumer, newer)
    assert consumer.events == [newer.event]
    dependencies.wait(consumer, independent)
    assert consumer.events == [newer.event, independent.event]
    dependencies.wait(other_consumer, older)
    assert other_consumer.events == [older.event]

    before = dependencies.record(first)
    dependencies.wait_stream(consumer, first)
    dependencies.wait(consumer, before)
    after = dependencies.record(first)
    dependencies.wait(consumer, after)
    assert consumer.streams == [first]
    assert consumer.events == [newer.event, independent.event, after.event]
    dependencies.wait(first, after)
    assert not first.events

    # Route reset does not destroy the arena. Its free ranges can still carry
    # fences joined before reset, while newly recorded work must get a new wait.
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.dependencies = dependencies
    runtime.gradient_pool = embedding_impl._EngramGradientStorage(
        512, torch.device('cpu'), dependencies=dependencies
    )
    runtime.used = runtime.resident = 512
    allocation = runtime.gradient_pool.allocate(512)
    runtime.gradient_pool.release(allocation[0], 512, after)
    runtime.reset()
    reused = runtime.gradient_pool.allocate(512)
    assert reused[1].data_ptr() == allocation[1].data_ptr()
    for fence in reused[2]:
        runtime.dependencies.wait(consumer, fence)
    assert consumer.events == [newer.event, independent.event, after.event]
    next_step = runtime.dependencies.record(first)
    runtime.dependencies.wait(consumer, next_step)
    assert consumer.events == [newer.event, independent.event, after.event, next_step.event]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA reusable gradient storage')
def test_gradient_storage_reuse_protects_delayed_range_readers():
    """Rewriting each range waits for its own real CUDA reader, across partial reuse."""
    dependencies = embedding_impl._EngramStreamDependencies()
    storage = embedding_impl._EngramGradientStorage(
        2048, torch.device('cuda'), dependencies=dependencies
    )
    producer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    observed = torch.empty_like(storage.buffer)
    reader.wait_stream(torch.cuda.current_stream())
    first, second = storage.allocate(1024), storage.allocate(1024)
    with torch.cuda.stream(producer):
        for event in (*first[2], *second[2]):
            dependencies.wait(producer, event)
        first[1].fill_(11)
        second[1].fill_(22)
        initialized = dependencies.record(producer)
    with torch.cuda.stream(reader):
        dependencies.wait(reader, initialized)
        torch.cuda._sleep(2_000_000)
        observed[:1024].copy_(first[1])
        older = dependencies.record(reader)
        torch.cuda._sleep(2_000_000)
        observed[1024:].copy_(second[1])
        newer = dependencies.record(reader)
    storage.release(first[0], 1024, older)
    storage.release(second[0], 1024, newer)
    with torch.cuda.stream(producer):
        for size, expected in ((512, older), (1024, newer), (512, newer)):
            _, data, events = storage.allocate(size)
            assert events == (expected,)
            for event in events:
                dependencies.wait(producer, event)
            data.fill_(77)
    torch.cuda.current_stream().wait_stream(reader)
    torch.cuda.current_stream().wait_stream(producer)
    torch.testing.assert_close(observed[:1024], torch.full_like(observed[:1024], 11))
    torch.testing.assert_close(observed[1024:], torch.full_like(observed[1024:], 22))
    torch.testing.assert_close(storage.buffer, torch.full_like(storage.buffer, 77))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA reusable gradient storage')
def test_gradient_storage_reuses_ranges_without_host_waits_across_reset(monkeypatch):
    """Real retained backward reuses bounded addresses and asynchronously hands off writes."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 256, _config().init_method).cuda()
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    ids = [
        torch.tensor(value, device='cuda').reshape(-1, 1) for value in ([1, 1, 2, 3], [1, 4], [])
    ]
    ids[-1] = ids[-1].long()
    tickets = runtime.prepare([(model, value) for value in ids])
    outputs = [runtime.consume(ticket) for ticket in tickets]
    arena_address = runtime.gradient_pool.buffer.data_ptr()
    arena_capacity = runtime.gradient_pool.buffer.numel()
    addresses, enqueue = [], runtime.enqueue

    def record_source(ticket, gradient):
        if gradient.numel():
            addresses.append(gradient.data_ptr())
            assert gradient.untyped_storage().data_ptr() == arena_address
        enqueue(ticket, gradient)

    def reject_host_wait(*args, **kwargs):
        pytest.fail('Steady gradient delivery must only enqueue CUDA dependencies')

    monkeypatch.setattr(runtime, 'enqueue', record_source)
    try:
        with monkeypatch.context() as no_wait:
            no_wait.setattr(torch.cuda.Event, 'synchronize', reject_host_wait)
            no_wait.setattr(torch.cuda.Stream, 'synchronize', reject_host_wait)
            for _ in range(8):
                for output in outputs:
                    output.sum().backward(retain_graph=True)
            runtime.finish_deferred_gradients()
            repeated_grad = weight.main_grad.clone()
            assert runtime.used == runtime.resident == arena_capacity
            assert not runtime.pending and not runtime.inflight
            runtime.reset()
            assert runtime.gradient_pool.buffer.data_ptr() == arena_address
            weight.main_grad.zero_()
            # The next generation reuses the same allocation and completion
            # dependencies; the prepare count-readback remains permitted.
            ticket = runtime.prepare([(model, ids[0])])[0]
            runtime.consume(ticket).sum().backward()
            runtime.finish_deferred_gradients()
        repeated_expected = torch.zeros_like(weight)
        repeated_expected[1], repeated_expected[2:5] = 24, 8
        torch.testing.assert_close(repeated_grad, repeated_expected, rtol=0, atol=0)
        expected = torch.zeros_like(weight)
        expected[1], expected[2:4] = 2, 1
        torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
        assert len(set(addresses)) < len(addresses)
        assert runtime.gradient_pool.buffer.numel() == arena_capacity
        assert runtime.peak <= runtime.budget
    finally:
        runtime.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA reusable gradient storage')
def test_gradient_storage_retires_inflight_before_flushing_pending():
    """A reusable submitted range must not force an unrelated pending singleton out."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 256, _config().init_method).cuda()
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    ids = torch.tensor([[1], [3]], device='cuda')
    try:
        first, second = runtime.prepare([(model, ids), (model, ids)])
        gradient = runtime._acquire_gradient(first, torch.float32, weight.device)
        first_address = gradient.data_ptr()
        gradient.fill_(1)
        runtime.enqueue(first, gradient)
        runtime.submit_deferred_gradients()
        gradient = runtime._acquire_gradient(second, torch.float32, weight.device)
        gradient.fill_(2)
        runtime.enqueue(second, gradient)
        assert len(runtime.pending) == len(runtime.inflight) == 1
        pending = runtime.pending[0]

        # There is no unused arena range. The first transfer already provides
        # sufficient reusable storage, with its GPU completion fence retained.
        reused = runtime._acquire_gradient(first, torch.float32, weight.device)
        assert len(runtime.pending) == 1 and runtime.pending[0] is pending
        assert not runtime.inflight
        assert reused.data_ptr() == first_address
        reused.fill_(3)
        runtime.enqueue(first, reused)
        runtime.finish_deferred_gradients()
        expected = torch.zeros_like(weight)
        expected[1], expected[3] = 6, 6
        torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
    finally:
        runtime.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA reusable gradient storage')
def test_gradient_storage_empty_reuse_and_initial_producer_dependency(monkeypatch):
    """Direct producers can use prepared storage before any payload consumer fence."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 256, _config().init_method).cuda()
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    caller, producer = torch.cuda.current_stream(), torch.cuda.Stream()
    ids = torch.empty((0, 1), device='cuda', dtype=torch.int64)
    try:
        ticket = runtime.prepare([(model, ids)])[0]
        producer.wait_stream(caller)
        for _ in range(3):
            with torch.cuda.stream(producer):
                gradient = runtime._acquire_gradient(ticket, torch.float32, weight.device)
                runtime.enqueue(ticket, gradient)
            runtime.finish_deferred_gradients()
        assert runtime.gradient_pool.buffer.numel() == 0
        torch.testing.assert_close(weight.main_grad, torch.zeros_like(weight), rtol=0, atol=0)

        # Grow explicitly while preparing nonempty storage, then use it directly
        # on a producer that has not consumed a prefetched payload.
        ticket = runtime.prepare([(model, torch.tensor([[1], [3]], device='cuda'))])[0]
        producer.wait_stream(caller)
        with torch.cuda.stream(producer):
            gradient = runtime._acquire_gradient(ticket, torch.float32, weight.device)
            gradient.fill_(3)
            runtime.enqueue(ticket, gradient)
        runtime.finish_deferred_gradients()
        expected = torch.zeros_like(weight)
        expected[1], expected[3] = 3, 3
        torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
    finally:
        runtime.close()


def test_async_gradient_submission_retains_routes_and_repeated_backward():
    """Submitting a write does not release its inputs or a still-used owner cache."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 4, _config().init_method)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    ids = torch.tensor([[1], [1], [3]])
    ticket = runtime.prefetch(model, ids)
    ticket.owner_requests = ticket.requests.clone()
    ticket.gradient_order = torch.tensor([0, 1])
    ticket.route_capacity = 48
    runtime.routes.append(ticket)
    runtime.used += 48
    output = runtime.consume(ticket)
    output.sum().backward(retain_graph=True)
    runtime.submit_deferred_gradients()
    assert not runtime.pending and runtime.inflight
    assert runtime.used == 80  # 32 bytes of gradients plus the 48-byte owner cache.
    assert ticket.owner_requests is not None

    output.sum().backward()
    runtime.submit_deferred_gradients()
    assert runtime.used == 112
    assert ticket.owner_requests is not None
    # There is no pending entry now, but finalization must join both submissions.
    runtime.finish_deferred_gradients()
    expected = torch.zeros_like(weight)
    expected[1], expected[3] = 4, 2
    torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
    assert not runtime.inflight and not runtime.routes and runtime.used == 0


@pytest.mark.parametrize(
    'budget,size,expected',
    [
        (192, 32, True),
        (223, 32, True),
        (224, 32, False),
        (191, 32, False),
        (192, 0, False),
        (127, 32, False),
        (240, 64, True),
    ],
)
def test_async_gradient_watermark_keeps_merge_headroom(budget, size, expected):
    """Submit before the next allocation would strand an otherwise feasible pair."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 4, _config().init_method)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    model.tables[0].weight.main_grad = torch.zeros_like(model.tables[0].weight)
    ids = torch.tensor([[1], [1], [3]])
    for _ in range(2):
        runtime.consume(runtime.prefetch(model, ids)).sum().backward()
    # Two 32-byte sources remain live. Merging also needs two 32-byte gradients
    # and two 32-byte ID arrays: 128 bytes, versus zero scratch for a singleton.
    assert runtime.used == 64
    runtime.budget = budget
    assert runtime._should_submit_gradients(size) is expected
    # This is only a CUDA early-submission policy; CPU reservations keep their
    # existing pressure-only behavior, even when the lookahead watermark fires.
    runtime._reserve(size)
    assert len(runtime.pending) == 2 and not runtime.inflight
    assert runtime.used == 64 + size and runtime.peak <= budget


@pytest.mark.parametrize('grouping', ['same', 'different_module', 'different_wire'])
def test_async_gradient_watermark_respects_merge_compatibility(grouping):
    """A pair must share its table module and cached/fallback wire format."""
    models = [
        EPShardedMultiTableEmbedding(_config(), (19,), 4, _config().init_method) for _ in range(2)
    ]
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    for model in models:
        runtime.attach(model)
        model.tables[0].weight.main_grad = torch.zeros_like(model.tables[0].weight)
    ids = torch.tensor([[1], [1], [3]])
    for index in range(2):
        model = models[index if grouping == 'different_module' else 0]
        runtime.consume(runtime.prefetch(model, ids)).sum().backward()
    if grouping == 'different_wire':
        ticket = runtime.pending[1][0]
        ticket.owner_requests = ticket.requests.clone()
    runtime.budget = 192
    assert runtime._should_submit_gradients(32) is (grouping == 'same')
    assert len(runtime.pending) == 2 and runtime.used == 64


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('existing_inflight', [False, True])
def test_async_gradient_watermark_catches_interleaved_pair(monkeypatch, device, existing_inflight):
    """Enqueue merges interleaved modules without waiting or returning live credit."""
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    models = [
        EPShardedMultiTableEmbedding(_config(), (19,), 256, _config().init_method).to(device)
        for _ in range(3 if existing_inflight else 2)
    ]
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    for model in models:
        runtime.attach(model)
        model.tables[0].weight.main_grad = torch.zeros_like(model.tables[0].weight)
    ids = torch.tensor([[1], [1], [3]], device=device)
    tickets = runtime.prepare([(models[i], ids) for i in (1, 0, 1, 0)])
    outputs = [runtime.consume(ticket) for ticket in tickets]
    batches, deliver = [], runtime._deliver_batch
    retire = runtime._retire_gradient_batches

    def record_batch(entries):
        batches.append(len(entries))
        if device == 'cuda':
            assert all(runtime.gradient_events[id(entry)] is not None for entry in entries)
        return deliver(entries)

    def reject_retirement(*args, **kwargs):
        pytest.fail('Enqueue submission must not wait to reclaim live buffers')

    monkeypatch.setattr(runtime, '_deliver_batch', record_batch)
    try:
        if existing_inflight:
            runtime.consume(runtime.prefetch(models[2], ids)).sum().backward()
            runtime.submit_deferred_gradients()
            assert batches == [1] and runtime.used == (runtime.resident or 2048)
        # Three 2048-byte gradients and 4160 bytes of pair scratch fit exactly,
        # even with an older source in flight. One more allocation would not.
        runtime.budget = (
            runtime.resident + 4160 + 2048 - 1
            if device == 'cuda'
            else 10304 + 2048 * existing_inflight
        )
        runtime.peak = runtime.used
        monkeypatch.setattr(runtime, '_retire_gradient_batches', reject_retirement)
        for output in outputs[:3]:
            output.sum().backward()
        assert runtime.used == (
            runtime.resident if device == 'cuda' else 6144 + 2048 * existing_inflight
        )
        if device == 'cpu':
            # CPU keeps pressure-only submission; exercise the same decision and
            # delivery without pretending to validate CUDA stream ordering here.
            assert len(runtime.pending) == 3
            assert runtime._should_submit_gradients(2048)
            runtime.submit_deferred_gradients()
        expected_batches = ([1] if existing_inflight else []) + [2, 1]
        assert batches == expected_batches
        assert not runtime.pending
        assert [len(batch.entries) for batch in runtime.inflight] == expected_batches
        assert runtime.peak <= runtime.budget

        # The next caller may need space: reclaim only the required FIFO prefix.
        retired = []

        def record_retirement(count=1):
            retired.extend(len(batch.entries) for batch in runtime.inflight[:count])
            return retire(count)

        monkeypatch.setattr(runtime, '_retire_gradient_batches', record_retirement)
        outputs[3].sum().backward()
        assert retired == ([1] if existing_inflight else [] if device == 'cuda' else [2])
        assert len(runtime.pending) == 1
        runtime.finish_deferred_gradients()
        assert batches == expected_batches + [1]
        for model, contributions in zip(models, (2, 2, 1)):
            expected = torch.zeros_like(model.tables[0].weight)
            expected[1], expected[3] = 2 * contributions, contributions
            torch.testing.assert_close(model.tables[0].weight.main_grad, expected, rtol=0, atol=0)
        assert runtime.used == runtime.resident and runtime.peak <= runtime.budget
        assert not runtime.pending and not runtime.inflight and not runtime.gradient_events
    finally:
        monkeypatch.setattr(runtime, '_retire_gradient_batches', retire)
        runtime.close()


def test_async_gradient_submission_preserves_allocation_headroom():
    """Coalescing must not consume the space reserved for independent caller work."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 4, _config().init_method)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    ids = torch.tensor([[1], [1], [3]])
    for _ in range(4):
        runtime.consume(runtime.prefetch(model, ids)).sum().backward()
    runtime.budget = 384
    runtime.submit_deferred_gradients(reserve_bytes=32)
    count = len(runtime.inflight)
    ticket = runtime.prefetch(model, ids)
    assert ticket.payload is not None
    assert len(runtime.inflight) == count and runtime.used == 160
    runtime.consume(ticket)
    runtime.finish_deferred_gradients()
    expected = torch.zeros_like(weight)
    expected[1], expected[3] = 8, 4
    torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
    assert runtime.used == 0 and runtime.peak <= runtime.budget


def test_async_gradient_pressure_reclaims_only_required_prefix():
    """A new payload needs one completed batch, not the entire transport tail."""
    models = [
        EPShardedMultiTableEmbedding(_config(), (19,), 4, _config().init_method) for _ in range(2)
    ]
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    ids = torch.tensor([[1], [1], [3]])
    for model in models:
        runtime.attach(model)
        model.tables[0].weight.main_grad = torch.zeros_like(model.tables[0].weight)
        runtime.consume(runtime.prefetch(model, ids)).sum().backward()
    runtime.budget = 64
    runtime.submit_deferred_gradients()
    assert len(runtime.inflight) == 2 and runtime.used == 64
    ticket = runtime.prefetch(models[0], ids)
    assert ticket.payload is not None
    assert len(runtime.inflight) == 1 and runtime.used == 64
    runtime.consume(ticket)
    runtime.finish_deferred_gradients()
    for model in models:
        weight = model.tables[0].weight
        expected = torch.zeros_like(weight)
        expected[1], expected[3] = 2, 1
        torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
    assert not runtime.inflight and runtime.used == 0 and runtime.peak <= runtime.budget


def test_prefetch_pressure_preserves_repeated_backward():
    """Each backward contributes, including repeated use of the same ticket."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 4, _config().init_method)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    ids = torch.tensor([[1], [1], [3]])
    ticket = runtime.prefetch(model, ids)
    output = runtime.consume(ticket)
    runtime.budget = 2 * ticket.gradient_capacity
    output.sum().backward(retain_graph=True)
    output.sum().backward()
    runtime.consume(runtime.prefetch(model, ids))
    runtime.finish_deferred_gradients()
    expected = torch.zeros_like(weight)
    expected[1] = 4
    expected[3] = 2
    torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
    assert runtime.used == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA gradient watermark test')
def test_deferred_gradient_watermark_preserves_pair_before_headroom_closes(monkeypatch):
    """Submit a pair before independent backward consumes its merge workspace."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 256, _config().init_method).cuda()
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    ids = torch.tensor([[1], [1], [3]], device=weight.device)
    deliver, batches = runtime._deliver_batch, []

    def record_batch(entries):
        batches.append(len(entries))
        return deliver(entries)

    monkeypatch.setattr(runtime, '_deliver_batch', record_batch)
    try:
        # Materialize/consume all forwards under the original large budget.
        # Only gradient reservations can trigger the measured submission path.
        tickets = [runtime.prefetch(model, ids) for _ in range(5)]
        outputs = [runtime.consume(ticket) for ticket in tickets]
        gradients = [torch.ones_like(output) for output in outputs]
        assert model.ep_size == 1 and runtime.resident == runtime.used == 4096
        assert all(ticket.gradient_capacity == 2048 for ticket in tickets)
        assert all(ticket.gradient_scratch == 0 for ticket in tickets)
        assert all(ticket.merge_scratch == 2080 for ticket in tickets)
        for output, gradient in zip(outputs[:2], gradients[:2]):
            output.backward(gradient)
        assert not runtime.pending and len(runtime.inflight) == 1 and runtime.used == 4096
        assert batches == [2]  # The full arena submits its feasible pair immediately.

        # The two-slot arena stays charged at 4096 bytes. Its next reuse must
        # submit the pair first, then wait on the released range on the device.
        # Pair scratch fits, but one more source's lookahead does not.
        runtime.budget = 10303
        runtime.peak = runtime.used
        output, gradient = outputs[2], gradients[2]
        output.backward(gradient)
        after_third = {
            'batches': list(batches),
            'used': runtime.used,
            'pending': len(runtime.pending),
            'inflight_entries': [len(batch.entries) for batch in runtime.inflight],
            'inflight_scratch': [batch.scratch for batch in runtime.inflight],
        }
        for output, gradient in zip(outputs[3:], gradients[3:]):
            output.backward(gradient)
        runtime.finish_deferred_gradients()

        expected = torch.zeros_like(weight)
        expected[1], expected[3] = 10, 5  # Five backwards; duplicated row 1.
        torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
        assert not runtime.pending and not runtime.inflight and runtime.used == runtime.resident
        assert runtime.peak <= runtime.budget
        assert batches == [2, 2, 1], f'Lost pair headroom: actual batches={batches}'
        assert after_third == {
            'batches': [2],
            'used': 4096,  # The physical arena remains resident after range reuse.
            'pending': 1,
            'inflight_entries': [],
            'inflight_scratch': [],
        }
    finally:
        runtime.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA stream ordering test')
def test_prefetch_backward_consumes_caller_gradient_before_return():
    """Deferred delivery must not defer reads of a reusable caller gradient."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 256, _config().init_method).cuda()
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    ids = torch.tensor([[1], [1], [3]], device=weight.device)
    try:
        output = runtime.consume(runtime.prefetch(model, ids))
        output.backward(torch.ones_like(output))
        runtime.finish_deferred_gradients()
        weight.main_grad.zero_()
        output = runtime.consume(runtime.prefetch(model, ids))
        gradient = torch.ones_like(output)
        with torch.cuda.stream(runtime.stream):
            torch.cuda._sleep(1_000_000_000)
        output.backward(gradient)
        gradient.zero_()
        runtime.finish_deferred_gradients()
        expected = torch.zeros_like(weight)
        expected[1] = 2
        expected[3] = 1
        torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
    finally:
        runtime.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA stream ordering test')
@pytest.mark.parametrize('early_submit', [False, True])
def test_deferred_gradient_submit_does_not_join_caller(early_submit):
    """Independent caller work finishes while submitted owner writes are delayed."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 256, _config().init_method).cuda()
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    ids = torch.tensor([[1], [1], [3]], device=weight.device)
    caller = torch.cuda.current_stream(weight.device)
    try:
        # Warm this exact delivery/reduction path before checking stream ordering.
        output = runtime.consume(runtime.prefetch(model, ids))
        output.backward(torch.ones_like(output))
        runtime.finish_deferred_gradients()
        torch.cuda.synchronize()

        weight.main_grad.zero_()
        independent = torch.zeros(4096, device=weight.device)
        ticket = runtime.prefetch(model, ids)
        output = runtime.consume(ticket)
        if early_submit:
            next_output = runtime.consume(runtime.prefetch(model, ids))
            runtime.budget = 2 * ticket.gradient_capacity + ticket.gradient_scratch
        output.backward(torch.ones_like(output))
        assert runtime.pending
        delayed, caller_done = torch.cuda.Event(), torch.cuda.Event()
        with torch.cuda.stream(runtime.stream):
            torch.cuda._sleep(2_000_000_000)
            delayed.record()

        if early_submit:
            # Its reservation fits, but another equal reservation would not:
            # submit the first gradient before reducing the second one.
            next_output.backward(torch.ones_like(next_output))
            assert len(runtime.pending) == 1
        else:
            runtime.submit_deferred_gradients()
            assert not runtime.pending
        assert len(runtime.inflight) == 1
        assert runtime.used >= ticket.gradient_capacity
        independent.add_(1)
        caller_done.record(caller)
        caller_done.synchronize()
        assert not delayed.query(), 'submission joined the runtime stream'

        runtime.finish_deferred_gradients()
        expected = torch.zeros_like(weight)
        expected[1], expected[3] = (4, 2) if early_submit else (2, 1)
        torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
        torch.testing.assert_close(independent, torch.ones_like(independent), rtol=0, atol=0)
        assert not runtime.pending and not runtime.inflight and runtime.used == runtime.resident
    finally:
        runtime.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA stream ordering test')
def test_deferred_gradient_prefix_retirement_releases_source_storage():
    """Retired input storage must not remain tied to the later transport tail."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 256, _config().init_method).cuda()
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    ids = torch.tensor([[1], [1], [3]], device=weight.device)
    try:
        output = runtime.consume(runtime.prefetch(model, ids))
        output.backward(torch.ones_like(output))
        runtime.finish_deferred_gradients()
        torch.cuda.synchronize()
        weight.main_grad.zero_()

        first_output = runtime.consume(runtime.prefetch(model, ids))
        first_output.backward(torch.ones_like(first_output), retain_graph=True)
        address = runtime.pending[0][1].data_ptr()
        runtime.submit_deferred_gradients()
        output = runtime.consume(runtime.prefetch(model, ids))
        output.backward(torch.ones_like(output))
        delayed = torch.cuda.Event()
        with torch.cuda.stream(runtime.stream):
            torch.cuda._sleep(2_000_000_000)
            delayed.record()
        runtime.submit_deferred_gradients()

        runtime._retire_gradient_batches()
        assert len(runtime.inflight) == 1 and not delayed.query()
        # The retired prefix is reusable without releasing the physical arena.
        # It is independent of the later runtime tail and keeps its exact address.
        first_output.backward(torch.ones_like(first_output))
        assert runtime.pending[-1][1].data_ptr() == address
        assert runtime.used == runtime.resident == runtime.gradient_pool.buffer.numel()
        assert not delayed.query()
        runtime.finish_deferred_gradients()
        expected = torch.zeros_like(weight)
        expected[1], expected[3] = 6, 3
        torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
        assert not runtime.inflight and runtime.used == runtime.resident
    finally:
        runtime.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA stream ordering test')
@pytest.mark.parametrize('use_main_grad', [False, True])
def test_deferred_gradient_flush_waits_for_target_and_producers(monkeypatch, use_main_grad):
    """Multiple delivery batches wait for late target writes and independent producers."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 256, _config().init_method).cuda()
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    weight = model.tables[0].weight
    caller = torch.cuda.current_stream()
    ids = torch.tensor([[1], [1], [3]], device=weight.device)
    producers = [torch.cuda.Stream() for _ in range(4)]
    try:
        # Compile the reduction before using delayed writes to expose ordering bugs.
        output = runtime.consume(runtime.prefetch(model, ids))
        output.backward(torch.ones_like(output))
        runtime.finish_deferred_gradients()
        torch.cuda.synchronize()
        weight.grad = None
        if use_main_grad:
            weight.main_grad = torch.full_like(weight, float('nan'))

        # Keep one spare range so the pending-source watermark deliberately
        # cannot submit before the late caller-side target initialization.
        tickets = runtime.prepare([(model, ids + offset) for offset in range(5)])[:4]
        outputs, gradients = [], []
        for ticket, producer in zip(tickets, producers):
            producer.wait_stream(caller)
            with torch.cuda.stream(producer):
                outputs.append(runtime.consume(ticket))
                gradients.append(torch.ones_like(outputs[-1]))
        for output, gradient, producer in zip(outputs, gradients, producers):
            with torch.cuda.stream(producer):
                torch.cuda._sleep(1_000_000_000)
                output.backward(gradient)
        assert any(not ticket.gradient_ready.query() for ticket in tickets)
        if use_main_grad:
            # This target write happens after enqueue and is not covered by any
            # gradient_ready event. The flush must still wait for its caller.
            torch.cuda._sleep(2_000_000_000)
            weight.main_grad.zero_()

        # Keep reservations above from submitting early, before the target is
        # initialized. Now leave room for merging, but require multiple batches.
        runtime.budget = 2 * sum(ticket.gradient_capacity for ticket in tickets)
        deliver, batches = runtime._deliver_batch, []

        def record_batch(entries):
            batches.append(len(entries))
            return deliver(entries)

        monkeypatch.setattr(runtime, '_deliver_batch', record_batch)
        runtime.submit_deferred_gradients()
        runtime.finish_deferred_gradients()
        assert len(batches) > 1 and sum(batches) == len(tickets)
        expected = torch.zeros_like(weight)
        expected[1:7] = torch.tensor([2.0, 2.0, 3.0, 3.0, 1.0, 1.0], device=weight.device)[:, None]
        target = weight.main_grad if use_main_grad else weight.grad
        torch.testing.assert_close(target, expected, rtol=0, atol=0)
        assert runtime.used == runtime.resident and not runtime.pending and not runtime.inflight
    finally:
        runtime.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA stream ordering test')
@pytest.mark.parametrize('target_change', ['none', 'rebind', 'invalidate'])
def test_published_gradient_initialization_preserves_independent_submit(target_change):
    """Published buffers skip caller work; replaced/invalidated targets retain late init."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 256, _config().init_method).cuda()
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    caller, producer = torch.cuda.current_stream(), torch.cuda.Stream()
    ids = torch.tensor([[1], [3]], device='cuda')
    try:
        ticket = runtime.prepare([(model, ids)])[0]
        # Compile the owner reduction before distinguishing dependencies from JIT time.
        warmup = runtime._acquire_gradient(ticket, torch.float32, weight.device)
        runtime.enqueue(ticket, warmup)
        runtime.finish_deferred_gradients()
        torch.cuda.synchronize()
        runtime.mark_gradients_initialized([weight])
        published_target = weight.main_grad
        # Model staging can reset routes after DDP publishes initialization.
        runtime.reset()
        ticket = runtime.prepare([(model, ids)])[0]
        for index in range(2):
            if target_change == 'invalidate' and index == 1:
                weight.main_grad.zero_()
                runtime.mark_gradients_initialized([weight])
            producer.wait_stream(caller)
            with torch.cuda.stream(producer):
                gradient = runtime._acquire_gradient(ticket, torch.float32, weight.device)
                gradient.fill_(index + 1)
                runtime.enqueue(ticket, gradient)
            if target_change == 'rebind':
                weight.main_grad = torch.full_like(weight, float('nan'))
            elif target_change == 'invalidate' and index == 0:
                runtime.invalidate_gradients([weight])
            fallback = target_change == 'rebind' or (target_change == 'invalidate' and index == 0)
            caller_done, delivered = torch.cuda.Event(), torch.cuda.Event()
            torch.cuda._sleep(2_000_000_000)
            if fallback:
                weight.main_grad.zero_()
            caller_done.record(caller)
            runtime.submit_deferred_gradients()
            delivered.record(runtime.stream)
            delivered.synchronize()
            assert caller_done.query() == fallback
            runtime.finish_deferred_gradients()
            expected = torch.zeros_like(weight)
            value = (1, 2)[index] if target_change != 'none' else (1, 3)[index]
            expected[1], expected[3] = value, value
            torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
        if target_change == 'rebind':
            torch.testing.assert_close(published_target, torch.zeros_like(weight), rtol=0, atol=0)
    finally:
        runtime.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA stream ordering test')
def test_mixed_gradient_targets_join_each_initialization_stream():
    """Caller fallback for a rebound table must not discard another table's publication."""
    model = EPShardedMultiTableEmbedding(_config(), (19, 23), 256, _config().init_method).cuda()
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    first, second = [table.weight for table in model.tables]
    for weight in (first, second):
        weight.main_grad = torch.zeros_like(weight)
    caller = torch.cuda.current_stream()
    initializer, producer = torch.cuda.Stream(), torch.cuda.Stream()
    ids = torch.tensor([[1, 2], [3, 4]], device='cuda')
    try:
        ticket = runtime.prepare([(model, ids)])[0]
        gradient = runtime._acquire_gradient(ticket, torch.float32, first.device)
        runtime.enqueue(ticket, gradient)
        runtime.finish_deferred_gradients()
        torch.cuda.synchronize()
        runtime.mark_gradients_initialized([first, second])
        first.main_grad.fill_(float('nan'))
        second.main_grad = torch.full_like(second, float('nan'))
        initialized = torch.cuda.Event()
        initializer.wait_stream(caller)
        with torch.cuda.stream(initializer):
            torch.cuda._sleep(2_000_000_000)
            first.main_grad.zero_()
            runtime.mark_gradients_initialized([first])
            initialized.record()
        producer.wait_stream(caller)
        with torch.cuda.stream(producer):
            gradient = runtime._acquire_gradient(ticket, torch.float32, first.device)
            gradient.fill_(7)
            runtime.enqueue(ticket, gradient)
        torch.cuda._sleep(1_000_000_000)
        second.main_grad.zero_()
        runtime.submit_deferred_gradients()
        delivered = torch.cuda.Event()
        delivered.record(runtime.stream)
        delivered.synchronize()
        assert initialized.query()
        runtime.finish_deferred_gradients()
        for weight, rows in ((first, [1, 3]), (second, [2, 4])):
            expected = torch.zeros_like(weight)
            expected[rows] = 7
            torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
    finally:
        runtime.close()


def test_prefetch_budget_tracks_live_payloads_and_queued_gradients(monkeypatch):
    """Four small payloads/gradients fit without reserving four transfer peaks."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 4, _config().init_method)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    runtime.budget = 256
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    ids = torch.tensor([[1], [1], [3]])
    tickets = [runtime.prefetch(model, ids + offset) for offset in range(4)]
    # Each payload contains two distinct rows of four FP32 elements: 32 bytes.
    assert all(ticket.payload is not None for ticket in tickets)
    assert runtime.used == 128
    outputs = [runtime.consume(ticket) for ticket in tickets]
    assert runtime.used == 0
    for output in outputs:
        output.sum().backward()
    assert len(runtime.pending) == 4
    assert runtime.used == 128
    deliver, batches = runtime._deliver_batch, []

    def bounded_delivery(entries):
        # On one shard, merging allocates exactly the concatenated gradients
        # and request IDs. Derive this bound from real tensors, not ticket fees.
        scratch = (
            sum(
                grad.numel() * grad.element_size() + ticket.requests.numel() * 8
                for ticket, grad in entries
            )
            if len(entries) > 1
            else 0
        )
        assert runtime.used + scratch <= runtime.budget
        batches.append(len(entries))
        return deliver(entries)

    monkeypatch.setattr(runtime, '_deliver_batch', bounded_delivery)
    runtime.finish_deferred_gradients()
    assert batches == [2, 2]
    expected = torch.zeros_like(weight)
    expected[1:7] = torch.tensor([2.0, 2.0, 3.0, 3.0, 1.0, 1.0])[:, None]
    torch.testing.assert_close(weight.main_grad, expected)
    assert runtime.used == 0 and runtime.peak <= runtime.budget


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='Symmetric transport needs Blackwell')
@pytest.mark.parametrize(
    'fallback,merge_headroom',
    [(None, False), (None, True), ('strided', False), ('float64', False), ('no_triton', False)],
)
def test_cached_gradient_budget_preserves_pending_tickets(monkeypatch, fallback, merge_headroom):
    """Cached gradients share receive scratch; segmented merging needs no send copy."""
    Utils.initialize_distributed()
    if dist.get_world_size() != 4:
        pytest.skip('Requires four row shards')
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    model = EPShardedMultiTableEmbedding(
        _config(),
        (4096, 4096),
        256,
        _config().init_method,
        ep_group=dist.group.WORLD,
        communication_backend='symmetric',
    ).cuda()
    runtime = embedding_impl.EngramRuntime(8, defer_grad_transfer=True)
    runtime.attach(model)
    for table in model.tables:
        weight = table.weight
        if fallback == 'strided':
            weight.main_grad = torch.zeros((weight.shape[0], weight.shape[1] * 2), device='cuda')[
                :, ::2
            ]
        else:
            weight.main_grad = torch.zeros_like(
                weight, dtype=torch.float64 if fallback == 'float64' else torch.float32
            )
    if fallback == 'no_triton':
        monkeypatch.setattr(embedding_impl, 'HAVE_TRITON', False)
    ids = (torch.arange(512, device='cuda') * 8)[:, None].expand(-1, 2)
    try:
        tickets = runtime.prepare([(model, ids), (model, ids)])
        assert all(ticket.owner_requests is not None for ticket in tickets)
        outputs = [runtime.consume(ticket) for ticket in tickets]
        # Per rank: 1,024 unique rows x 256 FP32 values = 1 MiB per gradient.
        # Leave room for two queued gradients and one received gradient, plus
        # 64 KiB for transport metadata/allocator rounding. Two received
        # gradients plus their sorting scratch cannot fit here.
        tight_budget = runtime.used + max(ticket.gradient_scratch for ticket in tickets)
        # Queue both cached gradients before constraining merge scratch. The
        # automatic early-submission policy is covered by its ordering test.
        runtime.budget = tight_budget + (
            max(ticket.gradient_capacity for ticket in tickets) if fallback is None else 0
        )
        runtime.peak = runtime.used
        monkeypatch.setattr(runtime, '_should_submit_gradients', lambda size: False)
        deliver, batches = runtime._deliver_batch, []

        def measured_delivery(entries):
            batches.append(len(entries))
            return deliver(entries)

        monkeypatch.setattr(runtime, '_deliver_batch', measured_delivery)
        for output in outputs:
            output.sum().backward(retain_graph=True)
        assert len(runtime.pending) == (2 if fallback is None else 1)
        runtime.budget = tight_budget
        if merge_headroom:
            # 3.5 MiB fits the merged receive and metadata, while outgoing plus
            # incoming gradient concatenations (2 MiB each) would not fit.
            runtime.budget = runtime.used + 7 * 1024**2 // 2
        runtime.finish_deferred_gradients()
        assert batches == ([2] if merge_headroom else [1, 1])
        assert not runtime.routes and runtime.used == runtime.resident
        for table in model.tables:
            expected = torch.zeros_like(table.weight.main_grad)
            expected[::8] = 8  # Four ranks, two backward calls.
            torch.testing.assert_close(table.weight.main_grad, expected, rtol=0, atol=0)
        # A retained graph must use the larger packet path once routes are freed.
        outputs[0].sum().backward()
        runtime.finish_deferred_gradients()
        for table in model.tables:
            expected = torch.zeros_like(table.weight.main_grad)
            expected[::8] = 12
            torch.testing.assert_close(table.weight.main_grad, expected, rtol=0, atol=0)
        assert runtime.used == runtime.resident and runtime.peak <= runtime.budget
        if fallback is None:
            # FIFO retirement releases this retained graph's cached owner route.
            # Reusing its source range must reserve the larger fallback scratch
            # and reclaim the other optional cache when that headroom is needed.
            runtime.reset()
            runtime.budget = 8 * 1024**2
            for table in model.tables:
                table.weight.main_grad.zero_()
            tickets = runtime.prepare([(model, ids), (model, ids)])
            outputs = [runtime.consume(ticket) for ticket in tickets]
            outputs[0].sum().backward(retain_graph=True)
            runtime.submit_deferred_gradients()
            runtime._retire_gradient_batches()
            assert tickets[0].owner_requests is None
            assert tickets[1].owner_requests is not None
            runtime.budget = runtime.resident + tickets[0].gradient_scratch
            runtime.peak = runtime.used
            outputs[0].sum().backward()
            assert all(ticket.owner_requests is None for ticket in tickets)
            runtime.finish_deferred_gradients()
            for table in model.tables:
                expected = torch.zeros_like(table.weight.main_grad)
                expected[::8] = 8
                torch.testing.assert_close(table.weight.main_grad, expected, rtol=0, atol=0)
            assert runtime.used == runtime.resident and runtime.peak <= runtime.budget
    finally:
        runtime.close()


@pytest.mark.skipif(not _IS_BLACKWELL, reason='Symmetric transport needs Blackwell')
@pytest.mark.parametrize('empty_sender', [False, True])
def test_cached_gradient_enqueue_merges_interleaved_modules(monkeypatch, empty_sender):
    """All shards submit the new cached pair, including a rank with no local rows."""
    Utils.initialize_distributed()
    if dist.get_world_size() != 4:
        pytest.skip('Requires four row shards')
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    models = [
        EPShardedMultiTableEmbedding(
            _config(),
            (4096, 4096),
            256,
            _config().init_method,
            ep_group=dist.group.WORLD,
            communication_backend='symmetric',
        ).cuda()
        for _ in range(2)
    ]
    runtime = embedding_impl.EngramRuntime(16, defer_grad_transfer=True)
    for model in models:
        runtime.attach(model)
        for table in model.tables:
            table.weight.main_grad = torch.zeros_like(table.weight)
    ids = (torch.arange(512, device='cuda') * 8)[:, None].expand(-1, 2)
    if empty_sender and dist.get_rank() == 0:
        ids = ids[:0]
    batches, deliver = [], runtime._deliver_batch
    retire = runtime._retire_gradient_batches

    def record_batch(entries):
        batches.append(len(entries))
        assert all(ticket.owner_requests is not None for ticket, _ in entries)
        return deliver(entries)

    def reject_retirement(*args, **kwargs):
        pytest.fail('Enqueue submission must not reclaim an unfinished batch')

    monkeypatch.setattr(runtime, '_deliver_batch', record_batch)
    try:
        tickets = runtime.prepare([(models[i], ids) for i in (1, 0, 1, 0)])
        assert all(ticket.owner_requests is not None for ticket in tickets)
        assert all(ticket.gradient_capacity == 1024**2 for ticket in tickets)
        outputs = [runtime.consume(ticket) for ticket in tickets]
        initial_used = runtime.used
        # Active senders each send 1024 FP32 rows; each owner receives 256 per
        # sender. Cached merging needs receive rows, sorting, and 64 KiB metadata.
        owner_rows = 256 * (3 if empty_sender else 4)
        single_scratch = owner_rows * 1024 + 64 * 1024
        pair_scratch = 2 * owner_rows * (1024 + 128) + 64 * 1024
        runtime.budget = initial_used + pair_scratch + 1024**2 - 1
        runtime.peak = initial_used
        monkeypatch.setattr(runtime, '_retire_gradient_batches', reject_retirement)
        for output in outputs[:3]:
            output.sum().backward()
        assert batches == [2, 1]
        assert runtime.used == initial_used
        assert not runtime.pending
        assert [len(batch.entries) for batch in runtime.inflight] == [2, 1]
        monkeypatch.setattr(runtime, '_retire_gradient_batches', retire)
        outputs[3].sum().backward()
        runtime.finish_deferred_gradients()
        assert batches == [2, 1, 1]
        for model in models:
            for table in model.tables:
                expected = torch.zeros_like(table.weight.main_grad)
                expected[::8] = 6 if empty_sender else 8
                torch.testing.assert_close(table.weight.main_grad, expected, rtol=0, atol=0)
        assert runtime.used == runtime.resident and runtime.peak <= runtime.budget
        assert not runtime.pending and not runtime.inflight and not runtime.routes
    finally:
        monkeypatch.setattr(runtime, '_retire_gradient_batches', retire)
        runtime.close()


@pytest.mark.skipif(not _IS_BLACKWELL, reason='Symmetric transport needs Blackwell')
def test_cached_gradient_batch_avoids_dense_send_allocation():
    """Merged delivery preserves duplicate reduction without a full outgoing copy."""
    Utils.initialize_distributed()
    if dist.get_world_size() != 4:
        pytest.skip('Requires four row shards')
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    model = EPShardedMultiTableEmbedding(
        _config(),
        (4096, 4096),
        256,
        _config().init_method,
        ep_group=dist.group.WORLD,
        communication_backend='symmetric',
    ).cuda()
    runtime = embedding_impl.EngramRuntime(16, defer_grad_transfer=True)
    runtime.attach(model)
    for table in model.tables:
        table.weight.main_grad = torch.zeros_like(table.weight, dtype=torch.float32)
    ids = (torch.arange(512, device='cuda') * 8)[:, None].expand(-1, 2)
    try:
        tickets = runtime.prepare([(model, ids), (model, ids + 1), (model, ids)])
        # The reference reads owner routes and uses the same transport on the
        # caller stream. Join their asynchronous preparation first.
        torch.cuda.current_stream().wait_stream(runtime.stream)
        generator = torch.Generator(device='cuda').manual_seed(91 + dist.get_rank())
        gradients = [
            torch.randn((ticket.requests.shape[0], 256), device='cuda', generator=generator)
            for ticket in tickets
        ]
        size = model.ep_size
        send = [sum(ticket.send_splits[p] for ticket in tickets) for p in range(size)]
        recv = [sum(ticket.recv_splits[p] for ticket in tickets) for p in range(size)]
        send_parts = [
            gradient.split(ticket.send_splits) for ticket, gradient in zip(tickets, gradients)
        ]
        recv_parts = [ticket.owner_requests.split(ticket.recv_splits) for ticket in tickets]
        packed = torch.cat([part[p] for p in range(size) for part in send_parts])
        requests = torch.cat([part[p] for p in range(size) for part in recv_parts])
        counts = sum(ticket.plans[0].peer_counts for ticket in tickets)
        plan = embedding_impl._EngramRowExchangePlan(int(counts.sum(1).max()), counts)
        received = model.communication.exchange(packed, recv, send, plan)
        table_counts = [
            sum(ticket.table_counts[i] for ticket in tickets) for i in range(len(model.tables))
        ]
        runtime._apply_gradients(model, requests, received, table_counts, accumulate=True)
        reference = [table.weight.main_grad.clone() for table in model.tables]
        for table in model.tables:
            table.weight.main_grad.zero_()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
        runtime._deliver_batch(list(zip(tickets, gradients)))
        torch.cuda.synchronize()
        temporary = torch.cuda.max_memory_allocated() - allocated
        # Receive FP32 rows, ID/order/sort temporaries and small split metadata.
        # A second complete gradient allocation cannot fit this allowance.
        assert temporary <= sum(recv) * (256 * 4 + 128) + 64 * 1024
        for table, expected in zip(model.tables, reference):
            torch.testing.assert_close(table.weight.main_grad, expected, rtol=0, atol=0)
    finally:
        runtime.close()


def test_delivered_routes_release_budget_after_last_queued_backward(monkeypatch):
    """A delivered ticket frees its cache without invalidating another queued use."""
    model = EPShardedMultiTableEmbedding(_config(), (19,), 4, _config().init_method)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)

    def loopback(source, recv, send, plan):
        assert recv == send == [source.shape[0]]
        return source

    monkeypatch.setattr(model.communication, 'exchange', loopback)
    weight = model.tables[0].weight
    weight.main_grad = torch.zeros_like(weight)
    ids = torch.tensor([[1], [1], [3]])
    tickets = [runtime.prefetch(model, ids + offset) for offset in range(3)]
    # Install the owner-side cache on a single shard to isolate its lifetime
    # from transport. Each cache holds two (table, row) IDs and a permutation.
    for ticket in tickets:
        ticket.owner_requests = ticket.requests.clone()
        ticket.gradient_order = torch.tensor([0, 1])
        ticket.route_capacity = 48
        runtime.routes.append(ticket)
        runtime.used += 48
    outputs = [runtime.consume(ticket) for ticket in tickets]
    runtime.budget = 400
    for index in (0, 1, 0, 2):
        outputs[index].sum().backward(retain_graph=True)
    assert len(runtime.pending) == 4
    deliver, batches = runtime._deliver_batch, []

    def check_lifetime(entries):
        if batches:
            assert tickets[0].owner_requests is not None
            assert tickets[1].owner_requests is not None
            assert tickets[2].owner_requests is not None
            # Submission is not completion: the first batch still owns its
            # two gradients and cache until deterministic FIFO retirement.
            assert runtime.used == 272
        batches.append(len(entries))
        return deliver(entries)

    with monkeypatch.context() as scoped:
        scoped.setattr(runtime, '_deliver_batch', check_lifetime)
        runtime.finish_deferred_gradients()
    assert batches == [2, 2]
    assert not runtime.routes and runtime.used == 0
    assert all(ticket.gradient_order is None and ticket.route_capacity == 0 for ticket in tickets)
    expected = torch.zeros_like(weight)
    expected[1:6] = torch.tensor([4.0, 2.0, 4.0, 1.0, 1.0])[:, None]
    torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)

    # The retained graph remains usable after its optional cache is released.
    outputs[0].sum().backward()
    runtime.finish_deferred_gradients()
    expected[1] += 2
    expected[3] += 1
    torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
    assert runtime.used == 0 and runtime.peak <= runtime.budget


@pytest.mark.parametrize('width', [3, 4, 256])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('row_count', [4, 1, 0])
def test_symmetric_gradient_delivery_uses_packet_view(monkeypatch, width, dtype, row_count):
    """Receive payloads need no dense copy, including odd-width FP32 packets."""
    config = _config()
    config.params_dtype = dtype
    model = EPShardedMultiTableEmbedding(config, (7,), width, config.init_method)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    rows = torch.tensor([3, 1, 3, 0][:row_count], dtype=torch.int64)
    requests = torch.stack((torch.zeros_like(rows), rows), dim=1)
    gradient = torch.arange(rows.numel() * width, dtype=dtype).reshape(-1, width) / 8
    received = torch.cat((requests.view(torch.uint8), gradient.view(torch.uint8)), dim=1)

    def exchange(packet, recv, send, plan):
        torch.testing.assert_close(packet, received, rtol=0, atol=0)
        return received

    model.ep_size = 2
    model.communication = SimpleNamespace(backend='symmetric', exchange=exchange)
    ticket = SimpleNamespace(
        module=model,
        requests=requests,
        owner_requests=None,
        gradient_order=None,
        send_splits=[rows.numel(), 0],
        recv_splits=[rows.numel(), 0],
        plans=(None, None),
        table_counts=[rows.numel()],
    )
    accumulate = embedding_impl._accumulate_embedding_rows

    def check_view(target, local_rows, local_grad, *, order=None):
        if row_count:
            assert (
                local_grad.untyped_storage().data_ptr() == received.untyped_storage().data_ptr()
            ), 'gradient payload was copied'
        accumulate(target, local_rows, local_grad, order=order)

    monkeypatch.setattr(embedding_impl, '_accumulate_embedding_rows', check_view)
    runtime._deliver(ticket, gradient, accumulate=True)
    expected = torch.zeros_like(model.tables[0].weight)
    expected.index_add_(0, rows, gradient)
    torch.testing.assert_close(model.tables[0].weight.grad, expected, rtol=0, atol=0)


@pytest.mark.parametrize('width', [3, 256])
def test_symmetric_gradient_batch_packs_without_intermediate_buffers(monkeypatch, width):
    """Merging peer-major rows allocates only the final outgoing packet."""
    config = _config()
    model = EPShardedMultiTableEmbedding(config, (7,), width, config.init_method)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    tickets = [
        runtime.prefetch(model, torch.tensor(ids)[:, None]) for ids in ([0, 1, 3], [1, 2, 4])
    ]
    gradients = [torch.arange(3 * width).reshape(3, width).float() + i for i in (0, 1)]
    for ticket, splits in zip(tickets, ([1, 2], [2, 1])):
        ticket.send_splits = ticket.recv_splits = splits
        counts = torch.tensor([splits, splits[::-1]])
        ticket.plans = (embedding_impl._EngramRowExchangePlan(3, counts), None)
    requests = torch.cat([t.requests for t in tickets])
    gradient = torch.cat(gradients)
    permutation = torch.tensor([0, 3, 4, 1, 2, 5])
    expected_packet = torch.cat(
        (requests[permutation].view(torch.uint8), gradient[permutation].view(torch.uint8)), dim=1
    )
    allocated, cat = {}, torch.cat

    def track_cat(*args, **kwargs):
        result = cat(*args, **kwargs)
        storage = result.untyped_storage()
        allocated[storage.data_ptr()] = storage.nbytes()
        return result

    def exchange(packet, recv, send, plan):
        assert (
            sum(allocated.values()) <= packet.numel()
        ), 'gradient packing used intermediate buffers'
        assert send == recv == [3, 3]
        torch.testing.assert_close(packet, expected_packet, rtol=0, atol=0)
        return packet.clone()

    model.ep_size = 2
    model.communication = SimpleNamespace(backend='symmetric', exchange=exchange)
    monkeypatch.setattr(torch, 'cat', track_cat)
    runtime._deliver_batch(list(zip(tickets, gradients)))
    expected = torch.zeros_like(model.tables[0].weight)
    expected.index_add_(0, requests[:, 1], gradient)
    torch.testing.assert_close(model.tables[0].weight.grad, expected, rtol=0, atol=0)


def test_prefetch_eviction_and_main_grad_accumulation():
    model = EPShardedMultiTableEmbedding(_config(), (19,), 4, _config().init_method)
    runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
    runtime.attach(model)
    param = model.tables[0].weight
    param.main_grad = torch.zeros_like(param)
    ids = torch.tensor([[1], [1], [3]])
    first = runtime.prefetch(model, ids)
    runtime.budget = 32  # Two distinct rows, four FP32 elements per row.
    second = runtime.prefetch(model, ids + 1)
    assert first.payload is not None and second.payload is None
    runtime.consume(first).sum().backward()
    assert second.payload is None
    runtime.consume(second).sum().backward()
    runtime.finish_deferred_gradients()
    expected = torch.zeros_like(param)
    expected[1:5] = torch.tensor([2.0, 2.0, 1.0, 1.0])[:, None]
    torch.testing.assert_close(param.main_grad, expected)
    assert param.grad is None and runtime.used == 0
    assert runtime.peak <= runtime.budget
    stale = runtime.prefetch(model, ids)
    runtime.reset()
    with pytest.raises(RuntimeError, match='earlier training step'):
        runtime.consume(stale)


def _workspace_embedding(*, group=None, backend='symmetric'):
    model = EPShardedMultiTableEmbedding(_config(), (13,), 4, _config().init_method)
    # Attach reads transport metadata only; avoid loading GPU-only symmetric dependencies.
    model.communication.backend = backend
    model.communication.group = group
    return model


@pytest.mark.parametrize(
    'budget_mb,workspace_mb', [(1024, 256), (2048, 256), (1024, 128), (1024, 512)]
)
def test_engram_workspace_is_independent_of_runtime_budget(budget_mb, workspace_mb):
    """Changing the runtime allowance must not silently resize its transport workspace."""
    options = EngramConfig(
        [0],
        [11],
        2,
        11,
        1,
        4,
        0,
        20,
        buffer_budget_mb=budget_mb,
        communication_workspace_mb=workspace_mb,
    )
    runtime = embedding_impl.EngramRuntime(
        options.buffer_budget_mb, communication_workspace_mb=options.communication_workspace_mb
    )
    model = _workspace_embedding()
    runtime.attach(model)
    assert runtime.budget == budget_mb * 1024**2
    assert model.communication.workspace_bytes == workspace_mb * 1024**2
    assert runtime.used == runtime.resident == workspace_mb * 1024**2
    runtime.reset()
    assert runtime.used == runtime.resident == workspace_mb * 1024**2


def test_engram_workspace_defaults_preserve_config_and_small_direct_call():
    """The model default stays 1024/256 MiB; a direct 1 MiB runtime stays usable."""
    options = EngramConfig([0], [11], 2, 11, 1, 4, 0, 20)
    runtime = embedding_impl.EngramRuntime(
        options.buffer_budget_mb, communication_workspace_mb=options.communication_workspace_mb
    )
    model = _workspace_embedding()
    runtime.attach(model)
    assert runtime.budget == 1024**3
    assert model.communication.workspace_bytes == runtime.used == 256 * 1024**2

    small_runtime = embedding_impl.EngramRuntime(1)
    small_model = _workspace_embedding()
    small_runtime.attach(small_model)
    assert small_runtime.budget == 1024**2
    assert small_model.communication.workspace_bytes == small_runtime.used == 256 * 1024


@pytest.mark.parametrize('workspace_mb', [0, -1, True, False, 1.5, '256'])
def test_engram_workspace_runtime_rejects_invalid_values(workspace_mb):
    with pytest.raises(ValueError, match='communication_workspace_mb'):
        embedding_impl.EngramRuntime(1024, communication_workspace_mb=workspace_mb)


def test_engram_workspace_is_not_charged_for_nccl():
    """A symmetric-only setting must not consume the NCCL runtime's row budget."""
    runtime = embedding_impl.EngramRuntime(1, communication_workspace_mb=256)
    model = _workspace_embedding(backend='nccl')
    runtime.attach(model)
    assert runtime.used == runtime.resident == 0


def test_engram_workspace_shared_transport_is_charged_once():
    """Local tables and virtual chunks sharing a transport share its budget charge."""
    runtime = embedding_impl.EngramRuntime(1024, communication_workspace_mb=256)
    group = object()
    first, second = (_workspace_embedding(group=group) for _ in range(2))
    runtime.attach(first)
    runtime.attach(second)
    runtime.attach(first)
    assert first.communication is second.communication
    assert first.runtime is second.runtime is runtime
    assert len(runtime.communications) == 1
    assert runtime.used == runtime.resident == 256 * 1024**2


@pytest.mark.parametrize(
    'workspace_mb,accepted_groups', [(256, 3), (400, 2), (512, 1), (1024, 0), (2048, 0)]
)
def test_engram_workspace_independent_groups_obey_total_budget(workspace_mb, accepted_groups):
    """Reject the next distinct workspace before corrupting existing resident accounting."""
    runtime = embedding_impl.EngramRuntime(1024, communication_workspace_mb=workspace_mb)
    accepted = []
    for _ in range(accepted_groups):
        model = _workspace_embedding(group=object())
        runtime.attach(model)
        accepted.append(model)
    expected_resident = accepted_groups * workspace_mb * 1024**2
    assert runtime.used == runtime.resident == expected_resident
    assert len({id(model.communication) for model in accepted}) == accepted_groups

    rejected = _workspace_embedding(group=object())
    with pytest.raises(ValueError, match='transport workspaces'):
        runtime.attach(rejected)
    assert runtime.used == runtime.resident == expected_resident
    assert len(runtime.communications) == accepted_groups
    assert getattr(rejected, 'runtime', None) is None
    runtime.reset()
    assert runtime.used == runtime.resident == expected_resident


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='Symmetric transport needs Blackwell')
@pytest.mark.parametrize('budget_mb', [1024, 1536, 2048])
@pytest.mark.parametrize('workspace_mb', [128, 256, 512])
def test_symmetric_workspace_geometry_preserves_lookup_and_gradients(budget_mb, workspace_mb):
    """Independent workspace sizes run real duplicate-row lookups and deferred writes."""
    Utils.initialize_distributed()
    if dist.get_world_size() != 4:
        pytest.skip('Requires four row shards')
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    model = EPShardedMultiTableEmbedding(
        _config(),
        (17, 7),
        256,
        _config().init_method,
        ep_group=dist.group.WORLD,
        communication_backend='symmetric',
    ).cuda()
    runtime = embedding_impl.EngramRuntime(
        budget_mb, communication_workspace_mb=workspace_mb, defer_grad_transfer=True
    )
    runtime.attach(model)
    with torch.no_grad():
        for index, table in enumerate(model.tables):
            rows = torch.arange(table.row_start, table.row_end, device='cuda')
            table.weight.copy_((rows + 100 * index + 1)[:, None].expand_as(table.weight))
            table.weight.main_grad = torch.zeros_like(table.weight)
    ids = torch.tensor([[0, 0], [16, 6], [0, 0], [7, 3]], device='cuda')
    try:
        tickets = runtime.prepare([(model, ids), (model, ids.flip(0))])
        for ticket, addresses in zip(tickets, (ids, ids.flip(0))):
            runtime.prefetch_ticket(ticket)
            output = runtime.consume(ticket)
            expected = addresses + torch.tensor([1, 101], device='cuda')
            torch.testing.assert_close(
                output, expected[..., None].expand_as(output).float(), rtol=0, atol=0
            )
            output.sum().backward()
        runtime.finish_deferred_gradients()
        for index, table in enumerate(model.tables):
            counts = torch.bincount(ids[:, index], minlength=table.global_num_embeddings)
            expected = (counts[table.row_start : table.row_end] * 8)[:, None]
            torch.testing.assert_close(
                table.weight.main_grad, expected.expand_as(table.weight).float(), rtol=0, atol=0
            )
        workspace_bytes = workspace_mb * 1024**2
        buffer = model.communication.device_transport.buffer
        assert model.communication.workspace_bytes == workspace_bytes
        assert buffer.numel() * buffer.element_size() == workspace_bytes
        assert runtime.resident - runtime.metadata_resident == workspace_bytes
        assert runtime.used == runtime.resident
        assert runtime.peak <= runtime.budget == budget_mb * 1024**2
    finally:
        runtime.close()


@pytest.mark.parametrize(
    'field,value,backend',
    [
        ('parallel_size', 0, 'nccl'),
        ('parallel_size', True, 'nccl'),
        ('prefetch', 1, 'nccl'),
        ('defer_grad_transfer', 'true', 'nccl'),
        ('buffer_budget_mb', 0, 'nccl'),
        ('communication_workspace_mb', 0, 'nccl'),
        ('communication_workspace_mb', -1, 'nccl'),
        ('communication_workspace_mb', True, 'nccl'),
        ('communication_workspace_mb', False, 'nccl'),
        ('communication_workspace_mb', 1.5, 'nccl'),
        ('communication_workspace_mb', '256', 'nccl'),
        ('communication_workspace_mb', None, 'nccl'),
        # The lookup runtime plans on the host; the static backend never uses it.
        ('prefetch', True, 'static'),
        ('defer_grad_transfer', True, 'static'),
    ],
)
def test_engram_runtime_config_rejects_invalid_values(field, value, backend):
    from dataclasses import asdict

    options = asdict(EngramConfig([0], [11], 2, 11, 1, 4, 0, 20, communication_backend=backend))
    options[field] = value
    with pytest.raises(ValueError):
        EngramConfig(**options)


def _independent_engram_worker(rank, path, use_layout):
    from megatron.core.process_groups_config import create_row_parallel_groups
    from megatron.core.utils import check_param_hashes_across_dp_replicas
    from megatron.training.utils import common_utils

    dist.init_process_group('gloo', init_method='file://' + path, rank=rank, world_size=4)
    try:
        world = dist.group.WORLD
        shard, replicas = create_row_parallel_groups(
            world, 2, world_group=world, name='ENGRAM_TEST'
        )
        for member in range(4):
            group = dist.new_group([member], backend='gloo')
            if rank == member:
                local = group
        assert dist.get_process_group_ranks(shard) == [2 * (rank // 2), 2 * (rank // 2) + 1]
        assert dist.get_process_group_ranks(replicas) == [rank % 2, rank % 2 + 2]
        groups = ProcessGroupCollection(
            dp_cp=world,
            expt_dp=world,
            tp=local,
            expt_tp=local,
            mp=local,
            tp_ep_pp=local,
            gtp_remat=local,
            expt_gtp_remat=local,
            engram=shard,
            engram_dp=replicas,
            parameter_replica_groups={'engram': replicas},
        )
        model = EPShardedMultiTableEmbedding(
            _config(), (17,), 4, _config().init_method, ep_group=shard, expt_dp_group=replicas
        )
        weight = model.tables[0].weight
        weight.parallel_domain = 'engram'
        weight.is_managed_by_layer_wise_optimizer = True
        weight.use_sinkhorn = True
        weight.optimizer_owner_index = 0
        full = torch.arange(68, dtype=torch.float32).view(17, 4).div(100).requires_grad_()
        start, end = model.tables[0].row_start, model.tables[0].row_end
        weight.data.copy_(full[start:end])
        weight.main_grad = torch.zeros_like(weight)
        runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=True)
        runtime.attach(model)

        # Empty requester, duplicate rows, and uneven ownership in the same exchange.
        def addresses(peer, microbatch):
            return torch.tensor(
                [] if peer == 0 else [peer, peer, 16, (peer + microbatch) % 17], dtype=torch.long
            ).view(-1, 1)

        tickets = [runtime.prefetch(model, addresses(rank, mb)) for mb in range(2)]
        for mb in (1, 0):
            result = runtime.consume(tickets[mb])
            torch.testing.assert_close(result, full[addresses(rank, mb)], rtol=0, atol=0)
            result.sum().backward()
        runtime.finish_deferred_gradients()
        dist.all_reduce(weight.main_grad, group=replicas)
        for peer in range(4):
            for mb in range(2):
                full[addresses(peer, mb)].sum().backward()
        torch.testing.assert_close(weight.main_grad, full.grad[start:end], rtol=0, atol=0)
        config = DistributedDataParallelConfig(
            use_distributed_optimizer=use_layout, use_layer_wise_param_layout=use_layout
        )
        layout = LayerWiseDistributedOptimizer.compute_full_param_layout(
            [weight],
            None,
            4,
            config,
            expert_data_parallel_world_size=4,
            parallel_group_sizes={'engram': 2},
        )
        key, buffer = next(iter(layout.layouts.items()))
        assert key.domain == 'engram' and not key.is_expert_parallel
        if use_layout:
            assert buffer.num_optimizer_shards == 2
        optimizer = object.__new__(LayerWiseDistributedOptimizer)
        optimizer.pg_collection, optimizer.dp_cp, optimizer.expt_dp = groups, world, world
        inner = torch.optim.SGD(
            [{'params': [weight], 'parallel_domain': 'engram', 'is_expert_parallel': False}], lr=0.1
        )
        optimizer.shard_params([inner], [layout] if use_layout else None)
        assert bool(inner.param_groups[0]['params']) == (replicas.rank() == 0)
        weight.grad = weight.main_grad
        inner.step()
        DistributedDataParallel.broadcast_params(
            SimpleNamespace(module=model, parameter_replica_groups={'engram': replicas})
        )
        torch.testing.assert_close(weight, (full - 0.1 * full.grad)[start:end])
        assert check_param_hashes_across_dp_replicas([model], True, pg_collection=groups)

        # Norm logging counts each row shard once, also when only one replica
        # owns its FP32 master. Use CPU math in place of the CUDA norm kernel.
        def norm_squared(tensors):
            return sum((tensor.float().square().sum() for tensor in tensors), torch.zeros(()))

        for master in (False, True):
            if master:
                weight.main_param_sharded = True
                weight.main_param = weight.detach().clone() if replicas.rank() == 0 else None
            with (
                patch.object(common_utils, 'get_args', return_value=SimpleNamespace(bf16=master)),
                patch.object(common_utils, '_compute_norm_2', side_effect=norm_squared),
            ):
                norm = common_utils.calc_params_l2_norm(model, pg_collection=groups)
            assert norm == pytest.approx((full - 0.1 * full.grad).norm().item(), rel=1e-6)
        with torch.no_grad():
            weight.add_(replicas.rank())
        assert not check_param_hashes_across_dp_replicas([model], True, pg_collection=groups)
        checkpoint = model.sharded_state_dict()
        saved = checkpoint['tables.0.weight']
        assert saved.global_offset[0] == start
        assert saved.replica_id[-1] == replicas.rank()
        # Every rank must reject invalid geometry before starting any new group.
        with pytest.raises(ValueError, match='positive divisor'):
            create_row_parallel_groups(world, 3, world_group=world, name='INVALID')
        with pytest.raises(ValueError, match='agree on all ranks'):
            create_row_parallel_groups(
                world, 1 if rank == 0 else 2, world_group=world, name='MISMATCH'
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('use_layout', [False, True])
def test_independent_engram_groups_lookup_gradients_and_optimizer_owners(use_layout):
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(_independent_engram_worker, args=(directory + '/rendezvous', use_layout), nprocs=4)


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not _IS_BLACKWELL, reason='MXFP8 needs Blackwell')
@pytest.mark.parametrize('communication_backend', ['nccl', 'hybridep', 'symmetric'])
@pytest.mark.parametrize('microbatches', [1, 2])
@pytest.mark.parametrize('buffer_pressure', [False, True])
@pytest.mark.parametrize('bulk_prepare', [False, True])
def test_prefetched_mxfp8_deferred_gradient_ddp(
    communication_backend, microbatches, buffer_pressure, bulk_prepare
):
    """Real FP8 storage, independent shards and DDP's external gradient readiness."""
    from megatron.core.process_groups_config import create_row_parallel_groups

    Utils.initialize_distributed()
    if dist.get_world_size() != 4:
        pytest.skip('Requires four GPUs: row-shards 2, replicas 2, MoE EP4')
    if communication_backend == 'hybridep':
        pytest.importorskip('deep_ep')
    if communication_backend == 'symmetric':
        pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    Utils.initialize_model_parallel(expert_model_parallel_size=4)
    try:
        model_parallel_cuda_manual_seed(123)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        pg.engram, pg.engram_dp = create_row_parallel_groups(
            pg.dp_cp, 2, world_group=dist.group.WORLD, name='ENGRAM_RUNTIME_TEST'
        )
        pg.parameter_replica_groups = {'engram': pg.engram_dp}
        model = _cuda_mxfp8_engram(pg, communication_backend=communication_backend)
        embedding, weight = model.embed, model.embed.tables[0].weight
        runtime = embedding_impl.EngramRuntime(8, defer_grad_transfer=True)
        runtime.attach(embedding)
        ddp = DistributedDataParallel(
            model.config,
            DistributedDataParallelConfig(overlap_grad_reduce=True, grad_reduce_in_fp32=True),
            embedding,
            pg_collection=pg,
        )
        assert ddp.buffers == [] and ddp.expert_parallel_buffers == []
        ddp.zero_grad_buffer()
        ids = torch.tensor([[[0], [0], [197], [dist.get_rank()]]], device='cuda')
        if bulk_prepare:
            tickets = runtime.prepare([(embedding, ids) for _ in range(microbatches)])
            for ticket in tickets:
                runtime.prefetch_ticket(ticket)
        else:
            tickets = [runtime.prefetch(embedding, ids) for _ in range(microbatches)]
        consumer = torch.cuda.Stream()
        consumer.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(consumer):
            if buffer_pressure:
                runtime.budget = runtime.resident + max(
                    ticket.gradient_capacity + ticket.gradient_scratch for ticket in tickets
                )
                # Flush real gradients while a later ticket still owns a read
                # of the published tables, including payload eviction/refetch.
                for ticket in tickets:
                    runtime.prefetch_ticket(ticket)
                    runtime.consume(ticket, 64).dequantize()[:2].sum().backward()
            else:
                activations = [runtime.consume(ticket, 64) for ticket in tickets]
                for activation in activations:
                    activation.dequantize()[:2].sum().backward()
        assert weight.grad is None
        ddp.start_grad_sync()
        for bucket in ddp.bucket_groups_by_domain['engram']:
            assert bucket.grad_reduce_handle is None
        ddp.finish_grad_sync()
        assert not runtime.routes and not runtime.pending
        assert runtime.used == runtime.resident
        full_grad = torch.zeros(198, 32, device='cuda')
        full_grad[0] += 2
        full_grad[197] += 1
        full_grad[:4] += 0.25
        full_grad *= microbatches
        table = embedding.tables[0]
        torch.testing.assert_close(
            weight.main_grad[: table.local_num_embeddings],
            full_grad[table.row_start : table.row_end],
            rtol=0,
            atol=0,
        )
        assert torch.count_nonzero(weight.main_grad[table.local_num_embeddings :]) == 0
        runtime.reset()
        assert runtime.used == runtime.resident
        runtime.close()
    finally:
        Utils.destroy_model_parallel()


def test_ddp_publishes_initialized_deferred_targets_and_invalidates_offload():
    """Publish after every buffer reset/restore, and invalidate before storage release."""
    events = []
    parameters = [torch.nn.Parameter(torch.ones(2, 2)) for _ in range(3)]

    class Producer:
        def __init__(self, index):
            self.index = index

        def reset(self):
            events.append(('reset', self.index))

        def mark_gradients_initialized(self, params):
            assert tuple(params) == (parameters[self.index],)
            assert all(torch.count_nonzero(param.main_grad) == 0 for param in parameters[:2])
            events.append(('publish', self.index))

        def invalidate_gradients(self, params):
            assert tuple(params) == (parameters[self.index],)
            assert all(param.main_grad is not None for param in parameters[:2])
            events.append(('invalidate', self.index))

    class Buffer:
        nccl_mem_pool = None
        nccl_grad_pool_is_separate = False

        def __init__(self, index):
            self.index = index
            parameters[index].main_grad = torch.ones_like(parameters[index])

        def reset(self):
            parameters[self.index].main_grad.zero_()
            events.append(('zero', self.index))

        def offload_to_cpu(self, *, move_params, move_grads):
            assert not move_params and move_grads
            parameters[self.index].main_grad = None
            events.append(('offload', self.index))

        def reload_from_cpu(self, *, move_params, move_grads):
            assert not move_params and move_grads
            parameters[self.index].main_grad = torch.zeros_like(parameters[self.index])
            events.append(('restore', self.index))

    ddp = object.__new__(DistributedDataParallel)
    torch.nn.Module.__init__(ddp)
    ddp.config = SimpleNamespace(cuda_graph_impl='none')
    ddp.params_with_grad = parameters
    ddp.deferred_grad_params = parameters[:2]
    ddp.deferred_grad_producers = (Producer(0), Producer(1))
    for parameter, producer in zip(parameters, ddp.deferred_grad_producers):
        parameter.deferred_grad_producer = producer
    ddp.buffers_by_domain = {'engram': [Buffer(0), Buffer(1)]}
    ddp.bucket_groups_by_domain = {
        'engram': [SimpleNamespace(reset=lambda: events.append(('bucket', 0)))]
    }
    ddp.zero_grad_buffer()
    assert events == [
        ('reset', 0),
        ('reset', 1),
        ('zero', 0),
        ('zero', 1),
        ('bucket', 0),
        ('publish', 0),
        ('publish', 1),
    ]
    assert not ddp._deferred_grads_finished
    events.clear()
    ddp.offload_grad_buffers(synchronize=False, empty_cache=False)
    assert events == [('invalidate', 0), ('invalidate', 1), ('offload', 0), ('offload', 1)]
    events.clear()
    ddp.restore_grad_buffers(synchronize=False)
    assert events == [('restore', 0), ('restore', 1), ('publish', 0), ('publish', 1)]


def test_deferred_producer_finishes_before_ddp_reduction():
    from unittest.mock import Mock

    events = []
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    producer = Mock()
    producer.finish_deferred_gradients.side_effect = lambda: events.append('produce')
    bucket = Mock()
    bucket.register_grad_ready.side_effect = lambda *args: events.append('ready')
    bucket.finish_grad_sync.side_effect = lambda **kwargs: events.append('reduce')
    ddp = object.__new__(DistributedDataParallel)
    torch.nn.Module.__init__(ddp)
    ddp.ddp_config = DistributedDataParallelConfig(overlap_grad_reduce=True)
    ddp.force_all_reduce = False
    ddp.deferred_grad_producers = (producer,)
    ddp.deferred_grad_params = [parameter]
    ddp.deferred_bucket_groups = {bucket}
    ddp._deferred_grads_finished = False
    ddp.param_to_bucket_group = {parameter: bucket}
    ddp.bucket_groups_by_domain = {'memory': [bucket]}
    ddp.start_grad_sync()
    bucket.start_grad_sync.assert_not_called()
    ddp.finish_grad_sync()
    assert events == ['produce', 'ready', 'reduce']
    ddp.finish_deferred_gradients()
    producer.finish_deferred_gradients.assert_called_once()


class _ReferenceDeviceTransport:
    """CPU reference for the runtime's local-request/ID-plus-gradient contract."""

    def __init__(self, group):
        self.group = group
        self.exchanges = []

    def _initialize(self, device, workspace_bytes):
        pass

    def _table_changes(self, entries):
        return [False] * len(entries)

    def _register_tables_batch(self, entries, *, changed=None):
        return [None] * len(entries)

    def exchange(self, source, recv, send, plan, workspace_bytes):
        self.exchanges.append((source.dtype, source.shape[1]))
        output = source.new_empty((sum(recv), *source.shape[1:]))
        dist.all_to_all_single(output, source.contiguous(), recv, send, group=self.group)
        return output

    def lookup(
        self,
        key,
        data,
        scales,
        requests,
        send,
        recv,
        plans,
        workspace_bytes,
        *,
        registration=None,
        owner_requests=None,
        table_read_token=None,
    ):
        assert not scales
        assert table_read_token is None
        received = (
            self.exchange(requests, recv, send, plans[0], workspace_bytes)
            if owner_requests is None
            else owner_requests
        )
        result = data[0].new_empty((sum(recv), data[0].shape[1]))
        for table, weight in enumerate(data):
            mask = received[:, 0] == table
            result[mask] = weight[received[mask, 1]]
        return self.exchange(result, send, recv, plans[1], workspace_bytes).view(torch.uint8)

    def close(self):
        pass


def _direct_request_runtime_worker(
    rank, path, defer, bulk_prepare, cache_budget=4096, evict_routes=False
):
    dist.init_process_group('gloo', init_method='file://' + path, rank=rank, world_size=4)
    try:
        with patch.object(
            embedding_impl,
            'require',
            return_value=SimpleNamespace(EngramDeviceTransport=_ReferenceDeviceTransport),
        ):
            model = EPShardedMultiTableEmbedding(
                _config(),
                (7, 2),
                4,
                _config().init_method,
                ep_group=dist.group.WORLD,
                communication_backend='symmetric',
            )
        reference = [torch.arange(size * 4).reshape(size, 4).float() / 13 for size in (7, 2)]
        for table, full in zip(model.tables, reference):
            with torch.no_grad():
                table.weight.copy_(full[table.row_start : table.row_end])
        runtime = embedding_impl.EngramRuntime(1, defer_grad_transfer=defer)
        runtime.attach(model)
        runtime.budget = runtime.resident + cache_budget
        tickets, expected, gradients, lookups = [], [], [], []
        full_grad = [torch.zeros_like(full) for full in reference]
        for step in range(3):
            # Rank 0 asks for no rows; the smaller table has two empty owners.
            rows = torch.arange(0 if rank == 0 else 11 + rank)
            ids = torch.stack(((rows + step) % 7, rows % 2), dim=-1)
            if bulk_prepare:
                lookups.append((model, ids))
            else:
                tickets.append(runtime.prefetch(model, ids))
            expected.append(torch.stack([full[ids[:, i]] for i, full in enumerate(reference)], 1))
            grad = torch.arange(ids.numel() * 4).reshape(*ids.shape, 4).float() / 31
            gradients.append(grad)
            for i in range(2):
                full_grad[i].index_add_(0, ids[:, i], grad[:, i])
        if bulk_prepare:
            tickets = runtime.prepare(lookups)
        transport = model.communication.device_transport
        if bulk_prepare and cache_budget == 4096:
            assert all(ticket.owner_requests is not None for ticket in tickets)
            assert transport.exchanges == [(torch.int64, 2)]
        if cache_budget == 1024:
            assert all(ticket.owner_requests is None for ticket in tickets)
        if evict_routes:
            assert runtime.peak <= runtime.budget
            runtime.budget = runtime.resident + 1024
            runtime.peak = runtime.used
        for ticket in tickets:
            assert ticket.requests.shape[0] == sum(ticket.send_splits)
        delivered = set()
        for step in (1, 0, 2):
            output = runtime.consume(tickets[step])
            torch.testing.assert_close(output, expected[step], rtol=0, atol=0)
            output.backward(gradients[step], retain_graph=True)
            if step == 1 and defer and bulk_prepare and cache_budget == 4096 and not evict_routes:
                # Every rank must choose the same early delivery even though
                # rank zero has no requests and some shards own no table rows.
                budget, peak = runtime.budget, runtime.peak
                runtime.budget = runtime.used + tickets[step].gradient_scratch
                runtime.peak = runtime.used
                runtime.prefetch_ticket(tickets[0])
                assert tickets[0].payload is not None and not runtime.pending
                assert runtime.peak <= runtime.budget
                runtime.budget, runtime.peak = budget, max(peak, runtime.peak)
            # Completed deliveries release their optional cache. Other tickets
            # retain theirs; a repeated backward uses the original request IDs.
            runtime.finish_deferred_gradients()
            delivered.add(step)
            assert tickets[step].owner_requests is None
            assert tickets[step].gradient_order is None
            assert tickets[step].route_capacity == 0
            if bulk_prepare and cache_budget == 4096 and not evict_routes:
                assert all(
                    ticket.owner_requests is not None
                    for i, ticket in enumerate(tickets)
                    if i not in delivered
                )
            output.backward(gradients[step])
        runtime.finish_deferred_gradients()
        if bulk_prepare and cache_budget == 4096 and not evict_routes:
            # First backwards use cached IDs; repeated backwards send packets.
            assert transport.exchanges.count((torch.int64, 2)) == 1
            assert sum(dtype == torch.uint8 for dtype, _ in transport.exchanges) == 3
        assert runtime.peak <= runtime.budget
        assert not runtime.routes
        assert runtime.used == runtime.resident
        runtime.reset()
        assert runtime.used == runtime.resident
        with pytest.raises(RuntimeError, match='earlier training step'):
            output.backward(gradients[step])
        for table, full in zip(model.tables, full_grad):
            dist.all_reduce(full)
            torch.testing.assert_close(table.weight.grad, 2 * full[table.row_start : table.row_end])
        runtime.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('defer', [False, True])
@pytest.mark.parametrize(
    'bulk_prepare,cache_budget,evict_routes',
    [
        (False, 4096, False),
        (True, 4096, False),
        (True, 1024, False),
        (True, 1400, False),
        (True, 4096, True),
    ],
)
def test_direct_request_runtime_gradient_packets(defer, bulk_prepare, cache_budget, evict_routes):
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(
            _direct_request_runtime_worker,
            args=(directory + '/rendezvous', defer, bulk_prepare, cache_budget, evict_routes),
            nprocs=4,
        )


@pytest.mark.parametrize(
    'device',
    [
        'cpu',
        pytest.param(
            'cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
        ),
    ],
)
def test_accumulate_embedding_rows_reuses_subset_order(device):
    # Order selects one table's non-contiguous rows from a shared gradient buffer.
    rows = torch.tensor([2, 0, 2, 1, 2, 0], device=device)
    gradients = torch.arange(42, device=device).reshape(6, 7).float() / 13
    order = torch.tensor([5, 0, 2, 4], device=device)
    expected = torch.ones((4, 7), device=device)
    expected[0] += gradients[5]
    expected[2] += gradients[[0, 2, 4]].sum(0)
    previous = None
    for _ in range(3):
        actual = torch.ones_like(expected)
        embedding_impl._accumulate_embedding_rows(actual, rows, gradients, order=order)
        torch.testing.assert_close(actual, expected)
        if previous is not None:
            assert torch.equal(actual.view(torch.uint8), previous.view(torch.uint8))
        previous = actual
    embedding_impl._accumulate_embedding_rows(actual, rows, gradients, order=order[:0])
    assert torch.equal(actual, previous)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_prepared_symmetric_produce_grad_reuses_requester_order(device):
    """Reuse the forward permutation without changing FP32 duplicate reduction order."""
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    count, width = 193, 7
    positions = torch.arange(count, device=device)
    # Cancellation and runs longer than 16 rows expose reduction-order changes.
    values = torch.tensor([2**24, 1, -(2**24), 3], device=device).bfloat16()
    gradients = values[(positions // 5) % 4, None].expand(-1, width).clone()
    padded = torch.full((count + 5, width), 127, device=device, dtype=torch.bfloat16)
    padded[:count].copy_(gradients)
    plan = SimpleNamespace(
        requests_count=count,
        width=width,
        mapping=torch.empty(count, device=device, dtype=torch.int64),
        requester_order=torch.empty(count, device=device, dtype=torch.int64),
        unique_grad=torch.empty((count, width), device=device, dtype=torch.float32),
    )
    for step in range(3):
        plan.mapping.copy_((positions * 7 + step) % 5)
        plan.requester_order.copy_(torch.argsort(plan.mapping, stable=True))
        expected = torch.zeros_like(plan.unique_grad)
        embedding_impl._accumulate_embedding_rows(expected, plan.mapping, gradients)
        plan.unique_grad.fill_(29)
        with (
            patch.object(torch, 'argsort', side_effect=AssertionError('backward argsort')),
            patch.object(torch, 'sort', side_effect=AssertionError('backward sort')),
        ):
            embedding_impl._PreparedSymmetricEngramLookup.produce_grad(plan, padded)
        # Valid unique rows [0, 5) are overwritten bit-identically without zeroing the unused tail.
        assert torch.equal(plan.unique_grad[:5].view(torch.uint8), expected[:5].view(torch.uint8))
        assert torch.equal(plan.unique_grad[5:], torch.full_like(plan.unique_grad[5:], 29))

    # MXFP8 padding may still contain nonzero values for an empty logical lookup.
    plan.requests_count = 0
    plan.mapping = plan.mapping[:0]
    plan.requester_order = plan.requester_order[:0]
    plan.unique_grad.fill_(29)
    with patch.object(torch, 'argsort', side_effect=AssertionError('empty backward argsort')):
        embedding_impl._PreparedSymmetricEngramLookup.produce_grad(plan, padded)
    assert torch.equal(plan.unique_grad, torch.full_like(plan.unique_grad, 29))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_accumulate_embedding_rows_overwrite_matches_zeroed_accumulate(device):
    """Overwrite mode skips reading old zeros while matching zeroed accumulation bit-for-bit."""
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    count, width = 193, 37
    positions = torch.arange(count, device=device)
    rows = (positions * 11) % 7
    order = torch.argsort(rows, stable=True)
    values = torch.tensor([2**24, 1, -(2**24), 3, -5], device=device).bfloat16()
    gradients = values[(positions // 3) % 5, None].expand(-1, width).clone()
    expected = torch.zeros((9, width), device=device, dtype=torch.float32)
    embedding_impl._accumulate_embedding_rows(
        expected, rows, gradients, order=order, accumulate=True
    )
    actual = torch.full((9, width), 42.0, device=device, dtype=torch.float32)
    embedding_impl._accumulate_embedding_rows(
        actual, rows, gradients, order=order, accumulate=False
    )
    assert torch.equal(actual[:7].view(torch.uint8), expected[:7].view(torch.uint8))
    assert torch.equal(actual[7:], torch.full_like(actual[7:], 42.0))


def test_choose_graph_backward_rounds_respects_budget_and_reuses_stage():
    """Auto-selection picks the smallest round count within budget and freezes it across stages."""
    config = _config()
    config.params_dtype = torch.bfloat16
    module = EPShardedMultiTableEmbedding(config, (32768,), 256, config.init_method)
    ids = torch.zeros((1, 64, 4, 1), dtype=torch.int64)
    # Single-shard always needs one round.
    rt1 = embedding_impl.EngramRuntime(16, defer_grad_transfer=True, communication_workspace_mb=1)
    assert rt1.choose_graph_backward_rounds([(module, ids, None, True)]) == 1
    # Multi-shard steps up from 1 round only when a tighter budget requires more rounds.
    module.ep_size = 32
    module.ep_group = object()
    module.tables[0].ep_rank = 0
    module.tables[0].ep_size = 32
    with patch.object(
        dist,
        'all_gather_object',
        side_effect=lambda out, val, group=None: out.__setitem__(slice(None), [val] * len(out)),
    ):
        large = embedding_impl.EngramRuntime(
            128, defer_grad_transfer=True, communication_workspace_mb=64
        )
        assert large.choose_graph_backward_rounds([(module, ids, None, True)]) == 1
        # Simulate a second schedule reusing the already-prepared round count.
        large._graph_backward_rounds = 2
        assert large.choose_graph_backward_rounds([(module, ids, None, True)]) == 2
        # 8192 owner rows -> rounds=1 arena ~8.1 MiB, rounds=2 ~4.1 MiB, rounds=4 ~2.1 MiB.
        medium = embedding_impl.EngramRuntime(
            70, defer_grad_transfer=True, communication_workspace_mb=64
        )
        assert medium.choose_graph_backward_rounds([(module, ids, None, True)]) == 2
        tight = embedding_impl.EngramRuntime(
            68, defer_grad_transfer=True, communication_workspace_mb=64
        )
        assert tight.choose_graph_backward_rounds([(module, ids, None, True)]) == 4
