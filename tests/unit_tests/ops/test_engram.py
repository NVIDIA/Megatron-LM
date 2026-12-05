# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Compile checks and real device execution checks for Engram communication."""

import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from megatron.core.models.engram import distributed_embedding as embedding_impl
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("rows", [0, 1, 17])
def test_engram_dynamic_dlpack_handles_empty_and_singleton_rows(rows):
    pytest.importorskip("nccl.core.device.cute", exc_type=ImportError)
    from megatron.core.ops.engram import _rows_tensor

    # PyTorch DLPack canonicalizes the first stride to 1 for a 0- or 1-row
    # matrix; flattening must accept those just like a normal request matrix.
    requests = torch.empty(rows, 2, dtype=torch.int64)
    result = _rows_tensor(requests)
    assert str(result).endswith("o (?):(1)>")


@pytest.mark.parametrize("storage_offset", [0, 512, 3584, 4608])
@pytest.mark.parametrize("view_offset", [0, 13])
def test_engram_window_range_includes_unaligned_storage(monkeypatch, storage_offset, view_offset):
    """Storage and tensor offsets both contribute to the registered window offset."""
    pytest.importorskip("nccl.core.device.cute", exc_type=ImportError)
    from megatron.core.ops import engram

    base, size = 0x10000, 16384
    address = base + storage_offset
    storage = SimpleNamespace(data_ptr=lambda: address, nbytes=lambda: size)
    tensor = SimpleNamespace(
        untyped_storage=lambda: storage,
        data_ptr=lambda: address + view_offset,
        stride=lambda dim: 32,
        element_size=lambda: 1,
        device=torch.device("cuda"),
    )
    # The storage extends beyond its first mapping, as with expandable segments.
    query = Mock(return_value=(engram.cuda.CUresult.CUDA_SUCCESS, base, 8192))
    monkeypatch.setattr(engram.cuda, "cuMemGetAddressRange", query)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    make_buffer = Mock(
        side_effect=lambda ptr, size, owner: SimpleNamespace(handle=ptr, size=size, owner=owner)
    )
    monkeypatch.setattr(engram, "Buffer", SimpleNamespace(from_handle=make_buffer))

    buffer, offset, stride = engram.EngramDeviceTransport._storage_view(tensor)
    query.assert_called_once_with(address)
    # A rounded suballocation would register successfully, but NCCL LSA reads
    # would use this rank's window offset on peers with different suballocations.
    assert buffer.handle == base
    assert buffer.handle + buffer.size == address + size
    assert buffer.handle + offset == tensor.data_ptr()
    assert buffer.owner is storage and stride == 32


@pytest.mark.parametrize("change", ["none", "local", "remote"])
def test_engram_table_window_refresh_is_collective(monkeypatch, change):
    """A change on one shard refreshes all windows and remote view metadata."""
    pytest.importorskip("nccl.core.device.cute", exc_type=ImportError)
    from megatron.core.ops.engram import EngramDeviceTransport

    transport = EngramDeviceTransport.__new__(EngramDeviceTransport)
    transport.group, transport.size, transport.tables = object(), 2, {}
    transport.table_read_keys, transport.table_read_token = set(), None
    transport.barrier = Mock()
    windows = []

    def register(view):
        window = SimpleNamespace(is_valid=True, close=Mock())
        windows.append(window)
        return window

    # Table windows must not acquire GIN registrations on the global communicator.
    transport.comm = SimpleNamespace(
        register_window=Mock(side_effect=AssertionError("Table registered with global GIN"))
    )
    transport.table_comm = SimpleNamespace(register_window=register)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(synchronize=Mock()))
    # Mock only CUDA allocation discovery; retain real storage lifetime/signatures.
    describe = Mock(
        side_effect=lambda tensor: (
            SimpleNamespace(owner=tensor.untyped_storage()),
            tensor.storage_offset() * tensor.element_size(),
            tensor.stride(0) * tensor.element_size(),
        )
    )
    monkeypatch.setattr(transport, "_storage_view", describe)
    remote_changed = False
    gathers = []

    def reduce_changed(flag, op, group):
        assert group is transport.group and op == dist.ReduceOp.MAX
        assert flag.dtype == torch.int32 and flag.numel() == 1
        if remote_changed:
            flag.fill_(1)

    def gather(result, info, group):
        assert group is transport.group
        gathers.append(info)
        result[0] = info
        # Exercise an unaligned remote view, even when this rank's view is aligned.
        result[1] = (remote_changed, [(2 if remote_changed else 0, 32)], None)

    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "all_reduce", reduce_changed)
    data = [torch.zeros(3, 8)]
    key = object()
    first, _, aligned = transport._register_tables(key, data, [])
    assert aligned
    old_pointer = data[0].untyped_storage().data_ptr()
    assert transport.tables[key][2][0][0].owner.data_ptr() == old_pointer
    if change == "local":
        data[0] = data[0].clone()
    remote_changed = change == "remote"
    second, metadata, aligned = transport._register_tables(key, data, [])
    assert len(windows) == (1 if change == "none" else 2)
    assert first[0].close.call_count == (change != "none")
    assert (second is first) == (change == "none")
    assert aligned == (change != "remote")
    assert metadata[0, 1, 0] == (2 if remote_changed else 0)
    assert describe.call_count == (2 if change == "local" else 1)
    assert len(gathers) == (1 if change == "none" else 2)


@pytest.mark.parametrize("failed_rank", [0, 1])
def test_engram_window_preparation_failure_is_collective(monkeypatch, failed_rank):
    """A bad allocation on one rank must not leave peers entering registration."""
    pytest.importorskip("nccl.core.device.cute", exc_type=ImportError)
    from megatron.core.ops.engram import EngramDeviceTransport

    transport = EngramDeviceTransport.__new__(EngramDeviceTransport)
    transport.group, transport.size, transport.tables = object(), 2, {}
    transport.table_read_keys, transport.table_read_token = set(), None
    transport.barrier = Mock()
    transport.comm = SimpleNamespace(register_window=Mock())
    describe = Mock(return_value=(object(), 0, 32))
    if failed_rank == 0:
        describe.side_effect = RuntimeError("allocation query failed")
    monkeypatch.setattr(transport, "_storage_view", describe)

    def gather(result, info, group):
        result[0] = info
        result[1] = (True, [(0, 32)], "allocation query failed" if failed_rank == 1 else None)

    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "all_reduce", lambda flag, **kwargs: flag.fill_(1))
    with pytest.raises(RuntimeError, match=f"row rank {failed_rank}: .*allocation query failed"):
        transport._register_tables(object(), [torch.zeros(3, 8)], [])
    transport.comm.register_window.assert_not_called()
    transport.barrier.assert_not_called()


@pytest.mark.parametrize('prepared_flags', [False, True])
def test_engram_batched_registration_refreshes_only_changed_module(monkeypatch, prepared_flags):
    """One remote owner replacing one table must refresh that module on every rank."""
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    from megatron.core.ops.engram import EngramDeviceTransport

    transport = EngramDeviceTransport.__new__(EngramDeviceTransport)
    transport.group, transport.size, transport.tables = object(), 2, {}
    transport.table_read_keys, transport.table_read_token = set(), None
    transport.barrier = Mock()
    transport.table_comm = SimpleNamespace(
        register_window=Mock(side_effect=lambda view: SimpleNamespace(is_valid=True, close=Mock()))
    )
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: SimpleNamespace(synchronize=Mock()))
    describe = Mock(
        side_effect=lambda tensor: (tensor, 0, tensor.stride(0) * tensor.element_size())
    )
    monkeypatch.setattr(transport, '_storage_view', describe)
    remote_changed = False

    def reduce(flags, **kwargs):
        assert flags.shape == (2,)
        if remote_changed:
            flags[1] = 1

    def gather(output, info, **kwargs):
        output[:] = [info, (remote_changed, [(4 if remote_changed else 0, 32)], None)]

    reduce = Mock(side_effect=reduce)
    gather = Mock(side_effect=gather)
    monkeypatch.setattr(dist, 'all_reduce', reduce)
    monkeypatch.setattr(dist, 'all_gather_object', gather)
    entries = [(object(), [torch.zeros(3, 8)], []), (object(), [torch.zeros(4, 8)], [])]

    def register(flags):
        return (
            transport._register_tables_batch(entries, changed=flags)
            if prepared_flags
            else (transport._register_tables_batch(entries))
        )

    first = register([True, True])
    unchanged = register([False, False])
    remote_changed = True
    refreshed = register([False, True])
    assert reduce.call_count == (0 if prepared_flags else 3) and gather.call_count == 3
    assert describe.call_count == 2
    assert unchanged[0][0] is first[0][0] and unchanged[1][0] is first[1][0]
    assert refreshed[0][0] is first[0][0] and refreshed[1][0] is not first[1][0]
    assert refreshed[1][1][0, 1, 0] == 4
    first[0][0][0].close.assert_not_called()
    first[1][0][0].close.assert_called_once()


def test_engram_unsharded_transport_does_not_use_world(monkeypatch):
    pytest.importorskip("nccl.core.device.cute", exc_type=ImportError)
    from megatron.core.ops.engram import EngramDeviceTransport

    def unexpected(*args):
        raise AssertionError("None denotes an unsharded table, not the default process group")

    monkeypatch.setattr(dist, "get_rank", unexpected)
    monkeypatch.setattr(dist, "get_world_size", unexpected)
    transport = EngramDeviceTransport(None)
    assert (transport.rank, transport.size) == (0, 1)


@pytest.mark.parametrize('has_gin', [False, True])
def test_engram_table_barrier_selects_and_caches_scope(monkeypatch, has_gin):
    """Mixing lookup and lifecycle barriers must retain the selected sync domain."""
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    from megatron.core.ops import engram

    transport = engram.EngramDeviceTransport(None)
    transport.has_gin = has_gin
    transport.device_view = object()
    stream = object()
    monkeypatch.setattr(transport, '_stream', lambda: stream)
    monkeypatch.setattr(engram, 'make_fake_dev_comm', object)
    monkeypatch.setattr(engram, 'make_fake_stream', object)
    compiled, synchronized = [], []

    def compile_barrier(entry, comm, use_gin, fake_stream):
        assert entry is engram._table_barrier
        compiled.append(use_gin)

        def barrier(device_view, actual_stream):
            assert device_view is transport.device_view and actual_stream is stream
            synchronized.append('world' if use_gin else 'lsa')

        return barrier

    monkeypatch.setattr(engram.cute, 'compile', compile_barrier)
    transport.barrier()
    transport.barrier(local_only=True)
    transport.barrier()
    transport.barrier(local_only=True)
    transport.barrier(local_only=False)
    global_scope = 'world' if has_gin else 'lsa'
    assert synchronized == [global_scope, 'lsa', global_scope, 'lsa', global_scope]
    assert compiled == ([True, False] if has_gin else [False])


@pytest.mark.parametrize("has_gin,remote_only", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("word_bytes", [1, 4])
@pytest.mark.parametrize('segment_count', [0, 3])
@pytest.mark.parametrize('direct_source', [False, True])
def test_engram_device_exchange_compiles(
    has_gin, remote_only, word_bytes, segment_count, direct_source
):
    """Compile actual NCCL bitcode for Blackwell, including both signal protocols."""
    if direct_source and (not has_gin or segment_count > 0):
        pytest.skip("direct_source applies only to unsegmented GIN exchanges")
    pytest.importorskip("nccl.core.device.cute", exc_type=ImportError)
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from nccl.core.device.cute.runtime import make_fake_dev_comm, make_fake_window

    from megatron.core.ops.engram import _drain_acks, _exchange, _table_barrier

    dtype = cutlass.Int32 if word_bytes == 4 else cutlass.Uint8
    result = cute.compile(
        _exchange,
        make_fake_dev_comm(),
        make_fake_window(),
        make_fake_window(),
        make_fake_tensor(dtype, (cute.sym_int64(),), (1,)),
        make_fake_tensor(dtype, (cute.sym_int64(),), (1,)),
        make_fake_tensor(cutlass.Int64, (4, 4), (4, 1)),
        (
            make_fake_tensor(cutlass.Int64, (4, segment_count, 3), (segment_count * 3, 3, 1))
            if segment_count
            else make_fake_tensor(cutlass.Int64, (4, 4), (4, 1))
        ),
        make_fake_tensor(cutlass.Int64, (24,), (1,)),
        cutlass.Int64(4096),
        cutlass.Int64(65536),
        cutlass.Int64(0),
        cutlass.Int64(264 // word_bytes),
        segment_count,
        4,
        1,
        has_gin,
        remote_only,
        direct_source,
        make_fake_stream(),
        options="--gpu-arch sm_100a",
    )
    assert result is not None
    assert (
        cute.compile(
            _drain_acks,
            make_fake_dev_comm(),
            make_fake_window(),
            make_fake_tensor(cutlass.Int64, (24,), (1,)),
            cutlass.Int64(65536),
            4,
            1,
            has_gin,
            make_fake_stream(),
            options="--gpu-arch sm_100a",
        )
        is not None
    )
    assert (
        cute.compile(
            _table_barrier,
            make_fake_dev_comm(),
            has_gin,
            make_fake_stream(),
            options="--gpu-arch sm_100a",
        )
        is not None
    )


@pytest.mark.parametrize("local_requests", [False, True])
@pytest.mark.parametrize("data_bytes,scale_bytes", [(6, 0), (512, 0), (256, 8)])
def test_engram_device_lookup_compiles(local_requests, data_bytes, scale_bytes):
    pytest.importorskip("nccl.core.device.cute", exc_type=ImportError)
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from nccl.core.device.cute.runtime import make_fake_dev_comm, make_fake_window

    from megatron.core.ops.engram import _lookup, _lookup_prepared

    word_bytes = 4 if data_bytes % 4 == scale_bytes % 4 == 0 else 1
    dtype = cutlass.Int32 if word_bytes == 4 else cutlass.Uint8
    windows = (make_fake_window(), make_fake_window())
    result = cute.compile(
        _lookup,
        make_fake_dev_comm(),
        windows,
        windows if scale_bytes else (),
        make_fake_tensor(cutlass.Int64, (2, 4, 4), (16, 4, 1)),
        make_fake_tensor(cutlass.Int64, (cute.sym_int64(),), (1,)),
        make_fake_tensor(cutlass.Int64, (4, 4), (4, 1)),
        make_fake_tensor(dtype, (cute.sym_int64(),), (1,)),
        cutlass.Int64(16),
        data_bytes // word_bytes,
        scale_bytes // word_bytes,
        local_requests,
        make_fake_stream(),
        options="--gpu-arch sm_100a",
    )
    assert result is not None
    if local_requests:
        for req_dtype in (cutlass.Int32, cutlass.Int64):
            prepared = cute.compile(
                _lookup_prepared,
                make_fake_dev_comm(),
                make_fake_window(),
                make_fake_window(),
                make_fake_tensor(cutlass.Int64, (1, 4, 4), (16, 4, 1)),
                make_fake_tensor(req_dtype, (cute.sym_int64(),), (1,)),
                make_fake_tensor(cutlass.Int64, (4, 4), (4, 1)),
                make_fake_tensor(dtype, (cute.sym_int64(),), (1,)),
                make_fake_tensor(cutlass.Int64, (4,), (1,)),
                data_bytes // word_bytes,
                scale_bytes // word_bytes,
                4,
                make_fake_stream(),
                options="--gpu-arch sm_100a",
            )
            assert prepared is not None


@pytest.fixture
def device_group():
    if not torch.cuda.is_available():
        pytest.skip("Engram device transport needs CUDA")
    pytest.importorskip("nccl.core.device.cute", exc_type=ImportError)
    Utils.initialize_distributed()
    if dist.get_world_size() < 2:
        pytest.skip("Use torchrun with at least two ranks; cross-domain ranks exercise GIN")
    yield dist.group.WORLD
    torch.cuda.synchronize()
    dist.barrier()


@pytest.mark.internal
@pytest.mark.launch_on_gb200
def test_engram_table_barrier_preserves_custom_gin_signals(device_group):
    """Lifecycle barriers must not publish another context's payload-ready signals."""
    from megatron.core.ops import engram

    cutlass, cute, nc, cuda = engram.cutlass, engram.cute, engram.nc, engram.cuda
    rank, size = dist.get_rank(device_group), dist.get_world_size(device_group)
    device = torch.device('cuda', torch.cuda.current_device())
    unique_id = [engram.nccl.get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(
        unique_id, src=dist.get_global_rank(device_group, 0), group=device_group, device=device
    )
    comm = engram.nccl.Communicator.init(nranks=size, rank=rank, unique_id=unique_id[0])
    try:
        lsa_sizes = [None] * size
        dist.all_gather_object(lsa_sizes, comm.team_lsa.n_ranks, group=device_group)
        if min(lsa_sizes) < 2 or max(lsa_sizes) == size:
            pytest.skip('Requires at least two LSA domains with at least two GPUs per domain')
        assert comm.device_api_support and comm.gin_type != engram.nccl.NcclGinType.NONE
        # A world-sized custom range also contains the old rail-handle overrun
        # inside context 1, so this test never relies on an out-of-allocation read.
        signal_count = max(32, size)
        dev_comm = comm.create_dev_comm(
            engram.nccl.NCCLDevCommRequirements(
                barrier_count=1,
                lsa_barrier_count=1,
                gin_connection_type=engram.nccl.NcclGinConnectionType.FULL,
                gin_signal_count=signal_count,
                gin_context_count=2,
            )
        )
        assert dev_comm.dev_comm.gin_context_count >= 2
        view = nc.DevComm(dev_comm)

        @cute.kernel
        def read_signals_kernel(team: nc.DevComm, result: cute.Tensor, sample: cutlass.Int32):
            tid, _, _ = cute.arch.thread_idx()
            for context in cutlass.range_constexpr(2):
                gin = team.gin(nc.GinBackendMask.ALL, context)
                for signal in range(tid, signal_count, 128):
                    result[sample, context, signal] = gin.read_signal(signal=signal)

        @cute.jit
        def read_signals(
            team: nc.DevComm, result: cute.Tensor, sample: cutlass.Int32, stream: cuda.CUstream
        ):
            read_signals_kernel(team, result, sample).launch(
                grid=(1, 1, 1), block=(128, 1, 1), stream=stream
            )

        values = torch.full((5, 2, signal_count), -1, dtype=torch.int64, device=device)
        values_arg = engram.from_dlpack(values)
        reader = cute.compile(
            read_signals,
            engram.make_fake_dev_comm(),
            engram.make_fake_tensor(
                cutlass.Int64, (5, 2, signal_count), (2 * signal_count, signal_count, 1)
            ),
            cutlass.Int32(0),
            engram.make_fake_stream(),
        )
        barriers = {
            has_gin: cute.compile(
                engram._table_barrier,
                engram.make_fake_dev_comm(),
                has_gin,
                engram.make_fake_stream(),
            )
            for has_gin in (False, True)
        }
        stream = engram.EngramDeviceTransport._stream()
        reader(view, values_arg, cutlass.Int32(0), stream)
        torch.cuda.current_stream().synchronize()
        dist.barrier(group=device_group)
        # Exercise both scopes and repeated barrier generations. Only the
        # barrier owns reserved signals; no user signal is ever sent or reset.
        for sample, has_gin in enumerate((True, False, True, False), start=1):
            barriers[has_gin](view, stream)
            reader(view, values_arg, cutlass.Int32(sample), stream)
        actual = values.cpu()
        touched = actual.ne(0).nonzero().tolist()
        failures = [None] * size
        dist.all_gather_object(failures, touched, group=device_group)
    finally:
        torch.cuda.current_stream().synchronize()
        comm.destroy()
    # All peers finish communication and release resources before any rank
    # reports a failure. Include the exact sample/context/signal coordinates.
    assert not any(failures), f'Table barrier touched custom GIN signals: {failures}'


@pytest.mark.internal
@pytest.mark.launch_on_gb200
def test_engram_prepare_exchange_rejects_cpu(monkeypatch):
    """Preparation must reject host tensors before initializing communication."""
    pytest.importorskip('nccl.core.device.cute', exc_type=ImportError)
    from megatron.core.ops.engram import EngramDeviceTransport

    transport = EngramDeviceTransport.__new__(EngramDeviceTransport)
    transport.size = 2
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    source, output = torch.empty(2, 7), torch.empty(3, 7)
    splits = torch.zeros(2, 4, dtype=torch.int64)
    with pytest.raises(ValueError, match='CUDA'):
        transport.prepare_exchange(source, output, splits, 2**20)


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize(
    'invalid',
    [
        'source_cpu',
        'output_cpu',
        'splits_cpu',
        'source_rank',
        'source_stride',
        'output_stride',
        'output_dtype',
        'output_width',
        'splits_dtype',
        'splits_shape',
        'splits_stride',
        'overlap',
        'splits_overlap',
    ],
)
def test_engram_prepare_exchange_validates_metadata(device_group, invalid):
    """Invalid fixed-buffer metadata must fail before collective initialization."""
    from megatron.core.ops.engram import EngramDeviceTransport

    transport = EngramDeviceTransport.__new__(EngramDeviceTransport)
    transport.size = 2
    source = torch.empty(8, 7, dtype=torch.uint8, device='cuda')
    output = torch.empty(11, 7, dtype=torch.uint8, device='cuda')
    splits = torch.zeros(2, 4, dtype=torch.int64, device='cuda')
    if invalid == 'source_cpu':
        source = source.cpu()
    elif invalid == 'output_cpu':
        output = output.cpu()
    elif invalid == 'splits_cpu':
        splits = splits.cpu()
    elif invalid == 'source_rank':
        source = source.flatten()
    elif invalid == 'source_stride':
        source = torch.empty(8, 14, dtype=torch.uint8, device='cuda')[:, ::2]
    elif invalid == 'output_stride':
        output = torch.empty(11, 14, dtype=torch.uint8, device='cuda')[:, ::2]
    elif invalid == 'output_dtype':
        output = output.float()
    elif invalid == 'output_width':
        output = torch.empty(11, 8, dtype=torch.uint8, device='cuda')
    elif invalid == 'splits_dtype':
        splits = splits.int()
    elif invalid == 'splits_shape':
        splits = splits[:1]
    elif invalid == 'splits_stride':
        splits = torch.zeros(2, 8, dtype=torch.int64, device='cuda')[:, ::2]
    elif invalid == 'overlap':
        output = source[1:]
    elif invalid == 'splits_overlap':
        output = splits.view(torch.uint8).flatten()[:56].view(8, 7)
    with pytest.raises(ValueError):
        transport.prepare_exchange(source, output, splits, 2**20)


@pytest.mark.internal
@pytest.mark.launch_on_gb200
def test_engram_prepare_exchange_rejects_capture(device_group):
    """Preparation is forbidden in capture without invalidating the CUDA graph."""
    from megatron.core.ops.engram import EngramDeviceTransport

    transport = EngramDeviceTransport.__new__(EngramDeviceTransport)
    source = torch.zeros(2, 7, dtype=torch.uint8, device='cuda')
    output = torch.empty_like(source)
    splits = torch.zeros(2, 4, dtype=torch.int64, device='cuda')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        output.copy_(source)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            output.copy_(source)
            with pytest.raises(RuntimeError, match='outside CUDA Graph capture'):
                transport.prepare_exchange(source, output, splits, 2**20)
        source.fill_(23)
        graph.replay()
        torch.testing.assert_close(output, source, rtol=0, atol=0)
    finally:
        torch.cuda.synchronize()
        graph.reset()


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize('width', [1024, 7])
@pytest.mark.parametrize('remote_only', [False, True])
def test_engram_prepared_exchange_graph_replays(device_group, width, remote_only):
    """Changing GPU descriptors must work across graph replays and both directions."""
    from megatron.core.ops.engram import EngramDeviceTransport

    rank, size = dist.get_rank(device_group), dist.get_world_size(device_group)
    transport = EngramDeviceTransport(device_group)
    transport.channels, transport.max_stripes = min(4, size), 1
    workspace = 4096 * 2 * (size + transport.channels) + size * 32
    graphs = []
    failures = []
    try:
        transport._initialize(torch.device('cuda', torch.cuda.current_device()), workspace)
        lsa = transport.comm.team_lsa
        domains = [None] * size
        dist.all_gather_object(domains, (rank - lsa.rank, lsa.n_ranks), group=device_group)
        # Three full slot rounds, plus tails. Gaps and different leading capacities
        # ensure the kernel follows descriptors rather than a packed-buffer layout.
        slot_rows = transport.slot_bytes // width
        max_rows = 3 * slot_rows + 3
        source_stride, output_stride = max_rows + 3, max_rows + 5
        source_capacity, output_capacity = size * source_stride + 5, size * output_stride + 9
        guard_bytes = 64 if width == 1024 else 65

        def guarded(rows):
            storage = torch.full(
                (2 * guard_bytes + rows * width,), 0xA5, dtype=torch.uint8, device='cuda'
            )
            return storage, storage[guard_bytes:-guard_bytes].view(rows, width)

        source_storage, source = guarded(source_capacity)
        output_storage, output = guarded(output_capacity)
        restored_storage, restored = guarded(source_capacity)
        descriptors = torch.zeros(size, 4, dtype=torch.int64, device='cuda')
        reverse_descriptors = torch.zeros_like(descriptors)
        forward = transport.prepare_exchange(
            source, output, descriptors, workspace, remote_only=remote_only
        )
        backward = transport.prepare_exchange(
            output, restored, reverse_descriptors, workspace, remote_only=remote_only
        )
        warmup = torch.tensor([[peer, 1, peer, 1] for peer in range(size)], dtype=torch.int64)
        descriptors.copy_(warmup)
        reverse_descriptors.copy_(warmup)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Warm actual traffic before capture, including GIN proxy progress.
            forward()
            backward()
        stream.synchronize()
        # Capture zero counts, then change them only during replay. A prepared
        # launch must not freeze a host plan or elide initially empty transfers.
        descriptors.zero_()
        reverse_descriptors.zero_()
        stream.wait_stream(torch.cuda.current_stream())
        for launch in (forward, backward):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                assert launch() is (output if launch is forward else restored)
            graphs.append(graph)
        torch.cuda.current_stream().wait_stream(stream)

        for epoch, pattern in enumerate(
            ('empty', 'mixed_chunks', 'empty_rank', 'hotspot', 'empty', 'mixed_chunks', 'empty')
        ):
            counts = torch.tensor(
                [
                    [(src * 3 + dst * 5) % 4 * slot_rows + (src + dst) % 3 for dst in range(size)]
                    for src in range(size)
                ],
                dtype=torch.int64,
            )
            if pattern == 'empty':
                counts.zero_()
            elif pattern == 'empty_rank':
                counts[0, :] = 0
                counts[:, 0] = 0
            elif pattern == 'hotspot':
                counts.zero_()
                counts[:, 0] = max_rows
            send_starts = [peer * source_stride + 1 + epoch % 2 for peer in range(size)]
            recv_starts = [peer * output_stride + 2 + epoch % 3 for peer in range(size)]
            cpu_descriptors = torch.tensor(
                [
                    [send_starts[peer], counts[rank, peer], recv_starts[peer], counts[peer, rank]]
                    for peer in range(size)
                ],
                dtype=torch.int64,
            )
            descriptors.copy_(cpu_descriptors)
            reverse_descriptors.copy_(cpu_descriptors[:, [2, 3, 0, 1]])
            values = torch.arange(source.numel(), device='cuda').reshape_as(source)
            source.copy_((values + values // width + rank * 31 + epoch * 17).to(torch.uint8))
            source_before = source_storage.clone()
            # The NCCL oracle is deliberately outside capture. local skip masking
            # uses the actual communicator topology, including all-local groups.
            effective = counts.clone()
            if remote_only:
                for src in range(size):
                    for dst in range(size):
                        if domains[src] == domains[dst]:
                            effective[src, dst] = 0
            send, recv = effective[rank].tolist(), effective[:, rank].tolist()
            packed = torch.cat(
                [source[start : start + count] for start, count in zip(send_starts, send)]
            )
            received = source.new_empty((sum(recv), width))
            dist.all_to_all_single(received, packed, recv, send, group=device_group)
            expected_output = torch.full_like(output_storage, 0xA5)
            expected_rows = expected_output[guard_bytes:-guard_bytes].view_as(output)
            offset = 0
            for start, count in zip(recv_starts, recv):
                expected_rows[start : start + count].copy_(received[offset : offset + count])
                offset += count
            expected_restored = torch.full_like(restored_storage, 0xA5)
            expected_rows = expected_restored[guard_bytes:-guard_bytes].view_as(restored)
            for start, count in zip(send_starts, send):
                expected_rows[start : start + count].copy_(source[start : start + count])

            # Reuse the same buffers/graphs to catch stale flags and per-peer
            # epochs after zero rounds, changing chunk counts, and reverse sends.
            for eager in (False, True, False):
                output_storage.fill_(0xA5)
                restored_storage.fill_(0xA5)
                if eager:
                    forward()
                    backward()
                else:
                    graphs[0].replay()
                    graphs[1].replay()
                for name, actual, expected in (
                    ('forward/canaries', output_storage, expected_output),
                    ('reverse/canaries', restored_storage, expected_restored),
                    ('source', source_storage, source_before),
                ):
                    if not torch.equal(actual, expected):
                        failures.append(
                            f'rank={rank} epoch={epoch} pattern={pattern} eager={eager}: {name}'
                        )
        # Report numerical failures only once all ranks have completed all their
        # transfers; one rank raising early would strand peers in their next run.
        all_failures = [None] * size
        dist.all_gather_object(all_failures, failures, group=device_group)
    finally:
        torch.cuda.synchronize()
        for graph in graphs:
            graph.reset()
        transport.close()
    assert not any(all_failures), all_failures


@pytest.mark.internal
@pytest.mark.launch_on_gb200
def test_engram_device_exchange_submits_without_waiting(device_group):
    """Uploading row counts must not wait for the preceding runtime-stream work."""
    from megatron.core.ops.engram import EngramDeviceTransport

    rank, size = dist.get_rank(device_group), dist.get_world_size(device_group)
    transport = EngramDeviceTransport(device_group)
    splits = [3] * size
    counts = torch.full((size, size), 3, dtype=torch.int64)
    plan = SimpleNamespace(peer_counts=counts, max_rows=3 * size)
    data = torch.full((3 * size, 256), rank, device='cuda', dtype=torch.float32)
    expected = torch.arange(size, device='cuda').repeat_interleave(3)[:, None].expand_as(data)
    workspace = 8 * 1024**2
    stream = torch.cuda.Stream()
    try:
        for _ in range(2):
            transport.exchange(data, splits, splits, plan, workspace)
        stream.wait_stream(torch.cuda.current_stream())
        delayed = torch.cuda.Event()
        with torch.cuda.stream(stream):
            torch.cuda._sleep(1_000_000_000)
            delayed.record()
            actual = transport.exchange(data, splits, splits, plan, workspace)
        compute_done = torch.cuda.Event()
        compute_done.record()
        compute_done.synchronize()
        assert not delayed.query(), 'metadata upload blocked the host on the runtime stream'
        stream.synchronize()
        torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=0, atol=0)
    finally:
        stream.synchronize()
        transport.close()


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("stripes", [None, 1, 4, 8, 32])
@pytest.mark.parametrize("channels", [None, 1, 4])
def test_engram_device_exchange_reuses_slots(device_group, stripes, channels):
    """Replay skewed transfers, copy tails and unaligned views without overwrites."""
    from nccl.core import NcclGinType

    from megatron.core.ops.engram import EngramDeviceTransport

    transport = EngramDeviceTransport(device_group)
    if stripes is not None:
        transport.max_stripes = stripes
    rank, size = dist.get_rank(device_group), dist.get_world_size(device_group)
    # Multiple peers per CTA exercise staging reuse across peer boundaries,
    # including a remote transfer followed by a local or empty peer.
    if channels is not None:
        transport.channels = min(channels, size)
    # The budget permits twice as many stripes as requested (up to the default
    # cap), exercising the override while still forcing receive-slot reuse.
    stripe_bound = stripes or 32
    channel_bound = min(channels or 32, size)
    workspace = (4096 * 2 * (size + channel_bound) + size * 32) * stripe_bound * 2
    try:
        for dtype, width, byte_offset in (
            (torch.int64, 2, 0),
            (torch.uint8, 264, 0),
            (torch.bfloat16, 256, 0),
            (torch.float32, 256, 0),
            (torch.uint8, 7, 3),
            (torch.uint8, 1040, 0),
            (torch.uint8, 264, 1),
            (torch.uint8, 1, 1),
        ):
            for pattern in (
                "uneven",
                "mixed_chunks",
                "hotspot",
                "empty_requester",
                "singleton",
                "empty",
                "uneven",
            ):
                splits = [(19 + (rank + peer) % 7) * stripe_bound for peer in range(size)]
                if pattern == "mixed_chunks":
                    capacity = transport.slot_bytes // (width * dtype.itemsize)
                    splits = [
                        ((rank * 3 + peer * 5) % 4 * capacity + (rank + peer) % 3) * stripe_bound
                        for peer in range(size)
                    ]
                if pattern == "hotspot":
                    splits = [(37 + rank) * stripe_bound] + [0] * (size - 1)
                if pattern == "singleton":
                    splits = [int(rank == 0 and peer == size - 1) for peer in range(size)]
                if pattern == "empty" or (pattern == "empty_requester" and rank == 0):
                    splits = [0] * size
                gathered = [None] * size
                dist.all_gather_object(gathered, splits, group=device_group)
                counts = torch.tensor(gathered)
                recv = counts[:, rank].tolist()
                plan = SimpleNamespace(peer_counts=counts, max_rows=int(counts.sum(1).max()))
                reverse = SimpleNamespace(peer_counts=counts.T, max_rows=int(counts.sum(0).max()))
                start = 64 + byte_offset
                data_bytes = sum(splits) * width * dtype.itemsize
                storage = (torch.arange(start + data_bytes + 64, device="cuda") + rank * 17).to(
                    torch.uint8
                )
                data = storage[start : start + data_bytes].view(dtype).view(sum(splits), width)
                expected = data.new_empty((sum(recv), width))
                dist.all_to_all_single(expected, data, recv, splits, group=device_group)
                output_bytes = expected.numel() * dtype.itemsize
                guarded = torch.empty(start + output_bytes + 64, device="cuda", dtype=torch.uint8)
                output = guarded[start : start + output_bytes].view(dtype).view_as(expected)
                for _ in range(3):
                    guarded.fill_(0xA5)
                    actual = transport.exchange(data, recv, splits, plan, workspace, output=output)
                    expected_stripes = stripes
                    if expected_stripes is None:
                        expected_stripes = (
                            min(8, 1 << max(0, (32 // transport.channels).bit_length() - 1))
                            if transport.has_gin
                            else 32
                        )
                    assert transport.stripes == expected_stripes
                    torch.testing.assert_close(
                        actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
                    )
                    assert torch.all(guarded[:start] == 0xA5)
                    assert torch.all(guarded[start + output_bytes :] == 0xA5)
                    restored = transport.exchange(actual, splits, recv, reverse, workspace)
                    torch.testing.assert_close(
                        restored.view(torch.uint8), data.view(torch.uint8), rtol=0, atol=0
                    )
    finally:
        transport.close()


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize('dtype,width', [(torch.float32, 256), (torch.uint8, 7)])
@pytest.mark.parametrize('stripes', [1, 4])
def test_engram_segmented_exchange_matches_concatenation(device_group, dtype, width, stripes):
    """Send independently allocated batches in peer-major order without a dense pack."""
    from megatron.core.ops.engram import EngramDeviceTransport

    rank, size = dist.get_rank(device_group), dist.get_world_size(device_group)
    transport = EngramDeviceTransport(device_group)
    transport.channels, transport.max_stripes = min(4, size), stripes
    workspace = (4096 * 2 * (size + transport.channels) + size * 32) * stripes
    try:
        for pattern in ('uneven', 'empty_segment', 'empty_requester', 'hotspot', 'empty'):
            matrices, sources, splits = [], [], []
            for batch in range(3):
                counts = torch.tensor(
                    [
                        [17 + (src * 3 + dst + batch) % 11 for dst in range(size)]
                        for src in range(size)
                    ]
                )
                if pattern == 'empty_segment' and batch == 1 or pattern == 'empty':
                    counts.zero_()
                elif pattern == 'empty_requester':
                    counts[0].zero_()
                elif pattern == 'hotspot':
                    counts[:, 1:] = 0
                send = counts[rank].tolist()
                # Nonzero offsets exercise scalar fallbacks and null empty views.
                offset = (4 * (batch + 1) + (pattern == 'empty_requester')) * dtype.itemsize
                positions = torch.arange(offset + sum(send) * width * dtype.itemsize, device='cuda')
                storage = (
                    positions + positions // (width * dtype.itemsize) + rank * 31 + batch * 7
                ).to(torch.uint8)
                sources.append(storage[offset:].view(dtype).reshape(sum(send), width))
                matrices.append(counts)
                splits.append(send)
            counts = sum(matrices)
            send, recv = counts[rank].tolist(), counts[:, rank].tolist()
            parts = [source.split(split) for source, split in zip(sources, splits)]
            packed = torch.cat([part[peer] for peer in range(size) for part in parts])
            expected = packed.new_empty((sum(recv), width))
            dist.all_to_all_single(expected, packed, recv, send, group=device_group)
            plan = SimpleNamespace(peer_counts=counts, max_rows=int(counts.sum(1).max()))
            guard = torch.full(
                (expected.numel() * dtype.itemsize + 128,), 0xA5, dtype=torch.uint8, device='cuda'
            )
            output = guard[64:-64].view(dtype).view_as(expected)
            for _ in range(3):
                actual = transport.exchange(
                    tuple(sources), recv, splits, plan, workspace, output=output
                )
                torch.testing.assert_close(
                    actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
                )
                assert torch.all(guard[:64] == 0xA5) and torch.all(guard[-64:] == 0xA5)
    finally:
        transport.close()


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("fp8_bytes", [False, True])
@pytest.mark.parametrize("allocator", ["nccl", "torch"])
@pytest.mark.parametrize('prepared', [False, True])
def test_engram_device_lookup_refreshes_one_shard(device_group, fp8_bytes, allocator, prepared):
    """Read raw data/scales exactly, including offsets into shared allocations."""
    from nccl.core.interop import torch as nccl_torch

    from megatron.core.ops.engram import EngramDeviceTransport

    rank, size = dist.get_rank(device_group), dist.get_world_size(device_group)
    transport = EngramDeviceTransport(device_group)
    width = 256 if fp8_bytes else 6
    row_count = 19
    data, scales = [], []

    def allocate(shape):
        if allocator == "nccl":
            return nccl_torch.empty(shape, dtype=torch.uint8, device="cuda")
        # DLPack gives the view its own storage, whose base is deliberately not
        # 4-KiB aligned. This reproduces allocator suballocations deterministically.
        size = shape[0] * shape[1]
        parent = torch.empty(size + 4096 + rank * 8192, dtype=torch.uint8, device="cuda")
        start = (512 * (rank + 1) - parent.data_ptr()) % 4096 + rank * 8192
        storage = torch.from_dlpack(parent[start : start + size]).view(shape)
        assert storage.storage_offset() == 0
        assert storage.untyped_storage().data_ptr() % 4096 == 512 * (rank + 1) % 4096
        return storage

    for table in range(2):
        # A nonzero storage offset exercises DDP-style parameter views. Different
        # ranks deliberately have different offsets and scale strides.
        storage = allocate((row_count + rank + 1, width))
        view = storage[rank + 1 :]
        view.copy_(
            (torch.arange(view.numel(), device="cuda").view(view.shape) + rank + table * 23).to(
                torch.uint8
            )
        )
        data.append(view)
        if fp8_bytes:
            storage = allocate((row_count + 1, 8 + rank * 4))
            storage.fill_(rank + table + 120)
            scales.append(storage[1:])
    module_key = object()
    try:
        for update in range(4):
            if update == 1:
                for table in data:
                    table.add_(1)
            if update == 2 and rank == 0:
                replacement = allocate(data[0].shape)
                replacement.copy_(data[0] + 2)
                data[0] = replacement
            counts = torch.tensor(
                [[3 + (src + dst + update) % 3 for dst in range(size)] for src in range(size)]
            )
            if update == 1:
                # Reuse the compiled executable with singleton/empty requests.
                counts.zero_()
                counts[0, -1] = 1
            elif update == 3:
                # Empty peer intervals must not shift lookup ownership. Keep an
                # interior zero when possible, as well as trailing empty peers.
                counts.zero_()
                counts[:, 0] = 2
                if size > 2:
                    counts[:, 2] = 3
            send, recv = counts[rank].tolist(), counts[:, rank].tolist()
            plans = (
                SimpleNamespace(peer_counts=counts, max_rows=int(counts.sum(1).max())),
                SimpleNamespace(peer_counts=counts.T, max_rows=int(counts.sum(0).max())),
            )
            ids = torch.arange(sum(send), device="cuda")
            requests = torch.stack((ids % 2, ids % row_count), dim=1)
            all_data, all_scales = [None] * size, [None] * size
            dist.all_gather_object(all_data, [tensor.cpu() for tensor in data], group=device_group)
            dist.all_gather_object(
                all_scales, [tensor.cpu() for tensor in scales], group=device_group
            )
            expected = []
            for index, peer in enumerate(
                torch.repeat_interleave(torch.arange(size), torch.tensor(send))
            ):
                table, row = requests[index].tolist()
                parts = [all_data[peer][table][row]]
                if scales:
                    parts.append(all_scales[peer][table][row, :8])
                expected.append(torch.cat(parts))
            registration = None
            if prepared:
                transport._initialize(requests.device, 2**20)
                registration = transport._register_tables_batch([(module_key, data, scales)])[0]
            actual = transport.lookup(
                module_key,
                data,
                scales,
                requests,
                send,
                recv,
                plans,
                2**20,
                registration=registration,
            )
            reference = (
                torch.stack(expected)
                if expected
                else torch.empty((0, width + (8 if fp8_bytes else 0)), dtype=torch.uint8)
            )
            torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
    finally:
        transport.close()


@pytest.fixture
def multi_lsa_transport(device_group):
    """Require both direct peer readers and cross-domain owner packing."""
    from megatron.core.ops.engram import EngramDeviceTransport

    transport = EngramDeviceTransport(device_group)
    try:
        transport._initialize(torch.device('cuda', torch.cuda.current_device()), 2**20)
        lsa = transport.comm.team_lsa
        local_domain = (transport.rank - lsa.rank, lsa.n_ranks)
        topology = [None] * transport.size
        dist.all_gather_object(topology, local_domain, group=device_group)
        domains = sorted(set(topology))
        if len(domains) < 2 or any(size < 2 for _, size in domains):
            pytest.skip('Requires at least two LSA domains with at least two GPUs per domain')
        assert all(start <= rank < start + size for rank, (start, size) in enumerate(topology))
        yield transport, domains
    finally:
        transport.close()


def _engram_delayed_lookup_case(transport, domains, pattern, cached_owner):
    """Prepare routes/windows before any intentionally unordered table updates."""
    from nccl.core.interop import torch as nccl_torch

    rank, size = transport.rank, transport.size
    counts = torch.zeros(size, size, dtype=torch.int64)
    for domain, (start, local_size) in enumerate(domains):
        remote_start, remote_size = domains[(domain + 1) % len(domains)]
        for local_rank in range(local_size):
            source = start + local_rank
            if pattern == 'local_only':
                counts[source, start + (local_rank + 1) % local_size] = 3 + source % 3
            elif pattern == 'cross_only':
                counts[source, remote_start + local_rank % remote_size] = 3 + source % 3
            elif pattern == 'empty_shard' and local_rank == 0:
                # Rank 0 in each domain only requests; rank 1 only owns rows.
                counts[source, start + 1] = 3
                counts[source, remote_start + 1] = 5
    assert pattern in ('zero', 'local_only', 'cross_only', 'empty_shard')
    send, recv = counts[rank].tolist(), counts[:, rank].tolist()
    plans = [
        SimpleNamespace(peer_counts=matrix, max_rows=int(matrix.sum(1).max()))
        for matrix in (counts, counts.T.contiguous())
    ]
    row_count, width = 17, 256
    request_rows = [
        ((rank + peer + row) % 2, (rank * 3 + peer + row * 5) % row_count)
        for peer, count in enumerate(send)
        for row in range(count)
    ]
    requests_cpu = torch.tensor(request_rows, dtype=torch.int64).reshape(-1, 2)
    requests = requests_cpu.cuda()
    owners = torch.tensor(
        [peer for peer, count in enumerate(send) for _ in range(count)], dtype=torch.int64
    )
    data = [
        nccl_torch.empty((row_count, width), dtype=torch.uint8, device='cuda').zero_()
        for _ in range(2)
    ]
    scales = [
        nccl_torch.empty((row_count, width // 32), dtype=torch.uint8, device='cuda').zero_()
        for _ in range(2)
    ]
    key = object()
    registration = transport._register_tables_batch([(key, data, scales)])[0]
    owner_requests = (
        transport.exchange(requests, recv, send, plans[0], 2**20, remote_only=True)
        if cached_owner
        else None
    )

    def lookup(*, table_read_token=None):
        token_arguments = {} if table_read_token is None else {'table_read_token': table_read_token}
        return transport.lookup(
            key,
            data,
            scales,
            requests,
            send,
            recv,
            plans,
            2**20,
            registration=registration,
            owner_requests=owner_requests,
            **token_arguments,
        )

    def register():
        nonlocal registration
        registration = transport._register_tables_batch([(key, data, scales)])[0]
        return registration

    # Remove compilation, descriptor uploads and registration from the delayed
    # region. Standalone still exchanges IDs on every lookup.
    lookup()
    torch.cuda.synchronize()
    return SimpleNamespace(
        key=key,
        data=data,
        scales=scales,
        requests=requests_cpu,
        owners=owners,
        lookup=lookup,
        register=register,
    )


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize('cached_owner', [False, True])
@pytest.mark.parametrize('pattern', ['zero', 'local_only', 'cross_only', 'empty_shard'])
def test_engram_table_read_epoch_delayed_lifetime(
    multi_lsa_transport, monkeypatch, cached_owner, pattern
):
    """One publish/release protects repeated reads and same-storage version changes."""
    transport, domains = multi_lsa_transport
    assert callable(getattr(transport, 'begin_table_reads', None)) and callable(
        getattr(transport, 'end_table_reads', None)
    ), 'table read epochs are unavailable'
    case = _engram_delayed_lookup_case(transport, domains, pattern, cached_owner)
    pointers = [tensor.data_ptr() for tensor in (*case.data, *case.scales)]
    versions = []
    for epoch in (1, 2, 3):
        data, scales = [], []
        for table in range(2):
            data.append(
                (
                    (
                        torch.arange(17 * 256).reshape(17, 256)
                        + transport.rank * 13
                        + table * 29
                        + epoch * 61
                    )
                    % 251
                ).to(dtype=torch.uint8, device='cuda')
            )
            scales.append(
                (
                    (
                        torch.arange(17 * 8).reshape(17, 8)
                        + transport.rank * 17
                        + table * 37
                        + epoch * 43
                        + 101
                    )
                    % 251
                ).to(dtype=torch.uint8, device='cuda')
            )
        table_ids, rows = case.requests.unbind(dim=1)
        expected_data = (
            rows[:, None] * 256
            + torch.arange(256)
            + case.owners[:, None] * 13
            + table_ids[:, None] * 29
            + epoch * 61
        ) % 251
        expected_scales = (
            rows[:, None] * 8
            + torch.arange(8)
            + case.owners[:, None] * 17
            + table_ids[:, None] * 37
            + epoch * 43
            + 101
        ) % 251
        expected = torch.cat((expected_data, expected_scales), dim=1).to(torch.uint8)
        versions.append((data, scales, expected))
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    torch.cuda.synchronize()

    barrier = transport.barrier
    calls = []

    def counted_barrier(*args, **kwargs):
        calls.append(kwargs.get('local_only', False))
        return barrier(*args, **kwargs)

    monkeypatch.setattr(transport, 'barrier', counted_barrier)
    observed, epoch_counts = [], []
    previous = None
    try:
        for epoch, (data, scales, expected) in enumerate(versions, 1):
            caller = streams[(epoch - 1) % len(streams)]
            if previous is not None:
                caller.wait_stream(previous)
            previous = caller
            with torch.cuda.stream(caller):
                if epoch == 1 and transport.comm.team_lsa.rank == 0:
                    # The neighboring requester must wait for these owner writes.
                    torch.cuda._sleep(200_000_000)
                for target, source in zip((*case.data, *case.scales), (*data, *scales)):
                    target.copy_(source)
                start = len(calls)
                token = transport.begin_table_reads([case.key])
                counts = [len(calls) - start]
                for repeat in range(3):
                    if epoch == 2 and repeat == 2 and transport.comm.team_lsa.rank == 1:
                        # Only the final read is delayed; previous reads must not
                        # let the owner retire this version and poison it early.
                        torch.cuda._sleep(200_000_000)
                    actual = case.lookup(table_read_token=token)
                    observed.append((actual, expected))
                    counts.append(len(calls) - start)
                transport.end_table_reads()
                counts.append(len(calls) - start)
                transport.end_table_reads()
                counts.append(len(calls) - start)
                for tensor in (*case.data, *case.scales):
                    tensor.fill_(255)
                epoch_counts.append(counts)
    finally:
        if previous is not None:
            with torch.cuda.stream(previous):
                transport.end_table_reads()
            torch.cuda.current_stream().wait_stream(previous)
        monkeypatch.setattr(transport, 'barrier', barrier)
    # No host synchronization/reference collective between write, begin, reads,
    # end and poison. Snapshot results only after every rank has queued all work.
    observed = [(actual.cpu(), expected) for actual, expected in observed]
    dist.barrier(group=transport.group)
    assert epoch_counts == [[1, 1, 1, 1, 2, 2]] * 3, epoch_counts
    assert calls == [True] * 6
    assert [tensor.data_ptr() for tensor in (*case.data, *case.scales)] == pointers
    for actual, expected in observed:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize('cached_owner', [False, True])
def test_engram_table_read_epoch_tokens_and_fallback(
    multi_lsa_transport, monkeypatch, cached_owner
):
    """Expired/wrong-table tokens cannot bypass fences; unmanaged lookups retain them."""
    transport, domains = multi_lsa_transport
    assert callable(getattr(transport, 'begin_table_reads', None)) and callable(
        getattr(transport, 'end_table_reads', None)
    ), 'table read epochs are unavailable'
    first = _engram_delayed_lookup_case(transport, domains, 'local_only', cached_owner)
    second = _engram_delayed_lookup_case(transport, domains, 'local_only', cached_owner)
    replacement_data, replacement_scales = list(first.data), list(first.scales)
    if transport.rank == 0:
        replacement_data[0] = first.data[0].clone().fill_(17)
        replacement_scales[0] = first.scales[0].clone().fill_(29)
    expected = torch.zeros((first.requests.shape[0], 264), dtype=torch.uint8)
    replaced_rows = (first.owners == 0) & (first.requests[:, 0] == 0)
    expected[replaced_rows, :256] = 17
    expected[replaced_rows, 256:] = 29
    barrier = transport.barrier
    calls = []

    def counted_barrier(*args, **kwargs):
        calls.append(kwargs.get('local_only', False))
        return barrier(*args, **kwargs)

    def rejected(case, token):
        try:
            case.lookup(table_read_token=token)
        except RuntimeError as error:
            return str(error)
        return None

    monkeypatch.setattr(transport, 'barrier', counted_barrier)
    errors, counts, observed = [], [], []
    try:
        old_token = transport.begin_table_reads([first.key])
        actual = first.lookup(table_read_token=old_token)
        observed.append((actual, torch.zeros_like(expected)))
        errors.append(rejected(second, old_token))
        # Each replacement is local to one owner, but every rank must reject it
        # before closing a window still held by the active table read scope.
        for data, scales in ((replacement_data, first.scales), (first.data, replacement_scales)):
            try:
                transport._register_tables_batch([(first.key, data, scales)])
            except RuntimeError as error:
                errors.append(str(error))
            else:
                errors.append(None)
        counts.append(len(calls))
        actual = second.lookup()
        observed.append((actual, torch.zeros_like(expected)))
        counts.append(len(calls))
        transport.end_table_reads()
        transport.end_table_reads()
        errors.append(rejected(first, old_token))
        counts.append(len(calls))
        first.data[:], first.scales[:] = replacement_data, replacement_scales
        first.register()
        token = transport.begin_table_reads([first.key])
        errors.append(rejected(first, old_token))
        observed.append((first.lookup(table_read_token=token), expected))
        counts.append(len(calls))
        transport.end_table_reads()
        transport.end_table_reads()
        observed.append((first.lookup(), expected))
        counts.append(len(calls))
    finally:
        transport.end_table_reads()
        monkeypatch.setattr(transport, 'barrier', barrier)
    observed = [(actual.cpu(), expected) for actual, expected in observed]
    dist.barrier(group=transport.group)
    assert all(error is not None for error in errors), errors
    assert counts == [1, 3, 4, 6, 9], counts
    assert calls == [True] * 4 + [False] + [True] * 4
    for actual, expected in observed:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize('cached_owner', [False, True])
@pytest.mark.parametrize('pattern', ['zero', 'local_only', 'cross_only', 'empty_shard'])
def test_engram_lookup_delayed_table_lifetime(
    multi_lsa_transport, monkeypatch, cached_owner, pattern
):
    """Publish writes and release peer reads before immediate data/scale reuse."""
    transport, domains = multi_lsa_transport
    case = _engram_delayed_lookup_case(transport, domains, pattern, cached_owner)
    versions = []
    for epoch in (1, 2):
        data, scales = [], []
        for table in range(2):
            data.append(
                (
                    (
                        torch.arange(17 * 256).reshape(17, 256)
                        + transport.rank * 13
                        + table * 29
                        + epoch * 61
                    )
                    % 251
                ).to(dtype=torch.uint8, device='cuda')
            )
            scales.append(
                (
                    (
                        torch.arange(17 * 8).reshape(17, 8)
                        + transport.rank * 17
                        + table * 37
                        + epoch * 43
                        + 101
                    )
                    % 251
                ).to(dtype=torch.uint8, device='cuda')
            )
        table_ids, rows = case.requests.unbind(dim=1)
        expected_data = (
            rows[:, None] * 256
            + torch.arange(256)
            + case.owners[:, None] * 13
            + table_ids[:, None] * 29
            + epoch * 61
        ) % 251
        expected_scales = (
            rows[:, None] * 8
            + torch.arange(8)
            + case.owners[:, None] * 17
            + table_ids[:, None] * 37
            + epoch * 43
            + 101
        ) % 251
        expected = torch.cat((expected_data, expected_scales), dim=1).to(torch.uint8)
        versions.append((data, scales, expected))
    torch.cuda.synchronize()

    barrier = transport.barrier
    calls = 0
    delay_readers = False

    def delay_reader(*args, **kwargs):
        nonlocal calls
        barrier(*args, **kwargs)
        calls += 1
        if delay_readers and calls == 1 and transport.comm.team_lsa.rank == 1:
            # Delay a reader after publish. Its owner must not overwrite table
            # bytes/scales until this reader reaches the release boundary.
            torch.cuda._sleep(200_000_000)

    monkeypatch.setattr(transport, 'barrier', delay_reader)
    observed = []
    try:
        for epoch, (data, scales, expected) in enumerate(versions):
            calls = 0
            # Exercise publish and release separately: delaying the reader in
            # the publish case could accidentally hide an unpublished write.
            delay_readers = epoch == 1
            if not delay_readers and transport.comm.team_lsa.rank == 0:
                # The neighbor must see this update even when it arrives first.
                torch.cuda._sleep(200_000_000)
            for target, source in zip((*case.data, *case.scales), (*data, *scales)):
                target.copy_(source)
            actual = case.lookup()
            for tensor in (*case.data, *case.scales):
                tensor.fill_(255)
            # No reference collective or host synchronization occurs between the
            # delayed write, lookup and poison. Expected bytes are analytic.
            observed.append((actual.cpu(), expected))
    finally:
        monkeypatch.setattr(transport, 'barrier', barrier)
    # Complete every lookup before raising, so peers cannot be left in the next
    # epoch's transport while a failing rank enters collective fixture teardown.
    for actual, expected in observed:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.internal
@pytest.mark.launch_on_gb200
def test_engram_lookup_local_domain_finishes_without_remote_arrival(multi_lsa_transport):
    """A local-only ticket completes before another LSA domain enters lookup."""
    transport, domains = multi_lsa_transport
    case = _engram_delayed_lookup_case(transport, domains, 'local_only', cached_owner=True)
    start, local_size = domains[0]
    active = start <= transport.rank < start + local_size
    store = dist.PrefixStore(
        'engram_lookup_local_domain_scope/', dist.distributed_c10d._get_default_store()
    )
    keys = [f'finished_{rank}' for rank in range(start, start + local_size)]
    # All lifecycle work is complete before withholding remote-domain arrival.
    dist.barrier(group=transport.group)
    torch.cuda.synchronize()
    completed, released = False, True
    if active:
        actual = case.lookup()
        done = torch.cuda.Event()
        done.record()
        deadline = time.monotonic() + 5
        while not done.query() and time.monotonic() < deadline:
            time.sleep(0.001)
        completed = done.query()
        # Always release withheld ranks, including on the old-code failure. Do
        # not raise until every rank has finished its GPU work.
        store.set(f'finished_{transport.rank}', str(int(completed)))
    else:
        deadline = time.monotonic() + 15
        while not store.check(keys) and time.monotonic() < deadline:
            time.sleep(0.001)
        released = store.check(keys)
        actual = case.lookup()
    torch.cuda.synchronize()
    outcomes = [None] * transport.size
    dist.all_gather_object(outcomes, (active, completed, released), group=transport.group)
    assert all(
        released for _, _, released in outcomes
    ), 'Timed out waiting for active-domain reports'
    assert all(
        completed for active, completed, _ in outcomes if active
    ), f'lookup waited for a remote LSA domain: {outcomes}'
    torch.testing.assert_close(actual, torch.zeros_like(actual), rtol=0, atol=0)
    local_domain = (transport.rank - transport.comm.team_lsa.rank, transport.comm.team_lsa.n_ranks)
    for _ in range(domains.index(local_domain) + 1):
        transport.barrier(local_only=True)
    # Unequal local epochs must not change the following global lifecycle barrier.
    transport.barrier()
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton row accumulation needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("width", [3, 32, 256])
def test_engram_row_accumulation_matches_fp64(dtype, width):
    generator = torch.Generator().manual_seed(171)
    # Include a segment larger than a CTA tile and segments crossing tile boundaries.
    rows = torch.randint(0, 11, (317,), generator=generator)
    gradients = torch.randn(317, width, generator=generator).to(dtype)
    initial = torch.randn(15, width, generator=generator).to(dtype)
    expected = initial.double()
    expected.index_add_(0, rows, gradients.double())
    target = initial.cuda()
    # Test non-contiguous row IDs and gradient row strides, as in a received packet.
    ids = torch.stack((rows, rows), dim=1).cuda()[:, 1]
    packet = torch.zeros(317, width + 4, dtype=dtype, device="cuda")
    packet[:, :width].copy_(gradients)
    values = packet[:, :width]
    embedding_impl._accumulate_embedding_rows(target, ids, values)
    torch.testing.assert_close(target.cpu(), expected.to(dtype), rtol=2e-5, atol=2e-5)
    replay = initial.cuda()
    embedding_impl._accumulate_embedding_rows(replay, ids, values)
    assert torch.equal(target, replay)
    assert torch.equal(target[11:].cpu(), initial[11:])


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize('prepared', [False, True])
def test_engram_prepared_splits_reused_across_streams(device_group, prepared):
    """Reusing a route after dropping its producer must preserve bytes on a new stream."""
    from megatron.core.ops.engram import EngramDeviceTransport

    rank, size = dist.get_rank(device_group), dist.get_world_size(device_group)
    transport = EngramDeviceTransport(device_group)
    counts = torch.tensor([[1 + (s + d) % 3 for d in range(size)] for s in range(size)])
    send, recv = counts[rank].tolist(), counts[:, rank].tolist()
    plan = embedding_impl._EngramRowExchangePlan(int(counts.sum(1).max()), counts)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    source = torch.full((sum(send), 16), rank, dtype=torch.float32, device='cuda')
    expected = (
        torch.repeat_interleave(
            torch.arange(size, device='cuda'), torch.tensor(recv, device='cuda')
        )[:, None]
        .expand(-1, 16)
        .float()
    )
    try:
        producer.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(producer):
            if prepared:
                send_counts = torch.tensor(send, device='cuda')
                recv_counts = torch.tensor(recv, device='cuda')
                plan.device_splits = torch.stack(
                    (
                        send_counts.cumsum(0) - send_counts,
                        send_counts,
                        recv_counts.cumsum(0) - recv_counts,
                        recv_counts,
                    ),
                    dim=1,
                )
            prepared_descriptor = plan.device_splits
            first = transport.exchange(source, recv, send, plan, 2**20)
            descriptor = plan.device_splits
            if prepared:
                assert descriptor is prepared_descriptor
            del prepared_descriptor
        assert descriptor is not None
        with torch.cuda.stream(consumer):
            consumer.wait_stream(producer)
            second = transport.exchange(source + 5, recv, send, plan, 2**20)
            assert plan.device_splits is descriptor
            del plan, descriptor
        torch.cuda.current_stream().wait_stream(consumer)
        torch.testing.assert_close(first, expected, rtol=0, atol=0)
        torch.testing.assert_close(second, expected + 5, rtol=0, atol=0)
    finally:
        transport.close()


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize('dtype,width', [(torch.float32, 256), (torch.uint8, 264)])
def test_engram_registered_buffer_direct_source_exchange(device_group, dtype, width):
    """Registered buffers and sub-slices exchange bit-identically in eager and graph replay."""
    from megatron.core.ops.engram import EngramDeviceTransport

    rank, size = dist.get_rank(device_group), dist.get_world_size(device_group)
    transport = EngramDeviceTransport(device_group)
    transport.channels, transport.max_stripes = min(4, size), 1
    workspace = 4096 * 2 * (size + transport.channels) + size * 32
    graph = torch.cuda.CUDAGraph()
    buf = None
    try:
        device = torch.device('cuda', torch.cuda.current_device())
        row_bytes = width * dtype.itemsize
        max_rows = size * 13
        offset_bytes = 512
        buf = transport.allocate_registered_buffer(
            offset_bytes + max_rows * row_bytes, device, workspace
        )
        source = (
            buf[offset_bytes : offset_bytes + max_rows * row_bytes]
            .view(dtype)
            .view(max_rows, width)
        )
        output = torch.empty_like(source)
        splits = torch.zeros(size, 4, dtype=torch.int64, device=device)
        launch = transport.prepare_exchange(source, output, splits, workspace)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch()
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        for epoch in range(4):
            counts = torch.tensor(
                [[(src + dst + epoch) % 7 + 1 for dst in range(size)] for src in range(size)],
                dtype=torch.int64,
            )
            if epoch == 2:
                counts.zero_()
            send, recv = counts[rank].tolist(), counts[:, rank].tolist()
            send_starts = [sum(send[:p]) for p in range(size)]
            recv_starts = [sum(recv[:p]) for p in range(size)]
            splits.copy_(
                torch.tensor(
                    [[send_starts[p], send[p], recv_starts[p], recv[p]] for p in range(size)],
                    dtype=torch.int64,
                )
            )
            raw = (
                torch.arange(source.numel() * dtype.itemsize, device=device) + rank * 19 + epoch * 7
            ).to(torch.uint8)
            source.view(torch.uint8).reshape(-1).copy_(raw)
            expected = torch.empty((sum(recv), width), dtype=dtype, device=device)
            dist.all_to_all_single(expected, source[: sum(send)], recv, send, group=device_group)
            plan = SimpleNamespace(peer_counts=counts, max_rows=int(counts.sum(1).max()))
            eager_out = transport.exchange(source[: sum(send)], recv, send, plan, workspace)
            torch.testing.assert_close(
                eager_out.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
            )
            output.zero_()
            graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
            torch.testing.assert_close(
                output[: sum(recv)].view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
            )
    finally:
        torch.cuda.synchronize()
        graph.reset()
        if buf is not None:
            transport.release_registered_buffer(buf)
        transport.close()
