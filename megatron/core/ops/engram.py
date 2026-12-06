# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CuTe/NCCL device kernels for bounded Engram row communication.

Imported only when selecting the ``symmetric`` backend. NCCL4Py owns the
communicator and registered windows; no CUDA C++ extension is built here.
All calls use the caller's current stream, serialized by EngramRuntime.
"""

import math

import cutlass
import cutlass.cute as cute
import nccl.core as nccl
import nccl.core.device.cute as nc
import torch
from cuda.bindings import driver as cuda
from cuda.core import Buffer
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack, make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op
from nccl.core.device.cute.runtime import make_fake_dev_comm, make_fake_window
from nccl.core.interop import torch as nccl_torch
from packaging.version import Version


def _rows_tensor(tensor):
    # Unique row counts change every microbatch. Keep them out of CuTe's JIT
    # specialization key. Flatten first: DLPack normalizes singleton/empty row
    # strides, which cannot reliably describe a dynamic compact matrix layout.
    return from_dlpack(tensor.reshape(-1)).mark_layout_dynamic(leading_dim=0)


@dsl_user_op
def _load_acquire(address, *, loc=None, ip=None):
    return cutlass.Int64(
        llvm.inline_asm(
            cutlass.Int64.mlir_type,
            [cutlass.Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.acquire.sys.global.u64 $0, [$1];",
            "=l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _signal_release(address, *, loc=None, ip=None):
    # One writer per peer/slot. Atomic increment also avoids publishing a stale
    # epoch when a different invocation reuses the same receive slot.
    return cutlass.Int64(
        llvm.inline_asm(
            cutlass.Int64.mlir_type,
            [cutlass.Int64(address).ir_value(loc=loc, ip=ip)],
            "atom.release.sys.global.add.u64 $0, [$1], 1;",
            "=l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _wait_lsa(window: nc.Window, index, least, flags_offset):
    tid, _, _ = cute.arch.thread_idx()
    if tid == 0:
        pointer = cute.make_ptr(cutlass.Int64, window.local_pointer(flags_offset + index * 8))
        value = _load_acquire(pointer.toint())
        while value < least:
            value = _load_acquire(pointer.toint())
    cute.arch.sync_threads()


@cute.jit
def _signal_lsa(window: nc.Window, peer, index, flags_offset):
    # The release is by thread 0, after it joins every payload writer in the CTA.
    cute.arch.sync_threads()
    tid, _, _ = cute.arch.thread_idx()
    if tid == 0:
        pointer = cute.make_ptr(cutlass.Int64, window.lsa_pointer(flags_offset + index * 8, peer))
        _signal_release(pointer.toint())
    cute.arch.sync_threads()


@cute.jit
def _copy_words_scalar(src, dst, count):
    tid, _, _ = cute.arch.thread_idx()
    # Issue independent loads before their stores so one CTA can keep more
    # memory requests in flight. Scalar accesses also support unaligned byte
    # payloads; every lane in the final batch is predicated independently.
    values = cute.make_rmem_tensor(cute.make_layout(8), src.element_type)
    values.fill(0)
    for start in range(tid, count, 128 * 8):
        for offset in cutlass.range_constexpr(8):
            index = start + offset * 128
            if index < count:
                values[offset] = src[index]
        for offset in cutlass.range_constexpr(8):
            index = start + offset * 128
            if index < count:
                dst[index] = values[offset]


@cute.jit
def _copy_words_vector(src, dst, count):
    # Full tiles have no per-vector bounds branch or loop-carried tail values.
    tid, _, _ = cute.arch.thread_idx()
    vectors = 8
    tile_words = 128 * 4 * vectors
    full_words = count // tile_words * tile_words
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), src.element_type, num_bits_per_copy=128
    )
    values = cute.make_rmem_tensor(cute.make_layout((4, vectors)), src.element_type)
    for base in range(0, full_words, tile_words):
        for offset in cutlass.range_constexpr(vectors):
            index = base + tid * 4 + offset * 128 * 4
            pointer = cute.make_ptr(
                src.element_type,
                (src.iterator + index).toint(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            cute.copy(atom, cute.make_tensor(pointer, cute.make_layout(4)), values[None, offset])
        for offset in cutlass.range_constexpr(vectors):
            index = base + tid * 4 + offset * 128 * 4
            pointer = cute.make_ptr(
                dst.element_type,
                (dst.iterator + index).toint(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            cute.copy(atom, values[None, offset], cute.make_tensor(pointer, cute.make_layout(4)))
    tail = cute.make_rmem_tensor(cute.make_layout(4), src.element_type)
    for index in range(full_words + tid * 4, count, 128 * 4):
        source_pointer = cute.make_ptr(
            src.element_type,
            (src.iterator + index).toint(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        destination_pointer = cute.make_ptr(
            dst.element_type,
            (dst.iterator + index).toint(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        cute.copy(atom, cute.make_tensor(source_pointer, cute.make_layout(4)), tail)
        cute.copy(atom, tail, cute.make_tensor(destination_pointer, cute.make_layout(4)))


@cute.jit
def _copy_words_vector64(src, dst, count):
    # Full 64-bit tiles vectorize 8-byte-aligned payloads (such as 264-byte MXFP8 rows).
    tid, _, _ = cute.arch.thread_idx()
    vectors = 8
    tile_words = 128 * 2 * vectors
    full_words = count // tile_words * tile_words
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), src.element_type, num_bits_per_copy=64)
    values = cute.make_rmem_tensor(cute.make_layout((2, vectors)), src.element_type)
    for base in range(0, full_words, tile_words):
        for offset in cutlass.range_constexpr(vectors):
            index = base + tid * 2 + offset * 128 * 2
            pointer = cute.make_ptr(
                src.element_type,
                (src.iterator + index).toint(),
                cute.AddressSpace.gmem,
                assumed_align=8,
            )
            cute.copy(atom, cute.make_tensor(pointer, cute.make_layout(2)), values[None, offset])
        for offset in cutlass.range_constexpr(vectors):
            index = base + tid * 2 + offset * 128 * 2
            pointer = cute.make_ptr(
                dst.element_type,
                (dst.iterator + index).toint(),
                cute.AddressSpace.gmem,
                assumed_align=8,
            )
            cute.copy(atom, values[None, offset], cute.make_tensor(pointer, cute.make_layout(2)))
    tail = cute.make_rmem_tensor(cute.make_layout(2), src.element_type)
    for index in range(full_words + tid * 2, count, 128 * 2):
        source_pointer = cute.make_ptr(
            src.element_type,
            (src.iterator + index).toint(),
            cute.AddressSpace.gmem,
            assumed_align=8,
        )
        destination_pointer = cute.make_ptr(
            dst.element_type,
            (dst.iterator + index).toint(),
            cute.AddressSpace.gmem,
            assumed_align=8,
        )
        cute.copy(atom, cute.make_tensor(source_pointer, cute.make_layout(2)), tail)
        cute.copy(atom, tail, cute.make_tensor(destination_pointer, cute.make_layout(2)))


@cute.jit
def _copy_words(src, dst, count, row_words):
    if cutlass.const_expr(src.element_type.width == 32):
        tid, _, _ = cute.arch.thread_idx()
        aligned16 = ((src.iterator.toint() & 15) == 0) & ((dst.iterator.toint() & 15) == 0)
        aligned8 = ((src.iterator.toint() & 7) == 0) & ((dst.iterator.toint() & 7) == 0)
        if aligned16:
            vec = (count // 4) * 4
            if vec > 0:
                _copy_words_vector(src, dst, vec)
            if cutlass.Int64(tid) < count - vec:
                dst[vec + tid] = src[vec + tid]
        elif aligned8:
            vec = (count // 2) * 2
            if vec > 0:
                _copy_words_vector64(src, dst, vec)
            if (tid == 0) & (vec < count):
                dst[vec] = src[vec]
        else:
            _copy_words_scalar(src, dst, count)
    else:
        _copy_words_scalar(src, dst, count)


@cute.jit
def _copy_source(
    source, destination, segments, peer, begin, rows, row_words, segment_count: cutlass.Constexpr
):
    """Copy a virtual peer-major range straight from its original allocations."""
    if cutlass.const_expr(segment_count > 0):
        for segment in range(segment_count):
            address = segments[peer, segment, 0]
            start = segments[peer, segment, 1]
            stop = start + segments[peer, segment, 2]
            left, right = max(begin, start), min(begin + rows, stop)
            if left < right:
                count = (right - left) * row_words
                src = cute.make_tensor(
                    cute.make_ptr(source.element_type, address) + (left - start) * row_words,
                    cute.make_layout(count),
                )
                dst = cute.make_tensor(
                    destination.iterator + (left - begin) * row_words, cute.make_layout(count)
                )
                _copy_words(src, dst, count, row_words)
    else:
        src = cute.make_tensor(source.iterator + begin * row_words, source.layout)
        _copy_words(src, destination, rows * row_words, row_words)


@cute.kernel
def _exchange_kernel(
    comm: nc.DevComm,
    window: nc.Window,
    src_window: nc.Window,
    source: cute.Tensor,
    destination: cute.Tensor,
    splits: cute.Tensor,
    segments: cute.Tensor,
    sequence: cute.Tensor,
    slot_bytes: cutlass.Int64,
    flags_offset: cutlass.Int64,
    src_offset_bytes: cutlass.Int64,
    row_words: cutlass.Int64,
    segment_count: cutlass.Constexpr,
    channels: cutlass.Constexpr,
    stripes: cutlass.Constexpr,
    has_gin: cutlass.Constexpr,
    remote_only: cutlass.Constexpr,
    direct_source: cutlass.Constexpr,
):
    """A ring schedule with two receive slots per sender and GPU-side credits.

    Each peer transfer is split into independent stripes, with one CTA and two
    credit-controlled slots per stripe. Per-(peer, stripe) slot cursors advance
    across consecutive exchanges so single-chunk exchanges overlap receiver ACKs
    with subsequent work instead of draining ACKs at the end of every exchange.
    When ``direct_source`` is enabled (registered source window, unsegmented),
    GIN puts read straight from ``source`` without a sender staging copy.
    """
    block, _, _ = cute.arch.block_idx()
    channel, stripe = block // stripes, block % stripes
    tid, _, _ = cute.arch.thread_idx()
    team, lsa = comm.team_world, comm.team_lsa
    # NCCL's default LSA team has stride one. Translate world ranks using its
    # origin and check both bounds; rank translation alone is not membership.
    lsa_start = team.rank - lsa.rank
    coop = nc.cta()
    if cutlass.const_expr(has_gin):
        gin = comm.gin(nc.GinBackendMask.ALL, 0)
    word_bytes = source.element_type.width // 8
    capacity = slot_bytes // (row_words * word_bytes)
    for offset in range(channel, team.nRanks, channels):
        send_peer = (team.rank + offset) % team.nRanks
        recv_peer = (team.rank + team.nRanks - offset) % team.nRanks
        send_lsa = send_peer - lsa_start
        recv_lsa = recv_peer - lsa_start
        send_local = (send_lsa >= 0) & (send_lsa < lsa.nRanks)
        recv_local = (recv_lsa >= 0) & (recv_lsa < lsa.nRanks)
        send_begin, send_count = splits[send_peer, 0], splits[send_peer, 1]
        recv_begin, recv_count = splits[recv_peer, 2], splits[recv_peer, 3]
        if cutlass.const_expr(remote_only):
            if send_local:
                send_count = cutlass.Int64(0)
            if recv_local:
                recv_count = cutlass.Int64(0)
        send_start = send_count * stripe // stripes
        recv_start = recv_count * stripe // stripes
        send_begin += send_start
        recv_begin += recv_start
        send_count = send_count * (stripe + 1) // stripes - send_start
        recv_count = recv_count * (stripe + 1) // stripes - recv_start
        if offset == 0:
            _copy_source(
                source,
                cute.make_tensor(destination.iterator + recv_begin * row_words, destination.layout),
                segments,
                send_peer,
                send_begin,
                send_count,
                row_words,
                segment_count,
            )
        else:
            send_chunks = (send_count + capacity - 1) // capacity
            recv_chunks = (recv_count + capacity - 1) // capacity
            rounds = max(send_chunks, recv_chunks)
            send_seq_base = (send_peer * stripes + stripe) * 6
            recv_seq_base = (recv_peer * stripes + stripe) * 6
            send_slot_base = sequence[send_seq_base + 4]
            recv_slot_base = sequence[recv_seq_base + 5]
            cute.arch.sync_threads()
            # Send n while consuming n-1. Two slots plus per-peer alternating
            # cursors let consecutive exchanges overlap receiver ACKs without
            # draining ACKs at the end of every exchange.
            for chunk in range(rounds + 1):
                if chunk < send_chunks:
                    slot = (send_slot_base + chunk) % 2
                    ack_sig = (send_peer * stripes + stripe) * 4 + 2 + slot
                    ack_idx = send_seq_base + 2 + slot
                    expected_ack = sequence[ack_idx]
                    cute.arch.sync_threads()
                    if send_local:
                        _wait_lsa(window, ack_sig, expected_ack, flags_offset)
                    elif cutlass.const_expr(has_gin):
                        gin.wait_signal(coop, signal=ack_sig, least=expected_ack)
                    count = min(capacity, send_count - chunk * capacity) * row_words
                    recv_offset = (
                        2 * channels * stripes + 2 * (team.rank * stripes + stripe) + slot
                    ) * slot_bytes
                    ready_sig = (team.rank * stripes + stripe) * 4 + slot
                    if send_local:
                        dst = cute.make_tensor(
                            cute.make_ptr(
                                source.element_type, window.lsa_pointer(recv_offset, send_lsa)
                            ),
                            cute.make_layout(count),
                        )
                        _copy_source(
                            source,
                            dst,
                            segments,
                            send_peer,
                            send_begin + chunk * capacity,
                            count // row_words,
                            row_words,
                            segment_count,
                        )
                        _signal_lsa(window, send_lsa, ready_sig, flags_offset)
                    elif cutlass.const_expr(has_gin):
                        dst = window.tensor(
                            source.element_type, cute.make_layout(count), offset=recv_offset
                        )
                        if cutlass.const_expr(direct_source and segment_count == 0):
                            src = src_window.tensor(
                                source.element_type,
                                cute.make_layout(count),
                                offset=(
                                    src_offset_bytes
                                    + (send_begin + chunk * capacity) * row_words * word_bytes
                                ),
                            )
                            gin.put(
                                team,
                                send_peer,
                                window,
                                dst,
                                src_window,
                                src,
                                coop,
                                is_signal=True,
                                signal_id=ready_sig,
                                signal_op=0,
                            )
                        else:
                            staging = window.tensor(
                                source.element_type,
                                cute.make_layout(count),
                                offset=(2 * (channel * stripes + stripe) + slot) * slot_bytes,
                            )
                            _copy_source(
                                source,
                                staging,
                                segments,
                                send_peer,
                                send_begin + chunk * capacity,
                                count // row_words,
                                row_words,
                                segment_count,
                            )
                            cute.arch.sync_threads()
                            gin.put(
                                team,
                                send_peer,
                                window,
                                dst,
                                window,
                                staging,
                                coop,
                                is_signal=True,
                                signal_id=ready_sig,
                                signal_op=0,
                            )
                    if tid == 0:
                        sequence[ack_idx] = expected_ack + 1
                    cute.arch.sync_threads()
                received_chunk = chunk - 1
                if (received_chunk >= 0) & (received_chunk < recv_chunks):
                    recv_slot = (recv_slot_base + received_chunk) % 2
                    ready_sig = (recv_peer * stripes + stripe) * 4 + recv_slot
                    ready_idx = recv_seq_base + recv_slot
                    expected_ready = sequence[ready_idx] + 1
                    cute.arch.sync_threads()
                    if recv_local:
                        _wait_lsa(window, ready_sig, expected_ready, flags_offset)
                    elif cutlass.const_expr(has_gin):
                        gin.wait_signal(coop, signal=ready_sig, least=expected_ready)
                    count = min(capacity, recv_count - received_chunk * capacity) * row_words
                    src = window.tensor(
                        source.element_type,
                        cute.make_layout(count),
                        offset=(
                            2 * channels * stripes + 2 * (recv_peer * stripes + stripe) + recv_slot
                        )
                        * slot_bytes,
                    )
                    dst = cute.make_tensor(
                        destination.iterator + (recv_begin + received_chunk * capacity) * row_words,
                        cute.make_layout(count),
                    )
                    _copy_words(src, dst, count, row_words)
                    cute.arch.sync_threads()
                    ack_sig = (team.rank * stripes + stripe) * 4 + 2 + recv_slot
                    if recv_local:
                        _signal_lsa(window, recv_lsa, ack_sig, flags_offset)
                    elif cutlass.const_expr(has_gin):
                        gin.signal(team, recv_peer, True, ack_sig, 0, 0, coop)
                    if tid == 0:
                        sequence[ready_idx] = expected_ready
                    cute.arch.sync_threads()
            if tid == 0:
                if send_chunks > 0:
                    sequence[send_seq_base + 4] = send_slot_base + send_chunks
                if recv_chunks > 0:
                    sequence[recv_seq_base + 5] = recv_slot_base + recv_chunks
            cute.arch.sync_threads()
            # When this channel handles another peer and wrote into its shared
            # staging slot, finish local NIC reads before the next peer reuses it.
            if cutlass.const_expr(has_gin and not (direct_source and segment_count == 0)):
                if (send_chunks > 0) & (not send_local) & (offset + channels < team.nRanks):
                    gin.flush(coop)
    if cutlass.const_expr(has_gin):
        gin.flush(coop)


@cute.jit
def _exchange(
    comm: nc.DevComm,
    window: nc.Window,
    src_window: nc.Window,
    source: cute.Tensor,
    destination: cute.Tensor,
    splits: cute.Tensor,
    segments: cute.Tensor,
    sequence: cute.Tensor,
    slot_bytes: cutlass.Int64,
    flags_offset: cutlass.Int64,
    src_offset_bytes: cutlass.Int64,
    row_words: cutlass.Int64,
    segment_count: cutlass.Constexpr,
    channels: cutlass.Constexpr,
    stripes: cutlass.Constexpr,
    has_gin: cutlass.Constexpr,
    remote_only: cutlass.Constexpr,
    direct_source: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _exchange_kernel(
        comm,
        window,
        src_window,
        source,
        destination,
        splits,
        segments,
        sequence,
        slot_bytes,
        flags_offset,
        src_offset_bytes,
        row_words,
        segment_count,
        channels,
        stripes,
        has_gin,
        remote_only,
        direct_source,
    ).launch(grid=(channels * stripes, 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _drain_acks_kernel(
    comm: nc.DevComm,
    window: nc.Window,
    sequence: cute.Tensor,
    flags_offset: cutlass.Int64,
    channels: cutlass.Constexpr,
    stripes: cutlass.Constexpr,
    has_gin: cutlass.Constexpr,
):
    """Wait for all outstanding peer ACKs once before tearing down the transport."""
    block, _, _ = cute.arch.block_idx()
    channel, stripe = block // stripes, block % stripes
    team, lsa = comm.team_world, comm.team_lsa
    lsa_start = team.rank - lsa.rank
    coop = nc.cta()
    if cutlass.const_expr(has_gin):
        gin = comm.gin(nc.GinBackendMask.ALL, 0)
    for offset in range(channel, team.nRanks, channels):
        if offset != 0:
            send_peer = (team.rank + offset) % team.nRanks
            send_lsa = send_peer - lsa_start
            send_local = (send_lsa >= 0) & (send_lsa < lsa.nRanks)
            send_seq_base = (send_peer * stripes + stripe) * 6
            for slot in cutlass.range_constexpr(2):
                ack_sig = (send_peer * stripes + stripe) * 4 + 2 + slot
                expected_ack = sequence[send_seq_base + 2 + slot]
                if expected_ack > 0:
                    if send_local:
                        _wait_lsa(window, ack_sig, expected_ack, flags_offset)
                    elif cutlass.const_expr(has_gin):
                        gin.wait_signal(coop, signal=ack_sig, least=expected_ack)


@cute.jit
def _drain_acks(
    comm: nc.DevComm,
    window: nc.Window,
    sequence: cute.Tensor,
    flags_offset: cutlass.Int64,
    channels: cutlass.Constexpr,
    stripes: cutlass.Constexpr,
    has_gin: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _drain_acks_kernel(comm, window, sequence, flags_offset, channels, stripes, has_gin).launch(
        grid=(channels * stripes, 1, 1), block=(128, 1, 1), stream=stream
    )


@cute.kernel
def _table_barrier_kernel(comm: nc.DevComm, has_gin: cutlass.Constexpr):
    coop = nc.cta()
    if cutlass.const_expr(has_gin):
        gin = comm.gin(nc.GinBackendMask.ALL, 0)
        # Pair the rail handle with its rail team: NCCL4Py 0.6.0's world_hybrid
        # uses the world team and can write past the reserved rail signals.
        # This explicit LSA + rail session is for the NONE fence below.
        barrier = nc.barrier.hybrid_session(
            coop,
            comm.team_lsa,
            comm.team_rail,
            gin,
            comm.hybrid_lsa_barrier,
            comm.hybrid_rail_gin_barrier,
            0,
        )
        barrier.sync(coop, nc.MemoryOrder.ACQ_REL, nc.GinFenceLevel.NONE)
        barrier.destroy()
    else:
        barrier = nc.barrier.lsa_default(coop, comm, 0)
        barrier.sync(coop, nc.MemoryOrder.ACQ_REL)
        barrier.destroy()


@cute.jit
def _table_barrier(comm: nc.DevComm, has_gin: cutlass.Constexpr, stream: cuda.CUstream):
    _table_barrier_kernel(comm, has_gin).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _lookup_kernel(
    comm: nc.DevComm,
    data_windows: tuple,
    scale_windows: tuple,
    metadata: cute.Tensor,
    requests: cute.Tensor,
    splits: cute.Tensor,
    output: cute.Tensor,
    rows: cutlass.Int64,
    data_words: cutlass.Constexpr,
    scale_words: cutlass.Constexpr,
    local_requests: cutlass.Constexpr,
):
    """Direct LSA reads, or owner-side packing of requests received over GIN."""
    block, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    team, lsa = comm.team_world, comm.team_lsa
    lsa_start = team.rank - lsa.rank
    # Four warps per CTA, one row per warp; adjacent lanes read adjacent words.
    row = block * 4 + tid // 32
    lane = tid % 32
    if row < rows:
        # Find the first peer whose send interval ends after this row. Using
        # interval ends handles leading, interior and trailing zero-count peers.
        first, last = cutlass.Int32(0), team.nRanks
        while first < last:
            middle = (first + last) // 2
            end = splits[middle, 0] + splits[middle, 1]
            if row >= end:
                first = middle + 1
            else:
                last = middle
        peer = first
        lsa_peer = peer - lsa_start
        is_local = (lsa_peer >= 0) & (lsa_peer < lsa.nRanks)
        valid = is_local
        if cutlass.const_expr(not local_requests):
            valid = not is_local
            peer = team.rank
            lsa_peer = lsa.rank
        if valid:
            table_id, table_row = requests[row * 2], requests[row * 2 + 1]
            out_base = row * (data_words + scale_words)
            for table in cutlass.range_constexpr(len(data_windows)):
                if table_id == table:
                    data_offset = metadata[table, peer, 0] + table_row * metadata[table, peer, 1]
                    data = cute.make_tensor(
                        cute.make_ptr(
                            output.element_type,
                            data_windows[table].lsa_pointer(data_offset, lsa_peer),
                        ),
                        cute.make_layout(data_words),
                    )
                    if cutlass.const_expr(data_words <= 1024 and scale_words <= 128):
                        data_iters = (data_words + 31) // 32
                        vals = cute.make_rmem_tensor(
                            cute.make_layout(data_iters), output.element_type
                        )
                        vals.fill(0)
                        for i in cutlass.range_constexpr(data_iters):
                            col = i * 32 + lane
                            if col < data_words:
                                vals[i] = data[col]
                        if cutlass.const_expr(scale_words > 0):
                            scale_offset = (
                                metadata[table, peer, 2] + table_row * metadata[table, peer, 3]
                            )
                            scales = cute.make_tensor(
                                cute.make_ptr(
                                    output.element_type,
                                    scale_windows[table].lsa_pointer(scale_offset, lsa_peer),
                                ),
                                cute.make_layout(scale_words),
                            )
                            scale_iters = (scale_words + 31) // 32
                            svals = cute.make_rmem_tensor(
                                cute.make_layout(scale_iters), output.element_type
                            )
                            svals.fill(0)
                            for i in cutlass.range_constexpr(scale_iters):
                                col = i * 32 + lane
                                if col < scale_words:
                                    svals[i] = scales[col]
                            for i in cutlass.range_constexpr(data_iters):
                                col = i * 32 + lane
                                if col < data_words:
                                    output[out_base + col] = vals[i]
                            for i in cutlass.range_constexpr(scale_iters):
                                col = i * 32 + lane
                                if col < scale_words:
                                    output[out_base + data_words + col] = svals[i]
                        else:
                            for i in cutlass.range_constexpr(data_iters):
                                col = i * 32 + lane
                                if col < data_words:
                                    output[out_base + col] = vals[i]
                    else:
                        for col in range(lane, data_words, 32):
                            output[out_base + col] = data[col]
                        if cutlass.const_expr(scale_words > 0):
                            scale_offset = (
                                metadata[table, peer, 2] + table_row * metadata[table, peer, 3]
                            )
                            scales = cute.make_tensor(
                                cute.make_ptr(
                                    output.element_type,
                                    scale_windows[table].lsa_pointer(scale_offset, lsa_peer),
                                ),
                                cute.make_layout(scale_words),
                            )
                            for col in range(lane, scale_words, 32):
                                output[out_base + data_words + col] = scales[col]


@cute.jit
def _lookup(
    comm: nc.DevComm,
    data_windows: tuple,
    scale_windows: tuple,
    metadata: cute.Tensor,
    requests: cute.Tensor,
    splits: cute.Tensor,
    output: cute.Tensor,
    rows: cutlass.Int64,
    data_words: cutlass.Constexpr,
    scale_words: cutlass.Constexpr,
    local_requests: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _lookup_kernel(
        comm,
        data_windows,
        scale_windows,
        metadata,
        requests,
        splits,
        output,
        rows,
        data_words,
        scale_words,
        local_requests,
    ).launch(grid=((rows + 3) // 4, 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _lookup_prepared_kernel(
    comm: nc.DevComm,
    data_window: nc.Window,
    scale_window: nc.Window,
    metadata: cute.Tensor,
    requests: cute.Tensor,
    splits: cute.Tensor,
    output: cute.Tensor,
    local_ranges: cute.Tensor,
    data_words: cutlass.Constexpr,
    scale_words: cutlass.Constexpr,
    stride_rows: cutlass.Constexpr,
):
    """Fixed-grid direct LSA table read for single-table CUDA-graph lookups."""
    block, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    team, lsa = comm.team_world, comm.team_lsa
    lsa_start = team.rank - lsa.rank
    lsa_end = lsa_start + lsa.nRanks
    start_row = local_ranges[0]
    end_row = local_ranges[1]
    lane = tid % 32
    row = start_row + block * 4 + tid // 32
    row_words = data_words + scale_words
    while row < end_row:
        first, last = cutlass.Int32(lsa_start), cutlass.Int32(lsa_end)
        while first < last:
            middle = (first + last) // 2
            end = splits[middle, 0] + splits[middle, 1]
            if row >= end:
                first = middle + 1
            else:
                last = middle
        peer = first
        lsa_peer = peer - lsa_start
        table_row = cutlass.Int64(requests[row])
        data_offset = metadata[0, peer, 0] + table_row * metadata[0, peer, 1]
        data = cute.make_tensor(
            cute.make_ptr(output.element_type, data_window.lsa_pointer(data_offset, lsa_peer)),
            cute.make_layout(data_words),
        )
        out_base = row * row_words
        if cutlass.const_expr(data_words <= 1024 and scale_words <= 128):
            data_iters = (data_words + 31) // 32
            vals = cute.make_rmem_tensor(cute.make_layout(data_iters), output.element_type)
            vals.fill(0)
            for i in cutlass.range_constexpr(data_iters):
                col = i * 32 + lane
                if col < data_words:
                    vals[i] = data[col]
            if cutlass.const_expr(scale_words > 0):
                scale_offset = metadata[0, peer, 2] + table_row * metadata[0, peer, 3]
                scales = cute.make_tensor(
                    cute.make_ptr(
                        output.element_type, scale_window.lsa_pointer(scale_offset, lsa_peer)
                    ),
                    cute.make_layout(scale_words),
                )
                scale_iters = (scale_words + 31) // 32
                svals = cute.make_rmem_tensor(cute.make_layout(scale_iters), output.element_type)
                svals.fill(0)
                for i in cutlass.range_constexpr(scale_iters):
                    col = i * 32 + lane
                    if col < scale_words:
                        svals[i] = scales[col]
                for i in cutlass.range_constexpr(data_iters):
                    col = i * 32 + lane
                    if col < data_words:
                        output[out_base + col] = vals[i]
                for i in cutlass.range_constexpr(scale_iters):
                    col = i * 32 + lane
                    if col < scale_words:
                        output[out_base + data_words + col] = svals[i]
            else:
                for i in cutlass.range_constexpr(data_iters):
                    col = i * 32 + lane
                    if col < data_words:
                        output[out_base + col] = vals[i]
        else:
            for col in range(lane, data_words, 32):
                output[out_base + col] = data[col]
            if cutlass.const_expr(scale_words > 0):
                scale_offset = metadata[0, peer, 2] + table_row * metadata[0, peer, 3]
                scales = cute.make_tensor(
                    cute.make_ptr(
                        output.element_type, scale_window.lsa_pointer(scale_offset, lsa_peer)
                    ),
                    cute.make_layout(scale_words),
                )
                for col in range(lane, scale_words, 32):
                    output[out_base + data_words + col] = scales[col]
        row += stride_rows


@cute.jit
def _lookup_prepared(
    comm: nc.DevComm,
    data_window: nc.Window,
    scale_window: nc.Window,
    metadata: cute.Tensor,
    requests: cute.Tensor,
    splits: cute.Tensor,
    output: cute.Tensor,
    local_ranges: cute.Tensor,
    data_words: cutlass.Constexpr,
    scale_words: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _lookup_prepared_kernel(
        comm,
        data_window,
        scale_window,
        metadata,
        requests,
        splits,
        output,
        local_ranges,
        data_words,
        scale_words,
        blocks * 4,
    ).launch(grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream)


class EngramDeviceTransport:
    """One LSA/GIN transport per explicit row-shard group, shared by its tables."""

    def __init__(self, group):
        version = nccl.get_version()
        if version.nccl4py < Version("0.6.0") or version.libnccl is None:
            raise ImportError(
                "Engram symmetric requires nccl4py >= 0.6.0 and its NCCL device bitcode"
            )
        if version.libnccl.version != version.nccl_bindings:
            raise ImportError(
                "Engram symmetric requires matching NCCL runtime, NCCL4Py headers and device "
                f"bitcode; got runtime {version.libnccl.version}, headers {version.nccl_bindings}"
            )
        self.group = group
        # Megatron uses None for a local, unsharded table, not WORLD.
        self.rank = torch.distributed.get_rank(group) if group is not None else 0
        self.size = torch.distributed.get_world_size(group) if group is not None else 1
        # Select peer concurrency and the stripe cap from the initialized
        # communicator. Benchmarks can override either before initialization.
        self.channels = None
        self.max_stripes = None
        self.comm = None
        self.table_comm = None
        self.device_view = None
        self.tables = {}
        self.lookup_kernels = {}
        self.prepared_lookup_kernels = {}
        self.exchange_kernels = {}
        self.lookup_arguments = {}
        self.barrier_kernels = {}
        self.drain_kernels = {}
        self.registered_windows = {}
        self.workspace_bytes = 0
        self.table_read_token = None
        self.table_read_keys = set()

    def _initialize(self, device, workspace_bytes):
        if self.comm is not None:
            if device != self.buffer.device:
                raise ValueError("An Engram transport cannot span multiple local CUDA devices")
            return
        if self.max_stripes is not None and self.max_stripes not in (1, 2, 4, 8, 16, 32):
            raise ValueError("Engram max_stripes must be None or a power of two between 1 and 32")
        if self.channels is not None and not 1 <= self.channels <= self.size:
            raise ValueError("Engram channels must be between 1 and the row-shard group size")
        unique_id = [nccl.get_unique_id() if self.rank == 0 else None]
        if self.size > 1:
            torch.distributed.broadcast_object_list(
                unique_id,
                src=torch.distributed.get_global_rank(self.group, 0),
                group=self.group,
                device=device,
            )
        with torch.cuda.device(device):
            self.comm = nccl.Communicator.init(
                nranks=self.size, rank=self.rank, unique_id=unique_id[0]
            )
            if not self.comm.device_api_support:
                raise RuntimeError("This NCCL communicator does not support the device API")
            self.has_gin = self.comm.team_lsa.n_ranks != self.size
            if self.has_gin and self.comm.gin_type == nccl.NcclGinType.NONE:
                raise RuntimeError("Engram shards cross LSA domains, but NCCL has no GIN transport")
            if self.channels is None:
                self.channels = min(32 if self.has_gin else 4, self.size)
            max_stripes = self.max_stripes
            if max_stripes is None:
                # Spend multi-domain GIN's 32-CTA budget on independent peers first:
                # more stripes per peer multiply messages, shrink slots and serialize
                # peer waits across both PROXY and GDAKI/IB GIN backends.
                # Pure LSA-only groups retain their 32-stripe cap.
                max_stripes = (
                    min(8, 1 << max(0, (32 // self.channels).bit_length() - 1))
                    if self.has_gin
                    else 32
                )
            # Keep at least 4 KiB per slot without growing the workspace budget.
            stripe_bytes = self.size * 32 + 2 * (self.size + self.channels) * 4096
            self.stripes = min(
                max_stripes, 1 << max(0, (workspace_bytes // stripe_bytes).bit_length() - 1)
            )
            # Tables are read only within their LSA domain. Cross-domain requests
            # and payloads use the separately registered communication buffer.
            # Registering tables on the global communicator also registers them
            # with GIN, whose network backend may reject multi-segment VMM storage.
            self.table_comm = (
                self.comm.split(
                    color=self.rank - self.comm.team_lsa.rank, key=self.comm.team_lsa.rank
                )
                if self.has_gin
                else self.comm
            )
            self.dev_comm = self.comm.create_dev_comm(
                nccl.NCCLDevCommRequirements(
                    barrier_count=1 if self.has_gin else 0,
                    lsa_barrier_count=1,
                    gin_connection_type=(
                        nccl.NcclGinConnectionType.FULL
                        if self.has_gin
                        else nccl.NcclGinConnectionType.NONE
                    ),
                    gin_signal_count=self.size * self.stripes * 4 if self.has_gin else 0,
                    gin_context_count=1 if self.has_gin else 0,
                )
            )
            flags_bytes = self.size * self.stripes * 4 * 8
            self.slot_bytes = (
                (workspace_bytes - flags_bytes)
                // (2 * (self.size + self.channels) * self.stripes)
                // 256
                * 256
            )
            if self.slot_bytes <= 0:
                raise ValueError("Engram workspace cannot hold two receive slots per shard")
            self.flags_offset = self.slot_bytes * 2 * (self.size + self.channels) * self.stripes
            self.buffer = nccl_torch.empty(workspace_bytes, dtype=torch.uint8, device=device)
            self.buffer[self.flags_offset : self.flags_offset + flags_bytes].zero_()
            # Six int64 entries per (peer, stripe): ready[0..1], ack[0..1],
            # send_slot_base and recv_slot_base for alternating slot reuse.
            self.sequence = torch.zeros(
                self.size * self.stripes * 6, dtype=torch.int64, device=device
            )
            self.sequence_argument = from_dlpack(self.sequence)
            self.window = self.comm.register_window(self.buffer)
            if not self.window.is_valid:
                raise RuntimeError("NCCL did not register the Engram workspace")
            self.device_view, self.window_view = nc.DevComm(self.dev_comm), nc.Window(self.window)
            self.workspace_bytes = workspace_bytes
        # Publish initialized flags before another GPU can touch this workspace.
        self.barrier()

    def lsa_range(self):
        """Return the contiguous [start, end) world-rank range of this rank's LSA domain."""
        if self.comm is None:
            raise RuntimeError("Initialize the Engram transport before querying LSA range")
        start = self.rank - self.comm.team_lsa.rank
        return start, start + self.comm.team_lsa.n_ranks

    def allocate_registered_buffer(self, nbytes, device, workspace_bytes=None):
        """Allocate a GIN-registered byte buffer for zero-copy sends when multi-domain.

        Pure LSA groups never use a GIN staging buffer and receive ordinary CUDA
        storage. Multi-domain groups allocate symmetric NCCL memory and register it
        collectively so single-segment GIN puts read directly from the source.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Allocate registered Engram buffers outside CUDA Graph capture")
        ws = self.workspace_bytes if workspace_bytes is None else workspace_bytes
        self._initialize(device, ws)
        if not self.has_gin:
            return torch.empty(int(nbytes), dtype=torch.uint8, device=device)
        alloc_bytes = max(256, int(nbytes))
        with torch.cuda.device(device):
            buffer = nccl_torch.empty(alloc_bytes, dtype=torch.uint8, device=device)
            window = self.comm.register_window(buffer)
            if not window.is_valid:
                window.close()
                raise RuntimeError("NCCL did not register the Engram source buffer window")
        view = buffer[: int(nbytes)]
        key = buffer.untyped_storage().data_ptr()
        self.registered_windows[key] = (
            buffer.data_ptr(),
            buffer.data_ptr() + alloc_bytes,
            window,
            nc.Window(window),
        )
        return view

    def release_registered_buffer(self, tensor):
        """Close a registered source window after all GPU work using it has completed."""
        if tensor is None or not tensor.is_cuda:
            return
        key = tensor.untyped_storage().data_ptr()
        entry = self.registered_windows.pop(key, None)
        if entry is not None:
            entry[2].close()

    def _window_entry_for(self, tensor):
        if not getattr(self, 'has_gin', False) or tensor is None or not tensor.is_cuda:
            return None
        entry = self.registered_windows.get(tensor.untyped_storage().data_ptr())
        if entry is None:
            return None
        start = tensor.data_ptr()
        end = start + tensor.numel() * tensor.element_size()
        if entry[0] <= start and end <= entry[1]:
            return entry
        return None

    def _drain_acks(self):
        if self.device_view is None or self.size <= 1:
            return
        key = (self.channels, self.stripes, self.has_gin)
        if key not in self.drain_kernels:
            self.drain_kernels[key] = cute.compile(
                _drain_acks,
                make_fake_dev_comm(),
                make_fake_window(),
                make_fake_tensor(cutlass.Int64, (self.size * self.stripes * 6,), (1,)),
                cutlass.Int64(0),
                self.channels,
                self.stripes,
                self.has_gin,
                make_fake_stream(),
            )
        self.drain_kernels[key](
            self.device_view,
            self.window_view,
            self.sequence_argument,
            cutlass.Int64(self.flags_offset),
            self._stream(),
        )

    @staticmethod
    def _stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def barrier(self, *, local_only=False):
        """Publish updates or finish reads within the selected communicator scope."""
        use_gin = self.has_gin and not local_only
        if use_gin not in self.barrier_kernels:
            self.barrier_kernels[use_gin] = cute.compile(
                _table_barrier, make_fake_dev_comm(), use_gin, make_fake_stream()
            )
        self.barrier_kernels[use_gin](self.device_view, self._stream())

    def begin_table_reads(self, keys):
        """Publish registered, immutable tables until ``end_table_reads``.

        All ranks must enter in the same table order, after local parameter
        publication. Calls and lookups use one serialized stream. A schedule
        may add tables (e.g. another VPP chunk); already published tables stay
        immutable. The caller must end the scope before any parameter write.
        """
        keys = set(keys)
        if not keys or not keys.issubset(self.tables):
            raise RuntimeError("Engram read scopes require registered tables")
        if not keys.issubset(self.table_read_keys):
            self.barrier(local_only=True)
            if self.table_read_token is None:
                self.table_read_token = object()
            self.table_read_keys.update(keys)
        return self.table_read_token

    def end_table_reads(self):
        """Release all LSA readers before the caller can mutate table storage."""
        if self.table_read_token is not None:
            self.barrier(local_only=True)
            self.table_read_token = None
            self.table_read_keys.clear()

    def _plan_splits(self, plan, send, recv, device):
        """Retain immutable route descriptors and their CuTe view for a ticket.

        Prepared schedules supply GPU descriptors directly. Standalone and
        merged exchanges upload once; later uses may run on a different stream.
        Only route metadata is cached, never payload addresses.
        """
        stream = torch.cuda.current_stream(device)
        key = (tuple(send), tuple(recv), device)
        cached = getattr(plan, 'device_cache', None)
        if cached is None or cached[0] != key:
            splits = getattr(plan, 'device_splits', None) if cached is None else None
            if splits is None or splits.device != device:
                counts = torch.tensor([send, recv], dtype=torch.int64)
                starts = counts.cumsum(1) - counts
                splits = torch.stack((starts[0], counts[0], starts[1], counts[1]), dim=1)
                splits = splits.pin_memory().to(device, non_blocking=True)
            if splits.shape != (self.size, 4) or splits.dtype != torch.int64:
                raise ValueError(
                    'Engram prepared splits must have shape [shards, 4] and int64 dtype'
                )
            ready = torch.cuda.Event()
            ready.record(stream)
            cached = (key, splits, from_dlpack(splits), ready, stream.cuda_stream)
            if plan is not None:
                plan.device_splits, plan.device_cache = splits, cached
        elif cached[4] != stream.cuda_stream:
            stream.wait_event(cached[3])
        cached[1].record_stream(stream)
        return cached[1], cached[2]

    def _compiled_exchange(self, word_dtype, segment_count, remote_only, direct_source=False):
        """Cache executables independently of row counts and payload addresses."""
        direct = bool(direct_source and self.has_gin and segment_count == 0)
        signature = (
            word_dtype,
            segment_count,
            self.channels,
            self.stripes,
            self.has_gin,
            remote_only,
            direct,
        )
        if signature not in self.exchange_kernels:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('Prepare Engram exchange kernels before CUDA Graph capture')
            dtype = cutlass.Int32 if word_dtype == torch.int32 else cutlass.Uint8
            self.exchange_kernels[signature] = cute.compile(
                _exchange,
                make_fake_dev_comm(),
                make_fake_window(),
                make_fake_window(),
                make_fake_tensor(dtype, (cute.sym_int64(),), (1,)),
                make_fake_tensor(dtype, (cute.sym_int64(),), (1,)),
                make_fake_tensor(cutlass.Int64, (self.size, 4), (4, 1)),
                (
                    make_fake_tensor(
                        cutlass.Int64, (self.size, segment_count, 3), (segment_count * 3, 3, 1)
                    )
                    if segment_count
                    else make_fake_tensor(cutlass.Int64, (self.size, 4), (4, 1))
                ),
                make_fake_tensor(cutlass.Int64, (self.size * self.stripes * 6,), (1,)),
                cutlass.Int64(0),
                cutlass.Int64(0),
                cutlass.Int64(0),
                cutlass.Int64(0),
                segment_count,
                self.channels,
                self.stripes,
                self.has_gin,
                remote_only,
                direct,
                make_fake_stream(),
            )
        return self.exchange_kernels[signature]

    @torch.no_grad()
    def prepare_exchange(
        self, source, output, device_splits, workspace_bytes, *, remote_only=False
    ):
        """Bind a fixed-capacity exchange for eager launch or CUDA Graph capture.

        Preparation initializes the transport and compiles/wraps all arguments
        outside capture. The returned no-argument callable only launches the
        executable on the current stream and returns ``output``. Warm it up
        before capture. Unlike ``exchange``, this interface never constructs a
        host route plan or allocates a receive tensor.

        ``device_splits`` is contiguous CUDA int64 [shards, 4], containing send
        start/count and receive start/count in rows. Its values and payloads may
        change between launches/replays; tensor storage, shapes and dtypes must
        remain fixed. The caller must produce nonnegative, in-bounds intervals,
        nonoverlapping receives and matching counts on both ends of every peer
        transfer (including self). Only effective rows are copied; unused output
        capacity is untouched. Values are not read back or checked here: a
        rank-local failure would leave other peers waiting for its messages.

        Keep the callable and transport alive until all outstanding launches
        complete and all graphs using them are destroyed. All uses of this
        transport share workspace and cumulative
        GPU signals: serialize them, including across different graphs/streams,
        and order input writes before launch. Do not reset signals on replay or
        close/reinitialize the transport while a graph can still execute.
        This low-level interface does not enable full-iteration Engram capture.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Prepare Engram exchanges outside CUDA Graph capture')
        if not source.is_cuda or not output.is_cuda or not device_splits.is_cuda:
            raise ValueError('Engram prepared exchange requires CUDA tensors')
        if source.device != output.device or source.device != device_splits.device:
            raise ValueError('Engram prepared exchange tensors must share a CUDA device')
        if (
            source.ndim < 2
            or output.shape[1:] != source.shape[1:]
            or output.dtype != source.dtype
            or not source.is_contiguous()
            or not output.is_contiguous()
        ):
            raise ValueError('Engram prepared buffers require matching contiguous row layouts')
        if (
            device_splits.shape != (self.size, 4)
            or device_splits.dtype != torch.int64
            or not device_splits.is_contiguous()
        ):
            raise ValueError('Engram prepared splits must be contiguous int64 [shards, 4]')
        # Receive writes must not overwrite either not-yet-sent payloads or the
        # descriptors another CTA is still reading. Check byte spans, not storage
        # identity: disjoint views of a common allocation are safe.
        output_start = output.data_ptr()
        output_end = output_start + output.numel() * output.element_size()
        for value in (source, device_splits):
            start = value.data_ptr()
            end = start + value.numel() * value.element_size()
            if max(start, output_start) < min(end, output_end):
                raise ValueError('Engram prepared output must not overlap source or splits')
        self._initialize(source.device, workspace_bytes)
        row_bytes = math.prod(source.shape[1:]) * source.element_size()
        if row_bytes <= 0 or row_bytes > self.slot_bytes:
            raise ValueError('Engram workspace cannot hold a complete row per peer/slot')
        aligned = row_bytes % 4 == 0 and all(
            value.data_ptr() % 4 == 0 and (value.storage_offset() * value.element_size()) % 4 == 0
            for value in (source, output)
        )
        word_dtype = torch.int32 if aligned else torch.uint8
        src_entry = self._window_entry_for(source)
        direct_source = src_entry is not None
        kernel = self._compiled_exchange(word_dtype, 0, remote_only, direct_source=direct_source)
        splits_argument = from_dlpack(device_splits)
        arguments = (
            self.device_view,
            self.window_view,
            src_entry[3] if direct_source else self.window_view,
            _rows_tensor(source.view(word_dtype).reshape(-1)),
            _rows_tensor(output.view(word_dtype).reshape(-1)),
            splits_argument,
            splits_argument,
            self.sequence_argument,
            cutlass.Int64(self.slot_bytes),
            cutlass.Int64(self.flags_offset),
            cutlass.Int64(source.data_ptr() - src_entry[0] if direct_source else 0),
            cutlass.Int64(row_bytes // (4 if aligned else 1)),
        )
        # DLPack views alone are not the graph's lifetime contract. Retain the
        # original owners as well, including inputs that launch() does not return.
        buffers = (source, output, device_splits, self.buffer, self.sequence, src_entry)
        communicator, window = self.comm, self.window

        def launch():
            if self.comm is not communicator or self.window is not window:
                raise RuntimeError('Engram prepared exchange transport has been closed')
            # Always launch, including an initially empty route: graph replay may
            # replace those GPU counts with nonzero values without executing Python.
            kernel(*arguments, self._stream())
            return buffers[1]

        return launch

    @torch.no_grad()
    def prepare_lookup(
        self, key, data, scales, requests, device_splits, output, local_ranges, workspace_bytes
    ):
        """Bind a fixed-grid single-table direct LSA read for CUDA Graph capture.

        Table registration and kernel compilation happen outside capture. The
        returned zero-argument callable reads all local-LSA peers' rows directly
        over NVLink into ``output`` using GPU-side ``local_ranges`` and
        ``device_splits``, without host synchronization.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Prepare Engram lookups outside CUDA Graph capture')
        if (
            not data.is_cuda
            or not requests.is_cuda
            or not device_splits.is_cuda
            or not output.is_cuda
            or not local_ranges.is_cuda
        ):
            raise ValueError('Engram prepared lookup requires CUDA tensors')
        if (
            requests.ndim != 2
            or requests.shape[1] != 1
            or requests.dtype not in (torch.int32, torch.int64)
            or not requests.is_contiguous()
        ):
            raise ValueError('Engram prepared lookup requires contiguous [N, 1] int32/int64 IDs')
        if (
            device_splits.shape != (self.size, 4)
            or device_splits.dtype != torch.int64
            or not device_splits.is_contiguous()
        ):
            raise ValueError('Engram prepared lookup splits must be contiguous int64 [shards, 4]')
        if (
            local_ranges.shape != (4,)
            or local_ranges.dtype != torch.int64
            or not local_ranges.is_contiguous()
        ):
            raise ValueError('Engram prepared lookup local_ranges must be contiguous int64 [4]')
        if data.ndim != 2 or data.stride(1) != 1 or not output.is_contiguous():
            raise ValueError('Engram prepared lookup requires row-major table and output')
        if scales is not None and (scales.ndim != 2 or scales.stride(1) != 1):
            raise ValueError('Engram prepared lookup requires row-major FP8 scales')
        self._initialize(requests.device, workspace_bytes)
        # Pre-compile the LSA barrier so graph capture never compiles it lazily.
        if False not in self.barrier_kernels:
            self.barrier_kernels[False] = cute.compile(
                _table_barrier, make_fake_dev_comm(), False, make_fake_stream()
            )
        scale_list = [scales] if scales is not None else []
        windows, metadata, aligned = self._register_tables(key, [data], scale_list)
        data_bytes = data.shape[1] * data.element_size()
        scale_bytes = data.shape[1] // 32 if scales is not None else 0
        row_bytes = data_bytes + scale_bytes
        if output.numel() * output.element_size() != requests.shape[0] * row_bytes:
            raise ValueError('Engram prepared lookup output shape does not match row bytes')
        word_aligned = (
            aligned
            and data_bytes % 4 == 0
            and scale_bytes % 4 == 0
            and output.data_ptr() % 4 == 0
            and (output.storage_offset() * output.element_size()) % 4 == 0
        )
        word_dtype = torch.int32 if word_aligned else torch.uint8
        word_bytes = 4 if word_aligned else 1
        req_cute = cutlass.Int32 if requests.dtype == torch.int32 else cutlass.Int64
        out_cute = cutlass.Int32 if word_aligned else cutlass.Uint8
        blocks = min(max(1, (requests.shape[0] + 3) // 4), 2048)
        signature = (word_dtype, requests.dtype, data_bytes, scale_bytes, blocks)
        if signature not in self.prepared_lookup_kernels:
            self.prepared_lookup_kernels[signature] = cute.compile(
                _lookup_prepared,
                make_fake_dev_comm(),
                make_fake_window(),
                make_fake_window(),
                make_fake_tensor(cutlass.Int64, metadata.shape, metadata.stride()),
                make_fake_tensor(req_cute, (cute.sym_int64(),), (1,)),
                make_fake_tensor(cutlass.Int64, (self.size, 4), (4, 1)),
                make_fake_tensor(out_cute, (cute.sym_int64(),), (1,)),
                make_fake_tensor(cutlass.Int64, (4,), (1,)),
                data_bytes // word_bytes,
                scale_bytes // word_bytes,
                blocks,
                make_fake_stream(),
            )
        kernel = self.prepared_lookup_kernels[signature]
        data_win = nc.Window(windows[0])
        scale_win = nc.Window(windows[1]) if scales is not None else data_win
        arguments = (
            self.device_view,
            data_win,
            scale_win,
            from_dlpack(metadata),
            _rows_tensor(requests),
            from_dlpack(device_splits),
            _rows_tensor(output.view(torch.uint8).reshape(-1).view(word_dtype)),
            from_dlpack(local_ranges),
        )
        retained = (windows, metadata, requests, device_splits, output, local_ranges)
        communicator, table_comm = self.comm, self.table_comm

        def launch():
            if self.comm is not communicator or self.table_comm is not table_comm:
                raise RuntimeError('Engram prepared lookup transport has been closed')
            kernel(*arguments, self._stream())
            return retained[4]

        return launch

    @torch.no_grad()
    def exchange(
        self,
        source,
        recv_splits,
        send_splits,
        plan,
        workspace_bytes,
        *,
        remote_only=False,
        output=None,
    ):
        """Exchange rows, or a tuple of row tensors with one split list per tensor.

        Segments retain the same peer-major wire order as concatenating each
        peer's slices. Only descriptors are uploaded; rows go directly from
        their original allocations to the bounded slots.
        """
        segmented = isinstance(source, tuple)
        sources = source if segmented else (source,)
        if not sources:
            raise ValueError('Engram segmented exchange requires at least one source')
        source = sources[0]
        if not source.is_cuda or source.ndim < 2:
            raise ValueError("Engram symmetric requires CUDA row tensors")
        segment_counts = None
        if segmented:
            if any(
                value.device != source.device
                or value.dtype != source.dtype
                or value.shape[1:] != source.shape[1:]
                or not value.is_contiguous()
                for value in sources
            ):
                raise ValueError(
                    'Engram segments must be contiguous rows with matching dtype/device'
                )
            segment_counts = torch.tensor(send_splits, dtype=torch.int64)
            if (
                segment_counts.shape != (len(sources), self.size)
                or (segment_counts < 0).any()
                or segment_counts.sum(1).tolist() != [value.shape[0] for value in sources]
            ):
                raise ValueError('Engram segment splits must cover each source tensor')
            send_splits = segment_counts.sum(0).tolist()
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Engram communication must remain outside CUDA Graph capture")
        if (
            plan is None
            or plan.peer_counts[self.rank].tolist() != send_splits
            or plan.peer_counts[:, self.rank].tolist() != recv_splits
        ):
            raise ValueError("Engram exchange plan does not match its peer splits")
        if sum(send_splits) != sum(value.shape[0] for value in sources):
            raise ValueError("Engram input splits must cover every input row")
        self._initialize(source.device, workspace_bytes)
        source = source.contiguous()
        row_bytes = math.prod(source.shape[1:]) * source.element_size()
        if row_bytes <= 0 or row_bytes > self.slot_bytes:
            raise ValueError("Engram workspace cannot hold a complete row per peer/slot")
        if output is None:
            output = source.new_empty((sum(recv_splits), *source.shape[1:]))
        if (
            output.shape != (sum(recv_splits), *source.shape[1:])
            or output.dtype != source.dtype
            or not output.is_contiguous()
        ):
            raise ValueError("Engram output must match the receive shape and dtype")
        if plan.max_rows == 0:
            return output
        # Empty views have a null data_ptr even with an unaligned storage offset.
        # Reinterpreting their dtype still requires that offset to be aligned.
        aligned = (
            output.data_ptr() % 4 == row_bytes % 4 == 0
            and all(
                value.data_ptr() % 4 == 0
                and (value.storage_offset() * value.element_size()) % 4 == 0
                for value in sources
            )
            and (output.storage_offset() * output.element_size()) % 4 == 0
        )
        word_dtype = torch.int32 if aligned else torch.uint8
        word_bytes = 4 if aligned else 1
        splits, splits_argument = self._plan_splits(plan, send_splits, recv_splits, source.device)
        segment_count = len(sources) if segmented else 0
        segments_argument = splits_argument
        if segmented:
            counts = segment_counts.sum(0)
            starts = counts.cumsum(0) - counts
            local_starts = segment_counts.cumsum(1) - segment_counts
            wire_starts = starts + segment_counts.cumsum(0) - segment_counts
            addresses = torch.tensor([value.data_ptr() for value in sources], dtype=torch.int64)
            descriptors = (
                torch.stack(
                    (addresses[:, None] + local_starts * row_bytes, wire_starts, segment_counts),
                    dim=-1,
                )
                .transpose(0, 1)
                .contiguous()
            )
            segments = descriptors.pin_memory().to(source.device, non_blocking=True)
            segments_argument = from_dlpack(segments)
        # Keep the executable, bypassing auto-JIT argument processing on every
        # transfer. Row counts and widths are runtime arguments, not specializations.
        src_entry = self._window_entry_for(source) if segment_count == 0 else None
        direct_source = src_entry is not None
        kernel = self._compiled_exchange(
            word_dtype, segment_count, remote_only, direct_source=direct_source
        )
        kernel(
            self.device_view,
            self.window_view,
            src_entry[3] if direct_source else self.window_view,
            _rows_tensor(source.view(word_dtype).reshape(-1)),
            _rows_tensor(output.view(word_dtype).reshape(-1)),
            splits_argument,
            segments_argument,
            self.sequence_argument,
            cutlass.Int64(self.slot_bytes),
            cutlass.Int64(self.flags_offset),
            cutlass.Int64(source.data_ptr() - src_entry[0] if direct_source else 0),
            cutlass.Int64(row_bytes // word_bytes),
            self._stream(),
        )
        return output

    @staticmethod
    def _storage_view(tensor):
        storage = tensor.untyped_storage()
        stride = tensor.stride(0) * tensor.element_size()
        if not storage.nbytes():
            # Empty owners must still participate in collective registration.
            return nccl.mem_alloc(256, device=tensor.device), 0, stride

        address = storage.data_ptr()
        with torch.cuda.device(tensor.device):
            status, allocation, size = cuda.cuMemGetAddressRange(address)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"Cannot query Engram CUDA allocation at {address:#x}: {status}")
        allocation, size = int(allocation), int(size)
        if not allocation <= address < allocation + size:
            raise RuntimeError(f"Invalid CUDA allocation range for Engram storage at {address:#x}")

        # A PyTorch storage can itself be an unaligned allocator suballocation.
        # Start at the CUDA allocation base: NCCL's LSA pointer calculation uses
        # the local window's allocation offset for every peer, so merely rounding
        # to 4 KiB is insufficient when that offset differs between ranks.
        # The storage may span multiple VMM segments; NCCL traverses those itself.
        view = Buffer.from_handle(
            allocation, address + storage.nbytes() - allocation, owner=storage
        )
        # The borrowed buffer keeps the original allocation alive, without copying
        # the table or taking ownership of the aligned address.
        return view, tensor.data_ptr() - allocation, stride

    @staticmethod
    def _table_signatures(data, scales):
        return tuple(
            (
                tensor.untyped_storage().data_ptr(),
                tensor.untyped_storage().nbytes(),
                tensor.data_ptr(),
                tensor.stride(0) * tensor.element_size(),
            )
            for tensor in (*data, *scales)
        )

    def _table_changes(self, entries):
        """Compare the published storage snapshot without device synchronization."""
        signatures = [self._table_signatures(data, scales) for _, data, scales in entries]
        return [
            key not in self.tables or self.tables[key][0] != signature
            for (key, _, _), signature in zip(entries, signatures)
        ]

    def _register_tables_batch(self, entries, *, changed=None):
        """Register snapshots using global dirty flags, or validate standalone calls."""
        if not entries:
            return []
        if changed is None:
            changed = self._table_changes(entries)
            if self.size > 1:
                flags = torch.tensor(changed, dtype=torch.int32, device=entries[0][1][0].device)
                torch.distributed.all_reduce(
                    flags, op=torch.distributed.ReduceOp.MAX, group=self.group
                )
                changed = flags.cpu().tolist()
        if len(changed) != len(entries):
            raise ValueError('Engram table changes must match the prepared module list')
        return [
            self._register_tables(key, data, scales, any_changed=flag)
            for (key, data, scales), flag in zip(entries, changed)
        ]

    def _register_tables(self, key, data, scales, *, any_changed=None):
        signatures = self._table_signatures(data, scales)
        cached = self.tables.get(key)
        changed = cached is None or cached[0] != signatures
        # Storage can change on just one owner. Check collectively with a scalar
        # before exchanging Python descriptors; stable windows need neither
        # allocation queries nor repeated serialization/host object collectives.
        if any_changed is None:
            any_changed = changed
            if self.size > 1:
                flag = torch.tensor(int(changed), dtype=torch.int32, device=data[0].device)
                torch.distributed.all_reduce(
                    flag, op=torch.distributed.ReduceOp.MAX, group=self.group
                )
                any_changed = bool(flag.item())
        if any_changed and key in self.table_read_keys:
            raise RuntimeError("End Engram table reads before replacing registered storage")
        if not any_changed:
            return cached[1], cached[3], cached[4]
        descriptors, error = [], None
        try:
            # Reuse allocation queries and borrowed buffers until storage changes.
            descriptors = (
                [self._storage_view(tensor) for tensor in (*data, *scales)]
                if changed
                else cached[2]
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        # A collective decision is necessary: only one shard may have had its
        # parameter storage replaced by an optimizer/DDP buffer refresh.
        info = (changed, [(offset, stride) for _, offset, stride in descriptors], error)
        gathered = [info]
        if self.size > 1:
            gathered = [None] * self.size
            torch.distributed.all_gather_object(gathered, info, group=self.group)
        errors = [f"row rank {rank}: {item[2]}" for rank, item in enumerate(gathered) if item[2]]
        if errors:
            raise RuntimeError("Cannot prepare Engram table windows: " + "; ".join(errors))
        if any(item[0] for item in gathered):
            self.barrier()
            torch.cuda.current_stream().synchronize()
            if cached is not None:
                for window in cached[1]:
                    window.close()
                self.tables.pop(key)
            windows = []
            try:
                for view, _, _ in descriptors:
                    window = self.table_comm.register_window(view)
                    if not window.is_valid:
                        raise RuntimeError("NCCL returned an invalid table window")
                    windows.append(window)
            except Exception as exc:
                for window in windows:
                    window.close()
                raise RuntimeError(
                    "Engram direct lookup requires registerable CUDA table storage. Use VMM "
                    "allocations (PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True) or an "
                    "NCCL allocator; the backend never copies the entire table."
                ) from exc
            metadata = []
            for table in range(len(data)):
                metadata.append(
                    [
                        [*item[1][table], *(item[1][table + len(data)] if scales else (0, 0))]
                        for item in gathered
                    ]
                )
            aligned = all(value % 4 == 0 for table in metadata for peer in table for value in peer)
            metadata = torch.tensor(metadata, dtype=torch.int64, device=data[0].device)
            # Keep registered allocations alive even when an optimizer replaces a view.
            cached = (signatures, windows, descriptors, metadata, aligned)
        self.tables[key] = cached
        return cached[1], cached[3], cached[4]

    @torch.no_grad()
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
        """Read LSA rows; a managed immutable scope amortizes the table fences."""
        if table_read_token is not None and (
            table_read_token is not self.table_read_token or key not in self.table_read_keys
        ):
            raise RuntimeError("Engram table read scope has ended or does not contain this table")
        if not requests.is_cuda:
            raise ValueError("Engram symmetric requires CUDA tensors")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Engram communication must remain outside CUDA Graph capture")
        self._initialize(requests.device, workspace_bytes)
        if any(tensor.ndim != 2 or tensor.stride(1) != 1 for tensor in (*data, *scales)):
            raise ValueError("Engram direct lookup requires row-major table data and scales")
        windows, metadata, aligned = (
            self._register_tables(key, data, scales) if registration is None else registration
        )
        data_bytes = data[0].shape[1] * data[0].element_size()
        scale_bytes = data[0].shape[1] // 32 if scales else 0
        row_bytes = data_bytes + scale_bytes
        dtype = torch.int32 if aligned and data_bytes % 4 == scale_bytes % 4 == 0 else torch.uint8
        word_bytes = 4 if dtype == torch.int32 else 1
        output = torch.empty((sum(send), row_bytes), dtype=torch.uint8, device=requests.device)
        arguments = self.lookup_arguments.get(key)
        if arguments is None or arguments[0] is not windows or arguments[1] is not metadata:
            arguments = (
                windows,
                metadata,
                tuple(nc.Window(window) for window in windows[: len(data)]),
                tuple(nc.Window(window) for window in windows[len(data) :]),
                from_dlpack(metadata),
            )
            self.lookup_arguments[key] = arguments
        data_windows, scale_windows, metadata_argument = arguments[2:]

        def gather(ids, send, recv, plan, target, local_requests):
            if not ids.shape[0]:
                return
            _, splits_argument = self._plan_splits(plan, send, recv, ids.device)
            tensor_args = (
                metadata_argument,
                _rows_tensor(ids),
                splits_argument,
                _rows_tensor(target.view(dtype).reshape(-1)),
                cutlass.Int64(ids.shape[0]),
            )
            signature = (len(data), dtype, data_bytes, scale_bytes, local_requests)
            if signature not in self.lookup_kernels:
                # Auto-JIT tries to extract device IR from host Window objects
                # nested in tuples (and rejects an empty scale tuple). Compile
                # with NCCL's type-only arguments, then pass live handles to the
                # executable. Row counts and table addresses remain dynamic.
                self.lookup_kernels[signature] = cute.compile(
                    _lookup,
                    make_fake_dev_comm(),
                    tuple(make_fake_window() for _ in data_windows),
                    tuple(make_fake_window() for _ in scale_windows),
                    make_fake_tensor(cutlass.Int64, metadata.shape, metadata.stride()),
                    make_fake_tensor(cutlass.Int64, (cute.sym_int64(),), (1,)),
                    make_fake_tensor(cutlass.Int64, (self.size, 4), (4, 1)),
                    make_fake_tensor(
                        cutlass.Int32 if word_bytes == 4 else cutlass.Uint8,
                        (cute.sym_int64(),),
                        (1,),
                    ),
                    cutlass.Int64(0),
                    data_bytes // word_bytes,
                    scale_bytes // word_bytes,
                    local_requests,
                    make_fake_stream(),
                )
            self.lookup_kernels[signature](
                self.device_view, data_windows, scale_windows, *tensor_args, self._stream()
            )

        # Only LSA peers read table storage directly. Cross-domain requests are
        # gathered by the owner into private payloads before being exchanged.
        if table_read_token is None:
            self.barrier(local_only=True)
        gather(requests, send, recv, plans[0], output, True)
        if self.has_gin:
            remote_ids = (
                self.exchange(requests, recv, send, plans[0], workspace_bytes, remote_only=True)
                if owner_requests is None
                else owner_requests
            )
            packed = output.new_empty((sum(recv), row_bytes))
            gather(remote_ids, recv, send, plans[1], packed, False)
            self.exchange(
                packed, send, recv, plans[1], workspace_bytes, remote_only=True, output=output
            )
        # Finish all LSA readers before an optimizer can update the table. GIN
        # transfers above use private payloads and retain their exchange fences.
        if table_read_token is None:
            self.barrier(local_only=True)
        return output

    def close(self):
        """Collectively finish device work before releasing communicator resources."""
        if self.comm is not None:
            if self.device_view is None:
                # Initialization may fail before the device communicator exists.
                if self.table_comm is not None and self.table_comm is not self.comm:
                    self.table_comm.abort()
                self.comm.abort()
            else:
                self.end_table_reads()
                self._drain_acks()
                self.barrier()
                torch.cuda.current_stream().synchronize()
                for entry in self.registered_windows.values():
                    entry[2].close()
                for entry in self.tables.values():
                    for window in entry[1]:
                        window.close()
                if self.table_comm is not self.comm:
                    self.table_comm.destroy()
                self.comm.destroy()
            self.registered_windows.clear()
            self.tables.clear()
            self.lookup_arguments.clear()
            self.comm = self.table_comm = None
            self.buffer = self.sequence = self.window = self.dev_comm = None
            self.sequence_argument = None
            self.device_view = self.window_view = None
            self.barrier_kernels.clear()
            self.drain_kernels.clear()
            self.prepared_lookup_kernels.clear()
