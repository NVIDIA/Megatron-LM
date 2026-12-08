# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Canonical GDP block factorization and incremental GPU execution.

Inputs q/k are prepared (including any L2 normalization), BF16. Log decay and
beta are FP32. All internal update rows of a token are processed before its readout.
Blocks are measured in *updates*, not tokens. State orientation is [K,V].
The FP32 state is committed only at fixed block boundaries. Cache right-hand
sides and inverse-factor rows are BF16; all mode switches preserve this contract.
"""

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint


@triton.jit
def _right_hand_side(value, decay, projection, beta):
    # A compiler layout change can otherwise change the rounding of this
    # expression despite enable_fp_fusion=False. Pin all three FP32 operations.
    return tl.inline_asm_elementwise(
        "{ .reg .f32 p, e; mul.rn.f32 p, $2, $3; sub.rn.f32 e, $1, p; mul.rn.f32 $0, e, $4; }",
        constraints="=f,f,f,f,f",
        args=[value, decay, projection, beta],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _prefix(x, C: tl.constexpr):
    rows = tl.arange(0, C)
    out = tl.full((C,), 0.0, tl.float32)
    running = tl.full((), 0.0, tl.float32)
    for i in range(C):
        value = tl.sum(tl.gather(x, tl.full((1,), i, tl.int32), 0), 0)
        running = running + value
        out = tl.where(rows == i, running, out)
    return out


@triton.jit
def _pair_rows(x, PREPARED: tl.constexpr):
    M: tl.constexpr = x.shape[0]
    N: tl.constexpr = x.shape[1]
    if N == 16:
        return tl.sum(tl.reshape(x, (M // 2, 2, N)), 1)
    if not PREPARED:
        # The same adjacent-pair tree with a lower-latency decode layout.
        even = tl.broadcast_to((2 * tl.arange(0, M // 2))[:, None], (M // 2, N))
        return tl.gather(x, even, 0) + tl.gather(x, even + 1, 0)
    # Explicit splits reduce register traffic in the parallel preparation grid.
    left, right = tl.split(tl.permute(tl.reshape(x, (M // 2, 2, N)), (0, 2, 1)))
    return left + right


@triton.jit
def _ordered_row_sum(x, PREPARED: tl.constexpr):
    # tl.sum over the complete row axis can use a different addition tree in
    # factor preparation and incremental inference. Pair adjacent logical rows
    # explicitly, independent of their distribution across lanes and warps.
    M: tl.constexpr = x.shape[0]
    for _ in tl.static_range(M.bit_length() - 1):
        x = _pair_rows(x, PREPARED)
    return tl.sum(x, 0)


@triton.jit
def _append_factor(a, factor, start, end, C: tl.constexpr, PREPARED: tl.constexpr = False):
    cs = tl.arange(0, C)
    for i in range(start, end):
        ai = tl.sum(tl.gather(a.to(tl.float32), tl.full((1, C), i, tl.int32), 0), 0)
        ti = _ordered_row_sum(ai[:, None] * factor.to(tl.float32), PREPARED)
        ti = (ti + (cs == i).to(tl.float32)).to(tl.bfloat16)
        factor = tl.where(cs[:, None] == i, ti[None, :], factor).to(tl.bfloat16)
    return factor


@triton.jit
def _block_and_head(N, R: tl.constexpr, C: tl.constexpr):
    # Flatten both dimensions onto grid X. Either a long sequence or a large
    # bucket of short sequences can exceed CUDA's 65,535-program grid Y limit.
    blocks = tl.cdiv(N * R, C)
    pid = tl.program_id(0)
    return pid % blocks, (pid // blocks).to(tl.int64)


@triton.jit(do_not_specialize=["N"])
def _prepare(
    K, G, Beta, Trans, Prefix, N, H: tl.constexpr, D: tl.constexpr, R: tl.constexpr, C: tl.constexpr
):
    block, bh = _block_and_head(N, R, C)
    batch, head = bh // H, bh % H
    cs = tl.arange(0, C)
    ds = tl.arange(0, D)
    row = block * C + cs
    valid = row < N * R
    token = row // R
    rid = row % R
    base = ((batch * N + token) * R + rid) * H + head
    keys = tl.load(K + base[:, None] * D + ds[None, :], valid[:, None], other=0)
    beta = tl.load(Beta + base, valid, other=0)
    gates = tl.load(G + (batch * N + token) * H + head, valid & (rid == 0), other=0)
    p = _prefix(gates, C)
    ratio = tl.exp(tl.where(cs[:, None] >= cs[None, :], p[:, None] - p[None, :], 0.0))
    gram = tl.dot(keys, tl.trans(keys))
    a = tl.where(cs[:, None] > cs[None, :], -beta[:, None] * ratio * gram, 0.0).to(tl.bfloat16)
    factor = tl.full((C, C), 0.0, tl.bfloat16)
    factor = _append_factor(a, factor, 0, tl.minimum(C, N * R - block * C), C, True)
    ti = (batch * tl.cdiv(N * R, C) + block) * H + head
    tl.store(Prefix + ti * C + cs, p)
    tl.store(Trans + ti * C * C + cs[:, None] * C + cs[None, :], factor)


@triton.jit
def _store_cache(
    cache,
    strides: tl.constexpr,
    slot,
    head,
    state,
    keys,
    gates,
    factor,
    rhs,
    pos,
    C: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    BV: tl.constexpr,
    write_state=True,
):
    State, Keys, Gates, Factors, Rhs, Cursor = cache
    SS: tl.constexpr = strides[0]
    KS: tl.constexpr = strides[1]
    GS: tl.constexpr = strides[2]
    FS: tl.constexpr = strides[3]
    HS: tl.constexpr = strides[4]
    CS: tl.constexpr = strides[5]
    cs, ds = tl.arange(0, C), tl.arange(0, D)
    vs = tl.program_id(1) * BV + tl.arange(0, BV)
    # Cache slabs can exceed 2**31 elements; promote before stride products.
    slot = slot.to(tl.int64)
    if write_state:
        tl.store(State + slot * SS + head * D * W + ds[:, None] * W + vs[None, :], state)
    valid = cs < pos
    if tl.program_id(1) == 0:
        tl.store(
            Keys + slot * KS + head * C * D + cs[:, None] * D + ds[None, :],
            tl.where(valid[:, None], keys, 0.0),
        )
        tl.store(Gates + slot * GS + head * C + cs, tl.where(valid, gates, 0.0))
        tl.store(
            Factors + slot * FS + head * C * C + cs[:, None] * C + cs[None, :],
            tl.where(valid[:, None], factor, 0.0),
        )
        tl.store(Cursor + slot * CS + head, pos)
    tl.store(
        Rhs + slot * HS + head * C * W + cs[:, None] * W + vs[None, :],
        tl.where(valid[:, None], rhs, 0.0),
    )


@triton.jit(do_not_specialize=["N"])
def _forward(
    Q,
    K,
    V,
    G,
    Beta,
    Slots,
    State,
    Keys,
    Gates,
    Factors,
    Rhs,
    Cursor,
    O,
    TapeS,
    TapeT,
    TapeH,
    TapeU,
    Prefix,
    Cu,
    Snapshots,
    SnapshotPositions,
    SnapshotCount,
    SNAPSHOT_STRIDES: tl.constexpr,
    CAPTURE: tl.constexpr,
    SS: tl.constexpr,
    KS: tl.constexpr,
    GS: tl.constexpr,
    FS: tl.constexpr,
    HS: tl.constexpr,
    CS: tl.constexpr,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    SCALE: tl.constexpr,
    TAPE: tl.constexpr,
    PREPARED: tl.constexpr,
    VARLEN: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    BV: tl.constexpr,
):
    # Request-local arithmetic stays narrow when the input shape bounds it.
    # Cache/tape addresses are promoted separately before stride products.
    offset_dtype: tl.constexpr = tl.int64 if WIDE_OFFSETS else tl.int32
    bh = tl.program_id(0).to(tl.int64)
    batch, head = bh // H, bh % H
    if VARLEN:
        input_start = tl.load(Cu + batch).to(tl.int64)
        count = (tl.load(Cu + batch + 1) - input_start).to(offset_dtype)
    else:
        input_start = batch * N
        count = N.to(offset_dtype)
    slot = tl.load(Slots + batch).to(tl.int64)
    if slot < 0:
        if not VARLEN:
            for token in range(count):
                tl.store(O + ((input_start + token) * H + head) * W + tl.arange(0, W), 0.0)
        return
    sh = head
    cs = tl.arange(0, C)
    ds = tl.arange(0, D)
    vs = tl.program_id(1) * BV + tl.arange(0, BV)
    so = slot * SS + sh * D * W + ds[:, None] * W + vs[None, :]
    state = tl.load(State + so)
    if PREPARED:
        # Prepared scans start at a fresh block boundary. Value tiles own
        # disjoint state/RHS columns; their shared cache fields have one writer.
        pos = 0
        keys = tl.full((C, D), 0.0, tl.bfloat16)
        gates = tl.full((C,), 0.0, tl.float32)
        factor = tl.full((C, C), 0.0, tl.bfloat16)
        rhs = tl.full((C, BV), 0.0, tl.bfloat16)
    else:
        pos = tl.load(Cursor + slot * CS + sh)
        keys = tl.load(Keys + slot * KS + sh * C * D + cs[:, None] * D + ds[None, :])
        gates = tl.load(Gates + slot * GS + sh * C + cs)
        factor = tl.load(Factors + slot * FS + sh * C * C + cs[:, None] * C + cs[None, :])
        rhs = tl.load(Rhs + slot * HS + sh * C * W + cs[:, None] * W + vs[None, :])
    initial_pos = pos
    if CAPTURE:
        real_count = tl.load(SnapshotCount)
        lo, hi = 0, real_count
        while lo < hi:
            mid = (lo + hi) // 2
            position = tl.load(SnapshotPositions + mid)
            after = position > input_start
            hi = tl.where(after, mid, hi)
            lo = tl.where(after, lo, mid + 1)
        snapshot_index = lo
        snapshot_position = tl.load(
            SnapshotPositions + snapshot_index, snapshot_index < real_count, other=0
        )
        snapshot_end = tl.where(
            (snapshot_index < real_count) & (snapshot_position <= input_start + count),
            (snapshot_position - input_start).to(offset_dtype) * R,
            count * R + 1,
        )
    offset = tl.full((), 0, offset_dtype)
    block = 0
    while offset < count * R:
        take = tl.minimum(C - pos, count * R - offset)
        if CAPTURE:
            take = tl.minimum(take, snapshot_end - offset)
        # A block-local index is bounded by C, even when request offsets are 64-bit.
        end = pos + take.to(tl.int32)
        new = (cs >= pos) & (cs < end)
        old = cs < pos
        update = offset + cs - pos
        token = update // R
        r = update % R
        base = ((input_start + token) * R + r) * H + head
        key = tl.load(K + base[:, None] * D + ds[None, :], new[:, None], other=0)
        value = tl.load(V + base[:, None] * W + vs[None, :], new[:, None], other=0)
        beta = tl.load(Beta + base, new, other=0)
        gate = tl.load(G + (input_start + token) * H + head, new & (r == 0), other=0)
        query = tl.load(
            Q + ((input_start + token) * H + head)[:, None] * D + ds[None, :],
            (new & (r == R - 1))[:, None],
            other=0,
        )
        keys = tl.where(new[:, None], key, tl.where(old[:, None], keys, 0.0)).to(tl.bfloat16)
        gates = tl.where(new, gate, tl.where(old, gates, 0.0))
        factor = tl.where(old[:, None], factor, 0.0).to(tl.bfloat16)
        rhs = tl.where(old[:, None], rhs, 0.0).to(tl.bfloat16)
        if PREPARED:
            ti = (batch * tl.cdiv(N * R, C) + block) * H + head
            p = tl.load(Prefix + ti * C + cs)
        else:
            p = _prefix(gates, C)
        decay = tl.exp(p)
        ratio = tl.exp(tl.where(cs[:, None] >= cs[None, :], p[:, None] - p[None, :], 0.0))
        if PREPARED:
            factor = tl.load(TapeT + ti * C * C + cs[:, None] * C + cs[None, :])
        else:
            gram = tl.dot(keys, tl.trans(keys))
            a = tl.where(cs[:, None] > cs[None, :], -beta[:, None] * ratio * gram, 0.0).to(
                tl.bfloat16
            )
            factor = _append_factor(a, factor, pos, end, C)
        sb = state.to(tl.bfloat16)
        projection = tl.dot(keys, sb)
        fresh_rhs = _right_hand_side(
            value.to(tl.float32), decay[:, None], projection, beta[:, None]
        ).to(tl.bfloat16)
        rhs = tl.where(new[:, None], fresh_rhs, rhs).to(tl.bfloat16)
        u = tl.dot(factor, rhs).to(tl.bfloat16)
        if not PREPARED:
            qstate = tl.dot(query, sb)
            qk = tl.dot(query, tl.trans(keys))
            weights = tl.where(cs[:, None] >= cs[None, :], ratio * qk, 0.0).to(tl.bfloat16)
            output = ((decay[:, None] * qstate + tl.dot(weights, u)) * SCALE).to(tl.bfloat16)
            tl.store(
                O + ((input_start + token) * H + head)[:, None] * W + vs[None, :],
                output,
                (new & (r == R - 1))[:, None],
            )
        if PREPARED:
            tl.store(TapeS + ti * D * W + ds[:, None] * W + vs[None, :], state)
            if TAPE:
                tl.store(TapeH + ti * C * W + cs[:, None] * W + vs[None, :], rhs)
            tl.store(TapeU + ti * C * W + cs[:, None] * W + vs[None, :], u)
        if end == C:
            last = tl.sum(tl.where(cs == C - 1, p, 0.0), 0)
            f = (keys.to(tl.float32) * tl.exp(last - p)[:, None]).to(tl.bfloat16)
            state = state * tl.exp(last) + tl.dot(tl.trans(f), u)
            pos = 0
        else:
            pos = end
        offset += take
        block += 1
        if CAPTURE:
            if offset == snapshot_end:
                _store_cache(
                    Snapshots,
                    SNAPSHOT_STRIDES,
                    snapshot_index,
                    head,
                    state,
                    keys,
                    gates,
                    factor,
                    rhs,
                    pos,
                    C,
                    D,
                    W,
                    BV,
                )
                snapshot_index += 1
                snapshot_position = tl.load(
                    SnapshotPositions + snapshot_index, snapshot_index < real_count, other=0
                )
                snapshot_end = tl.where(
                    (snapshot_index < real_count) & (snapshot_position <= input_start + count),
                    (snapshot_position - input_start).to(offset_dtype) * R,
                    count * R + 1,
                )
    _store_cache(
        (State, Keys, Gates, Factors, Rhs, Cursor),
        (SS, KS, GS, FS, HS, CS),
        slot,
        head,
        state,
        keys,
        gates,
        factor,
        rhs,
        pos,
        C,
        D,
        W,
        BV,
        # A partial-block append leaves the FP32 boundary unchanged.
        write_state=initial_pos + count * R >= C,
    )


@triton.jit(do_not_specialize=["N"])
def _outputs(
    Q,
    K,
    Prefix,
    TapeS,
    TapeU,
    O,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    SCALE: tl.constexpr,
):
    block, bh = _block_and_head(N, R, C)
    batch, head = bh // H, bh % H
    cs, ds, vs = tl.arange(0, C), tl.arange(0, D), tl.arange(0, W)
    row = block * C + cs
    valid = row < N * R
    token, rid = row // R, row % R
    base = ((batch * N + token) * R + rid) * H + head
    key = tl.load(K + base[:, None] * D + ds[None, :], valid[:, None], other=0)
    QC: tl.constexpr = 16 if C == 32 and R >= 2 else C
    if QC != C:
        qcs = R - 1 - (block * C) % R + tl.arange(0, QC) * R
    else:
        qcs = cs
    qrow = block * C + qcs
    qtoken = qrow // R
    qvalid = (qcs < C) & (qrow < N * R) & (qrow % R == R - 1)
    q = tl.load(
        Q + ((batch * N + qtoken) * H + head)[:, None] * D + ds[None, :], qvalid[:, None], other=0
    )
    ti = (batch * tl.cdiv(N * R, C) + block) * H + head
    state = tl.load(TapeS + ti * D * W + ds[:, None] * W + vs[None, :]).to(tl.bfloat16)
    u = tl.load(TapeU + ti * C * W + cs[:, None] * W + vs[None, :])
    p = tl.load(Prefix + ti * C + cs)
    qp = tl.gather(p, tl.minimum(qcs, C - 1), 0)
    decay = tl.exp(qp)
    ratio = tl.exp(tl.where(qcs[:, None] >= cs[None, :], qp[:, None] - p[None, :], 0.0))
    qstate = tl.dot(q, state)
    qk = tl.dot(q, tl.trans(key))
    weight = tl.where(qcs[:, None] >= cs[None, :], ratio * qk, 0.0).to(tl.bfloat16)
    output = ((decay[:, None] * qstate + tl.dot(weight, u)) * SCALE).to(tl.bfloat16)
    tl.store(
        O + ((batch * N + qtoken) * H + head)[:, None] * W + vs[None, :], output, qvalid[:, None]
    )


@dataclass
class GDPCache:
    """Complete logical cache. Move/reset all fields together, never state alone."""

    state: torch.Tensor
    keys: torch.Tensor
    gates: torch.Tensor
    factors: torch.Tensor
    rhs: torch.Tensor
    cursor: torch.Tensor

    @classmethod
    def allocate(
        cls,
        slots: int,
        heads: int,
        key_dim: int,
        value_dim: int,
        *,
        block_size: int = 16,
        device: str | torch.device = "cuda",
    ) -> "GDPCache":
        """Allocate zeros for independent sequences, with no implicit slot sharing."""
        if (
            block_size not in (16, 32)
            or key_dim not in (16, 32, 64, 128)
            or value_dim not in (16, 32, 64, 128)
        ):
            raise ValueError("Supported C=16/32 and K,V=16/32/64/128")

        storage = torch.zeros(
            (slots, cls.storage_size(heads, key_dim, value_dim, block_size)),
            device=device,
            dtype=torch.float32,
        )
        return cls.from_storage(storage, heads, key_dim, value_dim, block_size)

    @staticmethod
    def _field_specs(heads: int, key_dim: int, value_dim: int, block_size: int):
        """One layout definition for allocation, packed views, and validation."""
        c = block_size
        return (
            ((heads, key_dim, value_dim), torch.float32),
            ((heads, c, key_dim), torch.bfloat16),
            ((heads, c), torch.float32),
            ((heads, c, c), torch.bfloat16),
            ((heads, c, value_dim), torch.bfloat16),
            ((heads,), torch.int32),
        )

    @staticmethod
    def _field_sizes(specs):
        """Sizes of the cache fields in FP32 slab elements."""
        sizes = [math.prod(shape) * dtype.itemsize for shape, dtype in specs]
        if any(size % 4 for size in sizes):
            raise ValueError("Cache fields must be aligned to four bytes")
        return [size // 4 for size in sizes]

    @classmethod
    def storage_size(cls, heads: int, key_dim: int, value_dim: int, block_size: int = 16) -> int:
        """Return FP32 storage elements for one complete request cache."""
        return sum(cls._field_sizes(cls._field_specs(heads, key_dim, value_dim, block_size)))

    @classmethod
    def from_storage(
        cls, storage: torch.Tensor, heads: int, key_dim: int, value_dim: int, block_size: int = 16
    ) -> "GDPCache":
        """View one FP32 request slab without copies; allocator owns its lifecycle."""
        specs = cls._field_specs(heads, key_dim, value_dim, block_size)
        sizes = cls._field_sizes(specs)
        if (
            storage.ndim != 2
            or storage.shape[1] != sum(sizes)
            or storage.dtype != torch.float32
            or not storage.is_contiguous()
        ):
            raise ValueError("Expected contiguous FP32 [slots,complete_cache_size]")
        return cls(
            *(
                field.view(dtype).unflatten(-1, shape)
                for field, (shape, dtype) in zip(storage.split(sizes, dim=1), specs)
            )
        )

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Return every logical cache field in its kernel argument order."""
        return self.state, self.keys, self.gates, self.factors, self.rhs, self.cursor

    def reset(self, slots: torch.Tensor) -> None:
        """Release/reset selected slots before assigning them a new sequence."""
        for tensor in self.tensors():
            tensor.index_fill_(0, slots, 0)

    def snapshot(self, slots: torch.Tensor) -> "GDPCache":
        """Copy selected complete request states, including partially built blocks."""
        return GDPCache(*(x.index_select(0, slots) for x in self.tensors()))

    def restore(self, slots: torch.Tensor, snapshot: "GDPCache") -> None:
        """Restore complete snapshots for prefix reuse or speculative rollback."""
        for target, source in zip(self.tensors(), snapshot.tensors()):
            if (
                source.shape != (slots.numel(), *target.shape[1:])
                or source.dtype != target.dtype
                or source.device != target.device
            ):
                raise ValueError("Snapshot must match cache format and selected slots")
        for target, source in zip(self.tensors(), snapshot.tensors()):
            target.index_copy_(0, slots, source)


def _validate(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cache: GDPCache,
    slots: torch.Tensor,
    requests: int | None = None,
) -> tuple[int, int, int, int, int]:
    if q.ndim != 4:
        raise ValueError("q shape must be [B,T,H,K]")
    b, t, h, d = q.shape
    if k.ndim != 5 or v.ndim != 5:
        raise ValueError("k/v shapes must be [B,T,R,H,D/V]")
    r, w = k.shape[2], v.shape[-1]
    if (
        min(b, t, h, r) < 1
        or k.shape != (b, t, r, h, d)
        or v.shape != (b, t, r, h, w)
        or g.shape != (b, t, h)
        or beta.shape != (b, t, r, h)
        or cache.state.shape[1:] != (h, d, w)
        or slots.shape != (b if requests is None else requests,)
    ):
        raise ValueError("Inconsistent GDP/cache shapes")
    for x, dtype in (
        (q, torch.bfloat16),
        (k, torch.bfloat16),
        (v, torch.bfloat16),
        (g, torch.float32),
        (beta, torch.float32),
        (slots, torch.int32),
    ):
        if not x.is_cuda or x.device != q.device or x.dtype != dtype or not x.is_contiguous():
            raise ValueError(
                "Inputs must be contiguous on one CUDA device: q/k/v BF16, g/beta FP32, slots int32"
            )
    count = cache.state.shape[0]
    c = cache.keys.shape[2]
    if c not in (16, 32) or d not in (16, 32, 64, 128) or w not in (16, 32, 64, 128):
        raise ValueError("Supported C=16/32 and K,V=16/32/64/128")
    specs = cache._field_specs(h, d, w, c)
    for x, (shape, dtype) in zip(cache.tensors(), specs):
        if (
            x.shape != (count, *shape)
            or x.dtype != dtype
            or x.device != q.device
            or count < 1
            or not x[0].is_contiguous()
        ):
            raise ValueError("Invalid cache shape/dtype/device/strides")
    return b, t, h, d, w


def _run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cache: GDPCache,
    slots: torch.Tensor,
    *,
    scale: float,
    tape: bool = False,
    prepared: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    snapshots: GDPCache | None = None,
    snapshot_positions: torch.Tensor | None = None,
    snapshot_count: torch.Tensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    requests = slots.numel() if cu_seqlens is not None else q.shape[0]
    b, t, h, d, w = _validate(q, k, v, g, beta, cache, slots, requests)
    prepared = prepared or tape
    if cu_seqlens is not None and prepared:
        raise ValueError("Packed inference uses the incremental path")
    capture = snapshots is not None
    if capture:
        if cu_seqlens is None or prepared:
            raise ValueError("Prefix snapshots require packed incremental inference")
        _validate(q, k, v, g, beta, snapshots, slots, requests)
        if (
            snapshot_positions is None
            or snapshot_count is None
            or snapshot_positions.ndim != 1
            or snapshot_positions.dtype != torch.int32
            or snapshot_positions.device != q.device
            or not snapshot_positions.is_contiguous()
            or snapshot_positions.numel() > snapshots.state.shape[0]
            or snapshot_count.shape != (1,)
            or snapshot_count.dtype != torch.int32
            or snapshot_count.device != q.device
            or not snapshot_count.is_contiguous()
            or snapshots.keys.shape[2] != cache.keys.shape[2]
        ):
            raise ValueError(
                "Prefix snapshots require matching cache and int32 CUDA positions/count"
            )
    elif snapshot_positions is not None or snapshot_count is not None:
        raise ValueError("Snapshot positions/count require an output cache")
    c = cache.keys.shape[2]
    nb = triton.cdiv(t * k.shape[2], c)
    if prepared:
        # Readout consumes BF16 state; only backward needs the FP32 boundary tape.
        boundary_state = torch.empty(
            (b, nb, h, d, w), device=q.device, dtype=torch.float32 if tape else torch.bfloat16
        )
        factor = torch.empty((b, nb, h, c, c), device=q.device, dtype=torch.bfloat16)
        updates = torch.empty((b, nb, h, c, w), device=q.device, dtype=torch.bfloat16)
        rhs = torch.empty_like(updates) if tape else q
        prefix = torch.empty((b, nb, h, c), device=q.device, dtype=torch.float32)
        _prepare[(b * h * nb,)](
            k, g, beta, factor, prefix, t, h, d, k.shape[2], c, num_warps=1, enable_fp_fusion=False
        )
    else:
        # The incremental specialization elides all tape accesses.
        boundary_state = factor = rhs = updates = prefix = q
    # In a graph bucket, packed offsets cover only the live prefix. Inactive
    # slots and rows after the last offset have no writer in the packed scan.
    shape = (b, t, h, w)
    out = q.new_zeros(shape) if cu_seqlens is not None else q.new_empty(shape)
    forward_tile = min(w, 16) if prepared and b * h < 128 else w
    _forward[(requests * h, triton.cdiv(w, forward_tile))](
        q,
        k,
        v,
        g,
        beta,
        slots,
        *cache.tensors(),
        out,
        boundary_state,
        factor,
        rhs,
        updates,
        prefix,
        q if cu_seqlens is None else cu_seqlens,
        cache.tensors() if snapshots is None else snapshots.tensors(),
        q if snapshot_positions is None else snapshot_positions,
        slots if snapshot_count is None else snapshot_count,
        tuple(x.stride(0) for x in (cache if snapshots is None else snapshots).tensors()),
        capture,
        *(x.stride(0) for x in cache.tensors()),
        t,
        h,
        d,
        w,
        k.shape[2],
        c,
        scale,
        tape,
        prepared,
        cu_seqlens is not None,
        t * k.shape[2] + c >= 2**31,
        forward_tile,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if prepared:
        _outputs[(b * h * nb,)](
            q,
            k,
            prefix,
            boundary_state,
            updates,
            out,
            t,
            h,
            d,
            w,
            k.shape[2],
            c,
            scale,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out, (boundary_state, factor, rhs, updates, prefix)


def append(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cache: GDPCache,
    *,
    slots: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Append whole real tokens to independent slots, including partial blocks.

    Active slots must be unique and in range; -1 lanes are inert and output zero.
    The caller owns slot scheduling, allowing CUDA graph replay without CPU sync.
    Use train() for autograd; this operation mutates the supplied cache.
    """
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, g, beta)):
        raise ValueError("append mutates inference cache; use train for gradients")
    if torch.is_grad_enabled() and any(x.requires_grad for x in cache.tensors()):
        raise ValueError("Inference cache must not require gradients")
    if slots is None:
        if q.shape[0] > cache.state.shape[0]:
            raise ValueError("Default slots exceed cache capacity")
        slots = torch.arange(q.shape[0], device=q.device, dtype=torch.int32)
    return _run(
        q, k, v, g, beta, cache, slots, scale=q.shape[-1] ** -0.5 if scale is None else scale
    )[0]


def append_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cache: GDPCache,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    *,
    scale: float | None = None,
    snapshots: GDPCache | None = None,
    snapshot_positions: torch.Tensor | None = None,
    snapshot_count: torch.Tensor | None = None,
) -> torch.Tensor:
    """Append variable-length slices with device metadata, safe for CUDA graphs.

    Input batch is one and the token axis concatenates request slices. Caller
    supplies int32 offsets [requests+1] partitioning the live token prefix in order,
    including zero-length slices, and unique active slot IDs (-1 is inactive).
    Trailing padding rows produce zero output.
    Slot IDs and offset *values* are a scheduler contract; they are not copied to
    the CPU for validation. Every slice resumes its own partial-block cursor.

    Optional snapshots write complete cache rows at sorted packed token-end
    positions. snapshot_count is a device int32 scalar; only that many entries
    are read, allowing zero-hit CUDA graph warmup and changing hits on replay.
    Positions belong to (sequence_start, sequence_end], and snapshot row i
    corresponds to snapshot_positions[i]. Partial blocks are preserved.
    """
    if (
        q.shape[0] != 1
        or cu_seqlens.ndim != 1
        or cu_seqlens.numel() != slots.numel() + 1
        or cu_seqlens.dtype != torch.int32
        or cu_seqlens.device != q.device
        or not cu_seqlens.is_contiguous()
        or slots.numel() == 0
    ):
        raise ValueError("Packed input requires B=1, int32 CUDA offsets and matching slots")
    if torch.is_grad_enabled() and any(
        x.requires_grad for x in (q, k, v, g, beta, *cache.tensors())
    ):
        raise ValueError("Packed append mutates inference cache; use train for gradients")
    return _run(
        q,
        k,
        v,
        g,
        beta,
        cache,
        slots,
        scale=q.shape[-1] ** -0.5 if scale is None else scale,
        cu_seqlens=cu_seqlens,
        snapshots=snapshots,
        snapshot_positions=snapshot_positions,
        snapshot_count=snapshot_count,
    )[0]


@triton.jit
def _grad_dot(a, b):
    # Preserve FP32 operand residuals with native BF16 tensor-core products.
    # Most gradient products have one exact BF16 operand: omit its zero residual
    # explicitly so the compiler does not allocate registers or issue an MMA.
    ah, bh = a.to(tl.bfloat16), b.to(tl.bfloat16)
    result = tl.dot(ah, bh)
    if a.dtype != tl.bfloat16:
        al = (a.to(tl.float32) - ah.to(tl.float32)).to(tl.bfloat16)
        result += tl.dot(al, bh)
    if b.dtype != tl.bfloat16:
        bl = (b.to(tl.float32) - bh.to(tl.float32)).to(tl.bfloat16)
        result += tl.dot(ah, bl)
    return result


@triton.jit(do_not_specialize=["N"])
def _local_backward(
    Q,
    K,
    V,
    Prefix,
    Beta,
    TapeS,
    TapeT,
    TapeH,
    TapeU,
    TapeDS,
    DO,
    DU,
    DQ,
    DK,
    DV,
    DBeta,
    DT,
    DP,
    DR,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    SCALE: tl.constexpr,
    BV: tl.constexpr,
):
    block, bh = _block_and_head(N, R, C)
    part = tl.program_id(1).to(tl.int64)
    batch, head = bh // H, bh % H
    cs, ds, vs = tl.arange(0, C), tl.arange(0, D), part * BV + tl.arange(0, BV)
    nb = tl.cdiv(N * R, C)
    span = tl.num_programs(0).to(tl.int64) // nb
    ti = (batch * nb + block) * H + head
    DQ += part * span * N * D
    DK += part * span * N * R * D
    DR += part * span * nb * C * C
    DBeta += part * span * N * R
    DT += part * span * nb * C * C
    DP += part * span * nb * C
    row = block * C + cs
    valid = row < N * R
    token, rid = row // R, row % R
    base = ((batch * N + token) * R + rid) * H + head
    key = tl.load(K + base[:, None] * D + ds[None, :], valid[:, None], other=0)
    QC: tl.constexpr = 16 if C == 32 and R >= 2 else C
    if QC != C:
        qcs = R - 1 - (block * C) % R + tl.arange(0, QC) * R
    else:
        qcs = cs
    qrow = block * C + qcs
    qtoken = qrow // R
    qvalid = (qcs < C) & (qrow < N * R) & (qrow % R == R - 1)
    q = tl.load(
        Q + ((batch * N + qtoken) * H + head)[:, None] * D + ds[None, :], qvalid[:, None], other=0
    )
    do = (
        tl.load(
            DO + ((batch * N + qtoken) * H + head)[:, None] * W + vs[None, :],
            qvalid[:, None],
            other=0,
        ).to(tl.float32)
        * SCALE
    )
    state = tl.load(TapeS + ti * D * W + ds[:, None] * W + vs[None, :])
    sb = state.to(tl.bfloat16)
    u = tl.load(TapeU + ti * C * W + cs[:, None] * W + vs[None, :])
    p = tl.load(Prefix + ti * C + cs)
    decay = tl.exp(p)
    qp = tl.gather(p, tl.minimum(qcs, C - 1), 0)
    qdecay = tl.exp(qp)
    ratio = tl.exp(tl.where(qcs[:, None] >= cs[None, :], qp[:, None] - p[None, :], 0.0))
    qstate = tl.dot(q, sb)
    qk = tl.dot(q, tl.trans(key))
    causal = qcs[:, None] >= cs[None, :]
    dw = _grad_dot(do, tl.trans(u))
    dw = tl.where(causal, dw, 0.0)
    dqs = do * qdecay[:, None]
    dq = _grad_dot(dqs, tl.trans(sb))
    dqk = dw * ratio
    dq += _grad_dot(dqk, key)
    dk = _grad_dot(tl.trans(dqk), q)
    dratio = dw * qk
    dpq = tl.sum(do * qstate, 1) * qdecay
    if QC != C:
        qi = tl.maximum(cs - (R - 1 - (block * C) % R), 0) // R
        dratio = tl.where(
            (rid == R - 1)[:, None], tl.gather(dratio, tl.broadcast_to(qi[:, None], (C, C)), 0), 0.0
        )
        dp = tl.where(rid == R - 1, tl.gather(dpq, qi, 0), 0.0)
    else:
        dp = dpq
    tl.store(DQ + ((batch * N + qtoken) * H + head)[:, None] * D + ds[None, :], dq, qvalid[:, None])
    if (block + 1) * C <= N * R:
        dstate = tl.load(TapeDS + ti * D * W + ds[:, None] * W + vs[None, :])
        last = tl.sum(tl.where(cs == C - 1, p, 0.0), 0)
        e = tl.exp(last - p)
        df = _grad_dot(u, tl.trans(dstate))
        dk += df * e[:, None]
        de = tl.sum(df * key.to(tl.float32), 1) * e
        dp -= de
        dlast = tl.sum(de, 0) + tl.sum(tl.sum(dstate * state, 1), 0) * tl.exp(last)
        dp += tl.where(cs == C - 1, dlast, 0.0)
    tl.store(DR + ti * C * C + cs[:, None] * C + cs[None, :], dratio)
    trans = tl.load(TapeT + ti * C * C + cs[:, None] * C + cs[None, :])
    rhs = tl.load(TapeH + ti * C * W + cs[:, None] * W + vs[None, :])
    du = tl.load(DU + ti * C * W + cs[:, None] * W + vs[None, :])
    dt = _grad_dot(du, tl.trans(rhs))
    tl.store(DT + ti * C * C + cs[:, None] * C + cs[None, :], dt)
    dh = _grad_dot(tl.trans(trans), du)
    val = tl.load(V + base[:, None] * W + vs[None, :], valid[:, None], other=0)
    beta = tl.load(Beta + base, valid, other=0)
    projection = tl.dot(key, sb)
    dbeta = tl.sum(dh * (val.to(tl.float32) - decay[:, None] * projection), 1)
    dv = dh * beta[:, None]
    dproj = -dv * decay[:, None]
    dp += tl.sum(-dv * projection, 1) * decay
    dk += _grad_dot(dproj, tl.trans(sb))
    tl.store(DP + ti * C + cs, dp)
    tl.store(DK + base[:, None] * D + ds[None, :], dk, valid[:, None])
    tl.store(DV + base[:, None] * W + vs[None, :], dv, valid[:, None])
    tl.store(DBeta + base, dbeta, valid)


@triton.jit(do_not_specialize=["N"])
def _factor_backward(
    K,
    Prefix,
    Beta,
    TapeT,
    DT,
    DP,
    DR,
    DKPartial,
    DK,
    DBPartial,
    DBeta,
    DG,
    DQPartial,
    DQ,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    PARTS: tl.constexpr,
):
    block, bh = _block_and_head(N, R, C)
    batch, head = bh // H, bh % H
    cs, ds = tl.arange(0, C), tl.arange(0, D)
    row = block * C + cs
    valid = row < N * R
    token, rid = row // R, row % R
    base = ((batch * N + token) * R + rid) * H + head
    ti = (batch * tl.cdiv(N * R, C) + block) * H + head
    key = tl.load(K + base[:, None] * D + ds[None, :], valid[:, None], other=0)
    beta = tl.load(Beta + base, valid, other=0)
    trans = tl.load(TapeT + ti * C * C + cs[:, None] * C + cs[None, :])
    dt = tl.load(DT + ti * C * C + cs[:, None] * C + cs[None, :])
    dratio = tl.load(DR + ti * C * C + cs[:, None] * C + cs[None, :])
    dp = tl.load(DP + ti * C + cs)
    dk = tl.load(DKPartial + base[:, None] * D + ds[None, :], valid[:, None], other=0)
    dbeta = tl.load(DBPartial + base, valid, other=0)
    qbase = ((batch * N + token) * H + head)[:, None] * D + ds[None, :]
    qvalid = (valid & (rid == R - 1))[:, None]
    dq = tl.full((C, D), 0.0, tl.float32)
    if PARTS > 1:
        dq = tl.load(DQPartial + qbase, qvalid, other=0)
    nb = tl.cdiv(N * R, C)
    span = tl.num_programs(0).to(tl.int64) // nb
    for part in range(1, PARTS):
        dt += tl.load(DT + part * span * nb * C * C + ti * C * C + cs[:, None] * C + cs[None, :])
        dratio += tl.load(
            DR + part * span * nb * C * C + ti * C * C + cs[:, None] * C + cs[None, :]
        )
        dp += tl.load(DP + part * span * nb * C + ti * C + cs)
        dk += tl.load(
            DKPartial + part * span * N * R * D + base[:, None] * D + ds[None, :],
            valid[:, None],
            other=0,
        )
        dbeta += tl.load(DBPartial + part * span * N * R + base, valid, other=0)
        dq += tl.load(DQPartial + part * span * N * D + qbase, qvalid, other=0)
    if PARTS > 1:
        tl.store(DQ + qbase, dq, qvalid)
    p = tl.load(Prefix + ti * C + cs)
    ratio = tl.exp(tl.where(cs[:, None] >= cs[None, :], p[:, None] - p[None, :], 0.0))
    gram = tl.dot(key, tl.trans(key))
    strict = (cs[:, None] > cs[None, :]) & valid[:, None]
    a = tl.where(strict, -beta[:, None] * ratio * gram, 0.0).to(tl.bfloat16)
    # Merge upper-triangular inverse blocks. Each stage solves one new
    # off-diagonal block without forming high powers of the full matrix.
    upper = tl.trans(a)
    inverse = (cs[:, None] == cs[None, :]).to(tl.float32)
    for level in tl.static_range(0, 5 if C == 32 else 4):
        half = 1 << level
        cross = (
            (cs[:, None] // (2 * half) == cs[None, :] // (2 * half))
            & (cs[:, None] % (2 * half) < half)
            & (cs[None, :] % (2 * half) >= half)
        )
        off = tl.where(cross, upper, 0.0).to(tl.bfloat16)
        inverse = inverse + _grad_dot(inverse, _grad_dot(off, inverse))
    up = _grad_dot(inverse, dt)
    da = _grad_dot(up, tl.trans(trans))
    da = tl.where(strict, da, 0.0)
    dbeta += tl.sum(-da * ratio * gram, 1)
    dgram = -da * beta[:, None] * ratio
    dratio += -da * beta[:, None] * gram
    dk += _grad_dot(dgram + tl.trans(dgram), key)
    drp = dratio * ratio
    dp += tl.sum(drp, 1) - tl.sum(drp, 0)
    dg = tl.cumsum(dp, 0, reverse=True)
    tl.store(DK + base[:, None] * D + ds[None, :], dk, valid[:, None])
    tl.store(DBeta + base, dbeta, valid)
    tl.store(DG + (batch * N + token) * H + head, dg, valid & (rid == 0))


@triton.jit(do_not_specialize=["N"])
def _state_backward(
    Q,
    K,
    Prefix,
    Beta,
    TapeT,
    DO,
    DFinal,
    TapeDS,
    DU,
    DInitial,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    SCALE: tl.constexpr,
    BV: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    batch, head = bh // H, bh % H
    cs, ds, vs = (tl.arange(0, C), tl.arange(0, D), tl.program_id(1) * BV + tl.arange(0, BV))
    dstate = tl.load(DFinal + bh * D * W + ds[:, None] * W + vs[None, :])
    nb = tl.cdiv(N * R, C)
    for back in tl.range(nb, num_stages=2 if C == 32 else 3):
        block = nb - back - 1
        row = block * C + cs
        valid = row < N * R
        token, rid = row // R, row % R
        base = ((batch * N + token) * R + rid) * H + head
        key = tl.load(K + base[:, None] * D + ds[None, :], valid[:, None], other=0)
        QC: tl.constexpr = 16 if C == 32 and R >= 2 else C
        if QC != C:
            qcs = R - 1 - (block * C) % R + tl.arange(0, QC) * R
        else:
            qcs = cs
        qrow = block * C + qcs
        qtoken = qrow // R
        qvalid = (qcs < C) & (qrow < N * R) & (qrow % R == R - 1)
        q = tl.load(
            Q + ((batch * N + qtoken) * H + head)[:, None] * D + ds[None, :],
            qvalid[:, None],
            other=0,
        )
        beta = tl.load(Beta + base, valid, other=0)
        do = (
            tl.load(
                DO + ((batch * N + qtoken) * H + head)[:, None] * W + vs[None, :],
                qvalid[:, None],
                other=0,
            ).to(tl.float32)
            * SCALE
        )
        ti = (batch * nb + block) * H + head
        tl.store(TapeDS + ti * D * W + ds[:, None] * W + vs[None, :], dstate)
        trans = tl.load(TapeT + ti * C * C + cs[:, None] * C + cs[None, :])
        p = tl.load(Prefix + ti * C + cs)
        decay = tl.exp(p)
        qp = tl.gather(p, tl.minimum(qcs, C - 1), 0)
        qdecay = tl.exp(qp)
        ratio = tl.exp(tl.where(qcs[:, None] >= cs[None, :], qp[:, None] - p[None, :], 0.0))
        qk = tl.dot(q, tl.trans(key))
        weight = tl.where(qcs[:, None] >= cs[None, :], ratio * qk, 0.0).to(tl.bfloat16)
        du = _grad_dot(tl.trans(weight), do)
        if (block + 1) * C <= N * R:
            last = tl.sum(tl.where(cs == C - 1, p, 0.0), 0)
            f = (key.to(tl.float32) * tl.exp(last - p)[:, None]).to(tl.bfloat16)
            du += _grad_dot(f, dstate)
            dstate = dstate * tl.exp(last)
        tl.store(DU + ti * C * W + cs[:, None] * W + vs[None, :], du)
        dh = _grad_dot(tl.trans(trans), du)
        dproj = -(dh * beta[:, None]) * decay[:, None]
        dsb = _grad_dot(tl.trans(q), do * qdecay[:, None])
        dsb += _grad_dot(tl.trans(key), dproj)
        dstate += dsb

    tl.store(DInitial + bh * D * W + ds[:, None] * W + vs[None, :], dstate)


class _Train(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, initial, block_size, scale):
        """Run the taped scan from ``initial`` and return ``(output, boundary_state)``.

        ``boundary_state`` is the FP32 state committed at the last complete update
        block, not a state advanced through a trailing partial block. It is a view
        into this call's private cache, strided along the batch dimension when B > 1.
        """
        b, t, h, d = q.shape
        cache = GDPCache.allocate(b, h, d, v.shape[-1], block_size=block_size, device=q.device)
        cache.state.copy_(initial)
        slots = torch.arange(b, device=q.device, dtype=torch.int32)
        out, tape = _run(q, k, v, g, beta, cache, slots, scale=scale, tape=True)
        ctx.save_for_backward(q, k, v, g, beta, *tape)
        ctx.block_size, ctx.scale = block_size, scale
        return out, cache.state

    @staticmethod
    @once_differentiable
    def backward(ctx, do, dfinal):
        """Differentiate the rounded forward factorization, first order only.

        Every BF16 cast taken in forward (factors, right-hand sides, readout
        states) is treated as identity: backward reuses the saved rounded values
        and passes gradients through the casts unchanged. Products accumulate in
        FP32, keeping the residual of FP32 operands. ``dfinal`` is the gradient
        of the returned boundary state and seeds the reverse state scan.
        """
        q, k, v, g, beta, boundary_state, factor, rhs, updates, prefix = ctx.saved_tensors
        b, t, h, d = q.shape
        w = v.shape[-1]
        do = do.contiguous()
        dfinal = dfinal.contiguous()
        grads = tuple(torch.empty_like(x) for x in (q, k, v, g, beta))
        dinitial = torch.empty((b, h, d, w), device=q.device, dtype=torch.float32)
        nb = triton.cdiv(t * k.shape[2], ctx.block_size)
        dstate_tape = torch.empty_like(boundary_state)
        du = torch.empty_like(updates, dtype=torch.float32)
        large_tile = b * h >= 128 and w >= 64
        state_tile = min(w, 64 if large_tile else (16 if b * h < 128 else 32))
        _state_backward[(b * h, triton.cdiv(w, state_tile))](
            q,
            k,
            prefix,
            beta,
            factor,
            do,
            dfinal,
            dstate_tape,
            du,
            dinitial,
            t,
            h,
            d,
            w,
            k.shape[2],
            ctx.block_size,
            ctx.scale,
            state_tile,
            num_warps=4 if b * h < 128 or large_tile else 2,
            enable_fp_fusion=False,
        )
        parts = triton.cdiv(w, 64)
        dt = torch.empty(
            (parts, b, nb, h, ctx.block_size, ctx.block_size), device=q.device, dtype=torch.float32
        )
        dr = torch.empty_like(dt)
        dp = torch.empty((parts, b, nb, h, ctx.block_size), device=q.device, dtype=torch.float32)
        dk_partial = torch.empty((parts, *k.shape), device=q.device, dtype=torch.float32)
        # A single value tile owns the final query gradient; avoid a full
        # FP32 intermediate and its readback in the factor kernel.
        dq_partial = (
            grads[0].unsqueeze(0)
            if parts == 1
            else torch.empty((parts, *q.shape), device=q.device, dtype=torch.float32)
        )
        db_partial = torch.empty((parts, *beta.shape), device=q.device, dtype=torch.float32)
        _local_backward[(b * h * nb, parts)](
            q,
            k,
            v,
            prefix,
            beta,
            boundary_state,
            factor,
            rhs,
            updates,
            dstate_tape,
            do,
            du,
            dq_partial,
            dk_partial,
            grads[2],
            db_partial,
            dt,
            dp,
            dr,
            t,
            h,
            d,
            w,
            k.shape[2],
            ctx.block_size,
            ctx.scale,
            min(w, 64),
            num_warps=4,
            enable_fp_fusion=False,
        )
        _factor_backward[(b * h * nb,)](
            k,
            prefix,
            beta,
            factor,
            dt,
            dp,
            dr,
            dk_partial,
            grads[1],
            db_partial,
            grads[4],
            grads[3],
            dq_partial,
            grads[0],
            t,
            h,
            d,
            k.shape[2],
            ctx.block_size,
            parts,
            num_warps=2,
            enable_fp_fusion=False,
        )
        return *grads, dinitial, None, None


# Target size for one segment of boundary states. Backward needs a matching FP32 adjoint.
_BOUNDARY_TAPE_BYTES = 512 * 1024**2


def _segment_length(q, k, v, block_size, *, state_bytes):
    if k.ndim != 5 or v.ndim != 5:
        raise ValueError("k/v shapes must be [B,T,R,H,D/V]")
    b, _, h, d = q.shape
    r = k.shape[2]
    if block_size not in (16, 32) or min(b, h, d, r, v.shape[-1]) < 1:
        raise ValueError("Invalid GDP block size or input dimensions")
    blocks_per_segment = _BOUNDARY_TAPE_BYTES // (b * h * d * v.shape[-1] * state_bytes)
    # Split only where both a token and an update block end. The FP32 boundary
    # state then contains everything the next segment needs, including for R=3.
    common = math.gcd(block_size, r)
    return max(1, blocks_per_segment // (r // common)) * (block_size // common)


def _split_inputs(xs, segment_tokens):
    if any(x.shape[:2] != xs[0].shape[:2] or not x.is_contiguous() for x in xs):
        raise ValueError("GDP inputs must be contiguous and share batch and sequence dimensions")
    return zip(*(x.split(segment_tokens, dim=1) for x in xs))


def train(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    block_size: int = 16,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable canonical GDP forward and FP32 *boundary* state.

    The returned state is at the last complete update block, not a materialized
    state after a partial tail. It is useful for loss/gradient diagnostics; use
    the full GDPCache to resume inference. Backward differentiates the rounded
    factorization with straight-through cast derivatives (first-order only). Long sequences
    checkpoint complete blocks to bound the boundary-state workspace.
    """
    b, t, h, d = q.shape
    if initial_state is None:
        initial_state = torch.zeros((b, h, d, v.shape[-1]), device=q.device, dtype=torch.float32)
    # Any strides are accepted: a returned boundary state is a batch-strided cache view,
    # and every consumer copies it into fresh cache storage.
    if (
        initial_state.shape != (b, h, d, v.shape[-1])
        or initial_state.dtype != torch.float32
        or initial_state.device != q.device
    ):
        raise ValueError("initial_state must be FP32 [B,H,K,V] on input device")
    if not torch.is_grad_enabled() or not any(
        x.requires_grad for x in (q, k, v, g, beta, initial_state)
    ):
        out, cache = prefill(
            q,
            k,
            v,
            g,
            beta,
            initial_state=initial_state.detach(),
            block_size=block_size,
            scale=scale,
        )
        return out, cache.state
    scale = d**-0.5 if scale is None else scale
    segment_tokens = _segment_length(q, k, v, block_size, state_bytes=4)
    if t <= segment_tokens:
        return _Train.apply(q, k, v, g, beta, initial_state, block_size, scale)

    def segment(q, k, v, g, beta, state):
        return _Train.apply(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            g.contiguous(),
            beta.contiguous(),
            state,
            block_size,
            scale,
        )

    state = initial_state
    outputs = []
    for parts in _split_inputs((q, k, v, g, beta), segment_tokens):
        # Save the segment inputs and its starting state. Regenerate the local tape
        # only while differentiating this segment, using the same rounded operations.
        out, state = checkpoint(
            segment, *parts, state, use_reentrant=False, preserve_rng_state=False
        )
        outputs.append(out)
    return torch.cat(outputs, dim=1), state


def prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    block_size: int = 16,
    initial_state: torch.Tensor | None = None,
    cache: GDPCache | None = None,
    scale: float | None = None,
) -> tuple[torch.Tensor, GDPCache]:
    """Prefill fresh sequences with parallel preparation, using allocator storage if given.

    A supplied cache must contain fresh request slots with zero cursors. Its state
    supplies the initial boundary state unless initial_state is also provided.
    Only the first B slots belong to this batch.
    Use append/append_packed for continuation of partially filled blocks.
    """
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, g, beta)):
        raise ValueError("Use train for gradients")
    if cache is None:
        cache = GDPCache.allocate(
            q.shape[0], q.shape[2], q.shape[3], v.shape[-1], block_size=block_size, device=q.device
        )
    elif cache.keys.shape[2] != block_size:
        raise ValueError("Cache block size must match block_size")
    if q.shape[0] > cache.state.shape[0]:
        raise ValueError("Default slots exceed cache capacity")
    if initial_state is not None:
        active_state = cache.state[: q.shape[0]]
        if (
            initial_state.shape != active_state.shape
            or initial_state.dtype != torch.float32
            or initial_state.device != q.device
            or initial_state.requires_grad
        ):
            raise ValueError("initial_state must be FP32 [B,H,K,V]")
        active_state.copy_(initial_state)
    slots = torch.arange(q.shape[0], device=q.device, dtype=torch.int32)
    xs = (q, k, v, g, beta)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    segment_tokens = _segment_length(q, k, v, block_size, state_bytes=2)
    if q.shape[1] <= segment_tokens:
        return _run(*xs, cache, slots, scale=scale, prepared=True)[0], cache

    # A prepared scan may restart from the same cache at each complete block.
    # Bound its BF16 readout workspace during static prefill and no-grad recompute.
    outputs = []
    for parts in _split_inputs(xs, segment_tokens):
        dense = tuple(x.contiguous() for x in parts)
        outputs.append(_run(*dense, cache, slots, scale=scale, prepared=True)[0])
    return torch.cat(outputs, dim=1), cache


@triton.jit(do_not_specialize=["T"])
def _l2_norm_fwd_kernel(X, Y, Rstd, eps, T, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    cols = tl.arange(0, BD)
    row_mask = rows < T
    mask = row_mask[:, None] & (cols[None, :] < D)
    bx = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(bx * bx, axis=1) + eps)
    by = bx * rstd[:, None]
    tl.store(Y + rows[:, None] * D + cols[None, :], by.to(Y.dtype.element_ty), mask=mask)
    tl.store(Rstd + rows, rstd, mask=row_mask)


@triton.jit(do_not_specialize=["T"])
def _l2_norm_bwd_kernel(Y, Rstd, DY, DX, T, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    cols = tl.arange(0, BD)
    row_mask = rows < T
    mask = row_mask[:, None] & (cols[None, :] < D)
    by = tl.load(Y + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(Rstd + rows, mask=row_mask, other=0.0).to(tl.float32)
    bdy = tl.load(DY + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    bdx = (bdy - tl.sum(bdy * by, axis=1)[:, None] * by) * rstd[:, None]
    tl.store(DX + rows[:, None] * D + cols[None, :], bdx.to(DX.dtype.element_ty), mask=mask)


class _L2Norm(torch.autograd.Function):
    """Fixed-schedule L2 norm so autotune cannot vary rounding across ranks or CP sizes."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float):
        """Normalize each row of ``x`` with a pinned Triton schedule."""
        x_2d = x.contiguous().view(-1, x.shape[-1])
        t, d = x_2d.shape
        y = torch.empty_like(x_2d)
        rstd = torch.empty((t,), device=x.device, dtype=torch.float32)
        if t > 0:
            bd = triton.next_power_of_2(d)
            bt = 16
            _l2_norm_fwd_kernel[(triton.cdiv(t, bt),)](
                x_2d, y, rstd, eps, t, d, bd, bt, num_warps=4, enable_fp_fusion=False
            )
        ctx.save_for_backward(y, rstd)
        return y.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        """Compute input gradient using the saved normalized output and reciprocal norm."""
        y, rstd = ctx.saved_tensors
        dy_2d = dy.contiguous().view(-1, dy.shape[-1])
        t, d = dy_2d.shape
        dx = torch.empty_like(dy_2d)
        if t > 0:
            bd = triton.next_power_of_2(d)
            bt = 16
            _l2_norm_bwd_kernel[(triton.cdiv(t, bt),)](
                y, rstd, dy_2d, dx, t, d, bd, bt, num_warps=4, enable_fp_fusion=False
            )
        return dx.view(dy.shape), None


def l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Batch- and rank-invariant L2 normalization along the last dimension."""
    return _L2Norm.apply(x, eps)
