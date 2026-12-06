# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Triton kernels of the DSA K/V offload (``megatron.core.inference.kv_offload``).

A "row" is one token's K (or V) of one layer: ``row_bytes`` bytes (one KV head per rank). Slots
are row indices from a layer's K (or V) base, so the pool, hot and staging rows of a layer share
one slot space (``DSAKVOffload``). All kernels have fixed launch shapes and read data-dependent
counts on the device, so they can be captured in CUDA graphs.

- ``plan``: per decode-path forward and layer, one program per block-table row (request):
  invalidates hot rows at or past the first position the forward (re)writes, looks the request's
  rows' selections up in its hot rows (a position several rows select counts once), ranks the
  distinct misses in position order (a bitmap and its prefix popcounts, no sort), picks
  least-recently-used victims for them (step age, ties broken by slot index), appends the miss
  list, and writes every row's slot table (hot slot, or pool slot for rows that did not get one)
  and length in trtllm-gen's ``[rows, 2, top-k]`` layout.
- ``gather``: copies the miss list's pool rows into their hot rows.
- ``mark_union`` / ``stage_marked``: for prefill, mark the staging rows the union core reads (its
  groups' unions) and copy only those rows from the pool.
"""

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False

if HAVE_TRITON:
    _NONE = tl.constexpr(2**30)

    @triton.jit
    def _bump_kernel(counter_ptr, zero_ptr, HAS_ZERO: tl.constexpr):
        """counter += 1 (and zero = 0)."""
        tl.store(counter_ptr, tl.load(counter_ptr) + 1)
        if HAS_ZERO:
            tl.store(zero_ptr, 0)

    @triton.jit
    def _popcount(x):
        """Set bits of each int32 (SWAR)."""
        u = x.to(tl.uint32, bitcast=True)
        u = u - ((u >> 1) & 0x55555555)
        u = (u & 0x33333333) + ((u >> 2) & 0x33333333)
        u = (u + (u >> 4)) & 0x0F0F0F0F
        return ((u * 0x01010101) >> 24).to(tl.int32)

    @triton.jit
    def _remap_row(
        sel_ptr,
        page_ptr,
        map_ptr,
        slot_ptr,
        len_ptr,
        row,
        req,
        hot,
        maxctx,
        hot_base,
        C,
        K: tl.constexpr,
        USE_MAP: tl.constexpr,
    ):
        """Slot table and length of row ``row`` (request ``req``, hot slot ``hot``): the hot row
        of each selected position that has one, else its pool slot; -1 past the selections."""
        j = tl.arange(0, K)
        p = tl.load(sel_ptr + row * K + j)
        nxt = tl.load(sel_ptr + row * K + j + 1, mask=j + 1 < K, other=-1)
        valid = (p >= 0) & (p < maxctx)
        pc = tl.where(valid, p, 0)
        page = tl.load(page_ptr + (pc >> 6), mask=valid, other=0)
        slot = page * 64 + (pc & 63)
        if USE_MAP:
            hs = tl.load(map_ptr + pc, mask=valid, other=-1).to(tl.int32)
            slot = tl.where(hs >= 0, hot_base + hot * C + hs, slot)
        slot = tl.where(valid, slot, -1)
        out = slot_ptr + row.to(tl.int64) * (2 * K)
        tl.store(out + j, slot)
        tl.store(out + K + j, slot)
        # Valid selections come first (FlashInfer's contract): the length ends the valid run.
        length = tl.max(tl.where(valid & (nxt < 0), j + 1, 0), axis=0)
        tl.store(len_ptr + row, length)

    # Runtime integers are not specialized (no recompiles as batch sizes or layers change while
    # serving); DSAKVOffload.warmup compiles every kernel up front.
    @triton.jit(
        do_not_specialize=[
            "rows",
            "nreq",
            "page_stride",
            "maxctx",
            "mmax",
            "hot_base",
            "miss_cap",
            "words",
        ]
    )
    def _plan_kernel(
        sel_ptr,  # [rows, K] int32 selected positions (-1: none)
        row_req_ptr,  # [rows] block-table row of each row
        row_len_ptr,  # [rows] causal key count of each row (0: padding)
        hot_slot_ptr,  # [nreq] hot slot of each block-table row (-1: read the pool)
        page_ptr,  # [nreq, page_stride] FlashInfer 64-key pages
        tags_ptr,  # [slots, C] position held by each hot row (-1: empty)
        lu_ptr,  # [slots, C] use counter of each hot row's last use (-1: never)
        map_ptr,  # [slots, maxctx] int16 hot row of each position (-1: not resident)
        step_ptr,  # [1] this layer's use counter
        miss_src_ptr,  # [miss_cap] pool slot of each miss
        miss_dst_ptr,  # [miss_cap] hot slot of each miss
        miss_count_ptr,  # [1]
        slot_ptr,  # [rows, 2, K] slot tables
        len_ptr,  # [rows] lengths
        stats_ptr,  # [4] int64: union rows, hits, misses, overflow
        victims_ptr,  # [nreq, CB] int32 scratch
        bits_ptr,  # [slots, words] int32 scratch, all zero between calls: missing positions' bits
        prefix_ptr,  # [slots, words] int32 scratch: set bits before each word
        rows,
        nreq,
        page_stride,
        maxctx,
        mmax,
        hot_base,
        miss_cap,
        words,
        K: tl.constexpr,
        C: tl.constexpr,
        CB: tl.constexpr,
        R: tl.constexpr,
        RP: tl.constexpr,
        NE: tl.constexpr,
        ROWB: tl.constexpr,
        WB: tl.constexpr,
    ):
        b = tl.program_id(0)
        # Padding rows (no keys), spread over the programs: empty slot table and length 0.
        jk = tl.arange(0, K)
        for r in range(b, rows, nreq):
            if tl.load(row_len_ptr + r) <= 0:
                out = slot_ptr + r.to(tl.int64) * (2 * K)
                tl.store(out + jk, tl.full([K], -1, tl.int32))
                tl.store(out + K + jk, tl.full([K], -1, tl.int32))
                tl.store(len_ptr + r, 0)

        # This request's live rows in row order (at most R) and its first rewritten position.
        rv = tl.arange(0, RP)
        srows = tl.full([RP], _NONE, tl.int32)
        n = 0
        front = _NONE
        for r0 in range(0, rows, ROWB):
            rr = r0 + tl.arange(0, ROWB)
            rm = rr < rows
            req = tl.load(row_req_ptr + rr, mask=rm, other=-1)
            ln = tl.load(row_len_ptr + rr, mask=rm, other=0)
            mine = (req == b) & (ln > 0)
            mi = mine.to(tl.int32)
            rank = tl.cumsum(mi, axis=0) - mi + n
            match = mine[None, :] & (rank[None, :] == rv[:, None])
            srows = tl.minimum(srows, tl.min(tl.where(match, rr[None, :], _NONE), axis=1))
            front = tl.minimum(front, tl.min(tl.where(mine, ln - 1, _NONE), axis=0))
            n += tl.sum(mi, axis=0)
        nrows = tl.minimum(n, R)
        hot = tl.load(hot_slot_ptr + b)
        page_row = page_ptr + b.to(tl.int64) * page_stride
        if nrows > 0:
            if hot < 0:
                # No hot slot (dummy requests, forwards whose rows are not the step's): every row
                # reads the pool directly.
                for i in tl.static_range(R):
                    if i < nrows:
                        row = tl.sum(tl.where(rv == i, srows, 0), axis=0)
                        _remap_row(
                            sel_ptr,
                            page_row,
                            map_ptr,
                            slot_ptr,
                            len_ptr,
                            row,
                            b,
                            hot,
                            maxctx,
                            hot_base,
                            C,
                            K,
                            False,
                        )
            else:
                step = tl.load(step_ptr)
                cs = tl.arange(0, CB)
                cm = cs < C
                hot64 = hot.to(tl.int64)
                tags_row = tags_ptr + hot64 * C
                lu_row = lu_ptr + hot64 * C
                map_row = map_ptr + hot64 * maxctx

                # 0. Invalidate hot rows at or past the first position this forward (re)writes.
                tg = tl.load(tags_row + cs, mask=cm, other=-1)
                inv = cm & (tg >= front)
                tl.store(map_row + tg, tl.full([CB], -1, tl.int16), mask=inv & (tg < maxctx))
                tl.store(tags_row + cs, tl.full([CB], -1, tl.int32), mask=inv)
                tl.store(lu_row + cs, tl.full([CB], -1, tl.int32), mask=inv)
                tl.debug_barrier()

                # 1. The rows' selections, looked up: hits are marked used (last use = this step);
                # a position selected by several rows is the same hit (same hot row) or the same
                # miss.
                e = tl.arange(0, NE)
                ri = e // K
                row_of = tl.full([NE], 0, tl.int32)
                for i in tl.static_range(R):
                    row_of = tl.where(ri == i, tl.sum(tl.where(rv == i, srows, 0), axis=0), row_of)
                live = ri < nrows
                v = tl.load(sel_ptr + row_of.to(tl.int64) * K + (e % K), mask=live, other=-1)
                valid = live & (v >= 0) & (v < maxctx)
                pos = tl.where(valid, v, 0)
                hs = tl.load(map_row + pos, mask=valid, other=-1).to(tl.int32)
                hit = valid & (hs >= 0)
                miss = valid & (hs < 0)
                tl.store(lu_row + hs, tl.full([NE], 0, tl.int32) + step, mask=hit)

                # 2. Distinct misses in position order: each missing position sets its bit; its rank
                # among the misses is the number of set bits before it (word prefix + in-word bits).
                bits_row = bits_ptr + hot64 * words
                prefix_row = prefix_ptr + hot64 * words
                wi = pos >> 5
                bit = (tl.full([NE], 1, tl.uint32) << (pos & 31).to(tl.uint32)).to(
                    tl.int32, bitcast=True
                )
                tl.atomic_or(bits_row + wi, bit, mask=miss)
                n_words = tl.max(tl.where(miss, wi, -1), axis=0) + 1
                tl.debug_barrier()
                n_miss = 0
                wv = tl.arange(0, WB)
                for w0 in range(0, n_words, WB):
                    wm = (w0 + wv) < n_words
                    cnt = _popcount(tl.load(bits_row + w0 + wv, mask=wm, other=0))
                    tl.store(prefix_row + w0 + wv, tl.cumsum(cnt, axis=0) - cnt + n_miss, mask=wm)
                    n_miss += tl.sum(cnt, axis=0)
                tl.debug_barrier()
                below = (bit.to(tl.uint32, bitcast=True) - 1).to(tl.int32, bitcast=True)
                word = tl.load(bits_row + wi, mask=miss, other=0)
                mpos = tl.load(prefix_row + wi, mask=miss, other=0) + _popcount(word & below)

                # 3. LRU victims among rows not used this step: oldest first (age = step - last
                # use, 255 = empty), ties broken by slot index.
                tg = tl.load(tags_row + cs, mask=cm, other=-1)
                lu = tl.load(lu_row + cs, mask=cm, other=-1)
                unused = cm & (lu != step)
                n_hits = tl.sum((cm & (lu == step)).to(tl.int32), axis=0)
                n_union = n_hits + n_miss
                age = tl.where((tg < 0) | (lu < 0), 255, tl.minimum(step - lu, 254))
                avail = tl.sum(unused.to(tl.int32), axis=0)
                fill = tl.minimum(tl.minimum(n_miss, avail), mmax)
                # The victims' age threshold: the oldest age `thr` with at least `fill` unused rows
                # at least that old (binary search over ages 0..255), and how many rows of age
                # exactly `thr` are needed beyond the older ones.
                lo = 0
                hi = 255
                for _ in tl.static_range(8):
                    mid = (lo + hi + 1) // 2
                    ok = tl.sum((unused & (age >= mid)).to(tl.int32), axis=0) >= fill
                    lo = tl.where(ok, mid, lo)
                    hi = tl.where(ok, hi, mid - 1)
                thr = tl.where(fill > 0, lo, 256)
                need = fill - tl.sum((unused & (age > thr)).to(tl.int32), axis=0)
                older = unused & (age > thr)
                tie = unused & (age == thr)
                ti = tie.to(tl.int32)
                tie_rank = tl.cumsum(ti, axis=0) - ti
                chosen = older | (tie & (tie_rank < need))
                ci = chosen.to(tl.int32)
                vrank = tl.cumsum(ci, axis=0) - ci
                victims = victims_ptr + b.to(tl.int64) * CB
                tl.store(victims + vrank, cs, mask=chosen)
                # 4. Evict the victims' old positions.
                tl.store(map_row + tg, tl.full([CB], -1, tl.int16), mask=chosen & (tg >= 0))
                tl.debug_barrier()

                # 5. Misses in position order take the victims in slot order; append the miss list.
                # (A position's duplicates write the same values.)
                base = tl.atomic_add(miss_count_ptr, fill)
                take = miss & (mpos < fill)
                s = tl.load(victims + mpos, mask=take, other=0)
                tl.store(map_row + pos, s.to(tl.int16), mask=take)
                tl.store(tags_row + s, pos, mask=take)
                tl.store(lu_row + s, tl.full([NE], 0, tl.int32) + step, mask=take)
                idx = base + mpos
                ok = take & (idx < miss_cap)
                page = tl.load(page_row + (pos >> 6), mask=ok, other=0)
                tl.store(miss_src_ptr + idx, page * 64 + (pos & 63), mask=ok)
                tl.store(miss_dst_ptr + idx, hot_base + hot * C + s, mask=ok)
                tl.debug_barrier()
                # Leave the miss bitmap zero for the next call.
                tl.store(bits_row + wi, tl.full([NE], 0, tl.int32), mask=miss)

                # 6. Remap every row: its hot rows, or pool slots for overflow.
                for i in tl.static_range(R):
                    if i < nrows:
                        row = tl.sum(tl.where(rv == i, srows, 0), axis=0)
                        _remap_row(
                            sel_ptr,
                            page_row,
                            map_row,
                            slot_ptr,
                            len_ptr,
                            row,
                            b,
                            hot,
                            maxctx,
                            hot_base,
                            C,
                            K,
                            True,
                        )
                tl.atomic_add(stats_ptr + 0, n_union.to(tl.int64))
                tl.atomic_add(stats_ptr + 1, n_hits.to(tl.int64))
                tl.atomic_add(stats_ptr + 2, n_miss.to(tl.int64))
                tl.atomic_add(stats_ptr + 3, (n_miss - fill).to(tl.int64))

    @triton.jit(do_not_specialize=["cap"])
    def _copy_rows_kernel(
        k_ptr,  # layer K base (int32 view)
        v_ptr,  # layer V base (int32 view)
        src_ptr,  # [cap] source slot of each copy
        dst_ptr,  # [cap] destination slot of each copy
        count_ptr,  # [1] copies
        cap,
        W: tl.constexpr,  # int32 words per row
        RB: tl.constexpr,  # rows per iteration
    ):
        """Copy the K and V rows src[i] -> dst[i] for i < min(count, cap) (persistent grid)."""
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        cnt = tl.minimum(tl.load(count_ptr), cap)
        w = tl.arange(0, W)
        for r0 in range(pid * RB, cnt, nprog * RB):
            rr = r0 + tl.arange(0, RB)
            m = rr < cnt
            src = tl.load(src_ptr + rr, mask=m, other=0).to(tl.int64) * W
            dst = tl.load(dst_ptr + rr, mask=m, other=0).to(tl.int64) * W
            mm = m[:, None]
            kv = tl.load(k_ptr + src[:, None] + w[None, :], mask=mm, cache_modifier=".cg")
            vv = tl.load(v_ptr + src[:, None] + w[None, :], mask=mm, cache_modifier=".cg")
            tl.store(k_ptr + dst[:, None] + w[None, :], kv, mask=mm)
            tl.store(v_ptr + dst[:, None] + w[None, :], vv, mask=mm)

    @triton.jit(do_not_specialize=["cols", "stage_slot0", "stage_rows"])
    def _mark_union_kernel(
        unions_ptr,  # [groups, cols] slots the union core reads
        sizes_ptr,  # [groups] valid entries of each group
        stamp_ptr,  # [stage_rows] int32
        counter_ptr,  # [1] this call's stamp
        cols,
        stage_slot0,
        stage_rows,
        BLOCK: tl.constexpr,
    ):
        """stamp[slot - stage_slot0] = stamp for every staging slot in a group's union."""
        g = tl.program_id(0)
        stamp = tl.load(counter_ptr)
        size = tl.load(sizes_ptr + g)
        for c0 in range(0, size, BLOCK):
            c = c0 + tl.arange(0, BLOCK)
            m = c < size
            slot = tl.load(unions_ptr + g.to(tl.int64) * cols + c, mask=m, other=-1)
            rel = slot - stage_slot0
            ok = m & (rel >= 0) & (rel < stage_rows)
            tl.store(stamp_ptr + rel, tl.full([BLOCK], 0, tl.int32) + stamp, mask=ok)

    @triton.jit(do_not_specialize=["table_stride", "cap"])
    def _stage_marked_kernel(
        k_pool_ptr,  # layer K base (int32 view): pool slots
        v_pool_ptr,
        k_stage_ptr,  # staging area K (int32 view): staging rows
        v_stage_ptr,
        stamp_ptr,  # [stage_rows] int32
        counter_ptr,  # [1] this call's stamp
        table_ptr,  # [requests, table_stride] KV block table
        table_stride,
        req_ptr,  # [stage_cap] block-table row of each staged block
        blk_ptr,  # [stage_cap] block index of each staged block
        count_ptr,  # [1] staged blocks
        copied_ptr,  # [1] int64: rows copied (cumulative)
        cap,
        BLOCK_TOKENS: tl.constexpr,
        W: tl.constexpr,
        RB: tl.constexpr,
        ALL: tl.constexpr,  # copy every row of the staged blocks (no marks)
    ):
        """Copy the marked rows (every row with ALL) of the staged blocks from the pool."""
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        cnt = tl.minimum(tl.load(count_ptr), cap)
        stamp = tl.load(counter_ptr)
        w = tl.arange(0, W)
        total = cnt * BLOCK_TOKENS
        copied = 0
        for r0 in range(pid * RB, total, nprog * RB):
            rr = r0 + tl.arange(0, RB)
            m = rr < total
            if not ALL:
                m = m & (tl.load(stamp_ptr + rr, mask=m, other=-1) == stamp)
            e = rr // BLOCK_TOKENS
            req = tl.load(req_ptr + e, mask=m, other=0)
            blk = tl.load(blk_ptr + e, mask=m, other=0)
            block = tl.load(table_ptr + req.to(tl.int64) * table_stride + blk, mask=m, other=0)
            src = (block.to(tl.int64) * BLOCK_TOKENS + rr % BLOCK_TOKENS) * W
            dst = rr.to(tl.int64) * W
            mm = m[:, None]
            kv = tl.load(k_pool_ptr + src[:, None] + w[None, :], mask=mm, cache_modifier=".cg")
            vv = tl.load(v_pool_ptr + src[:, None] + w[None, :], mask=mm, cache_modifier=".cg")
            tl.store(k_stage_ptr + dst[:, None] + w[None, :], kv, mask=mm)
            tl.store(v_stage_ptr + dst[:, None] + w[None, :], vv, mask=mm)
            copied += tl.sum(m.to(tl.int32), axis=0)
        tl.atomic_add(copied_ptr, copied.to(tl.int64))


PLAN_WARPS = 16  # graph-timed best on GB300 with Triton 3.7-3.9 (8: ~73 us, 16: ~60 us, 32: ~70 us)


def _pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


def bump(counter: torch.Tensor, zero: torch.Tensor | None = None) -> None:
    """``counter += 1`` (and ``zero = 0``) in one launch; ``counter`` and ``zero`` are int32 [1]."""
    _bump_kernel[(1,)](counter, counter if zero is None else zero, HAS_ZERO=zero is not None)


def plan(
    sel: torch.Tensor,
    row_req: torch.Tensor,
    row_len: torch.Tensor,
    hot_slot: torch.Tensor,
    page_table: torch.Tensor,
    tags: torch.Tensor,
    last_use: torch.Tensor,
    pos_map: torch.Tensor,
    step: torch.Tensor,
    miss_src: torch.Tensor,
    miss_dst: torch.Tensor,
    miss_count: torch.Tensor,
    slot_tables: torch.Tensor,
    lengths: torch.Tensor,
    stats: torch.Tensor,
    victims: torch.Tensor,
    bits: torch.Tensor,
    prefix: torch.Tensor,
    *,
    nreq: int,
    rows_per_request: int,
    max_misses: int,
    hot_base: int,
) -> None:
    """Hot-buffer plan of one layer's decode-path rows (see the module docstring).

    Args:
        sel: ``[rows, K]`` int32 selected positions (-1: none); K a power of two.
        row_req, row_len: ``[rows]`` int32 block-table row and key count of each row.
        hot_slot: ``[>= nreq]`` int32 hot slot of each block-table row (-1: none).
        page_table: ``[>= nreq, cols]`` int32 FlashInfer 64-key pages, unit column stride.
        tags, last_use: ``[slots, C]`` int32 hot-row state of the layer.
        pos_map: ``[slots, max_context]`` int16 position -> hot row of the layer.
        step: ``[1]`` int32 use counter of the layer (bumped before the call).
        miss_src, miss_dst: ``[cap]`` int32 miss list; miss_count ``[1]`` (zeroed before).
        slot_tables: ``[>= rows, 2, K]`` int32; lengths ``[>= rows]`` int32 (outputs).
        stats: ``[4]`` int64 cumulative union rows, hits, misses, overflow.
        victims: ``[>= nreq, >= next_pow2(C)]`` int32 scratch.
        bits, prefix: ``[slots, ceil(max_context / 32)]`` int32 scratch of each hot slot; ``bits``
            must be zero (the kernel leaves it zero).
        nreq: Block-table rows (one program each).
        rows_per_request: Most rows a request has (1 + speculative tokens).
        max_misses: Most misses a request fills.
        hot_base: Slot of the layer's first hot row.
    """
    rows, k = sel.shape
    c = tags.size(1)
    assert k & (k - 1) == 0, "top-k must be a power of two"
    assert 1 <= rows_per_request <= 8 and c <= 16384
    assert sel.dtype == torch.int32 and sel.is_contiguous()
    assert pos_map.dtype == torch.int16 and page_table.stride(1) == 1
    if rows == 0:
        return
    ne = _pow2(rows_per_request * k)
    cb = _pow2(c)
    assert bits.size(1) * 32 >= pos_map.size(1) and bits.shape == prefix.shape
    _plan_kernel[(nreq,)](
        sel,
        row_req,
        row_len,
        hot_slot,
        page_table,
        tags,
        last_use,
        pos_map,
        step,
        miss_src,
        miss_dst,
        miss_count,
        slot_tables,
        lengths,
        stats,
        victims,
        bits,
        prefix,
        rows,
        nreq,
        page_table.stride(0),
        pos_map.size(1),
        max_misses,
        hot_base,
        miss_src.numel(),
        bits.size(1),
        K=k,
        C=c,
        CB=cb,
        R=rows_per_request,
        RP=_pow2(rows_per_request),
        NE=ne,
        ROWB=256,
        WB=2048,
        num_warps=PLAN_WARPS,
    )


def copy_rows(
    key_rows: torch.Tensor,
    value_rows: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    programs: int,
) -> None:
    """Copy K and V rows ``src[i] -> dst[i]`` (slots of the row views) for ``i < count``."""
    words = key_rows[0].numel() * key_rows.element_size() // 4
    _copy_rows_kernel[(programs,)](
        key_rows.view(torch.int32),
        value_rows.view(torch.int32),
        src,
        dst,
        count,
        src.numel(),
        W=words,
        RB=64,
        num_warps=8,
    )


def mark_union(
    unions: torch.Tensor,
    union_sizes: torch.Tensor,
    stamps: torch.Tensor,
    counter: torch.Tensor,
    stage_slot0: int,
) -> None:
    """Stamp every staging row (slots ``[stage_slot0, stage_slot0 + len(stamps))``) that the
    union core's groups read."""
    groups, cols = unions.shape
    if groups == 0:
        return
    _mark_union_kernel[(groups,)](
        unions,
        union_sizes,
        stamps,
        counter,
        cols,
        stage_slot0,
        stamps.numel(),
        BLOCK=1024,
        num_warps=4,
    )


def stage_rows(
    key_rows: torch.Tensor,
    value_rows: torch.Tensor,
    stage_key_rows: torch.Tensor,
    stage_value_rows: torch.Tensor,
    stamps: torch.Tensor,
    counter: torch.Tensor,
    block_table: torch.Tensor,
    stage_req: torch.Tensor,
    stage_blk: torch.Tensor,
    stage_count: torch.Tensor,
    copied: torch.Tensor,
    block_tokens: int,
    programs: int,
    marked_only: bool,
) -> None:
    """Copy the staged blocks' rows (only the stamped ones with ``marked_only``) from the pool
    rows of a layer into the staging rows; ``copied`` (int64 [1]) counts the rows copied."""
    words = key_rows[0].numel() * key_rows.element_size() // 4
    assert block_table.stride(1) == 1
    _stage_marked_kernel[(programs,)](
        key_rows.view(torch.int32),
        value_rows.view(torch.int32),
        stage_key_rows.view(torch.int32),
        stage_value_rows.view(torch.int32),
        stamps,
        counter,
        block_table,
        block_table.stride(0),
        stage_req,
        stage_blk,
        stage_count,
        copied,
        stage_req.numel(),
        BLOCK_TOKENS=block_tokens,
        W=words,
        RB=64,
        ALL=not marked_only,
        num_warps=8,
    )
