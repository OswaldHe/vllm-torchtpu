# Copyright 2026 Google LLC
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
"""Prototype: compact each verify window's selected KV groups on the SparseCores.

For verify request r (slot first + r), the union of its window's selections is
copied group by group (4 tokens: 2 KiB latent, 512 B rope) into compact pages
laid out like the caches; the window's own groups come last, so compact
position 4k + j is group k's token j and the queries keep their causal order.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper

GROUP = 4
META = 8  # ints per request row
NBUF, AHEAD = 4, 2
FILL = 64  # tokens per tail-fill copy
SKIP = set()  # profiling: "scan", "copy", "fill", "words"


def _kernel(
    meta_hbm,  # [1 + S, META] int32: row 0 = (R, ...); row 1 + r = request r
    words_hbm,  # [T, 1, W] int32
    tables_hbm,  # [S, PPS] int32
    nope_hbm,  # [P * PAGE // 4, 4, 4, 128] u8, by group
    rope_hbm,  # [P * PAGE // 4, 4, 128] u8, by group
    nope_c,  # out [Pc * PAGE // 4, 4, 4, 128] u8
    rope_c,  # out [Pc * PAGE // 4, 4, 128] u8
    words_c,  # out [T, 1, Wc] int32
    mv,  # [META] int32
    hv,  # [META] int32
    wbuf,  # [Q, W] int32
    tbuf,  # [PPS] int32
    glist,  # [cap + lanes] int32
    wcv,  # [Q * lanes] int32
    idx,  # [2, lanes] int32
    nbuf,  # [2, lanes, 4, 4, 128] u8
    rbuf,  # [2, lanes, 4, 128] u8
    gsem,  # DMA [NBUF]
    wsem,  # DMA [NBUF]
    *,
    q_len,
    lanes,
    workers,
    num_cores,
    page,
    bkv,
):
    width = wbuf.shape[0] // q_len
    gpp = page // GROUP
    # 32-bit views for the indexed transfers: (4, 128) u8 tiles as 128 words.
    nope_hbm = nope_hbm.bitcast(jnp.int32)
    rope_hbm = rope_hbm.bitcast(jnp.int32)
    nope_c = nope_c.bitcast(jnp.int32)
    rope_c = rope_c.bitcast(jnp.int32)
    wid = lax.axis_index("subcore") * num_cores + lax.axis_index("core")
    lane = lax.iota(jnp.int32, lanes)

    def scalar_at(ref, i):
        v = ref[pl.ds(pl.multiple_of(i - (i & (lanes - 1)), lanes), lanes)]
        return jnp.sum(jnp.where(lane == (i & (lanes - 1)), v, 0))

    pltpu.sync_copy(meta_hbm.at[pl.ds(0, META)], hv)
    num_req = scalar_at(hv, 0)
    per = jnp.maximum(workers // jnp.maximum(num_req, 1), 1)  # workers a request
    part = wid % per

    stride = workers // per
    first_r = wid // per

    @pl.loop(0, (num_req - first_r + stride - 1) // stride)
    def _(it):
        r = first_r + it * stride
        pltpu.sync_copy(meta_hbm.at[pl.ds(pl.multiple_of((1 + r) * META, META), META)], mv)
        t0, seq_len = scalar_at(mv, 0), scalar_at(mv, 1)
        page_off, n_ctx = scalar_at(mv, 2), scalar_at(mv, 3)
        g0, n_win, slot = scalar_at(mv, 4), scalar_at(mv, 5), scalar_at(mv, 6)
        n = n_ctx + n_win
        for q in range(q_len):
            pltpu.sync_copy(words_hbm.at[t0 + q, 0], wbuf.at[pl.ds(q * width, width)])
        pps8 = tbuf.shape[0]
        pltpu.sync_copy(tables_hbm.at[pl.ds(pl.multiple_of(slot * pps8, lanes), pps8)], tbuf)

        # The context groups (< g0) in the union, in word-lane-bit order.
        full, rem = g0 // 32, g0 % 32

        def scan(v, count):
            u = wbuf[pl.ds(pl.multiple_of(v * lanes, lanes), lanes)]
            for q in range(1, q_len):
                u = u | wbuf[pl.ds(pl.multiple_of(q * width + v * lanes, lanes), lanes)]
            w = v * lanes + lane
            keep = jnp.where(
                w < full, -1, jnp.where(w == full, (1 << rem) - 1, 0)
            ).astype(jnp.int32)
            u = u & keep

            def more(c):
                return jnp.sum(jnp.where(c[0] != 0, 1, 0)) > 0

            def take(c):
                u, count = c
                low = u & (-u)
                b = ((lax.bitcast_convert_type(low.astype(jnp.float32), jnp.int32) >> 23) & 255) - 127
                m = u != 0
                plsc.store_compressed(glist.at[pl.ds(count, lanes)], w * 32 + b, mask=m)
                return u ^ low, count + jnp.sum(m.astype(jnp.int32))

            return lax.while_loop(more, take, (u, count))[1]

        if "scan" not in SKIP:
            lax.fori_loop(0, (g0 + 32 * lanes - 1) // (32 * lanes), scan, jnp.int32(0))
        # The window's own groups, last and in order (at most 3, so within two
        # vectors from the aligned base of n_ctx).
        base = pl.multiple_of(n_ctx - (n_ctx & (lanes - 1)), lanes)
        for c in range(2):
            at = pl.ds(base + c * lanes, lanes)
            k = base + c * lanes + lane
            win = (k >= n_ctx) & (k < n)
            glist[at] = jnp.where(win, g0 + k - n_ctx, glist[at])

        # Copy whole chunks of `lanes` compact groups: one indexed gather from
        # the flat group views, one contiguous write. Past the union, up to the
        # end of its bkv block, a valid dummy group (the first of the request's
        # first page): no NaN pattern can meet a zero probability.
        span = (n * GROUP + bkv - 1) // bkv * bkv // GROUP
        chunks = span // lanes
        mine = jnp.maximum(chunks - part + per - 1, 0) // per
        if "copy" in SKIP:
            mine = mine * 0
        dummy = scalar_at(tbuf, 0) * gpp
        out0 = page_off * gpp

        def bufs(i):
            c = part + i * per
            b = i % NBUF
            return c, b

        def gathers(i):
            c, b = bufs(i)
            return (pltpu.make_async_copy(nope_hbm.at[idx.at[b]], nbuf.at[b], gsem.at[b]),
                    pltpu.make_async_copy(rope_hbm.at[idx.at[b]], rbuf.at[b], gsem.at[b]))

        def writes(i):
            c, b = bufs(i)
            at = pl.ds(out0 + c * lanes, lanes)
            return (pltpu.make_async_copy(nbuf.at[b], nope_c.at[at], wsem.at[b]),
                    pltpu.make_async_copy(rbuf.at[b], rope_c.at[at], wsem.at[b]))

        def issue(i):
            c, b = bufs(i)
            k = c * lanes + lane
            gk = glist[pl.ds(pl.multiple_of(c * lanes, lanes), lanes)]
            pg = plsc.load_gather(tbuf, [jnp.clip(gk // gpp, 0, tbuf.shape[0] - 1)])
            idx[b, :] = jnp.where(k < n, pg * gpp + gk % gpp, dummy)
            for d in gathers(i):
                d.start()

        for j in range(AHEAD):

            @pl.when(j < mine)
            def _(j=j):
                issue(j)

        @pl.loop(0, mine)
        def _(i):
            @pl.when(i + AHEAD < mine)
            def _():
                @pl.when(i + AHEAD >= NBUF)
                def _():
                    for d in writes(i + AHEAD - NBUF):
                        d.wait()

                issue(i + AHEAD)

            for d in gathers(i):
                d.wait()
            for d in writes(i):
                d.start()

        @pl.loop(jnp.maximum(mine - NBUF, 0), mine)
        def _(i):
            for d in writes(i):
                d.wait()

        # Each query's selection over the compact groups, 8 words a block, the
        # blocks split between the request's workers.
        @pl.loop(part, 0 if "words" in SKIP else (n + 32 * lanes - 1) // (32 * lanes), step=1)
        def _(jb):
            @pl.when(jb % per == part)
            def _():
                for q in range(q_len):
                    vec = jnp.zeros((lanes,), jnp.int32)
                    for jj in range(lanes):
                        j = jb * lanes + jj
                        acc = jnp.int32(0)
                        for c in range(32 // lanes):
                            k = j * 32 + c * lanes + lane
                            gk = glist[pl.ds(pl.multiple_of(j * 32 + c * lanes, lanes), lanes)]
                            wv = plsc.load_gather(wbuf, [q * width + jnp.clip(gk >> 5, 0, width - 1)])
                            bit = ((wv >> (gk & 31)) & 1) & (k < n).astype(jnp.int32)
                            acc = acc + jnp.sum(bit << (k & 31))
                        vec = jnp.where(lane == jj, acc, vec)
                    wcv[pl.ds(q * lanes, lanes)] = vec
                for q in range(q_len):
                    pltpu.sync_copy(wcv.at[pl.ds(q * lanes, lanes)],
                                    words_c.at[t0 + q, 0, pl.ds(pl.multiple_of(jb * lanes, lanes), lanes)])


def compact_verify(words, seq_lens, query_start_loc, distribution, block_tables,
                   cache_nope, cache_rope, *, q_len, sc_info, bkv=512):
    """Returns (nope_c, rope_c, words_c, seq_lens_c, tables_c)."""
    tokens, _, width = words.shape
    slots = seq_lens.shape[0]
    pps = block_tables.shape[0] // slots
    page = cache_nope.shape[1]
    lanes = sc_info.num_lanes
    cap = q_len * 512  # groups: q_len selections of at most 512
    cpp = -(-cap * GROUP // page)
    gpp = page // GROUP
    wc = -(-(cap // 32) // 128) * 128
    pages_c = cache_nope.shape[0] + slots  # Σ min(4 * union, context) + rounding
    first, end = distribution[0], distribution[1]
    num_req = end - first
    r = jnp.arange(slots)
    slot = jnp.minimum(first + r, slots - 1)
    live = r < num_req
    t0 = query_start_loc[slot]
    seq = jnp.where(live, seq_lens[slot], q_len)
    g0 = (seq - q_len) // GROUP
    g_last = (seq - 1) // GROUP
    rows = jnp.clip(t0[:, None] + jnp.arange(q_len)[None, :], 0, tokens - 1)
    sel = words[rows, 0, :]  # [S, Q, W]
    union = jnp.bitwise_or.reduce(sel, axis=1)
    word = jnp.arange(width)[None, :]
    keep = jnp.where(word < (g0 // 32)[:, None], -1,
                     jnp.where(word == (g0 // 32)[:, None],
                               (jnp.left_shift(1, g0 % 32) - 1)[:, None], 0)).astype(jnp.int32)
    n_ctx = jnp.sum(lax.population_count(union & keep), axis=1)
    n_win = g_last - g0 + 1
    n = jnp.where(live, n_ctx + n_win, 0)
    pages = ((n * GROUP + bkv - 1) // bkv * bkv + page - 1) // page
    page_off = jnp.cumsum(pages) - pages
    meta = jnp.stack([t0, seq, page_off, n_ctx, g0, n_win, slot, jnp.zeros_like(t0)], axis=1)
    head = jnp.zeros((1, META), jnp.int32).at[0, 0].set(num_req)
    meta = jnp.concatenate([head, meta.astype(jnp.int32)], axis=0)
    seq_c_r = jnp.where(live, GROUP * (n - 1) + (seq - 1) % GROUP + 1, 0)
    seq_lens_c = jnp.zeros(slots, jnp.int32).at[slot].max(seq_c_r)
    tab_r = page_off[:, None] + jnp.arange(cpp)[None, :]
    tables_c = jnp.zeros((slots, cpp), jnp.int32).at[slot].max(jnp.where(live[:, None], tab_r, 0))
    tables_c = jnp.minimum(tables_c, pages_c - 1).reshape(-1)
    pps8 = -(-pps // lanes) * lanes
    tables2 = jnp.pad(block_tables.reshape(slots, pps), ((0, 0), (0, pps8 - pps)))
    nope_c, rope_c, words_c = core_map_helper.kernel(
        functools.partial(_kernel, q_len=q_len, lanes=lanes,
                          workers=sc_info.num_cores * sc_info.num_subcores,
                          num_cores=sc_info.num_cores, page=page, bkv=bkv),
        out_type=(
            jax.ShapeDtypeStruct((pages_c * gpp, GROUP, 4, 128), cache_nope.dtype),
            jax.ShapeDtypeStruct((pages_c * gpp, 4, 128), cache_rope.dtype),
            jax.ShapeDtypeStruct((tokens, 1, wc), jnp.int32),
        ),
        mesh=plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore",
                                    num_cores=sc_info.num_cores),
        scratch_types=[
            pltpu.VMEM((META,), jnp.int32),
            pltpu.VMEM((META,), jnp.int32),
            pltpu.VMEM((q_len * width,), jnp.int32),
            pltpu.VMEM((pps8,), jnp.int32),
            pltpu.VMEM((cap + 2 * lanes,), jnp.int32),
            pltpu.VMEM((q_len * lanes,), jnp.int32),
            pltpu.VMEM((NBUF, lanes), jnp.int32),
            pltpu.VMEM((NBUF, lanes, GROUP, 1, 128), jnp.int32),
            pltpu.VMEM((NBUF, lanes, 1, 128), jnp.int32),
            pltpu.SemaphoreType.DMA((NBUF,)),
            pltpu.SemaphoreType.DMA((NBUF,)),
        ],
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="hy4_flash_dsa_compact_sc",
    )(
        pltpu.with_memory_space_constraint(meta.reshape(-1), pltpu.HBM),
        pltpu.with_memory_space_constraint(words, pltpu.HBM),
        pltpu.with_memory_space_constraint(tables2.reshape(-1), pltpu.HBM),
        pltpu.with_memory_space_constraint(
            cache_nope.reshape(-1, GROUP, 4, 128), pltpu.HBM),
        pltpu.with_memory_space_constraint(cache_rope.reshape(-1, 4, 128), pltpu.HBM),
    )
    nope_c = nope_c.reshape(pages_c, page, 4, 128)
    rope_c = rope_c.reshape(pages_c, gpp, 4, 128)
    return nope_c, rope_c, words_c, seq_lens_c, tables_c
