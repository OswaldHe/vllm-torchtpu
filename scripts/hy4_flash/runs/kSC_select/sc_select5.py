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
"""SparseCore exact top-`budget` group selection, v5: one subcore per row.

Input: int32 sort keys `[R, Gc]` (f32 order; anything at or past the row's
`upper`), `meta` = [n, upper of rows 0..R-1] int32. Output: packed group bits
`[R, 1, W]`, rows `< n` written.

Subcore `w` (cores interleaved) takes rows `w, w + 32, ...`. Radix select
over the key bytes, most significant first; it stops once every key with the
k-th key's prefix is kept. Ties at the k-th key keep the lowest groups.
"""
import functools
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

L = 8
NB = 256          # radix buckets
BLK = 32 * L      # groups per block of 8 words
INT_MIN = np.int32(-(2**31))


def sortable_np(x):
    b = x.view(np.int32)
    return np.where(b < 0, b ^ np.int32(0x7FFFFFFF), b).astype(np.int32)


def sc_select(keys, meta, *, budget, width, num_cores=2, num_subcores=16, skip=()):
    R, Gc = keys.shape
    nwb = width // L
    assert Gc == nwb * BLK and meta.shape == (R + L,)
    workers = num_cores * num_subcores
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore", num_cores=num_cores)
    bit = [jnp.int32(np.int32(np.uint32(1 << b))) for b in range(32)]

    @functools.partial(
        pl.kernel,
        out_type=jax.ShapeDtypeStruct((R, 1, width), jnp.int32),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        scratch_types=[
            pltpu.VMEM((2 * Gc,), jnp.int32),      # keys, two rows in flight
            pltpu.VMEM((NB,), jnp.int32),          # histogram
            pltpu.VMEM((NB,), jnp.int32),          # its suffix sums
            pltpu.VMEM((width,), jnp.int32),       # words
            pltpu.VMEM((R + L,), jnp.int32),       # n, upper
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )
    def k(k_hbm, m_hbm, o_hbm, keys_v, hist, suf, words, meta_v, sems):
        wid = lax.axis_index("subcore") * num_cores + lax.axis_index("core")
        lane = lax.iota(jnp.int32, L)
        pltpu.sync_copy(m_hbm, meta_v)
        n = meta_v[pl.ds(0, L)][0]

        def scalar_at(ref, i):
            v = ref[pl.ds(pl.multiple_of(i - (i & (L - 1)), L), L)]
            return jnp.sum(jnp.where(lane == (i & (L - 1)), v, 0))

        def upper_of(r):
            return scalar_at(meta_v, L + r)

        def blocks(u):
            return (jnp.minimum(u, Gc - 1) + BLK) // BLK

        def copies(r, slot):
            u = upper_of(r)
            nb = jnp.where(u > budget, blocks(u), 0)
            def cp(j):
                return pltpu.make_async_copy(
                    k_hbm.at[r, pl.ds(pl.multiple_of(j * BLK, BLK), BLK)],
                    keys_v.at[pl.ds(pl.multiple_of(slot * Gc + j * BLK, BLK), BLK)], sems.at[slot])
            return nb, cp

        def start(r, slot):
            nb, cp = copies(r, slot)
            @pl.loop(0, nb)
            def _(j):
                cp(j).start()

        def wait(r, slot):
            nb, cp = copies(r, slot)
            @pl.loop(0, nb)
            def _(j):
                cp(j).wait()

        def find(need):
            """Largest digit b with count(digit >= b) >= need, scanning down;
            count(digit > b); count(digit == b)."""
            def body(j, c):
                carry, m = c
                v = NB // L - 1 - j
                h = hist[pl.ds(pl.multiple_of(v * L, L), L)]
                s = carry + jnp.sum(h) - plsc.cumsum(h) + h      # count(digit >= v*L + lane)
                suf[pl.ds(pl.multiple_of(v * L, L), L)] = s
                return jnp.max(s), m + jnp.sum(jnp.where(s < need, 1, 0))
            _, m = plsc.parallel_loop(0, NB // L, unroll=2, carry=(jnp.int32(0), jnp.int32(0)))(body)
            b = NB - 1 - m
            at_b = scalar_at(suf, b)
            above = jnp.where(b < NB - 1, scalar_at(suf, jnp.minimum(b + 1, NB - 1)), 0)
            return b, above, at_b - above

        rows_mine = jnp.maximum(n - wid + workers - 1, 0) // workers

        @pl.when(rows_mine > 0)
        def _():
            start(wid, 0)

        @pl.loop(0, rows_mine)
        def _(it):
            r = wid + it * workers
            slot = it & 1
            u = upper_of(r)
            over = u > budget
            nblk = blocks(u)
            nv = (u + L - 1) // L
            ko = slot * Gc

            @pl.when(it + 1 < rows_mine)
            def _():
                start(r + workers, 1 - slot)
            wait(r, slot)

            def radix():
                def digit_pass(shift, hi, need):
                    @plsc.parallel_loop(0, NB // L, unroll=4)
                    def _(i):
                        hist[pl.ds(i * L, L)] = jnp.zeros((L,), jnp.int32)
                    @plsc.parallel_loop(0, nv, unroll=4)
                    def _(i):
                        s = keys_v[pl.ds(pl.multiple_of(ko + i * L, L), L)]
                        m = i * L + lane < u
                        if shift == 24:
                            dig = ((s >> 24) & 255) ^ 128
                        else:
                            dig = (s >> shift) & 255
                            m = jnp.logical_and(m, (s >> (shift + 8)) == hi)
                        plsc.addupdate_scatter(hist, [dig], jnp.ones((L,), jnp.int32), mask=m)
                    b, above, eq = find(need)
                    hi = (((b ^ 128) << 24) >> 24) if shift == 24 else ((hi << 8) | b)
                    return hi, need - above, eq

                # State: (prefix, its bits, need, eq). Once eq == need every
                # key with the prefix is kept, so the rest of the passes go.
                hi, need, eq = digit_pass(24, jnp.int32(0), jnp.int32(budget))
                state = (hi, jnp.int32(8), need, eq)
                for shift in (16, 8, 0):
                    def more(st, shift=shift):
                        hi, nbits, need, eq = st
                        hi, need, eq = digit_pass(shift, hi, need)
                        return hi, jnp.int32(32 - shift), need, eq
                    state = lax.cond(state[3] > state[2], more, lambda st: st, state)
                hi, nbits, need, eq = state
                kth = hi << (32 - nbits)                      # the least key with the prefix
                ties = jnp.logical_and(nbits == 32, eq > need)

                # `eq` keys equal the k-th; keep the `need` lowest groups.
                def cut_scan():
                    def body(i, c):
                        carry, cut = c
                        s = keys_v[pl.ds(pl.multiple_of(ko + i * L, L), L)]
                        e = jnp.logical_and(i * L + lane < u, s == kth)
                        cs = plsc.cumsum(jnp.where(e, 1, 0)) + carry
                        cand = jnp.max(jnp.where(jnp.logical_and(e, cs <= need), i * L + lane, -1))
                        return carry + jnp.sum(jnp.where(e, 1, 0)), jnp.maximum(cut, cand)
                    return lax.fori_loop(0, nv, body, (jnp.int32(0), jnp.int32(-1)))[1]
                cut = lax.cond(ties, cut_scan, lambda: jnp.int32(Gc))
                return kth, cut, jnp.where(ties, 1, 0)

            if "radix" in skip:
                kth, cut, ties = jnp.int32(0), jnp.int32(Gc), jnp.int32(0)
            else:
                kth, cut, ties = lax.cond(over, radix, lambda: (jnp.int32(INT_MIN), jnp.int32(Gc), jnp.int32(0)))
            ties = ties > 0

            # Words: lane l of block j builds word 8j + l from groups 32(8j + l) + b.
            nfull = jnp.where(over, u // BLK, 0)      # blocks wholly below `upper`
            def pack(lo, hi_, exact):
                @plsc.parallel_loop(lo, hi_, unroll=2)
                def _(j):
                    g0 = j * BLK + 32 * lane
                    acc = jnp.zeros((L,), jnp.int32)
                    for b in range(32):
                        s = plsc.load_gather(keys_v, [ko + g0 + b])
                        if exact:
                            g = g0 + b
                            take = jnp.logical_or(s > kth, jnp.logical_and(s == kth, g <= cut))
                            take = jnp.logical_and(take, g < u)
                        else:
                            take = s >= kth
                        acc = acc | jnp.where(take, bit[b], 0)
                    words[pl.ds(j * L, L)] = acc
            if "pack" not in skip:
                @pl.when(jnp.logical_not(ties))
                def _():
                    pack(0, nfull, False)
                    pack(nfull, jnp.where(over, nblk, 0), True)
                @pl.when(ties)
                def _():
                    pack(0, nblk, True)

            # Rows within the budget keep groups 0..u; others the own group.
            @plsc.parallel_loop(0, nwb)
            def _(j):
                lo = (j * L + lane) * 32
                d = u - lo                           # bit of `upper`, if 0 <= d < 32
                own = jnp.where(jnp.logical_and(d >= 0, d < 32), jnp.int32(1) << jnp.clip(d, 0, 31), 0)
                low = jnp.where(d >= 31, -1, jnp.where(d < 0, 0, (jnp.int32(1) << jnp.clip(d + 1, 0, 31)) - 1))
                base = jnp.where(j < jnp.where(over, nblk, 0), words[pl.ds(j * L, L)], 0)
                words[pl.ds(j * L, L)] = jnp.where(over, base | own, low)
            pltpu.sync_copy(words, o_hbm.at[r, 0])

    return k(keys, meta)
