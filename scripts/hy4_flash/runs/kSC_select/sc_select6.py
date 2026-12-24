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
"""SparseCore exact top-`budget` group selection, v6: compact code.

Input: int32 sort keys `[R, Gc]` (f32 order; anything at or past the row's
`upper`), `meta` = [n x 8, upper of rows 0..R-1] int32. Output: packed group
bits `[R, 1, W]`, rows `< n` written.

Subcore `w` (cores interleaved) takes rows `w, w + 32, ...`. Radix select
over the key bytes, most significant first, stopping once every key with the
k-th key's prefix is kept. Ties at the k-th key keep the lowest groups: the
others are demoted below it, so that the pack keeps exactly the keys at or
above it. The kernel's code is kept small: its load is part of each call.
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


def sc_select(keys, meta, *, budget, width, num_cores=2, num_subcores=16, skip=(), bit_unroll=32, scan_unroll=4):
    R, Gc = keys.shape
    nwb = width // L
    assert Gc == nwb * BLK and meta.shape == (R + L,)
    workers = num_cores * num_subcores
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore", num_cores=num_cores)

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

        def key_blocks(r):
            u = upper_of(r)
            return jnp.where(u > budget, (jnp.minimum(u, Gc - 1) + BLK) // BLK, 0)

        def copy(r, slot, j):
            return pltpu.make_async_copy(
                k_hbm.at[r, pl.ds(pl.multiple_of(j * BLK, BLK), BLK)],
                keys_v.at[pl.ds(pl.multiple_of(slot * Gc + j * BLK, BLK), BLK)], sems.at[slot])

        def fetch(r, slot, wait):
            @pl.loop(0, key_blocks(r))
            def _(j):
                c = copy(r, slot, j)
                if wait:
                    c.wait()
                else:
                    c.start()

        rows_mine = jnp.maximum(n - wid + workers - 1, 0) // workers

        @pl.when(rows_mine > 0)
        def _():
            fetch(wid, 0, False)

        @pl.loop(0, rows_mine)
        def _(it):
            r = wid + it * workers
            slot = it & 1
            ko = slot * Gc
            u = upper_of(r)
            over = u > budget
            nblk = key_blocks(r)
            nv = (u + L - 1) // L

            @pl.when(it + 1 < rows_mine)
            def _():
                fetch(r + workers, 1 - slot, False)
            fetch(r, slot, True)

            def at(i):
                return pl.ds(pl.multiple_of(ko + i * L, L), L)

            def radix():
                # Keys the row cannot see sink below every visible one.
                @plsc.parallel_loop(u // L, nblk * (BLK // L))
                def _(i):
                    keys_v[at(i)] = jnp.where(i * L + lane < u, keys_v[at(i)], INT_MIN)

                def find(need):
                    """Largest digit b with count(digit >= b) >= need; count
                    above it; count at it."""
                    def body(j, c):
                        carry, m = c
                        v = pl.multiple_of((NB // L - 1 - j) * L, L)
                        h = hist[pl.ds(v, L)]
                        s = carry + jnp.sum(h) - plsc.cumsum(h) + h
                        suf[pl.ds(v, L)] = s
                        return jnp.max(s), m + jnp.sum(jnp.where(s < need, 1, 0))
                    _, m = lax.fori_loop(0, NB // L, body, (jnp.int32(0), jnp.int32(0)), unroll=2)
                    b = NB - 1 - m
                    at_b = scalar_at(suf, b)
                    above = jnp.where(b < NB - 1, scalar_at(suf, jnp.minimum(b + 1, NB - 1)), 0)
                    return b, above, at_b - above

                def digit_pass(c):
                    d, hi, need, eq = c
                    shift = 24 - 8 * d
                    @plsc.parallel_loop(0, NB // L, unroll=4)
                    def _(i):
                        hist[pl.ds(i * L, L)] = jnp.zeros((L,), jnp.int32)
                    flip = jnp.where(d == 0, 128, 0)
                    @plsc.parallel_loop(0, nv, unroll=scan_unroll)
                    def _(i):
                        s = keys_v[at(i)]
                        dig = ((s >> shift) & 255) ^ flip
                        m = jnp.logical_and(i * L + lane < u, jnp.logical_or(d == 0, (s >> (shift + 8)) == hi))
                        plsc.addupdate_scatter(hist, [dig], jnp.ones((L,), jnp.int32), mask=m)
                    b, above, eq = find(need)
                    hi = jnp.where(d == 0, ((b ^ 128) << 24) >> 24, (hi << 8) | b)
                    return d + 1, hi, need - above, eq

                # Stop once every key with the prefix is kept (eq == need).
                d, hi, need, eq = lax.while_loop(
                    lambda c: jnp.logical_and(c[0] < 4, c[3] > c[2]), digit_pass,
                    (jnp.int32(0), jnp.int32(0), jnp.int32(budget), jnp.int32(1 << 30)))
                kth = hi << (32 - 8 * d)        # the least key with the prefix

                # `eq` keys equal the k-th and the `need` lowest are kept: the
                # rest drop below it.
                @pl.when(eq > need)
                def _():
                    def body(i, carry):
                        s = keys_v[at(i)]
                        e = s == kth
                        cs = plsc.cumsum(jnp.where(e, 1, 0)) + carry
                        keys_v[at(i)] = jnp.where(jnp.logical_and(e, cs > need), kth - 1, s)
                        return carry + jnp.sum(jnp.where(e, 1, 0))
                    lax.fori_loop(0, nv, body, jnp.int32(0))
                return kth

            kth = lax.cond(over, radix, lambda: jnp.int32(0)) if "radix" not in skip else jnp.int32(0)

            # Words: lane l of block j builds word 8j + l from groups 32(8j + l) + b.
            if "pack" not in skip:
                @plsc.parallel_loop(0, nblk)
                def _(j):
                    g0 = ko + j * BLK + 32 * lane
                    def bit(b, acc):
                        s = plsc.load_gather(keys_v, [g0 + b])
                        return acc | jnp.where(s >= kth, jnp.int32(1) << b, 0)
                    words[pl.ds(j * L, L)] = lax.fori_loop(0, 32, bit, jnp.zeros((L,), jnp.int32), unroll=bit_unroll)

            # Rows within the budget keep groups 0..u; every row its own group.
            @plsc.parallel_loop(0, nwb)
            def _(j):
                d = u - (j * L + lane) * 32          # bit of `upper`, if 0 <= d < 32
                own = jnp.where(jnp.logical_and(d >= 0, d < 32), jnp.int32(1) << jnp.clip(d, 0, 31), 0)
                low = jnp.where(d >= 31, -1, jnp.where(d < 0, 0, (jnp.int32(1) << jnp.clip(d + 1, 0, 31)) - 1))
                base = jnp.where(j < nblk, words[pl.ds(j * L, L)], 0)
                words[pl.ds(j * L, L)] = jnp.where(over, base | own, low)
            pltpu.sync_copy(words, o_hbm.at[r, 0])

    return k(keys, meta)
