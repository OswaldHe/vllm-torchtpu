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
"""SparseCore exact top-`budget` group selection, v4: rows split over subcores.

Input: int32 sort keys `[R, Gc]` (f32 order; INT_MIN or anything past the
row's `upper`), each row's `upper` and the live row count `n`. Output: packed
group bits `[R, 1, W]`, rows `< n` written.

A core takes rows `core, core + 2, ...`. Its 16 subcores form groups of `p`
(a power of two picked from `n`) and a group splits one row's 256-group
blocks into contiguous parts. Radix select over the 4 key bytes: each part
histograms its keys, the parts swap histograms through shared VMEM, and all
find the same digit. Ties at the k-th key keep the lowest groups: the parts
swap their counts of the k-th key to find their place.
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


def sc_select(keys, upper, n, *, budget, width, num_cores=2, num_subcores=16, skip=(), p_max=16):
    R, Gc = keys.shape
    nwb = width // L                  # word blocks
    assert Gc == nwb * BLK and width % L == 0
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore", num_cores=num_cores)
    S = num_subcores
    log_s = int(np.log2(S))

    @functools.partial(
        pl.kernel,
        out_type=jax.ShapeDtypeStruct((R, 1, width), jnp.int32),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        scratch_types=[
            pltpu.VMEM((Gc,), jnp.int32),          # my key blocks
            pltpu.VMEM((NB,), jnp.int32),          # histogram, then its prefix sums
            pltpu.VMEM((S * NB,), jnp.int32),      # the group's histograms
            pltpu.VMEM((width,), jnp.int32),       # words
            pltpu.VMEM((R,), jnp.int32),           # upper
            pltpu.VMEM((L,), jnp.int32),           # n
            pltpu.VMEM((S * L,), jnp.int32),       # the group's tie counts
            pltpu.VMEM_SHARED((2 * S * NB,), jnp.int32),
            pltpu.VMEM_SHARED((S * L,), jnp.int32),
            pltpu.SemaphoreType.DMA(()),
        ],
    )
    def k(k_hbm, u_hbm, n_hbm, o_hbm, keys_v, hist, peers, words, upper_v, n_v, eq_v, sh_hist, sh_eq, sem):
        core = lax.axis_index("core")
        sub = lax.axis_index("subcore")
        lane = lax.iota(jnp.int32, L)
        pltpu.sync_copy(u_hbm, upper_v)
        pltpu.sync_copy(n_hbm, n_v)
        n = n_v[...][0]
        rows_core = (n - core + 1) // 2
        # p = S / 2^ceil(log2(rows_core)), at least 1.
        need_groups = jnp.maximum(rows_core, 1)
        lg = jnp.int32(0)
        for i in range(log_s):
            lg = lg + jnp.where(need_groups > (1 << i), 1, 0)
        lp = jnp.minimum(log_s - lg, int(np.log2(p_max)))
        p = jnp.int32(1) << lp
        group = sub >> lp
        part = sub & (p - 1)
        base = group << lp
        groups_core = jnp.int32(S) >> lp
        iters = (rows_core + groups_core - 1) // groups_core

        def scalar_at(ref, i):
            v = ref[pl.ds(pl.multiple_of(i - (i & (L - 1)), L), L)]
            return jnp.sum(jnp.where(lane == (i & (L - 1)), v, 0))

        def share_hist(slot):
            """Sum the group's histograms into `hist`."""
            pltpu.sync_copy(hist, sh_hist.at[pl.ds(pl.multiple_of((slot * S + sub) * NB, NB), NB)])
            plsc.subcore_barrier()

            def peer(t):
                return pltpu.make_async_copy(
                    sh_hist.at[pl.ds(pl.multiple_of((slot * S + base + t) * NB, NB), NB)],
                    peers.at[pl.ds(pl.multiple_of(t * NB, NB), NB)], sem)

            @pl.loop(0, p)
            def _(t):
                peer(t).start()

            @pl.loop(0, p)
            def _(t):
                peer(t).wait()

            @plsc.parallel_loop(0, NB // L, unroll=4)
            def _(i):
                hist[pl.ds(i * L, L)] = peers[pl.ds(i * L, L)]

            @pl.loop(1, p)
            def _(t):
                @plsc.parallel_loop(0, NB // L, unroll=4)
                def _(i):
                    hist[pl.ds(i * L, L)] = hist[pl.ds(i * L, L)] + peers[pl.ds(pl.multiple_of(t * NB + i * L, L), L)]

        def find(need):
            """Largest digit b with count(digit >= b) >= need; count(digit > b);
            count(digit == b). Leaves prefix sums in `hist`."""
            def pre(i, carry):
                c = plsc.cumsum(hist[pl.ds(i * L, L)]) + carry
                hist[pl.ds(i * L, L)] = c
                return jnp.max(c)
            total = plsc.parallel_loop(0, NB // L, unroll=2, carry=jnp.int32(0))(pre)
            thr = total - need
            def cnt(i, m):
                return m + jnp.sum(jnp.where(hist[pl.ds(i * L, L)] <= thr, 1, 0))
            b = plsc.parallel_loop(0, NB // L, unroll=2, carry=jnp.int32(0))(cnt)
            at_b = scalar_at(hist, b)
            below = jnp.where(b > 0, scalar_at(hist, jnp.maximum(b - 1, 0)), 0)
            return b, total - at_b, at_b - below

        @pl.loop(0, iters)
        def _(it):
            kk = it * groups_core + group
            r = core + 2 * kk
            active = kk < rows_core
            u = jnp.where(active, scalar_at(upper_v, jnp.minimum(r, R - 1)), 0)
            over = jnp.logical_and(active, u > budget)
            nblk = (jnp.minimum(u, Gc - 1) + BLK) // BLK
            q = (nblk + p - 1) // p
            b_lo = jnp.minimum(part * q, nblk)
            b_hi = jnp.minimum(b_lo + q, nblk)
            g_lo = b_lo * BLK
            mine = jnp.clip(u - g_lo, 0, (b_hi - b_lo) * BLK)   # my visible groups
            nv = (mine + L - 1) // L

            @pl.when(jnp.logical_and(over, "dma" not in skip))
            def _():
                def cp(j):
                    return pltpu.make_async_copy(
                        k_hbm.at[r, pl.ds(pl.multiple_of((b_lo + j) * BLK, BLK), BLK)],
                        keys_v.at[pl.ds(pl.multiple_of(j * BLK, BLK), BLK)], sem)
                @pl.loop(0, b_hi - b_lo)
                def _(j):
                    cp(j).start()
                @pl.loop(0, b_hi - b_lo)
                def _(j):
                    cp(j).wait()

            need = jnp.int32(budget)
            hi = jnp.int32(0)
            eq = jnp.int32(0)
            for d in range(4):
                shift = 24 - 8 * d
                @plsc.parallel_loop(0, NB // L, unroll=4)
                def _(i):
                    hist[pl.ds(i * L, L)] = jnp.zeros((L,), jnp.int32)
                if "scatter" not in skip:
                    @pl.when(over)
                    def _():
                        @plsc.parallel_loop(0, nv, unroll=4)
                        def _(i):
                            s = keys_v[pl.ds(i * L, L)]
                            m = i * L + lane < mine
                            if d == 0:
                                dig = ((s >> 24) & 255) ^ 128
                            else:
                                dig = (s >> shift) & 255
                                m = jnp.logical_and(m, (s >> (shift + 8)) == hi)
                            plsc.addupdate_scatter(hist, [dig], jnp.ones((L,), jnp.int32), mask=m)
                if "share" not in skip:
                    lax.cond(p > 1, lambda: share_hist(d % 2), lambda: None)
                if "find" not in skip:
                    b, above, eq = find(need)
                else:
                    b, above, eq = jnp.int32(3), jnp.int32(0), jnp.int32(1)
                hi = (((b ^ 128) << 24) >> 24) if d == 0 else ((hi << 8) | b)
                need = need - above
            kth = jnp.where(over, hi, INT_MIN)

            # Ties: `eq` keys equal the k-th and `need` of them are kept, the
            # lowest groups first. Each part counts its own, then keeps the
            # ones whose rank after the parts before it stays within `need`.
            ties = jnp.logical_and(over, eq > need)
            def count_eq(i, c):
                s = keys_v[pl.ds(i * L, L)]
                return c + jnp.sum(jnp.where(jnp.logical_and(i * L + lane < mine, s == kth), 1, 0))
            my_eq = lax.cond(ties, lambda: plsc.parallel_loop(0, nv, carry=jnp.int32(0))(count_eq), lambda: jnp.int32(0))
            def swap_eq():
                eq_v[pl.ds(0, L)] = jnp.full((L,), my_eq, jnp.int32)
                pltpu.sync_copy(eq_v.at[pl.ds(0, L)], sh_eq.at[pl.ds(pl.multiple_of(sub * L, L), L)])
                plsc.subcore_barrier()
                pltpu.sync_copy(sh_eq, eq_v)
                def before(t, acc):
                    return acc + jnp.max(eq_v[pl.ds(pl.multiple_of((base + t) * L, L), L)])
                return lax.fori_loop(0, part, before, jnp.int32(0))
            room = need - lax.cond(p > 1, swap_eq, lambda: jnp.int32(0))

            def cut_scan():
                def body(i, c):
                    carry, cut = c
                    s = keys_v[pl.ds(pl.multiple_of(i * L, L), L)]
                    e = jnp.logical_and(i * L + lane < mine, s == kth)
                    cs = plsc.cumsum(jnp.where(e, 1, 0)) + carry
                    cand = jnp.max(jnp.where(jnp.logical_and(e, cs <= room), g_lo + i * L + lane, -1))
                    return carry + jnp.sum(jnp.where(e, 1, 0)), jnp.maximum(cut, cand)
                return lax.fori_loop(0, nv, body, (jnp.int32(0), jnp.int32(-1)))[1]
            cut = lax.cond(ties, cut_scan, lambda: jnp.int32(Gc))

            # Words of my blocks: lane l of block j builds word 8j + l from
            # groups 32(8j + l) + b.
            @pl.when(active)
            def _():
                if "pack" not in skip:
                    @plsc.parallel_loop(b_lo, b_hi, unroll=2)
                    def _(j):
                        g0 = j * BLK + 32 * lane
                        acc = jnp.zeros((L,), jnp.int32)
                        for bit in range(32):
                            g = g0 + bit
                            s = plsc.load_gather(keys_v, [g - g_lo])
                            take = jnp.logical_or(s > kth, jnp.logical_and(s == kth, g <= cut))
                            chosen = jnp.logical_or(jnp.logical_and(g < u, jnp.logical_or(take, jnp.logical_not(over))), g == u)
                            acc = acc | jnp.where(chosen, jnp.int32(np.int32(np.uint32(1 << bit))), 0)
                        words[pl.ds(j * L, L)] = acc
                # The blocks past the row's groups, spread over the parts.
                qz = (nwb - nblk + p - 1) // p
                z_lo = jnp.minimum(nblk + part * qz, nwb)
                z_hi = jnp.minimum(z_lo + qz, nwb)
                @plsc.parallel_loop(z_lo, z_hi)
                def _(j):
                    words[pl.ds(j * L, L)] = jnp.zeros((L,), jnp.int32)
                def out(j):
                    return pltpu.make_async_copy(words.at[pl.ds(pl.multiple_of(j * L, L), L)],
                                                 o_hbm.at[r, 0, pl.ds(pl.multiple_of(j * L, L), L)], sem)
                for lo, hi_ in ((b_lo, b_hi), (z_lo, z_hi)) if "out" not in skip else ():
                    @pl.loop(lo, hi_)
                    def _(j):
                        out(j).start()
                for lo, hi_ in ((b_lo, b_hi), (z_lo, z_hi)) if "out" not in skip else ():
                    @pl.loop(lo, hi_)
                    def _(j):
                        out(j).wait()

    return k(keys, upper, jnp.full((L,), n, jnp.int32))
